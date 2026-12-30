mod starter;

use std::collections::HashMap;
use std::fs;
use std::io::{self, BufRead, Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use clap::{Parser, Subcommand};
use hone_core::config::{resolve_default_config_path, ConfigFormat, HoneConfig};
use hone_core::dataset::{
    pull_dataset, write_tasks_jsonl as write_dataset_jsonl, PullRequest, PullSummary,
    BUILTIN_PRESETS,
};
use hone_core::doctor::run_doctor;
use hone_core::hardware::detect_hardware;
use hone_core::inference::build_inference_engine;
use hone_core::ledger::GenerationLedger;
use hone_core::orchestrator::{restore_active_snapshots, Orchestrator, StepSummary};
use hone_core::proposer::{propose_tasks, ProposeMode, ProposeRequest};
use hone_core::rlhf::{ReviewChoice, ReviewQueue};
use hone_core::setup::{build_setup_plan, execute_setup_plan};
use hone_core::skills::SkillLibrary;
use hone_core::tiering::plan_memory_tiers;
use hone_core::types::{
    estimate_tokens, load_tasks_jsonl, split_think_and_answer, Rollout, Task, TaskDomain,
    VerifierPipeline,
};
use hone_harness::{HarnessState, RecursiveHarness};
use hone_verifiers::build_verifier_pipeline;
use serde::{Deserialize, Serialize};
use serde_json::json;

const MIB: u64 = 1024 * 1024;

#[derive(Debug, Parser)]
#[command(
    name = "hone",
    version,
    about = "Self-improving RL/RFT post-training loop"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Initialize a starter Hone configuration and task suite
    Init {
        project: Option<String>,
        #[arg(long)]
        mock: bool,
        #[arg(long, default_value = "yaml")]
        output: String,
        #[arg(long)]
        dir: Option<PathBuf>,
        #[arg(long)]
        force: bool,
    },
    /// Install or verify toolchain and model dependencies
    Setup {
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long)]
        dry_run: bool,
    },
    /// Run capability-aware preflight checks
    Doctor {
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Plan 3-tier VRAM / RAM / disk-mmap tensor placement
    Plan {
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Run a single self-improvement generation step
    Step {
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long)]
        max_tasks: Option<usize>,
        #[arg(long)]
        json: bool,
    },
    /// Run multiple self-improvement generation steps sequentially
    Run {
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long, default_value_t = 3)]
        steps: usize,
        #[arg(long)]
        max_tasks: Option<usize>,
        #[arg(long)]
        json: bool,
    },
    /// Inspect active generation pointer and ledger history
    Ledger {
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Roll back the active pointer to a prior accepted generation
    Rollback {
        generation: u64,
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long, default_value = "manual rollback")]
        reason: String,
    },
    /// List or pull task datasets from HuggingFace
    Dataset {
        #[command(subcommand)]
        action: DatasetAction,
    },
    /// Generate novel verifiable self-play tasks using the active model
    Propose {
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long, default_value_t = 4)]
        count: usize,
        #[arg(long)]
        domain: Option<String>,
        #[arg(long, default_value = "mixed")]
        mode: String,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long, default_value_t = 4)]
        verify_samples: usize,
        #[arg(long)]
        no_filter: bool,
        #[arg(long)]
        overwrite: bool,
        #[arg(long)]
        json: bool,
    },
    /// Inspect or prune the transfer-gated skill library
    Skills {
        #[command(subcommand)]
        action: SkillsAction,
    },
    /// Inspect or reset the recursive Harness² state
    Harness {
        #[command(subcommand)]
        action: HarnessAction,
    },
    /// Inspect or label ambiguous pairs in the async RLHF review queue
    Review {
        #[command(subcommand)]
        action: ReviewAction,
    },
    /// Score completions from stdin JSON using configured verifiers
    #[command(name = "__score", hide = true)]
    Score {
        #[arg(long)]
        config: Option<PathBuf>,
    },
}

#[derive(Debug, clap::Args)]
struct DatasetPullArgs {
    /// Built-in preset (math, code, json) or HuggingFace repo ID (owner/dataset)
    source: String,
    #[arg(long)]
    config: Option<PathBuf>,
    #[arg(long)]
    out: Option<PathBuf>,
    #[arg(long)]
    eval_out: Option<PathBuf>,
    #[arg(long, default_value_t = 100)]
    limit: usize,
    #[arg(long, default_value_t = 25)]
    eval_limit: usize,
    #[arg(long)]
    hf_config: Option<String>,
    #[arg(long)]
    split: Option<String>,
    #[arg(long)]
    eval_split: Option<String>,
    #[arg(long)]
    domain: Option<String>,
    #[arg(long)]
    append: bool,
    #[arg(long)]
    json: bool,
}

#[derive(Debug, Subcommand)]
enum DatasetAction {
    /// List built-in HuggingFace dataset presets
    List,
    /// Download and convert a preset or HuggingFace dataset repo into Hone JSONL tasks
    Pull(Box<DatasetPullArgs>),
}

#[derive(Debug, Subcommand)]
enum SkillsAction {
    /// List skills in the episodic skill library
    List {
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long)]
        all: bool,
        #[arg(long)]
        json: bool,
    },
    /// Inspect a single skill by ID
    Inspect {
        id: String,
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Prune stale or regressive skills from the library
    Prune {
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Debug, Subcommand)]
enum HarnessAction {
    /// Display the current versioned HarnessState
    Show {
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Reset HarnessState back to default v0
    Reset {
        #[arg(long)]
        config: Option<PathBuf>,
    },
}

#[derive(Debug, Subcommand)]
enum ReviewAction {
    /// List pending pairs waiting for human review
    List {
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Resolve a pending review pair non-interactively
    Resolve {
        id: String,
        #[arg(long)]
        choose: String,
        #[arg(long, default_value = "human")]
        labeler: String,
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Interactively label pending pairs from stdin
    Interactive {
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long, default_value = "human")]
        labeler: String,
    },
}

#[derive(Debug, Deserialize)]
struct ScoreRequest {
    items: Vec<ScoreItem>,
}

#[derive(Debug, Deserialize)]
struct ScoreItem {
    #[serde(default)]
    task_id: Option<String>,
    #[serde(default)]
    prompt: Option<String>,
    completion: String,
}

#[derive(Debug, Serialize)]
struct ScoreResponse {
    scores: Vec<f64>,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Init {
            project,
            mock,
            output,
            dir,
            force,
        } => cmd_init(project, mock, &output, dir, force),
        Commands::Setup { config, dry_run } => cmd_setup(config.as_deref(), dry_run),
        Commands::Doctor { config, json } => cmd_doctor(config.as_deref(), json),
        Commands::Plan { config, json } => cmd_plan(config.as_deref(), json),
        Commands::Step {
            config,
            max_tasks,
            json,
        } => cmd_step(config.as_deref(), max_tasks, json),
        Commands::Run {
            config,
            steps,
            max_tasks,
            json,
        } => cmd_run(config.as_deref(), steps, max_tasks, json),
        Commands::Ledger { config, json } => cmd_ledger(config.as_deref(), json),
        Commands::Rollback {
            generation,
            config,
            reason,
        } => cmd_rollback(generation, config.as_deref(), &reason),
        Commands::Dataset { action } => match action {
            DatasetAction::List => cmd_dataset_list(),
            DatasetAction::Pull(args) => cmd_dataset_pull(*args),
        },
        Commands::Propose {
            config,
            count,
            domain,
            mode,
            out,
            verify_samples,
            no_filter,
            overwrite,
            json,
        } => cmd_propose(
            config.as_deref(),
            count,
            domain.as_deref(),
            &mode,
            out,
            verify_samples,
            no_filter,
            overwrite,
            json,
        ),
        Commands::Skills { action } => match action {
            SkillsAction::List { config, all, json } => {
                cmd_skills_list(config.as_deref(), all, json)
            }
            SkillsAction::Inspect { id, config, json } => {
                cmd_skills_inspect(&id, config.as_deref(), json)
            }
            SkillsAction::Prune { config, json } => cmd_skills_prune(config.as_deref(), json),
        },
        Commands::Harness { action } => match action {
            HarnessAction::Show { config, json } => cmd_harness_show(config.as_deref(), json),
            HarnessAction::Reset { config } => cmd_harness_reset(config.as_deref()),
        },
        Commands::Review { action } => match action {
            ReviewAction::List { config, json } => cmd_review_list(config.as_deref(), json),
            ReviewAction::Resolve {
                id,
                choose,
                labeler,
                config,
                json,
            } => cmd_review_resolve(&id, &choose, &labeler, config.as_deref(), json),
            ReviewAction::Interactive { config, labeler } => {
                cmd_review_interactive(config.as_deref(), &labeler)
            }
        },
        Commands::Score { config } => cmd_score(config.as_deref()),
    }
}

/// Resolves relative paths inside `cfg` relative to the config file's parent directory.
pub fn resolve_config_paths(cfg: &mut HoneConfig, config_path: &Path) {
    let Some(base) = config_path.parent().filter(|p| !p.as_os_str().is_empty()) else {
        return;
    };
    for path in [
        &mut cfg.work_dir,
        &mut cfg.data.train_tasks,
        &mut cfg.data.eval_tasks,
        &mut cfg.data.replay_buffer_path,
    ] {
        if path.is_relative() {
            *path = base.join(&*path);
        }
    }
    for opt in [
        &mut cfg.model.checkpoint_path,
        &mut cfg.model.inference_path,
        &mut cfg.model.adapter_dir,
        &mut cfg.skills.library_path,
        &mut cfg.harness.state_path,
        &mut cfg.rlhf.queue_path,
        &mut cfg.rlhf.resolved_path,
    ] {
        if let Some(path) = opt.as_mut() {
            if path.is_relative() {
                *path = base.join(&*path);
            }
        }
    }
}

fn absolutize_path(path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else if let Ok(cwd) = std::env::current_dir() {
        cwd.join(path)
    } else {
        path.to_path_buf()
    }
}

fn load_config(config: Option<&Path>) -> Result<(HoneConfig, PathBuf)> {
    let raw = config
        .map(PathBuf::from)
        .unwrap_or_else(resolve_default_config_path);
    let resolved = absolutize_path(&raw);
    let mut cfg = HoneConfig::from_file(&resolved)?;
    resolve_config_paths(&mut cfg, &resolved);
    Ok((cfg, resolved))
}

fn infer_project_name(project: Option<String>, target_dir: &Path) -> String {
    if let Some(name) = project.filter(|s| !s.trim().is_empty()) {
        return name;
    }
    let from_dir = target_dir
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty() && *s != ".")
        .map(str::to_string);
    if let Some(name) = from_dir {
        return name;
    }
    std::env::current_dir()
        .ok()
        .and_then(|p| p.file_name().and_then(|n| n.to_str()).map(str::to_string))
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "hone-project".to_string())
}

fn cmd_init(
    project: Option<String>,
    mock: bool,
    output: &str,
    dir: Option<PathBuf>,
    force: bool,
) -> Result<()> {
    let target_dir = dir.unwrap_or_else(|| PathBuf::from("."));
    let format = ConfigFormat::parse_name(output)?;
    let config_path = target_dir.join(format!("hone.{}", format.extension()));
    if config_path.exists() && !force {
        bail!(
            "config already exists at {} (pass --force to overwrite)",
            config_path.display()
        );
    }

    let project_name = infer_project_name(project, &target_dir);
    let hw = detect_hardware();
    let cfg = starter::build_starter_config(&project_name, &hw, mock);
    let encoded = cfg.to_string_pretty(format)?;

    fs::create_dir_all(&target_dir)
        .with_context(|| format!("failed to create directory {}", target_dir.display()))?;
    fs::write(&config_path, encoded)
        .with_context(|| format!("failed to write config {}", config_path.display()))?;

    let train_path = target_dir.join(&cfg.data.train_tasks);
    let eval_path = target_dir.join(&cfg.data.eval_tasks);
    starter::write_tasks_jsonl(&train_path, &starter::starter_train_tasks())?;
    starter::write_tasks_jsonl(&eval_path, &starter::starter_eval_tasks())?;

    println!("Initialized project '{}'", cfg.project);
    println!("  config:    {}", config_path.display());
    println!("  train:     {}", train_path.display());
    println!("  eval:      {}", eval_path.display());
    println!(
        "  backends:  inference={:?}, trainer={:?}",
        cfg.inference.backend, cfg.training.backend
    );
    Ok(())
}

fn cmd_setup(config: Option<&Path>, dry_run: bool) -> Result<()> {
    let (cfg, _) = load_config(config)?;
    let hw = detect_hardware();
    let plan = build_setup_plan(&cfg, &hw);
    println!(
        "Setup plan: inference={:?}, trainer={:?}",
        plan.resolved_inference, plan.resolved_trainer
    );
    let logs = execute_setup_plan(&plan, dry_run)?;
    if logs.is_empty() {
        println!("No setup steps required.");
    } else {
        for line in logs {
            println!("{line}");
        }
    }
    Ok(())
}

fn cmd_doctor(config: Option<&Path>, json_out: bool) -> Result<()> {
    let (cfg, _) = load_config(config)?;
    let report = run_doctor(&cfg);
    if json_out {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print!("{}", report.format_pretty());
    }
    if report.has_failures() {
        return Err(anyhow!("doctor found failing checks"));
    }
    Ok(())
}

fn cmd_plan(config: Option<&Path>, json_out: bool) -> Result<()> {
    let (cfg, _) = load_config(config)?;
    let hw = detect_hardware();
    let plan = plan_memory_tiers(&cfg, &hw)?;
    if json_out {
        println!("{}", serde_json::to_string_pretty(&plan)?);
    } else {
        println!("Memory tier plan (source={:?}):", plan.source);
        println!(
            "  budgets:       vram={} MB, ram={} MB, activation_reserve={} MB",
            plan.vram_budget_bytes / MIB,
            plan.ram_budget_bytes / MIB,
            plan.activation_reserve_bytes / MIB
        );
        println!(
            "  placement:     vram_pinned={} MB, vram_hot={} MB, ram_stream={} MB, disk_mmap={} MB",
            plan.vram_pinned_bytes / MIB,
            plan.vram_hot_cache_bytes / MIB,
            plan.ram_stream_bytes / MIB,
            plan.disk_mmap_bytes / MIB
        );
        println!(
            "  total_model:   {} MB (vram_overflow={} MB, ram_overflow={} MB)",
            plan.total_model_bytes / MIB,
            plan.vram_overflow_bytes / MIB,
            plan.ram_overflow_bytes / MIB
        );
    }
    Ok(())
}

fn cmd_step(config: Option<&Path>, max_tasks: Option<usize>, json_out: bool) -> Result<()> {
    let (cfg, config_path) = load_config(config)?;
    let hw = detect_hardware();
    let ledger = GenerationLedger::open(&cfg.work_dir)?;
    let active_adapter = ledger.read_active()?.and_then(|a| a.adapter_path);
    let engine = build_inference_engine(&cfg, &hw, active_adapter)?;
    let verifier = build_verifier_pipeline(&cfg.verifiers);
    let harness = if cfg.harness.enabled {
        Some(RecursiveHarness::open(&cfg)?)
    } else {
        None
    };
    let mut orchestrator =
        Orchestrator::new(&cfg, &hw, engine.as_ref(), &verifier)?.with_config_path(&config_path);
    if let Some(h) = harness.as_ref() {
        orchestrator = orchestrator.with_harness(h);
    }
    let summary = orchestrator.run_step(max_tasks)?;
    print_step_summary(&summary, json_out)
}

fn cmd_run(
    config: Option<&Path>,
    steps: usize,
    max_tasks: Option<usize>,
    json_out: bool,
) -> Result<()> {
    let (cfg, config_path) = load_config(config)?;
    let hw = detect_hardware();
    let ledger = GenerationLedger::open(&cfg.work_dir)?;
    let active_adapter = ledger.read_active()?.and_then(|a| a.adapter_path);
    let engine = build_inference_engine(&cfg, &hw, active_adapter)?;
    let verifier = build_verifier_pipeline(&cfg.verifiers);
    let harness = if cfg.harness.enabled {
        Some(RecursiveHarness::open(&cfg)?)
    } else {
        None
    };
    let mut orchestrator =
        Orchestrator::new(&cfg, &hw, engine.as_ref(), &verifier)?.with_config_path(&config_path);
    if let Some(h) = harness.as_ref() {
        orchestrator = orchestrator.with_harness(h);
    }
    let mut payloads = Vec::with_capacity(steps);
    for _ in 0..steps {
        let summary = orchestrator.run_step(max_tasks)?;
        if json_out {
            payloads.push(step_summary_json(&summary));
        } else {
            print_step_summary(&summary, false)?;
        }
    }
    if json_out {
        println!("{}", serde_json::to_string_pretty(&payloads)?);
    }
    Ok(())
}

fn step_summary_json(summary: &StepSummary) -> serde_json::Value {
    json!({
        "generation": summary.generation,
        "accepted": summary.accepted,
        "curation": {
            "batch_items": summary.curation.batch.items.len(),
            "preferences": summary.curation.batch.preferences.len(),
            "zero_variance_groups": summary.curation.zero_variance_groups,
            "total_rollouts": summary.curation.total_rollouts,
            "hard_pass_rollouts": summary.curation.hard_pass_rollouts,
            "replay_added": summary.curation.replay_added,
            "fresh_unique_tasks": summary.curation.fresh_unique_tasks,
            "replay_unique_tasks": summary.curation.replay_unique_tasks,
        },
        "train_metrics": summary.train_metrics,
        "decision": summary.decision,
        "baseline_metrics": summary.baseline_metrics,
        "candidate_metrics": summary.candidate_metrics,
        "propose_stats": summary.propose_stats,
        "skills_stats": summary.skills_stats,
        "rlhf_enqueued": summary.rlhf_enqueued,
        "rlhf_mixed": summary.rlhf_mixed,
    })
}

fn print_step_summary(summary: &StepSummary, json_out: bool) -> Result<()> {
    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&step_summary_json(summary))?
        );
    } else {
        let status = if summary.accepted {
            "ACCEPTED"
        } else {
            "REJECTED"
        };
        println!(
            "gen {} [{}]: reward {:.3} -> {:.3} (delta {:+.3}), pass {:.1}% -> {:.1}%, samples={} (train={})",
            summary.generation,
            status,
            summary.baseline_metrics.mean_reward,
            summary.candidate_metrics.mean_reward,
            summary.decision.overall_delta,
            summary.baseline_metrics.hard_pass_rate * 100.0,
            summary.candidate_metrics.hard_pass_rate * 100.0,
            summary.curation.batch.items.len(),
            summary.train_metrics.samples_used,
        );
        if !summary.accepted && !summary.decision.reasons.is_empty() {
            println!("  rejected: {}", summary.decision.reasons.join("; "));
        }
        if let (Some(lr), Some(epochs), Some(depth)) = (
            summary.train_metrics.effective_lr,
            summary.train_metrics.effective_epochs,
            summary.train_metrics.lineage_depth,
        ) {
            println!("  train:    lr={lr:.2e}, epochs={epochs}, lineage_depth={depth}");
        }
        if let Some(ps) = &summary.propose_stats {
            println!(
                "  proposed: accepted={}/{} (invalid={}, dup={}, gaming={}, off_frontier={} [easy={}, hard={}])",
                ps.accepted,
                ps.attempted,
                ps.dropped_invalid,
                ps.dropped_duplicate,
                ps.dropped_gaming,
                ps.dropped_frontier,
                ps.dropped_too_easy,
                ps.dropped_too_hard
            );
        }
        if let Some(ss) = &summary.skills_stats {
            println!(
                "  skills:   promoted={}/{} (distilled={}, rejected_transfer={}, pruned={}, active={})",
                ss.promoted,
                ss.attempted,
                ss.distilled,
                ss.rejected_transfer,
                ss.pruned,
                ss.active_total
            );
        }
        if summary.rlhf_enqueued > 0 || summary.rlhf_mixed > 0 {
            println!(
                "  rlhf:     enqueued={}, mixed={}",
                summary.rlhf_enqueued, summary.rlhf_mixed
            );
        }
    }
    Ok(())
}

/// Writes `line` followed by a newline, returning `Ok(false)` on `BrokenPipe` so piped CLI
/// commands exit cleanly instead of panicking.
fn write_line_checked<W: Write>(writer: &mut W, line: &str) -> io::Result<bool> {
    match writeln!(writer, "{line}") {
        Ok(()) => Ok(true),
        Err(err) if err.kind() == io::ErrorKind::BrokenPipe => Ok(false),
        Err(err) => Err(err),
    }
}

fn cmd_ledger(config: Option<&Path>, json_out: bool) -> Result<()> {
    let (cfg, _) = load_config(config)?;
    let ledger = GenerationLedger::open(&cfg.work_dir)?;
    let active = ledger.read_active()?;
    let entries = ledger.read_entries()?;
    let mut out = io::stdout().lock();
    if json_out {
        let payload = serde_json::to_string_pretty(&json!({
            "active": active,
            "entries": entries,
        }))?;
        let _ = write_line_checked(&mut out, &payload)?;
        return Ok(());
    }

    let ok = match active {
        Some(a) => {
            let line = format!(
                "Active: gen {} (adapter: {})",
                a.generation,
                a.adapter_path
                    .as_ref()
                    .map_or_else(|| "none".to_string(), |p| p.display().to_string())
            );
            if !write_line_checked(&mut out, &line)? {
                return Ok(());
            }
            if let Some(hp) = &a.harness_state_path {
                if !write_line_checked(&mut out, &format!("  harness: {}", hp.display()))? {
                    return Ok(());
                }
            }
            if let Some(sp) = &a.skills_snapshot_path {
                if !write_line_checked(&mut out, &format!("  skills:  {}", sp.display()))? {
                    return Ok(());
                }
            }
            true
        }
        None => write_line_checked(&mut out, "Active: none")?,
    };
    if !ok {
        return Ok(());
    }
    if entries.is_empty() {
        let _ = write_line_checked(&mut out, "Ledger is empty.")?;
    } else {
        for e in entries {
            let line = format!(
                "  gen {} [{:?}] reward={:.3} pass={:.1}% notes={}",
                e.generation,
                e.status,
                e.metrics.mean_reward,
                e.metrics.hard_pass_rate * 100.0,
                e.notes
            );
            if !write_line_checked(&mut out, &line)? {
                return Ok(());
            }
        }
    }
    Ok(())
}

fn cmd_rollback(generation: u64, config: Option<&Path>, reason: &str) -> Result<()> {
    let (cfg, _) = load_config(config)?;
    let ledger = GenerationLedger::open(&cfg.work_dir)?;
    let state = ledger.rollback(generation, reason)?;
    restore_active_snapshots(&cfg, &state)?;
    println!(
        "Rolled back to generation {} (adapter: {})",
        state.generation,
        state
            .adapter_path
            .as_ref()
            .map_or_else(|| "none".to_string(), |p| p.display().to_string())
    );
    if let Some(hp) = &state.harness_state_path {
        println!("  restored harness: {}", hp.display());
    }
    if let Some(sp) = &state.skills_snapshot_path {
        println!("  restored skills:  {}", sp.display());
    }
    println!(
        "Note: active ledger pointer updated in {}; restart any external inference server so it reloads the rolled-back adapter.",
        cfg.work_dir.join("active.toml").display()
    );
    Ok(())
}

fn cmd_dataset_list() -> Result<()> {
    println!("Built-in HuggingFace dataset presets:");
    for preset in BUILTIN_PRESETS {
        println!(
            "  {:<6} {:<32} domain={:?}  {}",
            preset.name, preset.hf_dataset, preset.domain, preset.description
        );
    }
    println!("\nYou can also pass any HuggingFace repo ID: hone dataset pull owner/dataset");
    Ok(())
}

fn parse_domain_arg(raw: &str) -> Result<TaskDomain> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "strict_if" | "strict-if" | "json" => Ok(TaskDomain::StrictIf),
        "reasoning" | "math" => Ok(TaskDomain::Reasoning),
        "code" => Ok(TaskDomain::Code),
        "tool_use" | "tool-use" | "tools" => Ok(TaskDomain::ToolUse),
        other => {
            bail!("invalid --domain '{other}'; expected strict_if, reasoning, code, or tool_use")
        }
    }
}

fn cmd_dataset_pull(args: DatasetPullArgs) -> Result<()> {
    let domain_override = args.domain.as_deref().map(parse_domain_arg).transpose()?;

    let cfg_paths = if args.out.is_none() || args.eval_out.is_none() {
        let candidate = args
            .config
            .clone()
            .unwrap_or_else(resolve_default_config_path);
        if args.config.is_some() || candidate.is_file() {
            let (cfg, _) = load_config(Some(&candidate))?;
            Some((cfg.data.train_tasks, cfg.data.eval_tasks))
        } else {
            None
        }
    } else {
        None
    };

    let train_path = args
        .out
        .or_else(|| cfg_paths.as_ref().map(|(t, _)| t.clone()))
        .unwrap_or_else(|| PathBuf::from("tasks/train.jsonl"));
    let eval_path = args
        .eval_out
        .or_else(|| cfg_paths.as_ref().map(|(_, e)| e.clone()))
        .unwrap_or_else(|| PathBuf::from("tasks/eval.jsonl"));

    let pulled = pull_dataset(&PullRequest {
        source: args.source,
        hf_config: args.hf_config,
        split: args.split,
        eval_split: args.eval_split,
        domain_override,
        train_limit: args.limit,
        eval_limit: args.eval_limit,
    })?;

    let train_count = write_dataset_jsonl(&train_path, &pulled.train_tasks, args.append)?;
    let (eval_count, eval_path_str) = if !pulled.eval_tasks.is_empty() {
        let count = write_dataset_jsonl(&eval_path, &pulled.eval_tasks, args.append)?;
        (count, Some(eval_path.display().to_string()))
    } else {
        (0, None)
    };

    let summary = PullSummary {
        hf_dataset: pulled.hf_dataset,
        hf_config: pulled.hf_config,
        train_split: pulled.train_split,
        eval_split: pulled.eval_split,
        train_count,
        eval_count,
        train_path: train_path.display().to_string(),
        eval_path: eval_path_str,
    };

    if args.json {
        println!("{}", serde_json::to_string_pretty(&summary)?);
    } else {
        println!(
            "Pulled {} (config={}, split={}):",
            summary.hf_dataset, summary.hf_config, summary.train_split
        );
        println!(
            "  train: {} task(s) -> {}",
            summary.train_count, summary.train_path
        );
        if let Some(ep) = &summary.eval_path {
            println!("  eval:  {} task(s) -> {}", summary.eval_count, ep);
        }
    }
    Ok(())
}

fn parse_propose_mode(raw: &str) -> Result<ProposeMode> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "scratch" => Ok(ProposeMode::Scratch),
        "evolve" => Ok(ProposeMode::Evolve),
        "mixed" => Ok(ProposeMode::Mixed),
        other => bail!("invalid --mode '{other}'; expected scratch, evolve, or mixed"),
    }
}

#[allow(clippy::too_many_arguments)]
fn cmd_propose(
    config: Option<&Path>,
    count: usize,
    domain: Option<&str>,
    mode: &str,
    out: Option<PathBuf>,
    verify_samples: usize,
    no_filter: bool,
    overwrite: bool,
    json_out: bool,
) -> Result<()> {
    let (cfg, _) = load_config(config)?;
    let propose_mode = parse_propose_mode(mode)?;
    let hw = detect_hardware();
    let ledger = GenerationLedger::open(&cfg.work_dir)?;
    let active_adapter = ledger.read_active()?.and_then(|a| a.adapter_path);
    let generation = ledger.next_generation_id()?;
    let engine = build_inference_engine(&cfg, &hw, active_adapter)?;
    let verifier = build_verifier_pipeline(&cfg.verifiers);

    let existing_train = if cfg.data.train_tasks.is_file() {
        load_tasks_jsonl(&cfg.data.train_tasks)?
    } else {
        Vec::new()
    };
    let existing_eval = if cfg.data.eval_tasks.is_file() {
        load_tasks_jsonl(&cfg.data.eval_tasks)?
    } else {
        Vec::new()
    };
    let resolved_domain = match domain {
        Some(raw) => parse_domain_arg(raw)?,
        None => existing_train.first().map(|t| t.domain).unwrap_or_default(),
    };

    let result = propose_tasks(
        &ProposeRequest {
            count,
            domain: resolved_domain,
            mode: propose_mode,
            seed_tasks: &existing_train,
            evolve_seeds: &existing_train,
            existing_train: &existing_train,
            existing_eval: &existing_eval,
            generation,
            verify_samples,
            filter_frontier: !no_filter,
        },
        &cfg.inference,
        engine.as_ref(),
        &verifier,
    )?;

    let out_path = out.unwrap_or_else(|| cfg.data.train_tasks.clone());
    if !result.tasks.is_empty() || overwrite {
        write_dataset_jsonl(&out_path, &result.tasks, !overwrite)?;
    }

    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "domain": resolved_domain,
                "out_path": out_path.display().to_string(),
                "stats": result.stats,
                "tasks": result.tasks,
            }))?
        );
    } else {
        println!(
            "Proposed {}/{} task(s) (attempted={}, invalid={}, duplicate={}, gaming={}, off_frontier={} [easy={}, hard={}]) -> {}",
            result.stats.accepted,
            count,
            result.stats.attempted,
            result.stats.dropped_invalid,
            result.stats.dropped_duplicate,
            result.stats.dropped_gaming,
            result.stats.dropped_frontier,
            result.stats.dropped_too_easy,
            result.stats.dropped_too_hard,
            out_path.display()
        );
    }
    Ok(())
}

fn cmd_skills_list(config: Option<&Path>, show_all: bool, json_out: bool) -> Result<()> {
    let (cfg, _) = load_config(config)?;
    let path = cfg.skills.resolved_library_path(&cfg.work_dir);
    let lib = SkillLibrary::load(&path)?;
    let skills: Vec<_> = if show_all {
        lib.all_skills().iter().collect()
    } else {
        lib.active_skills().collect()
    };
    let mut out = io::stdout().lock();
    if json_out {
        let payload = serde_json::to_string_pretty(&skills)?;
        let _ = write_line_checked(&mut out, &payload)?;
        return Ok(());
    }
    if skills.is_empty() {
        let _ = write_line_checked(
            &mut out,
            &format!("No skills stored in {}.", path.display()),
        )?;
        return Ok(());
    }
    for skill in skills {
        let line = format!(
            "  {} v{} [{:?}/{:?}] wins={}/{}  {}",
            skill.id,
            skill.version,
            skill.status,
            skill.kind,
            skill.transfer_wins,
            skill.transfer_trials,
            skill.title
        );
        if !write_line_checked(&mut out, &line)? {
            return Ok(());
        }
    }
    Ok(())
}

fn cmd_skills_inspect(id: &str, config: Option<&Path>, json_out: bool) -> Result<()> {
    let (cfg, _) = load_config(config)?;
    let path = cfg.skills.resolved_library_path(&cfg.work_dir);
    let lib = SkillLibrary::load(&path)?;
    let Some(skill) = lib.get(id) else {
        bail!("skill '{id}' not found in {}", path.display());
    };
    if json_out {
        println!("{}", serde_json::to_string_pretty(skill)?);
    } else {
        println!(
            "{} v{} ({:?}, {:?}, domain={:?})",
            skill.id, skill.version, skill.status, skill.kind, skill.domain
        );
        println!("title:    {}", skill.title);
        println!(
            "transfer: {}/{} ({:.1}%)",
            skill.transfer_wins,
            skill.transfer_trials,
            skill.win_rate() * 100.0
        );
        println!("tags:     {}", skill.tags.join(", "));
        println!("content:\n{}", skill.content);
    }
    Ok(())
}

fn cmd_skills_prune(config: Option<&Path>, json_out: bool) -> Result<()> {
    let (cfg, _) = load_config(config)?;
    let path = cfg.skills.resolved_library_path(&cfg.work_dir);
    let ledger = GenerationLedger::open(&cfg.work_dir)?;
    let current_gen = ledger.next_generation_id()?.saturating_sub(1);
    let mut lib = SkillLibrary::load(&path)?;
    let pruned = lib.prune(
        current_gen,
        cfg.skills.max_skills,
        cfg.skills.stale_after_generations,
        cfg.skills.min_transfer_win_rate,
    );
    lib.save_atomic(&path)?;
    let remaining = lib.active_skills().count();
    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "pruned": pruned,
                "active_remaining": remaining,
                "path": path.display().to_string(),
            }))?
        );
    } else {
        println!(
            "Pruned {pruned} skill(s); {remaining} active remaining in {}",
            path.display()
        );
    }
    Ok(())
}

fn cmd_harness_show(config: Option<&Path>, json_out: bool) -> Result<()> {
    let (cfg, _) = load_config(config)?;
    let path = cfg.harness.resolved_state_path(&cfg.work_dir);
    let state = HarnessState::load(&path)?;
    if json_out {
        println!("{}", serde_json::to_string_pretty(&state)?);
        return Ok(());
    }
    println!(
        "HarnessState v{} (gen={}, reflection={:?}, search_candidates={})",
        state.version,
        state.generation,
        state.reflection_strategy,
        state.search_budget.max_candidates
    );
    println!("  path:   {}", path.display());
    println!("  skills: {}", state.active_skill_ids.len());
    if !state.system_prompt_prefix.trim().is_empty() {
        println!("  prefix: {}", state.system_prompt_prefix.trim());
    }
    if !state.promoted_lessons.is_empty() {
        println!("  lessons:");
        for lesson in &state.promoted_lessons {
            println!("    - {lesson}");
        }
    }
    Ok(())
}

fn cmd_harness_reset(config: Option<&Path>) -> Result<()> {
    let (cfg, _) = load_config(config)?;
    let path = cfg.harness.resolved_state_path(&cfg.work_dir);
    let fresh = HarnessState::default();
    fresh.save_atomic(&path)?;
    println!("Reset harness state to v0 at {}", path.display());
    Ok(())
}

fn parse_review_choice(raw: &str) -> Result<ReviewChoice> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "a" => Ok(ReviewChoice::A),
        "b" => Ok(ReviewChoice::B),
        "s" | "skip" => Ok(ReviewChoice::Skip),
        other => bail!("invalid --choose '{other}'; expected a, b, or skip"),
    }
}

fn cmd_review_list(config: Option<&Path>, json_out: bool) -> Result<()> {
    let (cfg, _) = load_config(config)?;
    let q_path = cfg.rlhf.resolved_queue_path(&cfg.work_dir);
    let items = ReviewQueue::load(&q_path)?;
    let mut out = io::stdout().lock();
    if json_out {
        let payload = serde_json::to_string_pretty(&items)?;
        let _ = write_line_checked(&mut out, &payload)?;
        return Ok(());
    }
    if items.is_empty() {
        let _ = write_line_checked(
            &mut out,
            &format!("No pending review items in {}.", q_path.display()),
        )?;
        return Ok(());
    }
    for item in items {
        let line = format!(
            "  {} [gen {} / {:?}] task={} rewards=({:.3}, {:.3})",
            item.id, item.generation, item.reason, item.task_id, item.reward_a, item.reward_b
        );
        if !write_line_checked(&mut out, &line)? {
            return Ok(());
        }
    }
    Ok(())
}

fn cmd_review_resolve(
    id: &str,
    choose: &str,
    labeler: &str,
    config: Option<&Path>,
    json_out: bool,
) -> Result<()> {
    let (cfg, _) = load_config(config)?;
    let q_path = cfg.rlhf.resolved_queue_path(&cfg.work_dir);
    let r_path = cfg.rlhf.resolved_preferences_path(&cfg.work_dir);
    let choice = parse_review_choice(choose)?;
    let resolved = ReviewQueue::resolve_item(&q_path, &r_path, id, choice, labeler)?;
    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "review_id": id,
                "choice": choice,
                "resolved": resolved,
            }))?
        );
    } else if resolved.is_some() {
        println!("Resolved {id} ({choice:?}) -> {}", r_path.display());
    } else {
        println!("Skipped {id}.");
    }
    Ok(())
}

fn cmd_review_interactive(config: Option<&Path>, labeler: &str) -> Result<()> {
    let (cfg, _) = load_config(config)?;
    let q_path = cfg.rlhf.resolved_queue_path(&cfg.work_dir);
    let r_path = cfg.rlhf.resolved_preferences_path(&cfg.work_dir);
    let items = ReviewQueue::load(&q_path)?;
    if items.is_empty() {
        println!("No pending review items in {}.", q_path.display());
        return Ok(());
    }
    let stdin = io::stdin();
    let mut handle = stdin.lock();
    let mut line = String::new();
    let mut resolved_count = 0usize;
    for item in items {
        println!(
            "\n=== {} (task={}, reason={:?}) ===",
            item.id, item.task_id, item.reason
        );
        println!("Prompt: {}", item.prompt);
        println!(
            "--- [A] (reward={:.3}) ---\n{}",
            item.reward_a, item.candidate_a
        );
        println!(
            "--- [B] (reward={:.3}) ---\n{}",
            item.reward_b, item.candidate_b
        );
        print!("Choose [a]/[b]/[s]kip/[q]uit: ");
        io::stdout().flush()?;
        line.clear();
        if handle.read_line(&mut line)? == 0 {
            break;
        }
        let input = line.trim().to_ascii_lowercase();
        if input == "q" || input == "quit" {
            break;
        }
        let choice = match input.as_str() {
            "a" => ReviewChoice::A,
            "b" => ReviewChoice::B,
            "s" | "skip" | "" => ReviewChoice::Skip,
            other => {
                println!("Unrecognized choice '{other}', skipping.");
                continue;
            }
        };
        if ReviewQueue::resolve_item(&q_path, &r_path, &item.id, choice, labeler)?.is_some() {
            resolved_count += 1;
        }
    }
    println!(
        "Saved {resolved_count} labeled preference(s) to {}.",
        r_path.display()
    );
    Ok(())
}

fn cmd_score(config: Option<&Path>) -> Result<()> {
    let (cfg, _) = load_config(config)?;
    let mut raw = String::new();
    std::io::stdin()
        .read_to_string(&mut raw)
        .context("failed to read score request from stdin")?;
    let req: ScoreRequest =
        serde_json::from_str(&raw).context("failed to parse score request JSON from stdin")?;
    let scores = score_items(&cfg, &req)?;
    println!("{}", serde_json::to_string(&ScoreResponse { scores })?);
    Ok(())
}

fn score_items(cfg: &HoneConfig, req: &ScoreRequest) -> Result<Vec<f64>> {
    let mut by_id: HashMap<String, Task> = HashMap::new();
    let mut by_prompt: HashMap<String, Task> = HashMap::new();
    for path in [&cfg.data.train_tasks, &cfg.data.eval_tasks] {
        if path.is_file() {
            for task in load_tasks_jsonl(path)? {
                by_prompt.insert(task.prompt.clone(), task.clone());
                by_id.insert(task.id.clone(), task);
            }
        }
    }

    let verifier = build_verifier_pipeline(&cfg.verifiers);
    let mut scores = Vec::with_capacity(req.items.len());
    for (idx, item) in req.items.iter().enumerate() {
        let task = item
            .task_id
            .as_deref()
            .and_then(|id| by_id.get(id))
            .or_else(|| item.prompt.as_deref().and_then(|p| by_prompt.get(p)))
            .cloned()
            .unwrap_or_else(|| Task {
                id: item
                    .task_id
                    .clone()
                    .unwrap_or_else(|| format!("adhoc_{idx}")),
                domain: Default::default(),
                prompt: item.prompt.clone().unwrap_or_default(),
                system_prompt: None,
                messages: Vec::new(),
                tools: Vec::new(),
                constraints: Default::default(),
                sandbox: None,
                metadata: serde_json::Value::Null,
            });

        let (think_text, answer_text, _unclosed) = split_think_and_answer(&item.completion);
        let think_tokens = think_text.as_deref().map_or(0, estimate_tokens);
        let answer_tokens = estimate_tokens(&answer_text);
        let rollout = Rollout {
            task_id: task.id.clone(),
            prompt: item.prompt.clone().unwrap_or_else(|| task.prompt.clone()),
            raw_output: item.completion.clone(),
            think_text,
            answer_text,
            tool_calls: Vec::new(),
            turns: 1,
            transcript: Vec::new(),
            think_tokens,
            answer_tokens,
            mean_logprob: None,
            token_ids: None,
            token_logprobs: None,
        };
        scores.push(verifier.verify(&task, &rollout).overall_reward);
    }

    Ok(scores)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn mock_init_setup_doctor_step_end_to_end() {
        let dir = tempdir().unwrap();
        let cfg_path = dir.path().join("hone.yaml");

        cmd_init(
            Some("demo".to_string()),
            true,
            "yaml",
            Some(dir.path().to_path_buf()),
            false,
        )
        .unwrap();
        assert!(cfg_path.is_file());
        assert!(dir.path().join("tasks/train.jsonl").is_file());
        assert!(dir.path().join("tasks/eval.jsonl").is_file());

        // Refuses overwrite without --force.
        assert!(cmd_init(
            Some("demo".to_string()),
            true,
            "yaml",
            Some(dir.path().to_path_buf()),
            false,
        )
        .is_err());

        let (cfg, resolved_cfg_path) = load_config(Some(&cfg_path)).unwrap();
        assert_eq!(resolved_cfg_path, cfg_path);
        assert_eq!(cfg.work_dir, dir.path().join(".hone"));
        assert_eq!(cfg.data.train_tasks, dir.path().join("tasks/train.jsonl"));
        assert_eq!(cfg.data.eval_tasks, dir.path().join("tasks/eval.jsonl"));

        cmd_setup(Some(&cfg_path), true).unwrap();
        cmd_doctor(Some(&cfg_path), false).unwrap();
        cmd_step(Some(&cfg_path), None, false).unwrap();

        let ledger = GenerationLedger::open(&cfg.work_dir).unwrap();
        let active = ledger.read_active().unwrap().unwrap();
        assert_eq!(active.generation, 1);
        assert!(active.adapter_path.is_some());
    }

    #[test]
    fn score_items_ranks_valid_output_above_broken_chatter() {
        let dir = tempdir().unwrap();
        let cfg_path = dir.path().join("hone.yaml");
        cmd_init(
            Some("score-demo".to_string()),
            true,
            "yaml",
            Some(dir.path().to_path_buf()),
            false,
        )
        .unwrap();
        let (cfg, _) = load_config(Some(&cfg_path)).unwrap();

        let req = ScoreRequest {
            items: vec![
                ScoreItem {
                    task_id: Some("train_json_1".to_string()),
                    prompt: Some("Return JSON".to_string()),
                    completion: r#"<think>ok</think>{"status":"ok","answer":"42"}"#.to_string(),
                },
                ScoreItem {
                    task_id: Some("train_json_1".to_string()),
                    prompt: Some("Return JSON".to_string()),
                    completion: "Here is the answer:\n<think>working\n{\"status\":\"ok\""
                        .to_string(),
                },
            ],
        };

        let scores = score_items(&cfg, &req).unwrap();
        assert_eq!(scores.len(), 2);
        assert!(
            scores[0] > scores[1],
            "expected valid score {} > broken score {}",
            scores[0],
            scores[1]
        );
    }

    #[test]
    fn write_line_checked_handles_broken_pipe_and_other_errors() {
        struct FailWriter(io::ErrorKind);
        impl Write for FailWriter {
            fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
                Err(io::Error::new(self.0, "simulated write failure"))
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let mut ok_buf = Vec::new();
        assert!(write_line_checked(&mut ok_buf, "hello").unwrap());
        assert_eq!(ok_buf, b"hello\n");

        let mut pipe = FailWriter(io::ErrorKind::BrokenPipe);
        assert!(!write_line_checked(&mut pipe, "hello").unwrap());

        let mut denied = FailWriter(io::ErrorKind::PermissionDenied);
        let err = write_line_checked(&mut denied, "hello").unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
    }
}
