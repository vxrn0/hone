use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use anyhow::{Context, Result};
use chrono::Utc;
use serde::Serialize;
use tempfile::NamedTempFile;

use crate::config::{
    HoneConfig, QuantizationKind, TrainerAlgorithm, TrainerBackend, TrainingConfig,
};
use crate::curation::{
    curate_batch_v2_with_options, needs_dynamic_resample, write_batch_v2_atomic, CurationOptions,
    CurationResult, ReplayBuffer, DEFAULT_REPLAY_MAX_ENTRIES,
};
use crate::curriculum::{CurriculumTracker, CURRICULUM_FILENAME};
use crate::dataset::write_tasks_jsonl;
use crate::gate::{GateDecision, RetentionGate};
use crate::hardware::HardwareProfile;
use crate::harness_hook::{HarnessDriver, HarnessEvolutionRequest};
use crate::inference::{
    run_task_rollout, DefaultToolExecutor, InferenceEngine, LoraCapability, ToolExecutor,
};
use crate::ledger::{ActiveState, GenerationLedger, GenerationStatus, LedgerEntry};
use crate::proposer::{propose_tasks, ProposeMode, ProposeRequest};
use crate::rlhf::{extract_ambiguous_pairs, PreferenceStore, ReviewQueue};
use crate::search::run_search_rollout;
use crate::setup::RuntimeManager;
use crate::skills::{
    distill_candidate_skill, evaluate_transfer_gate, inject_skills_into_task, SkillGenerationStats,
    SkillLibrary, SkillStatus,
};
use crate::types::{
    aggregate_reports, load_tasks_jsonl, AggregatedMetrics, ChatMessage, Rollout, Task,
    VerificationReport, VerifierPipeline,
};

#[derive(Debug, Clone)]
pub struct StepSummary {
    pub generation: u64,
    pub accepted: bool,
    pub curation: CurationResult,
    pub train_metrics: hone_trainer::TrainMetrics,
    pub decision: GateDecision,
    pub baseline_metrics: AggregatedMetrics,
    pub candidate_metrics: AggregatedMetrics,
    pub propose_stats: Option<crate::proposer::ProposeStats>,
    pub skills_stats: Option<SkillGenerationStats>,
    pub rlhf_enqueued: usize,
    pub rlhf_mixed: usize,
}

/// Deterministically selects a rotating batch of tasks starting at index 0 on generation 1.
pub fn select_task_batch(tasks: &[Task], generation: u64, limit: Option<usize>) -> Vec<Task> {
    if tasks.is_empty() {
        return Vec::new();
    }
    let len = tasks.len();
    let take = limit.unwrap_or(len).min(len).max(1);
    let step = (generation.saturating_sub(1) as usize) % len;
    let offset = (step * (take % len)) % len;
    (0..take)
        .map(|i| tasks[(offset + i) % len].clone())
        .collect()
}

/// Executes `f` across `items` with bounded thread concurrency while preserving input order.
pub fn run_parallel<T, U, F>(items: &[T], concurrency: usize, f: F) -> Result<Vec<U>>
where
    T: Sync,
    U: Send,
    F: Fn(usize, &T) -> Result<U> + Sync,
{
    if items.is_empty() {
        return Ok(Vec::new());
    }

    let workers = concurrency.max(1).min(items.len().max(1));
    let next_idx = AtomicUsize::new(0);
    let slots: Vec<Mutex<Option<Result<U>>>> = (0..items.len()).map(|_| Mutex::new(None)).collect();

    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                if idx >= items.len() {
                    break;
                }
                let result = f(idx, &items[idx]);
                *slots[idx].lock().unwrap_or_else(|e| e.into_inner()) = Some(result);
            });
        }
    });

    let mut out = Vec::with_capacity(items.len());
    for slot in slots {
        let result = slot
            .into_inner()
            .unwrap_or_else(|e| e.into_inner())
            .expect("parallel worker slot must be populated");
        out.push(result?);
    }
    Ok(out)
}

/// Evaluates all `(task, sample_idx)` pairs in parallel using greedy evaluation decoding.
pub fn evaluate_suite(
    cfg: &HoneConfig,
    tasks: &[Task],
    engine: &dyn InferenceEngine,
    verifier: &dyn VerifierPipeline,
) -> Result<Vec<VerificationReport>> {
    let pairs: Vec<(&Task, usize)> = tasks
        .iter()
        .flat_map(|task| (0..cfg.inference.eval_samples).map(move |sample_idx| (task, sample_idx)))
        .collect();

    let executor = DefaultToolExecutor::default();
    run_parallel(
        &pairs,
        cfg.inference.concurrency,
        |_, &(task, sample_idx)| {
            let rollout =
                run_task_rollout(task, &cfg.inference, sample_idx, true, engine, &executor)?;
            Ok(verifier.verify(task, &rollout))
        },
    )
}

pub type RolloutGroup = (Task, Vec<(Rollout, VerificationReport)>);

/// Formats failing verifier outcomes into concise critique text for System 2 reflection.
pub fn format_verifier_feedback(report: &VerificationReport) -> String {
    let mut lines = Vec::new();
    for outcome in &report.outcomes {
        if !outcome.passed {
            let detail = outcome.details.trim();
            if detail.is_empty() {
                lines.push(format!("- {}: failed", outcome.name));
            } else {
                lines.push(format!("- {}: {}", outcome.name, detail));
            }
        }
    }
    if lines.is_empty() {
        format!(
            "Verification failed (reward={:.3}). Fix any issues and return the complete solution directly.",
            report.overall_reward
        )
    } else {
        format!(
            "Verification failed:\n{}\nFix these issues and return the complete corrected solution directly.",
            lines.join("\n")
        )
    }
}

pub(crate) fn rebuild_clean_tool_transcript(
    task: &Task,
    prompt_len: usize,
    reflected_transcript: &[ChatMessage],
) -> Vec<ChatMessage> {
    if prompt_len >= reflected_transcript.len() {
        return Vec::new();
    }
    let tail = &reflected_transcript[prompt_len..];
    if !tail
        .iter()
        .any(|m| m.role == "tool" || !m.tool_calls.is_empty())
    {
        return Vec::new();
    }

    let mut clean = Vec::with_capacity(task.messages.len() + 2 + tail.len());
    let starts_with_system = task.messages.first().is_some_and(|m| m.role == "system");
    if !starts_with_system {
        if let Some(sys) = &task.system_prompt {
            if !sys.trim().is_empty() {
                clean.push(ChatMessage::new("system", sys.clone()));
            }
        }
    }
    clean.extend(task.messages.iter().cloned());
    let prompt_matches_last = clean
        .last()
        .is_some_and(|m| m.role == "user" && m.content == task.prompt);
    if !prompt_matches_last && (!task.prompt.is_empty() || clean.is_empty()) {
        clean.push(ChatMessage::new("user", task.prompt.clone()));
    }
    clean.extend(tail.iter().cloned());
    clean
}

fn select_propose_domain(train_tasks: &[Task], generation: u64) -> crate::types::TaskDomain {
    let mut domains = Vec::new();
    for task in train_tasks {
        if !domains.contains(&task.domain) {
            domains.push(task.domain);
        }
    }
    if domains.is_empty() {
        return crate::types::TaskDomain::default();
    }
    let idx = (generation.saturating_sub(1) as usize) % domains.len();
    domains[idx]
}

/// Runs a training rollout with optional System 2 verifier-guided reflection.
/// When a reflected attempt wins, its draft/feedback transcript is stripped so
/// curation distills the verified solution into a single System 1 pass while
/// keeping any tool-call turns emitted during the winning attempt.
pub fn run_rollout_with_reflection(
    task: &Task,
    cfg: &HoneConfig,
    sample_idx: usize,
    engine: &dyn InferenceEngine,
    verifier: &dyn VerifierPipeline,
    executor: &dyn ToolExecutor,
) -> Result<(Rollout, VerificationReport)> {
    let mut best_rollout =
        run_task_rollout(task, &cfg.inference, sample_idx, false, engine, executor)?;
    let mut best_report = verifier.verify(task, &best_rollout);
    if best_report.hard_pass || cfg.inference.reflection_rounds == 0 {
        return Ok((best_rollout, best_report));
    }

    let mut reflected_messages = task.messages.clone();
    let needs_user_prompt = reflected_messages
        .last()
        .is_none_or(|m| m.role != "user" || m.content.trim() != task.prompt.trim());
    if needs_user_prompt {
        reflected_messages.push(ChatMessage::new("user", task.prompt.clone()));
    }

    let mut prev_rollout = best_rollout.clone();
    let mut prev_report = best_report.clone();
    let mut best_from_reflection = false;
    let mut best_reflection_prefix_len = 0usize;
    let mut best_reflection_round = 0usize;

    for round in 1..=cfg.inference.reflection_rounds {
        reflected_messages.push(ChatMessage::new("assistant", prev_rollout.raw_output));
        let feedback = format_verifier_feedback(&prev_report);
        reflected_messages.push(ChatMessage::new("user", feedback.clone()));

        let mut reflected_task = task.clone();
        reflected_task.messages = reflected_messages.clone();
        // Match the trailing feedback message so OpenAI-compatible clients do not append a duplicate user turn.
        reflected_task.prompt = feedback;

        let has_leading_system = reflected_messages
            .first()
            .is_some_and(|m| m.role == "system");
        let extra_sys = usize::from(
            !has_leading_system
                && task
                    .system_prompt
                    .as_deref()
                    .is_some_and(|s| !s.trim().is_empty()),
        );
        let prefix_len = reflected_messages.len() + extra_sys;

        let candidate_rollout = run_task_rollout(
            &reflected_task,
            &cfg.inference,
            sample_idx.saturating_add(round * 1024),
            false,
            engine,
            executor,
        )?;
        let candidate_report = verifier.verify(task, &candidate_rollout);

        let improves = (candidate_report.hard_pass && !best_report.hard_pass)
            || (candidate_report.hard_pass == best_report.hard_pass
                && candidate_report.overall_reward > best_report.overall_reward + 1e-6);
        if improves {
            best_rollout = candidate_rollout.clone();
            best_report = candidate_report.clone();
            best_from_reflection = true;
            best_reflection_prefix_len = prefix_len;
            best_reflection_round = round;
        }
        if best_report.hard_pass {
            break;
        }
        prev_rollout = candidate_rollout;
        prev_report = candidate_report;
    }

    if best_from_reflection {
        // Distill System 2 -> System 1: drop critique/draft history while preserving tool turns.
        best_rollout.task_id = task.id.clone();
        best_rollout.prompt = task.prompt.clone();
        let target_turns = best_rollout.turns.max(1 + best_reflection_round);
        best_rollout.turns = task
            .constraints
            .max_turns
            .filter(|&m| m > 1)
            .map_or(target_turns, |m| target_turns.min(m));
        best_rollout.transcript = rebuild_clean_tool_transcript(
            task,
            best_reflection_prefix_len,
            &best_rollout.transcript,
        );
    }

    Ok((best_rollout, best_report))
}

/// Collects rollout groups per task with algorithm-aware dynamic resampling
/// and optional System 2 -> System 1 reflection distillation.
pub fn collect_train_groups(
    cfg: &HoneConfig,
    tasks: &[Task],
    engine: &dyn InferenceEngine,
    verifier: &dyn VerifierPipeline,
) -> Result<Vec<RolloutGroup>> {
    collect_train_groups_with_skills(cfg, tasks, engine, verifier, None)
}

/// Collects rollout groups, optionally injecting retrieved skills during rollout while
/// keeping the original bare `Task` on each group for weight distillation.
pub fn collect_train_groups_with_skills(
    cfg: &HoneConfig,
    tasks: &[Task],
    engine: &dyn InferenceEngine,
    verifier: &dyn VerifierPipeline,
    skills: Option<&SkillLibrary>,
) -> Result<Vec<RolloutGroup>> {
    let (groups, _) = collect_train_groups_tracking_skills(cfg, tasks, engine, verifier, skills)?;
    Ok(groups)
}

type SkillUsageLog = Vec<(Vec<String>, bool)>;

fn collect_train_groups_tracking_skills(
    cfg: &HoneConfig,
    tasks: &[Task],
    engine: &dyn InferenceEngine,
    verifier: &dyn VerifierPipeline,
    skills: Option<&SkillLibrary>,
) -> Result<(Vec<RolloutGroup>, SkillUsageLog)> {
    let executor = DefaultToolExecutor::default();
    let usage_log: Mutex<SkillUsageLog> = Mutex::new(Vec::new());
    let groups = run_parallel(tasks, cfg.inference.concurrency, |_, task| {
        let (rollout_task, used_skill_ids) = match skills {
            Some(lib) if cfg.skills.enabled => {
                let retrieved = lib.retrieve(task, cfg.skills.top_k);
                let ids: Vec<String> = retrieved.iter().map(|s| s.id.clone()).collect();
                (inject_skills_into_task(task, &retrieved), ids)
            }
            _ => (task.clone(), Vec::new()),
        };
        let mut samples = Vec::new();
        let mut reports = Vec::new();
        let mut sample_idx = 0usize;
        let max_attempts = cfg.inference.max_rollout_attempts.max(1);

        for _ in 0..max_attempts {
            for _ in 0..cfg.inference.samples_per_task {
                let (mut rollout, report) = run_search_rollout(
                    &rollout_task,
                    cfg,
                    sample_idx,
                    engine,
                    verifier,
                    &executor,
                )?;
                // Always verify and attribute against the bare task.
                let report = if rollout_task.system_prompt != task.system_prompt {
                    rollout.task_id = task.id.clone();
                    rollout.prompt = task.prompt.clone();
                    verifier.verify(task, &rollout)
                } else {
                    report
                };
                sample_idx += 1;
                reports.push(report.clone());
                samples.push((rollout, report));
            }
            if !needs_dynamic_resample(&reports, cfg.training.algorithm) {
                break;
            }
        }

        if !used_skill_ids.is_empty() {
            let any_passed = reports.iter().any(|r| r.hard_pass);
            usage_log
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((used_skill_ids, any_passed));
        }

        Ok((task.clone(), samples))
    })?;
    Ok((
        groups,
        usage_log.into_inner().unwrap_or_else(|e| e.into_inner()),
    ))
}

/// Returns `true` when `backend` can execute preference-based RLHF alignment (`Dpo` or `Orpo`).
pub fn backend_supports_preference_alg(
    backend: TrainerBackend,
    algorithm: TrainerAlgorithm,
) -> bool {
    match backend {
        TrainerBackend::Mock | TrainerBackend::Soup | TrainerBackend::External => {
            matches!(algorithm, TrainerAlgorithm::Dpo | TrainerAlgorithm::Orpo)
        }
        TrainerBackend::Unsloth | TrainerBackend::Oumi | TrainerBackend::MlxLmLora => {
            algorithm == TrainerAlgorithm::Dpo
        }
        TrainerBackend::Lorasmith | TrainerBackend::Verl | TrainerBackend::Auto => false,
    }
}

fn map_trainer_backend(backend: TrainerBackend) -> hone_trainer::TrainerBackend {
    match backend {
        TrainerBackend::Auto => hone_trainer::TrainerBackend::Auto,
        TrainerBackend::Soup => hone_trainer::TrainerBackend::Soup,
        TrainerBackend::Unsloth => hone_trainer::TrainerBackend::Unsloth,
        TrainerBackend::Lorasmith => hone_trainer::TrainerBackend::Lorasmith,
        TrainerBackend::MlxLmLora => hone_trainer::TrainerBackend::MlxLmLora,
        TrainerBackend::Oumi => hone_trainer::TrainerBackend::Oumi,
        TrainerBackend::Verl => hone_trainer::TrainerBackend::Verl,
        TrainerBackend::External => hone_trainer::TrainerBackend::External,
        TrainerBackend::Mock => hone_trainer::TrainerBackend::Mock,
    }
}

fn map_train_algorithm(algorithm: TrainerAlgorithm) -> hone_trainer::TrainAlgorithm {
    match algorithm {
        TrainerAlgorithm::Rft => hone_trainer::TrainAlgorithm::Rft,
        TrainerAlgorithm::Dpo => hone_trainer::TrainAlgorithm::Dpo,
        TrainerAlgorithm::Grpo => hone_trainer::TrainAlgorithm::Grpo,
        TrainerAlgorithm::Orpo => hone_trainer::TrainAlgorithm::Orpo,
        TrainerAlgorithm::Ppo => hone_trainer::TrainAlgorithm::Ppo,
        TrainerAlgorithm::Dapo => hone_trainer::TrainAlgorithm::Dapo,
    }
}

fn map_quantization(quantization: QuantizationKind) -> hone_trainer::QuantizationKind {
    match quantization {
        QuantizationKind::None => hone_trainer::QuantizationKind::None,
        QuantizationKind::FourBit => hone_trainer::QuantizationKind::FourBit,
        QuantizationKind::EightBit => hone_trainer::QuantizationKind::EightBit,
    }
}

/// Counts accepted generations with an adapter in the active state's ancestry.
pub fn accepted_adapter_lineage_depth(
    entries: &[LedgerEntry],
    active: Option<&ActiveState>,
) -> usize {
    let Some(active) = active else {
        return 0;
    };
    let accepted_by_gen: HashMap<u64, &LedgerEntry> = entries
        .iter()
        .filter(|e| e.status == GenerationStatus::Accepted)
        .map(|e| (e.generation, e))
        .collect();

    if !accepted_by_gen.contains_key(&active.generation) {
        return usize::from(active.adapter_path.is_some());
    }

    let mut depth = 0usize;
    let mut visited = HashSet::new();
    let mut cursor = Some(active.generation);
    while let Some(gen_id) = cursor {
        if !visited.insert(gen_id) {
            break;
        }
        let Some(entry) = accepted_by_gen.get(&gen_id) else {
            break;
        };
        if entry.adapter_path.is_some() {
            depth += 1;
        }
        cursor = entry.parent_generation;
    }
    depth
}

/// Computes `(effective_lr, effective_epochs)` applying decay and `resumed_epochs` when resuming.
pub fn effective_training_schedule(
    cfg: &TrainingConfig,
    resuming: bool,
    lineage_depth: usize,
) -> (f64, usize) {
    if !resuming {
        return (cfg.learning_rate, cfg.epochs);
    }
    let exp = lineage_depth.min(i32::MAX as usize) as i32;
    let decayed = cfg.learning_rate * cfg.lr_decay_per_accepted.powi(exp);
    let effective_lr = decayed.max(cfg.min_learning_rate);
    let effective_epochs = cfg.resumed_epochs.unwrap_or(cfg.epochs);
    (effective_lr, effective_epochs)
}

/// Builds a concrete `hone_trainer::TrainJob` from hone configuration, hardware profile, and paths.
#[allow(clippy::too_many_arguments)]
pub fn build_train_job(
    cfg: &HoneConfig,
    hw: &HardwareProfile,
    lora_cap: LoraCapability,
    batch_path: &Path,
    output_adapter_dir: &Path,
    metrics_path: &Path,
    resume_adapter_dir: Option<PathBuf>,
    lineage_depth: usize,
) -> hone_trainer::TrainJob {
    let export_gguf_path = matches!(
        lora_cap,
        LoraCapability::RestartWithGguf | LoraCapability::OllamaModelfile
    )
    .then(|| output_adapter_dir.join("adapter.gguf"));

    let resolved_backend = match cfg.training.backend {
        TrainerBackend::Auto => hw.recommend_trainer_backend(),
        explicit => explicit,
    };
    let (python_bin, tool_bin) =
        RuntimeManager::new(&cfg.work_dir).resolve_trainer_bins(resolved_backend);
    let (effective_lr, effective_epochs) =
        effective_training_schedule(&cfg.training, resume_adapter_dir.is_some(), lineage_depth);

    hone_trainer::TrainJob {
        backend: map_trainer_backend(resolved_backend),
        algorithm: map_train_algorithm(cfg.training.algorithm),
        model_name: cfg.model.name.clone(),
        checkpoint_path: cfg.model.training_checkpoint_path().map(Path::to_path_buf),
        resume_adapter_dir,
        batch_path: batch_path.to_path_buf(),
        output_adapter_dir: output_adapter_dir.to_path_buf(),
        metrics_path: metrics_path.to_path_buf(),
        export_gguf_path,
        quantization: map_quantization(cfg.training.quantization),
        lora_rank: cfg.training.lora.rank,
        lora_alpha: cfg.training.lora.alpha,
        lora_dropout: cfg.training.lora.dropout,
        target_modules: cfg.training.lora.target_modules.clone(),
        learning_rate: effective_lr,
        epochs: effective_epochs,
        batch_size: cfg.training.batch_size,
        grad_accum_steps: cfg.training.grad_accum_steps,
        max_seq_len: cfg.training.max_seq_len,
        kl_beta: cfg.training.kl_beta,
        weight_decay: cfg.training.weight_decay,
        stream_layers: cfg.training.stream_layers,
        python_bin,
        tool_bin,
        external_cmd: cfg.training.external_cmd.clone(),
        extra_env: Default::default(),
    }
}

pub fn format_score_command(exe_path: &Path, config_path: &Path) -> String {
    format!(
        "{} __score --config {}",
        shell_quote_path(exe_path),
        shell_quote_path(config_path)
    )
}

/// Populates `HONE_SCORE_CMD` in `job.extra_env` when not already set in the environment or job.
pub fn inject_default_score_cmd(job: &mut hone_trainer::TrainJob, config_path: &Path) {
    if job
        .extra_env
        .get("HONE_SCORE_CMD")
        .is_some_and(|v| !v.trim().is_empty())
    {
        return;
    }
    if std::env::var("HONE_SCORE_CMD").is_ok_and(|v| !v.trim().is_empty()) {
        return;
    }

    let exe = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("hone"));
    let resolved_config = if config_path.is_absolute() {
        config_path.to_path_buf()
    } else if let Ok(cwd) = std::env::current_dir() {
        cwd.join(config_path)
    } else {
        config_path.to_path_buf()
    };
    job.extra_env.insert(
        "HONE_SCORE_CMD".to_string(),
        format_score_command(&exe, &resolved_config),
    );
}

fn shell_quote_path(path: &Path) -> String {
    let raw = path.to_string_lossy();
    let is_safe = !raw.is_empty()
        && raw
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '/' | '\\' | '.' | '_' | '-' | ':'));
    if is_safe {
        raw.into_owned()
    } else {
        format!("'{}'", raw.replace('\'', "'\\''"))
    }
}

pub struct Orchestrator<'a> {
    cfg: &'a HoneConfig,
    hw: &'a HardwareProfile,
    engine: &'a dyn InferenceEngine,
    verifier: &'a dyn VerifierPipeline,
    ledger: GenerationLedger,
    config_path: Option<PathBuf>,
    harness: Option<&'a dyn HarnessDriver>,
}

/// Restores active harness state and skill library files atomically from `state`'s snapshots.
/// If a snapshot path is `None`, the corresponding active file is removed if present.
pub fn restore_active_snapshots(cfg: &HoneConfig, state: &ActiveState) -> Result<()> {
    let active_harness = cfg.harness.resolved_state_path(&cfg.work_dir);
    restore_or_remove_file(state.harness_state_path.as_deref(), &active_harness)?;
    let active_skills = cfg.skills.resolved_library_path(&cfg.work_dir);
    restore_or_remove_file(state.skills_snapshot_path.as_deref(), &active_skills)?;
    Ok(())
}

fn restore_or_remove_file(snapshot: Option<&Path>, dest: &Path) -> Result<()> {
    if let Some(snap) = snapshot {
        if snap.is_file() {
            let bytes = fs::read(snap)
                .with_context(|| format!("failed to read snapshot {}", snap.display()))?;
            let parent = match dest.parent() {
                Some(p) if !p.as_os_str().is_empty() => p,
                _ => Path::new("."),
            };
            fs::create_dir_all(parent)
                .with_context(|| format!("failed to create directory {}", parent.display()))?;
            let mut tmp = NamedTempFile::new_in(parent)
                .with_context(|| format!("failed to create temp file in {}", parent.display()))?;
            tmp.write_all(&bytes)
                .with_context(|| format!("failed to write restored file {}", dest.display()))?;
            tmp.as_file()
                .sync_all()
                .with_context(|| format!("failed to sync restored file {}", dest.display()))?;
            tmp.persist(dest)
                .map_err(|e| e.error)
                .with_context(|| format!("failed to persist restored file {}", dest.display()))?;
            if let Ok(dir) = File::open(parent) {
                let _ = dir.sync_all();
            }
        }
    } else if dest.is_file() {
        let _ = fs::remove_file(dest);
    }
    Ok(())
}

impl<'a> Orchestrator<'a> {
    /// Creates an orchestrator and opens the generation ledger under `cfg.work_dir`.
    pub fn new(
        cfg: &'a HoneConfig,
        hw: &'a HardwareProfile,
        engine: &'a dyn InferenceEngine,
        verifier: &'a dyn VerifierPipeline,
    ) -> Result<Self> {
        let ledger = GenerationLedger::open(&cfg.work_dir)?;
        Ok(Self {
            cfg,
            hw,
            engine,
            verifier,
            ledger,
            config_path: None,
            harness: None,
        })
    }

    /// Associates a resolved config file path so training jobs inherit `HONE_SCORE_CMD`.
    pub fn with_config_path(mut self, config_path: impl Into<PathBuf>) -> Self {
        self.config_path = Some(config_path.into());
        self
    }

    /// Attaches a recursive harness driver for Harness² two-level evolution.
    pub fn with_harness(mut self, harness: &'a dyn HarnessDriver) -> Self {
        self.harness = Some(harness);
        self
    }

    /// Loads the active generation's eval reports if present, otherwise evaluates and records Gen 0.
    pub fn ensure_baseline(&self, eval_tasks: &[Task]) -> Result<Vec<VerificationReport>> {
        if let Some(active) = self.ledger.read_active()? {
            let active_eval_path = self
                .generation_dir(active.generation)
                .join("eval_reports.json");
            if active_eval_path.is_file() {
                return read_reports_json(&active_eval_path);
            }
        }

        let reports = evaluate_suite(self.cfg, eval_tasks, self.engine, self.verifier)?;
        let gen0_eval_path = self.generation_dir(0).join("eval_reports.json");
        write_json_atomic(&gen0_eval_path, &reports)?;

        if self.ledger.read_entries()?.is_empty() {
            let gen0_dir = self.generation_dir(0);
            let (harness_state_path, skills_snapshot_path) = if let Some(harness) = self.harness {
                harness.snapshot_initial(&gen0_dir)?
            } else {
                let s_path = self.cfg.skills.resolved_library_path(&self.cfg.work_dir);
                let s_snap = if self.cfg.skills.enabled && s_path.is_file() {
                    let lib = SkillLibrary::load(&s_path)?;
                    let dest = gen0_dir.join("skills_snapshot.jsonl");
                    lib.snapshot_to(&dest)?;
                    Some(dest)
                } else {
                    None
                };
                (None, s_snap)
            };
            let entry = LedgerEntry {
                generation: 0,
                parent_generation: None,
                status: GenerationStatus::Accepted,
                adapter_path: None,
                harness_state_path,
                skills_snapshot_path,
                config_hash: self.cfg.canonical_hash()?,
                metrics: aggregate_reports(&reports),
                notes: "baseline".to_string(),
                timestamp: Utc::now(),
            };
            self.ledger.record_generation(&entry)?;
        }

        Ok(reports)
    }

    /// Runs one end-to-end self-improvement generation step (rollout -> curate -> train -> gate).
    pub fn run_step(&self, max_train_tasks: Option<usize>) -> Result<StepSummary> {
        let mut train_tasks = load_tasks_jsonl(&self.cfg.data.train_tasks)?;
        let eval_tasks = load_tasks_jsonl(&self.cfg.data.eval_tasks)?;
        let baseline_reports = self.ensure_baseline(&eval_tasks)?;

        let curriculum_path = self.cfg.work_dir.join(CURRICULUM_FILENAME);
        let mut curriculum = CurriculumTracker::load(&curriculum_path)?;
        let gen_id = self.ledger.next_generation_id()?;
        let gen_dir = self.generation_dir(gen_id);
        let mut propose_stats = None;
        if self.cfg.data.propose_per_step > 0 {
            let domain = select_propose_domain(&train_tasks, gen_id);
            let evolve_seeds: Vec<Task> = train_tasks
                .iter()
                .filter(|t| {
                    curriculum
                        .get(&t.id)
                        .is_some_and(|s| s.attempts > 0 && s.ema_pass_rate >= 0.75)
                })
                .cloned()
                .collect();
            let mode = if evolve_seeds.is_empty() {
                ProposeMode::Scratch
            } else {
                ProposeMode::Mixed
            };
            let proposed = propose_tasks(
                &ProposeRequest {
                    count: self.cfg.data.propose_per_step,
                    domain,
                    mode,
                    seed_tasks: &train_tasks,
                    evolve_seeds: &evolve_seeds,
                    existing_train: &train_tasks,
                    existing_eval: &eval_tasks,
                    generation: gen_id,
                    verify_samples: self.cfg.inference.samples_per_task.min(4),
                    filter_frontier: true,
                },
                &self.cfg.inference,
                self.engine,
                self.verifier,
            )?;
            write_json_atomic(&gen_dir.join("propose_stats.json"), &proposed.stats)?;
            propose_stats = Some(proposed.stats);
            if !proposed.tasks.is_empty() {
                write_tasks_jsonl(&self.cfg.data.train_tasks, &proposed.tasks, true)?;
                train_tasks.extend(proposed.tasks);
            }
        }
        let prev_active = self.ledger.read_active()?;
        let prev_adapter = prev_active
            .as_ref()
            .and_then(|active| active.adapter_path.clone());

        let adapter_dir = gen_dir.join("adapter");
        let batch_path = gen_dir.join("batch_v2.json");
        let metrics_path = gen_dir.join("train_metrics.json");
        let retention_path = gen_dir.join("retention_report.json");
        let eval_path = gen_dir.join("eval_reports.json");

        let selected_tasks = curriculum.select_batch(&train_tasks, gen_id, max_train_tasks);
        let skills_path = self.cfg.skills.resolved_library_path(&self.cfg.work_dir);
        let mut skill_lib = if self.cfg.skills.enabled && self.harness.is_none() {
            Some(SkillLibrary::load(&skills_path)?)
        } else {
            None
        };
        let replay_pool = ReplayBuffer::load(&self.cfg.data.replay_buffer_path)?;
        let curation_opts = CurationOptions {
            min_unique_train_tasks: self.cfg.data.min_unique_train_tasks,
            min_batch_items: self.cfg.data.min_batch_items,
            max_rft_samples_per_task: self.cfg.training.max_rft_samples_per_task,
            hard_task_weight_multiplier: self.cfg.training.hard_task_weight_multiplier,
        };
        let mut skill_usage_log: Vec<(Vec<String>, bool)> = Vec::new();
        let (mut groups, initial_usage) = self.collect_wave(&selected_tasks, skill_lib.as_ref())?;
        skill_usage_log.extend(initial_usage);

        if curation_opts.min_unique_train_tasks > 0 || curation_opts.min_batch_items > 0 {
            let preview = curate_batch_v2_with_options(
                &groups,
                self.cfg.training.algorithm,
                &replay_pool,
                self.cfg.data.replay_ratio,
                gen_id,
                curation_opts,
            );
            let unique_after_replay = preview
                .batch
                .items
                .iter()
                .map(|i| i.task_id.as_str())
                .collect::<HashSet<_>>()
                .len();
            let total_after_replay = preview.batch.items.len();
            if unique_after_replay < curation_opts.min_unique_train_tasks
                || total_after_replay < curation_opts.min_batch_items
            {
                let picked_ids: HashSet<&str> =
                    selected_tasks.iter().map(|t| t.id.as_str()).collect();
                let remaining_tasks: Vec<Task> = train_tasks
                    .iter()
                    .filter(|t| !picked_ids.contains(t.id.as_str()))
                    .cloned()
                    .collect();
                if !remaining_tasks.is_empty() {
                    let needed_unique = curation_opts
                        .min_unique_train_tasks
                        .saturating_sub(unique_after_replay);
                    let needed_by_items = curation_opts
                        .min_batch_items
                        .saturating_sub(total_after_replay)
                        .div_ceil(self.cfg.inference.samples_per_task.max(1));
                    let extra_cap = max_train_tasks
                        .unwrap_or(remaining_tasks.len())
                        .min(remaining_tasks.len())
                        .max(1);
                    let extra_limit = needed_unique.max(needed_by_items).max(1).min(extra_cap);
                    let extra_tasks =
                        curriculum.select_batch(&remaining_tasks, gen_id, Some(extra_limit));
                    let (extra_groups, extra_usage) =
                        self.collect_wave(&extra_tasks, skill_lib.as_ref())?;
                    groups.extend(extra_groups);
                    skill_usage_log.extend(extra_usage);
                }
            }
        }
        curriculum.record_groups(gen_id, &groups);
        curriculum.save_atomic(&curriculum_path)?;

        let mut prev_harness_snap: Option<PathBuf> = None;
        let mut prev_skills_snap: Option<PathBuf> = None;
        let mut cand_harness_snap: Option<PathBuf> = None;
        let mut cand_skills_snap: Option<PathBuf> = None;
        let mut skills_stats: Option<SkillGenerationStats> = None;
        if let Some(harness) = self.harness {
            let (h_snap, s_snap) = harness.snapshot_initial(&gen_dir.join("pre_step"))?;
            prev_harness_snap = h_snap;
            prev_skills_snap = s_snap;
            let evo = harness.evolve_after_generation(&HarnessEvolutionRequest {
                generation: gen_id,
                gen_dir: &gen_dir,
                groups: &groups,
                heldout_train_tasks: &train_tasks,
                cfg: self.cfg,
                engine: self.engine,
                verifier: self.verifier,
            })?;
            cand_harness_snap = evo.harness_snapshot_path;
            cand_skills_snap = evo.skills_snapshot_path;
            skills_stats = evo.skills_stats;
        } else if let Some(lib) = skill_lib.as_mut() {
            if skills_path.is_file() {
                let pre_snap = gen_dir.join("pre_step").join("skills_snapshot.jsonl");
                SkillLibrary::load(&skills_path)?.snapshot_to(&pre_snap)?;
                prev_skills_snap = Some(pre_snap);
            }
            for (used_ids, passed) in &skill_usage_log {
                lib.record_usage(used_ids, gen_id, *passed);
            }
            let executor = DefaultToolExecutor::default();
            let mut promoted_any = 0usize;
            let mut stats = SkillGenerationStats::default();
            for (task, samples) in &groups {
                if promoted_any >= 2 {
                    break;
                }
                let Some((best_rollout, best_report)) = samples
                    .iter()
                    .filter(|(_, rep)| rep.hard_pass)
                    .max_by(|a, b| a.1.overall_reward.total_cmp(&b.1.overall_reward))
                else {
                    continue;
                };
                stats.attempted += 1;
                if let Some(mut candidate) = distill_candidate_skill(
                    task,
                    best_rollout,
                    best_report,
                    gen_id,
                    &self.cfg.inference,
                    self.engine,
                )? {
                    stats.distilled += 1;
                    let heldout: Vec<Task> = train_tasks
                        .iter()
                        .filter(|t| t.id != task.id)
                        .take(self.cfg.skills.transfer_eval_tasks)
                        .cloned()
                        .collect();
                    let outcome = evaluate_transfer_gate(
                        &candidate,
                        &heldout,
                        &self.cfg.inference,
                        self.engine,
                        self.verifier,
                        &executor,
                    )?;
                    if outcome.promoted {
                        candidate.status = SkillStatus::Active;
                        candidate.transfer_wins = outcome.improved_tasks as u64;
                        candidate.transfer_trials = outcome.evaluated_tasks as u64;
                        lib.upsert(candidate);
                        promoted_any += 1;
                        stats.promoted += 1;
                    } else {
                        stats.rejected_transfer += 1;
                    }
                }
            }
            stats.pruned = lib.prune(
                gen_id,
                self.cfg.skills.max_skills,
                self.cfg.skills.stale_after_generations,
                self.cfg.skills.min_transfer_win_rate,
            );
            stats.active_total = lib.active_skills().count();
            lib.save_atomic(&skills_path)?;
            let snap = gen_dir.join("skills_snapshot.jsonl");
            lib.snapshot_to(&snap)?;
            stats.write_json_atomic(&gen_dir.join("skills_stats.json"))?;
            cand_skills_snap = Some(snap);
            skills_stats = Some(stats);
        }

        let rlhf_enqueued = if self.cfg.rlhf.enabled {
            let queue_path = self.cfg.rlhf.resolved_queue_path(&self.cfg.work_dir);
            let ambiguous =
                extract_ambiguous_pairs(&groups, gen_id, self.cfg.rlhf.ambiguity_margin_max);
            ReviewQueue::enqueue_atomic(&queue_path, &ambiguous, self.cfg.rlhf.max_queue_items)?
        } else {
            0
        };

        let mut curation = curate_batch_v2_with_options(
            &groups,
            self.cfg.training.algorithm,
            &replay_pool,
            self.cfg.data.replay_ratio,
            gen_id,
            curation_opts,
        );

        let mut rlhf_consumed_ids: Vec<String> = Vec::new();
        let mut stage2_rlhf_pairs: Vec<crate::types::PreferencePair> = Vec::new();
        let rlhf_resolved_path = self.cfg.rlhf.resolved_preferences_path(&self.cfg.work_dir);
        let primary_consumes_prefs = matches!(
            self.cfg.training.algorithm,
            TrainerAlgorithm::Dpo | TrainerAlgorithm::Orpo
        );
        let resolved_backend = match self.cfg.training.backend {
            TrainerBackend::Auto => self.hw.recommend_trainer_backend(),
            explicit => explicit,
        };
        if self.cfg.rlhf.enabled && gen_id.is_multiple_of(self.cfg.rlhf.mix_every_n_generations) {
            let store = PreferenceStore::load(&rlhf_resolved_path)?;
            let (ids, pairs) = PreferenceStore::unconsumed_preferences(&store);
            if !pairs.is_empty() {
                if primary_consumes_prefs {
                    curation.batch.preferences.extend(pairs);
                    rlhf_consumed_ids = ids;
                } else if backend_supports_preference_alg(
                    resolved_backend,
                    self.cfg.rlhf.mix_algorithm,
                ) {
                    // Run a Stage-2 preference alignment job after Stage-1 (never burn labels on RFT/GRPO).
                    stage2_rlhf_pairs = pairs;
                    rlhf_consumed_ids = ids;
                }
            }
        }
        let rlhf_mixed = rlhf_consumed_ids.len();

        write_batch_v2_atomic(&curation.batch, &batch_path)?;
        ReplayBuffer::append_passing(
            &self.cfg.data.replay_buffer_path,
            &curation.batch.items,
            DEFAULT_REPLAY_MAX_ENTRIES,
        )?;

        if curation.batch.items.is_empty() && curation.batch.preferences.is_empty() {
            anyhow::bail!(
                "generation {gen_id} produced an empty training batch ({} rollouts, {} passing, {} zero-variance groups); increase inference.samples_per_task, enable inference.reflection_rounds, or add tasks with `hone propose`",
                curation.total_rollouts,
                curation.hard_pass_rollouts,
                curation.zero_variance_groups
            );
        }

        let ledger_entries = self.ledger.read_entries()?;
        let lineage_depth = accepted_adapter_lineage_depth(&ledger_entries, prev_active.as_ref());
        let mut job = build_train_job(
            self.cfg,
            self.hw,
            self.engine.lora_capability(),
            &batch_path,
            &adapter_dir,
            &metrics_path,
            prev_adapter.clone(),
            lineage_depth,
        );
        if let Some(config_path) = &self.config_path {
            inject_default_score_cmd(&mut job, config_path);
        }

        self.engine.prepare_for_training()?;
        let mut stage1_metrics = match hone_trainer::run_training_job(&job) {
            Ok(metrics) => metrics,
            Err(err) => {
                let _ = self.engine.resume_after_training(prev_adapter.as_deref());
                return Err(err);
            }
        };
        stage1_metrics.effective_lr = Some(job.learning_rate);
        stage1_metrics.effective_epochs = Some(job.epochs);
        stage1_metrics.lineage_depth = Some(lineage_depth);
        hone_trainer::write_metrics(&stage1_metrics, &metrics_path)?;

        let train_metrics = if !stage2_rlhf_pairs.is_empty() {
            let rlhf_batch = crate::types::TrainBatchV2 {
                version: 2,
                items: Vec::new(),
                preferences: stage2_rlhf_pairs,
            };
            let rlhf_batch_path = gen_dir.join("rlhf_batch_v2.json");
            let rlhf_adapter_dir = gen_dir.join("adapter_rlhf");
            let rlhf_metrics_path = gen_dir.join("rlhf_train_metrics.json");
            write_batch_v2_atomic(&rlhf_batch, &rlhf_batch_path)?;

            let mut rlhf_job = build_train_job(
                self.cfg,
                self.hw,
                self.engine.lora_capability(),
                &rlhf_batch_path,
                &rlhf_adapter_dir,
                &rlhf_metrics_path,
                Some(stage1_metrics.adapter_path.clone()),
                lineage_depth,
            );
            rlhf_job.algorithm = map_train_algorithm(self.cfg.rlhf.mix_algorithm);
            if let Some(config_path) = &self.config_path {
                inject_default_score_cmd(&mut rlhf_job, config_path);
            }

            match hone_trainer::run_training_job(&rlhf_job) {
                Ok(mut s2) => {
                    s2.effective_lr = Some(rlhf_job.learning_rate);
                    s2.effective_epochs = Some(rlhf_job.epochs);
                    s2.lineage_depth = Some(lineage_depth);
                    hone_trainer::write_metrics(&s2, &rlhf_metrics_path)?;
                    s2.steps += stage1_metrics.steps;
                    s2.samples_used += stage1_metrics.samples_used;
                    s2.duration_secs += stage1_metrics.duration_secs;
                    self.engine.resume_after_training(Some(&s2.adapter_path))?;
                    s2
                }
                Err(err) => {
                    let _ = self.engine.resume_after_training(prev_adapter.as_deref());
                    return Err(err);
                }
            }
        } else {
            self.engine
                .resume_after_training(Some(&stage1_metrics.adapter_path))?;
            stage1_metrics
        };

        let mut train_metrics = train_metrics;
        let candidate_reports = evaluate_suite(self.cfg, &eval_tasks, self.engine, self.verifier)?;
        write_json_atomic(&eval_path, &candidate_reports)?;

        let mut decision =
            RetentionGate::evaluate_reports(&self.cfg.gate, &baseline_reports, &candidate_reports);
        RetentionGate::write_report_json(&decision, &retention_path)?;

        let baseline_metrics = aggregate_reports(&baseline_reports);
        let mut candidate_metrics = aggregate_reports(&candidate_reports);
        let mut merged_accepted_alpha: Option<f64> = None;

        if !decision.accepted {
            if let (Some(alpha), Some(prev_adapter_path)) = (
                self.cfg.training.near_miss_merge_alpha,
                prev_adapter.as_deref(),
            ) {
                let drop = (-decision.hard_pass_delta).max(0.0);
                if drop <= self.cfg.training.near_miss_max_drop + 1e-12 {
                    let merged_dir = gen_dir.join("adapter_merged");
                    match hone_trainer::safetensors_io::merge_lora_adapters_linear(
                        prev_adapter_path,
                        &train_metrics.adapter_path,
                        &merged_dir,
                        alpha,
                    ) {
                        Ok(_) => {
                            let merged_gguf = merged_dir.join("adapter.gguf");
                            hone_trainer::gguf::export_lora_gguf(
                                &merged_dir,
                                &merged_gguf,
                                None,
                                Some(self.cfg.training.lora.alpha),
                                self.cfg.model.training_checkpoint_path(),
                                Some(&self.cfg.model.name),
                                hone_trainer::gguf::GgufDtype::F16,
                            )?;
                            self.engine.resume_after_training(Some(&merged_dir))?;
                            let merged_reports =
                                evaluate_suite(self.cfg, &eval_tasks, self.engine, self.verifier)?;
                            let merged_decision = RetentionGate::evaluate_reports(
                                &self.cfg.gate,
                                &baseline_reports,
                                &merged_reports,
                            );
                            if merged_decision.accepted {
                                write_json_atomic(&eval_path, &merged_reports)?;
                                RetentionGate::write_report_json(
                                    &merged_decision,
                                    &retention_path,
                                )?;
                                train_metrics.adapter_path = merged_dir;
                                train_metrics.gguf_path = Some(merged_gguf);
                                let note = format!("near-miss merged (alpha={alpha:.3})");
                                train_metrics.notes = if train_metrics.notes.is_empty() {
                                    note
                                } else {
                                    format!("{}; {note}", train_metrics.notes)
                                };
                                hone_trainer::write_metrics(&train_metrics, &metrics_path)?;
                                decision = merged_decision;
                                candidate_metrics = aggregate_reports(&merged_reports);
                                merged_accepted_alpha = Some(alpha);
                            } else {
                                write_json_atomic(
                                    &gen_dir.join("eval_reports_merged.json"),
                                    &merged_reports,
                                )?;
                                RetentionGate::write_report_json(
                                    &merged_decision,
                                    &gen_dir.join("retention_report_merged.json"),
                                )?;
                                decision.reasons.push(format!(
                                    "near-miss merge (alpha={alpha:.3}) also rejected: {}",
                                    merged_decision.reasons.join("; ")
                                ));
                            }
                        }
                        Err(err) => {
                            decision
                                .reasons
                                .push(format!("near-miss merge (alpha={alpha:.3}) failed: {err}"));
                        }
                    }
                }
            }
        }

        let parent_generation = prev_active.as_ref().map(|a| a.generation);
        let config_hash = self.cfg.canonical_hash()?;

        if decision.accepted {
            let notes = match merged_accepted_alpha {
                Some(alpha) => format!(
                    "accepted via near-miss merge alpha={alpha:.3} (delta={:+.4})",
                    decision.overall_delta
                ),
                None => format!("accepted (delta={:+.4})", decision.overall_delta),
            };
            let entry = LedgerEntry {
                generation: gen_id,
                parent_generation,
                status: GenerationStatus::Accepted,
                adapter_path: Some(train_metrics.adapter_path.clone()),
                harness_state_path: cand_harness_snap,
                skills_snapshot_path: cand_skills_snap,
                config_hash,
                metrics: candidate_metrics.clone(),
                notes,
                timestamp: Utc::now(),
            };
            self.ledger.record_generation(&entry)?;
            if !rlhf_consumed_ids.is_empty() {
                PreferenceStore::mark_consumed(&rlhf_resolved_path, &rlhf_consumed_ids, gen_id)?;
            }
        } else {
            self.engine.resume_after_training(prev_adapter.as_deref())?;
            if let Some(harness) = self.harness {
                let _ = harness
                    .restore_snapshots(prev_harness_snap.as_deref(), prev_skills_snap.as_deref());
            } else if self.cfg.skills.enabled {
                let _ = restore_or_remove_file(prev_skills_snap.as_deref(), &skills_path);
            }
            let entry = LedgerEntry {
                generation: gen_id,
                parent_generation,
                status: GenerationStatus::Failed,
                adapter_path: Some(train_metrics.adapter_path.clone()),
                harness_state_path: cand_harness_snap,
                skills_snapshot_path: cand_skills_snap,
                config_hash,
                metrics: candidate_metrics.clone(),
                notes: decision.reasons.join("; "),
                timestamp: Utc::now(),
            };
            self.ledger.record_generation(&entry)?;
        }

        Ok(StepSummary {
            generation: gen_id,
            accepted: decision.accepted,
            curation,
            train_metrics,
            decision,
            baseline_metrics,
            candidate_metrics,
            propose_stats,
            skills_stats,
            rlhf_enqueued,
            rlhf_mixed,
        })
    }

    fn collect_wave(
        &self,
        tasks: &[Task],
        skill_lib: Option<&SkillLibrary>,
    ) -> Result<(Vec<RolloutGroup>, SkillUsageLog)> {
        if let Some(harness) = self.harness {
            let executor = DefaultToolExecutor::default();
            let groups = run_parallel(tasks, self.cfg.inference.concurrency, |_, task| {
                let mut samples = Vec::new();
                let mut reports = Vec::new();
                let mut sample_idx = 0usize;
                let mut group_task = task.clone();
                let max_attempts = self.cfg.inference.max_rollout_attempts.max(1);
                for _ in 0..max_attempts {
                    for _ in 0..self.cfg.inference.samples_per_task {
                        let outcome = harness.run_task_with_harness(
                            task,
                            self.cfg,
                            sample_idx,
                            self.engine,
                            self.verifier,
                            &executor,
                        )?;
                        if !self.cfg.harness.distill_to_bare_model {
                            if let Some(eff) = outcome.effective_task {
                                group_task = eff;
                            }
                        }
                        sample_idx += 1;
                        reports.push(outcome.report.clone());
                        samples.push((outcome.rollout, outcome.report));
                    }
                    if !needs_dynamic_resample(&reports, self.cfg.training.algorithm) {
                        break;
                    }
                }
                Ok((group_task, samples))
            })?;
            Ok((groups, Vec::new()))
        } else {
            collect_train_groups_tracking_skills(
                self.cfg,
                tasks,
                self.engine,
                self.verifier,
                skill_lib,
            )
        }
    }

    fn generation_dir(&self, generation: u64) -> PathBuf {
        self.cfg
            .work_dir
            .join("generations")
            .join(format!("gen_{generation}"))
    }
}

fn read_reports_json(path: &Path) -> Result<Vec<VerificationReport>> {
    let raw = fs::read_to_string(path)
        .with_context(|| format!("failed to read eval reports {}", path.display()))?;
    serde_json::from_str(&raw)
        .with_context(|| format!("failed to parse eval reports {}", path.display()))
}

fn write_json_atomic<T: Serialize + ?Sized>(path: &Path, value: &T) -> Result<()> {
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    fs::create_dir_all(parent)
        .with_context(|| format!("failed to create directory {}", parent.display()))?;

    let mut json = serde_json::to_string_pretty(value)
        .with_context(|| format!("failed to serialize JSON for {}", path.display()))?;
    json.push('\n');

    let mut tmp = NamedTempFile::new_in(parent)
        .with_context(|| format!("failed to create temp file in {}", parent.display()))?;
    tmp.write_all(json.as_bytes())
        .with_context(|| format!("failed to write temp file for {}", path.display()))?;
    tmp.as_file()
        .sync_all()
        .with_context(|| format!("failed to sync temp file for {}", path.display()))?;
    tmp.persist(path)
        .map_err(|e| e.error)
        .with_context(|| format!("failed to persist {}", path.display()))?;

    if let Ok(dir) = File::open(parent) {
        let _ = dir.sync_all();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::config::InferenceBackendKind;
    use crate::inference::{GenerateResponse, MockInferenceEngine};
    use crate::types::split_think_and_answer;
    use tempfile::TempDir;

    struct StubJsonVerifier;

    impl VerifierPipeline for StubJsonVerifier {
        fn verify(&self, task: &Task, rollout: &Rollout) -> VerificationReport {
            let (_think, answer, unclosed) = split_think_and_answer(&rollout.raw_output);
            let starts_with_think = rollout.raw_output.trim_start().starts_with("<think>");
            let valid_json = serde_json::from_str::<serde_json::Value>(&answer).is_ok();
            let passed =
                starts_with_think && !unclosed && valid_json && rollout.tool_calls.is_empty();
            let reward = if passed { 1.0 } else { 0.0 };

            VerificationReport {
                task_id: task.id.clone(),
                overall_reward: reward,
                hard_pass: passed,
                outcomes: Vec::new(),
                sub_metrics: BTreeMap::from([("strict_if.score".to_string(), reward)]),
            }
        }
    }

    struct RegressingAfterTrainEngine {
        normal: MockInferenceEngine,
        regressed: MockInferenceEngine,
        use_regressed: Mutex<bool>,
    }

    impl RegressingAfterTrainEngine {
        fn new() -> Self {
            Self {
                normal: MockInferenceEngine::with_regress(None, false),
                regressed: MockInferenceEngine::with_regress(None, true),
                use_regressed: Mutex::new(false),
            }
        }

        fn active_adapter(&self) -> Option<PathBuf> {
            self.normal.active_adapter()
        }
    }

    impl InferenceEngine for RegressingAfterTrainEngine {
        fn name(&self) -> &str {
            "mock_regress_after_train"
        }

        fn lora_capability(&self) -> LoraCapability {
            self.normal.lora_capability()
        }

        fn health_check(&self) -> Result<()> {
            self.normal.health_check()
        }

        fn generate(&self, req: &crate::inference::GenerateRequest) -> Result<GenerateResponse> {
            if *self.use_regressed.lock().unwrap_or_else(|e| e.into_inner()) {
                self.regressed.generate(req)
            } else {
                self.normal.generate(req)
            }
        }

        fn prepare_for_training(&self) -> Result<()> {
            self.normal.prepare_for_training()
        }

        fn resume_after_training(&self, adapter_dir: Option<&Path>) -> Result<()> {
            *self.use_regressed.lock().unwrap_or_else(|e| e.into_inner()) = adapter_dir.is_some();
            self.normal.resume_after_training(adapter_dir)
        }
    }

    fn make_task(id: &str) -> Task {
        Task {
            id: id.to_string(),
            domain: Default::default(),
            prompt: format!("Return JSON for {id}"),
            system_prompt: None,
            messages: Vec::new(),
            tools: Vec::new(),
            constraints: Default::default(),
            sandbox: None,
            metadata: serde_json::Value::Null,
        }
    }

    fn write_tasks_jsonl(path: &Path, tasks: &[Task]) {
        let mut payload = String::new();
        for task in tasks {
            payload.push_str(&serde_json::to_string(task).unwrap());
            payload.push('\n');
        }
        fs::write(path, payload).unwrap();
    }

    fn test_config(root: &Path) -> HoneConfig {
        use crate::config::{DataConfig, InferenceConfig, TrainingConfig};
        let work_dir = root.join(".hone");
        HoneConfig {
            work_dir: work_dir.clone(),
            data: DataConfig {
                train_tasks: root.join("train.jsonl"),
                eval_tasks: root.join("eval.jsonl"),
                replay_buffer_path: work_dir.join("replay.jsonl"),
                ..Default::default()
            },
            inference: InferenceConfig {
                backend: InferenceBackendKind::Mock,
                concurrency: 2,
                ..Default::default()
            },
            training: TrainingConfig {
                backend: TrainerBackend::Mock,
                algorithm: TrainerAlgorithm::Rft,
                ..Default::default()
            },
            ..Default::default()
        }
    }

    fn test_hw() -> HardwareProfile {
        HardwareProfile::from_components("linux", "x86_64", 8, 32_768, 24_576, vec![], false)
    }

    #[test]
    fn select_task_batch_starts_at_zero_and_wraps_deterministically() {
        let tasks: Vec<Task> = (0..5).map(|i| make_task(&format!("t{i}"))).collect();
        let ids = |batch: Vec<Task>| -> Vec<String> { batch.into_iter().map(|t| t.id).collect() };

        assert_eq!(ids(select_task_batch(&tasks, 1, Some(2))), vec!["t0", "t1"]);
        assert_eq!(ids(select_task_batch(&tasks, 2, Some(2))), vec!["t2", "t3"]);
        assert_eq!(ids(select_task_batch(&tasks, 3, Some(2))), vec!["t4", "t0"]);
        assert_eq!(ids(select_task_batch(&tasks, 4, Some(2))), vec!["t1", "t2"]);
        assert!(select_task_batch(&[], 1, Some(2)).is_empty());
    }

    #[test]
    fn run_step_accepts_improved_candidate_and_writes_artifacts() {
        let dir = TempDir::new().unwrap();
        let cfg = test_config(dir.path());
        let hw = test_hw();
        write_tasks_jsonl(&cfg.data.train_tasks, &[make_task("t0"), make_task("t1")]);
        write_tasks_jsonl(&cfg.data.eval_tasks, &[make_task("t0"), make_task("t1")]);

        let engine = MockInferenceEngine::with_regress(None, false);
        let verifier = StubJsonVerifier;
        let orchestrator = Orchestrator::new(&cfg, &hw, &engine, &verifier).unwrap();

        let summary = orchestrator.run_step(None).unwrap();
        assert_eq!(summary.generation, 1);
        assert!(summary.accepted);
        assert!(summary.decision.accepted);
        assert!((summary.baseline_metrics.mean_reward - 0.5).abs() < 1e-9);
        assert!((summary.candidate_metrics.mean_reward - 1.0).abs() < 1e-9);

        let gen1 = cfg.work_dir.join("generations/gen_1");
        assert!(gen1.join("batch_v2.json").is_file());
        assert!(gen1.join("retention_report.json").is_file());
        assert!(gen1.join("adapter/adapter_model.safetensors").is_file());
        assert!(cfg.data.replay_buffer_path.is_file());

        let ledger = GenerationLedger::open(&cfg.work_dir).unwrap();
        let entries = ledger.read_entries().unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].generation, 0);
        assert_eq!(entries[0].status, GenerationStatus::Accepted);
        assert_eq!(entries[1].generation, 1);
        assert_eq!(entries[1].status, GenerationStatus::Accepted);
        assert_eq!(ledger.read_active().unwrap().unwrap().generation, 1);
    }

    #[test]
    fn run_step_rejects_regressed_candidate_and_rolls_back_adapter() {
        let dir = TempDir::new().unwrap();
        let cfg = test_config(dir.path());
        let hw = test_hw();
        let tasks = [make_task("t0"), make_task("t1")];
        write_tasks_jsonl(&cfg.data.train_tasks, &tasks);
        write_tasks_jsonl(&cfg.data.eval_tasks, &tasks);

        let engine = RegressingAfterTrainEngine::new();
        let verifier = StubJsonVerifier;
        let orchestrator = Orchestrator::new(&cfg, &hw, &engine, &verifier).unwrap();

        let summary = orchestrator.run_step(None).unwrap();
        assert_eq!(summary.generation, 1);
        assert!(!summary.accepted);
        assert!(!summary.decision.accepted);
        assert!((summary.baseline_metrics.mean_reward - 0.5).abs() < 1e-9);
        assert!((summary.candidate_metrics.mean_reward - 0.0).abs() < 1e-9);
        assert_eq!(engine.active_adapter(), None);

        let ledger = GenerationLedger::open(&cfg.work_dir).unwrap();
        let active = ledger.read_active().unwrap().unwrap();
        assert_eq!(active.generation, 0);
        assert_eq!(active.adapter_path, None);

        let entries = ledger.read_entries().unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[1].generation, 1);
        assert_eq!(entries[1].status, GenerationStatus::Failed);
    }

    #[test]
    fn build_train_job_filters_inference_only_checkpoints() {
        let hw = test_hw();
        let batch = Path::new("batch.json");
        let adapter_dir = Path::new("adapter");
        let metrics = Path::new("metrics.json");

        for ext_path in ["models/base.gguf", "models/base.hgn"] {
            let mut cfg = HoneConfig::default();
            cfg.model.checkpoint_path = Some(PathBuf::from(ext_path));
            let job = build_train_job(
                &cfg,
                &hw,
                LoraCapability::RestartWithGguf,
                batch,
                adapter_dir,
                metrics,
                None,
                0,
            );
            assert_eq!(job.checkpoint_path, None);
        }

        let mut cfg = HoneConfig::default();
        cfg.model.checkpoint_path = Some(PathBuf::from("models/hf-checkpoint"));
        cfg.model.inference_path = Some(PathBuf::from("models/base.gguf"));
        let job = build_train_job(
            &cfg,
            &hw,
            LoraCapability::RestartWithGguf,
            batch,
            adapter_dir,
            metrics,
            None,
            0,
        );
        assert_eq!(
            job.checkpoint_path,
            Some(PathBuf::from("models/hf-checkpoint"))
        );
    }

    #[test]
    fn reflection_distills_verified_fix_without_leaking_critique_transcript() {
        struct ReflectOnceEngine;

        impl InferenceEngine for ReflectOnceEngine {
            fn name(&self) -> &str {
                "reflect_once"
            }

            fn lora_capability(&self) -> LoraCapability {
                LoraCapability::None
            }

            fn health_check(&self) -> Result<()> {
                Ok(())
            }

            fn generate(
                &self,
                req: &crate::inference::GenerateRequest,
            ) -> Result<GenerateResponse> {
                let saw_feedback = req
                    .messages
                    .iter()
                    .any(|m| m.role == "user" && m.content.contains("Verification failed"));
                let raw_output = if saw_feedback {
                    "<think>fixed</think>{\"ok\":true}".to_string()
                } else {
                    "<think>oops</think>not json".to_string()
                };
                Ok(GenerateResponse {
                    raw_output,
                    tool_calls: Vec::new(),
                    mean_logprob: None,
                    token_ids: None,
                    token_logprobs: None,
                })
            }
        }

        let dir = TempDir::new().unwrap();
        let mut cfg = test_config(dir.path());
        cfg.inference.reflection_rounds = 1;
        let task = make_task("refl_1");
        let engine = ReflectOnceEngine;
        let verifier = StubJsonVerifier;
        let executor = DefaultToolExecutor::default();

        let (rollout, report) =
            run_rollout_with_reflection(&task, &cfg, 0, &engine, &verifier, &executor).unwrap();
        assert!(report.hard_pass);
        assert_eq!(rollout.task_id, "refl_1");
        assert_eq!(rollout.prompt, task.prompt);
        assert!(rollout.transcript.is_empty());
        assert!(rollout.raw_output.contains("{\"ok\":true}"));
    }

    #[test]
    fn select_propose_domain_rotates_distinct_domains() {
        let mut t1 = make_task("a");
        t1.domain = crate::types::TaskDomain::StrictIf;
        let mut t2 = make_task("b");
        t2.domain = crate::types::TaskDomain::StrictIf;
        let mut t3 = make_task("c");
        t3.domain = crate::types::TaskDomain::Code;
        let tasks = vec![t1, t2, t3];
        assert_eq!(
            select_propose_domain(&tasks, 1),
            crate::types::TaskDomain::StrictIf
        );
        assert_eq!(
            select_propose_domain(&tasks, 2),
            crate::types::TaskDomain::Code
        );
        assert_eq!(
            select_propose_domain(&tasks, 3),
            crate::types::TaskDomain::StrictIf
        );
    }

    #[test]
    fn rebuild_clean_tool_transcript_strips_critique_and_keeps_tool_turns() {
        let task = make_task("tu_refl");
        let reflected = vec![
            ChatMessage::new("user", task.prompt.clone()),
            ChatMessage::new("assistant", "bad draft"),
            ChatMessage::new("user", "Verification failed"),
            ChatMessage::assistant_tool_calls(
                "",
                vec![crate::types::ToolCallRecord {
                    id: Some("c1".into()),
                    name: "search".into(),
                    arguments: "{}".into(),
                }],
            ),
            ChatMessage::tool_result("c1", "search", "ok"),
            ChatMessage::new("assistant", "final"),
        ];
        let clean = rebuild_clean_tool_transcript(&task, 3, &reflected);
        assert_eq!(clean.len(), 4);
        assert_eq!(clean[0].role, "user");
        assert_eq!(clean[0].content, task.prompt);
        assert_eq!(clean[1].role, "assistant");
        assert_eq!(clean[1].tool_calls.len(), 1);
        assert_eq!(clean[2].role, "tool");
        assert_eq!(clean[3].role, "assistant");
        assert_eq!(clean[3].content, "final");
    }

    #[test]
    fn build_train_job_resolves_isolated_runtime_binaries() {
        let dir = tempfile::tempdir().unwrap();
        let hone_dir = dir.path().join(".hone");
        let rt = RuntimeManager::new(&hone_dir);
        let soup_bin = rt.venv_tool("soup", "soup");
        let lorasmith_bin = rt.native_bin("lorasmith");
        fs::create_dir_all(soup_bin.parent().unwrap()).unwrap();
        fs::create_dir_all(lorasmith_bin.parent().unwrap()).unwrap();
        fs::write(&soup_bin, b"soup").unwrap();
        fs::write(&lorasmith_bin, b"lorasmith").unwrap();

        let hw = test_hw();
        let mut cfg = HoneConfig {
            work_dir: hone_dir,
            ..Default::default()
        };
        cfg.training.backend = TrainerBackend::Soup;
        let soup_job = build_train_job(
            &cfg,
            &hw,
            LoraCapability::RestartWithAdapterDir,
            Path::new("batch.json"),
            Path::new("adapter"),
            Path::new("metrics.json"),
            None,
            0,
        );
        assert_eq!(soup_job.python_bin, None);
        assert_eq!(soup_job.tool_bin, Some(soup_bin));

        cfg.training.backend = TrainerBackend::Lorasmith;
        let lorasmith_job = build_train_job(
            &cfg,
            &hw,
            LoraCapability::RestartWithAdapterDir,
            Path::new("batch.json"),
            Path::new("adapter"),
            Path::new("metrics.json"),
            None,
            0,
        );
        assert_eq!(lorasmith_job.python_bin, None);
        assert_eq!(lorasmith_job.tool_bin, Some(lorasmith_bin));
    }

    #[test]
    fn inject_default_score_cmd_sets_hook_and_preserves_explicit_override() {
        let hw = test_hw();
        let cfg = HoneConfig::default();
        let mut job = build_train_job(
            &cfg,
            &hw,
            LoraCapability::RestartWithAdapterDir,
            Path::new("batch.json"),
            Path::new("adapter"),
            Path::new("metrics.json"),
            None,
            0,
        );

        let spaced = Path::new("/tmp/my proj/hone.yaml");
        let cmd = format_score_command(Path::new("/usr/local/bin/hone"), spaced);
        assert_eq!(
            cmd,
            "/usr/local/bin/hone __score --config '/tmp/my proj/hone.yaml'"
        );

        inject_default_score_cmd(&mut job, Path::new("/tmp/demo/hone.yaml"));
        if !std::env::var("HONE_SCORE_CMD").is_ok_and(|v| !v.trim().is_empty()) {
            let injected = job
                .extra_env
                .get("HONE_SCORE_CMD")
                .expect("expected auto-injected HONE_SCORE_CMD");
            assert!(injected.contains("__score --config /tmp/demo/hone.yaml"));
        }

        job.extra_env
            .insert("HONE_SCORE_CMD".to_string(), "custom-scorer".to_string());
        inject_default_score_cmd(&mut job, Path::new("/tmp/other/hone.yaml"));
        assert_eq!(
            job.extra_env.get("HONE_SCORE_CMD").map(String::as_str),
            Some("custom-scorer")
        );
    }

    #[test]
    fn rft_runs_stage2_rlhf_and_preserves_labels_on_rejection() {
        let dir = TempDir::new().unwrap();
        let train_path = dir.path().join("train.jsonl");
        let eval_path = dir.path().join("eval.jsonl");
        let work_dir = dir.path().join(".hone");
        let tasks = [make_task("t0"), make_task("t1")];
        write_tasks_jsonl(&train_path, &tasks);
        write_tasks_jsonl(&eval_path, &tasks);
        let task = &tasks[0];

        let mut cfg = HoneConfig {
            work_dir: work_dir.clone(),
            ..Default::default()
        };
        cfg.data.train_tasks = train_path;
        cfg.data.eval_tasks = eval_path;
        cfg.data.replay_buffer_path = work_dir.join("replay.jsonl");
        cfg.inference.backend = InferenceBackendKind::Mock;
        cfg.inference.samples_per_task = 2;
        cfg.training.backend = TrainerBackend::Mock;
        cfg.training.algorithm = TrainerAlgorithm::Rft;
        cfg.rlhf.enabled = true;
        cfg.rlhf.mix_every_n_generations = 1;
        cfg.rlhf.mix_algorithm = TrainerAlgorithm::Dpo;

        let resolved_path = cfg.rlhf.resolved_preferences_path(&work_dir);
        let pref = crate::rlhf::ResolvedPreference {
            review_id: "rev_s2".into(),
            preference: crate::types::PreferencePair {
                task_id: "t1".into(),
                prompt: task.prompt.clone(),
                system_prompt: None,
                messages: Vec::new(),
                chosen: "<think>ok</think>{\"a\":1}".into(),
                rejected: "bad".into(),
                chosen_reward: 1.0,
                rejected_reward: 0.0,
                margin: 1.0,
            },
            labeler: "human".into(),
            resolved_at: Utc::now(),
            consumed_generation: None,
        };
        PreferenceStore::save_atomic(&resolved_path, &[pref]).unwrap();

        let hw = test_hw();
        let verifier = StubJsonVerifier;

        // Rejected generation must NOT mark human labels as consumed.
        let bad_engine = RegressingAfterTrainEngine::new();
        let orch_fail = Orchestrator::new(&cfg, &hw, &bad_engine, &verifier).unwrap();
        let s_fail = orch_fail.run_step(None).unwrap();
        assert!(!s_fail.accepted);
        assert!(work_dir
            .join("generations/gen_1/rlhf_batch_v2.json")
            .is_file());
        assert!(work_dir
            .join("generations/gen_1/rlhf_train_metrics.json")
            .is_file());
        let after_fail = PreferenceStore::load(&resolved_path).unwrap();
        assert_eq!(after_fail[0].consumed_generation, None);

        // Accepted generation marks labels consumed.
        let good_engine = MockInferenceEngine::with_regress(None, false);
        let orch_ok = Orchestrator::new(&cfg, &hw, &good_engine, &verifier).unwrap();
        let s_ok = orch_ok.run_step(None).unwrap();
        assert!(s_ok.accepted);
        assert_eq!(s_ok.rlhf_mixed, 1);
        let after_ok = PreferenceStore::load(&resolved_path).unwrap();
        assert_eq!(after_ok[0].consumed_generation, Some(s_ok.generation));
    }

    #[test]
    fn effective_training_schedule_decays_and_clamps_only_when_resuming() {
        let cfg = crate::config::TrainingConfig {
            learning_rate: 1e-4,
            epochs: 2,
            lr_decay_per_accepted: 0.5,
            min_learning_rate: 2e-5,
            resumed_epochs: Some(1),
            ..Default::default()
        };

        // Not resuming: ignores decay and resumed_epochs.
        assert_eq!(effective_training_schedule(&cfg, false, 3), (1e-4, 2));

        // Resuming at depth 1: 1e-4 * 0.5 = 5e-5, epochs = 1.
        let (lr1, ep1) = effective_training_schedule(&cfg, true, 1);
        assert!((lr1 - 5e-5).abs() < 1e-12);
        assert_eq!(ep1, 1);

        // Resuming at depth 2: 1e-4 * 0.25 = 2.5e-5.
        let (lr2, ep2) = effective_training_schedule(&cfg, true, 2);
        assert!((lr2 - 2.5e-5).abs() < 1e-12);
        assert_eq!(ep2, 1);

        // Resuming at depth 3: 1.25e-5 clamped to min_learning_rate (2e-5).
        let (lr3, _) = effective_training_schedule(&cfg, true, 3);
        assert!((lr3 - 2e-5).abs() < 1e-12);

        // resumed_epochs: None falls back to epochs.
        let cfg_none = crate::config::TrainingConfig {
            resumed_epochs: None,
            ..cfg
        };
        assert_eq!(effective_training_schedule(&cfg_none, true, 1).1, 2);
    }

    #[test]
    fn accepted_adapter_lineage_depth_counts_only_accepted_ancestors_with_adapters() {
        let mk = |generation: u64,
                  parent: Option<u64>,
                  status: GenerationStatus,
                  adapter: Option<&str>| LedgerEntry {
            generation,
            parent_generation: parent,
            status,
            adapter_path: adapter.map(PathBuf::from),
            harness_state_path: None,
            skills_snapshot_path: None,
            config_hash: "h".into(),
            metrics: AggregatedMetrics::default(),
            notes: String::new(),
            timestamp: Utc::now(),
        };
        let active_at = |generation: u64, adapter: Option<&str>| ActiveState {
            generation,
            adapter_path: adapter.map(PathBuf::from),
            harness_state_path: None,
            skills_snapshot_path: None,
            updated_at: Utc::now(),
        };

        let entries = vec![
            mk(0, None, GenerationStatus::Accepted, None),
            mk(1, Some(0), GenerationStatus::Accepted, Some("g1")),
            mk(2, Some(1), GenerationStatus::Failed, Some("g2")),
            mk(3, Some(1), GenerationStatus::Accepted, Some("g3")),
        ];

        assert_eq!(accepted_adapter_lineage_depth(&entries, None), 0);
        assert_eq!(
            accepted_adapter_lineage_depth(&entries, Some(&active_at(0, None))),
            0
        );
        assert_eq!(
            accepted_adapter_lineage_depth(&entries, Some(&active_at(1, Some("g1")))),
            1
        );
        assert_eq!(
            accepted_adapter_lineage_depth(&entries, Some(&active_at(3, Some("g3")))),
            2
        );

        // Step run persists effective schedule telemetry to train_metrics.json.
        let dir = TempDir::new().unwrap();
        let cfg = test_config(dir.path());
        let hw = test_hw();
        write_tasks_jsonl(&cfg.data.train_tasks, &[make_task("t0"), make_task("t1")]);
        write_tasks_jsonl(&cfg.data.eval_tasks, &[make_task("t0"), make_task("t1")]);
        let engine = MockInferenceEngine::with_regress(None, false);
        let verifier = StubJsonVerifier;
        let orch = Orchestrator::new(&cfg, &hw, &engine, &verifier).unwrap();
        let summary = orch.run_step(None).unwrap();
        assert_eq!(summary.train_metrics.lineage_depth, Some(0));
        assert_eq!(
            summary.train_metrics.effective_lr,
            Some(cfg.training.learning_rate)
        );
        assert_eq!(
            summary.train_metrics.effective_epochs,
            Some(cfg.training.epochs)
        );
        let persisted =
            hone_trainer::read_metrics(&cfg.work_dir.join("generations/gen_1/train_metrics.json"))
                .unwrap();
        assert_eq!(persisted.lineage_depth, Some(0));
        assert_eq!(persisted.effective_lr, Some(cfg.training.learning_rate));
        assert_eq!(persisted.effective_epochs, Some(cfg.training.epochs));
    }

    #[test]
    fn diversity_guard_draws_extra_mini_wave_when_replay_insufficient() {
        let dir = TempDir::new().unwrap();
        let mut cfg = test_config(dir.path());
        cfg.data.min_unique_train_tasks = 2;
        cfg.data.min_batch_items = 0;
        let hw = test_hw();
        write_tasks_jsonl(
            &cfg.data.train_tasks,
            &[make_task("t0"), make_task("t1"), make_task("t2")],
        );
        write_tasks_jsonl(&cfg.data.eval_tasks, &[make_task("t0"), make_task("t1")]);

        let engine = MockInferenceEngine::with_regress(None, false);
        let verifier = StubJsonVerifier;
        let orch = Orchestrator::new(&cfg, &hw, &engine, &verifier).unwrap();

        let summary = orch.run_step(Some(1)).unwrap();
        assert!(
            summary.curation.fresh_unique_tasks >= 2,
            "expected >= 2 fresh unique tasks, got {}",
            summary.curation.fresh_unique_tasks
        );
    }

    #[test]
    fn near_miss_merge_accepts_passing_and_rejects_failing_merged_adapter() {
        struct NearMissEngine {
            active: Mutex<Option<PathBuf>>,
            accept_merged: bool,
            normal: MockInferenceEngine,
            regressed: MockInferenceEngine,
        }

        impl InferenceEngine for NearMissEngine {
            fn name(&self) -> &str {
                "near_miss"
            }

            fn lora_capability(&self) -> LoraCapability {
                LoraCapability::RestartWithGguf
            }

            fn health_check(&self) -> Result<()> {
                Ok(())
            }

            fn generate(
                &self,
                req: &crate::inference::GenerateRequest,
            ) -> Result<GenerateResponse> {
                let active = self
                    .active
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone();
                let is_cand = active
                    .as_deref()
                    .and_then(|p| p.file_name())
                    .is_some_and(|n| n == "adapter")
                    && active
                        .as_deref()
                        .is_some_and(|p| p.to_string_lossy().contains("gen_2"));
                let is_merged = active
                    .as_deref()
                    .and_then(|p| p.file_name())
                    .is_some_and(|n| n == "adapter_merged");

                if is_cand || (is_merged && !self.accept_merged) {
                    self.regressed.generate(req)
                } else {
                    self.normal.generate(req)
                }
            }

            fn resume_after_training(&self, adapter_dir: Option<&Path>) -> Result<()> {
                *self.active.lock().unwrap_or_else(|e| e.into_inner()) =
                    adapter_dir.map(Path::to_path_buf);
                self.normal.resume_after_training(adapter_dir)
            }
        }

        for accept_merged in [true, false] {
            let dir = TempDir::new().unwrap();
            let mut cfg = test_config(dir.path());
            cfg.training.near_miss_merge_alpha = Some(0.5);
            cfg.training.near_miss_max_drop = 1.0;
            let hw = test_hw();
            let tasks = [make_task("t0"), make_task("t1")];
            write_tasks_jsonl(&cfg.data.train_tasks, &tasks);
            write_tasks_jsonl(&cfg.data.eval_tasks, &tasks);

            let engine = NearMissEngine {
                active: Mutex::new(None),
                accept_merged,
                normal: MockInferenceEngine::with_regress(None, false),
                regressed: MockInferenceEngine::with_regress(None, true),
            };
            let verifier = StubJsonVerifier;
            let orch = Orchestrator::new(&cfg, &hw, &engine, &verifier).unwrap();

            // Gen 1 accepted -> establishes prev_adapter at gen_1/adapter.
            let s1 = orch.run_step(None).unwrap();
            assert!(s1.accepted);
            let prev_adapter = s1.train_metrics.adapter_path.clone();

            // Gen 2 raw adapter regresses -> triggers near-miss merge into adapter_merged.
            let s2 = orch.run_step(None).unwrap();
            let merged_dir = cfg.work_dir.join("generations/gen_2/adapter_merged");
            assert!(merged_dir.join("adapter_model.safetensors").is_file());
            assert!(merged_dir.join("adapter.gguf").is_file());

            let ledger = GenerationLedger::open(&cfg.work_dir).unwrap();
            let active = ledger.read_active().unwrap().unwrap();
            if accept_merged {
                assert!(s2.accepted);
                assert_eq!(s2.train_metrics.adapter_path, merged_dir);
                assert_eq!(active.generation, 2);
                assert_eq!(active.adapter_path, Some(merged_dir));
            } else {
                assert!(!s2.accepted);
                assert_eq!(active.generation, 1);
                assert_eq!(active.adapter_path, Some(prev_adapter.clone()));
                assert_eq!(
                    engine
                        .active
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .clone(),
                    Some(prev_adapter)
                );
            }
        }
    }

    #[test]
    fn skills_stats_persisted_with_rejected_transfer_candidates() {
        let dir = TempDir::new().unwrap();
        let mut cfg = test_config(dir.path());
        cfg.skills.enabled = true;
        let hw = test_hw();
        let tasks = [make_task("t0"), make_task("t1")];
        write_tasks_jsonl(&cfg.data.train_tasks, &tasks);
        write_tasks_jsonl(&cfg.data.eval_tasks, &tasks);

        let engine = MockInferenceEngine::with_regress(None, false);
        let verifier = StubJsonVerifier;
        let orch = Orchestrator::new(&cfg, &hw, &engine, &verifier).unwrap();

        let summary = orch.run_step(None).unwrap();
        let stats = summary
            .skills_stats
            .expect("skills_stats should be populated when skills enabled");
        assert!(stats.attempted >= 1);
        assert!(stats.distilled >= 1);
        assert!(stats.rejected_transfer >= 1);
        assert_eq!(stats.promoted, 0);
        assert_eq!(stats.active_total, 0);

        let stats_path = cfg.work_dir.join("generations/gen_1/skills_stats.json");
        assert!(stats_path.is_file());
        let raw = std::fs::read_to_string(&stats_path).unwrap();
        let persisted: SkillGenerationStats = serde_json::from_str(&raw).unwrap();
        assert_eq!(persisted, stats);
    }
}
