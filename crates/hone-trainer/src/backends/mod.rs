#![forbid(unsafe_code)]

pub mod external;
pub mod lorasmith;
pub mod mlx_lm_lora;
pub mod mock;
pub mod oumi;
pub mod soup;
pub mod unsloth;
pub mod verl;

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use anyhow::{bail, Context, Result};
use regex::Regex;
use serde_json::Value;

use crate::gguf::{export_lora_gguf, GgufDtype};
use crate::protocol::{write_atomic_bytes, TrainAlgorithm, TrainJob, TrainMetrics, TrainerBackend};

#[derive(Debug, Clone)]
pub struct CommandLog {
    pub combined_output: String,
    pub log_path: PathBuf,
}

fn tail_chars(s: &str, max_chars: usize) -> &str {
    match s.char_indices().rev().nth(max_chars.saturating_sub(1)) {
        Some((idx, _)) => &s[idx..],
        None => s,
    }
}

/// Spawn a subprocess, capture stdout/stderr, atomically save to `log_path`, and check exit status.
pub fn run_command_capture(
    bin: &Path,
    args: &[String],
    cwd: Option<&Path>,
    env: &BTreeMap<String, String>,
    log_path: &Path,
) -> Result<CommandLog> {
    let mut cmd = Command::new(bin);
    cmd.args(args);
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }
    cmd.envs(env);

    let output = cmd
        .output()
        .with_context(|| format!("failed to spawn {}", bin.display()))?;

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let combined_output = match (stdout.is_empty(), stderr.is_empty()) {
        (true, true) => String::new(),
        (false, true) => stdout.into_owned(),
        (true, false) => stderr.into_owned(),
        (false, false) => format!("{stdout}\n{stderr}"),
    };

    write_atomic_bytes(log_path, combined_output.as_bytes())?;

    if !output.status.success() {
        let code = output
            .status
            .code()
            .map_or_else(|| "signal".to_string(), |c| c.to_string());
        let tail = tail_chars(combined_output.trim(), 400);
        bail!(
            "command {} failed with exit code {code}: {tail}",
            bin.display()
        );
    }

    Ok(CommandLog {
        combined_output,
        log_path: log_path.to_path_buf(),
    })
}

fn parse_trainer_state(path: &Path) -> (Option<f64>, Option<usize>) {
    let Ok(raw) = fs::read_to_string(path) else {
        return (None, None);
    };
    let Ok(val) = serde_json::from_str::<Value>(&raw) else {
        return (None, None);
    };

    let global_step = val
        .get("global_step")
        .and_then(Value::as_u64)
        .map(|s| s as usize);

    let mut loss = None;
    let mut history_step = None;
    if let Some(history) = val.get("log_history").and_then(Value::as_array) {
        for entry in history.iter().rev() {
            let entry_loss = entry
                .get("train_loss")
                .or_else(|| entry.get("loss"))
                .and_then(Value::as_f64)
                .filter(|v| v.is_finite());
            if entry_loss.is_some() {
                loss = entry_loss;
                history_step = entry
                    .get("step")
                    .and_then(Value::as_u64)
                    .map(|s| s as usize);
                break;
            }
        }
    }

    (loss, global_step.or(history_step))
}

fn latest_checkpoint_state_path(output_dir: &Path) -> Option<PathBuf> {
    let entries = fs::read_dir(output_dir).ok()?;
    let mut checkpoints: Vec<(usize, PathBuf)> = entries
        .filter_map(|entry| {
            let path = entry.ok()?.path();
            if !path.is_dir() {
                return None;
            }
            let name = path.file_name()?.to_str()?;
            let step = name.strip_prefix("checkpoint-")?.parse::<usize>().ok()?;
            let state = path.join("trainer_state.json");
            state.is_file().then_some((step, state))
        })
        .collect();
    checkpoints.sort_by_key(|(step, _)| *step);
    checkpoints.pop().map(|(_, path)| path)
}

fn regex_capture<T: std::str::FromStr>(re: &Regex, line: &str) -> Option<T> {
    re.captures(line)?.get(1)?.as_str().parse::<T>().ok()
}

/// Extract `(loss, steps)` from `trainer_state.json` or stdout/stderr logs without fabricating values.
pub fn parse_loss_from_output(output: &str, output_dir: &Path) -> (Option<f64>, Option<usize>) {
    static RE_QUOTED_LOSS: OnceLock<Regex> = OnceLock::new();
    static RE_TRAIN_LOSS_EQ: OnceLock<Regex> = OnceLock::new();
    static RE_TRAIN_LOSS_SP: OnceLock<Regex> = OnceLock::new();
    static RE_LOSS_SP: OnceLock<Regex> = OnceLock::new();
    static RE_LOSS_EQ: OnceLock<Regex> = OnceLock::new();
    static RE_GLOBAL_STEP: OnceLock<Regex> = OnceLock::new();
    static RE_ITER_STEP: OnceLock<Regex> = OnceLock::new();
    static RE_STEP_FRAC: OnceLock<Regex> = OnceLock::new();
    static RE_STEP_EQ: OnceLock<Regex> = OnceLock::new();

    let (mut loss, mut steps) = parse_trainer_state(&output_dir.join("trainer_state.json"));
    if loss.is_none() || steps.is_none() {
        if let Some(ckpt_state) = latest_checkpoint_state_path(output_dir) {
            let (ckpt_loss, ckpt_steps) = parse_trainer_state(&ckpt_state);
            loss = loss.or(ckpt_loss);
            steps = steps.or(ckpt_steps);
        }
    }

    if loss.is_some() && steps.is_some() {
        return (loss, steps);
    }

    let loss_patterns = [
        RE_QUOTED_LOSS.get_or_init(|| {
            Regex::new(r#"['"]loss['"]\s*:\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"#).unwrap()
        }),
        RE_TRAIN_LOSS_EQ.get_or_init(|| {
            Regex::new(r"\btrain_loss\s*[=:]\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)").unwrap()
        }),
        RE_TRAIN_LOSS_SP.get_or_init(|| {
            Regex::new(r"\bTrain\s+loss\s+([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)").unwrap()
        }),
        RE_LOSS_SP
            .get_or_init(|| Regex::new(r"\bloss\s+([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)").unwrap()),
        RE_LOSS_EQ.get_or_init(|| {
            Regex::new(r"\bloss\s*[=:]\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)").unwrap()
        }),
    ];
    let step_patterns = [
        RE_GLOBAL_STEP.get_or_init(|| Regex::new(r"\bglobal_step\s*[=:]\s*(\d+)").unwrap()),
        RE_ITER_STEP.get_or_init(|| Regex::new(r"\bIter\s+(\d+)\s*:").unwrap()),
        RE_STEP_FRAC.get_or_init(|| Regex::new(r"\bStep\s+(\d+)/\d+\b").unwrap()),
        RE_STEP_EQ.get_or_init(|| Regex::new(r"\bstep\s*[=:]\s*(\d+)").unwrap()),
    ];

    for line in output.lines().rev() {
        if loss.is_none() {
            loss = loss_patterns
                .iter()
                .find_map(|re| regex_capture::<f64>(re, line).filter(|v| v.is_finite()));
        }
        if steps.is_none() {
            steps = step_patterns
                .iter()
                .find_map(|re| regex_capture::<usize>(re, line));
        }
        if loss.is_some() && steps.is_some() {
            break;
        }
    }

    (loss, steps)
}

/// Export the trained LoRA adapter to GGUF (`F16`) when `job.export_gguf_path` is set.
pub fn maybe_export_gguf(job: &TrainJob, adapter_dir: &Path) -> Result<Option<PathBuf>> {
    let Some(gguf_out) = &job.export_gguf_path else {
        return Ok(None);
    };
    export_lora_gguf(
        adapter_dir,
        gguf_out,
        None,
        Some(job.lora_alpha),
        job.checkpoint_path.as_deref(),
        Some(&job.model_name),
        GgufDtype::F16,
    )?;
    Ok(Some(gguf_out.clone()))
}

/// Return the local checkpoint path string when configured, otherwise the HuggingFace model name.
pub fn model_source(job: &TrainJob) -> String {
    job.checkpoint_path
        .as_ref()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| job.model_name.clone())
}

pub(crate) fn algorithm_name(algorithm: TrainAlgorithm) -> &'static str {
    match algorithm {
        TrainAlgorithm::Rft => "rft",
        TrainAlgorithm::Dpo => "dpo",
        TrainAlgorithm::Grpo => "grpo",
        TrainAlgorithm::Orpo => "orpo",
        TrainAlgorithm::Ppo => "ppo",
        TrainAlgorithm::Dapo => "dapo",
    }
}

/// Execute a concrete `TrainJob` against its configured backend.
pub fn run_training_job(job: &TrainJob) -> Result<TrainMetrics> {
    match job.backend {
        TrainerBackend::Mock => mock::run(job),
        TrainerBackend::Soup => soup::run(job),
        TrainerBackend::Unsloth => unsloth::run(job),
        TrainerBackend::Lorasmith => lorasmith::run(job),
        TrainerBackend::MlxLmLora => mlx_lm_lora::run(job),
        TrainerBackend::Oumi => oumi::run(job),
        TrainerBackend::Verl => verl::run(job),
        TrainerBackend::External => external::run(job),
        TrainerBackend::Auto => {
            bail!("TrainerBackend::Auto must be resolved to a concrete backend before execution")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parse_loss_from_trainer_state_and_checkpoints() {
        let dir = tempfile::tempdir().unwrap();
        let state = json!({
            "global_step": 25,
            "log_history": [
                {"loss": 1.1, "step": 10},
                {"train_loss": 0.42, "step": 25}
            ]
        });
        write_atomic_bytes(
            &dir.path().join("trainer_state.json"),
            serde_json::to_vec(&state).unwrap().as_slice(),
        )
        .unwrap();

        assert_eq!(
            parse_loss_from_output("", dir.path()),
            (Some(0.42), Some(25))
        );

        let ckpt_dir = tempfile::tempdir().unwrap();
        let ckpt_state = json!({
            "global_step": 100,
            "log_history": [{"loss": 0.25, "step": 100}]
        });
        write_atomic_bytes(
            &ckpt_dir.path().join("checkpoint-50/trainer_state.json"),
            br#"{"global_step": 50, "log_history": [{"loss": 0.9}]}"#,
        )
        .unwrap();
        write_atomic_bytes(
            &ckpt_dir.path().join("checkpoint-100/trainer_state.json"),
            serde_json::to_vec(&ckpt_state).unwrap().as_slice(),
        )
        .unwrap();
        assert_eq!(
            parse_loss_from_output("", ckpt_dir.path()),
            (Some(0.25), Some(100))
        );
    }

    #[test]
    fn parse_loss_from_log_patterns_and_absent() {
        let dir = tempfile::tempdir().unwrap();

        let hf_log = "step 1\n{'loss': 0.512, 'epoch': 0.5}\n{'loss': 0.345, 'epoch': 1.0}\n";
        assert_eq!(
            parse_loss_from_output(hf_log, dir.path()),
            (Some(0.345), None)
        );

        let mlx_log = "Iter 6: Train loss 2.10, It/sec 3.4\nIter 12: Train loss 1.23, It/sec 3.5\n";
        assert_eq!(
            parse_loss_from_output(mlx_log, dir.path()),
            (Some(1.23), Some(12))
        );

        let kv_log = "global_step=40 train_loss=0.1875\n";
        assert_eq!(
            parse_loss_from_output(kv_log, dir.path()),
            (Some(0.1875), Some(40))
        );

        let ls_log = "Step    10/10  loss 0.432  0m00s left\n";
        assert_eq!(
            parse_loss_from_output(ls_log, dir.path()),
            (Some(0.432), Some(10))
        );

        assert_eq!(
            parse_loss_from_output("training finished cleanly\n", dir.path()),
            (None, None)
        );
    }
}
