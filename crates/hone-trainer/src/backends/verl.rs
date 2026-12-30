#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Result};

use crate::backends::soup::locate_adapter_dir;
use crate::backends::{
    algorithm_name, maybe_export_gguf, model_source, parse_loss_from_output, run_command_capture,
};
use crate::exporters::export_rl_prompts_jsonl;
use crate::protocol::{load_batch, write_metrics, TrainAlgorithm, TrainJob, TrainMetrics};

/// Map a `TrainAlgorithm` to the veRL advantage estimator (`grpo` or `dapo`).
pub fn verl_adv_estimator(alg: TrainAlgorithm) -> Result<&'static str> {
    match alg {
        TrainAlgorithm::Grpo => Ok("grpo"),
        TrainAlgorithm::Dapo => Ok("dapo"),
        _ => bail!("verl backend supports only grpo and dapo; got '{:?}'", alg),
    }
}

/// Build CLI override arguments for `python -m verl.trainer.main_ppo`.
pub fn build_verl_args(job: &TrainJob, prompts_path: &Path) -> Result<Vec<String>> {
    let est = verl_adv_estimator(job.algorithm)?;
    Ok(vec![
        "-m".to_string(),
        "verl.trainer.main_ppo".to_string(),
        format!("algorithm.adv_estimator={est}"),
        format!("algorithm.kl_ctrl.kl_coef={}", job.kl_beta),
        format!("actor_rollout_ref.model.path={}", model_source(job)),
        format!("actor_rollout_ref.model.lora_rank={}", job.lora_rank),
        format!("actor_rollout_ref.model.lora_alpha={}", job.lora_alpha),
        format!("actor_rollout_ref.actor.optim.lr={}", job.learning_rate),
        format!("data.train_files={}", prompts_path.display()),
        format!("data.train_batch_size={}", job.batch_size),
        format!("data.max_prompt_length={}", job.max_seq_len),
        format!("trainer.total_epochs={}", job.epochs),
        format!(
            "trainer.default_local_dir={}",
            job.output_adapter_dir.display()
        ),
    ])
}

/// Execute a GRPO or DAPO training job via `python -m verl.trainer.main_ppo`.
pub fn run(job: &TrainJob) -> Result<TrainMetrics> {
    let start = Instant::now();
    let prompts_path = job.output_adapter_dir.join("verl_prompts.jsonl");
    let args = build_verl_args(job, &prompts_path)?;

    let batch = load_batch(&job.batch_path)?;
    let summary = export_rl_prompts_jsonl(&batch, &prompts_path)?;

    let python = job
        .python_bin
        .clone()
        .or_else(|| job.tool_bin.clone())
        .unwrap_or_else(|| PathBuf::from("python3"));
    let log = run_command_capture(
        &python,
        &args,
        None,
        &job.extra_env,
        &job.output_adapter_dir.join("verl.log"),
    )?;

    let adapter_dir = locate_adapter_dir(&job.output_adapter_dir);
    let (parsed_loss, parsed_steps) =
        parse_loss_from_output(&log.combined_output, &job.output_adapter_dir);
    let gguf_path = maybe_export_gguf(job, &adapter_dir)?;

    let metrics = TrainMetrics {
        backend: "verl".to_string(),
        algorithm: algorithm_name(job.algorithm).to_string(),
        steps: parsed_steps.unwrap_or(0),
        samples_used: summary.samples_written,
        loss: parsed_loss,
        adapter_path: adapter_dir,
        gguf_path,
        trainable_params: None,
        vram_saved_bytes: None,
        effective_lr: Some(job.learning_rate),
        effective_epochs: Some(job.epochs),
        lineage_depth: None,
        duration_secs: start.elapsed().as_secs_f64(),
        notes: String::new(),
    };
    write_metrics(&metrics, &job.metrics_path)?;
    Ok(metrics)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use crate::protocol::{QuantizationKind, TrainerBackend};

    use super::*;

    fn sample_job(dir: &Path, algorithm: TrainAlgorithm) -> TrainJob {
        TrainJob {
            backend: TrainerBackend::Verl,
            algorithm,
            model_name: "Qwen/Qwen2.5-7B-Instruct".to_string(),
            checkpoint_path: None,
            resume_adapter_dir: None,
            batch_path: dir.join("batch.json"),
            output_adapter_dir: dir.join("out"),
            metrics_path: dir.join("metrics.json"),
            export_gguf_path: None,
            quantization: QuantizationKind::FourBit,
            lora_rank: 16,
            lora_alpha: 32.0,
            lora_dropout: 0.05,
            target_modules: vec!["q_proj".to_string(), "v_proj".to_string()],
            learning_rate: 1e-5,
            epochs: 2,
            batch_size: 8,
            grad_accum_steps: 4,
            max_seq_len: 1024,
            kl_beta: 0.04,
            weight_decay: 0.01,
            stream_layers: false,
            python_bin: None,
            tool_bin: None,
            external_cmd: None,
            extra_env: BTreeMap::new(),
        }
    }

    #[test]
    fn build_verl_args_grpo_dapo_and_rejections() {
        let dir = tempfile::tempdir().unwrap();
        let prompts = dir.path().join("verl_prompts.jsonl");

        let grpo =
            build_verl_args(&sample_job(dir.path(), TrainAlgorithm::Grpo), &prompts).unwrap();
        assert_eq!(grpo[0], "-m");
        assert_eq!(grpo[1], "verl.trainer.main_ppo");
        assert!(grpo.contains(&"algorithm.adv_estimator=grpo".to_string()));
        assert!(grpo.contains(&"actor_rollout_ref.model.lora_rank=16".to_string()));

        let dapo =
            build_verl_args(&sample_job(dir.path(), TrainAlgorithm::Dapo), &prompts).unwrap();
        assert!(dapo.contains(&"algorithm.adv_estimator=dapo".to_string()));
        assert!(dapo.contains(&format!("data.train_files={}", prompts.display())));

        for bad in [
            TrainAlgorithm::Rft,
            TrainAlgorithm::Dpo,
            TrainAlgorithm::Orpo,
            TrainAlgorithm::Ppo,
        ] {
            assert!(build_verl_args(&sample_job(dir.path(), bad), &prompts).is_err());
        }
    }
}
