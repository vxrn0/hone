#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Result};

use crate::backends::{
    algorithm_name, maybe_export_gguf, model_source, parse_loss_from_output, run_command_capture,
};
use crate::exporters::{
    export_dpo_jsonl, export_rft_jsonl, export_rl_prompts_jsonl, DpoFormat, SftFormat,
};
use crate::protocol::{
    load_batch, write_metrics, QuantizationKind, TrainAlgorithm, TrainJob, TrainMetrics,
};

/// Map a `TrainAlgorithm` to the `mlx_lm_lora.train --train-mode` value.
pub fn mlx_train_mode(alg: TrainAlgorithm) -> Result<&'static str> {
    match alg {
        TrainAlgorithm::Rft => Ok("sft"),
        TrainAlgorithm::Dpo => Ok("dpo"),
        TrainAlgorithm::Orpo => Ok("orpo"),
        TrainAlgorithm::Grpo => Ok("grpo"),
        TrainAlgorithm::Ppo => Ok("ppo"),
        TrainAlgorithm::Dapo => bail!(
            "mlx_lm_lora backend does not support algorithm 'dapo' (supported: rft/sft, dpo, orpo, grpo, ppo)"
        ),
    }
}

/// Compute total training iterations from sample count, batch size, and epochs.
pub fn compute_iters(samples: usize, batch_size: usize, epochs: usize) -> usize {
    samples
        .div_ceil(batch_size.max(1))
        .saturating_mul(epochs.max(1))
        .max(1)
}

/// Build CLI arguments for `python -m mlx_lm_lora.train`.
pub fn build_mlx_args(job: &TrainJob, data_dir: &Path, iters: usize) -> Result<Vec<String>> {
    let mode = mlx_train_mode(job.algorithm)?;

    let mut args = vec![
        "-m".to_string(),
        "mlx_lm_lora.train".to_string(),
        "--model".to_string(),
        model_source(job),
        "--train".to_string(),
        "--train-mode".to_string(),
        mode.to_string(),
        "--data".to_string(),
        data_dir.display().to_string(),
        "--adapter-path".to_string(),
        job.output_adapter_dir.display().to_string(),
        "--batch-size".to_string(),
        job.batch_size.to_string(),
        "--iters".to_string(),
        iters.to_string(),
        "--learning-rate".to_string(),
        job.learning_rate.to_string(),
        "--max-seq-length".to_string(),
        job.max_seq_len.to_string(),
        "--grad-accumulation-steps".to_string(),
        job.grad_accum_steps.to_string(),
    ];

    if job.quantization == QuantizationKind::FourBit {
        args.push("--load-in-4bits".to_string());
    }
    if matches!(
        job.algorithm,
        TrainAlgorithm::Dpo | TrainAlgorithm::Orpo | TrainAlgorithm::Grpo | TrainAlgorithm::Ppo
    ) {
        args.push("--beta".to_string());
        args.push(job.kl_beta.to_string());
    }
    if let Some(resume_file) = job
        .resume_adapter_dir
        .as_deref()
        .map(|d| d.join("adapters.safetensors"))
        .filter(|p| p.is_file())
    {
        args.push("--resume-adapter-file".to_string());
        args.push(resume_file.display().to_string());
    }

    Ok(args)
}

fn has_peft_safetensors(dir: &Path) -> bool {
    dir.join("adapter_model.safetensors").is_file() || dir.join("adapter.safetensors").is_file()
}

/// Execute a training job with `mlx_lm_lora` on Apple Silicon (`sft`, `dpo`, `orpo`, `grpo`, `ppo`).
pub fn run(job: &TrainJob) -> Result<TrainMetrics> {
    let start = Instant::now();
    let _mode = mlx_train_mode(job.algorithm)?;

    let batch = load_batch(&job.batch_path)?;
    let data_dir = job.output_adapter_dir.join("mlx_data");
    let train_path = data_dir.join("train.jsonl");

    let summary = match job.algorithm {
        TrainAlgorithm::Rft => export_rft_jsonl(&batch, &train_path, SftFormat::ChatMl)?,
        TrainAlgorithm::Dpo | TrainAlgorithm::Orpo => {
            export_dpo_jsonl(&batch, &train_path, DpoFormat::Text, 1e-4)?
        }
        TrainAlgorithm::Grpo | TrainAlgorithm::Ppo => export_rl_prompts_jsonl(&batch, &train_path)?,
        TrainAlgorithm::Dapo => unreachable!("validated by mlx_train_mode"),
    };

    let iters = compute_iters(summary.samples_written, job.batch_size, job.epochs);
    let args = build_mlx_args(job, &data_dir, iters)?;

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
        &job.output_adapter_dir.join("mlx_lm_lora.log"),
    )?;

    let (parsed_loss, parsed_steps) =
        parse_loss_from_output(&log.combined_output, &job.output_adapter_dir);

    let (gguf_path, notes) = if job.export_gguf_path.is_some() {
        if has_peft_safetensors(&job.output_adapter_dir) {
            (
                maybe_export_gguf(job, &job.output_adapter_dir)?,
                String::new(),
            )
        } else {
            (
                None,
                "skipped GGUF export: MLX adapter format lacks PEFT safetensors".to_string(),
            )
        }
    } else {
        (None, String::new())
    };

    let metrics = TrainMetrics {
        backend: "mlx_lm_lora".to_string(),
        algorithm: algorithm_name(job.algorithm).to_string(),
        steps: parsed_steps.unwrap_or(iters),
        samples_used: summary.samples_written,
        loss: parsed_loss,
        adapter_path: job.output_adapter_dir.clone(),
        gguf_path,
        trainable_params: None,
        vram_saved_bytes: None,
        effective_lr: Some(job.learning_rate),
        effective_epochs: Some(job.epochs),
        lineage_depth: None,
        duration_secs: start.elapsed().as_secs_f64(),
        notes,
    };
    write_metrics(&metrics, &job.metrics_path)?;
    Ok(metrics)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use crate::protocol::{write_atomic_bytes, TrainerBackend};

    use super::*;

    fn sample_job(dir: &Path, algorithm: TrainAlgorithm) -> TrainJob {
        TrainJob {
            backend: TrainerBackend::MlxLmLora,
            algorithm,
            model_name: "mlx-community/Qwen2.5-7B-Instruct-4bit".to_string(),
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
            learning_rate: 1e-4,
            epochs: 2,
            batch_size: 4,
            grad_accum_steps: 2,
            max_seq_len: 2048,
            kl_beta: 0.05,
            weight_decay: 0.01,
            stream_layers: false,
            python_bin: None,
            tool_bin: None,
            external_cmd: None,
            extra_env: BTreeMap::new(),
        }
    }

    #[test]
    fn mlx_train_mode_mappings_and_dapo_rejection() {
        assert_eq!(mlx_train_mode(TrainAlgorithm::Rft).unwrap(), "sft");
        assert_eq!(mlx_train_mode(TrainAlgorithm::Dpo).unwrap(), "dpo");
        assert_eq!(mlx_train_mode(TrainAlgorithm::Orpo).unwrap(), "orpo");
        assert_eq!(mlx_train_mode(TrainAlgorithm::Grpo).unwrap(), "grpo");
        assert_eq!(mlx_train_mode(TrainAlgorithm::Ppo).unwrap(), "ppo");
        assert!(mlx_train_mode(TrainAlgorithm::Dapo).is_err());
    }

    #[test]
    fn compute_iters_handles_rounding_and_zero_bounds() {
        assert_eq!(compute_iters(0, 4, 2), 1);
        assert_eq!(compute_iters(5, 2, 1), 3);
        assert_eq!(compute_iters(10, 4, 3), 9);
        assert_eq!(compute_iters(7, 0, 0), 7);
    }

    #[test]
    fn build_mlx_args_flags_and_conditional_resume() {
        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("mlx_data");
        let resume_dir = dir.path().join("prev_mlx");

        let mut rft_job = sample_job(dir.path(), TrainAlgorithm::Rft);
        rft_job.resume_adapter_dir = Some(resume_dir.clone());
        let rft_args = build_mlx_args(&rft_job, &data_dir, 10).unwrap();
        assert!(rft_args.starts_with(&["-m".to_string(), "mlx_lm_lora.train".to_string()]));
        assert!(rft_args.contains(&"--load-in-4bits".to_string()));
        assert!(!rft_args.contains(&"--beta".to_string()));
        assert!(!rft_args.contains(&"--resume-adapter-file".to_string()));

        let resume_file = resume_dir.join("adapters.safetensors");
        write_atomic_bytes(&resume_file, b"mlx").unwrap();

        let mut dpo_job = sample_job(dir.path(), TrainAlgorithm::Dpo);
        dpo_job.quantization = QuantizationKind::None;
        dpo_job.resume_adapter_dir = Some(resume_dir);
        let dpo_args = build_mlx_args(&dpo_job, &data_dir, 12).unwrap();
        assert!(!dpo_args.contains(&"--load-in-4bits".to_string()));
        assert!(dpo_args.windows(2).any(|w| w == ["--beta", "0.05"]));
        assert!(dpo_args
            .windows(2)
            .any(|w| w == ["--resume-adapter-file", &resume_file.display().to_string()]));

        let grpo_job = sample_job(dir.path(), TrainAlgorithm::Grpo);
        let grpo_args = build_mlx_args(&grpo_job, &data_dir, 8).unwrap();
        assert!(grpo_args.windows(2).any(|w| w == ["--train-mode", "grpo"]));
        assert!(grpo_args.windows(2).any(|w| w == ["--beta", "0.05"]));
    }
}
