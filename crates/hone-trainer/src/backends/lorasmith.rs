#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Result};

use crate::backends::soup::locate_adapter_dir;
use crate::backends::{
    maybe_export_gguf, model_source, parse_loss_from_output, run_command_capture,
};
use crate::exporters::{export_rft_jsonl, SftFormat};
use crate::protocol::{
    load_batch, write_metrics, QuantizationKind, TrainAlgorithm, TrainJob, TrainMetrics,
};

/// Build CLI arguments for `lorasmith train` (pure Rust RFT/SFT LoRA/QLoRA only).
pub fn build_lorasmith_args(job: &TrainJob, dataset_path: &Path) -> Result<Vec<String>> {
    if job.algorithm != TrainAlgorithm::Rft {
        bail!(
            "lorasmith backend only supports TrainAlgorithm::Rft (pure Rust SFT/LoRA); got '{:?}'",
            job.algorithm
        );
    }

    let mut args = vec![
        "train".to_string(),
        model_source(job),
        dataset_path.display().to_string(),
        "--out".to_string(),
        job.output_adapter_dir.display().to_string(),
        "--rank".to_string(),
        job.lora_rank.to_string(),
        "--learning-rate".to_string(),
        job.learning_rate.to_string(),
        "--epochs".to_string(),
        job.epochs.to_string(),
        "--batch-size".to_string(),
        job.batch_size.to_string(),
        "--max-len".to_string(),
        job.max_seq_len.to_string(),
    ];

    if job.quantization == QuantizationKind::FourBit {
        args.push("--qlora".to_string());
    }

    Ok(args)
}

/// Execute an RFT LoRA/QLoRA training job with the pure-Rust `lorasmith` CLI backend.
pub fn run(job: &TrainJob) -> Result<TrainMetrics> {
    let start = Instant::now();
    let dataset_path = job.output_adapter_dir.join("lorasmith_dataset.jsonl");
    let args = build_lorasmith_args(job, &dataset_path)?;

    let batch = load_batch(&job.batch_path)?;
    let summary = export_rft_jsonl(&batch, &dataset_path, SftFormat::ChatMl)?;

    let bin = job
        .tool_bin
        .clone()
        .unwrap_or_else(|| PathBuf::from("lorasmith"));
    let log = run_command_capture(
        &bin,
        &args,
        None,
        &job.extra_env,
        &job.output_adapter_dir.join("lorasmith.log"),
    )?;

    let adapter_dir = locate_adapter_dir(&job.output_adapter_dir);
    let (parsed_loss, parsed_steps) =
        parse_loss_from_output(&log.combined_output, &job.output_adapter_dir);
    let gguf_path = maybe_export_gguf(job, &adapter_dir)?;

    let metrics = TrainMetrics {
        backend: "lorasmith".to_string(),
        algorithm: "rft".to_string(),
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

    use crate::protocol::TrainerBackend;

    use super::*;

    fn sample_job(dir: &Path, algorithm: TrainAlgorithm) -> TrainJob {
        TrainJob {
            backend: TrainerBackend::Lorasmith,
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
            learning_rate: 2e-4,
            epochs: 2,
            batch_size: 4,
            grad_accum_steps: 2,
            max_seq_len: 2048,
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
    fn rejects_non_rft_algorithms() {
        let dir = tempfile::tempdir().unwrap();
        let ds = dir.path().join("lorasmith_dataset.jsonl");
        for alg in [
            TrainAlgorithm::Dpo,
            TrainAlgorithm::Grpo,
            TrainAlgorithm::Orpo,
            TrainAlgorithm::Ppo,
            TrainAlgorithm::Dapo,
        ] {
            let job = sample_job(dir.path(), alg);
            let err = build_lorasmith_args(&job, &ds).unwrap_err();
            assert!(err.to_string().contains("TrainAlgorithm::Rft"));
        }
    }

    #[test]
    fn builds_args_matching_lorasmith_0_1_cli() {
        let dir = tempfile::tempdir().unwrap();
        let ds = dir.path().join("lorasmith_dataset.jsonl");

        let mut job = sample_job(dir.path(), TrainAlgorithm::Rft);
        let args = build_lorasmith_args(&job, &ds).unwrap();
        assert_eq!(
            &args[..3],
            &[
                "train".to_string(),
                "Qwen/Qwen2.5-7B-Instruct".to_string(),
                ds.display().to_string(),
            ]
        );
        assert!(args
            .windows(2)
            .any(|w| w == ["--out", &job.output_adapter_dir.display().to_string()]));
        assert!(args.windows(2).any(|w| w == ["--learning-rate", "0.0002"]));
        assert!(args.windows(2).any(|w| w == ["--max-len", "2048"]));
        assert!(args.contains(&"--qlora".to_string()));
        for removed in [
            "--model",
            "--dataset",
            "--output",
            "--alpha",
            "--lr",
            "--max-seq-len",
            "--target-modules",
            "--resume",
        ] {
            assert!(!args.contains(&removed.to_string()), "unexpected {removed}");
        }

        job.quantization = QuantizationKind::None;
        let args_full = build_lorasmith_args(&job, &ds).unwrap();
        assert!(!args_full.contains(&"--qlora".to_string()));
    }
}
