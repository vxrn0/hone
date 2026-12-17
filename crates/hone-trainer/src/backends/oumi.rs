#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use serde_json::{json, Value};

use crate::backends::soup::locate_adapter_dir;
use crate::backends::{
    algorithm_name, maybe_export_gguf, model_source, parse_loss_from_output, run_command_capture,
};
use crate::exporters::{
    export_dpo_jsonl, export_rft_jsonl, export_rl_prompts_jsonl, DpoFormat, SftFormat,
};
use crate::protocol::{
    load_batch, write_atomic_bytes, write_metrics, QuantizationKind, TrainAlgorithm, TrainJob,
    TrainMetrics,
};

/// Map a `TrainAlgorithm` to the Oumi `trainer_type` string.
pub fn oumi_trainer_type(alg: TrainAlgorithm) -> Result<&'static str> {
    match alg {
        TrainAlgorithm::Rft => Ok("TRL_SFT"),
        TrainAlgorithm::Dpo => Ok("TRL_DPO"),
        TrainAlgorithm::Grpo => Ok("TRL_GRPO"),
        TrainAlgorithm::Orpo | TrainAlgorithm::Ppo | TrainAlgorithm::Dapo => {
            bail!(
                "oumi backend does not support algorithm '{:?}' (supported: rft, dpo, grpo)",
                alg
            )
        }
    }
}

/// Build the Oumi YAML configuration as a JSON `Value`.
pub fn build_oumi_config(job: &TrainJob, dataset_path: &Path) -> Result<Value> {
    let trainer_type = oumi_trainer_type(job.algorithm)?;
    let dataset_name = match job.algorithm {
        TrainAlgorithm::Rft => "text_sft_jsonl",
        TrainAlgorithm::Dpo => "dpo_jsonl",
        TrainAlgorithm::Grpo => "grpo_jsonl",
        TrainAlgorithm::Orpo | TrainAlgorithm::Ppo | TrainAlgorithm::Dapo => {
            unreachable!("validated by oumi_trainer_type")
        }
    };

    Ok(json!({
        "model": {
            "model_name": model_source(job),
            "model_max_length": job.max_seq_len,
            "load_pretrained_weights": true,
        },
        "data": {
            "train": {
                "datasets": [{
                    "dataset_name": dataset_name,
                    "dataset_path": dataset_path,
                }]
            }
        },
        "training": {
            "trainer_type": trainer_type,
            "output_dir": job.output_adapter_dir,
            "num_train_epochs": job.epochs,
            "per_device_train_batch_size": job.batch_size,
            "gradient_accumulation_steps": job.grad_accum_steps,
            "learning_rate": job.learning_rate,
            "use_peft": true,
        },
        "peft": {
            "lora_r": job.lora_rank,
            "lora_alpha": job.lora_alpha,
            "lora_dropout": job.lora_dropout,
            "lora_target_modules": job.target_modules,
            "q_lora": job.quantization == QuantizationKind::FourBit,
        },
    }))
}

/// Execute a training job with the Oumi CLI backend (`TRL_SFT`, `TRL_DPO`, `TRL_GRPO`).
pub fn run(job: &TrainJob) -> Result<TrainMetrics> {
    let start = Instant::now();
    let dataset_path = job.output_adapter_dir.join("oumi_dataset.jsonl");
    let cfg = build_oumi_config(job, &dataset_path)?;

    let batch = load_batch(&job.batch_path)?;
    let summary = match job.algorithm {
        TrainAlgorithm::Rft => export_rft_jsonl(&batch, &dataset_path, SftFormat::ChatMl)?,
        TrainAlgorithm::Dpo => export_dpo_jsonl(&batch, &dataset_path, DpoFormat::Text, 1e-4)?,
        TrainAlgorithm::Grpo => export_rl_prompts_jsonl(&batch, &dataset_path)?,
        TrainAlgorithm::Orpo | TrainAlgorithm::Ppo | TrainAlgorithm::Dapo => {
            unreachable!("validated by build_oumi_config")
        }
    };

    let cfg_path = job.output_adapter_dir.join("oumi_train.yaml");
    let yaml = serde_yaml::to_string(&cfg).context("failed to serialize oumi config")?;
    write_atomic_bytes(&cfg_path, yaml.as_bytes())?;

    let bin = job
        .tool_bin
        .clone()
        .unwrap_or_else(|| PathBuf::from("oumi"));
    let args = vec![
        "train".to_string(),
        "-c".to_string(),
        cfg_path.display().to_string(),
    ];
    let log = run_command_capture(
        &bin,
        &args,
        None,
        &job.extra_env,
        &job.output_adapter_dir.join("oumi.log"),
    )?;

    let adapter_dir = locate_adapter_dir(&job.output_adapter_dir);
    let (parsed_loss, parsed_steps) =
        parse_loss_from_output(&log.combined_output, &job.output_adapter_dir);
    let gguf_path = maybe_export_gguf(job, &adapter_dir)?;

    let metrics = TrainMetrics {
        backend: "oumi".to_string(),
        algorithm: algorithm_name(job.algorithm).to_string(),
        steps: parsed_steps.unwrap_or(0),
        samples_used: summary.samples_written,
        loss: parsed_loss,
        adapter_path: adapter_dir,
        gguf_path,
        trainable_params: None,
        vram_saved_bytes: None,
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
            backend: TrainerBackend::Oumi,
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
            stream_layers: false,
            python_bin: None,
            tool_bin: None,
            external_cmd: None,
            extra_env: BTreeMap::new(),
        }
    }

    #[test]
    fn build_oumi_config_variants_and_rejections() {
        let dir = tempfile::tempdir().unwrap();
        let ds = dir.path().join("oumi_dataset.jsonl");

        let rft = build_oumi_config(&sample_job(dir.path(), TrainAlgorithm::Rft), &ds).unwrap();
        assert_eq!(rft["training"]["trainer_type"], "TRL_SFT");
        assert_eq!(
            rft["data"]["train"]["datasets"][0]["dataset_name"],
            "text_sft_jsonl"
        );
        assert_eq!(rft["peft"]["q_lora"], true);

        let mut dpo_job = sample_job(dir.path(), TrainAlgorithm::Dpo);
        dpo_job.quantization = QuantizationKind::None;
        let dpo = build_oumi_config(&dpo_job, &ds).unwrap();
        assert_eq!(dpo["training"]["trainer_type"], "TRL_DPO");
        assert_eq!(
            dpo["data"]["train"]["datasets"][0]["dataset_name"],
            "dpo_jsonl"
        );
        assert_eq!(dpo["peft"]["q_lora"], false);

        let grpo = build_oumi_config(&sample_job(dir.path(), TrainAlgorithm::Grpo), &ds).unwrap();
        assert_eq!(grpo["training"]["trainer_type"], "TRL_GRPO");
        assert_eq!(
            grpo["data"]["train"]["datasets"][0]["dataset_name"],
            "grpo_jsonl"
        );

        for bad in [
            TrainAlgorithm::Orpo,
            TrainAlgorithm::Ppo,
            TrainAlgorithm::Dapo,
        ] {
            assert!(build_oumi_config(&sample_job(dir.path(), bad), &ds).is_err());
        }
    }
}
