#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use serde_json::{json, Value};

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

/// Map a `TrainAlgorithm` to Soup's `(task, data_format)` pair.
pub fn soup_task_spec(alg: TrainAlgorithm) -> Result<(&'static str, &'static str)> {
    match alg {
        TrainAlgorithm::Rft => Ok(("sft", "chatml")),
        TrainAlgorithm::Dpo => Ok(("dpo", "dpo")),
        TrainAlgorithm::Orpo => Ok(("orpo", "dpo")),
        TrainAlgorithm::Grpo => Ok(("grpo", "chatml")),
        TrainAlgorithm::Ppo | TrainAlgorithm::Dapo => bail!(
            "soup backend does not support algorithm '{:?}' (supported: rft/sft, dpo, orpo, grpo)",
            alg
        ),
    }
}

/// Build the declarative Soup YAML configuration as a JSON `Value`.
pub fn build_soup_config(job: &TrainJob, dataset_path: &Path) -> Result<Value> {
    let (task, data_format) = soup_task_spec(job.algorithm)?;
    let quantization = match job.quantization {
        QuantizationKind::FourBit => "4bit",
        QuantizationKind::EightBit => "8bit",
        QuantizationKind::None => "none",
    };

    let mut training = json!({
        "epochs": job.epochs,
        "batch_size": job.batch_size,
        "gradient_accumulation_steps": job.grad_accum_steps,
        "lr": job.learning_rate,
        "quantization": quantization,
        "stream_layers": job.stream_layers,
        "lora": {
            "r": job.lora_rank,
            "alpha": job.lora_alpha,
            "dropout": job.lora_dropout,
            "target_modules": job.target_modules,
        },
    });
    match job.algorithm {
        TrainAlgorithm::Dpo => training["dpo_beta"] = json!(job.kl_beta),
        TrainAlgorithm::Orpo => training["orpo_beta"] = json!(job.kl_beta),
        TrainAlgorithm::Grpo => training["grpo_beta"] = json!(job.kl_beta),
        TrainAlgorithm::Rft | TrainAlgorithm::Ppo | TrainAlgorithm::Dapo => {}
    }

    Ok(json!({
        "base": model_source(job),
        "task": task,
        "data": {
            "train": dataset_path,
            "format": data_format,
            "max_length": job.max_seq_len,
        },
        "training": training,
        "output": job.output_adapter_dir,
    }))
}

/// Build CLI arguments for `soup train`, resuming if `adapter_config.json` exists.
pub fn build_soup_args(cfg_path: &Path, resume_adapter_dir: Option<&Path>) -> Vec<String> {
    let mut args = vec![
        "train".to_string(),
        "--config".to_string(),
        cfg_path.display().to_string(),
        "--yes".to_string(),
        "--trust-remote-code".to_string(),
    ];
    if let Some(dir) = resume_adapter_dir.filter(|d| d.join("adapter_config.json").is_file()) {
        args.push("--resume".to_string());
        args.push(dir.display().to_string());
    }
    args
}

fn has_adapter_weights(dir: &Path) -> bool {
    dir.join("adapter_model.safetensors").is_file() || dir.join("adapter.safetensors").is_file()
}

/// Locate produced LoRA adapter weights in `root`, `root/final`, or latest `checkpoint-*`.
pub fn locate_adapter_dir(root: &Path) -> PathBuf {
    if has_adapter_weights(root) {
        return root.to_path_buf();
    }
    let final_dir = root.join("final");
    if has_adapter_weights(&final_dir) {
        return final_dir;
    }
    let latest_ckpt = fs::read_dir(root)
        .ok()
        .into_iter()
        .flatten()
        .filter_map(|entry| {
            let path = entry.ok()?.path();
            if !path.is_dir() {
                return None;
            }
            let step = path
                .file_name()?
                .to_str()?
                .strip_prefix("checkpoint-")?
                .parse::<usize>()
                .ok()?;
            has_adapter_weights(&path).then_some((step, path))
        })
        .max_by_key(|(step, _)| *step)
        .map(|(_, path)| path);

    latest_ckpt.unwrap_or_else(|| root.to_path_buf())
}

/// Execute a training job with the Soup CLI backend (`sft`, `dpo`, `orpo`, `grpo`).
pub fn run(job: &TrainJob) -> Result<TrainMetrics> {
    let start = Instant::now();
    let dataset_path = job.output_adapter_dir.join("soup_dataset.jsonl");
    let cfg = build_soup_config(job, &dataset_path)?;

    let batch = load_batch(&job.batch_path)?;
    let summary = match job.algorithm {
        TrainAlgorithm::Rft => export_rft_jsonl(&batch, &dataset_path, SftFormat::ChatMl)?,
        TrainAlgorithm::Dpo | TrainAlgorithm::Orpo => {
            export_dpo_jsonl(&batch, &dataset_path, DpoFormat::Text, 1e-4)?
        }
        TrainAlgorithm::Grpo => export_rl_prompts_jsonl(&batch, &dataset_path)?,
        TrainAlgorithm::Ppo | TrainAlgorithm::Dapo => {
            unreachable!("validated by build_soup_config")
        }
    };

    let cfg_path = job.output_adapter_dir.join("soup.yaml");
    let yaml = serde_yaml::to_string(&cfg).context("failed to serialize soup config")?;
    write_atomic_bytes(&cfg_path, yaml.as_bytes())?;

    let bin = job
        .tool_bin
        .clone()
        .unwrap_or_else(|| PathBuf::from("soup"));
    let args = build_soup_args(&cfg_path, job.resume_adapter_dir.as_deref());
    let log = run_command_capture(
        &bin,
        &args,
        None,
        &job.extra_env,
        &job.output_adapter_dir.join("soup.log"),
    )?;

    let adapter_dir = locate_adapter_dir(&job.output_adapter_dir);
    let (parsed_loss, parsed_steps) =
        parse_loss_from_output(&log.combined_output, &job.output_adapter_dir);
    let gguf_path = maybe_export_gguf(job, &adapter_dir)?;

    let metrics = TrainMetrics {
        backend: "soup".to_string(),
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

    use crate::protocol::TrainerBackend;

    use super::*;

    fn sample_job(dir: &Path, algorithm: TrainAlgorithm) -> TrainJob {
        TrainJob {
            backend: TrainerBackend::Soup,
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
    fn build_soup_config_variants_and_rejection() {
        let dir = tempfile::tempdir().unwrap();
        let ds = dir.path().join("soup_dataset.jsonl");

        let mut rft = sample_job(dir.path(), TrainAlgorithm::Rft);
        rft.stream_layers = true;
        let rft_cfg = build_soup_config(&rft, &ds).unwrap();
        assert_eq!(rft_cfg["task"], "sft");
        assert_eq!(rft_cfg["data"]["format"], "chatml");
        assert_eq!(rft_cfg["training"]["stream_layers"], true);
        assert_eq!(rft_cfg["training"]["quantization"], "4bit");
        assert!(rft_cfg["training"].get("beta").is_none());

        let dpo = sample_job(dir.path(), TrainAlgorithm::Dpo);
        let dpo_cfg = build_soup_config(&dpo, &ds).unwrap();
        assert_eq!(dpo_cfg["task"], "dpo");
        assert_eq!(dpo_cfg["data"]["format"], "dpo");
        assert_eq!(dpo_cfg["training"]["dpo_beta"], 0.04);
        assert!(dpo_cfg["training"].get("beta").is_none());

        let orpo = sample_job(dir.path(), TrainAlgorithm::Orpo);
        let orpo_cfg = build_soup_config(&orpo, &ds).unwrap();
        assert_eq!(orpo_cfg["task"], "orpo");
        assert_eq!(orpo_cfg["data"]["format"], "dpo");
        assert_eq!(orpo_cfg["training"]["orpo_beta"], 0.04);
        assert!(orpo_cfg["training"].get("beta").is_none());

        let grpo = sample_job(dir.path(), TrainAlgorithm::Grpo);
        let grpo_cfg = build_soup_config(&grpo, &ds).unwrap();
        assert_eq!(grpo_cfg["task"], "grpo");
        assert_eq!(grpo_cfg["data"]["format"], "chatml");
        assert_eq!(grpo_cfg["training"]["grpo_beta"], 0.04);
        assert!(grpo_cfg["training"].get("beta").is_none());

        let ppo = sample_job(dir.path(), TrainAlgorithm::Ppo);
        assert!(build_soup_config(&ppo, &ds).is_err());
    }

    #[test]
    fn build_soup_args_checks_adapter_config() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = dir.path().join("soup.yaml");
        let resume = dir.path().join("prev_adapter");
        fs::create_dir_all(&resume).unwrap();

        let without = build_soup_args(&cfg, Some(&resume));
        assert!(!without.iter().any(|a| a == "--resume"));

        fs::write(resume.join("adapter_config.json"), b"{}").unwrap();
        let with = build_soup_args(&cfg, Some(&resume));
        assert_eq!(
            with,
            vec![
                "train".to_string(),
                "--config".to_string(),
                cfg.display().to_string(),
                "--yes".to_string(),
                "--trust-remote-code".to_string(),
                "--resume".to_string(),
                resume.display().to_string(),
            ]
        );
    }

    #[test]
    fn locate_adapter_dir_checks_root_final_and_latest_checkpoint() {
        let root_case = tempfile::tempdir().unwrap();
        fs::write(
            root_case.path().join("adapter_model.safetensors"),
            b"weights",
        )
        .unwrap();
        assert_eq!(locate_adapter_dir(root_case.path()), root_case.path());

        let final_case = tempfile::tempdir().unwrap();
        fs::create_dir_all(final_case.path().join("final")).unwrap();
        fs::write(final_case.path().join("final/adapter.safetensors"), b"w").unwrap();
        assert_eq!(
            locate_adapter_dir(final_case.path()),
            final_case.path().join("final")
        );

        let ckpt_case = tempfile::tempdir().unwrap();
        fs::create_dir_all(ckpt_case.path().join("checkpoint-10")).unwrap();
        fs::create_dir_all(ckpt_case.path().join("checkpoint-25")).unwrap();
        fs::write(
            ckpt_case
                .path()
                .join("checkpoint-10/adapter_model.safetensors"),
            b"w",
        )
        .unwrap();
        fs::write(
            ckpt_case
                .path()
                .join("checkpoint-25/adapter_model.safetensors"),
            b"w",
        )
        .unwrap();
        assert_eq!(
            locate_adapter_dir(ckpt_case.path()),
            ckpt_case.path().join("checkpoint-25")
        );
    }
}
