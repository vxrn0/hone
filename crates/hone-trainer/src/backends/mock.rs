#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::time::Instant;

use anyhow::Result;

use crate::backends::{algorithm_name, maybe_export_gguf, model_source};
use crate::exporters::{export_dpo_jsonl, export_rft_jsonl, export_rl_jsonl, DpoFormat, SftFormat};
use crate::protocol::{load_batch, write_metrics, TrainAlgorithm, TrainJob, TrainMetrics};
use crate::safetensors_io::{save_adapter_safetensors, F32Tensor, LoraWeights};

fn build_mock_tensor(shape: [usize; 2], scale: f32) -> F32Tensor {
    let len = shape[0] * shape[1];
    let data = (0..len).map(|i| (((i % 7) as f32) + 1.0) * scale).collect();
    F32Tensor {
        shape: shape.to_vec(),
        data,
    }
}

/// Explicit CI simulator that validates dataset export, safetensors saving, and optional GGUF export.
pub fn run(job: &TrainJob) -> Result<TrainMetrics> {
    let start = Instant::now();
    let batch = load_batch(&job.batch_path)?;

    let dataset_path = job.output_adapter_dir.join("mock_dataset.jsonl");
    let summary = match job.algorithm {
        TrainAlgorithm::Rft => export_rft_jsonl(&batch, &dataset_path, SftFormat::ChatMl)?,
        TrainAlgorithm::Dpo | TrainAlgorithm::Orpo => {
            export_dpo_jsonl(&batch, &dataset_path, DpoFormat::Text, 0.0)?
        }
        TrainAlgorithm::Grpo | TrainAlgorithm::Ppo | TrainAlgorithm::Dapo => {
            export_rl_jsonl(&batch, &dataset_path)?
        }
    };

    let rank = job.lora_rank.max(1);
    let tensors = BTreeMap::from([
        (
            "base_model.model.layers.0.self_attn.q_proj.lora_A.weight".to_string(),
            build_mock_tensor([rank, 8], 1e-3),
        ),
        (
            "base_model.model.layers.0.self_attn.q_proj.lora_B.weight".to_string(),
            build_mock_tensor([8, rank], 5e-4),
        ),
    ]);
    let weights = LoraWeights {
        rank,
        alpha: job.lora_alpha,
        base_model: model_source(job),
        target_modules: job.target_modules.clone(),
        tensors,
    };
    save_adapter_safetensors(&job.output_adapter_dir, &weights)?;

    let gguf_path = maybe_export_gguf(job, &job.output_adapter_dir)?;
    let trainable_params = (2 * job.lora_rank * 8) as u64;
    let steps = summary.samples_written.div_ceil(job.batch_size.max(1)) * job.epochs.max(1);

    let metrics = TrainMetrics {
        backend: "mock".to_string(),
        algorithm: algorithm_name(job.algorithm).to_string(),
        steps,
        samples_used: summary.samples_written,
        loss: None,
        adapter_path: job.output_adapter_dir.clone(),
        gguf_path,
        trainable_params: Some(trainable_params),
        vram_saved_bytes: None,
        effective_lr: Some(job.learning_rate),
        effective_epochs: Some(job.epochs),
        lineage_depth: None,
        duration_secs: start.elapsed().as_secs_f64(),
        notes: "mock CI simulator".to_string(),
    };
    write_metrics(&metrics, &job.metrics_path)?;
    Ok(metrics)
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;

    use crate::backends::run_training_job;
    use crate::gguf::GGUF_MAGIC;
    use crate::protocol::{
        read_metrics, save_batch, BatchItem, QuantizationKind, TrainBatch, TrainerBackend,
    };
    use crate::safetensors_io::read_safetensors_as_f32;

    use super::*;

    fn mock_job(dir: &std::path::Path, gguf: Option<PathBuf>) -> TrainJob {
        TrainJob {
            backend: TrainerBackend::Mock,
            algorithm: TrainAlgorithm::Rft,
            model_name: "Qwen/Qwen2.5-7B-Instruct".to_string(),
            checkpoint_path: None,
            resume_adapter_dir: None,
            batch_path: dir.join("batch.json"),
            output_adapter_dir: dir.join("adapter"),
            metrics_path: dir.join("metrics.json"),
            export_gguf_path: gguf,
            quantization: QuantizationKind::FourBit,
            lora_rank: 4,
            lora_alpha: 16.0,
            lora_dropout: 0.05,
            target_modules: vec!["q_proj".to_string()],
            learning_rate: 2e-4,
            epochs: 2,
            batch_size: 2,
            grad_accum_steps: 1,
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

    fn batch_item(task_id: &str, hard_pass: bool) -> BatchItem {
        BatchItem {
            task_id: task_id.to_string(),
            prompt: "Solve 1+1".to_string(),
            system_prompt: None,
            messages: vec![],
            response: "2".to_string(),
            reward: if hard_pass { 1.0 } else { 0.0 },
            advantage: 0.0,
            hard_pass,
            mean_logprob: None,
            token_ids: None,
            token_logprobs: None,
            group_id: None,
            weight: 1.0,
        }
    }

    #[test]
    fn mock_rft_exports_adapter_gguf_and_metrics() {
        let dir = tempfile::tempdir().unwrap();
        let gguf_out = dir.path().join("adapter.gguf");
        let job = mock_job(dir.path(), Some(gguf_out.clone()));

        let batch = TrainBatch {
            version: 2,
            items: vec![
                batch_item("t1", true),
                batch_item("t2", true),
                batch_item("t3", false),
            ],
            preferences: vec![],
        };
        save_batch(&batch, &job.batch_path).unwrap();

        let metrics = run_training_job(&job).unwrap();
        assert_eq!(metrics.backend, "mock");
        assert_eq!(metrics.algorithm, "rft");
        assert_eq!(metrics.samples_used, 2);
        assert_eq!(metrics.steps, 2);
        assert_eq!(metrics.loss, None);
        assert_eq!(metrics.trainable_params, Some(64));
        assert_eq!(metrics.gguf_path.as_deref(), Some(gguf_out.as_path()));
        assert_eq!(metrics.notes, "mock CI simulator");

        let safetensors_path = job.output_adapter_dir.join("adapter_model.safetensors");
        let config_path = job.output_adapter_dir.join("adapter_config.json");
        assert!(safetensors_path.is_file());
        assert!(config_path.is_file());
        assert!(gguf_out.is_file());
        assert!(job.metrics_path.is_file());

        let tensors = read_safetensors_as_f32(&safetensors_path).unwrap();
        assert_eq!(tensors.len(), 2);
        let cfg: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&config_path).unwrap()).unwrap();
        assert_eq!(cfg["r"], 4);
        assert_eq!(cfg["peft_type"], "LORA");

        let gguf_bytes = fs::read(&gguf_out).unwrap();
        assert!(gguf_bytes.starts_with(GGUF_MAGIC));
        assert_eq!(read_metrics(&job.metrics_path).unwrap(), metrics);
    }

    #[test]
    fn mock_rft_rejects_zero_hard_pass() {
        let dir = tempfile::tempdir().unwrap();
        let job = mock_job(dir.path(), None);

        let batch = TrainBatch {
            version: 2,
            items: vec![batch_item("t1", false)],
            preferences: vec![],
        };
        save_batch(&batch, &job.batch_path).unwrap();

        assert!(run_training_job(&job).is_err());
    }
}
