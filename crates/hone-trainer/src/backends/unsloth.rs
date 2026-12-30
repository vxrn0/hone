#![forbid(unsafe_code)]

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

/// Embedded Python worker driving Unsloth QLoRA training across SFT/RFT, DPO, and GRPO.
pub const UNSLOTH_WORKER_PY: &str = r#"import inspect
import json
import os
import shlex
import subprocess
import sys

from unsloth import FastLanguageModel

from datasets import load_dataset
from peft import PeftModel


def main() -> None:
    with open(sys.argv[1], "r", encoding="utf-8") as fh:
        spec = json.load(fh)
    output_dir = spec["output_dir"]
    os.makedirs(output_dir, exist_ok=True)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=spec["model"],
        max_seq_length=spec["max_seq_len"],
        load_in_4bit=spec["load_in_4bit"],
    )
    resume_dir = spec.get("resume_adapter_dir")
    if resume_dir and os.path.isfile(os.path.join(resume_dir, "adapter_config.json")):
        model = PeftModel.from_pretrained(model, resume_dir, is_trainable=True)
    else:
        model = FastLanguageModel.get_peft_model(
            model,
            r=spec["lora_rank"],
            lora_alpha=spec["lora_alpha"],
            lora_dropout=spec["lora_dropout"],
            target_modules=spec["target_modules"],
            use_gradient_checkpointing="unsloth",
        )

    dataset = load_dataset("json", data_files=spec["dataset_path"], split="train")
    common_args = dict(
        output_dir=output_dir,
        per_device_train_batch_size=spec["batch_size"],
        gradient_accumulation_steps=spec["grad_accum_steps"],
        num_train_epochs=spec["epochs"],
        learning_rate=spec["learning_rate"],
        weight_decay=spec.get("weight_decay", 0.01),
        logging_steps=1,
        report_to="none",
    )
    alg = spec["algorithm"]
    if alg == "rft":
        from trl import SFTConfig, SFTTrainer

        dataset = dataset.map(
            lambda row: {"text": tokenizer.apply_chat_template(row["messages"], tokenize=False)}
        )
        sft_params = inspect.signature(SFTConfig.__init__).parameters
        sft_kwargs = dict(common_args)
        if "max_length" in sft_params:
            sft_kwargs["max_length"] = spec["max_seq_len"]
        elif "max_seq_length" in sft_params:
            sft_kwargs["max_seq_length"] = spec["max_seq_len"]
        if "dataset_text_field" in sft_params:
            sft_kwargs["dataset_text_field"] = "text"
        trainer = SFTTrainer(
            model=model,
            processing_class=tokenizer,
            train_dataset=dataset,
            args=SFTConfig(**sft_kwargs),
        )
    elif alg == "dpo":
        from trl import DPOConfig, DPOTrainer

        trainer = DPOTrainer(
            model=model,
            ref_model=None,
            processing_class=tokenizer,
            train_dataset=dataset,
            args=DPOConfig(**common_args, beta=spec["kl_beta"], max_length=spec["max_seq_len"]),
        )
    elif alg == "grpo":
        from trl import GRPOConfig, GRPOTrainer

        score_cmd = os.environ.get("HONE_SCORE_CMD", "").strip()
        if not score_cmd:
            raise RuntimeError(
                "GRPO requires HONE_SCORE_CMD reward hook (e.g. 'hone __score'); "
                "refusing to run with placeholder rewards"
            )
        cmd_argv = shlex.split(score_cmd)

        def external_reward(prompts=None, completions=None, task_id=None, **kwargs):
            completions = completions or []
            prompts = prompts or [None] * len(completions)
            task_ids = task_id or [None] * len(completions)
            items = []
            for tid, prompt, comp in zip(task_ids, prompts, completions):
                text = comp[0]["content"] if isinstance(comp, list) and comp else str(comp)
                items.append({"task_id": tid, "prompt": prompt, "completion": text})
            proc = subprocess.run(
                cmd_argv,
                input=json.dumps({"items": items}),
                text=True,
                capture_output=True,
                check=True,
            )
            parsed = json.loads(proc.stdout)
            scores = parsed["scores"] if isinstance(parsed, dict) else parsed
            if not isinstance(scores, list) or len(scores) != len(completions):
                raise RuntimeError(
                    f"HONE_SCORE_CMD returned invalid score count (expected {len(completions)})"
                )
            return [float(s) for s in scores]

        raw_max_comp = os.environ.get("HONE_MAX_COMPLETION_LENGTH", "").strip()
        if raw_max_comp:
            max_completion_len = max(1, min(int(raw_max_comp), spec["max_seq_len"]))
        else:
            max_completion_len = min(spec["max_seq_len"], max(512, spec["max_seq_len"] // 2))
        grpo_params = inspect.signature(GRPOConfig.__init__).parameters
        grpo_kwargs = dict(common_args, beta=spec["kl_beta"])
        if "num_generations" in grpo_params:
            raw_ng = os.environ.get("HONE_NUM_GENERATIONS", "").strip()
            eff_bs = max(1, int(spec["batch_size"]) * int(spec["grad_accum_steps"]))
            if raw_ng:
                num_gens = max(2, int(raw_ng))
            else:
                num_gens = max(2, min(4, eff_bs))
            grpo_kwargs["num_generations"] = num_gens
            if eff_bs % num_gens != 0:
                grpo_kwargs["per_device_train_batch_size"] = num_gens
                grpo_kwargs["gradient_accumulation_steps"] = 1
        if "max_completion_length" in grpo_params:
            grpo_kwargs["max_completion_length"] = max_completion_len
        elif "max_new_tokens" in grpo_params:
            grpo_kwargs["max_new_tokens"] = max_completion_len
        trainer_params = inspect.signature(GRPOTrainer.__init__).parameters
        trainer_kwargs = dict(
            model=model,
            reward_funcs=external_reward,
            train_dataset=dataset,
            args=GRPOConfig(**grpo_kwargs),
        )
        if "processing_class" in trainer_params:
            trainer_kwargs["processing_class"] = tokenizer
        else:
            trainer_kwargs["tokenizer"] = tokenizer
        trainer = GRPOTrainer(**trainer_kwargs)
    else:
        raise ValueError(f"Unsupported unsloth algorithm: {alg}")

    result = trainer.train()
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    step = getattr(trainer.state, "global_step", None)
    loss = getattr(result, "training_loss", None)
    if step is not None and loss is not None:
        print(f"global_step={step} train_loss={loss:.6f}", flush=True)


if __name__ == "__main__":
    main()
"#;

fn has_grpo_score_cmd(job: &TrainJob) -> bool {
    if job
        .extra_env
        .get("HONE_SCORE_CMD")
        .is_some_and(|v| !v.trim().is_empty())
    {
        return true;
    }
    std::env::var("HONE_SCORE_CMD")
        .ok()
        .is_some_and(|v| !v.trim().is_empty())
}

/// Build the JSON specification consumed by the embedded Unsloth Python worker.
pub fn build_worker_spec(job: &TrainJob, dataset_path: &Path) -> Result<Value> {
    if !matches!(
        job.algorithm,
        TrainAlgorithm::Rft | TrainAlgorithm::Dpo | TrainAlgorithm::Grpo
    ) {
        bail!(
            "unsloth backend does not support algorithm '{:?}' (supported: rft, dpo, grpo)",
            job.algorithm
        );
    }
    if job.algorithm == TrainAlgorithm::Grpo && !has_grpo_score_cmd(job) {
        bail!(
            "unsloth GRPO requires HONE_SCORE_CMD reward hook (e.g. 'hone __score') in job.extra_env or environment"
        );
    }

    Ok(json!({
        "model": model_source(job),
        "algorithm": algorithm_name(job.algorithm),
        "dataset_path": dataset_path,
        "output_dir": job.output_adapter_dir,
        "resume_adapter_dir": job.resume_adapter_dir,
        "load_in_4bit": job.quantization == QuantizationKind::FourBit,
        "lora_rank": job.lora_rank,
        "lora_alpha": job.lora_alpha,
        "lora_dropout": job.lora_dropout,
        "target_modules": job.target_modules,
        "learning_rate": job.learning_rate,
        "epochs": job.epochs,
        "batch_size": job.batch_size,
        "grad_accum_steps": job.grad_accum_steps,
        "max_seq_len": job.max_seq_len,
        "kl_beta": job.kl_beta,
        "weight_decay": job.weight_decay,
    }))
}

/// Execute a training job with the managed Unsloth QLoRA Python worker (`rft`, `dpo`, `grpo`).
pub fn run(job: &TrainJob) -> Result<TrainMetrics> {
    let start = Instant::now();
    let dataset_path = job.output_adapter_dir.join("unsloth_dataset.jsonl");
    let spec = build_worker_spec(job, &dataset_path)?;

    let batch = load_batch(&job.batch_path)?;
    let summary = match job.algorithm {
        TrainAlgorithm::Rft => export_rft_jsonl(&batch, &dataset_path, SftFormat::ChatMl)?,
        TrainAlgorithm::Dpo => export_dpo_jsonl(&batch, &dataset_path, DpoFormat::Messages, 1e-4)?,
        TrainAlgorithm::Grpo => export_rl_prompts_jsonl(&batch, &dataset_path)?,
        TrainAlgorithm::Orpo | TrainAlgorithm::Ppo | TrainAlgorithm::Dapo => {
            unreachable!("validated by build_worker_spec")
        }
    };

    let worker_path = job.output_adapter_dir.join("unsloth_worker.py");
    let spec_path = job.output_adapter_dir.join("unsloth_spec.json");
    write_atomic_bytes(&worker_path, UNSLOTH_WORKER_PY.as_bytes())?;
    let spec_bytes =
        serde_json::to_vec_pretty(&spec).context("failed to serialize unsloth worker spec")?;
    write_atomic_bytes(&spec_path, &spec_bytes)?;

    let python = job
        .python_bin
        .clone()
        .or_else(|| job.tool_bin.clone())
        .unwrap_or_else(|| PathBuf::from("python3"));
    let args = vec![
        worker_path.display().to_string(),
        spec_path.display().to_string(),
    ];
    let log = run_command_capture(
        &python,
        &args,
        None,
        &job.extra_env,
        &job.output_adapter_dir.join("unsloth.log"),
    )?;

    let (parsed_loss, parsed_steps) =
        parse_loss_from_output(&log.combined_output, &job.output_adapter_dir);
    let gguf_path = maybe_export_gguf(job, &job.output_adapter_dir)?;

    let metrics = TrainMetrics {
        backend: "unsloth".to_string(),
        algorithm: algorithm_name(job.algorithm).to_string(),
        steps: parsed_steps.unwrap_or(0),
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
        notes: String::new(),
    };
    write_metrics(&metrics, &job.metrics_path)?;
    Ok(metrics)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::io::ErrorKind;
    use std::process::Command;

    use crate::protocol::TrainerBackend;

    use super::*;

    fn sample_job(
        dir: &Path,
        algorithm: TrainAlgorithm,
        quantization: QuantizationKind,
    ) -> TrainJob {
        TrainJob {
            backend: TrainerBackend::Unsloth,
            algorithm,
            model_name: "Qwen/Qwen2.5-7B-Instruct".to_string(),
            checkpoint_path: None,
            resume_adapter_dir: None,
            batch_path: dir.join("batch.json"),
            output_adapter_dir: dir.join("out"),
            metrics_path: dir.join("metrics.json"),
            export_gguf_path: None,
            quantization,
            lora_rank: 16,
            lora_alpha: 32.0,
            lora_dropout: 0.05,
            target_modules: vec!["q_proj".to_string(), "v_proj".to_string()],
            learning_rate: 2e-4,
            epochs: 1,
            batch_size: 2,
            grad_accum_steps: 4,
            max_seq_len: 4096,
            kl_beta: 0.04,
            weight_decay: 0.02,
            stream_layers: false,
            python_bin: None,
            tool_bin: None,
            external_cmd: None,
            extra_env: BTreeMap::new(),
        }
    }

    #[test]
    fn build_worker_spec_variants_and_rejections() {
        let dir = tempfile::tempdir().unwrap();
        let ds = dir.path().join("unsloth_dataset.jsonl");

        let rft_job = sample_job(dir.path(), TrainAlgorithm::Rft, QuantizationKind::FourBit);
        let rft_spec = build_worker_spec(&rft_job, &ds).unwrap();
        assert_eq!(rft_spec["algorithm"], "rft");
        assert_eq!(rft_spec["load_in_4bit"], true);
        assert_eq!(rft_spec["lora_rank"], 16);
        assert_eq!(rft_spec["weight_decay"], 0.02);
        assert_eq!(rft_spec["model"], "Qwen/Qwen2.5-7B-Instruct");

        let dpo_job = sample_job(dir.path(), TrainAlgorithm::Dpo, QuantizationKind::None);
        let dpo_spec = build_worker_spec(&dpo_job, &ds).unwrap();
        assert_eq!(dpo_spec["algorithm"], "dpo");
        assert_eq!(dpo_spec["load_in_4bit"], false);
        assert_eq!(dpo_spec["kl_beta"], 0.04);

        let mut grpo_job = sample_job(dir.path(), TrainAlgorithm::Grpo, QuantizationKind::FourBit);
        if std::env::var("HONE_SCORE_CMD").is_err() {
            assert!(build_worker_spec(&grpo_job, &ds).is_err());
        }
        grpo_job
            .extra_env
            .insert("HONE_SCORE_CMD".to_string(), "hone __score".to_string());
        let grpo_spec = build_worker_spec(&grpo_job, &ds).unwrap();
        assert_eq!(grpo_spec["algorithm"], "grpo");
        assert_eq!(grpo_spec["load_in_4bit"], true);

        for unsupported in [
            TrainAlgorithm::Orpo,
            TrainAlgorithm::Ppo,
            TrainAlgorithm::Dapo,
        ] {
            let bad = sample_job(dir.path(), unsupported, QuantizationKind::FourBit);
            assert!(build_worker_spec(&bad, &ds).is_err());
        }
    }

    #[test]
    fn embedded_worker_compiles_with_python3_when_available() {
        let dir = tempfile::tempdir().unwrap();
        let worker_path = dir.path().join("unsloth_worker.py");
        write_atomic_bytes(&worker_path, UNSLOTH_WORKER_PY.as_bytes()).unwrap();

        match Command::new("python3")
            .arg("-m")
            .arg("py_compile")
            .arg(&worker_path)
            .output()
        {
            Ok(out) => assert!(
                out.status.success(),
                "python3 -m py_compile failed: {}",
                String::from_utf8_lossy(&out.stderr)
            ),
            Err(err) if err.kind() == ErrorKind::NotFound => {}
            Err(err) => panic!("failed to invoke python3: {err}"),
        }
    }
}
