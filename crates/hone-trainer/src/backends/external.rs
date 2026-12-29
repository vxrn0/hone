#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{bail, Result};

use crate::backends::soup::locate_adapter_dir;
use crate::backends::{
    algorithm_name, maybe_export_gguf, parse_loss_from_output, run_command_capture,
};
use crate::protocol::{
    load_batch, read_metrics, save_job_yaml, write_metrics, TrainJob, TrainMetrics,
};

/// Split a shell-like command string into tokens supporting `'...'`, `"..."`, and `\` escapes.
pub fn split_command_line(cmd: &str) -> Result<Vec<String>> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut in_token = false;
    let mut quote: Option<char> = None;
    let mut chars = cmd.chars().peekable();

    while let Some(ch) = chars.next() {
        match quote {
            Some('\'') => {
                if ch == '\'' {
                    quote = None;
                } else {
                    cur.push(ch);
                }
            }
            Some('"') => match ch {
                '"' => quote = None,
                '\\' => {
                    let next = chars
                        .next()
                        .ok_or_else(|| anyhow::anyhow!("unterminated escape in command"))?;
                    cur.push(next);
                }
                _ => cur.push(ch),
            },
            None => match ch {
                '\'' | '"' => {
                    quote = Some(ch);
                    in_token = true;
                }
                '\\' => {
                    let next = chars
                        .next()
                        .ok_or_else(|| anyhow::anyhow!("unterminated escape in command"))?;
                    cur.push(next);
                    in_token = true;
                }
                c if c.is_whitespace() => {
                    if in_token {
                        tokens.push(std::mem::take(&mut cur));
                        in_token = false;
                    }
                }
                c => {
                    cur.push(c);
                    in_token = true;
                }
            },
            Some(_) => unreachable!(),
        }
    }

    if quote.is_some() {
        bail!("unclosed quote in external command");
    }
    if in_token {
        tokens.push(cur);
    }
    if tokens.is_empty() {
        bail!("external command is empty");
    }
    Ok(tokens)
}

/// Execute a user-supplied external training command, passing `--job <train_job.yaml>`.
pub fn run(job: &TrainJob) -> Result<TrainMetrics> {
    let start = Instant::now();
    let raw_cmd = job
        .external_cmd
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow::anyhow!("external backend requires non-empty external_cmd"))?;
    let tokens = split_command_line(raw_cmd)?;

    let job_yaml_path = job.output_adapter_dir.join("train_job.yaml");
    save_job_yaml(job, &job_yaml_path)?;

    let mut args = tokens[1..].to_vec();
    args.push("--job".to_string());
    args.push(job_yaml_path.display().to_string());

    let log = run_command_capture(
        &PathBuf::from(&tokens[0]),
        &args,
        None,
        &job.extra_env,
        &job.output_adapter_dir.join("external.log"),
    )?;

    if job.metrics_path.is_file() {
        return read_metrics(&job.metrics_path);
    }

    let adapter_dir = locate_adapter_dir(&job.output_adapter_dir);
    let (parsed_loss, parsed_steps) =
        parse_loss_from_output(&log.combined_output, &job.output_adapter_dir);
    let gguf_path = maybe_export_gguf(job, &adapter_dir)?;
    let samples_used = load_batch(&job.batch_path)
        .map(|b| b.items.len().max(b.preferences.len()))
        .unwrap_or(0);

    let metrics = TrainMetrics {
        backend: "external".to_string(),
        algorithm: algorithm_name(job.algorithm).to_string(),
        steps: parsed_steps.unwrap_or(0),
        samples_used,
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

    use crate::protocol::{QuantizationKind, TrainAlgorithm, TrainerBackend};

    use super::*;

    #[test]
    fn split_command_line_handles_quotes_escapes_and_errors() {
        assert_eq!(
            split_command_line(r#"python3 -m my.mod --flag "hello world" 'a b' foo\ bar"#).unwrap(),
            vec![
                "python3",
                "-m",
                "my.mod",
                "--flag",
                "hello world",
                "a b",
                "foo bar"
            ]
        );
        assert!(split_command_line("   ").is_err());
        assert!(split_command_line("python3 'unclosed").is_err());
        assert!(split_command_line(r#"python3 "unclosed\"#).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn external_unix_stub_reads_written_metrics() {
        let dir = tempfile::tempdir().unwrap();
        let metrics_path = dir.path().join("metrics.json");
        let out_dir = dir.path().join("out");
        let script = format!(
            "sh -c 'test \"$1\" = \"--job\" && test -f \"$2\" && printf %s \"{{\\\"backend\\\":\\\"external\\\",\\\"algorithm\\\":\\\"rft\\\",\\\"steps\\\":7,\\\"samples_used\\\":3,\\\"loss\\\":0.25,\\\"adapter_path\\\":\\\"{}\\\",\\\"duration_secs\\\":0.1}}\" > \"{}\"' _",
            out_dir.display(),
            metrics_path.display()
        );

        let job = TrainJob {
            backend: TrainerBackend::External,
            algorithm: TrainAlgorithm::Rft,
            model_name: "Qwen/Qwen2.5-0.5B".to_string(),
            checkpoint_path: None,
            resume_adapter_dir: None,
            batch_path: dir.path().join("batch.json"),
            output_adapter_dir: out_dir,
            metrics_path,
            export_gguf_path: None,
            quantization: QuantizationKind::FourBit,
            lora_rank: 8,
            lora_alpha: 16.0,
            lora_dropout: 0.05,
            target_modules: vec!["q_proj".to_string()],
            learning_rate: 1e-4,
            epochs: 1,
            batch_size: 2,
            grad_accum_steps: 1,
            max_seq_len: 512,
            kl_beta: 0.04,
            weight_decay: 0.01,
            stream_layers: false,
            python_bin: None,
            tool_bin: None,
            external_cmd: Some(script),
            extra_env: BTreeMap::new(),
        };

        let metrics = crate::backends::run_training_job(&job).unwrap();
        assert_eq!(metrics.backend, "external");
        assert_eq!(metrics.steps, 7);
        assert_eq!(metrics.loss, Some(0.25));
    }
}
