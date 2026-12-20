use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use hone_core::config::{HoneConfig, InferenceBackendKind, TrainerBackend};
use hone_core::hardware::HardwareProfile;
use hone_core::types::{OutputFormat, Task, TaskConstraints, TaskDomain};

/// Builds a starter `HoneConfig` targeting either mock CI mode or probed host hardware.
pub fn build_starter_config(project: &str, hw: &HardwareProfile, mock: bool) -> HoneConfig {
    let mut cfg = HoneConfig {
        project: project.to_string(),
        work_dir: PathBuf::from(".hone"),
        ..Default::default()
    };

    if mock {
        cfg.inference.backend = InferenceBackendKind::Mock;
        cfg.training.backend = TrainerBackend::Mock;
        cfg.model.name = "mock-model".to_string();
    } else {
        cfg.inference.backend = hw.recommend_inference_backend();
        cfg.training.backend = hw.recommend_trainer_backend();
        cfg.model.name = "Qwen/Qwen2.5-7B-Instruct".to_string();
    }

    cfg
}

/// Returns starter training tasks compatible with both real models and `MockInferenceEngine`.
pub fn starter_train_tasks() -> Vec<Task> {
    vec![
        json_task(
            "train_json_1",
            "Return a JSON object with keys \"status\" and \"answer\" summarizing the result as 42.",
        ),
        json_task(
            "train_json_2",
            "Respond only with a JSON object containing \"status\" and \"answer\" for task two.",
        ),
        reasoning_task(
            "train_reason_1",
            "Solve 6 * 7 and wrap the final number in an <answer> tag.",
        ),
        reasoning_task(
            "train_reason_2",
            "Compute 40 + 2 and return the final result inside <answer>...</answer>.",
        ),
    ]
}

/// Returns starter evaluation tasks compatible with both real models and `MockInferenceEngine`.
pub fn starter_eval_tasks() -> Vec<Task> {
    vec![
        json_task(
            "eval_json_1",
            "Return a JSON object with keys \"status\" and \"answer\" for evaluation check 1.",
        ),
        json_task(
            "eval_json_2",
            "Produce a JSON object containing \"status\" and \"answer\" for evaluation check 2.",
        ),
        reasoning_task(
            "eval_reason_1",
            "Calculate 21 * 2 and place the result inside an <answer> tag.",
        ),
        reasoning_task(
            "eval_reason_2",
            "What is 84 / 2? Wrap your final output in <answer>...</answer>.",
        ),
    ]
}

/// Writes `tasks` as newline-delimited JSON, creating parent directories if needed.
pub fn write_tasks_jsonl(path: &Path, tasks: &[Task]) -> Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create directory {}", parent.display()))?;
    }

    let mut payload = String::new();
    for task in tasks {
        let line = serde_json::to_string(task).context("failed to serialize task to JSON")?;
        payload.push_str(&line);
        payload.push('\n');
    }

    fs::write(path, payload)
        .with_context(|| format!("failed to write tasks file {}", path.display()))?;
    Ok(())
}

fn json_task(id: &str, prompt: &str) -> Task {
    Task {
        id: id.to_string(),
        domain: TaskDomain::StrictIf,
        prompt: prompt.to_string(),
        system_prompt: None,
        messages: Vec::new(),
        tools: Vec::new(),
        constraints: TaskConstraints {
            format: OutputFormat::JsonObject,
            required_keys: vec!["status".to_string(), "answer".to_string()],
            ..Default::default()
        },
        sandbox: None,
        metadata: serde_json::Value::Null,
    }
}

fn reasoning_task(id: &str, prompt: &str) -> Task {
    Task {
        id: id.to_string(),
        domain: TaskDomain::Reasoning,
        prompt: prompt.to_string(),
        system_prompt: None,
        messages: Vec::new(),
        tools: Vec::new(),
        constraints: TaskConstraints {
            format: OutputFormat::ExactTag,
            exact_tag: Some("answer".to_string()),
            expected_answer: Some("42".to_string()),
            answer_tag: Some("answer".to_string()),
            ..Default::default()
        },
        sandbox: None,
        metadata: serde_json::Value::Null,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hone_core::types::load_tasks_jsonl;
    use tempfile::tempdir;

    #[test]
    fn starter_config_switches_between_mock_and_hardware() {
        let hw =
            HardwareProfile::from_components("macos", "aarch64", 12, 65_536, 48_000, vec![], false);

        let mock_cfg = build_starter_config("demo", &hw, true);
        assert_eq!(mock_cfg.project, "demo");
        assert_eq!(mock_cfg.work_dir, PathBuf::from(".hone"));
        assert_eq!(mock_cfg.inference.backend, InferenceBackendKind::Mock);
        assert_eq!(mock_cfg.training.backend, TrainerBackend::Mock);
        assert_eq!(mock_cfg.model.name, "mock-model");

        let real_cfg = build_starter_config("prod", &hw, false);
        assert_eq!(real_cfg.inference.backend, InferenceBackendKind::Mlx);
        assert_eq!(real_cfg.training.backend, TrainerBackend::MlxLmLora);
        assert_eq!(real_cfg.model.name, "Qwen/Qwen2.5-7B-Instruct");
    }

    #[test]
    fn starter_tasks_roundtrip_jsonl() {
        let dir = tempdir().unwrap();
        let train_path = dir.path().join("tasks/train.jsonl");
        let eval_path = dir.path().join("tasks/eval.jsonl");

        write_tasks_jsonl(&train_path, &starter_train_tasks()).unwrap();
        write_tasks_jsonl(&eval_path, &starter_eval_tasks()).unwrap();

        let train = load_tasks_jsonl(&train_path).unwrap();
        let eval = load_tasks_jsonl(&eval_path).unwrap();
        assert_eq!(train.len(), 4);
        assert_eq!(eval.len(), 4);
        assert_eq!(train[0].id, "train_json_1");
        assert_eq!(eval[2].constraints.expected_answer.as_deref(), Some("42"));
    }
}
