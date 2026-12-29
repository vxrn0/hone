use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TaskDomain {
    #[default]
    StrictIf,
    Reasoning,
    Code,
    ToolUse,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum OutputFormat {
    #[default]
    Plain,
    Json,
    JsonObject,
    CodeBlock,
    Diff,
    ExactTag,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SandboxApplyMode {
    #[default]
    WriteFile,
    JsonFileMap,
    UnifiedDiff,
}

fn default_tool_parameters() -> serde_json::Value {
    serde_json::json!({
        "type": "object",
        "properties": {}
    })
}

/// Tool schema exposed to models via OpenAI-compatible `tools` payloads.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolDefinition {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default = "default_tool_parameters")]
    pub parameters: serde_json::Value,
    /// Optional deterministic tool response used when no `exec_cmd` is configured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mock_result: Option<String>,
    /// Optional shell command run with tool arguments JSON on stdin and `HONE_TOOL_NAME` in env.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exec_cmd: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCallRecord>,
}

impl ChatMessage {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            tool_call_id: None,
            name: None,
            tool_calls: Vec::new(),
        }
    }

    pub fn assistant_tool_calls(
        content: impl Into<String>,
        tool_calls: Vec<ToolCallRecord>,
    ) -> Self {
        Self {
            role: "assistant".to_string(),
            content: content.into(),
            tool_call_id: None,
            name: None,
            tool_calls,
        }
    }

    pub fn tool_result(
        tool_call_id: impl Into<String>,
        name: impl Into<String>,
        content: impl Into<String>,
    ) -> Self {
        Self {
            role: "tool".to_string(),
            content: content.into(),
            tool_call_id: Some(tool_call_id.into()),
            name: Some(name.into()),
            tool_calls: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct TaskConstraints {
    pub format: OutputFormat,
    pub required_keys: Vec<String>,
    pub exact_tag: Option<String>,
    pub forbidden_phrases: Vec<String>,
    pub must_contain: Vec<String>,
    pub must_not_contain: Vec<String>,
    pub regex_match: Option<String>,
    pub max_think_tokens: Option<usize>,
    pub max_tool_calls: Option<usize>,
    pub max_turns: Option<usize>,
    pub required_tools: Vec<String>,
    pub expected_language: Option<String>,
    pub required_edit_targets: Vec<String>,
    pub expected_answer: Option<String>,
    pub answer_tag: Option<String>,
    pub answer_tolerance: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SandboxSpec {
    #[serde(default)]
    pub files: BTreeMap<String, String>,
    #[serde(default)]
    pub test_files: BTreeMap<String, String>,
    #[serde(default)]
    pub apply_mode: SandboxApplyMode,
    #[serde(default)]
    pub target_file: Option<String>,
    #[serde(default)]
    pub setup_cmd: Option<String>,
    pub check_cmd: String,
    #[serde(default)]
    pub timeout_secs: Option<u64>,
    #[serde(default)]
    pub protected_paths: Vec<String>,
    #[serde(default)]
    pub require_complete_edits: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Task {
    pub id: String,
    #[serde(default)]
    pub domain: TaskDomain,
    pub prompt: String,
    #[serde(default)]
    pub system_prompt: Option<String>,
    #[serde(default)]
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub tools: Vec<ToolDefinition>,
    #[serde(default)]
    pub constraints: TaskConstraints,
    #[serde(default)]
    pub sandbox: Option<SandboxSpec>,
    #[serde(default)]
    pub metadata: serde_json::Value,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallRecord {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Rollout {
    pub task_id: String,
    pub prompt: String,
    pub raw_output: String,
    #[serde(default)]
    pub think_text: Option<String>,
    pub answer_text: String,
    #[serde(default)]
    pub tool_calls: Vec<ToolCallRecord>,
    #[serde(default)]
    pub turns: usize,
    #[serde(default)]
    pub transcript: Vec<ChatMessage>,
    #[serde(default)]
    pub think_tokens: usize,
    #[serde(default)]
    pub answer_tokens: usize,
    #[serde(default)]
    pub mean_logprob: Option<f64>,
    #[serde(default)]
    pub token_ids: Option<Vec<u32>>,
    #[serde(default)]
    pub token_logprobs: Option<Vec<f64>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerifierOutcome {
    pub name: String,
    pub score: f64,
    pub penalty: f64,
    pub passed: bool,
    pub weight: f64,
    pub details: String,
    #[serde(default)]
    pub metrics: BTreeMap<String, f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerificationReport {
    pub task_id: String,
    pub overall_reward: f64,
    pub hard_pass: bool,
    pub outcomes: Vec<VerifierOutcome>,
    #[serde(default)]
    pub sub_metrics: BTreeMap<String, f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct AggregatedMetrics {
    pub total: usize,
    pub mean_reward: f64,
    pub hard_pass_rate: f64,
    pub sub_metrics: BTreeMap<String, f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreferencePair {
    pub task_id: String,
    pub prompt: String,
    #[serde(default)]
    pub system_prompt: Option<String>,
    #[serde(default)]
    pub messages: Vec<ChatMessage>,
    pub chosen: String,
    pub rejected: String,
    pub chosen_reward: f64,
    pub rejected_reward: f64,
    pub margin: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainBatchItem {
    pub task_id: String,
    pub prompt: String,
    #[serde(default)]
    pub system_prompt: Option<String>,
    #[serde(default)]
    pub messages: Vec<ChatMessage>,
    pub response: String,
    pub reward: f64,
    pub advantage: f64,
    pub hard_pass: bool,
    #[serde(default)]
    pub mean_logprob: Option<f64>,
    #[serde(default)]
    pub token_ids: Option<Vec<u32>>,
    #[serde(default)]
    pub token_logprobs: Option<Vec<f64>>,
    #[serde(default)]
    pub group_id: Option<String>,
    #[serde(default = "default_item_weight")]
    pub weight: f64,
}

fn default_item_weight() -> f64 {
    1.0
}

fn default_batch_version() -> u32 {
    2
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainBatchV2 {
    #[serde(default = "default_batch_version")]
    pub version: u32,
    #[serde(default)]
    pub items: Vec<TrainBatchItem>,
    #[serde(default)]
    pub preferences: Vec<PreferencePair>,
}

impl Default for TrainBatchV2 {
    fn default() -> Self {
        Self {
            version: default_batch_version(),
            items: Vec::new(),
            preferences: Vec::new(),
        }
    }
}

pub trait VerifierPipeline: Send + Sync {
    fn verify(&self, task: &Task, rollout: &Rollout) -> VerificationReport;
}

/// Splits `<think>...</think>` reasoning from the visible answer text.
/// Returns `(think_text, answer_text, unclosed_think)`.
pub fn split_think_and_answer(raw: &str) -> (Option<String>, String, bool) {
    const OPEN: &str = "<think>";
    const CLOSE: &str = "</think>";

    let Some(start) = raw.find(OPEN) else {
        return (None, raw.trim().to_string(), false);
    };

    let after_open = &raw[start + OPEN.len()..];
    if let Some(end_rel) = after_open.find(CLOSE) {
        let think = after_open[..end_rel].trim().to_string();
        let prefix = raw[..start].trim();
        let suffix = after_open[end_rel + CLOSE.len()..].trim();
        let answer = match (prefix.is_empty(), suffix.is_empty()) {
            (true, true) => String::new(),
            (true, false) => suffix.to_string(),
            (false, true) => prefix.to_string(),
            (false, false) => format!("{prefix}\n{suffix}"),
        };
        (Some(think), answer, false)
    } else {
        let think = after_open.trim().to_string();
        let answer = raw[..start].trim().to_string();
        (Some(think), answer, true)
    }
}

/// Estimates token count using a simple word/character heuristic (0 for empty/whitespace).
pub fn estimate_tokens(text: &str) -> usize {
    if text.trim().is_empty() {
        return 0;
    }
    let words = text.split_whitespace().count();
    let chars = text.chars().count();
    ((words * 4).div_ceil(3)).max(chars.div_ceil(4)).max(1)
}

/// Loads tasks from a JSONL file, skipping blank lines and reporting line numbers on errors.
pub fn load_tasks_jsonl(path: &Path) -> Result<Vec<Task>> {
    let content = fs::read_to_string(path)
        .with_context(|| format!("failed to read tasks file {}", path.display()))?;
    let mut tasks = Vec::new();
    for (idx, line) in content.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let task: Task = serde_json::from_str(trimmed).with_context(|| {
            format!(
                "failed to parse task at {} line {}",
                path.display(),
                idx + 1
            )
        })?;
        tasks.push(task);
    }
    Ok(tasks)
}

/// Aggregates verification reports into mean reward, hard pass rate, and averaged sub-metrics.
pub fn aggregate_reports(reports: &[VerificationReport]) -> AggregatedMetrics {
    if reports.is_empty() {
        return AggregatedMetrics::default();
    }

    let total = reports.len();
    let total_f = total as f64;
    let sum_reward: f64 = reports.iter().map(|r| r.overall_reward).sum();
    let pass_count = reports.iter().filter(|r| r.hard_pass).count();

    let mut metric_acc: BTreeMap<String, (f64, usize)> = BTreeMap::new();
    for report in reports {
        for (key, &val) in &report.sub_metrics {
            let entry = metric_acc.entry(key.clone()).or_insert((0.0, 0));
            entry.0 += val;
            entry.1 += 1;
        }
    }

    let sub_metrics = metric_acc
        .into_iter()
        .map(|(k, (sum, count))| (k, sum / count as f64))
        .collect();

    AggregatedMetrics {
        total,
        mean_reward: sum_reward / total_f,
        hard_pass_rate: pass_count as f64 / total_f,
        sub_metrics,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    #[test]
    fn split_think_handles_normal_none_and_unclosed() {
        assert_eq!(
            split_think_and_answer("<think>step 1</think>final answer"),
            (Some("step 1".into()), "final answer".into(), false)
        );
        assert_eq!(
            split_think_and_answer("plain answer"),
            (None, "plain answer".into(), false)
        );
        assert_eq!(
            split_think_and_answer("<think>still thinking"),
            (Some("still thinking".into()), String::new(), true)
        );
    }

    #[test]
    fn estimate_tokens_handles_empty_and_non_empty() {
        assert_eq!(estimate_tokens(""), 0);
        assert_eq!(estimate_tokens("   \n\t "), 0);
        assert!(estimate_tokens("hello world") >= 2);
    }

    #[test]
    fn load_tasks_jsonl_skips_blanks_and_reports_line_numbers() {
        let mut f = NamedTempFile::new().unwrap();
        writeln!(f, r#"{{"id":"t1","prompt":"hi"}}"#).unwrap();
        writeln!(f).unwrap();
        writeln!(f, r#"{{"id":"t2","domain":"code","prompt":"fix"}}"#).unwrap();
        let tasks = load_tasks_jsonl(f.path()).unwrap();
        assert_eq!(tasks.len(), 2);
        assert_eq!(tasks[0].domain, TaskDomain::StrictIf);
        assert_eq!(tasks[1].domain, TaskDomain::Code);

        let mut bad = NamedTempFile::new().unwrap();
        writeln!(bad, r#"{{"id":"t1","prompt":"hi"}}"#).unwrap();
        writeln!(bad, "{{not json").unwrap();
        let err = load_tasks_jsonl(bad.path()).unwrap_err().to_string();
        assert!(err.contains("line 2"), "unexpected error: {err}");
    }

    #[test]
    fn aggregate_reports_computes_means() {
        assert_eq!(aggregate_reports(&[]), AggregatedMetrics::default());

        let r1 = VerificationReport {
            task_id: "t1".into(),
            overall_reward: 1.0,
            hard_pass: true,
            outcomes: vec![],
            sub_metrics: BTreeMap::from([("format".into(), 1.0)]),
        };
        let r2 = VerificationReport {
            task_id: "t2".into(),
            overall_reward: 0.5,
            hard_pass: false,
            outcomes: vec![],
            sub_metrics: BTreeMap::from([("format".into(), 0.0)]),
        };
        let agg = aggregate_reports(&[r1, r2]);
        assert_eq!(agg.total, 2);
        assert!((agg.mean_reward - 0.75).abs() < 1e-9);
        assert!((agg.hard_pass_rate - 0.5).abs() < 1e-9);
        assert!((agg.sub_metrics["format"] - 0.5).abs() < 1e-9);
    }

    #[test]
    fn train_batch_v2_json_roundtrip() {
        let batch = TrainBatchV2 {
            version: 2,
            items: vec![TrainBatchItem {
                task_id: "t1".into(),
                prompt: "p".into(),
                system_prompt: None,
                messages: vec![],
                response: "r".into(),
                reward: 0.9,
                advantage: 0.4,
                hard_pass: true,
                mean_logprob: Some(-0.2),
                token_ids: Some(vec![1, 2]),
                token_logprobs: Some(vec![-0.1, -0.3]),
                group_id: Some("g1".into()),
                weight: 1.0,
            }],
            preferences: vec![PreferencePair {
                task_id: "t1".into(),
                prompt: "p".into(),
                system_prompt: None,
                messages: vec![],
                chosen: "good".into(),
                rejected: "bad".into(),
                chosen_reward: 1.0,
                rejected_reward: 0.0,
                margin: 1.0,
            }],
        };
        let json = serde_json::to_string(&batch).unwrap();
        let decoded: TrainBatchV2 = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, batch);
    }
}
