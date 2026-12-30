use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tempfile::NamedTempFile;

use crate::types::{
    ChatMessage, OutputFormat, SandboxApplyMode, SandboxSpec, Task, TaskConstraints, TaskDomain,
};

const HF_DATASETS_SERVER: &str = "https://datasets-server.huggingface.co";
const HF_PAGE_SIZE: usize = 100;
const HF_TIMEOUT: Duration = Duration::from_secs(60);

/// Built-in HuggingFace dataset preset mapped to Hone's verifier schemas.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DatasetPreset {
    pub name: &'static str,
    pub hf_dataset: &'static str,
    pub hf_config: &'static str,
    pub train_split: &'static str,
    pub eval_split: Option<&'static str>,
    pub domain: TaskDomain,
    pub description: &'static str,
}

pub const BUILTIN_PRESETS: &[DatasetPreset] = &[
    DatasetPreset {
        name: "math",
        hf_dataset: "openai/gsm8k",
        hf_config: "main",
        train_split: "train",
        eval_split: Some("test"),
        domain: TaskDomain::Reasoning,
        description: "GSM8K grade-school math word problems (exact numeric <answer> match)",
    },
    DatasetPreset {
        name: "code",
        hf_dataset: "google-research-datasets/mbpp",
        hf_config: "sanitized",
        train_split: "train",
        eval_split: Some("test"),
        domain: TaskDomain::Code,
        description: "MBPP sanitized Python function synthesis (sandbox pytest-free assertions)",
    },
    DatasetPreset {
        name: "json",
        hf_dataset: "NousResearch/json-mode-eval",
        hf_config: "default",
        train_split: "train",
        eval_split: None,
        domain: TaskDomain::StrictIf,
        description: "NousResearch JSON-mode schema compliance tasks (required_keys checks)",
    },
];

pub fn find_preset(name: &str) -> Option<&'static DatasetPreset> {
    let lower = name.trim().to_ascii_lowercase();
    BUILTIN_PRESETS.iter().find(|p| p.name == lower)
}

#[derive(Debug, Clone)]
pub struct PullRequest {
    pub source: String,
    pub hf_config: Option<String>,
    pub split: Option<String>,
    pub eval_split: Option<String>,
    pub domain_override: Option<TaskDomain>,
    pub train_limit: usize,
    pub eval_limit: usize,
}

#[derive(Debug, Clone)]
pub struct PullResult {
    pub hf_dataset: String,
    pub hf_config: String,
    pub train_split: String,
    pub eval_split: Option<String>,
    pub train_tasks: Vec<Task>,
    pub eval_tasks: Vec<Task>,
}

#[derive(Debug, Deserialize)]
struct HfSplitsResponse {
    #[serde(default)]
    splits: Vec<HfSplitEntry>,
}

#[derive(Debug, Deserialize)]
struct HfSplitEntry {
    config: String,
    split: String,
}

#[derive(Debug, Deserialize)]
struct HfRowsResponse {
    #[serde(default)]
    rows: Vec<HfRowWrapper>,
}

#[derive(Debug, Deserialize)]
struct HfRowWrapper {
    row_idx: usize,
    row: Value,
}

/// Pulls tasks from a built-in preset name or a HuggingFace dataset repo (`owner/name`).
pub fn pull_dataset(req: &PullRequest) -> Result<PullResult> {
    let preset = find_preset(&req.source);
    let hf_dataset = preset
        .map(|p| p.hf_dataset.to_string())
        .unwrap_or_else(|| req.source.trim().to_string());
    if !hf_dataset.contains('/') {
        let names: Vec<&str> = BUILTIN_PRESETS.iter().map(|p| p.name).collect();
        bail!(
            "unknown dataset source '{}'; use a built-in preset ({}) or a HuggingFace repo ID like owner/dataset",
            req.source,
            names.join(", ")
        );
    }

    let agent = build_hf_agent();
    let (resolved_config, resolved_train_split) = resolve_config_and_split(
        &agent,
        &hf_dataset,
        req.hf_config
            .as_deref()
            .or_else(|| preset.map(|p| p.hf_config)),
        req.split
            .as_deref()
            .or_else(|| preset.map(|p| p.train_split)),
    )?;
    let resolved_eval_split = req
        .eval_split
        .clone()
        .or_else(|| preset.and_then(|p| p.eval_split.map(str::to_string)));
    let domain = req
        .domain_override
        .or_else(|| preset.map(|p| p.domain))
        .unwrap_or(TaskDomain::StrictIf);

    let (train_rows, eval_rows) = if let Some(eval_split) = resolved_eval_split.as_deref() {
        let train = fetch_hf_rows(
            &agent,
            &hf_dataset,
            &resolved_config,
            &resolved_train_split,
            req.train_limit,
        )?;
        let eval = if req.eval_limit > 0 {
            fetch_hf_rows(
                &agent,
                &hf_dataset,
                &resolved_config,
                eval_split,
                req.eval_limit,
            )?
        } else {
            Vec::new()
        };
        (train, eval)
    } else {
        let total = req.train_limit.saturating_add(req.eval_limit);
        let mut all = fetch_hf_rows(
            &agent,
            &hf_dataset,
            &resolved_config,
            &resolved_train_split,
            total,
        )?;
        let split_at = all
            .len()
            .saturating_sub(req.eval_limit)
            .min(req.train_limit);
        let eval = if req.eval_limit > 0 && split_at < all.len() {
            all.split_off(split_at)
        } else {
            Vec::new()
        };
        (all, eval)
    };

    let prefix = sanitize_id_prefix(&hf_dataset);
    let train_tasks = train_rows
        .iter()
        .filter_map(|(idx, row)| map_hf_row(row, &format!("{prefix}_train_{idx}"), domain, preset))
        .collect::<Vec<_>>();
    let eval_tasks = eval_rows
        .iter()
        .filter_map(|(idx, row)| map_hf_row(row, &format!("{prefix}_eval_{idx}"), domain, preset))
        .collect::<Vec<_>>();

    if train_tasks.is_empty() {
        bail!(
            "no compatible tasks could be mapped from {hf_dataset} (config={resolved_config}, split={resolved_train_split})"
        );
    }

    Ok(PullResult {
        hf_dataset,
        hf_config: resolved_config,
        train_split: resolved_train_split,
        eval_split: resolved_eval_split,
        train_tasks,
        eval_tasks,
    })
}

/// Writes `tasks` as newline-delimited JSON atomically, creating parent directories if needed.
pub fn write_tasks_jsonl(path: &Path, tasks: &[Task], append: bool) -> Result<usize> {
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    fs::create_dir_all(parent)
        .with_context(|| format!("failed to create directory {}", parent.display()))?;

    let mut payload = if append && path.is_file() {
        let mut existing = fs::read_to_string(path)
            .with_context(|| format!("failed to read existing tasks file {}", path.display()))?;
        if !existing.is_empty() && !existing.ends_with('\n') {
            existing.push('\n');
        }
        existing
    } else {
        String::new()
    };

    for task in tasks {
        let line = serde_json::to_string(task).context("failed to serialize task to JSON")?;
        payload.push_str(&line);
        payload.push('\n');
    }

    let mut tmp = NamedTempFile::new_in(parent)
        .with_context(|| format!("failed to create temp file in {}", parent.display()))?;
    tmp.write_all(payload.as_bytes())
        .with_context(|| format!("failed to write temp file for {}", path.display()))?;
    tmp.as_file()
        .sync_all()
        .with_context(|| format!("failed to sync temp file for {}", path.display()))?;
    tmp.persist(path)
        .map_err(|e| e.error)
        .with_context(|| format!("failed to persist {}", path.display()))?;

    if let Ok(dir) = File::open(parent) {
        let _ = dir.sync_all();
    }
    Ok(tasks.len())
}

/// Maps a single HuggingFace row JSON object into a `Task` using preset or heuristic rules.
pub fn map_hf_row(
    row: &Value,
    default_id: &str,
    domain: TaskDomain,
    preset: Option<&DatasetPreset>,
) -> Option<Task> {
    match preset.map(|p| p.name) {
        Some("math") => map_gsm8k_row(row, default_id),
        Some("code") => map_mbpp_row(row, default_id),
        Some("json") => map_json_mode_row(row, default_id),
        _ => map_generic_row(row, default_id, domain),
    }
}

fn map_gsm8k_row(row: &Value, default_id: &str) -> Option<Task> {
    let question = non_empty_str(row.get("question"))?;
    let expected = row
        .get("answer")
        .and_then(Value::as_str)
        .and_then(extract_gsm8k_answer);
    Some(Task {
        id: default_id.to_string(),
        domain: TaskDomain::Reasoning,
        prompt: format!(
            "{question}\nSolve step by step and end with your final numeric answer in <answer>...</answer>."
        ),
        system_prompt: None,
        messages: Vec::new(),
        tools: Vec::new(),
        constraints: TaskConstraints {
            format: OutputFormat::ExactTag,
            exact_tag: Some("answer".to_string()),
            expected_answer: expected,
            answer_tag: Some("answer".to_string()),
            ..Default::default()
        },
        sandbox: None,
        metadata: serde_json::json!({ "source": "openai/gsm8k" }),
    })
}

fn extract_gsm8k_answer(raw: &str) -> Option<String> {
    let tail = raw
        .rsplit_once("####")
        .map(|(_, after)| after)
        .unwrap_or(raw);
    let cleaned = tail.trim().replace(',', "");
    (!cleaned.is_empty()).then_some(cleaned)
}

fn map_mbpp_row(row: &Value, default_id: &str) -> Option<Task> {
    let prompt = non_empty_str(row.get("prompt")).or_else(|| non_empty_str(row.get("text")))?;
    let task_id = row
        .get("task_id")
        .and_then(|v| {
            v.as_u64()
                .map(|n| format!("mbpp_{n}"))
                .or_else(|| v.as_str().map(str::to_string))
        })
        .unwrap_or_else(|| default_id.to_string());

    let imports = string_array(row.get("test_imports"));
    let tests = string_array(row.get("test_list"));
    let sandbox = if !tests.is_empty() {
        let mut test_src = String::new();
        for imp in &imports {
            test_src.push_str(imp.trim());
            test_src.push('\n');
        }
        test_src.push_str("from solution import *\n\n");
        for test in &tests {
            test_src.push_str(test.trim());
            test_src.push('\n');
        }
        test_src.push_str("\nprint('OK')\n");

        Some(SandboxSpec {
            files: BTreeMap::new(),
            test_files: BTreeMap::from([("test_solution.py".to_string(), test_src)]),
            apply_mode: SandboxApplyMode::WriteFile,
            target_file: Some("solution.py".to_string()),
            setup_cmd: None,
            check_cmd: "python3 test_solution.py".to_string(),
            timeout_secs: Some(15),
            protected_paths: vec!["test_solution.py".to_string()],
            require_complete_edits: true,
        })
    } else {
        None
    };

    let first_test = tests.first().map(|s| s.trim()).filter(|s| !s.is_empty());
    let prompt_with_example = match first_test {
        Some(example) => format!(
            "{prompt}\nExample test:\n{example}\nReturn only a ```python ... ``` code block."
        ),
        None => format!("{prompt}\nReturn only a ```python ... ``` code block."),
    };

    Some(Task {
        id: task_id,
        domain: TaskDomain::Code,
        prompt: prompt_with_example,
        system_prompt: None,
        messages: Vec::new(),
        tools: Vec::new(),
        constraints: TaskConstraints {
            format: OutputFormat::CodeBlock,
            expected_language: Some("python".to_string()),
            ..Default::default()
        },
        sandbox,
        metadata: serde_json::json!({ "source": "google-research-datasets/mbpp" }),
    })
}

fn map_json_mode_row(row: &Value, default_id: &str) -> Option<Task> {
    let (system_prompt, messages, prompt) = extract_prompt_and_messages(row.get("prompt")?)?;
    let required_keys = extract_required_schema_keys(row.get("schema"));
    Some(Task {
        id: default_id.to_string(),
        domain: TaskDomain::StrictIf,
        prompt,
        system_prompt,
        messages,
        tools: Vec::new(),
        constraints: TaskConstraints {
            format: OutputFormat::JsonObject,
            required_keys,
            ..Default::default()
        },
        sandbox: None,
        metadata: serde_json::json!({ "source": "NousResearch/json-mode-eval" }),
    })
}

fn map_generic_row(row: &Value, default_id: &str, domain: TaskDomain) -> Option<Task> {
    let prompt_val = [
        "prompt",
        "question",
        "instruction",
        "problem",
        "input",
        "text",
    ]
    .into_iter()
    .find_map(|k| row.get(k))?;
    let (system_prompt, messages, prompt) = extract_prompt_and_messages(prompt_val)?;

    let expected_answer = ["expected_answer", "answer", "expected", "ground_truth"]
        .into_iter()
        .find_map(|k| non_empty_str(row.get(k)))
        .and_then(|s| extract_gsm8k_answer(&s));
    let required_keys = extract_required_schema_keys(row.get("schema"))
        .into_iter()
        .chain(string_array(row.get("required_keys")))
        .collect::<Vec<_>>();

    let mut constraints = TaskConstraints::default();
    match domain {
        TaskDomain::Reasoning => {
            constraints.format = OutputFormat::ExactTag;
            constraints.exact_tag = Some("answer".to_string());
            constraints.answer_tag = Some("answer".to_string());
            constraints.expected_answer = expected_answer;
        }
        TaskDomain::Code => {
            constraints.format = OutputFormat::CodeBlock;
            constraints.expected_language =
                non_empty_str(row.get("language")).or_else(|| Some("python".to_string()));
        }
        TaskDomain::StrictIf => {
            if !required_keys.is_empty() || row.get("schema").is_some() {
                constraints.format = OutputFormat::JsonObject;
                constraints.required_keys = required_keys;
            }
        }
        TaskDomain::ToolUse => {
            constraints.max_tool_calls = row
                .get("max_tool_calls")
                .and_then(Value::as_u64)
                .map(|v| v as usize);
        }
    }

    let id = row
        .get("id")
        .or_else(|| row.get("task_id"))
        .and_then(|v| {
            v.as_str()
                .map(str::to_string)
                .or_else(|| v.as_u64().map(|n| format!("{default_id}_{n}")))
        })
        .unwrap_or_else(|| default_id.to_string());

    Some(Task {
        id,
        domain,
        prompt,
        system_prompt,
        messages,
        tools: Vec::new(),
        constraints,
        sandbox: None,
        metadata: Value::Null,
    })
}

fn extract_prompt_and_messages(val: &Value) -> Option<(Option<String>, Vec<ChatMessage>, String)> {
    if let Some(s) = val.as_str() {
        let trimmed = s.trim();
        return (!trimmed.is_empty()).then(|| (None, Vec::new(), trimmed.to_string()));
    }
    let arr = val.as_array()?;
    let mut system_prompt = None;
    let mut messages = Vec::new();
    for item in arr {
        let role = non_empty_str(item.get("role"))?;
        let content = item
            .get("content")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        if role == "system" && system_prompt.is_none() {
            system_prompt = Some(content.clone());
        } else {
            messages.push(ChatMessage::new(role, content));
        }
    }
    let last_user_prompt = messages
        .iter()
        .rev()
        .find(|m| m.role == "user" && !m.content.trim().is_empty())
        .map(|m| m.content.clone())
        .or_else(|| system_prompt.clone())
        .unwrap_or_default();
    if last_user_prompt.trim().is_empty() && messages.is_empty() {
        return None;
    }
    // Keep messages empty when there is only a single user prompt to avoid duplicating it.
    if messages.len() == 1 && messages[0].role == "user" {
        messages.clear();
    }
    Some((system_prompt, messages, last_user_prompt))
}

fn extract_required_schema_keys(val: Option<&Value>) -> Vec<String> {
    let Some(val) = val else {
        return Vec::new();
    };
    let parsed_owned;
    let schema = match val {
        Value::Object(_) => val,
        Value::String(s) => match serde_json::from_str::<Value>(s) {
            Ok(v) => {
                parsed_owned = v;
                &parsed_owned
            }
            Err(_) => return Vec::new(),
        },
        _ => return Vec::new(),
    };
    string_array(schema.get("required"))
}

fn non_empty_str(val: Option<&Value>) -> Option<String> {
    val.and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

fn string_array(val: Option<&Value>) -> Vec<String> {
    val.and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

fn build_hf_agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_global(Some(HF_TIMEOUT))
        .build()
        .into()
}

fn apply_hf_auth<B>(req: ureq::RequestBuilder<B>) -> ureq::RequestBuilder<B> {
    let token = std::env::var("HF_TOKEN")
        .or_else(|_| std::env::var("HUGGING_FACE_HUB_TOKEN"))
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty());
    match token {
        Some(t) => req.header("Authorization", &format!("Bearer {t}")),
        None => req,
    }
}

fn resolve_config_and_split(
    agent: &ureq::Agent,
    dataset: &str,
    config_opt: Option<&str>,
    split_opt: Option<&str>,
) -> Result<(String, String)> {
    if let (Some(c), Some(s)) = (config_opt, split_opt) {
        return Ok((c.to_string(), s.to_string()));
    }

    let url = format!(
        "{HF_DATASETS_SERVER}/splits?dataset={}",
        percent_encode(dataset)
    );
    let mut resp = apply_hf_auth(agent.get(&url))
        .call()
        .with_context(|| format!("failed to query HuggingFace splits at {url}"))?;
    let body: HfSplitsResponse = resp
        .body_mut()
        .read_json()
        .with_context(|| format!("failed to parse HuggingFace splits JSON from {url}"))?;
    if body.splits.is_empty() {
        bail!("HuggingFace dataset '{dataset}' exposes no viewer splits");
    }

    let picked = body
        .splits
        .iter()
        .find(|s| {
            config_opt.is_none_or(|c| s.config == c)
                && split_opt.is_none_or(|sp| s.split == sp)
                && (split_opt.is_some() || s.split == "train")
        })
        .or_else(|| {
            body.splits
                .iter()
                .find(|s| config_opt.is_none_or(|c| s.config == c))
        })
        .unwrap_or(&body.splits[0]);

    Ok((picked.config.clone(), picked.split.clone()))
}

fn fetch_hf_rows(
    agent: &ureq::Agent,
    dataset: &str,
    config: &str,
    split: &str,
    limit: usize,
) -> Result<Vec<(usize, Value)>> {
    let mut out = Vec::with_capacity(limit);
    let mut offset = 0usize;

    while out.len() < limit {
        let length = (limit - out.len()).min(HF_PAGE_SIZE);
        let url = format!(
            "{HF_DATASETS_SERVER}/rows?dataset={}&config={}&split={}&offset={offset}&length={length}",
            percent_encode(dataset),
            percent_encode(config),
            percent_encode(split),
        );
        let mut resp = apply_hf_auth(agent.get(&url))
            .call()
            .with_context(|| format!("failed to fetch rows from {url}"))?;
        let page: HfRowsResponse = resp
            .body_mut()
            .read_json()
            .with_context(|| format!("failed to parse rows JSON from {url}"))?;
        if page.rows.is_empty() {
            break;
        }
        let fetched = page.rows.len();
        for item in page.rows {
            out.push((item.row_idx, item.row));
        }
        offset += fetched;
        if fetched < length {
            break;
        }
    }

    Ok(out)
}

fn percent_encode(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for byte in input.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(byte as char);
        } else {
            use std::fmt::Write as _;
            let _ = write!(out, "%{byte:02X}");
        }
    }
    out
}

fn sanitize_id_prefix(dataset: &str) -> String {
    dataset
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect::<String>()
        .trim_matches('_')
        .to_string()
}

/// Summary printed cleanly by `hone dataset pull --json`.
#[derive(Debug, Clone, Serialize)]
pub struct PullSummary {
    pub hf_dataset: String,
    pub hf_config: String,
    pub train_split: String,
    pub eval_split: Option<String>,
    pub train_count: usize,
    pub eval_count: usize,
    pub train_path: String,
    pub eval_path: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::load_tasks_jsonl;
    use tempfile::tempdir;

    #[test]
    fn maps_gsm8k_mbpp_and_json_mode_rows() {
        let gsm = serde_json::json!({
            "question": "Natalia sold 48 clips in April and 24 in May. How many total?",
            "answer": "48 + 24 = 72\n#### 1,072"
        });
        let math_task =
            map_hf_row(&gsm, "gsm_0", TaskDomain::Reasoning, find_preset("math")).unwrap();
        assert_eq!(math_task.domain, TaskDomain::Reasoning);
        assert!(math_task.prompt.contains(
            "Solve step by step and end with your final numeric answer in <answer>...</answer>."
        ));
        assert_eq!(math_task.constraints.format, OutputFormat::ExactTag);
        assert_eq!(math_task.constraints.exact_tag.as_deref(), Some("answer"));
        assert_eq!(
            math_task.constraints.expected_answer.as_deref(),
            Some("1072")
        );
        assert_eq!(math_task.constraints.answer_tag.as_deref(), Some("answer"));

        let mbpp = serde_json::json!({
            "task_id": 2,
            "prompt": "Write a function add(a, b) returning their sum.",
            "test_imports": ["import math"],
            "test_list": ["assert add(2, 3) == 5"]
        });
        let code_task = map_hf_row(&mbpp, "mbpp_0", TaskDomain::Code, find_preset("code")).unwrap();
        assert_eq!(code_task.id, "mbpp_2");
        assert_eq!(code_task.domain, TaskDomain::Code);
        assert!(code_task.prompt.contains("assert add(2, 3) == 5"));
        let sandbox = code_task.sandbox.unwrap();
        assert_eq!(sandbox.target_file.as_deref(), Some("solution.py"));
        let test_src = &sandbox.test_files["test_solution.py"];
        assert!(test_src.contains("import math"));
        assert!(test_src.contains("from solution import *"));
        assert!(test_src.contains("assert add(2, 3) == 5"));

        let json_row = serde_json::json!({
            "prompt": [
                {"role": "system", "content": "Return JSON"},
                {"role": "user", "content": "Extract user record"}
            ],
            "schema": r#"{"type":"object","required":["name","age"]}"#
        });
        let json_task = map_hf_row(
            &json_row,
            "json_0",
            TaskDomain::StrictIf,
            find_preset("json"),
        )
        .unwrap();
        assert_eq!(json_task.domain, TaskDomain::StrictIf);
        assert_eq!(json_task.system_prompt.as_deref(), Some("Return JSON"));
        assert_eq!(json_task.prompt, "Extract user record");
        assert!(json_task.messages.is_empty());
        assert_eq!(
            json_task.constraints.required_keys,
            vec!["name".to_string(), "age".to_string()]
        );
    }

    #[test]
    fn write_tasks_jsonl_supports_overwrite_and_append() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("tasks/train.jsonl");
        let t1 = map_generic_row(
            &serde_json::json!({"id": "t1", "prompt": "hi"}),
            "d1",
            TaskDomain::StrictIf,
        )
        .unwrap();
        let t2 = map_generic_row(
            &serde_json::json!({"id": "t2", "prompt": "bye"}),
            "d2",
            TaskDomain::StrictIf,
        )
        .unwrap();

        write_tasks_jsonl(&path, std::slice::from_ref(&t1), false).unwrap();
        write_tasks_jsonl(&path, std::slice::from_ref(&t2), true).unwrap();
        let loaded = load_tasks_jsonl(&path).unwrap();
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded[0].id, "t1");
        assert_eq!(loaded[1].id, "t2");
    }

    #[test]
    fn percent_encode_encodes_slash_and_spaces() {
        assert_eq!(percent_encode("openai/gsm8k"), "openai%2Fgsm8k");
        assert_eq!(percent_encode("a b"), "a%20b");
    }
}
