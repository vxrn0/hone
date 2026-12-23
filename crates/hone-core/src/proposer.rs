use std::collections::HashSet;

use anyhow::Result;
use serde::{Deserialize, Serialize};

use crate::config::InferenceConfig;
use crate::inference::{run_task_rollout, DefaultToolExecutor, GenerateRequest, InferenceEngine};
use crate::types::{
    split_think_and_answer, OutputFormat, SandboxApplyMode, SandboxSpec, Task, TaskConstraints,
    TaskDomain, VerifierPipeline,
};

#[derive(Debug, Clone)]
pub struct ProposeRequest<'a> {
    pub count: usize,
    pub domain: TaskDomain,
    pub seed_tasks: &'a [Task],
    pub existing_train: &'a [Task],
    pub existing_eval: &'a [Task],
    pub generation: u64,
    pub verify_samples: usize,
    pub filter_frontier: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ProposeStats {
    pub attempted: usize,
    pub parsed: usize,
    pub validated: usize,
    pub accepted: usize,
    pub dropped_duplicate: usize,
    pub dropped_invalid: usize,
    pub dropped_frontier: usize,
}

#[derive(Debug, Clone)]
pub struct ProposeResult {
    pub tasks: Vec<Task>,
    pub stats: ProposeStats,
}

#[derive(Debug, Deserialize)]
struct RawProposedTask {
    prompt: String,
    #[serde(default)]
    expected_answer: Option<String>,
    #[serde(default)]
    required_keys: Vec<String>,
    #[serde(default)]
    test_code: Option<String>,
}

fn normalize_prompt(prompt: &str) -> String {
    prompt
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

fn extract_json_payload(text: &str) -> &str {
    let trimmed = text.trim();
    if trimmed.starts_with('{') {
        return trimmed;
    }
    if let Some(fence_start) = trimmed.find("```") {
        let rest = &trimmed[fence_start + 3..];
        let body = rest.split_once('\n').map(|(_, b)| b).unwrap_or(rest);
        if let Some(end) = body.find("```") {
            return body[..end].trim();
        }
    }
    if let (Some(start), Some(end)) = (trimmed.find('{'), trimmed.rfind('}')) {
        if start < end {
            return trimmed[start..=end].trim();
        }
    }
    trimmed
}

/// Builds a proposer prompt seeded from an optional example task in the target domain.
pub fn build_proposer_prompt(domain: TaskDomain, seed: Option<&Task>, index: usize) -> String {
    let seed_hint = seed
        .map(|t| {
            format!(
                "\nReference task style (create a DIFFERENT task):\n{}\n",
                t.prompt
            )
        })
        .unwrap_or_default();

    let schema_hint = match domain {
        TaskDomain::StrictIf => {
            r#"Return ONLY a JSON object: {"prompt":"...","required_keys":["key1","key2"]}. The prompt must ask for a JSON object containing all required_keys."#
        }
        TaskDomain::Reasoning => {
            r#"Return ONLY a JSON object: {"prompt":"...","expected_answer":"..."}. The prompt must ask for the final answer wrapped in <answer>...</answer>, and expected_answer must be exact and verifiable."#
        }
        TaskDomain::Code => {
            r#"Return ONLY a JSON object: {"prompt":"...","test_code":"from solution import *\nassert ..."}. Provide a Python function task and deterministic assert tests."#
        }
        TaskDomain::ToolUse => {
            r#"Return ONLY a JSON object: {"prompt":"...","required_keys":["status","answer"]}. Create a structured verification task."#
        }
    };

    format!(
        "Propose ONE novel, harder-than-trivial self-play training task #{index} for domain {domain:?}.{seed_hint}\n{schema_hint}"
    )
}

/// Parses and validates a raw proposer output into a verifiable `Task`.
pub fn parse_proposed_task(raw_output: &str, domain: TaskDomain, task_id: String) -> Option<Task> {
    let (_think, answer, unclosed) = split_think_and_answer(raw_output);
    if unclosed {
        return None;
    }
    let cleaned = extract_json_payload(&answer);
    let raw: RawProposedTask = serde_json::from_str(cleaned).ok()?;
    let prompt = raw.prompt.trim().to_string();
    if prompt.len() < 8 {
        return None;
    }

    match domain {
        TaskDomain::StrictIf | TaskDomain::ToolUse => {
            let required_keys: Vec<String> = raw
                .required_keys
                .into_iter()
                .map(|k| k.trim().to_string())
                .filter(|k| !k.is_empty())
                .collect();
            if required_keys.is_empty() {
                return None;
            }
            Some(Task {
                id: task_id,
                domain: TaskDomain::StrictIf,
                prompt,
                system_prompt: None,
                messages: Vec::new(),
                tools: Vec::new(),
                constraints: TaskConstraints {
                    format: OutputFormat::JsonObject,
                    required_keys,
                    ..Default::default()
                },
                sandbox: None,
                metadata: serde_json::json!({ "source": "self_play_proposer" }),
            })
        }
        TaskDomain::Reasoning => {
            let expected = raw
                .expected_answer
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())?;
            Some(Task {
                id: task_id,
                domain: TaskDomain::Reasoning,
                prompt,
                system_prompt: None,
                messages: Vec::new(),
                tools: Vec::new(),
                constraints: TaskConstraints {
                    format: OutputFormat::ExactTag,
                    exact_tag: Some("answer".to_string()),
                    answer_tag: Some("answer".to_string()),
                    expected_answer: Some(expected),
                    ..Default::default()
                },
                sandbox: None,
                metadata: serde_json::json!({ "source": "self_play_proposer" }),
            })
        }
        TaskDomain::Code => {
            let test_code = raw.test_code?.trim().to_string();
            if !test_code.contains("assert ") && !test_code.contains("assert(") {
                return None;
            }
            let full_test = if test_code.contains("from solution import") {
                format!("{test_code}\nprint('OK')\n")
            } else {
                format!("from solution import *\n\n{test_code}\nprint('OK')\n")
            };
            Some(Task {
                id: task_id,
                domain: TaskDomain::Code,
                prompt,
                system_prompt: None,
                messages: Vec::new(),
                tools: Vec::new(),
                constraints: TaskConstraints {
                    format: OutputFormat::CodeBlock,
                    expected_language: Some("python".to_string()),
                    ..Default::default()
                },
                sandbox: Some(SandboxSpec {
                    files: Default::default(),
                    test_files: [("test_solution.py".to_string(), full_test)]
                        .into_iter()
                        .collect(),
                    apply_mode: SandboxApplyMode::WriteFile,
                    target_file: Some("solution.py".to_string()),
                    setup_cmd: None,
                    check_cmd: "python3 test_solution.py".to_string(),
                    timeout_secs: Some(15),
                    protected_paths: vec!["test_solution.py".to_string()],
                    require_complete_edits: true,
                }),
                metadata: serde_json::json!({ "source": "self_play_proposer" }),
            })
        }
    }
}

fn next_unique_task_id(
    generation: u64,
    seq: &mut usize,
    existing_ids: &mut HashSet<String>,
) -> String {
    loop {
        *seq += 1;
        let candidate = format!("selfplay_g{generation}_{}", *seq);
        if existing_ids.insert(candidate.clone()) {
            return candidate;
        }
    }
}

/// Generates novel verifiable tasks using the active model, guarding against duplicates,
/// ID collisions, eval leakage, malformed specs, and (optionally) off-frontier tasks.
pub fn propose_tasks(
    req: &ProposeRequest<'_>,
    inference_cfg: &InferenceConfig,
    engine: &dyn InferenceEngine,
    verifier: &dyn VerifierPipeline,
) -> Result<ProposeResult> {
    let mut seen: HashSet<String> = req
        .existing_train
        .iter()
        .chain(req.existing_eval.iter())
        .map(|t| normalize_prompt(&t.prompt))
        .collect();
    let mut existing_ids: HashSet<String> = req
        .existing_train
        .iter()
        .chain(req.existing_eval.iter())
        .map(|t| t.id.clone())
        .collect();
    let mut id_seq = 0usize;
    let executor = DefaultToolExecutor::default();
    let mut tasks = Vec::new();
    let mut stats = ProposeStats::default();
    let max_attempts = req.count.saturating_mul(3).max(req.count);

    for attempt in 0..max_attempts {
        if tasks.len() >= req.count {
            break;
        }
        stats.attempted += 1;

        let seed =
            (!req.seed_tasks.is_empty()).then(|| &req.seed_tasks[attempt % req.seed_tasks.len()]);
        let prompt = build_proposer_prompt(req.domain, seed, attempt + 1);
        let task_id = next_unique_task_id(req.generation, &mut id_seq, &mut existing_ids);
        let gen_req = GenerateRequest {
            task_id: format!("propose_{task_id}"),
            prompt,
            system_prompt: Some(
                "You design concise, unambiguous, deterministically verifiable training tasks."
                    .to_string(),
            ),
            messages: Vec::new(),
            tools: Vec::new(),
            decoding: inference_cfg.decoding_for(false),
            sample_idx: attempt,
            seed: None,
            is_eval: false,
        };
        let resp = engine.generate(&gen_req)?;
        let Some(candidate) = parse_proposed_task(&resp.raw_output, req.domain, task_id) else {
            stats.dropped_invalid += 1;
            continue;
        };
        stats.parsed += 1;

        let norm = normalize_prompt(&candidate.prompt);
        if !seen.insert(norm) {
            stats.dropped_duplicate += 1;
            continue;
        }
        stats.validated += 1;

        if req.filter_frontier && req.verify_samples > 0 {
            let mut passes = 0usize;
            for sample_idx in 0..req.verify_samples {
                let rollout = run_task_rollout(
                    &candidate,
                    inference_cfg,
                    sample_idx,
                    false,
                    engine,
                    &executor,
                )?;
                if verifier.verify(&candidate, &rollout).hard_pass {
                    passes += 1;
                }
            }
            let keep = if req.verify_samples >= 2 {
                passes > 0 && passes < req.verify_samples
            } else {
                passes > 0
            };
            if !keep {
                stats.dropped_frontier += 1;
                continue;
            }
        }

        stats.accepted += 1;
        tasks.push(candidate);
    }

    Ok(ProposeResult { tasks, stats })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_strict_if_reasoning_and_code_proposals() {
        let json_out = r#"<think>ok</think>```json
{"prompt":"Return a JSON object describing a city.","required_keys":["city","pop"]}
```"#;
        let t_json = parse_proposed_task(json_out, TaskDomain::StrictIf, "p1".into()).unwrap();
        assert_eq!(t_json.constraints.format, OutputFormat::JsonObject);
        assert_eq!(t_json.constraints.required_keys, vec!["city", "pop"]);

        let math_out =
            r#"{"prompt":"Compute 6*7 inside <answer>...</answer>.","expected_answer":"42"}"#;
        let t_math = parse_proposed_task(math_out, TaskDomain::Reasoning, "p2".into()).unwrap();
        assert_eq!(t_math.constraints.expected_answer.as_deref(), Some("42"));

        let code_out =
            r#"{"prompt":"Write python function add(a, b).","test_code":"assert add(1, 2) == 3"}"#;
        let t_code = parse_proposed_task(code_out, TaskDomain::Code, "p3".into()).unwrap();
        let sb = t_code.sandbox.unwrap();
        assert!(sb.test_files["test_solution.py"].contains("from solution import *"));

        let no_assert = r#"{"prompt":"Write python function noop().","test_code":"print('OK')"}"#;
        assert!(parse_proposed_task(no_assert, TaskDomain::Code, "p4".into()).is_none());

        let prose_wrapped =
            "Sure, here is a task:\n```json\n{\"prompt\":\"Return JSON user profile.\",\"required_keys\":[\"name\"]}\n```\nHope this helps!";
        let t_prose =
            parse_proposed_task(prose_wrapped, TaskDomain::StrictIf, "p5".into()).unwrap();
        assert_eq!(t_prose.constraints.required_keys, vec!["name"]);
    }

    #[test]
    fn unique_task_ids_skip_existing_collisions() {
        let mut ids: HashSet<String> = ["selfplay_g1_1", "selfplay_g1_2"]
            .into_iter()
            .map(str::to_string)
            .collect();
        let mut seq = 0usize;
        assert_eq!(next_unique_task_id(1, &mut seq, &mut ids), "selfplay_g1_3");
        assert_eq!(next_unique_task_id(1, &mut seq, &mut ids), "selfplay_g1_4");
    }
}
