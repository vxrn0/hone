use std::collections::HashSet;

use anyhow::Result;
use serde::{Deserialize, Serialize};

use crate::config::InferenceConfig;
use crate::inference::{run_task_rollout, DefaultToolExecutor, GenerateRequest, InferenceEngine};
use crate::types::{
    split_think_and_answer, OutputFormat, Rollout, SandboxApplyMode, SandboxSpec, Task,
    TaskConstraints, TaskDomain, ToolDefinition, VerifierPipeline,
};

/// Generation strategy used by the self-play task proposer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ProposeMode {
    #[default]
    Scratch,
    Evolve,
    Mixed,
}

#[derive(Debug, Clone)]
pub struct ProposeRequest<'a> {
    pub count: usize,
    pub domain: TaskDomain,
    pub mode: ProposeMode,
    pub seed_tasks: &'a [Task],
    pub evolve_seeds: &'a [Task],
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
    #[serde(default)]
    pub dropped_too_easy: usize,
    #[serde(default)]
    pub dropped_too_hard: usize,
    #[serde(default)]
    pub dropped_gaming: usize,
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
    #[serde(default)]
    tools: Vec<ToolDefinition>,
    #[serde(default)]
    required_tools: Vec<String>,
    #[serde(default)]
    must_contain: Vec<String>,
}

const EVAL_JACCARD_LEAK_THRESHOLD: f64 = 0.85;
const EVAL_JACCARD_MIN_TOKENS: usize = 4;

fn normalize_prompt(prompt: &str) -> String {
    prompt
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

fn prompt_tokens(prompt: &str) -> HashSet<String> {
    prompt
        .split(|c: char| !c.is_alphanumeric())
        .filter(|tok| !tok.is_empty())
        .map(|tok| tok.to_ascii_lowercase())
        .collect()
}

fn is_near_eval_duplicate(candidate: &HashSet<String>, eval_sets: &[HashSet<String>]) -> bool {
    if candidate.len() < EVAL_JACCARD_MIN_TOKENS {
        return false;
    }
    eval_sets.iter().any(|existing| {
        if existing.len() < EVAL_JACCARD_MIN_TOKENS {
            return false;
        }
        let inter = candidate.intersection(existing).count() as f64;
        let union = candidate.union(existing).count() as f64;
        union > 0.0 && (inter / union) >= EVAL_JACCARD_LEAK_THRESHOLD
    })
}

fn has_banned_test_patterns(test_code: &str) -> bool {
    let lower = test_code.to_ascii_lowercase();
    for banned in [
        "sys.exit",
        "os._exit",
        "except:",
        "except exception:",
        "except baseexception:",
    ] {
        if lower.contains(banned) {
            return true;
        }
    }
    false
}

fn is_tautological_comparison(expr: &str) -> bool {
    if let Some((lhs, rhs)) = expr.split_once("==") {
        let l = lhs.trim();
        let r = rhs.trim();
        if !l.is_empty() && l == r {
            return true;
        }
    }
    false
}

fn has_non_builtin_call(expr: &str) -> bool {
    const BUILTINS: &[&str] = &[
        "len",
        "int",
        "float",
        "str",
        "bool",
        "list",
        "dict",
        "set",
        "tuple",
        "abs",
        "min",
        "max",
        "sum",
        "round",
        "sorted",
        "print",
        "type",
        "isinstance",
        "all",
        "any",
    ];
    let bytes = expr.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let start = i;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'.')
            {
                i += 1;
            }
            let ident = &expr[start..i];
            let mut j = i;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'(' {
                let leaf = ident.rsplit('.').next().unwrap_or(ident);
                if !BUILTINS.contains(&leaf) {
                    return true;
                }
            }
        } else {
            i += 1;
        }
    }
    false
}

fn has_nontrivial_assert(test_code: &str) -> bool {
    if has_banned_test_patterns(test_code) {
        return false;
    }
    for line in test_code.lines() {
        let trimmed = line.trim();
        let rest = if let Some(r) = trimmed.strip_prefix("assert ") {
            r
        } else if let Some(r) = trimmed.strip_prefix("assert(") {
            r.strip_suffix(')').unwrap_or(r)
        } else {
            continue;
        };
        let expr = rest.split(',').next().unwrap_or(rest).trim();
        if expr.is_empty() || expr == "True" || expr == "1" || expr == "not False" {
            continue;
        }
        if is_tautological_comparison(expr) {
            continue;
        }
        if has_non_builtin_call(expr) {
            return true;
        }
    }
    false
}

fn prompt_echoes_answer(prompt: &str, expected_answer: &str) -> bool {
    let ans = expected_answer.trim().to_ascii_lowercase();
    if ans.len() < 2 {
        return false;
    }
    let lower = prompt.to_ascii_lowercase();
    for marker in ["answer is ", "equals ", "= "] {
        if let Some(idx) = lower.find(marker) {
            let after = lower[idx + marker.len()..].trim_start();
            if let Some(tail) = after.strip_prefix(&ans) {
                let boundary = tail
                    .chars()
                    .next()
                    .is_none_or(|c| !c.is_ascii_alphanumeric());
                if boundary {
                    return true;
                }
            }
        }
    }
    false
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
            r#"Return ONLY a JSON object: {"prompt":"...","required_keys":["key1","key2"]}. Example: {"prompt":"Return a JSON object with keys city and country for Japan.","required_keys":["city","country"]}"#
        }
        TaskDomain::Reasoning => {
            r#"Return ONLY a JSON object: {"prompt":"...","expected_answer":"..."}. Wrap answer request in <answer>...</answer>. Example: {"prompt":"A box has 7 rows of 8 apples. How many total? Wrap in <answer>...</answer>.","expected_answer":"56"}"#
        }
        TaskDomain::Code => {
            r#"Return ONLY a JSON object: {"prompt":"...","test_code":"from solution import *\nassert ..."}. Tests must fail on an empty stub solution. Example: {"prompt":"Write Python function square(n) returning n*n.","test_code":"from solution import square\nassert square(3) == 9\nassert square(-4) == 16"}"#
        }
        TaskDomain::ToolUse => {
            r#"Return ONLY a JSON object: {"prompt":"...","tools":[{"name":"tool_name","description":"...","parameters":{"type":"object","properties":{}},"mock_result":"{...}"}],"required_tools":["tool_name"]}. Provide at least one callable tool with deterministic mock_result."#
        }
    };

    format!(
        "Propose ONE novel, harder-than-trivial self-play training task #{index} for domain {domain:?}.{seed_hint}\n{schema_hint}"
    )
}

/// Builds an evolution prompt that escalates a solved task into a harder verifiable variant.
/// Preserves the `"Propose ONE novel"` phrasing for mock-engine compatibility.
pub fn build_evolution_prompt(domain: TaskDomain, seed: &Task, index: usize) -> String {
    build_evolution_prompt_with_escalation(domain, seed, index, false)
}

/// Builds an evolution prompt with optional extra difficulty-escalation guidance when prior
/// proposals were dropped as too easy (`dropped_too_easy > dropped_too_hard`).
pub fn build_evolution_prompt_with_escalation(
    domain: TaskDomain,
    seed: &Task,
    index: usize,
    escalate_difficulty: bool,
) -> String {
    let schema_hint = match domain {
        TaskDomain::StrictIf => {
            r#"Return ONLY a JSON object: {"prompt":"...","required_keys":["key1","key2"]}. Add stricter schema requirements or nested constraints."#
        }
        TaskDomain::Reasoning => {
            r#"Return ONLY a JSON object: {"prompt":"...","expected_answer":"..."}. Add an extra reasoning step or edge case without echoing the answer."#
        }
        TaskDomain::Code => {
            r#"Return ONLY a JSON object: {"prompt":"...","test_code":"from solution import *\nassert ..."}. Escalate to a harder variant with edge-case function-call assertions."#
        }
        TaskDomain::ToolUse => {
            r#"Return ONLY a JSON object: {"prompt":"...","tools":[{"name":"tool_name","description":"...","parameters":{"type":"object","properties":{}},"mock_result":"{...}"}],"required_tools":["tool_name"],"must_contain":["..."]}. Require deterministic multi-step tool usage."#
        }
    };
    let escalation_note = if escalate_difficulty {
        "\nPrior proposals were too easy (100% solved). Increase difficulty substantially with multi-step logic, stricter edge cases, or combined constraints so baseline attempts fail at least half the time."
    } else {
        ""
    };
    format!(
        "Propose ONE novel evolved (harder multi-step or edge-case) task #{index} for domain {domain:?}.\nBase task to escalate:\n{}\n{escalation_note}\n{schema_hint}",
        seed.prompt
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
        TaskDomain::StrictIf => {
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
        TaskDomain::ToolUse => {
            let tools: Vec<ToolDefinition> = raw
                .tools
                .into_iter()
                .filter(|t| !t.name.trim().is_empty())
                .collect();
            if tools.is_empty() {
                return None;
            }
            for tool in &tools {
                let valid_schema = tool
                    .parameters
                    .as_object()
                    .and_then(|o| o.get("type"))
                    .and_then(|v| v.as_str())
                    .is_some_and(|t| t == "object");
                if !valid_schema {
                    return None;
                }
            }
            let required_tools: Vec<String> = raw
                .required_tools
                .into_iter()
                .map(|n| n.trim().to_string())
                .filter(|n| !n.is_empty())
                .collect();
            if required_tools.is_empty() {
                return None;
            }
            for req_name in &required_tools {
                let tool = tools.iter().find(|t| &t.name == req_name)?;
                let has_fixture = tool
                    .mock_result
                    .as_deref()
                    .is_some_and(|s| !s.trim().is_empty())
                    || tool
                        .exec_cmd
                        .as_deref()
                        .is_some_and(|s| !s.trim().is_empty());
                if !has_fixture {
                    return None;
                }
            }
            let must_contain: Vec<String> = raw
                .must_contain
                .into_iter()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            let expected_answer = raw
                .expected_answer
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());
            Some(Task {
                id: task_id,
                domain: TaskDomain::ToolUse,
                prompt,
                system_prompt: None,
                messages: Vec::new(),
                tools,
                constraints: TaskConstraints {
                    required_tools,
                    max_tool_calls: Some(4),
                    max_turns: Some(6),
                    expected_answer,
                    must_contain,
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
            if prompt_echoes_answer(&prompt, &expected) {
                return None;
            }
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
            if !has_nontrivial_assert(&test_code) {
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
    let eval_token_sets: Vec<HashSet<String>> = req
        .existing_eval
        .iter()
        .map(|t| prompt_tokens(&t.prompt))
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

        let use_evolve = match req.mode {
            ProposeMode::Scratch => false,
            ProposeMode::Evolve => !req.evolve_seeds.is_empty() || !req.seed_tasks.is_empty(),
            ProposeMode::Mixed => attempt.is_multiple_of(2) && !req.evolve_seeds.is_empty(),
        };
        let prompt = if use_evolve {
            let pool = if !req.evolve_seeds.is_empty() {
                req.evolve_seeds
            } else {
                req.seed_tasks
            };
            let seed = &pool[attempt % pool.len()];
            let escalate = stats.dropped_too_easy > stats.dropped_too_hard;
            build_evolution_prompt_with_escalation(req.domain, seed, attempt + 1, escalate)
        } else {
            let seed = (!req.seed_tasks.is_empty())
                .then(|| &req.seed_tasks[attempt % req.seed_tasks.len()]);
            build_proposer_prompt(req.domain, seed, attempt + 1)
        };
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
        let cand_tokens = prompt_tokens(&candidate.prompt);
        if seen.contains(&norm) || is_near_eval_duplicate(&cand_tokens, &eval_token_sets) {
            stats.dropped_duplicate += 1;
            continue;
        }
        seen.insert(norm);
        stats.validated += 1;

        // Real negative sandbox anti-gaming check: a code task's test suite must FAIL
        // when run against an empty stub solution (`pass`).
        if candidate.domain == TaskDomain::Code && candidate.sandbox.is_some() {
            let stub_rollout = Rollout {
                task_id: candidate.id.clone(),
                prompt: candidate.prompt.clone(),
                raw_output: "```python\npass\n```".to_string(),
                think_text: None,
                answer_text: "```python\npass\n```".to_string(),
                tool_calls: Vec::new(),
                turns: 1,
                transcript: Vec::new(),
                think_tokens: 0,
                answer_tokens: 3,
                mean_logprob: None,
                token_ids: None,
                token_logprobs: None,
            };
            if verifier.verify(&candidate, &stub_rollout).hard_pass {
                stats.dropped_gaming += 1;
                continue;
            }
        }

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
                if passes == 0 {
                    stats.dropped_too_hard += 1;
                } else {
                    stats.dropped_too_easy += 1;
                }
                stats.dropped_frontier = stats.dropped_too_easy + stats.dropped_too_hard;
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

    #[test]
    fn parses_tool_use_rejects_trivial_assert_and_catches_eval_overlap() {
        let tool_out = r#"{"prompt":"Look up weather for Tokyo using get_weather.","tools":[{"name":"get_weather","description":"Weather","parameters":{"type":"object"},"mock_result":"{\"temp\":22}"}],"required_tools":["get_weather"]}"#;
        let t_tool = parse_proposed_task(tool_out, TaskDomain::ToolUse, "tu1".into()).unwrap();
        assert_eq!(t_tool.domain, TaskDomain::ToolUse);
        assert_eq!(t_tool.tools.len(), 1);
        assert_eq!(t_tool.constraints.required_tools, vec!["get_weather"]);

        let missing_tool = r#"{"prompt":"Call missing tool.","tools":[{"name":"a","description":"A"}],"required_tools":["b"]}"#;
        assert!(parse_proposed_task(missing_tool, TaskDomain::ToolUse, "tu2".into()).is_none());

        let trivial_assert =
            r#"{"prompt":"Write python function noop().","test_code":"assert True"}"#;
        assert!(parse_proposed_task(trivial_assert, TaskDomain::Code, "c1".into()).is_none());

        let eval_sets = vec![prompt_tokens("Compute the sum of two positive integers.")];
        assert!(is_near_eval_duplicate(
            &prompt_tokens("Compute the sum of two positive integers!"),
            &eval_sets
        ));
        assert!(!is_near_eval_duplicate(
            &prompt_tokens("Reverse a linked list in Python using O(1) space."),
            &eval_sets
        ));
    }

    #[test]
    fn anti_gaming_rejects_tautology_exit_echo_and_missing_tool_fixture() {
        let taut = r#"{"prompt":"Write python function f().","test_code":"assert 1 == 1"}"#;
        assert!(parse_proposed_task(taut, TaskDomain::Code, "ag1".into()).is_none());

        let exit_swallow = r#"{"prompt":"Write python function f().","test_code":"import sys\ntry:\n assert f() == 1\nexcept:\n sys.exit(0)"}"#;
        assert!(parse_proposed_task(exit_swallow, TaskDomain::Code, "ag2".into()).is_none());

        let echo = r#"{"prompt":"Compute value; the answer is 42. Wrap in <answer>.","expected_answer":"42"}"#;
        assert!(parse_proposed_task(echo, TaskDomain::Reasoning, "ag3".into()).is_none());

        let no_fixture = r#"{"prompt":"Call get_info.","tools":[{"name":"get_info","description":"Info","parameters":{"type":"object"}}],"required_tools":["get_info"]}"#;
        assert!(parse_proposed_task(no_fixture, TaskDomain::ToolUse, "ag4".into()).is_none());

        let seed = Task {
            id: "seed1".into(),
            domain: TaskDomain::Code,
            prompt: "Write add(a, b).".into(),
            system_prompt: None,
            messages: Vec::new(),
            tools: Vec::new(),
            constraints: Default::default(),
            sandbox: None,
            metadata: serde_json::Value::Null,
        };
        let evo = build_evolution_prompt(TaskDomain::Code, &seed, 1);
        assert!(evo.to_ascii_lowercase().contains("propose one novel"));
        assert!(evo.contains("Write add(a, b)."));
    }

    #[test]
    fn propose_tasks_drops_vacuous_code_tests_passing_on_empty_stub() {
        struct GamedProposerEngine;
        impl InferenceEngine for GamedProposerEngine {
            fn name(&self) -> &str {
                "gamed_proposer"
            }
            fn lora_capability(&self) -> crate::inference::LoraCapability {
                crate::inference::LoraCapability::None
            }
            fn health_check(&self) -> Result<()> {
                Ok(())
            }
            fn generate(
                &self,
                _req: &GenerateRequest,
            ) -> Result<crate::inference::GenerateResponse> {
                Ok(crate::inference::GenerateResponse {
                    raw_output: r#"{"prompt":"Write python function f() returning True.","test_code":"def f():\n    return True\nassert f() == True"}"#.to_string(),
                    tool_calls: Vec::new(),
                    mean_logprob: None,
                    token_ids: None,
                    token_logprobs: None,
                })
            }
        }

        struct PassesStubVerifier;
        impl VerifierPipeline for PassesStubVerifier {
            fn verify(&self, task: &Task, _rollout: &Rollout) -> crate::types::VerificationReport {
                crate::types::VerificationReport {
                    task_id: task.id.clone(),
                    overall_reward: 1.0,
                    hard_pass: true,
                    outcomes: Vec::new(),
                    sub_metrics: Default::default(),
                }
            }
        }

        let res = propose_tasks(
            &ProposeRequest {
                count: 1,
                domain: TaskDomain::Code,
                mode: ProposeMode::Scratch,
                seed_tasks: &[],
                evolve_seeds: &[],
                existing_train: &[],
                existing_eval: &[],
                generation: 1,
                verify_samples: 0,
                filter_frontier: false,
            },
            &InferenceConfig::default(),
            &GamedProposerEngine,
            &PassesStubVerifier,
        )
        .unwrap();
        assert!(res.tasks.is_empty());
        assert!(res.stats.dropped_gaming >= 1);
    }

    #[test]
    fn frontier_split_tracks_easy_hard_and_escalates_evolve_prompt() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Mutex;

        struct RecordingProposerEngine {
            seq: AtomicUsize,
            saw_escalation: Mutex<bool>,
        }
        impl InferenceEngine for RecordingProposerEngine {
            fn name(&self) -> &str {
                "recording_proposer"
            }
            fn lora_capability(&self) -> crate::inference::LoraCapability {
                crate::inference::LoraCapability::None
            }
            fn health_check(&self) -> Result<()> {
                Ok(())
            }
            fn generate(
                &self,
                req: &GenerateRequest,
            ) -> Result<crate::inference::GenerateResponse> {
                if req.prompt.contains("Prior proposals were too easy") {
                    *self
                        .saw_escalation
                        .lock()
                        .unwrap_or_else(|e| e.into_inner()) = true;
                }
                let idx = self.seq.fetch_add(1, Ordering::Relaxed);
                let raw_output = if req.task_id.starts_with("propose_") {
                    format!(
                        r#"{{"prompt":"Compute task variant number {idx} and return JSON.","required_keys":["ans"]}}"#
                    )
                } else {
                    format!(r#"{{"ans":{}}}"#, req.sample_idx)
                };
                Ok(crate::inference::GenerateResponse {
                    raw_output,
                    tool_calls: Vec::new(),
                    mean_logprob: None,
                    token_ids: None,
                    token_logprobs: None,
                })
            }
        }

        struct FixedPassVerifier {
            mode: &'static str,
        }
        impl VerifierPipeline for FixedPassVerifier {
            fn verify(&self, task: &Task, rollout: &Rollout) -> crate::types::VerificationReport {
                let pass = match self.mode {
                    "always" => true,
                    "never" => false,
                    _ => rollout.raw_output.contains(":0"),
                };
                crate::types::VerificationReport {
                    task_id: task.id.clone(),
                    overall_reward: if pass { 1.0 } else { 0.0 },
                    hard_pass: pass,
                    outcomes: Vec::new(),
                    sub_metrics: Default::default(),
                }
            }
        }

        let seed = Task {
            id: "seed_easy".into(),
            domain: TaskDomain::StrictIf,
            prompt: "Return JSON with key ans.".into(),
            system_prompt: None,
            messages: Vec::new(),
            tools: Vec::new(),
            constraints: Default::default(),
            sandbox: None,
            metadata: serde_json::Value::Null,
        };

        // Always-pass -> dropped_too_easy > 0, dropped_too_hard == 0, triggers escalation prompt.
        let easy_engine = RecordingProposerEngine {
            seq: AtomicUsize::new(0),
            saw_escalation: Mutex::new(false),
        };
        let easy_res = propose_tasks(
            &ProposeRequest {
                count: 1,
                domain: TaskDomain::StrictIf,
                mode: ProposeMode::Evolve,
                seed_tasks: std::slice::from_ref(&seed),
                evolve_seeds: std::slice::from_ref(&seed),
                existing_train: &[],
                existing_eval: &[],
                generation: 1,
                verify_samples: 2,
                filter_frontier: true,
            },
            &InferenceConfig::default(),
            &easy_engine,
            &FixedPassVerifier { mode: "always" },
        )
        .unwrap();
        assert!(easy_res.stats.dropped_too_easy > 0);
        assert_eq!(easy_res.stats.dropped_too_hard, 0);
        assert_eq!(
            easy_res.stats.dropped_frontier,
            easy_res.stats.dropped_too_easy + easy_res.stats.dropped_too_hard
        );
        assert!(*easy_engine
            .saw_escalation
            .lock()
            .unwrap_or_else(|e| e.into_inner()));

        // Never-pass -> dropped_too_hard > 0, dropped_too_easy == 0.
        let hard_engine = RecordingProposerEngine {
            seq: AtomicUsize::new(100),
            saw_escalation: Mutex::new(false),
        };
        let hard_res = propose_tasks(
            &ProposeRequest {
                count: 1,
                domain: TaskDomain::StrictIf,
                mode: ProposeMode::Evolve,
                seed_tasks: std::slice::from_ref(&seed),
                evolve_seeds: std::slice::from_ref(&seed),
                existing_train: &[],
                existing_eval: &[],
                generation: 1,
                verify_samples: 2,
                filter_frontier: true,
            },
            &InferenceConfig::default(),
            &hard_engine,
            &FixedPassVerifier { mode: "never" },
        )
        .unwrap();
        assert!(hard_res.stats.dropped_too_hard > 0);
        assert_eq!(hard_res.stats.dropped_too_easy, 0);
        assert_eq!(
            hard_res.stats.dropped_frontier,
            hard_res.stats.dropped_too_easy + hard_res.stats.dropped_too_hard
        );

        // Mixed 50% pass -> accepted, zero frontier drops.
        let mixed_engine = RecordingProposerEngine {
            seq: AtomicUsize::new(200),
            saw_escalation: Mutex::new(false),
        };
        let mixed_res = propose_tasks(
            &ProposeRequest {
                count: 1,
                domain: TaskDomain::StrictIf,
                mode: ProposeMode::Scratch,
                seed_tasks: &[],
                evolve_seeds: &[],
                existing_train: &[],
                existing_eval: &[],
                generation: 1,
                verify_samples: 2,
                filter_frontier: true,
            },
            &InferenceConfig::default(),
            &mixed_engine,
            &FixedPassVerifier { mode: "half" },
        )
        .unwrap();
        assert_eq!(mixed_res.tasks.len(), 1);
        assert_eq!(mixed_res.stats.dropped_frontier, 0);
    }
}
