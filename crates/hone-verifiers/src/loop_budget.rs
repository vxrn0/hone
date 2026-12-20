use std::collections::{BTreeMap, HashMap, HashSet};

use hone_core::config::LoopBudgetConfig;
use hone_core::types::{estimate_tokens, split_think_and_answer, Rollout, Task, VerifierOutcome};
use serde_json::Value;

use crate::Verifier;

const SPIRAL_PHRASES: &[&str] = &[
    "wait,",
    "actually, let me reconsider",
    "let me double check",
    "hold on",
];

/// Verifies reasoning budget, loop/spiral repetition, and tool-call discipline.
pub struct LoopBudgetVerifier {
    cfg: LoopBudgetConfig,
}

impl LoopBudgetVerifier {
    pub fn new(cfg: LoopBudgetConfig) -> Self {
        Self { cfg }
    }
}

impl Verifier for LoopBudgetVerifier {
    fn name(&self) -> &'static str {
        "loop_budget"
    }

    fn evaluate(&self, task: &Task, rollout: &Rollout) -> Option<VerifierOutcome> {
        let think_tokens = if rollout.think_tokens > 0 {
            rollout.think_tokens
        } else {
            rollout
                .think_text
                .as_deref()
                .map(estimate_tokens)
                .unwrap_or(0)
        };
        let tool_calls_len = rollout.tool_calls.len();

        if split_think_and_answer(&rollout.raw_output).2 {
            return Some(VerifierOutcome {
                name: self.name().to_string(),
                score: 0.0,
                penalty: self.cfg.repeat_penalty,
                passed: false,
                weight: self.cfg.weight,
                details: "unclosed <think> tag".to_string(),
                metrics: metrics_map(think_tokens, tool_calls_len, 0, 0),
            });
        }

        let (mut score, mut penalty, mut passed) = (1.0_f64, 0.0_f64, true);
        let mut notes: Vec<String> = Vec::new();

        let max_think = task
            .constraints
            .max_think_tokens
            .unwrap_or(self.cfg.default_max_think_tokens);
        if think_tokens > max_think.saturating_mul(2) {
            score = 0.0;
            passed = false;
            penalty += 0.5 * self.cfg.repeat_penalty;
            notes.push(format!(
                "think tokens {think_tokens} exceeded 2x budget ({max_think})"
            ));
        } else if think_tokens > max_think {
            score = 1.0 - 0.75 * ((think_tokens - max_think) as f64 / max_think.max(1) as f64);
            notes.push(format!(
                "think tokens {think_tokens} exceeded budget {max_think}"
            ));
        }

        let mut spiral_hits = 0usize;
        if let Some(think) = rollout
            .think_text
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let max_ngram = max_sixgram_repeats(think);
            let lower = think.to_lowercase();
            spiral_hits = SPIRAL_PHRASES
                .iter()
                .map(|p| lower.matches(p).count())
                .sum();
            if max_ngram >= 3 || spiral_hits >= 3 {
                score = (score * 0.25).min(0.25);
                passed = false;
                penalty += self.cfg.repeat_penalty;
                notes.push(format!(
                    "reasoning loop (6gram={max_ngram}, spiral={spiral_hits})"
                ));
            } else if spiral_hits == 2 {
                score *= 0.6;
                notes.push("mild reasoning spiral (2 hits)".to_string());
            }
        }

        let max_tools = task
            .constraints
            .max_tool_calls
            .unwrap_or(self.cfg.default_max_tool_calls);
        if tool_calls_len > max_tools {
            passed = false;
            score *= 0.3;
            notes.push(format!(
                "tool calls {tool_calls_len} exceeded budget {max_tools}"
            ));
        }

        let mut seen = HashSet::new();
        let mut duplicate_tool_calls = 0usize;
        for tc in &rollout.tool_calls {
            if !seen.insert((tc.name.clone(), canonical_args(&tc.arguments))) {
                duplicate_tool_calls += 1;
            }
        }
        if duplicate_tool_calls > 0 {
            passed = false;
            score *= 0.5;
            penalty += 0.5 * self.cfg.repeat_penalty;
            notes.push(format!("{duplicate_tool_calls} duplicate tool call(s)"));
        }

        let details = if notes.is_empty() {
            "within loop and tool budgets".to_string()
        } else {
            notes.join("; ")
        };

        Some(VerifierOutcome {
            name: self.name().to_string(),
            score: score.clamp(0.0, 1.0),
            penalty,
            passed,
            weight: self.cfg.weight,
            details,
            metrics: metrics_map(
                think_tokens,
                tool_calls_len,
                duplicate_tool_calls,
                spiral_hits,
            ),
        })
    }
}

fn metrics_map(
    think_tokens: usize,
    tool_calls: usize,
    duplicate_tool_calls: usize,
    spiral_hits: usize,
) -> BTreeMap<String, f64> {
    BTreeMap::from([
        ("think_tokens".into(), think_tokens as f64),
        ("tool_calls".into(), tool_calls as f64),
        ("duplicate_tool_calls".into(), duplicate_tool_calls as f64),
        ("spiral_hits".into(), spiral_hits as f64),
    ])
}

fn max_sixgram_repeats(text: &str) -> usize {
    let words: Vec<String> = text.split_whitespace().map(|w| w.to_lowercase()).collect();
    if words.len() < 6 {
        return 0;
    }
    let mut counts: HashMap<&[String], usize> = HashMap::new();
    words.windows(6).fold(0usize, |max_c, win| {
        let c = counts.entry(win).or_insert(0);
        *c += 1;
        max_c.max(*c)
    })
}

fn canonical_args(raw: &str) -> String {
    if let Ok(val) = serde_json::from_str::<Value>(raw) {
        if let Ok(s) = serde_json::to_string(&canonicalize_json(&val)) {
            return s;
        }
    }
    raw.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn canonicalize_json(val: &Value) -> Value {
    match val {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let out = keys
                .into_iter()
                .map(|k| (k.clone(), canonicalize_json(&map[k])))
                .collect();
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(canonicalize_json).collect()),
        other => other.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hone_core::types::{TaskConstraints, ToolCallRecord};

    fn task(max_think: Option<usize>) -> Task {
        Task {
            id: "t1".into(),
            domain: Default::default(),
            prompt: "Solve".into(),
            system_prompt: None,
            messages: vec![],
            tools: vec![],
            constraints: TaskConstraints {
                max_think_tokens: max_think,
                ..Default::default()
            },
            sandbox: None,
            metadata: Value::Null,
        }
    }

    fn rollout(raw: &str, think_text: Option<&str>, think_tokens: usize) -> Rollout {
        Rollout {
            task_id: "t1".into(),
            prompt: "Solve".into(),
            raw_output: raw.into(),
            think_text: think_text.map(str::to_string),
            answer_text: "done".into(),
            tool_calls: vec![],
            turns: 1,
            transcript: vec![],
            think_tokens,
            answer_tokens: 1,
            mean_logprob: None,
            token_ids: None,
            token_logprobs: None,
        }
    }

    #[test]
    fn unclosed_think_fails_immediately() {
        let cfg = LoopBudgetConfig::default();
        let v = LoopBudgetVerifier::new(cfg.clone());
        let out = v
            .evaluate(&task(None), &rollout("<think>open", Some("open"), 10))
            .unwrap();
        assert!(!out.passed && (out.score - 0.0).abs() < 1e-9);
        assert!((out.penalty - cfg.repeat_penalty).abs() < 1e-9);
    }

    #[test]
    fn think_budget_decays_then_fails_above_2x() {
        let cfg = LoopBudgetConfig::default();
        let v = LoopBudgetVerifier::new(cfg.clone());
        let t = task(Some(100));

        let soft = v.evaluate(&t, &rollout("ok", Some("short"), 150)).unwrap();
        assert!(soft.passed && (soft.score - 0.625).abs() < 1e-9);

        let hard = v.evaluate(&t, &rollout("ok", Some("long"), 201)).unwrap();
        assert!(!hard.passed && (hard.score - 0.0).abs() < 1e-9);
        assert!((hard.penalty - 0.5 * cfg.repeat_penalty).abs() < 1e-9);
    }

    #[test]
    fn repetitive_answer_without_think_text_not_penalized() {
        let v = LoopBudgetVerifier::new(LoopBudgetConfig::default());
        let repeated = "wait, hold on, one two three four five six ".repeat(5);
        let mut r = rollout(&repeated, None, 0);
        r.answer_text = repeated;
        let out = v.evaluate(&task(None), &r).unwrap();
        assert!(out.passed && (out.score - 1.0).abs() < 1e-9);
        assert!((out.metrics["spiral_hits"] - 0.0).abs() < 1e-9);
    }

    #[test]
    fn canonical_json_detects_reordered_duplicate_tool_calls() {
        let cfg = LoopBudgetConfig::default();
        let v = LoopBudgetVerifier::new(cfg.clone());
        let mut r = rollout("ok", None, 0);
        r.tool_calls = vec![
            ToolCallRecord {
                id: None,
                name: "search".into(),
                arguments: r#"{"a":1,"b":2}"#.into(),
            },
            ToolCallRecord {
                id: None,
                name: "search".into(),
                arguments: r#"{ "b": 2, "a": 1 }"#.into(),
            },
        ];
        let out = v.evaluate(&task(None), &r).unwrap();
        assert!(!out.passed && (out.score - 0.5).abs() < 1e-9);
        assert!((out.metrics["duplicate_tool_calls"] - 1.0).abs() < 1e-9);
        assert!((out.penalty - 0.5 * cfg.repeat_penalty).abs() < 1e-9);
    }
}
