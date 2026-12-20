use std::collections::{BTreeMap, HashSet};

use hone_core::types::{Rollout, Task, TaskDomain, VerifierOutcome};
use serde_json::Value;

use crate::Verifier;

/// Evaluates multi-turn agentic tool-use discipline: schema validity, allowed tools,
/// required tool coverage, turn/call budgets, and final answer completion.
pub struct ToolUseVerifier {
    weight: f64,
}

impl Default for ToolUseVerifier {
    fn default() -> Self {
        Self { weight: 1.0 }
    }
}

impl ToolUseVerifier {
    pub fn new(weight: f64) -> Self {
        Self { weight }
    }
}

impl Verifier for ToolUseVerifier {
    fn name(&self) -> &'static str {
        "tool_use"
    }

    fn evaluate(&self, task: &Task, rollout: &Rollout) -> Option<VerifierOutcome> {
        let applies = task.domain == TaskDomain::ToolUse
            || !task.tools.is_empty()
            || !task.constraints.required_tools.is_empty();
        if !applies {
            return None;
        }

        let declared: HashSet<&str> = task.tools.iter().map(|t| t.name.as_str()).collect();
        let mut called_names: HashSet<&str> = HashSet::new();
        let mut unknown_tools = 0usize;
        let mut invalid_args = 0usize;

        for call in &rollout.tool_calls {
            called_names.insert(call.name.as_str());
            if !declared.is_empty() && !declared.contains(call.name.as_str()) {
                unknown_tools += 1;
            }
            let parsed = serde_json::from_str::<Value>(&call.arguments);
            if !matches!(parsed, Ok(Value::Object(_))) {
                invalid_args += 1;
            }
        }

        let required = &task.constraints.required_tools;
        let required_hits = if required.is_empty() {
            0usize
        } else {
            required
                .iter()
                .filter(|name| called_names.contains(name.as_str()))
                .count()
        };
        let required_ratio = if required.is_empty() {
            1.0
        } else {
            required_hits as f64 / required.len() as f64
        };

        let mut score = required_ratio;
        let mut penalty = 0.0_f64;
        let mut passed = required_hits == required.len();
        let mut notes = Vec::new();

        if required_hits < required.len() {
            let missing: Vec<&str> = required
                .iter()
                .filter(|n| !called_names.contains(n.as_str()))
                .map(String::as_str)
                .collect();
            notes.push(format!("missing required tool(s): {}", missing.join(", ")));
        }

        if unknown_tools > 0 {
            passed = false;
            score *= 0.3;
            penalty -= 0.15 * unknown_tools as f64;
            notes.push(format!("{unknown_tools} unknown tool call(s)"));
        }

        if invalid_args > 0 {
            passed = false;
            score *= 0.5;
            penalty -= 0.1 * invalid_args as f64;
            notes.push(format!("{invalid_args} non-JSON-object tool argument(s)"));
        }

        if let Some(max_calls) = task.constraints.max_tool_calls {
            if rollout.tool_calls.len() > max_calls {
                passed = false;
                score *= 0.5;
                notes.push(format!(
                    "tool calls {} exceeded max_tool_calls {max_calls}",
                    rollout.tool_calls.len()
                ));
            }
        }

        if let Some(max_turns) = task.constraints.max_turns {
            if rollout.turns > max_turns {
                passed = false;
                score *= 0.5;
                notes.push(format!(
                    "turns {} exceeded max_turns {max_turns}",
                    rollout.turns
                ));
            }
        }

        if rollout.answer_text.trim().is_empty() {
            passed = false;
            score *= 0.25;
            notes.push("empty final answer after tool loop".to_string());
        }

        let details = if notes.is_empty() {
            format!(
                "tool_use passed ({} call(s) across {} turn(s))",
                rollout.tool_calls.len(),
                rollout.turns
            )
        } else {
            notes.join("; ")
        };

        let metrics = BTreeMap::from([
            ("calls".into(), rollout.tool_calls.len() as f64),
            ("turns".into(), rollout.turns as f64),
            ("unknown_tools".into(), unknown_tools as f64),
            ("invalid_args".into(), invalid_args as f64),
            ("required_ratio".into(), required_ratio),
        ]);

        Some(VerifierOutcome {
            name: self.name().to_string(),
            score: score.clamp(0.0, 1.0),
            penalty,
            passed,
            weight: self.weight,
            details,
            metrics,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hone_core::types::{TaskConstraints, ToolCallRecord, ToolDefinition};

    fn base_task() -> Task {
        Task {
            id: "tu_1".into(),
            domain: TaskDomain::ToolUse,
            prompt: "Check weather".into(),
            system_prompt: None,
            messages: vec![],
            tools: vec![ToolDefinition {
                name: "weather".into(),
                description: "Get weather".into(),
                parameters: serde_json::json!({"type": "object"}),
                mock_result: None,
                exec_cmd: None,
            }],
            constraints: TaskConstraints {
                required_tools: vec!["weather".into()],
                max_tool_calls: Some(2),
                max_turns: Some(3),
                ..Default::default()
            },
            sandbox: None,
            metadata: Value::Null,
        }
    }

    fn base_rollout(calls: Vec<ToolCallRecord>, answer: &str, turns: usize) -> Rollout {
        Rollout {
            task_id: "tu_1".into(),
            prompt: "Check weather".into(),
            raw_output: answer.into(),
            think_text: None,
            answer_text: answer.into(),
            tool_calls: calls,
            turns,
            transcript: vec![],
            think_tokens: 0,
            answer_tokens: 1,
            mean_logprob: None,
            token_ids: None,
            token_logprobs: None,
        }
    }

    #[test]
    fn passes_valid_required_tool_call_and_answer() {
        let v = ToolUseVerifier::default();
        let r = base_rollout(
            vec![ToolCallRecord {
                id: Some("c1".into()),
                name: "weather".into(),
                arguments: r#"{"city":"Paris"}"#.into(),
            }],
            "It is sunny.",
            2,
        );
        let out = v.evaluate(&base_task(), &r).unwrap();
        assert!(out.passed);
        assert!((out.score - 1.0).abs() < 1e-9);
        assert!((out.metrics["required_ratio"] - 1.0).abs() < 1e-9);
    }

    #[test]
    fn penalizes_unknown_tool_and_bad_json_args() {
        let v = ToolUseVerifier::default();
        let r = base_rollout(
            vec![ToolCallRecord {
                id: Some("c1".into()),
                name: "bogus".into(),
                arguments: "not-json".into(),
            }],
            "done",
            2,
        );
        let out = v.evaluate(&base_task(), &r).unwrap();
        assert!(!out.passed);
        assert!(out.penalty < 0.0);
        assert!((out.metrics["unknown_tools"] - 1.0).abs() < 1e-9);
        assert!((out.metrics["invalid_args"] - 1.0).abs() < 1e-9);
    }
}
