use std::collections::BTreeMap;

use hone_core::config::VerifiersConfig;
use hone_core::types::{Rollout, Task, VerificationReport, VerifierOutcome, VerifierPipeline};

pub mod answer_match;
pub mod code_sandbox;
pub mod loop_budget;
pub mod strict_if;
pub mod tool_use;

pub use answer_match::AnswerMatchVerifier;
pub use code_sandbox::CodeSandboxVerifier;
pub use loop_budget::LoopBudgetVerifier;
pub use strict_if::StrictIfVerifier;
pub use tool_use::ToolUseVerifier;

/// Evaluates a single verification dimension on a rollout.
pub trait Verifier: Send + Sync {
    fn name(&self) -> &'static str;
    fn evaluate(&self, task: &Task, rollout: &Rollout) -> Option<VerifierOutcome>;
}

/// Combines multiple verifiers into a weighted `VerifierPipeline`.
pub struct CompositeVerifier {
    verifiers: Vec<Box<dyn Verifier>>,
}

impl CompositeVerifier {
    pub fn new(verifiers: Vec<Box<dyn Verifier>>) -> Self {
        Self { verifiers }
    }
}

impl VerifierPipeline for CompositeVerifier {
    fn verify(&self, task: &Task, rollout: &Rollout) -> VerificationReport {
        let outcomes: Vec<VerifierOutcome> = self
            .verifiers
            .iter()
            .filter_map(|v| v.evaluate(task, rollout))
            .collect();

        let total_weight: f64 = outcomes.iter().map(|o| o.weight).sum();
        let base = if total_weight == 0.0 {
            0.0
        } else {
            outcomes.iter().map(|o| o.score * o.weight).sum::<f64>() / total_weight
        };
        let total_penalty: f64 = outcomes.iter().map(|o| o.penalty).sum();
        let overall_reward = (base + total_penalty).clamp(-1.0, 1.0);
        let hard_pass = !outcomes.is_empty() && outcomes.iter().all(|o| o.passed);

        let mut sub_metrics = BTreeMap::new();
        for o in &outcomes {
            sub_metrics.insert(format!("{}.score", o.name), o.score);
            for (k, &v) in &o.metrics {
                sub_metrics.insert(format!("{}.{k}", o.name), v);
            }
        }

        VerificationReport {
            task_id: task.id.clone(),
            overall_reward,
            hard_pass,
            outcomes,
            sub_metrics,
        }
    }
}

/// Builds the configured verifier pipeline from `VerifiersConfig`.
pub fn build_verifier_pipeline(cfg: &VerifiersConfig) -> CompositeVerifier {
    let mut verifiers: Vec<Box<dyn Verifier>> = Vec::new();
    if cfg.strict_if.enabled {
        verifiers.push(Box::new(StrictIfVerifier::new(cfg.strict_if.clone())));
    }
    if cfg.loop_budget.enabled {
        verifiers.push(Box::new(LoopBudgetVerifier::new(cfg.loop_budget.clone())));
    }
    if cfg.code_sandbox.enabled {
        verifiers.push(Box::new(CodeSandboxVerifier::new(cfg.code_sandbox.clone())));
    }
    if cfg.answer_match.enabled {
        verifiers.push(Box::new(AnswerMatchVerifier::new(cfg.answer_match.clone())));
    }
    verifiers.push(Box::new(ToolUseVerifier::default()));
    CompositeVerifier::new(verifiers)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct StubVerifier {
        id: &'static str,
        outcome: Option<VerifierOutcome>,
    }

    impl Verifier for StubVerifier {
        fn name(&self) -> &'static str {
            self.id
        }

        fn evaluate(&self, _task: &Task, _rollout: &Rollout) -> Option<VerifierOutcome> {
            self.outcome.clone()
        }
    }

    fn dummy_task_and_rollout() -> (Task, Rollout) {
        let task = Task {
            id: "t1".into(),
            domain: Default::default(),
            prompt: "Hello".into(),
            system_prompt: None,
            messages: vec![],
            tools: vec![],
            constraints: Default::default(),
            sandbox: None,
            metadata: serde_json::Value::Null,
        };
        let rollout = Rollout {
            task_id: "t1".into(),
            prompt: "Hello".into(),
            raw_output: "world".into(),
            think_text: None,
            answer_text: "world".into(),
            tool_calls: vec![],
            turns: 1,
            transcript: vec![],
            think_tokens: 0,
            answer_tokens: 1,
            mean_logprob: None,
            token_ids: None,
            token_logprobs: None,
        };
        (task, rollout)
    }

    #[test]
    fn composite_computes_weighted_reward_penalties_and_metrics() {
        let (task, rollout) = dummy_task_and_rollout();
        let pipeline = CompositeVerifier::new(vec![
            Box::new(StubVerifier {
                id: "a",
                outcome: Some(VerifierOutcome {
                    name: "a".into(),
                    score: 1.0,
                    penalty: 0.0,
                    passed: true,
                    weight: 1.0,
                    details: "ok".into(),
                    metrics: BTreeMap::from([("checks".into(), 2.0)]),
                }),
            }),
            Box::new(StubVerifier {
                id: "b",
                outcome: Some(VerifierOutcome {
                    name: "b".into(),
                    score: 0.5,
                    penalty: -0.25,
                    passed: false,
                    weight: 3.0,
                    details: "warn".into(),
                    metrics: BTreeMap::new(),
                }),
            }),
            Box::new(StubVerifier {
                id: "skipped",
                outcome: None,
            }),
        ]);

        let report = pipeline.verify(&task, &rollout);
        // base = (1.0 * 1.0 + 0.5 * 3.0) / 4.0 = 0.625; penalty = -0.25 => 0.375
        assert!((report.overall_reward - 0.375).abs() < 1e-9);
        assert!(!report.hard_pass);
        assert_eq!(report.outcomes.len(), 2);
        assert!((report.sub_metrics["a.score"] - 1.0).abs() < 1e-9);
        assert!((report.sub_metrics["a.checks"] - 2.0).abs() < 1e-9);
        assert!((report.sub_metrics["b.score"] - 0.5).abs() < 1e-9);
    }

    #[test]
    fn build_pipeline_respects_enabled_flags() {
        let (task, rollout) = dummy_task_and_rollout();
        let mut cfg = VerifiersConfig::default();
        cfg.strict_if.enabled = false;
        cfg.loop_budget.enabled = false;
        let report = build_verifier_pipeline(&cfg).verify(&task, &rollout);
        assert!(report.outcomes.is_empty());
        assert!(!report.hard_pass);
        assert!((report.overall_reward - 0.0).abs() < 1e-9);
    }
}
