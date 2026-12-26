pub mod recursion;
pub mod state;

pub use recursion::{
    compose_harness, evolve_defaults, probe_candidates, propose_edits,
    score_contrastive_unverified, ProbeResult, RecursiveHarness,
};
pub use state::{
    HarnessEdit, HarnessEditKind, HarnessState, ReflectionStrategy, SearchBudget, ToolPolicy,
};

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use anyhow::Result;
    use hone_core::config::HoneConfig;
    use hone_core::inference::{
        DefaultToolExecutor, GenerateRequest, GenerateResponse, InferenceEngine, LoraCapability,
    };
    use hone_core::skills::SkillLibrary;
    use hone_core::types::{Rollout, Task, TaskDomain, VerificationReport, VerifierPipeline};
    use tempfile::TempDir;

    use super::*;

    struct HintSensitiveEngine;

    impl InferenceEngine for HintSensitiveEngine {
        fn name(&self) -> &str {
            "hint_sensitive"
        }

        fn lora_capability(&self) -> LoraCapability {
            LoraCapability::None
        }

        fn health_check(&self) -> Result<()> {
            Ok(())
        }

        fn generate(&self, req: &GenerateRequest) -> Result<GenerateResponse> {
            if req
                .prompt
                .to_ascii_lowercase()
                .contains("propose harness edits")
            {
                return Ok(GenerateResponse {
                    raw_output: r#"[{"kind":"system_prompt_hint","value":"USE_STRICT_JSON","rationale":"boosts pass"}]"#.to_string(),
                    tool_calls: Vec::new(),
                    mean_logprob: Some(-0.1),
                    token_ids: None,
                    token_logprobs: None,
                });
            }
            let has_hint = req
                .system_prompt
                .as_deref()
                .is_some_and(|s| s.contains("USE_STRICT_JSON"));
            Ok(GenerateResponse {
                raw_output: if has_hint {
                    "<think>ok</think>{\"ok\":true}".to_string()
                } else {
                    "<think>oops".to_string()
                },
                tool_calls: Vec::new(),
                mean_logprob: Some(if has_hint { -0.1 } else { -0.9 }),
                token_ids: None,
                token_logprobs: None,
            })
        }
    }

    struct JsonPassVerifier;

    impl VerifierPipeline for JsonPassVerifier {
        fn verify(&self, task: &Task, rollout: &Rollout) -> VerificationReport {
            let passed = rollout.raw_output.contains("{\"ok\":true}");
            VerificationReport {
                task_id: task.id.clone(),
                overall_reward: if passed { 1.0 } else { 0.0 },
                hard_pass: passed,
                outcomes: Vec::new(),
                sub_metrics: BTreeMap::new(),
            }
        }
    }

    fn make_task(id: &str) -> Task {
        Task {
            id: id.to_string(),
            domain: TaskDomain::StrictIf,
            prompt: "Return JSON".to_string(),
            system_prompt: None,
            messages: Vec::new(),
            tools: Vec::new(),
            constraints: Default::default(),
            sandbox: None,
            metadata: serde_json::Value::Null,
        }
    }

    #[test]
    fn state_persists_and_restores_atomically() {
        let dir = TempDir::new().unwrap();
        let active = dir.path().join("harness_state.json");
        let snap = dir.path().join("gen_0/harness_state.json");

        let mut s = HarnessState::default();
        s = s.apply_edit(&HarnessEdit {
            kind: HarnessEditKind::SystemPromptHint,
            value: "Be exact.".to_string(),
            target_tool: None,
            rationale: "test".to_string(),
        });
        s.save_atomic(&active).unwrap();
        s.snapshot_to(&snap).unwrap();

        let restored = HarnessState::restore_from(&snap, &active).unwrap();
        assert_eq!(restored.system_prompt_prefix, "Be exact.");
    }

    #[test]
    fn propose_probe_compose_works_with_and_without_verifier() {
        let cfg = HoneConfig::default();
        let task = make_task("t1");
        let base = HarnessState::default();
        let skills = SkillLibrary::default();
        let engine = HintSensitiveEngine;
        let exec = DefaultToolExecutor::default();

        let edits = propose_edits(&task, &base, 2, &cfg, &engine).unwrap();
        assert_eq!(edits.len(), 1);

        let verified_probes = probe_candidates(
            &task,
            &base,
            &edits,
            &skills,
            &cfg,
            0,
            &engine,
            Some(&JsonPassVerifier),
            &exec,
        )
        .unwrap();
        let (composed_v, best_v, wins_v) = compose_harness(&base, &verified_probes);
        assert_eq!(wins_v.len(), 1);
        assert!(best_v.unwrap().report.hard_pass);
        assert!(composed_v.system_prompt_prefix.contains("USE_STRICT_JSON"));

        let unverified_probes =
            probe_candidates(&task, &base, &edits, &skills, &cfg, 0, &engine, None, &exec).unwrap();
        let (composed_u, _best_u, wins_u) = compose_harness(&base, &unverified_probes);
        assert_eq!(wins_u.len(), 1);
        assert!(composed_u.system_prompt_prefix.contains("USE_STRICT_JSON"));
    }

    #[test]
    fn evolve_defaults_promotes_only_after_min_wins() {
        let base = HarnessState::default();
        let edit = HarnessEdit {
            kind: HarnessEditKind::SystemPromptHint,
            value: "Check schema.".to_string(),
            target_tool: None,
            rationale: "consistency".to_string(),
        };
        let (unchanged, count1) = evolve_defaults(&base, std::slice::from_ref(&edit), 2, 1);
        assert_eq!(count1, 0);
        assert_eq!(unchanged.version, 0);

        let (promoted, count2) = evolve_defaults(&base, &[edit.clone(), edit], 2, 2);
        assert_eq!(count2, 1);
        assert_eq!(promoted.version, 1);
        assert_eq!(promoted.promoted_lessons.len(), 1);
    }
}
