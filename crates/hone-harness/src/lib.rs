pub mod recursion;
pub mod state;

pub use recursion::{
    compose_harness, effective_config_for_state, evolve_defaults, evolve_defaults_gated,
    probe_candidates, propose_edits, score_contrastive_unverified, ProbeResult, RecursiveHarness,
};
pub use state::{
    HarnessEdit, HarnessEditKind, HarnessState, PolicyToolExecutor, ReflectionStrategy,
    SearchBudget, ToolPolicy, MAX_PREFIX_CHARS, MAX_PREFIX_LINES, MAX_PROMOTED_LESSONS,
};

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use anyhow::Result;
    use hone_core::config::{HoneConfig, SearchStrategy};
    use hone_core::harness_hook::{HarnessDriver, HarnessEvolutionRequest};
    use hone_core::inference::{
        DefaultToolExecutor, GenerateRequest, GenerateResponse, InferenceEngine, LoraCapability,
        ToolExecutor,
    };
    use hone_core::skills::{Skill, SkillKind, SkillLibrary, SkillStatus};
    use hone_core::types::{
        Rollout, Task, TaskDomain, ToolCallRecord, ToolDefinition, VerificationReport,
        VerifierPipeline,
    };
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
    fn state_persists_caps_and_restores_atomically() {
        let dir = TempDir::new().unwrap();
        let active = dir.path().join("harness_state.json");
        let snap = dir.path().join("gen_0/harness_state.json");

        let mut s = HarnessState::default();
        for i in 0..(MAX_PREFIX_LINES + 3) {
            s = s.apply_edit(&HarnessEdit {
                kind: HarnessEditKind::SystemPromptHint,
                value: format!("Hint line {i}."),
                target_tool: None,
                rationale: "test".to_string(),
            });
        }
        assert!(s.system_prompt_prefix.lines().count() <= MAX_PREFIX_LINES);
        s.save_atomic(&active).unwrap();
        s.snapshot_to(&snap).unwrap();

        let restored = HarnessState::restore_from(&snap, &active).unwrap();
        assert_eq!(restored.system_prompt_prefix, s.system_prompt_prefix);
    }

    #[test]
    fn policy_tool_executor_enforces_max_calls_and_required_args() {
        let inner = DefaultToolExecutor::default();
        let policies = BTreeMap::from([(
            "fetch".to_string(),
            ToolPolicy {
                max_calls: Some(1),
                require_validation: true,
                hint: Some("always pass id".to_string()),
            },
        )]);
        let exec = PolicyToolExecutor::new(&inner, &policies);
        let def = ToolDefinition {
            name: "fetch".into(),
            description: "Fetch item".into(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {"id": {"type": "string"}},
                "required": ["id"]
            }),
            mock_result: Some("{\"ok\":true}".into()),
            exec_cmd: None,
        };

        let missing = exec
            .execute(
                Some(&def),
                &ToolCallRecord {
                    id: Some("c1".into()),
                    name: "fetch".into(),
                    arguments: "{}".into(),
                },
            )
            .unwrap();
        assert!(missing.contains("missing required argument"));

        let ok = exec
            .execute(
                Some(&def),
                &ToolCallRecord {
                    id: Some("c2".into()),
                    name: "fetch".into(),
                    arguments: "{\"id\":\"42\"}".into(),
                },
            )
            .unwrap();
        assert!(ok.contains("\"ok\":true"));

        let capped = exec
            .execute(
                Some(&def),
                &ToolCallRecord {
                    id: Some("c3".into()),
                    name: "fetch".into(),
                    arguments: "{\"id\":\"43\"}".into(),
                },
            )
            .unwrap();
        assert!(capped.contains("call budget exceeded"));
        assert_eq!(exec.total_calls(), 1);
    }

    #[test]
    fn propose_probe_compose_respects_probe_samples_and_contrastive() {
        let mut cfg = HoneConfig::default();
        cfg.harness.probe_samples = 2;
        cfg.search.strategy = SearchStrategy::Mcts;
        let task = make_task("t1");
        let base = HarnessState {
            reflection_strategy: ReflectionStrategy::Contrastive,
            ..Default::default()
        };
        let skills = SkillLibrary::default();
        let engine = HintSensitiveEngine;
        let exec = DefaultToolExecutor::default();

        let edits = propose_edits(&task, &base, 2, &cfg, &engine).unwrap();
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
    fn evolve_defaults_gated_rejects_regressing_edit_and_recursive_harness_tracks_usage() {
        struct RegressOnHintEngine {
            calls: AtomicUsize,
        }
        impl InferenceEngine for RegressOnHintEngine {
            fn name(&self) -> &str {
                "regress_on_hint"
            }
            fn lora_capability(&self) -> LoraCapability {
                LoraCapability::None
            }
            fn health_check(&self) -> Result<()> {
                Ok(())
            }
            fn generate(&self, req: &GenerateRequest) -> Result<GenerateResponse> {
                self.calls.fetch_add(1, Ordering::Relaxed);
                let has_bad = req
                    .system_prompt
                    .as_deref()
                    .is_some_and(|s| s.contains("BAD_HINT"));
                Ok(GenerateResponse {
                    raw_output: if has_bad {
                        "bad".to_string()
                    } else {
                        "{\"ok\":true}".to_string()
                    },
                    tool_calls: Vec::new(),
                    mean_logprob: None,
                    token_ids: None,
                    token_logprobs: None,
                })
            }
        }

        let cfg = HoneConfig::default();
        let base = HarnessState::default();
        let bad_edit = HarnessEdit {
            kind: HarnessEditKind::SystemPromptHint,
            value: "BAD_HINT".to_string(),
            target_tool: None,
            rationale: "regresses heldout".to_string(),
        };
        let (kept, promoted) = evolve_defaults_gated(
            &base,
            &[bad_edit.clone(), bad_edit],
            &SkillLibrary::default(),
            &[make_task("heldout_1")],
            &cfg,
            1,
            &RegressOnHintEngine {
                calls: AtomicUsize::new(0),
            },
            &JsonPassVerifier,
        )
        .unwrap();
        assert_eq!(promoted, 0);
        assert_eq!(kept.version, 0);

        // Verify RecursiveHarness executes composed multi-edit harness and records skill usage.
        let dir = TempDir::new().unwrap();
        let mut hcfg = HoneConfig {
            work_dir: dir.path().to_path_buf(),
            ..Default::default()
        };
        hcfg.harness.enabled = true;
        hcfg.harness.propose_candidates = 2;
        hcfg.harness.promote_min_wins = 1;
        hcfg.skills.enabled = true;
        let mut lib = SkillLibrary::default();
        lib.upsert(Skill {
            id: "s_active".into(),
            version: 1,
            kind: SkillKind::Heuristic,
            domain: Some(TaskDomain::StrictIf),
            title: "Strict JSON".into(),
            content: "USE_STRICT_JSON".into(),
            tags: vec!["json".into()],
            source_task_id: None,
            status: SkillStatus::Active,
            transfer_wins: 1,
            transfer_trials: 1,
            created_generation: 0,
            last_used_generation: 0,
        });
        lib.save_atomic(&hcfg.skills.resolved_library_path(&hcfg.work_dir))
            .unwrap();

        let harness = RecursiveHarness::open(&hcfg).unwrap();
        let task = make_task("t_compose");
        let outcome = harness
            .run_task_with_harness(
                &task,
                &hcfg,
                0,
                &HintSensitiveEngine,
                &JsonPassVerifier,
                &DefaultToolExecutor::default(),
            )
            .unwrap();
        assert!(outcome.report.hard_pass);
        assert!(outcome.effective_task.is_some());

        harness
            .evolve_after_generation(&HarnessEvolutionRequest {
                generation: 5,
                gen_dir: &dir.path().join("gen_5"),
                groups: &[],
                heldout_train_tasks: &[],
                cfg: &hcfg,
                engine: &HintSensitiveEngine,
                verifier: &JsonPassVerifier,
            })
            .unwrap();
        let reloaded =
            SkillLibrary::load(&hcfg.skills.resolved_library_path(&hcfg.work_dir)).unwrap();
        assert_eq!(reloaded.get("s_active").unwrap().last_used_generation, 5);
    }

    #[test]
    fn duplicate_hint_does_not_bump_version_and_strict_heldout_gate_rejects_tie() {
        let edit1 = HarnessEdit {
            kind: HarnessEditKind::SystemPromptHint,
            value: "Use Strict   JSON".to_string(),
            target_tool: None,
            rationale: "r1".to_string(),
        };
        let edit_dup = HarnessEdit {
            kind: HarnessEditKind::SystemPromptHint,
            value: "use   strict json".to_string(),
            target_tool: None,
            rationale: "r2".to_string(),
        };

        let (s1, p1) = evolve_defaults(&HarnessState::default(), &[edit1], 1, 1);
        assert_eq!(p1, 1);
        assert_eq!(s1.version, 1);
        assert_eq!(s1.promoted_lessons.len(), 1);

        let (s2, p2) = evolve_defaults(&s1, &[edit_dup], 1, 2);
        assert_eq!(p2, 0);
        assert_eq!(s2.version, 1);
        assert_eq!(s2.promoted_lessons.len(), 1);
        assert_eq!(s2.system_prompt_prefix, "Use Strict   JSON");

        // Constant engine produces heldout delta == 0.0 -> rejected under default min_heldout_delta > 0.
        struct ConstantTieEngine;
        impl InferenceEngine for ConstantTieEngine {
            fn name(&self) -> &str {
                "constant_tie"
            }
            fn lora_capability(&self) -> LoraCapability {
                LoraCapability::None
            }
            fn health_check(&self) -> Result<()> {
                Ok(())
            }
            fn generate(&self, _req: &GenerateRequest) -> Result<GenerateResponse> {
                Ok(GenerateResponse {
                    raw_output: "{\"ok\":true}".to_string(),
                    tool_calls: Vec::new(),
                    mean_logprob: None,
                    token_ids: None,
                    token_logprobs: None,
                })
            }
        }

        let mut cfg = HoneConfig::default();
        cfg.harness.promote_min_wins = 1;
        cfg.harness.min_heldout_delta = 1e-6;
        let novel_edit = HarnessEdit {
            kind: HarnessEditKind::SystemPromptHint,
            value: "USE_STRICT_JSON".to_string(),
            target_tool: None,
            rationale: "tie check".to_string(),
        };

        let (tied_state, tied_promoted) = evolve_defaults_gated(
            &HarnessState::default(),
            std::slice::from_ref(&novel_edit),
            &SkillLibrary::default(),
            &[make_task("heldout_tie")],
            &cfg,
            1,
            &ConstantTieEngine,
            &JsonPassVerifier,
        )
        .unwrap();
        assert_eq!(tied_promoted, 0);
        assert_eq!(tied_state.version, 0);

        // With HintSensitiveEngine (strictly improves heldout score), edit is promoted.
        let (won_state, won_promoted) = evolve_defaults_gated(
            &HarnessState::default(),
            &[novel_edit],
            &SkillLibrary::default(),
            &[make_task("heldout_gain")],
            &cfg,
            2,
            &HintSensitiveEngine,
            &JsonPassVerifier,
        )
        .unwrap();
        assert_eq!(won_promoted, 1);
        assert_eq!(won_state.version, 1);
    }
}
