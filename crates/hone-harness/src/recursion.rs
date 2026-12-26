use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use anyhow::Result;
use chrono::Utc;
use hone_core::config::HoneConfig;
use hone_core::harness_hook::{
    HarnessDriver, HarnessEvolutionRequest, HarnessEvolutionSummary, HarnessRolloutOutcome,
};
use hone_core::inference::{
    run_task_rollout, DefaultToolExecutor, GenerateRequest, InferenceEngine, ToolExecutor,
};
use hone_core::skills::{
    evaluate_transfer_gate, extract_candidate_skill, SkillLibrary, SkillStatus,
};
use hone_core::types::{
    split_think_and_answer, Rollout, Task, TaskDomain, VerificationReport, VerifierPipeline,
};

use crate::state::{HarnessEdit, HarnessEditKind, HarnessState};

/// Outcome of probing a single candidate harness edit on a task.
#[derive(Debug, Clone)]
pub struct ProbeResult {
    pub edit: Option<HarnessEdit>,
    pub state: HarnessState,
    pub rollout: Rollout,
    pub report: VerificationReport,
    pub score: f64,
    pub used_verifier: bool,
}

/// Extracts a JSON array slice from model output (tolerating code fences or surrounding prose).
fn extract_json_array(text: &str) -> &str {
    let trimmed = text.trim();
    if trimmed.starts_with('[') {
        return trimmed;
    }
    if let (Some(start), Some(end)) = (trimmed.find('['), trimmed.rfind(']')) {
        if start < end {
            return trimmed[start..=end].trim();
        }
    }
    trimmed
}

fn default_heuristic_edits(domain: TaskDomain) -> Vec<HarnessEdit> {
    let hint = match domain {
        TaskDomain::StrictIf => {
            "Return only the exact requested format with all required keys and no trailing prose."
        }
        TaskDomain::Reasoning => {
            "Show concise reasoning inside <think>...</think> and put the exact final result in <answer>...</answer>."
        }
        TaskDomain::Code => {
            "Return a complete runnable implementation inside a single fenced code block and double-check edge cases."
        }
        TaskDomain::ToolUse => {
            "Call each required tool with valid JSON arguments before producing the final answer."
        }
    };
    vec![HarnessEdit {
        kind: HarnessEditKind::SystemPromptHint,
        value: hint.to_string(),
        target_tool: None,
        rationale: "domain heuristic fallback".to_string(),
    }]
}

/// Proposes candidate harness edits for `task`, falling back to domain heuristics if parsing fails.
pub fn propose_edits(
    task: &Task,
    state: &HarnessState,
    count: usize,
    cfg: &HoneConfig,
    engine: &dyn InferenceEngine,
) -> Result<Vec<HarnessEdit>> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let prompt = format!(
        "Propose harness edits (up to {count}) for domain {:?} to improve accuracy without leaking answers.\n\
         Current system prefix: {}\n\
         Task preview: {}\n\
         Return ONLY a JSON array of objects: [{{\"kind\":\"system_prompt_hint\",\"value\":\"...\",\"rationale\":\"...\"}}]",
        task.domain,
        if state.system_prompt_prefix.trim().is_empty() {
            "(none)"
        } else {
            state.system_prompt_prefix.trim()
        },
        task.prompt.chars().take(240).collect::<String>(),
    );
    let req = GenerateRequest {
        task_id: format!("harness_propose_{}", task.id),
        prompt,
        system_prompt: Some(
            "You design minimal, generalizable agent harness improvements.".to_string(),
        ),
        messages: Vec::new(),
        tools: Vec::new(),
        decoding: cfg.inference.decoding_for(false),
        sample_idx: 0,
        seed: None,
        is_eval: false,
    };

    let mut edits = match engine.generate(&req) {
        Ok(resp) => {
            let (_think, answer, unclosed) = split_think_and_answer(&resp.raw_output);
            if unclosed {
                Vec::new()
            } else {
                serde_json::from_str::<Vec<HarnessEdit>>(extract_json_array(&answer))
                    .unwrap_or_default()
            }
        }
        Err(_) => Vec::new(),
    };
    edits.retain(|e| !e.value.trim().is_empty());
    if edits.is_empty() {
        edits = default_heuristic_edits(task.domain);
    }
    edits.truncate(count);
    Ok(edits)
}

/// Computes a verifier-free contrastive score for probing candidates when no ground-truth verifier is used.
pub fn score_contrastive_unverified(rollout: &Rollout) -> f64 {
    let mut score = 0.0;
    let (_think, answer, unclosed) = split_think_and_answer(&rollout.raw_output);
    if !answer.trim().is_empty() {
        score += 0.35;
    }
    if !unclosed {
        score += 0.25;
    }
    if let Some(lp) = rollout.mean_logprob {
        if lp.is_finite() {
            score += (lp / 2.0).clamp(-0.5, 0.2);
        }
    }
    if serde_json::from_str::<serde_json::Value>(answer.trim()).is_ok() {
        score += 0.15;
    }
    if answer.contains("```") {
        score += 0.10;
    }
    let mut seen = std::collections::HashSet::new();
    let has_dup_calls = rollout
        .tool_calls
        .iter()
        .any(|c| !seen.insert((c.name.as_str(), c.arguments.as_str())));
    if has_dup_calls {
        score -= 0.40;
    }
    score
}

/// Probes the baseline harness state plus each candidate edit on `task`.
#[allow(clippy::too_many_arguments)]
pub fn probe_candidates(
    task: &Task,
    base_state: &HarnessState,
    edits: &[HarnessEdit],
    skills: &SkillLibrary,
    cfg: &HoneConfig,
    sample_idx: usize,
    engine: &dyn InferenceEngine,
    verifier: Option<&dyn VerifierPipeline>,
    executor: &dyn ToolExecutor,
) -> Result<Vec<ProbeResult>> {
    let mut results = Vec::with_capacity(edits.len() + 1);
    let use_verifier = verifier.is_some() && cfg.harness.use_verifier_in_probe;

    let candidates: Vec<(Option<HarnessEdit>, HarnessState)> =
        std::iter::once((None, base_state.clone()))
            .chain(
                edits
                    .iter()
                    .map(|e| (Some(e.clone()), base_state.apply_edit(e))),
            )
            .collect();

    for (idx, (edit, state)) in candidates.into_iter().enumerate() {
        let probe_task = state.apply_to_task(task, skills, cfg.skills.top_k);
        let mut rollout = run_task_rollout(
            &probe_task,
            &cfg.inference,
            sample_idx.saturating_add(idx * 64),
            false,
            engine,
            executor,
        )?;
        rollout.task_id = task.id.clone();
        rollout.prompt = task.prompt.clone();

        let (report, score, used_verifier) = if let (true, Some(v)) = (use_verifier, verifier) {
            let rep = v.verify(task, &rollout);
            let sc = rep.overall_reward + if rep.hard_pass { 1.0 } else { 0.0 };
            (rep, sc, true)
        } else {
            let sc = score_contrastive_unverified(&rollout);
            let rep = VerificationReport {
                task_id: task.id.clone(),
                overall_reward: sc.clamp(-1.0, 1.0),
                hard_pass: false,
                outcomes: Vec::new(),
                sub_metrics: BTreeMap::new(),
            };
            (rep, sc, false)
        };

        results.push(ProbeResult {
            edit,
            state,
            rollout,
            report,
            score,
            used_verifier,
        });
    }

    Ok(results)
}

/// Composes the winning task harness from probe results, keeping edits that strictly beat baseline.
pub fn compose_harness(
    base_state: &HarnessState,
    probes: &[ProbeResult],
) -> (HarnessState, Option<ProbeResult>, Vec<HarnessEdit>) {
    let Some(base_probe) = probes.first() else {
        return (base_state.clone(), None, Vec::new());
    };
    let mut best = base_probe.clone();
    let mut winning_edits = Vec::new();

    for probe in probes.iter().skip(1) {
        if probe.score > best.score + 1e-6 {
            best = probe.clone();
        }
        if probe.score > base_probe.score + 1e-6 {
            if let Some(edit) = &probe.edit {
                winning_edits.push(edit.clone());
            }
        }
    }

    let mut composed = base_state.clone();
    for edit in &winning_edits {
        composed = composed.apply_edit(edit);
    }
    (composed, Some(best), winning_edits)
}

/// Promotes recurring winning edits into persistent harness defaults and bumps version when changed.
pub fn evolve_defaults(
    base_state: &HarnessState,
    winning_edits: &[HarnessEdit],
    promote_min_wins: usize,
    generation: u64,
) -> (HarnessState, usize) {
    let mut counts: BTreeMap<String, (usize, &HarnessEdit)> = BTreeMap::new();
    for edit in winning_edits {
        let key = edit.canonical_key();
        let entry = counts.entry(key).or_insert((0, edit));
        entry.0 += 1;
    }

    let mut next = base_state.clone();
    let mut promoted = 0usize;
    for (_, (wins, edit)) in counts {
        if wins >= promote_min_wins.max(1) {
            let candidate = next.apply_edit(edit);
            if candidate != next {
                next = candidate;
                next.promoted_lessons.push(format!(
                    "g{generation} ({wins} wins): {:?} -> {}",
                    edit.kind,
                    edit.value.trim()
                ));
                promoted += 1;
            }
        }
    }

    if promoted > 0 {
        next.version = next.version.saturating_add(1);
        next.generation = generation;
        next.updated_at = Utc::now();
    }
    (next, promoted)
}

/// Stateful Harness² driver implementing two-level recursion over `HarnessState` and `SkillLibrary`.
pub struct RecursiveHarness {
    state_path: std::path::PathBuf,
    skills_path: std::path::PathBuf,
    state: Mutex<HarnessState>,
    skills: Mutex<SkillLibrary>,
    winning_edits: Mutex<Vec<HarnessEdit>>,
}

impl RecursiveHarness {
    /// Loads existing harness state and skill library from paths configured in `cfg`.
    pub fn open(cfg: &HoneConfig) -> Result<Self> {
        let state_path = cfg.harness.resolved_state_path(&cfg.work_dir);
        let skills_path = cfg.skills.resolved_library_path(&cfg.work_dir);
        let state = HarnessState::load(&state_path)?;
        let skills = SkillLibrary::load(&skills_path)?;
        Ok(Self {
            state_path,
            skills_path,
            state: Mutex::new(state),
            skills: Mutex::new(skills),
            winning_edits: Mutex::new(Vec::new()),
        })
    }

    pub fn current_state(&self) -> HarnessState {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

impl HarnessDriver for RecursiveHarness {
    fn run_task_with_harness(
        &self,
        task: &Task,
        cfg: &HoneConfig,
        sample_idx: usize,
        engine: &dyn InferenceEngine,
        verifier: &dyn VerifierPipeline,
        executor: &dyn ToolExecutor,
    ) -> Result<HarnessRolloutOutcome> {
        let base_state = self.current_state();
        let skills = self
            .skills
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let edits = propose_edits(
            task,
            &base_state,
            cfg.harness.propose_candidates,
            cfg,
            engine,
        )?;
        let probe_verifier = cfg.harness.use_verifier_in_probe.then_some(verifier);
        let probes = probe_candidates(
            task,
            &base_state,
            &edits,
            &skills,
            cfg,
            sample_idx,
            engine,
            probe_verifier,
            executor,
        )?;
        let (_composed, best_opt, winning) = compose_harness(&base_state, &probes);

        let winning_edit_summary = winning
            .first()
            .map(|e| format!("{:?}: {}", e.kind, e.value.trim()));
        if !winning.is_empty() {
            self.winning_edits
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .extend(winning);
        }

        if let Some(best) = best_opt {
            let report = if best.used_verifier {
                best.report
            } else {
                verifier.verify(task, &best.rollout)
            };
            let (rollout, report) = if cfg.search.compress_think && report.hard_pass {
                hone_core::search::compress_think_trace(
                    task,
                    &best.rollout,
                    &report,
                    cfg.search.max_distilled_think_tokens,
                    verifier,
                )
            } else {
                (best.rollout, report)
            };
            let used_harness = best.edit.is_some()
                || !base_state.system_prompt_prefix.is_empty()
                || !base_state.active_skill_ids.is_empty();
            Ok(HarnessRolloutOutcome {
                rollout,
                report,
                used_harness,
                winning_edit_summary,
            })
        } else {
            let rollout =
                run_task_rollout(task, &cfg.inference, sample_idx, false, engine, executor)?;
            let report = verifier.verify(task, &rollout);
            Ok(HarnessRolloutOutcome {
                rollout,
                report,
                used_harness: false,
                winning_edit_summary: None,
            })
        }
    }

    fn evolve_after_generation(
        &self,
        req: &HarnessEvolutionRequest<'_>,
    ) -> Result<HarnessEvolutionSummary> {
        let collected =
            std::mem::take(&mut *self.winning_edits.lock().unwrap_or_else(|e| e.into_inner()));

        let (next_state, promoted_edits) = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let (updated, promoted) = evolve_defaults(
                &guard,
                &collected,
                req.cfg.harness.promote_min_wins,
                req.generation,
            );
            *guard = updated.clone();
            (updated, promoted)
        };
        next_state.save_atomic(&self.state_path)?;
        let harness_snapshot = req.gen_dir.join("harness_state.json");
        next_state.snapshot_to(&harness_snapshot)?;

        let mut promoted_skills = 0usize;
        let skills_snapshot_path = if req.cfg.skills.enabled {
            let executor = DefaultToolExecutor::default();
            let mut skills_guard = self.skills.lock().unwrap_or_else(|e| e.into_inner());
            for (task, samples) in req.groups {
                if promoted_skills >= 2 {
                    break;
                }
                let Some((best_rollout, best_report)) = samples
                    .iter()
                    .filter(|(_, rep)| rep.hard_pass)
                    .max_by(|a, b| a.1.overall_reward.total_cmp(&b.1.overall_reward))
                else {
                    continue;
                };
                if let Some(mut candidate) =
                    extract_candidate_skill(task, best_rollout, best_report, req.generation)
                {
                    let heldout: Vec<Task> = req
                        .heldout_train_tasks
                        .iter()
                        .filter(|t| t.id != task.id)
                        .take(req.cfg.skills.transfer_eval_tasks)
                        .cloned()
                        .collect();
                    let outcome = evaluate_transfer_gate(
                        &candidate,
                        &heldout,
                        &req.cfg.inference,
                        req.engine,
                        req.verifier,
                        &executor,
                    )?;
                    if outcome.promoted {
                        candidate.status = SkillStatus::Active;
                        candidate.transfer_wins = outcome.improved_tasks as u64;
                        candidate.transfer_trials = outcome.evaluated_tasks as u64;
                        let id = candidate.id.clone();
                        skills_guard.upsert(candidate);
                        let mut state_guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                        if !state_guard.active_skill_ids.iter().any(|s| s == &id) {
                            state_guard.active_skill_ids.push(id);
                            state_guard.save_atomic(&self.state_path)?;
                            state_guard.snapshot_to(&harness_snapshot)?;
                        }
                        promoted_skills += 1;
                    }
                }
            }
            skills_guard.prune(
                req.generation,
                req.cfg.skills.max_skills,
                req.cfg.skills.stale_after_generations,
                req.cfg.skills.min_transfer_win_rate,
            );
            skills_guard.save_atomic(&self.skills_path)?;
            let snap = req.gen_dir.join("skills_snapshot.jsonl");
            skills_guard.snapshot_to(&snap)?;
            Some(snap)
        } else {
            None
        };

        Ok(HarnessEvolutionSummary {
            harness_snapshot_path: Some(harness_snapshot),
            skills_snapshot_path,
            promoted_edits,
            promoted_skills,
            harness_version: next_state.version,
        })
    }

    fn snapshot_initial(&self, gen0_dir: &Path) -> Result<(Option<PathBuf>, Option<PathBuf>)> {
        let h_snap = gen0_dir.join("harness_state.json");
        let state = self.current_state();
        state.snapshot_to(&h_snap)?;

        let s_snap = if self.skills_path.is_file() {
            let dest = gen0_dir.join("skills_snapshot.jsonl");
            self.skills
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .snapshot_to(&dest)?;
            Some(dest)
        } else {
            None
        };
        Ok((Some(h_snap), s_snap))
    }

    fn restore_snapshots(
        &self,
        harness_snapshot: Option<&Path>,
        skills_snapshot: Option<&Path>,
    ) -> Result<()> {
        if let Some(h_snap) = harness_snapshot {
            let restored = HarnessState::restore_from(h_snap, &self.state_path)?;
            *self.state.lock().unwrap_or_else(|e| e.into_inner()) = restored;
        }
        if let Some(s_snap) = skills_snapshot {
            SkillLibrary::restore_from(s_snap, &self.skills_path)?;
            let restored = SkillLibrary::load(&self.skills_path)?;
            *self.skills.lock().unwrap_or_else(|e| e.into_inner()) = restored;
        }
        Ok(())
    }
}
