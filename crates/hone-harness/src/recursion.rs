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
use hone_core::search::{compress_think_trace_with_engine, run_search_rollout};
use hone_core::skills::{
    distill_candidate_skill, evaluate_transfer_gate, SkillGenerationStats, SkillLibrary,
    SkillStatus,
};
use hone_core::types::{
    split_think_and_answer, ChatMessage, Rollout, Task, TaskDomain, VerificationReport,
    VerifierPipeline,
};

use crate::state::{
    HarnessEdit, HarnessEditKind, HarnessState, PolicyToolExecutor, ReflectionStrategy,
    MAX_PROMOTED_LESSONS,
};

/// Outcome of probing a single candidate harness edit on a task.
#[derive(Debug, Clone)]
pub struct ProbeResult {
    pub edit: Option<HarnessEdit>,
    pub state: HarnessState,
    pub rollout: Rollout,
    pub report: VerificationReport,
    /// Mean probe score across `cfg.harness.probe_samples`.
    pub score: f64,
    pub used_verifier: bool,
    pub used_skill_ids: Vec<String>,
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

/// Builds an effective rollout config honoring [`HarnessState`]'s search budget and reflection strategy.
pub fn effective_config_for_state(base: &HoneConfig, state: &HarnessState) -> HoneConfig {
    let mut eff = base.clone();
    eff.inference.reflection_rounds = match state.reflection_strategy {
        ReflectionStrategy::None => 0,
        ReflectionStrategy::Linear => state
            .search_budget
            .reflection_rounds
            .max(base.inference.reflection_rounds),
        ReflectionStrategy::Contrastive => state.search_budget.reflection_rounds.max(1),
    };
    eff.search.best_of_n = state
        .search_budget
        .max_candidates
        .max(base.search.best_of_n);
    // Defer <think> compression until the final winning rollout is selected.
    eff.search.compress_think = false;
    eff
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

#[allow(clippy::too_many_arguments)]
fn execute_single_state_rollout(
    bare_task: &Task,
    probe_task: &Task,
    state: &HarnessState,
    cfg: &HoneConfig,
    sample_idx: usize,
    engine: &dyn InferenceEngine,
    verifier: Option<&dyn VerifierPipeline>,
    base_executor: &dyn ToolExecutor,
) -> Result<(Rollout, VerificationReport, f64, bool)> {
    let eff_cfg = effective_config_for_state(cfg, state);
    let policy_exec = PolicyToolExecutor::new(base_executor, &state.tool_policies);
    let use_verifier = verifier.is_some() && cfg.harness.use_verifier_in_probe;

    if let (true, Some(v)) = (use_verifier, verifier) {
        let (mut rollout, _rep) =
            run_search_rollout(probe_task, &eff_cfg, sample_idx, engine, v, &policy_exec)?;
        rollout.task_id = bare_task.id.clone();
        rollout.prompt = bare_task.prompt.clone();
        let rep = v.verify(bare_task, &rollout);
        let sc = rep.overall_reward + if rep.hard_pass { 1.0 } else { 0.0 };
        return Ok((rollout, rep, sc, true));
    }

    // Verifier-free path (optionally contrastive self-critique refinement).
    let mut best_rollout = run_task_rollout(
        probe_task,
        &eff_cfg.inference,
        sample_idx,
        false,
        engine,
        &policy_exec,
    )?;
    best_rollout.task_id = bare_task.id.clone();
    best_rollout.prompt = bare_task.prompt.clone();
    let mut best_score = score_contrastive_unverified(&best_rollout);

    if state.reflection_strategy == ReflectionStrategy::Contrastive {
        let mut msgs = probe_task.messages.clone();
        if msgs
            .last()
            .is_none_or(|m| m.role != "user" || m.content.trim() != probe_task.prompt.trim())
        {
            msgs.push(ChatMessage::new("user", probe_task.prompt.clone()));
        }
        msgs.push(ChatMessage::new(
            "assistant",
            best_rollout.raw_output.clone(),
        ));
        let critique = "Review your previous answer for formatting errors, missing constraints, or logical mistakes, and return the improved complete solution directly.".to_string();
        msgs.push(ChatMessage::new("user", critique.clone()));
        let mut refined_task = probe_task.clone();
        refined_task.messages = msgs;
        refined_task.prompt = critique;

        let mut cand = run_task_rollout(
            &refined_task,
            &eff_cfg.inference,
            sample_idx.saturating_add(17),
            false,
            engine,
            &policy_exec,
        )?;
        cand.task_id = bare_task.id.clone();
        cand.prompt = bare_task.prompt.clone();
        let cand_score = score_contrastive_unverified(&cand);
        if cand_score > best_score + 1e-6 {
            best_rollout = cand;
            best_score = cand_score;
        }
    }

    let rep = VerificationReport {
        task_id: bare_task.id.clone(),
        overall_reward: best_score.clamp(-1.0, 1.0),
        hard_pass: false,
        outcomes: Vec::new(),
        sub_metrics: BTreeMap::new(),
    };
    Ok((best_rollout, rep, best_score, false))
}

/// Probes the baseline harness state plus each candidate edit on `task`, averaging across
/// `cfg.harness.probe_samples` and enforcing `ToolPolicy` + `search_budget` + `reflection_strategy`.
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
    let probe_samples = cfg.harness.probe_samples.max(1);

    let candidates: Vec<(Option<HarnessEdit>, HarnessState)> =
        std::iter::once((None, base_state.clone()))
            .chain(
                edits
                    .iter()
                    .map(|e| (Some(e.clone()), base_state.apply_edit(e))),
            )
            .collect();

    for (idx, (edit, state)) in candidates.into_iter().enumerate() {
        let (probe_task, used_skill_ids) =
            state.apply_to_task_with_skill_ids(task, skills, cfg.skills.top_k);
        let mut score_sum = 0.0;
        let mut best_sample: Option<(Rollout, VerificationReport, f64, bool)> = None;

        for s in 0..probe_samples {
            let (rollout, report, sc, used_verifier) = execute_single_state_rollout(
                task,
                &probe_task,
                &state,
                cfg,
                sample_idx.saturating_add(idx * 64 + s * 1024),
                engine,
                verifier,
                executor,
            )?;
            score_sum += sc;
            let replace = best_sample
                .as_ref()
                .is_none_or(|(_, _, prev_sc, _)| sc > *prev_sc + 1e-6);
            if replace {
                best_sample = Some((rollout, report, sc, used_verifier));
            }
        }

        let mean_score = score_sum / (probe_samples as f64);
        let (rollout, report, _sc, used_verifier) =
            best_sample.expect("probe_samples is at least 1");

        results.push(ProbeResult {
            edit,
            state,
            rollout,
            report,
            score: mean_score,
            used_verifier,
            used_skill_ids,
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
            if !candidate.content_eq(&next) {
                next = candidate;
                next.push_lesson_dedup(format!(
                    "g{generation} ({wins} wins): {:?} -> {}",
                    edit.kind,
                    edit.value.trim()
                ));
                promoted += 1;
            }
        }
    }

    if next.promoted_lessons.len() > MAX_PROMOTED_LESSONS {
        let drop_n = next.promoted_lessons.len() - MAX_PROMOTED_LESSONS;
        next.promoted_lessons.drain(0..drop_n);
    }
    if promoted > 0 {
        next.version = next.version.saturating_add(1);
        next.generation = generation;
        next.updated_at = Utc::now();
    }
    (next, promoted)
}

/// Promotes recurring winning edits only after passing a held-out check on `heldout_train_tasks`
/// with zero regressions and strict improvement exceeding `cfg.harness.min_heldout_delta`
/// (never touching `eval_tasks`).
#[allow(clippy::too_many_arguments)]
pub fn evolve_defaults_gated(
    base_state: &HarnessState,
    winning_edits: &[HarnessEdit],
    skills: &SkillLibrary,
    heldout_train_tasks: &[Task],
    cfg: &HoneConfig,
    generation: u64,
    engine: &dyn InferenceEngine,
    verifier: &dyn VerifierPipeline,
) -> Result<(HarnessState, usize)> {
    if heldout_train_tasks.is_empty() {
        return Ok(evolve_defaults(
            base_state,
            winning_edits,
            cfg.harness.promote_min_wins,
            generation,
        ));
    }

    let mut counts: BTreeMap<String, (usize, &HarnessEdit)> = BTreeMap::new();
    for edit in winning_edits {
        let key = edit.canonical_key();
        let entry = counts.entry(key).or_insert((0, edit));
        entry.0 += 1;
    }

    let check_tasks: Vec<&Task> = heldout_train_tasks
        .iter()
        .take(cfg.skills.transfer_eval_tasks.max(2))
        .collect();
    let base_exec = DefaultToolExecutor::default();
    let mut next = base_state.clone();
    let mut promoted = 0usize;

    for (_, (wins, edit)) in counts {
        if wins < cfg.harness.promote_min_wins.max(1) {
            continue;
        }
        let candidate = next.apply_edit(edit);
        if candidate.content_eq(&next) {
            continue;
        }

        let mut regressed = 0usize;
        let mut delta_sum = 0.0;
        for task in &check_tasks {
            let base_task = next.apply_to_task(task, skills, cfg.skills.top_k);
            let base_pol = PolicyToolExecutor::new(&base_exec, &next.tool_policies);
            let mut base_roll =
                run_task_rollout(&base_task, &cfg.inference, 0, true, engine, &base_pol)?;
            base_roll.task_id = task.id.clone();
            base_roll.prompt = task.prompt.clone();
            let base_rep = verifier.verify(task, &base_roll);

            let cand_task = candidate.apply_to_task(task, skills, cfg.skills.top_k);
            let cand_pol = PolicyToolExecutor::new(&base_exec, &candidate.tool_policies);
            let mut cand_roll =
                run_task_rollout(&cand_task, &cfg.inference, 0, true, engine, &cand_pol)?;
            cand_roll.task_id = task.id.clone();
            cand_roll.prompt = task.prompt.clone();
            let cand_rep = verifier.verify(task, &cand_roll);

            let delta = cand_rep.overall_reward - base_rep.overall_reward;
            delta_sum += delta;
            if (base_rep.hard_pass && !cand_rep.hard_pass) || delta < -1e-6 {
                regressed += 1;
                break;
            }
        }

        let mean_delta = delta_sum / (check_tasks.len() as f64);
        if regressed == 0 && delta_sum > cfg.harness.min_heldout_delta {
            next = candidate;
            next.push_lesson_dedup(format!(
                "g{generation} ({wins} wins, heldout={mean_delta:+.3}): {:?} -> {}",
                edit.kind,
                edit.value.trim()
            ));
            promoted += 1;
        }
    }

    if next.promoted_lessons.len() > MAX_PROMOTED_LESSONS {
        let drop_n = next.promoted_lessons.len() - MAX_PROMOTED_LESSONS;
        next.promoted_lessons.drain(0..drop_n);
    }
    if promoted > 0 {
        next.version = next.version.saturating_add(1);
        next.generation = generation;
        next.updated_at = Utc::now();
    }
    Ok((next, promoted))
}

/// Stateful Harness² driver implementing two-level recursion over `HarnessState` and `SkillLibrary`.
pub struct RecursiveHarness {
    state_path: PathBuf,
    skills_path: PathBuf,
    state: Mutex<HarnessState>,
    skills: Mutex<SkillLibrary>,
    winning_edits: Mutex<Vec<HarnessEdit>>,
    skill_usage_log: Mutex<Vec<(Vec<String>, bool)>>,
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
            skill_usage_log: Mutex::new(Vec::new()),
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
        let (composed, best_opt, winning) = compose_harness(&base_state, &probes);

        let winning_edit_summary = winning
            .first()
            .map(|e| format!("{:?}: {}", e.kind, e.value.trim()));
        let multiple_wins = winning.len() >= 2;
        if !winning.is_empty() {
            self.winning_edits
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .extend(winning);
        }

        let (mut chosen_state, mut rollout, mut report, mut used_skill_ids, used_harness) =
            if let Some(best) = best_opt {
                let rep = if best.used_verifier {
                    best.report
                } else {
                    verifier.verify(task, &best.rollout)
                };
                let used = best.edit.is_some()
                    || !base_state.system_prompt_prefix.is_empty()
                    || !base_state.active_skill_ids.is_empty()
                    || !best.used_skill_ids.is_empty();
                let best_score = best.score;
                let mut state = best.state;
                let mut roll = best.rollout;
                let mut rep_final = rep;
                let mut skill_ids = best.used_skill_ids;

                // When multiple edits each beat baseline, actually run the composed harness!
                if multiple_wins {
                    let (comp_task, comp_skills) =
                        composed.apply_to_task_with_skill_ids(task, &skills, cfg.skills.top_k);
                    let (comp_roll, comp_rep, comp_sc, comp_used_ver) =
                        execute_single_state_rollout(
                            task,
                            &comp_task,
                            &composed,
                            cfg,
                            sample_idx.saturating_add(4096),
                            engine,
                            probe_verifier,
                            executor,
                        )?;
                    if comp_sc + 1e-6 >= best_score {
                        state = composed;
                        roll = comp_roll;
                        rep_final = if comp_used_ver {
                            comp_rep
                        } else {
                            verifier.verify(task, &roll)
                        };
                        skill_ids = comp_skills;
                    }
                }
                (state, roll, rep_final, skill_ids, used)
            } else {
                let (task_with_skills, skill_ids) =
                    base_state.apply_to_task_with_skill_ids(task, &skills, cfg.skills.top_k);
                let policy_exec = PolicyToolExecutor::new(executor, &base_state.tool_policies);
                let eff_cfg = effective_config_for_state(cfg, &base_state);
                let (mut roll, _r) = run_search_rollout(
                    &task_with_skills,
                    &eff_cfg,
                    sample_idx,
                    engine,
                    verifier,
                    &policy_exec,
                )?;
                roll.task_id = task.id.clone();
                roll.prompt = task.prompt.clone();
                let rep = verifier.verify(task, &roll);
                (base_state.clone(), roll, rep, skill_ids, false)
            };

        if cfg.search.compress_think && report.hard_pass {
            let (comp_roll, comp_rep) = compress_think_trace_with_engine(
                task,
                &rollout,
                &report,
                cfg.search.max_distilled_think_tokens,
                &cfg.inference,
                engine,
                verifier,
            );
            rollout = comp_roll;
            report = comp_rep;
        }

        if !used_skill_ids.is_empty() {
            self.skill_usage_log
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((std::mem::take(&mut used_skill_ids), report.hard_pass));
        }

        let effective_task = if used_harness {
            Some(chosen_state.apply_to_task(task, &skills, cfg.skills.top_k))
        } else {
            None
        };
        let _ = std::mem::take(&mut chosen_state.promoted_lessons);

        Ok(HarnessRolloutOutcome {
            rollout,
            report,
            used_harness,
            winning_edit_summary,
            effective_task,
        })
    }

    fn evolve_after_generation(
        &self,
        req: &HarnessEvolutionRequest<'_>,
    ) -> Result<HarnessEvolutionSummary> {
        let collected =
            std::mem::take(&mut *self.winning_edits.lock().unwrap_or_else(|e| e.into_inner()));
        let usage_log = std::mem::take(
            &mut *self
                .skill_usage_log
                .lock()
                .unwrap_or_else(|e| e.into_inner()),
        );

        let skills_snapshot_for_gate = self
            .skills
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let current_state = self.current_state();
        let (next_state, promoted_edits) = evolve_defaults_gated(
            &current_state,
            &collected,
            &skills_snapshot_for_gate,
            req.heldout_train_tasks,
            req.cfg,
            req.generation,
            req.engine,
            req.verifier,
        )?;
        *self.state.lock().unwrap_or_else(|e| e.into_inner()) = next_state.clone();
        next_state.save_atomic(&self.state_path)?;
        let harness_snapshot = req.gen_dir.join("harness_state.json");
        next_state.snapshot_to(&harness_snapshot)?;

        let mut promoted_skills = 0usize;
        let (skills_snapshot_path, skills_stats) = if req.cfg.skills.enabled {
            let executor = DefaultToolExecutor::default();
            let mut skills_guard = self.skills.lock().unwrap_or_else(|e| e.into_inner());
            for (used_ids, passed) in &usage_log {
                skills_guard.record_usage(used_ids, req.generation, *passed);
            }
            let mut stats = SkillGenerationStats::default();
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
                stats.attempted += 1;
                if let Some(mut candidate) = distill_candidate_skill(
                    task,
                    best_rollout,
                    best_report,
                    req.generation,
                    &req.cfg.inference,
                    req.engine,
                )? {
                    stats.distilled += 1;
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
                        stats.promoted += 1;
                    } else {
                        stats.rejected_transfer += 1;
                    }
                }
            }
            stats.pruned = skills_guard.prune(
                req.generation,
                req.cfg.skills.max_skills,
                req.cfg.skills.stale_after_generations,
                req.cfg.skills.min_transfer_win_rate,
            );
            stats.active_total = skills_guard.active_skills().count();
            skills_guard.save_atomic(&self.skills_path)?;
            let snap = req.gen_dir.join("skills_snapshot.jsonl");
            skills_guard.snapshot_to(&snap)?;
            stats.write_json_atomic(&req.gen_dir.join("skills_stats.json"))?;
            (Some(snap), Some(stats))
        } else {
            (None, None)
        };

        Ok(HarnessEvolutionSummary {
            harness_snapshot_path: Some(harness_snapshot),
            skills_snapshot_path,
            promoted_edits,
            promoted_skills,
            harness_version: next_state.version,
            skills_stats,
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
