use std::cmp::Ordering;
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{ErrorKind, Write};
use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use tempfile::NamedTempFile;

use crate::config::InferenceConfig;
use crate::inference::{run_task_rollout, InferenceEngine, ToolExecutor};
use crate::types::{Rollout, Task, TaskDomain, VerificationReport, VerifierPipeline};

/// Category of reusable episodic memory stored in [`SkillLibrary`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SkillKind {
    #[default]
    Procedure,
    Heuristic,
    Template,
    HelperScript,
}

/// Lifecycle status of a skill entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SkillStatus {
    #[default]
    Candidate,
    Active,
    Pruned,
}

/// Reusable procedure, heuristic, template, or helper script distinct from `ReplayBuffer`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Skill {
    pub id: String,
    pub version: u32,
    pub kind: SkillKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub domain: Option<TaskDomain>,
    pub title: String,
    pub content: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_task_id: Option<String>,
    #[serde(default)]
    pub status: SkillStatus,
    #[serde(default)]
    pub transfer_wins: u64,
    #[serde(default)]
    pub transfer_trials: u64,
    #[serde(default)]
    pub created_generation: u64,
    #[serde(default)]
    pub last_used_generation: u64,
}

impl Skill {
    /// Returns the empirical transfer win rate in `[0.0, 1.0]`, or `0.0` before any trials.
    pub fn win_rate(&self) -> f64 {
        if self.transfer_trials == 0 {
            0.0
        } else {
            (self.transfer_wins as f64) / (self.transfer_trials as f64)
        }
    }
}

/// Result of testing a candidate skill on held-out distinct tasks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransferGateOutcome {
    pub promoted: bool,
    pub evaluated_tasks: usize,
    pub improved_tasks: usize,
    pub regressed_tasks: usize,
    pub mean_reward_delta: f64,
    pub reason: String,
}

/// Persistent episodic memory holding versioned, transfer-gated skills.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SkillLibrary {
    skills: Vec<Skill>,
}

impl SkillLibrary {
    /// Loads skills from a JSONL file, returning an empty library if the file does not exist.
    pub fn load(path: &Path) -> Result<Self> {
        let content = match fs::read_to_string(path) {
            Ok(c) => c,
            Err(err) if err.kind() == ErrorKind::NotFound => return Ok(Self::default()),
            Err(err) => {
                return Err(err)
                    .with_context(|| format!("failed to read skill library {}", path.display()))
            }
        };

        let mut skills = Vec::new();
        for (idx, line) in content.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let skill: Skill = serde_json::from_str(trimmed).with_context(|| {
                format!(
                    "failed to parse skill entry at {} line {}",
                    path.display(),
                    idx + 1
                )
            })?;
            skills.push(skill);
        }
        Ok(Self { skills })
    }

    /// Writes the skill library atomically to a JSONL file.
    pub fn save_atomic(&self, path: &Path) -> Result<()> {
        let mut payload = String::new();
        for skill in &self.skills {
            let line = serde_json::to_string(skill).context("failed to serialize skill entry")?;
            payload.push_str(&line);
            payload.push('\n');
        }
        write_atomic_bytes(path, payload.as_bytes())
    }

    /// Writes a versioned snapshot of the library to `dest`.
    pub fn snapshot_to(&self, dest: &Path) -> Result<()> {
        self.save_atomic(dest)
    }

    /// Restores the active skill library file atomically from a snapshot file.
    pub fn restore_from(snapshot: &Path, active_path: &Path) -> Result<()> {
        let bytes = fs::read(snapshot)
            .with_context(|| format!("failed to read skill snapshot {}", snapshot.display()))?;
        write_atomic_bytes(active_path, &bytes)
    }

    pub fn active_skills(&self) -> impl Iterator<Item = &Skill> {
        self.skills
            .iter()
            .filter(|s| s.status == SkillStatus::Active)
    }

    pub fn all_skills(&self) -> &[Skill] {
        &self.skills
    }

    pub fn get(&self, id: &str) -> Option<&Skill> {
        self.skills.iter().find(|s| s.id == id)
    }

    /// Inserts or updates a skill by ID, incrementing `version` when content changes.
    pub fn upsert(&mut self, mut skill: Skill) {
        if let Some(existing) = self.skills.iter_mut().find(|s| s.id == skill.id) {
            if existing.content != skill.content || existing.title != skill.title {
                skill.version = existing.version.saturating_add(1);
            } else {
                skill.version = existing.version.max(skill.version);
            }
            skill.transfer_wins = skill.transfer_wins.max(existing.transfer_wins);
            skill.transfer_trials = skill.transfer_trials.max(existing.transfer_trials);
            *existing = skill;
        } else {
            self.skills.push(skill);
        }
    }

    /// Retrieves up to `top_k` active skills ranked by domain match, lexical overlap, and transfer win rate.
    pub fn retrieve(&self, task: &Task, top_k: usize) -> Vec<Skill> {
        if top_k == 0 {
            return Vec::new();
        }
        let task_tokens = tokenize(&task.prompt);
        let mut scored: Vec<(f64, u32, &Skill)> = self
            .active_skills()
            .map(|skill| {
                let mut score = 0.0;
                if skill.domain == Some(task.domain) {
                    score += 2.0;
                }
                let mut skill_tokens = tokenize(&skill.title);
                skill_tokens.extend(tokenize(&skill.content));
                for tag in &skill.tags {
                    skill_tokens.extend(tokenize(tag));
                }
                let overlap = task_tokens.intersection(&skill_tokens).count() as f64;
                score += overlap.min(8.0) * 0.5;
                score += skill.win_rate() * 0.75;
                (score, skill.version, skill)
            })
            .filter(|(score, _, _)| *score > 0.0)
            .collect();

        scored.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| a.2.id.cmp(&b.2.id))
        });

        scored
            .into_iter()
            .take(top_k)
            .map(|(_, _, s)| s.clone())
            .collect()
    }

    /// Updates `last_used_generation` and transfer outcome counters for used active skills.
    pub fn record_usage(&mut self, skill_ids: &[String], generation: u64, passed: bool) {
        if skill_ids.is_empty() {
            return;
        }
        let ids: HashSet<&str> = skill_ids.iter().map(String::as_str).collect();
        for skill in &mut self.skills {
            if ids.contains(skill.id.as_str()) {
                skill.last_used_generation = skill.last_used_generation.max(generation);
                skill.transfer_trials = skill.transfer_trials.saturating_add(1);
                if passed {
                    skill.transfer_wins = skill.transfer_wins.saturating_add(1);
                }
            }
        }
    }

    /// Prunes stale unused skills and low-transfer skills, then caps active entries to `max_skills`.
    pub fn prune(
        &mut self,
        current_generation: u64,
        max_skills: usize,
        stale_after_generations: u64,
        min_win_rate: f64,
    ) -> usize {
        let mut pruned_count = 0usize;
        for skill in &mut self.skills {
            if skill.status != SkillStatus::Active {
                continue;
            }
            let age = current_generation.saturating_sub(skill.last_used_generation);
            let stale = stale_after_generations > 0 && age > stale_after_generations;
            let regressive = skill.transfer_trials >= 2 && skill.win_rate() < min_win_rate;
            if stale || regressive {
                skill.status = SkillStatus::Pruned;
                pruned_count += 1;
            }
        }

        let mut active_indices: Vec<usize> = self
            .skills
            .iter()
            .enumerate()
            .filter(|(_, s)| s.status == SkillStatus::Active)
            .map(|(i, _)| i)
            .collect();

        if active_indices.len() > max_skills {
            active_indices.sort_by(|&a, &b| {
                let sa = &self.skills[a];
                let sb = &self.skills[b];
                sb.win_rate()
                    .total_cmp(&sa.win_rate())
                    .then_with(|| sb.last_used_generation.cmp(&sa.last_used_generation))
                    .then_with(|| sa.id.cmp(&sb.id))
            });
            for idx in active_indices.into_iter().skip(max_skills) {
                self.skills[idx].status = SkillStatus::Pruned;
                pruned_count += 1;
            }
        }

        pruned_count
    }
}

/// Formats retrieved skills into a concise prompt block for task context injection.
pub fn format_context_block(skills: &[Skill]) -> String {
    if skills.is_empty() {
        return String::new();
    }
    let mut out = String::from("# Relevant Skills\n");
    for skill in skills {
        out.push_str(&format!(
            "- [{} v{}] {}: {}\n",
            skill.id,
            skill.version,
            skill.title.trim(),
            skill.content.trim()
        ));
    }
    out
}

/// Returns a copy of `task` with retrieved skills appended to `system_prompt` without altering `prompt` or `messages`.
pub fn inject_skills_into_task(task: &Task, skills: &[Skill]) -> Task {
    if skills.is_empty() {
        return task.clone();
    }
    let block = format_context_block(skills);
    let mut enriched = task.clone();
    enriched.system_prompt = match enriched.system_prompt.as_deref().map(str::trim) {
        Some(existing) if !existing.is_empty() => Some(format!("{existing}\n\n{block}")),
        _ => Some(block),
    };
    enriched
}

/// Extracts a concise candidate skill from a passing rollout, skipping trivial or empty traces.
pub fn extract_candidate_skill(
    task: &Task,
    rollout: &Rollout,
    report: &VerificationReport,
    generation: u64,
) -> Option<Skill> {
    if !report.hard_pass {
        return None;
    }

    let raw_note = rollout
        .think_text
        .as_deref()
        .map(str::trim)
        .filter(|s| s.len() >= 12)
        .map(str::to_string)
        .or_else(|| {
            if !task.constraints.required_keys.is_empty() {
                Some(format!(
                    "Emit a strict JSON object containing required keys: {}.",
                    task.constraints.required_keys.join(", ")
                ))
            } else if let Some(tag) = task.constraints.exact_tag.as_deref() {
                Some(format!(
                    "Compute the result step by step and wrap only the final value in <{tag}>...</{tag}>."
                ))
            } else if !task.constraints.required_tools.is_empty() {
                Some(format!(
                    "Invoke required tool(s) ({}) before answering with the verified result.",
                    task.constraints.required_tools.join(", ")
                ))
            } else {
                None
            }
        })?;

    let content = raw_note
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(280)
        .collect::<String>();
    if content.len() < 12 {
        return None;
    }

    let domain_tag = format!("{:?}", task.domain).to_ascii_lowercase();
    let slug = sanitize_slug(&task.id);
    let mut tags = vec![domain_tag.clone()];
    for tok in tokenize(&task.prompt).into_iter().take(4) {
        if !tags.contains(&tok) {
            tags.push(tok);
        }
    }
    tags.sort();

    Some(Skill {
        id: format!("skill_{domain_tag}_{slug}"),
        version: 1,
        kind: if content.contains("JSON") || content.contains('<') {
            SkillKind::Template
        } else {
            SkillKind::Heuristic
        },
        domain: Some(task.domain),
        title: format!("{:?} pattern from {}", task.domain, task.id),
        content,
        tags,
        source_task_id: Some(task.id.clone()),
        status: SkillStatus::Candidate,
        transfer_wins: 0,
        transfer_trials: 0,
        created_generation: generation,
        last_used_generation: generation,
    })
}

/// Tests whether `candidate` improves performance on distinct held-out tasks with zero regressions.
pub fn evaluate_transfer_gate(
    candidate: &Skill,
    heldout_tasks: &[Task],
    inference_cfg: &InferenceConfig,
    engine: &dyn InferenceEngine,
    verifier: &dyn VerifierPipeline,
    executor: &dyn ToolExecutor,
) -> Result<TransferGateOutcome> {
    let source_id = candidate.source_task_id.as_deref().unwrap_or("");
    let mut eligible: Vec<&Task> = heldout_tasks.iter().filter(|t| t.id != source_id).collect();
    if eligible.is_empty() {
        return Ok(TransferGateOutcome {
            promoted: false,
            evaluated_tasks: 0,
            improved_tasks: 0,
            regressed_tasks: 0,
            mean_reward_delta: 0.0,
            reason: "no distinct held-out tasks available for transfer gate".to_string(),
        });
    }

    // Prefer same-domain tasks first for a tighter transfer check.
    eligible.sort_by(|a, b| {
        let am = candidate.domain.is_some_and(|d| a.domain == d);
        let bm = candidate.domain.is_some_and(|d| b.domain == d);
        match (am, bm) {
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            _ => a.id.cmp(&b.id),
        }
    });

    let mut improved = 0usize;
    let mut regressed = 0usize;
    let mut hard_pass_improved = false;
    let mut delta_sum = 0.0;

    for task in &eligible {
        let bare_rollout = run_task_rollout(task, inference_cfg, 0, true, engine, executor)?;
        let bare_report = verifier.verify(task, &bare_rollout);

        let skilled_task = inject_skills_into_task(task, std::slice::from_ref(candidate));
        let skilled_rollout =
            run_task_rollout(&skilled_task, inference_cfg, 0, true, engine, executor)?;
        let skilled_report = verifier.verify(task, &skilled_rollout);

        let delta = skilled_report.overall_reward - bare_report.overall_reward;
        delta_sum += delta;

        if (bare_report.hard_pass && !skilled_report.hard_pass) || delta < -1e-6 {
            regressed += 1;
        } else if (!bare_report.hard_pass && skilled_report.hard_pass) || delta > 1e-6 {
            improved += 1;
            if !bare_report.hard_pass && skilled_report.hard_pass {
                hard_pass_improved = true;
            }
        }
    }

    let evaluated = eligible.len();
    let mean_delta = delta_sum / (evaluated as f64);
    let promoted = regressed == 0 && (hard_pass_improved || (improved >= 1 && mean_delta > 1e-6));
    let reason = if promoted {
        format!(
            "transfer gate passed (improved={improved}/{evaluated}, mean_delta={mean_delta:+.4})"
        )
    } else if regressed > 0 {
        format!(
            "transfer gate rejected: regressed={regressed}/{evaluated} (mean_delta={mean_delta:+.4})"
        )
    } else {
        format!(
            "transfer gate rejected: no cross-task improvement (improved=0/{evaluated}, mean_delta={mean_delta:+.4})"
        )
    };

    Ok(TransferGateOutcome {
        promoted,
        evaluated_tasks: evaluated,
        improved_tasks: improved,
        regressed_tasks: regressed,
        mean_reward_delta: mean_delta,
        reason,
    })
}

fn tokenize(text: &str) -> HashSet<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|tok| tok.len() >= 2)
        .map(|tok| tok.to_ascii_lowercase())
        .collect()
}

fn sanitize_slug(raw: &str) -> String {
    let mut out = String::new();
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
        } else if !out.ends_with('_') {
            out.push('_');
        }
    }
    out.trim_matches('_').to_string()
}

fn write_atomic_bytes(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    fs::create_dir_all(parent)
        .with_context(|| format!("failed to create directory {}", parent.display()))?;

    let mut tmp = NamedTempFile::new_in(parent)
        .with_context(|| format!("failed to create temp file in {}", parent.display()))?;
    tmp.write_all(bytes)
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
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::inference::{
        DefaultToolExecutor, GenerateRequest, GenerateResponse, LoraCapability,
    };
    use crate::types::{OutputFormat, TaskConstraints};
    use tempfile::TempDir;

    fn sample_task(id: &str, domain: TaskDomain, prompt: &str) -> Task {
        Task {
            id: id.to_string(),
            domain,
            prompt: prompt.to_string(),
            system_prompt: None,
            messages: Vec::new(),
            tools: Vec::new(),
            constraints: TaskConstraints {
                format: OutputFormat::JsonObject,
                required_keys: vec!["status".to_string()],
                ..Default::default()
            },
            sandbox: None,
            metadata: serde_json::Value::Null,
        }
    }

    struct SkillAwareEngine {
        marker: &'static str,
        invert: bool,
    }

    impl InferenceEngine for SkillAwareEngine {
        fn name(&self) -> &str {
            "skill_aware"
        }

        fn lora_capability(&self) -> LoraCapability {
            LoraCapability::None
        }

        fn health_check(&self) -> Result<()> {
            Ok(())
        }

        fn generate(&self, req: &GenerateRequest) -> Result<GenerateResponse> {
            let has_skill = req
                .system_prompt
                .as_deref()
                .is_some_and(|s| s.contains(self.marker));
            let good = if self.invert { !has_skill } else { has_skill };
            let raw_output = if good {
                "good".to_string()
            } else {
                "bad".to_string()
            };
            Ok(GenerateResponse {
                raw_output,
                tool_calls: Vec::new(),
                mean_logprob: None,
                token_ids: None,
                token_logprobs: None,
            })
        }
    }

    struct StubVerifier;

    impl VerifierPipeline for StubVerifier {
        fn verify(&self, task: &Task, rollout: &Rollout) -> VerificationReport {
            let passed = rollout.raw_output == "good";
            VerificationReport {
                task_id: task.id.clone(),
                overall_reward: if passed { 1.0 } else { 0.0 },
                hard_pass: passed,
                outcomes: Vec::new(),
                sub_metrics: BTreeMap::new(),
            }
        }
    }

    #[test]
    fn roundtrip_and_version_bump_on_upsert() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("skills.jsonl");
        let mut lib = SkillLibrary::default();
        lib.upsert(Skill {
            id: "s1".into(),
            version: 1,
            kind: SkillKind::Heuristic,
            domain: Some(TaskDomain::StrictIf),
            title: "JSON keys".into(),
            content: "Include status key.".into(),
            tags: vec!["json".into()],
            source_task_id: Some("t1".into()),
            status: SkillStatus::Active,
            transfer_wins: 1,
            transfer_trials: 1,
            created_generation: 1,
            last_used_generation: 1,
        });
        lib.upsert(Skill {
            id: "s1".into(),
            version: 1,
            kind: SkillKind::Heuristic,
            domain: Some(TaskDomain::StrictIf),
            title: "JSON keys".into(),
            content: "Always return valid JSON with status key.".into(),
            tags: vec!["json".into()],
            source_task_id: Some("t1".into()),
            status: SkillStatus::Active,
            transfer_wins: 0,
            transfer_trials: 0,
            created_generation: 1,
            last_used_generation: 2,
        });
        assert_eq!(lib.get("s1").unwrap().version, 2);
        assert_eq!(lib.get("s1").unwrap().transfer_wins, 1);

        lib.save_atomic(&path).unwrap();
        let loaded = SkillLibrary::load(&path).unwrap();
        assert_eq!(loaded, lib);
    }

    #[test]
    fn transfer_gate_promotes_gain_and_rejects_source_only_or_regression() {
        let source = sample_task("src", TaskDomain::StrictIf, "Return JSON status");
        let other = sample_task("other", TaskDomain::StrictIf, "Return JSON report");
        let candidate = Skill {
            id: "cand".into(),
            version: 1,
            kind: SkillKind::Procedure,
            domain: Some(TaskDomain::StrictIf),
            title: "Check schema".into(),
            content: "MARKER_VERIFY_SCHEMA".into(),
            tags: vec!["json".into()],
            source_task_id: Some("src".into()),
            status: SkillStatus::Candidate,
            transfer_wins: 0,
            transfer_trials: 0,
            created_generation: 1,
            last_used_generation: 1,
        };
        let cfg = InferenceConfig::default();
        let exec = DefaultToolExecutor::default();

        let only_source = evaluate_transfer_gate(
            &candidate,
            std::slice::from_ref(&source),
            &cfg,
            &SkillAwareEngine {
                marker: "MARKER_VERIFY_SCHEMA",
                invert: false,
            },
            &StubVerifier,
            &exec,
        )
        .unwrap();
        assert!(!only_source.promoted);

        let improved = evaluate_transfer_gate(
            &candidate,
            &[source.clone(), other.clone()],
            &cfg,
            &SkillAwareEngine {
                marker: "MARKER_VERIFY_SCHEMA",
                invert: false,
            },
            &StubVerifier,
            &exec,
        )
        .unwrap();
        assert!(improved.promoted);
        assert_eq!(improved.improved_tasks, 1);

        let regressed = evaluate_transfer_gate(
            &candidate,
            &[source, other],
            &cfg,
            &SkillAwareEngine {
                marker: "MARKER_VERIFY_SCHEMA",
                invert: true,
            },
            &StubVerifier,
            &exec,
        )
        .unwrap();
        assert!(!regressed.promoted);
        assert_eq!(regressed.regressed_tasks, 1);
    }

    #[test]
    fn retrieve_ranks_and_prune_removes_stale_and_low_win_rate() {
        let mut lib = SkillLibrary::default();
        lib.upsert(Skill {
            id: "good_json".into(),
            version: 1,
            kind: SkillKind::Template,
            domain: Some(TaskDomain::StrictIf),
            title: "JSON format".into(),
            content: "Return JSON object".into(),
            tags: vec!["json".into()],
            source_task_id: None,
            status: SkillStatus::Active,
            transfer_wins: 3,
            transfer_trials: 3,
            created_generation: 1,
            last_used_generation: 10,
        });
        lib.upsert(Skill {
            id: "stale_code".into(),
            version: 1,
            kind: SkillKind::Heuristic,
            domain: Some(TaskDomain::Code),
            title: "Python".into(),
            content: "Write tests".into(),
            tags: vec!["python".into()],
            source_task_id: None,
            status: SkillStatus::Active,
            transfer_wins: 2,
            transfer_trials: 2,
            created_generation: 1,
            last_used_generation: 1,
        });
        lib.upsert(Skill {
            id: "bad_json".into(),
            version: 1,
            kind: SkillKind::Heuristic,
            domain: Some(TaskDomain::StrictIf),
            title: "Bad".into(),
            content: "Noop".into(),
            tags: vec!["json".into()],
            source_task_id: None,
            status: SkillStatus::Active,
            transfer_wins: 0,
            transfer_trials: 3,
            created_generation: 8,
            last_used_generation: 10,
        });

        let task = sample_task("q1", TaskDomain::StrictIf, "Return a JSON object");
        let retrieved = lib.retrieve(&task, 1);
        assert_eq!(retrieved.len(), 1);
        assert_eq!(retrieved[0].id, "good_json");

        let pruned = lib.prune(12, 5, 5, 0.25);
        assert_eq!(pruned, 2);
        assert_eq!(lib.active_skills().count(), 1);
    }
}
