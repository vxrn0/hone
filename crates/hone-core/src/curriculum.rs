use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{ErrorKind, Write};
use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use tempfile::NamedTempFile;

use crate::types::{Rollout, Task, VerificationReport};

/// Default filename inside `cfg.work_dir` storing per-task curriculum statistics.
pub const CURRICULUM_FILENAME: &str = "curriculum.jsonl";

/// Exponential moving average smoothing factor for updating task pass rates.
const PASS_RATE_EMA_ALPHA: f64 = 0.4;

/// Per-task rolling history used to prioritize tasks at the model's capability frontier.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaskCurriculumStats {
    pub task_id: String,
    pub attempts: u64,
    pub passes: u64,
    pub ema_pass_rate: f64,
    pub last_generation: u64,
}

impl TaskCurriculumStats {
    pub fn update(&mut self, generation: u64, sample_count: u64, pass_count: u64) {
        if sample_count == 0 {
            return;
        }
        let batch_rate = (pass_count as f64) / (sample_count as f64);
        if self.attempts == 0 {
            self.ema_pass_rate = batch_rate;
        } else {
            self.ema_pass_rate =
                PASS_RATE_EMA_ALPHA * batch_rate + (1.0 - PASS_RATE_EMA_ALPHA) * self.ema_pass_rate;
        }
        self.attempts = self.attempts.saturating_add(sample_count);
        self.passes = self.passes.saturating_add(pass_count);
        self.last_generation = self.last_generation.max(generation);
    }
}

/// Persistent curriculum tracker prioritizing frontier tasks (pass rate near 0.5).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CurriculumTracker {
    stats: BTreeMap<String, TaskCurriculumStats>,
}

impl CurriculumTracker {
    /// Loads curriculum history from a JSONL file, returning an empty tracker if absent.
    pub fn load(path: &Path) -> Result<Self> {
        let content = match fs::read_to_string(path) {
            Ok(c) => c,
            Err(err) if err.kind() == ErrorKind::NotFound => return Ok(Self::default()),
            Err(err) => {
                return Err(err)
                    .with_context(|| format!("failed to read curriculum file {}", path.display()))
            }
        };

        let mut stats = BTreeMap::new();
        for (idx, line) in content.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let entry: TaskCurriculumStats = serde_json::from_str(trimmed).with_context(|| {
                format!(
                    "failed to parse curriculum entry at {} line {}",
                    path.display(),
                    idx + 1
                )
            })?;
            stats.insert(entry.task_id.clone(), entry);
        }

        Ok(Self { stats })
    }

    /// Writes curriculum state deterministically and atomically to a JSONL file.
    pub fn save_atomic(&self, path: &Path) -> Result<()> {
        let parent = match path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create directory {}", parent.display()))?;

        let mut payload = String::new();
        for entry in self.stats.values() {
            let line =
                serde_json::to_string(entry).context("failed to serialize curriculum entry")?;
            payload.push_str(&line);
            payload.push('\n');
        }

        let mut tmp = NamedTempFile::new_in(parent)
            .with_context(|| format!("failed to create temp file in {}", parent.display()))?;
        tmp.write_all(payload.as_bytes())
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

    /// Returns stored statistics for `task_id`, if observed before.
    pub fn get(&self, task_id: &str) -> Option<&TaskCurriculumStats> {
        self.stats.get(task_id)
    }

    /// Updates pass-rate estimates from verified rollout groups.
    pub fn record_groups(
        &mut self,
        generation: u64,
        groups: &[(Task, Vec<(Rollout, VerificationReport)>)],
    ) {
        for (task, samples) in groups {
            if samples.is_empty() {
                continue;
            }
            let pass_count = samples.iter().filter(|(_, rep)| rep.hard_pass).count() as u64;
            let entry = self
                .stats
                .entry(task.id.clone())
                .or_insert_with(|| TaskCurriculumStats {
                    task_id: task.id.clone(),
                    attempts: 0,
                    passes: 0,
                    ema_pass_rate: 0.0,
                    last_generation: 0,
                });
            entry.update(generation, samples.len() as u64, pass_count);
        }
    }

    /// Scores a task for selection: unseen tasks explore first, then frontier tasks (p ~ 0.5),
    /// with a bounded staleness bonus so easy/hard tasks are periodically revisited.
    pub fn priority_score(&self, task_id: &str, generation: u64) -> f64 {
        let Some(entry) = self.stats.get(task_id) else {
            return 1.25;
        };
        if entry.attempts == 0 {
            return 1.25;
        }
        let p = entry.ema_pass_rate.clamp(0.0, 1.0);
        let frontier = 4.0 * p * (1.0 - p);
        let staleness = generation.saturating_sub(entry.last_generation).min(10) as f64 * 0.04;
        frontier + staleness
    }

    /// Selects up to `limit` tasks ordered by frontier priority with deterministic rotation tie-breaks.
    pub fn select_batch(&self, tasks: &[Task], generation: u64, limit: Option<usize>) -> Vec<Task> {
        if tasks.is_empty() {
            return Vec::new();
        }
        let len = tasks.len();
        let take = limit.unwrap_or(len).min(len).max(1);
        let step = (generation.saturating_sub(1) as usize) % len;
        let offset = (step * (take % len)) % len;

        let mut scored: Vec<(f64, usize, &Task)> = (0..len)
            .map(|rot_pos| {
                let idx = (offset + rot_pos) % len;
                let task = &tasks[idx];
                (self.priority_score(&task.id, generation), rot_pos, task)
            })
            .collect();

        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        scored
            .into_iter()
            .take(take)
            .map(|(_, _, t)| t.clone())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use tempfile::TempDir;

    fn make_task(id: &str) -> Task {
        Task {
            id: id.to_string(),
            domain: Default::default(),
            prompt: format!("Solve {id}"),
            system_prompt: None,
            messages: Vec::new(),
            tools: Vec::new(),
            constraints: Default::default(),
            sandbox: None,
            metadata: serde_json::Value::Null,
        }
    }

    fn make_sample(task_id: &str, passed: bool) -> (Rollout, VerificationReport) {
        (
            Rollout {
                task_id: task_id.to_string(),
                prompt: format!("Solve {task_id}"),
                raw_output: "out".to_string(),
                think_text: None,
                answer_text: "out".to_string(),
                tool_calls: Vec::new(),
                turns: 1,
                transcript: Vec::new(),
                think_tokens: 0,
                answer_tokens: 1,
                mean_logprob: None,
                token_ids: None,
                token_logprobs: None,
            },
            VerificationReport {
                task_id: task_id.to_string(),
                overall_reward: if passed { 1.0 } else { 0.0 },
                hard_pass: passed,
                outcomes: Vec::new(),
                sub_metrics: BTreeMap::new(),
            },
        )
    }

    #[test]
    fn prioritizes_unseen_then_frontier_over_mastered_and_impossible() {
        let tasks = vec![
            make_task("mastered"),
            make_task("impossible"),
            make_task("frontier"),
            make_task("unseen"),
        ];
        let mut tracker = CurriculumTracker::default();
        tracker.record_groups(
            1,
            &[
                (
                    tasks[0].clone(),
                    vec![make_sample("mastered", true), make_sample("mastered", true)],
                ),
                (
                    tasks[1].clone(),
                    vec![
                        make_sample("impossible", false),
                        make_sample("impossible", false),
                    ],
                ),
                (
                    tasks[2].clone(),
                    vec![
                        make_sample("frontier", true),
                        make_sample("frontier", false),
                    ],
                ),
            ],
        );

        let batch = tracker.select_batch(&tasks, 2, Some(2));
        let ids: Vec<&str> = batch.iter().map(|t| t.id.as_str()).collect();
        assert_eq!(ids, vec!["unseen", "frontier"]);
    }

    #[test]
    fn staleness_bonus_revisits_old_tasks() {
        let mut tracker = CurriculumTracker::default();
        let easy = make_task("easy");
        let stale = make_task("stale");
        tracker.record_groups(1, &[(stale.clone(), vec![make_sample("stale", true)])]);
        tracker.record_groups(10, &[(easy.clone(), vec![make_sample("easy", true)])]);

        assert!(tracker.priority_score("stale", 11) > tracker.priority_score("easy", 11));
    }

    #[test]
    fn roundtrips_atomically_via_jsonl() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("curriculum.jsonl");
        let mut tracker = CurriculumTracker::default();
        let t = make_task("t1");
        tracker.record_groups(
            1,
            &[(
                t.clone(),
                vec![make_sample("t1", true), make_sample("t1", false)],
            )],
        );
        tracker.save_atomic(&path).unwrap();

        let loaded = CurriculumTracker::load(&path).unwrap();
        let stats = loaded.get("t1").unwrap();
        assert_eq!(stats.attempts, 2);
        assert_eq!(stats.passes, 1);
        assert!((stats.ema_pass_rate - 0.5).abs() < 1e-9);
        assert_eq!(stats.last_generation, 1);
    }
}
