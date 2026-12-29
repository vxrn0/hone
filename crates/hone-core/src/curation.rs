use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{ErrorKind, Write};
use std::path::Path;

use anyhow::{Context, Result};
use tempfile::NamedTempFile;

use crate::config::TrainerAlgorithm;
use crate::types::{
    PreferencePair, Rollout, Task, TrainBatchItem, TrainBatchV2, VerificationReport,
};

pub const VARIANCE_EPS: f64 = 1e-6;
pub const PREFERENCE_MIN_MARGIN: f64 = 1e-4;
pub const DEFAULT_REPLAY_MAX_ENTRIES: usize = 2048;

pub struct ReplayBuffer;

impl ReplayBuffer {
    /// Loads replay items from a JSONL file, returning empty if the file does not exist.
    pub fn load(path: &Path) -> Result<Vec<TrainBatchItem>> {
        let content = match fs::read_to_string(path) {
            Ok(c) => c,
            Err(err) if err.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
            Err(err) => {
                return Err(err)
                    .with_context(|| format!("failed to read replay buffer {}", path.display()))
            }
        };

        let mut items = Vec::new();
        for (idx, line) in content.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let item: TrainBatchItem = serde_json::from_str(trimmed).with_context(|| {
                format!(
                    "failed to parse replay buffer entry at {} line {}",
                    path.display(),
                    idx + 1
                )
            })?;
            items.push(item);
        }
        Ok(items)
    }

    /// Merges passing non-empty items into the replay buffer, deduplicates, truncates, and writes atomically.
    pub fn append_passing(
        path: &Path,
        new_items: &[TrainBatchItem],
        max_entries: usize,
    ) -> Result<usize> {
        let existing = Self::load(path)?;
        let mut deduped: HashMap<(String, String), TrainBatchItem> = HashMap::new();

        for item in existing.into_iter().chain(
            new_items
                .iter()
                .filter(|i| i.hard_pass && !i.response.trim().is_empty())
                .cloned(),
        ) {
            let key = (item.task_id.clone(), item.response.clone());
            match deduped.get(&key) {
                Some(prev) if item.reward.total_cmp(&prev.reward) != Ordering::Greater => {}
                _ => {
                    deduped.insert(key, item);
                }
            }
        }

        let mut entries: Vec<TrainBatchItem> = deduped.into_values().collect();
        entries.sort_by(|a, b| {
            b.reward
                .total_cmp(&a.reward)
                .then_with(|| a.task_id.cmp(&b.task_id))
                .then_with(|| a.response.cmp(&b.response))
        });

        // Keep the best passing response per distinct task_id first so easy high-reward
        // tasks cannot crowd out rarer tasks when truncating to max_entries.
        let mut seen_tasks: HashSet<String> = HashSet::new();
        let mut primary = Vec::new();
        let mut secondary = Vec::new();
        for item in entries {
            if seen_tasks.insert(item.task_id.clone()) {
                primary.push(item);
            } else {
                secondary.push(item);
            }
        }
        primary.extend(secondary);
        primary.truncate(max_entries);
        let entries = primary;

        let mut payload = String::new();
        for item in &entries {
            let line =
                serde_json::to_string(item).context("failed to serialize replay buffer item")?;
            payload.push_str(&line);
            payload.push('\n');
        }

        write_atomic_bytes(path, payload.as_bytes())?;
        Ok(entries.len())
    }

    /// Deterministically samples passing replay items not already present in `current_items`.
    pub fn sample_for_batch(
        existing: &[TrainBatchItem],
        current_items: &[TrainBatchItem],
        replay_ratio: f64,
        seed: u64,
    ) -> Vec<TrainBatchItem> {
        if existing.is_empty()
            || current_items.is_empty()
            || !replay_ratio.is_finite()
            || replay_ratio <= 0.0
        {
            return Vec::new();
        }

        let target = ((current_items.len() as f64) * replay_ratio.clamp(0.0, 1.0)).round() as usize;
        if target == 0 {
            return Vec::new();
        }

        let current_keys: HashSet<(&str, &str)> = current_items
            .iter()
            .map(|i| (i.task_id.as_str(), i.response.as_str()))
            .collect();

        let mut candidates: Vec<TrainBatchItem> = existing
            .iter()
            .filter(|i| {
                i.hard_pass && !current_keys.contains(&(i.task_id.as_str(), i.response.as_str()))
            })
            .cloned()
            .collect();

        if candidates.is_empty() {
            return Vec::new();
        }

        let mut rng = seed ^ 0x517c_c1b7_2722_0a95;
        for i in (1..candidates.len()).rev() {
            let j = (splitmix64(&mut rng) as usize) % (i + 1);
            candidates.swap(i, j);
        }
        candidates.truncate(target);
        candidates
    }

    /// Tops up `current_items` from `existing` to meet `min_unique_tasks` and `min_total_items`,
    /// deterministically prioritizing distinct `task_id`s not yet represented in `current_items`.
    pub fn top_up_for_diversity(
        existing: &[TrainBatchItem],
        current_items: &[TrainBatchItem],
        min_unique_tasks: usize,
        min_total_items: usize,
        seed: u64,
    ) -> Vec<TrainBatchItem> {
        let mut covered_tasks: HashSet<String> =
            current_items.iter().map(|i| i.task_id.clone()).collect();
        let mut total = current_items.len();
        if covered_tasks.len() >= min_unique_tasks && total >= min_total_items {
            return Vec::new();
        }
        if existing.is_empty() {
            return Vec::new();
        }

        let current_keys: HashSet<(&str, &str)> = current_items
            .iter()
            .map(|i| (i.task_id.as_str(), i.response.as_str()))
            .collect();

        let mut pool: Vec<TrainBatchItem> = existing
            .iter()
            .filter(|i| {
                i.hard_pass
                    && !i.response.trim().is_empty()
                    && !current_keys.contains(&(i.task_id.as_str(), i.response.as_str()))
            })
            .cloned()
            .collect();
        if pool.is_empty() {
            return Vec::new();
        }

        let mut rng = seed ^ 0x9e37_79b9_7f4a_7c15;
        for i in (1..pool.len()).rev() {
            let j = (splitmix64(&mut rng) as usize) % (i + 1);
            pool.swap(i, j);
        }

        let mut unseen_primary = Vec::new();
        let mut unseen_secondary = Vec::new();
        let mut covered_extra = Vec::new();
        let mut seen_unseen: HashSet<String> = HashSet::new();
        for item in pool {
            if !covered_tasks.contains(&item.task_id) {
                if seen_unseen.insert(item.task_id.clone()) {
                    unseen_primary.push(item);
                } else {
                    unseen_secondary.push(item);
                }
            } else {
                covered_extra.push(item);
            }
        }

        let mut chosen = Vec::new();
        for item in unseen_primary {
            if covered_tasks.len() >= min_unique_tasks && total >= min_total_items {
                break;
            }
            covered_tasks.insert(item.task_id.clone());
            chosen.push(item);
            total += 1;
        }
        for item in unseen_secondary.into_iter().chain(covered_extra) {
            if total >= min_total_items {
                break;
            }
            chosen.push(item);
            total += 1;
        }
        chosen
    }
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn rewards_have_variance(rewards: impl Iterator<Item = f64>) -> bool {
    let mut count = 0usize;
    let mut min_r = f64::INFINITY;
    let mut max_r = f64::NEG_INFINITY;
    for r in rewards {
        count += 1;
        min_r = min_r.min(r);
        max_r = max_r.max(r);
    }
    count >= 2 && (max_r - min_r) > VARIANCE_EPS
}

/// Returns `true` when at least two reports exist and their reward spread exceeds `VARIANCE_EPS`.
pub fn group_has_reward_variance(reports: &[VerificationReport]) -> bool {
    if reports.len() < 2 {
        return false;
    }
    rewards_have_variance(reports.iter().map(|r| r.overall_reward))
}

/// Returns `true` when a prompt group lacks the signal required by `algorithm`.
pub fn needs_dynamic_resample(reports: &[VerificationReport], algorithm: TrainerAlgorithm) -> bool {
    match algorithm {
        TrainerAlgorithm::Rft => !reports.iter().any(|r| r.hard_pass),
        TrainerAlgorithm::Dpo | TrainerAlgorithm::Orpo => {
            !reports.iter().any(|r| r.hard_pass) || !group_has_reward_variance(reports)
        }
        TrainerAlgorithm::Grpo | TrainerAlgorithm::Ppo | TrainerAlgorithm::Dapo => {
            !group_has_reward_variance(reports)
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CurationOptions {
    pub min_unique_train_tasks: usize,
    pub min_batch_items: usize,
    pub max_rft_samples_per_task: usize,
    pub hard_task_weight_multiplier: f64,
}

impl Default for CurationOptions {
    fn default() -> Self {
        Self {
            min_unique_train_tasks: 0,
            min_batch_items: 0,
            max_rft_samples_per_task: 2,
            hard_task_weight_multiplier: 2.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CurationResult {
    pub batch: TrainBatchV2,
    pub zero_variance_groups: usize,
    pub total_rollouts: usize,
    pub hard_pass_rollouts: usize,
    pub replay_added: usize,
    pub fresh_unique_tasks: usize,
    pub replay_unique_tasks: usize,
}

fn make_batch_item(
    task: &Task,
    rollout: &Rollout,
    report: &VerificationReport,
    advantage: f64,
    weight: f64,
) -> TrainBatchItem {
    let messages = if rollout.transcript.len() > 1
        && rollout
            .transcript
            .last()
            .is_some_and(|m| m.role == "assistant" && m.tool_calls.is_empty())
    {
        rollout.transcript[..rollout.transcript.len() - 1].to_vec()
    } else {
        task.messages.clone()
    };
    TrainBatchItem {
        task_id: task.id.clone(),
        prompt: task.prompt.clone(),
        system_prompt: task.system_prompt.clone(),
        messages,
        response: rollout.raw_output.clone(),
        reward: report.overall_reward,
        advantage: if advantage.is_finite() {
            advantage
        } else {
            0.0
        },
        hard_pass: report.hard_pass,
        mean_logprob: rollout.mean_logprob,
        token_ids: rollout.token_ids.clone(),
        token_logprobs: rollout.token_logprobs.clone(),
        group_id: Some(task.id.clone()),
        weight: if weight.is_finite() && weight >= 1.0 {
            weight
        } else {
            1.0
        },
    }
}

/// Curates rollout groups into a `TrainBatchV2` with algorithm-specific filtering,
/// z-score advantages, preference pair derivation, and optional RFT replay mixing.
pub fn curate_batch_v2(
    groups: &[(Task, Vec<(Rollout, VerificationReport)>)],
    algorithm: TrainerAlgorithm,
    replay_pool: &[TrainBatchItem],
    replay_ratio: f64,
    seed: u64,
) -> CurationResult {
    curate_batch_v2_with_options(
        groups,
        algorithm,
        replay_pool,
        replay_ratio,
        seed,
        CurationOptions::default(),
    )
}

/// Curates rollout groups into a `TrainBatchV2` honoring diversity guard, per-task RFT dedup/cap,
/// and hard-task upweighting options.
pub fn curate_batch_v2_with_options(
    groups: &[(Task, Vec<(Rollout, VerificationReport)>)],
    algorithm: TrainerAlgorithm,
    replay_pool: &[TrainBatchItem],
    replay_ratio: f64,
    seed: u64,
    opts: CurationOptions,
) -> CurationResult {
    let mut items = Vec::new();
    let mut preferences = Vec::new();
    let mut zero_variance_groups = 0usize;
    let mut total_rollouts = 0usize;
    let mut hard_pass_rollouts = 0usize;

    for (task, samples) in groups {
        total_rollouts += samples.len();
        let group_passes = samples.iter().filter(|(_, r)| r.hard_pass).count();
        hard_pass_rollouts += group_passes;
        let pass_rate = if samples.is_empty() {
            0.0
        } else {
            group_passes as f64 / samples.len() as f64
        };
        let is_frontier = pass_rate > 0.0 && pass_rate < 1.0;

        let has_var = rewards_have_variance(samples.iter().map(|(_, r)| r.overall_reward));
        if !has_var {
            zero_variance_groups += 1;
        }

        let (mean, std) = if samples.is_empty() {
            (0.0, 0.0)
        } else {
            let n = samples.len() as f64;
            let mean = samples.iter().map(|(_, r)| r.overall_reward).sum::<f64>() / n;
            let var = samples
                .iter()
                .map(|(_, r)| {
                    let diff = r.overall_reward - mean;
                    diff * diff
                })
                .sum::<f64>()
                / n;
            (mean, var.sqrt())
        };

        let chosen = samples
            .iter()
            .filter(|(_, rep)| rep.hard_pass)
            .max_by(|a, b| a.1.overall_reward.total_cmp(&b.1.overall_reward));
        let rejected = samples
            .iter()
            .min_by(|a, b| a.1.overall_reward.total_cmp(&b.1.overall_reward));

        if let (Some((chosen_r, chosen_rep)), Some((rejected_r, rejected_rep))) = (chosen, rejected)
        {
            let margin = chosen_rep.overall_reward - rejected_rep.overall_reward;
            if chosen_r.raw_output != rejected_r.raw_output && margin > PREFERENCE_MIN_MARGIN {
                preferences.push(PreferencePair {
                    task_id: task.id.clone(),
                    prompt: task.prompt.clone(),
                    system_prompt: task.system_prompt.clone(),
                    messages: task.messages.clone(),
                    chosen: chosen_r.raw_output.clone(),
                    rejected: rejected_r.raw_output.clone(),
                    chosen_reward: chosen_rep.overall_reward,
                    rejected_reward: rejected_rep.overall_reward,
                    margin,
                });
            }
        }

        let rft_only = match algorithm {
            TrainerAlgorithm::Rft => true,
            TrainerAlgorithm::Dpo
            | TrainerAlgorithm::Orpo
            | TrainerAlgorithm::Grpo
            | TrainerAlgorithm::Ppo
            | TrainerAlgorithm::Dapo => {
                if !has_var {
                    continue;
                }
                false
            }
        };

        let hard_multiplier = opts.hard_task_weight_multiplier.max(1.0);
        if rft_only {
            let mut passing: Vec<&(Rollout, VerificationReport)> = samples
                .iter()
                .filter(|(rollout, report)| {
                    report.hard_pass && !rollout.raw_output.trim().is_empty()
                })
                .collect();
            passing.sort_by(|a, b| {
                b.1.overall_reward
                    .total_cmp(&a.1.overall_reward)
                    .then_with(|| a.0.turns.cmp(&b.0.turns))
                    .then_with(|| {
                        (a.0.think_tokens + a.0.answer_tokens)
                            .cmp(&(b.0.think_tokens + b.0.answer_tokens))
                    })
                    .then_with(|| a.0.raw_output.len().cmp(&b.0.raw_output.len()))
            });

            let cap = opts.max_rft_samples_per_task.max(1);
            let mut seen_responses = HashSet::new();
            let mut kept = 0usize;
            for (rollout, report) in passing {
                if kept >= cap {
                    break;
                }
                if !seen_responses.insert(rollout.raw_output.as_str()) {
                    continue;
                }
                let adv = if std > 0.0 {
                    (report.overall_reward - mean) / std
                } else {
                    0.0
                };
                let weight = if is_frontier || rollout.turns > 1 {
                    hard_multiplier
                } else {
                    1.0
                };
                items.push(make_batch_item(task, rollout, report, adv, weight));
                kept += 1;
            }
        } else {
            for (rollout, report) in samples {
                if rollout.raw_output.trim().is_empty() {
                    continue;
                }
                let adv = if std > 0.0 {
                    (report.overall_reward - mean) / std
                } else {
                    0.0
                };
                let weight = if is_frontier || rollout.turns > 1 {
                    hard_multiplier
                } else {
                    1.0
                };
                items.push(make_batch_item(task, rollout, report, adv, weight));
            }
        }
    }

    let fresh_unique_tasks = items
        .iter()
        .map(|i| i.task_id.as_str())
        .collect::<HashSet<_>>()
        .len();

    let mut replay_items: Vec<TrainBatchItem> = Vec::new();
    if algorithm == TrainerAlgorithm::Rft {
        if replay_ratio > 0.0 {
            replay_items.extend(ReplayBuffer::sample_for_batch(
                replay_pool,
                &items,
                replay_ratio,
                seed,
            ));
        }
        items.extend(replay_items.iter().cloned());
        if opts.min_unique_train_tasks > 0 || opts.min_batch_items > 0 {
            let top_up = ReplayBuffer::top_up_for_diversity(
                replay_pool,
                &items,
                opts.min_unique_train_tasks,
                opts.min_batch_items,
                seed,
            );
            items.extend(top_up.iter().cloned());
            replay_items.extend(top_up);
        }
    }

    let replay_added = replay_items.len();
    let replay_unique_tasks = replay_items
        .iter()
        .map(|i| i.task_id.as_str())
        .collect::<HashSet<_>>()
        .len();

    CurationResult {
        batch: TrainBatchV2 {
            version: 2,
            items,
            preferences,
        },
        zero_variance_groups,
        total_rollouts,
        hard_pass_rollouts,
        replay_added,
        fresh_unique_tasks,
        replay_unique_tasks,
    }
}

fn write_atomic_bytes(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    fs::create_dir_all(parent)
        .with_context(|| format!("failed to create parent directory {}", parent.display()))?;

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

    if let Ok(dir) = fs::File::open(parent) {
        let _ = dir.sync_all();
    }
    Ok(())
}

/// Atomically writes a `TrainBatchV2` as pretty-printed JSON.
pub fn write_batch_v2_atomic(batch: &TrainBatchV2, path: &Path) -> Result<()> {
    let mut json =
        serde_json::to_string_pretty(batch).context("failed to serialize TrainBatchV2")?;
    json.push('\n');
    write_atomic_bytes(path, json.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ChatMessage;
    use std::collections::BTreeMap;
    use tempfile::TempDir;

    fn make_task(id: &str) -> Task {
        Task {
            id: id.to_string(),
            domain: Default::default(),
            prompt: format!("prompt {id}"),
            system_prompt: Some("sys".to_string()),
            messages: vec![ChatMessage::new("user", format!("msg {id}"))],
            tools: Vec::new(),
            constraints: Default::default(),
            sandbox: None,
            metadata: serde_json::Value::Null,
        }
    }

    fn make_sample(
        task_id: &str,
        output: &str,
        reward: f64,
        hard_pass: bool,
        mean_logprob: Option<f64>,
    ) -> (Rollout, VerificationReport) {
        (
            Rollout {
                task_id: task_id.to_string(),
                prompt: format!("prompt {task_id}"),
                raw_output: output.to_string(),
                think_text: None,
                answer_text: output.to_string(),
                tool_calls: Vec::new(),
                turns: 1,
                transcript: Vec::new(),
                think_tokens: 0,
                answer_tokens: 1,
                mean_logprob,
                token_ids: Some(vec![1, 2]),
                token_logprobs: mean_logprob.map(|lp| vec![lp, lp]),
            },
            VerificationReport {
                task_id: task_id.to_string(),
                overall_reward: reward,
                hard_pass,
                outcomes: Vec::new(),
                sub_metrics: BTreeMap::new(),
            },
        )
    }

    #[test]
    fn rft_strictly_excludes_failed_items_even_with_variance() {
        let task = make_task("t1");
        let groups = vec![(
            task,
            vec![
                make_sample("t1", "good", 1.0, true, Some(-0.1)),
                make_sample("t1", "bad", 0.2, false, Some(-0.3)),
            ],
        )];
        let res = curate_batch_v2(&groups, TrainerAlgorithm::Rft, &[], 0.0, 42);
        assert_eq!(res.batch.items.len(), 1);
        assert_eq!(res.batch.items[0].response, "good");
        assert!(res.batch.items[0].hard_pass);
        assert_eq!(res.total_rollouts, 2);
        assert_eq!(res.hard_pass_rollouts, 1);
    }

    #[test]
    fn grpo_drops_zero_variance_groups_computes_zscore_and_preserves_none_logprobs() {
        let t_flat = make_task("flat");
        let t_var = make_task("var");
        let groups = vec![
            (
                t_flat,
                vec![
                    make_sample("flat", "a", 0.5, false, None),
                    make_sample("flat", "b", 0.5, false, None),
                ],
            ),
            (
                t_var,
                vec![
                    make_sample("var", "low", 0.0, false, None),
                    make_sample("var", "high", 1.0, true, None),
                ],
            ),
        ];
        let res = curate_batch_v2(&groups, TrainerAlgorithm::Grpo, &[], 0.5, 7);
        assert_eq!(res.zero_variance_groups, 1);
        assert_eq!(res.replay_added, 0);
        assert_eq!(res.batch.items.len(), 2);
        assert!(res
            .batch
            .items
            .iter()
            .all(|i| i.group_id.as_deref() == Some("var")));
        assert!(res.batch.items.iter().all(|i| i.mean_logprob.is_none()));
        assert!((res.batch.items[0].advantage + 1.0).abs() < 1e-9);
        assert!((res.batch.items[1].advantage - 1.0).abs() < 1e-9);
    }

    #[test]
    fn preference_pair_derivation_preserves_system_prompt_and_messages() {
        let task = make_task("pref1");
        let groups = vec![(
            task.clone(),
            vec![
                make_sample("pref1", "winner", 0.9, true, None),
                make_sample("pref1", "loser", 0.1, false, None),
            ],
        )];
        let res = curate_batch_v2(&groups, TrainerAlgorithm::Dpo, &[], 0.0, 1);
        assert_eq!(res.batch.preferences.len(), 1);
        let pair = &res.batch.preferences[0];
        assert_eq!(pair.system_prompt, task.system_prompt);
        assert_eq!(pair.messages, task.messages);
        assert_eq!(pair.chosen, "winner");
        assert_eq!(pair.rejected, "loser");
        assert!((pair.margin - 0.8).abs() < 1e-9);
    }

    #[test]
    fn replay_buffer_dedups_truncates_persists_and_samples_deterministically() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("replay.jsonl");
        let item = |id: &str, resp: &str, reward: f64, hard_pass: bool| TrainBatchItem {
            task_id: id.into(),
            prompt: "p".into(),
            system_prompt: None,
            messages: vec![],
            response: resp.into(),
            reward,
            advantage: 0.0,
            hard_pass,
            mean_logprob: None,
            token_ids: None,
            token_logprobs: None,
            group_id: Some(id.into()),
            weight: 1.0,
        };

        let count = ReplayBuffer::append_passing(
            &path,
            &[
                item("t1", "a", 0.5, true),
                item("t1", "a", 0.9, true),
                item("t2", "b", 0.7, true),
                item("t3", "c", 1.0, false),
                item("t4", "d", 0.3, true),
            ],
            2,
        )
        .unwrap();
        assert_eq!(count, 2);

        let loaded = ReplayBuffer::load(&path).unwrap();
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded[0].task_id, "t1");
        assert!((loaded[0].reward - 0.9).abs() < 1e-9);
        assert_eq!(loaded[1].task_id, "t2");

        let current = vec![item("t1", "a", 0.9, true)];
        let s1 = ReplayBuffer::sample_for_batch(&loaded, &current, 1.0, 99);
        let s2 = ReplayBuffer::sample_for_batch(&loaded, &current, 1.0, 99);
        assert_eq!(s1, s2);
        assert_eq!(s1.len(), 1);
        assert_eq!(s1[0].task_id, "t2");

        let batch_path = dir.path().join("batch_v2.json");
        let batch = TrainBatchV2::default();
        write_batch_v2_atomic(&batch, &batch_path).unwrap();
        assert!(batch_path.exists());
    }

    #[test]
    fn replay_buffer_preserves_task_diversity_on_truncation() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("replay_div.jsonl");
        let item = |id: &str, resp: &str, reward: f64| TrainBatchItem {
            task_id: id.into(),
            prompt: "p".into(),
            system_prompt: None,
            messages: vec![],
            response: resp.into(),
            reward,
            advantage: 0.0,
            hard_pass: true,
            mean_logprob: None,
            token_ids: None,
            token_logprobs: None,
            group_id: Some(id.into()),
            weight: 1.0,
        };

        ReplayBuffer::append_passing(
            &path,
            &[
                item("easy", "a1", 1.0),
                item("easy", "a2", 1.0),
                item("rare", "r1", 0.6),
            ],
            2,
        )
        .unwrap();

        let loaded = ReplayBuffer::load(&path).unwrap();
        let ids: Vec<&str> = loaded.iter().map(|i| i.task_id.as_str()).collect();
        assert_eq!(ids, vec!["easy", "rare"]);
    }

    #[test]
    fn needs_dynamic_resample_across_algorithms() {
        let rep = |reward: f64, hard_pass: bool| VerificationReport {
            task_id: "t".into(),
            overall_reward: reward,
            hard_pass,
            outcomes: vec![],
            sub_metrics: BTreeMap::new(),
        };

        let all_fail_flat = vec![rep(0.2, false), rep(0.2, false)];
        let all_pass_flat = vec![rep(1.0, true), rep(1.0, true)];
        let mixed_var = vec![rep(0.2, false), rep(1.0, true)];

        assert!(needs_dynamic_resample(
            &all_fail_flat,
            TrainerAlgorithm::Rft
        ));
        assert!(!needs_dynamic_resample(
            &all_pass_flat,
            TrainerAlgorithm::Rft
        ));

        assert!(needs_dynamic_resample(
            &all_pass_flat,
            TrainerAlgorithm::Dpo
        ));
        assert!(!needs_dynamic_resample(&mixed_var, TrainerAlgorithm::Dpo));

        assert!(needs_dynamic_resample(
            &all_pass_flat,
            TrainerAlgorithm::Grpo
        ));
        assert!(!needs_dynamic_resample(&mixed_var, TrainerAlgorithm::Grpo));
    }

    #[test]
    fn top_up_for_diversity_prefers_unseen_tasks() {
        let mk = |id: &str, resp: &str| TrainBatchItem {
            task_id: id.into(),
            prompt: format!("p {id}"),
            system_prompt: None,
            messages: vec![],
            response: resp.into(),
            reward: 1.0,
            advantage: 0.0,
            hard_pass: true,
            mean_logprob: None,
            token_ids: None,
            token_logprobs: None,
            group_id: Some(id.into()),
            weight: 1.0,
        };

        let current = vec![mk("t1", "a1")];
        let replay = vec![
            mk("t1", "a2"),
            mk("t1", "a3"),
            mk("t2", "b1"),
            mk("t3", "c1"),
            mk("t2", "b2"),
        ];

        // Need 3 unique tasks and 3 total items: must pick t2 and t3 (not t1 duplicates).
        let topped = ReplayBuffer::top_up_for_diversity(&replay, &current, 3, 3, 7);
        assert_eq!(topped.len(), 2);
        let mut ids: Vec<&str> = topped.iter().map(|i| i.task_id.as_str()).collect();
        ids.sort_unstable();
        assert_eq!(ids, vec!["t2", "t3"]);

        // Default 0/0 thresholds preserve existing behavior verbatim.
        let groups = vec![(
            make_task("t1"),
            vec![make_sample("t1", "a1", 1.0, true, None)],
        )];
        let res = curate_batch_v2_with_options(
            &groups,
            TrainerAlgorithm::Rft,
            &replay,
            0.0,
            7,
            CurationOptions::default(),
        );
        assert_eq!(res.replay_added, 0);
        assert_eq!(res.fresh_unique_tasks, 1);
        assert_eq!(res.replay_unique_tasks, 0);

        let boosted = curate_batch_v2_with_options(
            &groups,
            TrainerAlgorithm::Rft,
            &replay,
            0.0,
            7,
            CurationOptions {
                min_unique_train_tasks: 3,
                min_batch_items: 4,
                ..Default::default()
            },
        );
        assert_eq!(boosted.fresh_unique_tasks, 1);
        assert_eq!(boosted.replay_unique_tasks, 2);
        assert_eq!(boosted.batch.items.len(), 4);
    }

    #[test]
    fn rft_caps_trivial_task_and_upweights_frontier_and_reflected() {
        let mut reflected = make_sample("refl", "rescued", 1.0, true, None);
        reflected.0.turns = 2;

        let mut verbose_high = make_sample("easy", "verbose winning response", 1.0, true, None);
        verbose_high.0.answer_tokens = 20;
        let mut short_high = make_sample("easy", "short", 1.0, true, None);
        short_high.0.answer_tokens = 2;
        let mut short_dup = make_sample("easy", "short", 1.0, true, None);
        short_dup.0.answer_tokens = 2;
        let mid = make_sample("easy", "mid", 0.9, true, None);

        let groups = vec![
            (
                make_task("easy"),
                vec![verbose_high, short_high, short_dup, mid],
            ),
            (
                make_task("frontier"),
                vec![
                    make_sample("frontier", "pass", 1.0, true, None),
                    make_sample("frontier", "fail", 0.0, false, None),
                ],
            ),
            (make_task("refl"), vec![reflected]),
        ];

        let res = curate_batch_v2_with_options(
            &groups,
            TrainerAlgorithm::Rft,
            &[],
            0.0,
            1,
            CurationOptions {
                min_unique_train_tasks: 0,
                min_batch_items: 0,
                max_rft_samples_per_task: 2,
                hard_task_weight_multiplier: 2.5,
            },
        );

        let easy_items: Vec<&TrainBatchItem> = res
            .batch
            .items
            .iter()
            .filter(|i| i.task_id == "easy")
            .collect();
        assert_eq!(easy_items.len(), 2);
        assert_eq!(easy_items[0].response, "short");
        assert_eq!(easy_items[1].response, "verbose winning response");
        assert!(easy_items.iter().all(|i| (i.weight - 1.0).abs() < 1e-12));

        let frontier_item = res
            .batch
            .items
            .iter()
            .find(|i| i.task_id == "frontier")
            .unwrap();
        assert!((frontier_item.weight - 2.5).abs() < 1e-12);

        let refl_item = res
            .batch
            .items
            .iter()
            .find(|i| i.task_id == "refl")
            .unwrap();
        assert!((refl_item.weight - 2.5).abs() < 1e-12);
    }
}
