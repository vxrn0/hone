use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{ErrorKind, Write};
use std::path::Path;

use anyhow::{bail, Context, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tempfile::NamedTempFile;

use crate::types::{ChatMessage, PreferencePair, Rollout, Task, VerificationReport};

/// Why a candidate pair was routed to the asynchronous human review queue.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReviewReason {
    TieBreak,
    OpenWorld,
}

/// Labeling decision for a queued review item.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReviewChoice {
    A,
    B,
    Skip,
}

/// Pending ambiguous comparison waiting for asynchronous human review.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReviewQueueItem {
    pub id: String,
    pub generation: u64,
    pub task_id: String,
    pub prompt: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt: Option<String>,
    #[serde(default)]
    pub messages: Vec<ChatMessage>,
    pub candidate_a: String,
    pub candidate_b: String,
    pub reward_a: f64,
    pub reward_b: f64,
    pub reason: ReviewReason,
    pub created_at: DateTime<Utc>,
}

/// Resolved preference pair written by `hone review` and periodically mixed into training batches.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResolvedPreference {
    pub review_id: String,
    pub preference: PreferencePair,
    pub labeler: String,
    pub resolved_at: DateTime<Utc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub consumed_generation: Option<u64>,
}

const MIN_JACCARD_DISTANCE: f64 = 0.15;

fn normalize_ws(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn token_set(text: &str) -> HashSet<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .map(|t| t.to_ascii_lowercase())
        .collect()
}

fn jaccard_distance(a: &str, b: &str) -> f64 {
    let ta = token_set(a);
    let tb = token_set(b);
    if ta.len() < 4 && tb.len() < 4 {
        return if normalize_ws(a) == normalize_ws(b) {
            0.0
        } else {
            1.0
        };
    }
    let union = ta.union(&tb).count() as f64;
    if union == 0.0 {
        return 0.0;
    }
    let inter = ta.intersection(&tb).count() as f64;
    1.0 - (inter / union)
}

fn deterministic_review_id(task_id: &str, a: &str, b: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(task_id.as_bytes());
    hasher.update([0u8]);
    hasher.update(a.as_bytes());
    hasher.update([0u8]);
    hasher.update(b.as_bytes());
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(12);
    for byte in &digest[..6] {
        use std::fmt::Write as _;
        let _ = write!(hex, "{byte:02x}");
    }
    format!("rev_{hex}")
}

/// Extracts high-signal ambiguous pairs from rollout groups without blocking the RSI loop.
/// Captures either passing tie-breaks within `ambiguity_margin_max` or open-world groups
/// that have no verifier outcomes.
pub fn extract_ambiguous_pairs(
    groups: &[(Task, Vec<(Rollout, VerificationReport)>)],
    generation: u64,
    ambiguity_margin_max: f64,
) -> Vec<ReviewQueueItem> {
    let now = Utc::now();
    let mut items = Vec::new();

    for (task, samples) in groups {
        if samples.len() < 2 {
            continue;
        }
        let mut best: Option<(f64, ReviewQueueItem)> = None;
        for i in 0..samples.len() {
            for j in (i + 1)..samples.len() {
                let (ra, repa) = &samples[i];
                let (rb, repb) = &samples[j];
                let na = normalize_ws(&ra.raw_output);
                let nb = normalize_ws(&rb.raw_output);
                if na.is_empty() || nb.is_empty() || na == nb {
                    continue;
                }

                let is_open_world = repa.outcomes.is_empty() && repb.outcomes.is_empty();
                let is_tie_break = repa.hard_pass
                    && repb.hard_pass
                    && (repa.overall_reward - repb.overall_reward).abs()
                        <= ambiguity_margin_max + 1e-9;

                let reason = if is_open_world {
                    ReviewReason::OpenWorld
                } else if is_tie_break {
                    ReviewReason::TieBreak
                } else {
                    continue;
                };

                let dist = jaccard_distance(&ra.raw_output, &rb.raw_output);
                if dist < MIN_JACCARD_DISTANCE {
                    continue;
                }

                let replace = best
                    .as_ref()
                    .is_none_or(|(prev_dist, _)| dist > *prev_dist + 1e-9);
                if replace {
                    best = Some((
                        dist,
                        ReviewQueueItem {
                            id: deterministic_review_id(&task.id, &ra.raw_output, &rb.raw_output),
                            generation,
                            task_id: task.id.clone(),
                            prompt: task.prompt.clone(),
                            system_prompt: task.system_prompt.clone(),
                            messages: task.messages.clone(),
                            candidate_a: ra.raw_output.clone(),
                            candidate_b: rb.raw_output.clone(),
                            reward_a: repa.overall_reward,
                            reward_b: repb.overall_reward,
                            reason,
                            created_at: now,
                        },
                    ));
                }
            }
        }
        if let Some((_, item)) = best {
            items.push(item);
        }
    }

    items
}

/// Manages pending human-review pairs in `review_queue.jsonl`.
pub struct ReviewQueue;

impl ReviewQueue {
    /// Loads all pending review items from a JSONL file, returning empty when absent.
    pub fn load(path: &Path) -> Result<Vec<ReviewQueueItem>> {
        let content = match fs::read_to_string(path) {
            Ok(c) => c,
            Err(err) if err.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
            Err(err) => {
                return Err(err)
                    .with_context(|| format!("failed to read review queue {}", path.display()))
            }
        };
        let mut items = Vec::new();
        for (idx, line) in content.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let item: ReviewQueueItem = serde_json::from_str(trimmed).with_context(|| {
                format!(
                    "failed to parse review queue item at {} line {}",
                    path.display(),
                    idx + 1
                )
            })?;
            items.push(item);
        }
        Ok(items)
    }

    /// Writes pending review items atomically to a JSONL file.
    pub fn save_atomic(path: &Path, items: &[ReviewQueueItem]) -> Result<()> {
        let mut payload = String::new();
        for item in items {
            let line = serde_json::to_string(item).context("failed to serialize review item")?;
            payload.push_str(&line);
            payload.push('\n');
        }
        write_atomic_bytes(path, payload.as_bytes())
    }

    /// Appends new deduplicated items to `path`, keeping at most `max_items` newest entries.
    pub fn enqueue_atomic(
        path: &Path,
        new_items: &[ReviewQueueItem],
        max_items: usize,
    ) -> Result<usize> {
        if new_items.is_empty() {
            return Ok(0);
        }
        let mut items = Self::load(path)?;
        let mut seen: HashSet<(String, String, String)> = items
            .iter()
            .map(|i| {
                (
                    i.task_id.clone(),
                    i.candidate_a.clone(),
                    i.candidate_b.clone(),
                )
            })
            .collect();

        let mut added = 0usize;
        for item in new_items {
            let key = (
                item.task_id.clone(),
                item.candidate_a.clone(),
                item.candidate_b.clone(),
            );
            let rev_key = (
                item.task_id.clone(),
                item.candidate_b.clone(),
                item.candidate_a.clone(),
            );
            if seen.contains(&key) || seen.contains(&rev_key) {
                continue;
            }
            seen.insert(key);
            items.push(item.clone());
            added += 1;
        }

        if added > 0 {
            if items.len() > max_items {
                let drop_n = items.len() - max_items;
                items.drain(0..drop_n);
            }
            Self::save_atomic(path, &items)?;
        }
        Ok(added)
    }

    /// Removes `id` from `queue_path`, and for `A`/`B` records a [`ResolvedPreference`] in `resolved_path`.
    pub fn resolve_item(
        queue_path: &Path,
        resolved_path: &Path,
        id: &str,
        choice: ReviewChoice,
        labeler: &str,
    ) -> Result<Option<ResolvedPreference>> {
        let mut queue = Self::load(queue_path)?;
        let Some(pos) = queue.iter().position(|item| item.id == id) else {
            bail!("review item '{id}' not found in {}", queue_path.display());
        };
        let item = queue.remove(pos);
        Self::save_atomic(queue_path, &queue)?;

        let (chosen, rejected, chosen_reward, rejected_reward) = match choice {
            ReviewChoice::A => (
                item.candidate_a,
                item.candidate_b,
                item.reward_a,
                item.reward_b,
            ),
            ReviewChoice::B => (
                item.candidate_b,
                item.candidate_a,
                item.reward_b,
                item.reward_a,
            ),
            ReviewChoice::Skip => return Ok(None),
        };

        let resolved = ResolvedPreference {
            review_id: item.id,
            preference: PreferencePair {
                task_id: item.task_id,
                prompt: item.prompt,
                system_prompt: item.system_prompt,
                messages: item.messages,
                chosen,
                rejected,
                chosen_reward,
                rejected_reward,
                // Human preference carries a positive tie-breaking margin even when verifier scores tie.
                margin: (chosen_reward - rejected_reward).abs().max(0.1),
            },
            labeler: labeler.to_string(),
            resolved_at: Utc::now(),
            consumed_generation: None,
        };

        let mut store = PreferenceStore::load(resolved_path)?;
        store.push(resolved.clone());
        PreferenceStore::save_atomic(resolved_path, &store)?;
        Ok(Some(resolved))
    }
}

/// Manages resolved human preference pairs in `review_preferences.jsonl`.
pub struct PreferenceStore;

impl PreferenceStore {
    pub fn load(path: &Path) -> Result<Vec<ResolvedPreference>> {
        let content = match fs::read_to_string(path) {
            Ok(c) => c,
            Err(err) if err.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
            Err(err) => {
                return Err(err).with_context(|| {
                    format!("failed to read preferences store {}", path.display())
                })
            }
        };
        let mut items = Vec::new();
        for (idx, line) in content.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let pref: ResolvedPreference = serde_json::from_str(trimmed).with_context(|| {
                format!(
                    "failed to parse resolved preference at {} line {}",
                    path.display(),
                    idx + 1
                )
            })?;
            items.push(pref);
        }
        Ok(items)
    }

    pub fn save_atomic(path: &Path, items: &[ResolvedPreference]) -> Result<()> {
        let mut payload = String::new();
        for item in items {
            let line =
                serde_json::to_string(item).context("failed to serialize resolved preference")?;
            payload.push_str(&line);
            payload.push('\n');
        }
        write_atomic_bytes(path, payload.as_bytes())
    }

    /// Returns `(review_ids, PreferencePair)` for all preferences not yet consumed by an accepted generation.
    pub fn unconsumed_preferences(
        items: &[ResolvedPreference],
    ) -> (Vec<String>, Vec<PreferencePair>) {
        let mut ids = Vec::new();
        let mut pairs = Vec::new();
        for item in items {
            if item.consumed_generation.is_none() {
                ids.push(item.review_id.clone());
                pairs.push(item.preference.clone());
            }
        }
        (ids, pairs)
    }

    /// Marks the given `review_ids` as consumed at `generation`.
    pub fn mark_consumed(path: &Path, review_ids: &[String], generation: u64) -> Result<usize> {
        if review_ids.is_empty() {
            return Ok(0);
        }
        let ids: HashSet<&str> = review_ids.iter().map(String::as_str).collect();
        let mut items = Self::load(path)?;
        let mut marked = 0usize;
        for item in &mut items {
            if item.consumed_generation.is_none() && ids.contains(item.review_id.as_str()) {
                item.consumed_generation = Some(generation);
                marked += 1;
            }
        }
        if marked > 0 {
            Self::save_atomic(path, &items)?;
        }
        Ok(marked)
    }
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
    use crate::types::VerifierOutcome;
    use tempfile::TempDir;

    fn sample_rollout(task_id: &str, out: &str) -> Rollout {
        Rollout {
            task_id: task_id.to_string(),
            prompt: "p".to_string(),
            raw_output: out.to_string(),
            think_text: None,
            answer_text: out.to_string(),
            tool_calls: Vec::new(),
            turns: 1,
            transcript: Vec::new(),
            think_tokens: 0,
            answer_tokens: 1,
            mean_logprob: None,
            token_ids: None,
            token_logprobs: None,
        }
    }

    fn sample_task(id: &str) -> Task {
        Task {
            id: id.to_string(),
            domain: Default::default(),
            prompt: "Summarize this".to_string(),
            system_prompt: None,
            messages: Vec::new(),
            tools: Vec::new(),
            constraints: Default::default(),
            sandbox: None,
            metadata: serde_json::Value::Null,
        }
    }

    #[test]
    fn extracts_tie_breaks_and_open_world_pairs() {
        let outcome = VerifierOutcome {
            name: "strict_if".into(),
            score: 1.0,
            penalty: 0.0,
            passed: true,
            weight: 1.0,
            details: String::new(),
            metrics: BTreeMap::new(),
        };
        let tie_group = (
            sample_task("t_tie"),
            vec![
                (
                    sample_rollout("t_tie", "first valid answer"),
                    VerificationReport {
                        task_id: "t_tie".into(),
                        overall_reward: 0.90,
                        hard_pass: true,
                        outcomes: vec![outcome.clone()],
                        sub_metrics: BTreeMap::new(),
                    },
                ),
                (
                    sample_rollout("t_tie", "second distinct answer"),
                    VerificationReport {
                        task_id: "t_tie".into(),
                        overall_reward: 0.92,
                        hard_pass: true,
                        outcomes: vec![outcome],
                        sub_metrics: BTreeMap::new(),
                    },
                ),
            ],
        );
        let open_group = (
            sample_task("t_open"),
            vec![
                (
                    sample_rollout("t_open", "draft one"),
                    VerificationReport {
                        task_id: "t_open".into(),
                        overall_reward: 0.0,
                        hard_pass: false,
                        outcomes: Vec::new(),
                        sub_metrics: BTreeMap::new(),
                    },
                ),
                (
                    sample_rollout("t_open", "draft two"),
                    VerificationReport {
                        task_id: "t_open".into(),
                        overall_reward: 0.0,
                        hard_pass: false,
                        outcomes: Vec::new(),
                        sub_metrics: BTreeMap::new(),
                    },
                ),
            ],
        );

        let extracted = extract_ambiguous_pairs(&[tie_group, open_group], 1, 0.05);
        assert_eq!(extracted.len(), 2);
        assert_eq!(extracted[0].reason, ReviewReason::TieBreak);
        assert_eq!(extracted[1].reason, ReviewReason::OpenWorld);
    }

    #[test]
    fn filters_near_identical_twins_and_picks_most_divergent_pair() {
        let rep = VerificationReport {
            task_id: "t_div".into(),
            overall_reward: 1.0,
            hard_pass: true,
            outcomes: vec![VerifierOutcome {
                name: "strict_if".into(),
                score: 1.0,
                penalty: 0.0,
                passed: true,
                weight: 1.0,
                details: String::new(),
                metrics: BTreeMap::new(),
            }],
            sub_metrics: BTreeMap::new(),
        };
        let twin_only = (
            sample_task("t_twin"),
            vec![
                (
                    sample_rollout("t_twin", "the quick brown fox jumps over the lazy dog."),
                    rep.clone(),
                ),
                (
                    sample_rollout("t_twin", "the quick brown fox jumps over the lazy dog!"),
                    rep.clone(),
                ),
            ],
        );
        assert!(extract_ambiguous_pairs(&[twin_only], 1, 0.05).is_empty());

        let divergent = (
            sample_task("t_div"),
            vec![
                (
                    sample_rollout("t_div", "alpha beta gamma delta epsilon"),
                    rep.clone(),
                ),
                (
                    sample_rollout("t_div", "alpha beta gamma delta epsilon!"),
                    rep.clone(),
                ),
                (
                    sample_rollout("t_div", "completely distinct concise summary response"),
                    rep,
                ),
            ],
        );
        let picked = extract_ambiguous_pairs(&[divergent], 1, 0.05);
        assert_eq!(picked.len(), 1);
        assert!(picked[0].candidate_b.contains("completely distinct"));
    }

    #[test]
    fn enqueue_dedups_resolves_and_marks_consumed() {
        let dir = TempDir::new().unwrap();
        let q_path = dir.path().join("review_queue.jsonl");
        let r_path = dir.path().join("review_preferences.jsonl");

        let item = ReviewQueueItem {
            id: "rev_1".into(),
            generation: 1,
            task_id: "t1".into(),
            prompt: "Compare".into(),
            system_prompt: None,
            messages: Vec::new(),
            candidate_a: "ans A".into(),
            candidate_b: "ans B".into(),
            reward_a: 1.0,
            reward_b: 1.0,
            reason: ReviewReason::TieBreak,
            created_at: Utc::now(),
        };
        assert_eq!(
            ReviewQueue::enqueue_atomic(&q_path, std::slice::from_ref(&item), 10).unwrap(),
            1
        );
        assert_eq!(
            ReviewQueue::enqueue_atomic(&q_path, &[item], 10).unwrap(),
            0
        );

        let resolved =
            ReviewQueue::resolve_item(&q_path, &r_path, "rev_1", ReviewChoice::B, "alice")
                .unwrap()
                .unwrap();
        assert_eq!(resolved.preference.chosen, "ans B");
        assert_eq!(resolved.preference.rejected, "ans A");
        assert!(resolved.preference.margin >= 0.1);
        assert!(ReviewQueue::load(&q_path).unwrap().is_empty());

        let store = PreferenceStore::load(&r_path).unwrap();
        let (ids, pairs) = PreferenceStore::unconsumed_preferences(&store);
        assert_eq!(ids, vec!["rev_1"]);
        assert_eq!(pairs.len(), 1);

        assert_eq!(PreferenceStore::mark_consumed(&r_path, &ids, 3).unwrap(), 1);
        let store_after = PreferenceStore::load(&r_path).unwrap();
        let (ids_after, _) = PreferenceStore::unconsumed_preferences(&store_after);
        assert!(ids_after.is_empty());
    }
}
