use std::fs::{self, OpenOptions};
use std::io::{ErrorKind, Write};
use std::path::PathBuf;

use anyhow::{bail, Context, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use tempfile::NamedTempFile;

use crate::types::AggregatedMetrics;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GenerationStatus {
    Accepted,
    RolledBack,
    Failed,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LedgerEntry {
    pub generation: u64,
    pub parent_generation: Option<u64>,
    pub status: GenerationStatus,
    pub adapter_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub harness_state_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skills_snapshot_path: Option<PathBuf>,
    pub config_hash: String,
    pub metrics: AggregatedMetrics,
    pub notes: String,
    pub timestamp: DateTime<Utc>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActiveState {
    pub generation: u64,
    pub adapter_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub harness_state_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skills_snapshot_path: Option<PathBuf>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone)]
pub struct GenerationLedger {
    root: PathBuf,
}

impl GenerationLedger {
    /// Opens a generation ledger rooted at `root`, creating the directory if missing.
    pub fn open(root: impl Into<PathBuf>) -> Result<Self> {
        let root = root.into();
        fs::create_dir_all(&root)
            .with_context(|| format!("failed to create ledger directory {}", root.display()))?;
        Ok(Self { root })
    }

    pub fn ledger_path(&self) -> PathBuf {
        self.root.join("ledger.jsonl")
    }

    pub fn active_path(&self) -> PathBuf {
        self.root.join("active.toml")
    }

    /// Reads all entries from `ledger.jsonl`, skipping blank lines.
    pub fn read_entries(&self) -> Result<Vec<LedgerEntry>> {
        let path = self.ledger_path();
        let content = match fs::read_to_string(&path) {
            Ok(c) => c,
            Err(err) if err.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
            Err(err) => {
                return Err(err)
                    .with_context(|| format!("failed to read ledger file {}", path.display()))
            }
        };

        let mut entries = Vec::new();
        for (idx, line) in content.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let entry: LedgerEntry = serde_json::from_str(trimmed).with_context(|| {
                format!(
                    "failed to parse ledger entry at {} line {}",
                    path.display(),
                    idx + 1
                )
            })?;
            entries.push(entry);
        }
        Ok(entries)
    }

    /// Returns `max(generation) + 1`, or `1` if the ledger is empty.
    pub fn next_generation_id(&self) -> Result<u64> {
        let entries = self.read_entries()?;
        Ok(entries
            .iter()
            .map(|e| e.generation)
            .max()
            .map_or(1, |max_id| max_id + 1))
    }

    /// Reads the current active state from `active.toml`, or `None` if absent.
    pub fn read_active(&self) -> Result<Option<ActiveState>> {
        let path = self.active_path();
        let content = match fs::read_to_string(&path) {
            Ok(c) => c,
            Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
            Err(err) => {
                return Err(err)
                    .with_context(|| format!("failed to read active pointer {}", path.display()))
            }
        };
        let state: ActiveState = toml::from_str(&content)
            .with_context(|| format!("failed to parse active pointer {}", path.display()))?;
        Ok(Some(state))
    }

    /// Appends a generation entry and advances the active pointer if accepted.
    pub fn record_generation(&self, entry: &LedgerEntry) -> Result<()> {
        self.append_entry(entry)?;
        if entry.status == GenerationStatus::Accepted {
            let state = ActiveState {
                generation: entry.generation,
                adapter_path: entry.adapter_path.clone(),
                harness_state_path: entry.harness_state_path.clone(),
                skills_snapshot_path: entry.skills_snapshot_path.clone(),
                updated_at: entry.timestamp,
            };
            self.write_active_atomic(&state)?;
        }
        Ok(())
    }

    /// Rolls the active pointer back to an earlier accepted generation and records a `RolledBack` entry.
    pub fn rollback(
        &self,
        target_generation: u64,
        reason: impl Into<String>,
    ) -> Result<ActiveState> {
        let entries = self.read_entries()?;
        let target = entries
            .iter()
            .rev()
            .find(|e| e.generation == target_generation && e.status == GenerationStatus::Accepted)
            .cloned();

        let Some(target) = target else {
            bail!("no accepted ledger entry found for generation {target_generation}");
        };

        let prev_active = self.read_active()?;
        let now = Utc::now();
        let new_state = ActiveState {
            generation: target_generation,
            adapter_path: target.adapter_path.clone(),
            harness_state_path: target.harness_state_path.clone(),
            skills_snapshot_path: target.skills_snapshot_path.clone(),
            updated_at: now,
        };
        self.write_active_atomic(&new_state)?;

        let rollback_entry = LedgerEntry {
            generation: target_generation,
            parent_generation: prev_active.map(|a| a.generation),
            status: GenerationStatus::RolledBack,
            adapter_path: target.adapter_path,
            harness_state_path: target.harness_state_path,
            skills_snapshot_path: target.skills_snapshot_path,
            config_hash: target.config_hash,
            metrics: target.metrics,
            notes: reason.into(),
            timestamp: now,
        };
        self.append_entry(&rollback_entry)?;

        Ok(new_state)
    }

    fn append_entry(&self, entry: &LedgerEntry) -> Result<()> {
        let path = self.ledger_path();
        let mut line = serde_json::to_string(entry).context("failed to serialize ledger entry")?;
        line.push('\n');

        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .with_context(|| format!("failed to open ledger file {}", path.display()))?;
        file.write_all(line.as_bytes())
            .with_context(|| format!("failed to write ledger entry to {}", path.display()))?;
        file.sync_all()
            .with_context(|| format!("failed to sync ledger file {}", path.display()))?;
        Ok(())
    }

    fn write_active_atomic(&self, state: &ActiveState) -> Result<()> {
        let content =
            toml::to_string_pretty(state).context("failed to serialize active state to TOML")?;
        let mut tmp = NamedTempFile::new_in(&self.root).with_context(|| {
            format!(
                "failed to create temp active file in {}",
                self.root.display()
            )
        })?;
        tmp.write_all(content.as_bytes())
            .context("failed to write temp active state")?;
        tmp.as_file()
            .sync_all()
            .context("failed to sync temp active state")?;
        tmp.persist(self.active_path()).map_err(|e| {
            anyhow::anyhow!(
                "failed to persist active pointer to {}: {}",
                self.active_path().display(),
                e.error
            )
        })?;
        if let Ok(dir) = fs::File::open(&self.root) {
            let _ = dir.sync_all();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn sample_entry(
        generation: u64,
        parent: Option<u64>,
        status: GenerationStatus,
        adapter: Option<&str>,
    ) -> LedgerEntry {
        LedgerEntry {
            generation,
            parent_generation: parent,
            status,
            adapter_path: adapter.map(PathBuf::from),
            harness_state_path: None,
            skills_snapshot_path: None,
            config_hash: format!("hash-{generation}"),
            metrics: AggregatedMetrics::default(),
            notes: format!("gen {generation}"),
            timestamp: Utc::now(),
        }
    }

    #[test]
    fn record_accepted_advances_active_and_failed_does_not() {
        let dir = TempDir::new().unwrap();
        let ledger = GenerationLedger::open(dir.path()).unwrap();
        assert_eq!(ledger.next_generation_id().unwrap(), 1);
        assert_eq!(ledger.read_active().unwrap(), None);

        let g1 = sample_entry(1, None, GenerationStatus::Accepted, Some("adapters/g1"));
        ledger.record_generation(&g1).unwrap();
        let active = ledger.read_active().unwrap().unwrap();
        assert_eq!(active.generation, 1);
        assert_eq!(active.adapter_path, Some(PathBuf::from("adapters/g1")));

        let g2 = sample_entry(2, Some(1), GenerationStatus::Failed, Some("adapters/g2"));
        ledger.record_generation(&g2).unwrap();
        assert_eq!(ledger.read_active().unwrap().unwrap().generation, 1);
        assert_eq!(ledger.next_generation_id().unwrap(), 3);
    }

    #[test]
    fn rollback_reverts_active_and_appends_entry() {
        let dir = TempDir::new().unwrap();
        let ledger = GenerationLedger::open(dir.path()).unwrap();

        ledger
            .record_generation(&sample_entry(
                1,
                None,
                GenerationStatus::Accepted,
                Some("adapters/g1"),
            ))
            .unwrap();
        ledger
            .record_generation(&sample_entry(
                2,
                Some(1),
                GenerationStatus::Accepted,
                Some("adapters/g2"),
            ))
            .unwrap();

        let state = ledger.rollback(1, "regression on eval").unwrap();
        assert_eq!(state.generation, 1);
        assert_eq!(state.adapter_path, Some(PathBuf::from("adapters/g1")));
        assert_eq!(ledger.read_active().unwrap().unwrap(), state);

        let entries = ledger.read_entries().unwrap();
        assert_eq!(entries.len(), 3);
        let last = &entries[2];
        assert_eq!(last.generation, 1);
        assert_eq!(last.parent_generation, Some(2));
        assert_eq!(last.status, GenerationStatus::RolledBack);
        assert_eq!(last.notes, "regression on eval");
    }

    #[test]
    fn rollback_to_missing_or_failed_generation_fails() {
        let dir = TempDir::new().unwrap();
        let ledger = GenerationLedger::open(dir.path()).unwrap();
        ledger
            .record_generation(&sample_entry(1, None, GenerationStatus::Failed, None))
            .unwrap();

        assert!(ledger.rollback(1, "not accepted").is_err());
        assert!(ledger.rollback(99, "missing").is_err());
    }

    #[test]
    fn legacy_v01_ledger_loads_and_rollback_preserves_snapshots() {
        let dir = TempDir::new().unwrap();
        let ledger = GenerationLedger::open(dir.path()).unwrap();

        // Legacy v0.1 TOML without harness/skills snapshot fields must still parse.
        let legacy_toml = "generation = 0\nupdated_at = \"2026-01-01T00:00:00Z\"\n";
        fs::write(ledger.active_path(), legacy_toml).unwrap();
        let parsed = ledger.read_active().unwrap().unwrap();
        assert_eq!(parsed.generation, 0);
        assert_eq!(parsed.harness_state_path, None);
        assert_eq!(parsed.skills_snapshot_path, None);

        let mut g1 = sample_entry(1, Some(0), GenerationStatus::Accepted, Some("adapters/g1"));
        g1.harness_state_path = Some(PathBuf::from("gen_1/harness_state.json"));
        g1.skills_snapshot_path = Some(PathBuf::from("gen_1/skills_snapshot.jsonl"));
        ledger.record_generation(&g1).unwrap();

        let mut g2 = sample_entry(2, Some(1), GenerationStatus::Accepted, Some("adapters/g2"));
        g2.harness_state_path = Some(PathBuf::from("gen_2/harness_state.json"));
        g2.skills_snapshot_path = Some(PathBuf::from("gen_2/skills_snapshot.jsonl"));
        ledger.record_generation(&g2).unwrap();

        let rolled = ledger.rollback(1, "harness regression").unwrap();
        assert_eq!(
            rolled.harness_state_path,
            Some(PathBuf::from("gen_1/harness_state.json"))
        );
        assert_eq!(
            rolled.skills_snapshot_path,
            Some(PathBuf::from("gen_1/skills_snapshot.jsonl"))
        );
    }
}
