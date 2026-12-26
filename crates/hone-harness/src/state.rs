use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{ErrorKind, Write};
use std::path::Path;

use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use hone_core::skills::{format_context_block, SkillLibrary};
use hone_core::types::Task;
use serde::{Deserialize, Serialize};
use tempfile::NamedTempFile;

/// Per-tool policy stored inside [`HarnessState`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct ToolPolicy {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_calls: Option<usize>,
    #[serde(default)]
    pub require_validation: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hint: Option<String>,
}

/// Test-time search budget controlled by the harness.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SearchBudget {
    pub max_candidates: usize,
    pub reflection_rounds: usize,
}

impl Default for SearchBudget {
    fn default() -> Self {
        Self {
            max_candidates: 2,
            reflection_rounds: 1,
        }
    }
}

/// Reflection mode stored inside [`HarnessState`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ReflectionStrategy {
    None,
    #[default]
    Linear,
    Contrastive,
}

/// Category of targeted harness mutation proposed by task-level recursion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HarnessEditKind {
    SystemPromptHint,
    AddSkill,
    ToolPolicyHint,
    AdjustSearchBudget,
    AdjustReflection,
}

/// Single proposed edit to a [`HarnessState`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HarnessEdit {
    pub kind: HarnessEditKind,
    pub value: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_tool: Option<String>,
    #[serde(default)]
    pub rationale: String,
}

impl HarnessEdit {
    /// Returns a canonical deduplication key for tallying recurring winning edits.
    pub fn canonical_key(&self) -> String {
        format!(
            "{:?}:{}:{}",
            self.kind,
            self.target_tool.as_deref().unwrap_or(""),
            self.value
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .to_ascii_lowercase()
        )
    }
}

/// Versioned snapshot of the evolving agent harness.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HarnessState {
    pub version: u64,
    pub generation: u64,
    #[serde(default)]
    pub system_prompt_prefix: String,
    #[serde(default)]
    pub active_skill_ids: Vec<String>,
    #[serde(default)]
    pub tool_policies: BTreeMap<String, ToolPolicy>,
    #[serde(default)]
    pub search_budget: SearchBudget,
    #[serde(default)]
    pub reflection_strategy: ReflectionStrategy,
    #[serde(default)]
    pub promoted_lessons: Vec<String>,
    pub updated_at: DateTime<Utc>,
}

impl Default for HarnessState {
    fn default() -> Self {
        Self {
            version: 0,
            generation: 0,
            system_prompt_prefix: String::new(),
            active_skill_ids: Vec::new(),
            tool_policies: BTreeMap::new(),
            search_budget: SearchBudget::default(),
            reflection_strategy: ReflectionStrategy::Linear,
            promoted_lessons: Vec::new(),
            updated_at: Utc::now(),
        }
    }
}

impl HarnessState {
    /// Loads harness state from JSON, returning default v0 state when the file does not exist.
    pub fn load(path: &Path) -> Result<Self> {
        let raw = match fs::read_to_string(path) {
            Ok(c) => c,
            Err(err) if err.kind() == ErrorKind::NotFound => return Ok(Self::default()),
            Err(err) => {
                return Err(err)
                    .with_context(|| format!("failed to read harness state {}", path.display()))
            }
        };
        serde_json::from_str(&raw)
            .with_context(|| format!("failed to parse harness state {}", path.display()))
    }

    /// Writes the harness state atomically as pretty JSON.
    pub fn save_atomic(&self, path: &Path) -> Result<()> {
        let parent = match path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create directory {}", parent.display()))?;

        let mut json = serde_json::to_string_pretty(self)
            .context("failed to serialize harness state to JSON")?;
        json.push('\n');

        let mut tmp = NamedTempFile::new_in(parent)
            .with_context(|| format!("failed to create temp file in {}", parent.display()))?;
        tmp.write_all(json.as_bytes())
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

    /// Writes a snapshot copy of this state to `dest`.
    pub fn snapshot_to(&self, dest: &Path) -> Result<()> {
        self.save_atomic(dest)
    }

    /// Atomically restores `active_path` from a saved `snapshot`.
    pub fn restore_from(snapshot: &Path, active_path: &Path) -> Result<Self> {
        let state = Self::load(snapshot)?;
        state.save_atomic(active_path)?;
        Ok(state)
    }

    /// Returns a new [`HarnessState`] with `edit` applied without mutating `self`.
    pub fn apply_edit(&self, edit: &HarnessEdit) -> Self {
        let mut next = self.clone();
        let value = edit.value.trim();
        if value.is_empty() {
            return next;
        }
        match edit.kind {
            HarnessEditKind::SystemPromptHint => {
                if !next.system_prompt_prefix.contains(value) {
                    if next.system_prompt_prefix.is_empty() {
                        next.system_prompt_prefix = value.to_string();
                    } else {
                        next.system_prompt_prefix.push('\n');
                        next.system_prompt_prefix.push_str(value);
                    }
                }
            }
            HarnessEditKind::AddSkill => {
                if !next.active_skill_ids.iter().any(|id| id == value) {
                    next.active_skill_ids.push(value.to_string());
                }
            }
            HarnessEditKind::ToolPolicyHint => {
                let tool = edit
                    .target_tool
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or("default")
                    .to_string();
                let entry = next.tool_policies.entry(tool).or_default();
                entry.hint = Some(value.to_string());
            }
            HarnessEditKind::AdjustSearchBudget => {
                if let Ok(n) = value.parse::<usize>() {
                    next.search_budget.max_candidates = n.clamp(1, 16);
                }
            }
            HarnessEditKind::AdjustReflection => match value.to_ascii_lowercase().as_str() {
                "none" => next.reflection_strategy = ReflectionStrategy::None,
                "contrastive" => next.reflection_strategy = ReflectionStrategy::Contrastive,
                _ => next.reflection_strategy = ReflectionStrategy::Linear,
            },
        }
        next.updated_at = Utc::now();
        next
    }

    /// Applies this harness state (system prompt prefix, tool hints, and active/retrieved skills)
    /// to a cloned `Task` without altering `prompt` or `messages`.
    pub fn apply_to_task(&self, task: &Task, skills: &SkillLibrary, top_k: usize) -> Task {
        let mut sections = Vec::new();
        if let Some(orig) = task.system_prompt.as_deref().map(str::trim) {
            if !orig.is_empty() {
                sections.push(orig.to_string());
            }
        }
        if !self.system_prompt_prefix.trim().is_empty() {
            sections.push(self.system_prompt_prefix.trim().to_string());
        }

        let mut selected_skills = skills.retrieve(task, top_k);
        for skill_id in &self.active_skill_ids {
            if let Some(skill) = skills.get(skill_id) {
                if !selected_skills.iter().any(|s| s.id == skill.id) {
                    selected_skills.push(skill.clone());
                }
            }
        }
        let skill_block = format_context_block(&selected_skills);
        if !skill_block.is_empty() {
            sections.push(skill_block.trim_end().to_string());
        }

        let mut policy_lines = Vec::new();
        for (tool_name, policy) in &self.tool_policies {
            if let Some(hint) = policy.hint.as_deref().filter(|h| !h.trim().is_empty()) {
                policy_lines.push(format!("- {tool_name}: {}", hint.trim()));
            }
        }
        if !policy_lines.is_empty() {
            sections.push(format!("# Tool Policies\n{}", policy_lines.join("\n")));
        }

        let mut enriched = task.clone();
        if !sections.is_empty() {
            enriched.system_prompt = Some(sections.join("\n\n"));
        }
        enriched
    }
}
