use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{ErrorKind, Write};
use std::path::Path;
use std::sync::Mutex;

use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use hone_core::inference::ToolExecutor;
use hone_core::skills::{format_context_block, SkillLibrary};
use hone_core::types::{Task, ToolCallRecord, ToolDefinition};
use serde::{Deserialize, Serialize};
use tempfile::NamedTempFile;

pub const MAX_PREFIX_LINES: usize = 6;
pub const MAX_PREFIX_CHARS: usize = 1200;
pub const MAX_PROMOTED_LESSONS: usize = 32;

/// Tool executor wrapper that enforces [`ToolPolicy`] call caps and required-argument validation.
pub struct PolicyToolExecutor<'a> {
    inner: &'a dyn ToolExecutor,
    policies: &'a BTreeMap<String, ToolPolicy>,
    call_counts: Mutex<BTreeMap<String, usize>>,
}

impl<'a> PolicyToolExecutor<'a> {
    pub fn new(inner: &'a dyn ToolExecutor, policies: &'a BTreeMap<String, ToolPolicy>) -> Self {
        Self {
            inner,
            policies,
            call_counts: Mutex::new(BTreeMap::new()),
        }
    }

    pub fn total_calls(&self) -> usize {
        self.call_counts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .sum()
    }
}

impl ToolExecutor for PolicyToolExecutor<'_> {
    fn execute(&self, def: Option<&ToolDefinition>, call: &ToolCallRecord) -> Result<String> {
        let policy = self
            .policies
            .get(&call.name)
            .or_else(|| self.policies.get("default"));

        if let Some(policy) = policy {
            if let Some(max_calls) = policy.max_calls {
                let count = self
                    .call_counts
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get(&call.name)
                    .copied()
                    .unwrap_or(0);
                if count >= max_calls {
                    return Ok(serde_json::json!({
                        "error": format!(
                            "tool '{}' call budget exceeded (max_calls={max_calls})",
                            call.name
                        )
                    })
                    .to_string());
                }
            }

            if policy.require_validation {
                let parsed = serde_json::from_str::<serde_json::Value>(&call.arguments);
                let Ok(val) = parsed else {
                    return Ok(serde_json::json!({
                        "error": format!(
                            "tool '{}' arguments must be valid JSON object",
                            call.name
                        )
                    })
                    .to_string());
                };
                let Some(obj) = val.as_object() else {
                    return Ok(serde_json::json!({
                        "error": format!(
                            "tool '{}' arguments must be a JSON object",
                            call.name
                        )
                    })
                    .to_string());
                };
                if let Some(required) = def
                    .and_then(|d| d.parameters.as_object())
                    .and_then(|p| p.get("required"))
                    .and_then(|r| r.as_array())
                {
                    for key in required.iter().filter_map(|v| v.as_str()) {
                        if !obj.get(key).is_some_and(|v| !v.is_null()) {
                            return Ok(serde_json::json!({
                                "error": format!(
                                    "tool '{}' missing required argument '{key}'",
                                    call.name
                                )
                            })
                            .to_string());
                        }
                    }
                }
            }
        }

        {
            let mut counts = self.call_counts.lock().unwrap_or_else(|e| e.into_inner());
            *counts.entry(call.name.clone()).or_insert(0) += 1;
        }
        self.inner.execute(def, call)
    }
}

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
        let norm_val = normalize_dedup_text(value);
        let mut changed = false;
        match edit.kind {
            HarnessEditKind::SystemPromptHint => {
                let mut lines: Vec<&str> = next
                    .system_prompt_prefix
                    .lines()
                    .map(str::trim)
                    .filter(|l| !l.is_empty())
                    .collect();
                let already_present = lines.iter().any(|l| normalize_dedup_text(l) == norm_val)
                    || normalize_dedup_text(&next.system_prompt_prefix).contains(&norm_val);
                if !already_present {
                    lines.push(value);
                    while lines.len() > MAX_PREFIX_LINES
                        || lines.join("\n").len() > MAX_PREFIX_CHARS
                    {
                        if lines.len() <= 1 {
                            break;
                        }
                        lines.remove(0);
                    }
                    let joined = lines.join("\n");
                    next.system_prompt_prefix = joined.chars().take(MAX_PREFIX_CHARS).collect();
                    changed = true;
                }
            }
            HarnessEditKind::AddSkill => {
                if !next
                    .active_skill_ids
                    .iter()
                    .any(|id| normalize_dedup_text(id) == norm_val)
                {
                    next.active_skill_ids.push(value.to_string());
                    changed = true;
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
                let same = entry
                    .hint
                    .as_deref()
                    .is_some_and(|h| normalize_dedup_text(h) == norm_val);
                if !same {
                    entry.hint = Some(value.to_string());
                    changed = true;
                }
            }
            HarnessEditKind::AdjustSearchBudget => {
                if let Ok(n) = value.parse::<usize>() {
                    let clamped = n.clamp(1, 16);
                    if next.search_budget.max_candidates != clamped {
                        next.search_budget.max_candidates = clamped;
                        changed = true;
                    }
                }
            }
            HarnessEditKind::AdjustReflection => {
                let strat = match value.to_ascii_lowercase().as_str() {
                    "none" => ReflectionStrategy::None,
                    "contrastive" => ReflectionStrategy::Contrastive,
                    _ => ReflectionStrategy::Linear,
                };
                if next.reflection_strategy != strat {
                    next.reflection_strategy = strat;
                    changed = true;
                }
            }
        }
        if changed {
            next.updated_at = Utc::now();
        }
        next
    }

    /// Compares effective harness configuration ignoring metadata fields (`version`, `generation`,
    /// `updated_at`, and `promoted_lessons`).
    pub fn content_eq(&self, other: &Self) -> bool {
        self.system_prompt_prefix == other.system_prompt_prefix
            && self.active_skill_ids == other.active_skill_ids
            && self.tool_policies == other.tool_policies
            && self.search_budget == other.search_budget
            && self.reflection_strategy == other.reflection_strategy
    }

    /// Appends `lesson` to `promoted_lessons` only if no existing entry has the same normalized payload.
    pub fn push_lesson_dedup(&mut self, lesson: String) -> bool {
        let key = lesson_dedup_key(&lesson);
        if self
            .promoted_lessons
            .iter()
            .any(|existing| lesson_dedup_key(existing) == key)
        {
            return false;
        }
        self.promoted_lessons.push(lesson);
        true
    }

    /// Applies this harness state to a cloned `Task` without altering `prompt` or `messages`.
    pub fn apply_to_task(&self, task: &Task, skills: &SkillLibrary, top_k: usize) -> Task {
        self.apply_to_task_with_skill_ids(task, skills, top_k).0
    }

    /// Applies this harness state and returns `(enriched_task, injected_skill_ids)` so callers
    /// can update `SkillLibrary::record_usage`.
    pub fn apply_to_task_with_skill_ids(
        &self,
        task: &Task,
        skills: &SkillLibrary,
        top_k: usize,
    ) -> (Task, Vec<String>) {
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
        let used_skill_ids: Vec<String> = selected_skills.iter().map(|s| s.id.clone()).collect();
        let skill_block = format_context_block(&selected_skills);
        if !skill_block.is_empty() {
            sections.push(skill_block.trim_end().to_string());
        }

        let mut policy_lines = Vec::new();
        for (tool_name, policy) in &self.tool_policies {
            let mut parts = Vec::new();
            if let Some(max) = policy.max_calls {
                parts.push(format!("max_calls={max}"));
            }
            if policy.require_validation {
                parts.push("validate JSON arguments".to_string());
            }
            if let Some(hint) = policy.hint.as_deref().filter(|h| !h.trim().is_empty()) {
                parts.push(hint.trim().to_string());
            }
            if !parts.is_empty() {
                policy_lines.push(format!("- {tool_name}: {}", parts.join("; ")));
            }
        }
        if !policy_lines.is_empty() {
            sections.push(format!("# Tool Policies\n{}", policy_lines.join("\n")));
        }

        let mut enriched = task.clone();
        if !sections.is_empty() {
            enriched.system_prompt = Some(sections.join("\n\n"));
        }
        (enriched, used_skill_ids)
    }
}

pub(crate) fn normalize_dedup_text(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

fn lesson_dedup_key(lesson: &str) -> String {
    let payload = lesson.split_once(" -> ").map_or(lesson, |(_, after)| after);
    normalize_dedup_text(payload)
}
