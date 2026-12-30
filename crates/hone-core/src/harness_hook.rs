use std::path::{Path, PathBuf};

use anyhow::Result;

use crate::config::HoneConfig;
use crate::inference::{InferenceEngine, ToolExecutor};
use crate::skills::SkillGenerationStats;
use crate::types::{Rollout, Task, VerificationReport, VerifierPipeline};

/// Result of running a single task rollout through a recursive harness driver.
#[derive(Debug, Clone)]
pub struct HarnessRolloutOutcome {
    pub rollout: Rollout,
    pub report: VerificationReport,
    pub used_harness: bool,
    pub winning_edit_summary: Option<String>,
    /// The enriched task used during rollout (system prefix, skills, tool policies),
    /// consumed by `Orchestrator` when `harness.distill_to_bare_model` is `false`.
    pub effective_task: Option<Task>,
}

/// Inputs for harnessing-level evolution at the end of a generation.
pub struct HarnessEvolutionRequest<'a> {
    pub generation: u64,
    pub gen_dir: &'a Path,
    pub groups: &'a [(Task, Vec<(Rollout, VerificationReport)>)],
    pub heldout_train_tasks: &'a [Task],
    pub cfg: &'a HoneConfig,
    pub engine: &'a dyn InferenceEngine,
    pub verifier: &'a dyn VerifierPipeline,
}

/// Summary of harnessing-level updates persisted after a generation.
#[derive(Debug, Clone, Default)]
pub struct HarnessEvolutionSummary {
    pub harness_snapshot_path: Option<PathBuf>,
    pub skills_snapshot_path: Option<PathBuf>,
    pub promoted_edits: usize,
    pub promoted_skills: usize,
    pub harness_version: u64,
    pub skills_stats: Option<SkillGenerationStats>,
}

/// Boundary trait decoupling `hone-core` orchestration from the `hone-harness` crate.
pub trait HarnessDriver: Send + Sync {
    /// Runs task-level recursion (`Propose -> Probe -> Compose`) for one task sample.
    fn run_task_with_harness(
        &self,
        task: &Task,
        cfg: &HoneConfig,
        sample_idx: usize,
        engine: &dyn InferenceEngine,
        verifier: &dyn VerifierPipeline,
        executor: &dyn ToolExecutor,
    ) -> Result<HarnessRolloutOutcome>;

    /// Runs harnessing-level recursion after rollouts and writes snapshots into `req.gen_dir`.
    fn evolve_after_generation(
        &self,
        req: &HarnessEvolutionRequest<'_>,
    ) -> Result<HarnessEvolutionSummary>;

    /// Snapshots initial baseline harness and skill states into `gen0_dir`.
    fn snapshot_initial(&self, gen0_dir: &Path) -> Result<(Option<PathBuf>, Option<PathBuf>)>;

    /// Restores active harness and skill state from prior snapshots (e.g. on gate rejection).
    fn restore_snapshots(
        &self,
        harness_snapshot: Option<&Path>,
        skills_snapshot: Option<&Path>,
    ) -> Result<()>;
}
