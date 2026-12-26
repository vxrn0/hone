use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use tempfile::NamedTempFile;

use crate::config::GateConfig;
use crate::types::{aggregate_reports, AggregatedMetrics, VerificationReport};

const FLOAT_TOL: f64 = 1e-12;
const DIFF_EPS: f64 = 1e-6;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskDiffStatus {
    Improved,
    Regressed,
    Unchanged,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaskRegressionItem {
    pub task_id: String,
    pub status: TaskDiffStatus,
    pub baseline_reward: f64,
    pub candidate_reward: f64,
    pub reward_delta: f64,
    pub baseline_hard_pass: bool,
    pub candidate_hard_pass: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct PerTaskRegressionDiff {
    pub improved: Vec<TaskRegressionItem>,
    pub regressed: Vec<TaskRegressionItem>,
    pub unchanged: Vec<TaskRegressionItem>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GateDecision {
    pub accepted: bool,
    pub overall_delta: f64,
    pub hard_pass_delta: f64,
    pub sub_metric_deltas: BTreeMap<String, f64>,
    pub reasons: Vec<String>,
    pub task_diff: Option<PerTaskRegressionDiff>,
}

pub struct RetentionGate;

impl RetentionGate {
    /// Evaluates candidate aggregated metrics against baseline metrics and gate thresholds.
    pub fn evaluate(
        cfg: &GateConfig,
        baseline: &AggregatedMetrics,
        candidate: &AggregatedMetrics,
    ) -> GateDecision {
        let overall_delta = candidate.mean_reward - baseline.mean_reward;
        let hard_pass_delta = candidate.hard_pass_rate - baseline.hard_pass_rate;
        let mut sub_metric_deltas = BTreeMap::new();
        let mut reasons = Vec::new();

        if overall_delta < cfg.min_overall_delta - FLOAT_TOL {
            reasons.push(format!(
                "overall reward delta {overall_delta:.6} is below min_overall_delta {:.6}",
                cfg.min_overall_delta
            ));
        }

        if hard_pass_delta < -cfg.max_hard_pass_drop - FLOAT_TOL {
            reasons.push(format!(
                "hard pass rate delta {hard_pass_delta:.6} exceeds max_hard_pass_drop {:.6}",
                cfg.max_hard_pass_drop
            ));
        }

        for (key, &baseline_val) in &baseline.sub_metrics {
            let candidate_val = candidate.sub_metrics.get(key).copied().unwrap_or(0.0);
            let delta = candidate_val - baseline_val;
            sub_metric_deltas.insert(key.clone(), delta);
            if is_gated_score_metric(key) && delta < -cfg.max_sub_metric_drop - FLOAT_TOL {
                reasons.push(format!(
                    "sub-metric '{key}' delta {delta:.6} exceeds max_sub_metric_drop {:.6}",
                    cfg.max_sub_metric_drop
                ));
            }
        }

        GateDecision {
            accepted: reasons.is_empty(),
            overall_delta,
            hard_pass_delta,
            sub_metric_deltas,
            reasons,
            task_diff: None,
        }
    }

    /// Computes a deterministic per-task regression diff across matching task IDs.
    pub fn diff_reports(
        baseline_reports: &[VerificationReport],
        candidate_reports: &[VerificationReport],
    ) -> PerTaskRegressionDiff {
        let baseline_by_task = group_reports_by_task(baseline_reports);
        let candidate_by_task = group_reports_by_task(candidate_reports);

        let mut diff = PerTaskRegressionDiff::default();
        for (task_id, (base_reward, base_pass)) in baseline_by_task {
            let Some(&(cand_reward, cand_pass)) = candidate_by_task.get(&task_id) else {
                continue;
            };

            let status = if (base_pass && !cand_pass) || (cand_reward + DIFF_EPS < base_reward) {
                TaskDiffStatus::Regressed
            } else if (!base_pass && cand_pass) || (cand_reward > base_reward + DIFF_EPS) {
                TaskDiffStatus::Improved
            } else {
                TaskDiffStatus::Unchanged
            };

            let item = TaskRegressionItem {
                task_id,
                status,
                baseline_reward: base_reward,
                candidate_reward: cand_reward,
                reward_delta: cand_reward - base_reward,
                baseline_hard_pass: base_pass,
                candidate_hard_pass: cand_pass,
            };

            match status {
                TaskDiffStatus::Improved => diff.improved.push(item),
                TaskDiffStatus::Regressed => diff.regressed.push(item),
                TaskDiffStatus::Unchanged => diff.unchanged.push(item),
            }
        }

        diff
    }

    /// Evaluates full verification report slices, including per-task regression diff enforcement.
    pub fn evaluate_reports(
        cfg: &GateConfig,
        baseline_reports: &[VerificationReport],
        candidate_reports: &[VerificationReport],
    ) -> GateDecision {
        let baseline = aggregate_reports(baseline_reports);
        let candidate = aggregate_reports(candidate_reports);
        let mut decision = Self::evaluate(cfg, &baseline, &candidate);
        let diff = Self::diff_reports(baseline_reports, candidate_reports);

        if let Some(max_reg) = cfg.max_task_regressions {
            if diff.regressed.len() > max_reg {
                decision.reasons.push(format!(
                    "task regressions {} exceed max_task_regressions {max_reg}",
                    diff.regressed.len()
                ));
                decision.accepted = false;
            }
        }

        decision.task_diff = Some(diff);
        decision
    }

    /// Serializes a gate decision atomically as pretty JSON to `path`, creating parent directories if needed.
    pub fn write_report_json(decision: &GateDecision, path: &Path) -> Result<()> {
        let parent = match path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create report directory {}", parent.display()))?;
        let mut json =
            serde_json::to_string_pretty(decision).context("failed to serialize gate decision")?;
        json.push('\n');
        let mut tmp = NamedTempFile::new_in(parent)
            .with_context(|| format!("failed to create temp file in {}", parent.display()))?;
        tmp.write_all(json.as_bytes())
            .with_context(|| format!("failed to write temp gate report for {}", path.display()))?;
        tmp.as_file()
            .sync_all()
            .with_context(|| format!("failed to sync temp gate report for {}", path.display()))?;
        tmp.persist(path)
            .map_err(|e| e.error)
            .with_context(|| format!("failed to persist gate report {}", path.display()))?;
        if let Ok(dir) = File::open(parent) {
            let _ = dir.sync_all();
        }
        Ok(())
    }
}

fn is_gated_score_metric(key: &str) -> bool {
    key.ends_with(".score") || key.ends_with(".matched") || key.starts_with("domain.")
}

fn group_reports_by_task(reports: &[VerificationReport]) -> BTreeMap<String, (f64, bool)> {
    let mut acc: BTreeMap<String, (f64, usize, bool)> = BTreeMap::new();
    for report in reports {
        let entry = acc.entry(report.task_id.clone()).or_insert((0.0, 0, true));
        entry.0 += report.overall_reward;
        entry.1 += 1;
        entry.2 &= report.hard_pass;
    }

    acc.into_iter()
        .map(|(task_id, (sum, count, all_pass))| (task_id, (sum / count as f64, all_pass)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    fn report(
        task_id: &str,
        reward: f64,
        hard_pass: bool,
        sub: &[(&str, f64)],
    ) -> VerificationReport {
        VerificationReport {
            task_id: task_id.to_string(),
            overall_reward: reward,
            hard_pass,
            outcomes: vec![],
            sub_metrics: sub.iter().map(|(k, v)| ((*k).to_string(), *v)).collect(),
        }
    }

    #[test]
    fn evaluate_accepts_improvement() {
        let cfg = GateConfig::default();
        let base = AggregatedMetrics {
            total: 4,
            mean_reward: 0.70,
            hard_pass_rate: 0.75,
            sub_metrics: BTreeMap::from([("format".into(), 0.80)]),
        };
        let cand = AggregatedMetrics {
            total: 4,
            mean_reward: 0.82,
            hard_pass_rate: 0.80,
            sub_metrics: BTreeMap::from([("format".into(), 0.85)]),
        };
        let decision = RetentionGate::evaluate(&cfg, &base, &cand);
        assert!(decision.accepted);
        assert!(decision.reasons.is_empty());
        assert!((decision.overall_delta - 0.12).abs() < 1e-9);
        assert!((decision.hard_pass_delta - 0.05).abs() < 1e-9);
        assert!((decision.sub_metric_deltas["format"] - 0.05).abs() < 1e-9);
    }

    #[test]
    fn evaluate_rejects_sub_metric_and_hard_pass_drop() {
        let cfg = GateConfig {
            min_overall_delta: 0.0,
            max_hard_pass_drop: 0.01,
            max_sub_metric_drop: 0.02,
            max_task_regressions: None,
        };
        let base = AggregatedMetrics {
            total: 4,
            mean_reward: 0.80,
            hard_pass_rate: 0.80,
            sub_metrics: BTreeMap::from([
                ("strict_if.score".into(), 0.90),
                ("domain.reasoning".into(), 0.70),
                ("code_sandbox.timed_out".into(), 0.50),
                ("code_sandbox.tests_total".into(), 10.0),
            ]),
        };
        let cand = AggregatedMetrics {
            total: 4,
            mean_reward: 0.81,
            hard_pass_rate: 0.75,
            sub_metrics: BTreeMap::from([
                ("domain.reasoning".into(), 0.72),
                ("code_sandbox.timed_out".into(), 0.0),
                ("code_sandbox.tests_total".into(), 8.0),
            ]),
        };
        let decision = RetentionGate::evaluate(&cfg, &base, &cand);
        assert!(!decision.accepted);
        assert_eq!(decision.reasons.len(), 2);
        assert!((decision.sub_metric_deltas["strict_if.score"] - (-0.90)).abs() < 1e-9);

        // Inverted metrics (e.g. timed_out) and raw counters dropping must NOT trigger rejection.
        let base_ok = AggregatedMetrics {
            total: 4,
            mean_reward: 0.80,
            hard_pass_rate: 0.80,
            sub_metrics: BTreeMap::from([
                ("strict_if.score".into(), 0.90),
                ("code_sandbox.timed_out".into(), 0.50),
                ("code_sandbox.tests_passed".into(), 8.0),
                ("code_sandbox.tests_total".into(), 10.0),
            ]),
        };
        let cand_ok = AggregatedMetrics {
            total: 4,
            mean_reward: 0.85,
            hard_pass_rate: 0.85,
            sub_metrics: BTreeMap::from([
                ("strict_if.score".into(), 0.92),
                ("code_sandbox.timed_out".into(), 0.0),
                ("code_sandbox.tests_passed".into(), 6.0),
                ("code_sandbox.tests_total".into(), 6.0),
            ]),
        };
        let ok_decision = RetentionGate::evaluate(&cfg, &base_ok, &cand_ok);
        assert!(ok_decision.accepted);
        assert!(ok_decision.reasons.is_empty());
    }

    #[test]
    fn diff_reports_classifies_and_aggregates_samples() {
        let baseline = vec![
            report("t_imp", 0.4, false, &[]),
            report("t_reg", 0.8, true, &[]),
            report("t_reg", 0.8, true, &[]),
            report("t_same", 0.5, true, &[]),
        ];
        let candidate = vec![
            report("t_imp", 0.9, true, &[]),
            report("t_reg", 0.9, true, &[]),
            report("t_reg", 0.9, false, &[]),
            report("t_same", 0.5, true, &[]),
        ];

        let diff = RetentionGate::diff_reports(&baseline, &candidate);
        assert_eq!(diff.improved.len(), 1);
        assert_eq!(diff.improved[0].task_id, "t_imp");
        assert_eq!(diff.regressed.len(), 1);
        assert_eq!(diff.regressed[0].task_id, "t_reg");
        assert!(!diff.regressed[0].candidate_hard_pass);
        assert_eq!(diff.unchanged.len(), 1);
        assert_eq!(diff.unchanged[0].task_id, "t_same");
    }

    #[test]
    fn evaluate_reports_enforces_max_task_regressions() {
        let cfg = GateConfig {
            min_overall_delta: -0.5,
            max_hard_pass_drop: 0.5,
            max_sub_metric_drop: 0.5,
            max_task_regressions: Some(0),
        };
        let baseline = vec![report("t1", 0.5, true, &[]), report("t2", 0.8, true, &[])];
        let candidate = vec![report("t1", 1.0, true, &[]), report("t2", 0.6, true, &[])];

        let decision = RetentionGate::evaluate_reports(&cfg, &baseline, &candidate);
        assert!(!decision.accepted);
        assert!(decision
            .reasons
            .iter()
            .any(|r| r.contains("max_task_regressions")));
        assert_eq!(decision.task_diff.unwrap().regressed.len(), 1);
    }

    #[test]
    fn write_report_json_roundtrip() {
        let dir = tempdir().unwrap();
        let out_path = dir.path().join("nested").join("retention_report.json");
        let decision = RetentionGate::evaluate_reports(
            &GateConfig::default(),
            &[report("t1", 0.5, true, &[("format", 0.8)])],
            &[report("t1", 0.7, true, &[("format", 0.9)])],
        );

        RetentionGate::write_report_json(&decision, &out_path).unwrap();
        let raw = fs::read_to_string(&out_path).unwrap();
        let decoded: GateDecision = serde_json::from_str(&raw).unwrap();
        assert_eq!(decoded, decision);
    }
}
