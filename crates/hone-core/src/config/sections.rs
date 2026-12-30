use std::fmt;
use std::path::{Path, PathBuf};

use anyhow::{bail, Result};
use serde::de::{self, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TrainerBackend {
    #[default]
    Auto,
    Soup,
    Unsloth,
    Lorasmith,
    MlxLmLora,
    Oumi,
    Verl,
    External,
    Mock,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TrainerAlgorithm {
    #[default]
    Rft,
    Dpo,
    Grpo,
    Orpo,
    Ppo,
    Dapo,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum QuantizationKind {
    None,
    #[default]
    FourBit,
    EightBit,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LoraConfig {
    pub rank: usize,
    pub alpha: f32,
    pub dropout: f32,
    pub target_modules: Vec<String>,
}

impl Default for LoraConfig {
    fn default() -> Self {
        Self {
            rank: 16,
            alpha: 32.0,
            dropout: 0.05,
            target_modules: vec![
                "q_proj".to_string(),
                "k_proj".to_string(),
                "v_proj".to_string(),
                "o_proj".to_string(),
                "gate_proj".to_string(),
                "up_proj".to_string(),
                "down_proj".to_string(),
            ],
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TrainingConfig {
    pub backend: TrainerBackend,
    pub algorithm: TrainerAlgorithm,
    pub quantization: QuantizationKind,
    pub learning_rate: f64,
    pub epochs: usize,
    pub batch_size: usize,
    pub grad_accum_steps: usize,
    pub max_seq_len: usize,
    pub kl_beta: f64,
    pub lr_decay_per_accepted: f64,
    pub min_learning_rate: f64,
    pub resumed_epochs: Option<usize>,
    pub weight_decay: f64,
    pub max_rft_samples_per_task: usize,
    pub hard_task_weight_multiplier: f64,
    pub near_miss_merge_alpha: Option<f64>,
    pub near_miss_max_drop: f64,
    pub stream_layers: bool,
    pub external_cmd: Option<String>,
    pub lora: LoraConfig,
}

impl Default for TrainingConfig {
    fn default() -> Self {
        Self {
            backend: TrainerBackend::Auto,
            algorithm: TrainerAlgorithm::Rft,
            quantization: QuantizationKind::FourBit,
            learning_rate: 2e-4,
            epochs: 1,
            batch_size: 2,
            grad_accum_steps: 4,
            max_seq_len: 4096,
            kl_beta: 0.04,
            lr_decay_per_accepted: 0.75,
            min_learning_rate: 1e-5,
            resumed_epochs: Some(1),
            weight_decay: 0.01,
            max_rft_samples_per_task: 2,
            hard_task_weight_multiplier: 2.0,
            near_miss_merge_alpha: None,
            near_miss_max_drop: 0.04,
            stream_layers: false,
            external_cmd: None,
            lora: LoraConfig::default(),
        }
    }
}

impl TrainingConfig {
    pub fn validate(&self) -> Result<()> {
        if !(self.learning_rate.is_finite() && self.learning_rate > 0.0) {
            bail!("config.training.learning_rate must be finite and > 0.0");
        }
        if self.epochs == 0 {
            bail!("config.training.epochs must be greater than 0");
        }
        if self.batch_size == 0 {
            bail!("config.training.batch_size must be greater than 0");
        }
        if self.grad_accum_steps == 0 {
            bail!("config.training.grad_accum_steps must be greater than 0");
        }
        if self.max_seq_len == 0 {
            bail!("config.training.max_seq_len must be greater than 0");
        }
        if !(self.kl_beta.is_finite() && self.kl_beta >= 0.0) {
            bail!("config.training.kl_beta must be finite and >= 0.0");
        }
        if !(self.lr_decay_per_accepted.is_finite()
            && self.lr_decay_per_accepted > 0.0
            && self.lr_decay_per_accepted <= 1.0)
        {
            bail!("config.training.lr_decay_per_accepted must be finite and in (0.0, 1.0]");
        }
        if !(self.min_learning_rate.is_finite() && self.min_learning_rate > 0.0) {
            bail!("config.training.min_learning_rate must be finite and > 0.0");
        }
        if matches!(self.resumed_epochs, Some(0)) {
            bail!("config.training.resumed_epochs must be greater than 0 when set");
        }
        if !(self.weight_decay.is_finite() && self.weight_decay >= 0.0) {
            bail!("config.training.weight_decay must be finite and >= 0.0");
        }
        if self.max_rft_samples_per_task == 0 {
            bail!("config.training.max_rft_samples_per_task must be at least 1");
        }
        if !(self.hard_task_weight_multiplier.is_finite()
            && self.hard_task_weight_multiplier >= 1.0)
        {
            bail!("config.training.hard_task_weight_multiplier must be finite and >= 1.0");
        }
        if let Some(alpha) = self.near_miss_merge_alpha {
            if !(alpha.is_finite() && alpha > 0.0 && alpha < 1.0) {
                bail!("config.training.near_miss_merge_alpha must be finite and in (0.0, 1.0)");
            }
        }
        if !(self.near_miss_max_drop.is_finite() && self.near_miss_max_drop >= 0.0) {
            bail!("config.training.near_miss_max_drop must be finite and >= 0.0");
        }
        if self.lora.rank == 0 {
            bail!("config.training.lora.rank must be greater than 0");
        }
        if !(self.lora.alpha.is_finite() && self.lora.alpha > 0.0) {
            bail!("config.training.lora.alpha must be finite and > 0.0");
        }
        if !(self.lora.dropout.is_finite() && (0.0..1.0).contains(&self.lora.dropout)) {
            bail!("config.training.lora.dropout must be in [0.0, 1.0)");
        }
        if self.backend == TrainerBackend::External
            && !self
                .external_cmd
                .as_deref()
                .is_some_and(|cmd| !cmd.trim().is_empty())
        {
            bail!("config.training.external_cmd must be non-empty when backend is external");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GateConfig {
    pub min_overall_delta: f64,
    pub max_hard_pass_drop: f64,
    pub max_sub_metric_drop: f64,
    pub max_task_regressions: Option<usize>,
}

impl Default for GateConfig {
    fn default() -> Self {
        Self {
            min_overall_delta: 0.0,
            max_hard_pass_drop: 0.0,
            max_sub_metric_drop: 0.02,
            max_task_regressions: None,
        }
    }
}

impl GateConfig {
    pub fn validate(&self) -> Result<()> {
        if !self.min_overall_delta.is_finite() {
            bail!("config.gate.min_overall_delta must be finite");
        }
        if !(self.max_hard_pass_drop.is_finite() && self.max_hard_pass_drop >= 0.0) {
            bail!("config.gate.max_hard_pass_drop must be finite and >= 0.0");
        }
        if !(self.max_sub_metric_drop.is_finite() && self.max_sub_metric_drop >= 0.0) {
            bail!("config.gate.max_sub_metric_drop must be finite and >= 0.0");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AutoBudgetMb {
    #[default]
    Auto,
    Fixed(u64),
}

impl Serialize for AutoBudgetMb {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        match self {
            Self::Auto => serializer.serialize_str("auto"),
            Self::Fixed(mb) => serializer.serialize_u64(*mb),
        }
    }
}

impl<'de> Deserialize<'de> for AutoBudgetMb {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct AutoBudgetVisitor;

        impl Visitor<'_> for AutoBudgetVisitor {
            type Value = AutoBudgetMb;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("\"auto\" or a non-negative integer MB budget")
            }

            fn visit_str<E: de::Error>(self, v: &str) -> std::result::Result<Self::Value, E> {
                if v.trim().eq_ignore_ascii_case("auto") {
                    Ok(AutoBudgetMb::Auto)
                } else {
                    Err(E::invalid_value(de::Unexpected::Str(v), &self))
                }
            }

            fn visit_u64<E: de::Error>(self, v: u64) -> std::result::Result<Self::Value, E> {
                Ok(AutoBudgetMb::Fixed(v))
            }

            fn visit_i64<E: de::Error>(self, v: i64) -> std::result::Result<Self::Value, E> {
                u64::try_from(v)
                    .map(AutoBudgetMb::Fixed)
                    .map_err(|_| E::invalid_value(de::Unexpected::Signed(v), &self))
            }
        }

        deserializer.deserialize_any(AutoBudgetVisitor)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct HardwareConfig {
    pub device: String,
    pub vram_budget_mb: AutoBudgetMb,
    pub ram_budget_mb: AutoBudgetMb,
    pub activation_reserve_mb: u64,
    pub allow_disk_mmap: bool,
}

impl Default for HardwareConfig {
    fn default() -> Self {
        Self {
            device: "auto".to_string(),
            vram_budget_mb: AutoBudgetMb::Auto,
            ram_budget_mb: AutoBudgetMb::Auto,
            activation_reserve_mb: 512,
            allow_disk_mmap: true,
        }
    }
}

impl HardwareConfig {
    pub fn validate(&self) -> Result<()> {
        if self.device.trim().is_empty() {
            bail!("config.hardware.device must not be empty");
        }
        if matches!(self.vram_budget_mb, AutoBudgetMb::Fixed(0)) {
            bail!("config.hardware.vram_budget_mb must be greater than 0 when fixed");
        }
        if matches!(self.ram_budget_mb, AutoBudgetMb::Fixed(0)) {
            bail!("config.hardware.ram_budget_mb must be greater than 0 when fixed");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct StrictIfConfig {
    pub enabled: bool,
    pub weight: f64,
    pub forbid_trailing_chatter: bool,
    pub enforce_language: String,
}

impl Default for StrictIfConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            weight: 1.0,
            forbid_trailing_chatter: true,
            enforce_language: "auto".to_string(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LoopBudgetConfig {
    pub enabled: bool,
    pub weight: f64,
    pub default_max_think_tokens: usize,
    pub default_max_tool_calls: usize,
    pub repeat_penalty: f64,
}

impl Default for LoopBudgetConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            weight: 1.0,
            default_max_think_tokens: 1024,
            default_max_tool_calls: 8,
            repeat_penalty: -0.5,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SandboxIsolation {
    #[default]
    Auto,
    None,
    Bwrap,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CodeSandboxConfig {
    pub enabled: bool,
    pub weight: f64,
    pub default_timeout_secs: u64,
    pub partial_scoring: bool,
    pub isolation: SandboxIsolation,
}

impl Default for CodeSandboxConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            weight: 2.0,
            default_timeout_secs: 15,
            partial_scoring: true,
            isolation: SandboxIsolation::Auto,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AnswerMatchConfig {
    pub enabled: bool,
    pub weight: f64,
    pub default_tolerance: f64,
    pub case_sensitive: bool,
}

impl Default for AnswerMatchConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            weight: 1.5,
            default_tolerance: 1e-6,
            case_sensitive: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct VerifiersConfig {
    pub strict_if: StrictIfConfig,
    pub loop_budget: LoopBudgetConfig,
    pub code_sandbox: CodeSandboxConfig,
    pub answer_match: AnswerMatchConfig,
}

impl VerifiersConfig {
    pub fn validate(&self) -> Result<()> {
        for (name, weight) in [
            ("strict_if", self.strict_if.weight),
            ("loop_budget", self.loop_budget.weight),
            ("code_sandbox", self.code_sandbox.weight),
            ("answer_match", self.answer_match.weight),
        ] {
            if !(weight.is_finite() && weight >= 0.0) {
                bail!("config.verifiers.{name}.weight must be finite and >= 0.0");
            }
        }
        if !matches!(
            self.strict_if.enforce_language.as_str(),
            "off" | "auto" | "strict"
        ) {
            bail!("config.verifiers.strict_if.enforce_language must be one of: off, auto, strict");
        }
        if !(self.loop_budget.repeat_penalty.is_finite() && self.loop_budget.repeat_penalty <= 0.0)
        {
            bail!("config.verifiers.loop_budget.repeat_penalty must be finite and <= 0.0");
        }
        if self.code_sandbox.default_timeout_secs == 0 {
            bail!("config.verifiers.code_sandbox.default_timeout_secs must be greater than 0");
        }
        if !(self.answer_match.default_tolerance.is_finite()
            && self.answer_match.default_tolerance >= 0.0)
        {
            bail!("config.verifiers.answer_match.default_tolerance must be finite and >= 0.0");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SkillsConfig {
    pub enabled: bool,
    pub library_path: Option<PathBuf>,
    pub top_k: usize,
    pub max_skills: usize,
    pub stale_after_generations: u64,
    pub min_transfer_win_rate: f64,
    pub transfer_eval_tasks: usize,
}

impl Default for SkillsConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            library_path: None,
            top_k: 3,
            max_skills: 128,
            stale_after_generations: 10,
            min_transfer_win_rate: 0.25,
            transfer_eval_tasks: 2,
        }
    }
}

impl SkillsConfig {
    /// Returns the explicit `skills.library_path` if set, otherwise `<work_dir>/skills.jsonl`.
    pub fn resolved_library_path(&self, work_dir: &Path) -> PathBuf {
        self.library_path
            .clone()
            .unwrap_or_else(|| work_dir.join("skills.jsonl"))
    }

    pub fn validate(&self) -> Result<()> {
        if self.top_k == 0 {
            bail!("config.skills.top_k must be greater than 0");
        }
        if self.max_skills == 0 {
            bail!("config.skills.max_skills must be greater than 0");
        }
        if !(self.min_transfer_win_rate.is_finite()
            && (0.0..=1.0).contains(&self.min_transfer_win_rate))
        {
            bail!("config.skills.min_transfer_win_rate must be finite and in [0.0, 1.0]");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct HarnessConfig {
    pub enabled: bool,
    pub state_path: Option<PathBuf>,
    pub propose_candidates: usize,
    pub probe_samples: usize,
    pub promote_min_wins: usize,
    pub use_verifier_in_probe: bool,
    pub distill_to_bare_model: bool,
    pub min_heldout_delta: f64,
}

impl Default for HarnessConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            state_path: None,
            propose_candidates: 2,
            probe_samples: 1,
            promote_min_wins: 2,
            use_verifier_in_probe: true,
            distill_to_bare_model: true,
            min_heldout_delta: 1e-6,
        }
    }
}

impl HarnessConfig {
    /// Returns the explicit `harness.state_path` if set, otherwise `<work_dir>/harness_state.json`.
    pub fn resolved_state_path(&self, work_dir: &Path) -> PathBuf {
        self.state_path
            .clone()
            .unwrap_or_else(|| work_dir.join("harness_state.json"))
    }

    pub fn validate(&self) -> Result<()> {
        if self.propose_candidates == 0 {
            bail!("config.harness.propose_candidates must be greater than 0");
        }
        if self.probe_samples == 0 {
            bail!("config.harness.probe_samples must be greater than 0");
        }
        if self.promote_min_wins == 0 {
            bail!("config.harness.promote_min_wins must be greater than 0");
        }
        if !(self.min_heldout_delta.is_finite() && self.min_heldout_delta >= 0.0) {
            bail!("config.harness.min_heldout_delta must be finite and >= 0.0");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SearchStrategy {
    #[default]
    Linear,
    BestOfN,
    ReflectionTree,
    Mcts,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SearchConfig {
    pub strategy: SearchStrategy,
    pub best_of_n: usize,
    pub branch_factor: usize,
    pub mcts_simulations: usize,
    pub mcts_exploration_c: f64,
    pub compress_think: bool,
    pub max_distilled_think_tokens: usize,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            strategy: SearchStrategy::Linear,
            best_of_n: 4,
            branch_factor: 2,
            mcts_simulations: 6,
            mcts_exploration_c: 1.414,
            compress_think: false,
            max_distilled_think_tokens: 256,
        }
    }
}

impl SearchConfig {
    pub fn validate(&self) -> Result<()> {
        if self.best_of_n == 0 {
            bail!("config.search.best_of_n must be greater than 0");
        }
        if self.branch_factor == 0 {
            bail!("config.search.branch_factor must be greater than 0");
        }
        if self.mcts_simulations == 0 {
            bail!("config.search.mcts_simulations must be greater than 0");
        }
        if !(self.mcts_exploration_c.is_finite() && self.mcts_exploration_c >= 0.0) {
            bail!("config.search.mcts_exploration_c must be finite and >= 0.0");
        }
        if self.max_distilled_think_tokens == 0 {
            bail!("config.search.max_distilled_think_tokens must be greater than 0");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RlhfConfig {
    pub enabled: bool,
    pub queue_path: Option<PathBuf>,
    pub resolved_path: Option<PathBuf>,
    pub mix_every_n_generations: u64,
    pub mix_algorithm: TrainerAlgorithm,
    pub max_queue_items: usize,
    pub ambiguity_margin_max: f64,
}

impl Default for RlhfConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            queue_path: None,
            resolved_path: None,
            mix_every_n_generations: 3,
            mix_algorithm: TrainerAlgorithm::Dpo,
            max_queue_items: 200,
            ambiguity_margin_max: 0.05,
        }
    }
}

impl RlhfConfig {
    /// Returns the explicit `rlhf.queue_path` if set, otherwise `<work_dir>/review_queue.jsonl`.
    pub fn resolved_queue_path(&self, work_dir: &Path) -> PathBuf {
        self.queue_path
            .clone()
            .unwrap_or_else(|| work_dir.join("review_queue.jsonl"))
    }

    /// Returns the explicit `rlhf.resolved_path` if set, otherwise `<work_dir>/review_preferences.jsonl`.
    pub fn resolved_preferences_path(&self, work_dir: &Path) -> PathBuf {
        self.resolved_path
            .clone()
            .unwrap_or_else(|| work_dir.join("review_preferences.jsonl"))
    }

    pub fn validate(&self) -> Result<()> {
        if self.mix_every_n_generations == 0 {
            bail!("config.rlhf.mix_every_n_generations must be greater than 0");
        }
        if !matches!(
            self.mix_algorithm,
            TrainerAlgorithm::Dpo | TrainerAlgorithm::Orpo
        ) {
            bail!("config.rlhf.mix_algorithm must be dpo or orpo");
        }
        if self.max_queue_items == 0 {
            bail!("config.rlhf.max_queue_items must be greater than 0");
        }
        if !(self.ambiguity_margin_max.is_finite() && self.ambiguity_margin_max >= 0.0) {
            bail!("config.rlhf.ambiguity_margin_max must be finite and >= 0.0");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_budget_roundtrips_yaml_json_toml() {
        let cfg = HardwareConfig {
            vram_budget_mb: AutoBudgetMb::Auto,
            ram_budget_mb: AutoBudgetMb::Fixed(16384),
            ..Default::default()
        };

        let yaml = serde_yaml::to_string(&cfg).unwrap();
        assert_eq!(serde_yaml::from_str::<HardwareConfig>(&yaml).unwrap(), cfg);

        let json = serde_json::to_string(&cfg).unwrap();
        assert_eq!(serde_json::from_str::<HardwareConfig>(&json).unwrap(), cfg);

        let toml_str = toml::to_string(&cfg).unwrap();
        assert_eq!(toml::from_str::<HardwareConfig>(&toml_str).unwrap(), cfg);

        let mixed: HardwareConfig = serde_json::from_str(r#"{"vram_budget_mb":"AUTO"}"#).unwrap();
        assert_eq!(mixed.vram_budget_mb, AutoBudgetMb::Auto);
    }

    #[test]
    fn native_trainer_backend_is_rejected() {
        assert!(serde_json::from_str::<TrainerBackend>("\"native\"").is_err());
        assert!(serde_yaml::from_str::<TrainerBackend>("native").is_err());
    }

    #[test]
    fn external_backend_requires_external_cmd() {
        let mut cfg = TrainingConfig {
            backend: TrainerBackend::External,
            external_cmd: None,
            ..Default::default()
        };
        assert!(cfg.validate().is_err());

        cfg.external_cmd = Some("   ".to_string());
        assert!(cfg.validate().is_err());

        cfg.external_cmd = Some("python train.py".to_string());
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn verifier_validation_rejects_invalid_values() {
        let invalid: Vec<fn(&mut VerifiersConfig)> = vec![
            |v| v.strict_if.weight = -0.1,
            |v| v.loop_budget.weight = f64::NAN,
            |v| v.strict_if.enforce_language = "lenient".to_string(),
            |v| v.loop_budget.repeat_penalty = 0.25,
            |v| v.code_sandbox.default_timeout_secs = 0,
            |v| v.answer_match.default_tolerance = -1e-6,
        ];
        for mutate in invalid {
            let mut cfg = VerifiersConfig::default();
            mutate(&mut cfg);
            assert!(cfg.validate().is_err());
        }
    }

    #[test]
    fn training_config_a1_defaults_compat_and_validation() {
        let cfg = TrainingConfig::default();
        assert!((cfg.lr_decay_per_accepted - 0.75).abs() < 1e-12);
        assert!((cfg.min_learning_rate - 1e-5).abs() < 1e-12);
        assert_eq!(cfg.resumed_epochs, Some(1));
        assert!((cfg.weight_decay - 0.01).abs() < 1e-12);
        assert_eq!(cfg.max_rft_samples_per_task, 2);
        assert!((cfg.hard_task_weight_multiplier - 2.0).abs() < 1e-12);
        assert_eq!(cfg.near_miss_merge_alpha, None);
        assert!((cfg.near_miss_max_drop - 0.04).abs() < 1e-12);
        assert!(cfg.validate().is_ok());

        // Legacy YAML omitting new fields must deserialize with defaults.
        let legacy: TrainingConfig = serde_yaml::from_str("learning_rate: 1e-4\nepochs: 2\n")
            .expect("legacy TrainingConfig YAML must deserialize");
        assert!((legacy.lr_decay_per_accepted - 0.75).abs() < 1e-12);
        assert!((legacy.min_learning_rate - 1e-5).abs() < 1e-12);
        assert_eq!(legacy.resumed_epochs, Some(1));
        assert!((legacy.weight_decay - 0.01).abs() < 1e-12);
        assert_eq!(legacy.max_rft_samples_per_task, 2);
        assert!((legacy.hard_task_weight_multiplier - 2.0).abs() < 1e-12);
        assert_eq!(legacy.near_miss_merge_alpha, None);
        assert!((legacy.near_miss_max_drop - 0.04).abs() < 1e-12);

        let valid_merge = TrainingConfig {
            near_miss_merge_alpha: Some(0.5),
            ..Default::default()
        };
        assert!(valid_merge.validate().is_ok());

        let invalid: Vec<fn(&mut TrainingConfig)> = vec![
            |t| t.lr_decay_per_accepted = 0.0,
            |t| t.lr_decay_per_accepted = -0.5,
            |t| t.lr_decay_per_accepted = 1.1,
            |t| t.lr_decay_per_accepted = f64::NAN,
            |t| t.min_learning_rate = 0.0,
            |t| t.min_learning_rate = -1e-5,
            |t| t.min_learning_rate = f64::INFINITY,
            |t| t.resumed_epochs = Some(0),
            |t| t.weight_decay = -0.01,
            |t| t.weight_decay = f64::NAN,
            |t| t.max_rft_samples_per_task = 0,
            |t| t.hard_task_weight_multiplier = 0.5,
            |t| t.hard_task_weight_multiplier = f64::NAN,
            |t| t.near_miss_merge_alpha = Some(0.0),
            |t| t.near_miss_merge_alpha = Some(1.0),
            |t| t.near_miss_merge_alpha = Some(-0.5),
            |t| t.near_miss_merge_alpha = Some(f64::NAN),
            |t| t.near_miss_max_drop = -0.01,
            |t| t.near_miss_max_drop = f64::NAN,
        ];
        for mutate in invalid {
            let mut c = TrainingConfig::default();
            mutate(&mut c);
            assert!(c.validate().is_err());
        }
    }

    #[test]
    fn harness_config_b1_defaults_and_validation() {
        let cfg = HarnessConfig::default();
        assert!((cfg.min_heldout_delta - 1e-6).abs() < 1e-12);
        assert!(cfg.validate().is_ok());

        let legacy: HarnessConfig = serde_yaml::from_str("enabled: true\n").unwrap();
        assert!((legacy.min_heldout_delta - 1e-6).abs() < 1e-12);

        for bad in [-1e-6, f64::NAN, f64::INFINITY] {
            let c = HarnessConfig {
                min_heldout_delta: bad,
                ..Default::default()
            };
            assert!(c.validate().is_err());
        }
    }
}
