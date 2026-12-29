use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub mod inference;
pub mod sections;

pub use inference::{DecodingParams, InferenceBackendKind, InferenceConfig, ManagedServerConfig};
pub use sections::*;

pub const DEFAULT_CONFIG_CANDIDATES: &[&str] = &["hone.yaml", "hone.yml", "hone.toml", "hone.json"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConfigFormat {
    Yaml,
    Toml,
    Json,
}

impl ConfigFormat {
    pub fn from_path(path: &Path) -> Result<Self> {
        let ext = path.extension().and_then(|e| e.to_str()).ok_or_else(|| {
            anyhow::anyhow!("config path has no valid extension: {}", path.display())
        })?;
        Self::parse_name(ext)
            .with_context(|| format!("unsupported config path: {}", path.display()))
    }

    pub fn parse_name(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "yaml" | "yml" => Ok(Self::Yaml),
            "toml" => Ok(Self::Toml),
            "json" => Ok(Self::Json),
            other => bail!("unsupported config format '{other}' (expected yaml, toml, or json)"),
        }
    }

    pub fn extension(&self) -> &'static str {
        match self {
            Self::Yaml => "yaml",
            Self::Toml => "toml",
            Self::Json => "json",
        }
    }
}

pub fn resolve_default_config_path_in(dir: &Path) -> PathBuf {
    for candidate in DEFAULT_CONFIG_CANDIDATES {
        let path = dir.join(candidate);
        if path.exists() {
            return path;
        }
    }
    dir.join("hone.yaml")
}

pub fn resolve_default_config_path() -> PathBuf {
    resolve_default_config_path_in(Path::new("."))
}

fn default_context_length() -> usize {
    8192
}

fn default_train_tasks() -> PathBuf {
    PathBuf::from("tasks/train.jsonl")
}

fn default_eval_tasks() -> PathBuf {
    PathBuf::from("tasks/eval.jsonl")
}

fn default_replay_path() -> PathBuf {
    PathBuf::from(".hone/replay.jsonl")
}

fn default_replay_ratio() -> f64 {
    0.25
}

fn default_project() -> String {
    "hone-project".to_string()
}

fn default_work_dir() -> PathBuf {
    PathBuf::from(".hone")
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelConfig {
    pub name: String,
    #[serde(default)]
    pub checkpoint_path: Option<PathBuf>,
    #[serde(default)]
    pub inference_path: Option<PathBuf>,
    #[serde(default)]
    pub adapter_dir: Option<PathBuf>,
    #[serde(default = "default_context_length")]
    pub context_length: usize,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            name: "base-model".to_string(),
            checkpoint_path: None,
            inference_path: None,
            adapter_dir: None,
            context_length: default_context_length(),
        }
    }
}

impl ModelConfig {
    /// Returns the explicit `inference_path` if set, otherwise falls back to `checkpoint_path`.
    pub fn resolved_inference_path(&self) -> Option<&Path> {
        self.inference_path
            .as_deref()
            .or(self.checkpoint_path.as_deref())
    }

    /// Returns `true` for standalone inference-only weight formats (`.gguf`, `.hgn`).
    pub fn is_inference_only_weight(path: &Path) -> bool {
        path.extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf") || ext.eq_ignore_ascii_case("hgn"))
    }

    /// Returns `checkpoint_path` only when it is not an inference-only weight file.
    pub fn training_checkpoint_path(&self) -> Option<&Path> {
        self.checkpoint_path
            .as_deref()
            .filter(|p| !Self::is_inference_only_weight(p))
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DataConfig {
    #[serde(default = "default_train_tasks")]
    pub train_tasks: PathBuf,
    #[serde(default = "default_eval_tasks")]
    pub eval_tasks: PathBuf,
    #[serde(default = "default_replay_path")]
    pub replay_buffer_path: PathBuf,
    #[serde(default = "default_replay_ratio")]
    pub replay_ratio: f64,
    #[serde(default)]
    pub propose_per_step: usize,
    #[serde(default)]
    pub min_unique_train_tasks: usize,
    #[serde(default)]
    pub min_batch_items: usize,
}

impl Default for DataConfig {
    fn default() -> Self {
        Self {
            train_tasks: default_train_tasks(),
            eval_tasks: default_eval_tasks(),
            replay_buffer_path: default_replay_path(),
            replay_ratio: default_replay_ratio(),
            propose_per_step: 0,
            min_unique_train_tasks: 0,
            min_batch_items: 0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HoneConfig {
    #[serde(default = "default_project")]
    pub project: String,
    #[serde(default = "default_work_dir")]
    pub work_dir: PathBuf,
    #[serde(default)]
    pub model: ModelConfig,
    #[serde(default)]
    pub data: DataConfig,
    #[serde(default)]
    pub inference: InferenceConfig,
    #[serde(default)]
    pub training: TrainingConfig,
    #[serde(default)]
    pub gate: GateConfig,
    #[serde(default)]
    pub hardware: HardwareConfig,
    #[serde(default)]
    pub verifiers: VerifiersConfig,
    #[serde(default)]
    pub skills: SkillsConfig,
    #[serde(default)]
    pub harness: HarnessConfig,
    #[serde(default)]
    pub search: SearchConfig,
    #[serde(default)]
    pub rlhf: RlhfConfig,
}

impl Default for HoneConfig {
    fn default() -> Self {
        Self {
            project: default_project(),
            work_dir: default_work_dir(),
            model: ModelConfig::default(),
            data: DataConfig::default(),
            inference: InferenceConfig::default(),
            training: TrainingConfig::default(),
            gate: GateConfig::default(),
            hardware: HardwareConfig::default(),
            verifiers: VerifiersConfig::default(),
            skills: SkillsConfig::default(),
            harness: HarnessConfig::default(),
            search: SearchConfig::default(),
            rlhf: RlhfConfig::default(),
        }
    }
}

impl HoneConfig {
    pub fn from_file(path: &Path) -> Result<Self> {
        let format = ConfigFormat::from_path(path)?;
        let raw = fs::read_to_string(path)
            .with_context(|| format!("failed to read config file {}", path.display()))?;
        Self::from_str_with_format(&raw, format)
    }

    pub fn from_str_with_format(raw: &str, format: ConfigFormat) -> Result<Self> {
        let cfg: Self = match format {
            ConfigFormat::Yaml => {
                serde_yaml::from_str(raw).context("failed to parse YAML config")?
            }
            ConfigFormat::Toml => toml::from_str(raw).context("failed to parse TOML config")?,
            ConfigFormat::Json => {
                serde_json::from_str(raw).context("failed to parse JSON config")?
            }
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn to_string_pretty(&self, format: ConfigFormat) -> Result<String> {
        match format {
            ConfigFormat::Yaml => {
                serde_yaml::to_string(self).context("failed to serialize YAML config")
            }
            ConfigFormat::Toml => {
                toml::to_string_pretty(self).context("failed to serialize TOML config")
            }
            ConfigFormat::Json => {
                serde_json::to_string_pretty(self).context("failed to serialize JSON config")
            }
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.project.trim().is_empty() {
            bail!("config.project must not be empty");
        }
        if self.model.name.trim().is_empty() {
            bail!("config.model.name must not be empty");
        }
        if self.model.context_length == 0 {
            bail!("config.model.context_length must be greater than 0");
        }
        if !(0.0..=1.0).contains(&self.data.replay_ratio) {
            bail!("config.data.replay_ratio must be in [0.0, 1.0]");
        }
        self.inference.validate()?;
        self.training.validate()?;
        self.gate.validate()?;
        self.hardware.validate()?;
        self.verifiers.validate()?;
        self.skills.validate()?;
        self.harness.validate()?;
        self.search.validate()?;
        self.rlhf.validate()?;
        Ok(())
    }

    pub fn canonical_hash(&self) -> Result<String> {
        let bytes = serde_json::to_vec(self).context("failed to serialize config for hashing")?;
        let digest = Sha256::digest(&bytes);
        let mut hex = String::with_capacity(digest.len() * 2);
        for byte in digest {
            let _ = write!(hex, "{byte:02x}");
        }
        Ok(hex)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_yaml_toml_json() {
        let cfg = HoneConfig::default();
        for fmt in [ConfigFormat::Yaml, ConfigFormat::Toml, ConfigFormat::Json] {
            let encoded = cfg.to_string_pretty(fmt).unwrap();
            let decoded = HoneConfig::from_str_with_format(&encoded, fmt).unwrap();
            assert_eq!(cfg, decoded);
        }
    }

    #[test]
    fn resolve_default_config_path_precedence() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(
            resolve_default_config_path_in(dir.path()),
            dir.path().join("hone.yaml")
        );

        for name in ["hone.json", "hone.toml", "hone.yml", "hone.yaml"] {
            fs::write(dir.path().join(name), "").unwrap();
            assert_eq!(
                resolve_default_config_path_in(dir.path()),
                dir.path().join(name)
            );
        }
    }

    #[test]
    fn validation_rejects_empty_project_and_bad_replay_ratio() {
        let cfg = HoneConfig {
            project: "   ".to_string(),
            ..Default::default()
        };
        assert!(cfg.validate().is_err());

        let mut cfg = HoneConfig::default();
        cfg.data.replay_ratio = 1.5;
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn canonical_hash_is_deterministic() {
        let cfg = HoneConfig::default();
        let h1 = cfg.canonical_hash().unwrap();
        let h2 = cfg.canonical_hash().unwrap();
        assert_eq!(h1, h2);
        assert_eq!(h1.len(), 64);
    }

    #[test]
    fn model_paths_separate_inference_and_training_checkpoints() {
        let mut model = ModelConfig {
            checkpoint_path: Some(PathBuf::from("models/base.gguf")),
            ..Default::default()
        };
        assert_eq!(
            model.resolved_inference_path(),
            Some(Path::new("models/base.gguf"))
        );
        assert_eq!(model.training_checkpoint_path(), None);

        model.checkpoint_path = Some(PathBuf::from("models/base.HGN"));
        assert_eq!(model.training_checkpoint_path(), None);

        model.checkpoint_path = Some(PathBuf::from("models/hf-dir"));
        model.inference_path = Some(PathBuf::from("models/quantized.gguf"));
        assert_eq!(
            model.resolved_inference_path(),
            Some(Path::new("models/quantized.gguf"))
        );
        assert_eq!(
            model.training_checkpoint_path(),
            Some(Path::new("models/hf-dir"))
        );
    }
}
