use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use tempfile::NamedTempFile;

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
pub enum TrainAlgorithm {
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

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallRecord {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCallRecord>,
}

impl ChatMessage {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            tool_call_id: None,
            name: None,
            tool_calls: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BatchItem {
    pub task_id: String,
    pub prompt: String,
    #[serde(default)]
    pub system_prompt: Option<String>,
    #[serde(default)]
    pub messages: Vec<ChatMessage>,
    pub response: String,
    pub reward: f64,
    pub advantage: f64,
    pub hard_pass: bool,
    #[serde(default)]
    pub mean_logprob: Option<f64>,
    #[serde(default)]
    pub token_ids: Option<Vec<u32>>,
    #[serde(default)]
    pub token_logprobs: Option<Vec<f64>>,
    #[serde(default)]
    pub group_id: Option<String>,
    #[serde(default = "default_item_weight")]
    pub weight: f64,
}

fn default_item_weight() -> f64 {
    1.0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreferencePair {
    pub task_id: String,
    pub prompt: String,
    #[serde(default)]
    pub system_prompt: Option<String>,
    #[serde(default)]
    pub messages: Vec<ChatMessage>,
    pub chosen: String,
    pub rejected: String,
    pub chosen_reward: f64,
    pub rejected_reward: f64,
    pub margin: f64,
}

fn default_batch_version() -> u32 {
    2
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainBatch {
    #[serde(default = "default_batch_version")]
    pub version: u32,
    #[serde(default)]
    pub items: Vec<BatchItem>,
    #[serde(default)]
    pub preferences: Vec<PreferencePair>,
}

impl Default for TrainBatch {
    fn default() -> Self {
        Self {
            version: default_batch_version(),
            items: Vec::new(),
            preferences: Vec::new(),
        }
    }
}

fn default_lora_rank() -> usize {
    16
}

fn default_lora_alpha() -> f32 {
    32.0
}

fn default_lora_dropout() -> f32 {
    0.05
}

fn default_target_modules() -> Vec<String> {
    [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]
    .into_iter()
    .map(String::from)
    .collect()
}

fn default_lr() -> f64 {
    2e-4
}

fn default_epochs() -> usize {
    1
}

fn default_batch_size() -> usize {
    2
}

fn default_grad_accum() -> usize {
    4
}

fn default_max_seq_len() -> usize {
    4096
}

fn default_kl_beta() -> f64 {
    0.04
}

fn default_weight_decay() -> f64 {
    0.01
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainJob {
    pub backend: TrainerBackend,
    pub algorithm: TrainAlgorithm,
    pub model_name: String,
    #[serde(default)]
    pub checkpoint_path: Option<PathBuf>,
    #[serde(default)]
    pub resume_adapter_dir: Option<PathBuf>,
    pub batch_path: PathBuf,
    pub output_adapter_dir: PathBuf,
    pub metrics_path: PathBuf,
    #[serde(default)]
    pub export_gguf_path: Option<PathBuf>,
    #[serde(default)]
    pub quantization: QuantizationKind,
    #[serde(default = "default_lora_rank")]
    pub lora_rank: usize,
    #[serde(default = "default_lora_alpha")]
    pub lora_alpha: f32,
    #[serde(default = "default_lora_dropout")]
    pub lora_dropout: f32,
    #[serde(default = "default_target_modules")]
    pub target_modules: Vec<String>,
    #[serde(default = "default_lr")]
    pub learning_rate: f64,
    #[serde(default = "default_epochs")]
    pub epochs: usize,
    #[serde(default = "default_batch_size")]
    pub batch_size: usize,
    #[serde(default = "default_grad_accum")]
    pub grad_accum_steps: usize,
    #[serde(default = "default_max_seq_len")]
    pub max_seq_len: usize,
    #[serde(default = "default_kl_beta")]
    pub kl_beta: f64,
    #[serde(default = "default_weight_decay")]
    pub weight_decay: f64,
    #[serde(default)]
    pub stream_layers: bool,
    #[serde(default)]
    pub python_bin: Option<PathBuf>,
    #[serde(default)]
    pub tool_bin: Option<PathBuf>,
    #[serde(default)]
    pub external_cmd: Option<String>,
    #[serde(default)]
    pub extra_env: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct TrainMetrics {
    pub backend: String,
    pub algorithm: String,
    pub steps: usize,
    pub samples_used: usize,
    pub loss: Option<f64>,
    pub adapter_path: PathBuf,
    #[serde(default)]
    pub gguf_path: Option<PathBuf>,
    #[serde(default)]
    pub trainable_params: Option<u64>,
    #[serde(default)]
    pub vram_saved_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_lr: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_epochs: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lineage_depth: Option<usize>,
    #[serde(default)]
    pub duration_secs: f64,
    #[serde(default)]
    pub notes: String,
}

/// Atomically write `bytes` to `path` via a temp file in the same directory.
pub fn write_atomic_bytes(path: &Path, bytes: &[u8]) -> Result<()> {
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

    if let Ok(dir) = File::open(parent) {
        let _ = dir.sync_all();
    }
    Ok(())
}

/// Load a `TrainJob` from `.yaml`/`.yml`, `.toml`, or `.json`.
pub fn load_job(path: &Path) -> Result<TrainJob> {
    let raw = fs::read_to_string(path)
        .with_context(|| format!("failed to read job file {}", path.display()))?;
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase());

    match ext.as_deref() {
        Some("yaml" | "yml") => serde_yaml::from_str(&raw)
            .with_context(|| format!("failed to parse YAML job {}", path.display())),
        Some("toml") => toml::from_str(&raw)
            .with_context(|| format!("failed to parse TOML job {}", path.display())),
        Some("json") => serde_json::from_str(&raw)
            .with_context(|| format!("failed to parse JSON job {}", path.display())),
        Some(other) => bail!("unsupported job file extension: .{other}"),
        None => bail!("job file has no extension: {}", path.display()),
    }
}

/// Save a `TrainJob` as YAML using atomic file replacement.
pub fn save_job_yaml(job: &TrainJob, path: &Path) -> Result<()> {
    let yaml = serde_yaml::to_string(job).context("failed to serialize TrainJob to YAML")?;
    write_atomic_bytes(path, yaml.as_bytes())
}

/// Load a `TrainBatch` from either a v2 JSON document or legacy `BatchItem` JSONL.
pub fn load_batch(path: &Path) -> Result<TrainBatch> {
    let raw = fs::read_to_string(path)
        .with_context(|| format!("failed to read batch file {}", path.display()))?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(TrainBatch::default());
    }

    if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
        if val.as_object().is_some_and(|obj| {
            obj.contains_key("version")
                || obj.contains_key("items")
                || obj.contains_key("preferences")
        }) {
            return serde_json::from_value(val)
                .with_context(|| format!("failed to parse TrainBatch JSON {}", path.display()));
        }
    }

    let mut items = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let item: BatchItem = serde_json::from_str(line).with_context(|| {
            format!(
                "failed to parse JSONL line {} in {}",
                idx + 1,
                path.display()
            )
        })?;
        items.push(item);
    }

    Ok(TrainBatch {
        version: default_batch_version(),
        items,
        preferences: Vec::new(),
    })
}

/// Save a `TrainBatch` as pretty JSON using atomic file replacement.
pub fn save_batch(batch: &TrainBatch, path: &Path) -> Result<()> {
    let json =
        serde_json::to_vec_pretty(batch).context("failed to serialize TrainBatch to JSON")?;
    write_atomic_bytes(path, &json)
}

/// Write `TrainMetrics` as pretty JSON using atomic file replacement.
pub fn write_metrics(metrics: &TrainMetrics, path: &Path) -> Result<()> {
    let json =
        serde_json::to_vec_pretty(metrics).context("failed to serialize TrainMetrics to JSON")?;
    write_atomic_bytes(path, &json)
}

/// Read `TrainMetrics` from JSON.
pub fn read_metrics(path: &Path) -> Result<TrainMetrics> {
    let raw = fs::read_to_string(path)
        .with_context(|| format!("failed to read metrics file {}", path.display()))?;
    serde_json::from_str(&raw)
        .with_context(|| format!("failed to parse TrainMetrics JSON {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_job() -> TrainJob {
        TrainJob {
            backend: TrainerBackend::Soup,
            algorithm: TrainAlgorithm::Grpo,
            model_name: "Qwen/Qwen2.5-7B-Instruct".to_string(),
            checkpoint_path: None,
            resume_adapter_dir: None,
            batch_path: PathBuf::from("batch.json"),
            output_adapter_dir: PathBuf::from("out/adapter"),
            metrics_path: PathBuf::from("out/metrics.json"),
            export_gguf_path: None,
            quantization: QuantizationKind::FourBit,
            lora_rank: 16,
            lora_alpha: 32.0,
            lora_dropout: 0.05,
            target_modules: default_target_modules(),
            learning_rate: 2e-4,
            epochs: 1,
            batch_size: 2,
            grad_accum_steps: 4,
            max_seq_len: 4096,
            kl_beta: 0.04,
            weight_decay: 0.01,
            stream_layers: false,
            python_bin: None,
            tool_bin: None,
            external_cmd: None,
            extra_env: BTreeMap::new(),
        }
    }

    #[test]
    fn job_roundtrip_yaml_toml_json() {
        let dir = tempfile::tempdir().unwrap();
        let job = sample_job();

        let yaml_path = dir.path().join("job.yaml");
        save_job_yaml(&job, &yaml_path).unwrap();
        assert_eq!(load_job(&yaml_path).unwrap(), job);

        let toml_path = dir.path().join("job.toml");
        write_atomic_bytes(&toml_path, toml::to_string(&job).unwrap().as_bytes()).unwrap();
        assert_eq!(load_job(&toml_path).unwrap(), job);

        let json_path = dir.path().join("job.json");
        write_atomic_bytes(&json_path, serde_json::to_vec(&job).unwrap().as_slice()).unwrap();
        assert_eq!(load_job(&json_path).unwrap(), job);
    }

    #[test]
    fn rejects_native_backend() {
        let dir = tempfile::tempdir().unwrap();
        let json_path = dir.path().join("bad.json");
        let mut value = serde_json::to_value(sample_job()).unwrap();
        value["backend"] = serde_json::json!("native");
        write_atomic_bytes(&json_path, serde_json::to_vec(&value).unwrap().as_slice()).unwrap();

        assert!(load_job(&json_path).is_err());
    }

    #[test]
    fn batch_v2_and_jsonl_and_honest_logprob_default() {
        let dir = tempfile::tempdir().unwrap();
        let jsonl_path = dir.path().join("legacy.jsonl");
        let line = r#"{"task_id":"t1","prompt":"hi","response":"ok","reward":1.0,"advantage":0.5,"hard_pass":true}"#;
        write_atomic_bytes(&jsonl_path, line.as_bytes()).unwrap();

        let loaded_jsonl = load_batch(&jsonl_path).unwrap();
        assert_eq!(loaded_jsonl.version, 2);
        assert_eq!(loaded_jsonl.items.len(), 1);
        assert_eq!(loaded_jsonl.items[0].mean_logprob, None);

        let v2_path = dir.path().join("batch.json");
        let batch = TrainBatch {
            version: 2,
            items: loaded_jsonl.items.clone(),
            preferences: vec![PreferencePair {
                task_id: "t2".to_string(),
                prompt: "p".to_string(),
                system_prompt: None,
                messages: vec![],
                chosen: "good".to_string(),
                rejected: "bad".to_string(),
                chosen_reward: 1.0,
                rejected_reward: 0.0,
                margin: 1.0,
            }],
        };
        save_batch(&batch, &v2_path).unwrap();
        assert_eq!(load_batch(&v2_path).unwrap(), batch);
    }

    #[test]
    fn atomic_bytes_and_metrics_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let metrics_path = dir.path().join("nested/metrics.json");
        let metrics = TrainMetrics {
            backend: "mock".to_string(),
            algorithm: "rft".to_string(),
            steps: 10,
            samples_used: 20,
            loss: None,
            adapter_path: PathBuf::from("adapter"),
            gguf_path: None,
            trainable_params: Some(1024),
            vram_saved_bytes: None,
            effective_lr: None,
            effective_epochs: None,
            lineage_depth: None,
            duration_secs: 1.25,
            notes: "ok".to_string(),
        };

        write_metrics(&metrics, &metrics_path).unwrap();
        assert_eq!(read_metrics(&metrics_path).unwrap(), metrics);
    }
}
