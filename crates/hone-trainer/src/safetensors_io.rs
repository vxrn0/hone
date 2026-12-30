#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::protocol::write_atomic_bytes;

const MAX_HEADER_BYTES: usize = 256 * 1024 * 1024;

pub const DEFAULT_FREEZE_PATTERNS: &[&str] = &[
    "ngram_embed*",
    "mtp_head*",
    "vision_tower*",
    "vision_model*",
    "visual*",
    "multi_modal_projector*",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Placement {
    FrozenMmapHost,
    StreamLayer,
    TrainableAdapter,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorEntry {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offsets: (usize, usize),
    pub shard_path: PathBuf,
}

impl TensorEntry {
    pub fn nbytes(&self) -> u64 {
        self.data_offsets.1.saturating_sub(self.data_offsets.0) as u64
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct LayerPlan {
    pub layers: BTreeMap<usize, Vec<TensorEntry>>,
    pub shared_tensors: Vec<TensorEntry>,
    pub frozen_mmap: Vec<TensorEntry>,
    pub vram_saved_bytes: u64,
    pub lora_targets: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct F32Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LoraWeights {
    pub rank: usize,
    pub alpha: f32,
    pub base_model: String,
    pub target_modules: Vec<String>,
    pub tensors: BTreeMap<String, F32Tensor>,
}

/// Convert IEEE-754 binary16 bits into `f32`.
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;

    let f32_bits = match exp {
        0 => {
            if frac == 0 {
                sign
            } else {
                let mut f = frac;
                let mut e: u32 = 127 - 14;
                while (f & 0x0400) == 0 {
                    f <<= 1;
                    e -= 1;
                }
                sign | (e << 23) | ((f & 0x03FF) << 13)
            }
        }
        0x1F => {
            if frac == 0 {
                sign | 0x7F80_0000
            } else {
                sign | 0x7FC0_0000 | (frac << 13)
            }
        }
        _ => sign | ((exp + 112) << 23) | (frac << 13),
    };
    f32::from_bits(f32_bits)
}

/// Convert bfloat16 bits into `f32`.
pub fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[derive(Deserialize)]
struct RawTensorSpec {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

/// Parse the JSON header of a `.safetensors` file and return sorted entries plus `data_start_offset`.
pub fn read_safetensors_header(path: &Path) -> Result<(Vec<TensorEntry>, usize)> {
    let mut file =
        File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)
        .with_context(|| format!("failed to read header length {}", path.display()))?;
    let header_len_u64 = u64::from_le_bytes(len_buf);
    if header_len_u64 == 0 || header_len_u64 > MAX_HEADER_BYTES as u64 {
        bail!(
            "invalid safetensors header length {} in {}",
            header_len_u64,
            path.display()
        );
    }
    let header_len = header_len_u64 as usize;
    let mut header_bytes = vec![0u8; header_len];
    file.read_exact(&mut header_bytes)
        .with_context(|| format!("failed to read header {}", path.display()))?;

    let root: Map<String, Value> = serde_json::from_slice(&header_bytes)
        .with_context(|| format!("failed to parse safetensors header {}", path.display()))?;

    let mut entries = Vec::new();
    for (name, val) in root {
        if name == "__metadata__" {
            continue;
        }
        let spec: RawTensorSpec = serde_json::from_value(val)
            .with_context(|| format!("invalid tensor '{}' header in {}", name, path.display()))?;
        let [start, end] = spec.data_offsets;
        if start > end {
            bail!(
                "tensor '{}' has inverted offsets ({}, {})",
                name,
                start,
                end
            );
        }
        entries.push(TensorEntry {
            name,
            dtype: spec.dtype,
            shape: spec.shape,
            data_offsets: (start, end),
            shard_path: path.to_path_buf(),
        });
    }

    entries.sort_by(|a, b| a.name.cmp(&b.name));
    let data_start = 8usize
        .checked_add(header_len)
        .context("safetensors header offset overflow")?;
    Ok((entries, data_start))
}

/// Read all tensors from a `.safetensors` file and decode `F32`, `F16`, or `BF16` into `f32`.
pub fn read_safetensors_as_f32(path: &Path) -> Result<BTreeMap<String, F32Tensor>> {
    let (entries, data_start) = read_safetensors_header(path)?;
    let raw = fs::read(path).with_context(|| format!("failed to read {}", path.display()))?;
    let mut out = BTreeMap::new();

    for entry in entries {
        let start = data_start
            .checked_add(entry.data_offsets.0)
            .context("tensor start offset overflow")?;
        let end = data_start
            .checked_add(entry.data_offsets.1)
            .context("tensor end offset overflow")?;
        if end > raw.len() {
            bail!(
                "tensor '{}' offsets ({}, {}) exceed file size {}",
                entry.name,
                start,
                end,
                raw.len()
            );
        }
        let slice = &raw[start..end];
        let expected_elems = entry
            .shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .with_context(|| format!("tensor '{}' shape overflow", entry.name))?;

        let data = match entry.dtype.as_str() {
            "F32" => {
                if slice.len() != expected_elems.saturating_mul(4) {
                    bail!("tensor '{}' F32 byte length mismatch", entry.name);
                }
                slice
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(f32::from_le_bytes)
                    .collect()
            }
            "F16" => {
                if slice.len() != expected_elems.saturating_mul(2) {
                    bail!("tensor '{}' F16 byte length mismatch", entry.name);
                }
                slice
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .copied()
                    .map(|c| f16_bits_to_f32(u16::from_le_bytes(c)))
                    .collect()
            }
            "BF16" => {
                if slice.len() != expected_elems.saturating_mul(2) {
                    bail!("tensor '{}' BF16 byte length mismatch", entry.name);
                }
                slice
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .copied()
                    .map(|c| bf16_bits_to_f32(u16::from_le_bytes(c)))
                    .collect()
            }
            other => bail!("unsupported dtype '{}' for tensor '{}'", other, entry.name),
        };

        out.insert(
            entry.name,
            F32Tensor {
                shape: entry.shape,
                data,
            },
        );
    }

    Ok(out)
}

/// Write `F32` tensors and optional `__metadata__` atomically to a `.safetensors` file.
pub fn write_safetensors_f32(
    path: &Path,
    tensors: &BTreeMap<String, F32Tensor>,
    metadata: Option<&BTreeMap<String, String>>,
) -> Result<()> {
    let mut header = Map::new();
    if let Some(meta) = metadata {
        header.insert("__metadata__".to_string(), serde_json::to_value(meta)?);
    }

    let mut offset: usize = 0;
    for (name, tensor) in tensors {
        let expected_elems = tensor
            .shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .with_context(|| format!("tensor '{}' shape overflow", name))?;
        if expected_elems != tensor.data.len() {
            bail!(
                "tensor '{}' shape product {} != data len {}",
                name,
                expected_elems,
                tensor.data.len()
            );
        }
        let byte_len = tensor
            .data
            .len()
            .checked_mul(4)
            .context("tensor byte size overflow")?;
        let end = offset
            .checked_add(byte_len)
            .context("safetensors data offset overflow")?;
        header.insert(
            name.clone(),
            json!({
                "dtype": "F32",
                "shape": tensor.shape,
                "data_offsets": [offset, end],
            }),
        );
        offset = end;
    }

    let header_bytes = serde_json::to_vec(&header)?;
    if header_bytes.len() > MAX_HEADER_BYTES {
        bail!("safetensors header exceeds maximum size");
    }

    let mut buf = Vec::with_capacity(8 + header_bytes.len() + offset);
    buf.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    buf.extend_from_slice(&header_bytes);
    for tensor in tensors.values() {
        for &val in &tensor.data {
            buf.extend_from_slice(&val.to_le_bytes());
        }
    }

    write_atomic_bytes(path, &buf)
}

/// Save a PEFT-compatible LoRA adapter (`adapter_model.safetensors` + `adapter_config.json`).
pub fn save_adapter_safetensors(dir: &Path, weights: &LoraWeights) -> Result<PathBuf> {
    let safetensors_path = dir.join("adapter_model.safetensors");
    let metadata = BTreeMap::from([("format".to_string(), "pt".to_string())]);
    write_safetensors_f32(&safetensors_path, &weights.tensors, Some(&metadata))?;

    let config = json!({
        "peft_type": "LORA",
        "r": weights.rank,
        "lora_alpha": weights.alpha,
        "target_modules": weights.target_modules,
        "base_model_name_or_path": weights.base_model,
        "bias": "none",
        "task_type": "CAUSAL_LM",
    });
    let config_bytes = serde_json::to_vec_pretty(&config)?;
    write_atomic_bytes(&dir.join("adapter_config.json"), &config_bytes)?;
    Ok(safetensors_path)
}

fn resolve_adapter_safetensors_path(dir_or_file: &Path) -> Result<(PathBuf, Option<&Path>)> {
    if dir_or_file.is_file() {
        if dir_or_file.extension().and_then(|e| e.to_str()) != Some("safetensors") {
            bail!("expected .safetensors file: {}", dir_or_file.display());
        }
        return Ok((dir_or_file.to_path_buf(), dir_or_file.parent()));
    }
    if !dir_or_file.is_dir() {
        bail!("adapter path does not exist: {}", dir_or_file.display());
    }
    for candidate in ["adapter_model.safetensors", "adapter.safetensors"] {
        let path = dir_or_file.join(candidate);
        if path.is_file() {
            return Ok((path, Some(dir_or_file)));
        }
    }
    bail!(
        "no adapter_model.safetensors or adapter.safetensors found in {}",
        dir_or_file.display()
    );
}

/// Linearly interpolates two LoRA safetensors adapters in safe Rust:
/// `W_merged = (1.0 - alpha) * W_prev + alpha * W_cand`.
/// Rejects mismatched tensor keys, shapes, dtypes, and out-of-range `alpha`.
pub fn merge_lora_adapters_linear(
    prev_dir: &Path,
    cand_dir: &Path,
    out_dir: &Path,
    alpha: f64,
) -> Result<PathBuf> {
    if !(alpha.is_finite() && alpha > 0.0 && alpha < 1.0) {
        bail!("merge alpha must be finite and in (0.0, 1.0), got {alpha}");
    }

    let (prev_file, prev_cfg_dir) = resolve_adapter_safetensors_path(prev_dir)?;
    let (cand_file, cand_cfg_dir) = resolve_adapter_safetensors_path(cand_dir)?;

    let (prev_entries, _) = read_safetensors_header(&prev_file)?;
    let (cand_entries, _) = read_safetensors_header(&cand_file)?;
    if prev_entries.len() != cand_entries.len() {
        bail!(
            "cannot merge adapters with different tensor counts ({} vs {})",
            prev_entries.len(),
            cand_entries.len()
        );
    }
    for (p, c) in prev_entries.iter().zip(cand_entries.iter()) {
        if p.name != c.name {
            bail!(
                "cannot merge adapters with mismatched tensor names ('{}' vs '{}')",
                p.name,
                c.name
            );
        }
        if p.shape != c.shape {
            bail!(
                "cannot merge tensor '{}' with mismatched shapes ({:?} vs {:?})",
                p.name,
                p.shape,
                c.shape
            );
        }
        if p.dtype != c.dtype {
            bail!(
                "cannot merge tensor '{}' with mismatched dtypes ('{}' vs '{}')",
                p.name,
                p.dtype,
                c.dtype
            );
        }
    }

    let prev_tensors = read_safetensors_as_f32(&prev_file)?;
    let cand_tensors = read_safetensors_as_f32(&cand_file)?;
    let one_minus_alpha = 1.0 - alpha;

    let mut merged = BTreeMap::new();
    for (name, prev_t) in prev_tensors {
        let cand_t = cand_tensors
            .get(&name)
            .with_context(|| format!("missing tensor '{name}' in candidate adapter"))?;
        if prev_t.data.len() != cand_t.data.len() {
            bail!(
                "tensor '{name}' element count mismatch ({} vs {})",
                prev_t.data.len(),
                cand_t.data.len()
            );
        }
        let mut data = Vec::with_capacity(prev_t.data.len());
        for (&pv, &cv) in prev_t.data.iter().zip(cand_t.data.iter()) {
            let val = (one_minus_alpha * (pv as f64) + alpha * (cv as f64)) as f32;
            if !val.is_finite() {
                bail!("merged tensor '{name}' produced non-finite value {val}");
            }
            data.push(val);
        }
        merged.insert(
            name,
            F32Tensor {
                shape: prev_t.shape,
                data,
            },
        );
    }

    let out_file = out_dir.join("adapter_model.safetensors");
    let metadata = BTreeMap::from([
        ("format".to_string(), "pt".to_string()),
        ("hone_merge_alpha".to_string(), format!("{alpha}")),
    ]);
    write_safetensors_f32(&out_file, &merged, Some(&metadata))?;

    let cfg_src = cand_cfg_dir
        .map(|d| d.join("adapter_config.json"))
        .filter(|p| p.is_file())
        .or_else(|| {
            prev_cfg_dir
                .map(|d| d.join("adapter_config.json"))
                .filter(|p| p.is_file())
        });
    if let Some(src) = cfg_src {
        let bytes = fs::read(&src)
            .with_context(|| format!("failed to read adapter config {}", src.display()))?;
        write_atomic_bytes(&out_dir.join("adapter_config.json"), &bytes)?;
    }

    Ok(out_file)
}

/// Discover sorted `.safetensors` shard paths from a single file, an index JSON, or a directory.
pub fn discover_shards(path: &Path) -> Result<Vec<PathBuf>> {
    if path.is_file() {
        if path.extension().and_then(|e| e.to_str()) != Some("safetensors") {
            bail!("expected .safetensors file: {}", path.display());
        }
        return Ok(vec![path.to_path_buf()]);
    }
    if !path.is_dir() {
        bail!("checkpoint path does not exist: {}", path.display());
    }

    let index_path = path.join("model.safetensors.index.json");
    if index_path.is_file() {
        let raw = fs::read_to_string(&index_path)
            .with_context(|| format!("failed to read {}", index_path.display()))?;
        let val: Value = serde_json::from_str(&raw)
            .with_context(|| format!("failed to parse {}", index_path.display()))?;
        let weight_map = val
            .get("weight_map")
            .and_then(Value::as_object)
            .with_context(|| format!("missing weight_map in {}", index_path.display()))?;
        let mut names = BTreeSet::new();
        for shard_val in weight_map.values() {
            let s = shard_val
                .as_str()
                .context("weight_map value is not a string")?;
            names.insert(s.to_string());
        }
        if names.is_empty() {
            bail!("empty weight_map in {}", index_path.display());
        }
        let mut shards = Vec::with_capacity(names.len());
        for name in names {
            let shard = path.join(&name);
            if !shard.is_file() {
                bail!("indexed shard does not exist: {}", shard.display());
            }
            shards.push(shard);
        }
        return Ok(shards);
    }

    let mut shards = Vec::new();
    for entry in fs::read_dir(path).with_context(|| format!("failed to read {}", path.display()))? {
        let p = entry?.path();
        if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
            shards.push(p);
        }
    }
    shards.sort();
    if shards.is_empty() {
        bail!("no .safetensors files found in {}", path.display());
    }
    Ok(shards)
}

/// Match `text` against a glob `pattern` supporting `*` and `?`.
pub fn wildcard_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star_p, mut star_t) = (None, 0usize);

    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_p = Some(pi);
            star_t = ti;
            pi += 1;
        } else if let Some(sp) = star_p {
            pi = sp + 1;
            star_t += 1;
            ti = star_t;
        } else {
            return false;
        }
    }

    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

/// Extract a transformer layer index from tensor names containing `.layers.<idx>.`, `.h.<idx>.`,
/// `.blocks.<idx>.`, or prefix `layers.<idx>.`.
pub fn extract_layer_index(name: &str) -> Option<usize> {
    let parts: Vec<&str> = name.split('.').collect();
    for (i, &seg) in parts.iter().enumerate() {
        if i + 2 >= parts.len() {
            break;
        }
        let valid_prefix =
            (i == 0 && seg == "layers") || (i > 0 && matches!(seg, "layers" | "h" | "blocks"));
        if valid_prefix {
            let idx_str = parts[i + 1];
            if !idx_str.is_empty() && idx_str.bytes().all(|b| b.is_ascii_digit()) {
                return idx_str.parse::<usize>().ok();
            }
        }
    }
    None
}

/// Inspect checkpoint shards and partition tensors into frozen mmap, per-layer, and shared buckets.
pub fn inspect_layer_plan(
    checkpoint_path: &Path,
    freeze_patterns: &[String],
    requested_targets: &[String],
) -> Result<LayerPlan> {
    let default_owned: Vec<String>;
    let patterns: &[String] = if freeze_patterns.is_empty() {
        default_owned = DEFAULT_FREEZE_PATTERNS
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        &default_owned
    } else {
        freeze_patterns
    };

    let shards = discover_shards(checkpoint_path)?;
    let mut plan = LayerPlan::default();
    let mut active_segments = BTreeSet::new();

    for shard in shards {
        let (entries, _) = read_safetensors_header(&shard)?;
        for entry in entries {
            let frozen = patterns.iter().any(|pat| {
                wildcard_match(pat, &entry.name)
                    || entry.name.split('.').any(|seg| wildcard_match(pat, seg))
            });
            if frozen {
                plan.vram_saved_bytes = plan.vram_saved_bytes.saturating_add(entry.nbytes());
                plan.frozen_mmap.push(entry);
            } else {
                for seg in entry.name.split('.') {
                    active_segments.insert(seg.to_string());
                }
                if let Some(idx) = extract_layer_index(&entry.name) {
                    plan.layers.entry(idx).or_default().push(entry);
                } else {
                    plan.shared_tensors.push(entry);
                }
            }
        }
    }

    let matched: Vec<String> = requested_targets
        .iter()
        .filter(|t| active_segments.contains(t.as_str()))
        .cloned()
        .collect();
    plan.lora_targets = if matched.is_empty() {
        requested_targets.to_vec()
    } else {
        matched
    };

    Ok(plan)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn float_decoders_exact_cases() {
        assert_eq!(f16_bits_to_f32(0x0000).to_bits(), 0.0f32.to_bits());
        assert_eq!(f16_bits_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
        assert_eq!(f16_bits_to_f32(0x3C00), 1.0f32);
        assert_eq!(f16_bits_to_f32(0xC100), -2.5f32);
        assert_eq!(f16_bits_to_f32(0x0001), 2.0f32.powi(-24));
        assert_eq!(f16_bits_to_f32(0x7C00), f32::INFINITY);
        assert_eq!(f16_bits_to_f32(0xFC00), f32::NEG_INFINITY);
        assert!(f16_bits_to_f32(0x7E00).is_nan());

        assert_eq!(bf16_bits_to_f32(0x0000).to_bits(), 0.0f32.to_bits());
        assert_eq!(bf16_bits_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
        assert_eq!(bf16_bits_to_f32(0x3F80), 1.0f32);
        assert_eq!(bf16_bits_to_f32(0xC020), -2.5f32);
        assert_eq!(
            bf16_bits_to_f32(0x0001),
            2.0f32.powi(-126) * 2.0f32.powi(-7)
        );
        assert_eq!(bf16_bits_to_f32(0x7F80), f32::INFINITY);
    }

    #[test]
    fn safetensors_f32_roundtrip_and_f16_bf16_read() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("weights.safetensors");
        let mut tensors = BTreeMap::new();
        tensors.insert(
            "a.weight".to_string(),
            F32Tensor {
                shape: vec![2, 2],
                data: vec![1.0, -2.5, 0.25, 4.0],
            },
        );
        let meta = BTreeMap::from([("format".to_string(), "pt".to_string())]);
        write_safetensors_f32(&path, &tensors, Some(&meta)).unwrap();
        let loaded = read_safetensors_as_f32(&path).unwrap();
        assert_eq!(loaded, tensors);

        let mixed_path = dir.path().join("mixed.safetensors");
        let header = serde_json::to_vec(&json!({
            "h": { "dtype": "F16", "shape": [2], "data_offsets": [0, 4] },
            "b": { "dtype": "BF16", "shape": [2], "data_offsets": [4, 8] }
        }))
        .unwrap();
        let mut raw = Vec::new();
        raw.extend_from_slice(&(header.len() as u64).to_le_bytes());
        raw.extend_from_slice(&header);
        raw.extend_from_slice(&0x3C00u16.to_le_bytes()); // 1.0 f16
        raw.extend_from_slice(&0xC100u16.to_le_bytes()); // -2.5 f16
        raw.extend_from_slice(&0x3F80u16.to_le_bytes()); // 1.0 bf16
        raw.extend_from_slice(&0xC020u16.to_le_bytes()); // -2.5 bf16
        write_atomic_bytes(&mixed_path, &raw).unwrap();

        let mixed = read_safetensors_as_f32(&mixed_path).unwrap();
        assert_eq!(mixed["h"].data, vec![1.0, -2.5]);
        assert_eq!(mixed["b"].data, vec![1.0, -2.5]);
    }

    #[test]
    fn save_adapter_writes_safetensors_and_config() {
        let dir = tempfile::tempdir().unwrap();
        let weights = LoraWeights {
            rank: 8,
            alpha: 16.0,
            base_model: "org/model".to_string(),
            target_modules: vec!["q_proj".to_string(), "v_proj".to_string()],
            tensors: BTreeMap::from([(
                "base_model.model.layers.0.self_attn.q_proj.lora_A.weight".to_string(),
                F32Tensor {
                    shape: vec![8, 4],
                    data: vec![0.5; 32],
                },
            )]),
        };
        let out_path = save_adapter_safetensors(dir.path(), &weights).unwrap();
        assert_eq!(out_path, dir.path().join("adapter_model.safetensors"));
        assert!(out_path.is_file());
        let cfg_raw = fs::read_to_string(dir.path().join("adapter_config.json")).unwrap();
        let cfg: Value = serde_json::from_str(&cfg_raw).unwrap();
        assert_eq!(cfg["peft_type"], "LORA");
        assert_eq!(cfg["r"], 8);
        assert_eq!(cfg["lora_alpha"], 16.0);
        assert_eq!(cfg["base_model_name_or_path"], "org/model");
        assert_eq!(cfg["bias"], "none");
        assert_eq!(cfg["task_type"], "CAUSAL_LM");
    }

    #[test]
    fn inspect_layer_plan_separates_layers_shared_and_frozen() {
        let dir = tempfile::tempdir().unwrap();
        let shard = dir.path().join("model.safetensors");
        let tensors = BTreeMap::from([
            (
                "model.embed_tokens.weight".to_string(),
                F32Tensor {
                    shape: vec![2, 2],
                    data: vec![1.0; 4],
                },
            ),
            (
                "model.layers.0.self_attn.q_proj.weight".to_string(),
                F32Tensor {
                    shape: vec![2, 2],
                    data: vec![1.0; 4],
                },
            ),
            (
                "vision_tower.encoder.layers.0.weight".to_string(),
                F32Tensor {
                    shape: vec![4, 4],
                    data: vec![1.0; 16],
                },
            ),
        ]);
        write_safetensors_f32(&shard, &tensors, None).unwrap();

        let requested = vec!["q_proj".to_string(), "gate_proj".to_string()];
        let plan = inspect_layer_plan(dir.path(), &[], &requested).unwrap();
        assert_eq!(plan.layers.len(), 1);
        assert_eq!(plan.layers[&0].len(), 1);
        assert_eq!(plan.shared_tensors.len(), 1);
        assert_eq!(plan.frozen_mmap.len(), 1);
        assert_eq!(plan.vram_saved_bytes, 64);
        assert_eq!(plan.lora_targets, vec!["q_proj".to_string()]);
    }

    #[test]
    fn merge_lora_adapters_linear_interpolates_and_validates() {
        let dir = tempfile::tempdir().unwrap();
        let prev_dir = dir.path().join("prev");
        let cand_dir = dir.path().join("cand");
        let out_dir = dir.path().join("merged");

        let mk = |vals: Vec<f32>, shape: Vec<usize>| LoraWeights {
            rank: 2,
            alpha: 4.0,
            base_model: "org/model".to_string(),
            target_modules: vec!["q_proj".to_string()],
            tensors: BTreeMap::from([(
                "base_model.model.layers.0.self_attn.q_proj.lora_A.weight".to_string(),
                F32Tensor { shape, data: vals },
            )]),
        };

        save_adapter_safetensors(&prev_dir, &mk(vec![1.0, 2.0, -4.0, 0.0], vec![2, 2])).unwrap();
        save_adapter_safetensors(&cand_dir, &mk(vec![3.0, 6.0, 0.0, 4.0], vec![2, 2])).unwrap();

        let merged_path = merge_lora_adapters_linear(&prev_dir, &cand_dir, &out_dir, 0.25).unwrap();
        assert_eq!(merged_path, out_dir.join("adapter_model.safetensors"));
        assert!(out_dir.join("adapter_config.json").is_file());
        let loaded = read_safetensors_as_f32(&merged_path).unwrap();
        let got = &loaded["base_model.model.layers.0.self_attn.q_proj.lora_A.weight"].data;
        assert_eq!(got, &vec![1.5, 3.0, -3.0, 1.0]);

        // Reject out-of-range alpha.
        assert!(merge_lora_adapters_linear(&prev_dir, &cand_dir, &out_dir, 0.0).is_err());
        assert!(merge_lora_adapters_linear(&prev_dir, &cand_dir, &out_dir, 1.0).is_err());

        // Reject mismatched shape.
        let bad_shape = dir.path().join("bad_shape");
        save_adapter_safetensors(&bad_shape, &mk(vec![1.0, 2.0], vec![1, 2])).unwrap();
        assert!(merge_lora_adapters_linear(&prev_dir, &bad_shape, &out_dir, 0.5).is_err());

        // Reject mismatched dtype (F16 vs F32).
        let bad_dtype = dir.path().join("bad_dtype");
        let header = serde_json::to_vec(&json!({
            "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": {
                "dtype": "F16",
                "shape": [2, 2],
                "data_offsets": [0, 8]
            }
        }))
        .unwrap();
        let mut raw = Vec::new();
        raw.extend_from_slice(&(header.len() as u64).to_le_bytes());
        raw.extend_from_slice(&header);
        for _ in 0..4 {
            raw.extend_from_slice(&0x3C00u16.to_le_bytes());
        }
        write_atomic_bytes(&bad_dtype.join("adapter_model.safetensors"), &raw).unwrap();
        assert!(merge_lora_adapters_linear(&prev_dir, &bad_dtype, &out_dir, 0.5).is_err());

        // Reject mismatched tensor key sets.
        let bad_keys = dir.path().join("bad_keys");
        let mut other = mk(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
        other.tensors.insert(
            "base_model.model.layers.0.self_attn.v_proj.lora_A.weight".to_string(),
            F32Tensor {
                shape: vec![2, 2],
                data: vec![0.0; 4],
            },
        );
        save_adapter_safetensors(&bad_keys, &other).unwrap();
        assert!(merge_lora_adapters_linear(&prev_dir, &bad_keys, &out_dir, 0.5).is_err());
    }
}
