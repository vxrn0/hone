use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::config::{HoneConfig, QuantizationKind};
use crate::hardware::HardwareProfile;

const MIB: u64 = 1024 * 1024;
const MAX_SAFETENSORS_HEADER_BYTES: u64 = 128 * MIB;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryTier {
    VramPinned,
    VramHotExpertCache,
    RamStream,
    DiskFrozenMmap,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorMeta {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub nbytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanSource {
    CheckpointSafetensors,
    ConfigJsonEstimate,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TierAssignment {
    pub name: String,
    pub nbytes: u64,
    pub tier: MemoryTier,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TieringPlan {
    pub source: PlanSource,
    pub vram_budget_bytes: u64,
    pub ram_budget_bytes: u64,
    pub activation_reserve_bytes: u64,
    pub vram_pinned_bytes: u64,
    pub vram_hot_cache_bytes: u64,
    pub ram_stream_bytes: u64,
    pub disk_mmap_bytes: u64,
    pub vram_overflow_bytes: u64,
    pub ram_overflow_bytes: u64,
    pub total_model_bytes: u64,
    pub assignments: Vec<TierAssignment>,
}

/// Reads the JSON header from a `.safetensors` file without loading tensor weights.
pub fn read_safetensors_header(path: &Path) -> Result<Vec<TensorMeta>> {
    let mut file = File::open(path)
        .with_context(|| format!("failed to open safetensors file {}", path.display()))?;

    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf).with_context(|| {
        format!(
            "failed to read safetensors header length in {}",
            path.display()
        )
    })?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len == 0 || header_len > MAX_SAFETENSORS_HEADER_BYTES {
        bail!(
            "invalid safetensors header length {header_len} bytes in {} (max {MAX_SAFETENSORS_HEADER_BYTES})",
            path.display()
        );
    }

    let header_len_usize = usize::try_from(header_len)
        .with_context(|| format!("header length overflows usize in {}", path.display()))?;
    let mut header_bytes = vec![0u8; header_len_usize];
    file.read_exact(&mut header_bytes).with_context(|| {
        format!(
            "failed to read safetensors header body in {}",
            path.display()
        )
    })?;

    let parsed: Value = serde_json::from_slice(&header_bytes)
        .with_context(|| format!("invalid JSON in safetensors header {}", path.display()))?;
    let obj = parsed.as_object().with_context(|| {
        format!(
            "safetensors header must be a JSON object in {}",
            path.display()
        )
    })?;

    let mut tensors = Vec::with_capacity(obj.len());
    for (name, meta) in obj {
        if name == "__metadata__" {
            continue;
        }
        let dtype = meta
            .get("dtype")
            .and_then(Value::as_str)
            .with_context(|| format!("missing tensor dtype for '{name}' in {}", path.display()))?
            .to_string();
        let shape_arr = meta
            .get("shape")
            .and_then(Value::as_array)
            .with_context(|| format!("missing tensor shape for '{name}' in {}", path.display()))?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        for dim in shape_arr {
            let val = dim.as_u64().with_context(|| {
                format!("invalid shape dimension for '{name}' in {}", path.display())
            })?;
            shape.push(usize::try_from(val).context("shape dimension overflows usize")?);
        }
        let offsets = meta
            .get("data_offsets")
            .and_then(Value::as_array)
            .with_context(|| format!("missing data_offsets for '{name}' in {}", path.display()))?;
        if offsets.len() != 2 {
            bail!("expected 2 data_offsets for '{name}' in {}", path.display());
        }
        let start = offsets[0]
            .as_u64()
            .with_context(|| format!("invalid start offset for '{name}' in {}", path.display()))?;
        let end = offsets[1]
            .as_u64()
            .with_context(|| format!("invalid end offset for '{name}' in {}", path.display()))?;
        tensors.push(TensorMeta {
            name: name.clone(),
            dtype,
            shape,
            nbytes: end.saturating_sub(start),
        });
    }

    tensors.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(tensors)
}

/// Discovers tensor metadata from a single `.safetensors` file or a directory of shards.
pub fn discover_checkpoint_tensors(path: &Path) -> Result<Vec<TensorMeta>> {
    if path.is_file() {
        if path.extension().and_then(|e| e.to_str()) == Some("safetensors") {
            return read_safetensors_header(path);
        }
        bail!(
            "checkpoint path {} is not a .safetensors file",
            path.display()
        );
    }

    if !path.is_dir() {
        bail!("checkpoint path {} does not exist", path.display());
    }

    let mut shard_paths: Vec<PathBuf> = Vec::new();
    for entry in fs::read_dir(path)
        .with_context(|| format!("failed to read checkpoint directory {}", path.display()))?
    {
        let entry = entry?;
        let entry_path = entry.path();
        if entry_path.is_file()
            && entry_path.extension().and_then(|e| e.to_str()) == Some("safetensors")
        {
            shard_paths.push(entry_path);
        }
    }

    if shard_paths.is_empty() {
        bail!("no .safetensors files found in {}", path.display());
    }

    shard_paths.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
    let mut tensors = Vec::new();
    for shard in shard_paths {
        tensors.extend(read_safetensors_header(&shard)?);
    }
    Ok(tensors)
}

fn required_positive_usize(obj: &serde_json::Map<String, Value>, key: &str) -> Result<usize> {
    let raw = obj
        .get(key)
        .and_then(Value::as_u64)
        .with_context(|| format!("missing or non-integer '{key}' in config.json"))?;
    let val = usize::try_from(raw).with_context(|| format!("'{key}' overflows usize"))?;
    if val == 0 {
        bail!("'{key}' in config.json must be greater than 0");
    }
    Ok(val)
}

fn quantized_weight_bytes(params: u64, quant: QuantizationKind) -> u64 {
    match quant {
        QuantizationKind::FourBit => params.div_ceil(2),
        QuantizationKind::EightBit => params,
        QuantizationKind::None => params.saturating_mul(2),
    }
}

fn quantized_dtype_label(quant: QuantizationKind) -> &'static str {
    match quant {
        QuantizationKind::FourBit => "Q4",
        QuantizationKind::EightBit => "Q8",
        QuantizationKind::None => "BF16",
    }
}

fn push_synthetic(
    out: &mut Vec<TensorMeta>,
    name: String,
    dtype: &str,
    shape: Vec<usize>,
    quant: Option<QuantizationKind>,
) {
    let params = shape
        .iter()
        .fold(1u64, |acc, &d| acc.saturating_mul(d as u64));
    let nbytes = match quant {
        Some(q) => quantized_weight_bytes(params, q),
        None => params.saturating_mul(2),
    };
    out.push(TensorMeta {
        name,
        dtype: dtype.to_string(),
        shape,
        nbytes,
    });
}

/// Estimates per-tensor sizes generically from a HuggingFace `config.json`.
pub fn estimate_tensors_from_config_json(
    config_path: &Path,
    quant: QuantizationKind,
) -> Result<Vec<TensorMeta>> {
    let raw = fs::read_to_string(config_path)
        .with_context(|| format!("failed to read config.json at {}", config_path.display()))?;
    let parsed: Value = serde_json::from_str(&raw)
        .with_context(|| format!("invalid JSON in {}", config_path.display()))?;
    let obj = parsed.as_object().with_context(|| {
        format!(
            "config.json root must be an object in {}",
            config_path.display()
        )
    })?;

    let hidden_size = required_positive_usize(obj, "hidden_size")?;
    let num_layers = required_positive_usize(obj, "num_hidden_layers")?;
    let vocab_size = required_positive_usize(obj, "vocab_size")?;

    let num_experts = obj
        .get("num_local_experts")
        .or_else(|| obj.get("num_experts"))
        .and_then(Value::as_u64)
        .map(usize::try_from)
        .transpose()
        .context("expert count overflows usize")?
        .filter(|&n| n > 0);

    let moe_intermediate_size = obj
        .get("moe_intermediate_size")
        .and_then(Value::as_u64)
        .map(usize::try_from)
        .transpose()
        .context("moe_intermediate_size overflows usize")?
        .filter(|&n| n > 0);

    let intermediate_size = match obj.get("intermediate_size").and_then(Value::as_u64) {
        Some(v) => {
            let val = usize::try_from(v).context("intermediate_size overflows usize")?;
            if val == 0 {
                bail!("'intermediate_size' in config.json must be greater than 0");
            }
            val
        }
        None => moe_intermediate_size.context("missing 'intermediate_size' in config.json")?,
    };

    let q_dtype = quantized_dtype_label(quant);
    let mut tensors = Vec::new();

    push_synthetic(
        &mut tensors,
        "model.embed_tokens.weight".to_string(),
        "BF16",
        vec![vocab_size, hidden_size],
        None,
    );
    push_synthetic(
        &mut tensors,
        "lm_head.weight".to_string(),
        "BF16",
        vec![vocab_size, hidden_size],
        None,
    );

    for layer in 0..num_layers {
        push_synthetic(
            &mut tensors,
            format!("model.layers.{layer}.input_layernorm.weight"),
            "BF16",
            vec![hidden_size],
            None,
        );
        for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            push_synthetic(
                &mut tensors,
                format!("model.layers.{layer}.self_attn.{proj}.weight"),
                q_dtype,
                vec![hidden_size, hidden_size],
                Some(quant),
            );
        }

        if let Some(experts) = num_experts {
            let expert_inter = moe_intermediate_size.unwrap_or(intermediate_size);
            push_synthetic(
                &mut tensors,
                format!("model.layers.{layer}.mlp.router.weight"),
                "BF16",
                vec![experts, hidden_size],
                None,
            );
            for expert in 0..experts {
                for (proj, rows, cols) in [
                    ("gate_proj", expert_inter, hidden_size),
                    ("up_proj", expert_inter, hidden_size),
                    ("down_proj", hidden_size, expert_inter),
                ] {
                    push_synthetic(
                        &mut tensors,
                        format!("model.layers.{layer}.mlp.experts.{expert}.{proj}.weight"),
                        q_dtype,
                        vec![rows, cols],
                        Some(quant),
                    );
                }
            }
        } else {
            for (proj, rows, cols) in [
                ("gate_proj", intermediate_size, hidden_size),
                ("up_proj", intermediate_size, hidden_size),
                ("down_proj", hidden_size, intermediate_size),
            ] {
                push_synthetic(
                    &mut tensors,
                    format!("model.layers.{layer}.mlp.{proj}.weight"),
                    q_dtype,
                    vec![rows, cols],
                    Some(quant),
                );
            }
        }
    }

    Ok(tensors)
}

/// Returns `true` for tensors that should stay pinned in VRAM (embeddings, norms, lm_head, routers, LoRA).
pub fn is_pinned_tensor(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("embed")
        || lower.contains("norm")
        || lower.contains("ln_")
        || lower.contains("lm_head")
        || lower.contains("router")
        || lower == "gate.weight"
        || lower.ends_with(".gate.weight")
        || lower.contains("lora_")
}

fn is_expert_tensor(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("experts.") || lower.contains(".experts") || lower.contains("expert_")
}

/// Computes a 3-tier VRAM / RAM / disk-mmap placement plan from tensor metadata and budgets.
pub fn compute_plan(
    tensors: &[TensorMeta],
    source: PlanSource,
    vram_budget_mb: u64,
    ram_budget_mb: u64,
    activation_reserve_mb: u64,
    allow_disk_mmap: bool,
) -> TieringPlan {
    let vram_budget_bytes = vram_budget_mb.saturating_mul(MIB);
    let ram_budget_bytes = ram_budget_mb.saturating_mul(MIB);
    let activation_reserve_bytes = activation_reserve_mb.saturating_mul(MIB);
    let usable_vram = vram_budget_bytes.saturating_sub(activation_reserve_bytes);

    let mut vram_used = 0u64;
    let mut ram_used = 0u64;
    let mut vram_pinned_bytes = 0u64;
    let mut vram_hot_cache_bytes = 0u64;
    let mut ram_stream_bytes = 0u64;
    let mut disk_mmap_bytes = 0u64;
    let mut total_model_bytes = 0u64;
    let mut assignments = Vec::with_capacity(tensors.len());

    let mut dense_non_pinned = Vec::new();
    let mut expert_non_pinned = Vec::new();

    // Pass 1: pinned tensors always reside in VRAM.
    for tensor in tensors {
        total_model_bytes = total_model_bytes.saturating_add(tensor.nbytes);
        if is_pinned_tensor(&tensor.name) {
            vram_used = vram_used.saturating_add(tensor.nbytes);
            vram_pinned_bytes = vram_pinned_bytes.saturating_add(tensor.nbytes);
            assignments.push(TierAssignment {
                name: tensor.name.clone(),
                nbytes: tensor.nbytes,
                tier: MemoryTier::VramPinned,
            });
        } else if is_expert_tensor(&tensor.name) {
            expert_non_pinned.push(tensor);
        } else {
            dense_non_pinned.push(tensor);
        }
    }

    let vram_overflow_bytes = vram_used.saturating_sub(usable_vram);

    // Pass 2: dense attention/MLP tensors first, then MoE experts.
    for tensor in dense_non_pinned.into_iter().chain(expert_non_pinned) {
        let tier = if vram_used.saturating_add(tensor.nbytes) <= usable_vram {
            vram_used = vram_used.saturating_add(tensor.nbytes);
            vram_hot_cache_bytes = vram_hot_cache_bytes.saturating_add(tensor.nbytes);
            MemoryTier::VramHotExpertCache
        } else if ram_used.saturating_add(tensor.nbytes) <= ram_budget_bytes {
            ram_used = ram_used.saturating_add(tensor.nbytes);
            ram_stream_bytes = ram_stream_bytes.saturating_add(tensor.nbytes);
            MemoryTier::RamStream
        } else if allow_disk_mmap {
            disk_mmap_bytes = disk_mmap_bytes.saturating_add(tensor.nbytes);
            MemoryTier::DiskFrozenMmap
        } else {
            ram_used = ram_used.saturating_add(tensor.nbytes);
            ram_stream_bytes = ram_stream_bytes.saturating_add(tensor.nbytes);
            MemoryTier::RamStream
        };

        assignments.push(TierAssignment {
            name: tensor.name.clone(),
            nbytes: tensor.nbytes,
            tier,
        });
    }

    let ram_overflow_bytes = ram_used.saturating_sub(ram_budget_bytes);

    TieringPlan {
        source,
        vram_budget_bytes,
        ram_budget_bytes,
        activation_reserve_bytes,
        vram_pinned_bytes,
        vram_hot_cache_bytes,
        ram_stream_bytes,
        disk_mmap_bytes,
        vram_overflow_bytes,
        ram_overflow_bytes,
        total_model_bytes,
        assignments,
    }
}

/// Computes a memory tiering plan for the configured checkpoint and detected hardware profile.
pub fn plan_memory_tiers(cfg: &HoneConfig, hw: &HardwareProfile) -> Result<TieringPlan> {
    let vram_budget_mb = hw.recommended_vram_budget_mb(&cfg.hardware);
    let ram_budget_mb = hw.recommended_ram_budget_mb(&cfg.hardware);

    let Some(checkpoint_path) = cfg.model.checkpoint_path.as_deref() else {
        bail!(
            "cannot plan memory tiers: set model.checkpoint_path to a .safetensors file/directory or provide a config.json"
        );
    };

    if let Ok(tensors) = discover_checkpoint_tensors(checkpoint_path) {
        return Ok(compute_plan(
            &tensors,
            PlanSource::CheckpointSafetensors,
            vram_budget_mb,
            ram_budget_mb,
            cfg.hardware.activation_reserve_mb,
            cfg.hardware.allow_disk_mmap,
        ));
    }

    let config_json = if checkpoint_path.is_dir() {
        checkpoint_path.join("config.json")
    } else if checkpoint_path.file_name().and_then(|n| n.to_str()) == Some("config.json") {
        checkpoint_path.to_path_buf()
    } else {
        checkpoint_path
            .parent()
            .map(|p| p.join("config.json"))
            .unwrap_or_else(|| PathBuf::from("config.json"))
    };

    if config_json.is_file() {
        let tensors = estimate_tensors_from_config_json(&config_json, cfg.training.quantization)?;
        return Ok(compute_plan(
            &tensors,
            PlanSource::ConfigJsonEstimate,
            vram_budget_mb,
            ram_budget_mb,
            cfg.hardware.activation_reserve_mb,
            cfg.hardware.allow_disk_mmap,
        ));
    }

    bail!(
        "cannot plan memory tiers from {}: no .safetensors files or config.json found; set model.checkpoint_path or provide a config.json",
        checkpoint_path.display()
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn reads_safetensors_header_and_discovers_dir() {
        let dir = tempfile::tempdir().unwrap();
        let file_path = dir.path().join("model-00001.safetensors");
        let header = json!({
            "__metadata__": {"format": "pt"},
            "model.layers.0.self_attn.q_proj.weight": {
                "dtype": "BF16",
                "shape": [4, 4],
                "data_offsets": [32, 64]
            },
            "model.embed_tokens.weight": {
                "dtype": "BF16",
                "shape": [8, 2],
                "data_offsets": [0, 32]
            }
        });
        let header_bytes = serde_json::to_vec(&header).unwrap();
        let mut buf = Vec::new();
        buf.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        buf.extend_from_slice(&header_bytes);
        buf.extend_from_slice(&[0u8; 64]);
        fs::write(&file_path, buf).unwrap();

        let tensors = read_safetensors_header(&file_path).unwrap();
        assert_eq!(tensors.len(), 2);
        assert_eq!(tensors[0].name, "model.embed_tokens.weight");
        assert_eq!(tensors[0].nbytes, 32);
        assert_eq!(tensors[1].name, "model.layers.0.self_attn.q_proj.weight");
        assert_eq!(tensors[1].nbytes, 32);

        let discovered = discover_checkpoint_tensors(dir.path()).unwrap();
        assert_eq!(discovered, tensors);
    }

    #[test]
    fn estimates_dense_and_moe_from_config_json() {
        let dir = tempfile::tempdir().unwrap();
        let dense_cfg = dir.path().join("dense_config.json");
        fs::write(
            &dense_cfg,
            json!({
                "hidden_size": 64,
                "num_hidden_layers": 2,
                "intermediate_size": 128,
                "vocab_size": 100
            })
            .to_string(),
        )
        .unwrap();

        let dense =
            estimate_tensors_from_config_json(&dense_cfg, QuantizationKind::FourBit).unwrap();
        assert!(dense.iter().any(|t| t.name == "model.embed_tokens.weight"));
        assert!(dense.iter().any(|t| t.name == "lm_head.weight"));
        assert!(dense
            .iter()
            .any(|t| t.name == "model.layers.0.mlp.gate_proj.weight"));
        assert!(!dense.iter().any(|t| t.name.contains("experts.")));
        let q_proj = dense
            .iter()
            .find(|t| t.name == "model.layers.0.self_attn.q_proj.weight")
            .unwrap();
        assert_eq!(q_proj.nbytes, (64 * 64) / 2);

        let moe_cfg = dir.path().join("moe_config.json");
        fs::write(
            &moe_cfg,
            json!({
                "hidden_size": 64,
                "num_hidden_layers": 1,
                "intermediate_size": 128,
                "moe_intermediate_size": 32,
                "vocab_size": 100,
                "num_local_experts": 4
            })
            .to_string(),
        )
        .unwrap();

        let moe = estimate_tensors_from_config_json(&moe_cfg, QuantizationKind::EightBit).unwrap();
        assert!(moe
            .iter()
            .any(|t| t.name == "model.layers.0.mlp.router.weight"));
        assert!(moe
            .iter()
            .any(|t| t.name == "model.layers.0.mlp.experts.3.down_proj.weight"));
        let expert_gate = moe
            .iter()
            .find(|t| t.name == "model.layers.0.mlp.experts.0.gate_proj.weight")
            .unwrap();
        assert_eq!(expert_gate.nbytes, 32 * 64);
    }

    #[test]
    fn computes_three_tier_plan_and_overflow_modes() {
        let tensors = vec![
            TensorMeta {
                name: "model.embed_tokens.weight".into(),
                dtype: "BF16".into(),
                shape: vec![],
                nbytes: 2 * MIB,
            },
            TensorMeta {
                name: "model.layers.0.self_attn.q_proj.weight".into(),
                dtype: "Q4".into(),
                shape: vec![],
                nbytes: 2 * MIB,
            },
            TensorMeta {
                name: "model.layers.0.mlp.experts.0.gate_proj.weight".into(),
                dtype: "Q4".into(),
                shape: vec![],
                nbytes: 3 * MIB,
            },
            TensorMeta {
                name: "model.layers.0.mlp.experts.1.gate_proj.weight".into(),
                dtype: "Q4".into(),
                shape: vec![],
                nbytes: 3 * MIB,
            },
        ];

        // 5 MiB VRAM - 1 MiB activation = 4 MiB usable -> 2 MiB pinned + 2 MiB dense hot cache.
        // 4 MiB RAM -> fits experts.0 (3 MiB); experts.1 (3 MiB) spills to disk mmap.
        let plan = compute_plan(&tensors, PlanSource::CheckpointSafetensors, 5, 4, 1, true);
        assert_eq!(plan.vram_pinned_bytes, 2 * MIB);
        assert_eq!(plan.vram_hot_cache_bytes, 2 * MIB);
        assert_eq!(plan.ram_stream_bytes, 3 * MIB);
        assert_eq!(plan.disk_mmap_bytes, 3 * MIB);
        assert_eq!(plan.vram_overflow_bytes, 0);
        assert_eq!(plan.ram_overflow_bytes, 0);
        assert_eq!(plan.total_model_bytes, 10 * MIB);

        // When allow_disk_mmap = false, experts.1 stays in RAM and reports 2 MiB overflow (6 - 4).
        let no_disk = compute_plan(&tensors, PlanSource::CheckpointSafetensors, 5, 4, 1, false);
        assert_eq!(no_disk.disk_mmap_bytes, 0);
        assert_eq!(no_disk.ram_stream_bytes, 6 * MIB);
        assert_eq!(no_disk.ram_overflow_bytes, 2 * MIB);

        // When pinned exceeds usable VRAM (2 MiB pinned > 1 MiB usable), vram_overflow_bytes = 1 MiB.
        let pinned_overflow =
            compute_plan(&tensors, PlanSource::CheckpointSafetensors, 2, 4, 1, true);
        assert_eq!(pinned_overflow.vram_pinned_bytes, 2 * MIB);
        assert_eq!(pinned_overflow.vram_overflow_bytes, MIB);
    }
}
