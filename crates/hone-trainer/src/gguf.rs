#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde_json::Value;

use crate::protocol::write_atomic_bytes;
use crate::safetensors_io::{read_safetensors_as_f32, F32Tensor};

pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";
pub const GGUF_VERSION: u32 = 3;
pub const GGUF_ALIGNMENT: usize = 32;
pub const GGUF_TYPE_FLOAT32: u32 = 6;
pub const GGUF_TYPE_STRING: u32 = 8;
pub const GGML_TYPE_F32: u32 = 0;
pub const GGML_TYPE_F16: u32 = 1;

const F16_MAX_FINITE: f32 = 65504.0;
const DEFAULT_LORA_ALPHA: f32 = 16.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgufDtype {
    F16,
    F32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GgufExportSummary {
    pub out_path: PathBuf,
    pub architecture: String,
    pub lora_alpha: f32,
    pub tensor_count: usize,
    pub bytes_written: usize,
}

/// Convert an `f32` into IEEE-754 binary16 bits using round-to-nearest-even.
/// Rejects NaN, Inf, and values whose magnitude exceeds `65504.0`.
pub fn f32_to_f16_bits(val: f32) -> Result<u16> {
    if !val.is_finite() {
        bail!("cannot encode non-finite f32 value as f16: {val}");
    }
    if val.abs() > F16_MAX_FINITE {
        bail!("f32 value {val} overflows f16 max magnitude {F16_MAX_FINITE}");
    }

    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    // Zero, -0.0, and f32 subnormals are far below half the smallest f16 subnormal (2^-25).
    if exp == 0 {
        return Ok(sign);
    }

    let unbiased_exp = exp - 127;
    if unbiased_exp >= -14 {
        let mut f16_exp = (unbiased_exp + 15) as u32;
        let high = mant >> 13;
        let rem = mant & 0x1FFF;
        let half = 0x1000;
        let round_up = u32::from(rem > half || (rem == half && (high & 1) == 1));
        let mut f16_mant = high + round_up;
        if f16_mant == 0x0400 {
            f16_mant = 0;
            f16_exp += 1;
        }
        if f16_exp >= 31 {
            bail!("f32 value {val} rounded past f16 finite range");
        }
        return Ok(sign | ((f16_exp as u16) << 10) | (f16_mant as u16));
    }

    // Subnormal f16 range: unbiased exponent in [-25, -15] maps to shift in [14, 24].
    let shift = (-1 - unbiased_exp) as u32;
    if shift >= 25 {
        return Ok(sign);
    }

    let sig = 0x0080_0000 | mant;
    let high = sig >> shift;
    let half = 1u32 << (shift - 1);
    let rem = sig & ((1u32 << shift) - 1);
    let round_up = u32::from(rem > half || (rem == half && (high & 1) == 1));
    // Carrying past 0x03FF produces 0x0400, which encodes the smallest normal (exp=1, mant=0).
    let sub_mant = high + round_up;
    Ok(sign | (sub_mant as u16))
}

fn split_lora_suffix(name: &str) -> Option<(&str, &'static str)> {
    let without_weight = name.strip_suffix(".weight")?;
    if let Some(prefix) = without_weight.strip_suffix(".lora_A") {
        return (!prefix.is_empty()).then_some((prefix, "lora_a"));
    }
    if let Some(prefix) = without_weight.strip_suffix(".lora_B") {
        return (!prefix.is_empty()).then_some((prefix, "lora_b"));
    }
    let (before_adapter, adapter) = without_weight.rsplit_once('.')?;
    if adapter.is_empty() {
        return None;
    }
    if let Some(prefix) = before_adapter.strip_suffix(".lora_A") {
        return (!prefix.is_empty()).then_some((prefix, "lora_a"));
    }
    if let Some(prefix) = before_adapter.strip_suffix(".lora_B") {
        return (!prefix.is_empty()).then_some((prefix, "lora_b"));
    }
    None
}

fn map_layer_tail(tail: &str) -> String {
    match tail {
        "self_attn.q_proj" | "attention.wq" => "attn_q".to_string(),
        "self_attn.k_proj" | "attention.wk" => "attn_k".to_string(),
        "self_attn.v_proj" | "attention.wv" => "attn_v".to_string(),
        "self_attn.o_proj" | "attention.wo" => "attn_output".to_string(),
        "mlp.gate_proj" | "feed_forward.w1" => "ffn_gate".to_string(),
        "mlp.up_proj" | "feed_forward.w3" => "ffn_up".to_string(),
        "mlp.down_proj" | "feed_forward.w2" => "ffn_down".to_string(),
        "mlp.shared_expert.gate_proj" | "mlp.shared_experts.gate_proj" => {
            "ffn_gate_shexp".to_string()
        }
        "mlp.shared_expert.up_proj" | "mlp.shared_experts.up_proj" => "ffn_up_shexp".to_string(),
        "mlp.shared_expert.down_proj" | "mlp.shared_experts.down_proj" => {
            "ffn_down_shexp".to_string()
        }
        _ => {
            if let Some(rest) = tail.strip_prefix("mlp.experts.") {
                if let Some((id, proj)) = rest.split_once('.') {
                    if !id.is_empty() && id.bytes().all(|b| b.is_ascii_digit()) {
                        match proj {
                            "gate_proj" => return format!("ffn_gate.{id}"),
                            "up_proj" => return format!("ffn_up.{id}"),
                            "down_proj" => return format!("ffn_down.{id}"),
                            _ => {}
                        }
                    }
                }
            }
            tail.replace('.', "_")
        }
    }
}

/// Map a HuggingFace / PEFT LoRA tensor name to a GGUF LoRA tensor name.
/// Returns `None` for non-LoRA tensors.
pub fn hf_to_gguf_lora_name(hf_name: &str) -> Option<String> {
    let stripped = hf_name
        .strip_prefix("base_model.model.")
        .or_else(|| hf_name.strip_prefix("base_model."))
        .unwrap_or(hf_name);

    let (prefix, lora_kind) = split_lora_suffix(stripped)?;
    let module = prefix
        .strip_prefix("model.")
        .or_else(|| prefix.strip_prefix("transformer."))
        .unwrap_or(prefix);

    if let Some((root, rest)) = module.split_once('.') {
        if matches!(root, "layers" | "h" | "blocks") {
            if let Some((idx, tail)) = rest.split_once('.') {
                if !idx.is_empty() && idx.bytes().all(|b| b.is_ascii_digit()) && !tail.is_empty() {
                    let mapped = map_layer_tail(tail);
                    return Some(format!("blk.{idx}.{mapped}.weight.{lora_kind}"));
                }
            }
        }
    }

    let sanitized = match module {
        "lm_head" => "output".to_string(),
        "embed_tokens" => "token_embd".to_string(),
        other => other.replace('.', "_"),
    };
    Some(format!("{sanitized}.weight.{lora_kind}"))
}

fn map_hf_model_type(model_type: &str) -> String {
    let lower = model_type.trim().to_ascii_lowercase();
    match lower.as_str() {
        "qwen3_moe" => "qwen3moe".to_string(),
        "qwen3" => "qwen3".to_string(),
        "qwen2_moe" => "qwen2moe".to_string(),
        "qwen2" => "qwen2".to_string(),
        "deepseek_v2" | "deepseek_v3" => "deepseek2".to_string(),
        "gemma2" => "gemma2".to_string(),
        "gemma3" => "gemma3".to_string(),
        "phi3" => "phi3".to_string(),
        "mistral" | "llama" => "llama".to_string(),
        _ => lower,
    }
}

/// Infer GGUF `general.architecture` from `checkpoint_dir/config.json` or `model_name`.
pub fn infer_gguf_architecture(checkpoint_dir: Option<&Path>, model_name: Option<&str>) -> String {
    if let Some(dir) = checkpoint_dir {
        let cfg_path = dir.join("config.json");
        if let Ok(raw) = fs::read_to_string(&cfg_path) {
            if let Ok(val) = serde_json::from_str::<Value>(&raw) {
                if let Some(model_type) = val.get("model_type").and_then(Value::as_str) {
                    if !model_type.trim().is_empty() {
                        return map_hf_model_type(model_type);
                    }
                }
            }
        }
    }

    if let Some(name) = model_name {
        let lower = name.to_ascii_lowercase();
        if lower.contains("qwen3") {
            return "qwen3".to_string();
        }
        if lower.contains("qwen2") {
            return "qwen2".to_string();
        }
        if lower.contains("gemma") {
            return "gemma2".to_string();
        }
        if lower.contains("deepseek") {
            return "deepseek2".to_string();
        }
        if lower.contains("phi") {
            return "phi3".to_string();
        }
    }

    "llama".to_string()
}

fn locate_adapter_safetensors(adapter_dir_or_file: &Path) -> Result<(PathBuf, Option<&Path>)> {
    if adapter_dir_or_file.is_file() {
        if adapter_dir_or_file.extension().and_then(|e| e.to_str()) != Some("safetensors") {
            bail!(
                "expected .safetensors file: {}",
                adapter_dir_or_file.display()
            );
        }
        return Ok((
            adapter_dir_or_file.to_path_buf(),
            adapter_dir_or_file.parent(),
        ));
    }
    if !adapter_dir_or_file.is_dir() {
        bail!(
            "adapter path does not exist: {}",
            adapter_dir_or_file.display()
        );
    }

    for candidate in ["adapter_model.safetensors", "adapter.safetensors"] {
        let path = adapter_dir_or_file.join(candidate);
        if path.is_file() {
            return Ok((path, Some(adapter_dir_or_file)));
        }
    }
    bail!(
        "no adapter_model.safetensors or adapter.safetensors found in {}",
        adapter_dir_or_file.display()
    );
}

fn read_adapter_config(dir: Option<&Path>) -> Result<(Option<f32>, Option<String>)> {
    let Some(dir) = dir else {
        return Ok((None, None));
    };
    let cfg_path = dir.join("adapter_config.json");
    if !cfg_path.is_file() {
        return Ok((None, None));
    }
    let raw = fs::read_to_string(&cfg_path)
        .with_context(|| format!("failed to read {}", cfg_path.display()))?;
    let val: Value = serde_json::from_str(&raw)
        .with_context(|| format!("failed to parse {}", cfg_path.display()))?;
    let alpha = val
        .get("lora_alpha")
        .and_then(Value::as_f64)
        .map(|v| v as f32);
    let base_model = val
        .get("base_model_name_or_path")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    Ok((alpha, base_model))
}

fn align_up(value: usize, alignment: usize) -> usize {
    let rem = value % alignment;
    if rem == 0 {
        value
    } else {
        value + (alignment - rem)
    }
}

fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn push_kv_str(buf: &mut Vec<u8>, key: &str, val: &str) {
    push_gguf_str(buf, key);
    buf.extend_from_slice(&GGUF_TYPE_STRING.to_le_bytes());
    push_gguf_str(buf, val);
}

fn push_kv_f32(buf: &mut Vec<u8>, key: &str, val: f32) {
    push_gguf_str(buf, key);
    buf.extend_from_slice(&GGUF_TYPE_FLOAT32.to_le_bytes());
    buf.extend_from_slice(&val.to_le_bytes());
}

struct PreparedTensor {
    name: String,
    ggml_dims: Vec<u64>,
    payload: Vec<u8>,
    data_offset: u64,
}

fn encode_tensor_payload(name: &str, tensor: &F32Tensor, dtype: GgufDtype) -> Result<Vec<u8>> {
    for &val in &tensor.data {
        if !val.is_finite() {
            bail!("tensor '{name}' contains non-finite value {val}");
        }
    }
    match dtype {
        GgufDtype::F32 => {
            let mut out = Vec::with_capacity(tensor.data.len() * 4);
            for &val in &tensor.data {
                out.extend_from_slice(&val.to_le_bytes());
            }
            Ok(out)
        }
        GgufDtype::F16 => {
            let mut out = Vec::with_capacity(tensor.data.len() * 2);
            for &val in &tensor.data {
                let bits = f32_to_f16_bits(val)
                    .with_context(|| format!("failed to encode tensor '{name}' as f16"))?;
                out.extend_from_slice(&bits.to_le_bytes());
            }
            Ok(out)
        }
    }
}

/// Export a PEFT/safetensors LoRA adapter into a GGUF v3 LoRA file atomically.
pub fn export_lora_gguf(
    adapter_dir_or_file: &Path,
    out_path: &Path,
    architecture_override: Option<&str>,
    alpha_override: Option<f32>,
    checkpoint_dir: Option<&Path>,
    model_name: Option<&str>,
    dtype: GgufDtype,
) -> Result<GgufExportSummary> {
    let (safetensors_path, config_dir) = locate_adapter_safetensors(adapter_dir_or_file)?;
    let (cfg_alpha, cfg_base_model) = read_adapter_config(config_dir)?;

    let lora_alpha = alpha_override.or(cfg_alpha).unwrap_or(DEFAULT_LORA_ALPHA);
    if !lora_alpha.is_finite() {
        bail!("lora_alpha must be finite, got {lora_alpha}");
    }

    let effective_model_name = model_name
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or(cfg_base_model);

    let architecture = match architecture_override
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(arch) => arch.to_ascii_lowercase(),
        None => infer_gguf_architecture(checkpoint_dir, effective_model_name.as_deref()),
    };

    let raw_tensors = read_safetensors_as_f32(&safetensors_path)?;
    let mut mapped_tensors: BTreeMap<String, F32Tensor> = BTreeMap::new();
    for (hf_name, tensor) in raw_tensors {
        if let Some(gguf_name) = hf_to_gguf_lora_name(&hf_name) {
            if mapped_tensors.insert(gguf_name.clone(), tensor).is_some() {
                bail!("duplicate mapped GGUF LoRA tensor name: {gguf_name}");
            }
        }
    }
    if mapped_tensors.is_empty() {
        bail!("no LoRA tensors found in {}", safetensors_path.display());
    }

    let mut prepared = Vec::with_capacity(mapped_tensors.len());
    let mut data_offset = 0usize;
    for (name, tensor) in mapped_tensors {
        let payload = encode_tensor_payload(&name, &tensor, dtype)?;
        let ggml_dims: Vec<u64> = tensor.shape.iter().rev().map(|&d| d as u64).collect();
        let next_offset = align_up(data_offset + payload.len(), GGUF_ALIGNMENT);
        prepared.push(PreparedTensor {
            name,
            ggml_dims,
            payload,
            data_offset: data_offset as u64,
        });
        data_offset = next_offset;
    }

    let ggml_type = match dtype {
        GgufDtype::F32 => GGML_TYPE_F32,
        GgufDtype::F16 => GGML_TYPE_F16,
    };

    let mut buf = Vec::new();
    buf.extend_from_slice(GGUF_MAGIC);
    buf.extend_from_slice(&GGUF_VERSION.to_le_bytes());
    buf.extend_from_slice(&(prepared.len() as u64).to_le_bytes());
    buf.extend_from_slice(&4u64.to_le_bytes());

    push_kv_str(&mut buf, "general.type", "adapter");
    push_kv_str(&mut buf, "general.adapter.type", "lora");
    push_kv_str(&mut buf, "general.architecture", &architecture);
    push_kv_f32(&mut buf, "adapter.lora.alpha", lora_alpha);

    for t in &prepared {
        push_gguf_str(&mut buf, &t.name);
        buf.extend_from_slice(&(t.ggml_dims.len() as u32).to_le_bytes());
        for &dim in &t.ggml_dims {
            buf.extend_from_slice(&dim.to_le_bytes());
        }
        buf.extend_from_slice(&ggml_type.to_le_bytes());
        buf.extend_from_slice(&t.data_offset.to_le_bytes());
    }

    let padded_header_len = align_up(buf.len(), GGUF_ALIGNMENT);
    buf.resize(padded_header_len, 0);

    for t in &prepared {
        buf.extend_from_slice(&t.payload);
        let padded_len = align_up(buf.len(), GGUF_ALIGNMENT);
        buf.resize(padded_len, 0);
    }

    write_atomic_bytes(out_path, &buf)?;

    Ok(GgufExportSummary {
        out_path: out_path.to_path_buf(),
        architecture,
        lora_alpha,
        tensor_count: prepared.len(),
        bytes_written: buf.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safetensors_io::{f16_bits_to_f32, write_safetensors_f32};
    use serde_json::json;

    #[test]
    fn f32_to_f16_bits_roundtrip_and_rne_and_errors() {
        assert_eq!(f32_to_f16_bits(0.0).unwrap(), 0x0000);
        assert_eq!(f32_to_f16_bits(-0.0).unwrap(), 0x8000);
        assert_eq!(f32_to_f16_bits(1.0).unwrap(), 0x3C00);
        assert_eq!(f32_to_f16_bits(-2.5).unwrap(), 0xC100);
        assert_eq!(f32_to_f16_bits(65504.0).unwrap(), 0x7BFF);
        assert_eq!(f32_to_f16_bits(-65504.0).unwrap(), 0xFBFF);

        // Subnormals and subnormal-to-normal carry
        let min_sub = 2.0f32.powi(-24);
        assert_eq!(f32_to_f16_bits(min_sub).unwrap(), 0x0001);
        assert_eq!(f16_bits_to_f32(0x0001), min_sub);
        assert_eq!(f32_to_f16_bits(-min_sub).unwrap(), 0x8001);
        assert_eq!(f32_to_f16_bits(2.0f32.powi(-15)).unwrap(), 0x0200);
        assert_eq!(f32_to_f16_bits(2.0f32.powi(-25)).unwrap(), 0x0000);
        assert_eq!(f32_to_f16_bits(3.0 * 2.0f32.powi(-25)).unwrap(), 0x0002);
        assert_eq!(
            f32_to_f16_bits(2.0f32.powi(-14) - 2.0f32.powi(-26)).unwrap(),
            0x0400
        );

        // Normal RNE ties-to-even and mantissa-to-exponent carry
        assert_eq!(f32_to_f16_bits(1.0 + 2.0f32.powi(-11)).unwrap(), 0x3C00);
        assert_eq!(
            f32_to_f16_bits(1.0 + 2.0f32.powi(-10) + 2.0f32.powi(-11)).unwrap(),
            0x3C02
        );
        assert_eq!(
            f32_to_f16_bits(1.0 + 2.0f32.powi(-11) + 2.0f32.powi(-12)).unwrap(),
            0x3C01
        );
        assert_eq!(f32_to_f16_bits(2.0 - 2.0f32.powi(-11)).unwrap(), 0x4000);

        for &sample in &[0.0, -0.0, 1.0, -2.5, 0.125, 2.0f32.powi(-20), 65504.0] {
            let bits = f32_to_f16_bits(sample).unwrap();
            assert_eq!(f16_bits_to_f32(bits).to_bits(), sample.to_bits());
        }

        assert!(f32_to_f16_bits(f32::NAN).is_err());
        assert!(f32_to_f16_bits(f32::INFINITY).is_err());
        assert!(f32_to_f16_bits(f32::NEG_INFINITY).is_err());
        assert!(f32_to_f16_bits(70000.0).is_err());
        assert!(f32_to_f16_bits(-70000.0).is_err());
    }

    #[test]
    fn hf_to_gguf_lora_name_mappings() {
        assert_eq!(
            hf_to_gguf_lora_name("base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight")
                .as_deref(),
            Some("blk.0.attn_q.weight.lora_a")
        );
        assert_eq!(
            hf_to_gguf_lora_name(
                "base_model.model.layers.3.self_attn.o_proj.lora_B.default.weight"
            )
            .as_deref(),
            Some("blk.3.attn_output.weight.lora_b")
        );
        assert_eq!(
            hf_to_gguf_lora_name("transformer.h.2.attention.wk.lora_A.my_adapter.weight")
                .as_deref(),
            Some("blk.2.attn_k.weight.lora_a")
        );
        assert_eq!(
            hf_to_gguf_lora_name("blocks.5.feed_forward.w1.lora_A.weight").as_deref(),
            Some("blk.5.ffn_gate.weight.lora_a")
        );
        assert_eq!(
            hf_to_gguf_lora_name("model.layers.1.mlp.shared_expert.gate_proj.lora_A.weight")
                .as_deref(),
            Some("blk.1.ffn_gate_shexp.weight.lora_a")
        );
        assert_eq!(
            hf_to_gguf_lora_name("model.layers.1.mlp.shared_experts.down_proj.lora_B.weight")
                .as_deref(),
            Some("blk.1.ffn_down_shexp.weight.lora_b")
        );
        assert_eq!(
            hf_to_gguf_lora_name("model.layers.4.mlp.experts.7.up_proj.lora_B.weight").as_deref(),
            Some("blk.4.ffn_up.7.weight.lora_b")
        );
        assert_eq!(
            hf_to_gguf_lora_name("base_model.lm_head.lora_A.weight").as_deref(),
            Some("output.weight.lora_a")
        );
        assert_eq!(
            hf_to_gguf_lora_name("base_model.model.model.embed_tokens.lora_B.weight").as_deref(),
            Some("token_embd.weight.lora_b")
        );
        assert_eq!(
            hf_to_gguf_lora_name("model.layers.0.custom.proj.lora_A.weight").as_deref(),
            Some("blk.0.custom_proj.weight.lora_a")
        );
        assert_eq!(
            hf_to_gguf_lora_name("model.layers.0.self_attn.q_proj.weight"),
            None
        );
    }

    #[test]
    fn infer_gguf_architecture_from_config_and_fallback() {
        let dir = tempfile::tempdir().unwrap();
        write_atomic_bytes(
            &dir.path().join("config.json"),
            br#"{"model_type":"qwen3_moe"}"#,
        )
        .unwrap();
        assert_eq!(
            infer_gguf_architecture(Some(dir.path()), Some("meta-llama/Llama-3")),
            "qwen3moe"
        );

        write_atomic_bytes(
            &dir.path().join("config.json"),
            br#"{"model_type":"mistral"}"#,
        )
        .unwrap();
        assert_eq!(infer_gguf_architecture(Some(dir.path()), None), "llama");

        assert_eq!(
            infer_gguf_architecture(None, Some("Qwen/Qwen2.5-7B-Instruct")),
            "qwen2"
        );
        assert_eq!(
            infer_gguf_architecture(None, Some("Qwen/Qwen3-8B")),
            "qwen3"
        );
        assert_eq!(
            infer_gguf_architecture(None, Some("google/gemma-2-9b")),
            "gemma2"
        );
        assert_eq!(
            infer_gguf_architecture(None, Some("deepseek-ai/DeepSeek-V3")),
            "deepseek2"
        );
        assert_eq!(
            infer_gguf_architecture(None, Some("microsoft/Phi-3-mini")),
            "phi3"
        );
        assert_eq!(infer_gguf_architecture(None, None), "llama");
    }

    fn read_u32_le(buf: &[u8], cur: &mut usize) -> u32 {
        let v = u32::from_le_bytes(buf[*cur..*cur + 4].try_into().unwrap());
        *cur += 4;
        v
    }

    fn read_u64_le(buf: &[u8], cur: &mut usize) -> u64 {
        let v = u64::from_le_bytes(buf[*cur..*cur + 8].try_into().unwrap());
        *cur += 8;
        v
    }

    fn read_gguf_str(buf: &[u8], cur: &mut usize) -> String {
        let len = read_u64_le(buf, cur) as usize;
        let s = std::str::from_utf8(&buf[*cur..*cur + len])
            .unwrap()
            .to_string();
        *cur += len;
        s
    }

    #[test]
    fn export_lora_gguf_binary_layout_f16_and_f32() {
        let dir = tempfile::tempdir().unwrap();
        let adapter_dir = dir.path().join("adapter");
        fs::create_dir_all(&adapter_dir).unwrap();

        let tensors = BTreeMap::from([
            (
                "base_model.model.layers.0.self_attn.q_proj.lora_A.weight".to_string(),
                F32Tensor {
                    shape: vec![2, 3],
                    data: vec![1.0, -2.5, 0.5, 0.25, -0.5, 4.0],
                },
            ),
            (
                "base_model.model.layers.0.self_attn.q_proj.lora_B.default.weight".to_string(),
                F32Tensor {
                    shape: vec![3, 2],
                    data: vec![0.125; 6],
                },
            ),
            (
                "base_model.model.layers.0.self_attn.q_proj.base_layer.weight".to_string(),
                F32Tensor {
                    shape: vec![3, 3],
                    data: vec![9.0; 9],
                },
            ),
        ]);
        write_safetensors_f32(
            &adapter_dir.join("adapter_model.safetensors"),
            &tensors,
            None,
        )
        .unwrap();
        write_atomic_bytes(
            &adapter_dir.join("adapter_config.json"),
            serde_json::to_vec(&json!({
                "lora_alpha": 32.0,
                "base_model_name_or_path": "Qwen/Qwen2.5-7B"
            }))
            .unwrap()
            .as_slice(),
        )
        .unwrap();

        for dtype in [GgufDtype::F16, GgufDtype::F32] {
            let suffix = if dtype == GgufDtype::F16 {
                "f16"
            } else {
                "f32"
            };
            let out_path = dir.path().join(format!("lora_{suffix}.gguf"));
            let summary =
                export_lora_gguf(&adapter_dir, &out_path, None, None, None, None, dtype).unwrap();
            assert_eq!(summary.architecture, "qwen2");
            assert_eq!(summary.lora_alpha, 32.0);
            assert_eq!(summary.tensor_count, 2);

            let bytes = fs::read(&out_path).unwrap();
            assert_eq!(bytes.len(), summary.bytes_written);
            assert_eq!(&bytes[0..4], b"GGUF");
            let mut cur = 4;
            assert_eq!(read_u32_le(&bytes, &mut cur), 3);
            assert_eq!(read_u64_le(&bytes, &mut cur), 2);
            assert_eq!(read_u64_le(&bytes, &mut cur), 4);

            assert_eq!(read_gguf_str(&bytes, &mut cur), "general.type");
            assert_eq!(read_u32_le(&bytes, &mut cur), GGUF_TYPE_STRING);
            assert_eq!(read_gguf_str(&bytes, &mut cur), "adapter");

            assert_eq!(read_gguf_str(&bytes, &mut cur), "general.adapter.type");
            assert_eq!(read_u32_le(&bytes, &mut cur), GGUF_TYPE_STRING);
            assert_eq!(read_gguf_str(&bytes, &mut cur), "lora");

            assert_eq!(read_gguf_str(&bytes, &mut cur), "general.architecture");
            assert_eq!(read_u32_le(&bytes, &mut cur), GGUF_TYPE_STRING);
            assert_eq!(read_gguf_str(&bytes, &mut cur), "qwen2");

            assert_eq!(read_gguf_str(&bytes, &mut cur), "adapter.lora.alpha");
            assert_eq!(read_u32_le(&bytes, &mut cur), GGUF_TYPE_FLOAT32);
            assert_eq!(
                f32::from_le_bytes(bytes[cur..cur + 4].try_into().unwrap()),
                32.0
            );
            cur += 4;

            let mut infos = Vec::new();
            for _ in 0..2 {
                let name = read_gguf_str(&bytes, &mut cur);
                let n_dims = read_u32_le(&bytes, &mut cur);
                let mut dims = Vec::new();
                for _ in 0..n_dims {
                    dims.push(read_u64_le(&bytes, &mut cur));
                }
                let ttype = read_u32_le(&bytes, &mut cur);
                let offset = read_u64_le(&bytes, &mut cur) as usize;
                assert_eq!(offset % GGUF_ALIGNMENT, 0);
                infos.push((name, dims, ttype, offset));
            }
            assert_eq!(infos[0].0, "blk.0.attn_q.weight.lora_a");
            assert_eq!(infos[0].1, vec![3, 2]);
            assert_eq!(infos[1].0, "blk.0.attn_q.weight.lora_b");
            assert_eq!(infos[1].1, vec![2, 3]);

            let data_start = align_up(cur, GGUF_ALIGNMENT);
            assert_eq!(data_start % GGUF_ALIGNMENT, 0);

            let a_start = data_start + infos[0].3;
            let a_vals = &tensors["base_model.model.layers.0.self_attn.q_proj.lora_A.weight"].data;
            match dtype {
                GgufDtype::F16 => {
                    assert_eq!(infos[0].2, GGML_TYPE_F16);
                    for (i, &v) in a_vals.iter().enumerate() {
                        let got = u16::from_le_bytes(
                            bytes[a_start + i * 2..a_start + i * 2 + 2]
                                .try_into()
                                .unwrap(),
                        );
                        assert_eq!(got, f32_to_f16_bits(v).unwrap());
                    }
                }
                GgufDtype::F32 => {
                    assert_eq!(infos[0].2, GGML_TYPE_F32);
                    for (i, &v) in a_vals.iter().enumerate() {
                        let got = f32::from_le_bytes(
                            bytes[a_start + i * 4..a_start + i * 4 + 4]
                                .try_into()
                                .unwrap(),
                        );
                        assert_eq!(got.to_bits(), v.to_bits());
                    }
                }
            }
        }
    }
}
