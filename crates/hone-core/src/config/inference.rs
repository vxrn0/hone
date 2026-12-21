use std::path::PathBuf;

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum InferenceBackendKind {
    #[default]
    Auto,
    Mock,
    #[serde(alias = "api", alias = "API", alias = "Api")]
    OpenaiCompat,
    LlamaCpp,
    Strata,
    Avalon,
    #[serde(rename = "exllamav3", alias = "exllama_v3")]
    ExllamaV3,
    Basalt,
    Halogen,
    Mlx,
    Ollama,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ManagedServerConfig {
    pub binary: Option<PathBuf>,
    pub host: String,
    pub port: u16,
    pub gpu_layers: i32,
    pub extra_args: Vec<String>,
    pub startup_timeout_secs: u64,
    pub container_image: Option<String>,
    pub lora_scale: f32,
}

impl Default for ManagedServerConfig {
    fn default() -> Self {
        Self {
            binary: None,
            host: "127.0.0.1".to_string(),
            port: 8080,
            gpu_layers: -1,
            extra_args: Vec::new(),
            startup_timeout_secs: 90,
            container_image: None,
            lora_scale: 1.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecodingParams {
    pub temperature: f64,
    pub top_p: f64,
    pub max_tokens: usize,
    pub samples: usize,
    pub request_logprobs: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct InferenceConfig {
    pub backend: InferenceBackendKind,
    pub base_url: String,
    pub api_key_env: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    pub temperature: f64,
    pub top_p: f64,
    pub max_tokens: usize,
    pub eval_temperature: f64,
    pub eval_samples: usize,
    pub samples_per_task: usize,
    pub concurrency: usize,
    pub max_rollout_attempts: usize,
    pub reflection_rounds: usize,
    pub timeout_secs: u64,
    pub request_logprobs: bool,
    pub managed: ManagedServerConfig,
}

impl Default for InferenceConfig {
    fn default() -> Self {
        Self {
            backend: InferenceBackendKind::Auto,
            base_url: "http://127.0.0.1:8080/v1".to_string(),
            api_key_env: None,
            model: None,
            temperature: 0.7,
            top_p: 0.95,
            max_tokens: 2048,
            eval_temperature: 0.0,
            eval_samples: 1,
            samples_per_task: 4,
            concurrency: 4,
            max_rollout_attempts: 2,
            reflection_rounds: 0,
            timeout_secs: 120,
            request_logprobs: true,
            managed: ManagedServerConfig::default(),
        }
    }
}

impl InferenceConfig {
    /// Returns the explicit `inference.model` override when non-empty, otherwise `fallback`.
    pub fn resolved_model<'a>(&'a self, fallback: &'a str) -> &'a str {
        self.model
            .as_deref()
            .map(str::trim)
            .filter(|m| !m.is_empty())
            .unwrap_or(fallback)
    }

    pub fn decoding_for(&self, is_eval: bool) -> DecodingParams {
        if is_eval {
            DecodingParams {
                temperature: self.eval_temperature,
                top_p: if self.eval_temperature == 0.0 {
                    1.0
                } else {
                    self.top_p
                },
                max_tokens: self.max_tokens,
                samples: self.eval_samples,
                request_logprobs: false,
            }
        } else {
            // Halogen does not support token logprobs requests reliably.
            let allow_logprobs =
                self.request_logprobs && self.backend != InferenceBackendKind::Halogen;
            DecodingParams {
                temperature: self.temperature,
                top_p: self.top_p,
                max_tokens: self.max_tokens,
                samples: self.samples_per_task,
                request_logprobs: allow_logprobs,
            }
        }
    }

    pub fn validate(&self) -> Result<()> {
        if !(self.temperature.is_finite() && self.temperature >= 0.0) {
            bail!("config.inference.temperature must be finite and >= 0.0");
        }
        if !(self.eval_temperature.is_finite() && self.eval_temperature >= 0.0) {
            bail!("config.inference.eval_temperature must be finite and >= 0.0");
        }
        if !(self.top_p.is_finite() && self.top_p > 0.0 && self.top_p <= 1.0) {
            bail!("config.inference.top_p must be in (0.0, 1.0]");
        }
        if self.max_tokens == 0 {
            bail!("config.inference.max_tokens must be greater than 0");
        }
        if self.samples_per_task == 0 {
            bail!("config.inference.samples_per_task must be greater than 0");
        }
        if self.eval_samples == 0 {
            bail!("config.inference.eval_samples must be greater than 0");
        }
        if self.concurrency == 0 {
            bail!("config.inference.concurrency must be greater than 0");
        }
        if self.max_rollout_attempts == 0 {
            bail!("config.inference.max_rollout_attempts must be greater than 0");
        }
        if self.timeout_secs == 0 {
            bail!("config.inference.timeout_secs must be greater than 0");
        }
        if self.managed.port == 0 {
            bail!("config.inference.managed.port must be greater than 0");
        }
        if self.managed.startup_timeout_secs == 0 {
            bail!("config.inference.managed.startup_timeout_secs must be greater than 0");
        }
        if !(self.managed.lora_scale.is_finite() && self.managed.lora_scale > 0.0) {
            bail!("config.inference.managed.lora_scale must be finite and > 0.0");
        }
        if self.backend == InferenceBackendKind::OpenaiCompat {
            validate_http_base_url(&self.base_url)?;
        }
        Ok(())
    }
}

fn validate_http_base_url(raw: &str) -> Result<()> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("config.inference.base_url must not be empty when backend is openai_compat/api");
    }
    if trimmed.chars().any(char::is_whitespace) {
        bail!("config.inference.base_url must not contain whitespace");
    }
    let rest = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"))
        .ok_or_else(|| {
            anyhow::anyhow!("config.inference.base_url must start with http:// or https://")
        })?;
    let host_part = rest.split('/').next().unwrap_or("");
    if host_part.is_empty() || host_part.starts_with(':') {
        bail!("config.inference.base_url must include a host");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_eval_decoding_is_greedy() {
        let cfg = InferenceConfig::default();
        assert_eq!(
            cfg.decoding_for(true),
            DecodingParams {
                temperature: 0.0,
                top_p: 1.0,
                max_tokens: 2048,
                samples: 1,
                request_logprobs: false,
            }
        );
        assert_eq!(
            cfg.decoding_for(false),
            DecodingParams {
                temperature: 0.7,
                top_p: 0.95,
                max_tokens: 2048,
                samples: 4,
                request_logprobs: true,
            }
        );
    }

    #[test]
    fn halogen_always_disables_logprobs() {
        let mut cfg = InferenceConfig {
            backend: InferenceBackendKind::Halogen,
            ..Default::default()
        };
        assert!(!cfg.decoding_for(false).request_logprobs);

        cfg.temperature = 0.0;
        assert!(!cfg.decoding_for(false).request_logprobs);
        assert!(!cfg.decoding_for(true).request_logprobs);
    }

    #[test]
    fn backend_kind_serde_roundtrip() {
        let kinds = [
            InferenceBackendKind::Auto,
            InferenceBackendKind::Mock,
            InferenceBackendKind::OpenaiCompat,
            InferenceBackendKind::LlamaCpp,
            InferenceBackendKind::Strata,
            InferenceBackendKind::Avalon,
            InferenceBackendKind::ExllamaV3,
            InferenceBackendKind::Basalt,
            InferenceBackendKind::Halogen,
            InferenceBackendKind::Mlx,
            InferenceBackendKind::Ollama,
        ];
        for kind in kinds {
            let json = serde_json::to_string(&kind).unwrap();
            let decoded: InferenceBackendKind = serde_json::from_str(&json).unwrap();
            assert_eq!(kind, decoded);
        }
        assert_eq!(
            serde_json::to_string(&InferenceBackendKind::ExllamaV3).unwrap(),
            "\"exllamav3\""
        );
        assert_eq!(
            serde_json::from_str::<InferenceBackendKind>("\"exllama_v3\"").unwrap(),
            InferenceBackendKind::ExllamaV3
        );
        for alias in ["\"api\"", "\"API\"", "\"Api\"", "\"openai_compat\""] {
            assert_eq!(
                serde_json::from_str::<InferenceBackendKind>(alias).unwrap(),
                InferenceBackendKind::OpenaiCompat
            );
        }
        for alias in ["api", "API", "Api", "openai_compat"] {
            let yaml = format!("backend: {alias}\n");
            let decoded: InferenceConfig = serde_yaml::from_str(&yaml).unwrap();
            assert_eq!(decoded.backend, InferenceBackendKind::OpenaiCompat);
            let toml_src = format!("backend = \"{alias}\"\n");
            let decoded_toml: InferenceConfig = toml::from_str(&toml_src).unwrap();
            assert_eq!(decoded_toml.backend, InferenceBackendKind::OpenaiCompat);
        }
    }

    #[test]
    fn api_backend_validates_base_url_and_resolves_model_override() {
        let mut cfg = InferenceConfig {
            backend: InferenceBackendKind::OpenaiCompat,
            base_url: "https://api.openai.com/v1".to_string(),
            ..Default::default()
        };
        assert!(cfg.validate().is_ok());
        assert_eq!(cfg.resolved_model("fallback-model"), "fallback-model");

        cfg.model = Some("   ".to_string());
        assert_eq!(cfg.resolved_model("fallback-model"), "fallback-model");

        cfg.model = Some("gpt-4o-mini".to_string());
        assert_eq!(cfg.resolved_model("fallback-model"), "gpt-4o-mini");

        for bad_url in [
            "",
            "   ",
            "api.openai.com/v1",
            "ftp://example.com/v1",
            "https://",
            "https:///v1",
            "http://:8080/v1",
            "https://api.openai.com/v1 extra",
        ] {
            cfg.base_url = bad_url.to_string();
            assert!(
                cfg.validate().is_err(),
                "expected invalid base_url to fail: {bad_url:?}"
            );
        }
    }

    #[test]
    fn model_override_is_skipped_when_none() {
        let cfg = InferenceConfig::default();
        let json = serde_json::to_value(&cfg).unwrap();
        assert!(json.get("model").is_none());
    }

    #[test]
    fn validation_rejects_invalid_fields() {
        let invalid: Vec<fn(&mut InferenceConfig)> = vec![
            |c| c.temperature = -0.1,
            |c| c.eval_temperature = -0.1,
            |c| c.top_p = 0.0,
            |c| c.top_p = 1.1,
            |c| c.max_tokens = 0,
            |c| c.samples_per_task = 0,
            |c| c.eval_samples = 0,
            |c| c.concurrency = 0,
            |c| c.max_rollout_attempts = 0,
            |c| c.timeout_secs = 0,
            |c| c.managed.port = 0,
            |c| c.managed.startup_timeout_secs = 0,
            |c| c.managed.lora_scale = 0.0,
        ];
        for mutate in invalid {
            let mut cfg = InferenceConfig::default();
            mutate(&mut cfg);
            assert!(cfg.validate().is_err());
        }
    }
}
