use std::path::{Path, PathBuf};

use anyhow::Result;
use serde::{Deserialize, Serialize};

use crate::config::{DecodingParams, HoneConfig, InferenceBackendKind, InferenceConfig};
use crate::hardware::HardwareProfile;
use crate::types::{
    estimate_tokens, split_think_and_answer, ChatMessage, Rollout, Task, ToolCallRecord,
    ToolDefinition,
};

pub mod exllamav3;
pub mod managed;
pub mod mock;
pub mod openai_compat;
pub mod profiles_gguf;
pub mod profiles_platform;
pub mod tool_loop;

pub use exllamav3::ExllamaV3Profile;
pub use managed::{resolve_gguf_lora, ManagedServerEngine, ServerLaunchSpec, ServerProfile};
pub use mock::MockInferenceEngine;
pub use openai_compat::OpenAiCompatEngine;
pub use profiles_gguf::{AvalonProfile, LlamaCppProfile, StrataProfile};
pub use profiles_platform::{BasaltProfile, HalogenProfile, MlxProfile, OllamaEngine};
pub use tool_loop::{run_task_rollout, DefaultToolExecutor, ToolExecutor};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoraCapability {
    None,
    RestartWithGguf,
    RestartWithAdapterDir,
    LiveHotSwap,
    OllamaModelfile,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GenerateRequest {
    pub task_id: String,
    pub prompt: String,
    pub system_prompt: Option<String>,
    pub messages: Vec<ChatMessage>,
    pub tools: Vec<ToolDefinition>,
    pub decoding: DecodingParams,
    pub sample_idx: usize,
    pub seed: Option<u64>,
    pub is_eval: bool,
}

impl GenerateRequest {
    pub fn from_task(task: &Task, cfg: &InferenceConfig, sample_idx: usize, is_eval: bool) -> Self {
        Self {
            task_id: task.id.clone(),
            prompt: task.prompt.clone(),
            system_prompt: task.system_prompt.clone(),
            messages: task.messages.clone(),
            tools: task.tools.clone(),
            decoding: cfg.decoding_for(is_eval),
            sample_idx,
            seed: None,
            is_eval,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct GenerateResponse {
    pub raw_output: String,
    pub tool_calls: Vec<ToolCallRecord>,
    pub mean_logprob: Option<f64>,
    pub token_ids: Option<Vec<u32>>,
    pub token_logprobs: Option<Vec<f64>>,
}

impl GenerateResponse {
    pub fn into_rollout(self, task_id: impl Into<String>, prompt: impl Into<String>) -> Rollout {
        let (think_text, answer_text, _unclosed) = split_think_and_answer(&self.raw_output);
        let think_tokens = think_text.as_deref().map_or(0, estimate_tokens);
        let answer_tokens = estimate_tokens(&answer_text);

        Rollout {
            task_id: task_id.into(),
            prompt: prompt.into(),
            raw_output: self.raw_output,
            think_text,
            answer_text,
            tool_calls: self.tool_calls,
            turns: 1,
            transcript: Vec::new(),
            think_tokens,
            answer_tokens,
            mean_logprob: self.mean_logprob,
            token_ids: self.token_ids,
            token_logprobs: self.token_logprobs,
        }
    }
}

pub trait InferenceEngine: Send + Sync {
    fn name(&self) -> &str;
    fn lora_capability(&self) -> LoraCapability;
    fn health_check(&self) -> Result<()>;
    fn generate(&self, req: &GenerateRequest) -> Result<GenerateResponse>;

    fn prepare_for_training(&self) -> Result<()> {
        Ok(())
    }

    fn resume_after_training(&self, _adapter_dir: Option<&Path>) -> Result<()> {
        Ok(())
    }
}

pub fn build_inference_engine(
    cfg: &HoneConfig,
    hw: &HardwareProfile,
    initial_adapter: Option<PathBuf>,
) -> Result<Box<dyn InferenceEngine>> {
    let backend = match cfg.inference.backend {
        InferenceBackendKind::Auto => hw.recommend_inference_backend(),
        explicit => explicit,
    };

    match backend {
        InferenceBackendKind::Auto => {
            anyhow::bail!("auto inference backend could not be resolved")
        }
        InferenceBackendKind::Mock => Ok(Box::new(MockInferenceEngine::new(initial_adapter))),
        InferenceBackendKind::OpenaiCompat => Ok(Box::new(OpenAiCompatEngine::from_config(cfg))),
        InferenceBackendKind::Ollama => Ok(Box::new(OllamaEngine::from_config(cfg))),
        InferenceBackendKind::LlamaCpp => Ok(Box::new(ManagedServerEngine::new(
            Box::new(LlamaCppProfile),
            cfg.clone(),
            initial_adapter,
        )?)),
        InferenceBackendKind::Strata => Ok(Box::new(ManagedServerEngine::new(
            Box::new(StrataProfile),
            cfg.clone(),
            initial_adapter,
        )?)),
        InferenceBackendKind::Avalon => Ok(Box::new(ManagedServerEngine::new(
            Box::new(AvalonProfile),
            cfg.clone(),
            initial_adapter,
        )?)),
        InferenceBackendKind::ExllamaV3 => Ok(Box::new(ManagedServerEngine::new(
            Box::new(ExllamaV3Profile),
            cfg.clone(),
            initial_adapter,
        )?)),
        InferenceBackendKind::Basalt => Ok(Box::new(ManagedServerEngine::new(
            Box::new(BasaltProfile),
            cfg.clone(),
            initial_adapter,
        )?)),
        InferenceBackendKind::Halogen => Ok(Box::new(ManagedServerEngine::new(
            Box::new(HalogenProfile),
            cfg.clone(),
            initial_adapter,
        )?)),
        InferenceBackendKind::Mlx => Ok(Box::new(ManagedServerEngine::new(
            Box::new(MlxProfile),
            cfg.clone(),
            initial_adapter,
        )?)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_task_uses_eval_and_train_decoding() {
        let task = Task {
            id: "t1".to_string(),
            domain: Default::default(),
            prompt: "Solve 2+2".to_string(),
            system_prompt: Some("Be concise".to_string()),
            messages: vec![],
            tools: vec![],
            constraints: Default::default(),
            sandbox: None,
            metadata: serde_json::Value::Null,
        };
        let cfg = InferenceConfig::default();

        let eval_req = GenerateRequest::from_task(&task, &cfg, 0, true);
        assert!(eval_req.is_eval);
        assert_eq!(eval_req.decoding.temperature, 0.0);
        assert!(!eval_req.decoding.request_logprobs);

        let train_req = GenerateRequest::from_task(&task, &cfg, 2, false);
        assert!(!train_req.is_eval);
        assert_eq!(train_req.sample_idx, 2);
        assert_eq!(train_req.decoding.temperature, cfg.temperature);
        assert!(train_req.decoding.request_logprobs);
    }

    #[test]
    fn into_rollout_splits_think_and_preserves_logprobs() {
        let resp = GenerateResponse {
            raw_output: "<think>step one</think>\n42".to_string(),
            tool_calls: vec![],
            mean_logprob: Some(-0.25),
            token_ids: Some(vec![10, 20]),
            token_logprobs: Some(vec![-0.1, -0.4]),
        };

        let rollout = resp.into_rollout("t1", "prompt");
        assert_eq!(rollout.think_text.as_deref(), Some("step one"));
        assert_eq!(rollout.answer_text, "42");
        assert!(rollout.think_tokens > 0);
        assert!(rollout.answer_tokens > 0);
        assert_eq!(rollout.mean_logprob, Some(-0.25));
        assert_eq!(rollout.token_ids, Some(vec![10, 20]));
        assert_eq!(rollout.token_logprobs, Some(vec![-0.1, -0.4]));
    }

    #[test]
    fn build_inference_engine_constructs_and_resolves_auto() {
        let cpu_hw =
            HardwareProfile::from_components("linux", "x86_64", 8, 32_768, 16_384, vec![], false);
        let apple_hw =
            HardwareProfile::from_components("macos", "aarch64", 12, 65_536, 48_000, vec![], false);

        let mut cfg = HoneConfig::default();
        cfg.inference.backend = InferenceBackendKind::Mock;
        let mock = build_inference_engine(&cfg, &cpu_hw, None).unwrap();
        assert_eq!(mock.name(), "mock");

        cfg.inference.backend = InferenceBackendKind::OpenaiCompat;
        let compat = build_inference_engine(&cfg, &cpu_hw, None).unwrap();
        assert_eq!(compat.name(), "openai_compat");

        cfg.inference.backend = InferenceBackendKind::Ollama;
        let ollama = build_inference_engine(&cfg, &cpu_hw, None).unwrap();
        assert_eq!(ollama.name(), "ollama");
        assert_eq!(ollama.lora_capability(), LoraCapability::OllamaModelfile);

        cfg.inference.backend = InferenceBackendKind::Auto;
        let auto_apple = build_inference_engine(&cfg, &apple_hw, None).unwrap();
        assert_eq!(auto_apple.name(), "mlx");
        assert_ne!(auto_apple.name(), "mock");

        let auto_cpu = build_inference_engine(&cfg, &cpu_hw, None).unwrap();
        assert_eq!(auto_cpu.name(), "llama_cpp");
        assert_ne!(auto_cpu.name(), "mock");
    }
}
