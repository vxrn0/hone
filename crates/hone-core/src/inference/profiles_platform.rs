use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;

use anyhow::{bail, Context, Result};

use crate::config::HoneConfig;
use crate::inference::{
    resolve_gguf_lora, GenerateRequest, GenerateResponse, InferenceEngine, LoraCapability,
    OpenAiCompatEngine, ServerLaunchSpec, ServerProfile,
};

const DEFAULT_HALOGEN_IMAGE: &str = "ghcr.io/peonist-ai/halogen-flash-server:latest";
const DEFAULT_INFERENCE_BASE_URL: &str = "http://127.0.0.1:8080/v1";
const DEFAULT_OLLAMA_BASE_URL: &str = "http://127.0.0.1:11434/v1";

pub struct BasaltProfile;

impl ServerProfile for BasaltProfile {
    fn engine_name(&self) -> &'static str {
        "basalt"
    }

    fn lora_capability(&self) -> LoraCapability {
        LoraCapability::None
    }

    fn build_launch(
        &self,
        cfg: &HoneConfig,
        _active_adapter: Option<&Path>,
    ) -> Result<ServerLaunchSpec> {
        let Some(model) = cfg.model.resolved_inference_path() else {
            bail!(
                "basalt inference requires config.model.inference_path or config.model.checkpoint_path to be set"
            );
        };
        let managed = &cfg.inference.managed;
        let program = managed
            .binary
            .clone()
            .unwrap_or_else(|| PathBuf::from("basalt"));
        let mut args = vec![
            "serve".to_string(),
            "--model".to_string(),
            model.to_string_lossy().into_owned(),
            "--host".to_string(),
            managed.host.clone(),
            "--port".to_string(),
            managed.port.to_string(),
        ];
        args.extend(managed.extra_args.iter().cloned());

        Ok(ServerLaunchSpec {
            program,
            args,
            env: BTreeMap::new(),
        })
    }
}

pub struct HalogenProfile;

fn halogen_model_mount(checkpoint: &Path) -> Result<(String, String)> {
    let is_hgn_file = checkpoint.is_file()
        || checkpoint
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("hgn"));
    if is_hgn_file {
        let parent = checkpoint
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let file_name = checkpoint
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "config.model.checkpoint_path has no valid file name: {}",
                    checkpoint.display()
                )
            })?;
        Ok((
            parent.to_string_lossy().into_owned(),
            format!("/models/{file_name}"),
        ))
    } else {
        Ok((
            checkpoint.to_string_lossy().into_owned(),
            "/models".to_string(),
        ))
    }
}

impl ServerProfile for HalogenProfile {
    fn engine_name(&self) -> &'static str {
        "halogen"
    }

    fn lora_capability(&self) -> LoraCapability {
        LoraCapability::RestartWithAdapterDir
    }

    fn supports_logprobs(&self) -> bool {
        false
    }

    fn build_launch(
        &self,
        cfg: &HoneConfig,
        active_adapter: Option<&Path>,
    ) -> Result<ServerLaunchSpec> {
        let Some(checkpoint) = cfg.model.resolved_inference_path() else {
            bail!(
                "halogen inference requires config.model.inference_path or config.model.checkpoint_path to be set (dir or .hgn weights)"
            );
        };
        let (model_mount, model_in_container) = halogen_model_mount(checkpoint)?;
        let managed = &cfg.inference.managed;
        let program = managed
            .binary
            .clone()
            .unwrap_or_else(|| PathBuf::from("podman"));
        let image = managed
            .container_image
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(DEFAULT_HALOGEN_IMAGE);

        let mut args = vec![
            "run".to_string(),
            "--rm".to_string(),
            "--device=/dev/kfd".to_string(),
            "--device=/dev/dri".to_string(),
            "-p".to_string(),
            format!("{}:{}:8731", managed.host, managed.port),
            "-v".to_string(),
            format!("{model_mount}:/models:ro"),
        ];
        if let Some(dir) = active_adapter {
            args.push("-v".to_string());
            args.push(format!("{}:/adapters:ro", dir.display()));
        }
        args.push(image.to_string());
        args.push("--model".to_string());
        args.push(model_in_container);
        if active_adapter.is_some() {
            args.push("--adapters".to_string());
            args.push("/adapters".to_string());
        }
        args.extend(managed.extra_args.iter().cloned());

        Ok(ServerLaunchSpec {
            program,
            args,
            env: BTreeMap::new(),
        })
    }
}

pub struct MlxProfile;

impl ServerProfile for MlxProfile {
    fn engine_name(&self) -> &'static str {
        "mlx"
    }

    fn lora_capability(&self) -> LoraCapability {
        LoraCapability::RestartWithAdapterDir
    }

    fn build_launch(
        &self,
        cfg: &HoneConfig,
        active_adapter: Option<&Path>,
    ) -> Result<ServerLaunchSpec> {
        let managed = &cfg.inference.managed;
        let program = managed
            .binary
            .clone()
            .unwrap_or_else(|| PathBuf::from("python3"));
        let model = cfg
            .model
            .resolved_inference_path()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|| cfg.model.name.clone());

        let mut args = vec![
            "-m".to_string(),
            "mlx_lm.server".to_string(),
            "--model".to_string(),
            model,
            "--host".to_string(),
            managed.host.clone(),
            "--port".to_string(),
            managed.port.to_string(),
        ];
        if let Some(adapter) = active_adapter {
            args.push("--adapter-path".to_string());
            args.push(adapter.to_string_lossy().into_owned());
        }
        args.extend(managed.extra_args.iter().cloned());

        Ok(ServerLaunchSpec {
            program,
            args,
            env: BTreeMap::new(),
        })
    }
}

#[derive(Debug)]
pub struct OllamaEngine {
    base_url: String,
    base_model: String,
    active_model: Mutex<String>,
    work_dir: PathBuf,
    api_key_env: Option<String>,
    timeout_secs: u64,
    ollama_bin: PathBuf,
}

impl OllamaEngine {
    pub fn from_config(cfg: &HoneConfig) -> Self {
        let base_url = if cfg.inference.base_url.trim() == DEFAULT_INFERENCE_BASE_URL {
            DEFAULT_OLLAMA_BASE_URL.to_string()
        } else {
            cfg.inference.base_url.clone()
        };
        let ollama_bin = cfg
            .inference
            .managed
            .binary
            .clone()
            .unwrap_or_else(|| PathBuf::from("ollama"));
        Self {
            base_url,
            base_model: cfg.model.name.clone(),
            active_model: Mutex::new(cfg.model.name.clone()),
            work_dir: cfg.work_dir.clone(),
            api_key_env: cfg.inference.api_key_env.clone(),
            timeout_secs: cfg.inference.timeout_secs,
            ollama_bin,
        }
    }

    pub fn render_modelfile(base_model: &str, gguf_adapter: &Path) -> String {
        format!("FROM {base_model}\nADAPTER {}\n", gguf_adapter.display())
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub fn active_model(&self) -> String {
        self.active_model
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    fn client(&self) -> OpenAiCompatEngine {
        OpenAiCompatEngine::new(
            &self.base_url,
            self.active_model(),
            self.api_key_env.clone(),
            self.timeout_secs,
        )
    }
}

fn sanitize_tag(model: &str) -> String {
    let sanitized: String = model
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '-'
            }
        })
        .collect();
    let trimmed = sanitized.trim_matches('-');
    if trimmed.is_empty() {
        "hone-model".to_string()
    } else {
        trimmed.to_string()
    }
}

impl InferenceEngine for OllamaEngine {
    fn name(&self) -> &str {
        "ollama"
    }

    fn lora_capability(&self) -> LoraCapability {
        LoraCapability::OllamaModelfile
    }

    fn health_check(&self) -> Result<()> {
        self.client().health_check()
    }

    fn generate(&self, req: &GenerateRequest) -> Result<GenerateResponse> {
        self.client().generate(req)
    }

    fn resume_after_training(&self, adapter_dir: Option<&Path>) -> Result<()> {
        let Some(dir) = adapter_dir else {
            let mut guard = self.active_model.lock().unwrap_or_else(|e| e.into_inner());
            *guard = self.base_model.clone();
            return Ok(());
        };

        let gguf_adapter = resolve_gguf_lora(dir)?;
        fs::create_dir_all(&self.work_dir).with_context(|| {
            format!(
                "failed to create ollama work dir {}",
                self.work_dir.display()
            )
        })?;
        let modelfile_path = self.work_dir.join("ollama.Modelfile");
        let modelfile = Self::render_modelfile(&self.base_model, &gguf_adapter);
        fs::write(&modelfile_path, modelfile).with_context(|| {
            format!(
                "failed to write ollama Modelfile {}",
                modelfile_path.display()
            )
        })?;

        let tag = format!("{}-hone-active", sanitize_tag(&self.base_model));
        let output = Command::new(&self.ollama_bin)
            .arg("create")
            .arg(&tag)
            .arg("-f")
            .arg(&modelfile_path)
            .output()
            .with_context(|| {
                format!(
                    "failed to invoke {} create {tag}",
                    self.ollama_bin.display()
                )
            })?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            bail!(
                "ollama create {tag} failed (status {}): {}",
                output.status,
                stderr.trim()
            );
        }

        let mut guard = self.active_model.lock().unwrap_or_else(|e| e.into_inner());
        *guard = tag;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basalt_reports_none_and_builds_serve_args() {
        assert_eq!(BasaltProfile.engine_name(), "basalt");
        assert_eq!(BasaltProfile.lora_capability(), LoraCapability::None);

        let mut cfg = HoneConfig::default();
        assert!(BasaltProfile.build_launch(&cfg, None).is_err());

        cfg.model.checkpoint_path = Some(PathBuf::from("models/qwen3"));
        cfg.inference.managed.host = "0.0.0.0".to_string();
        cfg.inference.managed.port = 8123;
        cfg.inference.managed.extra_args = vec!["--tp".to_string(), "2".to_string()];

        let spec = BasaltProfile
            .build_launch(&cfg, Some(Path::new("adapters/ignored")))
            .unwrap();
        assert_eq!(spec.program, PathBuf::from("basalt"));
        assert_eq!(
            spec.args,
            "serve --model models/qwen3 --host 0.0.0.0 --port 8123 --tp 2"
                .split(' ')
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn halogen_builds_container_args_with_rocm_devices_and_adapters() {
        assert!(!HalogenProfile.supports_logprobs());
        assert_eq!(
            DEFAULT_HALOGEN_IMAGE,
            "ghcr.io/peonist-ai/halogen-flash-server:latest"
        );

        let mut cfg = HoneConfig::default();
        cfg.model.checkpoint_path = Some(PathBuf::from("models/model.hgn"));
        cfg.inference.managed.port = 9000;
        cfg.inference.managed.extra_args = vec!["--max-seqs".to_string(), "4".to_string()];

        let base = HalogenProfile.build_launch(&cfg, None).unwrap();
        assert_eq!(base.program, PathBuf::from("podman"));
        assert!(base.args.contains(&"--device=/dev/kfd".to_string()));
        assert!(base.args.contains(&"--device=/dev/dri".to_string()));
        assert_eq!(
            base.args,
            [
                "run",
                "--rm",
                "--device=/dev/kfd",
                "--device=/dev/dri",
                "-p",
                "127.0.0.1:9000:8731",
                "-v",
                "models:/models:ro",
                DEFAULT_HALOGEN_IMAGE,
                "--model",
                "/models/model.hgn",
                "--max-seqs",
                "4",
            ]
        );

        let with_adapters = HalogenProfile
            .build_launch(&cfg, Some(Path::new("work/iter_1")))
            .unwrap();
        assert!(with_adapters
            .args
            .contains(&"work/iter_1:/adapters:ro".to_string()));
        assert!(with_adapters.args.contains(&"--adapters".to_string()));
        assert!(with_adapters.args.contains(&"/adapters".to_string()));
    }

    #[test]
    fn mlx_builds_server_args_with_optional_adapter_path() {
        let mut cfg = HoneConfig::default();
        cfg.model.name = "mlx-community/Qwen3-8B-4bit".to_string();
        cfg.inference.managed.port = 8099;

        let base = MlxProfile.build_launch(&cfg, None).unwrap();
        assert_eq!(base.program, PathBuf::from("python3"));
        assert_eq!(
            base.args,
            "-m mlx_lm.server --model mlx-community/Qwen3-8B-4bit --host 127.0.0.1 --port 8099"
                .split(' ')
                .collect::<Vec<_>>()
        );

        cfg.model.checkpoint_path = Some(PathBuf::from("models/local-mlx"));
        let with_adapter = MlxProfile
            .build_launch(&cfg, Some(Path::new("adapters/mlx_iter_1")))
            .unwrap();
        assert_eq!(
            with_adapter.args,
            "-m mlx_lm.server --model models/local-mlx --host 127.0.0.1 --port 8099 --adapter-path adapters/mlx_iter_1"
                .split(' ')
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn ollama_renders_modelfile_and_resolves_default_port() {
        let mut cfg = HoneConfig::default();
        cfg.model.name = "qwen3:8b".to_string();
        let default_engine = OllamaEngine::from_config(&cfg);
        assert_eq!(default_engine.base_url(), "http://127.0.0.1:11434/v1");
        assert_eq!(default_engine.active_model(), "qwen3:8b");
        assert_eq!(
            default_engine.lora_capability(),
            LoraCapability::OllamaModelfile
        );

        cfg.inference.base_url = "http://localhost:22434/v1".to_string();
        let custom_engine = OllamaEngine::from_config(&cfg);
        assert_eq!(custom_engine.base_url(), "http://localhost:22434/v1");

        let rendered = OllamaEngine::render_modelfile("qwen3:8b", Path::new("work/adapter.gguf"));
        assert_eq!(rendered, "FROM qwen3:8b\nADAPTER work/adapter.gguf\n");
    }
}
