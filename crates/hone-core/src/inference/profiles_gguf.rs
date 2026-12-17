use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{bail, Result};

use crate::config::HoneConfig;
use crate::inference::{LoraCapability, ServerLaunchSpec, ServerProfile};

pub fn require_gguf_model(cfg: &HoneConfig, engine: &str) -> Result<PathBuf> {
    let Some(path) = cfg.model.resolved_inference_path() else {
        bail!(
            "{engine} inference requires config.model.inference_path or config.model.checkpoint_path to be set to a GGUF file"
        );
    };
    Ok(path.to_path_buf())
}

struct GgufLayout {
    engine: &'static str,
    default_bin: &'static str,
    model_flag: &'static str,
    ctx_flag: &'static str,
    include_gpu_layers: bool,
    scaled_lora: bool,
}

fn build_gguf_launch(
    layout: &GgufLayout,
    cfg: &HoneConfig,
    active_adapter: Option<&Path>,
) -> Result<ServerLaunchSpec> {
    let model = require_gguf_model(cfg, layout.engine)?;
    let managed = &cfg.inference.managed;
    let program = managed
        .binary
        .clone()
        .unwrap_or_else(|| PathBuf::from(layout.default_bin));

    let mut args = vec![
        layout.model_flag.to_string(),
        model.to_string_lossy().into_owned(),
        "--host".to_string(),
        managed.host.clone(),
        "--port".to_string(),
        managed.port.to_string(),
        layout.ctx_flag.to_string(),
        cfg.model.context_length.to_string(),
    ];

    if layout.include_gpu_layers {
        args.push("-ngl".to_string());
        args.push(managed.gpu_layers.to_string());
    }

    if let Some(adapter) = active_adapter {
        let adapter_str = adapter.to_string_lossy().into_owned();
        if layout.scaled_lora {
            args.push("--lora-scaled".to_string());
            args.push(adapter_str);
            args.push(managed.lora_scale.to_string());
        } else {
            args.push("--lora".to_string());
            args.push(adapter_str);
        }
    }

    args.extend(managed.extra_args.iter().cloned());

    Ok(ServerLaunchSpec {
        program,
        args,
        env: BTreeMap::new(),
    })
}

pub struct LlamaCppProfile;

impl ServerProfile for LlamaCppProfile {
    fn engine_name(&self) -> &'static str {
        "llama_cpp"
    }

    fn lora_capability(&self) -> LoraCapability {
        LoraCapability::RestartWithGguf
    }

    fn build_launch(
        &self,
        cfg: &HoneConfig,
        active_adapter: Option<&Path>,
    ) -> Result<ServerLaunchSpec> {
        const LAYOUT: GgufLayout = GgufLayout {
            engine: "llama_cpp",
            default_bin: "llama-server",
            model_flag: "-m",
            ctx_flag: "-c",
            include_gpu_layers: true,
            scaled_lora: true,
        };
        build_gguf_launch(&LAYOUT, cfg, active_adapter)
    }
}

pub struct StrataProfile;

impl ServerProfile for StrataProfile {
    fn engine_name(&self) -> &'static str {
        "strata"
    }

    fn lora_capability(&self) -> LoraCapability {
        LoraCapability::RestartWithGguf
    }

    fn build_launch(
        &self,
        cfg: &HoneConfig,
        active_adapter: Option<&Path>,
    ) -> Result<ServerLaunchSpec> {
        let model = require_gguf_model(cfg, self.engine_name())?;
        let managed = &cfg.inference.managed;
        let program = managed
            .binary
            .clone()
            .unwrap_or_else(|| PathBuf::from("rustingstrata"));

        let mut args = vec![
            "serve".to_string(),
            "--model".to_string(),
            model.to_string_lossy().into_owned(),
            "--addr".to_string(),
            format!("{}:{}", managed.host, managed.port),
            "--gpu".to_string(),
        ];

        if let Some(adapter) = active_adapter {
            args.push("--lora".to_string());
            args.push(format!("{}:{}", adapter.display(), managed.lora_scale));
        }

        args.extend(managed.extra_args.iter().cloned());

        Ok(ServerLaunchSpec {
            program,
            args,
            env: BTreeMap::new(),
        })
    }
}

pub struct AvalonProfile;

impl ServerProfile for AvalonProfile {
    fn engine_name(&self) -> &'static str {
        "avalon"
    }

    fn lora_capability(&self) -> LoraCapability {
        LoraCapability::RestartWithGguf
    }

    fn build_launch(
        &self,
        cfg: &HoneConfig,
        active_adapter: Option<&Path>,
    ) -> Result<ServerLaunchSpec> {
        const LAYOUT: GgufLayout = GgufLayout {
            engine: "avalon",
            default_bin: "avalon-server",
            model_flag: "-m",
            ctx_flag: "-c",
            include_gpu_layers: true,
            scaled_lora: true,
        };
        build_gguf_launch(&LAYOUT, cfg, active_adapter)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg_with_gguf() -> HoneConfig {
        let mut cfg = HoneConfig::default();
        cfg.model.checkpoint_path = Some(PathBuf::from("models/base.gguf"));
        cfg.model.context_length = 4096;
        cfg.inference.managed.host = "127.0.0.1".to_string();
        cfg.inference.managed.port = 9090;
        cfg.inference.managed.gpu_layers = 32;
        cfg.inference.managed.lora_scale = 0.75;
        cfg
    }

    #[test]
    fn gguf_profiles_require_checkpoint_path() {
        let cfg = HoneConfig::default();
        for profile in [
            &LlamaCppProfile as &dyn ServerProfile,
            &StrataProfile,
            &AvalonProfile,
        ] {
            let err = profile.build_launch(&cfg, None).unwrap_err().to_string();
            assert!(err.contains(profile.engine_name()));
            assert!(err.contains("checkpoint_path"));
            assert_eq!(profile.lora_capability(), LoraCapability::RestartWithGguf);
        }
    }

    #[test]
    fn llama_cpp_and_avalon_build_launch_args() {
        let mut cfg = cfg_with_gguf();
        cfg.inference.managed.extra_args = vec!["--threads".to_string(), "8".to_string()];
        let adapter = Path::new("adapters/iter_1.gguf");

        for (profile, default_bin) in [
            (&LlamaCppProfile as &dyn ServerProfile, "llama-server"),
            (&AvalonProfile, "avalon-server"),
        ] {
            let base = profile.build_launch(&cfg, None).unwrap();
            assert_eq!(base.program, PathBuf::from(default_bin));
            assert_eq!(
                base.args,
                "-m models/base.gguf --host 127.0.0.1 --port 9090 -c 4096 -ngl 32 --threads 8"
                    .split(' ')
                    .collect::<Vec<_>>()
            );

            let with_lora = profile.build_launch(&cfg, Some(adapter)).unwrap();
            assert_eq!(
                with_lora.args,
                "-m models/base.gguf --host 127.0.0.1 --port 9090 -c 4096 -ngl 32 --lora-scaled adapters/iter_1.gguf 0.75 --threads 8"
                    .split(' ')
                    .collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn strata_builds_launch_args_and_custom_binary() {
        let mut cfg = cfg_with_gguf();
        cfg.inference.managed.extra_args = vec!["--flash-attn".to_string()];
        let adapter = Path::new("adapters/iter_2.gguf");

        let default_base = StrataProfile.build_launch(&cfg, None).unwrap();
        assert_eq!(default_base.program, PathBuf::from("rustingstrata"));
        assert_eq!(
            default_base.args,
            "serve --model models/base.gguf --addr 127.0.0.1:9090 --gpu --flash-attn"
                .split(' ')
                .collect::<Vec<_>>()
        );

        cfg.inference.managed.binary = Some(PathBuf::from("/opt/bin/custom-strata"));
        let with_lora = StrataProfile.build_launch(&cfg, Some(adapter)).unwrap();
        assert_eq!(with_lora.program, PathBuf::from("/opt/bin/custom-strata"));
        assert_eq!(
            with_lora.args,
            "serve --model models/base.gguf --addr 127.0.0.1:9090 --gpu --lora adapters/iter_2.gguf:0.75 --flash-attn"
                .split(' ')
                .collect::<Vec<_>>()
        );
    }
}
