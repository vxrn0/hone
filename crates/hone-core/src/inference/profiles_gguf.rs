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

/// Minimum recommended context window per `llama-server` parallel slot.
pub const MIN_RECOMMENDED_CTX_PER_SLOT: usize = 2048;

/// Parses `--parallel <N>`, `--parallel=<N>`, `-np <N>`, or `-np=<N>` from `extra_args`.
/// Returns the last valid value `> 0`, or `1` when absent.
pub fn parse_llama_parallel_slots(extra_args: &[String]) -> usize {
    let mut slots = 1usize;
    let mut i = 0usize;
    while i < extra_args.len() {
        let arg = extra_args[i].as_str();
        let candidate = if arg == "--parallel" || arg == "-np" {
            let next = extra_args.get(i + 1).map(String::as_str);
            i += 2;
            next
        } else if let Some(val) = arg
            .strip_prefix("--parallel=")
            .or_else(|| arg.strip_prefix("-np="))
        {
            i += 1;
            Some(val)
        } else {
            i += 1;
            None
        };
        if let Some(parsed) = candidate.and_then(|s| s.parse::<usize>().ok()) {
            if parsed > 0 {
                slots = parsed;
            }
        }
    }
    slots
}

/// Returns `true` when `extra_args` enables unified KV cache sharing across parallel slots.
pub fn has_kv_unified_flag(extra_args: &[String]) -> bool {
    extra_args.iter().any(|arg| {
        matches!(
            arg.as_str(),
            "--kv-unified" | "-kvu" | "--kv-unified=true" | "--kv-unified=1"
        )
    })
}

/// Returns a warning message when `llama-server` splits `context_length` across parallel slots
/// to fewer than [`MIN_RECOMMENDED_CTX_PER_SLOT`] tokens per slot without `--kv-unified`.
pub fn context_per_slot_warning(context_length: usize, extra_args: &[String]) -> Option<String> {
    if has_kv_unified_flag(extra_args) {
        return None;
    }
    let slots = parse_llama_parallel_slots(extra_args);
    let ctx_per_slot = context_length / slots;
    if ctx_per_slot < MIN_RECOMMENDED_CTX_PER_SLOT {
        Some(format!(
            "llama-server divides -c ({context_length}) across {slots} parallel slot(s) = {ctx_per_slot} tokens/slot (< {MIN_RECOMMENDED_CTX_PER_SLOT})"
        ))
    } else {
        None
    }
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
            args.push(format!("{adapter_str}:{}", managed.lora_scale));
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
                "-m models/base.gguf --host 127.0.0.1 --port 9090 -c 4096 -ngl 32 --lora-scaled adapters/iter_1.gguf:0.75 --threads 8"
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

    #[test]
    fn parses_parallel_slots_and_warns_below_2048_per_slot() {
        let s = |vals: &[&str]| vals.iter().map(|v| (*v).to_string()).collect::<Vec<_>>();

        assert_eq!(parse_llama_parallel_slots(&[]), 1);
        assert_eq!(parse_llama_parallel_slots(&s(&["--parallel", "4"])), 4);
        assert_eq!(parse_llama_parallel_slots(&s(&["--parallel=6"])), 6);
        assert_eq!(parse_llama_parallel_slots(&s(&["-np", "3"])), 3);
        assert_eq!(parse_llama_parallel_slots(&s(&["-np=2"])), 2);
        // Last valid positive value wins; invalid/zero ignored.
        assert_eq!(
            parse_llama_parallel_slots(&s(&["--parallel", "4", "-np", "0", "--parallel=abc"])),
            4
        );
        assert_eq!(
            parse_llama_parallel_slots(&s(&["--parallel", "2", "-np", "5"])),
            5
        );

        let p4 = s(&["--parallel", "4"]);
        let warn = context_per_slot_warning(4096, &p4).expect("4096/4=1024 should warn");
        assert!(warn.contains("1024 tokens/slot"));
        assert!(warn.contains("4 parallel slot(s)"));

        assert!(context_per_slot_warning(12288, &p4).is_none());
        assert!(context_per_slot_warning(8192, &p4).is_none());

        for flag in [
            "--kv-unified",
            "-kvu",
            "--kv-unified=true",
            "--kv-unified=1",
        ] {
            let args = s(&["--parallel", "4", flag]);
            assert!(has_kv_unified_flag(&args));
            assert!(context_per_slot_warning(4096, &args).is_none());
        }
    }
}
