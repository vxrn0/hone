use std::fmt::Write as _;
#[cfg(unix)]
use std::path::{Path, PathBuf};
#[cfg(unix)]
use std::process::Command;

use serde::{Deserialize, Serialize};

use crate::config::{HoneConfig, InferenceBackendKind, TrainerAlgorithm, TrainerBackend};
use crate::hardware::{detect_hardware, AcceleratorKind, HardwareProfile};
use crate::inference::profiles_gguf::{
    context_per_slot_warning, has_kv_unified_flag, parse_llama_parallel_slots,
};
use crate::setup::build_setup_plan;
use crate::tiering::plan_memory_tiers;

const BYTES_PER_MIB: u64 = 1024 * 1024;
const KIB_PER_GIB: u64 = 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckSeverity {
    Ok,
    Warn,
    Fail,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DoctorCheck {
    pub name: String,
    pub severity: CheckSeverity,
    pub message: String,
    pub hint: Option<String>,
}

impl DoctorCheck {
    fn new(
        name: &str,
        severity: CheckSeverity,
        message: impl Into<String>,
        hint: Option<&str>,
    ) -> Self {
        Self {
            name: name.to_string(),
            severity,
            message: message.into(),
            hint: hint.map(str::to_string),
        }
    }

    fn ok(name: &str, message: impl Into<String>) -> Self {
        Self::new(name, CheckSeverity::Ok, message, None)
    }

    fn warn(name: &str, message: impl Into<String>, hint: Option<&str>) -> Self {
        Self::new(name, CheckSeverity::Warn, message, hint)
    }

    fn fail(name: &str, message: impl Into<String>, hint: Option<&str>) -> Self {
        Self::new(name, CheckSeverity::Fail, message, hint)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DoctorReport {
    pub hardware: HardwareProfile,
    pub resolved_inference: InferenceBackendKind,
    pub resolved_trainer: TrainerBackend,
    pub checks: Vec<DoctorCheck>,
}

impl DoctorReport {
    pub fn has_failures(&self) -> bool {
        self.checks
            .iter()
            .any(|c| c.severity == CheckSeverity::Fail)
    }

    pub fn warning_count(&self) -> usize {
        self.checks
            .iter()
            .filter(|c| c.severity == CheckSeverity::Warn)
            .count()
    }

    pub fn format_pretty(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "Hardware: {}/{} ({:?}, {} MB RAM, {} GPU(s))",
            self.hardware.os,
            self.hardware.arch,
            self.hardware.accelerator,
            self.hardware.total_ram_mb,
            self.hardware.gpus.len(),
        );
        let _ = writeln!(
            out,
            "Resolved backends: inference={:?}, trainer={:?}",
            self.resolved_inference, self.resolved_trainer
        );

        for check in &self.checks {
            let tag = match check.severity {
                CheckSeverity::Ok => "OK",
                CheckSeverity::Warn => "WARN",
                CheckSeverity::Fail => "FAIL",
            };
            let _ = writeln!(out, "[{tag}] {}: {}", check.name, check.message);
            if let Some(hint) = &check.hint {
                let _ = writeln!(out, "       hint: {hint}");
            }
        }

        let failures = self
            .checks
            .iter()
            .filter(|c| c.severity == CheckSeverity::Fail)
            .count();
        let _ = writeln!(
            out,
            "Summary: {} failure(s), {} warning(s)",
            failures,
            self.warning_count()
        );
        out
    }
}

/// Runs capability-aware preflight checks against the host hardware profile.
pub fn run_doctor(cfg: &HoneConfig) -> DoctorReport {
    run_doctor_with_profile(cfg, &detect_hardware())
}

/// Runs capability-aware preflight checks against an explicit [`HardwareProfile`].
pub fn run_doctor_with_profile(cfg: &HoneConfig, hw: &HardwareProfile) -> DoctorReport {
    let resolved_inference = match cfg.inference.backend {
        InferenceBackendKind::Auto => hw.recommend_inference_backend(),
        explicit => explicit,
    };
    let resolved_trainer = match cfg.training.backend {
        TrainerBackend::Auto => hw.recommend_trainer_backend(),
        explicit => explicit,
    };

    let mut checks = vec![
        check_config(cfg),
        check_inference_compat(resolved_inference, hw),
        check_trainer_compat(resolved_trainer, cfg.training.algorithm, hw),
        check_runtime_tools(cfg, hw),
        check_memory_tiering(cfg, hw, resolved_inference, resolved_trainer),
        check_tasks(cfg),
    ];

    if resolved_inference == InferenceBackendKind::OpenaiCompat {
        checks.push(check_api_endpoint(cfg));
    }
    if resolved_inference == InferenceBackendKind::LlamaCpp {
        checks.push(check_llama_ctx_per_slot(cfg));
    }

    #[cfg(unix)]
    checks.push(check_disk_space(cfg));

    DoctorReport {
        hardware: hw.clone(),
        resolved_inference,
        resolved_trainer,
        checks,
    }
}

fn check_config(cfg: &HoneConfig) -> DoctorCheck {
    match cfg.validate() {
        Ok(()) => DoctorCheck::ok("config", "configuration is valid"),
        Err(err) => DoctorCheck::fail("config", err.to_string(), None),
    }
}

fn check_inference_compat(backend: InferenceBackendKind, hw: &HardwareProfile) -> DoctorCheck {
    const NAME: &str = "inference_compat";
    match backend {
        InferenceBackendKind::Mlx => {
            if !hw.is_apple_silicon {
                DoctorCheck::fail(
                    NAME,
                    "mlx inference requires Apple Silicon macOS",
                    Some("select llama_cpp or another host-compatible inference backend"),
                )
            } else {
                DoctorCheck::ok(NAME, "mlx inference is supported on Apple Silicon")
            }
        }
        InferenceBackendKind::Halogen => {
            if !hw.is_strix_halo && hw.accelerator != AcceleratorKind::Rocm {
                DoctorCheck::fail(
                    NAME,
                    "halogen inference requires AMD ROCm or Strix Halo (gfx1151)",
                    Some("select a backend matching your host accelerator"),
                )
            } else if !hw.is_strix_halo {
                DoctorCheck::warn(
                    NAME,
                    "ROCm GPU is not gfx1151 Strix Halo; halogen is tuned for Strix Halo",
                    Some("verify flash attention kernels on this ROCm architecture"),
                )
            } else {
                DoctorCheck::ok(NAME, "halogen inference is supported on Strix Halo")
            }
        }
        InferenceBackendKind::Basalt => {
            if !hw.is_blackwell {
                DoctorCheck::fail(
                    NAME,
                    "basalt inference requires NVIDIA Blackwell sm_120/sm_121",
                    Some("use llama_cpp or another backend on non-Blackwell GPUs"),
                )
            } else {
                DoctorCheck::warn(
                    NAME,
                    "basalt currently reports LoraCapability::None; trained adapters will not be loaded onto basalt until upstream LoRA flags are verified",
                    Some("switch to llama_cpp or mlx if hot-swapping LoRA adapters is required"),
                )
            }
        }
        InferenceBackendKind::OpenaiCompat => DoctorCheck::warn(
            NAME,
            "openai_compat (alias: api) reports LoraCapability::None; trained LoRA adapters will not be hot-loaded",
            Some("use a local managed engine (e.g. llama_cpp, strata, exllamav3) if adapter hot-loading is required"),
        ),
        InferenceBackendKind::ExllamaV3 => {
            if hw.accelerator != AcceleratorKind::Cuda {
                DoctorCheck::fail(
                    NAME,
                    "exllamav3 inference requires an NVIDIA CUDA GPU",
                    None,
                )
            } else {
                DoctorCheck::ok(NAME, "exllamav3 inference is supported on CUDA")
            }
        }
        InferenceBackendKind::LlamaCpp
        | InferenceBackendKind::Strata
        | InferenceBackendKind::Avalon
        | InferenceBackendKind::Ollama
        | InferenceBackendKind::Mock
        | InferenceBackendKind::Auto => {
            DoctorCheck::ok(NAME, format!("{backend:?} inference is compatible"))
        }
    }
}

fn check_api_endpoint(cfg: &HoneConfig) -> DoctorCheck {
    const NAME: &str = "api_endpoint";
    let base_url = cfg.inference.base_url.trim().trim_end_matches('/');
    let model = cfg.inference.resolved_model(&cfg.model.name);

    match cfg.inference.api_key_env.as_deref().map(str::trim) {
        None => DoctorCheck::ok(
            NAME,
            format!("API endpoint {base_url} (model={model}, no api_key_env configured)"),
        ),
        Some("") => DoctorCheck::warn(
            NAME,
            format!("API endpoint {base_url} (model={model}): api_key_env is empty"),
            Some("remove api_key_env or set it to the environment variable name holding your API key"),
        ),
        Some(env_name) => {
            let has_key = std::env::var(env_name)
                .ok()
                .is_some_and(|v| !v.trim().is_empty());
            if has_key {
                DoctorCheck::ok(
                    NAME,
                    format!(
                        "API endpoint {base_url} (model={model}, API key loaded from {env_name})"
                    ),
                )
            } else {
                DoctorCheck::warn(
                    NAME,
                    format!(
                        "API endpoint {base_url} (model={model}): environment variable '{env_name}' is not set or empty"
                    ),
                    Some("export the API key environment variable before running `hone step` or `hone run`"),
                )
            }
        }
    }
}

fn check_llama_ctx_per_slot(cfg: &HoneConfig) -> DoctorCheck {
    const NAME: &str = "llama_context_per_slot";
    let extra_args = &cfg.inference.managed.extra_args;
    let ctx = cfg.model.context_length;
    if let Some(msg) = context_per_slot_warning(ctx, extra_args) {
        DoctorCheck::warn(
            NAME,
            msg,
            Some("increase model.context_length (e.g. slots * 3072) or add --kv-unified to inference.managed.extra_args"),
        )
    } else if has_kv_unified_flag(extra_args) {
        DoctorCheck::ok(
            NAME,
            format!("llama-server uses --kv-unified with context_length={ctx}"),
        )
    } else {
        let slots = parse_llama_parallel_slots(extra_args);
        DoctorCheck::ok(
            NAME,
            format!(
                "llama-server context_length={ctx} across {slots} slot(s) = {} tokens/slot",
                ctx / slots
            ),
        )
    }
}

fn check_trainer_compat(
    trainer: TrainerBackend,
    algorithm: TrainerAlgorithm,
    hw: &HardwareProfile,
) -> DoctorCheck {
    const NAME: &str = "trainer_compat";
    match trainer {
        TrainerBackend::MlxLmLora => {
            if !hw.is_apple_silicon {
                DoctorCheck::fail(NAME, "mlx_lm_lora requires Apple Silicon macOS", None)
            } else if algorithm == TrainerAlgorithm::Dapo {
                DoctorCheck::fail(
                    NAME,
                    "mlx_lm_lora does not support DAPO",
                    Some("use rft, dpo, grpo, orpo, or ppo"),
                )
            } else {
                DoctorCheck::ok(NAME, "mlx_lm_lora trainer is compatible")
            }
        }
        TrainerBackend::Verl => {
            if hw.accelerator != AcceleratorKind::Cuda {
                return DoctorCheck::fail(NAME, "veRL requires a CUDA GPU", None);
            }
            if !matches!(algorithm, TrainerAlgorithm::Grpo | TrainerAlgorithm::Dapo) {
                return DoctorCheck::fail(
                    NAME,
                    format!("veRL only supports grpo or dapo (got {algorithm:?})"),
                    Some("set training.algorithm to grpo or dapo"),
                );
            }
            let vram_mb = hw.gpus.first().map_or(0, |g| g.total_vram_mb);
            if vram_mb < 16_384 {
                DoctorCheck::fail(
                    NAME,
                    format!("veRL requires at least 16 GiB CUDA VRAM (detected {vram_mb} MiB)"),
                    None,
                )
            } else if vram_mb < 24_576 {
                DoctorCheck::warn(
                    NAME,
                    format!("veRL recommends >= 24 GiB CUDA VRAM (detected {vram_mb} MiB)"),
                    None,
                )
            } else {
                DoctorCheck::ok(
                    NAME,
                    format!("veRL trainer is compatible ({vram_mb} MiB VRAM)"),
                )
            }
        }
        TrainerBackend::Unsloth => {
            if !matches!(
                hw.accelerator,
                AcceleratorKind::Cuda | AcceleratorKind::Rocm
            ) {
                DoctorCheck::fail(NAME, "unsloth requires a CUDA or ROCm GPU", None)
            } else if !matches!(
                algorithm,
                TrainerAlgorithm::Rft | TrainerAlgorithm::Dpo | TrainerAlgorithm::Grpo
            ) {
                DoctorCheck::fail(
                    NAME,
                    format!("unsloth supports rft, dpo, or grpo (got {algorithm:?})"),
                    None,
                )
            } else if algorithm == TrainerAlgorithm::Grpo {
                DoctorCheck::ok(
                    NAME,
                    "unsloth GRPO is compatible (hone __score hook auto-configured)",
                )
            } else {
                DoctorCheck::ok(NAME, "unsloth trainer is compatible")
            }
        }
        TrainerBackend::Lorasmith => {
            if algorithm != TrainerAlgorithm::Rft {
                DoctorCheck::fail(NAME, "lorasmith supports only RFT/SFT mode", None)
            } else {
                DoctorCheck::ok(NAME, "lorasmith trainer is compatible")
            }
        }
        TrainerBackend::Soup => {
            if matches!(algorithm, TrainerAlgorithm::Ppo | TrainerAlgorithm::Dapo) {
                DoctorCheck::fail(NAME, format!("soup does not support {algorithm:?}"), None)
            } else if hw.accelerator == AcceleratorKind::Cpu {
                DoctorCheck::warn(NAME, "training on CPU without GPU will be slow", None)
            } else {
                DoctorCheck::ok(NAME, "soup trainer is compatible")
            }
        }
        TrainerBackend::Oumi => {
            if matches!(
                algorithm,
                TrainerAlgorithm::Grpo
                    | TrainerAlgorithm::Orpo
                    | TrainerAlgorithm::Ppo
                    | TrainerAlgorithm::Dapo
            ) {
                DoctorCheck::fail(NAME, format!("oumi does not support {algorithm:?}"), None)
            } else if hw.accelerator == AcceleratorKind::Cpu {
                DoctorCheck::warn(NAME, "training on CPU without GPU will be slow", None)
            } else {
                DoctorCheck::ok(NAME, "oumi trainer is compatible")
            }
        }
        TrainerBackend::Mock | TrainerBackend::External | TrainerBackend::Auto => {
            DoctorCheck::ok(NAME, format!("{trainer:?} trainer is compatible"))
        }
    }
}

fn check_runtime_tools(cfg: &HoneConfig, hw: &HardwareProfile) -> DoctorCheck {
    const NAME: &str = "runtime_tools";
    let plan = build_setup_plan(cfg, hw);
    let missing: Vec<&str> = plan
        .steps
        .iter()
        .filter(|s| !s.already_satisfied)
        .map(|s| s.id.as_str())
        .collect();

    if missing.is_empty() {
        DoctorCheck::ok(NAME, "all required toolchains are satisfied")
    } else {
        DoctorCheck::warn(
            NAME,
            format!("unsatisfied setup step(s): {}", missing.join(", ")),
            Some("run `hone setup` to install missing toolchains"),
        )
    }
}

fn check_memory_tiering(
    cfg: &HoneConfig,
    hw: &HardwareProfile,
    resolved_inference: InferenceBackendKind,
    resolved_trainer: TrainerBackend,
) -> DoctorCheck {
    const NAME: &str = "memory_tiering";
    if resolved_trainer == TrainerBackend::Mock {
        if resolved_inference == InferenceBackendKind::Mock {
            return DoctorCheck::ok(NAME, "skipped in mock mode");
        }
        if resolved_inference == InferenceBackendKind::OpenaiCompat {
            return DoctorCheck::ok(NAME, "skipped for remote API inference with mock trainer");
        }
    }

    match plan_memory_tiers(cfg, hw) {
        Ok(plan) => {
            if plan.vram_overflow_bytes > 0 {
                DoctorCheck::fail(
                    NAME,
                    format!(
                        "VRAM overflow of {} MiB (pinned {} MiB, hot_cache {} MiB)",
                        plan.vram_overflow_bytes / BYTES_PER_MIB,
                        plan.vram_pinned_bytes / BYTES_PER_MIB,
                        plan.vram_hot_cache_bytes / BYTES_PER_MIB,
                    ),
                    Some("enable quantization or raise hardware.vram_budget_mb"),
                )
            } else if plan.ram_overflow_bytes > 0 {
                DoctorCheck::warn(
                    NAME,
                    format!(
                        "RAM overflow of {} MiB (ram_stream {} MiB, disk_mmap {} MiB)",
                        plan.ram_overflow_bytes / BYTES_PER_MIB,
                        plan.ram_stream_bytes / BYTES_PER_MIB,
                        plan.disk_mmap_bytes / BYTES_PER_MIB,
                    ),
                    Some("enable allow_disk_mmap or reduce model memory footprint"),
                )
            } else {
                DoctorCheck::ok(
                    NAME,
                    format!(
                        "vram_pinned={} MiB, vram_hot={} MiB, ram_stream={} MiB, disk_mmap={} MiB",
                        plan.vram_pinned_bytes / BYTES_PER_MIB,
                        plan.vram_hot_cache_bytes / BYTES_PER_MIB,
                        plan.ram_stream_bytes / BYTES_PER_MIB,
                        plan.disk_mmap_bytes / BYTES_PER_MIB,
                    ),
                )
            }
        }
        Err(_) => DoctorCheck::warn(
            NAME,
            "no local checkpoint/config.json inspected yet; run `hone setup` or set `model.checkpoint_path`",
            None,
        ),
    }
}

fn check_tasks(cfg: &HoneConfig) -> DoctorCheck {
    const NAME: &str = "tasks";
    let mut missing = Vec::new();
    if !cfg.data.train_tasks.is_file() {
        missing.push(format!("train_tasks ({})", cfg.data.train_tasks.display()));
    }
    if !cfg.data.eval_tasks.is_file() {
        missing.push(format!("eval_tasks ({})", cfg.data.eval_tasks.display()));
    }

    if missing.is_empty() {
        DoctorCheck::ok(NAME, "train and eval task files exist")
    } else {
        DoctorCheck::warn(
            NAME,
            format!("missing task file(s): {}", missing.join(", ")),
            Some("provide JSONL task files before running training or evaluation"),
        )
    }
}

#[cfg(unix)]
fn check_disk_space(cfg: &HoneConfig) -> DoctorCheck {
    const NAME: &str = "disk_space";
    let target = if cfg.work_dir.is_absolute() {
        cfg.work_dir.clone()
    } else if let Ok(cwd) = std::env::current_dir() {
        cwd.join(&cfg.work_dir)
    } else {
        PathBuf::from(".")
    };
    let probe = target
        .ancestors()
        .find(|p| p.exists())
        .unwrap_or_else(|| Path::new("."));

    let Ok(output) = Command::new("df").arg("-Pk").arg(probe).output() else {
        return DoctorCheck::warn(NAME, "failed to invoke df for disk space check", None);
    };
    if !output.status.success() {
        return DoctorCheck::warn(NAME, "df returned non-zero status", None);
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let Some(avail_kib) = parse_df_available_kib(&stdout) else {
        return DoctorCheck::warn(NAME, "could not parse df disk space output", None);
    };

    let avail_gib = avail_kib / KIB_PER_GIB;
    if avail_gib < 2 {
        DoctorCheck::fail(
            NAME,
            format!("critically low disk space: {avail_gib} GiB available"),
            Some("free up disk space in work_dir before training"),
        )
    } else if avail_gib < 10 {
        DoctorCheck::warn(
            NAME,
            format!("low disk space: {avail_gib} GiB available"),
            Some("ensure enough space for checkpoints and adapters"),
        )
    } else {
        DoctorCheck::ok(NAME, format!("{avail_gib} GiB disk space available"))
    }
}

#[cfg(unix)]
fn parse_df_available_kib(output: &str) -> Option<u64> {
    let line = output.lines().rfind(|l| !l.trim().is_empty())?;
    let tokens: Vec<&str> = line.split_whitespace().collect();
    let pct_idx = tokens.iter().position(|t| t.ends_with('%'))?;
    let avail_idx = pct_idx.checked_sub(1)?;
    tokens[avail_idx].parse::<u64>().ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::{GpuDevice, GpuVendor};

    fn make_hw(os: &str, arch: &str, gpus: Vec<GpuDevice>) -> HardwareProfile {
        HardwareProfile::from_components(os, arch, 8, 65_536, 49_152, gpus, false)
    }

    fn nvidia_gpu(vram_mb: u64, arch: &str) -> GpuDevice {
        GpuDevice {
            name: "Test NVIDIA GPU".to_string(),
            vendor: GpuVendor::Nvidia,
            total_vram_mb: vram_mb,
            free_vram_mb: Some(vram_mb),
            arch: Some(arch.to_string()),
            unified_memory: false,
        }
    }

    fn amd_gpu(vram_mb: u64, arch: &str) -> GpuDevice {
        GpuDevice {
            name: "Test AMD GPU".to_string(),
            vendor: GpuVendor::Amd,
            total_vram_mb: vram_mb,
            free_vram_mb: Some(vram_mb),
            arch: Some(arch.to_string()),
            unified_memory: false,
        }
    }

    fn find_check<'a>(report: &'a DoctorReport, name: &str) -> &'a DoctorCheck {
        report
            .checks
            .iter()
            .find(|c| c.name == name)
            .expect("expected check in report")
    }

    #[test]
    fn basalt_blackwell_warns_lora_non_blackwell_fails() {
        let mut cfg = HoneConfig::default();
        cfg.inference.backend = InferenceBackendKind::Basalt;
        cfg.training.backend = TrainerBackend::Mock;

        let blackwell = make_hw("linux", "x86_64", vec![nvidia_gpu(32_768, "sm_120")]);
        let report = run_doctor_with_profile(&cfg, &blackwell);
        let check = find_check(&report, "inference_compat");
        assert_eq!(check.severity, CheckSeverity::Warn);
        assert!(check.message.contains("LoraCapability::None"));

        let ampere = make_hw("linux", "x86_64", vec![nvidia_gpu(24_576, "sm_86")]);
        let report = run_doctor_with_profile(&cfg, &ampere);
        assert_eq!(
            find_check(&report, "inference_compat").severity,
            CheckSeverity::Fail
        );
    }

    #[test]
    fn halogen_strix_halo_ok_cpu_fails() {
        let mut cfg = HoneConfig::default();
        cfg.inference.backend = InferenceBackendKind::Halogen;
        cfg.training.backend = TrainerBackend::Mock;

        let strix = make_hw("linux", "x86_64", vec![amd_gpu(65_536, "gfx1151")]);
        let report = run_doctor_with_profile(&cfg, &strix);
        assert_eq!(
            find_check(&report, "inference_compat").severity,
            CheckSeverity::Ok
        );

        let cpu = make_hw("linux", "x86_64", vec![]);
        let report = run_doctor_with_profile(&cfg, &cpu);
        assert_eq!(
            find_check(&report, "inference_compat").severity,
            CheckSeverity::Fail
        );
    }

    #[test]
    fn mlx_apple_silicon_ok_linux_fails() {
        let mut cfg = HoneConfig::default();
        cfg.inference.backend = InferenceBackendKind::Mlx;
        cfg.training.backend = TrainerBackend::MlxLmLora;

        let mac = make_hw("macos", "aarch64", vec![]);
        let report = run_doctor_with_profile(&cfg, &mac);
        assert_eq!(
            find_check(&report, "inference_compat").severity,
            CheckSeverity::Ok
        );
        assert_eq!(
            find_check(&report, "trainer_compat").severity,
            CheckSeverity::Ok
        );

        let linux = make_hw("linux", "x86_64", vec![]);
        let report = run_doctor_with_profile(&cfg, &linux);
        assert_eq!(
            find_check(&report, "inference_compat").severity,
            CheckSeverity::Fail
        );
        assert_eq!(
            find_check(&report, "trainer_compat").severity,
            CheckSeverity::Fail
        );
    }

    #[test]
    fn verl_vram_and_algorithm_thresholds() {
        let mut cfg = HoneConfig::default();
        cfg.inference.backend = InferenceBackendKind::Mock;
        cfg.training.backend = TrainerBackend::Verl;
        cfg.training.algorithm = TrainerAlgorithm::Grpo;

        let gpu_12g = make_hw("linux", "x86_64", vec![nvidia_gpu(12_288, "sm_89")]);
        assert_eq!(
            find_check(&run_doctor_with_profile(&cfg, &gpu_12g), "trainer_compat").severity,
            CheckSeverity::Fail
        );

        let gpu_20g = make_hw("linux", "x86_64", vec![nvidia_gpu(20_480, "sm_89")]);
        assert_eq!(
            find_check(&run_doctor_with_profile(&cfg, &gpu_20g), "trainer_compat").severity,
            CheckSeverity::Warn
        );

        let gpu_32g = make_hw("linux", "x86_64", vec![nvidia_gpu(32_768, "sm_120")]);
        assert_eq!(
            find_check(&run_doctor_with_profile(&cfg, &gpu_32g), "trainer_compat").severity,
            CheckSeverity::Ok
        );

        cfg.training.algorithm = TrainerAlgorithm::Rft;
        assert_eq!(
            find_check(&run_doctor_with_profile(&cfg, &gpu_32g), "trainer_compat").severity,
            CheckSeverity::Fail
        );
    }

    #[test]
    fn lorasmith_algorithm_checks() {
        let mut cfg = HoneConfig::default();
        cfg.inference.backend = InferenceBackendKind::Mock;
        cfg.training.backend = TrainerBackend::Lorasmith;
        let hw = make_hw("linux", "x86_64", vec![]);

        cfg.training.algorithm = TrainerAlgorithm::Dpo;
        assert_eq!(
            find_check(&run_doctor_with_profile(&cfg, &hw), "trainer_compat").severity,
            CheckSeverity::Fail
        );

        cfg.training.algorithm = TrainerAlgorithm::Rft;
        assert_eq!(
            find_check(&run_doctor_with_profile(&cfg, &hw), "trainer_compat").severity,
            CheckSeverity::Ok
        );
    }

    #[test]
    fn api_alias_reports_endpoint_check_and_missing_key_warning() {
        let yaml = r#"
project: api-demo
model:
  name: Qwen/Qwen2.5-7B-Instruct
inference:
  backend: API
  base_url: https://api.example.com/v1
  model: qwen/qwen-2.5-7b-instruct
training:
  backend: mock
"#;
        let mut cfg =
            HoneConfig::from_str_with_format(yaml, crate::config::ConfigFormat::Yaml).unwrap();
        let hw = make_hw("linux", "x86_64", vec![]);

        let report = run_doctor_with_profile(&cfg, &hw);
        assert_eq!(
            report.resolved_inference,
            InferenceBackendKind::OpenaiCompat
        );
        assert_eq!(
            find_check(&report, "inference_compat").severity,
            CheckSeverity::Warn
        );
        let endpoint = find_check(&report, "api_endpoint");
        assert_eq!(endpoint.severity, CheckSeverity::Ok);
        assert!(endpoint.message.contains("https://api.example.com/v1"));
        assert!(endpoint.message.contains("qwen/qwen-2.5-7b-instruct"));
        let tiering = find_check(&report, "memory_tiering");
        assert_eq!(tiering.severity, CheckSeverity::Ok);
        assert!(tiering.message.contains("skipped"));

        cfg.inference.api_key_env = Some("HONE_DEFINITELY_UNSET_API_KEY_12345".to_string());
        let report_missing_key = run_doctor_with_profile(&cfg, &hw);
        assert_eq!(
            find_check(&report_missing_key, "api_endpoint").severity,
            CheckSeverity::Warn
        );

        cfg.inference.api_key_env = Some("   ".to_string());
        let report_empty_key = run_doctor_with_profile(&cfg, &hw);
        assert_eq!(
            find_check(&report_empty_key, "api_endpoint").severity,
            CheckSeverity::Warn
        );
    }

    #[test]
    fn llama_context_per_slot_warns_and_passes_in_doctor() {
        let mut cfg = HoneConfig::default();
        cfg.inference.backend = InferenceBackendKind::LlamaCpp;
        cfg.training.backend = TrainerBackend::Mock;
        cfg.model.context_length = 4096;
        cfg.inference.managed.extra_args = vec!["--parallel".to_string(), "4".to_string()];
        let hw = make_hw("linux", "x86_64", vec![]);

        let warn_report = run_doctor_with_profile(&cfg, &hw);
        let warn_check = find_check(&warn_report, "llama_context_per_slot");
        assert_eq!(warn_check.severity, CheckSeverity::Warn);
        assert!(warn_check.message.contains("1024 tokens/slot"));
        assert!(warn_check
            .hint
            .as_deref()
            .is_some_and(|h| h.contains("--kv-unified")));

        cfg.model.context_length = 12288;
        let ok_report = run_doctor_with_profile(&cfg, &hw);
        let ok_check = find_check(&ok_report, "llama_context_per_slot");
        assert_eq!(ok_check.severity, CheckSeverity::Ok);
        assert!(ok_check.message.contains("3072 tokens/slot"));

        cfg.model.context_length = 4096;
        cfg.inference
            .managed
            .extra_args
            .push("--kv-unified".to_string());
        let kvu_report = run_doctor_with_profile(&cfg, &hw);
        assert_eq!(
            find_check(&kvu_report, "llama_context_per_slot").severity,
            CheckSeverity::Ok
        );
    }
}
