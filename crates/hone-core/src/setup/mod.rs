pub mod runtime;

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

use crate::config::{HoneConfig, InferenceBackendKind, TrainerBackend};
use crate::hardware::HardwareProfile;

pub use runtime::{find_on_path, RuntimeManager};

const DEFAULT_HALOGEN_IMAGE: &str = "ghcr.io/peonist-ai/halogen-flash-server:latest";

/// A single declarative action required to provision a toolchain or model artifact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SetupStep {
    pub id: String,
    pub description: String,
    pub program: String,
    pub args: Vec<String>,
    pub already_satisfied: bool,
    pub manual_note: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub marker_path: Option<PathBuf>,
}

/// Complete setup plan resolved from config and probed hardware.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SetupPlan {
    pub resolved_inference: InferenceBackendKind,
    pub resolved_trainer: TrainerBackend,
    pub steps: Vec<SetupStep>,
}

/// Builds a declarative setup plan for the configured or hardware-recommended backends.
pub fn build_setup_plan(cfg: &HoneConfig, hw: &HardwareProfile) -> SetupPlan {
    let resolved_inference = match cfg.inference.backend {
        InferenceBackendKind::Auto => hw.recommend_inference_backend(),
        explicit => explicit,
    };
    let resolved_trainer = match cfg.training.backend {
        TrainerBackend::Auto => hw.recommend_trainer_backend(),
        explicit => explicit,
    };

    let rt = RuntimeManager::new(&cfg.work_dir);
    let mut steps = Vec::new();
    push_trainer_steps(&mut steps, &rt, resolved_trainer);
    push_inference_steps(&mut steps, &rt, cfg, resolved_inference);
    push_model_download_step(&mut steps, &rt, cfg, resolved_inference, resolved_trainer);

    SetupPlan {
        resolved_inference,
        resolved_trainer,
        steps,
    }
}

/// Executes or dry-runs a `SetupPlan`, returning one status line per step.
pub fn execute_setup_plan(plan: &SetupPlan, dry_run: bool) -> Result<Vec<String>> {
    let mut logs = Vec::with_capacity(plan.steps.len());

    for step in &plan.steps {
        if step.already_satisfied {
            logs.push(format!("[ok] {}: already satisfied", step.id));
            continue;
        }
        if let Some(note) = &step.manual_note {
            logs.push(format!("[manual] {}: {note}", step.id));
            continue;
        }
        if dry_run {
            let cmd = format_command(&step.program, &step.args);
            logs.push(format!("[dry-run] {}: {cmd}", step.id));
            continue;
        }

        let status = Command::new(&step.program)
            .args(&step.args)
            .status()
            .with_context(|| {
                format!(
                    "failed to spawn setup step '{}' ({})",
                    step.id,
                    format_command(&step.program, &step.args)
                )
            })?;
        if !status.success() {
            bail!(
                "setup step '{}' failed with status {}: {}",
                step.id,
                status,
                format_command(&step.program, &step.args)
            );
        }
        if let Some(marker) = &step.marker_path {
            if let Some(parent) = marker.parent() {
                fs::create_dir_all(parent).with_context(|| {
                    format!("failed to create marker directory {}", parent.display())
                })?;
            }
            fs::write(marker, b"installed\n")
                .with_context(|| format!("failed to write install marker {}", marker.display()))?;
        }
        logs.push(format!("[done] {}: {}", step.id, step.description));
    }

    Ok(logs)
}

fn push_uv_venv_steps(
    steps: &mut Vec<SetupStep>,
    rt: &RuntimeManager,
    id_prefix: &str,
    venv_name: &str,
    packages: &[&str],
    tool_ready: bool,
) {
    let venv_ready = rt.venv_python(venv_name).is_file();
    let install_ready = tool_ready && rt.is_venv_installed(venv_name);
    steps.push(SetupStep {
        id: format!("{id_prefix}-venv"),
        description: format!("Create uv virtual environment '{venv_name}'"),
        program: "uv".into(),
        args: rt.uv_create_venv_args(venv_name),
        already_satisfied: venv_ready,
        manual_note: None,
        marker_path: None,
    });
    steps.push(SetupStep {
        id: format!("{id_prefix}-install"),
        description: format!("Install {} into '{venv_name}' venv", packages.join(", ")),
        program: "uv".into(),
        args: rt.uv_pip_install_args(venv_name, packages),
        already_satisfied: install_ready,
        manual_note: None,
        marker_path: Some(rt.venv_marker(venv_name)),
    });
}

fn push_cargo_install_step(
    steps: &mut Vec<SetupStep>,
    rt: &RuntimeManager,
    id: &str,
    crate_name: &str,
    bin_name: &str,
) {
    let satisfied = rt.native_bin(bin_name).is_file() || find_on_path(bin_name).is_some();
    let root = rt.work_dir().to_string_lossy().into_owned();
    steps.push(SetupStep {
        id: id.into(),
        description: format!("Install {crate_name} via cargo"),
        program: "cargo".into(),
        args: ["install", "--locked", crate_name, "--root", &root]
            .into_iter()
            .map(String::from)
            .collect(),
        already_satisfied: satisfied,
        manual_note: None,
        marker_path: None,
    });
}

fn push_manual_bin_step(
    steps: &mut Vec<SetupStep>,
    rt: &RuntimeManager,
    id: &str,
    bin_name: &str,
    description: &str,
    manual_note: String,
) {
    let satisfied = rt.native_bin(bin_name).is_file() || find_on_path(bin_name).is_some();
    steps.push(SetupStep {
        id: id.into(),
        description: description.into(),
        program: bin_name.into(),
        args: Vec::new(),
        already_satisfied: satisfied,
        manual_note: Some(manual_note),
        marker_path: None,
    });
}

fn push_trainer_steps(steps: &mut Vec<SetupStep>, rt: &RuntimeManager, trainer: TrainerBackend) {
    match trainer {
        TrainerBackend::Soup => {
            let ok = rt.venv_tool("soup", "soup").is_file();
            push_uv_venv_steps(steps, rt, "trainer-soup", "soup", &["soup-cli[train]"], ok);
        }
        TrainerBackend::Unsloth => {
            let ok = rt.venv_python("unsloth").is_file();
            let pkgs = [
                "unsloth",
                "trl",
                "datasets",
                "peft",
                "accelerate",
                "bitsandbytes",
            ];
            push_uv_venv_steps(steps, rt, "trainer-unsloth", "unsloth", &pkgs, ok);
        }
        TrainerBackend::Lorasmith => {
            push_cargo_install_step(steps, rt, "trainer-lorasmith", "lorasmith", "lorasmith");
        }
        TrainerBackend::MlxLmLora => {
            let ok = rt.venv_python("mlx_lm_lora").is_file();
            push_uv_venv_steps(
                steps,
                rt,
                "trainer-mlx-lm-lora",
                "mlx_lm_lora",
                &["mlx-lm-lora"],
                ok,
            );
        }
        TrainerBackend::Oumi => {
            let ok = rt.venv_tool("oumi", "oumi").is_file();
            push_uv_venv_steps(steps, rt, "trainer-oumi", "oumi", &["oumi[gpu]"], ok);
        }
        TrainerBackend::Verl => {
            let ok = rt.venv_python("verl").is_file();
            push_uv_venv_steps(steps, rt, "trainer-verl", "verl", &["verl[vllm]"], ok);
        }
        TrainerBackend::Mock | TrainerBackend::External | TrainerBackend::Auto => {}
    }
}

fn push_inference_steps(
    steps: &mut Vec<SetupStep>,
    rt: &RuntimeManager,
    cfg: &HoneConfig,
    inference: InferenceBackendKind,
) {
    match inference {
        InferenceBackendKind::LlamaCpp => {
            let dest = rt.native_bin("llama-server");
            let note = format!(
                "Build llama.cpp (`cmake -B build && cmake --build build --target llama-server`) and copy `llama-server` to {} (or install via system package manager)",
                dest.display()
            );
            push_manual_bin_step(
                steps,
                rt,
                "inference-llama-cpp",
                "llama-server",
                "Install llama-server binary",
                note,
            );
        }
        InferenceBackendKind::Strata => {
            push_cargo_install_step(
                steps,
                rt,
                "inference-strata",
                "rustingstrata",
                "rustingstrata",
            );
        }
        InferenceBackendKind::Avalon => {
            let dest = rt.native_bin("avalon-server");
            let note = format!(
                "Build `avalon-server` and copy binary to {}",
                dest.display()
            );
            push_manual_bin_step(
                steps,
                rt,
                "inference-avalon",
                "avalon-server",
                "Install avalon-server binary",
                note,
            );
        }
        InferenceBackendKind::ExllamaV3 => {
            let dest = rt.native_bin("tabbyapi");
            let custom_ready = cfg
                .inference
                .managed
                .binary
                .as_ref()
                .is_some_and(|p| p.is_file());
            let venv_ready = rt.venv_tool("exllamav3", "tabbyapi").is_file();
            let satisfied =
                custom_ready || venv_ready || dest.is_file() || find_on_path("tabbyapi").is_some();
            let note = format!(
                "Install `theroyallab/tabbyAPI` with `exllamav3` (`git clone https://github.com/theroyallab/tabbyAPI && cd tabbyAPI && uv sync` plus `exllamav3`), then place an executable `tabbyapi` launcher at {} (or on PATH / `inference.managed.binary`)",
                dest.display()
            );
            steps.push(SetupStep {
                id: "inference-exllamav3".into(),
                description: "Install theroyallab/tabbyAPI + exllamav3".into(),
                program: "tabbyapi".into(),
                args: Vec::new(),
                already_satisfied: satisfied,
                manual_note: Some(note),
                marker_path: None,
            });
        }
        InferenceBackendKind::Basalt => {
            let dest = rt.native_bin("basalt");
            let note = format!("Install Blackwell `basalt` binary into {}", dest.display());
            push_manual_bin_step(
                steps,
                rt,
                "inference-basalt",
                "basalt",
                "Install Blackwell basalt binary",
                note,
            );
        }
        InferenceBackendKind::Halogen => {
            let runtime_bin = cfg
                .inference
                .managed
                .binary
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_else(|| {
                    if find_on_path("podman").is_some() {
                        "podman".into()
                    } else if find_on_path("docker").is_some() {
                        "docker".into()
                    } else {
                        "podman".into()
                    }
                });
            let image = cfg
                .inference
                .managed
                .container_image
                .as_deref()
                .unwrap_or(DEFAULT_HALOGEN_IMAGE)
                .to_string();
            steps.push(SetupStep {
                id: "inference-halogen".into(),
                description: format!("Pull Halogen container image {image}"),
                program: runtime_bin,
                args: vec!["pull".into(), image],
                already_satisfied: false,
                manual_note: None,
                marker_path: None,
            });
        }
        InferenceBackendKind::Mlx => {
            let ok = rt.venv_python("mlx").is_file();
            push_uv_venv_steps(steps, rt, "inference-mlx", "mlx", &["mlx-lm"], ok);
        }
        InferenceBackendKind::Ollama => {
            let manual_note = find_on_path("ollama").is_none().then(|| {
                format!(
                    "Install Ollama first, then run `ollama pull {}`",
                    cfg.model.name
                )
            });
            steps.push(SetupStep {
                id: "inference-ollama".into(),
                description: format!("Pull Ollama model {}", cfg.model.name),
                program: "ollama".into(),
                args: vec!["pull".into(), cfg.model.name.clone()],
                already_satisfied: false,
                manual_note,
                marker_path: None,
            });
        }
        InferenceBackendKind::Mock
        | InferenceBackendKind::OpenaiCompat
        | InferenceBackendKind::Auto => {}
    }
}

fn push_model_download_step(
    steps: &mut Vec<SetupStep>,
    rt: &RuntimeManager,
    cfg: &HoneConfig,
    inference: InferenceBackendKind,
    trainer: TrainerBackend,
) {
    let needs_hf = inference != InferenceBackendKind::Mock
        && trainer != TrainerBackend::Mock
        && inference != InferenceBackendKind::Ollama;
    let missing_ckpt = cfg
        .model
        .checkpoint_path
        .as_ref()
        .is_none_or(|p| !p.exists());
    if !(needs_hf && missing_ckpt && cfg.model.name.contains('/')) {
        return;
    }

    let local_dir = rt
        .work_dir()
        .join("models")
        .join(sanitize_model_name(&cfg.model.name));
    let local_str = local_dir.to_string_lossy().into_owned();
    steps.push(SetupStep {
        id: "model-download".into(),
        description: format!("Download {} from Hugging Face", cfg.model.name),
        program: "uvx".into(),
        args: [
            "--from",
            "huggingface_hub",
            "hf",
            "download",
            &cfg.model.name,
            "--local-dir",
            &local_str,
        ]
        .into_iter()
        .map(String::from)
        .collect(),
        already_satisfied: local_dir.exists(),
        manual_note: None,
        marker_path: None,
    });
}

fn sanitize_model_name(name: &str) -> String {
    name.trim().replace(['/', '\\'], "--").replace("..", "_")
}

fn format_command(program: &str, args: &[String]) -> String {
    if args.is_empty() {
        program.into()
    } else {
        format!("{program} {}", args.join(" "))
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::Path;

    use tempfile::tempdir;

    use super::*;

    fn test_hw() -> HardwareProfile {
        HardwareProfile::from_components("linux", "x86_64", 8, 32_768, 16_384, vec![], false)
    }

    fn test_cfg(work_dir: &Path) -> HoneConfig {
        let mut cfg = HoneConfig {
            work_dir: work_dir.to_path_buf(),
            ..Default::default()
        };
        cfg.inference.backend = InferenceBackendKind::Mock;
        cfg.training.backend = TrainerBackend::Mock;
        cfg
    }

    fn touch(path: &Path) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(path, b"bin").unwrap();
    }

    #[test]
    fn mock_backends_produce_zero_steps() {
        let dir = tempdir().unwrap();
        let plan = build_setup_plan(&test_cfg(dir.path()), &test_hw());
        assert_eq!(plan.resolved_inference, InferenceBackendKind::Mock);
        assert_eq!(plan.resolved_trainer, TrainerBackend::Mock);
        assert!(plan.steps.is_empty());
    }

    #[test]
    fn all_six_real_trainers_emit_expected_packages() {
        let dir = tempdir().unwrap();
        let hw = test_hw();
        let cases = [
            (TrainerBackend::Soup, "uv", "soup-cli[train]"),
            (TrainerBackend::Unsloth, "uv", "unsloth"),
            (TrainerBackend::Lorasmith, "cargo", "lorasmith"),
            (TrainerBackend::MlxLmLora, "uv", "mlx-lm-lora"),
            (TrainerBackend::Oumi, "uv", "oumi[gpu]"),
            (TrainerBackend::Verl, "uv", "verl[vllm]"),
        ];
        for (backend, prog, pkg) in cases {
            let mut cfg = test_cfg(dir.path());
            cfg.training.backend = backend;
            let plan = build_setup_plan(&cfg, &hw);
            assert_eq!(plan.resolved_trainer, backend);
            assert!(plan
                .steps
                .iter()
                .any(|s| s.program == prog && s.args.iter().any(|a| a == pkg)));
        }
    }

    #[test]
    fn engine_plans_emit_expected_targets() {
        let dir = tempdir().unwrap();
        let hw = test_hw();
        let cases = [
            (InferenceBackendKind::Strata, "cargo", "rustingstrata"),
            (
                InferenceBackendKind::Halogen,
                "podman",
                DEFAULT_HALOGEN_IMAGE,
            ),
            (InferenceBackendKind::Mlx, "uv", "mlx-lm"),
        ];
        for (backend, prog, arg) in cases {
            let mut cfg = test_cfg(dir.path());
            cfg.inference.backend = backend;
            if backend == InferenceBackendKind::Halogen {
                cfg.inference.managed.binary = Some("podman".into());
            }
            let plan = build_setup_plan(&cfg, &hw);
            assert_eq!(plan.resolved_inference, backend);
            assert!(plan
                .steps
                .iter()
                .any(|s| s.program == prog && s.args.iter().any(|a| a == arg)));
        }

        let mut exl_cfg = test_cfg(dir.path());
        exl_cfg.inference.backend = InferenceBackendKind::ExllamaV3;
        let exl_plan = build_setup_plan(&exl_cfg, &hw);
        assert_eq!(exl_plan.steps.len(), 1);
        let exl_step = &exl_plan.steps[0];
        assert_eq!(exl_step.id, "inference-exllamav3");
        assert!(exl_step.program != "uv");
        let note = exl_step.manual_note.as_deref().unwrap();
        assert!(note.contains("theroyallab/tabbyAPI"));
        assert!(note.contains("exllamav3"));
    }

    #[test]
    fn dry_run_reports_ok_and_plans_hf_download() {
        let dir = tempdir().unwrap();
        let work_dir = dir.path().join(".hone");
        let rt = RuntimeManager::new(&work_dir);
        touch(&rt.venv_python("soup"));
        touch(&rt.venv_tool("soup", "soup"));
        touch(&rt.native_bin("llama-server"));

        let mut cfg = test_cfg(&work_dir);
        cfg.inference.backend = InferenceBackendKind::LlamaCpp;
        cfg.training.backend = TrainerBackend::Soup;
        cfg.model.name = "org/model".into();

        // Without the `.installed` marker, an interrupted uv install is not marked satisfied.
        let partial_plan = build_setup_plan(&cfg, &test_hw());
        assert_eq!(partial_plan.steps.len(), 4);
        assert!(partial_plan.steps[0].already_satisfied);
        assert!(!partial_plan.steps[1].already_satisfied);

        touch(&rt.venv_marker("soup"));
        let plan = build_setup_plan(&cfg, &test_hw());
        assert_eq!(plan.steps.len(), 4);
        assert!(plan.steps[0].already_satisfied && plan.steps[1].already_satisfied);
        assert!(plan.steps[2].already_satisfied && !plan.steps[3].already_satisfied);
        assert_eq!(plan.steps[3].program, "uvx");

        let logs = execute_setup_plan(&plan, true).unwrap();
        assert_eq!(logs.len(), 4);
        assert!(logs[0].starts_with("[ok] ") && logs[1].starts_with("[ok] "));
        assert!(
            logs[2].starts_with("[ok] ") && logs[3].starts_with("[dry-run] model-download: uvx ")
        );
    }

    #[cfg(unix)]
    #[test]
    fn execute_setup_plan_writes_marker_only_after_success() {
        let dir = tempdir().unwrap();
        let marker = dir.path().join("venvs/demo/.installed");
        let plan = SetupPlan {
            resolved_inference: InferenceBackendKind::Mock,
            resolved_trainer: TrainerBackend::Mock,
            steps: vec![SetupStep {
                id: "demo-install".into(),
                description: "Run harmless true command".into(),
                program: "true".into(),
                args: Vec::new(),
                already_satisfied: false,
                manual_note: None,
                marker_path: Some(marker.clone()),
            }],
        };

        execute_setup_plan(&plan, true).unwrap();
        assert!(!marker.exists());

        let logs = execute_setup_plan(&plan, false).unwrap();
        assert_eq!(logs.len(), 1);
        assert!(logs[0].starts_with("[done] demo-install:"));
        assert!(marker.is_file());
    }
}
