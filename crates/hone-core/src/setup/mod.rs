pub mod provision;
pub mod runtime;

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

use crate::config::{HoneConfig, InferenceBackendKind, TrainerBackend};
use crate::hardware::{AcceleratorKind, HardwareProfile};

pub use provision::{ReleaseAssetKind, SetupAction};
pub use runtime::{find_on_path, RuntimeManager};

const DEFAULT_HALOGEN_IMAGE: &str = "ghcr.io/peonist-ai/halogen-flash-server:latest";
const LLAMA_CPP_REPO: &str = "ggml-org/llama.cpp";
const BASALT_REPO: &str = "jesdga95/basalt";
const AVALON_REPO_URL: &str = "https://github.com/freriadoc/Avalon.git";
const TABBY_API_REPO_URL: &str = "https://github.com/theroyallab/tabbyAPI.git";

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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<PathBuf>,
    #[serde(default)]
    pub action: SetupAction,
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
    push_inference_steps(&mut steps, &rt, cfg, hw, resolved_inference);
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
            let detail = match &step.action {
                SetupAction::Command => format_command(&step.program, &step.args),
                SetupAction::GithubRelease {
                    repo,
                    binary_name,
                    dest_dir,
                    os,
                    arch,
                    accelerator,
                    ..
                } => format!(
                    "download {repo} latest release ({os}/{arch}, {accelerator:?}) -> {}/{}",
                    dest_dir.display(),
                    binary_name
                ),
                SetupAction::CopyFirstExisting { candidates, dest } => format!(
                    "copy first existing [{}] -> {}",
                    candidates
                        .iter()
                        .map(|p| p.display().to_string())
                        .collect::<Vec<_>>()
                        .join(", "),
                    dest.display()
                ),
                SetupAction::WriteLauncher {
                    dest,
                    python_bin,
                    script_path,
                } => format!(
                    "write launcher {} -> {} {}",
                    dest.display(),
                    python_bin.display(),
                    script_path.display()
                ),
            };
            logs.push(format!("[dry-run] {}: {detail}", step.id));
            continue;
        }

        match &step.action {
            SetupAction::Command => {
                let mut cmd = Command::new(&step.program);
                cmd.args(&step.args);
                if let Some(cwd) = &step.cwd {
                    cmd.current_dir(cwd);
                }
                let status = cmd.status().with_context(|| {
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
            }
            SetupAction::GithubRelease {
                repo,
                binary_name,
                dest_dir,
                asset_kind,
                os,
                arch,
                accelerator,
            } => {
                provision::install_github_release(
                    repo,
                    binary_name,
                    dest_dir,
                    *asset_kind,
                    os,
                    arch,
                    *accelerator,
                )
                .with_context(|| format!("setup step '{}' failed", step.id))?;
            }
            SetupAction::CopyFirstExisting { candidates, dest } => {
                provision::copy_first_existing(candidates, dest)
                    .with_context(|| format!("setup step '{}' failed", step.id))?;
            }
            SetupAction::WriteLauncher {
                dest,
                python_bin,
                script_path,
            } => {
                provision::write_python_launcher(dest, python_bin, script_path)
                    .with_context(|| format!("setup step '{}' failed", step.id))?;
            }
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
        cwd: None,
        action: SetupAction::Command,
    });
    steps.push(SetupStep {
        id: format!("{id_prefix}-install"),
        description: format!("Install {} into '{venv_name}' venv", packages.join(", ")),
        program: "uv".into(),
        args: rt.uv_pip_install_args(venv_name, packages),
        already_satisfied: install_ready,
        manual_note: None,
        marker_path: Some(rt.venv_marker(venv_name)),
        cwd: None,
        action: SetupAction::Command,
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
        cwd: None,
        action: SetupAction::Command,
    });
}

fn push_github_release_step(
    steps: &mut Vec<SetupStep>,
    rt: &RuntimeManager,
    hw: &HardwareProfile,
    id: &str,
    repo: &str,
    bin_name: &str,
    asset_kind: ReleaseAssetKind,
) {
    let satisfied = rt.native_bin(bin_name).is_file() || find_on_path(bin_name).is_some();
    steps.push(SetupStep {
        id: id.into(),
        description: format!("Download {bin_name} from {repo} latest GitHub release"),
        program: "github-release".into(),
        args: vec![repo.into(), bin_name.into()],
        already_satisfied: satisfied,
        manual_note: None,
        marker_path: None,
        cwd: None,
        action: SetupAction::GithubRelease {
            repo: repo.into(),
            binary_name: bin_name.into(),
            dest_dir: rt.bin_dir(),
            asset_kind,
            os: hw.os.clone(),
            arch: hw.arch.clone(),
            accelerator: hw.accelerator,
        },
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
    hw: &HardwareProfile,
    inference: InferenceBackendKind,
) {
    match inference {
        InferenceBackendKind::LlamaCpp => {
            push_github_release_step(
                steps,
                rt,
                hw,
                "inference-llama-cpp",
                LLAMA_CPP_REPO,
                "llama-server",
                ReleaseAssetKind::LlamaCpp,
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
            let bin_ready = dest.is_file() || find_on_path("avalon-server").is_some();
            let src_dir = rt.src_dir("avalon");
            let cloned = src_dir.join(".git").exists();
            let src_str = src_dir.to_string_lossy().into_owned();
            let mut cmake_args = vec![
                "-B".into(),
                "build".into(),
                "-DCMAKE_BUILD_TYPE=Release".into(),
            ];
            match hw.accelerator {
                AcceleratorKind::Cuda => cmake_args.push("-DGGML_CUDA=ON".into()),
                AcceleratorKind::Rocm => cmake_args.push("-DGGML_HIP=ON".into()),
                AcceleratorKind::Vulkan => cmake_args.push("-DGGML_VULKAN=ON".into()),
                AcceleratorKind::Cpu | AcceleratorKind::Metal => {}
            }
            steps.push(SetupStep {
                id: "inference-avalon-clone".into(),
                description: "Clone freriadoc/Avalon into .hone/src/avalon".into(),
                program: "git".into(),
                args: ["clone", "--depth", "1", AVALON_REPO_URL, &src_str]
                    .into_iter()
                    .map(String::from)
                    .collect(),
                already_satisfied: bin_ready || cloned,
                manual_note: None,
                marker_path: None,
                cwd: None,
                action: SetupAction::Command,
            });
            steps.push(SetupStep {
                id: "inference-avalon-configure".into(),
                description: "Configure Avalon CMake build".into(),
                program: "cmake".into(),
                args: cmake_args,
                already_satisfied: bin_ready,
                manual_note: None,
                marker_path: None,
                cwd: Some(src_dir.clone()),
                action: SetupAction::Command,
            });
            steps.push(SetupStep {
                id: "inference-avalon-build".into(),
                description: "Build avalon llama-server target".into(),
                program: "cmake".into(),
                args: ["--build", "build", "--target", "llama-server", "-j"]
                    .into_iter()
                    .map(String::from)
                    .collect(),
                already_satisfied: bin_ready,
                manual_note: None,
                marker_path: None,
                cwd: Some(src_dir.clone()),
                action: SetupAction::Command,
            });
            let built_name = if cfg!(windows) {
                "llama-server.exe"
            } else {
                "llama-server"
            };
            steps.push(SetupStep {
                id: "inference-avalon-install".into(),
                description: format!("Copy built avalon-server to {}", dest.display()),
                program: "copy".into(),
                args: vec![dest.to_string_lossy().into_owned()],
                already_satisfied: bin_ready,
                manual_note: None,
                marker_path: None,
                cwd: None,
                action: SetupAction::CopyFirstExisting {
                    candidates: vec![
                        src_dir.join("build").join("bin").join(built_name),
                        src_dir.join("build").join(built_name),
                    ],
                    dest,
                },
            });
        }
        InferenceBackendKind::ExllamaV3 => {
            let dest = rt.native_bin("tabbyapi");
            let custom_ready = cfg
                .inference
                .managed
                .binary
                .as_ref()
                .is_some_and(|p| p.is_file());
            let venv_tool_ready = rt.venv_tool("exllamav3", "tabbyapi").is_file();
            let bin_ready = custom_ready
                || venv_tool_ready
                || dest.is_file()
                || find_on_path("tabbyapi").is_some();
            let src_dir = rt.src_dir("tabbyAPI");
            let src_str = src_dir.to_string_lossy().into_owned();
            let cloned = src_dir.join(".git").exists();
            let venv_ready = rt.venv_python("exllamav3").is_file();
            let install_ready = bin_ready && rt.is_venv_installed("exllamav3");
            let pkg_spec = match hw.accelerator {
                AcceleratorKind::Cuda => ".[cu12]",
                AcceleratorKind::Rocm => ".[rocm]",
                _ => ".",
            };
            steps.push(SetupStep {
                id: "inference-exllamav3-clone".into(),
                description: "Clone theroyallab/tabbyAPI into .hone/src/tabbyAPI".into(),
                program: "git".into(),
                args: ["clone", "--depth", "1", TABBY_API_REPO_URL, &src_str]
                    .into_iter()
                    .map(String::from)
                    .collect(),
                already_satisfied: bin_ready || cloned,
                manual_note: None,
                marker_path: None,
                cwd: None,
                action: SetupAction::Command,
            });
            steps.push(SetupStep {
                id: "inference-exllamav3-venv".into(),
                description: "Create uv virtual environment 'exllamav3'".into(),
                program: "uv".into(),
                args: rt.uv_create_venv_args("exllamav3"),
                already_satisfied: bin_ready || venv_ready,
                manual_note: None,
                marker_path: None,
                cwd: None,
                action: SetupAction::Command,
            });
            steps.push(SetupStep {
                id: "inference-exllamav3-install".into(),
                description: format!("Install tabbyAPI ({pkg_spec}) into 'exllamav3' venv"),
                program: "uv".into(),
                args: rt.uv_pip_install_args("exllamav3", &[pkg_spec]),
                already_satisfied: install_ready,
                manual_note: None,
                marker_path: Some(rt.venv_marker("exllamav3")),
                cwd: Some(src_dir.clone()),
                action: SetupAction::Command,
            });
            steps.push(SetupStep {
                id: "inference-exllamav3-launcher".into(),
                description: format!("Write tabbyapi launcher at {}", dest.display()),
                program: "write-launcher".into(),
                args: vec![dest.to_string_lossy().into_owned()],
                already_satisfied: bin_ready,
                manual_note: None,
                marker_path: None,
                cwd: None,
                action: SetupAction::WriteLauncher {
                    dest,
                    python_bin: rt.venv_python("exllamav3"),
                    script_path: src_dir.join("main.py"),
                },
            });
        }
        InferenceBackendKind::Basalt => {
            push_github_release_step(
                steps,
                rt,
                hw,
                "inference-basalt",
                BASALT_REPO,
                "basalt",
                ReleaseAssetKind::Basalt,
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
                cwd: None,
                action: SetupAction::Command,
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
                cwd: None,
                action: SetupAction::Command,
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
        cwd: None,
        action: SetupAction::Command,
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
        let ids: Vec<&str> = exl_plan.steps.iter().map(|s| s.id.as_str()).collect();
        assert_eq!(
            ids,
            vec![
                "inference-exllamav3-clone",
                "inference-exllamav3-venv",
                "inference-exllamav3-install",
                "inference-exllamav3-launcher",
            ]
        );
        assert!(exl_plan.steps.iter().all(|s| s.manual_note.is_none()));

        for (backend, expected_id) in [
            (InferenceBackendKind::LlamaCpp, "inference-llama-cpp"),
            (InferenceBackendKind::Basalt, "inference-basalt"),
            (InferenceBackendKind::Avalon, "inference-avalon-clone"),
        ] {
            let mut cfg = test_cfg(dir.path());
            cfg.inference.backend = backend;
            let plan = build_setup_plan(&cfg, &hw);
            assert!(plan.steps.iter().any(|s| s.id == expected_id));
            assert!(plan.steps.iter().all(|s| s.manual_note.is_none()));
        }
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
                cwd: None,
                action: SetupAction::Command,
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
