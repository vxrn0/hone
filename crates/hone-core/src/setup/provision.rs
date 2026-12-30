use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tempfile::tempdir;

use crate::hardware::AcceleratorKind;

const GITHUB_API_TIMEOUT: Duration = Duration::from_secs(60);
const GITHUB_CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
const GITHUB_DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(1800);
const DOWNLOAD_PROGRESS_STEP_BYTES: u64 = 50 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ReleaseAssetKind {
    #[default]
    LlamaCpp,
    Basalt,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SetupAction {
    #[default]
    Command,
    GithubRelease {
        repo: String,
        binary_name: String,
        dest_dir: PathBuf,
        #[serde(default)]
        asset_kind: ReleaseAssetKind,
        os: String,
        arch: String,
        accelerator: AcceleratorKind,
    },
    CopyFirstExisting {
        candidates: Vec<PathBuf>,
        dest: PathBuf,
    },
    WriteLauncher {
        dest: PathBuf,
        python_bin: PathBuf,
        script_path: PathBuf,
    },
}

#[derive(Debug, Clone, Deserialize)]
pub struct GithubAsset {
    pub name: String,
    pub browser_download_url: String,
    #[serde(default)]
    pub digest: Option<String>,
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

fn verify_reader_sha256<R: io::Read>(
    asset_name: &str,
    expected_digest: Option<&str>,
    reader: &mut R,
) -> Result<()> {
    let Some(expected) = expected_digest.and_then(|d| d.trim().strip_prefix("sha256:")) else {
        return Ok(());
    };
    let expected_lower = expected.trim().to_ascii_lowercase();
    if expected_lower.is_empty() {
        return Ok(());
    }
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 8192];
    loop {
        let n = reader
            .read(&mut buf)
            .with_context(|| format!("failed to hash downloaded asset {asset_name}"))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let actual_lower = hex_encode(&hasher.finalize());
    if actual_lower != expected_lower {
        bail!(
            "SHA-256 mismatch for downloaded asset '{asset_name}': expected {expected_lower}, got {actual_lower}"
        );
    }
    Ok(())
}

fn verify_file_sha256(asset_name: &str, expected_digest: Option<&str>, path: &Path) -> Result<()> {
    let mut file = fs::File::open(path).with_context(|| {
        format!(
            "failed to reopen {} for SHA-256 verification",
            path.display()
        )
    })?;
    verify_reader_sha256(asset_name, expected_digest, &mut file)
}

#[derive(Debug, Clone, Deserialize)]
struct GithubRelease {
    tag_name: String,
    #[serde(default)]
    draft: bool,
    #[serde(default)]
    assets: Vec<GithubAsset>,
}

fn fetch_github_json<T: serde::de::DeserializeOwned>(agent: &ureq::Agent, url: &str) -> Result<T> {
    let mut req = agent
        .get(url)
        .header("User-Agent", "hone-setup")
        .header("Accept", "application/vnd.github+json");
    if let Ok(token) = std::env::var("GITHUB_TOKEN").or_else(|_| std::env::var("GH_TOKEN")) {
        let trimmed = token.trim();
        if !trimmed.is_empty() {
            req = req.header("Authorization", &format!("Bearer {trimmed}"));
        }
    }

    let mut resp = req
        .call()
        .with_context(|| format!("failed to query GitHub release metadata at {url}"))?;
    resp.body_mut()
        .read_json()
        .with_context(|| format!("failed to parse GitHub release JSON from {url}"))
}

fn select_release_and_asset<'a>(
    releases: &'a [GithubRelease],
    kind: ReleaseAssetKind,
    os: &str,
    arch: &str,
    accelerator: AcceleratorKind,
) -> Option<(&'a GithubRelease, &'a GithubAsset)> {
    for release in releases {
        if release.draft {
            continue;
        }
        if let Some(asset) = select_release_asset(&release.assets, kind, os, arch, accelerator) {
            return Some((release, asset));
        }
    }
    None
}

/// Selects a companion runtime library archive (such as llama.cpp's `cudart-llama-*` bundle)
/// required by a matched primary release archive.
pub fn select_companion_runtime_asset<'a>(
    assets: &'a [GithubAsset],
    primary: &GithubAsset,
    kind: ReleaseAssetKind,
) -> Option<&'a GithubAsset> {
    if kind != ReleaseAssetKind::LlamaCpp {
        return None;
    }
    let primary_lower = primary.name.to_ascii_lowercase();
    if !primary_lower.contains("cuda") {
        return None;
    }
    let idx = primary_lower.find("-bin-")?;
    let suffix = &primary_lower[idx..];
    assets.iter().find(|asset| {
        let lower = asset.name.to_ascii_lowercase();
        lower.contains("cudart") && lower.ends_with(suffix)
    })
}

fn copy_with_progress<R: io::Read, W: io::Write, F: FnMut(u64)>(
    reader: &mut R,
    writer: &mut W,
    step_bytes: u64,
    mut on_progress: F,
) -> io::Result<u64> {
    let mut buf = [0u8; 64 * 1024];
    let mut total = 0u64;
    let mut next_report = step_bytes;
    loop {
        let read = match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        };
        writer.write_all(&buf[..read])?;
        total = total.saturating_add(read as u64);
        if step_bytes > 0 {
            while total >= next_report {
                on_progress(next_report);
                next_report = next_report.saturating_add(step_bytes);
            }
        }
    }
    Ok(total)
}

fn download_and_verify_asset(
    agent: &ureq::Agent,
    asset: &GithubAsset,
    dest_path: &Path,
) -> Result<()> {
    let mut dl_resp = agent
        .get(&asset.browser_download_url)
        .header("User-Agent", "hone-setup")
        .call()
        .with_context(|| format!("failed to download {}", asset.browser_download_url))?;
    let mut archive_file = fs::File::create(dest_path)
        .with_context(|| format!("failed to create {}", dest_path.display()))?;
    let total = copy_with_progress(
        &mut dl_resp.body_mut().as_reader(),
        &mut archive_file,
        DOWNLOAD_PROGRESS_STEP_BYTES,
        |bytes| {
            eprintln!(
                "  downloading {}: {} MB...",
                asset.name,
                bytes / (1024 * 1024)
            );
        },
    )
    .with_context(|| format!("failed to write downloaded archive {}", asset.name))?;
    if total >= DOWNLOAD_PROGRESS_STEP_BYTES {
        eprintln!("  downloaded {} ({} MB)", asset.name, total / (1024 * 1024));
    }
    drop(archive_file);
    verify_file_sha256(&asset.name, asset.digest.as_deref(), dest_path)
}

/// Selects the best matching prebuilt archive asset from a GitHub release.
pub fn select_release_asset<'a>(
    assets: &'a [GithubAsset],
    kind: ReleaseAssetKind,
    os: &str,
    arch: &str,
    accelerator: AcceleratorKind,
) -> Option<&'a GithubAsset> {
    let os_l = os.to_ascii_lowercase();
    let arch_l = arch.to_ascii_lowercase();
    let is_x64 = matches!(arch_l.as_str(), "x86_64" | "amd64" | "x64");
    let is_arm64 = matches!(arch_l.as_str(), "aarch64" | "arm64");

    match kind {
        ReleaseAssetKind::LlamaCpp => {
            select_llama_cpp_asset(assets, &os_l, is_x64, is_arm64, accelerator)
        }
        ReleaseAssetKind::Basalt => select_basalt_asset(assets, &os_l, is_x64, is_arm64),
    }
}

fn is_archive_name(lower: &str) -> bool {
    lower.ends_with(".tar.gz")
        || lower.ends_with(".tgz")
        || lower.ends_with(".tar.xz")
        || lower.ends_with(".zip")
}

fn select_llama_cpp_asset<'a>(
    assets: &'a [GithubAsset],
    os: &str,
    is_x64: bool,
    is_arm64: bool,
    accelerator: AcceleratorKind,
) -> Option<&'a GithubAsset> {
    let mut best: Option<(i32, &GithubAsset)> = None;

    for asset in assets {
        let lower = asset.name.to_ascii_lowercase();
        if !lower.contains("-bin-") || !is_archive_name(&lower) {
            continue;
        }
        if lower.contains("xcframework") || lower.contains("cudart") || lower.contains("opencl") {
            continue;
        }

        let arch_ok = if is_x64 {
            lower.contains("x64") || lower.contains("x86_64")
        } else if is_arm64 {
            lower.contains("arm64") || lower.contains("aarch64")
        } else {
            false
        };
        if !arch_ok {
            continue;
        }

        let os_ok = match os {
            "linux" => lower.contains("ubuntu") || lower.contains("linux"),
            "macos" => lower.contains("macos"),
            "windows" => lower.contains("win"),
            _ => false,
        };
        if !os_ok {
            continue;
        }

        let is_cuda = lower.contains("cuda");
        let is_cuda12 = lower.contains("cuda-12") || lower.contains("cu12");
        let is_vulkan = lower.contains("vulkan");
        let is_rocm = lower.contains("rocm") || lower.contains("hip");
        let is_cpu = !is_cuda
            && !is_vulkan
            && !is_rocm
            && !lower.contains("sycl")
            && !lower.contains("kompute");

        let score = if os == "macos" {
            if is_cpu {
                100
            } else {
                0
            }
        } else {
            match accelerator {
                AcceleratorKind::Cuda => {
                    if is_cuda12 {
                        100
                    } else if is_cuda {
                        90
                    } else if is_vulkan {
                        60
                    } else if is_cpu {
                        40
                    } else {
                        0
                    }
                }
                AcceleratorKind::Rocm => {
                    if is_rocm {
                        100
                    } else if is_vulkan {
                        80
                    } else if is_cpu {
                        40
                    } else {
                        0
                    }
                }
                AcceleratorKind::Vulkan => {
                    if is_vulkan {
                        100
                    } else if is_cpu {
                        40
                    } else {
                        0
                    }
                }
                AcceleratorKind::Cpu | AcceleratorKind::Metal => {
                    if is_cpu {
                        100
                    } else {
                        0
                    }
                }
            }
        };

        if score == 0 {
            continue;
        }
        // Prefer .tar.gz on Unix and .zip on Windows when scores tie.
        let fmt_bonus = if os == "windows" {
            i32::from(lower.ends_with(".zip"))
        } else {
            i32::from(lower.ends_with(".tar.gz") || lower.ends_with(".tgz"))
        };
        let total = score + fmt_bonus;
        if best.is_none_or(|(prev, _)| total > prev) {
            best = Some((total, asset));
        }
    }

    best.map(|(_, asset)| asset)
}

fn select_basalt_asset<'a>(
    assets: &'a [GithubAsset],
    os: &str,
    is_x64: bool,
    is_arm64: bool,
) -> Option<&'a GithubAsset> {
    let mut best: Option<(i32, &GithubAsset)> = None;
    for asset in assets {
        let lower = asset.name.to_ascii_lowercase();
        if !is_archive_name(&lower) {
            continue;
        }
        let os_ok = match os {
            "linux" => lower.contains("linux") || lower.contains("ubuntu"),
            "windows" => lower.contains("win"),
            "macos" => lower.contains("macos") || lower.contains("darwin"),
            _ => false,
        };
        let arch_ok = if is_x64 {
            lower.contains("x64") || lower.contains("x86_64") || lower.contains("amd64")
        } else if is_arm64 {
            lower.contains("arm64") || lower.contains("aarch64")
        } else {
            false
        };
        if !os_ok || !arch_ok {
            continue;
        }
        let score = if lower.ends_with(".tar.gz") || lower.ends_with(".tgz") {
            10
        } else if lower.ends_with(".zip") {
            8
        } else {
            5
        };
        if best.is_none_or(|(prev, _)| score > prev) {
            best = Some((score, asset));
        }
    }
    best.map(|(_, asset)| asset)
}

/// Fetches the latest GitHub release archive matching `os`/`arch`/`accelerator` and installs
/// the target binary (plus sibling shared libraries) into `dest_dir`.
pub fn install_github_release(
    repo: &str,
    binary_name: &str,
    dest_dir: &Path,
    asset_kind: ReleaseAssetKind,
    os: &str,
    arch: &str,
    accelerator: AcceleratorKind,
) -> Result<PathBuf> {
    let api_agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(GITHUB_API_TIMEOUT))
        .build()
        .into();
    let download_agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_connect(Some(GITHUB_CONNECT_TIMEOUT))
        .timeout_recv_response(Some(GITHUB_API_TIMEOUT))
        .timeout_recv_body(Some(GITHUB_DOWNLOAD_TIMEOUT))
        .build()
        .into();

    let latest_url = format!("https://api.github.com/repos/{repo}/releases/latest");
    let mut tried_tags = Vec::new();
    let mut resolved: Option<(String, GithubAsset, Option<GithubAsset>)> = None;

    if let Ok(latest) = fetch_github_json::<GithubRelease>(&api_agent, &latest_url) {
        if !latest.draft {
            if let Some(asset) =
                select_release_asset(&latest.assets, asset_kind, os, arch, accelerator)
            {
                let companion =
                    select_companion_runtime_asset(&latest.assets, asset, asset_kind).cloned();
                resolved = Some((latest.tag_name.clone(), asset.clone(), companion));
            } else {
                tried_tags.push(latest.tag_name);
            }
        }
    }

    if resolved.is_none() {
        let list_url = format!("https://api.github.com/repos/{repo}/releases?per_page=10");
        let releases: Vec<GithubRelease> = fetch_github_json(&api_agent, &list_url)?;
        if let Some((release, asset)) =
            select_release_and_asset(&releases, asset_kind, os, arch, accelerator)
        {
            let companion =
                select_companion_runtime_asset(&release.assets, asset, asset_kind).cloned();
            resolved = Some((release.tag_name.clone(), asset.clone(), companion));
        } else {
            for r in &releases {
                if !r.draft && !tried_tags.contains(&r.tag_name) {
                    tried_tags.push(r.tag_name.clone());
                }
            }
        }
    }

    let (tag_name, asset, companion_asset) = resolved.ok_or_else(|| {
        let tags_desc = if tried_tags.is_empty() {
            "none".to_string()
        } else {
            tried_tags.join(", ")
        };
        anyhow::anyhow!(
            "no prebuilt {repo} release asset found for {os}/{arch} ({accelerator:?}) in releases [{tags_desc}]"
        )
    })?;

    // Stage all downloads, SHA-256 checks, and extractions in a temp dir before touching dest_dir,
    // so an interrupted companion download never leaves a broken binary that satisfies future checks.
    let tmp = tempdir().context("failed to create temporary directory for release download")?;
    let archive_path = tmp.path().join(&asset.name);
    download_and_verify_asset(&download_agent, &asset, &archive_path)?;

    let extract_dir = tmp.path().join("extracted");
    fs::create_dir_all(&extract_dir)
        .with_context(|| format!("failed to create {}", extract_dir.display()))?;
    extract_archive(&archive_path, &extract_dir)?;

    let found_bin = find_binary_recursive(&extract_dir, binary_name).ok_or_else(|| {
        anyhow::anyhow!(
            "archive '{}' from {repo} ({tag_name}) did not contain binary '{binary_name}'",
            asset.name,
        )
    })?;

    let companion_dir = if let Some(companion) = companion_asset {
        let companion_archive = tmp.path().join(&companion.name);
        download_and_verify_asset(&download_agent, &companion, &companion_archive)?;
        let dir = tmp.path().join("extracted_companion");
        fs::create_dir_all(&dir).with_context(|| format!("failed to create {}", dir.display()))?;
        extract_archive(&companion_archive, &dir)?;
        Some(dir)
    } else {
        None
    };

    fs::create_dir_all(dest_dir)
        .with_context(|| format!("failed to create destination dir {}", dest_dir.display()))?;

    // Copy sibling and companion shared libraries before installing the executable itself last.
    if let Some(bin_dir) = found_bin.parent() {
        copy_sibling_runtime_libs(bin_dir, dest_dir)?;
    }
    if let Some(dir) = companion_dir {
        copy_runtime_libs_recursive(&dir, dest_dir)?;
    }

    let dest_bin = dest_dir.join(exe_file_name(binary_name));
    copy_executable(&found_bin, &dest_bin)?;

    Ok(dest_bin)
}

pub fn copy_first_existing(candidates: &[PathBuf], dest: &Path) -> Result<()> {
    let source = candidates.iter().find(|p| p.is_file()).ok_or_else(|| {
        let tried: Vec<String> = candidates.iter().map(|p| p.display().to_string()).collect();
        anyhow::anyhow!(
            "none of the expected built binaries exist (tried: {})",
            tried.join(", ")
        )
    })?;
    copy_executable(source, dest)
}

pub fn write_python_launcher(dest: &Path, python_bin: &Path, script_path: &Path) -> Result<()> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create launcher dir {}", parent.display()))?;
    }

    #[cfg(windows)]
    let content = format!(
        "@echo off\r\n\"{}\" \"{}\" %*\r\n",
        python_bin.display(),
        script_path.display()
    );
    #[cfg(not(windows))]
    let content = format!(
        "#!/usr/bin/env sh\nexec {} {} \"$@\"\n",
        sh_quote(&python_bin.to_string_lossy()),
        sh_quote(&script_path.to_string_lossy())
    );

    fs::write(dest, content)
        .with_context(|| format!("failed to write launcher script {}", dest.display()))?;
    set_executable(dest)?;
    Ok(())
}

fn extract_archive(archive: &Path, dest_dir: &Path) -> Result<()> {
    let lower = archive
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();

    let status = if lower.ends_with(".zip") && cfg!(not(windows)) {
        Command::new("unzip")
            .args(["-q", "-o"])
            .arg(archive)
            .arg("-d")
            .arg(dest_dir)
            .status()
            .with_context(|| format!("failed to invoke unzip on {}", archive.display()))?
    } else {
        Command::new("tar")
            .arg("-xf")
            .arg(archive)
            .arg("-C")
            .arg(dest_dir)
            .status()
            .with_context(|| format!("failed to invoke tar on {}", archive.display()))?
    };

    if !status.success() {
        bail!(
            "failed to extract archive {} (exit status {status})",
            archive.display()
        );
    }
    Ok(())
}

fn find_binary_recursive(dir: &Path, binary_name: &str) -> Option<PathBuf> {
    let target = exe_file_name(binary_name);
    let entries = fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            if let Some(found) = find_binary_recursive(&path, binary_name) {
                return Some(found);
            }
        } else if path.is_file() {
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if name == target || name == binary_name {
                return Some(path);
            }
        }
    }
    None
}

fn is_runtime_lib(file_name: &str) -> bool {
    let lower = file_name.to_ascii_lowercase();
    lower.ends_with(".so")
        || lower.contains(".so.")
        || lower.ends_with(".dylib")
        || lower.ends_with(".dll")
        || lower.ends_with(".metal")
        || lower.ends_with(".metallib")
}

fn copy_runtime_lib_file(src: &Path, dest: &Path) -> Result<()> {
    let _ = fs::remove_file(dest);
    fs::copy(src, dest).with_context(|| {
        format!(
            "failed to copy runtime library {} to {}",
            src.display(),
            dest.display()
        )
    })?;
    Ok(())
}

fn copy_sibling_runtime_libs(src_dir: &Path, dest_dir: &Path) -> Result<()> {
    for entry in fs::read_dir(src_dir)
        .with_context(|| format!("failed to read extracted dir {}", src_dir.display()))?
    {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !is_runtime_lib(name) {
            continue;
        }
        copy_runtime_lib_file(&path, &dest_dir.join(name))?;
    }
    Ok(())
}

fn copy_runtime_libs_recursive(src_dir: &Path, dest_dir: &Path) -> Result<()> {
    for entry in fs::read_dir(src_dir)
        .with_context(|| format!("failed to read extracted dir {}", src_dir.display()))?
    {
        let entry = entry?;
        let path = entry.path();
        let file_type = entry
            .file_type()
            .with_context(|| format!("failed to stat {}", path.display()))?;
        if file_type.is_dir() {
            copy_runtime_libs_recursive(&path, dest_dir)?;
            continue;
        }
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !is_runtime_lib(name) {
            continue;
        }
        copy_runtime_lib_file(&path, &dest_dir.join(name))?;
    }
    Ok(())
}

fn copy_executable(src: &Path, dest: &Path) -> Result<()> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create directory {}", parent.display()))?;
    }
    fs::copy(src, dest)
        .with_context(|| format!("failed to copy {} to {}", src.display(), dest.display()))?;
    set_executable(dest)
}

fn set_executable(path: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = fs::metadata(path)
            .with_context(|| format!("failed to stat {}", path.display()))?
            .permissions();
        perms.set_mode(0o755);
        fs::set_permissions(path, perms)
            .with_context(|| format!("failed to chmod +x {}", path.display()))?;
    }
    let _ = path;
    Ok(())
}

fn exe_file_name(tool: &str) -> String {
    #[cfg(windows)]
    {
        if tool.to_ascii_lowercase().ends_with(".exe") {
            tool.to_string()
        } else {
            format!("{tool}.exe")
        }
    }
    #[cfg(not(windows))]
    {
        tool.to_string()
    }
}

#[cfg(not(windows))]
fn sh_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\\''"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn asset(name: &str) -> GithubAsset {
        GithubAsset {
            name: name.to_string(),
            browser_download_url: format!("https://example.invalid/{name}"),
            digest: None,
        }
    }

    #[test]
    fn selects_best_llama_cpp_asset_per_platform_and_accel() {
        let assets = vec![
            asset("llama-b5000-bin-ubuntu-x64.tar.gz"),
            asset("llama-b5000-bin-ubuntu-vulkan-x64.tar.gz"),
            asset("llama-b5000-bin-ubuntu-cuda-12.8-x64.tar.gz"),
            asset("cudart-llama-bin-ubuntu-cuda-12.8-x64.tar.gz"),
            asset("llama-b5000-bin-macos-arm64.tar.gz"),
            asset("llama-b5000-bin-win-cpu-x64.zip"),
            asset("llama-b5000-bin-win-cuda-12.4-x64.zip"),
        ];

        assert_eq!(
            select_release_asset(
                &assets,
                ReleaseAssetKind::LlamaCpp,
                "linux",
                "x86_64",
                AcceleratorKind::Cuda
            )
            .unwrap()
            .name,
            "llama-b5000-bin-ubuntu-cuda-12.8-x64.tar.gz"
        );
        assert_eq!(
            select_release_asset(
                &assets,
                ReleaseAssetKind::LlamaCpp,
                "linux",
                "x86_64",
                AcceleratorKind::Rocm
            )
            .unwrap()
            .name,
            "llama-b5000-bin-ubuntu-vulkan-x64.tar.gz"
        );
        assert_eq!(
            select_release_asset(
                &assets,
                ReleaseAssetKind::LlamaCpp,
                "linux",
                "x86_64",
                AcceleratorKind::Cpu
            )
            .unwrap()
            .name,
            "llama-b5000-bin-ubuntu-x64.tar.gz"
        );
        assert_eq!(
            select_release_asset(
                &assets,
                ReleaseAssetKind::LlamaCpp,
                "macos",
                "aarch64",
                AcceleratorKind::Metal
            )
            .unwrap()
            .name,
            "llama-b5000-bin-macos-arm64.tar.gz"
        );
        assert_eq!(
            select_release_asset(
                &assets,
                ReleaseAssetKind::LlamaCpp,
                "windows",
                "x86_64",
                AcceleratorKind::Cuda
            )
            .unwrap()
            .name,
            "llama-b5000-bin-win-cuda-12.4-x64.zip"
        );
    }

    #[test]
    fn selects_basalt_asset_and_skips_non_archives() {
        let assets = vec![
            asset("basalt-linux-x86_64.sha256"),
            asset("basalt-v0.5.0-linux-x64.tar.gz"),
            asset("basalt-v0.5.0-win-x64.zip"),
        ];
        assert_eq!(
            select_release_asset(
                &assets,
                ReleaseAssetKind::Basalt,
                "linux",
                "x86_64",
                AcceleratorKind::Cuda
            )
            .unwrap()
            .name,
            "basalt-v0.5.0-linux-x64.tar.gz"
        );
        assert!(select_release_asset(
            &assets,
            ReleaseAssetKind::Basalt,
            "macos",
            "aarch64",
            AcceleratorKind::Metal
        )
        .is_none());
    }

    #[test]
    fn write_launcher_and_copy_first_existing_work() {
        let dir = tempdir().unwrap();
        let src = dir.path().join("build/bin/llama-server");
        fs::create_dir_all(src.parent().unwrap()).unwrap();
        fs::write(&src, b"fake-bin").unwrap();

        let dest = dir.path().join("bin/avalon-server");
        copy_first_existing(&[dir.path().join("build/missing"), src.clone()], &dest).unwrap();
        assert_eq!(fs::read(&dest).unwrap(), b"fake-bin");

        let launcher = dir.path().join("bin/tabbyapi");
        write_python_launcher(
            &launcher,
            Path::new("/tmp/venv/bin/python"),
            Path::new("/tmp/tabbyAPI/main.py"),
        )
        .unwrap();
        let body = fs::read_to_string(&launcher).unwrap();
        assert!(body.contains("main.py"));
    }

    #[test]
    fn verify_reader_sha256_accepts_match_and_rejects_mismatch() {
        let data = b"hone-archive";
        let valid = format!("sha256:{}", hex_encode(&Sha256::digest(data)));
        assert!(verify_reader_sha256("a.tar.gz", None, &mut &data[..]).is_ok());
        assert!(verify_reader_sha256("a.tar.gz", Some("md5:abc"), &mut &data[..]).is_ok());
        assert!(verify_reader_sha256("a.tar.gz", Some(&valid), &mut &data[..]).is_ok());
        assert!(verify_reader_sha256(
            "a.tar.gz",
            Some("sha256:0000000000000000000000000000000000000000000000000000000000000000"),
            &mut &data[..]
        )
        .is_err());
    }

    #[test]
    fn select_release_and_asset_skips_draft_and_non_binary_latest() {
        let releases = vec![
            GithubRelease {
                tag_name: "v1.2.0".to_string(),
                draft: false,
                assets: vec![asset("nightly-tag.txt")],
            },
            GithubRelease {
                tag_name: "b13734".to_string(),
                draft: true,
                assets: vec![asset("llama-b13734-bin-ubuntu-cuda-12.8-x64.tar.gz")],
            },
            GithubRelease {
                tag_name: "b13733".to_string(),
                draft: false,
                assets: vec![
                    asset("llama-b13733-bin-ubuntu-cuda-12.8-x64.tar.gz"),
                    asset("llama-b13733-bin-ubuntu-x64.tar.gz"),
                ],
            },
        ];

        let (picked_release, picked_asset) = select_release_and_asset(
            &releases,
            ReleaseAssetKind::LlamaCpp,
            "linux",
            "x86_64",
            AcceleratorKind::Cuda,
        )
        .unwrap();
        assert_eq!(picked_release.tag_name, "b13733");
        assert_eq!(
            picked_asset.name,
            "llama-b13733-bin-ubuntu-cuda-12.8-x64.tar.gz"
        );
    }

    #[test]
    fn select_companion_runtime_asset_matches_linux_and_windows_cudart() {
        let assets = vec![
            asset("llama-b13733-bin-ubuntu-cuda-12.8-x64.tar.gz"),
            asset("cudart-llama-b13733-bin-ubuntu-cuda-12.8-x64.tar.gz"),
            asset("llama-b13733-bin-ubuntu-cuda-13.5-x64.tar.gz"),
            asset("cudart-llama-b13733-bin-ubuntu-cuda-13.5-x64.tar.gz"),
            asset("llama-b13733-bin-ubuntu-x64.tar.gz"),
            asset("llama-b13733-bin-win-cuda-12.4-x64.zip"),
            asset("cudart-llama-bin-win-cuda-12.4-x64.zip"),
        ];

        assert_eq!(
            select_companion_runtime_asset(&assets, &assets[0], ReleaseAssetKind::LlamaCpp)
                .unwrap()
                .name,
            "cudart-llama-b13733-bin-ubuntu-cuda-12.8-x64.tar.gz"
        );
        assert_eq!(
            select_companion_runtime_asset(&assets, &assets[2], ReleaseAssetKind::LlamaCpp)
                .unwrap()
                .name,
            "cudart-llama-b13733-bin-ubuntu-cuda-13.5-x64.tar.gz"
        );
        assert_eq!(
            select_companion_runtime_asset(&assets, &assets[5], ReleaseAssetKind::LlamaCpp)
                .unwrap()
                .name,
            "cudart-llama-bin-win-cuda-12.4-x64.zip"
        );
        assert!(
            select_companion_runtime_asset(&assets, &assets[4], ReleaseAssetKind::LlamaCpp)
                .is_none()
        );
        assert!(
            select_companion_runtime_asset(&assets, &assets[0], ReleaseAssetKind::Basalt).is_none()
        );
    }

    #[test]
    fn copy_with_progress_copies_exact_bytes_and_reports_steps() {
        let payload = vec![0x5Au8; 1024 * 1024 + 512];
        let mut reader = io::Cursor::new(payload.as_slice());
        let mut out = Vec::new();
        let mut reports = Vec::new();
        let copied = copy_with_progress(&mut reader, &mut out, 256 * 1024, |bytes| {
            reports.push(bytes);
        })
        .unwrap();
        assert_eq!(copied, payload.len() as u64);
        assert_eq!(out, payload);
        assert_eq!(
            reports,
            vec![256 * 1024, 512 * 1024, 768 * 1024, 1024 * 1024]
        );
    }
}
