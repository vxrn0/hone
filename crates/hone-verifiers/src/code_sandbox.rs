use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use hone_core::config::{CodeSandboxConfig, SandboxIsolation};
use hone_core::types::{Rollout, SandboxApplyMode, SandboxSpec, Task, VerifierOutcome};
use regex::Regex;
use tempfile::TempDir;

use crate::Verifier;

const MAX_PIPE_BYTES: usize = 256 * 1024;
const MAX_DETAIL_CHARS: usize = 400;

/// Executes code rollouts in an isolated temporary directory with anti-tampering and partial test scoring.
pub struct CodeSandboxVerifier {
    cfg: CodeSandboxConfig,
}

impl CodeSandboxVerifier {
    pub fn new(cfg: CodeSandboxConfig) -> Self {
        Self { cfg }
    }

    fn evaluate_inner(
        &self,
        task: &Task,
        rollout: &Rollout,
        spec: &SandboxSpec,
    ) -> Result<VerifierOutcome> {
        let tmp = TempDir::new().context("failed to create sandbox tempdir")?;
        let root = tmp.path();

        let mut protected = HashSet::new();
        for p in &spec.protected_paths {
            protected.insert(normalize_rel_path(p)?);
        }
        for p in spec.test_files.keys() {
            protected.insert(normalize_rel_path(p)?);
        }

        for (rel, content) in &spec.files {
            write_safe_file(root, rel, content)?;
        }
        for (rel, content) in &spec.test_files {
            write_safe_file(root, rel, content)?;
        }

        let edited = apply_rollout_edits(root, spec, &rollout.answer_text, &protected)?;
        if spec.require_complete_edits {
            for target in &task.constraints.required_edit_targets {
                let norm = normalize_rel_path(target)?;
                if protected.contains(&norm) {
                    bail!("required_edit_targets includes protected path '{norm}'");
                }
                if !edited.contains(&norm) {
                    bail!("missing required edit target '{norm}'");
                }
            }
        }

        let timeout = spec.timeout_secs.unwrap_or(self.cfg.default_timeout_secs);
        let deadline = Instant::now() + Duration::from_secs(timeout);

        if let Some(setup_cmd) = &spec.setup_cmd {
            let snapshot = snapshot_protected(root, &protected)?;
            let setup_res =
                run_command_with_deadline(root, setup_cmd, deadline, self.cfg.isolation)?;
            if setup_res.timed_out {
                return Ok(self.outcome(0.0, false, "setup_cmd timed out", true, None));
            }
            if !setup_res.success {
                let msg = format!("setup_cmd failed: {}", setup_res.combined);
                return Ok(self.outcome(0.0, false, &msg, false, None));
            }
            verify_protected_snapshot(root, &snapshot)?;
        }

        for (rel, content) in &spec.test_files {
            write_safe_file(root, rel, content)?;
        }

        if Instant::now() >= deadline {
            return Ok(self.outcome(0.0, false, "sandbox timed out before check_cmd", true, None));
        }

        let check_res =
            run_command_with_deadline(root, &spec.check_cmd, deadline, self.cfg.isolation)?;
        let parsed = if check_res.timed_out {
            None
        } else {
            parse_partial_test_score(&check_res.combined)
        };

        if check_res.timed_out {
            return Ok(self.outcome(0.0, false, "check_cmd timed out", true, None));
        }
        if check_res.success {
            return Ok(self.outcome(1.0, true, "check_cmd passed", false, parsed));
        }

        let score = if self.cfg.partial_scoring {
            match parsed {
                Some((p, total)) if total > 0 && p > 0 => {
                    (p as f64 / total as f64).clamp(0.0, 0.95)
                }
                _ => 0.0,
            }
        } else {
            0.0
        };
        let details = if check_res.combined.trim().is_empty() {
            "check_cmd failed with no output".to_string()
        } else {
            check_res.combined
        };
        Ok(self.outcome(score, false, &details, false, parsed))
    }

    fn outcome(
        &self,
        score: f64,
        passed: bool,
        details: &str,
        timed_out: bool,
        parsed: Option<(usize, usize)>,
    ) -> VerifierOutcome {
        let mut metrics = BTreeMap::from([("timed_out".into(), if timed_out { 1.0 } else { 0.0 })]);
        if let Some((p, total)) = parsed {
            metrics.insert("tests_passed".into(), p as f64);
            metrics.insert("tests_total".into(), total as f64);
        }
        VerifierOutcome {
            name: self.name().to_string(),
            score,
            penalty: 0.0,
            passed,
            weight: self.cfg.weight,
            details: truncate_chars(details, MAX_DETAIL_CHARS),
            metrics,
        }
    }
}

impl Verifier for CodeSandboxVerifier {
    fn name(&self) -> &'static str {
        "code_sandbox"
    }

    fn evaluate(&self, task: &Task, rollout: &Rollout) -> Option<VerifierOutcome> {
        let spec = task.sandbox.as_ref()?;
        match self.evaluate_inner(task, rollout, spec) {
            Ok(outcome) => Some(outcome),
            Err(err) => Some(self.outcome(0.0, false, &err.to_string(), false, None)),
        }
    }
}

/// Normalizes a relative sandbox path and rejects traversal, absolute, or prefixed paths.
pub fn normalize_rel_path(raw: &str) -> Result<String> {
    if raw.is_empty() || raw.contains('\0') {
        bail!("invalid empty or null path");
    }
    let slash = raw.replace('\\', "/");
    if slash.starts_with('/') {
        bail!("absolute path not allowed: {raw}");
    }
    let bytes = slash.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        bail!("windows drive prefix not allowed: {raw}");
    }
    let mut parts = Vec::new();
    for seg in slash.split('/') {
        match seg {
            "" | "." => continue,
            ".." => bail!("path traversal not allowed: {raw}"),
            _ => parts.push(seg),
        }
    }
    if parts.is_empty() {
        bail!("path resolves to empty: {raw}");
    }
    Ok(parts.join("/"))
}

fn check_no_symlinks(root: &Path, norm: &str, expect_file_leaf: bool) -> Result<()> {
    let parts: Vec<&str> = norm.split('/').collect();
    let mut cur = root.to_path_buf();
    for (idx, part) in parts.iter().enumerate() {
        cur.push(part);
        match fs::symlink_metadata(&cur) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    bail!("symlink detected along path: {norm}");
                }
                let is_leaf = idx + 1 == parts.len();
                if !is_leaf && !meta.file_type().is_dir() {
                    bail!("non-directory parent along path: {norm}");
                }
                if is_leaf && expect_file_leaf && !meta.file_type().is_file() {
                    bail!("target path is not a regular file: {norm}");
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => break,
            Err(e) => return Err(e).with_context(|| format!("metadata failed for {norm}")),
        }
    }
    Ok(())
}

/// Safely writes a file within `root`, rejecting traversal and any symlink along the path.
pub fn write_safe_file(root: &Path, rel: &str, content: &str) -> Result<()> {
    let norm = normalize_rel_path(rel)?;
    check_no_symlinks(root, &norm, true)?;
    let target = root.join(&norm);
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create parent dirs for {norm}"))?;
    }
    fs::write(&target, content).with_context(|| format!("failed to write {norm}"))
}

fn snapshot_protected(
    root: &Path,
    protected: &HashSet<String>,
) -> Result<BTreeMap<String, Option<Vec<u8>>>> {
    let mut map = BTreeMap::new();
    for norm in protected {
        check_no_symlinks(root, norm, true)?;
        let path = root.join(norm);
        let data = match fs::read(&path) {
            Ok(bytes) => Some(bytes),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => return Err(e).with_context(|| format!("failed to read protected {norm}")),
        };
        map.insert(norm.clone(), data);
    }
    Ok(map)
}

fn verify_protected_snapshot(
    root: &Path,
    snapshot: &BTreeMap<String, Option<Vec<u8>>>,
) -> Result<()> {
    for (norm, expected) in snapshot {
        check_no_symlinks(root, norm, true)?;
        let actual = match fs::read(root.join(norm)) {
            Ok(bytes) => Some(bytes),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => return Err(e).with_context(|| format!("failed to verify protected {norm}")),
        };
        if actual.as_ref() != expected.as_ref() {
            bail!("protected path '{norm}' was tampered with during setup_cmd");
        }
    }
    Ok(())
}

fn extract_fenced_block(text: &str) -> Option<&str> {
    let open = text.find("```")?;
    let after = &text[open + 3..];
    let nl = after.find('\n')?;
    let rest = &after[nl + 1..];
    let close = rest.find("```")?;
    Some(&rest[..close])
}

fn apply_rollout_edits(
    root: &Path,
    spec: &SandboxSpec,
    answer: &str,
    protected: &HashSet<String>,
) -> Result<HashSet<String>> {
    match spec.apply_mode {
        SandboxApplyMode::WriteFile => {
            let target = spec
                .target_file
                .as_deref()
                .ok_or_else(|| anyhow!("write_file mode requires target_file"))?;
            let norm = normalize_rel_path(target)?;
            if protected.contains(&norm) {
                bail!("refusing to modify protected path '{norm}'");
            }
            let content = extract_fenced_block(answer).unwrap_or(answer);
            write_safe_file(root, &norm, content)?;
            Ok(HashSet::from([norm]))
        }
        SandboxApplyMode::JsonFileMap => {
            let parsed: BTreeMap<String, String> = serde_json::from_str(answer.trim())
                .or_else(|_| {
                    extract_fenced_block(answer)
                        .ok_or_else(|| anyhow!("invalid JSON file map"))
                        .and_then(|block| {
                            serde_json::from_str(block.trim()).map_err(anyhow::Error::from)
                        })
                })
                .context("failed to parse json_file_map output")?;
            let mut validated = Vec::with_capacity(parsed.len());
            for (raw_path, content) in parsed {
                let norm = normalize_rel_path(&raw_path)?;
                if protected.contains(&norm) {
                    bail!("refusing to modify protected path '{norm}'");
                }
                validated.push((norm, content));
            }
            let mut edited = HashSet::new();
            for (norm, content) in validated {
                write_safe_file(root, &norm, &content)?;
                edited.insert(norm);
            }
            Ok(edited)
        }
        SandboxApplyMode::UnifiedDiff => {
            let diff_text = extract_fenced_block(answer).unwrap_or(answer);
            apply_unified_diff(root, diff_text, protected)
        }
    }
}

enum HunkLine {
    Context(String),
    Remove(String),
    Add(String),
}

struct Hunk {
    old_start: usize,
    old_len: usize,
    lines: Vec<HunkLine>,
}

struct FilePatch {
    path: String,
    is_new_file: bool,
    hunks: Vec<Hunk>,
}

fn strip_diff_path<'a>(raw: &'a str, prefix: &str) -> &'a str {
    let trimmed = raw.split('\t').next().unwrap_or(raw).trim();
    trimmed.strip_prefix(prefix).unwrap_or(trimmed)
}

fn parse_hunk_header(line: &str) -> Result<(usize, usize, usize, usize)> {
    let rest = line
        .strip_prefix("@@ ")
        .ok_or_else(|| anyhow!("invalid hunk header"))?;
    let end = rest
        .find(" @@")
        .ok_or_else(|| anyhow!("missing closing @@ in hunk header"))?;
    let mut parts = rest[..end].split_whitespace();
    let old_part = parts
        .next()
        .and_then(|s| s.strip_prefix('-'))
        .ok_or_else(|| anyhow!("missing old range in hunk header"))?;
    let new_part = parts
        .next()
        .and_then(|s| s.strip_prefix('+'))
        .ok_or_else(|| anyhow!("missing new range in hunk header"))?;
    let parse_range = |spec: &str| -> Result<(usize, usize)> {
        match spec.split_once(',') {
            Some((s, l)) => Ok((s.parse()?, l.parse()?)),
            None => Ok((spec.parse()?, 1)),
        }
    };
    let (os, ol) = parse_range(old_part)?;
    let (ns, nl) = parse_range(new_part)?;
    Ok((os, ol, ns, nl))
}

fn parse_unified_diff(diff_text: &str, protected: &HashSet<String>) -> Result<Vec<FilePatch>> {
    let mut patches: Vec<FilePatch> = Vec::new();
    let mut pending_old: Option<String> = None;
    let mut old_rem = 0usize;
    let mut new_rem = 0usize;

    for line in diff_text.lines() {
        if old_rem > 0 || new_rem > 0 {
            let current = patches
                .last_mut()
                .and_then(|p| p.hunks.last_mut())
                .ok_or_else(|| anyhow!("internal diff state error"))?;
            if let Some(rest) = line.strip_prefix(' ') {
                if old_rem == 0 || new_rem == 0 {
                    bail!("unexpected context line in diff hunk");
                }
                old_rem -= 1;
                new_rem -= 1;
                current.lines.push(HunkLine::Context(rest.to_string()));
            } else if let Some(rest) = line.strip_prefix('-') {
                if old_rem == 0 {
                    bail!("unexpected removed line in diff hunk");
                }
                old_rem -= 1;
                current.lines.push(HunkLine::Remove(rest.to_string()));
            } else if let Some(rest) = line.strip_prefix('+') {
                if new_rem == 0 {
                    bail!("unexpected added line in diff hunk");
                }
                new_rem -= 1;
                current.lines.push(HunkLine::Add(rest.to_string()));
            } else if line.is_empty() && old_rem > 0 && new_rem > 0 {
                old_rem -= 1;
                new_rem -= 1;
                current.lines.push(HunkLine::Context(String::new()));
            } else if line.starts_with(r"\ No newline at end of file") {
                continue;
            } else {
                bail!("unexpected line inside diff hunk: {line}");
            }
            continue;
        }

        if let Some(old_raw) = line.strip_prefix("--- ") {
            pending_old = Some(strip_diff_path(old_raw, "a/").to_string());
        } else if let Some(new_raw) = line.strip_prefix("+++ ") {
            let new_stripped = strip_diff_path(new_raw, "b/");
            if new_stripped == "/dev/null" {
                bail!("file deletion via unified diff is not supported");
            }
            let norm = normalize_rel_path(new_stripped)?;
            if protected.contains(&norm) {
                bail!("refusing to modify protected path '{norm}'");
            }
            let is_new_file = pending_old.take().as_deref() == Some("/dev/null");
            patches.push(FilePatch {
                path: norm,
                is_new_file,
                hunks: Vec::new(),
            });
        } else if line.starts_with("@@ ") {
            let patch = patches
                .last_mut()
                .ok_or_else(|| anyhow!("hunk header before file header"))?;
            let (os, ol, _ns, nl) = parse_hunk_header(line)?;
            old_rem = ol;
            new_rem = nl;
            patch.hunks.push(Hunk {
                old_start: os,
                old_len: ol,
                lines: Vec::new(),
            });
        }
    }

    if old_rem > 0 || new_rem > 0 {
        bail!("incomplete diff hunk at end of input");
    }
    if patches.is_empty() || patches.iter().any(|p| p.hunks.is_empty()) {
        bail!("no valid unified diff hunks found");
    }
    Ok(patches)
}

fn apply_unified_diff(
    root: &Path,
    diff_text: &str,
    protected: &HashSet<String>,
) -> Result<HashSet<String>> {
    let patches = parse_unified_diff(diff_text, protected)?;
    let mut edited = HashSet::new();

    for patch in patches {
        check_no_symlinks(root, &patch.path, true)?;
        let target = root.join(&patch.path);
        let orig_lines: Vec<String> = if patch.is_new_file && !target.exists() {
            Vec::new()
        } else {
            let content = fs::read_to_string(&target)
                .with_context(|| format!("failed to read target '{}' for diff", patch.path))?;
            content.lines().map(str::to_string).collect()
        };

        let mut out = Vec::new();
        let mut cursor = 0usize;
        for hunk in &patch.hunks {
            let target_idx = if hunk.old_len == 0 {
                hunk.old_start
            } else {
                hunk.old_start.saturating_sub(1)
            };
            if target_idx < cursor || target_idx + hunk.old_len > orig_lines.len() {
                bail!("diff hunk out of range for '{}'", patch.path);
            }
            out.extend_from_slice(&orig_lines[cursor..target_idx]);
            let mut pos = target_idx;
            for hl in &hunk.lines {
                match hl {
                    HunkLine::Context(expected) => {
                        if orig_lines.get(pos) != Some(expected) {
                            bail!("diff context mismatch at {}:{}", patch.path, pos + 1);
                        }
                        out.push(expected.clone());
                        pos += 1;
                    }
                    HunkLine::Remove(expected) => {
                        if orig_lines.get(pos) != Some(expected) {
                            bail!("diff delete mismatch at {}:{}", patch.path, pos + 1);
                        }
                        pos += 1;
                    }
                    HunkLine::Add(added) => out.push(added.clone()),
                }
            }
            cursor = pos;
        }
        out.extend_from_slice(&orig_lines[cursor..]);
        let mut rendered = out.join("\n");
        if !out.is_empty() {
            rendered.push('\n');
        }
        write_safe_file(root, &patch.path, &rendered)?;
        edited.insert(patch.path);
    }

    Ok(edited)
}

struct CmdOutput {
    success: bool,
    combined: String,
    timed_out: bool,
}

fn spawn_bounded_reader<R: Read + Send + 'static>(
    mut reader: R,
    limit: usize,
) -> thread::JoinHandle<Vec<u8>> {
    thread::spawn(move || {
        let mut out = Vec::new();
        let mut buf = [0u8; 8192];
        loop {
            match reader.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    if out.len() < limit {
                        let take = (limit - out.len()).min(n);
                        out.extend_from_slice(&buf[..take]);
                    }
                }
            }
        }
        out
    })
}

#[cfg(unix)]
fn kill_process_group(pid: u32) {
    if pid > 0 && pid <= i32::MAX as u32 {
        unsafe {
            libc::kill(-(pid as libc::pid_t), libc::SIGKILL);
        }
    }
}

fn configure_sandbox_env(command: &mut Command, root: &Path) {
    command.env_clear();
    for key in [
        "PATH",
        "LANG",
        "LC_ALL",
        "TZ",
        "TERM",
        "SYSTEMROOT",
        "PATHEXT",
        "COMSPEC",
    ] {
        if let Some(val) = std::env::var_os(key) {
            command.env(key, val);
        }
    }
    command
        .env("HOME", root)
        .env("TMPDIR", root)
        .env("TEMP", root)
        .env("TMP", root)
        .env("PYTHONNOUSERSITE", "1")
        .env("PYTHONDONTWRITEBYTECODE", "1");
}

#[cfg(target_os = "linux")]
fn bwrap_available() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        Command::new("bwrap")
            .args([
                "--unshare-all",
                "--die-with-parent",
                "--ro-bind",
                "/usr",
                "/usr",
                "--ro-bind-try",
                "/bin",
                "/bin",
                "--ro-bind-try",
                "/lib",
                "/lib",
                "--ro-bind-try",
                "/lib64",
                "/lib64",
                "--proc",
                "/proc",
                "--dev",
                "/dev",
                "--tmpfs",
                "/tmp",
                "--clearenv",
                "--setenv",
                "PATH",
                "/usr/bin:/bin",
                "sh",
                "-c",
                "true",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    })
}

#[cfg(not(target_os = "linux"))]
fn bwrap_available() -> bool {
    false
}

fn build_sandbox_command(root: &Path, cmd: &str, isolation: SandboxIsolation) -> Result<Command> {
    let use_bwrap = match isolation {
        SandboxIsolation::None => false,
        SandboxIsolation::Auto => bwrap_available(),
        SandboxIsolation::Bwrap => {
            if !bwrap_available() {
                bail!("code_sandbox isolation='bwrap' requested, but usable bubblewrap (bwrap) with user namespaces is unavailable");
            }
            true
        }
    };

    if use_bwrap {
        let mut command = Command::new("bwrap");
        command.args([
            "--unshare-all",
            "--die-with-parent",
            "--ro-bind",
            "/usr",
            "/usr",
            "--ro-bind-try",
            "/bin",
            "/bin",
            "--ro-bind-try",
            "/lib",
            "/lib",
            "--ro-bind-try",
            "/lib64",
            "/lib64",
            "--ro-bind-try",
            "/etc/alternatives",
            "/etc/alternatives",
            "--ro-bind-try",
            "/etc/ld.so.cache",
            "/etc/ld.so.cache",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
            "--bind",
        ]);
        command
            .arg(root)
            .args(["/work", "--chdir", "/work", "--clearenv"]);
        let path_val =
            std::env::var("PATH").unwrap_or_else(|_| "/usr/local/bin:/usr/bin:/bin".into());
        command
            .args(["--setenv", "PATH", &path_val])
            .args(["--setenv", "HOME", "/work"])
            .args(["--setenv", "TMPDIR", "/tmp"])
            .args(["--setenv", "PYTHONNOUSERSITE", "1"])
            .args(["--setenv", "PYTHONDONTWRITEBYTECODE", "1"])
            .args(["sh", "-c", cmd]);
        return Ok(command);
    }

    let mut command = if cfg!(windows) {
        let mut c = Command::new("cmd");
        c.arg("/C").arg(cmd);
        c
    } else {
        let mut c = Command::new("sh");
        c.arg("-c").arg(cmd);
        c
    };
    configure_sandbox_env(&mut command, root);
    command.current_dir(root);
    Ok(command)
}

fn run_command_with_deadline(
    root: &Path,
    cmd: &str,
    deadline: Instant,
    isolation: SandboxIsolation,
) -> Result<CmdOutput> {
    let mut command = build_sandbox_command(root, cmd, isolation)?;
    command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }

    let mut child = command.spawn().context("failed to spawn sandbox command")?;
    let pid = child.id();
    let stdout_handle = child
        .stdout
        .take()
        .map(|s| spawn_bounded_reader(s, MAX_PIPE_BYTES));
    let stderr_handle = child
        .stderr
        .take()
        .map(|s| spawn_bounded_reader(s, MAX_PIPE_BYTES));

    let (success, timed_out) = loop {
        if let Some(status) = child.try_wait().context("failed to poll child process")? {
            #[cfg(unix)]
            kill_process_group(pid);
            break (status.success(), false);
        }
        if Instant::now() >= deadline {
            #[cfg(unix)]
            kill_process_group(pid);
            #[cfg(not(unix))]
            let _ = child.kill();
            let _ = child.wait();
            break (false, true);
        }
        thread::sleep(Duration::from_millis(10));
    };

    let stdout = stdout_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    let stderr = stderr_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();

    let out_s = String::from_utf8_lossy(&stdout);
    let err_s = String::from_utf8_lossy(&stderr);
    let combined = match (out_s.trim().is_empty(), err_s.trim().is_empty()) {
        (true, true) => String::new(),
        (false, true) => out_s.into_owned(),
        (true, false) => err_s.into_owned(),
        (false, false) => format!("{out_s}\n{err_s}"),
    };

    Ok(CmdOutput {
        success,
        combined,
        timed_out,
    })
}

/// Parses `(passed, total)` counts from cargo test, Python unittest, or pytest summaries.
pub fn parse_partial_test_score(output: &str) -> Option<(usize, usize)> {
    static CARGO_RE: OnceLock<Regex> = OnceLock::new();
    static UNITTEST_RAN_RE: OnceLock<Regex> = OnceLock::new();
    static UNITTEST_FAIL_RE: OnceLock<Regex> = OnceLock::new();
    static UNITTEST_ERR_RE: OnceLock<Regex> = OnceLock::new();
    static PYTEST_RE: OnceLock<Regex> = OnceLock::new();

    let cargo_re = CARGO_RE.get_or_init(|| {
        Regex::new(r"test result:\s*\w+\.\s*(\d+)\s+passed;\s*(\d+)\s+failed\b").unwrap()
    });
    let (mut cargo_p, mut cargo_f, mut cargo_hits) = (0usize, 0usize, 0usize);
    for cap in cargo_re.captures_iter(output) {
        cargo_p += cap[1].parse::<usize>().unwrap_or(0);
        cargo_f += cap[2].parse::<usize>().unwrap_or(0);
        cargo_hits += 1;
    }
    if cargo_hits > 0 && cargo_p + cargo_f > 0 {
        return Some((cargo_p, cargo_p + cargo_f));
    }

    let ran_re = UNITTEST_RAN_RE.get_or_init(|| Regex::new(r"\bRan\s+(\d+)\s+tests?\b").unwrap());
    if let Some(cap) = ran_re.captures(output) {
        let total = cap[1].parse::<usize>().unwrap_or(0);
        if total > 0 {
            let fail_re = UNITTEST_FAIL_RE.get_or_init(|| Regex::new(r"\bfailures=(\d+)").unwrap());
            let err_re = UNITTEST_ERR_RE.get_or_init(|| Regex::new(r"\berrors=(\d+)").unwrap());
            let fails: usize = fail_re
                .captures_iter(output)
                .filter_map(|c| c[1].parse::<usize>().ok())
                .sum();
            let errs: usize = err_re
                .captures_iter(output)
                .filter_map(|c| c[1].parse::<usize>().ok())
                .sum();
            return Some((total.saturating_sub(fails + errs), total));
        }
    }

    let pytest_re =
        PYTEST_RE.get_or_init(|| Regex::new(r"\b(\d+)\s+(passed|failed|errors?)\b").unwrap());
    for line in output.lines().rev() {
        let (mut passed, mut bad) = (0usize, 0usize);
        for cap in pytest_re.captures_iter(line) {
            let count = cap[1].parse::<usize>().unwrap_or(0);
            if &cap[2] == "passed" {
                passed += count;
            } else {
                bad += count;
            }
        }
        if passed + bad > 0 {
            return Some((passed, passed + bad));
        }
    }
    None
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let trimmed = s.trim();
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_string();
    }
    let keep = max_chars.saturating_sub(3);
    let end = trimmed
        .char_indices()
        .nth(keep)
        .map(|(idx, _)| idx)
        .unwrap_or(trimmed.len());
    format!("{}...", &trimmed[..end])
}

#[cfg(test)]
mod tests {
    use super::*;
    use hone_core::types::TaskConstraints;

    fn make_task(spec: SandboxSpec, required_edit_targets: Vec<String>) -> Task {
        Task {
            id: "sb-1".into(),
            domain: Default::default(),
            prompt: "Fix code".into(),
            system_prompt: None,
            messages: vec![],
            tools: vec![],
            constraints: TaskConstraints {
                required_edit_targets,
                ..Default::default()
            },
            sandbox: Some(spec),
            metadata: serde_json::Value::Null,
        }
    }

    fn make_rollout(answer_text: &str) -> Rollout {
        Rollout {
            task_id: "sb-1".into(),
            prompt: "Fix code".into(),
            raw_output: answer_text.into(),
            think_text: None,
            answer_text: answer_text.into(),
            tool_calls: vec![],
            turns: 1,
            transcript: vec![],
            think_tokens: 0,
            answer_tokens: 1,
            mean_logprob: None,
            token_ids: None,
            token_logprobs: None,
        }
    }

    #[test]
    fn normalize_rel_path_validates_and_normalizes() {
        assert_eq!(normalize_rel_path("./a.py").unwrap(), "a.py");
        assert_eq!(normalize_rel_path("src\\lib.rs").unwrap(), "src/lib.rs");
        assert!(normalize_rel_path("../secret.txt").is_err());
        assert!(normalize_rel_path("a/../b.py").is_err());
        assert!(normalize_rel_path("/abs/path.py").is_err());
        assert!(normalize_rel_path("C:\\win.py").is_err());
        assert!(normalize_rel_path("").is_err());
    }

    #[test]
    fn anti_tampering_rejects_protected_and_test_files() {
        let verifier = CodeSandboxVerifier::new(CodeSandboxConfig::default());
        let spec = SandboxSpec {
            files: BTreeMap::from([("app.py".into(), "x = 1\n".into())]),
            test_files: BTreeMap::from([("tests/test_app.py".into(), "assert True\n".into())]),
            apply_mode: SandboxApplyMode::JsonFileMap,
            target_file: None,
            setup_cmd: None,
            check_cmd: "exit 0".into(),
            timeout_secs: Some(5),
            protected_paths: vec!["config.toml".into()],
            require_complete_edits: false,
        };
        let task = make_task(spec, vec!["tests/test_app.py".into()]);
        let rollout = make_rollout(r#"{"tests/test_app.py": "assert True"}"#);
        let out = verifier.evaluate(&task, &rollout).unwrap();
        assert!(!out.passed);
        assert_eq!(out.score, 0.0);
        assert!(out.details.contains("protected"));
    }

    #[test]
    fn unified_diff_handles_deleted_triple_dash_line() {
        let tmp = TempDir::new().unwrap();
        write_safe_file(tmp.path(), "query.sql", "SELECT 1;\n-- foo\nSELECT 2;\n").unwrap();
        let diff = "\
```diff
--- a/query.sql
+++ b/query.sql
@@ -1,3 +1,3 @@
 SELECT 1;
--- foo
+-- bar
 SELECT 2;
```";
        let block = extract_fenced_block(diff).unwrap();
        let edited = apply_unified_diff(tmp.path(), block, &HashSet::new()).unwrap();
        assert!(edited.contains("query.sql"));
        let updated = fs::read_to_string(tmp.path().join("query.sql")).unwrap();
        assert_eq!(updated, "SELECT 1;\n-- bar\nSELECT 2;\n");
    }

    #[test]
    fn parse_partial_test_score_parses_pytest_cargo_and_unittest() {
        assert_eq!(
            parse_partial_test_score("=== 3 passed, 1 failed in 0.12s ==="),
            Some((3, 4))
        );
        assert_eq!(parse_partial_test_score("2 passed, 1 error"), Some((2, 3)));
        assert_eq!(
            parse_partial_test_score("test result: FAILED. 5 passed; 2 failed; 0 ignored"),
            Some((5, 7))
        );
        assert_eq!(
            parse_partial_test_score("Ran 6 tests in 0.01s\n\nFAILED (failures=1, errors=2)"),
            Some((3, 6))
        );
    }

    #[cfg(unix)]
    #[test]
    fn sandbox_end_to_end_pass_partial_and_timeout() {
        let verifier = CodeSandboxVerifier::new(CodeSandboxConfig::default());
        let base_spec = SandboxSpec {
            files: BTreeMap::new(),
            test_files: BTreeMap::from([("test.sh".into(), "ok".into())]),
            apply_mode: SandboxApplyMode::WriteFile,
            target_file: Some("main.py".into()),
            setup_cmd: None,
            check_cmd: "exit 0".into(),
            timeout_secs: Some(5),
            protected_paths: vec![],
            require_complete_edits: true,
        };

        let pass_task = make_task(base_spec.clone(), vec!["main.py".into()]);
        let pass_out = verifier
            .evaluate(&pass_task, &make_rollout("```python\nx = 1\n```"))
            .unwrap();
        assert!(pass_out.passed);
        assert!((pass_out.score - 1.0).abs() < 1e-9);
        assert_eq!(pass_out.metrics["timed_out"], 0.0);

        let mut partial_spec = base_spec.clone();
        partial_spec.check_cmd = "echo '2 passed, 2 failed'; exit 1".into();
        let partial_out = verifier
            .evaluate(&make_task(partial_spec, vec![]), &make_rollout("x = 1"))
            .unwrap();
        assert!(!partial_out.passed);
        assert!((partial_out.score - 0.5).abs() < 1e-9);
        assert_eq!(partial_out.metrics["tests_passed"], 2.0);
        assert_eq!(partial_out.metrics["tests_total"], 4.0);

        let mut timeout_spec = base_spec;
        timeout_spec.check_cmd = "sleep 5".into();
        timeout_spec.timeout_secs = Some(1);
        let timeout_out = verifier
            .evaluate(&make_task(timeout_spec, vec![]), &make_rollout("x = 1"))
            .unwrap();
        assert!(!timeout_out.passed);
        assert_eq!(timeout_out.score, 0.0);
        assert_eq!(timeout_out.metrics["timed_out"], 1.0);
    }

    #[test]
    fn sandbox_env_clears_secrets_and_isolates_home() {
        let tmp = TempDir::new().unwrap();
        let mut cmd = Command::new("sh");
        cmd.env("OPENAI_API_KEY", "sk-secret");
        configure_sandbox_env(&mut cmd, tmp.path());
        let envs: BTreeMap<_, _> = cmd
            .get_envs()
            .filter_map(|(k, v)| Some((k.to_string_lossy().into_owned(), v?.to_os_string())))
            .collect();
        assert!(!envs.contains_key("OPENAI_API_KEY"));
        assert_eq!(
            envs.get("HOME").map(|v| v.as_os_str()),
            Some(tmp.path().as_os_str())
        );
        assert_eq!(
            envs.get("PYTHONNOUSERSITE").and_then(|v| v.to_str()),
            Some("1")
        );
    }

    #[test]
    fn sandbox_isolation_none_and_bwrap_contract() {
        let tmp = TempDir::new().unwrap();
        let none_cmd = build_sandbox_command(tmp.path(), "echo ok", SandboxIsolation::None)
            .expect("isolation=none must always succeed");
        let _ = none_cmd;

        if !bwrap_available() {
            let err =
                build_sandbox_command(tmp.path(), "echo ok", SandboxIsolation::Bwrap).unwrap_err();
            assert!(err.to_string().contains("bwrap"));
        } else {
            let out = run_command_with_deadline(
                tmp.path(),
                "pwd",
                Instant::now() + Duration::from_secs(5),
                SandboxIsolation::Bwrap,
            )
            .unwrap();
            assert!(out.success);
            assert_eq!(out.combined.trim(), "/work");
        }
    }
}
