use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};

use crate::config::HoneConfig;
use crate::inference::{
    GenerateRequest, GenerateResponse, InferenceEngine, LoraCapability, OpenAiCompatEngine,
};
use crate::setup::RuntimeManager;

const POLL_INTERVAL: Duration = Duration::from_millis(150);
const LOG_TAIL_LINES: usize = 20;
#[cfg(unix)]
const SIGTERM_GRACE: Duration = Duration::from_secs(2);
#[cfg(unix)]
const SIGTERM_POLL_INTERVAL: Duration = Duration::from_millis(50);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServerLaunchSpec {
    pub program: PathBuf,
    pub args: Vec<String>,
    pub env: BTreeMap<String, String>,
}

pub trait ServerProfile: Send + Sync {
    fn engine_name(&self) -> &'static str;
    fn lora_capability(&self) -> LoraCapability;

    fn base_url(&self, cfg: &HoneConfig) -> String {
        format!(
            "http://{}:{}/v1",
            cfg.inference.managed.host, cfg.inference.managed.port
        )
    }

    fn build_launch(
        &self,
        cfg: &HoneConfig,
        active_adapter: Option<&Path>,
    ) -> Result<ServerLaunchSpec>;

    fn resolve_adapter(&self, adapter_dir: &Path) -> Result<Option<PathBuf>> {
        match self.lora_capability() {
            LoraCapability::RestartWithGguf => resolve_gguf_lora(adapter_dir).map(Some),
            LoraCapability::RestartWithAdapterDir | LoraCapability::LiveHotSwap => {
                if !adapter_dir.exists() {
                    bail!(
                        "LoRA adapter path does not exist: {}",
                        adapter_dir.display()
                    );
                }
                Ok(Some(adapter_dir.to_path_buf()))
            }
            LoraCapability::None | LoraCapability::OllamaModelfile => Ok(None),
        }
    }

    fn supports_logprobs(&self) -> bool {
        true
    }

    fn hot_swap_lora(
        &self,
        _cfg: &HoneConfig,
        _base_url: &str,
        _api_key: Option<&str>,
        _adapter: Option<&Path>,
    ) -> Result<bool> {
        Ok(false)
    }
}

pub fn resolve_gguf_lora(adapter_dir: &Path) -> Result<PathBuf> {
    if adapter_dir.is_file() && has_gguf_ext(adapter_dir) {
        return Ok(adapter_dir.to_path_buf());
    }

    if adapter_dir.is_dir() {
        let preferred = adapter_dir.join("adapter.gguf");
        if preferred.is_file() {
            return Ok(preferred);
        }

        let mut candidates = Vec::new();
        for entry in fs::read_dir(adapter_dir)
            .with_context(|| format!("failed to read adapter dir {}", adapter_dir.display()))?
        {
            let path = entry?.path();
            if path.is_file() && has_gguf_ext(&path) {
                candidates.push(path);
            }
        }
        candidates.sort();
        if let Some(first) = candidates.into_iter().next() {
            return Ok(first);
        }
    }

    bail!("no GGUF LoRA adapter found in {}", adapter_dir.display())
}

fn has_gguf_ext(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
}

struct ServerState {
    child: Option<Child>,
    active_adapter: Option<PathBuf>,
}

pub struct ManagedServerEngine {
    profile: Box<dyn ServerProfile>,
    cfg: HoneConfig,
    client: OpenAiCompatEngine,
    log_path: PathBuf,
    state: Mutex<ServerState>,
    startup_lock: Mutex<()>,
}

#[cfg(any(target_os = "linux", target_os = "macos", test))]
fn prepend_library_path(dir: &Path, existing: Option<std::ffi::OsString>) -> std::ffi::OsString {
    let mut entries = vec![dir.to_path_buf()];
    if let Some(prev) = &existing {
        for path in std::env::split_paths(prev) {
            if path != dir && !path.as_os_str().is_empty() {
                entries.push(path);
            }
        }
    }
    std::env::join_paths(entries).unwrap_or_else(|_| dir.as_os_str().to_os_string())
}

impl ManagedServerEngine {
    pub fn new(
        profile: Box<dyn ServerProfile>,
        cfg: HoneConfig,
        initial_adapter: Option<PathBuf>,
    ) -> Result<Self> {
        let base_url = profile.base_url(&cfg);
        let client = OpenAiCompatEngine::new(
            base_url,
            &cfg.model.name,
            cfg.inference.api_key_env.clone(),
            cfg.inference.timeout_secs,
        );
        let log_path = cfg
            .work_dir
            .join("logs")
            .join(format!("{}.log", profile.engine_name()));
        let active_adapter = match initial_adapter.as_deref() {
            Some(dir) => profile.resolve_adapter(dir)?,
            None => None,
        };

        Ok(Self {
            profile,
            cfg,
            client,
            log_path,
            state: Mutex::new(ServerState {
                child: None,
                active_adapter,
            }),
            startup_lock: Mutex::new(()),
        })
    }

    pub fn log_path(&self) -> &Path {
        &self.log_path
    }

    pub fn active_adapter(&self) -> Option<PathBuf> {
        self.lock_state().active_adapter.clone()
    }

    pub fn ensure_running(&self) -> Result<()> {
        let _startup_guard = self.lock_startup();

        let active_adapter = {
            let mut state = self.lock_state();
            if let Some(child) = state.child.as_mut() {
                if child.try_wait()?.is_none() {
                    return Ok(());
                }
                state.child = None;
            }
            state.active_adapter.clone()
        };

        if active_adapter.is_none() && self.client.health_check().is_ok() {
            return Ok(());
        }

        let mut spec = self
            .profile
            .build_launch(&self.cfg, active_adapter.as_deref())?;
        if self.cfg.inference.managed.binary.is_none() {
            if let Some(resolved) = RuntimeManager::new(&self.cfg.work_dir)
                .resolve_engine_bin(self.profile.engine_name(), &spec.program)
            {
                spec.program = resolved;
            }
        }
        let child = self.spawn_with_logs(&spec)?;
        {
            let mut state = self.lock_state();
            state.child = Some(child);
        }

        self.wait_for_ready()
    }

    pub fn stop_server(&self) -> Result<()> {
        let _startup_guard = self.lock_startup();
        self.stop_child_only()
    }

    fn spawn_with_logs(&self, spec: &ServerLaunchSpec) -> Result<Child> {
        if let Some(parent) = self.log_path.parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("failed to create server log dir {}", parent.display()))?;
        }
        let stdout_file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.log_path)
            .with_context(|| format!("failed to open server log {}", self.log_path.display()))?;
        let stderr_file = stdout_file
            .try_clone()
            .context("failed to clone server log handle")?;

        let mut cmd = Command::new(&spec.program);
        cmd.args(&spec.args)
            .envs(&spec.env)
            .stdout(Stdio::from(stdout_file))
            .stderr(Stdio::from(stderr_file));

        #[cfg(any(target_os = "linux", target_os = "macos"))]
        if let Some(parent) = spec.program.parent().filter(|p| !p.as_os_str().is_empty()) {
            let var = if cfg!(target_os = "macos") {
                "DYLD_LIBRARY_PATH"
            } else {
                "LD_LIBRARY_PATH"
            };
            let existing = spec
                .env
                .get(var)
                .map(std::ffi::OsString::from)
                .or_else(|| std::env::var_os(var));
            cmd.env(var, prepend_library_path(parent, existing));
        }

        cmd.spawn().with_context(|| {
            format!(
                "failed to spawn {} ({})",
                self.profile.engine_name(),
                spec.program.display()
            )
        })
    }

    fn wait_for_ready(&self) -> Result<()> {
        let timeout_secs = self.cfg.inference.managed.startup_timeout_secs.max(1);
        let deadline = Instant::now() + Duration::from_secs(timeout_secs);

        loop {
            {
                let mut state = self.lock_state();
                if let Some(child) = state.child.as_mut() {
                    if let Some(status) = child.try_wait()? {
                        state.child = None;
                        drop(state);
                        let tail = read_log_tail(&self.log_path, LOG_TAIL_LINES);
                        bail!(
                            "{} exited early with status {} (log: {}):\n{}",
                            self.profile.engine_name(),
                            status,
                            self.log_path.display(),
                            tail
                        );
                    }
                }
            }

            if self.client.health_check().is_ok() {
                return Ok(());
            }

            if Instant::now() >= deadline {
                let _ = self.stop_child_only();
                let tail = read_log_tail(&self.log_path, LOG_TAIL_LINES);
                bail!(
                    "{} failed to become ready within {}s (log: {}):\n{}",
                    self.profile.engine_name(),
                    timeout_secs,
                    self.log_path.display(),
                    tail
                );
            }

            thread::sleep(POLL_INTERVAL);
        }
    }

    fn stop_child_only(&self) -> Result<()> {
        let Some(mut child) = self.lock_state().child.take() else {
            return Ok(());
        };
        if child.try_wait()?.is_some() {
            return Ok(());
        }

        #[cfg(unix)]
        {
            if let Ok(pid) = libc::pid_t::try_from(child.id()) {
                if pid > 0 {
                    // SAFETY: `pid` comes from a live owned `Child` that has not yet been reaped.
                    unsafe {
                        libc::kill(pid, libc::SIGTERM);
                    }
                }
            }
            let deadline = Instant::now() + SIGTERM_GRACE;
            loop {
                if child.try_wait()?.is_some() {
                    return Ok(());
                }
                if Instant::now() >= deadline {
                    break;
                }
                thread::sleep(SIGTERM_POLL_INTERVAL);
            }
        }

        let _ = child.kill();
        child
            .wait()
            .context("failed to wait on stopped server process")?;
        Ok(())
    }

    fn lock_state(&self) -> MutexGuard<'_, ServerState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn lock_startup(&self) -> MutexGuard<'_, ()> {
        self.startup_lock.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl Drop for ManagedServerEngine {
    fn drop(&mut self) {
        let _ = self.stop_server();
    }
}

impl InferenceEngine for ManagedServerEngine {
    fn name(&self) -> &str {
        self.profile.engine_name()
    }

    fn lora_capability(&self) -> LoraCapability {
        self.profile.lora_capability()
    }

    fn health_check(&self) -> Result<()> {
        self.client.health_check()
    }

    fn generate(&self, req: &GenerateRequest) -> Result<GenerateResponse> {
        self.ensure_running()?;
        if !self.profile.supports_logprobs() && req.decoding.request_logprobs {
            let mut adjusted = req.clone();
            adjusted.decoding.request_logprobs = false;
            return self.client.generate(&adjusted);
        }
        self.client.generate(req)
    }

    fn prepare_for_training(&self) -> Result<()> {
        self.stop_server()
    }

    fn resume_after_training(&self, adapter_dir: Option<&Path>) -> Result<()> {
        let resolved = match adapter_dir {
            Some(dir) => self.profile.resolve_adapter(dir)?,
            None => None,
        };

        if self.profile.lora_capability() == LoraCapability::LiveHotSwap
            && self.health_check().is_ok()
        {
            let api_key = resolve_api_key(self.cfg.inference.api_key_env.as_deref());
            if self.profile.hot_swap_lora(
                &self.cfg,
                self.client.base_url(),
                api_key.as_deref(),
                resolved.as_deref(),
            )? {
                self.lock_state().active_adapter = resolved;
                return Ok(());
            }
        }

        self.stop_server()?;
        self.lock_state().active_adapter = resolved;
        self.ensure_running()
    }
}

fn resolve_api_key(api_key_env: Option<&str>) -> Option<String> {
    let env_name = api_key_env?.trim();
    if env_name.is_empty() {
        return None;
    }
    std::env::var(env_name)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

fn read_log_tail(path: &Path, max_lines: usize) -> String {
    let Ok(content) = fs::read_to_string(path) else {
        return "(log unavailable)".to_string();
    };
    let lines: Vec<&str> = content.lines().collect();
    if lines.is_empty() {
        return "(no log output)".to_string();
    }
    let start = lines.len().saturating_sub(max_lines);
    lines[start..].join("\n")
}

#[cfg(test)]
mod tests {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    use tempfile::tempdir;

    use super::*;

    #[test]
    fn resolve_gguf_lora_handles_direct_preferred_sorted_and_missing() {
        let dir = tempdir().unwrap();

        let direct = dir.path().join("custom.gguf");
        fs::write(&direct, b"gguf").unwrap();
        assert_eq!(resolve_gguf_lora(&direct).unwrap(), direct);

        let sorted_dir = tempdir().unwrap();
        fs::write(sorted_dir.path().join("z_last.gguf"), b"z").unwrap();
        fs::write(sorted_dir.path().join("a_first.gguf"), b"a").unwrap();
        assert_eq!(
            resolve_gguf_lora(sorted_dir.path()).unwrap(),
            sorted_dir.path().join("a_first.gguf")
        );

        let preferred_dir = tempdir().unwrap();
        fs::write(preferred_dir.path().join("a_first.gguf"), b"a").unwrap();
        fs::write(preferred_dir.path().join("adapter.gguf"), b"pref").unwrap();
        assert_eq!(
            resolve_gguf_lora(preferred_dir.path()).unwrap(),
            preferred_dir.path().join("adapter.gguf")
        );

        let empty_dir = tempdir().unwrap();
        fs::write(empty_dir.path().join("not_gguf.bin"), b"x").unwrap();
        let err = resolve_gguf_lora(empty_dir.path()).unwrap_err();
        assert!(err.to_string().contains("no GGUF LoRA adapter found"));
    }

    #[cfg(unix)]
    #[test]
    fn ensure_running_captures_logs_and_surfaces_early_exit() {
        struct EarlyExitProfile;
        impl ServerProfile for EarlyExitProfile {
            fn engine_name(&self) -> &'static str {
                "early_exit_test"
            }

            fn lora_capability(&self) -> LoraCapability {
                LoraCapability::None
            }

            fn build_launch(
                &self,
                _cfg: &HoneConfig,
                _active_adapter: Option<&Path>,
            ) -> Result<ServerLaunchSpec> {
                Ok(ServerLaunchSpec {
                    program: PathBuf::from("sh"),
                    args: vec!["-c".to_string(), "echo boot-err >&2; exit 2".to_string()],
                    env: BTreeMap::new(),
                })
            }
        }

        let work = tempdir().unwrap();
        let unused_port = {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            listener.local_addr().unwrap().port()
        };
        let mut cfg = HoneConfig {
            work_dir: work.path().to_path_buf(),
            ..Default::default()
        };
        cfg.inference.managed.port = unused_port;
        cfg.inference.managed.startup_timeout_secs = 5;

        let engine = ManagedServerEngine::new(Box::new(EarlyExitProfile), cfg, None).unwrap();
        let err = engine.ensure_running().unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("boot-err"), "unexpected error: {msg}");

        assert_eq!(
            engine.log_path(),
            work.path().join("logs").join("early_exit_test.log")
        );
        let log_contents = fs::read_to_string(engine.log_path()).unwrap();
        assert!(log_contents.contains("boot-err"));
    }

    #[test]
    fn live_hot_swap_avoids_restart_and_updates_active_adapter() {
        struct MockHotSwapProfile {
            launch_calls: Arc<AtomicUsize>,
            swap_calls: Arc<AtomicUsize>,
        }
        impl ServerProfile for MockHotSwapProfile {
            fn engine_name(&self) -> &'static str {
                "hot_swap_test"
            }

            fn lora_capability(&self) -> LoraCapability {
                LoraCapability::LiveHotSwap
            }

            fn build_launch(
                &self,
                _cfg: &HoneConfig,
                _active_adapter: Option<&Path>,
            ) -> Result<ServerLaunchSpec> {
                self.launch_calls.fetch_add(1, Ordering::SeqCst);
                bail!("build_launch should not be called when hot swap succeeds");
            }

            fn hot_swap_lora(
                &self,
                _cfg: &HoneConfig,
                _base_url: &str,
                _api_key: Option<&str>,
                _adapter: Option<&Path>,
            ) -> Result<bool> {
                self.swap_calls.fetch_add(1, Ordering::SeqCst);
                Ok(true)
            }
        }

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut buf = [0u8; 512];
                let _ = stream.read(&mut buf);
                let body = r#"{"data":[]}"#;
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = stream.write_all(resp.as_bytes());
            }
        });

        let work = tempdir().unwrap();
        let adapter_dir = tempdir().unwrap();
        let mut cfg = HoneConfig {
            work_dir: work.path().to_path_buf(),
            ..Default::default()
        };
        cfg.inference.managed.port = port;

        let launch_calls = Arc::new(AtomicUsize::new(0));
        let swap_calls = Arc::new(AtomicUsize::new(0));
        let profile = MockHotSwapProfile {
            launch_calls: Arc::clone(&launch_calls),
            swap_calls: Arc::clone(&swap_calls),
        };
        let engine = ManagedServerEngine::new(Box::new(profile), cfg, None).unwrap();

        engine
            .resume_after_training(Some(adapter_dir.path()))
            .unwrap();
        server.join().unwrap();

        assert_eq!(launch_calls.load(Ordering::SeqCst), 0);
        assert_eq!(swap_calls.load(Ordering::SeqCst), 1);
        assert_eq!(engine.active_adapter().as_deref(), Some(adapter_dir.path()));
    }

    fn read_http_request(stream: &mut std::net::TcpStream) -> String {
        let mut raw = Vec::new();
        let mut buf = [0u8; 1024];
        let mut header_end = None;
        while header_end.is_none() {
            let n = stream.read(&mut buf).unwrap_or(0);
            if n == 0 {
                break;
            }
            raw.extend_from_slice(&buf[..n]);
            header_end = raw.windows(4).position(|w| w == b"\r\n\r\n").map(|p| p + 4);
        }
        if let Some(end) = header_end {
            let headers = String::from_utf8_lossy(&raw[..end]);
            let content_len = headers
                .lines()
                .find_map(|line| {
                    let (k, v) = line.split_once(':')?;
                    k.trim()
                        .eq_ignore_ascii_case("content-length")
                        .then(|| v.trim().parse::<usize>().ok())
                        .flatten()
                })
                .unwrap_or(0);
            while raw.len() < end + content_len {
                let n = stream.read(&mut buf).unwrap_or(0);
                if n == 0 {
                    break;
                }
                raw.extend_from_slice(&buf[..n]);
            }
        }
        String::from_utf8_lossy(&raw).into_owned()
    }

    #[test]
    fn generate_strips_logprobs_when_profile_disables_logprobs() {
        struct NoLogprobsProfile;
        impl ServerProfile for NoLogprobsProfile {
            fn engine_name(&self) -> &'static str {
                "no_logprobs_test"
            }

            fn lora_capability(&self) -> LoraCapability {
                LoraCapability::None
            }

            fn supports_logprobs(&self) -> bool {
                false
            }

            fn build_launch(
                &self,
                _cfg: &HoneConfig,
                _active_adapter: Option<&Path>,
            ) -> Result<ServerLaunchSpec> {
                bail!("build_launch should not be called when server is already healthy");
            }
        }

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = thread::spawn(move || {
            let mut requests = Vec::new();
            for body in [
                r#"{"data":[]}"#,
                r#"{"choices":[{"message":{"content":"ok"}}]}"#,
            ] {
                let (mut stream, _) = listener.accept().unwrap();
                requests.push(read_http_request(&mut stream));
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = stream.write_all(resp.as_bytes());
            }
            requests
        });

        let work = tempdir().unwrap();
        let mut cfg = HoneConfig {
            work_dir: work.path().to_path_buf(),
            ..Default::default()
        };
        cfg.inference.managed.port = port;

        let engine = ManagedServerEngine::new(Box::new(NoLogprobsProfile), cfg, None).unwrap();
        let req = GenerateRequest::from_task(
            &crate::types::Task {
                id: "t1".to_string(),
                domain: Default::default(),
                prompt: "hi".to_string(),
                system_prompt: None,
                messages: Vec::new(),
                tools: Vec::new(),
                constraints: Default::default(),
                sandbox: None,
                metadata: serde_json::Value::Null,
            },
            &Default::default(),
            0,
            false,
        );
        assert!(req.decoding.request_logprobs);

        let resp = engine.generate(&req).unwrap();
        assert_eq!(resp.raw_output, "ok");

        let captured = server.join().unwrap();
        assert_eq!(captured.len(), 2);
        assert!(captured[0].starts_with("GET /v1/models HTTP/1.1"));
        assert!(captured[1].starts_with("POST /v1/chat/completions HTTP/1.1"));

        let (_, body) = captured[1].split_once("\r\n\r\n").unwrap();
        let payload: serde_json::Value = serde_json::from_str(body).unwrap();
        assert!(
            payload.get("logprobs").is_none(),
            "unexpected logprobs in payload: {payload}"
        );
    }

    #[test]
    fn prepend_library_path_prepends_and_deduplicates() {
        let dir = Path::new("/opt/hone/bin");
        assert_eq!(
            prepend_library_path(dir, None),
            std::ffi::OsString::from("/opt/hone/bin")
        );

        let existing =
            std::env::join_paths(["/usr/lib", "/opt/hone/bin", "/usr/local/lib"]).unwrap();
        let merged: Vec<PathBuf> =
            std::env::split_paths(&prepend_library_path(dir, Some(existing))).collect();
        assert_eq!(
            merged,
            vec![
                PathBuf::from("/opt/hone/bin"),
                PathBuf::from("/usr/lib"),
                PathBuf::from("/usr/local/lib"),
            ]
        );
    }
}
