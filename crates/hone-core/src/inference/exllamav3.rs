use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{bail, Context, Result};

use crate::config::HoneConfig;
use crate::inference::{LoraCapability, ServerLaunchSpec, ServerProfile};

const HOT_SWAP_TIMEOUT: Duration = Duration::from_secs(30);

pub struct ExllamaV3Profile;

pub fn relative_adapter_name(work_dir: &Path, adapter: &Path) -> String {
    if let Ok(rel) = adapter.strip_prefix(work_dir) {
        let s = rel.to_string_lossy().replace('\\', "/");
        let trimmed = s.trim_start_matches('/');
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    adapter
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("adapter")
        .to_string()
}

pub fn build_tabby_config(
    cfg: &HoneConfig,
    active_adapter: Option<&Path>,
) -> Result<serde_json::Value> {
    let Some(checkpoint) = cfg.model.resolved_inference_path() else {
        bail!(
            "exllamav3 inference requires config.model.inference_path or config.model.checkpoint_path to be set to an EXL3 model directory"
        );
    };

    let model_dir = checkpoint
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .to_string_lossy()
        .into_owned();
    let model_name = checkpoint
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "config.model.inference_path or config.model.checkpoint_path has no valid model directory name: {}",
                checkpoint.display()
            )
        })?;

    let managed = &cfg.inference.managed;
    let mut config = serde_json::json!({
        "network": {
            "host": managed.host,
            "port": managed.port,
        },
        "model": {
            "model_dir": model_dir,
            "model_name": model_name,
            "max_seq_len": cfg.model.context_length,
        },
    });

    let lora_dir = cfg.work_dir.to_string_lossy().into_owned();
    let mut lora = serde_json::json!({
        "lora_dir": lora_dir,
    });
    if let Some(adapter) = active_adapter {
        lora["loras"] = serde_json::json!([{
            "name": relative_adapter_name(&cfg.work_dir, adapter),
            "scaling": managed.lora_scale,
        }]);
    }
    config["lora"] = lora;

    Ok(config)
}

fn apply_auth<B>(
    mut req: ureq::RequestBuilder<B>,
    api_key: Option<&str>,
) -> ureq::RequestBuilder<B> {
    if let Some(key) = api_key.map(str::trim).filter(|k| !k.is_empty()) {
        req = req
            .header("Authorization", &format!("Bearer {key}"))
            .header("X-Admin-Key", key);
    }
    req
}

impl ServerProfile for ExllamaV3Profile {
    fn engine_name(&self) -> &'static str {
        "exllamav3"
    }

    fn lora_capability(&self) -> LoraCapability {
        LoraCapability::LiveHotSwap
    }

    fn build_launch(
        &self,
        cfg: &HoneConfig,
        active_adapter: Option<&Path>,
    ) -> Result<ServerLaunchSpec> {
        let tabby_cfg = build_tabby_config(cfg, active_adapter)?;
        let tabby_cfg_path = cfg.work_dir.join("tabby_config.yml");
        if let Some(parent) = tabby_cfg_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).with_context(|| {
                    format!("failed to create tabby config dir {}", parent.display())
                })?;
            }
        }
        let yaml = serde_yaml::to_string(&tabby_cfg)
            .context("failed to serialize tabbyAPI config to YAML")?;
        fs::write(&tabby_cfg_path, yaml).with_context(|| {
            format!(
                "failed to write tabbyAPI config {}",
                tabby_cfg_path.display()
            )
        })?;

        let managed = &cfg.inference.managed;
        let program = managed
            .binary
            .clone()
            .unwrap_or_else(|| PathBuf::from("tabbyapi"));
        let mut args = vec![
            "--config".to_string(),
            tabby_cfg_path.to_string_lossy().into_owned(),
        ];
        args.extend(managed.extra_args.iter().cloned());

        Ok(ServerLaunchSpec {
            program,
            args,
            env: BTreeMap::new(),
        })
    }

    fn hot_swap_lora(
        &self,
        cfg: &HoneConfig,
        base_url: &str,
        api_key: Option<&str>,
        adapter: Option<&Path>,
    ) -> Result<bool> {
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .timeout_global(Some(HOT_SWAP_TIMEOUT))
            .http_status_as_error(false)
            .build()
            .into();
        let base = base_url.trim_end_matches('/');

        let unload_url = format!("{base}/lora/unload");
        let mut unload_resp = apply_auth(agent.post(&unload_url), api_key)
            .send_empty()
            .with_context(|| format!("tabbyAPI POST {unload_url} failed"))?;
        let unload_status = unload_resp.status().as_u16();
        if !(200..300).contains(&unload_status) && unload_status != 400 && unload_status != 404 {
            let body = unload_resp.body_mut().read_to_string().unwrap_or_default();
            bail!("tabbyAPI POST {unload_url} failed with status {unload_status}: {body}");
        }

        if let Some(dir) = adapter {
            let lora_name = relative_adapter_name(&cfg.work_dir, dir);
            let load_url = format!("{base}/lora/load");
            let payload = serde_json::json!({
                "loras": [{ "name": lora_name, "scaling": cfg.inference.managed.lora_scale }]
            });
            let mut load_resp = apply_auth(agent.post(&load_url), api_key)
                .send_json(&payload)
                .with_context(|| format!("tabbyAPI POST {load_url} failed"))?;
            let load_status = load_resp.status().as_u16();
            if !(200..300).contains(&load_status) {
                let body = load_resp.body_mut().read_to_string().unwrap_or_default();
                bail!("tabbyAPI POST {load_url} failed with status {load_status}: {body}");
            }
        }

        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::thread;

    use tempfile::tempdir;

    use super::*;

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

    fn spawn_capture_server(statuses: Vec<u16>) -> (String, thread::JoinHandle<Vec<String>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = thread::spawn(move || {
            let mut captured = Vec::new();
            for status in statuses {
                let (mut stream, _) = listener.accept().unwrap();
                captured.push(read_http_request(&mut stream));
                let resp = format!(
                    "HTTP/1.1 {status} OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}"
                );
                let _ = stream.write_all(resp.as_bytes());
            }
            captured
        });
        (format!("http://127.0.0.1:{port}/v1"), handle)
    }

    #[test]
    fn build_tabby_config_and_launch_spec() {
        let err = build_tabby_config(&HoneConfig::default(), None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("checkpoint_path"));

        let work = tempdir().unwrap();
        let mut cfg = HoneConfig {
            work_dir: work.path().to_path_buf(),
            ..Default::default()
        };
        cfg.model.checkpoint_path = Some(PathBuf::from("models/qwen-exl3"));
        cfg.model.context_length = 4096;
        cfg.inference.managed.port = 9191;
        cfg.inference.managed.lora_scale = 0.5;
        cfg.inference.managed.extra_args = vec!["--verbose".to_string()];

        let work_dir_str = work.path().to_string_lossy().into_owned();
        let base_cfg = build_tabby_config(&cfg, None).unwrap();
        assert_eq!(base_cfg["network"]["port"], 9191);
        assert_eq!(base_cfg["model"]["model_dir"], "models");
        assert_eq!(base_cfg["model"]["model_name"], "qwen-exl3");
        assert_eq!(base_cfg["model"]["max_seq_len"], 4096);
        assert_eq!(base_cfg["lora"]["lora_dir"], work_dir_str);
        assert!(base_cfg["lora"].get("loras").is_none());

        let adapter = work
            .path()
            .join("generations")
            .join("gen_0001")
            .join("adapter");
        let spec = ExllamaV3Profile.build_launch(&cfg, Some(&adapter)).unwrap();
        assert_eq!(spec.program, PathBuf::from("tabbyapi"));
        let cfg_path = work.path().join("tabby_config.yml");
        assert_eq!(
            spec.args,
            vec![
                "--config".to_string(),
                cfg_path.to_string_lossy().into_owned(),
                "--verbose".to_string(),
            ]
        );
        let parsed: serde_yaml::Value =
            serde_yaml::from_str(&fs::read_to_string(&cfg_path).unwrap()).unwrap();
        assert_eq!(parsed["lora"]["lora_dir"], work_dir_str);
        assert_eq!(
            parsed["lora"]["loras"][0]["name"],
            "generations/gen_0001/adapter"
        );
        assert_eq!(parsed["lora"]["loras"][0]["scaling"], 0.5);
        assert_eq!(
            relative_adapter_name(work.path(), Path::new("/outside/path/iter_9")),
            "iter_9"
        );
    }

    #[test]
    fn hot_swap_lora_sends_unload_and_optional_load() {
        let work = tempdir().unwrap();
        let mut cfg = HoneConfig {
            work_dir: work.path().to_path_buf(),
            ..Default::default()
        };
        cfg.inference.managed.lora_scale = 0.75;
        let adapter = work
            .path()
            .join("generations")
            .join("gen_0001")
            .join("adapter");

        let (base_url, handle) = spawn_capture_server(vec![404, 200]);
        let swapped = ExllamaV3Profile
            .hot_swap_lora(&cfg, &base_url, Some("secret-key"), Some(&adapter))
            .unwrap();
        assert!(swapped);
        let requests = handle.join().unwrap();
        assert_eq!(requests.len(), 2);
        assert!(requests[0].starts_with("POST /v1/lora/unload HTTP/1.1"));
        assert!(requests[0].contains("Bearer secret-key"));
        assert!(
            requests[0].contains("X-Admin-Key: secret-key")
                || requests[0].contains("x-admin-key: secret-key")
        );
        assert!(!requests[0].contains("generations/gen_0001/adapter"));
        assert!(requests[1].starts_with("POST /v1/lora/load HTTP/1.1"));
        let (_, load_body) = requests[1].split_once("\r\n\r\n").unwrap();
        let load_json: serde_json::Value = serde_json::from_str(load_body).unwrap();
        assert_eq!(
            load_json["loras"][0]["name"],
            "generations/gen_0001/adapter"
        );
        assert_eq!(load_json["loras"][0]["scaling"], 0.75);

        let (base_url_none, handle_none) = spawn_capture_server(vec![200]);
        let unloaded = ExllamaV3Profile
            .hot_swap_lora(&cfg, &base_url_none, None, None)
            .unwrap();
        assert!(unloaded);
        let none_requests = handle_none.join().unwrap();
        assert_eq!(none_requests.len(), 1);
        assert!(none_requests[0].starts_with("POST /v1/lora/unload HTTP/1.1"));
    }
}
