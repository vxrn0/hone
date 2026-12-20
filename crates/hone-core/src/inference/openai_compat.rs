use std::path::Path;
use std::time::Duration;

use anyhow::{bail, Context, Result};

use crate::config::HoneConfig;
use crate::inference::{GenerateRequest, GenerateResponse, InferenceEngine, LoraCapability};
use crate::types::{ChatMessage, ToolCallRecord};

#[derive(Debug, Clone)]
pub struct OpenAiCompatEngine {
    base_url: String,
    model: String,
    api_key_env: Option<String>,
    timeout_secs: u64,
    agent: ureq::Agent,
}

impl OpenAiCompatEngine {
    pub fn new(
        base_url: impl Into<String>,
        model: impl Into<String>,
        api_key_env: Option<String>,
        timeout_secs: u64,
    ) -> Self {
        let trimmed_url = base_url.into().trim().trim_end_matches('/').to_string();
        let config = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(timeout_secs.max(1))))
            .build();
        let agent: ureq::Agent = config.into();
        Self {
            base_url: trimmed_url,
            model: model.into(),
            api_key_env,
            timeout_secs,
            agent,
        }
    }

    pub fn from_config(cfg: &HoneConfig) -> Self {
        Self::new(
            &cfg.inference.base_url,
            cfg.inference.resolved_model(&cfg.model.name),
            cfg.inference.api_key_env.clone(),
            cfg.inference.timeout_secs,
        )
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    fn resolve_api_key(&self) -> Option<String> {
        let env_name = self.api_key_env.as_deref()?.trim();
        if env_name.is_empty() {
            return None;
        }
        std::env::var(env_name)
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
    }

    fn api_key_hint(&self) -> String {
        match self.api_key_env.as_deref().map(str::trim) {
            Some(env_name) if !env_name.is_empty() && self.resolve_api_key().is_none() => {
                format!("; env var '{env_name}' is not set or empty")
            }
            _ => String::new(),
        }
    }

    pub fn chat_messages(req: &GenerateRequest) -> Vec<ChatMessage> {
        let mut out = Vec::with_capacity(req.messages.len() + 2);
        let starts_with_system = req.messages.first().is_some_and(|m| m.role == "system");
        if !starts_with_system {
            if let Some(sys) = &req.system_prompt {
                if !sys.trim().is_empty() {
                    out.push(ChatMessage::new("system", sys.clone()));
                }
            }
        }
        out.extend(req.messages.iter().cloned());

        let in_tool_continuation = out
            .last()
            .is_some_and(|m| m.role == "tool" || !m.tool_calls.is_empty());
        let prompt_matches_last = out
            .last()
            .is_some_and(|m| m.role == "user" && m.content == req.prompt);
        if !in_tool_continuation
            && !prompt_matches_last
            && (!req.prompt.is_empty() || out.is_empty())
        {
            out.push(ChatMessage::new("user", req.prompt.clone()));
        }
        out
    }

    fn serialize_messages(messages: &[ChatMessage]) -> Vec<serde_json::Value> {
        messages
            .iter()
            .map(|m| {
                if m.role == "tool" {
                    let mut obj = serde_json::json!({
                        "role": "tool",
                        "content": m.content,
                    });
                    if let Some(id) = &m.tool_call_id {
                        obj["tool_call_id"] = serde_json::Value::String(id.clone());
                    }
                    if let Some(name) = &m.name {
                        obj["name"] = serde_json::Value::String(name.clone());
                    }
                    obj
                } else if !m.tool_calls.is_empty() {
                    let calls: Vec<serde_json::Value> = m
                        .tool_calls
                        .iter()
                        .enumerate()
                        .map(|(idx, tc)| {
                            let id = tc.id.clone().unwrap_or_else(|| format!("call_{}", idx + 1));
                            serde_json::json!({
                                "id": id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": tc.arguments,
                                }
                            })
                        })
                        .collect();
                    let content = if m.content.is_empty() {
                        serde_json::Value::Null
                    } else {
                        serde_json::Value::String(m.content.clone())
                    };
                    serde_json::json!({
                        "role": m.role,
                        "content": content,
                        "tool_calls": calls,
                    })
                } else {
                    serde_json::json!({
                        "role": m.role,
                        "content": m.content,
                    })
                }
            })
            .collect()
    }

    pub fn build_chat_payload(&self, req: &GenerateRequest) -> serde_json::Value {
        let messages = Self::serialize_messages(&Self::chat_messages(req));
        let mut payload = serde_json::json!({
            "model": self.model,
            "messages": messages,
            "temperature": req.decoding.temperature,
            "top_p": req.decoding.top_p,
            "max_tokens": req.decoding.max_tokens,
        });
        if let Some(obj) = payload.as_object_mut() {
            if !req.tools.is_empty() {
                let tools_json: Vec<serde_json::Value> = req
                    .tools
                    .iter()
                    .map(|t| {
                        serde_json::json!({
                            "type": "function",
                            "function": {
                                "name": t.name,
                                "description": t.description,
                                "parameters": t.parameters,
                            }
                        })
                    })
                    .collect();
                obj.insert("tools".to_string(), serde_json::Value::Array(tools_json));
                obj.insert(
                    "tool_choice".to_string(),
                    serde_json::Value::String("auto".to_string()),
                );
            }
            if let Some(seed) = req.seed {
                obj.insert(
                    "seed".to_string(),
                    serde_json::json!(seed.wrapping_add(req.sample_idx as u64)),
                );
            }
            if req.decoding.request_logprobs {
                obj.insert("logprobs".to_string(), serde_json::Value::Bool(true));
            }
        }
        payload
    }

    pub fn parse_chat_response(body: &serde_json::Value) -> Result<GenerateResponse> {
        let choice = body
            .get("choices")
            .and_then(|v| v.as_array())
            .and_then(|arr| arr.first())
            .ok_or_else(|| anyhow::anyhow!("OpenAI-compat response missing choices[0]"))?;

        let message = choice
            .get("message")
            .ok_or_else(|| anyhow::anyhow!("OpenAI-compat response missing choices[0].message"))?;

        let content = message
            .get("content")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let reasoning = message
            .get("reasoning_content")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty());

        let raw_output = match reasoning {
            Some(r) if !content.contains("<think>") => format!("<think>{r}\n</think>\n{content}"),
            _ => content.to_string(),
        };

        let tool_calls = parse_tool_calls(message)?;
        let (mean_logprob, token_ids, token_logprobs) = parse_logprobs(choice);

        Ok(GenerateResponse {
            raw_output,
            tool_calls,
            mean_logprob,
            token_ids,
            token_logprobs,
        })
    }
}

fn parse_tool_calls(message: &serde_json::Value) -> Result<Vec<ToolCallRecord>> {
    let mut tool_calls = Vec::new();
    let Some(calls) = message.get("tool_calls").and_then(|v| v.as_array()) else {
        return Ok(tool_calls);
    };
    for call in calls {
        let Some(func) = call.get("function") else {
            continue;
        };
        let Some(name) = func.get("name").and_then(|v| v.as_str()) else {
            bail!("OpenAI-compat tool_call missing function.name");
        };
        let arguments = match func.get("arguments") {
            Some(serde_json::Value::String(s)) => s.clone(),
            Some(other) if !other.is_null() => {
                serde_json::to_string(other).context("failed to serialize tool_call arguments")?
            }
            _ => String::new(),
        };
        let id = call.get("id").and_then(|v| v.as_str()).map(str::to_string);
        tool_calls.push(ToolCallRecord {
            id,
            name: name.to_string(),
            arguments,
        });
    }
    Ok(tool_calls)
}

fn parse_logprobs(choice: &serde_json::Value) -> (Option<f64>, Option<Vec<u32>>, Option<Vec<f64>>) {
    let Some(items) = choice
        .get("logprobs")
        .and_then(|lp| lp.get("content"))
        .and_then(|c| c.as_array())
    else {
        return (None, None, None);
    };

    let mut logprobs = Vec::new();
    let mut ids = Vec::new();
    let mut all_have_ids = true;

    for item in items {
        let Some(lp) = item.get("logprob").and_then(|v| v.as_f64()) else {
            continue;
        };
        if !lp.is_finite() {
            continue;
        }
        logprobs.push(lp);

        let maybe_id = item
            .get("token_id")
            .or_else(|| item.get("id"))
            .and_then(|v| v.as_u64())
            .and_then(|id| u32::try_from(id).ok());
        if let Some(id) = maybe_id {
            ids.push(id);
        } else {
            all_have_ids = false;
        }
    }

    if logprobs.is_empty() {
        return (None, None, None);
    }

    let sum: f64 = logprobs.iter().sum();
    let mean = sum / logprobs.len() as f64;
    let token_ids = if all_have_ids && ids.len() == logprobs.len() {
        Some(ids)
    } else {
        None
    };

    (Some(mean), token_ids, Some(logprobs))
}

impl InferenceEngine for OpenAiCompatEngine {
    fn name(&self) -> &str {
        "openai_compat"
    }

    fn lora_capability(&self) -> LoraCapability {
        LoraCapability::None
    }

    fn health_check(&self) -> Result<()> {
        let url = format!("{}/models", self.base_url);
        let mut req = self.agent.get(&url);
        if let Some(key) = self.resolve_api_key() {
            req = req.header("Authorization", &format!("Bearer {key}"));
        }
        let _resp = req.call().with_context(|| {
            format!(
                "OpenAI-compat health check GET {url} failed (timeout={}s){}",
                self.timeout_secs,
                self.api_key_hint()
            )
        })?;
        Ok(())
    }

    fn generate(&self, req: &GenerateRequest) -> Result<GenerateResponse> {
        let url = format!("{}/chat/completions", self.base_url);
        let payload = self.build_chat_payload(req);
        let mut http_req = self.agent.post(&url);
        if let Some(key) = self.resolve_api_key() {
            http_req = http_req.header("Authorization", &format!("Bearer {key}"));
        }
        let mut resp = http_req.send_json(&payload).with_context(|| {
            format!(
                "OpenAI-compat POST {url} failed (timeout={}s){}",
                self.timeout_secs,
                self.api_key_hint()
            )
        })?;
        let body: serde_json::Value = resp
            .body_mut()
            .read_json()
            .with_context(|| format!("failed to parse JSON response from {url}"))?;
        Self::parse_chat_response(&body)
    }

    fn resume_after_training(&self, adapter_dir: Option<&Path>) -> Result<()> {
        let _ = adapter_dir;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::InferenceConfig;
    use crate::types::Task;

    fn sample_task() -> Task {
        Task {
            id: "task-1".to_string(),
            domain: Default::default(),
            prompt: "What is 2+2?".to_string(),
            system_prompt: Some("Answer directly.".to_string()),
            messages: vec![
                ChatMessage::new("user", "Hi"),
                ChatMessage::new("assistant", "Hello!"),
            ],
            tools: vec![],
            constraints: Default::default(),
            sandbox: None,
            metadata: serde_json::Value::Null,
        }
    }

    #[test]
    fn build_chat_payload_train_vs_eval_and_messages() {
        let engine = OpenAiCompatEngine::new("http://127.0.0.1:8080/v1/", "qwen-test", None, 30);
        assert_eq!(engine.base_url(), "http://127.0.0.1:8080/v1");

        let cfg = InferenceConfig::default();
        let task = sample_task();

        let eval_req = GenerateRequest::from_task(&task, &cfg, 0, true);
        let eval_payload = engine.build_chat_payload(&eval_req);
        assert_eq!(eval_payload["model"], "qwen-test");
        assert_eq!(eval_payload["temperature"], 0.0);
        assert!(eval_payload.get("logprobs").is_none());
        assert!(eval_payload.get("extra_body").is_none());
        assert!(eval_payload.get("presence_penalty").is_none());
        assert!(eval_payload.get("repetition_penalty").is_none());

        let msgs = eval_payload["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 4);
        assert_eq!(msgs[0]["role"], "system");
        assert_eq!(msgs[0]["content"], "Answer directly.");
        assert_eq!(msgs[1]["role"], "user");
        assert_eq!(msgs[2]["role"], "assistant");
        assert_eq!(msgs[3]["role"], "user");
        assert_eq!(msgs[3]["content"], "What is 2+2?");

        let mut train_req = GenerateRequest::from_task(&task, &cfg, 2, false);
        train_req.seed = Some(100);
        let train_payload = engine.build_chat_payload(&train_req);
        assert_eq!(train_payload["temperature"], cfg.temperature);
        assert_eq!(train_payload["logprobs"], serde_json::Value::Bool(true));
        assert_eq!(train_payload["seed"], 102);
    }

    #[test]
    fn parse_chat_response_reasoning_tool_calls_and_logprobs() {
        let body = serde_json::json!({
            "choices": [{
                "message": {
                    "reasoning_content": "First compute 2+2",
                    "content": "4",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "calc",
                                "arguments": {"expr": "2+2"}
                            }
                        },
                        {
                            "function": {
                                "name": "echo",
                                "arguments": "{\"text\":\"done\"}"
                            }
                        }
                    ]
                },
                "logprobs": {
                    "content": [
                        {"token": "4", "logprob": -0.2, "token_id": 19},
                        {"token": "\n", "logprob": -0.4, "id": 198}
                    ]
                }
            }]
        });

        let resp = OpenAiCompatEngine::parse_chat_response(&body).unwrap();
        assert_eq!(resp.raw_output, "<think>First compute 2+2\n</think>\n4");
        assert_eq!(resp.tool_calls.len(), 2);
        assert_eq!(resp.tool_calls[0].name, "calc");
        assert_eq!(resp.tool_calls[0].arguments, r#"{"expr":"2+2"}"#);
        assert_eq!(resp.tool_calls[1].name, "echo");
        assert_eq!(resp.tool_calls[1].arguments, r#"{"text":"done"}"#);
        assert_eq!(resp.token_ids, Some(vec![19, 198]));
        assert_eq!(resp.token_logprobs, Some(vec![-0.2, -0.4]));
        let mean = resp.mean_logprob.unwrap();
        assert!((mean - (-0.3)).abs() < 1e-12);

        let rollout = resp.into_rollout("task-1", "What is 2+2?");
        assert_eq!(rollout.think_text.as_deref(), Some("First compute 2+2"));
        assert_eq!(rollout.answer_text, "4");
        assert_eq!(rollout.token_logprobs, Some(vec![-0.2, -0.4]));
    }

    #[test]
    fn from_config_prefers_inference_model_override() {
        let mut cfg = HoneConfig::default();
        cfg.model.name = "Qwen/Qwen2.5-7B-Instruct".to_string();
        cfg.inference.base_url = "https://openrouter.ai/api/v1/".to_string();

        let fallback = OpenAiCompatEngine::from_config(&cfg);
        assert_eq!(fallback.base_url(), "https://openrouter.ai/api/v1");
        assert_eq!(fallback.model(), "Qwen/Qwen2.5-7B-Instruct");

        cfg.inference.model = Some("qwen/qwen-2.5-7b-instruct".to_string());
        let overridden = OpenAiCompatEngine::from_config(&cfg);
        assert_eq!(overridden.model(), "qwen/qwen-2.5-7b-instruct");
    }

    #[test]
    fn loopback_health_check_and_generate_roundtrip() {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let handle = std::thread::spawn(move || {
            let mut seen = Vec::new();
            for reply in [
                r#"{"data":[{"id":"demo-api-model"}]}"#,
                r#"{"choices":[{"message":{"content":"ok"}}]}"#,
            ] {
                let (mut stream, _) = listener.accept().unwrap();
                let mut raw = Vec::new();
                let mut buf = [0u8; 4096];
                let header_end = loop {
                    let n = stream.read(&mut buf).unwrap();
                    assert!(n > 0, "unexpected EOF while reading headers");
                    raw.extend_from_slice(&buf[..n]);
                    if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                        break pos + 4;
                    }
                };
                let headers = String::from_utf8_lossy(&raw[..header_end]);
                let content_len = headers
                    .lines()
                    .find_map(|line| {
                        let (k, v) = line.split_once(':')?;
                        k.eq_ignore_ascii_case("content-length")
                            .then(|| v.trim().parse::<usize>().ok())
                            .flatten()
                    })
                    .unwrap_or(0);
                while raw.len() < header_end + content_len {
                    let n = stream.read(&mut buf).unwrap();
                    assert!(n > 0, "unexpected EOF while reading body");
                    raw.extend_from_slice(&buf[..n]);
                }
                seen.push(String::from_utf8_lossy(&raw).into_owned());
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    reply.len(),
                    reply
                );
                stream.write_all(resp.as_bytes()).unwrap();
            }
            seen
        });

        let engine =
            OpenAiCompatEngine::new(format!("http://{addr}/v1"), "demo-api-model", None, 10);
        engine.health_check().unwrap();

        let cfg = InferenceConfig::default();
        let req = GenerateRequest::from_task(&sample_task(), &cfg, 0, true);
        let res = engine.generate(&req).unwrap();
        assert_eq!(res.raw_output, "ok");

        let requests = handle.join().unwrap();
        assert_eq!(requests.len(), 2);
        assert!(requests[0].starts_with("GET /v1/models HTTP/1.1"));
        assert!(requests[1].starts_with("POST /v1/chat/completions HTTP/1.1"));
        assert!(requests[1].contains("demo-api-model"));
    }

    #[test]
    fn parse_chat_response_missing_logprobs_returns_none() {
        let body = serde_json::json!({
            "choices": [{
                "message": {
                    "content": "plain reply"
                }
            }]
        });

        let resp = OpenAiCompatEngine::parse_chat_response(&body).unwrap();
        assert_eq!(resp.raw_output, "plain reply");
        assert!(resp.mean_logprob.is_none());
        assert!(resp.token_ids.is_none());
        assert!(resp.token_logprobs.is_none());
    }

    #[test]
    fn build_chat_payload_includes_tools_and_preserves_tool_turns() {
        let engine = OpenAiCompatEngine::new("http://127.0.0.1:8080/v1", "qwen", None, 30);
        let mut task = sample_task();
        task.tools = vec![crate::types::ToolDefinition {
            name: "lookup".into(),
            description: "Lookup a key".into(),
            parameters: serde_json::json!({"type": "object", "properties": {"key": {"type": "string"}}}),
            mock_result: None,
            exec_cmd: None,
        }];
        task.messages = vec![
            ChatMessage::new("user", "Find foo"),
            ChatMessage::assistant_tool_calls(
                "",
                vec![ToolCallRecord {
                    id: Some("call_42".into()),
                    name: "lookup".into(),
                    arguments: r#"{"key":"foo"}"#.into(),
                }],
            ),
            ChatMessage::tool_result("call_42", "lookup", r#"{"value":"bar"}"#),
        ];
        let req = GenerateRequest::from_task(&task, &InferenceConfig::default(), 0, true);
        let payload = engine.build_chat_payload(&req);
        assert_eq!(payload["tool_choice"], "auto");
        assert_eq!(payload["tools"][0]["type"], "function");
        assert_eq!(payload["tools"][0]["function"]["name"], "lookup");
        let msgs = payload["messages"].as_array().unwrap();
        // system + user + assistant(tool_calls) + tool (must NOT append req.prompt again!)
        assert_eq!(msgs.len(), 4);
        assert_eq!(msgs[2]["tool_calls"][0]["id"], "call_42");
        assert!(msgs[2]["content"].is_null());
        assert_eq!(msgs[3]["role"], "tool");
        assert_eq!(msgs[3]["tool_call_id"], "call_42");
    }
}
