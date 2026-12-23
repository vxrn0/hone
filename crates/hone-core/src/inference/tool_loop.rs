use std::io::{Read, Write};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use serde_json::Value;

use crate::config::InferenceConfig;
use crate::inference::{GenerateRequest, InferenceEngine};
use crate::types::{
    estimate_tokens, split_think_and_answer, ChatMessage, Rollout, Task, TaskDomain,
    ToolCallRecord, ToolDefinition,
};

pub const DEFAULT_MAX_TURNS: usize = 6;
pub const DEFAULT_MAX_TOTAL_TOOL_CALLS: usize = 16;
const DEFAULT_TOOL_TIMEOUT: Duration = Duration::from_secs(15);
const MAX_TOOL_PIPE_BYTES: usize = 256 * 1024;

fn spawn_bounded_reader<R: Read + Send + 'static>(
    mut reader: R,
    limit: usize,
) -> thread::JoinHandle<Vec<u8>> {
    thread::spawn(move || {
        let mut buf = Vec::new();
        let mut chunk = [0u8; 4096];
        while let Ok(n) = reader.read(&mut chunk) {
            if n == 0 {
                break;
            }
            if buf.len() < limit {
                let take = (limit - buf.len()).min(n);
                buf.extend_from_slice(&chunk[..take]);
            }
        }
        buf
    })
}

/// Executes tool calls requested by the model during multi-turn `tool_use` rollouts.
pub trait ToolExecutor: Send + Sync {
    fn execute(&self, def: Option<&ToolDefinition>, call: &ToolCallRecord) -> Result<String>;
}

/// Default executor supporting `exec_cmd` shell hooks, `mock_result` fixtures, and JSON echo fallback.
#[derive(Debug, Clone)]
pub struct DefaultToolExecutor {
    timeout: Duration,
}

impl Default for DefaultToolExecutor {
    fn default() -> Self {
        Self {
            timeout: DEFAULT_TOOL_TIMEOUT,
        }
    }
}

impl DefaultToolExecutor {
    pub fn with_timeout(timeout: Duration) -> Self {
        Self { timeout }
    }

    fn run_exec_cmd(&self, cmd_str: &str, call: &ToolCallRecord) -> Result<String> {
        let mut cmd = if cfg!(windows) {
            let mut c = Command::new("cmd");
            c.args(["/C", cmd_str]);
            c
        } else {
            let mut c = Command::new("sh");
            c.args(["-c", cmd_str]);
            c
        };
        cmd.env("HONE_TOOL_NAME", &call.name)
            .env("HONE_TOOL_ARGS", &call.arguments)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = cmd
            .spawn()
            .with_context(|| format!("failed to spawn tool exec_cmd for '{}'", call.name))?;

        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(call.arguments.as_bytes());
        }

        let stdout_handle = child
            .stdout
            .take()
            .map(|s| spawn_bounded_reader(s, MAX_TOOL_PIPE_BYTES));
        let stderr_handle = child
            .stderr
            .take()
            .map(|s| spawn_bounded_reader(s, MAX_TOOL_PIPE_BYTES));

        let start = Instant::now();
        let (status, timed_out) = loop {
            match child.try_wait()? {
                Some(status) => break (Some(status), false),
                None if start.elapsed() >= self.timeout => {
                    let _ = child.kill();
                    let _ = child.wait();
                    break (None, true);
                }
                None => thread::sleep(Duration::from_millis(20)),
            }
        };

        let stdout_bytes = stdout_handle
            .and_then(|h| h.join().ok())
            .unwrap_or_default();
        let stderr_bytes = stderr_handle
            .and_then(|h| h.join().ok())
            .unwrap_or_default();

        if timed_out {
            return Ok(serde_json::json!({
                "error": format!("tool '{}' timed out after {}s", call.name, self.timeout.as_secs())
            })
            .to_string());
        }

        let stdout = String::from_utf8_lossy(&stdout_bytes).trim().to_string();
        let stderr = String::from_utf8_lossy(&stderr_bytes).trim().to_string();
        let status = status.expect("non-timeout exit must have status");

        if status.success() {
            Ok(if stdout.is_empty() {
                "{}".to_string()
            } else {
                stdout
            })
        } else {
            Ok(serde_json::json!({
                "error": format!("tool '{}' exited with status {}", call.name, status),
                "stdout": stdout,
                "stderr": stderr,
            })
            .to_string())
        }
    }
}

impl ToolExecutor for DefaultToolExecutor {
    fn execute(&self, def: Option<&ToolDefinition>, call: &ToolCallRecord) -> Result<String> {
        let Some(def) = def else {
            return Ok(serde_json::json!({
                "error": format!("unknown tool '{}'", call.name)
            })
            .to_string());
        };

        if let Some(cmd_str) = def.exec_cmd.as_deref().filter(|s| !s.trim().is_empty()) {
            return self.run_exec_cmd(cmd_str, call);
        }

        if let Some(mock) = &def.mock_result {
            return Ok(mock.clone());
        }

        let parsed_args = serde_json::from_str::<Value>(&call.arguments)
            .unwrap_or(Value::String(call.arguments.clone()));
        Ok(serde_json::json!({
            "status": "ok",
            "tool": call.name,
            "arguments": parsed_args,
        })
        .to_string())
    }
}

/// Runs a single-turn or multi-turn agentic rollout depending on whether the task defines tools.
pub fn run_task_rollout(
    task: &Task,
    cfg: &InferenceConfig,
    sample_idx: usize,
    is_eval: bool,
    engine: &dyn InferenceEngine,
    executor: &dyn ToolExecutor,
) -> Result<Rollout> {
    let mut req = GenerateRequest::from_task(task, cfg, sample_idx, is_eval);
    let is_agentic = task.domain == TaskDomain::ToolUse || !task.tools.is_empty();
    if !is_agentic {
        return Ok(engine.generate(&req)?.into_rollout(&task.id, &task.prompt));
    }

    let max_turns = task
        .constraints
        .max_turns
        .unwrap_or(DEFAULT_MAX_TURNS)
        .max(1);
    let max_calls = task
        .constraints
        .max_tool_calls
        .map(|m| m.saturating_add(4))
        .unwrap_or(DEFAULT_MAX_TOTAL_TOOL_CALLS)
        .max(1);

    let mut transcript = initial_transcript(task);
    req.messages = transcript.clone();

    let mut all_tool_calls: Vec<ToolCallRecord> = Vec::new();
    let mut turns = 0usize;
    let mut final_raw_output = String::new();
    let mut logprob_sum = 0.0_f64;
    let mut logprob_count = 0usize;
    let mut all_token_ids: Vec<u32> = Vec::new();
    let mut have_all_ids = true;
    let mut all_token_logprobs: Vec<f64> = Vec::new();

    for turn_idx in 0..max_turns {
        let resp = engine.generate(&req)?;
        turns += 1;

        if let Some(t_lps) = &resp.token_logprobs {
            for &lp in t_lps {
                if lp.is_finite() {
                    logprob_sum += lp;
                    logprob_count += 1;
                    all_token_logprobs.push(lp);
                }
            }
        } else if let Some(mean) = resp.mean_logprob {
            if mean.is_finite() {
                logprob_sum += mean;
                logprob_count += 1;
            }
        }
        if let Some(ids) = &resp.token_ids {
            all_token_ids.extend_from_slice(ids);
        } else {
            have_all_ids = false;
        }

        final_raw_output = resp.raw_output.clone();

        if resp.tool_calls.is_empty() {
            transcript.push(ChatMessage::new("assistant", &resp.raw_output));
            break;
        }

        let normalized_calls: Vec<ToolCallRecord> = resp
            .tool_calls
            .into_iter()
            .enumerate()
            .map(|(call_idx, mut tc)| {
                if tc.id.is_none() {
                    tc.id = Some(format!("call_t{}_{}", turn_idx + 1, call_idx + 1));
                }
                tc
            })
            .collect();

        let assistant_msg =
            ChatMessage::assistant_tool_calls(&resp.raw_output, normalized_calls.clone());
        transcript.push(assistant_msg.clone());
        req.messages.push(assistant_msg);

        let mut hit_call_cap = false;
        for call in &normalized_calls {
            all_tool_calls.push(call.clone());
            let def = task.tools.iter().find(|t| t.name == call.name);
            let tool_out = executor.execute(def, call)?;
            let call_id = call
                .id
                .clone()
                .unwrap_or_else(|| format!("call_t{}", turn_idx + 1));
            let tool_msg = ChatMessage::tool_result(call_id, &call.name, tool_out);
            transcript.push(tool_msg.clone());
            req.messages.push(tool_msg);

            if all_tool_calls.len() >= max_calls {
                hit_call_cap = true;
                break;
            }
        }

        if hit_call_cap {
            break;
        }
    }

    let (think_text, answer_text, _unclosed) = split_think_and_answer(&final_raw_output);
    let think_tokens = think_text.as_deref().map_or(0, estimate_tokens);
    let answer_tokens = estimate_tokens(&answer_text);
    let mean_logprob = (logprob_count > 0).then_some(logprob_sum / logprob_count as f64);
    let token_ids = (have_all_ids && !all_token_ids.is_empty()).then_some(all_token_ids);
    let token_logprobs = (!all_token_logprobs.is_empty()).then_some(all_token_logprobs);

    Ok(Rollout {
        task_id: task.id.clone(),
        prompt: task.prompt.clone(),
        raw_output: final_raw_output,
        think_text,
        answer_text,
        tool_calls: all_tool_calls,
        turns,
        transcript,
        think_tokens,
        answer_tokens,
        mean_logprob,
        token_ids,
        token_logprobs,
    })
}

fn initial_transcript(task: &Task) -> Vec<ChatMessage> {
    let mut out = Vec::with_capacity(task.messages.len() + 2);
    let starts_with_system = task.messages.first().is_some_and(|m| m.role == "system");
    if !starts_with_system {
        if let Some(sys) = &task.system_prompt {
            if !sys.trim().is_empty() {
                out.push(ChatMessage::new("system", sys.clone()));
            }
        }
    }
    out.extend(task.messages.iter().cloned());
    let prompt_matches_last = out
        .last()
        .is_some_and(|m| m.role == "user" && m.content == task.prompt);
    if !prompt_matches_last && (!task.prompt.is_empty() || out.is_empty()) {
        out.push(ChatMessage::new("user", task.prompt.clone()));
    }
    out
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;
    use crate::inference::{GenerateResponse, LoraCapability};
    use crate::types::TaskConstraints;

    struct ScriptedToolEngine {
        replies: Mutex<Vec<GenerateResponse>>,
        seen_messages: Mutex<Vec<Vec<ChatMessage>>>,
    }

    impl ScriptedToolEngine {
        fn new(replies: Vec<GenerateResponse>) -> Self {
            Self {
                replies: Mutex::new(replies),
                seen_messages: Mutex::new(Vec::new()),
            }
        }
    }

    impl InferenceEngine for ScriptedToolEngine {
        fn name(&self) -> &str {
            "scripted"
        }

        fn lora_capability(&self) -> LoraCapability {
            LoraCapability::None
        }

        fn health_check(&self) -> Result<()> {
            Ok(())
        }

        fn generate(&self, req: &GenerateRequest) -> Result<GenerateResponse> {
            self.seen_messages
                .lock()
                .unwrap()
                .push(req.messages.clone());
            Ok(self.replies.lock().unwrap().remove(0))
        }
    }

    fn tool_task(tool: ToolDefinition) -> Task {
        Task {
            id: "agent_1".into(),
            domain: TaskDomain::ToolUse,
            prompt: "What is the weather in Tokyo?".into(),
            system_prompt: Some("Use tools when needed.".into()),
            messages: vec![],
            tools: vec![tool],
            constraints: TaskConstraints {
                max_turns: Some(4),
                required_tools: vec!["get_weather".into()],
                ..Default::default()
            },
            sandbox: None,
            metadata: Value::Null,
        }
    }

    #[test]
    fn multi_turn_loop_executes_tool_and_completes_on_turn_two() {
        let engine = ScriptedToolEngine::new(vec![
            GenerateResponse {
                raw_output: String::new(),
                tool_calls: vec![ToolCallRecord {
                    id: Some("call_1".into()),
                    name: "get_weather".into(),
                    arguments: r#"{"city":"Tokyo"}"#.into(),
                }],
                mean_logprob: Some(-0.2),
                token_ids: Some(vec![1, 2]),
                token_logprobs: Some(vec![-0.1, -0.3]),
            },
            GenerateResponse {
                raw_output: "<think>got weather</think>\nSunny 22C".into(),
                tool_calls: vec![],
                mean_logprob: Some(-0.4),
                token_ids: Some(vec![3, 4]),
                token_logprobs: Some(vec![-0.4, -0.4]),
            },
        ]);

        let task = tool_task(ToolDefinition {
            name: "get_weather".into(),
            description: "Fetch weather for a city".into(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": { "city": { "type": "string" } },
                "required": ["city"]
            }),
            mock_result: Some(r#"{"temp_c":22,"cond":"sunny"}"#.into()),
            exec_cmd: None,
        });

        let rollout = run_task_rollout(
            &task,
            &InferenceConfig::default(),
            0,
            true,
            &engine,
            &DefaultToolExecutor::default(),
        )
        .unwrap();

        assert_eq!(rollout.turns, 2);
        assert_eq!(rollout.tool_calls.len(), 1);
        assert_eq!(rollout.answer_text, "Sunny 22C");
        assert_eq!(rollout.token_ids, Some(vec![1, 2, 3, 4]));
        assert_eq!(rollout.transcript.len(), 5);
        assert_eq!(rollout.transcript[2].role, "assistant");
        assert_eq!(rollout.transcript[2].tool_calls.len(), 1);
        assert_eq!(rollout.transcript[3].role, "tool");
        assert_eq!(
            rollout.transcript[3].tool_call_id.as_deref(),
            Some("call_1")
        );
        assert!(rollout.transcript[3].content.contains("sunny"));

        let seen = engine.seen_messages.lock().unwrap();
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[0].len(), 2);
        assert_eq!(seen[1].len(), 4);
        assert_eq!(seen[1][3].role, "tool");
    }

    #[cfg(unix)]
    #[test]
    fn default_executor_runs_exec_cmd_with_stdin_json() {
        let def = ToolDefinition {
            name: "echo_args".into(),
            description: "Echoes stdin".into(),
            parameters: serde_json::json!({"type": "object"}),
            mock_result: None,
            exec_cmd: Some("cat".into()),
        };
        let call = ToolCallRecord {
            id: Some("c1".into()),
            name: "echo_args".into(),
            arguments: r#"{"x":7}"#.into(),
        };
        let out = DefaultToolExecutor::default()
            .execute(Some(&def), &call)
            .unwrap();
        assert_eq!(out, r#"{"x":7}"#);
    }
}
