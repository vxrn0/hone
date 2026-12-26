use std::path::{Path, PathBuf};
use std::sync::Mutex;

use anyhow::Result;

use crate::inference::{GenerateRequest, GenerateResponse, InferenceEngine, LoraCapability};
use crate::types::ToolCallRecord;

const ADAPTER_MARKER_FILES: &[&str] = &[
    "adapter_model.safetensors",
    "adapter_config.json",
    "adapters.safetensors",
];

/// Deterministic in-process inference simulator for CI and offline testing.
#[derive(Debug)]
pub struct MockInferenceEngine {
    active_adapter: Mutex<Option<PathBuf>>,
    force_regress: bool,
}

impl MockInferenceEngine {
    pub fn new(initial_adapter: Option<PathBuf>) -> Self {
        let force_regress = std::env::var("HONE_MOCK_REGRESS")
            .ok()
            .is_some_and(|v| v.trim() == "1");
        Self::with_regress(initial_adapter, force_regress)
    }

    pub fn with_regress(initial_adapter: Option<PathBuf>, force_regress: bool) -> Self {
        Self {
            active_adapter: Mutex::new(initial_adapter),
            force_regress,
        }
    }

    pub fn active_adapter(&self) -> Option<PathBuf> {
        self.active_adapter
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    fn adapter_is_loaded(path: &Path) -> bool {
        if path.is_file() {
            return true;
        }
        if path.is_dir() {
            return ADAPTER_MARKER_FILES
                .iter()
                .any(|name| path.join(name).is_file());
        }
        false
    }

    fn fnv1a64(input: &str) -> u64 {
        const OFFSET_BASIS: u64 = 0xcbf29ce484222325;
        const PRIME: u64 = 0x100000001b3;
        let mut hash = OFFSET_BASIS;
        for byte in input.as_bytes() {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(PRIME);
        }
        hash
    }

    fn should_succeed(&self, req: &GenerateRequest) -> bool {
        if self.force_regress {
            return false;
        }
        if let Some(adapter) = self.active_adapter() {
            if Self::adapter_is_loaded(&adapter) {
                return true;
            }
        }
        let hash = Self::fnv1a64(&req.task_id);
        if req.is_eval {
            hash.is_multiple_of(2)
        } else {
            hash.wrapping_add(req.sample_idx as u64).is_multiple_of(2)
        }
    }

    fn synthesize_output(prompt: &str, good: bool) -> (String, Vec<ToolCallRecord>) {
        let lower = prompt.to_ascii_lowercase();
        let is_json = lower.contains("json");
        let is_tag = lower.contains("<answer>") || lower.contains("answer tag");
        let is_code = lower.contains("python")
            || lower.contains("code")
            || lower.contains("function")
            || lower.contains("```");

        if good {
            let body = if is_json {
                r#"{"status":"ok","answer":"42"}"#
            } else if is_tag {
                "<answer>42</answer>"
            } else if is_code {
                "```python\ndef solve():\n    return 42\n```"
            } else {
                "42"
            };
            (
                format!("<think>check requirements</think>\n{body}"),
                Vec::new(),
            )
        } else {
            let broken = if is_json {
                r#"{"status": "ok", "answer":"#
            } else if is_tag {
                "<answer>42"
            } else if is_code {
                "```python\ndef solve(:\n    pass"
            } else {
                "42"
            };
            let duplicate_call = ToolCallRecord {
                id: Some("mock_dup".to_string()),
                name: "read_file".to_string(),
                arguments: r#"{"path":"main.py"}"#.to_string(),
            };
            (
                format!("Here is the answer:\n<think>working\n{broken}"),
                vec![duplicate_call.clone(), duplicate_call],
            )
        }
    }
}

impl InferenceEngine for MockInferenceEngine {
    fn name(&self) -> &str {
        "mock"
    }

    fn lora_capability(&self) -> LoraCapability {
        LoraCapability::RestartWithAdapterDir
    }

    fn health_check(&self) -> Result<()> {
        Ok(())
    }

    fn generate(&self, req: &GenerateRequest) -> Result<GenerateResponse> {
        let prompt_lower = req.prompt.to_ascii_lowercase();
        if prompt_lower.contains("propose harness edits") {
            return Ok(GenerateResponse {
                raw_output: r#"[{"kind":"system_prompt_hint","value":"Verify exact output format and schema constraints before responding.","rationale":"reduces formatting failures"}]"#.to_string(),
                tool_calls: Vec::new(),
                mean_logprob: Some(-0.1),
                token_ids: Some(vec![1, 2, 3]),
                token_logprobs: Some(vec![-0.1, -0.1, -0.1]),
            });
        }
        if prompt_lower.contains("distill a reusable skill") {
            return Ok(GenerateResponse {
                raw_output: r#"{"kind":"heuristic","title":"Strict format check","content":"Verify required keys and close think tags before emitting output.","tags":["format","schema"]}"#.to_string(),
                tool_calls: Vec::new(),
                mean_logprob: Some(-0.1),
                token_ids: Some(vec![1, 2, 3]),
                token_logprobs: Some(vec![-0.1, -0.1, -0.1]),
            });
        }
        if prompt_lower.contains("compress the reasoning trace") {
            return Ok(GenerateResponse {
                raw_output: "<think>Verify constraints and compute final result directly.</think>"
                    .to_string(),
                tool_calls: Vec::new(),
                mean_logprob: Some(-0.1),
                token_ids: Some(vec![1, 2, 3]),
                token_logprobs: Some(vec![-0.1, -0.1, -0.1]),
            });
        }
        if prompt_lower.contains("propose one novel") {
            let lower = prompt_lower;
            let id = &req.task_id;
            let body = if lower.contains("domain reasoning") {
                format!(
                    r#"{{"prompt":"Compute the value for {id} and wrap it in <answer>...</answer>.","expected_answer":"42"}}"#
                )
            } else if lower.contains("domain code") {
                format!(
                    r#"{{"prompt":"Write a Python function solve() returning 42 (variant {id}).","test_code":"assert solve() == 42"}}"#
                )
            } else if lower.contains("domain tooluse") {
                format!(
                    r#"{{"prompt":"Use get_weather to fetch Tokyo weather (variant {id}).","tools":[{{"name":"get_weather","description":"Fetch weather","parameters":{{"type":"object","properties":{{"city":{{"type":"string"}}}}}},"mock_result":"{{\"temp_c\":22}}"}}],"required_tools":["get_weather"]}}"#
                )
            } else {
                format!(
                    r#"{{"prompt":"Return a JSON object with status and answer fields (variant {id}).","required_keys":["status","answer"]}}"#
                )
            };
            return Ok(GenerateResponse {
                raw_output: format!("<think>design task</think>\n{body}"),
                tool_calls: Vec::new(),
                mean_logprob: Some(-0.1),
                token_ids: Some(vec![1, 2, 3]),
                token_logprobs: Some(vec![-0.1, -0.1, -0.1]),
            });
        }
        let good = self.should_succeed(req);
        let (mut raw_output, mut tool_calls) = Self::synthesize_output(&req.prompt, good);

        if !req.tools.is_empty() && good {
            let saw_tool_result = req.messages.iter().any(|m| m.role == "tool");
            if !saw_tool_result {
                raw_output = String::new();
                tool_calls = vec![ToolCallRecord {
                    id: Some("mock_call_1".to_string()),
                    name: req.tools[0].name.clone(),
                    arguments: "{}".to_string(),
                }];
            } else {
                raw_output = "<think>reviewed tool result</think>\n42".to_string();
                tool_calls.clear();
            }
        }

        let (mean_logprob, token_ids, token_logprobs) = if req.decoding.request_logprobs {
            if good {
                (Some(-0.30), Some(vec![1, 2]), Some(vec![-0.25, -0.35]))
            } else {
                (Some(-0.85), Some(vec![1, 2]), Some(vec![-0.80, -0.90]))
            }
        } else {
            (None, None, None)
        };

        Ok(GenerateResponse {
            raw_output,
            tool_calls,
            mean_logprob,
            token_ids,
            token_logprobs,
        })
    }

    fn prepare_for_training(&self) -> Result<()> {
        Ok(())
    }

    fn resume_after_training(&self, adapter_dir: Option<&Path>) -> Result<()> {
        let mut guard = self
            .active_adapter
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        *guard = adapter_dir.map(Path::to_path_buf);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::DecodingParams;
    use std::fs;
    use tempfile::TempDir;

    fn sample_req(
        task_id: &str,
        sample_idx: usize,
        is_eval: bool,
        request_logprobs: bool,
    ) -> GenerateRequest {
        GenerateRequest {
            task_id: task_id.to_string(),
            prompt: "Return JSON with status and answer".to_string(),
            system_prompt: None,
            messages: vec![],
            tools: vec![],
            decoding: DecodingParams {
                temperature: 0.7,
                top_p: 0.9,
                max_tokens: 128,
                samples: 1,
                request_logprobs,
            },
            sample_idx,
            seed: None,
            is_eval,
        }
    }

    #[test]
    fn baseline_train_has_within_group_variance() {
        let engine = MockInferenceEngine::with_regress(None, false);
        let outputs: Vec<GenerateResponse> = (0..4)
            .map(|idx| {
                engine
                    .generate(&sample_req("task-1", idx, false, true))
                    .unwrap()
            })
            .collect();

        let good_count = outputs.iter().filter(|r| r.tool_calls.is_empty()).count();
        let bad_count = outputs.iter().filter(|r| !r.tool_calls.is_empty()).count();
        assert_eq!(good_count, 2);
        assert_eq!(bad_count, 2);
    }

    #[test]
    fn adapter_load_improves_outputs_and_rollback_reverts() {
        let engine = MockInferenceEngine::with_regress(None, false);
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("adapter_config.json"), "{}").unwrap();

        engine.resume_after_training(Some(dir.path())).unwrap();
        assert_eq!(engine.active_adapter().as_deref(), Some(dir.path()));

        for idx in 0..4 {
            let resp = engine
                .generate(&sample_req("task-1", idx, false, false))
                .unwrap();
            assert!(resp.tool_calls.is_empty());
            assert!(resp.raw_output.contains(r#"{"status":"ok","answer":"42"}"#));
        }

        engine.resume_after_training(None).unwrap();
        assert!(engine.active_adapter().is_none());
        let reverted: Vec<_> = (0..4)
            .map(|idx| {
                engine
                    .generate(&sample_req("task-1", idx, false, false))
                    .unwrap()
            })
            .collect();
        assert!(reverted.iter().any(|r| !r.tool_calls.is_empty()));
    }

    #[test]
    fn force_regress_always_degrades_outputs() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("adapters.safetensors"), "weights").unwrap();
        let engine = MockInferenceEngine::with_regress(Some(dir.path().to_path_buf()), true);

        for idx in 0..4 {
            let resp = engine
                .generate(&sample_req("task-2", idx, true, true))
                .unwrap();
            assert!(!resp.tool_calls.is_empty());
            assert!(resp.raw_output.starts_with("Here is the answer:"));
            assert_eq!(resp.mean_logprob, Some(-0.85));
        }
    }

    #[test]
    fn respects_request_logprobs_flag() {
        let engine = MockInferenceEngine::with_regress(None, false);

        let no_lp = engine
            .generate(&sample_req("task-1", 0, true, false))
            .unwrap();
        assert_eq!(no_lp.mean_logprob, None);
        assert_eq!(no_lp.token_ids, None);
        assert_eq!(no_lp.token_logprobs, None);

        let with_lp = engine
            .generate(&sample_req("task-1", 0, true, true))
            .unwrap();
        assert!(with_lp.mean_logprob.is_some());
        assert!(with_lp.token_ids.is_some());
        assert!(with_lp.token_logprobs.is_some());
    }
}
