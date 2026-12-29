#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::Serialize;

use crate::protocol::{
    write_atomic_bytes, BatchItem, ChatMessage, PreferencePair, ToolCallRecord, TrainBatch,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SftFormat {
    ChatMl,
    ShareGpt,
    Alpaca,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DpoFormat {
    Text,
    Messages,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportSummary {
    pub path: PathBuf,
    pub samples_written: usize,
    pub skipped: usize,
}

#[derive(Serialize)]
struct ShareGptTurn<'a> {
    from: &'a str,
    value: &'a str,
}

#[derive(Serialize)]
struct DpoTextRecord<'a> {
    prompt: &'a str,
    chosen: &'a str,
    rejected: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    system: Option<&'a str>,
}

#[derive(Serialize)]
struct DpoMessagesRecord {
    prompt: Vec<ChatMessage>,
    chosen: [ChatMessage; 1],
    rejected: [ChatMessage; 1],
}

#[derive(Serialize)]
struct RlItemRecord<'a> {
    task_id: &'a str,
    group_id: Option<&'a str>,
    prompt: &'a str,
    messages: Vec<ChatMessage>,
    response: &'a str,
    reward: f64,
    advantage: f64,
    hard_pass: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    mean_logprob: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    token_ids: Option<&'a [u32]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    token_logprobs: Option<&'a [f64]>,
}

#[derive(Serialize)]
struct RlPromptRecord<'a> {
    task_id: &'a str,
    prompt: &'a str,
    messages: Vec<ChatMessage>,
    reference_response: Option<&'a str>,
}

/// Build canonical prompt messages preserving `system_prompt` and existing turns.
pub fn build_prompt_messages(
    system_prompt: Option<&str>,
    messages: &[ChatMessage],
    prompt: &str,
) -> Vec<ChatMessage> {
    let mut out = Vec::with_capacity(messages.len() + 2);
    let has_leading_system = messages.first().is_some_and(|m| m.role == "system");
    if !has_leading_system {
        if let Some(sys) = system_prompt.filter(|s| !s.trim().is_empty()) {
            out.push(ChatMessage::new("system", sys.to_string()));
        }
    }
    out.extend(messages.iter().cloned());
    let has_tool_transcript = messages
        .iter()
        .any(|m| m.role == "tool" || !m.tool_calls.is_empty());
    let prompt_already_present = if has_tool_transcript {
        messages
            .iter()
            .any(|m| m.role == "user" && m.content == prompt)
    } else {
        messages
            .last()
            .is_some_and(|m| m.role == "user" && m.content == prompt)
    };
    if !prompt_already_present && !prompt.trim().is_empty() {
        out.push(ChatMessage::new("user", prompt.to_string()));
    }
    out
}

fn format_tool_calls_text(calls: &[ToolCallRecord]) -> String {
    serde_json::to_string(calls).unwrap_or_else(|_| "[]".to_string())
}

fn message_text_for_flat_format(msg: &ChatMessage) -> String {
    if !msg.tool_calls.is_empty() {
        let calls = format_tool_calls_text(&msg.tool_calls);
        if msg.content.trim().is_empty() {
            format!("<tool_calls>{calls}</tool_calls>")
        } else {
            format!("{}\n<tool_calls>{calls}</tool_calls>", msg.content)
        }
    } else {
        msg.content.clone()
    }
}

fn sharegpt_role(role: &str) -> &str {
    match role {
        "system" => "system",
        "user" => "human",
        "assistant" => "gpt",
        other => other,
    }
}

fn write_jsonl_lines(out_path: &Path, lines: &[String]) -> Result<()> {
    let mut payload = lines.join("\n");
    payload.push('\n');
    write_atomic_bytes(out_path, payload.as_bytes())
}

fn serialize_sft_record(item: &BatchItem, format: SftFormat) -> Result<String> {
    let prompt_msgs =
        build_prompt_messages(item.system_prompt.as_deref(), &item.messages, &item.prompt);
    match format {
        SftFormat::ChatMl => {
            let mut full = prompt_msgs;
            full.push(ChatMessage::new("assistant", item.response.clone()));
            serde_json::to_string(&serde_json::json!({ "messages": full }))
                .context("failed to serialize ChatML record")
        }
        SftFormat::ShareGpt => {
            let owned: Vec<String> = prompt_msgs
                .iter()
                .map(message_text_for_flat_format)
                .collect();
            let mut conversations: Vec<ShareGptTurn<'_>> = prompt_msgs
                .iter()
                .zip(owned.iter())
                .map(|(m, text)| ShareGptTurn {
                    from: sharegpt_role(&m.role),
                    value: text,
                })
                .collect();
            conversations.push(ShareGptTurn {
                from: "gpt",
                value: &item.response,
            });
            serde_json::to_string(&serde_json::json!({ "conversations": conversations }))
                .context("failed to serialize ShareGPT record")
        }
        SftFormat::Alpaca => {
            let mut system = String::new();
            let mut rest = prompt_msgs.as_slice();
            if let Some((first, tail)) = rest.split_first() {
                if first.role == "system" {
                    system = first.content.clone();
                    rest = tail;
                }
            }
            let instruction = if !item.prompt.trim().is_empty() {
                item.prompt.clone()
            } else if let Some(last) = rest.last().filter(|m| m.role == "user") {
                last.content.clone()
            } else {
                String::new()
            };
            let history = if rest
                .last()
                .is_some_and(|m| m.role == "user" && m.content == instruction)
            {
                &rest[..rest.len() - 1]
            } else {
                rest
            };
            let input = history
                .iter()
                .map(|m| format!("{}: {}", m.role, message_text_for_flat_format(m)))
                .collect::<Vec<_>>()
                .join("\n");
            serde_json::to_string(&serde_json::json!({
                "instruction": instruction,
                "input": input,
                "output": item.response,
                "system": system,
            }))
            .context("failed to serialize Alpaca record")
        }
    }
}

/// Export strict `hard_pass`-only samples as RFT/SFT JSONL ordered stably by descending weight.
pub fn export_rft_jsonl(
    batch: &TrainBatch,
    out_path: &Path,
    format: SftFormat,
) -> Result<ExportSummary> {
    let mut passing: Vec<&BatchItem> = batch
        .items
        .iter()
        .filter(|item| item.hard_pass && !item.response.trim().is_empty())
        .collect();
    passing.sort_by(|a, b| b.weight.total_cmp(&a.weight));

    let mut lines = Vec::with_capacity(passing.len());
    for item in passing {
        lines.push(serialize_sft_record(item, format)?);
    }
    if lines.is_empty() {
        bail!("no hard_pass samples available for RFT/SFT export");
    }
    write_jsonl_lines(out_path, &lines)?;
    let samples_written = lines.len();
    Ok(ExportSummary {
        path: out_path.to_path_buf(),
        samples_written,
        skipped: batch.items.len().saturating_sub(samples_written),
    })
}

/// Use existing preference pairs or derive chosen (`hard_pass`) vs rejected pairs per group.
pub fn derive_preference_pairs(batch: &TrainBatch, min_margin: f64) -> Vec<PreferencePair> {
    if !batch.preferences.is_empty() {
        return batch
            .preferences
            .iter()
            .filter(|p| {
                !p.chosen.trim().is_empty()
                    && !p.rejected.trim().is_empty()
                    && p.chosen != p.rejected
            })
            .cloned()
            .collect();
    }

    let mut groups: BTreeMap<&str, Vec<&BatchItem>> = BTreeMap::new();
    for item in &batch.items {
        let key = item.group_id.as_deref().unwrap_or(&item.task_id);
        groups.entry(key).or_default().push(item);
    }

    let mut pairs = Vec::new();
    for items in groups.into_values() {
        let chosen = items
            .iter()
            .copied()
            .filter(|item| item.hard_pass && !item.response.trim().is_empty())
            .max_by(|a, b| a.reward.total_cmp(&b.reward));
        let rejected = items
            .iter()
            .copied()
            .filter(|item| !item.response.trim().is_empty())
            .min_by(|a, b| a.reward.total_cmp(&b.reward));

        if let (Some(chosen), Some(rejected)) = (chosen, rejected) {
            let margin = chosen.reward - rejected.reward;
            if chosen.response != rejected.response && margin > min_margin {
                pairs.push(PreferencePair {
                    task_id: chosen.task_id.clone(),
                    prompt: chosen.prompt.clone(),
                    system_prompt: chosen.system_prompt.clone(),
                    messages: chosen.messages.clone(),
                    chosen: chosen.response.clone(),
                    rejected: rejected.response.clone(),
                    chosen_reward: chosen.reward,
                    rejected_reward: rejected.reward,
                    margin,
                });
            }
        }
    }
    pairs
}

/// Export DPO preference pairs as JSONL in either text or messages format.
pub fn export_dpo_jsonl(
    batch: &TrainBatch,
    out_path: &Path,
    format: DpoFormat,
    min_margin: f64,
) -> Result<ExportSummary> {
    let pairs = derive_preference_pairs(batch, min_margin);
    if pairs.is_empty() {
        bail!("no preference pairs available for DPO export");
    }

    let mut lines = Vec::with_capacity(pairs.len());
    for pair in &pairs {
        let line = match format {
            DpoFormat::Text => serde_json::to_string(&DpoTextRecord {
                prompt: &pair.prompt,
                chosen: &pair.chosen,
                rejected: &pair.rejected,
                system: pair
                    .system_prompt
                    .as_deref()
                    .filter(|s| !s.trim().is_empty()),
            })
            .context("failed to serialize DPO text record")?,
            DpoFormat::Messages => serde_json::to_string(&DpoMessagesRecord {
                prompt: build_prompt_messages(
                    pair.system_prompt.as_deref(),
                    &pair.messages,
                    &pair.prompt,
                ),
                chosen: [ChatMessage::new("assistant", pair.chosen.clone())],
                rejected: [ChatMessage::new("assistant", pair.rejected.clone())],
            })
            .context("failed to serialize DPO messages record")?,
        };
        lines.push(line);
    }

    write_jsonl_lines(out_path, &lines)?;
    let samples_written = lines.len();
    let total_candidates = if batch.preferences.is_empty() {
        samples_written
    } else {
        batch.preferences.len()
    };
    Ok(ExportSummary {
        path: out_path.to_path_buf(),
        samples_written,
        skipped: total_candidates.saturating_sub(samples_written),
    })
}

/// Export all non-empty RL rollout items without fabricating missing logprobs.
pub fn export_rl_jsonl(batch: &TrainBatch, out_path: &Path) -> Result<ExportSummary> {
    let mut lines = Vec::new();
    for item in &batch.items {
        if item.response.trim().is_empty() {
            continue;
        }
        let record = RlItemRecord {
            task_id: &item.task_id,
            group_id: item.group_id.as_deref(),
            prompt: &item.prompt,
            messages: build_prompt_messages(
                item.system_prompt.as_deref(),
                &item.messages,
                &item.prompt,
            ),
            response: &item.response,
            reward: item.reward,
            advantage: item.advantage,
            hard_pass: item.hard_pass,
            mean_logprob: item.mean_logprob,
            token_ids: item.token_ids.as_deref(),
            token_logprobs: item.token_logprobs.as_deref(),
        };
        lines.push(serde_json::to_string(&record).context("failed to serialize RL record")?);
    }
    if lines.is_empty() {
        bail!("no RL rollout items available for export");
    }
    write_jsonl_lines(out_path, &lines)?;
    let samples_written = lines.len();
    Ok(ExportSummary {
        path: out_path.to_path_buf(),
        samples_written,
        skipped: batch.items.len().saturating_sub(samples_written),
    })
}

/// Export unique prompts deduplicated by `task_id` for online GRPO/PPO/DAPO trainers.
pub fn export_rl_prompts_jsonl(batch: &TrainBatch, out_path: &Path) -> Result<ExportSummary> {
    struct PromptEntry<'a> {
        first: &'a BatchItem,
        best_hard_pass: Option<&'a BatchItem>,
    }

    let mut order: Vec<&str> = Vec::new();
    let mut entries: HashMap<&str, PromptEntry<'_>> = HashMap::new();
    for item in &batch.items {
        let entry = entries.entry(item.task_id.as_str()).or_insert_with(|| {
            order.push(item.task_id.as_str());
            PromptEntry {
                first: item,
                best_hard_pass: None,
            }
        });
        if item.hard_pass && !item.response.trim().is_empty() {
            let replace = entry
                .best_hard_pass
                .is_none_or(|prev| item.reward.total_cmp(&prev.reward).is_gt());
            if replace {
                entry.best_hard_pass = Some(item);
            }
        }
    }

    if order.is_empty() {
        bail!("no prompts available for RL prompts export");
    }

    let mut lines = Vec::with_capacity(order.len());
    for task_id in &order {
        let entry = &entries[task_id];
        let first = entry.first;
        let record = RlPromptRecord {
            task_id,
            prompt: &first.prompt,
            messages: build_prompt_messages(
                first.system_prompt.as_deref(),
                &first.messages,
                &first.prompt,
            ),
            reference_response: entry.best_hard_pass.map(|i| i.response.as_str()),
        };
        lines.push(serde_json::to_string(&record).context("failed to serialize RL prompt record")?);
    }

    write_jsonl_lines(out_path, &lines)?;
    let samples_written = lines.len();
    Ok(ExportSummary {
        path: out_path.to_path_buf(),
        samples_written,
        skipped: batch.items.len().saturating_sub(samples_written),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn sample_item(task_id: &str, response: &str, reward: f64, hard_pass: bool) -> BatchItem {
        BatchItem {
            task_id: task_id.to_string(),
            prompt: "Solve 2+2".to_string(),
            system_prompt: Some("You are concise.".to_string()),
            messages: vec![
                ChatMessage::new("user", "Hi"),
                ChatMessage::new("assistant", "Hello!"),
            ],
            response: response.to_string(),
            reward,
            advantage: reward - 0.5,
            hard_pass,
            mean_logprob: None,
            token_ids: None,
            token_logprobs: None,
            group_id: Some(format!("grp_{task_id}")),
            weight: 1.0,
        }
    }

    #[test]
    fn rft_export_rejects_zero_hard_pass_items() {
        let dir = tempfile::tempdir().unwrap();
        let batch = TrainBatch {
            version: 2,
            items: vec![sample_item("t1", "5", -1.0, false)],
            preferences: Vec::new(),
        };
        let err = export_rft_jsonl(&batch, &dir.path().join("rft.jsonl"), SftFormat::ChatMl)
            .expect_err("must reject batch with zero hard_pass samples");
        assert!(err
            .to_string()
            .contains("no hard_pass samples available for RFT/SFT export"));
    }

    #[test]
    fn rft_export_preserves_system_and_multiturn_across_formats() {
        let dir = tempfile::tempdir().unwrap();
        let batch = TrainBatch {
            version: 2,
            items: vec![
                sample_item("t1", "4", 1.0, true),
                sample_item("t2", "wrong", 0.0, false),
            ],
            preferences: Vec::new(),
        };

        let chatml_path = dir.path().join("chatml.jsonl");
        let summary = export_rft_jsonl(&batch, &chatml_path, SftFormat::ChatMl).unwrap();
        assert_eq!(summary.samples_written, 1);
        assert_eq!(summary.skipped, 1);
        let row: Value =
            serde_json::from_str(std::fs::read_to_string(&chatml_path).unwrap().trim()).unwrap();
        let msgs = row["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 5);
        assert_eq!(msgs[0]["role"], "system");
        assert_eq!(msgs[0]["content"], "You are concise.");
        assert_eq!(msgs[3]["role"], "user");
        assert_eq!(msgs[3]["content"], "Solve 2+2");
        assert_eq!(msgs[4]["role"], "assistant");
        assert_eq!(msgs[4]["content"], "4");

        let sharegpt_path = dir.path().join("sharegpt.jsonl");
        export_rft_jsonl(&batch, &sharegpt_path, SftFormat::ShareGpt).unwrap();
        let row: Value =
            serde_json::from_str(std::fs::read_to_string(&sharegpt_path).unwrap().trim()).unwrap();
        let conv = row["conversations"].as_array().unwrap();
        assert_eq!(conv[0]["from"], "system");
        assert_eq!(conv[1]["from"], "human");
        assert_eq!(conv[2]["from"], "gpt");
        assert_eq!(conv[3]["from"], "human");
        assert_eq!(conv[4]["from"], "gpt");
        assert_eq!(conv[4]["value"], "4");

        let alpaca_path = dir.path().join("alpaca.jsonl");
        export_rft_jsonl(&batch, &alpaca_path, SftFormat::Alpaca).unwrap();
        let row: Value =
            serde_json::from_str(std::fs::read_to_string(&alpaca_path).unwrap().trim()).unwrap();
        assert_eq!(row["system"], "You are concise.");
        assert_eq!(row["instruction"], "Solve 2+2");
        assert_eq!(row["input"], "user: Hi\nassistant: Hello!");
        assert_eq!(row["output"], "4");
    }

    #[test]
    fn dpo_derives_group_pairs_and_respects_min_margin() {
        let dir = tempfile::tempdir().unwrap();
        let batch = TrainBatch {
            version: 2,
            items: vec![
                sample_item("t1", "4", 1.0, true),
                sample_item("t1", "5", 0.2, false),
                sample_item("t2", "ok", 0.5, true),
                sample_item("t2", "meh", 0.4, false),
            ],
            preferences: Vec::new(),
        };

        let pairs = derive_preference_pairs(&batch, 0.25);
        assert_eq!(pairs.len(), 1);
        assert_eq!(pairs[0].task_id, "t1");
        assert_eq!(pairs[0].chosen, "4");
        assert_eq!(pairs[0].rejected, "5");
        assert!((pairs[0].margin - 0.8).abs() < 1e-9);

        let text_path = dir.path().join("dpo_text.jsonl");
        let summary = export_dpo_jsonl(&batch, &text_path, DpoFormat::Text, 0.25).unwrap();
        assert_eq!(summary.samples_written, 1);
        let row: Value =
            serde_json::from_str(std::fs::read_to_string(&text_path).unwrap().trim()).unwrap();
        assert_eq!(row["system"], "You are concise.");
        assert_eq!(row["chosen"], "4");
        assert_eq!(row["rejected"], "5");

        let msg_path = dir.path().join("dpo_msgs.jsonl");
        export_dpo_jsonl(&batch, &msg_path, DpoFormat::Messages, 0.25).unwrap();
        let row: Value =
            serde_json::from_str(std::fs::read_to_string(&msg_path).unwrap().trim()).unwrap();
        assert_eq!(row["prompt"].as_array().unwrap().len(), 4);
        assert_eq!(row["chosen"][0]["role"], "assistant");
        assert_eq!(row["rejected"][0]["content"], "5");
    }

    #[test]
    fn rl_export_omits_none_logprobs_and_prompts_deduplicate_by_task_id() {
        let dir = tempfile::tempdir().unwrap();
        let batch = TrainBatch {
            version: 2,
            items: vec![
                sample_item("t1", "bad", 0.1, false),
                sample_item("t1", "good", 1.0, true),
                sample_item("t2", "also_bad", 0.0, false),
            ],
            preferences: Vec::new(),
        };

        let rl_path = dir.path().join("rl.jsonl");
        let rl_summary = export_rl_jsonl(&batch, &rl_path).unwrap();
        assert_eq!(rl_summary.samples_written, 3);
        let first_line = std::fs::read_to_string(&rl_path)
            .unwrap()
            .lines()
            .next()
            .unwrap()
            .to_string();
        let row: Value = serde_json::from_str(&first_line).unwrap();
        assert!(row.get("mean_logprob").is_none());
        assert!(row.get("token_ids").is_none());
        assert!(row.get("token_logprobs").is_none());

        let prompts_path = dir.path().join("rl_prompts.jsonl");
        let p_summary = export_rl_prompts_jsonl(&batch, &prompts_path).unwrap();
        assert_eq!(p_summary.samples_written, 2);
        assert_eq!(p_summary.skipped, 1);
        let lines: Vec<Value> = std::fs::read_to_string(&prompts_path)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lines[0]["task_id"], "t1");
        assert_eq!(lines[0]["reference_response"], "good");
        assert_eq!(lines[1]["task_id"], "t2");
        assert!(lines[1]["reference_response"].is_null());
    }

    #[test]
    fn rft_export_preserves_tool_calls_without_duplicating_user_prompt() {
        let dir = tempfile::tempdir().unwrap();
        let raw_batch = serde_json::json!({
            "version": 2,
            "items": [{
                "task_id": "tool_1",
                "prompt": "Weather in Tokyo?",
                "system_prompt": "Use tools.",
                "messages": [
                    {"role": "system", "content": "Use tools."},
                    {"role": "user", "content": "Weather in Tokyo?"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"id": "call_1", "name": "get_weather", "arguments": "{\"city\":\"Tokyo\"}"}]
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call_1",
                        "name": "get_weather",
                        "content": "{\"temp_c\":22}"
                    }
                ],
                "response": "It is 22C in Tokyo.",
                "reward": 1.0,
                "advantage": 1.0,
                "hard_pass": true,
                "group_id": "tool_1"
            }],
            "preferences": []
        });
        let batch_path = dir.path().join("batch_v2.json");
        std::fs::write(&batch_path, serde_json::to_string(&raw_batch).unwrap()).unwrap();
        let batch = crate::protocol::load_batch(&batch_path).unwrap();

        let chatml_path = dir.path().join("chatml.jsonl");
        export_rft_jsonl(&batch, &chatml_path, SftFormat::ChatMl).unwrap();
        let row: Value =
            serde_json::from_str(std::fs::read_to_string(&chatml_path).unwrap().trim()).unwrap();
        let msgs = row["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 5);
        assert_eq!(msgs[1]["role"], "user");
        assert_eq!(msgs[1]["content"], "Weather in Tokyo?");
        assert_eq!(msgs[2]["role"], "assistant");
        assert_eq!(msgs[2]["tool_calls"][0]["id"], "call_1");
        assert_eq!(msgs[2]["tool_calls"][0]["name"], "get_weather");
        assert_eq!(msgs[3]["role"], "tool");
        assert_eq!(msgs[3]["tool_call_id"], "call_1");
        assert_eq!(msgs[3]["name"], "get_weather");
        assert_eq!(msgs[4]["role"], "assistant");
        assert_eq!(msgs[4]["content"], "It is 22C in Tokyo.");
    }

    #[test]
    fn rft_export_orders_by_weight_descending_stably() {
        let dir = tempfile::tempdir().unwrap();
        let mut a = sample_item("easy_1", "resp_easy_1", 1.0, true);
        a.weight = 1.0;
        let mut b = sample_item("hard_1", "resp_hard_1", 0.9, true);
        b.weight = 2.0;
        let mut c = sample_item("easy_2", "resp_easy_2", 1.0, true);
        c.weight = 1.0;
        let mut d = sample_item("hard_2", "resp_hard_2", 0.8, true);
        d.weight = 2.0;

        let batch = TrainBatch {
            version: 2,
            items: vec![a, b, c, d],
            preferences: Vec::new(),
        };
        let out = dir.path().join("rft_weighted.jsonl");
        export_rft_jsonl(&batch, &out, SftFormat::ChatMl).unwrap();
        let responses: Vec<String> = std::fs::read_to_string(&out)
            .unwrap()
            .lines()
            .map(|l| {
                let v: Value = serde_json::from_str(l).unwrap();
                v["messages"].as_array().unwrap().last().unwrap()["content"]
                    .as_str()
                    .unwrap()
                    .to_string()
            })
            .collect();
        assert_eq!(
            responses,
            vec!["resp_hard_1", "resp_hard_2", "resp_easy_1", "resp_easy_2"]
        );
    }
}
