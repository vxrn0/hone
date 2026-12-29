use anyhow::Result;

use crate::config::{HoneConfig, InferenceConfig, SearchStrategy};
use crate::inference::{run_task_rollout, GenerateRequest, InferenceEngine, ToolExecutor};
use crate::orchestrator::{
    format_verifier_feedback, rebuild_clean_tool_transcript, run_rollout_with_reflection,
};
use crate::types::{
    estimate_tokens, split_think_and_answer, ChatMessage, Rollout, Task, VerificationReport,
    VerifierPipeline,
};

fn is_better_candidate(cand: &VerificationReport, best: &VerificationReport) -> bool {
    (cand.hard_pass && !best.hard_pass)
        || (cand.hard_pass == best.hard_pass && cand.overall_reward > best.overall_reward + 1e-6)
}

fn reflection_prefix_len(task: &Task, messages: &[ChatMessage]) -> usize {
    let has_leading_system = messages.first().is_some_and(|m| m.role == "system");
    let extra_sys = usize::from(
        !has_leading_system
            && task
                .system_prompt
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty()),
    );
    messages.len() + extra_sys
}

fn initial_user_messages(task: &Task) -> Vec<ChatMessage> {
    let mut messages = task.messages.clone();
    let needs_user_prompt = messages
        .last()
        .is_none_or(|m| m.role != "user" || m.content.trim() != task.prompt.trim());
    if needs_user_prompt {
        messages.push(ChatMessage::new("user", task.prompt.clone()));
    }
    messages
}

fn strip_retry_markers(text: &str) -> String {
    let markers = [
        "wait,",
        "wait ",
        "let me retry",
        "oops",
        "actually, wait",
        "hold on",
        "mistake",
    ];
    let kept: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|line| {
            if line.is_empty() {
                return false;
            }
            let lower = line.to_ascii_lowercase();
            !markers.iter().any(|m| lower.starts_with(m))
        })
        .collect();
    if kept.is_empty() {
        text.trim().to_string()
    } else {
        kept.join("\n")
    }
}

/// Compresses an overly long `<think>...</think>` reasoning trace into a concise System 1 target.
/// Re-verifies the compressed output and falls back to the original if verification regresses.
pub fn compress_think_trace(
    task: &Task,
    rollout: &Rollout,
    report: &VerificationReport,
    max_think_tokens: usize,
    verifier: &dyn VerifierPipeline,
) -> (Rollout, VerificationReport) {
    let Some(think) = rollout.think_text.as_deref() else {
        return (rollout.clone(), report.clone());
    };
    if estimate_tokens(think) <= max_think_tokens {
        return (rollout.clone(), report.clone());
    }

    let cleaned = strip_retry_markers(think);
    let segments: Vec<&str> = cleaned
        .split(['\n', '.'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();

    let mut compressed = String::new();
    if segments.len() <= 2 {
        compressed = cleaned;
    } else {
        // Keep the opening framing and concluding reasoning lines within the token budget.
        let mut head = Vec::new();
        let mut tail = Vec::new();
        let mut budget_used = 0usize;
        let first = segments[0];
        let last = segments[segments.len() - 1];
        head.push(first);
        budget_used += estimate_tokens(first);
        if budget_used + estimate_tokens(last) <= max_think_tokens {
            tail.push(last);
            budget_used += estimate_tokens(last);
        }
        for seg in segments.iter().skip(1).take(segments.len() - 2) {
            let cost = estimate_tokens(seg);
            if budget_used + cost > max_think_tokens {
                break;
            }
            head.push(*seg);
            budget_used += cost;
        }
        compressed.push_str(&head.join(". "));
        if !tail.is_empty() {
            if !compressed.is_empty() {
                compressed.push_str(". ");
            }
            compressed.push_str(&tail.join(". "));
        }
    }

    // Hard word + char cap so estimate_tokens (max of word-based and char-based) stays <= max_think_tokens.
    if estimate_tokens(&compressed) > max_think_tokens {
        let words: Vec<&str> = compressed.split_whitespace().collect();
        let mut take = ((max_think_tokens * 3) / 4).min(words.len()).max(1);
        let mut capped;
        loop {
            let head_n = (take / 2).max(1);
            let tail_n = take.saturating_sub(head_n);
            let mut parts = words[..head_n].to_vec();
            if tail_n > 0 && tail_n < words.len().saturating_sub(head_n) {
                parts.extend_from_slice(&words[words.len() - tail_n..]);
            }
            capped = parts.join(" ");
            if estimate_tokens(&capped) <= max_think_tokens || take <= 1 {
                break;
            }
            take -= 1;
        }
        if estimate_tokens(&capped) > max_think_tokens {
            let max_chars = max_think_tokens.saturating_mul(4).max(1);
            capped = capped.chars().take(max_chars).collect();
        }
        compressed = capped;
    }

    let mut candidate = rollout.clone();
    candidate.raw_output = format!("<think>{compressed}</think>\n{}", rollout.answer_text);
    candidate.think_text = Some(compressed.clone());
    candidate.think_tokens = estimate_tokens(&compressed);

    let new_report = verifier.verify(task, &candidate);
    let preserves_pass = !report.hard_pass || new_report.hard_pass;
    let preserves_reward = new_report.overall_reward + 1e-6 >= report.overall_reward;
    if preserves_pass && preserves_reward {
        (candidate, new_report)
    } else {
        (rollout.clone(), report.clone())
    }
}

/// Uses the active model to rewrite an oversized `<think>` trace into concise direct steps.
/// Re-verifies the result, falling back to deterministic [`compress_think_trace`] or the original
/// rollout if the rewritten trace exceeds `max_think_tokens` or regresses verification.
pub fn compress_think_trace_with_engine(
    task: &Task,
    rollout: &Rollout,
    report: &VerificationReport,
    max_think_tokens: usize,
    inference_cfg: &InferenceConfig,
    engine: &dyn InferenceEngine,
    verifier: &dyn VerifierPipeline,
) -> (Rollout, VerificationReport) {
    let Some(think) = rollout.think_text.as_deref() else {
        return (rollout.clone(), report.clone());
    };
    if estimate_tokens(think) <= max_think_tokens {
        return (rollout.clone(), report.clone());
    }

    let prompt = format!(
        "Compress the reasoning trace below into at most {max_think_tokens} tokens of direct, essential steps without changing the final answer.\n\
         Drop retries, self-corrections, and filler.\n\
         Return ONLY <think>...</think>.\n\n\
         <think>\n{}\n</think>",
        think.chars().take(4000).collect::<String>()
    );
    let req = GenerateRequest {
        task_id: format!("compress_think_{}", task.id),
        prompt,
        system_prompt: Some(
            "You compress long reasoning traces into concise, faithful steps.".to_string(),
        ),
        messages: Vec::new(),
        tools: Vec::new(),
        decoding: inference_cfg.decoding_for(false),
        sample_idx: 0,
        seed: None,
        is_eval: false,
    };

    if let Ok(resp) = engine.generate(&req) {
        let (parsed_think, fallback_body, unclosed) = split_think_and_answer(&resp.raw_output);
        if !unclosed {
            let compressed = parsed_think
                .filter(|s| !s.trim().is_empty())
                .unwrap_or(fallback_body)
                .trim()
                .to_string();
            let comp_tokens = estimate_tokens(&compressed);
            if !compressed.is_empty()
                && comp_tokens <= max_think_tokens
                && comp_tokens < rollout.think_tokens
            {
                let mut candidate = rollout.clone();
                candidate.raw_output =
                    format!("<think>{compressed}</think>\n{}", rollout.answer_text);
                candidate.think_text = Some(compressed);
                candidate.think_tokens = comp_tokens;

                let new_report = verifier.verify(task, &candidate);
                let preserves_pass = !report.hard_pass || new_report.hard_pass;
                let preserves_reward = new_report.overall_reward + 1e-6 >= report.overall_reward;
                if preserves_pass && preserves_reward {
                    return (candidate, new_report);
                }
            }
        }
    }

    compress_think_trace(task, rollout, report, max_think_tokens, verifier)
}

fn run_best_of_n(
    task: &Task,
    cfg: &HoneConfig,
    sample_idx: usize,
    engine: &dyn InferenceEngine,
    verifier: &dyn VerifierPipeline,
    executor: &dyn ToolExecutor,
) -> Result<(Rollout, VerificationReport)> {
    let n = cfg.search.best_of_n.max(1);
    let mut best_rollout =
        run_task_rollout(task, &cfg.inference, sample_idx, false, engine, executor)?;
    let mut best_report = verifier.verify(task, &best_rollout);

    for i in 1..n {
        let cand_rollout = run_task_rollout(
            task,
            &cfg.inference,
            sample_idx.saturating_add(i * 256),
            false,
            engine,
            executor,
        )?;
        let cand_report = verifier.verify(task, &cand_rollout);
        if is_better_candidate(&cand_report, &best_report) {
            best_rollout = cand_rollout;
            best_report = cand_report;
        }
    }

    if !best_report.hard_pass && cfg.inference.reflection_rounds > 0 {
        let mut messages = initial_user_messages(task);
        let mut prev_rollout = best_rollout.clone();
        let mut prev_report = best_report.clone();
        let mut best_prefix_len: Option<usize> = None;
        let mut best_reflection_round = 0usize;

        for round in 1..=cfg.inference.reflection_rounds {
            let feedback = format_verifier_feedback(&prev_report);
            messages.push(ChatMessage::new("assistant", prev_rollout.raw_output));
            messages.push(ChatMessage::new("user", feedback.clone()));
            let prefix_len = reflection_prefix_len(task, &messages);

            let mut reflected_task = task.clone();
            reflected_task.messages = messages.clone();
            reflected_task.prompt = feedback;

            let cand_rollout = run_task_rollout(
                &reflected_task,
                &cfg.inference,
                sample_idx.saturating_add((n + round) * 256),
                false,
                engine,
                executor,
            )?;
            let cand_report = verifier.verify(task, &cand_rollout);
            if is_better_candidate(&cand_report, &best_report) {
                best_rollout = cand_rollout.clone();
                best_report = cand_report.clone();
                best_prefix_len = Some(prefix_len);
                best_reflection_round = round;
            }
            if best_report.hard_pass {
                break;
            }
            prev_rollout = cand_rollout;
            prev_report = cand_report;
        }

        if let Some(pl) = best_prefix_len {
            best_rollout.task_id = task.id.clone();
            best_rollout.prompt = task.prompt.clone();
            let target_turns = best_rollout.turns.max(1 + best_reflection_round);
            best_rollout.turns = task
                .constraints
                .max_turns
                .filter(|&m| m > 1)
                .map_or(target_turns, |m| target_turns.min(m));
            best_rollout.transcript =
                rebuild_clean_tool_transcript(task, pl, &best_rollout.transcript);
        }
    }

    Ok((best_rollout, best_report))
}

fn run_reflection_tree(
    task: &Task,
    cfg: &HoneConfig,
    sample_idx: usize,
    engine: &dyn InferenceEngine,
    verifier: &dyn VerifierPipeline,
    executor: &dyn ToolExecutor,
) -> Result<(Rollout, VerificationReport)> {
    let max_depth = cfg.inference.reflection_rounds.max(1);
    let branch_factor = cfg.search.branch_factor.max(1);

    let root_rollout = run_task_rollout(task, &cfg.inference, sample_idx, false, engine, executor)?;
    let root_report = verifier.verify(task, &root_rollout);
    if root_report.hard_pass {
        return Ok((root_rollout, root_report));
    }

    let mut best_rollout = root_rollout.clone();
    let mut best_report = root_report.clone();
    let mut best_from_tree: Option<usize> = None;
    let mut best_depth = 0usize;

    let mut frontier = vec![(initial_user_messages(task), root_rollout, root_report)];
    let mut seq = 1usize;

    for depth in 0..max_depth {
        let mut next_frontier = Vec::new();
        for (messages, prev_rollout, prev_report) in frontier {
            let feedback = format_verifier_feedback(&prev_report);
            let mut branch_msgs = messages;
            branch_msgs.push(ChatMessage::new("assistant", prev_rollout.raw_output));
            branch_msgs.push(ChatMessage::new("user", feedback.clone()));
            let prefix_len = reflection_prefix_len(task, &branch_msgs);

            let mut reflected_task = task.clone();
            reflected_task.messages = branch_msgs.clone();
            reflected_task.prompt = feedback;

            for _b in 0..branch_factor {
                let cand_rollout = run_task_rollout(
                    &reflected_task,
                    &cfg.inference,
                    sample_idx.saturating_add(seq * 128),
                    false,
                    engine,
                    executor,
                )?;
                seq += 1;
                let cand_report = verifier.verify(task, &cand_rollout);
                if is_better_candidate(&cand_report, &best_report) {
                    best_rollout = cand_rollout.clone();
                    best_report = cand_report.clone();
                    best_from_tree = Some(prefix_len);
                    best_depth = depth + 1;
                }
                if best_report.hard_pass {
                    best_rollout.task_id = task.id.clone();
                    best_rollout.prompt = task.prompt.clone();
                    if let Some(pl) = best_from_tree {
                        let target_turns = best_rollout.turns.max(1 + best_depth);
                        best_rollout.turns = task
                            .constraints
                            .max_turns
                            .filter(|&m| m > 1)
                            .map_or(target_turns, |m| target_turns.min(m));
                        best_rollout.transcript =
                            rebuild_clean_tool_transcript(task, pl, &best_rollout.transcript);
                    }
                    return Ok((best_rollout, best_report));
                }
                next_frontier.push((branch_msgs.clone(), cand_rollout, cand_report));
            }
        }
        next_frontier.sort_by(|a, b| b.2.overall_reward.total_cmp(&a.2.overall_reward));
        next_frontier.truncate(branch_factor);
        frontier = next_frontier;
    }

    if let Some(pl) = best_from_tree {
        best_rollout.task_id = task.id.clone();
        best_rollout.prompt = task.prompt.clone();
        let target_turns = best_rollout.turns.max(1 + best_depth);
        best_rollout.turns = task
            .constraints
            .max_turns
            .filter(|&m| m > 1)
            .map_or(target_turns, |m| target_turns.min(m));
        best_rollout.transcript = rebuild_clean_tool_transcript(task, pl, &best_rollout.transcript);
    }
    Ok((best_rollout, best_report))
}

struct MctsNode {
    parent: Option<usize>,
    depth: usize,
    children_count: usize,
    messages: Vec<ChatMessage>,
    prefix_len: Option<usize>,
    rollout: Rollout,
    report: VerificationReport,
    visits: usize,
    total_reward: f64,
}

fn ucb1(node: &MctsNode, parent_visits: usize, c: f64) -> f64 {
    if node.visits == 0 {
        return f64::INFINITY;
    }
    let mean = node.total_reward / (node.visits as f64);
    let explore = c * (((parent_visits.max(1) as f64).ln()) / (node.visits as f64)).sqrt();
    mean + explore
}

fn run_mcts(
    task: &Task,
    cfg: &HoneConfig,
    sample_idx: usize,
    engine: &dyn InferenceEngine,
    verifier: &dyn VerifierPipeline,
    executor: &dyn ToolExecutor,
) -> Result<(Rollout, VerificationReport)> {
    let simulations = cfg.search.mcts_simulations.max(1);
    let c = cfg.search.mcts_exploration_c.max(0.0);
    let max_depth = cfg.inference.reflection_rounds.max(2);
    let max_branch = cfg.search.branch_factor.max(2);

    let root_rollout = run_task_rollout(task, &cfg.inference, sample_idx, false, engine, executor)?;
    let root_report = verifier.verify(task, &root_rollout);
    if root_report.hard_pass {
        return Ok((root_rollout, root_report));
    }

    let mut nodes = vec![MctsNode {
        parent: None,
        depth: 0,
        children_count: 0,
        messages: initial_user_messages(task),
        prefix_len: None,
        rollout: root_rollout,
        report: root_report.clone(),
        visits: 1,
        total_reward: root_report.overall_reward,
    }];
    let mut best_idx = 0usize;

    for sim in 1..=simulations {
        // Select an unsaturated node maximizing UCB1 relative to its parent.
        let total_visits = nodes[0].visits;
        let Some(selected_idx) = (0..nodes.len())
            .filter(|&i| {
                !nodes[i].report.hard_pass
                    && nodes[i].depth < max_depth
                    && nodes[i].children_count < max_branch
            })
            .max_by(|&a, &b| {
                let pa = nodes[a].parent.map_or(total_visits, |p| nodes[p].visits);
                let pb = nodes[b].parent.map_or(total_visits, |p| nodes[p].visits);
                ucb1(&nodes[a], pa, c).total_cmp(&ucb1(&nodes[b], pb, c))
            })
        else {
            break;
        };

        let child_num = nodes[selected_idx].children_count + 1;
        let child_depth = nodes[selected_idx].depth + 1;
        nodes[selected_idx].children_count = child_num;

        let base_feedback = format_verifier_feedback(&nodes[selected_idx].report);
        let feedback = if child_num == 1 {
            format!("Attempt #{child_num} — fix these issues concisely:\n{base_feedback}")
        } else {
            format!("Alternative approach #{child_num} — address these failures differently:\n{base_feedback}")
        };
        let mut child_messages = nodes[selected_idx].messages.clone();
        child_messages.push(ChatMessage::new(
            "assistant",
            nodes[selected_idx].rollout.raw_output.clone(),
        ));
        child_messages.push(ChatMessage::new("user", feedback.clone()));
        let prefix_len = reflection_prefix_len(task, &child_messages);

        let mut child_task = task.clone();
        child_task.messages = child_messages.clone();
        child_task.prompt = feedback;

        let child_rollout = run_task_rollout(
            &child_task,
            &cfg.inference,
            sample_idx.saturating_add(sim * 512 + child_num * 31),
            false,
            engine,
            executor,
        )?;
        let child_report = verifier.verify(task, &child_rollout);
        let reward = child_report.overall_reward;

        let child_idx = nodes.len();
        nodes.push(MctsNode {
            parent: Some(selected_idx),
            depth: child_depth,
            children_count: 0,
            messages: child_messages,
            prefix_len: Some(prefix_len),
            rollout: child_rollout,
            report: child_report,
            visits: 1,
            total_reward: reward,
        });

        // Backpropagate reward to root.
        let mut cursor = Some(selected_idx);
        while let Some(idx) = cursor {
            nodes[idx].visits += 1;
            nodes[idx].total_reward += reward;
            cursor = nodes[idx].parent;
        }

        if is_better_candidate(&nodes[child_idx].report, &nodes[best_idx].report) {
            best_idx = child_idx;
        }
        if nodes[best_idx].report.hard_pass {
            break;
        }
    }

    let best = &nodes[best_idx];
    let mut rollout = best.rollout.clone();
    let report = best.report.clone();
    if let Some(pl) = best.prefix_len {
        rollout.task_id = task.id.clone();
        rollout.prompt = task.prompt.clone();
        let target_turns = rollout.turns.max(1 + best.depth);
        rollout.turns = task
            .constraints
            .max_turns
            .filter(|&m| m > 1)
            .map_or(target_turns, |m| target_turns.min(m));
        rollout.transcript = rebuild_clean_tool_transcript(task, pl, &rollout.transcript);
    }
    Ok((rollout, report))
}

/// Runs a training rollout using the configured `search.strategy` and optional `<think>` compression.
/// Never used for `evaluate_suite`, which always stays single-pass greedy.
pub fn run_search_rollout(
    task: &Task,
    cfg: &HoneConfig,
    sample_idx: usize,
    engine: &dyn InferenceEngine,
    verifier: &dyn VerifierPipeline,
    executor: &dyn ToolExecutor,
) -> Result<(Rollout, VerificationReport)> {
    let (rollout, report) = match cfg.search.strategy {
        SearchStrategy::Linear => {
            run_rollout_with_reflection(task, cfg, sample_idx, engine, verifier, executor)?
        }
        SearchStrategy::BestOfN => {
            run_best_of_n(task, cfg, sample_idx, engine, verifier, executor)?
        }
        SearchStrategy::ReflectionTree => {
            run_reflection_tree(task, cfg, sample_idx, engine, verifier, executor)?
        }
        SearchStrategy::Mcts => run_mcts(task, cfg, sample_idx, engine, verifier, executor)?,
    };

    if cfg.search.compress_think && report.hard_pass {
        Ok(compress_think_trace_with_engine(
            task,
            &rollout,
            &report,
            cfg.search.max_distilled_think_tokens,
            &cfg.inference,
            engine,
            verifier,
        ))
    } else {
        Ok((rollout, report))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::inference::{GenerateRequest, GenerateResponse, LoraCapability};
    use crate::types::TaskDomain;

    struct CountingEngine {
        pass_on_call: usize,
        calls: AtomicUsize,
    }

    impl InferenceEngine for CountingEngine {
        fn name(&self) -> &str {
            "counting"
        }

        fn lora_capability(&self) -> LoraCapability {
            LoraCapability::None
        }

        fn health_check(&self) -> Result<()> {
            Ok(())
        }

        fn generate(&self, _req: &GenerateRequest) -> Result<GenerateResponse> {
            let n = self.calls.fetch_add(1, Ordering::Relaxed);
            let good = n >= self.pass_on_call;
            Ok(GenerateResponse {
                raw_output: if good {
                    "<think>verified step</think>\n42".to_string()
                } else {
                    "<think>wrong guess</think>\n0".to_string()
                },
                tool_calls: Vec::new(),
                mean_logprob: None,
                token_ids: None,
                token_logprobs: None,
            })
        }
    }

    struct Exact42Verifier;

    impl VerifierPipeline for Exact42Verifier {
        fn verify(&self, task: &Task, rollout: &Rollout) -> VerificationReport {
            let passed = rollout.answer_text.trim() == "42";
            VerificationReport {
                task_id: task.id.clone(),
                overall_reward: if passed { 1.0 } else { 0.0 },
                hard_pass: passed,
                outcomes: Vec::new(),
                sub_metrics: BTreeMap::new(),
            }
        }
    }

    struct RequireThinkLengthVerifier(usize);

    impl VerifierPipeline for RequireThinkLengthVerifier {
        fn verify(&self, task: &Task, rollout: &Rollout) -> VerificationReport {
            let passed = rollout.think_tokens >= self.0 && rollout.answer_text.trim() == "42";
            VerificationReport {
                task_id: task.id.clone(),
                overall_reward: if passed { 1.0 } else { 0.0 },
                hard_pass: passed,
                outcomes: Vec::new(),
                sub_metrics: BTreeMap::new(),
            }
        }
    }

    fn make_task() -> Task {
        Task {
            id: "s1".to_string(),
            domain: TaskDomain::Reasoning,
            prompt: "Compute 6 * 7".to_string(),
            system_prompt: None,
            messages: Vec::new(),
            tools: Vec::new(),
            constraints: Default::default(),
            sandbox: None,
            metadata: serde_json::Value::Null,
        }
    }

    #[test]
    fn best_of_n_tree_and_mcts_find_passing_solution() {
        let task = make_task();
        let exec = crate::inference::DefaultToolExecutor::default();
        let verifier = Exact42Verifier;

        for strategy in [
            SearchStrategy::BestOfN,
            SearchStrategy::ReflectionTree,
            SearchStrategy::Mcts,
        ] {
            let mut cfg = HoneConfig::default();
            cfg.search.strategy = strategy;
            cfg.search.best_of_n = 4;
            cfg.search.branch_factor = 2;
            cfg.search.mcts_simulations = 4;
            cfg.inference.reflection_rounds = 2;

            let engine = CountingEngine {
                pass_on_call: 2,
                calls: AtomicUsize::new(0),
            };
            let (rollout, report) =
                run_search_rollout(&task, &cfg, 0, &engine, &verifier, &exec).unwrap();
            assert!(report.hard_pass, "strategy {strategy:?} should pass");
            assert_eq!(rollout.answer_text.trim(), "42");
        }
    }

    #[test]
    fn best_of_n_runs_multiple_reflection_rounds_and_mcts_explores_depth() {
        let task = make_task();
        let exec = crate::inference::DefaultToolExecutor::default();
        let verifier = Exact42Verifier;

        let mut cfg = HoneConfig::default();
        cfg.search.strategy = SearchStrategy::BestOfN;
        cfg.search.best_of_n = 2;
        cfg.inference.reflection_rounds = 2;
        // 2 initial samples + round 1 fail + round 2 pass (call index 3).
        let engine = CountingEngine {
            pass_on_call: 3,
            calls: AtomicUsize::new(0),
        };
        let (_rollout, report) =
            run_search_rollout(&task, &cfg, 0, &engine, &verifier, &exec).unwrap();
        assert!(report.hard_pass);

        let mut mcts_cfg = HoneConfig::default();
        mcts_cfg.search.strategy = SearchStrategy::Mcts;
        mcts_cfg.search.branch_factor = 2;
        mcts_cfg.search.mcts_simulations = 5;
        mcts_cfg.inference.reflection_rounds = 2;
        let mcts_engine = CountingEngine {
            pass_on_call: 4,
            calls: AtomicUsize::new(0),
        };
        let (_r2, rep2) =
            run_search_rollout(&task, &mcts_cfg, 0, &mcts_engine, &verifier, &exec).unwrap();
        assert!(rep2.hard_pass);
    }

    #[test]
    fn compress_think_trace_with_engine_uses_model_and_falls_back() {
        struct CompressorEngine(&'static str);
        impl InferenceEngine for CompressorEngine {
            fn name(&self) -> &str {
                "compressor"
            }
            fn lora_capability(&self) -> LoraCapability {
                LoraCapability::None
            }
            fn health_check(&self) -> Result<()> {
                Ok(())
            }
            fn generate(&self, _req: &GenerateRequest) -> Result<GenerateResponse> {
                Ok(GenerateResponse {
                    raw_output: self.0.to_string(),
                    tool_calls: Vec::new(),
                    mean_logprob: None,
                    token_ids: None,
                    token_logprobs: None,
                })
            }
        }

        let task = make_task();
        let long_think = (0..40)
            .map(|_| "Check arithmetic step carefully")
            .collect::<Vec<_>>()
            .join(".\n");
        let rollout = Rollout {
            task_id: "s1".into(),
            prompt: task.prompt.clone(),
            raw_output: format!("<think>{long_think}</think>\n42"),
            think_text: Some(long_think.clone()),
            answer_text: "42".into(),
            tool_calls: Vec::new(),
            turns: 1,
            transcript: Vec::new(),
            think_tokens: estimate_tokens(&long_think),
            answer_tokens: 1,
            mean_logprob: None,
            token_ids: None,
            token_logprobs: None,
        };
        let report = Exact42Verifier.verify(&task, &rollout);

        let (comp, rep) = compress_think_trace_with_engine(
            &task,
            &rollout,
            &report,
            24,
            &InferenceConfig::default(),
            &CompressorEngine("<think>Multiply 6 by 7 directly.</think>"),
            &Exact42Verifier,
        );
        assert!(rep.hard_pass);
        assert_eq!(
            comp.think_text.as_deref(),
            Some("Multiply 6 by 7 directly.")
        );

        // Invalid unclosed response falls back safely to deterministic compression.
        let (fb, fb_rep) = compress_think_trace_with_engine(
            &task,
            &rollout,
            &report,
            24,
            &InferenceConfig::default(),
            &CompressorEngine("<think>broken unclosed"),
            &Exact42Verifier,
        );
        assert!(fb_rep.hard_pass);
        assert!(fb.think_tokens <= 24);
    }

    #[test]
    fn compress_think_trace_shrinks_and_falls_back_on_regression() {
        let task = make_task();
        let long_think = (0..60)
            .map(|i| {
                if i == 10 {
                    "Wait, let me retry this calculation"
                } else {
                    "Check intermediate arithmetic step carefully"
                }
            })
            .collect::<Vec<_>>()
            .join(".\n");
        let rollout = Rollout {
            task_id: "s1".into(),
            prompt: task.prompt.clone(),
            raw_output: format!("<think>{long_think}</think>\n42"),
            think_text: Some(long_think.clone()),
            answer_text: "42".into(),
            tool_calls: Vec::new(),
            turns: 1,
            transcript: Vec::new(),
            think_tokens: estimate_tokens(&long_think),
            answer_tokens: 1,
            mean_logprob: None,
            token_ids: None,
            token_logprobs: None,
        };
        let report = Exact42Verifier.verify(&task, &rollout);

        let (compressed, comp_rep) =
            compress_think_trace(&task, &rollout, &report, 32, &Exact42Verifier);
        assert!(comp_rep.hard_pass);
        assert!(compressed.think_tokens <= 32);
        assert!(compressed.think_tokens < rollout.think_tokens);
        assert!(!compressed
            .think_text
            .unwrap_or_default()
            .contains("Wait, let me retry"));

        // If compression would break the verifier, original must be kept.
        let strict = RequireThinkLengthVerifier(rollout.think_tokens);
        let strict_rep = strict.verify(&task, &rollout);
        let (kept, kept_rep) = compress_think_trace(&task, &rollout, &strict_rep, 16, &strict);
        assert!(kept_rep.hard_pass);
        assert_eq!(kept.think_tokens, rollout.think_tokens);
    }
}
