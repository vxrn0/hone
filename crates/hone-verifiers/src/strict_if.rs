use std::collections::BTreeMap;

use hone_core::config::StrictIfConfig;
use hone_core::types::{OutputFormat, Rollout, Task, TaskDomain, VerifierOutcome};
use regex::Regex;
use serde_json::Value;

use crate::Verifier;

const PREAMBLE_PREFIXES: &[&str] = &[
    "sure,",
    "sure!",
    "sure.",
    "certainly",
    "of course",
    "here is the",
    "here's the",
    "here is a",
    "here's a",
    "below is",
    "i'd be happy to",
    "happy to help",
];

const SIGNOFF_PREFIXES: &[&str] = &[
    "hope this helps",
    "i hope this helps",
    "let me know if",
    "feel free to",
    "if you have any",
    "please let me know",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Script {
    Latin,
    Cyrillic,
    Cjk,
    Mixed,
    Neutral,
}

/// Verifies strict instruction-following constraints on the visible answer.
pub struct StrictIfVerifier {
    cfg: StrictIfConfig,
}

impl StrictIfVerifier {
    pub fn new(cfg: StrictIfConfig) -> Self {
        Self { cfg }
    }
}

impl Verifier for StrictIfVerifier {
    fn name(&self) -> &'static str {
        "strict_if"
    }

    fn evaluate(&self, task: &Task, rollout: &Rollout) -> Option<VerifierOutcome> {
        let answer = &rollout.answer_text;
        let trimmed = answer.trim();
        let c = &task.constraints;

        if trimmed.is_empty() {
            return Some(VerifierOutcome {
                name: self.name().to_string(),
                score: 0.0,
                penalty: 0.0,
                passed: false,
                weight: self.cfg.weight,
                details: "empty answer".to_string(),
                metrics: BTreeMap::from([
                    ("checks_passed".into(), 0.0),
                    ("checks_total".into(), 1.0),
                ]),
            });
        }

        let (mut passed_checks, mut total_checks) = (1usize, 1usize);
        let mut failures: Vec<String> = Vec::new();
        let mut record = |ok: bool, msg: String| {
            total_checks += 1;
            if ok {
                passed_checks += 1;
            } else {
                failures.push(msg);
            }
        };

        match c.format {
            OutputFormat::Plain => {
                record(true, String::new());
                if self.cfg.forbid_trailing_chatter {
                    record(
                        !has_edge_chatter(trimmed),
                        "conversational chatter detected".into(),
                    );
                }
            }
            OutputFormat::Json => {
                let parsed = parse_json(trimmed, self.cfg.forbid_trailing_chatter);
                record(parsed.is_some(), "invalid JSON output".into());
            }
            OutputFormat::JsonObject => {
                let parsed = parse_json(trimmed, self.cfg.forbid_trailing_chatter);
                let obj = parsed.as_ref().and_then(Value::as_object);
                record(obj.is_some(), "expected JSON object".into());
                for key in &c.required_keys {
                    record(
                        obj.is_some_and(|m| m.contains_key(key)),
                        format!("missing key '{key}'"),
                    );
                }
            }
            OutputFormat::CodeBlock => {
                record(
                    check_code_block(trimmed, self.cfg.forbid_trailing_chatter),
                    "invalid fenced code block".into(),
                );
            }
            OutputFormat::Diff => {
                record(check_unified_diff(trimmed), "invalid unified diff".into());
            }
            OutputFormat::ExactTag => {
                let tag = c.exact_tag.as_deref().unwrap_or("answer");
                let allow_leading_cot = task.domain == TaskDomain::Reasoning;
                record(
                    check_exact_tag(
                        trimmed,
                        tag,
                        self.cfg.forbid_trailing_chatter,
                        allow_leading_cot,
                    ),
                    format!("invalid <{tag}> wrapper"),
                );
            }
        }

        for target in &c.required_edit_targets {
            record(
                answer.contains(target),
                format!("missing edit target '{target}'"),
            );
        }
        for needle in &c.must_contain {
            record(
                answer.contains(needle),
                format!("missing substring '{needle}'"),
            );
        }
        for banned in &c.must_not_contain {
            record(
                !answer.contains(banned),
                format!("forbidden substring '{banned}'"),
            );
        }
        if !c.forbidden_phrases.is_empty() {
            let lower = answer.to_lowercase();
            for phrase in &c.forbidden_phrases {
                record(
                    !lower.contains(&phrase.to_lowercase()),
                    format!("forbidden phrase '{phrase}'"),
                );
            }
        }
        if let Some(pattern) = &c.regex_match {
            let matched = Regex::new(pattern).is_ok_and(|re| re.is_match(answer));
            record(matched, "regex_match failed".into());
        }
        if self.cfg.enforce_language != "off"
            && (c.expected_language.is_some()
                || !matches!(c.format, OutputFormat::CodeBlock | OutputFormat::Diff))
        {
            let expected = c
                .expected_language
                .as_deref()
                .map(script_from_language_tag)
                .unwrap_or_else(|| classify_script(&task.prompt));
            let actual = classify_script(trimmed);
            record(
                scripts_compatible(expected, actual, self.cfg.enforce_language == "strict"),
                "answer script mismatch".into(),
            );
        }

        let score = passed_checks as f64 / total_checks as f64;
        let passed = passed_checks == total_checks;
        let details = if failures.is_empty() {
            format!("all {total_checks} checks passed")
        } else {
            failures.join("; ")
        };

        Some(VerifierOutcome {
            name: self.name().to_string(),
            score,
            penalty: 0.0,
            passed,
            weight: self.cfg.weight,
            details,
            metrics: BTreeMap::from([
                ("checks_passed".into(), passed_checks as f64),
                ("checks_total".into(), total_checks as f64),
            ]),
        })
    }
}

fn has_edge_chatter(trimmed: &str) -> bool {
    let mut lines = trimmed.lines().map(str::trim).filter(|l| !l.is_empty());
    let Some(first) = lines.next() else {
        return false;
    };
    let last = lines.next_back().unwrap_or(first);
    let (first_l, last_l) = (first.to_lowercase(), last.to_lowercase());
    PREAMBLE_PREFIXES.iter().any(|p| first_l.starts_with(p))
        || SIGNOFF_PREFIXES.iter().any(|p| last_l.starts_with(p))
}

fn parse_json(trimmed: &str, strict: bool) -> Option<Value> {
    if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
        return Some(v);
    }
    if strict {
        return None;
    }
    if let Some(open) = trimmed.find("```") {
        let after = &trimmed[open + 3..];
        if let Some(nl) = after.find('\n') {
            let rest = &after[nl + 1..];
            if let Some(close) = rest.find("```") {
                if let Ok(v) = serde_json::from_str::<Value>(rest[..close].trim()) {
                    return Some(v);
                }
            }
        }
    }
    [('{', '}'), ('[', ']')].into_iter().find_map(|(o, c)| {
        let (s, e) = (trimmed.find(o)?, trimmed.rfind(c)?);
        (s < e).then(|| serde_json::from_str::<Value>(&trimmed[s..=e]).ok())?
    })
}

fn check_code_block(trimmed: &str, forbid_chatter: bool) -> bool {
    let (mut pos, mut blocks) = (0usize, 0usize);
    while let Some(rel_open) = trimmed[pos..].find("```") {
        let open = pos + rel_open;
        if forbid_chatter && !trimmed[pos..open].trim().is_empty() {
            return false;
        }
        let after_open = open + 3;
        let Some(rel_close) = trimmed[after_open..].find("```") else {
            return false;
        };
        let close = after_open + rel_close;
        if open >= close {
            return false;
        }
        blocks += 1;
        pos = close + 3;
    }
    blocks > 0 && (!forbid_chatter || trimmed[pos..].trim().is_empty())
}

fn check_unified_diff(trimmed: &str) -> bool {
    let mut stage = 0u8;
    for line in trimmed.lines() {
        match stage {
            0 if line.starts_with("--- ") => stage = 1,
            1 if line.starts_with("+++ ") => stage = 2,
            2 if line.starts_with("@@ -") => return true,
            _ => {}
        }
    }
    false
}

fn check_exact_tag(
    trimmed: &str,
    tag: &str,
    forbid_chatter: bool,
    allow_leading_cot: bool,
) -> bool {
    let (open, close) = (format!("<{tag}>"), format!("</{tag}>"));
    if forbid_chatter && allow_leading_cot {
        let Some(open_idx) = trimmed.rfind(&open) else {
            return false;
        };
        let tail = &trimmed[open_idx + open.len()..];
        return tail.contains(&close) && tail.ends_with(&close);
    }
    let Some(open_idx) = trimmed.find(&open) else {
        return false;
    };
    trimmed[open_idx + open.len()..].contains(&close)
        && (!forbid_chatter || (trimmed.starts_with(&open) && trimmed.ends_with(&close)))
}

pub fn classify_script(text: &str) -> Script {
    let (mut latin, mut cyrillic, mut cjk) = (0usize, 0usize, 0usize);
    for ch in text.chars() {
        match ch {
            'A'..='Z'
            | 'a'..='z'
            | '\u{00C0}'..='\u{00D6}'
            | '\u{00D8}'..='\u{00F6}'
            | '\u{00F8}'..='\u{024F}'
            | '\u{1E00}'..='\u{1EFF}' => latin += 1,
            '\u{0400}'..='\u{052F}' => cyrillic += 1,
            '\u{3040}'..='\u{30FF}'
            | '\u{3400}'..='\u{4DBF}'
            | '\u{4E00}'..='\u{9FFF}'
            | '\u{1100}'..='\u{11FF}'
            | '\u{AC00}'..='\u{D7AF}' => cjk += 1,
            _ => {}
        }
    }
    match (latin > 0, cyrillic > 0, cjk > 0) {
        (false, false, false) => Script::Neutral,
        (true, false, false) => Script::Latin,
        (false, true, false) => Script::Cyrillic,
        (false, false, true) => Script::Cjk,
        _ => Script::Mixed,
    }
}

fn script_from_language_tag(lang: &str) -> Script {
    match lang.trim().to_lowercase().as_str() {
        "en" | "english" | "fr" | "french" | "de" | "german" | "es" | "spanish" | "pt"
        | "portuguese" | "it" | "italian" | "nl" | "dutch" | "pl" | "polish" | "tr" | "turkish"
        | "vi" | "vietnamese" | "latin" => Script::Latin,
        "ru" | "russian" | "uk" | "ukrainian" | "bg" | "bulgarian" | "sr" | "serbian"
        | "cyrillic" => Script::Cyrillic,
        "zh" | "chinese" | "ja" | "japanese" | "ko" | "korean" | "cjk" => Script::Cjk,
        _ => Script::Neutral,
    }
}

fn scripts_compatible(expected: Script, actual: Script, strict: bool) -> bool {
    expected == Script::Neutral
        || actual == Script::Neutral
        || expected == actual
        || (!strict && expected == Script::Mixed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use hone_core::types::TaskConstraints;

    fn task(prompt: &str, constraints: TaskConstraints) -> Task {
        Task {
            id: "t1".into(),
            domain: Default::default(),
            prompt: prompt.into(),
            system_prompt: None,
            messages: vec![],
            tools: vec![],
            constraints,
            sandbox: None,
            metadata: Value::Null,
        }
    }

    fn rollout(answer: &str) -> Rollout {
        Rollout {
            task_id: "t1".into(),
            prompt: String::new(),
            raw_output: answer.into(),
            think_text: None,
            answer_text: answer.into(),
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
    fn json_object_checks_required_keys() {
        let v = StrictIfVerifier::new(StrictIfConfig::default());
        let t = task(
            "JSON",
            TaskConstraints {
                format: OutputFormat::JsonObject,
                required_keys: vec!["name".into(), "count".into()],
                ..Default::default()
            },
        );
        assert!(
            v.evaluate(&t, &rollout(r#"{"name":"hone","count":2}"#))
                .unwrap()
                .passed
        );
        let bad = v.evaluate(&t, &rollout(r#"{"name":"hone"}"#)).unwrap();
        assert!(!bad.passed && bad.score < 1.0);
    }

    #[test]
    fn exact_tag_requires_open_before_close() {
        let v = StrictIfVerifier::new(StrictIfConfig {
            forbid_trailing_chatter: false,
            ..Default::default()
        });
        let t = task(
            "Tag",
            TaskConstraints {
                format: OutputFormat::ExactTag,
                exact_tag: Some("ans".into()),
                ..Default::default()
            },
        );
        assert!(!v.evaluate(&t, &rollout("</ans><ans>")).unwrap().passed);
        assert!(
            v.evaluate(&t, &rollout("Result: <ans>42</ans>"))
                .unwrap()
                .passed
        );
    }

    #[test]
    fn chatter_check_ignores_mid_body_phrases() {
        let v = StrictIfVerifier::new(StrictIfConfig::default());
        let t = task("Explain", TaskConstraints::default());
        assert!(
            v.evaluate(
                &t,
                &rollout("Overview:\nIn step two, here is the loop.\nDone.")
            )
            .unwrap()
            .passed
        );
        assert!(
            !v.evaluate(&t, &rollout("Here is the explanation:\nStep 1."))
                .unwrap()
                .passed
        );
    }

    #[test]
    fn extended_latin_classifies_as_latin() {
        assert_eq!(classify_script("café résumé"), Script::Latin);
        assert_eq!(classify_script("Привет мир"), Script::Cyrillic);
        assert_eq!(classify_script("日本語テスト"), Script::Cjk);
        assert_eq!(classify_script("hello 世界"), Script::Mixed);
        assert_eq!(classify_script("12345 !?"), Script::Neutral);
    }

    #[test]
    fn unified_diff_verifies_structure() {
        let v = StrictIfVerifier::new(StrictIfConfig::default());
        let t = task(
            "Diff",
            TaskConstraints {
                format: OutputFormat::Diff,
                ..Default::default()
            },
        );
        assert!(
            v.evaluate(&t, &rollout("--- a/f\n+++ b/f\n@@ -1 +1 @@\n-a\n+b\n"))
                .unwrap()
                .passed
        );
        assert!(
            !v.evaluate(&t, &rollout("+++ b/f\n--- a/f\n@@ -1 +1 @@\n"))
                .unwrap()
                .passed
        );
    }

    #[test]
    fn exact_tag_allows_leading_cot_only_for_reasoning() {
        let v = StrictIfVerifier::new(StrictIfConfig {
            forbid_trailing_chatter: true,
            ..Default::default()
        });
        let constraints = TaskConstraints {
            format: OutputFormat::ExactTag,
            exact_tag: Some("answer".into()),
            ..Default::default()
        };

        let mut reasoning = task("What is 9 + 9?", constraints.clone());
        reasoning.domain = TaskDomain::Reasoning;
        assert!(
            v.evaluate(
                &reasoning,
                &rollout("Step 1: 9 + 9 = 18.\n<answer>18</answer>")
            )
            .unwrap()
            .passed
        );
        assert!(
            !v.evaluate(&reasoning, &rollout("<answer>18</answer> extra text"))
                .unwrap()
                .passed
        );
        assert!(
            !v.evaluate(&reasoning, &rollout("Step 1: <answer>18</answer> trailing"))
                .unwrap()
                .passed
        );
        assert!(
            !v.evaluate(&reasoning, &rollout("<answer>18</answer> extra <answer>"))
                .unwrap()
                .passed
        );

        let mut strict_if = task("Wrap the answer", constraints);
        strict_if.domain = TaskDomain::StrictIf;
        assert!(
            !v.evaluate(
                &strict_if,
                &rollout("Step 1: 9 + 9 = 18.\n<answer>18</answer>")
            )
            .unwrap()
            .passed
        );
        assert!(
            v.evaluate(&strict_if, &rollout("<answer>18</answer>"))
                .unwrap()
                .passed
        );
    }
}
