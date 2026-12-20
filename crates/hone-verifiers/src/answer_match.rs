use std::collections::BTreeMap;

use hone_core::config::AnswerMatchConfig;
use hone_core::types::{Rollout, Task, VerifierOutcome};

use crate::Verifier;

/// Verifies extracted final answers against `TaskConstraints::expected_answer`.
pub struct AnswerMatchVerifier {
    cfg: AnswerMatchConfig,
}

impl AnswerMatchVerifier {
    pub fn new(cfg: AnswerMatchConfig) -> Self {
        Self { cfg }
    }
}

impl Verifier for AnswerMatchVerifier {
    fn name(&self) -> &'static str {
        "answer_match"
    }

    fn evaluate(&self, task: &Task, rollout: &Rollout) -> Option<VerifierOutcome> {
        let expected = task
            .constraints
            .expected_answer
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())?;

        let tolerance = task
            .constraints
            .answer_tolerance
            .unwrap_or(self.cfg.default_tolerance);
        let tag = task
            .constraints
            .answer_tag
            .as_deref()
            .or(task.constraints.exact_tag.as_deref());

        let candidate = extract_candidate_answer(&rollout.answer_text, tag);
        let matched = answers_match(expected, &candidate, tolerance, self.cfg.case_sensitive);

        Some(VerifierOutcome {
            name: self.name().to_string(),
            score: if matched { 1.0 } else { 0.0 },
            penalty: 0.0,
            passed: matched,
            weight: self.cfg.weight,
            details: if matched {
                format!("matched expected answer '{expected}'")
            } else {
                format!("expected '{expected}', extracted '{candidate}'")
            },
            metrics: BTreeMap::from([("matched".into(), if matched { 1.0 } else { 0.0 })]),
        })
    }
}

/// Extracts a candidate final answer from model output using tag, `\boxed{}`, line markers, or fallback line.
pub fn extract_candidate_answer(answer: &str, tag: Option<&str>) -> String {
    if let Some(tag_name) = tag.map(str::trim).filter(|t| !t.is_empty()) {
        if let Some(extracted) = extract_last_tag(answer, tag_name) {
            return extracted;
        }
    }

    if let Some(boxed) = extract_last_boxed(answer) {
        return boxed;
    }

    for line in answer.lines().rev().map(str::trim) {
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("#### ") {
            return rest.trim().to_string();
        }
        if let Some(rest) = strip_prefix_ci(line, "final answer:") {
            return rest.trim().to_string();
        }
        if let Some(rest) = strip_prefix_ci(line, "answer:") {
            return rest.trim().to_string();
        }
    }

    answer
        .lines()
        .rev()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("")
        .to_string()
}

/// Parses numeric answers including `$`, commas, `%`, plain `a/b` fractions, and `\frac{a}{b}`.
pub fn parse_numeric(raw: &str) -> Option<f64> {
    let mut s = raw.trim().trim_matches('$').trim();
    if let Some(stripped) = s.strip_suffix('.') {
        s = stripped.trim();
    }
    if s.is_empty() {
        return None;
    }

    let (neg_frac, frac_body) = match s.strip_prefix('-') {
        Some(rest) => (true, rest.trim_start()),
        None => (false, s),
    };
    if let Some(after_frac) = frac_body.strip_prefix("\\frac") {
        let (num_str, rest) = extract_braced(after_frac.trim_start())?;
        let (den_str, tail) = extract_braced(rest.trim_start())?;
        if !tail.trim().is_empty() {
            return None;
        }
        let num = parse_numeric(num_str)?;
        let den = parse_numeric(den_str)?;
        if den == 0.0 {
            return None;
        }
        let val = if neg_frac { -(num / den) } else { num / den };
        return val.is_finite().then_some(val);
    }

    if let Some(before_pct) = s.strip_suffix('%') {
        let inner = before_pct.trim();
        if inner.ends_with('%') {
            return None;
        }
        let val = parse_numeric(inner)? / 100.0;
        return val.is_finite().then_some(val);
    }

    if let Some((num_str, den_str)) = s.split_once('/') {
        if den_str.contains('/') {
            return None;
        }
        let num = parse_numeric(num_str)?;
        let den = parse_numeric(den_str)?;
        if den == 0.0 {
            return None;
        }
        let val = num / den;
        return val.is_finite().then_some(val);
    }

    let cleaned = strip_digit_commas(s);
    let val = cleaned.parse::<f64>().ok()?;
    val.is_finite().then_some(val)
}

/// Compares expected and actual answers using normalized text equality, then numeric tolerance.
pub fn answers_match(expected: &str, actual: &str, tolerance: f64, case_sensitive: bool) -> bool {
    if normalize_text(expected, case_sensitive) == normalize_text(actual, case_sensitive) {
        return true;
    }
    match (parse_numeric(expected), parse_numeric(actual)) {
        (Some(e), Some(a)) => (e - a).abs() <= tolerance,
        _ => false,
    }
}

fn extract_last_tag(answer: &str, tag: &str) -> Option<String> {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let mut last = None;
    let mut pos = 0;
    while let Some(rel_open) = answer[pos..].find(&open) {
        let content_start = pos + rel_open + open.len();
        let Some(rel_close) = answer[content_start..].find(&close) else {
            break;
        };
        last = Some(
            answer[content_start..content_start + rel_close]
                .trim()
                .to_string(),
        );
        pos = content_start + rel_close + close.len();
    }
    last
}

fn extract_last_boxed(answer: &str) -> Option<String> {
    const PREFIX: &str = "\\boxed";
    let mut last = None;
    let mut pos = 0;
    while let Some(rel) = answer[pos..].find(PREFIX) {
        let brace_start = pos + rel + PREFIX.len();
        if let Some((inner, rest)) = extract_braced(&answer[brace_start..]) {
            last = Some(inner.trim().to_string());
            pos = answer.len() - rest.len();
        } else {
            pos = brace_start;
        }
    }
    last
}

fn extract_braced(input: &str) -> Option<(&str, &str)> {
    let inner = input.strip_prefix('{')?;
    let mut depth = 1usize;
    for (idx, ch) in inner.char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some((&inner[..idx], &inner[idx + 1..]));
                }
            }
            _ => {}
        }
    }
    None
}

fn strip_prefix_ci<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    s.get(..prefix.len())
        .filter(|head| head.eq_ignore_ascii_case(prefix))
        .map(|_| &s[prefix.len()..])
}

fn strip_digit_commas(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    for (i, ch) in s.char_indices() {
        if ch == ','
            && i > 0
            && i + 1 < bytes.len()
            && bytes[i - 1].is_ascii_digit()
            && bytes[i + 1].is_ascii_digit()
        {
            continue;
        }
        out.push(ch);
    }
    out
}

fn normalize_text(raw: &str, case_sensitive: bool) -> String {
    let mut s = raw.trim();
    loop {
        if s.starts_with("$$") && s.ends_with("$$") && s.len() >= 4 {
            s = s[2..s.len() - 2].trim();
        } else if s.starts_with('$') && s.ends_with('$') && s.len() >= 2 {
            s = s[1..s.len() - 1].trim();
        } else {
            break;
        }
    }
    let collapsed = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if case_sensitive {
        collapsed
    } else {
        collapsed.to_lowercase()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hone_core::types::TaskConstraints;

    fn task_with(constraints: TaskConstraints) -> Task {
        Task {
            id: "t1".into(),
            domain: Default::default(),
            prompt: "Solve".into(),
            system_prompt: None,
            messages: vec![],
            tools: vec![],
            constraints,
            sandbox: None,
            metadata: serde_json::Value::Null,
        }
    }

    fn rollout_with(answer: &str) -> Rollout {
        Rollout {
            task_id: "t1".into(),
            prompt: "Solve".into(),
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
    fn skips_when_expected_answer_missing() {
        let v = AnswerMatchVerifier::new(AnswerMatchConfig::default());
        let task = task_with(TaskConstraints::default());
        assert!(v.evaluate(&task, &rollout_with("42")).is_none());
    }

    #[test]
    fn extracts_nested_boxed_fraction_and_matches_decimal() {
        let v = AnswerMatchVerifier::new(AnswerMatchConfig::default());
        let task = task_with(TaskConstraints {
            expected_answer: Some("0.75".into()),
            ..Default::default()
        });
        let out = v
            .evaluate(
                &task,
                &rollout_with("First \\boxed{1}, so \\boxed{\\frac{3}{4}}."),
            )
            .unwrap();
        assert!(out.passed);
        assert!((out.score - 1.0).abs() < 1e-9);
        assert!((out.metrics["matched"] - 1.0).abs() < 1e-9);
    }

    #[test]
    fn extracts_last_custom_tag() {
        let v = AnswerMatchVerifier::new(AnswerMatchConfig::default());
        let task = task_with(TaskConstraints {
            expected_answer: Some("42".into()),
            answer_tag: Some("answer".into()),
            ..Default::default()
        });
        let out = v
            .evaluate(
                &task,
                &rollout_with("<answer>7</answer> wait <answer> 42 </answer>"),
            )
            .unwrap();
        assert!(out.passed);
    }

    #[test]
    fn extracts_gsm8k_marker_with_commas() {
        let v = AnswerMatchVerifier::new(AnswerMatchConfig::default());
        let task = task_with(TaskConstraints {
            expected_answer: Some("1250".into()),
            ..Default::default()
        });
        let out = v
            .evaluate(&task, &rollout_with("Step 1\n#### 1,250"))
            .unwrap();
        assert!(out.passed);
    }

    #[test]
    fn respects_tolerance_and_case_sensitivity() {
        let task_tol = task_with(TaskConstraints {
            expected_answer: Some("3.14".into()),
            answer_tolerance: Some(0.01),
            ..Default::default()
        });
        let v_default = AnswerMatchVerifier::new(AnswerMatchConfig::default());
        assert!(
            v_default
                .evaluate(&task_tol, &rollout_with("3.145"))
                .unwrap()
                .passed
        );
        assert!(
            !v_default
                .evaluate(&task_tol, &rollout_with("3.2"))
                .unwrap()
                .passed
        );

        let task_case = task_with(TaskConstraints {
            expected_answer: Some("Paris".into()),
            ..Default::default()
        });
        assert!(
            v_default
                .evaluate(&task_case, &rollout_with("Final Answer: paris"))
                .unwrap()
                .passed
        );

        let v_cs = AnswerMatchVerifier::new(AnswerMatchConfig {
            case_sensitive: true,
            ..Default::default()
        });
        assert!(
            !v_cs
                .evaluate(&task_case, &rollout_with("Final Answer: paris"))
                .unwrap()
                .passed
        );
        assert!(
            v_cs.evaluate(&task_case, &rollout_with("Final Answer: Paris"))
                .unwrap()
                .passed
        );
    }
}
