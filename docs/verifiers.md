# Verifiers & Retention Gate

Recursive self-improvement breaks down if reward hacking or quiet regressions compound across generations. Hone pairs deterministic verifiers with a strict retention gate so only genuinely improving candidates advance the lineage.

## Deterministic Verifiers

- **`strict_if`**: Enforces formatting and structural constraints (JSON parsing/schema keys, exact tag wrappers, code blocks, line/word/char limits, forbidden substrings/phrases, and trailing-chatter checks).
- **`loop_budget`**: Penalizes degenerate n-gram repetition, excessive token budgets, and oversized `<think>` reasoning traces.
- **`code_sandbox`**: Runs generated code against test suites in an isolated temp directory with a cleared/allowlisted environment (stripping parent secrets such as API keys), anti-tampering protection on test files, Unix process-group timeout enforcement, and partial test-pass scoring. Set `verifiers.code_sandbox.isolation` to `auto` (default: uses Linux `bwrap --unshare-all` when available and permitted), `bwrap` (require bubblewrap), or `none` (tempdir + cleared env only). When `bwrap` is unavailable, run untrusted workloads inside a container or VM.
- **`answer_match`**: Extracts candidate answers (such as `<answer>` tags or final numeric expressions) and validates exact, case-insensitive, or tolerance-bounded numeric equivalence.
- **`tool_use`**: Activates on `tool_use` tasks (or tasks declaring `tools` / `required_tools`). Validates declared tool names, JSON object arguments, required tool coverage, `max_tool_calls` / `max_turns` budgets, and non-empty final completion after the multi-turn loop.

## Retention Gate & Rollback

- **Greedy Evaluation**: Baseline and candidate evaluations run at `eval_temperature = 0.0` (with `logprobs` disabled and `reflection_rounds` disabled) for reproducible cross-generation comparisons of single-pass System 1 performance.
- **Verifier-Guided Reflection (Training Only)**: When `inference.reflection_rounds > 0`, failing verifier outcomes and details are fed back to the model during training rollouts to produce a corrected candidate. Only the clean original prompt and winning answer are passed to curation.
- **Normalized Metric Gating**: Checks suite-wide `min_overall_delta` and `max_hard_pass_drop`, and enforces `max_sub_metric_drop` strictly on normalized score metrics (`*.score`, `*.matched`, `domain.*`) so raw latency or token counters do not trigger false rejections.
- **Regression Diff, Lineage & Automatic Rollback**: Writes task-level `improved`, `regressed`, and `unchanged` diffs to `retention_report.json`. Accepted candidates become the active `parent_generation` in the atomic JSONL ledger; rejected candidates automatically roll back both the inference server and the active pointer.
