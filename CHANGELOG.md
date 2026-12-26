# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.0-beta.2] - 2026-12-26

Hardening release replacing early `v0.2.0-beta.1` stubs and fixing dead fields/bypasses across `skills`, `harness`, `search`, `rlhf`, and `proposer`.

### Fixed
- **Async RLHF no longer burns labels on `rft`/`grpo`**: added `rlhf.mix_algorithm` (`dpo`/`orpo`); when the primary algorithm does not consume preferences, Hone runs a Stage-2 preference alignment job resumed from Stage-1's adapter (only on backends supporting `mix_algorithm`), and leaves labels unconsumed on unsupported backends or rejected generations.
- **`SkillLibrary::record_usage` is now live** in both `Orchestrator` and `RecursiveHarness`, preventing actively used skills from being pruned as stale.
- **`hone-harness` no longer bypasses `search.strategy` or ignores config/state fields**: enforced `ToolPolicy.max_calls` and `require_validation` via `PolicyToolExecutor`, honored `search_budget`, `reflection_strategy` (including `Contrastive` self-critique), `probe_samples`, and `distill_to_bare_model`, re-ran composed multi-edit harnesses when 2+ edits win, capped `system_prompt_prefix`/`promoted_lessons`, and gated default promotions on held-out `train_tasks`.

### Added
- Stop-word + IDF-weighted retrieval with Bayesian win-rate smoothing, fenced `HelperScript` formatting/extraction, and model-driven `distill_candidate_skill` in `hone-core::skills`.
- Model-assisted `compress_think_trace_with_engine` (with verifier re-check and deterministic fallback), full multi-round reflection in `BestOfN`, and depth/branch-capped `MCTS` with varied sibling critiques.
- Token-Jaccard divergence filtering (`>= 0.15`) and most-divergent pair selection in `rlhf::extract_ambiguous_pairs`.
- Real negative sandbox anti-gaming check (`stats.dropped_gaming`) running generated `Code` task tests against an empty `pass` stub, plus concrete 1-line JSON examples in proposer prompts.

## [0.2.0-beta.1] - 2026-12-26

First beta pre-release of Hone's `v0.2` hybrid RSI runtime, evolving both the agent harness and model weights across generations with backward-compatible `v0.1` configs and ledgers.

### Fixed
- Wrote `dataset::write_tasks_jsonl` and `RetentionGate::write_report_json` atomically via temp file + `sync_all` + `persist` + directory sync.
- Persisted `propose_stats.json` per generation, surfaced `propose_stats` and gate rejection reasons in `hone step` / `hone run`, and added `--json` to `hone run`.

### Added
- **Transfer-gated `SkillLibrary`** (`skills` config, `hone-core::skills`, `hone skills list|inspect|prune`): versioned episodic memory with lexical + domain retrieval, prompt context injection, candidate skill extraction, held-out transfer gate (zero regressions on distinct `train_tasks`), staleness/win-rate pruning, and atomic snapshots.
- **Native Rust `hone-harness` crate** (`harness` config, `HarnessDriver` hook, `hone harness show|reset`): `HarnessState` snapshots, task-level `Propose → Probe → Compose` (supporting both verifier-guided and verifier-free contrastive probing), harnessing-level lesson promotion, and bare-model weight distillation.
- **Multi-branch System 2 → System 1 search** (`search` config, `hone-core::search`): `best_of_n`, `reflection_tree`, and `mcts` test-time search strategies plus verifier-checked `<think>` trace compression while keeping `evaluate_suite` strictly single-pass greedy.
- **Asynchronous rare RLHF** (`rlhf` config, `hone-core::rlhf`, `hone review list|resolve|interactive`): non-blocking `review_queue.jsonl` capture of passing tie-breaks and open-world pairs, resolved preference tracking, and periodic mix-in into `TrainBatchV2.preferences`.
- **Proposer anti-gaming & task evolution**: rejected tautological assertions, `sys.exit`/`os._exit`/bare `except:` swallowing, builtin-only code checks, answer-echoing reasoning prompts, and `tool_use` specs without deterministic fixtures/object schemas; added `ProposeMode::Evolve`/`Mixed` and `hone propose --mode`.
- **Generalized regression gating & rollback**: optional `harness_state_path` and `skills_snapshot_path` fields on `LedgerEntry` and `ActiveState` restored automatically on gate rejection and `hone rollback`.

### Notes
- Verified in CI via unit tests and expanded `--mock` CLI smoke matrix across Linux and macOS. Real-hardware beta validation on live GPU/ML backends is pending before `v0.2.0` stable.

## [0.1.2] - 2026-12-25

Patch release fixing real-hardware trainer backend incompatibilities discovered against `soup-cli 0.78`, `unsloth 2026.12` / `trl 1.20`, `lorasmith 0.1.0`, and `oumi 0.10.1`, and fixing Apple Silicon CI/release builds.

### Fixed
- `soup` (`soup-cli 0.78`): emit `dpo_beta`/`orpo_beta`/`grpo_beta` instead of rejected `training.beta`, and use `data.format: chatml` for GRPO instead of invalid `grpo`.
- `unsloth` (`unsloth 2026.12`, `trl 1.20`): import `unsloth` before `datasets`/`peft` so optimizations apply cleanly, and set explicit `num_generations` in `GRPOConfig` (with `HONE_NUM_GENERATIONS` override) to prevent silently bumping `batch_size` to 8.
- `lorasmith` (`0.1.0`): align CLI flags to `--out`, `--learning-rate`, `--max-len` (removing non-existent flags) and parse `Step X/Y  loss Z` logs in `parse_loss_from_output`.
- `oumi` (`0.10.1`): use registered `text_dpo_jsonl` dataset name and reject unsupported `grpo` in both `oumi` and `hone doctor`.

### Changed
- Switched macOS CI and `aarch64-apple-darwin` release builds to `macos-15-intel` with universal-SDK cross-compilation so Apple Silicon builds no longer fail on GitHub hosted arm64 runner capacity timeouts.

## [0.1.1] - 2026-12-23

Patch release fixing multi-turn `tool_use` export loss, reflection/proposer/replay edge cases, sandbox hardening, and CI coverage.

### Fixed
- Preserved `tool_calls`, `tool_call_id`, and `name` fields in `hone-trainer` `ChatMessage` and avoided duplicating the `user` prompt after multi-turn tool transcripts during dataset export.
- Preserved winning tool-call turns when System 2 → System 1 reflection strips draft/critique history.
- Rotated `data.propose_per_step` across distinct domains present in `train_tasks` instead of always picking the first task's domain.
- Diversified `ReplayBuffer` eviction by retaining the best passing response per distinct `task_id` before filling remaining slots with secondary variants.
- Enabled real `ToolUse` task proposals (`tools` + `required_tools`), rejected trivial `assert True` code tests, and added token-Jaccard near-duplicate filtering against `eval_tasks`.
- Fixed a potential `stdout`/`stderr` pipe deadlock in `DefaultToolExecutor::run_exec_cmd` by draining pipes concurrently on bounded threads.
- Cleared parent environment secrets (e.g., API keys) before executing `code_sandbox` subprocesses and set `HOME`/`TMPDIR` to the sandbox tempdir with `PYTHONNOUSERSITE=1`.
- Scaled Unsloth GRPO `max_completion_length` from `max_seq_len` (with `HONE_MAX_COMPLETION_LENGTH` override) and checked TRL config/trainer signatures defensively.
- Verified `sha256:` `asset.digest` from the GitHub Releases API when downloading prebuilt binaries in `hone setup`.
- Clarified in `hone rollback` output that external inference servers must be restarted to reload the reverted adapter pointer.

### Added
- Optional Linux bubblewrap isolation via `verifiers.code_sandbox.isolation` (`auto` default with safe fallback, `bwrap` strict, or `none`).
- Expanded cloud CI with `rustdoc -D warnings`, `UNSLOTH_WORKER_PY` AST + stubbed `rft`/`dpo`/`grpo` contract tests against real `hone __score`, `install.sh` syntax/shellcheck, a full mock CLI smoke matrix, a macOS test/smoke job, and release binary smoke checks.

### Changed
- Documented `code_sandbox.isolation`, self-play review guidance, `HONE_MAX_COMPLETION_LENGTH`, and CI verification scope honestly in `README.md` and `docs/`.

## [0.1.0] - 2026-12-23

First stable release of Hone.

### Fixed
- Prevented `selfplay_g<gen>_<n>` task ID collisions across repeated `hone propose` calls within the same generation.
- Made self-play proposer JSON extraction tolerant of prose-wrapped fenced JSON blocks.
- Guarded `Orchestrator::run_step` against invoking trainer backends with empty batches, returning an actionable error before tearing down inference.

### Changed
- Documented adaptive frontier curriculum (`.hone/curriculum.jsonl`), System 2 → System 1 reflection (`inference.reflection_rounds`), and self-play task proposing (`hone propose`, `data.propose_per_step`) in `docs/config.md` and `docs/verifiers.md`.
- Updated `README.md` version pinning example to `v0.1.0`.

## [0.1.0-beta.2] - 2026-12-21

### Added
- **Adaptive frontier curriculum** (`CurriculumTracker` in `.hone/curriculum.jsonl`): prioritizes unseen tasks first, then tasks near the model's capability frontier (pass rate near `0.5`) with bounded staleness revisit bonuses.
- **System 2 → System 1 reflection distillation** (`inference.reflection_rounds`): feeds deterministic verifier failures back during training rollouts and strips draft/feedback turns from the winning sample so curation trains single-pass System 1 generation. Eval remains greedy with no reflection.
- **Self-play task proposer** (`hone propose` and `data.propose_per_step`): generates novel verifiable tasks (`strict_if`, `reasoning`, `code`) seeded from `train_tasks`, deduplicates against train and eval sets (preventing eval leakage), and optionally filters for frontier solvability.
- `install.sh` installer script for prebuilt Linux and macOS binaries with SHA-256 verification.
- Automated provisioning for `llama-server`, `basalt`, `avalon`, and `tabbyAPI` in `hone setup`.
- `hone dataset list` and `hone dataset pull` for importing presets and HuggingFace datasets.
- Multi-turn `tool_use` loop with OpenAI-compatible `tools` payloads and live/mock tool execution.
- `ToolUseVerifier` (`tool_use`) and preservation of tool-call transcripts during curation.

### Changed
- Updated `README.md`, `docs/backends.md`, `docs/config.md`, and `docs/verifiers.md` to document installation, zero-touch setup, dataset pull, multi-turn `tool_use`, and core RSI features.

## [0.1.0-beta.1] - 2026-12-20

Initial beta pre-release of Hone.

### Added
- **Workspace crates**: `hone-core`, `hone-verifiers`, `hone-trainer`, and `hone-cli` (`hone`).
- **RSI outer loop**: task/rollout/preference/batch v2 types, parallel rollout orchestrator, dynamic sampling, replay buffer, `RetentionGate` with greedy eval and per-task regression diff, and atomic JSONL generation ledger with rollback.
- **Hardware & memory planning**: capability profiler and 3-tier VRAM / RAM / disk-mmap planner (`hone plan`).
- **Deterministic verifiers**: `strict_if`, `loop_budget`, `code_sandbox` (with anti-tampering and partial scoring), and `answer_match`.
- **Inference backends**: OpenAI-compatible client (with API alias and model override), mock simulator, and managed server profiles for `llama_cpp`, `strata`, `avalon`, `exllamav3` (`tabbyAPI`), `basalt`, `halogen`, `mlx`, and `ollama`.
- **Trainer backends**: training job protocol with atomic I/O, canonical RFT/DPO/RL dataset exporters, safetensors IO, pure-Rust GGUF v3 LoRA exporter, mock simulator, and backend adapters for `soup`, `unsloth`, `lorasmith`, `mlx_lm_lora`, `oumi`, `verl`, and external trainers.
- **Setup & CLI**: isolated runtime manager (`.hone/venvs` via `uv`, `.hone/bin`), declarative setup planner, capability-aware `hone doctor` preflight checks, and `init`/`setup`/`doctor`/`plan`/`step`/`run`/`ledger`/`rollback` commands.
- **Release & CI**: GitHub Actions CI (`fmt`, `clippy`, tests, mock CLI smoke check) and cross-platform release workflow for Linux and macOS (`x86_64`, `aarch64`).

### Notes
- Verified in CI using `--mock` workflows; real-hardware backend coverage is still in progress during the beta period.

[Unreleased]: https://github.com/vxrn0/hone/compare/v0.2.0-beta.2...HEAD
[0.2.0-beta.2]: https://github.com/vxrn0/hone/compare/v0.2.0-beta.1...v0.2.0-beta.2
[0.2.0-beta.1]: https://github.com/vxrn0/hone/compare/v0.1.2...v0.2.0-beta.1
[0.1.2]: https://github.com/vxrn0/hone/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/vxrn0/hone/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/vxrn0/hone/compare/v0.1.0-beta.2...v0.1.0
[0.1.0-beta.2]: https://github.com/vxrn0/hone/compare/v0.1.0-beta.1...v0.1.0-beta.2
[0.1.0-beta.1]: https://github.com/vxrn0/hone/releases/tag/v0.1.0-beta.1
