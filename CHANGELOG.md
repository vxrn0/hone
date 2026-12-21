# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `install.sh` installer script for prebuilt Linux and macOS binaries with SHA-256 verification.
- Automated provisioning for `llama-server`, `basalt`, `avalon`, and `tabbyAPI` in `hone setup`.
- `hone dataset list` and `hone dataset pull` for importing presets and HuggingFace datasets.
- Multi-turn `tool_use` loop with OpenAI-compatible `tools` payloads and live/mock tool execution.
- `ToolUseVerifier` (`tool_use`) and preservation of tool-call transcripts during curation.

### Changed
- Updated `README.md`, `docs/backends.md`, `docs/config.md`, and `docs/verifiers.md` to document installation, zero-touch setup, dataset pull, and multi-turn `tool_use`.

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

[Unreleased]: https://github.com/vxrn0/hone/compare/v0.1.0-beta.1...HEAD
[0.1.0-beta.1]: https://github.com/vxrn0/hone/releases/tag/v0.1.0-beta.1
