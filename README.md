# Hone

Verifier-driven self-improvement loop for local and multi-platform LLM post-training.

## Overview

Hone orchestrates an automated post-training cycle with deterministic verification, replay-backed curation, isolated LoRA/QLoRA training, and regression-gated promotion:

```text
rollouts -> verifiers -> Batch v2 curation + replay buffer -> LoRA/QLoRA training -> greedy eval + RetentionGate -> atomic ledger & rollback
```

- **Rollouts & Verification**: Generates rollouts via OpenAI-compatible or managed local inference servers and scores completions with composable deterministic verifiers.
- **Batch v2 Curation & Replay**: Filters degenerate/empty responses, drops zero-variance groups under GRPO/DAPO (with dynamic resampling), and mixes historical passing samples from a persistent replay buffer.
- **LoRA / QLoRA Training & Export**: Dispatches `rft`, `dpo`, `orpo`, `grpo`, `ppo`, or `dapo` jobs to isolated Python toolchains or pure-Rust `lorasmith`, with pure-Rust GGUF v3 LoRA export (`#![forbid(unsafe_code)]`) for GGUF inference servers.
- **Retention & Atomic Ledger**: Evaluates candidates greedily (`eval_temperature = 0.0`), gates promotion with per-task regression diffs, records generations atomically in JSONL, and automatically rolls back rejected adapters.

## Quickstart

### Offline / CI Mock Smoke Test

Run the entire self-improvement loop offline with deterministic mock inference and trainer backends:

```bash
cargo run -p hone-cli -- init demo --mock
cargo run -p hone-cli -- setup --dry-run
cargo run -p hone-cli -- doctor
cargo run -p hone-cli -- step
cargo run -p hone-cli -- ledger
```

### Real Hardware Workflow

```bash
cargo install --path crates/hone-cli
hone init my-project
hone setup        # provisions isolated toolchains under .hone/venvs/ (via uv) & .hone/bin/
hone doctor       # capability-aware preflight checks
hone plan         # 3-tier VRAM / RAM / disk-mmap tensor placement plan
hone step         # run 1 generation (or: hone run --steps 3)
hone rollback 0   # roll back the active pointer to a prior accepted generation
```

### Checkpoint vs. Inference Weights

Configure `hone.yaml` (or `hone.toml`) with distinct paths when training and inference consume different formats:

```yaml
model:
  name: Qwen/Qwen2.5-7B-Instruct
  checkpoint_path: models/qwen2.5-7b-hf      # HF SafeTensors + config.json for trainers & `hone plan`
  inference_path: models/qwen2.5-7b.gguf     # .gguf / .hgn / EXL3 weights for inference servers
inference:
  backend: auto
training:
  backend: auto
  algorithm: grpo
```

- `model.checkpoint_path` supplies Hugging Face weights (`.safetensors` + `config.json`) to trainers and the 3-tier memory planner (`hone plan`).
- `model.inference_path` supplies quantized or engine-specific weights (`.gguf`, `.hgn`, or EXL3 directory) to inference servers. If omitted, Hone falls back to `model.checkpoint_path` while excluding inference-only weight files from trainer `checkpoint_path`.

## Hardware Compatibility Matrix

| Platform / Target | Recommended Inference Engines | Recommended Trainer Backends | Notes |
| --- | --- | --- | --- |
| **NVIDIA CUDA** (Ampere / Ada / Hopper) | `llama_cpp`, `strata`, `avalon`, `exllamav3` | `soup`, `unsloth`, `oumi`, `verl` | `verl` requires >= 16 GiB VRAM (recommended >= 24 GiB VRAM) and CUDA |
| **NVIDIA Blackwell** (`sm_120` / `sm_121`) | `basalt`, `llama_cpp`, `exllamav3` | `soup`, `unsloth`, `verl` | `basalt` currently reports `LoraCapability::None` (no adapter hot-load) |
| **AMD ROCm & Strix Halo** (`gfx1151`) | `halogen`, `avalon`, `llama_cpp` | `soup`, `unsloth` | `halogen` runs `ghcr.io/peonist-ai/halogen-flash-server:latest` on port `8731` and disables `logprobs` |
| **Apple Silicon** (Metal / Unified Memory) | `mlx` (`mlx_lm.server`), `llama_cpp` | `mlx_lm_lora` | `mlx_lm_lora` passes `--load-in-4bits` when 4-bit quantization is configured |
| **Vulkan / CPU** | `llama_cpp`, `strata` (`rustingstrata serve`), `ollama` | `lorasmith` | `lorasmith` is pure Rust and supports RFT/SFT (`rft`) mode only |

## Inference Engines & LoRA Capabilities

| Engine (`inference.backend`) | Server / Binary | `LoraCapability` | Behavior |
| --- | --- | --- | --- |
| `llama_cpp` | `llama-server` | `RestartWithGguf` | Restarts server with `--lora-scaled` GGUF adapter |
| `strata` | `rustingstrata serve` | `RestartWithGguf` | Restarts server with `--lora <gguf>:<scale>` |
| `avalon` | `avalon-server` | `RestartWithGguf` | Restarts server with GGUF LoRA adapter |
| `exllamav3` | `tabbyapi` (`tabbyAPI`) | `LiveHotSwap` | Live adapter swap via `/v1/lora/unload` and `/v1/lora/load` |
| `basalt` | `basalt serve` | `None` | Managed Blackwell server; trained adapters are not loaded |
| `halogen` | `podman` (`halogen-flash-server:latest`, port `8731`) | `RestartWithAdapterDir` | Mounts adapter dir; always disables `logprobs` requests |
| `mlx` | `python3 -m mlx_lm.server` | `RestartWithAdapterDir` | Restarts with `--adapter-path` |
| `ollama` | `ollama` (`Modelfile`) | `OllamaModelfile` | Generates `ollama.Modelfile` with GGUF `ADAPTER` and creates derived tag |
| `openai_compat` | External OpenAI-compatible HTTP endpoint | `None` | Remote/external endpoint; trained adapters are not hot-loaded |
| `mock` | In-process deterministic engine | `RestartWithAdapterDir` | Offline testing & CI only |

## Trainer Backends

`hone setup` installs and verifies isolated Python virtual environments under `.hone/venvs/` (via `uv`) and compiled binaries under `.hone/bin/`. When a GGUF-based inference engine or `ollama` is active, Hone converts trained PEFT SafeTensors adapters into GGUF v3 LoRA files using a pure-Rust exporter (`#![forbid(unsafe_code)]`).

| Backend (`training.backend`) | Supported Algorithms | Notes |
| --- | --- | --- |
| `soup` | `rft` (`sft`), `dpo`, `orpo`, `grpo` | Declarative YAML runner; supports `training.stream_layers` |
| `unsloth` | `rft`, `dpo`, `grpo` | Fast LoRA/QLoRA; `grpo` uses `HONE_SCORE_CMD="hone __score --config hone.yaml"` |
| `lorasmith` | `rft` | Pure-Rust LoRA trainer (`rft`/SFT only); ideal for CPU/Vulkan or zero-Python setups |
| `mlx_lm_lora` | `rft` (`sft`), `dpo`, `orpo`, `grpo`, `ppo` | Apple Silicon MLX backend; adds `--load-in-4bits` for 4-bit QLoRA |
| `oumi` | `rft` (`TRL_SFT`), `dpo` (`TRL_DPO`), `grpo` (`TRL_GRPO`) | Runs `oumi train -c ...` in isolated venv |
| `verl` | `grpo`, `dapo` | Runs `python -m verl.trainer.main_ppo`; requires CUDA >= 16 GiB VRAM (>= 24 GiB recommended) |
| `external` | Any configured algorithm | Invokes user command with `--job train_job.yaml` |
| `mock` | Any configured algorithm | Deterministic dummy SafeTensors/GGUF adapter for CI only |

## Verifiers & Retention Gate

### Deterministic Verifiers

- **`strict_if`**: Enforces formatting and structural constraints (JSON parsing/schema keys, exact tag wrappers, code blocks, line/word/char limits, forbidden substrings/phrases, and trailing-chatter checks).
- **`loop_budget`**: Penalizes degenerate n-gram repetition, excessive token budgets, and oversized `<think>` reasoning traces.
- **`code_sandbox`**: Runs generated code against test suites in an isolated temp directory with anti-tampering protection on test files, Unix process-group timeout enforcement, and partial test-pass scoring.
- **`answer_match`**: Extracts candidate answers (such as `<answer>` tags or final numeric expressions) and validates exact, case-insensitive, or tolerance-bounded numeric equivalence.

### Retention Gate & Rollback

- **Greedy Evaluation**: Baseline and candidate evaluations run at `eval_temperature = 0.0` (with `logprobs` disabled) for reproducible comparisons.
- **Normalized Metric Gating**: Checks suite-wide `min_overall_delta` and `max_hard_pass_drop`, and enforces `max_sub_metric_drop` strictly on normalized score metrics (`*.score`, `*.matched`, `domain.*`) so raw latency or token counters do not trigger false rejections.
- **Regression Diff & Automatic Rollback**: Writes task-level `improved`, `regressed`, and `unchanged` diffs to `retention_report.json`. Rejected candidates automatically roll back the active pointer in the atomic generation ledger.

## Workspace Crates & License

- `hone-core`: Config parsing, hardware probing, 3-tier VRAM/RAM/disk-mmap planner (`hone plan`), `setup`/`doctor`, inference profiles, Batch v2 curation + replay buffer, `RetentionGate`, ledger, and orchestrator.
- `hone-verifiers`: Composable deterministic verifiers (`strict_if`, `loop_budget`, `code_sandbox`, `answer_match`).
- `hone-trainer`: Trainer protocol, JSONL dataset exporters, pure-Rust GGUF v3 LoRA exporter, and trainer backend runners (`#![forbid(unsafe_code)]`).
- `hone-cli`: `hone` CLI binary exposing:
  - `init` — generate `hone.yaml` / `hone.toml` and starter train/eval JSONL tasks (`--mock` for CI)
  - `setup` — provision `.hone/venvs/` and `.hone/bin/` toolchains (`--dry-run` to inspect plan)
  - `doctor` — validate hardware, weights, inference server, and trainer compatibility (`--json`)
  - `plan` — compute 3-tier VRAM / RAM / disk-mmap tensor placement (`--json`)
  - `step` / `run` — execute one generation or `--steps N` sequential generations
  - `ledger` / `rollback` — inspect generation history and roll back active adapter pointers

Licensed under the [Apache License, Version 2.0](LICENSE.md).
