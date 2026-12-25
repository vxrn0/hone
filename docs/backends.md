# Backends & Hardware

Hone delegates the inner weight update to swappable trainer backends and serves the active adapter via local or remote inference runtimes.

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
| `openai_compat` / `api` | External OpenAI-compatible HTTP endpoint | `None` | Remote/external endpoint (`api`, `API`, `Api` aliases); trained adapters are not hot-loaded |
| `mock` | In-process deterministic engine | `RestartWithAdapterDir` | Offline testing & CI only |

### Connecting a Model via API

To route inference through an OpenAI-compatible API instead of a local managed server, set `inference.backend` to `api` (or `API` / `openai_compat`):

```yaml
model:
  name: Qwen/Qwen2.5-7B-Instruct
inference:
  backend: api               # accepts api, API, Api, or openai_compat
  base_url: https://api.openai.com/v1
  api_key_env: OPENAI_API_KEY # optional; read from env (omit for unauthenticated endpoints)
  model: gpt-4o-mini         # optional; overrides model.name for API requests
  request_logprobs: false    # set false if your provider rejects logprobs=true
```

## Trainer Backends (Inner Loop)

`hone setup` automatically provisions isolated Python virtual environments under `.hone/venvs/` (via `uv`), source builds under `.hone/src/`, and binaries under `.hone/bin/` (including GitHub release downloads for `llama-server` and `basalt`, CMake build for `avalon`, and `tabbyAPI` clone/venv/launcher for `exllamav3`). When a GGUF-based inference engine or `ollama` is active, Hone converts trained PEFT SafeTensors adapters into GGUF v3 LoRA files using a pure-Rust exporter (`#![forbid(unsafe_code)]`).

| Backend (`training.backend`) | Supported Algorithms | Notes |
| --- | --- | --- |
| `soup` | `rft` (`sft`), `dpo`, `orpo`, `grpo` | Declarative YAML runner; supports `training.stream_layers` |
| `unsloth` | `rft`, `dpo`, `grpo` | Fast LoRA/QLoRA; `grpo` uses `HONE_SCORE_CMD="hone __score --config hone.yaml"` and optional `HONE_MAX_COMPLETION_LENGTH` |
| `lorasmith` | `rft` | Pure-Rust LoRA trainer (`rft`/SFT only); ideal for CPU/Vulkan or zero-Python setups |
| `mlx_lm_lora` | `rft` (`sft`), `dpo`, `orpo`, `grpo`, `ppo` | Apple Silicon MLX backend; adds `--load-in-4bits` for 4-bit QLoRA |
| `oumi` | `rft` (`TRL_SFT`), `dpo` (`TRL_DPO`) | Runs `oumi train -c ...` in isolated venv (`text_sft_jsonl` / `text_dpo_jsonl`; `grpo` not supported yet) |
| `verl` | `grpo`, `dapo` | Runs `python -m verl.trainer.main_ppo`; requires CUDA >= 16 GiB VRAM (>= 24 GiB recommended) |
| `external` | Any configured algorithm | Invokes user command with `--job train_job.yaml` |
| `mock` | Any configured algorithm | Deterministic dummy SafeTensors/GGUF adapter for CI only |
