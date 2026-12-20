# Configuration & Workspace

## Checkpoint vs. Inference Weights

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

## Workspace Crates

- **`hone-core`**: Config parsing, hardware probing, 3-tier VRAM/RAM/disk-mmap planner (`hone plan`), `setup`/`doctor`, inference profiles, Batch v2 curation + replay buffer, `RetentionGate`, ledger, and orchestrator.
- **`hone-verifiers`**: Composable deterministic verifiers (`strict_if`, `loop_budget`, `code_sandbox`, `answer_match`).
- **`hone-trainer`**: Trainer protocol, JSONL dataset exporters, pure-Rust GGUF v3 LoRA exporter, and trainer backend runners (`#![forbid(unsafe_code)]`).
- **`hone-cli`**: `hone` CLI binary exposing:
  - `init` — generate `hone.yaml` / `hone.toml` and starter train/eval JSONL tasks (`--mock` for CI)
  - `setup` — provision `.hone/venvs/` and `.hone/bin/` toolchains (`--dry-run` to inspect plan)
  - `doctor` — validate hardware, weights, inference server, and trainer compatibility (`--json`)
  - `plan` — compute 3-tier VRAM / RAM / disk-mmap tensor placement (`--json`)
  - `step` / `run` — execute one generation or `--steps N` sequential generations
  - `ledger` / `rollback` — inspect generation history and roll back active adapter pointers
