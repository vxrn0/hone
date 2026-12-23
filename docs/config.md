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

- **`hone-core`**: Config parsing, hardware probing, 3-tier VRAM/RAM/disk-mmap planner (`hone plan`), `setup`/`doctor`, inference profiles, adaptive frontier curriculum (`.hone/curriculum.jsonl`), self-play task proposer, System 2 → System 1 reflection loop, Batch v2 curation + replay buffer, `RetentionGate`, ledger, and orchestrator.
- **`hone-verifiers`**: Composable deterministic verifiers (`strict_if`, `loop_budget`, `code_sandbox`, `answer_match`, `tool_use`).
- **`hone-trainer`**: Trainer protocol, JSONL dataset exporters, pure-Rust GGUF v3 LoRA exporter, and trainer backend runners (`#![forbid(unsafe_code)]`).
- **`hone-cli`**: `hone` CLI binary exposing:
  - `init` — generate `hone.yaml` / `hone.toml` and starter train/eval JSONL tasks (`--mock` for CI)
  - `setup` — provision `.hone/venvs/` and `.hone/bin/` toolchains (`--dry-run` to inspect plan)
  - `doctor` — validate hardware, weights, inference server, and trainer compatibility (`--json`)
  - `plan` — compute 3-tier VRAM / RAM / disk-mmap tensor placement (`--json`)
  - `step` / `run` — execute one generation or `--steps N` sequential generations
  - `dataset` — `list` built-in presets (`math`, `code`, `json`) or `pull <preset|owner/dataset>` from HuggingFace
  - `propose` — generate novel verifiable self-play tasks (`strict_if`, `reasoning`, `code`) with eval-leakage guard and optional frontier filter
  - `ledger` / `rollback` — inspect generation history and roll back active adapter pointers

## RSI Controls: Curriculum, Reflection & Self-Play

Configure these optional controls in `hone.yaml`:

```yaml
data:
  propose_per_step: 2        # 0 disables automatic task generation during `hone step` / `hone run`
inference:
  reflection_rounds: 1       # 0 disables System 2 verifier-guided retries during training rollouts
```

- **Adaptive frontier curriculum (`.hone/curriculum.jsonl`)**: Hone tracks rolling per-task pass rates via EMA and prioritizes unseen tasks first, then tasks near the capability frontier (`pass_rate ≈ 0.5`), with a bounded staleness bonus so mastered or difficult tasks are periodically revisited.
- **System 2 → System 1 reflection (`inference.reflection_rounds`)**: When a training rollout fails verification, Hone feeds deterministic verifier outcomes back to the model for up to `reflection_rounds` revision attempts. Winning revised answers are stripped of the draft/feedback transcript before curation so training distills the verified solution into a single System 1 pass. Held-out evaluation stays greedy (`eval_temperature = 0.0`) with **no** reflection.
- **Self-play task proposer (`hone propose` / `data.propose_per_step`)**: Uses the active engine to propose novel verifiable tasks (`strict_if`, `reasoning`, `code`, and `tool_use`) seeded from `train_tasks` (rotating across distinct training domains when `propose_per_step > 0`), skips malformed specs, trivial code asserts, and prompts matching `train_tasks` or near-duplicate `eval_tasks`, assigns collision-free `selfplay_g<gen>_<n>` IDs, and optionally runs frontier solvability checks (`--verify-samples N`, disable with `--no-filter`). Note: self-play `reasoning` answers and `code` tests are model-generated, so review proposed datasets before relying on them for critical runs.

## Multi-Turn `tool_use` Tasks

Tasks with `domain: tool_use` (or a non-empty `tools` array) execute an OpenAI-compatible multi-turn loop sending `tools` and `tool_choice: "auto"` to `/chat/completions`, feeding back `role: "tool"` messages until the model produces a final answer or reaches `max_turns`:

```json
{
  "id": "agent_weather_1",
  "domain": "tool_use",
  "prompt": "What is the weather in Tokyo?",
  "tools": [
    {
      "name": "get_weather",
      "description": "Fetch current weather for a city",
      "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
      "mock_result": "{\"temp_c\": 22, \"cond\": \"sunny\"}"
    }
  ],
  "constraints": {
    "required_tools": ["get_weather"],
    "max_tool_calls": 2,
    "max_turns": 4
  }
}
```

Use `exec_cmd` instead of `mock_result` to run a live tool command (arguments JSON is passed on stdin, with `HONE_TOOL_NAME` and `HONE_TOOL_ARGS` in env).
