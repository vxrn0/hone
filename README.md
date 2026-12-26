# Hone

Verifier-driven **Recursive Self-Improvement (RSI)** runtime for LLMs.

Trainer toolkits like `soup`, `unsloth`, `oumi`, `verl`, `mlx_lm_lora`, and `lorasmith` run a single LoRA/RL update on a prepared dataset. Hone owns the outer loop around them—generating fresh rollouts from the active model, verifying them deterministically, gating every update against regressions, and chaining only verified improvements across generations.

## How a Generation Works

```mermaid
flowchart TD
    G0(["Active model · gen N"])

    subgraph COLLECT ["1. Collect & filter signal  (hone step)"]
        direction LR
        R["Rollouts<br/>Sample multiple answers<br/>per training task"]
        V["Deterministic verifiers<br/>Run tests, schema checks,<br/>answer match & loop limits"]
        C["Curate + replay<br/>Drop empty or flat groups;<br/>mix past passing answers"]
        R --> V --> C
    end

    subgraph UPDATE ["2. Update & evaluate"]
        direction LR
        T["Train candidate<br/>One LoRA/RL step via<br/>soup / unsloth / verl / etc."]
        E["Greedy eval<br/>Score candidate at temp = 0.0<br/>on held-out eval tasks"]
        T --> E
    end

    GATE{"RetentionGate<br/>Improved without<br/>regressions?"}
    PROMOTE(["Promote → gen N+1<br/>Record lineage in ledger<br/>& load as next parent"])
    ROLLBACK(["Rollback → gen N<br/>Revert active adapter<br/>& record failure"])

    G0 --> COLLECT
    COLLECT --> UPDATE
    UPDATE --> GATE
    GATE -- "pass" --> PROMOTE
    GATE -- "fail" --> ROLLBACK
    PROMOTE -. "next generation" .-> G0
    ROLLBACK -. "try next batch" .-> G0

    style PROMOTE stroke:#10b981,stroke-width:2px
    style ROLLBACK stroke:#f43f5e,stroke-width:2px
    style GATE stroke:#d97706,stroke-width:2px
    style G0 stroke:#d97706,stroke-width:2px
```

| RSI failure mode | How Hone handles it |
| --- | --- |
| Reward hacking / judge drift | Deterministic verifiers (`code_sandbox`, `strict_if`, `answer_match`, `loop_budget`, `tool_use`) |
| Collapse & catastrophic forgetting | Filters empty/zero-variance groups, resamples dynamically, mixes past wins from a replay buffer |
| Static task ceiling & blind scheduling | Adaptive frontier curriculum (`.hone/curriculum.jsonl`) + self-play task proposer (`hone propose`, `data.propose_per_step`) with eval-leakage guard |
| Test-time compute left on the table | Optional System 2 → System 1 reflection distillation (`inference.reflection_rounds`) verified against single-pass greedy eval |
| Compounding regressions | Greedy eval (`temp = 0.0`), per-task diff gate, atomic JSONL lineage, and automatic rollback |

## Hybrid RSI (`v0.2.0-beta.2`)

Implemented in `v0.2.0-beta.2` (opt-in via `hone.yaml`, full design in [docs/v0.2-architecture.md](docs/v0.2-architecture.md)):
- **Native Rust `hone-harness`** (`hone harness show|reset`) — enforced `ToolPolicy` (`max_calls`, `require_validation`), `search_budget`/`reflection_strategy`/`Contrastive`, `probe_samples`, composed multi-edit re-run, held-out default promotion gate, and `distill_to_bare_model`
- **Transfer-gated Skill Library** (`hone skills list|inspect|prune`) — stop-word + IDF retrieval, LLM distillation + `HelperScript` support, live `record_usage`, and held-out transfer gate
- **Expanded System 2 → System 1 distillation** — `best_of_n` (multi-round reflection), `reflection_tree`, and depth/branch-aware `mcts` composed with Harness², plus model-assisted verifier-checked `<think>` compression
- **Asynchronous rare RLHF** (`hone review list|resolve|interactive`) — Jaccard-divergence pair ranking, non-blocking `review_queue.jsonl`, and Stage-2 `dpo`/`orpo` alignment on RFT/GRPO without burning labels
- **Proposer & gate hardening** — static + negative `pass`-stub sandbox anti-gaming, task evolution (`hone propose --mode evolve|mixed`), stricter `tool_use` synthesis, and generalized snapshot rollback for `HarnessState` / `SkillLibrary`

Next milestone before `v0.2.0` stable: real-hardware beta validation, then recursive self-improvement run on **Inkling 2 mini**.

## Architecture

| Layer | Role | Tools |
| --- | --- | --- |
| **RSI Outer Loop** | Rollouts, verification, replay, gating, lineage, rollback | **Hone** |
| **Weight Update** | Single LoRA / QLoRA / RL training step | `soup`, `unsloth`, `oumi`, `verl`, `mlx_lm_lora`, `lorasmith` |
| **Inference** | Serve active adapter & sample rollouts | `llama_cpp`, `strata`, `exllamav3`, `avalon`, `halogen`, `mlx`, `ollama`, OpenAI API |

## Install

Prebuilt binaries for Linux (`x86_64`, `aarch64`) and macOS (`arm64`, `x86_64`):

```bash
curl -fsSL https://raw.githubusercontent.com/vxrn0/hone/main/install.sh | sh
```

Optional env vars: `HONE_VERSION=v0.2.0-beta.2` (pin a version) and `HONE_INSTALL_DIR=/usr/local/bin` (default: `~/.local/bin`).

From source:

```bash
cargo install --git https://github.com/vxrn0/hone --locked hone-cli
```

## Quickstart

**Offline smoke test** (mock inference + trainer):

```bash
hone init demo --mock
hone step
hone ledger
```

**Real hardware**:

```bash
hone init my-project
hone setup        # isolated toolchains under .hone/
hone doctor       # preflight check
hone plan         # VRAM / RAM / disk-mmap plan
hone run --steps 3
hone rollback 0
```

**Note on verification scope:** CI verifies formatting, Clippy, Rust unit tests, Python worker syntax, and end-to-end `--mock` CLI workflows across Linux and macOS. Real-hardware backend integrations (`soup`, `unsloth`, `verl`, `oumi`, `mlx_lm_lora`, `llama-server`, `tabbyAPI`, etc.) are not exercised in hosted CPU CI; run `hone doctor` and a small `hone step` on your target host first.

## Documentation

- [Backends & Hardware](docs/backends.md) — hardware matrix, inference engines, API config, trainer backends
- [Verifiers & Retention Gate](docs/verifiers.md) — deterministic verifiers, normalized gating, lineage & rollback
- [Configuration & Workspace](docs/config.md) — `checkpoint_path` vs `inference_path`, crates, CLI commands
- [`v0.2.0` Architecture & Roadmap](docs/v0.2-architecture.md) — hybrid RSI plan (`hone-harness`, `SkillLibrary`, MCTS/harness distillation, rare RLHF)

## License

[Apache License 2.0](LICENSE.md)
