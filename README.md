# Hone

Verifier-driven **Recursive Self-Improvement (RSI)** runtime for LLMs.

Hone is not another LoRA/fine-tuning library. It owns the recursive outer loop—wrapping pluggable trainers (`soup`, `unsloth`, `verl`, etc.) with deterministic verification, replay, regression gating, and rollback so improvements compound and regressions don't.

```mermaid
flowchart LR
    P(["Active parent<br/>(gen N)"]) --> R["Rollouts"]
    R --> V["Deterministic<br/>verifiers"]
    V --> C["Curate + replay<br/>(Batch v2)"]
    C --> T["Trainer backend<br/>(weight update)"]
    T --> E["Greedy eval<br/>(temp = 0.0)"]
    E --> G{"RetentionGate"}
    G -->|"pass"| P1(["Promote<br/>(gen N+1)"])
    G -.->|"fail · rollback"| P
    P1 --> R
```

| Layer | Role | Tools |
| --- | --- | --- |
| **RSI Outer Loop** | Rollouts, verification, replay, gating, lineage, rollback | **Hone** |
| **Weight Update** | Single LoRA / QLoRA / RL training step | `soup`, `unsloth`, `oumi`, `verl`, `mlx_lm_lora`, `lorasmith` |
| **Inference** | Serve active adapter & sample rollouts | `llama_cpp`, `strata`, `exllamav3`, `avalon`, `halogen`, `mlx`, `ollama`, OpenAI API |

## Quickstart

**Offline smoke test** (mock inference + trainer):

```bash
cargo run -p hone-cli -- init demo --mock
cargo run -p hone-cli -- step
cargo run -p hone-cli -- ledger
```

**Real hardware**:

```bash
cargo install --path crates/hone-cli
hone init my-project
hone setup        # isolated toolchains under .hone/
hone doctor       # preflight check
hone plan         # VRAM / RAM / disk-mmap plan
hone run --steps 3
hone rollback 0
```

## Documentation

- [Backends & Hardware](docs/backends.md) — hardware matrix, inference engines, API config, trainer backends
- [Verifiers & Retention Gate](docs/verifiers.md) — deterministic verifiers, normalized gating, lineage & rollback
- [Configuration & Workspace](docs/config.md) — `checkpoint_path` vs `inference_path`, crates, CLI commands

## License

[Apache License 2.0](LICENSE.md)
