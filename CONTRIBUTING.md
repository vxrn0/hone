# Contributing to Hone

Thanks for contributing to Hone! Whether you are fixing a bug, adding a backend profile, improving a verifier, or updating docs, this guide covers the workflow.

## Workspace Layout

- `crates/hone-core` — config parsing, hardware profiling, 3-tier memory planner, setup/doctor, inference profiles, curation/replay, `RetentionGate`, ledger, and orchestrator.
- `crates/hone-verifiers` — deterministic verifiers (`strict_if`, `loop_budget`, `code_sandbox`, `answer_match`, `tool_use`).
- `crates/hone-trainer` — trainer protocol, dataset exporters, GGUF v3 LoRA exporter, and trainer backend adapters (`#![forbid(unsafe_code)]`).
- `crates/hone-cli` — `hone` CLI binary.
- `docs/` — backend, verifier, and config documentation.

## Before You Open a PR

1. Fork the repository and create a branch from `main`:
   ```bash
   git checkout -b feat/short-description
   ```
2. Keep pull requests focused: one logical change per PR. Avoid mixing unrelated refactors or formatting churn with feature/fix commits.
3. Run the same checks CI runs:
   ```bash
   cargo fmt --all -- --check
   cargo clippy --workspace --all-targets -- -D warnings
   cargo test --workspace
   ```
4. If your change touches CLI flows, run the mock smoke check:
   ```bash
   TMP_DIR="$(mktemp -d)"
   cargo run -p hone-cli -- init demo --mock --dir "$TMP_DIR" --output yaml --force
   cargo run -p hone-cli -- setup --config "$TMP_DIR/hone.yaml" --dry-run
   cargo run -p hone-cli -- doctor --config "$TMP_DIR/hone.yaml"
   cargo run -p hone-cli -- step --config "$TMP_DIR/hone.yaml"
   cargo run -p hone-cli -- ledger --config "$TMP_DIR/hone.yaml"
   rm -rf "$TMP_DIR"
   ```
5. In the PR description, state clearly what was tested on **mock/CI** vs. **real hardware** (OS, GPU/VRAM, inference/trainer backend).

## Commit Style

We use [Conventional Commits](https://www.conventionalcommits.org/):

- `feat(scope): ...` — new functionality
- `fix(scope): ...` — bug fix
- `docs: ...` — documentation only
- `chore: ...` / `ci: ...` / `refactor: ...` / `test: ...`

## Adding Backends or Verifiers

- **Inference / trainer backends**: include unit tests for command/payload construction, update `docs/backends.md`, and note which version of the upstream server/trainer you tested against.
- **Verifiers**: keep verification deterministic and fast, add tests for both passing and adversarial/edge cases, and update `docs/verifiers.md`.

## Changelog & Releases

- Add user-facing changes under `[Unreleased]` in `CHANGELOG.md` using Keep a Changelog categories (`Added`, `Changed`, `Fixed`, `Removed`, `Security`).
- Releases are cut by maintainers from `main` by bumping `version` in `Cargo.toml`, moving `[Unreleased]` entries into the new version section, and pushing a matching `v*` tag (tags containing `-` are automatically published as GitHub pre-releases).

## Security & Conduct

- Do not report security vulnerabilities in public issues — see [SECURITY.md](SECURITY.md).
- Please follow our [Code of Conduct](CODE_OF_CONDUCT.md).
