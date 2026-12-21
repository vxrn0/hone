# Security Policy

## Supported Versions

Hone is currently in pre-release beta. Security fixes are applied to the latest commit on `main` and the latest beta release.

| Version | Supported |
| --- | --- |
| `0.1.0-beta.x` / `main` | Yes |

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Instead, report vulnerabilities privately through GitHub Security Advisories:

1. Open [Report a vulnerability](https://github.com/vxrn0/hone/security/advisories/new).
2. Describe the issue, affected version/commit, and reproduction steps (or a proof of concept).
3. If relevant, include OS, backend, and config snippets (with secrets redacted).

We will acknowledge your report as soon as possible and coordinate a fix and disclosure timeline with you.

## High-Risk Areas in Scope

Because Hone interacts with external tools and untrusted model outputs, we especially welcome reports involving:

- **`code_sandbox` escapes** or bypasses of timeout / anti-tampering protections.
- **Command injection** in `tool_use` (`exec_cmd`), `hone setup` provisioning, or trainer/inference wrappers.
- **Supply-chain / download integrity** issues in `install.sh`, `.hone/` provisioning, or HuggingFace dataset imports.
- **Path traversal** when writing artifacts, adapters, or ledger/rollback pointers.
