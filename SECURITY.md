# Security Policy

## Supported Versions

| Version | Supported |
|---|---|
| `3.0.x` | Yes (active security fixes) |
| `< 3.0.0` | No — please upgrade to `3.0.x` |

---

## Reporting a Vulnerability

**Do not open a public GitHub issue for security vulnerabilities.**

Please report security issues privately via **GitHub Private Vulnerability Reporting** on the repository Security tab (`Security -> Advisories -> Report a vulnerability`), or contact the maintainers via `security@pyrattle.dev`.

### Response SLA
- **Initial acknowledgement:** within 48 hours.
- **Triage & severity classification:** within 5 business days.
- **Coordinated disclosure:** we work with reporters on a fix and publish a GitHub Security Advisory (GHSA) once a patch release is available (default 90-day disclosure window, shortened for actively exploited issues).

---

## Security Architecture & Honest Trust Boundaries (`v3.0.0`)

PyRattle separates **proof synthesis** (the untrusted compiler in `crates/pyrattle-cli/`) from **proof checking** (the small, zero-external-crate Trusted Computing Base in `crates/pyrattle-checker/`).

### What Is Formally Proved
- **Frozen `PyVIR` IR safety (`pyrattle-check` + optional live Z3 `QF_NIA`):** 22 proof rules (`BOUNDS_*`, `OVERFLOW_*`, `DIV_NONZERO_*`, `LOG_DOMAIN_F64`, `FP_FINITE`, `WHILE_TERM`, `PAR_RACE_FREE`, `GPU_RACE_FREE`, `FLOAT_REASSOC_HIGHAM`, `BATCH_INVARIANT`, `CONSTANT_TIME`, `POST_*`, `NON_VACUOUS`, `AEGRAPH_REWRITE`), cryptographically bound to canonical `.pyvir` via NIST FIPS 180-4 SHA-256 and audited in lockstep for completeness (`OBLIGATION_OMITTED`) and witness entailment (`WITNESS_FABRICATED`).
- **Pre-`dlopen` binary integrity:** `pyrattle`, `pyrattle.llm`, and `pyrattle.llm.runtime_guards` verify `.pyrcert` via `pyrattle-check` (`witnesses_bound=true`), check the `.abi3.so.sha256` sidecar using constant-time `hmac.compare_digest` **before** `dlopen`, and bind the loaded module's `__pyrattle_manifest__()["pyvir_sha256"]` back to `.pyvir` and `.pyrcert`.
- **No-GIL aliasing safety:** Sharded `[lo, hi)` Active Borrow Registry (`crates/pyrattle-runtime/`) enforces disjoint mutable/shared buffer borrows across threads before native execution.

### What Is Differentially Fuzzed (Not Yet Mechanically Proved End-to-End)
- **Codegen lowering (`PyVIR -> C11 / Rust / Metal / CUDA PTX`):** Lowering is audited via differential testing against the `PyVIR` reference VM (`pyrattle-cli` VM oracle) and bounded `PyVIR -> C11` translation validation (`--tv`), rather than a mechanized machine-code proof (such as CompCert/AnTT).
- **Host C compiler (`clang`/`gcc`), OS dynamic loader, and GPU drivers:** Part of the external platform TCB.

### Known Scope Limits & Operational Guidance
- **Local cache sidecar threat model:** Plaintext `.abi3.so.sha256` files in `0o700` user cache directories detect corruption and single-file tampering, not an attacker who already has full write access as the same OS user.
- **MCP server (`pyrattle-mcp`):** Localhost stdio only. Rejects `..` traversals, symlinks, oversized lines (`> 8 MiB`) and files (`> 16 MiB`), deep JSON nesting (`> 64`), and custom `python_include` / `runtime_lib` toolchain overrides unless `PYRATTLE_MCP_ALLOW_CUSTOM_TOOLCHAIN=1` is explicitly set.
- **HTTP server (`pyrattle-serve`):** Binds to `127.0.0.1` by default, enforces constant-time `--api-key` verification when configured, and rejects Prometheus label injection. Always place behind TLS and explicit authentication before exposing beyond loopback.
- **Experimental `--backend cuda`:** Marked experimental; requires NVIDIA driver hardware not present on standard CI runners.
