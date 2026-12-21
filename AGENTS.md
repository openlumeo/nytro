# AGENTS.md — Contributor & AI-Agent Engineering Guide for `pyrattle`

## Core Invariants (Non-Negotiable)
1. **G1 (Zero External Dependencies):** All Rust crates (`crates/*`) use Rust `std` ONLY. Core Python (`python/pyrattle/__init__.py`, `_cli.py`, `doctor.py`, `fix.py`, `ci_tools.py`, `arrow_udf.py`, `stdlib/`) must import cleanly with Python stdlib ONLY (`numpy` and `torch` are optional extras).
2. **G2 (No Proof, No Run):** Never execute, register, patch, or serve a kernel without independent `pyrattle-check` verification (`witnesses_bound=true`). Never silently fall back across backends without explicit `--allow-fallback` opt-in.
3. **G3 (Frozen `PyVIR` Anchor):** All backends (`c`, `rust`, `metal`, `cuda`, `lean4`, `vm`) lower from the exact same canonical `.pyvir` bound by FIPS 180-4 SHA-256.
4. **G4 (Minimal Independent TCB):** `crates/pyrattle-checker/**` MUST NEVER depend on `crates/pyrattle-cli`. Changes to `crates/pyrattle-checker/**` or `crates/pyrattle-runtime/**` require 2 reviewers (`CODEOWNERS`).

## Core TCB Files (High-Assurance Review Zone)
- `crates/pyrattle-checker/src/lib.rs` (certificate parser, arithmetic checker, threat-model bounds)
- `crates/pyrattle-checker/src/pyvir_audit.rs` (independent lockstep semantic witness binder)
- `crates/pyrattle-checker/src/sha256.rs` (FIPS 180-4 SHA-256)
- `crates/pyrattle-runtime/csrc/pyrattle_runtime.c` (64-shard No-GIL Active Borrow Registry)

## Automated 6-Layer Lockstep Rule (`benchmarks/test_v37_phase1_discipline.py`)
Any new `PyVIR` opcode or `.pyrcert` `RULE` MUST appear in lockstep across:
1. `crates/pyrattle-cli/src/{frontend.rs, pyvir.rs}`
2. `crates/pyrattle-cli/src/verifier.rs` (emits `.pyrcert` rule + `.smt2` VC)
3. `crates/pyrattle-checker/src/{lib.rs, pyvir_audit.rs}` (independently parses & binds witness; rejects forged/omitted)
4. `crates/pyrattle-cli/src/{codegen_c_kernels.rs, codegen_rust.rs, codegen_metal.rs, vm.rs}`
5. Red-team test proving fabricated/omitted rule rejection
6. `docs/api_reference.md`

Every `benchmarks/test_*.py` file MUST be registered in `scripts/run_ci.py` (enforced automatically by CI).

## Verification Commands Before Submitting Any PR
```bash
cargo test --workspace
python3 scripts/run_ci.py
python3 benchmarks/test_v19_smt_cuda.py --require-smt
```
