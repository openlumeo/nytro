# Contributing to Nytro

Thank you for your interest in contributing to **Nytro**!

## Core Engineering Invariants
Every pull request MUST preserve these foundational invariants:
1. **Zero external Rust crate dependencies (`std` only):** `Cargo.toml` across `nytro-cli`, `nytro-checker`, and `nytro-runtime` must remain dependency-free.
2. **Independent Foundational TCB (`nytro-checker`):** Every new proof rule added to `crates/nytro-cli/src/verifier.rs` MUST have a lockstep semantic witness audit in `crates/nytro-checker/src/pyvir_audit.rs` AND adversarial red-team unit tests rejecting both forged and omitted rules.
3. **Zero compiler warnings:** Both `cargo test --workspace` / `cargo build --release` and generated C11/Objective-C extensions must compile cleanly with zero warnings.
4. **Zero-`rustc` end-user wheel:** The PEP 427 wheel built by `scripts/build_wheel.py` must pass `benchmarks/test_v5_release_wheel.py` inside an isolated `/tmp` venv with no `rustc` on `PATH`.

## Local Development Workflow

```bash
# 1. Diagnose your local environment (compiler, Python.h, Z3, GPU)
python3 -m nytro.doctor

# 2. Run Rust unit & TCB soundness tests
cargo test --workspace

# 3. Run the complete multi-stage verification & benchmark CI gate
python3 scripts/run_ci.py

# 4. Run optional live SMT (Z3) and PyTorch integration tests
python3 benchmarks/test_v19_smt_cuda.py --require-smt
.venv_torch/bin/python benchmarks/test_v18_torch_nn.py --require-torch
```

## Security & Soundness Bugs
If you discover a soundness bypass (e.g., an out-of-bounds access, integer overflow, aliasing conflict, or forged `.pyrcert` accepted by `nytro-check`), please follow [SECURITY.md](SECURITY.md).
