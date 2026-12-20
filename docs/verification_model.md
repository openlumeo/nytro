# PyRattle Verification & TCB Architecture

## Trusted Computing Base (TCB)

PyRattle separates **proof synthesis** (untrusted compiler) from **proof checking** (minimal zero-dependency TCB):

1. **`pyrattle-check` (`crates/pyrattle-checker`)**:
   - Standalone zero-dependency binary (~1,900 LOC core audit).
   - Verifies FIPS 180-4 SHA-256 binding between `.pyrcert` and frozen `.pyvir`.
   - **Lockstep Foundational Semantic Witness Binder (`pyvir_audit.rs`)**: Walks every frozen `PyVIR` statement and expression in lockstep with `.pyrcert` rules, closing omitted-obligation (`OBLIGATION_OMITTED`), fabricated-witness (`WITNESS_FABRICATED`), rule-swapping (`WITNESS_MISMATCH`), and vacuous-context attacks across:
     - 1D/2D/3D array bounds (`BOUNDS_INT`, `BOUNDS_2D`, `BOUNDS_3D`, `DIV_BOUND`)
     - Signed integer overflow & shift UB (`OVERFLOW_INT`, `SHIFT_UB`)
     - Floating-point domain safety (`DIV_NONZERO_F64`, `SQRT_DOMAIN`, `LOG_DOMAIN_F64`, IEEE-754 NaN-safe narrowing)
     - Multi-core & GPU data-race freedom (`PAR_RACE_FREE`, `GPU_RACE_FREE`)
     - `while` loop termination (`WHILE_TERM` with strictly decreasing non-negative measure)
   - **External SMT Closure (`--smt <file.smt2> --require-external`)**: Replays every `QF_NIA` SMT-LIB 2.6 verification condition independently via `z3` or `cvc5`.
2. **`pyrattle-runtime` (`crates/pyrattle-runtime`, ~9 KiB C11 staticlib)**:
   - 64-shard cache-line-aligned `[lo, hi)` Active Borrow Interval Registry + N-D strided injectivity guard.
   - Prevents Python buffer aliasing UB BEFORE CPU or GPU dispatch — even under Free-Threaded (No-GIL) multi-threaded Python.
   - Dynamic RAII `PyCapsule("pyrattle.metal_pin")` pin lifecycle with GC finalizers & per-thread `pthread_key_t` GPU batching.
3. **Proof-Carrying Boundary Gates**:
   - **No-Proof-No-Op (`pyrattle.torch_bridge` / `pyrattle.torch_nn`)**: Refuses to register any PyTorch custom op whose `.pyrcert` fails `pyrattle-check`.
   - **No-Proof-No-Serve (`pyrattle.serve`)**: Refuses to bind the HTTP socket on an invalid certificate and attaches `X-PyRattle-Proof-SHA256` to every HTTP response.
