# Nytro Verification & TCB Architecture

[Nytro website](https://nytro.openlumeo.com/)

## Trusted Computing Base (TCB)

Nytro separates **proof synthesis** (untrusted compiler) from **proof checking** (minimal zero-dependency TCB):

1. **`nytro-check` (`crates/nytro-checker`)**:
   - Standalone zero-dependency binary (`~9,400` LOC across `lib.rs`, `main.rs`, `pyvir_audit.rs`, `fp_range.rs`, `int_range.rs`, `ptx_audit.rs`, `sha256.rs`; Rust `std` only).
   - Verifies FIPS 180-4 SHA-256 binding between `.pyrcert` and frozen `.pyvir`.
   - **Lockstep Foundational Semantic Witness Binder (`pyvir_audit.rs`)**: Walks every frozen `PyVIR` statement and expression in lockstep with `.pyrcert` across all 22 proof rules, closing omitted-obligation (`OBLIGATION_OMITTED`), fabricated-witness (`WITNESS_FABRICATED`), rule-swapping (`WITNESS_MISMATCH`), and vacuous-context attacks across:
     - 1D/2D/3D array & `LocalArray[T, N]` bounds (`BOUNDS_INT`, `BOUNDS_2D`, `BOUNDS_3D`, `BOUNDS_SMT`)
     - Signed integer overflow & shift UB (`OVERFLOW_INT`, `OVERFLOW_REL`, `SHIFT_UB`)
     - Floating-point domain & finiteness safety (`DIV_NONZERO_F64`, `SQRT_DOMAIN`, `LOG_DOMAIN_F64`, `FP_FINITE`, `CAST_FLOAT_INT`, IEEE-754 NaN-safe narrowing)
     - Multi-core & GPU data-race freedom (`PAR_RACE_FREE`, `GPU_RACE_FREE`)
     - `while` loop termination (`WHILE_TERM` with strictly decreasing non-negative measure)
     - Constant-time cryptographic secret-independence (`CONSTANT_TIME`, banning secret-dependent branches and secret-indexed memory accesses)
   - **External SMT Closure (`--smt <file.smt2> --require-external`)**: Replays every `QF_NIA` SMT-LIB 2.6 verification condition independently via `z3` or `cvc5`.
   - **TCB-Bound `PyVIR → C11` Translation Validation (`--tv`)**: Structural correspondence check verifying lowered C11 loop bounds, guarded domains, and kernel structure against frozen `PyVIR`.
2. **`nytro-runtime` (`crates/nytro-runtime`, ~9 KiB C11 staticlib)**:
   - 64-shard cache-line-aligned `[lo, hi)` Active Borrow Interval Registry + N-D strided injectivity guard.
   - Prevents Python buffer aliasing UB BEFORE CPU or GPU dispatch — even under Free-Threaded (No-GIL) multi-threaded Python (`3.13t`).
   - Dynamic RAII `PyCapsule("nytro.metal_pin")` pin lifecycle with GC finalizers & per-thread `pthread_key_t` GPU batching.
3. **Proof-Carrying Boundary Gates**:
   - **No-Proof-No-Op (`nytro.torch_bridge` / `nytro.torch_nn` / `nytro.hf_patch`)**: Refuses to register or patch any PyTorch/HuggingFace op whose `.pyrcert` fails `nytro-check`.
   - **No-Proof-No-Serve (`nytro.serve`)**: Refuses to bind the HTTP socket on an invalid certificate and attaches `X-Nytro-Proof-SHA256` & `X-Nytro-Backend` to every HTTP response.
   - **Pre-`dlopen` Integrity (`nytro/__init__.py`, `nytro/llm/`)**: Every cached `.abi3.so` is verified via `nytro-check` and constant-time `.abi3.so.sha256` comparison BEFORE `dlopen`.

## Explicit Trust Boundary & Numerical Notes

Being transparent about what **is** and **is not** mathematically proved is essential for high-assurance users:

- **Formally Proved & Independently Checked (TCB):** All memory bounds (1D/2D/3D, `LocalArray`, Tier-1 Z3 `BOUNDS_SMT`), signed integer overflow (`OVERFLOW_INT`, `OVERFLOW_REL`), shift UB (`SHIFT_UB`), float domains & finiteness (`DIV_NONZERO_F64`, `SQRT_DOMAIN`, `LOG_DOMAIN_F64`, `FP_FINITE`, `CAST_FLOAT_INT`), loop termination (`WHILE_TERM`), parallel/GPU data-race freedom (`PAR_RACE_FREE`, `GPU_RACE_FREE`), and constant-time secret flow (`CONSTANT_TIME`) are proved on frozen `PyVIR` and independently re-audited by `nytro-check` + optional external Z3 `QF_NIA` replay.
- **Integer Bounds, Overflow, Termination and Postconditions (`BOUNDS_*`, `OVERFLOW_*`, `DIV_NONZERO_INT`, `WHILE_TERM`, `POST_INT`):** decided by one analysis in the checker (`int_range.rs`), which the compiler also calls. `BOUNDS_SMT` is the exception: an SMT solver proves it. The analysis tracks differences between variables and lengths and a few longer linear facts, finds loop invariants itself, and joins the states at every `break` and loop exit. It assumes only what the generated wrapper tests: the preconditions, computed without wrap-around, and that no dimension, and no product of one buffer's non-zero dimensions, exceeds 2^48. A call that breaks either is rejected. `all_in(buf, lo, hi)` ends at the first write to `buf` that may leave the range. Possible wrap-around makes a value unknown.
- **One Meaning per Name (`NAME_REUSED`):** the backends declare each name once per function, so a name keeps one type, and a `local_array` must not hide another name.
- **Float Signs and Comparisons (`POST_F64`, `DIV_NONZERO_F64`, `LOG_DOMAIN_F64`, `sqrt`):** decided by the same range analysis as `FP_FINITE`. A postcondition holds only if the value cannot be NaN. Operands of `/`, `sqrt` and `log` may be NaN, which gives NaN, but every other value must lie in the domain. Underflow counts: `exp(-x)` and `x * y` can be 0.0.
- **Float-to-Integer Casts (`CAST_FLOAT_INT`):** C leaves the cast of NaN, infinity or a value outside the integer type undefined, and processors disagree on the result. The range analysis must show that the operand is not NaN and that its integral part fits. The proved range then bounds indices and integer arithmetic. `f32` limits are rounded first: `2147483647.0` is 2^31 in `f32`. Integers never come from floats without a cast.
- **Finite Results (`FP_FINITE`):** `ensures(finite(out))` is proved by a range analysis in the checker (`fp_range.rs`), which the compiler also calls for its error messages. It tracks an interval and a may-be-NaN flag for every value, including rounding, FMA contraction and loop sums, so finite inputs alone do not prove `x * x` or `x + y`. Bound the inputs (`all_in(buf, lo, hi)`, `requires(x <= c)`), clamp, compute in `f64`, or guard with `isfinite`. Limits:
  - It covers the values a kernel writes. It does not prove that every element of `out` is written.
  - `finite` and float `all_in` preconditions are checked on host buffers. On live GPU tensors they are assumed unless `NYTRO_CUDA_STRICT_FINITE=1` / `NYTRO_ROCM_STRICT_FINITE=1`, which rejects such calls.
  - `exp(x)` needs `x <= 80` in `f64` as well, because some backends evaluate it in `f32`.
- **Differentially Fuzzed (+ Structural `PyVIR → C11` TV):** The lowering from frozen `PyVIR` to native C11, Rust, Metal MSL, and PTX (`codegen_*.rs`) is verified via a 4-way differential fuzzer (`PyVIR VM == C11 == Rust == Metal`) plus TCB-bound `PyVIR → C11` translation validation (`--tv`), rather than a CompCert-style mechanized assembly proof.
- **Serving Shell & Experimental Backends:** HTTP/SSE parsing, scheduler, prefix cache, and GGUF/BPE wrappers are hardened and property-tested rather than covered by `.pyrcert`. `--backend cuda` PTX is marked **Experimental** until validated on live NVIDIA GPU CI hardware.
- **Floating-Point Transcendentals (`f32`):** The C11 backend uses SIMD-friendly polynomial approximations (`pyr_vec_expf`, `pyr_vec_tanhf`, ~1–3 ULP accuracy) for `f32` `exp`/`tanh` to maximize ML throughput. Applications requiring strict IEEE-754 `libm` rounding should use `f64` or fixed-point `i64`.
