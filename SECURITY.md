# Security Policy & Formal Trusted Computing Base (TCB) Boundary

PyRattle is a proof-carrying Python compiler. To keep our formal guarantees transparent and auditable, this document states **precisely what is mathematically proved** and **what remains in the Trusted Computing Base (TCB)**.

---

## 1. What PyRattle Mathematically Proves (Checked by `pyrattle-check`)

For every `@verified` function compiled by PyRattle, the standalone zero-dependency checker (`crates/pyrattle-checker` / `pyrattle-check`) hashes the canonical frozen `PyVIR` IR (FIPS 180-4 SHA-256) and independently re-verifies every proof obligation via lockstep `PyVIR` witness binding (`pyvir_audit.rs`, `witnesses_bound=true`):

1. **Spatial Memory Safety (1D / 2D / 3D Slices):** Every `Slice`, `MutSlice`, `Slice2D`, `MutSlice2D`, `Slice3D`, and `MutSlice3D` read/write index is statically proved in-bounds (`0 <= idx < bound`), including Euclidean-division indexing (`RULE DIV_BOUND`, e.g., GQA `h // kv_groups < dim0(k)` and `q4_0` `k // 2 < cols(w_q4)`, `k // 32 < cols(scales)`) and 3-variable additive bounds (e.g., `0 <= past_len + i < dim1(cache)`).
2. **Signed Integer Overflow & Shift UB Freedom:** Every `i64`/`i32`/`i8` arithmetic operation is proved free of signed overflow, and every shift amount is proved within bit-width bounds (`0 <= shift < width`).
3. **Division-by-Zero & Math Domain Safety:** Every integer/float division denominator is proved nonzero (`DIV_NONZERO`, `DIV_NONZERO_F64`), every `sqrt` argument is proved non-negative (`SQRT_DOMAIN`), and every `log` argument is proved strictly positive (`LOG_DOMAIN_F64`).
4. **Parallel & GPU Data-Race Freedom:** Every `prange` / `gpu_grid` write is proved injective along the parallel induction axis (`RULE PAR_RACE_FREE` / `RULE GPU_RACE_FREE`) with no cross-iteration write-write or read-write hazards.
5. **Certificate Completeness & Anti-Forgery:** `pyrattle-check` rejects missing obligations (`OBLIGATION_OMITTED`), fabricated or swapped proof rules (`WITNESS_FABRICATED`, `WITNESS_MISMATCH`), vacuous preconditions (`PRECOND_VACUOUS`), and `PyVIR` tampering (SHA-256 mismatch).
6. **Zero-Copy Python Seam & No-GIL Aliasing Safety (`pyrattle-runtime`):** At runtime, before any CPU or GPU kernel dispatches, the 64-shard Active Borrow Registry (`[lo, hi)`) + N-D strided injectivity guard rejects mutable aliasing, broadcast stride-0 mutable views, and unverified `requires(...)` violations across concurrent threads.

---

## 2. What Remains in the Trusted Computing Base (TCB)

PyRattle does **not** currently provide a machine-checked compiler backend proof down to native assembly or GPU microcode. The following components are **assumed correct** (and instead validated through differential testing, fuzzing, and 3-backend parity):

| Component | Role | Mitigation / Validation |
|---|---|---|
| `pyrattle-check` (~2k LOC Rust, zero crates) | Independent proof-certificate verifier | 32-attack TCB red-team suite (`test_tcb_completeness.py`) + unit tests |
| `pyrattle-runtime` (~550 LOC C11 / Rust) | Active Borrow Registry + strided guard + `pthread` pool | Multi-threaded borrow storm tests + 2 MiB shard-boundary tests |
| `codegen_c_kernels` / `codegen_metal` / `codegen_rust` | Lowering frozen `PyVIR` to C11, MSL, and Rust (incl. GEMM, FA2, RMSNorm, `q4_0` fast paths) | 4-way differential fuzzing (`PyVIR` VM Oracle == `C11` == `Rust` == `Metal`) + `gradcheck` + NumPy parity |
| `codegen_c_abi3` | CPython `abi3` argument parsing, dynamic `requires(...)` guards, Metal `metal_batch` / `metal_pin` | Thread-local batching, RAII `PyCapsule` pin handles, multi-threaded stress tests |
| Host Compilers & Drivers | System `clang` / `gcc` / `rustc`, Apple `Metal.framework` shader compiler, OS kernel | Out of scope for PyRattle; keep host toolchains patched |
| Python Caller Contracts (`requires(...)`) | Functional specification of what the kernel *should* compute | Dynamic `requires(...)` assertions checked on every call; optional Lean 4 / SMT-LIB2 export for deeper functional proofs |

---

## 3. Floating-Point Semantics Notice

- **Finite safety vs. IEEE-754 exactness:** PyRattle proves domain safety (`sqrt(>=0)`, `log(>0)`, `div(!=0)`) for finite inputs satisfying `requires(...)`. Unless explicitly constrained, `NaN` / `±Inf` values passed in input arrays follow standard IEEE-754 propagation (`NaN` comparisons evaluate false; `Metal` and `C11` `-O3` preserve finite arithmetic without `-ffast-math`).
- **SIMD / Parallel Reductions:** Only loops certified under Higham's error-bound audit emit associative SIMD tree reductions (`simd_loops`); GEMM and FlashAttention-2 preserve deterministic reduction schedules validated within `< 1e-4` (`f32`) / `< 5e-3` (`f16`) against `f64`/NumPy references.

---

## 4. Reporting a Soundness or Security Vulnerability

A **soundness bug** — any `@verified` program that passes `pyrattle verify` + `pyrattle-check --pyvir` yet exhibits an out-of-bounds memory access, signed overflow, division by zero, data race, or mutable aliasing breach at runtime — is treated as a **critical security vulnerability**.

Please report soundness or memory-safety bugs privately with a minimal `.py` reproducer and the generated `.pyvir` + `.pyrcert` files before public disclosure.
