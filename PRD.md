# Product Requirements Document (PRD): `pyrattle`

| Metadata | Details |
|---|---|
| **Product Name** | `pyrattle` — Formally Verified Everyday Python Compiler, TCB & Runtime |
| **Current Version** | `v3.0.0` (Auto-Contract Inference `@verified(infer=True)` + Formally Verified Reverse-Mode Autograd `@verified(autograd=True)` + Experimental Zero-SDK CUDA Graphs & 30/30 Fused `Q4_K` PTX + `RULE CONSTANT_TIME` 22nd Rule & Verified RFC 8439 ChaCha20 / FIPS 180-4 SHA-256 / HMAC-SHA256) |
| **License** | Dual-licensed `Apache-2.0 OR MIT` (`LICENSE`, `LICENSE-APACHE`, `LICENSE-MIT`) |
| **Target Platforms** | macOS (`arm64` Apple Silicon), Linux (`manylinux_2_28_x86_64`, `manylinux_2_28_aarch64`), Windows (`win_amd64` deferred pending live CI validation), Python `3.9`–`3.13+` (CPython Stable ABI `abi3` + Free-Threaded `3.13t` `Py_MOD_GIL_NOT_USED`) |
| **Package Footprint** | `~2.3 MiB` PEP 427 self-contained wheel (`zero` external Rust crate deps, `zero` `rustc` required on end-user machines), `~550 KiB` PEP 625 sdist |
| **Verification Status** | **68/68 CI stages passing (incl. permanent `test_gate_teeth.py`)**, **29/29 modules / 2,307 obligations / 1,301/1,301 live Z3 `QF_NIA` VCs `unsat`**, **22/22 proof rules in 6-layer lockstep (incl. `RULE CONSTANT_TIME`)**, **Auto-Contract Inference + Verified Reverse-Mode AD**, **Apple M3 Pro Metal Verified LLM Serving**, **Experimental `--backend cuda` (mock-ABI tested on CI; no NVIDIA GPU in CI)**, **Free-Threaded `3.13t`**, **TCB-Bound `PyVIR→C11` TV**, **VS Code `.vsix`** |
| **Audience** | Engineering, Compiler, ML Systems, Quant/FinTech, Security, Data Platform, & DevEx/CI Teams |

---

## 1. Executive Summary & Product Vision

### 1.1 The Problem
Python is the universal language of ML/AI, quantitative finance, data engineering, and backend orchestration—yet Python's hot paths suffer from an industry-wide **speed-vs-safety dilemma**:

1. **Stay in pure Python:** Safe and readable, but `50×`–`1,400×` too slow for real-time inference, tick-by-tick order matching, columnar UDFs, or binary parsing.
2. **Drop to C / C++ / Cython / CUDA / Triton:** Fast, but re-introduces catastrophic silent failure modes—heap/stack out-of-bounds (OOB) reads/writes, signed integer overflow, buffer-aliasing UB under No-GIL threads, GPU write races, infinite-loop DoS on malformed inputs, and silent `NaN`/`Inf` poisoning.
3. **Rewrite in Rust / Formal Methods (Coq, Lean, Rattle):** High assurance, but high adoption friction—requires switching languages, maintaining FFI glue, or writing `5×`–`10×` proof lines per line of implementation.

### 1.2 The Product Vision
> **PyRattle hardens the everyday layer**—the ML kernels, data pipelines, financial engines, and parsers/codecs written daily by millions of Python developers.

`pyrattle` compiles a clean, typed `@verified` Python subset through a **frozen canonical intermediate representation (`PyVIR`)** into **formally proved, bounds-elided, multi-core CPU & GPU native code** packaged as tiny CPython `abi3` extensions—while separating **proof synthesis** (untrusted compiler) from **proof checking** (a tiny, zero-dependency, cryptographically bound Trusted Computing Base `pyrattle-check` + optional live external Z3 SMT closure).

### 1.3 Competitive Positioning

| Capability | Pure Python / NumPy | Numba / Cython | Triton / CUDA C++ | Anthropic Rattle | **`pyrattle` (`v3.0.0`)** |
|---|---|---|---|---|---|
| **Authoring Language** | Python | Python / Cython | Python DSL / C++ | `.rt` + AnTT | **Everyday Python (`@verified`)** |
| **Mathematical Safety Proof** | None | None | None | Full ELF binary proof | **Proved on frozen `PyVIR` + `pyrattle-check` TCB + Live Z3 `QF_NIA` (lowering 4-way fuzzed)** |
| **Zero-Copy Python Seam** | Native | Partial / GIL-bound | PyTorch-only | None (standalone ELF) | **CPython `abi3` (PEP 3118, DLPack, Arrow C Data Interface) + No-GIL Borrow Registry** |
| **End-User Install** | `pip` | `pip` + LLVM / C++ | CUDA Toolkit | Rattle toolchain | **`~2.3 MiB` wheel, zero `rustc`, zero external Rust/Py deps** |
| **CPU Multi-Core + GPU** | NumPy BLAS only | CPU / partial CUDA | NVIDIA GPU only | x86-64 AVX2/512 | **C11 NEON/AVX2 `prange` + Rust + Apple Metal GPU + Dynamic `libcuda` PTX** |
| **AI Agent Self-Healing** | Unit tests only | Unit tests only | Unit tests only | Manual / proof agent | **Live Z3 `(get-model)` counterexamples + `pyrattle fix` + MCP v2** |

*Key differentiation vs. Anthropic Rattle:* Rattle proves standalone native binaries down to x86 machine-code decoders (ideal for small foundational system artifacts with a `5×`–`10×` proof ratio). **PyRattle** targets everyday Python production workloads with `0`–`5` lines of `requires`/`ensures`/`invariant` annotations, zero-copy Python/PyTorch/Arrow/LLM seams, and an automated Z3/CEGIS loop.

---

## 2. Product Goals, Non-Goals & Core Design Principles

### 2.1 Core Principles
1. **Zero-Dependency TCB & Compiler:** All Rust crates (`pyrattle-cli`, `pyrattle-checker`, `pyrattle-runtime`) use **Rust `std` only** (zero crates.io supply-chain risk). All Python packaging and core runtime features use **Python stdlib only** (`numpy` and `torch` are optional extras).
2. **Zero-`rustc` End-User Experience:** Default codegen emits clean single-TU C11 (`--backend c`) compiled with the system C compiler (`clang`/`gcc`) into `~50–135 KiB` `.abi3.so` binaries. End users never install Rust.
3. **Proof-Carrying Execution ("No-Proof-No-Run"):**
   - **No-Proof-No-Op:** `pyrattle.torch_bridge` / `torch_nn` / `patch_huggingface` refuses to register or patch any op whose `.pyrcert` fails `pyrattle-check`.
   - **No-Proof-No-UDF:** `pyrattle.arrow_udf` audits every `@verified_udf` via `pyrattle-check` before wrapping.
   - **No-Proof-No-Serve:** `pyrattle-serve` refuses to bind its HTTP socket if kernel attestation fails, and emits `X-PyRattle-Proof-SHA256` on every response.
   - **Pre-`dlopen` Binary Attestation:** Every cached `.abi3.so` is verified against its `.abi3.so.sha256` sidecar before `dlopen` (trapping tampered binaries immediately).
4. **Progressive Adoption Ladder (Levels 1 → 3):**
   - **Level 1 (Zero Proofs Written):** `import pyrattle.stdlib`, `pyrattle.patch_huggingface(model)`, `pyrattle.torch_nn`, or `pyrattle-serve model.gguf`.
   - **Level 2 (Everyday `@verified` / `@verified_udf`):** Write 10–50 lines of typed Python with 2–4 `requires(...)` lines; let `pyrattle fix` / Z3 counterexamples guide fixes.
   - **Level 3 (High-Assurance Systems & CI):** Full `while` + `decreases(...)`, `LocalArray[T, N]`, `finite(x)`, `--require-smt` Z3 closure, `pyrattle diff-proofs` PR gates, and PEP 740 attestations.

### 2.2 Explicit Non-Goals (Current Scope)
- **Arbitrary Dynamic Python Compilation:** PyRattle does *not* compile arbitrary dynamic objects, Python dicts/lists/classes, exceptions, or dynamic heap allocation inside `@verified` kernels. Kernels operate on typed scalars, 1D/2D/3D contiguous views (`Slice`/`MutSlice`), and compile-time-bounded stack `LocalArray[T, N]`.
- **CompCert-Style Machine-Code Translation Validation:** Formal proofs are machine-checked on frozen `PyVIR` (not x86/ARM64 assembly). Lowering from `PyVIR` → C11 / Rust / Metal / PTX is verified via a 4-way differential fuzzer (`PyVIR VM == C11 == Rust == Metal`), not mechanized assembly translation validation.
- **Native Windows Wheel Support (Yet):** Current CI and wheels target macOS (`arm64`/`x86_64`) and Linux (`x86_64`/`aarch64`).

---

## 3. Target User Personas, Use Cases & Measured Impact

PyRattle serves **5 primary engineering personas**. Every feature in `v3.0.0` maps directly to at least one persona's production workflow.

---

### Persona 1: ML / AI Systems Engineer
- **Who:** Engineers building, optimizing, fine-tuning, or serving Transformer / LLM workloads in PyTorch, HuggingFace, or standalone edge/Apple Silicon deployments.
- **Core Pain Points:** Slow eager Python ops; `torch.compile` graph breaks; brittle custom C++/CUDA/Triton kernels with silent OOB writes, race conditions, or NaN explosions; large serving stacks with unverified kernels and runtime glue (`vLLM`, `llama.cpp`) where kernel/memory bugs are hard to prove absent.
- **How They Use PyRattle:**
  1. **1-Line Drop-In:** `pyrattle.patch_huggingface(model)` or `pyrattle.torch_nn` (`VerifiedRMSNorm`, `VerifiedGELU`, `VerifiedLogSoftmax`, `VerifiedFlashAttention`, `VerifiedTransformerBlock`).
  2. **Custom Verified Training & GPU Kernels:** `@verified(target="metal")` / `pyrattle.autograd` + `torch.library.custom_op` with verified forward + backward passes.
  3. **Standalone Verified LLM Serving:** `pyrattle-serve Meta-Llama-3.1-8B-Instruct.Q4_0.gguf --port 8080 --slots 4` (OpenAI-compatible `/v1/chat/completions` + SSE + Prometheus `/metrics` + optional `--speculative-draft`).
- **Before vs. After:**

| Metric | Pure Python / PyTorch | Unchecked C++ / Triton / `llama.cpp` | **PyRattle (`v3.0.0`, Apple M3 Pro)** |
|---|---|---|---|
| **Meta Llama-3.1 8B (`Q4_0` + `Q6_K`)** | Slow / heavy stack | Opaque C++, unproved | **`25.61 tok/s` B=1 (`112.4 GB/s` = 74.9% M3 Pro peak), `57.20 tok/s` B=4, `97.17 tok/s` B=8**, `322` Metal dispatches (`B>1`), `0` fallbacks |
| **Meta Llama-3.2 1B & Qwen2.5-1.5B** | Heavy stack | Unproved kernels | **`124.71 tok/s` B=1 / `277.02 tok/s` B=4 / `418.91 tok/s` B=8 (1B)**; **`61.1 tok/s` (Qwen2.5 `Q4_K_M`)**; live verified QLoRA |
| **PyTorch 2.16.0 CPU Drop-In (`torch_nn`)** | Baseline PyTorch | Manual C++ / graph breaks | **Beats PyTorch `2.16.0` CPU on 3/4 verified LLM ops** (`RMSNorm 1.21×`, `SwiGLU 1.21×`, `Logit Softcap 2.03×`; `GeGLU 0.88×`), **`0` graph breaks** |
| **FlashAttention-2 GQA (`32Q/8KV × 1024 × 64`)** | `145.23 ms` (`128 MiB` $O(T^2)$) | Hand-written GPU, race risk | **`23.92 ms` CPU (`179.8 GF/s`, `6.07×`, `0 MiB`)**; **`671.5 GF/s` Fwd / `710.3 GF/s` Bwd on Metal** |
| **2048×2048 `f16` GEMM & 4M GELU** | `6.20–10.06 ms` (NumPy) | Unproved memory safety | **`4.37 TFLOP/s` Metal `f16` GEMM (`3.93 ms`)**; **`0.87 ms` GELU (`7.16×–11.6×`)**; GPU write races blocked pre-codegen |

- **Proof & Stability Scope:** Kernels are formally proved on frozen `PyVIR` (`X-PyRattle-Proof-SHA256` attests kernels); lowering is 4-way differentially fuzzed. `--backend cuda` and Lean 4 export are marked **Experimental** pending live NVIDIA hardware CI. Single-stream M3 Pro numbers are supplemented by a reproducible multi-client (`1/4/8`) concurrency harness and model-accuracy KL gates.

---

### Persona 2: Quant / FinTech Engineer
- **Who:** Quantitative researchers, HFT/execution engineers, risk & pricing developers working on order books, VWAP/TWAP, fixed-point accounting, factor models, and regulatory model-risk validation.
- **Core Pain Points:** Python loops are `100×` too slow for tick-by-tick simulation; C++/Cython risks silent `i64` notional overflow, zero-volume divide-by-zero, infinite matching loops, or silent `NaN`/`Inf` poisoning into live P&L; unit tests cannot prove absence of edge-case blowups for compliance/model-risk audits.
- **How They Use PyRattle:**
  1. **Zero-Proof Stdlib:** `from pyrattle.stdlib import finance` (`vwap`, `sharpe_ratio`, `weighted_mid_price`).
  2. **Verified Custom Pricing / Matching:** `@verified` with `all_in(...)` liquid element refinements, `while` + `decreases(...)`, and `requires(finite(x))` / `ensures(finite(result))` (`RULE FP_FINITE`).
  3. **Compliance Artifacts:** Ship `.pyrcert` + `.smt2` + `--bundle` SHA-256 attestations alongside `.abi3.so` to prove deployed math matches audited source.
- **Before vs. After:**

| Metric | Pure Python | Unchecked NumPy / C | **PyRattle (`v1.6.0`)** |
|---|---|---|---|
| **Limit Order-Book Matching (`60,014` fills)** | `18.11 ms` | Fast, unproved | **`0.249 ms` (`241.2M fills/s`, `72.8×`)** + `WHILE_TERM` termination proved |
| **100K-Tick Fixed-Point VWAP** | `8,150 µs` | `48.58 µs` (silent overflow risk) | **`45.61 µs` (`179×` Python, `1.07×` NumPy)** + `i64` `OVERFLOW_LOOP` proved (`50.8 KiB` `.abi3.so`) |
| **100K-Row Nullable Factor UDF** | `~13.9 ms` | Copies or custom C++ | **`0.242 ms` (`57.5×`)**, zero-copy Arrow |
| **1M-Tick Timestamp Binary Search** | `3.38 µs` | Fast, unproved | **`0.38 µs` (`9.0×`)** + termination proved |
| **`NaN`/`Inf` & Binary Tamper Audit** | Runtime surprises | None | **`RULE FP_FINITE` + C11 `isfinite` traps + `83–443 µs` TCB check + 1-bit tamper detection** |

- **Proof Scope:** Fixed-point overflow, termination, and `finite(x)` (`RULE FP_FINITE`) are proved on frozen `PyVIR` and independently re-audited by `pyrattle-check` (`witnesses_bound=true`).

---

### Persona 3: Backend & Security Engineer
- **Who:** Infrastructure, API gateway, protocol, compression, and security engineers parsing untrusted network bytes, payloads, archives, and telemetry in Python services.
- **Core Pain Points:** Pure Python parsers are too slow; wrapping C parsers (`zlib`, custom C decoders) is the #1 source of buffer overflow CVEs, heap corruption, zip-bombs, and infinite-loop DoS bugs.
- **How They Use PyRattle:**
  1. **Zero-Proof Stdlib:** `from pyrattle.stdlib import codecs` (`crc32`, `validate_utf8`, `tokenize_json`, `deflate_decode_fixed`, `scan_protobuf`).
  2. **Zero-Heap Verified Parsers:** Write parsers in Python using stack-allocated `LocalArray[T, N]` (`1..=65536`), unsigned bit-ops (`^`, `u32`, `ushr`, `popcount`, `ctz`, `bitrev`), `Tuple` returns, and `while` + `decreases(...)`.
  3. **Hardened Runtime:** Pre-`dlopen` `.abi3.so.sha256` verification, `0700` cache permissions, and the `8.4 KiB` Active Borrow Registry blocking cross-thread mutable aliasing.
- **Before vs. After:**

| Metric | Pure Python | Unchecked C / Cython | **PyRattle (`v1.6.0`)** |
|---|---|---|---|
| **LZ4 Block Decompress (`1.10 MB`)** | `18.1 MB/s` | Classic OOB / zip-bomb CVE risk | **`25.97 GB/s` (`1,431.7×` Python)**, `64/64` hostile zip-bombs safely return `-1`, termination proved |
| **RFC 3629 UTF-8 Validator (`1.28 MB`)** | Slow loop | Unproved pointer math | **`2.91–2.96 GB/s`**, `Tuple` return, `6/6` hostile sequences rejected |
| **RFC 1951 DEFLATE (`Fixed-Huffman` + `Stored`)** | `zlib` (unsafe C) | Historical CVE surface | **Bit-exact vs `zlib`**, zero heap (`LocalArray[i32, 512]` + `bitrev`), corrupt/overflow returns `-1`, Z3 `unsat` |
| **JSON, Protobuf, CRC-32, Varint, RLE** | `16.8 ms` (50K varints) | Manual bounds / C ext | **`92.2 µs` varints (`182×`)**, **`3.31 GB/s` RLE (`70×`)**, **`0.28–0.32 GB/s` CRC-32**, zero-OOB JSON & Protobuf |
| **Supply-Chain & Runtime Safety** | Interpreter overhead | Silent UB / overrun | **Independent `pyrattle-check` TCB (`32+` attacks blocked)**, pre-`dlopen` SHA-256, **8.4 KiB Borrow Registry** |

- **Proof Scope:** Array/stack bounds, `while` termination, and `i64` overflow are proved on frozen `PyVIR` + Z3 `unsat`; lowering is differentially fuzzed against the `PyVIR` VM oracle.

---

### Persona 4: Data & Analytics Engineer
- **Who:** Data platform and analytics engineers building custom UDFs, feature transforms, string sanitizers, and aggregations over Apache Arrow, Polars, DuckDB, and Pandas.
- **Core Pain Points:** Custom Python UDFs fall back to row-by-row Python execution (`50×`–`500×` slowdown); writing native UDFs requires maintaining a separate Rust/PyO3 or C++ extension repo and manually handling Arrow validity bitmaps and string offset buffers.
- **How They Use PyRattle:**
  1. **1-Decorator Arrow UDFs:** `@verified_udf(mode="aggregate"|"map"|"string")` from `pyrattle.arrow_udf` over zero-copy `__arrow_c_array__` PyCapsules (`polars_map_batches`, `register_duckdb_udf`, PyArrow auto-interop).
  2. **Zero-Proof Stdlib:** `from pyrattle.stdlib import data` (`nullable_sum_count`, `nullable_zscore`, `string_ascii_upper`, `ArrowColumn`).
- **Before vs. After:**

| Metric | Pure Python UDF | NumPy / Unchecked Rust/C++ Ext | **PyRattle (`v1.6.0`)** |
|---|---|---|---|
| **100K-Row Nullable Arrow Z-Score** | `~13.9 ms` | Data copy or separate Rust/C++ repo | **`0.242 ms` (`57.5×` Python)**, zero-copy `__arrow_c_array__` (`null_count > 0`, `offset > 0`) |
| **Masked Prefix Sum (Columnar)** | Slow loop | `149.59 µs` (NumPy temp arrays) | **`54.48 µs` (`2.75×` faster than NumPy)**, bit-exact (`50/50` VM fuzz) |
| **Masked Weighted Sum (Columnar)** | Slow loop | `438.14 µs` (NumPy) | **`74.58 µs` (`5.87×` faster than NumPy)**, bounds & overflow proved |
| **Arrow UTF-8 String Views (`format=b'u'`)** | Python `str` loop | Copy to Python strings | **Zero-copy `(offsets: Slice[i32], data: Slice[u8], valid: Slice[u8])`**, nulls preserved |
| **Polars / DuckDB / PyArrow Seam** | Row callbacks | Heavy `rustc`/CMake toolchain | **1 decorator (`@verified_udf`)**, `1.95 MiB` wheel, **zero `rustc`**, immutable writes trapped |

- **Proof Scope:** Arrow UDF kernels enforce **No-Proof-No-UDF** via `pyrattle-check`; host validity-bitmap marshalling is unit/property tested.

---

### Persona 5: AI Coding Agent & CI / Platform Maintainer
- **Who:** Autonomous coding agents (Claude Code, Antigravity, Cursor, Copilot via MCP) generating performance-critical Python kernels, and platform/CI engineers gating PRs in GitHub Actions.
- **Core Pain Points:** AI agents write plausible C/Triton/Python kernels with subtle off-by-one, overflow, or aliasing bugs that pass basic unit tests; CI lacks deterministic proof regression checks.
- **How They Use PyRattle:**
  1. **MCP v2 Agent Loop (`pyrattle-mcp`):** Agents call `pyrattle_explain` (returns live Z3 `(get-model)` concrete counterexamples + caret diagnostics + fix suggestions) and `pyrattle_repair` (multi-step CEGIS fixing up to 4 simultaneous bugs while refusing vacuous spec gaming).
  2. **CLI Auto-Heal:** `pyrattle fix broken_kernel.py --apply` (dry-run unified diff + independent `pyrattle-check` gate before atomic write).
  3. **GitHub PR Gate:** `uses: ./` (`action.yml`) running `pyrattle diff-proofs --require-smt` to comment/fail PRs on any unproved kernel, dropped obligation, or solver regression.
- **Before vs. After:**

| Metric | Standard LLM + Unit Tests | Linters / Type Checkers | **PyRattle (`v1.6.0`)** |
|---|---|---|---|
| **Bug Diagnosis** | Guesswork from test failures | Heuristic warnings | **Live Z3 `(get-model)` concrete counterexamples** (`i=1, len(a)=2`) + Rust-style caret diagnostics |
| **Autonomous Repair (`pyrattle fix` / MCP v2)** | Blind retry loops | None | **Multi-step CEGIS repairs 3+ bugs in 1 shot**, blocks vacuous specs, gates writes on `pyrattle-check` |
| **PR Proof Gate (`pyrattle diff-proofs`)** | Partial test coverage | Style/type checks only | **Blocks PRs on any unproved kernel or regressed obligation** (`<1s` per PR, Markdown + JSON) |
| **Proof Closure & CI Speed** | No formal proof | No solver backing | **29/29 modules, `2,307` obs, `1,301/1,301` Z3 `unsat`**; **68/68 CI stages (incl. `test_gate_teeth.py`)** |
| **Environment Diagnostics & Hygiene** | Manual setup | Ad-hoc checks | **`pyrattle doctor --json`** live self-test, `pyrattle-mcp` injection hardening, PEP 740 attestations |

- **Proof Scope:** Final `pyrattle-check` verification can never be bypassed by repair hooks; `pyrattle fix` defaults to dry-run preview (`--apply` requires explicit opt-in).

---

## 4. End-to-End System Architecture

### 4.1 Compilation, Verification & Execution Pipeline

```mermaid
flowchart TD
    PY["@verified Python Source<br/>(Scalars, Slice 1D/2D/3D, LocalArray, while, prange, gpu_grid)"]
    FE["1. Frontend Parser & Type Checker<br/>(crates/pyrattle-cli/src/frontend.rs)"]
    INL["2. Hygienic Helper Inliner<br/>(inline.rs)"]
    VIR["3. Frozen Canonical PyVIR + FIPS 180-4 SHA-256<br/>(pyvir.rs -> .pyvir)"]
    VER["4. Tier-0 Flux Difference-Logic + Interval + Sign/Finite Verifier<br/>+ Tier-1 Z3 QF_NIA Escalation & (get-model) Counterexamples<br/>(verifier.rs -> .pyrcert + .smt2)"]
    AEG["5. Certifying AEgraph Optimizer<br/>(aegraph.rs -> exact int & pow2 rewrites + Higham SIMD trees)"]
    CG["6. Multi-Target Code Generators<br/>C11/NEON/AVX2 | Rust | Apple Metal MSL | Dynamic libcuda PTX | Lean 4"]
    ABI["7. CPython Stable ABI (abi3) Seam Generator<br/>(PEP 3118, DLPack, Arrow C, isfinite/all_in guards, Borrow Registry)"]
    TCB["8. Independent Zero-Dep TCB: pyrattle-check<br/>(Lockstep PyVIR Witness Binder + SHA-256 + Optional Z3 Replay)"]
    CAS["9. Zero-TCB Proof-CAS + .abi3.so.sha256 + PEP 740 Bundle"]
    RUN["10. Native Execution (No-GIL Active Borrow Registry, ~8.4 KiB C11)"]

    PY --> FE --> INL --> VIR
    VIR --> VER
    VER -- "FAIL: Z3 (get-model) + Caret Diagnostic" --> FIX["pyrattle fix / MCP v2 CEGIS Loop"]
    FIX -.-> PY
    VER -- "PASS" --> AEG --> CG --> ABI --> TCB
    VIR --> TCB
    TCB -- "PASS: witnesses_bound=true" --> CAS --> RUN
    TCB -- "REJECT: forged/omitted/tampered" --> BLOCK["0 Binary Emitted / dlopen Blocked"]
```

### 4.2 Architectural Key Decisions
- **Frozen `PyVIR` as the Single Proof Anchor:** All backends (`c`, `rust`, `metal`, `cuda`, `lean4`, and the `PyVIR` VM differential oracle) lower from the exact same canonical `.pyvir` text. Changing a single byte of `.pyvir` invalidates its SHA-256 hash across `.pyrcert`, `.abi3.so` manifest, and `pyrattle-check`.
- **Single-TU C11 Default Backend (`--backend c`):** Generates one self-contained C11 file (kernels + `abi3` wrapper + optional Objective-C Metal / dynamic `libcuda` driver glue) compiled by system `clang`/`gcc` in `~150–350 ms`, producing `~50–135 KiB` `.abi3.so` extensions (`8.8×` smaller than Rust `cdylib` and requiring **zero `rustc`**).
- **64-Shard No-GIL Active Borrow Registry (`crates/pyrattle-runtime`):** Every mutable/immutable slice entering a kernel registers its exact byte range `[lo, hi)` across 64 cache-line-aligned shards (plus N-D strided injectivity checks). Overlapping `(mut, read)` or `(mut, mut)` slices—including across threads under Free-Threaded Python 3.13+—trap with `ValueError` *before* CPU or GPU dispatch.
- **Auto-Scheduling Certified High-Performance Kernels:** Pattern-matched on verified `PyVIR` while preserving bit-exactness / Higham error bounds:
  - **CPU C11:** Certified L1 + `4×8` register-blocked NEON/AVX2 GEMM (`383.6 GFLOP/s` `f32`, `205.5 GFLOP/s` `f64` on 12 cores), 4-lane Higham SIMD tree reductions, persistent POSIX `pthread` work-stealing `prange` pool, block-tiled FlashAttention-2 (`179.8 GFLOP/s` CPU, `0 MiB` $O(T^2)$).
  - **Apple Silicon Metal (`--backend metal`):** Zero-copy unified memory (`newBufferWithBytesNoCopy`), RAII `metal_pin`, single-commit `metal_batch`, `simdgroup_half8x8` (`4.37 TFLOP/s`) & `simdgroup_float8x8` (`2.13 TFLOP/s`) GEMM, fused-dequant-in-SRAM `q4_0` (`1.33 TFLOP/s`) & `q4_k` (`1.69 TFLOP/s`) GEMM, `float4` SRAM FlashAttention-2 Fwd (`671.5 GFLOP/s`) & 2-pass atomic-free Bwd (`710.3 GFLOP/s`), coalesced `uchar4` `q4_0`/`q4_k`/`q6_k`/`q8_0` GEMV, and transparent C11 fallback for `f64` or headless hosts.
  - **NVIDIA CUDA PTX (`--backend cuda`):** Zero-CUDA-SDK PTX 8.0 (`sm_80`) codegen + dynamic `dlopen("libcuda.so")` driver API runtime (`rmsnorm_2d_f32`, `q4_0_gemv_f32`, `add_bias_2d_f32`, `swiglu_f32`, `vec_add_scaled_f32`) with transparent CPU fallback when no GPU driver is present.

---

## 5. Language & Formal Verification Specification

### 5.1 Supported Types
| Category | Types | Notes |
|---|---|---|
| **Scalars** | `i64`, `i32`, `i8`, `u8`, `f64`, `f32`, `f16`, `bool`, `None` | Strict overflow/domain checks; `f16` uses native FP16 on Metal/ARM64 + portable IEEE soft-`f16` fallback on Linux/x86 |
| **1D Views** | `Slice[T]`, `MutSlice[T]` | Zero-copy PEP 3118, DLPack, & Apache Arrow C Data Interface |
| **2D / 3D Tensors** | `Slice2D[T]`, `MutSlice2D[T]`, `Slice3D[T]`, `MutSlice3D[T]` | Contiguous views with `rows(x)`, `cols(x)`, `dim0(x)`, `dim1(x)`, `dim2(x)` |
| **Stack Arrays** | `LocalArray[T, N] = local_array(T, N)` | Compile-time-bounded (`1 <= N <= 65536`), zero-initialized on C/Rust stack, zero heap allocation, statically proved bounds |
| **Value Structs & Struct Slices** | `@verified_struct class Name:`, `Slice[Struct]`, `MutSlice[Struct]` | Stack-allocated scalar records, zero-copy NumPy structured arrays (`cls.numpy_dtype()`), mixed-type SoA slices, field postconditions (`ensures(result.f >= 0)`, `ensures(finite(result.f))`), mutation, & Python dataclass marshalling |
| **Multi-Value Returns** | `Tuple[T0, T1, ...]` | Arbitrary-arity scalar tuples compiled via out-pointer ABI |

### 5.2 Control Flow, Parallelism & Builtins
- **Loops:**
  - `for i in range(start, end[, step]):` (static bounds + loop-accumulator `OVERFLOW_LOOP` proof)
  - `for i in prange(start, end[, step]):` (multi-core POSIX `pthread` pool; requires proved `RULE PAR_RACE_FREE`)
  - `while cond:` with inductive `invariant(...)` and well-founded `decreases(...)` (`RULE WHILE_TERM`)
  - `for tid in gpu_grid(n):` (Metal / CUDA PTX kernel grid; requires proved `RULE GPU_RACE_FREE`)
- **Branching:** Path-sensitive `if / elif / else` with `break`, `continue`, early `return`, and unreachable-branch abstract join narrowing.
- **Contracts:** `requires(...)`, `ensures(...)`, `all_in(buf, lo, hi)`, `finite(x)` (scalars & slices), `invariant(...)`, `decreases(...)`.
- **Math & Bitwise Builtins:** `sqrt`, `exp`, `log`, `tanh`, `sin`, `cos`, `abs`, `min`, `max`; bitwise `&`, `|`, `^`, `<<`, `>>` plus unsigned helpers `u32(x)`, `ushr(x, s)`, `popcount(x)`, `ctz(x)`, `bitrev(x, nbits)`.
- **Helper Composition:** `@verified` functions may call other `@verified` helper functions (hygienically inlined prior to `PyVIR` emission).

### 5.3 Complete `.pyrcert` Proof Rule Catalog (Independently Audited by `pyrattle-check`)

| Certificate Rule | What It Certifies | Checked By |
|---|---|---|
| `NON_VACUOUS` | Preconditions are satisfiable (prevents `requires(1 == 0)` proof gaming) | TCB + Z3 |
| `BOUNDS_INT` / `BOUNDS_REL` | 1D slice & `LocalArray[T, N]` access `0 <= idx < len(buf)` | TCB + Z3 |
| `BOUNDS_2D` / `BOUNDS_3D` | 2D/3D tensor indexing within `[0, rows/cols/dim0..2)` | TCB + Z3 (`QF_NIA`) |
| `DIV_BOUND` | Floor-div group/quant indexing (`h // kv_groups < dim0(k)`, `k // 32 < cols(scales)`) | TCB + Z3 |
| `BOUNDS_SMT` | Tier-1 Z3 `QF_NIA` escalation for nonlinear/modulo indices (`VC_SHA256` bound) | TCB + Live Z3 |
| `OVERFLOW_INT` / `OVERFLOW_LOOP` | Signed `i64` arithmetic & bounded loop accumulators never overflow (exact `i128`) | TCB + Z3 |
| `DIV_NONZERO_INT` / `DIV_NONZERO_F64` | Integer and float divisors strictly non-zero (IEEE-754 NaN-safe) | TCB + Z3 |
| `LOG_DOMAIN_F64` / `SQRT_DOMAIN` | `log(x)` strictly `> 0.0`, `sqrt(x)` strictly `>= 0.0` | TCB |
| `FP_FINITE` | `finite(x)` finiteness propagation + `ensures(finite(result))` + C11 `isfinite` guards | TCB + `abi3` |
| `WHILE_TERM` | `while` loop `decreases(measure)` stays `>= 0` and strictly decreases every iteration | TCB + Z3 |
| `PAR_RACE_FREE` / `GPU_RACE_FREE` | Disjoint write injectivity across `prange` CPU threads & `gpu_grid` GPU threads | TCB |
| `FLOAT_REASSOC_HIGHAM` | Certified Higham error bound enabling 4-lane SIMD tree reductions | TCB |
| `AEGRAPH_REWRITE` | Certified algebraic rewrite (`x * 2 -> x << 1`, exact identities) | TCB |
| `POST_INT` / `POST_F64` | Function `ensures(...)` postconditions hold on every return path | TCB + Z3 |
| `CONSTANT_TIME` | Cryptographic secret-independence (forbids secret-dependent branches & secret-indexed loads/stores) | TCB |

---

## 6. Security Model, TCB & Threat Boundaries

### 6.1 Trusted Computing Base (TCB)
1. **`pyrattle-check` (`crates/pyrattle-checker`):** Standalone zero-dependency binary. Independently parses `.pyvir`, verifies FIPS 180-4 SHA-256 binding to `.pyrcert`, reconstructs abstract semantics in lockstep (`pyvir_audit.rs`) to defeat omitted-obligation (`OBLIGATION_OMITTED`), fabricated-witness (`WITNESS_FABRICATED`), rule-swapping (`WITNESS_MISMATCH`), and vacuous-spec attacks, and optionally replays `.smt2` through external `z3`/`cvc5`.
2. **`pyrattle-runtime` (`crates/pyrattle-runtime`, `~8.4 KiB` C11 archive):** 64-shard `[lo, hi)` Active Borrow Registry + N-D strided injectivity guard + persistent work-stealing `pthread` pool.
3. **Hardened Runtime & Service Boundaries (verified by `test_v27_security_hardening.py`):**
   - `pyrattle-mcp`: Strict `^[A-Za-z_][A-Za-z0-9_]{0,63}$` `module_name` validation blocking path traversal (`../`) and C-symbol injection; full JSON escaping on all error paths.
   - `pyrattle-serve`: `--max-body-bytes` (`413 Payload Too Large` OOM guard), `Content-Length` validation (`400`), constant-time Bearer `--api-key` auth (`401`), `--max-tokens-limit` clamping, query-string stripping, and non-blocking token-level SSE locking.
   - `abi3` Seam: NULL-pointer, negative-dimension, and `__builtin_mul_overflow` checks across 1D/2D/3D DLPack & Arrow acquisition; UB-free unsigned negation in `pyr_abs_i64`/`pyr_abs_i32`; pre-`dlopen` `.abi3.so.sha256` verification + `0700` JIT cache dir.

### 6.2 Transparent Trust Boundary
- **Proved & Independently Checked:** Memory safety (1D/2D/3D, `LocalArray`, `DIV_BOUND`, `BOUNDS_SMT`), signed integer overflow, shift UB, float domains (`/`/`sqrt`/`log`), `finite(x)`, `while` termination, and CPU/GPU write race freedom on frozen `PyVIR`.
- **Differentially Fuzzed (Not Translation-Validated):** `PyVIR` → C11 / Rust / Metal / PTX lowering is audited by a 4-way differential fuzzer (`PyVIR VM == C11 == Rust == Metal`) and `clang`/`rustc` zero-warning builds.
- **Numerical Rounding Note:** `f32` C11 `exp`/`tanh` uses SIMD polynomial approximations (~1–3 ULP) for ML speed; workloads requiring strict IEEE-754 `libm` rounding should use `f64` or fixed-point `i64`.

---

## 7. Full Product Surface & API Reference

### 7.1 Python Package (`import pyrattle`)
- **Core Decorators & Types:** `@verified(backend="c"|"rust"|"metal", target="metal")`, `@verified_udf(mode="aggregate"|"map"|"string")`, `Slice`, `MutSlice`, `Slice2D`, `MutSlice2D`, `Slice3D`, `MutSlice3D`, `LocalArray`, `local_array`, `Tuple`, `f64`/`f32`/`f16`/`i64`/`i32`/`i8`/`u8`, `VerificationError`.
- **Contracts & Primitives:** `requires`, `ensures`, `all_in`, `finite`, `invariant`, `decreases`, `prange`, `gpu_grid`, `u32`, `ushr`, `popcount`, `ctz`, `bitrev`, `rows`/`cols`/`dim0`/`dim1`/`dim2`.
- **Subpackages & Drop-In Modules:**
  - `pyrattle.stdlib` (`ml`, `finance`, `codecs`, `data`, `catalog()`, `verify_stdlib()`)
  - `pyrattle.arrow_udf` (`ArrowColumn`, `@verified_udf`, `polars_map_batches`, `register_duckdb_udf`)
  - `pyrattle.torch_nn` (`VerifiedRMSNorm`, `VerifiedGELU`, `VerifiedLogSoftmax`, `VerifiedFlashAttention`, `VerifiedTransformerBlock`, `replace_with_verified`)
  - `pyrattle.hf_patch` (`patch_huggingface(model)`)
  - `pyrattle.torch_bridge` & `pyrattle.autograd` (`torch.library.custom_op` + `register_fake` + `register_autograd` + `gradcheck`)
  - `pyrattle.llm` (`verified_llama`, `gguf_loader`, `speculative`, `ml_llama3_verified`)
  - `pyrattle.fix` (`explain_source`, `fix_source`), `pyrattle.doctor` (`doctor()`), `pyrattle.ci_tools` (`diff-proofs`)
  - GPU helpers: `metal_info()`, `metal_batch()`, `metal_pin()`, `aligned_empty()`

### 7.2 Console Entrypoints (Installed Automatically by Wheel)
| Binary / Command | Purpose |
|---|---|
| `pyrattle build <file.py> [--backend c\|rust\|metal\|cuda] [--out-dir DIR]` | Verify, self-check with `pyrattle-check`, and compile `.abi3.so` + `.pyvir` + `.pyrcert` + `.smt2` |
| `pyrattle gpu-build <file.py> --out-dir DIR` | Emit verified `.metal`, `.ptx`, and `.lean` targets |
| `pyrattle doctor [--json] [--no-self-test]` | Environment health probe (binaries, C compiler, `Python.h`, Z3, Metal/CUDA, live `@verified` self-test) |
| `pyrattle lsp` | Built-in zero-dep LSP 3.17 stdio server (live Z3 squiggles, TCB Hover/CodeLens, 1-click Quick Fix) + `editors/vscode/` |
| `pyrattle fix <file.py> [--apply] [--json]` | Run Z3 counterexample diagnosis + multi-step CEGIS repair with unified diff & `pyrattle-check` gate |
| `pyrattle diff-proofs <files...> [--require-smt] [--format md\|json]` | PR proof-diff gate for CI / GitHub Actions (`action.yml`) |
| `pyrattle-check <cert> --pyvir <vir> [--smt <smt2> --require-external] [--bundle <dir>]` | Standalone zero-dep TCB certificate, SMT, & binary tamper verifier |
| `pyrattle-mcp` | Stdio JSON-RPC 2.0 MCP v2 server (`pyrattle_explain`, `pyrattle_repair`, `pyrattle_verify`, `pyrattle_build`) |
| `pyrattle-serve <model.gguf> [--port 8080] [--slots 4] [--api-key KEY] [--speculative-draft DRAFT.gguf]` | Zero-dep OpenAI-compatible verified LLM HTTP server with SSE, `/metrics`, & `X-PyRattle-Proof-SHA256` |

---

## 8. Engineering Repository Map & Onboarding Guide

### 8.1 Workspace Layout
```text
pyrattle/
├── Cargo.toml                         # Rust workspace (zero external crate dependencies)
├── pyproject.toml                     # PyPI METADATA 2.1 package config (v3.0.0)
├── action.yml                         # Reusable GitHub Action (`pyrattle diff-proofs`)
├── .github/workflows/
│   ├── ci.yml                         # Multi-OS (macOS-14 + Ubuntu) × Python 3.9/3.11/3.13 abi3 + live Z3 CI
│   └── release.yml                    # Tagged multi-platform wheel + sdist + PyPI OIDC + PEP 740 release
├── crates/
│   ├── pyrattle-runtime/              # 64-shard No-GIL Active Borrow Registry + pthread pool (C11 + Rust)
│   ├── pyrattle-checker/              # Independent TCB (`pyrattle-check`, FIPS SHA-256, `pyvir_audit.rs`)
│   └── pyrattle-cli/                  # Compiler (`frontend`, `inline`, `pyvir`, `verifier`, `aegraph`, `vm`,
│                                      #   `cas`, `audit`, `codegen_c_kernels`, `codegen_c_abi3`, `codegen_rust`,
│                                      #   `codegen_metal`, `codegen_cuda`, `codegen_gpu`, `codegen_lean4`)
│                                      #   + `bin/pyrattle_mcp.rs`
├── python/pyrattle/                   # Installable Python package + `_bin/` in wheel
│   ├── __init__.py                    # `@verified`, JIT cache, pre-dlopen SHA-256, exports
│   ├── arrow_udf.py                   # Zero-copy Arrow/Polars/DuckDB `@verified_udf`
│   ├── stdlib/                        # Pre-verified `ml`, `finance`, `codecs`, `data`
│   ├── llm/                           # Standalone `verified_llama`, `gguf_loader`, `speculative`
│   ├── torch_nn.py, torch_bridge.py, hf_patch.py, autograd.py
│   ├── fix.py, doctor.py, ci_tools.py, serve.py, _cli.py
├── examples/                          # 29 verified modules (all proved `unsat` in Z3) + demos
├── benchmarks/                        # Verification, red-team, fuzz, gate-teeth & benchmark suites
├── scripts/
│   ├── run_ci.py                      # Unified 68-stage local & CI verification gate
│   ├── build_wheel.py                 # Zero-dep PEP 427 platform wheel builder (`--portable`, `--manylinux`)
│   └── build_sdist.py                 # Zero-dep deterministic PEP 625 sdist builder
└── docs/                              # `quickstart.md`, `verification_model.md`, `pytorch_and_llm.md`
```

### 8.2 Engineer Quick-Start Commands
```bash
# 1. Verify local toolchain + live self-test
python3 -m pyrattle._cli doctor

# 2. Run the full 68-stage CI gate (Rust unit tests, release build, Python suites, gate teeth, wheel venv test)
python3 scripts/run_ci.py

# 3. Run strict external Z3 SMT closure across all 29/29 example modules (1,301/1,301 VCs unsat)
python3 benchmarks/test_v19_smt_cuda.py --require-smt

# 4. Build release wheel (~2.3 MiB) + source distribution (~550 KiB) + SHA256SUMS.txt
python3 scripts/build_wheel.py --portable
python3 scripts/build_sdist.py
```

### 8.3 Rule for Adding Any New Language or Verification Feature
Whenever an engineer adds a new statement, builtin, or proof rule, **all 6 layers must stay in lockstep**:
1. **AST / Frozen IR:** `crates/pyrattle-cli/src/{frontend.rs, inline.rs, pyvir.rs}`
2. **Verifier + SMT2:** `crates/pyrattle-cli/src/verifier.rs` (must emit both `.pyrcert` rule AND `.smt2` VC + Z3 counterexample handling)
3. **Independent TCB (Mandatory):** `crates/pyrattle-checker/src/{lib.rs, pyvir_audit.rs}` (must parse, semantically reconstruct, and reject forged/omitted rules)
4. **Backends + VM Oracle:** `codegen_c_kernels.rs`, `codegen_c_abi3.rs`, `codegen_rust.rs`, `codegen_metal.rs`, `vm.rs`
5. **Python Surface:** `python/pyrattle/__init__.py` (keep `numpy`/`torch` optional so zero-dep standalone wheel tests pass!)
6. **CI + Red-Team + Z3 Closure:** Add `benchmarks/test_vXX_*.py`, register in `scripts/run_ci.py`, add example to `benchmarks/test_v19_smt_cuda.py`, and ensure **zero Rust and Clang compiler warnings**.

---

## 9. Packaging, CI/CD & Release Pipeline

- **PEP 427 Self-Contained Wheel (`scripts/build_wheel.py`):** Bundles `pyrattle`, `pyrattle-check`, `pyrattle-mcp`, the `8.4 KiB` C11 `libpyrattle_runtime.a`, all Python modules (`pyrattle.stdlib`, `pyrattle.llm`, `pyrattle.arrow_udf`, etc.), `LICENSE`, and full PyPI `METADATA 2.1` + `RECORD` SHA-256 hashes. Verified in `test_v5_release_wheel.py` inside a clean `/tmp` venv with **zero `rustc`** and **zero `numpy`**.
- **PEP 625 Source Distribution (`scripts/build_sdist.py`):** Deterministic `tar.gz` (`~550 KiB`) containing Rust sources, Python package, examples, tests, licenses, and docs.
- **GitHub Actions CI (`.github/workflows/ci.yml`):** Runs on `macos-14` (`arm64`) and `ubuntu-latest` (`x86_64`) across a **Python 3.9 / 3.11 / 3.13 `abi3` matrix**, enforcing live Z3 closure on both OSes and `PYRATTLE_PORTABLE=1` builds.
- **GitHub Release & PyPI OIDC (`.github/workflows/release.yml`):** On tag push (`v*`), builds `macosx_11_0_arm64`, `manylinux_2_28_x86_64`, `manylinux_2_28_aarch64`, and `sdist`, generates `SHA256SUMS.txt` + PEP 740 build provenance attestations, publishes a GitHub Release, and uploads to PyPI via OIDC Trusted Publishing.

---

## 10. Post-`v1.6.0` Engineering Roadmap

| Priority | Initiative | Primary Personas Impacted | Dependency |
|---|---|---|---|
| **P1 (`v1.9.0`)** | **Public GitHub Push, Live Linux x86_64 CI & PyPI Launch:** Execute `ci.yml` live on Ubuntu x86_64 + macOS arm64, fix any GCC/AVX2 quirks, publish `pip install pyrattle` via `release.yml` | All 5 Personas | GitHub repo + PyPI account |
| **P2 (`v1.9.0`)** | **Dynamic-Huffman DEFLATE (`BTYPE=10`) & Live `pyarrow`/`polars`/`duckdb` CI Matrix:** Full RFC 1951 dynamic Huffman trees + live multi-library data CI | Backend/Security, Data | Local / CI |
| **P3 (`v1.9.0`)** | **Interactive Docs Site & Persona Cookbook:** GitHub Pages / MkDocs zero-to-verified recipes | All 5 Personas | GitHub Pages |
| **P4 (`v2.0.0`)** | **Full 20-Kernel `--backend cuda` PTX Suite + Live NVIDIA GPU Validation:** Tiled shared-memory FlashAttention-2, `q4_k`/`q6_k` GEMV/GEMM, RoPE, Softmax benchmarked on real L4/A100/H100 | ML / AI Systems | NVIDIA GPU runner |
| **P5 (`v2.0.0`)** | **Certified Translation Validation (Tier-2 Lean 4 / SMT Lowering Check):** Mechanized equivalence check on core `PyVIR` → C11 loops for regulated finance/security deployments | Quant, Backend/Security | Local |
