# Changelog

## `v2.12.0` (2026-12-22)
- **Full 26/26 Metal ↔ NVIDIA CUDA PTX Feature Parity & Live Real HuggingFace 7B Validation (`codegen_cuda.rs`, `verified_llama.py`, `benchmarks/baselines/nvidia_l4_v2120_baseline.json`):**
  - Added the final 3 verified LLM PTX 8.0 (`sm_80`) kernels (`flash_attn_gqa_tree_kvcache_f32`, `kv_cache_append_q8_0_3d`, and `flash_attn_gqa_decode_q8_0_f32`) -> **26/26 verified LLM PTX kernels** (`139,962 B` strict 7-bit ASCII PTX, assembled live by `ptxas -arch=sm_89` with **0 errors and 0 register spills**: 19 / 39 / 48 regs/thread; C11 parity `max_i8_diff=0`, `max_err=7.153e-07`), wired tree-speculation VRAM pinning into `verify_tree_at_pos(...)`.
  - **Live NVIDIA L4 (`sm_89`, Ubuntu 24.04) Real HuggingFace `bartowski/Qwen2.5-7B-Instruct-GGUF` (`Qwen2.5-7B-Instruct-Q4_K_M.gguf`, `4.36 GiB` file, `4.03 GB` GPU weights, `L=28, D=3584, V=152,064`, `0` fallbacks):**
    - Prefill `61.46 tok/s`, streaming decode **`32.97 tok/s`** (`30.33 ms/tok`, `142.5 GB/s` = `47.5%` L4 peak) + live HTTP `pyrattle-serve --backend cuda` (`X-PyRattle-Backend: cuda`, `37 * 12 => '444'`).
    - **4×-Compressed `q8_0` KV-Cache:** **`34.80 tok/s`** (faster than `f32` KV!), `14.9 MB` vs `56.0 MB` (`3.76×` smaller KV RAM), **`16/16` bit-exact greedy match**, `0` fallbacks.
    - **Continuous Batching:** `B=4` vs `B=1` parity `2.861e-05`; **`33.00 (B=1) → 76.15 (B=4) → 88.20 agg tok/s (B=8, 2.67×)`**, `478` PTX dispatches/step, `0` fallbacks.
- **Live Verified Serving Perimeter (`python/pyrattle/llm/runtime_guards.py`, `gguf_loader.py`, `engine.py`, `serve.py`, `benchmarks/test_v50_verified_serving_boundary.py`):**
  - Pushed formal `pyrattle-check` proofs outward from compute kernels into the live serving runtime: `GGUFReader._parse()` now validates every GGUF header + full tensor table through verified `parse_gguf_header_verified` + `validate_gguf_tensor_table` BEFORE mmap tensor reads (blocking bad magic, truncated headers, 64-bit count DoS overflows, and OOB tensor tables); `VerifiedModelBatchAdapter` enforces `verify_distinct_slots_i32` before every batched KV write; `VerifiedLLMServer` buffers SSE frames through `utf8_safe_sse_prefix` (never emitting torn multi-byte emoji/CJK sequences) and attests live `verified_runtime_guards` (`pyvir_sha256` + check counts) on `/health` and `/.well-known/oecp`.
- **Dedicated Integration & Free-Threaded No-GIL `3.13t` CI Matrix (`.github/workflows/integrations.yml`, `codegen_c_abi3.rs`, `benchmarks/test_v51_nogil_stress.py`):**
  - Added `#if PY_VERSION_HEX >= 0x030B0000 && !defined(Py_GIL_DISABLED)` and `PyUnstable_Module_SetGIL(m, Py_MOD_GIL_NOT_USED)` to generated C extensions so free-threaded CPython `3.13t`/`3.14t` compiles natively and keeps the GIL truly disabled on import.
  - Added 8-thread stress suite (`test_v51_nogil_stress.py`: 2,400 parallel disjoint invocations + 450 concurrent Active Borrow Registry aliasing traps with 0 races & 0 leaked locks) and 4-job `.github/workflows/integrations.yml` covering PyTorch 2.x, Arrow/Polars/DuckDB, satellite wheels, and `3.13t` (`PYTHON_GIL=0`).
- **Reproducible Public Benchmark Harness & Satellite Release Builder (`scripts/bench_compare_engines.py`, `docs/benchmarks.md`, `scripts/build_satellites.py`):**
  - Added 1-command `scripts/bench_compare_engines.py` (measuring TTFT, p50/p99 ITL, `B=1/4/8` tok/s, `cpu_fallbacks`, and auto-probing local `llama-bench` / `PyTorch` on the same machine), `docs/benchmarks.md` (linked in `mkdocs.yml` & `README.md`), and zero-dep PEP 427/625 satellite packager `scripts/build_satellites.py` (`pyrattle_vllm-0.1.0` & `langchain_pyrattle-0.1.0`).

## `v2.11.0` (2026-12-22)
- **23-Kernel Verified LLM PTX 8.0 Suite (`Q4_K` + `T_TILE=4` Weight-Reusing Batched GEMMs + 1-Dispatch Batched Attention) & Sub-Slice VRAM Aliasing (`codegen_cuda.rs`, `verified_llama.py`, `serve.py`):**
  - Expanded `--backend cuda` from 15 → **23 verified LLM PTX 8.0 (`sm_80`) kernels** (`124,550 B` strict 7-bit ASCII PTX, assembled by `ptxas -arch=sm_89` with **0 errors and 0 register spills**, 12–60 regs/thread), adding `q4_k_gemv_f32`, `q4_k_gemm_f32`, `q6_k_gemm_f32`, `q8_0_gemm_f32`, `q4_0_gate_up_swiglu_gemm_f32`, `q4_0_qkv_gemm_f32`, `batched_rope_kv_append_f32`, and `batched_flash_attn_gqa_decode_f32`, plus upgrading all quantized GEMMs to 4-row (`T_TILE=4`) weight-reusing CTA tiling.
  - Added sub-slice VRAM aliasing + superset promotion in `pyr_cuda_pin_find_range` so zero-copy `slot_k_caches[s][l]` views share exact VRAM offsets inside unified `k_pools[l]` with zero duplicate allocation or stale-cache copies.
- **Live NVIDIA L4 (`sm_89`, Ubuntu 24.04) Real HuggingFace `Q4_K_M` GGUF & Multi-Client `B=1/4/8` Continuous Batching (`benchmarks/baselines/nvidia_l4_v2110_baseline.json`):**
  - **Real HuggingFace `Qwen/Qwen2.5-1.5B-Instruct-GGUF` (`qwen2.5-1.5b-instruct-q4_k_m.gguf`, `L=28`, `V=151,936`, `Q4_K + Q6_K`, `0.81 GB`, `808/808` pinned VRAM buffers, `0` fallbacks):** **`169.64 tok/s`** prefill, **`105.84 tok/s`** streaming decode generating fluent English + live HTTP `pyrattle-serve --backend cuda` (`X-PyRattle-Backend: cuda`, `17+25 => '42'`), and continuous batching **`117.64 (B=1) → 283.70 (B=4, parity 1.001e-05) → 324.08 tok/s (B=8)`**.
  - **Continuous Batching (`Q4_0`, `V=128K`, `0` fallbacks):** Llama-3.2 1B **`251.10 (B=1) → 622.91 (B=4) → 694.99 tok/s (B=8, 162 disp/step)`**; Llama-3.1 8B **`51.28 (B=1) → 120.42 (B=4) → 131.95 tok/s (B=8, 322 disp/step)`**; fused SwiGLU **`250.2 GB/s`** (`3.26×` PyTorch CUDA fp16).
- **Public Launch Readiness (`README.md`, `.github/workflows/{ci,release}.yml`):**
  - Rewrote `README.md` into a developer-ready GitHub landing page with quickstart, side-by-side receipt-locked Apple M3 Pro + NVIDIA L4 tables, 5-persona overview, and links to `docs/` & `CHANGELOG.md`.
  - Hardened `.github/workflows/ci.yml` (`28/28` Z3 label, offline wheel version probe) and `.github/workflows/release.yml` (dynamic `${{ github.repository }}`, CycloneDX v4+ SBOM command + JSON fallback, standalone `pyrattle-check` release tarball).

## `v2.10.0` (2026-12-22)
- **Out-of-the-Box `pyrattle-serve --backend cuda`, 15-Kernel Full Prefill+Decode PTX 8.0 & Multithreaded CUDA Context Binding (`codegen_cuda.rs`, `python/pyrattle/llm/{__init__,verified_llama}.py`, `python/pyrattle/serve.py`):**
  - Added 2 verified prefill PTX kernels (`transpose_01_3d_f32` and causal `flash_attn_gqa_kvcache_f32` -> **15/15** verified LLM PTX kernels assembled cleanly by `ptxas -arch=sm_89` at `49,122 B` PTX) so **both prefill and decode** execute 100% on NVIDIA GPU with `0` CPU fallbacks.
  - Caught & fixed live multithreaded CUDA server bug #6: `pyr_cuda_init()` now checks `cuCtxGetCurrent` and binds `g_cuda_ctx` via `cuCtxSetCurrent` on every `ThreadingHTTPServer` / No-GIL worker thread, eliminating `CUDA_ERROR_INVALID_CONTEXT` across worker threads (`1,625` GPU dispatches, `0` fallbacks).
  - Wired `gpu_pinnable_buffers_split()`, unified `pinned_gpu()` (Metal + CUDA `ro` weights + `device_only` KV/scratch), `cuda_batch`, `_cuda_upload`/`_cuda_readback`, zero-dep `libcuda.so.1` auto-detection (`backend="auto"`), `--backend cuda` CLI in `pyrattle-serve`, and live `/health` `"cuda"` telemetry.
- **Live NVIDIA L4 (`sm_89`, Ubuntu 24.04) Hardware Receipt (`benchmarks/baselines/nvidia_l4_v2100_baseline.json`, `benchmarks/test_v49_nvidia_cuda_l4.py`):**
  - Real `VerifiedLLaMA3Model` CUDA vs CPU C11 parity: `prefill_err = 4.053e-06`, `decode_err = 5.841e-06`, `13/13` bit-exact greedy tokens, `prefix_reused = 8`, `0` fallbacks.
  - **Llama-3.2 1B (`Q4_0`, `V=128K`):** **`247.00 tok/s` (`4.05 ms/tok`, `171.7 GB/s` = 57.2% peak)** + `204.6 tok/s` prefill (`210` PTX kernels/tok, `1.0` commit/tok, `0` fallbacks).
  - **Llama-3.1 8B (`Q4_0`, `V=128K`):** **`50.20 tok/s` (`19.92 ms/tok`, `211.9 GB/s` = 70.6% of L4 300 GB/s peak)** + `35.2 tok/s` prefill (`418` PTX kernels/tok, `1.0` commit/tok, `0` fallbacks); fused SwiGLU `250.2 GB/s`.

## `v2.9.0` (2026-12-22)
- **Live NVIDIA L4 (`sm_89`, 24 GB) Hardware Validation & 5 Real-Hardware/Linux Bugs Fixed (`crates/pyrattle-cli/src/codegen_cuda.rs`, `codegen_c_abi3.rs`, `verifier.rs`, `pyrattle-checker/src/{main,pyvir_audit}.rs`):**
  - Caught and fixed 5 real bugs directly on live NVIDIA L4 + Ubuntu 24.04 `x86_64` hardware:
    1. Strict 7-bit ASCII PTX invariant (`ptxas` rejected UTF-8 em-dash `—` in line-1 comment; added `debug_assert!(ptx.is_ascii())` and `CU_JIT_ERROR_LOG_BUFFER` driver diagnostic capture).
    2. `exp(f64)` in 1D PTX omitted `mul`/`ex2.approx.f32` (now lowers cleanly via `%ft1` -> `max_err=8.942e-08` on `gpu_swiglu` live on L4).
    3. Pre-loop scalar float `Let` bindings (`one: f32 = f32(1.0)` in `swiglu_f32`) were omitted before the `prange` body (now emitted + strictly variable-binding-checked -> `max_err=6.251e-07` live on L4).
    4. Ubuntu 24.04 LTS `Z3 4.8.12` `nla2bv` timeout on `QF_NIA` nonlinear bounds (added `tactic.default_tactic=smt` across compiler + TCB -> **28/28 modules, 2,033 obligations, 1,128/1,128 VCs `unsat` in `5.7s` on Ubuntu 24.04**).
    5. PyTorch CUDA context mismatch in mixed processes (switched to `cuDevicePrimaryCtxRetain` + `cuCtxSetCurrent` so PyRattle and PyTorch share the exact same Primary CUDA Context seamlessly).
- **13-Kernel Verified LLM PTX 8.0 Suite + Persistent VRAM Pinning (`pyrattle.cuda_pin`) & Deferred-Sync Batching (`pyrattle.cuda_batch`):**
  - Expanded `--backend cuda` PTX 8.0 (`sm_80`, assembled with `ptxas -arch=sm_89` at 0 errors, 0 spills, 12–40 regs/thread) from 5 → **13 verified LLM kernels**: 128-thread vectorized `ld.global.u32` + `bfe.u32`/`bfe.s32` + `ld.global.v4.f32` `q4_0_gemv_f32`, `q4_0_gemm_f32`, `q4_0_gate_up_swiglu_gemv_f32`, `q4_0_qkv_gemv_f32`, `q8_0_gemv_f32`, `q6_k_gemv_f32`, 128-thread `rmsnorm_2d_f32`, `add_bias_2d_f32`, `rope_3d_pos_f32`, `kv_cache_append_3d_f32`, warp-parallel shared-mem `flash_attn_gqa_decode_f32`, `swiglu_f32`, and `vec_add_scaled_f32`.
  - Added O(1) 4096-entry persistent VRAM pin table (`__pyrattle_cuda_pin__`, `__pyrattle_cuda_pin_device__`, `__pyrattle_cuda_upload__`, `__pyrattle_cuda_readback__`, `__pyrattle_cuda_unpin_all__`) + cached `CUfunction` handles + `pyrattle.cuda_batch(mod)` deferred sync (`1` commit/token).
- **SHA-256-Pinned Live NVIDIA L4 Hardware Receipt (`benchmarks/baselines/nvidia_l4_v290_baseline.json`, `benchmarks/test_v49_nvidia_cuda_l4.py`, `scripts/sync_docs_numbers.py`):**
  - **13/13 LLM PTX kernels** verified live on NVIDIA L4 (`max_err = 0.000e+00` to `3.165e-05` vs NumPy `f64`, `cpu_fallbacks=0`).
  - **Fused `q4_0_gate_up_swiglu` `[14336×4096]`:** **`264.4 µs` (`250.2 GB/s` = 83.4% of L4 300 GB/s peak)** vs PyTorch `2.14.1+cu130` fp16 `862.4 µs` (**`3.26×` faster**).
  - **End-to-End Verified Full Decode (`0` fallbacks, `1.0` commit/tok):** Llama-3.2 1B (`Q4_0`, `V=128K`) **`171.55 tok/s` (`5.83 ms/tok`, `119.3 GB/s`, `210` PTX kernels/tok)**; Llama-3.1 8B (`Q4_0`, `V=128K`) **`40.81 tok/s` (`24.50 ms/tok`, `172.3 GB/s` = 57.4% peak, `418` PTX kernels/tok)**.

## `v2.8.0` (2026-12-22)
- **Upgrade 1 — Receipt-Locked Docs/Benchmarks & Strict 5-Rule AST Import-Boundary Linter (`scripts/sync_docs_numbers.py`, `scripts/check_import_boundaries.py`, `benchmarks/baselines/verified_receipts.json`, `.github/workflows/ci.yml`):**
  - Pinned all committed Apple M3 Pro hardware baseline JSONs (`v2.5.0`, `v2.6.0`, `v2.7.0`) via NIST SHA-256 in `verified_receipts.json` and wired `--check` into CI so `README.md`, `PRD.md`, `CHANGELOG.md`, and `pyproject.toml` fail CI immediately if any headline tok/s or version claim drifts.
  - Added pure-AST static import-boundary linter (rejecting dynamic `importlib.import_module` / `__import__`) enforcing TCB isolation, zero-bloat core entrypoint, dependency-free `llm/` + `serve.py`, satellite lane isolation, and zero `pickle`/`marshal`/`shelve` across all 28 Python files + Rust TCB.
- **Upgrade 2 — Adaptive-`K` (`K=0` Auto-Park) Speculative Controller, Zero-Cost N-Gram Lookup & Near-Tie Serial Replay Guard (`python/pyrattle/llm/speculative.py`):**
  - Added `AdaptiveKController` (realized reward EMA `emitted / round_ms` + asymmetric cost EMA + `alpha + 1 SE` UCB + 2-round warmup probe + exponential-backoff `K=0` auto-park + safety veto) and `AdaptiveSpeculativeDecoder` with near-tie serial replay guard (`top1 - top2 < 1e-3`).
  - **Live Apple M3 Pro Before/After on real Meta Llama-3.1 8B (`4.39 GB`, `cpu_fallbacks=0`, `40/40` bit-exact token IDs):**
    - Low-accept prose: Static `1B→8B` `20.78 tok/s (0.84×)` → Adaptive-K Draft `21.72 tok/s` (`park=30`), Adaptive-K N-Gram `0-RAM` **`26.04 tok/s (1.05× vs plain, +25.3% vs static)`**.
    - High-accept code copy: Static `1B→8B` `23.13 tok/s (1.02×)` → Adaptive-K Draft **`25.22 tok/s (1.11× vs plain, +9.0% vs static)`** (`park=4, spec=8`).
- **Upgrade 3 — `OECP-1.0` Level-0 Vendor-Neutral Composability Endpoints (`python/pyrattle/serve.py`, `benchmarks/test_v48_neuralsplice_upgrades.py`):**
  - Added `GET /.well-known/oecp` (canonical `OECP_VOCAB_PROBE_V1` SHA-256 tokenizer fingerprint, `proof_sha256`, `reference_determinism`), `GET /v1/oecp/stats`, and `return_token_ids` + `cold_cache` exact determinism flags on `POST /v1/chat/completions`.

## `v2.7.0` (2026-12-22)
- **Priority #1 (Track A — Live Zero-Theater CI Speed-Regression Gate):**
  - Added `--live-ci` synthetic live execution mode to `scripts/bench_llm_regression.py` and wired it directly into `.github/workflows/ci.yml` (`ubuntu-latest` + `macos-14`) and `benchmarks/test_v45_fused_qkv_swiglu_metal.py`, closing the static-JSON-only gap so every PR compiles, Z3-audits, and live-benchmarks `B=1/4/8` batched execution.
- **Priority #2 (Track A — End-to-End `FP_FINITE` Closure on Production LLM Kernels):**
  - Added lockstep `max`-dominance difference tracking (`float_le_pairs`: `m = max(a, b) => a - m <= 0`, `b - m <= 0`), IEEE-754 finite-trichotomy `else`-branch refinement, and full 1D/2D/3D `MutSlice` write finiteness checking (`check_ensured_buf_finite` / `bind_ensured_buf_finite`) across `verifier.rs` and `pyrattle-checker/src/pyvir_audit.rs`.
  - Proved `ensures(finite(out))` on 5 production Transformer kernels in `examples/verified_llm_finite.py` (`rmsnorm_2d_finite_f32`, `online_softmax_2d_finite_f32`, `flash_attn_gqa_decode_finite_f32` with zero artificial clamps, `swiglu_stable_finite_f32`, and `q4_0_gate_up_swiglu_finite_f32`; `55` obligations, `9/9` live Z3 `unsat`), rejecting swapped-sign `exp(m_new - s)` with `FP_NON_FINITE`.
- **Priority #3 (Track A — TCB-Bound Certified `PyVIR → C11` Translation Validation):**
  - Expanded `pyrattle.translation_validation` to follow hoisted `prange` workers (`_pyr_par_worker_N`), prove `for`/`prange` loop bounds, 2D/3D stride linearizations, and bitwise `q4_0` ops in a single batched Z3 session (`297/297` live Z3 `unsat` VCs across all 28/33 LLM kernels in `7.6 ms`).
  - Integrated `--tv <module.tv.json> --c-src <module_abi3.c>` directly into the zero-dependency Rust `pyrattle-check` TCB, independently re-hashing `.pyvir`, `_abi3.c`, and `.tv.smt2` and re-running Z3 (`TV VERIFIED OK`, rejecting 1-byte C11/SMT2 tampers with `TV_C11_TAMPERED` / `TV_SMT2_TAMPERED`).
- **Priority #4 (Track B — Verified Fused Multi-Token & Tree Speculative Decoding):**
  - Added formally verified `flash_attn_gqa_tree_kvcache_f32` + Metal shader, upgraded `verify_tokens_at_pos` to use fused QKV/SwiGLU/LM-head GEMMs with pinned verify scratch (`pinnable_verify_buffers`), and added `VerifiedTreeSpeculativeDecoder` (draft-model tree & zero-weight N-gram tree, `100%` bit-exact greedy parity vs standalone 8B).
- **Priority #5 (Track B — Verified `q8_0` 4× KV-Cache Quantization + 1-Dispatch Batched Multi-Slot Metal Attention):**
  - Added `kv_cache_append_q8_0_3d` + `flash_attn_gqa_decode_q8_0_f32` + `VerifiedLLaMA3Model.enable_q8_kv_cache()` (**`3.76×` smaller KV RAM**: `17.8 MB` vs `67.1 MB` on real Llama-3.1 8B, **`25.79–25.97 tok/s`**, `16/16` greedy match, `cpu_fallbacks=0`).
  - Added 1-dispatch `batched_rope_kv_append_f32` + `batched_flash_attn_gqa_decode_f32` backed by unified aligned `k_pools`/`v_pools` (**33 verified kernels** in `ml_llama3_verified.py`, `438` obligations, **`108/108` live Z3 `unsat`**), slashing `B=8` `rope_kv_attn_ms` on Llama-3.1 8B from **`27.14 ms → 2.42 ms` (`11.2×` faster)** and total dispatches from **`2,562 → 322` (`8.0×` fewer)**!
  - **Live Apple M3 Pro Speed-Regression Gate (`v2.6.0 → v2.7.0`, `cpu_fallbacks=0`, `1.00` commit/step):**
    - Real Meta Llama-3.2 1B (`0.78 GB`, `B=4` parity `3.06e-05`): `B=1` **`124.71 tok/s`**, `B=4` **`225.74 → 277.02 tok/s (+22.7%, 706→162 disp)`**, `B=8` **`306.97 → 418.91 tok/s (+36.5%, 1282→162 disp)`**.
    - Real Meta Llama-3.1 8B (`4.39 GB`, `B=4` parity `4.29e-05`): `B=1` **`23.50 → 25.61 tok/s (+9.0%, 112.4 GB/s = 74.9% of peak)`**, `B=4` **`50.07 → 57.20 tok/s (+14.2%, 1410→322 disp)`**, `B=8` **`73.91 → 97.17 tok/s (+31.5%, 2562→322 disp)`**.

## `v2.6.0` (2026-12-22)
- **Step 1 — Repeatable Speed-Regression Harness & Per-Phase Metal GPU Profiler (`scripts/bench_llm_regression.py`, `benchmarks/baselines/m3_pro_v250_baseline.json`, `benchmarks/baselines/m3_pro_v260_baseline.json`):**
  - Added `--save-baseline` / `--check-baseline --max-regression-pct` hardware ruler auditing `ml_llama3_verified` via `pyrattle-check` + Z3, asserting `cpu_fallbacks == 0` and `B=4` vs `B=1` real-GGUF logit parity (`< 1e-4`), and profiling per-phase GPU milliseconds (`rmsnorm`, `qkv_proj`, `rope_kv_attn`, `o_proj_res`, `ffn_gate_up_swiglu`, `ffn_down_res`, `lm_head`).
- **Step 2 — Formally Verified Fused QKV & Gate+Up+SwiGLU + `8×32` `simdgroup_float8x8` Small-T Metal Matrix-Core GEMM (`examples/ml_llama3_verified.py`, `crates/pyrattle-cli/src/codegen_metal.rs`, `python/pyrattle/llm/verified_llama.py`, `benchmarks/test_v45_fused_qkv_swiglu_metal.py`):**
  - Added 4 formally verified fused kernels (**28 verified kernels** in `ml_llama3_verified.py`, `305` obligations, **`69/69` live Z3 `unsat`**): `q4_0_gate_up_swiglu_gemv_f32`, `q4_0_gate_up_swiglu_gemm_f32`, `q4_0_qkv_gemv_f32`, and `q4_0_qkv_gemm_f32` — cutting **4 Metal dispatches per layer** (`128` fewer on 8B, `64` fewer on 1B) and eliminating intermediate `gate`/`up` DRAM round-trips.
  - Replaced scalar strided `pyr_mtl_{fname}_smallt` (`T <= 8`) with a **5 KiB `8×32` `simdgroup_float8x8`** hardware matrix-core shader (`Xs[8*32]` + `Ws[32*32]`), eliminating the `B=8` `ffn_down` L1 cache-thrash cliff identified by the Step 1 ruler (`59.54 → 22.15 ms`, **`2.69×` faster**).
  - **Live Apple M3 Pro Speed-Regression Gate (`v2.5.0 → v2.6.0`, `cpu_fallbacks=0`, `1.00` commit/step):**
    - Real Meta Llama-3.2 1B (`0.78 GB`, `B=4` parity `3.08e-05`): `B=1` **`117.12 → 124.43 tok/s (+6.2%, 98.7 GB/s, 274→210 disp)`**, `B=4` **`223.11 → 225.74 tok/s (+1.2%)`**, `B=8` **`232.96 → 306.97 tok/s (+31.8%)`**.
    - Real Meta Llama-3.1 8B (`4.39 GB`, `B=4` parity `4.00e-05`): `B=1` **`41.71 → 41.22 ms` (`106.4 GB/s` = 70.9% of peak, `546→418` disp)**, `B=4` **`46.67 → 50.07 tok/s (+7.3%)`**, `B=8` **`42.39 → 73.91 tok/s (+74.4%)`**.

## `v2.5.0` (2026-12-22)
- **Priority 2 — Zero-SRAM Small-T Metal `q4_0`/`q4_k` GEMM + Verified Batched `q6_k_gemm_f32`/`q8_0_gemm_f32` LM-Head (`codegen_metal.rs`, `examples/ml_llama3_verified.py`, `python/pyrattle/llm/verified_llama.py`, `test_v43_batched_lmhead_metal.py`):**
  - Split `Q4_0Gemm` into a dedicated zero-SRAM, zero-spill `pyr_mtl_{fname}_smallt` PSO for `T <= 8` (`4×` higher occupancy, explicit unrolled scalar register accumulators `a0..a7`) alongside the `32×32` `simdgroup_float8x8` prefill PSO.
  - Added formally verified **`q6_k_gemm_f32`** & **`q8_0_gemm_f32`** (24 verified kernels in `ml_llama3_verified.py`, `217` obligations, `46/46` Z3 `unsat`) with weight-reusing Metal shaders reading the 128K-vocab LM-head ONCE per 4-row tile, plus isolated per-slot scratch eliminating GPU WAW hazards across concurrent decode slots (`max_err=1.84e-06` / `1.78e-06`, `0.00e+00` batched decode parity).
  - **Live Apple M3 Pro Measured Real-GGUF Speedups (`v2.4.0 → v2.5.0`, `cpu_fallbacks=0`):**
    - Real Meta Llama-3.2 1B (`0.78 GB`): `B=4` **`138.0 → 225.2 tok/s (+63%)`**, `B=8` **`145.9 → 226.4 tok/s (+55%, 2.09× vs B=1)`**.
    - Real Meta Llama-3.1 8B (`4.39 GB`): `B=4` **`30.0 → 45.0 tok/s (+50%, 2.13× vs B=1)`**, `B=8` **`33.2 → 41.2 tok/s (+24%)`**.
- **Priority 3 — Bounded `exp(x)` `FP_FINITE` Lemma & Certified `PyVIR → C11` Translation Validation (`verifier.rs`, `pyvir_audit.rs`, `examples/verified_bounded_exp_finance.py`, `python/pyrattle/translation_validation.py`, `test_v44_exp_finite_and_tv.py`):**
  - Added sound `float_upper` tracking in lockstep across `verifier.rs` and `pyrattle-checker` TCB proving `exp(x)` finite whenever `finite(x)` AND `x <= 80.0` (including `exp(-nonneg)` for Black-Scholes discount factors and `exp(min(x - m, 0.0))` for numerically-stable Softmax, while still rejecting unbounded `exp(x)` and `x <= 100.0` with `FP_NON_FINITE`).
  - Added **`pyrattle.translation_validation`** independently parsing frozen `.pyvir` and lowered C11 (`*_abi3.c`) into SMT-LIB 2.6 (`QF_UFNRA`) and discharging lowering equivalence live via Z3 (`24` VCs proved `unsat` across `verified_bounded_exp_finance` & `finance_engine`, catching a 1-op `* → +` C11 tamper with `TRANSLATION_MISMATCH`).

## `v2.4.0` (2026-12-22)
- **Live Metal Continuous-Batching GGUF Serving (`examples/ml_llama3_verified.py`, `python/pyrattle/llm/verified_llama.py`, `python/pyrattle/llm/engine.py`, `python/pyrattle/serve.py`, `test_v40_live_batched_metal_serving.py`):**
  - Added verified zero-copy GPU row-gather/scatter kernels (`extract_row_2d_f32`, `insert_row_2d_f32`; 22 kernels total in `ml_llama3_verified.py`, `43/43` Z3 `unsat`), `VerifiedLLaMA3Model.decode_batch_step(...)` executing `B` concurrent sequences in **1 single `MTLCommandBuffer` commit** (`max_logit_err=1.46e-06` vs sequential decode), and `VerifiedModelBatchAdapter` wired into `VerifiedLLMServer(..., continuous_batching=True)`.
  - **Live Apple M3 Pro Measured Real-GGUF Concurrency (`cpu_fallbacks=0`):**
    - Real Meta Llama-3.2 1B (`Q4_0` + `q6_k` LM-head, `0.78 GB`): **`100.94` (`B=1`) → `138.02` (`B=4`, `1.37×`) → `145.86 tok/s` (`B=8`, `1.45×`)**.
    - Real Meta Llama-3.1 8B (`Q4_0` + `q6_k` LM-head, `4.39 GB`): **`20.69` (`B=1`) → `29.99` (`B=4`, `1.45×`) → `33.20 tok/s` (`B=8`, `1.60×`)**.
- **Ecosystem Satellite Packages & Standalone Auditor TCB Artifact (`packages/pyrattle-vllm/`, `packages/langchain-pyrattle/`, `scripts/build_checker_dist.py`, `test_v41_satellite_packages.py`):**
  - Added zero-core-bloat `pyrattle-vllm` (`vllm.general_plugins`, **No-Proof-No-Register** + CUDA-graph replay safety gate), `langchain-pyrattle` (**No-Proof-No-Tool** + contract-derived JSON `args_schema`), and reproducible standalone `pyrattle-check` auditor tarball (`368 KiB`, zero compiler/Python deps).
- **Repair-Loop Governance Hooks, Versioned JSONL Proof Event Stream & Conformance Kit (`python/pyrattle/repair_hooks.py`, `python/pyrattle/proof_events.py`, `python/pyrattle/conformance.py`, `test_v42_hooks_events_conformance.py`):**
  - Added composable `RepairBudget`, `SpecFreeze`, default-deny `ApprovalGate`, and `SolverCache` around an unwrappable TCB verification gate.
  - Added `pyrattle.proof_event.v1` JSONL correlated span stream with strict observational sink fault isolation (`sink_errors` never alters verdicts).
  - Added reusable `BackendConformance` & `ArrowUDFConformance` suites and staleness-proof `compute_jit_cache_key(version, backend, os, arch, flags, source)` — completing **17/17** items from the SGLang + vLLM + LangChain engineering roadmap.

## `v2.3.0` (2026-12-22)
- **Phase 1 — Engineering Discipline, Lockstep Parity, Explicit Kernel Table & Accuracy Gate (`test_v37_phase1_discipline.py`):**
  - **Automated 6-Layer Lockstep Rule Parity & CI Test Registration:** CI fails automatically if any `RULE <NAME>` emitted by `verifier.rs` is missing from `pyrattle-checker/src/lib.rs`, `pyrattle-checker/src/pyvir_audit.rs`, or `docs/api_reference.md`, if `pyrattle-checker` imports `pyrattle-cli`, or if any `benchmarks/test_v*.py` file is unregistered in `scripts/run_ci.py` (**21/21 rules in lockstep**).
  - **Explicit Attested `KernelTable` (`python/pyrattle/kernel_table.py`):** Zero silent backend fallback (`allow_fallback=False` default), **No-Proof-No-Select** (`pyrattle-check` enforced before registration), logged rejection reasons, `fallbacks_total` counter, and `attest_manifest()`.
  - **Certificate `FORMAT_VERSION` (`v1`/`v2`), Threat-Model Caps & Governance (`crates/pyrattle-checker/src/lib.rs`, `AGENTS.md`, `.github/CODEOWNERS`, `STABILITY_TIERS`):** Added explicit parser caps (`16 MiB` cert/PyVIR, `200,000` obligations), closed rule allowlist, `STABILITY_TIERS`, and model-accuracy KL gate vs `f64` reference (`max_KL=5.61e-05 < 1e-3`).
- **Phase 2 — High-Throughput Local Open-Weight LLM Serving Engine (`examples/verified_serving_kernels.py`, `python/pyrattle/llm/engine.py`, `python/pyrattle/serve.py`, `test_v38_phase2_serving_throughput.py`):**
  - **6 Formally Verified Serving Kernels (81 obligations, `29/29` Z3 `unsat`):** `paged_kv_write_f32`, `paged_kv_write_q8_0` (`4×` KV memory compression), `paged_attention_decode_f32` (`max_err=4.75e-08`), `sliding_window_kv_write_f32` (ring-buffer sliding window for modern hybrid/looped models), `ngram_draft_lookup_i32` (draft-free prompt-lookup speculation), and `verify_distinct_slots_i32` (injective slot-disjointness guard).
  - **Continuous-Batching Single-Owner Engine & Proof-Bound Prefix Cache:** Pure token-budget `plan_step(...)` with chunked prefill, `PagedKVAllocator` (200/200 randomized property traces with 0 page leaks), SHA-256 hash-chained `HashPrefixCache` keyed by `(parent_hash, block_tokens, tenant_salt, proof_sha256)`, lossless `T > 0` speculative rejection sampling (`χ²` distribution test passed), `/ready`, `/load`, Prometheus metrics, and verified `1/4/8` client concurrency scaling.
- **Phase 3 — Verified GGUF/BPE Perimeter, Native NVFP4/MXFP8 & Fused MoE, Structured Token Mask & `RULE BATCH_INVARIANT` (`test_v39_phase3_gguf_moe_mask.py`):**
  - **Verified GGUF v2/v3 Parser, BPE Merge & UTF-8 SSE Guard (`examples/verified_gguf_bpe.py`, 63 obs, `49/49` Z3 `unsat`):** Rejects bad magic, hostile versions, truncated headers, negative/overflowing tensor offsets, and prevents torn multi-byte UTF-8 SSE deltas.
  - **Native `NVFP4` (E2M1) GEMV, `MXFP8` (E4M3) GEMV & Fused Top-K MoE SwiGLU (`examples/verified_moe_nvfp4.py`, 54 obs, `32/32` Z3 `unsat`):** Plus `prange` `LocalArray` capture in C11 codegen (`codegen_c_kernels.rs`) enabling zero-heap stack LUTs inside multi-core `prange` kernels.
  - **Structured-Output Token Mask & `RULE BATCH_INVARIANT` (`examples/verified_struct_mask_batch.py`, `verifier.rs`, `pyrattle-checker`, 14 obs, `3/3` Z3 `unsat`):** Zero-OOB 32-bit packed vocab bitmask kernel + structural `ensures(batch_invariant(out))` rule independently re-audited in `pyrattle-check` TCB, proving bit-exact batch=1 vs batch=8 invariance.

## `v2.0.0` (2026-12-22)
- **Full RFC 1951 Dynamic-Huffman DEFLATE (`BTYPE=10`) + RFC 1950 `zlib` & RFC 1952 `gzip` Verified Decompressor (`examples/verified_deflate_full.py`, `test_v35_deflate_zlib_full.py`):**
  - Zero-heap, bounds-elided, termination-proved multi-block `BFINAL` DEFLATE decoder supporting Stored (`BTYPE=00`), Fixed-Huffman (`BTYPE=01`), and full 1..15-bit Dynamic-Huffman (`BTYPE=10`) with 9-bit / 8-bit fast canonical LUTs, 10..15-bit canonical fallback, Kraft over-subscription check, RFC 1950 Adler-32 verification, and RFC 1952 gzip header (`FEXTRA`/`FNAME`/`FCOMMENT`/`FHCRC`) + CRC-32 + ISIZE verification.
  - **393 obligations proved & TCB-bound (`380/380` live Z3 `unsat` in `28 ms`)**, 100% bit-exact vs CPython `zlib` (L0/L1/L6/L9) & `gzip` across 35 real-world streams (incl. 15 real Dynamic-Huffman & multi-block streams), **66/66 hostile zip-bombs/corrupted streams blocked (`-1`)**, **`177.6 MiB/s`** on 228 KiB multi-block Dynamic-Huffman `zlib`.
- **Zero-Copy `Slice[Struct]` / `MutSlice[Struct]` & Struct Field Postconditions (`frontend.rs`, `verifier.rs`, `pyvir_audit.rs`, `examples/verified_struct_slices.py`, `test_v36_struct_slices_docs.py`):**
  - Added zero-copy `Slice[Order]` / `MutSlice[Order]` over contiguous NumPy structured arrays (`cls.numpy_dtype()`, exact same buffer pointer + Active Borrow Registry aliasing trap) and mixed-type SoA `Slice[Tick]`, plus `ensures(result.<field> >= 0)` & `ensures(finite(result.<field>))` checked in lockstep by `pyrattle-check` and Z3 (`42` obligations, `16/16` Z3 `unsat`).
- **5-Persona Docs Site & Cookbook (`docs/`, `mkdocs.yml`, `.github/workflows/docs.yml`):**
  - Added 10 structured MkDocs Material pages covering all 5 personas (`cookbook_quant.md`, `cookbook_ml.md`, `cookbook_security.md`, `cookbook_data.md`, `ide_and_ci.md`, `api_reference.md`, `index.md`, plus existing guides) and automated GitHub Pages deployment.

## `v1.8.0` (2026-12-22)
- **Value Structs (`@verified_struct`) Across Compiler, `PyVIR` & Python (`frontend.rs`, `python/pyrattle/__init__.py`, `examples/verified_structs.py`, `test_v34_structs_and_live_data.py`):**
  - Added `@verified_struct` stack-allocated value records with scalar typed fields (`i64`/`i32`/`i8`/`u8`/`f64`/`f32`/`f16`/`bool`), positional & keyword constructors (`BookState(pos=0, filled=0, notional=0)`), mutable fields (`st.pos += 1`), struct copies (`final_cur = cur`), struct parameters & return values (`Quote -> f64`, `-> Fill`, `-> ScanSummary`, `-> AggStats`), helper passing, field-level contracts (`requires(finite(q.bid))`, `invariant(st.pos <= n)`, `decreases(n - st.pos)`), and transparent Python dataclass marshalling.
  - All 5 functions in `examples/verified_structs.py` proved **22/22 live Z3 `unsat`** in `7 ms` with 4/4 adversarial red-team rejections.
- **Chunked & Zero-Copy Sliced Arrow / Polars / DuckDB Integration (`python/pyrattle/arrow_udf.py`):**
  - Added zero-copy `ArrowColumn.slice(start, length)`, multi-batch `ArrowChunkedColumn`, and `apply_chunked_udf(...)` alongside `polars_map_batches`, `register_duckdb_udf`, and automatic live `pyarrow`/`polars` interop.

## `v1.7.0` (2026-12-22)
- **Built-In Zero-Dependency LSP 3.17 Language Server (`pyrattle lsp`, `crates/pyrattle-cli/src/lsp.rs`, `test_v33_lsp_server.py`) & VS Code / Cursor Extension (`editors/vscode/`):**
  - Embedded a full stdio `Content-Length` JSON-RPC 2.0 Language Server directly inside the `pyrattle` binary (zero wheel bloat, zero external deps): live `publishDiagnostics` with Z3 `(get-model)` concrete counterexamples & fix-its, TCB-certified `textDocument/hover` proof cards (`witnesses_bound=true`, `PyVIR` SHA-256), inline `textDocument/codeLens` badges, and **1-click CEGIS Quick Fix (`textDocument/codeAction` `WorkspaceEdit`)** gated by independent `pyrattle-check`.
  - Added lightweight VS Code / Cursor extension scaffold in `editors/vscode/` (`package.json`, `extension.js`, `README.md`) + Neovim config snippet.

## `v1.6.0` (2026-12-21)
- **Floating-Point Integrity Contracts (`finite(x)` / `RULE FP_FINITE`) (`verifier.rs`, `pyrattle-checker`, `codegen_c_abi3.rs`, `test_v32_finite_and_stdlib.py`):**
  - Added compile-time + lockstep TCB `finite(x)` contracts (`requires(finite(x))`, `ensures(finite(result))`) with sound IEEE-754 finiteness propagation (conservatively rejecting potentially overflowing `exp(x)` while proving bounded `+`, `-`, `*`, safe `/`, `sqrt` on non-negative finite inputs) and automatic `isfinite(...)` boundary guards emitted at the CPython `abi3` seam (trapping runtime `NaN`/`Inf` before execution!).
  - Verified live on `examples/verified_finite_finance.py` (`sharpe_ratio_finite`, `weighted_mid_price_finite`, Z3 `unsat`, 3/3 red-team attacks blocked including omitted `RULE FP_FINITE` in TCB).
- **Pre-Verified `pyrattle.stdlib` Across 4 Everyday Verticals (`python/pyrattle/stdlib/`):**
  - Bundled ready-to-import, zero-proof-boilerplate kernels directly in the wheel across **`ml`** (`rmsnorm_1d`, `softmax_1d`, `relu_1d`), **`finance`** (`vwap`, `sharpe_ratio`), **`codecs`** (`crc32_ieee`, `utf8_validate`), and **`data`** (`nullable_sum`, `nullable_zscore`) — every call cryptographically verified by `pyrattle-check` and inspectable via `pyrattle.stdlib.catalog()`.

## `v1.5.0` (2026-12-21)
- **Systems Expressiveness: `LocalArray[T, N]` Stack Scratch Arrays & Unsigned Bit-Ops (`^`, `u32`, `ushr`, `popcount`, `ctz`, `bitrev`) (`test_v31_localarray_codecs.py`):**
  - Added compile-time-bounded stack arrays (`LocalArray[T, N] = local_array(T, N)`, `1..=65536`, zero heap allocation, statically proved bounds in both `verifier.rs` and `pyrattle-checker` + SMT2 length declarations), `^`/`^=` BitXor, and unsigned bit-ops across parser, `PyVIR`, verifier, TCB, C11, Rust, Metal, and VM oracle.
  - Shipped 5 flagship verified systems parsers & codecs in `examples/verified_systems_codecs.py` (**233 obligations proved `unsat` live in Z3**): bit-exact **IEEE 802.3 CRC-32** (`0.32 GB/s`), **RFC 8259 JSON Structural Tokenizer**, **RFC 1951 DEFLATE Stored + Fixed-Huffman Decompressor** (bit-exact vs `zlib`, corrupt/overflow safely returns `-1`), **Protobuf Wire-Format Scanner**, and **Hamming Distance (`popcount(a ^ b)`)**.
  - Hardened `pyrattle-checker`'s `parse_block` against dangling-else nesting and tightened abstract-interpretation unreachable-branch `if` joins in lockstep across verifier and TCB.

## `v1.4.0` (2026-12-21)
- **Zero-Copy Arrow / Polars / DuckDB Verified UDF Seam (`python/pyrattle/arrow_udf.py`, `examples/verified_arrow_udfs.py`, `test_v30_arrow_udf.py`):**
  - Added 1-line `@verified_udf(mode="aggregate"|"map"|"string")` over the Apache Arrow C Data Interface (`__arrow_c_array__` PyCapsules) with zero third-party deps and automatic Polars (`polars_map_batches`) / DuckDB (`register_duckdb_udf`) / PyArrow integration, enforcing **No-Proof-No-UDF** via `pyrattle-check`.
  - Added full nullable Arrow column support (`null_count > 0`, non-zero `offset`, unpacked validity bitmaps) and Arrow UTF-8 string views (`format=b'u'`, `offsets: Slice[i32]`, `data: Slice[u8]`), achieving **57.5×** speedup over Python on 100K-row nullable z-score (`0.242 ms`, 49 obligations proved `unsat` live in Z3).

## `v1.3.0` (2026-12-21)
- **Live Z3 `(get-model)` Concrete Counterexamples & Rust-Style Caret Diagnostics (`verifier.rs`, `VerificationError`):** When verification fails (1D/2D/3D `OUT_OF_BOUNDS`, nonlinear `QF_NIA` modulo bounds, `INT_OVERFLOW`, `DIV_BY_ZERO`, `SQRT_DOMAIN`, `LOG_DOMAIN`, `TERMINATION_FAIL`), PyRattle extracts exact concrete failing assignments directly from Z3 `(get-value ...)` (e.g., `i = 0, len(out) = 0, len(x) = 1`), renders source-span caret diagnostics (`--> file:line:col`, `^^^`), and suggests exact 1-line `requires(...)` / loop-bound fix-its.
- **Multi-Step Self-Healing CEGIS Repair, `pyrattle fix` CLI & MCP v2 (`audit.rs`, `pyrattle_mcp.rs`, `python/pyrattle/fix.py`):**
  - Added iterative multi-round CEGIS repair fixing up to 4 simultaneous bugs in one shot (e.g., `Slice` → `MutSlice` + `len(out) == len(x)` + `eps > 0.0`, 2D `rows`/`cols`, unbounded `i64` bounds) while refusing to weaken vacuous specs (`ESCALATE_VACUOUS_SPEC`).
  - Added MCP v2 `pyrattle_explain` tool + enriched `pyrattle_repair` JSON with `z3_model`, `caret_diagnostic`, `strategies_applied`, and `candidate_patch`.
  - Added `pyrattle fix <file.py> [--apply] [--json]` CLI (plus `pyrattle.explain_source` / `pyrattle.fix_source`) with unified diffs and mandatory independent `pyrattle-check` gating before atomic file write (`test_v29_z3_counterexamples_fix.py`).

## `v1.2.0` (2026-12-21)
- **Security & Soundness Hardening (`test_v27_security_hardening.py`):**
  - Validated `module_name` strictly (`^[A-Za-z_][A-Za-z0-9_]{0,63}$`) in `pyrattle-mcp` to block path traversal (`../`) and C-symbol injection, and JSON-escaped all error paths.
  - Hardened `pyrattle-serve` with `--max-body-bytes` (`413 Payload Too Large` OOM guard), `Content-Length` validation (`400`), constant-time Bearer `--api-key` auth (`401`), `--max-tokens-limit` clamping, URL query-string stripping, and non-blocking token-level SSE locking.
  - Hardened CPython `abi3` DLPack & Arrow acquisition with NULL-pointer, negative-dimension, and `__builtin_mul_overflow` checks across 1D/2D/3D, strict single-char `pyrattle_match_fmt`, and UB-free unsigned negation in `pyr_abs_i64`/`pyr_abs_i32`.
  - Added pre-`dlopen` `.abi3.so.sha256` sidecar verification + `0700` cache directory permissions in `pyrattle/__init__.py` (`BINARY_TAMPERED` detection & safe rebuild).
- **GitHub + PyPI + Multi-OS CI Release Pipeline (`test_v28_github_pypi_ci.py`):**
  - Upgraded `pyproject.toml` & `scripts/build_wheel.py` to full PyPI `METADATA 2.1` (classifiers, keywords, project URLs, optional extras, bundled `LICENSE`, `--portable`) and added deterministic PEP 625 `scripts/build_sdist.py`.
  - Added `.github/workflows/release.yml` (tagged `macosx_11_0_arm64` + `manylinux_2_28_x86_64` + `manylinux_2_28_aarch64` + `sdist` + GitHub Release + PyPI OIDC Trusted Publishing with PEP 740 attestations).
  - Upgraded `.github/workflows/ci.yml` with a **Python 3.9 / 3.11 / 3.13 `abi3` matrix** across `macos-14` + `ubuntu-latest`, live Z3 16/16 closure on both OSes, and `PYRATTLE_PORTABLE=1` checks.
  - Added **`pyrattle diff-proofs`** (`python/pyrattle/ci_tools.py`) and reusable composite GitHub Action (`action.yml`), plus `.github/ISSUE_TEMPLATE/`, `PULL_REQUEST_TEMPLATE.md`, `CODE_OF_CONDUCT.md`, and transparent trust-boundary docs in `docs/verification_model.md`.

## `v1.1.0` (2026-12-21)
- **Production Packaging & Diagnostics (`pyrattle doctor`, `PYRATTLE_PORTABLE=1`, `--manylinux`, `CONTRIBUTING.md`, Git repo):** Added zero-dependency `pyrattle doctor` CLI/API health probe (verifies compiler/TCB binaries, C11 toolchain, `Python.h`, Z3, Metal/CUDA, and runs an end-to-end live `@verified` + `pyrattle-check` self-test), portable cross-CPU `PYRATTLE_PORTABLE=1` flag, `--manylinux` wheel tagging, Linux Z3 CI enforcement, and clean Git history (`v1.0.0` -> `v1.1.0`).
- **Multi-Value `Tuple[T0, T1, ...]` Returns + Tier-1 Z3 SMT Escalation (`RULE BOUNDS_SMT`):** Arbitrary-arity verified tuple returns across parser, `PyVIR`, C11/Rust/`abi3` out-pointer ABI, VM oracle, and `pyrattle-check` TCB; automatic Tier-1 Z3 `QF_NIA` escalation for nonlinear/modulo array indices (`RULE BOUNDS_SMT <buf> VC_SHA256 <hex>`) independently reconstructed & re-verified by `pyrattle-check` (forged hashes & OOB modulo red-teamed). Flagship demos (`examples/verified_v11_expressiveness.py`): **RFC 3629 UTF-8 Validator (`2.96 GB/s`)**, **Streaming LEB128 Varint Decoder**, **Modulo Ring Buffer**, and **Nonlinear Strided Tile Buffer** (`37/37` Z3 `unsat` in `8 ms`).
- **1-Line `pyrattle.patch_huggingface(model)` Drop-In Hardener:** Automatically replaces HuggingFace `LlamaRMSNorm`/`Qwen2RMSNorm`/`MistralRMSNorm`, `LlamaMLP`/`Qwen2MLP`/`MistralMLP` SwiGLU, `GELU(tanh)`, and `LogSoftmax` in-place with formally verified kernels enforcing **No-Proof-No-Patch** (`eval_err=9.54e-7`, `grad_err=1.19e-6` on live PyTorch 2.16).
- **Multi-Slot KV-Cache Pool (`--slots N`), `--speculative-draft`, & Prometheus `/metrics` in `pyrattle-serve`:** Concurrent user sessions with prefix-affinity matching + LRU eviction (`0` cross-user KV contamination), optional verified draft-model speculative serving, and Prometheus `/metrics` exporting `pyrattle_proof_verified{pyvir_sha256=...}` attestation gauges.
- **2D/LLM `--backend cuda` PTX 8.0 (`sm_80`) Kernels:** Expanded the zero-CUDA-SDK dynamic `libcuda` PTX backend with warp-shuffle `rmsnorm_2d_f32`, `cvt.f32.f16` `q4_0_gemv_f32`, `add_bias_2d_f32`, `swiglu_f32`, and `vec_add_scaled_f32` (`7,705` bytes PTX across 5 kernels in `ml_llama3_verified.py`, live ABI-verified with `0` fallbacks).

## `v1.0.0` (2026-12-21)
- **Standalone `pyrattle.llm` Subpackage & `pyrattle-serve` Wheel Support:** Packaged `verified_llama.py`, `gguf_loader.py`, `speculative.py`, and `ml_llama3_verified.py` directly inside the wheel so `pip install pyrattle && pyrattle-serve model.gguf` works standalone with zero repo checkout.
- **Fused `simdgroup_float8x8` `q4_k_gemm_f32` Prefill & Live Qwen2.5 `Q4_K_M` Validation:** Added verified 20-kernel `q4_k_gemm_f32` hardware matrix-core Metal prefill (`1.69 TFLOP/s`) + page-padded zero-copy `metal_pin` (`808/808` buffers pinned) + SIMD `q4_k_gemv_f32`, validated live on real HuggingFace `Qwen2.5-1.5B-Instruct-Q4_K_M.gguf` (`137.2 tok/s` prefill, **`61.1 tok/s` decode**, `0` CPU fallbacks).
- **100% Verified Speculative Decoding (`pyrattle.llm.speculative`):** Lossless rejection-sampling speculative decoder pairing verified Llama-3.2 1B (draft) with verified Llama-3.1 8B (target) via KV-offset multi-token verification (`err=1.43e-6`), small-`T` Metal GEMM fast path, & O(1) KV rollback (`48/48 = 100.0%` bit-exact greedy match).
- **Verified `while` Loops with `decreases(...)` Termination Proofs & Path-Sensitive `if/elif/else`:** Full compiler + `pyrattle-check` (`RULE WHILE_TERM`) + Z3 SMT support (`66/66` `unsat` in `14 ms`), demonstrated with a formally verified LZ4 block decompressor (**`18.16 GB/s`**, `1,305.5×` Python, `64/64` hostile zip-bombs safely returning `-1`), Limit Order-Book matching engine (**`182.4M fills/s`**, `73.3×` Python), and Binary Search (`0.35 µs/query`).
- **Release Docs & Full CI Gate:** Added `docs/` (`quickstart.md`, `verification_model.md`, `pytorch_and_llm.md`), `LICENSE`, `SECURITY.md`, and 30-stage CI verification.

## `v0.20.0`
- Drop-in `pyrattle.torch_nn` (`VerifiedRMSNorm`, `VerifiedGELU`, `VerifiedLogSoftmax`, `VerifiedFlashAttention`, `VerifiedTransformerBlock`, `replace_with_verified`) beating PyTorch 2.16 on 5/5 ops with 0 graph breaks.
- Live Z3 5.5.0 SMT-LIB 2.6 proof closure across 14/14 example modules (`151/151` VCs `unsat`).
- Zero-CUDA-SDK dynamic `libcuda` (`--backend cuda`) PTX runtime.
- Native verified `Q4_K` / `Q6_K` Metal + C11 kernels, Qwen2.5 QKV biases, verified sampling, multi-turn KV prefix reuse, and OpenAI-compatible `pyrattle-serve`.

## `v0.19.0`
- Fused `32×32` `simdgroup_float8x8` `q4_0` Metal prefill GEMM (`1.33 TFLOP/s`, `4.28×` faster Llama-3.2 1B prefill, `3.78×` faster Llama-3.1 8B prefill), verified `q8_0` LM-head, live QLoRA on real Meta Llama-3.2 1B (`NLL 7.386 -> 0.0006` in `2.47s`), and live PyTorch 2.16 `torch.compile(fullgraph=True)` + `torch.autograd.gradcheck`.

## `v0.16.0` – `v0.18.0`
- Real Meta Llama-3.1 8B (`22.8 tok/s`, `96.4 GB/s`) & Llama-3.2 1B (`113.6 tok/s`) on 100% verified Metal kernels, zero-dep GGUF v2/v3 loader + BPE tokenizer, thread-safe TLS `metal_batch`, dynamic RAII `PyCapsule` `metal_pin`, 4-way VM/C11/Rust/Metal differential fuzzer, and Linux soft-`f16` fallback.

## `v0.1.0` – `v0.15.0`
- Core Tier-0 Flux verifier, lockstep witness-binding `pyrattle-check`, Active Borrow Registry, C11 / Rust / Metal / PTX / Lean 4 backends, multi-core `prange`, 3D FlashAttention-2 + GQA + KV-cache, verified autograd backward, `f16`/`i8`/`q4_0` quantization, `pyrattle-mcp`, Proof-CAS, PEP 740 bundles, and self-contained PEP 427 wheels.
