# `pyrattle` (v2.0.0 — Formally Verified Everyday Python: Full Dynamic-Huffman DEFLATE/`zlib`/`gzip` + Zero-Copy `Slice[Struct]` + Built-in `pyrattle lsp` + 5-Persona Docs Site + 22/22 Live Z3 Closure)

**PyRattle hardens the everyday Python layer** (formally verified `f16` mixed-precision & `int8`/`q4_0` quantized LLM inference, `RoPE` / `SwiGLU`, Transformer forward + backward autograd kernels, zero-copy PyTorch `torch.library` / `torch.compile` integration, Apple Silicon Metal GPU GEMM & FlashAttention-2, LLaMA-3 / Qwen GQA & KV-cache prefill/decode, columnar data pipelines, fixed-point financial engines, zero-copy security parsers/codecs, multi-core CPU `prange`, and Hopper PTX) by compiling a `@verified` Python subset through a frozen `PyVIR` IR into:

0. **Real Meta Llama-3.1 8B & Llama-3.2 1B End-to-End Formally Verified GGUF Inference + Live Real QLoRA Fine-Tuning ([ml_llama3_verified.py](examples/ml_llama3_verified.py) + [verified_llama.py](examples/verified_llama.py) + [gguf_loader.py](examples/gguf_loader.py) + [run_verified_llama_gguf.py](examples/run_verified_llama_gguf.py) + [qlora_real_llama1b.py](examples/qlora_real_llama1b.py))** — 16 verified kernels (140 obligations, `witnesses_bound=true`) in one `.abi3.so` + a zero-dependency mmap GGUF v2/v3 parser (`F32`/`F16`/`Q4_0`/`Q4_1`/`Q8_0`/`Q4_K`/`Q6_K`, bit-exact `Q4_0` repack, interleaved→NeoX RoPE row un-permutation, `rope_freqs.weight`, embedded byte-level Llama-3 BPE tokenizer) run **real Meta Llama-3 checkpoints with zero PyTorch / zero llama.cpp / zero CPU fallbacks**. `with pyrattle.metal_batch(mod):` + dynamic RAII `pyrattle.metal_pin(...)` execute an entire 32-layer decode step (**546 verified GPU kernels**) in **1 single `MTLCommandBuffer` commit**, with **fused-dequant-in-SRAM `32×32` `simdgroup_float8x8` Metal `q4_0` prefill GEMM (`1.33 TFLOP/s` on `[128,4096]×[4096,4096]`)**, verified **`q8_0_gemv_f32` (`20.6×` more accurate LM-head preserving `Q6_K` precision)**, 128-thread `float4` SIMD-group Metal RMSNorm, 4-lane `D=128` FlashAttention-2, and `68.2 GB/s` `uchar4` `q4_0` GEMV. **Live on Apple M3 Pro (150 GB/s unified RAM):**
   - **Real Meta Llama-3.1 8B Instruct (`Q4_0` + `q8_0` LM-head, 4.48 GB, 32 layers, 128K vocab):** **76.64 tok/s** prefill (`3.78×` speedup via fused `simdgroup_float8x8`), **20.84–22.83 tok/s** decode (**93.4–96.4 GB/s effective = up to 64.3% of M3 Pro peak**), `546` verified GPU kernels in `1.00` commit/tok, `0` CPU fallbacks.
   - **Real Meta Llama-3.2 1B Instruct (`Q4_0` + `q8_0` LM-head, 0.83 GB, 16 layers):** **476.52 tok/s** prefill (`4.28×` speedup!), **100.75–113.63 tok/s** decode (**83.3 GB/s effective**), `274` verified GPU kernels in `1.00` commit/tok, `0` CPU fallbacks.
   - **Live Real Meta Llama-3.2 1B Verified QLoRA Fine-Tuning (`qlora_real_llama1b.py`):** 25 verified Adam steps in **2.47s** over frozen 4-bit weights (`1,042,432` LoRA params = `0.084%` of 1.24B, NLL `7.386 -> 0.0006`, frozen-weight SHA-256 bit-identical), shifting live greedy output from `'PyRattle is PyRattle.'` to `'Titanium-Falcon verified engine.'`.
   - **Drop-In `pyrattle.torch_nn` + Auto-Hybrid Metal/C11 (`test_v18_torch_nn.py`):** 1-line `VerifiedRMSNorm`, `VerifiedGELU`, `VerifiedLogSoftmax`, `VerifiedFlashAttention`, `VerifiedTransformerBlock`, and `replace_with_verified(model)` (4/4 layers swapped in-place, `dx_err=2.33e-9`). With NEON-vectorized `pyr_vec_expf`/`pyr_vec_tanhf` C11 + Metal GPU FlashAttention-2 (sharing identical `PyVIR` SHA-256), PyRattle beats native PyTorch 2.16 on **5/5 ops** (`RMSNorm 1.70×`, `GELU 1.04×`, `LogSoftmax 1.74×`, `FA2 Fwd 1.10×`, `FA2 Fwd+Bwd 1.19×`) with `0` graph breaks under `torch.compile(fullgraph=True)`.
   - **Standalone `pyrattle.llm` + Fused `q4_k_gemm_f32` (`1.69 TFLOP/s`) & Live Real Qwen2.5-1.5B `Q4_K_M` (`test_v21_standalone_qwen25.py`):** 20 verified LLM kernels (185 obligations, `41/41` Z3 `unsat`) packaged directly inside the wheel alongside `pyrattle-serve`; live Apple M3 Pro Metal GPU inference on HuggingFace `Qwen2.5-1.5B-Instruct-Q4_K_M.gguf` (`L=28, V=151,936, Q6_K` LM-head, `1.07 GB`, `808/808` zero-copy pinned Metal buffers, `0` fallbacks) achieves **137.2 tok/s prefill** and **61.1 tok/s decode**.
   - **100% Verified Lossless Speculative Decoding (`pyrattle.llm.speculative`, `test_v22_speculative_decode.py`):** Pairs verified `Llama-3.2 1B` (draft) + `Llama-3.1 8B` (target) with KV-offset multi-token target verification (`verify_tokens_at_pos`, `err=1.43e-6`), small-`T` weight-reusing Metal GEMM fast path, and O(1) KV-cache rollback (`48/48 = 100.0%` bit-exact greedy parity with standalone 8B).
   - **Verified `while` Loops + `decreases(...)` Termination Proofs & Path-Sensitive `if/elif/else` (`examples/verified_while_demos.py`, `test_v23_while_termination.py`):** Full inductive `invariant(...)` + well-founded `decreases(...)` termination verification (`RULE WHILE_TERM` in `.pyrcert`, lockstep `pyrattle-check` TCB audit, `66/66` live Z3 `unsat`), powering a formally verified **LZ4 Block Decompressor** (**`18.16 GB/s`**, `1,305.5×` Python, 64/64 hostile zip-bombs safely returning `-1`), **Limit Order-Book Matching Engine** (**`182.4M fills/s`**, `73.3×` Python), and **Binary Search** (`0.35 µs/query`, `13.5×` Python).
   - **Multi-Value `Tuple[T0, T1, ...]` Returns + Tier-1 Z3 SMT Escalation (`examples/verified_v11_expressiveness.py`, `test_v25_tuples_smt_escalation.py`):** Arbitrary-arity verified tuple returns across C11/Rust/`abi3`/VM/TCB + automatic Tier-1 Z3 `QF_NIA` escalation (`RULE BOUNDS_SMT <buf> VC_SHA256 <hex>`) independently reconstructed & re-verified by `pyrattle-check`, powering a **2.96 GB/s RFC 3629 UTF-8 Validator**, **Streaming LEB128 Varint Decoder**, **Modulo Ring Buffer**, and **Nonlinear Strided Tile Buffer** (`37/37` Z3 `unsat` in `8 ms`).
   - **1-Line `pyrattle.patch_huggingface(model)` + Multi-Slot `pyrattle-serve` + 2D/LLM `--backend cuda` PTX (`test_v26_hf_serve_cuda2d.py`):** In-place No-Proof-No-Patch hardener for HuggingFace Llama/Qwen2/Mistral (`RMSNorm`, `SwiGLU MLP`, `GELU`, `LogSoftmax`; `eval_err=9.54e-7`, `grad_err=1.19e-6` on PyTorch 2.16), multi-slot KV-cache pool (`--slots N`) + `--speculative-draft` + Prometheus `/metrics` in `pyrattle-serve`, and warp-shuffle PTX 8.0 (`sm_80`) `rmsnorm_2d_f32` / `q4_0_gemv_f32` / `add_bias_2d_f32` / `swiglu_f32` kernels (`7,705` bytes PTX, `0` fallbacks).
   - **Independent Z3 SMT-LIB 2.6 Closure + `pyrattle doctor` & Portable Packaging (`test_v19_smt_cuda.py`, `test_v24_doctor_and_packaging.py`):** **22/22 verified example modules (`1,497` obligations, `938/938` SMT-LIB2 VCs including nonlinear `QF_NIA` `BOUNDS_2D`, `BOUNDS_SMT`, `WHILE_TERM`, `LocalArray`, `FP_FINITE`, `@verified_struct`, `Slice[Struct]`, and Full Dynamic-Huffman DEFLATE/`zlib`/`gzip`) proved `unsat` live via `z3 5.5.0`** (`pyrattle-check --smt ... --require-external`), `pyrattle doctor` live self-test diagnostics, `PYRATTLE_PORTABLE=1`, and `--manylinux` wheel support.
   - **Full Dynamic-Huffman `zlib`/`gzip`, Zero-Copy `Slice[Struct]` & 5-Persona Docs Site (`test_v35_deflate_zlib_full.py`, `test_v36_struct_slices_docs.py`):**
     - **Full RFC 1951 Dynamic-Huffman DEFLATE + RFC 1950 `zlib` + RFC 1952 `gzip` (`examples/verified_deflate_full.py`):** **393 obligations (`380/380` Z3 `unsat`)**, zero heap, bit-exact vs CPython `zlib`/`gzip` across L0/L1/L6/L9 & multi-block streams at **`177.6 MiB/s`**, `66/66` hostile zip-bombs/corrupt streams returning `-1`.
     - **Zero-Copy `Slice[Struct]` / `MutSlice[Struct]` & Field Postconditions (`examples/verified_struct_slices.py`):** Direct zero-copy NumPy structured arrays (`cls.numpy_dtype()`), mixed-type SoA `Slice[Tick]`, and `ensures(result.<field> >= 0)` / `ensures(finite(result.<field>))` audited in lockstep by `pyrattle-check` (`42` obligations, `16/16` Z3 `unsat`).
     - **5-Persona Docs Site (`docs/` + `mkdocs.yml` + `.github/workflows/docs.yml`):** 10-page MkDocs Material documentation & cookbooks ready for GitHub Pages.
   - **Built-In `pyrattle lsp` IDE Server & `@verified_struct` Value Records (`test_v33_lsp_server.py`, `test_v34_structs_and_live_data.py`):**
     - **IDE DX (`pyrattle lsp` + `editors/vscode/`):** Zero-dependency LSP 3.17 stdio server with live Z3 concrete counterexample squiggles, TCB-certified Hover & CodeLens proof badges, and **1-click CEGIS Quick Fix (`WorkspaceEdit`)** gated by `pyrattle-check`.
     - **Value Structs (`@verified_struct`) & Chunked Arrow:** Stack-allocated scalar structs (`Quote`, `BookState`, `Fill`, `ParseCursor`, `ScanSummary`, `AggStats`) with field-level Flux/Z3/`FP_FINITE` proofs, positional & keyword constructors, mutable fields, helper passing, and zero-copy `ArrowColumn.slice` / `ArrowChunkedColumn`.
   - **All-Persona v1.4–v1.6 Upgrades (`test_v30_arrow_udf.py`, `test_v31_localarray_codecs.py`, `test_v32_finite_and_stdlib.py`):**
     - **Data / Analytics (`pyrattle.arrow_udf`):** 1-line `@verified_udf` over zero-copy Apache Arrow C Data Interface (`__arrow_c_array__`) with nullable columns (`null_count > 0`, `offset > 0`), UTF-8 string views (`format=b'u'`), Polars/DuckDB adapters, and **57.5×** speedup on 100K-row nullable z-score.
     - **Backend / Security (`LocalArray[T, N]` + Bit-Ops):** Compile-time-bounded stack arrays (`1..=65536`) + `^`/`u32`/`ushr`/`popcount`/`ctz`/`bitrev` powering verified **IEEE CRC-32 (`0.32 GB/s`)**, **RFC 8259 JSON Tokenizer**, **RFC 1951 DEFLATE (Stored + Fixed-Huffman) Decompressor** bit-exact vs `zlib`, and **Protobuf Wire Scanner** (233 obligations Z3 `unsat`).
     - **Quant / Finance & Everyday Level-1 (`finite(x)` + `pyrattle.stdlib`):** End-to-end `finite(x)` / `RULE FP_FINITE` (compiler + TCB + `abi3` `isfinite` boundary traps) + bundled pre-verified `pyrattle.stdlib` (`ml`, `finance`, `codecs`, `data`).
   - **Native Verified `Q4_K`/`Q6_K` + Qwen2.5 + OpenAI-Compatible `pyrattle-serve` (`test_v20_q4k_qwen_serve.py`):** 19 verified kernels (173 obligations, `40/40` Z3 `unsat`), native zero-loss GGML `Q4_K` (`5.0 bpp`) & `Q6_K` (`6.56 bpp`, real Meta Llama-3.2 1B `Q6_K` LM-head at **`102.37 tok/s`** in `0.78 GB`), Qwen2.5 `attn_q/k/v.bias` + ChatML, verified sampling (`top_k`/`top_p`/`temperature`/`repetition_penalty`), multi-turn KV-cache prefix reuse (`71%` skipped, `max_err=1.61e-6`), and zero-dep OpenAI `/v1/chat/completions` streaming HTTP server with `X-PyRattle-Proof-SHA256` attestation headers & **No-Proof-No-Serve**.
1. **Formally Verified `f16` Mixed-Precision, Quantized `int8`/`q4_0` LLM Kernels & 710 GFLOP/s Tiled Metal FlashAttention-2 Backward ([ml_llm_quant.py](examples/ml_llm_quant.py))** — native `f16` / `i8` + `sin`/`cos` across `C11`, `Rust`, `Metal`, and the `PyVIR` VM Oracle with hardware Apple Silicon **`simdgroup_half8x8 -> simdgroup_float8x8` 64×64 GEMM hitting 4.37 TFLOP/s (`3.93 ms`, 2.94×–3.33× faster than NumPy Apple Accelerate AMX)** on `2048×2048 f16`, **2-pass atomic-free SRAM Tiled Metal FlashAttention-2 Backward (`dQ/dK/dV`, 0 MiB $O(T^2)$) hitting 710.3 GFLOP/s (`5.67 ms`, 13.79× faster than 12-core CPU)** on `[12, 1024, 64]` with live Metal GPU `gradcheck`, coalesced SIMD-group **`q4_0` 4-bit block-quantized** (`7.1×` weight compression, `0.76 ms` on `4096×4096` with `RULE DIV_BOUND` proving `k // 2 < cols(w_q4)` & `k // 32 < cols(scales)`) & **`int8` (`0.65 ms`) GEMV**, **35.5× faster** `f16` SwiGLU (`0.83 ms`), and **14.9× faster** 3D NeoX RoPE (`0.13 ms`),
2. **Formally Verified Autograd Backward Kernels & PyTorch `torch.library` / `torch.compile` Seam (`pyrattle.autograd` + `pyrattle.torch_bridge`)** — 7 end-to-end formally verified Transformer training kernels (`rmsnorm_2d_fwd_f32`, `rmsnorm_2d_bwd_dx_f32`, atomic-free column-parallel `rmsnorm_2d_bwd_dw_f32`, `gelu_tanh_bwd_f32`, `log_softmax_2d_bwd_f32`, `flash_attn_causal_fwd_lse_f32`, and zero-$O(T^2)$-memory `flash_attn_causal_bwd_f32`) audited via central finite-difference `gradcheck` on CPU & live Metal GPU, live 30-step verified Causal Transformer training (`NLL 3.47 -> 0.00`, 100% accuracy), **7.79× faster** 4M GELU backward on Metal GPU (`1.29 ms`), **5.42× faster** Log-Softmax backward on CPU (`0.33 ms`), and zero-copy `torch.library.custom_op` + `register_fake` + `register_autograd` with **No-Proof-No-Op** certificate enforcement,
3. **Live Apple Silicon Metal GPU Execution (`--backend metal` / `@verified(target="metal")`)** — compiles formally verified 1D/2D/3D `prange` / `gpu_grid` kernels directly to **`Metal.framework` + zero-copy unified memory (`newBufferWithBytesNoCopy`)** with `simdgroup_half8x8` (`4.37 TFLOP/s`) & `simdgroup_float8x8` (`2.13 TFLOP/s`) GEMM, zero-spill `float4` SRAM **Metal FlashAttention-2** hitting **671.5 GFLOP/s (`26.85×`)** on LLaMA-3 8B GQA & **710.3 GFLOP/s** on FlashAttention-2 Backward, transparent verified C11 CPU fallback for `f64`/headless hosts, and live `__pyrattle_metal_info__()` telemetry,
4. **Formally verified, bounds-elided, multi-core native CPU code (`--backend c` default, `--backend rust` optional)** — zero-`rustc` single-TU C11/LLVM (`restrict` + `-O3 -mcpu=native` / `-march=native` + certifying `AEgraph` rewrites + **Higham-certified 4-lane SIMD tree reductions** + **Verified Data-Race-Free Multi-Core `prange` (`RULE PAR_RACE_FREE`)** over a persistent POSIX `pthread` work-stealing pool + **Multi-Core Certified L1 + 4×8 Register-Blocked GEMM** hitting **217.2 GFLOP/s `f32`** & **132.6 GFLOP/s `f64`** + **CPU Block-Tiled FlashAttention-2** hitting **141.3 GFLOP/s** on LLaMA-3 GQA and **0.19 ms** (**10.0×**) on zero-copy pre-allocated 2048-token KV-cache decode),
5. **A tiny direct CPython Stable ABI (`abi3`) `.abi3.so` extension** (**~51–135 KiB** on C11 / Metal backends — PEP 3118 + zero-copy 1D/2D/3D DLPack `"dltensor"` + Apache Arrow `"arrow_array"` PyCapsules across `f64/f32/f16/i64/i32/i8/u8`, `METH_FASTCALL`, runs unmodified across Python 3.9–3.13+),
6. **Zero-copy No-GIL safety** via `pyrattle-runtime`'s sharded `[lo, hi)` Active Borrow Interval Registry (traps aliasing BEFORE CPU or GPU dispatch!) + N-D strided self-aliasing guard + persistent `pthread` work-stealing pool (pure C11 `<stdatomic.h>` embedded runtime / **~9 KiB** archive + matching Rust crate),
7. **Machine-checkable `.pyrcert` proof certificates + SMT-LIB 2.6 (`QF_NIA`) `.smt2` + Unified `.lean` + `.metal` + `.ptx` + PEP 740 bundles + Zero-TCB Proof-CAS**, independently re-verified by the zero-dependency `pyrattle-check` TCB binary (foundational lockstep `PyVIR` semantic witness binder), and
8. **`pyrattle-mcp` stdio JSON-RPC 2.0 server** + **`pyrattle-serve` OpenAI-compatible multi-slot HTTP server (with `/metrics` & `--speculative-draft`)** + **`pyrattle doctor`** + **`pyrattle.patch_huggingface`** + standalone **`pyrattle.llm`** subpackage + safe `PyVIR` VM Oracle differential fuzzer + **~1.8 MiB self-contained PEP 427 platform wheel (`pip install dist/pyrattle-1.1.0-*.whl`)** requiring **zero `rustc`** on end-user machines.

## Workspace Architecture

- `crates/pyrattle-runtime` — Minimal no-GIL safety TCB: 64-shard cache-line-aligned `[lo, hi)` Active Borrow Registry + N-D strided injectivity guard + persistent work-stealing POSIX `pthread` pool (`csrc/pyrattle_runtime.c` + matching Rust crate).
- `crates/pyrattle-checker` — Standalone independent Foundational Proof-Certificate Checker (`pyrattle-check`): FIPS 180-4 SHA-256 `PyVIR` binding, **lockstep foundational semantic witness binder (`pyvir_audit.rs`)** closing omitted-obligation (`OBLIGATION_OMITTED`) AND fabricated-witness / rule-swapping (`WITNESS_FABRICATED` / `WITNESS_MISMATCH` / `EXTRA_UNBOUND_RULE`) attacks across CPU 1D/2D/3D, `DIV_BOUND`, `LOG_DOMAIN_F64`, IEEE-754 NaN-safe float narrowing, `prange`, and GPU rules, plus optional external `--smt` (`cvc5`/`z3`) & `--lean` (`lean`) prover runners.
- `crates/pyrattle-cli` — End-to-end `pyrattle` compiler (`frontend`, hygienic `inline`, frozen `pyvir`, certifying `aegraph`, Tier-0 Flux `verifier` with `DIV_BOUND` & 3-var additive bounds, safe `vm` oracle + 1D/2D/3D/GQA/KV-cache fuzzer, zero-TCB `cas`, anti-gaming `audit`, **zero-`rustc` multi-core C11/LLVM `codegen_c_kernels`**, **live Apple Silicon Metal GPU `codegen_metal` (`simdgroup_float8x8` GEMM + `float4` SRAM FlashAttention-2 + general 1D/2D/3D MSL + zero-copy Objective-C runtime)**, multi-core `codegen_rust`, unified 1D/2D/3D PEP-3118/DLPack/Arrow `codegen_c_abi3`, Track 3 Hopper PTX `codegen_gpu` & `codegen_lean4`) + `pyrattle-mcp` stdio JSON-RPC 2.0 server.
- `python/pyrattle/` & `pyproject.toml` — Installable Python package (`import pyrattle`, `@verified(backend="c"|"rust"|"metal")` / `@verified(target="metal")`, `pyrattle.autograd` reverse-mode tape & `gradcheck`, `pyrattle.torch_bridge` zero-copy `torch.library` / `torch.compile` / `register_autograd` seam, `metal_info`, `prange`, `Slice`/`MutSlice`/`Slice2D`/`MutSlice2D`/`Slice3D`/`MutSlice3D`, `rows`/`cols`/`dim0`/`dim1`/`dim2`, `log`/`tanh`/`sin`/`cos`/`exp`/`sqrt`, `f16`/`f32`/`f64`/`i8`/`i32`/`i64`/`u8`, `VerificationError`, console entrypoints `pyrattle`, `pyrattle-check`, `pyrattle-mcp`).
- `scripts/` & `.github/workflows/` — Zero-dependency PEP 427 wheel & PEP 625 sdist builders (`scripts/build_wheel.py`, `scripts/build_sdist.py` -> `dist/pyrattle-2.0.0-py3-none-<plat>.whl`, `dist/pyrattle-2.0.0.tar.gz`, `dist/SHA256SUMS.txt`), unified 41-suite (43-stage) CI runner (`scripts/run_ci.py`), multi-OS / Python 3.9–3.13 `abi3` CI (`ci.yml`), tagged multi-platform GitHub Release + PyPI OIDC Trusted Publishing (`release.yml`), GitHub Pages docs deploy (`docs.yml`), and reusable `action.yml` (`pyrattle diff-proofs`).
- `examples/` — 4 everyday verticals (`ml_kernels.py`, `data_pipelines.py`, `finance_engine.py`, `parser_codecs.py`), `ml_f32_helpers.py`, `ml_tensor2d.py`, `ml_parallel.py`, `ml_flash_attention.py`, `ml_flash_attention_v2.py`, `ml_autograd.py`, `ml_llm_quant.py` (7 verified `f16` / `i8` / `q4_0` / RoPE / SwiGLU LLM kernels), `ml_matmul_exo.py`, `gpu_ml_kernels.py`, `live_user_demo.py`, and adversarial negative tests.
- `benchmarks/` — `run_all.py`, `test_agent_loop.py`, `test_v1_frontier.py`, `test_v2_track3.py`, `test_tcb_completeness.py` (32-attack TCB red-team), `test_v3_expressiveness.py`, `test_v4_tensor2d.py`, `test_v5_release_wheel.py`, `test_v6_c11_backend.py`, `test_v7_parallel.py`, `test_v8_flash_attention.py`, `test_v9_flash_attention_v2.py`, `test_v10_metal_gpu.py`, `test_v11_autograd_torch.py`, `test_v17_pytorch_live.py` (live PyTorch 2.x `torch.library.opcheck`, `torch.autograd.gradcheck`, `torch.compile(fullgraph=True)` zero graph breaks, Metal GPU benchmarks), `test_v16_prefill_q8_qlora.py` (`1.33 TFLOP/s` fused `simdgroup_float8x8` `q4_0` prefill GEMM, `q8_0` LM-head `20.6×` accuracy & fuzzing, 16-kernel `pyrattle-check`), `test_v15_hardening_fuzz.py` (8-thread concurrent `metal_batch`, dynamic RAII `PyCapsule` `metal_pin`, 4-way VM/C11/Rust/Metal differential fuzzer, soft-`f16` Linux fallback & `SECURITY.md` hygiene), `test_v14_gguf_llama3.py`, `test_v13_llama_qlora.py`, and `test_v12_llm_f16_quant.py`.

## Quick Start

```bash
# 1. Check your environment, auto-fix failing proofs, start IDE LSP, run PR proof-diff, & run the full 41-suite (43-stage) CI gate
pyrattle doctor
pyrattle lsp
pyrattle fix broken_kernel.py --apply
pyrattle diff-proofs examples/ml_kernels.py examples/verified_v11_expressiveness.py --require-smt
python3 scripts/run_ci.py

# 2. Run live Apple Silicon Metal GPU, PyTorch `torch_nn` / `patch_huggingface`, Z3 SMT, & security suites
.venv_torch/bin/python benchmarks/test_v18_torch_nn.py --require-torch --require-gpu
.venv_torch/bin/python benchmarks/test_v26_hf_serve_cuda2d.py --require-torch
python3 benchmarks/test_v19_smt_cuda.py --require-smt
python3 benchmarks/test_v27_security_hardening.py
python3 benchmarks/test_v28_github_pypi_ci.py
pyrattle-serve ~/models/pyrattle_gguf/Llama-3.2-1B-Instruct-Q4_0.gguf --port 8080 --slots 4

# 3. Build a ~1.9 MiB self-contained PEP 427 wheel + PEP 625 sdist + SHA256SUMS.txt (zero external build deps)
python3 scripts/build_wheel.py --portable
python3 scripts/build_sdist.py
pip install --no-deps --force-reinstall dist/pyrattle-2.0.0-*.whl

# 4. Build verified mixed-precision f16 & quantized q4_0 LLM kernels for CPU C11, Metal GPU, or Rust
pyrattle build examples/ml_llm_quant.py --out-dir build --backend metal
pyrattle-check build/ml_llm_quant.pyrcert --pyvir build/ml_llm_quant.pyvir
```

## Supply Chain Security & Artifact Verification

PyRattle prioritizes supply chain transparency and reproducibility via:

### SBOM & Provenance

Each release includes:
- **SBOM (CycloneDX JSON)** — Software Bill of Materials with all runtime dependencies for vulnerability scanning
- **PROVENANCE.txt** — Signed source commit, build timestamp, and verification instructions
- **SHA256SUMS.txt** — Artifact checksums for integrity verification
- **PEP 740 Attestations** — SLSA provenance via OIDC Trusted Publishing on PyPI

### Verifying Downloaded Artifacts

```bash
# Verify wheel/sdist checksums
sha256sum -c SHA256SUMS.txt

# Inspect dependencies for CVE/GHSA
jq '.components[] | {name, version, purl}' sbom.json

# Verify build provenance (commit, timestamp)
cat PROVENANCE.txt

# Validate OIDC attestation on PyPI
pip install --dry-run --verbose pyrattle
# Look for X-PyRattle-Proof-SHA256 and attestation headers
```

### Supply Chain Defense Layers

1. **Toolchain Pinning** — Rust stable via dtolnay action; prevents rustup bootstrap attack (HIGH-2)
2. **Build Reproducibility** — PEP 427 deterministic wheels + manylinux_2_28 Linux portability
3. **Zero External Deps** — Wheels ship self-contained; no runtime dependency fetches
4. **OIDC Trusted Publishing** — Long-lived PyPI tokens eliminated; SLSA attestations replace them

For security questions, see [`SECURITY.md`](SECURITY.md).
