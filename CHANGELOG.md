# Changelog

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
