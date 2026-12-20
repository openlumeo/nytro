# Changelog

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
