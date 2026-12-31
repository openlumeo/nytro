#!/usr/bin/env python3
"""Unified Local & CI Verification Gate for Nytro (`v3.0.0`).

Runs the complete end-to-end verification pipeline from a clean checkout:
  1. `cargo test --workspace` (Rust TCB, AEgraph, VM, Borrow Registry unit tests)
  2. `cargo build --release` (zero-dependency release binaries + runtime staticlib)
  3. Build all 6 core example modules (`ml_kernels`, `data_pipelines`, `finance_engine`,
     `parser_codecs`, `ml_matmul_exo`, `gpu_ml_kernels`) on the default zero-`rustc` C11
     backend + multi-target `gpu-build`
  4. All 30 Python verification, adversarial soundness, fuzzing, zero-`rustc` standalone
     wheel, cross-backend equivalence, multi-core `prange` scaling, 3D FlashAttention-2 /
     GQA / KV-cache, Apple Silicon Metal GPU (`--backend metal`), Verified Autograd
     Backward + PyTorch `torch.library` / `torch.compile` bridge, Verified `f16` / `i8` /
     `q4_0` / `q4_k` / `q6_k` Quantized LLM + Tiled Metal FA2 Backward, `nytro doctor`,
     Multi-Value `Tuple` Returns + Tier-1 Z3 SMT Escalation, `patch_huggingface`,
     Multi-Slot `nytro-serve` + `/metrics`, 2D/LLM CUDA PTX, and benchmark suites.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import sysconfig
import time
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = ROOT / "build"
GPU_DIR = BUILD_DIR / "gpu"


def run_step(name: str, cmd: List[str], env: dict[str, str] | None = None) -> float:
    print(f"\n{'=' * 78}")
    print(f"[CI] >>> {name}")
    print(f"[CI]     $ {' '.join(cmd)}")
    print(f"{'=' * 78}", flush=True)
    t0 = time.perf_counter()
    subprocess.run(cmd, cwd=str(ROOT), env=env, check=True)
    dt = time.perf_counter() - t0
    print(f"[CI] <<< PASS: {name} ({dt:.2f}s)", flush=True)
    return dt


def build_core_examples(py_inc: str) -> float:
    t0 = time.perf_counter()
    cli = str(ROOT / "target" / "release" / "nytro")
    rt = str(ROOT / "target" / "release" / "libnytro_runtime.a")
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    GPU_DIR.mkdir(parents=True, exist_ok=True)

    examples = [
        "examples/ml_kernels.py",
        "examples/data_pipelines.py",
        "examples/finance_engine.py",
        "examples/parser_codecs.py",
        "examples/ml_matmul_exo.py",
        "examples/gpu_ml_kernels.py",
    ]
    print(f"\n{'=' * 78}")
    print("[CI] >>> Build all 6 core example `.abi3.so` modules + GPU targets")
    print(f"{'=' * 78}", flush=True)
    for ex in examples:
        cmd = [cli, "build", str(ROOT / ex), "--out-dir", str(BUILD_DIR), "--runtime-lib", rt]
        if py_inc:
            cmd.extend(["--python-include", py_inc])
        subprocess.run(cmd, cwd=str(ROOT), check=True)
    subprocess.run(
        [cli, "gpu-build", str(ROOT / "examples/gpu_ml_kernels.py"), "--out-dir", str(GPU_DIR)],
        cwd=str(ROOT),
        check=True,
    )
    dt = time.perf_counter() - t0
    print(f"[CI] <<< PASS: Core example builds ({dt:.2f}s)", flush=True)
    return dt


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Nytro CI verification pipeline")
    parser.add_argument("--skip-build", action="store_true", help="Skip cargo build and example rebuilds")
    parser.add_argument("--skip-benchmarks", action="store_true", help="Skip benchmarks/run_all.py")
    parser.add_argument("--python", default=sys.executable, help="Python interpreter for test suites")
    args = parser.parse_args()

    py = args.python
    raw_inc = sysconfig.get_path("include") or ""
    py_inc = raw_inc if os.path.isfile(os.path.join(raw_inc, "Python.h")) else ""
    env = os.environ.copy()
    if py_inc:
        env["NYTRO_PYTHON_INCLUDE"] = py_inc

    results: List[Tuple[str, float]] = []
    t_all = time.perf_counter()

    results.append(
        (
            "1/41 cargo test --workspace",
            run_step("1/41 Rust workspace unit & soundness tests", ["cargo", "test", "--workspace"], env=env),
        )
    )

    if not args.skip_build:
        results.append(
            (
                "cargo build --release",
                run_step("Rust release build", ["cargo", "build", "--release", "--workspace"], env=env),
            )
        )
        results.append(("Core 6 example modules (C11)", build_core_examples(py_inc)))

    suites = [
        ("Optimizer CLI", "benchmarks/optimizer_cli_cases.py"),
        ("Optimizer snapshot projection", "benchmarks/optimizer_projection_cases.py"),
        ("Optimizer weighted resume", "benchmarks/optimizer_resume_cases.py"),
        ("Optimizer held-out native cases", "benchmarks/optimizer_holdout_cases.py"),
        ("Optimizer rewrite audit", "benchmarks/optimizer_audit_cases.py"),
        ("Optimizer fallback parity", "benchmarks/optimizer_fallback_cases.py"),
        ("Automatic loop optimizer", "benchmarks/test_auto_loops.py"),
        ("Automatic loop scanner", "benchmarks/optimizer_scanner_cases.py"),
        ("2/41 Foundational TCB & Completeness (32 attacks)", "benchmarks/test_tcb_completeness.py"),
        ("3/41 Live Developer Experience (`import nytro`)", "examples/live_user_demo.py"),
        ("4/41 Agent Loop (`nytro-mcp` + PEP 740)", "benchmarks/test_agent_loop.py"),
        ("5/41 v1 Frontier (DLPack, Arrow, AEgraph, VM, CAS)", "benchmarks/test_v1_frontier.py"),
        ("6/41 v2 Track 3 (GPU Metal/PTX/Lean 4 + 2D GEMM)", "benchmarks/test_v2_track3.py"),
        ("7/41 v3 Expressiveness (`f32`/`i32` + Helpers + Fuzz)", "benchmarks/test_v3_expressiveness.py"),
        ("8/41 v4 Native 2D Tensors + Bit-Exact L1/4x8 GEMM", "benchmarks/test_v4_tensor2d.py"),
        ("9/41 v5 Zero-rustc Release Wheel (2.0 MiB, `/tmp` venv)", "benchmarks/test_v5_release_wheel.py"),
        ("10/41 v6 C11 vs Rust Equivalence + Borrow Storm + GEMM", "benchmarks/test_v6_c11_backend.py"),
        ("11/41 v7 Verified Multi-Core `prange` + 217 GFLOP/s GEMM", "benchmarks/test_v7_parallel.py"),
        ("12/41 v8 Verified 3D FlashAttention + GELU + LogSoftmax", "benchmarks/test_v8_flash_attention.py"),
        ("13/41 v9 Tiled FlashAttention-2 + GQA + KV-Cache (141 GF)", "benchmarks/test_v9_flash_attention_v2.py"),
        ("14/41 v10 Live Apple Silicon Metal GPU (`--backend metal`)", "benchmarks/test_v10_metal_gpu.py"),
        ("15/41 v11 Verified Autograd Backward + torch.library", "benchmarks/test_v11_autograd_torch.py"),
        ("16/41 v12 Verified f16/i8/q4_0 LLM + Metal FA2 Backward", "benchmarks/test_v12_llm_f16_quant.py"),
        ("17/41 v13 Batched Metal LLaMA-3 q4_0 Inference & QLoRA", "benchmarks/test_v13_llama_qlora.py"),
        ("18/41 v14 Zero-Dep GGUF Loader & Llama-3 BPE", "benchmarks/test_v14_gguf_llama3.py"),
        ("19/41 v15 Production Hardening & 4-Way Diff Fuzzer", "benchmarks/test_v15_hardening_fuzz.py"),
        ("20/41 v16 Tiled q4_0 Prefill GEMM + q8_0 LM-Head", "benchmarks/test_v16_prefill_q8_qlora.py"),
        ("21/41 v17 Live PyTorch 2.x torch.compile + gradcheck", "benchmarks/test_v17_pytorch_live.py"),
        ("22/41 v18 Drop-In nytro.torch_nn + Auto-Hybrid", "benchmarks/test_v18_torch_nn.py"),
        ("23/41 v19 Live Z3 SMT Closure + Dynamic libcuda PTX", "benchmarks/test_v19_smt_cuda.py"),
        ("24/41 v20 Native Q4_K/Q6_K + Qwen2.5 + nytro serve", "benchmarks/test_v20_q4k_qwen_serve.py"),
        ("25/41 v21 Standalone nytro.llm + Fused q4_k GEMM", "benchmarks/test_v21_standalone_qwen25.py"),
        ("26/41 v22 Verified Lossless Speculative Decoding", "benchmarks/test_v22_speculative_decode.py"),
        ("27/41 v23 Verified while + decreases (LZ4 & Order-Book)", "benchmarks/test_v23_while_termination.py"),
        ("28/41 v24 nytro doctor, Portable Build & Hygiene", "benchmarks/test_v24_doctor_and_packaging.py"),
        ("29/41 v25 Multi-Value Tuple Returns & Tier-1 Z3 SMT", "benchmarks/test_v25_tuples_smt_escalation.py"),
        ("30/41 v26 patch_huggingface, Multi-Slot Serve & CUDA 2D", "benchmarks/test_v26_hf_serve_cuda2d.py"),
        ("31/41 v27 Security & Soundness Hardening Red-Team", "benchmarks/test_v27_security_hardening.py"),
        ("32/41 v28 PyPI sdist, diff-proofs & GitHub CI Audit", "benchmarks/test_v28_github_pypi_ci.py"),
        ("33/41 v29 Z3 Counterexamples, Carets & `nytro fix`", "benchmarks/test_v29_z3_counterexamples_fix.py"),
        ("34/41 v30 Zero-Copy Arrow/Polars/DuckDB `@verified_udf`", "benchmarks/test_v30_arrow_udf.py"),
        ("35/41 v31 LocalArray, Bit-Ops, CRC-32/JSON/DEFLATE/Protobuf", "benchmarks/test_v31_localarray_codecs.py"),
        ("36/41 v32 `finite(x)` RULE FP_FINITE & `nytro.stdlib`", "benchmarks/test_v32_finite_and_stdlib.py"),
        ("37/41 v33 Built-in `nytro lsp` & VS Code Extension", "benchmarks/test_v33_lsp_server.py"),
        ("38/41 v34 `@verified_struct` & Chunked/Live Data Integration", "benchmarks/test_v34_structs_and_live_data.py"),
        ("39/41 v35 Full Dynamic-Huffman DEFLATE / zlib / gzip", "benchmarks/test_v35_deflate_zlib_full.py"),
        ("40/44 v36 `Slice[Struct]`, Field Postconditions & 5-Persona Docs", "benchmarks/test_v36_struct_slices_docs.py"),
        ("41/44 v37 Phase 1: 6-Layer Lockstep, KernelTable & Accuracy Gate", "benchmarks/test_v37_phase1_discipline.py"),
        ("42/44 v38 Phase 2: Paged-KV, Continuous Batching & Concurrency", "benchmarks/test_v38_phase2_serving_throughput.py"),
        ("43/47 v39 Phase 3: GGUF/BPE, NVFP4/MXFP8/MoE & BATCH_INVARIANT", "benchmarks/test_v39_phase3_gguf_moe_mask.py"),
        ("44/47 v40 Live Metal Batched GGUF Continuous-Batching Serving", "benchmarks/test_v40_live_batched_metal_serving.py"),
        ("45/47 v41 Satellite Packages (`nytro-vllm`, `langchain-nytro`, TCB)", "benchmarks/test_v41_satellite_packages.py"),
        ("46/49 v42 Repair Hooks, JSONL Proof Events & Conformance Kit", "benchmarks/test_v42_hooks_events_conformance.py"),
        ("47/49 v43 Zero-SRAM Small-T & Batched Q6_K/Q8_0 LM-Head Metal GEMM", "benchmarks/test_v43_batched_lmhead_metal.py"),
        ("48/50 v44 Bounded `exp(x)` `FP_FINITE` & Certified `PyVIR->C11` TV", "benchmarks/test_v44_exp_finite_and_tv.py"),
        ("49/52 v45 Fused QKV/SwiGLU + 8x32 Small-T Metal & Live CI Ruler", "benchmarks/test_v45_fused_qkv_swiglu_metal.py"),
        ("50/52 v46 Track-A Moat (LLM FP_FINITE + TCB-Bound PyVIR->C11 TV)", "benchmarks/test_v46_track_a_moat.py"),
        ("51/53 v47 Track-B (Tree Spec + q8_0 KV + 1-Dispatch Batched Attn)", "benchmarks/test_v47_track_b_spec_q8kv_batched.py"),
        ("52/54 v48 Receipt-Locked Docs, AST Boundaries, Adaptive-K & OECP-1.0", "benchmarks/test_v48_neuralsplice_upgrades.py"),
        ("53/59 v49 Live NVIDIA L4 30-Kernel PTX, Real 7B & Receipt Gate", "benchmarks/test_v49_nvidia_cuda_l4.py"),
        ("54/59 v50 Live Verified Serving Perimeter (GGUF/Slots/UTF-8 SSE)", "benchmarks/test_v50_verified_serving_boundary.py"),
        ("55/59 v51 Free-Threaded No-GIL (3.13t) Borrow Registry Stress", "benchmarks/test_v51_nogil_stress.py"),
        ("56/59 v52 Fused Q4_K (Metal+PTX) & Qwen3/Gemma-3/MoE Archs", "benchmarks/test_v52_fused_q4k_modern_archs.py"),
        ("57/59 v53 Live Verified BPE, Paged-KV Pool & Signed Diff Attest", "benchmarks/test_v53_live_bpe_pagedkv_diff_attest.py"),
        ("58/61 v54 VS Code VSIX, manylinux_2_28 & Native Windows Platform", "benchmarks/test_v54_vsix_and_platform.py"),
        ("59/61 v55 Auto-Contract Inference & Formally Verified Reverse-Mode AD", "benchmarks/test_v55_auto_infer_and_verified_ad.py"),
        ("60/61 v56 RULE CONSTANT_TIME (22nd Rule) & Verified Crypto Stdlib", "benchmarks/test_v56_constant_time_crypto.py"),
        ("61/62 v57 Quant/FinTech Suite, O(1) Attested Guards & Audit Dossier", "benchmarks/test_v57_quant_fintech_suite.py"),
        ("62/63 v58 Full MCP Server (Tools, Resources, Prompts, CLI Setup)", "benchmarks/test_v58_mcp_server.py"),
        ("63/65 v59 `nytro demo` Live CLI & 5 Colab Notebooks", "benchmarks/test_v59_demo_and_notebooks.py"),
        ("64/66 v60 Verified Cut Cross-Entropy (Metal + CUDA PTX + C11)", "benchmarks/test_v60_cut_cross_entropy.py"),
        ("65/67 v61 `nytro.patch_training` & Verified SwiGLU/RoPE/GRPO/DPO", "benchmarks/test_v61_patch_training.py"),
        ("66/68 v62 Zero-Copy MLX Bridge, `nytro export gguf` & Homebrew Tap", "benchmarks/test_v62_mlx_gguf_homebrew.py"),
        ("67/69 v63 Zero-Python Native C11 / C++20 / Rust Library Export", "benchmarks/test_v63_native_c_cpp_rust_export.py"),
        ("68/71 v64 P1 Verified #[repr(C)] Structs & Stateful HFT Contexts", "benchmarks/test_v64_verified_structs_hft_state.py"),
        ("69/71 v65 Step 2 Verified Zero-Copy Exchange Wire Decoders (ITCH/SBE/FIX)", "benchmarks/test_v65_verified_exchange_wire_decoders.py"),
        ("70/72 v66 Step 3 Hardware-Counter `nytro bench-rt` & `std::array` Harness", "benchmarks/test_v66_bench_rt_harness.py"),
        ("71/72 v67 Step 4 Zero-Python CUDA PTX 8.0 Quant Desk Suite (4 FP64 Kernels)", "benchmarks/test_v67_gpu_quant_a100_suite.py"),
        ("72/73 v72 MSVC .pyd JIT, mul_ge, Int-Divisor & Sound f32", "benchmarks/test_v72_msvc_and_verifier_soundness.py"),
        ("73/74 v73 Verified Narrow-Width SIMD & nytro.stdlib.byteops", "benchmarks/test_byteops_narrow_simd.py"),
        ("74/75 v74 Cross-Arch AVX2+NEON ML Stdlib, Hybrid Pool & TCB Gate", "benchmarks/test_v74_pr17_simd_ml_cuda.py"),
        ("75/82 v75 Verified `nytro.stdlib.stats` & `nytro.stdlib.audio`", "benchmarks/test_v75_stdlib_stats_audio.py"),
        ("76/82 v76 Runtime Hardening (Fork-Safe, Shared DSO, Flock, FFI Checker, AOT)", "benchmarks/test_v76_runtime_hardening_and_soundness.py"),
        ("77/82 v77 Dtypes (bf16/i16/u32/u64/bool), Soundness Fixes & CUDA Stream/CCE", "benchmarks/test_v77_dtypes_cuda_stream_interop.py"),
        ("78/82 v78 Cross-Ecosystem Stdlib Mega-Pack (audio v2, vision, serving)", "benchmarks/test_v78_ecosystem_stdlib_megapack.py"),
        ("79/86 v79 Verified FFT/rfft/irfft, Fused STFT/iSTFT & Log-Mel", "benchmarks/test_v79_fft_stft_logmel.py"),
        ("80/86 v80 GPU Warp Reductions (CUDA PTX 8.0 + Metal + C11 SIMD)", "benchmarks/test_v80_gpu_warp_reductions.py"),
        ("81/86 v81 Pillow-Exact Bicubic Resize & SIMD Adler-32/CRC-32 PNG", "benchmarks/test_v81_bicubic_and_simd_png.py"),
        ("82/86 v82 HW-Accelerated SHA-256 & SIMD XXH3-128 + Chained Prefix Hash", "benchmarks/test_v82_hw_hash_codecs.py"),
        ("83/86 v83 Verified Sort, Top-K/Top-P, Spec Budget & GPU Scan/Scatter-Min", "benchmarks/test_v83_sort_topp_gpu_scan.py"),
        ("84/86 v84 Verified PCM16 Decode, Kaldi FBank & FunASR LFR+CMVN", "benchmarks/test_v84_pcm16_and_kaldi_fbank.py"),
        ("85/86 v85 Verified Ryu Float/Int JSON Formatter & TITO Logprobs Renderer", "benchmarks/test_v85_json_num_format.py"),
        ("86/88 v86 Unsloth P1 CPU Wins (6-Format GGUF Enc/Dec, Whisper DTW, CCE Opts)", "benchmarks/test_v86_unsloth_gguf_dtw_cce.py"),
        ("87/88 v87 GPU Phase 1 GeneralStructuredPTX, Split-K LSE & Decoupled Lookback", "benchmarks/test_v87_gpu_phase1_general_ptx.py"),
        ("88/89 v88 GPU Phase 2 Triton Passes (AxisInfo 128-bit, GF(2), Membar)", "benchmarks/test_v88_gpu_phase2_triton_passes.py"),
        ("89/90 v89 GPU Phase 3 Verified Tensor Core (`mma.sync.m16n8k16` + 3-stage `cp.async`)", "benchmarks/test_v89_gpu_phase3_tensorcore.py"),
        ("90/91 v90 GPU Phase 3.5 `BK=64` NT GEMM, Fused ReLU/SiLU Epilogues & Verified Tensor Core FlashAttention-2", "benchmarks/test_v90_gpu_phase35_bk64_flashattn.py"),
        ("91/92 v91 GPU Phase 4 FA2 Backward+Autograd, Split-K GEMM, Hopper sm_90a PTX & AMD ROCm/HIP", "benchmarks/test_v91_gpu_phase4_bwd_splitk_hopper_rocm.py"),
        ("92/93 v92 GPU Phase 4.5 Ada sm_89 FP8 Tensor Core GEMM, Small-M Decode Split-K & 0-Spill FA2 GQA/F16 Backward", "benchmarks/test_v92_gpu_phase45_fp8_gqa_bwd_decode.py"),
        ("93/94 v93 Fused Multimodal Vision/Audio Ingress, AV Scan, out= Fast Paths & 32c Runtime Pool", "benchmarks/test_v93_multimodal_fusion_avscan_runtime.py"),
        ("94/95 v94 Vectorized Q12 Bilinear, Zero-Numba Ngram Lookup, KV Slot Gather & vLLM-Omni Contracts", "benchmarks/test_v94_vllm_omni_bilinear_ngram_contracts.py"),
        ("95/96 v95 Hardened PR #35 (Stream PCM16, BM25, Subset-Sum, HW-Popcnt Jaccard, Porter2) & P1 EXIF/Kaldi", "benchmarks/test_v95_pr35_text_bm25_jaccard_resample_and_p1.py"),
        ("Unicode supplementary text contract", "benchmarks/test_text_supplementary.py"),
        ("Opt-in host text-guard compiler safety", "benchmarks/test_text_guards.py"),
        ("96/97 v96 Hardened PR #41 (Mixed-Radix Whisper rfft400, FP8/INT8/KV/SpecDecode, Letterbox Grid & Compliance)", "benchmarks/test_v96_pr41_rfft400_serving_fp8_int8_compliance.py"),
        ("97/99 v97 Pre-Release vLLM-Omni Monte Carlo Edge-Case & Contract Simulation (G.711 audioop/A-law, GBR 0_1+rint)", "benchmarks/test_v97_vllm_omni_montecarlo_pre_release.py"),
        ("98/99 v98 GPU Production Hardening (Multi-GPU, Deterministic PTX, CUDAGraph, Soundness & vLLM-Omni Wave 2 GPU Ops)", "benchmarks/test_v98_gpu_production_hardening.py"),
        ("99/100 v99 Toolchain CAS, Repo Graph Audit, Incremental Affected, Agent Install & Bitemporal Ledger", "benchmarks/test_v99_graph_audit_cas_ledger.py"),
        ("100/101 v100 Verified Ultralytics Vision (LetterBox, RandomHSV, NMS, ProbIoU OBB) & Tracker (Hungarian, Kalman)", "benchmarks/test_v100_ultralytics_vision_nms_tracker.py"),
        ("101/101 v101 SDK ABI (PyList/PyTuple Unbox, Strided), Verifier (Bilinear, v*v, Shl, Reconciliation), @verified_module & Adaptive SSE Dispatch", "benchmarks/test_v101_sdk_abi_verifier_streaming.py"),
        ("v102 GPU P0: Zero-Copy kDLROCM + gfx950, Zero-`.local` PTX Audit, cuLaunchKernelEx + PDL (mock drivers)", "benchmarks/test_v102_gpu_p0_rocm_ptx_launch.py"),
        ("v103 P1: MXFP8/MXFP4 Bit Parity, Plugin Registry, Roofline Receipts, Fixed-Order TP Reduction", "benchmarks/test_v103_p1_mxfp_plugins_roofline_tp.py"),
        # Security hardening suites (SECURITY.md findings)
        ("sec1 HIGH-1 Constant-Time Hash Compare (timing attack)", "benchmarks/test_security_timing_attack.py"),
        ("sec2 MEDIUM-1 MCP Path-Traversal Blocked", "benchmarks/test_mcp_path_traversal_blocked.py"),
        ("sec3 MEDIUM-2 Float-Safety `ensures(finite)` Proof Gap", "benchmarks/test_v32_float_safety_proofs.py"),
        ("sec4 MEDIUM-4 Prometheus Label-Injection Blocked", "python/tests/test_prometheus_label_injection_blocked.py"),
        ("sec5 Verified Bundle Loader (PEP 740)", "benchmarks/test_verified_bundle.py"),
        ("teeth Permanent Gate-Teeth Regression Suite", "benchmarks/test_gate_teeth.py"),
    ]
    if not args.skip_benchmarks:
        suites.append(("49/49 Core 4 Verticals + Borrow Registry Benchmarks", "benchmarks/run_all.py"))

    for label, script in suites:
        dt = run_step(label, [py, str(ROOT / script)], env=env)
        results.append((label, dt))

    total_dt = time.perf_counter() - t_all
    print(f"\n{'=' * 78}")
    print(f"NYTRO CI SUMMARY — ALL {len(results)} STAGES PASSED IN {total_dt:.2f}s")
    print(f"{'=' * 78}")
    for label, dt in results:
        print(f"  [PASS] {label:<56} {dt:6.2f}s")


if __name__ == "__main__":
    main()
