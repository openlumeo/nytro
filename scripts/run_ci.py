#!/usr/bin/env python3
"""Unified Local & CI Verification Gate for PyRattle (`v1.8.0`).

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
     `q4_0` / `q4_k` / `q6_k` Quantized LLM + Tiled Metal FA2 Backward, `pyrattle doctor`,
     Multi-Value `Tuple` Returns + Tier-1 Z3 SMT Escalation, `patch_huggingface`,
     Multi-Slot `pyrattle-serve` + `/metrics`, 2D/LLM CUDA PTX, and benchmark suites.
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
    cli = str(ROOT / "target" / "release" / "pyrattle")
    rt = str(ROOT / "target" / "release" / "libpyrattle_runtime.a")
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
    parser = argparse.ArgumentParser(description="Run full PyRattle CI verification pipeline")
    parser.add_argument("--skip-build", action="store_true", help="Skip cargo build and example rebuilds")
    parser.add_argument("--skip-benchmarks", action="store_true", help="Skip benchmarks/run_all.py")
    parser.add_argument("--python", default=sys.executable, help="Python interpreter for test suites")
    args = parser.parse_args()

    py = args.python
    raw_inc = sysconfig.get_path("include") or ""
    py_inc = raw_inc if os.path.isfile(os.path.join(raw_inc, "Python.h")) else ""
    env = os.environ.copy()
    if py_inc:
        env["PYRATTLE_PYTHON_INCLUDE"] = py_inc

    results: List[Tuple[str, float]] = []
    t_all = time.perf_counter()

    results.append(
        (
            "1/39 cargo test --workspace",
            run_step("1/39 Rust workspace unit & soundness tests", ["cargo", "test", "--workspace"], env=env),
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
        ("2/39 Foundational TCB & Completeness (32 attacks)", "benchmarks/test_tcb_completeness.py"),
        ("3/39 Live Developer Experience (`import pyrattle`)", "examples/live_user_demo.py"),
        ("4/39 Agent Loop (`pyrattle-mcp` + PEP 740)", "benchmarks/test_agent_loop.py"),
        ("5/39 v1 Frontier (DLPack, Arrow, AEgraph, VM, CAS)", "benchmarks/test_v1_frontier.py"),
        ("6/39 v2 Track 3 (GPU Metal/PTX/Lean 4 + 2D GEMM)", "benchmarks/test_v2_track3.py"),
        ("7/39 v3 Expressiveness (`f32`/`i32` + Helpers + Fuzz)", "benchmarks/test_v3_expressiveness.py"),
        ("8/39 v4 Native 2D Tensors + Bit-Exact L1/4x8 GEMM", "benchmarks/test_v4_tensor2d.py"),
        ("9/39 v5 Zero-rustc Release Wheel (1.9 MiB, `/tmp` venv)", "benchmarks/test_v5_release_wheel.py"),
        ("10/39 v6 C11 vs Rust Equivalence + Borrow Storm + GEMM", "benchmarks/test_v6_c11_backend.py"),
        ("11/39 v7 Verified Multi-Core `prange` + 217 GFLOP/s GEMM", "benchmarks/test_v7_parallel.py"),
        ("12/39 v8 Verified 3D FlashAttention + GELU + LogSoftmax", "benchmarks/test_v8_flash_attention.py"),
        ("13/39 v9 Tiled FlashAttention-2 + GQA + KV-Cache (141 GF)", "benchmarks/test_v9_flash_attention_v2.py"),
        ("14/39 v10 Live Apple Silicon Metal GPU (`--backend metal`)", "benchmarks/test_v10_metal_gpu.py"),
        ("15/39 v11 Verified Autograd Backward + torch.library", "benchmarks/test_v11_autograd_torch.py"),
        ("16/39 v12 Verified f16/i8/q4_0 LLM + Metal FA2 Backward", "benchmarks/test_v12_llm_f16_quant.py"),
        ("17/39 v13 Batched Metal LLaMA-3 q4_0 Inference & QLoRA", "benchmarks/test_v13_llama_qlora.py"),
        ("18/39 v14 Zero-Dep GGUF Loader & Llama-3 BPE", "benchmarks/test_v14_gguf_llama3.py"),
        ("19/39 v15 Production Hardening & 4-Way Diff Fuzzer", "benchmarks/test_v15_hardening_fuzz.py"),
        ("20/39 v16 Tiled q4_0 Prefill GEMM + q8_0 LM-Head", "benchmarks/test_v16_prefill_q8_qlora.py"),
        ("21/39 v17 Live PyTorch 2.x torch.compile + gradcheck", "benchmarks/test_v17_pytorch_live.py"),
        ("22/39 v18 Drop-In pyrattle.torch_nn + Auto-Hybrid", "benchmarks/test_v18_torch_nn.py"),
        ("23/39 v19 Live Z3 SMT Closure + Dynamic libcuda PTX", "benchmarks/test_v19_smt_cuda.py"),
        ("24/39 v20 Native Q4_K/Q6_K + Qwen2.5 + pyrattle serve", "benchmarks/test_v20_q4k_qwen_serve.py"),
        ("25/39 v21 Standalone pyrattle.llm + Fused q4_k GEMM", "benchmarks/test_v21_standalone_qwen25.py"),
        ("26/39 v22 Verified Lossless Speculative Decoding", "benchmarks/test_v22_speculative_decode.py"),
        ("27/39 v23 Verified while + decreases (LZ4 & Order-Book)", "benchmarks/test_v23_while_termination.py"),
        ("28/39 v24 pyrattle doctor, Portable Build & Hygiene", "benchmarks/test_v24_doctor_and_packaging.py"),
        ("29/39 v25 Multi-Value Tuple Returns & Tier-1 Z3 SMT", "benchmarks/test_v25_tuples_smt_escalation.py"),
        ("30/39 v26 patch_huggingface, Multi-Slot Serve & CUDA 2D", "benchmarks/test_v26_hf_serve_cuda2d.py"),
        ("31/39 v27 Security & Soundness Hardening Red-Team", "benchmarks/test_v27_security_hardening.py"),
        ("32/39 v28 PyPI sdist, diff-proofs & GitHub CI Audit", "benchmarks/test_v28_github_pypi_ci.py"),
        ("33/39 v29 Z3 Counterexamples, Carets & `pyrattle fix`", "benchmarks/test_v29_z3_counterexamples_fix.py"),
        ("34/39 v30 Zero-Copy Arrow/Polars/DuckDB `@verified_udf`", "benchmarks/test_v30_arrow_udf.py"),
        ("35/39 v31 LocalArray, Bit-Ops, CRC-32/JSON/DEFLATE/Protobuf", "benchmarks/test_v31_localarray_codecs.py"),
        ("36/39 v32 `finite(x)` RULE FP_FINITE & `pyrattle.stdlib`", "benchmarks/test_v32_finite_and_stdlib.py"),
        ("37/39 v33 Built-in `pyrattle lsp` & VS Code Extension", "benchmarks/test_v33_lsp_server.py"),
        ("38/39 v34 `@verified_struct` & Chunked/Live Data Integration", "benchmarks/test_v34_structs_and_live_data.py"),
    ]
    if not args.skip_benchmarks:
        suites.append(("39/39 Core 4 Verticals + Borrow Registry Benchmarks", "benchmarks/run_all.py"))

    for label, script in suites:
        dt = run_step(label, [py, str(ROOT / script)], env=env)
        results.append((label, dt))

    total_dt = time.perf_counter() - t_all
    print(f"\n{'=' * 78}")
    print(f"PYRATTLE CI SUMMARY — ALL {len(results)} STAGES PASSED IN {total_dt:.2f}s")
    print(f"{'=' * 78}")
    for label, dt in results:
        print(f"  [PASS] {label:<56} {dt:6.2f}s")


if __name__ == "__main__":
    main()
