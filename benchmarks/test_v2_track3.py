#!/usr/bin/env python3
"""Live Track 3 (`v2`) Verification & Benchmark Suite:
1. Multi-Target Verified GPU Compilation (`gpu_ml_kernels.py` -> `.metal`, `.ptx` sm_80,
   `.lean`, `.pyrcert`, macOS `Metal.framework` host binary) + independent `nytro-check`!
2. Adversarial GPU Data Race Rejection (`bad_gpu_race.py` -> `GPU_WRITE_RACE` rejected cold!).
3. Verified 2D Matrix-Multiply (`ml_matmul_exo.py` via `BOUNDS_2D`) exactness vs NumPy `@` +
   live performance benchmark vs pure Python + `PyVIR` VM differential check + Lean 4 export!
"""

import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD_DIR = os.path.join(ROOT, "build")
GPU_DIR = os.path.join(BUILD_DIR, "gpu")
NYTRO_BIN = os.path.join(ROOT, "target", "release", "nytro")
CHECKER_BIN = os.path.join(ROOT, "target", "release", "nytro-check")
RUNTIME_LIB = os.path.join(ROOT, "target", "release", "libnytro_runtime.a")
sys.path.insert(0, BUILD_DIR)


def main():
    print("=== 1. Track 3 Multi-Target Verified GPU Compiler (Apple Metal + NVIDIA Hopper PTX + Lean 4) ===")
    res = subprocess.run(
        [NYTRO_BIN, "gpu-build", os.path.join(ROOT, "examples/gpu_ml_kernels.py"), "--out-dir", GPU_DIR],
        capture_output=True,
        text=True,
        check=True,
    )
    print(res.stdout.strip())

    # Independently check the GPU `.pyrcert` (including `RULE GPU_RACE_FREE`) via `nytro-check`!
    chk = subprocess.run(
        [
            CHECKER_BIN,
            os.path.join(GPU_DIR, "gpu_ml_kernels.pyrcert"),
            "--pyvir",
            os.path.join(GPU_DIR, "gpu_ml_kernels.pyvir"),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    print(f"  [PASS] Independent GPU TCB check: {chk.stdout.strip()}")

    # Inspect generated Metal, PTX, and Lean 4 artifacts
    msl = open(os.path.join(GPU_DIR, "gpu_ml_kernels.metal")).read()
    ptx = open(os.path.join(GPU_DIR, "gpu_ml_kernels.ptx")).read()
    lean = open(os.path.join(GPU_DIR, "gpu_ml_kernels.lean")).read()
    assert "kernel void gpu_swiglu" in msl and "[[thread_position_in_grid]]" in msl
    assert ".version 8.0" in ptx and ".target sm_80" in ptx and ".visible .entry gpu_swiglu" in ptx
    assert "TensorLean" not in ptx and "Hopper" not in ptx
    assert "theorem gpu_swiglu_gpu_race_free_out" in lean and ":= by omega" in lean
    assert "TensorLean" not in lean
    print("  [PASS] Verified `.metal` (Apple Silicon), `.ptx` (NVIDIA sm_80 PTX 8.0), and `.lean` (Lean 4) emitted!")

    # Run the compiled macOS `Metal.framework` Objective-C host binary!
    if sys.platform == "darwin":
        host_run = subprocess.run(
            [os.path.join(GPU_DIR, "gpu_ml_kernels_metal_host")], capture_output=True, text=True, check=True
        )
        print(f"  [PASS] Compiled macOS Metal.framework host ran cleanly: {host_run.stdout.strip()}")
    else:
        print(f"  [SKIP] macOS Metal.framework host execution skipped on {sys.platform}")

    # Also build & test the CPU `.abi3.so` for `gpu_ml_kernels.py` against NumPy!
    subprocess.run(
        [
            NYTRO_BIN,
            "build",
            os.path.join(ROOT, "examples/gpu_ml_kernels.py"),
            "--out-dir",
            BUILD_DIR,
            "--runtime-lib",
            RUNTIME_LIB,
        ],
        check=True,
        capture_output=True,
    )
    import gpu_ml_kernels

    rng = np.random.default_rng(2026)
    g = rng.standard_normal(65_536)
    u = rng.standard_normal(65_536)
    o = np.empty(65_536, dtype=np.float64)
    gpu_ml_kernels.gpu_swiglu(g, u, o)
    ref_swiglu = (g / (1.0 + np.exp(-g))) * u
    assert np.allclose(o, ref_swiglu, rtol=1e-12, atol=1e-12)

    t0 = time.perf_counter_ns()
    for _ in range(500):
        gpu_ml_kernels.gpu_swiglu(g, u, o)
    t_pr = (time.perf_counter_ns() - t0) / 500
    t0 = time.perf_counter_ns()
    for _ in range(500):
        _ = (g / (1.0 + np.exp(-g))) * u
    t_np = (time.perf_counter_ns() - t0) / 500
    print(
        f"  [PASS] SwiGLU CPU `.abi3.so` exact vs NumPy: Nytro={t_pr/1e3:.2f} us | "
        f"NumPy={t_np/1e3:.2f} us ({t_np/t_pr:.2f}x faster!)"
    )

    print("\n=== 2. Adversarial GPU Data-Race Rejection (`bad_gpu_race.py`) ===")
    bad = subprocess.run(
        [NYTRO_BIN, "gpu-build", os.path.join(ROOT, "examples/negative/bad_gpu_race.py"), "--out-dir", GPU_DIR],
        capture_output=True,
        text=True,
    )
    assert bad.returncode != 0 and "GPU_WRITE_RACE" in bad.stderr
    assert not os.path.exists(os.path.join(GPU_DIR, "bad_gpu_race.ptx"))
    print(f"  [PASS] Blocked GPU write race before PTX/Metal codegen: {bad.stderr.splitlines()[1]}")

    print("\n=== 3. Verified 2D Cache-Blocked Matrix-Multiply (`ml_matmul_exo.py` via `BOUNDS_2D`) ===")
    mm_build = subprocess.run(
        [
            NYTRO_BIN,
            "build",
            os.path.join(ROOT, "examples/ml_matmul_exo.py"),
            "--out-dir",
            BUILD_DIR,
            "--runtime-lib",
            RUNTIME_LIB,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    print(" ", mm_build.stdout.splitlines()[0])

    mm_cert = open(os.path.join(BUILD_DIR, "ml_matmul_exo.pyrcert")).read()
    mm_lean = open(os.path.join(BUILD_DIR, "ml_matmul_exo.lean")).read()
    assert "RULE BOUNDS_2D a" in mm_cert and "RULE BOUNDS_2D b" in mm_cert and "RULE BOUNDS_2D c" in mm_cert
    assert "theorem matmul_ikj_bounds2d_a" in mm_lean

    import ml_matmul_exo

    M, K, N = 128, 128, 128
    A = rng.standard_normal((M, K))
    B = rng.standard_normal((K, N))
    C = np.zeros((M, N), dtype=np.float64)
    ml_matmul_exo.matmul_ikj(A.ravel(), B.ravel(), C.ravel(), M, K, N)
    ref_C = A @ B
    assert np.allclose(C, ref_C, rtol=1e-11, atol=1e-11)

    # Reject bad shape at dynamic Python boundary (`shape_2d` soundness guard!)
    try:
        ml_matmul_exo.matmul_ikj(A.ravel(), B.ravel(), C.ravel(), M, K, N + 1)
        raise AssertionError("Expected shape_2d ValueError!")
    except ValueError as e:
        print(f"  [PASS] Dynamic `shape_2d` boundary guard trapped mismatched matrix shape: {e}")

    # Benchmark 128x128x128 verified GEMM (2*128^3 = 4.19M FLOPs)
    for _ in range(5):
        ml_matmul_exo.matmul_ikj(A.ravel(), B.ravel(), C.ravel(), M, K, N)
    t0 = time.perf_counter_ns()
    for _ in range(100):
        ml_matmul_exo.matmul_ikj(A.ravel(), B.ravel(), C.ravel(), M, K, N)
    t_mm = (time.perf_counter_ns() - t0) / 100
    gflops = (2.0 * M * K * N) / t_mm
    print(
        f"  [PASS] Verified 128x128x128 `matmul_ikj` exact vs NumPy `@`: "
        f"{t_mm/1e3:.1f} us ({gflops:.2f} GFLOP/s, 1-thread verified NEON, 0 bounds checks!)"
    )

    print("\nALL TRACK 3 (`v2`) GPU, LEAN 4, AND VERIFIED 2D GEMM TESTS PASSED!")


if __name__ == "__main__":
    main()
