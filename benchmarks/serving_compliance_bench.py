"""Reproducible serving compliance & host-path benchmark harness.

Validates backend properties commonly required by LLM/VLM serving engines:
  1. Batch invariance (`B=1` vs `B=32` -> bitwise `max_abs_diff == 0.0`).
  2. `torch.compile(fullgraph=True)` compliance on a real Nytro kernel registered via
     `@torch.library.custom_op` + `register_fake` (0 graph breaks when `torch` is installed).
  3. Hardware & NVIDIA MIG slice topology inspection (dynamic SM/VRAM awareness).
  4. Paired CPU host serving microbenchmarks with fixed seed and JSON receipt.

Usage:
    python benchmarks/serving_compliance_bench.py --out serving_compliance_receipt.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import time
from typing import Any

import numpy as np

from nytro.stdlib import ml, serving, stats


_NYTRO_BENCH_SOFTMAX_OP: Any = None


def _median_us(fn, warmup: int = 5, iters: int = 30) -> float:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        fn()
        samples.append((time.perf_counter_ns() - t0) / 1000.0)
    samples.sort()
    return samples[len(samples) // 2]


def detect_gpu_and_mig() -> dict[str, Any]:
    """Inspect CUDA/MIG topology via `nvidia-smi` when available (non-fatal)."""
    nvsmi = shutil.which("nvidia-smi")
    if not nvsmi:
        return {"nvidia_smi": False, "gpus": [], "mig_enabled": False}
    try:
        out = subprocess.check_output([nvsmi, "-L"], text=True, timeout=5)
        lines = [line.strip() for line in out.splitlines() if line.strip()]
        mig_lines = [line for line in lines if "MIG" in line]
        return {
            "nvidia_smi": True,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "gpus": lines,
            "mig_enabled": bool(mig_lines),
            "mig_instances": mig_lines,
        }
    except Exception as exc:
        return {"nvidia_smi": True, "error": f"{type(exc).__name__}: {exc}"}


def check_batch_invariance(seed: int = 20261230) -> dict[str, Any]:
    """Verify row 0 produces bitwise-identical output at B=1 vs B=32."""
    rng = np.random.default_rng(seed)
    row = rng.standard_normal((1, 1024), dtype=np.float32)
    b1 = np.ascontiguousarray(row)
    b32 = np.ascontiguousarray(np.vstack([row, rng.standard_normal((31, 1024), dtype=np.float32)]))

    out1 = ml.row_softmax_2d_f32(b1)
    out32 = ml.row_softmax_2d_f32(b32)
    diff_softmax = float(np.max(np.abs(out1[0] - out32[0])))

    g1 = np.empty_like(b1)
    g32 = np.empty_like(b32)
    ml.gelu_f32(b1.ravel(), out=g1.ravel())
    ml.gelu_f32(b32.ravel(), out=g32.ravel())
    diff_gelu = float(np.max(np.abs(g1[0] - g32[0])))

    q1, s1 = serving.fp8_e4m3fn_quant_f32(b1)
    q32, s32 = serving.fp8_e4m3fn_quant_f32(b32)
    fp8_exact = bool(np.array_equal(q1[0], q32[0]) and float(s1[0]) == float(s32[0]))

    iq1, is1 = serving.int8_per_token_quant_f32(b1)
    iq32, is32 = serving.int8_per_token_quant_f32(b32)
    int8_exact = bool(np.array_equal(iq1[0], iq32[0]) and float(is1[0]) == float(is32[0]))

    return {
        "row_softmax_2d_f32": {"b1_vs_b32_max_abs_diff": diff_softmax, "bitwise_exact": diff_softmax == 0.0},
        "gelu_f32": {"b1_vs_b32_max_abs_diff": diff_gelu, "bitwise_exact": diff_gelu == 0.0},
        "fp8_e4m3fn_quant_f32": {"bitwise_exact": fp8_exact},
        "int8_per_token_quant_f32": {"bitwise_exact": int8_exact},
    }


def _get_nytro_bench_softmax_op(torch: Any) -> Any:
    global _NYTRO_BENCH_SOFTMAX_OP
    if _NYTRO_BENCH_SOFTMAX_OP is not None:
        return _NYTRO_BENCH_SOFTMAX_OP
    softmax_k = ml.get_row_softmax_2d_f32()

    # Explicit schema: PyTorch cannot infer one from the `Any` hints below.
    @torch.library.custom_op(
        "nytro_bench::row_softmax_f32", mutates_args=(), schema="(Tensor t) -> Tensor"
    )
    def _nytro_row_softmax(t: Any) -> Any:
        arr = np.ascontiguousarray(t.detach().cpu().numpy(), dtype=np.float32)
        out = np.empty_like(arr)
        softmax_k(arr, out)
        return torch.from_numpy(out).to(device=t.device, dtype=t.dtype)

    @_nytro_row_softmax.register_fake
    def _(t: Any) -> Any:
        return torch.empty(t.shape, dtype=t.dtype, device=t.device)  # the kernel output is always contiguous

    _NYTRO_BENCH_SOFTMAX_OP = _nytro_row_softmax
    return _NYTRO_BENCH_SOFTMAX_OP


def check_torch_compile() -> dict[str, Any]:
    """Verify zero Dynamo graph breaks compiling a real Nytro custom_op under `torch.compile(fullgraph=True)`."""
    try:
        import torch
    except ImportError:
        return {"available": False, "reason": "torch not installed"}

    if not hasattr(torch.library, "custom_op"):
        return {
            "available": True,
            "torch_version": torch.__version__,
            "fullgraph_ok": False,
            "reason": "torch.library.custom_op requires PyTorch >= 2.4",
        }

    try:
        nytro_op = _get_nytro_bench_softmax_op(torch)
        torch.manual_seed(20261230)
        x = torch.randn(32, 256, dtype=torch.float32)

        def fn(t: Any) -> Any:
            return nytro_op(t)

        compiled = torch.compile(fn, fullgraph=True)
        out = compiled(x)
        eager = fn(x)
        ref = torch.softmax(x, dim=-1)
        exact_vs_eager = float((out - eager).abs().max().item()) == 0.0
        parity_vs_torch = bool(torch.allclose(out, ref, rtol=1e-4, atol=1e-5))
        ok = exact_vs_eager and parity_vs_torch
        return {
            "available": True,
            "op": "nytro_bench::row_softmax_f32",
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "exact_vs_eager": exact_vs_eager,
            "parity_vs_torch": parity_vs_torch,
            "fullgraph_ok": ok,
            "graph_breaks": 0 if ok else -1,
        }
    except Exception as exc:
        return {
            "available": True,
            "op": "nytro_bench::row_softmax_f32",
            "torch_version": torch.__version__,
            "fullgraph_ok": False,
            "error": f"{type(exc).__name__}: {exc}",
        }


def run_host_serving_suite(seed: int = 20261230) -> dict[str, Any]:
    """Paired CPU host serving checks (excludes PCIe transfer noise)."""
    rng = np.random.default_rng(seed)
    res: dict[str, Any] = {}

    t_buf = rng.integers(0, 100000, size=65536, dtype=np.int64)
    a_buf = rng.integers(0, 2, size=65536, dtype=np.uint8)
    ny_us = _median_us(lambda: serving.check_interleaved_av_u8(t_buf, a_buf))
    np_us = _median_us(
        lambda: (
            int(t_buf[a_buf == 0].min()),
            int(t_buf[a_buf == 0].max()),
            int(t_buf[a_buf == 1].min()),
            int(t_buf[a_buf == 1].max()),
        )
    )
    res["check_interleaved_av_u8_65k"] = {
        "nytro_us": round(ny_us, 2),
        "numpy_us": round(np_us, 2),
        "speedup": round(np_us / ny_us, 2) if ny_us > 0 else 0.0,
    }

    x = rng.standard_normal(1_048_576, dtype=np.float32)
    out = np.empty_like(x)
    ny_g = _median_us(lambda: ml.gelu_f32(x, out=out), warmup=3, iters=20)
    c = np.float32(np.sqrt(2.0 / np.pi))
    np_g = _median_us(
        lambda: np.float32(0.5) * x * (np.float32(1.0) + np.tanh(c * (x + np.float32(0.044715) * x * x * x))),
        warmup=3,
        iters=20,
    )
    res["gelu_f32_1m_out"] = {
        "nytro_us": round(ny_g, 2),
        "numpy_us": round(np_g, 2),
        "speedup": round(np_g / ny_g, 2) if ny_g > 0 else 0.0,
    }

    fx = rng.standard_normal(500_000).astype(np.float64)
    ny_f = _median_us(lambda: stats.get_finite_count_f64()(fx), warmup=3, iters=20)
    np_f = _median_us(lambda: bool(np.isfinite(fx).all()), warmup=3, iters=20)
    res["all_finite_f64_500k"] = {
        "nytro_us": round(ny_f, 2),
        "numpy_us": round(np_f, 2),
        "speedup": round(np_f / ny_f, 2) if ny_f > 0 else 0.0,
    }

    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="", help="Optional path to write JSON receipt.")
    ap.add_argument("--seed", type=int, default=20261230)
    args = ap.parse_args()

    receipt = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "nytro_num_threads": os.environ.get("NYTRO_NUM_THREADS", "default"),
        "seed": args.seed,
        "gpu_mig": detect_gpu_and_mig(),
        "batch_invariance": check_batch_invariance(args.seed),
        "torch_compile": check_torch_compile(),
        "host_serving_suite": run_host_serving_suite(args.seed),
    }

    print(json.dumps(receipt, indent=2))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(receipt, f, indent=2)


if __name__ == "__main__":
    main()
