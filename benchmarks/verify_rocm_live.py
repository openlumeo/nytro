#!/usr/bin/env python3
"""Live AMD check: zero-copy launches, HIP Graph replay, per-architecture kernels and the HSACO cache.

    python benchmarks/verify_rocm_live.py --out receipt.json

Needs PyTorch for ROCm. CDNA devices (`gfx90a`, `gfx94x`, `gfx950`) must use the MFMA GEMM kernel; RDNA
devices must use the portable one. Without a ROCm GPU the script says so and exits 0, or 1 with
`--require-gpu`. `--dry-run` runs the same code on CPU tensors with the `c` backend, to test the script itself.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict

HERE = Path(__file__).resolve().parent
for _p in (str(HERE), str(HERE.parent / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import nytro  # noqa: E402
from nytro import (  # noqa: E402
    MutSlice, MutSlice2D, Slice, Slice2D, bf16, cols, f32, i64, prange, requires, rows, sqrt, verified,
)

CDNA = ("gfx90a", "gfx940", "gfx941", "gfx942", "gfx950")


def _affine(x: Slice[f32], out: MutSlice[f32], a: f32, b: f32) -> i64:
    requires(len(x) >= 1 and len(out) == len(x))
    for i in prange(0, len(x)):
        out[i] = x[i] * a + b
    return len(x)


def _gemm(a: Slice2D[bf16], b: Slice2D[bf16], out: MutSlice2D[bf16]) -> i64:
    requires(rows(a) >= 1 and cols(a) >= 1 and rows(b) >= 1)
    requires(cols(b) == cols(a) and rows(out) == rows(a) and cols(out) == rows(b))
    for r in prange(0, rows(a)):
        for c in range(0, rows(b)):
            acc: f32 = f32(0.0)
            for k in range(0, cols(a)):
                acc += f32(a[r, k]) * f32(b[c, k])
            out[r, c] = bf16(acc)
    return rows(a)


def rmsnorm_2d_f32(x: Slice2D[f32], w: Slice[f32], out: MutSlice2D[f32], eps: f32) -> i64:
    requires(rows(x) >= 1 and cols(x) >= 1 and len(w) == cols(x))
    requires(rows(out) == rows(x) and cols(out) == cols(x) and eps > 0.0)
    for i in prange(0, rows(x)):
        ss: f32 = f32(0.0)
        for j in range(0, cols(x)):
            ss += x[i, j] * x[i, j]
        inv: f32 = f32(1.0) / sqrt(ss / f32(cols(x)) + eps)
        for j in range(0, cols(x)):
            out[i, j] = x[i, j] * inv * w[j]
    return rows(x)


def check_stream_and_graph(torch: Any, dev: str) -> Dict[str, Any]:
    """Launch on a non-default HIP stream, then replay two dependent launches from a HIP Graph."""
    gpu = dev == "cuda"  # PyTorch for ROCm keeps the name "cuda"
    fn = verified(_affine, backend="rocm" if gpu else "c")
    n = 1 << 20 if gpu else 1000
    x, mid, out = (torch.full((n,), v, dtype=torch.float32, device=dev) for v in (5.0, 0.0, 0.0))

    def chain() -> None:
        if gpu:
            nytro.rocm_set_stream(fn, int(torch.cuda.current_stream().cuda_stream))
        fn(x, mid, 2.0, 1.0)
        fn(mid, out, 3.0, 1.0)

    chain()
    assert bool((out == 34.0).all()), "dependent launches: wrong result"
    if not gpu:
        return {"graph_replays": 0}
    device_type = int(x.__dlpack_device__()[0])
    assert device_type == 10, f"expected a kDLROCM tensor, got DLPack device type {device_type}"
    stream = torch.cuda.Stream()
    before = nytro.rocm_info(fn)
    out.zero_()
    with torch.cuda.stream(stream):
        chain()
    stream.synchronize()
    info = nytro.rocm_info(fn)
    assert bool((out == 34.0).all())
    assert info["active_stream"] == int(stream.cuda_stream), info
    assert info["zero_copy_device_dispatches"] - before["zero_copy_device_dispatches"] == 2, info
    assert info["cpu_fallbacks"] == 0, info
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        chain()
    replays = 20
    for k in range(replays):
        x.fill_(5.0 + k)
        mid.zero_()
        out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert bool((out == (5.0 + k) * 6.0 + 4.0).all()), f"graph replay {k}: wrong result"
    return {"dlpack_device_type": device_type, "graph_replays": replays, **info}


def check_arch(torch: Any, dev: str) -> Dict[str, Any]:
    """GEMM and RMSNorm against the CPU kernels."""
    gpu = dev == "cuda"
    be = "rocm" if gpu else "c"
    gen = torch.Generator().manual_seed(0)
    gemm, gemm_c = verified(_gemm, backend=be), verified(_gemm, backend="c")
    # Small integers: every sum is exact in f32, so the order of additions cannot matter.
    for m, n, k in ((64, 64, 64), (257, 130, 96), (16, 16, 17), (1, 5, 3)):
        a, b = (torch.randint(-4, 5, s, generator=gen).to(torch.bfloat16) for s in ((m, k), (n, k)))
        want, got = torch.empty((m, n), dtype=torch.bfloat16), torch.empty((m, n), dtype=torch.bfloat16, device=dev)
        gemm_c(a, b, want)
        if gpu:
            nytro.rocm_set_stream(gemm, int(torch.cuda.current_stream().cuda_stream))
        gemm(a.to(dev), b.to(dev), got)
        assert torch.equal(got.cpu(), want), f"GEMM {m}x{n}x{k} differs from the CPU kernel"

    rms, rms_c = verified(rmsnorm_2d_f32, backend=be), verified(rmsnorm_2d_f32, backend="c")
    x, w = torch.randn((33, 1000), generator=gen), torch.randn(1000, generator=gen)
    want = torch.empty_like(x)
    rms_c(x, w, want, 1e-6)
    info = nytro.rocm_info(gemm) if gpu else {"gcn_arch": "", "mfma": False}
    arch = str(info["gcn_arch"]).split(":")[0]
    if gpu and not arch.startswith("gfx9"):
        # The reduction kernels are written for 64 lanes. RDNA must refuse device tensors and use the CPU kernel for host ones.
        try:
            rms(x.to(dev), w.to(dev), torch.empty_like(x, device=dev), 1e-6)
        except RuntimeError:
            pass
        else:
            raise AssertionError(f"{arch} ran a wave64 reduction")
        got = torch.empty_like(x)
        rms(x, w, got, 1e-6)
    else:
        got = torch.empty_like(x, device=dev)
        if gpu:
            nytro.rocm_set_stream(rms, int(torch.cuda.current_stream().cuda_stream))
        rms(x.to(dev), w.to(dev), got, 1e-6)
    assert torch.allclose(got.cpu(), want, rtol=1e-5, atol=1e-7), "RMSNorm differs from the CPU kernel"
    if gpu:
        assert arch, f"the HIP runtime did not report an architecture: {info}"
        assert info["mfma"] is (arch in CDNA), f"{arch}: mfma={info['mfma']}"
        assert info["cpu_fallbacks"] == 0, info
    return {"gcn_arch": info["gcn_arch"], "mfma": info["mfma"]}


def _child_load() -> Dict[str, Any]:
    """Load the HIP module in a fresh process and report where its code object came from."""
    import numpy as np

    fn = verified(_affine, backend="rocm")
    fn(np.ones(64, np.float32), np.zeros(64, np.float32), 2.0, 1.0)
    info = nytro.rocm_info(fn)
    return {k: info[k] for k in ("hsaco_source", "hiprtc_compiles", "hip_sha256", "gcn_arch", "last_error")}


def check_hsaco() -> Dict[str, Any]:
    """First run compiles, second loads from the cache, third from `NYTRO_ROCM_HSACO_DIR`."""
    with tempfile.TemporaryDirectory(prefix="nytro_rocm_") as td:
        cache, pre = Path(td, "cache"), Path(td, "prebuilt")
        pre.mkdir()

        def load(**env: str) -> Dict[str, Any]:
            full = {k: v for k, v in os.environ.items() if k != "NYTRO_ROCM_HSACO_DIR"}
            full.update(env, NYTRO_ROCM_CACHE_DIR=str(cache))
            p = subprocess.run([sys.executable, __file__, "--child-load"], env=full, capture_output=True, text=True, timeout=600)
            assert p.returncode == 0, p.stderr
            return json.loads(p.stdout.splitlines()[-1])

        seen = {"first": load(), "second": load()}
        (entry,) = cache.glob("*.hsaco")
        blob = entry.read_bytes()
        assert blob[:8] == b"NYHSACO1", "unexpected cache file"
        # A prebuilt file is the bare code object: no 24-byte cache header, no HIP version in its name.
        (pre / (entry.name.rsplit("-", 1)[0] + ".hsaco")).write_bytes(blob[24:])
        seen["prebuilt"] = load(NYTRO_ROCM_HSACO_DIR=str(pre))
    got = {k: (v["hsaco_source"], v["hiprtc_compiles"]) for k, v in seen.items()}
    assert got == {"first": ("hiprtc", 1), "second": ("cache", 0), "prebuilt": ("prebuilt", 0)}, seen
    return seen


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", help="path of the JSON receipt")
    ap.add_argument("--require-gpu", action="store_true", help="fail instead of skipping without a ROCm GPU")
    ap.add_argument("--dry-run", action="store_true", help="run on CPU tensors to test this script")
    ap.add_argument("--child-load", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.child_load:
        print(json.dumps(_child_load()))
        return 0
    try:
        import torch
    except ImportError:
        torch = None  # type: ignore[assignment]
    live = torch is not None and getattr(torch.version, "hip", None) is not None and torch.cuda.is_available()
    if torch is None or not (live or args.dry_run):
        print(f"SKIP: {'PyTorch is not installed' if torch is None else 'no AMD GPU is visible to a ROCm build of PyTorch'}; nothing was verified")
        return int(args.require_gpu)
    dev = "cpu" if args.dry_run else "cuda"
    receipt: Dict[str, Any] = {
        "schema": "nytro.verify_rocm_live.v1", "dry_run": args.dry_run, "nytro": nytro.__version__, "torch": torch.__version__,
        "gpu": None if args.dry_run else torch.cuda.get_device_name(), "hip": getattr(torch.version, "hip", None),
    }
    print("CPU dry run, no GPU was tested" if args.dry_run else f"{receipt['gpu']} | HIP {receipt['hip']}")
    receipt["stream_and_graph"] = check_stream_and_graph(torch, dev)
    print("[PASS] dependent launches" + ("" if args.dry_run else ": zero-copy on the active stream, HIP Graph replay"))
    receipt["arch"] = check_arch(torch, dev)
    print(f"[PASS] GEMM and RMSNorm match the CPU kernels: {receipt['arch']}")
    if not args.dry_run:
        receipt["hsaco"] = check_hsaco()
        print("[PASS] HSACO: compiled once, then cached, then prebuilt")
    if args.out:
        Path(args.out).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(f"receipt: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
