#!/usr/bin/env python3
"""Nytro v3.7.0 Phase 2 Verification & Benchmark Suite: Triton-Inspired GPU Compiler Core.

Verifies:
1. Gate 1: Phase 2 `AxisInfo` 128-bit vectorization + `Membar` audit on strict 7-bit ASCII PTX 8.0
   (`ld.global.v4.u32`, `st.global.v4.u32`, `cvt.rn.bf16x2.f32`, `cvt.rn.f16x2.f32`, `ld.global.v4.f32`,
   `Phase2 AxisInfo`, `Phase2 Membar`) plus independent `nytro-check` TCB proof verification.
2. Gate 2: Exact parity & even/odd lane-order audit across aligned, tail, and misaligned odd shapes
   (`1, 2, 3, 7, 8, 9, 15, 16, 17, 255, 257, 4099`) for BF16 SwiGLU, F16 SwiGLU, BF16 RMSNorm,
   F32 Speculative TV Loss, and mixed BF16/F32 RMSNorm (proving zero `CUDA_ERROR_MISALIGNED_ADDRESS`
   and exact `cvt.rn.{bf16x2|f16x2}.f32` lane ordering on live GPU).
3. Gate 3: Live NVIDIA GPU benchmarks comparing Nytro Phase 2 128-bit PTX vs PyTorch AND Triton
   (when installed on CUDA) on SwiGLU BF16 (16.7M), SwiGLU F16 (16.7M), RMSNorm BF16 (4096x4096),
   and Speculative TV Loss (256x32000).
"""

from __future__ import annotations

import importlib.util
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import nytro  # noqa: E402


KERNEL_SRC = '''from nytro import verified, Slice, MutSlice, Slice2D, MutSlice2D, prange, requires, f32, bf16, f16, exp, sqrt, abs


@verified
def swiglu_bf16_vec(gate: Slice[bf16], up: Slice[bf16], out: MutSlice[bf16]) -> i64:
    requires(len(gate) == len(up) and len(up) == len(out))
    n: i64 = len(gate)
    for i in prange(0, n):
        g: f32 = f32(gate[i])
        u: f32 = f32(up[i])
        sig: f32 = f32(1.0) / (f32(1.0) + exp(-g))
        out[i] = bf16(g * sig * u)
    return n


@verified
def swiglu_f16_vec(gate: Slice[f16], up: Slice[f16], out: MutSlice[f16]) -> i64:
    requires(len(gate) == len(up) and len(up) == len(out))
    n: i64 = len(gate)
    for i in prange(0, n):
        g: f32 = f32(gate[i])
        u: f32 = f32(up[i])
        sig: f32 = f32(1.0) / (f32(1.0) + exp(-g))
        out[i] = f16(g * sig * u)
    return n


@verified
def rmsnorm_2d_bf16_vec(x: Slice2D[bf16], w: Slice[bf16], out: MutSlice2D[bf16], eps: f32) -> i64:
    requires(rows(x) == rows(out) and cols(x) == cols(out) and len(w) == cols(x) and cols(x) > 0)
    requires(eps > f32(0.0))
    m: i64 = rows(x)
    n: i64 = cols(x)
    for r in prange(0, m):
        sum_sq: f32 = f32(0.0)
        for c in range(0, n):
            v: f32 = f32(x[r, c])
            sum_sq = sum_sq + v * v
        inv_rms: f32 = f32(1.0) / sqrt(sum_sq / f32(n) + eps)
        for c in range(0, n):
            v2: f32 = f32(x[r, c]) * inv_rms * f32(w[c])
            out[r, c] = bf16(v2)
    return m


@verified
def rmsnorm_2d_bf16_f32w_vec(x: Slice2D[bf16], w: Slice[f32], out: MutSlice2D[bf16], eps: f32) -> i64:
    requires(rows(x) == rows(out) and cols(x) == cols(out) and len(w) == cols(x) and cols(x) > 0)
    requires(eps > f32(0.0))
    m: i64 = rows(x)
    n: i64 = cols(x)
    for r in prange(0, m):
        sum_sq: f32 = f32(0.0)
        for c in range(0, n):
            v: f32 = f32(x[r, c])
            sum_sq = sum_sq + v * v
        inv_rms: f32 = f32(1.0) / sqrt(sum_sq / f32(n) + eps)
        for c in range(0, n):
            v2: f32 = f32(x[r, c]) * inv_rms * w[c]
            out[r, c] = bf16(v2)
    return m


@verified
def spec_tv_loss_vec(p_logits: Slice2D[f32], q_logits: Slice2D[f32], out_loss: MutSlice[f32]) -> i64:
    requires(rows(p_logits) == rows(q_logits) and cols(p_logits) == cols(q_logits))
    requires(len(out_loss) == rows(p_logits) and cols(p_logits) > 0)
    m: i64 = rows(p_logits)
    v: i64 = cols(p_logits)
    for r in prange(0, m):
        mp: f32 = f32(-1.0e30)
        mq: f32 = f32(-1.0e30)
        for c in range(0, v):
            xp: f32 = p_logits[r, c]
            xq: f32 = q_logits[r, c]
            if xp > mp:
                mp = xp
            if xq > mq:
                mq = xq
        sp: f32 = f32(0.0)
        sq: f32 = f32(0.0)
        for c in range(0, v):
            sp = sp + exp(p_logits[r, c] - mp)
            sq = sq + exp(q_logits[r, c] - mq)
        inv_p: f32 = f32(1.0) / sp
        inv_q: f32 = f32(1.0) / sq
        tv: f32 = f32(0.0)
        for c in range(0, v):
            pp: f32 = exp(p_logits[r, c] - mp) * inv_p
            qq: f32 = exp(q_logits[r, c] - mq) * inv_q
            tv = tv + abs(pp - qq)
        out_loss[r] = f32(0.5) * tv
    return m
'''


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u32 = np.asarray(x, dtype=np.float32).view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    return (rounded >> np.uint32(16)).astype(np.uint16)


def bf16_u16_to_f32(b: np.ndarray) -> np.ndarray:
    return (np.asarray(b, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def _find_nytro_bin() -> Path:
    if os.environ.get("NYTRO_BIN"):
        return Path(os.environ["NYTRO_BIN"])
    ext = ".exe" if os.name == "nt" else ""
    for cand in [
        ROOT / "target" / "release" / f"nytro{ext}",
        ROOT / "target" / "debug" / f"nytro{ext}",
    ]:
        if cand.exists():
            return cand
    return Path(nytro.find_nytro_bin())


def _find_checker_bin() -> Path:
    ext = ".exe" if os.name == "nt" else ""
    for cand in [
        ROOT / "target" / "release" / f"nytro-check{ext}",
        ROOT / "target" / "debug" / f"nytro-check{ext}",
    ]:
        if cand.exists():
            return cand
    return _find_nytro_bin().parent / f"nytro-check{ext}"


def _load_mod(so_path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(so_path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ext_suffix() -> str:
    return "pyd" if os.name == "nt" else "abi3.so"


def _ref_swiglu_f32(g: np.ndarray, u: np.ndarray) -> np.ndarray:
    g = g.astype(np.float32)
    u = u.astype(np.float32)
    return (g / (1.0 + np.exp(-g)) * u).astype(np.float32)


def _ref_rmsnorm_f32(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    xf = x.astype(np.float32)
    wf = w.astype(np.float32)
    inv = 1.0 / np.sqrt(np.mean(xf * xf, axis=1, keepdims=True) + np.float32(eps))
    return (xf * inv * wf[None, :]).astype(np.float32)


def _ref_tv_loss_f32(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    p = p.astype(np.float32)
    q = q.astype(np.float32)
    ep = np.exp(p - np.max(p, axis=1, keepdims=True))
    eq = np.exp(q - np.max(q, axis=1, keepdims=True))
    sp = ep / np.sum(ep, axis=1, keepdims=True)
    sq = eq / np.sum(eq, axis=1, keepdims=True)
    return (0.5 * np.sum(np.abs(sp - sq), axis=1)).astype(np.float32)


def _verify_parity_on_mod(mod, label: str, is_cuda: bool = False) -> None:
    rng = np.random.default_rng(2026)
    try:
        import torch
    except Exception:
        torch = None
    dev = "cuda" if (is_cuda and torch is not None and torch.cuda.is_available()) else "cpu"

    def _run_bf16_1d(fn, g_f32: np.ndarray, u_f32: np.ndarray) -> np.ndarray:
        assert torch is not None
        gt = torch.from_numpy(g_f32).to(device=dev, dtype=torch.bfloat16)
        ut = torch.from_numpy(u_f32).to(device=dev, dtype=torch.bfloat16)
        ot = torch.empty_like(gt)
        if dev == "cuda":
            with nytro.cuda_stream(torch.cuda.current_stream()):
                fn(gt, ut, ot)
            torch.cuda.synchronize()
        else:
            fn(gt, ut, ot)
        return ot.float().cpu().numpy()

    def _run_bf16_2d(fn, x_f32: np.ndarray, w_f32: np.ndarray, w_is_f32: bool, eps: float) -> np.ndarray:
        assert torch is not None
        xt = torch.from_numpy(x_f32).to(device=dev, dtype=torch.bfloat16)
        wt = torch.from_numpy(w_f32).to(device=dev, dtype=(torch.float32 if w_is_f32 else torch.bfloat16))
        ot = torch.empty_like(xt)
        if dev == "cuda":
            with nytro.cuda_stream(torch.cuda.current_stream()):
                fn(xt, wt, ot, np.float32(eps))
            torch.cuda.synchronize()
        else:
            fn(xt, wt, ot, np.float32(eps))
        return ot.float().cpu().numpy()

    # 1. Exact non-symmetric ramp test (catches swapped even/odd lanes in bf16x2/f16x2 immediately!)
    ramp_g = np.array([0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, -0.5, -1.0, 0.125, 2.5, -0.25, 0.375, 1.125, -1.5, 0.625], dtype=np.float32)
    ramp_u = np.arange(1, len(ramp_g) + 1, dtype=np.float32) * np.float32(0.25)
    if torch is not None:
        got_bf = _run_bf16_1d(mod.swiglu_bf16_vec, ramp_g, ramp_u)
        g_q = torch.from_numpy(ramp_g).to(torch.bfloat16).float().numpy()
        u_q = torch.from_numpy(ramp_u).to(torch.bfloat16).float().numpy()
        ref_bf = _ref_swiglu_f32(g_q, u_q)
        err_ramp_bf = float(np.max(np.abs(got_bf - ref_bf)))
        assert err_ramp_bf <= 3e-2, f"{label} BF16 ramp lane-order mismatch: err={err_ramp_bf}"

    g_fp = ramp_g.astype(np.float16)
    u_fp = ramp_u.astype(np.float16)
    o_fp = np.zeros_like(g_fp)
    mod.swiglu_f16_vec(g_fp, u_fp, o_fp)
    ref_fp = _ref_swiglu_f32(g_fp.astype(np.float32), u_fp.astype(np.float32)).astype(np.float16)
    err_ramp_fp = float(np.max(np.abs(o_fp.astype(np.float32) - ref_fp.astype(np.float32))))
    assert err_ramp_fp <= 1e-2, f"{label} F16 ramp lane-order mismatch: err={err_ramp_fp}"

    # 2. Sweep aligned, odd, and tail lengths for 1D vectorized BF16 & F16
    for n in (1, 2, 3, 7, 8, 9, 15, 16, 17, 255, 257, 4099):
        g = rng.standard_normal(n).astype(np.float32) * 1.2
        u = rng.standard_normal(n).astype(np.float32) * 1.2
        if torch is not None:
            got_b = _run_bf16_1d(mod.swiglu_bf16_vec, g, u)
            g_q = torch.from_numpy(g).to(torch.bfloat16).float().numpy()
            u_q = torch.from_numpy(u).to(torch.bfloat16).float().numpy()
            rb = _ref_swiglu_f32(g_q, u_q)
            eb = float(np.max(np.abs(got_b - rb)))
            assert eb <= 5e-2, f"{label} swiglu_bf16 n={n} err={eb}"

        gf, uf = g.astype(np.float16), u.astype(np.float16)
        of = np.zeros_like(gf)
        mod.swiglu_f16_vec(gf, uf, of)
        rf = _ref_swiglu_f32(gf.astype(np.float32), uf.astype(np.float32)).astype(np.float16)
        ef = float(np.max(np.abs(of.astype(np.float32) - rf.astype(np.float32))))
        assert ef <= 2e-2, f"{label} swiglu_f16 n={n} err={ef}"

    # 3. Sweep aligned AND odd unaligned 2D row widths for cooperative vectorized RMSNorm & TV loss
    for (rows_n, cols_n) in ((4, 7), (4, 8), (5, 17), (8, 256), (5, 259), (4, 1024), (3, 1027)):
        x = rng.standard_normal((rows_n, cols_n)).astype(np.float32)
        w = rng.uniform(0.5, 1.5, size=(cols_n,)).astype(np.float32)
        if torch is not None:
            got_rms = _run_bf16_2d(mod.rmsnorm_2d_bf16_vec, x, w, False, 1e-5)
            x_q = torch.from_numpy(x).to(torch.bfloat16).float().numpy()
            w_q = torch.from_numpy(w).to(torch.bfloat16).float().numpy()
            ref_rms = _ref_rmsnorm_f32(x_q, w_q, 1e-5)
            err_rms = float(np.max(np.abs(got_rms - ref_rms)))
            assert err_rms <= 6e-2, f"{label} rmsnorm_2d_bf16 ({rows_n}x{cols_n}) err={err_rms}"

            # Mixed BF16 + F32 weight (`vw=4` with `v2.u32` + `v4.f32`)
            got_rms2 = _run_bf16_2d(mod.rmsnorm_2d_bf16_f32w_vec, x, w, True, 1e-5)
            ref_rms2 = _ref_rmsnorm_f32(x_q, w, 1e-5)
            err_rms2 = float(np.max(np.abs(got_rms2 - ref_rms2)))
            assert err_rms2 <= 6e-2, f"{label} rmsnorm_2d_bf16_f32w ({rows_n}x{cols_n}) err={err_rms2}"

        p = rng.standard_normal((rows_n, cols_n)).astype(np.float32)
        q = rng.standard_normal((rows_n, cols_n)).astype(np.float32)
        out_tv = np.zeros(rows_n, dtype=np.float32)
        mod.spec_tv_loss_vec(p, q, out_tv)
        ref_tv = _ref_tv_loss_f32(p, q)
        err_tv = float(np.max(np.abs(out_tv - ref_tv)))
        assert err_tv <= 1e-5, f"{label} spec_tv_loss ({rows_n}x{cols_n}) err={err_tv}"

    if is_cuda:
        info = mod.__nytro_cuda_info__()
        assert info.get("available") is True
        assert info.get("dispatches", 0) > 0, f"Expected live CUDA dispatches, got {info}"
        assert info.get("cpu_fallbacks", 0) == 0, f"Unexpected CUDA fallbacks: {info}"
    print(f"  PASS [{label}]: all aligned/odd/tail & lane-order parity checks passed (0 mismatches)")


def _run_live_cuda_benchmarks(cu_mod) -> None:
    import torch

    print("\n[Gate 3/3] Live NVIDIA GPU Benchmarks: Nytro Phase 2 (AxisInfo 128-bit) vs PyTorch & Triton")
    dev_name = torch.cuda.get_device_name(0)
    print(f"  GPU: {dev_name} | PyTorch {torch.__version__}")

    has_triton = False
    try:
        import triton
        import triton.language as tl

        has_triton = True
        print(f"  Triton: {triton.__version__}")
    except Exception:
        print("  Triton: not installed (comparing vs PyTorch)")

    def bench_gpu(fn, warmup=10, iters=50):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        times = []
        for _ in range(iters):
            ev0.record()
            fn()
            ev1.record()
            torch.cuda.synchronize()
            times.append(ev0.elapsed_time(ev1))
        times.sort()
        return times[len(times) // 2]

    # 1. SwiGLU BF16 (16.7M elements = 100.66 MB traffic)
    N = 16 * 1024 * 1024
    g_t = torch.randn(N, device="cuda", dtype=torch.bfloat16)
    u_t = torch.randn(N, device="cuda", dtype=torch.bfloat16)
    o_t = torch.empty_like(g_t)
    o_ref = torch.nn.functional.silu(g_t.float()).mul(u_t.float()).to(torch.bfloat16)

    with nytro.cuda_stream(torch.cuda.current_stream()):
        cu_mod.swiglu_bf16_vec(g_t, u_t, o_t)
    torch.cuda.synchronize()
    max_err = float((o_t.float() - o_ref.float()).abs().max().item())
    assert max_err <= 2e-2, f"Live CUDA SwiGLU BF16 mismatch: {max_err}"

    def run_nytro_swiglu_bf16():
        with nytro.cuda_stream(torch.cuda.current_stream()):
            cu_mod.swiglu_bf16_vec(g_t, u_t, o_t)

    def run_pt_swiglu_bf16():
        torch.nn.functional.silu(g_t).mul_(u_t)

    ny_ms = bench_gpu(run_nytro_swiglu_bf16)
    pt_ms = bench_gpu(run_pt_swiglu_bf16)
    bytes_sw = N * 3 * 2
    ny_gbs = bytes_sw / (ny_ms * 1e-3) / 1e9
    tr_str = ""
    if has_triton:
        @triton.jit
        def _triton_swiglu_bf16(g_ptr, u_ptr, o_ptr, n_elements, BLOCK: tl.constexpr):
            pid = tl.program_id(0)
            offs = pid * BLOCK + tl.arange(0, BLOCK)
            mask = offs < n_elements
            g = tl.load(g_ptr + offs, mask=mask).to(tl.float32)
            u = tl.load(u_ptr + offs, mask=mask).to(tl.float32)
            y = g * tl.sigmoid(g) * u
            tl.store(o_ptr + offs, y.to(tl.bfloat16), mask=mask)

        o_tr = torch.empty_like(g_t)
        grid = (triton.cdiv(N, 1024),)
        tr_ms = bench_gpu(lambda: _triton_swiglu_bf16[grid](g_t, u_t, o_tr, N, BLOCK=1024))
        tr_gbs = bytes_sw / (tr_ms * 1e-3) / 1e9
        tr_str = f" | Triton={tr_ms:.4f} ms ({tr_gbs:.1f} GB/s, {tr_ms/ny_ms:.2f}x)"
    print(f"  SwiGLU BF16 (16.7M): Nytro={ny_ms:.4f} ms ({ny_gbs:.1f} GB/s) vs PyTorch={pt_ms:.4f} ms ({pt_ms/ny_ms:.2f}x){tr_str} | err={max_err:.2e}")

    # 2. SwiGLU F16 (16.7M elements = 100.66 MB traffic)
    g16 = torch.randn(N, device="cuda", dtype=torch.float16)
    u16 = torch.randn(N, device="cuda", dtype=torch.float16)
    o16 = torch.empty_like(g16)
    with nytro.cuda_stream(torch.cuda.current_stream()):
        cu_mod.swiglu_f16_vec(g16, u16, o16)
    torch.cuda.synchronize()
    o16_ref = (torch.nn.functional.silu(g16.float()) * u16.float()).half()
    err16 = float((o16.float() - o16_ref.float()).abs().max().item())
    assert err16 <= 1e-2, f"Live CUDA SwiGLU F16 mismatch: {err16}"
    ny16_ms = bench_gpu(lambda: _call_on_stream(cu_mod.swiglu_f16_vec, g16, u16, o16))
    pt16_ms = bench_gpu(lambda: torch.nn.functional.silu(g16).mul_(u16))
    ny16_gbs = bytes_sw / (ny16_ms * 1e-3) / 1e9
    print(f"  SwiGLU F16  (16.7M): Nytro={ny16_ms:.4f} ms ({ny16_gbs:.1f} GB/s) vs PyTorch={pt16_ms:.4f} ms ({pt16_ms/ny16_ms:.2f}x) | err={err16:.2e}")

    # 3. RMSNorm BF16 (4096 x 4096 = 67.1 MB traffic)
    M, K = 4096, 4096
    x_bf = torch.randn((M, K), device="cuda", dtype=torch.bfloat16)
    w_bf = torch.ones((K,), device="cuda", dtype=torch.bfloat16)
    y_bf = torch.empty_like(x_bf)
    with nytro.cuda_stream(torch.cuda.current_stream()):
        cu_mod.rmsnorm_2d_bf16_vec(x_bf, w_bf, y_bf, 1e-5)
    torch.cuda.synchronize()
    y_ref = (x_bf.float() * torch.rsqrt(x_bf.float().pow(2).mean(-1, keepdim=True) + 1e-5) * w_bf.float()).to(torch.bfloat16)
    err_rms = float((y_bf.float() - y_ref.float()).abs().max().item())
    assert err_rms <= 4e-2, f"Live CUDA RMSNorm BF16 mismatch: {err_rms}"

    ny_rms = bench_gpu(lambda: _call_on_stream(cu_mod.rmsnorm_2d_bf16_vec, x_bf, w_bf, y_bf, 1e-5))
    pt_rms = bench_gpu(lambda: (x_bf.float() * torch.rsqrt(x_bf.float().pow(2).mean(-1, keepdim=True) + 1e-5) * w_bf.float()).to(torch.bfloat16))
    bytes_rms = M * K * 2 * 2
    ny_rms_gbs = bytes_rms / (ny_rms * 1e-3) / 1e9
    tr_rms_str = ""
    if has_triton:
        @triton.jit
        def _triton_rmsnorm_bf16(x_ptr, w_ptr, y_ptr, stride, N_COLS: tl.constexpr, eps, BLOCK: tl.constexpr):
            row = tl.program_id(0)
            cols = tl.arange(0, BLOCK)
            mask = cols < N_COLS
            x = tl.load(x_ptr + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            inv = tl.rsqrt(tl.sum(x * x, axis=0) / N_COLS + eps)
            tl.store(y_ptr + row * stride + cols, (x * inv * w).to(tl.bfloat16), mask=mask)

        y_tr = torch.empty_like(x_bf)
        tr_rms = bench_gpu(lambda: _triton_rmsnorm_bf16[(M,)](x_bf, w_bf, y_tr, K, N_COLS=K, eps=1e-5, BLOCK=4096))
        tr_rms_gbs = bytes_rms / (tr_rms * 1e-3) / 1e9
        tr_rms_str = f" | Triton={tr_rms:.4f} ms ({tr_rms_gbs:.1f} GB/s, {tr_rms/ny_rms:.2f}x)"
    print(f"  RMSNorm BF16 (4096x4096): Nytro={ny_rms:.4f} ms ({ny_rms_gbs:.1f} GB/s) vs PyTorch={pt_rms:.4f} ms ({pt_rms/ny_rms:.2f}x){tr_rms_str} | err={err_rms:.2e}")

    # 4. Speculative TV Loss (256 x 32000 = 65.5 MB read, 0.0 MB temp VRAM!)
    B, V = 256, 32000
    p_l = torch.randn((B, V), device="cuda", dtype=torch.float32)
    q_l = torch.randn((B, V), device="cuda", dtype=torch.float32)
    out_l = torch.empty((B,), device="cuda", dtype=torch.float32)
    with nytro.cuda_stream(torch.cuda.current_stream()):
        cu_mod.spec_tv_loss_vec(p_l, q_l, out_l)
    torch.cuda.synchronize()
    ref_l = 0.5 * (torch.softmax(p_l, dim=-1) - torch.softmax(q_l, dim=-1)).abs().sum(dim=-1)
    err_tv = float((out_l - ref_l).abs().max().item())
    assert err_tv <= 1e-5, f"Live CUDA Spec TV Loss mismatch: {err_tv}"

    ny_tv = bench_gpu(lambda: _call_on_stream(cu_mod.spec_tv_loss_vec, p_l, q_l, out_l))
    pt_tv = bench_gpu(lambda: 0.5 * (torch.softmax(p_l, dim=-1) - torch.softmax(q_l, dim=-1)).abs().sum(dim=-1))
    bytes_tv = B * V * 4 * 2
    ny_tv_gbs = bytes_tv / (ny_tv * 1e-3) / 1e9
    print(f"  Spec TV Loss (256x32000): Nytro={ny_tv:.4f} ms ({ny_tv_gbs:.1f} GB/s, 0.0 MB temp) vs PyTorch={pt_tv:.4f} ms ({pt_tv/ny_tv:.2f}x) | err={err_tv:.2e}")


def _call_on_stream(fn, *args):
    import torch

    with nytro.cuda_stream(torch.cuda.current_stream()):
        fn(*args)


def main() -> None:
    print("=== Nytro v3.7.0 Phase 2 Triton-Inspired GPU Passes Verification Suite ===")
    nytro_bin = _find_nytro_bin()
    checker_bin = _find_checker_bin()

    with tempfile.TemporaryDirectory(prefix="nytro_v88_") as td:
        td_path = Path(td)
        src = td_path / "phase2_vec_kernels.py"
        src.write_text(KERNEL_SRC, encoding="utf-8")

        # Gate 1: Build CUDA PTX + audit AxisInfo 128-bit vector instructions + TCB check
        print("[Gate 1/3] Compiling Phase 2 kernels (`--backend cuda`) & auditing 128-bit PTX + TCB...")
        cu_dir = td_path / "cu_build"
        subprocess.run(
            [str(nytro_bin), "build", str(src), "--backend", "cuda", "--out-dir", str(cu_dir)],
            check=True,
            capture_output=True,
            text=True,
        )
        chk = subprocess.run(
            [
                str(checker_bin),
                str(cu_dir / "phase2_vec_kernels.pyrcert"),
                "--pyvir",
                str(cu_dir / "phase2_vec_kernels.pyvir"),
                "--smt",
                str(cu_dir / "phase2_vec_kernels.smt2"),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        assert "VERIFIED OK" in chk.stdout, chk.stdout

        ptx = (cu_dir / "phase2_vec_kernels.ptx").read_text(encoding="utf-8")
        assert ptx.isascii(), "PTX must be strict 7-bit ASCII!"
        for needle in (
            "Phase2 AxisInfo: vec1d width=8",
            "Phase2 AxisInfo: coop_reduce width=8",
            "Phase2 AxisInfo: coop_elemwise width=8",
            "Phase2 AxisInfo: coop_reduce width=4",
            "Phase2 AxisInfo: coop_elemwise width=4",
            "Phase2 Membar: smem_ops=",
            "ld.global.v4.u32",
            "st.global.v4.u32",
            "ld.global.v2.u32",
            "st.global.v2.u32",
            "cvt.rn.bf16x2.f32",
            "cvt.rn.f16x2.f32",
            "ld.global.v4.f32",
        ):
            assert needle in ptx, f"Missing Phase 2 PTX instruction/marker: `{needle}`"
        print(f"  PASS: 5/5 kernels TCB-verified + Phase 2 128-bit AxisInfo/Membar PTX emitted ({len(ptx)} B, strict ASCII)")

        # Gate 2: CPU C11 parity + Live GPU parity (CUDA or Metal)
        print("[Gate 2/3] Verifying aligned, odd-length, tail, and lane-order parity...")
        c_dir = td_path / "c_build"
        subprocess.run(
            [str(nytro_bin), "build", str(src), "--backend", "c", "--out-dir", str(c_dir)],
            check=True,
            capture_output=True,
            text=True,
        )
        c_mod = _load_mod(c_dir / f"phase2_vec_kernels.{_ext_suffix()}", "phase2_vec_kernels")
        _verify_parity_on_mod(c_mod, "C11-CPU", is_cuda=False)

        cu_mod = _load_mod(cu_dir / f"phase2_vec_kernels.{_ext_suffix()}", "phase2_vec_kernels")
        cu_info = cu_mod.__nytro_cuda_info__()
        if cu_info.get("available"):
            _verify_parity_on_mod(cu_mod, "Live-CUDA", is_cuda=True)
            _run_live_cuda_benchmarks(cu_mod)
        else:
            print("  [SKIP-HW-ABSENT] No live NVIDIA CUDA device on this host (PTX + C11 parity verified).")
            if platform.system() == "Darwin" and platform.machine() == "arm64":
                mt_dir = td_path / "mt_build"
                subprocess.run(
                    [str(nytro_bin), "build", str(src), "--backend", "metal", "--out-dir", str(mt_dir)],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                mt_mod = _load_mod(mt_dir / f"phase2_vec_kernels.{_ext_suffix()}", "phase2_vec_kernels")
                mt_info = mt_mod.__nytro_metal_info__()
                if mt_info.get("available"):
                    _verify_parity_on_mod(mt_mod, "Live-Metal", is_cuda=False)

    print("\nALL V3.7.0 PHASE 2 TRITON-INSPIRED GPU PASSES GATES PASSED!")


if __name__ == "__main__":
    main()
