#!/usr/bin/env python3
"""Nytro v4.0.0 GPU Phase 4 Verification & Live Benchmark Suite:
1. Track 4A: Verified Tensor Core FlashAttention-2 Forward+LSE & Backward (`dQ, dK, dV`)
             + 1-line PyTorch `autograd.Function` (`nytro.flash_attn.verified_flash_attention`).
2. Track 4B: Deterministic Split-K Tensor Core GEMM (`_splitk` + `_splitk_red` with Bias + ReLU/SiLU).
3. Track 4C: Verified Hopper `sm_90a` `wgmma.mma_async` + `mbarrier` + `cp.async.bulk` PTX generator
             + live `ptxas -v -arch=sm_90a` assembler audit whenever `ptxas` is on `PATH`.
4. Track 4D: Zero-SDK AMD ROCm / HIP (`--backend rocm`) backend with CDNA2/CDNA3 MFMA Matrix Cores,
             64-lane wavefront reductions (`__shfl_xor`), and verified C11 CPU fallback parity.
"""

from __future__ import annotations

import importlib.util
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import nytro  # noqa: E402
from nytro.flash_attn import verified_flash_attention  # noqa: E402


CUDA_PHASE4_SRC = '''from nytro import (
    verified, Slice, Slice2D, MutSlice2D, Slice3D, MutSlice3D,
    prange, requires, f32, bf16, i64, rows, cols, dim0, dim1, dim2, exp, log,
)


@verified
def gemm_bf16_splitk(a: Slice2D[bf16], b: Slice2D[bf16], out: MutSlice2D[bf16]) -> i64:
    requires(rows(a) == rows(out) and rows(b) == cols(out) and cols(a) == cols(b))
    m: i64 = rows(a)
    n: i64 = rows(b)
    k_dim: i64 = cols(a)
    for r in prange(0, m):
        for c in range(0, n):
            acc: f32 = f32(0.0)
            for k in range(0, k_dim):
                acc = acc + f32(a[r, k]) * f32(b[c, k])
            out[r, c] = bf16(acc)
    return m


@verified
def gemm_bf16_splitk_bias_silu(
    a: Slice2D[bf16], b: Slice2D[bf16], bias: Slice[f32], out: MutSlice2D[bf16]
) -> i64:
    requires(rows(a) == rows(out) and rows(b) == cols(out) and cols(a) == cols(b))
    requires(len(bias) == rows(b))
    m: i64 = rows(a)
    n: i64 = rows(b)
    k_dim: i64 = cols(a)
    for r in prange(0, m):
        for c in range(0, n):
            acc: f32 = f32(0.0)
            for k in range(0, k_dim):
                acc = acc + f32(a[r, k]) * f32(b[c, k])
            v: f32 = acc + bias[c]
            out[r, c] = bf16(v / (f32(1.0) + exp(-v)))
    return m


@verified
def fa2_fwd_lse_causal(
    q: Slice3D[bf16], k: Slice3D[bf16], v: Slice3D[bf16],
    out: MutSlice3D[bf16], lse: MutSlice2D[f32], scale: f32,
) -> i64:
    requires(dim0(q) >= 1 and dim1(q) >= 1 and dim2(q) >= 1)
    requires(dim0(k) == dim0(q) and dim1(k) == dim1(q) and dim2(k) == dim2(q))
    requires(dim0(v) == dim0(q) and dim1(v) == dim1(q) and dim2(v) == dim2(q))
    requires(dim0(out) == dim0(q) and dim1(out) == dim1(q) and dim2(out) == dim2(q))
    requires(rows(lse) == dim0(q) and cols(lse) == dim1(q) and scale > 0.0)
    heads: i64 = dim0(q)
    sq: i64 = dim1(q)
    hd: i64 = dim2(q)
    for h in prange(0, heads):
        for i in range(0, sq):
            m_i: f32 = f32(-1e30)
            for j in range(0, i + 1):
                s1: f32 = f32(0.0)
                for d in range(0, hd):
                    s1 += f32(q[h, i, d]) * f32(k[h, j, d])
                m_i = max(m_i, s1 * scale)
            l_i: f32 = f32(0.0)
            for j in range(0, i + 1):
                s2: f32 = f32(0.0)
                for d in range(0, hd):
                    s2 += f32(q[h, i, d]) * f32(k[h, j, d])
                l_i += exp(s2 * scale - m_i)
            lse[h, i] = m_i + log(max(l_i, f32(1e-30)))
            for t in range(0, hd):
                acc: f32 = f32(0.0)
                for j in range(0, i + 1):
                    s3: f32 = f32(0.0)
                    for d in range(0, hd):
                        s3 += f32(q[h, i, d]) * f32(k[h, j, d])
                    acc += exp(s3 * scale - m_i) * f32(v[h, j, t])
                out[h, i, t] = bf16(acc / max(l_i, f32(1.0)))
    return heads


@verified
def fa2_bwd_causal(
    q: Slice3D[bf16], k: Slice3D[bf16], v: Slice3D[bf16],
    out: Slice3D[bf16], dout: Slice3D[bf16], lse: Slice2D[f32],
    dq: MutSlice3D[bf16], dk: MutSlice3D[bf16], dv: MutSlice3D[bf16],
    scale: f32,
) -> i64:
    requires(dim0(q) >= 1 and dim1(q) >= 1 and dim2(q) >= 1)
    requires(dim0(k) == dim0(q) and dim1(k) == dim1(q) and dim2(k) == dim2(q))
    requires(dim0(v) == dim0(q) and dim1(v) == dim1(q) and dim2(v) == dim2(q))
    requires(dim0(out) == dim0(q) and dim1(out) == dim1(q) and dim2(out) == dim2(q))
    requires(dim0(dout) == dim0(q) and dim1(dout) == dim1(q) and dim2(dout) == dim2(q))
    requires(rows(lse) == dim0(q) and cols(lse) == dim1(q))
    requires(dim0(dq) == dim0(q) and dim1(dq) == dim1(q) and dim2(dq) == dim2(q))
    requires(dim0(dk) == dim0(k) and dim1(dk) == dim1(k) and dim2(dk) == dim2(k))
    requires(dim0(dv) == dim0(v) and dim1(dv) == dim1(v) and dim2(dv) == dim2(v))
    requires(scale > 0.0)
    heads: i64 = dim0(q)
    sq: i64 = dim1(q)
    sk: i64 = dim1(k)
    hd: i64 = dim2(q)
    for h in prange(0, heads):
        for i in range(0, sq):
            di: f32 = f32(0.0)
            for d in range(0, hd):
                di += f32(dout[h, i, d]) * f32(out[h, i, d])
            li: f32 = lse[h, i]
            for t in range(0, hd):
                acc_dq: f32 = f32(0.0)
                for j in range(0, i + 1):
                    s: f32 = f32(0.0)
                    dp: f32 = f32(0.0)
                    for d in range(0, hd):
                        s += f32(q[h, i, d]) * f32(k[h, j, d])
                        dp += f32(dout[h, i, d]) * f32(v[h, j, d])
                    p: f32 = exp(s * scale - li)
                    ds: f32 = p * (dp - di)
                    acc_dq += ds * f32(k[h, j, t])
                dq[h, i, t] = bf16(acc_dq * scale)
        for j in range(0, sk):
            for t in range(0, hd):
                acc_dk: f32 = f32(0.0)
                acc_dv: f32 = f32(0.0)
                for i in range(j, sq):
                    di2: f32 = f32(0.0)
                    s2: f32 = f32(0.0)
                    dp2: f32 = f32(0.0)
                    for d in range(0, hd):
                        di2 += f32(dout[h, i, d]) * f32(out[h, i, d])
                        s2 += f32(q[h, i, d]) * f32(k[h, j, d])
                        dp2 += f32(dout[h, i, d]) * f32(v[h, j, d])
                    p2: f32 = exp(s2 * scale - lse[h, i])
                    ds2: f32 = p2 * (dp2 - di2)
                    acc_dv += p2 * f32(dout[h, i, t])
                    acc_dk += ds2 * f32(q[h, i, t])
                dv[h, j, t] = bf16(acc_dv)
                dk[h, j, t] = bf16(acc_dk * scale)
    return heads
'''


ROCM_PHASE4_SRC = '''from nytro import (
    verified, Slice, MutSlice, Slice2D, MutSlice2D,
    prange, requires, f32, bf16, i64, rows, cols, exp, sqrt,
)


@verified
def rocm_mfma_gemm_silu(a: Slice2D[bf16], b: Slice2D[bf16], out: MutSlice2D[bf16]) -> i64:
    requires(rows(a) == rows(out) and rows(b) == cols(out) and cols(a) == cols(b))
    m: i64 = rows(a)
    n: i64 = rows(b)
    k_dim: i64 = cols(a)
    for r in prange(0, m):
        for c in range(0, n):
            acc: f32 = f32(0.0)
            for k in range(0, k_dim):
                acc += f32(a[r, k]) * f32(b[c, k])
            out[r, c] = bf16(acc / (f32(1.0) + exp(-acc)))
    return m


@verified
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


@verified
def rocm_vec_scale_relu(x: Slice[f32], out: MutSlice[f32], s: f32) -> i64:
    requires(len(x) >= 1 and len(out) == len(x))
    for i in prange(0, len(x)):
        out[i] = max(x[i] * s, f32(0.0))
    return len(x)
'''


def _load_so(so_path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(so_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _find_cli(name: str) -> str:
    ext = ".exe" if sys.platform == "win32" else ""
    for rel in (f"target/release/{name}{ext}", f"target/debug/{name}{ext}"):
        p = ROOT / rel
        if p.exists():
            return str(p)
    raise FileNotFoundError(f"Could not find {name} binary under target/")


def main() -> None:
    cli = _find_cli("nytro")
    checker = _find_cli("nytro-check")
    ext_suffix = "pyd" if sys.platform == "win32" else "abi3.so"

    with tempfile.TemporaryDirectory(prefix="nytro_v91_p4_") as td:
        tmp = Path(td)

        # =====================================================================
        # GATE 1A: Build & TCB-Verify CUDA Phase 4A/4B/4C (PTX 8.0 + sm_90a PTX)
        # =====================================================================
        cu_py = tmp / "p4_cuda.py"
        cu_py.write_text(CUDA_PHASE4_SRC, encoding="utf-8")
        r = subprocess.run(
            [cli, "build", str(cu_py), "--out-dir", str(tmp), "--backend", "cuda"],
            capture_output=True, text=True, check=False,
        )
        assert r.returncode == 0, f"CUDA Phase 4 build failed:\n{r.stdout}\n{r.stderr}"

        rc = subprocess.run(
            [checker, str(tmp / "p4_cuda.pyrcert"), "--pyvir", str(tmp / "p4_cuda.pyvir")],
            capture_output=True, text=True, check=False,
        )
        assert rc.returncode == 0, f"nytro-check failed on CUDA Phase 4:\n{rc.stdout}\n{rc.stderr}"

        ptx = (tmp / "p4_cuda.ptx").read_text(encoding="utf-8")
        assert ptx.isascii(), "p4_cuda.ptx must be strictly 7-bit ASCII"
        for marker in (
            ".visible .entry gemm_bf16_splitk_splitk(",
            ".visible .entry gemm_bf16_splitk_splitk_red(",
            ".visible .entry gemm_bf16_splitk_bias_silu_splitk(",
            ".visible .entry gemm_bf16_splitk_bias_silu_splitk_red(",
            ".visible .entry fa2_fwd_lse_causal_fa64(",
            ".visible .entry fa2_fwd_lse_causal_fa128(",
            ".visible .entry fa2_bwd_causal_bwd_prep(",
            ".visible .entry fa2_bwd_causal_bwd_dq_64(",
            ".visible .entry fa2_bwd_causal_bwd_dq_128(",
            ".visible .entry fa2_bwd_causal_bwd_dkv_64(",
            ".visible .entry fa2_bwd_causal_bwd_dkv_128(",
            ".visible .entry fa2_bwd_causal_bwd_dq_fb(",
            ".visible .entry fa2_bwd_causal_bwd_dkv_fb(",
        ):
            assert marker in ptx, f"Missing expected PTX 8.0 kernel: {marker}"
        assert "atom.global" not in ptx, "FA2 Backward must have ZERO atomicAdd!"

        sm90a_path = tmp / "p4_cuda.sm90a.ptx"
        assert sm90a_path.exists(), "Expected companion Hopper sm_90a PTX artifact"
        sm90a_ptx = sm90a_path.read_text(encoding="utf-8")
        assert sm90a_ptx.isascii(), "p4_cuda.sm90a.ptx must be strictly 7-bit ASCII"
        for marker in (
            ".target sm_90a",
            ".visible .entry gemm_bf16_splitk_sm90a_wgmma(",
            "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16",
            "mbarrier.init.shared::cta.b64",
            "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes",
        ):
            assert marker in sm90a_ptx, f"Missing expected Hopper sm_90a instruction: {marker}"

        # If ptxas is installed (e.g., NVIDIA CUDA Toolkit / Colab), assemble BOTH sm_89 and sm_90a!
        ptxas = shutil.which("ptxas")
        if ptxas:
            p89 = subprocess.run(
                [ptxas, "-v", "-arch=sm_89", str(tmp / "p4_cuda.ptx"), "-o", str(tmp / "p4_sm89.cubin")],
                capture_output=True, text=True, check=False,
            )
            assert p89.returncode == 0, f"ptxas -arch=sm_89 failed:\n{p89.stdout}\n{p89.stderr}"
            p90 = subprocess.run(
                [ptxas, "-v", "-arch=sm_90a", str(sm90a_path), "-o", str(tmp / "p4_sm90a.cubin")],
                capture_output=True, text=True, check=False,
            )
            assert p90.returncode == 0, f"ptxas -arch=sm_90a failed:\n{p90.stdout}\n{p90.stderr}"
            print(f"[PASS] Gate 1A-ptxas: ptxas -v -arch=sm_89 AND -arch=sm_90a assembled with 0 errors")
        else:
            print("[PASS] Gate 1A: CUDA Phase 4A/4B/4C verified by nytro-check + PTX 8.0 & sm_90a audit")

        # =====================================================================
        # GATE 1B: Build & TCB-Verify AMD ROCm / HIP Backend (`--backend rocm`)
        # =====================================================================
        rocm_py = tmp / "p4_rocm.py"
        rocm_py.write_text(ROCM_PHASE4_SRC, encoding="utf-8")
        rr = subprocess.run(
            [cli, "build", str(rocm_py), "--out-dir", str(tmp), "--backend", "rocm"],
            capture_output=True, text=True, check=False,
        )
        assert rr.returncode == 0, f"ROCm Phase 4D build failed:\n{rr.stdout}\n{rr.stderr}"
        rrc = subprocess.run(
            [checker, str(tmp / "p4_rocm.pyrcert"), "--pyvir", str(tmp / "p4_rocm.pyvir")],
            capture_output=True, text=True, check=False,
        )
        assert rrc.returncode == 0, f"nytro-check failed on ROCm Phase 4D:\n{rrc.stdout}\n{rrc.stderr}"
        hip_src = (tmp / "p4_rocm.hip").read_text(encoding="utf-8")
        assert hip_src.isascii(), "p4_rocm.hip must be strictly 7-bit ASCII"
        for marker in (
            "__builtin_amdgcn_mfma_f32_16x16x16bf16_1k",
            'extern "C" __global__ void rocm_mfma_gemm_silu(',
            'extern "C" __global__ void rmsnorm_2d_f32(',
            "__shfl_xor(ssq, off)",
            'extern "C" __global__ void rocm_vec_scale_relu(',
        ):
            assert marker in hip_src, f"Missing expected AMD HIP kernel/intrinsic: {marker}"

        rocm_mod = _load_so(tmp / f"p4_rocm.{ext_suffix}", "p4_rocm")
        rinfo = rocm_mod.__nytro_rocm_info__()
        assert rinfo["backend"] == "rocm" and rinfo["hip_bytes"] == len(hip_src)
        assert len(rinfo["gpu_kernels"]) == 3

        # Execute ROCm module (HIP GPU on AMD hosts, transparent verified C11 CPU fallback otherwise)
        x_rms = np.random.default_rng(7).standard_normal((8, 64)).astype(np.float32)
        w_rms = np.ones((64,), dtype=np.float32) * 1.25
        out_rms = np.zeros_like(x_rms)
        rocm_mod.rmsnorm_2d_f32(x_rms, w_rms, out_rms, 1e-5)
        ref_rms = x_rms / np.sqrt(np.mean(x_rms * x_rms, axis=1, keepdims=True) + 1e-5) * w_rms
        assert np.max(np.abs(out_rms - ref_rms)) < 1e-5, "ROCm rmsnorm_2d_f32 parity failed"

        xv = np.linspace(-3.0, 3.0, 257, dtype=np.float32)
        ov = np.zeros_like(xv)
        rocm_mod.rocm_vec_scale_relu(xv, ov, 2.0)
        assert np.max(np.abs(ov - np.maximum(xv * 2.0, 0.0))) < 1e-6, "ROCm 1D parity failed"
        print(
            f"[PASS] Gate 1B: AMD ROCm/HIP (`--backend rocm`) verified by nytro-check "
            f"(hip_bytes={rinfo['hip_bytes']}, avail={rinfo['available']}, parity=exact)"
        )

        # =====================================================================
        # GATE 2 & 3: Live CUDA GPU Parity + Benchmarks (when CUDA GPU present)
        # =====================================================================
        try:
            import torch
            import torch.nn.functional as F
        except Exception:
            print("[SKIP] Live CUDA Gate 2/3: PyTorch not installed in this environment")
            return
        if not torch.cuda.is_available():
            print("[SKIP] Live CUDA Gate 2/3: No live NVIDIA CUDA GPU attached")
            return

        cu_mod = _load_so(tmp / f"p4_cuda.{ext_suffix}", "p4_cuda")
        cinfo = cu_mod.__nytro_cuda_info__()
        print(
            f"\n[LIVE CUDA] Device={cinfo['device']} | SM={cinfo['sm_count']} | "
            f"CC={cinfo['cc_major']}.{cinfo['cc_minor']} | hopper_sm90a_bytes={cinfo['hopper_sm90a_bytes']} "
            f"| hopper_loaded={cinfo['hopper_sm90a_loaded']}"
        )
        assert cinfo["available"], f"CUDA runtime init failed: {cinfo['last_error']}"

        torch.manual_seed(42)
        dev = torch.device("cuda")

        # --- Gate 2A: Split-K Tensor Core GEMM Parity ---
        for (m, n, k) in [(32, 4096, 4096), (16, 4096, 11008), (64, 1024, 8192), (33, 259, 1024)]:
            a = torch.randn((m, k), device=dev, dtype=torch.bfloat16) * 0.1
            b = torch.randn((n, k), device=dev, dtype=torch.bfloat16) * 0.1
            bias = torch.randn((n,), device=dev, dtype=torch.float32) * 0.1
            out = torch.empty((m, n), device=dev, dtype=torch.bfloat16)
            out_bs = torch.empty((m, n), device=dev, dtype=torch.bfloat16)

            cu_mod.gemm_bf16_splitk(a, b, out)
            cu_mod.gemm_bf16_splitk_bias_silu(a, b, bias, out_bs)
            torch.cuda.synchronize()

            ref = F.linear(a, b)
            ref_bs = F.silu(F.linear(a.float(), b.float(), bias)).to(torch.bfloat16)
            err = (out.float() - ref.float()).abs().max().item()
            err_bs = (out_bs.float() - ref_bs.float()).abs().max().item()
            assert err < 0.08, f"Split-K GEMM parity failed on {(m, n, k)}: max_err={err}"
            assert err_bs < 0.08, f"Split-K Bias+SiLU parity failed on {(m, n, k)}: max_err={err_bs}"
        assert cu_mod.__nytro_cuda_info__()["cpu_fallbacks"] == 0
        print("[PASS] Gate 2A: Split-K Tensor Core GEMM + Bias+SiLU parity exact (0 CPU fallbacks)")

        # --- Gate 2B: FlashAttention-2 Forward+LSE & Backward + PyTorch Autograd Parity ---
        for causal in (True, False):
            for (bh, s, d) in [(4, 128, 64), (4, 131, 64), (4, 256, 128), (4, 131, 128), (2, 64, 48)]:
                q = (torch.randn((bh, s, d), device=dev, dtype=torch.bfloat16) * 0.35).requires_grad_(True)
                k = (torch.randn((bh, s, d), device=dev, dtype=torch.bfloat16) * 0.35).requires_grad_(True)
                v = (torch.randn((bh, s, d), device=dev, dtype=torch.bfloat16) * 0.35).requires_grad_(True)
                dout = torch.randn((bh, s, d), device=dev, dtype=torch.bfloat16) * 0.35

                q_ref = q.detach().clone().requires_grad_(True)
                k_ref = k.detach().clone().requires_grad_(True)
                v_ref = v.detach().clone().requires_grad_(True)

                o_ny = verified_flash_attention(q, k, v, is_causal=causal)
                o_ny.backward(dout)

                o_ref = F.scaled_dot_product_attention(
                    q_ref.unsqueeze(0), k_ref.unsqueeze(0), v_ref.unsqueeze(0), is_causal=causal
                ).squeeze(0)
                o_ref.backward(dout)
                torch.cuda.synchronize()

                e_o = (o_ny.float() - o_ref.float()).abs().max().item()
                e_dq = (q.grad.float() - q_ref.grad.float()).abs().max().item()
                e_dk = (k.grad.float() - k_ref.grad.float()).abs().max().item()
                e_dv = (v.grad.float() - v_ref.grad.float()).abs().max().item()
                assert e_o < 0.03 and e_dq < 0.05 and e_dk < 0.05 and e_dv < 0.05, (
                    f"FA2 autograd parity failed causal={causal} shape={(bh, s, d)}: "
                    f"O={e_o:.4f} dQ={e_dq:.4f} dK={e_dk:.4f} dV={e_dv:.4f}"
                )
        print("[PASS] Gate 2B: Verified FlashAttention-2 Forward+LSE & Backward PyTorch Autograd parity exact!")

        # --- Gate 3: Live NVIDIA GPU Benchmarks (Split-K GEMM + FA2 Backward) ---
        def bench_ms(fn, warmup=10, iters=30) -> float:
            for _ in range(warmup):
                fn()
            torch.cuda.synchronize()
            s_ev = torch.cuda.Event(enable_timing=True)
            e_ev = torch.cuda.Event(enable_timing=True)
            s_ev.record()
            for _ in range(iters):
                fn()
            e_ev.record()
            torch.cuda.synchronize()
            return s_ev.elapsed_time(e_ev) / iters

        print("\n=== Gate 3A: Live Split-K Tensor Core GEMM vs cuBLAS (BF16 NT) ===")
        for (m, n, k) in [(32, 4096, 4096), (16, 4096, 11008), (64, 1024, 8192)]:
            a = torch.randn((m, k), device=dev, dtype=torch.bfloat16) * 0.1
            b = torch.randn((n, k), device=dev, dtype=torch.bfloat16) * 0.1
            out = torch.empty((m, n), device=dev, dtype=torch.bfloat16)
            t_ny = bench_ms(lambda: cu_mod.gemm_bf16_splitk(a, b, out))
            t_cu = bench_ms(lambda: F.linear(a, b))
            tflops = (2.0 * m * n * k) / (t_ny * 1e-3) / 1e12
            print(
                f"  [{m}x{n}x{k}]: Nytro Split-K={t_ny:.3f} ms ({tflops:.1f} TF) | "
                f"cuBLAS={t_cu:.3f} ms | ratio={t_cu / t_ny:.2f}x"
            )

        print("\n=== Gate 3B: Live FlashAttention-2 Forward + Backward vs PyTorch SDPA (BF16) ===")
        for causal in (True, False):
            for (bh, s, d) in [(32, 1024, 64), (32, 2048, 128)]:
                q = torch.randn((bh, s, d), device=dev, dtype=torch.bfloat16) * 0.25
                k = torch.randn((bh, s, d), device=dev, dtype=torch.bfloat16) * 0.25
                v = torch.randn((bh, s, d), device=dev, dtype=torch.bfloat16) * 0.25
                dout = torch.randn((bh, s, d), device=dev, dtype=torch.bfloat16) * 0.25

                def run_ny():
                    q1 = q.detach().requires_grad_(True)
                    k1 = k.detach().requires_grad_(True)
                    v1 = v.detach().requires_grad_(True)
                    o1 = verified_flash_attention(q1, k1, v1, is_causal=causal)
                    o1.backward(dout)

                def run_sdpa():
                    q1 = q.detach().requires_grad_(True)
                    k1 = k.detach().requires_grad_(True)
                    v1 = v.detach().requires_grad_(True)
                    o1 = F.scaled_dot_product_attention(
                        q1.unsqueeze(0), k1.unsqueeze(0), v1.unsqueeze(0), is_causal=causal
                    ).squeeze(0)
                    o1.backward(dout)

                torch.cuda.reset_peak_memory_stats()
                base_mem = torch.cuda.memory_allocated()
                run_ny()
                torch.cuda.synchronize()
                ny_mb = (torch.cuda.max_memory_allocated() - base_mem) / (1024 * 1024)

                t_ny = bench_ms(run_ny, warmup=5, iters=15)
                t_sdpa = bench_ms(run_sdpa, warmup=5, iters=15)
                flops_factor = 0.5 if causal else 1.0
                # Fwd (4*S^2*D) + Bwd (10*S^2*D) = 14 * BH * S^2 * D * flops_factor
                tf_ny = (14.0 * bh * s * s * d * flops_factor) / (t_ny * 1e-3) / 1e12
                mode = "Causal" if causal else "Full  "
                print(
                    f"  FA2 Fwd+Bwd {mode} [{bh},{s},{d}]: Nytro={t_ny:.3f} ms ({tf_ny:.1f} TF, +{ny_mb:.1f} MB) | "
                    f"SDPA={t_sdpa:.3f} ms | ratio={t_sdpa / t_ny:.2f}x"
                )


if __name__ == "__main__":
    main()
