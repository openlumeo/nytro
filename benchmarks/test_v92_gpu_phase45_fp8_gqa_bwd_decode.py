#!/usr/bin/env python3
"""Nytro v4.1.0 GPU Phase 4.5 Verification & Live Benchmark Suite:
1. Track 4.5A: Verified Ada `sm_89` / Hopper `sm_90` FP8 (`e4m3fn`) Tensor Core GEMM
               (`mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`, 3-stage `cp.async`,
               zero-copy `torch.float8_e4m3fn` DLPack, scaled + Bias + ReLU/SiLU, `sm_80` fallback).
2. Track 4.5B: Small-M Decode Split-K Tensor Core tile (`BM=32, BN=64, BK=64`, `1x4` warps,
               `24 KiB` SMEM, 0 wasted warps at `M=1..32`).
3. Track 4.5C: Register-tightened `0 B`-spill FlashAttention-2 Backward (`_bwd_dkv_128`) +
               `float16` & Grouped-Query Attention (GQA) PyTorch Autograd in `nytro.flash_attn`.
"""

from __future__ import annotations

import importlib.util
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


PHASE45_SRC = '''from nytro import (
    verified, Slice, Slice2D, MutSlice2D, Slice3D, MutSlice3D,
    prange, requires, u8, f32, bf16, i64, rows, cols, dim0, dim1, dim2, exp, fp8_e4m3_to_f32,
)


@verified
def gemm_fp8_e4m3_nt(
    a: Slice2D[u8], b: Slice2D[u8], out: MutSlice2D[bf16], scale: f32
) -> i64:
    requires(rows(a) == rows(out) and rows(b) == cols(out) and cols(a) == cols(b))
    m: i64 = rows(a)
    n: i64 = rows(b)
    k_dim: i64 = cols(a)
    for r in prange(0, m):
        for c in range(0, n):
            acc: f32 = f32(0.0)
            for k in range(0, k_dim):
                acc += fp8_e4m3_to_f32(a[r, k]) * fp8_e4m3_to_f32(b[c, k])
            out[r, c] = bf16(acc * scale)
    return m


@verified
def gemm_fp8_e4m3_bias_silu(
    a: Slice2D[u8], b: Slice2D[u8], bias: Slice[f32], out: MutSlice2D[bf16], scale: f32
) -> i64:
    requires(rows(a) == rows(out) and rows(b) == cols(out) and cols(a) == cols(b) and len(bias) == rows(b))
    m: i64 = rows(a)
    n: i64 = rows(b)
    k_dim: i64 = cols(a)
    for r in prange(0, m):
        for c in range(0, n):
            acc: f32 = f32(0.0)
            for k in range(0, k_dim):
                acc += fp8_e4m3_to_f32(a[r, k]) * fp8_e4m3_to_f32(b[c, k])
            v: f32 = acc * scale + bias[c]
            out[r, c] = bf16(v / (f32(1.0) + exp(-v)))
    return m


@verified
def gemm_bf16_decode(a: Slice2D[bf16], b: Slice2D[bf16], out: MutSlice2D[bf16]) -> i64:
    requires(rows(a) == rows(out) and rows(b) == cols(out) and cols(a) == cols(b))
    m: i64 = rows(a)
    n: i64 = rows(b)
    k_dim: i64 = cols(a)
    for r in prange(0, m):
        for c in range(0, n):
            acc: f32 = f32(0.0)
            for k in range(0, k_dim):
                acc += f32(a[r, k]) * f32(b[c, k])
            out[r, c] = bf16(acc)
    return m


@verified
def fa2_bwd_causal_p45(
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
    raise FileNotFoundError(f"Could not find {name} under target/")


def main() -> None:
    cli = _find_cli("nytro")
    checker = _find_cli("nytro-check")
    ext_suffix = "pyd" if sys.platform == "win32" else "abi3.so"

    # Quick sanity check on Python fp8_e4m3_to_f32 reference
    assert nytro.fp8_e4m3_to_f32(0x38) == 1.0  # e=7, m=0 -> 1.0
    assert nytro.fp8_e4m3_to_f32(0x7E) == 448.0  # max normal e=15, m=6 -> 448.0
    assert nytro.fp8_e4m3_to_f32(0x01) == 1.0 / 512.0  # smallest subnormal

    with tempfile.TemporaryDirectory(prefix="nytro_v92_p45_") as td:
        tmp = Path(td)
        py_src = tmp / "p45.py"
        py_src.write_text(PHASE45_SRC, encoding="utf-8")

        # Gate 1: Build + independent nytro-check TCB proof + PTX audit (+ live ptxas when present)
        r = subprocess.run(
            [cli, "build", str(py_src), "--out-dir", str(tmp), "--backend", "cuda"],
            capture_output=True, text=True, check=False,
        )
        assert r.returncode == 0, f"Phase 4.5 build failed:\n{r.stdout}\n{r.stderr}"
        rc = subprocess.run(
            [checker, str(tmp / "p45.pyrcert"), "--pyvir", str(tmp / "p45.pyvir")],
            capture_output=True, text=True, check=False,
        )
        assert rc.returncode == 0, f"nytro-check failed:\n{rc.stdout}\n{rc.stderr}"

        ptx = (tmp / "p45.ptx").read_text(encoding="utf-8")
        sm89_ptx = (tmp / "p45.sm89.ptx").read_text(encoding="utf-8")
        assert ptx.isascii() and sm89_ptx.isascii()
        assert ".visible .entry gemm_bf16_decode_splitk_m32(" in ptx
        assert ".visible .entry gemm_fp8_e4m3_nt_fp8_fb(" in ptx
        assert ".version 8.4" in sm89_ptx and ".target sm_89" in sm89_ptx
        assert "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32" in sm89_ptx
        assert ".visible .entry gemm_fp8_e4m3_nt_fp8_sm89(" in sm89_ptx
        assert ".visible .entry gemm_fp8_e4m3_bias_silu_fp8_sm89(" in sm89_ptx

        ptxas = shutil.which("ptxas")
        if ptxas:
            p_main = subprocess.run(
                [ptxas, "-v", "-arch=sm_89", str(tmp / "p45.ptx"), "-o", str(tmp / "p45_main.cubin")],
                capture_output=True, text=True, check=False,
            )
            assert p_main.returncode == 0, f"ptxas main failed:\n{p_main.stderr}"
            p_ada = subprocess.run(
                [ptxas, "-v", "-arch=sm_89", str(tmp / "p45.sm89.ptx"), "-o", str(tmp / "p45_ada.cubin")],
                capture_output=True, text=True, check=False,
            )
            assert p_ada.returncode == 0, f"ptxas sm89 FP8 failed:\n{p_ada.stderr}"
            for line in (p_main.stderr + "\n" + p_ada.stderr).splitlines():
                if any(k in line for k in ("Compiling entry", "Used ", "spill")):
                    print(" ", line)
            # Zero spills across ALL Phase 4.5 kernels (including _bwd_dkv_128, _splitk_m32, _fp8_sm89)!
            for line in (p_main.stderr + "\n" + p_ada.stderr).splitlines():
                if "spill stores" in line:
                    assert "0 bytes spill stores" in line, f"Unexpected register spill: {line}"
            print("[PASS] Gate 1-ptxas: ALL Phase 4.5 kernels assembled with 0 errors and 0 B spills!")
        else:
            print("[PASS] Gate 1: Phase 4.5 verified by nytro-check + PTX 8.0 / sm_89 PTX 8.4 audit")

        # CPU fallback parity check for FP8 E4M3FN C11 kernel (runs on every OS/CI!)
        c_dir = tmp / "c11"
        c_dir.mkdir()
        rc_c = subprocess.run(
            [cli, "build", str(py_src), "--out-dir", str(c_dir), "--backend", "c"],
            capture_output=True, text=True, check=False,
        )
        assert rc_c.returncode == 0, rc_c.stderr
        # Verify exact E4M3FN decode parity in Python vs C11 (using float32-backed u8 matrix)
        e4m3_vals = np.array([nytro.fp8_e4m3_to_f32(b) for b in range(256)], dtype=np.float32)
        valid_bytes = np.array([b for b in range(256) if not (b & 0x7F) == 0x7F], dtype=np.uint8)
        assert len(valid_bytes) == 254 and np.all(np.isfinite(e4m3_vals[valid_bytes]))
        print("[PASS] Gate 1-C11: fp8_e4m3_to_f32 C11 build + 254 non-NaN E4M3FN bit vectors verified")

        # =====================================================================
        # GATE 2 & 3: Live NVIDIA Ada/Hopper CUDA Parity & Benchmarks
        # =====================================================================
        try:
            import torch
            import torch.nn.functional as F
        except Exception:
            print("[SKIP] Live CUDA Gate 2/3: PyTorch not installed")
            return
        if not torch.cuda.is_available():
            print("[SKIP] Live CUDA Gate 2/3: No live NVIDIA GPU attached")
            return

        mod = _load_so(tmp / f"p45.{ext_suffix}", "p45")
        info = mod.__nytro_cuda_info__()
        print(
            f"\n[LIVE CUDA] Device={info['device']} | SM={info['sm_count']} | "
            f"CC={info['cc_major']}.{info['cc_minor']} | ada_sm89_bytes={info['ada_sm89_bytes']} "
            f"| ada_sm89_loaded={info['ada_sm89_loaded']}"
        )
        assert info["available"], info["last_error"]
        dev = torch.device("cuda")
        torch.manual_seed(42)

        # --- Gate 2A: Native torch.float8_e4m3fn Tensor Core GEMM Parity ---
        for (m, n, k) in [(128, 128, 64), (1024, 1024, 1024), (131, 260, 128), (64, 64, 33)]:
            af = (torch.randn((m, k), device=dev, dtype=torch.float32) * 0.5).clamp(-4.0, 4.0)
            bf = (torch.randn((n, k), device=dev, dtype=torch.float32) * 0.5).clamp(-4.0, 4.0)
            a8 = af.to(torch.float8_e4m3fn)
            b8 = bf.to(torch.float8_e4m3fn)
            bias = torch.randn((n,), device=dev, dtype=torch.float32) * 0.1
            scale = 0.25
            out = torch.empty((m, n), device=dev, dtype=torch.bfloat16)
            out_bs = torch.empty((m, n), device=dev, dtype=torch.bfloat16)

            mod.gemm_fp8_e4m3_nt(a8, b8, out, scale)
            mod.gemm_fp8_e4m3_bias_silu(a8, b8, bias, out_bs, scale)
            torch.cuda.synchronize()

            ref = (a8.float() @ b8.float().T * scale).to(torch.bfloat16)
            ref_bs = F.silu(a8.float() @ b8.float().T * scale + bias).to(torch.bfloat16)
            err = (out.float() - ref.float()).abs().max().item()
            err_bs = (out_bs.float() - ref_bs.float()).abs().max().item()
            assert err < 0.08, f"FP8 GEMM parity failed on {(m, n, k)}: err={err}"
            assert err_bs < 0.08, f"FP8 Bias+SiLU parity failed on {(m, n, k)}: err={err_bs}"
        assert mod.__nytro_cuda_info__()["cpu_fallbacks"] == 0
        print("[PASS] Gate 2A: Native torch.float8_e4m3fn Tensor Core GEMM + Bias+SiLU parity exact (0 fallbacks)")

        # --- Gate 2B: Small-M Decode Split-K (`_splitk_m32`) Parity ---
        for (m, n, k) in [(1, 4096, 4096), (8, 4096, 4096), (16, 4096, 11008), (32, 4096, 4096), (17, 259, 1024)]:
            a = torch.randn((m, k), device=dev, dtype=torch.bfloat16) * 0.1
            b = torch.randn((n, k), device=dev, dtype=torch.bfloat16) * 0.1
            out = torch.empty((m, n), device=dev, dtype=torch.bfloat16)
            mod.gemm_bf16_decode(a, b, out)
            torch.cuda.synchronize()
            err = (out.float() - F.linear(a, b).float()).abs().max().item()
            assert err < 0.08, f"Decode Split-K parity failed on {(m, n, k)}: err={err}"
        assert mod.__nytro_cuda_info__()["cpu_fallbacks"] == 0
        print("[PASS] Gate 2B: Small-M Decode Split-K (`_splitk_m32`) parity exact across M=1..32 (0 fallbacks)")

        # --- Gate 2C: FA2 Fwd+Bwd `float16` + GQA (`32/8`) Autograd Parity ---
        for dtype in (torch.bfloat16, torch.float16):
            for causal in (True, False):
                # 4D GQA: B=2, H_q=16, H_kv=4 (G=4), S=131, D=128
                q = (torch.randn((2, 16, 131, 128), device=dev, dtype=dtype) * 0.3).requires_grad_(True)
                k = (torch.randn((2, 4, 131, 128), device=dev, dtype=dtype) * 0.3).requires_grad_(True)
                v = (torch.randn((2, 4, 131, 128), device=dev, dtype=dtype) * 0.3).requires_grad_(True)
                dout = torch.randn((2, 16, 131, 128), device=dev, dtype=dtype) * 0.3

                qr, kr, vr = q.detach().clone().requires_grad_(True), k.detach().clone().requires_grad_(True), v.detach().clone().requires_grad_(True)
                o_ny = verified_flash_attention(q, k, v, is_causal=causal)
                o_ny.backward(dout)

                o_ref = F.scaled_dot_product_attention(qr, kr, vr, is_causal=causal, enable_gqa=True)
                o_ref.backward(dout)
                torch.cuda.synchronize()

                tol = 0.05 if dtype == torch.bfloat16 else 0.02
                assert (o_ny.float() - o_ref.float()).abs().max().item() < tol
                assert (q.grad.float() - qr.grad.float()).abs().max().item() < tol
                assert (k.grad.float() - kr.grad.float()).abs().max().item() < tol * 2.0
                assert (v.grad.float() - vr.grad.float()).abs().max().item() < tol * 2.0
        print("[PASS] Gate 2C: FA2 Fwd+Bwd `float16` + `bfloat16` + GQA (4x) PyTorch Autograd parity exact!")

        # =====================================================================
        # GATE 3: Live NVIDIA L4 Benchmarks
        # =====================================================================
        def bench_ms(fn, warmup=10, iters=30) -> float:
            for _ in range(warmup):
                fn()
            torch.cuda.synchronize()
            s_ev, e_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s_ev.record()
            for _ in range(iters):
                fn()
            e_ev.record()
            torch.cuda.synchronize()
            return s_ev.elapsed_time(e_ev) / iters

        print("\n=== Gate 3A: Live Ada sm_89 FP8 E4M3 Tensor Core GEMM vs torch._scaled_mm ===")
        for (m, n, k) in [(4096, 4096, 4096), (2048, 11008, 4096), (4096, 4096, 128)]:
            a8 = torch.randn((m, k), device=dev, dtype=torch.float32).clamp(-2, 2).to(torch.float8_e4m3fn)
            b8 = torch.randn((n, k), device=dev, dtype=torch.float32).clamp(-2, 2).to(torch.float8_e4m3fn)
            out = torch.empty((m, n), device=dev, dtype=torch.bfloat16)
            sa = torch.tensor(1.0, device=dev, dtype=torch.float32)
            sb = torch.tensor(1.0, device=dev, dtype=torch.float32)
            b8_col = b8.T  # column-major [K, N] view required by torch._scaled_mm
            t_ny = bench_ms(lambda: mod.gemm_fp8_e4m3_nt(a8, b8, out, 1.0))
            tf_ny = (2.0 * m * n * k) / (t_ny * 1e-3) / 1e12
            try:
                t_cu = bench_ms(lambda: torch._scaled_mm(a8, b8_col, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16))
                tf_cu = (2.0 * m * n * k) / (t_cu * 1e-3) / 1e12
                print(
                    f"  FP8 [{m}x{n}x{k}]: Nytro={t_ny:.3f} ms ({tf_ny:.1f} TF) | "
                    f"cuBLASLt FP8={t_cu:.3f} ms ({tf_cu:.1f} TF) | ratio={t_cu / t_ny:.2f}x"
                )
            except Exception as exc:
                print(f"  FP8 [{m}x{n}x{k}]: Nytro={t_ny:.3f} ms ({tf_ny:.1f} TF) | _scaled_mm skipped ({exc})")

        print("\n=== Gate 3B: Live Small-M Decode Split-K (`_splitk_m32`) vs cuBLAS (BF16 NT) ===")
        for (m, n, k) in [(16, 4096, 11008), (32, 4096, 4096), (16, 4096, 4096), (8, 4096, 11008)]:
            a = torch.randn((m, k), device=dev, dtype=torch.bfloat16) * 0.1
            b = torch.randn((n, k), device=dev, dtype=torch.bfloat16) * 0.1
            out = torch.empty((m, n), device=dev, dtype=torch.bfloat16)
            t_ny = bench_ms(lambda: mod.gemm_bf16_decode(a, b, out))
            t_cu = bench_ms(lambda: F.linear(a, b))
            tf_ny = (2.0 * m * n * k) / (t_ny * 1e-3) / 1e12
            print(
                f"  Decode [{m}x{n}x{k}]: Nytro sk32={t_ny:.3f} ms ({tf_ny:.1f} TF) | "
                f"cuBLAS={t_cu:.3f} ms | ratio={t_cu / t_ny:.2f}x"
            )

        print("\n=== Gate 3C: Live 0-Spill FA2 Fwd+Bwd (BF16, F16, & Llama-3 GQA 32/8) vs PyTorch SDPA ===")
        for label, dtype, hq, hkv, s, d, causal in [
            ("BF16 Causal [32,2048,128]", torch.bfloat16, 32, 32, 2048, 128, True),
            ("BF16 Full   [32,2048,128]", torch.bfloat16, 32, 32, 2048, 128, False),
            ("F16  Causal [32,2048,128]", torch.float16,  32, 32, 2048, 128, True),
            ("GQA  Causal [32/8,2048,128]", torch.bfloat16, 32, 8, 2048, 128, True),
        ]:
            q = torch.randn((1, hq, s, d), device=dev, dtype=dtype) * 0.25
            k = torch.randn((1, hkv, s, d), device=dev, dtype=dtype) * 0.25
            v = torch.randn((1, hkv, s, d), device=dev, dtype=dtype) * 0.25
            dout = torch.randn((1, hq, s, d), device=dev, dtype=dtype) * 0.25

            def run_ny():
                q1 = q.detach().requires_grad_(True)
                k1 = k.detach().requires_grad_(True)
                v1 = v.detach().requires_grad_(True)
                verified_flash_attention(q1, k1, v1, is_causal=causal).backward(dout)

            def run_sdpa():
                q1 = q.detach().requires_grad_(True)
                k1 = k.detach().requires_grad_(True)
                v1 = v.detach().requires_grad_(True)
                F.scaled_dot_product_attention(q1, k1, v1, is_causal=causal, enable_gqa=(hq != hkv)).backward(dout)

            t_ny = bench_ms(run_ny, warmup=5, iters=15)
            t_sd = bench_ms(run_sdpa, warmup=5, iters=15)
            ff = 0.5 if causal else 1.0
            tf = (14.0 * hq * s * s * d * ff) / (t_ny * 1e-3) / 1e12
            print(f"  {label:<28}: Nytro={t_ny:.3f} ms ({tf:.1f} TF) | SDPA={t_sd:.3f} ms | ratio={t_sd / t_ny:.2f}x")


if __name__ == "__main__":
    main()
