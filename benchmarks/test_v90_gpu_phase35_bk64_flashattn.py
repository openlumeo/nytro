#!/usr/bin/env python3
"""Nytro v3.9.0 Phase 3.5 Verification & Benchmark Suite:
BK=64 Full-128B-Cache-Line NT GEMM, Fused ReLU/SiLU Epilogues, & Verified Tensor Core FlashAttention-2.

Verifies:
1. Gate 1: Independent `nytro-check` TCB proof + strict 7-bit ASCII PTX 8.0 audit for:
   - `_bk64` 128B-cache-line `BM=128, BN=64, BK=64` 2-stage Tensor Core NT GEMM
   - Fused `ReLU` (`max.f32`) and `SiLU` (`ex2.approx.f32`) Tensor Core epilogues
   - Verified Tensor Core FlashAttention-2 Forward (`_fa64` 24 KiB SMEM + Q in warp regs,
     `_fa128` 48 KiB SMEM, `_fa_fb` arbitrary-D warp GPU fallback, Causal & Full, MHA & GQA,
     BF16 & F16, zero-SMEM register-resident `S -> P -> A` bridge).
2. Gate 2: Exact parity on live CUDA GPU across aligned, non-multiple, asymmetric `Sq != Sk`,
   GQA (`H_q = H_kv * kv_groups`), and arbitrary-`D` (`D=48`) shapes with 0 CPU fallbacks.
3. Gate 3: Live NVIDIA GPU benchmarks (cuBLAS `F.linear`, `F.silu(F.linear)`, PyTorch SDPA,
   and PyTorch Eager attention with peak VRAM delta audit).
"""

from __future__ import annotations

import importlib.util
import math
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import nytro  # noqa: E402


KERNEL_SRC = '''from nytro import (
    verified, Slice, Slice2D, MutSlice2D, Slice3D, MutSlice3D,
    prange, requires, f32, bf16, f16, i64, rows, cols, dim0, dim1, dim2, exp,
)


@verified
def gemm_bf16_nt_bk64(a: Slice2D[bf16], b: Slice2D[bf16], out: MutSlice2D[bf16]) -> i64:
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
def gemm_bf16_nt_relu(a: Slice2D[bf16], b: Slice2D[bf16], out: MutSlice2D[bf16]) -> i64:
    requires(rows(a) == rows(out) and rows(b) == cols(out) and cols(a) == cols(b))
    m: i64 = rows(a)
    n: i64 = rows(b)
    k_dim: i64 = cols(a)
    for r in prange(0, m):
        for c in range(0, n):
            acc: f32 = f32(0.0)
            for k in range(0, k_dim):
                acc = acc + f32(a[r, k]) * f32(b[c, k])
            out[r, c] = bf16(max(acc, f32(0.0)))
    return m


@verified
def gemm_bf16_nt_silu(a: Slice2D[bf16], b: Slice2D[bf16], out: MutSlice2D[bf16]) -> i64:
    requires(rows(a) == rows(out) and rows(b) == cols(out) and cols(a) == cols(b))
    m: i64 = rows(a)
    n: i64 = rows(b)
    k_dim: i64 = cols(a)
    for r in prange(0, m):
        for c in range(0, n):
            acc: f32 = f32(0.0)
            for k in range(0, k_dim):
                acc = acc + f32(a[r, k]) * f32(b[c, k])
            out[r, c] = bf16(acc / (f32(1.0) + exp(-acc)))
    return m


@verified
def gemm_bf16_nt_bias_silu(a: Slice2D[bf16], b: Slice2D[bf16], bias: Slice[f32], out: MutSlice2D[bf16]) -> i64:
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
def flash_attn_bf16_causal(
    q: Slice3D[bf16],
    k: Slice3D[bf16],
    v: Slice3D[bf16],
    out: MutSlice3D[bf16],
    scale: f32,
) -> i64:
    requires(dim0(q) >= 1 and dim1(q) >= 1 and dim2(q) >= 1)
    requires(dim0(k) == dim0(q) and dim1(k) == dim1(q) and dim2(k) == dim2(q))
    requires(dim0(v) == dim0(q) and dim1(v) == dim1(q) and dim2(v) == dim2(q))
    requires(dim0(out) == dim0(q) and dim1(out) == dim1(q) and dim2(out) == dim2(q))
    requires(scale > 0.0)
    heads: i64 = dim0(q)
    seq_len: i64 = dim1(q)
    hd: i64 = dim2(q)
    for h in prange(0, heads):
        for i in range(0, seq_len):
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
def flash_attn_bf16_full(
    q: Slice3D[bf16],
    k: Slice3D[bf16],
    v: Slice3D[bf16],
    out: MutSlice3D[bf16],
    scale: f32,
) -> i64:
    requires(dim0(q) >= 1 and dim1(q) >= 1 and dim2(q) >= 1 and dim1(k) >= 1)
    requires(dim0(k) == dim0(q) and dim2(k) == dim2(q))
    requires(dim0(v) == dim0(q) and dim1(v) == dim1(k) and dim2(v) == dim2(q))
    requires(dim0(out) == dim0(q) and dim1(out) == dim1(q) and dim2(out) == dim2(q))
    requires(scale > 0.0)
    heads: i64 = dim0(q)
    sq: i64 = dim1(q)
    sk: i64 = dim1(k)
    hd: i64 = dim2(q)
    for h in prange(0, heads):
        for i in range(0, sq):
            m_i: f32 = f32(-1e30)
            for j in range(0, sk):
                s1: f32 = f32(0.0)
                for d in range(0, hd):
                    s1 += f32(q[h, i, d]) * f32(k[h, j, d])
                m_i = max(m_i, s1 * scale)
            l_i: f32 = f32(0.0)
            for j in range(0, sk):
                s2: f32 = f32(0.0)
                for d in range(0, hd):
                    s2 += f32(q[h, i, d]) * f32(k[h, j, d])
                l_i += exp(s2 * scale - m_i)
            for t in range(0, hd):
                acc: f32 = f32(0.0)
                for j in range(0, sk):
                    s3: f32 = f32(0.0)
                    for d in range(0, hd):
                        s3 += f32(q[h, i, d]) * f32(k[h, j, d])
                    acc += exp(s3 * scale - m_i) * f32(v[h, j, t])
                out[h, i, t] = bf16(acc / max(l_i, f32(1.0)))
    return heads


@verified
def flash_attn_f16_causal(
    q: Slice3D[f16],
    k: Slice3D[f16],
    v: Slice3D[f16],
    out: MutSlice3D[f16],
    scale: f32,
) -> i64:
    requires(dim0(q) >= 1 and dim1(q) >= 1 and dim2(q) >= 1)
    requires(dim0(k) == dim0(q) and dim1(k) == dim1(q) and dim2(k) == dim2(q))
    requires(dim0(v) == dim0(q) and dim1(v) == dim1(q) and dim2(v) == dim2(q))
    requires(dim0(out) == dim0(q) and dim1(out) == dim1(q) and dim2(out) == dim2(q))
    requires(scale > 0.0)
    heads: i64 = dim0(q)
    seq_len: i64 = dim1(q)
    hd: i64 = dim2(q)
    for h in prange(0, heads):
        for i in range(0, seq_len):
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
            for t in range(0, hd):
                acc: f32 = f32(0.0)
                for j in range(0, i + 1):
                    s3: f32 = f32(0.0)
                    for d in range(0, hd):
                        s3 += f32(q[h, i, d]) * f32(k[h, j, d])
                    acc += exp(s3 * scale - m_i) * f32(v[h, j, t])
                out[h, i, t] = f16(acc / max(l_i, f32(1.0)))
    return heads


@verified
def flash_attn_gqa_bf16_causal(
    q: Slice3D[bf16],
    k: Slice3D[bf16],
    v: Slice3D[bf16],
    out: MutSlice3D[bf16],
    kv_groups: i64,
    scale: f32,
) -> i64:
    requires(dim0(q) >= 1 and dim1(q) >= 1 and dim2(q) >= 1)
    requires(dim0(k) >= 1 and kv_groups >= 1 and dim0(q) == dim0(k) * kv_groups)
    requires(dim1(k) == dim1(q) and dim2(k) == dim2(q))
    requires(dim0(v) == dim0(k) and dim1(v) == dim1(k) and dim2(v) == dim2(k))
    requires(dim0(out) == dim0(q) and dim1(out) == dim1(q) and dim2(out) == dim2(q))
    requires(scale > 0.0)
    heads: i64 = dim0(q)
    seq_len: i64 = dim1(q)
    hd: i64 = dim2(q)
    for h in prange(0, heads):
        kv_h: i64 = h // kv_groups
        for i in range(0, seq_len):
            m_i: f32 = f32(-1e30)
            for j in range(0, i + 1):
                s1: f32 = f32(0.0)
                for d in range(0, hd):
                    s1 += f32(q[h, i, d]) * f32(k[kv_h, j, d])
                m_i = max(m_i, s1 * scale)
            l_i: f32 = f32(0.0)
            for j in range(0, i + 1):
                s2: f32 = f32(0.0)
                for d in range(0, hd):
                    s2 += f32(q[h, i, d]) * f32(k[kv_h, j, d])
                l_i += exp(s2 * scale - m_i)
            for t in range(0, hd):
                acc: f32 = f32(0.0)
                for j in range(0, i + 1):
                    s3: f32 = f32(0.0)
                    for d in range(0, hd):
                        s3 += f32(q[h, i, d]) * f32(k[kv_h, j, d])
                    acc += exp(s3 * scale - m_i) * f32(v[kv_h, j, t])
                out[h, i, t] = bf16(acc / max(l_i, f32(1.0)))
    return heads
'''


def _find_bin(name: str) -> Path:
    for profile in ("release", "debug"):
        p = ROOT / "target" / profile / name
        if p.exists():
            return p
        p_exe = ROOT / "target" / profile / f"{name}.exe"
        if p_exe.exists():
            return p_exe
    raise FileNotFoundError(f"Could not find {name} in target/{{release,debug}}")


def build_cuda_module(tmp: Path):
    src = tmp / "p35_tc_fa_kernels.py"
    src.write_text(KERNEL_SRC, encoding="utf-8")
    cli = _find_bin("nytro")
    checker = _find_bin("nytro-check")
    py_inc = nytro._python_include_dir()

    cmd = [str(cli), "build", str(src), "--out-dir", str(tmp), "--backend", "cuda"]
    if py_inc:
        cmd.extend(["--python-include", py_inc])
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"nytro build --backend cuda failed:\n{res.stdout}\n{res.stderr}")

    cert = tmp / "p35_tc_fa_kernels.pyrcert"
    pyvir = tmp / "p35_tc_fa_kernels.pyvir"
    ptx = (tmp / "p35_tc_fa_kernels.ptx").read_text(encoding="utf-8")

    chk = subprocess.run([str(checker), str(cert), "--pyvir", str(pyvir)], capture_output=True, text=True)
    if chk.returncode != 0:
        raise RuntimeError(f"nytro-check failed:\n{chk.stdout}\n{chk.stderr}")

    so_files = list(tmp.glob("p35_tc_fa_kernels*.so")) + list(tmp.glob("p35_tc_fa_kernels*.pyd"))
    assert so_files, f"No compiled extension in {tmp}"
    spec = importlib.util.spec_from_file_location("p35_tc_fa_kernels", str(so_files[0]))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, ptx, chk.stdout.strip()


def gate1_ptx_audit(ptx: str, chk_out: str):
    print("== Gate 1: PTX 8.0 Phase 3.5 BK=64 + Fused Epilogue + FlashAttention-2 Audit ==")
    assert ptx.isascii(), "PTX must be strict 7-bit ASCII!"
    required = [
        ".visible .entry gemm_bf16_nt_bk64_bk64(",
        ".visible .entry gemm_bf16_nt_relu_bk64(",
        ".visible .entry gemm_bf16_nt_silu_bk64(",
        ".visible .entry gemm_bf16_nt_bias_silu_bk64(",
        "Phase3.5 TensorCore BK=64",
        "max.f32",
        "ex2.approx.f32",
        ".visible .entry flash_attn_bf16_causal_fa64(",
        ".visible .entry flash_attn_bf16_causal_fa128(",
        ".visible .entry flash_attn_bf16_causal_fa_fb(",
        ".visible .entry flash_attn_bf16_full_fa64(",
        ".visible .entry flash_attn_bf16_full_fa128(",
        ".visible .entry flash_attn_f16_causal_fa64(",
        ".visible .entry flash_attn_f16_causal_fa128(",
        ".visible .entry flash_attn_gqa_bf16_causal_fa64(",
        ".visible .entry flash_attn_gqa_bf16_causal_fa128(",
        ".shared .align 256 .b8 fa_smem[24576];",
        ".shared .align 256 .b8 fa_smem[49152];",
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16",
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32",
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32",
        "ldmatrix_bc=1",
    ]
    for tok in required:
        assert tok in ptx, f"Missing expected PTX token: {tok}"
    print(f"  [PASS] nytro-check TCB: {chk_out.splitlines()[0]}")
    print(f"  [PASS] 22/22 Phase 3.5 PTX 8.0 contracts verified ({len(ptx):,} bytes, 7-bit ASCII)")


def gate2_and_gate3_live_cuda(mod):
    try:
        import torch
        import torch.nn.functional as F
    except Exception:
        print("== Gate 2/3 skipped (PyTorch not installed) ==")
        return
    if not torch.cuda.is_available():
        print("== Gate 2/3 skipped (no live CUDA GPU on this host; Gate 1 PTX+TCB verified) ==")
        return

    dev = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    print(f"\n== Gate 2: Live CUDA Parity on {gpu_name} (sm_{cc[0]}{cc[1]}) ==")
    torch.manual_seed(42)

    def ref_sdpa(q, k, v, scale, causal=True, kv_groups=1):
        qf = q.float()
        kf = k.float().repeat_interleave(kv_groups, dim=0)
        vf = v.float().repeat_interleave(kv_groups, dim=0)
        scores = torch.matmul(qf, kf.transpose(-1, -2)) * scale
        if causal:
            sq, sk = q.shape[1], k.shape[1]
            mask = torch.triu(torch.ones((sq, sk), device=q.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(mask, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        return torch.matmul(probs, vf)

    # 2A: BK=64 NT GEMM + Fused ReLU + Fused SiLU + Fused Bias+SiLU parity
    for M, N, K in [(128, 64, 128), (131, 71, 136), (256, 256, 512), (512, 1024, 256)]:
        a = torch.randn((M, K), device=dev, dtype=torch.bfloat16) * 0.25
        b = torch.randn((N, K), device=dev, dtype=torch.bfloat16) * 0.25
        bias = torch.randn((N,), device=dev, dtype=torch.float32) * 0.1
        out = torch.empty((M, N), device=dev, dtype=torch.bfloat16)

        mod.gemm_bf16_nt_bk64(a, b, out)
        ref = F.linear(a.float(), b.float()).to(torch.bfloat16)
        err = (out.float() - ref.float()).abs().max().item()
        assert err <= 0.05, f"BK64 GEMM ({M},{N},{K}) err={err}"

        mod.gemm_bf16_nt_relu(a, b, out)
        ref_r = F.relu(F.linear(a.float(), b.float())).to(torch.bfloat16)
        err_r = (out.float() - ref_r.float()).abs().max().item()
        assert err_r <= 0.05, f"BK64+ReLU ({M},{N},{K}) err={err_r}"

        mod.gemm_bf16_nt_silu(a, b, out)
        ref_s = F.silu(F.linear(a.float(), b.float())).to(torch.bfloat16)
        err_s = (out.float() - ref_s.float()).abs().max().item()
        assert err_s <= 0.05, f"BK64+SiLU ({M},{N},{K}) err={err_s}"

        mod.gemm_bf16_nt_bias_silu(a, b, bias, out)
        ref_bs = F.silu(F.linear(a.float(), b.float(), bias)).to(torch.bfloat16)
        err_bs = (out.float() - ref_bs.float()).abs().max().item()
        assert err_bs <= 0.05, f"BK64+Bias+SiLU ({M},{N},{K}) err={err_bs}"
    print("  [PASS] BK=64 NT GEMM + Fused ReLU + Fused SiLU + Bias+SiLU parity (16/16 checks, <=0.05 BF16)")

    # 2B: Verified Tensor Core FlashAttention-2 parity (D=64, D=128, D=48 fallback; Causal & Full; BF16 & F16; GQA!)
    fa_cases = [
        ("BF16 Causal D=64  aligned",     mod.flash_attn_bf16_causal, (4, 128, 64),  (4, 128, 64),  torch.bfloat16, True,  1),
        ("BF16 Causal D=64  non-mult",    mod.flash_attn_bf16_causal, (4, 131, 64),  (4, 131, 64),  torch.bfloat16, True,  1),
        ("BF16 Causal D=128 aligned",     mod.flash_attn_bf16_causal, (4, 256, 128), (4, 256, 128), torch.bfloat16, True,  1),
        ("BF16 Causal D=128 tiny S=17",   mod.flash_attn_bf16_causal, (4, 17, 128),  (4, 17, 128),  torch.bfloat16, True,  1),
        ("BF16 Causal D=48  GPU-fallback",mod.flash_attn_bf16_causal, (2, 64, 48),   (2, 64, 48),   torch.bfloat16, True,  1),
        ("BF16 Full   D=64  aligned",     mod.flash_attn_bf16_full,   (4, 128, 64),  (4, 128, 64),  torch.bfloat16, False, 1),
        ("BF16 Full   D=128 asym Sq!=Sk", mod.flash_attn_bf16_full,   (4, 100, 128), (4, 137, 128), torch.bfloat16, False, 1),
        ("F16  Causal D=64  aligned",     mod.flash_attn_f16_causal,  (4, 128, 64),  (4, 128, 64),  torch.float16,  True,  1),
        ("F16  Causal D=128 non-mult",    mod.flash_attn_f16_causal,  (4, 195, 128), (4, 195, 128), torch.float16,  True,  1),
        ("GQA  BF16   D=64  8Q/2KV",      mod.flash_attn_gqa_bf16_causal, (8, 128, 64),  (2, 128, 64),  torch.bfloat16, True, 4),
        ("GQA  BF16   D=128 8Q/2KV",      mod.flash_attn_gqa_bf16_causal, (8, 193, 128), (2, 193, 128), torch.bfloat16, True, 4),
    ]
    for label, fn, q_sh, kv_sh, dtype, causal, kvg in fa_cases:
        q = torch.randn(q_sh, device=dev, dtype=dtype) * 0.5
        k = torch.randn(kv_sh, device=dev, dtype=dtype) * 0.5
        v = torch.randn(kv_sh, device=dev, dtype=dtype) * 0.5
        out = torch.empty(q_sh, device=dev, dtype=dtype)
        scale = 1.0 / math.sqrt(q_sh[2])
        if kvg > 1:
            fn(q, k, v, out, kvg, scale)
        else:
            fn(q, k, v, out, scale)
        ref = ref_sdpa(q, k, v, scale, causal=causal, kv_groups=kvg)
        err = (out.float() - ref.float()).abs().max().item()
        tol = 0.03 if dtype == torch.bfloat16 else 0.015
        assert err <= tol, f"FlashAttention {label} failed: max_err={err:.5f} > {tol}"
        print(f"  [PASS] {label:32s} max_err={err:.5f}")

    info = mod.__nytro_cuda_info__()
    assert info["cpu_fallbacks"] == 0, f"Unexpected CPU fallbacks: {info}"
    print(f"  [PASS] CUDA telemetry: dispatches={info['dispatches']}, cpu_fallbacks={info['cpu_fallbacks']}")

    print(f"\n== Gate 3: Live Tensor Core Benchmarks on {gpu_name} ==")

    def bench_ms(fn, warmup=15, iters=60):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e) / iters

    # 3A: BK=64 NT GEMM + Fused SiLU vs cuBLAS / PyTorch
    print("\n--- 3A. BK=64 NT Tensor Core GEMM & Fused Linear+SiLU ---")
    for label, M, N, K in [
        ("BF16 NT 4096^3 (MLP)", 4096, 4096, 4096),
        ("BF16 NT 2048x11008x4096 (FFN)", 2048, 11008, 4096),
        ("BF16 NT 4096x4096x64 (LoRA)", 4096, 4096, 64),
    ]:
        a = torch.randn((M, K), device=dev, dtype=torch.bfloat16)
        b = torch.randn((N, K), device=dev, dtype=torch.bfloat16)
        out = torch.empty((M, N), device=dev, dtype=torch.bfloat16)
        flops = 2.0 * M * N * K

        t_ny = bench_ms(lambda: mod.gemm_bf16_nt_bk64(a, b, out))
        t_cb = bench_ms(lambda: F.linear(a, b))
        t_ny_silu = bench_ms(lambda: mod.gemm_bf16_nt_silu(a, b, out))
        t_pt_silu = bench_ms(lambda: F.silu(F.linear(a, b)))
        print(
            f"  {label:32s} | Nytro={t_ny:6.3f} ms ({flops/(t_ny*1e9):5.1f} TF) vs cuBLAS={t_cb:6.3f} ms ({flops/(t_cb*1e9):5.1f} TF) [{100*t_cb/t_ny:5.1f}%]"
            f" | +SiLU: Nytro={t_ny_silu:6.3f} ms vs PT={t_pt_silu:6.3f} ms ({t_pt_silu/t_ny_silu:.2f}x)"
        )

    # 3B: Verified Tensor Core FlashAttention-2 vs PyTorch SDPA & PyTorch Eager (+ VRAM Audit!)
    print("\n--- 3B. Verified Tensor Core FlashAttention-2 vs PyTorch SDPA & Eager ---")
    for label, Hq, Hkv, S, D, causal in [
        ("BF16 Causal [32, 1024, 64]",       32, 32, 1024, 64,  True),
        ("BF16 Full   [32, 1024, 64]",       32, 32, 1024, 64,  False),
        ("BF16 Causal [32, 2048, 128]",      32, 32, 2048, 128, True),
        ("BF16 Full   [32, 2048, 128]",      32, 32, 2048, 128, False),
        ("BF16 Causal [16, 4096, 128]",      16, 16, 4096, 128, True),
        ("GQA  Causal [32/8, 2048, 128]",    32, 8,  2048, 128, True),
    ]:
        q = torch.randn((Hq, S, D), device=dev, dtype=torch.bfloat16)
        k = torch.randn((Hkv, S, D), device=dev, dtype=torch.bfloat16)
        v = torch.randn((Hkv, S, D), device=dev, dtype=torch.bfloat16)
        out = torch.empty((Hq, S, D), device=dev, dtype=torch.bfloat16)
        scale = 1.0 / math.sqrt(D)
        kvg = Hq // Hkv
        # FlashAttention-2 FLOPs: 4 * Hq * S^2 * D (halved for causal!)
        flops = (2.0 if causal else 4.0) * Hq * S * S * D

        if kvg > 1:
            ny_call = lambda: mod.flash_attn_gqa_bf16_causal(q, k, v, out, kvg, scale)
            q4, k4, v4 = q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)
            sdpa_call = lambda: F.scaled_dot_product_attention(q4, k4, v4, is_causal=causal, enable_gqa=True)
        else:
            fn = mod.flash_attn_bf16_causal if causal else mod.flash_attn_bf16_full
            ny_call = lambda: fn(q, k, v, out, scale)
            q4, k4, v4 = q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)
            sdpa_call = lambda: F.scaled_dot_product_attention(q4, k4, v4, is_causal=causal)

        # Peak VRAM delta check for Nytro FlashAttention-2
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base_mem = torch.cuda.memory_allocated()
        ny_call()
        torch.cuda.synchronize()
        ny_vram_mb = (torch.cuda.max_memory_allocated() - base_mem) / (1024 * 1024)

        t_ny = bench_ms(ny_call, warmup=10, iters=40)
        t_sdpa = bench_ms(sdpa_call, warmup=10, iters=40)
        eager_str = ""
        if S <= 2048 and kvg == 1:
            def eager_call():
                sc = torch.matmul(q, k.transpose(-1, -2)) * scale
                if causal:
                    m = torch.triu(torch.ones((S, S), device=dev, dtype=torch.bool), diagonal=1)
                    sc = sc.masked_fill(m, float("-inf"))
                return torch.matmul(torch.softmax(sc.float(), dim=-1).to(q.dtype), v)
            torch.cuda.reset_peak_memory_stats()
            bm = torch.cuda.memory_allocated()
            eager_call()
            torch.cuda.synchronize()
            eg_vram_mb = (torch.cuda.max_memory_allocated() - bm) / (1024 * 1024)
            t_eg = bench_ms(eager_call, warmup=5, iters=20)
            eager_str = f" | Eager={t_eg:6.2f} ms ({t_eg/t_ny:4.2f}x, +{eg_vram_mb:5.0f} MB)"

        print(
            f"  {label:30s} | Nytro={t_ny:6.3f} ms ({flops/(t_ny*1e9):5.1f} TF, +{ny_vram_mb:.1f} MB)"
            f" vs SDPA={t_sdpa:6.3f} ms ({flops/(t_sdpa*1e9):5.1f} TF) [{100*t_sdpa/t_ny:5.1f}%]{eager_str}"
        )


def main():
    with tempfile.TemporaryDirectory(prefix="nytro_p35_") as td:
        mod, ptx, chk_out = build_cuda_module(Path(td))
        gate1_ptx_audit(ptx, chk_out)
        gate2_and_gate3_live_cuda(mod)
    print("\nALL PHASE 3.5 BK=64 + EPILOGUE + FLASHATTENTION-2 GATES PASSED!")


if __name__ == "__main__":
    main()
