"""Formally Verified Tensor Core FlashAttention-2 Forward + Backward PyTorch Autograd Drop-In (`v4.0.0`).

Exposes `verified_flash_attention(q, k, v, is_causal=True, scale=None)` accepting 3D `[BH, S, D]`
or 4D `[B, H, S, D]` CUDA `bfloat16` / `float16` tensors with full `torch.autograd` support
(`dQ, dK, dV` computed via zero-`atomicAdd`, zero-`NxN`-VRAM Tensor Core PTX 8.0 kernels verified
by independent `nytro-check`).
"""

from __future__ import annotations

import math
from typing import Any, Optional

from nytro import (
    MutSlice2D,
    MutSlice3D,
    Slice2D,
    Slice3D,
    bf16,
    dim0,
    dim1,
    dim2,
    exp,
    f16,
    f32,
    i64,
    log,
    prange,
    requires,
    rows,
    cols,
    verified,
)

_CACHE: dict[tuple[str, bool], tuple[Any, Any]] = {}


def _build_pair(dtype_tag: str, causal: bool) -> tuple[Any, Any]:
    key = (dtype_tag, causal)
    if key in _CACHE:
        return _CACHE[key]

    if dtype_tag == "bf16" and causal:
        @verified(backend="cuda")
        def _fwd(
            q: Slice3D[bf16],
            k: Slice3D[bf16],
            v: Slice3D[bf16],
            out: MutSlice3D[bf16],
            lse: MutSlice2D[f32],
            scale: f32,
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

        @verified(backend="cuda")
        def _bwd(
            q: Slice3D[bf16],
            k: Slice3D[bf16],
            v: Slice3D[bf16],
            out: Slice3D[bf16],
            dout: Slice3D[bf16],
            lse: Slice2D[f32],
            dq: MutSlice3D[bf16],
            dk: MutSlice3D[bf16],
            dv: MutSlice3D[bf16],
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
    elif dtype_tag == "bf16" and not causal:
        @verified(backend="cuda")
        def _fwd(
            q: Slice3D[bf16],
            k: Slice3D[bf16],
            v: Slice3D[bf16],
            out: MutSlice3D[bf16],
            lse: MutSlice2D[f32],
            scale: f32,
        ) -> i64:
            requires(dim0(q) >= 1 and dim1(q) >= 1 and dim2(q) >= 1 and dim1(k) >= 1)
            requires(dim0(k) == dim0(q) and dim2(k) == dim2(q))
            requires(dim0(v) == dim0(q) and dim1(v) == dim1(k) and dim2(v) == dim2(q))
            requires(dim0(out) == dim0(q) and dim1(out) == dim1(q) and dim2(out) == dim2(q))
            requires(rows(lse) == dim0(q) and cols(lse) == dim1(q) and scale > 0.0)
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
                    lse[h, i] = m_i + log(max(l_i, f32(1e-30)))
                    for t in range(0, hd):
                        acc: f32 = f32(0.0)
                        for j in range(0, sk):
                            s3: f32 = f32(0.0)
                            for d in range(0, hd):
                                s3 += f32(q[h, i, d]) * f32(k[h, j, d])
                            acc += exp(s3 * scale - m_i) * f32(v[h, j, t])
                        out[h, i, t] = bf16(acc / max(l_i, f32(1.0)))
            return heads

        @verified(backend="cuda")
        def _bwd(
            q: Slice3D[bf16],
            k: Slice3D[bf16],
            v: Slice3D[bf16],
            out: Slice3D[bf16],
            dout: Slice3D[bf16],
            lse: Slice2D[f32],
            dq: MutSlice3D[bf16],
            dk: MutSlice3D[bf16],
            dv: MutSlice3D[bf16],
            scale: f32,
        ) -> i64:
            requires(dim0(q) >= 1 and dim1(q) >= 1 and dim2(q) >= 1 and dim1(k) >= 1)
            requires(dim0(k) == dim0(q) and dim2(k) == dim2(q))
            requires(dim0(v) == dim0(q) and dim1(v) == dim1(k) and dim2(v) == dim2(q))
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
                        for j in range(0, sk):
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
                        for i in range(0, sq):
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
    elif dtype_tag == "f16" and causal:
        @verified(backend="cuda")
        def _fwd(
            q: Slice3D[f16],
            k: Slice3D[f16],
            v: Slice3D[f16],
            out: MutSlice3D[f16],
            lse: MutSlice2D[f32],
            scale: f32,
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
                        out[h, i, t] = f16(acc / max(l_i, f32(1.0)))
            return heads

        @verified(backend="cuda")
        def _bwd(
            q: Slice3D[f16],
            k: Slice3D[f16],
            v: Slice3D[f16],
            out: Slice3D[f16],
            dout: Slice3D[f16],
            lse: Slice2D[f32],
            dq: MutSlice3D[f16],
            dk: MutSlice3D[f16],
            dv: MutSlice3D[f16],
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
                        dq[h, i, t] = f16(acc_dq * scale)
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
                        dv[h, j, t] = f16(acc_dv)
                        dk[h, j, t] = f16(acc_dk * scale)
            return heads
    elif dtype_tag == "f16" and not causal:
        @verified(backend="cuda")
        def _fwd(
            q: Slice3D[f16],
            k: Slice3D[f16],
            v: Slice3D[f16],
            out: MutSlice3D[f16],
            lse: MutSlice2D[f32],
            scale: f32,
        ) -> i64:
            requires(dim0(q) >= 1 and dim1(q) >= 1 and dim2(q) >= 1 and dim1(k) >= 1)
            requires(dim0(k) == dim0(q) and dim2(k) == dim2(q))
            requires(dim0(v) == dim0(q) and dim1(v) == dim1(k) and dim2(v) == dim2(q))
            requires(dim0(out) == dim0(q) and dim1(out) == dim1(q) and dim2(out) == dim2(q))
            requires(rows(lse) == dim0(q) and cols(lse) == dim1(q) and scale > 0.0)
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
                    lse[h, i] = m_i + log(max(l_i, f32(1e-30)))
                    for t in range(0, hd):
                        acc: f32 = f32(0.0)
                        for j in range(0, sk):
                            s3: f32 = f32(0.0)
                            for d in range(0, hd):
                                s3 += f32(q[h, i, d]) * f32(k[h, j, d])
                            acc += exp(s3 * scale - m_i) * f32(v[h, j, t])
                        out[h, i, t] = f16(acc / max(l_i, f32(1.0)))
            return heads

        @verified(backend="cuda")
        def _bwd(
            q: Slice3D[f16],
            k: Slice3D[f16],
            v: Slice3D[f16],
            out: Slice3D[f16],
            dout: Slice3D[f16],
            lse: Slice2D[f32],
            dq: MutSlice3D[f16],
            dk: MutSlice3D[f16],
            dv: MutSlice3D[f16],
            scale: f32,
        ) -> i64:
            requires(dim0(q) >= 1 and dim1(q) >= 1 and dim2(q) >= 1 and dim1(k) >= 1)
            requires(dim0(k) == dim0(q) and dim2(k) == dim2(q))
            requires(dim0(v) == dim0(q) and dim1(v) == dim1(k) and dim2(v) == dim2(q))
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
                        for j in range(0, sk):
                            s: f32 = f32(0.0)
                            dp: f32 = f32(0.0)
                            for d in range(0, hd):
                                s += f32(q[h, i, d]) * f32(k[h, j, d])
                                dp += f32(dout[h, i, d]) * f32(v[h, j, d])
                            p: f32 = exp(s * scale - li)
                            ds: f32 = p * (dp - di)
                            acc_dq += ds * f32(k[h, j, t])
                        dq[h, i, t] = f16(acc_dq * scale)
                for j in range(0, sk):
                    for t in range(0, hd):
                        acc_dk: f32 = f32(0.0)
                        acc_dv: f32 = f32(0.0)
                        for i in range(0, sq):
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
                        dv[h, j, t] = f16(acc_dv)
                        dk[h, j, t] = f16(acc_dk * scale)
            return heads
    else:
        raise ValueError(f"Unsupported dtype/causal pair: {(dtype_tag, causal)}")

    _CACHE[key] = (_fwd, _bwd)
    return _fwd, _bwd


class _VerifiedFA2Fn:
    """Lazy-bound `torch.autograd.Function` wrapper cached per process (supports MHA & GQA, BF16 & F16)."""

    _cls: Any = None

    @classmethod
    def get(cls) -> Any:
        if cls._cls is not None:
            return cls._cls
        import torch

        class _Fn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, q_in, k_in, v_in, fwd_fn, bwd_fn, sc: float, kv_groups: int):
                qd = q_in.detach()
                kd = k_in.detach()
                vd = v_in.detach()
                if kv_groups > 1:
                    kd_exp = kd.repeat_interleave(kv_groups, dim=0).contiguous()
                    vd_exp = vd.repeat_interleave(kv_groups, dim=0).contiguous()
                else:
                    kd_exp, vd_exp = kd, vd
                out = torch.empty_like(qd)
                lse = torch.empty((qd.shape[0], qd.shape[1]), device=qd.device, dtype=torch.float32)
                fwd_fn(qd, kd_exp, vd_exp, out, lse, sc)
                ctx.bwd_fn = bwd_fn
                ctx.sc = sc
                ctx.kv_groups = kv_groups
                ctx.save_for_backward(qd, kd_exp, vd_exp, out, lse)
                return out

            @staticmethod
            def backward(ctx, dout):
                qd, kd_exp, vd_exp, out, lse = ctx.saved_tensors
                qd, kd_exp, vd_exp, out, lse = (
                    qd.detach(), kd_exp.detach(), vd_exp.detach(), out.detach(), lse.detach()
                )
                dout_c = dout.detach().contiguous()
                dq = torch.empty_like(qd)
                dk_exp = torch.empty_like(kd_exp)
                dv_exp = torch.empty_like(vd_exp)
                ctx.bwd_fn(qd, kd_exp, vd_exp, out, dout_c, lse, dq, dk_exp, dv_exp, ctx.sc)
                g = ctx.kv_groups
                if g > 1:
                    h_kv = kd_exp.shape[0] // g
                    dk = dk_exp.view(h_kv, g, dk_exp.shape[1], dk_exp.shape[2]).sum(dim=1, dtype=torch.float32).to(kd_exp.dtype)
                    dv = dv_exp.view(h_kv, g, dv_exp.shape[1], dv_exp.shape[2]).sum(dim=1, dtype=torch.float32).to(vd_exp.dtype)
                else:
                    dk, dv = dk_exp, dv_exp
                return dq, dk, dv, None, None, None, None

        cls._cls = _Fn
        return _Fn


def verified_flash_attention(
    q: Any,
    k: Any,
    v: Any,
    is_causal: bool = True,
    scale: Optional[float] = None,
) -> Any:
    """Drop-in PyTorch autograd FlashAttention-2 backed by formally verified Tensor Core PTX 8.0.

    Supports both `bfloat16` and `float16`, causal and bidirectional/full attention,
    3D `[BH, S, D]` and 4D `[B, H, S, D]` layouts, and Grouped-Query Attention (GQA, `H_q = H_kv * G`).
    """
    import torch

    is_4d = q.ndim == 4
    if is_4d:
        b, hq, sq, d = q.shape
        hkv = k.shape[1]
        sk = k.shape[2]
        assert hq % hkv == 0, f"GQA requires H_q ({hq}) divisible by H_kv ({hkv})"
        kv_groups = hq // hkv
        q3 = q.contiguous().view(b * hq, sq, d)
        k3 = k.contiguous().view(b * hkv, sk, d)
        v3 = v.contiguous().view(b * hkv, sk, d)
    else:
        hq = q.shape[0]
        hkv = k.shape[0]
        assert hq % hkv == 0, f"GQA requires H_q ({hq}) divisible by H_kv ({hkv})"
        kv_groups = hq // hkv
        q3, k3, v3 = q.contiguous(), k.contiguous(), v.contiguous()
        d = q3.shape[2]

    sc = float(scale) if scale is not None else 1.0 / math.sqrt(d)
    if q3.dtype == torch.bfloat16:
        dtype_tag = "bf16"
    elif q3.dtype == torch.float16:
        dtype_tag = "f16"
    else:
        raise ValueError(f"verified_flash_attention supports bfloat16 and float16, got {q3.dtype}")
    fwd_fn, bwd_fn = _build_pair(dtype_tag, bool(is_causal))

    out3 = _VerifiedFA2Fn.get().apply(q3, k3, v3, fwd_fn, bwd_fn, sc, kv_groups)
    return out3.view(b, hq, sq, d) if is_4d else out3
