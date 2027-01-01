"""Pre-verified Bit-Exact GGUF Encoders & CPU Dequantizers (`nytro.stdlib.gguf`).

Targets Unsloth's two hottest CPU GGUF bottlenecks with zero `g++`/MSVC runtime
compilation and zero 10s TorchInductor warmups:
  - `unsloth/models/gguf_requant.py` (6 GGML requantizers: `Q4_0`, `Q4_1`, `Q8_0`,
    `Q4_K`, `Q5_K`, `Q6_K`) — exact left-to-right `f32` sums, IEEE `f32` division,
    round-half-to-even for K-quants, `roundf` half-away-from-zero for `Q8_0`,
    unfused multiply-then-add on `Q4_0`/`Q4_1`, `+0.0` canonicalization, and
    subnormal `d` non-finite clamping.
  - `unsloth/kernels/gguf_reference.py` (6 core CPU GGUF dequantizers: `Q4_0`,
    `Q4_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`) — parallel `prange` 2D row-disjoint
    block unpackers emitting exact `f32` tensors with zero temporary tensor churn.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

from nytro import (
    LocalArray,
    MutSlice2D,
    Slice2D,
    cols,
    ensures,
    f32,
    f32_to_u32,
    f64,
    finite,
    i32,
    i64,
    isfinite,
    local_array,
    prange,
    requires,
    rows,
    sqrt,
    u32,
    u32_to_f32,
    u8,
    verified,
)

GGML_Q4_0 = 2
GGML_Q4_1 = 3
GGML_Q8_0 = 8
GGML_Q4_K = 12
GGML_Q5_K = 13
GGML_Q6_K = 14

BLOCK_SPECS = {
    GGML_Q4_0: (32, 18),
    GGML_Q4_1: (32, 20),
    GGML_Q8_0: (32, 34),
    GGML_Q4_K: (256, 144),
    GGML_Q5_K: (256, 176),
    GGML_Q6_K: (256, 210),
}

__all__ = [
    "GGML_Q4_0",
    "GGML_Q4_1",
    "GGML_Q8_0",
    "GGML_Q4_K",
    "GGML_Q5_K",
    "GGML_Q6_K",
    "BLOCK_SPECS",
    "get_quantize_q4_0_f32",
    "get_quantize_q4_1_f32",
    "get_quantize_q8_0_f32",
    "get_quantize_q4_k_f32",
    "get_quantize_q5_k_f32",
    "get_quantize_q6_k_f32",
    "get_dequantize_q4_0_u8",
    "get_dequantize_q4_1_u8",
    "get_dequantize_q8_0_u8",
    "get_dequantize_q4_k_u8",
    "get_dequantize_q5_k_u8",
    "get_dequantize_q6_k_u8",
    "quantize_rows",
    "dequantize_rows",
]


# ---------------------------------------------------------------------------
# Pure Verified Auto-Inlined IEEE-754 Helpers (lazy `@lru_cache`, zero import cost)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _get_gguf_helpers() -> Any:
    @verified
    def gguf_f32_to_f16_bits(val: f32) -> i64:
        """Bit-exact IEEE-754 float32 -> float16 (round-half-to-even, subnormals, inf/nan)."""
        bits: i64 = i64(f32_to_u32(val))
        sign: i64 = (bits >> 16) & 32768
        exp32: i64 = (bits >> 23) & 255
        mant32: i64 = bits & 8388607
        if exp32 == 255:
            if mant32 == 0:
                return sign | 31744
            return sign | 32256 | (mant32 >> 13)
        exp16: i64 = exp32 - 127 + 15
        if exp16 >= 31:
            return sign | 31744
        if exp16 <= 0:
            if exp16 < -10:
                return sign
            mant: i64 = mant32 | 8388608
            shift: i64 = 14 - exp16
            if shift < 14:
                shift = 14
            if shift > 24:
                shift = 24
            half: i64 = 1 << (shift - 1)
            rem: i64 = mant & ((1 << shift) - 1)
            q: i64 = mant >> shift
            if rem > half or (rem == half and (q & 1) != 0):
                q = q + 1
            return sign | q
        q_n: i64 = mant32 >> 13
        rem_n: i64 = mant32 & 8191
        if rem_n > 4096 or (rem_n == 4096 and (q_n & 1) != 0):
            q_n = q_n + 1
            if q_n >= 1024:
                q_n = 0
                exp16 = exp16 + 1
                if exp16 >= 31:
                    return sign | 31744
        return sign | (exp16 << 10) | q_n

    @verified
    def gguf_f16_bits_to_f32(h_in: i64) -> f32:
        """Bit-exact IEEE-754 float16 (u16 bits in i64) -> float32."""
        h: i64 = h_in & 65535
        sign: i64 = ((h >> 15) & 1) << 31
        exp16: i64 = (h >> 10) & 31
        mant16: i64 = h & 1023
        if exp16 == 0:
            if mant16 == 0:
                return u32_to_f32(u32(sign))
            v: f32 = f32(mant16) * f32(5.960464477539063e-08)
            if (h & 32768) != 0:
                return -v
            return v
        if exp16 == 31:
            if mant16 == 0:
                return u32_to_f32(u32(sign | 2139095040))
            return u32_to_f32(u32(sign | 2143289344))
        exp32: i64 = (exp16 + 112) << 23
        mant32: i64 = mant16 << 13
        return u32_to_f32(u32(sign | exp32 | mant32))

    @verified
    def gguf_nearest_int_even_f32(x: f32) -> i64:
        """Exact round-half-to-even (matches `torch.round` & ggml `nearest_int`)."""
        xc: f32 = x
        if isnan(xc):
            xc = f32(0.0)
        if xc > f32(1000000.0):
            xc = f32(1000000.0)
        if xc < f32(-1000000.0):
            xc = f32(-1000000.0)
        t: i64 = i64(xc)
        if t > 1000000:
            t = 1000000
        if t < -1000000:
            t = -1000000
        diff: f32 = xc - f32(t)
        if diff > f32(0.5):
            return t + 1
        if diff < f32(-0.5):
            return t - 1
        if diff == f32(0.5):
            if (t & 1) != 0:
                return t + 1
            return t
        if diff == f32(-0.5):
            if (t & 1) != 0:
                return t - 1
            return t
        return t

    @verified
    def gguf_round_half_away_f32(x: f32) -> i64:
        """Exact `roundf` half-away-from-zero (matches ggml Q8_0)."""
        xc: f32 = x
        if isnan(xc):
            xc = f32(0.0)
        if xc > f32(1000000.0):
            xc = f32(1000000.0)
        if xc < f32(-1000000.0):
            xc = f32(-1000000.0)
        if xc >= f32(0.0):
            t: i64 = i64(xc + f32(0.5))
            if t > 1000001:
                t = 1000001
            if t < 0:
                t = 0
            return t
        t2: i64 = i64((-xc) + f32(0.5))
        if t2 > 1000001:
            t2 = 1000001
        if t2 < 0:
            t2 = 0
        return -t2

    return (gguf_f32_to_f16_bits, gguf_f16_bits_to_f32, gguf_nearest_int_even_f32, gguf_round_half_away_f32)


# ---------------------------------------------------------------------------
# 1. Verified Bit-Exact GGUF Encoders (2D block-row disjoint `prange`)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def get_quantize_q4_0_f32() -> Any:
    """Verified `prange` Q4_0 encoder (`(n_blocks, 32)` f32 -> `(n_blocks, 18)` u8)."""

    @verified(helpers=_get_gguf_helpers(), strict_fp=True)
    def gguf_quantize_q4_0_f32(x: Slice2D[f32], out: MutSlice2D[u8]) -> i64:
        requires(rows(x) >= 1)
        requires(rows(x) <= 10000000)
        requires(cols(x) == 32)
        requires(rows(out) == rows(x))
        requires(cols(out) == 18)
        requires(finite(x))
        ensures(result == rows(x))
        nb: i64 = rows(x)
        for b in prange(0, nb):
            amax: f32 = f32(-1.0)
            extremum: f32 = f32(0.0)
            for j in range(0, 32):
                v: f32 = x[b, j]
                av: f32 = abs(v)
                if av > amax:
                    amax = av
                    extremum = v
            if extremum == f32(0.0):
                extremum = f32(0.0)
            d: f32 = extremum / f32(-8.0)
            inv_d: f32 = f32(0.0)
            if d > f32(0.0):
                inv_d = f32(1.0) / d
            elif d < f32(0.0):
                inv_d = f32(1.0) / d
            h16: i64 = gguf_f32_to_f16_bits(d)
            out[b, 0] = u8(h16 & 255)
            out[b, 1] = u8((h16 >> 8) & 255)
            for j in range(0, 16):
                p0: f32 = x[b, j] * inv_d
                s0: f32 = p0 + f32(8.5)
                if not isfinite(s0):
                    s0 = f32(0.0)
                if s0 < f32(0.0):
                    s0 = f32(0.0)
                if s0 > f32(15.0):
                    s0 = f32(15.0)
                q0: i64 = i64(s0)
                p1: f32 = x[b, j + 16] * inv_d
                s1: f32 = p1 + f32(8.5)
                if not isfinite(s1):
                    s1 = f32(0.0)
                if s1 < f32(0.0):
                    s1 = f32(0.0)
                if s1 > f32(15.0):
                    s1 = f32(15.0)
                q1: i64 = i64(s1)
                out[b, 2 + j] = u8(q0 | (q1 << 4))
        return nb

    return gguf_quantize_q4_0_f32


@lru_cache(maxsize=1)
def get_quantize_q4_1_f32() -> Any:
    """Verified `prange` Q4_1 encoder (`(n_blocks, 32)` f32 -> `(n_blocks, 20)` u8)."""

    @verified(helpers=_get_gguf_helpers(), strict_fp=True)
    def gguf_quantize_q4_1_f32(x: Slice2D[f32], out: MutSlice2D[u8]) -> i64:
        requires(rows(x) >= 1)
        requires(rows(x) <= 10000000)
        requires(cols(x) == 32)
        requires(rows(out) == rows(x))
        requires(cols(out) == 20)
        requires(finite(x))
        ensures(result == rows(x))
        nb: i64 = rows(x)
        for b in prange(0, nb):
            vmin: f32 = x[b, 0]
            vmax: f32 = vmin
            for j in range(1, 32):
                v: f32 = x[b, j]
                if v < vmin:
                    vmin = v
                if v > vmax:
                    vmax = v
            d: f32 = (vmax - vmin) / f32(15.0)
            inv_d: f32 = f32(0.0)
            if d > f32(0.0):
                inv_d = f32(1.0) / d
            elif d < f32(0.0):
                inv_d = f32(1.0) / d
            hd: i64 = gguf_f32_to_f16_bits(d)
            hm: i64 = gguf_f32_to_f16_bits(vmin)
            out[b, 0] = u8(hd & 255)
            out[b, 1] = u8((hd >> 8) & 255)
            out[b, 2] = u8(hm & 255)
            out[b, 3] = u8((hm >> 8) & 255)
            for j in range(0, 16):
                p0: f32 = (x[b, j] - vmin) * inv_d
                s0: f32 = p0 + f32(0.5)
                if not isfinite(s0):
                    s0 = f32(0.0)
                if s0 < f32(0.0):
                    s0 = f32(0.0)
                if s0 > f32(15.0):
                    s0 = f32(15.0)
                q0: i64 = i64(s0)
                p1: f32 = (x[b, j + 16] - vmin) * inv_d
                s1: f32 = p1 + f32(0.5)
                if not isfinite(s1):
                    s1 = f32(0.0)
                if s1 < f32(0.0):
                    s1 = f32(0.0)
                if s1 > f32(15.0):
                    s1 = f32(15.0)
                q1: i64 = i64(s1)
                out[b, 4 + j] = u8(q0 | (q1 << 4))
        return nb

    return gguf_quantize_q4_1_f32


@lru_cache(maxsize=1)
def get_quantize_q8_0_f32() -> Any:
    """Verified `prange` Q8_0 encoder (`(n_blocks, 32)` f32 -> `(n_blocks, 34)` u8)."""

    @verified(helpers=_get_gguf_helpers(), strict_fp=True)
    def gguf_quantize_q8_0_f32(x: Slice2D[f32], out: MutSlice2D[u8]) -> i64:
        requires(rows(x) >= 1)
        requires(rows(x) <= 10000000)
        requires(cols(x) == 32)
        requires(rows(out) == rows(x))
        requires(cols(out) == 34)
        requires(finite(x))
        ensures(result == rows(x))
        nb: i64 = rows(x)
        for b in prange(0, nb):
            amax: f32 = f32(0.0)
            for j in range(0, 32):
                av: f32 = abs(x[b, j])
                if av > amax:
                    amax = av
            d: f32 = amax / f32(127.0)
            inv_d: f32 = f32(0.0)
            if d > f32(0.0):
                inv_d = f32(1.0) / d
            elif d < f32(0.0):
                inv_d = f32(1.0) / d
            h16: i64 = gguf_f32_to_f16_bits(d)
            out[b, 0] = u8(h16 & 255)
            out[b, 1] = u8((h16 >> 8) & 255)
            for j in range(0, 32):
                s: f32 = x[b, j] * inv_d
                if not isfinite(s):
                    s = f32(0.0)
                q: i64 = gguf_round_half_away_f32(s)
                if q < -128:
                    q = -128
                if q > 127:
                    q = 127
                out[b, 2 + j] = u8(q & 255)
        return nb

    return gguf_quantize_q8_0_f32


@lru_cache(maxsize=1)
def get_quantize_q4_k_f32() -> Any:
    """Verified `prange` bit-exact Q4_K encoder (`(n_blocks, 256)` f32 -> `(n_blocks, 144)` u8)."""

    @verified(helpers=_get_gguf_helpers(), strict_fp=True)
    def gguf_quantize_q4_k_f32(x: Slice2D[f32], out: MutSlice2D[u8]) -> i64:
        requires(rows(x) >= 1)
        requires(rows(x) <= 2000000)
        requires(cols(x) == 256)
        requires(rows(out) == rows(x))
        requires(cols(out) == 144)
        requires(finite(x))
        ensures(result == rows(x))
        nb: i64 = rows(x)
        for b in prange(0, nb):
            scales: LocalArray[f32, 8] = local_array(f32, 8)
            mins: LocalArray[f32, 8] = local_array(f32, 8)
            ls: LocalArray[i32, 8] = local_array(i32, 8)
            lm: LocalArray[i32, 8] = local_array(i32, 8)
            lv: LocalArray[i32, 256] = local_array(i32, 256)
            laux: LocalArray[i32, 32] = local_array(i32, 32)
            w: LocalArray[f32, 32] = local_array(f32, 32)
            xv: LocalArray[f32, 32] = local_array(f32, 32)

            for sb in range(0, 8):
                sbase: i64 = sb * 32
                sum_sq: f32 = f32(0.0)
                lo: f32 = f32(0.0)
                hi: f32 = x[b, sbase]
                for j in range(0, 32):
                    val: f32 = x[b, sbase + j]
                    xv[j] = val
                    sum_sq = sum_sq + val * val
                    if val < lo:
                        lo = val
                    if val > hi:
                        hi = val
                av_x: f32 = f32(sqrt(f64(sum_sq / f32(32.0))))
                sum_w: f32 = f32(0.0)
                sum_x: f32 = f32(0.0)
                for j in range(0, 32):
                    wj: f32 = av_x + abs(xv[j])
                    w[j] = wj
                    sum_w = sum_w + wj
                    sum_x = sum_x + wj * xv[j]
                if hi == lo:
                    scales[sb] = f32(0.0)
                    mins[sb] = -lo
                    for j in range(0, 32):
                        lv[sbase + j] = i32(0)
                else:
                    span: f32 = hi - lo
                    iscale: f32 = f32(0.0)
                    sc: f32 = f32(0.0)
                    if span > f32(0.0):
                        iscale = f32(15.0) / span
                        if iscale > f32(0.0):
                            sc = f32(1.0) / iscale
                    best_err: f32 = f32(0.0)
                    for j in range(0, 32):
                        q: i64 = gguf_nearest_int_even_f32(iscale * (xv[j] - lo))
                        if q < 0:
                            q = 0
                        if q > 15:
                            q = 15
                        lv[sbase + j] = i32(q)
                        diff: f32 = sc * f32(q) + lo - xv[j]
                        best_err = best_err + w[j] * (diff * diff)
                    lo_best: f32 = lo
                    for step in range(0, 21):
                        span_s: f32 = hi - lo_best
                        if span_s > f32(0.0):
                            num: f32 = (f32(-1.0) + f32(0.1) * f32(step)) + f32(15.0)
                            isc_s: f32 = num / span_s
                            sum_l: f32 = f32(0.0)
                            sum_l2: f32 = f32(0.0)
                            sum_xl: f32 = f32(0.0)
                            for j in range(0, 32):
                                q: i64 = gguf_nearest_int_even_f32(isc_s * (xv[j] - lo_best))
                                if q < 0:
                                    q = 0
                                if q > 15:
                                    q = 15
                                laux[j] = i32(q)
                                wl: f32 = w[j] * f32(q)
                                sum_l = sum_l + wl
                                sum_l2 = sum_l2 + wl * f32(q)
                                sum_xl = sum_xl + wl * xv[j]
                            det: f32 = sum_w * sum_l2 - sum_l * sum_l
                            if det > f32(0.0):
                                this_sc: f32 = (sum_w * sum_xl - sum_x * sum_l) / det
                                this_min: f32 = (sum_l2 * sum_x - sum_l * sum_xl) / det
                                if this_min > f32(0.0):
                                    this_min = f32(0.0)
                                    if sum_l2 > f32(0.0):
                                        this_sc = sum_xl / sum_l2
                                cur_err: f32 = f32(0.0)
                                for j in range(0, 32):
                                    diff: f32 = this_sc * f32(laux[j]) + this_min - xv[j]
                                    cur_err = cur_err + w[j] * (diff * diff)
                                if cur_err < best_err:
                                    best_err = cur_err
                                    sc = this_sc
                                    lo_best = this_min
                                    for j in range(0, 32):
                                        lv[sbase + j] = laux[j]
                    scales[sb] = sc
                    mins[sb] = -lo_best

            max_sc: f32 = f32(0.0)
            max_mn: f32 = f32(0.0)
            for sb in range(0, 8):
                if scales[sb] > max_sc:
                    max_sc = scales[sb]
                if mins[sb] > max_mn:
                    max_mn = mins[sb]
            inv_sc: f32 = f32(0.0)
            if max_sc > f32(0.0):
                inv_sc = f32(63.0) / max_sc
            inv_mn: f32 = f32(0.0)
            if max_mn > f32(0.0):
                inv_mn = f32(63.0) / max_mn
            d: f32 = max_sc / f32(63.0)
            dmin: f32 = max_mn / f32(63.0)
            hd: i64 = gguf_f32_to_f16_bits(d)
            hdm: i64 = gguf_f32_to_f16_bits(dmin)
            d_rt: f32 = gguf_f16_bits_to_f32(hd)
            dm_rt: f32 = gguf_f16_bits_to_f32(hdm)
            for sb in range(0, 8):
                qs_i: i64 = gguf_nearest_int_even_f32(inv_sc * scales[sb])
                if qs_i > 63:
                    qs_i = 63
                if qs_i < 0:
                    qs_i = 0
                qm_i: i64 = gguf_nearest_int_even_f32(inv_mn * mins[sb])
                if qm_i > 63:
                    qm_i = 63
                if qm_i < 0:
                    qm_i = 0
                ls[sb] = i32(qs_i)
                lm[sb] = i32(qm_i)
                d_sub: f32 = d_rt * f32(qs_i)
                dm_sub: f32 = dm_rt * f32(qm_i)
                if d_sub > f32(0.0):
                    sbase: i64 = sb * 32
                    for j in range(0, 32):
                        q: i64 = gguf_nearest_int_even_f32((x[b, sbase + j] + dm_sub) / d_sub)
                        if q < 0:
                            q = 0
                        if q > 15:
                            q = 15
                        lv[sbase + j] = i32(q)
                elif d_sub < f32(0.0):
                    sbase: i64 = sb * 32
                    for j in range(0, 32):
                        q: i64 = gguf_nearest_int_even_f32((x[b, sbase + j] + dm_sub) / d_sub)
                        if q < 0:
                            q = 0
                        if q > 15:
                            q = 15
                        lv[sbase + j] = i32(q)

            out[b, 0] = u8(hd & 255)
            out[b, 1] = u8((hd >> 8) & 255)
            out[b, 2] = u8(hdm & 255)
            out[b, 3] = u8((hdm >> 8) & 255)
            for j in range(0, 4):
                s0: i64 = i64(ls[j])
                s4: i64 = i64(ls[j + 4])
                m0: i64 = i64(lm[j])
                m4: i64 = i64(lm[j + 4])
                out[b, 4 + j] = u8((s0 | ((s4 >> 4) << 6)) & 255)
                out[b, 8 + j] = u8((m0 | ((m4 >> 4) << 6)) & 255)
                out[b, 12 + j] = u8(((s4 & 15) | ((m4 & 15) << 4)) & 255)
            for g in range(0, 4):
                lbase: i64 = g * 64
                qbase: i64 = 16 + g * 32
                for j in range(0, 32):
                    out[b, qbase + j] = u8((i64(lv[lbase + j]) | (i64(lv[lbase + 32 + j]) << 4)) & 255)
        return nb

    return gguf_quantize_q4_k_f32


@lru_cache(maxsize=1)
def get_quantize_q5_k_f32() -> Any:
    """Verified `prange` bit-exact Q5_K encoder (`(n_blocks, 256)` f32 -> `(n_blocks, 176)` u8)."""

    @verified(helpers=_get_gguf_helpers(), strict_fp=True)
    def gguf_quantize_q5_k_f32(x: Slice2D[f32], out: MutSlice2D[u8]) -> i64:
        requires(rows(x) >= 1)
        requires(rows(x) <= 2000000)
        requires(cols(x) == 256)
        requires(rows(out) == rows(x))
        requires(cols(out) == 176)
        requires(finite(x))
        ensures(result == rows(x))
        nb: i64 = rows(x)
        for b in prange(0, nb):
            scales: LocalArray[f32, 8] = local_array(f32, 8)
            mins: LocalArray[f32, 8] = local_array(f32, 8)
            ls: LocalArray[i32, 8] = local_array(i32, 8)
            lm: LocalArray[i32, 8] = local_array(i32, 8)
            lv: LocalArray[i32, 256] = local_array(i32, 256)
            laux: LocalArray[i32, 32] = local_array(i32, 32)
            w: LocalArray[f32, 32] = local_array(f32, 32)
            xv: LocalArray[f32, 32] = local_array(f32, 32)

            for sb in range(0, 8):
                sbase: i64 = sb * 32
                sum_sq: f32 = f32(0.0)
                lo: f32 = f32(0.0)
                hi: f32 = x[b, sbase]
                for j in range(0, 32):
                    val: f32 = x[b, sbase + j]
                    xv[j] = val
                    sum_sq = sum_sq + val * val
                    if val < lo:
                        lo = val
                    if val > hi:
                        hi = val
                av_x: f32 = f32(sqrt(f64(sum_sq / f32(32.0))))
                sum_w: f32 = f32(0.0)
                sum_x: f32 = f32(0.0)
                for j in range(0, 32):
                    wj: f32 = av_x + abs(xv[j])
                    w[j] = wj
                    sum_w = sum_w + wj
                    sum_x = sum_x + wj * xv[j]
                if hi == lo:
                    scales[sb] = f32(0.0)
                    mins[sb] = -lo
                    for j in range(0, 32):
                        lv[sbase + j] = i32(0)
                else:
                    span: f32 = hi - lo
                    iscale: f32 = f32(0.0)
                    sc: f32 = f32(0.0)
                    if span > f32(0.0):
                        iscale = f32(31.0) / span
                        if iscale > f32(0.0):
                            sc = f32(1.0) / iscale
                    best_err: f32 = f32(0.0)
                    for j in range(0, 32):
                        q: i64 = gguf_nearest_int_even_f32(iscale * (xv[j] - lo))
                        if q < 0:
                            q = 0
                        if q > 31:
                            q = 31
                        lv[sbase + j] = i32(q)
                        diff: f32 = sc * f32(q) + lo - xv[j]
                        best_err = best_err + w[j] * (diff * diff)
                    lo_best: f32 = lo
                    for step in range(0, 16):
                        span_s: f32 = hi - lo_best
                        if span_s > f32(0.0):
                            num: f32 = (f32(-0.5) + f32(0.1) * f32(step)) + f32(31.0)
                            isc_s: f32 = num / span_s
                            sum_l: f32 = f32(0.0)
                            sum_l2: f32 = f32(0.0)
                            sum_xl: f32 = f32(0.0)
                            for j in range(0, 32):
                                q: i64 = gguf_nearest_int_even_f32(isc_s * (xv[j] - lo_best))
                                if q < 0:
                                    q = 0
                                if q > 31:
                                    q = 31
                                laux[j] = i32(q)
                                wl: f32 = w[j] * f32(q)
                                sum_l = sum_l + wl
                                sum_l2 = sum_l2 + wl * f32(q)
                                sum_xl = sum_xl + wl * xv[j]
                            det: f32 = sum_w * sum_l2 - sum_l * sum_l
                            if det > f32(0.0):
                                this_sc: f32 = (sum_w * sum_xl - sum_x * sum_l) / det
                                this_min: f32 = (sum_l2 * sum_x - sum_l * sum_xl) / det
                                if this_min > f32(0.0):
                                    this_min = f32(0.0)
                                    if sum_l2 > f32(0.0):
                                        this_sc = sum_xl / sum_l2
                                cur_err: f32 = f32(0.0)
                                for j in range(0, 32):
                                    diff: f32 = this_sc * f32(laux[j]) + this_min - xv[j]
                                    cur_err = cur_err + w[j] * (diff * diff)
                                if cur_err < best_err:
                                    best_err = cur_err
                                    sc = this_sc
                                    lo_best = this_min
                                    for j in range(0, 32):
                                        lv[sbase + j] = laux[j]
                    scales[sb] = sc
                    mins[sb] = -lo_best

            max_sc: f32 = f32(0.0)
            max_mn: f32 = f32(0.0)
            for sb in range(0, 8):
                if scales[sb] > max_sc:
                    max_sc = scales[sb]
                if mins[sb] > max_mn:
                    max_mn = mins[sb]
            inv_sc: f32 = f32(0.0)
            if max_sc > f32(0.0):
                inv_sc = f32(63.0) / max_sc
            inv_mn: f32 = f32(0.0)
            if max_mn > f32(0.0):
                inv_mn = f32(63.0) / max_mn
            d: f32 = max_sc / f32(63.0)
            dmin: f32 = max_mn / f32(63.0)
            hd: i64 = gguf_f32_to_f16_bits(d)
            hdm: i64 = gguf_f32_to_f16_bits(dmin)
            d_rt: f32 = gguf_f16_bits_to_f32(hd)
            dm_rt: f32 = gguf_f16_bits_to_f32(hdm)
            for sb in range(0, 8):
                qs_i: i64 = gguf_nearest_int_even_f32(inv_sc * scales[sb])
                if qs_i > 63:
                    qs_i = 63
                if qs_i < 0:
                    qs_i = 0
                qm_i: i64 = gguf_nearest_int_even_f32(inv_mn * mins[sb])
                if qm_i > 63:
                    qm_i = 63
                if qm_i < 0:
                    qm_i = 0
                ls[sb] = i32(qs_i)
                lm[sb] = i32(qm_i)
                d_sub: f32 = d_rt * f32(qs_i)
                dm_sub: f32 = dm_rt * f32(qm_i)
                if d_sub > f32(0.0):
                    sbase: i64 = sb * 32
                    for j in range(0, 32):
                        q: i64 = gguf_nearest_int_even_f32((x[b, sbase + j] + dm_sub) / d_sub)
                        if q < 0:
                            q = 0
                        if q > 31:
                            q = 31
                        lv[sbase + j] = i32(q)
                elif d_sub < f32(0.0):
                    sbase: i64 = sb * 32
                    for j in range(0, 32):
                        q: i64 = gguf_nearest_int_even_f32((x[b, sbase + j] + dm_sub) / d_sub)
                        if q < 0:
                            q = 0
                        if q > 31:
                            q = 31
                        lv[sbase + j] = i32(q)

            out[b, 0] = u8(hd & 255)
            out[b, 1] = u8((hd >> 8) & 255)
            out[b, 2] = u8(hdm & 255)
            out[b, 3] = u8((hdm >> 8) & 255)
            for j in range(0, 4):
                s0: i64 = i64(ls[j])
                s4: i64 = i64(ls[j + 4])
                m0: i64 = i64(lm[j])
                m4: i64 = i64(lm[j + 4])
                out[b, 4 + j] = u8((s0 | ((s4 >> 4) << 6)) & 255)
                out[b, 8 + j] = u8((m0 | ((m4 >> 4) << 6)) & 255)
                out[b, 12 + j] = u8(((s4 & 15) | ((m4 & 15) << 4)) & 255)
            for j in range(0, 32):
                hb: i64 = 0
                for g in range(0, 4):
                    lbase: i64 = g * 64
                    sh: i64 = g * 2
                    h0: i64 = (i64(lv[lbase + j]) >> 4) & 1
                    h1: i64 = (i64(lv[lbase + 32 + j]) >> 4) & 1
                    hb = hb | (h0 << sh) | (h1 << (sh + 1))
                out[b, 16 + j] = u8(hb & 255)
            for g in range(0, 4):
                lbase: i64 = g * 64
                qbase: i64 = 48 + g * 32
                for j in range(0, 32):
                    lo0: i64 = i64(lv[lbase + j]) & 15
                    lo1: i64 = i64(lv[lbase + 32 + j]) & 15
                    out[b, qbase + j] = u8((lo0 | (lo1 << 4)) & 255)
        return nb

    return gguf_quantize_q5_k_f32


@lru_cache(maxsize=1)
def get_quantize_q6_k_f32() -> Any:
    """Verified `prange` bit-exact Q6_K encoder (`(n_blocks, 256)` f32 -> `(n_blocks, 210)` u8)."""

    @verified(helpers=_get_gguf_helpers(), strict_fp=True)
    def gguf_quantize_q6_k_f32(x: Slice2D[f32], out: MutSlice2D[u8]) -> i64:
        requires(rows(x) >= 1)
        requires(rows(x) <= 2000000)
        requires(cols(x) == 256)
        requires(rows(out) == rows(x))
        requires(cols(out) == 210)
        requires(finite(x))
        ensures(result == rows(x))
        nb: i64 = rows(x)
        for b in prange(0, nb):
            scales: LocalArray[f32, 16] = local_array(f32, 16)
            lv: LocalArray[i32, 256] = local_array(i32, 256)
            laux: LocalArray[i32, 16] = local_array(i32, 16)
            xv: LocalArray[f32, 16] = local_array(f32, 16)
            wv: LocalArray[f32, 16] = local_array(f32, 16)

            for sb in range(0, 16):
                sbase: i64 = sb * 16
                amax: f32 = f32(-1.0)
                smax: f32 = f32(0.0)
                for j in range(0, 16):
                    val: f32 = x[b, sbase + j]
                    xv[j] = val
                    wv[j] = val * val
                    av: f32 = abs(val)
                    if av > amax:
                        amax = av
                        smax = val
                if amax < f32(1e-15):
                    scales[sb] = f32(0.0)
                    for j in range(0, 16):
                        lv[sbase + j] = i32(0)
                else:
                    isc0: f32 = f32(0.0)
                    if smax > f32(0.0):
                        isc0 = f32(-32.0) / smax
                    elif smax < f32(0.0):
                        isc0 = f32(-32.0) / smax
                    sumlx: f32 = f32(0.0)
                    suml2: f32 = f32(0.0)
                    for j in range(0, 16):
                        q: i64 = gguf_nearest_int_even_f32(isc0 * xv[j])
                        if q < -32:
                            q = -32
                        if q > 31:
                            q = 31
                        lv[sbase + j] = i32(q)
                        sumlx = sumlx + (wv[j] * xv[j]) * f32(q)
                        suml2 = suml2 + (wv[j] * f32(q)) * f32(q)
                    sc: f32 = f32(0.0)
                    if suml2 > f32(0.0):
                        sc = sumlx / suml2
                    best: f32 = sc * sumlx
                    for step in range(-9, 10):
                        if step != 0:
                            num: f32 = f32(32.0) + f32(0.1) * f32(step)
                            isc_s: f32 = f32(0.0)
                            if smax > f32(0.0):
                                isc_s = (-num) / smax
                            elif smax < f32(0.0):
                                isc_s = (-num) / smax
                            slx: f32 = f32(0.0)
                            sl2: f32 = f32(0.0)
                            for j in range(0, 16):
                                q: i64 = gguf_nearest_int_even_f32(isc_s * xv[j])
                                if q < -32:
                                    q = -32
                                if q > 31:
                                    q = 31
                                laux[j] = i32(q)
                                slx = slx + (wv[j] * xv[j]) * f32(q)
                                sl2 = sl2 + (wv[j] * f32(q)) * f32(q)
                            if sl2 > f32(0.0) and slx * slx > best * sl2:
                                sc = slx / sl2
                                best = sc * slx
                                for j in range(0, 16):
                                    lv[sbase + j] = laux[j]
                    scales[sb] = sc
                    for j in range(0, 16):
                        lv[sbase + j] = i32(i64(lv[sbase + j]) + 32)

            max_abs: f32 = f32(-1.0)
            max_sc: f32 = f32(0.0)
            for sb in range(0, 16):
                av: f32 = abs(scales[sb])
                if av > max_abs:
                    max_abs = av
                    max_sc = scales[sb]
            if max_abs < f32(1e-15):
                for j in range(0, 210):
                    out[b, j] = u8(0)
            else:
                iscale: f32 = f32(0.0)
                if max_sc > f32(0.0):
                    iscale = f32(-128.0) / max_sc
                elif max_sc < f32(0.0):
                    iscale = f32(-128.0) / max_sc
                d: f32 = f32(0.0)
                if iscale > f32(0.0):
                    d = f32(1.0) / iscale
                elif iscale < f32(0.0):
                    d = f32(1.0) / iscale
                hd: i64 = gguf_f32_to_f16_bits(d)
                d_rt: f32 = gguf_f16_bits_to_f32(hd)
                for sb in range(0, 16):
                    qs_i: i64 = gguf_nearest_int_even_f32(iscale * scales[sb])
                    if qs_i > 127:
                        qs_i = 127
                    if qs_i < -128:
                        qs_i = -128
                    out[b, 192 + sb] = u8(qs_i & 255)
                    d_sub: f32 = d_rt * f32(qs_i)
                    if d_sub > f32(0.0):
                        sbase: i64 = sb * 16
                        for j in range(0, 16):
                            q: i64 = gguf_nearest_int_even_f32(x[b, sbase + j] / d_sub)
                            if q < -32:
                                q = -32
                            if q > 31:
                                q = 31
                            lv[sbase + j] = i32(q + 32)
                    elif d_sub < f32(0.0):
                        sbase: i64 = sb * 16
                        for j in range(0, 16):
                            q: i64 = gguf_nearest_int_even_f32(x[b, sbase + j] / d_sub)
                            if q < -32:
                                q = -32
                            if q > 31:
                                q = 31
                            lv[sbase + j] = i32(q + 32)
                for half_idx in range(0, 2):
                    l0: i64 = half_idx * 128
                    ql_b: i64 = half_idx * 64
                    qh_b: i64 = 128 + half_idx * 32
                    for j in range(0, 32):
                        v0: i64 = i64(lv[l0 + j])
                        v1: i64 = i64(lv[l0 + 32 + j])
                        v2: i64 = i64(lv[l0 + 64 + j])
                        v3: i64 = i64(lv[l0 + 96 + j])
                        out[b, ql_b + j] = u8(((v0 & 15) | ((v2 & 15) << 4)) & 255)
                        out[b, ql_b + 32 + j] = u8(((v1 & 15) | ((v3 & 15) << 4)) & 255)
                        out[b, qh_b + j] = u8((((v0 >> 4) & 3) | (((v1 >> 4) & 3) << 2) | (((v2 >> 4) & 3) << 4) | (((v3 >> 4) & 3) << 6)) & 255)
                out[b, 208] = u8(hd & 255)
                out[b, 209] = u8((hd >> 8) & 255)
        return nb

    return gguf_quantize_q6_k_f32


# ---------------------------------------------------------------------------
# 2. Verified Bit-Exact CPU GGUF Dequantizers (2D block-row disjoint `prange`)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def get_dequantize_q4_0_u8() -> Any:
    @verified(helpers=_get_gguf_helpers())
    def gguf_dequantize_q4_0_u8(packed: Slice2D[u8], out: MutSlice2D[f32]) -> i64:
        requires(rows(packed) >= 1)
        requires(rows(packed) <= 10000000)
        requires(cols(packed) == 18)
        requires(rows(out) == rows(packed))
        requires(cols(out) == 32)
        ensures(result == rows(packed))
        nb: i64 = rows(packed)
        for b in prange(0, nb):
            h: i64 = i64(packed[b, 0]) | (i64(packed[b, 1]) << 8)
            d: f32 = gguf_f16_bits_to_f32(h)
            for j in range(0, 16):
                byte_v: i64 = i64(packed[b, 2 + j])
                out[b, j] = f32((byte_v & 15) - 8) * d
                out[b, j + 16] = f32(((byte_v >> 4) & 15) - 8) * d
        return nb

    return gguf_dequantize_q4_0_u8


@lru_cache(maxsize=1)
def get_dequantize_q4_1_u8() -> Any:
    @verified(helpers=_get_gguf_helpers())
    def gguf_dequantize_q4_1_u8(packed: Slice2D[u8], out: MutSlice2D[f32]) -> i64:
        requires(rows(packed) >= 1)
        requires(rows(packed) <= 10000000)
        requires(cols(packed) == 20)
        requires(rows(out) == rows(packed))
        requires(cols(out) == 32)
        ensures(result == rows(packed))
        nb: i64 = rows(packed)
        for b in prange(0, nb):
            hd: i64 = i64(packed[b, 0]) | (i64(packed[b, 1]) << 8)
            hm: i64 = i64(packed[b, 2]) | (i64(packed[b, 3]) << 8)
            d: f32 = gguf_f16_bits_to_f32(hd)
            m: f32 = gguf_f16_bits_to_f32(hm)
            for j in range(0, 16):
                byte_v: i64 = i64(packed[b, 4 + j])
                out[b, j] = f32(byte_v & 15) * d + m
                out[b, j + 16] = f32((byte_v >> 4) & 15) * d + m
        return nb

    return gguf_dequantize_q4_1_u8


@lru_cache(maxsize=1)
def get_dequantize_q8_0_u8() -> Any:
    @verified(helpers=_get_gguf_helpers())
    def gguf_dequantize_q8_0_u8(packed: Slice2D[u8], out: MutSlice2D[f32]) -> i64:
        requires(rows(packed) >= 1)
        requires(rows(packed) <= 10000000)
        requires(cols(packed) == 34)
        requires(rows(out) == rows(packed))
        requires(cols(out) == 32)
        ensures(result == rows(packed))
        nb: i64 = rows(packed)
        for b in prange(0, nb):
            hd: i64 = i64(packed[b, 0]) | (i64(packed[b, 1]) << 8)
            d: f32 = gguf_f16_bits_to_f32(hd)
            for j in range(0, 32):
                qv: i64 = i64(packed[b, 2 + j])
                if qv >= 128:
                    qv = qv - 256
                out[b, j] = f32(qv) * d
        return nb

    return gguf_dequantize_q8_0_u8


@lru_cache(maxsize=1)
def get_dequantize_q4_k_u8() -> Any:
    @verified(helpers=_get_gguf_helpers())
    def gguf_dequantize_q4_k_u8(packed: Slice2D[u8], out: MutSlice2D[f32]) -> i64:
        requires(rows(packed) >= 1)
        requires(rows(packed) <= 2000000)
        requires(cols(packed) == 144)
        requires(rows(out) == rows(packed))
        requires(cols(out) == 256)
        ensures(result == rows(packed))
        nb: i64 = rows(packed)
        for b in prange(0, nb):
            hd: i64 = i64(packed[b, 0]) | (i64(packed[b, 1]) << 8)
            hdm: i64 = i64(packed[b, 2]) | (i64(packed[b, 3]) << 8)
            d: f32 = gguf_f16_bits_to_f32(hd)
            dmin: f32 = gguf_f16_bits_to_f32(hdm)
            sc: LocalArray[f32, 8] = local_array(f32, 8)
            mn: LocalArray[f32, 8] = local_array(f32, 8)
            for j in range(0, 4):
                b0: i64 = i64(packed[b, 4 + j])
                b4: i64 = i64(packed[b, 8 + j])
                b8: i64 = i64(packed[b, 12 + j])
                sc[j] = d * f32(b0 & 63)
                mn[j] = dmin * f32(b4 & 63)
                sc[j + 4] = d * f32((b8 & 15) | ((b0 >> 6) << 4))
                mn[j + 4] = dmin * f32((b8 >> 4) | ((b4 >> 6) << 4))
            for g in range(0, 4):
                d1: f32 = sc[g * 2]
                m1: f32 = mn[g * 2]
                d2: f32 = sc[g * 2 + 1]
                m2: f32 = mn[g * 2 + 1]
                qb: i64 = 16 + g * 32
                yb: i64 = g * 64
                for j in range(0, 32):
                    bv: i64 = i64(packed[b, qb + j])
                    out[b, yb + j] = d1 * f32(bv & 15) - m1
                    out[b, yb + 32 + j] = d2 * f32((bv >> 4) & 15) - m2
        return nb

    return gguf_dequantize_q4_k_u8


@lru_cache(maxsize=1)
def get_dequantize_q5_k_u8() -> Any:
    @verified(helpers=_get_gguf_helpers())
    def gguf_dequantize_q5_k_u8(packed: Slice2D[u8], out: MutSlice2D[f32]) -> i64:
        requires(rows(packed) >= 1)
        requires(rows(packed) <= 2000000)
        requires(cols(packed) == 176)
        requires(rows(out) == rows(packed))
        requires(cols(out) == 256)
        ensures(result == rows(packed))
        nb: i64 = rows(packed)
        for b in prange(0, nb):
            hd: i64 = i64(packed[b, 0]) | (i64(packed[b, 1]) << 8)
            hdm: i64 = i64(packed[b, 2]) | (i64(packed[b, 3]) << 8)
            d: f32 = gguf_f16_bits_to_f32(hd)
            dmin: f32 = gguf_f16_bits_to_f32(hdm)
            sc: LocalArray[f32, 8] = local_array(f32, 8)
            mn: LocalArray[f32, 8] = local_array(f32, 8)
            for j in range(0, 4):
                b0: i64 = i64(packed[b, 4 + j])
                b4: i64 = i64(packed[b, 8 + j])
                b8: i64 = i64(packed[b, 12 + j])
                sc[j] = d * f32(b0 & 63)
                mn[j] = dmin * f32(b4 & 63)
                sc[j + 4] = d * f32((b8 & 15) | ((b0 >> 6) << 4))
                mn[j + 4] = dmin * f32((b8 >> 4) | ((b4 >> 6) << 4))
            for g in range(0, 4):
                d1: f32 = sc[g * 2]
                m1: f32 = mn[g * 2]
                d2: f32 = sc[g * 2 + 1]
                m2: f32 = mn[g * 2 + 1]
                sh: i64 = g * 2
                qb: i64 = 48 + g * 32
                yb: i64 = g * 64
                for j in range(0, 32):
                    bv: i64 = i64(packed[b, qb + j])
                    hb: i64 = i64(packed[b, 16 + j])
                    q0: i64 = (bv & 15) | (((hb >> sh) & 1) << 4)
                    q1: i64 = ((bv >> 4) & 15) | (((hb >> (sh + 1)) & 1) << 4)
                    out[b, yb + j] = d1 * f32(q0) - m1
                    out[b, yb + 32 + j] = d2 * f32(q1) - m2
        return nb

    return gguf_dequantize_q5_k_u8


@lru_cache(maxsize=1)
def get_dequantize_q6_k_u8() -> Any:
    @verified(helpers=_get_gguf_helpers())
    def gguf_dequantize_q6_k_u8(packed: Slice2D[u8], out: MutSlice2D[f32]) -> i64:
        requires(rows(packed) >= 1)
        requires(rows(packed) <= 2000000)
        requires(cols(packed) == 210)
        requires(rows(out) == rows(packed))
        requires(cols(out) == 256)
        ensures(result == rows(packed))
        nb: i64 = rows(packed)
        for b in prange(0, nb):
            hd: i64 = i64(packed[b, 208]) | (i64(packed[b, 209]) << 8)
            d: f32 = gguf_f16_bits_to_f32(hd)
            sc: LocalArray[f32, 16] = local_array(f32, 16)
            for sb in range(0, 16):
                sv: i64 = i64(packed[b, 192 + sb])
                if sv >= 128:
                    sv = sv - 256
                sc[sb] = d * f32(sv)
            for half_idx in range(0, 2):
                ql_b: i64 = half_idx * 64
                qh_b: i64 = 128 + half_idx * 32
                yb: i64 = half_idx * 128
                sb_off: i64 = half_idx * 8
                for j in range(0, 32):
                    isub: i64 = j >> 4
                    ql0: i64 = i64(packed[b, ql_b + j])
                    ql1: i64 = i64(packed[b, ql_b + 32 + j])
                    qh: i64 = i64(packed[b, qh_b + j])
                    q0: i64 = ((ql0 & 15) | ((qh & 3) << 4)) - 32
                    q1: i64 = ((ql1 & 15) | (((qh >> 2) & 3) << 4)) - 32
                    q2: i64 = (((ql0 >> 4) & 15) | (((qh >> 4) & 3) << 4)) - 32
                    q3: i64 = (((ql1 >> 4) & 15) | (((qh >> 6) & 3) << 4)) - 32
                    out[b, yb + j] = sc[sb_off + isub] * f32(q0)
                    out[b, yb + 32 + j] = sc[sb_off + isub + 2] * f32(q1)
                    out[b, yb + 64 + j] = sc[sb_off + isub + 4] * f32(q2)
                    out[b, yb + 96 + j] = sc[sb_off + isub + 6] * f32(q3)
        return nb

    return gguf_dequantize_q6_k_u8


# ---------------------------------------------------------------------------
# Public High-Level Dispatchers (Unsloth `quantize_rows` / `dequantize` drop-in)
# ---------------------------------------------------------------------------
_ENCODERS = {
    GGML_Q4_0: get_quantize_q4_0_f32,
    GGML_Q4_1: get_quantize_q4_1_f32,
    GGML_Q8_0: get_quantize_q8_0_f32,
    GGML_Q4_K: get_quantize_q4_k_f32,
    GGML_Q5_K: get_quantize_q5_k_f32,
    GGML_Q6_K: get_quantize_q6_k_f32,
}

_DECODERS = {
    GGML_Q4_0: get_dequantize_q4_0_u8,
    GGML_Q4_1: get_dequantize_q4_1_u8,
    GGML_Q8_0: get_dequantize_q8_0_u8,
    GGML_Q4_K: get_dequantize_q4_k_u8,
    GGML_Q5_K: get_dequantize_q5_k_u8,
    GGML_Q6_K: get_dequantize_q6_k_u8,
}


def quantize_rows(x: Any, ggml_type: int) -> Any:
    """Verified bit-exact GGUF row quantizer (`(rows, cols)` f32 -> `(rows, row_bytes)` u8)."""
    if np is None:
        raise ImportError("nytro.stdlib.gguf.quantize_rows requires numpy")
    if ggml_type not in BLOCK_SPECS:
        raise ValueError(f"Unsupported ggml_type={ggml_type}; supported: {sorted(BLOCK_SPECS)}")
    xa = np.ascontiguousarray(x, dtype=np.float32)
    if xa.ndim != 2:
        raise ValueError(f"quantize_rows expects 2D array, got shape {xa.shape}")
    rows_n, cols_n = xa.shape
    block_elems, block_bytes = BLOCK_SPECS[ggml_type]
    if cols_n % block_elems != 0:
        raise ValueError(f"cols={cols_n} is not a multiple of block_elems={block_elems}")
    if rows_n == 0 or cols_n == 0:
        return np.empty((rows_n, (cols_n // block_elems) * block_bytes), dtype=np.uint8)
    n_blocks = (rows_n * cols_n) // block_elems
    row_bytes = (cols_n // block_elems) * block_bytes
    out = np.empty((n_blocks, block_bytes), dtype=np.uint8)
    _ENCODERS[ggml_type]()(xa.reshape(n_blocks, block_elems), out)
    return out.reshape(rows_n, row_bytes)


def dequantize_rows(packed: Any, ggml_type: int, rows_n: int, cols_n: int) -> Any:
    """Verified bit-exact CPU GGUF row dequantizer (`(rows, row_bytes)` u8 -> `(rows, cols)` f32)."""
    if np is None:
        raise ImportError("nytro.stdlib.gguf.dequantize_rows requires numpy")
    if ggml_type not in BLOCK_SPECS:
        raise ValueError(f"Unsupported ggml_type={ggml_type}; supported: {sorted(BLOCK_SPECS)}")
    block_elems, block_bytes = BLOCK_SPECS[ggml_type]
    if cols_n % block_elems != 0:
        raise ValueError(f"cols={cols_n} is not a multiple of block_elems={block_elems}")
    pa = np.ascontiguousarray(packed, dtype=np.uint8).ravel()
    n_blocks = (rows_n * cols_n) // block_elems
    expected_bytes = n_blocks * block_bytes
    if pa.size != expected_bytes:
        raise ValueError(f"packed size {pa.size} != expected {expected_bytes} bytes")
    if n_blocks == 0:
        return np.empty((rows_n, cols_n), dtype=np.float32)
    out = np.empty((n_blocks, block_elems), dtype=np.float32)
    _DECODERS[ggml_type]()(pa.reshape(n_blocks, block_bytes), out)
    return out.reshape(rows_n, cols_n)
