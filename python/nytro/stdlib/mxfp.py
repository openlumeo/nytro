"""Verified OCP Microscaling block formats (`nytro.stdlib.mxfp`): MXFP8 and MXFP4.

Layout, for a `[rows, cols]` matrix:

  - 32 consecutive elements of a row share one E8M0 scale byte `s`, worth `2**(s - 127)`.
    A row has `ceil(cols / 32)` scales; the last block may be shorter than 32.
  - MXFP8 codes are E4M3FN, one byte each: max 448, no Inf, NaN at `0x7F` / `0xFF`.
  - MXFP4 codes are E2M1, two per byte, low nibble first: max 6, no Inf, no NaN. `cols` must be even.

Numeric contract:

  - Decoding is exact: every finite `code * scale` is representable in f32, signed zeros and subnormals
    included. This needs subnormal support, so do not enable flush-to-zero on the calling thread.
  - Quantizing picks the smallest scale that avoids saturation and rounds half to even. An all-zero block
    gets scale 1.0. Values that would round up to 2**128 use the next lower code instead.
  - Quantizing never emits an E4M3FN NaN code. NaN / Inf input raises `ValueError` on host arrays. On live
    CUDA tensors the block is marked with the E8M0 NaN scale `0xFF`, so it cannot be read back as numbers.
  - Decoding yields a non-finite value for a NaN code, a `0xFF` scale, or a product above the f32 range.
    `on_nonfinite` selects what happens: `"raise"` (default), `"propagate"` (IEEE NaN / Inf) or
    `"clamp"` (NaN becomes 0, overflow becomes +/-FLT_MAX). `"raise"` synchronizes with the host, so use
    one of the others while capturing a CUDA Graph.

Host arrays need NumPy. CPU and CUDA `torch.Tensor`s are accepted and returned zero-copy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import ctypes
import math
from typing import Any, Dict, Optional, Tuple as PyTuple

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

from nytro import (
    MutSlice,
    MutSlice2D,
    Slice,
    Slice2D,
    cols,
    ensures,
    f32,
    f32_to_u32,
    finite,
    i64,
    isfinite,
    prange,
    requires,
    rows,
    u8,
    u32_to_f32,
    verified,
)

from .reduce import _is_torch_tensor, _normalize_backend, _sync_if_cuda

__all__ = [
    "BLOCK_SIZE",
    "E8M0_NAN",
    "BlockScale",
    "FlexScale",
    "get_dequant_mxfp8_f32",
    "get_dequant_mxfp8_clamp_f32",
    "get_dequant_mxfp4_f32",
    "get_dequant_mxfp4_clamp_f32",
    "get_quant_mxfp8_u8",
    "get_quant_mxfp4_u8",
    "get_mxfp8_gemm_f32",
    "dequant_mxfp8_f32",
    "dequant_mxfp4_f32",
    "quant_mxfp8_u8",
    "quant_mxfp4_u8",
    "mxfp8_gemm_f32",
    "mxfp8_matvec_f32",
]

BLOCK_SIZE = 32
E8M0_NAN = 0xFF
_FLT_MAX = 3.4028234663852886e38


def _f32(v: float) -> float:
    """`v` rounded to f32, so that tables built on the host and kernels that take `flex: f32` agree."""
    return float(ctypes.c_float(v).value)


@dataclass(frozen=True)
class FlexScale:
    """One positive scalar multiplied into every block scale (`value = code * 2**(s - 127) * scale`).

    Decoding stays exact when `scale` is a power of two; otherwise it rounds twice.
    """

    scale: float = 1.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.scale) and abs(self.scale) <= _FLT_MAX and _f32(self.scale) > 0.0):
            raise ValueError(f"FlexScale must be a finite positive f32, got {self.scale!r}")

    @property
    def is_flex(self) -> bool:
        return self.scale != 1.0


@dataclass(frozen=True)
class BlockScale:
    """E8M0 scale bytes of a `[rows, cols]` matrix, shape `[rows, ceil(cols / 32)]`."""

    exponents: Any
    flex: FlexScale = field(default_factory=FlexScale)

    block_size = BLOCK_SIZE


@lru_cache(maxsize=8)
def get_dequant_mxfp8_f32(backend: str = "c") -> Any:
    """`out[r, c] = code_lut[codes[r, c]] * scale_lut[scales[r, c // 32]]` with IEEE NaN / Inf."""
    be = _normalize_backend(backend)

    @verified(backend=be)
    def stdlib_dequant_mxfp8_f32(
        codes: Slice2D[u8],
        scales: Slice2D[u8],
        code_lut: Slice[f32],
        scale_lut: Slice[f32],
        out: MutSlice2D[f32],
    ) -> i64:
        requires(rows(codes) >= 1)
        requires(cols(codes) >= 1)
        requires(rows(scales) == rows(codes))
        requires(cols(scales) >= 1)
        requires(rows(out) == rows(codes))
        requires(cols(out) == cols(codes))
        requires(len(code_lut) == 256)
        requires(len(scale_lut) == 256)
        ensures(result >= 1)
        n_rows: i64 = rows(codes)
        n_cols: i64 = cols(codes)
        n_blocks: i64 = cols(scales)
        for r in prange(0, n_rows):
            for b in range(0, n_blocks):
                lo: i64 = b * 32
                hi: i64 = lo + 32
                if hi > n_cols:
                    hi = n_cols
                sc: f32 = scale_lut[i64(scales[r, b])]
                for c in range(lo, hi):
                    out[r, c] = code_lut[i64(codes[r, c])] * sc
        return n_rows

    return stdlib_dequant_mxfp8_f32


@lru_cache(maxsize=8)
def get_dequant_mxfp8_clamp_f32(backend: str = "c") -> Any:
    """MXFP8 decode with `ensures(finite(out))`: finite tables, products clamped to +/-FLT_MAX."""
    be = _normalize_backend(backend)

    @verified(backend=be)
    def stdlib_dequant_mxfp8_clamp_f32(
        codes: Slice2D[u8],
        scales: Slice2D[u8],
        code_lut: Slice[f32],
        scale_lut: Slice[f32],
        out: MutSlice2D[f32],
    ) -> i64:
        requires(rows(codes) >= 1)
        requires(cols(codes) >= 1)
        requires(rows(scales) == rows(codes))
        requires(cols(scales) >= 1)
        requires(rows(out) == rows(codes))
        requires(cols(out) == cols(codes))
        requires(len(code_lut) == 256)
        requires(len(scale_lut) == 256)
        requires(finite(code_lut))
        requires(finite(scale_lut))
        ensures(finite(out))
        ensures(result >= 1)
        n_rows: i64 = rows(codes)
        n_cols: i64 = cols(codes)
        n_blocks: i64 = cols(scales)
        fmax: f32 = f32(3.4028234663852886e38)
        fmin: f32 = f32(-3.4028234663852886e38)
        for r in prange(0, n_rows):
            for b in range(0, n_blocks):
                lo: i64 = b * 32
                hi: i64 = lo + 32
                if hi > n_cols:
                    hi = n_cols
                sc: f32 = scale_lut[i64(scales[r, b])]
                for c in range(lo, hi):
                    v: f32 = code_lut[i64(codes[r, c])] * sc
                    if v > fmax:
                        v = fmax
                    if v < fmin:
                        v = fmin
                    out[r, c] = v
        return n_rows

    return stdlib_dequant_mxfp8_clamp_f32


@lru_cache(maxsize=8)
def get_dequant_mxfp4_f32(backend: str = "c") -> Any:
    """MXFP4 decode with IEEE NaN / Inf; element `c` is nibble `c % 2` of byte `c // 2`."""
    be = _normalize_backend(backend)

    @verified(backend=be)
    def stdlib_dequant_mxfp4_f32(
        codes: Slice2D[u8],
        scales: Slice2D[u8],
        code_lut: Slice[f32],
        scale_lut: Slice[f32],
        out: MutSlice2D[f32],
    ) -> i64:
        requires(rows(codes) >= 1)
        requires(cols(codes) >= 1)
        requires(rows(scales) == rows(codes))
        requires(cols(scales) >= 1)
        requires(rows(out) == rows(codes))
        requires(cols(out) == cols(codes) * 2)
        requires(len(code_lut) == 16)
        requires(len(scale_lut) == 256)
        ensures(result >= 1)
        n_rows: i64 = rows(codes)
        n_bytes: i64 = cols(codes)
        n_cols: i64 = cols(out)
        n_blocks: i64 = cols(scales)
        for r in prange(0, n_rows):
            for b in range(0, n_blocks):
                lo: i64 = b * 16
                hi: i64 = lo + 16
                if hi > n_bytes:
                    hi = n_bytes
                sc: f32 = scale_lut[i64(scales[r, b])]
                for j in range(lo, hi):
                    v: i64 = i64(codes[r, j])
                    c: i64 = j * 2
                    if c >= 0 and c + 1 < n_cols:
                        out[r, c] = code_lut[v & 15] * sc
                        out[r, c + 1] = code_lut[(v >> 4) & 15] * sc
        return n_rows

    return stdlib_dequant_mxfp4_f32


@lru_cache(maxsize=8)
def get_dequant_mxfp4_clamp_f32(backend: str = "c") -> Any:
    """MXFP4 decode with `ensures(finite(out))`: finite tables, products clamped to +/-FLT_MAX."""
    be = _normalize_backend(backend)

    @verified(backend=be)
    def stdlib_dequant_mxfp4_clamp_f32(
        codes: Slice2D[u8],
        scales: Slice2D[u8],
        code_lut: Slice[f32],
        scale_lut: Slice[f32],
        out: MutSlice2D[f32],
    ) -> i64:
        requires(rows(codes) >= 1)
        requires(cols(codes) >= 1)
        requires(rows(scales) == rows(codes))
        requires(cols(scales) >= 1)
        requires(rows(out) == rows(codes))
        requires(cols(out) == cols(codes) * 2)
        requires(len(code_lut) == 16)
        requires(len(scale_lut) == 256)
        requires(finite(code_lut))
        requires(finite(scale_lut))
        ensures(finite(out))
        ensures(result >= 1)
        n_rows: i64 = rows(codes)
        n_bytes: i64 = cols(codes)
        n_cols: i64 = cols(out)
        n_blocks: i64 = cols(scales)
        fmax: f32 = f32(3.4028234663852886e38)
        fmin: f32 = f32(-3.4028234663852886e38)
        for r in prange(0, n_rows):
            for b in range(0, n_blocks):
                lo: i64 = b * 16
                hi: i64 = lo + 16
                if hi > n_bytes:
                    hi = n_bytes
                sc: f32 = scale_lut[i64(scales[r, b])]
                for j in range(lo, hi):
                    v: i64 = i64(codes[r, j])
                    x0: f32 = code_lut[v & 15] * sc
                    x1: f32 = code_lut[(v >> 4) & 15] * sc
                    if x0 > fmax:
                        x0 = fmax
                    if x0 < fmin:
                        x0 = fmin
                    if x1 > fmax:
                        x1 = fmax
                    if x1 < fmin:
                        x1 = fmin
                    c: i64 = j * 2
                    if c >= 0 and c + 1 < n_cols:
                        out[r, c] = x0
                        out[r, c + 1] = x1
        return n_rows

    return stdlib_dequant_mxfp4_clamp_f32


@lru_cache(maxsize=8)
def get_dequant_mxfp8_flat_f32(backend: str = "c") -> Any:
    """Table-free MXFP8 decode of whole blocks (`cols % 32 == 0`): 4 elements per CUDA thread, IEEE NaN / Inf."""
    be = _normalize_backend(backend)

    @verified(backend=be)
    def stdlib_dequant_mxfp8_flat_f32(
        codes: Slice[u8],
        scales: Slice[u8],
        flex: f32,
        out: MutSlice[f32],
    ) -> i64:
        requires(len(codes) >= 32)
        requires(len(out) == len(codes))
        requires(len(scales) >= 1)
        requires(len(scales) * 32 == len(codes))
        ensures(result >= 32)
        n: i64 = len(codes)
        last_scale: i64 = len(scales) - 1
        for idx in prange(0, n):
            sb: i64 = idx // 32
            if sb > last_scale:  # never true; states the bound for the prover
                sb = last_scale
            s: i64 = i64(scales[sb])
            # 2**(s - 127): exponent field s, except s = 0 (subnormal 2**-127) and s = 255 (NaN).
            sc: f32 = u32_to_f32((s << 23) | ((1 - min(s, 1) + ((s + 1) >> 8)) << 22)) * flex
            # The code's exponent and mantissa bits in f32 position are its value times 2**-120; 0x7F needs
            # an f32 NaN.
            out[idx] = (
                u32_to_f32(
                    ((codes[idx] & 128) << 24) | ((codes[idx] & 127) << 20) | ((((codes[idx] & 127) + 1) >> 7) * 2139095040)
                )
                * f32(1.329227995784916e36)
            ) * sc
        return n

    return stdlib_dequant_mxfp8_flat_f32


@lru_cache(maxsize=8)
def get_dequant_mxfp8_clamp_flat_f32(backend: str = "c") -> Any:
    """Table-free MXFP8 clamped decode (`ensures(finite(out))`) of whole blocks."""
    be = _normalize_backend(backend)

    @verified(backend=be)
    def stdlib_dequant_mxfp8_clamp_flat_f32(
        codes: Slice[u8],
        scales: Slice[u8],
        flex: f32,
        out: MutSlice[f32],
    ) -> i64:
        requires(len(codes) >= 32)
        requires(len(out) == len(codes))
        requires(len(scales) >= 1)
        requires(len(scales) * 32 == len(codes))
        ensures(finite(out))
        ensures(result >= 32)
        n: i64 = len(codes)
        last_scale: i64 = len(scales) - 1
        fmax: f32 = f32(3.4028234663852886e38)
        fmin: f32 = f32(-3.4028234663852886e38)
        for idx in prange(0, n):
            sb: i64 = idx // 32
            if sb > last_scale:  # never true; states the bound for the prover
                sb = last_scale
            s: i64 = i64(scales[sb])
            # 2**(s - 127): exponent field s, except s = 0 (subnormal 2**-127) and s = 255 (NaN).
            raw: f32 = u32_to_f32((s << 23) | ((1 - min(s, 1) + ((s + 1) >> 8)) << 22)) * flex
            if raw > fmax:
                raw = fmax
            sc: f32 = f32(0.0)
            if isfinite(raw):
                sc = raw
            # The code's exponent and mantissa bits in f32 position are its value times 2**-120; 0x7F needs
            # an f32 NaN.
            code: f32 = (
                u32_to_f32(
                    ((codes[idx] & 128) << 24) | ((codes[idx] & 127) << 20) | ((((codes[idx] & 127) + 1) >> 7) * 2139095040)
                )
                * f32(1.329227995784916e36)
            )
            c: f32 = f32(0.0)
            if isfinite(code):
                c = code
            v: f32 = c * sc
            if v > fmax:
                v = fmax
            if v < fmin:
                v = fmin
            out[idx] = v
        return n

    return stdlib_dequant_mxfp8_clamp_flat_f32


@lru_cache(maxsize=8)
def get_dequant_mxfp4_flat_f32(backend: str = "c") -> Any:
    """Table-free MXFP4 decode of whole blocks (`cols % 32 == 0`): 4 elements per CUDA thread, IEEE NaN / Inf."""
    be = _normalize_backend(backend)

    @verified(backend=be)
    def stdlib_dequant_mxfp4_flat_f32(
        codes: Slice[u8],
        scales: Slice[u8],
        flex: f32,
        out: MutSlice[f32],
    ) -> i64:
        requires(len(codes) >= 16)
        requires(len(out) >= 32)
        requires(len(out) == len(codes) * 2)
        requires(len(scales) >= 1)
        requires(len(scales) * 32 == len(out))
        ensures(result >= 32)
        n: i64 = len(out)
        last_code: i64 = len(codes) - 1
        last_scale: i64 = len(scales) - 1
        for idx in prange(0, n):
            sb: i64 = idx // 32
            if sb > last_scale:  # never true; states the bound for the prover
                sb = last_scale
            s: i64 = i64(scales[sb])
            # 2**(s - 127): exponent field s, except s = 0 (subnormal 2**-127) and s = 255 (NaN).
            sc: f32 = u32_to_f32((s << 23) | ((1 - min(s, 1) + ((s + 1) >> 8)) << 22)) * flex
            # The code's exponent and mantissa bits in f32 position are its value times 2**-126.
            cb: i64 = idx // 2
            if cb > last_code:
                cb = last_code
            out[idx] = u32_to_f32((((codes[cb] >> ((idx & 1) * 4)) & 8) << 28) | (((codes[cb] >> ((idx & 1) * 4)) & 7) << 22)) * f32(8.507059173023462e37) * sc
        return n

    return stdlib_dequant_mxfp4_flat_f32


@lru_cache(maxsize=8)
def get_dequant_mxfp4_clamp_flat_f32(backend: str = "c") -> Any:
    """Table-free MXFP4 clamped decode (`ensures(finite(out))`) of whole blocks."""
    be = _normalize_backend(backend)

    @verified(backend=be)
    def stdlib_dequant_mxfp4_clamp_flat_f32(
        codes: Slice[u8],
        scales: Slice[u8],
        flex: f32,
        out: MutSlice[f32],
    ) -> i64:
        requires(len(codes) >= 16)
        requires(len(out) >= 32)
        requires(len(out) == len(codes) * 2)
        requires(len(scales) >= 1)
        requires(len(scales) * 32 == len(out))
        ensures(finite(out))
        ensures(result >= 32)
        n: i64 = len(out)
        last_code: i64 = len(codes) - 1
        last_scale: i64 = len(scales) - 1
        fmax: f32 = f32(3.4028234663852886e38)
        fmin: f32 = f32(-3.4028234663852886e38)
        for idx in prange(0, n):
            sb: i64 = idx // 32
            if sb > last_scale:  # never true; states the bound for the prover
                sb = last_scale
            s: i64 = i64(scales[sb])
            # 2**(s - 127): exponent field s, except s = 0 (subnormal 2**-127) and s = 255 (NaN).
            raw: f32 = u32_to_f32((s << 23) | ((1 - min(s, 1) + ((s + 1) >> 8)) << 22)) * flex
            if raw > fmax:
                raw = fmax
            sc: f32 = f32(0.0)
            if isfinite(raw):
                sc = raw
            # The code's exponent and mantissa bits in f32 position are its value times 2**-126.
            cb: i64 = idx // 2
            if cb > last_code:
                cb = last_code
            code: f32 = u32_to_f32((((codes[cb] >> ((idx & 1) * 4)) & 8) << 28) | (((codes[cb] >> ((idx & 1) * 4)) & 7) << 22)) * f32(8.507059173023462e37)
            c: f32 = f32(0.0)
            if isfinite(code):
                c = code
            v: f32 = c * sc
            if v > fmax:
                v = fmax
            if v < fmin:
                v = fmin
            out[idx] = v
        return n

    return stdlib_dequant_mxfp4_clamp_flat_f32


@lru_cache(maxsize=8)
def get_quant_mxfp8_u8(backend: str = "c") -> Any:
    """MXFP8 quantizer. Works on f32 bit patterns, so rounding does not depend on the FP environment."""
    be = _normalize_backend(backend)

    @verified(backend=be)
    def stdlib_quant_mxfp8_u8(
        src: Slice2D[f32],
        out_codes: MutSlice2D[u8],
        out_scales: MutSlice2D[u8],
    ) -> i64:
        requires(rows(src) >= 1)
        requires(cols(src) >= 1)
        requires(rows(out_codes) == rows(src))
        requires(cols(out_codes) == cols(src))
        requires(rows(out_scales) == rows(src))
        requires(cols(out_scales) >= 1)
        requires(finite(src))
        ensures(result >= 1)
        n_rows: i64 = rows(src)
        n_cols: i64 = cols(src)
        n_blocks: i64 = cols(out_scales)
        for r in prange(0, n_rows):
            for b in range(0, n_blocks):
                lo: i64 = b * 32
                hi: i64 = lo + 32
                if hi > n_cols:
                    hi = n_cols
                amax: i64 = 0
                for c in range(lo, hi):
                    ab: i64 = i64(f32_to_u32(src[r, c])) & 2147483647
                    if ab > amax:
                        amax = ab
                # Smallest s with max|x| <= 448 * 2**(s - 127); 448 = 1.75 * 2**8.
                s: i64 = (amax >> 23) - 8
                if (amax & 8388607) > 6291456:
                    s = s + 1
                if s < 0:
                    s = 0
                if amax == 0:
                    s = 127
                if amax >= 2139095040:
                    s = 255
                    out_scales[r, b] = u8(255)
                    for c in range(lo, hi):
                        out_codes[r, c] = u8(127)
                else:
                    out_scales[r, b] = u8(s)
                    # 2**(127 - s) is a normal f32 and the product is exact unless far below one code step.
                    mult: f32 = u32_to_f32(((254 - s) & 255) << 23)
                    for c in range(lo, hi):
                        yb: i64 = i64(f32_to_u32(src[r, c] * mult))
                        sig: i64 = (yb & 8388607) | 8388608
                        t: i64 = ((yb >> 23) & 255) - 127
                        shift: i64 = 20
                        if t < -6:
                            shift = 14 - t
                            t = -6
                        if t > 8:
                            t = 8
                        if shift > 25:
                            shift = 25
                        if shift < 20:
                            shift = 20
                        half: i64 = 1 << (shift - 1)
                        q: i64 = sig >> shift
                        rem: i64 = sig & ((1 << shift) - 1)
                        if rem > half:
                            q = q + 1
                        elif rem == half:
                            q = q + (q & 1)
                        code: i64 = ((t + 6) << 3) + q
                        if s >= 247:
                            if code > 119:
                                code = 119
                        if code > 126:
                            code = 126
                        out_codes[r, c] = u8(((yb >> 24) & 128) | code)
        return n_rows

    return stdlib_quant_mxfp8_u8


@lru_cache(maxsize=8)
def get_quant_mxfp4_u8(backend: str = "c") -> Any:
    """MXFP4 quantizer, two codes per byte with the even element in the low nibble."""
    be = _normalize_backend(backend)

    @verified(backend=be)
    def stdlib_quant_mxfp4_u8(
        src: Slice2D[f32],
        out_codes: MutSlice2D[u8],
        out_scales: MutSlice2D[u8],
    ) -> i64:
        requires(rows(src) >= 1)
        requires(cols(src) >= 2)
        requires(cols(out_codes) >= 1)
        requires(cols(src) == cols(out_codes) * 2)
        requires(rows(out_codes) == rows(src))
        requires(rows(out_scales) == rows(src))
        requires(cols(out_scales) >= 1)
        requires(finite(src))
        ensures(result >= 1)
        n_rows: i64 = rows(src)
        n_bytes: i64 = cols(out_codes)
        n_cols: i64 = cols(src)
        n_blocks: i64 = cols(out_scales)
        for r in prange(0, n_rows):
            for b in range(0, n_blocks):
                lo: i64 = b * 16
                hi: i64 = lo + 16
                if hi > n_bytes:
                    hi = n_bytes
                amax: i64 = 0
                for j in range(lo, hi):
                    c: i64 = j * 2
                    if c >= 0 and c + 1 < n_cols:
                        a0: i64 = i64(f32_to_u32(src[r, c])) & 2147483647
                        a1: i64 = i64(f32_to_u32(src[r, c + 1])) & 2147483647
                        if a0 > amax:
                            amax = a0
                        if a1 > amax:
                            amax = a1
                # Smallest s with max|x| <= 6 * 2**(s - 127); 6 = 1.5 * 2**2.
                s: i64 = (amax >> 23) - 2
                if (amax & 8388607) > 4194304:
                    s = s + 1
                if s < 0:
                    s = 0
                if amax == 0:
                    s = 127
                if amax >= 2139095040:
                    s = 255
                    out_scales[r, b] = u8(255)
                    for j in range(lo, hi):
                        out_codes[r, j] = u8(0)
                else:
                    out_scales[r, b] = u8(s)
                    mult: f32 = u32_to_f32(((254 - s) & 255) << 23)
                    for j in range(lo, hi):
                        packed: i64 = 0
                        for h in range(0, 2):
                            c2: i64 = j * 2 + h
                            if c2 >= 0 and c2 < n_cols:
                                yb: i64 = i64(f32_to_u32(src[r, c2] * mult))
                                sig: i64 = (yb & 8388607) | 8388608
                                t: i64 = ((yb >> 23) & 255) - 127
                                shift: i64 = 22
                                if t < 0:
                                    shift = 22 - t
                                    t = 0
                                if t > 2:
                                    t = 2
                                if shift > 25:
                                    shift = 25
                                if shift < 22:
                                    shift = 22
                                half: i64 = 1 << (shift - 1)
                                q: i64 = sig >> shift
                                rem: i64 = sig & ((1 << shift) - 1)
                                if rem > half:
                                    q = q + 1
                                elif rem == half:
                                    q = q + (q & 1)
                                code: i64 = (t << 1) + q
                                if s >= 253:
                                    if code > 5:
                                        code = 5
                                if code > 7:
                                    code = 7
                                nib: i64 = ((yb >> 28) & 8) | code
                                if h == 0:
                                    packed = nib
                                else:
                                    packed = packed | (nib << 4)
                        out_codes[r, j] = u8(packed & 255)
        return n_rows

    return stdlib_quant_mxfp4_u8


@lru_cache(maxsize=8)
def get_mxfp8_gemm_f32(backend: str = "c") -> Any:
    """`out = decode(codes) @ x`, accumulated in increasing `k`.

    The CPU build neither reassociates nor contracts. The CUDA driver may fuse each multiply-add, so the
    last bits can differ between CPU and CUDA.
    """
    be = _normalize_backend(backend)

    @verified(backend=be, strict_fp=True)
    def stdlib_mxfp8_gemm_f32(
        codes: Slice2D[u8],
        scales: Slice2D[u8],
        code_lut: Slice[f32],
        scale_lut: Slice[f32],
        x: Slice2D[f32],
        out: MutSlice2D[f32],
    ) -> i64:
        requires(rows(codes) >= 1)
        requires(cols(codes) >= 1)
        requires(rows(scales) == rows(codes))
        requires(cols(scales) >= 1)
        requires(rows(x) == cols(codes))
        requires(cols(x) >= 1)
        requires(rows(out) == rows(codes))
        requires(cols(out) == cols(x))
        requires(len(code_lut) == 256)
        requires(len(scale_lut) == 256)
        requires(finite(x))
        ensures(result >= 1)
        n_rows: i64 = rows(codes)
        n_k: i64 = cols(codes)
        n_blocks: i64 = cols(scales)
        n_out: i64 = cols(x)
        for r in prange(0, n_rows):
            for c in range(0, n_out):
                out[r, c] = f32(0.0)
            for b in range(0, n_blocks):
                lo: i64 = b * 32
                hi: i64 = lo + 32
                if hi > n_k:
                    hi = n_k
                sc: f32 = scale_lut[i64(scales[r, b])]
                for k in range(lo, hi):
                    w: f32 = code_lut[i64(codes[r, k])] * sc
                    for c in range(0, n_out):
                        out[r, c] = out[r, c] + w * x[k, c]
        return n_rows

    return stdlib_mxfp8_gemm_f32


# --------------------------------------------------------------------------- decode tables


def _decode_code(fmt: str, code: int) -> float:
    exp_bits, man_bits, bias = (4, 3, 7) if fmt == "mxfp8" else (2, 1, 1)
    mag = code & ((1 << (exp_bits + man_bits)) - 1)
    exp, man = mag >> man_bits, mag & ((1 << man_bits) - 1)
    if fmt == "mxfp8" and mag == 0x7F:
        return math.nan
    val = math.ldexp(man, 1 - bias - man_bits) if exp == 0 else math.ldexp((1 << man_bits) + man, exp - bias - man_bits)
    return -val if code >> (exp_bits + man_bits) else val


@lru_cache(maxsize=32)
def _luts(fmt: str, clamp: bool, flex: float) -> PyTuple[Any, Any]:
    n_codes = 256 if fmt == "mxfp8" else 16
    code = np.array([_decode_code(fmt, c) for c in range(n_codes)], dtype=np.float32)
    with np.errstate(over="ignore"):
        scale = np.array([math.ldexp(1.0, s - 127) * flex for s in range(255)] + [math.nan], dtype=np.float32)
    if clamp:
        code = np.nan_to_num(code, nan=0.0)
        scale = np.nan_to_num(scale, nan=0.0, posinf=_FLT_MAX)
    code.flags.writeable = scale.flags.writeable = False
    return code, scale


_TORCH_LUTS: Dict[Any, PyTuple[Any, Any]] = {}


def _luts_for(like: Any, fmt: str, clamp: bool, flex: float) -> PyTuple[Any, Any]:
    if np is None:
        raise ImportError("nytro.stdlib.mxfp requires numpy")
    if not _is_torch_tensor(like):
        return _luts(fmt, clamp, flex)
    import torch  # type: ignore

    key = (fmt, clamp, flex, str(like.device))
    if key not in _TORCH_LUTS:
        code, scale = _luts(fmt, clamp, flex)
        _TORCH_LUTS[key] = tuple(torch.from_numpy(t.copy()).to(like.device) for t in (code, scale))  # type: ignore[assignment]
    return _TORCH_LUTS[key]


# --------------------------------------------------------------------------- argument handling


def _as_2d(x: Any, dtype: str, name: str, like: Any = None) -> PyTuple[Any, PyTuple[int, ...]]:
    """Contiguous `[rows, cols]` view (or copy) of `x`, plus its original shape."""
    if _is_torch_tensor(x):
        import torch  # type: ignore

        want = getattr(torch, dtype)
        if dtype == "uint8" and x.dtype != want:
            raise TypeError(f"{name} must have dtype uint8, got {x.dtype}")
        arr = x.detach().to(dtype=want, device=like.device if like is not None else None).contiguous()
    else:
        if np is None:
            raise ImportError("nytro.stdlib.mxfp requires numpy")
        if like is not None and _is_torch_tensor(like):
            raise TypeError(f"{name} must be a torch.Tensor like the other arguments")
        arr = np.asarray(x)
        if dtype == "uint8" and arr.dtype != np.uint8:
            raise TypeError(f"{name} must have dtype uint8, got {arr.dtype}")
        arr = np.ascontiguousarray(arr, dtype=getattr(np, dtype))
    shape = tuple(int(d) for d in arr.shape)
    if len(shape) not in (1, 2) or 0 in shape:
        raise ValueError(f"{name} must be a non-empty 1D or 2D array, got shape {shape}")
    return (arr.reshape(1, -1) if len(shape) == 1 else arr), shape


def _out(out: Any, shape: PyTuple[int, ...], dtype: str, like: Any, name: str) -> Any:
    """Allocate an output like `like`, or validate the caller's buffer without ever copying it."""
    if _is_torch_tensor(like):
        import torch  # type: ignore

        want: Any = getattr(torch, dtype)
        if out is None:
            return torch.empty(shape, dtype=want, device=like.device)
        ok = _is_torch_tensor(out) and out.dtype == want and out.device == like.device and out.is_contiguous()
    else:
        want = np.dtype(dtype)
        if out is None:
            return np.empty(shape, dtype=want)
        ok = isinstance(out, np.ndarray) and out.dtype == want and out.flags.c_contiguous and out.flags.writeable
    if not ok or tuple(out.shape) != tuple(shape):
        raise ValueError(f"{name} must be a writable contiguous {dtype} array of shape {tuple(shape)}")
    return out


def _row_view(x: Any) -> Any:
    return x.reshape(1, -1) if x.ndim == 1 else x


def _scales(scales: Any, n_rows: int, n_cols: int, like: Any) -> PyTuple[Any, float]:
    flex = 1.0
    if isinstance(scales, BlockScale):
        scales, flex = scales.exponents, _f32(scales.flex.scale)
    arr, _ = _as_2d(scales, "uint8", "scales", like)
    want = (n_rows, (n_cols + BLOCK_SIZE - 1) // BLOCK_SIZE)
    if tuple(arr.shape) != want:
        raise ValueError(f"scales must have shape {want} for a {n_rows}x{n_cols} matrix, got {tuple(arr.shape)}")
    return arr, flex


def _backend_for(backend: str, x: Any) -> str:
    return _normalize_backend(backend, is_cuda=bool(getattr(x, "is_cuda", False)))


def _raise_if_nonfinite(out: Any, what: str) -> None:
    if _is_torch_tensor(out):
        ok = bool(out.isfinite().all())
    else:
        ok = bool(np.isfinite(out).all())
    if not ok:
        raise ValueError(
            f"{what}: result is not finite (NaN code, NaN scale 0xFF, or f32 overflow); "
            "pass on_nonfinite='propagate' to keep IEEE NaN / Inf"
        )


def _dequant(fmt: str, codes: Any, scales: Any, out: Any, on_nonfinite: str, backend: str) -> Any:
    name = f"dequant_{fmt}_f32"
    if on_nonfinite not in ("raise", "propagate", "clamp"):
        raise ValueError(f"on_nonfinite must be 'raise', 'propagate' or 'clamp', got {on_nonfinite!r}")
    per_byte = 1 if fmt == "mxfp8" else 2
    ca, shape = _as_2d(codes, "uint8", "codes")
    n_rows, n_cols = int(ca.shape[0]), int(ca.shape[1]) * per_byte
    sa, flex = _scales(scales, n_rows, n_cols, ca)
    dst = _out(out, shape[:-1] + (n_cols,), "float32", ca, "out")
    clamp = on_nonfinite == "clamp"
    be = _backend_for(backend, ca)
    if be == "cuda" and n_cols % BLOCK_SIZE == 0:
        flat_getter = {
            ("mxfp8", False): get_dequant_mxfp8_flat_f32,
            ("mxfp8", True): get_dequant_mxfp8_clamp_flat_f32,
            ("mxfp4", False): get_dequant_mxfp4_flat_f32,
            ("mxfp4", True): get_dequant_mxfp4_clamp_flat_f32,
        }[(fmt, clamp)]
        fn = flat_getter(be)
        _sync_if_cuda(fn, ca)
        fn(ca.reshape(-1), sa.reshape(-1), flex, dst.reshape(-1))
    else:
        getter = {
            ("mxfp8", False): get_dequant_mxfp8_f32,
            ("mxfp8", True): get_dequant_mxfp8_clamp_f32,
            ("mxfp4", False): get_dequant_mxfp4_f32,
            ("mxfp4", True): get_dequant_mxfp4_clamp_f32,
        }[(fmt, clamp)]
        fn = getter(be)
        code_lut, scale_lut = _luts_for(ca, fmt, clamp, flex)
        _sync_if_cuda(fn, ca)
        fn(ca, sa, code_lut, scale_lut, _row_view(dst))
    if on_nonfinite == "raise":
        _raise_if_nonfinite(dst, name)
    return dst


def dequant_mxfp8_f32(
    codes: Any,
    scales: Any,
    *,
    out: Optional[Any] = None,
    on_nonfinite: str = "raise",
    backend: str = "auto",
) -> Any:
    """Decode MXFP8 `uint8` codes `[rows, cols]` (or `[cols]`) to f32.

    `scales` is a `uint8` E8M0 array `[rows, ceil(cols / 32)]` or a `BlockScale`. With
    `on_nonfinite="raise"`, a caller-supplied `out` has already been written when the error is raised.
    """
    return _dequant("mxfp8", codes, scales, out, on_nonfinite, backend)


def dequant_mxfp4_f32(
    codes: Any,
    scales: Any,
    *,
    out: Optional[Any] = None,
    on_nonfinite: str = "raise",
    backend: str = "auto",
) -> Any:
    """Decode packed MXFP4 bytes `[rows, cols / 2]` to f32 `[rows, cols]`. See `dequant_mxfp8_f32`."""
    return _dequant("mxfp4", codes, scales, out, on_nonfinite, backend)


def _quant(fmt: str, x: Any, out_codes: Any, out_scales: Any, backend: str) -> PyTuple[Any, Any]:
    xa, shape = _as_2d(x, "float32", "x")
    n_rows, n_cols = int(xa.shape[0]), int(xa.shape[1])
    if fmt == "mxfp4" and n_cols % 2:
        raise ValueError(f"quant_mxfp4_u8 packs two codes per byte and needs an even cols, got {n_cols}")
    code_cols = n_cols if fmt == "mxfp8" else n_cols // 2
    codes = _out(out_codes, shape[:-1] + (code_cols,), "uint8", xa, "out_codes")
    scales = _out(out_scales, shape[:-1] + ((n_cols + BLOCK_SIZE - 1) // BLOCK_SIZE,), "uint8", xa, "out_scales")
    fn = (get_quant_mxfp8_u8 if fmt == "mxfp8" else get_quant_mxfp4_u8)(_backend_for(backend, xa))
    _sync_if_cuda(fn, xa)
    fn(xa, _row_view(codes), _row_view(scales))
    return codes, scales


def quant_mxfp8_u8(
    x: Any, *, out_codes: Optional[Any] = None, out_scales: Optional[Any] = None, backend: str = "auto"
) -> PyTuple[Any, Any]:
    """Quantize f32 `[rows, cols]` (or `[cols]`) to MXFP8. Returns `(codes, scales)` as `uint8` arrays."""
    return _quant("mxfp8", x, out_codes, out_scales, backend)


def quant_mxfp4_u8(
    x: Any, *, out_codes: Optional[Any] = None, out_scales: Optional[Any] = None, backend: str = "auto"
) -> PyTuple[Any, Any]:
    """Quantize f32 `[rows, cols]` with even `cols` to packed MXFP4. Returns `(codes, scales)`."""
    return _quant("mxfp4", x, out_codes, out_scales, backend)


def mxfp8_gemm_f32(
    codes: Any,
    scales: Any,
    x: Any,
    *,
    out: Optional[Any] = None,
    on_nonfinite: str = "raise",
    backend: str = "auto",
) -> Any:
    """`decode(codes, scales) @ x` for an MXFP8 matrix `[M, K]` and f32 `x` `[K, N]`."""
    if on_nonfinite not in ("raise", "propagate"):
        raise ValueError(f"on_nonfinite must be 'raise' or 'propagate', got {on_nonfinite!r}")
    ca, _ = _as_2d(codes, "uint8", "codes")
    n_rows, n_k = int(ca.shape[0]), int(ca.shape[1])
    sa, flex = _scales(scales, n_rows, n_k, ca)
    xa, x_shape = _as_2d(x, "float32", "x", ca)
    if len(x_shape) != 2 or x_shape[0] != n_k:
        raise ValueError(f"x must have shape [{n_k}, N], got {x_shape}")
    dst = _out(out, (n_rows, x_shape[1]), "float32", ca, "out")
    code_lut, scale_lut = _luts_for(ca, "mxfp8", False, flex)
    fn = get_mxfp8_gemm_f32(_backend_for(backend, ca))
    _sync_if_cuda(fn, ca)
    fn(ca, sa, code_lut, scale_lut, xa, dst)
    if on_nonfinite == "raise":
        _raise_if_nonfinite(dst, "mxfp8_gemm_f32")
    return dst


def mxfp8_matvec_f32(
    codes: Any,
    scales: Any,
    x: Any,
    *,
    out: Optional[Any] = None,
    on_nonfinite: str = "raise",
    backend: str = "auto",
) -> Any:
    """`decode(codes, scales) @ x` for an MXFP8 matrix `[M, K]` and an f32 vector `x` `[K]`."""
    if getattr(x, "ndim", 1) != 1:
        raise ValueError(f"mxfp8_matvec_f32 expects a 1D x, got shape {tuple(x.shape)}")
    if not _is_torch_tensor(x) and np is not None:
        x = np.asarray(x, dtype=np.float32)
    dst = None if out is None else out.reshape(-1, 1)
    res = mxfp8_gemm_f32(codes, scales, x.reshape(-1, 1), out=dst, on_nonfinite=on_nonfinite, backend=backend)
    return res.reshape(-1) if out is None else out
