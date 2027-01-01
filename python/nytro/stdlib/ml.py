"""Pre-verified ML kernels (`nytro.stdlib.ml`)."""

from __future__ import annotations

from functools import lru_cache
import math
from typing import Any, Optional

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

from nytro import (
    MutSlice,
    MutSlice2D,
    MutSlice3D,
    Slice,
    Slice2D,
    Slice3D,
    cols,
    dim0,
    dim1,
    dim2,
    ensures,
    exp,
    f32,
    f64,
    finite,
    i64,
    log,
    prange,
    requires,
    rows,
    sqrt,
    tanh,
    u8,
    verified,
)


@lru_cache(maxsize=1)
def get_rmsnorm() -> Any:
    @verified
    def stdlib_rmsnorm(x: Slice[f64], w: Slice[f64], out: MutSlice[f64], eps: f64) -> f64:
        requires(len(x) >= 1)
        requires(len(w) == len(x))
        requires(len(out) == len(x))
        requires(len(x) <= 10000000)
        requires(all_in(x, -1e150, 1e150))
        requires(finite(w))
        requires(eps > 0.0)
        requires(eps <= 1e300)
        ensures(result > 0.0)
        ensures(finite(result))
        ss: f64 = 0.0
        for i in range(0, len(x)):
            ss += x[i] * x[i]
        inv: f64 = 1.0 / sqrt(ss / f64(len(x)) + eps)
        for i in range(0, len(x)):
            out[i] = x[i] * inv * w[i]
        return inv

    return stdlib_rmsnorm


@lru_cache(maxsize=1)
def get_rmsnorm_f32() -> Any:
    @verified
    def stdlib_rmsnorm_f32(x: Slice[f32], w: Slice[f32], out: MutSlice[f32], eps: f32) -> f32:
        requires(len(x) >= 1)
        requires(len(w) == len(x))
        requires(len(out) == len(x))
        requires(len(x) <= 10000000)
        requires(finite(x))
        requires(finite(w))
        requires(finite(eps))
        requires(eps > 0.0)
        ensures(result > 0.0)
        ensures(finite(result))
        ss: f64 = 0.0
        for i in range(0, len(x)):
            v: f64 = f64(x[i])
            ss += v * v
        inv: f32 = f32(1.0 / sqrt(ss / f64(len(x)) + f64(eps)))
        for i in range(0, len(x)):
            out[i] = x[i] * inv * w[i]
        return inv

    return stdlib_rmsnorm_f32


@lru_cache(maxsize=1)
def get_gelu() -> Any:
    @verified
    def stdlib_gelu(x: Slice[f64], out: MutSlice[f64]) -> i64:
        requires(len(x) >= 1)
        requires(len(out) == len(x))
        requires(len(x) <= 10000000)
        requires(finite(x))
        ensures(result >= 1)
        for i in range(0, len(x)):
            v: f64 = x[i]
            inner: f64 = 0.7978845608028654 * (v + 0.044715 * v * v * v)
            out[i] = 0.5 * v * (1.0 + tanh(inner))
        return len(x)

    return stdlib_gelu


@lru_cache(maxsize=1)
def get_gelu_f32() -> Any:
    @verified
    def stdlib_gelu_f32(x: Slice[f32], out: MutSlice[f32]) -> i64:
        requires(len(x) >= 1)
        requires(len(out) == len(x))
        requires(len(x) <= 10000000)
        requires(finite(x))
        ensures(result >= 1)
        c0: f32 = f32(0.7978845608028654)
        c1: f32 = f32(0.044715)
        half: f32 = f32(0.5)
        one: f32 = f32(1.0)
        for i in prange(0, len(x)):
            v: f32 = x[i]
            inner: f32 = c0 * (v + c1 * v * v * v)
            out[i] = half * v * (one + tanh(inner))
        return len(x)

    return stdlib_gelu_f32


@lru_cache(maxsize=1)
def get_softmax() -> Any:
    @verified
    def stdlib_softmax(x: Slice[f64], out: MutSlice[f64]) -> f64:
        requires(len(x) >= 1)
        requires(len(out) == len(x))
        requires(len(x) <= 10000000)
        requires(finite(x))
        ensures(result > 0.0)
        mx: f64 = x[0]
        for i in range(1, len(x)):
            if x[i] > mx:
                mx = x[i]
        se: f64 = 0.0
        for i in range(0, len(x)):
            e: f64 = exp(x[i] - mx)
            out[i] = e
            se += e
        if se < 1.0:
            se = 1.0
        inv: f64 = 1.0 / se
        for i in range(0, len(x)):
            out[i] = out[i] * inv
        return se

    return stdlib_softmax


@lru_cache(maxsize=1)
def get_softmax_f32() -> Any:
    @verified
    def stdlib_softmax_f32(x: Slice[f32], out: MutSlice[f32]) -> f32:
        requires(len(x) >= 1)
        requires(len(out) == len(x))
        requires(len(x) <= 10000000)
        requires(finite(x))
        ensures(result > 0.0)
        mx: f32 = x[0]
        for i in range(1, len(x)):
            if x[i] > mx:
                mx = x[i]
        se: f32 = f32(0.0)
        for i in range(0, len(x)):
            e: f32 = exp(x[i] - mx)
            out[i] = e
            se += e
        if se < f32(1.0):
            se = f32(1.0)
        inv: f32 = f32(1.0) / se
        for i in range(0, len(x)):
            out[i] = out[i] * inv
        return se

    return stdlib_softmax_f32


@lru_cache(maxsize=1)
def get_row_softmax_2d_f32() -> Any:
    @verified
    def stdlib_row_softmax_2d_f32(x: Slice2D[f32], out: MutSlice2D[f32]) -> i64:
        requires(rows(x) >= 1)
        requires(cols(x) >= 1)
        requires(rows(out) == rows(x))
        requires(cols(out) == cols(x))
        requires(rows(x) <= 10000000)
        requires(cols(x) <= 10000000)
        requires(finite(x))
        ensures(result >= 1)
        n_rows: i64 = rows(x)
        n_cols: i64 = cols(x)
        for r in prange(0, n_rows):
            mx: f32 = x[r, 0]
            for c in range(1, n_cols):
                v: f32 = x[r, c]
                if v > mx:
                    mx = v
            se: f32 = f32(0.0)
            for c in range(0, n_cols):
                e: f32 = exp(x[r, c] - mx)
                out[r, c] = e
                se += e
            if se < f32(1.0):
                se = f32(1.0)
            inv: f32 = f32(1.0) / se
            for c in range(0, n_cols):
                out[r, c] = out[r, c] * inv
        return n_rows

    return stdlib_row_softmax_2d_f32


@lru_cache(maxsize=1)
def get_shifted_variance_f64() -> Any:
    @verified
    def stdlib_shifted_variance_f64(x: Slice[f64]) -> f64:
        requires(len(x) >= 1)
        requires(len(x) <= 10000000)
        requires(finite(x))
        ensures(result >= 0.0)
        n: i64 = len(x)
        s: f64 = 0.0
        for i in range(0, n):
            s += x[i]
        mean: f64 = s / f64(n)
        ss: f64 = 0.0
        for i in range(0, n):
            d: f64 = x[i] - mean
            ss += d * d
        return ss / f64(n)

    return stdlib_shifted_variance_f64


@lru_cache(maxsize=1)
def get_hwc_u8_to_chw_norm_f32() -> Any:
    @verified
    def stdlib_hwc_u8_to_chw_norm_f32(
        src: Slice3D[u8],
        out: MutSlice3D[f32],
        inv_s0: f32,
        inv_s1: f32,
        inv_s2: f32,
        m0: f32,
        m1: f32,
        m2: f32,
    ) -> i64:
        requires(dim0(src) >= 1)
        requires(dim1(src) >= 1)
        requires(dim2(src) == 3)
        requires(dim0(out) == 3)
        requires(dim1(out) == dim0(src))
        requires(dim2(out) == dim1(src))
        requires(dim0(src) <= 65536)
        requires(dim1(src) <= 65536)
        requires(finite(inv_s0))
        requires(finite(inv_s1))
        requires(finite(inv_s2))
        requires(finite(m0))
        requires(finite(m1))
        requires(finite(m2))
        ensures(result >= 1)
        h: i64 = dim0(src)
        w: i64 = dim1(src)
        for r in prange(0, h):
            for c in range(0, w):
                out[0, r, c] = f32(src[r, c, 0]) * inv_s0 + m0
                out[1, r, c] = f32(src[r, c, 1]) * inv_s1 + m1
                out[2, r, c] = f32(src[r, c, 2]) * inv_s2 + m2
        return h * w

    return stdlib_hwc_u8_to_chw_norm_f32


def rmsnorm(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    xa = np.ascontiguousarray(x, dtype=np.float64)
    wa = np.ascontiguousarray(w, dtype=np.float64)
    out = np.empty_like(xa)
    get_rmsnorm()(xa, wa, out, float(eps))
    return out


def _validate_out_f32(
    out: np.ndarray, expected_shape: tuple[int, ...], fn_name: str
) -> np.ndarray:
    if not isinstance(out, np.ndarray):
        raise ValueError(
            f"{fn_name} expects out to be a numpy.ndarray, got {type(out).__name__}"
        )
    if out.dtype != np.float32:
        raise ValueError(f"{fn_name} expects out dtype float32, got {out.dtype}")
    if not out.flags.c_contiguous:
        raise ValueError(f"{fn_name} expects out to be C-contiguous")
    if not out.flags.writeable:
        raise ValueError(f"{fn_name} expects out to be writeable")
    if out.shape != expected_shape:
        raise ValueError(
            f"{fn_name} expects out shape {expected_shape}, got {out.shape}"
        )
    return out


def rmsnorm_f32(
    x: np.ndarray,
    w: np.ndarray,
    eps: float = 1e-6,
    out: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Verified `f32` RMSNorm. Optional `out` must be a non-aliasing writable C-contiguous `f32` array."""
    eps_f64 = float(eps)
    if not math.isfinite(eps_f64):
        raise ValueError(f"eps must be finite, got {eps!r}")
    eps_f32 = np.float32(eps_f64)
    if not math.isfinite(float(eps_f32)) or float(eps_f32) <= 0.0:
        raise ValueError(
            f"eps={eps!r} is not strictly positive and finite after narrowing to float32"
        )
    xa = (
        x
        if isinstance(x, np.ndarray)
        and x.dtype == np.float32
        and x.ndim == 1
        and x.flags.c_contiguous
        else np.ascontiguousarray(x, dtype=np.float32)
    )
    wa = (
        w
        if isinstance(w, np.ndarray)
        and w.dtype == np.float32
        and w.ndim == 1
        and w.flags.c_contiguous
        else np.ascontiguousarray(w, dtype=np.float32)
    )
    res = (
        np.empty_like(xa)
        if out is None
        else _validate_out_f32(out, xa.shape, "rmsnorm_f32")
    )
    get_rmsnorm_f32()(xa, wa, res, float(eps_f32))
    return res


def gelu(x: np.ndarray) -> np.ndarray:
    xa = np.ascontiguousarray(x, dtype=np.float64)
    out = np.empty_like(xa)
    get_gelu()(xa, out)
    return out


def gelu_f32(x: np.ndarray, out: Optional[np.ndarray] = None) -> np.ndarray:
    """Verified `f32` tanh-GELU. Optional `out` must be a non-aliasing writable C-contiguous `f32` array."""
    xa = (
        x
        if isinstance(x, np.ndarray)
        and x.dtype == np.float32
        and x.ndim == 1
        and x.flags.c_contiguous
        else np.ascontiguousarray(x, dtype=np.float32)
    )
    res = (
        np.empty_like(xa)
        if out is None
        else _validate_out_f32(out, xa.shape, "gelu_f32")
    )
    get_gelu_f32()(xa, res)
    return res


def softmax(x: np.ndarray) -> np.ndarray:
    xa = np.ascontiguousarray(x, dtype=np.float64)
    out = np.empty_like(xa)
    get_softmax()(xa, out)
    return out


def softmax_f32(x: np.ndarray, out: Optional[np.ndarray] = None) -> np.ndarray:
    """Verified `f32` softmax. Optional `out` must be a non-aliasing writable C-contiguous `f32` array."""
    xa = (
        x
        if isinstance(x, np.ndarray)
        and x.dtype == np.float32
        and x.ndim == 1
        and x.flags.c_contiguous
        else np.ascontiguousarray(x, dtype=np.float32)
    )
    res = (
        np.empty_like(xa)
        if out is None
        else _validate_out_f32(out, xa.shape, "softmax_f32")
    )
    get_softmax_f32()(xa, res)
    return res


def row_softmax_2d_f32(x: np.ndarray) -> np.ndarray:
    xa = np.ascontiguousarray(x, dtype=np.float32)
    if xa.ndim != 2:
        raise ValueError(f"row_softmax_2d_f32 expects a 2D array, got shape {xa.shape}")
    out = np.empty_like(xa)
    get_row_softmax_2d_f32()(xa, out)
    return out


def shifted_variance_f64(x: np.ndarray, ddof: int = 0) -> float:
    if ddof not in (0, 1):
        raise ValueError(f"ddof must be 0 or 1, got {ddof!r}")
    xa = np.ascontiguousarray(x, dtype=np.float64).ravel()
    n = xa.size
    if n <= ddof:
        return 0.0
    var_pop = float(get_shifted_variance_f64()(xa))
    if ddof == 1:
        return var_pop * (float(n) / float(n - 1))
    return var_pop


def hwc_u8_to_chw_norm_f32(
    img_hwc: np.ndarray,
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> np.ndarray:
    src = np.ascontiguousarray(img_hwc, dtype=np.uint8)
    if src.ndim != 3 or src.shape[2] != 3:
        raise ValueError(f"hwc_u8_to_chw_norm_f32 expects shape (H, W, 3), got {src.shape}")
    h, w, _ = src.shape
    m0_in, m1_in, m2_in = float(mean[0]), float(mean[1]), float(mean[2])
    s0_in, s1_in, s2_in = float(std[0]), float(std[1]), float(std[2])
    if any(not math.isfinite(v) or v == 0.0 for v in (s0_in, s1_in, s2_in)):
        raise ValueError(f"std entries must be finite and non-zero, got {std!r}")
    if any(not math.isfinite(v) for v in (m0_in, m1_in, m2_in)):
        raise ValueError(f"mean entries must be finite, got {mean!r}")
    # Precompute affine FMA coefficients: x_norm = u8 * (1 / (255 * std)) + (-mean / std)
    inv_s0 = float(np.float32(1.0 / (255.0 * s0_in)))
    inv_s1 = float(np.float32(1.0 / (255.0 * s1_in)))
    inv_s2 = float(np.float32(1.0 / (255.0 * s2_in)))
    bias0 = float(np.float32(-m0_in / s0_in))
    bias1 = float(np.float32(-m1_in / s1_in))
    bias2 = float(np.float32(-m2_in / s2_in))
    out = np.empty((3, h, w), dtype=np.float32)
    get_hwc_u8_to_chw_norm_f32()(src, out, inv_s0, inv_s1, inv_s2, bias0, bias1, bias2)
    return out


@lru_cache(maxsize=1)
def get_rgb_to_gray_u8() -> Any:
    @verified
    def stdlib_rgb_to_gray_u8(src: Slice3D[u8], out: MutSlice2D[u8]) -> i64:
        requires(dim0(src) >= 1)
        requires(dim1(src) >= 1)
        requires(dim2(src) == 3)
        requires(rows(out) == dim0(src))
        requires(cols(out) == dim1(src))
        requires(dim0(src) <= 65536)
        requires(dim1(src) <= 65536)
        ensures(result >= 1)
        h: i64 = dim0(src)
        w: i64 = dim1(src)
        for r in prange(0, h):
            for c in range(0, w):
                y: i64 = (
                    19595 * i64(src[r, c, 0])
                    + 38470 * i64(src[r, c, 1])
                    + 7471 * i64(src[r, c, 2])
                    + 32768
                ) >> 16
                if y < 0:
                    y = 0
                if y > 255:
                    y = 255
                out[r, c] = u8(y)
        return h * w

    return stdlib_rgb_to_gray_u8


@lru_cache(maxsize=1)
def get_rgba_to_rgb_u8() -> Any:
    @verified
    def stdlib_rgba_to_rgb_u8(src: Slice3D[u8], out: MutSlice3D[u8]) -> i64:
        requires(dim2(src) == 4)
        requires(dim2(out) == 3)
        requires(dim0(out) == dim0(src))
        requires(dim1(out) == dim1(src))
        requires(dim0(src) >= 1)
        requires(dim1(src) >= 1)
        requires(dim0(src) <= 65536)
        requires(dim1(src) <= 65536)
        ensures(result >= 1)
        h: i64 = dim0(src)
        w: i64 = dim1(src)
        for r in prange(0, h):
            for c in range(0, w):
                out[r, c, 0] = src[r, c, 0]
                out[r, c, 1] = src[r, c, 1]
                out[r, c, 2] = src[r, c, 2]
        return h * w

    return stdlib_rgba_to_rgb_u8


@lru_cache(maxsize=1)
def get_rgba_composite_rgb_u8() -> Any:
    @verified
    def stdlib_rgba_composite_rgb_u8(
        src: Slice3D[u8],
        out: MutSlice3D[u8],
        bg_r: i64,
        bg_g: i64,
        bg_b: i64,
    ) -> i64:
        requires(dim2(src) == 4)
        requires(dim2(out) == 3)
        requires(dim0(out) == dim0(src))
        requires(dim1(out) == dim1(src))
        requires(dim0(src) >= 1)
        requires(dim1(src) >= 1)
        requires(dim0(src) <= 65536)
        requires(dim1(src) <= 65536)
        requires(bg_r >= 0)
        requires(bg_r <= 255)
        requires(bg_g >= 0)
        requires(bg_g <= 255)
        requires(bg_b >= 0)
        requires(bg_b <= 255)
        ensures(result >= 1)
        h: i64 = dim0(src)
        w: i64 = dim1(src)
        for r in prange(0, h):
            for c in range(0, w):
                a: i64 = i64(src[r, c, 3])
                inv_a: i64 = 255 - a
                out[r, c, 0] = u8((i64(src[r, c, 0]) * a + bg_r * inv_a + 127) // 255)
                out[r, c, 1] = u8((i64(src[r, c, 1]) * a + bg_g * inv_a + 127) // 255)
                out[r, c, 2] = u8((i64(src[r, c, 2]) * a + bg_b * inv_a + 127) // 255)
        return h * w

    return stdlib_rgba_composite_rgb_u8


@lru_cache(maxsize=1)
def get_bilinear_resize_rgb_u8() -> Any:
    @verified
    def stdlib_bilinear_resize_rgb_u8(src: Slice3D[u8], out: MutSlice3D[u8]) -> i64:
        requires(dim0(src) >= 1)
        requires(dim1(src) >= 1)
        requires(dim2(src) == 3)
        requires(dim0(out) >= 1)
        requires(dim1(out) >= 1)
        requires(dim2(out) == 3)
        requires(dim0(src) <= 65536)
        requires(dim1(src) <= 65536)
        requires(dim0(out) <= 65536)
        requires(dim1(out) <= 65536)
        ensures(result >= 1)
        ih: i64 = dim0(src)
        iw: i64 = dim1(src)
        oh: i64 = dim0(out)
        ow: i64 = dim1(out)
        max_y: i64 = (ih - 1) * 4096
        max_x: i64 = (iw - 1) * 4096
        for oy in prange(0, oh):
            fy: i64 = ((2 * oy + 1) * ih * 2048) // oh - 2048
            if fy < 0:
                fy = 0
            if fy > max_y:
                fy = max_y
            y0: i64 = fy >> 12
            if y0 < 0:
                y0 = 0
            if y0 >= ih:
                y0 = ih - 1
            y1: i64 = y0 + 1
            if y1 >= ih:
                y1 = ih - 1
            wy: i64 = fy & 4095
            iwy: i64 = 4096 - wy
            for ox in range(0, ow):
                fx: i64 = ((2 * ox + 1) * iw * 2048) // ow - 2048
                if fx < 0:
                    fx = 0
                if fx > max_x:
                    fx = max_x
                x0: i64 = fx >> 12
                if x0 < 0:
                    x0 = 0
                if x0 >= iw:
                    x0 = iw - 1
                x1: i64 = x0 + 1
                if x1 >= iw:
                    x1 = iw - 1
                wx: i64 = fx & 4095
                iwx: i64 = 4096 - wx
                for c in range(0, 3):
                    p00: i64 = i64(src[y0, x0, c])
                    p01: i64 = i64(src[y0, x1, c])
                    p10: i64 = i64(src[y1, x0, c])
                    p11: i64 = i64(src[y1, x1, c])
                    top: i64 = p00 * iwx + p01 * wx
                    bot: i64 = p10 * iwx + p11 * wx
                    val: i64 = (top * iwy + bot * wy + 8388608) >> 24
                    if val < 0:
                        val = 0
                    if val > 255:
                        val = 255
                    out[oy, ox, c] = u8(val)
        return oh * ow

    return stdlib_bilinear_resize_rgb_u8


@lru_cache(maxsize=1)
def get_log10_clamp_f32() -> Any:
    @verified
    def stdlib_log10_clamp_f32(x: Slice[f32], out: MutSlice[f32], min_val: f32) -> i64:
        requires(len(x) >= 1)
        requires(len(out) == len(x))
        requires(len(x) <= 50000000)
        requires(finite(x))
        requires(finite(min_val))
        requires(min_val > 0.0)
        ensures(result >= 1)
        n: i64 = len(x)
        inv_ln10: f32 = f32(0.4342944819032518)
        log_min: f32 = log(min_val) * inv_ln10
        for i in prange(0, n):
            v: f32 = x[i]
            if v > 0.0:
                if v > min_val:
                    out[i] = log(v) * inv_ln10
                else:
                    out[i] = log_min
            else:
                out[i] = log_min
        return n

    return stdlib_log10_clamp_f32


@lru_cache(maxsize=1)
def get_cosine_sim_f32() -> Any:
    @verified
    def stdlib_cosine_sim_f32(a: Slice[f32], b: Slice[f32]) -> f64:
        requires(len(a) >= 1)
        requires(len(b) == len(a))
        requires(len(a) <= 50000000)
        requires(finite(a))
        requires(finite(b))
        ensures(finite(result))
        n: i64 = len(a)
        dot: f64 = 0.0
        na: f64 = 0.0
        nb: f64 = 0.0
        for i in range(0, n):
            ai: f64 = f64(a[i])
            bi: f64 = f64(b[i])
            dot += ai * bi
            na += ai * ai
            nb += bi * bi
        # The smallest non-zero square of an f32 is about 2e-90.
        if na <= 1e-100 or nb <= 1e-100:
            return 0.0
        denom: f64 = sqrt(na) * sqrt(nb)
        return dot / denom

    return stdlib_cosine_sim_f32


def rgb_to_gray_u8(img_hwc: np.ndarray) -> np.ndarray:
    src = np.ascontiguousarray(img_hwc, dtype=np.uint8)
    if src.ndim != 3 or src.shape[2] != 3:
        raise ValueError(f"rgb_to_gray_u8 expects shape (H, W, 3), got {src.shape}")
    h, w, _ = src.shape
    out = np.empty((h, w), dtype=np.uint8)
    get_rgb_to_gray_u8()(src, out)
    return out


def rgba_to_rgb_u8(img_hwca: np.ndarray) -> np.ndarray:
    """Drop the alpha channel (`RGBA -> RGB`, no compositing). Use `rgba_composite_rgb_u8` for alpha-over-background flattening."""
    src = np.ascontiguousarray(img_hwca, dtype=np.uint8)
    if src.ndim != 3 or src.shape[2] != 4:
        raise ValueError(f"rgba_to_rgb_u8 expects shape (H, W, 4), got {src.shape}")
    h, w, _ = src.shape
    out = np.empty((h, w, 3), dtype=np.uint8)
    get_rgba_to_rgb_u8()(src, out)
    return out


def rgba_composite_rgb_u8(
    img_hwca: np.ndarray,
    bg: tuple[int, int, int] = (255, 255, 255),
) -> np.ndarray:
    """Alpha-composite RGBA over a solid RGB background `(c * a + bg * (255 - a) + 127) // 255` (JPEG/white flattening)."""
    src = np.ascontiguousarray(img_hwca, dtype=np.uint8)
    if src.ndim != 3 or src.shape[2] != 4:
        raise ValueError(f"rgba_composite_rgb_u8 expects shape (H, W, 4), got {src.shape}")
    br, bg_g, bb = int(bg[0]), int(bg[1]), int(bg[2])
    if not (0 <= br <= 255 and 0 <= bg_g <= 255 and 0 <= bb <= 255):
        raise ValueError(f"bg channels must be in [0, 255], got {bg!r}")
    h, w, _ = src.shape
    out = np.empty((h, w, 3), dtype=np.uint8)
    get_rgba_composite_rgb_u8()(src, out, br, bg_g, bb)
    return out


def bilinear_resize_rgb_u8(img_hwc: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    xa = np.ascontiguousarray(img_hwc, dtype=np.uint8)
    if xa.ndim != 3 or xa.shape[2] != 3:
        raise ValueError(f"bilinear_resize_rgb_u8 expects shape (H, W, 3), got {xa.shape}")
    h, w, _ = xa.shape
    oh = int(out_h)
    ow = int(out_w)
    if oh < 1 or ow < 1:
        raise ValueError(f"out_h and out_w must be >= 1, got ({oh}, {ow})")
    if h == oh and w == ow:
        return xa.copy()
    out = np.empty((oh, ow, 3), dtype=np.uint8)
    get_bilinear_resize_rgb_u8()(xa, out)
    return out


_LOG10_CLAMP_F32_FN: Any = None
_DEFAULT_LOG10_MIN_F32: float = float(np.float32(1e-10)) if np is not None else 1e-10


def log10_clamp_f32(
    x: np.ndarray,
    min_val: float = 1e-10,
    out: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Verified `f32` `log10(max(x, min_val))`. Optional `out` must be a non-aliasing writable C-contiguous `f32` array."""
    global _LOG10_CLAMP_F32_FN
    if min_val == 1e-10:
        min_f32_val = _DEFAULT_LOG10_MIN_F32
    else:
        min_f64 = float(min_val)
        if not math.isfinite(min_f64):
            raise ValueError(f"min_val must be finite, got {min_val!r}")
        min_f32_val = float(np.float32(min_f64))
        if not math.isfinite(min_f32_val) or min_f32_val <= 0.0:
            raise ValueError(
                f"min_val={min_val!r} is not strictly positive and finite after narrowing to float32"
            )
    if (
        isinstance(x, np.ndarray)
        and x.dtype == np.float32
        and x.flags.c_contiguous
    ):
        xa = x
        x_flat = x if x.ndim == 1 else x.ravel()
    else:
        xa = np.ascontiguousarray(x, dtype=np.float32)
        x_flat = xa if xa.ndim == 1 else xa.ravel()
    if out is None:
        res = np.empty_like(xa)
    else:
        res = _validate_out_f32(out, xa.shape, "log10_clamp_f32")
    res_flat = res if res.ndim == 1 else res.ravel()
    kfn = _LOG10_CLAMP_F32_FN
    if kfn is None:
        kfn = get_log10_clamp_f32()
        _LOG10_CLAMP_F32_FN = kfn
    kfn(x_flat, res_flat, min_f32_val)
    return res


def cosine_sim_f32(a: np.ndarray, b: np.ndarray) -> float:
    aa = np.ascontiguousarray(a, dtype=np.float32).ravel()
    ba = np.ascontiguousarray(b, dtype=np.float32).ravel()
    if aa.size != ba.size:
        raise ValueError(f"cosine_sim_f32 expects equal-length arrays, got {aa.size} and {ba.size}")
    r = float(get_cosine_sim_f32()(aa, ba))
    if r > 1.0:
        return 1.0
    if r < -1.0:
        return -1.0
    return r


from nytro.cce import (  # noqa: E402
    cut_cross_entropy,
    cut_cross_entropy_backward,
    estimate_logit_bytes_saved,
    get_cce_proof_summary,
)
from nytro.training import (  # noqa: E402
    dpo_loss,
    get_training_proof_summary,
    grpo_loss,
    rope,
    swiglu,
)

__all__ = [
    "get_rmsnorm",
    "get_rmsnorm_f32",
    "get_gelu",
    "get_gelu_f32",
    "get_softmax",
    "get_softmax_f32",
    "get_row_softmax_2d_f32",
    "get_shifted_variance_f64",
    "get_hwc_u8_to_chw_norm_f32",
    "get_rgb_to_gray_u8",
    "get_rgba_to_rgb_u8",
    "get_bilinear_resize_rgb_u8",
    "get_log10_clamp_f32",
    "get_cosine_sim_f32",
    "rmsnorm",
    "rmsnorm_f32",
    "gelu",
    "gelu_f32",
    "softmax",
    "softmax_f32",
    "row_softmax_2d_f32",
    "shifted_variance_f64",
    "hwc_u8_to_chw_norm_f32",
    "rgb_to_gray_u8",
    "rgba_to_rgb_u8",
    "bilinear_resize_rgb_u8",
    "log10_clamp_f32",
    "cosine_sim_f32",
    "cut_cross_entropy",
    "cut_cross_entropy_backward",
    "estimate_logit_bytes_saved",
    "get_cce_proof_summary",
    "swiglu",
    "rope",
    "grpo_loss",
    "dpo_loss",
    "get_training_proof_summary",
]
