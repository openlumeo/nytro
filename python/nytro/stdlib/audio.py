"""Pre-verified Audio DSP kernels (`nytro.stdlib.audio`).

Zero-dependency verified replacements for common audio preprocessing paths
across `vllm-omni`, `vllm`, `truss`, and `hermes-agent`:
  - `pcm_clamp_f32` / `get_pcm_clamp_f32` — hard limiter / gain scaling into `[-limit, limit]`
  - `preemphasis_f32` / `get_preemphasis_f32` — first-order FIR pre-emphasis filter
    (`y[0] = x[0]`, `y[i] = x[i] - coeff * x[i - 1]`)
  - `rms_energy_f32` / `get_rms_sumsq_f32` — single-pass `f64`-accumulated RMS energy
  - `silence_trim_bounds_f32` / `get_silence_trim_bounds_f32` — leading/trailing
    amplitude threshold trim indices `[start, end)`
"""

from __future__ import annotations

from array import array
from functools import lru_cache
import math
import struct
from typing import Any, Tuple as PyTuple

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

from nytro import (
    MutSlice,
    Slice,
    ensures,
    f32,
    f64,
    finite,
    i64,
    prange,
    requires,
    verified,
)


def _check_finite_f32(val: Any, name: str, *, nonneg: bool = False) -> float:
    x = float(val)
    if not math.isfinite(x):
        raise ValueError(f"{name} must be finite, got {val!r}")
    try:
        x32 = struct.unpack("f", struct.pack("f", x))[0]
    except OverflowError as exc:
        raise ValueError(
            f"{name}={val!r} overflows float32 finite range"
        ) from exc
    if not math.isfinite(x32):
        raise ValueError(f"{name}={val!r} is not finite after narrowing to float32")
    if nonneg and x32 < 0.0:
        raise ValueError(f"{name} must be finite and >= 0.0, got {val!r}")
    return x32


@lru_cache(maxsize=1)
def get_pcm_clamp_f32() -> Any:
    @verified
    def stdlib_pcm_clamp_f32(
        src: Slice[f32],
        gain: f32,
        limit: f32,
        out: MutSlice[f32],
    ) -> i64:
        requires(len(src) >= 1)
        requires(len(src) <= 50000000)
        requires(len(out) == len(src))
        requires(finite(src))
        requires(finite(gain))
        requires(finite(limit))
        requires(limit >= 0.0)
        ensures(result >= 0)
        n: i64 = len(src)
        neg_limit: f32 = -limit
        for i in prange(0, n):
            v: f32 = src[i] * gain
            if v < neg_limit:
                v = neg_limit
            if v > limit:
                v = limit
            out[i] = v
        return n

    return stdlib_pcm_clamp_f32


@lru_cache(maxsize=1)
def get_preemphasis_f32() -> Any:
    @verified
    def stdlib_preemphasis_f32(
        src: Slice[f32],
        coeff: f32,
        out: MutSlice[f32],
    ) -> i64:
        requires(len(src) >= 1)
        requires(len(src) <= 50000000)
        requires(len(out) == len(src))
        requires(finite(src))
        requires(finite(coeff))
        ensures(result >= 0)
        n: i64 = len(src)
        out[0] = src[0]
        for i in prange(1, n):
            out[i] = src[i] - coeff * src[i - 1]
        return n

    return stdlib_preemphasis_f32


@lru_cache(maxsize=1)
def get_rms_sumsq_f32() -> Any:
    @verified
    def stdlib_rms_sumsq_f32(x: Slice[f32]) -> f64:
        requires(len(x) >= 1)
        requires(len(x) <= 50000000)
        requires(finite(x))
        n: i64 = len(x)
        acc: f64 = 0.0
        for i in range(0, n):
            v: f64 = f64(x[i])
            acc = acc + v * v
        return acc

    return stdlib_rms_sumsq_f32


@lru_cache(maxsize=1)
def get_silence_trim_bounds_f32() -> Any:
    @verified
    def stdlib_silence_trim_bounds_f32(
        x: Slice[f32],
        threshold: f32,
        out_bounds: MutSlice[i64],
    ) -> i64:
        requires(len(x) >= 1)
        requires(len(x) <= 50000000)
        requires(len(out_bounds) == 2)
        requires(finite(x))
        requires(finite(threshold))
        ensures(result >= 0)
        n: i64 = len(x)
        first: i64 = n
        for i in range(0, n):
            v: f32 = x[i]
            if v < 0.0:
                v = -v
            if v >= threshold:
                first = i
                break
        if first == n:
            out_bounds[0] = 0
            out_bounds[1] = 0
            return 0
        last: i64 = first + 1
        for k in range(0, n):
            j: i64 = n - 1 - k
            if j < first:
                break
            vj: f32 = x[j]
            if vj < 0.0:
                vj = -vj
            if vj >= threshold:
                last = j + 1
                break
        out_bounds[0] = first
        out_bounds[1] = last
        span: i64 = last - first
        if span < 0:
            return 0
        return span

    return stdlib_silence_trim_bounds_f32


def pcm_clamp_f32(samples: Any, gain: float = 1.0, limit: float = 1.0) -> Any:
    """Scale finite `f32` audio samples by `gain` and clamp into `[-limit, limit]`."""
    g = _check_finite_f32(gain, "gain")
    lim = _check_finite_f32(limit, "limit", nonneg=True)
    if np is not None:
        if isinstance(samples, np.ndarray) and samples.dtype == np.float32 and samples.ndim == 1 and samples.flags.c_contiguous:
            sa = samples
        else:
            sa = np.ascontiguousarray(samples, dtype=np.float32).ravel()
        if sa.size == 0:
            return np.empty(0, dtype=np.float32)
        out = np.empty(sa.size, dtype=np.float32)
        get_pcm_clamp_f32()(sa, g, lim, out)
        return out

    sa_py = array("f", (float(v) for v in samples))
    if len(sa_py) == 0:
        return []
    out_py = array("f", [0.0]) * len(sa_py)
    get_pcm_clamp_f32()(sa_py, g, lim, out_py)
    return list(out_py)


def preemphasis_f32(samples: Any, coeff: float = 0.97) -> Any:
    """Apply first-order pre-emphasis FIR filter (`y[0]=x[0]`, `y[i]=x[i]-coeff*x[i-1]`)."""
    c = _check_finite_f32(coeff, "coeff")
    if np is not None:
        if isinstance(samples, np.ndarray) and samples.dtype == np.float32 and samples.ndim == 1 and samples.flags.c_contiguous:
            sa = samples
        else:
            sa = np.ascontiguousarray(samples, dtype=np.float32).ravel()
        if sa.size == 0:
            return np.empty(0, dtype=np.float32)
        out = np.empty(sa.size, dtype=np.float32)
        get_preemphasis_f32()(sa, c, out)
        return out

    sa_py = array("f", (float(v) for v in samples))
    if len(sa_py) == 0:
        return []
    out_py = array("f", [0.0]) * len(sa_py)
    get_preemphasis_f32()(sa_py, c, out_py)
    return list(out_py)


def rms_energy_f32(samples: Any) -> float:
    """Compute RMS energy of finite `f32` audio samples using an `f64` accumulator."""
    if np is not None:
        if isinstance(samples, np.ndarray) and samples.dtype == np.float32 and samples.ndim == 1 and samples.flags.c_contiguous:
            sa = samples
        else:
            sa = np.ascontiguousarray(samples, dtype=np.float32).ravel()
        if sa.size == 0:
            return 0.0
        sumsq = float(get_rms_sumsq_f32()(sa))
        return math.sqrt(sumsq / float(sa.size))

    sa_py = array("f", (float(v) for v in samples))
    if len(sa_py) == 0:
        return 0.0
    sumsq = float(get_rms_sumsq_f32()(sa_py))
    return math.sqrt(sumsq / float(len(sa_py)))


def silence_trim_bounds_f32(samples: Any, threshold: float) -> PyTuple[int, int]:
    """Return `(start, end)` sample indices enclosing values with `|x[i]| >= threshold`."""
    thr = _check_finite_f32(threshold, "threshold", nonneg=True)
    if np is not None:
        if isinstance(samples, np.ndarray) and samples.dtype == np.float32 and samples.ndim == 1 and samples.flags.c_contiguous:
            sa = samples
        else:
            sa = np.ascontiguousarray(samples, dtype=np.float32).ravel()
        if sa.size == 0:
            return 0, 0
        out_bounds = np.empty(2, dtype=np.int64)
        get_silence_trim_bounds_f32()(sa, thr, out_bounds)
        return int(out_bounds[0]), int(out_bounds[1])

    sa_py = array("f", (float(v) for v in samples))
    if len(sa_py) == 0:
        return 0, 0
    out_bounds_py = array("q", [0, 0])
    get_silence_trim_bounds_f32()(sa_py, thr, out_bounds_py)
    return int(out_bounds_py[0]), int(out_bounds_py[1])


__all__ = [
    "get_pcm_clamp_f32",
    "get_preemphasis_f32",
    "get_rms_sumsq_f32",
    "get_silence_trim_bounds_f32",
    "pcm_clamp_f32",
    "preemphasis_f32",
    "rms_energy_f32",
    "silence_trim_bounds_f32",
]
