"""Pre-verified Statistics & Selection kernels (`nytro.stdlib.stats`).

Zero-dependency verified replacements for common NumPy / PyTorch / pure-Python
CPU statistics and selection paths:
  - `all_finite_f64` / `get_finite_count_f64` — single-pass IEEE-754 finite scan
  - `percentiles_f64` / `get_quantile_sorted_f64` — linear-interpolated quantiles
    over a sorted `f64` buffer (`q in [0, 1]`)
  - `top_k_f32` / `get_top_k_f32` — bounded `O(N * k)` top-`k` selection (`k <= 64`)
    avoiding full-vocab sorting on CPU paths
"""

from __future__ import annotations

from array import array
from functools import lru_cache
import math
from typing import Any, Sequence, Tuple as PyTuple

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

from nytro import (
    MutSlice,
    Slice,
    decreases,
    ensures,
    f32,
    f64,
    finite,
    i64,
    invariant,
    requires,
    verified,
)


@lru_cache(maxsize=1)
def get_finite_count_f64() -> Any:
    @verified
    def stdlib_finite_count_f64(x: Slice[f64]) -> i64:
        requires(len(x) >= 1)
        requires(len(x) <= 50000000)
        ensures(result >= 0)
        ensures(result <= 50000000)
        n: i64 = len(x)
        cnt: i64 = 0
        for i in range(0, n):
            v: f64 = x[i]
            # IEEE-754 identity: v - v == 0.0 iff v is finite (NaN / +-Inf yield NaN).
            d: f64 = v - v
            if d == 0.0:
                cnt += 1
        return cnt

    return stdlib_finite_count_f64


@lru_cache(maxsize=1)
def get_quantile_sorted_f64() -> Any:
    @verified
    def stdlib_quantile_sorted_f64(
        sorted_x: Slice[f64],
        qs: Slice[f64],
        out: MutSlice[f64],
    ) -> i64:
        requires(len(sorted_x) >= 1)
        requires(len(qs) >= 1)
        requires(len(out) == len(qs))
        requires(len(sorted_x) <= 50000000)
        requires(len(qs) <= 1000000)
        requires(finite(sorted_x))
        requires(finite(qs))
        ensures(result >= 0)
        n: i64 = len(sorted_x)
        m: i64 = len(qs)
        last: i64 = n - 1
        last_f: f64 = f64(last)
        for j in range(0, m):
            q: f64 = qs[j]
            if q < 0.0:
                q = 0.0
            if q > 1.0:
                q = 1.0
            pos: f64 = q * last_f
            lo: i64 = i64(pos)
            if lo < 0:
                lo = 0
            if lo > last:
                lo = last
            hi: i64 = lo + 1
            if hi > last:
                hi = last
            frac: f64 = pos - f64(lo)
            if frac < 0.0:
                frac = 0.0
            if frac > 1.0:
                frac = 1.0
            a: f64 = sorted_x[lo]
            b: f64 = sorted_x[hi]
            out[j] = a + frac * (b - a)
        return m

    return stdlib_quantile_sorted_f64


@lru_cache(maxsize=1)
def get_top_k_f32() -> Any:
    @verified
    def stdlib_top_k_f32(
        scores: Slice[f32],
        k: i64,
        out_vals: MutSlice[f32],
        out_idx: MutSlice[i64],
    ) -> i64:
        requires(len(scores) >= 1)
        requires(len(scores) <= 50000000)
        requires(k >= 1)
        requires(k <= 64)
        requires(k <= len(scores))
        requires(len(out_vals) == k)
        requires(len(out_idx) == k)
        requires(finite(scores))
        ensures(result >= 0)
        n: i64 = len(scores)
        for i in range(0, k):
            out_vals[i] = scores[i]
            out_idx[i] = i
            j: i64 = i
            while j > 0:
                invariant(j >= 0)
                invariant(j < k)
                decreases(j)
                prev: i64 = j - 1
                if out_vals[j] > out_vals[prev]:
                    tv: f32 = out_vals[prev]
                    ti: i64 = out_idx[prev]
                    out_vals[prev] = out_vals[j]
                    out_idx[prev] = out_idx[j]
                    out_vals[j] = tv
                    out_idx[j] = ti
                    j = prev
                else:
                    j = 0
        last: i64 = k - 1
        thr: f32 = out_vals[last]
        for i in range(k, n):
            v: f32 = scores[i]
            if v > thr:
                out_vals[last] = v
                out_idx[last] = i
                j = last
                while j > 0:
                    invariant(j >= 0)
                    invariant(j < k)
                    decreases(j)
                    prev = j - 1
                    if out_vals[j] > out_vals[prev]:
                        tv = out_vals[prev]
                        ti = out_idx[prev]
                        out_vals[prev] = out_vals[j]
                        out_idx[prev] = out_idx[j]
                        out_vals[j] = tv
                        out_idx[j] = ti
                        j = prev
                    else:
                        j = 0
                thr = out_vals[last]
        return k

    return stdlib_top_k_f32


def all_finite_f64(arr: Any) -> int:
    """Return `1` if every element of `arr` is finite (no NaN / +-Inf), else `0`."""
    if np is not None:
        if isinstance(arr, np.ndarray) and arr.dtype == np.float64 and arr.ndim == 1 and arr.flags.c_contiguous:
            xa = arr
        else:
            xa = np.ascontiguousarray(arr, dtype=np.float64).ravel()
        if xa.size == 0:
            return 1
        cnt = int(get_finite_count_f64()(xa))
        return 1 if cnt == xa.size else 0

    xa_py = array("d", (float(v) for v in arr))
    n = len(xa_py)
    if n == 0:
        return 1
    cnt = int(get_finite_count_f64()(xa_py))
    return 1 if cnt == n else 0


def percentiles_f64(arr: Any, qs: Sequence[float]) -> Any:
    """Compute linear-interpolated quantiles (`q in [0, 1]`) over `arr`."""
    if np is not None:
        xa = np.ascontiguousarray(arr, dtype=np.float64).ravel()
        if xa.size == 0:
            raise ValueError("percentiles_f64 requires a non-empty array")
        qa = np.ascontiguousarray(qs, dtype=np.float64).ravel()
        if qa.size == 0:
            raise ValueError("percentiles_f64 requires at least one quantile in qs")
        for q_val in qa:
            qf = float(q_val)
            if not math.isfinite(qf) or qf < 0.0 or qf > 1.0:
                raise ValueError(f"quantiles must be finite and in [0, 1], got {q_val!r}")
        xs = np.sort(xa)
        out = np.empty_like(qa)
        get_quantile_sorted_f64()(xs, qa, out)
        return out

    xs_py = array("d", sorted(float(v) for v in arr))
    if len(xs_py) == 0:
        raise ValueError("percentiles_f64 requires a non-empty array")
    qa_py = array("d", (float(q) for q in qs))
    if len(qa_py) == 0:
        raise ValueError("percentiles_f64 requires at least one quantile in qs")
    for q_val in qa_py:
        if not math.isfinite(q_val) or q_val < 0.0 or q_val > 1.0:
            raise ValueError(f"quantiles must be finite and in [0, 1], got {q_val!r}")
    out_py = array("d", [0.0]) * len(qa_py)
    get_quantile_sorted_f64()(xs_py, qa_py, out_py)
    return list(out_py)


def top_k_f32(scores: Any, k: int) -> PyTuple[Any, Any]:
    """Return `(values, indices)` for the top-`k` (`1 <= k <= 64`) elements of `scores`."""
    k_int = int(k)
    if k_int < 1 or k_int > 64:
        raise ValueError(f"top_k_f32 expects 1 <= k <= 64, got {k_int}")
    if np is not None:
        if isinstance(scores, np.ndarray) and scores.dtype == np.float32 and scores.ndim == 1 and scores.flags.c_contiguous:
            sa = scores
        else:
            sa = np.ascontiguousarray(scores, dtype=np.float32).ravel()
        if sa.size < k_int:
            raise ValueError(f"top_k_f32 expects len(scores) >= k, got {sa.size} < {k_int}")
        out_vals = np.empty(k_int, dtype=np.float32)
        out_idx = np.empty(k_int, dtype=np.int64)
        get_top_k_f32()(sa, k_int, out_vals, out_idx)
        return out_vals, out_idx

    sa_py = array("f", (float(v) for v in scores))
    if len(sa_py) < k_int:
        raise ValueError(f"top_k_f32 expects len(scores) >= k, got {len(sa_py)} < {k_int}")
    out_vals_py = array("f", [0.0]) * k_int
    out_idx_py = array("q", [0]) * k_int
    get_top_k_f32()(sa_py, k_int, out_vals_py, out_idx_py)
    return list(out_vals_py), list(out_idx_py)


__all__ = [
    "get_finite_count_f64",
    "get_quantile_sorted_f64",
    "get_top_k_f32",
    "all_finite_f64",
    "percentiles_f64",
    "top_k_f32",
]
