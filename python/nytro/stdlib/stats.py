"""Pre-verified Statistics, Sorting, Sampling & GPU Scan/Scatter kernels (`nytro.stdlib.stats`).

Zero-dependency verified replacements for common NumPy / PyTorch / vLLM / pure-Python
statistics, sorting, nucleus filtering, speculative budget, and GPU scan/scatter paths:
  - `all_finite_f64` / `get_finite_count_f64` — single-pass IEEE-754 finite scan
  - `percentiles_f64` / `get_quantile_sorted_f64` — linear-interpolated quantiles
    over a sorted `f64` buffer (`q in [0, 1]`)
  - `top_k_f32` / `get_top_k_f32` — bounded `O(N * k)` top-`k` selection (`k <= 64`)
  - `sort_f32` / `get_sort_f32` — verified `O(N)` 4-pass 8-bit LSD radix sort over
    IEEE-754 order-preserving `f32` keys (ascending & descending)
  - `sort_f64` / `get_sort_f64` — verified `O(N log N)` stable iterative bottom-up
    merge sort over `f64` (ascending & descending)
  - `top_k_top_p_filter_f32` / `get_top_k_top_p_filter_f32` — verified `prange`
    zero-allocation per-row `top_k` + `top_p` nucleus logit filter (`-inf` masking)
  - `adaptive_spec_budget_f64` / `get_adaptive_spec_budget_f64` — single-call
    row-wise survival `cumprod`, descending sort, expected-acceptance `cumsum`, and
    optimal draft-token budget selection
  - `prefix_scan_i32` / `get_prefix_scan_i32` — multi-backend verified inclusive
    prefix scan (C11, Apple Metal `simd_prefix_inclusive_sum`, CUDA PTX 8.0 `shfl.sync.up.b32`)
  - `scatter_min_i32` / `get_scatter_min_i32` — multi-backend verified atomic
    scatter-min (C11, Apple Metal `atomic_fetch_min_explicit`, CUDA PTX 8.0 `atom.global.min.s32`)
"""

from __future__ import annotations

from array import array
from functools import lru_cache
import math
import threading
from typing import Any, Sequence, Tuple as PyTuple

_STATS_TLS = threading.local()

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

from nytro import (
    LocalArray,
    MutSlice,
    MutSlice2D,
    Slice,
    Slice2D,
    all_in,
    cols,
    decreases,
    ensures,
    exp,
    f32,
    f32_to_u32,
    f64,
    finite,
    i32,
    i64,
    invariant,
    local_array,
    popcount,
    prange,
    requires,
    rows,
    sqrt,
    u32,
    u32_to_f32,
    u64,
    u8,
    verified,
)


def _normalize_backend(backend: str) -> str:
    be = (backend or "c").strip().lower()
    if be in ("c", "c11", "cpu"):
        return "c"
    if be in ("metal", "gpu", "mps"):
        return "metal"
    if be in ("cuda", "ptx", "nvptx"):
        return "cuda"
    if be in ("rust", "rs"):
        return "rust"
    raise ValueError(f"Unsupported backend {backend!r}; expected 'c', 'metal', 'cuda', or 'rust'")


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
def get_finite_count_f32() -> Any:
    @verified
    def stdlib_finite_count_f32(x: Slice[f32]) -> i64:
        requires(len(x) >= 1)
        requires(len(x) <= 50000000)
        ensures(result >= 0)
        ensures(result <= 50000000)
        n: i64 = len(x)
        cnt: i64 = 0
        for i in range(0, n):
            v: f32 = x[i]
            d: f32 = v - v
            if d == f32(0.0):
                cnt += 1
        return cnt

    return stdlib_finite_count_f32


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
def get_quantile_sorted_nearest_rank_f64() -> Any:
    """Verified discrete nearest-rank quantile (`ceil(q * N) - 1`, matching `vllm-omni` `clients/utils.py`)."""

    @verified
    def stdlib_quantile_sorted_nearest_rank_f64(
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
        n_f: f64 = f64(n)
        for j in range(0, m):
            q: f64 = qs[j]
            if q < 0.0:
                q = 0.0
            if q > 1.0:
                q = 1.0
            pos: f64 = q * n_f
            c_idx: i64 = i64(pos)
            if c_idx < 0:
                c_idx = 0
            if c_idx > n:
                c_idx = n
            if f64(c_idx) < pos:
                c_idx = c_idx + 1
            idx: i64 = c_idx - 1
            if idx < 0:
                idx = 0
            if idx > last:
                idx = last
            out[j] = sorted_x[idx]
        return m

    return stdlib_quantile_sorted_nearest_rank_f64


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


def all_finite_f32(arr: Any) -> int:
    """Return `1` if every `f32` element of `arr` is finite (zero-copy `f32` SIMD), else `0`."""
    if np is not None:
        if isinstance(arr, np.ndarray) and arr.dtype == np.float32 and arr.ndim == 1 and arr.flags.c_contiguous:
            xa = arr
        else:
            xa = np.ascontiguousarray(arr, dtype=np.float32).ravel()
        if xa.size == 0:
            return 1
        cnt = int(get_finite_count_f32()(xa))
        return 1 if cnt == xa.size else 0

    xa_py = array("f", (float(v) for v in arr))
    n = len(xa_py)
    if n == 0:
        return 1
    cnt = int(get_finite_count_f32()(xa_py))
    return 1 if cnt == n else 0


def percentiles_f64(arr: Any, qs: Sequence[float], *, method: str = "linear") -> Any:
    """Compute quantiles (`q in [0, 1]`) over `arr`.

    Supported `method` values:
      - `"linear"` (default): linear interpolation between adjacent order statistics (matches `np.quantile`)
      - `"nearest_rank"`: discrete `sorted[clamp(ceil(q * N) - 1, 0, N - 1)]` (matches `vllm-omni` `clients/utils.py`)
    """
    m_norm = str(method).strip().lower()
    if m_norm == "linear":
        kfn = get_quantile_sorted_f64()
    elif m_norm == "nearest_rank":
        kfn = get_quantile_sorted_nearest_rank_f64()
    else:
        raise ValueError(f"Unsupported method {method!r}; expected 'linear' or 'nearest_rank'")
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
        kfn(xs, qa, out)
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
    kfn(xs_py, qa_py, out_py)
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


# ---------------------------------------------------------------------------
# v3.4 Verified Sorting (`sort_f32`, `sort_f64`), Fused `top_k_top_p_filter_f32`,
# `adaptive_spec_budget_f64`, and Multi-Backend GPU Scan + Atomic Scatter-Min
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def get_sort_f32() -> Any:
    @verified
    def stdlib_sort_f32(
        x: Slice[f32],
        desc: i64,
        out: MutSlice[f32],
        scratch: MutSlice[f32],
    ) -> i64:
        requires(len(x) >= 1)
        requires(len(x) <= 50000000)
        requires(len(out) == len(x))
        requires(len(scratch) == len(x))
        requires(desc >= 0)
        requires(desc <= 1)
        requires(finite(x))
        ensures(result >= 1)
        n: i64 = len(x)
        if n <= 32:
            for i in range(0, n):
                v: f32 = x[i]
                u: i64 = i64(f32_to_u32(v))
                k_v: i64 = u ^ 2147483648
                if (u & 2147483648) != 0:
                    k_v = u ^ 4294967295
                if desc != 0:
                    k_v = k_v ^ 4294967295
                out[i] = v
                j: i64 = i
                while j > 0:
                    invariant(j >= 0)
                    invariant(j < n)
                    decreases(j)
                    prev: i64 = j - 1
                    pv: f32 = out[prev]
                    pu: i64 = i64(f32_to_u32(pv))
                    k_p: i64 = pu ^ 2147483648
                    if (pu & 2147483648) != 0:
                        k_p = pu ^ 4294967295
                    if desc != 0:
                        k_p = k_p ^ 4294967295
                    if k_v < k_p:
                        out[j] = pv
                        out[prev] = v
                        j = prev
                    else:
                        j = 0
            return n
        # O(N) 4-pass 8-bit LSD radix sort using IEEE-754 order-preserving key flip
        c0: LocalArray[i32, 256] = local_array(i32, 256)
        c1: LocalArray[i32, 256] = local_array(i32, 256)
        c2: LocalArray[i32, 256] = local_array(i32, 256)
        c3: LocalArray[i32, 256] = local_array(i32, 256)
        for b in range(0, 256):
            c0[b] = i32(0)
            c1[b] = i32(0)
            c2[b] = i32(0)
            c3[b] = i32(0)
        for i in range(0, n):
            uh: i64 = i64(f32_to_u32(x[i]))
            kh: i64 = uh ^ 2147483648
            if (uh & 2147483648) != 0:
                kh = uh ^ 4294967295
            if desc != 0:
                kh = kh ^ 4294967295
            b0: i64 = kh & 255
            b1: i64 = (kh >> 8) & 255
            b2: i64 = (kh >> 16) & 255
            b3: i64 = (kh >> 24) & 255
            c0[b0] = i32(i64(c0[b0]) + 1)
            c1[b1] = i32(i64(c1[b1]) + 1)
            c2[b2] = i32(i64(c2[b2]) + 1)
            c3[b3] = i32(i64(c3[b3]) + 1)
        s0: i64 = 0
        s1: i64 = 0
        s2: i64 = 0
        s3: i64 = 0
        for b in range(0, 256):
            t0: i64 = i64(c0[b])
            c0[b] = i32(s0)
            if t0 >= 0 and t0 <= n and s0 <= n:
                s0 = s0 + t0
            t1: i64 = i64(c1[b])
            c1[b] = i32(s1)
            if t1 >= 0 and t1 <= n and s1 <= n:
                s1 = s1 + t1
            t2: i64 = i64(c2[b])
            c2[b] = i32(s2)
            if t2 >= 0 and t2 <= n and s2 <= n:
                s2 = s2 + t2
            t3: i64 = i64(c3[b])
            c3[b] = i32(s3)
            if t3 >= 0 and t3 <= n and s3 <= n:
                s3 = s3 + t3
        # Pass 0: byte 0 (x -> scratch)
        for i in range(0, n):
            v0: f32 = x[i]
            u0: i64 = i64(f32_to_u32(v0))
            k0: i64 = u0 ^ 2147483648
            if (u0 & 2147483648) != 0:
                k0 = u0 ^ 4294967295
            if desc != 0:
                k0 = k0 ^ 4294967295
            d0: i64 = k0 & 255
            p0: i64 = i64(c0[d0])
            if p0 >= 0 and p0 < n:
                scratch[p0] = v0
                c0[d0] = i32(p0 + 1)
        # Pass 1: byte 1 (scratch -> out)
        for i in range(0, n):
            v1: f32 = scratch[i]
            u1: i64 = i64(f32_to_u32(v1))
            k1: i64 = u1 ^ 2147483648
            if (u1 & 2147483648) != 0:
                k1 = u1 ^ 4294967295
            if desc != 0:
                k1 = k1 ^ 4294967295
            d1: i64 = (k1 >> 8) & 255
            p1: i64 = i64(c1[d1])
            if p1 >= 0 and p1 < n:
                out[p1] = v1
                c1[d1] = i32(p1 + 1)
        # Pass 2: byte 2 (out -> scratch)
        for i in range(0, n):
            v2: f32 = out[i]
            u2: i64 = i64(f32_to_u32(v2))
            k2: i64 = u2 ^ 2147483648
            if (u2 & 2147483648) != 0:
                k2 = u2 ^ 4294967295
            if desc != 0:
                k2 = k2 ^ 4294967295
            d2: i64 = (k2 >> 16) & 255
            p2: i64 = i64(c2[d2])
            if p2 >= 0 and p2 < n:
                scratch[p2] = v2
                c2[d2] = i32(p2 + 1)
        # Pass 3: byte 3 (scratch -> out)
        for i in range(0, n):
            v3: f32 = scratch[i]
            u3: i64 = i64(f32_to_u32(v3))
            k3: i64 = u3 ^ 2147483648
            if (u3 & 2147483648) != 0:
                k3 = u3 ^ 4294967295
            if desc != 0:
                k3 = k3 ^ 4294967295
            d3: i64 = (k3 >> 24) & 255
            p3: i64 = i64(c3[d3])
            if p3 >= 0 and p3 < n:
                out[p3] = v3
                c3[d3] = i32(p3 + 1)
        return n

    return stdlib_sort_f32


@lru_cache(maxsize=1)
def get_sort_f64_radix_u64() -> Any:
    """Verified O(N) 8-pass 8-bit LSD radix sort over zero-copy IEEE-754 `f64` bit views (`Slice[u64]`).

    Returns `n` on success, or `-1` if any input element is NaN or +/-Inf (exponent `0x7FF`).
    Automatically skips any byte pass where all `n` keys share the same byte value.
    """

    @verified
    def stdlib_sort_f64_radix_u64(
        x_bits: Slice[u64],
        desc: i64,
        out_bits: MutSlice[u64],
        scratch_bits: MutSlice[u64],
    ) -> i64:
        requires(len(x_bits) >= 1)
        requires(len(x_bits) <= 50000000)
        requires(len(out_bits) == len(x_bits))
        requires(len(scratch_bits) == len(x_bits))
        requires(desc >= 0)
        requires(desc <= 1)
        n: i64 = len(x_bits)
        sign_bit: u64 = u64(1) << u64(63)
        all_ones: u64 = (u64(4294967295) << u64(32)) | u64(4294967295)
        exp_mask: u64 = u64(2047) << u64(52)
        mask255: u64 = u64(255)

        c0: LocalArray[i32, 256] = local_array(i32, 256)
        c1: LocalArray[i32, 256] = local_array(i32, 256)
        c2: LocalArray[i32, 256] = local_array(i32, 256)
        c3: LocalArray[i32, 256] = local_array(i32, 256)
        c4: LocalArray[i32, 256] = local_array(i32, 256)
        c5: LocalArray[i32, 256] = local_array(i32, 256)
        c6: LocalArray[i32, 256] = local_array(i32, 256)
        c7: LocalArray[i32, 256] = local_array(i32, 256)
        for b in range(0, 256):
            c0[b] = i32(0)
            c1[b] = i32(0)
            c2[b] = i32(0)
            c3[b] = i32(0)
            c4[b] = i32(0)
            c5[b] = i32(0)
            c6[b] = i32(0)
            c7[b] = i32(0)

        # Single fused pass: reject NaN/Inf, flip IEEE-754 bits -> sortable u64 keys, fill all 8 histograms
        for i in range(0, n):
            u: u64 = x_bits[i]
            if (u & exp_mask) == exp_mask:
                return -1
            k: u64 = u ^ sign_bit
            if (u & sign_bit) != u64(0):
                k = u ^ all_ones
            if desc != 0:
                k = k ^ all_ones
            out_bits[i] = k
            b0: i64 = i64(k & mask255)
            b1: i64 = i64((k >> u64(8)) & mask255)
            b2: i64 = i64((k >> u64(16)) & mask255)
            b3: i64 = i64((k >> u64(24)) & mask255)
            b4: i64 = i64((k >> u64(32)) & mask255)
            b5: i64 = i64((k >> u64(40)) & mask255)
            b6: i64 = i64((k >> u64(48)) & mask255)
            b7: i64 = i64((k >> u64(56)) & mask255)
            if b0 >= 0 and b0 < 256:
                c0[b0] = i32(i64(c0[b0]) + 1)
            if b1 >= 0 and b1 < 256:
                c1[b1] = i32(i64(c1[b1]) + 1)
            if b2 >= 0 and b2 < 256:
                c2[b2] = i32(i64(c2[b2]) + 1)
            if b3 >= 0 and b3 < 256:
                c3[b3] = i32(i64(c3[b3]) + 1)
            if b4 >= 0 and b4 < 256:
                c4[b4] = i32(i64(c4[b4]) + 1)
            if b5 >= 0 and b5 < 256:
                c5[b5] = i32(i64(c5[b5]) + 1)
            if b6 >= 0 and b6 < 256:
                c6[b6] = i32(i64(c6[b6]) + 1)
            if b7 >= 0 and b7 < 256:
                c7[b7] = i32(i64(c7[b7]) + 1)

        # Prefix sums + constant-byte skip flags
        skip0: i64 = 0
        skip1: i64 = 0
        skip2: i64 = 0
        skip3: i64 = 0
        skip4: i64 = 0
        skip5: i64 = 0
        skip6: i64 = 0
        skip7: i64 = 0
        s0: i64 = 0
        s1: i64 = 0
        s2: i64 = 0
        s3: i64 = 0
        s4: i64 = 0
        s5: i64 = 0
        s6: i64 = 0
        s7: i64 = 0
        for b in range(0, 256):
            t0: i64 = i64(c0[b])
            if t0 == n:
                skip0 = 1
            c0[b] = i32(s0)
            if t0 >= 0 and t0 <= n and s0 <= n:
                s0 = s0 + t0
            t1: i64 = i64(c1[b])
            if t1 == n:
                skip1 = 1
            c1[b] = i32(s1)
            if t1 >= 0 and t1 <= n and s1 <= n:
                s1 = s1 + t1
            t2: i64 = i64(c2[b])
            if t2 == n:
                skip2 = 1
            c2[b] = i32(s2)
            if t2 >= 0 and t2 <= n and s2 <= n:
                s2 = s2 + t2
            t3: i64 = i64(c3[b])
            if t3 == n:
                skip3 = 1
            c3[b] = i32(s3)
            if t3 >= 0 and t3 <= n and s3 <= n:
                s3 = s3 + t3
            t4: i64 = i64(c4[b])
            if t4 == n:
                skip4 = 1
            c4[b] = i32(s4)
            if t4 >= 0 and t4 <= n and s4 <= n:
                s4 = s4 + t4
            t5: i64 = i64(c5[b])
            if t5 == n:
                skip5 = 1
            c5[b] = i32(s5)
            if t5 >= 0 and t5 <= n and s5 <= n:
                s5 = s5 + t5
            t6: i64 = i64(c6[b])
            if t6 == n:
                skip6 = 1
            c6[b] = i32(s6)
            if t6 >= 0 and t6 <= n and s6 <= n:
                s6 = s6 + t6
            t7: i64 = i64(c7[b])
            if t7 == n:
                skip7 = 1
            c7[b] = i32(s7)
            if t7 >= 0 and t7 <= n and s7 <= n:
                s7 = s7 + t7

        # Ping-pong byte scatter passes (`in_out == 1` means current data lives in `out_bits`)
        in_out: i64 = 1
        if skip0 == 0:
            for i in range(0, n):
                v: u64 = out_bits[i]
                d: i64 = i64(v & mask255)
                if d >= 0 and d < 256:
                    p: i64 = i64(c0[d])
                    if p >= 0 and p < n:
                        scratch_bits[p] = v
                        c0[d] = i32(p + 1)
            in_out = 0

        if skip1 == 0:
            if in_out == 1:
                for i in range(0, n):
                    v1: u64 = out_bits[i]
                    d1: i64 = i64((v1 >> u64(8)) & mask255)
                    if d1 >= 0 and d1 < 256:
                        p1: i64 = i64(c1[d1])
                        if p1 >= 0 and p1 < n:
                            scratch_bits[p1] = v1
                            c1[d1] = i32(p1 + 1)
                in_out = 0
            else:
                for i in range(0, n):
                    v1b: u64 = scratch_bits[i]
                    d1b: i64 = i64((v1b >> u64(8)) & mask255)
                    if d1b >= 0 and d1b < 256:
                        p1b: i64 = i64(c1[d1b])
                        if p1b >= 0 and p1b < n:
                            out_bits[p1b] = v1b
                            c1[d1b] = i32(p1b + 1)
                in_out = 1

        if skip2 == 0:
            if in_out == 1:
                for i in range(0, n):
                    v2: u64 = out_bits[i]
                    d2: i64 = i64((v2 >> u64(16)) & mask255)
                    if d2 >= 0 and d2 < 256:
                        p2: i64 = i64(c2[d2])
                        if p2 >= 0 and p2 < n:
                            scratch_bits[p2] = v2
                            c2[d2] = i32(p2 + 1)
                in_out = 0
            else:
                for i in range(0, n):
                    v2b: u64 = scratch_bits[i]
                    d2b: i64 = i64((v2b >> u64(16)) & mask255)
                    if d2b >= 0 and d2b < 256:
                        p2b: i64 = i64(c2[d2b])
                        if p2b >= 0 and p2b < n:
                            out_bits[p2b] = v2b
                            c2[d2b] = i32(p2b + 1)
                in_out = 1

        if skip3 == 0:
            if in_out == 1:
                for i in range(0, n):
                    v3: u64 = out_bits[i]
                    d3: i64 = i64((v3 >> u64(24)) & mask255)
                    if d3 >= 0 and d3 < 256:
                        p3: i64 = i64(c3[d3])
                        if p3 >= 0 and p3 < n:
                            scratch_bits[p3] = v3
                            c3[d3] = i32(p3 + 1)
                in_out = 0
            else:
                for i in range(0, n):
                    v3b: u64 = scratch_bits[i]
                    d3b: i64 = i64((v3b >> u64(24)) & mask255)
                    if d3b >= 0 and d3b < 256:
                        p3b: i64 = i64(c3[d3b])
                        if p3b >= 0 and p3b < n:
                            out_bits[p3b] = v3b
                            c3[d3b] = i32(p3b + 1)
                in_out = 1

        if skip4 == 0:
            if in_out == 1:
                for i in range(0, n):
                    v4: u64 = out_bits[i]
                    d4: i64 = i64((v4 >> u64(32)) & mask255)
                    if d4 >= 0 and d4 < 256:
                        p4: i64 = i64(c4[d4])
                        if p4 >= 0 and p4 < n:
                            scratch_bits[p4] = v4
                            c4[d4] = i32(p4 + 1)
                in_out = 0
            else:
                for i in range(0, n):
                    v4b: u64 = scratch_bits[i]
                    d4b: i64 = i64((v4b >> u64(32)) & mask255)
                    if d4b >= 0 and d4b < 256:
                        p4b: i64 = i64(c4[d4b])
                        if p4b >= 0 and p4b < n:
                            out_bits[p4b] = v4b
                            c4[d4b] = i32(p4b + 1)
                in_out = 1

        if skip5 == 0:
            if in_out == 1:
                for i in range(0, n):
                    v5: u64 = out_bits[i]
                    d5: i64 = i64((v5 >> u64(40)) & mask255)
                    if d5 >= 0 and d5 < 256:
                        p5: i64 = i64(c5[d5])
                        if p5 >= 0 and p5 < n:
                            scratch_bits[p5] = v5
                            c5[d5] = i32(p5 + 1)
                in_out = 0
            else:
                for i in range(0, n):
                    v5b: u64 = scratch_bits[i]
                    d5b: i64 = i64((v5b >> u64(40)) & mask255)
                    if d5b >= 0 and d5b < 256:
                        p5b: i64 = i64(c5[d5b])
                        if p5b >= 0 and p5b < n:
                            out_bits[p5b] = v5b
                            c5[d5b] = i32(p5b + 1)
                in_out = 1

        if skip6 == 0:
            if in_out == 1:
                for i in range(0, n):
                    v6: u64 = out_bits[i]
                    d6: i64 = i64((v6 >> u64(48)) & mask255)
                    if d6 >= 0 and d6 < 256:
                        p6: i64 = i64(c6[d6])
                        if p6 >= 0 and p6 < n:
                            scratch_bits[p6] = v6
                            c6[d6] = i32(p6 + 1)
                in_out = 0
            else:
                for i in range(0, n):
                    v6b: u64 = scratch_bits[i]
                    d6b: i64 = i64((v6b >> u64(48)) & mask255)
                    if d6b >= 0 and d6b < 256:
                        p6b: i64 = i64(c6[d6b])
                        if p6b >= 0 and p6b < n:
                            out_bits[p6b] = v6b
                            c6[d6b] = i32(p6b + 1)
                in_out = 1

        if skip7 == 0:
            if in_out == 1:
                for i in range(0, n):
                    v7: u64 = out_bits[i]
                    d7: i64 = i64((v7 >> u64(56)) & mask255)
                    if d7 >= 0 and d7 < 256:
                        p7: i64 = i64(c7[d7])
                        if p7 >= 0 and p7 < n:
                            scratch_bits[p7] = v7
                            c7[d7] = i32(p7 + 1)
                in_out = 0
            else:
                for i in range(0, n):
                    v7b: u64 = scratch_bits[i]
                    d7b: i64 = i64((v7b >> u64(56)) & mask255)
                    if d7b >= 0 and d7b < 256:
                        p7b: i64 = i64(c7[d7b])
                        if p7b >= 0 and p7b < n:
                            out_bits[p7b] = v7b
                            c7[d7b] = i32(p7b + 1)
                in_out = 1

        # Invert flipped keys back to IEEE-754 `f64` bit patterns in `out_bits`
        if in_out == 1:
            for i in range(0, n):
                kf: u64 = out_bits[i]
                if desc != 0:
                    kf = kf ^ all_ones
                uf: u64 = kf ^ sign_bit
                if (kf & sign_bit) == u64(0):
                    uf = kf ^ all_ones
                out_bits[i] = uf
        else:
            for i in range(0, n):
                kf2: u64 = scratch_bits[i]
                if desc != 0:
                    kf2 = kf2 ^ all_ones
                uf2: u64 = kf2 ^ sign_bit
                if (kf2 & sign_bit) == u64(0):
                    uf2 = kf2 ^ all_ones
                out_bits[i] = uf2
        return n

    return stdlib_sort_f64_radix_u64


@lru_cache(maxsize=1)
def get_sort_f64() -> Any:
    @verified
    def stdlib_sort_f64(
        x: Slice[f64],
        desc: i64,
        out: MutSlice[f64],
        scratch: MutSlice[f64],
    ) -> i64:
        requires(len(x) >= 1)
        requires(len(x) <= 50000000)
        requires(len(out) == len(x))
        requires(len(scratch) == len(x))
        requires(desc >= 0)
        requires(desc <= 1)
        requires(finite(x))
        ensures(result >= 1)
        n: i64 = len(x)
        for i in range(0, n):
            out[i] = x[i]
        # Base pass: insertion sort runs of 16 elements in-place in `out`
        n_runs: i64 = (n + 15) // 16
        for run_idx in range(0, n_runs):
            base: i64 = run_idx * 16
            run_end: i64 = base + 16
            if run_end > n:
                run_end = n
            for i in range(base + 1, run_end):
                v: f64 = out[i]
                j: i64 = i
                while j > base:
                    invariant(j >= base)
                    invariant(j < run_end)
                    decreases(j - base)
                    prev: i64 = j - 1
                    pv: f64 = out[prev]
                    do_swap: i64 = 0
                    if desc == 0:
                        if v < pv:
                            do_swap = 1
                    else:
                        if v > pv:
                            do_swap = 1
                    if do_swap == 1:
                        out[j] = pv
                        out[prev] = v
                        j = prev
                    else:
                        j = base
        # Iterative bottom-up merge passes ping-ponging `out` <-> `scratch` (16 * 2^23 > 50M)
        src_is_out: i64 = 1
        width: i64 = 16
        for _lvl in range(0, 24):
            if width < n:
                step: i64 = width * 2
                n_pairs: i64 = (n + step - 1) // step
                for pair in range(0, n_pairs):
                    left: i64 = pair * step
                    mid: i64 = left + width
                    if mid > n:
                        mid = n
                    right: i64 = mid + width
                    if right > n:
                        right = n
                    i: i64 = left
                    j = mid
                    if src_is_out == 1:
                        if desc == 0:
                            for k in range(left, right):
                                if i >= 0 and i < mid and j >= 0 and j < right:
                                    vi: f64 = out[i]
                                    vj: f64 = out[j]
                                    take_l: i64 = 0
                                    mv: f64 = vj
                                    if vi <= vj:
                                        take_l = 1
                                        mv = vi
                                    scratch[k] = mv
                                    i = i + take_l
                                    j = j + (1 - take_l)
                                elif i >= 0 and i < mid:
                                    scratch[k] = out[i]
                                    i = i + 1
                                elif j >= 0 and j < right:
                                    scratch[k] = out[j]
                                    j = j + 1
                        else:
                            for k in range(left, right):
                                if i >= 0 and i < mid and j >= 0 and j < right:
                                    vi_d: f64 = out[i]
                                    vj_d: f64 = out[j]
                                    take_ld: i64 = 0
                                    mv_d: f64 = vj_d
                                    if vi_d >= vj_d:
                                        take_ld = 1
                                        mv_d = vi_d
                                    scratch[k] = mv_d
                                    i = i + take_ld
                                    j = j + (1 - take_ld)
                                elif i >= 0 and i < mid:
                                    scratch[k] = out[i]
                                    i = i + 1
                                elif j >= 0 and j < right:
                                    scratch[k] = out[j]
                                    j = j + 1
                    else:
                        if desc == 0:
                            for k in range(left, right):
                                if i >= 0 and i < mid and j >= 0 and j < right:
                                    vi2: f64 = scratch[i]
                                    vj2: f64 = scratch[j]
                                    take_l2: i64 = 0
                                    mv2: f64 = vj2
                                    if vi2 <= vj2:
                                        take_l2 = 1
                                        mv2 = vi2
                                    out[k] = mv2
                                    i = i + take_l2
                                    j = j + (1 - take_l2)
                                elif i >= 0 and i < mid:
                                    out[k] = scratch[i]
                                    i = i + 1
                                elif j >= 0 and j < right:
                                    out[k] = scratch[j]
                                    j = j + 1
                        else:
                            for k in range(left, right):
                                if i >= 0 and i < mid and j >= 0 and j < right:
                                    vi2_d: f64 = scratch[i]
                                    vj2_d: f64 = scratch[j]
                                    take_l2d: i64 = 0
                                    mv2_d: f64 = vj2_d
                                    if vi2_d >= vj2_d:
                                        take_l2d = 1
                                        mv2_d = vi2_d
                                    out[k] = mv2_d
                                    i = i + take_l2d
                                    j = j + (1 - take_l2d)
                                elif i >= 0 and i < mid:
                                    out[k] = scratch[i]
                                    i = i + 1
                                elif j >= 0 and j < right:
                                    out[k] = scratch[j]
                                    j = j + 1
                src_is_out = 1 - src_is_out
                width = width * 2
        if src_is_out == 0:
            for i in range(0, n):
                out[i] = scratch[i]
        return n

    return stdlib_sort_f64


@lru_cache(maxsize=1)
def get_top_k_top_p_filter_f32() -> Any:
    @verified
    def stdlib_top_k_top_p_filter_f32(
        logits: MutSlice2D[f32],
        top_k: i64,
        top_p: f32,
        min_keep: i64,
        work_heap: MutSlice2D[f32],
        work_cnt: MutSlice2D[i32],
        work_exp: MutSlice2D[f64],
        work_key: MutSlice2D[i64],
    ) -> i64:
        requires(rows(logits) >= 1)
        requires(cols(logits) >= 1)
        requires(rows(logits) <= 65536)
        requires(cols(logits) <= 2000000)
        requires(rows(work_heap) == rows(logits))
        requires(cols(work_heap) == 256)
        requires(rows(work_cnt) == rows(logits))
        requires(cols(work_cnt) == 256)
        requires(rows(work_exp) == rows(logits))
        requires(cols(work_exp) == 256)
        requires(rows(work_key) == rows(logits))
        requires(cols(work_key) == 256)
        requires(top_k >= 0)
        requires(top_k <= 2000000)
        requires(min_keep >= 1)
        requires(min_keep <= 2000000)
        requires(finite(logits))
        requires(finite(top_p))
        requires(top_p >= 0.0)
        requires(top_p <= 1.0)
        ensures(result >= 1)
        n_rows: i64 = rows(logits)
        vocab: i64 = cols(logits)
        neg_inf: f32 = u32_to_f32(u32(4286578688))
        mk: i64 = min_keep
        if mk > vocab:
            mk = vocab
        k_eff: i64 = vocab
        if top_k > 0 and top_k < vocab:
            k_eff = top_k
            if k_eff < mk:
                k_eff = mk
        do_topk: i64 = 0
        if k_eff < vocab:
            do_topk = 1
        do_topp: i64 = 0
        if top_p < f32(1.0):
            do_topp = 1
        for r in prange(0, n_rows):
            if do_topk == 0 and do_topp == 0:
                continue
            # Regime A: Fast O(V) per-row min-heap path when 1 <= k_eff <= 256
            if do_topk == 1 and k_eff >= 1 and k_eff <= 256:
                for i in range(0, k_eff):
                    work_heap[r, i] = logits[r, i]
                # Bottom-up min-heap construction (heap size <= 256 -> max 128 internal nodes, depth <= 8)
                half_k: i64 = k_eff // 2
                for step_h in range(0, half_k):
                    cur: i64 = half_k - 1 - step_h
                    for _s1 in range(0, 9):
                        lc: i64 = cur * 2 + 1
                        if lc < k_eff and cur >= 0 and cur < k_eff:
                            sm: i64 = lc
                            rc: i64 = lc + 1
                            if rc < k_eff:
                                if work_heap[r, rc] < work_heap[r, lc]:
                                    sm = rc
                            if work_heap[r, sm] < work_heap[r, cur]:
                                tmp_h: f32 = work_heap[r, cur]
                                work_heap[r, cur] = work_heap[r, sm]
                                work_heap[r, sm] = tmp_h
                                cur = sm
                            else:
                                break
                        else:
                            break
                # Single linear scan over remaining vocab
                for c in range(k_eff, vocab):
                    lv: f32 = logits[r, c]
                    if lv > work_heap[r, 0]:
                        work_heap[r, 0] = lv
                        cur2: i64 = 0
                        for _s2 in range(0, 9):
                            lc2: i64 = cur2 * 2 + 1
                            if lc2 < k_eff and cur2 >= 0 and cur2 < k_eff:
                                sm2: i64 = lc2
                                rc2: i64 = lc2 + 1
                                if rc2 < k_eff:
                                    if work_heap[r, rc2] < work_heap[r, lc2]:
                                        sm2 = rc2
                                if work_heap[r, sm2] < work_heap[r, cur2]:
                                    tmp_h2: f32 = work_heap[r, cur2]
                                    work_heap[r, cur2] = work_heap[r, sm2]
                                    work_heap[r, sm2] = tmp_h2
                                    cur2 = sm2
                                else:
                                    break
                            else:
                                break
                # Insertion sort the <= 256 top-k values descending
                for i in range(1, k_eff):
                    hv: f32 = work_heap[r, i]
                    j: i64 = i
                    while j > 0:
                        invariant(j >= 0)
                        invariant(j < k_eff)
                        decreases(j)
                        pv_i: i64 = j - 1
                        if hv > work_heap[r, pv_i]:
                            work_heap[r, j] = work_heap[r, pv_i]
                            work_heap[r, pv_i] = hv
                            j = pv_i
                        else:
                            j = 0
                keep_cnt: i64 = k_eff
                if do_topp == 1:
                    rmax: f32 = work_heap[r, 0]
                    sum_e: f64 = 0.0
                    for i in range(0, k_eff):
                        sum_e = sum_e + exp(f64(work_heap[r, i] - rmax))
                    tgt_e: f64 = f64(top_p) * sum_e
                    cum_e: f64 = 0.0
                    found_k: i64 = 0
                    for i in range(0, k_eff):
                        cum_e = cum_e + exp(f64(work_heap[r, i] - rmax))
                        if found_k == 0 and (i + 1) >= mk and cum_e >= tgt_e:
                            keep_cnt = i + 1
                            found_k = 1
                cut_idx: i64 = keep_cnt - 1
                if cut_idx < 0:
                    cut_idx = 0
                cutoff: f32 = work_heap[r, cut_idx]
                tied_keep: i64 = 0
                for i in range(0, keep_cnt):
                    if work_heap[r, i] == cutoff:
                        tied_keep = tied_keep + 1
                for c in range(0, vocab):
                    xv: f32 = logits[r, c]
                    if xv < cutoff:
                        logits[r, c] = neg_inf
                    elif xv == cutoff:
                        if tied_keep > 0:
                            tied_keep = tied_keep - 1
                        else:
                            logits[r, c] = neg_inf
            else:
                # Regime B: O(V) zero-allocation 4-byte MSB radix threshold selection
                # Step B1: If top_k > 256 (and < vocab), mask outside top-k first
                if do_topk == 1:
                    k_prefix: i64 = 0
                    k_acc: i64 = 0
                    k_done: i64 = 0
                    k_cut: i64 = 0
                    k_tied: i64 = 0
                    for pass_idx in range(0, 4):
                        if k_done == 0:
                            shift: i64 = (3 - pass_idx) * 8
                            hi_shift: i64 = shift + 8
                            for b in range(0, 256):
                                work_cnt[r, b] = i32(0)
                                work_key[r, b] = 0
                            for c in range(0, vocab):
                                u_k: i64 = i64(f32_to_u32(logits[r, c]))
                                key_k: i64 = u_k ^ 2147483648
                                if (u_k & 2147483648) != 0:
                                    key_k = u_k ^ 4294967295
                                match_k: i64 = 1
                                if pass_idx > 0:
                                    if (key_k >> hi_shift) != k_prefix:
                                        match_k = 0
                                if match_k == 1:
                                    bk: i64 = (key_k >> shift) & 255
                                    work_cnt[r, bk] = i32(i64(work_cnt[r, bk]) + 1)
                                    work_key[r, bk] = key_k
                            chosen_b: i64 = 0
                            found_b: i64 = 0
                            for step_b in range(0, 256):
                                bi: i64 = 255 - step_b
                                if found_b == 0:
                                    cnt_b: i64 = i64(work_cnt[r, bi])
                                    if cnt_b > 0 and cnt_b <= vocab and k_acc >= 0 and k_acc <= vocab:
                                        if k_acc + cnt_b >= k_eff:
                                            chosen_b = bi
                                            found_b = 1
                                        else:
                                            k_acc = k_acc + cnt_b
                            k_prefix = (k_prefix << 8) | chosen_b
                            rem_b: i64 = i64(work_cnt[r, chosen_b])
                            if rem_b <= 1:
                                k_cut = work_key[r, chosen_b]
                                if k_acc >= 0 and k_acc <= k_eff:
                                    k_tied = k_eff - k_acc
                                else:
                                    k_tied = 0
                                k_done = 1
                            elif pass_idx == 3:
                                k_cut = k_prefix
                                if k_acc >= 0 and k_acc <= k_eff:
                                    k_tied = k_eff - k_acc
                                else:
                                    k_tied = 0
                                k_done = 1
                    for c in range(0, vocab):
                        u_m: i64 = i64(f32_to_u32(logits[r, c]))
                        key_m: i64 = u_m ^ 2147483648
                        if (u_m & 2147483648) != 0:
                            key_m = u_m ^ 4294967295
                        if key_m < k_cut:
                            logits[r, c] = neg_inf
                        elif key_m == k_cut:
                            if k_tied > 0:
                                k_tied = k_tied - 1
                            else:
                                logits[r, c] = neg_inf
                # Step B2: Top-p nucleus filtering over surviving (non-`-inf`) tokens
                if do_topp == 1:
                    rmax_b: f32 = f32(0.0)
                    has_max: i64 = 0
                    for c in range(0, vocab):
                        v_r: f32 = logits[r, c]
                        u_r: i64 = i64(f32_to_u32(v_r))
                        if u_r != 4286578688:
                            if has_max == 0 or v_r > rmax_b:
                                rmax_b = v_r
                                has_max = 1
                    if has_max == 1:
                        p_prefix: i64 = 0
                        p_acc_cnt: i64 = 0
                        p_acc_exp: f64 = 0.0
                        p_tgt_exp: f64 = 0.0
                        p_done: i64 = 0
                        p_cut: i64 = 0
                        p_tied: i64 = 0
                        p_has_cut: i64 = 0
                        for pass_idx in range(0, 4):
                            if p_done == 0:
                                shift2: i64 = (3 - pass_idx) * 8
                                hi_shift2: i64 = shift2 + 8
                                for b in range(0, 256):
                                    work_cnt[r, b] = i32(0)
                                    work_exp[r, b] = 0.0
                                    work_key[r, b] = 0
                                pass_sum: f64 = 0.0
                                for c in range(0, vocab):
                                    v_p: f32 = logits[r, c]
                                    u_p: i64 = i64(f32_to_u32(v_p))
                                    if u_p != 4286578688:
                                        key_p: i64 = u_p ^ 2147483648
                                        if (u_p & 2147483648) != 0:
                                            key_p = u_p ^ 4294967295
                                        match_p: i64 = 1
                                        if pass_idx > 0:
                                            if (key_p >> hi_shift2) != p_prefix:
                                                match_p = 0
                                        if match_p == 1:
                                            diff_p: f64 = f64(v_p - rmax_b)
                                            ev: f64 = 0.0
                                            if diff_p > -40.0:
                                                ev = exp(diff_p)
                                            bp: i64 = (key_p >> shift2) & 255
                                            work_cnt[r, bp] = i32(i64(work_cnt[r, bp]) + 1)
                                            work_exp[r, bp] = work_exp[r, bp] + ev
                                            work_key[r, bp] = key_p
                                            pass_sum = pass_sum + ev
                                if pass_idx == 0:
                                    p_tgt_exp = f64(top_p) * pass_sum
                                chosen_p: i64 = 0
                                found_p: i64 = 0
                                for step_p in range(0, 256):
                                    bi2: i64 = 255 - step_p
                                    if found_p == 0:
                                        cnt_p: i64 = i64(work_cnt[r, bi2])
                                        exp_p: f64 = work_exp[r, bi2]
                                        if cnt_p > 0 and cnt_p <= vocab and p_acc_cnt >= 0 and p_acc_cnt <= vocab:
                                            if (p_acc_cnt + cnt_p) >= mk and (p_acc_exp + exp_p) >= p_tgt_exp:
                                                chosen_p = bi2
                                                found_p = 1
                                            else:
                                                p_acc_cnt = p_acc_cnt + cnt_p
                                                p_acc_exp = p_acc_exp + exp_p
                                if found_p == 0:
                                    p_done = 1
                                    p_has_cut = 0
                                else:
                                    p_prefix = (p_prefix << 8) | chosen_p
                                    rem_p: i64 = i64(work_cnt[r, chosen_p])
                                    if rem_p <= 1:
                                        p_cut = work_key[r, chosen_p]
                                        p_tied = 1
                                        p_has_cut = 1
                                        p_done = 1
                                    elif pass_idx == 3:
                                        p_cut = p_prefix
                                        if rem_p > 0 and rem_p <= vocab:
                                            per_elem_e: f64 = work_exp[r, chosen_p] / f64(rem_p)
                                            need_m: i64 = 1
                                            if p_acc_cnt >= 0 and p_acc_cnt < mk:
                                                need_m = mk - p_acc_cnt
                                            if need_m < 1:
                                                need_m = 1
                                            if need_m > rem_p:
                                                need_m = rem_p
                                            cur_e_acc: f64 = p_acc_exp + f64(need_m) * per_elem_e
                                            while need_m < rem_p and cur_e_acc < p_tgt_exp:
                                                invariant(need_m >= 1)
                                                invariant(need_m <= rem_p)
                                                decreases(rem_p - need_m)
                                                need_m = need_m + 1
                                                cur_e_acc = cur_e_acc + per_elem_e
                                            p_tied = need_m
                                        else:
                                            p_tied = 1
                                        p_has_cut = 1
                                        p_done = 1
                        if p_has_cut == 1:
                            for c in range(0, vocab):
                                u_f: i64 = i64(f32_to_u32(logits[r, c]))
                                if u_f != 4286578688:
                                    key_f: i64 = u_f ^ 2147483648
                                    if (u_f & 2147483648) != 0:
                                        key_f = u_f ^ 4294967295
                                    if key_f < p_cut:
                                        logits[r, c] = neg_inf
                                    elif key_f == p_cut:
                                        if p_tied > 0:
                                            p_tied = p_tied - 1
                                        else:
                                            logits[r, c] = neg_inf
        return n_rows

    return stdlib_top_k_top_p_filter_f32


@lru_cache(maxsize=1)
def get_adaptive_spec_budget_f64() -> Any:
    @verified
    def stdlib_adaptive_spec_budget_f64(
        draft_probs: Slice2D[f64],
        max_budget: i64,
        alpha: f64,
        out_sorted: MutSlice[f64],
        out_cumsum: MutSlice[f64],
        scratch: MutSlice[f64],
    ) -> i64:
        requires(rows(draft_probs) >= 1)
        requires(cols(draft_probs) >= 1)
        requires(rows(draft_probs) <= 65536)
        requires(cols(draft_probs) <= 1024)
        requires(len(out_sorted) >= 1)
        requires(len(out_sorted) <= 67108864)
        requires(len(out_cumsum) == len(out_sorted))
        requires(len(scratch) == len(out_sorted))
        requires(max_budget >= 0)
        requires(max_budget <= 67108864)
        requires(finite(draft_probs))
        requires(finite(alpha))
        requires(alpha > 0.0)
        requires(alpha <= 1.0)
        ensures(result >= 0)
        b: i64 = rows(draft_probs)
        k: i64 = cols(draft_probs)
        n_buf: i64 = len(out_sorted)
        n: i64 = b * k
        if n > n_buf:
            n = n_buf
        # 1. Row-wise cumulative survival product `cumprod(draft_probs[r, c])`
        for r in range(0, b):
            prod: f64 = 1.0
            row_base: i64 = r * k
            for c in range(0, k):
                p_v: f64 = draft_probs[r, c]
                if p_v < 0.0:
                    p_v = 0.0
                if p_v > 1.0:
                    p_v = 1.0
                prod = prod * p_v
                dst: i64 = row_base + c
                if dst >= 0 and dst < n:
                    out_sorted[dst] = prod
        # 2. Sort all `n` survival scores descending (run-16 insertion + bottom-up merge sort)
        n_runs: i64 = (n + 15) // 16
        for run_idx in range(0, n_runs):
            base: i64 = run_idx * 16
            run_end: i64 = base + 16
            if run_end > n:
                run_end = n
            for i in range(base + 1, run_end):
                sv: f64 = out_sorted[i]
                j: i64 = i
                while j > base:
                    invariant(j >= base)
                    invariant(j < run_end)
                    decreases(j - base)
                    prev: i64 = j - 1
                    pv: f64 = out_sorted[prev]
                    if sv > pv:
                        out_sorted[j] = pv
                        out_sorted[prev] = sv
                        j = prev
                    else:
                        j = base
        src_is_out: i64 = 1
        width: i64 = 16
        for _lvl in range(0, 24):
            if width < n:
                step: i64 = width * 2
                n_pairs: i64 = (n + step - 1) // step
                for pair in range(0, n_pairs):
                    left: i64 = pair * step
                    mid: i64 = left + width
                    if mid > n:
                        mid = n
                    right: i64 = mid + width
                    if right > n:
                        right = n
                    i: i64 = left
                    j = mid
                    if src_is_out == 1:
                        for kk in range(left, right):
                            if i >= 0 and i < mid and j >= 0 and j < right:
                                vi: f64 = out_sorted[i]
                                vj: f64 = out_sorted[j]
                                tk_l: i64 = 0
                                mv_s: f64 = vj
                                if vi >= vj:
                                    tk_l = 1
                                    mv_s = vi
                                scratch[kk] = mv_s
                                i = i + tk_l
                                j = j + (1 - tk_l)
                            elif i >= 0 and i < mid:
                                scratch[kk] = out_sorted[i]
                                i = i + 1
                            elif j >= 0 and j < right:
                                scratch[kk] = out_sorted[j]
                                j = j + 1
                    else:
                        for kk in range(left, right):
                            if i >= 0 and i < mid and j >= 0 and j < right:
                                vi2: f64 = scratch[i]
                                vj2: f64 = scratch[j]
                                tk_l2: i64 = 0
                                mv_s2: f64 = vj2
                                if vi2 >= vj2:
                                    tk_l2 = 1
                                    mv_s2 = vi2
                                out_sorted[kk] = mv_s2
                                i = i + tk_l2
                                j = j + (1 - tk_l2)
                            elif i >= 0 and i < mid:
                                out_sorted[kk] = scratch[i]
                                i = i + 1
                            elif j >= 0 and j < right:
                                out_sorted[kk] = scratch[j]
                                j = j + 1
                src_is_out = 1 - src_is_out
                width = width * 2
        if src_is_out == 0:
            for i in range(0, n):
                out_sorted[i] = scratch[i]
        # 3. Cumulative expected accepted tokens `cumsum`
        acc: f64 = 0.0
        for i in range(0, n):
            acc = acc + out_sorted[i]
            out_cumsum[i] = acc
        # 4. Optimal admitted draft token budget for capture ratio `alpha` within `max_budget`
        cap: i64 = max_budget
        if cap > n:
            cap = n
        if cap <= 0:
            return 0
        total_exp: f64 = out_cumsum[cap - 1]
        if total_exp <= 0.0:
            return 0
        target: f64 = alpha * total_exp
        opt: i64 = cap
        found: i64 = 0
        for i in range(0, cap):
            if found == 0 and out_cumsum[i] >= target:
                opt = i + 1
                found = 1
        return opt

    return stdlib_adaptive_spec_budget_f64


@lru_cache(maxsize=8)
def get_prefix_scan_i32(backend: str = "c") -> Any:
    be = _normalize_backend(backend)

    @verified(backend=be)
    def prefix_scan_i32(
        x: Slice[i32],
        out: MutSlice[i32],
    ) -> i64:
        requires(len(x) >= 1)
        requires(len(x) <= 50000000)
        requires(len(out) == len(x))
        ensures(result >= 1)
        n: i64 = len(x)
        acc: i64 = 0
        for i in range(0, n):
            acc += i64(x[i])
            out[i] = i32(acc)
        return n

    return prefix_scan_i32


@lru_cache(maxsize=8)
def get_scatter_min_i32(backend: str = "c") -> Any:
    be = _normalize_backend(backend)

    @verified(backend=be)
    def scatter_min_i32(
        indices: Slice[i32],
        values: Slice[i32],
        out_min: MutSlice[i32],
    ) -> i64:
        requires(len(indices) >= 1)
        requires(len(indices) <= 50000000)
        requires(len(values) == len(indices))
        requires(len(out_min) >= 1)
        requires(len(out_min) <= 50000000)
        ensures(result >= 1)
        n: i64 = len(indices)
        m: i64 = len(out_min)
        for i in range(0, n):
            idx: i64 = i64(indices[i])
            if idx >= 0 and idx < m:
                v: i32 = values[i]
                if v < out_min[idx]:
                    out_min[idx] = v
        return n

    return scatter_min_i32


def sort_f32(x: Any, descending: bool = False) -> Any:
    """Verified O(N) 4-pass LSD radix sort over finite `f32` values."""
    desc_flag = 1 if descending else 0
    if np is not None:
        if isinstance(x, np.ndarray) and x.dtype == np.float32 and x.ndim == 1 and x.flags.c_contiguous:
            xa = x
        else:
            xa = np.ascontiguousarray(x, dtype=np.float32).ravel()
        if xa.size == 0:
            return np.empty(0, dtype=np.float32)
        out = np.empty_like(xa)
        scratch = np.empty_like(xa)
        get_sort_f32()(xa, desc_flag, out, scratch)
        return out

    xa_py = array("f", (float(v) for v in x))
    n = len(xa_py)
    if n == 0:
        return []
    out_py = array("f", [0.0]) * n
    scratch_py = array("f", [0.0]) * n
    get_sort_f32()(xa_py, desc_flag, out_py, scratch_py)
    return list(out_py)


def sort_f64(x: Any, descending: bool = False) -> Any:
    """Verified O(N) 8-pass LSD radix sort over finite `f64` values (with small-N merge fallback)."""
    desc_flag = 1 if descending else 0
    if np is not None:
        if isinstance(x, np.ndarray) and x.dtype == np.float64 and x.ndim == 1 and x.flags.c_contiguous:
            xa = x
        else:
            xa = np.ascontiguousarray(x, dtype=np.float64).ravel()
        if xa.size == 0:
            return np.empty(0, dtype=np.float64)
        out = np.empty_like(xa)
        scratch = np.empty_like(xa)
        if xa.size > 64:
            rc = int(
                get_sort_f64_radix_u64()(
                    xa.view(np.uint64),
                    desc_flag,
                    out.view(np.uint64),
                    scratch.view(np.uint64),
                )
            )
            if rc < 0:
                raise ValueError("Nytro precondition failed: input array contains non-finite (NaN/Inf) f64 values")
            return out
        get_sort_f64()(xa, desc_flag, out, scratch)
        return out

    xa_py = array("d", (float(v) for v in x))
    n = len(xa_py)
    if n == 0:
        return []
    out_py = array("d", [0.0]) * n
    scratch_py = array("d", [0.0]) * n
    get_sort_f64()(xa_py, desc_flag, out_py, scratch_py)
    return list(out_py)


def top_k_top_p_filter_f32(
    logits_2d: Any,
    top_k: int = 0,
    top_p: float = 1.0,
    min_tokens_to_keep: int = 1,
) -> Any:
    """In-place verified `prange` top-k + top-p nucleus logit filter (masks filtered tokens to `-inf`)."""
    tk = int(top_k)
    tp = float(top_p)
    mk = int(min_tokens_to_keep)
    if tk < 0:
        raise ValueError(f"top_k must be >= 0, got {tk}")
    if not math.isfinite(tp) or tp < 0.0 or tp > 1.0:
        raise ValueError(f"top_p must be finite in [0.0, 1.0], got {top_p!r}")
    if mk < 1:
        raise ValueError(f"min_tokens_to_keep must be >= 1, got {mk}")
    if np is not None:
        if (
            isinstance(logits_2d, np.ndarray)
            and logits_2d.dtype == np.float32
            and logits_2d.ndim == 2
            and logits_2d.flags.c_contiguous
        ):
            la = logits_2d
        else:
            la = np.ascontiguousarray(logits_2d, dtype=np.float32)
        if la.ndim != 2 or la.shape[0] == 0 or la.shape[1] == 0:
            raise ValueError(f"top_k_top_p_filter_f32 expects a non-empty 2D array, got shape {la.shape}")
        b_rows = int(la.shape[0])
        work_heap = np.empty((b_rows, 256), dtype=np.float32)
        work_cnt = np.empty((b_rows, 256), dtype=np.int32)
        work_exp = np.empty((b_rows, 256), dtype=np.float64)
        work_key = np.empty((b_rows, 256), dtype=np.int64)
        get_top_k_top_p_filter_f32()(la, tk, tp, mk, work_heap, work_cnt, work_exp, work_key)
        return la
    raise ImportError("top_k_top_p_filter_f32 requires NumPy for 2D MutSlice2D buffers")


def adaptive_spec_budget_f64(
    draft_probs_2d: Any,
    max_budget: int,
    alpha: float = 1.0,
) -> PyTuple[int, float, Any]:
    """Compute `(opt_budget, expected_accepted, cum_expected)` in one verified zero-alloc call."""
    mb = int(max_budget)
    al = float(alpha)
    if mb < 0:
        raise ValueError(f"max_budget must be >= 0, got {mb}")
    if not math.isfinite(al) or al <= 0.0 or al > 1.0:
        raise ValueError(f"alpha must be finite in (0.0, 1.0], got {alpha!r}")
    if np is not None:
        if (
            isinstance(draft_probs_2d, np.ndarray)
            and draft_probs_2d.dtype == np.float64
            and draft_probs_2d.ndim == 2
            and draft_probs_2d.flags.c_contiguous
        ):
            pa = draft_probs_2d
        else:
            pa = np.ascontiguousarray(draft_probs_2d, dtype=np.float64)
        if pa.ndim != 2 or pa.shape[0] == 0 or pa.shape[1] == 0:
            raise ValueError(f"adaptive_spec_budget_f64 expects a non-empty 2D array, got shape {pa.shape}")
        n = int(pa.shape[0] * pa.shape[1])
        out_sorted = np.empty(n, dtype=np.float64)
        out_cumsum = np.empty(n, dtype=np.float64)
        scratch = np.empty(n, dtype=np.float64)
        opt = int(get_adaptive_spec_budget_f64()(pa, mb, al, out_sorted, out_cumsum, scratch))
        exp_acc = float(out_cumsum[opt - 1]) if opt > 0 else 0.0
        return opt, exp_acc, out_cumsum
    raise ImportError("adaptive_spec_budget_f64 requires NumPy for 2D Slice2D buffers")


def prefix_scan_i32(x: Any, *, backend: str = "auto", out: Any = None) -> Any:
    """Compute inclusive prefix scan `out[i] = sum_{j<=i} x[j]` on `c`, `metal`, or `cuda` (NumPy or CUDA `torch.Tensor`)."""
    if hasattr(x, "__dlpack__") and getattr(x, "is_cuda", False):
        import nytro
        import torch  # type: ignore

        xa = x.detach().to(torch.int32).contiguous().reshape(-1)
        if int(xa.numel()) == 0:
            return torch.empty(0, dtype=torch.int32, device=xa.device)
        be = "cuda" if backend == "auto" else backend
        fn = get_prefix_scan_i32(be)
        dst = torch.empty_like(xa) if out is None else out.reshape(-1)
        nytro.cuda_set_stream(fn, int(torch.cuda.current_stream(xa.device).cuda_stream))
        fn(xa, dst)
        return dst.reshape(x.shape) if out is None else out

    fn = get_prefix_scan_i32("c" if backend == "auto" else backend)
    if np is not None:
        if isinstance(x, np.ndarray) and x.dtype == np.int32 and x.ndim == 1 and x.flags.c_contiguous:
            xa = x
        else:
            xa = np.ascontiguousarray(x, dtype=np.int32).ravel()
        if xa.size == 0:
            return np.empty(0, dtype=np.int32)
        dst = np.empty_like(xa) if out is None else out.ravel()
        fn(xa, dst)
        return dst if out is None else out

    xa_py = array("i", (int(v) for v in x))
    n = len(xa_py)
    if n == 0:
        return []
    out_py = array("i", [0]) * n
    fn(xa_py, out_py)
    return list(out_py)


def scatter_min_i32(
    indices: Any,
    values: Any,
    out_min: Any,
    *,
    backend: str = "auto",
) -> Any:
    """In-place scatter-min `out_min[indices[i]] = min(out_min[indices[i]], values[i])` on `c`, `metal`, or `cuda`."""
    if hasattr(indices, "__dlpack__") and getattr(indices, "is_cuda", False):
        import nytro
        import torch  # type: ignore

        ia = indices.detach().to(torch.int32).contiguous().reshape(-1)
        va = values.detach().to(device=ia.device, dtype=torch.int32).contiguous().reshape(-1)
        oa = out_min.detach().reshape(-1)
        if int(ia.numel()) != int(va.numel()):
            raise ValueError(f"scatter_min_i32 expects len(indices) == len(values), got {int(ia.numel())} != {int(va.numel())}")
        if int(ia.numel()) == 0:
            return out_min
        if int(oa.numel()) == 0:
            raise ValueError("scatter_min_i32 requires non-empty out_min")
        be = "cuda" if backend == "auto" else backend
        fn = get_scatter_min_i32(be)
        nytro.cuda_set_stream(fn, int(torch.cuda.current_stream(ia.device).cuda_stream))
        fn(ia, va, oa)
        return out_min

    fn = get_scatter_min_i32("c" if backend == "auto" else backend)
    if np is not None:
        ia = indices if (isinstance(indices, np.ndarray) and indices.dtype == np.int32 and indices.ndim == 1 and indices.flags.c_contiguous) else np.ascontiguousarray(indices, dtype=np.int32).ravel()
        va = values if (isinstance(values, np.ndarray) and values.dtype == np.int32 and values.ndim == 1 and values.flags.c_contiguous) else np.ascontiguousarray(values, dtype=np.int32).ravel()
        oa = out_min if (isinstance(out_min, np.ndarray) and out_min.dtype == np.int32 and out_min.ndim == 1 and out_min.flags.c_contiguous) else np.ascontiguousarray(out_min, dtype=np.int32).ravel()
        if ia.size != va.size:
            raise ValueError(f"scatter_min_i32 expects len(indices) == len(values), got {ia.size} != {va.size}")
        if ia.size == 0:
            return oa
        if oa.size == 0:
            raise ValueError("scatter_min_i32 requires non-empty out_min")
        if int(np.min(ia)) < 0 or int(np.max(ia)) >= oa.size:
            raise ValueError(f"scatter_min_i32 indices out of bounds for len(out_min)={oa.size}")
        fn(ia, va, oa)
        return oa

    ia_py = array("i", (int(v) for v in indices))
    va_py = array("i", (int(v) for v in values))
    oa_py = out_min if isinstance(out_min, array) and out_min.typecode == "i" else array("i", (int(v) for v in out_min))
    if len(ia_py) != len(va_py):
        raise ValueError(f"scatter_min_i32 expects len(indices) == len(values), got {len(ia_py)} != {len(va_py)}")
    if len(ia_py) == 0:
        return list(oa_py)
    if len(oa_py) == 0:
        raise ValueError("scatter_min_i32 requires non-empty out_min")
    for idx_v in ia_py:
        if idx_v < 0 or idx_v >= len(oa_py):
            raise ValueError(f"scatter_min_i32 index {idx_v} out of bounds for len(out_min)={len(oa_py)}")
    fn(ia_py, va_py, oa_py)
    return list(oa_py)


@lru_cache(maxsize=1)
def get_bm25_score_csr_f64() -> Any:
    """Verified CSR BM25 document scorer matching standard Lucene/Okapi BM25+.

    Computes ``scores[doc_ids[p]] += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avg_dl))``
    for each query term posting slice ``[term_ptr[t], term_ptr[t + 1])``.
    """

    @verified
    def stdlib_bm25_score_csr_f64(
        term_idf: Slice[f64],
        term_ptr: Slice[i64],
        doc_ids: Slice[i64],
        tfs: Slice[f64],
        doc_lens: Slice[f64],
        avg_dl: f64,
        k1: f64,
        b: f64,
        scores: MutSlice[f64],
    ) -> i64:
        requires(len(term_idf) >= 1)
        requires(len(term_idf) <= 100000)
        requires(len(term_ptr) == len(term_idf) + 1)
        requires(len(doc_ids) >= 1)
        requires(len(doc_ids) <= 5000000)
        requires(len(tfs) == len(doc_ids))
        requires(len(doc_lens) >= 1)
        requires(len(doc_lens) <= 1000000)
        requires(len(scores) == len(doc_lens))
        requires(avg_dl > 0.0)
        requires(k1 >= 0.0)
        requires(b >= 0.0)
        requires(b <= 1.0)
        requires(finite(term_idf))
        requires(finite(tfs))
        requires(finite(doc_lens))
        ensures(result >= 0)
        n_terms: i64 = len(term_idf)
        n_post: i64 = len(doc_ids)
        n_docs: i64 = len(doc_lens)
        processed: i64 = 0
        for t in range(0, n_terms):
            idf: f64 = term_idf[t]
            lo: i64 = term_ptr[t]
            hi: i64 = term_ptr[t + 1]
            if lo < 0:
                lo = 0
            if hi > n_post:
                hi = n_post
            if hi > lo:
                for p in range(lo, hi):
                    d: i64 = doc_ids[p]
                    if d >= 0 and d < n_docs:
                        tf: f64 = tfs[p]
                        dl: f64 = doc_lens[d]
                        denom: f64 = tf + k1 * (1.0 - b + b * dl / avg_dl)
                        if denom > 0.0:
                            scores[d] = scores[d] + idf * tf * (k1 + 1.0) / denom
                        processed = processed + 1
        return processed

    return stdlib_bm25_score_csr_f64


@lru_cache(maxsize=1)
def get_subset_sum_ways_i64() -> Any:
    """Verified 1D integer knapsack subset-sum DP (descending accumulation).

    Computes ``ways[cost] += ways[cost - w]`` for each positive weight ``w``
    in ``weights`` up to ``limit`` (exact match for sign-flip tail DP).
    Returns ``-1`` if the exact count would overflow signed 64-bit integer.
    """

    @verified
    def stdlib_subset_sum_ways_i64(
        weights: Slice[i64],
        limit: i64,
        ways: MutSlice[i64],
    ) -> i64:
        requires(len(weights) >= 1)
        requires(len(weights) <= 4096)
        requires(limit >= 0)
        requires(limit <= 200000)
        requires(len(ways) == limit + 1)
        ensures(result >= -1)
        n_w: i64 = len(weights)
        for i in range(0, limit + 1):
            ways[i] = 0
        ways[0] = 1
        overflowed: i64 = 0
        for wi in range(0, n_w):
            w: i64 = weights[wi]
            if w < 0 and w >= -200000:
                w = -w
            if w > 0 and w <= limit and overflowed == 0:
                cnt: i64 = limit - w + 1
                for step in range(0, cnt):
                    if overflowed == 0:
                        cost: i64 = limit - step
                        if cost < 0:
                            cost = 0
                        if cost > limit:
                            cost = limit
                        prev: i64 = cost - w
                        if prev < 0:
                            prev = 0
                        if prev > limit:
                            prev = limit
                        a: i64 = ways[cost]
                        b: i64 = ways[prev]
                        if a >= 0 and b >= 0 and a <= 4611686018427387903 and b <= 4611686018427387903:
                            ways[cost] = a + b
                        else:
                            overflowed = 1
        if overflowed != 0:
            return -1
        total: i64 = 0
        for i in range(0, limit + 1):
            v: i64 = ways[i]
            if v >= 0 and total <= 4611686018427387903 and v <= 4611686018427387903:
                total = total + v
            else:
                return -1
        return total

    return stdlib_subset_sum_ways_i64


@lru_cache(maxsize=1)
def get_jaccard_matrix_u64() -> Any:
    """Verified pairwise Jaccard distance matrix over packed ``u64`` bitsets.

    Uses Nytro's native hardware ``popcount()`` builtin (``__builtin_popcountll`` /
    x86 ``POPCNT`` / ARM64 ``CNT``), precomputing row popcounts once and applying
    inclusion-exclusion ``|A | B| = popcnt(A) + popcnt(B) - popcnt(A & B)``.
    """

    @verified
    def stdlib_jaccard_matrix_u64(
        bitsets: Slice[u64],
        row_pops: MutSlice[i64],
        n_docs: i64,
        n_words: i64,
        out_dist: MutSlice[f64],
    ) -> i64:
        requires(n_docs >= 1)
        requires(n_docs <= 4096)
        requires(n_words >= 1)
        requires(n_words <= 1024)
        requires(len(bitsets) == n_docs * n_words)
        requires(len(row_pops) == n_docs)
        requires(len(out_dist) == n_docs * n_docs)
        ensures(result >= 0)
        for i in range(0, n_docs):
            ic: i64 = i
            if ic < 0:
                ic = 0
            if ic >= n_docs:
                ic = n_docs - 1
            row_i: i64 = ic * n_words
            pop_sum: i64 = 0
            for w in range(0, n_words):
                wc: i64 = w
                if wc < 0:
                    wc = 0
                if wc >= n_words:
                    wc = n_words - 1
                pc: i64 = popcount(bitsets[row_i + wc])
                if pc < 0:
                    pc = 0
                if pc > 64:
                    pc = 64
                pop_sum = pop_sum + pc
            if pop_sum > 65536:
                pop_sum = 65536
            row_pops[ic] = pop_sum
        for i in range(0, n_docs):
            ic: i64 = i
            if ic < 0:
                ic = 0
            if ic >= n_docs:
                ic = n_docs - 1
            out_dist[ic * n_docs + ic] = 0.0
            row_i: i64 = ic * n_words
            pi: i64 = row_pops[ic]
            if pi < 0:
                pi = 0
            if pi > 65536:
                pi = 65536
            for j in range(i + 1, n_docs):
                jc: i64 = j
                if jc < 0:
                    jc = 0
                if jc >= n_docs:
                    jc = n_docs - 1
                row_j: i64 = jc * n_words
                pj: i64 = row_pops[jc]
                if pj < 0:
                    pj = 0
                if pj > 65536:
                    pj = 65536
                inter: i64 = 0
                for w in range(0, n_words):
                    wc: i64 = w
                    if wc < 0:
                        wc = 0
                    if wc >= n_words:
                        wc = n_words - 1
                    c_x: i64 = popcount(bitsets[row_i + wc] & bitsets[row_j + wc])
                    if c_x < 0:
                        c_x = 0
                    if c_x > 64:
                        c_x = 64
                    inter = inter + c_x
                union: i64 = pi + pj - inter
                dist: f64 = 0.0
                if union > 0:
                    dist = 1.0 - f64(inter) / f64(union)
                out_dist[ic * n_docs + jc] = dist
                out_dist[jc * n_docs + ic] = dist
        return n_docs

    return stdlib_jaccard_matrix_u64


def bm25_score_csr_f64(
    term_idf: Any,
    term_ptr: Any,
    doc_ids: Any,
    tfs: Any,
    doc_lens: Any,
    avg_dl: float,
    k1: float = 1.5,
    b: float = 0.75,
    out_scores: Any = None,
) -> Any:
    """Compute Okapi/Lucene BM25 document scores over CSR posting arrays."""
    avg_f, k1_f, b_f = float(avg_dl), float(k1), float(b)
    if not (
        math.isfinite(avg_f)
        and avg_f > 0.0
        and math.isfinite(k1_f)
        and k1_f >= 0.0
        and math.isfinite(b_f)
        and 0.0 <= b_f <= 1.0
    ):
        raise ValueError("bm25_score_csr_f64 requires finite avg_dl > 0, k1 >= 0, and b in [0, 1]")
    if np is not None:
        dl_a = np.ascontiguousarray(doc_lens, dtype=np.float64)
        if dl_a.ndim != 1:
            raise ValueError(f"doc_lens must be 1D, got shape {dl_a.shape}")
        if out_scores is None:
            out = np.zeros(dl_a.size, dtype=np.float64)
        else:
            if not (
                isinstance(out_scores, np.ndarray)
                and out_scores.dtype == np.float64
                and out_scores.ndim == 1
                and out_scores.size == dl_a.size
                and out_scores.flags.c_contiguous
                and out_scores.flags.writeable
            ):
                raise ValueError(
                    f"out_scores must be a writable contiguous 1D float64 numpy.ndarray of len {dl_a.size}"
                )
            out = out_scores
        idf_a = np.ascontiguousarray(term_idf, dtype=np.float64)
        did_a = np.ascontiguousarray(doc_ids, dtype=np.int64)
        if dl_a.size == 0 or idf_a.size == 0 or did_a.size == 0:
            return out
        ptr_a = np.ascontiguousarray(term_ptr, dtype=np.int64)
        tf_a = np.ascontiguousarray(tfs, dtype=np.float64)
        get_bm25_score_csr_f64()(idf_a, ptr_a, did_a, tf_a, dl_a, avg_f, k1_f, b_f, out)
        return out
    dl_p = array("d", (float(v) for v in doc_lens))
    if out_scores is None:
        out_p = array("d", [0.0] * len(dl_p))
    else:
        if not (isinstance(out_scores, array) and out_scores.typecode == "d" and len(out_scores) == len(dl_p)):
            raise ValueError(f"out_scores must be an array('d') of length {len(dl_p)}")
        out_p = out_scores
    idf_p = array("d", (float(v) for v in term_idf))
    did_p = array("q", (int(v) for v in doc_ids))
    if len(dl_p) == 0 or len(idf_p) == 0 or len(did_p) == 0:
        return out_p
    ptr_p = array("q", (int(v) for v in term_ptr))
    tf_p = array("d", (float(v) for v in tfs))
    get_bm25_score_csr_f64()(idf_p, ptr_p, did_p, tf_p, dl_p, avg_f, k1_f, b_f, out_p)
    return out_p


def subset_sum_ways_i64(weights: Any, limit: int) -> int:
    """Return exact count of subsets with total weight ``<= limit``."""
    lim = int(limit)
    if lim < 0:
        return 0
    w_seq = list(weights)
    if not w_seq:
        return 1
    if lim <= 200000 and len(w_seq) <= 4096:
        if np is not None:
            wa = np.ascontiguousarray(w_seq, dtype=np.int64)
            ways = np.empty(lim + 1, dtype=np.int64)
            res = int(get_subset_sum_ways_i64()(wa, lim, ways))
            if res >= 0:
                return res
        else:
            wp = array("q", (int(v) for v in w_seq))
            ways_p = array("q", [0] * (lim + 1))
            res = int(get_subset_sum_ways_i64()(wp, lim, ways_p))
            if res >= 0:
                return res
    # Overflow-safe packed big-int DP fallback (base 2^bits per bucket; runs in CPython C!)
    bits = max(1, len(w_seq) + 1)
    acc = 1
    cap_mask = (1 << ((lim + 1) * bits)) - 1
    for raw_w in w_seq:
        w = abs(int(raw_w))
        if 0 < w <= lim:
            acc = (acc + (acc << (w * bits))) & cap_mask
    bucket_mask = (1 << bits) - 1
    total = 0
    for _ in range(lim + 1):
        total += acc & bucket_mask
        acc >>= bits
    return total


def jaccard_matrix_u64(bitsets: Any, n_docs: int, n_words: int) -> Any:
    """Compute pairwise Jaccard distance matrix over packed ``u64`` bitsets."""
    nd, nw = int(n_docs), int(n_words)
    if nd <= 0 or nw <= 0:
        return np.empty((max(nd, 0), max(nd, 0)), dtype=np.float64) if np is not None else []
    if np is not None:
        bs = np.ascontiguousarray(bitsets, dtype=np.uint64).ravel()
        pops = np.empty(nd, dtype=np.int64)
        out = np.empty(nd * nd, dtype=np.float64)
        get_jaccard_matrix_u64()(bs, pops, nd, nw, out)
        return out.reshape(nd, nd)
    bs_p = array("Q", (int(v) for v in bitsets))
    pops_p = array("q", [0] * nd)
    out_p = array("d", [0.0] * (nd * nd))
    get_jaccard_matrix_u64()(bs_p, pops_p, nd, nw, out_p)
    return [list(out_p[i * nd : (i + 1) * nd]) for i in range(nd)]


@lru_cache(maxsize=1)
def get_linear_sum_assignment_dense_f64() -> Any:
    """Verified Crouse (2016) / Jonker-Volgenant dense rectangular solver (zero `+inf` mask overhead)."""

    @verified
    def stdlib_linear_sum_assignment_dense_f64(
        cost: Slice2D[f64],
        u: MutSlice[f64],
        v: MutSlice[f64],
        row4col: MutSlice[i64],
        col4row: MutSlice[i64],
        shortest: MutSlice[f64],
        path: MutSlice[i64],
        remaining: MutSlice[i64],
        visited_cols: MutSlice[i64],
    ) -> i64:
        requires(rows(cost) >= 1)
        requires(cols(cost) >= rows(cost))
        requires(rows(cost) <= 2048)
        requires(cols(cost) <= 4096)
        requires(len(u) == rows(cost))
        requires(len(v) == cols(cost))
        requires(len(row4col) == cols(cost))
        requires(len(col4row) == rows(cost))
        requires(len(shortest) == cols(cost))
        requires(len(path) == cols(cost))
        requires(len(remaining) == cols(cost))
        requires(len(visited_cols) == cols(cost))
        requires(finite(cost))
        ensures(result == rows(cost))

        n: i64 = rows(cost)
        m: i64 = cols(cost)
        for j in range(0, m):
            v[j] = 0.0
            row4col[j] = -1

        # Phase 0: exact dual-feasible row reduction + greedy initial match
        for i in range(0, n):
            min_c: f64 = cost[i, 0]
            best_j: i64 = 0
            for j in range(1, m):
                cij: f64 = cost[i, j]
                if cij < min_c:
                    min_c = cij
                    best_j = j
            u[i] = min_c
            col4row[i] = -1
            if best_j >= 0 and best_j < m:
                if row4col[best_j] == -1:
                    row4col[best_j] = i
                    col4row[i] = best_j

        # For square matrices, tighten column duals for unmatched columns & greedily match more rows
        if n == m:
            for j in range(0, m):
                if row4col[j] == -1:
                    min_v: f64 = cost[0, j] - u[0]
                    for i in range(1, n):
                        red: f64 = cost[i, j] - u[i]
                        if red < min_v:
                            min_v = red
                    v[j] = min_v
            for i in range(0, n):
                if col4row[i] == -1:
                    ui: f64 = u[i]
                    for j in range(0, m):
                        if row4col[j] == -1:
                            if cost[i, j] - ui - v[j] <= 0.0:
                                row4col[j] = i
                                col4row[i] = j
                                break

        # Phase 1: Crouse (2016) shortest augmenting paths on remaining unmatched rows only
        for start_row in range(0, n):
            if col4row[start_row] != -1:
                continue
            u_start: f64 = u[start_row]
            best_idx: i64 = 0
            s0: f64 = cost[start_row, 0] - u_start - v[0]
            shortest[0] = s0
            path[0] = start_row
            remaining[0] = 0
            lowest: f64 = s0
            for j in range(1, m):
                sj: f64 = cost[start_row, j] - u_start - v[j]
                shortest[j] = sj
                path[j] = start_row
                remaining[j] = j
                if sj < lowest:
                    lowest = sj
                    best_idx = j

            num_rem: i64 = m
            num_vis: i64 = 0
            min_val: f64 = lowest
            sink: i64 = -1
            j_star: i64 = -1
            if best_idx >= 0 and best_idx < m:
                j_star = remaining[best_idx]
            if j_star >= 0 and j_star < m:
                if row4col[j_star] == -1:
                    sink = j_star
                else:
                    num_rem = num_rem - 1
                    if best_idx >= 0 and best_idx < m and num_rem >= 0 and num_rem < m:
                        remaining[best_idx] = remaining[num_rem]
                    if num_vis >= 0 and num_vis < m:
                        visited_cols[num_vis] = j_star
                        num_vis = num_vis + 1
                    cur_row: i64 = row4col[j_star]
                    for _step in range(0, m):
                        if num_rem <= 0 or cur_row < 0 or cur_row >= n:
                            break
                        u_cur: f64 = u[cur_row]
                        j0: i64 = remaining[0]
                        best_idx = 0
                        lowest = 0.0
                        if j0 >= 0 and j0 < m:
                            c0: f64 = min_val + cost[cur_row, j0] - u_cur - v[j0]
                            if c0 < shortest[j0]:
                                shortest[j0] = c0
                                path[j0] = cur_row
                            lowest = shortest[j0]
                        for idx in range(1, num_rem):
                            if idx >= 0 and idx < m:
                                jc: i64 = remaining[idx]
                                if jc >= 0 and jc < m:
                                    cand: f64 = min_val + cost[cur_row, jc] - u_cur - v[jc]
                                    sjc: f64 = shortest[jc]
                                    if cand < sjc:
                                        shortest[jc] = cand
                                        path[jc] = cur_row
                                        sjc = cand
                                    if sjc < lowest:
                                        lowest = sjc
                                        best_idx = idx
                        min_val = lowest
                        j_star = -1
                        if best_idx >= 0 and best_idx < m:
                            j_star = remaining[best_idx]
                        if j_star < 0 or j_star >= m:
                            break
                        if row4col[j_star] == -1:
                            sink = j_star
                            break
                        num_rem = num_rem - 1
                        if best_idx >= 0 and best_idx < m and num_rem >= 0 and num_rem < m:
                            remaining[best_idx] = remaining[num_rem]
                        if num_vis >= 0 and num_vis < m:
                            visited_cols[num_vis] = j_star
                            num_vis = num_vis + 1
                        cur_row = row4col[j_star]

            # Deferred O(num_vis) dual update
            u[start_row] = u[start_row] + min_val
            for vi in range(0, num_vis):
                if vi >= 0 and vi < m:
                    jv: i64 = visited_cols[vi]
                    if jv >= 0 and jv < m:
                        dj: f64 = min_val - shortest[jv]
                        v[jv] = v[jv] - dj
                        rj: i64 = row4col[jv]
                        if rj >= 0 and rj < n:
                            u[rj] = u[rj] + dj

            # Augment along shortest path from sink back to start_row
            j_aug: i64 = sink
            for _aug in range(0, n + 1):
                if j_aug < 0 or j_aug >= m:
                    break
                r_aug: i64 = path[j_aug]
                if r_aug < 0 or r_aug >= n:
                    break
                row4col[j_aug] = r_aug
                next_j: i64 = col4row[r_aug]
                col4row[r_aug] = j_aug
                if r_aug == start_row:
                    break
                j_aug = next_j

        return n

    return stdlib_linear_sum_assignment_dense_f64


@lru_cache(maxsize=1)
def get_linear_sum_assignment_f64() -> Any:
    """Verified O(N^2 * M) rectangular Hungarian / Jonker-Volgenant linear sum assignment solver."""

    @verified
    def stdlib_linear_sum_assignment_f64(
        cost: Slice2D[f64],
        valid: Slice2D[u8],
        u: MutSlice[f64],
        v: MutSlice[f64],
        p: MutSlice[i64],
        way: MutSlice[i64],
        minv: MutSlice[f64],
        minv_valid: MutSlice[u8],
        used: MutSlice[u8],
        out_col: MutSlice[i64],
    ) -> i64:
        requires(rows(cost) >= 1)
        requires(cols(cost) >= rows(cost))
        requires(rows(cost) <= 2048)
        requires(cols(cost) <= 4096)
        requires(rows(valid) == rows(cost))
        requires(cols(valid) == cols(cost))
        requires(len(u) == rows(cost) + 1)
        requires(len(v) == cols(cost) + 1)
        requires(len(p) == cols(cost) + 1)
        requires(len(way) == cols(cost) + 1)
        requires(len(minv) == cols(cost) + 1)
        requires(len(minv_valid) == cols(cost) + 1)
        requires(len(used) == cols(cost) + 1)
        requires(len(out_col) == rows(cost))
        requires(finite(cost))
        ensures(result >= -1)
        ensures(result <= rows(cost))

        n: i64 = rows(cost)
        m: i64 = cols(cost)
        zero: f64 = 0.0
        for i in range(0, n + 1):
            u[i] = zero
        for j in range(0, m + 1):
            v[j] = zero
            p[j] = 0
            way[j] = 0

        for i in range(1, n + 1):
            p[0] = i
            j0: i64 = 0
            for j in range(0, m + 1):
                minv[j] = zero
                minv_valid[j] = u8(0)
                used[j] = u8(0)
            for _step in range(0, m + 1):
                if j0 >= 0 and j0 <= m:
                    used[j0] = u8(1)
                i0: i64 = 0
                if j0 >= 0 and j0 <= m:
                    i0 = p[j0]
                has_delta: i64 = 0
                delta: f64 = zero
                j1: i64 = 0
                for j in range(1, m + 1):
                    if used[j] == u8(0):
                        if i0 >= 1 and i0 <= n:
                            if valid[i0 - 1, j - 1] != u8(0):
                                cur: f64 = cost[i0 - 1, j - 1] - u[i0] - v[j]
                                if minv_valid[j] == u8(0) or cur < minv[j]:
                                    minv[j] = cur
                                    minv_valid[j] = u8(1)
                                    way[j] = j0
                        if minv_valid[j] != u8(0):
                            if has_delta == 0 or minv[j] < delta:
                                delta = minv[j]
                                j1 = j
                                has_delta = 1
                if has_delta == 0:
                    return -1
                for j in range(0, m + 1):
                    if used[j] != u8(0):
                        pj: i64 = p[j]
                        if pj >= 0 and pj <= n:
                            u[pj] = u[pj] + delta
                        v[j] = v[j] - delta
                    elif minv_valid[j] != u8(0):
                        minv[j] = minv[j] - delta
                j0 = j1
                if j0 < 0 or j0 > m:
                    return -1
                if p[j0] == 0:
                    break
            for _back in range(0, m + 1):
                if j0 < 0 or j0 > m:
                    return -1
                j1b: i64 = way[j0]
                if j1b < 0 or j1b > m:
                    return -1
                p[j0] = p[j1b]
                j0 = j1b
                if j0 == 0:
                    break

        for j in range(1, m + 1):
            r: i64 = p[j]
            if r >= 1 and r <= n:
                out_col[r - 1] = j - 1
        return n

    return stdlib_linear_sum_assignment_f64


def linear_sum_assignment_f64(cost_matrix: Any) -> PyTuple[Any, Any]:
    """Solve rectangular linear sum assignment matching `scipy.optimize.linear_sum_assignment`."""
    if np is None:
        raise ImportError("linear_sum_assignment_f64 requires numpy")
    a = np.asarray(cost_matrix, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError(f"expected a 2D array, got {a.ndim}D")
    n, m = int(a.shape[0]), int(a.shape[1])
    if n == 0 or m == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    transposed = n > m
    work = np.ascontiguousarray(a.T if transposed else a, dtype=np.float64)
    rn, cm = int(work.shape[0]), int(work.shape[1])

    # Fast zero-overhead Crouse dense path (C ABI `requires(finite(cost))` validates finiteness in C)
    if rn <= 2048 and cm <= 4096:
        dws = getattr(_STATS_TLS, "lsa_dense_ws", None)
        if dws is None or dws[0] < rn or dws[1] < cm or cm > 2048:
            cap_r = max(rn, 64) if cm <= 2048 else rn
            cap_c = max(cm, 64) if cm <= 2048 else cm
            dws_new = (
                cap_r,
                cap_c,
                np.empty(cap_r, dtype=np.float64),
                np.empty(cap_c, dtype=np.float64),
                np.empty(cap_c, dtype=np.int64),
                np.empty(cap_r, dtype=np.int64),
                np.empty(cap_c, dtype=np.float64),
                np.empty(cap_c, dtype=np.int64),
                np.empty(cap_c, dtype=np.int64),
                np.empty(cap_c, dtype=np.int64),
                np.arange(cap_r, dtype=np.int64),
            )
            if cm <= 2048:
                _STATS_TLS.lsa_dense_ws = dws_new
            dws = dws_new
        try:
            col4row = dws[5][:rn]
            get_linear_sum_assignment_dense_f64()(
                work,
                dws[2][:rn],
                dws[3][:cm],
                dws[4][:cm],
                col4row,
                dws[6][:cm],
                dws[7][:cm],
                dws[8][:cm],
                dws[9][:cm],
            )
            res_col = col4row.copy()
            row_ind = dws[10][:rn].copy()
            if transposed:
                order = np.argsort(res_col, kind="stable")
                return res_col[order], row_ind[order]
            return row_ind, res_col
        except ValueError:
            pass

    if np.isnan(a).any() or np.isneginf(a).any():
        raise ValueError("matrix contains invalid numeric entries")
    finite_mask = np.isfinite(work)
    if not finite_mask.any(axis=1).all():
        raise ValueError("cost matrix is infeasible")
    if finite_mask.all():
        cost_fin = work
        ones_cache = getattr(_STATS_TLS, "lsa_ones", None)
        if ones_cache is None or ones_cache.shape != (rn, cm):
            ones_cache = np.ones((rn, cm), dtype=np.uint8)
            if rn * cm <= 65536:
                _STATS_TLS.lsa_ones = ones_cache
        valid_u8 = ones_cache
    else:
        cost_fin = np.where(finite_mask, work, 0.0)
        valid_u8 = finite_mask.astype(np.uint8)
    ws = getattr(_STATS_TLS, "lsa_ws", None)
    need_r = rn + 1
    need_c = cm + 1
    if ws is None or ws[0] < need_r or ws[1] < need_c or cm > 2048:
        cap_r = max(need_r, 64) if cm <= 2048 else need_r
        cap_c = max(need_c, 64) if cm <= 2048 else need_c
        ws_new = (
            cap_r,
            cap_c,
            np.empty(cap_r, dtype=np.float64),
            np.empty(cap_c, dtype=np.float64),
            np.empty(cap_c, dtype=np.int64),
            np.empty(cap_c, dtype=np.int64),
            np.empty(cap_c, dtype=np.float64),
            np.empty(cap_c, dtype=np.uint8),
            np.empty(cap_c, dtype=np.uint8),
            np.empty(cap_r, dtype=np.int64),
        )
        if cm <= 2048:
            _STATS_TLS.lsa_ws = ws_new
        ws = ws_new
    u = ws[2][:need_r]
    v = ws[3][:need_c]
    p = ws[4][:need_c]
    way = ws[5][:need_c]
    minv = ws[6][:need_c]
    minv_valid = ws[7][:need_c]
    used = ws[8][:need_c]
    out_col = ws[9][:rn]
    rc = int(
        get_linear_sum_assignment_f64()(
            cost_fin,
            valid_u8,
            u,
            v,
            p,
            way,
            minv,
            minv_valid,
            used,
            out_col,
        )
    )
    if rc < 0:
        raise ValueError("cost matrix is infeasible")
    res_col = out_col.copy()
    row_ind = np.arange(rn, dtype=np.int64)
    if transposed:
        order = np.argsort(res_col, kind="stable")
        return res_col[order], row_ind[order]
    return row_ind, res_col


@lru_cache(maxsize=1)
def get_kalman_xyah_predict_f64() -> Any:
    """Verified `prange` batched KalmanFilterXYAH predict (matches Ultralytics `multi_predict`)."""

    @verified
    def stdlib_kalman_xyah_predict_f64(
        means: MutSlice2D[f64],
        covs: MutSlice2D[f64],
    ) -> i64:
        requires(rows(means) >= 1)
        requires(rows(means) <= 200000)
        requires(cols(means) == 8)
        requires(rows(covs) == rows(means))
        requires(cols(covs) == 64)
        requires(finite(means))
        requires(finite(covs))
        ensures(result == rows(means))

        n: i64 = rows(means)
        std_pos: f64 = 0.05
        std_vel: f64 = 0.00625
        cp2: f64 = 1e-4
        cv2: f64 = 1e-10
        for t in prange(0, n):
            h: f64 = means[t, 3]
            p: f64 = std_pos * h
            v: f64 = std_vel * h
            p2: f64 = p * p
            v2: f64 = v * v
            for k in range(0, 4):
                means[t, k] = means[t, k] + means[t, k + 4]
            for r in range(0, 4):
                for c in range(0, 4):
                    i00: i64 = r * 8 + c
                    i01: i64 = r * 8 + (c + 4)
                    i10: i64 = (r + 4) * 8 + c
                    i11: i64 = (r + 4) * 8 + (c + 4)
                    c11: f64 = covs[t, i11]
                    covs[t, i00] = covs[t, i00] + covs[t, i01] + covs[t, i10] + c11
                    covs[t, i01] = covs[t, i01] + c11
                    covs[t, i10] = covs[t, i10] + c11
            covs[t, 0] = covs[t, 0] + p2
            covs[t, 9] = covs[t, 9] + p2
            covs[t, 18] = covs[t, 18] + cp2
            covs[t, 27] = covs[t, 27] + p2
            covs[t, 36] = covs[t, 36] + v2
            covs[t, 45] = covs[t, 45] + v2
            covs[t, 54] = covs[t, 54] + cv2
            covs[t, 63] = covs[t, 63] + v2
        return n

    return stdlib_kalman_xyah_predict_f64


@lru_cache(maxsize=1)
def get_kalman_xyah_update_f64() -> Any:
    """Verified `prange` batched KalmanFilterXYAH update via inline 4x4 Cholesky (zero BLAS/Accelerate)."""

    @verified
    def stdlib_kalman_xyah_update_f64(
        means: MutSlice2D[f64],
        covs: MutSlice2D[f64],
        meas: Slice2D[f64],
        confs: Slice[f64],
    ) -> i64:
        requires(rows(means) >= 1)
        requires(rows(means) <= 200000)
        requires(cols(means) == 8)
        requires(rows(covs) == rows(means))
        requires(cols(covs) == 64)
        requires(rows(meas) == rows(means))
        requires(cols(meas) == 4)
        requires(len(confs) == rows(means))
        requires(finite(means))
        requires(finite(covs))
        requires(finite(meas))
        requires(finite(confs))
        ensures(result == rows(means))

        n: i64 = rows(means)
        std_pos: f64 = 0.05
        eps: f64 = 1e-12
        for t in prange(0, n):
            h: f64 = means[t, 3]
            p: f64 = std_pos * h
            r0: f64 = p * p
            r1: f64 = r0
            r2: f64 = 0.01
            r3: f64 = r0
            cf: f64 = confs[t]
            if cf >= 0.0:
                sc: f64 = 1.0 - cf
                if sc < 0.05:
                    sc = 0.05
                r0 = r0 * sc
                r1 = r1 * sc
                r2 = r2 * sc
                r3 = r3 * sc

            s_mat: LocalArray[f64, 16] = local_array(f64, 16)
            l_mat: LocalArray[f64, 16] = local_array(f64, 16)
            for i in range(0, 4):
                for j in range(0, 4):
                    s_mat[i * 4 + j] = covs[t, i * 8 + j]
                    l_mat[i * 4 + j] = 0.0
            s_mat[0] = s_mat[0] + r0
            s_mat[5] = s_mat[5] + r1
            s_mat[10] = s_mat[10] + r2
            s_mat[15] = s_mat[15] + r3

            # 4x4 Cholesky S = L * L^T
            spd_ok: i64 = 1
            for i in range(0, 4):
                for j in range(0, i + 1):
                    acc: f64 = s_mat[i * 4 + j]
                    for k in range(0, j):
                        acc = acc - l_mat[i * 4 + k] * l_mat[j * 4 + k]
                    if i == j:
                        if acc > 1e-12:
                            l_mat[i * 4 + j] = sqrt(acc)
                        else:
                            spd_ok = 0
                            l_mat[i * 4 + j] = 1.0
                    else:
                        diag_j: f64 = l_mat[j * 4 + j]
                        if diag_j > 1e-12:
                            l_mat[i * 4 + j] = acc / diag_j
                        else:
                            spd_ok = 0

            if spd_ok == 1:
                # Solve S * K^T = P[:, :4]^T for each of the 8 state rows -> K[row, col]
                k_mat: LocalArray[f64, 32] = local_array(f64, 32)
                y_vec: LocalArray[f64, 4] = local_array(f64, 4)
                x_vec: LocalArray[f64, 4] = local_array(f64, 4)
                for row in range(0, 8):
                    for i in range(0, 4):
                        acc_f: f64 = covs[t, row * 8 + i]
                        for k in range(0, i):
                            acc_f = acc_f - l_mat[i * 4 + k] * y_vec[k]
                        d_i: f64 = l_mat[i * 4 + i]
                        if d_i > 1e-12:
                            y_vec[i] = acc_f / d_i
                        else:
                            y_vec[i] = 0.0
                    for bi in range(0, 4):
                        ri: i64 = 3 - bi
                        acc_b: f64 = y_vec[ri]
                        for k in range(ri + 1, 4):
                            acc_b = acc_b - l_mat[k * 4 + ri] * x_vec[k]
                        d_i2: f64 = l_mat[ri * 4 + ri]
                        if d_i2 > 1e-12:
                            x_vec[ri] = acc_b / d_i2
                        else:
                            x_vec[ri] = 0.0
                    for j in range(0, 4):
                        k_mat[row * 4 + j] = x_vec[j]

                innov0: f64 = meas[t, 0] - means[t, 0]
                innov1: f64 = meas[t, 1] - means[t, 1]
                innov2: f64 = meas[t, 2] - means[t, 2]
                innov3: f64 = meas[t, 3] - means[t, 3]
                for row in range(0, 8):
                    means[t, row] = (
                        means[t, row]
                        + k_mat[row * 4 + 0] * innov0
                        + k_mat[row * 4 + 1] * innov1
                        + k_mat[row * 4 + 2] * innov2
                        + k_mat[row * 4 + 3] * innov3
                    )

                new_p: LocalArray[f64, 64] = local_array(f64, 64)
                for r in range(0, 8):
                    p0: f64 = covs[t, r * 8 + 0]
                    p1: f64 = covs[t, r * 8 + 1]
                    p2: f64 = covs[t, r * 8 + 2]
                    p3: f64 = covs[t, r * 8 + 3]
                    for c in range(0, 8):
                        upd: f64 = (
                            p0 * k_mat[c * 4 + 0]
                            + p1 * k_mat[c * 4 + 1]
                            + p2 * k_mat[c * 4 + 2]
                            + p3 * k_mat[c * 4 + 3]
                        )
                        new_p[r * 8 + c] = covs[t, r * 8 + c] - upd
                for r in range(0, 8):
                    for c in range(0, 8):
                        covs[t, r * 8 + c] = 0.5 * (new_p[r * 8 + c] + new_p[c * 8 + r])
        return n

    return stdlib_kalman_xyah_update_f64


def kalman_xyah_predict_f64(means: Any, covs: Any, inplace: bool = False) -> PyTuple[Any, Any]:
    """Batched KalmanFilterXYAH predict matching Ultralytics `KalmanFilterXYAH.multi_predict`."""
    if np is None:
        raise ImportError("kalman_xyah_predict_f64 requires numpy")
    m_in = np.asarray(means, dtype=np.float64)
    c_in = np.asarray(covs, dtype=np.float64)
    single = m_in.ndim == 1
    if single:
        m2 = np.ascontiguousarray(m_in.reshape(1, 8), dtype=np.float64).copy()
        c2 = np.ascontiguousarray(c_in.reshape(1, 64), dtype=np.float64).copy()
    else:
        if m_in.ndim != 2 or m_in.shape[1] != 8:
            raise ValueError(f"Expected means shape (N, 8), got {m_in.shape}")
        n = int(m_in.shape[0])
        if c_in.shape not in ((n, 8, 8), (n, 64)):
            raise ValueError(f"Expected covs shape ({n}, 8, 8) or ({n}, 64), got {c_in.shape}")
        if n == 0:
            return m_in.copy(), c_in.copy()
        m2 = m_in if (inplace and m_in.flags.c_contiguous and m_in.flags.writeable) else np.ascontiguousarray(m_in, dtype=np.float64).copy()
        c_flat = c_in.reshape(n, 64)
        c2 = c_flat if (inplace and c_flat.flags.c_contiguous and c_flat.flags.writeable) else np.ascontiguousarray(c_flat, dtype=np.float64).copy()
    get_kalman_xyah_predict_f64()(m2, c2)
    if single:
        return m2[0], c2[0].reshape(8, 8)
    return m2, c2.reshape(-1, 8, 8)


def kalman_xyah_update_f64(
    means: Any,
    covs: Any,
    measurements: Any,
    confidences: Any = None,
    inplace: bool = False,
) -> PyTuple[Any, Any]:
    """Batched KalmanFilterXYAH update via verified inline 4x4 Cholesky (zero BLAS/Accelerate)."""
    if np is None:
        raise ImportError("kalman_xyah_update_f64 requires numpy")
    m_in = np.asarray(means, dtype=np.float64)
    c_in = np.asarray(covs, dtype=np.float64)
    z_in = np.asarray(measurements, dtype=np.float64)
    single = m_in.ndim == 1
    if single:
        m2 = np.ascontiguousarray(m_in.reshape(1, 8), dtype=np.float64).copy()
        c2 = np.ascontiguousarray(c_in.reshape(1, 64), dtype=np.float64).copy()
        z2 = np.ascontiguousarray(z_in.reshape(1, 4), dtype=np.float64)
        n = 1
    else:
        if m_in.ndim != 2 or m_in.shape[1] != 8:
            raise ValueError(f"Expected means shape (N, 8), got {m_in.shape}")
        n = int(m_in.shape[0])
        if c_in.shape not in ((n, 8, 8), (n, 64)) or z_in.shape != (n, 4):
            raise ValueError(f"Shape mismatch: means={m_in.shape}, covs={c_in.shape}, meas={z_in.shape}")
        if n == 0:
            return m_in.copy(), c_in.copy()
        m2 = m_in if (inplace and m_in.flags.c_contiguous and m_in.flags.writeable) else np.ascontiguousarray(m_in, dtype=np.float64).copy()
        c_flat = c_in.reshape(n, 64)
        c2 = c_flat if (inplace and c_flat.flags.c_contiguous and c_flat.flags.writeable) else np.ascontiguousarray(c_flat, dtype=np.float64).copy()
        z2 = np.ascontiguousarray(z_in, dtype=np.float64)
    if confidences is None:
        cf = np.full(n, -1.0, dtype=np.float64)
    elif np.ndim(confidences) == 0:
        cf = np.full(n, float(confidences), dtype=np.float64)
    else:
        cf = np.ascontiguousarray(confidences, dtype=np.float64).ravel()
        if cf.shape[0] != n:
            raise ValueError(f"confidences length {cf.shape[0]} != {n}")
    get_kalman_xyah_update_f64()(m2, c2, z2, cf)
    if single:
        return m2[0], c2[0].reshape(8, 8)
    return m2, c2.reshape(-1, 8, 8)


@lru_cache(maxsize=1)
def get_binary_average_precision_u8() -> Any:
    """Verified one-pass binary average precision over `Slice[u8]` labels (`0`=neg, `1`=pos, `255`=missing)."""

    @verified
    def stdlib_binary_average_precision_u8(labels: Slice[u8], eps: f64) -> f64:
        requires(len(labels) >= 1)
        requires(eps >= 0.0 and eps <= 1.0)
        n: i64 = len(labels)
        pos_seen: i64 = 0
        valid_seen: i64 = 0
        prec_sum: f64 = 0.0
        for i in range(0, n):
            v: i64 = i64(labels[i])
            if v == 255:
                continue
            if v != 0 and v != 1:
                return -1.0
            valid_seen += 1
            if v == 1:
                pos_seen += 1
                if valid_seen > 0:
                    prec_sum += f64(pos_seen) / f64(valid_seen)
        if pos_seen <= 0:
            return 0.0
        denom: f64 = f64(pos_seen) + eps
        if denom <= 0.0:
            return 0.0
        ap: f64 = prec_sum / denom
        if ap > 1.0:
            return 1.0
        if ap < 0.0:
            return 0.0
        return ap

    return stdlib_binary_average_precision_u8


def binary_average_precision_u8(labels: Any, *, eps: float = 0.0) -> float:
    """One-pass verified binary average precision on compact byte labels (`0`, `1`, `255`=missing)."""
    eps_f = float(eps)
    if not (0.0 <= eps_f <= 1.0):
        raise ValueError(f"eps must be in [0.0, 1.0], got {eps_f}")
    if isinstance(labels, (bytes, bytearray, memoryview)):
        if len(labels) == 0:
            return 0.0
        buf = labels if isinstance(labels, (bytes, bytearray)) else bytes(labels)
    elif np is not None and isinstance(labels, np.ndarray) and labels.dtype == np.uint8 and labels.ndim == 1 and labels.flags.c_contiguous:
        if labels.shape[0] == 0:
            return 0.0
        buf = labels
    else:
        if len(labels) == 0:
            return 0.0
        raw = bytearray(len(labels))
        for idx, item in enumerate(labels):
            if item is None:
                raw[idx] = 255
            else:
                iv = int(item)
                if iv not in (0, 1, 255):
                    raise ValueError(f"Invalid label byte at index {idx}: {item!r} (expected 0, 1, 255, or None)")
                raw[idx] = iv
        buf = raw
    res = float(get_binary_average_precision_u8()(buf, eps_f))
    if res < 0.0:
        raise ValueError("binary_average_precision_u8: labels must contain only 0, 1, or 255 (missing)")
    return res


@lru_cache(maxsize=1)
def get_hamming_distance_matrix_u8() -> Any:
    """Verified parallel pairwise exact Hamming distance matrix (`N x N`, `i32`) over `(N, D)` `u8` rows."""

    @verified
    def stdlib_hamming_distance_matrix_u8(
        rows_u8: Slice2D[u8],
        out_dist: MutSlice2D[i32],
    ) -> i64:
        requires(rows(rows_u8) >= 1 and rows(rows_u8) <= 65536)
        requires(cols(rows_u8) >= 1 and cols(rows_u8) <= 65536)
        requires(rows(out_dist) == rows(rows_u8))
        requires(cols(out_dist) == rows(rows_u8))
        n: i64 = rows(rows_u8)
        d: i64 = cols(rows_u8)
        for i in prange(0, n):
            for j in range(0, n):
                if i == j:
                    out_dist[i, j] = i32(0)
                else:
                    d0: i64 = 0
                    d1: i64 = 0
                    d2: i64 = 0
                    d3: i64 = 0
                    k: i64 = 0
                    while k + 4 <= d:
                        d0 += (i64(rows_u8[i, k] ^ rows_u8[j, k]) + 255) >> 8
                        d1 += (i64(rows_u8[i, k + 1] ^ rows_u8[j, k + 1]) + 255) >> 8
                        d2 += (i64(rows_u8[i, k + 2] ^ rows_u8[j, k + 2]) + 255) >> 8
                        d3 += (i64(rows_u8[i, k + 3] ^ rows_u8[j, k + 3]) + 255) >> 8
                        k += 4
                    diff: i64 = d0 + d1 + d2 + d3
                    while k < d:
                        diff += (i64(rows_u8[i, k] ^ rows_u8[j, k]) + 255) >> 8
                        k += 1
                    out_dist[i, j] = i32(diff)
        return n

    return stdlib_hamming_distance_matrix_u8


def hamming_distance_matrix_u8(rows_u8: Any, out: Optional[Any] = None) -> Any:
    """Pairwise exact Hamming distance matrix `(N, N)` `int32` over `(N, D)` `uint8` rows."""
    if np is None:
        raise ImportError("hamming_distance_matrix_u8 requires numpy")
    arr = np.ascontiguousarray(rows_u8, dtype=np.uint8)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D uint8 array (N, D), got shape {arr.shape}")
    n, d = int(arr.shape[0]), int(arr.shape[1])
    if n == 0 or d == 0:
        return np.zeros((n, n), dtype=np.int32)
    if out is None:
        out_arr = np.empty((n, n), dtype=np.int32)
    else:
        if not (isinstance(out, np.ndarray) and out.dtype == np.int32 and out.shape == (n, n) and out.flags.c_contiguous and out.flags.writeable):
            raise ValueError(f"out must be writable C-contiguous int32 ({n}, {n})")
        out_arr = out
    get_hamming_distance_matrix_u8()(arr, out_arr)
    return out_arr


@lru_cache(maxsize=1)
def get_group_advantage_norm_f64() -> Any:
    """Verified segmented group-relative advantage normalization with exact uniform-group zeroing."""

    @verified
    def stdlib_group_advantage_norm_f64(
        rewards: Slice[f64],
        group_offsets: Slice[i64],
        eps: f64,
        out_adv: MutSlice[f64],
    ) -> i64:
        requires(len(rewards) >= 1)
        requires(len(out_adv) == len(rewards))
        requires(len(group_offsets) >= 2)
        requires(finite(rewards))
        requires(eps >= 1e-15 and eps <= 1.0)
        n: i64 = len(rewards)
        n_groups: i64 = len(group_offsets) - 1
        # Pre-validate all group offsets so the hot normalization loop can run under `prange`
        # with zero early exits while preserving shifted `r - r0` numerical stability.
        for gv in range(0, n_groups):
            sv: i64 = group_offsets[gv]
            ev: i64 = group_offsets[gv + 1]
            if sv < 0 or ev < sv or ev > n:
                return -1
        for g in prange(0, n_groups):
            s: i64 = group_offsets[g]
            e: i64 = group_offsets[g + 1]
            cnt: i64 = e - s
            if cnt <= 0 or s >= n:
                continue
            r0: f64 = rewards[s]
            rmin: f64 = r0
            rmax: f64 = r0
            dsum: f64 = 0.0
            for i in range(s, e):
                rv: f64 = rewards[i]
                dsum += rv - r0
                if rv < rmin:
                    rmin = rv
                if rv > rmax:
                    rmax = rv
            abs_max: f64 = abs(rmax)
            if abs(rmin) > abs_max:
                abs_max = abs(rmin)
            if (rmax - rmin) <= 1e-12 * (1.0 + abs_max):
                for i in range(s, e):
                    out_adv[i] = 0.0
            else:
                delta_mean: f64 = dsum / f64(cnt)
                mean: f64 = r0 + delta_mean
                vsum: f64 = 0.0
                for i in range(s, e):
                    d: f64 = (rewards[i] - r0) - delta_mean
                    vsum += d * d
                var: f64 = vsum / f64(cnt)
                std: f64 = 0.0
                if var > 0.0 and isfinite(var):
                    std = sqrt(var)
                denom: f64 = std + eps
                inv: f64 = 1.0 / denom
                for i in range(s, e):
                    out_adv[i] = (rewards[i] - mean) * inv
        return n_groups

    return stdlib_group_advantage_norm_f64


def group_advantage_norm_f64(
    rewards: Any,
    group_offsets: Any,
    *,
    eps: float = 1e-8,
    out: Optional[Any] = None,
) -> Any:
    """Segmented group-relative advantage normalization `(r - mean) / (std + eps)` with exact uniform-group zeroing.

    Elements outside every group are 0.0 in a new array and stay unchanged in `out`.
    """
    if np is None:
        raise ImportError("group_advantage_norm_f64 requires numpy")
    r = np.ascontiguousarray(rewards, dtype=np.float64).ravel()
    offs = np.ascontiguousarray(group_offsets, dtype=np.int64).ravel()
    n = int(r.shape[0])
    if offs.shape[0] < 2:
        raise ValueError("group_offsets must have at least 2 elements")
    if n == 0:
        return np.empty(0, dtype=np.float64)
    eps_f = float(eps)
    if not (1e-15 <= eps_f <= 1.0):
        raise ValueError(f"eps must be in [1e-15, 1.0], got {eps_f}")
    if out is None:
        out_arr = np.zeros(n, dtype=np.float64)
    else:
        if not (isinstance(out, np.ndarray) and out.dtype == np.float64 and out.shape == (n,) and out.flags.c_contiguous and out.flags.writeable):
            raise ValueError(f"out must be writable C-contiguous float64 ({n},)")
        out_arr = out
    rc = int(get_group_advantage_norm_f64()(r, offs, eps_f, out_arr))
    if rc == -2:
        raise ValueError("group_advantage_norm_f64: the spread of a group's rewards overflows f64")
    if rc < 0:
        raise ValueError("group_advantage_norm_f64: invalid group_offsets bounds")
    return out_arr


@lru_cache(maxsize=1)
def get_csr_scatter_f32() -> Any:
    """Return Z3-verified sparse CSR row scatter kernel (`f32`)."""
    from nytro import MutSlice, Slice, f32, i32, requires, verified

    @verified
    def stdlib_csr_scatter_f32(
        data: Slice[f32],
        indices: Slice[i32],
        out: MutSlice[f32],
        n_nnz: i32,
        n_out: i32,
    ):
        requires(n_nnz >= 0)
        requires(n_out >= 0)
        requires(len(data) >= n_nnz)
        requires(len(indices) >= n_nnz)
        requires(len(out) >= n_out)
        for i in range(n_out):
            out[i] = 0.0
        for j in range(n_nnz):
            idx: i32 = indices[j]
            if idx >= 0 and idx < n_out:
                out[idx] = data[j]

    return stdlib_csr_scatter_f32


@lru_cache(maxsize=1)
def get_csr_scatter_remapped_f32() -> Any:
    """Return Z3-verified sparse CSR row scatter kernel with index remap (`f32`)."""
    from nytro import MutSlice, Slice, f32, i32, requires, verified

    @verified
    def stdlib_csr_scatter_remapped_f32(
        data: Slice[f32],
        indices: Slice[i32],
        index_map: Slice[i32],
        out: MutSlice[f32],
        n_nnz: i32,
        n_out: i32,
    ):
        requires(n_nnz >= 0)
        requires(n_out >= 0)
        requires(len(data) >= n_nnz)
        requires(len(indices) >= n_nnz)
        requires(len(out) >= n_out)
        for i in range(n_out):
            out[i] = 0.0
        for j in range(n_nnz):
            idx: i32 = indices[j]
            if idx >= 0 and idx < len(index_map):
                dst: i32 = index_map[idx]
                if dst >= 0 and dst < n_out:
                    out[dst] = data[j]

    return stdlib_csr_scatter_remapped_f32


def _as_i32(x: Any, name: str) -> Any:
    """`x` as a flat `int32` array. Raises `ValueError` if a value would change."""
    arr = np.ascontiguousarray(x).ravel()
    if arr.dtype == np.int32:
        return arr
    narrow = arr.astype(np.int32)
    if not np.array_equal(narrow, arr):
        raise ValueError(f"{name} must hold int32 values")
    return narrow


def csr_scatter_f32(
    data: Any,
    indices: Any,
    n_out: int,
    *,
    index_map: Optional[Any] = None,
    out: Optional[Any] = None,
) -> Any:
    """Scatter a single sparse CSR row into a dense ``float32`` vector (with optional remap).

    Entries whose index, or remapped index, is outside `[0, n_out)` are dropped.
    """
    if np is None:
        raise ImportError("csr_scatter_f32 requires numpy")
    d32 = np.ascontiguousarray(data, dtype=np.float32).ravel()
    idx32 = _as_i32(indices, "indices")
    n_out_i = int(n_out)
    out_arr = np.empty(n_out_i, dtype=np.float32) if out is None else out
    if index_map is None:
        get_csr_scatter_f32()(d32, idx32, out_arr, int(d32.shape[0]), n_out_i)
    else:
        imap32 = _as_i32(index_map, "index_map")
        get_csr_scatter_remapped_f32()(d32, idx32, imap32, out_arr, int(d32.shape[0]), n_out_i)
    return out_arr


@lru_cache(maxsize=1)
def get_inv_freq_weights_f64() -> Any:
    """Return Z3-verified division-by-zero-free inverse-frequency weight kernel (`f64`)."""
    from nytro import MutSlice, Slice, f64, i32, i64, requires, verified

    @verified
    def stdlib_inv_freq_weights_f64(
        codes: Slice[i32],
        counts: Slice[i64],
        out: MutSlice[f64],
        n: i32,
        use_scaler: i32,
        scaler: f64,
    ):
        requires(n >= 0)
        requires(len(codes) >= n)
        requires(len(out) >= n)
        requires(len(counts) >= 1)
        requires(scaler >= 0.0 and scaler <= 1.7976931348623157e308)
        for i in range(n):
            c: i32 = codes[i]
            cnt: i64 = 1
            if c >= 0 and c < len(counts):
                cnt = counts[c]
            if cnt <= 0:
                cnt = 1
            cnt_f: f64 = float(cnt)
            if use_scaler != 0:
                denom: f64 = cnt_f + scaler
                if denom > 0.0:
                    out[i] = scaler / denom
                else:
                    out[i] = 0.0
            else:
                out[i] = 1.0 / cnt_f

    return stdlib_inv_freq_weights_f64


def inv_freq_weights_f64(
    codes: Any,
    counts: Any,
    *,
    scaler: Optional[float] = None,
    out: Optional[Any] = None,
) -> Any:
    """Compute per-element inverse-frequency weights from integer category codes."""
    if np is None:
        raise ImportError("inv_freq_weights_f64 requires numpy")
    c32 = _as_i32(codes, "codes")
    cnt64 = np.ascontiguousarray(counts, dtype=np.int64).ravel()
    n = int(c32.shape[0])
    out_arr = np.empty(n, dtype=np.float64) if out is None else out
    use_scaler = 1 if scaler is not None else 0
    s_val = float(scaler) if scaler is not None else 0.0
    if not 0.0 <= s_val < math.inf:
        raise ValueError(f"scaler must be finite and >= 0.0, got {s_val}")
    get_inv_freq_weights_f64()(c32, cnt64, out_arr, n, use_scaler, s_val)
    return out_arr


__all__ = [
    "get_finite_count_f64",
    "get_finite_count_f32",
    "get_quantile_sorted_f64",
    "get_quantile_sorted_nearest_rank_f64",
    "get_top_k_f32",
    "get_sort_f32",
    "get_sort_f64",
    "get_top_k_top_p_filter_f32",
    "get_adaptive_spec_budget_f64",
    "get_prefix_scan_i32",
    "get_scatter_min_i32",
    "get_bm25_score_csr_f64",
    "get_subset_sum_ways_i64",
    "get_jaccard_matrix_u64",
    "get_linear_sum_assignment_dense_f64",
    "get_linear_sum_assignment_f64",
    "get_kalman_xyah_predict_f64",
    "get_kalman_xyah_update_f64",
    "get_binary_average_precision_u8",
    "get_hamming_distance_matrix_u8",
    "get_group_advantage_norm_f64",
    "get_csr_scatter_f32",
    "get_csr_scatter_remapped_f32",
    "get_inv_freq_weights_f64",
    "all_finite_f64",
    "percentiles_f64",
    "top_k_f32",
    "sort_f32",
    "sort_f64",
    "top_k_top_p_filter_f32",
    "adaptive_spec_budget_f64",
    "prefix_scan_i32",
    "scatter_min_i32",
    "bm25_score_csr_f64",
    "subset_sum_ways_i64",
    "jaccard_matrix_u64",
    "linear_sum_assignment_f64",
    "kalman_xyah_predict_f64",
    "kalman_xyah_update_f64",
    "binary_average_precision_u8",
    "hamming_distance_matrix_u8",
    "group_advantage_norm_f64",
    "csr_scatter_f32",
    "inv_freq_weights_f64",
]
