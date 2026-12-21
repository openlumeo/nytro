"""Pre-verified Columnar / Arrow Data kernels (`pyrattle.stdlib.data`)."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Tuple as PyTuple

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

from pyrattle import MutSlice, Slice, Tuple, ensures, f64, finite, i64, requires, sqrt, u8, verified
from pyrattle.arrow_udf import ArrowColumn, verified_udf


@lru_cache(maxsize=1)
def get_nullable_sum_count() -> Any:
    @verified
    def stdlib_nullable_sum_count(vals: Slice[f64], valid: Slice[u8]) -> Tuple[f64, i64]:
        requires(len(vals) >= 1)
        requires(len(valid) == len(vals))
        requires(len(vals) <= 100000000)
        requires(finite(vals))
        total: f64 = 0.0
        cnt: i64 = 0
        for i in range(0, len(vals)):
            if valid[i] != 0:
                total += vals[i]
                cnt += 1
        return total, cnt

    return stdlib_nullable_sum_count


@lru_cache(maxsize=1)
def get_nullable_zscore() -> Any:
    @verified
    def stdlib_nullable_zscore(vals: Slice[f64], valid: Slice[u8], out: MutSlice[f64], eps: f64) -> i64:
        requires(len(vals) >= 1)
        requires(len(valid) == len(vals))
        requires(len(out) == len(vals))
        requires(len(vals) <= 100000000)
        requires(finite(vals))
        requires(finite(eps))
        requires(eps > 0.0)
        ensures(result >= 0)
        total: f64 = 0.0
        cnt: i64 = 0
        for i in range(0, len(vals)):
            if valid[i] != 0:
                total += vals[i]
                cnt += 1
        mean: f64 = 0.0
        if cnt > 0:
            mean = total / f64(cnt)
        ss: f64 = 0.0
        for i in range(0, len(vals)):
            if valid[i] != 0:
                d: f64 = vals[i] - mean
                ss += d * d
        var: f64 = 0.0
        if cnt > 0:
            var = ss / f64(cnt)
        inv_std: f64 = 1.0 / sqrt(var + eps)
        for i in range(0, len(vals)):
            if valid[i] != 0:
                out[i] = (vals[i] - mean) * inv_std
            else:
                out[i] = 0.0
        return cnt

    return stdlib_nullable_zscore


def nullable_sum_count(col: Any) -> PyTuple[float, int]:
    udf = verified_udf(get_nullable_sum_count(), mode="aggregate")
    return udf(col)


def nullable_zscore(col: Any, eps: float = 1e-9) -> Any:
    udf = verified_udf(get_nullable_zscore(), mode="map", out_dtype=np.float64)
    return udf(col, float(eps))


__all__ = [
    "ArrowColumn",
    "get_nullable_sum_count",
    "get_nullable_zscore",
    "nullable_sum_count",
    "nullable_zscore",
]
