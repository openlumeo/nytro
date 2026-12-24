"""Pre-verified ML kernels (`nytro.stdlib.ml`)."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

from nytro import MutSlice, Slice, ensures, exp, f64, finite, i64, requires, sqrt, tanh, verified


@lru_cache(maxsize=1)
def get_rmsnorm() -> Any:
    @verified
    def stdlib_rmsnorm(x: Slice[f64], w: Slice[f64], out: MutSlice[f64], eps: f64) -> f64:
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
            ss += x[i] * x[i]
        inv: f64 = 1.0 / sqrt(ss / f64(len(x)) + eps)
        for i in range(0, len(x)):
            out[i] = x[i] * inv * w[i]
        return inv

    return stdlib_rmsnorm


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
def get_softmax() -> Any:
    @verified
    def stdlib_softmax(x: Slice[f64], out: MutSlice[f64]) -> f64:
        requires(len(x) >= 1)
        requires(len(out) == len(x))
        requires(len(x) <= 10000000)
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
        inv: f64 = 1.0 / se
        for i in range(0, len(x)):
            out[i] = out[i] * inv
        return se

    return stdlib_softmax


def rmsnorm(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    xa = np.ascontiguousarray(x, dtype=np.float64)
    wa = np.ascontiguousarray(w, dtype=np.float64)
    out = np.empty_like(xa)
    get_rmsnorm()(xa, wa, out, float(eps))
    return out


def gelu(x: np.ndarray) -> np.ndarray:
    xa = np.ascontiguousarray(x, dtype=np.float64)
    out = np.empty_like(xa)
    get_gelu()(xa, out)
    return out


def softmax(x: np.ndarray) -> np.ndarray:
    xa = np.ascontiguousarray(x, dtype=np.float64)
    out = np.empty_like(xa)
    get_softmax()(xa, out)
    return out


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
    "get_gelu",
    "get_softmax",
    "rmsnorm",
    "gelu",
    "softmax",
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
