"""Pre-verified GPU Warp & Multi-Arch SIMD Reductions (`nytro.stdlib.reduce`).

Production verified reduction kernels targeting `vllm-omni` DiT Cache / Rescaled CFG
(`TeaCache`, `SeaCache`, `MagCache`, `StepCache`, `cfg_parallel`, `SLG`, `LTX-2`, `MAGI-2`)
and `sglang-omni` Whisper / Speculative Decode (`row_logsumexp_max_f32`):

  - `rel_l1_stats_f32` / `get_rel_l1_reduce_f32` — single-pass fused `sum(|cur - prev|)`
    and `sum(|prev|)` relative-L1 distance (`TeaCache` / `SeaCache`)
  - `cosine_l2_stats_f32` / `get_cosine_l2_reduce_f32` — single-pass fused
    `(dot(a, b), ||a||_2, ||b||_2, cosine)` (`MagCache` / `StepCache`)
  - `mean_var_f32` / `get_mean_var_reduce_f32` — single-pass fused `(mean, var, std)`
    (`SLG` / `LTX-2` / `MAGI-2`)
  - `row_logsumexp_max_f32` / `get_row_logsumexp_max_f32` — numerically stable per-row
    `max` + `log(sum(exp(x - max))) + max` (`Whisper` timestamp logit processor & softmax)
  - `cfg_combine_rescale_f32` / `get_cfg_combine_rescale_f32` — fused classifier-free
    guidance `uncond + gs * (cond - uncond)` + `std(cond) / std(cfg)` variance rescaling

All 5 kernels share identical frozen `PyVIR` SHA-256 proof hashes across:
  - `backend="c"` (AVX-512F / AVX2+FMA / ARM64 NEON multi-accumulator SIMD + `NYTRO_STRICT_FP`)
  - `backend="metal"` (Apple Silicon `simd_sum`/`simd_max` + `threadgroup` shared memory)
  - `backend="cuda"` (NVIDIA PTX 8.0 `shfl.sync.bfly.b32` + `.shared` + `atom.global.add.f32`)
"""

from __future__ import annotations

from array import array
from functools import lru_cache
import math
from typing import Any, Tuple as PyTuple

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

from nytro import (
    MutSlice,
    Slice,
    Slice2D,
    cols,
    ensures,
    exp,
    f32,
    finite,
    i64,
    log,
    prange,
    requires,
    rows,
    sqrt,
    verified,
)

__all__ = [
    "get_rel_l1_reduce_f32",
    "get_cosine_l2_reduce_f32",
    "get_mean_var_reduce_f32",
    "get_row_logsumexp_max_f32",
    "get_cfg_combine_rescale_f32",
    "rel_l1_stats_f32",
    "cosine_l2_stats_f32",
    "mean_var_f32",
    "row_logsumexp_max_f32",
    "cfg_combine_rescale_f32",
]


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


@lru_cache(maxsize=8)
def get_rel_l1_reduce_f32(backend: str = "c") -> Any:
    be = _normalize_backend(backend)

    @verified(backend=be)
    def rel_l1_reduce_f32(
        cur: Slice[f32],
        prev: Slice[f32],
        out_stats: MutSlice[f32],
    ) -> i64:
        requires(len(cur) >= 1)
        requires(len(prev) == len(cur))
        requires(len(out_stats) >= 2)
        requires(len(cur) <= 50000000)
        requires(finite(cur))
        requires(finite(prev))
        ensures(result >= 1)
        n: i64 = len(cur)
        s_diff: f32 = f32(0.0)
        s_prev: f32 = f32(0.0)
        for i in range(0, n):
            c: f32 = cur[i]
            p: f32 = prev[i]
            s_diff += abs(c - p)
            s_prev += abs(p)
        out_stats[0] = s_diff
        out_stats[1] = s_prev
        return n

    return rel_l1_reduce_f32


@lru_cache(maxsize=8)
def get_cosine_l2_reduce_f32(backend: str = "c") -> Any:
    be = _normalize_backend(backend)

    @verified(backend=be)
    def cosine_l2_reduce_f32(
        a: Slice[f32],
        b: Slice[f32],
        out_stats: MutSlice[f32],
    ) -> i64:
        requires(len(a) >= 1)
        requires(len(b) == len(a))
        requires(len(out_stats) >= 3)
        requires(len(a) <= 50000000)
        requires(finite(a))
        requires(finite(b))
        ensures(result >= 1)
        n: i64 = len(a)
        s_ab: f32 = f32(0.0)
        s_aa: f32 = f32(0.0)
        s_bb: f32 = f32(0.0)
        for i in range(0, n):
            av: f32 = a[i]
            bv: f32 = b[i]
            s_ab += av * bv
            s_aa += av * av
            s_bb += bv * bv
        out_stats[0] = s_ab
        out_stats[1] = s_aa
        out_stats[2] = s_bb
        return n

    return cosine_l2_reduce_f32


@lru_cache(maxsize=8)
def get_mean_var_reduce_f32(backend: str = "c") -> Any:
    be = _normalize_backend(backend)

    @verified(backend=be)
    def mean_var_reduce_f32(
        x: Slice[f32],
        out_stats: MutSlice[f32],
    ) -> i64:
        requires(len(x) >= 1)
        requires(len(out_stats) >= 2)
        requires(len(x) <= 50000000)
        requires(finite(x))
        ensures(result >= 1)
        n: i64 = len(x)
        s1: f32 = f32(0.0)
        s2: f32 = f32(0.0)
        for i in range(0, n):
            v: f32 = x[i]
            s1 += v
            s2 += v * v
        out_stats[0] = s1
        out_stats[1] = s2
        return n

    return mean_var_reduce_f32


@lru_cache(maxsize=8)
def get_row_logsumexp_max_f32(backend: str = "c") -> Any:
    be = _normalize_backend(backend)

    @verified(backend=be)
    def row_logsumexp_max_f32(
        x: Slice2D[f32],
        out_lse: MutSlice[f32],
        out_max: MutSlice[f32],
    ) -> i64:
        requires(rows(x) >= 1)
        requires(cols(x) >= 1)
        requires(len(out_lse) == rows(x))
        requires(len(out_max) == rows(x))
        requires(rows(x) <= 1000000)
        requires(cols(x) <= 1000000)
        requires(finite(x))
        ensures(result >= 1)
        r: i64 = rows(x)
        c: i64 = cols(x)
        for i in prange(0, r):
            mx: f32 = x[i, 0]
            for j in range(1, c):
                v: f32 = x[i, j]
                if v > mx:
                    mx = v
            se: f32 = f32(0.0)
            for j in range(0, c):
                se += exp(x[i, j] - mx)
            out_max[i] = mx
            if se > f32(0.0):
                out_lse[i] = mx + log(se)
        return r

    return row_logsumexp_max_f32


@lru_cache(maxsize=8)
def get_cfg_combine_rescale_f32(backend: str = "c") -> Any:
    be = _normalize_backend(backend)

    @verified(backend=be)
    def cfg_combine_rescale_f32(
        cond: Slice[f32],
        uncond: Slice[f32],
        guidance_scale: f32,
        rescale_factor: f32,
        out: MutSlice[f32],
    ) -> i64:
        requires(len(cond) >= 1)
        requires(len(uncond) == len(cond))
        requires(len(out) == len(cond))
        requires(len(cond) <= 50000000)
        requires(finite(cond))
        requires(finite(uncond))
        requires(finite(guidance_scale))
        requires(finite(rescale_factor))
        requires(rescale_factor >= 0.0)
        requires(rescale_factor <= 1.0)
        ensures(result >= 1)
        n: i64 = len(cond)
        sum_c: f32 = f32(0.0)
        sum_c2: f32 = f32(0.0)
        sum_g: f32 = f32(0.0)
        sum_g2: f32 = f32(0.0)
        for i in range(0, n):
            c: f32 = cond[i]
            u: f32 = uncond[i]
            g: f32 = u + guidance_scale * (c - u)
            sum_c += c
            sum_c2 += c * c
            sum_g += g
            sum_g2 += g * g
        inv_n: f32 = f32(1.0) / f32(n)
        mc: f32 = sum_c * inv_n
        var_c: f32 = sum_c2 * inv_n - mc * mc
        std_c: f32 = f32(0.0)
        if var_c > f32(0.0):
            std_c = sqrt(var_c)
        mg: f32 = sum_g * inv_n
        var_g: f32 = sum_g2 * inv_n - mg * mg
        std_g: f32 = f32(0.0)
        if var_g > f32(0.0):
            std_g = sqrt(var_g)
        ratio: f32 = f32(1.0)
        if std_g > f32(1e-6):
            ratio = std_c / std_g
        blend: f32 = rescale_factor * ratio + (f32(1.0) - rescale_factor)
        for i in prange(0, n):
            cv: f32 = cond[i]
            uv: f32 = uncond[i]
            out[i] = (uv + guidance_scale * (cv - uv)) * blend
        return n

    return cfg_combine_rescale_f32


def _as_contig_f32_1d(arr: Any) -> Any:
    if np is not None:
        if (
            isinstance(arr, np.ndarray)
            and arr.dtype == np.float32
            and arr.ndim == 1
            and arr.flags.c_contiguous
        ):
            return arr
        return np.ascontiguousarray(arr, dtype=np.float32).ravel()
    return array("f", (float(v) for v in arr))


def rel_l1_stats_f32(
    cur: Any,
    prev: Any,
    *,
    backend: str = "c",
) -> PyTuple[float, float, float]:
    """Compute `(sum_abs_diff, sum_abs_prev, rel_l1)` in a single verified pass."""
    fn = get_rel_l1_reduce_f32(backend)
    ca = _as_contig_f32_1d(cur)
    pa = _as_contig_f32_1d(prev)
    if len(ca) == 0 or len(ca) != len(pa):
        raise ValueError(
            f"rel_l1_stats_f32 requires non-empty equal-length inputs, got {len(ca)} and {len(pa)}"
        )
    if np is not None:
        stats = np.zeros(2, dtype=np.float32)
    else:
        stats = array("f", [0.0, 0.0])
    fn(ca, pa, stats)
    s_diff = float(stats[0])
    s_prev = float(stats[1])
    rel_l1 = (s_diff / s_prev) if s_prev > 0.0 else 0.0
    return s_diff, s_prev, rel_l1


def cosine_l2_stats_f32(
    a: Any,
    b: Any,
    *,
    backend: str = "c",
) -> PyTuple[float, float, float, float]:
    """Compute `(dot, norm_a, norm_b, cosine)` in a single verified pass."""
    fn = get_cosine_l2_reduce_f32(backend)
    aa = _as_contig_f32_1d(a)
    ba = _as_contig_f32_1d(b)
    if len(aa) == 0 or len(aa) != len(ba):
        raise ValueError(
            f"cosine_l2_stats_f32 requires non-empty equal-length inputs, got {len(aa)} and {len(ba)}"
        )
    if np is not None:
        stats = np.zeros(3, dtype=np.float32)
    else:
        stats = array("f", [0.0, 0.0, 0.0])
    fn(aa, ba, stats)
    dot_ab = float(stats[0])
    norm_a = math.sqrt(max(0.0, float(stats[1])))
    norm_b = math.sqrt(max(0.0, float(stats[2])))
    denom = norm_a * norm_b
    cosine = (dot_ab / denom) if denom > 0.0 else 0.0
    return dot_ab, norm_a, norm_b, cosine


def mean_var_f32(
    x: Any,
    *,
    backend: str = "c",
) -> PyTuple[float, float, float]:
    """Compute `(mean, var, std)` in a single verified pass."""
    fn = get_mean_var_reduce_f32(backend)
    xa = _as_contig_f32_1d(x)
    n = len(xa)
    if n == 0:
        raise ValueError("mean_var_f32 requires a non-empty input")
    if np is not None:
        stats = np.zeros(2, dtype=np.float32)
    else:
        stats = array("f", [0.0, 0.0])
    fn(xa, stats)
    mean = float(stats[0]) / float(n)
    if n == 1:
        return mean, 0.0, 0.0
    var = max(0.0, float(stats[1]) / float(n) - mean * mean)
    std = math.sqrt(var)
    return mean, var, std


def row_logsumexp_max_f32(
    x_2d: Any,
    *,
    backend: str = "c",
) -> PyTuple[Any, Any]:
    """Compute per-row `(lse, row_max)` over a 2D `f32` matrix."""
    fn = get_row_logsumexp_max_f32(backend)
    if np is not None:
        if (
            isinstance(x_2d, np.ndarray)
            and x_2d.dtype == np.float32
            and x_2d.ndim == 2
            and x_2d.flags.c_contiguous
        ):
            xa = x_2d
        else:
            xa = np.ascontiguousarray(x_2d, dtype=np.float32)
        if xa.ndim != 2 or xa.shape[0] == 0 or xa.shape[1] == 0:
            raise ValueError(f"row_logsumexp_max_f32 expects a non-empty 2D array, got shape {xa.shape}")
        out_lse = np.empty(xa.shape[0], dtype=np.float32)
        out_max = np.empty(xa.shape[0], dtype=np.float32)
        fn(xa, out_lse, out_max)
        return out_lse, out_max
    raise ImportError("row_logsumexp_max_f32 requires NumPy for 2D Slice2D buffers")


def cfg_combine_rescale_f32(
    cond: Any,
    uncond: Any,
    guidance_scale: float,
    rescale_factor: float = 0.7,
    *,
    backend: str = "c",
) -> Any:
    """Compute fused rescaled CFG `out = (uncond + gs * (cond - uncond)) * blend`."""
    fn = get_cfg_combine_rescale_f32(backend)
    gs = float(guidance_scale)
    rf = float(rescale_factor)
    if not math.isfinite(gs) or not math.isfinite(rf) or rf < 0.0 or rf > 1.0:
        raise ValueError(
            f"cfg_combine_rescale_f32 requires finite guidance_scale and 0 <= rescale_factor <= 1, got gs={gs}, rf={rf}"
        )
    if np is not None:
        orig_shape = cond.shape if isinstance(cond, np.ndarray) else None
        ca = _as_contig_f32_1d(cond)
        ua = _as_contig_f32_1d(uncond)
        if ca.size == 0 or ca.size != ua.size:
            raise ValueError(
                f"cfg_combine_rescale_f32 requires non-empty equal-length inputs, got {ca.size} and {ua.size}"
            )
        out = np.empty_like(ca)
        fn(ca, ua, gs, rf, out)
        if orig_shape is not None and len(orig_shape) > 1:
            return out.reshape(orig_shape)
        return out
    ca_py = _as_contig_f32_1d(cond)
    ua_py = _as_contig_f32_1d(uncond)
    if len(ca_py) == 0 or len(ca_py) != len(ua_py):
        raise ValueError(
            f"cfg_combine_rescale_f32 requires non-empty equal-length inputs, got {len(ca_py)} and {len(ua_py)}"
        )
    out_py = array("f", [0.0]) * len(ca_py)
    fn(ca_py, ua_py, gs, rf, out_py)
    return list(out_py)
