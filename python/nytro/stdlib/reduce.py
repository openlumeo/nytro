"""Pre-verified GPU Warp & Multi-Arch SIMD Reductions (`nytro.stdlib.reduce`).

Production verified reduction kernels targeting `vllm-omni` DiT Cache / Rescaled CFG
and `sglang-omni` Whisper / Speculative Decode:

  - `rel_l1_stats_f32` / `rel_l1_stats_bf16` / `rel_l1_stats_f16` — deterministic
    2-pass fused `sum(|cur - prev|)` and `sum(|prev|)` relative-L1 distance (`f32`
    accumulation on `f32`/`bf16`/`f16`, zero `atom.global.add.f32`)
  - `cosine_l2_stats_f32` — deterministic 2-pass fused `(dot(a, b), ||a||_2, ||b||_2, cosine)`
  - `mean_var_f32` — deterministic 2-pass fused `(mean, var, std)`
  - `row_logsumexp_max_f32` — numerically stable per-row `max` + `log(sum(exp(x - max))) + max`
  - `cfg_combine_rescale_f32` — deterministic 1D fused CFG + variance rescaling
  - `cfg_combine_rescale_2d_f32` / `cfg_combine_rescale_2d_bf16` — batched `[B, S]`
    per-row fused CFG + numerically stable two-pass shifted variance with configurable
    `ddof` (`1` matching PyTorch `.std()` default, or `0` matching population `std`)
  - `tp_fixed_order_sum_rmsnorm_f32` — sum tensor-parallel rank partials in rank order `0..tp-1`,
    then RMSNorm, with output bits independent of batch size and rank arrival order

All wrappers accept **both NumPy arrays and live CUDA `torch.Tensor`s** directly
(zero-copy `__dlpack__`, automatic `torch.cuda.current_stream()` sync, optional
`out=` and `return_tensors=True` for CUDA Graph capture).
"""

from __future__ import annotations

from array import array
from functools import lru_cache
import math
from typing import Any, Optional, Sequence, Tuple as PyTuple

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

try:
    import torch as _torch  # type: ignore
except ImportError:
    _torch = None  # type: ignore[assignment]

import nytro as _nytro
from nytro import (
    MutSlice,
    MutSlice2D,
    Slice,
    Slice2D,
    Slice3D,
    batch_invariant,
    bf16,
    cols,
    dim0,
    dim1,
    dim2,
    ensures,
    exp,
    f16,
    f32,
    f64,
    finite,
    i32,
    i64,
    isfinite,
    log,
    prange,
    requires,
    rows,
    sqrt,
    verified,
)

__all__ = [
    "get_rel_l1_reduce_f32",
    "get_rel_l1_reduce_bf16",
    "get_rel_l1_reduce_f16",
    "get_cosine_l2_reduce_f32",
    "get_mean_var_reduce_f32",
    "get_row_logsumexp_max_f32",
    "get_cfg_combine_rescale_f32",
    "get_cfg_combine_rescale_2d_f32",
    "get_cfg_combine_rescale_2d_bf16",
    "rel_l1_stats_f32",
    "rel_l1_stats_bf16",
    "rel_l1_stats_f16",
    "cosine_l2_stats_f32",
    "mean_var_f32",
    "row_logsumexp_max_f32",
    "cfg_combine_rescale_f32",
    "cfg_combine_rescale_2d_f32",
    "cfg_combine_rescale_2d_bf16",
    "get_l2_norm_scaled_f64",
    "get_cosine_similarity_scaled_f64",
    "l2_norm_scaled_f64",
    "cosine_similarity_scaled_f64",
    "get_tp_fixed_order_sum_rmsnorm_f32",
    "tp_fixed_order_sum_rmsnorm_f32",
]


def _normalize_backend(backend: str, is_cuda: bool = False) -> str:
    be = (backend or "c").strip().lower()
    if be == "auto":
        return "cuda" if is_cuda else "c"
    if be in ("c", "c11", "cpu"):
        return "c"
    if be in ("metal", "gpu", "mps"):
        return "metal"
    if be in ("cuda", "ptx", "nvptx"):
        return "cuda"
    if be in ("rust", "rs"):
        return "rust"
    raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'c', 'metal', 'cuda', or 'rust'")


def _is_torch_tensor(x: Any) -> bool:
    return hasattr(x, "__dlpack__") and hasattr(x, "is_cuda") and hasattr(x, "dtype") and hasattr(x, "shape")


_GET_RAW_CUDA_STREAM = getattr(getattr(_torch, "_C", None), "_cuda_getCurrentRawStream", None)


def _sync_if_cuda(fn: Any, *tensors: Any) -> None:
    for t in tensors:
        if getattr(t, "is_cuda", False):
            if _GET_RAW_CUDA_STREAM is not None:
                idx = t.device.index
                _nytro.cuda_set_stream(fn, int(_GET_RAW_CUDA_STREAM(0 if idx is None else idx)))
            elif _torch is not None:
                _nytro.cuda_set_stream(fn, int(_torch.cuda.current_stream(t.device).cuda_stream))
            return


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
        requires(len(cur) <= 2000000000)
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
def get_rel_l1_reduce_bf16(backend: str = "c") -> Any:
    be = _normalize_backend(backend)

    @verified(backend=be)
    def rel_l1_reduce_bf16(
        cur: Slice[bf16],
        prev: Slice[bf16],
        out_stats: MutSlice[f32],
    ) -> i64:
        requires(len(cur) >= 1)
        requires(len(prev) == len(cur))
        requires(len(out_stats) >= 2)
        requires(len(cur) <= 2000000000)
        ensures(result >= 1)
        n: i64 = len(cur)
        s_diff: f32 = f32(0.0)
        s_prev: f32 = f32(0.0)
        for i in range(0, n):
            c: f32 = f32(cur[i])
            p: f32 = f32(prev[i])
            s_diff += abs(c - p)
            s_prev += abs(p)
        out_stats[0] = s_diff
        out_stats[1] = s_prev
        return n

    return rel_l1_reduce_bf16


@lru_cache(maxsize=8)
def get_rel_l1_reduce_f16(backend: str = "c") -> Any:
    be = _normalize_backend(backend)

    @verified(backend=be)
    def rel_l1_reduce_f16(
        cur: Slice[f16],
        prev: Slice[f16],
        out_stats: MutSlice[f32],
    ) -> i64:
        requires(len(cur) >= 1)
        requires(len(prev) == len(cur))
        requires(len(out_stats) >= 2)
        requires(len(cur) <= 2000000000)
        ensures(result >= 1)
        n: i64 = len(cur)
        s_diff: f32 = f32(0.0)
        s_prev: f32 = f32(0.0)
        for i in range(0, n):
            c: f32 = f32(cur[i])
            p: f32 = f32(prev[i])
            s_diff += abs(c - p)
            s_prev += abs(p)
        out_stats[0] = s_diff
        out_stats[1] = s_prev
        return n

    return rel_l1_reduce_f16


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
        requires(len(a) <= 2000000000)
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
        requires(len(x) <= 2000000000)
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
        requires(len(cond) <= 2000000000)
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


@lru_cache(maxsize=8)
def get_cfg_combine_rescale_2d_f32(backend: str = "c") -> Any:
    """Batched 2D `[B, S]` rescaled CFG with two-pass shifted variance & `ddof` (`0` or `1`)."""
    be = _normalize_backend(backend)

    @verified(backend=be)
    def cfg_combine_rescale_2d_f32(
        cond: Slice2D[f32],
        uncond: Slice2D[f32],
        guidance_scale: f32,
        rescale_factor: f32,
        ddof: i64,
        eps: f32,
        out: MutSlice2D[f32],
    ) -> i64:
        requires(rows(cond) >= 1)
        requires(cols(cond) >= 2)
        requires(rows(uncond) == rows(cond))
        requires(cols(uncond) == cols(cond))
        requires(rows(out) == rows(cond))
        requires(cols(out) == cols(cond))
        requires(ddof >= 0)
        requires(ddof <= 1)
        requires(eps > 0.0)
        requires(rescale_factor >= 0.0)
        requires(rescale_factor <= 1.0)
        ensures(result >= 1)
        b_dim: i64 = rows(cond)
        s_dim: i64 = cols(cond)
        denom_var: f32 = f32(s_dim - ddof)
        inv_s: f32 = f32(1.0) / f32(s_dim)
        inv_v: f32 = f32(1.0) / denom_var
        for b in prange(0, b_dim):
            sum_c: f32 = f32(0.0)
            sum_g: f32 = f32(0.0)
            for j in range(0, s_dim):
                c: f32 = cond[b, j]
                u: f32 = uncond[b, j]
                g: f32 = u + guidance_scale * (c - u)
                sum_c += c
                sum_g += g
            mc: f32 = sum_c * inv_s
            mg: f32 = sum_g * inv_s
            ss_c: f32 = f32(0.0)
            ss_g: f32 = f32(0.0)
            for j in range(0, s_dim):
                c2: f32 = cond[b, j]
                u2: f32 = uncond[b, j]
                g2: f32 = u2 + guidance_scale * (c2 - u2)
                dc: f32 = c2 - mc
                dg: f32 = g2 - mg
                ss_c += dc * dc
                ss_g += dg * dg
            vc: f32 = ss_c * inv_v
            vg: f32 = ss_g * inv_v
            std_c: f32 = f32(0.0)
            if vc > f32(0.0):
                std_c = sqrt(vc)
            std_g: f32 = f32(0.0)
            if vg > f32(0.0):
                std_g = sqrt(vg)
            ratio: f32 = f32(1.0)
            if std_g > eps and std_g > f32(0.0):
                ratio = std_c / std_g
            blend: f32 = rescale_factor * ratio + (f32(1.0) - rescale_factor)
            for j in range(0, s_dim):
                cv: f32 = cond[b, j]
                uv: f32 = uncond[b, j]
                out[b, j] = (uv + guidance_scale * (cv - uv)) * blend
        return b_dim

    return cfg_combine_rescale_2d_f32


@lru_cache(maxsize=8)
def get_cfg_combine_rescale_2d_bf16(backend: str = "c") -> Any:
    """Batched 2D `[B, S]` `bf16` rescaled CFG with `f32` two-pass shifted variance & `ddof` (`0` or `1`)."""
    be = _normalize_backend(backend)

    @verified(backend=be)
    def cfg_combine_rescale_2d_bf16(
        cond: Slice2D[bf16],
        uncond: Slice2D[bf16],
        guidance_scale: f32,
        rescale_factor: f32,
        ddof: i64,
        eps: f32,
        out: MutSlice2D[bf16],
    ) -> i64:
        requires(rows(cond) >= 1)
        requires(cols(cond) >= 2)
        requires(rows(uncond) == rows(cond))
        requires(cols(uncond) == cols(cond))
        requires(rows(out) == rows(cond))
        requires(cols(out) == cols(cond))
        requires(ddof >= 0)
        requires(ddof <= 1)
        requires(eps > 0.0)
        requires(rescale_factor >= 0.0)
        requires(rescale_factor <= 1.0)
        ensures(result >= 1)
        b_dim: i64 = rows(cond)
        s_dim: i64 = cols(cond)
        denom_var: f32 = f32(s_dim - ddof)
        inv_s: f32 = f32(1.0) / f32(s_dim)
        inv_v: f32 = f32(1.0) / denom_var
        for b in prange(0, b_dim):
            sum_c: f32 = f32(0.0)
            sum_g: f32 = f32(0.0)
            for j in range(0, s_dim):
                c: f32 = f32(cond[b, j])
                u: f32 = f32(uncond[b, j])
                g: f32 = u + guidance_scale * (c - u)
                sum_c += c
                sum_g += g
            mc: f32 = sum_c * inv_s
            mg: f32 = sum_g * inv_s
            ss_c: f32 = f32(0.0)
            ss_g: f32 = f32(0.0)
            for j in range(0, s_dim):
                c2: f32 = f32(cond[b, j])
                u2: f32 = f32(uncond[b, j])
                g2: f32 = u2 + guidance_scale * (c2 - u2)
                dc: f32 = c2 - mc
                dg: f32 = g2 - mg
                ss_c += dc * dc
                ss_g += dg * dg
            vc: f32 = ss_c * inv_v
            vg: f32 = ss_g * inv_v
            std_c: f32 = f32(0.0)
            if vc > f32(0.0):
                std_c = sqrt(vc)
            std_g: f32 = f32(0.0)
            if vg > f32(0.0):
                std_g = sqrt(vg)
            ratio: f32 = f32(1.0)
            if std_g > eps and std_g > f32(0.0):
                ratio = std_c / std_g
            blend: f32 = rescale_factor * ratio + (f32(1.0) - rescale_factor)
            for j in range(0, s_dim):
                cv: f32 = f32(cond[b, j])
                uv: f32 = f32(uncond[b, j])
                out[b, j] = bf16((uv + guidance_scale * (cv - uv)) * blend)
        return b_dim

    return cfg_combine_rescale_2d_bf16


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
    backend: str = "auto",
    out_stats: Optional[Any] = None,
    return_tensors: bool = False,
) -> Any:
    """Compute `(sum_abs_diff, sum_abs_prev, rel_l1)` in a single deterministic pass.

    Supports both NumPy arrays and live CUDA `torch.Tensor`s (zero-copy `__dlpack__`).
    Pass `return_tensors=True` (and optional `out_stats`) to stay 100% stream-async
    with zero host sync (CUDA-Graph safe).
    """
    if _is_torch_tensor(cur) and getattr(cur, "is_cuda", False):
        import torch  # type: ignore

        ca = cur.detach().to(torch.float32).contiguous().reshape(-1)
        pa = prev.detach().to(device=ca.device, dtype=torch.float32).contiguous().reshape(-1)
        if int(ca.numel()) == 0 or int(ca.numel()) != int(pa.numel()):
            raise ValueError(
                f"rel_l1_stats_f32 requires non-empty equal-length inputs, got {int(ca.numel())} and {int(pa.numel())}"
            )
        fn = get_rel_l1_reduce_f32(_normalize_backend(backend, is_cuda=True))
        stats = torch.empty(2, dtype=torch.float32, device=ca.device) if out_stats is None else out_stats
        _sync_if_cuda(fn, ca, pa, stats)
        fn(ca, pa, stats)
        if return_tensors:
            return stats
        s_diff = float(stats[0].item())
        s_prev = float(stats[1].item())
        rel_l1 = (s_diff / s_prev) if s_prev > 0.0 else 0.0
        return s_diff, s_prev, rel_l1

    fn = get_rel_l1_reduce_f32(_normalize_backend(backend, is_cuda=False))
    ca = _as_contig_f32_1d(cur)
    pa = _as_contig_f32_1d(prev)
    if len(ca) == 0 or len(ca) != len(pa):
        raise ValueError(
            f"rel_l1_stats_f32 requires non-empty equal-length inputs, got {len(ca)} and {len(pa)}"
        )
    if out_stats is not None:
        stats = out_stats
    elif np is not None:
        stats = np.zeros(2, dtype=np.float32)
    else:
        stats = array("f", [0.0, 0.0])
    fn(ca, pa, stats)
    if return_tensors:
        return stats
    s_diff = float(stats[0])
    s_prev = float(stats[1])
    rel_l1 = (s_diff / s_prev) if s_prev > 0.0 else 0.0
    return s_diff, s_prev, rel_l1


def rel_l1_stats_bf16(
    cur: Any,
    prev: Any,
    *,
    backend: str = "auto",
    out_stats: Optional[Any] = None,
    return_tensors: bool = False,
) -> Any:
    """Native `bf16` relative-L1 reduction with `f32` accumulation (zero `f32` cast copy)."""
    if not _is_torch_tensor(cur):
        raise TypeError("rel_l1_stats_bf16 expects a torch.bfloat16 tensor (CPU or CUDA)")
    torch = _torch
    if torch is None:
        import torch  # type: ignore

    ca = (
        cur
        if (not cur.requires_grad and cur.dtype == torch.bfloat16 and cur.is_contiguous())
        else cur.detach().to(torch.bfloat16).contiguous()
    )
    pa = (
        prev
        if (
            not prev.requires_grad
            and prev.dtype == torch.bfloat16
            and prev.device == ca.device
            and prev.is_contiguous()
        )
        else prev.detach().to(device=ca.device, dtype=torch.bfloat16).contiguous()
    )
    if ca.ndim != 1:
        ca = ca.view(-1)
    if pa.ndim != 1:
        pa = pa.view(-1)
    if ca.numel() == 0 or ca.numel() != pa.numel():
        raise ValueError(f"rel_l1_stats_bf16 requires non-empty equal-length inputs, got {int(ca.numel())} and {int(pa.numel())}")
    fn = get_rel_l1_reduce_bf16(_normalize_backend(backend, is_cuda=bool(ca.is_cuda)))
    stats = torch.empty(2, dtype=torch.float32, device=ca.device) if out_stats is None else out_stats
    _sync_if_cuda(fn, ca, pa, stats)
    fn(ca, pa, stats)
    if return_tensors:
        return stats
    s_diff = float(stats[0].item())
    s_prev = float(stats[1].item())
    rel_l1 = (s_diff / s_prev) if s_prev > 0.0 else 0.0
    return s_diff, s_prev, rel_l1


def rel_l1_stats_f16(
    cur: Any,
    prev: Any,
    *,
    backend: str = "auto",
    out_stats: Optional[Any] = None,
    return_tensors: bool = False,
) -> Any:
    """Native `f16` relative-L1 reduction with `f32` accumulation (zero `f32` cast copy)."""
    if _is_torch_tensor(cur):
        import torch  # type: ignore

        ca = cur.detach().to(torch.float16).contiguous().reshape(-1)
        pa = prev.detach().to(device=ca.device, dtype=torch.float16).contiguous().reshape(-1)
        if int(ca.numel()) == 0 or int(ca.numel()) != int(pa.numel()):
            raise ValueError(f"rel_l1_stats_f16 requires non-empty equal-length inputs, got {int(ca.numel())} and {int(pa.numel())}")
        fn = get_rel_l1_reduce_f16(_normalize_backend(backend, is_cuda=bool(ca.is_cuda)))
        stats = torch.empty(2, dtype=torch.float32, device=ca.device) if out_stats is None else out_stats
        _sync_if_cuda(fn, ca, pa, stats)
        fn(ca, pa, stats)
        if return_tensors:
            return stats
        s_diff = float(stats[0].item())
        s_prev = float(stats[1].item())
        rel_l1 = (s_diff / s_prev) if s_prev > 0.0 else 0.0
        return s_diff, s_prev, rel_l1

    if np is None:
        raise ImportError("rel_l1_stats_f16 requires torch or numpy")
    ca = np.ascontiguousarray(cur, dtype=np.float16).ravel()
    pa = np.ascontiguousarray(prev, dtype=np.float16).ravel()
    fn = get_rel_l1_reduce_f16(_normalize_backend(backend, is_cuda=False))
    stats = np.zeros(2, dtype=np.float32) if out_stats is None else out_stats
    fn(ca, pa, stats)
    if return_tensors:
        return stats
    s_diff = float(stats[0])
    s_prev = float(stats[1])
    rel_l1 = (s_diff / s_prev) if s_prev > 0.0 else 0.0
    return s_diff, s_prev, rel_l1


def _cosine(dot_ab: float, norm_a: float, norm_b: float) -> float:
    """Cosine in [-1, 1] despite rounding, 0.0 for a zero vector. NaN stays NaN."""
    denom = norm_a * norm_b
    return min(max(dot_ab / denom, -1.0), 1.0) if denom > 0.0 else 0.0


def cosine_l2_stats_f32(
    a: Any,
    b: Any,
    *,
    backend: str = "auto",
    out_stats: Optional[Any] = None,
    return_tensors: bool = False,
) -> Any:
    """Compute `(dot, norm_a, norm_b, cosine)` in a single deterministic pass."""
    if _is_torch_tensor(a) and getattr(a, "is_cuda", False):
        import torch  # type: ignore

        aa = a.detach().to(torch.float32).contiguous().reshape(-1)
        ba = b.detach().to(device=aa.device, dtype=torch.float32).contiguous().reshape(-1)
        if int(aa.numel()) == 0 or int(aa.numel()) != int(ba.numel()):
            raise ValueError(
                f"cosine_l2_stats_f32 requires non-empty equal-length inputs, got {int(aa.numel())} and {int(ba.numel())}"
            )
        fn = get_cosine_l2_reduce_f32(_normalize_backend(backend, is_cuda=True))
        stats = torch.empty(3, dtype=torch.float32, device=aa.device) if out_stats is None else out_stats
        _sync_if_cuda(fn, aa, ba, stats)
        fn(aa, ba, stats)
        if return_tensors:
            return stats
        dot_ab = float(stats[0].item())
        norm_a = math.sqrt(max(0.0, float(stats[1].item())))
        norm_b = math.sqrt(max(0.0, float(stats[2].item())))
        return dot_ab, norm_a, norm_b, _cosine(dot_ab, norm_a, norm_b)

    fn = get_cosine_l2_reduce_f32(_normalize_backend(backend, is_cuda=False))
    aa = _as_contig_f32_1d(a)
    ba = _as_contig_f32_1d(b)
    if len(aa) == 0 or len(aa) != len(ba):
        raise ValueError(
            f"cosine_l2_stats_f32 requires non-empty equal-length inputs, got {len(aa)} and {len(ba)}"
        )
    if out_stats is not None:
        stats = out_stats
    elif np is not None:
        stats = np.zeros(3, dtype=np.float32)
    else:
        stats = array("f", [0.0, 0.0, 0.0])
    fn(aa, ba, stats)
    if return_tensors:
        return stats
    dot_ab = float(stats[0])
    norm_a = math.sqrt(max(0.0, float(stats[1])))
    norm_b = math.sqrt(max(0.0, float(stats[2])))
    return dot_ab, norm_a, norm_b, _cosine(dot_ab, norm_a, norm_b)


def mean_var_f32(
    x: Any,
    *,
    backend: str = "auto",
    out_stats: Optional[Any] = None,
    return_tensors: bool = False,
) -> Any:
    """Compute `(mean, var, std)` in a single deterministic pass."""
    if _is_torch_tensor(x) and getattr(x, "is_cuda", False):
        import torch  # type: ignore

        xa = x.detach().to(torch.float32).contiguous().reshape(-1)
        n = int(xa.numel())
        if n == 0:
            raise ValueError("mean_var_f32 requires a non-empty input")
        fn = get_mean_var_reduce_f32(_normalize_backend(backend, is_cuda=True))
        stats = torch.empty(2, dtype=torch.float32, device=xa.device) if out_stats is None else out_stats
        _sync_if_cuda(fn, xa, stats)
        fn(xa, stats)
        if return_tensors:
            return stats
        mean = float(stats[0].item()) / float(n)
        if n == 1:
            return mean, 0.0, 0.0
        var = max(0.0, float(stats[1].item()) / float(n) - mean * mean)
        return mean, var, math.sqrt(var)

    fn = get_mean_var_reduce_f32(_normalize_backend(backend, is_cuda=False))
    xa = _as_contig_f32_1d(x)
    n = len(xa)
    if n == 0:
        raise ValueError("mean_var_f32 requires a non-empty input")
    if out_stats is not None:
        stats = out_stats
    elif np is not None:
        stats = np.zeros(2, dtype=np.float32)
    else:
        stats = array("f", [0.0, 0.0])
    fn(xa, stats)
    if return_tensors:
        return stats
    mean = float(stats[0]) / float(n)
    if n == 1:
        return mean, 0.0, 0.0
    var = max(0.0, float(stats[1]) / float(n) - mean * mean)
    std = math.sqrt(var)
    return mean, var, std


def row_logsumexp_max_f32(
    x_2d: Any,
    *,
    backend: str = "auto",
    out_lse: Optional[Any] = None,
    out_max: Optional[Any] = None,
) -> PyTuple[Any, Any]:
    """Compute per-row `(lse, row_max)` over a 2D `f32` matrix (NumPy or CUDA `torch.Tensor`)."""
    if _is_torch_tensor(x_2d) and getattr(x_2d, "is_cuda", False):
        import torch  # type: ignore

        xa = x_2d.detach().to(torch.float32).contiguous()
        if xa.ndim != 2 or int(xa.shape[0]) == 0 or int(xa.shape[1]) == 0:
            raise ValueError(f"row_logsumexp_max_f32 expects a non-empty 2D tensor, got shape {tuple(xa.shape)}")
        fn = get_row_logsumexp_max_f32(_normalize_backend(backend, is_cuda=True))
        lse = torch.empty((int(xa.shape[0]),), dtype=torch.float32, device=xa.device) if out_lse is None else out_lse
        mx = torch.empty((int(xa.shape[0]),), dtype=torch.float32, device=xa.device) if out_max is None else out_max
        _sync_if_cuda(fn, xa, lse, mx)
        fn(xa, lse, mx)
        return lse, mx

    fn = get_row_logsumexp_max_f32(_normalize_backend(backend, is_cuda=False))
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
        lse = np.empty(xa.shape[0], dtype=np.float32) if out_lse is None else out_lse
        mx = np.empty(xa.shape[0], dtype=np.float32) if out_max is None else out_max
        fn(xa, lse, mx)
        return lse, mx
    raise ImportError("row_logsumexp_max_f32 requires NumPy or PyTorch for 2D Slice2D buffers")


def cfg_combine_rescale_f32(
    cond: Any,
    uncond: Any,
    guidance_scale: float,
    rescale_factor: float = 0.7,
    *,
    backend: str = "auto",
    out: Optional[Any] = None,
) -> Any:
    """Compute fused deterministic 1D rescaled CFG `out = (uncond + gs * (cond - uncond)) * blend`."""
    gs = float(guidance_scale)
    rf = float(rescale_factor)
    if not math.isfinite(gs) or not math.isfinite(rf) or rf < 0.0 or rf > 1.0:
        raise ValueError(
            f"cfg_combine_rescale_f32 requires finite guidance_scale and 0 <= rescale_factor <= 1, got gs={gs}, rf={rf}"
        )
    if _is_torch_tensor(cond) and getattr(cond, "is_cuda", False):
        import torch  # type: ignore

        orig_shape = tuple(cond.shape)
        ca = cond.detach().to(torch.float32).contiguous().reshape(-1)
        ua = uncond.detach().to(device=ca.device, dtype=torch.float32).contiguous().reshape(-1)
        if int(ca.numel()) == 0 or int(ca.numel()) != int(ua.numel()):
            raise ValueError(
                f"cfg_combine_rescale_f32 requires non-empty equal-length inputs, got {int(ca.numel())} and {int(ua.numel())}"
            )
        fn = get_cfg_combine_rescale_f32(_normalize_backend(backend, is_cuda=True))
        dst = torch.empty_like(ca) if out is None else out.reshape(-1)
        _sync_if_cuda(fn, ca, ua, dst)
        fn(ca, ua, gs, rf, dst)
        return dst.reshape(orig_shape) if out is None else out

    fn = get_cfg_combine_rescale_f32(_normalize_backend(backend, is_cuda=False))
    if np is not None:
        orig_shape = cond.shape if isinstance(cond, np.ndarray) else None
        ca = _as_contig_f32_1d(cond)
        ua = _as_contig_f32_1d(uncond)
        if ca.size == 0 or ca.size != ua.size:
            raise ValueError(
                f"cfg_combine_rescale_f32 requires non-empty equal-length inputs, got {ca.size} and {ua.size}"
            )
        dst = np.empty_like(ca) if out is None else out.ravel()
        fn(ca, ua, gs, rf, dst)
        if out is not None:
            return out
        if orig_shape is not None and len(orig_shape) > 1:
            return dst.reshape(orig_shape)
        return dst
    ca_py = _as_contig_f32_1d(cond)
    ua_py = _as_contig_f32_1d(uncond)
    if len(ca_py) == 0 or len(ca_py) != len(ua_py):
        raise ValueError(
            f"cfg_combine_rescale_f32 requires non-empty equal-length inputs, got {len(ca_py)} and {len(ua_py)}"
        )
    out_py = array("f", [0.0]) * len(ca_py)
    fn(ca_py, ua_py, gs, rf, out_py)
    return list(out_py)


def cfg_combine_rescale_2d_f32(
    cond: Any,
    uncond: Any,
    guidance_scale: float,
    rescale_factor: float = 0.7,
    *,
    ddof: int = 1,
    eps: float = 1e-6,
    backend: str = "auto",
    out: Optional[Any] = None,
) -> Any:
    """Batched `[B, ...]` per-sample rescaled CFG with two-pass shifted variance and `ddof` (`0` or `1`)."""
    gs = float(guidance_scale)
    rf = float(rescale_factor)
    ep = float(eps)
    dd = int(ddof)
    if dd not in (0, 1) or ep <= 0.0 or not (0.0 <= rf <= 1.0):
        raise ValueError(f"Invalid cfg_combine_rescale_2d_f32 params: ddof={dd}, eps={ep}, rf={rf}")
    if _is_torch_tensor(cond):
        import torch  # type: ignore

        orig_shape = tuple(cond.shape)
        if cond.ndim < 2:
            raise ValueError(f"cfg_combine_rescale_2d_f32 expects ndim >= 2 [B, ...], got {orig_shape}")
        b_dim = int(orig_shape[0])
        ca = cond.detach().to(torch.float32).contiguous().reshape(b_dim, -1)
        ua = uncond.detach().to(device=ca.device, dtype=torch.float32).contiguous().reshape(b_dim, -1)
        fn = get_cfg_combine_rescale_2d_f32(_normalize_backend(backend, is_cuda=bool(ca.is_cuda)))
        dst = torch.empty_like(ca) if out is None else out.reshape(b_dim, -1)
        _sync_if_cuda(fn, ca, ua, dst)
        fn(ca, ua, gs, rf, dd, ep, dst)
        return dst.reshape(orig_shape) if out is None else out

    if np is None:
        raise ImportError("cfg_combine_rescale_2d_f32 requires torch or numpy")
    ca_arr = np.ascontiguousarray(cond, dtype=np.float32)
    orig_shape = ca_arr.shape
    if ca_arr.ndim < 2:
        raise ValueError(f"cfg_combine_rescale_2d_f32 expects ndim >= 2 [B, ...], got {orig_shape}")
    b_dim = int(orig_shape[0])
    ca = ca_arr.reshape(b_dim, -1)
    ua = np.ascontiguousarray(uncond, dtype=np.float32).reshape(b_dim, -1)
    fn = get_cfg_combine_rescale_2d_f32(_normalize_backend(backend, is_cuda=False))
    dst = np.empty_like(ca) if out is None else out.reshape(b_dim, -1)
    fn(ca, ua, gs, rf, dd, ep, dst)
    return dst.reshape(orig_shape) if out is None else out


def cfg_combine_rescale_2d_bf16(
    cond: Any,
    uncond: Any,
    guidance_scale: float,
    rescale_factor: float = 0.7,
    *,
    ddof: int = 1,
    eps: float = 1e-6,
    backend: str = "auto",
    out: Optional[Any] = None,
) -> Any:
    """Native `bf16` batched `[B, ...]` per-sample rescaled CFG with `f32` two-pass shifted variance."""
    if not _is_torch_tensor(cond):
        raise TypeError("cfg_combine_rescale_2d_bf16 expects a torch.bfloat16 tensor (CPU or CUDA)")
    import torch  # type: ignore

    gs = float(guidance_scale)
    rf = float(rescale_factor)
    ep = float(eps)
    dd = int(ddof)
    if dd not in (0, 1) or ep <= 0.0 or not (0.0 <= rf <= 1.0):
        raise ValueError(f"Invalid cfg_combine_rescale_2d_bf16 params: ddof={dd}, eps={ep}, rf={rf}")
    orig_shape = tuple(cond.shape)
    if cond.ndim < 2:
        raise ValueError(f"cfg_combine_rescale_2d_bf16 expects ndim >= 2 [B, ...], got {orig_shape}")
    b_dim = int(orig_shape[0])
    ca = cond.detach().to(torch.bfloat16).contiguous().reshape(b_dim, -1)
    ua = uncond.detach().to(device=ca.device, dtype=torch.bfloat16).contiguous().reshape(b_dim, -1)
    fn = get_cfg_combine_rescale_2d_bf16(_normalize_backend(backend, is_cuda=bool(ca.is_cuda)))
    dst = torch.empty_like(ca) if out is None else out.reshape(b_dim, -1)
    _sync_if_cuda(fn, ca, ua, dst)
    fn(ca, ua, gs, rf, dd, ep, dst)
    return dst.reshape(orig_shape) if out is None else out


@lru_cache(maxsize=1)
def get_l2_norm_scaled_f64() -> Any:
    """Verified 2-pass max-abs scaled L2 norm (`f64`): immune to `1e200` overflow and `1e-310` subnormal underflow."""

    @verified
    def stdlib_l2_norm_scaled_f64(a: Slice[f64]) -> f64:
        requires(len(a) >= 1)
        requires(finite(a))
        ensures(result >= 0.0)
        n: i64 = len(a)
        scale: f64 = 0.0
        for i in range(0, n):
            av: f64 = abs(a[i])
            if av > scale:
                scale = av
        if scale <= 0.0:
            return 0.0
        acc: f64 = 0.0
        for i in range(0, n):
            r: f64 = a[i] / scale
            acc += r * r
        if acc <= 0.0:
            return 0.0
        return scale * sqrt(acc)

    return stdlib_l2_norm_scaled_f64


@lru_cache(maxsize=1)
def get_cosine_similarity_scaled_f64() -> Any:
    """Verified 2-pass max-abs scaled cosine similarity (`f64`): immune to `1e200` overflow and `1e-310` underflow."""

    @verified
    def stdlib_cosine_similarity_scaled_f64(a: Slice[f64], b: Slice[f64]) -> f64:
        requires(len(a) >= 1)
        requires(len(a) == len(b))
        requires(finite(a))
        requires(finite(b))
        ensures(result >= -1.0 and result <= 1.0)
        n: i64 = len(a)
        sa0: f64 = 0.0
        sa1: f64 = 0.0
        sb0: f64 = 0.0
        sb1: f64 = 0.0
        p: i64 = 0
        while p + 2 <= n:
            av0: f64 = abs(a[p])
            av1: f64 = abs(a[p + 1])
            bv0: f64 = abs(b[p])
            bv1: f64 = abs(b[p + 1])
            if av0 > sa0:
                sa0 = av0
            if av1 > sa1:
                sa1 = av1
            if bv0 > sb0:
                sb0 = bv0
            if bv1 > sb1:
                sb1 = bv1
            p += 2
        while p < n:
            av: f64 = abs(a[p])
            bv: f64 = abs(b[p])
            if av > sa0:
                sa0 = av
            if bv > sb0:
                sb0 = bv
            p += 1
        sa: f64 = sa0
        if sa1 > sa:
            sa = sa1
        sb: f64 = sb0
        if sb1 > sb:
            sb = sb1
        if sa <= 0.0 or sb <= 0.0:
            return 0.0
        dot0: f64 = 0.0
        dot1: f64 = 0.0
        na0: f64 = 0.0
        na1: f64 = 0.0
        nb0: f64 = 0.0
        nb1: f64 = 0.0
        i: i64 = 0
        while i + 2 <= n:
            ra0: f64 = a[i] / sa
            rb0: f64 = b[i] / sb
            ra1: f64 = a[i + 1] / sa
            rb1: f64 = b[i + 1] / sb
            dot0 += ra0 * rb0
            dot1 += ra1 * rb1
            na0 += ra0 * ra0
            na1 += ra1 * ra1
            nb0 += rb0 * rb0
            nb1 += rb1 * rb1
            i += 2
        while i < n:
            ra: f64 = a[i] / sa
            rb: f64 = b[i] / sb
            dot0 += ra * rb
            na0 += ra * ra
            nb0 += rb * rb
            i += 1
        dot: f64 = dot0 + dot1
        na: f64 = na0 + na1
        nb: f64 = nb0 + nb1
        if na <= 0.0 or nb <= 0.0:
            return 0.0
        denom: f64 = sqrt(na) * sqrt(nb)
        if denom <= 0.0:
            return 0.0
        # Rounding can leave the quotient just outside [-1, 1].
        cosine: f64 = dot / denom
        if cosine > 1.0:
            return 1.0
        if cosine >= -1.0:
            return cosine
        return -1.0

    return stdlib_cosine_similarity_scaled_f64


def l2_norm_scaled_f64(a: Any) -> float:
    """Overflow/underflow-proof scaled L2 norm (accepts `list[float]`, `tuple`, `array('d')`, or `np.ndarray`)."""
    if isinstance(a, (list, tuple)) and len(a) == 0:
        return 0.0
    if hasattr(a, "__len__") and len(a) == 0:
        return 0.0
    return float(get_l2_norm_scaled_f64()(a))


def cosine_similarity_scaled_f64(a: Any, b: Any) -> float:
    """Overflow/underflow-proof scaled cosine similarity (accepts `list[float]`, `tuple`, `array('d')`, or `np.ndarray`).

    The result is in [-1, 1]. It is 0.0 if both vectors are empty or either one is all zeros.
    """
    if hasattr(a, "__len__") and hasattr(b, "__len__") and len(a) != len(b):
        raise ValueError(f"cosine_similarity_scaled_f64 requires equal-length inputs, got {len(a)} and {len(b)}")
    if hasattr(a, "__len__") and len(a) == 0:
        return 0.0
    return float(get_cosine_similarity_scaled_f64()(a, b))


@lru_cache(maxsize=8)
def get_tp_fixed_order_sum_rmsnorm_f32(backend: str = "c") -> Any:
    """Fixed-rank-order partial sum fused with RMSNorm over `[tp, rows, hidden]`.

    `strict_fp` forbids reassociation and FMA contraction, and `batch_invariant(out)` proves that a row's
    output reads nothing that depends on the number of rows. The mean square is accumulated in f64, where
    the square of an f32 is exact and cannot overflow. `status[i] = 1` marks a row whose rank sum or
    scaled output left the f32 range; its non-finite elements are written as 0.
    """
    be = _normalize_backend(backend)

    @verified(backend=be, strict_fp=True)
    def tp_fixed_order_sum_rmsnorm_f32(
        partials: Slice3D[f32],
        weight: Slice[f32],
        eps: f32,
        out: MutSlice2D[f32],
        status: MutSlice[i32],
    ) -> i64:
        requires(dim0(partials) >= 1)
        requires(dim1(partials) >= 1)
        requires(dim2(partials) >= 1)
        requires(rows(out) == dim1(partials))
        requires(cols(out) == dim2(partials))
        requires(len(weight) == dim2(partials))
        requires(len(status) == dim1(partials))
        requires(eps > 0.0)
        requires(finite(partials))
        requires(finite(weight))
        ensures(batch_invariant(out))
        ensures(finite(out))
        ensures(result >= 1)
        tp: i64 = dim0(partials)
        n_rows: i64 = rows(out)
        hidden: i64 = cols(out)
        for i in prange(0, n_rows):
            ss: f64 = 0.0
            for j in range(0, hidden):
                s: f32 = partials[0, i, j]
                for r in range(1, tp):
                    s += partials[r, i, j]
                if isfinite(s):
                    out[i, j] = s
                else:
                    out[i, j] = f32(0.0)  # `ss` is then not finite, which marks the row bad
                ss = ss + f64(s) * f64(s)
            inv: f32 = f32(1.0 / sqrt(ss / f64(hidden) + f64(eps)))
            bad: i64 = 1
            if isfinite(ss):
                bad = 0
            for j in range(0, hidden):
                y: f32 = out[i, j] * inv * weight[j]
                if isfinite(y):
                    out[i, j] = y
                else:
                    out[i, j] = f32(0.0)
                    bad = 1
            status[i] = i32(bad)
        return n_rows

    return tp_fixed_order_sum_rmsnorm_f32


@lru_cache(maxsize=8)
def get_tp_fixed_order_sum_rmsnorm_coop_f32(backend: str = "cuda") -> Any:
    """`get_tp_fixed_order_sum_rmsnorm_f32` with loop bodies that CUDA runs as one thread block per row.

    Ranks are still added one by one from 0 to `tp - 1`. The f64 sum of squares is split over the block's
    256 threads in a way that depends only on `hidden`, so a row's result does not depend on the batch.
    """
    be = _normalize_backend(backend)

    @verified(backend=be, strict_fp=True)
    def tp_fixed_order_sum_rmsnorm_coop_f32(
        partials: Slice3D[f32],
        weight: Slice[f32],
        eps: f32,
        out: MutSlice2D[f32],
        status: MutSlice[i32],
    ) -> i64:
        requires(dim0(partials) >= 1)
        requires(dim1(partials) >= 1)
        requires(dim2(partials) >= 1)
        requires(rows(out) == dim1(partials))
        requires(cols(out) == dim2(partials))
        requires(len(weight) == dim2(partials))
        requires(len(status) == dim1(partials))
        requires(eps > 0.0)
        requires(finite(partials))
        requires(finite(weight))
        ensures(batch_invariant(out))
        ensures(finite(out))
        ensures(result >= 1)
        tp: i64 = dim0(partials)
        n_rows: i64 = rows(out)
        hidden: i64 = cols(out)
        for i in prange(0, n_rows):
            ss: f64 = 0.0
            for j in range(0, hidden):
                s: f32 = partials[0, i, j]
                for r in range(1, tp):
                    s += partials[r, i, j]
                kept: f32 = f32(0.0)
                if isfinite(s):
                    kept = s
                out[i, j] = kept
                ss += f64(s) * f64(s)
            inv: f32 = f32(1.0 / sqrt(ss / f64(hidden) + f64(eps)))
            n_bad: i64 = 1
            if isfinite(ss):
                n_bad = 0
            for j in range(0, hidden):
                y: f32 = out[i, j] * inv * weight[j]
                bad: i64 = 1
                scaled: f32 = f32(0.0)
                if isfinite(y):
                    bad = 0
                    scaled = y
                out[i, j] = scaled
                n_bad = max(n_bad, bad)
            status[i] = i32(n_bad)
        return n_rows

    return tp_fixed_order_sum_rmsnorm_coop_f32


def tp_fixed_order_sum_rmsnorm_f32(
    partials: Any,
    weight: Any,
    eps: float = 1e-6,
    *,
    rank_ids: Optional[Sequence[int]] = None,
    out: Optional[Any] = None,
    out_status: Optional[Any] = None,
    backend: str = "auto",
) -> Any:
    """`x = p[0] + p[1] + ... + p[tp-1]` (left to right in f32), then `x / sqrt(mean(x**2) + eps) * weight`.

    `partials` is `[tp, rows, hidden]`, `[tp, rows * hidden]`, or `[tp, ..., hidden]`; the result has the
    shape without the leading `tp`. If the stack is in arrival order, pass `rank_ids[i]` = rank of
    `partials[i]`; it is put back in rank order first. Feed it an all-gather of the partials: a sum
    already produced by all-reduce has lost the order.

    A row that leaves the f32 range raises `ValueError`. That check reads `status` on the host, so for
    CUDA Graph capture pass an i32 `out_status[rows]` and check it yourself (0 = ok, 1 = out of range).
    """
    ep = float(eps)
    if not math.isfinite(ep) or ep <= 0.0:
        raise ValueError(f"tp_fixed_order_sum_rmsnorm_f32 requires a finite eps > 0, got {eps!r}")
    is_torch = _is_torch_tensor(partials)
    if is_torch:
        import torch  # type: ignore

        pa = partials.detach().to(torch.float32)
        wa = weight.detach().to(device=pa.device, dtype=torch.float32).contiguous().reshape(-1)
    elif np is not None:
        pa = np.asarray(partials, dtype=np.float32)
        wa = np.ascontiguousarray(weight, dtype=np.float32).reshape(-1)
    else:
        raise ImportError("tp_fixed_order_sum_rmsnorm_f32 requires torch or numpy")
    hidden = int(wa.shape[0])
    shape = tuple(int(d) for d in pa.shape)
    n_rows = math.prod(shape[1:]) // hidden if hidden else 0
    flat = len(shape) == 2
    if len(shape) < 2 or 0 in shape or n_rows == 0 or n_rows * hidden != math.prod(shape[1:]) or not (flat or shape[-1] == hidden):
        raise ValueError(f"partials must be [tp, rows, hidden] or [tp, rows * hidden] with hidden={hidden}, got {shape}")
    tp = shape[0]
    if rank_ids is not None:
        ids = [int(r) for r in rank_ids]
        if sorted(ids) != list(range(tp)):
            raise ValueError(f"rank_ids must be a permutation of 0..{tp - 1}, got {ids}")
        if ids != list(range(tp)):
            order = sorted(range(tp), key=ids.__getitem__)
            pa = pa[order]
    if is_torch:
        pa = pa.contiguous().reshape(tp, n_rows, hidden)
        dst = torch.empty(shape[1:], dtype=torch.float32, device=pa.device) if out is None else out
        st = torch.empty((n_rows,), dtype=torch.int32, device=pa.device) if out_status is None else out_status
        contiguous = dst.is_contiguous()
    else:
        pa = np.ascontiguousarray(pa).reshape(tp, n_rows, hidden)
        dst = np.empty(shape[1:], dtype=np.float32) if out is None else out
        st = np.empty(n_rows, dtype=np.int32) if out_status is None else out_status
        contiguous = dst.flags.c_contiguous
    if tuple(dst.shape) != shape[1:] or not contiguous:
        raise ValueError(f"out must be contiguous with shape {shape[1:]}, got {tuple(dst.shape)}")
    be = _normalize_backend(backend, is_cuda=bool(getattr(pa, "is_cuda", False)))
    fn = (get_tp_fixed_order_sum_rmsnorm_coop_f32 if be == "cuda" else get_tp_fixed_order_sum_rmsnorm_f32)(be)
    _sync_if_cuda(fn, pa)
    fn(pa, wa, ep, dst.reshape(n_rows, hidden), st)
    if out_status is None and bool(st.any()):
        raise ValueError("tp_fixed_order_sum_rmsnorm_f32: a rank sum or scaled output left the f32 range")
    return dst


@lru_cache(maxsize=1)
def get_batch_cosine_similarity_f64() -> Any:
    """Return the verified 1-vs-M cosine similarity kernel (`f64`).

    Rows that plain sums of squares cannot handle (zero, tiny, huge or non-finite) get `2.0` in `out`.
    The kernel returns their number.
    """

    @verified
    def stdlib_batch_cosine_similarity_f64(
        query: Slice[f64],
        matrix: Slice2D[f64],
        out: MutSlice[f64],
    ) -> i64:
        requires(cols(matrix) == len(query))
        requires(len(out) >= rows(matrix))
        m: i64 = rows(matrix)
        d: i64 = cols(matrix)
        nq: f64 = 0.0
        for j in range(0, d):
            nq += query[j] * query[j]
        skipped: i64 = 0
        for r in range(0, m):
            dot: f64 = 0.0
            nv: f64 = 0.0
            for j in range(0, d):
                vv: f64 = matrix[r, j]
                dot += query[j] * vv
                nv += vv * vv
            if nq >= 1e-280 and nq <= 1e280 and nv >= 1e-280 and nv <= 1e280:
                val: f64 = dot / (sqrt(nq) * sqrt(nv))
                if val > 1.0:
                    val = 1.0
                if val < -1.0:
                    val = -1.0
                out[r] = val
            else:
                out[r] = 2.0
                skipped += 1
        return skipped

    return stdlib_batch_cosine_similarity_f64


def batch_cosine_similarity_f64(
    query: Any,
    vectors: Any,
    *,
    out: Optional[Any] = None,
) -> Any:
    """Compute cosine similarity in `[-1, 1]` between one query vector and M candidate vectors.

    Agrees with `cosine_similarity_scaled_f64` for each row, also for tiny, huge and zero vectors.
    Raises `ValueError` if a value is NaN or infinite.

    Uses zero-copy ``np.ascontiguousarray`` for 2D NumPy inputs and
    ``np.fromiter(chain.from_iterable(...))`` for Python ``list[list[float]]``.
    """
    if np is None:
        raise ImportError("batch_cosine_similarity_f64 requires numpy")
    from itertools import chain

    q_arr = np.ascontiguousarray(query, dtype=np.float64).ravel()
    d = int(q_arr.shape[0])
    m = len(vectors)
    if m == 0:
        return np.empty(0, dtype=np.float64)
    if d == 0:
        return np.zeros(m, dtype=np.float64)
    if isinstance(vectors, np.ndarray):
        if vectors.ndim != 2 or vectors.shape != (m, d):
            raise ValueError(f"vectors shape must be ({m}, {d}), got {vectors.shape}")
        mat = np.ascontiguousarray(vectors, dtype=np.float64)
    else:
        if any(len(v) != d for v in vectors):
            raise ValueError(f"all candidate vectors must have length {d}")
        mat = np.fromiter(chain.from_iterable(vectors), dtype=np.float64, count=m * d).reshape(m, d)
    if out is None:
        out_arr = np.empty(m, dtype=np.float64)
    else:
        out_arr = out
    if int(get_batch_cosine_similarity_f64()(q_arr, mat, out_arr)):
        for r in np.flatnonzero(np.asarray(out_arr)[:m] == 2.0):
            out_arr[r] = cosine_similarity_scaled_f64(q_arr, mat[r])
    return out_arr
