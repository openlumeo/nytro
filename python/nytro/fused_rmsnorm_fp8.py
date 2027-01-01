"""Device-resident fused RMSNorm + dynamic row-wise FP8 E4M3FN quantization (`sm_89+`).

Zero hard dependencies at import time: lazily imports ``torch`` and ``triton`` only
when called. Unsupported dtypes, devices, non-contiguous last dims, or missing Triton
fall back cleanly to the exact PyTorch reference path (``rmsnorm_fp8_reference``).
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

FP8_E4M3FN_MAX: float = 448.0
_MAX_KERNEL_D: int = 16384


def is_triton_fp8_available(device: Any = None) -> bool:
    """Return True if CUDA + ``torch.float8_e4m3fn`` + Triton are available for this device."""
    try:
        import torch  # type: ignore
        import triton  # type: ignore  # noqa: F401
    except ImportError:
        return False
    if not torch.cuda.is_available() or not hasattr(torch, "float8_e4m3fn"):
        return False
    if device is not None:
        dev = torch.device(device)
        if dev.type != "cuda":
            return False
        major, minor = torch.cuda.get_device_capability(dev)
        if (major, minor) < (8, 9):
            return False
    else:
        major, minor = torch.cuda.get_device_capability()
        if (major, minor) < (8, 9):
            return False
    return True


def rmsnorm_fp8_reference(
    x: Any,
    weight: Any,
    *,
    eps: float = 1e-6,
    out: Optional[Any] = None,
    scale_out: Optional[Any] = None,
) -> Tuple[Any, Any]:
    """Exact PyTorch FP32-accumulated RMSNorm + dynamic row-wise FP8 E4M3FN reference."""
    import torch  # type: ignore

    xf = x.to(torch.float32)
    x_norm = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * weight.to(torch.float32)
    amax = x_norm.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scale = amax / FP8_E4M3FN_MAX
    y = (x_norm / scale).clamp(-FP8_E4M3FN_MAX, FP8_E4M3FN_MAX).to(torch.float8_e4m3fn)
    s = scale.squeeze(-1)
    if out is not None:
        out.copy_(y)
        y = out
    if scale_out is not None:
        scale_out.copy_(s)
        s = scale_out
    return y, s


def _build_kernel():
    import triton  # type: ignore
    import triton.language as tl  # type: ignore

    @triton.jit
    def _rmsnorm_fp8_quant_kernel(
        X_ptr,
        W_ptr,
        Y_ptr,
        S_ptr,
        stride_x_row,
        stride_y_row,
        D: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        x = tl.load(X_ptr + row * stride_x_row + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)

        mean_sq = tl.sum(x * x, axis=0) / D
        rstd = tl.rsqrt(mean_sq + EPS)
        x_norm = x * rstd * w

        amax = tl.max(tl.abs(x_norm), axis=0)
        scale = tl.maximum(amax, 1e-12) / 448.0
        inv_scale = 1.0 / scale
        y_fp32 = tl.clamp(x_norm * inv_scale, -448.0, 448.0)

        tl.store(Y_ptr + row * stride_y_row + cols, y_fp32.to(tl.float8e4nv), mask=mask)
        tl.store(S_ptr + row, scale)

    return _rmsnorm_fp8_quant_kernel


_KERNEL_CACHE: Any = None
_ADD_KERNEL_CACHE: Any = None
_SWIGLU_KERNEL_CACHE: Any = None


def _build_add_kernel():
    import triton  # type: ignore
    import triton.language as tl  # type: ignore

    @triton.jit
    def _add_rmsnorm_fp8_kernel(
        X_ptr, R_ptr, W_ptr, H_ptr, Y_ptr, S_ptr,
        stride_row, stride_y_row,
        D: tl.constexpr, EPS: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        x = tl.load(X_ptr + row * stride_row + cols, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(R_ptr + row * stride_row + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        h = x + r
        tl.store(H_ptr + row * stride_row + cols, h.to(tl.bfloat16), mask=mask)
        mean_sq = tl.sum(h * h, axis=0) / D
        rstd = tl.rsqrt(mean_sq + EPS)
        h_norm = h * rstd * w
        amax = tl.max(tl.abs(h_norm), axis=0)
        scale = tl.maximum(amax, 1e-12) / 448.0
        y = tl.clamp(h_norm * (1.0 / scale), -448.0, 448.0)
        tl.store(Y_ptr + row * stride_y_row + cols, y.to(tl.float8e4nv), mask=mask)
        tl.store(S_ptr + row, scale)

    return _add_rmsnorm_fp8_kernel


def _build_swiglu_kernel():
    import triton  # type: ignore
    import triton.language as tl  # type: ignore

    @triton.jit
    def _swiglu_fp8_kernel(
        G_ptr, U_ptr, Y_ptr, S_ptr,
        stride_g_row, stride_y_row,
        I: tl.constexpr, BLOCK_I: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_I)
        mask = cols < I
        g = tl.load(G_ptr + row * stride_g_row + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(U_ptr + row * stride_g_row + cols, mask=mask, other=0.0).to(tl.float32)
        act = (g * tl.sigmoid(g)) * u
        amax = tl.max(tl.abs(act), axis=0)
        scale = tl.maximum(amax, 1e-12) / 448.0
        y = tl.clamp(act * (1.0 / scale), -448.0, 448.0)
        tl.store(Y_ptr + row * stride_y_row + cols, y.to(tl.float8e4nv), mask=mask)
        tl.store(S_ptr + row, scale)

    return _swiglu_fp8_kernel


def add_rmsnorm_fp8_reference(
    x: Any, residual: Any, weight: Any, *, eps: float = 1e-6
) -> Tuple[Any, Any, Any]:
    """Exact PyTorch residual-add + FP32-accumulated RMSNorm + FP8 E4M3FN reference."""
    import torch  # type: ignore

    h = x + residual
    hf = h.to(torch.float32)
    hn = hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + eps) * weight.to(torch.float32)
    amax = hn.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scale = amax / FP8_E4M3FN_MAX
    y = (hn / scale).clamp(-FP8_E4M3FN_MAX, FP8_E4M3FN_MAX).to(torch.float8_e4m3fn)
    return h, y, scale.squeeze(-1)


def add_rmsnorm_fp8_quant(
    x: Any,
    residual: Any,
    weight: Any,
    *,
    eps: float = 1e-6,
    h_out: Optional[Any] = None,
    out: Optional[Any] = None,
    scale_out: Optional[Any] = None,
) -> Tuple[Any, Any, Any]:
    """Fused residual-add + RMSNorm + dynamic row-wise FP8 E4M3FN (BF16 residual output)."""
    import torch  # type: ignore

    supported = (
        x.ndim == 2
        and residual.shape == x.shape
        and weight.ndim == 1
        and weight.shape[0] == x.shape[1]
        and x.shape[1] <= _MAX_KERNEL_D
        and x.dtype == torch.bfloat16
        and residual.dtype == torch.bfloat16
        and x.stride(-1) == 1
        and residual.stride(-1) == 1
        and residual.stride(0) == x.stride(0)
        and weight.is_contiguous()
        and is_triton_fp8_available(x.device)
    )
    if not supported:
        return add_rmsnorm_fp8_reference(x, residual, weight, eps=eps)

    global _ADD_KERNEL_CACHE
    if _ADD_KERNEL_CACHE is None:
        _ADD_KERNEL_CACHE = _build_add_kernel()

    import triton  # type: ignore

    rows, cols = x.shape
    h = h_out if h_out is not None else torch.empty_like(x)
    y = out if out is not None else torch.empty((rows, cols), dtype=torch.float8_e4m3fn, device=x.device)
    s = scale_out if scale_out is not None else torch.empty((rows,), dtype=torch.float32, device=x.device)
    if rows == 0 or cols == 0:
        return h, y, s
    block_d = triton.next_power_of_2(cols)
    num_warps = 4 if block_d <= 2048 else (8 if block_d <= 4096 else 16)
    _ADD_KERNEL_CACHE[(rows,)](
        x, residual, weight, h, y, s, x.stride(0), y.stride(0), D=cols, EPS=eps, BLOCK_D=block_d, num_warps=num_warps
    )
    return h, y, s


def swiglu_fp8_reference(gate: Any, up: Any) -> Tuple[Any, Any]:
    """Exact PyTorch FP32-accumulated SwiGLU + dynamic row-wise FP8 E4M3FN reference."""
    import torch  # type: ignore

    act = torch.nn.functional.silu(gate.to(torch.float32)) * up.to(torch.float32)
    amax = act.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scale = amax / FP8_E4M3FN_MAX
    y = (act / scale).clamp(-FP8_E4M3FN_MAX, FP8_E4M3FN_MAX).to(torch.float8_e4m3fn)
    return y, scale.squeeze(-1)


def swiglu_fp8_quant(
    gate: Any,
    up: Any,
    *,
    out: Optional[Any] = None,
    scale_out: Optional[Any] = None,
) -> Tuple[Any, Any]:
    """Fused SwiGLU (``SiLU(gate) * up``) + dynamic row-wise FP8 E4M3FN quantization."""
    import torch  # type: ignore

    supported = (
        gate.ndim == 2
        and up.shape == gate.shape
        and gate.shape[1] <= 32768
        and gate.stride(-1) == 1
        and up.stride(-1) == 1
        and up.stride(0) == gate.stride(0)
        and gate.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and up.dtype == gate.dtype
        and is_triton_fp8_available(gate.device)
    )
    if not supported:
        return swiglu_fp8_reference(gate, up)

    global _SWIGLU_KERNEL_CACHE
    if _SWIGLU_KERNEL_CACHE is None:
        _SWIGLU_KERNEL_CACHE = _build_swiglu_kernel()

    import triton  # type: ignore

    rows, cols = gate.shape
    y = out if out is not None else torch.empty((rows, cols), dtype=torch.float8_e4m3fn, device=gate.device)
    s = scale_out if scale_out is not None else torch.empty((rows,), dtype=torch.float32, device=gate.device)
    if rows == 0 or cols == 0:
        return y, s
    block_i = triton.next_power_of_2(cols)
    num_warps = 8 if block_i <= 16384 else 16
    _SWIGLU_KERNEL_CACHE[(rows,)](
        gate, up, y, s, gate.stride(0), y.stride(0), I=cols, BLOCK_I=block_i, num_warps=num_warps
    )
    return y, s


def rmsnorm_fp8_quant(
    x: Any,
    weight: Any,
    *,
    eps: float = 1e-6,
    out: Optional[Any] = None,
    scale_out: Optional[Any] = None,
    allow_fallback: bool = True,
) -> Tuple[Any, Any]:
    """Fused RMSNorm + dynamic row-wise FP8 E4M3FN quantization.

    Preallocate ``out`` (``torch.float8_e4m3fn``, shape ``x.shape``) and ``scale_out``
    (``torch.float32``, shape ``(x.shape[0],)``) for zero-allocation CUDA Graph capture.
    """
    import torch  # type: ignore

    supported = (
        x.ndim == 2
        and weight.ndim == 1
        and weight.shape[0] == x.shape[1]
        and x.shape[1] <= _MAX_KERNEL_D
        and x.stride(-1) == 1
        and weight.is_contiguous()
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and is_triton_fp8_available(x.device)
        and (out is None or (out.shape == x.shape and out.stride(-1) == 1 and out.dtype == torch.float8_e4m3fn))
        and (scale_out is None or (scale_out.shape == (x.shape[0],) and scale_out.is_contiguous() and scale_out.dtype == torch.float32))
    )
    if not supported:
        if not allow_fallback:
            raise ValueError(
                f"Unsupported inputs for fused Triton RMSNorm+FP8: shape={tuple(x.shape)}, "
                f"dtype={x.dtype}, device={x.device}, stride={tuple(x.stride())}"
            )
        return rmsnorm_fp8_reference(x, weight, eps=eps, out=out, scale_out=scale_out)

    global _KERNEL_CACHE
    if _KERNEL_CACHE is None:
        _KERNEL_CACHE = _build_kernel()

    import triton  # type: ignore

    rows, cols = x.shape
    y = out if out is not None else torch.empty((rows, cols), dtype=torch.float8_e4m3fn, device=x.device)
    s = scale_out if scale_out is not None else torch.empty((rows,), dtype=torch.float32, device=x.device)
    if rows == 0 or cols == 0:
        return y, s
    block_d = triton.next_power_of_2(cols)
    num_warps = 4 if block_d <= 2048 else (8 if block_d <= 4096 else 16)
    _KERNEL_CACHE[(rows,)](
        x,
        weight,
        y,
        s,
        x.stride(0),
        y.stride(0),
        D=cols,
        EPS=eps,
        BLOCK_D=block_d,
        num_warps=num_warps,
    )
    return y, s


__all__ = [
    "FP8_E4M3FN_MAX",
    "add_rmsnorm_fp8_quant",
    "add_rmsnorm_fp8_reference",
    "is_triton_fp8_available",
    "rmsnorm_fp8_quant",
    "rmsnorm_fp8_reference",
    "swiglu_fp8_quant",
    "swiglu_fp8_reference",
]
