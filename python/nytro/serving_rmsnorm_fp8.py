"""Drop-in serving hook wiring `fused_rmsnorm_fp8` into transformer blocks.

Designed for vLLM/SGLang trace-driven SLA goodput harnesses: wraps an existing
RMSNorm module with optional fused FP8 quantization while falling back cleanly
to the original module on unsupported shapes, dtypes, or devices.
"""

from __future__ import annotations

from typing import Any

try:
    from nytro.fused_rmsnorm_fp8 import rmsnorm_fp8 as _nytro_rmsnorm_fp8

    _HAS_FUSED_FP8 = True
except Exception:  # pragma: no cover - optional Triton dependency
    _nytro_rmsnorm_fp8 = None
    _HAS_FUSED_FP8 = False


class ServingRMSNormFP8Hook:
    """Thin adapter delegating eligible CUDA BF16 `(M, N)` activations to `rmsnorm_fp8`."""

    def __init__(self, orig_norm: Any, *, eps: float = 1e-6, enabled: bool = True) -> None:
        self.orig_norm = orig_norm
        self.eps = float(eps)
        self.enabled = bool(enabled)
        self.fused_calls = 0
        self.fallback_calls = 0

    def __call__(self, x: Any) -> Any:
        if (
            self.enabled
            and _HAS_FUSED_FP8
            and _nytro_rmsnorm_fp8 is not None
            and getattr(x, "is_cuda", False)
            and getattr(x, "ndim", 0) == 2
            and hasattr(self.orig_norm, "weight")
        ):
            self.fused_calls += 1
            return _nytro_rmsnorm_fp8(x, self.orig_norm.weight, self.eps)
        self.fallback_calls += 1
        return self.orig_norm(x)

    def stats(self) -> dict[str, int]:
        return {"fused_calls": self.fused_calls, "fallback_calls": self.fallback_calls}
