"""On-device Triton grammar bitmask kernel (zero host D2H/H2D logits copy).

Applies packed `int32` XGrammar-style bitmasks directly to `[B, V]` logits
on CUDA via Triton when available, falling back to exact PyTorch elsewhere.
"""

from __future__ import annotations

from typing import Any

try:
    import torch
except Exception:  # pragma: no cover - optional dependency
    torch = None  # type: ignore[assignment]

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - optional dependency
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _apply_grammar_bitmask_kernel(
        logits_ptr,
        bitmask_ptr,
        vocab_size,
        mask_stride,
        logits_stride,
        neg_inf,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        col_block = tl.program_id(1)
        offs = col_block * BLOCK + tl.arange(0, BLOCK)
        valid = offs < vocab_size
        word_idx = offs >> 5
        bit_idx = offs & 31
        word = tl.load(bitmask_ptr + row * mask_stride + word_idx, mask=valid, other=-1)
        allowed = ((word >> bit_idx) & 1) != 0
        ptr = logits_ptr + row * logits_stride + offs
        vals = tl.load(ptr, mask=valid, other=0.0)
        masked = tl.where(allowed, vals, neg_inf)
        tl.store(ptr, masked, mask=valid)


def apply_grammar_bitmask_inplace(
    logits: Any,
    bitmask: Any,
    *,
    fill_value: float = float("-inf"),
) -> Any:
    """Mask disallowed vocab logits in-place using a packed ``int32`` bitmask.

    Args:
        logits: Tensor of shape ``[B, V]`` (or ``[V]``).
        bitmask: ``int32`` tensor of shape ``[B, ceil(V/32)]`` (or ``[ceil(V/32)]``).
        fill_value: Value written to disallowed logits (default ``-inf``).
    """
    if torch is None:
        raise ImportError("apply_grammar_bitmask_inplace requires torch")
    squeeze = logits.ndim == 1
    l2 = logits.unsqueeze(0) if squeeze else logits
    m2 = bitmask.unsqueeze(0) if bitmask.ndim == 1 else bitmask
    if l2.ndim != 2 or m2.ndim != 2 or l2.shape[0] != m2.shape[0]:
        raise ValueError(f"Incompatible shapes: logits={logits.shape}, bitmask={bitmask.shape}")
    bsz, vocab = int(l2.shape[0]), int(l2.shape[1])
    if vocab == 0 or bsz == 0:
        return logits
    if _HAS_TRITON and l2.is_cuda and m2.is_cuda and l2.is_contiguous() and m2.is_contiguous():
        block = 1024
        grid = (bsz, (vocab + block - 1) // block)
        _apply_grammar_bitmask_kernel[grid](
            l2,
            m2,
            vocab,
            int(m2.stride(0)),
            int(l2.stride(0)),
            float(fill_value),
            BLOCK=block,
        )
        return logits
    # Exact PyTorch fallback (CPU / non-Triton / non-contiguous)
    col = torch.arange(vocab, device=l2.device, dtype=torch.int64)
    words = m2[:, col >> 5]
    allowed = ((words >> (col & 31)) & 1) != 0
    l2.masked_fill_(~allowed, float(fill_value))
    return logits
