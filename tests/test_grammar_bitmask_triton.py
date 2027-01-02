"""Tests for on-device grammar bitmask masking (CPU fallback + parity)."""

import pytest

torch = pytest.importorskip("torch")

from nytro.grammar_bitmask_triton import apply_grammar_bitmask_inplace


def test_apply_grammar_bitmask_exact_parity() -> None:
    vocab = 100
    n_words = (vocab + 31) // 32
    logits = torch.arange(2 * vocab, dtype=torch.float32).reshape(2, vocab)
    bitmask = torch.zeros((2, n_words), dtype=torch.int32)
    # Row 0: allow tokens 0, 31 (signed int32 bit pattern for (1<<0)|(1<<31)), 32, 99
    bitmask[0, 0] = -2147483647
    bitmask[0, 1] = 1 << 0
    bitmask[0, 3] = 1 << 3
    # Row 1: allow only token 5
    bitmask[1, 0] = 1 << 5

    out = apply_grammar_bitmask_inplace(logits.clone(), bitmask)
    assert out[0, 0].item() == 0.0
    assert out[0, 31].item() == 31.0
    assert out[0, 32].item() == 32.0
    assert out[0, 99].item() == 99.0
    assert torch.isneginf(out[0, 1]).item()
    assert out[1, 5].item() == 105.0
    assert torch.isneginf(out[1, 0]).item()
