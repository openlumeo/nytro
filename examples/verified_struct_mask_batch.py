"""Formally Verified Structured-Output Token Mask & `RULE BATCH_INVARIANT` Kernels (`v2.3.0` — Phase 3C).

Implements lessons #16 and #17 from the SGLang + vLLM analysis:
  1. `apply_structured_token_mask_f32`: Zero-OOB per-step DFA / JSON-schema vocab bitmask
     kernel (`word = tok >> 5`, `bit = tok & 31`), masking disallowed tokens to `-1e30` in-place.
  2. `rmsnorm_batch_invariant_f32`:     Row-independent 2D RMSNorm proved with
     `ensures(batch_invariant(out))` (`RULE BATCH_INVARIANT`), guaranteeing bit-identical output
     whether a request runs at batch size 1 or batch size 32!
"""

from pyrattle import (
    MutSlice,
    MutSlice2D,
    Slice,
    Slice2D,
    batch_invariant,
    cols,
    ensures,
    f32,
    i32,
    i64,
    prange,
    requires,
    rows,
    sqrt,
    verified,
)


@verified
def apply_structured_token_mask_f32(
    logits: MutSlice[f32],
    bitmask: Slice[i32],
) -> i64:
    """Apply a packed 32-bit-per-word structured-output bitmask to vocab logits in-place.

    Token `tok` is allowed iff `((bitmask[tok >> 5] >> (tok & 31)) & 1) != 0`.
    Disallowed logits are masked to `-1.0e30`. Returns the number of allowed tokens.
    """
    requires(len(logits) >= 1)
    requires(len(logits) <= 262144)
    requires(len(bitmask) >= 1)
    requires(len(bitmask) <= 16384)

    n_vocab: i64 = len(logits)
    n_words: i64 = len(bitmask)
    allowed: i64 = 0
    neg_inf: f32 = f32(-1.0e30)

    for tok in range(0, n_vocab):
        word_idx: i64 = tok >> 5
        bit_idx: i64 = tok & 31
        keep: i64 = 0
        if word_idx < n_words:
            w: i64 = i64(bitmask[word_idx])
            if ((w >> bit_idx) & 1) != 0:
                keep = 1
        if keep == 1:
            allowed += 1
        else:
            logits[tok] = neg_inf

    ensures(result >= 0)
    return allowed


@verified
def rmsnorm_batch_invariant_f32(
    x: Slice2D[f32],
    w: Slice[f32],
    out: MutSlice2D[f32],
    eps: f32,
) -> None:
    """Batch-invariant 2D RMSNorm with formal `RULE BATCH_INVARIANT` certificate!

    Proved structurally independent of batch size `rows(x)` and cross-row indices,
    so row `r` produces bit-identical IEEE-754 floats at batch=1 or batch=32.
    """
    requires(rows(x) >= 1)
    requires(cols(x) >= 1)
    requires(len(w) == cols(x))
    requires(rows(out) == rows(x))
    requires(cols(out) == cols(x))
    requires(eps > f32(0.0))
    ensures(batch_invariant(out))

    n_rows: i64 = rows(x)
    d: i64 = cols(x)
    inv_d: f32 = f32(1.0) / f32(d)

    for r in prange(0, n_rows):
        ss: f32 = f32(0.0)
        for c in range(0, d):
            v: f32 = x[r, c]
            ss += v * v
        inv_rms: f32 = f32(1.0) / sqrt(ss * inv_d + eps)
        for c in range(0, d):
            out[r, c] = x[r, c] * inv_rms * w[c]
