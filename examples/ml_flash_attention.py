"""
PyRattle v0.11.0 — Formally-Verified Multi-Core FlashAttention & Transformer Primitives.

Every kernel below is statically proved by Tier-0 Flux + independent `pyrattle-check`
with foundational lockstep witness binding (`witnesses_bound=true`):
  1. `flash_attn_causal_f32`: Multi-core single-pass online causal FlashAttention over
     3D tensors `[H, T, D]` (`Slice3D[f32]` / `MutSlice3D[f32]`), zero O(T^2) matrix
     allocation, statically proved causal bounds (`0 <= j <= i < T`), inductively proved
     strictly-positive online normalizer (`l_i > 0.0`), and formally proved multi-core
     data-race freedom across heads (`RULE PAR_RACE_FREE out AXIS d0 VAR h`).
  2. `gelu_tanh_f32`: Multi-core GPT/LLaMA tanh-GELU activation (`tanh` + `prange`).
  3. `log_softmax_2d_f32`: Multi-core numerically-stable 2D log-softmax with formally
     proved `log(s)` domain safety (`RULE LOG_DOMAIN_F64 SIGN STRICT_POS`).
  4. `relu_safe_f32`: IEEE-754 NaN-safe ReLU with formally proved postcondition
     `ensures(result >= 0.0)` (`RULE POST_F64 PROP NON_NEG`).
"""

from pyrattle import (
    MutSlice,
    MutSlice2D,
    MutSlice3D,
    Slice,
    Slice2D,
    Slice3D,
    cols,
    dim0,
    dim1,
    dim2,
    ensures,
    exp,
    f32,
    i64,
    log,
    prange,
    requires,
    rows,
    tanh,
    verified,
)


@verified
def flash_attn_causal_f32(
    q: Slice3D[f32],
    k: Slice3D[f32],
    v: Slice3D[f32],
    out: MutSlice3D[f32],
    scale: f32,
) -> i64:
    """Formally-verified multi-core online causal FlashAttention (`[H, T, D]`, zero O(T^2) memory)."""
    requires(dim0(q) >= 1)
    requires(dim1(q) >= 1)
    requires(dim2(q) >= 1)
    requires(dim0(k) == dim0(q))
    requires(dim1(k) == dim1(q))
    requires(dim2(k) == dim2(q))
    requires(dim0(v) == dim0(q))
    requires(dim1(v) == dim1(q))
    requires(dim2(v) == dim2(q))
    requires(dim0(out) == dim0(q))
    requires(dim1(out) == dim1(q))
    requires(dim2(out) == dim2(q))
    requires(scale > 0.0)

    heads: i64 = dim0(q)
    seq_len: i64 = dim1(q)
    head_dim: i64 = dim2(q)

    for h in prange(0, heads):
        for i in range(0, seq_len):
            # Base step j = 0: exact Milakov-Gimelshein / Dao FlashAttention init
            # Proves l_i = 1.0 > 0.0 (StrictPos) with zero O(T^2) score buffer!
            s0: f32 = f32(0.0)
            for d in range(0, head_dim):
                s0 += q[h, i, d] * k[h, 0, d]
            m_i: f32 = s0 * scale
            l_i: f32 = f32(1.0)
            for d in range(0, head_dim):
                out[h, i, d] = v[h, 0, d]

            # Online causal sweep j = 1..=i (0 < j <= i < seq_len proved by DBM!)
            for j in range(1, i + 1):
                s: f32 = f32(0.0)
                for d in range(0, head_dim):
                    s += q[h, i, d] * k[h, j, d]
                s = s * scale
                m_new: f32 = max(m_i, s)
                alpha: f32 = exp(m_i - m_new)
                p: f32 = exp(s - m_new)
                # StrictPos * StrictPos + StrictPos -> StrictPos (loop invariant!)
                l_i = l_i * alpha + p
                m_i = m_new
                for d in range(0, head_dim):
                    out[h, i, d] = out[h, i, d] * alpha + p * v[h, j, d]

            # Final normalization: l_i is inductively proved StrictPos (div-by-zero impossible!)
            inv_l: f32 = f32(1.0) / l_i
            for d in range(0, head_dim):
                out[h, i, d] = out[h, i, d] * inv_l

    return heads


@verified
def gelu_tanh_f32(x: Slice[f32], out: MutSlice[f32]) -> i64:
    """Formally-verified multi-core tanh-GELU activation (GPT/LLaMA Transformer FFN)."""
    requires(len(x) >= 1)
    requires(len(out) == len(x))
    n: i64 = len(x)
    c0: f32 = f32(0.7978845608028654)
    c1: f32 = f32(0.044715)
    half: f32 = f32(0.5)
    one: f32 = f32(1.0)
    for i in prange(0, n):
        v: f32 = x[i]
        inner: f32 = c0 * (v + c1 * v * v * v)
        out[i] = half * v * (one + tanh(inner))
    return n


@verified
def log_softmax_2d_f32(x: Slice2D[f32], out: MutSlice2D[f32]) -> i64:
    """Formally-verified multi-core 2D Log-Softmax with proved `log(s)` domain safety."""
    requires(rows(x) >= 1)
    requires(cols(x) >= 1)
    requires(rows(out) == rows(x))
    requires(cols(out) == cols(x))
    r: i64 = rows(x)
    c: i64 = cols(x)
    for i in prange(0, r):
        mx: f32 = x[i, 0]
        for j in range(1, c):
            v: f32 = x[i, j]
            if v > mx:
                mx = v
        # Base step j = 0 proves s = exp(...) > 0.0 (StrictPos), preserved across j = 1..c!
        s: f32 = exp(x[i, 0] - mx)
        for j in range(1, c):
            s = s + exp(x[i, j] - mx)
        # Formally proved `s > 0.0` -> `RULE LOG_DOMAIN_F64 SIGN STRICT_POS`!
        lse: f32 = mx + log(s)
        for j in range(0, c):
            out[i, j] = x[i, j] - lse
    return r


@verified
def relu_safe_f32(x: Slice[f32], out: MutSlice[f32]) -> f32:
    """Formally-verified IEEE-754 NaN-safe ReLU with proved `ensures(result >= 0.0)`."""
    requires(len(x) >= 1)
    requires(len(out) == len(x))
    ensures(result >= 0.0)
    n: i64 = len(x)
    total: f32 = f32(0.0)
    for i in range(0, n):
        v: f32 = x[i]
        # IEEE-754 NaN-safe: if v is NaN, `v >= 0.0` is False so `r = 0.0` (never propagates NaN!)
        r: f32 = f32(0.0)
        if v >= f32(0.0):
            r = v
        out[i] = r
        total = total + r
    return total
