"""
Nytro v0.14.0 — Formally-Verified Forward & Backward (Autograd) Transformer Kernels.

Every training forward and backward kernel below is statically verified on frozen `PyVIR`
by Tier-0 Flux + independent foundational `nytro-check` (`witnesses_bound=true`) and
compiles across C11 multi-core CPU, Rust, AND Apple Silicon Metal GPU:
  1. `rmsnorm_2d_fwd_f32`: 2D batch RMSNorm forward saving `rstd[R]` (`SQRT_DOMAIN`, `DIV_NONZERO_F64`).
  2. `rmsnorm_2d_bwd_dx_f32`: Exact analytical `dX` backward (`DIV_NONZERO_F64`, `PAR_RACE_FREE`).
  3. `rmsnorm_2d_bwd_dw_f32`: Atomic-free column-parallel `dW` backward (`PAR_RACE_FREE dw AXIS 1d`).
  4. `gelu_tanh_bwd_f32`: Exact tanh-GELU derivative backward (`PAR_RACE_FREE dx AXIS 1d`).
  5. `log_softmax_2d_bwd_f32`: Exact 2D log-softmax VJP backward (`PAR_RACE_FREE dx AXIS row`).
  6. `flash_attn_causal_fwd_lse_f32`: FlashAttention-2 forward saving `lse[H, T] = m_i + log(l_i)`
     (`LOG_DOMAIN_F64`, `BOUNDS_3D`, auto-scheduled to 4x64 NEON CPU & Apple M3 Pro Metal GPU!).
  7. `flash_attn_causal_bwd_f32`: Zero-O(T^2)-memory causal FlashAttention-2 backward computing
     `dQ, dK, dV` from `(Q, K, V, O, LSE, dO)` (`BOUNDS_3D`, `PAR_RACE_FREE dq/dk/dv AXIS d0`).
"""

from nytro import (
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
    exp,
    f32,
    i64,
    log,
    prange,
    requires,
    rows,
    sqrt,
    tanh,
    verified,
)


@verified
def rmsnorm_2d_fwd_f32(
    x: Slice2D[f32],
    w: Slice[f32],
    out: MutSlice2D[f32],
    rstd: MutSlice[f32],
    eps: f32,
) -> i64:
    """Verified multi-core 2D RMSNorm forward saving inverse RMS `rstd[i]` for backward."""
    requires(rows(x) >= 1)
    requires(cols(x) >= 1)
    requires(len(w) == cols(x))
    requires(rows(out) == rows(x))
    requires(cols(out) == cols(x))
    requires(len(rstd) == rows(x))
    requires(eps > 0.0)

    r: i64 = rows(x)
    c: i64 = cols(x)
    for i in prange(0, r):
        s: f32 = f32(0.0)
        for j in range(0, c):
            v: f32 = x[i, j]
            s = s + v * v
        inv: f32 = f32(1.0) / sqrt(s / f32(c) + eps)
        rstd[i] = inv
        for j in range(0, c):
            out[i, j] = x[i, j] * inv * w[j]
    return r


@verified
def rmsnorm_2d_bwd_dx_f32(
    dy: Slice2D[f32],
    x: Slice2D[f32],
    w: Slice[f32],
    rstd: Slice[f32],
    dx: MutSlice2D[f32],
) -> i64:
    """Verified multi-core 2D RMSNorm input gradient `dX`."""
    requires(rows(x) >= 1)
    requires(cols(x) >= 1)
    requires(rows(dy) == rows(x))
    requires(cols(dy) == cols(x))
    requires(len(w) == cols(x))
    requires(len(rstd) == rows(x))
    requires(rows(dx) == rows(x))
    requires(cols(dx) == cols(x))

    r: i64 = rows(x)
    c: i64 = cols(x)
    inv_c: f32 = f32(1.0) / f32(c)
    for i in prange(0, r):
        ri: f32 = rstd[i]
        dot_wx: f32 = f32(0.0)
        for j in range(0, c):
            dot_wx = dot_wx + dy[i, j] * w[j] * x[i, j]
        coeff: f32 = ri * ri * dot_wx * inv_c
        for j in range(0, c):
            dx[i, j] = ri * (dy[i, j] * w[j] - x[i, j] * coeff)
    return r


@verified
def rmsnorm_2d_bwd_dw_f32(
    dy: Slice2D[f32],
    x: Slice2D[f32],
    rstd: Slice[f32],
    dw: MutSlice[f32],
) -> i64:
    """Verified atomic-free column-parallel 2D RMSNorm weight gradient `dW`."""
    requires(rows(x) >= 1)
    requires(cols(x) >= 1)
    requires(rows(dy) == rows(x))
    requires(cols(dy) == cols(x))
    requires(len(rstd) == rows(x))
    requires(len(dw) == cols(x))

    r: i64 = rows(x)
    c: i64 = cols(x)
    for j in prange(0, c):
        acc: f32 = f32(0.0)
        for i in range(0, r):
            acc = acc + dy[i, j] * x[i, j] * rstd[i]
        dw[j] = acc
    return c


@verified
def gelu_tanh_bwd_f32(
    x: Slice[f32],
    dy: Slice[f32],
    dx: MutSlice[f32],
) -> i64:
    """Verified multi-core exact tanh-GELU backward (`dX`)."""
    requires(len(x) >= 1)
    requires(len(dy) == len(x))
    requires(len(dx) == len(x))

    n: i64 = len(x)
    c0: f32 = f32(0.7978845608028654)
    c1: f32 = f32(0.044715)
    c3: f32 = f32(0.134145)
    half_c: f32 = f32(0.5)
    one: f32 = f32(1.0)
    for i in prange(0, n):
        v: f32 = x[i]
        v2: f32 = v * v
        u: f32 = c0 * (v + c1 * v2 * v)
        t: f32 = tanh(u)
        sech2: f32 = one - t * t
        du: f32 = c0 * (one + c3 * v2)
        dgelu: f32 = half_c * (one + t) + half_c * v * sech2 * du
        dx[i] = dy[i] * dgelu
    return n


@verified
def log_softmax_2d_bwd_f32(
    dy: Slice2D[f32],
    y: Slice2D[f32],
    dx: MutSlice2D[f32],
) -> i64:
    """Verified multi-core 2D Log-Softmax backward (`dX = dY - exp(Y) * sum(dY)`)."""
    requires(rows(y) >= 1)
    requires(cols(y) >= 1)
    requires(rows(dy) == rows(y))
    requires(cols(dy) == cols(y))
    requires(rows(dx) == rows(y))
    requires(cols(dx) == cols(y))

    r: i64 = rows(y)
    c: i64 = cols(y)
    for i in prange(0, r):
        s: f32 = f32(0.0)
        for j in range(0, c):
            s = s + dy[i, j]
        for j in range(0, c):
            dx[i, j] = dy[i, j] - exp(y[i, j]) * s
    return r


@verified
def flash_attn_causal_fwd_lse_f32(
    q: Slice3D[f32],
    k: Slice3D[f32],
    v: Slice3D[f32],
    out: MutSlice3D[f32],
    lse: MutSlice2D[f32],
    scale: f32,
) -> i64:
    """Verified FlashAttention-2 forward saving `lse[h, i] = m_i + log(l_i)` for backward."""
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
    requires(rows(lse) == dim0(q))
    requires(cols(lse) == dim1(q))
    requires(scale > 0.0)

    heads: i64 = dim0(q)
    seq_len: i64 = dim1(q)
    head_dim: i64 = dim2(q)

    for h in prange(0, heads):
        for i in range(0, seq_len):
            s0: f32 = f32(0.0)
            for d in range(0, head_dim):
                s0 += q[h, i, d] * k[h, 0, d]
            m_i: f32 = s0 * scale
            l_i: f32 = f32(1.0)
            for d in range(0, head_dim):
                out[h, i, d] = v[h, 0, d]

            for j in range(1, i + 1):
                s: f32 = f32(0.0)
                for d in range(0, head_dim):
                    s += q[h, i, d] * k[h, j, d]
                s = s * scale
                m_new: f32 = max(m_i, s)
                alpha: f32 = exp(m_i - m_new)
                p: f32 = exp(s - m_new)
                l_i = l_i * alpha + p
                m_i = m_new
                for d in range(0, head_dim):
                    out[h, i, d] = out[h, i, d] * alpha + p * v[h, j, d]

            inv_l: f32 = f32(1.0) / max(l_i, f32(1.0))
            for d in range(0, head_dim):
                out[h, i, d] = out[h, i, d] * inv_l
            lse[h, i] = m_i + log(max(l_i, f32(1.0)))

    return heads


@verified
def flash_attn_causal_bwd_f32(
    q: Slice3D[f32],
    k: Slice3D[f32],
    v: Slice3D[f32],
    out: Slice3D[f32],
    lse: Slice2D[f32],
    dout: Slice3D[f32],
    dq: MutSlice3D[f32],
    dk: MutSlice3D[f32],
    dv: MutSlice3D[f32],
    scale: f32,
) -> i64:
    """Verified Zero-O(T^2)-Memory Causal FlashAttention-2 Backward (`dQ, dK, dV`)."""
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
    requires(rows(lse) == dim0(q))
    requires(cols(lse) == dim1(q))
    requires(dim0(dout) == dim0(q))
    requires(dim1(dout) == dim1(q))
    requires(dim2(dout) == dim2(q))
    requires(dim0(dq) == dim0(q))
    requires(dim1(dq) == dim1(q))
    requires(dim2(dq) == dim2(q))
    requires(dim0(dk) == dim0(q))
    requires(dim1(dk) == dim1(q))
    requires(dim2(dk) == dim2(q))
    requires(dim0(dv) == dim0(q))
    requires(dim1(dv) == dim1(q))
    requires(dim2(dv) == dim2(q))
    requires(scale > 0.0)

    heads: i64 = dim0(q)
    seq_len: i64 = dim1(q)
    head_dim: i64 = dim2(q)

    for h in prange(0, heads):
        # Zero dk/dv for this head (disjoint across heads -> zero race!)
        for j in range(0, seq_len):
            for d in range(0, head_dim):
                dk[h, j, d] = f32(0.0)
                dv[h, j, d] = f32(0.0)

        for i in range(0, seq_len):
            # FlashAttention-2 D_i = sum_d dO[h, i, d] * O[h, i, d]
            di_val: f32 = f32(0.0)
            for d in range(0, head_dim):
                di_val = di_val + dout[h, i, d] * out[h, i, d]
                dq[h, i, d] = f32(0.0)

            lse_i: f32 = lse[h, i]
            # Causal recomputation j in 0..=i (0 <= j <= i < seq_len proved!)
            for j in range(0, i + 1):
                s: f32 = f32(0.0)
                dp: f32 = f32(0.0)
                for d in range(0, head_dim):
                    s = s + q[h, i, d] * k[h, j, d]
                    dp = dp + dout[h, i, d] * v[h, j, d]
                p: f32 = exp(s * scale - lse_i)
                ds: f32 = p * (dp - di_val) * scale
                for d in range(0, head_dim):
                    dq[h, i, d] = dq[h, i, d] + ds * k[h, j, d]
                    dk[h, j, d] = dk[h, j, d] + ds * q[h, i, d]
                    dv[h, j, d] = dv[h, j, d] + p * dout[h, i, d]

    return heads
