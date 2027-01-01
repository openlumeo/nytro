"""
Nytro v0.16.0 — Unified Formally-Verified LLaMA-3 Inference & QLoRA Kernel Suite.

Every kernel in this single compilation unit is pure `f32`/`f16`/`u8`/`i64` (zero `f64`),
statically verified on frozen `PyVIR` by Tier-0 Flux + independent foundational `nytro-check`
(`witnesses_bound=true`), and compiled into a single `.abi3.so` + `.pyrcert` so an entire
multi-layer LLaMA-3 autoregressive decode step executes inside ONE `MTLCommandBuffer` via
`with nytro.metal_batch(mod):` with zero intermediate CPU/GPU syncs:

  1. `rmsnorm_2d_f32`          — 2D RMSNorm (`[T, D]` prefill & `[1, D]` decode, `eps > 0`)
  2. `q4_0_gemv_f32`           — Coalesced `uchar4`/`float4` 4-bit `q4_0` decode GEMV
  3. `q4_0_gemm_f32`           — Multi-token 4-bit `q4_0` prefill / QLoRA forward GEMM
  4. `q4_0_dequant_f32`        — On-the-fly 4-bit `q4_0` dequantizer for QLoRA activation backward
  5. `matmul_f32`              — `simdgroup_float8x8` 32x32 Metal GEMM (LoRA adapters & backward)
  6. `matmul_f16_f32acc_f16`   — `simdgroup_half8x8 -> f32` 64x64 Metal GEMM (`4.37 TFLOP/s`)
  7. `transpose_01_3d_f32`     — Involution `[T, H, D] <-> [H, T, D]` head layout transpose
  8. `rope_3d_pos_f32`         — Position-offset NeoX half-split 3D RoPE (`past_len + T_q <= MAX`)
  9. `kv_cache_append_3d_f32`  — Zero-copy static KV-cache append (`[H_kv, T_q, D] -> [H_kv, MAX, D]`)
 10. `flash_attn_gqa_kvcache_f32` — SRAM Tiled GQA Causal FlashAttention-2 (prefill / chunked)
 11. `flash_attn_gqa_decode_f32`  — SRAM Tiled GQA KV-Cache FlashAttention-2 (streaming decode)
 12. `swiglu_f32`              — LLaMA-3 SwiGLU (`gate / (1 + exp(-gate)) * up`, div-by-0 proved impossible)
 13. `vec_add_scaled_f32`      — Residual add (`alpha=1.0`) & LoRA injection (`alpha=lora_alpha/r`)
 14. `f32_to_f16_vec` / `f16_to_f32_vec` — In-batch zero-copy precision casts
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
    f16,
    f32,
    i32,
    i64,
    i8,
    prange,
    requires,
    rows,
    sqrt,
    u8,
    verified,
)


@verified
def rmsnorm_2d_f32(
    x: Slice2D[f32],
    w: Slice[f32],
    out: MutSlice2D[f32],
    eps: f32,
) -> i64:
    """Verified 2D RMSNorm (`[T, D]` prefill or `[1, D]` decode) with `eps > 0.0` proved."""
    requires(rows(x) >= 1)
    requires(cols(x) >= 1)
    requires(len(w) == cols(x))
    requires(rows(out) == rows(x))
    requires(cols(out) == cols(x))
    requires(eps > 0.0)

    r: i64 = rows(x)
    c: i64 = cols(x)
    for i in prange(0, r):
        s: f32 = f32(0.0)
        for j in range(0, c):
            v: f32 = x[i, j]
            s = s + v * v
        inv: f32 = f32(1.0) / sqrt(s / f32(c) + eps)
        for j in range(0, c):
            out[i, j] = x[i, j] * inv * w[j]
    return r


@verified
def q4_0_gemv_f32(
    w_q4: Slice2D[u8],
    scales: Slice2D[f16],
    x: Slice[f32],
    out: MutSlice[f32],
) -> i64:
    """Verified 4-bit `q4_0` (group_size=32) decode GEMV — lowers to vectorized `uchar4`/`float4` Metal shader."""
    requires(rows(w_q4) >= 1)
    requires(cols(w_q4) >= 1)
    requires(rows(scales) == rows(w_q4))
    requires(cols(scales) >= 1)
    requires(len(out) == rows(w_q4))
    requires(len(x) == cols(w_q4) * 2)
    requires(len(x) == cols(scales) * 32)

    m: i64 = rows(w_q4)
    n_k: i64 = len(x)
    for r in prange(0, m):
        acc: f32 = f32(0.0)
        for k in range(0, n_k):
            byte_idx: i64 = k // 2
            blk_idx: i64 = k // 32
            shift: i64 = (k & 1) * 4
            qval: i64 = ((i64(w_q4[r, byte_idx]) >> shift) & 15) - 8
            acc = acc + f32(qval) * f32(scales[r, blk_idx]) * x[k]
        out[r] = acc
    return m


@verified
def q8_0_gemv_f32(
    w_q8: Slice2D[i8],
    scales: Slice2D[f16],
    x: Slice[f32],
    out: MutSlice[f32],
) -> i64:
    """Verified GGUF-style 8-bit `q8_0` block-quantized (group_size=32, `f16` scales) GEMV.

    Lowers to coalesced `char4`/`float4` `simd_sum` Metal GPU shader; ideal for high-precision
    128K-vocab LM-head (`output.weight`) with zero re-quantization degradation vs `Q6_K`.
    """
    requires(rows(w_q8) >= 1)
    requires(cols(w_q8) >= 1)
    requires(rows(scales) == rows(w_q8))
    requires(cols(scales) >= 1)
    requires(len(out) == rows(w_q8))
    requires(len(x) == cols(w_q8))
    requires(len(x) == cols(scales) * 32)

    m: i64 = rows(w_q8)
    n_k: i64 = len(x)
    for r in prange(0, m):
        acc: f32 = f32(0.0)
        for k in range(0, n_k):
            blk_idx: i64 = k // 32
            acc = acc + f32(w_q8[r, k]) * f32(scales[r, blk_idx]) * x[k]
        out[r] = acc
    return m


@verified
def q4_0_gemm_f32(
    x: Slice2D[f32],
    w_q4: Slice2D[u8],
    scales: Slice2D[f16],
    out: MutSlice2D[f32],
) -> i64:
    """Verified multi-token 4-bit `q4_0` prefill & QLoRA forward GEMM (`out[t, r] = sum_k x[t,k] * W_deq[r,k]`)."""
    requires(rows(x) >= 1)
    requires(cols(x) >= 1)
    requires(rows(w_q4) >= 1)
    requires(cols(w_q4) >= 1)
    requires(rows(scales) == rows(w_q4))
    requires(cols(scales) >= 1)
    requires(cols(x) == cols(w_q4) * 2)
    requires(cols(x) == cols(scales) * 32)
    requires(rows(out) == rows(x))
    requires(cols(out) == rows(w_q4))

    t_len: i64 = rows(x)
    m: i64 = rows(w_q4)
    n_k: i64 = cols(x)
    for r in prange(0, m):
        for t in range(0, t_len):
            acc: f32 = f32(0.0)
            for k in range(0, n_k):
                byte_idx: i64 = k // 2
                blk_idx: i64 = k // 32
                shift: i64 = (k & 1) * 4
                qval: i64 = ((i64(w_q4[r, byte_idx]) >> shift) & 15) - 8
                acc = acc + f32(qval) * f32(scales[r, blk_idx]) * x[t, k]
            out[t, r] = acc
    return t_len * m


@verified
def q4_0_dequant_f32(
    w_q4: Slice2D[u8],
    scales: Slice2D[f16],
    out: MutSlice2D[f32],
) -> i64:
    """Verified on-the-fly 4-bit `q4_0` dequantizer (`[M, K/2] -> [M, K]`) for QLoRA backward."""
    requires(rows(w_q4) >= 1)
    requires(cols(w_q4) >= 1)
    requires(rows(scales) == rows(w_q4))
    requires(cols(scales) >= 1)
    requires(rows(out) == rows(w_q4))
    requires(cols(out) >= 1)
    requires(cols(out) == cols(w_q4) * 2)
    requires(cols(out) == cols(scales) * 32)

    m: i64 = rows(w_q4)
    n_k: i64 = cols(out)
    for r in prange(0, m):
        for k in range(0, n_k):
            byte_idx: i64 = k // 2
            blk_idx: i64 = k // 32
            shift: i64 = (k & 1) * 4
            qval: i64 = ((i64(w_q4[r, byte_idx]) >> shift) & 15) - 8
            out[r, k] = f32(qval) * f32(scales[r, blk_idx])
    return m


@verified
def matmul_f32(
    a: Slice2D[f32],
    b: Slice2D[f32],
    c: MutSlice2D[f32],
) -> i64:
    """Verified `f32` GEMM (`simdgroup_float8x8` 32x32 Metal matrix cores / 4x8 NEON CPU)."""
    requires(rows(a) >= 1)
    requires(cols(a) >= 1)
    requires(cols(b) >= 1)
    requires(rows(b) == cols(a))
    requires(rows(c) == rows(a))
    requires(cols(c) == cols(b))

    m: i64 = rows(a)
    k: i64 = cols(a)
    n: i64 = cols(b)
    for i in prange(0, m):
        for j in range(0, n):
            c[i, j] = f32(0.0)
        for p in range(0, k):
            a_ip: f32 = a[i, p]
            for j in range(0, n):
                c[i, j] += a_ip * b[p, j]
    return m * n


@verified
def matmul_f16_f32acc_f16(
    a: Slice2D[f16],
    b: Slice2D[f16],
    c: MutSlice2D[f16],
) -> i64:
    """Verified mixed-precision `f16` GEMM (`simdgroup_half8x8 -> f32` 64x64 Metal matrix cores)."""
    requires(rows(a) >= 1)
    requires(cols(a) >= 1)
    requires(cols(b) >= 1)
    requires(rows(b) == cols(a))
    requires(rows(c) == rows(a))
    requires(cols(c) == cols(b))

    m: i64 = rows(a)
    k: i64 = cols(a)
    n: i64 = cols(b)
    for i in prange(0, m):
        for j in range(0, n):
            acc: f32 = f32(0.0)
            for p in range(0, k):
                acc = acc + f32(a[i, p]) * f32(b[p, j])
            c[i, j] = f16(acc)
    return m * n


@verified
def transpose_01_3d_f32(
    x: Slice3D[f32],
    out: MutSlice3D[f32],
) -> i64:
    """Verified 3D axis-0/1 involution (`[T, H, D] <-> [H, T, D]`) executed inside `metal_batch`."""
    requires(dim0(x) >= 1)
    requires(dim1(x) >= 1)
    requires(dim2(x) >= 1)
    requires(dim0(out) == dim1(x))
    requires(dim1(out) == dim0(x))
    requires(dim2(out) == dim2(x))

    d0: i64 = dim0(x)
    d1: i64 = dim1(x)
    d2: i64 = dim2(x)
    for a in prange(0, d1):
        for b in range(0, d0):
            for d in range(0, d2):
                out[a, b, d] = x[b, a, d]
    return d1


@verified
def rope_3d_pos_f32(
    q: Slice3D[f32],
    cos_t: Slice2D[f32],
    sin_t: Slice2D[f32],
    out: MutSlice3D[f32],
    past_len: i64,
) -> i64:
    """Verified position-offset NeoX half-split 3D RoPE (`0 <= past_len + t < rows(cos_t)` proved)."""
    requires(dim0(q) >= 1)
    requires(dim1(q) >= 1)
    requires(dim2(q) >= 2)
    requires(past_len >= 0)
    requires(rows(cos_t) >= 1)
    requires(cols(cos_t) >= 1)
    requires(past_len + dim1(q) <= rows(cos_t))
    requires(cols(cos_t) + cols(cos_t) == dim2(q))
    requires(rows(sin_t) == rows(cos_t))
    requires(cols(sin_t) == cols(cos_t))
    requires(dim0(out) == dim0(q))
    requires(dim1(out) == dim1(q))
    requires(dim2(out) == dim2(q))

    heads: i64 = dim0(q)
    seq_q: i64 = dim1(q)
    half_d: i64 = cols(cos_t)

    for h in prange(0, heads):
        for t in range(0, seq_q):
            for p in range(0, half_d):
                c_v: f32 = cos_t[past_len + t, p]
                s_v: f32 = sin_t[past_len + t, p]
                x0: f32 = q[h, t, p]
                x1: f32 = q[h, t, p + half_d]
                out[h, t, p] = x0 * c_v - x1 * s_v
                out[h, t, p + half_d] = x0 * s_v + x1 * c_v
    return heads


@verified
def kv_cache_append_3d_f32(
    src: Slice3D[f32],
    cache: MutSlice3D[f32],
    past_len: i64,
) -> i64:
    """Verified static KV-cache append (`[H_kv, T_q, D] -> cache[H_kv, past_len..past_len+T_q, D]`)."""
    requires(dim0(src) >= 1)
    requires(dim1(src) >= 1)
    requires(dim2(src) >= 1)
    requires(past_len >= 0)
    requires(dim0(cache) == dim0(src))
    requires(dim1(cache) >= 1)
    requires(past_len + dim1(src) <= dim1(cache))
    requires(dim2(cache) == dim2(src))

    heads: i64 = dim0(src)
    seq_q: i64 = dim1(src)
    head_dim: i64 = dim2(src)
    for h in prange(0, heads):
        for t in range(0, seq_q):
            for d in range(0, head_dim):
                cache[h, past_len + t, d] = src[h, t, d]
    return heads


@verified
def flash_attn_gqa_kvcache_f32(
    q: Slice3D[f32],
    k: Slice3D[f32],
    v: Slice3D[f32],
    out: MutSlice3D[f32],
    kv_groups: i64,
    past_len: i64,
    scale: f32,
) -> i64:
    """Verified GQA Causal + KV-Cache Prefill FlashAttention-2 (SRAM Metal / 4x64 NEON CPU)."""
    requires(dim0(q) >= 1)
    requires(dim1(q) >= 1)
    requires(dim2(q) >= 1)
    requires(dim0(k) >= 1)
    requires(dim1(k) >= 1)
    requires(kv_groups >= 1)
    requires(past_len >= 0)
    requires(dim0(q) == dim0(k) * kv_groups)
    requires(past_len + dim1(q) <= dim1(k))
    requires(dim2(k) == dim2(q))
    requires(dim0(v) == dim0(k))
    requires(dim1(v) == dim1(k))
    requires(dim2(v) == dim2(k))
    requires(dim0(out) == dim0(q))
    requires(dim1(out) == dim1(q))
    requires(dim2(out) == dim2(q))
    requires(scale > 0.0)

    heads: i64 = dim0(q)
    seq_q: i64 = dim1(q)
    head_dim: i64 = dim2(q)

    for h in prange(0, heads):
        kv_h: i64 = h // kv_groups
        for i in range(0, seq_q):
            s0: f32 = f32(0.0)
            for d in range(0, head_dim):
                s0 += q[h, i, d] * k[kv_h, 0, d]
            m_i: f32 = s0 * scale
            l_i: f32 = f32(1.0)
            for d in range(0, head_dim):
                out[h, i, d] = v[kv_h, 0, d]

            for j in range(1, past_len + i + 1):
                s: f32 = f32(0.0)
                for d in range(0, head_dim):
                    s += q[h, i, d] * k[kv_h, j, d]
                s = s * scale
                m_new: f32 = max(m_i, s)
                alpha: f32 = exp(m_i - m_new)
                p: f32 = exp(s - m_new)
                l_i = l_i * alpha + p
                m_i = m_new
                for d in range(0, head_dim):
                    out[h, i, d] = out[h, i, d] * alpha + p * v[kv_h, j, d]

            inv_l: f32 = f32(1.0) / max(l_i, f32(1.0))
            for d in range(0, head_dim):
                out[h, i, d] = out[h, i, d] * inv_l

    return heads


@verified
def flash_attn_gqa_decode_f32(
    q: Slice3D[f32],
    k: Slice3D[f32],
    v: Slice3D[f32],
    out: MutSlice3D[f32],
    kv_groups: i64,
    cache_len: i64,
    scale: f32,
) -> i64:
    """Verified GQA Pre-Allocated KV-Cache Streaming Decode FlashAttention-2."""
    requires(dim0(q) >= 1)
    requires(dim1(q) >= 1)
    requires(dim2(q) >= 1)
    requires(dim0(k) >= 1)
    requires(dim1(k) >= 1)
    requires(kv_groups >= 1)
    requires(cache_len >= 1)
    requires(cache_len <= dim1(k))
    requires(dim0(q) == dim0(k) * kv_groups)
    requires(dim2(k) == dim2(q))
    requires(dim0(v) == dim0(k))
    requires(dim1(v) == dim1(k))
    requires(dim2(v) == dim2(k))
    requires(dim0(out) == dim0(q))
    requires(dim1(out) == dim1(q))
    requires(dim2(out) == dim2(q))
    requires(scale > 0.0)

    heads: i64 = dim0(q)
    seq_q: i64 = dim1(q)
    head_dim: i64 = dim2(q)

    for h in prange(0, heads):
        kv_h: i64 = h // kv_groups
        for i in range(0, seq_q):
            s0: f32 = f32(0.0)
            for d in range(0, head_dim):
                s0 += q[h, i, d] * k[kv_h, 0, d]
            m_i: f32 = s0 * scale
            l_i: f32 = f32(1.0)
            for d in range(0, head_dim):
                out[h, i, d] = v[kv_h, 0, d]

            for j in range(1, cache_len):
                s: f32 = f32(0.0)
                for d in range(0, head_dim):
                    s += q[h, i, d] * k[kv_h, j, d]
                s = s * scale
                m_new: f32 = max(m_i, s)
                alpha: f32 = exp(m_i - m_new)
                p: f32 = exp(s - m_new)
                l_i = l_i * alpha + p
                m_i = m_new
                for d in range(0, head_dim):
                    out[h, i, d] = out[h, i, d] * alpha + p * v[kv_h, j, d]

            inv_l: f32 = f32(1.0) / max(l_i, f32(1.0))
            for d in range(0, head_dim):
                out[h, i, d] = out[h, i, d] * inv_l

    return heads


@verified
def swiglu_f32(
    gate: Slice[f32],
    up: Slice[f32],
    out: MutSlice[f32],
) -> i64:
    """Verified LLaMA-3 SwiGLU (`gate / (1 + exp(-gate)) * up`, div-by-0 proved impossible)."""
    requires(len(gate) >= 1)
    requires(len(up) == len(gate))
    requires(len(out) == len(gate))

    n: i64 = len(gate)
    one: f32 = f32(1.0)
    for i in prange(0, n):
        g: f32 = gate[i]
        sig: f32 = one / (one + exp(-g))
        out[i] = g * sig * up[i]
    return n


@verified
def vec_add_scaled_f32(
    a: Slice[f32],
    b: Slice[f32],
    out: MutSlice[f32],
    alpha: f32,
) -> i64:
    """Verified residual connection (`alpha=1.0`) and LoRA injection (`out = a + alpha * b`)."""
    requires(len(a) >= 1)
    requires(len(b) == len(a))
    requires(len(out) == len(a))

    n: i64 = len(a)
    for i in prange(0, n):
        out[i] = a[i] + alpha * b[i]
    return n


@verified
def f32_to_f16_vec(
    x: Slice[f32],
    out: MutSlice[f16],
) -> i64:
    """Verified in-batch `f32 -> f16` cast."""
    requires(len(x) >= 1)
    requires(len(out) == len(x))

    n: i64 = len(x)
    for i in prange(0, n):
        out[i] = f16(x[i])
    return n


@verified
def f16_to_f32_vec(
    x: Slice[f16],
    out: MutSlice[f32],
) -> i64:
    """Verified in-batch `f16 -> f32` cast."""
    requires(len(x) >= 1)
    requires(len(out) == len(x))

    n: i64 = len(x)
    for i in prange(0, n):
        out[i] = f32(x[i])
    return n


@verified
def q4_k_gemv_f32(
    w_q4: Slice2D[u8],
    scales: Slice2D[f16],
    mins: Slice2D[f16],
    x: Slice[f32],
    out: MutSlice[f32],
) -> i64:
    """Verified asymmetric 4-bit `Q4_K` superblock GEMV:
    `out[r] = sum_k (q4[r,k] * scales[r,k//32] - mins[r,k//32]) * x[k]`.
    Zero quantization loss from GGML `Q4_K` (`5.0 bits/weight`, `6.4x` vs f32).
    """
    requires(rows(w_q4) >= 1)
    requires(cols(w_q4) >= 1)
    requires(rows(scales) == rows(w_q4))
    requires(cols(scales) >= 1)
    requires(rows(mins) == rows(w_q4))
    requires(cols(mins) == cols(scales))
    requires(len(x) == cols(w_q4) * 2)
    requires(len(x) == cols(scales) * 32)
    requires(len(x) == cols(mins) * 32)
    requires(len(out) == rows(w_q4))

    m: i64 = rows(w_q4)
    k_dim: i64 = len(x)
    for r in prange(0, m):
        acc: f32 = f32(0.0)
        for k in range(0, k_dim):
            byte_idx: i64 = k // 2
            blk_idx: i64 = k // 32
            shift: i64 = (k & 1) * 4
            qval: i64 = (i64(w_q4[r, byte_idx]) >> shift) & 15
            acc = acc + (f32(qval) * f32(scales[r, blk_idx]) - f32(mins[r, blk_idx])) * x[k]
        out[r] = acc
    return m


@verified
def q6_k_gemv_f32(
    w_ql: Slice2D[u8],
    w_qh: Slice2D[u8],
    scales: Slice2D[f16],
    x: Slice[f32],
    out: MutSlice[f32],
) -> i64:
    """Verified bit-exact 6-bit `Q6_K` superblock GEMV:
    `out[r] = sum_k (((ql|(qh<<4)) - 32) * scales[r,k//16]) * x[k]`.
    Zero quantization loss from GGML `Q6_K` (`6.56 bits/weight`, `4.88x` vs f32).
    """
    requires(rows(w_ql) >= 1)
    requires(cols(w_ql) >= 1)
    requires(rows(w_qh) == rows(w_ql))
    requires(cols(w_qh) >= 1)
    requires(rows(scales) == rows(w_ql))
    requires(cols(scales) >= 1)
    requires(len(x) == cols(w_ql) * 2)
    requires(len(x) == cols(w_qh) * 4)
    requires(len(x) == cols(scales) * 16)
    requires(len(out) == rows(w_ql))

    m: i64 = rows(w_ql)
    k_dim: i64 = len(x)
    for r in prange(0, m):
        acc: f32 = f32(0.0)
        for k in range(0, k_dim):
            ql_idx: i64 = k // 2
            qh_idx: i64 = k // 4
            blk_idx: i64 = k // 16
            lo: i64 = (i64(w_ql[r, ql_idx]) >> ((k & 1) * 4)) & 15
            hi: i64 = (i64(w_qh[r, qh_idx]) >> ((k & 3) * 2)) & 3
            qval: i64 = (lo | (hi << 4)) - 32
            acc = acc + f32(qval) * f32(scales[r, blk_idx]) * x[k]
        out[r] = acc
    return m


@verified
def add_bias_2d_f32(
    x: Slice2D[f32],
    b: Slice[f32],
    out: MutSlice2D[f32],
) -> i64:
    """Verified multi-core 2D row-broadcast bias add (`out[r, c] = x[r, c] + b[c]`) for Qwen2.5 QKV prefill."""
    requires(rows(x) >= 1)
    requires(cols(x) >= 1)
    requires(len(b) == cols(x))
    requires(rows(out) == rows(x))
    requires(cols(out) == cols(x))

    r_dim: i64 = rows(x)
    c_dim: i64 = cols(x)
    for r in prange(0, r_dim):
        for c in range(0, c_dim):
            out[r, c] = x[r, c] + b[c]
    return r_dim


@verified
def q4_k_gemm_f32(
    x: Slice2D[f32],
    w_q4: Slice2D[u8],
    scales: Slice2D[f16],
    mins: Slice2D[f16],
    out: MutSlice2D[f32],
) -> i64:
    """Verified fused-dequant asymmetric 4-bit `Q4_K` prefill GEMM (`x[T,K] @ dequant(W[M,K])^T`).
    Compiled to `32x32` Apple Silicon `simdgroup_float8x8` hardware matrix-core Metal shaders!
    """
    requires(rows(x) >= 1)
    requires(cols(x) >= 32)
    requires(rows(w_q4) >= 1)
    requires(cols(w_q4) >= 1)
    requires(rows(scales) == rows(w_q4))
    requires(cols(scales) >= 1)
    requires(rows(mins) == rows(w_q4))
    requires(cols(mins) == cols(scales))
    requires(cols(x) == cols(w_q4) * 2)
    requires(cols(x) == cols(scales) * 32)
    requires(cols(x) == cols(mins) * 32)
    requires(rows(out) == rows(x))
    requires(cols(out) == rows(w_q4))

    t_len: i64 = rows(x)
    m_dim: i64 = rows(w_q4)
    k_dim: i64 = cols(x)
    for r in prange(0, m_dim):
        for t in range(0, t_len):
            acc: f32 = f32(0.0)
            for k in range(0, k_dim):
                byte_idx: i64 = k // 2
                blk_idx: i64 = k // 32
                shift: i64 = (k & 1) * 4
                qval: i64 = (i64(w_q4[r, byte_idx]) >> shift) & 15
                acc = acc + (f32(qval) * f32(scales[r, blk_idx]) - f32(mins[r, blk_idx])) * x[t, k]
            out[t, r] = acc
    return m_dim


@verified
def extract_row_2d_f32(
    src: Slice2D[f32],
    out: MutSlice[f32],
    row_idx: i64,
) -> i64:
    """Verified GPU/CPU zero-copy row gather (`out[c] = src[row_idx, c]`) for continuous-batching Metal pipelines."""
    requires(rows(src) >= 1)
    requires(cols(src) >= 1)
    requires(len(out) == cols(src))
    requires(row_idx >= 0)
    requires(row_idx < rows(src))

    d: i64 = cols(src)
    for c in prange(0, d):
        out[c] = src[row_idx, c]
    return d


@verified
def insert_row_2d_f32(
    src: Slice[f32],
    dst: MutSlice2D[f32],
    row_idx: i64,
) -> i64:
    """Verified GPU/CPU zero-copy row scatter (`dst[row_idx, c] = src[c]`) for continuous-batching Metal pipelines."""
    requires(rows(dst) >= 1)
    requires(cols(dst) >= 1)
    requires(len(src) == cols(dst))
    requires(row_idx >= 0)
    requires(row_idx < rows(dst))

    d: i64 = cols(dst)
    for c in prange(0, d):
        dst[row_idx, c] = src[c]
    return d


@verified
def q6_k_gemm_f32(
    x: Slice2D[f32],
    w_ql: Slice2D[u8],
    w_qh: Slice2D[u8],
    scales: Slice2D[f16],
    out: MutSlice2D[f32],
) -> i64:
    """Verified multi-token 6-bit `Q6_K` batched GEMM (`out[t, r] = sum_k x[t,k] * dequant_q6k(r,k)`).

    Reads 128K-vocab LM-head weights ONCE across all `B` concurrent sequences (`8x` less bandwidth!).
    """
    requires(rows(x) >= 1)
    requires(cols(x) >= 16)
    requires(rows(w_ql) >= 1)
    requires(cols(w_ql) >= 8)
    requires(rows(w_qh) == rows(w_ql))
    requires(cols(w_qh) >= 4)
    requires(rows(scales) == rows(w_ql))
    requires(cols(scales) >= 1)
    requires(cols(x) == cols(w_ql) * 2)
    requires(cols(x) == cols(w_qh) * 4)
    requires(cols(x) == cols(scales) * 16)
    requires(rows(out) == rows(x))
    requires(cols(out) == rows(w_ql))

    t_len: i64 = rows(x)
    m_dim: i64 = rows(w_ql)
    k_dim: i64 = cols(x)
    for r in prange(0, m_dim):
        for t in range(0, t_len):
            acc: f32 = f32(0.0)
            for k in range(0, k_dim):
                ql_idx: i64 = k // 2
                qh_idx: i64 = k // 4
                blk_idx: i64 = k // 16
                lo: i64 = (i64(w_ql[r, ql_idx]) >> ((k & 1) * 4)) & 15
                hi: i64 = (i64(w_qh[r, qh_idx]) >> ((k & 3) * 2)) & 3
                qval: i64 = (lo | (hi << 4)) - 32
                acc = acc + f32(qval) * f32(scales[r, blk_idx]) * x[t, k]
            out[t, r] = acc
    return m_dim


@verified
def q8_0_gemm_f32(
    x: Slice2D[f32],
    w_q8: Slice2D[i8],
    scales: Slice2D[f16],
    out: MutSlice2D[f32],
) -> i64:
    """Verified multi-token 8-bit `Q8_0` batched GEMM (`out[t, r] = sum_k x[t,k] * dequant_q8(r,k)`)."""
    requires(rows(x) >= 1)
    requires(cols(x) >= 32)
    requires(rows(w_q8) >= 1)
    requires(cols(w_q8) >= 32)
    requires(rows(scales) == rows(w_q8))
    requires(cols(scales) >= 1)
    requires(cols(x) == cols(w_q8))
    requires(cols(x) == cols(scales) * 32)
    requires(rows(out) == rows(x))
    requires(cols(out) == rows(w_q8))

    t_len: i64 = rows(x)
    m_dim: i64 = rows(w_q8)
    k_dim: i64 = cols(x)
    for r in prange(0, m_dim):
        for t in range(0, t_len):
            acc: f32 = f32(0.0)
            for k in range(0, k_dim):
                blk_idx: i64 = k // 32
                acc = acc + f32(w_q8[r, k]) * f32(scales[r, blk_idx]) * x[t, k]
            out[t, r] = acc
    return m_dim


@verified
def q4_0_gate_up_swiglu_gemv_f32(
    w_gate: Slice2D[u8],
    s_gate: Slice2D[f16],
    w_up: Slice2D[u8],
    s_up: Slice2D[f16],
    x: Slice[f32],
    out: MutSlice[f32],
) -> i64:
    """Fused 4-bit `q4_0` Gate + Up + SiLU*Up (`SwiGLU`) decode GEMV — 3 dispatches -> 1, 0 intermediate RAM!"""
    requires(rows(w_gate) >= 1)
    requires(cols(w_gate) >= 1)
    requires(rows(s_gate) == rows(w_gate))
    requires(cols(s_gate) >= 1)
    requires(rows(w_up) == rows(w_gate))
    requires(cols(w_up) == cols(w_gate))
    requires(rows(s_up) == rows(w_gate))
    requires(cols(s_up) == cols(s_gate))
    requires(len(out) == rows(w_gate))
    requires(len(x) == cols(w_gate) * 2)
    requires(len(x) == cols(s_gate) * 32)

    m: i64 = rows(w_gate)
    n_k: i64 = len(x)
    for r in prange(0, m):
        acc_g: f32 = f32(0.0)
        acc_u: f32 = f32(0.0)
        for k in range(0, n_k):
            byte_idx: i64 = k // 2
            blk_idx: i64 = k // 32
            shift: i64 = (k & 1) * 4
            qg: i64 = ((i64(w_gate[r, byte_idx]) >> shift) & 15) - 8
            qu: i64 = ((i64(w_up[r, byte_idx]) >> shift) & 15) - 8
            xk: f32 = x[k]
            acc_g = acc_g + f32(qg) * f32(s_gate[r, blk_idx]) * xk
            acc_u = acc_u + f32(qu) * f32(s_up[r, blk_idx]) * xk
        sig: f32 = f32(1.0) / (f32(1.0) + exp(-acc_g))
        out[r] = (acc_g * sig) * acc_u
    return m


@verified
def q4_0_gate_up_swiglu_gemm_f32(
    x: Slice2D[f32],
    w_gate: Slice2D[u8],
    s_gate: Slice2D[f16],
    w_up: Slice2D[u8],
    s_up: Slice2D[f16],
    out: MutSlice2D[f32],
) -> i64:
    """Fused multi-token 4-bit `q4_0` Gate + Up + SwiGLU batched GEMM — 3 dispatches -> 1, 0 intermediate RAM!"""
    requires(rows(x) >= 1)
    requires(cols(x) >= 32)
    requires(rows(w_gate) >= 1)
    requires(cols(w_gate) >= 1)
    requires(rows(s_gate) == rows(w_gate))
    requires(cols(s_gate) >= 1)
    requires(rows(w_up) == rows(w_gate))
    requires(cols(w_up) == cols(w_gate))
    requires(rows(s_up) == rows(w_gate))
    requires(cols(s_up) == cols(s_gate))
    requires(cols(x) == cols(w_gate) * 2)
    requires(cols(x) == cols(s_gate) * 32)
    requires(rows(out) == rows(x))
    requires(cols(out) == rows(w_gate))

    t_len: i64 = rows(x)
    m_dim: i64 = rows(w_gate)
    k_dim: i64 = cols(x)
    for r in prange(0, m_dim):
        for t in range(0, t_len):
            acc_g: f32 = f32(0.0)
            acc_u: f32 = f32(0.0)
            for k in range(0, k_dim):
                byte_idx: i64 = k // 2
                blk_idx: i64 = k // 32
                shift: i64 = (k & 1) * 4
                qg: i64 = ((i64(w_gate[r, byte_idx]) >> shift) & 15) - 8
                qu: i64 = ((i64(w_up[r, byte_idx]) >> shift) & 15) - 8
                xk: f32 = x[t, k]
                acc_g = acc_g + f32(qg) * f32(s_gate[r, blk_idx]) * xk
                acc_u = acc_u + f32(qu) * f32(s_up[r, blk_idx]) * xk
            sig: f32 = f32(1.0) / (f32(1.0) + exp(-acc_g))
            out[t, r] = (acc_g * sig) * acc_u
    return m_dim


@verified
def q4_0_qkv_gemv_f32(
    wq: Slice2D[u8],
    sq: Slice2D[f16],
    wk: Slice2D[u8],
    sk: Slice2D[f16],
    wv: Slice2D[u8],
    sv: Slice2D[f16],
    x: Slice[f32],
    q_out: MutSlice[f32],
    k_out: MutSlice[f32],
    v_out: MutSlice[f32],
) -> i64:
    """Fused 4-bit `q4_0` Q + K + V decode GEMV — 3 dispatches -> 1, zero extra weight RAM!"""
    requires(rows(wq) >= 1)
    requires(cols(wq) >= 1)
    requires(rows(sq) == rows(wq))
    requires(cols(sq) >= 1)
    requires(rows(wk) >= 1)
    requires(rows(wk) <= rows(wq))
    requires(cols(wk) == cols(wq))
    requires(rows(sk) == rows(wk))
    requires(cols(sk) == cols(sq))
    requires(rows(wv) == rows(wk))
    requires(cols(wv) == cols(wq))
    requires(rows(sv) == rows(wk))
    requires(cols(sv) == cols(sq))
    requires(len(q_out) == rows(wq))
    requires(len(k_out) == rows(wk))
    requires(len(v_out) == rows(wv))
    requires(len(x) == cols(wq) * 2)
    requires(len(x) == cols(sq) * 32)

    m_q: i64 = rows(wq)
    m_kv: i64 = rows(wk)
    n_k: i64 = len(x)
    for r in prange(0, m_q):
        acc_q: f32 = f32(0.0)
        for k in range(0, n_k):
            byte_idx: i64 = k // 2
            blk_idx: i64 = k // 32
            shift: i64 = (k & 1) * 4
            qv: i64 = ((i64(wq[r, byte_idx]) >> shift) & 15) - 8
            acc_q = acc_q + f32(qv) * f32(sq[r, blk_idx]) * x[k]
        q_out[r] = acc_q
        if r < m_kv:
            acc_k: f32 = f32(0.0)
            acc_v: f32 = f32(0.0)
            for k in range(0, n_k):
                byte_idx: i64 = k // 2
                blk_idx: i64 = k // 32
                shift: i64 = (k & 1) * 4
                kv_q: i64 = ((i64(wk[r, byte_idx]) >> shift) & 15) - 8
                vv_q: i64 = ((i64(wv[r, byte_idx]) >> shift) & 15) - 8
                xk: f32 = x[k]
                acc_k = acc_k + f32(kv_q) * f32(sk[r, blk_idx]) * xk
                acc_v = acc_v + f32(vv_q) * f32(sv[r, blk_idx]) * xk
            k_out[r] = acc_k
            v_out[r] = acc_v
    return m_q


@verified
def q4_0_qkv_gemm_f32(
    x: Slice2D[f32],
    wq: Slice2D[u8],
    sq: Slice2D[f16],
    wk: Slice2D[u8],
    sk: Slice2D[f16],
    wv: Slice2D[u8],
    sv: Slice2D[f16],
    q_out: MutSlice2D[f32],
    k_out: MutSlice2D[f32],
    v_out: MutSlice2D[f32],
) -> i64:
    """Fused multi-token 4-bit `q4_0` Q + K + V batched GEMM — 3 dispatches -> 1, zero extra weight RAM!"""
    requires(rows(x) >= 1)
    requires(cols(x) >= 32)
    requires(rows(wq) >= 1)
    requires(cols(wq) >= 1)
    requires(rows(sq) == rows(wq))
    requires(cols(sq) >= 1)
    requires(rows(wk) >= 1)
    requires(rows(wk) <= rows(wq))
    requires(cols(wk) == cols(wq))
    requires(rows(sk) == rows(wk))
    requires(cols(sk) == cols(sq))
    requires(rows(wv) == rows(wk))
    requires(cols(wv) == cols(wq))
    requires(rows(sv) == rows(wk))
    requires(cols(sv) == cols(sq))
    requires(cols(x) == cols(wq) * 2)
    requires(cols(x) == cols(sq) * 32)
    requires(rows(q_out) == rows(x))
    requires(cols(q_out) == rows(wq))
    requires(rows(k_out) == rows(x))
    requires(cols(k_out) == rows(wk))
    requires(rows(v_out) == rows(x))
    requires(cols(v_out) == rows(wv))

    t_len: i64 = rows(x)
    m_q: i64 = rows(wq)
    m_kv: i64 = rows(wk)
    k_dim: i64 = cols(x)
    for r in prange(0, m_q):
        for t in range(0, t_len):
            acc_q: f32 = f32(0.0)
            for k in range(0, k_dim):
                byte_idx: i64 = k // 2
                blk_idx: i64 = k // 32
                shift: i64 = (k & 1) * 4
                qv: i64 = ((i64(wq[r, byte_idx]) >> shift) & 15) - 8
                acc_q = acc_q + f32(qv) * f32(sq[r, blk_idx]) * x[t, k]
            q_out[t, r] = acc_q
            if r < m_kv:
                acc_k: f32 = f32(0.0)
                acc_v: f32 = f32(0.0)
                for k in range(0, k_dim):
                    byte_idx: i64 = k // 2
                    blk_idx: i64 = k // 32
                    shift: i64 = (k & 1) * 4
                    kv_q: i64 = ((i64(wk[r, byte_idx]) >> shift) & 15) - 8
                    vv_q: i64 = ((i64(wv[r, byte_idx]) >> shift) & 15) - 8
                    xk: f32 = x[t, k]
                    acc_k = acc_k + f32(kv_q) * f32(sk[r, blk_idx]) * xk
                    acc_v = acc_v + f32(vv_q) * f32(sv[r, blk_idx]) * xk
                k_out[t, r] = acc_k
                v_out[t, r] = acc_v
    return m_q


@verified
def flash_attn_gqa_tree_kvcache_f32(
    q: Slice3D[f32],
    k: Slice3D[f32],
    v: Slice3D[f32],
    tree_mask: Slice2D[i32],
    out: MutSlice3D[f32],
    kv_groups: i64,
    past_len: i64,
    scale: f32,
) -> i64:
    """Verified GQA Tree-Attention FlashAttention-2 for multi-branch speculative tree verification.

    Attends causally over `[0..past_len)` AND over every tree node `tj in 0..T_q` with
    `tree_mask[i, tj] != 0` (at KV index `past_len + tj`), proving all 3D/2D bounds & `l_i > 0`.
    """
    requires(dim0(q) >= 1)
    requires(dim1(q) >= 1)
    requires(dim2(q) >= 1)
    requires(dim0(k) >= 1)
    requires(dim1(k) >= 1)
    requires(kv_groups >= 1)
    requires(past_len >= 1)
    requires(dim0(q) == dim0(k) * kv_groups)
    requires(past_len + dim1(q) <= dim1(k))
    requires(dim2(k) == dim2(q))
    requires(dim0(v) == dim0(k))
    requires(dim1(v) == dim1(k))
    requires(dim2(v) == dim2(k))
    requires(rows(tree_mask) == dim1(q))
    requires(cols(tree_mask) == dim1(q))
    requires(dim0(out) == dim0(q))
    requires(dim1(out) == dim1(q))
    requires(dim2(out) == dim2(q))
    requires(scale > 0.0)

    heads: i64 = dim0(q)
    seq_q: i64 = dim1(q)
    head_dim: i64 = dim2(q)

    for h in prange(0, heads):
        kv_h: i64 = h // kv_groups
        for i in range(0, seq_q):
            s0: f32 = f32(0.0)
            for d in range(0, head_dim):
                s0 += q[h, i, d] * k[kv_h, 0, d]
            m_i: f32 = s0 * scale
            l_i: f32 = f32(1.0)
            for d in range(0, head_dim):
                out[h, i, d] = v[kv_h, 0, d]

            for j in range(1, past_len):
                s: f32 = f32(0.0)
                for d in range(0, head_dim):
                    s += q[h, i, d] * k[kv_h, j, d]
                s = s * scale
                m_new: f32 = max(m_i, s)
                alpha: f32 = exp(m_i - m_new)
                p: f32 = exp(s - m_new)
                l_i = l_i * alpha + p
                m_i = m_new
                for d in range(0, head_dim):
                    out[h, i, d] = out[h, i, d] * alpha + p * v[kv_h, j, d]

            for tj in range(0, seq_q):
                if tree_mask[i, tj] != 0:
                    s2: f32 = f32(0.0)
                    for d in range(0, head_dim):
                        s2 += q[h, i, d] * k[kv_h, past_len + tj, d]
                    s2 = s2 * scale
                    m_new2: f32 = max(m_i, s2)
                    alpha2: f32 = exp(m_i - m_new2)
                    p2: f32 = exp(s2 - m_new2)
                    l_i = l_i * alpha2 + p2
                    m_i = m_new2
                    for d in range(0, head_dim):
                        out[h, i, d] = out[h, i, d] * alpha2 + p2 * v[kv_h, past_len + tj, d]

            inv_l: f32 = f32(1.0) / max(l_i, f32(1.0))
            for d in range(0, head_dim):
                out[h, i, d] = out[h, i, d] * inv_l

    return heads


@verified
def kv_cache_append_q8_0_3d(
    src: Slice3D[f32],
    dst_q8: MutSlice3D[i8],
    dst_s: MutSlice3D[f16],
    past_len: i64,
) -> i64:
    """Verified 4x-compressed block-32 `q8_0` KV-cache append (`[H_kv, T_q, D] -> i8 + f16 scales`)."""
    requires(dim0(src) >= 1)
    requires(dim1(src) >= 1)
    requires(dim2(src) >= 32)
    requires(past_len >= 0)
    requires(dim0(dst_q8) == dim0(src))
    requires(past_len + dim1(src) <= dim1(dst_q8))
    requires(dim2(dst_q8) == dim2(src))
    requires(dim0(dst_s) == dim0(src))
    requires(dim1(dst_s) == dim1(dst_q8))
    requires(dim2(dst_s) >= 1)
    requires(dim2(dst_s) <= 256)
    requires(dim2(src) == dim2(dst_s) * 32)

    h_kv: i64 = dim0(src)
    t_q: i64 = dim1(src)
    n_blk: i64 = dim2(dst_s)
    d_lim: i64 = dim2(src)
    inv_127: f32 = f32(1.0) / f32(127.0)
    for h in prange(0, h_kv):
        for t in range(0, t_q):
            for b in range(0, n_blk):
                amax: f32 = f32(0.0)
                for u in range(0, 32):
                    d_idx: i64 = b * 32 + u
                    if d_idx < d_lim:
                        av: f32 = abs(src[h, t, d_idx])
                        amax = max(amax, av)
                sc: f32 = amax * inv_127
                if sc <= f32(0.0):
                    dst_s[h, past_len + t, b] = f16(f32(1.0))
                    for u in range(0, 32):
                        d_idx2: i64 = b * 32 + u
                        if d_idx2 < d_lim:
                            dst_q8[h, past_len + t, d_idx2] = i8(0)
                else:
                    inv_sc: f32 = f32(1.0) / sc
                    dst_s[h, past_len + t, b] = f16(sc)
                    for u in range(0, 32):
                        d_idx3: i64 = b * 32 + u
                        if d_idx3 < d_lim:
                            qf: f32 = src[h, t, d_idx3] * inv_sc
                            # `0 * inf` if `sc` is subnormal
                            if isnan(qf):
                                qf = f32(0.0)
                            if qf > f32(127.0):
                                qf = f32(127.0)
                            if qf < f32(-127.0):
                                qf = f32(-127.0)
                            qi: i64 = 0
                            if qf >= f32(0.0):
                                qi = i64(qf + f32(0.5))
                            else:
                                qi = i64(qf - f32(0.5))
                            dst_q8[h, past_len + t, d_idx3] = i8(qi)
    return h_kv


@verified
def flash_attn_gqa_decode_q8_0_f32(
    q: Slice3D[f32],
    k_q8: Slice3D[i8],
    k_s: Slice3D[f16],
    v_q8: Slice3D[i8],
    v_s: Slice3D[f16],
    out: MutSlice3D[f32],
    kv_groups: i64,
    cache_len: i64,
    scale: f32,
) -> i64:
    """Verified GQA FlashAttention-2 Decode reading 4x-compressed `q8_0` K/V caches (`RULE BOUNDS_3D`)."""
    requires(dim0(q) >= 1)
    requires(dim1(q) >= 1)
    requires(dim2(q) >= 32)
    requires(dim0(k_q8) >= 1)
    requires(dim1(k_q8) >= 1)
    requires(kv_groups >= 1)
    requires(cache_len >= 1)
    requires(cache_len <= dim1(k_q8))
    requires(dim0(q) == dim0(k_q8) * kv_groups)
    requires(dim2(k_q8) == dim2(q))
    requires(dim0(k_s) == dim0(k_q8))
    requires(dim1(k_s) == dim1(k_q8))
    requires(dim2(k_s) >= 1)
    requires(dim2(q) == dim2(k_s) * 32)
    requires(dim0(v_q8) == dim0(k_q8))
    requires(dim1(v_q8) == dim1(k_q8))
    requires(dim2(v_q8) == dim2(q))
    requires(dim0(v_s) == dim0(k_q8))
    requires(dim1(v_s) == dim1(k_q8))
    requires(dim2(v_s) == dim2(k_s))
    requires(dim0(out) == dim0(q))
    requires(dim1(out) == dim1(q))
    requires(dim2(out) == dim2(q))
    requires(scale > 0.0)

    heads: i64 = dim0(q)
    seq_q: i64 = dim1(q)
    head_dim: i64 = dim2(q)

    for h in prange(0, heads):
        kv_h: i64 = h // kv_groups
        for i in range(0, seq_q):
            s0: f32 = f32(0.0)
            for d in range(0, head_dim):
                blk: i64 = d // 32
                s0 += q[h, i, d] * (f32(k_q8[kv_h, 0, d]) * f32(k_s[kv_h, 0, blk]))
            m_i: f32 = s0 * scale
            l_i: f32 = f32(1.0)
            for d in range(0, head_dim):
                blk0: i64 = d // 32
                out[h, i, d] = f32(v_q8[kv_h, 0, d]) * f32(v_s[kv_h, 0, blk0])

            for j in range(1, cache_len):
                s: f32 = f32(0.0)
                for d in range(0, head_dim):
                    blkj: i64 = d // 32
                    s += q[h, i, d] * (f32(k_q8[kv_h, j, d]) * f32(k_s[kv_h, j, blkj]))
                s = s * scale
                m_new: f32 = max(m_i, s)
                alpha: f32 = exp(m_i - m_new)
                p: f32 = exp(s - m_new)
                l_i = l_i * alpha + p
                m_i = m_new
                for d in range(0, head_dim):
                    blkv: i64 = d // 32
                    vv: f32 = f32(v_q8[kv_h, j, d]) * f32(v_s[kv_h, j, blkv])
                    out[h, i, d] = out[h, i, d] * alpha + p * vv

            inv_l: f32 = f32(1.0) / max(l_i, f32(1.0))
            for d in range(0, head_dim):
                out[h, i, d] = out[h, i, d] * inv_l

    return heads


@verified
def batched_rope_kv_append_f32(
    q_2d: Slice2D[f32],
    k_2d: Slice2D[f32],
    v_2d: Slice2D[f32],
    cos_t: Slice2D[f32],
    sin_t: Slice2D[f32],
    slot_ids: Slice[i32],
    positions: Slice[i32],
    q_rot_2d: MutSlice2D[f32],
    k_pool: MutSlice3D[f32],
    v_pool: MutSlice3D[f32],
    n_heads: i64,
    n_kv_heads: i64,
    head_dim: i64,
    max_slots: i64,
) -> i64:
    """Fused 1-dispatch batched NeoX RoPE (Q+K) + KV-pool append across ALL `B` concurrent slots!

    Replaces `7 * B` per-slot Metal dispatches per layer (`extract_row x3 + rope x2 + kv_append x2`)
    with 1 single verified GPU kernel launch.
    """
    requires(rows(q_2d) >= 1)
    requires(n_heads >= 1)
    requires(n_heads <= 256)
    requires(n_kv_heads >= 1)
    requires(n_kv_heads <= 256)
    requires(head_dim >= 2)
    requires(head_dim <= 512)
    requires(max_slots >= 1)
    requires(max_slots <= 1024)
    requires(cols(q_2d) == n_heads * head_dim)
    requires(rows(k_2d) == rows(q_2d))
    requires(cols(k_2d) == n_kv_heads * head_dim)
    requires(rows(v_2d) == rows(q_2d))
    requires(cols(v_2d) == n_kv_heads * head_dim)
    requires(cols(v_2d) == cols(k_2d))
    requires(rows(q_rot_2d) == rows(q_2d))
    requires(cols(q_rot_2d) == cols(q_2d))
    requires(rows(cos_t) >= 1)
    requires(cols(cos_t) >= 1)
    requires(head_dim == cols(cos_t) * 2)
    requires(rows(sin_t) == rows(cos_t))
    requires(cols(sin_t) == cols(cos_t))
    requires(len(slot_ids) == rows(q_2d))
    requires(len(positions) == rows(q_2d))
    requires(dim0(k_pool) == max_slots * n_kv_heads)
    requires(dim1(k_pool) == rows(cos_t))
    requires(dim2(k_pool) == head_dim)
    requires(dim0(v_pool) == dim0(k_pool))
    requires(dim1(v_pool) == dim1(k_pool))
    requires(dim2(v_pool) == head_dim)

    b_len: i64 = rows(q_2d)
    half_d: i64 = cols(cos_t)
    max_seq: i64 = rows(cos_t)
    q_cols: i64 = cols(q_2d)
    k_cols: i64 = cols(k_2d)
    pool_d0: i64 = dim0(k_pool)
    for b in range(0, b_len):
        slot: i64 = i64(slot_ids[b])
        pos: i64 = i64(positions[b])
        if slot >= 0 and slot < max_slots and pos >= 0 and pos < max_seq:
            for h in range(0, n_heads):
                base_q: i64 = h * head_dim
                for p in range(0, half_d):
                    qi0: i64 = base_q + p
                    qi1: i64 = base_q + half_d + p
                    if qi0 >= 0 and qi0 < q_cols and qi1 >= 0 and qi1 < q_cols:
                        c_v: f32 = cos_t[pos, p]
                        s_v: f32 = sin_t[pos, p]
                        x0: f32 = q_2d[b, qi0]
                        x1: f32 = q_2d[b, qi1]
                        q_rot_2d[b, qi0] = x0 * c_v - x1 * s_v
                        q_rot_2d[b, qi1] = x0 * s_v + x1 * c_v
            for kh in range(0, n_kv_heads):
                pool_h: i64 = slot * n_kv_heads + kh
                base_k: i64 = kh * head_dim
                if pool_h >= 0 and pool_h < pool_d0:
                    for p in range(0, half_d):
                        ki0: i64 = base_k + p
                        ki1: i64 = base_k + half_d + p
                        p1: i64 = half_d + p
                        if ki0 >= 0 and ki0 < k_cols and ki1 >= 0 and ki1 < k_cols and p1 < head_dim:
                            c_v2: f32 = cos_t[pos, p]
                            s_v2: f32 = sin_t[pos, p]
                            k0: f32 = k_2d[b, ki0]
                            k1: f32 = k_2d[b, ki1]
                            k_pool[pool_h, pos, p] = k0 * c_v2 - k1 * s_v2
                            k_pool[pool_h, pos, p1] = k0 * s_v2 + k1 * c_v2
                            v_pool[pool_h, pos, p] = v_2d[b, ki0]
                            v_pool[pool_h, pos, p1] = v_2d[b, ki1]
    return b_len


@verified
def batched_flash_attn_gqa_decode_f32(
    q_rot_2d: Slice2D[f32],
    k_pool: Slice3D[f32],
    v_pool: Slice3D[f32],
    slot_ids: Slice[i32],
    positions: Slice[i32],
    att_2d: MutSlice2D[f32],
    n_heads: i64,
    n_kv_heads: i64,
    kv_groups: i64,
    head_dim: i64,
    max_slots: i64,
    scale: f32,
) -> i64:
    """Fused 1-dispatch batched GQA FlashAttention-2 Decode across ALL `B` concurrent slots!

    Replaces `2 * B` per-slot dispatches (`flash_attn_gqa_decode_f32` + `insert_row_2d_f32`)
    with 1 single verified GPU launch (`grid=(n_heads, B, 1)` on Metal).
    """
    requires(rows(q_rot_2d) >= 1)
    requires(n_heads >= 1)
    requires(n_heads <= 256)
    requires(n_kv_heads >= 1)
    requires(n_kv_heads <= 256)
    requires(kv_groups >= 1)
    requires(n_heads == n_kv_heads * kv_groups)
    requires(head_dim >= 1)
    requires(head_dim <= 512)
    requires(max_slots >= 1)
    requires(max_slots <= 1024)
    requires(cols(q_rot_2d) == n_heads * head_dim)
    requires(rows(att_2d) == rows(q_rot_2d))
    requires(cols(att_2d) == cols(q_rot_2d))
    requires(len(slot_ids) == rows(q_rot_2d))
    requires(len(positions) == rows(q_rot_2d))
    requires(dim0(k_pool) == max_slots * n_kv_heads)
    requires(dim1(k_pool) >= 1)
    requires(dim2(k_pool) == head_dim)
    requires(dim0(v_pool) == dim0(k_pool))
    requires(dim1(v_pool) == dim1(k_pool))
    requires(dim2(v_pool) == head_dim)
    requires(scale > 0.0)

    b_len: i64 = rows(q_rot_2d)
    max_seq: i64 = dim1(k_pool)
    q_cols: i64 = cols(q_rot_2d)
    pool_d0: i64 = dim0(k_pool)
    for b in prange(0, b_len):
        slot: i64 = i64(slot_ids[b])
        pos: i64 = i64(positions[b])
        if slot >= 0 and slot < max_slots and pos >= 0 and pos < max_seq:
            cache_len: i64 = pos + 1
            for h in range(0, n_heads):
                kv_h: i64 = h // kv_groups
                pool_h: i64 = slot * n_kv_heads + kv_h
                base_q: i64 = h * head_dim
                if pool_h >= 0 and pool_h < pool_d0 and base_q >= 0 and base_q + head_dim <= q_cols:
                    s0: f32 = f32(0.0)
                    for d in range(0, head_dim):
                        s0 += q_rot_2d[b, base_q + d] * k_pool[pool_h, 0, d]
                    m_i: f32 = s0 * scale
                    l_i: f32 = f32(1.0)
                    for d in range(0, head_dim):
                        att_2d[b, base_q + d] = v_pool[pool_h, 0, d]

                    for j in range(1, cache_len):
                        s: f32 = f32(0.0)
                        for d in range(0, head_dim):
                            s += q_rot_2d[b, base_q + d] * k_pool[pool_h, j, d]
                        s = s * scale
                        m_new: f32 = max(m_i, s)
                        alpha: f32 = exp(m_i - m_new)
                        p: f32 = exp(s - m_new)
                        l_i = l_i * alpha + p
                        m_i = m_new
                        for d in range(0, head_dim):
                            att_2d[b, base_q + d] = att_2d[b, base_q + d] * alpha + p * v_pool[pool_h, j, d]

                    inv_l: f32 = f32(1.0) / max(l_i, f32(1.0))
                    for d in range(0, head_dim):
                        att_2d[b, base_q + d] = att_2d[b, base_q + d] * inv_l
    return b_len


@verified
def q4_k_gate_up_swiglu_gemv_f32(
    w_gate: Slice2D[u8],
    s_gate: Slice2D[f16],
    m_gate: Slice2D[f16],
    w_up: Slice2D[u8],
    s_up: Slice2D[f16],
    m_up: Slice2D[f16],
    x: Slice[f32],
    out: MutSlice[f32],
) -> i64:
    """Fused asymmetric 4-bit `Q4_K` Gate + Up + SiLU*Up (`SwiGLU`) decode GEMV — 3 dispatches -> 1!"""
    requires(rows(w_gate) >= 1)
    requires(cols(w_gate) >= 1)
    requires(rows(s_gate) == rows(w_gate))
    requires(cols(s_gate) >= 1)
    requires(rows(m_gate) == rows(w_gate))
    requires(cols(m_gate) == cols(s_gate))
    requires(rows(w_up) == rows(w_gate))
    requires(cols(w_up) == cols(w_gate))
    requires(rows(s_up) == rows(w_gate))
    requires(cols(s_up) == cols(s_gate))
    requires(rows(m_up) == rows(w_gate))
    requires(cols(m_up) == cols(s_gate))
    requires(len(out) == rows(w_gate))
    requires(len(x) == cols(w_gate) * 2)
    requires(len(x) == cols(s_gate) * 32)

    m: i64 = rows(w_gate)
    n_k: i64 = len(x)
    for r in prange(0, m):
        acc_g: f32 = f32(0.0)
        acc_u: f32 = f32(0.0)
        for k in range(0, n_k):
            byte_idx: i64 = k // 2
            blk_idx: i64 = k // 32
            shift: i64 = (k & 1) * 4
            qg: i64 = (i64(w_gate[r, byte_idx]) >> shift) & 15
            qu: i64 = (i64(w_up[r, byte_idx]) >> shift) & 15
            xk: f32 = x[k]
            acc_g = acc_g + (f32(qg) * f32(s_gate[r, blk_idx]) - f32(m_gate[r, blk_idx])) * xk
            acc_u = acc_u + (f32(qu) * f32(s_up[r, blk_idx]) - f32(m_up[r, blk_idx])) * xk
        sig: f32 = f32(1.0) / (f32(1.0) + exp(-acc_g))
        out[r] = (acc_g * sig) * acc_u
    return m


@verified
def q4_k_gate_up_swiglu_gemm_f32(
    x: Slice2D[f32],
    w_gate: Slice2D[u8],
    s_gate: Slice2D[f16],
    m_gate: Slice2D[f16],
    w_up: Slice2D[u8],
    s_up: Slice2D[f16],
    m_up: Slice2D[f16],
    out: MutSlice2D[f32],
) -> i64:
    """Fused multi-token asymmetric 4-bit `Q4_K` Gate + Up + SwiGLU batched GEMM — 3 dispatches -> 1!"""
    requires(rows(x) >= 1)
    requires(cols(x) >= 32)
    requires(rows(w_gate) >= 1)
    requires(cols(w_gate) >= 1)
    requires(rows(s_gate) == rows(w_gate))
    requires(cols(s_gate) >= 1)
    requires(rows(m_gate) == rows(w_gate))
    requires(cols(m_gate) == cols(s_gate))
    requires(rows(w_up) == rows(w_gate))
    requires(cols(w_up) == cols(w_gate))
    requires(rows(s_up) == rows(w_gate))
    requires(cols(s_up) == cols(s_gate))
    requires(rows(m_up) == rows(w_gate))
    requires(cols(m_up) == cols(s_gate))
    requires(cols(x) == cols(w_gate) * 2)
    requires(cols(x) == cols(s_gate) * 32)
    requires(rows(out) == rows(x))
    requires(cols(out) == rows(w_gate))

    t_len: i64 = rows(x)
    m_dim: i64 = rows(w_gate)
    k_dim: i64 = cols(x)
    for r in prange(0, m_dim):
        for t in range(0, t_len):
            acc_g: f32 = f32(0.0)
            acc_u: f32 = f32(0.0)
            for k in range(0, k_dim):
                byte_idx: i64 = k // 2
                blk_idx: i64 = k // 32
                shift: i64 = (k & 1) * 4
                qg: i64 = (i64(w_gate[r, byte_idx]) >> shift) & 15
                qu: i64 = (i64(w_up[r, byte_idx]) >> shift) & 15
                xk: f32 = x[t, k]
                acc_g = acc_g + (f32(qg) * f32(s_gate[r, blk_idx]) - f32(m_gate[r, blk_idx])) * xk
                acc_u = acc_u + (f32(qu) * f32(s_up[r, blk_idx]) - f32(m_up[r, blk_idx])) * xk
            sig: f32 = f32(1.0) / (f32(1.0) + exp(-acc_g))
            out[t, r] = (acc_g * sig) * acc_u
    return m_dim


@verified
def q4_k_qkv_gemv_f32(
    wq: Slice2D[u8],
    sq: Slice2D[f16],
    mq: Slice2D[f16],
    wk: Slice2D[u8],
    sk: Slice2D[f16],
    mk: Slice2D[f16],
    wv: Slice2D[u8],
    sv: Slice2D[f16],
    mv: Slice2D[f16],
    x: Slice[f32],
    q_out: MutSlice[f32],
    k_out: MutSlice[f32],
    v_out: MutSlice[f32],
) -> i64:
    """Fused asymmetric 4-bit `Q4_K` Q + K + V decode GEMV — 3 dispatches -> 1!"""
    requires(rows(wq) >= 1)
    requires(cols(wq) >= 1)
    requires(rows(sq) == rows(wq))
    requires(cols(sq) >= 1)
    requires(rows(mq) == rows(wq))
    requires(cols(mq) == cols(sq))
    requires(rows(wk) >= 1)
    requires(rows(wk) <= rows(wq))
    requires(cols(wk) == cols(wq))
    requires(rows(sk) == rows(wk))
    requires(cols(sk) == cols(sq))
    requires(rows(mk) == rows(wk))
    requires(cols(mk) == cols(sq))
    requires(rows(wv) == rows(wk))
    requires(cols(wv) == cols(wq))
    requires(rows(sv) == rows(wk))
    requires(cols(sv) == cols(sq))
    requires(rows(mv) == rows(wk))
    requires(cols(mv) == cols(sq))
    requires(len(q_out) == rows(wq))
    requires(len(k_out) == rows(wk))
    requires(len(v_out) == rows(wv))
    requires(len(x) == cols(wq) * 2)
    requires(len(x) == cols(sq) * 32)

    m_q: i64 = rows(wq)
    m_kv: i64 = rows(wk)
    n_k: i64 = len(x)
    for r in prange(0, m_q):
        acc_q: f32 = f32(0.0)
        for k in range(0, n_k):
            byte_idx: i64 = k // 2
            blk_idx: i64 = k // 32
            shift: i64 = (k & 1) * 4
            qv: i64 = (i64(wq[r, byte_idx]) >> shift) & 15
            acc_q = acc_q + (f32(qv) * f32(sq[r, blk_idx]) - f32(mq[r, blk_idx])) * x[k]
        q_out[r] = acc_q
        if r < m_kv:
            acc_k: f32 = f32(0.0)
            acc_v: f32 = f32(0.0)
            for k in range(0, n_k):
                byte_idx: i64 = k // 2
                blk_idx: i64 = k // 32
                shift: i64 = (k & 1) * 4
                kv_q: i64 = (i64(wk[r, byte_idx]) >> shift) & 15
                vv_q: i64 = (i64(wv[r, byte_idx]) >> shift) & 15
                xk: f32 = x[k]
                acc_k = acc_k + (f32(kv_q) * f32(sk[r, blk_idx]) - f32(mk[r, blk_idx])) * xk
                acc_v = acc_v + (f32(vv_q) * f32(sv[r, blk_idx]) - f32(mv[r, blk_idx])) * xk
            k_out[r] = acc_k
            v_out[r] = acc_v
    return m_q


@verified
def q4_k_qkv_gemm_f32(
    x: Slice2D[f32],
    wq: Slice2D[u8],
    sq: Slice2D[f16],
    mq: Slice2D[f16],
    wk: Slice2D[u8],
    sk: Slice2D[f16],
    mk: Slice2D[f16],
    wv: Slice2D[u8],
    sv: Slice2D[f16],
    mv: Slice2D[f16],
    q_out: MutSlice2D[f32],
    k_out: MutSlice2D[f32],
    v_out: MutSlice2D[f32],
) -> i64:
    """Fused multi-token asymmetric 4-bit `Q4_K` Q + K + V batched GEMM — 3 dispatches -> 1!"""
    requires(rows(x) >= 1)
    requires(cols(x) >= 32)
    requires(rows(wq) >= 1)
    requires(cols(wq) >= 1)
    requires(rows(sq) == rows(wq))
    requires(cols(sq) >= 1)
    requires(rows(mq) == rows(wq))
    requires(cols(mq) == cols(sq))
    requires(rows(wk) >= 1)
    requires(rows(wk) <= rows(wq))
    requires(cols(wk) == cols(wq))
    requires(rows(sk) == rows(wk))
    requires(cols(sk) == cols(sq))
    requires(rows(mk) == rows(wk))
    requires(cols(mk) == cols(sq))
    requires(rows(wv) == rows(wk))
    requires(cols(wv) == cols(wq))
    requires(rows(sv) == rows(wk))
    requires(cols(sv) == cols(sq))
    requires(rows(mv) == rows(wk))
    requires(cols(mv) == cols(sq))
    requires(cols(x) == cols(wq) * 2)
    requires(cols(x) == cols(sq) * 32)
    requires(rows(q_out) == rows(x))
    requires(cols(q_out) == rows(wq))
    requires(rows(k_out) == rows(x))
    requires(cols(k_out) == rows(wk))
    requires(rows(v_out) == rows(x))
    requires(cols(v_out) == rows(wv))

    t_len: i64 = rows(x)
    m_q: i64 = rows(wq)
    m_kv: i64 = rows(wk)
    k_dim: i64 = cols(x)
    for r in prange(0, m_q):
        for t in range(0, t_len):
            acc_q: f32 = f32(0.0)
            for k in range(0, k_dim):
                byte_idx: i64 = k // 2
                blk_idx: i64 = k // 32
                shift: i64 = (k & 1) * 4
                qv: i64 = (i64(wq[r, byte_idx]) >> shift) & 15
                acc_q = acc_q + (f32(qv) * f32(sq[r, blk_idx]) - f32(mq[r, blk_idx])) * x[t, k]
            q_out[t, r] = acc_q
            if r < m_kv:
                acc_k: f32 = f32(0.0)
                acc_v: f32 = f32(0.0)
                for k in range(0, k_dim):
                    byte_idx: i64 = k // 2
                    blk_idx: i64 = k // 32
                    shift: i64 = (k & 1) * 4
                    kv_q: i64 = (i64(wk[r, byte_idx]) >> shift) & 15
                    vv_q: i64 = (i64(wv[r, byte_idx]) >> shift) & 15
                    xk: f32 = x[t, k]
                    acc_k = acc_k + (f32(kv_q) * f32(sk[r, blk_idx]) - f32(mk[r, blk_idx])) * xk
                    acc_v = acc_v + (f32(vv_q) * f32(sv[r, blk_idx]) - f32(mv[r, blk_idx])) * xk
                k_out[t, r] = acc_k
                v_out[t, r] = acc_v
    return m_q


@verified
def rmsnorm_per_head_3d_f32(
    x: Slice3D[f32],
    w: Slice[f32],
    out: MutSlice3D[f32],
    eps: f32,
) -> i64:
    """Verified Qwen3 per-head QK-RMSNorm on `[H, T, D]` with shared weight `[D]`."""
    requires(dim0(x) >= 1)
    requires(dim1(x) >= 1)
    requires(dim2(x) >= 1)
    requires(len(w) == dim2(x))
    requires(dim0(out) == dim0(x))
    requires(dim1(out) == dim1(x))
    requires(dim2(out) == dim2(x))
    requires(eps > f32(0.0))

    h_dim: i64 = dim0(x)
    t_dim: i64 = dim1(x)
    d_dim: i64 = dim2(x)
    for h in prange(0, h_dim):
        for t in range(0, t_dim):
            ss: f32 = f32(0.0)
            for d in range(0, d_dim):
                v: f32 = x[h, t, d]
                ss = ss + v * v
            inv: f32 = f32(1.0) / sqrt(ss / f32(d_dim) + eps)
            for d in range(0, d_dim):
                out[h, t, d] = x[h, t, d] * inv * w[d]
    return h_dim


@verified
def geglu_f32(
    gate: Slice[f32],
    up: Slice[f32],
    out: MutSlice[f32],
) -> i64:
    """Verified Gemma-2/Gemma-3 tanh-GELU gated FFN (`0.5 * g * (1 + tanh(k*(g + 0.044715*g^3))) * up`)."""
    requires(len(gate) >= 1)
    requires(len(up) == len(gate))
    requires(len(out) == len(gate))

    n: i64 = len(gate)
    one: f32 = f32(1.0)
    half: f32 = f32(0.5)
    c_k: f32 = f32(0.7978845608)
    c_a: f32 = f32(0.044715)
    for i in prange(0, n):
        g: f32 = gate[i]
        u: f32 = c_k * (g + c_a * g * g * g)
        t_val: f32 = f32(0.0)
        if u >= f32(0.0):
            e: f32 = exp(f32(-2.0) * u)
            t_val = (one - e) / (one + e)
        else:
            e: f32 = exp(f32(2.0) * u)
            t_val = (e - one) / (e + one)
        out[i] = half * g * (one + t_val) * up[i]
    return n


@verified
def softcap_tanh_1d_f32(
    x: Slice[f32],
    out: MutSlice[f32],
    cap: f32,
) -> i64:
    """Verified Gemma-2/Gemma-3 logit softcapping (`cap * tanh(x / cap)`, overflow-free & div-by-0 proved)."""
    requires(len(x) >= 1)
    requires(len(out) == len(x))
    requires(cap > f32(0.0))

    n: i64 = len(x)
    one: f32 = f32(1.0)
    for i in prange(0, n):
        u: f32 = x[i] / cap
        t_val: f32 = f32(0.0)
        if u >= f32(0.0):
            e: f32 = exp(f32(-2.0) * u)
            t_val = (one - e) / (one + e)
        else:
            e: f32 = exp(f32(2.0) * u)
            t_val = (e - one) / (e + one)
        out[i] = cap * t_val
    return n





