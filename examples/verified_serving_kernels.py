"""Formally Verified Local LLM Serving Runtime Kernels (`v2.2.0` — Phase 2A).

Pushes formal verification outward from pure math kernels into the serving runtime's
hottest & highest-risk memory/control paths (all audited by `nytro-check` + Z3 `unsat`):
  1. `paged_kv_write_f32`:       Paged KV-cache writer over `block_table[req, pos // BS]`.
  2. `paged_kv_write_q8_0`:      `q8_0`-quantized paged KV writer (4x smaller than f32).
  3. `paged_attention_decode_f32`: Verified GQA (`H_q != H_kv`) paged FlashAttention decode
                                   over scattered physical blocks (online softmax, 0 O(T) buf).
  4. `sliding_window_kv_write_f32`: Z3-proved modulo ring-buffer KV writer (`pos % W`).
  5. `ngram_draft_lookup_i32`:   Draft-free `@verified` N-Gram speculative drafter (`0 GB` extra RAM).
  6. `verify_distinct_slots_i32`: O(B) distinct-slot disjointness guard before batched KV write.
"""

from nytro import (
    LocalArray,
    MutSlice,
    MutSlice3D,
    Slice,
    Slice2D,
    Slice3D,
    all_in,
    decreases,
    ensures,
    exp,
    f32,
    i32,
    i64,
    i8,
    invariant,
    local_array,
    prange,
    requires,
    rows,
    cols,
    dim0,
    dim1,
    dim2,
    u8,
    verified,
)


@verified
def paged_kv_write_f32(
    k_in: Slice2D[f32],
    v_in: Slice2D[f32],
    block_table: Slice2D[i32],
    k_pool: MutSlice3D[f32],
    v_pool: MutSlice3D[f32],
    req_id: i64,
    pos: i64,
    block_size: i64,
) -> None:
    """Write `[H_kv, D]` K/V token into paged physical pool `[num_blocks, H_kv * BS, D]`.

    Proves `block_table[req_id, pos // block_size] < dim0(k_pool)` and
    `h * block_size + (pos % block_size) < dim1(k_pool)` via `BOUNDS_3D` & `BOUNDS_SMT`!
    """
    requires(rows(k_in) >= 1)
    requires(rows(k_in) <= 64)
    requires(cols(k_in) >= 1)
    requires(cols(k_in) <= 256)
    requires(rows(v_in) == rows(k_in))
    requires(cols(v_in) == cols(k_in))
    requires(rows(block_table) >= 1)
    requires(cols(block_table) >= 1)
    requires(req_id >= 0)
    requires(req_id < rows(block_table))
    requires(block_size >= 1)
    requires(block_size <= 64)
    requires(pos >= 0)
    requires(pos < cols(block_table) * block_size)
    requires(dim0(k_pool) >= 1)
    requires(dim0(k_pool) <= 65536)
    requires(dim0(v_pool) == dim0(k_pool))
    requires(dim1(k_pool) == rows(k_in) * block_size)
    requires(dim1(v_pool) == dim1(k_pool))
    requires(dim2(k_pool) == cols(k_in))
    requires(dim2(v_pool) == cols(k_in))
    requires(all_in(block_table, 0, 65535))

    blk_idx: i64 = pos // block_size
    slot: i64 = pos % block_size
    if blk_idx < 0:
        return
    if blk_idx >= cols(block_table):
        return
    phys_blk: i64 = i64(block_table[req_id, blk_idx])
    if phys_blk < 0:
        return
    if phys_blk >= dim0(k_pool):
        return
    h_kv: i64 = rows(k_in)
    d_h: i64 = cols(k_in)
    for h in range(0, h_kv):
        row_slot: i64 = h * block_size + slot
        if row_slot >= 0 and row_slot < dim1(k_pool):
            for d in range(0, d_h):
                k_pool[phys_blk, row_slot, d] = k_in[h, d]
                v_pool[phys_blk, row_slot, d] = v_in[h, d]


@verified
def paged_kv_write_q8_0(
    k_in: Slice2D[f32],
    block_table: Slice2D[i32],
    k_q8_pool: MutSlice3D[i8],
    k_scale_pool: MutSlice3D[f32],
    req_id: i64,
    pos: i64,
    block_size: i64,
) -> None:
    """`q8_0`-quantized paged KV writer (`4x` memory reduction vs f32 for 32GB Mac long-context)."""
    requires(rows(k_in) >= 1)
    requires(rows(k_in) <= 64)
    requires(cols(k_in) >= 1)
    requires(cols(k_in) <= 256)
    requires(rows(block_table) >= 1)
    requires(cols(block_table) >= 1)
    requires(req_id >= 0)
    requires(req_id < rows(block_table))
    requires(block_size >= 1)
    requires(block_size <= 64)
    requires(pos >= 0)
    requires(pos < cols(block_table) * block_size)
    requires(dim0(k_q8_pool) >= 1)
    requires(dim0(k_q8_pool) <= 65536)
    requires(dim0(k_scale_pool) == dim0(k_q8_pool))
    requires(dim1(k_q8_pool) == rows(k_in) * block_size)
    requires(dim1(k_scale_pool) == dim1(k_q8_pool))
    requires(dim2(k_q8_pool) == cols(k_in))
    requires(dim2(k_scale_pool) == 1)
    requires(all_in(block_table, 0, 65535))

    blk_idx: i64 = pos // block_size
    slot: i64 = pos % block_size
    if blk_idx < 0:
        return
    if blk_idx >= cols(block_table):
        return
    phys_blk: i64 = i64(block_table[req_id, blk_idx])
    if phys_blk < 0:
        return
    if phys_blk >= dim0(k_q8_pool):
        return
    h_kv: i64 = rows(k_in)
    d_h: i64 = cols(k_in)
    for h in range(0, h_kv):
        row_slot: i64 = h * block_size + slot
        if row_slot >= 0 and row_slot < dim1(k_q8_pool):
            amax: f32 = f32(0.0)
            for d in range(0, d_h):
                v: f32 = k_in[h, d]
                av: f32 = v
                if av < f32(0.0):
                    av = -av
                if av > amax:
                    amax = av
            sc: f32 = max(amax, f32(0.0)) / f32(127.0) + f32(1e-8)
            inv_sc: f32 = f32(1.0) / sc
            k_scale_pool[phys_blk, row_slot, 0] = sc
            for d in range(0, d_h):
                qf: f32 = k_in[h, d] * inv_sc
                if isnan(qf):
                    qf = f32(0.0)
                if qf > f32(127.0):
                    qf = f32(127.0)
                if qf < f32(-127.0):
                    qf = f32(-127.0)
                qi: i64 = i64(qf)
                k_q8_pool[phys_blk, row_slot, d] = i8(qi)


@verified
def paged_attention_decode_f32(
    q: Slice2D[f32],
    k_pool: Slice3D[f32],
    v_pool: Slice3D[f32],
    block_table: Slice2D[i32],
    out: MutSlice2D[f32],
    req_id: i64,
    seq_len: i64,
    block_size: i64,
    kv_groups: i64,
    scale: f32,
) -> None:
    """Verified GQA (`H_q != H_kv`) paged FlashAttention decode over scattered physical blocks.

    Zero `O(seq_len)` memory allocation (online softmax across pages), parallel across `H_q` heads.
    """
    requires(rows(q) >= 1)
    requires(rows(q) <= 128)
    requires(cols(q) >= 1)
    requires(cols(q) <= 256)
    requires(rows(out) == rows(q))
    requires(cols(out) == cols(q))
    requires(kv_groups >= 1)
    requires(kv_groups <= 16)
    requires(block_size >= 1)
    requires(block_size <= 64)
    requires(rows(block_table) >= 1)
    requires(cols(block_table) >= 1)
    requires(req_id >= 0)
    requires(req_id < rows(block_table))
    requires(seq_len >= 1)
    requires(seq_len <= cols(block_table) * block_size)
    requires(dim0(k_pool) >= 1)
    requires(dim0(k_pool) <= 65536)
    requires(dim0(v_pool) == dim0(k_pool))
    requires(dim1(k_pool) >= 1)
    requires(dim1(v_pool) == dim1(k_pool))
    requires(dim2(k_pool) == cols(q))
    requires(dim2(v_pool) == cols(q))
    requires(all_in(block_table, 0, 65535))

    h_q: i64 = rows(q)
    d_h: i64 = cols(q)
    n_blks: i64 = dim0(k_pool)
    pool_rows: i64 = dim1(k_pool)

    for h in prange(0, h_q):
        kv_h: i64 = h // kv_groups
        m: f32 = f32(-1e30)
        l_sum: f32 = f32(0.0)
        for d in range(0, d_h):
            out[h, d] = f32(0.0)

        for t in range(0, seq_len):
            b_idx: i64 = t // block_size
            slot: i64 = t % block_size
            if b_idx >= 0 and b_idx < cols(block_table):
                phys_blk: i64 = i64(block_table[req_id, b_idx])
                row_slot: i64 = kv_h * block_size + slot
                if phys_blk >= 0 and phys_blk < n_blks and row_slot >= 0 and row_slot < pool_rows:
                    dot: f32 = f32(0.0)
                    for d in range(0, d_h):
                        dot += q[h, d] * k_pool[phys_blk, row_slot, d]
                    sc_dot: f32 = dot * scale
                    m_new: f32 = m
                    if sc_dot > m_new:
                        m_new = sc_dot
                    alpha: f32 = exp(m - m_new)
                    p: f32 = exp(sc_dot - m_new)
                    l_sum = l_sum * alpha + p
                    for d in range(0, d_h):
                        out[h, d] = out[h, d] * alpha + p * v_pool[phys_blk, row_slot, d]
                    m = m_new

        inv_l: f32 = f32(1.0) / (max(l_sum, f32(0.0)) + f32(1e-9))
        for d in range(0, d_h):
            out[h, d] = out[h, d] * inv_l


@verified
def sliding_window_kv_write_f32(
    k_in: Slice2D[f32],
    v_in: Slice2D[f32],
    k_ring: MutSlice3D[f32],
    v_ring: MutSlice3D[f32],
    pos: i64,
) -> i64:
    """Verified sliding-window ring-buffer KV writer (`pos % W` proved via Z3 `BOUNDS_SMT`)."""
    requires(rows(k_in) >= 1)
    requires(cols(k_in) >= 1)
    requires(rows(v_in) == rows(k_in))
    requires(cols(v_in) == cols(k_in))
    requires(dim0(k_ring) == rows(k_in))
    requires(dim1(k_ring) >= 1)
    requires(dim2(k_ring) == cols(k_in))
    requires(dim0(v_ring) == dim0(k_ring))
    requires(dim1(v_ring) == dim1(k_ring))
    requires(dim2(v_ring) == dim2(k_ring))
    requires(pos >= 0)
    ensures(result >= 0)

    w: i64 = dim1(k_ring)
    slot: i64 = pos % w
    if slot < 0:
        return 0
    if slot >= w:
        return 0
    for h in range(0, dim0(k_ring)):
        for d in range(0, dim2(k_ring)):
            k_ring[h, slot, d] = k_in[h, d]
            v_ring[h, slot, d] = v_in[h, d]
    return slot


@verified
def ngram_draft_lookup_i32(
    history: Slice[i32],
    draft_out: MutSlice[i32],
    hist_len: i64,
    ngram_n: i64,
    max_draft: i64,
) -> i64:
    """Draft-free `@verified` N-Gram Speculative Drafter (`0 GB` extra RAM, `WHILE_TERM` proved).

    Finds the most recent occurrence of `history[hist_len - ngram_n .. hist_len]` earlier in
    `history[0 .. hist_len - 1]` and copies up to `max_draft` continuation tokens into `draft_out`.
    """
    requires(len(history) >= 4)
    requires(len(history) <= 1000000)
    requires(hist_len >= 0)
    requires(hist_len <= len(history))
    requires(len(draft_out) >= 1)
    requires(len(draft_out) <= 64)
    requires(ngram_n >= 1)
    requires(ngram_n <= 8)
    requires(max_draft >= 1)
    requires(max_draft <= len(draft_out))
    ensures(result >= 0)

    if hist_len <= ngram_n:
        return 0

    limit: i64 = hist_len - ngram_n
    # Scan backwards from most recent candidate match for higher acceptance on code/JSON/RAG
    pos: i64 = limit - 1
    while pos >= 0:
        invariant(pos >= -1)
        invariant(pos < limit)
        decreases(pos + 1)

        matched: i64 = 1
        k: i64 = 0
        while k < ngram_n:
            invariant(k >= 0)
            invariant(k <= ngram_n)
            decreases(ngram_n - k)
            p_idx: i64 = pos + k
            l_idx: i64 = limit + k
            if p_idx < 0:
                matched = 0
                break
            if p_idx >= hist_len:
                matched = 0
                break
            if l_idx < 0:
                matched = 0
                break
            if l_idx >= hist_len:
                matched = 0
                break
            if history[p_idx] != history[l_idx]:
                matched = 0
                break
            k += 1

        if matched == 1:
            start_copy: i64 = pos + ngram_n
            avail: i64 = hist_len - start_copy
            cnt: i64 = max_draft
            if avail < cnt:
                cnt = avail
            if cnt < 0:
                return 0
            c: i64 = 0
            while c < cnt:
                invariant(c >= 0)
                invariant(c <= cnt)
                decreases(cnt - c)
                src_i: i64 = start_copy + c
                if src_i < 0:
                    break
                if src_i >= hist_len:
                    break
                if c >= len(draft_out):
                    break
                draft_out[c] = history[src_i]
                c += 1
            return c
        pos -= 1

    return 0


@verified
def verify_distinct_slots_i32(phys_slots: Slice[i32], num_slots: i64) -> i64:
    """Verified O(B) distinct-slot guard: returns `1` iff all `phys_slots[0..B)` are in-range & unique."""
    requires(len(phys_slots) >= 1)
    requires(len(phys_slots) <= 256)
    requires(num_slots >= 1)
    requires(num_slots <= 4096)
    ensures(result >= 0)

    seen: LocalArray[u8, 4096] = local_array(u8, 4096)
    n: i64 = len(phys_slots)
    for i in range(0, n):
        s: i64 = i64(phys_slots[i])
        if s < 0:
            return 0
        if s >= num_slots:
            return 0
        if seen[s] != u8(0):
            return 0
        seen[s] = u8(1)
    return 1
