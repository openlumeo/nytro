"""Pre-verified LLM Serving & Training Host-Loop kernels (`nytro.stdlib.serving`).

Zero-dependency verified replacements for CPU host-loop hotspots across `vllm`,
`sglang`, `SpecForge`, and `unsloth`:
  - `lora_meta_prep_i32` / `get_lora_meta_prep_i32` — single-pass O(N + L)
    counting-sort + prefix-sum producing Punica LoRA metadata
  - `check_interleaved_av_u8` / `get_check_interleaved_av_u8` — O(N) zero-alloc
    interleaved audio/video token run detector
  - `apply_grammar_bitmask_f32` / `get_apply_grammar_bitmask_f32` — fused
    `prange` in-place vocabulary bitmask masking
  - `bitmask_to_csr_i32` / `get_bitmask_to_csr_i32` — `popcount` + `ctz` +
    `prange` 2-pass bitmask-to-CSR/token-ID unpacker
  - `radix_match_prefix_i64` / `get_radix_match_prefix_i64` — zero-copy prefix
    length matcher for radix KV-cache trees
  - `completion_head_i32` / `get_completion_head_i32` — O(M) `prange` GRPO
    rollout top-k head packer
  - `token_budget_partition_i64` / `get_token_budget_partition_i64` — native
    O(N log N) LPT + greedy move/swap-refinement sequence partitioner
  - `gguf_q4_0_requant_f32` / `get_gguf_q4_0_requant_f32` — verified `prange`
    block-32 GGUF Q4_0 quantizer (exact IEEE-754 `f16` scale + 16 packed nibbles)
"""

from __future__ import annotations

from array import array
from functools import lru_cache
import math
import struct
from typing import Any, Optional, Tuple as PyTuple

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

from nytro import (
    MutSlice,
    MutSlice2D,
    Slice,
    Slice2D,
    all_in,
    cols,
    ctz,
    ensures,
    f32,
    f64,
    finite,
    i32,
    i64,
    popcount,
    prange,
    requires,
    rows,
    u32,
    u8,
    verified,
)


def _check_finite_f32(val: Any, name: str) -> float:
    x = float(val)
    if not math.isfinite(x):
        raise ValueError(f"{name} must be finite, got {val!r}")
    try:
        x32 = struct.unpack("f", struct.pack("f", x))[0]
    except OverflowError as exc:
        raise ValueError(f"{name}={val!r} overflows float32 finite range") from exc
    if not math.isfinite(x32):
        raise ValueError(f"{name}={val!r} is not finite after narrowing to float32")
    return x32


# ---------------------------------------------------------------------------
# Verified kernels
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def get_lora_meta_prep_i32() -> Any:
    @verified
    def stdlib_lora_meta_prep_i32(
        req_lora_ids: Slice[i32],
        req_num_tokens: Slice[i32],
        max_loras: i64,
        out_token_lora: MutSlice[i32],
        out_sorted_idx: MutSlice[i32],
        out_num_per_lora: MutSlice[i32],
        out_start_loc: MutSlice[i32],
        work_cursor: MutSlice[i32],
    ) -> i64:
        requires(len(req_lora_ids) >= 1)
        requires(len(req_lora_ids) <= 1000000)
        requires(len(req_num_tokens) == len(req_lora_ids))
        requires(max_loras >= 1)
        requires(max_loras <= 65536)
        requires(len(out_token_lora) >= 1)
        requires(len(out_token_lora) <= 50000000)
        requires(len(out_sorted_idx) == len(out_token_lora))
        requires(len(out_num_per_lora) == max_loras + 1)
        requires(len(out_start_loc) == max_loras + 2)
        requires(len(work_cursor) == max_loras + 1)
        ensures(result >= 0)
        n_reqs: i64 = len(req_lora_ids)
        total_toks: i64 = len(out_token_lora)
        n_buckets: i64 = max_loras + 1
        for b in range(0, n_buckets):
            out_num_per_lora[b] = i32(0)
        for r in range(0, n_reqs):
            lid: i64 = i64(req_lora_ids[r])
            cnt: i64 = i64(req_num_tokens[r])
            if cnt > 0 and cnt <= total_toks:
                bkt: i64 = max_loras
                if lid >= 0 and lid < max_loras:
                    bkt = lid
                prev_c: i64 = i64(out_num_per_lora[bkt])
                if prev_c < 0:
                    prev_c = 0
                if prev_c > total_toks:
                    prev_c = total_toks
                nxt_c: i64 = prev_c + cnt
                if nxt_c > total_toks:
                    nxt_c = total_toks
                out_num_per_lora[bkt] = i32(nxt_c)
        acc: i64 = 0
        out_start_loc[0] = i32(0)
        for b in range(0, n_buckets):
            work_cursor[b] = i32(acc)
            cb: i64 = i64(out_num_per_lora[b])
            if cb < 0:
                cb = 0
            if cb > total_toks:
                cb = total_toks
            acc = acc + cb
            if acc > total_toks:
                acc = total_toks
            out_start_loc[b + 1] = i32(acc)
        tok_idx: i64 = 0
        for r in range(0, n_reqs):
            lid2: i64 = i64(req_lora_ids[r])
            cnt2: i64 = i64(req_num_tokens[r])
            if cnt2 > 0 and cnt2 <= total_toks:
                bkt2: i64 = max_loras
                if lid2 >= 0 and lid2 < max_loras:
                    bkt2 = lid2
                dst: i64 = i64(work_cursor[bkt2])
                if dst < 0:
                    dst = 0
                if dst > total_toks:
                    dst = total_toks
                for _k in range(0, cnt2):
                    if tok_idx < total_toks and dst < total_toks:
                        out_token_lora[tok_idx] = i32(lid2)
                        out_sorted_idx[dst] = i32(tok_idx)
                        tok_idx = tok_idx + 1
                        dst = dst + 1
                work_cursor[bkt2] = i32(dst)
        return tok_idx

    return stdlib_lora_meta_prep_i32


@lru_cache(maxsize=1)
def get_check_interleaved_av_u8() -> Any:
    @verified
    def stdlib_check_interleaved_av_u8(is_video: Slice[u8], is_audio: Slice[u8]) -> i64:
        requires(len(is_video) >= 1)
        requires(len(is_video) <= 50000000)
        requires(len(is_audio) == len(is_video))
        ensures(result >= 0)
        ensures(result <= 1)
        n: i64 = len(is_video)
        # Non-interleaving iff V or A is empty, max(V) < min(A), or max(A) < min(V).
        # Replacing the branchy 5-state DFA with single-stream linear scans removes
        # per-element state dependencies and lets C compilers lower tight loops.
        v_min: i64 = n
        for i in range(0, n):
            if i64(is_video[i]) != 0:
                v_min = i
                break
        if v_min == n:
            return 0
        v_max: i64 = v_min
        for k in range(0, n):
            j: i64 = n - 1 - k
            if j < 0:
                break
            if j <= v_min:
                break
            if i64(is_video[j]) != 0:
                v_max = j
                break
        a_min: i64 = n
        for i in range(0, n):
            if i64(is_audio[i]) != 0:
                a_min = i
                break
        if a_min == n:
            return 0
        if a_min > v_max:
            return 0
        if a_min >= v_min:
            return 1
        # Here 0 <= a_min < v_min <= v_max < n; interleaved iff any audio exists at j >= v_min.
        for k in range(0, n):
            j2: i64 = n - 1 - k
            if j2 < 0:
                return 0
            if j2 < v_min:
                return 0
            if i64(is_audio[j2]) != 0:
                return 1
        return 0

    return stdlib_check_interleaved_av_u8


@lru_cache(maxsize=1)
def get_apply_grammar_bitmask_f32() -> Any:
    @verified
    def stdlib_apply_grammar_bitmask_f32(
        logits: MutSlice2D[f32],
        packed_bitmask: Slice2D[i32],
        row_to_mask: Slice[i32],
        neg_inf: f32,
    ) -> i64:
        requires(rows(logits) >= 1)
        requires(cols(logits) >= 1)
        requires(rows(logits) <= 65536)
        requires(cols(logits) <= 2000000)
        requires(rows(packed_bitmask) >= 1)
        requires(cols(packed_bitmask) >= 1)
        requires(rows(packed_bitmask) <= 65536)
        requires(cols(packed_bitmask) <= 65536)
        requires(len(row_to_mask) == rows(logits))
        requires(finite(neg_inf))
        ensures(result >= 1)
        n_rows: i64 = rows(logits)
        vocab: i64 = cols(logits)
        n_masks: i64 = rows(packed_bitmask)
        n_words: i64 = cols(packed_bitmask)
        for r in prange(0, n_rows):
            mk: i64 = i64(row_to_mask[r])
            if mk >= 0 and mk < n_masks:
                for wi in range(0, n_words):
                    bits: i64 = u32(i64(packed_bitmask[mk, wi]))
                    if bits != 4294967295:
                        base: i64 = wi * 32
                        if bits == 0:
                            for b in range(0, 32):
                                c: i64 = base + b
                                if c < vocab:
                                    logits[r, c] = neg_inf
                        else:
                            for b in range(0, 32):
                                c2: i64 = base + b
                                if c2 < vocab:
                                    if ((bits >> b) & 1) == 0:
                                        logits[r, c2] = neg_inf
        return n_rows

    return stdlib_apply_grammar_bitmask_f32


@lru_cache(maxsize=1)
def get_bitmask_to_csr_i32() -> Any:
    @verified
    def stdlib_bitmask_to_csr_i32(
        counts: MutSlice[i32],
        token_ids: MutSlice2D[i32],
        packed_mask: Slice2D[i32],
        vocab_size: i64,
    ) -> i64:
        requires(rows(packed_mask) >= 1)
        requires(cols(packed_mask) >= 1)
        requires(rows(packed_mask) <= 65536)
        requires(cols(packed_mask) <= 65536)
        requires(len(counts) == rows(packed_mask))
        requires(rows(token_ids) == rows(packed_mask))
        requires(cols(token_ids) >= 1)
        requires(cols(token_ids) <= 2000000)
        requires(vocab_size >= 1)
        requires(vocab_size <= 2000000)
        ensures(result >= 1)
        n_rows: i64 = rows(packed_mask)
        n_words: i64 = cols(packed_mask)
        max_k: i64 = cols(token_ids)
        for r in prange(0, n_rows):
            # Pass 1: popcount total set bits per row
            cnt: i64 = 0
            for wi in range(0, n_words):
                base: i64 = wi * 32
                if base < vocab_size:
                    w: i64 = u32(i64(packed_mask[r, wi]))
                    rem: i64 = vocab_size - base
                    if rem < 32:
                        sh: i64 = 1 << rem
                        if sh > 0 and sh <= 4294967296:
                            w = w & (sh - 1)
                    cnt = cnt + popcount(w)
            counts[r] = i32(cnt)
            # Pass 2: ctz-accelerated unpack of set bit indices
            pos: i64 = 0
            for wi in range(0, n_words):
                if pos >= max_k:
                    break
                base2: i64 = wi * 32
                if base2 < vocab_size:
                    w2: i64 = u32(i64(packed_mask[r, wi]))
                    rem2: i64 = vocab_size - base2
                    if rem2 < 32:
                        sh2: i64 = 1 << rem2
                        if sh2 > 0 and sh2 <= 4294967296:
                            w2 = w2 & (sh2 - 1)
                    for _step in range(0, 32):
                        w2 = u32(w2)
                        if w2 == 0 or pos >= max_k:
                            break
                        b: i64 = ctz(w2)
                        tid: i64 = base2 + b
                        if tid < vocab_size:
                            token_ids[r, pos] = i32(tid)
                            pos = pos + 1
                        w2 = w2 & (w2 - 1)
        return n_rows

    return stdlib_bitmask_to_csr_i32


@lru_cache(maxsize=1)
def get_radix_match_prefix_i64() -> Any:
    @verified
    def stdlib_radix_match_prefix_i64(
        a: Slice[i64],
        b: Slice[i64],
        b_offset: i64,
    ) -> i64:
        requires(len(a) >= 1)
        requires(len(b) >= 1)
        requires(len(a) <= 50000000)
        requires(len(b) <= 50000000)
        requires(b_offset >= 0)
        requires(b_offset < len(b))
        ensures(result >= 0)
        na: i64 = len(a)
        nb: i64 = len(b)
        rem_b: i64 = nb - b_offset
        lim: i64 = na
        if rem_b < lim:
            lim = rem_b
        for i in range(0, lim):
            bi: i64 = b_offset + i
            if bi >= nb:
                return i
            if a[i] != b[bi]:
                return i
        return lim

    return stdlib_radix_match_prefix_i64


@lru_cache(maxsize=1)
def get_completion_head_i32() -> Any:
    @verified
    def stdlib_completion_head_i32(
        starts: Slice[i32],
        ends: Slice[i32],
        token_ids: Slice[i32],
        logprobs: Slice[f32],
        ranks: Slice[i32],
        k: i64,
        out_token_ids: MutSlice2D[i32],
        out_logprobs: MutSlice2D[f32],
        out_ranks: MutSlice2D[i32],
        out_lens: MutSlice[i32],
    ) -> i64:
        requires(len(starts) >= 1)
        requires(len(starts) <= 1000000)
        requires(len(ends) == len(starts))
        requires(len(token_ids) >= 1)
        requires(len(token_ids) <= 50000000)
        requires(len(logprobs) == len(token_ids))
        requires(len(ranks) == len(token_ids))
        requires(k >= 1)
        requires(k <= 65536)
        requires(rows(out_token_ids) == len(starts))
        requires(cols(out_token_ids) == k)
        requires(rows(out_logprobs) == len(starts))
        requires(cols(out_logprobs) == k)
        requires(rows(out_ranks) == len(starts))
        requires(cols(out_ranks) == k)
        requires(len(out_lens) == len(starts))
        ensures(result >= 1)
        m_cnt: i64 = len(starts)
        n_toks: i64 = len(token_ids)
        z_f32: f32 = f32(0.0)
        for m in prange(0, m_cnt):
            s: i64 = i64(starts[m])
            e: i64 = i64(ends[m])
            if s < 0:
                s = 0
            if s > n_toks:
                s = n_toks
            if e < s:
                e = s
            if e > n_toks:
                e = n_toks
            take: i64 = e - s
            if take > k:
                take = k
            out_lens[m] = i32(take)
            for j in range(0, take):
                idx: i64 = s + j
                if idx < n_toks:
                    out_token_ids[m, j] = token_ids[idx]
                    out_logprobs[m, j] = logprobs[idx]
                    out_ranks[m, j] = ranks[idx]
            for j in range(take, k):
                out_token_ids[m, j] = i32(0)
                out_logprobs[m, j] = z_f32
                out_ranks[m, j] = i32(-1)
        return m_cnt

    return stdlib_completion_head_i32


@lru_cache(maxsize=1)
def get_token_budget_partition_i64() -> Any:
    @verified
    def stdlib_token_budget_partition_i64(
        lengths: Slice[i64],
        num_groups: i64,
        out_group: MutSlice[i64],
        out_loads: MutSlice[i64],
        work_order: MutSlice[i64],
    ) -> i64:
        requires(len(lengths) >= 1)
        requires(len(lengths) <= 1000000)
        requires(all_in(lengths, 0, 1000000000))
        requires(num_groups >= 1)
        requires(num_groups <= 4096)
        requires(len(out_group) == len(lengths))
        requires(len(out_loads) == num_groups)
        requires(len(work_order) == len(lengths))
        ensures(result >= 0)
        n: i64 = len(lengths)
        for i in range(0, n):
            work_order[i] = i
        # Step 1: O(N log N) in-place min-heap sort -> descending lengths (stable tie-break)
        half: i64 = n // 2
        for s_rev in range(0, half):
            root: i64 = half - 1 - s_rev
            for _d in range(0, 32):
                if root < 0:
                    break
                if root >= n:
                    break
                left: i64 = root * 2 + 1
                if left < 0:
                    break
                if left >= n:
                    break
                smallest: i64 = root
                idx_s: i64 = work_order[smallest]
                idx_l: i64 = work_order[left]
                if idx_s >= 0 and idx_s < n and idx_l >= 0 and idx_l < n:
                    ls: i64 = lengths[idx_s]
                    ll: i64 = lengths[idx_l]
                    if ll < ls or (ll == ls and idx_l > idx_s):
                        smallest = left
                right: i64 = left + 1
                if right < n:
                    idx_s2: i64 = work_order[smallest]
                    idx_r: i64 = work_order[right]
                    if idx_s2 >= 0 and idx_s2 < n and idx_r >= 0 and idx_r < n:
                        ls2: i64 = lengths[idx_s2]
                        lr: i64 = lengths[idx_r]
                        if lr < ls2 or (lr == ls2 and idx_r > idx_s2):
                            smallest = right
                if smallest == root:
                    break
                tmp: i64 = work_order[root]
                work_order[root] = work_order[smallest]
                work_order[smallest] = tmp
                root = smallest
        for e_rev in range(0, n - 1):
            end: i64 = n - 1 - e_rev
            if end < 1:
                break
            if end >= n:
                break
            tmp0: i64 = work_order[0]
            work_order[0] = work_order[end]
            work_order[end] = tmp0
            root2: i64 = 0
            for _d2 in range(0, 32):
                if root2 < 0:
                    break
                if root2 >= end:
                    break
                left2: i64 = root2 * 2 + 1
                if left2 < 0:
                    break
                if left2 >= end:
                    break
                smallest2: i64 = root2
                idx_s3: i64 = work_order[smallest2]
                idx_l2: i64 = work_order[left2]
                if idx_s3 >= 0 and idx_s3 < n and idx_l2 >= 0 and idx_l2 < n:
                    ls3: i64 = lengths[idx_s3]
                    ll2: i64 = lengths[idx_l2]
                    if ll2 < ls3 or (ll2 == ls3 and idx_l2 > idx_s3):
                        smallest2 = left2
                right2: i64 = left2 + 1
                if right2 < end and right2 < n:
                    idx_s4: i64 = work_order[smallest2]
                    idx_r2: i64 = work_order[right2]
                    if idx_s4 >= 0 and idx_s4 < n and idx_r2 >= 0 and idx_r2 < n:
                        ls4: i64 = lengths[idx_s4]
                        lr2: i64 = lengths[idx_r2]
                        if lr2 < ls4 or (lr2 == ls4 and idx_r2 > idx_s4):
                            smallest2 = right2
                if smallest2 == root2:
                    break
                tmp2: i64 = work_order[root2]
                work_order[root2] = work_order[smallest2]
                work_order[smallest2] = tmp2
                root2 = smallest2
        # Step 2: Longest Processing Time (LPT) greedy assignment
        for g in range(0, num_groups):
            out_loads[g] = 0
        for k in range(0, n):
            idx: i64 = work_order[k]
            if idx >= 0 and idx < n:
                best_g: i64 = 0
                best_l: i64 = out_loads[0]
                for g in range(1, num_groups):
                    lg: i64 = out_loads[g]
                    if lg < best_l:
                        best_l = lg
                        best_g = g
                out_group[idx] = best_g
                if best_g >= 0 and best_g < num_groups:
                    cur_l: i64 = out_loads[best_g]
                    if cur_l >= 0 and cur_l <= 1000000000000000:
                        out_loads[best_g] = cur_l + lengths[idx]
        # Step 3: Greedy move + pairwise swap refinement between max/min groups
        if num_groups >= 2:
            for _pass in range(0, 8):
                g_max: i64 = 0
                g_min: i64 = 0
                hi: i64 = out_loads[0]
                lo: i64 = out_loads[0]
                for g in range(1, num_groups):
                    lg2: i64 = out_loads[g]
                    if lg2 > hi:
                        hi = lg2
                        g_max = g
                    if lg2 < lo:
                        lo = lg2
                        g_min = g
                if g_max < 0:
                    break
                if g_max >= num_groups:
                    break
                if g_min < 0:
                    break
                if g_min >= num_groups:
                    break
                if hi < lo:
                    break
                if hi > 1000000000000000:
                    break
                if lo < 0:
                    break
                gap: i64 = hi - lo
                if gap <= 1:
                    break
                # 3a: Try single-item move from g_max -> g_min
                best_mv: i64 = -1
                best_new_gap: i64 = gap
                for i in range(0, n):
                    if out_group[i] == g_max:
                        li: i64 = lengths[i]
                        if li > 0 and li < gap:
                            ng: i64 = gap - 2 * li
                            if ng < 0:
                                ng = -ng
                            if ng < best_new_gap:
                                best_new_gap = ng
                                best_mv = i
                if best_mv >= 0 and best_mv < n:
                    lv: i64 = lengths[best_mv]
                    out_group[best_mv] = g_min
                    out_loads[g_max] = hi - lv
                    out_loads[g_min] = lo + lv
                    continue
                # 3b: Try pairwise swap (i in g_max, j in g_min) (bounded scan)
                best_i: i64 = -1
                best_j: i64 = -1
                best_sw_gap: i64 = gap
                scan_lim: i64 = n
                if scan_lim > 2048:
                    scan_lim = 2048
                for ki in range(0, scan_lim):
                    ii: i64 = work_order[ki]
                    if ii >= 0 and ii < n:
                        if out_group[ii] == g_max:
                            li2: i64 = lengths[ii]
                            for kj in range(0, scan_lim):
                                jj: i64 = work_order[kj]
                                if jj >= 0 and jj < n:
                                    if out_group[jj] == g_min:
                                        lj2: i64 = lengths[jj]
                                        if li2 > lj2:
                                            delta: i64 = li2 - lj2
                                            if delta > 0 and delta < gap:
                                                ng2: i64 = gap - 2 * delta
                                                if ng2 < 0:
                                                    ng2 = -ng2
                                                if ng2 < best_sw_gap:
                                                    best_sw_gap = ng2
                                                    best_i = ii
                                                    best_j = jj
                if best_i >= 0 and best_i < n and best_j >= 0 and best_j < n:
                    d_sw: i64 = lengths[best_i] - lengths[best_j]
                    out_group[best_i] = g_min
                    out_group[best_j] = g_max
                    out_loads[g_max] = hi - d_sw
                    out_loads[g_min] = lo + d_sw
                else:
                    break
        # Return final spread (max_load - min_load)
        hi_f: i64 = out_loads[0]
        lo_f: i64 = out_loads[0]
        for g in range(1, num_groups):
            lgf: i64 = out_loads[g]
            if lgf > hi_f:
                hi_f = lgf
            if lgf < lo_f:
                lo_f = lgf
        if hi_f >= lo_f and hi_f <= 1000000000000000 and lo_f >= 0:
            return hi_f - lo_f
        return 0

    return stdlib_token_budget_partition_i64


@lru_cache(maxsize=1)
def get_gguf_q4_0_requant_f32() -> Any:
    @verified
    def stdlib_gguf_q4_0_requant_f32(
        weights: Slice2D[f32],
        n_blocks: i64,
        out: MutSlice2D[u8],
    ) -> i64:
        requires(rows(weights) >= 1)
        requires(rows(weights) <= 1000000)
        requires(cols(weights) >= 32)
        requires(cols(weights) <= 2097152)
        requires(n_blocks >= 1)
        requires(n_blocks <= 65536)
        requires(rows(out) == rows(weights))
        requires(cols(out) >= 18)
        requires(cols(out) <= 1179648)
        requires(finite(weights))
        ensures(result >= 1)
        n_rows: i64 = rows(weights)
        w_cols: i64 = cols(weights)
        o_cols: i64 = cols(out)
        for r in prange(0, n_rows):
            for bi in range(0, n_blocks):
                c_base: i64 = bi * 32
                o_base: i64 = bi * 18
                if c_base >= 0 and o_base >= 0:
                    amax: f64 = 0.0
                    max_v: f64 = 0.0
                    for j in range(0, 32):
                        cj: i64 = c_base + j
                        if cj < w_cols:
                            v: f64 = f64(weights[r, cj])
                            av: f64 = v
                            if av < 0.0:
                                av = -av
                            if av > amax:
                                amax = av
                                max_v = v
                    d: f64 = max_v * -0.125
                    inv_d: f64 = 0.0
                    if d > 0.0:
                        inv_d = 1.0 / d
                    elif d < 0.0:
                        inv_d = 1.0 / d
                    # Exact bit-exact IEEE-754 binary16 (round-to-nearest-even) encoding of `d`
                    sign: i64 = 0
                    ax: f64 = d
                    if d < 0.0:
                        sign = 1
                        ax = -d
                    h16: i64 = 0
                    if ax == 0.0:
                        h16 = sign << 15
                    elif ax >= 65520.0:
                        h16 = (sign << 15) | 31744
                    elif ax < 6.103515625e-5:
                        scaled: f64 = ax * 16777216.0
                        ms: i64 = i64(scaled)
                        if ms < 0:
                            ms = 0
                        if ms > 1024:
                            ms = 1024
                        rems: f64 = scaled - f64(ms)
                        if rems > 0.5 or (rems == 0.5 and (ms & 1) != 0):
                            ms = ms + 1
                        if ms >= 1024:
                            h16 = (sign << 15) | 1024
                        else:
                            h16 = (sign << 15) | ms
                    else:
                        ev: i64 = 0
                        yv: f64 = ax
                        if yv >= 256.0:
                            yv = yv * 0.00390625
                            ev = ev + 8
                        if yv >= 16.0:
                            yv = yv * 0.0625
                            ev = ev + 4
                        if yv >= 4.0:
                            yv = yv * 0.25
                            ev = ev + 2
                        if yv >= 2.0:
                            yv = yv * 0.5
                            ev = ev + 1
                        if yv < 0.00390625:
                            yv = yv * 256.0
                            ev = ev - 8
                        if yv < 0.0625:
                            yv = yv * 16.0
                            ev = ev - 4
                        if yv < 0.25:
                            yv = yv * 4.0
                            ev = ev - 2
                        if yv < 0.5:
                            yv = yv * 2.0
                            ev = ev - 1
                        if yv < 1.0:
                            yv = yv * 2.0
                            ev = ev - 1
                        mant_f: f64 = (yv - 1.0) * 1024.0
                        mm: i64 = i64(mant_f)
                        if mm < 0:
                            mm = 0
                        if mm > 1024:
                            mm = 1024
                        remm: f64 = mant_f - f64(mm)
                        if remm > 0.5 or (remm == 0.5 and (mm & 1) != 0):
                            mm = mm + 1
                        if mm >= 1024:
                            mm = 0
                            ev = ev + 1
                        biased: i64 = ev + 15
                        if biased >= 31:
                            h16 = (sign << 15) | 31744
                        elif biased <= 0:
                            h16 = sign << 15
                        else:
                            h16 = (sign << 15) | (biased << 10) | mm
                    if o_base + 1 < o_cols:
                        out[r, o_base] = u8(h16 & 255)
                        out[r, o_base + 1] = u8((h16 >> 8) & 255)
                    # Pack 32 nibbles into 16 bytes (GGML Q4_0 split-half layout: lo=0..15, hi=16..31)
                    for j in range(0, 16):
                        c0: i64 = c_base + j
                        c1: i64 = c_base + j + 16
                        ob: i64 = o_base + 2 + j
                        if c0 < w_cols and c1 < w_cols and ob < o_cols:
                            x0: f64 = f64(weights[r, c0]) * inv_d + 8.5
                            x1: f64 = f64(weights[r, c1]) * inv_d + 8.5
                            q0: i64 = i64(x0)
                            q1: i64 = i64(x1)
                            if q0 < 0:
                                q0 = 0
                            if q0 > 15:
                                q0 = 15
                            if q1 < 0:
                                q1 = 0
                            if q1 > 15:
                                q1 = 15
                            out[r, ob] = u8(q0 + q1 * 16)
        return n_rows * n_blocks

    return stdlib_gguf_q4_0_requant_f32


# ---------------------------------------------------------------------------
# Python wrappers
# ---------------------------------------------------------------------------


def lora_meta_prep_i32(
    req_lora_ids: Any,
    req_num_tokens: Any,
    max_loras: int,
) -> PyTuple[Any, Any, Any, Any]:
    """Single-pass O(N + L) counting-sort + prefix-sum producing Punica LoRA metadata.

    Returns `(token_lora_indices, sorted_token_indices, num_tokens_per_lora, lora_token_start_loc)`.
    """
    ml = int(max_loras)
    if ml < 1 or ml > 65536:
        raise ValueError(f"max_loras must be in [1, 65536], got {ml}")
    if np is None:
        raise ImportError("lora_meta_prep_i32 requires numpy")
    lids = np.ascontiguousarray(req_lora_ids, dtype=np.int32).ravel()
    ntoks = np.ascontiguousarray(req_num_tokens, dtype=np.int32).ravel()
    if lids.size != ntoks.size:
        raise ValueError(f"req_lora_ids ({lids.size}) and req_num_tokens ({ntoks.size}) length mismatch")
    if np.any(ntoks < 0):
        raise ValueError("req_num_tokens must be >= 0")
    total_toks = int(np.sum(ntoks, dtype=np.int64))
    if lids.size == 0 or total_toks == 0:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.zeros(ml + 1, dtype=np.int32),
            np.zeros(ml + 2, dtype=np.int32),
        )
    out_token_lora = np.empty(total_toks, dtype=np.int32)
    out_sorted_idx = np.empty(total_toks, dtype=np.int32)
    out_num_per_lora = np.empty(ml + 1, dtype=np.int32)
    out_start_loc = np.empty(ml + 2, dtype=np.int32)
    work_cursor = np.empty(ml + 1, dtype=np.int32)
    get_lora_meta_prep_i32()(
        lids,
        ntoks,
        ml,
        out_token_lora,
        out_sorted_idx,
        out_num_per_lora,
        out_start_loc,
        work_cursor,
    )
    return out_token_lora, out_sorted_idx, out_num_per_lora, out_start_loc


def check_interleaved_av_u8(is_video: Any, is_audio: Any) -> bool:
    """O(N) zero-alloc run detector returning `True` iff video and audio token spans interleave."""
    if np is not None:
        if isinstance(is_video, np.ndarray) and is_video.ndim == 1 and is_video.flags.c_contiguous:
            if is_video.dtype == np.uint8:
                va = is_video
            elif is_video.dtype == np.bool_:
                va = is_video.view(np.uint8)
            else:
                va = np.ascontiguousarray(is_video, dtype=np.uint8).ravel()
        elif isinstance(is_video, (bytes, bytearray)):
            va = np.frombuffer(is_video, dtype=np.uint8)
        else:
            va = np.ascontiguousarray(is_video, dtype=np.uint8).ravel()
        if isinstance(is_audio, np.ndarray) and is_audio.ndim == 1 and is_audio.flags.c_contiguous:
            if is_audio.dtype == np.uint8:
                aa = is_audio
            elif is_audio.dtype == np.bool_:
                aa = is_audio.view(np.uint8)
            else:
                aa = np.ascontiguousarray(is_audio, dtype=np.uint8).ravel()
        elif isinstance(is_audio, (bytes, bytearray)):
            aa = np.frombuffer(is_audio, dtype=np.uint8)
        else:
            aa = np.ascontiguousarray(is_audio, dtype=np.uint8).ravel()
        if va.size != aa.size:
            raise ValueError(f"is_video ({va.size}) and is_audio ({aa.size}) length mismatch")
        if va.size == 0:
            return False
        return bool(get_check_interleaved_av_u8()(va, aa))

    va_py = array("B", (1 if v else 0 for v in is_video))
    aa_py = array("B", (1 if a else 0 for a in is_audio))
    if len(va_py) != len(aa_py):
        raise ValueError(f"is_video ({len(va_py)}) and is_audio ({len(aa_py)}) length mismatch")
    if len(va_py) == 0:
        return False
    return bool(get_check_interleaved_av_u8()(va_py, aa_py))


def apply_grammar_bitmask_f32(
    logits_2d: Any,
    packed_bitmask_2d: Any,
    logit_rows: Optional[Any] = None,
    neg_inf: float = -1e38,
) -> Any:
    """Fused `prange` in-place vocabulary bitmask masking over `logits_2d` `(B, V)`."""
    if np is None:
        raise ImportError("apply_grammar_bitmask_f32 requires numpy for 2D logits")
    fill_v = _check_finite_f32(neg_inf, "neg_inf")
    if not (isinstance(logits_2d, np.ndarray) and logits_2d.dtype == np.float32 and logits_2d.ndim == 2 and logits_2d.flags.c_contiguous):
        raise ValueError("logits_2d must be a C-contiguous 2D float32 numpy.ndarray")
    bm = np.ascontiguousarray(packed_bitmask_2d, dtype=np.int32)
    if bm.ndim != 2:
        raise ValueError(f"packed_bitmask_2d must be 2D, got shape {bm.shape}")
    b_rows, vocab = logits_2d.shape
    if b_rows == 0 or vocab == 0 or bm.shape[0] == 0 or bm.shape[1] == 0:
        return logits_2d
    row_to_mask = np.full(b_rows, -1, dtype=np.int32)
    if logit_rows is None:
        n_m = min(b_rows, bm.shape[0])
        row_to_mask[:n_m] = np.arange(n_m, dtype=np.int32)
    else:
        lr = np.ascontiguousarray(logit_rows, dtype=np.int32).ravel()
        if lr.size != bm.shape[0]:
            raise ValueError(f"len(logit_rows)={lr.size} != rows(packed_bitmask_2d)={bm.shape[0]}")
        for mk, r_val in enumerate(lr):
            ri = int(r_val)
            if ri < 0 or ri >= b_rows:
                raise ValueError(f"logit_rows[{mk}]={ri} out of bounds for batch_size={b_rows}")
            row_to_mask[ri] = mk
    get_apply_grammar_bitmask_f32()(logits_2d, bm, row_to_mask, fill_v)
    return logits_2d


def bitmask_to_csr_i32(
    counts: Any,
    token_ids_2d: Any,
    packed_mask_2d: Any,
    vocab_size: int,
) -> PyTuple[Any, Any]:
    """`popcount` + `ctz` + `prange` 2-pass bitmask unpacker filling `(counts, token_ids_2d)` in place."""
    if np is None:
        raise ImportError("bitmask_to_csr_i32 requires numpy for 2D bitmask")
    v_i = int(vocab_size)
    if v_i < 0:
        raise ValueError(f"vocab_size must be >= 0, got {v_i}")
    if not (isinstance(counts, np.ndarray) and counts.dtype == np.int32 and counts.ndim == 1 and counts.flags.c_contiguous):
        raise ValueError("counts must be a C-contiguous 1D int32 numpy.ndarray")
    if not (isinstance(token_ids_2d, np.ndarray) and token_ids_2d.dtype == np.int32 and token_ids_2d.ndim == 2 and token_ids_2d.flags.c_contiguous):
        raise ValueError("token_ids_2d must be a C-contiguous 2D int32 numpy.ndarray")
    pm_raw = np.ascontiguousarray(packed_mask_2d)
    if pm_raw.ndim != 2:
        raise ValueError(f"packed_mask_2d must be 2D, got shape {pm_raw.shape}")
    if pm_raw.dtype == np.uint8:
        pad = (-pm_raw.shape[1]) % 4
        if pad:
            pm_raw = np.pad(pm_raw, ((0, 0), (0, pad)), mode="constant")
        pm = np.ascontiguousarray(pm_raw.view(np.int32))
    else:
        pm = np.ascontiguousarray(pm_raw, dtype=np.int32)
    n_rows = pm.shape[0]
    if counts.shape[0] != n_rows or token_ids_2d.shape[0] != n_rows:
        raise ValueError(
            f"row count mismatch: counts={counts.shape}, token_ids_2d={token_ids_2d.shape}, packed_mask_2d={pm.shape}"
        )
    if n_rows == 0 or v_i == 0 or pm.shape[1] == 0:
        counts[:] = 0
        return counts, token_ids_2d
    if token_ids_2d.shape[1] == 0:
        counts[:] = 0
        return counts, token_ids_2d
    get_bitmask_to_csr_i32()(counts, token_ids_2d, pm, v_i)
    return counts, token_ids_2d


def radix_match_prefix_i64(a: Any, b: Any, b_offset: int = 0) -> int:
    """Zero-copy prefix length matcher (`a[0:k] == b[b_offset:b_offset+k]`)."""
    off = int(b_offset)
    if off < 0:
        raise ValueError(f"b_offset must be >= 0, got {off}")
    if np is not None:
        if isinstance(a, np.ndarray) and a.dtype == np.int64 and a.ndim == 1 and a.flags.c_contiguous:
            aa = a
        else:
            aa = np.ascontiguousarray(a, dtype=np.int64).ravel()
        if isinstance(b, np.ndarray) and b.dtype == np.int64 and b.ndim == 1 and b.flags.c_contiguous:
            bb = b
        else:
            bb = np.ascontiguousarray(b, dtype=np.int64).ravel()
        if aa.size == 0 or off >= bb.size:
            return 0
        return int(get_radix_match_prefix_i64()(aa, bb, off))

    aa_py = array("q", (int(v) for v in a))
    bb_py = array("q", (int(v) for v in b))
    if len(aa_py) == 0 or off >= len(bb_py):
        return 0
    return int(get_radix_match_prefix_i64()(aa_py, bb_py, off))


def completion_head_i32(
    starts: Any,
    ends: Any,
    token_ids: Any,
    logprobs: Any,
    ranks: Any,
    k: int,
) -> PyTuple[Any, Any, Any, Any]:
    """O(M) `prange` GRPO rollout top-`k` head packer returning `(token_ids, logprobs, ranks, lengths)`."""
    if np is None:
        raise ImportError("completion_head_i32 requires numpy")
    ki = int(k)
    if ki < 0 or ki > 65536:
        raise ValueError(f"k must be in [0, 65536], got {ki}")
    st = np.ascontiguousarray(starts, dtype=np.int32).ravel()
    en = np.ascontiguousarray(ends, dtype=np.int32).ravel()
    tids = np.ascontiguousarray(token_ids, dtype=np.int32).ravel()
    lps = np.ascontiguousarray(logprobs, dtype=np.float32).ravel()
    rks = np.ascontiguousarray(ranks, dtype=np.int32).ravel()
    if st.size != en.size:
        raise ValueError(f"starts ({st.size}) and ends ({en.size}) length mismatch")
    if tids.size != lps.size or tids.size != rks.size:
        raise ValueError(f"token_ids ({tids.size}), logprobs ({lps.size}), ranks ({rks.size}) length mismatch")
    m = st.size
    if m == 0 or ki == 0 or tids.size == 0:
        return (
            np.zeros((m, ki), dtype=np.int32),
            np.zeros((m, ki), dtype=np.float32),
            np.full((m, ki), -1, dtype=np.int32),
            np.zeros(m, dtype=np.int32),
        )
    out_tids = np.empty((m, ki), dtype=np.int32)
    out_lps = np.empty((m, ki), dtype=np.float32)
    out_rks = np.empty((m, ki), dtype=np.int32)
    out_lens = np.empty(m, dtype=np.int32)
    get_completion_head_i32()(st, en, tids, lps, rks, ki, out_tids, out_lps, out_rks, out_lens)
    return out_tids, out_lps, out_rks, out_lens


def token_budget_partition_i64(lengths: Any, num_groups: int) -> PyTuple[Any, Any]:
    """Native O(N log N) LPT + greedy swap-refinement sequence partitioner.

    Returns `(group_assignments, group_loads)` as 1D `int64` arrays.
    """
    g_i = int(num_groups)
    if g_i < 1 or g_i > 4096:
        raise ValueError(f"num_groups must be in [1, 4096], got {g_i}")
    if np is not None:
        la = np.ascontiguousarray(lengths, dtype=np.int64).ravel()
        if la.size == 0:
            return np.empty(0, dtype=np.int64), np.zeros(g_i, dtype=np.int64)
        if np.any(la < 0) or np.any(la > 1_000_000_000):
            raise ValueError("lengths must be in [0, 1_000_000_000]")
        out_group = np.empty(la.size, dtype=np.int64)
        out_loads = np.empty(g_i, dtype=np.int64)
        work_order = np.empty(la.size, dtype=np.int64)
        get_token_budget_partition_i64()(la, g_i, out_group, out_loads, work_order)
        return out_group, out_loads

    la_py = array("q", (int(v) for v in lengths))
    if len(la_py) == 0:
        return [], [0] * g_i
    if any(v < 0 or v > 1_000_000_000 for v in la_py):
        raise ValueError("lengths must be in [0, 1_000_000_000]")
    out_g_py = array("q", [0]) * len(la_py)
    out_l_py = array("q", [0]) * g_i
    work_py = array("q", [0]) * len(la_py)
    get_token_budget_partition_i64()(la_py, g_i, out_g_py, out_l_py, work_py)
    return list(out_g_py), list(out_l_py)


def gguf_q4_0_requant_f32(weights_2d: Any) -> Any:
    """Verified `prange` block-32 GGUF Q4_0 quantizer (`(M, K)` `f32` -> `(M, (K // 32) * 18)` `u8`)."""
    if np is None:
        raise ImportError("gguf_q4_0_requant_f32 requires numpy for 2D weight tensors")
    wa = np.ascontiguousarray(weights_2d, dtype=np.float32)
    if wa.ndim != 2:
        raise ValueError(f"gguf_q4_0_requant_f32 expects a 2D array, got shape {wa.shape}")
    n_rows, n_cols = wa.shape
    if n_rows == 0 or n_cols == 0:
        if n_cols % 32 != 0:
            raise ValueError(f"cols ({n_cols}) must be a multiple of 32")
        return np.empty((n_rows, (n_cols // 32) * 18), dtype=np.uint8)
    if n_cols % 32 != 0:
        raise ValueError(f"cols ({n_cols}) must be a multiple of 32 for Q4_0 block quantization")
    n_blocks = n_cols // 32
    out = np.empty((n_rows, n_blocks * 18), dtype=np.uint8)
    get_gguf_q4_0_requant_f32()(wa, n_blocks, out)
    return out


__all__ = [
    "get_lora_meta_prep_i32",
    "get_check_interleaved_av_u8",
    "get_apply_grammar_bitmask_f32",
    "get_bitmask_to_csr_i32",
    "get_radix_match_prefix_i64",
    "get_completion_head_i32",
    "get_token_budget_partition_i64",
    "get_gguf_q4_0_requant_f32",
    "lora_meta_prep_i32",
    "check_interleaved_av_u8",
    "apply_grammar_bitmask_f32",
    "bitmask_to_csr_i32",
    "radix_match_prefix_i64",
    "completion_head_i32",
    "token_budget_partition_i64",
    "gguf_q4_0_requant_f32",
]
