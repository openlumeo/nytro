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
    LocalArray,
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
    i8,
    local_array,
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


def _validate_out_array(
    arr: Any,
    expected_shape: PyTuple[int, ...],
    expected_dtype: Any,
    fn_name: str,
    arg_name: str = "out",
) -> Any:
    if not (
        isinstance(arr, np.ndarray)
        and arr.dtype == expected_dtype
        and arr.shape == expected_shape
        and arr.flags.c_contiguous
        and arr.flags.writeable
    ):
        raise ValueError(
            f"{fn_name}: {arg_name} must be a writable C-contiguous {expected_dtype} "
            f"numpy.ndarray of shape {expected_shape}, got "
            f"type={type(arr).__name__}, dtype={getattr(arr, 'dtype', None)}, shape={getattr(arr, 'shape', None)}"
        )
    return arr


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
def get_check_interleaved_av_spans_u8() -> Any:
    """Per-span O(N) zero-alloc interleave detector matching `vllm_omni` `audio_in_video.py` (`per_span=True`)."""

    @verified
    def stdlib_check_interleaved_av_spans_u8(is_video: Slice[u8], is_audio: Slice[u8]) -> i64:
        requires(len(is_video) >= 1)
        requires(len(is_video) == len(is_audio))
        requires(len(is_video) <= 50000000)
        ensures(result >= 0)
        ensures(result <= 1)
        n: i64 = len(is_video)
        v_first: i64 = n
        v_last: i64 = -1
        a_first: i64 = n
        a_last: i64 = -1
        for i in range(0, n):
            v: i64 = i64(is_video[i])
            a: i64 = i64(is_audio[i])
            if v == 0 and a == 0:
                if v_first < a_last and a_first < v_last:
                    return 1
                v_first = n
                v_last = -1
                a_first = n
                a_last = -1
            else:
                if v != 0:
                    if v_first == n:
                        v_first = i
                    v_last = i
                if a != 0:
                    if a_first == n:
                        a_first = i
                    a_last = i
        if v_first < a_last and a_first < v_last:
            return 1
        return 0

    return stdlib_check_interleaved_av_spans_u8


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
                    ax: f64 = abs(d)
                    if d < 0.0:
                        sign = 1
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
                            # `not (x >= 0)` also replaces NaN
                            if not (x0 >= 0.0):
                                x0 = 0.0
                            if x0 > 15.0:
                                x0 = 15.0
                            if not (x1 >= 0.0):
                                x1 = 0.0
                            if x1 > 15.0:
                                x1 = 15.0
                            q0: i64 = i64(x0)
                            q1: i64 = i64(x1)
                            out[r, ob] = u8(q0 + q1 * 16)
        return n_rows * n_blocks

    return stdlib_gguf_q4_0_requant_f32


@lru_cache(maxsize=1)
def get_fp8_e4m3fn_quant_f32() -> Any:
    """Verified `prange` fused FP8 (OCP E4M3FN) quantize with per-row scale (`satfinite`, max=448.0)."""

    @verified
    def stdlib_fp8_e4m3fn_quant_f32(
        src: Slice2D[f32],
        out_q: MutSlice2D[u8],
        out_scale: MutSlice[f32],
    ) -> i64:
        requires(rows(src) >= 1)
        requires(rows(src) <= 1000000)
        requires(cols(src) >= 1)
        requires(cols(src) <= 65536)
        requires(rows(out_q) == rows(src))
        requires(cols(out_q) == cols(src))
        requires(len(out_scale) == rows(src))
        requires(finite(src))
        ensures(result >= 1)
        n_rows: i64 = rows(src)
        n_cols: i64 = cols(src)
        inv_448: f32 = f32(1.0 / 448.0)
        min_scale: f32 = f32(1e-12)
        for r in prange(0, n_rows):
            amax0: f32 = f32(0.0)
            amax1: f32 = f32(0.0)
            amax2: f32 = f32(0.0)
            amax3: f32 = f32(0.0)
            n4_cnt: i64 = n_cols // 4
            n4: i64 = n4_cnt * 4
            for q4 in range(0, n4_cnt):
                c4: i64 = q4 * 4
                if c4 >= 0 and c4 + 3 < n_cols:
                    v0: f32 = src[r, c4]
                    v1: f32 = src[r, c4 + 1]
                    v2: f32 = src[r, c4 + 2]
                    v3: f32 = src[r, c4 + 3]
                    if v0 < f32(0.0):
                        v0 = f32(0.0) - v0
                    if v1 < f32(0.0):
                        v1 = f32(0.0) - v1
                    if v2 < f32(0.0):
                        v2 = f32(0.0) - v2
                    if v3 < f32(0.0):
                        v3 = f32(0.0) - v3
                    if v0 > amax0:
                        amax0 = v0
                    if v1 > amax1:
                        amax1 = v1
                    if v2 > amax2:
                        amax2 = v2
                    if v3 > amax3:
                        amax3 = v3
            amax: f32 = amax0
            if amax1 > amax:
                amax = amax1
            if amax2 > amax:
                amax = amax2
            if amax3 > amax:
                amax = amax3
            for c in range(n4, n_cols):
                v: f32 = src[r, c]
                if v < f32(0.0):
                    v = f32(0.0) - v
                if v > amax:
                    amax = v
            scale: f32 = amax * inv_448
            if scale < min_scale:
                scale = min_scale
            inv_s: f32 = f32(1.0e12)
            if scale > 0.0:
                inv_s = f32(1.0) / scale
            elif scale < 0.0:
                inv_s = f32(1.0) / scale
            out_scale[r] = scale
            for c in range(0, n_cols):
                x: f32 = src[r, c] * inv_s
                sign: i64 = 0
                ax: f32 = abs(x)
                if x < f32(0.0):
                    sign = 128
                if ax >= f32(448.0):
                    out_q[r, c] = u8(sign | 126)
                elif ax < f32(0.015625):
                    ms: i64 = i64(ax * f32(512.0) + f32(0.5))
                    if ms < 0:
                        ms = 0
                    if ms > 7:
                        ms = 7
                    out_q[r, c] = u8(sign | ms)
                else:
                    ev: i64 = 0
                    yv: f32 = ax
                    if yv >= f32(256.0):
                        yv = yv * f32(0.00390625)
                        ev = ev + 8
                    if yv >= f32(16.0):
                        yv = yv * f32(0.0625)
                        ev = ev + 4
                    if yv >= f32(4.0):
                        yv = yv * f32(0.25)
                        ev = ev + 2
                    if yv >= f32(2.0):
                        yv = yv * f32(0.5)
                        ev = ev + 1
                    if yv < f32(0.0625):
                        yv = yv * f32(16.0)
                        ev = ev - 4
                    if yv < f32(0.25):
                        yv = yv * f32(4.0)
                        ev = ev - 2
                    if yv < f32(0.5):
                        yv = yv * f32(2.0)
                        ev = ev - 1
                    if yv < f32(1.0):
                        yv = yv * f32(2.0)
                        ev = ev - 1
                    mm: i64 = i64((yv - f32(1.0)) * f32(8.0) + f32(0.5))
                    if mm >= 8:
                        mm = 0
                        ev = ev + 1
                    if mm < 0:
                        mm = 0
                    biased: i64 = ev + 7
                    if biased >= 15:
                        if mm >= 7:
                            mm = 6
                        out_q[r, c] = u8(sign | 120 | mm)
                    elif biased <= 0:
                        out_q[r, c] = u8(sign)
                    else:
                        out_q[r, c] = u8(sign | (biased << 3) | mm)
        return n_rows * n_cols

    return stdlib_fp8_e4m3fn_quant_f32


@lru_cache(maxsize=1)
def get_fp8_e4m3fn_dequant_u8() -> Any:
    """Verified `prange` branchless-LUT OCP E4M3FN dequantize (`out[r, c] = lut[q] * scale[r]`)."""

    @verified
    def stdlib_fp8_e4m3fn_dequant_u8(
        q_bytes: Slice2D[u8],
        scales: Slice[f32],
        lut: Slice[f32],
        out: MutSlice2D[f32],
    ) -> i64:
        requires(rows(q_bytes) >= 1)
        requires(rows(q_bytes) <= 1000000)
        requires(cols(q_bytes) >= 1)
        requires(cols(q_bytes) <= 65536)
        requires(len(scales) == rows(q_bytes))
        requires(len(lut) == 256)
        requires(rows(out) == rows(q_bytes))
        requires(cols(out) == cols(q_bytes))
        requires(finite(scales))
        requires(finite(lut))
        ensures(result >= 1)
        n_rows: i64 = rows(q_bytes)
        n_cols: i64 = cols(q_bytes)
        for r in prange(0, n_rows):
            sc: f32 = scales[r]
            for c in range(0, n_cols):
                idx: i64 = i64(q_bytes[r, c])
                if idx < 0:
                    idx = 0
                if idx > 255:
                    idx = 255
                out[r, c] = lut[idx] * sc
        return n_rows * n_cols

    return stdlib_fp8_e4m3fn_dequant_u8


@lru_cache(maxsize=1)
def get_int8_per_token_quant_seq_f32() -> Any:
    """Sequential (zero-`prange`-wakeup) symmetric INT8 per-token quantize for small batches."""

    @verified
    def stdlib_int8_per_token_quant_seq_f32(
        src: Slice2D[f32],
        out_q: MutSlice2D[i8],
        out_scale: MutSlice[f32],
    ) -> i64:
        requires(rows(src) >= 1)
        requires(rows(src) <= 1000000)
        requires(cols(src) >= 1)
        requires(cols(src) <= 65536)
        requires(rows(out_q) == rows(src))
        requires(cols(out_q) == cols(src))
        requires(len(out_scale) == rows(src))
        requires(finite(src))
        ensures(result >= 1)
        n_rows: i64 = rows(src)
        n_cols: i64 = cols(src)
        inv_127: f32 = f32(1.0 / 127.0)
        min_scale: f32 = f32(1e-12)
        for r in range(0, n_rows):
            amax0: f32 = f32(0.0)
            amax1: f32 = f32(0.0)
            amax2: f32 = f32(0.0)
            amax3: f32 = f32(0.0)
            n4_cnt: i64 = n_cols // 4
            n4: i64 = n4_cnt * 4
            for q4 in range(0, n4_cnt):
                c4: i64 = q4 * 4
                if c4 >= 0 and c4 + 3 < n_cols:
                    v0: f32 = src[r, c4]
                    v1: f32 = src[r, c4 + 1]
                    v2: f32 = src[r, c4 + 2]
                    v3: f32 = src[r, c4 + 3]
                    if v0 < f32(0.0):
                        v0 = f32(0.0) - v0
                    if v1 < f32(0.0):
                        v1 = f32(0.0) - v1
                    if v2 < f32(0.0):
                        v2 = f32(0.0) - v2
                    if v3 < f32(0.0):
                        v3 = f32(0.0) - v3
                    if v0 > amax0:
                        amax0 = v0
                    if v1 > amax1:
                        amax1 = v1
                    if v2 > amax2:
                        amax2 = v2
                    if v3 > amax3:
                        amax3 = v3
            amax: f32 = amax0
            if amax1 > amax:
                amax = amax1
            if amax2 > amax:
                amax = amax2
            if amax3 > amax:
                amax = amax3
            for c in range(n4, n_cols):
                v: f32 = src[r, c]
                if v < f32(0.0):
                    v = f32(0.0) - v
                if v > amax:
                    amax = v
            scale: f32 = amax * inv_127
            if scale < min_scale:
                scale = min_scale
            inv_s: f32 = f32(1.0e12)
            if scale > 0.0:
                inv_s = f32(1.0) / scale
            elif scale < 0.0:
                inv_s = f32(1.0) / scale
            out_scale[r] = scale
            for c in range(0, n_cols):
                xf: f32 = src[r, c] * inv_s + f32(128.5)
                if xf < f32(1.5):
                    xf = f32(1.5)
                if xf > f32(255.5):
                    xf = f32(255.5)
                qu: i32 = i32(xf)
                if qu < i32(1):
                    qu = i32(1)
                if qu > i32(255):
                    qu = i32(255)
                out_q[r, c] = i8(qu - i32(128))
        return n_rows * n_cols

    return stdlib_int8_per_token_quant_seq_f32


@lru_cache(maxsize=1)
def get_int8_per_token_quant_f32() -> Any:
    """Verified `prange` symmetric INT8 per-token quantize (`scale = amax / 127.0`)."""

    @verified
    def stdlib_int8_per_token_quant_f32(
        src: Slice2D[f32],
        out_q: MutSlice2D[i8],
        out_scale: MutSlice[f32],
    ) -> i64:
        requires(rows(src) >= 1)
        requires(rows(src) <= 1000000)
        requires(cols(src) >= 1)
        requires(cols(src) <= 65536)
        requires(rows(out_q) == rows(src))
        requires(cols(out_q) == cols(src))
        requires(len(out_scale) == rows(src))
        requires(finite(src))
        ensures(result >= 1)
        n_rows: i64 = rows(src)
        n_cols: i64 = cols(src)
        inv_127: f32 = f32(1.0 / 127.0)
        min_scale: f32 = f32(1e-12)
        for r in prange(0, n_rows):
            amax0: f32 = f32(0.0)
            amax1: f32 = f32(0.0)
            amax2: f32 = f32(0.0)
            amax3: f32 = f32(0.0)
            n4_cnt: i64 = n_cols // 4
            n4: i64 = n4_cnt * 4
            for q4 in range(0, n4_cnt):
                c4: i64 = q4 * 4
                if c4 >= 0 and c4 + 3 < n_cols:
                    v0: f32 = src[r, c4]
                    v1: f32 = src[r, c4 + 1]
                    v2: f32 = src[r, c4 + 2]
                    v3: f32 = src[r, c4 + 3]
                    if v0 < f32(0.0):
                        v0 = f32(0.0) - v0
                    if v1 < f32(0.0):
                        v1 = f32(0.0) - v1
                    if v2 < f32(0.0):
                        v2 = f32(0.0) - v2
                    if v3 < f32(0.0):
                        v3 = f32(0.0) - v3
                    if v0 > amax0:
                        amax0 = v0
                    if v1 > amax1:
                        amax1 = v1
                    if v2 > amax2:
                        amax2 = v2
                    if v3 > amax3:
                        amax3 = v3
            amax: f32 = amax0
            if amax1 > amax:
                amax = amax1
            if amax2 > amax:
                amax = amax2
            if amax3 > amax:
                amax = amax3
            for c in range(n4, n_cols):
                v: f32 = src[r, c]
                if v < f32(0.0):
                    v = f32(0.0) - v
                if v > amax:
                    amax = v
            scale: f32 = amax * inv_127
            if scale < min_scale:
                scale = min_scale
            inv_s: f32 = f32(1.0e12)
            if scale > 0.0:
                inv_s = f32(1.0) / scale
            elif scale < 0.0:
                inv_s = f32(1.0) / scale
            out_scale[r] = scale
            for c in range(0, n_cols):
                xf: f32 = src[r, c] * inv_s + f32(128.5)
                if xf < f32(1.5):
                    xf = f32(1.5)
                if xf > f32(255.5):
                    xf = f32(255.5)
                qu: i32 = i32(xf)
                if qu < i32(1):
                    qu = i32(1)
                if qu > i32(255):
                    qu = i32(255)
                out_q[r, c] = i8(qu - i32(128))
        return n_rows * n_cols

    return stdlib_int8_per_token_quant_f32


@lru_cache(maxsize=1)
def get_radix_match_batch_i64() -> Any:
    """Verified `prange` batched radix-cache prefix matcher (returns best matching row index)."""

    @verified
    def stdlib_radix_match_batch_i64(
        query: Slice[i64],
        keys: Slice2D[i64],
        key_lens: Slice[i32],
        out_match_lens: MutSlice[i32],
    ) -> i64:
        requires(len(query) >= 1)
        requires(len(query) <= 131072)
        requires(rows(keys) >= 1)
        requires(rows(keys) <= 65536)
        requires(cols(keys) >= 1)
        requires(cols(keys) <= 131072)
        requires(len(key_lens) == rows(keys))
        requires(len(out_match_lens) == rows(keys))
        ensures(result >= 0)
        q_len: i64 = len(query)
        n_keys: i64 = rows(keys)
        k_cap: i64 = cols(keys)
        for r in prange(0, n_keys):
            kl: i64 = i64(key_lens[r])
            if kl < 0:
                kl = 0
            if kl > k_cap:
                kl = k_cap
            lim: i64 = kl
            if q_len < lim:
                lim = q_len
            m: i64 = 0
            done: i64 = 0
            for j in range(0, lim):
                if done == 0:
                    if keys[r, j] == query[j]:
                        m = j + 1
                    else:
                        done = 1
            out_match_lens[r] = i32(m)
        best_r: i64 = 0
        best_m: i64 = -1
        for r in range(0, n_keys):
            mv: i64 = i64(out_match_lens[r])
            if mv > best_m:
                best_m = mv
                best_r = r
        return best_r

    return stdlib_radix_match_batch_i64


@lru_cache(maxsize=1)
def get_spec_decode_reject_sample_f32() -> Any:
    """Verified `prange` speculative-decoding rejection sampler + bonus token CDF selector.

    Standard draft-verification algorithm (Leviathan et al.) for LLM serving:
      1. For each request `b in [0, B)`, accept draft token `k in [0, K)` while
         `uniform_u[b, k] * max(draft_prob[b, k], eps) <= max(target_prob[b, k], 0)`.
      2. Stop at the first rejected position `acc = k`; copy accepted draft IDs into
         `out_tokens[b, 0..acc-1]`.
      3. Sample the bonus/fallback token `bonus_id` from `bonus_probs[b, 0..V-1]` using
         `bonus_u[b]` via a single-pass normalized CDF scan (falling back to argmax when
         the row sum is `<= 0`). Writes `out_tokens[b, acc] = bonus_id` and
         `out_accepted[b] = acc`.
    """

    @verified
    def stdlib_spec_decode_reject_sample_f32(
        draft_ids: Slice2D[i32],
        draft_probs: Slice2D[f32],
        target_probs: Slice2D[f32],
        uniform_u: Slice2D[f32],
        bonus_probs: Slice2D[f32],
        bonus_u: Slice[f32],
        eps: f32,
        out_tokens: MutSlice2D[i32],
        out_accepted: MutSlice[i32],
    ) -> i64:
        requires(rows(draft_ids) >= 1)
        requires(rows(draft_ids) <= 65536)
        requires(cols(draft_ids) >= 1)
        requires(cols(draft_ids) <= 64)
        requires(rows(draft_probs) == rows(draft_ids))
        requires(cols(draft_probs) == cols(draft_ids))
        requires(rows(target_probs) == rows(draft_ids))
        requires(cols(target_probs) == cols(draft_ids))
        requires(rows(uniform_u) == rows(draft_ids))
        requires(cols(uniform_u) == cols(draft_ids))
        requires(rows(bonus_probs) == rows(draft_ids))
        requires(cols(bonus_probs) >= 1)
        requires(cols(bonus_probs) <= 262144)
        requires(len(bonus_u) == rows(draft_ids))
        requires(rows(out_tokens) == rows(draft_ids))
        requires(cols(out_tokens) == cols(draft_ids) + 1)
        requires(len(out_accepted) == rows(draft_ids))
        requires(finite(draft_probs))
        requires(finite(target_probs))
        requires(finite(uniform_u))
        requires(finite(bonus_probs))
        requires(finite(bonus_u))
        requires(finite(eps))
        requires(eps > 0.0)
        ensures(result >= 0)
        bsz: i64 = rows(draft_ids)
        k_draft: i64 = cols(draft_ids)
        vocab: i64 = cols(bonus_probs)
        one_f: f32 = f32(1.0)
        zero_f: f32 = f32(0.0)
        total_acc: i64 = 0

        for b in prange(0, bsz):
            acc: i64 = 0
            stopped: i64 = 0
            for k in range(0, k_draft):
                if stopped == 0:
                    dp: f32 = draft_probs[b, k]
                    if dp < eps:
                        dp = eps
                    tp: f32 = target_probs[b, k]
                    if tp < zero_f:
                        tp = zero_f
                    u: f32 = uniform_u[b, k]
                    if u * dp <= tp:
                        out_tokens[b, k] = draft_ids[b, k]
                        acc = k + 1
                    else:
                        stopped = 1
            for k in range(acc, k_draft + 1):
                out_tokens[b, k] = i32(-1)
            out_accepted[b] = i32(acc)

            # Single-pass bonus/fallback token sampling from bonus_probs[b, :]
            row_sum: f32 = zero_f
            best_v: f32 = bonus_probs[b, 0]
            best_i: i64 = 0
            for v in range(0, vocab):
                pv: f32 = bonus_probs[b, v]
                if pv > zero_f:
                    row_sum = row_sum + pv
                if pv > best_v:
                    best_v = pv
                    best_i = v
            picked: i64 = best_i
            if row_sum > zero_f:
                bu: f32 = bonus_u[b]
                if bu < zero_f:
                    bu = zero_f
                if bu > one_f:
                    bu = one_f
                thresh: f32 = bu * row_sum
                cdf: f32 = zero_f
                found: i64 = 0
                for v in range(0, vocab):
                    if found == 0:
                        pv2: f32 = bonus_probs[b, v]
                        if pv2 > zero_f:
                            cdf = cdf + pv2
                            if cdf >= thresh:
                                picked = v
                                found = 1
            if acc >= 0 and acc <= k_draft:
                out_tokens[b, acc] = i32(picked)
        for b in range(0, bsz):
            acc_b: i64 = i64(out_accepted[b])
            if acc_b > 0 and acc_b <= k_draft:
                total_acc = total_acc + acc_b
        return total_acc

    return stdlib_spec_decode_reject_sample_f32


@lru_cache(maxsize=1)
def get_prepare_block_tables_i32() -> Any:
    """Verified zero-alloc PagedAttention scheduler metadata builder (`slot_mapping`, `seq_lens`, `num_blocks`)."""

    @verified
    def stdlib_prepare_block_tables_i32(
        req_num_computed: Slice[i32],
        req_num_scheduled: Slice[i32],
        block_tables: Slice2D[i32],
        query_start_loc: Slice[i32],
        block_size: i64,
        out_slot_mapping: MutSlice[i64],
        out_seq_lens: MutSlice[i32],
        out_num_blocks: MutSlice[i32],
    ) -> i64:
        requires(len(req_num_computed) >= 1)
        requires(len(req_num_computed) <= 65536)
        requires(len(req_num_scheduled) == len(req_num_computed))
        requires(rows(block_tables) == len(req_num_computed))
        requires(cols(block_tables) >= 1)
        requires(cols(block_tables) <= 65536)
        requires(len(query_start_loc) == len(req_num_computed) + 1)
        requires(block_size >= 1)
        requires(block_size <= 4096)
        requires(len(out_slot_mapping) >= 1)
        requires(len(out_slot_mapping) <= 4194304)
        requires(len(out_seq_lens) == len(req_num_computed))
        requires(len(out_num_blocks) == len(req_num_computed))
        ensures(result >= 0)
        bsz: i64 = len(req_num_computed)
        max_blks: i64 = cols(block_tables)
        n_slots: i64 = len(out_slot_mapping)
        written: i64 = 0

        for b in range(0, bsz):
            comp: i64 = i64(req_num_computed[b])
            sched: i64 = i64(req_num_scheduled[b])
            if comp < 0:
                comp = 0
            if comp > 1073741824:
                comp = 1073741824
            if sched < 0:
                sched = 0
            if sched > 1073741824:
                sched = 1073741824
            seq_len: i64 = comp + sched
            if seq_len > 2147483647:
                seq_len = 2147483647
            out_seq_lens[b] = i32(seq_len)
            n_blks: i64 = 0
            if seq_len > 0:
                n_blks = (seq_len + block_size - 1) // block_size
            out_num_blocks[b] = i32(n_blks)

            q0: i64 = i64(query_start_loc[b])
            if q0 < 0:
                q0 = 0
            if q0 > n_slots:
                q0 = n_slots
            q_lim: i64 = n_slots - q0
            cnt: i64 = sched
            if cnt > q_lim:
                cnt = q_lim
            for j in range(0, cnt):
                pos: i64 = comp + j
                lblk: i64 = pos // block_size
                boff: i64 = pos % block_size
                slot_val: i64 = -1
                if lblk >= 0 and lblk < max_blks:
                    pblk: i64 = i64(block_tables[b, lblk])
                    if pblk >= 0 and pblk <= 268435456:
                        slot_val = pblk * block_size + boff
                s_idx: i64 = q0 + j
                if s_idx >= 0 and s_idx < n_slots:
                    out_slot_mapping[s_idx] = slot_val
                    written = written + 1
        return written

    return stdlib_prepare_block_tables_i32


_FP8_E4M3FN_LUT: Any = None
_FP8_QUANT_FN: Any = None
_FP8_DEQUANT_FN: Any = None
_INT8_SEQ_FN: Any = None
_INT8_PAR_FN: Any = None
_RADIX_BATCH_FN: Any = None
_SPEC_REJECT_FN: Any = None
_PREP_BT_FN: Any = None


def _get_fp8_e4m3fn_lut_f32() -> Any:
    global _FP8_E4M3FN_LUT
    if _FP8_E4M3FN_LUT is not None:
        return _FP8_E4M3FN_LUT
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        man = b & 0x07
        if exp == 0:
            lut[b] = sign * (man / 8.0) * (2.0**-6)
        elif exp == 15 and man == 7:
            lut[b] = 0.0
        else:
            lut[b] = sign * (1.0 + man / 8.0) * (2.0 ** (exp - 7))
    _FP8_E4M3FN_LUT = lut
    return lut


def fp8_e4m3fn_quant_f32(
    src_2d: Any,
    out_q: Optional[Any] = None,
    out_scale: Optional[Any] = None,
) -> PyTuple[Any, Any]:
    """Per-row OCP FP8 E4M3FN (`satfinite`, max=448.0, 0 NaN bytes) quantization."""
    global _FP8_QUANT_FN
    if np is None:
        raise ImportError("fp8_e4m3fn_quant_f32 requires numpy")
    sa = np.ascontiguousarray(src_2d, dtype=np.float32)
    if sa.ndim != 2:
        raise ValueError(f"fp8_e4m3fn_quant_f32 expects a 2D array, got shape {sa.shape}")
    nr, nc = int(sa.shape[0]), int(sa.shape[1])
    oq = np.empty((nr, nc), dtype=np.uint8) if out_q is None else _validate_out_array(
        out_q, (nr, nc), np.uint8, "fp8_e4m3fn_quant_f32", "out_q"
    )
    os_ = np.empty(nr, dtype=np.float32) if out_scale is None else _validate_out_array(
        out_scale, (nr,), np.float32, "fp8_e4m3fn_quant_f32", "out_scale"
    )
    if nr == 0 or nc == 0:
        if nr > 0:
            os_.fill(np.float32(1e-12))
        return oq, os_
    fn = _FP8_QUANT_FN
    if fn is None:
        fn = get_fp8_e4m3fn_quant_f32()
        _FP8_QUANT_FN = fn
    fn(sa, oq, os_)
    return oq, os_


def fp8_e4m3fn_dequant_u8(
    q_2d: Any,
    scales: Any,
    out: Optional[Any] = None,
) -> Any:
    """Branchless-LUT OCP FP8 E4M3FN per-row dequantization (`out[r, c] = lut[q] * scales[r]`)."""
    global _FP8_DEQUANT_FN
    if np is None:
        raise ImportError("fp8_e4m3fn_dequant_u8 requires numpy")
    qa = np.ascontiguousarray(q_2d, dtype=np.uint8)
    if qa.ndim != 2:
        raise ValueError(f"fp8_e4m3fn_dequant_u8 expects 2D q_2d, got shape {qa.shape}")
    sca = np.ascontiguousarray(scales, dtype=np.float32)
    if sca.ndim != 1 or sca.shape[0] != qa.shape[0]:
        raise ValueError(
            f"fp8_e4m3fn_dequant_u8 expects 1D scales of length {qa.shape[0]}, got shape {sca.shape}"
        )
    nr, nc = int(qa.shape[0]), int(qa.shape[1])
    oa = np.empty((nr, nc), dtype=np.float32) if out is None else _validate_out_array(
        out, (nr, nc), np.float32, "fp8_e4m3fn_dequant_u8", "out"
    )
    if nr == 0 or nc == 0:
        return oa
    fn = _FP8_DEQUANT_FN
    if fn is None:
        fn = get_fp8_e4m3fn_dequant_u8()
        _FP8_DEQUANT_FN = fn
    fn(qa, sca, _get_fp8_e4m3fn_lut_f32(), oa)
    return oa


def int8_per_token_quant_f32(
    src_2d: Any,
    out_q: Optional[Any] = None,
    out_scale: Optional[Any] = None,
) -> PyTuple[Any, Any]:
    """Symmetric per-token INT8 quantization (`scale = max(amax / 127.0, 1e-12)`)."""
    global _INT8_SEQ_FN, _INT8_PAR_FN
    if np is None:
        raise ImportError("int8_per_token_quant_f32 requires numpy")
    sa = np.ascontiguousarray(src_2d, dtype=np.float32)
    if sa.ndim != 2:
        raise ValueError(f"int8_per_token_quant_f32 expects a 2D array, got shape {sa.shape}")
    nr, nc = int(sa.shape[0]), int(sa.shape[1])
    oq = np.empty((nr, nc), dtype=np.int8) if out_q is None else _validate_out_array(
        out_q, (nr, nc), np.int8, "int8_per_token_quant_f32", "out_q"
    )
    os_ = np.empty(nr, dtype=np.float32) if out_scale is None else _validate_out_array(
        out_scale, (nr,), np.float32, "int8_per_token_quant_f32", "out_scale"
    )
    if nr == 0 or nc == 0:
        if nr > 0:
            os_.fill(np.float32(1e-12))
        return oq, os_
    if nr < 16 or nr * nc < 32768:
        fn = _INT8_SEQ_FN
        if fn is None:
            fn = get_int8_per_token_quant_seq_f32()
            _INT8_SEQ_FN = fn
    else:
        fn = _INT8_PAR_FN
        if fn is None:
            fn = get_int8_per_token_quant_f32()
            _INT8_PAR_FN = fn
    fn(sa, oq, os_)
    return oq, os_


def radix_match_batch_i64(
    query: Any,
    keys_2d: Any,
    key_lens: Any,
    out_match_lens: Optional[Any] = None,
) -> PyTuple[int, Any]:
    """Batched radix-cache prefix matcher returning `(best_row_idx, match_lens)`."""
    global _RADIX_BATCH_FN
    if np is None:
        raise ImportError("radix_match_batch_i64 requires numpy")
    qa = np.ascontiguousarray(query, dtype=np.int64)
    if qa.ndim != 1:
        raise ValueError(f"radix_match_batch_i64 expects 1D query, got shape {qa.shape}")
    ka = np.ascontiguousarray(keys_2d, dtype=np.int64)
    if ka.ndim != 2:
        raise ValueError(f"radix_match_batch_i64 expects 2D keys_2d, got shape {ka.shape}")
    kla = np.ascontiguousarray(key_lens, dtype=np.int32)
    if kla.ndim != 1 or kla.shape[0] != ka.shape[0]:
        raise ValueError(
            f"radix_match_batch_i64 expects 1D key_lens of length {ka.shape[0]}, got shape {kla.shape}"
        )
    nk, kcap = int(ka.shape[0]), int(ka.shape[1])
    oa = np.empty(nk, dtype=np.int32) if out_match_lens is None else _validate_out_array(
        out_match_lens, (nk,), np.int32, "radix_match_batch_i64", "out_match_lens"
    )
    if nk == 0:
        return 0, oa
    if qa.size == 0 or kcap == 0:
        oa.fill(0)
        return 0, oa
    fn = _RADIX_BATCH_FN
    if fn is None:
        fn = get_radix_match_batch_i64()
        _RADIX_BATCH_FN = fn
    best_r = int(fn(qa, ka, kla, oa))
    return best_r, oa


def spec_decode_reject_sample_f32(
    draft_ids: Any,
    draft_probs: Any,
    target_probs: Any,
    uniform_u: Any,
    bonus_probs: Any,
    bonus_u: Any,
    eps: float = 1e-12,
    out_tokens: Optional[Any] = None,
    out_accepted: Optional[Any] = None,
) -> PyTuple[Any, Any, int]:
    """High-level wrapper for verified speculative-decoding rejection sampling."""
    global _SPEC_REJECT_FN
    if np is None:
        raise ImportError("spec_decode_reject_sample_f32 requires numpy")
    eps_f32 = _check_finite_f32(eps, "eps")
    if eps_f32 <= 0.0:
        raise ValueError(f"eps must be strictly positive in float32, got {eps!r}")
    d_ids = np.ascontiguousarray(draft_ids, dtype=np.int32)
    d_p = np.ascontiguousarray(draft_probs, dtype=np.float32)
    t_p = np.ascontiguousarray(target_probs, dtype=np.float32)
    u_arr = np.ascontiguousarray(uniform_u, dtype=np.float32)
    b_p = np.ascontiguousarray(bonus_probs, dtype=np.float32)
    b_u = np.ascontiguousarray(bonus_u, dtype=np.float32)
    if d_ids.ndim != 2:
        raise ValueError(f"draft_ids must be 2D (B, K), got shape {d_ids.shape}")
    bsz, k_draft = int(d_ids.shape[0]), int(d_ids.shape[1])
    if d_p.shape != (bsz, k_draft) or t_p.shape != (bsz, k_draft) or u_arr.shape != (bsz, k_draft):
        raise ValueError(
            f"draft_probs {d_p.shape}, target_probs {t_p.shape}, uniform_u {u_arr.shape} "
            f"must match draft_ids shape {(bsz, k_draft)}"
        )
    if b_p.ndim != 2 or b_p.shape[0] != bsz:
        raise ValueError(f"bonus_probs must have shape ({bsz}, V), got {b_p.shape}")
    if b_u.ndim != 1 or b_u.shape[0] != bsz:
        raise ValueError(f"bonus_u must have shape ({bsz},), got {b_u.shape}")
    ot = np.empty((bsz, k_draft + 1), dtype=np.int32) if out_tokens is None else _validate_out_array(
        out_tokens, (bsz, k_draft + 1), np.int32, "spec_decode_reject_sample_f32", "out_tokens"
    )
    oa = np.empty(bsz, dtype=np.int32) if out_accepted is None else _validate_out_array(
        out_accepted, (bsz,), np.int32, "spec_decode_reject_sample_f32", "out_accepted"
    )
    if bsz == 0:
        return ot, oa, 0
    if k_draft < 1 or k_draft > 64:
        raise ValueError(f"K (cols of draft_ids) must be in [1, 64], got {k_draft}")
    if b_p.shape[1] < 1 or b_p.shape[1] > 262144:
        raise ValueError(f"vocab (cols of bonus_probs) must be in [1, 262144], got {b_p.shape[1]}")
    fn = _SPEC_REJECT_FN
    if fn is None:
        fn = get_spec_decode_reject_sample_f32()
        _SPEC_REJECT_FN = fn
    total_acc = int(fn(d_ids, d_p, t_p, u_arr, b_p, b_u, eps_f32, ot, oa))
    return ot, oa, total_acc


def prepare_block_tables_i32(
    req_num_computed: Any,
    req_num_scheduled: Any,
    block_tables: Any,
    query_start_loc: Any,
    block_size: int,
    out_slot_mapping: Optional[Any] = None,
    out_seq_lens: Optional[Any] = None,
    out_num_blocks: Optional[Any] = None,
) -> PyTuple[Any, Any, Any, int]:
    """High-level wrapper for verified PagedAttention scheduler metadata prep."""
    global _PREP_BT_FN
    if np is None:
        raise ImportError("prepare_block_tables_i32 requires numpy")
    bs = int(block_size)
    if bs < 1 or bs > 4096:
        raise ValueError(f"block_size must be in [1, 4096], got {bs}")
    comp = np.ascontiguousarray(req_num_computed, dtype=np.int32)
    sched = np.ascontiguousarray(req_num_scheduled, dtype=np.int32)
    bt = np.ascontiguousarray(block_tables, dtype=np.int32)
    qsl = np.ascontiguousarray(query_start_loc, dtype=np.int32)
    if comp.ndim != 1 or sched.ndim != 1 or comp.shape != sched.shape:
        raise ValueError(
            f"req_num_computed {comp.shape} and req_num_scheduled {sched.shape} must be equal-length 1D arrays"
        )
    bsz = int(comp.shape[0])
    if bt.ndim != 2 or bt.shape[0] != bsz:
        raise ValueError(f"block_tables must have shape ({bsz}, max_blocks), got {bt.shape}")
    if qsl.ndim != 1 or qsl.shape[0] != bsz + 1:
        raise ValueError(f"query_start_loc must have shape ({bsz + 1},), got {qsl.shape}")
    total_tok = int(qsl[-1])
    if total_tok < 0:
        raise ValueError(f"query_start_loc[-1] must be >= 0, got {total_tok}")
    if out_slot_mapping is None:
        osm = np.full(max(1, total_tok), -1, dtype=np.int64)
    else:
        if not (
            isinstance(out_slot_mapping, np.ndarray)
            and out_slot_mapping.dtype == np.int64
            and out_slot_mapping.ndim == 1
            and out_slot_mapping.flags.c_contiguous
            and out_slot_mapping.flags.writeable
        ):
            raise ValueError(
                "prepare_block_tables_i32: out_slot_mapping must be a writable C-contiguous 1D int64 numpy.ndarray"
            )
        if out_slot_mapping.size < max(1, total_tok) and bsz > 0:
            raise ValueError(
                f"prepare_block_tables_i32: out_slot_mapping length must be >= {max(1, total_tok)}, got {out_slot_mapping.size}"
            )
        osm = out_slot_mapping
    osl = np.empty(bsz, dtype=np.int32) if out_seq_lens is None else _validate_out_array(
        out_seq_lens, (bsz,), np.int32, "prepare_block_tables_i32", "out_seq_lens"
    )
    onb = np.empty(bsz, dtype=np.int32) if out_num_blocks is None else _validate_out_array(
        out_num_blocks, (bsz,), np.int32, "prepare_block_tables_i32", "out_num_blocks"
    )
    if bsz == 0:
        return osm[:0], osl, onb, 0
    if bt.shape[1] < 1 or bt.shape[1] > 65536:
        raise ValueError(f"cols(block_tables) must be in [1, 65536], got {bt.shape[1]}")
    fn = _PREP_BT_FN
    if fn is None:
        fn = get_prepare_block_tables_i32()
        _PREP_BT_FN = fn
    written = int(fn(comp, sched, bt, qsl, bs, osm, osl, onb))
    return osm[:total_tok], osl, onb, written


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


def check_interleaved_av_u8(is_video: Any, is_audio: Any, *, per_span: bool = False) -> bool:
    """O(N) zero-alloc run detector returning `True` iff video and audio token spans interleave.

    Modes:
      - `per_span=False` (default): global sequence check across all positions.
      - `per_span=True`: checks each contiguous `(is_video | is_audio)` span independently
        (`video_first < audio_last and audio_first < video_last`), matching
        `vllm_omni.model_executor.models.common.audio_in_video.check_interleaved_audio_video`.
    """
    kfn = get_check_interleaved_av_spans_u8() if per_span else get_check_interleaved_av_u8()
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
        return bool(kfn(va, aa))

    va_py = array("B", (1 if v else 0 for v in is_video))
    aa_py = array("B", (1 if a else 0 for a in is_audio))
    if len(va_py) != len(aa_py):
        raise ValueError(f"is_video ({len(va_py)}) and is_audio ({len(aa_py)}) length mismatch")
    if len(va_py) == 0:
        return False
    return bool(kfn(va_py, aa_py))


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


@lru_cache(maxsize=1)
def get_ngram_lookup_i32() -> Any:
    """Verified O(N) KMP n-gram suffix matcher over `Slice[i32]` (zero-Numba replacement for vLLM/vLLM-Omni)."""

    @verified
    def stdlib_ngram_lookup_i32(
        origin_tokens: Slice[i32],
        min_ngram: i64,
        max_ngram: i64,
        max_model_len: i64,
        k: i64,
        out_span: MutSlice[i64],
    ) -> i64:
        requires(len(origin_tokens) >= 1)
        requires(len(origin_tokens) <= 10000000)
        requires(min_ngram >= 1)
        requires(min_ngram <= 4096)
        requires(max_ngram >= min_ngram)
        requires(max_ngram <= 4096)
        requires(max_model_len >= 0)
        requires(max_model_len <= 100000000)
        requires(k >= 0)
        requires(k <= 1000000)
        requires(len(out_span) >= 2)
        ensures(result >= 0)
        total_token: i64 = len(origin_tokens)
        if total_token < min_ngram:
            out_span[0] = 0
            out_span[1] = 0
            return 0
        eff_k: i64 = k
        rem_model: i64 = max_model_len - total_token
        if rem_model < eff_k:
            eff_k = rem_model
        if eff_k <= 0:
            out_span[0] = 0
            out_span[1] = 0
            return 0
        lps: LocalArray[i32, 4096] = local_array(i32, 4096)
        for z in range(0, max_ngram):
            lps[z] = i32(0)
        longest_ngram: i64 = 0
        position: i64 = 0
        prev_lps: i64 = 0
        i: i64 = 1
        max_steps: i64 = total_token * 2 + 2
        for _step in range(0, max_steps):
            if i >= total_token:
                break
            idx_a: i64 = total_token - 1 - prev_lps
            idx_b: i64 = total_token - 1 - i
            if idx_a < 0 or idx_a >= total_token or idx_b < 0 or idx_b >= total_token:
                break
            if origin_tokens[idx_a] == origin_tokens[idx_b]:
                prev_lps = prev_lps + 1
                if prev_lps >= longest_ngram:
                    longest_ngram = prev_lps
                    position = i
                if i < max_ngram:
                    lps[i] = i32(prev_lps)
                if prev_lps == max_ngram:
                    prev_lps = i64(lps[max_ngram - 1])
                    if prev_lps < 0:
                        prev_lps = 0
                    if prev_lps >= max_ngram:
                        prev_lps = max_ngram - 1
                i = i + 1
            elif prev_lps != 0:
                p_idx: i64 = prev_lps - 1
                if p_idx < 0:
                    p_idx = 0
                if p_idx >= max_ngram:
                    p_idx = max_ngram - 1
                prev_lps = i64(lps[p_idx])
                if prev_lps < 0:
                    prev_lps = 0
                if prev_lps >= max_ngram:
                    prev_lps = max_ngram - 1
            else:
                i = i + 1
        if longest_ngram < min_ngram:
            out_span[0] = 0
            out_span[1] = 0
            return 0
        start_pos: i64 = total_token - 1 - position + longest_ngram
        if start_pos < 0:
            start_pos = 0
        if start_pos > total_token:
            start_pos = total_token
        avail: i64 = total_token - start_pos
        if avail < eff_k:
            eff_k = avail
        if eff_k < 0:
            eff_k = 0
        out_span[0] = start_pos
        out_span[1] = eff_k
        return eff_k

    return stdlib_ngram_lookup_i32


@lru_cache(maxsize=1)
def get_ngram_lookup_i64() -> Any:
    """Verified O(N) KMP n-gram suffix matcher over `Slice[i64]` (zero-Numba replacement for vLLM/vLLM-Omni)."""

    @verified
    def stdlib_ngram_lookup_i64(
        origin_tokens: Slice[i64],
        min_ngram: i64,
        max_ngram: i64,
        max_model_len: i64,
        k: i64,
        out_span: MutSlice[i64],
    ) -> i64:
        requires(len(origin_tokens) >= 1)
        requires(len(origin_tokens) <= 10000000)
        requires(min_ngram >= 1)
        requires(min_ngram <= 4096)
        requires(max_ngram >= min_ngram)
        requires(max_ngram <= 4096)
        requires(max_model_len >= 0)
        requires(max_model_len <= 100000000)
        requires(k >= 0)
        requires(k <= 1000000)
        requires(len(out_span) >= 2)
        ensures(result >= 0)
        total_token: i64 = len(origin_tokens)
        if total_token < min_ngram:
            out_span[0] = 0
            out_span[1] = 0
            return 0
        eff_k: i64 = k
        rem_model: i64 = max_model_len - total_token
        if rem_model < eff_k:
            eff_k = rem_model
        if eff_k <= 0:
            out_span[0] = 0
            out_span[1] = 0
            return 0
        lps: LocalArray[i32, 4096] = local_array(i32, 4096)
        for z in range(0, max_ngram):
            lps[z] = i32(0)
        longest_ngram: i64 = 0
        position: i64 = 0
        prev_lps: i64 = 0
        i: i64 = 1
        max_steps: i64 = total_token * 2 + 2
        for _step in range(0, max_steps):
            if i >= total_token:
                break
            idx_a: i64 = total_token - 1 - prev_lps
            idx_b: i64 = total_token - 1 - i
            if idx_a < 0 or idx_a >= total_token or idx_b < 0 or idx_b >= total_token:
                break
            if origin_tokens[idx_a] == origin_tokens[idx_b]:
                prev_lps = prev_lps + 1
                if prev_lps >= longest_ngram:
                    longest_ngram = prev_lps
                    position = i
                if i < max_ngram:
                    lps[i] = i32(prev_lps)
                if prev_lps == max_ngram:
                    prev_lps = i64(lps[max_ngram - 1])
                    if prev_lps < 0:
                        prev_lps = 0
                    if prev_lps >= max_ngram:
                        prev_lps = max_ngram - 1
                i = i + 1
            elif prev_lps != 0:
                p_idx: i64 = prev_lps - 1
                if p_idx < 0:
                    p_idx = 0
                if p_idx >= max_ngram:
                    p_idx = max_ngram - 1
                prev_lps = i64(lps[p_idx])
                if prev_lps < 0:
                    prev_lps = 0
                if prev_lps >= max_ngram:
                    prev_lps = max_ngram - 1
            else:
                i = i + 1
        if longest_ngram < min_ngram:
            out_span[0] = 0
            out_span[1] = 0
            return 0
        start_pos: i64 = total_token - 1 - position + longest_ngram
        if start_pos < 0:
            start_pos = 0
        if start_pos > total_token:
            start_pos = total_token
        avail: i64 = total_token - start_pos
        if avail < eff_k:
            eff_k = avail
        if eff_k < 0:
            eff_k = 0
        out_span[0] = start_pos
        out_span[1] = eff_k
        return eff_k

    return stdlib_ngram_lookup_i64


@lru_cache(maxsize=1)
def get_kv_slot_gather_i64() -> Any:
    """Verified single-pass CSR KV-cache slot gather (`block_id * block_size + offset`) with zero division/mod in the token loop."""

    @verified
    def stdlib_kv_slot_gather_i64(
        flat_blocks: Slice[i64],
        block_offsets: Slice[i64],
        block_counts: Slice[i64],
        start_pos: Slice[i64],
        sched_counts: Slice[i64],
        out_offsets: Slice[i64],
        block_size: i64,
        out_slots: MutSlice[i64],
    ) -> i64:
        requires(len(flat_blocks) >= 1)
        requires(len(flat_blocks) <= 50000000)
        requires(len(block_offsets) >= 1)
        requires(len(block_offsets) <= 1000000)
        requires(len(block_counts) == len(block_offsets))
        requires(len(start_pos) == len(block_offsets))
        requires(len(sched_counts) == len(block_offsets))
        requires(len(out_offsets) == len(block_offsets))
        requires(block_size >= 1)
        requires(block_size <= 65536)
        requires(len(out_slots) >= 1)
        requires(len(out_slots) <= 50000000)
        ensures(result >= -1)
        n_reqs: i64 = len(block_offsets)
        n_fb: i64 = len(flat_blocks)
        n_out: i64 = len(out_slots)
        # Validate every request's bounds before writing (returns -1 on out-of-range block/pos)
        for r in range(0, n_reqs):
            cnt: i64 = sched_counts[r]
            if cnt < 0 or cnt > 10000000:
                return -1
            if cnt > 0:
                sp: i64 = start_pos[r]
                bo: i64 = block_offsets[r]
                bc: i64 = block_counts[r]
                oo: i64 = out_offsets[r]
                if sp < 0 or sp > 100000000 or bo < 0 or bc < 0 or oo < 0:
                    return -1
                if bo > n_fb or bc > n_fb - bo or oo > n_out or cnt > n_out - oo:
                    return -1
                last_blk: i64 = (sp + cnt - 1) // block_size
                if last_blk >= bc:
                    return -1
        total_written: i64 = 0
        for r in range(0, n_reqs):
            cnt: i64 = sched_counts[r]
            if cnt > 0 and cnt <= 10000000:
                sp: i64 = start_pos[r]
                bo: i64 = block_offsets[r]
                oo: i64 = out_offsets[r]
                if sp >= 0 and sp <= 100000000 and bo >= 0 and bo <= n_fb and oo >= 0 and oo <= n_out:
                    blk_idx: i64 = sp // block_size
                    rem: i64 = sp - blk_idx * block_size
                    for j in range(0, cnt):
                        fb_i: i64 = bo + blk_idx
                        out_i: i64 = oo + j
                        if fb_i >= 0 and fb_i < n_fb and out_i >= 0 and out_i < n_out:
                            bid: i64 = flat_blocks[fb_i]
                            if bid < 0 or bid > 1000000000:
                                return -1
                            out_slots[out_i] = bid * block_size + rem
                        rem = rem + 1
                        if rem == block_size:
                            rem = 0
                            blk_idx = blk_idx + 1
                    total_written = total_written + cnt
        return total_written

    return stdlib_kv_slot_gather_i64


_NGRAM_I32_FN: Any = None
_NGRAM_I64_FN: Any = None
_KV_SLOT_GATHER_FN: Any = None


def ngram_lookup(
    origin_tokens: Any,
    min_ngram: int,
    max_ngram: int,
    max_model_len: int,
    k: int,
) -> Any:
    """Drop-in zero-Numba replacement for `vllm_omni.core.sched.ngram_lookup.find_longest_matched_ngram_and_propose_tokens`.

    Finds the longest suffix n-gram in `[min_ngram, max_ngram]` matching an earlier position in
    `origin_tokens` (earliest original position on tie) via verified O(N) KMP and returns the
    zero-copy proposed token slice of length `<= min(k, max_model_len - len(origin_tokens))`.
    """
    global _NGRAM_I32_FN, _NGRAM_I64_FN
    min_n = int(min_ngram)
    max_n = int(max_ngram)
    max_ml = int(max_model_len)
    ki = int(k)
    if min_n < 1 or min_n > 4096:
        raise ValueError(f"min_ngram must be in [1, 4096], got {min_n}")
    if max_n < min_n or max_n > 4096:
        raise ValueError(f"max_ngram must be in [{min_n}, 4096], got {max_n}")
    if max_ml < 0 or max_ml > 100000000:
        raise ValueError(f"max_model_len must be in [0, 100000000], got {max_ml}")
    if ki < 0 or ki > 1000000:
        raise ValueError(f"k must be in [0, 1000000], got {ki}")

    if np is not None:
        if isinstance(origin_tokens, np.ndarray) and origin_tokens.ndim == 1 and origin_tokens.flags.c_contiguous:
            if origin_tokens.dtype == np.int32:
                toks = origin_tokens
                use_i32 = True
            elif origin_tokens.dtype == np.int64:
                toks = origin_tokens
                use_i32 = False
            else:
                toks = np.ascontiguousarray(origin_tokens, dtype=np.int64).ravel()
                use_i32 = False
        else:
            arr = np.asarray(origin_tokens)
            if arr.dtype == np.int32:
                toks = np.ascontiguousarray(arr, dtype=np.int32).ravel()
                use_i32 = True
            else:
                toks = np.ascontiguousarray(arr, dtype=np.int64).ravel()
                use_i32 = False
        n = int(toks.size)
        if n < min_n or ki <= 0 or max_ml - n <= 0:
            return toks[:0]
        span = np.empty(2, dtype=np.int64)
        if use_i32:
            fn = _NGRAM_I32_FN
            if fn is None:
                fn = get_ngram_lookup_i32()
                _NGRAM_I32_FN = fn
        else:
            fn = _NGRAM_I64_FN
            if fn is None:
                fn = get_ngram_lookup_i64()
                _NGRAM_I64_FN = fn
        out_k = int(fn(toks, min_n, max_n, max_ml, ki, span))
        if out_k <= 0:
            return toks[:0]
        st = int(span[0])
        return toks[st : st + out_k]

    toks_py = array("q", (int(v) for v in origin_tokens))
    n = len(toks_py)
    if n < min_n or ki <= 0 or max_ml - n <= 0:
        return []
    span_py = array("q", [0, 0])
    fn = _NGRAM_I64_FN
    if fn is None:
        fn = get_ngram_lookup_i64()
        _NGRAM_I64_FN = fn
    out_k = int(fn(toks_py, min_n, max_n, max_ml, ki, span_py))
    if out_k <= 0:
        return []
    st = int(span_py[0])
    return list(toks_py[st : st + out_k])


def kv_slot_gather_i64(
    flat_blocks: Any,
    block_offsets: Any,
    block_counts: Any,
    start_pos: Any,
    sched_counts: Any,
    block_size: int,
    out: Optional[Any] = None,
) -> Any:
    """Single-pass verified KV-cache slot gather (`MRv2FullAttentionGroupView.step_slots_cpu` replacement).

    Maps per-request `(start_pos[r] + j)` to `flat_blocks[block_offsets[r] + pos // bs] * bs + pos % bs`
    with zero intermediate `np.arange` / `concatenate` allocations and zero inner-loop division/modulo.
    Raises `ValueError` if any scheduled position exceeds its request's recorded block count.
    """
    global _KV_SLOT_GATHER_FN
    bs = int(block_size)
    if bs < 1 or bs > 65536:
        raise ValueError(f"block_size must be in [1, 65536], got {bs}")
    if np is None:
        raise ImportError("kv_slot_gather_i64 requires numpy")
    fb = np.ascontiguousarray(flat_blocks, dtype=np.int64).ravel()
    bo = np.ascontiguousarray(block_offsets, dtype=np.int64).ravel()
    bc = np.ascontiguousarray(block_counts, dtype=np.int64).ravel()
    sp = np.ascontiguousarray(start_pos, dtype=np.int64).ravel()
    sc = np.ascontiguousarray(sched_counts, dtype=np.int64).ravel()
    n_reqs = int(bo.size)
    if bc.size != n_reqs or sp.size != n_reqs or sc.size != n_reqs:
        raise ValueError("block_offsets, block_counts, start_pos, and sched_counts must have equal length")
    if n_reqs == 0:
        if out is not None:
            if not (isinstance(out, np.ndarray) and out.dtype == np.int64 and out.ndim == 1 and out.flags.c_contiguous and out.flags.writeable):
                raise ValueError("out must be a writable C-contiguous 1D int64 numpy.ndarray")
            return out[:0]
        return np.empty(0, dtype=np.int64)
    if np.any(sc < 0):
        raise ValueError("sched_counts must be non-negative")
    oo = np.empty(n_reqs, dtype=np.int64)
    oo[0] = 0
    if n_reqs > 1:
        np.cumsum(sc[:-1], out=oo[1:])
    total_tokens = int(oo[-1] + sc[-1])
    if total_tokens == 0:
        if out is not None:
            if not (isinstance(out, np.ndarray) and out.dtype == np.int64 and out.ndim == 1 and out.flags.c_contiguous and out.flags.writeable):
                raise ValueError("out must be a writable C-contiguous 1D int64 numpy.ndarray")
            return out[:0]
        return np.empty(0, dtype=np.int64)
    if fb.size == 0:
        raise ValueError("flat_blocks cannot be empty when scheduled tokens > 0")
    if out is None:
        out_arr = np.empty(total_tokens, dtype=np.int64)
    else:
        if not (isinstance(out, np.ndarray) and out.dtype == np.int64 and out.ndim == 1 and out.flags.c_contiguous and out.flags.writeable):
            raise ValueError("out must be a writable C-contiguous 1D int64 numpy.ndarray")
        if out.size < total_tokens:
            raise ValueError(f"out length must be >= {total_tokens}, got {out.size}")
        out_arr = out[:total_tokens]
    fn = _KV_SLOT_GATHER_FN
    if fn is None:
        fn = get_kv_slot_gather_i64()
        _KV_SLOT_GATHER_FN = fn
    written = int(fn(fb, bo, bc, sp, sc, oo, bs, out_arr))
    if written < 0:
        raise ValueError("kv_slot_gather_i64: scheduled token position exceeds recorded blocks or invalid block id")
    return out_arr


@lru_cache(maxsize=1)
def get_sliding_window_rate_check_i64() -> Any:
    """Verified O(N) monotonic sliding-window RPM/TPM rate-limit admission check."""

    @verified
    def stdlib_sliding_window_rate_check_i64(
        timestamps_ms: Slice[i64],
        weights: Slice[i64],
        window_ms: i64,
        max_requests: i64,
        max_weight: i64,
        out_allowed: MutSlice[u8],
        out_active_req: MutSlice[i64],
        out_active_weight: MutSlice[i64],
    ) -> i64:
        requires(len(timestamps_ms) >= 1 and len(timestamps_ms) <= 1048576)
        requires(len(weights) == len(timestamps_ms))
        requires(len(out_allowed) == len(timestamps_ms))
        requires(len(out_active_req) == len(timestamps_ms))
        requires(len(out_active_weight) == len(timestamps_ms))
        requires(all_in(timestamps_ms, 0, 4611686018427387903))
        requires(all_in(weights, 0, 1000000000))
        requires(window_ms >= 1 and window_ms <= 4611686018427387903)
        requires(max_requests >= 0 and max_requests <= 1048576)
        requires(max_weight >= 0 and max_weight <= 4611686018427387903)
        n: i64 = len(timestamps_ms)
        left: i64 = 0
        win_req: i64 = 0
        win_weight: i64 = 0
        total_allowed: i64 = 0
        for i in range(0, n):
            now_ms: i64 = timestamps_ms[i]
            w: i64 = weights[i]
            if w < 0:
                w = 0
            while left < i:
                if left < 0 or left >= n:
                    break
                if timestamps_ms[left] > now_ms - window_ms:
                    break
                if out_allowed[left] == u8(1):
                    # Both tests always hold: an admitted request was added before it leaves.
                    if win_req > 0:
                        win_req -= 1
                    lw: i64 = weights[left]
                    if lw > 0 and lw <= win_weight:
                        win_weight -= lw
                left += 1
            # Never changes the value: 1048576 requests weigh at most 1000000000 each.
            if win_weight > 1048576000000000:
                win_weight = 1048576000000000
            can_req: i64 = 0
            if max_requests == 0 or win_req + 1 <= max_requests:
                can_req = 1
            can_wt: i64 = 0
            if max_weight == 0 or win_weight + w <= max_weight:
                can_wt = 1
            if can_req == 1 and can_wt == 1:
                out_allowed[i] = u8(1)
                win_req += 1
                win_weight += w
                total_allowed += 1
            else:
                out_allowed[i] = u8(0)
            out_active_req[i] = win_req
            out_active_weight[i] = win_weight
        return total_allowed

    return stdlib_sliding_window_rate_check_i64


def sliding_window_rate_check_i64(
    timestamps_ms: Any,
    weights: Any,
    *,
    window_ms: int = 60000,
    max_requests: int = 0,
    max_weight: int = 0,
) -> PyTuple[Any, Any, Any, int]:
    """O(N) monotonic sliding-window RPM/TPM admission check (`0` limit = unlimited)."""
    if np is None:
        raise ImportError("sliding_window_rate_check_i64 requires numpy")
    ts = np.ascontiguousarray(timestamps_ms, dtype=np.int64).ravel()
    wt = np.ascontiguousarray(weights, dtype=np.int64).ravel()
    if ts.shape != wt.shape:
        raise ValueError(f"timestamps_ms {ts.shape} and weights {wt.shape} must have equal length")
    n = int(ts.shape[0])
    if n == 0:
        return np.empty(0, dtype=np.uint8), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), 0
    if window_ms < 1:
        raise ValueError(f"window_ms must be >= 1, got {window_ms}")
    if max_requests < 0 or max_weight < 0:
        raise ValueError("max_requests and max_weight must be >= 0")
    out_ok = np.empty(n, dtype=np.uint8)
    out_req = np.empty(n, dtype=np.int64)
    out_wt = np.empty(n, dtype=np.int64)
    allowed = int(
        get_sliding_window_rate_check_i64()(
            ts, wt, int(window_ms), int(max_requests), int(max_weight), out_ok, out_req, out_wt
        )
    )
    return out_ok, out_req, out_wt, allowed


__all__ = [
    "get_lora_meta_prep_i32",
    "get_check_interleaved_av_u8",
    "get_check_interleaved_av_spans_u8",
    "get_apply_grammar_bitmask_f32",
    "get_bitmask_to_csr_i32",
    "get_radix_match_prefix_i64",
    "get_completion_head_i32",
    "get_token_budget_partition_i64",
    "get_gguf_q4_0_requant_f32",
    "get_ngram_lookup_i32",
    "get_ngram_lookup_i64",
    "get_kv_slot_gather_i64",
    "get_spec_decode_reject_sample_f32",
    "get_prepare_block_tables_i32",
    "get_fp8_e4m3fn_quant_f32",
    "get_fp8_e4m3fn_dequant_u8",
    "get_int8_per_token_quant_f32",
    "get_int8_per_token_quant_seq_f32",
    "get_radix_match_batch_i64",
    "get_sliding_window_rate_check_i64",
    "lora_meta_prep_i32",
    "check_interleaved_av_u8",
    "apply_grammar_bitmask_f32",
    "bitmask_to_csr_i32",
    "radix_match_prefix_i64",
    "completion_head_i32",
    "token_budget_partition_i64",
    "gguf_q4_0_requant_f32",
    "ngram_lookup",
    "kv_slot_gather_i64",
    "spec_decode_reject_sample_f32",
    "prepare_block_tables_i32",
    "fp8_e4m3fn_quant_f32",
    "fp8_e4m3fn_dequant_u8",
    "int8_per_token_quant_f32",
    "radix_match_batch_i64",
    "sliding_window_rate_check_i64",
]
