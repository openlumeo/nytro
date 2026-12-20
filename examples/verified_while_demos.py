"""Flagship formally verified `while` + `decreases(...)` + `invariant(...)` algorithms.

Demonstrates PyRattle v1.0.0 path-sensitive `if`/`elif`/`else`, inductive loop invariants,
well-founded termination proofs (`RULE WHILE_TERM` + Z3 `QF_NIA` VCs), zero out-of-bounds
accesses, and zero integer overflows across 3 real systems & finance algorithms:

1. `binary_search_i64`     — overflow-free midpoint binary search (`decreases(hi - lo)`)
2. `lz4_block_decompress`  — real LZ4 block decompressor (`decreases(src_len - ip)`),
                             formally safe against zip-bombs, truncated streams, and OOB offsets
3. `match_order_book_i64`  — dual-cursor price-time priority Limit Order-Book matching engine
                             (`decreases((n_bids - bid_i) + (n_asks - ask_j))`)
"""

from pyrattle import (
    MutSlice,
    Slice,
    all_in,
    decreases,
    ensures,
    i64,
    invariant,
    requires,
    u8,
    verified,
)


@verified(target="c")
def binary_search_i64(arr: Slice[i64], target: i64) -> i64:
    requires(len(arr) >= 1)
    requires(len(arr) <= 10000000)
    ensures(result >= -1)
    lo: i64 = 0
    hi: i64 = len(arr)
    while lo < hi:
        invariant(lo >= 0)
        invariant(lo <= hi)
        invariant(hi <= len(arr))
        decreases(hi - lo)
        mid: i64 = lo + (hi - lo) // 2
        v: i64 = arr[mid]
        if v == target:
            return mid
        elif v < target:
            lo = mid + 1
        else:
            hi = mid
    return -1


@verified(target="c")
def lz4_block_decompress(src: Slice[u8], dst: MutSlice[u8]) -> i64:
    requires(len(src) >= 1)
    requires(len(src) <= 67108864)
    requires(len(dst) >= 1)
    requires(len(dst) <= 67108864)
    ensures(result >= -1)
    src_len: i64 = len(src)
    dst_len: i64 = len(dst)
    ip: i64 = 0
    op: i64 = 0
    while ip < src_len:
        invariant(ip >= 0)
        invariant(ip <= src_len)
        invariant(op >= 0)
        invariant(op <= dst_len)
        decreases(src_len - ip)
        tok: i64 = i64(src[ip])
        ip += 1
        ip_min: i64 = ip
        lit_len: i64 = tok >> 4
        if lit_len > src_len:
            return -1
        if lit_len == 15:
            while ip < src_len:
                invariant(ip >= ip_min)
                invariant(ip <= src_len)
                invariant(lit_len >= 0)
                invariant(lit_len <= src_len)
                decreases(src_len - ip)
                b: i64 = i64(src[ip])
                ip += 1
                lit_len += b
                if lit_len > src_len:
                    return -1
                if b < 255:
                    break
        if ip + lit_len > src_len:
            return -1
        if op + lit_len > dst_len:
            return -1
        for k in range(0, lit_len):
            dst[op + k] = src[ip + k]
        ip += lit_len
        op += lit_len
        if ip >= src_len:
            return op
        if ip + 2 > src_len:
            return -1
        off_lo: i64 = i64(src[ip])
        off_hi: i64 = i64(src[ip + 1])
        ip += 2
        ip_min2: i64 = ip
        offset: i64 = off_lo + off_hi * 256
        if offset <= 0:
            return -1
        if offset > op:
            return -1
        match_len: i64 = (tok & 15) + 4
        if match_len > dst_len:
            return -1
        if (tok & 15) == 15:
            while ip < src_len:
                invariant(ip >= ip_min2)
                invariant(ip <= src_len)
                invariant(match_len >= 0)
                invariant(match_len <= dst_len)
                decreases(src_len - ip)
                mb: i64 = i64(src[ip])
                ip += 1
                match_len += mb
                if match_len > dst_len:
                    return -1
                if mb < 255:
                    break
        if op + match_len > dst_len:
            return -1
        match_src: i64 = op - offset
        if match_src < 0:
            return -1
        if match_src + match_len > dst_len:
            return -1
        for m in range(0, match_len):
            dst[op + m] = dst[match_src + m]
        op += match_len
    return op


@verified(target="c")
def match_order_book_i64(
    bid_px: Slice[i64],
    bid_qty: MutSlice[i64],
    ask_px: Slice[i64],
    ask_qty: MutSlice[i64],
    out_qty: MutSlice[i64],
    out_notional: MutSlice[i64],
) -> i64:
    requires(len(bid_px) >= 1)
    requires(len(bid_px) <= 1000000)
    requires(len(bid_qty) == len(bid_px))
    requires(len(ask_px) >= 1)
    requires(len(ask_px) <= 1000000)
    requires(len(ask_qty) == len(ask_px))
    requires(len(out_qty) >= 1)
    requires(len(out_qty) <= 2000000)
    requires(len(out_notional) == len(out_qty))
    requires(all_in(bid_px, 1, 100000000))
    requires(all_in(ask_px, 1, 100000000))
    requires(all_in(bid_qty, 0, 10000000))
    requires(all_in(ask_qty, 0, 10000000))
    ensures(result >= 0)
    n_bids: i64 = len(bid_px)
    n_asks: i64 = len(ask_px)
    max_fills: i64 = len(out_qty)
    bid_i: i64 = 0
    ask_j: i64 = 0
    fill_i: i64 = 0
    while bid_i < n_bids and ask_j < n_asks:
        invariant(bid_i >= 0)
        invariant(bid_i <= n_bids)
        invariant(ask_j >= 0)
        invariant(ask_j <= n_asks)
        invariant(fill_i >= 0)
        invariant(fill_i <= max_fills)
        decreases((n_bids - bid_i) + (n_asks - ask_j))
        if fill_i >= max_fills:
            break
        bp: i64 = bid_px[bid_i]
        ap: i64 = ask_px[ask_j]
        if bp < ap:
            break
        bq: i64 = bid_qty[bid_i]
        aq: i64 = ask_qty[ask_j]
        if bq <= 0:
            bid_i += 1
            continue
        if aq <= 0:
            ask_j += 1
            continue
        if bq <= aq:
            notional: i64 = bq * ap
            out_qty[fill_i] = bq
            out_notional[fill_i] = notional
            bid_qty[bid_i] = 0
            ask_qty[ask_j] = aq - bq
            fill_i += 1
            bid_i += 1
        else:
            notional: i64 = aq * ap
            out_qty[fill_i] = aq
            out_notional[fill_i] = notional
            ask_qty[ask_j] = 0
            bid_qty[bid_i] = bq - aq
            fill_i += 1
            ask_j += 1
    return fill_i
