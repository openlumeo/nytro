"""Formally Verified Value Structs (`@verified_struct`, `v1.8.0` — Priority #3).

Demonstrates zero-overhead stack-allocated value structs across Quant/Finance,
Backend/Systems, and Data/Analytics workloads — with full field-level Flux
difference-logic, `i64` overflow proofs, `while` + `decreases(...)` termination,
`finite(x)` (`RULE FP_FINITE`), Z3 `unsat` closure, and transparent Python object
marshalling:
  1. `Quote` / `quote_micro_price`: NaN/Inf-free order-book micro-price.
  2. `BookState` / `Fill` / `match_bids_struct`: Verified LOB matching with mutable struct state.
  3. `ParseCursor` / `ScanSummary` / `scan_ascii_records`: Delimited record scanner with helper passing.
  4. `AggAcc` / `AggStats` / `nullable_agg_struct`: Nullable columnar aggregation returning a struct.
"""

from nytro import (
    Slice,
    all_in,
    decreases,
    ensures,
    f64,
    finite,
    i64,
    invariant,
    requires,
    u8,
    verified,
    verified_struct,
)


@verified_struct
class Quote:
    bid: f64
    ask: f64
    bid_sz: f64
    ask_sz: f64


@verified_struct
class BookState:
    pos: i64
    filled: i64
    notional: i64


@verified_struct
class Fill:
    filled_qty: i64
    notional: i64
    remaining: i64


@verified_struct
class ParseCursor:
    pos: i64
    records: i64
    max_rec: i64


@verified_struct
class ScanSummary:
    records: i64
    max_rec_len: i64
    bytes_scanned: i64


@verified_struct
class AggAcc:
    total: f64
    count: i64


@verified_struct
class AggStats:
    total: f64
    count: i64
    mean: f64


@verified
def quote_micro_price(q: Quote) -> f64:
    """NaN/Inf-free order-book micro-price accepting a `@verified_struct Quote`."""
    requires(finite(q.bid))
    requires(q.bid >= -1e100)
    requires(q.bid <= 1e100)
    requires(finite(q.ask))
    requires(q.ask >= -1e100)
    requires(q.ask <= 1e100)
    requires(finite(q.bid_sz))
    requires(q.bid_sz <= 1e100)
    requires(finite(q.ask_sz))
    requires(q.ask_sz <= 1e100)
    requires(q.bid_sz >= 1e-100)
    requires(q.ask_sz >= 1e-100)
    ensures(finite(result))

    return (q.bid * q.ask_sz + q.ask * q.bid_sz) / (q.bid_sz + q.ask_sz)


@verified
def match_bids_struct(
    bid_px: Slice[i64],
    bid_sz: Slice[i64],
    limit_px: i64,
    max_qty: i64,
) -> Fill:
    """Overflow-proved, terminating LOB bid-side matcher using mutable `BookState` -> `Fill`."""
    requires(len(bid_px) >= 1)
    requires(len(bid_px) <= 100000)
    requires(len(bid_sz) == len(bid_px))
    requires(all_in(bid_px, 0, 10000000))
    requires(all_in(bid_sz, 0, 100000))
    requires(limit_px >= 0)
    requires(limit_px <= 10000000)
    requires(max_qty >= 0)
    requires(max_qty <= 100000)

    n: i64 = len(bid_px)
    st: BookState = BookState(pos=0, filled=0, notional=0)
    while st.pos < n and st.filled < max_qty:
        invariant(st.pos >= 0)
        invariant(st.pos <= n)
        invariant(st.filled >= 0)
        invariant(st.filled <= max_qty)
        invariant(st.notional >= 0)
        invariant(st.notional <= 1000000000000000)
        decreases(n - st.pos)

        px: i64 = bid_px[st.pos]
        if px < limit_px:
            break
        avail: i64 = bid_sz[st.pos]
        if st.notional > 900000000000000:
            break
        if st.filled + avail <= max_qty:
            st.filled += avail
            st.notional += px * avail
        else:
            take: i64 = max_qty - st.filled
            st.filled = max_qty
            st.notional += px * take
        st.pos += 1

    rem: i64 = max_qty - st.filled
    return Fill(filled_qty=st.filled, notional=st.notional, remaining=rem)


@verified
def _best_len(cur: ParseCursor, run: i64) -> i64:
    """Helper receiving a `@verified_struct` parameter (hygienically inlined!)."""
    if run > cur.max_rec:
        return run
    return cur.max_rec


@verified
def scan_ascii_records(src: Slice[u8], delim: u8) -> ScanSummary:
    """Zero-OOB delimited byte scanner using mutable `ParseCursor` + struct helper -> `ScanSummary`."""
    requires(len(src) >= 1)
    requires(len(src) <= 10000000)

    n: i64 = len(src)
    d: i64 = i64(delim)
    cur: ParseCursor = ParseCursor(0, 0, 0)
    run: i64 = 0
    while cur.pos < n:
        invariant(cur.pos >= 0)
        invariant(cur.pos <= n)
        invariant(cur.records >= 0)
        invariant(cur.records <= cur.pos)
        invariant(cur.max_rec >= 0)
        invariant(cur.max_rec <= n)
        invariant(run >= 0)
        invariant(run <= n)
        decreases(n - cur.pos)

        b: i64 = i64(src[cur.pos])
        cur.pos += 1
        if b == d:
            cur.max_rec = _best_len(cur, run)
            cur.records += 1
            run = 0
        else:
            if run < n:
                run += 1

    if run > 0:
        cur.max_rec = _best_len(cur, run)
        if cur.records < n:
            cur.records += 1

    final_cur: ParseCursor = cur
    return ScanSummary(final_cur.records, final_cur.max_rec, final_cur.pos)


@verified
def nullable_agg_struct(vals: Slice[f64], valid: Slice[u8]) -> AggStats:
    """Nullable columnar aggregation using `@verified_struct` accumulator & `finite(vals)`."""
    requires(len(vals) >= 1)
    requires(len(vals) <= 10000000)
    requires(len(valid) == len(vals))
    requires(finite(vals))

    acc: AggAcc = AggAcc(0.0, 0)
    for i in range(0, len(vals)):
        if valid[i] != u8(0):
            acc.total += vals[i]
            acc.count += 1

    mean: f64 = 0.0
    if acc.count > 0:
        mean = acc.total / f64(acc.count)
    return AggStats(acc.total, acc.count, mean)
