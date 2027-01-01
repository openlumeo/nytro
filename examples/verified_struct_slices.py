"""Zero-Copy `Slice[Struct]` / `MutSlice[Struct]` & Struct Field Postconditions (`v2.0.0` — Option B).

Demonstrates:
  1. `Slice[Order]` (uniform `i64` fields -> zero-copy NumPy structured array `np.dtype([('price','<i8'),('qty','<i8')])`)
     with field-level return postconditions `ensures(result.filled_qty >= 0)`, `ensures(result.notional >= 0)`,
     and `ensures(result.remaining >= 0)` audited by `nytro-check` & Z3 `unsat`!
  2. `MutSlice[Order]` in-place structured array mutation (`out[i].qty -= ...` and `out[i] = Order(p, q)`).
  3. `Slice[Quote]` zero-copy structured float array with `requires(finite(quotes))` + `ensures(finite(result))`.
  4. `Slice[Tick]` mixed-type SoA struct (`ts: i64, px: f64, side: u8`) with `ensures(result.buy_count >= 0)`
     and `ensures(finite(result.buy_notional))`.
"""

from nytro import (
    MutSlice,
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
class Order:
    price: i64
    qty: i64


@verified_struct
class FillResult:
    filled_qty: i64
    notional: i64
    remaining: i64


@verified_struct
class BookState2:
    pos: i64
    filled: i64
    notional: i64


@verified_struct
class QuoteRec:
    bid: f64
    ask: f64
    bid_sz: f64
    ask_sz: f64


@verified_struct
class Tick:
    ts: i64
    px: f64
    side: u8


@verified_struct
class TickSummary:
    buy_count: i64
    buy_notional: f64


@verified
def match_order_slice(bids: Slice[Order], limit_px: i64, max_qty: i64) -> FillResult:
    """Zero-copy NumPy structured array `Slice[Order]` matcher with `ensures(result.<field> >= 0)`."""
    requires(len(bids) >= 1)
    requires(len(bids) <= 100000)
    requires(all_in(bids, 0, 1000000))
    requires(limit_px >= 0)
    requires(limit_px <= 1000000)
    requires(max_qty >= 0)
    requires(max_qty <= 100000)
    ensures(result.filled_qty >= 0)
    ensures(result.notional >= 0)
    ensures(result.remaining >= 0)

    n: i64 = len(bids)
    st: BookState2 = BookState2(pos=0, filled=0, notional=0)
    while st.pos < n and st.filled < max_qty:
        invariant(st.pos >= 0)
        invariant(st.pos <= n)
        invariant(st.filled >= 0)
        invariant(st.filled <= max_qty)
        invariant(st.notional >= 0)
        invariant(st.notional <= 1000000000000000)
        decreases(n - st.pos)

        ord_i: Order = bids[st.pos]
        if ord_i.price < limit_px:
            break
        if st.notional > 900000000000000:
            break
        if st.filled + ord_i.qty <= max_qty:
            st.filled += ord_i.qty
            st.notional += ord_i.price * ord_i.qty
        else:
            take: i64 = max_qty - st.filled
            st.filled = max_qty
            st.notional += ord_i.price * take
        st.pos += 1

    rem: i64 = max_qty - st.filled
    return FillResult(st.filled, st.notional, rem)


@verified
def transform_order_book(src: Slice[Order], dst: MutSlice[Order], tick_shift: i64) -> i64:
    """Zero-copy `Slice[Order]` -> `MutSlice[Order]` structured array transform."""
    requires(len(src) >= 1)
    requires(len(src) <= 100000)
    requires(len(dst) == len(src))
    requires(all_in(src, 0, 10000000))
    requires(tick_shift >= -1000)
    requires(tick_shift <= 1000)
    ensures(result >= 0)

    total_qty: i64 = 0
    for i in range(0, len(src)):
        new_px: i64 = src[i].price + tick_shift
        if new_px < 0:
            new_px = 0
        q: i64 = src[i].qty
        dst[i] = Order(new_px, q)
        dst[i].qty = q + 1
        total_qty += q + 1
    return total_qty


@verified
def avg_micro_price_quotes(quotes: Slice[QuoteRec], eps: f64) -> f64:
    """Zero-copy `Slice[QuoteRec]` average micro-price with `RULE FP_FINITE`."""
    requires(len(quotes) >= 1)
    requires(len(quotes) <= 1000000)
    requires(all_in(quotes, -1e50, 1e50))
    requires(finite(eps))
    requires(eps >= 1e-100)
    ensures(finite(result))

    acc: f64 = 0.0
    for i in range(0, len(quotes)):
        b: f64 = quotes[i].bid
        a: f64 = quotes[i].ask
        bs: f64 = quotes[i].bid_sz
        as_: f64 = quotes[i].ask_sz
        denom: f64 = bs * bs + as_ * as_ + eps
        acc += (b * as_ * as_ + a * bs * bs) / denom
    return acc / f64(len(quotes))


@verified
def summarize_ticks_soa(ticks: Slice[Tick]) -> TickSummary:
    """Mixed-field `Slice[Tick]` (SoA `i64`/`f64`/`u8`) with `ensures(result.buy_count >= 0)` & `finite`."""
    requires(len(ticks) >= 1)
    requires(len(ticks) <= 1000000)
    requires(all_in(ticks__px, -1e100, 1e100))
    ensures(result.buy_count >= 0)
    ensures(finite(result.buy_notional))

    cnt: i64 = 0
    tot: f64 = 0.0
    for i in range(0, len(ticks)):
        if ticks[i].side == u8(1):
            cnt += 1
            tot += ticks[i].px
    return TickSummary(cnt, tot)
