"""Vertical 3: Financial & Quant Engines (Exact Overflow-Proved Fixed-Point VWAP).

Uses Flux liquid element refinements (`all_in`) to formally prove:
1. `price * qty` NEVER overflows `i64` (exact `i128` interval proof).
2. Loop accumulators `notional` and `total_vol` NEVER overflow `i64` across up to 1,000,000 fills.
3. Division by `total_vol` is provably safe (guarded `total_vol > 0`).
4. Postcondition `ensures(result >= 0)` is formally verified and re-checked by `pyrattle-check`.
"""


@verified
def fixed_point_vwap(prices: Slice[i64], qtys: Slice[i64]) -> i64:
    requires(len(prices) >= 1)
    requires(len(prices) <= 1000000)
    requires(len(qtys) == len(prices))
    requires(all_in(prices, 0, 10000000))
    requires(all_in(qtys, 0, 100000))
    ensures(result >= 0)

    n: i64 = len(prices)
    notional: i64 = 0
    total_vol: i64 = 0
    for i in range(0, n):
        p: i64 = prices[i]
        q: i64 = qtys[i]
        notional += p * q
        total_vol += q

    if total_vol > 0:
        return notional // total_vol
    return 0


@verified
def orderbook_net_notional(bid_px: Slice[i64], bid_sz: Slice[i64], ask_px: Slice[i64], ask_sz: Slice[i64]) -> i64:
    requires(len(bid_px) <= 100000)
    requires(len(bid_sz) == len(bid_px))
    requires(len(ask_px) <= 100000)
    requires(len(ask_sz) == len(ask_px))
    requires(all_in(bid_px, 0, 10000000))
    requires(all_in(bid_sz, 0, 100000))
    requires(all_in(ask_px, 0, 10000000))
    requires(all_in(ask_sz, 0, 100000))

    nb: i64 = len(bid_px)
    na: i64 = len(ask_px)
    net: i64 = 0
    for i in range(0, nb):
        net += bid_px[i] * bid_sz[i]
    for j in range(0, na):
        net -= ask_px[j] * ask_sz[j]
    return net
