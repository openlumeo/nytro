# Quant & FinTech Cookbook

Prove absence of `i64` notional overflow, divide-by-zero, infinite matching loops, and `NaN`/`Inf` poisoning — while running at microsecond C/SIMD latency.

## 1. Zero-Proof Level-1 Stdlib (`pyrattle.stdlib.finance`)

```python
import numpy as np
from pyrattle.stdlib import finance

returns = np.array([0.012, -0.004, 0.018, 0.007, 0.015], dtype=np.float64)
sharpe = finance.sharpe_ratio(returns, rf=0.001, eps=1e-12)
```

## 2. Zero-Copy NumPy Structured Order Book (`Slice[Order]` + `ensures(result.<field>)`)

```python
import numpy as np
from pyrattle import (
    Slice, all_in, decreases, ensures, i64, invariant, requires, verified, verified_struct,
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
class BookState:
    pos: i64
    filled: i64
    notional: i64

@verified
def match_order_slice(bids: Slice[Order], limit_px: i64, max_qty: i64) -> FillResult:
    requires(len(bids) >= 1)
    requires(len(bids) <= 100000)
    requires(all_in(bids, 0, 1000000))
    requires(limit_px >= 0 and limit_px <= 1000000)
    requires(max_qty >= 0 and max_qty <= 100000)
    ensures(result.filled_qty >= 0)
    ensures(result.notional >= 0)
    ensures(result.remaining >= 0)

    n: i64 = len(bids)
    st: BookState = BookState(pos=0, filled=0, notional=0)
    while st.pos < n and st.filled < max_qty:
        invariant(st.pos >= 0 and st.pos <= n)
        invariant(st.filled >= 0 and st.filled <= max_qty)
        invariant(st.notional >= 0 and st.notional <= 1000000000000000)
        decreases(n - st.pos)

        ord_i: Order = bids[st.pos]
        if ord_i.price < limit_px or st.notional > 900000000000000:
            break
        if st.filled + ord_i.qty <= max_qty:
            st.filled += ord_i.qty
            st.notional += ord_i.price * ord_i.qty
        else:
            take: i64 = max_qty - st.filled
            st.filled = max_qty
            st.notional += ord_i.price * take
        st.pos += 1
    return FillResult(st.filled, st.notional, max_qty - st.filled)

# Zero-copy NumPy structured array!
bids = np.array([(105, 20), (104, 30), (103, 50)], dtype=Order.numpy_dtype())
fill = match_order_slice(bids, 103, 60)
# FillResult(filled_qty=60, notional=6250, remaining=0)
```

## 3. `NaN`/`Inf`-Free Pricing with `RULE FP_FINITE`

```python
from pyrattle import f64, finite, requires, ensures, verified, verified_struct

@verified_struct
class Quote:
    bid: f64
    ask: f64
    bid_sz: f64
    ask_sz: f64

@verified
def micro_price(q: Quote) -> f64:
    requires(finite(q.bid) and finite(q.ask) and finite(q.bid_sz) and finite(q.ask_sz))
    requires(q.bid_sz > 0.0 and q.ask_sz > 0.0)
    ensures(finite(result))
    return (q.bid * q.ask_sz + q.ask * q.bid_sz) / (q.bid_sz + q.ask_sz)
```

Runtime `NaN` or `+Inf` inputs are automatically trapped by generated C11 `isfinite(...)` guards before kernel execution.

## 4. Compliance & Tamper-Evident Audit Bundles

```bash
pyrattle build examples/finance_engine.py --out-dir build
pyrattle bundle build/finance_engine
pyrattle-check build/finance_engine.pyrcert --pyvir build/finance_engine.pyvir --smt build/finance_engine.smt2 --require-external
```
