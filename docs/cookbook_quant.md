# Quant & FinTech Cookbook

Prove absence of `i64` notional overflow, divide-by-zero, infinite matching loops, and `NaN`/`Inf` poisoning — while matching or beating hand-written C++ latency.

## 1. Zero-Proof Level-1 Quant, Options, Risk & Ledger Stdlib (`pyrattle.stdlib.finance`)

All **14** pre-verified financial kernels compile once, cache with `.abi3.so.sha256`, and pass `pyrattle-check` (`witnesses_bound=true`) before `dlopen`:

```python
import numpy as np
from pyrattle.stdlib import finance as fin

returns = np.array([0.012, -0.004, 0.018, 0.007, 0.015], dtype=np.float64)
sharpe = fin.sharpe_ratio(returns, risk_free=0.001)
sortino = fin.sortino_ratio(returns, mar=0.0)
ewma_vol = fin.ewma_volatility(returns, lam=0.94)
mdd = fin.max_drawdown(np.array([100.0, 120.0, 90.0, 115.0]))

# Formally proved NaN/Inf-free European Call + Delta + Vega + WHILE_TERM Implied Vol
price, delta, vega = fin.black_scholes_call(100.0, 105.0, 0.05, 0.5, 0.25)
iv = fin.implied_volatility(price, 100.0, 105.0, 0.05, 0.5)

# Multi-core `prange` option-chain pricer (PAR_RACE_FREE + FP_FINITE)
prices, deltas = fin.black_scholes_chain(spots, strikes, rates, times, sigmas)

# Sub-microsecond Pre-Trade Risk Firewall & Kill-Switch (zero i64 overflow)
code, reason = fin.check_pretrade_risk(
    order_px=10000, order_qty=100, is_buy=True, ref_mid_px=10000,
    cur_pos=50, daily_loss=1000, max_notional=2_000_000,
    max_pos=500, max_collar_bps=200, max_daily_loss=50_000,
)

# Penny-exact fixed-point pro-rata ledger allocation & basis-point fee
alloc, total = fin.pro_rata_allocate(100, np.array([1, 1, 1], dtype=np.int64))
fee, net = fin.apply_bps_fee(100_000, 25)
```

## 2. O(1) Attested Read-Only Buffers for Backtest Sweeps (`pyrattle.attest_bounds` / `attest_finite`)

For repeated backtest passes over immutable market data, verify `all_in` or `finite` **once** at ingestion and skip redundant $O(N)$ scans on every call (matching raw unchecked C++ `~25 µs` on 100K-tick VWAP):

```python
import pyrattle

pyrattle.attest_bounds(vwap_mod, prices, 0, 10_000_000)  # marks read-only & verifies once
pyrattle.attest_bounds(vwap_mod, qtys, 0, 100_000)
for _ in range(10_000):
    v = vwap_mod.fixed_point_vwap(prices, qtys)          # O(1) guard check (~25 us!)
pyrattle.attest_clear(vwap_mod)
```

## 3. Zero-Copy NumPy Structured Order Book (`Slice[Order]` + `ensures(result.<field>)`)

See [`examples/verified_struct_slices.py`](../examples/verified_struct_slices.py) for zero-copy `Slice[Order]` / `MutSlice[Order]` structured NumPy order books with `WHILE_TERM` (`decreases`) and field postconditions (`ensures(result.filled_qty >= 0)`).

## 4. 1-Command Model-Risk & Compliance Audit Dossier (`pyrattle audit-report`)

```bash
pyrattle build examples/verified_quant_suite.py --out-dir build
pyrattle audit-report build/verified_quant_suite --smt --format md --out audit_dossier.md
```
