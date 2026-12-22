# Quant & FinTech Cookbook

Prove absence of `i64` notional overflow, divide-by-zero, infinite matching loops, and `NaN`/`Inf` poisoning — while matching or beating hand-written C++ latency.

## 1. Zero-Proof Level-1 Quant, Options, Risk & Ledger Stdlib (`pyrattle.stdlib.finance` & `pyrattle.stdlib.risk`)

All **19** pre-verified financial & risk kernels compile once with `--strict-fp` (`-ffp-contract=off`, zero `FLOAT_REASSOC_HIGHAM` for bit-exact ARM64 ↔ x86_64 replay), cache with `.abi3.so.sha256`, and pass `pyrattle-check` (`witnesses_bound=true`) before `dlopen`:

```python
import numpy as np
from pyrattle.stdlib import finance as fin, risk

returns = np.array([0.012, -0.004, 0.018, 0.007, 0.015], dtype=np.float64)
sharpe = fin.sharpe_ratio(returns, risk_free=0.001)
sortino = fin.sortino_ratio(returns, mar=0.0)
ewma_vol = risk.ewma_volatility(returns, lam=0.94)
mdd = risk.max_drawdown(np.array([100.0, 120.0, 90.0, 115.0]))

# Formally proved NaN/Inf-free European Call & Put + Delta + Vega + WHILE_TERM Implied Vol
call_px, call_d, vega = fin.black_scholes_call(100.0, 105.0, 0.05, 0.5, 0.25)
put_px, put_d, _ = fin.black_scholes_put(100.0, 105.0, 0.05, 0.5, 0.25)
iv = fin.implied_volatility(call_px, 100.0, 105.0, 0.05, 0.5)

# Multi-core `prange` option-chain pricer & deterministic Monte Carlo VaR/CVaR (PAR_RACE_FREE + FP_FINITE)
prices, deltas = fin.black_scholes_chain(spots, strikes, rates, times, sigmas)
var99, cvar99 = risk.monte_carlo_var_cvar(100.0, 0.05, 0.20, 1.0 / 252.0, n_paths=1_000_000, alpha=0.99)

# Sub-microsecond Pre-Trade Risk Firewall & Kill-Switch (zero i64 overflow)
code, reason = risk.check_pretrade_risk(
    order_px=10000, order_qty=100, is_buy=True, ref_mid_px=10000,
    cur_pos=50, daily_loss=1000, max_notional=2_000_000,
    max_pos=500, max_collar_bps=200, max_daily_loss=50_000,
)

# Penny-exact fixed-point ledger & WHILE_TERM order-book matching
alloc, total = risk.pro_rata_allocate(100, np.array([1, 1, 1], dtype=np.int64))
fee, net = risk.apply_bps_fee(100_000, 25)
init_m, maint_m = risk.margin_requirement(100, 10_005, init_margin_bps=1500, maint_margin_bps=1000)
q_exact = risk.mul_div_floor(123456, 789, 1000)
n_fills, fq, fnot = fin.match_order_book(bid_px, bid_qty, ask_px, ask_qty)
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

## 4. Bit-Exact ARM64 ↔ x86_64 Replay (`--strict-fp`) & 1-Command SR 11-7 Audit Dossier

```bash
pyrattle build examples/verified_quant_suite.py --out-dir build --strict-fp
pyrattle audit-report build/verified_quant_suite --smt --strict-fp --format md --out audit_dossier.md
```
