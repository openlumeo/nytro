# Quant & FinTech Cookbook

[Nytro website](https://nytro.openlumeo.com/)

**Who this guide is for:** Quantitative researchers, execution/risk engineers, FinTech ledger architects, and model-risk validation teams (SR 11-7 / MiFID II).

**What Nytro solves for you:**
- Pure Python is too slow for tick-by-tick simulation, order-book matching, option chains, and Monte Carlo VaR.
- Unchecked NumPy / C++ risks silent `i64` notional overflow, divide-by-zero, infinite matching loops, `NaN`/`Inf` poisoning into live P&L, and Apple ARM64 ↔ Linux `x86_64` FMA rounding drift — and unit tests cannot satisfy model-risk audits.
- Nytro gives you **C++/GPU-beating speed** with **mathematical proofs on frozen `PyVIR` (`96/96` live Z3 `unsat` on `verified_quant_suite.py`)**, **7/7 bit-exact ARM64 ↔ `x86_64` `--strict-fp` replay**, and **1-command SR 11-7 compliance dossiers**.

---

## Live-Measured Quant & FinTech Performance

### CPU Hot-Path (Apple M3 Pro, Verified C11 `.abi3.so`)

| Quant Workload | Pure Python | NumPy (Unchecked) | Hand-Written `clang++ -O3` | **Nytro `v3.0.0`** | Mathematically Proved (Frozen `PyVIR`) |
|---|---:|---:|---:|---:|---|
| **100K-Tick Fixed-Point VWAP** | `13,014 µs` | `34.93 µs` (`np.dot`) | `25.12 µs` *(wrap risk)* | **`28.23 µs`** (`O(1)` attested; beats `np.dot`) | `OVERFLOW_INT` + `OVERFLOW_LOOP`, `DIV_NONZERO_INT` |
| **1M-Tick Timestamp Binary Search** | `3.18 µs` | `1.43 µs` | `1.14 µs` | **`1.08 µs`** (`1.06×` faster than raw C++) | `WHILE_TERM` (`decreases`) + `BOUNDS_INT` |
| **100K Max Drawdown** | `10,911 µs` | `987.0 µs` | `162.7 µs` | **`68.94 µs`** (`14.3×` NumPy, `2.36×` raw C++) | `FP_FINITE`, `DIV_NONZERO`, `ensures(result >= 0.0)` |
| **100K EWMA Volatility** | `27.41 ms` | *(cannot vectorize)* | `0.141 ms` | **`0.313 ms`** (`0.343 ms` `--strict-fp`; `80×` Py) | `FP_FINITE`, `SQRT_DOMAIN`, `ensures(result >= 0.0)` |
| **100K Option Chain (`prange`)** | — | — | `4.34 ms` (1T) | **`0.322 ms`** (`0.356 ms` `--strict-fp`; `12.2×` 1T C++) | `PAR_RACE_FREE`, `FP_FINITE`, `LOG_DOMAIN`, `SQRT_DOMAIN` |
| **1M-Path Monte Carlo GBM (`prange`)** | — | `13.12 ms` | — | **`1.71 ms`** (`1.88 ms` `--strict-fp`; `7.0×` NumPy) | `PAR_RACE_FREE`, `FP_FINITE`, bit-exact deterministic |
| **Order-Book Matching (`60,014` fills)** | `15.12 ms` | `52.04 ms` | `0.125 ms` | **`0.232 ms`** (`259M fills/s`, `65×` Py) | `WHILE_TERM`, `BOUNDS_INT`, `OVERFLOW_INT` |
| **Pre-Trade Risk Firewall** | — | — | — | **`0.13 µs/order`** (`~7.7–9.2M checks/sec`) | 6-rule kill-switch, `OVERFLOW_INT` |
| **Implied Vol (`60`-iter bisect)** | — | — | — | **`0.91 µs/option`** (`err < 1e-6`) | `WHILE_TERM` (guaranteed termination), `FP_FINITE` |
| **Compliance & Tamper Audit** | None | None | None | **`~130 µs` cert / `~423 µs` bundle** | FIPS 180-4 SHA-256 binds `.pyvir` ↔ `.pyrcert` ↔ `.abi3.so`; 1-bit flip rejected |

### Live NVIDIA A100-SXM4-40GB FP64 Quant GPU (Zero CUDA SDK, PTX 8.0)

| Quant GPU Workload (FP64) | PyTorch CUDA FP64 (Eager) | **Nytro Verified PTX 8.0 (A100)** | Speedup vs PyTorch | Throughput | `ptxas -arch=sm_80` |
|---|---:|---:|---:|---:|---|
| **1,000,000-Option Chain** (Call + Delta) | `0.350 ms` | **`0.048 ms` (`48 µs`)** | **`7.27×`** | **`20.78B options/sec`** | `38` regs, `0` spills (`err=1.27e-5`) |
| **10,000,000-Path Deterministic Monte Carlo GBM** | `0.758 ms` | **`0.190 ms` (`190 µs`)** | **`3.99×`** | **`52.63B paths/sec`** | `31` regs, `0` spills (`err=1.39e-5`) |

*(See [Reproducible Benchmarks](benchmarks.md) for the complete 7/7 bit-exact Apple M3 Pro ARM64 ↔ Linux `x86_64` IEEE-754 hex proof table.)*

---

## 1. Zero-Proof Level-1 Stdlib (19 Pre-Verified APIs: `finance` & `risk`)

All **19** financial & risk kernels compile once with `--strict-fp` (`-ffp-contract=off`, zero `FLOAT_REASSOC_HIGHAM`), cache with `.abi3.so.sha256`, and pass `nytro-check` (`witnesses_bound=true`) before `dlopen`:

```python
import numpy as np
from nytro.stdlib import finance as fin, risk

returns = np.array([0.012, -0.004, 0.018, 0.007, 0.015], dtype=np.float64)
sharpe = fin.sharpe_ratio(returns, risk_free=0.001)
sortino = fin.sortino_ratio(returns, mar=0.0)
ewma_vol = risk.ewma_volatility(returns, lam=0.94)
mdd = risk.max_drawdown(np.array([100.0, 120.0, 90.0, 115.0]))

# Formally proved NaN/Inf-free European Call & Put + Delta + Vega + WHILE_TERM Implied Vol
call_px, call_d, vega = fin.black_scholes_call(100.0, 105.0, 0.05, 0.5, 0.25)
put_px, put_d, _ = fin.black_scholes_put(100.0, 105.0, 0.05, 0.5, 0.25)
iv = fin.implied_volatility(call_px, 100.0, 105.0, 0.05, 0.5)

# Multi-core `prange` option-chain pricer & deterministic Monte Carlo VaR/CVaR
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

---

## 2. O(1) Attested Read-Only Buffers for Backtests (`attest_bounds` / `attest_finite`)

For repeated sweeps over immutable historical tick data, verify `all_in` or `finite` **once** at ingestion and skip redundant $O(N)$ scans on every call — cutting 100K-tick VWAP down to **`28.23 µs`** (beating unchecked `np.dot` while rejecting any mutable buffer with `ValueError`):

```python
import nytro

nytro.attest_bounds(vwap_mod, prices, 0, 10_000_000)  # marks read-only & verifies once
nytro.attest_bounds(vwap_mod, qtys, 0, 100_000)
for _ in range(10_000):
    v = vwap_mod.fixed_point_vwap(prices, qtys)          # O(1) guard check (~28 us!)
nytro.attest_clear(vwap_mod)
```

---

## 3. Custom Zero-Copy NumPy Structured Order Book (`Slice[Struct]`)

Use `@verified_struct` + `Slice[Order]` / `MutSlice[Order]` to map NumPy structured dtypes (`np.dtype([('price','i64'),('qty','i64')])`) directly to zero-copy C structs with field postconditions (`ensures(result.filled_qty >= 0)`) and `WHILE_TERM` (`decreases`) termination proofs. See `examples/verified_struct_slices.py` and `examples/verified_quant_suite.py`.

For custom deterministic `f64` pricing kernels that must replay bit-for-bit identically between macOS ARM64 research and Linux `x86_64` production, decorate with `@verified(strict_fp=True)`:

```python
from nytro import Slice, all_in, ensures, f64, finite, requires, verified

@verified(strict_fp=True)
def strict_dot_f64(a: Slice[f64], b: Slice[f64]) -> f64:
    requires(len(a) >= 1 and len(a) <= 1000000 and len(b) == len(a))
    requires(all_in(a, -1e150, 1e150) and all_in(b, -1e150, 1e150))  # the sum cannot overflow
    ensures(finite(result))
    acc: f64 = 0.0
    for i in range(0, len(a)):
        acc += a[i] * b[i]
    return acc
```

---

## 4. 1-Command SR 11-7 / MiFID II Compliance Audit Dossier

```bash
# Build with --strict-fp (enforces -ffp-contract=off and rejects FLOAT_REASSOC_HIGHAM)
nytro build examples/verified_quant_suite.py --out-dir build --strict-fp

# Generate an auditor-ready Markdown or JSON compliance dossier with live Z3 replay
nytro audit-report build/verified_quant_suite --smt --strict-fp --format md --out audit_dossier.md

# Run the complete 5-gate Quant/FinTech & Strict-FP verification suite
python3 benchmarks/test_v57_quant_fintech_suite.py
```

---

## 5. Run Quant `prange` Kernels Directly on NVIDIA A100/L4/H100 (Zero CUDA SDK)

```bash
nytro build examples/verified_quant_suite.py --out-dir build_cuda --backend cuda
```

Both `black_scholes_chain_prange_f64` (`20.78B options/sec` on A100) and `monte_carlo_gbm_losses_prange_f64` (`52.63B paths/sec` on A100) emit branchless FP64 PTX 8.0 (`0` register spills) and support `nytro.cuda_pin` + `nytro.cuda_batch`.
