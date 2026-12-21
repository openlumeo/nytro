"""Formally Verified Floating-Point Integrity (`finite(x)` + `RULE FP_FINITE`, `v1.6.0`).

Demonstrates Quant / Fintech & ML kernels that mathematically certify NaN/Inf absence
(`ensures(finite(result))`) AND enforce `isfinite(...)` guards at the CPython `abi3` boundary.
"""

from pyrattle import Slice, ensures, f64, finite, requires, sqrt, verified


@verified
def sharpe_ratio_finite(returns: Slice[f64], rf: f64, eps: f64) -> f64:
    """NaN/Inf-free annualized Sharpe ratio (`RULE FP_FINITE` + `DIV_NONZERO_F64`)."""
    requires(len(returns) >= 1)
    requires(len(returns) <= 10000000)
    requires(finite(returns))
    requires(finite(rf))
    requires(finite(eps))
    requires(eps > 0.0)
    ensures(finite(result))

    s: f64 = 0.0
    for i in range(0, len(returns)):
        s += returns[i]
    mean: f64 = s / f64(len(returns))

    ss: f64 = 0.0
    for i in range(0, len(returns)):
        d: f64 = returns[i] - mean
        ss += d * d
    std: f64 = sqrt(ss / f64(len(returns)) + eps)
    return (mean - rf) / std


@verified
def weighted_mid_price_finite(bid: f64, ask: f64, bid_sz: f64, ask_sz: f64) -> f64:
    """NaN/Inf-free order-book micro-price (`RULE FP_FINITE` + strict positive denominator)."""
    requires(finite(bid))
    requires(finite(ask))
    requires(finite(bid_sz))
    requires(finite(ask_sz))
    requires(bid_sz > 0.0)
    requires(ask_sz > 0.0)
    ensures(finite(result))

    return (bid * ask_sz + ask * bid_sz) / (bid_sz + ask_sz)
