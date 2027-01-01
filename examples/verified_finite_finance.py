"""Formally Verified Floating-Point Integrity (`finite(x)` + `RULE FP_FINITE`, `v1.6.0`).

Demonstrates Quant / Fintech & ML kernels that mathematically certify NaN/Inf absence
(`ensures(finite(result))`) AND enforce `isfinite(...)` guards at the CPython `abi3` boundary.
"""

from nytro import Slice, all_in, ensures, f64, finite, requires, sqrt, verified


@verified
def sharpe_ratio_finite(returns: Slice[f64], rf: f64, eps: f64) -> f64:
    """NaN/Inf-free annualized Sharpe ratio (`RULE FP_FINITE` + `DIV_NONZERO_F64`)."""
    requires(len(returns) >= 1)
    requires(len(returns) <= 10000000)
    requires(all_in(returns, -1e100, 1e100))
    requires(finite(rf))
    requires(rf >= -1e100)
    requires(rf <= 1e100)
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
    requires(bid >= -1e100)
    requires(bid <= 1e100)
    requires(finite(ask))
    requires(ask >= -1e100)
    requires(ask <= 1e100)
    requires(finite(bid_sz))
    requires(bid_sz <= 1e100)
    requires(finite(ask_sz))
    requires(ask_sz <= 1e100)
    requires(bid_sz >= 1e-100)
    requires(ask_sz >= 1e-100)
    ensures(finite(result))

    return (bid * ask_sz + ask * bid_sz) / (bid_sz + ask_sz)
