"""Pre-verified Quantitative Finance & Risk kernels (`pyrattle.stdlib.finance`)."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

from pyrattle import Slice, all_in, ensures, f64, finite, i64, requires, sqrt, verified


@lru_cache(maxsize=1)
def get_vwap() -> Any:
    @verified
    def stdlib_vwap(prices: Slice[i64], qtys: Slice[i64]) -> f64:
        requires(len(prices) >= 1)
        requires(len(qtys) == len(prices))
        requires(len(prices) <= 1000000)
        requires(all_in(prices, 0, 1000000))
        requires(all_in(qtys, 1, 100000))
        ensures(finite(result))
        acc_pv: i64 = prices[0] * qtys[0]
        acc_v: i64 = qtys[0]
        for i in range(1, len(prices)):
            acc_pv += prices[i] * qtys[i]
            acc_v += qtys[i]
        return f64(acc_pv) / f64(acc_v)

    return stdlib_vwap


@lru_cache(maxsize=1)
def get_sharpe_ratio() -> Any:
    @verified
    def stdlib_sharpe_ratio(returns: Slice[f64], rf: f64, eps: f64) -> f64:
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
        return (mean - rf) / sqrt(ss / f64(len(returns)) + eps)

    return stdlib_sharpe_ratio


@lru_cache(maxsize=1)
def get_weighted_mid_price() -> Any:
    @verified
    def stdlib_weighted_mid(bid: f64, ask: f64, bid_sz: f64, ask_sz: f64) -> f64:
        requires(finite(bid))
        requires(finite(ask))
        requires(finite(bid_sz))
        requires(finite(ask_sz))
        requires(bid_sz > 0.0)
        requires(ask_sz > 0.0)
        ensures(finite(result))
        return (bid * ask_sz + ask * bid_sz) / (bid_sz + ask_sz)

    return stdlib_weighted_mid


def vwap(prices: np.ndarray, qtys: np.ndarray) -> float:
    return float(get_vwap()(np.ascontiguousarray(prices, dtype=np.int64), np.ascontiguousarray(qtys, dtype=np.int64)))


def sharpe_ratio(returns: np.ndarray, risk_free: float = 0.0, eps: float = 1e-12) -> float:
    return float(get_sharpe_ratio()(np.ascontiguousarray(returns, dtype=np.float64), float(risk_free), float(eps)))


def weighted_mid_price(bid: float, ask: float, bid_sz: float, ask_sz: float) -> float:
    return float(get_weighted_mid_price()(float(bid), float(ask), float(bid_sz), float(ask_sz)))
