"""Pre-verified Quantitative Finance, Risk Firewall, Options & Fixed-Point Ledger (`nytro.stdlib.finance`).

Zero-proof Level-1 drop-in verified kernels — compiled once, cached with `.abi3.so.sha256`,
and independently audited by `nytro-check` (`witnesses_bound=true`) before `dlopen`:
  - Execution & Microstructure: `vwap`, `rolling_vwap`, `weighted_mid_price`, `order_book_imbalance`, `match_order_book`
  - Risk & Performance:         `sharpe_ratio`, `sortino_ratio`, `max_drawdown`, `ewma_volatility`, `monte_carlo_var_cvar`
  - Options & Solvers:          `black_scholes_call`, `black_scholes_put`, `black_scholes_chain` (multi-core `prange`), `implied_volatility` (`WHILE_TERM`)
  - Pre-Trade Risk & Ledger:    `check_pretrade_risk`, `pro_rata_allocate`, `apply_bps_fee`, `mul_div_floor`, `margin_requirement`
"""

from __future__ import annotations

import hashlib
import hmac
import importlib.machinery
import importlib.util
import os
import subprocess
import sysconfig
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Tuple

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

import nytro
from nytro import Slice, all_in, ensures, f64, finite, i64, requires, sqrt, verified

RISK_DECISION_NAMES: Dict[int, str] = {
    0: "ALLOW",
    1: "REJECT_INVALID_INPUT",
    2: "REJECT_KILL_SWITCH_DAILY_LOSS",
    3: "REJECT_MAX_NOTIONAL",
    4: "REJECT_PRICE_COLLAR",
    5: "REJECT_MAX_POSITION",
}


@lru_cache(maxsize=1)
def get_quant_module() -> Any:
    """Build (if not cached), audit with `nytro-check` + SHA-256 sidecar, and load `verified_quant_suite`."""
    src_path = Path(__file__).resolve().parent / "_quant_kernels.py"
    src_hash = hashlib.sha256(src_path.read_bytes()).hexdigest()[:16]
    base = Path(os.environ.get("NYTRO_CACHE_DIR") or (Path.home() / ".cache" / "nytro"))
    out_dir = base / "stdlib_quant" / f"{nytro.__version__}_{src_hash}"
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(out_dir, 0o700)
    except OSError:
        pass

    mod_name = "verified_quant_suite"
    so_path = out_dir / f"{mod_name}.abi3.so"
    so_sha_path = out_dir / f"{mod_name}.abi3.so.sha256"
    cert_path = out_dir / f"{mod_name}.pyrcert"
    pyvir_path = out_dir / f"{mod_name}.pyvir"

    # Also build cleanly into the cache dir using module name `verified_quant_suite`
    staged_py = out_dir / f"{mod_name}.py"
    cache_hit = so_path.is_file() and so_sha_path.is_file() and cert_path.is_file() and pyvir_path.is_file()
    if not cache_hit:
        staged_py.write_bytes(src_path.read_bytes())
        cli = nytro._bin_path("nytro")
        rt = nytro._runtime_lib_path()
        cmd = [cli, "build", str(staged_py), "--out-dir", str(out_dir), "--backend", "c", "--strict-fp", "--runtime-lib", rt]
        py_inc = nytro._python_include_dir() or (sysconfig.get_path("include") or "")
        if py_inc and os.path.isfile(os.path.join(py_inc, "Python.h")):
            cmd.extend(["--python-include", py_inc])
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Failed to build verified quant stdlib:\n{proc.stdout}\n{proc.stderr}")

    checker = nytro._bin_path("nytro-check")
    chk = subprocess.run([checker, str(cert_path), "--pyvir", str(pyvir_path)], capture_output=True, text=True)
    if chk.returncode != 0 or "VERIFIED OK" not in chk.stdout or "witnesses_bound=true" not in chk.stdout:
        raise RuntimeError(f"No-Proof-No-Run: `nytro-check` rejected quant stdlib:\n{chk.stdout}\n{chk.stderr}")

    actual_so_sha = hashlib.sha256(so_path.read_bytes()).hexdigest()
    if cache_hit:
        expected_so_sha = so_sha_path.read_text(encoding="utf-8").strip()
        if not hmac.compare_digest(expected_so_sha, actual_so_sha):
            raise RuntimeError("No-Proof-No-Run: cached quant stdlib `.abi3.so` SHA-256 mismatch (possible tampering)")
    else:
        tmp_sha = out_dir / f"{mod_name}.abi3.so.sha256.tmp.{os.getpid()}"
        tmp_sha.write_text(actual_so_sha + "\n", encoding="utf-8")
        os.replace(tmp_sha, so_sha_path)

    loader = importlib.machinery.ExtensionFileLoader(mod_name, str(so_path))
    spec = importlib.util.spec_from_loader(mod_name, loader)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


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
        return (mean - rf) / sqrt(ss / f64(len(returns)) + eps)

    return stdlib_sharpe_ratio


@lru_cache(maxsize=1)
def get_weighted_mid_price() -> Any:
    @verified
    def stdlib_weighted_mid(bid: f64, ask: f64, bid_sz: f64, ask_sz: f64) -> f64:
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

    return stdlib_weighted_mid


def vwap(prices: Any, qtys: Any) -> float:
    return float(get_vwap()(np.ascontiguousarray(prices, dtype=np.int64), np.ascontiguousarray(qtys, dtype=np.int64)))


def sharpe_ratio(returns: Any, risk_free: float = 0.0, eps: float = 1e-12) -> float:
    return float(get_sharpe_ratio()(np.ascontiguousarray(returns, dtype=np.float64), float(risk_free), float(eps)))


def weighted_mid_price(bid: float, ask: float, bid_sz: float, ask_sz: float) -> float:
    return float(get_weighted_mid_price()(float(bid), float(ask), float(bid_sz), float(ask_sz)))


def ewma_volatility(returns: Any, lam: float = 0.94, init_var: float = 1e-4) -> Any:
    r = np.ascontiguousarray(returns, dtype=np.float64)
    out = np.empty_like(r)
    get_quant_module().ewma_volatility_f64(r, out, float(lam), float(init_var))
    return out


def max_drawdown(equity: Any) -> float:
    eq = np.ascontiguousarray(equity, dtype=np.float64)
    return float(get_quant_module().max_drawdown_f64(eq))


def sortino_ratio(returns: Any, mar: float = 0.0, eps: float = 1e-12) -> float:
    r = np.ascontiguousarray(returns, dtype=np.float64)
    return float(get_quant_module().sortino_ratio_f64(r, float(mar), float(eps)))


def rolling_vwap(prices: Any, qtys: Any, window: int) -> Any:
    p = np.ascontiguousarray(prices, dtype=np.int64)
    q = np.ascontiguousarray(qtys, dtype=np.int64)
    out = np.empty_like(p)
    get_quant_module().rolling_vwap_i64(p, q, out, int(window))
    return out


def black_scholes_call(spot: float, strike: float, rate: float, maturity: float, sigma: float) -> Tuple[float, float, float]:
    """Return verified European Call `(price, delta, vega)` proved `NaN`/`Inf`-free."""
    px, delta, vega = get_quant_module().black_scholes_call_f64(
        float(spot), float(strike), float(rate), float(maturity), float(sigma)
    )
    return float(px), float(delta), float(vega)


def black_scholes_chain(spots: Any, strikes: Any, rates: Any, times: Any, sigmas: Any) -> Tuple[Any, Any]:
    """Multi-core `prange` verified European Call `(prices, deltas)` over an entire option chain."""
    s = np.ascontiguousarray(spots, dtype=np.float64)
    k = np.ascontiguousarray(strikes, dtype=np.float64)
    r = np.ascontiguousarray(rates, dtype=np.float64)
    t = np.ascontiguousarray(times, dtype=np.float64)
    v = np.ascontiguousarray(sigmas, dtype=np.float64)
    out_px = np.empty_like(s)
    out_delta = np.empty_like(s)
    get_quant_module().black_scholes_chain_prange_f64(s, k, r, t, v, out_px, out_delta)
    return out_px, out_delta


def implied_volatility(target_price: float, spot: float, strike: float, rate: float, maturity: float) -> float:
    """Termination-proved (`WHILE_TERM`) 60-step bisection implied volatility solver."""
    return float(
        get_quant_module().implied_vol_bisect_f64(
            float(target_price), float(spot), float(strike), float(rate), float(maturity)
        )
    )


def check_pretrade_risk(
    *,
    order_px: int,
    order_qty: int,
    is_buy: bool,
    ref_mid_px: int,
    cur_pos: int,
    daily_loss: int,
    max_notional: int,
    max_pos: int,
    max_collar_bps: int,
    max_daily_loss: int,
) -> Tuple[int, str]:
    """Sub-microsecond formally verified Pre-Trade Risk Firewall returning `(code, reason)`."""
    code = int(
        get_quant_module().check_pretrade_risk_i64(
            int(order_px),
            int(order_qty),
            1 if is_buy else 0,
            int(ref_mid_px),
            int(cur_pos),
            int(daily_loss),
            int(max_notional),
            int(max_pos),
            int(max_collar_bps),
            int(max_daily_loss),
        )
    )
    return code, RISK_DECISION_NAMES.get(code, f"UNKNOWN_{code}")


def pro_rata_allocate(total_cents: int, weights: Any) -> Tuple[Any, int]:
    """Penny-exact fixed-point pro-rata ledger allocation returning `(allocations, allocated_total)`."""
    w = np.ascontiguousarray(weights, dtype=np.int64)
    out = np.zeros_like(w)
    alloc_sum = int(get_quant_module().pro_rata_allocate_i64(int(total_cents), w, out))
    return out, alloc_sum


def apply_bps_fee(notional_cents: int, fee_bps: int) -> Tuple[int, int]:
    """Overflow-proved exact half-up basis-point fee returning `(fee_cents, net_cents)`."""
    fee, net = get_quant_module().apply_bps_fee_i64(int(notional_cents), int(fee_bps))
    return int(fee), int(net)


def order_book_imbalance(bid_sizes: Any, ask_sizes: Any, eps: float = 1e-12) -> float:
    """Multi-level L2 order-book imbalance proved `FP_FINITE`."""
    b = np.ascontiguousarray(bid_sizes, dtype=np.float64)
    a = np.ascontiguousarray(ask_sizes, dtype=np.float64)
    return float(get_quant_module().order_book_imbalance_f64(b, a, float(eps)))


def black_scholes_put(spot: float, strike: float, rate: float, maturity: float, sigma: float) -> Tuple[float, float, float]:
    """Return verified European Put `(price, put_delta, vega)` proved `NaN`/`Inf`-free."""
    px, delta, vega = get_quant_module().black_scholes_put_f64(
        float(spot), float(strike), float(rate), float(maturity), float(sigma)
    )
    return float(px), float(delta), float(vega)


def monte_carlo_var_cvar(
    spot: float,
    mu: float,
    sigma: float,
    horizon: float = 1.0 / 252.0,
    *,
    n_paths: int = 100_000,
    alpha: float = 0.99,
    seed: int = 42,
) -> Tuple[float, float]:
    """Multi-core `prange` deterministic GBM Monte Carlo `(VaR_alpha, CVaR_alpha)` (`PAR_RACE_FREE` + `FP_FINITE`)."""
    losses = np.empty(int(n_paths), dtype=np.float64)
    mod = get_quant_module()
    mod.monte_carlo_gbm_losses_prange_f64(losses, float(spot), float(mu), float(sigma), float(horizon), int(seed))
    losses.sort()
    var_v, cvar_v = mod.var_cvar_sorted_f64(losses, float(alpha))
    return float(var_v), float(cvar_v)


def mul_div_floor(a: int, b: int, denom: int) -> int:
    """Overflow-proved exact fixed-point integer `(a * b) // denom`."""
    return int(get_quant_module().mul_div_floor_i64(int(a), int(b), int(denom)))


def margin_requirement(
    abs_qty: int,
    mark_px_cents: int,
    init_margin_bps: int = 1500,
    maint_margin_bps: int = 1000,
) -> Tuple[int, int]:
    """Overflow-proved ceiling `(initial_margin_cents, maintenance_margin_cents)`."""
    im, mm = get_quant_module().margin_requirement_i64(
        int(abs_qty), int(mark_px_cents), int(init_margin_bps), int(maint_margin_bps)
    )
    return int(im), int(mm)


def match_order_book(
    bid_px: Any,
    bid_qty: Any,
    ask_px: Any,
    ask_qty: Any,
    max_fills: int = 0,
) -> Tuple[int, Any, Any]:
    """Termination-proved (`WHILE_TERM`) price-time order-book matcher returning `(n_fills, fill_qtys, fill_notionals)`.

    Mutates copies of `bid_qty`/`ask_qty` cleanly so caller arrays are not unexpectedly modified.
    """
    bp = np.ascontiguousarray(bid_px, dtype=np.int64)
    bq = np.array(bid_qty, dtype=np.int64, copy=True, order="C")
    ap = np.ascontiguousarray(ask_px, dtype=np.int64)
    aq = np.array(ask_qty, dtype=np.int64, copy=True, order="C")
    cap = int(max_fills) if max_fills > 0 else int(len(bp) + len(ap))
    out_q = np.empty(cap, dtype=np.int64)
    out_n = np.empty(cap, dtype=np.int64)
    n_fills = int(get_quant_module().match_order_book_i64(bp, bq, ap, aq, out_q, out_n))
    return n_fills, out_q[:n_fills], out_n[:n_fills]
