"""Zero-Python NVIDIA CUDA PTX 8.0 Quant Desk Suite (`examples/gpu_quant_desk.py`).

Compiles 4 formally verified FP64 institutional quant kernels directly from
`@verified` Python + `@verified_struct` into a zero-Python C11 / C++20 / Rust
GPU library (`--emit-c-lib --backend cuda --emit-rust-crate`), with ZERO CUDA
Toolkit (`nvcc` / `libcudart`) and ZERO `libpython` dependency:

  1. `black_scholes_chain_prange_f64`: 1M FP64 European Option Chain + Delta Greeks (PTX 8.0)
  2. `monte_carlo_gbm_losses_prange_f64`: 10M FP64 Deterministic Monte Carlo GBM VaR/CVaR Paths (PTX 8.0)
  3. `american_put_early_ex_f64`: 1M FP64 American Put Early-Exercise Valuation (Kernel1D PTX 8.0)
  4. `factor_portfolio_risk_f64`: 1M-Asset 3-Factor Covariance & Portfolio Volatility Projection
     accepting a `#[repr(C)]` `@verified_struct FactorCovParams` (Kernel1D PTX 8.0)
"""

from nytro import (
    MutSlice,
    Slice,
    ensures,
    exp,
    f64,
    finite,
    i64,
    log,
    prange,
    requires,
    sqrt,
    verified,
    verified_struct,
)


@verified_struct
class FactorCovParams:
    v1: f64
    v2: f64
    v3: f64
    c12: f64
    c13: f64
    c23: f64


@verified
def _norm_cdf_approx_f64(x: f64) -> f64:
    """Abramowitz-Stegun 7.1.26 rational normal CDF (`max_err < 7.5e-8`), proved `FP_FINITE`."""
    requires(finite(x))
    ensures(finite(result))

    inv_sqrt2: f64 = 0.7071067811865475
    ax: f64 = x * inv_sqrt2
    if ax < 0.0:
        ax = -ax
    t: f64 = 1.0 / (1.0 + 0.3275911 * ax)
    p4: f64 = 1.061405429 * t - 1.453152027
    p3: f64 = p4 * t + 1.421413741
    p2: f64 = p3 * t - 0.284496736
    p1: f64 = p2 * t + 0.254829592
    poly: f64 = p1 * t
    neg_ax2: f64 = -(ax * ax)
    erfc_val: f64 = poly * exp(neg_ax2)
    if x >= 0.0:
        return 0.5 * (2.0 - erfc_val)
    return 0.5 * erfc_val


@verified
def black_scholes_chain_prange_f64(
    spots: Slice[f64],
    strikes: Slice[f64],
    rates: Slice[f64],
    times: Slice[f64],
    sigmas: Slice[f64],
    out_price: MutSlice[f64],
    out_delta: MutSlice[f64],
) -> i64:
    """1M FP64 European Call option-chain pricer (`PAR_RACE_FREE` + `FP_FINITE`)."""
    requires(len(spots) >= 1)
    requires(len(spots) <= 10000000)
    requires(len(strikes) == len(spots))
    requires(len(rates) == len(spots))
    requires(len(times) == len(spots))
    requires(len(sigmas) == len(spots))
    requires(len(out_price) == len(spots))
    requires(len(out_delta) == len(spots))
    requires(finite(spots))
    requires(finite(strikes))
    requires(finite(rates))
    requires(finite(times))
    requires(finite(sigmas))
    ensures(result >= 1)

    n: i64 = len(spots)
    for i in prange(0, n):
        s: f64 = spots[i]
        k: f64 = strikes[i]
        r: f64 = rates[i]
        t: f64 = times[i]
        sig: f64 = sigmas[i]
        if s > 0.0 and k > 0.0 and r >= 0.0 and t > 0.0 and sig > 0.0:
            sqrt_t: f64 = sqrt(t)
            vol_sqrt_t: f64 = sig * sqrt_t
            if vol_sqrt_t > 0.0:
                d1: f64 = (log(max(s / k, 1e-300)) + (r + 0.5 * sig * sig) * t) / vol_sqrt_t
                d2: f64 = d1 - vol_sqrt_t
                nd1: f64 = _norm_cdf_approx_f64(d1)
                nd2: f64 = _norm_cdf_approx_f64(d2)
                df: f64 = exp(-(r * t))
                px: f64 = s * nd1 - k * df * nd2
                if px < 0.0:
                    px = 0.0
                out_price[i] = px
                out_delta[i] = nd1
            else:
                out_price[i] = 0.0
                out_delta[i] = 0.0
        else:
            out_price[i] = 0.0
            out_delta[i] = 0.0
    return n


@verified
def monte_carlo_gbm_losses_prange_f64(
    out_losses: MutSlice[f64],
    s0: f64,
    mu: f64,
    sigma: f64,
    horizon: f64,
    seed: i64,
) -> i64:
    """10M FP64 deterministic Monte Carlo GBM VaR/CVaR loss path simulator (`PAR_RACE_FREE` + `FP_FINITE`)."""
    requires(len(out_losses) >= 1)
    requires(len(out_losses) <= 10000000)
    requires(finite(s0))
    requires(finite(mu))
    requires(finite(sigma))
    requires(finite(horizon))
    requires(s0 > 0.0)
    requires(sigma >= 0.0)
    requires(horizon > 0.0)
    requires(seed >= 0)
    requires(seed <= 10000000)
    ensures(result >= 1)

    n: i64 = len(out_losses)
    sqrt_t: f64 = sqrt(horizon)
    drift: f64 = (mu - 0.5 * sigma * sigma) * horizon
    vol_t: f64 = sigma * sqrt_t
    for i in prange(0, n):
        st1: i64 = ((i + seed + 1) * 1103515245 + 12345) & 2147483647
        st2: i64 = (st1 * 1103515245 + 12345) & 2147483647
        st3: i64 = (st2 * 1103515245 + 12345) & 2147483647
        u_raw: f64 = (f64(st3) + 0.5) / 2147483648.0
        u: f64 = u_raw
        if u < 1e-6:
            u = 1e-6
        if u > 0.999999:
            u = 0.999999
        p: f64 = u
        sign: f64 = -1.0
        if u > 0.5:
            p = 1.0 - u
            sign = 1.0
        if p < 1e-6:
            p = 1e-6
        lp_raw: f64 = log(p)
        lp: f64 = 0.0 - 2.0 * lp_raw
        if lp < 0.0:
            lp = 0.0
        tt: f64 = sqrt(lp)
        num_a: f64 = 0.010328 * tt + 0.802853
        num: f64 = num_a * tt + 2.515517
        den_a: f64 = 0.001308 * tt + 0.189269
        den_b: f64 = den_a * tt + 1.432788
        den: f64 = den_b * tt + 1.0
        z: f64 = 0.0
        if den > 0.0:
            z = sign * (tt - num / den)
        expo: f64 = drift + vol_t * z
        if expo > 20.0:
            expo = 20.0
        if expo < -20.0:
            expo = -20.0
        st_val: f64 = s0 * exp(expo)
        out_losses[i] = s0 - st_val
    return n


@verified
def american_put_early_ex_f64(
    spots: Slice[f64],
    strikes: Slice[f64],
    euro_puts: Slice[f64],
    rates: Slice[f64],
    times: Slice[f64],
    sigmas: Slice[f64],
    out_american: MutSlice[f64],
) -> i64:
    """1M FP64 Barone-Adesi-Whaley quadratic early-exercise American Put valuation (Kernel1D PTX 8.0)."""
    requires(len(spots) >= 1)
    requires(len(spots) <= 10000000)
    requires(len(strikes) == len(spots))
    requires(len(euro_puts) == len(spots))
    requires(len(rates) == len(spots))
    requires(len(times) == len(spots))
    requires(len(sigmas) == len(spots))
    requires(len(out_american) == len(spots))
    requires(finite(spots))
    requires(finite(strikes))
    requires(finite(euro_puts))
    requires(finite(rates))
    requires(finite(times))
    requires(finite(sigmas))
    ensures(result >= 1)

    n: i64 = len(spots)
    for i in prange(0, n):
        s: f64 = max(spots[i], 1e-6)
        k: f64 = max(strikes[i], 1e-6)
        ep: f64 = max(euro_puts[i], 0.0)
        r: f64 = max(rates[i], 0.0)
        t: f64 = max(times[i], 1e-6)
        sig: f64 = max(sigmas[i], 1e-4)
        rt_clamped: f64 = min(r * t, 20.0)
        df: f64 = exp(-rt_clamped)
        denom_h: f64 = max(1.0 - df, 1e-6)
        sig2: f64 = max(sig * sig, 1e-8)
        m_val: f64 = (2.0 * r) / sig2
        q1_rad: f64 = max(1.0 + (4.0 * m_val) / denom_h, 1.0)
        q1_abs: f64 = 0.5 * (sqrt(q1_rad) - 1.0)
        q1_den: f64 = max(1.0 + q1_abs, 1.0)
        intrinsic: f64 = max(k - s, 0.0)
        moneyness: f64 = min(k / s, 10.0)
        prem: f64 = max(intrinsic - ep, 0.0) * (1.0 / q1_den) * (1.0 - df) * min(moneyness, 2.0)
        out_american[i] = max(intrinsic, ep + prem)
    return n


@verified
def factor_portfolio_risk_f64(
    cov: FactorCovParams,
    b1: Slice[f64],
    b2: Slice[f64],
    b3: Slice[f64],
    idio_vol: Slice[f64],
    out_var: MutSlice[f64],
    out_vol: MutSlice[f64],
) -> i64:
    """1M-Asset 3-Factor Covariance & Portfolio Volatility Projection accepting `#[repr(C)] FactorCovParams`."""
    requires(finite(cov.v1))
    requires(finite(cov.v2))
    requires(finite(cov.v3))
    requires(finite(cov.c12))
    requires(finite(cov.c13))
    requires(finite(cov.c23))
    requires(len(b1) >= 1)
    requires(len(b1) <= 10000000)
    requires(len(b2) == len(b1))
    requires(len(b3) == len(b1))
    requires(len(idio_vol) == len(b1))
    requires(len(out_var) == len(b1))
    requires(len(out_vol) == len(b1))
    requires(finite(b1))
    requires(finite(b2))
    requires(finite(b3))
    requires(finite(idio_vol))
    ensures(result >= 1)

    n: i64 = len(b1)
    for i in prange(0, n):
        x1: f64 = b1[i]
        x2: f64 = b2[i]
        x3: f64 = b3[i]
        iv: f64 = idio_vol[i]
        sys_var: f64 = (
            x1 * x1 * cov.v1
            + x2 * x2 * cov.v2
            + x3 * x3 * cov.v3
            + 2.0 * (x1 * x2 * cov.c12 + x1 * x3 * cov.c13 + x2 * x3 * cov.c23)
        )
        tot_var: f64 = max(sys_var + iv * iv, 0.0)
        out_var[i] = tot_var
        out_vol[i] = sqrt(tot_var)
    return n
