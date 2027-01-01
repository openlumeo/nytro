"""Formally Verified Bounded `exp(x)` `FP_FINITE` Kernels (`v2.5.0` — Priority 3A).

Demonstrates the bounded `exp(x)` finiteness lemma (`finite(x) AND x <= 80.0 => finite(exp(x))`)
proved in lockstep by both `verifier.rs` and the independent `nytro-check` TCB:
  1. `black_scholes_discount_finite`: `notional * exp(-(rate * maturity))` for `rate >= 0, maturity >= 0`.
  2. `clamped_softmax_denom_finite`:  `sum_i exp(min(x[i] - max_val, 0.0))` proved strictly positive & finite
     for logits within +-40 (beyond about 87 of spread, `exp` may underflow to 0.0).
  3. `bounded_exp_scalar_finite`:     `exp(x)` under explicit `requires(x >= -80.0)` and `requires(x <= 80.0)`.
"""

from nytro import (
    Slice,
    ensures,
    exp,
    f64,
    finite,
    i64,
    requires,
    verified,
)


@verified
def black_scholes_discount_finite(
    rate: f64,
    maturity: f64,
    notional: f64,
) -> f64:
    """Present value `notional * exp(-rate * maturity)` proved `NaN`/`Inf`-free via `RULE FP_FINITE`."""
    requires(finite(rate))
    requires(finite(maturity))
    requires(finite(notional))
    requires(rate >= 0.0)
    requires(maturity >= 0.0)
    ensures(finite(result))

    rt: f64 = rate * maturity
    df: f64 = exp(-rt)
    return notional * df


@verified
def clamped_softmax_denom_finite(
    x: Slice[f64],
    max_val: f64,
) -> f64:
    """Numerically-stable Softmax denominator `sum(exp(min(x[i] - max_val, 0.0)))` proved `> 0` & finite."""
    requires(len(x) >= 1)
    requires(all_in(x, -40.0, 40.0))
    requires(finite(max_val))
    requires(max_val <= 40.0)
    ensures(finite(result))
    ensures(result > 0.0)

    n: i64 = len(x)
    acc: f64 = 0.0
    for i in range(0, n):
        shifted: f64 = min(x[i] - max_val, 0.0)
        acc += exp(shifted)
    return acc


@verified
def bounded_exp_scalar_finite(x: f64) -> f64:
    """Scalar `exp(x)` proved finite under explicit `requires(x <= 80.0)` upper bound."""
    requires(finite(x))
    requires(x >= -80.0)
    requires(x <= 80.0)
    ensures(finite(result))
    ensures(result > 0.0)

    return exp(x)
