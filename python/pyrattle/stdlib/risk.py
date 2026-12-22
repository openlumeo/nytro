"""Formally Verified Pre-Trade Risk Firewall, Tail Risk (VaR/CVaR) & Fixed-Point Ledger (`pyrattle.stdlib.risk`).

Curated alias over the Z3-proved, `--strict-fp` kernels in `pyrattle.stdlib.finance` for
risk engineering, clearing, and compliance teams.
"""

from __future__ import annotations

from .finance import (
    RISK_DECISION_NAMES,
    apply_bps_fee,
    check_pretrade_risk,
    ewma_volatility,
    margin_requirement,
    max_drawdown,
    monte_carlo_var_cvar,
    mul_div_floor,
    pro_rata_allocate,
)

__all__ = [
    "RISK_DECISION_NAMES",
    "check_pretrade_risk",
    "monte_carlo_var_cvar",
    "max_drawdown",
    "ewma_volatility",
    "margin_requirement",
    "pro_rata_allocate",
    "apply_bps_fee",
    "mul_div_floor",
]
