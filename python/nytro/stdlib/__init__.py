"""Pre-Verified Everyday Standard Library (`nytro.stdlib`).

Zero-proof Level-1 drop-in verified kernels across all 4 Nytro verticals:
  - `nytro.stdlib.ml`      — `rmsnorm`, `softmax`, `gelu`, `cut_cross_entropy`, `swiglu`, `rope`, `grpo_loss`, `dpo_loss`
  - `nytro.stdlib.finance` — `vwap`, `sharpe_ratio`, `weighted_mid_price`, `match_order_book`
  - `nytro.stdlib.codecs`  — `crc32`, `validate_utf8`, `tokenize_json`, `deflate_decode_fixed`, `scan_protobuf`
  - `nytro.stdlib.data`    — `nullable_sum_count`, `nullable_zscore`, `string_ascii_upper`, `ArrowColumn`

Every kernel is compiled once, cached with `.abi3.so.sha256`, and independently audited by
`nytro-check` (`witnesses_bound=true`) before execution.
"""

from __future__ import annotations

from typing import Dict

from . import codecs, data, exchange_wire, finance, ml, risk


def verify_stdlib() -> Dict[str, str]:
    """Return verified `pyvir_sha256` digests for representative kernels across all 4 verticals."""
    import nytro

    return {
        "ml.rmsnorm": nytro.manifest(ml.get_rmsnorm())["pyvir_sha256"],
        "finance.sharpe_ratio": nytro.manifest(finance.get_sharpe_ratio())["pyvir_sha256"],
        "codecs.crc32": nytro.manifest(codecs.get_crc32())["pyvir_sha256"],
        "data.nullable_sum_count": nytro.manifest(data.get_nullable_sum_count())["pyvir_sha256"],
    }


def catalog() -> Dict[str, list[str]]:
    """List all pre-verified standard library functions grouped by vertical."""
    return {
        "ml": [
            "rmsnorm",
            "softmax",
            "gelu",
            "cut_cross_entropy",
            "cut_cross_entropy_backward",
            "swiglu",
            "rope",
            "grpo_loss",
            "dpo_loss",
        ],
        "finance": [
            "vwap",
            "rolling_vwap",
            "sharpe_ratio",
            "sortino_ratio",
            "max_drawdown",
            "ewma_volatility",
            "weighted_mid_price",
            "order_book_imbalance",
            "match_order_book",
            "black_scholes_call",
            "black_scholes_put",
            "black_scholes_chain",
            "implied_volatility",
            "monte_carlo_var_cvar",
            "check_pretrade_risk",
            "pro_rata_allocate",
            "apply_bps_fee",
            "mul_div_floor",
            "margin_requirement",
        ],
        "risk": [
            "check_pretrade_risk",
            "monte_carlo_var_cvar",
            "max_drawdown",
            "ewma_volatility",
            "margin_requirement",
            "pro_rata_allocate",
            "apply_bps_fee",
            "mul_div_floor",
        ],
        "exchange_wire": [
            "decode_itch5_add_order",
            "decode_cme_sbe_md_entry",
            "scan_fix_order_fast",
            "on_itch5_packet_tick",
        ],
        "codecs": ["crc32", "validate_utf8", "tokenize_json", "deflate_decode_fixed", "scan_protobuf"],
        "data": ["nullable_sum_count", "nullable_zscore", "string_ascii_upper"],
    }


__all__ = ["ml", "finance", "risk", "exchange_wire", "codecs", "data", "verify_stdlib", "catalog"]
