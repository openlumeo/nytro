"""Pre-Verified Everyday Standard Library (`pyrattle.stdlib`).

Zero-proof Level-1 drop-in verified kernels across all 4 PyRattle verticals:
  - `pyrattle.stdlib.ml`      — `rmsnorm`, `softmax`, `gelu`
  - `pyrattle.stdlib.finance` — `vwap`, `sharpe_ratio`, `weighted_mid_price`, `match_order_book`
  - `pyrattle.stdlib.codecs`  — `crc32`, `validate_utf8`, `tokenize_json`, `deflate_decode_fixed`, `scan_protobuf`
  - `pyrattle.stdlib.data`    — `nullable_sum_count`, `nullable_zscore`, `string_ascii_upper`, `ArrowColumn`

Every kernel is compiled once, cached with `.abi3.so.sha256`, and independently audited by
`pyrattle-check` (`witnesses_bound=true`) before execution.
"""

from __future__ import annotations

from typing import Dict

from . import codecs, data, finance, ml


def verify_stdlib() -> Dict[str, str]:
    """Return verified `pyvir_sha256` digests for representative kernels across all 4 verticals."""
    import pyrattle

    return {
        "ml.rmsnorm": pyrattle.manifest(ml.get_rmsnorm())["pyvir_sha256"],
        "finance.sharpe_ratio": pyrattle.manifest(finance.get_sharpe_ratio())["pyvir_sha256"],
        "codecs.crc32": pyrattle.manifest(codecs.get_crc32())["pyvir_sha256"],
        "data.nullable_sum_count": pyrattle.manifest(data.get_nullable_sum_count())["pyvir_sha256"],
    }


def catalog() -> Dict[str, list[str]]:
    """List all pre-verified standard library functions grouped by vertical."""
    return {
        "ml": ["rmsnorm", "softmax", "gelu"],
        "finance": [
            "vwap",
            "rolling_vwap",
            "sharpe_ratio",
            "sortino_ratio",
            "max_drawdown",
            "ewma_volatility",
            "weighted_mid_price",
            "order_book_imbalance",
            "black_scholes_call",
            "black_scholes_chain",
            "implied_volatility",
            "check_pretrade_risk",
            "pro_rata_allocate",
            "apply_bps_fee",
        ],
        "codecs": ["crc32", "validate_utf8", "tokenize_json", "deflate_decode_fixed", "scan_protobuf"],
        "data": ["nullable_sum_count", "nullable_zscore", "string_ascii_upper"],
    }


__all__ = ["ml", "finance", "codecs", "data", "verify_stdlib", "catalog"]
