"""Pre-Verified Everyday Standard Library (`nytro.stdlib`).

Zero-proof Level-1 drop-in verified kernels across all 4 Nytro verticals:
  - `nytro.stdlib.ml`      — `rmsnorm`, `softmax`, `gelu`, `cut_cross_entropy`, `swiglu`, `rope`, `grpo_loss`, `dpo_loss`
  - `nytro.stdlib.finance` — `vwap`, `sharpe_ratio`, `weighted_mid_price`, `match_order_book`
  - `nytro.stdlib.codecs`  — `crc32`, `validate_utf8`, `tokenize_json`, `deflate_decode_fixed`, `scan_protobuf`
  - `nytro.stdlib.data`    — `nullable_sum_count`, `nullable_zscore`, `string_ascii_upper`, `ArrowColumn`
  - `nytro.stdlib.stats`   — `all_finite_f64`, `percentiles_f64`, `top_k_f32`
  - `nytro.stdlib.audio`   — `pcm_clamp_f32`, `preemphasis_f32`, `rms_energy_f32`, `silence_trim_bounds_f32`

Every kernel is compiled once, cached with `.abi3.so.sha256`, and independently audited by
`nytro-check` (`witnesses_bound=true`) before execution.
"""

from __future__ import annotations

from typing import Dict

from . import audio, byteops, codecs, data, finance, ml, risk, stats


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
        "byteops": [
            "rgba_box_inplace",
            "rgba_key_into",
            "RGBA8Scanlines",
            "sensor_difference_into",
            "rgba_luma_into",
        ],
        "ml": [
            "rmsnorm",
            "softmax",
            "gelu",
            "row_softmax_2d_f32",
            "shifted_variance_f64",
            "hwc_u8_to_chw_norm_f32",
            "rgb_to_gray_u8",
            "rgba_to_rgb_u8",
            "bilinear_resize_rgb_u8",
            "log10_clamp_f32",
            "cosine_sim_f32",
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
        "codecs": ["crc32", "validate_utf8", "tokenize_json", "deflate_decode_fixed", "scan_protobuf"],
        "data": ["nullable_sum_count", "nullable_zscore", "string_ascii_upper"],
        "stats": ["all_finite_f64", "percentiles_f64", "top_k_f32"],
        "audio": [
            "pcm_clamp_f32",
            "preemphasis_f32",
            "rms_energy_f32",
            "silence_trim_bounds_f32",
        ],
    }


__all__ = ["audio", "byteops", "ml", "finance", "risk", "codecs", "data", "stats", "verify_stdlib", "catalog"]
