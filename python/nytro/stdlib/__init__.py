"""Pre-Verified Everyday Standard Library (`nytro.stdlib`).

Zero-proof Level-1 drop-in verified kernels across all 4 Nytro verticals:
  - `nytro.stdlib.ml`      — `rmsnorm`, `softmax`, `gelu`, `cut_cross_entropy`, `swiglu`, `rope`, `grpo_loss`, `dpo_loss`
  - `nytro.stdlib.finance` — `vwap`, `sharpe_ratio`, `weighted_mid_price`, `match_order_book`
  - `nytro.stdlib.codecs`  — `crc32`, `adler32`, `sha256`, `xxh3_128`, `chained_block_hash_sha256_i32`, `chained_block_hash_xxh3_128_i32`, `validate_utf8`, `tokenize_json`, `deflate_decode_fixed`, `scan_protobuf`, `format_i64_ascii`, `format_f64_json`, `render_tito_logprobs_json`
  - `nytro.stdlib.data`    — `nullable_sum_count`, `nullable_zscore`, `string_ascii_upper`, `ArrowColumn`
  - `nytro.stdlib.stats`   — `all_finite_f64`, `percentiles_f64`, `top_k_f32`, `sort_f32`, `sort_f64`, `top_k_top_p_filter_f32`, `adaptive_spec_budget_f64`, `prefix_scan_i32`, `scatter_min_i32`, `bm25_score_csr_f64`, `subset_sum_ways_i64`, `jaccard_matrix_u64`
  - `nytro.stdlib.audio`   — `pcm_clamp_f32`, `preemphasis_f32`, `rms_energy_f32`, `silence_trim_bounds_f32`, `polyphase_resample_f32`, `resample_linear_f32`, `pcm16_stream_resample_u8`, `planar_interleave_pcm16_bytes`, `float32_to_pcm16_bytes`, `pcm16_bytes_to_f32`, `pcm16_trim_preemphasis_rms_clamp_f32`, `pcm16_resample_whisper_mel_pad_f32`, `g711_ulaw_encode`, `g711_ulaw_decode`, `g711_alaw_encode`, `g711_alaw_decode`, `wsola_best_offset_f32`, `dtw_align_f32`, `hysteresis_segments_f32`, `rms_window_min_split_f32`, `fft_f32`, `ifft_f32`, `rfft_f32`, `irfft_f32`, `stft_f32`, `stft_power_f32`, `istft_f32`, `log_mel_spectrogram_f32`, `kaldi_fbank_f32`, `lfr_cmvn_f32`, `kaldi_fbank_lfr_cmvn_f32`
  - `nytro.stdlib.vision`  — `video_f32_to_gbr_u8`, `patchify_norm_u8`, `lanczos3_resize_u8`, `mrope_positions_3d_i32`, `bicubic_resize_u8`, `encode_png_uncompressed_u8`, `rgba_composite_bilinear_patchify_norm_u8`, `qwen_vl_bicubic_merge_patchify_norm_u8`, `nv12_bilinear_patchify_norm_u8`, `exif_lanczos_multicrop_norm_f32`, `video_letterbox_grid_u8`
  - `nytro.stdlib.serving` — `lora_meta_prep_i32`, `check_interleaved_av_u8`, `apply_grammar_bitmask_f32`, `bitmask_to_csr_i32`, `radix_match_prefix_i64`, `radix_match_batch_i64`, `completion_head_i32`, `token_budget_partition_i64`, `gguf_q4_0_requant_f32`, `ngram_lookup`, `kv_slot_gather_i64`, `fp8_e4m3fn_quant_f32`, `fp8_e4m3fn_dequant_u8`, `int8_per_token_quant_f32`, `spec_decode_reject_sample_f32`, `prepare_block_tables_i32`
  - `nytro.stdlib.reduce`  — `rel_l1_stats_f32`, `cosine_l2_stats_f32`, `mean_var_f32`, `row_logsumexp_max_f32`, `cfg_combine_rescale_f32`, `tp_fixed_order_sum_rmsnorm_f32`
  - `nytro.stdlib.mxfp`    — OCP Microscaling `dequant_mxfp8_f32`, `quant_mxfp8_u8`, `dequant_mxfp4_f32`, `quant_mxfp4_u8`, `mxfp8_gemm_f32`, `mxfp8_matvec_f32`
  - `nytro.stdlib.jsonfmt` — `format_i64_ascii`, `format_i64_json_array`, `format_f64_json`, `format_f64_json_array`, `render_tito_logprobs_json`
  - `nytro.stdlib.gguf`    — bit-exact verified GGUF encoders & CPU dequantizers (`Q4_0`, `Q4_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`: `quantize_rows`, `dequantize_rows`)
  - `nytro.stdlib.text`    — verified zero-allocation English Porter2 (Snowball) batch stemmer (`stem_english`, `stem_english_batch`)

Every kernel is compiled once, cached with `.abi3.so.sha256`, and independently audited by
`nytro-check` (`witnesses_bound=true`) before execution.
"""

from __future__ import annotations

import importlib
from typing import Any, Dict

_SUBMODULES = (
    "audio",
    "byteops",
    "codecs",
    "data",
    "finance",
    "gguf",
    "gpu_ops",
    "graph",
    "jsonfmt",
    "ml",
    "mxfp",
    "reduce",
    "risk",
    "serving",
    "stats",
    "text",
    "vision",
)


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_SUBMODULES))


def verify_stdlib() -> Dict[str, str]:
    """Return verified `pyvir_sha256` digests for representative kernels across all 4 verticals."""
    import nytro

    ml_mod = __getattr__("ml")
    fin_mod = __getattr__("finance")
    cod_mod = __getattr__("codecs")
    data_mod = __getattr__("data")
    return {
        "ml.rmsnorm": nytro.manifest(ml_mod.get_rmsnorm())["pyvir_sha256"],
        "finance.sharpe_ratio": nytro.manifest(fin_mod.get_sharpe_ratio())["pyvir_sha256"],
        "codecs.crc32": nytro.manifest(cod_mod.get_crc32())["pyvir_sha256"],
        "data.nullable_sum_count": nytro.manifest(data_mod.get_nullable_sum_count())["pyvir_sha256"],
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
            "rgba_composite_rgb_u8",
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
        "codecs": [
            "crc32",
            "adler32",
            "sha256",
            "xxh3_128",
            "chained_block_hash_sha256_i32",
            "chained_block_hash_xxh3_128_i32",
            "validate_utf8",
            "tokenize_json",
            "deflate_decode_fixed",
            "scan_protobuf",
            "format_i64_ascii",
            "format_i64_json_array",
            "format_f64_json",
            "format_f64_json_array",
            "render_tito_logprobs_json",
        ],
        "data": ["nullable_sum_count", "nullable_zscore", "string_ascii_upper"],
        "stats": [
            "all_finite_f64",
            "all_finite_f32",
            "percentiles_f64",
            "top_k_f32",
            "sort_f32",
            "sort_f64",
            "top_k_top_p_filter_f32",
            "adaptive_spec_budget_f64",
            "prefix_scan_i32",
            "scatter_min_i32",
            "bm25_score_csr_f64",
            "subset_sum_ways_i64",
            "jaccard_matrix_u64",
            "linear_sum_assignment_f64",
            "kalman_xyah_predict_f64",
            "kalman_xyah_update_f64",
            "binary_average_precision_u8",
            "hamming_distance_matrix_u8",
            "group_advantage_norm_f64",
            "csr_scatter_f32",
            "inv_freq_weights_f64",
        ],
        "audio": [
            "pcm_clamp_f32",
            "preemphasis_f32",
            "rms_energy_f32",
            "silence_trim_bounds_f32",
            "polyphase_resample_f32",
            "resample_linear_f32",
            "pcm16_stream_resample_u8",
            "planar_interleave_pcm16_bytes",
            "float32_to_pcm16_bytes",
            "pcm16_bytes_to_f32",
            "pcm16_mix_gain_clip_u8",
            "pcm16_rms_dbfs_u8",
            "pcm16_trim_preemphasis_rms_clamp_f32",
            "pcm16_resample_whisper_mel_pad_f32",
            "g711_ulaw_encode",
            "g711_ulaw_decode",
            "g711_alaw_encode",
            "g711_alaw_decode",
            "wsola_best_offset_f32",
            "dtw_align_f32",
            "dtw_trace_whisper_f32",
            "hysteresis_segments_f32",
            "rms_window_min_split_f32",
            "fft_f32",
            "ifft_f32",
            "rfft_f32",
            "irfft_f32",
            "stft_f32",
            "stft_power_f32",
            "istft_f32",
            "log_mel_spectrogram_f32",
            "kaldi_fbank_f32",
            "lfr_cmvn_f32",
            "kaldi_fbank_lfr_cmvn_f32",
        ],
        "vision": [
            "video_f32_to_gbr_u8",
            "patchify_norm_u8",
            "lanczos3_resize_u8",
            "mrope_positions_3d_i32",
            "bicubic_resize_u8",
            "encode_png_uncompressed_u8",
            "rgba_composite_bilinear_patchify_norm_u8",
            "qwen_vl_bicubic_merge_patchify_norm_u8",
            "nv12_bilinear_patchify_norm_u8",
            "exif_lanczos_multicrop_norm_f32",
            "video_letterbox_grid_u8",
            "yolo_letterbox_bgr2rgb_chw_norm_f32",
            "random_hsv_bgr_u8",
            "nms_xyxy_f32",
            "rotated_nms_probiou_f32",
            "box_iou_matrix_f32",
            "polygon_contains_points_f32",
        ],
        "serving": [
            "lora_meta_prep_i32",
            "check_interleaved_av_u8",
            "apply_grammar_bitmask_f32",
            "bitmask_to_csr_i32",
            "radix_match_prefix_i64",
            "radix_match_batch_i64",
            "completion_head_i32",
            "token_budget_partition_i64",
            "gguf_q4_0_requant_f32",
            "ngram_lookup",
            "kv_slot_gather_i64",
            "fp8_e4m3fn_quant_f32",
            "fp8_e4m3fn_dequant_u8",
            "int8_per_token_quant_f32",
            "spec_decode_reject_sample_f32",
            "prepare_block_tables_i32",
            "sliding_window_rate_check_i64",
        ],
        "reduce": [
            "rel_l1_stats_f32",
            "rel_l1_stats_bf16",
            "rel_l1_stats_f16",
            "cosine_l2_stats_f32",
            "cosine_similarity_scaled_f64",
            "batch_cosine_similarity_f64",
            "mean_var_f32",
            "row_logsumexp_max_f32",
            "cfg_combine_rescale_f32",
            "cfg_combine_rescale_2d_f32",
            "cfg_combine_rescale_2d_bf16",
            "tp_fixed_order_sum_rmsnorm_f32",
        ],
        "mxfp": [
            "dequant_mxfp8_f32",
            "quant_mxfp8_u8",
            "dequant_mxfp4_f32",
            "quant_mxfp4_u8",
            "mxfp8_gemm_f32",
            "mxfp8_matvec_f32",
        ],
        "gpu_ops": [
            "video_bcthw_to_bthwc_u8",
            "snake1d",
            "snake_beta1d",
            "seedvr2_srgb_to_lab",
            "seedvr2_lab_to_srgb_u8_hwc",
            "seedvr2_atrous_lowpass_121",
        ],
        "jsonfmt": [
            "format_i64_ascii",
            "format_i64_json_array",
            "format_f64_json",
            "format_f64_json_array",
            "render_tito_logprobs_json",
        ],
        "gguf": [
            "quantize_rows",
            "dequantize_rows",
        ],
        "graph": [
            "louvain_one_level_csr_f64",
            "brandes_betweenness_csr_f64",
            "minhash_batch_shingles_u32",
        ],
        "text": [
            "stem_english",
            "stem_english_batch",
            "scan_sse_lf_batch_u8",
            "count_words_utf8_u8",
            "jaro_similarity",
            "jaro_winkler_similarity",
            "jaro_winkler_batch",
            "damerau_levenshtein_le1",
            "jaro_winkler_cdist_u8",
            "collapse_ascii_ws_u8",
            "json_object_span_u8",
            "normalize_text",
            "extract_first_json_object",
        ],
    }


__all__ = [
    "audio",
    "byteops",
    "ml",
    "finance",
    "risk",
    "codecs",
    "data",
    "stats",
    "vision",
    "serving",
    "reduce",
    "mxfp",
    "gpu_ops",
    "jsonfmt",
    "gguf",
    "graph",
    "text",
    "verify_stdlib",
    "catalog",
]
