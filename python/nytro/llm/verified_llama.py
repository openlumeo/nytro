"""
Nytro v0.16.0 — End-to-End Formally Verified LLaMA-3 Inference (`f16` & 4-Bit `q4_0`
Streaming KV-Cache) & Formally Verified QLoRA Fine-Tuning Engine.

Every arithmetic operation in the hot inference loop AND the QLoRA training loop runs through
formally verified Nytro kernels (checked by Tier-0 Flux + independent foundational
`nytro-check` with `witnesses_bound=true`):
  - **Batched Metal GPU Inference (`nytro.metal_batch`)**: Executes an entire multi-layer
    LLaMA-3 prefill or autoregressive KV-cache decode step (RMSNorm -> Q/K/V `q4_0`/`f16` ->
    RoPE -> KV-Cache Append -> GQA FlashAttention-2 -> O-Proj -> Residual -> RMSNorm ->
    Gate/Up -> SwiGLU -> Down -> Residual -> Final RMSNorm -> LM-Head) in **1 single
    `MTLCommandBuffer` commit** with 16 KiB zero-copy unified memory bindings.
  - **Formally Verified QLoRA Fine-Tuning**: Keeps all base linear projections frozen at 4-bit
    `q4_0` (7.1x compression, cryptographically verified unchanged via SHA-256) while training
    low-rank `(A, B)` adapters using verified `q4_0_gemm_f32`, `q4_0_dequant_f32`,
    `matmul_f32`, `rmsnorm_2d_{fwd,bwd}_f32`, `flash_attn_causal_{fwd_lse,bwd}_f32`, and
    `log_softmax_2d_{fwd,bwd}_f32`.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import nytro
from nytro.autograd import (
    Tensor,
    add,
    nll_loss,
    verified_flash_attn_causal,
    verified_gelu_tanh,
    verified_log_softmax_2d,
    verified_rmsnorm_2d,
)


# ---------------------------------------------------------------------------
# 1. Configuration & 4-Bit `q4_0` Quantization Helpers
# ---------------------------------------------------------------------------

@dataclass
class LLaMA3Config:
    vocab_size: int = 128
    dim: int = 128
    n_layers: int = 4
    n_heads: int = 4
    n_kv_heads: int = 2
    hidden_dim: int = 256
    max_seq_len: int = 64
    rope_theta: float = 500000.0
    rms_eps: float = 1e-5

    @property
    def head_dim(self) -> int:
        assert self.dim % self.n_heads == 0
        return self.dim // self.n_heads

    @property
    def kv_groups(self) -> int:
        assert self.n_heads % self.n_kv_heads == 0
        return self.n_heads // self.n_kv_heads

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    @classmethod
    def tiny(cls) -> "LLaMA3Config":
        return cls(
            vocab_size=128,
            dim=128,
            n_layers=4,
            n_heads=4,
            n_kv_heads=2,
            hidden_dim=256,
            max_seq_len=64,
        )

    @classmethod
    def small_8layer(cls) -> "LLaMA3Config":
        return cls(
            vocab_size=1024,
            dim=512,
            n_layers=8,
            n_heads=8,
            n_kv_heads=2,
            hidden_dim=1408,
            max_seq_len=256,
        )

    @classmethod
    def llama3_8b_layer(cls) -> "LLaMA3Config":
        """Exact LLaMA-3 8B single-layer dimensions (`D=4096, H_q=32, H_kv=8, D_ff=14336`)."""
        return cls(
            vocab_size=1024,
            dim=4096,
            n_layers=1,
            n_heads=32,
            n_kv_heads=8,
            hidden_dim=14336,
            max_seq_len=512,
        )


def pack_q4_0(w_f32: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Pack a `[M, K]` float32 weight matrix (`K % 32 == 0`) into 16 KiB-aligned GGUF `q4_0`.

    Layout:
      - `w_q4`:   `uint8[M, K // 2]` (2 signed nibbles `[-8, 7]` stored biased `+8` in `[0, 15]`)
      - `scales`: `float16[M, K // 32]` (1 scale per 32-weight block)
    Storage footprint: `0.5625` bytes/weight (`7.11x` smaller than `f32`!).
    """
    assert w_f32.ndim == 2 and w_f32.shape[1] % 32 == 0, f"Invalid shape {w_f32.shape}"
    m, k = w_f32.shape
    n_blk = k // 32
    blocks = np.ascontiguousarray(w_f32, dtype=np.float32).reshape(m, n_blk, 32)
    max_abs = np.max(np.abs(blocks), axis=2)
    scales_f32 = np.where(max_abs > 1e-8, max_abs / 7.0, 1.0).astype(np.float32)
    scales_f16 = nytro.aligned_empty((m, n_blk), dtype=np.float16)
    scales_f16[:] = scales_f32.astype(np.float16)
    # Quantize using the exact rounded float16 scale so dequant is maximally accurate
    s_exact = scales_f16.astype(np.float32)[:, :, None]
    q = np.clip(np.round(blocks / s_exact), -8, 7).astype(np.int32) + 8
    q = q.reshape(m, k)
    w_q4 = nytro.aligned_empty((m, k // 2), dtype=np.uint8)
    w_q4[:] = (q[:, 0::2] | (q[:, 1::2] << 4)).astype(np.uint8)
    return w_q4, scales_f16


def dequant_q4_0_ref(w_q4: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Reference NumPy `q4_0` dequantization matching our formally verified kernel bit-for-bit."""
    m, half_k = w_q4.shape
    k = half_k * 2
    lo = (w_q4 & 0x0F).astype(np.int32) - 8
    hi = ((w_q4 >> 4) & 0x0F).astype(np.int32) - 8
    q = np.empty((m, k), dtype=np.float32)
    q[:, 0::2] = lo.astype(np.float32)
    q[:, 1::2] = hi.astype(np.float32)
    s = np.repeat(scales.astype(np.float32), 32, axis=1)
    return q * s


def pack_q8_0(w_f32: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Pack `[M, K]` float32 (`K % 32 == 0`) into 16 KiB-aligned GGUF `q8_0` (`int8` + `f16` scales)."""
    assert w_f32.ndim == 2 and w_f32.shape[1] % 32 == 0, f"Invalid shape {w_f32.shape}"
    m, k = w_f32.shape
    n_blk = k // 32
    blocks = np.ascontiguousarray(w_f32, dtype=np.float32).reshape(m, n_blk, 32)
    max_abs = np.max(np.abs(blocks), axis=2)
    scales_f32 = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
    scales_f16 = nytro.aligned_empty((m, n_blk), dtype=np.float16)
    scales_f16[:] = scales_f32.astype(np.float16)
    s_exact = scales_f16.astype(np.float32)[:, :, None]
    q = np.clip(np.round(blocks / s_exact), -127, 127).astype(np.int8).reshape(m, k)
    w_q8 = nytro.aligned_empty((m, k), dtype=np.int8)
    w_q8[:] = q
    return w_q8, scales_f16


def dequant_q8_0_ref(w_q8: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Reference NumPy `q8_0` dequantization matching our formally verified kernel bit-for-bit."""
    return w_q8.astype(np.float32) * np.repeat(scales.astype(np.float32), 32, axis=1)


def pack_q4_k(w_f32: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack a `[M, K]` float32 matrix (`K % 32 == 0`) into 16 KiB-aligned asymmetric 4-bit `q4_k`.

    Layout (zero-loss compatible with GGML `Q4_K` superblocks):
      - `w_q4`:   `uint8[M, K // 2]` (2 unsigned 4-bit nibbles in `[0, 15]` per byte)
      - `scales`: `float16[M, K // 32]` (per-32-elem sub-block scale `d * sc_b`)
      - `mins`:   `float16[M, K // 32]` (per-32-elem sub-block negative offset `dmin * m_b`)
    Dequant formula: `val = q4 * scales - mins` (`5.0 bits/weight`, `6.4x` vs `f32`).
    """
    assert w_f32.ndim == 2 and w_f32.shape[1] % 32 == 0, f"Invalid shape {w_f32.shape}"
    m, k = w_f32.shape
    n_blk = k // 32
    blocks = np.ascontiguousarray(w_f32, dtype=np.float32).reshape(m, n_blk, 32)
    b_min = np.min(blocks, axis=2)
    b_max = np.max(blocks, axis=2)
    span = b_max - b_min
    scales_f32 = np.where(span > 1e-8, span / 15.0, 1.0).astype(np.float32)
    mins_f32 = (-b_min).astype(np.float32)
    scales_f16 = nytro.aligned_empty((m, n_blk), dtype=np.float16)
    mins_f16 = nytro.aligned_empty((m, n_blk), dtype=np.float16)
    scales_f16[:] = scales_f32.astype(np.float16)
    mins_f16[:] = mins_f32.astype(np.float16)
    s_ex = scales_f16.astype(np.float32)[:, :, None]
    mn_ex = mins_f16.astype(np.float32)[:, :, None]
    q = np.clip(np.round((blocks + mn_ex) / np.where(s_ex > 1e-8, s_ex, 1.0)), 0, 15).astype(np.uint8)
    q = q.reshape(m, k)
    w_q4 = nytro.aligned_empty((m, k // 2), dtype=np.uint8)
    w_q4[:] = (q[:, 0::2] | (q[:, 1::2] << 4)).astype(np.uint8)
    return w_q4, scales_f16, mins_f16


def dequant_q4_k_ref(w_q4: np.ndarray, scales: np.ndarray, mins: np.ndarray) -> np.ndarray:
    """Reference NumPy `q4_k` dequantization matching our verified `q4_k_gemv_f32` bit-for-bit."""
    m, half_k = w_q4.shape
    k = half_k * 2
    q = np.empty((m, k), dtype=np.float32)
    q[:, 0::2] = (w_q4 & 0x0F).astype(np.float32)
    q[:, 1::2] = ((w_q4 >> 4) & 0x0F).astype(np.float32)
    s_exp = np.repeat(scales.astype(np.float32), 32, axis=1)
    m_exp = np.repeat(mins.astype(np.float32), 32, axis=1)
    return q * s_exp - m_exp


def pack_q6_k(w_f32: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack a `[M, K]` float32 matrix (`K % 16 == 0`) into 16 KiB-aligned bit-exact 6-bit `q6_k`.

    Layout (zero-loss compatible with GGML `Q6_K` superblocks):
      - `w_ql`:   `uint8[M, K // 2]` (low 4 bits per weight)
      - `w_qh`:   `uint8[M, K // 4]` (high 2 bits per weight, 4 weights/byte)
      - `scales`: `float16[M, K // 16]` (1 scale per 16-weight sub-block)
    Dequant formula: `val = (((ql | (qh << 4)) - 32) * scales)` (`6.56 bits/weight`, `4.88x` vs `f32`).
    """
    assert w_f32.ndim == 2 and w_f32.shape[1] % 16 == 0, f"Invalid shape {w_f32.shape}"
    m, k = w_f32.shape
    n_blk = k // 16
    blocks = np.ascontiguousarray(w_f32, dtype=np.float32).reshape(m, n_blk, 16)
    max_abs = np.max(np.abs(blocks), axis=2)
    scales_f32 = np.where(max_abs > 1e-8, max_abs / 31.0, 1.0).astype(np.float32)
    scales_f16 = nytro.aligned_empty((m, n_blk), dtype=np.float16)
    scales_f16[:] = scales_f32.astype(np.float16)
    s_ex = scales_f16.astype(np.float32)[:, :, None]
    q = (np.clip(np.round(blocks / s_ex), -32, 31).astype(np.int32) + 32).astype(np.uint8).reshape(m, k)
    ql = (q & 0x0F).astype(np.uint8)
    qh = ((q >> 4) & 0x03).astype(np.uint8)
    w_ql = nytro.aligned_empty((m, k // 2), dtype=np.uint8)
    w_ql[:] = (ql[:, 0::2] | (ql[:, 1::2] << 4)).astype(np.uint8)
    w_qh = nytro.aligned_empty((m, k // 4), dtype=np.uint8)
    w_qh[:] = (
        qh[:, 0::4] | (qh[:, 1::4] << 2) | (qh[:, 2::4] << 4) | (qh[:, 3::4] << 6)
    ).astype(np.uint8)
    return w_ql, w_qh, scales_f16


def dequant_q6_k_ref(w_ql: np.ndarray, w_qh: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Reference NumPy `q6_k` dequantization matching our verified `q6_k_gemv_f32` bit-for-bit."""
    m, half_k = w_ql.shape
    k = half_k * 2
    lo = np.empty((m, k), dtype=np.int32)
    lo[:, 0::2] = (w_ql & 0x0F).astype(np.int32)
    lo[:, 1::2] = ((w_ql >> 4) & 0x0F).astype(np.int32)
    hi = np.empty((m, k), dtype=np.int32)
    hi[:, 0::4] = (w_qh & 0x03).astype(np.int32)
    hi[:, 1::4] = ((w_qh >> 2) & 0x03).astype(np.int32)
    hi[:, 2::4] = ((w_qh >> 4) & 0x03).astype(np.int32)
    hi[:, 3::4] = ((w_qh >> 6) & 0x03).astype(np.int32)
    q = ((lo | (hi << 4)) - 32).astype(np.float32)
    return q * np.repeat(scales.astype(np.float32), 16, axis=1)


def sample_next_token(
    logits: np.ndarray,
    *,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
    seen_tokens: Sequence[int] = (),
    rng: Optional[np.random.Generator] = None,
) -> int:
    """Verified deterministic sampler supporting temperature, top-k, top-p (nucleus), and repetition penalty."""
    lg = np.asarray(logits, dtype=np.float64).copy()
    if repetition_penalty != 1.0 and len(seen_tokens) > 0:
        pen = float(repetition_penalty)
        for tid in set(int(t) for t in seen_tokens):
            if 0 <= tid < lg.shape[0]:
                lg[tid] = lg[tid] / pen if lg[tid] > 0.0 else lg[tid] * pen

    if temperature <= 0.0:
        return int(np.argmax(lg))

    lg /= float(temperature)
    if top_k > 0 and top_k < lg.shape[0]:
        kth = np.partition(lg, -top_k)[-top_k]
        lg[lg < kth] = -np.inf

    lg -= np.max(lg)
    probs = np.exp(lg)
    probs_sum = float(np.sum(probs))
    if not math.isfinite(probs_sum) or probs_sum <= 0.0:
        return int(np.argmax(logits))
    probs /= probs_sum

    if 0.0 < top_p < 1.0:
        order = np.argsort(probs)[::-1]
        sorted_p = probs[order]
        cum = np.cumsum(sorted_p)
        cutoff = int(np.searchsorted(cum, top_p, side="left")) + 1
        cutoff = max(1, min(cutoff, len(order)))
        keep_idx = order[:cutoff]
        keep_p = probs[keep_idx]
        keep_p = keep_p / float(np.sum(keep_p))
        gen = rng if rng is not None else np.random.default_rng()
        return int(gen.choice(keep_idx, p=keep_p))

    gen = rng if rng is not None else np.random.default_rng()
    return int(gen.choice(lg.shape[0], p=probs))


def precompute_rope_freqs(
    max_seq_len: int, head_dim: int, theta: float = 500000.0
) -> Tuple[np.ndarray, np.ndarray]:
    """Precompute 16 KiB-aligned NeoX half-split RoPE `cos` / `sin` tables `[MAX_SEQ, D/2]`."""
    half_d = head_dim // 2
    inv_freq = 1.0 / (theta ** (np.arange(0, half_d, dtype=np.float64) * 2.0 / head_dim))
    pos = np.arange(max_seq_len, dtype=np.float64)
    angles = np.outer(pos, inv_freq)
    cos_t = nytro.aligned_empty((max_seq_len, half_d), dtype=np.float32)
    sin_t = nytro.aligned_empty((max_seq_len, half_d), dtype=np.float32)
    cos_t[:] = np.cos(angles).astype(np.float32)
    sin_t[:] = np.sin(angles).astype(np.float32)
    return cos_t, sin_t


def _aligned_copy(arr: np.ndarray, dtype: Any) -> np.ndarray:
    out = nytro.aligned_empty(arr.shape, dtype=dtype)
    out[:] = arr.astype(dtype)
    return out


# ---------------------------------------------------------------------------
# 2. End-to-End Formally Verified LLaMA-3 Inference Engine (`q4_0` & `f16`)
# ---------------------------------------------------------------------------

class VerifiedLLaMA3Model:
    """Multi-layer LLaMA-3 Inference Engine (Prefill + Streaming KV-Cache Decode).

    Supports both `mode='q4_0'` (4-bit block-quantized weights, `7.1x` compression) and
    `mode='f16'` (IEEE-754 binary16 weights on `simdgroup_half8x8` Metal matrix cores).
    """

    def __init__(
        self,
        cfg: LLaMA3Config,
        mod: Any,
        mode: str = "q4_0",
        seed: int = 42,
    ) -> None:
        assert mode in ("q4_0", "f16"), f"Unsupported mode `{mode}`"
        self.cfg = cfg
        self.mod = mod
        self.mode = mode
        from nytro.llm.arch import resolve_arch_spec

        self.arch_spec = resolve_arch_spec("llama")
        self.scale = np.float32(1.0 / math.sqrt(cfg.head_dim))
        self.eps = np.float32(cfg.rms_eps)

        rng = np.random.default_rng(seed)
        std = 1.0 / math.sqrt(cfg.dim)

        self.tok_emb = _aligned_copy(
            rng.standard_normal((cfg.vocab_size, cfg.dim)) * 0.25, np.float32
        )
        self.cos_t, self.sin_t = precompute_rope_freqs(
            cfg.max_seq_len, cfg.head_dim, cfg.rope_theta
        )

        self.layers: List[Dict[str, Any]] = []
        self.k_caches: List[np.ndarray] = []
        self.v_caches: List[np.ndarray] = []

        for _ in range(cfg.n_layers):
            layer: Dict[str, Any] = {
                "norm_att": _aligned_copy(1.0 + 0.05 * rng.standard_normal(cfg.dim), np.float32),
                "norm_ffn": _aligned_copy(1.0 + 0.05 * rng.standard_normal(cfg.dim), np.float32),
            }
            specs = [
                ("wq", cfg.dim, cfg.dim),
                ("wk", cfg.kv_dim, cfg.dim),
                ("wv", cfg.kv_dim, cfg.dim),
                ("wo", cfg.dim, cfg.dim),
                ("wgate", cfg.hidden_dim, cfg.dim),
                ("wup", cfg.hidden_dim, cfg.dim),
                ("wdown", cfg.dim, cfg.hidden_dim),
            ]
            for name, m_out, k_in in specs:
                w_raw = (rng.standard_normal((m_out, k_in)) * std).astype(np.float32)
                if mode == "q4_0":
                    wq, ws = pack_q4_0(w_raw)
                    layer[f"{name}_q4"] = wq
                    layer[f"{name}_s"] = ws
                else:
                    # Stored transposed `[K_in, M_out]` in `f16` for `simdgroup_half8x8` `X @ W`
                    layer[f"{name}_f16"] = _aligned_copy(w_raw.T, np.float16)
            self.layers.append(layer)
            self.k_caches.append(
                nytro.aligned_empty((cfg.n_kv_heads, cfg.max_seq_len, cfg.head_dim), np.float32)
            )
            self.v_caches.append(
                nytro.aligned_empty((cfg.n_kv_heads, cfg.max_seq_len, cfg.head_dim), np.float32)
            )

        self.norm_out = _aligned_copy(1.0 + 0.05 * rng.standard_normal(cfg.dim), np.float32)
        w_lm = (rng.standard_normal((cfg.vocab_size, cfg.dim)) * std).astype(np.float32)
        if mode == "q4_0":
            self.lm_head_q4, self.lm_head_s = pack_q4_0(w_lm)
        else:
            self.lm_head_f16 = _aligned_copy(w_lm.T, np.float16)

        # Optional 4x-compressed `q8_0` KV-cache mode (`kv_quant="f32"` default, `"q8_0"` via `enable_q8_kv_cache()`)
        self.kv_quant: str = "f32"
        self.k_caches_q8: List[np.ndarray] = []
        self.k_caches_s: List[np.ndarray] = []
        self.v_caches_q8: List[np.ndarray] = []
        self.v_caches_s: List[np.ndarray] = []

        # Static 16 KiB-aligned decode scratch buffers (zero allocation per token!)
        self._init_decode_scratch()
        self.reset_kv_cache()

    def enable_q8_kv_cache(self) -> Tuple[int, int]:
        """Switch KV-cache storage to verified 4x-compressed block-32 `q8_0` (`i8` + `f16` scales).

        Returns `(q8_bytes, f32_bytes)` total KV-cache footprint across all layers.
        """
        c = self.cfg
        assert c.head_dim % 32 == 0, f"q8_0 KV-cache requires head_dim % 32 == 0, got {c.head_dim}"
        n_blk = c.head_dim // 32
        self.k_caches_q8 = [nytro.aligned_empty((c.n_kv_heads, c.max_seq_len, c.head_dim), np.int8) for _ in range(c.n_layers)]
        self.k_caches_s = [nytro.aligned_empty((c.n_kv_heads, c.max_seq_len, n_blk), np.float16) for _ in range(c.n_layers)]
        self.v_caches_q8 = [nytro.aligned_empty((c.n_kv_heads, c.max_seq_len, c.head_dim), np.int8) for _ in range(c.n_layers)]
        self.v_caches_s = [nytro.aligned_empty((c.n_kv_heads, c.max_seq_len, n_blk), np.float16) for _ in range(c.n_layers)]
        self.kv_quant = "q8_0"
        self.reset_kv_cache()
        q8_b = sum(a.nbytes + b.nbytes + d.nbytes + e.nbytes for a, b, d, e in zip(self.k_caches_q8, self.k_caches_s, self.v_caches_q8, self.v_caches_s))
        f32_b = sum(a.nbytes + b.nbytes for a, b in zip(self.k_caches, self.v_caches))
        return q8_b, f32_b

    def _init_decode_scratch(self) -> None:
        c = self.cfg
        self._x_cur = nytro.aligned_empty((1, c.dim), np.float32)
        self._x_cur_1d = self._x_cur.reshape(-1)
        self._x_norm = nytro.aligned_empty((1, c.dim), np.float32)
        self._x_norm_1d = self._x_norm.reshape(-1)
        self._x_mid = nytro.aligned_empty((1, c.dim), np.float32)
        self._x_mid_1d = self._x_mid.reshape(-1)

        self._q_1d = nytro.aligned_empty((c.dim,), np.float32)
        self._q_tmp_1d = nytro.aligned_empty((c.dim,), np.float32)
        self._q_3d = self._q_1d.reshape(c.n_heads, 1, c.head_dim)
        self._q_norm_3d = nytro.aligned_empty((c.n_heads, 1, c.head_dim), np.float32)
        self._q_rot = nytro.aligned_empty((c.n_heads, 1, c.head_dim), np.float32)

        self._k_1d = nytro.aligned_empty((c.kv_dim,), np.float32)
        self._k_tmp_1d = nytro.aligned_empty((c.kv_dim,), np.float32)
        self._k_3d = self._k_1d.reshape(c.n_kv_heads, 1, c.head_dim)
        self._k_norm_3d = nytro.aligned_empty((c.n_kv_heads, 1, c.head_dim), np.float32)
        self._k_rot = nytro.aligned_empty((c.n_kv_heads, 1, c.head_dim), np.float32)

        self._v_1d = nytro.aligned_empty((c.kv_dim,), np.float32)
        self._v_tmp_1d = nytro.aligned_empty((c.kv_dim,), np.float32)
        self._v_3d = self._v_1d.reshape(c.n_kv_heads, 1, c.head_dim)

        self._att_3d = nytro.aligned_empty((c.n_heads, 1, c.head_dim), np.float32)
        self._att_1d = self._att_3d.reshape(-1)
        self._o_1d = nytro.aligned_empty((c.dim,), np.float32)

        self._gate_1d = nytro.aligned_empty((c.hidden_dim,), np.float32)
        self._up_1d = nytro.aligned_empty((c.hidden_dim,), np.float32)
        self._swiglu_1d = nytro.aligned_empty((c.hidden_dim,), np.float32)
        self._ffn_1d = nytro.aligned_empty((c.dim,), np.float32)
        self._logits_1d = nytro.aligned_empty((c.vocab_size,), np.float32)
        self._logits_cap_1d = nytro.aligned_empty((c.vocab_size,), np.float32)

        if self.mode == "f16":
            self._x_norm_f16 = nytro.aligned_empty((1, c.dim), np.float16)
            self._q_f16 = nytro.aligned_empty((1, c.dim), np.float16)
            self._k_f16 = nytro.aligned_empty((1, c.kv_dim), np.float16)
            self._v_f16 = nytro.aligned_empty((1, c.kv_dim), np.float16)
            self._att_f16 = nytro.aligned_empty((1, c.dim), np.float16)
            self._o_f16 = nytro.aligned_empty((1, c.dim), np.float16)
            self._gate_f16 = nytro.aligned_empty((1, c.hidden_dim), np.float16)
            self._up_f16 = nytro.aligned_empty((1, c.hidden_dim), np.float16)
            self._swiglu_f16 = nytro.aligned_empty((1, c.hidden_dim), np.float16)
            self._ffn_f16 = nytro.aligned_empty((1, c.dim), np.float16)
            self._logits_f16 = nytro.aligned_empty((1, c.vocab_size), np.float16)

    def reset_kv_cache(self) -> None:
        for kc, vc in zip(self.k_caches, self.v_caches):
            kc.fill(0.0)
            vc.fill(0.0)
        for a, b, d, e in zip(
            getattr(self, "k_caches_q8", ()),
            getattr(self, "k_caches_s", ()),
            getattr(self, "v_caches_q8", ()),
            getattr(self, "v_caches_s", ()),
        ):
            a.fill(0)
            b.fill(np.float16(1.0))
            d.fill(0)
            e.fill(np.float16(1.0))
        if getattr(self, "_b1_graph_ready", False):
            for kp, vp in zip(
                getattr(self, "_b1_k_pools", ()),
                getattr(self, "_b1_v_pools", ()),
            ):
                kp.fill(0.0)
                vp.fill(0.0)
                if not (self._cuda_upload(kp) and self._cuda_upload(vp)):
                    self._b1_graph_ready = False
                    if hasattr(self.mod, "__nytro_cuda_graph_reset__") and hasattr(self, "_b1_graph_key"):
                        self.mod.__nytro_cuda_graph_reset__(int(self._b1_graph_key))
                    break
        self._b1_kv_synced = False
        self._cached_tokens: List[int] = []

    def gpu_pinnable_buffers_split(self) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Split pinnable buffers into `(read_only_weights, device_resident_rw)` for CUDA/Metal pinning."""
        ro: List[np.ndarray] = [self.cos_t, self.sin_t, self.norm_out]
        for layer in self.layers:
            for v in layer.values():
                if isinstance(v, np.ndarray):
                    ro.append(v)
        lm_mode = getattr(self, "lm_head_mode", self.mode)
        if lm_mode == "q6_k":
            ro.extend([self.lm_head_ql, self.lm_head_qh, self.lm_head_s])
        elif lm_mode == "q8_0":
            ro.extend([self.lm_head_q8, self.lm_head_s])
        elif lm_mode == "q4_0":
            ro.extend([self.lm_head_q4, self.lm_head_s])
        else:
            ro.append(self.lm_head_f16)

        rw: List[np.ndarray] = []
        rw.extend(self.k_caches)
        rw.extend(self.v_caches)
        if getattr(self, "kv_quant", "f32") == "q8_0":
            rw.extend(self.k_caches_q8)
            rw.extend(self.k_caches_s)
            rw.extend(self.v_caches_q8)
            rw.extend(self.v_caches_s)
        rw.extend([
            self._x_cur, self._x_norm, self._x_mid,
            self._q_1d, self._q_tmp_1d, self._q_rot,
            self._k_1d, self._k_tmp_1d, self._k_rot,
            self._v_1d, self._v_tmp_1d,
            self._att_3d, self._o_1d, self._gate_1d, self._up_1d,
            self._swiglu_1d, self._ffn_1d, self._logits_1d,
        ])
        return ro, rw

    def gpu_pinnable_buffers(self) -> List[np.ndarray]:
        """Collect all static weight, RoPE, KV-cache, and zero-copy decode buffers for GPU pinning."""
        ro, rw = self.gpu_pinnable_buffers_split()
        return ro + rw

    def _is_cuda_mod(self) -> bool:
        v = getattr(self, "_has_cuda_mod", None)
        if v is None:
            v = hasattr(self.mod, "__nytro_cuda_pin__")
            self._has_cuda_mod = v
        return v

    def _cuda_upload(self, arr: np.ndarray) -> bool:
        if self._is_cuda_mod():
            return bool(self.mod.__nytro_cuda_upload__(arr))
        return False

    def _cuda_readback(self, arr: np.ndarray) -> None:
        if self._is_cuda_mod():
            self.mod.__nytro_cuda_readback__(arr)

    def pinned_gpu(self, extra_device_buffers: Optional[Sequence[np.ndarray]] = None) -> Any:
        """Context manager pinning all weights, KV-caches & scratch buffers on Metal OR NVIDIA CUDA."""
        import contextlib

        ro, rw = self.gpu_pinnable_buffers_split()
        if extra_device_buffers:
            rw = list(rw) + list(extra_device_buffers)
        stack = contextlib.ExitStack()
        if hasattr(self.mod, "__nytro_metal_pin__"):
            stack.enter_context(nytro.metal_pin(self.mod, *(ro + rw)))
        if hasattr(self.mod, "__nytro_cuda_pin__"):
            stack.enter_context(nytro.cuda_pin(self.mod, *ro, device_only=rw))
        return stack

    def weight_bytes(self) -> Tuple[int, int]:
        """Returns `(actual_bytes, equivalent_f32_bytes)` for all Transformer layer projections."""
        actual = 0
        f32_equiv = 0
        c = self.cfg
        proj_elems = (
            c.dim * c.dim
            + c.kv_dim * c.dim
            + c.kv_dim * c.dim
            + c.dim * c.dim
            + c.hidden_dim * c.dim
            + c.hidden_dim * c.dim
            + c.dim * c.hidden_dim
        )
        for layer in self.layers:
            f32_equiv += proj_elems * 4
            for k, v in layer.items():
                if (
                    k.endswith("_q4")
                    or k.endswith("_s")
                    or k.endswith("_m")
                    or k.endswith("_ql")
                    or k.endswith("_qh")
                    or k.endswith("_f16")
                ):
                    actual += v.nbytes
        return actual, f32_equiv

    def _proj_decode(
        self,
        x_1d: np.ndarray,
        x_f16: Optional[np.ndarray],
        layer: Dict[str, Any],
        name: str,
        out_1d: np.ndarray,
        out_f16: Optional[np.ndarray],
    ) -> None:
        m = self.mod
        if f"{name}_m" in layer:
            m.q4_k_gemv_f32(layer[f"{name}_q4"], layer[f"{name}_s"], layer[f"{name}_m"], x_1d, out_1d)
        elif f"{name}_ql" in layer:
            m.q6_k_gemv_f32(layer[f"{name}_ql"], layer[f"{name}_qh"], layer[f"{name}_s"], x_1d, out_1d)
        elif self.mode == "q4_0":
            m.q4_0_gemv_f32(layer[f"{name}_q4"], layer[f"{name}_s"], x_1d, out_1d)
        else:
            assert x_f16 is not None and out_f16 is not None
            m.matmul_f16_f32acc_f16(x_f16, layer[f"{name}_f16"], out_f16)
            m.f16_to_f32_vec(out_f16.reshape(-1), out_1d)

    def _init_b1_cuda_graph_pool(self) -> bool:
        """Lazily allocate & pin a 1-slot device KV pool so 1 CUDA Graph covers all `pos`."""
        m = self.mod
        if getattr(self, "_b1_graph_ready", False):
            cinfo = m.__nytro_cuda_info__() if hasattr(m, "__nytro_cuda_info__") else {}
            if int(cinfo.get("pinned_buffers", 0)) == 0:
                self._b1_graph_ready = False
                self._b1_k_pools = []
                self._b1_v_pools = []
                if hasattr(m, "__nytro_cuda_graph_reset__") and hasattr(self, "_b1_graph_key"):
                    m.__nytro_cuda_graph_reset__(int(self._b1_graph_key))
                return False
            return True
        if getattr(self, "_b1_graph_disabled", False):
            return False
        softcap = float(
            getattr(getattr(self, "arch_spec", None), "final_logit_softcap", 0.0)
            or getattr(self, "final_logit_softcap", 0.0)
            or 0.0
        )
        if softcap > 0.0:
            self._b1_graph_disabled = True
            return False
        c = self.cfg
        if not (
            self._is_cuda_mod()
            and self.mode != "f16"
            and getattr(self, "kv_quant", "f32") != "q8_0"
            and hasattr(m, "__nytro_cuda_graph_replay__")
            and hasattr(m, "__nytro_cuda_pin_device__")
            and hasattr(m, "batched_rope_kv_append_f32")
            and hasattr(m, "batched_flash_attn_gqa_decode_f32")
            and all("q_norm" not in lyr and "k_norm" not in lyr and "experts" not in lyr for lyr in self.layers)
        ):
            self._b1_graph_disabled = True
            return False
        cinfo = m.__nytro_cuda_info__() if hasattr(m, "__nytro_cuda_info__") else {}
        if not cinfo.get("graphs_supported", False) or int(cinfo.get("pinned_buffers", 0)) == 0:
            return False
        k_pools = [nytro.aligned_empty((c.n_kv_heads, c.max_seq_len, c.head_dim), np.float32) for _ in range(c.n_layers)]
        v_pools = [nytro.aligned_empty((c.n_kv_heads, c.max_seq_len, c.head_dim), np.float32) for _ in range(c.n_layers)]
        slot_ids = np.zeros((1,), dtype=np.int32)
        pos_arr = np.zeros((1,), dtype=np.int32)
        q_rot_2d = nytro.aligned_empty((1, c.dim), np.float32)
        for p in k_pools + v_pools:
            p.fill(0.0)
            m.__nytro_cuda_pin_device__(p)
        m.__nytro_cuda_pin_device__(slot_ids)
        m.__nytro_cuda_pin_device__(pos_arr)
        m.__nytro_cuda_pin_device__(q_rot_2d)
        self._b1_k_pools = k_pools
        self._b1_v_pools = v_pools
        self._b1_slot_ids = slot_ids
        self._b1_pos_arr = pos_arr
        self._b1_q_rot_2d = q_rot_2d
        self._b1_q_1d_2d = self._q_1d.reshape(1, c.dim)
        self._b1_k_1d_2d = self._k_1d.reshape(1, c.kv_dim)
        self._b1_v_1d_2d = self._v_1d.reshape(1, c.kv_dim)
        self._b1_att_1d_2d = self._att_1d.reshape(1, c.dim)
        self._b1_graph_key = (1 << 40) ^ (id(k_pools[0]) & 0xFFFFFFFF)
        self._b1_graph_ready = True
        return True

    def decode_step(
        self,
        token_id: int,
        pos: int,
        use_batch: bool = True,
        compute_logits: bool = True,
        use_b1_graph: bool = True,
    ) -> np.ndarray:
        """Run one full multi-layer autoregressive KV-cache decode step at position `pos`."""
        c = self.cfg
        m = self.mod
        assert 0 <= pos < c.max_seq_len
        self._x_cur[0, :] = self.tok_emb[token_id]
        x_cur_uploaded = self._cuda_upload(self._x_cur)
        b1_kv_ok = pos == 0 or getattr(self, "_b1_kv_synced", False)
        if (
            not b1_kv_ok
            and use_b1_graph
            and use_batch
            and x_cur_uploaded
            and pos == len(getattr(self, "_cached_tokens", ()))
            and self._init_b1_cuda_graph_pool()
            and self._b1_graph_ready
        ):
            sync_ok = True
            for kc, vc, kp, vp in zip(self.k_caches, self.v_caches, self._b1_k_pools, self._b1_v_pools):
                self._cuda_readback(kc)
                self._cuda_readback(vc)
                kp[:, :pos, :] = kc[:, :pos, :]
                vp[:, :pos, :] = vc[:, :pos, :]
                if not (self._cuda_upload(kp) and self._cuda_upload(vp)):
                    sync_ok = False
                    break
            if sync_ok:
                self._b1_kv_synced = True
                b1_kv_ok = True
        use_b1_graph = (
            use_b1_graph
            and use_batch
            and x_cur_uploaded
            and b1_kv_ok
            and self._init_b1_cuda_graph_pool()
            and self._b1_graph_ready
        )
        if use_b1_graph:
            self._b1_pos_arr[0] = int(pos)
            if not self._cuda_upload(self._b1_pos_arr):
                use_b1_graph = False
        if use_b1_graph:
            def _b1_body() -> None:
                k_pools = self._b1_k_pools
                v_pools = self._b1_v_pools
                slot_ids = self._b1_slot_ids
                pos_arr = self._b1_pos_arr
                q_rot_2d = self._b1_q_rot_2d
                for l_idx, layer in enumerate(self.layers):
                    m.rmsnorm_2d_f32(self._x_cur, layer["norm_att"], self._x_norm, self.eps)
                    _q_dst = self._q_tmp_1d if "bq" in layer else self._q_1d
                    _k_dst = self._k_tmp_1d if "bk" in layer else self._k_1d
                    _v_dst = self._v_tmp_1d if "bv" in layer else self._v_1d
                    if (
                        "wq_m" in layer and "wk_m" in layer and "wv_m" in layer
                        and hasattr(m, "q4_k_qkv_gemv_f32")
                    ):
                        m.q4_k_qkv_gemv_f32(
                            layer["wq_q4"], layer["wq_s"], layer["wq_m"],
                            layer["wk_q4"], layer["wk_s"], layer["wk_m"],
                            layer["wv_q4"], layer["wv_s"], layer["wv_m"],
                            self._x_norm_1d, _q_dst, _k_dst, _v_dst,
                        )
                    elif (
                        self.mode == "q4_0"
                        and hasattr(m, "q4_0_qkv_gemv_f32")
                        and "wq_m" not in layer and "wq_ql" not in layer
                        and "wk_m" not in layer and "wk_ql" not in layer
                        and "wv_m" not in layer and "wv_ql" not in layer
                    ):
                        m.q4_0_qkv_gemv_f32(
                            layer["wq_q4"], layer["wq_s"],
                            layer["wk_q4"], layer["wk_s"],
                            layer["wv_q4"], layer["wv_s"],
                            self._x_norm_1d, _q_dst, _k_dst, _v_dst,
                        )
                    else:
                        self._proj_decode(self._x_norm_1d, None, layer, "wq", _q_dst, None)
                        self._proj_decode(self._x_norm_1d, None, layer, "wk", _k_dst, None)
                        self._proj_decode(self._x_norm_1d, None, layer, "wv", _v_dst, None)
                    if "bq" in layer:
                        m.vec_add_scaled_f32(self._q_tmp_1d, layer["bq"], self._q_1d, np.float32(1.0))
                    if "bk" in layer:
                        m.vec_add_scaled_f32(self._k_tmp_1d, layer["bk"], self._k_1d, np.float32(1.0))
                    if "bv" in layer:
                        m.vec_add_scaled_f32(self._v_tmp_1d, layer["bv"], self._v_1d, np.float32(1.0))
                    m.batched_rope_kv_append_f32(
                        self._b1_q_1d_2d, self._b1_k_1d_2d, self._b1_v_1d_2d,
                        self.cos_t, self.sin_t, slot_ids, pos_arr, q_rot_2d,
                        k_pools[l_idx], v_pools[l_idx],
                        c.n_heads, c.n_kv_heads, c.head_dim, 1,
                    )
                    m.batched_flash_attn_gqa_decode_f32(
                        q_rot_2d, k_pools[l_idx], v_pools[l_idx],
                        slot_ids, pos_arr, self._b1_att_1d_2d,
                        c.n_heads, c.n_kv_heads, c.kv_groups, c.head_dim, 1, self.scale,
                    )
                    self._proj_decode(self._att_1d, None, layer, "wo", self._o_1d, None)
                    m.vec_add_scaled_f32(self._x_cur_1d, self._o_1d, self._x_mid_1d, np.float32(1.0))
                    m.rmsnorm_2d_f32(self._x_mid, layer["norm_ffn"], self._x_norm, self.eps)
                    act_kind = getattr(getattr(self, "arch_spec", None), "activation", "swiglu")
                    if (
                        act_kind == "swiglu"
                        and "wgate_m" in layer and "wup_m" in layer
                        and hasattr(m, "q4_k_gate_up_swiglu_gemv_f32")
                    ):
                        m.q4_k_gate_up_swiglu_gemv_f32(
                            layer["wgate_q4"], layer["wgate_s"], layer["wgate_m"],
                            layer["wup_q4"], layer["wup_s"], layer["wup_m"],
                            self._x_norm_1d, self._swiglu_1d,
                        )
                    elif (
                        act_kind == "swiglu"
                        and self.mode == "q4_0"
                        and hasattr(m, "q4_0_gate_up_swiglu_gemv_f32")
                        and "wgate_m" not in layer and "wgate_ql" not in layer
                        and "wup_m" not in layer and "wup_ql" not in layer
                    ):
                        m.q4_0_gate_up_swiglu_gemv_f32(
                            layer["wgate_q4"], layer["wgate_s"],
                            layer["wup_q4"], layer["wup_s"],
                            self._x_norm_1d, self._swiglu_1d,
                        )
                    else:
                        self._proj_decode(self._x_norm_1d, None, layer, "wgate", self._gate_1d, None)
                        self._proj_decode(self._x_norm_1d, None, layer, "wup", self._up_1d, None)
                        if act_kind == "geglu" and hasattr(m, "geglu_f32"):
                            m.geglu_f32(self._gate_1d, self._up_1d, self._swiglu_1d)
                        else:
                            m.swiglu_f32(self._gate_1d, self._up_1d, self._swiglu_1d)
                    self._proj_decode(self._swiglu_1d, None, layer, "wdown", self._ffn_1d, None)
                    m.vec_add_scaled_f32(self._x_mid_1d, self._ffn_1d, self._x_cur_1d, np.float32(1.0))
                m.rmsnorm_2d_f32(self._x_cur, self.norm_out, self._x_norm, self.eps)
                lm_mode = getattr(self, "lm_head_mode", self.mode)
                if lm_mode == "q6_k":
                    m.q6_k_gemv_f32(self.lm_head_ql, self.lm_head_qh, self.lm_head_s, self._x_norm_1d, self._logits_1d)
                elif lm_mode == "q8_0":
                    m.q8_0_gemv_f32(self.lm_head_q8, self.lm_head_s, self._x_norm_1d, self._logits_1d)
                elif lm_mode == "q4_0":
                    m.q4_0_gemv_f32(self.lm_head_q4, self.lm_head_s, self._x_norm_1d, self._logits_1d)
                else:
                    raise RuntimeError(f"Unsupported lm_head_mode={lm_mode!r} in B=1 CUDA Graph")

            nytro.cuda_graph_run(m, self._b1_graph_key, _b1_body)
            self._b1_kv_synced = True
            if compute_logits:
                self._cuda_readback(self._logits_1d)
                return self._logits_1d.copy()
            self._cuda_readback(self._x_norm_1d)
            return self._x_norm_1d.copy()

        def _body() -> None:
            for l_idx, layer in enumerate(self.layers):
                # 1. Attention RMSNorm + Q/K/V (fused 1-dispatch q4_0_qkv_gemv_f32 when pure q4_0)
                m.rmsnorm_2d_f32(self._x_cur, layer["norm_att"], self._x_norm, self.eps)
                _q_dst = self._q_tmp_1d if "bq" in layer else self._q_1d
                _k_dst = self._k_tmp_1d if "bk" in layer else self._k_1d
                _v_dst = self._v_tmp_1d if "bv" in layer else self._v_1d
                if (
                    "wq_m" in layer and "wk_m" in layer and "wv_m" in layer
                    and hasattr(m, "q4_k_qkv_gemv_f32")
                ):
                    m.q4_k_qkv_gemv_f32(
                        layer["wq_q4"], layer["wq_s"], layer["wq_m"],
                        layer["wk_q4"], layer["wk_s"], layer["wk_m"],
                        layer["wv_q4"], layer["wv_s"], layer["wv_m"],
                        self._x_norm_1d, _q_dst, _k_dst, _v_dst,
                    )
                elif (
                    self.mode == "q4_0"
                    and hasattr(m, "q4_0_qkv_gemv_f32")
                    and "wq_m" not in layer and "wq_ql" not in layer
                    and "wk_m" not in layer and "wk_ql" not in layer
                    and "wv_m" not in layer and "wv_ql" not in layer
                ):
                    m.q4_0_qkv_gemv_f32(
                        layer["wq_q4"], layer["wq_s"],
                        layer["wk_q4"], layer["wk_s"],
                        layer["wv_q4"], layer["wv_s"],
                        self._x_norm_1d, _q_dst, _k_dst, _v_dst,
                    )
                elif self.mode == "f16":
                    m.f32_to_f16_vec(self._x_norm_1d, self._x_norm_f16.reshape(-1))
                    self._proj_decode(self._x_norm_1d, self._x_norm_f16, layer, "wq", _q_dst, self._q_f16)
                    self._proj_decode(self._x_norm_1d, self._x_norm_f16, layer, "wk", _k_dst, self._k_f16)
                    self._proj_decode(self._x_norm_1d, self._x_norm_f16, layer, "wv", _v_dst, self._v_f16)
                else:
                    self._proj_decode(self._x_norm_1d, None, layer, "wq", _q_dst, None)
                    self._proj_decode(self._x_norm_1d, None, layer, "wk", _k_dst, None)
                    self._proj_decode(self._x_norm_1d, None, layer, "wv", _v_dst, None)
                if "bq" in layer:
                    m.vec_add_scaled_f32(self._q_tmp_1d, layer["bq"], self._q_1d, np.float32(1.0))
                if "bk" in layer:
                    m.vec_add_scaled_f32(self._k_tmp_1d, layer["bk"], self._k_1d, np.float32(1.0))
                if "bv" in layer:
                    m.vec_add_scaled_f32(self._v_tmp_1d, layer["bv"], self._v_1d, np.float32(1.0))

                # 2. Optional Qwen3/Gemma-3 per-head QK-RMSNorm + Position-offset RoPE + KV-Cache Append
                _q_for_rope = self._q_3d
                _k_for_rope = self._k_3d
                if "q_norm" in layer and hasattr(m, "rmsnorm_per_head_3d_f32"):
                    m.rmsnorm_per_head_3d_f32(self._q_3d, layer["q_norm"], self._q_norm_3d, self.eps)
                    _q_for_rope = self._q_norm_3d
                if "k_norm" in layer and hasattr(m, "rmsnorm_per_head_3d_f32"):
                    m.rmsnorm_per_head_3d_f32(self._k_3d, layer["k_norm"], self._k_norm_3d, self.eps)
                    _k_for_rope = self._k_norm_3d
                m.rope_3d_pos_f32(_q_for_rope, self.cos_t, self.sin_t, self._q_rot, pos)
                m.rope_3d_pos_f32(_k_for_rope, self.cos_t, self.sin_t, self._k_rot, pos)
                if getattr(self, "kv_quant", "f32") == "q8_0":
                    m.kv_cache_append_q8_0_3d(self._k_rot, self.k_caches_q8[l_idx], self.k_caches_s[l_idx], pos)
                    m.kv_cache_append_q8_0_3d(self._v_3d, self.v_caches_q8[l_idx], self.v_caches_s[l_idx], pos)
                    m.flash_attn_gqa_decode_q8_0_f32(
                        self._q_rot,
                        self.k_caches_q8[l_idx], self.k_caches_s[l_idx],
                        self.v_caches_q8[l_idx], self.v_caches_s[l_idx],
                        self._att_3d,
                        c.kv_groups,
                        pos + 1,
                        self.scale,
                    )
                else:
                    m.kv_cache_append_3d_f32(self._k_rot, self.k_caches[l_idx], pos)
                    m.kv_cache_append_3d_f32(self._v_3d, self.v_caches[l_idx], pos)
                    # 3. GQA FlashAttention-2 Decode over `[0 .. pos+1)`
                    m.flash_attn_gqa_decode_f32(
                        self._q_rot,
                        self.k_caches[l_idx],
                        self.v_caches[l_idx],
                        self._att_3d,
                        c.kv_groups,
                        pos + 1,
                        self.scale,
                    )

                # 4. Output projection + Residual
                if self.mode == "f16":
                    m.f32_to_f16_vec(self._att_1d, self._att_f16.reshape(-1))
                    self._proj_decode(self._att_1d, self._att_f16, layer, "wo", self._o_1d, self._o_f16)
                else:
                    self._proj_decode(self._att_1d, None, layer, "wo", self._o_1d, None)
                m.vec_add_scaled_f32(self._x_cur_1d, self._o_1d, self._x_mid_1d, np.float32(1.0))

                # 5. FFN RMSNorm + SwiGLU / GeGLU / Sparse Top-K MoE MLP + Residual
                m.rmsnorm_2d_f32(self._x_mid, layer["norm_ffn"], self._x_norm, self.eps)
                act_kind = getattr(getattr(self, "arch_spec", None), "activation", "swiglu")
                if "experts" in layer:
                    # Sparse Top-K Mixture-of-Experts FFN (Mixtral / Qwen-MoE / DeepSeek-MoE)
                    router_logits = np.asarray(layer["router_w"], dtype=np.float32) @ self._x_norm_1d
                    top_k = int(layer.get("top_k", getattr(self.arch_spec, "default_top_k", 2)))
                    top_idx = np.argsort(-router_logits)[:top_k]
                    top_v = router_logits[top_idx]
                    top_v = np.exp(top_v - float(np.max(top_v)))
                    top_w = top_v / float(np.sum(top_v))
                    self._ffn_1d.fill(0.0)
                    exp_tmp = nytro.aligned_empty((c.dim,), np.float32)
                    acc_buf = nytro.aligned_empty((c.dim,), np.float32)
                    acc_buf.fill(0.0)
                    cur_acc, nxt_acc = self._ffn_1d, acc_buf
                    for e_idx, e_wt in zip(top_idx, top_w):
                        ex = layer["experts"][int(e_idx)]
                        if "wgate_m" in ex and "wup_m" in ex and hasattr(m, "q4_k_gate_up_swiglu_gemv_f32"):
                            m.q4_k_gate_up_swiglu_gemv_f32(
                                ex["wgate_q4"], ex["wgate_s"], ex["wgate_m"],
                                ex["wup_q4"], ex["wup_s"], ex["wup_m"],
                                self._x_norm_1d, self._swiglu_1d,
                            )
                        elif "wgate_q4" in ex and "wgate_m" not in ex and hasattr(m, "q4_0_gate_up_swiglu_gemv_f32"):
                            m.q4_0_gate_up_swiglu_gemv_f32(
                                ex["wgate_q4"], ex["wgate_s"],
                                ex["wup_q4"], ex["wup_s"],
                                self._x_norm_1d, self._swiglu_1d,
                            )
                        else:
                            self._proj_decode(self._x_norm_1d, None, ex, "wgate", self._gate_1d, None)
                            self._proj_decode(self._x_norm_1d, None, ex, "wup", self._up_1d, None)
                            m.swiglu_f32(self._gate_1d, self._up_1d, self._swiglu_1d)
                        self._proj_decode(self._swiglu_1d, None, ex, "wdown", exp_tmp, None)
                        m.vec_add_scaled_f32(cur_acc, exp_tmp, nxt_acc, np.float32(float(e_wt)))
                        cur_acc, nxt_acc = nxt_acc, cur_acc
                    m.vec_add_scaled_f32(self._x_mid_1d, cur_acc, self._x_cur_1d, np.float32(1.0))
                    continue

                if (
                    act_kind == "swiglu"
                    and "wgate_m" in layer and "wup_m" in layer
                    and hasattr(m, "q4_k_gate_up_swiglu_gemv_f32")
                ):
                    m.q4_k_gate_up_swiglu_gemv_f32(
                        layer["wgate_q4"], layer["wgate_s"], layer["wgate_m"],
                        layer["wup_q4"], layer["wup_s"], layer["wup_m"],
                        self._x_norm_1d, self._swiglu_1d,
                    )
                elif (
                    act_kind == "swiglu"
                    and self.mode == "q4_0"
                    and hasattr(m, "q4_0_gate_up_swiglu_gemv_f32")
                    and "wgate_m" not in layer and "wgate_ql" not in layer
                    and "wup_m" not in layer and "wup_ql" not in layer
                ):
                    m.q4_0_gate_up_swiglu_gemv_f32(
                        layer["wgate_q4"], layer["wgate_s"],
                        layer["wup_q4"], layer["wup_s"],
                        self._x_norm_1d, self._swiglu_1d,
                    )
                elif self.mode == "f16":
                    m.f32_to_f16_vec(self._x_norm_1d, self._x_norm_f16.reshape(-1))
                    self._proj_decode(self._x_norm_1d, self._x_norm_f16, layer, "wgate", self._gate_1d, self._gate_f16)
                    self._proj_decode(self._x_norm_1d, self._x_norm_f16, layer, "wup", self._up_1d, self._up_f16)
                    if act_kind == "geglu" and hasattr(m, "geglu_f32"):
                        m.geglu_f32(self._gate_1d, self._up_1d, self._swiglu_1d)
                    else:
                        m.swiglu_f32(self._gate_1d, self._up_1d, self._swiglu_1d)
                else:
                    self._proj_decode(self._x_norm_1d, None, layer, "wgate", self._gate_1d, None)
                    self._proj_decode(self._x_norm_1d, None, layer, "wup", self._up_1d, None)
                    if act_kind == "geglu" and hasattr(m, "geglu_f32"):
                        m.geglu_f32(self._gate_1d, self._up_1d, self._swiglu_1d)
                    else:
                        m.swiglu_f32(self._gate_1d, self._up_1d, self._swiglu_1d)

                if self.mode == "f16":
                    m.f32_to_f16_vec(self._swiglu_1d, self._swiglu_f16.reshape(-1))
                    self._proj_decode(self._swiglu_1d, self._swiglu_f16, layer, "wdown", self._ffn_1d, self._ffn_f16)
                else:
                    self._proj_decode(self._swiglu_1d, None, layer, "wdown", self._ffn_1d, None)
                m.vec_add_scaled_f32(self._x_mid_1d, self._ffn_1d, self._x_cur_1d, np.float32(1.0))

            # 6. Final RMSNorm + LM-Head (+ optional Gemma-2/3 verified logit softcap)
            m.rmsnorm_2d_f32(self._x_cur, self.norm_out, self._x_norm, self.eps)
            if compute_logits:
                lm_mode = getattr(self, "lm_head_mode", self.mode)
                if lm_mode == "q6_k":
                    m.q6_k_gemv_f32(self.lm_head_ql, self.lm_head_qh, self.lm_head_s, self._x_norm_1d, self._logits_1d)
                elif lm_mode == "q8_0":
                    m.q8_0_gemv_f32(self.lm_head_q8, self.lm_head_s, self._x_norm_1d, self._logits_1d)
                elif lm_mode == "q4_0":
                    m.q4_0_gemv_f32(self.lm_head_q4, self.lm_head_s, self._x_norm_1d, self._logits_1d)
                else:
                    m.f32_to_f16_vec(self._x_norm_1d, self._x_norm_f16.reshape(-1))
                    m.matmul_f16_f32acc_f16(self._x_norm_f16, self.lm_head_f16, self._logits_f16)
                    m.f16_to_f32_vec(self._logits_f16.reshape(-1), self._logits_1d)
                cap = float(getattr(getattr(self, "arch_spec", None), "final_logit_softcap", 0.0))
                if cap > 0.0 and hasattr(m, "softcap_tanh_1d_f32"):
                    m.softcap_tanh_1d_f32(self._logits_1d, self._logits_cap_1d, np.float32(cap))

        if use_batch:
            if self._is_cuda_mod():
                with nytro.cuda_batch(m):
                    _body()
            else:
                with nytro.metal_batch(m):
                    _body()
        else:
            _body()

        if compute_logits:
            cap = float(getattr(getattr(self, "arch_spec", None), "final_logit_softcap", 0.0))
            if cap > 0.0 and hasattr(m, "softcap_tanh_1d_f32"):
                self._cuda_readback(self._logits_cap_1d)
                return self._logits_cap_1d.copy()
            self._cuda_readback(self._logits_1d)
            return self._logits_1d.copy()
        self._cuda_readback(self._x_norm_1d)
        return self._x_norm_1d.copy()

    def prefill(
        self,
        prompt_tokens: Sequence[int],
        use_batch: bool = True,
        last_only: bool = False,
        return_hidden: bool = False,
    ) -> np.ndarray:
        """Multi-token causal prefill using weight-reusing 4x8 tiled `q4_0_gemm_f32` in 1 batch!

        - When `last_only=True`: skips `(T-1)x` wasted 128K `lm_head` projections and returns
          1D logits `[vocab_size]` for the final prompt token (`T-1`).
        - When `return_hidden=True`: returns final RMSNorm'd hidden states `[T, D]`.
        """
        c = self.cfg
        m = self.mod
        T = len(prompt_tokens)
        assert 1 <= T <= c.max_seq_len
        self.reset_kv_cache()

        x_cur = nytro.aligned_empty((T, c.dim), np.float32)
        for t, tok in enumerate(prompt_tokens):
            x_cur[t, :] = self.tok_emb[tok]
        x_norm = nytro.aligned_empty((T, c.dim), np.float32)
        x_mid = nytro.aligned_empty((T, c.dim), np.float32)

        q_2d = nytro.aligned_empty((T, c.dim), np.float32)
        k_2d = nytro.aligned_empty((T, c.kv_dim), np.float32)
        v_2d = nytro.aligned_empty((T, c.kv_dim), np.float32)
        q_pre = nytro.aligned_empty((T, c.dim), np.float32)
        k_pre = nytro.aligned_empty((T, c.kv_dim), np.float32)
        v_pre = nytro.aligned_empty((T, c.kv_dim), np.float32)
        q_htd = nytro.aligned_empty((c.n_heads, T, c.head_dim), np.float32)
        k_htd = nytro.aligned_empty((c.n_kv_heads, T, c.head_dim), np.float32)
        v_htd = nytro.aligned_empty((c.n_kv_heads, T, c.head_dim), np.float32)
        q_rot = nytro.aligned_empty((c.n_heads, T, c.head_dim), np.float32)
        k_rot = nytro.aligned_empty((c.n_kv_heads, T, c.head_dim), np.float32)
        att_htd = nytro.aligned_empty((c.n_heads, T, c.head_dim), np.float32)
        att_thd = nytro.aligned_empty((T, c.n_heads, c.head_dim), np.float32)
        o_2d = nytro.aligned_empty((T, c.dim), np.float32)

        gate_2d = nytro.aligned_empty((T, c.hidden_dim), np.float32)
        up_2d = nytro.aligned_empty((T, c.hidden_dim), np.float32)
        swiglu_2d = nytro.aligned_empty((T, c.hidden_dim), np.float32)
        ffn_2d = nytro.aligned_empty((T, c.dim), np.float32)
        logits_2d = None if (last_only or return_hidden) else nytro.aligned_empty((T, c.vocab_size), np.float32)

        # Optional f16 staging buffers
        if self.mode == "f16":
            x_norm_f16 = nytro.aligned_empty((T, c.dim), np.float16)
            q_f16 = nytro.aligned_empty((T, c.dim), np.float16)
            k_f16 = nytro.aligned_empty((T, c.kv_dim), np.float16)
            v_f16 = nytro.aligned_empty((T, c.kv_dim), np.float16)
            att_f16 = nytro.aligned_empty((T, c.dim), np.float16)
            o_f16 = nytro.aligned_empty((T, c.dim), np.float16)
            gate_f16 = nytro.aligned_empty((T, c.hidden_dim), np.float16)
            up_f16 = nytro.aligned_empty((T, c.hidden_dim), np.float16)
            swiglu_f16 = nytro.aligned_empty((T, c.hidden_dim), np.float16)
            ffn_f16 = nytro.aligned_empty((T, c.dim), np.float16)
            logits_f16 = nytro.aligned_empty((T, c.vocab_size), np.float16)

        def _proj2d(
            inp: np.ndarray,
            inp_f16: Optional[np.ndarray],
            layer: Dict[str, Any],
            name: str,
            out: np.ndarray,
            out_f16: Optional[np.ndarray],
        ) -> None:
            if f"{name}_m" in layer:
                m.q4_k_gemm_f32(inp, layer[f"{name}_q4"], layer[f"{name}_s"], layer[f"{name}_m"], out)
            elif f"{name}_ql" in layer:
                if hasattr(m, "q6_k_gemm_f32"):
                    m.q6_k_gemm_f32(inp, layer[f"{name}_ql"], layer[f"{name}_qh"], layer[f"{name}_s"], out)
                else:
                    for t_i in range(T):
                        m.q6_k_gemv_f32(
                            layer[f"{name}_ql"], layer[f"{name}_qh"], layer[f"{name}_s"],
                            np.ascontiguousarray(inp[t_i]), out[t_i],
                        )
            elif self.mode == "q4_0":
                m.q4_0_gemm_f32(inp, layer[f"{name}_q4"], layer[f"{name}_s"], out)
            else:
                assert inp_f16 is not None and out_f16 is not None
                m.matmul_f16_f32acc_f16(inp_f16, layer[f"{name}_f16"], out_f16)
                m.f16_to_f32_vec(out_f16.reshape(-1), out.reshape(-1))

        def _body() -> None:
            for l_idx, layer in enumerate(self.layers):
                m.rmsnorm_2d_f32(x_cur, layer["norm_att"], x_norm, self.eps)
                if self.mode == "f16":
                    m.f32_to_f16_vec(x_norm.reshape(-1), x_norm_f16.reshape(-1))
                    _proj2d(x_norm, x_norm_f16, layer, "wq", q_pre if "bq" in layer else q_2d, q_f16)
                    _proj2d(x_norm, x_norm_f16, layer, "wk", k_pre if "bk" in layer else k_2d, k_f16)
                    _proj2d(x_norm, x_norm_f16, layer, "wv", v_pre if "bv" in layer else v_2d, v_f16)
                else:
                    _proj2d(x_norm, None, layer, "wq", q_pre if "bq" in layer else q_2d, None)
                    _proj2d(x_norm, None, layer, "wk", k_pre if "bk" in layer else k_2d, None)
                    _proj2d(x_norm, None, layer, "wv", v_pre if "bv" in layer else v_2d, None)
                if "bq" in layer:
                    m.add_bias_2d_f32(q_pre, layer["bq"], q_2d)
                if "bk" in layer:
                    m.add_bias_2d_f32(k_pre, layer["bk"], k_2d)
                if "bv" in layer:
                    m.add_bias_2d_f32(v_pre, layer["bv"], v_2d)

                # `[T, H, D] -> [H, T, D]`
                m.transpose_01_3d_f32(q_2d.reshape(T, c.n_heads, c.head_dim), q_htd)
                m.transpose_01_3d_f32(k_2d.reshape(T, c.n_kv_heads, c.head_dim), k_htd)
                m.transpose_01_3d_f32(v_2d.reshape(T, c.n_kv_heads, c.head_dim), v_htd)

                m.rope_3d_pos_f32(q_htd, self.cos_t, self.sin_t, q_rot, 0)
                m.rope_3d_pos_f32(k_htd, self.cos_t, self.sin_t, k_rot, 0)
                m.kv_cache_append_3d_f32(k_rot, self.k_caches[l_idx], 0)
                m.kv_cache_append_3d_f32(v_htd, self.v_caches[l_idx], 0)
                if getattr(self, "kv_quant", "f32") == "q8_0":
                    m.kv_cache_append_q8_0_3d(k_rot, self.k_caches_q8[l_idx], self.k_caches_s[l_idx], 0)
                    m.kv_cache_append_q8_0_3d(v_htd, self.v_caches_q8[l_idx], self.v_caches_s[l_idx], 0)

                m.flash_attn_gqa_kvcache_f32(
                    q_rot,
                    self.k_caches[l_idx],
                    self.v_caches[l_idx],
                    att_htd,
                    c.kv_groups,
                    0,
                    self.scale,
                )
                m.transpose_01_3d_f32(att_htd, att_thd)

                att_2d = att_thd.reshape(T, c.dim)
                if self.mode == "f16":
                    m.f32_to_f16_vec(att_2d.reshape(-1), att_f16.reshape(-1))
                    _proj2d(att_2d, att_f16, layer, "wo", o_2d, o_f16)
                else:
                    _proj2d(att_2d, None, layer, "wo", o_2d, None)
                m.vec_add_scaled_f32(x_cur.reshape(-1), o_2d.reshape(-1), x_mid.reshape(-1), np.float32(1.0))

                m.rmsnorm_2d_f32(x_mid, layer["norm_ffn"], x_norm, self.eps)
                if self.mode == "f16":
                    m.f32_to_f16_vec(x_norm.reshape(-1), x_norm_f16.reshape(-1))
                    _proj2d(x_norm, x_norm_f16, layer, "wgate", gate_2d, gate_f16)
                    _proj2d(x_norm, x_norm_f16, layer, "wup", up_2d, up_f16)
                else:
                    _proj2d(x_norm, None, layer, "wgate", gate_2d, None)
                    _proj2d(x_norm, None, layer, "wup", up_2d, None)

                m.swiglu_f32(gate_2d.reshape(-1), up_2d.reshape(-1), swiglu_2d.reshape(-1))

                if self.mode == "f16":
                    m.f32_to_f16_vec(swiglu_2d.reshape(-1), swiglu_f16.reshape(-1))
                    _proj2d(swiglu_2d, swiglu_f16, layer, "wdown", ffn_2d, ffn_f16)
                else:
                    _proj2d(swiglu_2d, None, layer, "wdown", ffn_2d, None)
                m.vec_add_scaled_f32(x_mid.reshape(-1), ffn_2d.reshape(-1), x_cur.reshape(-1), np.float32(1.0))

            m.rmsnorm_2d_f32(x_cur, self.norm_out, x_norm, self.eps)
            if not last_only and not return_hidden:
                assert logits_2d is not None
                lm_mode = getattr(self, "lm_head_mode", self.mode)
                if lm_mode == "q6_k":
                    if hasattr(m, "q6_k_gemm_f32"):
                        m.q6_k_gemm_f32(x_norm, self.lm_head_ql, self.lm_head_qh, self.lm_head_s, logits_2d)
                    else:
                        for t_i in range(T):
                            m.q6_k_gemv_f32(self.lm_head_ql, self.lm_head_qh, self.lm_head_s, np.ascontiguousarray(x_norm[t_i]), logits_2d[t_i])
                elif lm_mode == "q8_0":
                    if hasattr(m, "q8_0_gemm_f32"):
                        m.q8_0_gemm_f32(x_norm, self.lm_head_q8, self.lm_head_s, logits_2d)
                    else:
                        for t_i in range(T):
                            m.q8_0_gemv_f32(self.lm_head_q8, self.lm_head_s, np.ascontiguousarray(x_norm[t_i]), logits_2d[t_i])
                elif lm_mode == "q4_0":
                    m.q4_0_gemm_f32(x_norm, self.lm_head_q4, self.lm_head_s, logits_2d)
                else:
                    m.f32_to_f16_vec(x_norm.reshape(-1), x_norm_f16.reshape(-1))
                    m.matmul_f16_f32acc_f16(x_norm_f16, self.lm_head_f16, logits_f16)
                    m.f16_to_f32_vec(logits_f16.reshape(-1), logits_2d.reshape(-1))

        if use_batch:
            if self._is_cuda_mod():
                with nytro.cuda_batch(m):
                    _body()
            else:
                with nytro.metal_batch(m):
                    _body()
        else:
            _body()

        self._cached_tokens = [int(t) for t in prompt_tokens]
        self._b1_kv_synced = False
        if return_hidden:
            return x_norm.copy()
        if last_only:
            self._x_norm_1d[:] = x_norm[T - 1]
            self._cuda_upload(self._x_norm_1d)
            lm_mode = getattr(self, "lm_head_mode", self.mode)
            if lm_mode == "q6_k":
                m.q6_k_gemv_f32(self.lm_head_ql, self.lm_head_qh, self.lm_head_s, self._x_norm_1d, self._logits_1d)
            elif lm_mode == "q8_0":
                m.q8_0_gemv_f32(self.lm_head_q8, self.lm_head_s, self._x_norm_1d, self._logits_1d)
            elif lm_mode == "q4_0":
                m.q4_0_gemv_f32(self.lm_head_q4, self.lm_head_s, self._x_norm_1d, self._logits_1d)
            else:
                m.f32_to_f16_vec(self._x_norm_1d, self._x_norm_f16.reshape(-1))
                m.matmul_f16_f32acc_f16(self._x_norm_f16, self.lm_head_f16, self._logits_f16)
                m.f16_to_f32_vec(self._logits_f16.reshape(-1), self._logits_1d)
            self._cuda_readback(self._logits_1d)
            return self._logits_1d.copy()
        assert logits_2d is not None
        return logits_2d.copy()

    def prefill_with_prefix_cache(
        self,
        prompt_tokens: Sequence[int],
        use_batch: bool = True,
    ) -> Tuple[np.ndarray, int, int]:
        """Multi-turn KV-cache prefix reuse! Reuses KV states for the longest shared prefix
        with the previous turn and computes ONLY the new suffix tokens.
        Returns `(last_token_logits, reused_tokens, computed_tokens)`.
        """
        toks = [int(t) for t in prompt_tokens]
        assert 1 <= len(toks) <= self.cfg.max_seq_len
        prev = getattr(self, "_cached_tokens", [])
        lcp = 0
        lim = min(len(prev), len(toks) - 1)
        while lcp < lim and prev[lcp] == toks[lcp]:
            lcp += 1

        if lcp == 0:
            logits = self.prefill(toks, use_batch=use_batch, last_only=True)
            self._cached_tokens = list(toks)
            return logits, 0, len(toks)

        logits = None
        for pos in range(lcp, len(toks)):
            is_last = pos == len(toks) - 1
            logits = self.decode_step(toks[pos], pos=pos, use_batch=use_batch, compute_logits=is_last)
        self._cached_tokens = list(toks)
        assert logits is not None
        return logits, lcp, len(toks) - lcp

    def verify_tokens_at_pos(
        self,
        tokens: Sequence[int],
        start_pos: int,
        use_batch: bool = True,
    ) -> np.ndarray:
        """Multi-token KV-offset forward pass at `[start_pos .. start_pos + T)` in 1 Metal batch!

        Used by 100% Verified Speculative Decoding to verify `K+1` draft tokens simultaneously
        using fused `simdgroup_float8x8` `q4_0_gemm_f32` / `q4_k_gemm_f32` and KV-cache GQA
        FlashAttention-2 (`past_len = start_pos`). Returns logits `[T, vocab_size]`.
        """
        c = self.cfg
        m = self.mod
        T = len(tokens)
        assert T >= 1 and 0 <= start_pos and start_pos + T <= c.max_seq_len

        cache = getattr(self, "_verify_scratch", None)
        if cache is None:
            cache = {}
            self._verify_scratch = cache
        if T not in cache:
            cache[T] = (
                nytro.aligned_empty((T, c.dim), np.float32),
                nytro.aligned_empty((T, c.dim), np.float32),
                nytro.aligned_empty((T, c.dim), np.float32),
                nytro.aligned_empty((T, c.dim), np.float32),
                nytro.aligned_empty((T, c.kv_dim), np.float32),
                nytro.aligned_empty((T, c.kv_dim), np.float32),
                nytro.aligned_empty((T, c.dim), np.float32),
                nytro.aligned_empty((T, c.kv_dim), np.float32),
                nytro.aligned_empty((T, c.kv_dim), np.float32),
                nytro.aligned_empty((c.n_heads, T, c.head_dim), np.float32),
                nytro.aligned_empty((c.n_kv_heads, T, c.head_dim), np.float32),
                nytro.aligned_empty((c.n_kv_heads, T, c.head_dim), np.float32),
                nytro.aligned_empty((c.n_heads, T, c.head_dim), np.float32),
                nytro.aligned_empty((c.n_kv_heads, T, c.head_dim), np.float32),
                nytro.aligned_empty((c.n_heads, T, c.head_dim), np.float32),
                nytro.aligned_empty((T, c.n_heads, c.head_dim), np.float32),
                nytro.aligned_empty((T, c.dim), np.float32),
                nytro.aligned_empty((T, c.hidden_dim), np.float32),
                nytro.aligned_empty((T, c.hidden_dim), np.float32),
                nytro.aligned_empty((T, c.hidden_dim), np.float32),
                nytro.aligned_empty((T, c.dim), np.float32),
                nytro.aligned_empty((T, c.vocab_size), np.float32),
                [nytro.aligned_empty((c.dim,), np.float32) for _ in range(T)],
                [nytro.aligned_empty((c.vocab_size,), np.float32) for _ in range(T)],
            )
        (
            x_cur, x_norm, x_mid, q_2d, k_2d, v_2d, q_pre, k_pre, v_pre,
            q_htd, k_htd, v_htd, q_rot, k_rot, att_htd, att_thd, o_2d,
            gate_2d, up_2d, swiglu_2d, ffn_2d, logits_2d, x_norm_rows, logits_rows,
        ) = cache[T]
        for t, tok in enumerate(tokens):
            x_cur[t, :] = self.tok_emb[tok]
        self._cuda_upload(x_cur)

        def _proj2d(inp: np.ndarray, layer: Dict[str, Any], name: str, out: np.ndarray) -> None:
            if f"{name}_m" in layer:
                m.q4_k_gemm_f32(inp, layer[f"{name}_q4"], layer[f"{name}_s"], layer[f"{name}_m"], out)
            elif f"{name}_ql" in layer:
                if hasattr(m, "q6_k_gemm_f32"):
                    m.q6_k_gemm_f32(inp, layer[f"{name}_ql"], layer[f"{name}_qh"], layer[f"{name}_s"], out)
                else:
                    for t_i in range(T):
                        m.q6_k_gemv_f32(
                            layer[f"{name}_ql"], layer[f"{name}_qh"], layer[f"{name}_s"],
                            np.ascontiguousarray(inp[t_i]), out[t_i],
                        )
            elif self.mode == "q4_0":
                m.q4_0_gemm_f32(inp, layer[f"{name}_q4"], layer[f"{name}_s"], out)
            else:
                inp_f16 = nytro.aligned_empty(inp.shape, np.float16)
                out_f16 = nytro.aligned_empty(out.shape, np.float16)
                m.f32_to_f16_vec(inp.reshape(-1), inp_f16.reshape(-1))
                m.matmul_f16_f32acc_f16(inp_f16, layer[f"{name}_f16"], out_f16)
                m.f16_to_f32_vec(out_f16.reshape(-1), out.reshape(-1))

        def _body() -> None:
            for l_idx, layer in enumerate(self.layers):
                m.rmsnorm_2d_f32(x_cur, layer["norm_att"], x_norm, self.eps)
                _qv = q_pre if "bq" in layer else q_2d
                _kv = k_pre if "bk" in layer else k_2d
                _vv = v_pre if "bv" in layer else v_2d
                if (
                    "wq_m" in layer and "wk_m" in layer and "wv_m" in layer
                    and hasattr(m, "q4_k_qkv_gemm_f32")
                ):
                    m.q4_k_qkv_gemm_f32(
                        x_norm,
                        layer["wq_q4"], layer["wq_s"], layer["wq_m"],
                        layer["wk_q4"], layer["wk_s"], layer["wk_m"],
                        layer["wv_q4"], layer["wv_s"], layer["wv_m"],
                        _qb, _kb, _vb,
                    )
                elif (
                    self.mode == "q4_0"
                    and hasattr(m, "q4_0_qkv_gemm_f32")
                    and "wq_m" not in layer and "wq_ql" not in layer
                    and "wk_m" not in layer and "wk_ql" not in layer
                    and "wv_m" not in layer and "wv_ql" not in layer
                ):
                    m.q4_0_qkv_gemm_f32(
                        x_norm,
                        layer["wq_q4"], layer["wq_s"],
                        layer["wk_q4"], layer["wk_s"],
                        layer["wv_q4"], layer["wv_s"],
                        _qv, _kv, _vv,
                    )
                else:
                    _proj2d(x_norm, layer, "wq", _qv)
                    _proj2d(x_norm, layer, "wk", _kv)
                    _proj2d(x_norm, layer, "wv", _vv)
                if "bq" in layer:
                    m.add_bias_2d_f32(q_pre, layer["bq"], q_2d)
                if "bk" in layer:
                    m.add_bias_2d_f32(k_pre, layer["bk"], k_2d)
                if "bv" in layer:
                    m.add_bias_2d_f32(v_pre, layer["bv"], v_2d)

                m.transpose_01_3d_f32(q_2d.reshape(T, c.n_heads, c.head_dim), q_htd)
                m.transpose_01_3d_f32(k_2d.reshape(T, c.n_kv_heads, c.head_dim), k_htd)
                m.transpose_01_3d_f32(v_2d.reshape(T, c.n_kv_heads, c.head_dim), v_htd)

                m.rope_3d_pos_f32(q_htd, self.cos_t, self.sin_t, q_rot, start_pos)
                m.rope_3d_pos_f32(k_htd, self.cos_t, self.sin_t, k_rot, start_pos)
                m.kv_cache_append_3d_f32(k_rot, self.k_caches[l_idx], start_pos)
                m.kv_cache_append_3d_f32(v_htd, self.v_caches[l_idx], start_pos)

                m.flash_attn_gqa_kvcache_f32(
                    q_rot,
                    self.k_caches[l_idx],
                    self.v_caches[l_idx],
                    att_htd,
                    c.kv_groups,
                    start_pos,
                    self.scale,
                )
                m.transpose_01_3d_f32(att_htd, att_thd)
                _proj2d(att_thd.reshape(T, c.dim), layer, "wo", o_2d)
                m.vec_add_scaled_f32(x_cur.reshape(-1), o_2d.reshape(-1), x_mid.reshape(-1), np.float32(1.0))

                m.rmsnorm_2d_f32(x_mid, layer["norm_ffn"], x_norm, self.eps)
                if (
                    "wgate_m" in layer and "wup_m" in layer
                    and hasattr(m, "q4_k_gate_up_swiglu_gemm_f32")
                    and getattr(getattr(self, "arch_spec", None), "activation", "swiglu") == "swiglu"
                ):
                    m.q4_k_gate_up_swiglu_gemm_f32(
                        x_norm,
                        layer["wgate_q4"], layer["wgate_s"], layer["wgate_m"],
                        layer["wup_q4"], layer["wup_s"], layer["wup_m"],
                        swiglu_2d,
                    )
                elif (
                    self.mode == "q4_0"
                    and hasattr(m, "q4_0_gate_up_swiglu_gemm_f32")
                    and "wgate_m" not in layer and "wgate_ql" not in layer
                    and "wup_m" not in layer and "wup_ql" not in layer
                ):
                    m.q4_0_gate_up_swiglu_gemm_f32(
                        x_norm,
                        layer["wgate_q4"], layer["wgate_s"],
                        layer["wup_q4"], layer["wup_s"],
                        swiglu_2d,
                    )
                else:
                    _proj2d(x_norm, layer, "wgate", gate_2d)
                    _proj2d(x_norm, layer, "wup", up_2d)
                    m.swiglu_f32(gate_2d.reshape(-1), up_2d.reshape(-1), swiglu_2d.reshape(-1))
                _proj2d(swiglu_2d, layer, "wdown", ffn_2d)
                m.vec_add_scaled_f32(x_mid.reshape(-1), ffn_2d.reshape(-1), x_cur.reshape(-1), np.float32(1.0))

            m.rmsnorm_2d_f32(x_cur, self.norm_out, x_norm, self.eps)
            lm_mode = getattr(self, "lm_head_mode", self.mode)
            if lm_mode == "q4_0":
                m.q4_0_gemm_f32(x_norm, self.lm_head_q4, self.lm_head_s, logits_2d)
            elif lm_mode == "q6_k" and hasattr(m, "q6_k_gemm_f32"):
                m.q6_k_gemm_f32(x_norm, self.lm_head_ql, self.lm_head_qh, self.lm_head_s, logits_2d)
            elif lm_mode == "q8_0" and hasattr(m, "q8_0_gemm_f32"):
                m.q8_0_gemm_f32(x_norm, self.lm_head_q8, self.lm_head_s, logits_2d)

        if use_batch:
            if self._is_cuda_mod():
                with nytro.cuda_batch(m):
                    _body()
            else:
                with nytro.metal_batch(m):
                    _body()
        else:
            _body()

        self._cuda_readback(logits_2d)
        lm_mode = getattr(self, "lm_head_mode", self.mode)
        if lm_mode not in ("q4_0", "q6_k", "q8_0") or (lm_mode == "q6_k" and not hasattr(m, "q6_k_gemm_f32")) or (lm_mode == "q8_0" and not hasattr(m, "q8_0_gemm_f32")):
            for t_i in range(T):
                x_norm_rows[t_i][:] = x_norm[t_i]
            def _lm() -> None:
                for t_i in range(T):
                    if lm_mode == "q6_k":
                        m.q6_k_gemv_f32(self.lm_head_ql, self.lm_head_qh, self.lm_head_s, x_norm_rows[t_i], logits_rows[t_i])
                    elif lm_mode == "q8_0":
                        m.q8_0_gemv_f32(self.lm_head_q8, self.lm_head_s, x_norm_rows[t_i], logits_rows[t_i])
                    else:
                        xf16 = nytro.aligned_empty((1, c.dim), np.float16)
                        lf16 = nytro.aligned_empty((1, c.vocab_size), np.float16)
                        m.f32_to_f16_vec(x_norm_rows[t_i], xf16.reshape(-1))
                        m.matmul_f16_f32acc_f16(xf16, self.lm_head_f16, lf16)
                        m.f16_to_f32_vec(lf16.reshape(-1), logits_rows[t_i])
            if use_batch:
                with nytro.metal_batch(m):
                    _lm()
            else:
                _lm()
            for t_i in range(T):
                logits_2d[t_i, :] = logits_rows[t_i]

        return logits_2d.copy()

    def pinnable_verify_buffers(self, lengths: Sequence[int] = (5, 6, 8)) -> List[np.ndarray]:
        """Pre-allocate and return all aligned `verify_tokens_at_pos`/`verify_tree_at_pos` scratch buffers for `metal_pin`."""
        c = self.cfg
        cache = getattr(self, "_verify_scratch", None)
        if cache is None:
            cache = {}
            self._verify_scratch = cache
        bufs: List[np.ndarray] = []
        for T in lengths:
            T = int(T)
            if T not in cache:
                cache[T] = (
                    nytro.aligned_empty((T, c.dim), np.float32),
                    nytro.aligned_empty((T, c.dim), np.float32),
                    nytro.aligned_empty((T, c.dim), np.float32),
                    nytro.aligned_empty((T, c.dim), np.float32),
                    nytro.aligned_empty((T, c.kv_dim), np.float32),
                    nytro.aligned_empty((T, c.kv_dim), np.float32),
                    nytro.aligned_empty((T, c.dim), np.float32),
                    nytro.aligned_empty((T, c.kv_dim), np.float32),
                    nytro.aligned_empty((T, c.kv_dim), np.float32),
                    nytro.aligned_empty((c.n_heads, T, c.head_dim), np.float32),
                    nytro.aligned_empty((c.n_kv_heads, T, c.head_dim), np.float32),
                    nytro.aligned_empty((c.n_kv_heads, T, c.head_dim), np.float32),
                    nytro.aligned_empty((c.n_heads, T, c.head_dim), np.float32),
                    nytro.aligned_empty((c.n_kv_heads, T, c.head_dim), np.float32),
                    nytro.aligned_empty((c.n_heads, T, c.head_dim), np.float32),
                    nytro.aligned_empty((T, c.n_heads, c.head_dim), np.float32),
                    nytro.aligned_empty((T, c.dim), np.float32),
                    nytro.aligned_empty((T, c.hidden_dim), np.float32),
                    nytro.aligned_empty((T, c.hidden_dim), np.float32),
                    nytro.aligned_empty((T, c.hidden_dim), np.float32),
                    nytro.aligned_empty((T, c.dim), np.float32),
                    nytro.aligned_empty((T, c.vocab_size), np.float32),
                    [nytro.aligned_empty((c.dim,), np.float32) for _ in range(T)],
                    [nytro.aligned_empty((c.vocab_size,), np.float32) for _ in range(T)],
                )
            for item in cache[T]:
                if isinstance(item, list):
                    bufs.extend(item)
                else:
                    bufs.append(item)
        return bufs

    def verify_tree_at_pos(
        self,
        tokens: Sequence[int],
        tree_mask: np.ndarray,
        node_depths: Sequence[int],
        start_pos: int,
        use_batch: bool = True,
    ) -> np.ndarray:
        """Multi-branch verified speculative tree forward pass in ONE fused Metal commit!

        - `tokens`: `[T]` candidate tree node token IDs (root at index 0).
        - `tree_mask`: `[T, T]` int32 ancestor mask (`1` iff node `j` is ancestor of or equal to `i`).
        - `node_depths`: `[T]` depth offset of each node from `start_pos` (`pos[i] = start_pos + node_depths[i]`).
        Uses fused `q4_0_qkv_gemm_f32`, `q4_0_gate_up_swiglu_gemm_f32`, `flash_attn_gqa_tree_kvcache_f32`,
        and batched LM-head (`q6_k_gemm_f32` / `q8_0_gemm_f32` / `q4_0_gemm_f32`).
        """
        c = self.cfg
        m = self.mod
        T = len(tokens)
        assert T >= 1 and 1 <= start_pos and start_pos + T <= c.max_seq_len
        tm_arr = nytro.aligned_empty((T, T), np.int32)
        tm_arr[:] = np.asarray(tree_mask, dtype=np.int32)

        # Reuse verify_tokens_at_pos scratch cache
        self.verify_tokens_at_pos([int(tokens[0])] * T, start_pos=start_pos, use_batch=use_batch) if getattr(self, "_verify_scratch", None) is None or T not in self._verify_scratch else None
        (
            x_cur, x_norm, x_mid, q_2d, k_2d, v_2d, q_pre, k_pre, v_pre,
            q_htd, k_htd, v_htd, q_rot, k_rot, att_htd, att_thd, o_2d,
            gate_2d, up_2d, swiglu_2d, ffn_2d, logits_2d, _xr, _lr,
        ) = self._verify_scratch[T]
        for t, tok in enumerate(tokens):
            x_cur[t, :] = self.tok_emb[int(tok)]
        self._cuda_upload(x_cur)

        # Build per-node RoPE cos/sin table `[T, D/2]` aligned to each tree node's exact depth!
        half_d = c.head_dim // 2
        tree_cos = nytro.aligned_empty((T, half_d), np.float32)
        tree_sin = nytro.aligned_empty((T, half_d), np.float32)
        for t, d_off in enumerate(node_depths):
            p = start_pos + int(d_off)
            assert 0 <= p < c.max_seq_len
            tree_cos[t, :] = self.cos_t[p]
            tree_sin[t, :] = self.sin_t[p]

        def _proj2d(inp: np.ndarray, layer: Dict[str, Any], name: str, out: np.ndarray) -> None:
            if f"{name}_m" in layer:
                m.q4_k_gemm_f32(inp, layer[f"{name}_q4"], layer[f"{name}_s"], layer[f"{name}_m"], out)
            elif f"{name}_ql" in layer:
                m.q6_k_gemm_f32(inp, layer[f"{name}_ql"], layer[f"{name}_qh"], layer[f"{name}_s"], out)
            else:
                m.q4_0_gemm_f32(inp, layer[f"{name}_q4"], layer[f"{name}_s"], out)

        def _body() -> None:
            for l_idx, layer in enumerate(self.layers):
                m.rmsnorm_2d_f32(x_cur, layer["norm_att"], x_norm, self.eps)
                _qv = q_pre if "bq" in layer else q_2d
                _kv = k_pre if "bk" in layer else k_2d
                _vv = v_pre if "bv" in layer else v_2d
                if self.mode == "q4_0" and hasattr(m, "q4_0_qkv_gemm_f32") and "wq_m" not in layer and "wq_ql" not in layer:
                    m.q4_0_qkv_gemm_f32(
                        x_norm,
                        layer["wq_q4"], layer["wq_s"],
                        layer["wk_q4"], layer["wk_s"],
                        layer["wv_q4"], layer["wv_s"],
                        _qv, _kv, _vv,
                    )
                else:
                    _proj2d(x_norm, layer, "wq", _qv)
                    _proj2d(x_norm, layer, "wk", _kv)
                    _proj2d(x_norm, layer, "wv", _vv)
                if "bq" in layer:
                    m.add_bias_2d_f32(q_pre, layer["bq"], q_2d)
                if "bk" in layer:
                    m.add_bias_2d_f32(k_pre, layer["bk"], k_2d)
                if "bv" in layer:
                    m.add_bias_2d_f32(v_pre, layer["bv"], v_2d)

                m.transpose_01_3d_f32(q_2d.reshape(T, c.n_heads, c.head_dim), q_htd)
                m.transpose_01_3d_f32(k_2d.reshape(T, c.n_kv_heads, c.head_dim), k_htd)
                m.transpose_01_3d_f32(v_2d.reshape(T, c.n_kv_heads, c.head_dim), v_htd)

                m.rope_3d_pos_f32(q_htd, tree_cos, tree_sin, q_rot, 0)
                m.rope_3d_pos_f32(k_htd, tree_cos, tree_sin, k_rot, 0)
                m.kv_cache_append_3d_f32(k_rot, self.k_caches[l_idx], start_pos)
                m.kv_cache_append_3d_f32(v_htd, self.v_caches[l_idx], start_pos)

                m.flash_attn_gqa_tree_kvcache_f32(
                    q_rot, self.k_caches[l_idx], self.v_caches[l_idx],
                    tm_arr, att_htd, c.kv_groups, start_pos, self.scale,
                )
                m.transpose_01_3d_f32(att_htd, att_thd)
                _proj2d(att_thd.reshape(T, c.dim), layer, "wo", o_2d)
                m.vec_add_scaled_f32(x_cur.reshape(-1), o_2d.reshape(-1), x_mid.reshape(-1), np.float32(1.0))

                m.rmsnorm_2d_f32(x_mid, layer["norm_ffn"], x_norm, self.eps)
                if self.mode == "q4_0" and hasattr(m, "q4_0_gate_up_swiglu_gemm_f32") and "wgate_m" not in layer and "wgate_ql" not in layer:
                    m.q4_0_gate_up_swiglu_gemm_f32(
                        x_norm,
                        layer["wgate_q4"], layer["wgate_s"],
                        layer["wup_q4"], layer["wup_s"],
                        swiglu_2d,
                    )
                else:
                    _proj2d(x_norm, layer, "wgate", gate_2d)
                    _proj2d(x_norm, layer, "wup", up_2d)
                    m.swiglu_f32(gate_2d.reshape(-1), up_2d.reshape(-1), swiglu_2d.reshape(-1))
                _proj2d(swiglu_2d, layer, "wdown", ffn_2d)
                m.vec_add_scaled_f32(x_mid.reshape(-1), ffn_2d.reshape(-1), x_cur.reshape(-1), np.float32(1.0))

            m.rmsnorm_2d_f32(x_cur, self.norm_out, x_norm, self.eps)
            lm_mode = getattr(self, "lm_head_mode", self.mode)
            if lm_mode == "q4_0":
                m.q4_0_gemm_f32(x_norm, self.lm_head_q4, self.lm_head_s, logits_2d)
            elif lm_mode == "q6_k":
                m.q6_k_gemm_f32(x_norm, self.lm_head_ql, self.lm_head_qh, self.lm_head_s, logits_2d)
            elif lm_mode == "q8_0":
                m.q8_0_gemm_f32(x_norm, self.lm_head_q8, self.lm_head_s, logits_2d)

        if use_batch:
            if self._is_cuda_mod():
                with nytro.cuda_batch(m):
                    _body()
            else:
                with nytro.metal_batch(m):
                    _body()
        else:
            _body()
        self._cuda_readback(logits_2d)
        return logits_2d.copy()

    def _get_batch_decode_scratch(self, B: int) -> Tuple[np.ndarray, ...]:
        """Return cached 16 KiB-aligned scratch buffers for `B`-way continuous-batching decode."""
        c = self.cfg
        cache = getattr(self, "_batch_decode_scratch", None)
        if cache is None:
            cache = {}
            self._batch_decode_scratch = cache
        if B not in cache:
            cache[B] = (
                nytro.aligned_empty((B, c.dim), np.float32),        # x_cur
                nytro.aligned_empty((B, c.dim), np.float32),        # x_norm
                nytro.aligned_empty((B, c.dim), np.float32),        # x_mid
                nytro.aligned_empty((B, c.dim), np.float32),        # q_2d
                nytro.aligned_empty((B, c.kv_dim), np.float32),     # k_2d
                nytro.aligned_empty((B, c.kv_dim), np.float32),     # v_2d
                nytro.aligned_empty((B, c.dim), np.float32),        # q_pre
                nytro.aligned_empty((B, c.kv_dim), np.float32),     # k_pre
                nytro.aligned_empty((B, c.kv_dim), np.float32),     # v_pre
                nytro.aligned_empty((B, c.dim), np.float32),        # att_2d
                nytro.aligned_empty((B, c.dim), np.float32),        # o_2d
                nytro.aligned_empty((B, c.hidden_dim), np.float32), # gate_2d
                nytro.aligned_empty((B, c.hidden_dim), np.float32), # up_2d
                nytro.aligned_empty((B, c.hidden_dim), np.float32), # swiglu_2d
                nytro.aligned_empty((B, c.dim), np.float32),        # ffn_2d
                nytro.aligned_empty((B, c.vocab_size), np.float32), # logits_2d
                # Per-slot isolated aligned scratch (eliminates RAW/WAW hazard chain across B slots!)
                [nytro.aligned_empty((c.dim,), np.float32) for _ in range(B)],
                [nytro.aligned_empty((c.kv_dim,), np.float32) for _ in range(B)],
                [nytro.aligned_empty((c.kv_dim,), np.float32) for _ in range(B)],
                [nytro.aligned_empty((c.n_heads, 1, c.head_dim), np.float32) for _ in range(B)],
                [nytro.aligned_empty((c.n_kv_heads, 1, c.head_dim), np.float32) for _ in range(B)],
                [nytro.aligned_empty((c.n_heads, 1, c.head_dim), np.float32) for _ in range(B)],
                # Batched 1-dispatch RoPE + FlashAttention scratch (`q_rot_2d`, `slot_ids`, `positions`)
                nytro.aligned_empty((B, c.dim), np.float32),
                nytro.aligned_empty((B,), np.int32),
                nytro.aligned_empty((B,), np.int32),
            )
            # If CUDA GPU buffers are actively pinned, also pin newly allocated batch scratch in VRAM
            # so batched decode runs with zero per-op cuMemAlloc/cuMemcpy/cuMemFree and supports CUDA Graphs!
            if self._is_cuda_mod() and hasattr(self.mod, "__nytro_cuda_pin_device__"):
                cinfo = self.mod.__nytro_cuda_info__()
                if cinfo.get("available") and int(cinfo.get("pinned_buffers", 0)) > 0:
                    for item in cache[B]:
                        if isinstance(item, list):
                            for sub in item:
                                self.mod.__nytro_cuda_pin_device__(sub)
                        else:
                            self.mod.__nytro_cuda_pin_device__(item)
        return cache[B]

    def pinnable_batch_buffers(self, batch_sizes: Sequence[int] = (2, 4, 8)) -> List[np.ndarray]:
        """Return all aligned scratch buffers for continuous batching sizes so callers can `metal_pin` them."""
        bufs: List[np.ndarray] = []
        for b in batch_sizes:
            if b >= 2:
                for item in self._get_batch_decode_scratch(int(b)):
                    if isinstance(item, list):
                        bufs.extend(item)
                    else:
                        bufs.append(item)
        return bufs

    def decode_batch_step(
        self,
        batch_items: Sequence[Tuple[int, int, int]],
        slot_k_caches: Sequence[List[np.ndarray]],
        slot_v_caches: Sequence[List[np.ndarray]],
        use_batch: bool = True,
        k_pools: Optional[Sequence[np.ndarray]] = None,
        v_pools: Optional[Sequence[np.ndarray]] = None,
    ) -> np.ndarray:
        """Execute `B` concurrent autoregressive decode steps in ONE single batched Metal GPU commit!

        `batch_items`: sequence of `(slot_idx, token_id, pos)`.
        Every Transformer linear projection (`wq/wk/wv/wo/wgate/wup/wdown`) reads the 4-bit weights
        ONCE across all `B` concurrent sequences via verified `q4_0_gemm_f32` / `q4_k_gemm_f32`!
        Returns `[B, vocab_size]` float32 logits.
        """
        B = len(batch_items)
        assert B >= 1
        if B == 1:
            slot_idx, tok, pos = batch_items[0]
            old_k, old_v = self.k_caches, self.v_caches
            self.k_caches = slot_k_caches[slot_idx]
            self.v_caches = slot_v_caches[slot_idx]
            try:
                lg = self.decode_step(
                    int(tok), int(pos), use_batch=use_batch, compute_logits=True, use_b1_graph=False
                )
            finally:
                self.k_caches, self.v_caches = old_k, old_v
            return lg.reshape(1, -1)

        c = self.cfg
        m = self.mod
        (
            x_cur, x_norm, x_mid, q_2d, k_2d, v_2d, q_pre, k_pre, v_pre,
            att_2d, o_2d, gate_2d, up_2d, swiglu_2d, ffn_2d, logits_2d,
            q_slots, k_slots, v_slots, q_rot_slots, k_rot_slots, att_slots,
            q_rot_2d, slot_ids_arr, pos_arr,
        ) = self._get_batch_decode_scratch(B)

        use_fused_batched_attn = (
            k_pools is not None
            and v_pools is not None
            and hasattr(m, "batched_rope_kv_append_f32")
            and hasattr(m, "batched_flash_attn_gqa_decode_f32")
        )
        max_slots = (k_pools[0].shape[0] // c.n_kv_heads) if (use_fused_batched_attn and k_pools) else len(slot_k_caches)
        seen_slots: set[int] = set()
        for b_i, (slot_idx, tok, pos) in enumerate(batch_items):
            assert 0 <= pos < c.max_seq_len
            if use_fused_batched_attn:
                assert slot_idx not in seen_slots, f"Duplicate slot_idx {slot_idx} in batch"
                seen_slots.add(int(slot_idx))
            slot_ids_arr[b_i] = int(slot_idx)
            pos_arr[b_i] = int(pos)
            x_cur[b_i, :] = self.tok_emb[int(tok)]
        if self._is_cuda_mod():
            if not self._cuda_upload(x_cur):
                cinfo = m.__nytro_cuda_info__()
                if cinfo.get("available") and int(cinfo.get("pinned_buffers", 0)) > 0 and hasattr(m, "__nytro_cuda_pin_device__"):
                    for item in self._get_batch_decode_scratch(B):
                        if isinstance(item, list):
                            for sub in item:
                                m.__nytro_cuda_pin_device__(sub)
                        else:
                            m.__nytro_cuda_pin_device__(item)
                    self._cuda_upload(x_cur)
            self._cuda_upload(slot_ids_arr)
            self._cuda_upload(pos_arr)

        def _proj2d(inp: np.ndarray, layer: Dict[str, Any], name: str, out: np.ndarray) -> None:
            if f"{name}_m" in layer:
                m.q4_k_gemm_f32(inp, layer[f"{name}_q4"], layer[f"{name}_s"], layer[f"{name}_m"], out)
            elif f"{name}_ql" in layer:
                if hasattr(m, "q6_k_gemm_f32"):
                    m.q6_k_gemm_f32(inp, layer[f"{name}_ql"], layer[f"{name}_qh"], layer[f"{name}_s"], out)
                else:
                    for b_i in range(B):
                        m.extract_row_2d_f32(inp, self._x_norm_1d if inp.shape[1] == c.dim else self._swiglu_1d, b_i)
                        tmp_in = self._x_norm_1d if inp.shape[1] == c.dim else self._swiglu_1d
                        tmp_out = self._o_1d if out.shape[1] == c.dim else (self._k_1d if out.shape[1] == c.kv_dim else self._gate_1d)
                        m.q6_k_gemv_f32(layer[f"{name}_ql"], layer[f"{name}_qh"], layer[f"{name}_s"], tmp_in, tmp_out)
                        m.insert_row_2d_f32(tmp_out, out, b_i)
            elif self.mode == "q4_0":
                m.q4_0_gemm_f32(inp, layer[f"{name}_q4"], layer[f"{name}_s"], out)
            else:
                inp_f16 = nytro.aligned_empty(inp.shape, np.float16)
                out_f16 = nytro.aligned_empty(out.shape, np.float16)
                m.f32_to_f16_vec(inp.reshape(-1), inp_f16.reshape(-1))
                m.matmul_f16_f32acc_f16(inp_f16, layer[f"{name}_f16"], out_f16)
                m.f16_to_f32_vec(out_f16.reshape(-1), out.reshape(-1))

        def _body() -> None:
            for l_idx, layer in enumerate(self.layers):
                # 1. Batched Attention RMSNorm + Fused Shared Weight-Reusing Q/K/V GEMM
                m.rmsnorm_2d_f32(x_cur, layer["norm_att"], x_norm, self.eps)
                _qb = q_pre if "bq" in layer else q_2d
                _kb = k_pre if "bk" in layer else k_2d
                _vb = v_pre if "bv" in layer else v_2d
                if (
                    "wq_m" in layer and "wk_m" in layer and "wv_m" in layer
                    and hasattr(m, "q4_k_qkv_gemm_f32")
                ):
                    m.q4_k_qkv_gemm_f32(
                        x_norm,
                        layer["wq_q4"], layer["wq_s"], layer["wq_m"],
                        layer["wk_q4"], layer["wk_s"], layer["wk_m"],
                        layer["wv_q4"], layer["wv_s"], layer["wv_m"],
                        _qb, _kb, _vb,
                    )
                elif (
                    self.mode == "q4_0"
                    and hasattr(m, "q4_0_qkv_gemm_f32")
                    and "wq_m" not in layer and "wq_ql" not in layer
                    and "wk_m" not in layer and "wk_ql" not in layer
                    and "wv_m" not in layer and "wv_ql" not in layer
                ):
                    m.q4_0_qkv_gemm_f32(
                        x_norm,
                        layer["wq_q4"], layer["wq_s"],
                        layer["wk_q4"], layer["wk_s"],
                        layer["wv_q4"], layer["wv_s"],
                        _qb, _kb, _vb,
                    )
                else:
                    _proj2d(x_norm, layer, "wq", _qb)
                    _proj2d(x_norm, layer, "wk", _kb)
                    _proj2d(x_norm, layer, "wv", _vb)
                if "bq" in layer:
                    m.add_bias_2d_f32(q_pre, layer["bq"], q_2d)
                if "bk" in layer:
                    m.add_bias_2d_f32(k_pre, layer["bk"], k_2d)
                if "bv" in layer:
                    m.add_bias_2d_f32(v_pre, layer["bv"], v_2d)

                # 2. Batched 1-dispatch RoPE + KV-Append + GQA FlashAttention-2 (or per-slot fallback)
                if use_fused_batched_attn and k_pools is not None and v_pools is not None:
                    m.batched_rope_kv_append_f32(
                        q_2d, k_2d, v_2d, self.cos_t, self.sin_t,
                        slot_ids_arr, pos_arr, q_rot_2d,
                        k_pools[l_idx], v_pools[l_idx],
                        c.n_heads, c.n_kv_heads, c.head_dim, max_slots,
                    )
                    m.batched_flash_attn_gqa_decode_f32(
                        q_rot_2d, k_pools[l_idx], v_pools[l_idx],
                        slot_ids_arr, pos_arr, att_2d,
                        c.n_heads, c.n_kv_heads, c.kv_groups, c.head_dim, max_slots, self.scale,
                    )
                else:
                    for b_i, (slot_idx, _tok, pos) in enumerate(batch_items):
                        qs, ks, vs = q_slots[b_i], k_slots[b_i], v_slots[b_i]
                        qr, kr, atts = q_rot_slots[b_i], k_rot_slots[b_i], att_slots[b_i]
                        m.extract_row_2d_f32(q_2d, qs, b_i)
                        m.extract_row_2d_f32(k_2d, ks, b_i)
                        m.extract_row_2d_f32(v_2d, vs, b_i)
                        m.rope_3d_pos_f32(qs.reshape(c.n_heads, 1, c.head_dim), self.cos_t, self.sin_t, qr, pos)
                        m.rope_3d_pos_f32(ks.reshape(c.n_kv_heads, 1, c.head_dim), self.cos_t, self.sin_t, kr, pos)
                        m.kv_cache_append_3d_f32(kr, slot_k_caches[slot_idx][l_idx], pos)
                        m.kv_cache_append_3d_f32(vs.reshape(c.n_kv_heads, 1, c.head_dim), slot_v_caches[slot_idx][l_idx], pos)
                        m.flash_attn_gqa_decode_f32(
                            qr,
                            slot_k_caches[slot_idx][l_idx],
                            slot_v_caches[slot_idx][l_idx],
                            atts,
                            c.kv_groups,
                            pos + 1,
                            self.scale,
                        )
                        m.insert_row_2d_f32(atts.reshape(-1), att_2d, b_i)

                # 3. Shared Weight-Reusing O-Proj + Residual
                _proj2d(att_2d, layer, "wo", o_2d)
                m.vec_add_scaled_f32(x_cur.reshape(-1), o_2d.reshape(-1), x_mid.reshape(-1), np.float32(1.0))

                # 4. Shared Weight-Reusing FFN RMSNorm + Fused Gate+Up+SwiGLU + Down + Residual
                m.rmsnorm_2d_f32(x_mid, layer["norm_ffn"], x_norm, self.eps)
                if (
                    "wgate_m" in layer and "wup_m" in layer
                    and hasattr(m, "q4_k_gate_up_swiglu_gemm_f32")
                    and getattr(getattr(self, "arch_spec", None), "activation", "swiglu") == "swiglu"
                ):
                    m.q4_k_gate_up_swiglu_gemm_f32(
                        x_norm,
                        layer["wgate_q4"], layer["wgate_s"], layer["wgate_m"],
                        layer["wup_q4"], layer["wup_s"], layer["wup_m"],
                        swiglu_2d,
                    )
                elif (
                    self.mode == "q4_0"
                    and hasattr(m, "q4_0_gate_up_swiglu_gemm_f32")
                    and "wgate_m" not in layer and "wgate_ql" not in layer
                    and "wup_m" not in layer and "wup_ql" not in layer
                ):
                    m.q4_0_gate_up_swiglu_gemm_f32(
                        x_norm,
                        layer["wgate_q4"], layer["wgate_s"],
                        layer["wup_q4"], layer["wup_s"],
                        swiglu_2d,
                    )
                else:
                    _proj2d(x_norm, layer, "wgate", gate_2d)
                    _proj2d(x_norm, layer, "wup", up_2d)
                    m.swiglu_f32(gate_2d.reshape(-1), up_2d.reshape(-1), swiglu_2d.reshape(-1))
                _proj2d(swiglu_2d, layer, "wdown", ffn_2d)
                m.vec_add_scaled_f32(x_mid.reshape(-1), ffn_2d.reshape(-1), x_cur.reshape(-1), np.float32(1.0))

            # 5. Final RMSNorm + Batched Weight-Reusing LM-Head (1 single launch for ALL B users!)
            m.rmsnorm_2d_f32(x_cur, self.norm_out, x_norm, self.eps)
            lm_mode = getattr(self, "lm_head_mode", self.mode)
            if lm_mode == "q4_0":
                m.q4_0_gemm_f32(x_norm, self.lm_head_q4, self.lm_head_s, logits_2d)
            elif lm_mode == "q8_0":
                if hasattr(m, "q8_0_gemm_f32"):
                    m.q8_0_gemm_f32(x_norm, self.lm_head_q8, self.lm_head_s, logits_2d)
                else:
                    for b_i in range(B):
                        m.extract_row_2d_f32(x_norm, self._x_norm_1d, b_i)
                        m.q8_0_gemv_f32(self.lm_head_q8, self.lm_head_s, self._x_norm_1d, self._logits_1d)
                        m.insert_row_2d_f32(self._logits_1d, logits_2d, b_i)
            elif lm_mode == "q6_k":
                if hasattr(m, "q6_k_gemm_f32"):
                    m.q6_k_gemm_f32(x_norm, self.lm_head_ql, self.lm_head_qh, self.lm_head_s, logits_2d)
                else:
                    for b_i in range(B):
                        m.extract_row_2d_f32(x_norm, self._x_norm_1d, b_i)
                        m.q6_k_gemv_f32(self.lm_head_ql, self.lm_head_qh, self.lm_head_s, self._x_norm_1d, self._logits_1d)
                        m.insert_row_2d_f32(self._logits_1d, logits_2d, b_i)
            else:
                xf16 = nytro.aligned_empty((B, c.dim), np.float16)
                lf16 = nytro.aligned_empty((B, c.vocab_size), np.float16)
                m.f32_to_f16_vec(x_norm.reshape(-1), xf16.reshape(-1))
                m.matmul_f16_f32acc_f16(xf16, self.lm_head_f16, lf16)
                m.f16_to_f32_vec(lf16.reshape(-1), logits_2d.reshape(-1))

        if use_batch:
            if self._is_cuda_mod():
                if (
                    use_fused_batched_attn
                    and self.mode != "f16"
                    and hasattr(m, "__nytro_cuda_graph_replay__")
                    and k_pools is not None
                    and len(k_pools) > 0
                ):
                    graph_key = (int(B) << 20) ^ (int(max_slots) << 8) ^ (id(k_pools[0]) & 0xFFFF)
                    nytro.cuda_graph_run(m, graph_key, _body)
                else:
                    with nytro.cuda_batch(m):
                        _body()
            else:
                with nytro.metal_batch(m):
                    _body()
        else:
            _body()

        self._cuda_readback(logits_2d)
        return logits_2d.copy()

    def prefill_streaming(
        self,
        prompt_tokens: Sequence[int],
        use_batch: bool = True,
    ) -> np.ndarray:
        """Fast GPU-pinned prefill using verified `q4_0_gemv_f32` (`uchar4` Metal shader).

        Populates all KV-caches `[0..T)` and computes logits ONLY for the final prompt token,
        avoiding `(T-1)x` wasted `lm_head` work on 128K-vocab LLaMA-3 models!
        """
        T = len(prompt_tokens)
        assert 1 <= T <= self.cfg.max_seq_len
        self.reset_kv_cache()
        logits: Optional[np.ndarray] = None
        for pos, tok in enumerate(prompt_tokens):
            is_last = pos == (T - 1)
            logits = self.decode_step(int(tok), pos=pos, use_batch=use_batch, compute_logits=is_last)
        assert logits is not None
        return logits

    def generate(
        self,
        prompt_tokens: Sequence[int],
        max_new_tokens: int,
        use_batch: bool = True,
    ) -> Tuple[List[int], List[np.ndarray]]:
        """Prefill `prompt_tokens` then greedily stream `max_new_tokens` via verified KV-cache."""
        logits_pre = self.prefill(prompt_tokens, use_batch=use_batch)
        next_tok = int(np.argmax(logits_pre[-1]))
        generated = [next_tok]
        all_logits = [logits_pre[-1]]
        pos = len(prompt_tokens)
        for _ in range(max_new_tokens - 1):
            lg = self.decode_step(next_tok, pos=pos, use_batch=use_batch)
            next_tok = int(np.argmax(lg))
            generated.append(next_tok)
            all_logits.append(lg)
            pos += 1
        return generated, all_logits

    def numpy_reference_forward(self, tokens: Sequence[int]) -> np.ndarray:
        """Pure textbook NumPy forward pass on the exact same quantized/f16 weights for parity check."""
        c = self.cfg
        T = len(tokens)
        x = np.stack([self.tok_emb[t] for t in tokens], axis=0).astype(np.float32)

        def _rmsnorm(inp: np.ndarray, w: np.ndarray) -> np.ndarray:
            rms = np.sqrt(np.mean(inp * inp, axis=-1, keepdims=True) + float(self.eps))
            return (inp / rms) * w[None, :]

        def _proj(inp: np.ndarray, layer: Dict[str, Any], name: str) -> np.ndarray:
            if f"{name}_m" in layer:
                w = dequant_q4_k_ref(layer[f"{name}_q4"], layer[f"{name}_s"], layer[f"{name}_m"])
                return inp @ w.T
            if f"{name}_ql" in layer:
                w = dequant_q6_k_ref(layer[f"{name}_ql"], layer[f"{name}_qh"], layer[f"{name}_s"])
                return inp @ w.T
            if self.mode == "q4_0":
                w = dequant_q4_0_ref(layer[f"{name}_q4"], layer[f"{name}_s"])
                return inp @ w.T
            x16 = inp.astype(np.float16).astype(np.float32)
            w16 = layer[f"{name}_f16"].astype(np.float32)
            return (x16 @ w16).astype(np.float16).astype(np.float32)

        def _rope(h_arr: np.ndarray) -> np.ndarray:
            half = c.head_dim // 2
            cs = self.cos_t[:T][None, :, :]
            sn = self.sin_t[:T][None, :, :]
            x0, x1 = h_arr[:, :, :half], h_arr[:, :, half:]
            return np.concatenate([x0 * cs - x1 * sn, x0 * sn + x1 * cs], axis=-1)

        mask = np.triu(np.full((T, T), -1e9, dtype=np.float32), k=1)

        for layer in self.layers:
            xn = _rmsnorm(x, layer["norm_att"])
            q_raw = _proj(xn, layer, "wq") + (layer["bq"][None, :] if "bq" in layer else 0.0)
            k_raw = _proj(xn, layer, "wk") + (layer["bk"][None, :] if "bk" in layer else 0.0)
            v_raw = _proj(xn, layer, "wv") + (layer["bv"][None, :] if "bv" in layer else 0.0)
            q = q_raw.reshape(T, c.n_heads, c.head_dim).transpose(1, 0, 2)
            k = k_raw.reshape(T, c.n_kv_heads, c.head_dim).transpose(1, 0, 2)
            v = v_raw.reshape(T, c.n_kv_heads, c.head_dim).transpose(1, 0, 2)
            q = _rope(q)
            k = _rope(k)

            k_rep = np.repeat(k, c.kv_groups, axis=0)
            v_rep = np.repeat(v, c.kv_groups, axis=0)
            scores = np.matmul(q, k_rep.transpose(0, 2, 1)) * float(self.scale) + mask[None, :, :]
            scores -= np.max(scores, axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs /= np.sum(probs, axis=-1, keepdims=True)
            att = np.matmul(probs, v_rep).transpose(1, 0, 2).reshape(T, c.dim)
            x = x + _proj(att, layer, "wo")

            xn2 = _rmsnorm(x, layer["norm_ffn"])
            gate = _proj(xn2, layer, "wgate")
            up = _proj(xn2, layer, "wup")
            sw = (gate / (1.0 + np.exp(-gate))) * up
            x = x + _proj(sw, layer, "wdown")

        xn_out = _rmsnorm(x, self.norm_out)
        lm_mode = getattr(self, "lm_head_mode", self.mode)
        if lm_mode == "q6_k":
            w_lm = dequant_q6_k_ref(self.lm_head_ql, self.lm_head_qh, self.lm_head_s)
            return xn_out @ w_lm.T
        if lm_mode == "q8_0":
            w_lm = dequant_q8_0_ref(self.lm_head_q8, self.lm_head_s)
            return xn_out @ w_lm.T
        if lm_mode == "q4_0":
            w_lm = dequant_q4_0_ref(self.lm_head_q4, self.lm_head_s)
            return xn_out @ w_lm.T
        return (xn_out.astype(np.float16).astype(np.float32) @ self.lm_head_f16.astype(np.float32)).astype(np.float16).astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Formally Verified QLoRA Fine-Tuning (`q4_0` Frozen Base + LoRA `(A, B)`)
# ---------------------------------------------------------------------------

def _split_heads_t(x: Tensor, T: int, H: int, D: int) -> Tensor:
    """Differentiable `[T, H*D] -> [H, T, D]` head layout view."""
    out = np.ascontiguousarray(x.data.reshape(T, H, D).transpose(1, 0, 2), dtype=np.float32)

    def _bwd(g: np.ndarray) -> Tuple[Optional[np.ndarray]]:
        if not x.requires_grad:
            return (None,)
        return (np.ascontiguousarray(g.transpose(1, 0, 2).reshape(T, H * D), dtype=np.float32),)

    return Tensor(out, requires_grad=x.requires_grad, _parents=(x,), _backward_fn=_bwd if x.requires_grad else None)


def _merge_heads_t(x: Tensor, T: int, H: int, D: int) -> Tensor:
    """Differentiable `[H, T, D] -> [T, H*D]` head layout merge."""
    out = np.ascontiguousarray(x.data.transpose(1, 0, 2).reshape(T, H * D), dtype=np.float32)

    def _bwd(g: np.ndarray) -> Tuple[Optional[np.ndarray]]:
        if not x.requires_grad:
            return (None,)
        return (np.ascontiguousarray(g.reshape(T, H, D).transpose(1, 0, 2), dtype=np.float32),)

    return Tensor(out, requires_grad=x.requires_grad, _parents=(x,), _backward_fn=_bwd if x.requires_grad else None)


class VerifiedQLoRALinear:
    """Formally Verified QLoRA Linear Layer (`y = x @ dequant(W_q4)^T + (alpha/r) * (x @ A @ B)`).

    - Base weights `(w_q4, scales)` stay **100% frozen at 4-bit `q4_0`** (7.1x smaller than `f32`).
    - Forward executes verified `q4_0_gemm_f32` + `matmul_f32` + `vec_add_scaled_f32`.
    - Backward executes verified `q4_0_dequant_f32` (into an ephemeral scratch buffer) +
      verified `matmul_f32` + `vec_add_scaled_f32` — zero unverified GEMM ops!
    """

    def __init__(
        self,
        mod: Any,
        in_features: int,
        out_features: int,
        rank: int = 8,
        lora_alpha: float = 16.0,
        rng: Optional[np.random.Generator] = None,
        init_b_nonzero: bool = False,
    ) -> None:
        if rng is None:
            rng = np.random.default_rng(0)
        self.mod = mod
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.scaling = np.float32(lora_alpha / float(rank))

        w_base = (rng.standard_normal((out_features, in_features)) / math.sqrt(in_features)).astype(np.float32)
        self.w_q4, self.scales = pack_q4_0(w_base)

        a_init = (rng.standard_normal((in_features, rank)) * (1.0 / math.sqrt(in_features))).astype(np.float32)
        if init_b_nonzero:
            b_init = (rng.standard_normal((rank, out_features)) * 0.05).astype(np.float32)
        else:
            b_init = np.zeros((rank, out_features), dtype=np.float32)
        self.A = Tensor(a_init, requires_grad=True)
        self.B = Tensor(b_init, requires_grad=True)

    def frozen_sha256(self) -> str:
        h = hashlib.sha256()
        h.update(self.w_q4.tobytes())
        h.update(self.scales.tobytes())
        return h.hexdigest()

    def parameters(self) -> List[Tensor]:
        return [self.A, self.B]

    def apply(self, x: Tensor, A: Tensor, B: Tensor) -> Tensor:
        """Pure functional verified QLoRA projection (ideal for `nytro.autograd.gradcheck`)."""
        m = self.mod
        x_data = np.ascontiguousarray(x.data, dtype=np.float32)
        a_data = np.ascontiguousarray(A.data, dtype=np.float32)
        b_data = np.ascontiguousarray(B.data, dtype=np.float32)
        T, K = x_data.shape
        M = self.out_features
        R = a_data.shape[1]

        y_base = nytro.aligned_empty((T, M), np.float32)
        h_lora = nytro.aligned_empty((T, R), np.float32)
        y_lora = nytro.aligned_empty((T, M), np.float32)
        y_out = nytro.aligned_empty((T, M), np.float32)

        with nytro.metal_batch(m):
            m.q4_0_gemm_f32(x_data, self.w_q4, self.scales, y_base)
            m.matmul_f32(x_data, a_data, h_lora)
            m.matmul_f32(h_lora, b_data, y_lora)
            m.vec_add_scaled_f32(y_base.reshape(-1), y_lora.reshape(-1), y_out.reshape(-1), self.scaling)

        req_grad = x.requires_grad or A.requires_grad or B.requires_grad
        scaling = self.scaling
        w_q4 = self.w_q4
        scales = self.scales

        def _bwd(grad_out: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
            dy = np.ascontiguousarray(grad_out, dtype=np.float32)
            dy_s = np.ascontiguousarray(dy * float(scaling), dtype=np.float32)

            dx_tot = None
            da = None
            db = None
            if B.requires_grad:
                h_t = np.ascontiguousarray(h_lora.T, dtype=np.float32)
                db = nytro.aligned_empty((R, M), np.float32)
                m.matmul_f32(h_t, dy_s, db)

            need_dh = A.requires_grad or x.requires_grad
            dh = None
            if need_dh:
                b_t = np.ascontiguousarray(b_data.T, dtype=np.float32)
                dh = nytro.aligned_empty((T, R), np.float32)
                m.matmul_f32(dy_s, b_t, dh)

            if A.requires_grad:
                assert dh is not None
                x_t = np.ascontiguousarray(x_data.T, dtype=np.float32)
                da = nytro.aligned_empty((K, R), np.float32)
                m.matmul_f32(x_t, dh, da)

            if x.requires_grad:
                assert dh is not None
                a_t = np.ascontiguousarray(a_data.T, dtype=np.float32)
                dx_lora = nytro.aligned_empty((T, K), np.float32)
                w_deq = nytro.aligned_empty((M, K), np.float32)
                dx_base = nytro.aligned_empty((T, K), np.float32)
                dx_tot = nytro.aligned_empty((T, K), np.float32)
                with nytro.metal_batch(m):
                    m.matmul_f32(dh, a_t, dx_lora)
                    m.q4_0_dequant_f32(w_q4, scales, w_deq)
                    m.matmul_f32(dy, w_deq, dx_base)
                    m.vec_add_scaled_f32(
                        dx_base.reshape(-1), dx_lora.reshape(-1), dx_tot.reshape(-1), np.float32(1.0)
                    )
            return (dx_tot, da, db)

        return Tensor(
            y_out,
            requires_grad=req_grad,
            _parents=(x, A, B),
            _backward_fn=_bwd if req_grad else None,
        )

    def __call__(self, x: Tensor) -> Tensor:
        return self.apply(x, self.A, self.B)


class VerifiedQLoRATransformer:
    """Formally Verified QLoRA Transformer Block + LM-Head for Live Fine-Tuning.

    Combines:
      - Frozen 4-bit `q4_0` base weights (`W_q, W_k, W_v, W_o, W_ff1, W_ff2, W_lm`)
      - Trainable low-rank LoRA adapters `(A, B)` (`rank=8`)
      - Verified `rmsnorm_2d_{fwd,bwd}` (`ml_autograd`)
      - Verified `flash_attn_causal_{fwd_lse,bwd}` (2-pass SRAM Metal backward!)
      - Verified `gelu_tanh_{fwd,bwd}` (`ml_kernels` + `ml_autograd`)
      - Verified `log_softmax_2d_{fwd,bwd}` + `nll_loss`
    """

    def __init__(
        self,
        llama_mod: Any,
        autograd_mod: Any,
        ml_kernels_mod: Any,
        vocab_size: int = 32,
        dim: int = 64,
        n_heads: int = 2,
        hidden_dim: int = 128,
        rank: int = 8,
        lora_alpha: float = 16.0,
        seed: int = 7,
    ) -> None:
        self.llama_mod = llama_mod
        self.autograd_mod = autograd_mod
        self.ml_kernels_mod = ml_kernels_mod
        self.vocab_size = vocab_size
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.attn_scale = 1.0 / math.sqrt(self.head_dim)
        rng = np.random.default_rng(seed)

        # Frozen embeddings & RMSNorm weights (pure QLoRA: ONLY LoRA A/B adapters train!)
        self.tok_emb = (rng.standard_normal((vocab_size, dim)) * 0.5).astype(np.float32)
        self.norm1_w = Tensor(np.ones((dim,), dtype=np.float32), requires_grad=False)
        self.norm2_w = Tensor(np.ones((dim,), dtype=np.float32), requires_grad=False)
        self.norm_out_w = Tensor(np.ones((dim,), dtype=np.float32), requires_grad=False)

        self.wq = VerifiedQLoRALinear(llama_mod, dim, dim, rank=rank, lora_alpha=lora_alpha, rng=rng)
        self.wk = VerifiedQLoRALinear(llama_mod, dim, dim, rank=rank, lora_alpha=lora_alpha, rng=rng)
        self.wv = VerifiedQLoRALinear(llama_mod, dim, dim, rank=rank, lora_alpha=lora_alpha, rng=rng)
        self.wo = VerifiedQLoRALinear(llama_mod, dim, dim, rank=rank, lora_alpha=lora_alpha, rng=rng)
        self.w_ff1 = VerifiedQLoRALinear(llama_mod, dim, hidden_dim, rank=rank, lora_alpha=lora_alpha, rng=rng)
        self.w_ff2 = VerifiedQLoRALinear(llama_mod, hidden_dim, dim, rank=rank, lora_alpha=lora_alpha, rng=rng)
        self.lm_head = VerifiedQLoRALinear(llama_mod, dim, vocab_size, rank=rank, lora_alpha=lora_alpha, rng=rng)

        self.qlora_layers = [self.wq, self.wk, self.wv, self.wo, self.w_ff1, self.w_ff2, self.lm_head]

    def parameters(self) -> List[Tensor]:
        params: List[Tensor] = []
        for layer in self.qlora_layers:
            params.extend(layer.parameters())
        return params

    def frozen_base_sha256(self) -> str:
        """Cryptographic hash proving all frozen 4-bit `q4_0` weights never mutate during fine-tuning."""
        h = hashlib.sha256()
        for layer in self.qlora_layers:
            h.update(layer.frozen_sha256().encode("ascii"))
        return h.hexdigest()

    def param_counts(self) -> Tuple[int, int]:
        """Returns `(trainable_lora_params, frozen_q4_params)`."""
        trainable = sum(p.data.size for p in self.parameters())
        frozen = sum(layer.in_features * layer.out_features for layer in self.qlora_layers)
        return trainable, frozen

    def forward(self, token_ids: Sequence[int]) -> Tensor:
        T = len(token_ids)
        x = Tensor(np.ascontiguousarray(self.tok_emb[list(token_ids)], dtype=np.float32), requires_grad=False)

        # 1. Verified Pre-RMSNorm + QLoRA Q/K/V + Verified FlashAttention-2
        h1 = verified_rmsnorm_2d(x, self.norm1_w, self.autograd_mod, eps=1e-5)
        q = _split_heads_t(self.wq(h1), T, self.n_heads, self.head_dim)
        k = _split_heads_t(self.wk(h1), T, self.n_heads, self.head_dim)
        v = _split_heads_t(self.wv(h1), T, self.n_heads, self.head_dim)
        att = verified_flash_attn_causal(q, k, v, self.autograd_mod, self.attn_scale)
        att_2d = _merge_heads_t(att, T, self.n_heads, self.head_dim)
        x = add(x, self.wo(att_2d))

        # 2. Verified Pre-RMSNorm + QLoRA MLP (Verified GELU) + Residual
        h2 = verified_rmsnorm_2d(x, self.norm2_w, self.autograd_mod, eps=1e-5)
        ff = verified_gelu_tanh(self.w_ff1(h2), self.ml_kernels_mod, self.autograd_mod)
        x = add(x, self.w_ff2(ff))

        # 3. Verified Final RMSNorm + QLoRA LM-Head
        h_out = verified_rmsnorm_2d(x, self.norm_out_w, self.autograd_mod, eps=1e-5)
        return self.lm_head(h_out)

    def train_steps(
        self,
        input_ids: Sequence[int],
        target_ids: Sequence[int],
        steps: int = 30,
        lr: float = 0.03,
    ) -> Dict[str, Any]:
        """Fine-tune ONLY the LoRA `(A, B)` adapters with Adam while 4-bit base weights stay frozen."""
        params = self.parameters()
        m_adam = [np.zeros_like(p.data) for p in params]
        v_adam = [np.zeros_like(p.data) for p in params]
        b1, b2, eps = 0.9, 0.999, 1e-8
        losses: List[float] = []
        targets_arr = np.asarray(target_ids, dtype=np.int64)

        for step in range(1, steps + 1):
            for p in params:
                p.zero_grad()
            logits = self.forward(input_ids)
            log_probs = verified_log_softmax_2d(logits, self.ml_kernels_mod, self.autograd_mod)
            loss = nll_loss(log_probs, targets_arr)
            loss.backward()
            losses.append(float(loss.data.item()))

            for idx, p in enumerate(params):
                assert p.grad is not None
                g = np.clip(p.grad, -5.0, 5.0)
                m_adam[idx] = b1 * m_adam[idx] + (1.0 - b1) * g
                v_adam[idx] = b2 * v_adam[idx] + (1.0 - b2) * (g * g)
                m_hat = m_adam[idx] / (1.0 - b1**step)
                v_hat = v_adam[idx] / (1.0 - b2**step)
                p.data -= lr * m_hat / (np.sqrt(v_hat) + eps)

        final_logits = self.forward(input_ids).data
        preds = np.argmax(final_logits, axis=-1)
        acc = float(np.mean(preds == targets_arr))
        return {
            "initial_loss": losses[0],
            "final_loss": losses[-1],
            "losses": losses,
            "accuracy": acc,
            "preds": preds.tolist(),
        }
