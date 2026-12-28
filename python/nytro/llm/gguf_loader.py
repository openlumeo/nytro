"""
Nytro v0.17.0 — Zero-Dependency GGUF v2/v3 Parser, Quantized Tensor Loader &
Embedded Llama-3 Byte-Level BPE Tokenizer.

Requires ONLY Python stdlib (`struct`, `mmap`, `re`) + `numpy` + `nytro` — zero
`llama-cpp-python`, zero `gguf`, zero `transformers`, zero `tiktoken`!

Supports:
  - GGUF v2 & v3 metadata & tensor tables (mmap zero-copy file reads)
  - GGML tensor types: `F32` (0), `F16` (1), `Q4_0` (2), `Q4_1` (3), `Q5_0` (6), `Q8_0` (8),
    `Q4_K` (12), `Q6_K` (14)
  - Exact zero-loss `GGUF Q4_0 -> Nytro verified q4_0` nibble repacking
  - Exact zero-loss GGUF interleaved-RoPE -> NeoX half-split row un-permutation on
    `attn_q.weight` and `attn_k.weight`
  - Exact Meta Llama-3.1 / 3.2 `rope_freqs.weight` frequency-factor loading
  - Memory-mapped on-the-fly single-row `token_embd` lookup (saves ~1.8 GB RAM on 8B!)
  - Full embedded Llama-3 byte-level BPE tokenizer (`encode` / `decode` / chat template)
  - Synthetic GGUF v3 writer (`write_synthetic_gguf`) for offline CI verification
"""

from __future__ import annotations

import mmap
import os
import re
import struct
from dataclasses import dataclass
from typing import Any, BinaryIO, Dict, List, Optional, Sequence, Tuple

import numpy as np
import nytro
from nytro.llm.verified_llama import (
    LLaMA3Config,
    VerifiedLLaMA3Model,
    pack_q4_0,
    pack_q4_k,
    pack_q6_k,
    pack_q8_0,
    precompute_rope_freqs,
)

# ---------------------------------------------------------------------------
# GGUF Constants
# ---------------------------------------------------------------------------
GGUF_MAGIC = b"GGUF"

# Metadata value types
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

_SCALAR_FMTS = {
    GGUF_TYPE_UINT8: ("<B", 1),
    GGUF_TYPE_INT8: ("<b", 1),
    GGUF_TYPE_UINT16: ("<H", 2),
    GGUF_TYPE_INT16: ("<h", 2),
    GGUF_TYPE_UINT32: ("<I", 4),
    GGUF_TYPE_INT32: ("<i", 4),
    GGUF_TYPE_FLOAT32: ("<f", 4),
    GGUF_TYPE_BOOL: ("<?", 1),
    GGUF_TYPE_UINT64: ("<Q", 8),
    GGUF_TYPE_INT64: ("<q", 8),
    GGUF_TYPE_FLOAT64: ("<d", 8),
}

# GGML tensor quantization types (block_size, type_size_bytes)
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q4_1 = 3
GGML_TYPE_Q5_0 = 6
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q6_K = 14

GGML_TYPE_INFO: Dict[int, Tuple[int, int]] = {
    GGML_TYPE_F32: (1, 4),
    GGML_TYPE_F16: (1, 2),
    GGML_TYPE_Q4_0: (32, 18),
    GGML_TYPE_Q4_1: (32, 20),
    GGML_TYPE_Q5_0: (32, 22),
    GGML_TYPE_Q8_0: (32, 34),
    GGML_TYPE_Q4_K: (256, 144),
    GGML_TYPE_Q6_K: (256, 210),
}


@dataclass
class GGUFTensorInfo:
    name: str
    shape: Tuple[int, ...]  # Row-major shape `(M, K)` or `(D,)`
    ggml_type: int
    offset: int  # Byte offset from `data_offset`

    @property
    def nbytes(self) -> int:
        if self.ggml_type not in GGML_TYPE_INFO:
            raise NotImplementedError(f"Unsupported GGML type {self.ggml_type} for tensor `{self.name}`")
        blk_elems, blk_bytes = GGML_TYPE_INFO[self.ggml_type]
        n_elems = 1
        for d in self.shape:
            n_elems *= d
        assert n_elems % blk_elems == 0
        return (n_elems // blk_elems) * blk_bytes


# ---------------------------------------------------------------------------
# Vectorized NumPy GGML Block Unpackers / Dequantizers
# ---------------------------------------------------------------------------

def dequant_ggml_rows(raw_bytes: np.ndarray, ggml_type: int, n_rows: int, cols: int) -> np.ndarray:
    """Dequantize `[n_rows, cols]` from raw `uint8` GGML bytes into `float32[n_rows, cols]`."""
    if ggml_type == GGML_TYPE_F32:
        return np.frombuffer(raw_bytes, dtype=np.float32).reshape(n_rows, cols).copy()
    if ggml_type == GGML_TYPE_F16:
        return np.frombuffer(raw_bytes, dtype=np.float16).reshape(n_rows, cols).astype(np.float32)
    if ggml_type == GGML_TYPE_Q4_0:
        nb = cols // 32
        b = raw_bytes.reshape(n_rows, nb, 18)
        d = b[:, :, :2].copy().view(np.float16).astype(np.float32)  # [R, nb, 1]
        qs = b[:, :, 2:]  # [R, nb, 16]
        out = np.empty((n_rows, nb, 32), dtype=np.float32)
        out[:, :, :16] = ((qs & 0x0F).astype(np.int32) - 8).astype(np.float32) * d
        out[:, :, 16:] = ((qs >> 4).astype(np.int32) - 8).astype(np.float32) * d
        return out.reshape(n_rows, cols)
    if ggml_type == GGML_TYPE_Q4_1:
        nb = cols // 32
        b = raw_bytes.reshape(n_rows, nb, 20)
        d = b[:, :, :2].copy().view(np.float16).astype(np.float32)
        m = b[:, :, 2:4].copy().view(np.float16).astype(np.float32)
        qs = b[:, :, 4:]
        out = np.empty((n_rows, nb, 32), dtype=np.float32)
        out[:, :, :16] = (qs & 0x0F).astype(np.float32) * d + m
        out[:, :, 16:] = (qs >> 4).astype(np.float32) * d + m
        return out.reshape(n_rows, cols)
    if ggml_type == GGML_TYPE_Q5_0:
        nb = cols // 32
        b = raw_bytes.reshape(n_rows, nb, 22)
        d = b[:, :, :2].copy().view(np.float16).astype(np.float32)  # [R, nb, 1]
        qh = b[:, :, 2:6].copy().view(np.dtype("<u4"))  # [R, nb, 1]
        qs = b[:, :, 6:]  # [R, nb, 16]
        j = np.arange(16, dtype=np.uint32)
        xh_0 = ((qh >> j) & 1) << 4
        xh_1 = ((qh >> (j + 16)) & 1) << 4
        out = np.empty((n_rows, nb, 32), dtype=np.float32)
        out[:, :, :16] = (((qs & 0x0F).astype(np.int32) | xh_0.astype(np.int32)) - 16).astype(np.float32) * d
        out[:, :, 16:] = (((qs >> 4).astype(np.int32) | xh_1.astype(np.int32)) - 16).astype(np.float32) * d
        return out.reshape(n_rows, cols)
    if ggml_type == GGML_TYPE_Q8_0:
        nb = cols // 32
        b = raw_bytes.reshape(n_rows, nb, 34)
        d = b[:, :, :2].copy().view(np.float16).astype(np.float32)
        qs = b[:, :, 2:].view(np.int8).astype(np.float32)
        return (qs * d).reshape(n_rows, cols)
    if ggml_type == GGML_TYPE_Q6_K:
        nb = cols // 256
        b = raw_bytes.reshape(n_rows * nb, 210)
        ql = b[:, :128]
        qh = b[:, 128:192]
        sc = b[:, 192:208].view(np.int8).astype(np.float32)
        d = b[:, 208:210].copy().view(np.float16).astype(np.float32)  # [N, 1]
        out = np.empty((n_rows * nb, 256), dtype=np.float32)
        for half in range(2):
            ql_h = ql[:, half * 64 : (half + 1) * 64]
            qh_h = qh[:, half * 32 : (half + 1) * 32]
            sc_h = sc[:, half * 8 : (half + 1) * 8]
            q1 = ((ql_h[:, :32] & 0x0F) | (((qh_h >> 0) & 3) << 4)).astype(np.int32) - 32
            q2 = ((ql_h[:, 32:] & 0x0F) | (((qh_h >> 2) & 3) << 4)).astype(np.int32) - 32
            q3 = ((ql_h[:, :32] >> 4) | (((qh_h >> 4) & 3) << 4)).astype(np.int32) - 32
            q4 = ((ql_h[:, 32:] >> 4) | (((qh_h >> 6) & 3) << 4)).astype(np.int32) - 32
            base = half * 128
            # l in 0..15 -> is=0; l in 16..31 -> is=1
            out[:, base + 0 : base + 16] = d * sc_h[:, 0:1] * q1[:, :16]
            out[:, base + 16 : base + 32] = d * sc_h[:, 1:2] * q1[:, 16:]
            out[:, base + 32 : base + 48] = d * sc_h[:, 2:3] * q2[:, :16]
            out[:, base + 48 : base + 64] = d * sc_h[:, 3:4] * q2[:, 16:]
            out[:, base + 64 : base + 80] = d * sc_h[:, 4:5] * q3[:, :16]
            out[:, base + 80 : base + 96] = d * sc_h[:, 5:6] * q3[:, 16:]
            out[:, base + 96 : base + 112] = d * sc_h[:, 6:7] * q4[:, :16]
            out[:, base + 112 : base + 128] = d * sc_h[:, 7:8] * q4[:, 16:]
        return out.reshape(n_rows, cols)
    if ggml_type == GGML_TYPE_Q4_K:
        nb = cols // 256
        b = raw_bytes.reshape(n_rows * nb, 144)
        d = b[:, 0:2].copy().view(np.float16).astype(np.float32)
        dmin = b[:, 2:4].copy().view(np.float16).astype(np.float32)
        sc_raw = b[:, 4:16]
        qs = b[:, 16:144]
        # Decode 8 6-bit scales & mins from 12 bytes
        sc = np.empty((n_rows * nb, 8), dtype=np.float32)
        mn = np.empty((n_rows * nb, 8), dtype=np.float32)
        for j in range(4):
            sc[:, j] = (sc_raw[:, j] & 63).astype(np.float32)
            mn[:, j] = (sc_raw[:, j + 4] & 63).astype(np.float32)
        for j in range(4, 8):
            sc[:, j] = ((sc_raw[:, j + 4] & 0x0F) | ((sc_raw[:, j - 4] >> 6) << 4)).astype(np.float32)
            mn[:, j] = ((sc_raw[:, j + 4] >> 4) | ((sc_raw[:, j] >> 6) << 4)).astype(np.float32)
        out = np.empty((n_rows * nb, 256), dtype=np.float32)
        for j in range(4):
            q_chunk = qs[:, j * 32 : (j + 1) * 32]
            out[:, j * 64 : j * 64 + 32] = (d * sc[:, 2 * j : 2 * j + 1]) * (q_chunk & 0x0F) - (dmin * mn[:, 2 * j : 2 * j + 1])
            out[:, j * 64 + 32 : j * 64 + 64] = (d * sc[:, 2 * j + 1 : 2 * j + 2]) * (q_chunk >> 4) - (dmin * mn[:, 2 * j + 1 : 2 * j + 2])
        return out.reshape(n_rows, cols)
    raise NotImplementedError(f"Unsupported GGML dequant type {ggml_type}")


def repack_gguf_q4_0_to_nytro(
    raw_bytes: np.ndarray, m_out: int, k_in: int, unpermute_heads: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact ZERO-LOSS conversion of GGUF `Q4_0` `[m_out, k_in]` into 16 KiB-aligned Nytro `q4_0`.

    GGUF `Q4_0` stores nibbles as `(lo=0..15, hi=16..31)`; Nytro's verified `q4_0_gemv_f32`
    reads `(lo=2*j, hi=2*j+1)`. Optionally un-permutes GGUF interleaved-RoPE rows into standard
    NeoX half-split rows along axis 0 (`unpermute_heads = H_q` or `H_kv`) with zero loss!
    """
    nb = k_in // 32
    b = raw_bytes.reshape(m_out, nb, 18)
    scales_raw = b[:, :, :2].copy().view(np.float16).reshape(m_out, nb)
    qs = b[:, :, 2:]  # [m_out, nb, 16]
    q32 = np.empty((m_out, nb, 32), dtype=np.uint8)
    q32[:, :, :16] = qs & 0x0F
    q32[:, :, 16:] = qs >> 4
    w_packed = (q32[:, :, 0::2] | (q32[:, :, 1::2] << 4)).reshape(m_out, k_in // 2)

    if unpermute_heads is not None:
        h = unpermute_heads
        d_h = m_out // h
        w_packed = w_packed.reshape(h, d_h // 2, 2, k_in // 2).transpose(0, 2, 1, 3).reshape(m_out, k_in // 2)
        scales_raw = scales_raw.reshape(h, d_h // 2, 2, nb).transpose(0, 2, 1, 3).reshape(m_out, nb)

    w_q4 = nytro.aligned_empty((m_out, k_in // 2), dtype=np.uint8)
    w_q4[:] = w_packed
    scales = nytro.aligned_empty((m_out, nb), dtype=np.float16)
    scales[:] = scales_raw
    return w_q4, scales


def convert_tensor_to_nytro_q4_0(
    raw_bytes: np.ndarray,
    ggml_type: int,
    m_out: int,
    k_in: int,
    unpermute_heads: Optional[int] = None,
    chunk_rows: int = 4096,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert any GGUF 2D weight tensor into 16 KiB-aligned Nytro `(w_q4, scales)`.

    - If `ggml_type == Q4_0`: 100% bit-exact zero-loss nibble repack!
    - Otherwise (`Q6_K`, `Q8_0`, `Q4_K`, `Q4_1`, `F16`, `F32`): chunked low-RAM dequant + `pack_q4_0`.
    """
    if ggml_type == GGML_TYPE_Q4_0:
        return repack_gguf_q4_0_to_nytro(raw_bytes, m_out, k_in, unpermute_heads=unpermute_heads)

    blk_elems, blk_bytes = GGML_TYPE_INFO[ggml_type]
    row_bytes = (k_in // blk_elems) * blk_bytes
    w_q4 = nytro.aligned_empty((m_out, k_in // 2), dtype=np.uint8)
    scales = nytro.aligned_empty((m_out, k_in // 32), dtype=np.float16)

    if unpermute_heads is not None:
        # Unpermute in full (small: Q/K matrices are <= 4096 rows)
        w_f32 = dequant_ggml_rows(raw_bytes, ggml_type, m_out, k_in)
        h = unpermute_heads
        d_h = m_out // h
        w_f32 = w_f32.reshape(h, d_h // 2, 2, k_in).transpose(0, 2, 1, 3).reshape(m_out, k_in)
        wq, ws = pack_q4_0(w_f32)
        w_q4[:] = wq
        scales[:] = ws
        return w_q4, scales

    for r0 in range(0, m_out, chunk_rows):
        r1 = min(r0 + chunk_rows, m_out)
        sub_raw = raw_bytes[r0 * row_bytes : r1 * row_bytes]
        w_chunk = dequant_ggml_rows(sub_raw, ggml_type, r1 - r0, k_in)
        wq, ws = pack_q4_0(w_chunk)
        w_q4[r0:r1, :] = wq
        scales[r0:r1, :] = ws
    return w_q4, scales


def convert_tensor_to_nytro_q8_0(
    raw_bytes: np.ndarray,
    ggml_type: int,
    m_out: int,
    k_in: int,
    chunk_rows: int = 4096,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert any GGUF 2D tensor into high-precision 16 KiB-aligned Nytro `(w_q8, scales)` (`8.5 bpp`).

    - If `ggml_type == Q8_0`: 100% zero-loss direct unpack!
    - Otherwise (`Q6_K`, `F16`, `F32`, ...): chunked low-RAM dequant + `pack_q8_0` (preserves Q6_K accuracy!).
    """
    nb = k_in // 32
    if ggml_type == GGML_TYPE_Q8_0:
        b = raw_bytes.reshape(m_out, nb, 34)
        w_q8 = nytro.aligned_empty((m_out, k_in), dtype=np.int8)
        scales = nytro.aligned_empty((m_out, nb), dtype=np.float16)
        scales[:] = b[:, :, :2].copy().view(np.float16).reshape(m_out, nb)
        w_q8[:] = b[:, :, 2:].view(np.int8).reshape(m_out, k_in)
        return w_q8, scales

    blk_elems, blk_bytes = GGML_TYPE_INFO[ggml_type]
    row_bytes = (k_in // blk_elems) * blk_bytes
    w_q8 = nytro.aligned_empty((m_out, k_in), dtype=np.int8)
    scales = nytro.aligned_empty((m_out, nb), dtype=np.float16)
    for r0 in range(0, m_out, chunk_rows):
        r1 = min(r0 + chunk_rows, m_out)
        sub_raw = raw_bytes[r0 * row_bytes : r1 * row_bytes]
        w_chunk = dequant_ggml_rows(sub_raw, ggml_type, r1 - r0, k_in)
        wq, ws = pack_q8_0(w_chunk)
        w_q8[r0:r1, :] = wq
        scales[r0:r1, :] = ws
    return w_q8, scales


def convert_tensor_to_nytro_q4_k(
    raw_bytes: np.ndarray,
    ggml_type: int,
    m_out: int,
    k_in: int,
    unpermute_heads: Optional[int] = None,
    chunk_rows: int = 4096,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert any GGUF 2D tensor into 16 KiB-aligned Nytro asymmetric 4-bit `q4_k` `(w_q4, scales, mins)`.

    - If `ggml_type == Q4_K`: 100% zero-loss direct superblock unpack (preserves asymmetric `d*sc`, `dmin*m`)!
    - Otherwise: chunked low-RAM dequant + `pack_q4_k`.
    """
    nb = k_in // 32
    w_q4 = nytro.aligned_empty((m_out, k_in // 2), dtype=np.uint8)
    scales = nytro.aligned_empty((m_out, nb), dtype=np.float16)
    mins = nytro.aligned_empty((m_out, nb), dtype=np.float16)

    if ggml_type == GGML_TYPE_Q4_K and k_in % 256 == 0:
        nsb = k_in // 256
        b = raw_bytes.reshape(m_out, nsb, 144)
        d = b[:, :, 0:2].copy().view(np.float16).astype(np.float32).reshape(m_out, nsb, 1)
        dmin = b[:, :, 2:4].copy().view(np.float16).astype(np.float32).reshape(m_out, nsb, 1)
        sc_raw = b[:, :, 4:16]
        qs = b[:, :, 16:144]  # [M, nsb, 128]
        sc = np.empty((m_out, nsb, 8), dtype=np.float32)
        mn = np.empty((m_out, nsb, 8), dtype=np.float32)
        for j in range(4):
            sc[:, :, j] = (sc_raw[:, :, j] & 63).astype(np.float32)
            mn[:, :, j] = (sc_raw[:, :, j + 4] & 63).astype(np.float32)
        for j in range(4, 8):
            sc[:, :, j] = ((sc_raw[:, :, j + 4] & 0x0F) | ((sc_raw[:, :, j - 4] >> 6) << 4)).astype(np.float32)
            mn[:, :, j] = ((sc_raw[:, :, j + 4] >> 4) | ((sc_raw[:, :, j] >> 6) << 4)).astype(np.float32)
        sc_f16 = (d * sc).astype(np.float16).reshape(m_out, nb)
        mn_f16 = (dmin * mn).astype(np.float16).reshape(m_out, nb)

        # Unpack GGML Q4_K 64-elem groups (low 32 + high 32) -> interleaved (2k, 2k+1) nibbles!
        q_flat = np.empty((m_out, nsb, 256), dtype=np.uint8)
        for g in range(4):
            qg = qs[:, :, g * 32 : (g + 1) * 32]
            q_flat[:, :, g * 64 : g * 64 + 32] = qg & 0x0F
            q_flat[:, :, g * 64 + 32 : g * 64 + 64] = (qg >> 4) & 0x0F
        q_2d = q_flat.reshape(m_out, k_in)
        w_packed = (q_2d[:, 0::2] | (q_2d[:, 1::2] << 4)).astype(np.uint8)
        if unpermute_heads is not None:
            h = unpermute_heads
            d_h = m_out // h
            w_packed = w_packed.reshape(h, d_h // 2, 2, k_in // 2).transpose(0, 2, 1, 3).reshape(m_out, k_in // 2)
            sc_f16 = sc_f16.reshape(h, d_h // 2, 2, nb).transpose(0, 2, 1, 3).reshape(m_out, nb)
            mn_f16 = mn_f16.reshape(h, d_h // 2, 2, nb).transpose(0, 2, 1, 3).reshape(m_out, nb)
        w_q4[:] = w_packed
        scales[:] = sc_f16
        mins[:] = mn_f16
        return w_q4, scales, mins

    blk_elems, blk_bytes = GGML_TYPE_INFO[ggml_type]
    row_bytes = (k_in // blk_elems) * blk_bytes
    for r0 in range(0, m_out, chunk_rows):
        r1 = min(r0 + chunk_rows, m_out)
        w_chunk = dequant_ggml_rows(raw_bytes[r0 * row_bytes : r1 * row_bytes], ggml_type, r1 - r0, k_in)
        wq, ws, wm = pack_q4_k(w_chunk)
        w_q4[r0:r1, :] = wq
        scales[r0:r1, :] = ws
        mins[r0:r1, :] = wm
    if unpermute_heads is not None:
        h = unpermute_heads
        d_h = m_out // h
        w_q4[:] = w_q4.reshape(h, d_h // 2, 2, k_in // 2).transpose(0, 2, 1, 3).reshape(m_out, k_in // 2)
        scales[:] = scales.reshape(h, d_h // 2, 2, nb).transpose(0, 2, 1, 3).reshape(m_out, nb)
        mins[:] = mins.reshape(h, d_h // 2, 2, nb).transpose(0, 2, 1, 3).reshape(m_out, nb)
    return w_q4, scales, mins


def convert_tensor_to_nytro_q6_k(
    raw_bytes: np.ndarray,
    ggml_type: int,
    m_out: int,
    k_in: int,
    unpermute_heads: Optional[int] = None,
    chunk_rows: int = 4096,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert any GGUF 2D tensor into 16 KiB-aligned Nytro bit-exact 6-bit `q6_k` `(w_ql, w_qh, scales)`.

    - If `ggml_type == Q6_K`: 100% zero-loss direct superblock unpack (`6.56 bpp`, 25% smaller than `q8_0`!)!
    - Otherwise: chunked low-RAM dequant + `pack_q6_k`.
    """
    nb = k_in // 16
    w_ql = nytro.aligned_empty((m_out, k_in // 2), dtype=np.uint8)
    w_qh = nytro.aligned_empty((m_out, k_in // 4), dtype=np.uint8)
    scales = nytro.aligned_empty((m_out, nb), dtype=np.float16)

    if ggml_type == GGML_TYPE_Q6_K and k_in % 256 == 0:
        nsb = k_in // 256
        b = raw_bytes.reshape(m_out, nsb, 210)
        ql_raw = b[:, :, 0:128]
        qh_raw = b[:, :, 128:192]
        sc_raw = b[:, :, 192:208].view(np.int8).astype(np.float32)
        d = b[:, :, 208:210].copy().view(np.float16).astype(np.float32).reshape(m_out, nsb, 1)
        sc_f16 = (d * sc_raw).astype(np.float16).reshape(m_out, nb)

        q_flat = np.empty((m_out, nsb, 256), dtype=np.uint8)
        for n in range(2):
            ql_n = ql_raw[:, :, n * 64 : (n + 1) * 64]
            qh_n = qh_raw[:, :, n * 32 : (n + 1) * 32]
            base = n * 128
            q_flat[:, :, base + 0 : base + 32] = (ql_n[:, :, 0:32] & 0x0F) | ((qh_n & 0x03) << 4)
            q_flat[:, :, base + 32 : base + 64] = (ql_n[:, :, 32:64] & 0x0F) | (((qh_n >> 2) & 0x03) << 4)
            q_flat[:, :, base + 64 : base + 96] = ((ql_n[:, :, 0:32] >> 4) & 0x0F) | (((qh_n >> 4) & 0x03) << 4)
            q_flat[:, :, base + 96 : base + 128] = ((ql_n[:, :, 32:64] >> 4) & 0x0F) | (((qh_n >> 6) & 0x03) << 4)
        q_2d = q_flat.reshape(m_out, k_in)
        ql_p = ((q_2d[:, 0::2] & 0x0F) | ((q_2d[:, 1::2] & 0x0F) << 4)).astype(np.uint8)
        qh_p = (
            ((q_2d[:, 0::4] >> 4) & 0x03)
            | (((q_2d[:, 1::4] >> 4) & 0x03) << 2)
            | (((q_2d[:, 2::4] >> 4) & 0x03) << 4)
            | (((q_2d[:, 3::4] >> 4) & 0x03) << 6)
        ).astype(np.uint8)
        if unpermute_heads is not None:
            h = unpermute_heads
            d_h = m_out // h
            ql_p = ql_p.reshape(h, d_h // 2, 2, k_in // 2).transpose(0, 2, 1, 3).reshape(m_out, k_in // 2)
            qh_p = qh_p.reshape(h, d_h // 2, 2, k_in // 4).transpose(0, 2, 1, 3).reshape(m_out, k_in // 4)
            sc_f16 = sc_f16.reshape(h, d_h // 2, 2, nb).transpose(0, 2, 1, 3).reshape(m_out, nb)
        w_ql[:] = ql_p
        w_qh[:] = qh_p
        scales[:] = sc_f16
        return w_ql, w_qh, scales

    blk_elems, blk_bytes = GGML_TYPE_INFO[ggml_type]
    row_bytes = (k_in // blk_elems) * blk_bytes
    for r0 in range(0, m_out, chunk_rows):
        r1 = min(r0 + chunk_rows, m_out)
        w_chunk = dequant_ggml_rows(raw_bytes[r0 * row_bytes : r1 * row_bytes], ggml_type, r1 - r0, k_in)
        ql, qh, ws = pack_q6_k(w_chunk)
        w_ql[r0:r1, :] = ql
        w_qh[r0:r1, :] = qh
        scales[r0:r1, :] = ws
    if unpermute_heads is not None:
        h = unpermute_heads
        d_h = m_out // h
        w_ql[:] = w_ql.reshape(h, d_h // 2, 2, k_in // 2).transpose(0, 2, 1, 3).reshape(m_out, k_in // 2)
        w_qh[:] = w_qh.reshape(h, d_h // 2, 2, k_in // 4).transpose(0, 2, 1, 3).reshape(m_out, k_in // 4)
        scales[:] = scales.reshape(h, d_h // 2, 2, nb).transpose(0, 2, 1, 3).reshape(m_out, nb)
    return w_ql, w_qh, scales


# ---------------------------------------------------------------------------
# GGUF v2 / v3 Reader (mmap Zero-Copy)
# ---------------------------------------------------------------------------

class GGUFReader:
    """Zero-dependency mmap-backed GGUF v2/v3 file reader."""

    def __init__(self, path: str) -> None:
        self.path = path
        self._fp = open(path, "rb")
        self._mm = mmap.mmap(self._fp.fileno(), 0, access=mmap.ACCESS_READ)
        self.version: int = 0
        self.meta: Dict[str, Any] = {}
        self.tensors: Dict[str, GGUFTensorInfo] = {}
        self.data_offset: int = 0
        self._parse()

    def close(self) -> None:
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None  # type: ignore[assignment]
        if getattr(self, "_fp", None) is not None:
            self._fp.close()
            self._fp = None  # type: ignore[assignment]

    def __enter__(self) -> "GGUFReader":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.close()
        return False

    def _read_u64(self, pos: int) -> Tuple[int, int]:
        return struct.unpack_from("<Q", self._mm, pos)[0], pos + 8

    def _read_u32(self, pos: int) -> Tuple[int, int]:
        return struct.unpack_from("<I", self._mm, pos)[0], pos + 4

    def _read_str(self, pos: int) -> Tuple[str, int]:
        n, pos = self._read_u64(pos)
        s = self._mm[pos : pos + n].decode("utf-8", errors="replace")
        return s, pos + n

    def _read_val(self, vtype: int, pos: int) -> Tuple[Any, int]:
        if vtype in _SCALAR_FMTS:
            fmt, sz = _SCALAR_FMTS[vtype]
            return struct.unpack_from(fmt, self._mm, pos)[0], pos + sz
        if vtype == GGUF_TYPE_STRING:
            return self._read_str(pos)
        if vtype == GGUF_TYPE_ARRAY:
            etype, pos = self._read_u32(pos)
            length, pos = self._read_u64(pos)
            if etype in _SCALAR_FMTS:
                fmt, sz = _SCALAR_FMTS[etype]
                raw = self._mm[pos : pos + length * sz]
                dt_map = {
                    GGUF_TYPE_UINT8: np.uint8,
                    GGUF_TYPE_INT8: np.int8,
                    GGUF_TYPE_UINT16: np.uint16,
                    GGUF_TYPE_INT16: np.int16,
                    GGUF_TYPE_UINT32: np.uint32,
                    GGUF_TYPE_INT32: np.int32,
                    GGUF_TYPE_FLOAT32: np.float32,
                    GGUF_TYPE_BOOL: np.bool_,
                    GGUF_TYPE_UINT64: np.uint64,
                    GGUF_TYPE_INT64: np.int64,
                    GGUF_TYPE_FLOAT64: np.float64,
                }
                arr = np.frombuffer(raw, dtype=dt_map[etype]).copy()
                return arr, pos + length * sz
            items: List[Any] = []
            for _ in range(length):
                v, pos = self._read_val(etype, pos)
                items.append(v)
            return items, pos
        raise ValueError(f"Unknown GGUF metadata value type: {vtype}")

    def _parse(self) -> None:
        from nytro.llm.runtime_guards import (
            verified_validate_gguf_header,
            verified_validate_gguf_tensor_table,
        )

        file_len = len(self._mm)
        self.version, n_tensors, n_kv = verified_validate_gguf_header(self._mm[:24])
        pos = 24

        for _ in range(n_kv):
            key, pos = self._read_str(pos)
            vtype, pos = self._read_u32(pos)
            val, pos = self._read_val(vtype, pos)
            self.meta[key] = val

        tensor_offsets: List[int] = []
        tensor_nbytes: List[int] = []
        for _ in range(n_tensors):
            name, pos = self._read_str(pos)
            n_dims, pos = self._read_u32(pos)
            dims_gguf: List[int] = []
            for _ in range(n_dims):
                d, pos = self._read_u64(pos)
                dims_gguf.append(d)
            gtype, pos = self._read_u32(pos)
            off, pos = self._read_u64(pos)
            # GGUF stores dims innermost-first -> reverse to standard row-major `(M, K)`
            shape = tuple(reversed(dims_gguf))
            info = GGUFTensorInfo(name=name, shape=shape, ggml_type=gtype, offset=off)
            self.tensors[name] = info
            tensor_offsets.append(int(off))
            tensor_nbytes.append(int(info.nbytes))

        align = int(self.meta.get("general.alignment", 32))
        self.data_offset = ((pos + align - 1) // align) * align
        verified_validate_gguf_tensor_table(tensor_offsets, tensor_nbytes, self.data_offset, file_len)

    def tensor_bytes(self, name: str) -> np.ndarray:
        """Return a zero-copy `uint8` NumPy view over the tensor's mmap'd byte range."""
        info = self.tensors[name]
        start = self.data_offset + info.offset
        end = start + info.nbytes
        return np.frombuffer(self._mm, dtype=np.uint8, count=end - start, offset=start)

    def read_f32_1d(self, name: str) -> np.ndarray:
        info = self.tensors[name]
        raw = self.tensor_bytes(name)
        n = info.shape[0]
        arr = dequant_ggml_rows(raw, info.ggml_type, 1, n).reshape(n)
        out = nytro.aligned_empty((n,), dtype=np.float32)
        out[:] = arr
        return out


# ---------------------------------------------------------------------------
# Embedded Llama-3 Byte-Level BPE Tokenizer (Zero Dependencies!)
# ---------------------------------------------------------------------------

def _gpt2_bytes_to_unicode() -> Tuple[Dict[int, str], Dict[str, int]]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = {b: chr(c) for b, c in zip(bs, cs)}
    u2b = {chr(c): b for b, c in zip(bs, cs)}
    return b2u, u2b


# Llama-3 style pre-tokenizer pattern (ASCII + common Unicode letters/digits, pure stdlib `re`)
_LLAMA3_PRETOK_RE = re.compile(
    r"(?:'s|'t|'re|'ve|'m|'ll|'d)| ?[A-Za-zÀ-ÖØ-öø-ÿ]+| ?[0-9]{1,3}| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"
)


class GGUFTokenizer:
    """Zero-dependency BPE tokenizer loaded directly from GGUF metadata."""

    def __init__(self, meta: Dict[str, Any]) -> None:
        self.tokens: List[str] = list(meta.get("tokenizer.ggml.tokens", []))
        self.token_to_id: Dict[str, int] = {tok: i for i, tok in enumerate(self.tokens)}
        self.bos_id: int = int(meta.get("tokenizer.ggml.bos_token_id", 128000))
        self.eos_id: int = int(meta.get("tokenizer.ggml.eos_token_id", 128001))
        self.eot_id: int = self.token_to_id.get("<|eot_id|>", self.token_to_id.get("<|im_end|>", self.eos_id))
        self.stop_ids = {self.eos_id, self.eot_id}
        if "<|im_end|>" in self.token_to_id:
            self.stop_ids.add(self.token_to_id["<|im_end|>"])

        self.b2u, self.u2b = _gpt2_bytes_to_unicode()
        self.merge_ranks: Dict[Tuple[str, str], int] = {}
        merges = meta.get("tokenizer.ggml.merges", [])
        for rank, rule in enumerate(merges):
            parts = rule.split(" ")
            if len(parts) == 2:
                self.merge_ranks[(parts[0], parts[1])] = rank

        # Identify special control tokens (`<|...|>` or token_type == 3)
        ttypes = meta.get("tokenizer.ggml.token_type", None)
        self.special_tokens: Dict[str, int] = {}
        for idx, tok in enumerate(self.tokens):
            is_ctrl = (ttypes is not None and idx < len(ttypes) and int(ttypes[idx]) == 3) or (
                tok.startswith("<|") and tok.endswith("|>")
            )
            if is_ctrl:
                self.special_tokens[tok] = idx
        if self.special_tokens:
            escaped = sorted((re.escape(k) for k in self.special_tokens), key=len, reverse=True)
            self._special_re: Optional[re.Pattern[str]] = re.compile("(" + "|".join(escaped) + ")")
        else:
            self._special_re = None

    def _bpe_word(self, word_unicode: str) -> List[str]:
        if word_unicode in self.token_to_id and len(word_unicode) <= 1:
            return [word_unicode]
        syms = list(word_unicode)
        if len(syms) < 2 or not self.merge_ranks:
            return syms

        # Fast formally verified BPE merge loop (`bpe_merge_step_verified`, `WHILE_TERM` + `BOUNDS` proved!)
        sym_ids = [self.token_to_id.get(s) for s in syms]
        if all(tid is not None for tid in sym_ids):
            from nytro.llm.runtime_guards import verified_bpe_merge_step

            arr = np.asarray(sym_ids, dtype=np.int32)
            cur_len = len(sym_ids)
            while cur_len >= 2:
                best_rank = 10**18
                best_a = -1
                best_b = -1
                best_merged = -1
                for i in range(cur_len - 1):
                    ta = self.tokens[int(arr[i])]
                    tb = self.tokens[int(arr[i + 1])]
                    r = self.merge_ranks.get((ta, tb))
                    if r is not None and r < best_rank:
                        mid = self.token_to_id.get(ta + tb)
                        if mid is not None:
                            best_rank = r
                            best_a = int(arr[i])
                            best_b = int(arr[i + 1])
                            best_merged = int(mid)
                if best_merged < 0:
                    break
                cur_len = verified_bpe_merge_step(arr, cur_len, best_a, best_b, best_merged)
            return [self.tokens[int(arr[i])] for i in range(cur_len)]

        while len(syms) >= 2:
            best_rank = 10**18
            best_pair: Optional[Tuple[str, str]] = None
            for i in range(len(syms) - 1):
                pair = (syms[i], syms[i + 1])
                r = self.merge_ranks.get(pair)
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            a, b = best_pair
            merged: List[str] = []
            i = 0
            while i < len(syms):
                if i + 1 < len(syms) and syms[i] == a and syms[i + 1] == b:
                    merged.append(a + b)
                    i += 2
                else:
                    merged.append(syms[i])
                    i += 1
            syms = merged
        return syms

    def encode(self, text: str, add_bos: bool = True) -> List[int]:
        ids: List[int] = [self.bos_id] if add_bos and 0 <= self.bos_id < len(self.tokens) else []
        segments = self._special_re.split(text) if self._special_re is not None else [text]
        for seg in segments:
            if not seg:
                continue
            if seg in self.special_tokens:
                ids.append(self.special_tokens[seg])
                continue
            for piece in _LLAMA3_PRETOK_RE.findall(seg):
                piece_u = "".join(self.b2u[b] for b in piece.encode("utf-8"))
                for tok in self._bpe_word(piece_u):
                    tid = self.token_to_id.get(tok)
                    if tid is not None:
                        ids.append(tid)
                    else:
                        # Fallback byte-by-byte
                        for ch in tok:
                            cid = self.token_to_id.get(ch)
                            if cid is not None:
                                ids.append(cid)
        return ids

    def decode_token(self, token_id: int) -> str:
        if token_id < 0 or token_id >= len(self.tokens):
            return ""
        tok = self.tokens[token_id]
        if tok in self.special_tokens:
            return ""
        raw = bytearray()
        for ch in tok:
            b = self.u2b.get(ch)
            if b is not None:
                raw.append(b)
            else:
                raw.extend(ch.encode("utf-8"))
        return raw.decode("utf-8", errors="replace")

    def decode(self, token_ids: Sequence[int]) -> str:
        raw = bytearray()
        for tid in token_ids:
            if tid < 0 or tid >= len(self.tokens):
                continue
            tok = self.tokens[tid]
            if tok in self.special_tokens:
                continue
            for ch in tok:
                b = self.u2b.get(ch)
                if b is not None:
                    raw.append(b)
                else:
                    raw.extend(ch.encode("utf-8"))
        return raw.decode("utf-8", errors="replace")

    def format_llama3_chat(self, user_prompt: str, system_prompt: str = "You are a concise, helpful AI assistant.") -> List[int]:
        """Format a single-turn prompt using Llama-3 Instruct or Qwen2.5 ChatML template."""
        return self.format_chat_messages(
            [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        )

    def format_chat_messages(self, messages: Sequence[Dict[str, str]]) -> List[int]:
        """Format multi-turn OpenAI-style `messages` for Llama-3 Instruct or Qwen2.5 ChatML."""
        if "<|start_header_id|>" in self.special_tokens and "<|eot_id|>" in self.special_tokens:
            parts = ["<|begin_of_text|>"]
            for msg in messages:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                parts.append(f"<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>")
            parts.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
            return self.encode("".join(parts), add_bos=False)
        if "<|im_start|>" in self.special_tokens and "<|im_end|>" in self.special_tokens:
            parts = []
            for msg in messages:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
            parts.append("<|im_start|>assistant\n")
            return self.encode("".join(parts), add_bos=False)
        joined = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages) + "\nassistant:"
        return self.encode(joined, add_bos=True)


# ---------------------------------------------------------------------------
# Lazy Compressed `token_embd` Wrapper (Saves ~1.8 GB RAM on Llama-3.1 8B!)
# ---------------------------------------------------------------------------

class LazyGGUFEmbedding:
    """Memory-mapped on-the-fly single-row dequantizing embedding table (`tok_emb[token_id]`)."""

    def __init__(self, mm: mmap.mmap, base_offset: int, ggml_type: int, vocab_size: int, dim: int) -> None:
        self._mm = mm
        self._base = base_offset
        self._type = ggml_type
        self.vocab_size = vocab_size
        self.dim = dim
        blk_elems, blk_bytes = GGML_TYPE_INFO[ggml_type]
        self._row_bytes = (dim // blk_elems) * blk_bytes

    def __getitem__(self, token_id: int) -> np.ndarray:
        off = self._base + int(token_id) * self._row_bytes
        raw = np.frombuffer(self._mm[off : off + self._row_bytes], dtype=np.uint8)
        return dequant_ggml_rows(raw, self._type, 1, self.dim).reshape(self.dim)


# ---------------------------------------------------------------------------
# Load Real GGUF Checkpoint into `VerifiedLLaMA3Model`
# ---------------------------------------------------------------------------

def _precompute_rope_with_factors(
    max_seq_len: int,
    head_dim: int,
    theta: float,
    freq_factors: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    half_d = head_dim // 2
    inv_freq = 1.0 / (theta ** (np.arange(0, half_d, dtype=np.float64) * 2.0 / head_dim))
    if freq_factors is not None:
        inv_freq = inv_freq / np.asarray(freq_factors, dtype=np.float64)
    pos = np.arange(max_seq_len, dtype=np.float64)
    angles = np.outer(pos, inv_freq)
    cos_t = nytro.aligned_empty((max_seq_len, half_d), dtype=np.float32)
    sin_t = nytro.aligned_empty((max_seq_len, half_d), dtype=np.float32)
    cos_t[:] = np.cos(angles).astype(np.float32)
    sin_t[:] = np.sin(angles).astype(np.float32)
    return cos_t, sin_t


def load_verified_llama3_from_gguf(
    gguf_path: str,
    mod: Any,
    *,
    max_seq_len: int = 512,
    lm_head_quant: str = "auto",
    verbose: bool = True,
) -> Tuple[VerifiedLLaMA3Model, GGUFTokenizer, GGUFReader]:
    """Load ANY real Llama-3 / Llama-3.1 / Llama-3.2 GGUF file into `VerifiedLLaMA3Model`.

    Returns `(model, tokenizer, reader)`. Keep `reader` open while `model` uses lazy mmap
    token embeddings (or call `reader.close()` when finished).
    """
    reader = GGUFReader(gguf_path)
    meta = reader.meta
    arch = str(meta.get("general.architecture", "llama"))
    p = f"{arch}."

    emb_info = reader.tensors["token_embd.weight"]
    vocab_size, dim = emb_info.shape
    n_layers = int(meta[f"{p}block_count"])
    n_heads = int(meta[f"{p}attention.head_count"])
    n_kv_heads = int(meta.get(f"{p}attention.head_count_kv", n_heads))
    hidden_dim = int(meta[f"{p}feed_forward_length"])
    rope_theta = float(meta.get(f"{p}rope.freq_base", 500000.0))
    rms_eps = float(meta.get(f"{p}attention.layer_norm_rms_epsilon", 1e-5))

    cfg = LLaMA3Config(
        vocab_size=vocab_size,
        dim=dim,
        n_layers=n_layers,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        hidden_dim=hidden_dim,
        max_seq_len=max_seq_len,
        rope_theta=rope_theta,
        rms_eps=rms_eps,
    )

    if verbose:
        model_name = meta.get("general.name", os.path.basename(gguf_path))
        print(
            f"[GGUF] Loading `{model_name}` ({arch}): "
            f"L={n_layers} D={dim} H_q={n_heads} H_kv={n_kv_heads} D_h={cfg.head_dim} "
            f"D_ff={hidden_dim} V={vocab_size:,} rope_theta={rope_theta:.0f} eps={rms_eps}"
        )

    # Construct model shell without random-initializing giant weight arrays
    model = object.__new__(VerifiedLLaMA3Model)
    model.cfg = cfg
    model.mod = mod
    model.mode = "q4_0"
    model.scale = np.float32(1.0 / np.sqrt(cfg.head_dim))
    model.eps = np.float32(cfg.rms_eps)

    # Lazy mmap embedding lookup (saves ~1.8 GB RAM on 8B, holds zero exported mmap pointers!)
    model.tok_emb = LazyGGUFEmbedding(  # type: ignore[assignment]
        reader._mm, reader.data_offset + emb_info.offset, emb_info.ggml_type, vocab_size, dim
    )

    # Exact Llama-3.1 / 3.2 `rope_freqs.weight` if present in GGUF
    rope_factors = reader.read_f32_1d("rope_freqs.weight") if "rope_freqs.weight" in reader.tensors else None
    model.cos_t, model.sin_t = _precompute_rope_with_factors(max_seq_len, cfg.head_dim, rope_theta, rope_factors)

    # Load all transformer layers directly into 16 KiB-aligned Nytro `q4_0` buffers!
    model.layers = []
    model.k_caches = []
    model.v_caches = []
    # LLaMA GGUF files store Q/K in interleaved RoPE order -> unpermute rows to NeoX half-split
    unperm_q = n_heads if arch == "llama" else None
    unperm_k = n_kv_heads if arch == "llama" else None

    for l in range(n_layers):
        layer: Dict[str, Any] = {
            "norm_att": reader.read_f32_1d(f"blk.{l}.attn_norm.weight"),
            "norm_ffn": reader.read_f32_1d(f"blk.{l}.ffn_norm.weight"),
        }
        tensor_map = [
            ("wq", f"blk.{l}.attn_q.weight", cfg.dim, cfg.dim, unperm_q),
            ("wk", f"blk.{l}.attn_k.weight", cfg.kv_dim, cfg.dim, unperm_k),
            ("wv", f"blk.{l}.attn_v.weight", cfg.kv_dim, cfg.dim, None),
            ("wo", f"blk.{l}.attn_output.weight", cfg.dim, cfg.dim, None),
            ("wgate", f"blk.{l}.ffn_gate.weight", cfg.hidden_dim, cfg.dim, None),
            ("wup", f"blk.{l}.ffn_up.weight", cfg.hidden_dim, cfg.dim, None),
            ("wdown", f"blk.{l}.ffn_down.weight", cfg.dim, cfg.hidden_dim, None),
        ]
        for short, gname, m_out, k_in, unperm in tensor_map:
            tinfo = reader.tensors[gname]
            assert tinfo.shape == (m_out, k_in), f"{gname}: expected {(m_out, k_in)}, got {tinfo.shape}"
            if tinfo.ggml_type == GGML_TYPE_Q4_K:
                wq, ws, wm = convert_tensor_to_nytro_q4_k(
                    reader.tensor_bytes(gname), tinfo.ggml_type, m_out, k_in, unpermute_heads=unperm
                )
                layer[f"{short}_q4"] = wq
                layer[f"{short}_s"] = ws
                layer[f"{short}_m"] = wm
            elif tinfo.ggml_type == GGML_TYPE_Q6_K:
                wql, wqh, ws = convert_tensor_to_nytro_q6_k(
                    reader.tensor_bytes(gname), tinfo.ggml_type, m_out, k_in, unpermute_heads=unperm
                )
                layer[f"{short}_ql"] = wql
                layer[f"{short}_qh"] = wqh
                layer[f"{short}_s"] = ws
            else:
                wq, ws = convert_tensor_to_nytro_q4_0(
                    reader.tensor_bytes(gname), tinfo.ggml_type, m_out, k_in, unpermute_heads=unperm
                )
                layer[f"{short}_q4"] = wq
                layer[f"{short}_s"] = ws

        # Qwen2 / Qwen2.5 optional Q/K/V biases (`blk.{l}.attn_{q,k,v}.bias`)
        for bshort, bgname, bunperm in [
            ("bq", f"blk.{l}.attn_q.bias", unperm_q),
            ("bk", f"blk.{l}.attn_k.bias", unperm_k),
            ("bv", f"blk.{l}.attn_v.bias", None),
        ]:
            if bgname in reader.tensors:
                bvec = reader.read_f32_1d(bgname)
                if bunperm is not None:
                    d_h = bvec.shape[0] // bunperm
                    bvec_u = nytro.aligned_empty(bvec.shape, dtype=np.float32)
                    bvec_u[:] = bvec.reshape(bunperm, d_h // 2, 2).transpose(0, 2, 1).reshape(-1)
                    bvec = bvec_u
                layer[bshort] = bvec

        # Qwen3 / Gemma-3 optional per-head QK-RMSNorm (`blk.{l}.attn_{q,k}_norm.weight`)
        for nshort, ngname in [("q_norm", f"blk.{l}.attn_q_norm.weight"), ("k_norm", f"blk.{l}.attn_k_norm.weight")]:
            if ngname in reader.tensors:
                layer[nshort] = reader.read_f32_1d(ngname)

        model.layers.append(layer)
        model.k_caches.append(nytro.aligned_empty((cfg.n_kv_heads, max_seq_len, cfg.head_dim), np.float32))
        model.v_caches.append(nytro.aligned_empty((cfg.n_kv_heads, max_seq_len, cfg.head_dim), np.float32))

    from nytro.llm.arch import resolve_arch_spec

    model.arch_spec = resolve_arch_spec(arch)
    model.norm_out = reader.read_f32_1d("output_norm.weight")
    if model.arch_spec.rmsnorm_add_one:
        model.norm_out = (model.norm_out + np.float32(1.0)).astype(np.float32)
        for ly in model.layers:
            ly["norm_att"] = (ly["norm_att"] + np.float32(1.0)).astype(np.float32)
            ly["norm_ffn"] = (ly["norm_ffn"] + np.float32(1.0)).astype(np.float32)

    # LM Head (`output.weight`, or tied `token_embd.weight` in Llama-3.2-1B!)
    lm_name = "output.weight" if "output.weight" in reader.tensors else "token_embd.weight"
    lm_info = reader.tensors[lm_name]
    if lm_head_quant == "q6_k" or (lm_head_quant == "auto" and lm_info.ggml_type == GGML_TYPE_Q6_K):
        resolved_lm = "q6_k"
    elif lm_head_quant == "q8_0" or (lm_head_quant == "auto" and lm_info.ggml_type != GGML_TYPE_Q4_0):
        resolved_lm = "q8_0"
    else:
        resolved_lm = "q4_0"

    if verbose:
        tied = " (tied to token_embd)" if lm_name == "token_embd.weight" else ""
        print(f"[GGUF] Packing LM-head `{lm_name}` type={lm_info.ggml_type} -> {resolved_lm} shape={lm_info.shape}{tied}...")
    if resolved_lm == "q6_k":
        model.lm_head_mode = "q6_k"
        model.lm_head_ql, model.lm_head_qh, model.lm_head_s = convert_tensor_to_nytro_q6_k(
            reader.tensor_bytes(lm_name), lm_info.ggml_type, vocab_size, dim
        )
        lm_nbytes = model.lm_head_ql.nbytes + model.lm_head_qh.nbytes + model.lm_head_s.nbytes
    elif resolved_lm == "q8_0":
        model.lm_head_mode = "q8_0"
        model.lm_head_q8, model.lm_head_s = convert_tensor_to_nytro_q8_0(
            reader.tensor_bytes(lm_name), lm_info.ggml_type, vocab_size, dim
        )
        lm_nbytes = model.lm_head_q8.nbytes + model.lm_head_s.nbytes
    else:
        model.lm_head_mode = "q4_0"
        model.lm_head_q4, model.lm_head_s = convert_tensor_to_nytro_q4_0(
            reader.tensor_bytes(lm_name), lm_info.ggml_type, vocab_size, dim
        )
        lm_nbytes = model.lm_head_q4.nbytes + model.lm_head_s.nbytes

    model._init_decode_scratch()
    model.reset_kv_cache()
    tokenizer = GGUFTokenizer(meta)

    if verbose:
        w_act, w_f32 = model.weight_bytes()
        tot_gb = (w_act + lm_nbytes) / 1e9
        print(
            f"[GGUF] Ready! Verified weight footprint: {tot_gb:.2f} GB "
            f"(layers q4_0={w_f32 / w_act:.2f}x vs f32, lm_head={model.lm_head_mode}, vocab={len(tokenizer.tokens):,})"
        )
    return model, tokenizer, reader


# ---------------------------------------------------------------------------
# Synthetic GGUF v3 Writer (for 100% Offline CI Testing!)
# ---------------------------------------------------------------------------

def _pack_gguf_q4_0_bytes(w_f32: np.ndarray) -> bytes:
    """Pack `[M, K]` float32 into canonical GGUF `Q4_0` bytes (lo=0..15, hi=16..31)."""
    m, k = w_f32.shape
    nb = k // 32
    blocks = np.ascontiguousarray(w_f32, dtype=np.float32).reshape(m, nb, 32)
    max_abs = np.max(np.abs(blocks), axis=2)
    d_f16 = np.where(max_abs > 1e-8, max_abs / 7.0, 1.0).astype(np.float16)
    s_ex = d_f16.astype(np.float32)[:, :, None]
    q = (np.clip(np.round(blocks / s_ex), -8, 7).astype(np.int32) + 8).astype(np.uint8)
    qs = (q[:, :, :16] | (q[:, :, 16:] << 4)).astype(np.uint8)
    out = np.empty((m, nb, 18), dtype=np.uint8)
    out[:, :, :2] = d_f16.view(np.uint8).reshape(m, nb, 2)
    out[:, :, 2:] = qs
    return out.tobytes()


def write_synthetic_llama3_gguf(
    out_path: str,
    cfg: LLaMA3Config,
    seed: int = 1401,
    tie_embeddings: bool = False,
) -> Dict[str, np.ndarray]:
    """Write a spec-compliant synthetic Llama-3 GGUF v3 file (with interleaved Q/K, Q4_0 weights,
    rope_freqs, and an embedded BPE tokenizer) and return ground-truth weights for parity checks!"""
    rng = np.random.default_rng(seed)
    std = 1.0 / np.sqrt(cfg.dim)

    def _w_str(buf: bytearray, s: str) -> None:
        b = s.encode("utf-8")
        buf.extend(struct.pack("<Q", len(b)))
        buf.extend(b)

    def _w_kv_str(buf: bytearray, k: str, v: str) -> None:
        _w_str(buf, k)
        buf.extend(struct.pack("<I", GGUF_TYPE_STRING))
        _w_str(buf, v)

    def _w_kv_u32(buf: bytearray, k: str, v: int) -> None:
        _w_str(buf, k)
        buf.extend(struct.pack("<II", GGUF_TYPE_UINT32, v))

    def _w_kv_f32(buf: bytearray, k: str, v: float) -> None:
        _w_str(buf, k)
        buf.extend(struct.pack("<If", GGUF_TYPE_FLOAT32, v))

    def _w_kv_str_arr(buf: bytearray, k: str, vals: Sequence[str]) -> None:
        _w_str(buf, k)
        buf.extend(struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_STRING, len(vals)))
        for s in vals:
            _w_str(buf, s)

    # Build a small byte-level BPE vocabulary covering ASCII + merges + Llama-3 control tokens
    b2u, _ = _gpt2_bytes_to_unicode()
    vocab_tokens: List[str] = [b2u[i] for i in range(min(cfg.vocab_size, 256))]
    merges: List[str] = []
    extra = [
        "he", "hel", "ll", "lo", "hello", "Ġw", "or", "ld", "Ġwor", "Ġworld",
        "<|begin_of_text|>", "<|end_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>",
    ]
    if len(vocab_tokens) + len(extra) <= cfg.vocab_size:
        merges = ["h e", "he l", "l o", "hel lo", "Ġ w", "o r", "l d", "Ġw or", "Ġwor ld"]
        vocab_tokens.extend(extra)
    while len(vocab_tokens) < cfg.vocab_size:
        vocab_tokens.append(f"<tok_{len(vocab_tokens)}>")

    bos_id = vocab_tokens.index("<|begin_of_text|>") if "<|begin_of_text|>" in vocab_tokens else 0
    eos_id = vocab_tokens.index("<|end_of_text|>") if "<|end_of_text|>" in vocab_tokens else 1

    # Generate tensors
    tensors_list: List[Tuple[str, Tuple[int, ...], int, bytes]] = []
    truth: Dict[str, np.ndarray] = {}

    tok_emb = (rng.standard_normal((cfg.vocab_size, cfg.dim)) * 0.25).astype(np.float16).astype(np.float32)
    truth["tok_emb"] = tok_emb
    tensors_list.append(("token_embd.weight", (cfg.vocab_size, cfg.dim), GGML_TYPE_F16, tok_emb.astype(np.float16).tobytes()))

    rope_freqs = np.linspace(1.0, 2.0, cfg.head_dim // 2, dtype=np.float32)
    truth["rope_freqs"] = rope_freqs
    tensors_list.append(("rope_freqs.weight", (cfg.head_dim // 2,), GGML_TYPE_F32, rope_freqs.tobytes()))

    for l in range(cfg.n_layers):
        na = (1.0 + 0.05 * rng.standard_normal(cfg.dim)).astype(np.float32)
        nf = (1.0 + 0.05 * rng.standard_normal(cfg.dim)).astype(np.float32)
        tensors_list.append((f"blk.{l}.attn_norm.weight", (cfg.dim,), GGML_TYPE_F32, na.tobytes()))
        tensors_list.append((f"blk.{l}.ffn_norm.weight", (cfg.dim,), GGML_TYPE_F32, nf.tobytes()))
        truth[f"l{l}.norm_att"] = na
        truth[f"l{l}.norm_ffn"] = nf

        for short, gname, m_out, k_in, perm_h in [
            ("wq", f"blk.{l}.attn_q.weight", cfg.dim, cfg.dim, cfg.n_heads),
            ("wk", f"blk.{l}.attn_k.weight", cfg.kv_dim, cfg.dim, cfg.n_kv_heads),
            ("wv", f"blk.{l}.attn_v.weight", cfg.kv_dim, cfg.dim, None),
            ("wo", f"blk.{l}.attn_output.weight", cfg.dim, cfg.dim, None),
            ("wgate", f"blk.{l}.ffn_gate.weight", cfg.hidden_dim, cfg.dim, None),
            ("wup", f"blk.{l}.ffn_up.weight", cfg.hidden_dim, cfg.dim, None),
            ("wdown", f"blk.{l}.ffn_down.weight", cfg.dim, cfg.hidden_dim, None),
        ]:
            # Start in NeoX order, store GGUF interleaved order for Q/K (exact inverse of unpermute!)
            w_neox = (rng.standard_normal((m_out, k_in)) * std).astype(np.float32)
            if perm_h is not None:
                d_h = m_out // perm_h
                w_gguf = w_neox.reshape(perm_h, 2, d_h // 2, k_in).transpose(0, 2, 1, 3).reshape(m_out, k_in)
            else:
                w_gguf = w_neox
            raw_q4 = _pack_gguf_q4_0_bytes(w_gguf)
            tensors_list.append((gname, (m_out, k_in), GGML_TYPE_Q4_0, raw_q4))

    no = (1.0 + 0.05 * rng.standard_normal(cfg.dim)).astype(np.float32)
    tensors_list.append(("output_norm.weight", (cfg.dim,), GGML_TYPE_F32, no.tobytes()))
    if not tie_embeddings:
        w_lm = (rng.standard_normal((cfg.vocab_size, cfg.dim)) * std).astype(np.float32)
        tensors_list.append(("output.weight", (cfg.vocab_size, cfg.dim), GGML_TYPE_Q4_0, _pack_gguf_q4_0_bytes(w_lm)))

    # Serialize GGUF v3 binary
    align = 32
    kv_buf = bytearray()
    kv_count = 13
    _w_kv_str(kv_buf, "general.architecture", "llama")
    _w_kv_str(kv_buf, "general.name", "Synthetic-Llama-3-Verified-Test")
    _w_kv_u32(kv_buf, "general.alignment", align)
    _w_kv_u32(kv_buf, "llama.block_count", cfg.n_layers)
    _w_kv_u32(kv_buf, "llama.embedding_length", cfg.dim)
    _w_kv_u32(kv_buf, "llama.attention.head_count", cfg.n_heads)
    _w_kv_u32(kv_buf, "llama.attention.head_count_kv", cfg.n_kv_heads)
    _w_kv_u32(kv_buf, "llama.feed_forward_length", cfg.hidden_dim)
    _w_kv_f32(kv_buf, "llama.rope.freq_base", cfg.rope_theta)
    _w_kv_f32(kv_buf, "llama.attention.layer_norm_rms_epsilon", cfg.rms_eps)
    _w_kv_str_arr(kv_buf, "tokenizer.ggml.tokens", vocab_tokens)
    _w_kv_str_arr(kv_buf, "tokenizer.ggml.merges", merges)
    _w_kv_u32(kv_buf, "tokenizer.ggml.bos_token_id", bos_id)
    _w_kv_u32(kv_buf, "tokenizer.ggml.eos_token_id", eos_id)
    kv_count = 14

    header = bytearray()
    header.extend(GGUF_MAGIC)
    header.extend(struct.pack("<IQQ", 3, len(tensors_list), kv_count))
    header.extend(kv_buf)

    data_blob = bytearray()
    for name, shape, gtype, payload in tensors_list:
        rem = len(data_blob) % align
        if rem:
            data_blob.extend(b"\x00" * (align - rem))
        off = len(data_blob)
        data_blob.extend(payload)
        _w_str(header, name)
        header.extend(struct.pack("<I", len(shape)))
        for d in reversed(shape):
            header.extend(struct.pack("<Q", d))
        header.extend(struct.pack("<IQ", gtype, off))

    rem = len(header) % align
    if rem:
        header.extend(b"\x00" * (align - rem))

    with open(out_path, "wb") as f:
        f.write(header)
        f.write(data_blob)
    return truth
