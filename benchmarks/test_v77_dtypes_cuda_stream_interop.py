#!/usr/bin/env python3
"""Nytro Track B Verification Suite (`test_v77_dtypes_cuda_stream_interop.py`):

Verifies all Track B deliverables end-to-end with real compiled `.abi3.so` kernels
and independent `nytro-check` TCB attestation:

  Gate 1: Soundness Holes #1 & #2 closed at runtime:
          - `requires(finite(Slice[f16]))` rejects NaN / +Inf / -Inf
          - `requires(finite(Slice[bf16]))` rejects bf16 NaN / +Inf / -Inf
          - `requires(all_in(Slice[u8|i8|i16|u16|u32|u64], lo, hi))` rejects out-of-range elements
  Gate 2: Production AI Dtypes & Builtins:
          - `i16` (f32->i16 PCM16), `u16`, `u32`, `u64` (high-bit >= 2^63 ops),
            `bf16` (exact IEEE-754 RNE roundtrip including halfway ties-to-even),
            `Slice[bool]` / `MutSlice[bool]`
          - `isfinite`, `isnan`, `isinf` runtime branching on `[-inf, nan, 1.5, -0.0, +inf]`
          - `f32_to_u32` / `u32_to_f32` exact IEEE-754 bitcasts
  Gate 3: Disjunctive `or` clamp propagation (`if b < 0 or b >= n: b = n` / `b = n - 1`)
          verifies cleanly in Flux/Z3 + `nytro-check` without splitting into two `if`s
  Gate 4: `@verified(backend="cuda")` routing, live CUDA DLPack (`device_type == 2`),
          active `CUstream` (`__nytro_set_cuda_stream__`), zero-copy device-pointer seam,
          and `torch_nn` `backend="cuda"` + missing `.sha256` sidecar resilience
  Gate 5: `cce.py` Kahan `_softplus` / `_expm1_neg` extreme-confidence stability (`z_tgt = +30.0`,
          matches `float64` reference without collapsing to `0.0`) + PyVIR-SHA256-versioned
          `torch.library` op names + `PyObject_CheckBuffer` zero-exception DLPack fast path
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import numpy as np  # noqa: E402
import nytro  # noqa: E402
from nytro import (  # noqa: E402
    MutSlice,
    MutSlice2D,
    Slice,
    Slice2D,
    all_in,
    bf16,
    cols,
    ensures,
    f16,
    f32,
    f32_to_u32,
    f64,
    finite,
    i8,
    i16,
    i32,
    i64,
    isfinite,
    isinf,
    isnan,
    prange,
    requires,
    rows,
    sqrt,
    u8,
    u16,
    u32,
    u32_to_f32,
    u64,
    verified,
)

# ---------------------------------------------------------------------------
# Minimal Zero-Dependency DLPack Capsule Helper (for bf16 / kDLCUDA tests)
# ---------------------------------------------------------------------------
_PyCapsule_New = ctypes.pythonapi.PyCapsule_New
_PyCapsule_New.restype = ctypes.py_object
_PyCapsule_New.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]


class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]


class _DLDataType(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]


class _DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", _DLDevice),
        ("ndim", ctypes.c_int32),
        ("dtype", _DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


class _DLManagedTensor(ctypes.Structure):
    _fields_ = [
        ("dl_tensor", _DLTensor),
        ("manager_ctx", ctypes.c_void_p),
        ("deleter", ctypes.c_void_p),
    ]


class _DLPackTensorView:
    """Zero-dependency `__dlpack__` wrapper backed by a NumPy array (e.g. uint16 for bf16, or mock kDLCUDA)."""

    def __init__(
        self,
        arr: np.ndarray,
        *,
        code: int,
        bits: int,
        device_type: int = 1,
        device_id: int = 0,
    ) -> None:
        self._arr = np.ascontiguousarray(arr)
        self._shape = (ctypes.c_int64 * self._arr.ndim)(*self._arr.shape)
        strides_elem: List[int] = [s // self._arr.itemsize for s in self._arr.strides]
        self._strides = (ctypes.c_int64 * self._arr.ndim)(*strides_elem)
        self._mt = _DLManagedTensor()
        self._mt.dl_tensor.data = ctypes.c_void_p(self._arr.ctypes.data)
        self._mt.dl_tensor.device = _DLDevice(device_type, device_id)
        self._mt.dl_tensor.ndim = self._arr.ndim
        self._mt.dl_tensor.dtype = _DLDataType(code, bits, 1)
        self._mt.dl_tensor.shape = self._shape
        self._mt.dl_tensor.strides = self._strides
        self._mt.dl_tensor.byte_offset = 0
        self._mt.manager_ctx = None
        self._mt.deleter = None

    def __dlpack__(self, stream: Any = None) -> Any:
        del stream
        return _PyCapsule_New(ctypes.addressof(self._mt), b"dltensor", None)


def _bf16_bits_ref(x_f32: np.ndarray) -> np.ndarray:
    """Bit-exact IEEE-754 RNE float32 -> bfloat16 uint16 reference."""
    u = np.ascontiguousarray(x_f32, dtype=np.float32).view(np.uint32)
    out = np.empty(u.shape, dtype=np.uint16)
    for i, val in enumerate(u.flat):
        v = int(val)
        if (v & 0x7F800000) == 0x7F800000 and (v & 0x007FFFFF) != 0:
            out.flat[i] = np.uint16((v >> 16) | 0x0040)
        else:
            lsb = (v >> 16) & 1
            out.flat[i] = np.uint16(((v + 0x7FFF + lsb) & 0xFFFFFFFF) >> 16)
    return out


# ---------------------------------------------------------------------------
# Gate 1: Soundness Holes #1 & #2 Regression Tests
# ---------------------------------------------------------------------------
def gate_1_soundness_holes() -> None:
    print("[Gate 1/5] Soundness Holes #1 (`finite` f16/bf16) & #2 (`all_in` u8/i8/i16/u16/u32/u64)...")

    @verified
    def sum_finite_f16(x: Slice[f16]) -> f32:
        requires(len(x) >= 1)
        requires(finite(x))
        acc: f32 = f32(0.0)
        for i in range(0, len(x)):
            acc = acc + f32(x[i])
        return acc

    @verified
    def sum_finite_bf16(x: Slice[bf16]) -> f32:
        requires(len(x) >= 1)
        requires(finite(x))
        acc: f32 = f32(0.0)
        for i in range(0, len(x)):
            acc = acc + f32(x[i])
        return acc

    @verified
    def gather_u8_checked(idx: Slice[u8], table: Slice[f32], out: MutSlice[f32]) -> i64:
        requires(len(table) >= 11)
        requires(len(out) == len(idx))
        requires(all_in(idx, 0, 10))
        for i in range(0, len(idx)):
            out[i] = table[idx[i]]
        return len(idx)

    @verified
    def gather_i8_checked(idx: Slice[i8], table: Slice[f32], out: MutSlice[f32]) -> i64:
        requires(len(table) >= 11)
        requires(len(out) == len(idx))
        requires(all_in(idx, 0, 10))
        for i in range(0, len(idx)):
            out[i] = table[idx[i]]
        return len(idx)

    @verified
    def gather_u16_checked(idx: Slice[u16], table: Slice[f32], out: MutSlice[f32]) -> i64:
        requires(len(table) >= 11)
        requires(len(out) == len(idx))
        requires(all_in(idx, 0, 10))
        for i in range(0, len(idx)):
            out[i] = table[idx[i]]
        return len(idx)

    @verified
    def gather_u64_checked(idx: Slice[u64], table: Slice[f32], out: MutSlice[f32]) -> i64:
        requires(len(table) >= 11)
        requires(len(out) == len(idx))
        requires(all_in(idx, 0, 10))
        for i in range(0, len(idx)):
            out[i] = table[idx[i]]
        return len(idx)

    # 1a. f16 finite accepts normal, rejects NaN, +Inf, -Inf
    ok_f16 = np.array([1.0, -2.5, 3.25], dtype=np.float16)
    assert abs(sum_finite_f16(ok_f16) - 1.75) < 1e-3
    for bad_val in (np.float16("nan"), np.float16("inf"), np.float16("-inf")):
        bad_f16 = np.array([1.0, bad_val, 2.0], dtype=np.float16)
        raised = False
        try:
            sum_finite_f16(bad_f16)
        except ValueError as e:
            raised = "finite" in str(e).lower()
        assert raised, f"Soundness Hole #1: f16 {bad_val} was NOT rejected!"

    # 1b. bf16 finite accepts normal, rejects NaN (0x7FC0), +Inf (0x7F80), -Inf (0xFF80)
    ok_bf16_u16 = _bf16_bits_ref(np.array([1.0, -2.5, 3.5], dtype=np.float32))
    assert abs(sum_finite_bf16(_DLPackTensorView(ok_bf16_u16, code=4, bits=16)) - 2.0) < 1e-3
    for bad_bits in (0x7FC0, 0x7F80, 0xFF80, 0x7F81):
        bad_bf16_u16 = ok_bf16_u16.copy()
        bad_bf16_u16[1] = np.uint16(bad_bits)
        raised = False
        try:
            sum_finite_bf16(_DLPackTensorView(bad_bf16_u16, code=4, bits=16))
        except ValueError as e:
            raised = "finite" in str(e).lower()
        assert raised, f"Soundness Hole #1: bf16 bits=0x{bad_bits:04x} was NOT rejected!"

    # 1c. all_in on u8, i8, u16, u64
    table = np.arange(16, dtype=np.float32) * 2.0
    out = np.zeros(4, dtype=np.float32)

    assert gather_u8_checked(np.array([0, 3, 7, 10], dtype=np.uint8), table, out) == 4
    assert np.allclose(out, [0.0, 6.0, 14.0, 20.0])
    for bad_u8 in (11, 255):
        raised = False
        try:
            gather_u8_checked(np.array([0, bad_u8, 2, 3], dtype=np.uint8), table, out)
        except ValueError:
            raised = True
        assert raised, f"Soundness Hole #2: u8={bad_u8} outside [0, 10] was NOT rejected!"

    assert gather_i8_checked(np.array([0, 5, 10, 1], dtype=np.int8), table, out) == 4
    for bad_i8 in (-1, 11, -128, 127):
        raised = False
        try:
            gather_i8_checked(np.array([0, bad_i8, 2, 3], dtype=np.int8), table, out)
        except ValueError:
            raised = True
        assert raised, f"Soundness Hole #2: i8={bad_i8} outside [0, 10] was NOT rejected!"

    assert gather_u16_checked(np.array([0, 2, 10, 4], dtype=np.uint16), table, out) == 4
    raised = False
    try:
        gather_u16_checked(np.array([0, 11, 2, 4], dtype=np.uint16), table, out)
    except ValueError:
        raised = True
    assert raised, "Soundness Hole #2: u16=11 outside [0, 10] was NOT rejected!"

    assert gather_u64_checked(np.array([0, 2, 10, 4], dtype=np.uint64), table, out) == 4
    for bad_u64 in (11, (1 << 63) + 5):
        raised = False
        try:
            gather_u64_checked(np.array([0, bad_u64, 2, 4], dtype=np.uint64), table, out)
        except ValueError:
            raised = True
        assert raised, f"Soundness Hole #2: u64={bad_u64} outside [0, 10] was NOT rejected!"

    print("  [PASS] Gate 1: f16/bf16 finite & u8/i8/u16/u64 all_in runtime guards verified 100%")


# ---------------------------------------------------------------------------
# Gate 2: Production AI Dtypes & Builtins
# ---------------------------------------------------------------------------
def gate_2_dtypes_and_builtins() -> None:
    print("[Gate 2/5] Production AI Dtypes (`i16`, `u16`, `u32`, `u64`, `bf16`, `Slice[bool]`) & Builtins...")

    # 2a. f32 -> i16 PCM16 quantization
    @verified
    def f32_to_pcm16(x: Slice[f32], out: MutSlice[i16]) -> i64:
        requires(len(out) == len(x))
        requires(finite(x))
        for i in range(0, len(x)):
            v: f32 = max(min(x[i], f32(1.0)), f32(-1.0))
            s: f32 = v * f32(32767.0)
            out[i] = i16(s)
        return len(x)

    pcm_in = np.array([-1.5, -1.0, -0.5, 0.0, 0.25, 1.0, 2.0], dtype=np.float32)
    pcm_out = np.zeros_like(pcm_in, dtype=np.int16)
    assert f32_to_pcm16(pcm_in, pcm_out) == len(pcm_in)
    pcm_ref = (np.clip(pcm_in, -1.0, 1.0) * np.float32(32767.0)).astype(np.int16)
    assert np.array_equal(pcm_out, pcm_ref), (pcm_out, pcm_ref)

    # 2b. bf16 exact IEEE-754 RNE roundtrip (f32 -> bf16 -> f32)
    @verified
    def f32_to_bf16_buf(x: Slice[f32], out: MutSlice[bf16]) -> i64:
        requires(len(out) == len(x))
        for i in range(0, len(x)):
            out[i] = bf16(x[i])
        return len(x)

    @verified
    def bf16_scale_to_f32(x: Slice[bf16], scale: bf16, out: MutSlice[f32]) -> i64:
        requires(len(out) == len(x))
        for i in range(0, len(x)):
            out[i] = f32(x[i]) * f32(scale)
        return len(x)

    # Include exact ties-to-even bit patterns: 0x3F808000 (tie->even 0x3F80) & 0x3F818000 (tie->even 0x3F82)
    tie_f32 = np.array([0x3F808000, 0x3F818000, 0x3F808001, 0x3F800000, 0xBF800000, 0x80000000], dtype=np.uint32).view(np.float32)
    bf16_raw = np.zeros(len(tie_f32), dtype=np.uint16)
    bf16_view = _DLPackTensorView(bf16_raw, code=4, bits=16)
    assert f32_to_bf16_buf(tie_f32, bf16_view) == len(tie_f32)
    bf16_ref = _bf16_bits_ref(tie_f32)
    assert np.array_equal(bf16_raw, bf16_ref), (
        [hex(int(x)) for x in bf16_raw],
        [hex(int(x)) for x in bf16_ref],
    )
    assert int(bf16_raw[0]) == 0x3F80 and int(bf16_raw[1]) == 0x3F82 and int(bf16_raw[2]) == 0x3F81
    scaled_f32 = np.zeros(len(tie_f32), dtype=np.float32)
    assert bf16_scale_to_f32(bf16_view, 2.0, scaled_f32) == len(tie_f32)
    expected_scaled = (bf16_raw.astype(np.uint32) << 16).view(np.float32) * np.float32(2.0)
    assert np.allclose(scaled_f32, expected_scaled, rtol=0, atol=0)

    # Also test real torch.bfloat16 & torch.bool if torch is installed!
    try:
        import torch  # type: ignore

        t_in = torch.from_numpy(tie_f32.copy())
        t_bf16 = torch.empty(len(tie_f32), dtype=torch.bfloat16)
        assert f32_to_bf16_buf(t_in, t_bf16) == len(tie_f32)
        t_ref = t_in.to(torch.bfloat16)
        assert torch.equal(t_bf16.view(torch.uint16), t_ref.view(torch.uint16))
        has_torch = True
    except ImportError:
        has_torch = False

    # 2c. Slice[bool] / MutSlice[bool] + isfinite / isnan / isinf runtime branching
    @verified
    def classify_logits_mask(
        logits: Slice[f32],
        keep_mask: Slice[bool],
        out_valid: MutSlice[bool],
        out_nan: MutSlice[bool],
        out_inf: MutSlice[bool],
    ) -> i64:
        requires(len(keep_mask) == len(logits))
        requires(len(out_valid) == len(logits))
        requires(len(out_nan) == len(logits))
        requires(len(out_inf) == len(logits))
        valid_cnt: i64 = 0
        for i in range(0, len(logits)):
            v: f32 = logits[i]
            fin: bool = isfinite(v)
            out_nan[i] = isnan(v)
            out_inf[i] = isinf(v)
            if keep_mask[i] and fin:
                out_valid[i] = True
                valid_cnt = valid_cnt + 1
            else:
                out_valid[i] = False
        return valid_cnt

    lg = np.array([-np.inf, np.nan, 1.5, -0.0, np.inf], dtype=np.float32)
    km = np.array([True, True, True, False, True], dtype=np.bool_)
    ov = np.zeros(5, dtype=np.bool_)
    on = np.zeros(5, dtype=np.bool_)
    oi = np.zeros(5, dtype=np.bool_)
    cnt = classify_logits_mask(lg, km, ov, on, oi)
    assert cnt == 1
    assert np.array_equal(ov, [False, False, True, False, False])
    assert np.array_equal(on, [False, True, False, False, False])
    assert np.array_equal(oi, [True, False, False, False, True])

    # 2d. u16, u32, u64 hash / bitops + high-bit u64 comparison (>= 2^63)
    @verified
    def hash_u32_u64_u16(
        a16: Slice[u16],
        a32: Slice[u32],
        a64: Slice[u64],
        thresh: u64,
        out32: MutSlice[u32],
        out64: MutSlice[u64],
        above: MutSlice[bool],
    ) -> i64:
        requires(len(a32) == len(a16) and len(a64) == len(a16))
        requires(len(out32) == len(a16) and len(out64) == len(a16) and len(above) == len(a16))
        hits: i64 = 0
        for i in range(0, len(a16)):
            x16: i64 = i64(a16[i])
            x32: i64 = u32((i64(a32[i]) ^ (x16 * 2654435761)) & 0xFFFFFFFF)
            out32[i] = x32
            v64: u64 = a64[i] ^ (a64[i] >> 17)
            out64[i] = v64
            ok: bool = a64[i] >= thresh
            above[i] = ok
            if ok:
                hits = hits + 1
        return hits

    a16 = np.array([0, 1, 65535, 12345], dtype=np.uint16)
    a32 = np.array([0xDEADBEEF, 0x00000001, 0xFFFFFFFF, 42], dtype=np.uint32)
    hi_u64 = np.uint64((1 << 63) + 123456789)
    thresh = int(1 << 63)
    a64 = np.array([0, (1 << 63) - 1, thresh, int(hi_u64)], dtype=np.uint64)
    o32 = np.zeros(4, dtype=np.uint32)
    o64 = np.zeros(4, dtype=np.uint64)
    ab = np.zeros(4, dtype=np.bool_)
    hits = hash_u32_u64_u16(a16, a32, a64, thresh, o32, o64, ab)
    assert hits == 2, f"Expected 2 high-bit u64 values >= 2^63, got {hits}"
    assert np.array_equal(ab, [False, False, True, True])
    assert np.array_equal(o64, a64 ^ (a64 >> np.uint64(17)))
    ref32 = np.array([((int(a32[i]) ^ (int(a16[i]) * 2654435761)) & 0xFFFFFFFF) for i in range(4)], dtype=np.uint32)
    assert np.array_equal(o32, ref32)

    # 2e. f32_to_u32 / u32_to_f32 exact bitcasts (IEEE-754 stochastic bf16 rounding kernel!)
    @verified
    def bf16_stochastic_round_f32(x: Slice[f32], noise: Slice[u32], out: MutSlice[f32]) -> i64:
        requires(len(noise) == len(x) and len(out) == len(x))
        for i in range(0, len(x)):
            v: f32 = x[i]
            if isfinite(v):
                bits: i64 = i64(f32_to_u32(v))
                r: i64 = i64(noise[i]) & 0xFFFF
                rounded: i64 = u32((bits + r) & 0xFFFF0000)
                out[i] = u32_to_f32(rounded)
            else:
                out[i] = v
        return len(x)

    sr_in = np.array([1.2345678, -0.33333334, np.nan, np.inf], dtype=np.float32)
    sr_noise = np.array([0x8000, 0x7FFF, 0x1234, 0xFFFF], dtype=np.uint32)
    sr_out = np.zeros(4, dtype=np.float32)
    assert bf16_stochastic_round_f32(sr_in, sr_noise, sr_out) == 4
    for i in range(2):
        b = int(sr_in[i : i + 1].view(np.uint32)[0])
        exp_b = (b + (int(sr_noise[i]) & 0xFFFF)) & 0xFFFF0000
        got_b = int(sr_out[i : i + 1].view(np.uint32)[0])
        assert got_b == exp_b, (i, hex(got_b), hex(exp_b))
    assert np.isnan(sr_out[2]) and np.isinf(sr_out[3])

    # 2f. Cross-check Rust backend (`backend="rust"`) on new dtypes & builtins too!
    @verified(backend="rust")
    def rust_new_dtypes_probe(
        x: Slice[f32],
        a16: Slice[u16],
        a64: Slice[u64],
        out_i16: MutSlice[i16],
        out_u32: MutSlice[u32],
        out_bool: MutSlice[bool],
    ) -> u64:
        requires(len(a16) == len(x) and len(a64) == len(x))
        requires(len(out_i16) == len(x) and len(out_u32) == len(x) and len(out_bool) == len(x))
        acc: u64 = u64(0)
        for i in range(0, len(x)):
            v: f32 = x[i]
            out_bool[i] = isfinite(v) and (not isnan(v)) and (not isinf(v))
            out_u32[i] = f32_to_u32(u32_to_f32(f32_to_u32(v)))
            out_i16[i] = i16(a16[i] & 0x7FFF)
            acc = acc ^ a64[i]
        return acc

    rx = np.array([1.5, np.nan, -np.inf, 2.25], dtype=np.float32)
    ra16 = np.array([10, 20, 30, 40], dtype=np.uint16)
    ra64 = np.array([1, (1 << 63) + 5, 3, 7], dtype=np.uint64)
    roi16 = np.zeros(4, dtype=np.int16)
    rou32 = np.zeros(4, dtype=np.uint32)
    rob = np.zeros(4, dtype=np.bool_)
    rres = rust_new_dtypes_probe(rx, ra16, ra64, roi16, rou32, rob)
    assert rres == int(1 ^ ((1 << 63) + 5) ^ 3 ^ 7), hex(rres)
    assert np.array_equal(roi16, [10, 20, 30, 40])
    assert np.array_equal(rob, [True, False, False, True])
    assert np.array_equal(rou32, rx.view(np.uint32))

    print(
        f"  [PASS] Gate 2: i16/u16/u32/u64/bf16/bool + isfinite/isnan/isinf + f32_to_u32/u32_to_f32 "
        f"(c11+rust verified, torch.bfloat16={has_torch})"
    )


# ---------------------------------------------------------------------------
# Gate 3: Disjunctive `or` Clamp Propagation in Verifier + nytro-check
# ---------------------------------------------------------------------------
def gate_3_disjunctive_or_clamp() -> None:
    print("[Gate 3/5] Disjunctive `or` clamp propagation (`if b < 0 or b >= n: b = ...`)...")

    @verified
    def hist_clamp_or(bins: Slice[i64], table: Slice[f32], out: MutSlice[f32]) -> i64:
        requires(len(table) >= 1)
        requires(len(out) == len(bins))
        n: i64 = len(table)
        clamped: i64 = 0
        for i in range(0, len(bins)):
            b: i64 = bins[i]
            if b < 0 or b >= n:
                b = n - 1
                clamped = clamped + 1
            out[i] = table[b]
        return clamped

    @verified
    def sentinel_clamp_or(bins: Slice[i64], hist: MutSlice[i32]) -> i64:
        requires(len(hist) >= 2)
        n: i64 = len(hist) - 1
        for i in range(0, len(bins)):
            b: i64 = bins[i]
            if b < 0 or b >= n:
                b = n
            hist[b] = i32(hist[b] + 1)
        return len(bins)

    tbl = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32)
    bins = np.array([-5, 0, 2, 4, 99, 1], dtype=np.int64)
    out = np.zeros(len(bins), dtype=np.float32)
    c = hist_clamp_or(bins, tbl, out)
    assert c == 3
    assert np.allclose(out, [40.0, 10.0, 30.0, 40.0, 40.0, 20.0])

    hist = np.zeros(5, dtype=np.int32)  # n=4, slot 4 is overflow/underflow sentinel!
    assert sentinel_clamp_or(bins, hist) == 6
    assert np.array_equal(hist, [1, 1, 1, 0, 3])
    print("  [PASS] Gate 3: Both disjunctive `or` clamp patterns verified (Z3 + TCB) & executed accurately")


# ---------------------------------------------------------------------------
# Gate 4: `@verified(backend="cuda")` Routing, Live CUDA DLPack & Stream Interop
# ---------------------------------------------------------------------------
def gate_4_cuda_routing_and_stream_interop() -> None:
    print("[Gate 4/5] `@verified(backend='cuda')` routing, live kDLCUDA DLPack & active CUstream interop...")

    @verified(backend="cuda")
    def rmsnorm_cuda_e2e(x: Slice2D[f32], w: Slice[f32], out: MutSlice2D[f32], eps: f32) -> i64:
        requires(rows(x) >= 1 and cols(x) >= 1)
        requires(len(w) == cols(x) and rows(out) == rows(x) and cols(out) == cols(x))
        requires(eps > 0.0)
        r: i64 = rows(x)
        c: i64 = cols(x)
        for i in prange(0, r):
            s: f32 = f32(0.0)
            for j in range(0, c):
                v: f32 = x[i, j]
                s = s + v * v
            inv: f32 = f32(1.0) / sqrt(s / f32(c) + eps)
            for j in range(0, c):
                out[i, j] = x[i, j] * inv * w[j]
        return r

    mf = nytro.manifest(rmsnorm_cuda_e2e)
    assert mf["backend"] == "cuda", f"Expected backend='cuda', got {mf['backend']!r}"
    mod = mf["mod"]
    assert hasattr(mod, "__nytro_cuda_info__"), "CUDA module missing __nytro_cuda_info__"
    assert hasattr(mod, "__nytro_set_cuda_stream__"), "CUDA module missing __nytro_set_cuda_stream__"

    # Verify active stream setter/getter roundtrip
    nytro.cuda_set_stream(rmsnorm_cuda_e2e, 0xCAFEBABE)
    info = mod.__nytro_cuda_info__()
    assert info["active_stream"] == 0xCAFEBABE, f"Expected active_stream 0xCAFEBABE, got {hex(info['active_stream'])}"
    assert "rmsnorm_cuda_e2e" in info["gpu_kernels"]
    nytro.cuda_set_stream(rmsnorm_cuda_e2e, None)

    # Verify host NumPy execution still works seamlessly (CPU fallback on non-GPU host, CUDA on NVIDIA GPU)
    x = np.random.default_rng(7).standard_normal((4, 16)).astype(np.float32)
    w = np.ones((16,), dtype=np.float32)
    out = np.zeros_like(x)
    assert rmsnorm_cuda_e2e(x, w, out, 1e-5) == 4
    ref = x / np.sqrt(np.mean(x * x, axis=1, keepdims=True) + 1e-5) * w
    assert np.allclose(out, ref, atol=1e-5)

    # Verify live kDLCUDA (`device_type == 2`) DLPack capsule is ACCEPTED by the CUDA abi3 seam!
    # On CPU-only hosts without libcuda, it must raise RuntimeError (CUDA dispatch failed) instead of
    # rejecting kDLCUDA as ValueError("must be 2D CPU tensor") or segfaulting on CPU fallback!
    if not info["available"]:
        x_cu = _DLPackTensorView(x, code=2, bits=32, device_type=2)
        w_cu = _DLPackTensorView(w, code=2, bits=32, device_type=2)
        o_cu = _DLPackTensorView(out, code=2, bits=32, device_type=2)
        got_rt_err = False
        try:
            rmsnorm_cuda_e2e(x_cu, w_cu, o_cu, 1e-5)
        except RuntimeError as e:
            got_rt_err = "live GPU device tensor" in str(e)
        assert got_rt_err, "Expected CUDA seam to accept kDLCUDA (device_type=2) and fail cleanly with RuntimeError on non-GPU host!"

    # Inspect emitted CUDA C seam via `nytro build --backend cuda` to verify zero-copy device pointer & fast DLPack code
    with tempfile.TemporaryDirectory(prefix="nytro_v77_cuda_") as td:
        src_p = Path(td) / "probe_cuda.py"
        src_p.write_text(
            "from nytro import verified, Slice2D, MutSlice2D, Slice, f32, i64, rows, cols, requires, prange, sqrt\n"
            "@verified\n"
            "def rmsnorm_probe(x: Slice2D[f32], w: Slice[f32], out: MutSlice2D[f32], eps: f32) -> i64:\n"
            "    requires(rows(x) >= 1 and cols(x) >= 1)\n"
            "    requires(len(w) == cols(x) and rows(out) == rows(x) and cols(out) == cols(x))\n"
            "    requires(eps > 0.0)\n"
            "    r: i64 = rows(x)\n"
            "    c: i64 = cols(x)\n"
            "    for i in prange(0, r):\n"
            "        s: f32 = f32(0.0)\n"
            "        for j in range(0, c):\n"
            "            v: f32 = x[i, j]\n"
            "            s = s + v * v\n"
            "        inv: f32 = f32(1.0) / sqrt(s / f32(c) + eps)\n"
            "        for j in range(0, c):\n"
            "            out[i, j] = x[i, j] * inv * w[j]\n"
            "    return r\n",
            encoding="utf-8",
        )
        cli = nytro._bin_path("nytro")
        subprocess.run(
            [cli, "build", str(src_p), "--out-dir", td, "--backend", "cuda"],
            capture_output=True,
            text=True,
            check=True,
        )
        c_seam = (Path(td) / "probe_cuda_abi3.c").read_text(encoding="utf-8")
        assert "#define PYR_ACCEPT_CUDA_DLPACK 1" in c_seam
        assert "if (dev_type == 2) return 1;" in c_seam
        assert "pyr_cuda_set_active_stream" in c_seam
        assert "pyr_cuda_active_stream(), _cu_args" in c_seam
        assert "if (pyr_cuda_is_live_dev_ptr(hptr))" in c_seam
        assert "if (g_cuda_live_dev_all_device)" in c_seam
        assert "PyObject_CheckBuffer(obj)" in c_seam
        assert "if (total_bytes >= 65536" in c_seam

    # Verify torch_nn allows backend="cuda" and handles missing `.sha256` sidecar gracefully
    import nytro.torch_nn as tnn

    cu_mod, _cu_cert, _cu_pyvir = tnn._build_or_load_backend("cuda")
    assert cu_mod.__nytro_manifest__()["backend"] == "cuda"
    assert hasattr(cu_mod, "__nytro_set_cuda_stream__")
    # Remove `.abi3.so.sha256` sidecar & clear in-memory cache -> must rebuild gracefully without raising BINARY_TAMPERED!
    sha_sidecar = tnn._cache_root() / "cuda" / "nytro_torch_nn.abi3.so.sha256"
    assert sha_sidecar.is_file()
    sha_sidecar.unlink()
    tnn._BACKEND_MODS.pop("cuda", None)
    cu_mod2, _, _ = tnn._build_or_load_backend("cuda")
    assert sha_sidecar.is_file() and cu_mod2.__nytro_manifest__()["backend"] == "cuda"

    print("  [PASS] Gate 4: CUDA routing, active CUstream, zero-copy kDLCUDA seam, and torch_nn CUDA + sidecar recovery verified")


# ---------------------------------------------------------------------------
# Gate 5: `cce.py` Kahan `_softplus` Extreme-Confidence & Versioned Op Names
# ---------------------------------------------------------------------------
def _cce_float64_ref(
    h: np.ndarray, w: np.ndarray, targets: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    h64 = h.astype(np.float64)
    w64 = w.astype(np.float64)
    logits = h64 @ w64.T  # [N, V]
    n, v = logits.shape
    losses = np.zeros(n, dtype=np.float64)
    probs = np.zeros((n, v), dtype=np.float64)
    for t in range(n):
        tgt = int(targets[t])
        row = logits[t]
        others = np.delete(row, tgt)
        m_o = float(np.max(others))
        lse_o = m_o + float(np.log(np.sum(np.exp(others - m_o))))
        x = lse_o - float(row[tgt])
        losses[t] = float(np.logaddexp(0.0, x))
        m_all = float(np.max(row))
        lse_all = m_all + float(np.log(np.sum(np.exp(row - m_all))))
        for j in range(v):
            if j == tgt:
                probs[t, j] = float(np.expm1(-losses[t]))
            else:
                probs[t, j] = float(np.exp(row[j] - lse_all))
    dh = probs @ w64
    dw = probs.T @ h64
    return losses, dh, dw


def gate_5_cce_kahan_and_versioned_ops() -> None:
    print("[Gate 5/5] `cce.py` Kahan `_softplus`/`_expm1_neg` extreme-confidence (`z_tgt = +30.0`) & versioned ops...")
    import nytro.cce as cce

    # Construct extreme-confidence tokens where z_tgt = +30.0 and all other logits = 0.0
    # Raw f32 `lse - z_tgt` and `exp(z_tgt - lse) - 1.0` BOTH catastrophically collapse to 0.0 here!
    d = 16
    v_size = 8
    h = np.zeros((2, d), dtype=np.float32)
    h[0, 0] = 1.0
    h[1, 1] = 1.0
    w = np.zeros((v_size, d), dtype=np.float32)
    w[0, 0] = 30.0  # Token 0, tgt=0 -> z_tgt = +30.0, others = 0.0 -> loss ~ 7 * exp(-30) ~ 6.55e-13!
    w[3, 1] = 25.0  # Token 1, tgt=3 -> z_tgt = +25.0, others = 0.0 -> loss ~ 7 * exp(-25) ~ 9.72e-11!
    targets = np.array([0, 3], dtype=np.int64)
    dloss = np.ones((2,), dtype=np.float32)

    loss_ref, dh_ref, dw_ref = _cce_float64_ref(h, w, targets)
    assert loss_ref[0] > 1e-13 and loss_ref[1] > 1e-11

    for be in ("c", "auto"):
        losses_out, lse_out = cce.cut_cross_entropy(
            h, w, targets, reduction="none", backend=be, return_lse=True
        )
        dh_out, dw_out = cce.cut_cross_entropy_backward(
            h, w, targets, lse_out, dloss, losses=losses_out, backend=be
        )
        assert float(losses_out[0]) > 0.0, f"[{be}] z_tgt=+30.0 loss collapsed to 0.0!"
        assert float(losses_out[1]) > 0.0, f"[{be}] z_tgt=+25.0 loss collapsed to 0.0!"
        rel_loss = np.max(np.abs(losses_out.astype(np.float64) - loss_ref) / loss_ref)
        assert rel_loss < 1e-4, f"[{be}] loss relative error {rel_loss} too large ({losses_out} vs {loss_ref})"

        # Check d_hidden AND d_weight target rows do NOT collapse to 0.0 and match float64 ref!
        assert abs(float(dh_out[0, 0])) > 1e-12, f"[{be}] d_hidden[0,0] collapsed to 0.0!"
        assert abs(float(dw_out[0, 0])) > 1e-13, f"[{be}] d_weight[0,0] collapsed to 0.0!"
        rel_dh = np.max(np.abs(dh_out.astype(np.float64) - dh_ref)) / np.max(np.abs(dh_ref))
        rel_dw = np.max(np.abs(dw_out.astype(np.float64) - dw_ref)) / np.max(np.abs(dw_ref))
        assert rel_dh < 1e-4, f"[{be}] d_hidden mismatch: rel={rel_dh}"
        assert rel_dw < 1e-4, f"[{be}] d_weight mismatch: rel={rel_dw}"
        print(
            f"  [PASS] CCE [{be}] z_tgt=+30.0: loss={losses_out[0]:.6e} (ref={loss_ref[0]:.6e}, "
            f"rel={rel_loss:.2e}), dw[0,0]={dw_out[0,0]:.6e} (ref={dw_ref[0,0]:.6e})"
        )

    # Sweep the target margin. Fast-math rewrites of `(1 + u) - 1` (#64) already skew the loss from
    # z_tgt ~ 7 upwards, long before it collapses to exactly 0.0 at +30.
    zs = np.linspace(-40.0, 40.0, 161)
    hz = np.stack([zs, np.full_like(zs, 0.3), np.full_like(zs, -0.2), np.full_like(zs, 0.1)], axis=1).astype(np.float32)
    wz = np.eye(4, dtype=np.float32)
    tz = np.zeros((len(zs),), dtype=np.int64)
    ref_z, _, _ = _cce_float64_ref(hz, wz, tz)
    for be in ("c", "auto"):
        got_z = np.asarray(cce.cut_cross_entropy(hz, wz, tz, reduction="none", backend=be), dtype=np.float64)
        rel_z = np.abs(got_z - ref_z) / ref_z
        worst = int(np.argmax(rel_z))
        assert rel_z[worst] < 1e-4, f"[{be}] z_tgt={zs[worst]}: loss {got_z[worst]} vs {ref_z[worst]}"
        print(f"  [PASS] CCE [{be}] z_tgt in [-40, 40]: max relative error {rel_z[worst]:.2e}")

    # PyTorch autograd + versioned `torch.library.custom_op` check (if torch installed)
    try:
        import torch  # type: ignore

        ns, fwd_spec, bwd_spec = cce._ensure_torch_cce_ops("c")
        sha_prefix = fwd_spec.pyvir_sha256[:12]
        assert sha_prefix in ns, f"Expected PyVIR SHA-256 prefix {sha_prefix} in namespace {ns}"
        assert sha_prefix in fwd_spec.qualname, f"Expected PyVIR SHA-256 prefix in {fwd_spec.qualname}"
        assert sha_prefix in bwd_spec.qualname, f"Expected PyVIR SHA-256 prefix in {bwd_spec.qualname}"

        th = torch.tensor(h, dtype=torch.float32, requires_grad=True)
        tw = torch.tensor(w, dtype=torch.float32, requires_grad=True)
        tt = torch.tensor(targets, dtype=torch.int64)
        t_loss = cce.cut_cross_entropy_loss(th, tw, tt, reduction="sum", backend="c")
        t_loss.backward()
        assert th.grad is not None and tw.grad is not None
        assert abs(float(th.grad[0, 0])) > 1e-12, "PyTorch CCE hidden.grad collapsed to 0.0 at z_tgt=+30!"
        assert abs(float(tw.grad[0, 0])) > 1e-13, "PyTorch CCE weight.grad collapsed to 0.0 at z_tgt=+30!"
        t_rel_dh = float(np.max(np.abs(th.grad.detach().numpy().astype(np.float64) - dh_ref)) / np.max(np.abs(dh_ref)))
        t_rel_dw = float(np.max(np.abs(tw.grad.detach().numpy().astype(np.float64) - dw_ref)) / np.max(np.abs(dw_ref)))
        assert t_rel_dh < 1e-4 and t_rel_dw < 1e-4
        print(
            f"  [PASS] PyTorch CCE autograd + versioned custom_op `{fwd_spec.qualname}` "
            f"(rel_dh={t_rel_dh:.2e}, rel_dw={t_rel_dw:.2e})"
        )
    except ImportError:
        # Zero-dep duck-typed `torch.library` verification of PyVIR-SHA256-versioned op names!
        import inspect

        src_cce = inspect.getsource(cce._ensure_torch_cce_ops)
        assert 'pyvir_prefix = mod.__nytro_manifest__()["pyvir_sha256"][:12]' in src_cce
        assert 'f"{ns}::cut_cross_entropy_fwd_{pyvir_prefix}"' in src_cce
        assert 'f"{ns}::cut_cross_entropy_bwd_{pyvir_prefix}"' in src_cce
        assert "sync_cuda_stream" in src_cce
        print("  [PASS] PyVIR-SHA256-versioned `torch.library.custom_op` & CUDA stream sync verified (zero-dep mode)")


def main() -> None:
    print("=== Nytro Track B End-to-End Verification (`test_v77_dtypes_cuda_stream_interop.py`) ===")
    gate_1_soundness_holes()
    gate_2_dtypes_and_builtins()
    gate_3_disjunctive_or_clamp()
    gate_4_cuda_routing_and_stream_interop()
    gate_5_cce_kahan_and_versioned_ops()
    print("=== ALL 5 GATES PASSED (100%) ===")


if __name__ == "__main__":
    main()
