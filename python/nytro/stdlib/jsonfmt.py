"""Pre-verified High-Speed JSON Number Formatting & TITO Logprobs Rendering (`nytro.stdlib.jsonfmt`).

Provides formally verified, zero-`snprintf`, zero-Python-allocation kernels for:
  - `format_i64_ascii` / `format_i64_json_array` (`get_format_i64_ascii`)
      2-digit LUT decimal integer formatter safely handling `INT64_MIN` (`-2^63`).
  - `format_f64_json` / `format_f64_json_array` (`get_format_f64_json`, `get_format_f64_json_parallel`)
      Exact Ulf Adams Ryu `d2s` shortest-round-trip IEEE-754 binary64-to-ASCII formatter
      implemented in pure verified `u64` 32-bit-limb arithmetic over zero-copy `u64` bit views,
      emitting RFC 8259 JSON (plain decimal for `-4 <= exp < 16`, scientific otherwise) and
      rejecting `NaN` / `+/-Inf`. Uses `prange` multi-core formatting for `N >= 4096`.
  - `render_tito_logprobs_json` (`get_render_tito_logprobs_json`)
      Fused `prange` verified renderer for `[N, K]` token-in-token-out (TITO) RL logprobs blocks:
      clamps `NaN` and `< clamp_min` to `clamp_min`, rejects `+/-Inf`, deduplicates top-k IDs
      (preserving first occurrence and skipping `-1` missing slots), computes 1-based sampled
      token rank, and emits compact RFC 8259 JSON bytes in a single compiled native call.

`numpy` is optional: pure-Python `array.array` + `memoryview` fallbacks keep AST isolation clean.
"""

from __future__ import annotations

from array import array
from functools import lru_cache
import math
import struct
import threading
from typing import Any, List, Tuple as PyTuple

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

from nytro import (
    LocalArray,
    MutSlice,
    MutSlice2D,
    Slice,
    Slice2D,
    cols,
    ensures,
    i32,
    i64,
    local_array,
    prange,
    requires,
    rows,
    u64,
    u8,
    verified,
)

__all__ = [
    "get_format_i64_ascii",
    "get_format_i64_ascii_parallel",
    "get_format_f64_json",
    "get_format_f64_json_parallel",
    "get_render_tito_logprobs_json",
    "format_i64_ascii",
    "format_i64_json_array",
    "format_f64_json",
    "format_f64_json_array",
    "render_tito_logprobs_json",
]

_DOUBLE_POW5_INV_BITCOUNT = 125
_DOUBLE_POW5_BITCOUNT = 125
_POW5_INV_COUNT = 291
_POW5_SPLIT_COUNT = 326
_POW5_TOTAL_U64 = (_POW5_INV_COUNT + _POW5_SPLIT_COUNT) * 2  # 1234
_PARALLEL_THRESHOLD = 4096
_MASK64 = (1 << 64) - 1
_SCRATCH_MAX_BYTES = 16 * 1024 * 1024
_TLS = threading.local()


def _get_tls_u8_1d(key: str, min_len: int) -> Any:
    """Thread-local reusable 1D `np.uint8` scratch buffer (never exposed directly to callers)."""
    buf = getattr(_TLS, key, None)
    if buf is None or buf.size < min_len:
        if min_len <= _SCRATCH_MAX_BYTES:
            buf = np.empty(min_len, dtype=np.uint8)
            setattr(_TLS, key, buf)
            return buf
        return np.empty(min_len, dtype=np.uint8)
    return buf[:min_len]


def _get_tls_i32_1d(key: str, min_len: int) -> Any:
    """Thread-local reusable 1D `np.int32` scratch buffer."""
    buf = getattr(_TLS, key, None)
    if buf is None or buf.size < min_len:
        if min_len * 4 <= _SCRATCH_MAX_BYTES:
            buf = np.empty(min_len, dtype=np.int32)
            setattr(_TLS, key, buf)
            return buf
        return np.empty(min_len, dtype=np.int32)
    return buf[:min_len]


def _get_tls_u8_2d(key: str, n_rows: int, n_cols: int) -> Any:
    """Thread-local reusable 2D `np.uint8` scratch buffer backed by a flat 1D allocation."""
    total = n_rows * n_cols
    flat = _get_tls_u8_1d(key, total)
    return flat.reshape((n_rows, n_cols))


@lru_cache(maxsize=1)
def _get_digit_lut_bytes() -> bytes:
    """200-byte 2-digit ASCII LUT: b'000102...99'."""
    return "".join(f"{i:02d}" for i in range(100)).encode("ascii")


@lru_cache(maxsize=1)
def _get_digit_lut_np() -> Any:
    if np is None:
        return _get_digit_lut_bytes()
    return np.frombuffer(_get_digit_lut_bytes(), dtype=np.uint8).copy()


@lru_cache(maxsize=1)
def _get_ryu_pow5_table_array() -> array:
    """Exact Ryu `DOUBLE_POW5_INV_SPLIT` (291 pairs) + `DOUBLE_POW5_SPLIT` (326 pairs) in `array('Q')`."""
    vals: List[int] = []
    for q in range(_POW5_INV_COUNT):
        p5 = 5 ** q
        shift = p5.bit_length() - 1 + _DOUBLE_POW5_INV_BITCOUNT
        inv = (1 << shift) // p5 + 1
        vals.append(inv & _MASK64)
        vals.append(inv >> 64)
    for i in range(_POW5_SPLIT_COUNT):
        p5 = 5 ** i
        shift = p5.bit_length() - _DOUBLE_POW5_BITCOUNT
        v = (p5 >> shift) if shift >= 0 else (p5 << (-shift))
        vals.append(v & _MASK64)
        vals.append(v >> 64)
    return array("Q", vals)


@lru_cache(maxsize=1)
def _get_ryu_pow5_table_np() -> Any:
    arr = _get_ryu_pow5_table_array()
    if np is None:
        return arr
    return np.frombuffer(arr, dtype=np.uint64).copy()


def _f64_to_u64_bits(val: float) -> int:
    return int(struct.unpack("<Q", struct.pack("<d", float(val)))[0])


def _f64_bits_to_order_key(bits: int) -> int:
    """Order-preserving bijection from finite IEEE-754 binary64 bits to u64 (normalizing -0.0 == +0.0)."""
    sign_bit = 1 << 63
    if bits == sign_bit:
        return sign_bit
    if (bits & sign_bit) != 0:
        return _MASK64 ^ bits
    return bits | sign_bit


# ---------------------------------------------------------------------------
# Verified Kernels
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def get_format_i64_ascii() -> Any:
    """Return compiled verified `i64` -> ASCII / JSON-array formatter kernel."""

    @verified
    def stdlib_format_i64_ascii(
        src: Slice[i64],
        digit_lut: Slice[u8],
        out_buf: MutSlice[u8],
        out_offsets: MutSlice[i64],
        emit_json_array: i64,
    ) -> i64:
        requires(len(src) >= 1)
        requires(len(src) <= 50000000)
        requires(len(digit_lut) == 200)
        requires(len(out_buf) >= 24)
        requires(len(out_buf) <= 1200000000)
        requires(len(out_offsets) >= 1)
        requires(len(out_offsets) <= 50000001)
        ensures(result >= -1)
        ensures(result <= len(out_buf))
        n: i64 = len(src)
        cap: i64 = len(out_buf)
        off_len: i64 = len(out_offsets)
        pos: i64 = 0
        tmp: LocalArray[u8, 24] = local_array(u8, 24)
        if emit_json_array != 0:
            out_buf[0] = u8(91)  # '['
            pos = 1
        elif off_len >= n + 1:
            out_offsets[0] = 0
        for i in range(0, n):
            if emit_json_array != 0 and i > 0:
                if pos < 0 or pos >= cap:
                    return -1
                out_buf[pos] = u8(44)  # ','
                pos += 1
            if pos < 0 or pos + 21 > cap:
                return -1
            v: i64 = src[i]
            if v == 0:
                out_buf[pos] = u8(48)  # '0'
                pos += 1
            else:
                u: u64 = u64(0)
                if v < 0:
                    out_buf[pos] = u8(45)  # '-'
                    pos += 1
                    # Safe negation for all v < 0 including INT64_MIN (-2^63):
                    # v + 1 is in [INT64_MIN + 1, 0], so 0 - (v + 1) is in [0, INT64_MAX].
                    neg_m1: i64 = 0 - (v + 1)
                    u = u64(neg_m1) + 1
                else:
                    u = u64(v)
                k: i64 = 0
                for _step in range(0, 10):
                    if u < 100:
                        break
                    rem: i64 = i64(u % 100)
                    u = u // 100
                    lidx: i64 = rem * 2
                    if k >= 0 and k <= 21:
                        tmp[k] = digit_lut[lidx + 1]
                        tmp[k + 1] = digit_lut[lidx]
                        k += 2
                if u >= 10:
                    rem2: i64 = i64(u % 100)
                    lidx2: i64 = rem2 * 2
                    if k >= 0 and k <= 21:
                        tmp[k] = digit_lut[lidx2 + 1]
                        tmp[k + 1] = digit_lut[lidx2]
                        k += 2
                else:
                    if k >= 0 and k <= 23:
                        tmp[k] = u8(48 + i64(u % 10))
                        k += 1
                for j in range(0, k):
                    tidx: i64 = k - 1 - j
                    if tidx >= 0 and tidx < 24 and pos >= 0 and pos < cap:
                        out_buf[pos] = tmp[tidx]
                        pos += 1
            if emit_json_array == 0 and off_len >= n + 1:
                out_offsets[i + 1] = pos
        if emit_json_array != 0:
            if pos < 0 or pos >= cap:
                return -1
            out_buf[pos] = u8(93)  # ']'
            pos += 1
        return pos

    return stdlib_format_i64_ascii


@lru_cache(maxsize=1)
def get_format_i64_ascii_parallel() -> Any:
    """Return compiled verified `prange` multi-core `i64` -> ASCII / JSON-array formatter."""

    @verified
    def stdlib_format_i64_ascii_parallel(
        src: Slice[i64],
        digit_lut: Slice[u8],
        work_slots: MutSlice2D[u8],
        work_starts: MutSlice[i32],
        out_buf: MutSlice[u8],
        out_offsets: MutSlice[i64],
        emit_json_array: i64,
    ) -> i64:
        requires(len(src) >= 1)
        requires(len(src) <= 50000000)
        requires(len(digit_lut) == 200)
        requires(rows(work_slots) == len(src))
        requires(cols(work_slots) == 24)
        requires(len(work_starts) == len(src))
        requires(len(out_buf) >= 24)
        requires(len(out_buf) <= 1200000000)
        requires(len(out_offsets) >= 1)
        requires(len(out_offsets) <= 50000001)
        ensures(result >= -1)
        ensures(result <= len(out_buf))
        n: i64 = len(src)
        cap: i64 = len(out_buf)
        off_len: i64 = len(out_offsets)

        # Pass 1: Parallel right-to-left formatting into work_slots[i, start..24) (zero reverse copy)
        for i in prange(0, n):
            v: i64 = src[i]
            if v == 0:
                work_slots[i, 23] = u8(48)
                work_starts[i] = i32(23)
            else:
                u: u64 = u64(0)
                neg: i64 = 0
                if v < 0:
                    neg = 1
                    neg_m1: i64 = 0 - (v + 1)
                    u = u64(neg_m1) + 1
                else:
                    u = u64(v)
                p: i64 = 24
                for _step in range(0, 10):
                    if u < 100:
                        break
                    rem: i64 = i64(u % 100)
                    u = u // 100
                    lidx: i64 = rem * 2
                    if p >= 2 and p <= 24:
                        work_slots[i, p - 1] = digit_lut[lidx + 1]
                        work_slots[i, p - 2] = digit_lut[lidx]
                        p -= 2
                if u >= 10:
                    rem2: i64 = i64(u % 100)
                    lidx2: i64 = rem2 * 2
                    if p >= 2 and p <= 24:
                        work_slots[i, p - 1] = digit_lut[lidx2 + 1]
                        work_slots[i, p - 2] = digit_lut[lidx2]
                        p -= 2
                else:
                    if p >= 1 and p <= 24:
                        work_slots[i, p - 1] = u8(48 + i64(u % 10))
                        p -= 1
                if neg != 0 and p >= 1 and p <= 24:
                    work_slots[i, p - 1] = u8(45)
                    p -= 1
                work_starts[i] = i32(p)

        # Pass 2: Compact slots into out_buf
        pos: i64 = 0
        if emit_json_array != 0:
            out_buf[0] = u8(91)
            pos = 1
        elif off_len >= n + 1:
            out_offsets[0] = 0
        for i2 in range(0, n):
            st: i64 = i64(work_starts[i2])
            if st < 0 or st >= 24:
                return -1
            slen: i64 = 24 - st
            if emit_json_array != 0 and i2 > 0:
                if pos < 0 or pos >= cap:
                    return -1
                out_buf[pos] = u8(44)
                pos += 1
            if pos < 0 or pos + slen > cap:
                return -1
            for j in range(0, slen):
                scol: i64 = st + j
                if scol >= 0 and scol < 24:
                    out_buf[pos + j] = work_slots[i2, scol]
            pos += slen
            if emit_json_array == 0 and off_len >= n + 1:
                out_offsets[i2 + 1] = pos
        if emit_json_array != 0:
            if pos < 0 or pos >= cap:
                return -1
            out_buf[pos] = u8(93)
            pos += 1
        return pos

    return stdlib_format_i64_ascii_parallel


@lru_cache(maxsize=1)
def get_format_f64_json() -> Any:
    """Return compiled verified sequential Ryu `d2s` shortest-round-trip `f64` -> JSON formatter."""

    @verified
    def stdlib_format_f64_json(
        bits: Slice[u64],
        pow5_tbl: Slice[u64],
        digit_lut: Slice[u8],
        out_buf: MutSlice[u8],
        out_offsets: MutSlice[i64],
        emit_json_array: i64,
    ) -> i64:
        requires(len(bits) >= 1)
        requires(len(bits) <= 50000000)
        requires(len(pow5_tbl) == 1234)
        requires(len(digit_lut) == 200)
        requires(len(out_buf) >= 32)
        requires(len(out_buf) <= 1500000000)
        requires(len(out_offsets) >= 1)
        requires(len(out_offsets) <= 50000001)
        ensures(result >= -1)
        ensures(result <= len(out_buf))
        n: i64 = len(bits)
        cap: i64 = len(out_buf)
        off_len: i64 = len(out_offsets)
        pos: i64 = 0
        digs: LocalArray[u8, 24] = local_array(u8, 24)
        if emit_json_array != 0:
            out_buf[0] = u8(91)  # '['
            pos = 1
        elif off_len >= n + 1:
            out_offsets[0] = 0
        for idx in range(0, n):
            if emit_json_array != 0 and idx > 0:
                if pos < 0 or pos >= cap:
                    return -1
                out_buf[pos] = u8(44)  # ','
                pos += 1
            if pos < 0 or pos + 26 > cap:
                return -1
            b: u64 = bits[idx]
            sign: i64 = i64((b >> 63) & 1)
            ieee_exp: i64 = i64((b >> 52) & 2047)
            ieee_mant: u64 = b & 4503599627370495
            if ieee_exp == 2047:
                return -1
            if ieee_exp == 0 and ieee_mant == 0:
                if sign != 0:
                    out_buf[pos] = u8(45)      # '-'
                    out_buf[pos + 1] = u8(48)  # '0'
                    out_buf[pos + 2] = u8(46)  # '.'
                    out_buf[pos + 3] = u8(48)  # '0'
                    pos += 4
                else:
                    out_buf[pos] = u8(48)      # '0'
                    out_buf[pos + 1] = u8(46)  # '.'
                    out_buf[pos + 2] = u8(48)  # '0'
                    pos += 3
            else:
                e2: i64 = -1076
                m2: u64 = ieee_mant
                if ieee_exp != 0:
                    e2 = ieee_exp - 1077
                    m2 = u64(4503599627370496) | ieee_mant
                even: i64 = 0
                if (m2 & 1) == 0:
                    even = 1
                mv: u64 = m2 * 4
                mp: u64 = mv + 2
                mm_shift: i64 = 0
                if ieee_mant != 0 or ieee_exp <= 1:
                    mm_shift = 1
                mm: u64 = mv
                if mm_shift == 1:
                    if mv >= 2:
                        mm = mv - 2
                else:
                    if mv >= 1:
                        mm = mv - 1

                vr_tz: i64 = 0
                vm_tz: i64 = 0
                last_d: i64 = 0
                e10: i64 = 0
                tbl_base: i64 = 0
                shift_d: i64 = 58
                q_val: i64 = 0

                if e2 >= 0:
                    q_val = (e2 * 78913) >> 18
                    if e2 > 3:
                        q_val -= 1
                    if q_val < 0:
                        q_val = 0
                    if q_val > 290:
                        q_val = 290
                    e10 = q_val
                    p5b: i64 = ((q_val * 1217359) >> 19) + 1
                    k_val: i64 = 125 + p5b - 1
                    shift_d = -e2 + q_val + k_val - 64
                    tbl_base = q_val * 2
                else:
                    neg_e2: i64 = 0 - e2
                    q_val = (neg_e2 * 732923) >> 20
                    if neg_e2 > 1:
                        q_val -= 1
                    if q_val < 0:
                        q_val = 0
                    e10 = q_val + e2
                    i_val: i64 = neg_e2 - q_val
                    if i_val < 0:
                        i_val = 0
                    if i_val > 325:
                        i_val = 325
                    p5b2: i64 = ((i_val * 1217359) >> 19) + 1
                    k_val2: i64 = p5b2 - 125
                    shift_d = q_val - k_val2 - 64
                    tbl_base = 582 + i_val * 2

                if shift_d < 1:
                    shift_d = 1
                if shift_d > 63:
                    shift_d = 63
                inv_d: i64 = 64 - shift_d
                mlo: u64 = pow5_tbl[tbl_base]
                mhi: u64 = pow5_tbl[tbl_base + 1]
                lo0: u64 = mlo & 4294967295
                lo1: u64 = mlo >> 32
                hi0: u64 = mhi & 4294967295
                hi1: u64 = mhi >> 32

                vr: u64 = u64(0)
                vp: u64 = u64(0)
                vm: u64 = u64(0)
                for which in range(0, 3):
                    m_cur: u64 = mv
                    if which == 1:
                        m_cur = mp
                    elif which == 2:
                        m_cur = mm
                    m0: u64 = m_cur & 4294967295
                    m1: u64 = (m_cur >> 32) & 16777215
                    p00: u64 = m0 * lo0
                    p01: u64 = m0 * lo1
                    p10: u64 = m1 * lo0
                    p11: u64 = m1 * lo1
                    mid_a: u64 = (p00 >> 32) + (p01 & 4294967295) + (p10 & 4294967295)
                    b0_hi: u64 = p11 + (p01 >> 32) + (p10 >> 32) + (mid_a >> 32)
                    q00: u64 = m0 * hi0
                    q01: u64 = m0 * hi1
                    q10: u64 = m1 * hi0
                    q11: u64 = m1 * hi1
                    mid_b: u64 = (q00 >> 32) + (q01 & 4294967295) + (q10 & 4294967295)
                    b2_lo: u64 = ((mid_b & 4294967295) << 32) | (q00 & 4294967295)
                    b2_hi: u64 = q11 + (q01 >> 32) + (q10 >> 32) + (mid_b >> 32)
                    s_lo: u64 = (b0_hi & 4294967295) + (b2_lo & 4294967295)
                    s_hi: u64 = (b0_hi >> 32) + (b2_lo >> 32) + (s_lo >> 32)
                    mid_lo: u64 = ((s_hi & 4294967295) << 32) | (s_lo & 4294967295)
                    top_hi: u64 = b2_hi + (s_hi >> 32)
                    res: u64 = (mid_lo >> shift_d) | (top_hi << inv_d)
                    if which == 0:
                        vr = res
                    elif which == 1:
                        vp = res
                    else:
                        vm = res

                if e2 >= 0:
                    if q_val <= 21:
                        if (mv % 5) == 0:
                            tv: u64 = mv
                            c5: i64 = 0
                            for _p5 in range(0, 22):
                                if (tv % 5) != 0:
                                    break
                                tv = tv // 5
                                c5 += 1
                            if c5 >= q_val:
                                vr_tz = 1
                        elif even != 0:
                            tm: u64 = mm
                            c5m: i64 = 0
                            for _p5m in range(0, 22):
                                if (tm % 5) != 0:
                                    break
                                tm = tm // 5
                                c5m += 1
                            if c5m >= q_val:
                                vm_tz = 1
                        else:
                            tp: u64 = mp
                            c5p: i64 = 0
                            for _p5p in range(0, 22):
                                if (tp % 5) != 0:
                                    break
                                tp = tp // 5
                                c5p += 1
                            if c5p >= q_val:
                                if vp >= 1:
                                    vp = vp - 1
                else:
                    if q_val <= 1:
                        vr_tz = 1
                        if even != 0:
                            if mm_shift == 1:
                                vm_tz = 1
                        else:
                            if vp >= 1:
                                vp = vp - 1
                    elif q_val < 63:
                        sh2: i64 = 65 - q_val
                        if sh2 >= 1 and sh2 <= 63:
                            if (mv << sh2) == 0:
                                vr_tz = 1

                removed: i64 = 0
                out_m: u64 = u64(0)
                if vm_tz != 0 or vr_tz != 0:
                    for _t1 in range(0, 22):
                        vp10: u64 = vp // 10
                        vm10: u64 = vm // 10
                        if vp10 <= vm10:
                            break
                        if (vm % 10) != 0:
                            vm_tz = 0
                        if last_d != 0:
                            vr_tz = 0
                        last_d = i64(vr % 10)
                        vr = vr // 10
                        vp = vp10
                        vm = vm10
                        removed += 1
                    if vm_tz != 0:
                        for _t2 in range(0, 22):
                            if (vm % 10) != 0:
                                break
                            if last_d != 0:
                                vr_tz = 0
                            last_d = i64(vr % 10)
                            vr = vr // 10
                            vp = vp // 10
                            vm = vm // 10
                            removed += 1
                    if vr_tz != 0 and last_d == 5 and (vr % 2) == 0:
                        last_d = 4
                    do_inc: i64 = 0
                    if last_d >= 5:
                        do_inc = 1
                    elif vr == vm and (even == 0 or vm_tz == 0):
                        do_inc = 1
                    out_m = vr
                    if do_inc != 0 and vr < 9223372036854775807:
                        out_m = vr + 1
                else:
                    ru: i64 = 0
                    vp100: u64 = vp // 100
                    vm100: u64 = vm // 100
                    if vp100 > vm100:
                        if (vr % 100) >= 50:
                            ru = 1
                        vr = vr // 100
                        vp = vp100
                        vm = vm100
                        removed += 2
                    for _t3 in range(0, 22):
                        vp10b: u64 = vp // 10
                        vm10b: u64 = vm // 10
                        if vp10b <= vm10b:
                            break
                        if (vr % 10) >= 5:
                            ru = 1
                        else:
                            ru = 0
                        vr = vr // 10
                        vp = vp10b
                        vm = vm10b
                        removed += 1
                    out_m = vr
                    if (vr == vm or ru != 0) and vr < 9223372036854775807:
                        out_m = vr + 1

                exp_val: i64 = e10 + removed
                for _tz in range(0, 20):
                    if out_m < 10 or (out_m % 10) != 0:
                        break
                    out_m = out_m // 10
                    exp_val += 1

                # Extract decimal digits of out_m into digs[0..ndigs] (reversed, LSB first)
                ndigs: i64 = 0
                rem_m: u64 = out_m
                for _d in range(0, 10):
                    if rem_m < 100:
                        break
                    rm2: i64 = i64(rem_m % 100)
                    rem_m = rem_m // 100
                    li2: i64 = rm2 * 2
                    if ndigs >= 0 and ndigs <= 21:
                        digs[ndigs] = digit_lut[li2 + 1]
                        digs[ndigs + 1] = digit_lut[li2]
                        ndigs += 2
                if rem_m >= 10:
                    rm3: i64 = i64(rem_m % 100)
                    li3: i64 = rm3 * 2
                    if ndigs >= 0 and ndigs <= 21:
                        digs[ndigs] = digit_lut[li3 + 1]
                        digs[ndigs + 1] = digit_lut[li3]
                        ndigs += 2
                else:
                    if ndigs >= 0 and ndigs <= 23:
                        digs[ndigs] = u8(48 + i64(rem_m % 10))
                        ndigs += 1

                sci_exp: i64 = exp_val + ndigs - 1
                if sign != 0 and pos >= 0 and pos < cap:
                    out_buf[pos] = u8(45)  # '-'
                    pos += 1
                if sci_exp >= -4 and sci_exp < 16:
                    if sci_exp < 0:
                        if pos >= 0 and pos + 2 <= cap:
                            out_buf[pos] = u8(48)      # '0'
                            out_buf[pos + 1] = u8(46)  # '.'
                            pos += 2
                        nz: i64 = (0 - sci_exp) - 1
                        if nz > 4:
                            nz = 4
                        for _z in range(0, nz):
                            if pos >= 0 and pos < cap:
                                out_buf[pos] = u8(48)
                                pos += 1
                        for dj in range(0, ndigs):
                            didx: i64 = ndigs - 1 - dj
                            if didx >= 0 and didx < 24 and pos >= 0 and pos < cap:
                                out_buf[pos] = digs[didx]
                                pos += 1
                    elif sci_exp + 1 < ndigs:
                        split_p: i64 = sci_exp + 1
                        for dj in range(0, split_p):
                            didx2: i64 = ndigs - 1 - dj
                            if didx2 >= 0 and didx2 < 24 and pos >= 0 and pos < cap:
                                out_buf[pos] = digs[didx2]
                                pos += 1
                        if pos >= 0 and pos < cap:
                            out_buf[pos] = u8(46)  # '.'
                            pos += 1
                        for dj in range(split_p, ndigs):
                            didx3: i64 = ndigs - 1 - dj
                            if didx3 >= 0 and didx3 < 24 and pos >= 0 and pos < cap:
                                out_buf[pos] = digs[didx3]
                                pos += 1
                    else:
                        for dj in range(0, ndigs):
                            didx4: i64 = ndigs - 1 - dj
                            if didx4 >= 0 and didx4 < 24 and pos >= 0 and pos < cap:
                                out_buf[pos] = digs[didx4]
                                pos += 1
                        tz2: i64 = sci_exp + 1 - ndigs
                        for _z2 in range(0, tz2):
                            if pos >= 0 and pos < cap:
                                out_buf[pos] = u8(48)
                                pos += 1
                        if pos >= 0 and pos + 2 <= cap:
                            out_buf[pos] = u8(46)      # '.'
                            out_buf[pos + 1] = u8(48)  # '0'
                            pos += 2
                else:
                    if ndigs >= 1 and ndigs <= 24 and pos >= 0 and pos < cap:
                        out_buf[pos] = digs[ndigs - 1]
                        pos += 1
                    if ndigs > 1:
                        if pos >= 0 and pos < cap:
                            out_buf[pos] = u8(46)  # '.'
                            pos += 1
                        for dj in range(1, ndigs):
                            didx5: i64 = ndigs - 1 - dj
                            if didx5 >= 0 and didx5 < 24 and pos >= 0 and pos < cap:
                                out_buf[pos] = digs[didx5]
                                pos += 1
                    if pos >= 0 and pos + 5 <= cap:
                        out_buf[pos] = u8(101)  # 'e'
                        ae: i64 = sci_exp
                        if sci_exp < 0:
                            out_buf[pos + 1] = u8(45)  # '-'
                            ae = 0 - sci_exp
                        else:
                            out_buf[pos + 1] = u8(43)  # '+'
                        if ae >= 100:
                            h_dig: i64 = (ae // 100) % 10
                            t_rem: i64 = ae % 100
                            out_buf[pos + 2] = u8(48 + h_dig)
                            out_buf[pos + 3] = digit_lut[t_rem * 2]
                            out_buf[pos + 4] = digit_lut[t_rem * 2 + 1]
                            pos += 5
                        else:
                            t_rem2: i64 = ae % 100
                            out_buf[pos + 2] = digit_lut[t_rem2 * 2]
                            out_buf[pos + 3] = digit_lut[t_rem2 * 2 + 1]
                            pos += 4
            if emit_json_array == 0 and off_len >= n + 1:
                out_offsets[idx + 1] = pos
        if emit_json_array != 0:
            if pos < 0 or pos >= cap:
                return -1
            out_buf[pos] = u8(93)  # ']'
            pos += 1
        return pos

    return stdlib_format_f64_json


@lru_cache(maxsize=1)
def get_format_f64_json_parallel() -> Any:
    """Return compiled verified `prange` multi-core Ryu `d2s` formatter + compactor."""

    @verified
    def stdlib_format_f64_json_parallel(
        bits: Slice[u64],
        pow5_tbl: Slice[u64],
        digit_lut: Slice[u8],
        work_slots: MutSlice2D[u8],
        work_lens: MutSlice[i32],
        out_buf: MutSlice[u8],
        out_offsets: MutSlice[i64],
        emit_json_array: i64,
    ) -> i64:
        requires(len(bits) >= 1)
        requires(len(bits) <= 50000000)
        requires(len(pow5_tbl) == 1234)
        requires(len(digit_lut) == 200)
        requires(rows(work_slots) == len(bits))
        requires(cols(work_slots) == 48)
        requires(len(work_lens) == len(bits))
        requires(len(out_buf) >= 32)
        requires(len(out_buf) <= 1500000000)
        requires(len(out_offsets) >= 1)
        requires(len(out_offsets) <= 50000001)
        ensures(result >= -1)
        ensures(result <= len(out_buf))
        n: i64 = len(bits)
        cap: i64 = len(out_buf)
        off_len: i64 = len(out_offsets)

        # Pass 1: Race-free multi-core Ryu formatting into per-element 48-byte slots:
        #   work_slots[idx, 0..24)  -> formatted ASCII bytes
        #   work_slots[idx, 24..48) -> reversed decimal digits scratchpad
        for idx in prange(0, n):
            b: u64 = bits[idx]
            sign: i64 = i64((b >> 63) & 1)
            ieee_exp: i64 = i64((b >> 52) & 2047)
            ieee_mant: u64 = b & 4503599627370495
            if ieee_exp == 2047:
                work_lens[idx] = i32(-1)
            elif ieee_exp == 0 and ieee_mant == 0:
                if sign != 0:
                    work_slots[idx, 0] = u8(45)
                    work_slots[idx, 1] = u8(48)
                    work_slots[idx, 2] = u8(46)
                    work_slots[idx, 3] = u8(48)
                    work_lens[idx] = i32(4)
                else:
                    work_slots[idx, 0] = u8(48)
                    work_slots[idx, 1] = u8(46)
                    work_slots[idx, 2] = u8(48)
                    work_lens[idx] = i32(3)
            else:
                e2: i64 = -1076
                m2: u64 = ieee_mant
                if ieee_exp != 0:
                    e2 = ieee_exp - 1077
                    m2 = u64(4503599627370496) | ieee_mant
                even: i64 = 0
                if (m2 & 1) == 0:
                    even = 1
                mv: u64 = m2 * 4
                mp: u64 = mv + 2
                mm_shift: i64 = 0
                if ieee_mant != 0 or ieee_exp <= 1:
                    mm_shift = 1
                mm: u64 = mv
                if mm_shift == 1:
                    if mv >= 2:
                        mm = mv - 2
                else:
                    if mv >= 1:
                        mm = mv - 1

                vr_tz: i64 = 0
                vm_tz: i64 = 0
                last_d: i64 = 0
                e10: i64 = 0
                tbl_base: i64 = 0
                shift_d: i64 = 58
                q_val: i64 = 0

                if e2 >= 0:
                    q_val = (e2 * 78913) >> 18
                    if e2 > 3:
                        q_val -= 1
                    if q_val < 0:
                        q_val = 0
                    if q_val > 290:
                        q_val = 290
                    e10 = q_val
                    p5b: i64 = ((q_val * 1217359) >> 19) + 1
                    k_val: i64 = 125 + p5b - 1
                    shift_d = -e2 + q_val + k_val - 64
                    tbl_base = q_val * 2
                else:
                    neg_e2: i64 = 0 - e2
                    q_val = (neg_e2 * 732923) >> 20
                    if neg_e2 > 1:
                        q_val -= 1
                    if q_val < 0:
                        q_val = 0
                    e10 = q_val + e2
                    i_val: i64 = neg_e2 - q_val
                    if i_val < 0:
                        i_val = 0
                    if i_val > 325:
                        i_val = 325
                    p5b2: i64 = ((i_val * 1217359) >> 19) + 1
                    k_val2: i64 = p5b2 - 125
                    shift_d = q_val - k_val2 - 64
                    tbl_base = 582 + i_val * 2

                if shift_d < 1:
                    shift_d = 1
                if shift_d > 63:
                    shift_d = 63
                inv_d: i64 = 64 - shift_d
                mlo: u64 = pow5_tbl[tbl_base]
                mhi: u64 = pow5_tbl[tbl_base + 1]
                lo0: u64 = mlo & 4294967295
                lo1: u64 = mlo >> 32
                hi0: u64 = mhi & 4294967295
                hi1: u64 = mhi >> 32

                vr: u64 = u64(0)
                vp: u64 = u64(0)
                vm: u64 = u64(0)
                for which in range(0, 3):
                    m_cur: u64 = mv
                    if which == 1:
                        m_cur = mp
                    elif which == 2:
                        m_cur = mm
                    m0: u64 = m_cur & 4294967295
                    m1: u64 = (m_cur >> 32) & 16777215
                    p00: u64 = m0 * lo0
                    p01: u64 = m0 * lo1
                    p10: u64 = m1 * lo0
                    p11: u64 = m1 * lo1
                    mid_a: u64 = (p00 >> 32) + (p01 & 4294967295) + (p10 & 4294967295)
                    b0_hi: u64 = p11 + (p01 >> 32) + (p10 >> 32) + (mid_a >> 32)
                    q00: u64 = m0 * hi0
                    q01: u64 = m0 * hi1
                    q10: u64 = m1 * hi0
                    q11: u64 = m1 * hi1
                    mid_b: u64 = (q00 >> 32) + (q01 & 4294967295) + (q10 & 4294967295)
                    b2_lo: u64 = ((mid_b & 4294967295) << 32) | (q00 & 4294967295)
                    b2_hi: u64 = q11 + (q01 >> 32) + (q10 >> 32) + (mid_b >> 32)
                    s_lo: u64 = (b0_hi & 4294967295) + (b2_lo & 4294967295)
                    s_hi: u64 = (b0_hi >> 32) + (b2_lo >> 32) + (s_lo >> 32)
                    mid_lo: u64 = ((s_hi & 4294967295) << 32) | (s_lo & 4294967295)
                    top_hi: u64 = b2_hi + (s_hi >> 32)
                    res: u64 = (mid_lo >> shift_d) | (top_hi << inv_d)
                    if which == 0:
                        vr = res
                    elif which == 1:
                        vp = res
                    else:
                        vm = res

                if e2 >= 0:
                    if q_val <= 21:
                        if (mv % 5) == 0:
                            tv: u64 = mv
                            c5: i64 = 0
                            for _p5 in range(0, 22):
                                if (tv % 5) != 0:
                                    break
                                tv = tv // 5
                                c5 += 1
                            if c5 >= q_val:
                                vr_tz = 1
                        elif even != 0:
                            tm: u64 = mm
                            c5m: i64 = 0
                            for _p5m in range(0, 22):
                                if (tm % 5) != 0:
                                    break
                                tm = tm // 5
                                c5m += 1
                            if c5m >= q_val:
                                vm_tz = 1
                        else:
                            tp: u64 = mp
                            c5p: i64 = 0
                            for _p5p in range(0, 22):
                                if (tp % 5) != 0:
                                    break
                                tp = tp // 5
                                c5p += 1
                            if c5p >= q_val:
                                if vp >= 1:
                                    vp = vp - 1
                else:
                    if q_val <= 1:
                        vr_tz = 1
                        if even != 0:
                            if mm_shift == 1:
                                vm_tz = 1
                        else:
                            if vp >= 1:
                                vp = vp - 1
                    elif q_val < 63:
                        sh2: i64 = 65 - q_val
                        if sh2 >= 1 and sh2 <= 63:
                            if (mv << sh2) == 0:
                                vr_tz = 1

                removed: i64 = 0
                out_m: u64 = u64(0)
                if vm_tz != 0 or vr_tz != 0:
                    for _t1 in range(0, 22):
                        vp10: u64 = vp // 10
                        vm10: u64 = vm // 10
                        if vp10 <= vm10:
                            break
                        if (vm % 10) != 0:
                            vm_tz = 0
                        if last_d != 0:
                            vr_tz = 0
                        last_d = i64(vr % 10)
                        vr = vr // 10
                        vp = vp10
                        vm = vm10
                        removed += 1
                    if vm_tz != 0:
                        for _t2 in range(0, 22):
                            if (vm % 10) != 0:
                                break
                            if last_d != 0:
                                vr_tz = 0
                            last_d = i64(vr % 10)
                            vr = vr // 10
                            vp = vp // 10
                            vm = vm // 10
                            removed += 1
                    if vr_tz != 0 and last_d == 5 and (vr % 2) == 0:
                        last_d = 4
                    do_inc: i64 = 0
                    if last_d >= 5:
                        do_inc = 1
                    elif vr == vm and (even == 0 or vm_tz == 0):
                        do_inc = 1
                    out_m = vr
                    if do_inc != 0 and vr < 9223372036854775807:
                        out_m = vr + 1
                else:
                    ru: i64 = 0
                    vp100: u64 = vp // 100
                    vm100: u64 = vm // 100
                    if vp100 > vm100:
                        if (vr % 100) >= 50:
                            ru = 1
                        vr = vr // 100
                        vp = vp100
                        vm = vm100
                        removed += 2
                    for _t3 in range(0, 22):
                        vp10b: u64 = vp // 10
                        vm10b: u64 = vm // 10
                        if vp10b <= vm10b:
                            break
                        if (vr % 10) >= 5:
                            ru = 1
                        else:
                            ru = 0
                        vr = vr // 10
                        vp = vp10b
                        vm = vm10b
                        removed += 1
                    out_m = vr
                    if (vr == vm or ru != 0) and vr < 9223372036854775807:
                        out_m = vr + 1

                exp_val: i64 = e10 + removed
                for _tz in range(0, 20):
                    if out_m < 10 or (out_m % 10) != 0:
                        break
                    out_m = out_m // 10
                    exp_val += 1

                ndigs: i64 = 0
                rem_m: u64 = out_m
                for _d in range(0, 10):
                    if rem_m < 100:
                        break
                    rm2: i64 = i64(rem_m % 100)
                    rem_m = rem_m // 100
                    li2: i64 = rm2 * 2
                    if ndigs >= 0 and ndigs <= 21:
                        work_slots[idx, 24 + ndigs] = digit_lut[li2 + 1]
                        work_slots[idx, 25 + ndigs] = digit_lut[li2]
                        ndigs += 2
                if rem_m >= 10:
                    rm3: i64 = i64(rem_m % 100)
                    li3: i64 = rm3 * 2
                    if ndigs >= 0 and ndigs <= 21:
                        work_slots[idx, 24 + ndigs] = digit_lut[li3 + 1]
                        work_slots[idx, 25 + ndigs] = digit_lut[li3]
                        ndigs += 2
                else:
                    if ndigs >= 0 and ndigs <= 22:
                        work_slots[idx, 24 + ndigs] = u8(48 + i64(rem_m % 10))
                        ndigs += 1

                sci_exp: i64 = exp_val + ndigs - 1
                sp: i64 = 0
                if sign != 0:
                    work_slots[idx, 0] = u8(45)
                    sp = 1
                if sci_exp >= -4 and sci_exp < 16:
                    if sci_exp < 0:
                        if sp >= 0 and sp <= 21:
                            work_slots[idx, sp] = u8(48)
                            work_slots[idx, sp + 1] = u8(46)
                            sp += 2
                        nz: i64 = (0 - sci_exp) - 1
                        if nz > 4:
                            nz = 4
                        for _z in range(0, nz):
                            if sp >= 0 and sp < 24:
                                work_slots[idx, sp] = u8(48)
                                sp += 1
                        for dj in range(0, ndigs):
                            didx: i64 = 24 + ndigs - 1 - dj
                            if didx >= 24 and didx < 48 and sp >= 0 and sp < 24:
                                work_slots[idx, sp] = work_slots[idx, didx]
                                sp += 1
                    elif sci_exp + 1 < ndigs:
                        split_p: i64 = sci_exp + 1
                        for dj in range(0, split_p):
                            didx2: i64 = 24 + ndigs - 1 - dj
                            if didx2 >= 24 and didx2 < 48 and sp >= 0 and sp < 24:
                                work_slots[idx, sp] = work_slots[idx, didx2]
                                sp += 1
                        if sp >= 0 and sp < 24:
                            work_slots[idx, sp] = u8(46)
                            sp += 1
                        for dj in range(split_p, ndigs):
                            didx3: i64 = 24 + ndigs - 1 - dj
                            if didx3 >= 24 and didx3 < 48 and sp >= 0 and sp < 24:
                                work_slots[idx, sp] = work_slots[idx, didx3]
                                sp += 1
                    else:
                        for dj in range(0, ndigs):
                            didx4: i64 = 24 + ndigs - 1 - dj
                            if didx4 >= 24 and didx4 < 48 and sp >= 0 and sp < 24:
                                work_slots[idx, sp] = work_slots[idx, didx4]
                                sp += 1
                        tz2: i64 = sci_exp + 1 - ndigs
                        for _z2 in range(0, tz2):
                            if sp >= 0 and sp < 24:
                                work_slots[idx, sp] = u8(48)
                                sp += 1
                        if sp >= 0 and sp <= 22:
                            work_slots[idx, sp] = u8(46)
                            work_slots[idx, sp + 1] = u8(48)
                            sp += 2
                else:
                    if ndigs >= 1 and ndigs <= 22 and sp >= 0 and sp < 24:
                        work_slots[idx, sp] = work_slots[idx, 24 + ndigs - 1]
                        sp += 1
                    if ndigs > 1:
                        if sp >= 0 and sp < 24:
                            work_slots[idx, sp] = u8(46)
                            sp += 1
                        for dj in range(1, ndigs):
                            didx5: i64 = 24 + ndigs - 1 - dj
                            if didx5 >= 24 and didx5 < 48 and sp >= 0 and sp < 24:
                                work_slots[idx, sp] = work_slots[idx, didx5]
                                sp += 1
                    if sp >= 0 and sp <= 19:
                        work_slots[idx, sp] = u8(101)
                        ae: i64 = sci_exp
                        if sci_exp < 0:
                            work_slots[idx, sp + 1] = u8(45)
                            ae = 0 - sci_exp
                        else:
                            work_slots[idx, sp + 1] = u8(43)
                        if ae >= 100:
                            h_dig: i64 = (ae // 100) % 10
                            t_rem: i64 = ae % 100
                            work_slots[idx, sp + 2] = u8(48 + h_dig)
                            work_slots[idx, sp + 3] = digit_lut[t_rem * 2]
                            work_slots[idx, sp + 4] = digit_lut[t_rem * 2 + 1]
                            sp += 5
                        else:
                            t_rem2: i64 = ae % 100
                            work_slots[idx, sp + 2] = digit_lut[t_rem2 * 2]
                            work_slots[idx, sp + 3] = digit_lut[t_rem2 * 2 + 1]
                            sp += 4
                work_lens[idx] = i32(sp)

        # Pass 2: Validate zero NaN/Inf and compact slots into out_buf
        pos: i64 = 0
        if emit_json_array != 0:
            out_buf[0] = u8(91)
            pos = 1
        elif off_len >= n + 1:
            out_offsets[0] = 0
        for i in range(0, n):
            slen: i64 = i64(work_lens[i])
            if slen < 0 or slen > 24:
                return -1
            if emit_json_array != 0 and i > 0:
                if pos < 0 or pos >= cap:
                    return -1
                out_buf[pos] = u8(44)
                pos += 1
            if pos < 0 or pos + slen > cap:
                return -1
            for j in range(0, slen):
                out_buf[pos + j] = work_slots[i, j]
            pos += slen
            if emit_json_array == 0 and off_len >= n + 1:
                out_offsets[i + 1] = pos
        if emit_json_array != 0:
            if pos < 0 or pos >= cap:
                return -1
            out_buf[pos] = u8(93)
            pos += 1
        return pos

    return stdlib_format_f64_json_parallel


@lru_cache(maxsize=1)
def get_render_tito_logprobs_json() -> Any:
    """Return compiled verified fused `prange` TITO RL logprobs JSON renderer kernel."""

    @verified
    def stdlib_render_tito_logprobs_json(
        ids_2d: Slice2D[i64],
        bits_2d: Slice2D[u64],
        clamp_min_bits: u64,
        clamp_min_key: u64,
        pow5_tbl: Slice[u64],
        digit_lut: Slice[u8],
        row_slots: MutSlice2D[u8],
        row_lens: MutSlice[i32],
        out_buf: MutSlice[u8],
    ) -> i64:
        requires(rows(ids_2d) >= 1)
        requires(rows(ids_2d) <= 1000000)
        requires(cols(ids_2d) >= 1)
        requires(cols(ids_2d) <= 1024)
        requires(rows(bits_2d) == rows(ids_2d))
        requires(cols(bits_2d) == cols(ids_2d))
        requires(len(pow5_tbl) == 1234)
        requires(len(digit_lut) == 200)
        requires(rows(row_slots) == rows(ids_2d))
        requires(cols(row_slots) >= 160)
        requires(cols(row_slots) <= 100000)
        requires(len(row_lens) == rows(ids_2d))
        requires(len(out_buf) >= 16)
        requires(len(out_buf) <= 1500000000)
        ensures(result >= -1)
        ensures(result <= len(out_buf))

        n: i64 = rows(ids_2d)
        k_cols: i64 = cols(ids_2d)
        rstride: i64 = cols(row_slots)
        cap: i64 = len(out_buf)
        u64_max: u64 = (u64(4294967295) << 32) | 4294967295
        sign_bit_u64: u64 = u64(1) << 63

        # Pass 1: Parallel per-row clamping, Inf rejection, top-k dedup, rank computation, and JSON rendering.
        # Layout inside row_slots[r, 0..rstride):
        #   row_slots[r, 0..24)        -> 24-byte reversed-digit scratchpad (constant bounds!)
        #   row_slots[r, 24..rstride)  -> rendered JSON bytes for row r
        for r in prange(0, n):
            has_inf: i64 = 0
            for c_chk in range(0, k_cols):
                bc0: u64 = bits_2d[r, c_chk]
                ec0: i64 = i64((bc0 >> 52) & 2047)
                mc0: u64 = bc0 & 4503599627370495
                if ec0 == 2047 and mc0 == 0:
                    has_inf = 1
            if has_inf != 0:
                row_lens[r] = i32(-1)
            else:
                sampled_id: i64 = ids_2d[r, 0]
                rank: i64 = 0
                dedup_cnt: i64 = 0
                for c1 in range(1, k_cols):
                    tid1: i64 = ids_2d[r, c1]
                    if tid1 >= 0:
                        is_dup1: i64 = 0
                        for cp1 in range(1, c1):
                            if ids_2d[r, cp1] == tid1:
                                is_dup1 = 1
                                break
                        if is_dup1 == 0:
                            dedup_cnt += 1
                            if tid1 == sampled_id and rank == 0:
                                rank = dedup_cnt
                if rank == 0:
                    rank = dedup_cnt + 1

                rp: i64 = 24
                # Emit `{"token_id":`
                row_slots[r, 24] = u8(123)  # '{'
                row_slots[r, 25] = u8(34)   # '"'
                row_slots[r, 26] = u8(116)  # 't'
                row_slots[r, 27] = u8(111)  # 'o'
                row_slots[r, 28] = u8(107)  # 'k'
                row_slots[r, 29] = u8(101)  # 'e'
                row_slots[r, 30] = u8(110)  # 'n'
                row_slots[r, 31] = u8(95)   # '_'
                row_slots[r, 32] = u8(105)  # 'i'
                row_slots[r, 33] = u8(100)  # 'd'
                row_slots[r, 34] = u8(34)   # '"'
                row_slots[r, 35] = u8(58)   # ':'
                rp = 36

                emitted_top: i64 = 0
                for c in range(0, k_cols):
                    do_emit: i64 = 1
                    cur_id: i64 = ids_2d[r, c]
                    if c >= 1:
                        if cur_id < 0:
                            do_emit = 0
                        else:
                            for cp in range(1, c):
                                if ids_2d[r, cp] == cur_id:
                                    do_emit = 0
                                    break
                    if do_emit != 0:
                        if c >= 1:
                            if emitted_top > 0 and rp >= 24 and rp < rstride:
                                row_slots[r, rp] = u8(44)  # ','
                                rp += 1
                            if rp >= 24 and rp + 12 <= rstride:
                                row_slots[r, rp] = u8(123)      # '{'
                                row_slots[r, rp + 1] = u8(34)   # '"'
                                row_slots[r, rp + 2] = u8(116)  # 't'
                                row_slots[r, rp + 3] = u8(111)  # 'o'
                                row_slots[r, rp + 4] = u8(107)  # 'k'
                                row_slots[r, rp + 5] = u8(101)  # 'e'
                                row_slots[r, rp + 6] = u8(110)  # 'n'
                                row_slots[r, rp + 7] = u8(95)   # '_'
                                row_slots[r, rp + 8] = u8(105)  # 'i'
                                row_slots[r, rp + 9] = u8(100)  # 'd'
                                row_slots[r, rp + 10] = u8(34)  # '"'
                                row_slots[r, rp + 11] = u8(58)  # ':'
                                rp += 12

                        # Format i64 cur_id using row_slots[r, 0..24) scratchpad
                        if cur_id == 0:
                            if rp >= 24 and rp < rstride:
                                row_slots[r, rp] = u8(48)
                                rp += 1
                        else:
                            iu: u64 = u64(0)
                            if cur_id < 0:
                                if rp >= 24 and rp < rstride:
                                    row_slots[r, rp] = u8(45)
                                    rp += 1
                                neg_id: i64 = 0 - (cur_id + 1)
                                iu = u64(neg_id) + 1
                            else:
                                iu = u64(cur_id)
                            ik: i64 = 0
                            for _is in range(0, 10):
                                if iu < 100:
                                    break
                                ir: i64 = i64(iu % 100)
                                iu = iu // 100
                                if ik >= 0 and ik <= 21:
                                    row_slots[r, ik] = digit_lut[ir * 2 + 1]
                                    row_slots[r, ik + 1] = digit_lut[ir * 2]
                                    ik += 2
                            if iu >= 10:
                                ir2: i64 = i64(iu % 100)
                                if ik >= 0 and ik <= 21:
                                    row_slots[r, ik] = digit_lut[ir2 * 2 + 1]
                                    row_slots[r, ik + 1] = digit_lut[ir2 * 2]
                                    ik += 2
                            else:
                                if ik >= 0 and ik <= 23:
                                    row_slots[r, ik] = u8(48 + i64(iu % 10))
                                    ik += 1
                            if ik < 0:
                                ik = 0
                            if ik > 22:
                                ik = 22
                            for ij in range(0, ik):
                                itidx: i64 = ik - 1 - ij
                                if itidx >= 0 and itidx < 24 and rp >= 24 and rp < rstride:
                                    row_slots[r, rp] = row_slots[r, itidx]
                                    rp += 1

                        # Emit `,"logprob":`
                        if rp >= 24 and rp + 11 <= rstride:
                            row_slots[r, rp] = u8(44)       # ','
                            row_slots[r, rp + 1] = u8(34)   # '"'
                            row_slots[r, rp + 2] = u8(108)  # 'l'
                            row_slots[r, rp + 3] = u8(111)  # 'o'
                            row_slots[r, rp + 4] = u8(103)  # 'g'
                            row_slots[r, rp + 5] = u8(112)  # 'p'
                            row_slots[r, rp + 6] = u8(114)  # 'r'
                            row_slots[r, rp + 7] = u8(111)  # 'o'
                            row_slots[r, rp + 8] = u8(98)   # 'b'
                            row_slots[r, rp + 9] = u8(34)   # '"'
                            row_slots[r, rp + 10] = u8(58)  # ':'
                            rp += 11

                        # Clamp NaN and < clamp_min to clamp_min_bits
                        b: u64 = bits_2d[r, c]
                        e_raw: i64 = i64((b >> 52) & 2047)
                        if e_raw == 2047:
                            b = clamp_min_bits
                        else:
                            bkey: u64 = sign_bit_u64
                            if b != sign_bit_u64:
                                if (b >> 63) != 0:
                                    bkey = u64_max ^ b
                                else:
                                    bkey = b | sign_bit_u64
                            if bkey < clamp_min_key:
                                b = clamp_min_bits

                        # Exact Ryu d2s format of b into row_slots[r, rp..]
                        sign: i64 = i64((b >> 63) & 1)
                        ieee_exp: i64 = i64((b >> 52) & 2047)
                        ieee_mant: u64 = b & 4503599627370495
                        if ieee_exp == 0 and ieee_mant == 0:
                            if sign != 0:
                                if rp >= 24 and rp + 4 <= rstride:
                                    row_slots[r, rp] = u8(45)
                                    row_slots[r, rp + 1] = u8(48)
                                    row_slots[r, rp + 2] = u8(46)
                                    row_slots[r, rp + 3] = u8(48)
                                    rp += 4
                            else:
                                if rp >= 24 and rp + 3 <= rstride:
                                    row_slots[r, rp] = u8(48)
                                    row_slots[r, rp + 1] = u8(46)
                                    row_slots[r, rp + 2] = u8(48)
                                    rp += 3
                        else:
                            e2: i64 = -1076
                            m2: u64 = ieee_mant
                            if ieee_exp != 0:
                                e2 = ieee_exp - 1077
                                m2 = u64(4503599627370496) | ieee_mant
                            even: i64 = 0
                            if (m2 & 1) == 0:
                                even = 1
                            mv: u64 = m2 * 4
                            mp: u64 = mv + 2
                            mm_shift: i64 = 0
                            if ieee_mant != 0 or ieee_exp <= 1:
                                mm_shift = 1
                            mm: u64 = mv
                            if mm_shift == 1:
                                if mv >= 2:
                                    mm = mv - 2
                            else:
                                if mv >= 1:
                                    mm = mv - 1

                            vr_tz: i64 = 0
                            vm_tz: i64 = 0
                            last_d: i64 = 0
                            e10: i64 = 0
                            tbl_base: i64 = 0
                            shift_d: i64 = 58
                            q_val: i64 = 0

                            if e2 >= 0:
                                q_val = (e2 * 78913) >> 18
                                if e2 > 3:
                                    q_val -= 1
                                if q_val < 0:
                                    q_val = 0
                                if q_val > 290:
                                    q_val = 290
                                e10 = q_val
                                p5b: i64 = ((q_val * 1217359) >> 19) + 1
                                k_val: i64 = 125 + p5b - 1
                                shift_d = -e2 + q_val + k_val - 64
                                tbl_base = q_val * 2
                            else:
                                neg_e2: i64 = 0 - e2
                                q_val = (neg_e2 * 732923) >> 20
                                if neg_e2 > 1:
                                    q_val -= 1
                                if q_val < 0:
                                    q_val = 0
                                e10 = q_val + e2
                                i_val: i64 = neg_e2 - q_val
                                if i_val < 0:
                                    i_val = 0
                                if i_val > 325:
                                    i_val = 325
                                p5b2: i64 = ((i_val * 1217359) >> 19) + 1
                                k_val2: i64 = p5b2 - 125
                                shift_d = q_val - k_val2 - 64
                                tbl_base = 582 + i_val * 2

                            if shift_d < 1:
                                shift_d = 1
                            if shift_d > 63:
                                shift_d = 63
                            inv_d: i64 = 64 - shift_d
                            mlo: u64 = pow5_tbl[tbl_base]
                            mhi: u64 = pow5_tbl[tbl_base + 1]
                            lo0: u64 = mlo & 4294967295
                            lo1: u64 = mlo >> 32
                            hi0: u64 = mhi & 4294967295
                            hi1: u64 = mhi >> 32

                            vr: u64 = u64(0)
                            vp: u64 = u64(0)
                            vm: u64 = u64(0)
                            for which in range(0, 3):
                                m_cur: u64 = mv
                                if which == 1:
                                    m_cur = mp
                                elif which == 2:
                                    m_cur = mm
                                m0: u64 = m_cur & 4294967295
                                m1: u64 = (m_cur >> 32) & 16777215
                                p00: u64 = m0 * lo0
                                p01: u64 = m0 * lo1
                                p10: u64 = m1 * lo0
                                p11: u64 = m1 * lo1
                                mid_a: u64 = (p00 >> 32) + (p01 & 4294967295) + (p10 & 4294967295)
                                b0_hi: u64 = p11 + (p01 >> 32) + (p10 >> 32) + (mid_a >> 32)
                                q00: u64 = m0 * hi0
                                q01: u64 = m0 * hi1
                                q10: u64 = m1 * hi0
                                q11: u64 = m1 * hi1
                                mid_b: u64 = (q00 >> 32) + (q01 & 4294967295) + (q10 & 4294967295)
                                b2_lo: u64 = ((mid_b & 4294967295) << 32) | (q00 & 4294967295)
                                b2_hi: u64 = q11 + (q01 >> 32) + (q10 >> 32) + (mid_b >> 32)
                                s_lo: u64 = (b0_hi & 4294967295) + (b2_lo & 4294967295)
                                s_hi: u64 = (b0_hi >> 32) + (b2_lo >> 32) + (s_lo >> 32)
                                mid_lo: u64 = ((s_hi & 4294967295) << 32) | (s_lo & 4294967295)
                                top_hi: u64 = b2_hi + (s_hi >> 32)
                                res: u64 = (mid_lo >> shift_d) | (top_hi << inv_d)
                                if which == 0:
                                    vr = res
                                elif which == 1:
                                    vp = res
                                else:
                                    vm = res

                            if e2 >= 0:
                                if q_val <= 21:
                                    if (mv % 5) == 0:
                                        tv: u64 = mv
                                        c5: i64 = 0
                                        for _p5 in range(0, 22):
                                            if (tv % 5) != 0:
                                                break
                                            tv = tv // 5
                                            c5 += 1
                                        if c5 >= q_val:
                                            vr_tz = 1
                                    elif even != 0:
                                        tm: u64 = mm
                                        c5m: i64 = 0
                                        for _p5m in range(0, 22):
                                            if (tm % 5) != 0:
                                                break
                                            tm = tm // 5
                                            c5m += 1
                                        if c5m >= q_val:
                                            vm_tz = 1
                                    else:
                                        tp: u64 = mp
                                        c5p: i64 = 0
                                        for _p5p in range(0, 22):
                                            if (tp % 5) != 0:
                                                break
                                            tp = tp // 5
                                            c5p += 1
                                        if c5p >= q_val:
                                            if vp >= 1:
                                                vp = vp - 1
                            else:
                                if q_val <= 1:
                                    vr_tz = 1
                                    if even != 0:
                                        if mm_shift == 1:
                                            vm_tz = 1
                                    else:
                                        if vp >= 1:
                                            vp = vp - 1
                                elif q_val < 63:
                                    sh2: i64 = 65 - q_val
                                    if sh2 >= 1 and sh2 <= 63:
                                        if (mv << sh2) == 0:
                                            vr_tz = 1

                            removed: i64 = 0
                            out_m: u64 = u64(0)
                            if vm_tz != 0 or vr_tz != 0:
                                for _t1 in range(0, 22):
                                    vp10: u64 = vp // 10
                                    vm10: u64 = vm // 10
                                    if vp10 <= vm10:
                                        break
                                    if (vm % 10) != 0:
                                        vm_tz = 0
                                    if last_d != 0:
                                        vr_tz = 0
                                    last_d = i64(vr % 10)
                                    vr = vr // 10
                                    vp = vp10
                                    vm = vm10
                                    removed += 1
                                if vm_tz != 0:
                                    for _t2 in range(0, 22):
                                        if (vm % 10) != 0:
                                            break
                                        if last_d != 0:
                                            vr_tz = 0
                                        last_d = i64(vr % 10)
                                        vr = vr // 10
                                        vp = vp // 10
                                        vm = vm // 10
                                        removed += 1
                                if vr_tz != 0 and last_d == 5 and (vr % 2) == 0:
                                    last_d = 4
                                do_inc: i64 = 0
                                if last_d >= 5:
                                    do_inc = 1
                                elif vr == vm and (even == 0 or vm_tz == 0):
                                    do_inc = 1
                                out_m = vr
                                if do_inc != 0 and vr < 9223372036854775807:
                                    out_m = vr + 1
                            else:
                                ru: i64 = 0
                                vp100: u64 = vp // 100
                                vm100: u64 = vm // 100
                                if vp100 > vm100:
                                    if (vr % 100) >= 50:
                                        ru = 1
                                    vr = vr // 100
                                    vp = vp100
                                    vm = vm100
                                    removed += 2
                                for _t3 in range(0, 22):
                                    vp10b: u64 = vp // 10
                                    vm10b: u64 = vm // 10
                                    if vp10b <= vm10b:
                                        break
                                    if (vr % 10) >= 5:
                                        ru = 1
                                    else:
                                        ru = 0
                                    vr = vr // 10
                                    vp = vp10b
                                    vm = vm10b
                                    removed += 1
                                out_m = vr
                                if (vr == vm or ru != 0) and vr < 9223372036854775807:
                                    out_m = vr + 1

                            exp_val: i64 = e10 + removed
                            for _tz in range(0, 20):
                                if out_m < 10 or (out_m % 10) != 0:
                                    break
                                out_m = out_m // 10
                                exp_val += 1

                            ndigs: i64 = 0
                            rem_m: u64 = out_m
                            for _d in range(0, 10):
                                if rem_m < 100:
                                    break
                                rm2: i64 = i64(rem_m % 100)
                                rem_m = rem_m // 100
                                li2: i64 = rm2 * 2
                                if ndigs >= 0 and ndigs <= 21:
                                    row_slots[r, ndigs] = digit_lut[li2 + 1]
                                    row_slots[r, ndigs + 1] = digit_lut[li2]
                                    ndigs += 2
                            if rem_m >= 10:
                                rm3: i64 = i64(rem_m % 100)
                                li3: i64 = rm3 * 2
                                if ndigs >= 0 and ndigs <= 21:
                                    row_slots[r, ndigs] = digit_lut[li3 + 1]
                                    row_slots[r, ndigs + 1] = digit_lut[li3]
                                    ndigs += 2
                            else:
                                if ndigs >= 0 and ndigs <= 23:
                                    row_slots[r, ndigs] = u8(48 + i64(rem_m % 10))
                                    ndigs += 1

                            if ndigs < 1:
                                ndigs = 1
                            if ndigs > 22:
                                ndigs = 22
                            sci_exp: i64 = exp_val + ndigs - 1
                            if sign != 0 and rp >= 24 and rp < rstride:
                                row_slots[r, rp] = u8(45)
                                rp += 1
                            if sci_exp >= -4 and sci_exp < 16:
                                if sci_exp < 0:
                                    if rp >= 24 and rp + 2 <= rstride:
                                        row_slots[r, rp] = u8(48)
                                        row_slots[r, rp + 1] = u8(46)
                                        rp += 2
                                    nz: i64 = (0 - sci_exp) - 1
                                    if nz > 4:
                                        nz = 4
                                    for _z in range(0, nz):
                                        if rp >= 24 and rp < rstride:
                                            row_slots[r, rp] = u8(48)
                                            rp += 1
                                    for dj in range(0, ndigs):
                                        didx: i64 = ndigs - 1 - dj
                                        if didx >= 0 and didx < 24 and rp >= 24 and rp < rstride:
                                            row_slots[r, rp] = row_slots[r, didx]
                                            rp += 1
                                elif sci_exp + 1 < ndigs:
                                    split_p: i64 = sci_exp + 1
                                    for dj in range(0, split_p):
                                        didx2: i64 = ndigs - 1 - dj
                                        if didx2 >= 0 and didx2 < 24 and rp >= 24 and rp < rstride:
                                            row_slots[r, rp] = row_slots[r, didx2]
                                            rp += 1
                                    if rp >= 24 and rp < rstride:
                                        row_slots[r, rp] = u8(46)
                                        rp += 1
                                    for dj in range(split_p, ndigs):
                                        didx3: i64 = ndigs - 1 - dj
                                        if didx3 >= 0 and didx3 < 24 and rp >= 24 and rp < rstride:
                                            row_slots[r, rp] = row_slots[r, didx3]
                                            rp += 1
                                else:
                                    for dj in range(0, ndigs):
                                        didx4: i64 = ndigs - 1 - dj
                                        if didx4 >= 0 and didx4 < 24 and rp >= 24 and rp < rstride:
                                            row_slots[r, rp] = row_slots[r, didx4]
                                            rp += 1
                                    tz2: i64 = sci_exp + 1 - ndigs
                                    if tz2 < 0:
                                        tz2 = 0
                                    if tz2 > 16:
                                        tz2 = 16
                                    for _z2 in range(0, tz2):
                                        if rp >= 24 and rp < rstride:
                                            row_slots[r, rp] = u8(48)
                                            rp += 1
                                    if rp >= 24 and rp + 2 <= rstride:
                                        row_slots[r, rp] = u8(46)
                                        row_slots[r, rp + 1] = u8(48)
                                        rp += 2
                            else:
                                if ndigs >= 1 and ndigs <= 24 and rp >= 24 and rp < rstride:
                                    row_slots[r, rp] = row_slots[r, ndigs - 1]
                                    rp += 1
                                if ndigs > 1:
                                    if rp >= 24 and rp < rstride:
                                        row_slots[r, rp] = u8(46)
                                        rp += 1
                                    for dj in range(1, ndigs):
                                        didx5: i64 = ndigs - 1 - dj
                                        if didx5 >= 0 and didx5 < 24 and rp >= 24 and rp < rstride:
                                            row_slots[r, rp] = row_slots[r, didx5]
                                            rp += 1
                                if rp >= 24 and rp + 5 <= rstride:
                                    row_slots[r, rp] = u8(101)
                                    ae: i64 = sci_exp
                                    if sci_exp < 0:
                                        row_slots[r, rp + 1] = u8(45)
                                        ae = 0 - sci_exp
                                    else:
                                        row_slots[r, rp + 1] = u8(43)
                                    if ae >= 100:
                                        h_dig: i64 = (ae // 100) % 10
                                        t_rem: i64 = ae % 100
                                        row_slots[r, rp + 2] = u8(48 + h_dig)
                                        row_slots[r, rp + 3] = digit_lut[t_rem * 2]
                                        row_slots[r, rp + 4] = digit_lut[t_rem * 2 + 1]
                                        rp += 5
                                    else:
                                        t_rem2: i64 = ae % 100
                                        row_slots[r, rp + 2] = digit_lut[t_rem2 * 2]
                                        row_slots[r, rp + 3] = digit_lut[t_rem2 * 2 + 1]
                                        rp += 4

                        if c == 0:
                            # Emit `,"rank":`
                            if rp >= 24 and rp + 8 <= rstride:
                                row_slots[r, rp] = u8(44)       # ','
                                row_slots[r, rp + 1] = u8(34)   # '"'
                                row_slots[r, rp + 2] = u8(114)  # 'r'
                                row_slots[r, rp + 3] = u8(97)   # 'a'
                                row_slots[r, rp + 4] = u8(110)  # 'n'
                                row_slots[r, rp + 5] = u8(107)  # 'k'
                                row_slots[r, rp + 6] = u8(34)   # '"'
                                row_slots[r, rp + 7] = u8(58)   # ':'
                                rp += 8
                            ru_v: u64 = u64(rank)
                            rk: i64 = 0
                            for _rs in range(0, 4):
                                if ru_v < 100:
                                    break
                                rr: i64 = i64(ru_v % 100)
                                ru_v = ru_v // 100
                                if rk >= 0 and rk <= 21:
                                    row_slots[r, rk] = digit_lut[rr * 2 + 1]
                                    row_slots[r, rk + 1] = digit_lut[rr * 2]
                                    rk += 2
                            if ru_v >= 10:
                                rr2: i64 = i64(ru_v % 100)
                                if rk >= 0 and rk <= 21:
                                    row_slots[r, rk] = digit_lut[rr2 * 2 + 1]
                                    row_slots[r, rk + 1] = digit_lut[rr2 * 2]
                                    rk += 2
                            else:
                                if rk >= 0 and rk <= 23:
                                    row_slots[r, rk] = u8(48 + i64(ru_v % 10))
                                    rk += 1
                            if rk < 1:
                                rk = 1
                            if rk > 8:
                                rk = 8
                            for rj in range(0, rk):
                                rtidx: i64 = rk - 1 - rj
                                if rtidx >= 0 and rtidx < 24 and rp >= 24 and rp < rstride:
                                    row_slots[r, rp] = row_slots[r, rtidx]
                                    rp += 1
                            # Emit `,"top_logprobs":[`
                            if rp >= 24 and rp + 17 <= rstride:
                                row_slots[r, rp] = u8(44)       # ','
                                row_slots[r, rp + 1] = u8(34)   # '"'
                                row_slots[r, rp + 2] = u8(116)  # 't'
                                row_slots[r, rp + 3] = u8(111)  # 'o'
                                row_slots[r, rp + 4] = u8(112)  # 'p'
                                row_slots[r, rp + 5] = u8(95)   # '_'
                                row_slots[r, rp + 6] = u8(108)  # 'l'
                                row_slots[r, rp + 7] = u8(111)  # 'o'
                                row_slots[r, rp + 8] = u8(103)  # 'g'
                                row_slots[r, rp + 9] = u8(112)  # 'p'
                                row_slots[r, rp + 10] = u8(114) # 'r'
                                row_slots[r, rp + 11] = u8(111) # 'o'
                                row_slots[r, rp + 12] = u8(98)  # 'b'
                                row_slots[r, rp + 13] = u8(115) # 's'
                                row_slots[r, rp + 14] = u8(34)  # '"'
                                row_slots[r, rp + 15] = u8(58)  # ':'
                                row_slots[r, rp + 16] = u8(91)  # '['
                                rp += 17
                        else:
                            if rp >= 24 and rp < rstride:
                                row_slots[r, rp] = u8(125)  # '}'
                                rp += 1
                            emitted_top += 1

                # Close `]}`
                if rp >= 24 and rp + 2 <= rstride:
                    row_slots[r, rp] = u8(93)   # ']'
                    row_slots[r, rp + 1] = u8(125)  # '}'
                    rp += 2
                row_lens[r] = i32(rp - 24)

        # Pass 2: Validate zero Inf and compact all rows into `[row0,row1,...]`
        max_payload: i64 = rstride - 24
        pos: i64 = 1
        out_buf[0] = u8(91)  # '['
        for r2 in range(0, n):
            rlen: i64 = i64(row_lens[r2])
            if rlen < 0 or rlen > max_payload:
                return -1
            if r2 > 0:
                if pos < 0 or pos >= cap:
                    return -1
                out_buf[pos] = u8(44)  # ','
                pos += 1
            if pos < 0 or pos + rlen > cap:
                return -1
            for j in range(0, rlen):
                src_col: i64 = 24 + j
                if src_col >= 24 and src_col < rstride:
                    out_buf[pos + j] = row_slots[r2, src_col]
            pos += rlen
        if pos < 0 or pos >= cap:
            return -1
        out_buf[pos] = u8(93)  # ']'
        pos += 1
        return pos

    return stdlib_render_tito_logprobs_json


# ---------------------------------------------------------------------------
# Public Python Wrappers (NumPy zero-copy fast path + Pure-Python fallback)
# ---------------------------------------------------------------------------


def _as_i64_1d(values: Any) -> PyTuple[Any, int, bool]:
    """Return `(buf, n, is_numpy)` for a 1D `i64` input sequence/array."""
    if np is not None:
        arr = np.ascontiguousarray(values, dtype=np.int64).ravel()
        return arr, int(arr.size), True
    seq = list(values)
    return array("q", (int(x) for x in seq)), len(seq), False


def _as_f64_u64_bits_1d(values: Any) -> PyTuple[Any, int, bool]:
    """Return `(u64_bits_buf, n, is_numpy)` zero-copy in NumPy or `array('Q')` in pure Python."""
    if np is not None:
        arr = np.ascontiguousarray(values, dtype=np.float64).ravel()
        return arr.view(np.uint64), int(arr.size), True
    seq = list(values)
    f_arr = array("d", (float(x) for x in seq))
    q_arr = array("Q")
    q_arr.frombytes(f_arr.tobytes())
    return q_arr, len(seq), False


def format_i64_ascii(values: Any) -> PyTuple[bytes, Any]:
    """Format 1D `i64` values to contiguous ASCII bytes plus CSR-style `offsets` of length `N + 1`.

    Element `i` is `buf[offsets[i] : offsets[i + 1]]`.
    Returns `(bytes, np.ndarray[int64])` when NumPy is installed, or `(bytes, list[int])` otherwise.
    """
    buf_in, n, use_np = _as_i64_1d(values)
    if n == 0:
        if use_np:
            return b"", np.zeros(1, dtype=np.int64)
        return b"", [0]
    cap = max(24, n * 21 + 4)
    if use_np:
        out_buf = _get_tls_u8_1d("i64_out", cap)
        out_offsets = np.empty(n + 1, dtype=np.int64)
        if n >= _PARALLEL_THRESHOLD:
            work_slots = _get_tls_u8_2d("i64_slots", n, 24)
            work_starts = _get_tls_i32_1d("i64_starts", n)
            written = int(
                get_format_i64_ascii_parallel()(
                    buf_in, _get_digit_lut_np(), work_slots, work_starts, out_buf, out_offsets, 0
                )
            )
        else:
            written = int(get_format_i64_ascii()(buf_in, _get_digit_lut_np(), out_buf, out_offsets, 0))
        if written < 0:
            raise RuntimeError("format_i64_ascii: output buffer overflow")
        return memoryview(out_buf[:written]).tobytes(), out_offsets
    out_ba = bytearray(cap)
    out_off = array("q", [0]) * (n + 1)
    written = int(get_format_i64_ascii()(buf_in, _get_digit_lut_bytes(), out_ba, out_off, 0))
    if written < 0:
        raise RuntimeError("format_i64_ascii: output buffer overflow")
    return bytes(out_ba[:written]), list(out_off)


def format_i64_json_array(values: Any) -> bytes:
    """Format 1D `i64` values directly into a compact RFC 8259 JSON array `[v0,v1,...]`."""
    buf_in, n, use_np = _as_i64_1d(values)
    if n == 0:
        return b"[]"
    cap = max(24, n * 21 + 4)
    if use_np:
        out_buf = _get_tls_u8_1d("i64_out", cap)
        dummy_off = np.empty(1, dtype=np.int64)
        if n >= _PARALLEL_THRESHOLD:
            work_slots = _get_tls_u8_2d("i64_slots", n, 24)
            work_starts = _get_tls_i32_1d("i64_starts", n)
            written = int(
                get_format_i64_ascii_parallel()(
                    buf_in, _get_digit_lut_np(), work_slots, work_starts, out_buf, dummy_off, 1
                )
            )
        else:
            written = int(get_format_i64_ascii()(buf_in, _get_digit_lut_np(), out_buf, dummy_off, 1))
        if written < 0:
            raise RuntimeError("format_i64_json_array: output buffer overflow")
        return memoryview(out_buf[:written]).tobytes()
    out_ba = bytearray(cap)
    dummy_off_py = array("q", [0])
    written = int(get_format_i64_ascii()(buf_in, _get_digit_lut_bytes(), out_ba, dummy_off_py, 1))
    if written < 0:
        raise RuntimeError("format_i64_json_array: output buffer overflow")
    return bytes(out_ba[:written])


def format_f64_json(values: Any) -> PyTuple[bytes, Any]:
    """Format 1D `f64` values via verified Ryu shortest-round-trip into `(buf_bytes, offsets)`.

    Element `i` is `buf[offsets[i] : offsets[i + 1]]`.
    Raises `ValueError` if any value is `NaN`, `+Inf`, or `-Inf`.
    """
    bits_in, n, use_np = _as_f64_u64_bits_1d(values)
    if n == 0:
        if use_np:
            return b"", np.zeros(1, dtype=np.int64)
        return b"", [0]
    cap = max(32, n * 25 + 4)
    if use_np:
        out_buf = _get_tls_u8_1d("f64_out", cap)
        out_offsets = np.empty(n + 1, dtype=np.int64)
        if n >= _PARALLEL_THRESHOLD:
            work_slots = _get_tls_u8_2d("f64_slots", n, 48)
            work_lens = _get_tls_i32_1d("f64_lens", n)
            written = int(
                get_format_f64_json_parallel()(
                    bits_in,
                    _get_ryu_pow5_table_np(),
                    _get_digit_lut_np(),
                    work_slots,
                    work_lens,
                    out_buf,
                    out_offsets,
                    0,
                )
            )
        else:
            written = int(
                get_format_f64_json()(
                    bits_in,
                    _get_ryu_pow5_table_np(),
                    _get_digit_lut_np(),
                    out_buf,
                    out_offsets,
                    0,
                )
            )
        if written < 0:
            raise ValueError("format_f64_json: non-finite IEEE-754 value (NaN or +/-Inf) is not valid RFC 8259 JSON")
        return memoryview(out_buf[:written]).tobytes(), out_offsets
    out_ba = bytearray(cap)
    out_off = array("q", [0]) * (n + 1)
    written = int(
        get_format_f64_json()(
            bits_in,
            _get_ryu_pow5_table_array(),
            _get_digit_lut_bytes(),
            out_ba,
            out_off,
            0,
        )
    )
    if written < 0:
        raise ValueError("format_f64_json: non-finite IEEE-754 value (NaN or +/-Inf) is not valid RFC 8259 JSON")
    return bytes(out_ba[:written]), list(out_off)


def format_f64_json_array(values: Any) -> bytes:
    """Format 1D `f64` values via verified Ryu shortest-round-trip into RFC 8259 JSON `[v0,v1,...]`.

    Raises `ValueError` if any value is `NaN`, `+Inf`, or `-Inf`.
    """
    bits_in, n, use_np = _as_f64_u64_bits_1d(values)
    if n == 0:
        return b"[]"
    cap = max(32, n * 25 + 4)
    if use_np:
        out_buf = _get_tls_u8_1d("f64_out", cap)
        dummy_off = np.empty(1, dtype=np.int64)
        if n >= _PARALLEL_THRESHOLD:
            work_slots = _get_tls_u8_2d("f64_slots", n, 48)
            work_lens = _get_tls_i32_1d("f64_lens", n)
            written = int(
                get_format_f64_json_parallel()(
                    bits_in,
                    _get_ryu_pow5_table_np(),
                    _get_digit_lut_np(),
                    work_slots,
                    work_lens,
                    out_buf,
                    dummy_off,
                    1,
                )
            )
        else:
            written = int(
                get_format_f64_json()(
                    bits_in,
                    _get_ryu_pow5_table_np(),
                    _get_digit_lut_np(),
                    out_buf,
                    dummy_off,
                    1,
                )
            )
        if written < 0:
            raise ValueError(
                "format_f64_json_array: non-finite IEEE-754 value (NaN or +/-Inf) is not valid RFC 8259 JSON"
            )
        return memoryview(out_buf[:written]).tobytes()
    out_ba = bytearray(cap)
    dummy_off_py = array("q", [0])
    written = int(
        get_format_f64_json()(
            bits_in,
            _get_ryu_pow5_table_array(),
            _get_digit_lut_bytes(),
            out_ba,
            dummy_off_py,
            1,
        )
    )
    if written < 0:
        raise ValueError(
            "format_f64_json_array: non-finite IEEE-754 value (NaN or +/-Inf) is not valid RFC 8259 JSON"
        )
    return bytes(out_ba[:written])


def render_tito_logprobs_json(
    ids_2d: Any,
    vals_2d: Any,
    clamp_min: float = -9999.0,
) -> bytes:
    """Render an `[N, K]` TITO RL logprobs block into compact RFC 8259 JSON bytes.

    Each row `r` renders:
        `{"token_id":<id>,"logprob":<val>,"rank":<rank>,"top_logprobs":[{"token_id":<tid>,"logprob":<lp>},...]}`
    with:
      - `NaN` values clamped to `clamp_min`
      - values `< clamp_min` clamped to `clamp_min`
      - `+/-Inf` rejected with `ValueError`
      - negative candidate IDs (`-1`) omitted from `top_logprobs`
      - duplicate top-k candidate IDs deduplicated keeping first occurrence
      - 1-based `rank` of sampled token (`ids_2d[r, 0]`) in deduplicated `top_logprobs`
        (or `len(top_logprobs) + 1` if not present).
    """
    cmin = float(clamp_min)
    if not math.isfinite(cmin):
        raise ValueError(f"clamp_min must be finite, got {clamp_min!r}")
    cmin_bits = _f64_to_u64_bits(cmin)
    cmin_key = _f64_bits_to_order_key(cmin_bits)

    if np is not None:
        ids_arr = np.ascontiguousarray(ids_2d, dtype=np.int64)
        vals_arr = np.ascontiguousarray(vals_2d, dtype=np.float64)
        if ids_arr.ndim != 2 or vals_arr.ndim != 2:
            raise ValueError(f"ids_2d and vals_2d must be 2D, got shapes {ids_arr.shape} and {vals_arr.shape}")
        if ids_arr.shape != vals_arr.shape:
            raise ValueError(f"Shape mismatch: ids_2d={ids_arr.shape} vs vals_2d={vals_arr.shape}")
        n, k = int(ids_arr.shape[0]), int(ids_arr.shape[1])
        if n == 0:
            return b"[]"
        if k < 1:
            raise ValueError("ids_2d and vals_2d must have at least 1 column (sampled token)")
        row_stride = max(160, 144 + (k - 1) * 72 + 24)
        cap = max(16, n * (row_stride - 24 + 1) + 4)
        bits_arr = vals_arr.view(np.uint64)
        row_slots = _get_tls_u8_2d("tito_slots", n, row_stride)
        row_lens = _get_tls_i32_1d("tito_lens", n)
        out_buf = _get_tls_u8_1d("tito_out", cap)
        written = int(
            get_render_tito_logprobs_json()(
                ids_arr,
                bits_arr,
                cmin_bits,
                cmin_key,
                _get_ryu_pow5_table_np(),
                _get_digit_lut_np(),
                row_slots,
                row_lens,
                out_buf,
            )
        )
        if written < 0:
            raise ValueError("render_tito_logprobs_json: +/-Inf logprob is not valid RFC 8259 JSON")
        return memoryview(out_buf[:written]).tobytes()

    # Pure-Python zero-NumPy fallback via 2D PEP-3118 memoryviews
    id_rows = [list(row) for row in ids_2d]
    val_rows = [list(row) for row in vals_2d]
    n = len(id_rows)
    if n != len(val_rows):
        raise ValueError(f"Row count mismatch: {n} vs {len(val_rows)}")
    if n == 0:
        return b"[]"
    k = len(id_rows[0])
    if k < 1:
        raise ValueError("ids_2d and vals_2d must have at least 1 column")
    flat_ids = array("q")
    flat_vals = array("d")
    for r in range(n):
        if len(id_rows[r]) != k or len(val_rows[r]) != k:
            raise ValueError("Ragged 2D input is not supported")
        flat_ids.extend(int(x) for x in id_rows[r])
        flat_vals.extend(float(x) for x in val_rows[r])
    row_stride = max(160, 144 + (k - 1) * 72 + 24)
    cap = max(16, n * (row_stride - 24 + 1) + 4)
    ids_mv = memoryview(flat_ids).cast("B").cast("q", shape=(n, k))
    bits_mv = memoryview(flat_vals).cast("B").cast("Q", shape=(n, k))
    slots_ba = bytearray(n * row_stride)
    slots_mv = memoryview(slots_ba).cast("B", shape=(n, row_stride))
    lens_arr = array("i", [0]) * n
    out_ba = bytearray(cap)
    written = int(
        get_render_tito_logprobs_json()(
            ids_mv,
            bits_mv,
            cmin_bits,
            cmin_key,
            _get_ryu_pow5_table_array(),
            _get_digit_lut_bytes(),
            slots_mv,
            lens_arr,
            out_ba,
        )
    )
    if written < 0:
        raise ValueError("render_tito_logprobs_json: +/-Inf logprob is not valid RFC 8259 JSON")
    return bytes(out_ba[:written])
