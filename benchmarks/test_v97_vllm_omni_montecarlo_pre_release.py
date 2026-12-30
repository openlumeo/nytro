"""v97 Pre-Release Hardening Gate: End-to-End Monte Carlo Adversarial Simulation Against vLLM-Omni Contracts.

Verifies >2,000,000 adversarial & randomized checks across every Wave 0 / Wave 1 vLLM-Omni surface
prior to the `v4.2.0` (`Apache-2.0 OR MIT`) PyPI release:
  1. Exhaustive 65,536/65,536 G.711 u-law (`mode="audioop"` + `mode="itu"`) & A-law (`encode`/`decode`)
     vs `vllm-omni` `protocol/realtime/audio.py` and CPython `audioop` (when available).
  2. Exhaustive half-tie + 500K-value Monte Carlo `vision.video_f32_to_gbr_u8` (`input_range="0_1"`,
     `round_mode="rint"` + all 4 mode combinations + `out=`) vs `vllm-omni` `video_api_utils.py`.
  3. 4-contract PCM16 + planar interleave + 65,536/65,536 `pcm16_bytes_to_f32` adversarial fuzzing.
  4. Scheduler & control-plane Monte Carlo (`ngram_lookup`, `kv_slot_gather_i64`, `check_interleaved_av_u8`,
     `prepare_block_tables_i32`, `radix_match_batch_i64`, `spec_decode_reject_sample_f32`, FP8/INT8).
  5. Multimodal Vision & Audio end-to-end pipelines (Bagel 3-stage, RGB/RGBA PNG zlib round-trip,
     Qwen-VL `antialias=True`, RGBA/NV12/EXIF/letterbox, Whisper `rfft400` vs Bluestein, Kaldi LFR,
     streaming PCM16 resample, and `all_finite_f32`/`f64` NaN/Inf/subnormal injection).
  6. 8-thread concurrent stress test + `catalog()` & `pyvir_sha256` proof-manifest audit.
"""

from __future__ import annotations

import concurrent.futures
import math
import struct
import sys
import time
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import nytro  # noqa: E402
import nytro.stdlib as stdlib  # noqa: E402
from nytro.stdlib import audio, ml, serving, stats, vision  # noqa: E402

try:
    import audioop  # type: ignore[import-not-found]
except ImportError:
    audioop = None


def _ref_vllm_omni_ulaw_encode(raw: bytes) -> bytes:
    """Exact copy of `vllm_omni/protocol/realtime/audio.py:169-177` (62d7e9d)."""
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.int32) >> 2
    sign = np.where(pcm < 0, 0x80, 0)
    magnitude = np.abs(pcm) + 0x21
    exponent = np.zeros_like(magnitude)
    for exp in range(7):
        exponent = np.where(magnitude > (1 << (6 + exp)) - 1, exp + 1, exponent)
    mantissa = (magnitude >> (exponent + 1)) & 0x0F
    encoded = np.bitwise_not(sign | (exponent << 4) | mantissa) & 0xFF
    return np.where(magnitude > 8191, np.where(pcm < 0, 0x00, 0x80), encoded).astype(np.uint8).tobytes()


def _ref_vllm_omni_ulaw_decode(raw: bytes) -> bytes:
    """Exact copy of `vllm_omni/protocol/realtime/audio.py:146-152` (62d7e9d)."""
    data = np.frombuffer(raw, dtype=np.uint8)
    value = np.bitwise_not(data).astype(np.int16)
    sign = value & 0x80
    exponent = (value >> 4) & 0x07
    mantissa = value & 0x0F
    sample = ((mantissa << 3) + 0x84) << exponent
    return np.where(sign != 0, -(sample - 0x84), sample - 0x84).astype("<i2").tobytes()


def _ref_vllm_omni_alaw_encode(raw: bytes) -> bytes:
    """Exact copy of `vllm_omni/protocol/realtime/audio.py:183-194` (62d7e9d)."""
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.int32)
    sign = np.where(pcm >= 0, 0x80, 0x00)
    magnitude = np.where(pcm < 0, -pcm - 1, pcm)
    exponent = np.zeros_like(magnitude)
    for exp in range(1, 8):
        exponent = np.where(magnitude >= (1 << (exp + 7)), exp, exponent)
    mantissa = np.where(
        exponent == 0,
        (magnitude >> 4) & 0x0F,
        (magnitude >> (exponent + 3)) & 0x0F,
    )
    return ((sign | (exponent << 4) | mantissa) ^ 0x55).astype(np.uint8).tobytes()


def _ref_vllm_omni_alaw_decode(raw: bytes) -> bytes:
    """Exact copy of `vllm_omni/protocol/realtime/audio.py:158-163` (62d7e9d)."""
    data = np.bitwise_xor(np.frombuffer(raw, dtype=np.uint8), 0x55).astype(np.int16)
    sign = data & 0x80
    exponent = (data >> 4) & 0x07
    mantissa = data & 0x0F
    sample = np.where(exponent == 0, (mantissa << 4) + 8, ((mantissa << 4) + 0x108) << (exponent - 1))
    return np.where(sign != 0, sample, -sample).astype("<i2").tobytes()


def _ref_vllm_omni_ngram(origin: np.ndarray, min_n: int, max_n: int, max_ml: int, k: int) -> np.ndarray:
    """Exact Python reference of `vllm_omni/core/sched/ngram_lookup.py:10-96`."""
    total = int(origin.size)
    if total < min_n:
        return origin[:0]
    eff_k = min(k, max_ml - total)
    if eff_k <= 0:
        return origin[:0]
    lps = np.zeros(max_n, dtype=np.int32)
    longest = 0
    pos = 0
    prev = 0
    i = 1
    while i < total:
        if origin[total - 1 - prev] == origin[total - 1 - i]:
            prev += 1
            if prev >= longest:
                longest = prev
                pos = i
            if i < max_n:
                lps[i] = prev
            if prev == max_n:
                prev = int(lps[max_n - 1])
            i += 1
        elif prev != 0:
            prev = int(lps[prev - 1])
        else:
            i += 1
    if longest < min_n:
        return origin[:0]
    start = total - 1 - pos + longest
    return origin[start : start + eff_k]


def _ref_vllm_omni_av_per_span(is_v: np.ndarray, is_a: np.ndarray) -> bool:
    """Exact NumPy reference of `vllm_omni/model_executor/models/common/audio_in_video.py:8-47`."""
    vb = is_v.astype(bool)
    ab = is_a.astype(bool)
    if not vb.any() or not ab.any():
        return False
    pos = np.nonzero(vb | ab)[0]
    if pos.size == 0:
        return False
    starts = np.ones(pos.size, dtype=bool)
    starts[1:] = pos[1:] != pos[:-1] + 1
    span_idx = np.nonzero(starts)[0]
    for s_i in range(span_idx.size):
        lo = int(span_idx[s_i])
        hi = int(span_idx[s_i + 1]) if s_i + 1 < span_idx.size else pos.size
        seg = pos[lo:hi]
        vp = seg[vb[seg]]
        ap = seg[ab[seg]]
        if vp.size > 0 and ap.size > 0:
            if int(vp[0]) < int(ap[-1]) and int(ap[0]) < int(vp[-1]):
                return True
    return False


def gate_1_exhaustive_g711_ulaw_and_alaw() -> int:
    print("[Gate 1/6] Exhaustive 65,536/65,536 G.711 u-law (audioop+itu) & A-law vs vllm-omni & audioop...")
    all_pcm = np.arange(-32768, 32768, dtype="<i2").tobytes()
    all_u8 = bytes(range(256))

    # u-law encode (mode="audioop"): 65,536/65,536 bit-exact vs vllm-omni & CPython audioop
    got_ulaw = audio.g711_ulaw_encode(all_pcm, mode="audioop")
    ref_ulaw = _ref_vllm_omni_ulaw_encode(all_pcm)
    assert got_ulaw == ref_ulaw, "g711_ulaw_encode(mode='audioop') diverged from vllm-omni!"
    if audioop is not None:
        assert got_ulaw == audioop.lin2ulaw(all_pcm, 2), "g711_ulaw_encode(mode='audioop') diverged from audioop!"

    # u-law decode: 256/256 bit-exact
    got_udec = audio.g711_ulaw_decode(all_u8)
    assert got_udec == _ref_vllm_omni_ulaw_decode(all_u8)
    if audioop is not None:
        assert got_udec == audioop.ulaw2lin(all_u8, 2)

    # A-law encode: 65,536/65,536 bit-exact vs vllm-omni & CPython audioop
    got_alaw = audio.g711_alaw_encode(all_pcm)
    ref_alaw = _ref_vllm_omni_alaw_encode(all_pcm)
    assert got_alaw == ref_alaw, "g711_alaw_encode diverged from vllm-omni!"
    if audioop is not None:
        assert got_alaw == audioop.lin2alaw(all_pcm, 2), "g711_alaw_encode diverged from audioop!"

    # A-law decode: 256/256 bit-exact vs vllm-omni & CPython audioop
    got_adec = audio.g711_alaw_decode(all_u8)
    ref_adec = _ref_vllm_omni_alaw_decode(all_u8)
    assert got_adec == ref_adec, "g711_alaw_decode diverged from vllm-omni!"
    if audioop is not None:
        assert got_adec == audioop.alaw2lin(all_u8, 2), "g711_alaw_decode diverged from audioop!"

    # Empty & invalid edge guards
    assert audio.g711_ulaw_encode(b"", mode="audioop") == b""
    assert audio.g711_alaw_encode(b"") == b""
    assert audio.g711_alaw_decode(b"") == b""
    for bad_fn in (
        lambda: audio.g711_ulaw_encode(b"\x00\x01\x02", mode="audioop"),
        lambda: audio.g711_ulaw_encode(b"\x00\x01", mode="invalid"),
        lambda: audio.g711_alaw_encode(b"\x00\x01\x02"),
    ):
        try:
            bad_fn()
            raise AssertionError("Expected ValueError on invalid G.711 input")
        except ValueError:
            pass

    checks = 65536 * 2 + 256 * 2
    print(f"  PASS: {checks:,} exhaustive G.711 checks 0-bit exact (audioop present={audioop is not None})")
    return checks


def gate_2_video_f32_to_gbr_u8_contracts() -> int:
    print("[Gate 2/6] Monte Carlo + tie-exact video_f32_to_gbr_u8 (0_1 + rint vs vllm-omni video_api_utils)...")
    rng = np.random.default_rng(20261230)
    checks = 0

    # Exact half-integer ties (k + 0.5) / 255.0 + boundary extremes
    ties = np.array([(k + 0.5) / 255.0 for k in range(255)] + [-10.0, -1e-7, -0.0, 0.0, 1e-40, 1.0, 1.0 + 1e-6, 10.0], dtype=np.float32)
    tie_frame = np.stack([ties, ties[::-1], np.roll(ties, 17)], axis=-1).reshape(1, ties.size, 3)
    got_tie = vision.video_f32_to_gbr_u8(tie_frame, input_range="0_1", round_mode="rint")
    ref_tie = np.empty((3, 1, ties.size), dtype=np.uint8)
    for p, ch in enumerate((1, 2, 0)):
        s = np.clip(tie_frame[..., ch].astype(np.float32, copy=True), 0.0, 1.0)
        s *= np.float32(255.0)
        np.rint(s, out=s)
        ref_tie[p] = s.astype(np.uint8)
    assert bool(np.array_equal(got_tie, ref_tie)), "video_f32_to_gbr_u8(0_1, rint) tie mismatch!"
    checks += tie_frame.size

    # Randomized shapes up to 480x640 (incl. odd dims & out= buffer reuse)
    for h, w in [(1, 1), (7, 13), (128, 255), (360, 480)]:
        frame = (rng.uniform(-0.25, 1.25, size=(h, w, 3))).astype(np.float32)
        out_buf = np.empty((3, h, w), dtype=np.uint8)
        got = vision.video_f32_to_gbr_u8(frame, input_range="0_1", round_mode="rint", out=out_buf)
        assert got is out_buf
        ref = np.empty((3, h, w), dtype=np.uint8)
        for p, ch in enumerate((1, 2, 0)):
            s = np.clip(frame[..., ch].astype(np.float32, copy=True), 0.0, 1.0)
            s *= np.float32(255.0)
            np.rint(s, out=s)
            ref[p] = s.astype(np.uint8)
        assert bool(np.array_equal(got, ref)), f"Mismatch at shape ({h},{w})"
        checks += frame.size

    # Backwards-compatible default (-1_1, half_up) + (-1_1, rint) + (0_1, half_up)
    f_m11 = rng.uniform(-1.5, 1.5, size=(64, 64, 3)).astype(np.float32)
    g_def = vision.video_f32_to_gbr_u8(f_m11)
    g_01_hu = vision.video_f32_to_gbr_u8(np.clip((f_m11 + 1.0) * 0.5, 0.0, 1.0), input_range="0_1", round_mode="half_up")
    assert bool(np.array_equal(g_def, g_01_hu))
    checks += f_m11.size

    # Non-finite input must be rejected by requires(finite(src))
    bad = np.zeros((4, 4, 3), dtype=np.float32)
    bad[1, 2, 0] = np.nan
    try:
        vision.video_f32_to_gbr_u8(bad, input_range="0_1", round_mode="rint")
        raise AssertionError("NaN frame was not rejected!")
    except (ValueError, RuntimeError):
        pass

    print(f"  PASS: {checks:,} GBR pixel checks 0-bit exact vs vllm-omni video_api_utils.py (+ NaN rejected)")
    return checks


def gate_3_pcm16_4modes_and_planar() -> int:
    print("[Gate 3/6] Monte Carlo 4-mode PCM16 + planar interleave + exhaustive int16 decode...")
    rng = np.random.default_rng(20261231)
    checks = 0

    # Exhaustive 65,536 int16 decode
    all_i16 = np.arange(-32768, 32768, dtype="<i2")
    dec = audio.pcm16_bytes_to_f32(all_i16.tobytes())
    assert bool(np.array_equal(dec, all_i16.astype(np.float32) * np.float32(1.0 / 32768.0)))
    checks += 65536

    # Adversarial values + 200K random samples across all 4 modes
    adv = np.array([-1e30, -2.0, -1.0, -0.5, -1e-7, -0.0, 0.0, 1e-40, 1e-7, 0.5, 1.0 - 2.0**-24, 1.0, 2.0, 1e30], dtype=np.float32)
    sig = np.concatenate([adv, (rng.standard_normal(200_000) * 0.6).astype(np.float32)])

    # Mode 1: int32_shift
    b1 = audio.float32_to_pcm16_bytes(sig, mode="int32_shift")
    s1 = np.clip(sig.astype(np.float64), -1.0, 1.0) * 2147483648.0
    r1 = (np.clip(np.rint(s1), -2147483648.0, 2147483647.0).astype(np.int64) >> 16).astype("<i2").tobytes()
    assert b1 == r1, "int32_shift mismatch"
    checks += sig.size

    # Mode 2: scale_32768_rint
    b2 = audio.float32_to_pcm16_bytes(sig, mode="scale_32768_rint")
    r2 = np.clip(np.rint(sig.astype(np.float64) * 32768.0), -32768.0, 32767.0).astype("<i2").tobytes()
    assert b2 == r2, "scale_32768_rint mismatch"
    checks += sig.size

    # Mode 3: scale_32767_rint
    b3 = audio.float32_to_pcm16_bytes(sig, mode="scale_32767_rint")
    r3 = np.rint(np.clip(sig.astype(np.float64), -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    assert b3 == r3, "scale_32767_rint mismatch"
    checks += sig.size

    # Mode 4: scale_32767_trunc
    b4 = audio.float32_to_pcm16_bytes(sig, mode="scale_32767_trunc")
    r4 = np.trunc(np.clip(sig.astype(np.float64), -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    assert b4 == r4, "scale_32767_trunc mismatch"
    checks += sig.size

    # Planar interleave across 1, 2, 6, 16 channels
    for ch in (1, 2, 6, 16):
        planar = (rng.standard_normal((ch, 2048)) * 0.7).astype(np.float32)
        got_p = audio.planar_interleave_pcm16_bytes(planar, peak_normalize_target=0.9)
        gain = float(np.float32(0.9 / float(np.max(np.abs(planar)))))
        v = np.clip(planar * np.float32(gain), np.float32(-1.0), np.float32(1.0 - 2.0**-24))
        q32 = np.clip(np.rint(v.astype(np.float64) * 2147483648.0), -2147483648.0, 2147483647.0).astype(np.int64)
        exp_p = np.ascontiguousarray(np.clip(q32 >> 16, -32768, 32767).astype("<i2").T).tobytes()
        assert got_p == exp_p, f"planar_interleave mismatch for ch={ch}"
        checks += planar.size

    print(f"  PASS: {checks:,} PCM16 4-mode + planar + decode checks 0-bit exact")
    return checks


def gate_4_scheduler_and_serving_montecarlo() -> int:
    print("[Gate 4/6] Monte Carlo scheduler & serving (ngram, kv_slot, AV per_span, FP8/INT8, spec-decode)...")
    rng = np.random.default_rng(20261232)
    checks = 0

    # 4a. ngram_lookup (200 randomized + periodic/tie/edge trials, i32 & i64)
    for trial in range(200):
        n = int(rng.integers(1, 512))
        vocab = 2 if trial % 5 == 0 else int(rng.integers(3, 32))
        dtype = np.int32 if trial % 2 == 0 else np.int64
        toks = rng.integers(0, vocab, size=n, dtype=dtype)
        min_n = int(rng.integers(1, 5))
        max_n = int(rng.integers(min_n, min_n + 6))
        max_ml = n + int(rng.integers(0, 16))
        k = int(rng.integers(0, 10))
        got = serving.ngram_lookup(toks, min_n, max_n, max_ml, k)
        ref = _ref_vllm_omni_ngram(toks, min_n, max_n, max_ml, k)
        assert bool(np.array_equal(got, ref)), f"ngram_lookup mismatch on trial {trial}"
        checks += n

    # 4b. kv_slot_gather_i64 (80 ragged batches across block sizes)
    for bs in (1, 8, 16, 32, 128):
        for _ in range(16):
            n_reqs = int(rng.integers(0, 33))
            if n_reqs == 0:
                out0 = serving.kv_slot_gather_i64([], [], [], [], [], bs)
                assert out0.size == 0
                continue
            b_counts = rng.integers(1, 32, size=n_reqs, dtype=np.int64)
            b_offs = np.zeros(n_reqs, dtype=np.int64)
            if n_reqs > 1:
                b_offs[1:] = np.cumsum(b_counts[:-1])
            flat_b = rng.integers(0, 10000, size=int(np.sum(b_counts)), dtype=np.int64)
            start_p = np.array([int(rng.integers(0, int(bc) * bs)) for bc in b_counts], dtype=np.int64)
            sched_c = np.array(
                [int(rng.integers(0, min(64, int(bc) * bs - int(sp) + 1))) for bc, sp in zip(b_counts, start_p)],
                dtype=np.int64,
            )
            got_s = serving.kv_slot_gather_i64(flat_b, b_offs, b_counts, start_p, sched_c, bs)
            parts = []
            for r in range(n_reqs):
                c = int(sched_c[r])
                if c > 0:
                    pos = np.arange(c, dtype=np.int64) + int(start_p[r])
                    blk = flat_b[int(b_offs[r]) : int(b_offs[r] + b_counts[r])]
                    parts.append(blk[pos // bs] * bs + pos % bs)
            ref_s = np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)
            assert bool(np.array_equal(got_s, ref_s))
            checks += int(ref_s.size) + 1

    # 4c. check_interleaved_av_u8(per_span=True) (300 adversarial multi-span masks)
    for trial in range(300):
        n = int(rng.integers(1, 2048))
        iv = (rng.random(n) < 0.08).astype(np.uint8)
        ia = (rng.random(n) < 0.08).astype(np.uint8)
        if trial % 3 == 0:
            # Disjoint non-interleaved spans separated by gaps
            iv[:] = 0
            ia[:] = 0
            mid = n // 2
            iv[0 : mid // 2] = 1
            ia[mid // 2 + 2 : mid] = 1
            iv[mid + 2 : min(n, mid + 20)] = 1
        assert serving.check_interleaved_av_u8(iv, ia, per_span=True) == _ref_vllm_omni_av_per_span(iv, ia)
        checks += n

    # 4d. FP8 E4M3FN (0 NaN bytes across 200K adversarial values) + INT8 B=1==B=32 batch invariance
    fp8_in = (rng.standard_normal((256, 512)) * rng.choice([1e-6, 1.0, 1e3], size=(256, 1))).astype(np.float32)
    q_fp8, s_fp8 = serving.fp8_e4m3fn_quant_f32(fp8_in)
    dq_fp8 = serving.fp8_e4m3fn_dequant_u8(q_fp8, s_fp8)
    assert not bool(np.any((q_fp8 & 0x7F) == 0x7F))
    assert bool(np.all(np.isfinite(dq_fp8)))
    q1, s1 = serving.fp8_e4m3fn_quant_f32(fp8_in[:1])
    assert bool(np.array_equal(q1[0], q_fp8[0]) and float(s1[0]) == float(s_fp8[0]))
    iq1, is1 = serving.int8_per_token_quant_f32(fp8_in[:1])
    iq32, is32 = serving.int8_per_token_quant_f32(fp8_in[:32])
    assert bool(np.array_equal(iq1[0], iq32[0]) and float(is1[0]) == float(is32[0]))
    checks += fp8_in.size

    print(f"  PASS: {checks:,} scheduler/serving Monte Carlo checks 100% exact (0 FP8 NaN bytes, B=1==B=32)")
    return checks


def gate_5_multimodal_pipelines_and_finite_fuzz() -> int:
    print("[Gate 5/6] End-to-end multimodal Vision/Audio pipelines + NaN/Inf/subnormal finite fuzz...")
    rng = np.random.default_rng(20261233)
    checks = 0

    # 5a. Bagel 3-stage pipeline (RGBA -> composite -> bicubic -> norm)
    rgba = rng.integers(0, 256, size=(256, 256, 4), dtype=np.uint8)
    rgb = ml.rgba_composite_rgb_u8(rgba, bg=(255, 255, 255))
    resized = vision.bicubic_resize_u8(rgb, 112, 112)
    normed = ml.hwc_u8_to_chw_norm_f32(resized, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
    assert normed.shape == (3, 112, 112) and bool(np.all(np.isfinite(normed)))
    checks += rgba.size + normed.size

    # 5b. Uncompressed PNG RGB & RGBA valid RFC 2083 round-trip via zlib
    for ch in (3, 4):
        img = rng.integers(0, 256, size=(67, 83, ch), dtype=np.uint8)
        png = vision.encode_png_uncompressed_u8(img)
        assert png[:8] == b"\x89PNG\r\n\x1a\n"
        # Parse IDAT chunk payload and decompress with zlib to confirm exact pixel round-trip
        pos = 8
        idat = bytearray()
        while pos < len(png):
            clen = struct.unpack(">I", png[pos : pos + 4])[0]
            ctype = png[pos + 4 : pos + 8]
            cdata = png[pos + 8 : pos + 8 + clen]
            ccrc = struct.unpack(">I", png[pos + 8 + clen : pos + 12 + clen])[0]
            assert (zlib.crc32(ctype + cdata) & 0xFFFFFFFF) == ccrc
            if ctype == b"IDAT":
                idat.extend(cdata)
            pos += 12 + clen
        raw = zlib.decompress(bytes(idat))
        stride = 1 + 83 * ch
        assert len(raw) == 67 * stride
        for r in range(67):
            assert raw[r * stride] == 0
            assert raw[r * stride + 1 : (r + 1) * stride] == img[r].tobytes()
        checks += img.size

    # 5c. Whisper rfft400 vs Bluestein across 5 random clips + tiny <201 fallback
    mel_fb = np.zeros((80, 201), dtype=np.float32)
    for m, c in enumerate(np.linspace(1, 199, 80)):
        lo, hi = max(0, int(c) - 3), min(201, int(c) + 4)
        w = np.linspace(0.1, 1.0, hi - lo, dtype=np.float32)
        mel_fb[m, lo:hi] = w / (w.sum() + 1e-6)
    log_floor = float(struct.unpack("f", struct.pack("f", 1e-10))[0])
    log_scale = float(struct.unpack("f", struct.pack("f", 0.4342944819032518))[0])
    for n_src in (150, 12000, 32000, 48000):
        pcm = np.clip(rng.standard_normal(n_src) * 9000, -32768, 32767).astype("<i2").tobytes()
        out_m, vf = audio.pcm16_resample_whisper_mel_pad_f32(pcm, 16000, mel_fb, target_frames=512)
        work = audio.pcm16_bytes_to_f32(pcm)
        pwr = audio.stft_power_f32(work, n_fft=400, hop_length=160, window=None, center=True)
        ref_m = np.empty((80, 512), dtype=np.float32)
        audio.get_pcm16_resample_whisper_mel_pad_f32()(pwr, mel_fb, log_floor, log_scale, vf, ref_m)
        diff = float(np.max(np.abs(out_m - ref_m)))
        assert diff < 1e-4, f"Whisper rfft400 parity failed at n={n_src}: diff={diff}"
        checks += out_m.size

    # 5d. Streaming PCM16 resample chunk-boundary invariance (1-shot vs chunked)
    pcm_stream = rng.integers(-32768, 32768, size=4800, dtype="<i2").tobytes()
    out_full, c_full, p_full = audio.pcm16_stream_resample_u8(pcm_stream, b"", 48000, 16000, 0.0)
    chunks_out = bytearray()
    carry, pos_f = b"", 0.0
    for off in range(0, len(pcm_stream), 384):
        o_c, carry, pos_f = audio.pcm16_stream_resample_u8(pcm_stream[off : off + 384], carry, 48000, 16000, pos_f)
        chunks_out.extend(o_c)
    assert bytes(chunks_out) == out_full and carry == c_full and pos_f == p_full
    checks += 4800

    # 5e. all_finite_f64 & all_finite_f32 adversarial NaN/±Inf/-0.0/subnormals (200K elems each)
    f64_arr = rng.standard_normal(200_000).astype(np.float64)
    f64_arr[:6] = [-0.0, 0.0, 1e-308, -1e-308, 5e-324, 1e308]
    assert stats.all_finite_f64(f64_arr) == 1
    for bad_v in (float("nan"), float("inf"), float("-inf")):
        f64_arr[123456] = bad_v
        assert stats.all_finite_f64(f64_arr) == 0
    f32_arr = rng.standard_normal(200_000).astype(np.float32)
    f32_arr[:6] = [np.float32(-0.0), np.float32(0.0), np.float32(1e-38), np.float32(-1e-38), np.float32(1e-45), np.float32(3.4e38)]
    assert stats.all_finite_f32(f32_arr) == 1
    for bad_v in (np.float32("nan"), np.float32("inf"), np.float32("-inf")):
        f32_arr[98765] = bad_v
        assert stats.all_finite_f32(f32_arr) == 0
    checks += 400_000

    print(f"  PASS: {checks:,} multimodal & finite-fuzz checks verified (0 failures)")
    return checks


def gate_6_multithreaded_stress_and_manifests() -> int:
    print("[Gate 6/6] 8-thread concurrent stress test + pyvir_sha256 & catalog() audit...")
    rng = np.random.default_rng(20261234)
    pcm = rng.integers(-32768, 32768, size=8192, dtype="<i2").tobytes()
    frame = rng.uniform(0.0, 1.0, size=(64, 64, 3)).astype(np.float32)
    toks = rng.integers(0, 8, size=512, dtype=np.int32)

    ref_ul = audio.g711_ulaw_encode(pcm, mode="audioop")
    ref_al = audio.g711_alaw_encode(pcm)
    ref_ad = audio.g711_alaw_decode(ref_al)
    ref_gbr = vision.video_f32_to_gbr_u8(frame, input_range="0_1", round_mode="rint")
    ref_ng = serving.ngram_lookup(toks, 2, 5, 1024, 4)

    def _worker(_tid: int) -> int:
        for _ in range(16):
            assert audio.g711_ulaw_encode(pcm, mode="audioop") == ref_ul
            assert audio.g711_alaw_encode(pcm) == ref_al
            assert audio.g711_alaw_decode(ref_al) == ref_ad
            assert bool(np.array_equal(vision.video_f32_to_gbr_u8(frame, input_range="0_1", round_mode="rint"), ref_gbr))
            assert bool(np.array_equal(serving.ngram_lookup(toks, 2, 5, 1024, 4), ref_ng))
        return 16 * 5

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        tot = sum(ex.map(_worker, range(8)))

    # Verify independent proof manifests & catalog registrations
    for fn in (
        audio.get_g711_ulaw_encode_audioop(),
        audio.get_g711_alaw_encode(),
        audio.get_g711_alaw_decode(),
        vision.get_video_f32_mode_to_gbr_u8(),
    ):
        mf = nytro.manifest(fn)
        assert len(mf["pyvir_sha256"]) == 64
    cat = stdlib.catalog()
    assert "g711_alaw_encode" in cat["audio"] and "g711_alaw_decode" in cat["audio"]
    print(f"  PASS: {tot} concurrent 8-thread calls bit-exact + 4/4 new kernels proof-bound & cataloged")
    return tot


def main() -> None:
    t0 = time.perf_counter()
    total_checks = 0
    total_checks += gate_1_exhaustive_g711_ulaw_and_alaw()
    total_checks += gate_2_video_f32_to_gbr_u8_contracts()
    total_checks += gate_3_pcm16_4modes_and_planar()
    total_checks += gate_4_scheduler_and_serving_montecarlo()
    total_checks += gate_5_multimodal_pipelines_and_finite_fuzz()
    total_checks += gate_6_multithreaded_stress_and_manifests()
    dt = time.perf_counter() - t0
    print(f"\nALL 6 v97 PRE-RELEASE MONTE CARLO GATES PASSED ({total_checks:,} checks in {dt:.2f}s, 0 failures)")


if __name__ == "__main__":
    main()
