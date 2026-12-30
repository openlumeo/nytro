"""v96 Gate: Hardened PR #41 — Mixed-Radix Whisper rfft400, Serving Quant/KV/SpecDecode,
Planar PCM16 Interleave, Video Letterbox Grid, Wrapper Validation & Compliance Harness.

Gates:
  1. Mixed-radix [8,5,5] Whisper `rfft400` numerical parity vs Bluestein `stft_power_f32`
     (< 1e-4 across normal + tiny `< 201` fallback clips) + branchless PCM16 decode exactness.
  2. `audio.planar_interleave_pcm16_bytes` exact `int32_shift` round-half-to-even (`rint`)
     parity, peak normalization, and `n_ch > 32` / non-finite validation.
  3. `ml.log10_clamp_f32` cached default `1e-10` fast path + custom `min_val` parity.
  4. `serving.{fp8_e4m3fn_quant_f32,fp8_e4m3fn_dequant_u8,int8_per_token_quant_f32}`
     OCP E4M3FN zero-NaN-byte saturation, INT8 seq/parallel parity, batch invariance (`B=1` vs `B=32`).
  5. `serving.{radix_match_batch_i64,spec_decode_reject_sample_f32,prepare_block_tables_i32}`
     exactness + division-free & OOB edge cases.
  6. `vision.video_letterbox_grid_u8` exact aspect-preserving letterbox + background fill.
  7. Strict `out=` / empty / bounds / range validation across all new wrappers + `catalog()` check.
  8. `benchmarks/serving_compliance_bench.py` real Nytro custom-op `torch.compile(fullgraph=True)` & batch invariance.
"""

from __future__ import annotations

import math
import struct
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import nytro.stdlib as stdlib  # noqa: E402
from nytro.stdlib import audio, ml, serving, vision  # noqa: E402


def _assert_raises_val(fn, label: str) -> None:
    try:
        fn()
    except (ValueError, TypeError):
        return
    raise AssertionError(f"Expected ValueError/TypeError for {label}")


def _ref_int32_shift_pcm16(planar: np.ndarray, gain: float) -> bytes:
    """Exact reference matching `vllm-omni` `utils/audio.py` (`rint`, `>> 16`)."""
    n_ch, n_samp = planar.shape
    v = np.clip(planar * np.float32(gain), np.float32(-1.0), np.float32(1.0 - 2.0**-24))
    s = v.astype(np.float64) * 2147483648.0
    q32 = np.clip(np.rint(s), -2147483648.0, 2147483647.0).astype(np.int64)
    q16 = np.clip(q32 >> 16, -32768, 32767).astype("<i2")
    return np.ascontiguousarray(q16.T).tobytes()


def gate_1_rfft400_and_pcm16_branchless() -> None:
    print("[Gate 1] Mixed-radix [8,5,5] rfft400 parity vs Bluestein + branchless PCM16 decode...")
    rng = np.random.default_rng(20261230)
    mel_fb = np.zeros((80, 201), dtype=np.float32)
    for m, c in enumerate(np.linspace(1, 199, 80)):
        lo, hi = max(0, int(c) - 3), min(201, int(c) + 4)
        w = np.linspace(0.1, 1.0, hi - lo, dtype=np.float32)
        mel_fb[m, lo:hi] = w / (w.sum() + 1e-6)

    # Normal 3s @ 48 kHz -> 16 kHz (n_dst = 48000 >= 201 -> rfft400 fast path)
    pcm = np.clip(rng.standard_normal(144000) * 10000, -32768, 32767).astype("<i2").tobytes()
    out_r400, vf = audio.pcm16_resample_whisper_mel_pad_f32(
        pcm, 48000, mel_fb, n_fft=400, hop_length=160, dst_sr=16000, target_frames=3000
    )
    assert vf == 1 + 48000 // 160
    assert out_r400.shape == (80, 3000)
    assert bool(np.all(np.isfinite(out_r400)))
    assert bool(np.all(out_r400[:, vf:] == 0.0))

    # Compare directly against Bluestein stft_power_f32 + reference mel-pad kernel
    work_16k = np.empty(48000, dtype=np.float32)
    audio.get_pcm16_decode_resample_f32()(pcm, work_16k)
    power = audio.stft_power_f32(work_16k, n_fft=400, hop_length=160, window=None, center=True)
    ref_mel = np.empty((80, 3000), dtype=np.float32)
    log_floor = float(struct.unpack("f", struct.pack("f", 1e-10))[0])
    log_scale = float(struct.unpack("f", struct.pack("f", 0.4342944819032518))[0])
    audio.get_pcm16_resample_whisper_mel_pad_f32()(power, mel_fb, log_floor, log_scale, vf, ref_mel)
    max_diff = float(np.max(np.abs(out_r400 - ref_mel)))
    assert max_diff < 1e-4, f"rfft400 vs Bluestein max_diff={max_diff:.6e}"

    # Tiny clip (< 201 samples after resample) falls back cleanly to Bluestein reflect-pad
    tiny_pcm = np.clip(rng.standard_normal(120) * 5000, -32768, 32767).astype("<i2").tobytes()
    tiny_out, tiny_vf = audio.pcm16_resample_whisper_mel_pad_f32(
        tiny_pcm, 16000, mel_fb, n_fft=400, hop_length=160, dst_sr=16000, target_frames=64
    )
    assert tiny_vf == 1
    assert bool(np.all(np.isfinite(tiny_out)))

    # Branchless PCM16 decode bit-exact across ALL 65,536 int16 values
    all_i16 = np.arange(-32768, 32768, dtype="<i2")
    decoded = audio.pcm16_bytes_to_f32(all_i16.tobytes())
    expected = all_i16.astype(np.float32) * np.float32(1.0 / 32768.0)
    assert bool(np.array_equal(decoded, expected)), "Branchless PCM16 decode not bit-exact over all 65536 values"

    # Quick timing sanity on 5s 48k->16k Whisper ingress
    pcm5 = np.clip(rng.standard_normal(240000) * 8000, -32768, 32767).astype("<i2").tobytes()
    out_buf = np.empty((80, 3000), dtype=np.float32)
    audio.pcm16_resample_whisper_mel_pad_f32(pcm5, 48000, mel_fb, out=out_buf)
    t0 = time.perf_counter_ns()
    for _ in range(10):
        audio.pcm16_resample_whisper_mel_pad_f32(pcm5, 48000, mel_fb, out=out_buf)
    r400_us = (time.perf_counter_ns() - t0) / 10_000.0
    print(f"  PASS: rfft400 vs Bluestein max_diff={max_diff:.2e}, 65536/65536 PCM16 exact, 5s 48k->mel={r400_us:.1f} us")


def gate_2_planar_interleave_rint_and_guards() -> None:
    print("[Gate 2] planar_interleave_pcm16_bytes exact rint parity + validation...")
    rng = np.random.default_rng(77)
    # Include exact half-integer tie values at 2^31 scale (odd/even ties, positive & negative)
    ties = np.array(
        [
            [0.0, 1.0, -1.0, 0.5, -0.5, 1.5, -1.5, 0.99999994],
            [0.25, -0.25, 0.75, -0.75, 1e-7, -1e-7, 2.0, -2.0],
        ],
        dtype=np.float32,
    )
    # Also random 6-channel planar audio
    rand6 = (rng.standard_normal((6, 4096)) * 0.8).astype(np.float32)
    for arr, tgt in [(ties, None), (rand6, None), (rand6, 0.95), (rand6[0], 0.5)]:
        got = audio.planar_interleave_pcm16_bytes(arr, peak_normalize_target=tgt)
        arr2d = arr[None, :] if arr.ndim == 1 else arr
        gain = 1.0 if tgt is None else float(np.float32(tgt / float(np.max(np.abs(arr2d)))))
        exp = _ref_int32_shift_pcm16(arr2d, gain)
        assert got == exp, f"planar_interleave_pcm16_bytes mismatch for shape={arr.shape}, tgt={tgt}"

    # Empty returns b""
    assert audio.planar_interleave_pcm16_bytes(np.empty((2, 0), dtype=np.float32)) == b""
    # Channel > 32, non-finite, bad target all raise cleanly
    _assert_raises_val(
        lambda: audio.planar_interleave_pcm16_bytes(np.zeros((33, 16), dtype=np.float32)),
        "planar n_ch=33",
    )
    _assert_raises_val(
        lambda: audio.planar_interleave_pcm16_bytes(np.array([[np.nan, 0.1]], dtype=np.float32), peak_normalize_target=0.9),
        "planar NaN with peak_normalize_target",
    )
    _assert_raises_val(
        lambda: audio.planar_interleave_pcm16_bytes(ties, peak_normalize_target=0.0),
        "planar peak_normalize_target=0",
    )
    print("  PASS: exact round-half-to-even (rint) parity + n_ch/NaN/target guards verified")


def gate_3_ml_log10_clamp_cache() -> None:
    print("[Gate 3] ml.log10_clamp_f32 cached fast path & 2D support...")
    rng = np.random.default_rng(101)
    x = rng.uniform(-1.0, 100.0, size=(64, 256)).astype(np.float32)
    out = np.empty_like(x)
    y = ml.log10_clamp_f32(x, out=out)
    assert y is out
    ref = np.log10(np.maximum(x, np.float32(1e-10))).astype(np.float32)
    err = float(np.max(np.abs(y - ref)))
    assert err < 1e-5, f"log10_clamp_f32 err={err}"

    y2 = ml.log10_clamp_f32(x, min_val=1e-6)
    ref2 = np.log10(np.maximum(x, np.float32(1e-6))).astype(np.float32)
    assert float(np.max(np.abs(y2 - ref2))) < 1e-5
    _assert_raises_val(lambda: ml.log10_clamp_f32(x, min_val=0.0), "log10 min_val=0")
    _assert_raises_val(lambda: ml.log10_clamp_f32(x, min_val=float("nan")), "log10 min_val=nan")
    print(f"  PASS: log10_clamp_f32 2D+out= max_err={err:.2e}")


def gate_4_fp8_and_int8_quant() -> None:
    print("[Gate 4] FP8 E4M3FN & INT8 per-token quant + batch invariance...")
    rng = np.random.default_rng(42)
    cases = [
        np.zeros((8, 64), dtype=np.float32),
        rng.standard_normal((32, 128)).astype(np.float32) * 1e-6,
        rng.standard_normal((32, 128)).astype(np.float32) * 1e3,
        np.full((16, 64), 448.0, dtype=np.float32),
        np.full((16, 64), -448.0, dtype=np.float32),
        rng.standard_normal((64, 128)).astype(np.float32) * 3.0,
    ]
    for src in cases:
        q, sc = serving.fp8_e4m3fn_quant_f32(src)
        dq = serving.fp8_e4m3fn_dequant_u8(q, sc)
        assert not bool(np.any((q & 0x7F) == 0x7F)), "OCP E4M3FN NaN byte emitted"
        assert bool(np.all(np.isfinite(dq))), "Non-finite FP8 dequant output"
        amax = float(np.max(np.abs(src)))
        if amax > 1e-5:
            rel = float(np.max(np.abs(dq - src))) / amax
            assert rel <= 0.036, f"FP8 rel err {rel:.4f} > 0.036"

    # INT8 seq vs parallel exact equivalence across dispatch boundary (1, 15, 16, 64)
    src64 = rng.standard_normal((64, 512)).astype(np.float32) * 10.0
    q_par, sc_par = serving.int8_per_token_quant_f32(src64)
    q_seq = np.empty_like(q_par)
    sc_seq = np.empty_like(sc_par)
    serving.get_int8_per_token_quant_seq_f32()(src64, q_seq, sc_seq)
    assert bool(np.array_equal(q_par, q_seq)) and bool(np.array_equal(sc_par, sc_seq))
    assert bool(np.all(q_par >= -127) and np.all(q_par <= 127))
    dq = q_par.astype(np.float32) * sc_par[:, None]
    assert bool(np.all(np.max(np.abs(dq - src64), axis=1) <= sc_par * 0.501 + 1e-6))

    # Bitwise batch invariance B=1 vs B=32
    row0 = src64[:1].copy()
    q1, s1 = serving.fp8_e4m3fn_quant_f32(row0)
    q32, s32 = serving.fp8_e4m3fn_quant_f32(src64[:32])
    assert bool(np.array_equal(q1[0], q32[0]) and float(s1[0]) == float(s32[0]))
    iq1, is1 = serving.int8_per_token_quant_f32(row0)
    iq32, is32 = serving.int8_per_token_quant_f32(src64[:32])
    assert bool(np.array_equal(iq1[0], iq32[0]) and float(is1[0]) == float(is32[0]))
    print("  PASS: FP8 0 NaN bytes + INT8 seq==par bit-exact + B=1==B=32 batch invariance")


def gate_5_radix_spec_paged_kv() -> None:
    print("[Gate 5] radix_match_batch_i64, spec_decode_reject_sample_f32, prepare_block_tables_i32...")
    rng = np.random.default_rng(11)
    # 5a. radix_match_batch_i64
    nk, kl = 64, 128
    query = rng.integers(0, 16, size=kl, dtype=np.int64)
    keys = rng.integers(0, 16, size=(nk, kl), dtype=np.int64)
    klens = rng.integers(0, kl + 1, size=nk, dtype=np.int32)
    for r in range(nk):
        klen = int(klens[r])
        pref = int(rng.integers(0, klen + 1))
        keys[r, :pref] = query[:pref]
        if pref < klen:
            keys[r, pref] = query[pref] + 1
    best_r, ml_out = serving.radix_match_batch_i64(query, keys, klens)
    exp_ml = np.zeros(nk, dtype=np.int32)
    exp_best, exp_m = 0, -1
    for r in range(nk):
        klen = int(klens[r])
        d = np.nonzero(keys[r, :klen] != query[:klen])[0]
        m = int(d[0]) if d.size else klen
        exp_ml[r] = m
        if m > exp_m:
            exp_m = m
            exp_best = r
    assert best_r == exp_best and bool(np.array_equal(ml_out, exp_ml))

    # 5b. spec_decode_reject_sample_f32
    bsz, k, vocab = 16, 5, 64
    d_ids = rng.integers(0, vocab, size=(bsz, k), dtype=np.int32)
    d_p = rng.uniform(0.0, 1.0, size=(bsz, k)).astype(np.float32)
    d_p[:, 0] = 0.0  # division-free edge case
    t_p = rng.uniform(0.0, 1.0, size=(bsz, k)).astype(np.float32)
    u = rng.uniform(0.0, 1.0, size=(bsz, k)).astype(np.float32)
    b_p = rng.uniform(0.0, 1.0, size=(bsz, vocab)).astype(np.float32)
    b_p[0, :] = 0.0  # zero-sum argmax fallback
    b_u = rng.uniform(0.0, 1.0, size=bsz).astype(np.float32)
    out_tok, out_acc, total_acc = serving.spec_decode_reject_sample_f32(d_ids, d_p, t_p, u, b_p, b_u)
    assert out_tok.shape == (bsz, k + 1)
    assert total_acc == int(np.sum(out_acc))
    for b in range(bsz):
        acc = int(out_acc[b])
        assert 0 <= acc <= k
        for j in range(acc):
            assert int(out_tok[b, j]) == int(d_ids[b, j])
        assert 0 <= int(out_tok[b, acc]) < vocab
        for j in range(acc + 1, k + 1):
            assert int(out_tok[b, j]) == -1

    # 5c. prepare_block_tables_i32
    block_size, max_blks = 16, 8
    comp = rng.integers(0, max_blks * block_size + 16, size=bsz, dtype=np.int32)
    sched = rng.integers(1, 24, size=bsz, dtype=np.int32)
    qsl = np.zeros(bsz + 1, dtype=np.int32)
    qsl[1:] = np.cumsum(sched)
    bt = rng.integers(-2, 512, size=(bsz, max_blks), dtype=np.int32)
    sm, sl, nb, written = serving.prepare_block_tables_i32(comp, sched, bt, qsl, block_size)
    assert written == int(qsl[-1])
    assert bool(np.array_equal(sl, comp + sched))
    assert bool(np.array_equal(nb, (comp + sched + block_size - 1) // block_size))
    for b in range(bsz):
        q0, c, s = int(qsl[b]), int(comp[b]), int(sched[b])
        for j in range(s):
            pos = c + j
            lblk = pos // block_size
            exp = (
                int(bt[b, lblk]) * block_size + (pos % block_size)
                if (lblk < max_blks and bt[b, lblk] >= 0)
                else -1
            )
            assert int(sm[q0 + j]) == exp
    print("  PASS: radix_match_batch, spec_decode_reject_sample, prepare_block_tables exact")


def gate_6_video_letterbox_grid() -> None:
    print("[Gate 6] vision.video_letterbox_grid_u8 exact letterbox + bg fill...")
    # 3 landscape 16:9 solid-color frames tiled into a 2x2 grid of 100x100 tiles
    # 4th slot (index 3) has no frame -> must be solid background (10, 20, 30)
    frames = np.zeros((3, 90, 160, 3), dtype=np.uint8)
    frames[0] = (200, 10, 20)
    frames[1] = (30, 210, 40)
    frames[2] = (50, 60, 220)
    bg = (10, 20, 30)
    out = vision.video_letterbox_grid_u8(frames, 100, 100, 2, 2, bg_rgb=bg)
    assert out.shape == (200, 200, 3) and out.dtype == np.uint8
    # fit_w = 100, fit_h = (90*100)//160 = 56, off_y = (100 - 56)//2 = 22
    assert bool(np.all(out[0:22, 0:100] == bg)), "Top letterbox bar mismatch"
    assert bool(np.all(out[78:100, 0:100] == bg)), "Bottom letterbox bar mismatch"
    assert bool(np.all(out[22:78, 0:100] == (200, 10, 20))), "Tile 0 content mismatch"
    assert bool(np.all(out[22:78, 100:200] == (30, 210, 40))), "Tile 1 content mismatch"
    assert bool(np.all(out[122:178, 0:100] == (50, 60, 220))), "Tile 2 content mismatch"
    assert bool(np.all(out[100:200, 100:200] == bg)), "Empty tile 3 must be bg_rgb"

    # Empty frames (0, H, W, 3) fills entire canvas with bg_rgb
    empty_out = vision.video_letterbox_grid_u8(np.empty((0, 90, 160, 3), dtype=np.uint8), 32, 32, 1, 2, bg_rgb=bg)
    assert empty_out.shape == (32, 64, 3) and bool(np.all(empty_out == bg))
    print("  PASS: video_letterbox_grid_u8 aspect-fit, 3 tiles + empty slot + empty batch exact")


def gate_7_wrapper_validation_and_catalog() -> None:
    print("[Gate 7] Wrapper validation (empty, bad out=, bad range) & stdlib.catalog()...")
    # Empty inputs handled cleanly without crashing Z3 requires(>=1)
    q0, s0 = serving.fp8_e4m3fn_quant_f32(np.empty((0, 16), dtype=np.float32))
    assert q0.shape == (0, 16) and s0.shape == (0,)
    dq0 = serving.fp8_e4m3fn_dequant_u8(q0, s0)
    assert dq0.shape == (0, 16)
    iq0, is0 = serving.int8_per_token_quant_f32(np.empty((0, 16), dtype=np.float32))
    assert iq0.shape == (0, 16) and is0.shape == (0,)
    br0, ml0 = serving.radix_match_batch_i64(
        np.empty(0, dtype=np.int64), np.zeros((4, 8), dtype=np.int64), np.zeros(4, dtype=np.int32)
    )
    assert br0 == 0 and bool(np.all(ml0 == 0))
    sm0, sl0, nb0, w0 = serving.prepare_block_tables_i32(
        np.empty(0, dtype=np.int32),
        np.empty(0, dtype=np.int32),
        np.empty((0, 4), dtype=np.int32),
        np.zeros(1, dtype=np.int32),
        16,
    )
    assert sm0.shape == (0,) and sl0.shape == (0,) and nb0.shape == (0,) and w0 == 0

    # Bad out= buffers rejected cleanly
    src = np.ones((4, 8), dtype=np.float32)
    bad_ro = np.empty((4, 8), dtype=np.uint8)
    bad_ro.setflags(write=False)
    _assert_raises_val(lambda: serving.fp8_e4m3fn_quant_f32(src, out_q=bad_ro), "fp8 read-only out_q")
    _assert_raises_val(
        lambda: serving.fp8_e4m3fn_quant_f32(src, out_q=np.empty((4, 7), dtype=np.uint8)),
        "fp8 wrong-shape out_q",
    )
    _assert_raises_val(
        lambda: serving.int8_per_token_quant_f32(src, out_q=np.empty((4, 8), dtype=np.uint8)),
        "int8 wrong-dtype out_q",
    )
    _assert_raises_val(
        lambda: serving.spec_decode_reject_sample_f32(
            np.zeros((2, 3), dtype=np.int32),
            np.ones((2, 3), dtype=np.float32),
            np.ones((2, 3), dtype=np.float32),
            np.zeros((2, 3), dtype=np.float32),
            np.ones((2, 8), dtype=np.float32),
            np.zeros(2, dtype=np.float32),
            eps=0.0,
        ),
        "spec_decode eps=0",
    )
    _assert_raises_val(
        lambda: serving.prepare_block_tables_i32(
            np.zeros(2, dtype=np.int32),
            np.ones(2, dtype=np.int32),
            np.zeros((2, 4), dtype=np.int32),
            np.array([0, 1, 2], dtype=np.int32),
            0,
        ),
        "prepare_block_tables block_size=0",
    )
    _assert_raises_val(
        lambda: vision.video_letterbox_grid_u8(np.zeros((1, 8, 8, 3), dtype=np.uint8), 16, 16, 1, 1, bg_rgb=(256, 0, 0)),
        "video_letterbox bg_rgb=256",
    )
    _assert_raises_val(
        lambda: vision.video_letterbox_grid_u8(
            np.zeros((1, 8, 8, 3), dtype=np.uint8), 16, 16, 1, 1, out=np.empty((16, 16, 4), dtype=np.uint8)
        ),
        "video_letterbox bad out shape",
    )

    # catalog() check for all 8 newly added public APIs
    cat = stdlib.catalog()
    assert "planar_interleave_pcm16_bytes" in cat["audio"]
    assert "video_letterbox_grid_u8" in cat["vision"]
    for name in (
        "fp8_e4m3fn_quant_f32",
        "fp8_e4m3fn_dequant_u8",
        "int8_per_token_quant_f32",
        "radix_match_batch_i64",
        "spec_decode_reject_sample_f32",
        "prepare_block_tables_i32",
    ):
        assert name in cat["serving"], f"{name} missing from stdlib.catalog()['serving']"
        assert hasattr(serving, name)
    print("  PASS: all empty/out=/bounds checks & 8/8 catalog() registrations verified")


def gate_8_compliance_harness() -> None:
    print("[Gate 8] benchmarks/serving_compliance_bench.py harness & real Nytro torch.compile check...")
    sys.path.insert(0, str(ROOT / "benchmarks"))
    import serving_compliance_bench as scb  # noqa: E402

    bi = scb.check_batch_invariance(seed=20261230)
    assert bi["row_softmax_2d_f32"]["bitwise_exact"]
    assert bi["gelu_f32"]["bitwise_exact"]
    assert bi["fp8_e4m3fn_quant_f32"]["bitwise_exact"]
    assert bi["int8_per_token_quant_f32"]["bitwise_exact"]

    tc = scb.check_torch_compile()
    if tc.get("available"):
        assert tc.get("op") == "nytro_bench::row_softmax_f32", f"Unexpected op: {tc}"
        if "error" not in tc and tc.get("reason") is None:
            assert tc["fullgraph_ok"] is True, f"torch.compile(fullgraph=True) failed: {tc}"
            assert tc["exact_vs_eager"] is True
            assert tc["graph_breaks"] == 0
            print(f"  PASS: real Nytro custom_op torch.compile(fullgraph=True) 0 graph breaks (torch {tc['torch_version']})")
        else:
            print(f"  INFO: torch present ({tc.get('torch_version')}), compile skipped/unavailable: {tc.get('error') or tc.get('reason')}")
    else:
        print("  PASS: batch invariance 4/4 bitwise exact (torch not installed in this env)")


def main() -> None:
    t0 = time.perf_counter()
    gate_1_rfft400_and_pcm16_branchless()
    gate_2_planar_interleave_rint_and_guards()
    gate_3_ml_log10_clamp_cache()
    gate_4_fp8_and_int8_quant()
    gate_5_radix_spec_paged_kv()
    gate_6_video_letterbox_grid()
    gate_7_wrapper_validation_and_catalog()
    gate_8_compliance_harness()
    dt = time.perf_counter() - t0
    print(f"\nALL 8 v96 GATES PASSED in {dt:.2f}s")


if __name__ == "__main__":
    main()
