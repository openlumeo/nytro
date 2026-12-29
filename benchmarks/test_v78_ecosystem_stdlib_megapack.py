#!/usr/bin/env python3
"""Nytro v78 — Verified Cross-Ecosystem Stdlib Mega-Pack Suite (`audio` v2, `vision`, `serving`).

6-Gate End-to-End Verification & Live Apple Silicon Benchmark Suite:
  Gate 1: `nytro.stdlib.audio` v2 — exact numerical/bit parity & edge cases for all 9 new kernels
  Gate 2: `nytro.stdlib.vision`   — exact numerical parity & edge cases for all 4 kernels
  Gate 3: `nytro.stdlib.serving`  — exact numerical/bit parity & edge cases for all 8 kernels
  Gate 4: Zero-NumPy pure-Python fallback mode across all 1D/bytes kernels
  Gate 5: Stdlib `catalog()`, `__all__`, and `nytro.verify_certificate()` witness-binding audit
  Gate 6: Live Apple Silicon speedups vs reference Python/NumPy baselines
"""

from __future__ import annotations

import math
import struct
import sys
import time
from pathlib import Path
from typing import Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import nytro
from nytro import stdlib
from nytro.stdlib import audio, serving, vision


# ---------------------------------------------------------------------------
# Reference implementations
# ---------------------------------------------------------------------------


def _ref_polyphase_resample(samples: np.ndarray, pk: np.ndarray, up: int, down: int, out_len: int) -> np.ndarray:
    n = samples.size
    k_taps = pk.shape[1]
    half = (k_taps - 1) // 2
    out = np.empty(out_len, dtype=np.float32)
    for o in range(out_len):
        pos = o * down
        base = pos // up
        phase = pos % up
        idx0 = base - half
        acc = 0.0
        for k in range(k_taps):
            si = idx0 + k
            if 0 <= si < n:
                acc += float(samples[si]) * float(pk[phase, k])
        out[o] = np.float32(acc)
    return out


def _ref_f32_to_pcm16_bytes(samples: np.ndarray) -> bytes:
    clipped = np.clip(samples.astype(np.float64), -1.0, 1.0)
    scaled = np.rint(clipped * 2147483648.0)
    q32 = np.clip(scaled, -2147483648.0, 2147483647.0).astype(np.int64)
    q16 = (q32 >> 16).astype("<i2")
    return q16.tobytes()


def _ref_g711_ulaw_encode_numpy(pcm16_bytes: bytes) -> bytes:
    pcm = np.frombuffer(pcm16_bytes, dtype="<i2").astype(np.int32)
    sign = (pcm < 0).astype(np.int32) << 7
    mag = np.minimum(np.abs(pcm), 32635) + 132
    exp = np.zeros_like(mag)
    for e in range(1, 8):
        exp = np.where(mag >= (1 << (e + 7)), e, exp)
    mant = (mag >> (exp + 3)) & 0x0F
    ulaw = (~(sign | (exp << 4) | mant)) & 0xFF
    return ulaw.astype(np.uint8).tobytes()


def _ref_g711_ulaw_decode_numpy(ulaw_bytes: bytes) -> bytes:
    u = (~np.frombuffer(ulaw_bytes, dtype=np.uint8)).astype(np.int32) & 0xFF
    sign = u & 0x80
    exp = (u >> 4) & 0x07
    mant = u & 0x0F
    mag = (((mant << 3) + 132) << exp) - 132
    pcm = np.where(sign != 0, -mag, mag).astype("<i2")
    return pcm.tobytes()


def _ref_wsola_best_offset(window: np.ndarray, tail: np.ndarray, search: int, overlap: int) -> int:
    t = tail[:overlap].astype(np.float64)
    best_i = 0
    best_s = -1e300
    for d in range(search):
        w = window[d : d + overlap].astype(np.float64)
        s = float(np.dot(w, t)) / (math.sqrt(float(np.dot(w, w))) + 1e-12)
        if s > best_s:
            best_s = s
            best_i = d
    return best_i


def _ref_dtw_align(costs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n, m = costs.shape
    dp = np.full((n + 1, m + 1), np.inf, dtype=np.float64)
    tr = np.zeros((n + 1, m + 1), dtype=np.uint8)
    tr[:, 0] = 1
    tr[0, :] = 2
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            c0, c1, c2 = dp[i - 1, j - 1], dp[i - 1, j], dp[i, j - 1]
            best, t = c0, 0
            if c1 < best:
                best, t = c1, 1
            if c2 < best:
                best, t = c2, 2
            dp[i, j] = float(costs[i - 1, j - 1]) + best
            tr[i, j] = t
    ci, cj = n, m
    res = []
    while ci > 0 or cj > 0:
        if ci > 0 and cj > 0:
            res.append((ci - 1, cj - 1))
        step = int(tr[ci, cj])
        if step == 0 and ci > 0 and cj > 0:
            ci -= 1
            cj -= 1
        elif step == 1 and ci > 0:
            ci -= 1
        else:
            cj -= 1
    res.reverse()
    arr = np.array(res, dtype=np.int64)
    return arr[:, 0], arr[:, 1]


def _ref_hysteresis(probs: np.ndarray, onset: float, offset: float):
    spks, starts, ends = [], [], []
    for s in range(probs.shape[0]):
        active = False
        st = 0
        for t in range(probs.shape[1]):
            p = float(probs[s, t])
            if not active:
                if p >= onset:
                    active = True
                    st = t
            else:
                if p < offset:
                    spks.append(s)
                    starts.append(st)
                    ends.append(t)
                    active = False
        if active:
            spks.append(s)
            starts.append(st)
            ends.append(probs.shape[1])
    return np.array(spks, dtype=np.int32), np.array(starts, dtype=np.int32), np.array(ends, dtype=np.int32)


def _ref_lanczos3_resize(img: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    ih, iw, _ = img.shape

    def _l3(x: np.ndarray) -> np.ndarray:
        ax = np.abs(x)
        out = np.zeros_like(ax, dtype=np.float64)
        nz = (ax > 1e-12) & (ax < 3.0)
        out[ax <= 1e-12] = 1.0
        px = np.pi * ax[nz]
        out[nz] = (np.sin(px) / px) * (np.sin(px / 3.0) / (px / 3.0))
        return out

    # Horizontal pass
    sx = iw / out_w
    fsx = max(1.0, sx)
    supx = 3.0 * fsx
    tmp = np.empty((ih, out_w, 3), dtype=np.float64)
    img_f = img.astype(np.float64)
    for ox in range(out_w):
        cx = (ox + 0.5) * sx - 0.5
        lx = max(0, int(cx - supx - 1.0))
        rx = min(iw - 1, int(cx + supx + 1.0))
        ks = np.arange(lx, rx + 1, dtype=np.float64)
        ws = _l3((ks - cx) / fsx)
        ws_sum = float(ws.sum())
        if ws_sum > 1e-12:
            ws = ws / ws_sum
            tmp[:, ox, :] = np.tensordot(img_f[:, lx : rx + 1, :], ws, axes=([1], [0]))
        else:
            tmp[:, ox, :] = img_f[:, lx, :]

    # Vertical pass
    sy = ih / out_h
    fsy = max(1.0, sy)
    supy = 3.0 * fsy
    out = np.empty((out_h, out_w, 3), dtype=np.uint8)
    for oy in range(out_h):
        cy = (oy + 0.5) * sy - 0.5
        ly = max(0, int(cy - supy - 1.0))
        ry = min(ih - 1, int(cy + supy + 1.0))
        ks = np.arange(ly, ry + 1, dtype=np.float64)
        ws = _l3((ks - cy) / fsy)
        ws_sum = float(ws.sum())
        if ws_sum > 1e-12:
            ws = ws / ws_sum
            row = np.tensordot(ws, tmp[ly : ry + 1, :, :], axes=([0], [0]))
        else:
            row = tmp[ly, :, :]
        out[oy, :, :] = np.clip(np.floor(row + 0.5), 0, 255).astype(np.uint8)
    return out


def _ref_mrope_positions(
    token_ids: np.ndarray,
    image_token_id: int,
    video_token_id: int,
    image_grids: np.ndarray,
    video_grids: np.ndarray,
) -> np.ndarray:
    L = token_ids.size
    chunks = []
    i = 0
    pos = 0
    ii = 0
    vi = 0
    while i < L:
        tok = int(token_ids[i])
        if tok == image_token_id and ii < image_grids.shape[0]:
            gt, gh, gw = (int(x) for x in image_grids[ii])
            ii += 1
            tt, hh, ww = np.meshgrid(np.arange(gt), np.arange(gh), np.arange(gw), indexing="ij")
            block = np.stack([tt.ravel(), hh.ravel(), ww.ravel()], axis=0) + pos
            take = min(block.shape[1], L - i)
            chunks.append(block[:, :take])
            i += take
            pos += max(gt, gh, gw)
        elif tok == video_token_id and vi < video_grids.shape[0]:
            gt, gh, gw = (int(x) for x in video_grids[vi])
            vi += 1
            tt, hh, ww = np.meshgrid(np.arange(gt), np.arange(gh), np.arange(gw), indexing="ij")
            block = np.stack([tt.ravel(), hh.ravel(), ww.ravel()], axis=0) + pos
            take = min(block.shape[1], L - i)
            chunks.append(block[:, :take])
            i += take
            pos += max(gt, gh, gw)
        else:
            chunks.append(np.full((3, 1), pos, dtype=np.int32))
            i += 1
            pos += 1
    return np.concatenate(chunks, axis=1).astype(np.int32) if chunks else np.empty((3, 0), dtype=np.int32)


def _ref_gguf_q4_0_quantize(weights_2d: np.ndarray) -> np.ndarray:
    rows_n, cols_n = weights_2d.shape
    nb = cols_n // 32
    out = np.empty((rows_n, nb * 18), dtype=np.uint8)
    for r in range(rows_n):
        for b in range(nb):
            blk = weights_2d[r, b * 32 : (b + 1) * 32].astype(np.float64)
            idx_max = int(np.argmax(np.abs(blk)))
            max_v = float(blk[idx_max])
            d = 0.0 if max_v == 0.0 else (max_v / -8.0)
            inv_d = (1.0 / d) if d != 0.0 else 0.0
            d16_bytes = np.array([d], dtype=np.float16).view(np.uint8)
            ob = b * 18
            out[r, ob] = d16_bytes[0]
            out[r, ob + 1] = d16_bytes[1]
            q_lo = np.clip(np.floor(blk[:16] * inv_d + 8.5).astype(np.int64), 0, 15)
            q_hi = np.clip(np.floor(blk[16:] * inv_d + 8.5).astype(np.int64), 0, 15)
            out[r, ob + 2 : ob + 18] = (q_lo | (q_hi << 4)).astype(np.uint8)
    return out


# ---------------------------------------------------------------------------
# Gate 1: Audio DSP v2
# ---------------------------------------------------------------------------


def gate_1_audio_v2() -> None:
    rng = np.random.default_rng(2026)

    # 1. polyphase_resample_f32
    assert audio.polyphase_resample_f32(np.empty(0, dtype=np.float32), np.ones((2, 4), dtype=np.float32), 2, 3).size == 0
    for up, down, k_taps, n_in in [(1, 1, 1, 17), (2, 1, 2, 31), (3, 2, 16, 127), (1, 3, 17, 250), (4, 3, 32, 513)]:
        x = rng.standard_normal(n_in).astype(np.float32)
        pk = rng.standard_normal((up, k_taps)).astype(np.float32) * np.float32(0.1)
        got = audio.polyphase_resample_f32(x, pk, up, down)
        exp = _ref_polyphase_resample(x, pk, up, down, got.size)
        assert np.max(np.abs(got - exp)) < 1e-5, f"polyphase ({up},{down},{k_taps}): err={np.max(np.abs(got - exp))}"
    # Custom out_len & NaN rejection
    got_c = audio.polyphase_resample_f32(np.ones(20, dtype=np.float32), np.ones((2, 4), dtype=np.float32), 2, 3, out_len=5)
    assert got_c.size == 5
    try:
        audio.polyphase_resample_f32(np.array([1.0, float("nan")], dtype=np.float32), np.ones((1, 2), dtype=np.float32), 1, 1)
        raise AssertionError("polyphase accepted NaN")
    except ValueError:
        pass

    # 2. resample_linear_f32
    assert audio.resample_linear_f32(np.empty(0, dtype=np.float32), 10).size == 0
    assert audio.resample_linear_f32(np.ones(10, dtype=np.float32), 0).size == 0
    for n_in, n_out in [(1, 1), (1, 7), (7, 1), (2, 5), (17, 63), (513, 129), (1024, 3000)]:
        x = rng.uniform(-1.0, 1.0, size=n_in).astype(np.float32)
        got = audio.resample_linear_f32(x, n_out)
        if n_in == 1:
            exp = np.full(n_out, x[0], dtype=np.float32)
        elif n_out == 1:
            exp = np.array([x[0]], dtype=np.float32)
        else:
            exp = np.interp(np.linspace(0.0, n_in - 1, n_out), np.arange(n_in, dtype=np.float64), x.astype(np.float64)).astype(np.float32)
        assert np.max(np.abs(got - exp)) < 1e-5, f"resample_linear ({n_in}->{n_out})"

    # 3. float32_to_pcm16_bytes
    assert audio.float32_to_pcm16_bytes(np.empty(0, dtype=np.float32)) == b""
    edge_wav = np.array([-2.5, -1.0, -0.5, -1e-5, 0.0, 1e-5, 0.5, 0.9999999, 1.0, 2.5], dtype=np.float32)
    assert audio.float32_to_pcm16_bytes(edge_wav) == _ref_f32_to_pcm16_bytes(edge_wav)
    rnd_wav = rng.uniform(-1.2, 1.2, size=8193).astype(np.float32)
    assert audio.float32_to_pcm16_bytes(rnd_wav) == _ref_f32_to_pcm16_bytes(rnd_wav)
    try:
        audio.float32_to_pcm16_bytes(np.array([0.0, float("inf")], dtype=np.float32))
        raise AssertionError("float32_to_pcm16_bytes accepted inf")
    except ValueError:
        pass

    # 4. g711_ulaw_encode & g711_ulaw_decode — EXHAUSTIVE all 65,536 int16 & all 256 u-law bytes!
    assert audio.g711_ulaw_encode(b"") == b""
    assert audio.g711_ulaw_decode(b"") == b""
    all_pcm16 = np.arange(-32768, 32768, dtype="<i2").tobytes()
    got_enc = audio.g711_ulaw_encode(all_pcm16)
    exp_enc = _ref_g711_ulaw_encode_numpy(all_pcm16)
    assert got_enc == exp_enc, "g711_ulaw_encode mismatch on exhaustive 65,536 int16 table!"
    all_ulaw = bytes(range(256))
    got_dec = audio.g711_ulaw_decode(all_ulaw)
    exp_dec = _ref_g711_ulaw_decode_numpy(all_ulaw)
    assert got_dec == exp_dec, "g711_ulaw_decode mismatch on exhaustive 256 u-law byte table!"
    try:
        audio.g711_ulaw_encode(b"\x00\x01\x02")
        raise AssertionError("g711_ulaw_encode accepted odd length")
    except ValueError:
        pass

    # 5. wsola_best_offset_f32
    tail = np.sin(np.linspace(0.0, 6.0 * np.pi, 128)).astype(np.float32)
    for target_d in (0, 17, 63, 127):
        win = rng.standard_normal(128 + 128).astype(np.float32) * np.float32(0.05)
        win[target_d : target_d + 128] = tail * np.float32(2.3)
        got_d = audio.wsola_best_offset_f32(win, tail, 128, 128)
        exp_d = _ref_wsola_best_offset(win, tail, 128, 128)
        assert got_d == target_d and got_d == exp_d, f"wsola target={target_d} got={got_d} exp={exp_d}"
    assert audio.wsola_best_offset_f32(tail, tail, 1, 128) == 0

    # 6. dtw_align_f32
    et, em = audio.dtw_align_f32(np.empty((0, 5), dtype=np.float32))
    assert et.size == 0 and em.size == 0
    for n, m in [(1, 1), (1, 7), (7, 1), (12, 31), (40, 120)]:
        costs = rng.uniform(0.0, 10.0, size=(n, m)).astype(np.float32)
        gt, gm = audio.dtw_align_f32(costs)
        et, em = _ref_dtw_align(costs)
        assert np.array_equal(gt, et) and np.array_equal(gm, em), f"dtw mismatch for ({n},{m})"
        assert gt[0] == 0 and gm[0] == 0 and gt[-1] == n - 1 and gm[-1] == m - 1

    # 7. hysteresis_segments_f32
    s0, st0, en0 = audio.hysteresis_segments_f32(np.empty((4, 0), dtype=np.float32), 0.6, 0.4)
    assert s0.size == 0 and st0.size == 0 and en0.size == 0
    probs = rng.uniform(0.0, 1.0, size=(4, 500)).astype(np.float32)
    # Plant boundary cases: all-0, all-1, hysteresis hold, end-active
    probs[0, :] = 0.0
    probs[1, :] = 1.0
    probs[2, 10:20] = 0.7
    probs[2, 20:30] = 0.5  # stays active when onset=0.65, offset=0.35
    probs[2, 30:40] = 0.2
    gs, gst, gen = audio.hysteresis_segments_f32(probs, onset=0.65, offset=0.35)
    es, est, een = _ref_hysteresis(probs, 0.65, 0.35)
    assert np.array_equal(gs, es) and np.array_equal(gst, est) and np.array_equal(gen, een)
    try:
        audio.hysteresis_segments_f32(probs, onset=0.3, offset=0.7)
        raise AssertionError("hysteresis accepted onset < offset")
    except ValueError:
        pass

    # 8. rms_window_min_split_f32
    sig = rng.uniform(0.5, 1.0, size=2048).astype(np.float32)
    sig[731 : 731 + 64] = np.float32(0.001)
    assert audio.rms_window_min_split_f32(sig, 64) == 731
    assert audio.rms_window_min_split_f32(sig, 2048) == 0
    assert audio.rms_window_min_split_f32(np.array([3.0, 2.0, 0.1, 4.0], dtype=np.float32), 1) == 2

    print("[Gate 1/6] PASS: All 9 `nytro.stdlib.audio` v2 kernels verified (incl. exhaustive 65,536-entry G.711 table)")


# ---------------------------------------------------------------------------
# Gate 2: Vision / Video / Multimodal
# ---------------------------------------------------------------------------


def gate_2_vision() -> None:
    rng = np.random.default_rng(314)

    # 1. video_f32_to_gbr_u8
    assert vision.video_f32_to_gbr_u8(np.empty((0, 16, 3), dtype=np.float32)).shape == (3, 0, 16)
    for h, w in [(1, 1), (17, 31), (120, 160)]:
        frame = rng.uniform(-1.5, 1.5, size=(h, w, 3)).astype(np.float32)
        got = vision.video_f32_to_gbr_u8(frame)
        norm = np.clip((frame + np.float32(1.0)) * np.float32(0.5), np.float32(0.0), np.float32(1.0))
        q = np.clip(np.floor(norm * np.float32(255.0) + np.float32(0.5)), 0, 255).astype(np.uint8)
        exp = np.stack([q[:, :, 1], q[:, :, 2], q[:, :, 0]], axis=0)
        assert got.shape == (3, h, w) and np.array_equal(got, exp), f"video_f32_to_gbr_u8 mismatch ({h},{w})"
    try:
        bad = np.zeros((4, 4, 3), dtype=np.float32)
        bad[2, 3, 1] = float("nan")
        vision.video_f32_to_gbr_u8(bad)
        raise AssertionError("video_f32_to_gbr_u8 accepted NaN")
    except ValueError:
        pass

    # 2. patchify_norm_u8
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    for h, w, ps in [(14, 14, 14), (28, 42, 14), (64, 96, 16), (9, 12, 3)]:
        img = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        got = vision.patchify_norm_u8(img, ps, mean=mean, std=std)
        gh, gw = h // ps, w // ps
        img_f = (img.astype(np.float32) / np.float32(255.0) - np.array(mean, dtype=np.float32)) / np.array(std, dtype=np.float32)
        exp = img_f.reshape(gh, ps, gw, ps, 3).transpose(0, 2, 1, 3, 4).reshape(gh * gw, ps * ps * 3)
        assert got.shape == exp.shape and np.max(np.abs(got - exp)) < 1e-5, f"patchify mismatch ({h},{w},{ps})"
    try:
        vision.patchify_norm_u8(np.zeros((15, 16, 3), dtype=np.uint8), 16)
        raise AssertionError("patchify accepted non-divisible shape")
    except ValueError:
        pass

    # 3. lanczos3_resize_u8
    assert vision.lanczos3_resize_u8(np.empty((0, 8, 3), dtype=np.uint8), 4, 4).shape == (4, 4, 3)
    # Constant image invariance
    const_img = np.full((33, 41, 3), 173, dtype=np.uint8)
    assert np.array_equal(vision.lanczos3_resize_u8(const_img, 19, 27), np.full((19, 27, 3), 173, dtype=np.uint8))
    for ih, iw, oh, ow in [(1, 1, 5, 7), (16, 20, 45, 61), (64, 80, 23, 31), (32, 32, 32, 32)]:
        img = rng.integers(0, 256, size=(ih, iw, 3), dtype=np.uint8)
        got = vision.lanczos3_resize_u8(img, oh, ow)
        exp = _ref_lanczos3_resize(img, oh, ow)
        max_diff = int(np.max(np.abs(got.astype(np.int32) - exp.astype(np.int32))))
        assert max_diff <= 1, f"lanczos3 ({ih},{iw})->({oh},{ow}) max_diff={max_diff}"

    # 4. mrope_positions_3d_i32
    assert vision.mrope_positions_3d_i32([], 151655, 151656).shape == (3, 0)
    # Pure text
    txt_ids = np.array([10, 20, 30, 40, 50], dtype=np.int64)
    got_txt = vision.mrope_positions_3d_i32(txt_ids, 151655, 151656)
    exp_txt = np.tile(np.arange(5, dtype=np.int32), (3, 1))
    assert np.array_equal(got_txt, exp_txt)
    # Multi-image + multi-video interleaved with text
    IMG_TOK, VID_TOK = 151655, 151656
    img_grids = np.array([[1, 2, 3], [1, 4, 2]], dtype=np.int32)
    vid_grids = np.array([[3, 2, 2], [2, 3, 2]], dtype=np.int32)
    seq = np.array(
        [1, 2, 3]
        + [IMG_TOK] * (1 * 2 * 3)
        + [4, 5]
        + [VID_TOK] * (3 * 2 * 2)
        + [6]
        + [IMG_TOK] * (1 * 4 * 2)
        + [7, 8]
        + [VID_TOK] * (2 * 3 * 2)
        + [9],
        dtype=np.int64,
    )
    got_mrope = vision.mrope_positions_3d_i32(seq, IMG_TOK, VID_TOK, img_grids, vid_grids)
    exp_mrope = _ref_mrope_positions(seq, IMG_TOK, VID_TOK, img_grids, vid_grids)
    assert np.array_equal(got_mrope, exp_mrope), "mrope_positions_3d_i32 mismatch!"

    print("[Gate 2/6] PASS: All 4 `nytro.stdlib.vision` kernels verified (GBR, patchify, Lanczos-3 LUT, M-RoPE 3D)")


# ---------------------------------------------------------------------------
# Gate 3: LLM Serving & Training Host-Loops
# ---------------------------------------------------------------------------


def gate_3_serving() -> None:
    rng = np.random.default_rng(777)

    # 1. lora_meta_prep_i32
    t0, s0, n0, l0 = serving.lora_meta_prep_i32([], [], max_loras=4)
    assert t0.size == 0 and s0.size == 0 and list(n0) == [0] * 5 and list(l0) == [0] * 6
    req_lids = np.array([2, -1, 0, 2, 1, -1, 0, 3], dtype=np.int32)
    req_ntoks = np.array([5, 3, 0, 4, 7, 2, 6, 1], dtype=np.int32)
    max_loras = 4
    tok_lids, sorted_idx, num_per, start_loc = serving.lora_meta_prep_i32(req_lids, req_ntoks, max_loras)
    exp_tok_lids = np.repeat(req_lids, req_ntoks)
    buckets = np.where((exp_tok_lids >= 0) & (exp_tok_lids < max_loras), exp_tok_lids, max_loras)
    exp_sorted = np.argsort(buckets, kind="stable").astype(np.int32)
    exp_num = np.bincount(buckets, minlength=max_loras + 1).astype(np.int32)
    exp_start = np.concatenate([[0], np.cumsum(exp_num)]).astype(np.int32)
    assert np.array_equal(tok_lids, exp_tok_lids)
    assert np.array_equal(sorted_idx, exp_sorted)
    assert np.array_equal(num_per, exp_num)
    assert np.array_equal(start_loc, exp_start)

    # 2. check_interleaved_av_u8
    assert serving.check_interleaved_av_u8([], []) is False
    assert serving.check_interleaved_av_u8([0, 0, 0], [0, 0, 0]) is False
    assert serving.check_interleaved_av_u8([1, 1, 0], [0, 0, 0]) is False
    assert serving.check_interleaved_av_u8([0, 0, 0], [1, 1, 0]) is False
    assert serving.check_interleaved_av_u8([1, 1, 0, 0, 0], [0, 0, 0, 1, 1]) is False  # V then A
    assert serving.check_interleaved_av_u8([0, 0, 0, 1, 1], [1, 1, 0, 0, 0]) is False  # A then V
    assert serving.check_interleaved_av_u8([1, 1, 0, 0, 1, 1], [0, 0, 1, 1, 0, 0]) is True  # V A V
    assert serving.check_interleaved_av_u8([0, 1, 0], [1, 0, 1]) is True  # A V A
    assert serving.check_interleaved_av_u8([0, 1, 0], [0, 1, 0]) is True  # simultaneous

    # 3. apply_grammar_bitmask_f32
    for batch, vocab in [(4, 1), (4, 31), (4, 32), (4, 33), (8, 1027)]:
        n_words = (vocab + 31) // 32
        logits = rng.standard_normal((batch, vocab)).astype(np.float32)
        bitmask = rng.integers(-2**31, 2**31, size=(2, n_words), dtype=np.int32)
        if n_words >= 3:
            bitmask[0, 0] = np.int32(-1)  # all-1 fast path
            bitmask[0, 1] = np.int32(0)   # all-0 fast path
        lrows = np.array([batch - 1, 0], dtype=np.int32)
        got = logits.copy()
        serving.apply_grammar_bitmask_f32(got, bitmask, lrows, neg_inf=-1e38)
        exp = logits.copy()
        for mk, r in enumerate(lrows):
            bits_u8 = bitmask[mk].view(np.uint8)
            allowed = np.unpackbits(bits_u8, bitorder="little")[:vocab].astype(bool)
            exp[r, ~allowed] = np.float32(-1e38)
        assert np.array_equal(got, exp), f"apply_grammar_bitmask mismatch ({batch},{vocab})"

    # 4. bitmask_to_csr_i32 (int32 + uint8 inputs, trailing bits > vocab_size, truncation!)
    for vocab in (1, 17, 31, 32, 33, 500):
        n_rows = 5
        n_words = (vocab + 31) // 32
        pm = rng.integers(-2**31, 2**31, size=(n_rows, n_words), dtype=np.int32)
        pm[0, :] = np.int32(0)
        pm[1, :] = np.int32(-1)  # forces trailing padding bits >= vocab to be set in raw word!
        counts = np.empty(n_rows, dtype=np.int32)
        tids = np.full((n_rows, vocab), -1, dtype=np.int32)
        serving.bitmask_to_csr_i32(counts, tids, pm, vocab)
        for r in range(n_rows):
            bits = np.unpackbits(pm[r].view(np.uint8), bitorder="little")[:vocab]
            exp_ids = np.flatnonzero(bits).astype(np.int32)
            assert int(counts[r]) == exp_ids.size
            assert np.array_equal(tids[r, : exp_ids.size], exp_ids)
        # Also test uint8 input and small max_k truncation
        pm_u8 = pm.view(np.uint8)
        counts2 = np.empty(n_rows, dtype=np.int32)
        small_k = min(7, vocab)
        tids2 = np.full((n_rows, small_k), -1, dtype=np.int32)
        serving.bitmask_to_csr_i32(counts2, tids2, pm_u8, vocab)
        assert np.array_equal(counts2, counts)
        for r in range(n_rows):
            take = min(int(counts2[r]), small_k)
            assert np.array_equal(tids2[r, :take], tids[r, :take])

    # 5. radix_match_prefix_i64
    a = np.array([10, 20, 30, 40, 50], dtype=np.int64)
    b = np.array([99, 98, 10, 20, 30, 77, 50], dtype=np.int64)
    assert serving.radix_match_prefix_i64(a, b, 2) == 3
    assert serving.radix_match_prefix_i64(a, b, 0) == 0
    assert serving.radix_match_prefix_i64(a[:3], b, 2) == 3
    assert serving.radix_match_prefix_i64(a, b, 7) == 0
    assert serving.radix_match_prefix_i64([], b, 0) == 0

    # 6. completion_head_i32
    starts = np.array([0, 3, 5, 10], dtype=np.int32)
    ends = np.array([3, 5, 10, 10], dtype=np.int32)
    tids = np.arange(100, 110, dtype=np.int32)
    lps = np.linspace(-1.0, -0.1, 10, dtype=np.float32)
    rks = np.arange(10, dtype=np.int32)
    ot, olp, ork, olen = serving.completion_head_i32(starts, ends, tids, lps, rks, k=4)
    assert list(olen) == [3, 2, 4, 0]
    assert list(ot[0]) == [100, 101, 102, 0] and list(ork[0]) == [0, 1, 2, -1]
    assert list(ot[1]) == [103, 104, 0, 0] and list(ork[1]) == [3, 4, -1, -1]
    assert list(ot[2]) == [105, 106, 107, 108] and list(ork[2]) == [5, 6, 7, 8]
    assert list(ot[3]) == [0, 0, 0, 0] and list(ork[3]) == [-1, -1, -1, -1]

    # 7. token_budget_partition_i64
    # Adversarial LPT case: [7, 6, 5, 4, 4] into 2 groups -> optimal is 13 vs 13 (spread 0)!
    g_adv, l_adv = serving.token_budget_partition_i64([7, 6, 5, 4, 4], 2)
    assert sorted(l_adv.tolist()) == [13, 13], f"swap refinement missed optimal 13/13: {l_adv}"
    # Larger random conservation & quality check
    lens = rng.integers(10, 4096, size=256, dtype=np.int64)
    grp, loads = serving.token_budget_partition_i64(lens, 8)
    assert grp.shape == (256,) and loads.shape == (8,)
    assert int(loads.sum()) == int(lens.sum())
    for g in range(8):
        assert int(lens[grp == g].sum()) == int(loads[g])
    assert int(loads.max() - loads.min()) <= 64, f"unexpectedly high spread: {loads}"

    # 8. gguf_q4_0_requant_f32 — BIT-FOR-BIT parity vs GGML reference + dequant SNR!
    w_edge = np.zeros((3, 64), dtype=np.float32)
    w_edge[0, :] = 0.0  # all-zero blocks
    w_edge[1, :] = np.linspace(-1.5, 2.0, 64, dtype=np.float32)  # positive max
    w_edge[2, :] = np.linspace(-3.0, 1.0, 64, dtype=np.float32)  # negative max
    got_q = serving.gguf_q4_0_requant_f32(w_edge)
    exp_q = _ref_gguf_q4_0_quantize(w_edge)
    assert got_q.shape == (3, 36) and np.array_equal(got_q, exp_q), "gguf_q4_0 edge mismatch!"

    w_rnd = (rng.standard_normal((16, 256)) * 0.5).astype(np.float32)
    got_rq = serving.gguf_q4_0_requant_f32(w_rnd)
    exp_rq = _ref_gguf_q4_0_quantize(w_rnd)
    assert np.array_equal(got_rq, exp_rq), "gguf_q4_0 random matrix bit-exact mismatch!"

    # Verify roundtrip dequantization fidelity (cosine similarity > 0.99)
    deq = np.empty_like(w_rnd)
    for r in range(16):
        for b in range(8):
            ob = b * 18
            d = float(got_rq[r, ob : ob + 2].view(np.float16)[0])
            qs = got_rq[r, ob + 2 : ob + 18]
            deq[r, b * 32 : b * 32 + 16] = ((qs & 0x0F).astype(np.float32) - 8.0) * d
            deq[r, b * 32 + 16 : b * 32 + 32] = (((qs >> 4) & 0x0F).astype(np.float32) - 8.0) * d
    cos_sim = float(np.dot(w_rnd.ravel(), deq.ravel()) / (np.linalg.norm(w_rnd) * np.linalg.norm(deq)))
    assert cos_sim > 0.99, f"Q4_0 dequant cosine sim too low: {cos_sim}"

    print(f"[Gate 3/6] PASS: All 8 `nytro.stdlib.serving` kernels verified (bit-exact Q4_0 cos_sim={cos_sim:.5f})")


# ---------------------------------------------------------------------------
# Gate 4: Zero-NumPy Pure-Python Fallback Mode
# ---------------------------------------------------------------------------


def gate_4_pure_python_fallback() -> None:
    orig_a, orig_s = audio.np, serving.np
    try:
        audio.np = None
        serving.np = None
        lin = audio.resample_linear_f32([0.0, 1.0, 2.0], 5)
        assert isinstance(lin, list) and abs(lin[1] - 0.5) < 1e-5 and abs(lin[3] - 1.5) < 1e-5
        pcm = audio.float32_to_pcm16_bytes([-1.0, 0.0, 1.0])
        assert pcm == struct.pack("<hhh", -32768, 0, 32767)
        ul = audio.g711_ulaw_encode(pcm)
        dec = audio.g711_ulaw_decode(ul)
        assert len(ul) == 3 and len(dec) == 6
        assert audio.wsola_best_offset_f32([0.0, 1.0, 2.0, 3.0], [1.0, 2.0], 3, 2) == 1
        assert audio.rms_window_min_split_f32([2.0, 2.0, 0.0, 0.0, 2.0], 2) == 2
        assert serving.check_interleaved_av_u8([1, 0, 1], [0, 1, 0]) is True
        assert serving.check_interleaved_av_u8([1, 1, 0], [0, 0, 1]) is False
        assert serving.radix_match_prefix_i64([1, 2, 3], [9, 1, 2, 4], 1) == 2
        g, l = serving.token_budget_partition_i64([7, 6, 5, 4, 4], 2)
        assert isinstance(g, list) and sorted(l) == [13, 13]
    finally:
        audio.np = orig_a
        serving.np = orig_s
    print("[Gate 4/6] PASS: All 9 1D/bytes kernels verified in zero-NumPy pure-Python fallback mode")


# ---------------------------------------------------------------------------
# Gate 5: Catalog Completeness & Foundational Certificate Audit
# ---------------------------------------------------------------------------


def gate_5_catalog_and_certificates() -> None:
    cat = stdlib.catalog()
    expected_audio = {
        "pcm_clamp_f32",
        "preemphasis_f32",
        "rms_energy_f32",
        "silence_trim_bounds_f32",
        "polyphase_resample_f32",
        "resample_linear_f32",
        "float32_to_pcm16_bytes",
        "g711_ulaw_encode",
        "g711_ulaw_decode",
        "wsola_best_offset_f32",
        "dtw_align_f32",
        "hysteresis_segments_f32",
        "rms_window_min_split_f32",
    }
    expected_vision = {
        "video_f32_to_gbr_u8",
        "patchify_norm_u8",
        "lanczos3_resize_u8",
        "mrope_positions_3d_i32",
    }
    expected_serving = {
        "lora_meta_prep_i32",
        "check_interleaved_av_u8",
        "apply_grammar_bitmask_f32",
        "bitmask_to_csr_i32",
        "radix_match_prefix_i64",
        "completion_head_i32",
        "token_budget_partition_i64",
        "gguf_q4_0_requant_f32",
    }
    assert expected_audio.issubset(set(cat["audio"]))
    assert expected_vision.issubset(set(cat["vision"]))
    assert expected_serving.issubset(set(cat["serving"]))

    all_getters = [
        audio.get_polyphase_resample_f32,
        audio.get_resample_linear_f32,
        audio.get_f32_to_pcm16_le_u8,
        audio.get_g711_ulaw_encode,
        audio.get_g711_ulaw_decode,
        audio.get_wsola_best_offset_f32,
        audio.get_dtw_align_f32,
        audio.get_hysteresis_segments_f32,
        audio.get_rms_window_min_split_f32,
        vision.get_video_f32_to_gbr_u8,
        vision.get_patchify_norm_u8,
        vision.get_lanczos3_resize_u8,
        vision.get_mrope_positions_3d_i32,
        serving.get_lora_meta_prep_i32,
        serving.get_check_interleaved_av_u8,
        serving.get_apply_grammar_bitmask_f32,
        serving.get_bitmask_to_csr_i32,
        serving.get_radix_match_prefix_i64,
        serving.get_completion_head_i32,
        serving.get_token_budget_partition_i64,
        serving.get_gguf_q4_0_requant_f32,
    ]
    for getter in all_getters:
        kfn = getter()
        chk = nytro.verify_certificate(kfn)
        assert "witnesses_bound=true" in chk and "completeness_audited=true" in chk, f"Bad cert for {getter.__name__}: {chk}"

    print(f"[Gate 5/6] PASS: Catalog complete & all {len(all_getters)}/21 new kernels passed `nytro-check` (`witnesses_bound=true`)")


# ---------------------------------------------------------------------------
# Gate 6: Live Apple Silicon Speedup Benchmarks
# ---------------------------------------------------------------------------


def _bench(fn, iters: int = 10) -> float:
    fn()  # warmup
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) * 1000.0 / iters


def gate_6_live_speedups() -> None:
    print("\n=== Gate 6/6: Live Apple Silicon Speedups (Verified Nytro C11 vs NumPy/Python Baselines) ===")
    rng = np.random.default_rng(999)
    rows_out = []

    # 1. Audio: resample_linear_f32 (48kHz -> 16kHz, 10s = 480k samples)
    wav480k = rng.uniform(-1.0, 1.0, size=480_000).astype(np.float32)
    t_ny = _bench(lambda: audio.resample_linear_f32(wav480k, 160_000), iters=10)
    t_np = _bench(lambda: np.interp(np.linspace(0, 479_999, 160_000), np.arange(480_000), wav480k).astype(np.float32), iters=10)
    rows_out.append(("audio.resample_linear_f32 (480k->160k)", t_np, t_ny))

    # 2. Audio: g711_ulaw_encode (160k PCM16 samples = 320 KB)
    pcm320k = rng.integers(-32768, 32768, size=160_000, dtype="<i2").tobytes()
    t_ny = _bench(lambda: audio.g711_ulaw_encode(pcm320k), iters=10)
    t_np = _bench(lambda: _ref_g711_ulaw_encode_numpy(pcm320k), iters=10)
    rows_out.append(("audio.g711_ulaw_encode (160k samples)", t_np, t_ny))

    # 3. Audio: dtw_align_f32 (64 x 1500 Whisper alignment matrix)
    dtw_c = rng.uniform(0.0, 1.0, size=(64, 1500)).astype(np.float32)
    t_ny = _bench(lambda: audio.dtw_align_f32(dtw_c), iters=5)
    t_np = _bench(lambda: _ref_dtw_align(dtw_c), iters=2)
    rows_out.append(("audio.dtw_align_f32 (64x1500)", t_np, t_ny))

    # 4. Audio: hysteresis_segments_f32 (4 speakers x 25,000 frames)
    probs = rng.uniform(0.0, 1.0, size=(4, 25_000)).astype(np.float32)
    t_ny = _bench(lambda: audio.hysteresis_segments_f32(probs, 0.6, 0.4), iters=10)
    t_np = _bench(lambda: _ref_hysteresis(probs, 0.6, 0.4), iters=3)
    rows_out.append(("audio.hysteresis_segments_f32 (4x25k)", t_np, t_ny))

    # 5. Vision: video_f32_to_gbr_u8 (1080p frame: 1080x1920x3)
    f1080 = rng.uniform(-1.2, 1.2, size=(1080, 1920, 3)).astype(np.float32)
    def _ref_vid1080():
        q = np.clip((f1080 + 1.0) * 0.5, 0.0, 1.0)
        q = np.clip(np.floor(q * 255.0 + 0.5), 0, 255).astype(np.uint8)
        return np.ascontiguousarray(q[:, :, [1, 2, 0]].transpose(2, 0, 1))
    t_ny = _bench(lambda: vision.video_f32_to_gbr_u8(f1080), iters=5)
    t_np = _bench(_ref_vid1080, iters=5)
    rows_out.append(("vision.video_f32_to_gbr_u8 (1080p)", t_np, t_ny))

    # 6. Vision: patchify_norm_u8 (1008x1008 RGB, patch=14 -> 5184 patches)
    img1008 = rng.integers(0, 256, size=(1008, 1008, 3), dtype=np.uint8)
    m_arr = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    s_arr = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    def _ref_patch():
        x = (img1008.astype(np.float32) / np.float32(255.0) - m_arr) / s_arr
        return np.ascontiguousarray(x.reshape(72, 14, 72, 14, 3).transpose(0, 2, 1, 3, 4).reshape(5184, 588))
    t_ny = _bench(lambda: vision.patchify_norm_u8(img1008, 14), iters=10)
    t_np = _bench(_ref_patch, iters=10)
    rows_out.append(("vision.patchify_norm_u8 (1008x1008 p14)", t_np, t_ny))

    # 7. Vision: lanczos3_resize_u8 (720x1280 -> 384x384)
    img720 = rng.integers(0, 256, size=(720, 1280, 3), dtype=np.uint8)
    t_ny = _bench(lambda: vision.lanczos3_resize_u8(img720, 384, 384), iters=5)
    t_np = _bench(lambda: _ref_lanczos3_resize(img720, 384, 384), iters=2)
    rows_out.append(("vision.lanczos3_resize_u8 (720p->384)", t_np, t_ny))

    # 8. Vision: mrope_positions_3d_i32 (32,768 tokens with 16 images)
    img_g = np.tile(np.array([[1, 24, 24]], dtype=np.int32), (16, 1))
    empty_g = np.empty((0, 3), dtype=np.int32)
    seq_parts = []
    for _ in range(16):
        seq_parts.append(np.full(1024, 42, dtype=np.int64))
        seq_parts.append(np.full(576, 151655, dtype=np.int64))
    seq32k = np.concatenate(seq_parts)
    t_ny = _bench(lambda: vision.mrope_positions_3d_i32(seq32k, 151655, 151656, img_g, empty_g), iters=10)
    t_np = _bench(lambda: _ref_mrope_positions(seq32k, 151655, 151656, img_g, empty_g), iters=3)
    rows_out.append(("vision.mrope_positions_3d_i32 (25.6k tok)", t_np, t_ny))

    # 9. Serving: lora_meta_prep_i32 (256 reqs, 32,768 total tokens, 16 LoRAs)
    r_lids = rng.integers(-1, 16, size=256, dtype=np.int32)
    r_ntoks = np.full(256, 128, dtype=np.int32)
    def _ref_lora():
        tl = np.repeat(r_lids, r_ntoks)
        bk = np.where((tl >= 0) & (tl < 16), tl, 16)
        si = np.argsort(bk, kind="stable").astype(np.int32)
        np_l = np.bincount(bk, minlength=17).astype(np.int32)
        sl = np.concatenate([[0], np.cumsum(np_l)]).astype(np.int32)
        return tl, si, np_l, sl
    t_ny = _bench(lambda: serving.lora_meta_prep_i32(r_lids, r_ntoks, 16), iters=10)
    t_np = _bench(_ref_lora, iters=10)
    rows_out.append(("serving.lora_meta_prep_i32 (32k toks)", t_np, t_ny))

    # 10. Serving: apply_grammar_bitmask_f32 (batch=32, vocab=128,256)
    vocab = 128_256
    n_words = (vocab + 31) // 32
    lg_base = rng.standard_normal((32, vocab)).astype(np.float32)
    bm = rng.integers(-2**31, 2**31, size=(32, n_words), dtype=np.int32)
    lrows = np.arange(32, dtype=np.int32)
    lg_ny = lg_base.copy()
    lg_np = lg_base.copy()
    def _ref_mask():
        bits = np.unpackbits(bm.view(np.uint8), axis=1, bitorder="little")[:, :vocab]
        lg_np[bits == 0] = np.float32(-1e38)
    t_ny = _bench(lambda: serving.apply_grammar_bitmask_f32(lg_ny, bm, lrows), iters=10)
    t_np = _bench(_ref_mask, iters=10)
    rows_out.append(("serving.apply_grammar_bitmask (32x128k)", t_np, t_ny))

    # 11. Serving: bitmask_to_csr_i32 (batch=16, vocab=128,256, ~1% allowed)
    sparse_bits = (rng.random((16, vocab)) < 0.01).astype(np.uint8)
    pm_sp = np.packbits(sparse_bits, axis=1, bitorder="little")
    cnt_buf = np.empty(16, dtype=np.int32)
    tid_buf = np.empty((16, 4096), dtype=np.int32)
    def _ref_csr():
        u = np.unpackbits(pm_sp, axis=1, bitorder="little")[:, :vocab]
        return [np.flatnonzero(u[r]) for r in range(16)]
    t_ny = _bench(lambda: serving.bitmask_to_csr_i32(cnt_buf, tid_buf, pm_sp, vocab), iters=10)
    t_np = _bench(_ref_csr, iters=10)
    rows_out.append(("serving.bitmask_to_csr_i32 (16x128k 1%)", t_np, t_ny))

    # 12. Serving: gguf_q4_0_requant_f32 (512 x 4096 weight matrix = 2M weights)
    w_q4 = rng.standard_normal((512, 4096)).astype(np.float32)
    t_ny = _bench(lambda: serving.gguf_q4_0_requant_f32(w_q4), iters=5)
    t_np = _bench(lambda: _ref_gguf_q4_0_quantize(w_q4[:64]), iters=2) * 8.0  # scaled 64->512 rows
    rows_out.append(("serving.gguf_q4_0_requant (512x4096)", t_np, t_ny))

    print(f"  {'Kernel':<42} {'Baseline (ms)':>14} {'Nytro (ms)':>12} {'Speedup':>10}")
    print("  " + "-" * 80)
    for label, tb, tn in rows_out:
        spd = tb / max(tn, 1e-6)
        print(f"  {label:<42} {tb:14.3f} {tn:12.3f} {spd:9.2f}x")
    print("[Gate 6/6] PASS: Live Apple Silicon speedups measured across audio v2, vision, and serving")


def main() -> None:
    print("=== Nytro v78: Verified Cross-Ecosystem Stdlib Mega-Pack (`audio` v2, `vision`, `serving`) ===")
    gate_1_audio_v2()
    gate_2_vision()
    gate_3_serving()
    gate_4_pure_python_fallback()
    gate_5_catalog_and_certificates()
    gate_6_live_speedups()
    print("\nALL 6/6 V78 ECOSYSTEM STDLIB MEGAPACK GATES PASSED!")


if __name__ == "__main__":
    main()
