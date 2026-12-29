#!/usr/bin/env python3
"""Nytro v84 — Formally Verified `pcm16_bytes_to_f32`, `kaldi_fbank_f32`, & `lfr_cmvn_f32` Suite.

5-Gate End-to-End Verification & Live Apple Silicon Benchmark Suite (v3.4 Primitive #3):
  Gate 1: Exhaustive all 65,536 signed 16-bit PCM values (`-32768..32767`) for
          `pcm16_bytes_to_f32` — 0-bit exact IEEE-754 parity vs NumPy, exact roundtrip
          with `float32_to_pcm16_bytes`, empty input, all buffer types, and zero-NumPy fallback.
  Gate 2: `kaldi_fbank_f32` exact numerical parity (`max_err < 1e-4`, `p99_err < 1e-5`)
          vs exact f64 Kaldi reference (and `torchaudio.compliance.kaldi.fbank` if installed)
          across Povey/Hamming/Hann/Rectangular/Blackman windows, 80 & 128 mels,
          8/16/24 kHz, odd frame_len, `snip_edges=True/False`, `remove_dc_offset=True/False`,
          `preemphasis_coeff=0.97/0.0`, silence floor, short audio, and 30s audio.
  Gate 3: `lfr_cmvn_f32` parity (`max_err < 1e-6`) vs exact FunASR LFR + CMVN reference
          across `T=1`, `T < lfr_m`, `T=7`, `T=100`, `T=3000`, `add_shift=True/False`,
          FireRedASR2 `m=1, n=1` mode, partial/broadcast CMVN, and full ASR ingress chain.
  Gate 4: Independent `nytro-check` certificate audit (`witnesses_bound=true`,
          `completeness_audited=true`) on all 3 new kernels + NaN/Inf/bounds rejection.
  Gate 5: Live Apple Silicon benchmarks:
          - `pcm16_bytes_to_f32` (30s 960 KB & 100ms 3.2 KB WS chunks) vs NumPy 2-pass
          - `kaldi_fbank_f32` (8s & 30s 16 kHz, 80 mels, Povey) vs NumPy & FireRedASR2 `tolist()`
          - `lfr_cmvn_f32` (`[3000, 80]`, `m=7, n=6`) vs NumPy `as_strided` + CMVN & FunASR loop
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import nytro
from nytro.stdlib import audio

try:
    import torch
    import torchaudio

    HAS_TORCHAUDIO = True
except ImportError:
    HAS_TORCHAUDIO = False


# ---------------------------------------------------------------------------
# Exact f64 Kaldi & FunASR reference implementations
# ---------------------------------------------------------------------------


def _ref_kaldi_window_f64(frame_len: int, window_type: str) -> np.ndarray:
    if frame_len == 1:
        return np.ones(1, dtype=np.float64)
    idx = np.arange(frame_len, dtype=np.float64)
    a = 2.0 * math.pi / float(frame_len - 1)
    wt = window_type.strip().lower()
    if wt == "povey":
        return np.power(np.maximum(0.0, 0.5 - 0.5 * np.cos(a * idx)), 0.85)
    if wt == "hamming":
        return 0.54 - 0.46 * np.cos(a * idx)
    if wt in ("hanning", "hann"):
        return 0.5 - 0.5 * np.cos(a * idx)
    if wt in ("rectangular", "rect"):
        return np.ones(frame_len, dtype=np.float64)
    if wt == "blackman":
        return 0.42 - 0.5 * np.cos(a * idx) + 0.08 * np.cos(2.0 * a * idx)
    raise ValueError(f"unsupported window_type={window_type!r}")


def _ref_kaldi_mel_banks_f64(
    sample_rate: int,
    num_mel_bins: int,
    padded_n: int,
    low_freq: float,
    high_freq: float,
) -> np.ndarray:
    nyquist = 0.5 * float(sample_rate)
    eff_high = nyquist + high_freq if high_freq <= 0.0 else high_freq
    mel_low = 1127.0 * math.log(1.0 + low_freq / 700.0)
    mel_high = 1127.0 * math.log(1.0 + eff_high / 700.0)
    mel_delta = (mel_high - mel_low) / float(num_mel_bins + 1)
    num_fft_bins = padded_n // 2
    fft_bin_width = float(sample_rate) / float(padded_n)
    freqs = fft_bin_width * np.arange(num_fft_bins, dtype=np.float64)
    bin_mels = 1127.0 * np.log(1.0 + freqs / 700.0)
    fb = np.zeros((num_mel_bins, num_fft_bins + 1), dtype=np.float64)
    for m in range(num_mel_bins):
        left_m = mel_low + m * mel_delta
        center_m = mel_low + (m + 1) * mel_delta
        right_m = mel_low + (m + 2) * mel_delta
        up = (bin_mels - left_m) / (center_m - left_m)
        dn = (right_m - bin_mels) / (right_m - center_m)
        fb[m, :num_fft_bins] = np.maximum(0.0, np.minimum(up, dn))
    return fb


def _ref_kaldi_fbank_f64(
    wav: np.ndarray,
    sample_rate: int = 16000,
    num_mel_bins: int = 80,
    frame_length_ms: float = 25.0,
    frame_shift_ms: float = 10.0,
    preemphasis_coeff: float = 0.97,
    window_type: str = "povey",
    low_freq: float = 20.0,
    high_freq: float = 0.0,
    remove_dc_offset: bool = True,
    snip_edges: bool = True,
    energy_floor: float = 1.1920928955078125e-07,
) -> np.ndarray:
    x = np.ascontiguousarray(wav, dtype=np.float64).ravel()
    n = x.size
    frame_len = int(round(sample_rate * frame_length_ms / 1000.0))
    frame_shift = int(round(sample_rate * frame_shift_ms / 1000.0))
    padded_n = 16
    while padded_n < frame_len:
        padded_n <<= 1
    if n == 0:
        return np.empty((0, num_mel_bins), dtype=np.float32)
    if snip_edges:
        if n < frame_len:
            return np.empty((0, num_mel_bins), dtype=np.float32)
        num_frames = 1 + (n - frame_len) // frame_shift
        frames = np.lib.stride_tricks.as_strided(
            x,
            shape=(num_frames, frame_len),
            strides=(frame_shift * x.strides[0], x.strides[0]),
        ).copy()
    else:
        num_frames = (n + frame_shift // 2) // frame_shift
        if num_frames == 0:
            return np.empty((0, num_mel_bins), dtype=np.float32)
        frames = np.empty((num_frames, frame_len), dtype=np.float64)
        for f in range(num_frames):
            start = f * frame_shift + frame_shift // 2 - frame_len // 2
            for k in range(frame_len):
                idx = start + k
                while idx < 0 or idx >= n:
                    if idx < 0:
                        idx = -idx - 1
                    else:
                        idx = 2 * n - 1 - idx
                frames[f, k] = x[idx]

    if remove_dc_offset:
        frames = frames - np.mean(frames, axis=1, keepdims=True)
    if preemphasis_coeff != 0.0:
        shifted = np.empty_like(frames)
        shifted[:, 0] = frames[:, 0]
        if frame_len > 1:
            shifted[:, 1:] = frames[:, :-1]
        frames = frames - float(preemphasis_coeff) * shifted

    win = _ref_kaldi_window_f64(frame_len, window_type)
    frames = frames * win
    if padded_n > frame_len:
        padded = np.zeros((num_frames, padded_n), dtype=np.float64)
        padded[:, :frame_len] = frames
    else:
        padded = frames
    spec = np.fft.rfft(padded, axis=-1)
    power = spec.real * spec.real + spec.imag * spec.imag
    mel_fb = _ref_kaldi_mel_banks_f64(sample_rate, num_mel_bins, padded_n, low_freq, high_freq)
    mel_e = power @ mel_fb.T
    out = np.log(np.maximum(mel_e, float(np.float32(energy_floor))))
    return out.astype(np.float32)


def _ref_kaldi_fbank_numpy_f32_fast(
    wav: np.ndarray,
    win_f32: np.ndarray,
    mel_fb_f32: np.ndarray,
    frame_len: int = 400,
    frame_shift: int = 160,
    padded_n: int = 512,
    preemphasis_coeff: float = 0.97,
    energy_floor: float = 1.1920928955078125e-07,
) -> np.ndarray:
    """Optimized vectorized NumPy baseline (precomputed window + mel filterbank)."""
    x = np.ascontiguousarray(wav, dtype=np.float32).ravel()
    num_frames = 1 + (x.size - frame_len) // frame_shift
    frames = np.lib.stride_tricks.as_strided(
        x,
        shape=(num_frames, frame_len),
        strides=(frame_shift * x.strides[0], x.strides[0]),
    ).copy()
    frames -= frames.mean(axis=1, keepdims=True)
    shifted = np.empty_like(frames)
    shifted[:, 0] = frames[:, 0]
    shifted[:, 1:] = frames[:, :-1]
    frames -= np.float32(preemphasis_coeff) * shifted
    frames *= win_f32
    spec = np.fft.rfft(frames, n=padded_n, axis=-1)
    power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
    mel_e = power @ mel_fb_f32.T
    return np.log(np.maximum(mel_e, np.float32(energy_floor))).astype(np.float32)


def _ref_fireredasr2_tolist_baseline(
    wav: np.ndarray,
    win_f32: np.ndarray,
    mel_fb_f32: np.ndarray,
    frame_len: int = 400,
    frame_shift: int = 160,
    padded_n: int = 512,
    preemphasis_coeff: float = 0.97,
    energy_floor: float = 1.1920928955078125e-07,
) -> np.ndarray:
    """Baseline mimicking FireRedASR2 `wav_np.tolist()` + per-frame extraction overhead."""
    wav_list = wav.tolist()
    n = len(wav_list)
    num_frames = 1 + (n - frame_len) // frame_shift
    frames = np.empty((num_frames, frame_len), dtype=np.float32)
    for f in range(num_frames):
        s = f * frame_shift
        frames[f] = wav_list[s : s + frame_len]
    frames -= frames.mean(axis=1, keepdims=True)
    shifted = np.empty_like(frames)
    shifted[:, 0] = frames[:, 0]
    shifted[:, 1:] = frames[:, :-1]
    frames -= np.float32(preemphasis_coeff) * shifted
    frames *= win_f32
    spec = np.fft.rfft(frames, n=padded_n, axis=-1)
    power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
    mel_e = power @ mel_fb_f32.T
    return np.log(np.maximum(mel_e, np.float32(energy_floor))).astype(np.float32)


def _ref_funasr_lfr_cmvn(
    feats: np.ndarray,
    lfr_m: int = 7,
    lfr_n: int = 6,
    cmvn_means: np.ndarray | None = None,
    cmvn_istd: np.ndarray | None = None,
    add_shift: bool = False,
) -> np.ndarray:
    """Exact FunASR `apply_lfr` + `apply_cmvn` reference."""
    inputs = np.ascontiguousarray(feats, dtype=np.float32)
    t_orig, d_in = inputs.shape
    if t_orig == 0:
        return np.empty((0, lfr_m * d_in), dtype=np.float32)
    t_lfr = int(math.ceil(t_orig / float(lfr_n)))
    left_pad = (lfr_m - 1) // 2
    if left_pad > 0:
        left_padding = np.tile(inputs[0], (left_pad, 1))
        padded = np.vstack((left_padding, inputs))
    else:
        padded = inputs
    t_pad = padded.shape[0]
    rows = []
    for i in range(t_lfr):
        start = i * lfr_n
        if lfr_m <= t_pad - start:
            rows.append(padded[start : start + lfr_m].reshape(-1))
        else:
            num_padding = lfr_m - (t_pad - start)
            frame = padded[start:].reshape(-1)
            tail = np.tile(padded[-1], num_padding)
            rows.append(np.concatenate((frame, tail)))
    out = np.vstack(rows).astype(np.float32)
    if cmvn_means is not None or cmvn_istd is not None:
        out_dim = lfr_m * d_in
        if cmvn_means is None:
            m_vec = np.zeros(out_dim, dtype=np.float32)
        else:
            m_vec = np.asarray(cmvn_means, dtype=np.float32).ravel()
            if m_vec.size == d_in and lfr_m > 1:
                m_vec = np.tile(m_vec, lfr_m)
        if cmvn_istd is None:
            s_vec = np.ones(out_dim, dtype=np.float32)
        else:
            s_vec = np.asarray(cmvn_istd, dtype=np.float32).ravel()
            if s_vec.size == d_in and lfr_m > 1:
                s_vec = np.tile(s_vec, lfr_m)
        if add_shift:
            out = ((out + m_vec) * s_vec).astype(np.float32)
        else:
            out = ((out - m_vec) * s_vec).astype(np.float32)
    return out


def _ref_numpy_strided_lfr_cmvn(
    feats: np.ndarray,
    lfr_m: int,
    lfr_n: int,
    cmvn_means: np.ndarray,
    cmvn_istd: np.ndarray,
) -> np.ndarray:
    """Fast NumPy `as_strided` + copy + CMVN baseline."""
    t_in, d_in = feats.shape
    t_lfr = (t_in + lfr_n - 1) // lfr_n
    left_pad = (lfr_m - 1) // 2
    needed = (t_lfr - 1) * lfr_n + lfr_m
    right_pad = max(0, needed - (t_in + left_pad))
    padded = np.pad(feats, ((left_pad, right_pad), (0, 0)), mode="edge")
    s0, s1 = padded.strides
    view = np.lib.stride_tricks.as_strided(
        padded,
        shape=(t_lfr, lfr_m, d_in),
        strides=(lfr_n * s0, s0, s1),
    )
    stacked = np.ascontiguousarray(view).reshape(t_lfr, lfr_m * d_in)
    return (stacked - cmvn_means) * cmvn_istd


# ---------------------------------------------------------------------------
# Gate 1: Exhaustive 65,536-value PCM16 Ingress Exactness & Roundtrip
# ---------------------------------------------------------------------------


def gate_1_pcm16_exhaustive_parity() -> None:
    all_i16 = np.arange(-32768, 32768, dtype="<i2")
    raw_bytes = all_i16.tobytes()
    assert len(raw_bytes) == 65536 * 2

    exp = all_i16.astype(np.float32) / np.float32(32768.0)
    got = audio.pcm16_bytes_to_f32(raw_bytes)
    assert isinstance(got, np.ndarray) and got.dtype == np.float32 and got.shape == (65536,)
    # 0-bit exact IEEE-754 identity across ALL 65,536 16-bit signed integers!
    assert np.array_equal(got.view(np.uint32), exp.view(np.uint32)), (
        f"Bit mismatch in pcm16_bytes_to_f32: max_diff={np.max(np.abs(got - exp))}"
    )
    # Exact key boundary values
    assert got[0] == np.float32(-1.0)
    assert got[32768] == np.float32(0.0)
    assert got[65535] == np.float32(32767.0 / 32768.0)
    assert got[32767] == np.float32(-1.0 / 32768.0)
    assert got[32769] == np.float32(1.0 / 32768.0)

    # Exact bit-for-bit roundtrip with float32_to_pcm16_bytes!
    rt_bytes = audio.float32_to_pcm16_bytes(got)
    assert rt_bytes == raw_bytes, "float32_to_pcm16_bytes(pcm16_bytes_to_f32(b)) roundtrip mismatch!"

    # All buffer container types: bytearray, memoryview (raw + int16), uint8 1D & 2D
    for label, inp in (
        ("bytearray", bytearray(raw_bytes)),
        ("memoryview(bytes)", memoryview(raw_bytes)),
        ("memoryview(i16)", memoryview(all_i16)),
        ("uint8 1D", np.frombuffer(raw_bytes, dtype=np.uint8)),
        ("uint8 2D (N,2)", np.frombuffer(raw_bytes, dtype=np.uint8).reshape(-1, 2)),
    ):
        g = audio.pcm16_bytes_to_f32(inp)
        assert np.array_equal(g.view(np.uint32), exp.view(np.uint32)), f"Container {label} mismatch"

    # Empty input
    empty_out = audio.pcm16_bytes_to_f32(b"")
    assert isinstance(empty_out, np.ndarray) and empty_out.dtype == np.float32 and empty_out.size == 0
    assert audio.pcm16_bytes_to_f32(bytearray()).size == 0
    assert audio.pcm16_bytes_to_f32(memoryview(b"")).size == 0

    # Pure-Python zero-NumPy fallback path
    saved_np = audio.np
    try:
        audio.np = None
        py_empty = audio.pcm16_bytes_to_f32(b"")
        assert py_empty == []
        py_got = audio.pcm16_bytes_to_f32(raw_bytes)
        assert isinstance(py_got, list) and len(py_got) == 65536
        py_arr = np.array(py_got, dtype=np.float32)
        assert np.array_equal(py_arr.view(np.uint32), exp.view(np.uint32)), "Zero-NumPy fallback bit mismatch!"
        try:
            audio.pcm16_bytes_to_f32(b"\x00\x01\x02")
            raise AssertionError("Expected ValueError for odd length in zero-NumPy mode")
        except ValueError:
            pass
    finally:
        audio.np = saved_np

    print(
        "[Gate 1/5] PASS: `pcm16_bytes_to_f32` exhaustive 65,536/65,536 values 0-bit exact "
        "+ bit-exact roundtrip with `float32_to_pcm16_bytes` + all buffer types + zero-NumPy fallback"
    )


# ---------------------------------------------------------------------------
# Gate 2: Kaldi FBank Exact Numerical Parity
# ---------------------------------------------------------------------------


def gate_2_kaldi_fbank_parity() -> None:
    rng = np.random.default_rng(202604)
    wav_16k = rng.uniform(-0.8, 0.8, size=32000).astype(np.float32)
    wav_dc = (rng.uniform(-0.5, 0.5, size=16000) + 10.0).astype(np.float32)
    wav_24k = rng.uniform(-0.8, 0.8, size=48000).astype(np.float32)
    wav_8k = rng.uniform(-0.8, 0.8, size=16000).astype(np.float32)
    wav_short = rng.uniform(-0.6, 0.6, size=100).astype(np.float32)
    wav_tiny = rng.uniform(-0.6, 0.6, size=17).astype(np.float32)
    wav_30s = rng.uniform(-0.7, 0.7, size=480000).astype(np.float32)

    configs = [
        ("16k-80-povey-snip", wav_16k, dict(sample_rate=16000, num_mel_bins=80, window_type="povey", snip_edges=True, remove_dc_offset=True, preemphasis_coeff=0.97)),
        ("16k-80-povey-nosnip", wav_16k, dict(sample_rate=16000, num_mel_bins=80, window_type="povey", snip_edges=False, remove_dc_offset=True, preemphasis_coeff=0.97)),
        ("16k-128-povey-snip", wav_16k, dict(sample_rate=16000, num_mel_bins=128, window_type="povey", snip_edges=True)),
        ("16k-80-hamming-nopre", wav_16k, dict(sample_rate=16000, num_mel_bins=80, window_type="hamming", preemphasis_coeff=0.0, remove_dc_offset=False)),
        ("16k-80-hann-nosnip", wav_16k, dict(sample_rate=16000, num_mel_bins=80, window_type="hann", snip_edges=False)),
        ("16k-80-hanning", wav_16k, dict(sample_rate=16000, num_mel_bins=80, window_type="hanning", high_freq=-400.0)),
        ("16k-80-rect", wav_16k, dict(sample_rate=16000, num_mel_bins=80, window_type="rectangular", high_freq=7600.0)),
        ("16k-80-blackman", wav_16k, dict(sample_rate=16000, num_mel_bins=80, window_type="blackman")),
        ("16k-large-dc", wav_dc, dict(sample_rate=16000, num_mel_bins=80, window_type="povey", remove_dc_offset=True)),
        ("16k-odd-flen401", wav_16k, dict(sample_rate=16000, num_mel_bins=80, frame_length_ms=25.0625, snip_edges=False)),
        ("24k-80-povey", wav_24k, dict(sample_rate=24000, num_mel_bins=80, window_type="povey", snip_edges=True)),
        ("24k-128-hamming-nosnip", wav_24k, dict(sample_rate=24000, num_mel_bins=128, window_type="hamming", snip_edges=False)),
        ("8k-40-povey", wav_8k, dict(sample_rate=8000, num_mel_bins=40, window_type="povey", low_freq=20.0, high_freq=3800.0)),
        ("short-100-nosnip", wav_short, dict(sample_rate=16000, num_mel_bins=80, snip_edges=False)),
        ("tiny-17-nosnip", wav_tiny, dict(sample_rate=16000, num_mel_bins=80, frame_shift_ms=1.0, snip_edges=False)),
        ("multichunk-4500f", wav_16k, dict(sample_rate=16000, num_mel_bins=80, frame_shift_ms=0.4375, snip_edges=True)),
        ("30s-16k-80-povey", wav_30s, dict(sample_rate=16000, num_mel_bins=80, window_type="povey", snip_edges=True)),
    ]

    worst_max = 0.0
    worst_p99 = 0.0
    for label, wav, kw in configs:
        got = audio.kaldi_fbank_f32(wav, **kw)
        exp = _ref_kaldi_fbank_f64(wav, **kw)
        assert got.shape == exp.shape and got.dtype == np.float32, (
            f"{label}: shape/dtype mismatch got={got.shape}/{got.dtype} exp={exp.shape}/{exp.dtype}"
        )
        assert np.all(np.isfinite(got)), f"{label}: non-finite values in kaldi_fbank_f32"
        diff = np.abs(got - exp)
        m_err = float(np.max(diff))
        p99_err = float(np.quantile(diff, 0.99))
        assert m_err < 1e-4 and p99_err < 1e-5, (
            f"{label}: kaldi_fbank_f32 mismatch max_err={m_err:.3e} p99_err={p99_err:.3e}"
        )
        worst_max = max(worst_max, m_err)
        worst_p99 = max(worst_p99, p99_err)

    # Optional torchaudio.compliance.kaldi.fbank cross-check if installed
    ta_note = "torchaudio=N/A"
    if HAS_TORCHAUDIO:
        t_wav = torch.from_numpy(wav_16k).unsqueeze(0)
        ta_ref = torchaudio.compliance.kaldi.fbank(
            t_wav,
            sample_frequency=16000,
            num_mel_bins=80,
            frame_length=25.0,
            frame_shift=10.0,
            preemphasis_coefficient=0.97,
            window_type="povey",
            low_freq=20.0,
            high_freq=0.0,
            remove_dc_offset=True,
            snip_edges=True,
            dither=0.0,
            use_energy=False,
            use_power=True,
            use_log_fbank=True,
            htk_compat=False,
        ).numpy()
        ny_out = audio.kaldi_fbank_f32(wav_16k)
        ta_err = float(np.max(np.abs(ny_out - ta_ref)))
        assert ta_err < 2.5e-4, f"torchaudio mismatch: {ta_err}"
        ta_note = f"torchaudio_max_err={ta_err:.2e}"

    # Pure silence -> exact log(energy_floor) everywhere
    efloor = 1.1920928955078125e-07
    silent = np.zeros(16000, dtype=np.float32)
    sf = audio.kaldi_fbank_f32(silent, energy_floor=efloor)
    assert sf.shape == (98, 80) and np.all(np.isfinite(sf))
    assert float(np.max(np.abs(sf - math.log(efloor)))) < 1e-5

    # Empty & too-short with snip_edges=True
    assert audio.kaldi_fbank_f32(np.empty(0, dtype=np.float32)).shape == (0, 80)
    assert audio.kaldi_fbank_f32(np.zeros(399, dtype=np.float32), snip_edges=True).shape == (0, 80)

    print(
        f"[Gate 2/5] PASS: `kaldi_fbank_f32` verified across {len(configs)} configs "
        f"(Povey/Hamming/Hann/Rect/Blackman, 80/128 mels, 8/16/24 kHz, snip True/False, 30s, silence) | "
        f"max_err={worst_max:.2e} p99_err={worst_p99:.2e} ({ta_note})"
    )


# ---------------------------------------------------------------------------
# Gate 3: LFR + CMVN Exact Parity (FunASR & FireRedASR2)
# ---------------------------------------------------------------------------


def gate_3_lfr_cmvn_parity() -> None:
    rng = np.random.default_rng(8403)
    worst_err = 0.0

    shapes = [
        (1, 80, 7, 6),
        (3, 80, 7, 6),
        (6, 80, 7, 6),
        (7, 80, 7, 6),
        (13, 80, 7, 6),
        (100, 128, 7, 6),
        (3000, 80, 7, 6),
        (50, 80, 5, 3),
        (3000, 80, 1, 1),  # FireRedASR2 standalone CMVN
    ]

    for t_in, d_in, m, n in shapes:
        feats = rng.standard_normal((t_in, d_in)).astype(np.float32)
        out_dim = m * d_in
        means = rng.uniform(-5.0, 5.0, size=out_dim).astype(np.float32)
        istd = rng.uniform(0.1, 2.0, size=out_dim).astype(np.float32)

        # 1. No CMVN
        g0 = audio.lfr_cmvn_f32(feats, lfr_m=m, lfr_n=n)
        e0 = _ref_funasr_lfr_cmvn(feats, lfr_m=m, lfr_n=n)
        assert g0.shape == e0.shape and np.array_equal(g0, e0), f"No-CMVN mismatch {(t_in, d_in, m, n)}"

        # 2. Standard (x - means) * istd
        g1 = audio.lfr_cmvn_f32(feats, lfr_m=m, lfr_n=n, cmvn_means=means, cmvn_istd=istd, add_shift=False)
        e1 = _ref_funasr_lfr_cmvn(feats, lfr_m=m, lfr_n=n, cmvn_means=means, cmvn_istd=istd, add_shift=False)
        err1 = float(np.max(np.abs(g1 - e1)))
        assert err1 < 1e-6, f"Standard CMVN mismatch {(t_in, d_in, m, n)}: err={err1}"

        # 3. FunASR add_shift (x + means) * istd
        g2 = audio.lfr_cmvn_f32(feats, lfr_m=m, lfr_n=n, cmvn_means=means, cmvn_istd=istd, add_shift=True)
        e2 = _ref_funasr_lfr_cmvn(feats, lfr_m=m, lfr_n=n, cmvn_means=means, cmvn_istd=istd, add_shift=True)
        err2 = float(np.max(np.abs(g2 - e2)))
        assert err2 < 1e-6, f"FunASR add_shift CMVN mismatch {(t_in, d_in, m, n)}: err={err2}"
        worst_err = max(worst_err, err1, err2)

    # Partial CMVN (means-only, istd-only), (1, out_dim) 2D CMVN, and (D,) broadcast CMVN
    f17 = rng.standard_normal((17, 80)).astype(np.float32)
    m560 = rng.standard_normal((1, 560)).astype(np.float32)
    s80 = rng.uniform(0.2, 1.5, size=80).astype(np.float32)
    gm_only = audio.lfr_cmvn_f32(f17, lfr_m=7, lfr_n=6, cmvn_means=m560)
    em_only = _ref_funasr_lfr_cmvn(f17, lfr_m=7, lfr_n=6, cmvn_means=m560)
    assert float(np.max(np.abs(gm_only - em_only))) < 1e-6
    gs_only = audio.lfr_cmvn_f32(f17, lfr_m=7, lfr_n=6, cmvn_istd=s80)
    es_only = _ref_funasr_lfr_cmvn(f17, lfr_m=7, lfr_n=6, cmvn_istd=s80)
    assert float(np.max(np.abs(gs_only - es_only))) < 1e-6

    # Empty features
    assert audio.lfr_cmvn_f32(np.empty((0, 80), dtype=np.float32), lfr_m=7, lfr_n=6).shape == (0, 560)

    # End-to-end ASR ingress chain: PCM16 bytes -> kaldi_fbank_f32 -> lfr_cmvn_f32
    pcm_i16 = rng.integers(-32768, 32768, size=16000, dtype=np.int16)
    pcm_b = pcm_i16.astype("<i2").tobytes()
    wav_ny = audio.pcm16_bytes_to_f32(pcm_b)
    fb_ny = audio.kaldi_fbank_f32(wav_ny, sample_rate=16000, num_mel_bins=80, window_type="hamming")
    out_ny = audio.lfr_cmvn_f32(fb_ny, lfr_m=7, lfr_n=6, cmvn_means=m560, cmvn_istd=s80, add_shift=True)
    wav_ref = pcm_i16.astype(np.float32) / np.float32(32768.0)
    fb_ref = _ref_kaldi_fbank_f64(wav_ref, sample_rate=16000, num_mel_bins=80, window_type="hamming")
    out_ref = _ref_funasr_lfr_cmvn(fb_ref, lfr_m=7, lfr_n=6, cmvn_means=m560, cmvn_istd=s80, add_shift=True)
    chain_err = float(np.max(np.abs(out_ny - out_ref)))
    assert chain_err < 1e-4, f"End-to-end ASR chain error={chain_err}"

    print(
        f"[Gate 3/5] PASS: `lfr_cmvn_f32` verified across {len(shapes)} shapes "
        f"(T=1, T<m, T=3000, FireRedASR2 m=1/n=1, FunASR add_shift & std) | "
        f"lfr_max_err={worst_err:.2e} e2e_pcm16_fbank_lfr_err={chain_err:.2e}"
    )


# ---------------------------------------------------------------------------
# Gate 4: Independent `nytro-check` Certificate Audit + NaN/Inf/Bounds Guards
# ---------------------------------------------------------------------------


def gate_4_certificates_and_boundary_guards() -> None:
    new_getters = [
        audio.get_pcm16_le_u8_to_f32,
        audio.get_kaldi_fbank_f32,
        audio.get_lfr_cmvn_f32,
    ]
    for getter in new_getters:
        kfn = getter()
        chk = nytro.verify_certificate(kfn)
        assert "witnesses_bound=true" in chk and "completeness_audited=true" in chk, (
            f"Certificate audit failed for {getter.__name__}: {chk}"
        )

    good_wav = np.zeros(800, dtype=np.float32)
    nan_wav = good_wav.copy()
    nan_wav[123] = np.float32("nan")
    inf_wav = good_wav.copy()
    inf_wav[456] = np.float32("-inf")
    short_nan_wav = np.array([0.1, float("nan"), 0.2], dtype=np.float32)

    good_feats = np.zeros((16, 80), dtype=np.float32)
    nan_feats = good_feats.copy()
    nan_feats[3, 19] = np.float32("nan")
    inf_feats = good_feats.copy()
    inf_feats[7, 42] = np.float32("inf")
    good_vec = np.ones(560, dtype=np.float32)
    nan_vec = good_vec.copy()
    nan_vec[200] = np.float32("nan")
    inf_vec = good_vec.copy()
    inf_vec[559] = np.float32("inf")

    invalid_calls = [
        ("pcm16 odd bytes", lambda: audio.pcm16_bytes_to_f32(b"\x00\x01\x02")),
        ("pcm16 odd bytearray", lambda: audio.pcm16_bytes_to_f32(bytearray(b"\x01"))),
        ("pcm16 odd memoryview", lambda: audio.pcm16_bytes_to_f32(memoryview(b"\x01\x02\x03"))),
        ("kaldi NaN wav", lambda: audio.kaldi_fbank_f32(nan_wav)),
        ("kaldi Inf wav", lambda: audio.kaldi_fbank_f32(inf_wav)),
        ("kaldi short NaN wav", lambda: audio.kaldi_fbank_f32(short_nan_wav, snip_edges=True)),
        ("kaldi bad sample_rate", lambda: audio.kaldi_fbank_f32(good_wav, sample_rate=0)),
        ("kaldi bad num_mel_bins", lambda: audio.kaldi_fbank_f32(good_wav, num_mel_bins=0)),
        ("kaldi bad window_type", lambda: audio.kaldi_fbank_f32(good_wav, window_type="kaiser")),
        ("kaldi non-positive energy_floor", lambda: audio.kaldi_fbank_f32(good_wav, energy_floor=0.0)),
        ("kaldi NaN preemph", lambda: audio.kaldi_fbank_f32(good_wav, preemphasis_coeff=float("nan"))),
        ("kaldi low_freq >= high_freq", lambda: audio.kaldi_fbank_f32(good_wav, low_freq=4000.0, high_freq=3000.0)),
        ("lfr NaN feats", lambda: audio.lfr_cmvn_f32(nan_feats)),
        ("lfr Inf feats", lambda: audio.lfr_cmvn_f32(inf_feats)),
        ("lfr NaN means", lambda: audio.lfr_cmvn_f32(good_feats, cmvn_means=nan_vec, cmvn_istd=good_vec)),
        ("lfr Inf istd", lambda: audio.lfr_cmvn_f32(good_feats, cmvn_means=good_vec, cmvn_istd=inf_vec)),
        ("lfr bad lfr_m", lambda: audio.lfr_cmvn_f32(good_feats, lfr_m=0)),
        ("lfr bad lfr_n", lambda: audio.lfr_cmvn_f32(good_feats, lfr_n=65)),
        ("lfr wrong cmvn len", lambda: audio.lfr_cmvn_f32(good_feats, cmvn_means=np.zeros(123, dtype=np.float32))),
        ("lfr 1D input", lambda: audio.lfr_cmvn_f32(np.zeros(80, dtype=np.float32))),
    ]
    for desc, fn in invalid_calls:
        try:
            fn()
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError for `{desc}`, but call succeeded!")

    print(
        f"[Gate 4/5] PASS: All {len(new_getters)}/3 new kernels passed independent `nytro-check` "
        f"(`witnesses_bound=true`, `completeness_audited=true`) + "
        f"{len(invalid_calls)}/{len(invalid_calls)} NaN/Inf/bounds guards rejected"
    )


# ---------------------------------------------------------------------------
# Gate 5: Live Apple Silicon Speedup Benchmarks
# ---------------------------------------------------------------------------


def _bench_ms(fn, iters: int = 30) -> float:
    for _ in range(3):
        fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) * 1000.0 / iters


def gate_5_live_speedups() -> None:
    print("\n=== Gate 5/5: Live Apple Silicon Speedups (Verified Nytro C11 vs Baselines) ===")
    rng = np.random.default_rng(202684)
    rows_out: list[tuple[str, float, float]] = []

    # 1. pcm16_bytes_to_f32: 30s 16 kHz (960 KB = 480K samples)
    pcm30s = rng.integers(-32768, 32768, size=480_000, dtype=np.int16).astype("<i2").tobytes()
    t_ny = _bench_ms(lambda: audio.pcm16_bytes_to_f32(pcm30s), 60)
    t_np = _bench_ms(lambda: np.frombuffer(pcm30s, dtype="<i2").astype(np.float32) / np.float32(32768.0), 60)
    rows_out.append(("pcm16_bytes_to_f32 30s (960 KB)", t_np, t_ny))

    # 2. pcm16_bytes_to_f32: 100ms 16 kHz WebSocket chunk (3.2 KB = 1600 samples)
    pcm100ms = rng.integers(-32768, 32768, size=1600, dtype=np.int16).astype("<i2").tobytes()
    t_ny = _bench_ms(lambda: audio.pcm16_bytes_to_f32(pcm100ms), 1000)
    t_np = _bench_ms(lambda: np.frombuffer(pcm100ms, dtype="<i2").astype(np.float32) / np.float32(32768.0), 1000)
    rows_out.append(("pcm16_bytes_to_f32 100ms WS (3.2 KB)", t_np, t_ny))

    # 3. kaldi_fbank_f32: 8s 16 kHz, 80 mels, Povey, n_fft=512
    wav8s = rng.uniform(-0.7, 0.7, size=128_000).astype(np.float32)
    win400 = _ref_kaldi_window_f64(400, "povey").astype(np.float32)
    mel80 = _ref_kaldi_mel_banks_f64(16000, 80, 512, 20.0, 0.0).astype(np.float32)
    t_ny = _bench_ms(lambda: audio.kaldi_fbank_f32(wav8s), 40)
    t_np = _bench_ms(lambda: _ref_kaldi_fbank_numpy_f32_fast(wav8s, win400, mel80), 40)
    rows_out.append(("kaldi_fbank 8s [798,80] vs NumPy", t_np, t_ny))

    # 4. kaldi_fbank_f32: 30s 16 kHz, 80 mels, Povey, n_fft=512 vs NumPy vectorized
    wav30s = rng.uniform(-0.7, 0.7, size=480_000).astype(np.float32)
    t_ny30 = _bench_ms(lambda: audio.kaldi_fbank_f32(wav30s), 25)
    t_np30 = _bench_ms(lambda: _ref_kaldi_fbank_numpy_f32_fast(wav30s, win400, mel80), 25)
    rows_out.append(("kaldi_fbank 30s [2998,80] vs NumPy", t_np30, t_ny30))

    # 5. kaldi_fbank_f32: 30s vs FireRedASR2-style `tolist()` + frame loop baseline
    t_fr30 = _bench_ms(lambda: _ref_fireredasr2_tolist_baseline(wav30s, win400, mel80), 10)
    rows_out.append(("kaldi_fbank 30s vs FireRed tolist()", t_fr30, t_ny30))

    # 6. lfr_cmvn_f32: [3000, 80], m=7, n=6 vs NumPy as_strided+copy+CMVN
    feats3k = rng.standard_normal((3000, 80)).astype(np.float32)
    means560 = rng.standard_normal(560).astype(np.float32)
    istd560 = rng.uniform(0.2, 2.0, size=560).astype(np.float32)
    t_ny_lfr = _bench_ms(lambda: audio.lfr_cmvn_f32(feats3k, lfr_m=7, lfr_n=6, cmvn_means=means560, cmvn_istd=istd560), 100)
    t_np_lfr = _bench_ms(lambda: _ref_numpy_strided_lfr_cmvn(feats3k, 7, 6, means560, istd560), 100)
    rows_out.append(("lfr_cmvn [3000,80] m=7,n=6 vs NumPy", t_np_lfr, t_ny_lfr))

    # 7. lfr_cmvn_f32: [3000, 80], m=7, n=6 vs FunASR Python loop baseline
    t_fun_lfr = _bench_ms(lambda: _ref_funasr_lfr_cmvn(feats3k, 7, 6, means560, istd560), 30)
    rows_out.append(("lfr_cmvn [3000,80] vs FunASR loop", t_fun_lfr, t_ny_lfr))

    print(f"  {'Workload':<38s} {'Baseline':>11s} {'Nytro C11':>11s} {'Speedup':>10s}")
    print(f"  {'-' * 38} {'-' * 11} {'-' * 11} {'-' * 10}")
    for name, t_ref, t_ny_ms in rows_out:
        sp = t_ref / max(t_ny_ms, 1e-6)
        print(f"  {name:<38s} {t_ref:8.3f} ms {t_ny_ms:8.3f} ms {sp:8.2f}x")
    print("[Gate 5/5] PASS: Live Apple Silicon benchmarks completed")


def main() -> None:
    print("=== Nytro v84: Verified `pcm16_bytes_to_f32`, `kaldi_fbank_f32`, & `lfr_cmvn_f32` Suite ===")
    gate_1_pcm16_exhaustive_parity()
    gate_2_kaldi_fbank_parity()
    gate_3_lfr_cmvn_parity()
    gate_4_certificates_and_boundary_guards()
    gate_5_live_speedups()
    print("\nALL 5/5 V84 PCM16 / KALDI FBANK / LFR+CMVN GATES PASSED!")


if __name__ == "__main__":
    main()
