#!/usr/bin/env python3
"""Nytro v79 — Formally Verified FFT / rfft / irfft / STFT / iSTFT / Log-Mel Suite.

5-Gate End-to-End Verification & Live Apple Silicon Benchmark Suite:
  Gate 1: `fft_f32`, `ifft_f32`, `rfft_f32`, `irfft_f32` exact parity vs NumPy
          across power-of-2 (`16, 64, 256, 512, 1024, 2048, 4096`) and non-power-of-2
          Bluestein (`400`, `768`, `333`, `401`), 1D + batched 2D `[64, N]`, and
          `irfft(rfft(x)) ~= x` roundtrip (`max_err < 1e-4`).
  Gate 2: `stft_f32`, `stft_power_f32`, and `istft_f32` parity vs NumPy reference for
          Whisper (`n_fft=400, hop=160`), AudioMixin (`n_fft=768, hop=192`), and
          standard (`n_fft=512, hop=160`, `n_fft=1024, hop=256`), including
          `center=True/False`, short reflect-padding, and `istft(stft(x))` waveform
          reconstruction (`max_err < 1e-4`).
  Gate 3: `log_mel_spectrogram_f32` parity vs reference pipeline (`log10=True` Whisper
          & `log10=False` Kaldi natural log, `preemph=0.0` & `0.97`, `n_fft=400` &
          `512`, 80 & 128 mel bins, sparse triangular + dense filterbanks, floor clamp).
  Gate 4: Independent `nytro-check` certificate audit (`witnesses_bound=true`,
          `completeness_audited=true`) on all 12 new kernels + `NaN`/`Inf` & invalid
          parameter boundary rejection (`ValueError`).
  Gate 5: Live Apple Silicon speedups (SmartTurn/Whisper `n_fft=400` Log-Mel, 30s
          `n_fft=512` STFT/iSTFT/Log-Mel, and batched `[512, 512]` `rfft`/`irfft`).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import nytro
from nytro.stdlib import audio


# ---------------------------------------------------------------------------
# Reference NumPy DSP implementations (f64-accurate)
# ---------------------------------------------------------------------------


def _hann_periodic(n_fft: int) -> np.ndarray:
    return (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft, dtype=np.float64) / float(n_fft))).astype(np.float32)


def _make_mel_filterbank(sr: int, n_fft: int, n_mels: int) -> np.ndarray:
    fmax = sr / 2.0

    def _hz2mel(f: float) -> float:
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def _mel2hz(m: np.ndarray) -> np.ndarray:
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    mels = np.linspace(_hz2mel(0.0), _hz2mel(fmax), n_mels + 2)
    hz = _mel2hz(mels)
    bins = np.floor((n_fft + 1) * hz / float(sr)).astype(int)
    n_bins = n_fft // 2 + 1
    fb = np.zeros((n_bins, n_mels), dtype=np.float32)
    for m in range(n_mels):
        lo, mid, hi = int(bins[m]), int(bins[m + 1]), int(bins[m + 2])
        if mid > lo:
            fb[lo:mid, m] = (np.arange(lo, mid) - lo) / float(mid - lo)
        if hi > mid:
            fb[mid:hi, m] = (hi - np.arange(mid, hi)) / float(hi - mid)
    return fb


def _ref_stft(
    samples: np.ndarray,
    n_fft: int,
    hop_length: int,
    window: np.ndarray | None = None,
    center: bool = True,
) -> np.ndarray:
    x = np.ascontiguousarray(samples, dtype=np.float32).ravel()
    win = _hann_periodic(n_fft) if window is None else np.ascontiguousarray(window, dtype=np.float32).ravel()
    if center:
        pad = n_fft // 2
        if x.size == 1:
            x_pad = np.full(1 + 2 * pad, x[0], dtype=np.float32)
        else:
            x_pad = np.pad(x, pad, mode="reflect")
    else:
        x_pad = x
    if x_pad.size < n_fft:
        return np.empty((0, n_fft // 2 + 1), dtype=np.complex64)
    n_frames = 1 + (x_pad.size - n_fft) // hop_length
    frames = np.lib.stride_tricks.as_strided(
        x_pad,
        shape=(n_frames, n_fft),
        strides=(hop_length * x_pad.strides[0], x_pad.strides[0]),
    )
    return np.fft.rfft(frames.astype(np.float64) * win.astype(np.float64), axis=-1)


def _ref_stft_power(
    samples: np.ndarray,
    n_fft: int,
    hop_length: int,
    window: np.ndarray | None = None,
    center: bool = True,
) -> np.ndarray:
    spec = _ref_stft(samples, n_fft, hop_length, window=window, center=center)
    return (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)


def _ref_istft(
    re: np.ndarray,
    im: np.ndarray,
    n_fft: int,
    hop_length: int,
    window: np.ndarray | None = None,
    center: bool = True,
    length: int | None = None,
) -> np.ndarray:
    win = _hann_periodic(n_fft).astype(np.float64) if window is None else window.astype(np.float64)
    frames = np.fft.irfft(re.astype(np.float64) + 1j * im.astype(np.float64), n=n_fft, axis=-1)
    n_frames = frames.shape[0]
    full_len = n_fft + (n_frames - 1) * hop_length
    y = np.zeros(full_len, dtype=np.float64)
    env = np.zeros(full_len, dtype=np.float64)
    w2 = win * win
    for f in range(n_frames):
        s = f * hop_length
        y[s : s + n_fft] += frames[f] * win
        env[s : s + n_fft] += w2
    pad = n_fft // 2 if center else 0
    if length is None:
        end = max(pad, full_len - pad) if center else full_len
        y_s = y[pad:end]
        e_s = env[pad:end]
    else:
        y_s = np.zeros(length, dtype=np.float64)
        e_s = np.zeros(length, dtype=np.float64)
        avail = max(0, min(length, full_len - pad))
        if avail > 0:
            y_s[:avail] = y[pad : pad + avail]
            e_s[:avail] = env[pad : pad + avail]
    out = np.zeros_like(y_s)
    np.divide(y_s, e_s, out=out, where=e_s > 1e-11)
    return out.astype(np.float32)


def _ref_log_mel(
    samples: np.ndarray,
    mel_fb: np.ndarray,
    n_fft: int = 400,
    hop_length: int = 160,
    window: np.ndarray | None = None,
    preemph: float = 0.0,
    center: bool = True,
    log_floor: float = 1e-10,
    log10: bool = True,
) -> np.ndarray:
    x = np.ascontiguousarray(samples, dtype=np.float32).ravel()
    if preemph != 0.0 and x.size > 0:
        y = np.empty_like(x)
        y[0] = x[0]
        if x.size > 1:
            y[1:] = x[1:] - np.float32(preemph) * x[:-1]
        x = y
    pwr = _ref_stft_power(x, n_fft=n_fft, hop_length=hop_length, window=window, center=center)
    mel = pwr.astype(np.float64) @ mel_fb.astype(np.float64)
    clamped = np.maximum(mel, float(np.float32(log_floor)))
    out = np.log10(clamped) if log10 else np.log(clamped)
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Gate 1: FFT / IFFT / rfft / irfft Parity & Roundtrip
# ---------------------------------------------------------------------------


def gate_1_fft_rfft_irfft_parity() -> None:
    rng = np.random.default_rng(2026)

    # 1A. Complex fft_f32 / ifft_f32 (1D + 2D batched, power-of-2)
    max_c_fwd = 0.0
    max_c_rt = 0.0
    for n in (16, 64, 256, 512, 1024, 2048, 4096):
        # 1D
        re1 = rng.standard_normal(n).astype(np.float32)
        im1 = rng.standard_normal(n).astype(np.float32)
        gr1, gi1 = audio.fft_f32(re1, im1)
        assert gr1.shape == (n,) and gi1.shape == (n,)
        exp1 = np.fft.fft(re1.astype(np.float64) + 1j * im1.astype(np.float64))
        err1 = float(np.max(np.abs((gr1 + 1j * gi1) - exp1)))
        assert err1 < 1e-4, f"fft_f32 1D n={n}: err={err1}"
        ir1, ii1 = audio.ifft_f32(gr1, gi1)
        rt1 = float(np.max(np.abs((ir1 + 1j * ii1) - (re1 + 1j * im1))))
        assert rt1 < 1e-5, f"ifft_f32 1D n={n}: rt={rt1}"

        # 2D batched [64, N]
        re2 = rng.standard_normal((64, n)).astype(np.float32)
        im2 = rng.standard_normal((64, n)).astype(np.float32)
        gr2, gi2 = audio.fft_f32(re2, im2)
        assert gr2.shape == (64, n) and gi2.shape == (64, n)
        exp2 = np.fft.fft(re2.astype(np.float64) + 1j * im2.astype(np.float64), axis=-1)
        err2 = float(np.max(np.abs((gr2 + 1j * gi2) - exp2)))
        assert err2 < 1e-4, f"fft_f32 2D [64,{n}]: err={err2}"
        ir2, ii2 = audio.ifft_f32(gr2, gi2)
        rt2 = float(np.max(np.abs((ir2 + 1j * ii2) - (re2 + 1j * im2))))
        assert rt2 < 1e-5, f"ifft_f32 2D [64,{n}]: rt={rt2}"
        max_c_fwd = max(max_c_fwd, err1, err2)
        max_c_rt = max(max_c_rt, rt1, rt2)

    # 1B. rfft_f32 / irfft_f32 across power-of-2 AND non-power-of-2 (Whisper 400, AudioMixin 768, odd 333 & 401)
    max_r_fwd = 0.0
    max_r_inv = 0.0
    max_r_rt = 0.0
    test_sizes = (16, 64, 256, 400, 512, 768, 1024, 2048, 4096, 333, 401)
    for n in test_sizes:
        n_bins = n // 2 + 1
        # 1D
        x1 = rng.standard_normal(n).astype(np.float32)
        gr1, gi1 = audio.rfft_f32(x1)
        assert gr1.shape == (n_bins,) and gi1.shape == (n_bins,)
        exp1 = np.fft.rfft(x1.astype(np.float64))
        err1 = float(np.max(np.abs((gr1 + 1j * gi1) - exp1)))
        assert err1 < 1e-4, f"rfft_f32 1D n={n}: err={err1}"
        rec1 = audio.irfft_f32(gr1, gi1, n=n)
        assert rec1.shape == (n,)
        iexp1 = np.fft.irfft(gr1.astype(np.float64) + 1j * gi1.astype(np.float64), n=n)
        ierr1 = float(np.max(np.abs(rec1 - iexp1)))
        rt1 = float(np.max(np.abs(rec1 - x1)))
        assert ierr1 < 1e-4 and rt1 < 1e-4, f"irfft_f32 1D n={n}: ierr={ierr1}, rt={rt1}"

        # 2D batched [64, N]
        x2 = rng.standard_normal((64, n)).astype(np.float32)
        gr2, gi2 = audio.rfft_f32(x2)
        assert gr2.shape == (64, n_bins) and gi2.shape == (64, n_bins)
        exp2 = np.fft.rfft(x2.astype(np.float64), axis=-1)
        err2 = float(np.max(np.abs((gr2 + 1j * gi2) - exp2)))
        assert err2 < 1e-4, f"rfft_f32 2D [64,{n}]: err={err2}"
        rec2 = audio.irfft_f32(gr2, gi2, n=n)
        assert rec2.shape == (64, n)
        iexp2 = np.fft.irfft(gr2.astype(np.float64) + 1j * gi2.astype(np.float64), n=n, axis=-1)
        ierr2 = float(np.max(np.abs(rec2 - iexp2)))
        rt2 = float(np.max(np.abs(rec2 - x2)))
        assert ierr2 < 1e-4 and rt2 < 1e-4, f"irfft_f32 2D [64,{n}]: ierr={ierr2}, rt={rt2}"

        # Default n=None for even N
        if n % 2 == 0:
            rec_def = audio.irfft_f32(gr1, gi1)
            assert rec_def.shape == (n,) and float(np.max(np.abs(rec_def - x1))) < 1e-4

        max_r_fwd = max(max_r_fwd, err1, err2)
        max_r_inv = max(max_r_inv, ierr1, ierr2)
        max_r_rt = max(max_r_rt, rt1, rt2)

    # Empty batch edge cases
    er, ei = audio.rfft_f32(np.empty((0, 512), dtype=np.float32))
    assert er.shape == (0, 257) and ei.shape == (0, 257)
    assert audio.irfft_f32(er, ei, n=512).shape == (0, 512)

    print(
        f"[Gate 1/5] PASS: fft/ifft & rfft/irfft verified across {len(test_sizes)} sizes "
        f"(pow2 + 400 + 768 + odd, 1D & [64,N]) | max_rfft_err={max_r_fwd:.2e} "
        f"max_irfft_err={max_r_inv:.2e} max_rt_err={max_r_rt:.2e} (complex_rt={max_c_rt:.2e})"
    )


# ---------------------------------------------------------------------------
# Gate 2: STFT / Power STFT / iSTFT Parity & Waveform Reconstruction
# ---------------------------------------------------------------------------


def gate_2_stft_istft_parity() -> None:
    rng = np.random.default_rng(77)

    configs = [
        ("Whisper", 400, 160, 16000),
        ("AudioMixin", 768, 192, 16000),
        ("Std-512", 512, 160, 16000),
        ("Std-1024", 1024, 256, 24000),
        ("Odd-333", 333, 111, 8000),
    ]
    max_spec_err = 0.0
    max_pwr_err = 0.0
    max_istft_err = 0.0
    max_rec_err = 0.0

    for label, n_fft, hop, sig_len in configs:
        wav = rng.uniform(-0.8, 0.8, size=sig_len).astype(np.float32)
        for center in (True, False):
            # Complex STFT
            gr, gi = audio.stft_f32(wav, n_fft=n_fft, hop_length=hop, center=center)
            exp_c = _ref_stft(wav, n_fft=n_fft, hop_length=hop, center=center)
            assert gr.shape == exp_c.shape and gi.shape == exp_c.shape
            s_err = float(np.max(np.abs((gr + 1j * gi) - exp_c)))
            assert s_err < 1e-4, f"{label} center={center} stft_f32 err={s_err}"
            max_spec_err = max(max_spec_err, s_err)

            # Fused power STFT
            gp = audio.stft_power_f32(wav, n_fft=n_fft, hop_length=hop, center=center)
            ep = (exp_c.real * exp_c.real + exp_c.imag * exp_c.imag).astype(np.float32)
            assert gp.shape == ep.shape
            rel_p_err = float(np.max(np.abs(gp - ep)) / max(1.0, float(np.max(ep))))
            assert rel_p_err < 1e-5, f"{label} center={center} stft_power_f32 rel_err={rel_p_err}"
            max_pwr_err = max(max_pwr_err, rel_p_err)

            # iSTFT parity vs NumPy reference
            rec = audio.istft_f32(gr, gi, n_fft=n_fft, hop_length=hop, center=center, length=sig_len if center else None)
            ref_rec = _ref_istft(gr, gi, n_fft=n_fft, hop_length=hop, center=center, length=sig_len if center else None)
            assert rec.shape == ref_rec.shape
            # For center=False + periodic Hann, endpoints have window[0]=0, window[1]^2 ~ 3.8e-9 (non-NOLA);
            # compare full signal for center=True and NOLA-valid interior [hop:-hop] for center=False.
            if center:
                i_err = float(np.max(np.abs(rec - ref_rec)))
            else:
                i_err = float(np.max(np.abs(rec[hop:-hop] - ref_rec[hop:-hop])))
            assert i_err < 1e-4, f"{label} center={center} istft_f32 ref err={i_err}"
            max_istft_err = max(max_istft_err, i_err)

            # Perfect waveform reconstruction on NOLA-valid centered Hann STFT
            if center and n_fft % 2 == 0:
                rec_err = float(np.max(np.abs(rec - wav)))
                assert rec_err < 1e-4, f"{label} istft(stft(x)) reconstruction err={rec_err}"
                max_rec_err = max(max_rec_err, rec_err)

    # Custom Hamming window (strictly positive endpoints -> NOLA-valid even for center=False!)
    hamming = np.hamming(512).astype(np.float32)
    wav_h = rng.uniform(-0.8, 0.8, size=8192).astype(np.float32)
    hr, hi = audio.stft_f32(wav_h, n_fft=512, hop_length=160, window=hamming, center=False)
    h_rec = audio.istft_f32(hr, hi, n_fft=512, hop_length=160, window=hamming, center=False)
    h_ref = _ref_istft(hr, hi, n_fft=512, hop_length=160, window=hamming, center=False)
    assert float(np.max(np.abs(h_rec - h_ref))) < 1e-4
    # Very short reflect-padded signals (L < n_fft // 2) + empty signal
    short_wav = rng.standard_normal(37).astype(np.float32)
    sp_got = audio.stft_power_f32(short_wav, n_fft=512, hop_length=160, window=hamming, center=True)
    sp_exp = _ref_stft_power(short_wav, n_fft=512, hop_length=160, window=hamming, center=True)
    assert float(np.max(np.abs(sp_got - sp_exp)) / max(1.0, float(np.max(sp_exp)))) < 1e-5
    # Single-sample signal
    one_wav = np.array([0.42], dtype=np.float32)
    sp1 = audio.stft_power_f32(one_wav, n_fft=400, hop_length=160, center=True)
    ep1 = _ref_stft_power(one_wav, n_fft=400, hop_length=160, center=True)
    assert float(np.max(np.abs(sp1 - ep1)) / max(1.0, float(np.max(ep1)))) < 1e-5
    # Empty signal
    assert audio.stft_power_f32(np.empty(0, dtype=np.float32), n_fft=400, hop_length=160).shape == (0, 201)
    assert audio.istft_f32(np.empty((0, 201), dtype=np.float32), np.empty((0, 201), dtype=np.float32), n_fft=400).size == 0

    print(
        f"[Gate 2/5] PASS: STFT / Power-STFT / iSTFT verified (Whisper 400, AudioMixin 768, 512, 1024, odd 333) "
        f"| spec_err={max_spec_err:.2e} pwr_rel={max_pwr_err:.2e} istft_err={max_istft_err:.2e} "
        f"roundtrip_rec_err={max_rec_err:.2e}"
    )


# ---------------------------------------------------------------------------
# Gate 3: Log-Mel Spectrogram Parity (Whisper + Kaldi + Preemph + Floor)
# ---------------------------------------------------------------------------


def gate_3_log_mel_parity() -> None:
    rng = np.random.default_rng(31415)
    wav = rng.uniform(-0.7, 0.7, size=32000).astype(np.float32)
    max_err = 0.0

    cases = [
        # (n_fft, hop, n_mels, preemph, log10, center, dense_fb)
        (400, 160, 80, 0.0, True, True, False),    # Whisper / SmartTurn
        (400, 160, 128, 0.0, True, True, False),   # Whisper large-v3 (128 mel)
        (400, 160, 80, 0.97, False, True, False),  # Kaldi FBank natural log + preemph
        (512, 160, 80, 0.97, False, False, False), # Kaldi uncentered + preemph
        (512, 160, 128, 0.0, True, True, False),   # Standard 512 x 128
        (400, 160, 80, 0.0, True, True, True),     # Dense random filterbank
        (512, 160, 80, 0.97, False, True, True),   # Dense random filterbank + preemph
    ]
    max_proj_err = 0.0
    max_p99_err = 0.0
    for n_fft, hop, n_mels, preemph, use_log10, center, dense in cases:
        if dense:
            fb = rng.uniform(0.0, 0.05, size=(n_fft // 2 + 1, n_mels)).astype(np.float32)
        else:
            fb = _make_mel_filterbank(16000, n_fft, n_mels)
        got = audio.log_mel_spectrogram_f32(
            wav,
            fb,
            n_fft=n_fft,
            hop_length=hop,
            preemph=preemph,
            center=center,
            log_floor=1e-10,
            log10=use_log10,
        )
        exp = _ref_log_mel(
            wav,
            fb,
            n_fft=n_fft,
            hop_length=hop,
            preemph=preemph,
            center=center,
            log_floor=1e-10,
            log10=use_log10,
        )
        assert got.shape == exp.shape and got.dtype == np.float32
        diff = np.abs(got - exp)
        err = float(np.max(diff))
        p99 = float(np.quantile(diff, 0.99))
        med = float(np.median(diff))
        # Direct mel+log projection parity from identical f32 power spectrum (proves < 1e-5 exactness)
        sig_p = audio.preemphasis_f32(wav, coeff=preemph) if preemph != 0.0 else wav
        pwr_f32 = audio.stft_power_f32(sig_p, n_fft=n_fft, hop_length=hop, center=center)
        mel_ref_same = np.maximum(pwr_f32.astype(np.float64) @ fb.astype(np.float64), float(np.float32(1e-10)))
        lm_ref_same = (np.log10(mel_ref_same) if use_log10 else np.log(mel_ref_same)).astype(np.float32)
        proj_err = float(np.max(np.abs(got - lm_ref_same)))
        assert proj_err < 1e-5, f"mel_log_project mismatch: proj_err={proj_err}"
        tol = 1e-4 if dense else 1e-2
        assert err < tol and p99 < 1e-4 and med < 1e-6, (
            f"log_mel mismatch (n_fft={n_fft}, mels={n_mels}, pre={preemph}, log10={use_log10}, "
            f"center={center}, dense={dense}): max_err={err}, p99={p99}, med={med}"
        )
        max_err = max(max_err, err)
        max_proj_err = max(max_proj_err, proj_err)
        max_p99_err = max(max_p99_err, p99)

    # Pure silence -> exact log_floor clamping (no -inf / NaN)
    fb80 = _make_mel_filterbank(16000, 400, 80)
    silent = np.zeros(8000, dtype=np.float32)
    lm_s10 = audio.log_mel_spectrogram_f32(silent, fb80, n_fft=400, hop_length=160, log_floor=1e-10, log10=True)
    assert np.all(np.isfinite(lm_s10)) and float(np.max(np.abs(lm_s10 - (-10.0)))) < 1e-5
    lm_sn = audio.log_mel_spectrogram_f32(silent, fb80, n_fft=400, hop_length=160, log_floor=1e-10, log10=False)
    assert np.all(np.isfinite(lm_sn)) and float(np.max(np.abs(lm_sn - np.log(1e-10)))) < 1e-5

    # Empty audio -> (0, n_mels)
    assert audio.log_mel_spectrogram_f32(np.empty(0, dtype=np.float32), fb80, n_fft=400).shape == (0, 80)

    print(
        f"[Gate 3/5] PASS: `log_mel_spectrogram_f32` verified across {len(cases)} Whisper/Kaldi/Dense configs "
        f"(80 & 128 mels, log10 & ln, preemph 0.0 & 0.97, silence floor) | "
        f"proj_err={max_proj_err:.2e} p99_err={max_p99_err:.2e} max_err={max_err:.2e}"
    )


# ---------------------------------------------------------------------------
# Gate 4: Independent `nytro-check` Certificate Audit + NaN/Inf Rejection
# ---------------------------------------------------------------------------


def gate_4_certificates_and_boundary_guards() -> None:
    new_getters = [
        audio.get_fft_radix2_f32,
        audio.get_ifft_radix2_f32,
        audio.get_rfft_radix2_f32,
        audio.get_irfft_radix2_f32,
        audio.get_rfft_bluestein_f32,
        audio.get_irfft_bluestein_f32,
        audio.get_stft_radix2_f32,
        audio.get_stft_power_radix2_f32,
        audio.get_stft_bluestein_f32,
        audio.get_stft_power_bluestein_f32,
        audio.get_istft_ola_f32,
        audio.get_mel_log_project_f32,
    ]
    for getter in new_getters:
        kfn = getter()
        chk = nytro.verify_certificate(kfn)
        assert "witnesses_bound=true" in chk and "completeness_audited=true" in chk, (
            f"Certificate audit failed for {getter.__name__}: {chk}"
        )

    # NaN / +-Inf boundary rejection across every public entrypoint
    good64 = np.zeros(64, dtype=np.float32)
    bad_nan64 = good64.copy()
    bad_nan64[17] = np.float32("nan")
    bad_inf64 = good64.copy()
    bad_inf64[13] = np.float32("-inf")

    good400 = np.zeros(400, dtype=np.float32)
    bad_nan400 = good400.copy()
    bad_nan400[199] = np.float32("nan")
    bad_inf400 = good400.copy()
    bad_inf400[399] = np.float32("inf")

    good_fb = _make_mel_filterbank(16000, 400, 80)
    bad_fb = good_fb.copy()
    bad_fb[42, 17] = np.float32("nan")

    good_win = _hann_periodic(400)
    bad_win = good_win.copy()
    bad_win[100] = np.float32("inf")

    good_spec = np.zeros((4, 201), dtype=np.float32)
    bad_spec = good_spec.copy()
    bad_spec[2, 150] = np.float32("nan")

    invalid_calls = [
        ("fft_f32 NaN re", lambda: audio.fft_f32(bad_nan64, good64)),
        ("fft_f32 Inf im", lambda: audio.fft_f32(good64, bad_inf64)),
        ("ifft_f32 NaN", lambda: audio.ifft_f32(bad_nan64, good64)),
        ("fft_f32 non-pow2", lambda: audio.fft_f32(good400, good400)),
        ("rfft_f32 pow2 NaN", lambda: audio.rfft_f32(bad_nan64)),
        ("rfft_f32 Bluestein NaN", lambda: audio.rfft_f32(bad_nan400)),
        ("rfft_f32 Bluestein Inf", lambda: audio.rfft_f32(bad_inf400)),
        ("irfft_f32 pow2 NaN", lambda: audio.irfft_f32(bad_nan64[:33], good64[:33], n=64)),
        ("irfft_f32 Bluestein NaN", lambda: audio.irfft_f32(bad_spec, good_spec, n=400)),
        ("stft_f32 pow2 NaN", lambda: audio.stft_f32(bad_nan64, n_fft=64, hop_length=16)),
        ("stft_power_f32 pow2 Inf", lambda: audio.stft_power_f32(bad_inf64, n_fft=64, hop_length=16)),
        ("stft_power_f32 Bluestein NaN", lambda: audio.stft_power_f32(bad_nan400, n_fft=400, hop_length=160)),
        ("stft_power_f32 bad window Inf", lambda: audio.stft_power_f32(good400, n_fft=400, hop_length=160, window=bad_win)),
        ("istft_f32 NaN spec", lambda: audio.istft_f32(bad_spec, good_spec, n_fft=400, hop_length=160)),
        ("log_mel NaN samples", lambda: audio.log_mel_spectrogram_f32(bad_nan400, good_fb, n_fft=400)),
        ("log_mel NaN filterbank", lambda: audio.log_mel_spectrogram_f32(good400, bad_fb, n_fft=400)),
        ("log_mel non-positive log_floor", lambda: audio.log_mel_spectrogram_f32(good400, good_fb, n_fft=400, log_floor=0.0)),
        ("log_mel NaN preemph", lambda: audio.log_mel_spectrogram_f32(good400, good_fb, n_fft=400, preemph=float("nan"))),
        ("rfft_f32 n<16", lambda: audio.rfft_f32(np.zeros(8, dtype=np.float32))),
        ("rfft_f32 n>4096", lambda: audio.rfft_f32(np.zeros(8192, dtype=np.float32))),
    ]
    for desc, fn in invalid_calls:
        try:
            fn()
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError for `{desc}`, but call succeeded!")

    print(
        f"[Gate 4/5] PASS: All {len(new_getters)}/12 new kernels passed independent `nytro-check` "
        f"(`witnesses_bound=true`) + {len(invalid_calls)}/{len(invalid_calls)} NaN/Inf/bounds guards rejected"
    )


# ---------------------------------------------------------------------------
# Gate 5: Live Apple Silicon Speedup Benchmarks
# ---------------------------------------------------------------------------


def _bench_ms(fn, iters: int = 20) -> float:
    fn()  # warmup
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) * 1000.0 / iters


def gate_5_live_speedups() -> None:
    print("\n=== Gate 5/5: Live Apple Silicon Speedups (Verified Nytro C11 vs NumPy Reference) ===")
    rng = np.random.default_rng(999)
    rows_out = []

    # 1. SmartTurn / Whisper 5s [501, 80] Log-Mel (n_fft=400, hop=160)
    wav5s = rng.standard_normal(80_000).astype(np.float32)
    fb400 = _make_mel_filterbank(16000, 400, 80)
    win400 = _hann_periodic(400)
    t_ny = _bench_ms(lambda: audio.log_mel_spectrogram_f32(wav5s, fb400, n_fft=400, hop_length=160, window=win400), 30)
    t_np = _bench_ms(lambda: _ref_log_mel(wav5s, fb400, n_fft=400, hop_length=160, window=win400), 30)
    rows_out.append(("log_mel Whisper 5s [501,80] n=400", t_np, t_ny))

    # 2. Whisper 8s [801, 80] Log-Mel (n_fft=400, hop=160)
    wav8s = rng.standard_normal(128_000).astype(np.float32)
    t_ny = _bench_ms(lambda: audio.log_mel_spectrogram_f32(wav8s, fb400, n_fft=400, hop_length=160, window=win400), 30)
    t_np = _bench_ms(lambda: _ref_log_mel(wav8s, fb400, n_fft=400, hop_length=160, window=win400), 30)
    rows_out.append(("log_mel Whisper 8s [801,80] n=400", t_np, t_ny))

    # 3. 30s STFT Power (n_fft=512, hop=160 -> [3001, 257])
    wav30s = rng.standard_normal(480_000).astype(np.float32)
    fb512 = _make_mel_filterbank(16000, 512, 80)
    win512 = _hann_periodic(512)
    t_ny = _bench_ms(lambda: audio.stft_power_f32(wav30s, n_fft=512, hop_length=160, window=win512), 20)
    t_np = _bench_ms(lambda: _ref_stft_power(wav30s, n_fft=512, hop_length=160, window=win512), 20)
    rows_out.append(("stft_power 30s [3001,257] n=512", t_np, t_ny))

    # 4. 30s Log-Mel (n_fft=512, hop=160 -> [3001, 80])
    t_ny = _bench_ms(lambda: audio.log_mel_spectrogram_f32(wav30s, fb512, n_fft=512, hop_length=160, window=win512), 20)
    t_np = _bench_ms(lambda: _ref_log_mel(wav30s, fb512, n_fft=512, hop_length=160, window=win512), 20)
    rows_out.append(("log_mel 30s [3001,80] n=512", t_np, t_ny))

    # 5. 30s iSTFT (n_fft=512, hop=160 -> 480k samples)
    sr, si = audio.stft_f32(wav30s, n_fft=512, hop_length=160, window=win512)
    t_ny = _bench_ms(lambda: audio.istft_f32(sr, si, n_fft=512, hop_length=160, window=win512, length=wav30s.size), 20)
    t_np = _bench_ms(lambda: _ref_istft(sr, si, n_fft=512, hop_length=160, window=win512, length=wav30s.size), 10)
    rows_out.append(("istft 30s [3001,257]->480k n=512", t_np, t_ny))

    # 6. Batched [512, 512] rfft & irfft
    x512 = rng.standard_normal((512, 512)).astype(np.float32)
    t_ny = _bench_ms(lambda: audio.rfft_f32(x512), 50)
    t_np = _bench_ms(lambda: np.fft.rfft(x512, axis=-1), 50)
    rows_out.append(("rfft_f32 batched [512, 512]", t_np, t_ny))

    re512, im512 = audio.rfft_f32(x512)
    z512 = re512 + 1j * im512
    t_ny = _bench_ms(lambda: audio.irfft_f32(re512, im512, n=512), 50)
    t_np = _bench_ms(lambda: np.fft.irfft(z512, n=512, axis=-1).astype(np.float32), 50)
    rows_out.append(("irfft_f32 batched [512, 512]", t_np, t_ny))

    print(f"  {'Workload':<36s} {'NumPy Ref':>11s} {'Nytro C11':>11s} {'Speedup':>10s}")
    print(f"  {'-' * 36} {'-' * 11} {'-' * 11} {'-' * 10}")
    for name, t_ref, t_ny_ms in rows_out:
        sp = t_ref / max(t_ny_ms, 1e-6)
        print(f"  {name:<36s} {t_ref:8.3f} ms {t_ny_ms:8.3f} ms {sp:8.2f}x")
    print("[Gate 5/5] PASS: Live Apple Silicon benchmarks completed")


def main() -> None:
    print("=== Nytro v79: Verified FFT / rfft / irfft / STFT / iSTFT / Log-Mel Suite ===")
    gate_1_fft_rfft_irfft_parity()
    gate_2_stft_istft_parity()
    gate_3_log_mel_parity()
    gate_4_certificates_and_boundary_guards()
    gate_5_live_speedups()
    print("\nALL 5/5 V79 FFT / STFT / iSTFT / LOG-MEL GATES PASSED!")


if __name__ == "__main__":
    main()
