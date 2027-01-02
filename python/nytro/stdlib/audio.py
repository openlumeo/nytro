"""Pre-verified Audio DSP kernels (`nytro.stdlib.audio` — Audio DSP v3).

Zero-dependency verified replacements for common audio preprocessing, spectral DSP,
and telephony paths across `vllm-omni`, `sglang-omni`, `vllm`, `truss`, and `hermes-agent`:
  - `pcm_clamp_f32` / `get_pcm_clamp_f32` — hard limiter / gain scaling into `[-limit, limit]`
  - `preemphasis_f32` / `get_preemphasis_f32` — first-order FIR pre-emphasis filter
    (`y[0] = x[0]`, `y[i] = x[i] - coeff * x[i - 1]`)
  - `rms_energy_f32` / `get_rms_sumsq_f32` — single-pass `f64`-accumulated RMS energy
  - `silence_trim_bounds_f32` / `get_silence_trim_bounds_f32` — leading/trailing
    amplitude threshold trim indices `[start, end)`
  - `polyphase_resample_f32` / `get_polyphase_resample_f32` — zero-allocation `prange`
    polyphase Kaiser/sinc FIR resampler
  - `resample_linear_f32` / `get_resample_linear_f32` — O(1)-per-sample `prange`
    linear resampler
  - `float32_to_pcm16_bytes` / `get_f32_to_pcm16_le_u8` — fused clamp `[-1, 1]` ->
    `* 2^31` -> round -> `>> 16` -> little-endian PCM16 bytes
  - `g711_ulaw_encode` / `get_g711_ulaw_encode` & `g711_ulaw_decode` /
    `get_g711_ulaw_decode` — zero-allocation ITU-T G.711 u-law codec
  - `wsola_best_offset_f32` / `get_wsola_best_offset_f32` — zero-allocation
    `f64`-accumulated WSOLA overlap NCC search
  - `dtw_align_f32` / `get_dtw_align_f32` — No-GIL verified 2D DTW DP + backtrace
  - `hysteresis_segments_f32` / `get_hysteresis_segments_f32` — single-pass
    multi-speaker hysteresis segment extractor
  - `rms_window_min_split_f32` / `get_rms_window_min_split_f32` — single-pass
    `f64`-accumulated windowed minimum-RMS split finder
  - `fft_f32` / `ifft_f32` (`get_fft_radix2_f32`, `get_ifft_radix2_f32`) — batched
    verified radix-2 Cooley-Tukey FFT/IFFT (`16 <= N <= 4096`)
  - `rfft_f32` / `irfft_f32` (`get_rfft_radix2_f32`, `get_rfft_bluestein_f32`,
    `get_irfft_radix2_f32`, `get_irfft_bluestein_f32`) — verified real FFT/iFFT for
    both power-of-2 and arbitrary `N` (`400`, `768`, odd sizes) via half-size packing
    and Bluestein Chirp-Z
  - `stft_f32` / `stft_power_f32` (`get_stft_radix2_f32`, `get_stft_power_radix2_f32`,
    `get_stft_bluestein_f32`, `get_stft_power_bluestein_f32`) — single-pass fused
    reflect-pad + window + `rfft` (+ power) with zero intermediate frame matrix
  - `istft_f32` (`get_istft_ola_f32`) — batched `irfft_f32` + `prange`-parallel
    NOLA-safe overlap-add waveform reconstruction
  - `log_mel_spectrogram_f32` (`get_mel_log_project_f32`) — fused preemphasis +
    STFT power + sparse-aware mel filterbank projection + `log`/`log10` floor
  - `pcm16_bytes_to_f32` (`get_pcm16_le_u8_to_f32`) — zero-allocation `prange`
    signed little-endian PCM16 bytes -> `[-1.0, 1.0)` `f32` ingress decoder
  - `kaldi_fbank_f32` (`get_kaldi_fbank_f32`) — single-pass fused Kaldi
    `torchaudio.compliance.kaldi.fbank` (framing + DC removal + preemphasis +
    Povey/Hamming/Hann window + Radix-2 FFT + power + sparse HTK Mel + `ln`)
  - `lfr_cmvn_f32` (`get_lfr_cmvn_f32`) — single-pass fused FunASR/Kaldi Low
    Frame Rate stacking + affine CMVN (`(x - mean) * istd` or `(x + shift) * istd`)
"""

from __future__ import annotations

from array import array
from functools import lru_cache
import math
import struct
import threading
from typing import Any, Optional, Tuple as PyTuple

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

from nytro import (
    LocalArray,
    MutSlice,
    MutSlice2D,
    MutSlice3D,
    Slice,
    Slice2D,
    bitrev,
    cols,
    decreases,
    dim0,
    dim1,
    dim2,
    ensures,
    f32,
    f64,
    finite,
    i32,
    i64,
    invariant,
    local_array,
    log,
    prange,
    requires,
    rows,
    sqrt,
    u8,
    verified,
)


def _check_finite_f32(val: Any, name: str, *, nonneg: bool = False) -> float:
    x = float(val)
    if not math.isfinite(x):
        raise ValueError(f"{name} must be finite, got {val!r}")
    try:
        x32 = struct.unpack("f", struct.pack("f", x))[0]
    except OverflowError as exc:
        raise ValueError(
            f"{name}={val!r} overflows float32 finite range"
        ) from exc
    if not math.isfinite(x32):
        raise ValueError(f"{name}={val!r} is not finite after narrowing to float32")
    if nonneg and x32 < 0.0:
        raise ValueError(f"{name} must be finite and >= 0.0, got {val!r}")
    return x32


def _as_contig_1d_f32(samples: Any) -> Any:
    if isinstance(samples, np.ndarray) and samples.dtype == np.float32 and samples.ndim == 1 and samples.flags.c_contiguous:
        return samples
    return np.ascontiguousarray(samples, dtype=np.float32).ravel()


def _as_contig_1d_u8(data: Any) -> Any:
    if isinstance(data, np.ndarray) and data.dtype == np.uint8 and data.ndim == 1 and data.flags.c_contiguous:
        return data
    if isinstance(data, (bytes, bytearray, memoryview)):
        return np.frombuffer(data, dtype=np.uint8)
    return np.ascontiguousarray(data, dtype=np.uint8).ravel()


# ---------------------------------------------------------------------------
# Existing v1 kernels (exact API preserved)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def get_pcm_clamp_f32() -> Any:
    @verified
    def stdlib_pcm_clamp_f32(
        src: Slice[f32],
        gain: f32,
        limit: f32,
        out: MutSlice[f32],
    ) -> i64:
        requires(len(src) >= 1)
        requires(len(src) <= 50000000)
        requires(len(out) == len(src))
        requires(finite(src))
        requires(finite(gain))
        requires(finite(limit))
        requires(limit >= 0.0)
        ensures(result >= 0)
        n: i64 = len(src)
        neg_limit: f32 = -limit
        for i in prange(0, n):
            v: f32 = src[i] * gain
            if v < neg_limit:
                v = neg_limit
            if v > limit:
                v = limit
            out[i] = v
        return n

    return stdlib_pcm_clamp_f32


@lru_cache(maxsize=1)
def get_preemphasis_f32() -> Any:
    @verified
    def stdlib_preemphasis_f32(
        src: Slice[f32],
        coeff: f32,
        out: MutSlice[f32],
    ) -> i64:
        requires(len(src) >= 1)
        requires(len(src) <= 50000000)
        requires(len(out) == len(src))
        requires(finite(src))
        requires(finite(coeff))
        ensures(result >= 0)
        n: i64 = len(src)
        out[0] = src[0]
        for i in prange(1, n):
            out[i] = src[i] - coeff * src[i - 1]
        return n

    return stdlib_preemphasis_f32


@lru_cache(maxsize=1)
def get_rms_sumsq_f32() -> Any:
    @verified
    def stdlib_rms_sumsq_f32(x: Slice[f32]) -> f64:
        requires(len(x) >= 1)
        requires(len(x) <= 50000000)
        requires(finite(x))
        n: i64 = len(x)
        acc: f64 = 0.0
        for i in range(0, n):
            v: f64 = f64(x[i])
            acc = acc + v * v
        return acc

    return stdlib_rms_sumsq_f32


@lru_cache(maxsize=1)
def get_silence_trim_bounds_f32() -> Any:
    @verified
    def stdlib_silence_trim_bounds_f32(
        x: Slice[f32],
        threshold: f32,
        out_bounds: MutSlice[i64],
    ) -> i64:
        requires(len(x) >= 1)
        requires(len(x) <= 50000000)
        requires(len(out_bounds) == 2)
        requires(finite(x))
        requires(finite(threshold))
        ensures(result >= 0)
        n: i64 = len(x)
        first: i64 = n
        for i in range(0, n):
            v: f32 = x[i]
            if v < 0.0:
                v = -v
            if v >= threshold:
                first = i
                break
        if first == n:
            out_bounds[0] = 0
            out_bounds[1] = 0
            return 0
        last: i64 = first + 1
        for k in range(0, n):
            j: i64 = n - 1 - k
            if j < first:
                break
            vj: f32 = x[j]
            if vj < 0.0:
                vj = -vj
            if vj >= threshold:
                last = j + 1
                break
        out_bounds[0] = first
        out_bounds[1] = last
        span: i64 = last - first
        if span < 0:
            return 0
        return span

    return stdlib_silence_trim_bounds_f32


# ---------------------------------------------------------------------------
# Audio DSP v2 verified kernels
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def get_polyphase_resample_f32() -> Any:
    @verified
    def stdlib_polyphase_resample_f32(
        samples: Slice[f32],
        phase_kernels: Slice2D[f32],
        up: i64,
        down: i64,
        out: MutSlice[f32],
    ) -> i64:
        requires(len(samples) >= 1)
        requires(len(samples) <= 50000000)
        requires(up >= 1)
        requires(up <= 4096)
        requires(down >= 1)
        requires(down <= 4096)
        requires(rows(phase_kernels) == up)
        requires(cols(phase_kernels) >= 1)
        requires(cols(phase_kernels) <= 4096)
        requires(len(out) >= 1)
        requires(len(out) <= 50000000)
        requires(finite(samples))
        requires(finite(phase_kernels))
        ensures(result >= 1)
        n: i64 = len(samples)
        k_taps: i64 = cols(phase_kernels)
        n_out: i64 = len(out)
        half: i64 = (k_taps - 1) // 2
        for o in prange(0, n_out):
            pos: i64 = o * down
            base: i64 = pos // up
            phase: i64 = pos - base * up
            if phase < 0:
                phase = 0
            if phase >= up:
                phase = up - 1
            idx0: i64 = base - half
            acc: f64 = 0.0
            if idx0 >= 0 and idx0 + k_taps <= n:
                for k in range(0, k_taps):
                    acc = acc + f64(samples[idx0 + k]) * f64(phase_kernels[phase, k])
            else:
                for k in range(0, k_taps):
                    si: i64 = idx0 + k
                    if si >= 0 and si < n:
                        acc = acc + f64(samples[si]) * f64(phase_kernels[phase, k])
            out[o] = f32(acc)
        return n_out

    return stdlib_polyphase_resample_f32


@lru_cache(maxsize=1)
def get_resample_linear_f32() -> Any:
    @verified
    def stdlib_resample_linear_f32(src: Slice[f32], out: MutSlice[f32]) -> i64:
        requires(len(src) >= 1)
        requires(len(src) <= 50000000)
        requires(len(out) >= 1)
        requires(len(out) <= 50000000)
        requires(finite(src))
        ensures(result >= 1)
        n: i64 = len(src)
        m: i64 = len(out)
        if n <= 1:
            v0: f32 = src[0]
            for i in prange(0, m):
                out[i] = v0
            return m
        if m <= 1:
            out[0] = src[0]
            return m
        last: i64 = n - 1
        denom: i64 = m - 1
        scale: f64 = f64(last) / f64(denom)
        for i in prange(0, m):
            pos: f64 = f64(i) * scale
            lo: i64 = i64(pos)
            if lo < 0:
                lo = 0
            if lo >= last:
                lo = last - 1
            hi: i64 = lo + 1
            frac: f64 = pos - f64(lo)
            if frac < 0.0:
                frac = 0.0
            if frac > 1.0:
                frac = 1.0
            a: f64 = f64(src[lo])
            b: f64 = f64(src[hi])
            out[i] = f32(a + frac * (b - a))
        return m

    return stdlib_resample_linear_f32


@lru_cache(maxsize=1)
def get_f32_to_pcm16_le_u8() -> Any:
    @verified
    def stdlib_f32_to_pcm16_le_u8(src: Slice[f32], out_le: MutSlice2D[u8]) -> i64:
        requires(len(src) >= 1)
        requires(len(src) <= 50000000)
        requires(rows(out_le) == len(src))
        requires(cols(out_le) == 2)
        requires(finite(src))
        ensures(result >= 1)
        n: i64 = len(src)
        for i in prange(0, n):
            v: f64 = f64(src[i])
            if v < -1.0:
                v = -1.0
            if v > 1.0:
                v = 1.0
            s: f64 = v * 2147483648.0
            q32: i64 = 0
            if s >= 2147483647.0:
                q32 = 2147483647
            elif s <= -2147483648.0:
                q32 = -2147483648
            elif s >= 0.0:
                q32 = i64(s)
                if q32 < 0:
                    q32 = 0
                if q32 > 2147483647:
                    q32 = 2147483647
                rem: f64 = s - f64(q32)
                if rem > 0.5 or (rem == 0.5 and (q32 & 1) != 0):
                    q32 = q32 + 1
                if q32 > 2147483647:
                    q32 = 2147483647
            else:
                ns: f64 = -s
                qn: i64 = i64(ns)
                if qn < 0:
                    qn = 0
                if qn > 2147483648:
                    qn = 2147483648
                remn: f64 = ns - f64(qn)
                if remn > 0.5 or (remn == 0.5 and (qn & 1) != 0):
                    qn = qn + 1
                if qn > 2147483648:
                    qn = 2147483648
                q32 = -qn
            q16: i64 = 0
            if q32 >= 0:
                q16 = q32 >> 16
            else:
                q16 = -((-q32 + 65535) >> 16)
            u16v: i64 = q16
            if u16v < 0:
                u16v = u16v + 65536
            out_le[i, 0] = u8(u16v & 255)
            out_le[i, 1] = u8((u16v >> 8) & 255)
        return n

    return stdlib_f32_to_pcm16_le_u8


@lru_cache(maxsize=1)
def get_f32_to_pcm16_mode_le_u8() -> Any:
    """Multi-contract verified PCM16 encoder supporting all 4 vLLM-Omni rounding/scale modes:
    mode_id=1: `* 32768.0`, round-half-to-even (`rint`), clamp `[-32768, 32767]`
    mode_id=2: clamp `[-1, 1]`, `* 32767.0`, round-half-to-even (`rint`)
    mode_id=3: clamp `[-1, 1]`, `* 32767.0`, truncate toward zero (`int16`)
    """

    @verified
    def stdlib_f32_to_pcm16_mode_le_u8(src: Slice[f32], out_le: MutSlice2D[u8], mode_id: i64) -> i64:
        requires(len(src) >= 1)
        requires(len(src) <= 50000000)
        requires(rows(out_le) == len(src))
        requires(cols(out_le) == 2)
        requires(mode_id >= 1)
        requires(mode_id <= 3)
        requires(finite(src))
        ensures(result >= 1)
        n: i64 = len(src)
        for i in prange(0, n):
            v: f64 = f64(src[i])
            q16: i64 = 0
            if mode_id == 1:
                s: f64 = v * 32768.0
                if s >= 32767.0:
                    q16 = 32767
                elif s <= -32768.0:
                    q16 = -32768
                elif s >= 0.0:
                    q: i64 = i64(s)
                    if q < 0:
                        q = 0
                    if q > 32767:
                        q = 32767
                    rem: f64 = s - f64(q)
                    if rem > 0.5 or (rem == 0.5 and (q & 1) != 0):
                        q = q + 1
                    if q > 32767:
                        q = 32767
                    q16 = q
                else:
                    ns: f64 = -s
                    qn: i64 = i64(ns)
                    if qn < 0:
                        qn = 0
                    if qn > 32768:
                        qn = 32768
                    remn: f64 = ns - f64(qn)
                    if remn > 0.5 or (remn == 0.5 and (qn & 1) != 0):
                        qn = qn + 1
                    if qn > 32768:
                        qn = 32768
                    q16 = -qn
            elif mode_id == 2:
                if v < -1.0:
                    v = -1.0
                if v > 1.0:
                    v = 1.0
                s2: f64 = v * 32767.0
                if s2 >= 0.0:
                    q2: i64 = i64(s2)
                    if q2 < 0:
                        q2 = 0
                    if q2 > 32767:
                        q2 = 32767
                    rem2: f64 = s2 - f64(q2)
                    if rem2 > 0.5 or (rem2 == 0.5 and (q2 & 1) != 0):
                        q2 = q2 + 1
                    if q2 > 32767:
                        q2 = 32767
                    q16 = q2
                else:
                    ns2: f64 = -s2
                    qn2: i64 = i64(ns2)
                    if qn2 < 0:
                        qn2 = 0
                    if qn2 > 32767:
                        qn2 = 32767
                    remn2: f64 = ns2 - f64(qn2)
                    if remn2 > 0.5 or (remn2 == 0.5 and (qn2 & 1) != 0):
                        qn2 = qn2 + 1
                    if qn2 > 32767:
                        qn2 = 32767
                    q16 = -qn2
            else:
                if v < -1.0:
                    v = -1.0
                if v > 1.0:
                    v = 1.0
                q16 = i64(v * 32767.0)
                if q16 < -32767:
                    q16 = -32767
                if q16 > 32767:
                    q16 = 32767
            u16v: i64 = q16
            if u16v < 0:
                u16v = u16v + 65536
            out_le[i, 0] = u8(u16v & 255)
            out_le[i, 1] = u8((u16v >> 8) & 255)
        return n

    return stdlib_f32_to_pcm16_mode_le_u8


@lru_cache(maxsize=1)
def get_g711_ulaw_encode() -> Any:
    @verified
    def stdlib_g711_ulaw_encode(pcm_le: Slice2D[u8], out_ulaw: MutSlice[u8]) -> i64:
        requires(rows(pcm_le) >= 1)
        requires(rows(pcm_le) <= 50000000)
        requires(cols(pcm_le) == 2)
        requires(len(out_ulaw) == rows(pcm_le))
        ensures(result >= 1)
        n: i64 = rows(pcm_le)
        for i in prange(0, n):
            raw: i64 = i64(pcm_le[i, 0]) + i64(pcm_le[i, 1]) * 256
            sign: i64 = 0
            mag: i64 = raw
            if raw >= 32768:
                sign = 128
                mag = 65536 - raw
            if mag > 32635:
                mag = 32635
            mag = mag + 132
            exp_v: i64 = 0
            t: i64 = mag
            if t >= 2048:
                exp_v = exp_v + 4
                t = t >> 4
            if t >= 512:
                exp_v = exp_v + 2
                t = t >> 2
            if t >= 256:
                exp_v = exp_v + 1
            mant: i64 = (mag >> (exp_v + 3)) & 15
            out_ulaw[i] = u8((sign | (exp_v << 4) | mant) ^ 255)
        return n

    return stdlib_g711_ulaw_encode


@lru_cache(maxsize=1)
def get_g711_ulaw_encode_audioop() -> Any:
    """Verified `prange` CPython `audioop.lin2ulaw` / `vllm-omni` exact G.711 u-law encoder (65,536/65,536)."""

    @verified
    def stdlib_g711_ulaw_encode_audioop(pcm_le: Slice2D[u8], out_ulaw: MutSlice[u8]) -> i64:
        requires(rows(pcm_le) >= 1)
        requires(rows(pcm_le) <= 50000000)
        requires(cols(pcm_le) == 2)
        requires(len(out_ulaw) == rows(pcm_le))
        ensures(result >= 1)
        n: i64 = rows(pcm_le)
        for i in prange(0, n):
            raw: i64 = i64(pcm_le[i, 0]) + i64(pcm_le[i, 1]) * 256
            s: i64 = raw
            if s >= 32768:
                s = s - 65536
            # Exact arithmetic shift right by 2 (floor division by 4)
            pcm: i64 = 0
            if s >= 0:
                pcm = s >> 2
            else:
                pcm = -((-s + 3) >> 2)
            sign: i64 = 0
            mag: i64 = pcm
            if pcm < 0:
                sign = 128
                mag = -pcm
            mag = mag + 33
            if mag > 8191:
                if pcm < 0:
                    out_ulaw[i] = u8(0)
                else:
                    out_ulaw[i] = u8(128)
            else:
                exp_v: i64 = 0
                if mag >= 64:
                    exp_v = 1
                if mag >= 128:
                    exp_v = 2
                if mag >= 256:
                    exp_v = 3
                if mag >= 512:
                    exp_v = 4
                if mag >= 1024:
                    exp_v = 5
                if mag >= 2048:
                    exp_v = 6
                if mag >= 4096:
                    exp_v = 7
                mant: i64 = (mag >> (exp_v + 1)) & 15
                out_ulaw[i] = u8((sign | (exp_v << 4) | mant) ^ 255)
        return n

    return stdlib_g711_ulaw_encode_audioop


@lru_cache(maxsize=1)
def get_g711_alaw_encode() -> Any:
    """Verified `prange` CPython `audioop.lin2alaw` / ITU-T G.711 A-law encoder (65,536/65,536 exact)."""

    @verified
    def stdlib_g711_alaw_encode(pcm_le: Slice2D[u8], out_alaw: MutSlice[u8]) -> i64:
        requires(rows(pcm_le) >= 1)
        requires(rows(pcm_le) <= 50000000)
        requires(cols(pcm_le) == 2)
        requires(len(out_alaw) == rows(pcm_le))
        ensures(result >= 1)
        n: i64 = rows(pcm_le)
        for i in prange(0, n):
            raw: i64 = i64(pcm_le[i, 0]) + i64(pcm_le[i, 1]) * 256
            s: i64 = raw
            if s >= 32768:
                s = s - 65536
            sign: i64 = 128
            mag: i64 = s
            if s < 0:
                sign = 0
                mag = -s - 1
            exp_v: i64 = 0
            if mag >= 256:
                exp_v = 1
            if mag >= 512:
                exp_v = 2
            if mag >= 1024:
                exp_v = 3
            if mag >= 2048:
                exp_v = 4
            if mag >= 4096:
                exp_v = 5
            if mag >= 8192:
                exp_v = 6
            if mag >= 16384:
                exp_v = 7
            mant: i64 = 0
            if exp_v == 0:
                mant = (mag >> 4) & 15
            else:
                mant = (mag >> (exp_v + 3)) & 15
            out_alaw[i] = u8((sign | (exp_v << 4) | mant) ^ 85)
        return n

    return stdlib_g711_alaw_encode


@lru_cache(maxsize=1)
def get_g711_alaw_decode() -> Any:
    """Verified `prange` CPython `audioop.alaw2lin` / ITU-T G.711 A-law decoder (256/256 exact)."""

    @verified
    def stdlib_g711_alaw_decode(alaw: Slice[u8], out_pcm_le: MutSlice2D[u8]) -> i64:
        requires(len(alaw) >= 1)
        requires(len(alaw) <= 50000000)
        requires(rows(out_pcm_le) == len(alaw))
        requires(cols(out_pcm_le) == 2)
        ensures(result >= 1)
        n: i64 = len(alaw)
        for i in prange(0, n):
            d: i64 = i64(alaw[i]) ^ 85
            sign: i64 = d & 128
            exp_v: i64 = (d >> 4) & 7
            mant: i64 = d & 15
            sample: i64 = 0
            if exp_v == 0:
                sample = (mant << 4) + 8
            else:
                sh: i64 = exp_v - 1
                if sh < 0:
                    sh = 0
                sample = ((mant << 4) + 264) << sh
            u16v: i64 = sample
            if sign == 0:
                if sample > 0:
                    u16v = 65536 - sample
                else:
                    u16v = 0
            out_pcm_le[i, 0] = u8(u16v & 255)
            out_pcm_le[i, 1] = u8((u16v >> 8) & 255)
        return n

    return stdlib_g711_alaw_decode


@lru_cache(maxsize=1)
def get_g711_ulaw_decode() -> Any:
    @verified
    def stdlib_g711_ulaw_decode(ulaw: Slice[u8], out_pcm_le: MutSlice2D[u8]) -> i64:
        requires(len(ulaw) >= 1)
        requires(len(ulaw) <= 50000000)
        requires(rows(out_pcm_le) == len(ulaw))
        requires(cols(out_pcm_le) == 2)
        ensures(result >= 1)
        n: i64 = len(ulaw)
        for i in prange(0, n):
            u: i64 = 255 - i64(ulaw[i])
            sign: i64 = u >> 7
            exp_v: i64 = (u >> 4) & 7
            mant: i64 = u & 15
            shifted: i64 = ((mant * 8) + 132) << exp_v
            if shifted < 132:
                shifted = 132
            if shifted > 32768:
                shifted = 32768
            mag: i64 = shifted - 132
            u16v: i64 = mag
            if sign != 0:
                if mag > 0:
                    u16v = 65536 - mag
                else:
                    u16v = 0
            out_pcm_le[i, 0] = u8(u16v & 255)
            out_pcm_le[i, 1] = u8((u16v >> 8) & 255)
        return n

    return stdlib_g711_ulaw_decode


@lru_cache(maxsize=1)
def get_wsola_best_offset_f32() -> Any:
    @verified
    def stdlib_wsola_best_offset_f32(
        window: Slice[f32],
        tail: Slice[f32],
        search: i64,
        overlap: i64,
    ) -> i64:
        requires(len(window) >= 1)
        requires(len(window) <= 50000000)
        requires(len(tail) >= 1)
        requires(len(tail) <= 50000000)
        requires(search >= 1)
        requires(search <= 1000000)
        requires(overlap >= 1)
        requires(overlap <= len(tail))
        requires(search + overlap - 1 <= len(window))
        requires(finite(window))
        requires(finite(tail))
        ensures(result >= 0)
        ensures(result < search)
        n_win: i64 = len(window)
        best_idx: i64 = 0
        best_score: f64 = -1e300
        for d in range(0, search):
            dot: f64 = 0.0
            ew: f64 = 0.0
            for j in range(0, overlap):
                idx: i64 = d + j
                if idx < n_win:
                    wv: f64 = f64(window[idx])
                    tv: f64 = f64(tail[j])
                    dot = dot + wv * tv
                    ew = ew + wv * wv
            score: f64 = dot / (sqrt(ew) + 1e-12)
            if score > best_score:
                best_score = score
                best_idx = d
        return best_idx

    return stdlib_wsola_best_offset_f32


@lru_cache(maxsize=1)
def get_dtw_align_f32() -> Any:
    @verified
    def stdlib_dtw_align_f32(
        costs: Slice2D[f32],
        dp: MutSlice2D[f64],
        trace: MutSlice2D[u8],
        out_text: MutSlice[i64],
        out_time: MutSlice[i64],
    ) -> i64:
        requires(rows(costs) >= 1)
        requires(cols(costs) >= 1)
        requires(rows(costs) <= 16384)
        requires(cols(costs) <= 16384)
        requires(rows(dp) == rows(costs) + 1)
        requires(cols(dp) == cols(costs) + 1)
        requires(rows(trace) == rows(costs) + 1)
        requires(cols(trace) == cols(costs) + 1)
        requires(len(out_text) >= rows(costs) + cols(costs))
        requires(len(out_time) == len(out_text))
        requires(finite(costs))
        ensures(result >= 1)
        n: i64 = rows(costs)
        m: i64 = cols(costs)
        inf_v: f64 = 1e300
        for i in range(0, n + 1):
            dp[i, 0] = inf_v
            trace[i, 0] = u8(1)
        for j in range(0, m + 1):
            dp[0, j] = inf_v
            trace[0, j] = u8(2)
        dp[0, 0] = 0.0
        trace[0, 0] = u8(0)
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                c0: f64 = dp[i - 1, j - 1]
                c1: f64 = dp[i - 1, j]
                c2: f64 = dp[i, j - 1]
                best: f64 = c0
                tr: i64 = 0
                if c1 < best:
                    best = c1
                    tr = 1
                if c2 < best:
                    best = c2
                    tr = 2
                dp[i, j] = f64(costs[i - 1, j - 1]) + best
                trace[i, j] = u8(tr)
        ci: i64 = n
        cj: i64 = m
        k: i64 = 0
        max_k: i64 = len(out_text)
        max_steps: i64 = n + m
        for _step in range(0, max_steps):
            if ci <= 0 and cj <= 0:
                break
            if ci > 0 and cj > 0 and k < max_k:
                out_text[k] = ci - 1
                out_time[k] = cj - 1
                k = k + 1
            step: i64 = i64(trace[ci, cj])
            if step == 0 and ci > 0 and cj > 0:
                ci = ci - 1
                cj = cj - 1
            elif step == 1 and ci > 0:
                ci = ci - 1
            elif cj > 0:
                cj = cj - 1
            elif ci > 0:
                ci = ci - 1
        if k > max_k:
            k = max_k
        half: i64 = k // 2
        for p in range(0, half):
            q: i64 = k - 1 - p
            if q >= 0 and q < max_k:
                tt: i64 = out_text[p]
                out_text[p] = out_text[q]
                out_text[q] = tt
                tm: i64 = out_time[p]
                out_time[p] = out_time[q]
                out_time[q] = tm
        if k < 1:
            return 1
        return k

    return stdlib_dtw_align_f32


@lru_cache(maxsize=1)
def get_dtw_align_whisper_f32() -> Any:
    """Verified Whisper/Unsloth-exact 2D DTW (`f32` DP, strict `<` tie-break matching `whisper.timing.dtw_cpu`).

    Matches `_windows_without_scipy.py:179-193`:
      `step = 0` (diag) if `both < up and both < left`,
      `step = 1` (up)   if `up < both and up < left`,
      else `step = 2` (left).
    """

    @verified
    def stdlib_dtw_align_whisper_f32(
        costs: Slice2D[f32],
        dp: MutSlice2D[f32],
        trace: MutSlice2D[u8],
        out_text: MutSlice[i64],
        out_time: MutSlice[i64],
    ) -> i64:
        requires(rows(costs) >= 1)
        requires(cols(costs) >= 1)
        requires(rows(costs) <= 16384)
        requires(cols(costs) <= 16384)
        requires(rows(dp) == rows(costs) + 1)
        requires(cols(dp) == cols(costs) + 1)
        requires(rows(trace) == rows(costs) + 1)
        requires(cols(trace) == cols(costs) + 1)
        requires(len(out_text) >= rows(costs) + cols(costs))
        requires(len(out_time) == len(out_text))
        requires(finite(costs))
        ensures(result >= 1)
        n: i64 = rows(costs)
        m: i64 = cols(costs)
        inf_v: f32 = f32(3.4e38)
        for i in range(0, n + 1):
            dp[i, 0] = inf_v
            trace[i, 0] = u8(1)
        for j in range(0, m + 1):
            dp[0, j] = inf_v
            trace[0, j] = u8(2)
        dp[0, 0] = f32(0.0)
        trace[0, 0] = u8(0)
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                both: f32 = dp[i - 1, j - 1]
                up: f32 = dp[i - 1, j]
                left: f32 = dp[i, j - 1]
                best: f32 = left
                tr: i64 = 2
                if both < up and both < left:
                    best = both
                    tr = 0
                elif up < both and up < left:
                    best = up
                    tr = 1
                dp[i, j] = costs[i - 1, j - 1] + best
                trace[i, j] = u8(tr)
        ci: i64 = n
        cj: i64 = m
        k: i64 = 0
        max_k: i64 = len(out_text)
        max_steps: i64 = n + m
        for _step in range(0, max_steps):
            if ci <= 0 and cj <= 0:
                break
            if ci > 0 and cj > 0 and k < max_k:
                out_text[k] = ci - 1
                out_time[k] = cj - 1
                k = k + 1
            step: i64 = i64(trace[ci, cj])
            if step == 0 and ci > 0 and cj > 0:
                ci = ci - 1
                cj = cj - 1
            elif step == 1 and ci > 0:
                ci = ci - 1
            elif cj > 0:
                cj = cj - 1
            elif ci > 0:
                ci = ci - 1
        if k > max_k:
            k = max_k
        half: i64 = k // 2
        for p in range(0, half):
            q: i64 = k - 1 - p
            if q >= 0 and q < max_k:
                tt: i64 = out_text[p]
                out_text[p] = out_text[q]
                out_text[q] = tt
                tm: i64 = out_time[p]
                out_time[p] = out_time[q]
                out_time[q] = tm
        if k < 1:
            return 1
        return k

    return stdlib_dtw_align_whisper_f32


@lru_cache(maxsize=1)
def get_hysteresis_segments_f32() -> Any:
    @verified
    def stdlib_hysteresis_segments_f32(
        probs: Slice2D[f32],
        onset: f32,
        offset: f32,
        out_spk: MutSlice[i32],
        out_start: MutSlice[i32],
        out_end: MutSlice[i32],
    ) -> i64:
        requires(rows(probs) >= 1)
        requires(cols(probs) >= 1)
        requires(rows(probs) <= 1024)
        requires(cols(probs) <= 5000000)
        requires(len(out_spk) >= 1)
        requires(len(out_start) == len(out_spk))
        requires(len(out_end) == len(out_spk))
        requires(finite(probs))
        requires(finite(onset))
        requires(finite(offset))
        ensures(result >= 0)
        n_spk: i64 = rows(probs)
        n_frames: i64 = cols(probs)
        cap: i64 = len(out_spk)
        cnt: i64 = 0
        for s in range(0, n_spk):
            active: i64 = 0
            seg_start: i64 = 0
            for t in range(0, n_frames):
                p: f32 = probs[s, t]
                if active == 0:
                    if p >= onset:
                        active = 1
                        seg_start = t
                else:
                    if p < offset:
                        if cnt < cap:
                            out_spk[cnt] = i32(s)
                            out_start[cnt] = i32(seg_start)
                            out_end[cnt] = i32(t)
                            cnt += 1
                        active = 0
            if active != 0:
                if cnt < cap:
                    out_spk[cnt] = i32(s)
                    out_start[cnt] = i32(seg_start)
                    out_end[cnt] = i32(n_frames)
                    cnt += 1
        return cnt

    return stdlib_hysteresis_segments_f32


@lru_cache(maxsize=1)
def get_rms_window_min_split_f32() -> Any:
    @verified
    def stdlib_rms_window_min_split_f32(samples: Slice[f32], window_size: i64) -> i64:
        requires(len(samples) >= 1)
        requires(len(samples) <= 50000000)
        requires(window_size >= 1)
        requires(window_size <= len(samples))
        requires(finite(samples))
        ensures(result >= 0)
        n: i64 = len(samples)
        acc: f64 = 0.0
        for i in range(0, window_size):
            v: f64 = f64(samples[i])
            acc = acc + v * v
        best_sq: f64 = acc
        best_idx: i64 = 0
        for i in range(window_size, n):
            v_in: f64 = f64(samples[i])
            v_out: f64 = f64(samples[i - window_size])
            acc = acc + v_in * v_in - v_out * v_out
            if acc < 0.0:
                acc = 0.0
            if acc < best_sq:
                best_sq = acc
                best_idx = i - window_size + 1
        return best_idx

    return stdlib_rms_window_min_split_f32


# ---------------------------------------------------------------------------
# Python wrappers (NumPy + pure-Python fallback)
# ---------------------------------------------------------------------------


def pcm_clamp_f32(samples: Any, gain: float = 1.0, limit: float = 1.0) -> Any:
    """Scale finite `f32` audio samples by `gain` and clamp into `[-limit, limit]`."""
    g = _check_finite_f32(gain, "gain")
    lim = _check_finite_f32(limit, "limit", nonneg=True)
    if np is not None:
        sa = _as_contig_1d_f32(samples)
        if sa.size == 0:
            return np.empty(0, dtype=np.float32)
        out = np.empty(sa.size, dtype=np.float32)
        get_pcm_clamp_f32()(sa, g, lim, out)
        return out

    sa_py = array("f", (float(v) for v in samples))
    if len(sa_py) == 0:
        return []
    out_py = array("f", [0.0]) * len(sa_py)
    get_pcm_clamp_f32()(sa_py, g, lim, out_py)
    return list(out_py)


def preemphasis_f32(samples: Any, coeff: float = 0.97) -> Any:
    """Apply first-order pre-emphasis FIR filter (`y[0]=x[0]`, `y[i]=x[i]-coeff*x[i-1]`)."""
    c = _check_finite_f32(coeff, "coeff")
    if np is not None:
        sa = _as_contig_1d_f32(samples)
        if sa.size == 0:
            return np.empty(0, dtype=np.float32)
        out = np.empty(sa.size, dtype=np.float32)
        get_preemphasis_f32()(sa, c, out)
        return out

    sa_py = array("f", (float(v) for v in samples))
    if len(sa_py) == 0:
        return []
    out_py = array("f", [0.0]) * len(sa_py)
    get_preemphasis_f32()(sa_py, c, out_py)
    return list(out_py)


def rms_energy_f32(samples: Any) -> float:
    """Compute RMS energy of finite `f32` audio samples using an `f64` accumulator."""
    if np is not None:
        sa = _as_contig_1d_f32(samples)
        if sa.size == 0:
            return 0.0
        sumsq = float(get_rms_sumsq_f32()(sa))
        return math.sqrt(sumsq / float(sa.size))

    sa_py = array("f", (float(v) for v in samples))
    if len(sa_py) == 0:
        return 0.0
    sumsq = float(get_rms_sumsq_f32()(sa_py))
    return math.sqrt(sumsq / float(len(sa_py)))


def silence_trim_bounds_f32(samples: Any, threshold: float) -> PyTuple[int, int]:
    """Return `(start, end)` sample indices enclosing values with `|x[i]| >= threshold`."""
    thr = _check_finite_f32(threshold, "threshold", nonneg=True)
    if np is not None:
        sa = _as_contig_1d_f32(samples)
        if sa.size == 0:
            return 0, 0
        out_bounds = np.empty(2, dtype=np.int64)
        get_silence_trim_bounds_f32()(sa, thr, out_bounds)
        return int(out_bounds[0]), int(out_bounds[1])

    sa_py = array("f", (float(v) for v in samples))
    if len(sa_py) == 0:
        return 0, 0
    out_bounds_py = array("q", [0, 0])
    get_silence_trim_bounds_f32()(sa_py, thr, out_bounds_py)
    return int(out_bounds_py[0]), int(out_bounds_py[1])


def polyphase_resample_f32(
    samples: Any,
    phase_kernels: Any,
    up: int,
    down: int,
    out_len: Optional[int] = None,
) -> Any:
    """Zero-allocation `prange` polyphase FIR resampler (`phase_kernels` shaped `(up, K)`).

    For each output sample `o in [0, out_len)`, computes `pos = o * down`,
    `base = pos // up`, `phase = pos % up`, `half = (K - 1) // 2`, and
    `out[o] = sum_{k=0}^{K-1} samples[base - half + k] * phase_kernels[phase, k]`
    with zero-padding outside `[0, len(samples))`.
    """
    up_i = int(up)
    down_i = int(down)
    if up_i < 1 or up_i > 4096:
        raise ValueError(f"up must be in [1, 4096], got {up_i}")
    if down_i < 1 or down_i > 4096:
        raise ValueError(f"down must be in [1, 4096], got {down_i}")
    if np is None:
        raise ImportError("polyphase_resample_f32 requires numpy for 2D phase_kernels")
    sa = _as_contig_1d_f32(samples)
    pk = np.ascontiguousarray(phase_kernels, dtype=np.float32)
    if pk.ndim != 2 or pk.shape[0] != up_i or pk.shape[1] < 1:
        raise ValueError(f"phase_kernels must have shape ({up_i}, K>=1), got {pk.shape}")
    if out_len is None:
        n_out = (sa.size * up_i + down_i - 1) // down_i if sa.size > 0 else 0
    else:
        n_out = int(out_len)
        if n_out < 0:
            raise ValueError(f"out_len must be >= 0, got {n_out}")
    if sa.size == 0 or n_out == 0:
        return np.empty(0, dtype=np.float32)
    out = np.empty(n_out, dtype=np.float32)
    get_polyphase_resample_f32()(sa, pk, up_i, down_i, out)
    return out


def resample_linear_f32(samples: Any, out_len: int) -> Any:
    """O(1)-per-sample `prange` linear resampler matching `np.interp(linspace(0, N-1, out_len), ...)`."""
    n_out = int(out_len)
    if n_out < 0:
        raise ValueError(f"out_len must be >= 0, got {n_out}")
    if np is not None:
        sa = _as_contig_1d_f32(samples)
        if sa.size == 0 or n_out == 0:
            return np.empty(0, dtype=np.float32)
        out = np.empty(n_out, dtype=np.float32)
        get_resample_linear_f32()(sa, out)
        return out

    sa_py = array("f", (float(v) for v in samples))
    if len(sa_py) == 0 or n_out == 0:
        return []
    out_py = array("f", [0.0]) * n_out
    get_resample_linear_f32()(sa_py, out_py)
    return list(out_py)


@lru_cache(maxsize=1)
def get_planar_interleave_pcm16_le_u8() -> Any:
    """Verified `prange` planar `[C, N]` float32 interleave + optional peak-norm + LE PCM16 encode.

    Uses exact `int32_shift` rounding: clamp `[-1, 1 - 2^-24]`, scale `* 2^31`, round half-to-even
    (`rint`), arithmetic shift `>> 16`, write interleaved LE bytes into `out[i, c * 2 .. c * 2 + 1]`.
    """

    @verified
    def stdlib_planar_interleave_pcm16_le_u8(
        planar: Slice2D[f32],
        gain: f32,
        out: MutSlice2D[u8],
    ) -> i64:
        requires(rows(planar) >= 1)
        requires(rows(planar) <= 32)
        requires(cols(planar) >= 1)
        requires(cols(planar) <= 50000000)
        requires(rows(out) == cols(planar))
        requires(cols(out) == rows(planar) * 2)
        requires(finite(planar))
        requires(finite(gain))
        ensures(result >= 1)
        n_ch: i64 = rows(planar)
        n_samp: i64 = cols(planar)
        lo_c: f32 = f32(-1.0)
        hi_c: f32 = f32(0.9999999403953552)  # 1.0 - 2^-24
        scale31: f64 = 2147483648.0
        for i in prange(0, n_samp):
            for c in range(0, n_ch):
                v: f32 = planar[c, i] * gain
                if v < lo_c:
                    v = lo_c
                if v > hi_c:
                    v = hi_c
                s: f64 = f64(v) * scale31
                q32: i64 = 0
                if s >= 2147483647.0:
                    q32 = 2147483647
                elif s <= -2147483648.0:
                    q32 = -2147483648
                elif s >= 0.0:
                    q32 = i64(s)
                    if q32 < 0:
                        q32 = 0
                    if q32 > 2147483647:
                        q32 = 2147483647
                    rem: f64 = s - f64(q32)
                    if rem > 0.5 or (rem == 0.5 and (q32 & 1) != 0):
                        q32 = q32 + 1
                    if q32 > 2147483647:
                        q32 = 2147483647
                else:
                    ns: f64 = -s
                    qn: i64 = i64(ns)
                    if qn < 0:
                        qn = 0
                    if qn > 2147483648:
                        qn = 2147483648
                    remn: f64 = ns - f64(qn)
                    if remn > 0.5 or (remn == 0.5 and (qn & 1) != 0):
                        qn = qn + 1
                    if qn > 2147483648:
                        qn = 2147483648
                    q32 = -qn
                q16: i64 = 0
                if q32 >= 0:
                    q16 = q32 >> 16
                else:
                    q16 = -((-q32 + 65535) >> 16)
                if q16 < -32768:
                    q16 = -32768
                if q16 > 32767:
                    q16 = 32767
                u16_v: i64 = q16
                if u16_v < 0:
                    u16_v = u16_v + 65536
                ob: i64 = c * 2
                if ob >= 0 and ob + 1 < cols(out):
                    out[i, ob] = u8(u16_v & 255)
                    out[i, ob + 1] = u8((u16_v >> 8) & 255)
        return n_samp * n_ch

    return stdlib_planar_interleave_pcm16_le_u8


def planar_interleave_pcm16_bytes(
    planar_audio: Any,
    peak_normalize_target: Optional[float] = None,
) -> bytes:
    """Fuse optional peak normalization + planar `[C, N]` interleaving + LE PCM16 encoding."""
    if np is None:
        raise ImportError("planar_interleave_pcm16_bytes requires numpy")
    arr = np.ascontiguousarray(planar_audio, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D planar audio [C, N], got shape {arr.shape}")
    n_ch, n_samp = int(arr.shape[0]), int(arr.shape[1])
    if n_ch > 32:
        raise ValueError(f"planar_interleave_pcm16_bytes supports at most 32 channels, got {n_ch}")
    if n_ch == 0 or n_samp == 0:
        return b""
    gain = 1.0
    if peak_normalize_target is not None:
        tgt = float(peak_normalize_target)
        if not math.isfinite(tgt) or tgt <= 0.0:
            raise ValueError(f"peak_normalize_target must be finite and > 0, got {tgt}")
        peak = float(np.max(np.abs(arr)))
        if not math.isfinite(peak):
            raise ValueError("planar_audio must contain only finite float32 values")
        if peak > 0.0:
            gain = tgt / peak
            if not math.isfinite(float(np.float32(gain))):
                raise ValueError(f"computed peak normalization gain={gain!r} overflows float32")
    out = np.empty((n_samp, n_ch * 2), dtype=np.uint8)
    get_planar_interleave_pcm16_le_u8()(arr, float(np.float32(gain)), out)
    return out.tobytes()


def float32_to_pcm16_bytes(samples: Any, *, mode: str = "int32_shift") -> bytes:
    """Fused single-pass `f32 -> LE PCM16 bytes` supporting explicit rounding/scale contracts:
    - `"int32_shift"` (default): clamp `[-1, 1]`, `* 2^31`, `rint`, `>> 16` (`vllm-omni` `utils/audio.py`)
    - `"scale_32768_rint"`: `* 32768`, `rint`, clamp `[-32768, 32767]` (`protocol/realtime/audio.py`)
    - `"scale_32767_rint"`: clamp `[-1, 1]`, `* 32767`, `rint` (`live/audio.py`)
    - `"scale_32767_trunc"`: clamp `[-1, 1]`, `* 32767`, truncate (`realtime/connection.py`)
    """
    mode_map = {
        "int32_shift": 0,
        "scale_32768_rint": 1,
        "scale_32767_rint": 2,
        "scale_32767_trunc": 3,
    }
    if mode not in mode_map:
        raise ValueError(f"Unsupported PCM16 mode {mode!r}; expected one of {sorted(mode_map)}")
    mode_id = mode_map[mode]
    if np is not None:
        sa = _as_contig_1d_f32(samples)
        if sa.size == 0:
            return b""
        out = np.empty((sa.size, 2), dtype=np.uint8)
        if mode_id == 0:
            get_f32_to_pcm16_le_u8()(sa, out)
        else:
            get_f32_to_pcm16_mode_le_u8()(sa, out, mode_id)
        return out.tobytes()

    sa_py = array("f", (float(v) for v in samples))
    if len(sa_py) == 0:
        return b""
    out_b = bytearray(len(sa_py) * 2)
    for i, x in enumerate(sa_py):
        if not math.isfinite(x):
            raise ValueError("samples must be finite")
        if mode_id == 0:
            v = -1.0 if x < -1.0 else (1.0 if x > 1.0 else float(x))
            s = v * 2147483648.0
            q32 = 2147483647 if s >= 2147483647.0 else (-2147483648 if s <= -2147483648.0 else int(round(s)))
            q32 = max(-2147483648, min(2147483647, q32))
            q16 = q32 >> 16
        elif mode_id == 1:
            s = float(x) * 32768.0
            q16 = 32767 if s >= 32767.0 else (-32768 if s <= -32768.0 else int(round(s)))
        elif mode_id == 2:
            v = -1.0 if x < -1.0 else (1.0 if x > 1.0 else float(x))
            q16 = int(round(v * 32767.0))
        else:
            v = -1.0 if x < -1.0 else (1.0 if x > 1.0 else float(x))
            q16 = int(v * 32767.0)
        struct.pack_into("<h", out_b, 2 * i, q16)
    return bytes(out_b)


def g711_ulaw_encode(pcm16_bytes: Any, *, mode: str = "itu") -> bytes:
    """Zero-allocation G.711 u-law encoder (`2*N` LE PCM16 bytes -> `N` u-law bytes).

    Modes:
      - `"itu"` (default): strict 16-bit ITU-T G.711 (`clip ±32635`, `+0x84`).
      - `"audioop"`: exact CPython `audioop.lin2ulaw` / `vllm-omni` contract
        (14-bit arithmetic `pcm >> 2`, `+0x21`, 65,536/65,536 bit-exact).
    """
    if mode not in ("itu", "audioop"):
        raise ValueError(f"Unsupported G.711 u-law mode {mode!r}; expected 'itu' or 'audioop'")
    if np is not None:
        buf = _as_contig_1d_u8(pcm16_bytes)
        if buf.size == 0:
            return b""
        if (buf.size & 1) != 0:
            raise ValueError(f"pcm16_bytes length must be even, got {buf.size}")
        n = buf.size // 2
        pcm_le = buf.reshape(n, 2)
        out = np.empty(n, dtype=np.uint8)
        if mode == "audioop":
            get_g711_ulaw_encode_audioop()(pcm_le, out)
        else:
            get_g711_ulaw_encode()(pcm_le, out)
        return out.tobytes()

    raw = bytes(pcm16_bytes)
    if len(raw) == 0:
        return b""
    if (len(raw) & 1) != 0:
        raise ValueError(f"pcm16_bytes length must be even, got {len(raw)}")
    n = len(raw) // 2
    out_b = bytearray(n)
    if mode == "audioop":
        for i in range(n):
            pcm = struct.unpack_from("<h", raw, 2 * i)[0] >> 2
            sign = 0x80 if pcm < 0 else 0
            mag = (-pcm if pcm < 0 else pcm) + 0x21
            if mag > 8191:
                out_b[i] = 0x00 if pcm < 0 else 0x80
            else:
                exp_v = 0
                for e in range(7):
                    if mag > (1 << (6 + e)) - 1:
                        exp_v = e + 1
                mant = (mag >> (exp_v + 1)) & 0x0F
                out_b[i] = (sign | (exp_v << 4) | mant) ^ 0xFF
        return bytes(out_b)
    for i in range(n):
        pcm = struct.unpack_from("<h", raw, 2 * i)[0]
        sign = 0x80 if pcm < 0 else 0
        mag = min(-pcm if pcm < 0 else pcm, 32635) + 132
        exp_v = 0
        t = mag
        if t >= 2048:
            exp_v += 4
            t >>= 4
        if t >= 512:
            exp_v += 2
            t >>= 2
        if t >= 256:
            exp_v += 1
        mant = (mag >> (exp_v + 3)) & 0x0F
        out_b[i] = (sign | (exp_v << 4) | mant) ^ 0xFF
    return bytes(out_b)


def g711_alaw_encode(pcm16_bytes: Any) -> bytes:
    """Zero-allocation ITU-T / CPython `audioop.lin2alaw` G.711 A-law encoder (65,536/65,536 bit-exact)."""
    if np is not None:
        buf = _as_contig_1d_u8(pcm16_bytes)
        if buf.size == 0:
            return b""
        if (buf.size & 1) != 0:
            raise ValueError(f"pcm16_bytes length must be even, got {buf.size}")
        n = buf.size // 2
        pcm_le = buf.reshape(n, 2)
        out = np.empty(n, dtype=np.uint8)
        get_g711_alaw_encode()(pcm_le, out)
        return out.tobytes()

    raw = bytes(pcm16_bytes)
    if len(raw) == 0:
        return b""
    if (len(raw) & 1) != 0:
        raise ValueError(f"pcm16_bytes length must be even, got {len(raw)}")
    n = len(raw) // 2
    out_b = bytearray(n)
    for i in range(n):
        pcm = struct.unpack_from("<h", raw, 2 * i)[0]
        sign = 0x80 if pcm >= 0 else 0x00
        mag = (-pcm - 1) if pcm < 0 else pcm
        exp_v = 0
        for e in range(1, 8):
            if mag >= (1 << (e + 7)):
                exp_v = e
        mant = ((mag >> 4) & 0x0F) if exp_v == 0 else ((mag >> (exp_v + 3)) & 0x0F)
        out_b[i] = (sign | (exp_v << 4) | mant) ^ 0x55
    return bytes(out_b)


def g711_alaw_decode(alaw_bytes: Any) -> bytes:
    """Zero-allocation ITU-T / CPython `audioop.alaw2lin` G.711 A-law decoder (256/256 bit-exact)."""
    if np is not None:
        buf = _as_contig_1d_u8(alaw_bytes)
        if buf.size == 0:
            return b""
        out = np.empty((buf.size, 2), dtype=np.uint8)
        get_g711_alaw_decode()(buf, out)
        return out.tobytes()

    raw = bytes(alaw_bytes)
    if len(raw) == 0:
        return b""
    out_b = bytearray(len(raw) * 2)
    for i, bv in enumerate(raw):
        d = bv ^ 0x55
        sign = d & 0x80
        exp_v = (d >> 4) & 0x07
        mant = d & 0x0F
        sample = ((mant << 4) + 8) if exp_v == 0 else (((mant << 4) + 0x108) << (exp_v - 1))
        pcm = sample if sign else -sample
        struct.pack_into("<h", out_b, 2 * i, pcm)
    return bytes(out_b)


def g711_ulaw_decode(ulaw_bytes: Any) -> bytes:
    """Zero-allocation ITU-T G.711 u-law decoder (`N` u-law bytes -> `2*N` LE PCM16 bytes)."""
    if np is not None:
        buf = _as_contig_1d_u8(ulaw_bytes)
        if buf.size == 0:
            return b""
        out = np.empty((buf.size, 2), dtype=np.uint8)
        get_g711_ulaw_decode()(buf, out)
        return out.tobytes()

    raw = bytes(ulaw_bytes)
    if len(raw) == 0:
        return b""
    out_b = bytearray(len(raw) * 2)
    for i, bv in enumerate(raw):
        u = bv ^ 0xFF
        sign = u & 0x80
        exp_v = (u >> 4) & 0x07
        mant = u & 0x0F
        mag = (((mant << 3) + 132) << exp_v) - 132
        pcm = -mag if sign else mag
        struct.pack_into("<h", out_b, 2 * i, pcm)
    return bytes(out_b)


def wsola_best_offset_f32(window: Any, tail: Any, search: int, overlap: int) -> int:
    """Find best offset `d in [0, search)` maximizing `f64`-accumulated NCC against `tail[:overlap]`."""
    s_i = int(search)
    ov_i = int(overlap)
    if s_i < 1:
        raise ValueError(f"search must be >= 1, got {s_i}")
    if ov_i < 1:
        raise ValueError(f"overlap must be >= 1, got {ov_i}")
    if np is not None:
        wa = _as_contig_1d_f32(window)
        ta = _as_contig_1d_f32(tail)
        if ta.size < ov_i:
            raise ValueError(f"len(tail)={ta.size} < overlap={ov_i}")
        if wa.size < s_i + ov_i - 1:
            raise ValueError(f"len(window)={wa.size} < search + overlap - 1 = {s_i + ov_i - 1}")
        return int(get_wsola_best_offset_f32()(wa, ta, s_i, ov_i))

    wa_py = array("f", (float(v) for v in window))
    ta_py = array("f", (float(v) for v in tail))
    if len(ta_py) < ov_i:
        raise ValueError(f"len(tail)={len(ta_py)} < overlap={ov_i}")
    if len(wa_py) < s_i + ov_i - 1:
        raise ValueError(f"len(window)={len(wa_py)} < search + overlap - 1 = {s_i + ov_i - 1}")
    return int(get_wsola_best_offset_f32()(wa_py, ta_py, s_i, ov_i))


def dtw_trace_whisper_f32(costs: Any) -> Any:
    """Whisper/Unsloth-exact 2D DTW returning the `(rows+1, cols+1)` `uint8` trace matrix (`0=diag, 1=up, 2=left`)."""
    if np is None:
        raise ImportError("dtw_trace_whisper_f32 requires numpy for 2D cost matrix")
    ca = np.ascontiguousarray(costs, dtype=np.float32)
    if ca.ndim != 2:
        raise ValueError(f"dtw_trace_whisper_f32 expects a 2D array, got shape {ca.shape}")
    n, m = ca.shape
    if n == 0 or m == 0:
        return np.zeros((n + 1, m + 1), dtype=np.uint8)
    dp = np.empty((n + 1, m + 1), dtype=np.float32)
    trace = np.empty((n + 1, m + 1), dtype=np.uint8)
    out_text = np.empty(n + m, dtype=np.int64)
    out_time = np.empty(n + m, dtype=np.int64)
    get_dtw_align_whisper_f32()(ca, dp, trace, out_text, out_time)
    return trace


def dtw_align_f32(costs: Any, *, tie_mode: str = "standard") -> PyTuple[Any, Any]:
    """No-GIL verified 2D DTW DP + backtrace returning `(text_indices, time_indices)`.

    `tie_mode="standard"` (default): `f64` DP, diagonal wins ties.
    `tie_mode="whisper"`: `f32` DP, strict `<` tie-break (`both==up<left -> left`), matching
    `whisper.timing.dtw_cpu` and Unsloth `_windows_without_scipy._dtw_cpu`.
    """
    if tie_mode not in ("standard", "whisper"):
        raise ValueError(f"tie_mode must be 'standard' or 'whisper', got {tie_mode!r}")
    if np is None:
        raise ImportError("dtw_align_f32 requires numpy for 2D cost matrix")
    ca = np.ascontiguousarray(costs, dtype=np.float32)
    if ca.ndim != 2:
        raise ValueError(f"dtw_align_f32 expects a 2D array, got shape {ca.shape}")
    n, m = ca.shape
    if n == 0 or m == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    trace = np.empty((n + 1, m + 1), dtype=np.uint8)
    out_text = np.empty(n + m, dtype=np.int64)
    out_time = np.empty(n + m, dtype=np.int64)
    if tie_mode == "whisper":
        dp = np.empty((n + 1, m + 1), dtype=np.float32)
        k = int(get_dtw_align_whisper_f32()(ca, dp, trace, out_text, out_time))
    else:
        dp = np.empty((n + 1, m + 1), dtype=np.float64)
        k = int(get_dtw_align_f32()(ca, dp, trace, out_text, out_time))
    return out_text[:k].copy(), out_time[:k].copy()


def hysteresis_segments_f32(
    probs_2d: Any,
    onset: float = 0.5,
    offset: float = 0.5,
) -> PyTuple[Any, Any, Any]:
    """Single-pass multi-speaker hysteresis segment extractor over `(num_speakers, num_frames)`.

    Returns `(speaker_ids, starts, ends)` as 1D `int32` arrays of active half-open segments `[start, end)`.
    """
    on_f = _check_finite_f32(onset, "onset")
    off_f = _check_finite_f32(offset, "offset")
    if on_f < off_f:
        raise ValueError(f"onset ({on_f}) must be >= offset ({off_f})")
    if np is None:
        raise ImportError("hysteresis_segments_f32 requires numpy for 2D probability matrix")
    pa = np.ascontiguousarray(probs_2d, dtype=np.float32)
    if pa.ndim != 2:
        raise ValueError(f"hysteresis_segments_f32 expects a 2D array, got shape {pa.shape}")
    n_spk, n_frames = pa.shape
    if n_spk == 0 or n_frames == 0:
        empty = np.empty(0, dtype=np.int32)
        return empty, empty.copy(), empty.copy()
    max_segs = max(1, n_spk * ((n_frames + 1) // 2))
    out_spk = np.empty(max_segs, dtype=np.int32)
    out_start = np.empty(max_segs, dtype=np.int32)
    out_end = np.empty(max_segs, dtype=np.int32)
    cnt = int(get_hysteresis_segments_f32()(pa, on_f, off_f, out_spk, out_start, out_end))
    return out_spk[:cnt].copy(), out_start[:cnt].copy(), out_end[:cnt].copy()


def rms_window_min_split_f32(samples: Any, window_size: int) -> int:
    """Return start index `i in [0, len(samples) - window_size]` minimizing windowed RMS energy."""
    w_i = int(window_size)
    if w_i < 1:
        raise ValueError(f"window_size must be >= 1, got {w_i}")
    if np is not None:
        sa = _as_contig_1d_f32(samples)
        if sa.size < w_i:
            raise ValueError(f"len(samples)={sa.size} < window_size={w_i}")
        return int(get_rms_window_min_split_f32()(sa, w_i))

    sa_py = array("f", (float(v) for v in samples))
    if len(sa_py) < w_i:
        raise ValueError(f"len(samples)={len(sa_py)} < window_size={w_i}")
    return int(get_rms_window_min_split_f32()(sa_py, w_i))


# ---------------------------------------------------------------------------
# Audio DSP v3: Formally Verified Batched FFT / rfft / irfft / STFT / iSTFT / Log-Mel
# ---------------------------------------------------------------------------


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def _is_pow2(n: int) -> bool:
    return n >= 1 and (n & (n - 1)) == 0


def _py_fft_f64(re_in: list[float], im_in: list[float]) -> PyTuple[list[float], list[float]]:
    """Pure-Python f64 radix-2 forward FFT for one-time `@lru_cache` Bluestein table precomputation."""
    n = len(re_in)
    log2_n = n.bit_length() - 1
    re = [0.0] * n
    im = [0.0] * n
    for i in range(n):
        r = 0
        x = i
        for _ in range(log2_n):
            r = (r << 1) | (x & 1)
            x >>= 1
        re[r] = re_in[i]
        im[r] = im_in[i]
    half = 1
    while half < n:
        step = half << 1
        ang_step = -math.pi / float(half)
        for base in range(0, n, step):
            for j in range(half):
                ang = ang_step * float(j)
                c = math.cos(ang)
                s = math.sin(ang)
                i1 = base + j
                i2 = i1 + half
                br = re[i2]
                bi = im[i2]
                vr = br * c - bi * s
                vi = br * s + bi * c
                re[i2] = re[i1] - vr
                im[i2] = im[i1] - vi
                re[i1] = re[i1] + vr
                im[i1] = im[i1] + vi
        half = step
    return re, im


@lru_cache(maxsize=64)
def _fft_stage_twiddles_f32(n: int) -> PyTuple[Any, Any]:
    """Return stage-packed contiguous `(cos_tw, sin_tw)` of length `n` for radix-2 FFT & rfft unpack.

    For stage `half = 1 << s` (`1 <= half <= n // 2`), entry `[half + j]` holds
    `cos(pi * j / half)` and `sin(pi * j / half)` for `0 <= j < half`.
    For an `N = 2*H` real FFT, indices `1..H-1` hold all `H`-point FFT twiddles and
    indices `H..2*H-1` hold all unpack/pack twiddles `cos(2*pi*k/N), sin(2*pi*k/N)`.
    """
    cos_list = [0.0] * n
    sin_list = [0.0] * n
    cos_list[0] = 1.0
    sin_list[0] = 0.0
    half = 1
    while half < n:
        inv_half = math.pi / float(half)
        for j in range(half):
            ang = inv_half * float(j)
            cos_list[half + j] = math.cos(ang)
            sin_list[half + j] = math.sin(ang)
        half <<= 1
    if np is not None:
        return np.array(cos_list, dtype=np.float32), np.array(sin_list, dtype=np.float32)
    return array("f", cos_list), array("f", sin_list)


@lru_cache(maxsize=64)
def _bluestein_tables_f32(n: int, inverse: bool = False) -> PyTuple[Any, ...]:
    """Return cached Bluestein Chirp-Z tables for non-power-of-2 length `n`.

    For even `n = 2*H` (e.g., Whisper `400`, AudioMixin `768`), packs into a half-size
    length-`H` complex Bluestein transform with `M = next_pow2(2*H - 1)` (2x faster:
    `400 -> M=512`, `768 -> M=1024`). For odd `n`, uses length-`n` with `M = next_pow2(2*n - 1)`.

    Returns `(is_even, core_len, m_len, log2_m, chirp_re, chirp_im, b_fft_re, b_fft_im, cos_tw, sin_tw, unpack_cos, unpack_sin)`.
    """
    is_even = 1 if (n & 1) == 0 else 0
    core_len = n // 2 if is_even else n
    m_len = max(16, _next_pow2(2 * core_len - 1))
    log2_m = m_len.bit_length() - 1

    # Exact modular j^2 mod (2 * core_len) eliminates catastrophic range-reduction loss
    two_l = 2 * core_len
    chirp_re = [0.0] * core_len
    chirp_im = [0.0] * core_len
    for j in range(core_len):
        sq_mod = (j * j) % two_l
        ang = (math.pi * float(sq_mod)) / float(core_len)
        chirp_re[j] = math.cos(ang)
        chirp_im[j] = -math.sin(ang)

    b_re = [0.0] * m_len
    b_im = [0.0] * m_len
    b_re[0] = 1.0
    b_im[0] = 0.0
    for j in range(1, core_len):
        cr = chirp_re[j]
        ci = -chirp_im[j]  # conj(w[j]) = e^{+i pi j^2 / core_len}
        b_re[j] = cr
        b_im[j] = ci
        b_re[m_len - j] = cr
        b_im[m_len - j] = ci

    bf_re, bf_im = _py_fft_f64(b_re, b_im)
    # Bake 1/M (and 1/core_len for inverse) directly into B_fft to save a full pass
    scale = 1.0 / (float(m_len) * (float(core_len) if inverse else 1.0))
    bf_re = [v * scale for v in bf_re]
    bf_im = [v * scale for v in bf_im]

    n_bins = n // 2 + 1
    up_cos = [math.cos(2.0 * math.pi * float(k) / float(n)) for k in range(n_bins)]
    up_sin = [math.sin(2.0 * math.pi * float(k) / float(n)) for k in range(n_bins)]

    cos_tw, sin_tw = _fft_stage_twiddles_f32(m_len)
    if np is not None:
        return (
            is_even,
            core_len,
            m_len,
            log2_m,
            np.array(chirp_re, dtype=np.float32),
            np.array(chirp_im, dtype=np.float32),
            np.array(bf_re, dtype=np.float32),
            np.array(bf_im, dtype=np.float32),
            cos_tw,
            sin_tw,
            np.array(up_cos, dtype=np.float32),
            np.array(up_sin, dtype=np.float32),
        )
    return (
        is_even,
        core_len,
        m_len,
        log2_m,
        array("f", chirp_re),
        array("f", chirp_im),
        array("f", bf_re),
        array("f", bf_im),
        cos_tw,
        sin_tw,
        array("f", up_cos),
        array("f", up_sin),
    )


@lru_cache(maxsize=64)
def _default_hann_window_f32(n_fft: int) -> Any:
    """Cached periodic Hann window (`0.5 - 0.5 * cos(2*pi*k/n_fft)`, matches Whisper/PyTorch/librosa)."""
    vals = [0.5 - 0.5 * math.cos(2.0 * math.pi * float(k) / float(n_fft)) for k in range(n_fft)]
    if np is not None:
        return np.array(vals, dtype=np.float32)
    return array("f", vals)


@lru_cache(maxsize=1)
def get_fft_radix2_f32() -> Any:
    @verified
    def stdlib_fft_radix2_f32(
        re: Slice2D[f32],
        im: Slice2D[f32],
        cos_tw: Slice[f32],
        sin_tw: Slice[f32],
        log2_n: i64,
        out_re: MutSlice2D[f32],
        out_im: MutSlice2D[f32],
    ) -> i64:
        requires(rows(re) >= 1)
        requires(rows(re) <= 1000000)
        requires(cols(re) >= 16)
        requires(cols(re) <= 4096)
        requires(rows(im) == rows(re))
        requires(cols(im) == cols(re))
        requires(rows(out_re) == rows(re))
        requires(cols(out_re) == cols(re))
        requires(rows(out_im) == rows(re))
        requires(cols(out_im) == cols(re))
        requires(len(cos_tw) == cols(re))
        requires(len(sin_tw) == cols(re))
        requires(log2_n >= 4)
        requires(log2_n <= 12)
        requires(finite(re))
        requires(finite(im))
        requires(finite(cos_tw))
        requires(finite(sin_tw))
        ensures(result >= 1)
        batch: i64 = rows(re)
        n: i64 = cols(re)
        brev: LocalArray[i32, 4096] = local_array(i32, 4096)
        shift: i64 = 12 - log2_n
        for k in range(0, n):
            r: i64 = bitrev(k, 12) >> shift
            if r < 0:
                r = 0
            if r >= n:
                r = n - 1
            brev[k] = i32(r)
        n_quads: i64 = n >> 2
        for b in prange(0, batch):
            # Fused bit-reversed load + Radix-4 Stage 0 & Stage 1 (zero multiplies)
            for q in range(0, n_quads):
                base0: i64 = q * 4
                if base0 + 3 < n:
                    k0: i64 = i64(brev[base0])
                    k1: i64 = i64(brev[base0 + 1])
                    k2: i64 = i64(brev[base0 + 2])
                    k3: i64 = i64(brev[base0 + 3])
                    if k0 < 0 or k0 >= n:
                        k0 = 0
                    if k1 < 0 or k1 >= n:
                        k1 = 0
                    if k2 < 0 or k2 >= n:
                        k2 = 0
                    if k3 < 0 or k3 >= n:
                        k3 = 0
                    x0r: f32 = re[b, k0]
                    x0i: f32 = im[b, k0]
                    x1r: f32 = re[b, k1]
                    x1i: f32 = im[b, k1]
                    x2r: f32 = re[b, k2]
                    x2i: f32 = im[b, k2]
                    x3r: f32 = re[b, k3]
                    x3i: f32 = im[b, k3]
                    t0r: f32 = x0r + x1r
                    t0i: f32 = x0i + x1i
                    t1r: f32 = x0r - x1r
                    t1i: f32 = x0i - x1i
                    t2r: f32 = x2r + x3r
                    t2i: f32 = x2i + x3i
                    t3r: f32 = x2r - x3r
                    t3i: f32 = x2i - x3i
                    out_re[b, base0] = t0r + t2r
                    out_im[b, base0] = t0i + t2i
                    out_re[b, base0 + 2] = t0r - t2r
                    out_im[b, base0 + 2] = t0i - t2i
                    out_re[b, base0 + 1] = t1r + t3i
                    out_im[b, base0 + 1] = t1i - t3r
                    out_re[b, base0 + 3] = t1r - t3i
                    out_im[b, base0 + 3] = t1i + t3r
            # Vectorizable unit-stride Cooley-Tukey stages s = 2 .. log2_n - 1
            for s in range(2, log2_n):
                half: i64 = 1 << s
                step: i64 = half * 2
                n_blocks: i64 = n >> (s + 1)
                if half + half <= n:
                    for blk in range(0, n_blocks):
                        base: i64 = blk * step
                        base_hi: i64 = base + half
                        if base >= 0 and base + half <= n and base_hi >= 0 and base_hi + half <= n:
                            for j in range(0, half):
                                c: f32 = cos_tw[half + j]
                                sn: f32 = sin_tw[half + j]
                                br: f32 = out_re[b, base_hi + j]
                                bi: f32 = out_im[b, base_hi + j]
                                vr: f32 = br * c + bi * sn
                                vi: f32 = bi * c - br * sn
                                ar: f32 = out_re[b, base + j]
                                ai: f32 = out_im[b, base + j]
                                out_re[b, base + j] = ar + vr
                                out_im[b, base + j] = ai + vi
                                out_re[b, base_hi + j] = ar - vr
                                out_im[b, base_hi + j] = ai - vi
        return batch

    return stdlib_fft_radix2_f32


@lru_cache(maxsize=1)
def get_ifft_radix2_f32() -> Any:
    @verified
    def stdlib_ifft_radix2_f32(
        re: Slice2D[f32],
        im: Slice2D[f32],
        cos_tw: Slice[f32],
        sin_tw: Slice[f32],
        log2_n: i64,
        out_re: MutSlice2D[f32],
        out_im: MutSlice2D[f32],
    ) -> i64:
        requires(rows(re) >= 1)
        requires(rows(re) <= 1000000)
        requires(cols(re) >= 16)
        requires(cols(re) <= 4096)
        requires(rows(im) == rows(re))
        requires(cols(im) == cols(re))
        requires(rows(out_re) == rows(re))
        requires(cols(out_re) == cols(re))
        requires(rows(out_im) == rows(re))
        requires(cols(out_im) == cols(re))
        requires(len(cos_tw) == cols(re))
        requires(len(sin_tw) == cols(re))
        requires(log2_n >= 4)
        requires(log2_n <= 12)
        requires(finite(re))
        requires(finite(im))
        requires(finite(cos_tw))
        requires(finite(sin_tw))
        ensures(result >= 1)
        batch: i64 = rows(re)
        n: i64 = cols(re)
        inv_n: f32 = f32(1.0 / f64(n))
        brev: LocalArray[i32, 4096] = local_array(i32, 4096)
        shift: i64 = 12 - log2_n
        for k in range(0, n):
            r: i64 = bitrev(k, 12) >> shift
            if r < 0:
                r = 0
            if r >= n:
                r = n - 1
            brev[k] = i32(r)
        n_quads: i64 = n >> 2
        for b in prange(0, batch):
            for q in range(0, n_quads):
                base0: i64 = q * 4
                if base0 + 3 < n:
                    k0: i64 = i64(brev[base0])
                    k1: i64 = i64(brev[base0 + 1])
                    k2: i64 = i64(brev[base0 + 2])
                    k3: i64 = i64(brev[base0 + 3])
                    if k0 < 0 or k0 >= n:
                        k0 = 0
                    if k1 < 0 or k1 >= n:
                        k1 = 0
                    if k2 < 0 or k2 >= n:
                        k2 = 0
                    if k3 < 0 or k3 >= n:
                        k3 = 0
                    x0r: f32 = re[b, k0]
                    x0i: f32 = im[b, k0]
                    x1r: f32 = re[b, k1]
                    x1i: f32 = im[b, k1]
                    x2r: f32 = re[b, k2]
                    x2i: f32 = im[b, k2]
                    x3r: f32 = re[b, k3]
                    x3i: f32 = im[b, k3]
                    t0r: f32 = x0r + x1r
                    t0i: f32 = x0i + x1i
                    t1r: f32 = x0r - x1r
                    t1i: f32 = x0i - x1i
                    t2r: f32 = x2r + x3r
                    t2i: f32 = x2i + x3i
                    t3r: f32 = x2r - x3r
                    t3i: f32 = x2i - x3i
                    out_re[b, base0] = t0r + t2r
                    out_im[b, base0] = t0i + t2i
                    out_re[b, base0 + 2] = t0r - t2r
                    out_im[b, base0 + 2] = t0i - t2i
                    out_re[b, base0 + 1] = t1r - t3i
                    out_im[b, base0 + 1] = t1i + t3r
                    out_re[b, base0 + 3] = t1r + t3i
                    out_im[b, base0 + 3] = t1i - t3r
            for s in range(2, log2_n):
                half: i64 = 1 << s
                step: i64 = half * 2
                n_blocks: i64 = n >> (s + 1)
                if half + half <= n:
                    for blk in range(0, n_blocks):
                        base: i64 = blk * step
                        base_hi: i64 = base + half
                        if base >= 0 and base + half <= n and base_hi >= 0 and base_hi + half <= n:
                            for j in range(0, half):
                                c: f32 = cos_tw[half + j]
                                sn: f32 = sin_tw[half + j]
                                br: f32 = out_re[b, base_hi + j]
                                bi: f32 = out_im[b, base_hi + j]
                                vr: f32 = br * c - bi * sn
                                vi: f32 = bi * c + br * sn
                                ar: f32 = out_re[b, base + j]
                                ai: f32 = out_im[b, base + j]
                                out_re[b, base + j] = ar + vr
                                out_im[b, base + j] = ai + vi
                                out_re[b, base_hi + j] = ar - vr
                                out_im[b, base_hi + j] = ai - vi
            for k in range(0, n):
                out_re[b, k] = out_re[b, k] * inv_n
                out_im[b, k] = out_im[b, k] * inv_n
        return batch

    return stdlib_ifft_radix2_f32


@lru_cache(maxsize=1)
def get_rfft_radix2_f32() -> Any:
    @verified
    def stdlib_rfft_radix2_f32(
        x: Slice2D[f32],
        cos_tw: Slice[f32],
        sin_tw: Slice[f32],
        log2_h: i64,
        out_re: MutSlice2D[f32],
        out_im: MutSlice2D[f32],
    ) -> i64:
        requires(rows(x) >= 1)
        requires(rows(x) <= 1000000)
        requires(cols(x) >= 16)
        requires(cols(x) <= 4096)
        requires(rows(out_re) == rows(x))
        requires(rows(out_im) == rows(x))
        requires(cols(out_re) >= 9)
        requires(cols(out_re) <= 2049)
        requires(cols(out_im) == cols(out_re))
        requires(len(cos_tw) == cols(x))
        requires(len(sin_tw) == cols(x))
        requires(log2_h >= 3)
        requires(log2_h <= 11)
        requires(finite(x))
        requires(finite(cos_tw))
        requires(finite(sin_tw))
        ensures(result >= 1)
        batch: i64 = rows(x)
        n: i64 = cols(x)
        h: i64 = cols(out_re) - 1
        brev: LocalArray[i32, 2048] = local_array(i32, 2048)
        shift: i64 = 11 - log2_h
        for k in range(0, h):
            r: i64 = bitrev(k, 11) >> shift
            if r < 0:
                r = 0
            if r >= h:
                r = h - 1
            brev[k] = i32(r)
        n_quads: i64 = h >> 2
        half_h: i64 = h >> 1
        half_f: f32 = f32(0.5)
        for b in prange(0, batch):
            # Half-size real-to-complex pack + bit-reversal + Radix-4 Stage 0 & 1 directly in out_re/out_im
            for q in range(0, n_quads):
                base0: i64 = q * 4
                if base0 + 3 < h:
                    j0: i64 = i64(brev[base0]) * 2
                    j1: i64 = i64(brev[base0 + 1]) * 2
                    j2: i64 = i64(brev[base0 + 2]) * 2
                    j3: i64 = i64(brev[base0 + 3]) * 2
                    if j0 < 0:
                        j0 = 0
                    if j0 + 1 >= n:
                        j0 = 0
                    if j1 < 0:
                        j1 = 0
                    if j1 + 1 >= n:
                        j1 = 0
                    if j2 < 0:
                        j2 = 0
                    if j2 + 1 >= n:
                        j2 = 0
                    if j3 < 0:
                        j3 = 0
                    if j3 + 1 >= n:
                        j3 = 0
                    x0r: f32 = x[b, j0]
                    x0i: f32 = x[b, j0 + 1]
                    x1r: f32 = x[b, j1]
                    x1i: f32 = x[b, j1 + 1]
                    x2r: f32 = x[b, j2]
                    x2i: f32 = x[b, j2 + 1]
                    x3r: f32 = x[b, j3]
                    x3i: f32 = x[b, j3 + 1]
                    t0r: f32 = x0r + x1r
                    t0i: f32 = x0i + x1i
                    t1r: f32 = x0r - x1r
                    t1i: f32 = x0i - x1i
                    t2r: f32 = x2r + x3r
                    t2i: f32 = x2i + x3i
                    t3r: f32 = x2r - x3r
                    t3i: f32 = x2i - x3i
                    out_re[b, base0] = t0r + t2r
                    out_im[b, base0] = t0i + t2i
                    out_re[b, base0 + 2] = t0r - t2r
                    out_im[b, base0 + 2] = t0i - t2i
                    out_re[b, base0 + 1] = t1r + t3i
                    out_im[b, base0 + 1] = t1i - t3r
                    out_re[b, base0 + 3] = t1r - t3i
                    out_im[b, base0 + 3] = t1i + t3r
            for s in range(2, log2_h):
                half: i64 = 1 << s
                step: i64 = half * 2
                n_blocks: i64 = h >> (s + 1)
                if half + half <= h and half + half <= n:
                    for blk in range(0, n_blocks):
                        base: i64 = blk * step
                        base_hi: i64 = base + half
                        if base >= 0 and base + half <= h and base_hi >= 0 and base_hi + half <= h:
                            for j in range(0, half):
                                c: f32 = cos_tw[half + j]
                                sn: f32 = sin_tw[half + j]
                                br: f32 = out_re[b, base_hi + j]
                                bi: f32 = out_im[b, base_hi + j]
                                vr: f32 = br * c + bi * sn
                                vi: f32 = bi * c - br * sn
                                ar: f32 = out_re[b, base + j]
                                ai: f32 = out_im[b, base + j]
                                out_re[b, base + j] = ar + vr
                                out_im[b, base + j] = ai + vi
                                out_re[b, base_hi + j] = ar - vr
                                out_im[b, base_hi + j] = ai - vi
            # In-place real-FFT unpack from H-point Z into (H+1)-point X
            z0r: f32 = out_re[b, 0]
            z0i: f32 = out_im[b, 0]
            out_re[b, 0] = z0r + z0i
            out_im[b, 0] = f32(0.0)
            out_re[b, h] = z0r - z0i
            out_im[b, h] = f32(0.0)
            for k in range(1, half_h + 1):
                hk: i64 = h - k
                twk: i64 = h + k
                if k < h and hk >= 1 and hk < h and twk < n:
                    zkr: f32 = out_re[b, k]
                    zki: f32 = out_im[b, k]
                    zhr: f32 = out_re[b, hk]
                    zhi: f32 = out_im[b, hk]
                    er: f32 = half_f * (zkr + zhr)
                    ei: f32 = half_f * (zki - zhi)
                    or_: f32 = half_f * (zki + zhi)
                    oi: f32 = half_f * (zhr - zkr)
                    ck: f32 = cos_tw[twk]
                    sk: f32 = sin_tw[twk]
                    tr: f32 = ck * or_ + sk * oi
                    ti: f32 = ck * oi - sk * or_
                    out_re[b, k] = er + tr
                    out_im[b, k] = ei + ti
                    out_re[b, hk] = er - tr
                    out_im[b, hk] = ti - ei
        return batch

    return stdlib_rfft_radix2_f32


@lru_cache(maxsize=1)
def get_irfft_radix2_f32() -> Any:
    @verified
    def stdlib_irfft_radix2_f32(
        re: Slice2D[f32],
        im: Slice2D[f32],
        cos_tw: Slice[f32],
        sin_tw: Slice[f32],
        log2_h: i64,
        work_re: MutSlice2D[f32],
        work_im: MutSlice2D[f32],
        out: MutSlice2D[f32],
    ) -> i64:
        requires(rows(re) >= 1)
        requires(rows(re) <= 1000000)
        requires(cols(re) >= 9)
        requires(cols(re) <= 2049)
        requires(rows(im) == rows(re))
        requires(cols(im) == cols(re))
        requires(rows(work_re) == rows(re))
        requires(cols(work_re) == cols(re) - 1)
        requires(rows(work_im) == rows(re))
        requires(cols(work_im) == cols(re) - 1)
        requires(rows(out) == rows(re))
        requires(cols(out) >= 16)
        requires(cols(out) <= 4096)
        requires(len(cos_tw) == cols(out))
        requires(len(sin_tw) == cols(out))
        requires(log2_h >= 3)
        requires(log2_h <= 11)
        requires(finite(re))
        requires(finite(im))
        requires(finite(cos_tw))
        requires(finite(sin_tw))
        ensures(result >= 1)
        batch: i64 = rows(re)
        h: i64 = cols(re) - 1
        n: i64 = cols(out)
        inv_h: f32 = f32(1.0 / f64(h))
        half_f: f32 = f32(0.5)
        brev: LocalArray[i32, 2048] = local_array(i32, 2048)
        shift: i64 = 11 - log2_h
        for k in range(0, h):
            r: i64 = bitrev(k, 11) >> shift
            if r < 0:
                r = 0
            if r >= h:
                r = h - 1
            brev[k] = i32(r)
        n_quads: i64 = h >> 2
        for b in prange(0, batch):
            # Pack (H+1)-bin Hermitian spectrum into H-point complex Z in bit-reversed order
            x0r: f32 = re[b, 0]
            xhr: f32 = re[b, h]
            work_re[b, 0] = half_f * (x0r + xhr)
            work_im[b, 0] = half_f * (x0r - xhr)
            for k in range(1, h):
                hk: i64 = h - k
                twk: i64 = h + k
                rev_k: i64 = i64(brev[k])
                if rev_k >= 0 and rev_k < h and hk >= 1 and hk < h and twk < n:
                    xkr: f32 = re[b, k]
                    xki: f32 = im[b, k]
                    xhkr: f32 = re[b, hk]
                    xhki: f32 = im[b, hk]
                    er: f32 = half_f * (xkr + xhkr)
                    ei: f32 = half_f * (xki - xhki)
                    dr: f32 = half_f * (xkr - xhkr)
                    di: f32 = half_f * (xki + xhki)
                    ck: f32 = cos_tw[twk]
                    sk: f32 = sin_tw[twk]
                    # O = W_N^{-k} * D = (c + i*s) * (dr + i*di)
                    or_: f32 = ck * dr - sk * di
                    oi: f32 = ck * di + sk * dr
                    # Z = E + i * O = (er - oi) + i*(ei + or_)
                    work_re[b, rev_k] = er - oi
                    work_im[b, rev_k] = ei + or_
            # Inverse Radix-4 Stage 0 & Stage 1
            for q in range(0, n_quads):
                base0: i64 = q * 4
                if base0 + 3 < h:
                    w0r: f32 = work_re[b, base0]
                    w0i: f32 = work_im[b, base0]
                    w1r: f32 = work_re[b, base0 + 1]
                    w1i: f32 = work_im[b, base0 + 1]
                    w2r: f32 = work_re[b, base0 + 2]
                    w2i: f32 = work_im[b, base0 + 2]
                    w3r: f32 = work_re[b, base0 + 3]
                    w3i: f32 = work_im[b, base0 + 3]
                    t0r: f32 = w0r + w1r
                    t0i: f32 = w0i + w1i
                    t1r: f32 = w0r - w1r
                    t1i: f32 = w0i - w1i
                    t2r: f32 = w2r + w3r
                    t2i: f32 = w2i + w3i
                    t3r: f32 = w2r - w3r
                    t3i: f32 = w2i - w3i
                    work_re[b, base0] = t0r + t2r
                    work_im[b, base0] = t0i + t2i
                    work_re[b, base0 + 2] = t0r - t2r
                    work_im[b, base0 + 2] = t0i - t2i
                    work_re[b, base0 + 1] = t1r - t3i
                    work_im[b, base0 + 1] = t1i + t3r
                    work_re[b, base0 + 3] = t1r + t3i
                    work_im[b, base0 + 3] = t1i - t3r
            for s in range(2, log2_h):
                half: i64 = 1 << s
                step: i64 = half * 2
                n_blocks: i64 = h >> (s + 1)
                if half + half <= h and half + half <= n:
                    for blk in range(0, n_blocks):
                        base: i64 = blk * step
                        base_hi: i64 = base + half
                        if base >= 0 and base + half <= h and base_hi >= 0 and base_hi + half <= h:
                            for j in range(0, half):
                                c: f32 = cos_tw[half + j]
                                sn: f32 = sin_tw[half + j]
                                br: f32 = work_re[b, base_hi + j]
                                bi: f32 = work_im[b, base_hi + j]
                                vr: f32 = br * c - bi * sn
                                vi: f32 = bi * c + br * sn
                                ar: f32 = work_re[b, base + j]
                                ai: f32 = work_im[b, base + j]
                                work_re[b, base + j] = ar + vr
                                work_im[b, base + j] = ai + vi
                                work_re[b, base_hi + j] = ar - vr
                                work_im[b, base_hi + j] = ai - vi
            for k in range(0, h):
                idx2: i64 = k * 2
                if idx2 + 1 < n:
                    out[b, idx2] = work_re[b, k] * inv_h
                    out[b, idx2 + 1] = work_im[b, k] * inv_h
        return batch

    return stdlib_irfft_radix2_f32


@lru_cache(maxsize=1)
def get_rfft_bluestein_f32() -> Any:
    @verified
    def stdlib_rfft_bluestein_f32(
        x: Slice2D[f32],
        chirp_re: Slice[f32],
        chirp_im: Slice[f32],
        b_fft_re: Slice[f32],
        b_fft_im: Slice[f32],
        cos_tw: Slice[f32],
        sin_tw: Slice[f32],
        unpack_cos: Slice[f32],
        unpack_sin: Slice[f32],
        is_even: i64,
        log2_m: i64,
        work_re: MutSlice2D[f32],
        work_im: MutSlice2D[f32],
        out_re: MutSlice2D[f32],
        out_im: MutSlice2D[f32],
    ) -> i64:
        requires(rows(x) >= 1)
        requires(rows(x) <= 1000000)
        requires(cols(x) >= 16)
        requires(cols(x) <= 4096)
        requires(len(chirp_re) >= 8)
        requires(len(chirp_re) <= 4096)
        requires(len(chirp_im) == len(chirp_re))
        requires(len(b_fft_re) >= 16)
        requires(len(b_fft_re) <= 8192)
        requires(len(b_fft_im) == len(b_fft_re))
        requires(len(cos_tw) == len(b_fft_re))
        requires(len(sin_tw) == len(b_fft_re))
        requires(len(unpack_cos) == cols(out_re))
        requires(len(unpack_sin) == cols(out_re))
        requires(rows(work_re) == rows(x))
        requires(cols(work_re) == len(b_fft_re))
        requires(rows(work_im) == rows(x))
        requires(cols(work_im) == len(b_fft_re))
        requires(rows(out_re) == rows(x))
        requires(cols(out_re) >= 9)
        requires(cols(out_re) <= 2049)
        requires(rows(out_im) == rows(x))
        requires(cols(out_im) == cols(out_re))
        requires(log2_m >= 4)
        requires(log2_m <= 13)
        requires(finite(x))
        requires(finite(chirp_re))
        requires(finite(chirp_im))
        requires(finite(b_fft_re))
        requires(finite(b_fft_im))
        requires(finite(cos_tw))
        requires(finite(sin_tw))
        requires(finite(unpack_cos))
        requires(finite(unpack_sin))
        ensures(result >= 1)
        batch: i64 = rows(x)
        n: i64 = cols(x)
        core_len: i64 = len(chirp_re)
        m_len: i64 = len(b_fft_re)
        n_bins: i64 = cols(out_re)
        brev: LocalArray[i32, 8192] = local_array(i32, 8192)
        shift: i64 = 13 - log2_m
        for k in range(0, m_len):
            r: i64 = bitrev(k, 13) >> shift
            if r < 0:
                r = 0
            if r >= m_len:
                r = m_len - 1
            brev[k] = i32(r)
        n_quads: i64 = m_len >> 2
        half_f: f32 = f32(0.5)
        for b in prange(0, batch):
            # 1. Bit-reversed chirp-multiplied load into work_re/work_im[b, 0..M]
            for k in range(0, m_len):
                rev: i64 = i64(brev[k])
                if rev >= 0 and rev < m_len:
                    if k < core_len:
                        cr: f32 = chirp_re[k]
                        ci: f32 = chirp_im[k]
                        if is_even != 0:
                            idx2: i64 = k * 2
                            if idx2 + 1 < n:
                                xr: f32 = x[b, idx2]
                                xi: f32 = x[b, idx2 + 1]
                                work_re[b, rev] = xr * cr - xi * ci
                                work_im[b, rev] = xr * ci + xi * cr
                            else:
                                work_re[b, rev] = f32(0.0)
                                work_im[b, rev] = f32(0.0)
                        else:
                            if k < n:
                                xv: f32 = x[b, k]
                                work_re[b, rev] = xv * cr
                                work_im[b, rev] = xv * ci
                            else:
                                work_re[b, rev] = f32(0.0)
                                work_im[b, rev] = f32(0.0)
                    else:
                        work_re[b, rev] = f32(0.0)
                        work_im[b, rev] = f32(0.0)
            # 2. Forward M-point Radix-2 FFT (Radix-4 Stage 0+1 + Stages 2..log2_m)
            for q in range(0, n_quads):
                base0: i64 = q * 4
                if base0 + 3 < m_len:
                    w0r: f32 = work_re[b, base0]
                    w0i: f32 = work_im[b, base0]
                    w1r: f32 = work_re[b, base0 + 1]
                    w1i: f32 = work_im[b, base0 + 1]
                    w2r: f32 = work_re[b, base0 + 2]
                    w2i: f32 = work_im[b, base0 + 2]
                    w3r: f32 = work_re[b, base0 + 3]
                    w3i: f32 = work_im[b, base0 + 3]
                    t0r: f32 = w0r + w1r
                    t0i: f32 = w0i + w1i
                    t1r: f32 = w0r - w1r
                    t1i: f32 = w0i - w1i
                    t2r: f32 = w2r + w3r
                    t2i: f32 = w2i + w3i
                    t3r: f32 = w2r - w3r
                    t3i: f32 = w2i - w3i
                    work_re[b, base0] = t0r + t2r
                    work_im[b, base0] = t0i + t2i
                    work_re[b, base0 + 2] = t0r - t2r
                    work_im[b, base0 + 2] = t0i - t2i
                    work_re[b, base0 + 1] = t1r + t3i
                    work_im[b, base0 + 1] = t1i - t3r
                    work_re[b, base0 + 3] = t1r - t3i
                    work_im[b, base0 + 3] = t1i + t3r
            for s in range(2, log2_m):
                half: i64 = 1 << s
                step: i64 = half * 2
                n_blocks: i64 = m_len >> (s + 1)
                if half + half <= m_len:
                    for blk in range(0, n_blocks):
                        base: i64 = blk * step
                        base_hi: i64 = base + half
                        if base >= 0 and base + half <= m_len and base_hi >= 0 and base_hi + half <= m_len:
                            for j in range(0, half):
                                c: f32 = cos_tw[half + j]
                                sn: f32 = sin_tw[half + j]
                                br: f32 = work_re[b, base_hi + j]
                                bi: f32 = work_im[b, base_hi + j]
                                vr: f32 = br * c + bi * sn
                                vi: f32 = bi * c - br * sn
                                ar: f32 = work_re[b, base + j]
                                ai: f32 = work_im[b, base + j]
                                work_re[b, base + j] = ar + vr
                                work_im[b, base + j] = ai + vi
                                work_re[b, base_hi + j] = ar - vr
                                work_im[b, base_hi + j] = ai - vi
            # 3. Fused pointwise multiply by B_fft (1/M baked in) + in-place bit-reversal swap
            for k in range(0, m_len):
                rev2: i64 = i64(brev[k])
                if rev2 >= 0 and rev2 < m_len:
                    if rev2 > k:
                        ar1: f32 = work_re[b, k]
                        ai1: f32 = work_im[b, k]
                        br1: f32 = b_fft_re[k]
                        bi1: f32 = b_fft_im[k]
                        pr1: f32 = ar1 * br1 - ai1 * bi1
                        pi1: f32 = ar1 * bi1 + ai1 * br1
                        ar2: f32 = work_re[b, rev2]
                        ai2: f32 = work_im[b, rev2]
                        br2: f32 = b_fft_re[rev2]
                        bi2: f32 = b_fft_im[rev2]
                        pr2: f32 = ar2 * br2 - ai2 * bi2
                        pi2: f32 = ar2 * bi2 + ai2 * br2
                        work_re[b, k] = pr2
                        work_im[b, k] = pi2
                        work_re[b, rev2] = pr1
                        work_im[b, rev2] = pi1
                    elif rev2 == k:
                        ar3: f32 = work_re[b, k]
                        ai3: f32 = work_im[b, k]
                        br3: f32 = b_fft_re[k]
                        bi3: f32 = b_fft_im[k]
                        work_re[b, k] = ar3 * br3 - ai3 * bi3
                        work_im[b, k] = ar3 * bi3 + ai3 * br3
            # 4. Inverse M-point Radix-2 FFT (unscaled, 1/M already in B_fft)
            for q in range(0, n_quads):
                base0: i64 = q * 4
                if base0 + 3 < m_len:
                    w0r: f32 = work_re[b, base0]
                    w0i: f32 = work_im[b, base0]
                    w1r: f32 = work_re[b, base0 + 1]
                    w1i: f32 = work_im[b, base0 + 1]
                    w2r: f32 = work_re[b, base0 + 2]
                    w2i: f32 = work_im[b, base0 + 2]
                    w3r: f32 = work_re[b, base0 + 3]
                    w3i: f32 = work_im[b, base0 + 3]
                    t0r: f32 = w0r + w1r
                    t0i: f32 = w0i + w1i
                    t1r: f32 = w0r - w1r
                    t1i: f32 = w0i - w1i
                    t2r: f32 = w2r + w3r
                    t2i: f32 = w2i + w3i
                    t3r: f32 = w2r - w3r
                    t3i: f32 = w2i - w3i
                    work_re[b, base0] = t0r + t2r
                    work_im[b, base0] = t0i + t2i
                    work_re[b, base0 + 2] = t0r - t2r
                    work_im[b, base0 + 2] = t0i - t2i
                    work_re[b, base0 + 1] = t1r - t3i
                    work_im[b, base0 + 1] = t1i + t3r
                    work_re[b, base0 + 3] = t1r + t3i
                    work_im[b, base0 + 3] = t1i - t3r
            for s in range(2, log2_m):
                half: i64 = 1 << s
                step: i64 = half * 2
                n_blocks: i64 = m_len >> (s + 1)
                if half + half <= m_len:
                    for blk in range(0, n_blocks):
                        base: i64 = blk * step
                        base_hi: i64 = base + half
                        if base >= 0 and base + half <= m_len and base_hi >= 0 and base_hi + half <= m_len:
                            for j in range(0, half):
                                c: f32 = cos_tw[half + j]
                                sn: f32 = sin_tw[half + j]
                                br: f32 = work_re[b, base_hi + j]
                                bi: f32 = work_im[b, base_hi + j]
                                vr: f32 = br * c - bi * sn
                                vi: f32 = bi * c + br * sn
                                ar: f32 = work_re[b, base + j]
                                ai: f32 = work_im[b, base + j]
                                work_re[b, base + j] = ar + vr
                                work_im[b, base + j] = ai + vi
                                work_re[b, base_hi + j] = ar - vr
                                work_im[b, base_hi + j] = ai - vi
            # 5. Chirp demodulation (+ half-size real unpack when is_even != 0)
            if is_even != 0:
                for k in range(0, core_len):
                    if k < m_len:
                        vr: f32 = work_re[b, k]
                        vi: f32 = work_im[b, k]
                        cr: f32 = chirp_re[k]
                        ci: f32 = chirp_im[k]
                        work_re[b, k] = vr * cr - vi * ci
                        work_im[b, k] = vr * ci + vi * cr
                z0r: f32 = work_re[b, 0]
                z0i: f32 = work_im[b, 0]
                out_re[b, 0] = z0r + z0i
                out_im[b, 0] = f32(0.0)
                if core_len < n_bins:
                    out_re[b, core_len] = z0r - z0i
                    out_im[b, core_len] = f32(0.0)
                half_c: i64 = core_len >> 1
                for k in range(1, half_c + 1):
                    hk: i64 = core_len - k
                    if k < n_bins and hk >= 1 and hk < core_len and hk < n_bins and k < m_len and hk < m_len:
                        zkr: f32 = work_re[b, k]
                        zki: f32 = work_im[b, k]
                        zhr: f32 = work_re[b, hk]
                        zhi: f32 = work_im[b, hk]
                        er: f32 = half_f * (zkr + zhr)
                        ei: f32 = half_f * (zki - zhi)
                        or_: f32 = half_f * (zki + zhi)
                        oi: f32 = half_f * (zhr - zkr)
                        ck: f32 = unpack_cos[k]
                        sk: f32 = unpack_sin[k]
                        tr: f32 = ck * or_ + sk * oi
                        ti: f32 = ck * oi - sk * or_
                        out_re[b, k] = er + tr
                        out_im[b, k] = ei + ti
                        out_re[b, hk] = er - tr
                        out_im[b, hk] = ti - ei
            else:
                for k in range(0, n_bins):
                    if k < core_len and k < m_len:
                        vr: f32 = work_re[b, k]
                        vi: f32 = work_im[b, k]
                        cr: f32 = chirp_re[k]
                        ci: f32 = chirp_im[k]
                        out_re[b, k] = vr * cr - vi * ci
                        out_im[b, k] = vr * ci + vi * cr
        return batch

    return stdlib_rfft_bluestein_f32


@lru_cache(maxsize=1)
def get_irfft_bluestein_f32() -> Any:
    @verified
    def stdlib_irfft_bluestein_f32(
        re: Slice2D[f32],
        im: Slice2D[f32],
        chirp_re: Slice[f32],
        chirp_im: Slice[f32],
        b_fft_re: Slice[f32],
        b_fft_im: Slice[f32],
        cos_tw: Slice[f32],
        sin_tw: Slice[f32],
        unpack_cos: Slice[f32],
        unpack_sin: Slice[f32],
        is_even: i64,
        log2_m: i64,
        work_re: MutSlice2D[f32],
        work_im: MutSlice2D[f32],
        out: MutSlice2D[f32],
    ) -> i64:
        requires(rows(re) >= 1)
        requires(rows(re) <= 1000000)
        requires(cols(re) >= 9)
        requires(cols(re) <= 2049)
        requires(rows(im) == rows(re))
        requires(cols(im) == cols(re))
        requires(len(chirp_re) >= 8)
        requires(len(chirp_re) <= 4096)
        requires(len(chirp_im) == len(chirp_re))
        requires(len(b_fft_re) >= 16)
        requires(len(b_fft_re) <= 8192)
        requires(len(b_fft_im) == len(b_fft_re))
        requires(len(cos_tw) == len(b_fft_re))
        requires(len(sin_tw) == len(b_fft_re))
        requires(len(unpack_cos) == cols(re))
        requires(len(unpack_sin) == cols(re))
        requires(rows(work_re) == rows(re))
        requires(cols(work_re) == len(b_fft_re))
        requires(rows(work_im) == rows(re))
        requires(cols(work_im) == len(b_fft_re))
        requires(rows(out) == rows(re))
        requires(cols(out) >= 16)
        requires(cols(out) <= 4096)
        requires(log2_m >= 4)
        requires(log2_m <= 13)
        requires(finite(re))
        requires(finite(im))
        requires(finite(chirp_re))
        requires(finite(chirp_im))
        requires(finite(b_fft_re))
        requires(finite(b_fft_im))
        requires(finite(cos_tw))
        requires(finite(sin_tw))
        requires(finite(unpack_cos))
        requires(finite(unpack_sin))
        ensures(result >= 1)
        batch: i64 = rows(re)
        n_bins: i64 = cols(re)
        n: i64 = cols(out)
        core_len: i64 = len(chirp_re)
        m_len: i64 = len(b_fft_re)
        brev: LocalArray[i32, 8192] = local_array(i32, 8192)
        shift: i64 = 13 - log2_m
        for k in range(0, m_len):
            r: i64 = bitrev(k, 13) >> shift
            if r < 0:
                r = 0
            if r >= m_len:
                r = m_len - 1
            brev[k] = i32(r)
        n_quads: i64 = m_len >> 2
        half_f: f32 = f32(0.5)
        for b in prange(0, batch):
            # 1. Load conjugate input spectrum (half-size packed if even, Hermitian expanded if odd)
            #    multiplied by chirp in bit-reversed order into work_re/work_im[b, 0..M]
            for k in range(0, m_len):
                rev: i64 = i64(brev[k])
                if rev >= 0 and rev < m_len:
                    if k < core_len:
                        cr: f32 = chirp_re[k]
                        ci: f32 = chirp_im[k]
                        zr: f32 = f32(0.0)
                        zi: f32 = f32(0.0)
                        if is_even != 0:
                            if k == 0:
                                x0r: f32 = re[b, 0]
                                xhr: f32 = f32(0.0)
                                if core_len < n_bins:
                                    xhr = re[b, core_len]
                                zr = half_f * (x0r + xhr)
                                # conj(Z[0]) has negated imag part
                                zi = -half_f * (x0r - xhr)
                            else:
                                hk: i64 = core_len - k
                                if k < n_bins and hk >= 1 and hk < n_bins:
                                    xkr: f32 = re[b, k]
                                    xki: f32 = im[b, k]
                                    xhkr: f32 = re[b, hk]
                                    xhki: f32 = im[b, hk]
                                    er: f32 = half_f * (xkr + xhkr)
                                    ei: f32 = half_f * (xki - xhki)
                                    dr: f32 = half_f * (xkr - xhkr)
                                    di: f32 = half_f * (xki + xhki)
                                    ck: f32 = unpack_cos[k]
                                    sk: f32 = unpack_sin[k]
                                    or_: f32 = ck * dr - sk * di
                                    oi: f32 = ck * di + sk * dr
                                    # Z = (er - oi) + i*(ei + or_), pass conj(Z) to forward Bluestein
                                    zr = er - oi
                                    zi = -(ei + or_)
                        else:
                            if k == 0:
                                zr = re[b, 0]
                                zi = f32(0.0)
                            elif k < n_bins:
                                zr = re[b, k]
                                zi = -im[b, k]
                            else:
                                mk: i64 = n - k
                                if mk >= 1 and mk < n_bins:
                                    zr = re[b, mk]
                                    zi = im[b, mk]
                        work_re[b, rev] = zr * cr - zi * ci
                        work_im[b, rev] = zr * ci + zi * cr
                    else:
                        work_re[b, rev] = f32(0.0)
                        work_im[b, rev] = f32(0.0)
            # 2. Forward M-point Radix-2 FFT
            for q in range(0, n_quads):
                base0: i64 = q * 4
                if base0 + 3 < m_len:
                    w0r: f32 = work_re[b, base0]
                    w0i: f32 = work_im[b, base0]
                    w1r: f32 = work_re[b, base0 + 1]
                    w1i: f32 = work_im[b, base0 + 1]
                    w2r: f32 = work_re[b, base0 + 2]
                    w2i: f32 = work_im[b, base0 + 2]
                    w3r: f32 = work_re[b, base0 + 3]
                    w3i: f32 = work_im[b, base0 + 3]
                    t0r: f32 = w0r + w1r
                    t0i: f32 = w0i + w1i
                    t1r: f32 = w0r - w1r
                    t1i: f32 = w0i - w1i
                    t2r: f32 = w2r + w3r
                    t2i: f32 = w2i + w3i
                    t3r: f32 = w2r - w3r
                    t3i: f32 = w2i - w3i
                    work_re[b, base0] = t0r + t2r
                    work_im[b, base0] = t0i + t2i
                    work_re[b, base0 + 2] = t0r - t2r
                    work_im[b, base0 + 2] = t0i - t2i
                    work_re[b, base0 + 1] = t1r + t3i
                    work_im[b, base0 + 1] = t1i - t3r
                    work_re[b, base0 + 3] = t1r - t3i
                    work_im[b, base0 + 3] = t1i + t3r
            for s in range(2, log2_m):
                half: i64 = 1 << s
                step: i64 = half * 2
                n_blocks: i64 = m_len >> (s + 1)
                if half + half <= m_len:
                    for blk in range(0, n_blocks):
                        base: i64 = blk * step
                        base_hi: i64 = base + half
                        if base >= 0 and base + half <= m_len and base_hi >= 0 and base_hi + half <= m_len:
                            for j in range(0, half):
                                c: f32 = cos_tw[half + j]
                                sn: f32 = sin_tw[half + j]
                                br: f32 = work_re[b, base_hi + j]
                                bi: f32 = work_im[b, base_hi + j]
                                vr: f32 = br * c + bi * sn
                                vi: f32 = bi * c - br * sn
                                ar: f32 = work_re[b, base + j]
                                ai: f32 = work_im[b, base + j]
                                work_re[b, base + j] = ar + vr
                                work_im[b, base + j] = ai + vi
                                work_re[b, base_hi + j] = ar - vr
                                work_im[b, base_hi + j] = ai - vi
            # 3. Pointwise multiply by B_fft (1/(M*core_len) baked in) + bit-reversal swap
            for k in range(0, m_len):
                rev2: i64 = i64(brev[k])
                if rev2 >= 0 and rev2 < m_len:
                    if rev2 > k:
                        ar1: f32 = work_re[b, k]
                        ai1: f32 = work_im[b, k]
                        br1: f32 = b_fft_re[k]
                        bi1: f32 = b_fft_im[k]
                        pr1: f32 = ar1 * br1 - ai1 * bi1
                        pi1: f32 = ar1 * bi1 + ai1 * br1
                        ar2: f32 = work_re[b, rev2]
                        ai2: f32 = work_im[b, rev2]
                        br2: f32 = b_fft_re[rev2]
                        bi2: f32 = b_fft_im[rev2]
                        pr2: f32 = ar2 * br2 - ai2 * bi2
                        pi2: f32 = ar2 * bi2 + ai2 * br2
                        work_re[b, k] = pr2
                        work_im[b, k] = pi2
                        work_re[b, rev2] = pr1
                        work_im[b, rev2] = pi1
                    elif rev2 == k:
                        ar3: f32 = work_re[b, k]
                        ai3: f32 = work_im[b, k]
                        br3: f32 = b_fft_re[k]
                        bi3: f32 = b_fft_im[k]
                        work_re[b, k] = ar3 * br3 - ai3 * bi3
                        work_im[b, k] = ar3 * bi3 + ai3 * br3
            # 4. Inverse M-point Radix-2 FFT
            for q in range(0, n_quads):
                base0: i64 = q * 4
                if base0 + 3 < m_len:
                    w0r: f32 = work_re[b, base0]
                    w0i: f32 = work_im[b, base0]
                    w1r: f32 = work_re[b, base0 + 1]
                    w1i: f32 = work_im[b, base0 + 1]
                    w2r: f32 = work_re[b, base0 + 2]
                    w2i: f32 = work_im[b, base0 + 2]
                    w3r: f32 = work_re[b, base0 + 3]
                    w3i: f32 = work_im[b, base0 + 3]
                    t0r: f32 = w0r + w1r
                    t0i: f32 = w0i + w1i
                    t1r: f32 = w0r - w1r
                    t1i: f32 = w0i - w1i
                    t2r: f32 = w2r + w3r
                    t2i: f32 = w2i + w3i
                    t3r: f32 = w2r - w3r
                    t3i: f32 = w2i - w3i
                    work_re[b, base0] = t0r + t2r
                    work_im[b, base0] = t0i + t2i
                    work_re[b, base0 + 2] = t0r - t2r
                    work_im[b, base0 + 2] = t0i - t2i
                    work_re[b, base0 + 1] = t1r - t3i
                    work_im[b, base0 + 1] = t1i + t3r
                    work_re[b, base0 + 3] = t1r + t3i
                    work_im[b, base0 + 3] = t1i - t3r
            for s in range(2, log2_m):
                half: i64 = 1 << s
                step: i64 = half * 2
                n_blocks: i64 = m_len >> (s + 1)
                if half + half <= m_len:
                    for blk in range(0, n_blocks):
                        base: i64 = blk * step
                        base_hi: i64 = base + half
                        if base >= 0 and base + half <= m_len and base_hi >= 0 and base_hi + half <= m_len:
                            for j in range(0, half):
                                c: f32 = cos_tw[half + j]
                                sn: f32 = sin_tw[half + j]
                                br: f32 = work_re[b, base_hi + j]
                                bi: f32 = work_im[b, base_hi + j]
                                vr: f32 = br * c - bi * sn
                                vi: f32 = bi * c + br * sn
                                ar: f32 = work_re[b, base + j]
                                ai: f32 = work_im[b, base + j]
                                work_re[b, base + j] = ar + vr
                                work_im[b, base + j] = ai + vi
                                work_re[b, base_hi + j] = ar - vr
                                work_im[b, base_hi + j] = ai - vi
            # 5. Chirp demodulation & write real output (conjugating when even)
            if is_even != 0:
                for k in range(0, core_len):
                    idx2: i64 = k * 2
                    if k < m_len and idx2 + 1 < n:
                        vr: f32 = work_re[b, k]
                        vi: f32 = work_im[b, k]
                        cr: f32 = chirp_re[k]
                        ci: f32 = chirp_im[k]
                        out[b, idx2] = vr * cr - vi * ci
                        out[b, idx2 + 1] = -(vr * ci + vi * cr)
            else:
                for k in range(0, core_len):
                    if k < m_len and k < n:
                        vr: f32 = work_re[b, k]
                        vi: f32 = work_im[b, k]
                        cr: f32 = chirp_re[k]
                        ci: f32 = chirp_im[k]
                        out[b, k] = vr * cr - vi * ci
        return batch

    return stdlib_irfft_bluestein_f32


@lru_cache(maxsize=1)
def get_stft_radix2_f32() -> Any:
    @verified
    def stdlib_stft_radix2_f32(
        samples: Slice[f32],
        window: Slice[f32],
        cos_tw: Slice[f32],
        sin_tw: Slice[f32],
        hop_length: i64,
        pad: i64,
        log2_h: i64,
        out_re: MutSlice2D[f32],
        out_im: MutSlice2D[f32],
    ) -> i64:
        requires(len(samples) >= 1)
        requires(len(samples) <= 50000000)
        requires(len(window) >= 16)
        requires(len(window) <= 4096)
        requires(len(cos_tw) == len(window))
        requires(len(sin_tw) == len(window))
        requires(hop_length >= 1)
        requires(hop_length <= 65536)
        requires(pad >= 0)
        requires(pad <= 4096)
        requires(log2_h >= 3)
        requires(log2_h <= 11)
        requires(rows(out_re) >= 1)
        requires(rows(out_re) <= 1000000)
        requires(cols(out_re) >= 9)
        requires(cols(out_re) <= 2049)
        requires(rows(out_im) == rows(out_re))
        requires(cols(out_im) == cols(out_re))
        requires(finite(samples))
        requires(finite(window))
        requires(finite(cos_tw))
        requires(finite(sin_tw))
        ensures(result >= 1)
        n_sig: i64 = len(samples)
        n_fft: i64 = len(window)
        h: i64 = cols(out_re) - 1
        n_frames: i64 = rows(out_re)
        brev: LocalArray[i32, 2048] = local_array(i32, 2048)
        shift: i64 = 11 - log2_h
        for k in range(0, h):
            r: i64 = bitrev(k, 11) >> shift
            if r < 0:
                r = 0
            if r >= h:
                r = h - 1
            brev[k] = i32(r)
        n_quads: i64 = h >> 2
        half_h: i64 = h >> 1
        half_f: f32 = f32(0.5)
        for f in prange(0, n_frames):
            f_start: i64 = f * hop_length - pad
            done_load: i64 = 0
            if f_start >= 0:
                if f_start + n_fft <= n_sig:
                    # Interior frame fast path: zero reflect-padding branches!
                    for q in range(0, n_quads):
                        base0: i64 = q * 4
                        if base0 + 3 < h:
                            j0: i64 = i64(brev[base0]) * 2
                            j1: i64 = i64(brev[base0 + 1]) * 2
                            j2: i64 = i64(brev[base0 + 2]) * 2
                            j3: i64 = i64(brev[base0 + 3]) * 2
                            if j0 < 0:
                                j0 = 0
                            if j0 + 1 >= n_fft:
                                j0 = 0
                            if j1 < 0:
                                j1 = 0
                            if j1 + 1 >= n_fft:
                                j1 = 0
                            if j2 < 0:
                                j2 = 0
                            if j2 + 1 >= n_fft:
                                j2 = 0
                            if j3 < 0:
                                j3 = 0
                            if j3 + 1 >= n_fft:
                                j3 = 0
                            x0r: f32 = samples[f_start + j0] * window[j0]
                            x0i: f32 = samples[f_start + j0 + 1] * window[j0 + 1]
                            x1r: f32 = samples[f_start + j1] * window[j1]
                            x1i: f32 = samples[f_start + j1 + 1] * window[j1 + 1]
                            x2r: f32 = samples[f_start + j2] * window[j2]
                            x2i: f32 = samples[f_start + j2 + 1] * window[j2 + 1]
                            x3r: f32 = samples[f_start + j3] * window[j3]
                            x3i: f32 = samples[f_start + j3 + 1] * window[j3 + 1]
                            t0r: f32 = x0r + x1r
                            t0i: f32 = x0i + x1i
                            t1r: f32 = x0r - x1r
                            t1i: f32 = x0i - x1i
                            t2r: f32 = x2r + x3r
                            t2i: f32 = x2i + x3i
                            t3r: f32 = x2r - x3r
                            t3i: f32 = x2i - x3i
                            out_re[f, base0] = t0r + t2r
                            out_im[f, base0] = t0i + t2i
                            out_re[f, base0 + 2] = t0r - t2r
                            out_im[f, base0 + 2] = t0i - t2i
                            out_re[f, base0 + 1] = t1r + t3i
                            out_im[f, base0 + 1] = t1i - t3r
                            out_re[f, base0 + 3] = t1r - t3i
                            out_im[f, base0 + 3] = t1i + t3r
                    done_load = 1
            if done_load == 0:
                # Boundary frame: fused virtual reflect-padding + window + bit-reversed pack
                for k in range(0, h):
                    rev: i64 = i64(brev[k])
                    if rev >= 0 and rev < h:
                        j_e: i64 = k * 2
                        j_o: i64 = j_e + 1
                        if j_o < n_fft:
                            se: i64 = f_start + j_e
                            if n_sig <= 1:
                                se = 0
                            elif se < 0 or se >= n_sig:
                                per_e: i64 = 2 * (n_sig - 1)
                                re_m: i64 = se % per_e
                                if re_m < 0:
                                    re_m = re_m + per_e
                                if re_m >= n_sig:
                                    re_m = per_e - re_m
                                se = re_m
                            if se < 0:
                                se = 0
                            if se >= n_sig:
                                se = n_sig - 1
                            so: i64 = f_start + j_o
                            if n_sig <= 1:
                                so = 0
                            elif so < 0 or so >= n_sig:
                                per_o: i64 = 2 * (n_sig - 1)
                                ro_m: i64 = so % per_o
                                if ro_m < 0:
                                    ro_m = ro_m + per_o
                                if ro_m >= n_sig:
                                    ro_m = per_o - ro_m
                                so = ro_m
                            if so < 0:
                                so = 0
                            if so >= n_sig:
                                so = n_sig - 1
                            out_re[f, rev] = samples[se] * window[j_e]
                            out_im[f, rev] = samples[so] * window[j_o]
                for q in range(0, n_quads):
                    base0: i64 = q * 4
                    if base0 + 3 < h:
                        w0r: f32 = out_re[f, base0]
                        w0i: f32 = out_im[f, base0]
                        w1r: f32 = out_re[f, base0 + 1]
                        w1i: f32 = out_im[f, base0 + 1]
                        w2r: f32 = out_re[f, base0 + 2]
                        w2i: f32 = out_im[f, base0 + 2]
                        w3r: f32 = out_re[f, base0 + 3]
                        w3i: f32 = out_im[f, base0 + 3]
                        t0r: f32 = w0r + w1r
                        t0i: f32 = w0i + w1i
                        t1r: f32 = w0r - w1r
                        t1i: f32 = w0i - w1i
                        t2r: f32 = w2r + w3r
                        t2i: f32 = w2i + w3i
                        t3r: f32 = w2r - w3r
                        t3i: f32 = w2i - w3i
                        out_re[f, base0] = t0r + t2r
                        out_im[f, base0] = t0i + t2i
                        out_re[f, base0 + 2] = t0r - t2r
                        out_im[f, base0 + 2] = t0i - t2i
                        out_re[f, base0 + 1] = t1r + t3i
                        out_im[f, base0 + 1] = t1i - t3r
                        out_re[f, base0 + 3] = t1r - t3i
                        out_im[f, base0 + 3] = t1i + t3r
            for s in range(2, log2_h):
                half: i64 = 1 << s
                step: i64 = half * 2
                n_blocks: i64 = h >> (s + 1)
                if half + half <= h and half + half <= n_fft:
                    for blk in range(0, n_blocks):
                        base: i64 = blk * step
                        base_hi: i64 = base + half
                        if base >= 0 and base + half <= h and base_hi >= 0 and base_hi + half <= h:
                            for j in range(0, half):
                                c: f32 = cos_tw[half + j]
                                sn: f32 = sin_tw[half + j]
                                br: f32 = out_re[f, base_hi + j]
                                bi: f32 = out_im[f, base_hi + j]
                                vr: f32 = br * c + bi * sn
                                vi: f32 = bi * c - br * sn
                                ar: f32 = out_re[f, base + j]
                                ai: f32 = out_im[f, base + j]
                                out_re[f, base + j] = ar + vr
                                out_im[f, base + j] = ai + vi
                                out_re[f, base_hi + j] = ar - vr
                                out_im[f, base_hi + j] = ai - vi
            z0r: f32 = out_re[f, 0]
            z0i: f32 = out_im[f, 0]
            out_re[f, 0] = z0r + z0i
            out_im[f, 0] = f32(0.0)
            out_re[f, h] = z0r - z0i
            out_im[f, h] = f32(0.0)
            for k in range(1, half_h + 1):
                hk: i64 = h - k
                twk: i64 = h + k
                if k < h and hk >= 1 and hk < h and twk < n_fft:
                    zkr: f32 = out_re[f, k]
                    zki: f32 = out_im[f, k]
                    zhr: f32 = out_re[f, hk]
                    zhi: f32 = out_im[f, hk]
                    er: f32 = half_f * (zkr + zhr)
                    ei: f32 = half_f * (zki - zhi)
                    or_: f32 = half_f * (zki + zhi)
                    oi: f32 = half_f * (zhr - zkr)
                    ck: f32 = cos_tw[twk]
                    sk: f32 = sin_tw[twk]
                    tr: f32 = ck * or_ + sk * oi
                    ti: f32 = ck * oi - sk * or_
                    out_re[f, k] = er + tr
                    out_im[f, k] = ei + ti
                    out_re[f, hk] = er - tr
                    out_im[f, hk] = ti - ei
        return n_frames

    return stdlib_stft_radix2_f32


@lru_cache(maxsize=1)
def get_stft_power_radix2_f32() -> Any:
    @verified
    def stdlib_stft_power_radix2_f32(
        samples: Slice[f32],
        window: Slice[f32],
        cos_tw: Slice[f32],
        sin_tw: Slice[f32],
        hop_length: i64,
        pad: i64,
        log2_h: i64,
        work_im: MutSlice2D[f32],
        out_power: MutSlice2D[f32],
    ) -> i64:
        requires(len(samples) >= 1)
        requires(len(samples) <= 50000000)
        requires(len(window) >= 16)
        requires(len(window) <= 4096)
        requires(len(cos_tw) == len(window))
        requires(len(sin_tw) == len(window))
        requires(hop_length >= 1)
        requires(hop_length <= 65536)
        requires(pad >= 0)
        requires(pad <= 4096)
        requires(log2_h >= 3)
        requires(log2_h <= 11)
        requires(rows(out_power) >= 1)
        requires(rows(out_power) <= 1000000)
        requires(cols(out_power) >= 9)
        requires(cols(out_power) <= 2049)
        requires(rows(work_im) == rows(out_power))
        requires(cols(work_im) == cols(out_power) - 1)
        requires(finite(samples))
        requires(finite(window))
        requires(finite(cos_tw))
        requires(finite(sin_tw))
        ensures(result >= 1)
        n_sig: i64 = len(samples)
        n_fft: i64 = len(window)
        h: i64 = cols(out_power) - 1
        n_frames: i64 = rows(out_power)
        brev: LocalArray[i32, 2048] = local_array(i32, 2048)
        shift: i64 = 11 - log2_h
        for k in range(0, h):
            r: i64 = bitrev(k, 11) >> shift
            if r < 0:
                r = 0
            if r >= h:
                r = h - 1
            brev[k] = i32(r)
        n_quads: i64 = h >> 2
        half_h: i64 = h >> 1
        half_f: f32 = f32(0.5)
        for f in prange(0, n_frames):
            f_start: i64 = f * hop_length - pad
            done_load: i64 = 0
            if f_start >= 0:
                if f_start + n_fft <= n_sig:
                    for q in range(0, n_quads):
                        base0: i64 = q * 4
                        if base0 + 3 < h:
                            j0: i64 = i64(brev[base0]) * 2
                            j1: i64 = i64(brev[base0 + 1]) * 2
                            j2: i64 = i64(brev[base0 + 2]) * 2
                            j3: i64 = i64(brev[base0 + 3]) * 2
                            if j0 < 0:
                                j0 = 0
                            if j0 + 1 >= n_fft:
                                j0 = 0
                            if j1 < 0:
                                j1 = 0
                            if j1 + 1 >= n_fft:
                                j1 = 0
                            if j2 < 0:
                                j2 = 0
                            if j2 + 1 >= n_fft:
                                j2 = 0
                            if j3 < 0:
                                j3 = 0
                            if j3 + 1 >= n_fft:
                                j3 = 0
                            x0r: f32 = samples[f_start + j0] * window[j0]
                            x0i: f32 = samples[f_start + j0 + 1] * window[j0 + 1]
                            x1r: f32 = samples[f_start + j1] * window[j1]
                            x1i: f32 = samples[f_start + j1 + 1] * window[j1 + 1]
                            x2r: f32 = samples[f_start + j2] * window[j2]
                            x2i: f32 = samples[f_start + j2 + 1] * window[j2 + 1]
                            x3r: f32 = samples[f_start + j3] * window[j3]
                            x3i: f32 = samples[f_start + j3 + 1] * window[j3 + 1]
                            t0r: f32 = x0r + x1r
                            t0i: f32 = x0i + x1i
                            t1r: f32 = x0r - x1r
                            t1i: f32 = x0i - x1i
                            t2r: f32 = x2r + x3r
                            t2i: f32 = x2i + x3i
                            t3r: f32 = x2r - x3r
                            t3i: f32 = x2i - x3i
                            out_power[f, base0] = t0r + t2r
                            work_im[f, base0] = t0i + t2i
                            out_power[f, base0 + 2] = t0r - t2r
                            work_im[f, base0 + 2] = t0i - t2i
                            out_power[f, base0 + 1] = t1r + t3i
                            work_im[f, base0 + 1] = t1i - t3r
                            out_power[f, base0 + 3] = t1r - t3i
                            work_im[f, base0 + 3] = t1i + t3r
                    done_load = 1
            if done_load == 0:
                for k in range(0, h):
                    rev: i64 = i64(brev[k])
                    if rev >= 0 and rev < h:
                        j_e: i64 = k * 2
                        j_o: i64 = j_e + 1
                        if j_o < n_fft:
                            se: i64 = f_start + j_e
                            if n_sig <= 1:
                                se = 0
                            elif se < 0 or se >= n_sig:
                                per_e: i64 = 2 * (n_sig - 1)
                                re_m: i64 = se % per_e
                                if re_m < 0:
                                    re_m = re_m + per_e
                                if re_m >= n_sig:
                                    re_m = per_e - re_m
                                se = re_m
                            if se < 0:
                                se = 0
                            if se >= n_sig:
                                se = n_sig - 1
                            so: i64 = f_start + j_o
                            if n_sig <= 1:
                                so = 0
                            elif so < 0 or so >= n_sig:
                                per_o: i64 = 2 * (n_sig - 1)
                                ro_m: i64 = so % per_o
                                if ro_m < 0:
                                    ro_m = ro_m + per_o
                                if ro_m >= n_sig:
                                    ro_m = per_o - ro_m
                                so = ro_m
                            if so < 0:
                                so = 0
                            if so >= n_sig:
                                so = n_sig - 1
                            out_power[f, rev] = samples[se] * window[j_e]
                            work_im[f, rev] = samples[so] * window[j_o]
                for q in range(0, n_quads):
                    base0: i64 = q * 4
                    if base0 + 3 < h:
                        w0r: f32 = out_power[f, base0]
                        w0i: f32 = work_im[f, base0]
                        w1r: f32 = out_power[f, base0 + 1]
                        w1i: f32 = work_im[f, base0 + 1]
                        w2r: f32 = out_power[f, base0 + 2]
                        w2i: f32 = work_im[f, base0 + 2]
                        w3r: f32 = out_power[f, base0 + 3]
                        w3i: f32 = work_im[f, base0 + 3]
                        t0r: f32 = w0r + w1r
                        t0i: f32 = w0i + w1i
                        t1r: f32 = w0r - w1r
                        t1i: f32 = w0i - w1i
                        t2r: f32 = w2r + w3r
                        t2i: f32 = w2i + w3i
                        t3r: f32 = w2r - w3r
                        t3i: f32 = w2i - w3i
                        out_power[f, base0] = t0r + t2r
                        work_im[f, base0] = t0i + t2i
                        out_power[f, base0 + 2] = t0r - t2r
                        work_im[f, base0 + 2] = t0i - t2i
                        out_power[f, base0 + 1] = t1r + t3i
                        work_im[f, base0 + 1] = t1i - t3r
                        out_power[f, base0 + 3] = t1r - t3i
                        work_im[f, base0 + 3] = t1i + t3r
            for s in range(2, log2_h):
                half: i64 = 1 << s
                step: i64 = half * 2
                n_blocks: i64 = h >> (s + 1)
                if half + half <= h and half + half <= n_fft:
                    for blk in range(0, n_blocks):
                        base: i64 = blk * step
                        base_hi: i64 = base + half
                        if base >= 0 and base + half <= h and base_hi >= 0 and base_hi + half <= h:
                            for j in range(0, half):
                                c: f32 = cos_tw[half + j]
                                sn: f32 = sin_tw[half + j]
                                br: f32 = out_power[f, base_hi + j]
                                bi: f32 = work_im[f, base_hi + j]
                                vr: f32 = br * c + bi * sn
                                vi: f32 = bi * c - br * sn
                                ar: f32 = out_power[f, base + j]
                                ai: f32 = work_im[f, base + j]
                                out_power[f, base + j] = ar + vr
                                work_im[f, base + j] = ai + vi
                                out_power[f, base_hi + j] = ar - vr
                                work_im[f, base_hi + j] = ai - vi
            # Fused real-FFT unpack -> power = re^2 + im^2 in-place
            z0r: f32 = out_power[f, 0]
            z0i: f32 = work_im[f, 0]
            dc: f32 = z0r + z0i
            nyq: f32 = z0r - z0i
            out_power[f, 0] = dc * dc
            out_power[f, h] = nyq * nyq
            for k in range(1, half_h + 1):
                hk: i64 = h - k
                twk: i64 = h + k
                if k < h and hk >= 1 and hk < h and twk < n_fft:
                    zkr: f32 = out_power[f, k]
                    zki: f32 = work_im[f, k]
                    zhr: f32 = out_power[f, hk]
                    zhi: f32 = work_im[f, hk]
                    er: f32 = half_f * (zkr + zhr)
                    ei: f32 = half_f * (zki - zhi)
                    or_: f32 = half_f * (zki + zhi)
                    oi: f32 = half_f * (zhr - zkr)
                    ck: f32 = cos_tw[twk]
                    sk: f32 = sin_tw[twk]
                    tr: f32 = ck * or_ + sk * oi
                    ti: f32 = ck * oi - sk * or_
                    rk1: f32 = er + tr
                    ik1: f32 = ei + ti
                    rk2: f32 = er - tr
                    ik2: f32 = ti - ei
                    out_power[f, k] = rk1 * rk1 + ik1 * ik1
                    out_power[f, hk] = rk2 * rk2 + ik2 * ik2
        return n_frames

    return stdlib_stft_power_radix2_f32


@lru_cache(maxsize=1)
def get_stft_bluestein_f32() -> Any:
    @verified
    def stdlib_stft_bluestein_f32(
        samples: Slice[f32],
        window: Slice[f32],
        chirp_re: Slice[f32],
        chirp_im: Slice[f32],
        b_fft_re: Slice[f32],
        b_fft_im: Slice[f32],
        cos_tw: Slice[f32],
        sin_tw: Slice[f32],
        unpack_cos: Slice[f32],
        unpack_sin: Slice[f32],
        hop_length: i64,
        pad: i64,
        frame_offset: i64,
        is_even: i64,
        log2_m: i64,
        work_re: MutSlice2D[f32],
        work_im: MutSlice2D[f32],
        out_re: MutSlice2D[f32],
        out_im: MutSlice2D[f32],
    ) -> i64:
        requires(len(samples) >= 1)
        requires(len(samples) <= 50000000)
        requires(len(window) >= 16)
        requires(len(window) <= 4096)
        requires(len(chirp_re) >= 8)
        requires(len(chirp_re) <= 4096)
        requires(len(chirp_im) == len(chirp_re))
        requires(len(b_fft_re) >= 16)
        requires(len(b_fft_re) <= 8192)
        requires(len(b_fft_im) == len(b_fft_re))
        requires(len(cos_tw) == len(b_fft_re))
        requires(len(sin_tw) == len(b_fft_re))
        requires(len(unpack_cos) == cols(out_re))
        requires(len(unpack_sin) == cols(out_re))
        requires(hop_length >= 1)
        requires(hop_length <= 65536)
        requires(pad >= 0)
        requires(pad <= 4096)
        requires(frame_offset >= 0)
        requires(frame_offset <= 1000000)
        requires(log2_m >= 4)
        requires(log2_m <= 13)
        requires(rows(out_re) >= 1)
        requires(rows(out_re) <= 1000000)
        requires(cols(out_re) >= 9)
        requires(cols(out_re) <= 2049)
        requires(rows(out_im) == rows(out_re))
        requires(cols(out_im) == cols(out_re))
        requires(rows(work_re) == rows(out_re))
        requires(cols(work_re) == len(b_fft_re))
        requires(rows(work_im) == rows(out_re))
        requires(cols(work_im) == len(b_fft_re))
        requires(finite(samples))
        requires(finite(window))
        requires(finite(chirp_re))
        requires(finite(chirp_im))
        requires(finite(b_fft_re))
        requires(finite(b_fft_im))
        requires(finite(cos_tw))
        requires(finite(sin_tw))
        requires(finite(unpack_cos))
        requires(finite(unpack_sin))
        ensures(result >= 1)
        n_sig: i64 = len(samples)
        n_fft: i64 = len(window)
        core_len: i64 = len(chirp_re)
        m_len: i64 = len(b_fft_re)
        n_frames: i64 = rows(out_re)
        n_bins: i64 = cols(out_re)
        brev: LocalArray[i32, 8192] = local_array(i32, 8192)
        shift: i64 = 13 - log2_m
        for k in range(0, m_len):
            r: i64 = bitrev(k, 13) >> shift
            if r < 0:
                r = 0
            if r >= m_len:
                r = m_len - 1
            brev[k] = i32(r)
        n_quads: i64 = m_len >> 2
        half_f: f32 = f32(0.5)
        for f in prange(0, n_frames):
            f_start: i64 = (frame_offset + f) * hop_length - pad
            done_load: i64 = 0
            if is_even != 0 and f_start >= 0 and f_start + n_fft <= n_sig:
                # Interior even-N fast path: fuse bit-rev load + window + chirp + Radix-4 Stage 0+1
                for q in range(0, n_quads):
                    base0: i64 = q * 4
                    if base0 + 3 < m_len:
                        k0: i64 = i64(brev[base0])
                        k1: i64 = i64(brev[base0 + 1])
                        k2: i64 = i64(brev[base0 + 2])
                        k3: i64 = i64(brev[base0 + 3])
                        w0r: f32 = f32(0.0)
                        w0i: f32 = f32(0.0)
                        if k0 >= 0 and k0 < core_len:
                            j0: i64 = k0 * 2
                            if j0 + 1 < n_fft:
                                xr0: f32 = samples[f_start + j0] * window[j0]
                                xi0: f32 = samples[f_start + j0 + 1] * window[j0 + 1]
                                cr0: f32 = chirp_re[k0]
                                ci0: f32 = chirp_im[k0]
                                w0r = xr0 * cr0 - xi0 * ci0
                                w0i = xr0 * ci0 + xi0 * cr0
                        w1r: f32 = f32(0.0)
                        w1i: f32 = f32(0.0)
                        if k1 >= 0 and k1 < core_len:
                            j1: i64 = k1 * 2
                            if j1 + 1 < n_fft:
                                xr1: f32 = samples[f_start + j1] * window[j1]
                                xi1: f32 = samples[f_start + j1 + 1] * window[j1 + 1]
                                cr1: f32 = chirp_re[k1]
                                ci1: f32 = chirp_im[k1]
                                w1r = xr1 * cr1 - xi1 * ci1
                                w1i = xr1 * ci1 + xi1 * cr1
                        w2r: f32 = f32(0.0)
                        w2i: f32 = f32(0.0)
                        if k2 >= 0 and k2 < core_len:
                            j2: i64 = k2 * 2
                            if j2 + 1 < n_fft:
                                xr2: f32 = samples[f_start + j2] * window[j2]
                                xi2: f32 = samples[f_start + j2 + 1] * window[j2 + 1]
                                cr2: f32 = chirp_re[k2]
                                ci2: f32 = chirp_im[k2]
                                w2r = xr2 * cr2 - xi2 * ci2
                                w2i = xr2 * ci2 + xi2 * cr2
                        w3r: f32 = f32(0.0)
                        w3i: f32 = f32(0.0)
                        if k3 >= 0 and k3 < core_len:
                            j3: i64 = k3 * 2
                            if j3 + 1 < n_fft:
                                xr3: f32 = samples[f_start + j3] * window[j3]
                                xi3: f32 = samples[f_start + j3 + 1] * window[j3 + 1]
                                cr3: f32 = chirp_re[k3]
                                ci3: f32 = chirp_im[k3]
                                w3r = xr3 * cr3 - xi3 * ci3
                                w3i = xr3 * ci3 + xi3 * cr3
                        t0r: f32 = w0r + w1r
                        t0i: f32 = w0i + w1i
                        t1r: f32 = w0r - w1r
                        t1i: f32 = w0i - w1i
                        t2r: f32 = w2r + w3r
                        t2i: f32 = w2i + w3i
                        t3r: f32 = w2r - w3r
                        t3i: f32 = w2i - w3i
                        work_re[f, base0] = t0r + t2r
                        work_im[f, base0] = t0i + t2i
                        work_re[f, base0 + 2] = t0r - t2r
                        work_im[f, base0 + 2] = t0i - t2i
                        work_re[f, base0 + 1] = t1r + t3i
                        work_im[f, base0 + 1] = t1i - t3r
                        work_re[f, base0 + 3] = t1r - t3i
                        work_im[f, base0 + 3] = t1i + t3r
                done_load = 1
            if done_load == 0:
                if f_start >= 0 and f_start + n_fft <= n_sig:
                    for k in range(0, m_len):
                        rev: i64 = i64(brev[k])
                        if rev >= 0 and rev < m_len:
                            if k < core_len and k < n_fft:
                                cr: f32 = chirp_re[k]
                                ci: f32 = chirp_im[k]
                                xv: f32 = samples[f_start + k] * window[k]
                                work_re[f, rev] = xv * cr
                                work_im[f, rev] = xv * ci
                            else:
                                work_re[f, rev] = f32(0.0)
                                work_im[f, rev] = f32(0.0)
                else:
                    for k in range(0, m_len):
                        rev: i64 = i64(brev[k])
                        if rev >= 0 and rev < m_len:
                            if k < core_len:
                                cr: f32 = chirp_re[k]
                                ci: f32 = chirp_im[k]
                                if is_even != 0:
                                    idx2: i64 = k * 2
                                    if idx2 + 1 < n_fft:
                                        se: i64 = f_start + idx2
                                        if n_sig <= 1:
                                            se = 0
                                        elif se < 0 or se >= n_sig:
                                            pe: i64 = 2 * (n_sig - 1)
                                            rme: i64 = se % pe
                                            if rme < 0:
                                                rme = rme + pe
                                            if rme >= n_sig:
                                                rme = pe - rme
                                            se = rme
                                        if se < 0:
                                            se = 0
                                        if se >= n_sig:
                                            se = n_sig - 1
                                        so: i64 = f_start + idx2 + 1
                                        if n_sig <= 1:
                                            so = 0
                                        elif so < 0 or so >= n_sig:
                                            po: i64 = 2 * (n_sig - 1)
                                            rmo: i64 = so % po
                                            if rmo < 0:
                                                rmo = rmo + po
                                            if rmo >= n_sig:
                                                rmo = po - rmo
                                            so = rmo
                                        if so < 0:
                                            so = 0
                                        if so >= n_sig:
                                            so = n_sig - 1
                                        xr: f32 = samples[se] * window[idx2]
                                        xi: f32 = samples[so] * window[idx2 + 1]
                                        work_re[f, rev] = xr * cr - xi * ci
                                        work_im[f, rev] = xr * ci + xi * cr
                                    else:
                                        work_re[f, rev] = f32(0.0)
                                        work_im[f, rev] = f32(0.0)
                                else:
                                    if k < n_fft:
                                        sk_idx: i64 = f_start + k
                                        if n_sig <= 1:
                                            sk_idx = 0
                                        elif sk_idx < 0 or sk_idx >= n_sig:
                                            pk: i64 = 2 * (n_sig - 1)
                                            rmk: i64 = sk_idx % pk
                                            if rmk < 0:
                                                rmk = rmk + pk
                                            if rmk >= n_sig:
                                                rmk = pk - rmk
                                            sk_idx = rmk
                                        if sk_idx < 0:
                                            sk_idx = 0
                                        if sk_idx >= n_sig:
                                            sk_idx = n_sig - 1
                                        xv: f32 = samples[sk_idx] * window[k]
                                        work_re[f, rev] = xv * cr
                                        work_im[f, rev] = xv * ci
                                    else:
                                        work_re[f, rev] = f32(0.0)
                                        work_im[f, rev] = f32(0.0)
                            else:
                                work_re[f, rev] = f32(0.0)
                                work_im[f, rev] = f32(0.0)
                # Forward M-point Radix-4 Stage 0+1 for boundary/odd frames
                for q in range(0, n_quads):
                    base0: i64 = q * 4
                    if base0 + 3 < m_len:
                        w0r: f32 = work_re[f, base0]
                        w0i: f32 = work_im[f, base0]
                        w1r: f32 = work_re[f, base0 + 1]
                        w1i: f32 = work_im[f, base0 + 1]
                        w2r: f32 = work_re[f, base0 + 2]
                        w2i: f32 = work_im[f, base0 + 2]
                        w3r: f32 = work_re[f, base0 + 3]
                        w3i: f32 = work_im[f, base0 + 3]
                        t0r: f32 = w0r + w1r
                        t0i: f32 = w0i + w1i
                        t1r: f32 = w0r - w1r
                        t1i: f32 = w0i - w1i
                        t2r: f32 = w2r + w3r
                        t2i: f32 = w2i + w3i
                        t3r: f32 = w2r - w3r
                        t3i: f32 = w2i - w3i
                        work_re[f, base0] = t0r + t2r
                        work_im[f, base0] = t0i + t2i
                        work_re[f, base0 + 2] = t0r - t2r
                        work_im[f, base0 + 2] = t0i - t2i
                        work_re[f, base0 + 1] = t1r + t3i
                        work_im[f, base0 + 1] = t1i - t3r
                        work_re[f, base0 + 3] = t1r - t3i
                        work_im[f, base0 + 3] = t1i + t3r
            for s in range(2, log2_m):
                half: i64 = 1 << s
                step: i64 = half * 2
                n_blocks: i64 = m_len >> (s + 1)
                if half + half <= m_len:
                    for blk in range(0, n_blocks):
                        base: i64 = blk * step
                        base_hi: i64 = base + half
                        if base >= 0 and base + half <= m_len and base_hi >= 0 and base_hi + half <= m_len:
                            for j in range(0, half):
                                c: f32 = cos_tw[half + j]
                                sn: f32 = sin_tw[half + j]
                                br: f32 = work_re[f, base_hi + j]
                                bi: f32 = work_im[f, base_hi + j]
                                vr: f32 = br * c + bi * sn
                                vi: f32 = bi * c - br * sn
                                ar: f32 = work_re[f, base + j]
                                ai: f32 = work_im[f, base + j]
                                work_re[f, base + j] = ar + vr
                                work_im[f, base + j] = ai + vi
                                work_re[f, base_hi + j] = ar - vr
                                work_im[f, base_hi + j] = ai - vi
            # Pointwise multiply by B_fft + in-place bitrev swap
            for k in range(0, m_len):
                rev2: i64 = i64(brev[k])
                if rev2 >= 0 and rev2 < m_len:
                    if rev2 > k:
                        ar1: f32 = work_re[f, k]
                        ai1: f32 = work_im[f, k]
                        br1: f32 = b_fft_re[k]
                        bi1: f32 = b_fft_im[k]
                        pr1: f32 = ar1 * br1 - ai1 * bi1
                        pi1: f32 = ar1 * bi1 + ai1 * br1
                        ar2: f32 = work_re[f, rev2]
                        ai2: f32 = work_im[f, rev2]
                        br2: f32 = b_fft_re[rev2]
                        bi2: f32 = b_fft_im[rev2]
                        pr2: f32 = ar2 * br2 - ai2 * bi2
                        pi2: f32 = ar2 * bi2 + ai2 * br2
                        work_re[f, k] = pr2
                        work_im[f, k] = pi2
                        work_re[f, rev2] = pr1
                        work_im[f, rev2] = pi1
                    elif rev2 == k:
                        ar3: f32 = work_re[f, k]
                        ai3: f32 = work_im[f, k]
                        br3: f32 = b_fft_re[k]
                        bi3: f32 = b_fft_im[k]
                        work_re[f, k] = ar3 * br3 - ai3 * bi3
                        work_im[f, k] = ar3 * bi3 + ai3 * br3
            # Inverse M-point FFT
            for q in range(0, n_quads):
                base0: i64 = q * 4
                if base0 + 3 < m_len:
                    w0r: f32 = work_re[f, base0]
                    w0i: f32 = work_im[f, base0]
                    w1r: f32 = work_re[f, base0 + 1]
                    w1i: f32 = work_im[f, base0 + 1]
                    w2r: f32 = work_re[f, base0 + 2]
                    w2i: f32 = work_im[f, base0 + 2]
                    w3r: f32 = work_re[f, base0 + 3]
                    w3i: f32 = work_im[f, base0 + 3]
                    t0r: f32 = w0r + w1r
                    t0i: f32 = w0i + w1i
                    t1r: f32 = w0r - w1r
                    t1i: f32 = w0i - w1i
                    t2r: f32 = w2r + w3r
                    t2i: f32 = w2i + w3i
                    t3r: f32 = w2r - w3r
                    t3i: f32 = w2i - w3i
                    work_re[f, base0] = t0r + t2r
                    work_im[f, base0] = t0i + t2i
                    work_re[f, base0 + 2] = t0r - t2r
                    work_im[f, base0 + 2] = t0i - t2i
                    work_re[f, base0 + 1] = t1r - t3i
                    work_im[f, base0 + 1] = t1i + t3r
                    work_re[f, base0 + 3] = t1r + t3i
                    work_im[f, base0 + 3] = t1i - t3r
            for s in range(2, log2_m):
                half: i64 = 1 << s
                step: i64 = half * 2
                n_blocks: i64 = m_len >> (s + 1)
                if half + half <= m_len:
                    for blk in range(0, n_blocks):
                        base: i64 = blk * step
                        base_hi: i64 = base + half
                        if base >= 0 and base + half <= m_len and base_hi >= 0 and base_hi + half <= m_len:
                            for j in range(0, half):
                                c: f32 = cos_tw[half + j]
                                sn: f32 = sin_tw[half + j]
                                br: f32 = work_re[f, base_hi + j]
                                bi: f32 = work_im[f, base_hi + j]
                                vr: f32 = br * c - bi * sn
                                vi: f32 = bi * c + br * sn
                                ar: f32 = work_re[f, base + j]
                                ai: f32 = work_im[f, base + j]
                                work_re[f, base + j] = ar + vr
                                work_im[f, base + j] = ai + vi
                                work_re[f, base_hi + j] = ar - vr
                                work_im[f, base_hi + j] = ai - vi
            # Demodulate + unpack into (out_re, out_im)
            if is_even != 0:
                for k in range(0, core_len):
                    if k < m_len:
                        vr: f32 = work_re[f, k]
                        vi: f32 = work_im[f, k]
                        cr: f32 = chirp_re[k]
                        ci: f32 = chirp_im[k]
                        work_re[f, k] = vr * cr - vi * ci
                        work_im[f, k] = vr * ci + vi * cr
                z0r: f32 = work_re[f, 0]
                z0i: f32 = work_im[f, 0]
                out_re[f, 0] = z0r + z0i
                out_im[f, 0] = f32(0.0)
                if core_len < n_bins:
                    out_re[f, core_len] = z0r - z0i
                    out_im[f, core_len] = f32(0.0)
                half_c: i64 = core_len >> 1
                for k in range(1, half_c + 1):
                    hk: i64 = core_len - k
                    if k < n_bins and hk >= 1 and hk < core_len and hk < n_bins and k < m_len and hk < m_len:
                        zkr: f32 = work_re[f, k]
                        zki: f32 = work_im[f, k]
                        zhr: f32 = work_re[f, hk]
                        zhi: f32 = work_im[f, hk]
                        er: f32 = half_f * (zkr + zhr)
                        ei: f32 = half_f * (zki - zhi)
                        or_: f32 = half_f * (zki + zhi)
                        oi: f32 = half_f * (zhr - zkr)
                        ck: f32 = unpack_cos[k]
                        sk: f32 = unpack_sin[k]
                        tr: f32 = ck * or_ + sk * oi
                        ti: f32 = ck * oi - sk * or_
                        out_re[f, k] = er + tr
                        out_im[f, k] = ei + ti
                        out_re[f, hk] = er - tr
                        out_im[f, hk] = ti - ei
            else:
                for k in range(0, n_bins):
                    if k < core_len and k < m_len:
                        vr: f32 = work_re[f, k]
                        vi: f32 = work_im[f, k]
                        cr: f32 = chirp_re[k]
                        ci: f32 = chirp_im[k]
                        out_re[f, k] = vr * cr - vi * ci
                        out_im[f, k] = vr * ci + vi * cr
        return n_frames

    return stdlib_stft_bluestein_f32


@lru_cache(maxsize=1)
def get_stft_power_bluestein_f32() -> Any:
    @verified
    def stdlib_stft_power_bluestein_f32(
        samples: Slice[f32],
        window: Slice[f32],
        chirp_re: Slice[f32],
        chirp_im: Slice[f32],
        b_fft_re: Slice[f32],
        b_fft_im: Slice[f32],
        cos_tw: Slice[f32],
        sin_tw: Slice[f32],
        unpack_cos: Slice[f32],
        unpack_sin: Slice[f32],
        hop_length: i64,
        pad: i64,
        frame_offset: i64,
        is_even: i64,
        log2_m: i64,
        work_re: MutSlice2D[f32],
        work_im: MutSlice2D[f32],
        out_power: MutSlice2D[f32],
    ) -> i64:
        requires(len(samples) >= 1)
        requires(len(samples) <= 50000000)
        requires(len(window) >= 16)
        requires(len(window) <= 4096)
        requires(len(chirp_re) >= 8)
        requires(len(chirp_re) <= 4096)
        requires(len(chirp_im) == len(chirp_re))
        requires(len(b_fft_re) >= 16)
        requires(len(b_fft_re) <= 8192)
        requires(len(b_fft_im) == len(b_fft_re))
        requires(len(cos_tw) == len(b_fft_re))
        requires(len(sin_tw) == len(b_fft_re))
        requires(len(unpack_cos) == cols(out_power))
        requires(len(unpack_sin) == cols(out_power))
        requires(hop_length >= 1)
        requires(hop_length <= 65536)
        requires(pad >= 0)
        requires(pad <= 4096)
        requires(frame_offset >= 0)
        requires(frame_offset <= 1000000)
        requires(log2_m >= 4)
        requires(log2_m <= 13)
        requires(rows(out_power) >= 1)
        requires(rows(out_power) <= 1000000)
        requires(cols(out_power) >= 9)
        requires(cols(out_power) <= 2049)
        requires(rows(work_re) == rows(out_power))
        requires(cols(work_re) == len(b_fft_re))
        requires(rows(work_im) == rows(out_power))
        requires(cols(work_im) == len(b_fft_re))
        requires(finite(samples))
        requires(finite(window))
        requires(finite(chirp_re))
        requires(finite(chirp_im))
        requires(finite(b_fft_re))
        requires(finite(b_fft_im))
        requires(finite(cos_tw))
        requires(finite(sin_tw))
        requires(finite(unpack_cos))
        requires(finite(unpack_sin))
        ensures(result >= 1)
        n_sig: i64 = len(samples)
        n_fft: i64 = len(window)
        core_len: i64 = len(chirp_re)
        m_len: i64 = len(b_fft_re)
        n_frames: i64 = rows(out_power)
        n_bins: i64 = cols(out_power)
        brev: LocalArray[i32, 8192] = local_array(i32, 8192)
        shift: i64 = 13 - log2_m
        for k in range(0, m_len):
            r: i64 = bitrev(k, 13) >> shift
            if r < 0:
                r = 0
            if r >= m_len:
                r = m_len - 1
            brev[k] = i32(r)
        n_quads: i64 = m_len >> 2
        half_f: f32 = f32(0.5)
        for f in prange(0, n_frames):
            f_start: i64 = (frame_offset + f) * hop_length - pad
            done_load: i64 = 0
            if is_even != 0 and f_start >= 0 and f_start + n_fft <= n_sig:
                # Interior even-N fast path: fuse bit-rev load + window + chirp + Radix-4 Stage 0+1
                for q in range(0, n_quads):
                    base0: i64 = q * 4
                    if base0 + 3 < m_len:
                        k0: i64 = i64(brev[base0])
                        k1: i64 = i64(brev[base0 + 1])
                        k2: i64 = i64(brev[base0 + 2])
                        k3: i64 = i64(brev[base0 + 3])
                        w0r: f32 = f32(0.0)
                        w0i: f32 = f32(0.0)
                        if k0 >= 0 and k0 < core_len:
                            j0: i64 = k0 * 2
                            if j0 + 1 < n_fft:
                                xr0: f32 = samples[f_start + j0] * window[j0]
                                xi0: f32 = samples[f_start + j0 + 1] * window[j0 + 1]
                                cr0: f32 = chirp_re[k0]
                                ci0: f32 = chirp_im[k0]
                                w0r = xr0 * cr0 - xi0 * ci0
                                w0i = xr0 * ci0 + xi0 * cr0
                        w1r: f32 = f32(0.0)
                        w1i: f32 = f32(0.0)
                        if k1 >= 0 and k1 < core_len:
                            j1: i64 = k1 * 2
                            if j1 + 1 < n_fft:
                                xr1: f32 = samples[f_start + j1] * window[j1]
                                xi1: f32 = samples[f_start + j1 + 1] * window[j1 + 1]
                                cr1: f32 = chirp_re[k1]
                                ci1: f32 = chirp_im[k1]
                                w1r = xr1 * cr1 - xi1 * ci1
                                w1i = xr1 * ci1 + xi1 * cr1
                        w2r: f32 = f32(0.0)
                        w2i: f32 = f32(0.0)
                        if k2 >= 0 and k2 < core_len:
                            j2: i64 = k2 * 2
                            if j2 + 1 < n_fft:
                                xr2: f32 = samples[f_start + j2] * window[j2]
                                xi2: f32 = samples[f_start + j2 + 1] * window[j2 + 1]
                                cr2: f32 = chirp_re[k2]
                                ci2: f32 = chirp_im[k2]
                                w2r = xr2 * cr2 - xi2 * ci2
                                w2i = xr2 * ci2 + xi2 * cr2
                        w3r: f32 = f32(0.0)
                        w3i: f32 = f32(0.0)
                        if k3 >= 0 and k3 < core_len:
                            j3: i64 = k3 * 2
                            if j3 + 1 < n_fft:
                                xr3: f32 = samples[f_start + j3] * window[j3]
                                xi3: f32 = samples[f_start + j3 + 1] * window[j3 + 1]
                                cr3: f32 = chirp_re[k3]
                                ci3: f32 = chirp_im[k3]
                                w3r = xr3 * cr3 - xi3 * ci3
                                w3i = xr3 * ci3 + xi3 * cr3
                        t0r: f32 = w0r + w1r
                        t0i: f32 = w0i + w1i
                        t1r: f32 = w0r - w1r
                        t1i: f32 = w0i - w1i
                        t2r: f32 = w2r + w3r
                        t2i: f32 = w2i + w3i
                        t3r: f32 = w2r - w3r
                        t3i: f32 = w2i - w3i
                        work_re[f, base0] = t0r + t2r
                        work_im[f, base0] = t0i + t2i
                        work_re[f, base0 + 2] = t0r - t2r
                        work_im[f, base0 + 2] = t0i - t2i
                        work_re[f, base0 + 1] = t1r + t3i
                        work_im[f, base0 + 1] = t1i - t3r
                        work_re[f, base0 + 3] = t1r - t3i
                        work_im[f, base0 + 3] = t1i + t3r
                done_load = 1
            if done_load == 0:
                if f_start >= 0 and f_start + n_fft <= n_sig:
                    for k in range(0, m_len):
                        rev: i64 = i64(brev[k])
                        if rev >= 0 and rev < m_len:
                            if k < core_len and k < n_fft:
                                cr: f32 = chirp_re[k]
                                ci: f32 = chirp_im[k]
                                xv: f32 = samples[f_start + k] * window[k]
                                work_re[f, rev] = xv * cr
                                work_im[f, rev] = xv * ci
                            else:
                                work_re[f, rev] = f32(0.0)
                                work_im[f, rev] = f32(0.0)
                else:
                    for k in range(0, m_len):
                        rev: i64 = i64(brev[k])
                        if rev >= 0 and rev < m_len:
                            if k < core_len:
                                cr: f32 = chirp_re[k]
                                ci: f32 = chirp_im[k]
                                if is_even != 0:
                                    idx2: i64 = k * 2
                                    if idx2 + 1 < n_fft:
                                        se: i64 = f_start + idx2
                                        if n_sig <= 1:
                                            se = 0
                                        elif se < 0 or se >= n_sig:
                                            pe: i64 = 2 * (n_sig - 1)
                                            rme: i64 = se % pe
                                            if rme < 0:
                                                rme = rme + pe
                                            if rme >= n_sig:
                                                rme = pe - rme
                                            se = rme
                                        if se < 0:
                                            se = 0
                                        if se >= n_sig:
                                            se = n_sig - 1
                                        so: i64 = f_start + idx2 + 1
                                        if n_sig <= 1:
                                            so = 0
                                        elif so < 0 or so >= n_sig:
                                            po: i64 = 2 * (n_sig - 1)
                                            rmo: i64 = so % po
                                            if rmo < 0:
                                                rmo = rmo + po
                                            if rmo >= n_sig:
                                                rmo = po - rmo
                                            so = rmo
                                        if so < 0:
                                            so = 0
                                        if so >= n_sig:
                                            so = n_sig - 1
                                        xr: f32 = samples[se] * window[idx2]
                                        xi: f32 = samples[so] * window[idx2 + 1]
                                        work_re[f, rev] = xr * cr - xi * ci
                                        work_im[f, rev] = xr * ci + xi * cr
                                    else:
                                        work_re[f, rev] = f32(0.0)
                                        work_im[f, rev] = f32(0.0)
                                else:
                                    if k < n_fft:
                                        sk_idx: i64 = f_start + k
                                        if n_sig <= 1:
                                            sk_idx = 0
                                        elif sk_idx < 0 or sk_idx >= n_sig:
                                            pk: i64 = 2 * (n_sig - 1)
                                            rmk: i64 = sk_idx % pk
                                            if rmk < 0:
                                                rmk = rmk + pk
                                            if rmk >= n_sig:
                                                rmk = pk - rmk
                                            sk_idx = rmk
                                        if sk_idx < 0:
                                            sk_idx = 0
                                        if sk_idx >= n_sig:
                                            sk_idx = n_sig - 1
                                        xv: f32 = samples[sk_idx] * window[k]
                                        work_re[f, rev] = xv * cr
                                        work_im[f, rev] = xv * ci
                                    else:
                                        work_re[f, rev] = f32(0.0)
                                        work_im[f, rev] = f32(0.0)
                            else:
                                work_re[f, rev] = f32(0.0)
                                work_im[f, rev] = f32(0.0)
                # Forward M-point Radix-4 Stage 0+1 for boundary/odd frames
                for q in range(0, n_quads):
                    base0: i64 = q * 4
                    if base0 + 3 < m_len:
                        w0r: f32 = work_re[f, base0]
                        w0i: f32 = work_im[f, base0]
                        w1r: f32 = work_re[f, base0 + 1]
                        w1i: f32 = work_im[f, base0 + 1]
                        w2r: f32 = work_re[f, base0 + 2]
                        w2i: f32 = work_im[f, base0 + 2]
                        w3r: f32 = work_re[f, base0 + 3]
                        w3i: f32 = work_im[f, base0 + 3]
                        t0r: f32 = w0r + w1r
                        t0i: f32 = w0i + w1i
                        t1r: f32 = w0r - w1r
                        t1i: f32 = w0i - w1i
                        t2r: f32 = w2r + w3r
                        t2i: f32 = w2i + w3i
                        t3r: f32 = w2r - w3r
                        t3i: f32 = w2i - w3i
                        work_re[f, base0] = t0r + t2r
                        work_im[f, base0] = t0i + t2i
                        work_re[f, base0 + 2] = t0r - t2r
                        work_im[f, base0 + 2] = t0i - t2i
                        work_re[f, base0 + 1] = t1r + t3i
                        work_im[f, base0 + 1] = t1i - t3r
                        work_re[f, base0 + 3] = t1r - t3i
                        work_im[f, base0 + 3] = t1i + t3r
            for s in range(2, log2_m):
                half: i64 = 1 << s
                step: i64 = half * 2
                n_blocks: i64 = m_len >> (s + 1)
                if half + half <= m_len:
                    for blk in range(0, n_blocks):
                        base: i64 = blk * step
                        base_hi: i64 = base + half
                        if base >= 0 and base + half <= m_len and base_hi >= 0 and base_hi + half <= m_len:
                            for j in range(0, half):
                                c: f32 = cos_tw[half + j]
                                sn: f32 = sin_tw[half + j]
                                br: f32 = work_re[f, base_hi + j]
                                bi: f32 = work_im[f, base_hi + j]
                                vr: f32 = br * c + bi * sn
                                vi: f32 = bi * c - br * sn
                                ar: f32 = work_re[f, base + j]
                                ai: f32 = work_im[f, base + j]
                                work_re[f, base + j] = ar + vr
                                work_im[f, base + j] = ai + vi
                                work_re[f, base_hi + j] = ar - vr
                                work_im[f, base_hi + j] = ai - vi
            # Pointwise multiply by B_fft + in-place bitrev swap
            for k in range(0, m_len):
                rev2: i64 = i64(brev[k])
                if rev2 >= 0 and rev2 < m_len:
                    if rev2 > k:
                        ar1: f32 = work_re[f, k]
                        ai1: f32 = work_im[f, k]
                        br1: f32 = b_fft_re[k]
                        bi1: f32 = b_fft_im[k]
                        pr1: f32 = ar1 * br1 - ai1 * bi1
                        pi1: f32 = ar1 * bi1 + ai1 * br1
                        ar2: f32 = work_re[f, rev2]
                        ai2: f32 = work_im[f, rev2]
                        br2: f32 = b_fft_re[rev2]
                        bi2: f32 = b_fft_im[rev2]
                        pr2: f32 = ar2 * br2 - ai2 * bi2
                        pi2: f32 = ar2 * bi2 + ai2 * br2
                        work_re[f, k] = pr2
                        work_im[f, k] = pi2
                        work_re[f, rev2] = pr1
                        work_im[f, rev2] = pi1
                    elif rev2 == k:
                        ar3: f32 = work_re[f, k]
                        ai3: f32 = work_im[f, k]
                        br3: f32 = b_fft_re[k]
                        bi3: f32 = b_fft_im[k]
                        work_re[f, k] = ar3 * br3 - ai3 * bi3
                        work_im[f, k] = ar3 * bi3 + ai3 * br3
            # Inverse M-point FFT
            for q in range(0, n_quads):
                base0: i64 = q * 4
                if base0 + 3 < m_len:
                    w0r: f32 = work_re[f, base0]
                    w0i: f32 = work_im[f, base0]
                    w1r: f32 = work_re[f, base0 + 1]
                    w1i: f32 = work_im[f, base0 + 1]
                    w2r: f32 = work_re[f, base0 + 2]
                    w2i: f32 = work_im[f, base0 + 2]
                    w3r: f32 = work_re[f, base0 + 3]
                    w3i: f32 = work_im[f, base0 + 3]
                    t0r: f32 = w0r + w1r
                    t0i: f32 = w0i + w1i
                    t1r: f32 = w0r - w1r
                    t1i: f32 = w0i - w1i
                    t2r: f32 = w2r + w3r
                    t2i: f32 = w2i + w3i
                    t3r: f32 = w2r - w3r
                    t3i: f32 = w2i - w3i
                    work_re[f, base0] = t0r + t2r
                    work_im[f, base0] = t0i + t2i
                    work_re[f, base0 + 2] = t0r - t2r
                    work_im[f, base0 + 2] = t0i - t2i
                    work_re[f, base0 + 1] = t1r - t3i
                    work_im[f, base0 + 1] = t1i + t3r
                    work_re[f, base0 + 3] = t1r + t3i
                    work_im[f, base0 + 3] = t1i - t3r
            for s in range(2, log2_m):
                half: i64 = 1 << s
                step: i64 = half * 2
                n_blocks: i64 = m_len >> (s + 1)
                if half + half <= m_len:
                    for blk in range(0, n_blocks):
                        base: i64 = blk * step
                        base_hi: i64 = base + half
                        if base >= 0 and base + half <= m_len and base_hi >= 0 and base_hi + half <= m_len:
                            for j in range(0, half):
                                c: f32 = cos_tw[half + j]
                                sn: f32 = sin_tw[half + j]
                                br: f32 = work_re[f, base_hi + j]
                                bi: f32 = work_im[f, base_hi + j]
                                vr: f32 = br * c - bi * sn
                                vi: f32 = bi * c + br * sn
                                ar: f32 = work_re[f, base + j]
                                ai: f32 = work_im[f, base + j]
                                work_re[f, base + j] = ar + vr
                                work_im[f, base + j] = ai + vi
                                work_re[f, base_hi + j] = ar - vr
                                work_im[f, base_hi + j] = ai - vi
            # Demodulate + fused unpack -> power = re^2 + im^2
            if is_even != 0:
                for k in range(0, core_len):
                    if k < m_len:
                        vr: f32 = work_re[f, k]
                        vi: f32 = work_im[f, k]
                        cr: f32 = chirp_re[k]
                        ci: f32 = chirp_im[k]
                        work_re[f, k] = vr * cr - vi * ci
                        work_im[f, k] = vr * ci + vi * cr
                z0r: f32 = work_re[f, 0]
                z0i: f32 = work_im[f, 0]
                dc: f32 = z0r + z0i
                nyq: f32 = z0r - z0i
                out_power[f, 0] = dc * dc
                if core_len < n_bins:
                    out_power[f, core_len] = nyq * nyq
                half_c: i64 = core_len >> 1
                for k in range(1, half_c + 1):
                    hk: i64 = core_len - k
                    if k < n_bins and hk >= 1 and hk < core_len and hk < n_bins and k < m_len and hk < m_len:
                        zkr: f32 = work_re[f, k]
                        zki: f32 = work_im[f, k]
                        zhr: f32 = work_re[f, hk]
                        zhi: f32 = work_im[f, hk]
                        er: f32 = half_f * (zkr + zhr)
                        ei: f32 = half_f * (zki - zhi)
                        or_: f32 = half_f * (zki + zhi)
                        oi: f32 = half_f * (zhr - zkr)
                        ck: f32 = unpack_cos[k]
                        sk: f32 = unpack_sin[k]
                        tr: f32 = ck * or_ + sk * oi
                        ti: f32 = ck * oi - sk * or_
                        rk1: f32 = er + tr
                        ik1: f32 = ei + ti
                        rk2: f32 = er - tr
                        ik2: f32 = ti - ei
                        out_power[f, k] = rk1 * rk1 + ik1 * ik1
                        out_power[f, hk] = rk2 * rk2 + ik2 * ik2
            else:
                for k in range(0, n_bins):
                    if k < core_len and k < m_len:
                        vr: f32 = work_re[f, k]
                        vi: f32 = work_im[f, k]
                        cr: f32 = chirp_re[k]
                        ci: f32 = chirp_im[k]
                        rk: f32 = vr * cr - vi * ci
                        ik: f32 = vr * ci + vi * cr
                        out_power[f, k] = rk * rk + ik * ik
        return n_frames

    return stdlib_stft_power_bluestein_f32


@lru_cache(maxsize=1)
def get_istft_ola_f32() -> Any:
    @verified
    def stdlib_istft_ola_f32(
        frames: Slice2D[f32],
        window: Slice[f32],
        hop_length: i64,
        trim_start: i64,
        out: MutSlice[f32],
    ) -> i64:
        requires(rows(frames) >= 1)
        requires(rows(frames) <= 1000000)
        requires(cols(frames) >= 16)
        requires(cols(frames) <= 4096)
        requires(len(window) == cols(frames))
        requires(hop_length >= 1)
        requires(hop_length <= 65536)
        requires(trim_start >= 0)
        requires(trim_start <= 4096)
        requires(len(out) >= 1)
        requires(len(out) <= 50000000)
        requires(finite(frames))
        requires(finite(window))
        ensures(result >= 1)
        n_frames: i64 = rows(frames)
        n_fft: i64 = cols(frames)
        n_out: i64 = len(out)
        for t in prange(0, n_out):
            tf: i64 = t + trim_start
            f_hi: i64 = tf // hop_length
            if f_hi >= n_frames:
                f_hi = n_frames - 1
            f_lo: i64 = 0
            if tf >= n_fft:
                f_lo = (tf - n_fft + hop_length) // hop_length
            if f_lo < 0:
                f_lo = 0
            num: f64 = 0.0
            den: f64 = 0.0
            if f_lo <= f_hi:
                for fi in range(f_lo, f_hi + 1):
                    k: i64 = tf - fi * hop_length
                    if k >= 0 and k < n_fft:
                        w: f64 = f64(window[k])
                        num = num + f64(frames[fi, k]) * w
                        den = den + w * w
            if den > 1e-11:
                out[t] = f32(num / den)
            else:
                out[t] = f32(0.0)
        return n_out

    return stdlib_istft_ola_f32


@lru_cache(maxsize=1)
def get_mel_log_project_f32() -> Any:
    @verified
    def stdlib_mel_log_project_f32(
        power: Slice2D[f32],
        mel_fb_t: Slice2D[f32],
        log_floor: f32,
        log_scale: f32,
        out_mel: MutSlice2D[f32],
    ) -> i64:
        requires(rows(power) >= 1)
        requires(rows(power) <= 1000000)
        requires(cols(power) >= 1)
        requires(cols(power) <= 4096)
        requires(rows(mel_fb_t) >= 1)
        requires(rows(mel_fb_t) <= 2048)
        requires(cols(mel_fb_t) == cols(power))
        requires(rows(out_mel) == rows(power))
        requires(cols(out_mel) == rows(mel_fb_t))
        requires(finite(power))
        requires(finite(mel_fb_t))
        requires(finite(log_floor))
        requires(log_floor > 0.0)
        requires(finite(log_scale))
        ensures(result >= 1)
        n_frames: i64 = rows(power)
        n_bins: i64 = cols(power)
        n_mels: i64 = rows(mel_fb_t)
        log_floor_val: f32 = log(log_floor) * log_scale
        zero_f: f32 = f32(0.0)
        # Compute exact nonzero [b_lo[m], b_hi[m]) support per mel filter once before prange
        b_lo: LocalArray[i32, 2048] = local_array(i32, 2048)
        b_hi: LocalArray[i32, 2048] = local_array(i32, 2048)
        for m in range(0, n_mels):
            lo: i64 = n_bins
            hi: i64 = 0
            for b in range(0, n_bins):
                if mel_fb_t[m, b] != zero_f:
                    if b < lo:
                        lo = b
                    hi = b + 1
            if lo >= hi:
                lo = 0
                hi = 0
            b_lo[m] = i32(lo)
            b_hi[m] = i32(hi)
        for f in prange(0, n_frames):
            for m in range(0, n_mels):
                lo_m: i64 = i64(b_lo[m])
                hi_m: i64 = i64(b_hi[m])
                acc: f32 = zero_f
                if lo_m >= 0 and hi_m <= n_bins and lo_m < hi_m:
                    for b in range(lo_m, hi_m):
                        acc = acc + power[f, b] * mel_fb_t[m, b]
                if acc > 0.0:
                    if acc > log_floor:
                        out_mel[f, m] = log(acc) * log_scale
                    else:
                        out_mel[f, m] = log_floor_val
                else:
                    out_mel[f, m] = log_floor_val
        return n_frames

    return stdlib_mel_log_project_f32


# ---------------------------------------------------------------------------
# Python wrappers for Audio DSP v3 (FFT / rfft / irfft / STFT / iSTFT / Log-Mel)
# ---------------------------------------------------------------------------


def _prep_complex_batch_f32(re: Any, im: Any, fn_name: str) -> PyTuple[Any, Any, bool]:
    if np is None:
        raise ImportError(f"{fn_name} requires numpy")
    ra = np.ascontiguousarray(re, dtype=np.float32)
    ia = np.ascontiguousarray(im, dtype=np.float32)
    if ra.shape != ia.shape:
        raise ValueError(f"{fn_name}: re shape {ra.shape} != im shape {ia.shape}")
    if ra.ndim == 1:
        return ra.reshape(1, ra.size), ia.reshape(1, ia.size), True
    if ra.ndim == 2:
        return ra, ia, False
    raise ValueError(f"{fn_name} expects 1D [N] or 2D [B, N] arrays, got shape {ra.shape}")


def fft_f32(re: Any, im: Any) -> PyTuple[Any, Any]:
    """Batched verified radix-2 Cooley-Tukey complex FFT over `[N]` or `[B, N]` (`16 <= N <= 4096`, power-of-2)."""
    ra, ia, is_1d = _prep_complex_batch_f32(re, im, "fft_f32")
    batch, n = ra.shape
    if n < 16 or n > 4096 or not _is_pow2(n):
        raise ValueError(f"fft_f32 requires power-of-2 N in [16, 4096], got {n}")
    if batch == 0:
        out_r = np.empty((0, n), dtype=np.float32)
        out_i = np.empty((0, n), dtype=np.float32)
        return out_r, out_i
    cos_tw, sin_tw = _fft_stage_twiddles_f32(n)
    log2_n = n.bit_length() - 1
    out_r = np.empty((batch, n), dtype=np.float32)
    out_i = np.empty((batch, n), dtype=np.float32)
    get_fft_radix2_f32()(ra, ia, cos_tw, sin_tw, log2_n, out_r, out_i)
    if is_1d:
        return out_r[0], out_i[0]
    return out_r, out_i


def ifft_f32(re: Any, im: Any) -> PyTuple[Any, Any]:
    """Batched verified radix-2 Cooley-Tukey inverse complex FFT over `[N]` or `[B, N]` (`16 <= N <= 4096`, power-of-2)."""
    ra, ia, is_1d = _prep_complex_batch_f32(re, im, "ifft_f32")
    batch, n = ra.shape
    if n < 16 or n > 4096 or not _is_pow2(n):
        raise ValueError(f"ifft_f32 requires power-of-2 N in [16, 4096], got {n}")
    if batch == 0:
        out_r = np.empty((0, n), dtype=np.float32)
        out_i = np.empty((0, n), dtype=np.float32)
        return out_r, out_i
    cos_tw, sin_tw = _fft_stage_twiddles_f32(n)
    log2_n = n.bit_length() - 1
    out_r = np.empty((batch, n), dtype=np.float32)
    out_i = np.empty((batch, n), dtype=np.float32)
    get_ifft_radix2_f32()(ra, ia, cos_tw, sin_tw, log2_n, out_r, out_i)
    if is_1d:
        return out_r[0], out_i[0]
    return out_r, out_i


def rfft_f32(x: Any) -> PyTuple[Any, Any]:
    """Verified real-to-complex FFT over `[N]` or `[B, N]` (`16 <= N <= 4096`, power-of-2 OR arbitrary `N` via Bluestein).

    Returns `(re, im)` of shape `[..., N // 2 + 1]` matching `np.fft.rfft(x)`.
    """
    if np is None:
        raise ImportError("rfft_f32 requires numpy")
    xa = np.ascontiguousarray(x, dtype=np.float32)
    if xa.ndim == 1:
        is_1d = True
        xa2 = xa.reshape(1, xa.size)
    elif xa.ndim == 2:
        is_1d = False
        xa2 = xa
    else:
        raise ValueError(f"rfft_f32 expects 1D [N] or 2D [B, N] input, got shape {xa.shape}")
    batch, n = xa2.shape
    if n < 16 or n > 4096:
        raise ValueError(f"rfft_f32 requires 16 <= N <= 4096, got {n}")
    n_bins = n // 2 + 1
    if batch == 0:
        return np.empty((0, n_bins), dtype=np.float32), np.empty((0, n_bins), dtype=np.float32)
    out_r = np.empty((batch, n_bins), dtype=np.float32)
    out_i = np.empty((batch, n_bins), dtype=np.float32)
    if _is_pow2(n):
        cos_tw, sin_tw = _fft_stage_twiddles_f32(n)
        log2_h = (n // 2).bit_length() - 1
        get_rfft_radix2_f32()(xa2, cos_tw, sin_tw, log2_h, out_r, out_i)
    else:
        (
            is_even,
            _core_len,
            m_len,
            log2_m,
            chirp_re,
            chirp_im,
            b_fft_re,
            b_fft_im,
            cos_tw,
            sin_tw,
            up_cos,
            up_sin,
        ) = _bluestein_tables_f32(n, inverse=False)
        chunk = min(batch, 2048)
        work_re = np.empty((chunk, m_len), dtype=np.float32)
        work_im = np.empty((chunk, m_len), dtype=np.float32)
        kfn = get_rfft_bluestein_f32()
        for start in range(0, batch, chunk):
            end = min(start + chunk, batch)
            c = end - start
            kfn(
                xa2[start:end],
                chirp_re,
                chirp_im,
                b_fft_re,
                b_fft_im,
                cos_tw,
                sin_tw,
                up_cos,
                up_sin,
                is_even,
                log2_m,
                work_re[:c],
                work_im[:c],
                out_r[start:end],
                out_i[start:end],
            )
    if is_1d:
        return out_r[0], out_i[0]
    return out_r, out_i


def irfft_f32(re: Any, im: Any, n: Optional[int] = None) -> Any:
    """Verified inverse real FFT from `(re, im)` of shape `[..., n // 2 + 1]` -> real `[..., n]` `f32`.

    Supports both power-of-2 and arbitrary `16 <= n <= 4096` (via Bluestein), matching `np.fft.irfft`.
    """
    ra, ia, is_1d = _prep_complex_batch_f32(re, im, "irfft_f32")
    batch, n_bins = ra.shape
    if n is None:
        n_out = 2 * (n_bins - 1)
    else:
        n_out = int(n)
    if n_out < 16 or n_out > 4096:
        raise ValueError(f"irfft_f32 requires 16 <= n <= 4096, got {n_out}")
    if n_bins != n_out // 2 + 1:
        raise ValueError(f"irfft_f32 expects n_bins == n // 2 + 1 ({n_out // 2 + 1}), got {n_bins}")
    if batch == 0:
        return np.empty((0, n_out), dtype=np.float32)
    out = np.empty((batch, n_out), dtype=np.float32)
    if _is_pow2(n_out):
        h = n_out // 2
        cos_tw, sin_tw = _fft_stage_twiddles_f32(n_out)
        log2_h = h.bit_length() - 1
        chunk = min(batch, 2048)
        work_re = np.empty((chunk, h), dtype=np.float32)
        work_im = np.empty((chunk, h), dtype=np.float32)
        kfn = get_irfft_radix2_f32()
        for start in range(0, batch, chunk):
            end = min(start + chunk, batch)
            c = end - start
            kfn(
                ra[start:end],
                ia[start:end],
                cos_tw,
                sin_tw,
                log2_h,
                work_re[:c],
                work_im[:c],
                out[start:end],
            )
    else:
        (
            is_even,
            _core_len,
            m_len,
            log2_m,
            chirp_re,
            chirp_im,
            b_fft_re,
            b_fft_im,
            cos_tw,
            sin_tw,
            up_cos,
            up_sin,
        ) = _bluestein_tables_f32(n_out, inverse=True)
        chunk = min(batch, 2048)
        work_re = np.empty((chunk, m_len), dtype=np.float32)
        work_im = np.empty((chunk, m_len), dtype=np.float32)
        kfn = get_irfft_bluestein_f32()
        for start in range(0, batch, chunk):
            end = min(start + chunk, batch)
            c = end - start
            kfn(
                ra[start:end],
                ia[start:end],
                chirp_re,
                chirp_im,
                b_fft_re,
                b_fft_im,
                cos_tw,
                sin_tw,
                up_cos,
                up_sin,
                is_even,
                log2_m,
                work_re[:c],
                work_im[:c],
                out[start:end],
            )
    if is_1d:
        return out[0]
    return out


def _resolve_stft_args(
    samples: Any,
    n_fft: int,
    hop_length: int,
    window: Any,
    center: bool,
    fn_name: str,
) -> PyTuple[Any, Any, int, int, int, int]:
    if np is None:
        raise ImportError(f"{fn_name} requires numpy")
    nf = int(n_fft)
    hop = int(hop_length)
    if nf < 16 or nf > 4096:
        raise ValueError(f"{fn_name} requires 16 <= n_fft <= 4096, got {nf}")
    if hop < 1 or hop > 65536:
        raise ValueError(f"{fn_name} requires 1 <= hop_length <= 65536, got {hop}")
    sa = _as_contig_1d_f32(samples)
    if window is None:
        win = _default_hann_window_f32(nf)
    else:
        win = _as_contig_1d_f32(window)
        if win.size != nf:
            raise ValueError(f"{fn_name} window length ({win.size}) != n_fft ({nf})")
    pad = nf // 2 if center else 0
    if sa.size == 0:
        return sa, win, nf, hop, pad, 0
    padded_len = sa.size + 2 * pad
    if padded_len < nf:
        return sa, win, nf, hop, pad, 0
    n_frames = 1 + (padded_len - nf) // hop
    return sa, win, nf, hop, pad, n_frames


def stft_f32(
    samples: Any,
    n_fft: int = 512,
    hop_length: int = 160,
    window: Any = None,
    center: bool = True,
) -> PyTuple[Any, Any]:
    """Fused single-pass verified complex STFT returning `(re, im)` of shape `[num_frames, n_fft // 2 + 1]`."""
    sa, win, nf, hop, pad, n_frames = _resolve_stft_args(
        samples, n_fft, hop_length, window, center, "stft_f32"
    )
    n_bins = nf // 2 + 1
    if n_frames == 0:
        return np.empty((0, n_bins), dtype=np.float32), np.empty((0, n_bins), dtype=np.float32)
    out_r = np.empty((n_frames, n_bins), dtype=np.float32)
    out_i = np.empty((n_frames, n_bins), dtype=np.float32)
    if _is_pow2(nf):
        cos_tw, sin_tw = _fft_stage_twiddles_f32(nf)
        log2_h = (nf // 2).bit_length() - 1
        get_stft_radix2_f32()(sa, win, cos_tw, sin_tw, hop, pad, log2_h, out_r, out_i)
    else:
        (
            is_even,
            _core_len,
            m_len,
            log2_m,
            chirp_re,
            chirp_im,
            b_fft_re,
            b_fft_im,
            cos_tw,
            sin_tw,
            up_cos,
            up_sin,
        ) = _bluestein_tables_f32(nf, inverse=False)
        chunk = min(n_frames, 2048)
        work_re = np.empty((chunk, m_len), dtype=np.float32)
        work_im = np.empty((chunk, m_len), dtype=np.float32)
        kfn = get_stft_bluestein_f32()
        for start in range(0, n_frames, chunk):
            end = min(start + chunk, n_frames)
            c = end - start
            kfn(
                sa,
                win,
                chirp_re,
                chirp_im,
                b_fft_re,
                b_fft_im,
                cos_tw,
                sin_tw,
                up_cos,
                up_sin,
                hop,
                pad,
                start,
                is_even,
                log2_m,
                work_re[:c],
                work_im[:c],
                out_r[start:end],
                out_i[start:end],
            )
    return out_r, out_i


def stft_power_f32(
    samples: Any,
    n_fft: int = 512,
    hop_length: int = 160,
    window: Any = None,
    center: bool = True,
) -> Any:
    """Fused single-pass verified STFT power spectrogram `[num_frames, n_fft // 2 + 1]` (`re^2 + im^2`).

    Fuses virtual reflect-padding (`center=True`), windowing, `rfft` (Radix-2 or Bluestein),
    and `re*re + im*im` into ONE `prange`-parallel verified C11 kernel with zero intermediate
    `[num_frames, n_fft]` frame matrix allocations.
    """
    sa, win, nf, hop, pad, n_frames = _resolve_stft_args(
        samples, n_fft, hop_length, window, center, "stft_power_f32"
    )
    n_bins = nf // 2 + 1
    if n_frames == 0:
        return np.empty((0, n_bins), dtype=np.float32)
    out_power = np.empty((n_frames, n_bins), dtype=np.float32)
    if _is_pow2(nf):
        h = nf // 2
        cos_tw, sin_tw = _fft_stage_twiddles_f32(nf)
        log2_h = h.bit_length() - 1
        work_im = np.empty((n_frames, h), dtype=np.float32)
        get_stft_power_radix2_f32()(sa, win, cos_tw, sin_tw, hop, pad, log2_h, work_im, out_power)
    else:
        (
            is_even,
            _core_len,
            m_len,
            log2_m,
            chirp_re,
            chirp_im,
            b_fft_re,
            b_fft_im,
            cos_tw,
            sin_tw,
            up_cos,
            up_sin,
        ) = _bluestein_tables_f32(nf, inverse=False)
        chunk = min(n_frames, 2048)
        work_re = np.empty((chunk, m_len), dtype=np.float32)
        work_im = np.empty((chunk, m_len), dtype=np.float32)
        kfn = get_stft_power_bluestein_f32()
        for start in range(0, n_frames, chunk):
            end = min(start + chunk, n_frames)
            c = end - start
            kfn(
                sa,
                win,
                chirp_re,
                chirp_im,
                b_fft_re,
                b_fft_im,
                cos_tw,
                sin_tw,
                up_cos,
                up_sin,
                hop,
                pad,
                start,
                is_even,
                log2_m,
                work_re[:c],
                work_im[:c],
                out_power[start:end],
            )
    return out_power


def istft_f32(
    re: Any,
    im: Any,
    n_fft: int = 512,
    hop_length: int = 160,
    window: Any = None,
    center: bool = True,
    length: Optional[int] = None,
) -> Any:
    """Verified inverse STFT: batched `irfft_f32` + `prange`-parallel NOLA-safe overlap-add reconstruction."""
    if np is None:
        raise ImportError("istft_f32 requires numpy")
    nf = int(n_fft)
    hop = int(hop_length)
    if nf < 16 or nf > 4096:
        raise ValueError(f"istft_f32 requires 16 <= n_fft <= 4096, got {nf}")
    if hop < 1 or hop > 65536:
        raise ValueError(f"istft_f32 requires 1 <= hop_length <= 65536, got {hop}")
    ra = np.ascontiguousarray(re, dtype=np.float32)
    ia = np.ascontiguousarray(im, dtype=np.float32)
    if ra.ndim != 2 or ra.shape != ia.shape:
        raise ValueError(f"istft_f32 expects matching 2D [num_frames, n_fft//2+1] arrays, got {ra.shape} and {ia.shape}")
    n_frames, n_bins = ra.shape
    if n_bins != nf // 2 + 1:
        raise ValueError(f"istft_f32 expects n_bins={nf // 2 + 1}, got {n_bins}")
    if window is None:
        win = _default_hann_window_f32(nf)
    else:
        win = _as_contig_1d_f32(window)
        if win.size != nf:
            raise ValueError(f"istft_f32 window length ({win.size}) != n_fft ({nf})")
    if length is not None:
        out_len = int(length)
        if out_len < 0:
            raise ValueError(f"istft_f32 length must be >= 0, got {out_len}")
        if out_len == 0:
            return np.empty(0, dtype=np.float32)
        if n_frames == 0:
            return np.zeros(out_len, dtype=np.float32)
    else:
        if n_frames == 0:
            return np.empty(0, dtype=np.float32)
        full_len = nf + (n_frames - 1) * hop
        pad = nf // 2 if center else 0
        out_len = max(0, full_len - 2 * pad)
        if out_len == 0:
            return np.empty(0, dtype=np.float32)

    frames = irfft_f32(ra, ia, n=nf)
    trim_start = nf // 2 if center else 0
    out = np.empty(out_len, dtype=np.float32)
    get_istft_ola_f32()(frames, win, hop, trim_start, out)
    return out


def log_mel_spectrogram_f32(
    samples: Any,
    mel_filterbank: Any,
    n_fft: int = 400,
    hop_length: int = 160,
    window: Any = None,
    preemph: float = 0.0,
    center: bool = True,
    log_floor: float = 1e-10,
    log10: bool = True,
) -> Any:
    """Fused verified Log-Mel spectrogram (`[num_frames, n_mels]`).

    Fuses optional preemphasis + `stft_power_f32` + `[num_frames, n_bins] @ [n_bins, n_mels]`
    mel projection + `log`/`log10(max(val, log_floor))` with zero redundant intermediates.
    """
    if np is None:
        raise ImportError("log_mel_spectrogram_f32 requires numpy")
    pre_f = _check_finite_f32(preemph, "preemph")
    floor_f = _check_finite_f32(log_floor, "log_floor", nonneg=True)
    if floor_f <= 0.0:
        raise ValueError(f"log_floor must be strictly positive in float32, got {log_floor!r}")
    nf = int(n_fft)
    hop = int(hop_length)
    if nf < 16 or nf > 4096:
        raise ValueError(f"log_mel_spectrogram_f32 requires 16 <= n_fft <= 4096, got {nf}")
    if hop < 1 or hop > 65536:
        raise ValueError(f"log_mel_spectrogram_f32 requires 1 <= hop_length <= 65536, got {hop}")
    mel_fb = np.ascontiguousarray(mel_filterbank, dtype=np.float32)
    n_bins = nf // 2 + 1
    if mel_fb.ndim != 2 or mel_fb.shape[0] != n_bins or mel_fb.shape[1] < 1:
        raise ValueError(
            f"mel_filterbank must have shape ({n_bins}, n_mels>=1), got {mel_fb.shape}"
        )
    n_mels = mel_fb.shape[1]
    sa = _as_contig_1d_f32(samples)
    if sa.size == 0:
        return np.empty((0, n_mels), dtype=np.float32)
    sig = preemphasis_f32(sa, coeff=pre_f) if pre_f != 0.0 else sa
    power = stft_power_f32(sig, n_fft=nf, hop_length=hop, window=window, center=center)
    if power.shape[0] == 0:
        return np.empty((0, n_mels), dtype=np.float32)
    log_scale = float(struct.unpack("f", struct.pack("f", 0.4342944819032518 if log10 else 1.0))[0])
    mel_fb_t = np.ascontiguousarray(mel_fb.T, dtype=np.float32)
    out_mel = np.empty((power.shape[0], n_mels), dtype=np.float32)
    get_mel_log_project_f32()(power, mel_fb_t, floor_f, log_scale, out_mel)
    return out_mel


# ---------------------------------------------------------------------------
# Audio DSP v3.4: Verified PCM16 Ingress, Fused Kaldi FBank, & Fused LFR+CMVN
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def get_pcm16_le_u8_to_f32() -> Any:
    @verified
    def stdlib_pcm16_le_u8_to_f32(src: Slice[u8], out: MutSlice[f32]) -> i64:
        requires(len(src) >= 2)
        requires(len(src) <= 100000000)
        requires(len(out) >= 1)
        requires(len(out) <= 50000000)
        requires(len(out) * 2 <= len(src))
        ensures(result >= 1)
        n: i64 = len(out)
        scale: f32 = f32(1.0 / 32768.0)
        for i in prange(0, n):
            j: i64 = i * 2
            lo: i64 = i64(src[j])
            hi: i64 = i64(src[j + 1])
            u: i64 = (lo | (hi << 8)) ^ 32768
            if u < 0:
                u = 0
            if u > 65535:
                u = 65535
            s: i64 = u - 32768
            out[i] = f32(s) * scale
        return n

    return stdlib_pcm16_le_u8_to_f32


@lru_cache(maxsize=1)
def get_pcm16_trim_preemphasis_rms_clamp_f32() -> Any:
    """Single-pass fused verified Voice Ingress kernel (decode + trim + preemphasis + RMS + clamp).

    Performs front+back early-exit silence trimming directly on signed little-endian
    PCM16 byte pairs (`i16 / 32768.0`, strict `abs(x) > threshold`), then executes a
    single fused pass over `[start, end)` applying first-order preemphasis
    (`y[0] = x[start]`, `y[k] = x[start + k] - coeff * x[start + k - 1]`),
    `f64`-accumulated sum-of-squares RMS over the preemphasized trimmed signal,
    and gain scaling + hard clamp to `[-limit, limit]` into `out[0..span]`.

    `out_stats` (length >= 3) receives `[rms_sumsq_f64, start, end]` where `end` is
    exclusive (`span = end - start`), matching `silence_trim_bounds_f32`.
    If all samples are silent, stores `0.0, 0.0, 0.0` in `out_stats` and returns `0`.
    """

    @verified
    def stdlib_pcm16_trim_preemphasis_rms_clamp_f32(
        pcm_bytes: Slice[u8],
        threshold: f32,
        coeff: f32,
        gain: f32,
        limit: f32,
        out: MutSlice[f32],
        out_stats: MutSlice[f64],
    ) -> i64:
        requires(len(pcm_bytes) >= 2)
        requires(len(pcm_bytes) <= 100000000)
        requires(len(out) >= 1)
        requires(len(out) <= 50000000)
        requires(len(out_stats) >= 3)
        requires(finite(threshold))
        requires(threshold >= 0.0)
        requires(finite(coeff))
        requires(finite(gain))
        requires(finite(limit))
        requires(limit >= 0.0)
        ensures(result >= 0)
        ensures(result <= len(out))
        n_bytes: i64 = len(pcm_bytes)
        n_samples: i64 = n_bytes // 2
        out_len: i64 = len(out)
        scale: f32 = f32(1.0 / 32768.0)

        # Front early-exit silence scan on decoded LE PCM16 byte pairs
        first: i64 = n_samples
        for i in range(0, n_samples):
            j: i64 = i * 2
            if j + 1 < n_bytes:
                lo: i64 = i64(pcm_bytes[j])
                hi: i64 = i64(pcm_bytes[j + 1])
                s: i64 = lo | (hi << 8)
                if s >= 32768:
                    s = s - 65536
                v: f32 = f32(s) * scale
                if v < 0.0:
                    v = -v
                if v > threshold:
                    first = i
                    break

        if first >= n_samples:
            out_stats[0] = 0.0
            out_stats[1] = 0.0
            out_stats[2] = 0.0
            return 0

        # Back early-exit silence scan on decoded LE PCM16 byte pairs
        last: i64 = first + 1
        for k in range(0, n_samples):
            idx: i64 = n_samples - 1 - k
            if idx <= first:
                break
            j: i64 = idx * 2
            if j >= 0 and j + 1 < n_bytes:
                lo: i64 = i64(pcm_bytes[j])
                hi: i64 = i64(pcm_bytes[j + 1])
                s: i64 = lo | (hi << 8)
                if s >= 32768:
                    s = s - 65536
                v: f32 = f32(s) * scale
                if v < 0.0:
                    v = -v
                if v > threshold:
                    last = idx + 1
                    break

        span: i64 = last - first
        if span <= 0:
            out_stats[0] = 0.0
            out_stats[1] = 0.0
            out_stats[2] = 0.0
            return 0
        if span > out_len:
            span = out_len

        # Single-pass fused decode + preemphasis + f64 sumsq RMS + gain/clamp
        neg_limit: f32 = -limit
        acc: f64 = 0.0
        prev: f32 = f32(0.0)
        for k in range(0, span):
            idx: i64 = first + k
            j: i64 = idx * 2
            if idx >= 0 and idx < n_samples and j >= 0 and j + 1 < n_bytes and k < out_len:
                lo: i64 = i64(pcm_bytes[j])
                hi: i64 = i64(pcm_bytes[j + 1])
                s: i64 = lo | (hi << 8)
                if s >= 32768:
                    s = s - 65536
                x: f32 = f32(s) * scale
                y: f32 = x
                if k > 0:
                    y = x - coeff * prev
                prev = x
                yd: f64 = f64(y)
                acc = acc + yd * yd
                cv: f32 = y * gain
                if cv < neg_limit:
                    cv = neg_limit
                if cv > limit:
                    cv = limit
                out[k] = cv

        out_stats[0] = acc
        out_stats[1] = f64(first)
        out_stats[2] = f64(first + span)
        return span

    return stdlib_pcm16_trim_preemphasis_rms_clamp_f32


@lru_cache(maxsize=1)
def get_pcm16_trim_preemphasis_f32() -> Any:
    """Verified parallel helper: silence-trim LE PCM16 bytes + preemphasis into `out[0..span]`.

    Performs front+back early-exit silence trimming directly on signed little-endian
    PCM16 byte pairs (`i16 / 32768.0`, strict `abs(x) > threshold`), then runs a
    race-free `prange(0, span)` loop writing only `out[k] = x[first + k] - coeff * x[first + k - 1]`
    (`out[0] = x[first]`) with direct neighbor byte-pair decoding (no loop-carried dependency).

    `out_bounds` (length >= 2) receives `[start, end]` with exclusive `end`.
    """

    @verified
    def stdlib_pcm16_trim_preemphasis_f32(
        pcm_bytes: Slice[u8],
        threshold: f32,
        coeff: f32,
        out: MutSlice[f32],
        out_bounds: MutSlice[i64],
    ) -> i64:
        requires(len(pcm_bytes) >= 2)
        requires(len(pcm_bytes) <= 100000000)
        requires(len(out) >= 1)
        requires(len(out) <= 50000000)
        requires(len(out_bounds) >= 2)
        requires(finite(threshold))
        requires(threshold >= 0.0)
        requires(finite(coeff))
        ensures(result >= 0)
        ensures(result <= len(out))
        n_bytes: i64 = len(pcm_bytes)
        n_samples: i64 = n_bytes // 2
        out_len: i64 = len(out)
        scale: f32 = f32(1.0 / 32768.0)

        # Front early-exit silence scan on decoded LE PCM16 byte pairs
        first: i64 = n_samples
        for i in range(0, n_samples):
            j: i64 = i * 2
            if j + 1 < n_bytes:
                lo: i64 = i64(pcm_bytes[j])
                hi: i64 = i64(pcm_bytes[j + 1])
                s: i64 = lo | (hi << 8)
                if s >= 32768:
                    s = s - 65536
                v: f32 = f32(s) * scale
                if v < f32(0.0):
                    v = f32(0.0) - v
                if v > threshold:
                    first = i
                    break

        if first >= n_samples:
            out_bounds[0] = 0
            out_bounds[1] = 0
            return 0

        # Back early-exit silence scan on decoded LE PCM16 byte pairs
        last: i64 = first + 1
        for k in range(0, n_samples):
            idx: i64 = n_samples - 1 - k
            if idx <= first:
                break
            j: i64 = idx * 2
            if j >= 0 and j + 1 < n_bytes:
                lo: i64 = i64(pcm_bytes[j])
                hi: i64 = i64(pcm_bytes[j + 1])
                s: i64 = lo | (hi << 8)
                if s >= 32768:
                    s = s - 65536
                v: f32 = f32(s) * scale
                if v < f32(0.0):
                    v = f32(0.0) - v
                if v > threshold:
                    last = idx + 1
                    break

        span: i64 = last - first
        if span <= 0:
            out_bounds[0] = 0
            out_bounds[1] = 0
            return 0
        if span > out_len:
            span = out_len

        # Parallel race-free decode + preemphasis (direct neighbor read, injective out[k])
        for k in prange(0, span):
            p_idx: i64 = first + k
            p_j: i64 = p_idx * 2
            if p_idx >= 0 and p_idx < n_samples and p_j >= 0 and p_j + 1 < n_bytes and k < out_len:
                p_lo: i64 = i64(pcm_bytes[p_j])
                p_hi: i64 = i64(pcm_bytes[p_j + 1])
                p_s: i64 = p_lo | (p_hi << 8)
                if p_s >= 32768:
                    p_s = p_s - 65536
                xk: f32 = f32(p_s) * scale
                y: f32 = xk
                if k > 0:
                    jp: i64 = p_j - 2
                    if jp >= 0 and jp + 1 < n_bytes:
                        lop: i64 = i64(pcm_bytes[jp])
                        hip: i64 = i64(pcm_bytes[jp + 1])
                        sp: i64 = lop | (hip << 8)
                        if sp >= 32768:
                            sp = sp - 65536
                        xp: f32 = f32(sp) * scale
                        y = xk - coeff * xp
                out[k] = y

        out_bounds[0] = first
        out_bounds[1] = first + span
        return span

    return stdlib_pcm16_trim_preemphasis_f32


@lru_cache(maxsize=1)
def get_pcm_clamp_inplace_f32() -> Any:
    """Verified alias-free in-place `prange` gain scale + hard limiter into `[-limit, limit]`."""

    @verified
    def stdlib_pcm_clamp_inplace_f32(
        buf: MutSlice[f32],
        gain: f32,
        limit: f32,
    ) -> i64:
        requires(len(buf) >= 1)
        requires(len(buf) <= 50000000)
        requires(finite(gain))
        requires(finite(limit))
        requires(limit >= 0.0)
        ensures(result >= 0)
        n: i64 = len(buf)
        neg_limit: f32 = f32(0.0) - limit
        for i in prange(0, n):
            v: f32 = buf[i] * gain
            if v < neg_limit:
                v = neg_limit
            if v > limit:
                v = limit
            buf[i] = v
        return n

    return stdlib_pcm_clamp_inplace_f32


_PCM16_TO_F32_FN: Any = None
_PCM16_TRIM_PREEMPH_FN: Any = None
_RMS_SUMSQ_FN: Any = None
_PCM_CLAMP_INPLACE_FN: Any = None
_KALDI_FBANK_FN: Any = None
_LFR_CMVN_FN: Any = None


@lru_cache(maxsize=64)
def _fft_stage_twiddles_f64(n: int) -> PyTuple[Any, Any]:
    """Return stage-packed contiguous `f64` `(cos_tw, sin_tw)` of length `n` for Kaldi FBank FFT."""
    cos_list = [0.0] * n
    sin_list = [0.0] * n
    cos_list[0] = 1.0
    sin_list[0] = 0.0
    half = 1
    while half < n:
        inv_half = math.pi / float(half)
        for j in range(half):
            ang = inv_half * float(j)
            cos_list[half + j] = math.cos(ang)
            sin_list[half + j] = math.sin(ang)
        half <<= 1
    if np is not None:
        return np.array(cos_list, dtype=np.float64), np.array(sin_list, dtype=np.float64)
    return array("d", cos_list), array("d", sin_list)


@lru_cache(maxsize=64)
def _kaldi_window_and_mel_f64(
    sample_rate: int,
    num_mel_bins: int,
    frame_len: int,
    padded_n: int,
    window_type: str,
    low_freq: float,
    high_freq: float,
) -> PyTuple[Any, Any]:
    """Cached `f64` Kaldi window `[frame_len]` and transposed HTK mel filterbank `[num_mel_bins, padded_n // 2 + 1]`."""
    # 1. Exact Kaldi non-periodic window (a = 2*pi / (L - 1))
    if frame_len == 1:
        win_vals = [1.0]
    else:
        a = (2.0 * math.pi) / float(frame_len - 1)
        if window_type == "povey":
            win_vals = [
                max(0.0, 0.5 - 0.5 * math.cos(a * float(k))) ** 0.85
                for k in range(frame_len)
            ]
        elif window_type == "hamming":
            win_vals = [
                0.54 - 0.46 * math.cos(a * float(k)) for k in range(frame_len)
            ]
        elif window_type in ("hanning", "hann"):
            win_vals = [
                0.5 - 0.5 * math.cos(a * float(k)) for k in range(frame_len)
            ]
        elif window_type in ("rectangular", "rect"):
            win_vals = [1.0] * frame_len
        elif window_type == "blackman":
            win_vals = [
                0.42 - 0.5 * math.cos(a * float(k)) + 0.08 * math.cos(2.0 * a * float(k))
                for k in range(frame_len)
            ]
        else:
            raise ValueError(
                f"unsupported Kaldi window_type={window_type!r}; expected one of "
                "'povey', 'hamming', 'hanning', 'hann', 'rectangular', 'blackman'"
            )

    # 2. Exact Kaldi HTK Mel triangular filterbank: mel(f) = 1127 * ln(1 + f / 700)
    nyquist = 0.5 * float(sample_rate)
    eff_high = nyquist + high_freq if high_freq <= 0.0 else high_freq
    mel_low = 1127.0 * math.log(1.0 + low_freq / 700.0)
    mel_high = 1127.0 * math.log(1.0 + eff_high / 700.0)
    mel_delta = (mel_high - mel_low) / float(num_mel_bins + 1)
    num_fft_bins = padded_n // 2
    n_bins = num_fft_bins + 1
    fft_bin_width = float(sample_rate) / float(padded_n)
    bin_mels = [
        1127.0 * math.log(1.0 + (fft_bin_width * float(b)) / 700.0)
        for b in range(num_fft_bins)
    ]

    if np is not None:
        win_arr = np.array(win_vals, dtype=np.float64)
        mel_fb_t = np.zeros((num_mel_bins, n_bins), dtype=np.float64)
        for m in range(num_mel_bins):
            left_m = mel_low + float(m) * mel_delta
            center_m = mel_low + float(m + 1) * mel_delta
            right_m = mel_low + float(m + 2) * mel_delta
            inv_up = 1.0 / (center_m - left_m)
            inv_dn = 1.0 / (right_m - center_m)
            for b in range(num_fft_bins):
                mb = bin_mels[b]
                if mb > left_m and mb < right_m:
                    if mb <= center_m:
                        mel_fb_t[m, b] = (mb - left_m) * inv_up
                    else:
                        mel_fb_t[m, b] = (right_m - mb) * inv_dn
        return win_arr, mel_fb_t

    win_py = array("d", win_vals)
    mel_py = []
    for m in range(num_mel_bins):
        left_m = mel_low + float(m) * mel_delta
        center_m = mel_low + float(m + 1) * mel_delta
        right_m = mel_low + float(m + 2) * mel_delta
        inv_up = 1.0 / (center_m - left_m)
        inv_dn = 1.0 / (right_m - center_m)
        row = [0.0] * n_bins
        for b in range(num_fft_bins):
            mb = bin_mels[b]
            if mb > left_m and mb < right_m:
                if mb <= center_m:
                    row[b] = (mb - left_m) * inv_up
                else:
                    row[b] = (right_m - mb) * inv_dn
        mel_py.append(row)
    return win_py, mel_py


@lru_cache(maxsize=1)
def get_kaldi_fbank_f32() -> Any:
    @verified
    def stdlib_kaldi_fbank_f32(
        samples: Slice[f32],
        window: Slice[f64],
        cos_tw: Slice[f64],
        sin_tw: Slice[f64],
        mel_fb_t: Slice2D[f64],
        frame_shift: i64,
        frame_offset: i64,
        log2_h: i64,
        preemph: f64,
        remove_dc: i64,
        snip_edges: i64,
        energy_floor: f64,
        work_re: MutSlice2D[f64],
        work_im: MutSlice2D[f64],
        out_fbank: MutSlice2D[f32],
    ) -> i64:
        requires(len(samples) >= 1)
        requires(len(samples) <= 50000000)
        requires(len(window) >= 1)
        requires(len(window) <= 4096)
        requires(len(cos_tw) >= 16)
        requires(len(cos_tw) <= 4096)
        requires(len(sin_tw) == len(cos_tw))
        requires(len(window) <= len(cos_tw))
        requires(rows(mel_fb_t) >= 1)
        requires(rows(mel_fb_t) <= 2048)
        requires(cols(mel_fb_t) >= 9)
        requires(cols(mel_fb_t) <= 2049)
        requires(frame_shift >= 1)
        requires(frame_shift <= 65536)
        requires(frame_offset >= 0)
        requires(frame_offset <= 10000000)
        requires(log2_h >= 3)
        requires(log2_h <= 11)
        requires(energy_floor > 0.0)
        requires(rows(work_re) >= 1)
        requires(rows(work_re) <= 1000000)
        requires(cols(work_re) == cols(mel_fb_t))
        requires(rows(work_im) == rows(work_re))
        requires(cols(work_im) == cols(mel_fb_t) - 1)
        requires(rows(out_fbank) == rows(work_re))
        requires(cols(out_fbank) == rows(mel_fb_t))
        requires(finite(samples))
        requires(finite(window))
        requires(finite(cos_tw))
        requires(finite(sin_tw))
        requires(finite(mel_fb_t))
        requires(finite(preemph))
        requires(finite(energy_floor))
        ensures(result >= 1)
        n_sig: i64 = len(samples)
        frame_len: i64 = len(window)
        padded_n: i64 = len(cos_tw)
        n_bins: i64 = cols(mel_fb_t)
        h: i64 = n_bins - 1
        n_mels: i64 = rows(mel_fb_t)
        n_frames: i64 = rows(work_re)
        log_floor_val: f32 = f32(log(energy_floor))
        zero_d: f64 = 0.0
        half_d: f64 = 0.5
        brev: LocalArray[i32, 2048] = local_array(i32, 2048)
        shift: i64 = 11 - log2_h
        for k in range(0, h):
            r: i64 = bitrev(k, 11) >> shift
            if r < 0:
                r = 0
            if r >= h:
                r = h - 1
            brev[k] = i32(r)
        # Precompute exact nonzero [b_lo[m], b_hi[m]) support per mel filter once before prange
        b_lo: LocalArray[i32, 2048] = local_array(i32, 2048)
        b_hi: LocalArray[i32, 2048] = local_array(i32, 2048)
        for m in range(0, n_mels):
            lo: i64 = n_bins
            hi: i64 = 0
            for b in range(0, n_bins):
                if mel_fb_t[m, b] != zero_d:
                    if b < lo:
                        lo = b
                    hi = b + 1
            if lo >= hi:
                lo = 0
                hi = 0
            b_lo[m] = i32(lo)
            b_hi[m] = i32(hi)
        n_quads: i64 = h >> 2
        half_h: i64 = h >> 1
        frame_pairs: i64 = frame_len >> 1
        half_shift: i64 = frame_shift >> 1
        half_flen: i64 = frame_len >> 1
        per_sig: i64 = 2 * n_sig
        for f in prange(0, n_frames):
            f_idx: i64 = frame_offset + f
            f_start: i64 = f_idx * frame_shift
            if snip_edges == 0:
                f_start = f_start + half_shift - half_flen
            done_load: i64 = 0
            if f_start >= 0:
                if f_start + frame_len <= n_sig:
                    # Interior frame fast path: zero reflection branches!
                    mean_d: f64 = zero_d
                    if remove_dc != 0:
                        sum_dc: f64 = 0.0
                        for k in range(0, frame_len):
                            sum_dc = sum_dc + f64(samples[f_start + k])
                        mean_d = sum_dc / f64(frame_len)
                    prev_x: f64 = f64(samples[f_start]) - mean_d
                    for k in range(0, frame_pairs):
                        rev: i64 = i64(brev[k])
                        j_e: i64 = k * 2
                        j_o: i64 = j_e + 1
                        if rev >= 0 and rev < h and j_o < frame_len:
                            xe: f64 = f64(samples[f_start + j_e]) - mean_d
                            xo: f64 = f64(samples[f_start + j_o]) - mean_d
                            work_re[f, rev] = (xe - preemph * prev_x) * window[j_e]
                            work_im[f, rev] = (xo - preemph * xe) * window[j_o]
                            prev_x = xo
                    k_zero: i64 = frame_pairs
                    if frame_pairs * 2 < frame_len:
                        if frame_pairs < h:
                            rev_odd: i64 = i64(brev[frame_pairs])
                            j_last: i64 = frame_pairs * 2
                            if rev_odd >= 0 and rev_odd < h and j_last < frame_len:
                                xl: f64 = f64(samples[f_start + j_last]) - mean_d
                                work_re[f, rev_odd] = (xl - preemph * prev_x) * window[j_last]
                                work_im[f, rev_odd] = zero_d
                        k_zero = frame_pairs + 1
                    for k in range(k_zero, h):
                        rev_z: i64 = i64(brev[k])
                        if rev_z >= 0 and rev_z < h:
                            work_re[f, rev_z] = zero_d
                            work_im[f, rev_z] = zero_d
                    done_load = 1
            if done_load == 0:
                # Boundary frame (snip_edges=False): Kaldi symmetric half-sample reflection
                mean_b: f64 = zero_d
                if remove_dc != 0:
                    sum_dcb: f64 = 0.0
                    for k in range(0, frame_len):
                        sb: i64 = f_start + k
                        if sb < 0 or sb >= n_sig:
                            rmb: i64 = sb % per_sig
                            if rmb < 0:
                                rmb = rmb + per_sig
                            if rmb >= n_sig:
                                rmb = per_sig - 1 - rmb
                            sb = rmb
                        if sb < 0:
                            sb = 0
                        if sb >= n_sig:
                            sb = n_sig - 1
                        sum_dcb = sum_dcb + f64(samples[sb])
                    mean_b = sum_dcb / f64(frame_len)
                s0: i64 = f_start
                if s0 < 0 or s0 >= n_sig:
                    rm0: i64 = s0 % per_sig
                    if rm0 < 0:
                        rm0 = rm0 + per_sig
                    if rm0 >= n_sig:
                        rm0 = per_sig - 1 - rm0
                    s0 = rm0
                if s0 < 0:
                    s0 = 0
                if s0 >= n_sig:
                    s0 = n_sig - 1
                prev_b: f64 = f64(samples[s0]) - mean_b
                for k in range(0, h):
                    rev_b: i64 = i64(brev[k])
                    if rev_b >= 0 and rev_b < h:
                        j_eb: i64 = k * 2
                        j_ob: i64 = j_eb + 1
                        if j_ob < frame_len:
                            se: i64 = f_start + j_eb
                            if se < 0 or se >= n_sig:
                                rme: i64 = se % per_sig
                                if rme < 0:
                                    rme = rme + per_sig
                                if rme >= n_sig:
                                    rme = per_sig - 1 - rme
                                se = rme
                            if se < 0:
                                se = 0
                            if se >= n_sig:
                                se = n_sig - 1
                            so: i64 = f_start + j_ob
                            if so < 0 or so >= n_sig:
                                rmo: i64 = so % per_sig
                                if rmo < 0:
                                    rmo = rmo + per_sig
                                if rmo >= n_sig:
                                    rmo = per_sig - 1 - rmo
                                so = rmo
                            if so < 0:
                                so = 0
                            if so >= n_sig:
                                so = n_sig - 1
                            xeb: f64 = f64(samples[se]) - mean_b
                            xob: f64 = f64(samples[so]) - mean_b
                            work_re[f, rev_b] = (xeb - preemph * prev_b) * window[j_eb]
                            work_im[f, rev_b] = (xob - preemph * xeb) * window[j_ob]
                            prev_b = xob
                        elif j_eb < frame_len:
                            se2: i64 = f_start + j_eb
                            if se2 < 0 or se2 >= n_sig:
                                rme2: i64 = se2 % per_sig
                                if rme2 < 0:
                                    rme2 = rme2 + per_sig
                                if rme2 >= n_sig:
                                    rme2 = per_sig - 1 - rme2
                                se2 = rme2
                            if se2 < 0:
                                se2 = 0
                            if se2 >= n_sig:
                                se2 = n_sig - 1
                            xeb2: f64 = f64(samples[se2]) - mean_b
                            work_re[f, rev_b] = (xeb2 - preemph * prev_b) * window[j_eb]
                            work_im[f, rev_b] = zero_d
                            prev_b = xeb2
                        else:
                            work_re[f, rev_b] = zero_d
                            work_im[f, rev_b] = zero_d
            # Radix-4 Stage 0 & Stage 1 (zero multiplies)
            for q in range(0, n_quads):
                base0: i64 = q * 4
                if base0 + 3 < h:
                    w0r: f64 = work_re[f, base0]
                    w0i: f64 = work_im[f, base0]
                    w1r: f64 = work_re[f, base0 + 1]
                    w1i: f64 = work_im[f, base0 + 1]
                    w2r: f64 = work_re[f, base0 + 2]
                    w2i: f64 = work_im[f, base0 + 2]
                    w3r: f64 = work_re[f, base0 + 3]
                    w3i: f64 = work_im[f, base0 + 3]
                    t0r: f64 = w0r + w1r
                    t0i: f64 = w0i + w1i
                    t1r: f64 = w0r - w1r
                    t1i: f64 = w0i - w1i
                    t2r: f64 = w2r + w3r
                    t2i: f64 = w2i + w3i
                    t3r: f64 = w2r - w3r
                    t3i: f64 = w2i - w3i
                    work_re[f, base0] = t0r + t2r
                    work_im[f, base0] = t0i + t2i
                    work_re[f, base0 + 2] = t0r - t2r
                    work_im[f, base0 + 2] = t0i - t2i
                    work_re[f, base0 + 1] = t1r + t3i
                    work_im[f, base0 + 1] = t1i - t3r
                    work_re[f, base0 + 3] = t1r - t3i
                    work_im[f, base0 + 3] = t1i + t3r
            # Unit-stride Cooley-Tukey stages s = 2 .. log2_h - 1
            for s in range(2, log2_h):
                half: i64 = 1 << s
                step: i64 = half * 2
                n_blocks: i64 = h >> (s + 1)
                if half + half <= h and half + half <= padded_n:
                    for blk in range(0, n_blocks):
                        base: i64 = blk * step
                        base_hi: i64 = base + half
                        if base >= 0 and base + half <= h and base_hi >= 0 and base_hi + half <= h:
                            for j in range(0, half):
                                c: f64 = cos_tw[half + j]
                                sn: f64 = sin_tw[half + j]
                                br: f64 = work_re[f, base_hi + j]
                                bi: f64 = work_im[f, base_hi + j]
                                vr: f64 = br * c + bi * sn
                                vi: f64 = bi * c - br * sn
                                ar: f64 = work_re[f, base + j]
                                ai: f64 = work_im[f, base + j]
                                work_re[f, base + j] = ar + vr
                                work_im[f, base + j] = ai + vi
                                work_re[f, base_hi + j] = ar - vr
                                work_im[f, base_hi + j] = ai - vi
            # Fused real-FFT unpack -> power spectrum re^2 + im^2 in work_re[f, 0..h]
            z0r: f64 = work_re[f, 0]
            z0i: f64 = work_im[f, 0]
            dc: f64 = z0r + z0i
            nyq: f64 = z0r - z0i
            work_re[f, 0] = dc * dc
            work_re[f, h] = nyq * nyq
            for k in range(1, half_h + 1):
                hk: i64 = h - k
                twk: i64 = h + k
                if k < h and hk >= 1 and hk < h and twk < padded_n:
                    zkr: f64 = work_re[f, k]
                    zki: f64 = work_im[f, k]
                    zhr: f64 = work_re[f, hk]
                    zhi: f64 = work_im[f, hk]
                    er: f64 = half_d * (zkr + zhr)
                    ei: f64 = half_d * (zki - zhi)
                    or_: f64 = half_d * (zki + zhi)
                    oi: f64 = half_d * (zhr - zkr)
                    ck: f64 = cos_tw[twk]
                    sk: f64 = sin_tw[twk]
                    tr: f64 = ck * or_ + sk * oi
                    ti: f64 = ck * oi - sk * or_
                    rk1: f64 = er + tr
                    ik1: f64 = ei + ti
                    rk2: f64 = er - tr
                    ik2: f64 = ti - ei
                    work_re[f, k] = rk1 * rk1 + ik1 * ik1
                    work_re[f, hk] = rk2 * rk2 + ik2 * ik2
            # Fused sparse-support HTK Mel filterbank projection + ln(max(mel, energy_floor))
            for m in range(0, n_mels):
                lo_m: i64 = i64(b_lo[m])
                hi_m: i64 = i64(b_hi[m])
                acc: f64 = zero_d
                if lo_m >= 0 and hi_m <= n_bins and lo_m < hi_m:
                    for b in range(lo_m, hi_m):
                        acc = acc + work_re[f, b] * mel_fb_t[m, b]
                if acc > 0.0:
                    if acc > energy_floor:
                        out_fbank[f, m] = f32(log(acc))
                    else:
                        out_fbank[f, m] = log_floor_val
                else:
                    out_fbank[f, m] = log_floor_val
        return n_frames

    return stdlib_kaldi_fbank_f32


@lru_cache(maxsize=1)
def get_lfr_cmvn_f32() -> Any:
    @verified
    def stdlib_lfr_cmvn_f32(
        feats: Slice2D[f32],
        cmvn_means: Slice[f32],
        cmvn_istd: Slice[f32],
        lfr_m: i64,
        lfr_n: i64,
        cmvn_mode: i64,
        out: MutSlice2D[f32],
    ) -> i64:
        requires(rows(feats) >= 1)
        requires(rows(feats) <= 1000000)
        requires(cols(feats) >= 1)
        requires(cols(feats) <= 4096)
        requires(lfr_m >= 1)
        requires(lfr_m <= 64)
        requires(lfr_n >= 1)
        requires(lfr_n <= 64)
        requires(rows(out) >= 1)
        requires(rows(out) <= 1000000)
        requires(cols(out) >= 1)
        requires(cols(out) <= 262144)
        requires(len(cmvn_means) >= 1)
        requires(len(cmvn_means) <= 262144)
        requires(len(cmvn_istd) >= 1)
        requires(len(cmvn_istd) <= 262144)
        requires(finite(feats))
        requires(finite(cmvn_means))
        requires(finite(cmvn_istd))
        ensures(result >= 1)
        t_in: i64 = rows(feats)
        d_in: i64 = cols(feats)
        t_out: i64 = rows(out)
        out_dim: i64 = cols(out)
        n_means: i64 = len(cmvn_means)
        n_istd: i64 = len(cmvn_istd)
        left_pad: i64 = (lfr_m - 1) // 2
        for i in prange(0, t_out):
            base_t: i64 = i * lfr_n - left_pad
            if cmvn_mode == 0:
                for k in range(0, lfr_m):
                    src_t: i64 = base_t + k
                    if src_t < 0:
                        src_t = 0
                    if src_t >= t_in:
                        src_t = t_in - 1
                    col_base: i64 = k * d_in
                    if col_base >= 0 and col_base + d_in <= out_dim:
                        for d in range(0, d_in):
                            out[i, col_base + d] = feats[src_t, d]
            elif cmvn_mode == 1:
                for k in range(0, lfr_m):
                    src_t: i64 = base_t + k
                    if src_t < 0:
                        src_t = 0
                    if src_t >= t_in:
                        src_t = t_in - 1
                    col_base: i64 = k * d_in
                    if (
                        col_base >= 0
                        and col_base + d_in <= out_dim
                        and col_base + d_in <= n_means
                        and col_base + d_in <= n_istd
                    ):
                        for d in range(0, d_in):
                            out[i, col_base + d] = (
                                feats[src_t, d] - cmvn_means[col_base + d]
                            ) * cmvn_istd[col_base + d]
            else:
                for k in range(0, lfr_m):
                    src_t: i64 = base_t + k
                    if src_t < 0:
                        src_t = 0
                    if src_t >= t_in:
                        src_t = t_in - 1
                    col_base: i64 = k * d_in
                    if (
                        col_base >= 0
                        and col_base + d_in <= out_dim
                        and col_base + d_in <= n_means
                        and col_base + d_in <= n_istd
                    ):
                        for d in range(0, d_in):
                            out[i, col_base + d] = (
                                feats[src_t, d] + cmvn_means[col_base + d]
                            ) * cmvn_istd[col_base + d]
        return t_out

    return stdlib_lfr_cmvn_f32


@lru_cache(maxsize=1)
def _dummy_f32_1() -> Any:
    if np is not None:
        return np.zeros(1, dtype=np.float32)
    return array("f", [0.0])


def pcm16_bytes_to_f32(pcm_bytes: Any) -> Any:
    """Zero-allocation verified inverse of `float32_to_pcm16_bytes`.

    Decodes signed little-endian 16-bit PCM bytes (`bytes`, `bytearray`, `memoryview`,
    or `uint8` `np.ndarray`) directly into `f32` samples in `[-1.0, 32767/32768]`
    (`-32768 -> -1.0`, `0 -> 0.0`, `32767 -> 32767/32768`) in a single `prange` pass
    with zero intermediate `int16` allocations.
    """
    global _PCM16_TO_F32_FN
    if np is not None:
        if isinstance(pcm_bytes, (bytes, bytearray)):
            n_bytes = len(pcm_bytes)
            if n_bytes == 0:
                return np.empty(0, dtype=np.float32)
            if (n_bytes & 1) != 0:
                raise ValueError(f"pcm_bytes length must be even, got {n_bytes}")
            buf: Any = pcm_bytes
        elif isinstance(pcm_bytes, memoryview):
            mv = pcm_bytes.cast("B") if pcm_bytes.c_contiguous else memoryview(pcm_bytes.tobytes())
            n_bytes = len(mv)
            if n_bytes == 0:
                return np.empty(0, dtype=np.float32)
            if (n_bytes & 1) != 0:
                raise ValueError(f"pcm_bytes length must be even, got {n_bytes}")
            buf = mv
        else:
            buf = _as_contig_1d_u8(pcm_bytes)
            n_bytes = int(buf.size)
            if n_bytes == 0:
                return np.empty(0, dtype=np.float32)
            if (n_bytes & 1) != 0:
                raise ValueError(f"pcm_bytes length must be even, got {n_bytes}")
        out = np.empty(n_bytes >> 1, dtype=np.float32)
        kfn = _PCM16_TO_F32_FN
        if kfn is None:
            kfn = get_pcm16_le_u8_to_f32()
            _PCM16_TO_F32_FN = kfn
        kfn(buf, out)
        return out

    if isinstance(pcm_bytes, (bytes, bytearray)):
        raw_u8: Any = pcm_bytes
        n_bytes = len(pcm_bytes)
    elif isinstance(pcm_bytes, memoryview):
        raw_u8 = pcm_bytes.cast("B") if pcm_bytes.c_contiguous else memoryview(pcm_bytes.tobytes())
        n_bytes = len(raw_u8)
    else:
        raw_u8 = array("B", (int(b) for b in pcm_bytes))
        n_bytes = len(raw_u8)
    if n_bytes == 0:
        return []
    if (n_bytes & 1) != 0:
        raise ValueError(f"pcm_bytes length must be even, got {n_bytes}")
    out_py = array("f", [0.0]) * (n_bytes >> 1)
    kfn = _PCM16_TO_F32_FN
    if kfn is None:
        kfn = get_pcm16_le_u8_to_f32()
        _PCM16_TO_F32_FN = kfn
    kfn(raw_u8, out_py)
    return list(out_py)


def pcm16_trim_preemphasis_rms_clamp_f32(
    pcm_bytes: Any,
    threshold: float = 0.01,
    coeff: float = 0.97,
    gain: float = 1.0,
    limit: float = 1.0,
    out: Any = None,
) -> PyTuple[Any, float, int, int]:
    """Single-pass fused Voice Ingress: PCM16 decode + silence trim + preemphasis + RMS + clamp.

    Returns `(trimmed_audio, rms_energy, start, end)` where:
      - `trimmed_audio` is a zero-copy view `out[:span]` when `out` is provided
        (or a newly allocated `f32` array/list slice of length `span`),
      - `rms_energy` is `sqrt(sum(y[k]^2) / span)` over the preemphasized trimmed signal
        using an `f64` accumulator (`0.0` if all silent),
      - `(start, end)` are sample indices with exclusive `end` (`span = end - start`),
        matching `silence_trim_bounds_f32` (`(0, 0)` if empty or all silent).
    """
    global _PCM16_TRIM_PREEMPH_FN, _RMS_SUMSQ_FN, _PCM_CLAMP_INPLACE_FN
    thr = _check_finite_f32(threshold, "threshold", nonneg=True)
    c = _check_finite_f32(coeff, "coeff")
    g = _check_finite_f32(gain, "gain")
    lim = _check_finite_f32(limit, "limit", nonneg=True)

    if np is not None:
        if out is not None:
            if not (
                isinstance(out, np.ndarray)
                and out.dtype == np.float32
                and out.ndim == 1
                and out.flags.c_contiguous
                and out.flags.writeable
            ):
                raise ValueError("out must be a writable contiguous 1D float32 numpy.ndarray")
        if isinstance(pcm_bytes, (bytes, bytearray)):
            n_bytes = len(pcm_bytes)
            if n_bytes == 0:
                empty = out[:0] if out is not None else np.empty(0, dtype=np.float32)
                return empty, 0.0, 0, 0
            if (n_bytes & 1) != 0:
                raise ValueError(f"pcm_bytes length must be even, got {n_bytes}")
            buf: Any = pcm_bytes
        elif isinstance(pcm_bytes, memoryview):
            mv = pcm_bytes.cast("B") if pcm_bytes.c_contiguous else memoryview(pcm_bytes.tobytes())
            n_bytes = len(mv)
            if n_bytes == 0:
                empty = out[:0] if out is not None else np.empty(0, dtype=np.float32)
                return empty, 0.0, 0, 0
            if (n_bytes & 1) != 0:
                raise ValueError(f"pcm_bytes length must be even, got {n_bytes}")
            buf = mv
        else:
            buf = _as_contig_1d_u8(pcm_bytes)
            n_bytes = int(buf.size)
            if n_bytes == 0:
                empty = out[:0] if out is not None else np.empty(0, dtype=np.float32)
                return empty, 0.0, 0, 0
            if (n_bytes & 1) != 0:
                raise ValueError(f"pcm_bytes length must be even, got {n_bytes}")

        n_samples = n_bytes >> 1
        if out is None:
            out_arr = np.empty(n_samples, dtype=np.float32)
        else:
            if int(out.size) < n_samples:
                raise ValueError(f"out length must be >= {n_samples}, got {out.size}")
            out_arr = out

        out_bounds = np.empty(2, dtype=np.int64)
        tp_fn = _PCM16_TRIM_PREEMPH_FN
        if tp_fn is None:
            tp_fn = get_pcm16_trim_preemphasis_f32()
            _PCM16_TRIM_PREEMPH_FN = tp_fn
        span = int(tp_fn(buf, thr, c, out_arr, out_bounds))
        if span <= 0:
            return out_arr[:0], 0.0, 0, 0
        start = int(out_bounds[0])
        end = int(out_bounds[1])
        trimmed = out_arr[:span]

        rms_fn = _RMS_SUMSQ_FN
        if rms_fn is None:
            rms_fn = get_rms_sumsq_f32()
            _RMS_SUMSQ_FN = rms_fn
        sumsq = float(rms_fn(trimmed))
        rms = math.sqrt(sumsq / float(span))

        if g != 1.0 or lim < (1.0 + abs(c)):
            clamp_fn = _PCM_CLAMP_INPLACE_FN
            if clamp_fn is None:
                clamp_fn = get_pcm_clamp_inplace_f32()
                _PCM_CLAMP_INPLACE_FN = clamp_fn
            clamp_fn(trimmed, g, lim)
        return trimmed, rms, start, end

    if isinstance(pcm_bytes, (bytes, bytearray)):
        raw_u8: Any = pcm_bytes
        n_bytes = len(pcm_bytes)
    elif isinstance(pcm_bytes, memoryview):
        raw_u8 = pcm_bytes.cast("B") if pcm_bytes.c_contiguous else memoryview(pcm_bytes.tobytes())
        n_bytes = len(raw_u8)
    else:
        raw_u8 = array("B", (int(b) for b in pcm_bytes))
        n_bytes = len(raw_u8)
    if n_bytes == 0:
        return [], 0.0, 0, 0
    if (n_bytes & 1) != 0:
        raise ValueError(f"pcm_bytes length must be even, got {n_bytes}")
    n_samples = n_bytes >> 1
    out_py = array("f", [0.0]) * n_samples if out is None else out
    if len(out_py) < n_samples:
        raise ValueError(f"out length must be >= {n_samples}, got {len(out_py)}")
    out_bounds_py = array("q", [0, 0])
    tp_fn = _PCM16_TRIM_PREEMPH_FN
    if tp_fn is None:
        tp_fn = get_pcm16_trim_preemphasis_f32()
        _PCM16_TRIM_PREEMPH_FN = tp_fn
    span = int(tp_fn(raw_u8, thr, c, out_py, out_bounds_py))
    if span <= 0:
        return out_py[:0] if out is not None else [], 0.0, 0, 0
    start = int(out_bounds_py[0])
    end = int(out_bounds_py[1])
    trimmed_py = out_py[:span]

    rms_fn = _RMS_SUMSQ_FN
    if rms_fn is None:
        rms_fn = get_rms_sumsq_f32()
        _RMS_SUMSQ_FN = rms_fn
    sumsq = float(rms_fn(trimmed_py))
    rms = math.sqrt(sumsq / float(span))

    if g != 1.0 or lim < (1.0 + abs(c)):
        clamp_fn = _PCM_CLAMP_INPLACE_FN
        if clamp_fn is None:
            clamp_fn = get_pcm_clamp_inplace_f32()
            _PCM_CLAMP_INPLACE_FN = clamp_fn
        clamp_fn(trimmed_py, g, lim)
        if out is not None:
            out_py[:span] = trimmed_py
    return (out_py[:span] if out is not None else list(trimmed_py)), rms, start, end


def kaldi_fbank_f32(
    wav: Any,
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
) -> Any:
    """Single-pass fused verified Kaldi FBank (`[num_frames, num_mel_bins]`, `f32`).

    Implements exact `torchaudio.compliance.kaldi.fbank` / `kaldi_native_fbank`
    semantics in ONE `prange`-parallel verified C11 kernel with zero per-frame heap
    allocations and full `f64`-internal FFT/power/Mel accumulation:
      1. Framing (`snip_edges=True` or Kaldi symmetric-reflected `snip_edges=False`).
      2. Per-frame `f64`-accumulated DC offset subtraction (`remove_dc_offset=True`).
      3. Per-frame Kaldi preemphasis (`y[0] = x[0]*(1-c)`, `y[k] = x[k] - c*x[k-1]`).
      4. Non-periodic windowing (`povey`, `hamming`, `hanning`/`hann`, `rectangular`, `blackman`).
      5. Zero-pad to `next_pow2(frame_len)` -> half-size `f64` Radix-2 FFT -> power spectrum.
      6. Sparse-support HTK Mel filterbank (`1127 * ln(1 + f / 700)`) + `ln(max(mel, energy_floor))`.
    """
    global _KALDI_FBANK_FN
    if np is None:
        raise ImportError("kaldi_fbank_f32 requires numpy")
    sr = int(sample_rate)
    if sr < 1:
        raise ValueError(f"sample_rate must be >= 1, got {sr}")
    n_mels = int(num_mel_bins)
    if n_mels < 1 or n_mels > 2048:
        raise ValueError(f"num_mel_bins must be in [1, 2048], got {n_mels}")
    fl_ms = float(frame_length_ms)
    fs_ms = float(frame_shift_ms)
    if not math.isfinite(fl_ms) or fl_ms <= 0.0:
        raise ValueError(f"frame_length_ms must be finite and > 0, got {frame_length_ms!r}")
    if not math.isfinite(fs_ms) or fs_ms <= 0.0:
        raise ValueError(f"frame_shift_ms must be finite and > 0, got {frame_shift_ms!r}")
    frame_len = int(round(sr * fl_ms / 1000.0))
    frame_shift = int(round(sr * fs_ms / 1000.0))
    if frame_len < 1 or frame_len > 4096:
        raise ValueError(f"computed frame_len={frame_len} must be in [1, 4096]")
    if frame_shift < 1 or frame_shift > 65536:
        raise ValueError(f"computed frame_shift={frame_shift} must be in [1, 65536]")
    padded_n = max(16, _next_pow2(frame_len))
    if padded_n > 4096:
        raise ValueError(f"padded_window_size={padded_n} exceeds supported max 4096")
    _check_finite_f32(preemphasis_coeff, "preemphasis_coeff")
    pre_d = float(preemphasis_coeff)
    floor_f = _check_finite_f32(energy_floor, "energy_floor", nonneg=True)
    if floor_f <= 0.0:
        raise ValueError(f"energy_floor must be strictly positive in float32, got {energy_floor!r}")
    floor_d = float(floor_f)
    lf = float(low_freq)
    hf = float(high_freq)
    nyquist = 0.5 * float(sr)
    if not math.isfinite(lf) or lf < 0.0 or lf >= nyquist:
        raise ValueError(f"low_freq must be finite in [0, {nyquist}), got {low_freq!r}")
    if not math.isfinite(hf):
        raise ValueError(f"high_freq must be finite, got {high_freq!r}")
    eff_high = nyquist + hf if hf <= 0.0 else hf
    if eff_high <= lf or eff_high > nyquist:
        raise ValueError(
            f"effective high_freq={eff_high} must satisfy low_freq ({lf}) < high_freq <= nyquist ({nyquist})"
        )
    wtype = str(window_type).strip().lower()
    win, mel_fb_t = _kaldi_window_and_mel_f64(sr, n_mels, frame_len, padded_n, wtype, lf, hf)

    sa = _as_contig_1d_f32(wav)
    n_sig = int(sa.size)
    if n_sig == 0:
        return np.empty((0, n_mels), dtype=np.float32)
    if snip_edges:
        if n_sig < frame_len:
            if not bool(np.all(np.isfinite(sa))):
                raise ValueError("wav must contain only finite float32 values")
            return np.empty((0, n_mels), dtype=np.float32)
        num_frames = 1 + (n_sig - frame_len) // frame_shift
    else:
        num_frames = (n_sig + frame_shift // 2) // frame_shift
        if num_frames == 0:
            if not bool(np.all(np.isfinite(sa))):
                raise ValueError("wav must contain only finite float32 values")
            return np.empty((0, n_mels), dtype=np.float32)

    h = padded_n // 2
    n_bins = h + 1
    log2_h = h.bit_length() - 1
    cos_tw, sin_tw = _fft_stage_twiddles_f64(padded_n)
    out = np.empty((num_frames, n_mels), dtype=np.float32)
    chunk = min(num_frames, 4096)
    work_re = np.empty((chunk, n_bins), dtype=np.float64)
    work_im = np.empty((chunk, h), dtype=np.float64)
    kfn = _KALDI_FBANK_FN
    if kfn is None:
        kfn = get_kaldi_fbank_f32()
        _KALDI_FBANK_FN = kfn
    dc_flag = 1 if remove_dc_offset else 0
    snip_flag = 1 if snip_edges else 0
    for start in range(0, num_frames, chunk):
        end = min(start + chunk, num_frames)
        c = end - start
        kfn(
            sa,
            win,
            cos_tw,
            sin_tw,
            mel_fb_t,
            frame_shift,
            start,
            log2_h,
            pre_d,
            dc_flag,
            snip_flag,
            floor_d,
            work_re[:c],
            work_im[:c],
            out[start:end],
        )
    return out


def lfr_cmvn_f32(
    feats_2d: Any,
    lfr_m: int = 7,
    lfr_n: int = 6,
    cmvn_means: Any = None,
    cmvn_istd: Any = None,
    *,
    add_shift: bool = False,
) -> Any:
    """Single-pass fused verified LFR stacking + optional affine CMVN (`[T_lfr, lfr_m * D]`, `f32`).

    Fuses FunASR/Kaldi Low Frame Rate stacking (left-padding `(lfr_m - 1) // 2` copies of
    frame `0`, right-padding the last frame as needed, striding by `lfr_n`, stacking `lfr_m`
    consecutive frames of width `D` into `T_lfr = ceil(T / lfr_n)` output rows) with optional
    affine CMVN in ONE `prange`-parallel verified pass:
      - `add_shift=False` (default, standard Kaldi / FireRedASR2): `(x - cmvn_means) * cmvn_istd`
      - `add_shift=True` (FunASR `am.mvn` convention): `(x + cmvn_means) * cmvn_istd`
    """
    global _LFR_CMVN_FN
    if np is None:
        raise ImportError("lfr_cmvn_f32 requires numpy")
    m = int(lfr_m)
    n = int(lfr_n)
    if m < 1 or m > 64:
        raise ValueError(f"lfr_m must be in [1, 64], got {m}")
    if n < 1 or n > 64:
        raise ValueError(f"lfr_n must be in [1, 64], got {n}")
    fa = np.ascontiguousarray(feats_2d, dtype=np.float32)
    if fa.ndim != 2:
        raise ValueError(f"lfr_cmvn_f32 expects a 2D [T, D] array, got shape {fa.shape}")
    t_in, d_in = fa.shape
    if d_in < 1 or d_in > 4096:
        raise ValueError(f"feature dimension D must be in [1, 4096], got {d_in}")
    out_dim = m * d_in
    if t_in == 0:
        return np.empty((0, out_dim), dtype=np.float32)
    t_lfr = (t_in + n - 1) // n

    def _resolve_cmvn_vec(vec: Any, name: str, default_fill: float) -> Any:
        if vec is None:
            return np.full(out_dim, default_fill, dtype=np.float32)
        arr = np.ascontiguousarray(vec, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[0] == 1:
            arr = arr.ravel()
        elif arr.ndim != 1:
            raise ValueError(f"{name} must be 1D (or shape (1, K)), got shape {arr.shape}")
        if arr.size == out_dim:
            return arr
        if arr.size == d_in and m > 1:
            return np.ascontiguousarray(np.tile(arr, m), dtype=np.float32)
        raise ValueError(
            f"{name} length must be {out_dim} (lfr_m * D) or {d_in} (D), got {arr.size}"
        )

    if cmvn_means is None and cmvn_istd is None:
        means_arr = _dummy_f32_1()
        istd_arr = _dummy_f32_1()
        cmvn_mode = 0
    else:
        means_arr = _resolve_cmvn_vec(cmvn_means, "cmvn_means", 0.0)
        istd_arr = _resolve_cmvn_vec(cmvn_istd, "cmvn_istd", 1.0)
        cmvn_mode = 2 if add_shift else 1

    out = np.empty((t_lfr, out_dim), dtype=np.float32)
    kfn = _LFR_CMVN_FN
    if kfn is None:
        kfn = get_lfr_cmvn_f32()
        _LFR_CMVN_FN = kfn
    kfn(fa, means_arr, istd_arr, m, n, cmvn_mode, out)
    return out


# ---------------------------------------------------------------------------
# Audio DSP v3.5: Fused Whisper Mel Ingress & Fused Kaldi FBank + LFR + CMVN
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def get_pcm16_decode_resample_f32() -> Any:
    """Single-pass fused LE PCM16 byte decode (`i16 / 32768.0`) + linear resample into `out`.

    Decodes signed little-endian 16-bit PCM bytes directly into the resampled `f32`
    destination buffer (`out`) in ONE `prange` pass with zero intermediate PCM `f32` array.
    When `len(out) == len(pcm_bytes) // 2` (`src_sr == dst_sr`), performs a direct decode copy.
    """

    @verified
    def stdlib_pcm16_decode_resample_f32(
        pcm_bytes: Slice[u8],
        out: MutSlice[f32],
    ) -> i64:
        requires(len(pcm_bytes) >= 2)
        requires(len(pcm_bytes) <= 100000000)
        requires(len(out) >= 1)
        requires(len(out) <= 50000000)
        ensures(result >= 1)
        n_bytes: i64 = len(pcm_bytes)
        n_src: i64 = n_bytes // 2
        n_out: i64 = len(out)
        scale_pcm: f32 = f32(1.0 / 32768.0)
        if n_src <= 1:
            lo0: i64 = i64(pcm_bytes[0])
            hi0: i64 = i64(pcm_bytes[1])
            s0: i64 = lo0 | (hi0 << 8)
            if s0 >= 32768:
                s0 = s0 - 65536
            v0: f32 = f32(s0) * scale_pcm
            for i in prange(0, n_out):
                out[i] = v0
            return n_out
        if n_out == n_src:
            for i in prange(0, n_out):
                j: i64 = i * 2
                if j >= 0 and j + 1 < n_bytes:
                    lo: i64 = i64(pcm_bytes[j])
                    hi: i64 = i64(pcm_bytes[j + 1])
                    s: i64 = lo | (hi << 8)
                    if s >= 32768:
                        s = s - 65536
                    out[i] = f32(s) * scale_pcm
                else:
                    out[i] = f32(0.0)
            return n_out
        if n_out <= 1:
            lo1: i64 = i64(pcm_bytes[0])
            hi1: i64 = i64(pcm_bytes[1])
            s1: i64 = lo1 | (hi1 << 8)
            if s1 >= 32768:
                s1 = s1 - 65536
            out[0] = f32(s1) * scale_pcm
            return n_out
        last: i64 = n_src - 1
        denom: i64 = n_out - 1
        step: f64 = f64(last) / f64(denom)
        for i in prange(0, n_out):
            pos: f64 = f64(i) * step
            lo_idx: i64 = i64(pos)
            if lo_idx < 0:
                lo_idx = 0
            if lo_idx >= last:
                lo_idx = last - 1
            hi_idx: i64 = lo_idx + 1
            frac: f64 = pos - f64(lo_idx)
            if frac < 0.0:
                frac = 0.0
            if frac > 1.0:
                frac = 1.0
            j_lo: i64 = lo_idx * 2
            j_hi: i64 = hi_idx * 2
            a: f64 = 0.0
            b: f64 = 0.0
            if j_lo >= 0 and j_lo + 1 < n_bytes:
                la: i64 = i64(pcm_bytes[j_lo])
                ha: i64 = i64(pcm_bytes[j_lo + 1])
                sa: i64 = la | (ha << 8)
                if sa >= 32768:
                    sa = sa - 65536
                a = f64(f32(sa) * scale_pcm)
            if j_hi >= 0 and j_hi + 1 < n_bytes:
                lb: i64 = i64(pcm_bytes[j_hi])
                hb: i64 = i64(pcm_bytes[j_hi + 1])
                sb: i64 = lb | (hb << 8)
                if sb >= 32768:
                    sb = sb - 65536
                b = f64(f32(sb) * scale_pcm)
            out[i] = f32(a + frac * (b - a))
        return n_out

    return stdlib_pcm16_decode_resample_f32


@lru_cache(maxsize=1)
def get_pcm16_resample_whisper_mel_pad_f32() -> Any:
    """Fused sparse Mel projection + `log10` floor + Whisper dynamic-range clamp + norm + pad.

    Exact Whisper / Qwen2-Audio / Qwen3-Omni formula over `f in [0, valid_frames)`:
      1. `mel[m, f] = sum_{b=b_lo[m]}^{b_hi[m]-1} power[f, b] * mel_fb_t[m, b]`
      2. `x[m, f] = log(max(mel[m, f], log_floor)) * log_scale` (`log_scale = log10(e)`)
      3. `max_x = max_{m, f < valid_frames} x[m, f]`
      4. `out_mel[m, f] = (max(x[m, f], max_x - 8.0) + 4.0) / 4.0`
      5. `out_mel[m, f] = 0.0` for `f in [valid_frames, cols(out_mel))`

    Writes transposed `[n_mels, n_frames_pad]` directly into `out_mel` and returns `valid_frames`.
    """

    @verified
    def stdlib_pcm16_resample_whisper_mel_pad_f32(
        power: Slice2D[f32],
        mel_fb_t: Slice2D[f32],
        log_floor: f32,
        log_scale: f32,
        valid_frames: i64,
        out_mel: MutSlice2D[f32],
    ) -> i64:
        requires(rows(power) >= 1)
        requires(rows(power) <= 1000000)
        requires(cols(power) >= 1)
        requires(cols(power) <= 4096)
        requires(rows(mel_fb_t) >= 1)
        requires(rows(mel_fb_t) <= 2048)
        requires(cols(mel_fb_t) == cols(power))
        requires(rows(out_mel) == rows(mel_fb_t))
        requires(cols(out_mel) >= 1)
        requires(cols(out_mel) <= 1000000)
        requires(valid_frames >= 1)
        requires(valid_frames <= rows(power))
        requires(valid_frames <= cols(out_mel))
        requires(finite(power))
        requires(finite(mel_fb_t))
        requires(finite(log_floor))
        requires(log_floor > 0.0)
        requires(finite(log_scale))
        ensures(result >= 1)
        n_bins: i64 = cols(power)
        n_mels: i64 = rows(mel_fb_t)
        n_pad: i64 = cols(out_mel)
        log_floor_val: f32 = log(log_floor) * log_scale
        zero_f: f32 = f32(0.0)
        clamp_span: f32 = f32(8.0)
        bias: f32 = f32(4.0)
        inv_scale: f32 = f32(0.25)

        # Precompute exact nonzero [b_lo[m], b_hi[m]) support per mel filter once
        b_lo: LocalArray[i32, 2048] = local_array(i32, 2048)
        b_hi: LocalArray[i32, 2048] = local_array(i32, 2048)
        for m in range(0, n_mels):
            lo: i64 = n_bins
            hi: i64 = 0
            for b in range(0, n_bins):
                if mel_fb_t[m, b] != zero_f:
                    if b < lo:
                        lo = b
                    hi = b + 1
            if lo >= hi:
                lo = 0
                hi = 0
            b_lo[m] = i32(lo)
            b_hi[m] = i32(hi)

        # Pass 1: sparse Mel projection + log10 floor, transposed into [n_mels, n_pad]
        for m in prange(0, n_mels):
            lo_m: i64 = i64(b_lo[m])
            hi_m: i64 = i64(b_hi[m])
            for f in range(0, valid_frames):
                acc: f32 = zero_f
                if lo_m >= 0 and hi_m <= n_bins and lo_m < hi_m:
                    for b in range(lo_m, hi_m):
                        acc = acc + power[f, b] * mel_fb_t[m, b]
                if acc > 0.0:
                    if acc > log_floor:
                        out_mel[m, f] = log(acc) * log_scale
                    else:
                        out_mel[m, f] = log_floor_val
                else:
                    out_mel[m, f] = log_floor_val

        # Pass 2: global max over valid [n_mels, valid_frames) region
        max_x: f32 = log_floor_val
        for m in range(0, n_mels):
            for f in range(0, valid_frames):
                v: f32 = out_mel[m, f]
                if v > max_x:
                    max_x = v

        # Pass 3: inline Whisper dynamic-range clamp + norm + trailing zero pad (avoids 2nd prange wakeup)
        min_x: f32 = max_x - clamp_span
        for m in range(0, n_mels):
            for f in range(0, valid_frames):
                vx: f32 = out_mel[m, f]
                if vx < min_x:
                    vx = min_x
                out_mel[m, f] = (vx + bias) * inv_scale
            for f in range(valid_frames, n_pad):
                out_mel[m, f] = zero_f
        return valid_frames

    return stdlib_pcm16_resample_whisper_mel_pad_f32


@lru_cache(maxsize=1)
def get_kaldi_fbank_lfr_cmvn_f32() -> Any:
    """Single-pass fused Kaldi FBank + LFR frame stacking + affine CMVN (`[T_lfr, lfr_m * n_mels]`).

    Zero `(T_frames, n_mels)` intermediate allocation: for each output LFR row `i`,
    computes only the `lfr_m` strided frames needed directly from `samples`, applies
    Kaldi framing + DC removal + preemphasis + window + Radix-2 FFT + power + sparse
    HTK Mel projection + `ln(max(mel, energy_floor))`, and writes the CMVN-normalized
    result directly to `out[i, k * n_mels + m]`:
      - `cmvn_mode == 1`: `(x - cmvn_shift) * cmvn_istd` (standard Kaldi / FireRedASR2)
      - `cmvn_mode == 2`: `(x + cmvn_shift) * cmvn_istd` (FunASR `am.mvn` convention)
      - `cmvn_mode == 0`: no CMVN (`x`)
    """

    @verified
    def stdlib_kaldi_fbank_lfr_cmvn_f32(
        samples: Slice[f32],
        window: Slice[f64],
        cos_tw: Slice[f64],
        sin_tw: Slice[f64],
        mel_fb_t: Slice2D[f64],
        cmvn_shift: Slice[f32],
        cmvn_istd: Slice[f32],
        frame_shift: i64,
        total_frames: i64,
        lfr_offset: i64,
        lfr_m: i64,
        lfr_n: i64,
        cmvn_mode: i64,
        log2_h: i64,
        preemph: f64,
        remove_dc: i64,
        snip_edges: i64,
        energy_floor: f64,
        work_re: MutSlice2D[f64],
        work_im: MutSlice2D[f64],
        out: MutSlice2D[f32],
    ) -> i64:
        requires(len(samples) >= 1)
        requires(len(samples) <= 50000000)
        requires(len(window) >= 1)
        requires(len(window) <= 4096)
        requires(len(cos_tw) >= 16)
        requires(len(cos_tw) <= 4096)
        requires(len(sin_tw) == len(cos_tw))
        requires(len(window) <= len(cos_tw))
        requires(rows(mel_fb_t) >= 1)
        requires(rows(mel_fb_t) <= 2048)
        requires(cols(mel_fb_t) >= 9)
        requires(cols(mel_fb_t) <= 2049)
        requires(len(cmvn_shift) >= 1)
        requires(len(cmvn_shift) <= 262144)
        requires(len(cmvn_istd) >= 1)
        requires(len(cmvn_istd) <= 262144)
        requires(frame_shift >= 1)
        requires(frame_shift <= 65536)
        requires(total_frames >= 1)
        requires(total_frames <= 10000000)
        requires(lfr_offset >= 0)
        requires(lfr_offset <= 10000000)
        requires(lfr_m >= 1)
        requires(lfr_m <= 64)
        requires(lfr_n >= 1)
        requires(lfr_n <= 64)
        requires(log2_h >= 3)
        requires(log2_h <= 11)
        requires(energy_floor > 0.0)
        requires(rows(work_re) >= 1)
        requires(rows(work_re) <= 1000000)
        requires(cols(work_re) == cols(mel_fb_t))
        requires(rows(work_im) == rows(work_re))
        requires(cols(work_im) == cols(mel_fb_t) - 1)
        requires(rows(out) == rows(work_re))
        requires(cols(out) >= 1)
        requires(cols(out) <= 262144)
        requires(finite(samples))
        requires(finite(window))
        requires(finite(cos_tw))
        requires(finite(sin_tw))
        requires(finite(mel_fb_t))
        requires(finite(cmvn_shift))
        requires(finite(cmvn_istd))
        requires(finite(preemph))
        requires(finite(energy_floor))
        ensures(result >= 1)
        n_sig: i64 = len(samples)
        frame_len: i64 = len(window)
        padded_n: i64 = len(cos_tw)
        n_bins: i64 = cols(mel_fb_t)
        h: i64 = n_bins - 1
        n_mels: i64 = rows(mel_fb_t)
        t_chunk: i64 = rows(work_re)
        out_dim: i64 = cols(out)
        n_shift: i64 = len(cmvn_shift)
        n_istd: i64 = len(cmvn_istd)
        left_pad: i64 = (lfr_m - 1) // 2
        log_floor_val: f32 = f32(log(energy_floor))
        zero_d: f64 = 0.0
        half_d: f64 = 0.5
        brev: LocalArray[i32, 2048] = local_array(i32, 2048)
        shift: i64 = 11 - log2_h
        for k in range(0, h):
            r: i64 = bitrev(k, 11) >> shift
            if r < 0:
                r = 0
            if r >= h:
                r = h - 1
            brev[k] = i32(r)
        b_lo: LocalArray[i32, 2048] = local_array(i32, 2048)
        b_hi: LocalArray[i32, 2048] = local_array(i32, 2048)
        for m in range(0, n_mels):
            lo: i64 = n_bins
            hi: i64 = 0
            for b in range(0, n_bins):
                if mel_fb_t[m, b] != zero_d:
                    if b < lo:
                        lo = b
                    hi = b + 1
            if lo >= hi:
                lo = 0
                hi = 0
            b_lo[m] = i32(lo)
            b_hi[m] = i32(hi)
        n_quads: i64 = h >> 2
        half_h: i64 = h >> 1
        frame_pairs: i64 = frame_len >> 1
        half_shift: i64 = frame_shift >> 1
        half_flen: i64 = frame_len >> 1
        per_sig: i64 = 2 * n_sig
        for i in prange(0, t_chunk):
            base_t: i64 = (lfr_offset + i) * lfr_n - left_pad
            prev_f_idx: i64 = -1
            for slot in range(0, lfr_m):
                f_idx: i64 = base_t + slot
                if f_idx < 0:
                    f_idx = 0
                if f_idx >= total_frames:
                    f_idx = total_frames - 1
                need_compute: i64 = 1
                if slot > 0 and f_idx == prev_f_idx:
                    need_compute = 0
                prev_f_idx = f_idx
                if need_compute != 0:
                    f_start: i64 = f_idx * frame_shift
                    if snip_edges == 0:
                        f_start = f_start + half_shift - half_flen
                    done_load: i64 = 0
                    if f_start >= 0:
                        if f_start + frame_len <= n_sig:
                            mean_d: f64 = zero_d
                            if remove_dc != 0:
                                sum_dc: f64 = 0.0
                                for k in range(0, frame_len):
                                    sum_dc = sum_dc + f64(samples[f_start + k])
                                mean_d = sum_dc / f64(frame_len)
                            prev_x: f64 = f64(samples[f_start]) - mean_d
                            for k in range(0, frame_pairs):
                                rev: i64 = i64(brev[k])
                                j_e: i64 = k * 2
                                j_o: i64 = j_e + 1
                                if rev >= 0 and rev < h and j_o < frame_len:
                                    xe: f64 = f64(samples[f_start + j_e]) - mean_d
                                    xo: f64 = f64(samples[f_start + j_o]) - mean_d
                                    work_re[i, rev] = (xe - preemph * prev_x) * window[j_e]
                                    work_im[i, rev] = (xo - preemph * xe) * window[j_o]
                                    prev_x = xo
                            k_zero: i64 = frame_pairs
                            if frame_pairs * 2 < frame_len:
                                if frame_pairs < h:
                                    rev_odd: i64 = i64(brev[frame_pairs])
                                    j_last: i64 = frame_pairs * 2
                                    if rev_odd >= 0 and rev_odd < h and j_last < frame_len:
                                        xl: f64 = f64(samples[f_start + j_last]) - mean_d
                                        work_re[i, rev_odd] = (xl - preemph * prev_x) * window[j_last]
                                        work_im[i, rev_odd] = zero_d
                                k_zero = frame_pairs + 1
                            for k in range(k_zero, h):
                                rev_z: i64 = i64(brev[k])
                                if rev_z >= 0 and rev_z < h:
                                    work_re[i, rev_z] = zero_d
                                    work_im[i, rev_z] = zero_d
                            done_load = 1
                    if done_load == 0:
                        mean_b: f64 = zero_d
                        if remove_dc != 0:
                            sum_dcb: f64 = 0.0
                            for k in range(0, frame_len):
                                sb: i64 = f_start + k
                                if sb < 0 or sb >= n_sig:
                                    rmb: i64 = sb % per_sig
                                    if rmb < 0:
                                        rmb = rmb + per_sig
                                    if rmb >= n_sig:
                                        rmb = per_sig - 1 - rmb
                                    sb = rmb
                                if sb < 0:
                                    sb = 0
                                if sb >= n_sig:
                                    sb = n_sig - 1
                                sum_dcb = sum_dcb + f64(samples[sb])
                            mean_b = sum_dcb / f64(frame_len)
                        s0: i64 = f_start
                        if s0 < 0 or s0 >= n_sig:
                            rm0: i64 = s0 % per_sig
                            if rm0 < 0:
                                rm0 = rm0 + per_sig
                            if rm0 >= n_sig:
                                rm0 = per_sig - 1 - rm0
                            s0 = rm0
                        if s0 < 0:
                            s0 = 0
                        if s0 >= n_sig:
                            s0 = n_sig - 1
                        prev_b: f64 = f64(samples[s0]) - mean_b
                        for k in range(0, h):
                            rev_b: i64 = i64(brev[k])
                            if rev_b >= 0 and rev_b < h:
                                j_eb: i64 = k * 2
                                j_ob: i64 = j_eb + 1
                                if j_ob < frame_len:
                                    se: i64 = f_start + j_eb
                                    if se < 0 or se >= n_sig:
                                        rme: i64 = se % per_sig
                                        if rme < 0:
                                            rme = rme + per_sig
                                        if rme >= n_sig:
                                            rme = per_sig - 1 - rme
                                        se = rme
                                    if se < 0:
                                        se = 0
                                    if se >= n_sig:
                                        se = n_sig - 1
                                    so: i64 = f_start + j_ob
                                    if so < 0 or so >= n_sig:
                                        rmo: i64 = so % per_sig
                                        if rmo < 0:
                                            rmo = rmo + per_sig
                                        if rmo >= n_sig:
                                            rmo = per_sig - 1 - rmo
                                        so = rmo
                                    if so < 0:
                                        so = 0
                                    if so >= n_sig:
                                        so = n_sig - 1
                                    xeb: f64 = f64(samples[se]) - mean_b
                                    xob: f64 = f64(samples[so]) - mean_b
                                    work_re[i, rev_b] = (xeb - preemph * prev_b) * window[j_eb]
                                    work_im[i, rev_b] = (xob - preemph * xeb) * window[j_ob]
                                    prev_b = xob
                                elif j_eb < frame_len:
                                    se2: i64 = f_start + j_eb
                                    if se2 < 0 or se2 >= n_sig:
                                        rme2: i64 = se2 % per_sig
                                        if rme2 < 0:
                                            rme2 = rme2 + per_sig
                                        if rme2 >= n_sig:
                                            rme2 = per_sig - 1 - rme2
                                        se2 = rme2
                                    if se2 < 0:
                                        se2 = 0
                                    if se2 >= n_sig:
                                        se2 = n_sig - 1
                                    xeb2: f64 = f64(samples[se2]) - mean_b
                                    work_re[i, rev_b] = (xeb2 - preemph * prev_b) * window[j_eb]
                                    work_im[i, rev_b] = zero_d
                                    prev_b = xeb2
                                else:
                                    work_re[i, rev_b] = zero_d
                                    work_im[i, rev_b] = zero_d
                    # Radix-4 Stage 0 & Stage 1 (zero multiplies)
                    for q in range(0, n_quads):
                        base0: i64 = q * 4
                        if base0 + 3 < h:
                            w0r: f64 = work_re[i, base0]
                            w0i: f64 = work_im[i, base0]
                            w1r: f64 = work_re[i, base0 + 1]
                            w1i: f64 = work_im[i, base0 + 1]
                            w2r: f64 = work_re[i, base0 + 2]
                            w2i: f64 = work_im[i, base0 + 2]
                            w3r: f64 = work_re[i, base0 + 3]
                            w3i: f64 = work_im[i, base0 + 3]
                            t0r: f64 = w0r + w1r
                            t0i: f64 = w0i + w1i
                            t1r: f64 = w0r - w1r
                            t1i: f64 = w0i - w1i
                            t2r: f64 = w2r + w3r
                            t2i: f64 = w2i + w3i
                            t3r: f64 = w2r - w3r
                            t3i: f64 = w2i - w3i
                            work_re[i, base0] = t0r + t2r
                            work_im[i, base0] = t0i + t2i
                            work_re[i, base0 + 2] = t0r - t2r
                            work_im[i, base0 + 2] = t0i - t2i
                            work_re[i, base0 + 1] = t1r + t3i
                            work_im[i, base0 + 1] = t1i - t3r
                            work_re[i, base0 + 3] = t1r - t3i
                            work_im[i, base0 + 3] = t1i + t3r
                    # Unit-stride Cooley-Tukey stages s = 2 .. log2_h - 1
                    for s in range(2, log2_h):
                        half: i64 = 1 << s
                        step: i64 = half * 2
                        n_blocks: i64 = h >> (s + 1)
                        if half + half <= h and half + half <= padded_n:
                            for blk in range(0, n_blocks):
                                base: i64 = blk * step
                                base_hi: i64 = base + half
                                if base >= 0 and base + half <= h and base_hi >= 0 and base_hi + half <= h:
                                    for j in range(0, half):
                                        c: f64 = cos_tw[half + j]
                                        sn: f64 = sin_tw[half + j]
                                        br: f64 = work_re[i, base_hi + j]
                                        bi: f64 = work_im[i, base_hi + j]
                                        vr: f64 = br * c + bi * sn
                                        vi: f64 = bi * c - br * sn
                                        ar: f64 = work_re[i, base + j]
                                        ai: f64 = work_im[i, base + j]
                                        work_re[i, base + j] = ar + vr
                                        work_im[i, base + j] = ai + vi
                                        work_re[i, base_hi + j] = ar - vr
                                        work_im[i, base_hi + j] = ai - vi
                    # Fused real-FFT unpack -> power spectrum in work_re[i, 0..h]
                    z0r: f64 = work_re[i, 0]
                    z0i: f64 = work_im[i, 0]
                    dc: f64 = z0r + z0i
                    nyq: f64 = z0r - z0i
                    work_re[i, 0] = dc * dc
                    work_re[i, h] = nyq * nyq
                    for k in range(1, half_h + 1):
                        hk: i64 = h - k
                        twk: i64 = h + k
                        if k < h and hk >= 1 and hk < h and twk < padded_n:
                            zkr: f64 = work_re[i, k]
                            zki: f64 = work_im[i, k]
                            zhr: f64 = work_re[i, hk]
                            zhi: f64 = work_im[i, hk]
                            er: f64 = half_d * (zkr + zhr)
                            ei: f64 = half_d * (zki - zhi)
                            or_: f64 = half_d * (zki + zhi)
                            oi: f64 = half_d * (zhr - zkr)
                            ck: f64 = cos_tw[twk]
                            sk: f64 = sin_tw[twk]
                            tr: f64 = ck * or_ + sk * oi
                            ti: f64 = ck * oi - sk * or_
                            rk1: f64 = er + tr
                            ik1: f64 = ei + ti
                            rk2: f64 = er - tr
                            ik2: f64 = ti - ei
                            work_re[i, k] = rk1 * rk1 + ik1 * ik1
                            work_re[i, hk] = rk2 * rk2 + ik2 * ik2
                # Fused sparse HTK Mel projection + ln floor + affine CMVN directly into out
                col_base: i64 = slot * n_mels
                for m in range(0, n_mels):
                    fb_val: f32 = log_floor_val
                    if need_compute == 0 and m < h:
                        fb_val = f32(work_im[i, m])
                    else:
                        lo_m: i64 = i64(b_lo[m])
                        hi_m: i64 = i64(b_hi[m])
                        acc: f64 = zero_d
                        if lo_m >= 0 and hi_m <= n_bins and lo_m < hi_m:
                            for b in range(lo_m, hi_m):
                                acc = acc + work_re[i, b] * mel_fb_t[m, b]
                        if acc > 0.0 and acc > energy_floor:
                            fb_val = f32(log(acc))
                        if m < h:
                            work_im[i, m] = f64(fb_val)
                    col: i64 = col_base + m
                    if col >= 0 and col < out_dim:
                        if cmvn_mode == 0:
                            out[i, col] = fb_val
                        elif cmvn_mode == 1:
                            if col < n_shift and col < n_istd:
                                out[i, col] = (fb_val - cmvn_shift[col]) * cmvn_istd[col]
                            else:
                                out[i, col] = fb_val
                        else:
                            if col < n_shift and col < n_istd:
                                out[i, col] = (fb_val + cmvn_shift[col]) * cmvn_istd[col]
                            else:
                                out[i, col] = fb_val
        return t_chunk

    return stdlib_kaldi_fbank_lfr_cmvn_f32


@lru_cache(maxsize=1)
def get_kaldi_fbank_lfr_cmvn_blocked_f32() -> Any:
    """Block-parallel zero-redundant-FFT fused Kaldi FBank + LFR + CMVN kernel.

    Processes `n_blocks` contiguous blocks of `blk_rows` LFR output frames in parallel
    (`for blk in prange(0, n_blocks)`), computing each unique overlapping FFT/Mel frame
    inside a block **exactly once** into a stack `LocalArray[f32, 2048]` and scattering
    affine CMVN directly into `out_3d[blk, r, slot * n_mels + m]` with zero `(T, n_mels)`
    intermediate tensor and ~10x smaller L1-hot FFT scratch buffers.
    """

    @verified
    def stdlib_kaldi_fbank_lfr_cmvn_blocked_f32(
        samples: Slice[f32],
        window: Slice[f64],
        cos_tw: Slice[f64],
        sin_tw: Slice[f64],
        mel_fb_t: Slice2D[f64],
        cmvn_shift: Slice[f32],
        cmvn_istd: Slice[f32],
        frame_shift: i64,
        total_frames: i64,
        lfr_offset: i64,
        lfr_m: i64,
        lfr_n: i64,
        cmvn_mode: i64,
        log2_h: i64,
        preemph: f64,
        remove_dc: i64,
        snip_edges: i64,
        energy_floor: f64,
        work_re: MutSlice2D[f64],
        work_im: MutSlice2D[f64],
        out_3d: MutSlice3D[f32],
    ) -> i64:
        requires(len(samples) >= 1)
        requires(len(samples) <= 50000000)
        requires(len(window) >= 16)
        requires(len(window) <= 4096)
        requires(len(cos_tw) >= 16)
        requires(len(cos_tw) <= 4096)
        requires(len(sin_tw) == len(cos_tw))
        requires(rows(mel_fb_t) >= 1)
        requires(rows(mel_fb_t) <= 2048)
        requires(cols(mel_fb_t) >= 9)
        requires(cols(mel_fb_t) <= 2049)
        requires(len(cmvn_shift) >= 1)
        requires(len(cmvn_shift) <= 262144)
        requires(len(cmvn_istd) == len(cmvn_shift))
        requires(frame_shift >= 1)
        requires(frame_shift <= 65536)
        requires(total_frames >= 1)
        requires(total_frames <= 1000000)
        requires(lfr_offset >= 0)
        requires(lfr_offset <= 1000000)
        requires(lfr_m >= 1)
        requires(lfr_m <= 64)
        requires(lfr_n >= 1)
        requires(lfr_n <= 64)
        requires(log2_h >= 3)
        requires(log2_h <= 11)
        requires(energy_floor > 0.0)
        requires(rows(work_re) >= 1)
        requires(rows(work_re) <= 65536)
        requires(cols(work_re) == cols(mel_fb_t))
        requires(rows(work_im) == rows(work_re))
        requires(cols(work_im) == cols(mel_fb_t) - 1)
        requires(dim0(out_3d) == rows(work_re))
        requires(dim1(out_3d) >= 1)
        requires(dim1(out_3d) <= 64)
        requires(dim2(out_3d) >= 1)
        requires(dim2(out_3d) <= 262144)
        requires(finite(samples))
        requires(finite(window))
        requires(finite(cos_tw))
        requires(finite(sin_tw))
        requires(finite(mel_fb_t))
        requires(finite(cmvn_shift))
        requires(finite(cmvn_istd))
        requires(finite(preemph))
        requires(finite(energy_floor))
        ensures(result >= 1)
        n_sig: i64 = len(samples)
        frame_len: i64 = len(window)
        padded_n: i64 = len(cos_tw)
        n_bins: i64 = cols(mel_fb_t)
        h: i64 = n_bins - 1
        n_mels: i64 = rows(mel_fb_t)
        n_blocks: i64 = dim0(out_3d)
        blk_rows: i64 = dim1(out_3d)
        out_dim: i64 = dim2(out_3d)
        n_shift: i64 = len(cmvn_shift)
        n_istd: i64 = len(cmvn_istd)
        left_pad: i64 = (lfr_m - 1) // 2
        log_floor_val: f32 = f32(log(energy_floor))
        zero_d: f64 = 0.0
        half_d: f64 = 0.5
        brev: LocalArray[i32, 2048] = local_array(i32, 2048)
        shift: i64 = 11 - log2_h
        for k in range(0, h):
            r: i64 = bitrev(k, 11) >> shift
            if r < 0:
                r = 0
            if r >= h:
                r = h - 1
            brev[k] = i32(r)
        b_lo: LocalArray[i32, 2048] = local_array(i32, 2048)
        b_hi: LocalArray[i32, 2048] = local_array(i32, 2048)
        for m in range(0, n_mels):
            lo: i64 = n_bins
            hi: i64 = 0
            for b in range(0, n_bins):
                if mel_fb_t[m, b] != zero_d:
                    if b < lo:
                        lo = b
                    hi = b + 1
            if lo >= hi:
                lo = 0
                hi = 0
            b_lo[m] = i32(lo)
            b_hi[m] = i32(hi)
        n_quads: i64 = h >> 2
        half_h: i64 = h >> 1
        frame_pairs: i64 = frame_len >> 1
        half_shift: i64 = frame_shift >> 1
        half_flen: i64 = frame_len >> 1
        per_sig: i64 = 2 * n_sig
        for blk in prange(0, n_blocks):
            mel_row: LocalArray[f32, 2048] = local_array(f32, 2048)
            base_0: i64 = (lfr_offset + blk * blk_rows) * lfr_n - left_pad
            f_first: i64 = base_0
            if f_first < 0:
                f_first = 0
            if f_first >= total_frames:
                f_first = total_frames - 1
            f_last: i64 = base_0 + (blk_rows - 1) * lfr_n + (lfr_m - 1)
            if f_last < f_first:
                f_last = f_first
            if f_last >= total_frames:
                f_last = total_frames - 1
            n_unique: i64 = f_last - f_first + 1
            for uf in range(0, n_unique):
                f_idx: i64 = f_first + uf
                f_start: i64 = f_idx * frame_shift
                if snip_edges == 0:
                    f_start = f_start + half_shift - half_flen
                done_load: i64 = 0
                if f_start >= 0:
                    if f_start + frame_len <= n_sig:
                        mean_d: f64 = zero_d
                        if remove_dc != 0:
                            sum_dc: f64 = 0.0
                            for k in range(0, frame_len):
                                sum_dc = sum_dc + f64(samples[f_start + k])
                            mean_d = sum_dc / f64(frame_len)
                        prev_x: f64 = f64(samples[f_start]) - mean_d
                        for k in range(0, frame_pairs):
                            rev: i64 = i64(brev[k])
                            j_e: i64 = k * 2
                            j_o: i64 = j_e + 1
                            if rev >= 0 and rev < h and j_o < frame_len:
                                xe: f64 = f64(samples[f_start + j_e]) - mean_d
                                xo: f64 = f64(samples[f_start + j_o]) - mean_d
                                work_re[blk, rev] = (xe - preemph * prev_x) * window[j_e]
                                work_im[blk, rev] = (xo - preemph * xe) * window[j_o]
                                prev_x = xo
                        k_zero: i64 = frame_pairs
                        if frame_pairs * 2 < frame_len:
                            if frame_pairs < h:
                                rev_odd: i64 = i64(brev[frame_pairs])
                                j_last: i64 = frame_pairs * 2
                                if rev_odd >= 0 and rev_odd < h and j_last < frame_len:
                                    xl: f64 = f64(samples[f_start + j_last]) - mean_d
                                    work_re[blk, rev_odd] = (xl - preemph * prev_x) * window[j_last]
                                    work_im[blk, rev_odd] = zero_d
                            k_zero = frame_pairs + 1
                        for k in range(k_zero, h):
                            rev_z: i64 = i64(brev[k])
                            if rev_z >= 0 and rev_z < h:
                                work_re[blk, rev_z] = zero_d
                                work_im[blk, rev_z] = zero_d
                        done_load = 1
                if done_load == 0:
                    mean_b: f64 = zero_d
                    if remove_dc != 0:
                        sum_dcb: f64 = 0.0
                        for k in range(0, frame_len):
                            sb: i64 = f_start + k
                            if sb < 0 or sb >= n_sig:
                                rmb: i64 = sb % per_sig
                                if rmb < 0:
                                    rmb = rmb + per_sig
                                if rmb >= n_sig:
                                    rmb = per_sig - 1 - rmb
                                sb = rmb
                            if sb < 0:
                                sb = 0
                            if sb >= n_sig:
                                sb = n_sig - 1
                            sum_dcb = sum_dcb + f64(samples[sb])
                        mean_b = sum_dcb / f64(frame_len)
                    s0: i64 = f_start
                    if s0 < 0 or s0 >= n_sig:
                        rm0: i64 = s0 % per_sig
                        if rm0 < 0:
                            rm0 = rm0 + per_sig
                        if rm0 >= n_sig:
                            rm0 = per_sig - 1 - rm0
                        s0 = rm0
                    if s0 < 0:
                        s0 = 0
                    if s0 >= n_sig:
                        s0 = n_sig - 1
                    prev_b: f64 = f64(samples[s0]) - mean_b
                    for k in range(0, h):
                        rev_b: i64 = i64(brev[k])
                        if rev_b >= 0 and rev_b < h:
                            j_eb: i64 = k * 2
                            j_ob: i64 = j_eb + 1
                            if j_ob < frame_len:
                                se: i64 = f_start + j_eb
                                if se < 0 or se >= n_sig:
                                    rme: i64 = se % per_sig
                                    if rme < 0:
                                        rme = rme + per_sig
                                    if rme >= n_sig:
                                        rme = per_sig - 1 - rme
                                    se = rme
                                if se < 0:
                                    se = 0
                                if se >= n_sig:
                                    se = n_sig - 1
                                so: i64 = f_start + j_ob
                                if so < 0 or so >= n_sig:
                                    rmo: i64 = so % per_sig
                                    if rmo < 0:
                                        rmo = rmo + per_sig
                                    if rmo >= n_sig:
                                        rmo = per_sig - 1 - rmo
                                    so = rmo
                                if so < 0:
                                    so = 0
                                if so >= n_sig:
                                    so = n_sig - 1
                                xeb: f64 = f64(samples[se]) - mean_b
                                xob: f64 = f64(samples[so]) - mean_b
                                work_re[blk, rev_b] = (xeb - preemph * prev_b) * window[j_eb]
                                work_im[blk, rev_b] = (xob - preemph * xeb) * window[j_ob]
                                prev_b = xob
                            elif j_eb < frame_len:
                                se2: i64 = f_start + j_eb
                                if se2 < 0 or se2 >= n_sig:
                                    rme2: i64 = se2 % per_sig
                                    if rme2 < 0:
                                        rme2 = rme2 + per_sig
                                    if rme2 >= n_sig:
                                        rme2 = per_sig - 1 - rme2
                                    se2 = rme2
                                if se2 < 0:
                                    se2 = 0
                                if se2 >= n_sig:
                                    se2 = n_sig - 1
                                xeb2: f64 = f64(samples[se2]) - mean_b
                                work_re[blk, rev_b] = (xeb2 - preemph * prev_b) * window[j_eb]
                                work_im[blk, rev_b] = zero_d
                                prev_b = xeb2
                            else:
                                work_re[blk, rev_b] = zero_d
                                work_im[blk, rev_b] = zero_d
                # Radix-4 Stage 0 & Stage 1
                for q in range(0, n_quads):
                    base0: i64 = q * 4
                    if base0 + 3 < h:
                        w0r: f64 = work_re[blk, base0]
                        w0i: f64 = work_im[blk, base0]
                        w1r: f64 = work_re[blk, base0 + 1]
                        w1i: f64 = work_im[blk, base0 + 1]
                        w2r: f64 = work_re[blk, base0 + 2]
                        w2i: f64 = work_im[blk, base0 + 2]
                        w3r: f64 = work_re[blk, base0 + 3]
                        w3i: f64 = work_im[blk, base0 + 3]
                        t0r: f64 = w0r + w1r
                        t0i: f64 = w0i + w1i
                        t1r: f64 = w0r - w1r
                        t1i: f64 = w0i - w1i
                        t2r: f64 = w2r + w3r
                        t2i: f64 = w2i + w3i
                        t3r: f64 = w2r - w3r
                        t3i: f64 = w2i - w3i
                        work_re[blk, base0] = t0r + t2r
                        work_im[blk, base0] = t0i + t2i
                        work_re[blk, base0 + 2] = t0r - t2r
                        work_im[blk, base0 + 2] = t0i - t2i
                        work_re[blk, base0 + 1] = t1r + t3i
                        work_im[blk, base0 + 1] = t1i - t3r
                        work_re[blk, base0 + 3] = t1r - t3i
                        work_im[blk, base0 + 3] = t1i + t3r
                for s in range(2, log2_h):
                    half: i64 = 1 << s
                    step: i64 = half * 2
                    n_b: i64 = h >> (s + 1)
                    if half + half <= h and half + half <= padded_n:
                        for bb in range(0, n_b):
                            base: i64 = bb * step
                            base_hi: i64 = base + half
                            if base >= 0 and base + half <= h and base_hi >= 0 and base_hi + half <= h:
                                for j in range(0, half):
                                    c: f64 = cos_tw[half + j]
                                    sn: f64 = sin_tw[half + j]
                                    br: f64 = work_re[blk, base_hi + j]
                                    bi: f64 = work_im[blk, base_hi + j]
                                    vr: f64 = br * c + bi * sn
                                    vi: f64 = bi * c - br * sn
                                    ar: f64 = work_re[blk, base + j]
                                    ai: f64 = work_im[blk, base + j]
                                    work_re[blk, base + j] = ar + vr
                                    work_im[blk, base + j] = ai + vi
                                    work_re[blk, base_hi + j] = ar - vr
                                    work_im[blk, base_hi + j] = ai - vi
                z0r: f64 = work_re[blk, 0]
                z0i: f64 = work_im[blk, 0]
                dc: f64 = z0r + z0i
                nyq: f64 = z0r - z0i
                work_re[blk, 0] = dc * dc
                work_re[blk, h] = nyq * nyq
                for k in range(1, half_h + 1):
                    hk: i64 = h - k
                    twk: i64 = h + k
                    if k < h and hk >= 1 and hk < h and twk < padded_n:
                        zkr: f64 = work_re[blk, k]
                        zki: f64 = work_im[blk, k]
                        zhr: f64 = work_re[blk, hk]
                        zhi: f64 = work_im[blk, hk]
                        er: f64 = half_d * (zkr + zhr)
                        ei: f64 = half_d * (zki - zhi)
                        or_: f64 = half_d * (zki + zhi)
                        oi: f64 = half_d * (zhr - zkr)
                        ck: f64 = cos_tw[twk]
                        sk: f64 = sin_tw[twk]
                        tr: f64 = ck * or_ + sk * oi
                        ti: f64 = ck * oi - sk * or_
                        rk1: f64 = er + tr
                        ik1: f64 = ei + ti
                        rk2: f64 = er - tr
                        ik2: f64 = ti - ei
                        work_re[blk, k] = rk1 * rk1 + ik1 * ik1
                        work_re[blk, hk] = rk2 * rk2 + ik2 * ik2
                for m in range(0, n_mels):
                    fb_val: f32 = log_floor_val
                    lo_m: i64 = i64(b_lo[m])
                    hi_m: i64 = i64(b_hi[m])
                    acc: f64 = zero_d
                    if lo_m >= 0 and hi_m <= n_bins and lo_m < hi_m:
                        for b in range(lo_m, hi_m):
                            acc = acc + work_re[blk, b] * mel_fb_t[m, b]
                    if acc > 0.0 and acc > energy_floor:
                        fb_val = f32(log(acc))
                    mel_row[m] = fb_val
                # Scatter this unique frame's log-mel vector into all matching (r, slot) in block
                for rr in range(0, blk_rows):
                    row_base: i64 = base_0 + rr * lfr_n
                    r_lo: i64 = row_base
                    if r_lo < 0:
                        r_lo = 0
                    if r_lo >= total_frames:
                        r_lo = total_frames - 1
                    r_hi: i64 = row_base + lfr_m - 1
                    if r_hi < 0:
                        r_hi = 0
                    if r_hi >= total_frames:
                        r_hi = total_frames - 1
                    if f_idx >= r_lo and f_idx <= r_hi:
                        for slot in range(0, lfr_m):
                            cf: i64 = row_base + slot
                            if cf < 0:
                                cf = 0
                            if cf >= total_frames:
                                cf = total_frames - 1
                            if cf == f_idx:
                                col_base: i64 = slot * n_mels
                                for m in range(0, n_mels):
                                    col: i64 = col_base + m
                                    if col >= 0 and col < out_dim:
                                        v_m: f32 = mel_row[m]
                                        if cmvn_mode == 0:
                                            out_3d[blk, rr, col] = v_m
                                        elif cmvn_mode == 1:
                                            if col < n_shift and col < n_istd:
                                                out_3d[blk, rr, col] = (v_m - cmvn_shift[col]) * cmvn_istd[col]
                                            else:
                                                out_3d[blk, rr, col] = v_m
                                        else:
                                            if col < n_shift and col < n_istd:
                                                out_3d[blk, rr, col] = (v_m + cmvn_shift[col]) * cmvn_istd[col]
                                            else:
                                                out_3d[blk, rr, col] = v_m
        return n_blocks

    return stdlib_kaldi_fbank_lfr_cmvn_blocked_f32


_PCM16_DECODE_RESAMPLE_FN: Any = None
_WHISPER_MEL_PAD_FN: Any = None
_WHISPER_RFFT400_MEL_PAD_FN: Any = None
_WHISPER_RFFT400_TABLES: Any = None
_SPARSE_MEL_CACHE: Any = None
_KALDI_FBANK_LFR_CMVN_FN: Any = None
_KALDI_FBANK_LFR_CMVN_BLOCKED_FN: Any = None


def _whisper_rfft400_tables_f32() -> PyTuple[Any, Any, Any, Any, Any, Any]:
    """Cached twiddle tables for exact mixed-radix [8, 5, 5] rfft400 (N=200 complex)."""
    global _WHISPER_RFFT400_TABLES
    if _WHISPER_RFFT400_TABLES is not None:
        return _WHISPER_RFFT400_TABLES
    tw1_re = np.empty(200, dtype=np.float32)
    tw1_im = np.empty(200, dtype=np.float32)
    for k0 in range(8):
        for m in range(25):
            ang = -2.0 * math.pi * (m * k0) / 200.0
            tw1_re[k0 * 25 + m] = math.cos(ang)
            tw1_im[k0 * 25 + m] = math.sin(ang)
    tw2_re = np.empty(25, dtype=np.float32)
    tw2_im = np.empty(25, dtype=np.float32)
    for k1 in range(5):
        for n2 in range(5):
            ang = -2.0 * math.pi * (n2 * k1) / 25.0
            tw2_re[k1 * 5 + n2] = math.cos(ang)
            tw2_im[k1 * 5 + n2] = math.sin(ang)
    unpack_cos = np.empty(101, dtype=np.float32)
    unpack_sin = np.empty(101, dtype=np.float32)
    for k in range(101):
        ang = -math.pi * k / 200.0
        unpack_cos[k] = math.cos(ang)
        unpack_sin[k] = math.sin(ang)
    _WHISPER_RFFT400_TABLES = (tw1_re, tw1_im, tw2_re, tw2_im, unpack_cos, unpack_sin)
    return _WHISPER_RFFT400_TABLES


def _pack_sparse_mel_f32(mel_fb_t: Any) -> PyTuple[Any, Any, Any, Any]:
    """Pack dense [n_mels, n_bins] filterbank into contiguous-span MelBand CSR arrays (cached)."""
    global _SPARSE_MEL_CACHE
    cache = _SPARSE_MEL_CACHE
    if cache is not None:
        cached_fb, packed = cache
        if cached_fb.shape == mel_fb_t.shape and np.array_equal(cached_fb, mel_fb_t):
            return packed
    if not bool(np.all(np.isfinite(mel_fb_t))):
        raise ValueError("mel_filters must contain only finite float32 values")
    n_mels = int(mel_fb_t.shape[0])
    b_lo = np.zeros(n_mels, dtype=np.int32)
    b_cnt = np.zeros(n_mels, dtype=np.int32)
    w_off = np.zeros(n_mels, dtype=np.int32)
    chunks: list[Any] = []
    cur = 0
    for m in range(n_mels):
        nz = np.flatnonzero(mel_fb_t[m])
        w_off[m] = cur
        if nz.size > 0:
            lo = int(nz[0])
            hi = int(nz[-1]) + 1
            seg = np.ascontiguousarray(mel_fb_t[m, lo:hi], dtype=np.float32)
            b_lo[m] = lo
            b_cnt[m] = hi - lo
            chunks.append(seg)
            cur += hi - lo
    if chunks:
        mel_w = np.concatenate(chunks).astype(np.float32, copy=False)
    else:
        mel_w = np.zeros(1, dtype=np.float32)
    packed = (mel_w, b_lo, b_cnt, w_off)
    _SPARSE_MEL_CACHE = (mel_fb_t.copy(), packed)
    return packed


@lru_cache(maxsize=1)
def get_whisper_rfft400_mel_pad_f32() -> Any:
    """Single-pass fused Whisper reflect-pad + Hann + mixed-radix [8,5,5] rfft400 + sparse MelBand.

    Replaces Bluestein Chirp-Z (2x 512-pt FFT + global [T, 201] power buffer) with an
    exact L1d-resident 200-pt complex mixed-radix [8, 5, 5] FFT (exact 40 Hz bin spacing)
    fused directly with contiguous-span MelBand projection + log10 + Whisper dynamic-range
    clamp + norm + trailing zero-pad.
    """

    @verified
    def stdlib_whisper_rfft400_mel_pad_f32(
        samples: Slice[f32],
        window: Slice[f32],
        tw1_re: Slice[f32],
        tw1_im: Slice[f32],
        tw2_re: Slice[f32],
        tw2_im: Slice[f32],
        unpack_cos: Slice[f32],
        unpack_sin: Slice[f32],
        mel_w: Slice[f32],
        mel_b_lo: Slice[i32],
        mel_b_cnt: Slice[i32],
        mel_w_off: Slice[i32],
        hop_length: i64,
        log_floor: f32,
        log_scale: f32,
        valid_frames: i64,
        out_mel: MutSlice2D[f32],
    ) -> i64:
        requires(len(samples) >= 1)
        requires(len(samples) <= 50000000)
        requires(len(window) == 400)
        requires(len(tw1_re) == 200)
        requires(len(tw1_im) == 200)
        requires(len(tw2_re) == 25)
        requires(len(tw2_im) == 25)
        requires(len(unpack_cos) == 101)
        requires(len(unpack_sin) == 101)
        requires(len(mel_w) >= 1)
        requires(len(mel_w) <= 1048576)
        requires(len(mel_b_lo) >= 1)
        requires(len(mel_b_lo) <= 2048)
        requires(len(mel_b_cnt) == len(mel_b_lo))
        requires(len(mel_w_off) == len(mel_b_lo))
        requires(hop_length >= 1)
        requires(hop_length <= 65536)
        requires(rows(out_mel) == len(mel_b_lo))
        requires(cols(out_mel) >= 1)
        requires(cols(out_mel) <= 1000000)
        requires(valid_frames >= 1)
        requires(valid_frames <= cols(out_mel))
        requires(finite(samples))
        requires(finite(window))
        requires(finite(tw1_re))
        requires(finite(tw1_im))
        requires(finite(tw2_re))
        requires(finite(tw2_im))
        requires(finite(unpack_cos))
        requires(finite(unpack_sin))
        requires(finite(mel_w))
        requires(finite(log_floor))
        requires(log_floor > 0.0)
        requires(finite(log_scale))
        ensures(result >= 1)
        n_sig: i64 = len(samples)
        n_mels: i64 = rows(out_mel)
        n_pad: i64 = cols(out_mel)
        n_mel_w: i64 = len(mel_w)
        log_floor_val: f32 = log(log_floor) * log_scale
        zero_f: f32 = f32(0.0)
        half_f: f32 = f32(0.5)
        c8: f32 = f32(0.7071067811865476)
        c5_1: f32 = f32(0.30901699437494745)
        c5_2: f32 = f32(-0.8090169943749473)
        s5_1: f32 = f32(0.9510565162951535)
        s5_2: f32 = f32(0.5877852522924731)
        clamp_span: f32 = f32(8.0)
        bias: f32 = f32(4.0)
        inv_scale: f32 = f32(0.25)

        for f in prange(0, valid_frames):
            z_re: LocalArray[f32, 200] = local_array(f32, 200)
            z_im: LocalArray[f32, 200] = local_array(f32, 200)
            out_re: LocalArray[f32, 200] = local_array(f32, 200)
            out_im: LocalArray[f32, 200] = local_array(f32, 200)
            pwr: LocalArray[f32, 201] = local_array(f32, 201)

            f_start: i64 = f * hop_length - 200
            if f_start >= 0 and f_start + 400 <= n_sig:
                for k in range(0, 200):
                    je: i64 = k * 2
                    jo: i64 = je + 1
                    idx_e: i64 = f_start + je
                    idx_o: i64 = f_start + jo
                    if idx_e >= 0 and idx_e < n_sig and idx_o >= 0 and idx_o < n_sig:
                        z_re[k] = samples[idx_e] * window[je]
                        z_im[k] = samples[idx_o] * window[jo]
                    else:
                        z_re[k] = zero_f
                        z_im[k] = zero_f
            else:
                for k in range(0, 200):
                    je: i64 = k * 2
                    jo: i64 = je + 1
                    se: i64 = f_start + je
                    if se < 0:
                        se = 0 - se
                    if se >= n_sig:
                        se = 2 * n_sig - 2 - se
                    if se < 0:
                        se = 0
                    if se >= n_sig:
                        se = n_sig - 1
                    so: i64 = f_start + jo
                    if so < 0:
                        so = 0 - so
                    if so >= n_sig:
                        so = 2 * n_sig - 2 - so
                    if so < 0:
                        so = 0
                    if so >= n_sig:
                        so = n_sig - 1
                    z_re[k] = samples[se] * window[je]
                    z_im[k] = samples[so] * window[jo]

            # Stage 1: 25 x Radix-8 DFT (stride 25) + W_200 twiddle
            for m in range(0, 25):
                a0r: f32 = z_re[m]
                a0i: f32 = z_im[m]
                a1r: f32 = z_re[m + 25]
                a1i: f32 = z_im[m + 25]
                a2r: f32 = z_re[m + 50]
                a2i: f32 = z_im[m + 50]
                a3r: f32 = z_re[m + 75]
                a3i: f32 = z_im[m + 75]
                a4r: f32 = z_re[m + 100]
                a4i: f32 = z_im[m + 100]
                a5r: f32 = z_re[m + 125]
                a5i: f32 = z_im[m + 125]
                a6r: f32 = z_re[m + 150]
                a6i: f32 = z_im[m + 150]
                a7r: f32 = z_re[m + 175]
                a7i: f32 = z_im[m + 175]

                e0r: f32 = a0r + a4r
                e0i: f32 = a0i + a4i
                e1r: f32 = a2r + a6r
                e1i: f32 = a2i + a6i
                e2r: f32 = a0r - a4r
                e2i: f32 = a0i - a4i
                e3r: f32 = a2r - a6r
                e3i: f32 = a2i - a6i
                E0r: f32 = e0r + e1r
                E0i: f32 = e0i + e1i
                E2r: f32 = e0r - e1r
                E2i: f32 = e0i - e1i
                E1r: f32 = e2r + e3i
                E1i: f32 = e2i - e3r
                E3r: f32 = e2r - e3i
                E3i: f32 = e2i + e3r

                o0r: f32 = a1r + a5r
                o0i: f32 = a1i + a5i
                o1r: f32 = a3r + a7r
                o1i: f32 = a3i + a7i
                o2r: f32 = a1r - a5r
                o2i: f32 = a1i - a5i
                o3r: f32 = a3r - a7r
                o3i: f32 = a3i - a7i
                O0r: f32 = o0r + o1r
                O0i: f32 = o0i + o1i
                O2r: f32 = o0r - o1r
                O2i: f32 = o0i - o1i
                O1r: f32 = o2r + o3i
                O1i: f32 = o2i - o3r
                O3r: f32 = o2r - o3i
                O3i: f32 = o2i + o3r

                t1r: f32 = c8 * (O1r + O1i)
                t1i: f32 = c8 * (O1i - O1r)
                t2r: f32 = O2i
                t2i: f32 = zero_f - O2r
                t3r: f32 = c8 * (O3i - O3r)
                t3i: f32 = c8 * (zero_f - O3r - O3i)

                y0r: f32 = E0r + O0r
                y0i: f32 = E0i + O0i
                y4r: f32 = E0r - O0r
                y4i: f32 = E0i - O0i
                y1r: f32 = E1r + t1r
                y1i: f32 = E1i + t1i
                y5r: f32 = E1r - t1r
                y5i: f32 = E1i - t1i
                y2r: f32 = E2r + t2r
                y2i: f32 = E2i + t2i
                y6r: f32 = E2r - t2r
                y6i: f32 = E2i - t2i
                y3r: f32 = E3r + t3r
                y3i: f32 = E3i + t3i
                y7r: f32 = E3r - t3r
                y7i: f32 = E3i - t3i

                z_re[m] = y0r
                z_im[m] = y0i
                i1: i64 = m + 25
                z_re[i1] = y1r * tw1_re[i1] - y1i * tw1_im[i1]
                z_im[i1] = y1r * tw1_im[i1] + y1i * tw1_re[i1]
                i2: i64 = m + 50
                z_re[i2] = y2r * tw1_re[i2] - y2i * tw1_im[i2]
                z_im[i2] = y2r * tw1_im[i2] + y2i * tw1_re[i2]
                i3: i64 = m + 75
                z_re[i3] = y3r * tw1_re[i3] - y3i * tw1_im[i3]
                z_im[i3] = y3r * tw1_im[i3] + y3i * tw1_re[i3]
                i4: i64 = m + 100
                z_re[i4] = y4r * tw1_re[i4] - y4i * tw1_im[i4]
                z_im[i4] = y4r * tw1_im[i4] + y4i * tw1_re[i4]
                i5: i64 = m + 125
                z_re[i5] = y5r * tw1_re[i5] - y5i * tw1_im[i5]
                z_im[i5] = y5r * tw1_im[i5] + y5i * tw1_re[i5]
                i6: i64 = m + 150
                z_re[i6] = y6r * tw1_re[i6] - y6i * tw1_im[i6]
                z_im[i6] = y6r * tw1_im[i6] + y6i * tw1_re[i6]
                i7: i64 = m + 175
                z_re[i7] = y7r * tw1_re[i7] - y7i * tw1_im[i7]
                z_im[i7] = y7r * tw1_im[i7] + y7i * tw1_re[i7]

            # Stage 2: 40 x Radix-5 DFT (stride 5) + W_25 twiddle
            for k0 in range(0, 8):
                b0: i64 = k0 * 25
                for n2 in range(0, 5):
                    p0: i64 = b0 + n2
                    u0r: f32 = z_re[p0]
                    u0i: f32 = z_im[p0]
                    u1r: f32 = z_re[p0 + 5]
                    u1i: f32 = z_im[p0 + 5]
                    u2r: f32 = z_re[p0 + 10]
                    u2i: f32 = z_im[p0 + 10]
                    u3r: f32 = z_re[p0 + 15]
                    u3i: f32 = z_im[p0 + 15]
                    u4r: f32 = z_re[p0 + 20]
                    u4i: f32 = z_im[p0 + 20]

                    s1r: f32 = u1r + u4r
                    s1i: f32 = u1i + u4i
                    s2r: f32 = u2r + u3r
                    s2i: f32 = u2i + u3i
                    d1r: f32 = u1r - u4r
                    d1i: f32 = u1i - u4i
                    d2r: f32 = u2r - u3r
                    d2i: f32 = u2i - u3i

                    m1r: f32 = u0r + c5_1 * s1r + c5_2 * s2r
                    m1i: f32 = u0i + c5_1 * s1i + c5_2 * s2i
                    m2r: f32 = u0r + c5_2 * s1r + c5_1 * s2r
                    m2i: f32 = u0i + c5_2 * s1i + c5_1 * s2i
                    q1r: f32 = s5_1 * d1r + s5_2 * d2r
                    q1i: f32 = s5_1 * d1i + s5_2 * d2i
                    q2r: f32 = s5_2 * d1r - s5_1 * d2r
                    q2i: f32 = s5_2 * d1i - s5_1 * d2i

                    z_re[p0] = u0r + s1r + s2r
                    z_im[p0] = u0i + s1i + s2i

                    x1r: f32 = m1r + q1i
                    x1i: f32 = m1i - q1r
                    x2r: f32 = m2r + q2i
                    x2i: f32 = m2i - q2r
                    x3r: f32 = m2r - q2i
                    x3i: f32 = m2i + q2r
                    x4r: f32 = m1r - q1i
                    x4i: f32 = m1i + q1r

                    w1i: i64 = 5 + n2
                    z_re[p0 + 5] = x1r * tw2_re[w1i] - x1i * tw2_im[w1i]
                    z_im[p0 + 5] = x1r * tw2_im[w1i] + x1i * tw2_re[w1i]
                    w2i: i64 = 10 + n2
                    z_re[p0 + 10] = x2r * tw2_re[w2i] - x2i * tw2_im[w2i]
                    z_im[p0 + 10] = x2r * tw2_im[w2i] + x2i * tw2_re[w2i]
                    w3i: i64 = 15 + n2
                    z_re[p0 + 15] = x3r * tw2_re[w3i] - x3i * tw2_im[w3i]
                    z_im[p0 + 15] = x3r * tw2_im[w3i] + x3i * tw2_re[w3i]
                    w4i: i64 = 20 + n2
                    z_re[p0 + 20] = x4r * tw2_re[w4i] - x4i * tw2_im[w4i]
                    z_im[p0 + 20] = x4r * tw2_im[w4i] + x4i * tw2_re[w4i]

            # Stage 3: 40 x Radix-5 DFT (stride 1) -> natural order out_re/out_im[k0 + 8*k1 + 40*k2]
            for k0 in range(0, 8):
                b0: i64 = k0 * 25
                for k1 in range(0, 5):
                    p0: i64 = b0 + k1 * 5
                    u0r: f32 = z_re[p0]
                    u0i: f32 = z_im[p0]
                    u1r: f32 = z_re[p0 + 1]
                    u1i: f32 = z_im[p0 + 1]
                    u2r: f32 = z_re[p0 + 2]
                    u2i: f32 = z_im[p0 + 2]
                    u3r: f32 = z_re[p0 + 3]
                    u3i: f32 = z_im[p0 + 3]
                    u4r: f32 = z_re[p0 + 4]
                    u4i: f32 = z_im[p0 + 4]

                    s1r: f32 = u1r + u4r
                    s1i: f32 = u1i + u4i
                    s2r: f32 = u2r + u3r
                    s2i: f32 = u2i + u3i
                    d1r: f32 = u1r - u4r
                    d1i: f32 = u1i - u4i
                    d2r: f32 = u2r - u3r
                    d2i: f32 = u2i - u3i

                    m1r: f32 = u0r + c5_1 * s1r + c5_2 * s2r
                    m1i: f32 = u0i + c5_1 * s1i + c5_2 * s2i
                    m2r: f32 = u0r + c5_2 * s1r + c5_1 * s2r
                    m2i: f32 = u0i + c5_2 * s1i + c5_1 * s2i
                    q1r: f32 = s5_1 * d1r + s5_2 * d2r
                    q1i: f32 = s5_1 * d1i + s5_2 * d2i
                    q2r: f32 = s5_2 * d1r - s5_1 * d2r
                    q2i: f32 = s5_2 * d1i - s5_1 * d2i

                    ok: i64 = k0 + k1 * 8
                    out_re[ok] = u0r + s1r + s2r
                    out_im[ok] = u0i + s1i + s2i
                    out_re[ok + 40] = m1r + q1i
                    out_im[ok + 40] = m1i - q1r
                    out_re[ok + 80] = m2r + q2i
                    out_im[ok + 80] = m2i - q2r
                    out_re[ok + 120] = m2r - q2i
                    out_im[ok + 120] = m2i + q2r
                    out_re[ok + 160] = m1r - q1i
                    out_im[ok + 160] = m1i + q1r

            # Real-FFT unpack -> power spectrum in L1d pwr[0..200]
            dc: f32 = out_re[0] + out_im[0]
            nyq: f32 = out_re[0] - out_im[0]
            pwr[0] = dc * dc
            pwr[200] = nyq * nyq
            for k in range(1, 101):
                hk: i64 = 200 - k
                zkr: f32 = out_re[k]
                zki: f32 = out_im[k]
                zhr: f32 = out_re[hk]
                zhi: f32 = out_im[hk]
                er: f32 = half_f * (zkr + zhr)
                ei: f32 = half_f * (zki - zhi)
                orr: f32 = half_f * (zki + zhi)
                oi: f32 = half_f * (zhr - zkr)
                ck: f32 = unpack_cos[k]
                sk: f32 = unpack_sin[k]
                tr: f32 = ck * orr - sk * oi
                ti: f32 = ck * oi + sk * orr
                r1: f32 = er + tr
                im1: f32 = ei + ti
                r2: f32 = er - tr
                im2: f32 = ti - ei
                pwr[k] = r1 * r1 + im1 * im1
                pwr[hk] = r2 * r2 + im2 * im2

            # Sparse contiguous-span MelBand projection + log10 floor -> out_mel[m, f]
            for m in range(0, n_mels):
                lo_m: i64 = i64(mel_b_lo[m])
                cnt_m: i64 = i64(mel_b_cnt[m])
                off_m: i64 = i64(mel_w_off[m])
                acc: f32 = zero_f
                if lo_m >= 0 and cnt_m > 0 and lo_m + cnt_m <= 201 and off_m >= 0 and off_m + cnt_m <= n_mel_w:
                    for j in range(0, cnt_m):
                        p_idx: i64 = lo_m + j
                        w_idx: i64 = off_m + j
                        if p_idx >= 0 and p_idx < 201 and w_idx >= 0 and w_idx < n_mel_w:
                            acc = acc + pwr[p_idx] * mel_w[w_idx]
                if acc > 0.0 and acc > log_floor:
                    out_mel[m, f] = log(acc) * log_scale
                else:
                    out_mel[m, f] = log_floor_val

        # Pass 2: global max over valid [n_mels, valid_frames)
        max_x: f32 = log_floor_val
        for m in range(0, n_mels):
            for f in range(0, valid_frames):
                v: f32 = out_mel[m, f]
                if v > max_x:
                    max_x = v

        # Pass 3: Whisper dynamic-range clamp + norm + trailing zero pad
        min_x: f32 = max_x - clamp_span
        for m in range(0, n_mels):
            for f in range(0, valid_frames):
                vx: f32 = out_mel[m, f]
                if vx < min_x:
                    vx = min_x
                out_mel[m, f] = (vx + bias) * inv_scale
            for f in range(valid_frames, n_pad):
                out_mel[m, f] = zero_f
        return valid_frames

    return stdlib_whisper_rfft400_mel_pad_f32


def pcm16_resample_whisper_mel_pad_f32(
    pcm_bytes: Any,
    src_sr: int,
    mel_filters: Any,
    n_fft: int = 400,
    hop_length: int = 160,
    dst_sr: int = 16000,
    target_frames: int = 3000,
    out: Any = None,
) -> PyTuple[Any, int]:
    """Single-pass fused Whisper / Qwen2-Audio / Qwen3-Omni PCM16 audio ingress.

    Pipeline (zero Python audio intermediates):
      1. LE PCM16 byte decode (`i16 / 32768.0`) + linear resample from `src_sr` to `dst_sr`
         directly into a single `work_16k` buffer via `get_pcm16_decode_resample_f32`.
      2. Fused reflect-pad + periodic Hann-windowed STFT power via `stft_power_f32`
         (reusing Nytro's verified Radix-2 or Bluestein kernel, e.g. `n_fft=400`).
      3. Fused sparse Mel filterbank projection + `log10(max(x, 1e-10))` + global `max_x`
         reduction + Whisper dynamic-range clamp `max(x, max_x - 8.0)` + `(x + 4.0) / 4.0`
         normalization + trailing zero-pad fill to `target_frames` in `out_mel`
         shaped `[n_mels, target_frames]` via `get_pcm16_resample_whisper_mel_pad_f32`.

    Returns `(out_mel, valid_frames)` where `out_mel` has shape `(n_mels, target_frames)`
    (`out` itself when supplied) and `valid_frames = min(n_stft_frames, target_frames)`.

    Contract note: preserves all STFT frames (`1 + n_dst // hop_length`, unlike OpenAI Whisper's
    `stft[..., :-1]` drop-last slice) and pads trailing columns `[valid_frames, target_frames)`
    with `0.0` in post-normalized log-mel space (rather than pre-STFT waveform zero-padding),
    so downstream encoders should mask columns `>= valid_frames` using the returned count.
    """
    global _PCM16_DECODE_RESAMPLE_FN, _WHISPER_MEL_PAD_FN, _WHISPER_RFFT400_MEL_PAD_FN
    if np is None:
        raise ImportError("pcm16_resample_whisper_mel_pad_f32 requires numpy")
    sr_in = int(src_sr)
    sr_out = int(dst_sr)
    if sr_in < 1:
        raise ValueError(f"src_sr must be >= 1, got {sr_in}")
    if sr_out < 1:
        raise ValueError(f"dst_sr must be >= 1, got {sr_out}")
    nf = int(n_fft)
    hop = int(hop_length)
    t_pad = int(target_frames)
    if nf < 16 or nf > 4096:
        raise ValueError(f"pcm16_resample_whisper_mel_pad_f32 requires 16 <= n_fft <= 4096, got {nf}")
    if hop < 1 or hop > 65536:
        raise ValueError(f"pcm16_resample_whisper_mel_pad_f32 requires 1 <= hop_length <= 65536, got {hop}")
    if t_pad < 1 or t_pad > 1000000:
        raise ValueError(f"target_frames must be in [1, 1000000], got {t_pad}")

    n_bins = nf // 2 + 1
    mf = np.ascontiguousarray(mel_filters, dtype=np.float32)
    if mf.ndim != 2:
        raise ValueError(f"mel_filters must be 2D [n_mels, {n_bins}], got shape {mf.shape}")
    if mf.shape[1] == n_bins:
        mel_fb_t = mf
    elif mf.shape[0] == n_bins:
        mel_fb_t = np.ascontiguousarray(mf.T, dtype=np.float32)
    else:
        raise ValueError(
            f"mel_filters must have shape (n_mels, {n_bins}) or ({n_bins}, n_mels), got {mf.shape}"
        )
    n_mels = int(mel_fb_t.shape[0])
    if n_mels < 1 or n_mels > 2048:
        raise ValueError(f"n_mels must be in [1, 2048], got {n_mels}")

    if out is None:
        out_mel = np.empty((n_mels, t_pad), dtype=np.float32)
    else:
        if not (
            isinstance(out, np.ndarray)
            and out.dtype == np.float32
            and out.ndim == 2
            and out.flags.c_contiguous
            and out.flags.writeable
        ):
            raise ValueError("out must be a writable contiguous 2D float32 numpy.ndarray")
        if out.shape != (n_mels, t_pad):
            raise ValueError(f"out must have shape ({n_mels}, {t_pad}), got {out.shape}")
        out_mel = out

    if isinstance(pcm_bytes, (bytes, bytearray)):
        n_bytes = len(pcm_bytes)
        if n_bytes == 0:
            out_mel.fill(0.0)
            return out_mel, 0
        if (n_bytes & 1) != 0:
            raise ValueError(f"pcm_bytes length must be even, got {n_bytes}")
        buf: Any = pcm_bytes
    elif isinstance(pcm_bytes, memoryview):
        mv = pcm_bytes.cast("B") if pcm_bytes.c_contiguous else memoryview(pcm_bytes.tobytes())
        n_bytes = len(mv)
        if n_bytes == 0:
            out_mel.fill(0.0)
            return out_mel, 0
        if (n_bytes & 1) != 0:
            raise ValueError(f"pcm_bytes length must be even, got {n_bytes}")
        buf = mv
    else:
        buf = _as_contig_1d_u8(pcm_bytes)
        n_bytes = int(buf.size)
        if n_bytes == 0:
            out_mel.fill(0.0)
            return out_mel, 0
        if (n_bytes & 1) != 0:
            raise ValueError(f"pcm_bytes length must be even, got {n_bytes}")

    n_src = n_bytes >> 1
    if sr_in == sr_out:
        n_dst = n_src
    else:
        n_dst = max(1, int(round(float(n_src) * float(sr_out) / float(sr_in))))

    # Single caller-sized resampled waveform buffer (no separate decoded f32 intermediate)
    work_16k = np.empty(n_dst, dtype=np.float32)
    dec_fn = _PCM16_DECODE_RESAMPLE_FN
    if dec_fn is None:
        dec_fn = get_pcm16_decode_resample_f32()
        _PCM16_DECODE_RESAMPLE_FN = dec_fn
    dec_fn(buf, work_16k)

    # Fast path for Whisper/Qwen-Audio n_fft=400 (n_dst >= 201 guarantees single-step reflect parity):
    # single-pass L1d-resident mixed-radix [8,5,5] rfft400 + sparse MelBand
    if nf == 400 and n_dst >= 201:
        valid_frames = min(1 + n_dst // hop, t_pad)
        if valid_frames <= 0:
            out_mel.fill(0.0)
            return out_mel, 0
        tw1_re, tw1_im, tw2_re, tw2_im, unpack_cos, unpack_sin = _whisper_rfft400_tables_f32()
        window_400 = _default_hann_window_f32(400)
        mel_w, mel_b_lo, mel_b_cnt, mel_w_off = _pack_sparse_mel_f32(mel_fb_t)
        log_floor = float(struct.unpack("f", struct.pack("f", 1e-10))[0])
        log_scale = float(struct.unpack("f", struct.pack("f", 0.4342944819032518))[0])
        r400_fn = _WHISPER_RFFT400_MEL_PAD_FN
        if r400_fn is None:
            r400_fn = get_whisper_rfft400_mel_pad_f32()
            _WHISPER_RFFT400_MEL_PAD_FN = r400_fn
        r400_fn(
            work_16k,
            window_400,
            tw1_re,
            tw1_im,
            tw2_re,
            tw2_im,
            unpack_cos,
            unpack_sin,
            mel_w,
            mel_b_lo,
            mel_b_cnt,
            mel_w_off,
            hop,
            log_floor,
            log_scale,
            valid_frames,
            out_mel,
        )
        return out_mel, valid_frames

    # General n_fft / tiny-clip fallback: reuse Nytro's verified reflect-pad + periodic Hann + STFT power kernel
    power = stft_power_f32(work_16k, n_fft=nf, hop_length=hop, window=None, center=True)
    if power.shape[0] == 0:
        out_mel.fill(0.0)
        return out_mel, 0

    valid_frames = min(int(power.shape[0]), t_pad)
    log_floor = float(struct.unpack("f", struct.pack("f", 1e-10))[0])
    log_scale = float(struct.unpack("f", struct.pack("f", 0.4342944819032518))[0])
    mel_fn = _WHISPER_MEL_PAD_FN
    if mel_fn is None:
        mel_fn = get_pcm16_resample_whisper_mel_pad_f32()
        _WHISPER_MEL_PAD_FN = mel_fn
    mel_fn(power, mel_fb_t, log_floor, log_scale, valid_frames, out_mel)
    return out_mel, valid_frames


def kaldi_fbank_lfr_cmvn_f32(
    samples: Any,
    mel_filters: Any,
    cmvn_shift: Any,
    cmvn_istd: Any,
    sample_rate: int = 16000,
    n_mels: int = 80,
    lfr_m: int = 7,
    lfr_n: int = 6,
    out: Any = None,
    *,
    add_shift: bool = False,
    frame_length_ms: float = 25.0,
    frame_shift_ms: float = 10.0,
    preemphasis_coeff: float = 0.97,
    window_type: str = "povey",
    remove_dc_offset: bool = True,
    snip_edges: bool = True,
    energy_floor: float = 1.1920928955078125e-07,
) -> Any:
    """Single-pass fused FunASR / Paraformer / SenseVoice / Kaldi speech ingress.

    Computes **only** the strided LFR frame groups (`lfr_m`, `lfr_n`) directly from
    `samples` with **zero `(T_frames, n_mels)` intermediate allocation**, applies
    Kaldi FBank (`remove_dc_offset` + preemphasis + window + Radix-2 FFT + power +
    sparse Mel projection + `ln(max(mel, energy_floor))`), and writes affine CMVN
    directly into `out` shaped `[T_lfr, n_mels * lfr_m]`:
      - `add_shift=False` (default, matching `lfr_cmvn_f32` / Kaldi / FireRedASR2): `(x - cmvn_shift) * cmvn_istd`
      - `add_shift=True` (FunASR `am.mvn` convention): `(x + cmvn_shift) * cmvn_istd`

    If `mel_filters` is `None`, constructs and caches the standard Kaldi HTK Mel
    filterbank via `_kaldi_window_and_mel_f64`.
    """
    global _KALDI_FBANK_LFR_CMVN_FN, _KALDI_FBANK_LFR_CMVN_BLOCKED_FN
    if np is None:
        raise ImportError("kaldi_fbank_lfr_cmvn_f32 requires numpy")
    sr = int(sample_rate)
    if sr < 1:
        raise ValueError(f"sample_rate must be >= 1, got {sr}")
    nm = int(n_mels)
    if nm < 1 or nm > 2048:
        raise ValueError(f"n_mels must be in [1, 2048], got {nm}")
    m = int(lfr_m)
    n = int(lfr_n)
    if m < 1 or m > 64:
        raise ValueError(f"lfr_m must be in [1, 64], got {m}")
    if n < 1 or n > 64:
        raise ValueError(f"lfr_n must be in [1, 64], got {n}")
    fl_ms = float(frame_length_ms)
    fs_ms = float(frame_shift_ms)
    if not math.isfinite(fl_ms) or fl_ms <= 0.0:
        raise ValueError(f"frame_length_ms must be finite and > 0, got {frame_length_ms!r}")
    if not math.isfinite(fs_ms) or fs_ms <= 0.0:
        raise ValueError(f"frame_shift_ms must be finite and > 0, got {frame_shift_ms!r}")
    frame_len = int(round(sr * fl_ms / 1000.0))
    frame_shift = int(round(sr * fs_ms / 1000.0))
    if frame_len < 1 or frame_len > 4096:
        raise ValueError(f"computed frame_len={frame_len} must be in [1, 4096]")
    if frame_shift < 1 or frame_shift > 65536:
        raise ValueError(f"computed frame_shift={frame_shift} must be in [1, 65536]")
    padded_n = max(16, _next_pow2(frame_len))
    if padded_n > 4096:
        raise ValueError(f"padded_window_size={padded_n} exceeds supported max 4096")
    _check_finite_f32(preemphasis_coeff, "preemphasis_coeff")
    pre_d = float(preemphasis_coeff)
    floor_f = _check_finite_f32(energy_floor, "energy_floor", nonneg=True)
    if floor_f <= 0.0:
        raise ValueError(f"energy_floor must be strictly positive in float32, got {energy_floor!r}")
    floor_d = float(floor_f)

    wtype = str(window_type).strip().lower()
    win, default_mel_fb_t = _kaldi_window_and_mel_f64(sr, nm, frame_len, padded_n, wtype, 20.0, 0.0)
    h = padded_n // 2
    n_bins = h + 1
    if mel_filters is None:
        mel_fb_t = default_mel_fb_t
    else:
        mf = np.ascontiguousarray(mel_filters, dtype=np.float64)
        if mf.ndim != 2:
            raise ValueError(f"mel_filters must be 2D ({nm}, {n_bins}), got shape {mf.shape}")
        if mf.shape == (nm, n_bins):
            mel_fb_t = mf
        elif mf.shape == (n_bins, nm):
            mel_fb_t = np.ascontiguousarray(mf.T, dtype=np.float64)
        else:
            raise ValueError(
                f"mel_filters must have shape ({nm}, {n_bins}) or ({n_bins}, {nm}), got {mf.shape}"
            )

    out_dim = m * nm

    def _resolve_cmvn_vec(vec: Any, name: str, default_fill: float) -> Any:
        if vec is None:
            return np.full(out_dim, default_fill, dtype=np.float32)
        arr = np.ascontiguousarray(vec, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[0] == 1:
            arr = arr.ravel()
        elif arr.ndim != 1:
            raise ValueError(f"{name} must be 1D (or shape (1, K)), got shape {arr.shape}")
        if arr.size == out_dim:
            return arr
        if arr.size == nm and m > 1:
            return np.ascontiguousarray(np.tile(arr, m), dtype=np.float32)
        raise ValueError(
            f"{name} length must be {out_dim} (lfr_m * n_mels) or {nm} (n_mels), got {arr.size}"
        )

    if cmvn_shift is None and cmvn_istd is None:
        shift_arr = _dummy_f32_1()
        istd_arr = _dummy_f32_1()
        cmvn_mode = 0
    else:
        shift_arr = _resolve_cmvn_vec(cmvn_shift, "cmvn_shift", 0.0)
        istd_arr = _resolve_cmvn_vec(cmvn_istd, "cmvn_istd", 1.0)
        cmvn_mode = 2 if add_shift else 1

    if out is not None:
        if not (
            isinstance(out, np.ndarray)
            and out.dtype == np.float32
            and out.ndim == 2
            and out.flags.c_contiguous
            and out.flags.writeable
        ):
            raise ValueError("out must be a writable contiguous 2D float32 numpy.ndarray")
        if out.shape[1] != out_dim:
            raise ValueError(f"out must have shape (>=T_lfr, {out_dim}), got {out.shape}")

    sa = _as_contig_1d_f32(samples)
    n_sig = int(sa.size)
    if n_sig == 0:
        if out is not None:
            return out[:0]
        return np.empty((0, out_dim), dtype=np.float32)
    if snip_edges:
        if n_sig < frame_len:
            if not bool(np.all(np.isfinite(sa))):
                raise ValueError("samples must contain only finite float32 values")
            if out is not None:
                return out[:0]
            return np.empty((0, out_dim), dtype=np.float32)
        total_frames = 1 + (n_sig - frame_len) // frame_shift
    else:
        total_frames = (n_sig + frame_shift // 2) // frame_shift
        if total_frames == 0:
            if not bool(np.all(np.isfinite(sa))):
                raise ValueError("samples must contain only finite float32 values")
            if out is not None:
                return out[:0]
            return np.empty((0, out_dim), dtype=np.float32)

    t_lfr = (total_frames + n - 1) // n
    if out is None:
        out_arr = np.empty((t_lfr, out_dim), dtype=np.float32)
    else:
        if out.shape[0] < t_lfr:
            raise ValueError(
                f"out must have shape (>={t_lfr}, {out_dim}), got {out.shape}"
            )
        out_arr = out[:t_lfr]

    log2_h = h.bit_length() - 1
    cos_tw, sin_tw = _fft_stage_twiddles_f64(padded_n)
    dc_flag = 1 if remove_dc_offset else 0
    snip_flag = 1 if snip_edges else 0

    done_lfr = 0
    work_re_b: Any = None
    work_im_b: Any = None
    if t_lfr >= 80 and m > n and nm <= 2048:
        # Block-parallel zero-redundant-overlap FFT dispatch: keep >= 40 blocks for full multi-core scaling
        blk_rows = max(2, min(16, t_lfr // 40))
        n_blocks = t_lfr // blk_rows
        if n_blocks >= 1:
            bfn = _KALDI_FBANK_LFR_CMVN_BLOCKED_FN
            if bfn is None:
                bfn = get_kaldi_fbank_lfr_cmvn_blocked_f32()
                _KALDI_FBANK_LFR_CMVN_BLOCKED_FN = bfn
            b_chunk = min(n_blocks, 4096)
            work_re_b = np.empty((b_chunk, n_bins), dtype=np.float64)
            work_im_b = np.empty((b_chunk, h), dtype=np.float64)
            for b_start in range(0, n_blocks, b_chunk):
                b_end = min(b_start + b_chunk, n_blocks)
                bc = b_end - b_start
                row_s = b_start * blk_rows
                row_e = b_end * blk_rows
                out_view_3d = out_arr[row_s:row_e].reshape(bc, blk_rows, out_dim)
                bfn(
                    sa,
                    win,
                    cos_tw,
                    sin_tw,
                    mel_fb_t,
                    shift_arr,
                    istd_arr,
                    frame_shift,
                    total_frames,
                    row_s,
                    m,
                    n,
                    cmvn_mode,
                    log2_h,
                    pre_d,
                    dc_flag,
                    snip_flag,
                    floor_d,
                    work_re_b[:bc],
                    work_im_b[:bc],
                    out_view_3d,
                )
            done_lfr = n_blocks * blk_rows

    if done_lfr < t_lfr:
        rem = t_lfr - done_lfr
        chunk = min(rem, 4096)
        if work_re_b is not None and work_re_b.shape[0] >= chunk:
            work_re = work_re_b[:chunk]
            work_im = work_im_b[:chunk]
        else:
            work_re = np.empty((chunk, n_bins), dtype=np.float64)
            work_im = np.empty((chunk, h), dtype=np.float64)
        kfn = _KALDI_FBANK_LFR_CMVN_FN
        if kfn is None:
            kfn = get_kaldi_fbank_lfr_cmvn_f32()
            _KALDI_FBANK_LFR_CMVN_FN = kfn
        for start in range(done_lfr, t_lfr, chunk):
            end = min(start + chunk, t_lfr)
            c = end - start
            kfn(
                sa,
                win,
                cos_tw,
                sin_tw,
                mel_fb_t,
                shift_arr,
                istd_arr,
                frame_shift,
                total_frames,
                start,
                m,
                n,
                cmvn_mode,
                log2_h,
                pre_d,
                dc_flag,
                snip_flag,
                floor_d,
                work_re[:c],
                work_im[:c],
                out_arr[start:end],
            )
    return out_arr


@lru_cache(maxsize=1)
def get_pcm16_stream_box_downsample_u8() -> Any:
    """Verified stateful s16le mono box-average downsampler (exact floor division).

    Matches ``sum(data[i:i + step]) // step`` over signed little-endian 16-bit
    PCM byte pairs (``Slice[u8]``) with zero intermediate ``array('h')`` allocation.
    """

    @verified
    def stdlib_pcm16_stream_box_downsample_u8(
        pcm: Slice[u8],
        step: i64,
        n_out: i64,
        out_pcm: MutSlice[u8],
    ) -> i64:
        requires(len(pcm) >= 2)
        requires(len(pcm) <= 100000000)
        requires(step >= 1)
        requires(step <= 64)
        requires(n_out >= 1)
        requires(n_out <= 50000000)
        requires(len(out_pcm) >= n_out * 2)
        requires(len(pcm) >= n_out * step * 2)
        ensures(result >= 0)
        for o in range(0, n_out):
            o_c: i64 = o
            if o_c < 0:
                o_c = 0
            if o_c >= n_out:
                o_c = n_out - 1
            base: i64 = o_c * step
            acc: i64 = 0
            for k in range(0, step):
                idx: i64 = base + k
                if idx < 0:
                    idx = 0
                if idx > 50000000:
                    idx = 50000000
                lo_i: i64 = idx * 2
                if lo_i < 0:
                    lo_i = 0
                if lo_i > len(pcm) - 2:
                    lo_i = len(pcm) - 2
                hi_i: i64 = lo_i + 1
                lo: i64 = i64(pcm[lo_i])
                hi: i64 = i64(pcm[hi_i])
                v: i64 = lo | (hi << 8)
                if v >= 32768:
                    v = v - 65536
                acc = acc + v
            if acc < -2097152:
                acc = -2097152
            if acc > 2097152:
                acc = 2097152
            # Exact Python floor division (//) for possibly negative acc and positive step
            avg: i64 = acc // step
            if avg < -2097152:
                avg = -2097152
            if avg > 2097152:
                avg = 2097152
            if acc < 0:
                rem: i64 = acc - avg * step
                if rem != 0:
                    avg = avg - 1
            if avg < -32768:
                avg = -32768
            if avg > 32767:
                avg = 32767
            uv: i64 = avg
            if uv < 0:
                uv = uv + 65536
            out_lo_i: i64 = o_c * 2
            if out_lo_i < 0:
                out_lo_i = 0
            if out_lo_i > len(out_pcm) - 2:
                out_lo_i = len(out_pcm) - 2
            out_hi_i: i64 = out_lo_i + 1
            out_pcm[out_lo_i] = u8(uv & 255)
            out_pcm[out_hi_i] = u8((uv >> 8) & 255)
        return n_out

    return stdlib_pcm16_stream_box_downsample_u8


@lru_cache(maxsize=1)
def get_pcm16_stream_linear_resample_u8() -> Any:
    """Verified stateful s16le mono linear resampler (truncation + exact phase carry).

    Matches ``pos = pos0; while pos < n_in - 1: int(d[i] + (d[i+1]-d[i])*frac); pos += ratio``.
    Writes the exact iterative final ``pos`` into ``out_pos[0]`` to eliminate drift.
    """

    @verified
    def stdlib_pcm16_stream_linear_resample_u8(
        pcm: Slice[u8],
        n_in: i64,
        pos0: f64,
        ratio: f64,
        max_out: i64,
        out_pcm: MutSlice[u8],
        out_pos: MutSlice[f64],
    ) -> i64:
        requires(len(pcm) >= 4)
        requires(len(pcm) <= 100000000)
        requires(n_in >= 2)
        requires(n_in <= 50000000)
        requires(len(pcm) >= n_in * 2)
        requires(pos0 >= 0.0)
        requires(pos0 <= 50000000.0)
        requires(ratio > 0.0)
        requires(ratio <= 1000.0)
        requires(max_out >= 1)
        requires(max_out <= 50000000)
        requires(len(out_pcm) >= max_out * 2)
        requires(len(out_pos) >= 1)
        ensures(result >= 0)
        ensures(result <= max_out)
        last: f64 = f64(n_in - 1)
        pos: f64 = pos0
        written: i64 = 0
        while written < max_out and pos < last:
            i0: i64 = i64(pos)
            if i0 < 0:
                i0 = 0
            if i0 > n_in - 2:
                i0 = n_in - 2
            i1: i64 = i0 + 1
            frac: f64 = pos - f64(i0)
            p0: i64 = i0 * 2
            if p0 < 0:
                p0 = 0
            if p0 > len(pcm) - 2:
                p0 = len(pcm) - 2
            p1: i64 = i1 * 2
            if p1 < 0:
                p1 = 0
            if p1 > len(pcm) - 2:
                p1 = len(pcm) - 2
            s0: i64 = i64(pcm[p0]) | (i64(pcm[p0 + 1]) << 8)
            if s0 >= 32768:
                s0 = s0 - 65536
            if s0 < -32768:
                s0 = -32768
            if s0 > 32767:
                s0 = 32767
            s1: i64 = i64(pcm[p1]) | (i64(pcm[p1 + 1]) << 8)
            if s1 >= 32768:
                s1 = s1 - 65536
            if s1 < -32768:
                s1 = -32768
            if s1 > 32767:
                s1 = 32767
            val_f: f64 = f64(s0) + f64(s1 - s0) * frac
            val: i64 = i64(val_f)
            if val < -32768:
                val = -32768
            if val > 32767:
                val = 32767
            uv: i64 = val
            if uv < 0:
                uv = uv + 65536
            out_lo_i: i64 = written * 2
            if out_lo_i < 0:
                out_lo_i = 0
            if out_lo_i > len(out_pcm) - 2:
                out_lo_i = len(out_pcm) - 2
            out_pcm[out_lo_i] = u8(uv & 255)
            out_pcm[out_lo_i + 1] = u8((uv >> 8) & 255)
            written = written + 1
            pos = pos + ratio
        out_pos[0] = pos
        return written

    return stdlib_pcm16_stream_linear_resample_u8


def pcm16_stream_resample_u8(
    pcm: bytes | bytearray | memoryview,
    carry: bytes,
    src_rate: int,
    dst_rate: int,
    pos: float = 0.0,
) -> PyTuple[bytes, bytes, float]:
    """Stateful s16le mono streaming resampler matching ``Resampler.__call__``.

    Returns ``(out_pcm_bytes, new_carry_bytes, new_pos)`` with exact parity for
    both integer box-average downsampling and fractional linear interpolation.
    """
    if src_rate <= 0 or dst_rate <= 0:
        raise ValueError(f"src_rate and dst_rate must be positive, got {src_rate} -> {dst_rate}")
    pos_f = float(pos)
    if not math.isfinite(pos_f) or pos_f < 0.0:
        raise ValueError(f"pos must be finite and >= 0.0, got {pos!r}")
    if src_rate == dst_rate or not pcm:
        return bytes(pcm), carry, pos_f
    if isinstance(pcm, memoryview):
        pcm = pcm.cast("B") if pcm.c_contiguous else memoryview(pcm.tobytes())
    sample_bytes = len(pcm) - (len(pcm) % 2)
    if sample_bytes == 0:
        return b"", carry, pos_f
    data = carry + (bytes(pcm[:sample_bytes]) if not isinstance(pcm, bytes) or sample_bytes != len(pcm) else pcm)
    n_in = len(data) // 2
    if n_in == 0:
        return b"", data, pos_f
    if src_rate % dst_rate == 0:
        step = src_rate // dst_rate
        n_out = n_in // step
        if n_out == 0:
            return b"", data, 0.0
        usable_bytes = n_out * step * 2
        if step <= 64 and n_in <= 50000000:
            if np is not None:
                src_arr = np.frombuffer(data, dtype=np.uint8, count=usable_bytes)
                out_arr = np.empty(n_out * 2, dtype=np.uint8)
                get_pcm16_stream_box_downsample_u8()(src_arr, step, n_out, out_arr)
                return out_arr.tobytes(), data[usable_bytes:], 0.0
            out_ba = bytearray(n_out * 2)
            get_pcm16_stream_box_downsample_u8()(bytearray(data[:usable_bytes]), step, n_out, out_ba)
            return bytes(out_ba), data[usable_bytes:], 0.0
        # Exact fallback for extreme integer decimation factors (step > 64)
        samples_i16 = array("h")
        samples_i16.frombytes(data[:usable_bytes])
        out_i16 = array(
            "h",
            (
                max(-32768, min(32767, sum(samples_i16[i : i + step]) // step))
                for i in range(0, n_out * step, step)
            ),
        )
        return out_i16.tobytes(), data[usable_bytes:], 0.0
    if n_in < 2:
        return b"", data, pos_f
    ratio = src_rate / dst_rate
    last = float(n_in - 1)
    if pos_f >= last:
        keep = int(pos_f)
        return b"", data[keep * 2 :], pos_f - keep
    max_out = int((last - pos_f) / ratio) + 4
    if ratio <= 1000.0 and n_in <= 50000000 and max_out <= 50000000 and pos_f <= 50000000.0:
        if np is not None:
            src_arr = np.frombuffer(data, dtype=np.uint8, count=n_in * 2)
            out_arr = np.empty(max_out * 2, dtype=np.uint8)
            out_pos = np.empty(1, dtype=np.float64)
            written = int(
                get_pcm16_stream_linear_resample_u8()(
                    src_arr, n_in, pos_f, float(ratio), max_out, out_arr, out_pos
                )
            )
            new_pos = float(out_pos[0])
            keep = int(new_pos)
            return out_arr[: written * 2].tobytes(), data[keep * 2 :], new_pos - keep
        out_ba = bytearray(max_out * 2)
        out_pos_p = array("d", [0.0])
        written = int(
            get_pcm16_stream_linear_resample_u8()(
                bytearray(data[: n_in * 2]), n_in, pos_f, float(ratio), max_out, out_ba, out_pos_p
            )
        )
        new_pos = float(out_pos_p[0])
        keep = int(new_pos)
        return bytes(out_ba[: written * 2]), data[keep * 2 :], new_pos - keep
    # Exact fallback for extreme resampling ratios (> 1000x)
    samples_i16 = array("h")
    samples_i16.frombytes(data[: n_in * 2])
    out_i16 = array("h")
    cur_pos = pos_f
    while cur_pos < last:
        i0 = int(cur_pos)
        frac = cur_pos - i0
        v = int(samples_i16[i0] + (samples_i16[i0 + 1] - samples_i16[i0]) * frac)
        out_i16.append(max(-32768, min(32767, v)))
        cur_pos += ratio
    keep = int(cur_pos)
    return out_i16.tobytes(), data[keep * 2 :], cur_pos - keep


__all__ = [
    "get_pcm_clamp_f32",
    "get_pcm16_stream_box_downsample_u8",
    "get_pcm16_stream_linear_resample_u8",
    "pcm16_stream_resample_u8",
    "get_kaldi_fbank_lfr_cmvn_blocked_f32",
    "get_preemphasis_f32",
    "get_rms_sumsq_f32",
    "get_silence_trim_bounds_f32",
    "get_polyphase_resample_f32",
    "get_resample_linear_f32",
    "get_f32_to_pcm16_le_u8",
    "get_pcm16_le_u8_to_f32",
    "get_pcm16_trim_preemphasis_rms_clamp_f32",
    "get_pcm16_trim_preemphasis_f32",
    "get_pcm_clamp_inplace_f32",
    "get_pcm16_decode_resample_f32",
    "get_pcm16_resample_whisper_mel_pad_f32",
    "get_g711_ulaw_encode",
    "get_g711_ulaw_encode_audioop",
    "get_g711_ulaw_decode",
    "get_g711_alaw_encode",
    "get_g711_alaw_decode",
    "get_wsola_best_offset_f32",
    "get_dtw_align_f32",
    "get_hysteresis_segments_f32",
    "get_rms_window_min_split_f32",
    "get_fft_radix2_f32",
    "get_ifft_radix2_f32",
    "get_rfft_radix2_f32",
    "get_irfft_radix2_f32",
    "get_rfft_bluestein_f32",
    "get_irfft_bluestein_f32",
    "get_stft_radix2_f32",
    "get_stft_power_radix2_f32",
    "get_stft_bluestein_f32",
    "get_stft_power_bluestein_f32",
    "get_istft_ola_f32",
    "get_mel_log_project_f32",
    "get_kaldi_fbank_f32",
    "get_lfr_cmvn_f32",
    "get_kaldi_fbank_lfr_cmvn_f32",
    "get_planar_interleave_pcm16_le_u8",
    "planar_interleave_pcm16_bytes",
    "get_whisper_rfft400_mel_pad_f32",
    "pcm_clamp_f32",
    "preemphasis_f32",
    "rms_energy_f32",
    "silence_trim_bounds_f32",
    "polyphase_resample_f32",
    "resample_linear_f32",
    "float32_to_pcm16_bytes",
    "pcm16_bytes_to_f32",
    "pcm16_trim_preemphasis_rms_clamp_f32",
    "pcm16_resample_whisper_mel_pad_f32",
    "g711_ulaw_encode",
    "g711_ulaw_decode",
    "g711_alaw_encode",
    "g711_alaw_decode",
    "wsola_best_offset_f32",
    "dtw_align_f32",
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
    "get_pcm16_mix_gain_clip_u8",
    "get_pcm16_rms_peak_u8",
    "pcm16_mix_gain_clip_u8",
    "pcm16_rms_dbfs_u8",
]


@lru_cache(maxsize=1)
def get_pcm16_mix_gain_clip_u8() -> Any:
    """Verified Q15 2-stream little-endian PCM16 mix (`(C, B)` 2D view, thread-disjoint on `C`)."""

    @verified
    def stdlib_pcm16_mix_gain_clip_u8(
        pcm_a: Slice2D[u8],
        pcm_b: Slice2D[u8],
        ga_q15: i64,
        gb_q15: i64,
        out_pcm: MutSlice2D[u8],
    ) -> i64:
        requires(rows(pcm_a) >= 1 and rows(pcm_a) <= 64)
        requires(cols(pcm_a) >= 2 and cols(pcm_a) <= 134217728)
        requires(rows(pcm_b) == rows(pcm_a) and cols(pcm_b) == cols(pcm_a))
        requires(rows(out_pcm) == rows(pcm_a) and cols(out_pcm) == cols(pcm_a))
        requires(ga_q15 >= -524288 and ga_q15 <= 524288)
        requires(gb_q15 >= -524288 and gb_q15 <= 524288)
        n_chunks: i64 = rows(pcm_a)
        n_bytes: i64 = cols(pcm_a)
        for c in prange(0, n_chunks):
            b0: i64 = 0
            while b0 + 4 <= n_bytes:
                u0: i64 = i64(pcm_a[c, b0]) | (i64(pcm_a[c, b0 + 1]) << 8)
                s0: i64 = u0 - ((u0 & 32768) << 1)
                v0: i64 = i64(pcm_b[c, b0]) | (i64(pcm_b[c, b0 + 1]) << 8)
                t0: i64 = v0 - ((v0 & 32768) << 1)
                iv0: i64 = (s0 * ga_q15 + t0 * gb_q15 + 16384) >> 15
                if iv0 > 32767:
                    iv0 = 32767
                if iv0 < -32768:
                    iv0 = -32768
                out_pcm[c, b0] = u8(iv0 & 255)
                out_pcm[c, b0 + 1] = u8((iv0 >> 8) & 255)

                u1: i64 = i64(pcm_a[c, b0 + 2]) | (i64(pcm_a[c, b0 + 3]) << 8)
                s1: i64 = u1 - ((u1 & 32768) << 1)
                v1: i64 = i64(pcm_b[c, b0 + 2]) | (i64(pcm_b[c, b0 + 3]) << 8)
                t1: i64 = v1 - ((v1 & 32768) << 1)
                iv1: i64 = (s1 * ga_q15 + t1 * gb_q15 + 16384) >> 15
                if iv1 > 32767:
                    iv1 = 32767
                if iv1 < -32768:
                    iv1 = -32768
                out_pcm[c, b0 + 2] = u8(iv1 & 255)
                out_pcm[c, b0 + 3] = u8((iv1 >> 8) & 255)
                b0 += 4
            while b0 + 2 <= n_bytes:
                ua: i64 = i64(pcm_a[c, b0]) | (i64(pcm_a[c, b0 + 1]) << 8)
                sa: i64 = ua - ((ua & 32768) << 1)
                ub: i64 = i64(pcm_b[c, b0]) | (i64(pcm_b[c, b0 + 1]) << 8)
                sb: i64 = ub - ((ub & 32768) << 1)
                iv: i64 = (sa * ga_q15 + sb * gb_q15 + 16384) >> 15
                if iv > 32767:
                    iv = 32767
                if iv < -32768:
                    iv = -32768
                out_pcm[c, b0] = u8(iv & 255)
                out_pcm[c, b0 + 1] = u8((iv >> 8) & 255)
                b0 += 2
        return n_chunks * (n_bytes >> 1)

    return stdlib_pcm16_mix_gain_clip_u8


def _pcm_bytes(pcm: Any) -> memoryview:
    """The memory of `pcm` (raw bytes or an `int16` array) as contiguous bytes. Copies only a strided view."""
    mv = memoryview(pcm)
    if not mv.c_contiguous or mv.nbytes == 0:
        return memoryview(mv.tobytes())
    return mv.cast("B")


def pcm16_mix_gain_clip_u8(
    pcm_a: Any,
    pcm_b: Any,
    gain_a: float = 1.0,
    gain_b: float = 1.0,
    *,
    out: Optional[Any] = None,
) -> bytearray:
    """Zero-intermediate verified 2-stream little-endian PCM16 mix with gain and saturating clip.

    Accepts raw bytes or `int16` arrays. `out` must be writable and hold at least as many bytes as one input.
    """
    pcm_a = _pcm_bytes(pcm_a)
    pcm_b = _pcm_bytes(pcm_b)
    na = len(pcm_a)
    nb = len(pcm_b)
    if na != nb:
        raise ValueError(f"pcm16_mix_gain_clip_u8 length mismatch: {na} != {nb}")
    if (na & 1) != 0:
        raise ValueError(f"pcm16_mix_gain_clip_u8 byte length must be even, got {na}")
    if na == 0:
        return out[:0] if out is not None else bytearray()
    ga = float(gain_a)
    gb = float(gain_b)
    if not (-16.0 <= ga <= 16.0 and -16.0 <= gb <= 16.0):
        raise ValueError("gains must be in [-16.0, 16.0]")
    if np is None:
        raise ImportError("pcm16_mix_gain_clip_u8 requires numpy")
    dst = bytearray(na) if out is None else out
    if memoryview(dst).nbytes < na:
        raise ValueError(f"pcm16_mix_gain_clip_u8: out holds {memoryview(dst).nbytes} bytes, {na} needed")
    ga_q15 = int(round(ga * 32768.0))
    gb_q15 = int(round(gb * 32768.0))
    n_chunks = 8 if na >= 16384 else 1
    chunk_bytes = ((na // n_chunks) // 2) * 2
    used = n_chunks * chunk_bytes
    fn = get_pcm16_mix_gain_clip_u8()
    fn(
        np.frombuffer(pcm_a, dtype=np.uint8, count=used).reshape(n_chunks, chunk_bytes),
        np.frombuffer(pcm_b, dtype=np.uint8, count=used).reshape(n_chunks, chunk_bytes),
        ga_q15,
        gb_q15,
        np.frombuffer(dst, dtype=np.uint8, count=used).reshape(n_chunks, chunk_bytes),
    )
    if used < na:
        rem = na - used
        fn(
            np.frombuffer(pcm_a, dtype=np.uint8, count=rem, offset=used).reshape(1, rem),
            np.frombuffer(pcm_b, dtype=np.uint8, count=rem, offset=used).reshape(1, rem),
            ga_q15,
            gb_q15,
            np.frombuffer(dst, dtype=np.uint8, count=rem, offset=used).reshape(1, rem),
        )
    return dst


@lru_cache(maxsize=1)
def get_pcm16_rms_peak_u8() -> Any:
    """Verified single-pass PCM16 sum-sq + peak over `(C, B)` 2D view."""

    @verified
    def stdlib_pcm16_rms_peak_u8(
        pcm: Slice2D[u8],
        out_sum_sq: MutSlice[f64],
        out_peak: MutSlice[i64],
    ) -> i64:
        requires(rows(pcm) >= 1 and rows(pcm) <= 64)
        requires(cols(pcm) >= 2 and cols(pcm) <= 134217728)
        requires(len(out_sum_sq) == rows(pcm))
        requires(len(out_peak) == rows(pcm))
        n_chunks: i64 = rows(pcm)
        n_bytes: i64 = cols(pcm)
        n_samp: i64 = n_bytes >> 1
        for c in prange(0, n_chunks):
            sum_sq0: i64 = 0
            sum_sq1: i64 = 0
            peak: i64 = 0
            b0: i64 = 0
            while b0 + 4 <= n_bytes:
                decreases(n_bytes - b0)
                u0: i64 = i64(pcm[c, b0]) | (i64(pcm[c, b0 + 1]) << 8)
                s0: i64 = u0 - ((u0 & 32768) << 1)
                av0: i64 = s0
                if s0 < 0:
                    av0 = -s0
                if av0 > peak:
                    peak = av0
                sum_sq0 += s0 * s0

                u1: i64 = i64(pcm[c, b0 + 2]) | (i64(pcm[c, b0 + 3]) << 8)
                s1: i64 = u1 - ((u1 & 32768) << 1)
                av1: i64 = s1
                if s1 < 0:
                    av1 = -s1
                if av1 > peak:
                    peak = av1
                sum_sq1 += s1 * s1
                b0 += 4
            while b0 + 2 <= n_bytes:
                decreases(n_bytes - b0)
                u: i64 = i64(pcm[c, b0]) | (i64(pcm[c, b0 + 1]) << 8)
                s: i64 = u - ((u & 32768) << 1)
                av: i64 = s
                if s < 0:
                    av = -s
                if av > peak:
                    peak = av
                sum_sq0 += s * s
                b0 += 2
            out_sum_sq[c] = f64(sum_sq0 + sum_sq1) / 1073741824.0
            out_peak[c] = peak
        return n_chunks * (n_bytes >> 1)

    return stdlib_pcm16_rms_peak_u8


_RMS_TLS = threading.local()


def pcm16_rms_dbfs_u8(pcm_bytes: Any) -> PyTuple[float, float, float]:
    """Single-pass verified PCM16 `(rms, peak, dbfs)` directly from raw little-endian bytes or an `int16` array."""
    pcm_bytes = _pcm_bytes(pcm_bytes)
    nb = len(pcm_bytes)
    if (nb & 1) != 0:
        raise ValueError(f"pcm16_rms_dbfs_u8 byte length must be even, got {nb}")
    if nb == 0:
        return 0.0, 0.0, -120.0
    if np is None:
        raise ImportError("pcm16_rms_dbfs_u8 requires numpy")
    n_chunks = 8 if nb >= 16384 else 1
    chunk_bytes = ((nb // n_chunks) // 2) * 2
    used = n_chunks * chunk_bytes
    ws = getattr(_RMS_TLS, "ws", None)
    if ws is None:
        ws = (
            array("d", [0.0]),
            array("q", [0]),
            array("d", [0.0] * 8),
            array("q", [0] * 8),
        )
        _RMS_TLS.ws = ws
    out_sq, out_pk = (ws[0], ws[1]) if n_chunks == 1 else (ws[2], ws[3])
    fn = get_pcm16_rms_peak_u8()
    n_samp = int(fn(np.frombuffer(pcm_bytes, dtype=np.uint8, count=used).reshape(n_chunks, chunk_bytes), out_sq, out_pk))
    tot_sq = out_sq[0] if n_chunks == 1 else sum(out_sq)
    pk = out_pk[0] if n_chunks == 1 else max(out_pk)
    if used < nb:
        rem = nb - used
        t_sq = ws[0]
        t_pk = ws[1]
        n_samp += int(fn(np.frombuffer(pcm_bytes, dtype=np.uint8, count=rem, offset=used).reshape(1, rem), t_sq, t_pk))
        tot_sq += t_sq[0]
        if t_pk[0] > pk:
            pk = t_pk[0]
    rms = math.sqrt(tot_sq / n_samp) if (n_samp > 0 and tot_sq > 0.0) else 0.0
    peak = pk / 32768.0
    dbfs = 20.0 * math.log10(rms) if rms > 1e-6 else -120.0
    return rms, peak, dbfs


@lru_cache(maxsize=1)
def get_pcm16_mix_unit_gain_sat_i16() -> Any:
    """Verified zero-copy `int16` unit-gain saturating mix (`vpaddsw` on AVX2/AVX-512BW)."""

    @verified
    def stdlib_pcm16_mix_unit_gain_sat_i16(
        a: Slice[i16],
        b: Slice[i16],
        out: MutSlice[i16],
    ) -> i64:
        requires(len(a) == len(b))
        requires(len(out) == len(a))
        n: i64 = len(a)
        for i in range(0, n):
            s: i64 = i64(a[i]) + i64(b[i])
            if s > 32767:
                s = 32767
            elif s < -32768:
                s = -32768
            out[i] = i16(s)
        return n

    return stdlib_pcm16_mix_unit_gain_sat_i16


def pcm16_mix_unit_gain_sat_i16(pcm_a: Any, pcm_b: Any, out: Optional[Any] = None) -> Any:
    """Zero-copy saturating `int16` mix for equal-length PCM16 arrays or raw bytes."""
    if np is None:
        raise ImportError("pcm16_mix_unit_gain_sat_i16 requires numpy")
    a = np.frombuffer(pcm_a, dtype=np.int16) if isinstance(pcm_a, (bytes, bytearray, memoryview)) else np.ascontiguousarray(pcm_a, dtype=np.int16)
    b = np.frombuffer(pcm_b, dtype=np.int16) if isinstance(pcm_b, (bytes, bytearray, memoryview)) else np.ascontiguousarray(pcm_b, dtype=np.int16)
    if a.ndim != 1 or b.ndim != 1 or a.shape[0] != b.shape[0]:
        raise ValueError(f"Expected equal-length 1D int16 inputs, got {a.shape} and {b.shape}")
    if a.shape[0] == 0:
        return np.empty(0, dtype=np.int16) if out is None else out[:0]
    dst = np.empty(a.shape[0], dtype=np.int16) if out is None else out
    get_pcm16_mix_unit_gain_sat_i16()(a, b, dst)
    return dst


@lru_cache(maxsize=1)
def get_pcm16_is_silent_i16() -> Any:
    """Verified zero-copy `int16` early-exit silence check (explicit `-32768` safe)."""

    @verified
    def stdlib_pcm16_is_silent_i16(a: Slice[i16], threshold: i64) -> i64:
        requires(threshold >= 0 and threshold <= 32767)
        n: i64 = len(a)
        lo: i64 = -threshold
        for i in range(0, n):
            v: i64 = i64(a[i])
            if v < lo or v > threshold:
                return 0
        return 1

    return stdlib_pcm16_is_silent_i16


def pcm16_is_silent_i16(pcm: Any, threshold: int = 20) -> bool:
    """Zero-copy early-exit silence check directly on `int16` PCM samples or raw bytes."""
    if np is None:
        raise ImportError("pcm16_is_silent_i16 requires numpy")
    thr = int(threshold)
    if not (0 <= thr <= 32767):
        raise ValueError(f"threshold must be in [0, 32767], got {thr}")
    a = np.frombuffer(pcm, dtype=np.int16) if isinstance(pcm, (bytes, bytearray, memoryview)) else np.ascontiguousarray(pcm, dtype=np.int16)
    if a.size == 0:
        return True
    return bool(get_pcm16_is_silent_i16()(a, thr))
