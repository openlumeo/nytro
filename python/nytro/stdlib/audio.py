"""Pre-verified Audio DSP kernels (`nytro.stdlib.audio` — Audio DSP v2).

Zero-dependency verified replacements for common audio preprocessing & telephony
paths across `vllm-omni`, `sglang-omni`, `vllm`, `truss`, and `hermes-agent`:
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
"""

from __future__ import annotations

from array import array
from functools import lru_cache
import math
import struct
from typing import Any, Optional, Tuple as PyTuple

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

from nytro import (
    MutSlice,
    MutSlice2D,
    Slice,
    Slice2D,
    cols,
    decreases,
    ensures,
    f32,
    f64,
    finite,
    i32,
    i64,
    invariant,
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


def float32_to_pcm16_bytes(samples: Any) -> bytes:
    """Fused single-pass clamp `[-1, 1]` -> `* 2^31` -> round -> `>> 16` -> LE PCM16 bytes."""
    if np is not None:
        sa = _as_contig_1d_f32(samples)
        if sa.size == 0:
            return b""
        out = np.empty((sa.size, 2), dtype=np.uint8)
        get_f32_to_pcm16_le_u8()(sa, out)
        return out.tobytes()

    sa_py = array("f", (float(v) for v in samples))
    if len(sa_py) == 0:
        return b""
    out_b = bytearray(len(sa_py) * 2)
    for i, x in enumerate(sa_py):
        if not math.isfinite(x):
            raise ValueError("samples must be finite")
        v = -1.0 if x < -1.0 else (1.0 if x > 1.0 else float(x))
        s = v * 2147483648.0
        q32 = 2147483647 if s >= 2147483647.0 else (-2147483648 if s <= -2147483648.0 else int(round(s)))
        q32 = max(-2147483648, min(2147483647, q32))
        q16 = q32 >> 16
        struct.pack_into("<h", out_b, 2 * i, q16)
    return bytes(out_b)


def g711_ulaw_encode(pcm16_bytes: Any) -> bytes:
    """Zero-allocation ITU-T G.711 u-law encoder (`2*N` LE PCM16 bytes -> `N` u-law bytes)."""
    if np is not None:
        buf = _as_contig_1d_u8(pcm16_bytes)
        if buf.size == 0:
            return b""
        if (buf.size & 1) != 0:
            raise ValueError(f"pcm16_bytes length must be even, got {buf.size}")
        n = buf.size // 2
        pcm_le = buf.reshape(n, 2)
        out = np.empty(n, dtype=np.uint8)
        get_g711_ulaw_encode()(pcm_le, out)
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


def dtw_align_f32(costs: Any) -> PyTuple[Any, Any]:
    """No-GIL verified 2D DTW DP + backtrace returning `(text_indices, time_indices)`."""
    if np is None:
        raise ImportError("dtw_align_f32 requires numpy for 2D cost matrix")
    ca = np.ascontiguousarray(costs, dtype=np.float32)
    if ca.ndim != 2:
        raise ValueError(f"dtw_align_f32 expects a 2D array, got shape {ca.shape}")
    n, m = ca.shape
    if n == 0 or m == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    dp = np.empty((n + 1, m + 1), dtype=np.float64)
    trace = np.empty((n + 1, m + 1), dtype=np.uint8)
    out_text = np.empty(n + m, dtype=np.int64)
    out_time = np.empty(n + m, dtype=np.int64)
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


__all__ = [
    "get_pcm_clamp_f32",
    "get_preemphasis_f32",
    "get_rms_sumsq_f32",
    "get_silence_trim_bounds_f32",
    "get_polyphase_resample_f32",
    "get_resample_linear_f32",
    "get_f32_to_pcm16_le_u8",
    "get_g711_ulaw_encode",
    "get_g711_ulaw_decode",
    "get_wsola_best_offset_f32",
    "get_dtw_align_f32",
    "get_hysteresis_segments_f32",
    "get_rms_window_min_split_f32",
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
]
