"""End-to-end verification suite for `nytro.stdlib.stats` and `nytro.stdlib.audio`:
  1. Exact parity vs NumPy reference for all 3 `stats` kernels (`all_finite_f64`, `percentiles_f64`, `top_k_f32`).
  2. Exact parity vs NumPy reference for all 4 `audio` kernels (`pcm_clamp_f32`, `preemphasis_f32`, `rms_energy_f32`, `silence_trim_bounds_f32`).
  3. Zero-NumPy pure-Python `array` fallback path parity for all 7 kernels.
  4. Edge-case & error-path checks (empty buffers, `f32`-overflowing `1e100` scalars even on empty input, `NaN`/`+-Inf`, ties, negative scores, all-silent & single-spike audio).
  5. SIMD codegen check (`f32->f64` sum-of-squares + branchless IEEE-754 `f64` finite counter) & catalog check.
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from nytro import stdlib
from nytro.stdlib import audio, stats


def _find_nytro_bin() -> str:
    env_bin = os.environ.get("NYTRO_BIN")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    for rel in ("target/release/nytro", "target/debug/nytro"):
        cand = ROOT / rel
        if cand.is_file():
            return str(cand)
    return "nytro"


def test_gate1_stats_numpy_and_edge_cases() -> None:
    rng = np.random.default_rng(2026)

    # 1. all_finite_f64: finite, NaN, +Inf, -Inf, empty + SIMD/tail offsets
    assert stats.all_finite_f64(np.empty(0, dtype=np.float64)) == 1
    for n in (1, 7, 16, 135, 1025):
        arr = rng.standard_normal(n).astype(np.float64)
        assert stats.all_finite_f64(arr) == 1
        offsets = sorted({0, n // 2, n - 1} | {idx for idx in (1, 15, 16, 31, 32) if idx < n})
        for pos in offsets:
            for bad_val in (float("nan"), float("inf"), float("-inf")):
                bad = arr.copy()
                bad[pos] = bad_val
                assert stats.all_finite_f64(bad) == 0, f"missed non-finite at pos={pos}/{n}"
    # Boundary finite(f64) SIMD + tail check via percentiles_f64
    base64 = np.linspace(-10.0, 10.0, 135, dtype=np.float64)
    for pos in (0, 15, 16, 31, 32, 134):
        bad64 = base64.copy()
        bad64[pos] = float("nan") if pos % 2 == 0 else float("inf")
        try:
            stats.percentiles_f64(bad64, [0.5])
        except ValueError:
            pass
        else:
            raise AssertionError(f"percentiles_f64 missed non-finite at pos={pos}")

    # 2. percentiles_f64: match NumPy linear interpolation across edge sizes
    qs = [0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0]
    for n in (1, 2, 7, 64, 513):
        arr = rng.standard_normal(n).astype(np.float64) * 100.0
        got = stats.percentiles_f64(arr, qs)
        exp = np.quantile(arr, qs)
        assert np.max(np.abs(got - exp)) < 1e-11, f"percentiles n={n}: max_err={np.max(np.abs(got - exp))}"

    # Invalid percentiles inputs rejected
    for bad_call in (
        lambda: stats.percentiles_f64([], [0.5]),
        lambda: stats.percentiles_f64([1.0, 2.0], []),
        lambda: stats.percentiles_f64([1.0, 2.0], [-0.1]),
        lambda: stats.percentiles_f64([1.0, 2.0], [1.1]),
        lambda: stats.percentiles_f64([1.0, float("nan")], [0.5]),
    ):
        try:
            bad_call()
        except ValueError:
            pass
        else:
            raise AssertionError("percentiles_f64 accepted invalid input")

    # 3. top_k_f32: k=1, k=5, k=16, k=64, all-negative, ties
    for n, k in [(1, 1), (10, 10), (17, 5), (500, 16), (2000, 64)]:
        scores = rng.standard_normal(n).astype(np.float32) - np.float32(50.0)
        vals, idx = stats.top_k_f32(scores, k)
        assert vals.shape == (k,) and idx.shape == (k,)
        # Descending order and exact match with values at returned indices
        assert np.all(vals[:-1] >= vals[1:])
        assert np.array_equal(vals, scores[idx])
        exp_vals = np.sort(scores)[::-1][:k]
        assert np.array_equal(vals, exp_vals)

    # Ties preserve earliest indices in stable descending order
    tied = np.array([1.0, 5.0, 3.0, 5.0, 2.0, 5.0], dtype=np.float32)
    tvals, tidx = stats.top_k_f32(tied, 4)
    assert list(tvals) == [5.0, 5.0, 5.0, 3.0] and list(tidx) == [1, 3, 5, 2]

    for bad_call in (
        lambda: stats.top_k_f32([1.0, 2.0], 0),
        lambda: stats.top_k_f32([1.0, 2.0], 65),
        lambda: stats.top_k_f32([1.0, 2.0], 3),
    ):
        try:
            bad_call()
        except ValueError:
            pass
        else:
            raise AssertionError("top_k_f32 accepted invalid k")

    print("[Gate 1/5] PASS: `nytro.stdlib.stats` (all_finite_f64, percentiles_f64, top_k_f32) parity & edge cases verified")


def test_gate2_audio_numpy_and_edge_cases() -> None:
    rng = np.random.default_rng(77)

    # 1. pcm_clamp_f32
    assert audio.pcm_clamp_f32(np.empty(0, dtype=np.float32)).size == 0
    for n in (1, 15, 257, 200000):
        wav = rng.uniform(-2.0, 2.0, size=n).astype(np.float32)
        got = audio.pcm_clamp_f32(wav, gain=1.5, limit=0.8)
        exp = np.clip(wav * np.float32(1.5), np.float32(-0.8), np.float32(0.8))
        assert np.max(np.abs(got - exp)) < 1e-6

    # 2. preemphasis_f32 (covers both serial small-N and multi-core `prange` N >= 131072)
    assert audio.preemphasis_f32(np.empty(0, dtype=np.float32)).size == 0
    for n in (1, 2, 19, 4097, 200000):
        wav = rng.uniform(-1.0, 1.0, size=n).astype(np.float32)
        got = audio.preemphasis_f32(wav, coeff=0.97)
        exp = np.empty_like(wav)
        exp[0] = wav[0]
        if n > 1:
            exp[1:] = wav[1:] - np.float32(0.97) * wav[:-1]
        assert np.max(np.abs(got - exp)) < 1e-6

    # Boundary finite(f32) SIMD + scalar tail check across AVX-512/AVX2/NEON boundaries
    base32 = np.linspace(-1.0, 1.0, 135, dtype=np.float32)
    for pos in (0, 1, 15, 16, 31, 32, 63, 64, 134):
        bad32 = base32.copy()
        bad32[pos] = np.float32("nan") if pos % 2 == 0 else np.float32("-inf")
        try:
            audio.pcm_clamp_f32(bad32, gain=1.0, limit=1.0)
        except ValueError:
            pass
        else:
            raise AssertionError(f"pcm_clamp_f32 missed non-finite at pos={pos}")

    # 3. rms_energy_f32 (covers SIMD AVX-512F / AVX2 / NEON + scalar tails!)
    assert audio.rms_energy_f32(np.empty(0, dtype=np.float32)) == 0.0
    for n in (1, 3, 7, 8, 15, 16, 17, 33, 4099):
        wav = rng.uniform(-1.0, 1.0, size=n).astype(np.float32)
        got = audio.rms_energy_f32(wav)
        exp = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2)))
        assert abs(got - exp) < 1e-12, f"rms n={n}: got={got}, exp={exp}"

    # 4. silence_trim_bounds_f32 (empty, all-silent, single-spike, edge silence, thr=0)
    assert audio.silence_trim_bounds_f32(np.empty(0, dtype=np.float32), 0.1) == (0, 0)
    assert audio.silence_trim_bounds_f32(np.zeros(128, dtype=np.float32), 0.01) == (0, 0)
    assert audio.silence_trim_bounds_f32(np.zeros(128, dtype=np.float32), 0.0) == (0, 128)
    spike = np.zeros(64, dtype=np.float32)
    spike[23] = -0.5
    assert audio.silence_trim_bounds_f32(spike, 0.25) == (23, 24)
    padded = np.zeros(500, dtype=np.float32)
    padded[42:410] = 0.2
    assert audio.silence_trim_bounds_f32(padded, 0.1) == (42, 410)

    # 5. f32-overflowing scalar params rejected even on empty buffers!
    for bad_call in (
        lambda: audio.pcm_clamp_f32([], gain=1e100, limit=1.0),
        lambda: audio.pcm_clamp_f32([], gain=1.0, limit=1e100),
        lambda: audio.pcm_clamp_f32([], gain=1.0, limit=-0.1),
        lambda: audio.preemphasis_f32([], coeff=1e100),
        lambda: audio.silence_trim_bounds_f32([], threshold=1e100),
        lambda: audio.silence_trim_bounds_f32([], threshold=-0.5),
    ):
        try:
            bad_call()
        except ValueError:
            pass
        else:
            raise AssertionError("audio wrapper accepted invalid/overflowing f32 scalar")

    print("[Gate 2/5] PASS: `nytro.stdlib.audio` (pcm_clamp, preemphasis, rms_energy, silence_trim) parity & edge cases verified")


def test_gate3_pure_python_fallback_mode() -> None:
    orig_audio_np, orig_stats_np = audio.np, stats.np
    try:
        audio.np = None
        stats.np = None
        assert stats.all_finite_f64([1.0, 2.0, -3.5]) == 1
        assert stats.all_finite_f64([1.0, float("inf")]) == 0
        assert stats.all_finite_f64([]) == 1
        q_out = stats.percentiles_f64([10.0, 20.0, 30.0, 40.0], [0.0, 0.5, 1.0])
        assert isinstance(q_out, list) and abs(q_out[1] - 25.0) < 1e-12
        tv, ti = stats.top_k_f32([1.0, 9.0, 3.0, 7.0], 2)
        assert isinstance(tv, list) and tv == [9.0, 7.0] and ti == [1, 3]

        cl = audio.pcm_clamp_f32([-2.0, 0.5, 2.0], gain=1.0, limit=1.0)
        assert isinstance(cl, list) and cl == [-1.0, 0.5, 1.0]
        pe = audio.preemphasis_f32([1.0, 2.0, 3.0], coeff=0.5)
        assert isinstance(pe, list) and abs(pe[1] - 1.5) < 1e-6 and abs(pe[2] - 2.0) < 1e-6
        assert abs(audio.rms_energy_f32([3.0, 4.0]) - math.sqrt(12.5)) < 1e-6
        assert audio.silence_trim_bounds_f32([0.0, 0.0, 0.5, -0.4, 0.0], 0.2) == (2, 4)
    finally:
        audio.np = orig_audio_np
        stats.np = orig_stats_np
    print("[Gate 3/5] PASS: All 7 `stats` & `audio` kernels verified in zero-NumPy pure-Python `array` fallback mode")


def test_gate4_simd_codegen_and_catalog() -> None:
    cat = stdlib.catalog()
    assert {"all_finite_f64", "percentiles_f64", "top_k_f32"}.issubset(set(cat["stats"]))
    assert {
        "pcm_clamp_f32",
        "preemphasis_f32",
        "rms_energy_f32",
        "silence_trim_bounds_f32",
    }.issubset(set(cat["audio"]))
    nytro_bin = _find_nytro_bin()
    src = """
from nytro import Slice, f32, f64, finite, i64, requires, verified

@verified
def rms_sumsq(x: Slice[f32]) -> f64:
    requires(len(x) >= 1)
    requires(len(x) <= 50000000)
    requires(finite(x))
    n: i64 = len(x)
    acc: f64 = 0.0
    for i in range(0, n):
        v: f64 = f64(x[i])
        acc = acc + v * v
    return acc

@verified
def finite_cnt(x: Slice[f64]) -> i64:
    requires(len(x) >= 1)
    requires(len(x) <= 50000000)
    n: i64 = len(x)
    cnt: i64 = 0
    for i in range(0, n):
        v: f64 = x[i]
        d: f64 = v - v
        if d == 0.0:
            cnt += 1
    return cnt
"""
    with tempfile.TemporaryDirectory(prefix="nytro_v75_codegen_") as td_s:
        td = Path(td_s)
        py_f = td / "sa_simd.py"
        py_f.write_text(src, encoding="utf-8")
        out_d = td / "out"
        subprocess.run([nytro_bin, "build", str(py_f), "--out-dir", str(out_d)], check=True, capture_output=True)
        c_txt = (out_d / "sa_simd_abi3.c").read_text(encoding="utf-8")
        assert "_mm512_fmadd_pd" in c_txt and "_mm256_fmadd_pd" in c_txt and "vfmaq_f64" in c_txt
        assert "0x7FF0000000000000" in c_txt
    print("[Gate 4/5] PASS: Catalog registration & multi-arch AVX-512F/AVX2/NEON `rms_sumsq` + bitwise `finite_cnt` verified")


def test_gate5_strict_fp_werror_compilation() -> None:
    nytro_bin = _find_nytro_bin()
    src = """
from nytro import Slice, f32, f64, finite, i64, requires, verified

@verified
def rms_sumsq_rt(x: Slice[f32]) -> f64:
    requires(len(x) >= 1)
    requires(len(x) <= 50000000)
    requires(finite(x))
    n: i64 = len(x)
    acc: f64 = 0.0
    for i in range(0, n):
        v: f64 = f64(x[i])
        acc = acc + v * v
    return acc
"""
    with tempfile.TemporaryDirectory(prefix="nytro_v75_strict_") as td_s:
        td = Path(td_s)
        py_f = td / "rms_rt.py"
        py_f.write_text(src, encoding="utf-8")
        out_d = td / "out"
        subprocess.run(
            [nytro_bin, "build", str(py_f), "--out-dir", str(out_d), "--emit-c-lib", "--emit-header-only", "--strict-fp"],
            check=True,
            capture_output=True,
        )
        assert (out_d / "rms_rt_inline.hpp").is_file()
    print("[Gate 5/5] PASS: `--strict-fp --emit-header-only` native export verified")


def main() -> None:
    print("=== Nytro v75: Verified `nytro.stdlib.stats` & `nytro.stdlib.audio` Suite ===")
    test_gate1_stats_numpy_and_edge_cases()
    test_gate2_audio_numpy_and_edge_cases()
    test_gate3_pure_python_fallback_mode()
    test_gate4_simd_codegen_and_catalog()
    test_gate5_strict_fp_werror_compilation()
    print("\nALL 5/5 V75 STDLIB STATS & AUDIO GATES PASSED!")


if __name__ == "__main__":
    main()
