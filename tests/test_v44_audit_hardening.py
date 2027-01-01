"""Regression & Monte Carlo hardening gates for Nytro v4.4.0 issue audit & stdlib additions."""

from __future__ import annotations

import concurrent.futures
import math
import random

import numpy as np
import pytest

from nytro.dispatch import AdaptiveDispatcher
from nytro.stdlib import audio as naudio
from nytro.stdlib import reduce as nred
from nytro.stdlib import serving as nserv
from nytro.stdlib import stats as nstats
from nytro.stdlib import vision as nvis


def test_cosine_similarity_scaled_clamped_and_mismatch() -> None:
    rng = random.Random(42)
    for i in range(500):
        sc1 = 10.0 ** rng.uniform(-250, 250)
        sc2 = 10.0 ** rng.uniform(-250, 250)
        base = [rng.uniform(-1.0, 1.0) for _ in range(16)]
        a = [x * sc1 for x in base]
        sign = 1.0 if (i % 2 == 0) else -1.0
        b = [sign * x * sc2 for x in base]
        v = nred.cosine_similarity_scaled_f64(a, b)
        assert math.isfinite(v)
        assert -1.0 <= v <= 1.0
    assert nred.cosine_similarity_scaled_f64([], []) == 0.0
    with pytest.raises(ValueError):
        nred.cosine_similarity_scaled_f64([], [1.0])


def test_adaptive_dispatcher_reprobe_on_none_rearms_and_telemetry() -> None:
    disp = AdaptiveDispatcher(
        native_fn=lambda x: None,
        fallback_fn=lambda x: x,
        min_size=2,
        window=4,
        max_fallback_rate=0.5,
        reprobe_every=4,
    )
    assert disp(b"x") == b"x"
    for _ in range(4):
        disp(b"xxxx")
    assert disp.stats()["bypass_active"] is True
    for _ in range(4):
        disp(b"xxxx")
    st = disp.stats()
    assert st["bypass_active"] is True
    assert st["reprobes"] == 1
    assert st["early_returns"] == 1


def test_adaptive_dispatcher_thread_safety() -> None:
    disp = AdaptiveDispatcher(
        native_fn=lambda x: len(x),
        fallback_fn=lambda x: len(x),
        min_size=2,
        window=8,
        max_fallback_rate=0.5,
        reprobe_every=8,
    )

    def worker(idx: int) -> int:
        total = 0
        for j in range(100):
            total += disp(b"x" if (idx + j) % 5 == 0 else b"xxxx")
        return total

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(worker, range(8)))
    assert len(results) == 8
    st = disp.stats()
    assert st["native_calls"] + st["fallback_calls"] + st["bypassed_calls"] == 800


def test_binary_average_precision_u8_parity() -> None:
    assert nstats.binary_average_precision_u8([]) == 0.0
    assert nstats.binary_average_precision_u8([0, 0, 255]) == 0.0
    assert nstats.binary_average_precision_u8([1, 1, 1]) == pytest.approx(1.0)
    assert nstats.binary_average_precision_u8([1, None, 0, 1]) == pytest.approx((1.0 + 2.0 / 3.0) / 2.0)


def test_hamming_distance_matrix_u8_parity() -> None:
    arr = np.array([[0, 1, 2], [0, 1, 3], [1, 1, 3]], dtype=np.uint8)
    got = nstats.hamming_distance_matrix_u8(arr)
    ref = (arr[:, None, :] != arr[None, :, :]).sum(axis=2, dtype=np.int32)
    np.testing.assert_array_equal(got, ref)


def test_group_advantage_norm_f64_zero_std_stability() -> None:
    rewards = np.array([0.1, 0.1 + 1e-15, 0.1, 1.0, 3.0, 5.0], dtype=np.float64)
    offs = np.array([0, 3, 6], dtype=np.int64)
    got = nstats.group_advantage_norm_f64(rewards, offs, eps=1e-8)
    np.testing.assert_array_equal(got[:3], np.zeros(3, dtype=np.float64))
    assert np.all(np.isfinite(got))
    assert got[3] < 0.0 < got[5]


def test_box_iou_and_polygon_contains_points_f32() -> None:
    a = np.array([[0.0, 0.0, 10.0, 10.0], [5.0, 5.0, 15.0, 15.0]], dtype=np.float32)
    b = np.array([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]], dtype=np.float32)
    iou = nvis.box_iou_matrix_f32(a, b)
    assert iou[0, 0] == pytest.approx(1.0)
    assert iou[0, 1] == pytest.approx(0.0)
    assert iou[1, 0] == pytest.approx(25.0 / 175.0, rel=1e-5)

    poly = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]], dtype=np.float32)
    pts = np.array([[5.0, 5.0], [-1.0, 5.0], [11.0, 11.0]], dtype=np.float32)
    mask = nvis.polygon_contains_points_f32(pts, poly)
    np.testing.assert_array_equal(mask, np.array([1, 0, 0], dtype=np.uint8))


def test_pcm16_mix_and_rms_dbfs_u8() -> None:
    a = np.array([1000, -1000, 30000, -30000] * 4096, dtype=np.int16)
    b = np.array([1000, -1000, 30000, -30000] * 4096, dtype=np.int16)
    mixed = naudio.pcm16_mix_gain_clip_u8(a.tobytes(), b.tobytes(), 1.0, 1.0)
    got = np.frombuffer(mixed, dtype=np.int16)
    assert got[0] == 2000 and got[1] == -2000
    assert got[2] == 32767 and got[3] == -32768
    rms, peak, dbfs = naudio.pcm16_rms_dbfs_u8(a.tobytes())
    assert 0.0 < rms < 1.0
    assert peak == pytest.approx(30000.0 / 32768.0)
    assert dbfs < 0.0


def test_sliding_window_rate_check_i64() -> None:
    ts = np.array([0, 100, 200, 1000, 1100], dtype=np.int64)
    wt = np.array([50, 40, 20, 60, 50], dtype=np.int64)
    ok, reqs, wts, tot = nserv.sliding_window_rate_check_i64(
        ts, wt, window_ms=1000, max_requests=2, max_weight=100
    )
    np.testing.assert_array_equal(ok, np.array([1, 1, 0, 1, 0], dtype=np.uint8))
    assert tot == 3
