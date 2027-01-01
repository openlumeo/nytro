"""Regression tests for v4.5 generalized stdlib kernels added to PR #60."""

from __future__ import annotations

import numpy as np
import pytest

from nytro.stdlib import codecs, reduce, stats, text


def test_validate_utf8_swar_fast_path():
    ascii_buf = (b"2027-01-01 INFO step=1 loss=0.421\n" * 1000)
    cps, pos = codecs.validate_utf8(ascii_buf)
    assert cps == len(ascii_buf)
    assert pos == len(ascii_buf)
    bad = ascii_buf + b"\xff\xfe"
    status, _ = codecs.validate_utf8(bad)
    assert status == -1


def test_batch_cosine_similarity_f64():
    rng = np.random.default_rng(7)
    q = rng.standard_normal(128)
    mat = rng.standard_normal((16, 128))
    got = reduce.batch_cosine_similarity_f64(q, mat)
    expected = np.array(
        [reduce.cosine_similarity_scaled_f64(q, mat[i]) for i in range(16)]
    )
    assert np.allclose(got, expected, atol=1e-12)
    got_list = reduce.batch_cosine_similarity_f64(q.tolist(), mat.tolist())
    assert np.allclose(got_list, expected, atol=1e-12)
    zero_res = reduce.batch_cosine_similarity_f64(np.zeros(128), mat)
    assert np.all(zero_res == 0.0)


def test_csr_scatter_f32():
    data = np.array([1.5, -2.25, 3.0], dtype=np.float32)
    indices = np.array([2, 5, 8], dtype=np.int32)
    dense = stats.csr_scatter_f32(data, indices, 12)
    expected = np.zeros(12, dtype=np.float32)
    expected[indices] = data
    assert np.array_equal(dense, expected)

    imap = np.full(12, -1, dtype=np.int32)
    imap[5] = 0
    imap[8] = 1
    inner = stats.csr_scatter_f32(data, indices, 3, index_map=imap)
    assert np.array_equal(inner, np.array([-2.25, 3.0, 0.0], dtype=np.float32))


def test_inv_freq_weights_f64():
    codes = np.array([0, 1, 0, 2, 0, 1], dtype=np.int32)
    counts = np.bincount(codes)
    w = stats.inv_freq_weights_f64(codes, counts)
    assert np.allclose(w, 1.0 / counts[codes].astype(np.float64), atol=1e-12)
    w_s = stats.inv_freq_weights_f64(codes, counts, scaler=2.0)
    c_f = counts[codes].astype(np.float64)
    assert np.allclose(w_s, 2.0 / (c_f + 2.0), atol=1e-12)
    with pytest.raises(ValueError):
        stats.inv_freq_weights_f64(codes, counts, scaler=-1.0)


def test_jaro_winkler_cdist_u8():
    qs = ["TP53", "BRCA1", ""]
    rs = ["TP53", "BRCA2", ""]
    mat = text.jaro_winkler_cdist_u8(qs, rs)
    assert mat.shape == (3, 3)
    assert mat[0, 0] == 1.0
    assert mat[2, 2] == 1.0
    assert mat[0, 2] == 0.0
    assert mat[1, 1] > 0.8
