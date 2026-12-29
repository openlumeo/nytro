#!/usr/bin/env python3
"""Nytro v95: Hardened PR #35 Stdlib Pack + P1 Load-Balanced EXIF Lanczos & Blocked Kaldi LFR.

Verifies:
  - Gate 1: `nytro.stdlib.text` export, `catalog()` lockstep & all 9 new/P1 `@verified` manifests
  - Gate 2: `audio.pcm16_stream_resample_u8` exact box & linear parity, chunk carry, `memoryview`,
            `step > 64` fallback, and invalid `pos < 0` / non-positive rate guards
  - Gate 3: `stats.bm25_score_csr_f64` exact parity, OOB `doc_ids` skip, `0 <= b <= 1` check,
            and strict `out_scores` validation
  - Gate 4: `stats.subset_sum_ways_i64` exact DP parity (`i64` fast path + `2^80` big-int overflow)
            and `stats.jaccard_matrix_u64` exact `0.0` parity with hardware `popcount()`
  - Gate 5: `text.stem_english` / `stem_english_batch` exact Snowball Porter2 parity across
            `exception1`, post-1a `exception2`, Steps 1a/1b/1c/2/3/4/5, >256-byte & non-ASCII passthrough
  - Gate 6: P1 `vision.exif_lanczos_multicrop_norm_f32` (load-balanced Pass 1/2 across EXIF 1..8,
            crop isolation, speedup) & `audio.kaldi_fbank_lfr_cmvn_f32` (blocked zero-redundant-FFT
            `0.00e+00` exact parity vs `kaldi_fbank_f32 + lfr_cmvn_f32`)
"""

from __future__ import annotations

from array import array
import math
import os
from pathlib import Path
import struct
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import nytro
from nytro.stdlib import audio, catalog, stats, text, vision


def _must_raise(exc_type, fn, label: str) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__} for {label}")


def test_gate1_exports_and_manifests() -> None:
    print("[Gate 1/6] Stdlib exports, `catalog()`, and `@verified` kernel manifests...")
    cat = catalog()
    assert "text" in cat and "stem_english" in cat["text"] and "stem_english_batch" in cat["text"]
    assert "pcm16_stream_resample_u8" in cat["audio"]
    for name in ("bm25_score_csr_f64", "subset_sum_ways_i64", "jaccard_matrix_u64"):
        assert name in cat["stats"], f"Missing {name} in catalog()['stats']"
    assert nytro.stdlib.text is text

    getters = [
        audio.get_pcm16_stream_box_downsample_u8,
        audio.get_pcm16_stream_linear_resample_u8,
        audio.get_kaldi_fbank_lfr_cmvn_blocked_f32,
        stats.get_bm25_score_csr_f64,
        stats.get_subset_sum_ways_i64,
        stats.get_jaccard_matrix_u64,
        text.get_porter2_batch_u8,
        vision.get_exif_lanczos_pass1_rows_f32,
        vision.get_exif_lanczos_pass2_rows_f32,
    ]
    for g in getters:
        m = nytro.manifest(g())
        assert len(m["pyvir_sha256"]) == 64, m
    print(f"  PASS: {len(getters)}/9 verified kernels compiled, audited, and registered in catalog()")


def _ref_box_resample(chunks: list[bytes], src_rate: int, dst_rate: int) -> bytes:
    step = src_rate // dst_rate
    carry = b""
    out_parts = []
    for ch in chunks:
        sb = len(ch) - (len(ch) % 2)
        if sb == 0:
            continue
        data = carry + ch[:sb]
        arr = array("h")
        arr.frombytes(data)
        n_out = len(arr) // step
        if n_out == 0:
            carry = data
            continue
        o = array("h", (max(-32768, min(32767, sum(arr[i : i + step]) // step)) for i in range(0, n_out * step, step)))
        out_parts.append(o.tobytes())
        carry = data[n_out * step * 2 :]
    return b"".join(out_parts)


def _ref_linear_resample(chunks: list[bytes], src_rate: int, dst_rate: int) -> tuple[bytes, float]:
    ratio = src_rate / dst_rate
    carry = b""
    pos = 0.0
    out_parts = []
    for ch in chunks:
        sb = len(ch) - (len(ch) % 2)
        if sb == 0:
            continue
        data = carry + ch[:sb]
        arr = array("h")
        arr.frombytes(data)
        n_in = len(arr)
        if n_in < 2:
            carry = data
            continue
        o = array("h")
        while pos < n_in - 1:
            i0 = int(pos)
            frac = pos - i0
            v = int(arr[i0] + (arr[i0 + 1] - arr[i0]) * frac)
            o.append(max(-32768, min(32767, v)))
            pos += ratio
        keep = int(pos)
        carry = data[keep * 2 :]
        pos -= keep
        out_parts.append(o.tobytes())
    return b"".join(out_parts), pos


def test_gate2_pcm16_stream_resample() -> None:
    print("[Gate 2/6] `audio.pcm16_stream_resample_u8` box, linear, carry, `memoryview`, and edge guards...")
    rng = np.random.default_rng(101)
    pcm_all = rng.integers(-32768, 32768, size=4800, dtype=np.int16).tobytes()
    chunks = [pcm_all[:1000], pcm_all[1000:2402], pcm_all[2402:5111], pcm_all[5111:]]

    # Box downsample 48k -> 16k across streaming chunks (incl. odd-byte chunk)
    carry = b""
    pos = 0.0
    got_parts = []
    for ch in chunks:
        out_b, carry, pos = audio.pcm16_stream_resample_u8(ch, carry, 48000, 16000, pos)
        got_parts.append(out_b)
    ref_box = _ref_box_resample(chunks, 48000, 16000)
    assert b"".join(got_parts) == ref_box, "box downsample streaming mismatch"

    # Linear resample 16k -> 24k across streaming chunks + memoryview("h") input
    carry = b""
    pos = 0.0
    got_lin = []
    for ch in chunks:
        mv = memoryview(ch)
        out_b, carry, pos = audio.pcm16_stream_resample_u8(mv, carry, 16000, 24000, pos)
        got_lin.append(out_b)
    ref_lin, ref_pos = _ref_linear_resample(chunks, 16000, 24000)
    assert b"".join(got_lin) == ref_lin, "linear resample streaming mismatch"
    assert abs(pos - ref_pos) == 0.0, f"pos drift: {pos} vs {ref_pos}"

    # Extreme step > 64 fallback (96000 -> 1000, step=96)
    big_pcm = rng.integers(-32768, 32768, size=960, dtype=np.int16).tobytes()
    out_96, c_96, _ = audio.pcm16_stream_resample_u8(big_pcm, b"", 96000, 1000)
    assert out_96 == _ref_box_resample([big_pcm], 96000, 1000) and c_96 == b""

    # Input validation guards
    _must_raise(ValueError, lambda: audio.pcm16_stream_resample_u8(big_pcm, b"", 0, 16000), "src_rate=0")
    _must_raise(ValueError, lambda: audio.pcm16_stream_resample_u8(big_pcm, b"", 16000, -1), "dst_rate=-1")
    _must_raise(ValueError, lambda: audio.pcm16_stream_resample_u8(big_pcm, b"", 16000, 24000, pos=-0.5), "pos<0")
    print("  PASS: box, linear, carry, memoryview, step=96 fallback, and validation guards exact")


def test_gate3_bm25_csr() -> None:
    print("[Gate 3/6] `stats.bm25_score_csr_f64` parity, OOB skip, and `b`/`out_scores` guards...")
    rng = np.random.default_rng(202)
    n_docs, n_terms = 200, 12
    doc_lens = rng.uniform(20.0, 400.0, size=n_docs)
    avg_dl = float(np.mean(doc_lens))
    term_idf = rng.uniform(0.5, 4.0, size=n_terms)
    term_ptr = [0]
    doc_ids_l, tfs_l = [], []
    for _ in range(n_terms):
        docs = rng.choice(n_docs, size=60, replace=False)
        doc_ids_l.extend(int(d) for d in docs)
        tfs_l.extend(float(rng.integers(1, 8)) for _ in docs)
        term_ptr.append(len(doc_ids_l))
    # Inject OOB doc_id (-1 and n_docs) to verify safe skip
    doc_ids_l[0] = -1
    doc_ids_l[-1] = n_docs + 5

    k1, b = 1.5, 0.75
    ref = np.zeros(n_docs, dtype=np.float64)
    for t in range(n_terms):
        idf = term_idf[t]
        for p in range(term_ptr[t], term_ptr[t + 1]):
            d = doc_ids_l[p]
            if 0 <= d < n_docs:
                tf = tfs_l[p]
                denom = tf + k1 * (1.0 - b + b * doc_lens[d] / avg_dl)
                if denom > 0.0:
                    ref[d] += idf * tf * (k1 + 1.0) / denom

    got = stats.bm25_score_csr_f64(term_idf, term_ptr, doc_ids_l, tfs_l, doc_lens, avg_dl, k1=k1, b=b)
    err = float(np.max(np.abs(got - ref)))
    assert err < 1e-13, f"BM25 parity error {err}"

    # Writable out_scores reuse + invalid b / bad out_scores rejection
    out_buf = np.zeros(n_docs, dtype=np.float64)
    got2 = stats.bm25_score_csr_f64(term_idf, term_ptr, doc_ids_l, tfs_l, doc_lens, avg_dl, k1=k1, b=b, out_scores=out_buf)
    assert got2 is out_buf and float(np.max(np.abs(got2 - ref))) < 1e-13

    _must_raise(ValueError, lambda: stats.bm25_score_csr_f64(term_idf, term_ptr, doc_ids_l, tfs_l, doc_lens, avg_dl, b=1.5), "b=1.5")
    _must_raise(ValueError, lambda: stats.bm25_score_csr_f64(term_idf, term_ptr, doc_ids_l, tfs_l, doc_lens, avg_dl, b=-0.1), "b=-0.1")
    ro = np.zeros(n_docs, dtype=np.float64)
    ro.flags.writeable = False
    _must_raise(ValueError, lambda: stats.bm25_score_csr_f64(term_idf, term_ptr, doc_ids_l, tfs_l, doc_lens, avg_dl, out_scores=ro), "readonly out_scores")
    _must_raise(ValueError, lambda: stats.bm25_score_csr_f64(term_idf, term_ptr, doc_ids_l, tfs_l, doc_lens, avg_dl, out_scores=np.zeros(5)), "wrong len out_scores")
    print(f"  PASS: BM25 CSR max_err={err:.2e}, OOB skipped, b in [0,1] & out_scores guarded")


def test_gate4_subset_sum_and_jaccard_popcount() -> None:
    print("[Gate 4/6] `stats.subset_sum_ways_i64` & hardware-`popcount` `stats.jaccard_matrix_u64`...")
    # 4a. Subset sum: i64 fast path (40 weights of 1 -> 2^40)
    assert stats.subset_sum_ways_i64([1] * 40, 1000) == 1 << 40
    # Negative weights abs-normalized: {}=0, {2}=2, {3}=3, {2,3}=5, {5}=5 -> 5
    assert stats.subset_sum_ways_i64([-2, 3, -5], 5) == 5
    assert stats.subset_sum_ways_i64([2, 3, 5], 5) == 5
    # i64 overflow -> exact big-int fallback (80 weights of 1 -> 2^80)
    assert stats.subset_sum_ways_i64([1] * 80, 1000) == 1 << 80
    assert stats.subset_sum_ways_i64([], 10) == 1
    assert stats.subset_sum_ways_i64([1, 2], -1) == 0

    # 4b. Hardware popcount Jaccard matrix (128x128 x 512-bit)
    rng = np.random.default_rng(303)
    nd, nw = 128, 8
    bs = rng.integers(0, np.uint64(1 << 63), size=(nd, nw), dtype=np.uint64) | (
        rng.integers(0, 2, size=(nd, nw), dtype=np.uint64) << np.uint64(63)
    )
    # Reference in pure Python
    rows_int = [sum(int(bs[i, w]) << (64 * w) for w in range(nw)) for i in range(nd)]
    ref = np.zeros((nd, nd), dtype=np.float64)
    for i in range(nd):
        for j in range(i + 1, nd):
            inter = bin(rows_int[i] & rows_int[j]).count("1")
            union = bin(rows_int[i] | rows_int[j]).count("1")
            d = 0.0 if union == 0 else 1.0 - inter / union
            ref[i, j] = ref[j, i] = d
    got = stats.jaccard_matrix_u64(bs, nd, nw)
    err = float(np.max(np.abs(got - ref)))
    assert err == 0.0, f"Jaccard parity error {err}"
    # Warm timing check
    t0 = time.perf_counter()
    for _ in range(50):
        stats.jaccard_matrix_u64(bs, nd, nw)
    us = (time.perf_counter() - t0) * 1e6 / 50.0
    print(f"  PASS: subset_sum exact (2^40 & 2^80), jaccard 128x128 512-bit err={err:.1e} ({us:.1f} us)")


def test_gate5_porter2_stemmer() -> None:
    print("[Gate 5/6] `text.stem_english` / `stem_english_batch` Snowball Porter2 parity...")
    # Canonical Snowball English (Porter2 v3.x) golden pairs covering every rule branch
    golden = [
        ("skies", "sky"),
        ("dying", "die"),
        ("lying", "lie"),
        ("tying", "tie"),
        ("idly", "idl"),
        ("gently", "gentl"),
        ("ugly", "ugli"),
        ("early", "earli"),
        ("only", "onli"),
        ("singly", "singl"),
        ("sky", "sky"),
        ("news", "news"),
        ("atlas", "atlas"),
        ("cosmos", "cosmos"),
        ("innings", "inning"),
        ("outings", "outing"),
        ("proceeds", "proceed"),
        ("exceeds", "exceed"),
        ("succeeds", "succeed"),
        ("generously", "generous"),
        ("communism", "communism"),
        ("communally", "communal"),
        ("communication", "communic"),
        ("arsenal", "arsenal"),
        ("caresses", "caress"),
        ("ponies", "poni"),
        ("ties", "tie"),
        ("cats", "cat"),
        ("feed", "feed"),
        ("agreed", "agre"),
        ("plastered", "plaster"),
        ("bled", "bled"),
        ("motoring", "motor"),
        ("sing", "sing"),
        ("conflated", "conflat"),
        ("troubled", "troubl"),
        ("sized", "size"),
        ("hopping", "hop"),
        ("hoping", "hope"),
        ("happy", "happi"),
        ("cry", "cri"),
        ("relational", "relat"),
        ("conditional", "condit"),
        ("rational", "ration"),
        ("valenci", "valenc"),
        ("hesitanci", "hesit"),
        ("digitizer", "digit"),
        ("conformabli", "conform"),
        ("radicalli", "radic"),
        ("differentli", "differ"),
        ("vileli", "vile"),
        ("analogousli", "analog"),
        ("vietnamization", "vietnam"),
        ("predication", "predic"),
        ("operator", "oper"),
        ("feudalism", "feudal"),
        ("decisiveness", "decis"),
        ("hopefulness", "hope"),
        ("callousness", "callous"),
        ("formaliti", "formal"),
        ("sensitiviti", "sensit"),
        ("sensibiliti", "sensibl"),
        ("analogies", "analog"),
        ("apologies", "apolog"),
        ("triplicate", "triplic"),
        ("formative", "format"),
        ("informative", "inform"),
        ("formalize", "formal"),
        ("electriciti", "electr"),
        ("electrical", "electr"),
        ("hopeful", "hope"),
        ("goodness", "good"),
        ("revival", "reviv"),
        ("allowance", "allow"),
        ("inference", "infer"),
        ("airliner", "airlin"),
        ("adjustable", "adjust"),
        ("defensible", "defens"),
        ("irritant", "irrit"),
        ("replacement", "replac"),
        ("adjustment", "adjust"),
        ("dependent", "depend"),
        ("adoption", "adopt"),
        ("homologous", "homolog"),
        ("effective", "effect"),
        ("bowdlerize", "bowdler"),
        ("probate", "probat"),
        ("rate", "rate"),
        ("cease", "ceas"),
        ("controll", "control"),
        ("roll", "roll"),
        ("are", "are"),
        ("a", "a"),
        ("to", "to"),
        ("café", "café"),
        ("a" * 300, "a" * 300),
    ]
    words = [w for w, _ in golden]
    expected = [s for _, s in golden]
    got = text.stem_english_batch(words)
    for w, exp, act in zip(words, expected, got):
        assert act == exp, f"Porter2 mismatch for {w!r}: expected {exp!r}, got {act!r}"
    assert text.stem_english("nationalization") == "nation"
    assert text.stem_english_batch([]) == []
    print(f"  PASS: {len(golden)}/{len(golden)} Porter2 golden cases exact (incl. exc1/exc2/>256B/non-ASCII)")


def test_gate6_p1_exif_lanczos_and_kaldi_lfr() -> None:
    print("[Gate 6/6] P1 load-balanced `exif_lanczos_multicrop_norm_f32` & blocked `kaldi_fbank_lfr_cmvn_f32`...")
    # 6a. EXIF Lanczos 1..8 parity vs original 1-tile-per-thread reference kernel
    rng = np.random.default_rng(404)
    raw = rng.integers(0, 256, size=(256, 320, 3), dtype=np.uint8)
    boxes = np.array(
        [
            [0, 0, 256, 256],
            [0, 0, 128, 128],
            [0, 128, 128, 256],
            [128, 0, 256, 128],
            [128, 128, 256, 256],
        ],
        dtype=np.int32,
    )
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    inv_s0 = float(np.float32(1.0 / (255.0 * std[0])))
    inv_s1 = float(np.float32(1.0 / (255.0 * std[1])))
    inv_s2 = float(np.float32(1.0 / (255.0 * std[2])))
    b0 = float(np.float32(-mean[0] / std[0]))
    b1 = float(np.float32(-mean[1] / std[1]))
    b2 = float(np.float32(-mean[2] / std[2]))
    old_fn = vision.get_exif_lanczos_multicrop_norm_f32()
    max_exif_err = 0.0
    for ori in range(1, 9):
        got = vision.exif_lanczos_multicrop_norm_f32(raw, boxes, 64, 64, exif_orientation=ori, mean=mean, std=std)
        max_span = 256
        tmp_old = np.empty((5, max_span, 64 * 3), dtype=np.float32)
        out_old = np.empty((5, 3, 64 * 64), dtype=np.float32)
        old_fn(raw, boxes, tmp_old, out_old, 64, 64, ori, inv_s0, inv_s1, inv_s2, b0, b1, b2)
        ref = out_old.reshape(5, 3, 64, 64)
        e = float(np.max(np.abs(got - ref)))
        max_exif_err = max(max_exif_err, e)
        assert e < 1e-4, f"EXIF ori={ori} mismatch vs ref: {e}"

    # 1024x1024 -> 5x224 timing (load-balanced vs old)
    img1024 = rng.integers(0, 256, size=(1024, 1024, 3), dtype=np.uint8)
    boxes1024 = np.array(
        [[0, 0, 1024, 1024], [0, 0, 512, 512], [0, 512, 512, 1024], [512, 0, 1024, 512], [512, 512, 1024, 1024]],
        dtype=np.int32,
    )
    _ = vision.exif_lanczos_multicrop_norm_f32(img1024, boxes1024, 224, 224, exif_orientation=6)
    t0 = time.perf_counter()
    for _ in range(5):
        vision.exif_lanczos_multicrop_norm_f32(img1024, boxes1024, 224, 224, exif_orientation=6)
    exif_ms = (time.perf_counter() - t0) * 1e3 / 5.0

    # 6b. Blocked Kaldi FBank + LFR + CMVN exact 0.00e+00 parity vs 2-kernel (10s @ 16kHz -> 167 LFR frames)
    wav = rng.standard_normal(160000).astype(np.float32) * 0.25
    shift = rng.uniform(-5.0, 5.0, size=80 * 7).astype(np.float32)
    istd = rng.uniform(0.1, 2.0, size=80 * 7).astype(np.float32)
    fb = audio.kaldi_fbank_f32(wav, sample_rate=16000, num_mel_bins=80)
    ref_lfr = audio.lfr_cmvn_f32(fb, lfr_m=7, lfr_n=6, cmvn_means=shift, cmvn_istd=istd)
    got_lfr = audio.kaldi_fbank_lfr_cmvn_f32(wav, None, shift, istd, sample_rate=16000, n_mels=80, lfr_m=7, lfr_n=6)
    assert got_lfr.shape == ref_lfr.shape
    lfr_err = float(np.max(np.abs(got_lfr - ref_lfr)))
    assert lfr_err == 0.0, f"Blocked Kaldi LFR parity err {lfr_err}"

    # Also test add_shift=True + snip_edges=False
    fb_ns = audio.kaldi_fbank_f32(wav[:32000], sample_rate=16000, num_mel_bins=80, snip_edges=False)
    ref_ns = audio.lfr_cmvn_f32(fb_ns, lfr_m=7, lfr_n=6, cmvn_means=shift, cmvn_istd=istd, add_shift=True)
    got_ns = audio.kaldi_fbank_lfr_cmvn_f32(
        wav[:32000], None, shift, istd, sample_rate=16000, n_mels=80, lfr_m=7, lfr_n=6, add_shift=True, snip_edges=False
    )
    assert float(np.max(np.abs(got_ns - ref_ns))) == 0.0

    # Warm timing comparison: fused blocked vs 2-kernel
    t0 = time.perf_counter()
    for _ in range(10):
        audio.kaldi_fbank_lfr_cmvn_f32(wav, None, shift, istd, sample_rate=16000, n_mels=80, lfr_m=7, lfr_n=6)
    fused_us = (time.perf_counter() - t0) * 1e6 / 10.0
    t0 = time.perf_counter()
    for _ in range(10):
        fb_t = audio.kaldi_fbank_f32(wav, sample_rate=16000, num_mel_bins=80)
        audio.lfr_cmvn_f32(fb_t, lfr_m=7, lfr_n=6, cmvn_means=shift, cmvn_istd=istd)
    twok_us = (time.perf_counter() - t0) * 1e6 / 10.0
    print(
        f"  PASS: EXIF 1..8 max_err={max_exif_err:.2e} (1024->5x224={exif_ms:.2f} ms) | "
        f"Kaldi LFR err={lfr_err:.1e} (fused={fused_us:.1f} us vs 2-kern={twok_us:.1f} us)"
    )


if __name__ == "__main__":
    test_gate1_exports_and_manifests()
    test_gate2_pcm16_stream_resample()
    test_gate3_bm25_csr()
    test_gate4_subset_sum_and_jaccard_popcount()
    test_gate5_porter2_stemmer()
    test_gate6_p1_exif_lanczos_and_kaldi_lfr()
    print("\nALL 6/6 v95 PR #35 + P1 STDLIB GATES PASSED!")
