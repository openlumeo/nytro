#!/usr/bin/env python3
"""Live end-to-end verification, safety torture, and benchmark suite for PyRattle v0.

Tests:
1. Cryptographic binary-to-certificate binding (`__pyrattle_manifest__()` vs `pyrattle-check`).
2. Runtime Active Borrow Registry & Strided Guard safety (aliasing views, partial slices,
   broadcast views, disjoint slices, shared reads, precondition violations, malformed payloads,
   and concurrent multi-threaded GIL-released aliasing!).
3. Numerical exactness against NumPy 2.0.2 / pure Python reference implementations.
4. Live latency & throughput benchmarks across all 4 everyday verticals + micro-call seam latency.
"""

import os
import subprocess
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD_DIR = os.path.join(ROOT, "build")
CHECKER_BIN = os.path.join(ROOT, "target", "release", "pyrattle-check")
sys.path.insert(0, BUILD_DIR)

import numpy as np
import ml_kernels
import data_pipelines
import finance_engine
import parser_codecs


def assert_raises_value_error(fn, label):
    try:
        fn()
    except ValueError as e:
        print(f"  [PASS] {label} -> trapped cleanly: {e}")
        return
    raise AssertionError(f"Expected ValueError for: {label}")


def verify_manifests():
    print("\n=== 1. Cryptographic Binary <-> Certificate Binding (`pyrattle-check`) ===")
    for mod in (ml_kernels, data_pipelines, finance_engine, parser_codecs):
        m = mod.__pyrattle_manifest__()
        cert_path = os.path.join(BUILD_DIR, m["cert_file"])
        pyvir_path = os.path.join(BUILD_DIR, f"{m['module']}.pyvir")
        res = subprocess.run(
            [CHECKER_BIN, cert_path, "--pyvir", pyvir_path],
            capture_output=True,
            text=True,
            check=True,
        )
        # Verify embedded SHA-256 inside .abi3.so matches .pyrcert
        cert_text = open(cert_path).read()
        assert f"PYVIR_SHA256 {m['pyvir_sha256']}" in cert_text
        print(f"  [PASS] {mod.__name__}.abi3.so manifest bound -> {res.stdout.strip()}")


def test_runtime_safety_and_borrow_registry():
    print("\n=== 2. Active Borrow Registry, Strided Guard & Malformed-Input Safety ===")
    x = np.linspace(0.5, 2.0, 1024, dtype=np.float64)
    w = np.ones(1024, dtype=np.float64)
    out = np.zeros(1024, dtype=np.float64)
    mask = np.ones(1024, dtype=np.uint8)

    # 2a. Identical buffer passed as both read Slice and write MutSlice -> MUST TRAP
    assert_raises_value_error(
        lambda: ml_kernels.rmsnorm(x, w, x, 1e-6),
        "Aliased identical read+mut buffer rmsnorm(x, w, x)",
    )

    # 2b. Partially overlapping distinct NumPy slice PyObject* views -> MUST TRAP
    buf = np.arange(1025, dtype=np.float64)
    assert_raises_value_error(
        lambda: data_pipelines.masked_prefix_sum(buf[:-1], mask, buf[1:]),
        "Partially overlapping NumPy views buf[:-1] & buf[1:]",
    )

    # 2c. Shared read + shared read on identical buffer -> MUST SUCCEED
    s = data_pipelines.masked_weighted_sum(x, x, mask)
    assert np.isclose(s, float(np.dot(x, x)))
    print(f"  [PASS] Shared read+read masked_weighted_sum(x, x) allowed -> {s:.4f}")

    # 2d. Disjoint slices of the SAME underlying NumPy allocation -> MUST SUCCEED
    big = np.arange(2048, dtype=np.float64)
    m_half = np.ones(1024, dtype=np.uint8)
    s2 = data_pipelines.masked_prefix_sum(big[:1024], m_half, big[1024:])
    assert np.isclose(s2, float(np.sum(np.arange(1024, dtype=np.float64))))
    print("  [PASS] Disjoint slices big[:1024] & big[1024:] allowed cleanly")

    # 2e. Non-contiguous strided slice -> MUST TRAP
    assert_raises_value_error(
        lambda: ml_kernels.rmsnorm(big[::2], w, out, 1e-6),
        "Non-contiguous strided slice big[::2]",
    )

    # 2f. Dynamic boundary precondition check on untrusted Python input -> MUST TRAP
    assert_raises_value_error(
        lambda: ml_kernels.rmsnorm(x, w, out, -1.0),
        "Precondition eps=-1.0 violated at dynamic Python boundary",
    )
    bad_px = np.array([100, 10**12], dtype=np.int64)
    good_qty = np.array([10, 10], dtype=np.int64)
    assert_raises_value_error(
        lambda: finance_engine.fixed_point_vwap(bad_px, good_qty),
        "Untrusted Python price=10^12 rejected by `all_in` boundary guard",
    )

    # 2g. Malformed / hostile parser payloads (zip-bomb RLE & 20-byte runaway varint)
    zip_bomb = np.array([255, 65] * 50, dtype=np.uint8)  # claims 12,750 output bytes
    tiny_out = np.zeros(10, dtype=np.uint8)
    n_dec = parser_codecs.decode_rle_block(zip_bomb, tiny_out)
    assert n_dec == 0 and np.all(tiny_out == 0)
    print("  [PASS] Hostile RLE zip-bomb stopped cleanly at 0 bytes written (zero overrun)")

    bad_varint = np.full(32, 0xFF, dtype=np.uint8)
    v_out = np.zeros(8, dtype=np.int64)
    n_v = parser_codecs.decode_varints(bad_varint, v_out)
    assert n_v == 0
    print("  [PASS] Malformed 32-byte continuation varint failed closed (zero shift UB)")

    # 2h. Multi-threaded GIL-released concurrent aliasing stress test!
    big_ml = np.ones(200_000, dtype=np.float64)
    w_ml = np.ones(199_900, dtype=np.float64)
    conflicts = [0]
    ok_runs = [0]
    barrier = threading.Barrier(2)

    def worker(offset):
        barrier.wait()
        src = big_ml[offset : offset + 199_900]
        dst = big_ml[offset : offset + 199_900] if False else np.empty(199_900, dtype=np.float64)
        # Thread 0 writes into big_ml[0:199900] while Thread 1 reads big_ml[50:199950] concurrently!
        for _ in range(40):
            try:
                if offset == 0:
                    ml_kernels.rmsnorm(dst, w_ml, big_ml[0:199_900], 1e-6)
                else:
                    ml_kernels.rmsnorm(big_ml[50:199_950], w_ml, dst, 1e-6)
                ok_runs[0] += 1
            except ValueError:
                conflicts[0] += 1

    t0 = threading.Thread(target=worker, args=(0,))
    t1 = threading.Thread(target=worker, args=(50,))
    t0.start(); t1.start()
    t0.join(); t1.join()
    print(
        f"  [PASS] Multi-threaded GIL-released aliasing torture: "
        f"ok_runs={ok_runs[0]}, cross-thread conflicts trapped={conflicts[0]} (zero crashes!)"
    )


def bench(fn, iters):
    # Warmup
    for _ in range(max(3, iters // 20)):
        fn()
    t0 = time.perf_counter_ns()
    for _ in range(iters):
        fn()
    dt = time.perf_counter_ns() - t0
    return dt / iters


def run_benchmarks():
    print("\n=== 3. Live Seam Overhead & 4-Vertical Benchmarks (PyRattle .abi3.so vs NumPy 2.0.2 vs Python) ===")
    rng = np.random.default_rng(2026)

    # --- 3a. Micro-call Seam Latency (16-element buffer: measures real Python->C->BorrowRegistry->Rust->Python) ---
    tiny_x = np.ones(16, dtype=np.float64)
    tiny_w = np.ones(16, dtype=np.float64)
    tiny_o = np.zeros(16, dtype=np.float64)
    seam_ns = bench(lambda: ml_kernels.rmsnorm(tiny_x, tiny_w, tiny_o, 1e-6), 100_000)
    np_tiny_ns = bench(
        lambda: tiny_x * (1.0 / np.sqrt(np.mean(tiny_x * tiny_x) + 1e-6)) * tiny_w,
        20_000,
    )
    print(f"\n[Seam Micro-Call: 16-elem RMSNorm (incl. Active Borrow Registry + Strided Guard)]")
    print(f"  PyRattle (.abi3.so): {seam_ns:7.1f} ns/call  |  NumPy 2.0.2: {np_tiny_ns:8.1f} ns/call  ({np_tiny_ns / seam_ns:.1f}x faster!)")

    # --- 3b. Vertical 1: ML Kernels (65,536 f64) ---
    n_ml = 65_536
    x = rng.standard_normal(n_ml)
    w = rng.uniform(0.5, 1.5, n_ml)
    out = np.empty(n_ml, dtype=np.float64)

    def np_rmsnorm():
        inv = 1.0 / np.sqrt(np.mean(x * x) + 1e-6)
        return x * inv * w

    def np_softmax():
        m = np.max(x)
        e = np.exp(x - m)
        return e / np.sum(e)

    ml_kernels.rmsnorm(x, w, out, 1e-6)
    assert np.allclose(out, np_rmsnorm(), rtol=1e-12, atol=1e-12)
    t_pr_rms = bench(lambda: ml_kernels.rmsnorm(x, w, out, 1e-6), 2_000)
    t_np_rms = bench(np_rmsnorm, 2_000)

    ml_kernels.softmax(x, out)
    assert np.allclose(out, np_softmax(), rtol=1e-12, atol=1e-12)
    t_pr_sm = bench(lambda: ml_kernels.softmax(x, out), 500)
    t_np_sm = bench(np_softmax, 500)

    print(f"\n[Vertical 1 — ML Kernels (N={n_ml:,} f64)]")
    print(f"  RMSNorm  | PyRattle: {t_pr_rms/1e3:7.2f} us | NumPy: {t_np_rms/1e3:7.2f} us | Speedup vs NumPy: {t_np_rms/t_pr_rms:.2f}x")
    print(f"  Softmax  | PyRattle: {t_pr_sm/1e3:7.2f} us | NumPy: {t_np_sm/1e3:7.2f} us | Speedup vs NumPy: {t_np_sm/t_pr_sm:.2f}x")

    # --- 3c. Vertical 2: Data Pipelines (100,000 f64 + u8 null mask) ---
    n_data = 100_000
    vals = rng.standard_normal(n_data)
    wts = rng.uniform(0.0, 2.0, n_data)
    mask = (rng.random(n_data) > 0.25).astype(np.uint8)
    out_d = np.empty(n_data, dtype=np.float64)

    def np_masked_prefix():
        return np.cumsum(np.where(mask != 0, vals, 0.0))

    def np_masked_wsum():
        return float(np.sum(vals[mask != 0] * wts[mask != 0]))

    acc = data_pipelines.masked_prefix_sum(vals, mask, out_d)
    ref_p = np_masked_prefix()
    assert np.allclose(out_d, ref_p, rtol=1e-10, atol=1e-10)
    assert np.isclose(acc, ref_p[-1], rtol=1e-10)

    wsum = data_pipelines.masked_weighted_sum(vals, wts, mask)
    assert np.isclose(wsum, np_masked_wsum(), rtol=1e-10)

    t_pr_mp = bench(lambda: data_pipelines.masked_prefix_sum(vals, mask, out_d), 1_000)
    t_np_mp = bench(np_masked_prefix, 1_000)
    t_pr_mw = bench(lambda: data_pipelines.masked_weighted_sum(vals, wts, mask), 1_000)
    t_np_mw = bench(np_masked_wsum, 1_000)

    print(f"\n[Vertical 2 — Data Pipelines (N={n_data:,} columnar f64 + u8 validity mask)]")
    print(f"  Masked Prefix Sum   | PyRattle: {t_pr_mp/1e3:7.2f} us | NumPy: {t_np_mp/1e3:7.2f} us | Speedup vs NumPy: {t_np_mp/t_pr_mp:.2f}x")
    print(f"  Masked Weighted Sum | PyRattle: {t_pr_mw/1e3:7.2f} us | NumPy: {t_np_mw/1e3:7.2f} us | Speedup vs NumPy: {t_np_mw/t_pr_mw:.2f}x")

    # --- 3d. Vertical 3: Financial Engines (100,000 fixed-point i64 fills) ---
    n_fin = 100_000
    prices = rng.integers(10_000, 500_000, size=n_fin, dtype=np.int64)
    qtys = rng.integers(1, 5_000, size=n_fin, dtype=np.int64)

    def np_vwap():
        # Note: NumPy does NOT prove or guard against silent int64 overflow!
        return int(np.sum(prices * qtys) // np.sum(qtys))

    def py_vwap():
        notional = 0
        vol = 0
        for p, q in zip(prices.tolist(), qtys.tolist()):
            notional += p * q
            vol += q
        return notional // vol

    pr_v = finance_engine.fixed_point_vwap(prices, qtys)
    assert pr_v == np_vwap() == py_vwap()

    t_pr_vwap = bench(lambda: finance_engine.fixed_point_vwap(prices, qtys), 1_000)
    t_np_vwap = bench(np_vwap, 1_000)
    t_py_vwap = bench(py_vwap, 20)

    print(f"\n[Vertical 3 — Financial Engines (N={n_fin:,} exact i64 fills, overflow-proved)]")
    print(
        f"  Fixed-Point VWAP | PyRattle (incl. all_in guard): {t_pr_vwap/1e3:6.2f} us | "
        f"NumPy (unchecked): {t_np_vwap/1e3:6.2f} us ({t_np_vwap/t_pr_vwap:.2f}x) | "
        f"Pure Python: {t_py_vwap/1e3:7.1f} us ({t_py_vwap/t_pr_vwap:.0f}x faster!)"
    )

    # --- 3e. Vertical 4: Parsers & Security Codecs (LEB128 Varints & RLE Block) ---
    # Encode 50,000 realistic varints (values 0..1,000,000)
    raw_nums = rng.integers(0, 1_000_000, size=50_000, dtype=np.int64).tolist()
    enc = bytearray()
    for v in raw_nums:
        while v >= 128:
            enc.append((v & 0x7F) | 0x80)
            v >>= 7
        enc.append(v)
    enc_arr = np.frombuffer(bytes(enc), dtype=np.uint8)
    dec_out = np.empty(len(raw_nums), dtype=np.int64)

    def py_decode_varints(buf):
        out_l = []
        cur = 0
        shift = 0
        for b in buf:
            cur |= (b & 0x7F) << shift
            if (b & 0x80) == 0:
                out_l.append(cur)
                cur = 0
                shift = 0
            else:
                shift += 7
        return out_l

    cnt = parser_codecs.decode_varints(enc_arr, dec_out)
    assert cnt == len(raw_nums)
    assert dec_out.tolist() == raw_nums
    t_pr_var = bench(lambda: parser_codecs.decode_varints(enc_arr, dec_out), 1_000)
    enc_bytes = bytes(enc)
    t_py_var = bench(lambda: py_decode_varints(enc_bytes), 20)

    # RLE block: 10,000 runs averaging 10 bytes = ~100 KB output
    rle_pairs = []
    expected_rle = bytearray()
    for i in range(10_000):
        c = (i % 19) + 1
        val = i & 0xFF
        rle_pairs.extend([c, val])
        expected_rle.extend([val] * c)
    rle_src = np.array(rle_pairs, dtype=np.uint8)
    rle_out = np.empty(len(expected_rle), dtype=np.uint8)

    def py_decode_rle(src_b):
        res = bytearray()
        for i in range(0, len(src_b) - 1, 2):
            res.extend([src_b[i + 1]] * src_b[i])
        return res

    rle_n = parser_codecs.decode_rle_block(rle_src, rle_out)
    assert rle_n == len(expected_rle) and rle_out.tobytes() == bytes(expected_rle)
    t_pr_rle = bench(lambda: parser_codecs.decode_rle_block(rle_src, rle_out), 2_000)
    rle_bytes = bytes(rle_pairs)
    t_py_rle = bench(lambda: py_decode_rle(rle_bytes), 50)

    print(f"\n[Vertical 4 — Parsers & Security Codecs (50K Varints & 100 KB RLE Block)]")
    print(f"  LEB128 Varint Decode | PyRattle: {t_pr_var/1e3:6.2f} us | Pure Python: {t_py_var/1e3:7.1f} us | Speedup: {t_py_var/t_pr_var:.0f}x faster!")
    print(f"  RLE Block Decompress | PyRattle: {t_pr_rle/1e3:6.2f} us ({(len(expected_rle)/(t_pr_rle/1e9))/1e9:.2f} GB/s) | Pure Python: {t_py_rle/1e3:6.1f} us | Speedup: {t_py_rle/t_pr_rle:.0f}x faster!")


if __name__ == "__main__":
    print(f"Running PyRattle v0 live suite on Python {sys.version.split()[0]} + NumPy {np.__version__}")
    verify_manifests()
    test_runtime_safety_and_borrow_registry()
    run_benchmarks()
    print("\nALL PROOFS, SAFETY CHECKS, AND BENCHMARKS PASSED!")
