#!/usr/bin/env python3
"""Nytro v3.4 Track J Verification & Benchmark Suite (`test_v85_json_num_format.py`):

Verifies all 5 gates end-to-end for `nytro.stdlib.jsonfmt`:
  Gate 1: `format_i64_ascii` & `format_i64_json_array` 100% bit-exact vs Python `str` / `json.dumps`
          across edge cases (`0, +-1, +-99, +-100, INT32_MIN/MAX, INT64_MIN/MAX`, 10,000 random `i64`s,
          sequential + `prange` parallel paths, and zero-NumPy pure-Python fallback).
  Gate 2: `format_f64_json` & `format_f64_json_array` 100% bit-exact IEEE-754 round-trip
          (`struct.pack('<d', float(s)) == struct.pack('<d', x)`) AND valid RFC 8259 JSON across
          25,000+ tricky & random doubles (normals, subnormals, `+-0.0`, `DBL_MIN`, `DBL_MAX`,
          powers of 10/2, boundary exponents, RL logprobs, raw random bit patterns, sequential +
          `prange` parallel + zero-NumPy fallback) + clean `ValueError` rejection of `NaN`/`+-Inf`.
  Gate 3: `render_tito_logprobs_json` exact `json.loads` parity vs vLLM-style Python/NumPy reference
          across normal rows, `NaN` clamping, `< clamp_min` clamping, missing `-1` slots, duplicate
          top-k IDs, `+-Inf` rejection, zero-NumPy fallback, and full `[8192, 6]` TITO RL blocks.
  Gate 4: Independent `nytro-check` (`witnesses_bound=true`, `completeness_audited=true`,
          `pyvir_bound=true`) on all 5 verified kernels + 5-rule AST import-boundary check.
  Gate 5: Live Apple Silicon benchmarks:
          - `format_i64_json_array` (65,536 ints) vs `json.dumps`
          - `format_f64_json_array` (65,536 logprobs) vs `json.dumps`
          - `render_tito_logprobs_json` (`[8192, 6]` TITO RL block) vs vLLM-style NumPy + `json.dumps`
            + object-array + `b"".join` baseline.
"""

from __future__ import annotations

import json
import math
import random
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import numpy as np  # noqa: E402
import nytro  # noqa: E402
from nytro.stdlib import jsonfmt  # noqa: E402


def _pack_f64(x: float) -> bytes:
    return struct.pack("<d", x)


def _vllm_tito_reference(ids_2d: np.ndarray, vals_2d: np.ndarray, clamp_min: float = -9999.0) -> bytes:
    """Reference vLLM-style NumPy + object-array + `json.dumps` + `b"".join` TITO logprobs renderer."""
    if np.isinf(vals_2d).any():
        raise ValueError("Non-finite +/-Inf logprob")
    clamped = np.where(np.isnan(vals_2d), clamp_min, vals_2d)
    clamped = np.where(clamped < clamp_min, clamp_min, clamped)
    ids_l = ids_2d.tolist()
    vals_l = clamped.tolist()
    n = len(ids_l)
    if n == 0:
        return b"[]"
    parts = np.empty(n, dtype=object)
    for r in range(n):
        row_ids = ids_l[r]
        row_vals = vals_l[r]
        sid = row_ids[0]
        seen = set()
        top: List[dict[str, Any]] = []
        rank = 0
        for c in range(1, len(row_ids)):
            tid = row_ids[c]
            if tid < 0 or tid in seen:
                continue
            seen.add(tid)
            top.append({"token_id": tid, "logprob": row_vals[c]})
            if tid == sid and rank == 0:
                rank = len(top)
        if rank == 0:
            rank = len(top) + 1
        obj = {
            "token_id": sid,
            "logprob": row_vals[0],
            "rank": rank,
            "top_logprobs": top,
        }
        parts[r] = json.dumps(obj, separators=(",", ":")).encode("ascii")
    return b"[" + b",".join(parts.tolist()) + b"]"


def gate_1_i64_exactness() -> None:
    print("=== Gate 1: `format_i64_ascii` & `format_i64_json_array` Bit-Exactness ===")
    edges = [
        0, 1, -1, 2, -2, 9, -9, 10, -10, 11, -11, 99, -99, 100, -100,
        999, -999, 1000, -1000, 9999, -9999, 10000, -10000,
        (1 << 31) - 1, -(1 << 31), (1 << 32) - 1, -(1 << 32),
        (1 << 53) - 1, -(1 << 53),
        (1 << 63) - 1, -(1 << 63),
    ]

    # Empty
    b_empty, off_empty = jsonfmt.format_i64_ascii([])
    assert b_empty == b"" and len(off_empty) == 1 and int(off_empty[0]) == 0
    assert jsonfmt.format_i64_json_array([]) == b"[]"

    # Sequential path (N < 4096)
    buf, off = jsonfmt.format_i64_ascii(edges)
    assert len(off) == len(edges) + 1 and int(off[0]) == 0 and int(off[-1]) == len(buf)
    for i, v in enumerate(edges):
        s = buf[int(off[i]) : int(off[i + 1])].decode("ascii")
        assert s == str(v), f"i64 edge mismatch at {i}: got {s!r}, expected {str(v)!r}"
    j_edges = jsonfmt.format_i64_json_array(edges)
    assert j_edges == json.dumps(edges, separators=(",", ":")).encode("ascii")

    # Parallel path (10,000 random i64s including extreme boundaries)
    rng = np.random.default_rng(2026)
    rand_i64 = rng.integers(-(1 << 63), (1 << 63) - 1, size=10000, dtype=np.int64)
    rand_i64[: len(edges)] = np.array(edges, dtype=np.int64)
    buf_p, off_p = jsonfmt.format_i64_ascii(rand_i64)
    assert len(off_p) == 10001 and int(off_p[-1]) == len(buf_p)
    for i in range(10000):
        s = buf_p[int(off_p[i]) : int(off_p[i + 1])].decode("ascii")
        exp = str(int(rand_i64[i]))
        assert s == exp, f"parallel i64 mismatch at {i}: {s!r} != {exp!r}"
    j_p = jsonfmt.format_i64_json_array(rand_i64)
    assert j_p == json.dumps(rand_i64.tolist(), separators=(",", ":")).encode("ascii")

    # Pure-Python zero-NumPy fallback
    orig_np = jsonfmt.np
    try:
        jsonfmt.np = None
        b_py, off_py = jsonfmt.format_i64_ascii(edges)
        assert isinstance(off_py, list) and len(off_py) == len(edges) + 1
        assert [b_py[off_py[i] : off_py[i + 1]].decode("ascii") for i in range(len(edges))] == [
            str(v) for v in edges
        ]
        assert jsonfmt.format_i64_json_array(edges) == j_edges
        assert jsonfmt.format_i64_json_array([]) == b"[]"
    finally:
        jsonfmt.np = orig_np

    print(
        f"  [PASS] {len(edges)} edge cases (incl. INT64_MIN/MAX) + 10,000 random i64s "
        f"(seq + prange + zero-NumPy) 100% bit-exact"
    )


def gate_2_f64_ryu_roundtrip() -> None:
    print("=== Gate 2: `format_f64_json` & `format_f64_json_array` Ryu Bit-Exact Round-Trip ===")
    # Empty
    b_e, off_e = jsonfmt.format_f64_json([])
    assert b_e == b"" and len(off_e) == 1 and int(off_e[0]) == 0
    assert jsonfmt.format_f64_json_array([]) == b"[]"

    tricky: List[float] = [
        0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 0.1, 0.2, 0.3, -0.1, -0.2, -0.3,
        math.pi, -math.pi, math.e,
        sys.float_info.min, -sys.float_info.min,
        sys.float_info.max, -sys.float_info.max,
        5e-324, -5e-324, 1e-323, 2.225073858507201e-308, -2.225073858507201e-308,
        2.2250738585072014e-308,
        1e-5, 9.999999999999999e-5, 1e-4, 0.000125, -0.000125,
        1e15, 9.999999999999998e15, 1e16, -1e16,
        1.0000000000000002, 0.9999999999999999,
        -1e-12, -1e-9, -1e-6, -1e-4, -0.6931471805599453, -12.345, -9999.0,
    ]
    # Powers of 10 across full range
    for p in range(-323, 309):
        tricky.append(float(f"1e{p}"))
        tricky.append(-float(f"1e{p}"))
        if p < 308:
            tricky.append(float(f"9.999999999999998e{p}"))
    # Powers of 2 across full binary64 range (subnormals + normals)
    for p in range(-1074, 1024):
        tricky.append(math.ldexp(1.0, p))
        tricky.append(-math.ldexp(1.0, p))

    # Sequential path on tricky set (< 4096 if sliced, let's test first 2000 sequentially + all together in parallel!)
    seq_sub = tricky[:2000]
    b_seq, off_seq = jsonfmt.format_f64_json(seq_sub)
    for i, x in enumerate(seq_sub):
        s = b_seq[int(off_seq[i]) : int(off_seq[i + 1])].decode("ascii")
        x_rt = json.loads(s)
        assert _pack_f64(x_rt) == _pack_f64(x), f"seq roundtrip mismatch: {x!r} -> {s!r} -> {x_rt!r}"
    j_seq = jsonfmt.format_f64_json_array(seq_sub)
    parsed_seq = json.loads(j_seq)
    assert len(parsed_seq) == len(seq_sub)
    for x, y in zip(seq_sub, parsed_seq):
        assert _pack_f64(y) == _pack_f64(x)

    # 20,000+ random doubles (raw IEEE-754 bit patterns + RL logprobs + uniform) -> triggers prange parallel path!
    py_rng = random.Random(314159)
    rand_vals: List[float] = list(tricky)
    for _ in range(15000):
        bits = py_rng.getrandbits(64)
        if ((bits >> 52) & 0x7FF) == 0x7FF:
            continue
        rand_vals.append(struct.unpack("<d", struct.pack("<Q", bits))[0])
    np_rng = np.random.default_rng(314159)
    rand_vals.extend((-np_rng.exponential(scale=4.0, size=5000)).tolist())
    rand_vals.extend((np_rng.uniform(-1e6, 1e6, size=3000)).tolist())

    arr_all = np.array(rand_vals, dtype=np.float64)
    b_all, off_all = jsonfmt.format_f64_json(arr_all)
    assert len(off_all) == len(arr_all) + 1 and int(off_all[-1]) == len(b_all)
    exact_json_dumps_matches = 0
    for i, x in enumerate(rand_vals):
        s = b_all[int(off_all[i]) : int(off_all[i + 1])].decode("ascii")
        x_rt = float(s)
        assert _pack_f64(x_rt) == _pack_f64(x), f"parallel roundtrip mismatch at {i}: {x!r} -> {s!r}"
        if s == json.dumps(x):
            exact_json_dumps_matches += 1

    j_all = jsonfmt.format_f64_json_array(arr_all)
    parsed_all = json.loads(j_all)
    assert len(parsed_all) == len(rand_vals)
    for x, y in zip(rand_vals, parsed_all):
        assert _pack_f64(y) == _pack_f64(x)

    # Pure-Python zero-NumPy fallback
    orig_np = jsonfmt.np
    try:
        jsonfmt.np = None
        sample_py = tricky[:256]
        b_py, off_py = jsonfmt.format_f64_json(sample_py)
        assert isinstance(off_py, list) and len(off_py) == len(sample_py) + 1
        for i, x in enumerate(sample_py):
            s = b_py[off_py[i] : off_py[i + 1]].decode("ascii")
            assert _pack_f64(json.loads(s)) == _pack_f64(x)
        j_py = jsonfmt.format_f64_json_array(sample_py)
        assert [_pack_f64(y) for y in json.loads(j_py)] == [_pack_f64(x) for x in sample_py]
    finally:
        jsonfmt.np = orig_np

    # Reject NaN, +Inf, -Inf cleanly in BOTH sequential and parallel paths!
    bad_vals = [float("nan"), float("inf"), float("-inf"), struct.unpack("<d", struct.pack("<Q", 0xFFF8000000000001))[0]]
    for bv in bad_vals:
        for fn in (jsonfmt.format_f64_json, jsonfmt.format_f64_json_array):
            # Sequential
            raised = False
            try:
                fn([1.0, bv, 2.0])
            except ValueError:
                raised = True
            assert raised, f"{fn.__name__} failed to reject {bv!r} (seq)"
            # Parallel
            arr_bad = np.ones(4100, dtype=np.float64)
            arr_bad[3999] = bv
            raised_p = False
            try:
                fn(arr_bad)
            except ValueError:
                raised_p = True
            assert raised_p, f"{fn.__name__} failed to reject {bv!r} (parallel)"

    print(
        f"  [PASS] {len(rand_vals):,} finite doubles 100% bit-exact round-trip & valid RFC 8259 JSON "
        f"(char-for-char json.dumps match: {exact_json_dumps_matches:,}/{len(rand_vals):,}); "
        f"NaN/+Inf/-Inf cleanly rejected in seq & parallel!"
    )


def gate_3_tito_logprobs() -> None:
    print("=== Gate 3: `render_tito_logprobs_json` Exact vLLM Parity ===")
    # Empty
    assert jsonfmt.render_tito_logprobs_json(np.zeros((0, 6), dtype=np.int64), np.zeros((0, 6), dtype=np.float64)) == b"[]"

    # K = 1 (sampled token only, no top-k candidates)
    ids_k1 = np.array([[42], [0], [-1]], dtype=np.int64)
    vals_k1 = np.array([[-0.25], [float("nan")], [-50000.0]], dtype=np.float64)
    out_k1 = jsonfmt.render_tito_logprobs_json(ids_k1, vals_k1, clamp_min=-9999.0)
    assert json.loads(out_k1) == json.loads(_vllm_tito_reference(ids_k1, vals_k1, clamp_min=-9999.0))

    # Tricky cases: NaN, < clamp_min, == clamp_min, -1 missing slots, duplicate top-k IDs, rank 1/mid/absent
    ids_tricky = np.array(
        [
            [42, 42, 10, 20, -1, 30],         # rank 1, missing slot
            [99, 10, 99, 10, 99, -1],         # duplicate 10 & 99 -> dedup keeps first -> rank 2
            [77, 10, 20, 30, 40, 50],         # sampled absent -> rank = 6
            [5, -1, -1, -1, -1, -1],          # all top-k missing -> top_logprobs=[], rank=1
            [123456, 123456, 0, 0, -2, 7],    # negative slot -2 omitted, dup 0 skipped
        ],
        dtype=np.int64,
    )
    vals_tricky = np.array(
        [
            [-0.0, -0.0, -1.5, -2.5, 0.0, -9999.0],
            [float("nan"), -0.1, -10000.0, -0.2, -0.3, 0.0],
            [-1e9, -1e-12, float("nan"), -9999.0001, -9998.9999, -0.5],
            [-0.1234567890123456, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-3.141592653589793, -3.141592653589793, -1e-300, -1.0, 0.0, -42.0],
        ],
        dtype=np.float64,
    )
    out_tricky = jsonfmt.render_tito_logprobs_json(ids_tricky, vals_tricky, clamp_min=-9999.0)
    ref_tricky = _vllm_tito_reference(ids_tricky, vals_tricky, clamp_min=-9999.0)
    assert json.loads(out_tricky) == json.loads(ref_tricky)
    assert out_tricky == ref_tricky

    # Reject +Inf and -Inf (in col 0 and top-k cols) + non-finite clamp_min
    for bad_pos in ((0, 0), (1, 3), (2, 5)):
        for inf_val in (float("inf"), float("-inf")):
            v_bad = vals_tricky.copy()
            v_bad[bad_pos] = inf_val
            raised = False
            try:
                jsonfmt.render_tito_logprobs_json(ids_tricky, v_bad)
            except ValueError:
                raised = True
            assert raised, f"Failed to reject {inf_val} at {bad_pos}"
    for bad_cmin in (float("nan"), float("inf"), float("-inf")):
        raised = False
        try:
            jsonfmt.render_tito_logprobs_json(ids_tricky, vals_tricky, clamp_min=bad_cmin)
        except ValueError:
            raised = True
        assert raised

    # Zero-NumPy pure-Python fallback
    orig_np = jsonfmt.np
    try:
        jsonfmt.np = None
        out_py = jsonfmt.render_tito_logprobs_json(ids_tricky.tolist(), vals_tricky.tolist(), clamp_min=-9999.0)
        assert out_py == ref_tricky
    finally:
        jsonfmt.np = orig_np

    # Full 8,192-row RL block with injected NaNs, < clamp_min, missing -1s, duplicate top-k IDs
    rng = np.random.default_rng(8192)
    N, K = 8192, 6
    ids_big = rng.integers(0, 128256, size=(N, K), dtype=np.int64)
    vals_big = -rng.exponential(scale=3.0, size=(N, K)).astype(np.float64)
    # Inject realistic edge patterns across rows
    ids_big[0::2, 1] = ids_big[0::2, 0]       # 50% rank 1
    ids_big[1::4, 3] = ids_big[1::4, 0]       # 25% rank 3
    ids_big[0::7, 4] = ids_big[0::7, 2]       # duplicate top-k IDs
    ids_big[0::5, 5] = -1                     # missing slots
    vals_big[0::11, 2] = float("nan")         # NaN logprobs
    vals_big[0::13, 0] = -15000.0             # below clamp_min

    out_big = jsonfmt.render_tito_logprobs_json(ids_big, vals_big, clamp_min=-9999.0)
    ref_big = _vllm_tito_reference(ids_big, vals_big, clamp_min=-9999.0)
    assert out_big == ref_big
    parsed_big = json.loads(out_big)
    assert len(parsed_big) == N

    print(
        f"  [PASS] Tricky edge cases + +/-Inf rejection + zero-NumPy fallback + full [{N}, {K}] TITO block "
        f"({len(out_big):,} bytes) 100% byte-exact vs reference!"
    )


def gate_4_tcb_and_ast_isolation() -> None:
    print("=== Gate 4: Independent `nytro-check` TCB Proof Audit & 5-Rule AST Isolation ===")
    kernels = [
        ("format_i64_ascii", jsonfmt.get_format_i64_ascii),
        ("format_i64_ascii_parallel", jsonfmt.get_format_i64_ascii_parallel),
        ("format_f64_json", jsonfmt.get_format_f64_json),
        ("format_f64_json_parallel", jsonfmt.get_format_f64_json_parallel),
        ("render_tito_logprobs_json", jsonfmt.get_render_tito_logprobs_json),
    ]
    checker_bin = nytro._bin_path("nytro-check")
    total_obs = 0
    for name, getter in kernels:
        fn = getter()
        meta = nytro._REGISTRY[fn]
        cert_path = meta["cert_path"]
        pyvir_path = meta["pyvir_path"]
        res = subprocess.run(
            [str(checker_bin), str(cert_path), "--pyvir", str(pyvir_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        out_line = res.stdout.strip()
        assert "VERIFIED OK" in out_line, out_line
        assert "pyvir_bound=true" in out_line, out_line
        assert "completeness_audited=true" in out_line, out_line
        assert "witnesses_bound=true" in out_line, out_line
        for tok in out_line.split():
            if tok.startswith("obligations="):
                total_obs += int(tok.split("=", 1)[1])
        print(f"  [PASS] {name}: {out_line}")

    r_ast = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_import_boundaries.py")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "BOUNDARIES OK" in r_ast.stdout, r_ast.stdout
    print(f"  [PASS] {r_ast.stdout.strip()} (total verified obligations={total_obs})")


def gate_5_benchmarks() -> None:
    print("=== Gate 5: Live Benchmarks (Apple Silicon M3 Pro) ===")
    rng = np.random.default_rng(42)

    # Benchmark 1: format_i64_json_array (65,536 ints)
    arr_i = rng.integers(-(10**12), 10**12, size=65536, dtype=np.int64)
    _ = jsonfmt.format_i64_json_array(arr_i)
    iters_i = 20
    t0 = time.perf_counter()
    for _ in range(iters_i):
        out_i = jsonfmt.format_i64_json_array(arr_i)
    ms_nytro_i = (time.perf_counter() - t0) / iters_i * 1e3

    t0 = time.perf_counter()
    for _ in range(iters_i):
        ref_i = json.dumps(arr_i.tolist(), separators=(",", ":")).encode("ascii")
    ms_py_i = (time.perf_counter() - t0) / iters_i * 1e3
    assert out_i == ref_i
    print(
        f"  format_i64_json_array (65,536 i64s, {len(out_i)/1e6:.2f} MB): "
        f"Nytro={ms_nytro_i:.2f} ms vs json.dumps={ms_py_i:.2f} ms -> {ms_py_i / ms_nytro_i:.1f}x"
    )

    # Benchmark 2: format_f64_json_array (65,536 logprobs)
    arr_f = -rng.exponential(scale=3.0, size=65536).astype(np.float64)
    _ = jsonfmt.format_f64_json_array(arr_f)
    iters_f = 15
    t0 = time.perf_counter()
    for _ in range(iters_f):
        out_f = jsonfmt.format_f64_json_array(arr_f)
    ms_nytro_f = (time.perf_counter() - t0) / iters_f * 1e3

    t0 = time.perf_counter()
    for _ in range(iters_f):
        ref_f = json.dumps(arr_f.tolist(), separators=(",", ":")).encode("ascii")
    ms_py_f = (time.perf_counter() - t0) / iters_f * 1e3
    assert out_f == ref_f
    print(
        f"  format_f64_json_array (65,536 f64s, {len(out_f)/1e6:.2f} MB): "
        f"Nytro={ms_nytro_f:.2f} ms vs json.dumps={ms_py_f:.2f} ms -> {ms_py_f / ms_nytro_f:.1f}x"
    )

    # Benchmark 3: render_tito_logprobs_json ([8192, 6] TITO RL block)
    N, K = 8192, 6
    ids_t = rng.integers(0, 128256, size=(N, K), dtype=np.int64)
    ids_t[:, 1] = ids_t[:, 0]
    ids_t[0::8, 5] = -1
    vals_t = -rng.exponential(scale=2.5, size=(N, K)).astype(np.float64)
    vals_t[0::32, 3] = float("nan")
    _ = jsonfmt.render_tito_logprobs_json(ids_t, vals_t)

    iters_t = 15
    t0 = time.perf_counter()
    for _ in range(iters_t):
        out_t = jsonfmt.render_tito_logprobs_json(ids_t, vals_t)
    ms_nytro_t = (time.perf_counter() - t0) / iters_t * 1e3

    iters_ref = 5
    t0 = time.perf_counter()
    for _ in range(iters_ref):
        ref_t = _vllm_tito_reference(ids_t, vals_t)
    ms_py_t = (time.perf_counter() - t0) / iters_ref * 1e3
    assert out_t == ref_t
    print(
        f"  render_tito_logprobs_json ([8192, 6], {len(out_t)/1e6:.2f} MB): "
        f"Nytro={ms_nytro_t:.2f} ms vs vLLM NumPy+json.dumps+join={ms_py_t:.2f} ms -> {ms_py_t / ms_nytro_t:.1f}x"
    )


def main() -> int:
    gate_1_i64_exactness()
    gate_2_f64_ryu_roundtrip()
    gate_3_tito_logprobs()
    gate_4_tcb_and_ast_isolation()
    gate_5_benchmarks()
    print("\nALL V85 JSON NUMBER FORMATTING & TITO LOGPROBS GATES PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
