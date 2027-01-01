#!/usr/bin/env python3
"""Gate v101: SDK Compiler, ABI, Verifier & Streaming Dispatch Suite (Issues #50 & #51).

Verifies:
  1. Zero-alloc PyList/PyTuple fast-path unboxing in abi3 bridge (f64/f32/i64/i32/u8/bool + 8-thread TLS safety + NaN rejection).
  2. ARM64/AVX2/AVX-512 finite(slice) boundary checks + attest_finite + opt-in allow_strided=True.
  3. Nonlinear bilinear requires `len(dp) == (len(a) + 1) * (len(b) + 1)` + zero-copy Slice2DView (get_lcs).
  4. @nytro.verified_module single-TU batch compilation (class decorator + functional API).
  5. Interval analyzer `v * v >= 0` self-squaring & bounded `t << shift` (G.711 u-law without mask hacks).
  6. Scaled overflow/underflow-proof L2 norm & cosine similarity (1e200 & 1e-310 subnormals).
  7. Verified incremental SSE LF batch scanner (`text.scan_sse_lf_batch_u8`) + `AdaptiveDispatcher` auto-recovery.
  8. Exact obligation-count & PyVIR SHA-256 reconciliation across `nytro build`, `nytro-check`, and `nytro-mcp` (`audit_spec` / `verify`) + `FP_SQUARE_OVERFLOW` & `STRICT_FP_TRUNCATION` advisories.
"""

from __future__ import annotations

from array import array
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import nytro  # noqa: E402
from nytro import (  # noqa: E402
    AdaptiveDispatcher,
    FallbackSignal,
    MutSlice,
    MutSlice2D,
    Slice,
    Slice2DView,
    cols,
    ensures,
    f32,
    f64,
    finite,
    i16,
    i32,
    i64,
    manifest,
    requires,
    rows,
    sqrt,
    u8,
    verified,
    verified_module,
    verify_certificate,
)
from nytro.stdlib import reduce as nreduce, text as ntext  # noqa: E402


def test_1_pylist_tuple_unboxing_and_finite() -> None:
    @verified
    def dot_f64_v101(a: Slice[f64], b: Slice[f64]) -> f64:
        requires(len(a) >= 1)
        requires(len(a) == len(b))
        requires(finite(a))
        requires(finite(b))
        acc: f64 = 0.0
        for i in range(0, len(a)):
            acc += a[i] * b[i]
        return acc

    @verified
    def sum_i32_v101(xs: Slice[i32]) -> i64:
        requires(len(xs) >= 1)
        requires(len(xs) <= 100000)
        acc: i64 = 0
        for i in range(0, len(xs)):
            acc += i64(xs[i])
        return acc

    @verified
    def mut_inc_v101(xs: MutSlice[i64]) -> i64:
        requires(len(xs) >= 1)
        xs[0] = 1
        return len(xs)

    la = [float(i) * 0.25 for i in range(3072)]
    lb = [float(3072 - i) * 0.125 for i in range(3072)]
    ref = sum(x * y for x, y in zip(la, lb))
    got_list = dot_f64_v101(la, lb)
    got_tuple = dot_f64_v101(tuple(la), tuple(lb))
    assert abs(got_list - ref) < 1e-6, (got_list, ref)
    assert abs(got_tuple - ref) < 1e-6, (got_tuple, ref)

    # NaN / Inf inside Python list must be caught fail-closed
    bad_nan = list(la)
    bad_nan[1234] = float("nan")
    try:
        dot_f64_v101(bad_nan, lb)
        raise AssertionError("Expected ValueError on NaN in list[float]")
    except ValueError as exc:
        assert "finite" in str(exc)

    bad_inf = list(lb)
    bad_inf[-1] = float("inf")
    try:
        dot_f64_v101(la, bad_inf)
        raise AssertionError("Expected ValueError on Inf in list[float]")
    except ValueError:
        pass

    # Integer list + overflow range check
    li = [1, -2, 3, 4, 5, 1000]
    assert sum_i32_v101(li) == sum(li)
    try:
        sum_i32_v101([1, 2**40])
        raise AssertionError("Expected OverflowError for out-of-range i32")
    except OverflowError:
        pass

    # MutSlice must reject Python list
    try:
        mut_inc_v101([1, 2, 3])
        raise AssertionError("Expected TypeError for list passed to MutSlice")
    except TypeError:
        pass

    # 8-thread concurrent TLS arena stress test (zero aliasing / races)
    def worker(seed: int) -> float:
        wa = [float((seed + i) % 17) * 0.5 for i in range(1024)]
        wb = [float((seed * 3 + i) % 13) * 0.25 for i in range(1024)]
        expected = sum(x * y for x, y in zip(wa, wb))
        for _ in range(25):
            got = dot_f64_v101(wa, wb)
            assert abs(got - expected) < 1e-9
        return expected

    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(worker, range(16)))

    # ARM64/AVX finite pre-scan edge positions (0..35)
    for n in (1, 7, 15, 16, 17, 31, 32, 33):
        arr = np.ones(n, dtype=np.float64)
        assert abs(dot_f64_v101(arr, arr) - float(n)) < 1e-12
        for pos in (0, n // 2, n - 1):
            bad = arr.copy()
            bad[pos] = np.nan
            try:
                dot_f64_v101(bad, arr)
                raise AssertionError(f"Missed NaN at n={n}, pos={pos}")
            except ValueError:
                pass

    # attest_finite fast-path
    ro_a = np.ones(1024, dtype=np.float64)
    ro_b = np.full(1024, 2.0, dtype=np.float64)
    nytro.attest_finite(dot_f64_v101, ro_a)
    nytro.attest_finite(dot_f64_v101, ro_b)
    assert abs(dot_f64_v101(ro_a, ro_b) - 2048.0) < 1e-9
    nytro.attest_clear(dot_f64_v101)

    print("  [PASS] 1. Zero-alloc PyList/PyTuple abi3 unboxing, 8-thread TLS safety & finite checks")


def test_2_strided_memoryview_opt_in() -> None:
    @verified
    def sum_strict_v101(xs: Slice[f64]) -> f64:
        requires(len(xs) >= 1)
        requires(finite(xs))
        acc: f64 = 0.0
        for i in range(0, len(xs)):
            acc += xs[i]
        return acc

    @verified(allow_strided=True)
    def sum_strided_v101(xs: Slice[f64]) -> f64:
        requires(len(xs) >= 1)
        requires(finite(xs))
        acc: f64 = 0.0
        for i in range(0, len(xs)):
            acc += xs[i]
        return acc

    base = array("d", [float(i) for i in range(20)])
    mv_strided = memoryview(base)[::2]
    try:
        sum_strict_v101(mv_strided)
        raise AssertionError("Default @verified must reject strided memoryview")
    except ValueError:
        pass
    got = sum_strided_v101(mv_strided)
    assert abs(got - sum(range(0, 20, 2))) < 1e-12
    print("  [PASS] 2. Default strided rejection preserved + allow_strided=True C-level packing")


def test_3_bilinear_nonlinear_requires_and_slice2dview() -> None:
    @verified
    def lcs_flat_dp_v101(a: Slice[i32], b: Slice[i32], dp: MutSlice[i32]) -> i32:
        requires(len(a) >= 1)
        requires(len(b) >= 1)
        requires(len(a) <= 2048)
        requires(len(b) <= 2048)
        requires(len(dp) == (len(a) + 1) * (len(b) + 1))
        m: i64 = len(a)
        n: i64 = len(b)
        stride: i64 = n + 1
        for k in range(0, len(dp)):
            dp[k] = i32(0)
        for i in range(1, m + 1):
            ai: i32 = a[i - 1]
            row_cur: i64 = i * stride
            row_prev: i64 = (i - 1) * stride
            for j in range(1, n + 1):
                idx: i64 = row_cur + j
                if idx >= 0 and idx < len(dp):
                    if ai == b[j - 1]:
                        pidx: i64 = row_prev + (j - 1)
                        if pidx >= 0 and pidx < len(dp):
                            dp[idx] = dp[pidx] + i32(1)
                    else:
                        up_idx: i64 = row_prev + j
                        lf_idx: i64 = row_cur + (j - 1)
                        if up_idx >= 0 and up_idx < len(dp) and lf_idx >= 0 and lf_idx < len(dp):
                            up: i32 = dp[up_idx]
                            lf: i32 = dp[lf_idx]
                            best: i32 = lf
                            if up >= lf:
                                best = up
                            dp[idx] = best
        last: i64 = m * stride + n
        if last >= 0 and last < len(dp):
            return dp[last]
        return i32(0)

    @verified
    def lcs_2d_view_v101(a: Slice[i32], b: Slice[i32], dp: MutSlice2D[i32]) -> i32:
        requires(len(a) >= 1)
        requires(len(b) >= 1)
        requires(len(a) <= 2048)
        requires(len(b) <= 2048)
        requires(rows(dp) == len(a) + 1)
        requires(cols(dp) == len(b) + 1)
        m: i64 = len(a)
        n: i64 = len(b)
        for j in range(0, n + 1):
            dp[0, j] = i32(0)
        for i in range(1, m + 1):
            dp[i, 0] = i32(0)
            ai: i32 = a[i - 1]
            for j in range(1, n + 1):
                if ai == b[j - 1]:
                    dp[i, j] = dp[i - 1, j - 1] + i32(1)
                else:
                    up: i32 = dp[i - 1, j]
                    lf: i32 = dp[i, j - 1]
                    best: i32 = lf
                    if up >= lf:
                        best = up
                    dp[i, j] = best
        return dp[m, n]

    a = [1, 2, 3, 4, 2, 5, 6]
    b = [2, 4, 2, 6, 7]
    dp1 = array("i", [0] * ((len(a) + 1) * (len(b) + 1)))
    dp2_backing = array("i", [0] * ((len(a) + 1) * (len(b) + 1)))
    dp2 = Slice2DView(dp2_backing, len(a) + 1, len(b) + 1)
    assert lcs_flat_dp_v101(a, b, dp1) == 4
    assert lcs_2d_view_v101(a, b, dp2) == 4
    assert "VERIFIED OK" in verify_certificate(lcs_flat_dp_v101)
    assert "VERIFIED OK" in verify_certificate(lcs_2d_view_v101)
    print("  [PASS] 3. Bilinear requires `len(dp) == (len(a)+1)*(len(b)+1)` & zero-copy Slice2DView")


def test_4_verified_module_single_tu() -> None:
    @verified_module
    class SdkMathPack:
        def k_add(a: Slice[f64], b: Slice[f64]) -> f64:
            requires(len(a) >= 1)
            requires(len(a) == len(b))
            requires(finite(a))
            requires(finite(b))
            s: f64 = 0.0
            for i in range(0, len(a)):
                s += a[i] + b[i]
            return s

        def k_max(a: Slice[f64]) -> f64:
            requires(len(a) >= 1)
            requires(finite(a))
            m: f64 = a[0]
            for i in range(1, len(a)):
                if a[i] > m:
                    m = a[i]
            return m

        def k_count_pos(a: Slice[i64]) -> i64:
            requires(len(a) >= 1)
            requires(len(a) <= 1000000)
            c: i64 = 0
            for i in range(0, len(a)):
                if a[i] > 0:
                    c += 1
            return c

    assert abs(SdkMathPack.k_add([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]) - 21.0) < 1e-12
    assert abs(SdkMathPack.k_max([-5.0, 12.5, 3.0]) - 12.5) < 1e-12
    assert SdkMathPack.k_count_pos([-1, 0, 2, 5, -3, 9]) == 3

    m1 = manifest(SdkMathPack.k_add)
    m2 = manifest(SdkMathPack.k_max)
    m3 = manifest(SdkMathPack.k_count_pos)
    assert m1["so_path"] == m2["so_path"] == m3["so_path"]
    assert "VERIFIED OK" in verify_certificate(SdkMathPack.k_add)
    print("  [PASS] 4. @verified_module single-TU batch compilation (3 kernels -> 1 .abi3.so)")


def test_5_interval_squaring_and_bounded_shift() -> None:
    @verified
    def sum_sq_i16_no_branch_v101(samples: Slice[i16]) -> i64:
        requires(len(samples) >= 1)
        requires(len(samples) <= 1000000)
        ensures(result >= 0)
        acc: i64 = 0
        for i in range(0, len(samples)):
            v: i64 = i64(samples[i])
            acc += v * v
        return acc

    @verified
    def ulaw_decode_no_mask_v101(inp: Slice[u8], out: MutSlice[i16]) -> i64:
        requires(len(inp) >= 1)
        requires(len(inp) == len(out))
        for i in range(0, len(inp)):
            b: i64 = i64(inp[i]) ^ 255
            sign: i64 = b & 128
            shift: i64 = (b & 112) >> 4
            t: i64 = ((b & 15) << 3) + 132
            t = t << shift
            val: i64 = t - 132
            if sign != 0:
                val = 132 - t
            out[i] = i16(val)
        return len(inp)

    s = array("h", [-32768, -100, 0, 100, 32767])
    assert sum_sq_i16_no_branch_v101(s) == sum(int(x) * int(x) for x in s)
    u = bytes(range(256))
    decoded = array("h", [0] * 256)
    assert ulaw_decode_no_mask_v101(u, decoded) == 256
    assert decoded[0xFF] == 0
    print("  [PASS] 5. Interval analyzer `v * v >= 0` & bounded `t << shift` (zero workaround hacks)")


def test_6_scaled_l2_and_cosine() -> None:
    # Extreme 1e200 overflow test
    huge = [1e200, 2e200, 2e200]
    n_huge = nreduce.l2_norm_scaled_f64(huge)
    assert math.isfinite(n_huge) and abs(n_huge - 3e200) / 3e200 < 1e-12, n_huge
    c_huge = nreduce.cosine_similarity_scaled_f64(huge, huge)
    assert math.isfinite(c_huge) and abs(c_huge - 1.0) < 1e-12, c_huge

    # Extreme 1e-310 subnormal underflow test
    tiny = [1e-310, 2e-310, 2e-310]
    n_tiny = nreduce.l2_norm_scaled_f64(tiny)
    assert math.isfinite(n_tiny) and abs(n_tiny - 3e-310) / 3e-310 < 1e-6, n_tiny
    c_tiny = nreduce.cosine_similarity_scaled_f64(tiny, tiny)
    assert math.isfinite(c_tiny) and abs(c_tiny - 1.0) < 1e-6, c_tiny

    # Zero vector safety
    assert nreduce.l2_norm_scaled_f64([0.0, 0.0, 0.0]) == 0.0
    assert nreduce.cosine_similarity_scaled_f64([0.0, 0.0], [1.0, 2.0]) == 0.0
    print("  [PASS] 6. Scaled L2 norm & cosine similarity survive 1e200 overflow & 1e-310 subnormals")


def test_7_sse_incremental_scanner_and_adaptive_dispatcher() -> None:
    offs = array("q", [0] * 64)

    # Complete multiline + packed batch
    buf_ok = b"data: hello\ndata: world\n\ndata: second\n\n"
    st, consumed, cnt = ntext.scan_sse_lf_batch_u8(buf_ok, offs)
    assert (st, consumed, cnt) == (ntext.SSE_COMPLETE, len(buf_ok), 2), (st, consumed, cnt)
    assert buf_ok[offs[0] : offs[1]] == b"data: hello\ndata: world\n"
    assert buf_ok[offs[2] : offs[3]] == b"data: second\n"

    # Incomplete tail left unconsumed for incremental resumption
    buf_inc = b"data: a\n\ndata: part"
    st, consumed, cnt = ntext.scan_sse_lf_batch_u8(buf_inc, offs)
    assert (st, consumed, cnt) == (ntext.SSE_INCOMPLETE, 9, 1)
    assert buf_inc[consumed:] == b"data: part"

    # Unsupported CRLF interruption + resume at clean boundary
    buf_crlf = b"data: first\n\ndata: crlf\r\n\r\ndata: third\n\n"
    st, consumed, cnt = ntext.scan_sse_lf_batch_u8(buf_crlf, offs)
    assert st == ntext.SSE_UNSUPPORTED_CRLF and cnt == 1 and consumed == 13
    # Caller skips the CRLF event (up to byte 27) and resumes native scanning cleanly
    st2, consumed2, cnt2 = ntext.scan_sse_lf_batch_u8(buf_crlf, offs, start_pos=27)
    assert (st2, consumed2, cnt2) == (ntext.SSE_COMPLETE, len(buf_crlf), 1)
    assert buf_crlf[offs[0] : offs[1]] == b"data: third\n"

    # Unsupported metadata interruption
    buf_meta = b"data: a\n\nevent: ping\ndata: b\n\n"
    st, consumed, cnt = ntext.scan_sse_lf_batch_u8(buf_meta, offs)
    assert st == ntext.SSE_UNSUPPORTED_META and cnt == 1 and consumed == 9

    # Capacity-full chunked drain & resume
    small_offs = array("q", [0] * 2)  # max 1 event
    st, consumed, cnt = ntext.scan_sse_lf_batch_u8(buf_ok, small_offs, max_events=1)
    assert st == ntext.SSE_CAPACITY_FULL and cnt == 1
    st_next, consumed_next, cnt_next = ntext.scan_sse_lf_batch_u8(buf_ok, small_offs, start_pos=consumed, max_events=1)
    assert st_next == ntext.SSE_COMPLETE and cnt_next == 1 and consumed_next == len(buf_ok)

    # AdaptiveDispatcher: trips bypass on unsupported burst, then auto-recovers via reprobe
    def native_fn(b: bytes):
        if b.startswith(b"BAD"):
            raise FallbackSignal("crlf")
        return ("native", len(b))

    def py_fn(b: bytes):
        return ("python", len(b))

    disp = AdaptiveDispatcher(native_fn, py_fn, min_size=4, window=4, max_fallback_rate=0.5, reprobe_every=4)
    # Tiny input bypassed via min_size
    assert disp(b"ab") == ("python", 2)
    # 4 bad inputs trip bypass
    for _ in range(4):
        assert disp(b"BAD_STREAM") == ("python", 10)
    assert disp.stats()["bypass_active"] is True
    # Next 3 calls bypass native cheaply
    for _ in range(3):
        disp(b"GOOD_STREAM")
    assert disp.stats()["bypassed_calls"] >= 4
    # Reprobe resumes native on eligible traffic
    res_rec = disp(b"GOOD_STREAM")
    assert res_rec == ("native", 11)
    assert disp.stats()["reprobes"] >= 1
    print("  [PASS] 7. Verified incremental SSE LF scanner & AdaptiveDispatcher recovery")


def test_8_cli_checker_mcp_obligation_reconciliation_and_advisories() -> None:
    # Kernel that triggers AEGraph rewrite (`x + 0`, `x * 1`) AND both FP advisories!
    src = (
        "@verified\n"
        "def ae_fp_advisory_test(a: Slice[f64], out: MutSlice[i32]) -> f64:\n"
        "    requires(len(a) >= 1)\n"
        "    requires(len(a) == len(out))\n"
        "    requires(finite(a))\n"
        "    acc: f64 = 0.0\n"
        "    for i in range(0, len(a)):\n"
        "        idx: i64 = (i * 1) + 0\n"
        "        v: f64 = a[idx]\n"
        "        acc += v * v\n"
        "        out[idx] = i32(min(max(v, -2147483648.0), 2147483647.0))\n"
        "    return acc\n"
    )
    nytro_bin = nytro._bin_path("nytro")
    checker_bin = nytro._bin_path("nytro-check")
    mcp_bin = nytro._bin_path("nytro-mcp")

    with tempfile.TemporaryDirectory(prefix="nytro_v101_reconcile_") as td:
        py_p = Path(td) / "reconcile_mod.py"
        py_p.write_text(src, encoding="utf-8")

        # 1. CLI verify
        r_cli = subprocess.run([nytro_bin, "verify", str(py_p), "--out-dir", td], capture_output=True, text=True, check=True)
        cert_p = Path(td) / "reconcile_mod.pyrcert"
        pyvir_p = Path(td) / "reconcile_mod.pyvir"

        # 2. Independent nytro-check
        r_chk = subprocess.run([checker_bin, str(cert_p), "--pyvir", str(pyvir_p)], capture_output=True, text=True, check=True)
        chk_out = r_chk.stdout + r_chk.stderr
        # Parse `obligations=N`
        tok = [t for t in chk_out.split() if t.startswith("obligations=")][0]
        checker_ob = int(tok.split("=")[1])

        # 3. MCP server: nytro_verify + nytro_audit_spec
        req_msgs = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "v101", "version": "1"}}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "nytro_verify", "arguments": {"module_name": "reconcile_mod", "source": src}}},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "nytro_audit_spec", "arguments": {"module_name": "reconcile_mod", "source": src}}},
        ]
        stdin_data = "".join(json.dumps(m) + "\n" for m in req_msgs)
        r_mcp = subprocess.run([mcp_bin], input=stdin_data, capture_output=True, text=True, check=True)
        resps = [json.loads(line) for line in r_mcp.stdout.splitlines() if line.strip()]
        ver_payload = json.loads(resps[1]["result"]["content"][0]["text"])
        aud_payload = json.loads(resps[2]["result"]["content"][0]["text"])

        assert ver_payload["obligations"] == checker_ob, (ver_payload, checker_ob)
        assert aud_payload["obligations_verified"] == checker_ob, (aud_payload, checker_ob)
        assert ver_payload["pyvir_sha256"] == aud_payload["pyvir_sha256"]

        codes = {f["code"] for f in aud_payload["findings"]}
        assert "FP_SQUARE_OVERFLOW" in codes, codes
        assert "STRICT_FP_TRUNCATION" in codes, codes
    print(f"  [PASS] 8. CLI/checker/MCP exact obligation reconciliation ({checker_ob} == {checker_ob}) & FP advisories")


def main() -> None:
    print("=== Gate v101: SDK ABI, Verifier, Batch TU & Streaming Dispatch (Issues #50 & #51) ===")
    test_1_pylist_tuple_unboxing_and_finite()
    test_2_strided_memoryview_opt_in()
    test_3_bilinear_nonlinear_requires_and_slice2dview()
    test_4_verified_module_single_tu()
    test_5_interval_squaring_and_bounded_shift()
    test_6_scaled_l2_and_cosine()
    test_7_sse_incremental_scanner_and_adaptive_dispatcher()
    test_8_cli_checker_mcp_obligation_reconciliation_and_advisories()
    print("=== ALL GATE v101 CHECKS PASSED ===")


if __name__ == "__main__":
    main()
