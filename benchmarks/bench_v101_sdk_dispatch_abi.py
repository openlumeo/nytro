#!/usr/bin/env python3
"""Reproducible Paired A/B Benchmark for Issues #50 & #51 (SDK ABI, Batch TU, Finite Scan & Adaptive SSE Dispatch).

Separates:
  1. PyList/PyTuple direct abi3 unboxing vs Python `array('d'/'i', list)` marshalling (#51 P0).
  2. ARM64/AVX finite(slice) pre-scan vs attested zero-scan (#51 P0).
  3. `@verified_module` single-TU cold compile vs per-kernel `@verified` cold compile (#51 P1).
  4. SSE LF multiline/packed batch scan (`text.scan_sse_lf_batch_u8`) vs stock Python SSE decoder
     AND `AdaptiveDispatcher` overhead on 100% incompatible CRLF/meta fallback streams (#50 P0/P1).
"""

from __future__ import annotations

from array import array
import json
import os
from pathlib import Path
import platform
import statistics
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import nytro  # noqa: E402
from nytro import AdaptiveDispatcher, FallbackSignal, Slice, f64, finite, i32, i64, requires, sqrt, verified, verified_module  # noqa: E402
from nytro.stdlib import reduce as nreduce, text as ntext  # noqa: E402


def bench_ab(name: str, base_fn, new_fn, rounds: int = 30, inner: int = 5):
    for _ in range(3):
        base_fn()
        new_fn()
    tb, tn = [], []
    for r in range(rounds):
        if r % 2 == 0:
            t0 = time.perf_counter_ns()
            for _ in range(inner):
                base_fn()
            tb.append((time.perf_counter_ns() - t0) / 1e3 / inner)
            t0 = time.perf_counter_ns()
            for _ in range(inner):
                new_fn()
            tn.append((time.perf_counter_ns() - t0) / 1e3 / inner)
        else:
            t0 = time.perf_counter_ns()
            for _ in range(inner):
                new_fn()
            tn.append((time.perf_counter_ns() - t0) / 1e3 / inner)
            t0 = time.perf_counter_ns()
            for _ in range(inner):
                base_fn()
            tb.append((time.perf_counter_ns() - t0) / 1e3 / inner)
    pb, pn = statistics.median(tb), statistics.median(tn)
    sp = pb / pn
    print(f"{name:56s} | base={pb:9.2f} us | new={pn:8.2f} us | x={sp:6.2f}x")
    return {"name": name, "base_p50_us": round(pb, 2), "new_p50_us": round(pn, 2), "speedup": round(sp, 2)}


def _stock_sse_decode(buf: bytes):
    events = []
    cur = []
    for raw in buf.splitlines():
        if not raw:
            if cur:
                events.append(b"\n".join(cur))
                cur = []
        elif raw.startswith(b"data:"):
            cur.append(raw[5:].lstrip(b" "))
    if cur:
        events.append(b"\n".join(cur))
    return events


def main() -> None:
    results = []

    # 1. #51 P0: 3,072-dim list[float] cosine similarity (array('d') marshal vs direct abi3 PyList unbox)
    rng = np.random.default_rng(42)
    la = rng.standard_normal(3072).tolist()
    lb = rng.standard_normal(3072).tolist()

    @verified
    def cos_raw_f64(a: Slice[f64], b: Slice[f64]) -> f64:
        requires(len(a) >= 1)
        requires(len(a) == len(b))
        requires(finite(a))
        requires(finite(b))
        dot: f64 = 0.0
        na: f64 = 0.0
        nb: f64 = 0.0
        for i in range(0, len(a)):
            va: f64 = a[i]
            vb: f64 = b[i]
            dot += va * vb
            na += va * va
            nb += vb * vb
        if na > 0.0 and nb > 0.0:
            return dot / (sqrt(na) * sqrt(nb))
        return 0.0

    def py_cos(a, b):
        dot = sum(x * y for x, y in zip(a, b))
        na = sum(x * x for x in a)
        nb = sum(y * y for y in b)
        return dot / ((na**0.5) * (nb**0.5))

    results.append(bench_ab("3072-d list[float] cosine: array('d') -> direct abi3", lambda: cos_raw_f64(array("d", la), array("d", lb)), lambda: cos_raw_f64(la, lb), inner=20))
    results.append(bench_ab("3072-d list[float] cosine: pure Python -> direct abi3", lambda: py_cos(la, lb), lambda: cos_raw_f64(la, lb), inner=10))
    results.append(bench_ab("3072-d list[float] scaled cosine: pure Py -> stdlib", lambda: py_cos(la, lb), lambda: nreduce.cosine_similarity_scaled_f64(la, lb), inner=10))

    # 2. #51 P0: 10,000 list[int] contextual precision (array('i') marshal vs direct abi3 PyList unbox)
    verdicts = [1 if (i % 3 == 0) else 0 for i in range(10_000)]

    @verified
    def ctx_prec_i32(v: Slice[i32]) -> f64:
        requires(len(v) >= 1)
        requires(len(v) <= 1000000)
        hits: i64 = 0
        acc: f64 = 0.0
        for i in range(0, len(v)):
            if v[i] != i32(0):
                hits += 1
                acc += f64(hits) / f64(i + 1)
        hf: f64 = f64(hits)
        if hf > 0.0:
            return acc / hf
        return 0.0

    def py_ctx_prec(v):
        hits = 0
        acc = 0.0
        for i, x in enumerate(v):
            if x:
                hits += 1
                acc += hits / (i + 1)
        return acc / hits if hits else 0.0

    results.append(bench_ab("10k list[int] ctx_prec: array('i') -> direct abi3", lambda: ctx_prec_i32(array("i", verdicts)), lambda: ctx_prec_i32(verdicts), inner=10))
    results.append(bench_ab("10k list[int] ctx_prec: pure Python -> direct abi3", lambda: py_ctx_prec(verdicts), lambda: ctx_prec_i32(verdicts), inner=10))

    # 3. #51 P1: Cold-start compile time: 6 separate @verified vs 1 @verified_module (fresh temp dirs)
    with tempfile.TemporaryDirectory(prefix="nytro_bench_sep_") as d_sep, tempfile.TemporaryDirectory(prefix="nytro_bench_mod_") as d_mod:
        def f1(a: Slice[f64]) -> f64:
            requires(len(a) >= 1)
            requires(finite(a))
            return a[0] + 1.0

        def f2(a: Slice[f64]) -> f64:
            requires(len(a) >= 1)
            requires(finite(a))
            return a[0] + 2.0

        def f3(a: Slice[f64]) -> f64:
            requires(len(a) >= 1)
            requires(finite(a))
            return a[0] + 3.0

        def f4(a: Slice[f64]) -> f64:
            requires(len(a) >= 1)
            requires(finite(a))
            return a[0] + 4.0

        def f5(a: Slice[f64]) -> f64:
            requires(len(a) >= 1)
            requires(finite(a))
            return a[0] + 5.0

        def f6(a: Slice[f64]) -> f64:
            requires(len(a) >= 1)
            requires(finite(a))
            return a[0] + 6.0

        t0 = time.perf_counter()
        for fn in (f1, f2, f3, f4, f5, f6):
            verified(fn, cache_dir=d_sep, audit=False)
        dt_sep = (time.perf_counter() - t0) * 1e3

        t0 = time.perf_counter()
        verified_module(f1, f2, f3, f4, f5, f6, cache_dir=d_mod)
        dt_mod = (time.perf_counter() - t0) * 1e3
        print(f"{'Cold compile 6 kernels: 6x @verified -> 1x @verified_mod':56s} | base={dt_sep:7.1f} ms | new={dt_mod:6.1f} ms | x={dt_sep/dt_mod:6.2f}x")
        results.append({"name": "Cold compile 6 kernels (6x @verified vs 1x @verified_module)", "base_ms": round(dt_sep, 1), "new_ms": round(dt_mod, 1), "speedup": round(dt_sep / dt_mod, 2)})

    # 4. #50 P0/P1: SSE multiline/packed scan & AdaptiveDispatcher fallback-heavy overhead
    multiline_batch = (b"data: chunk_alpha_0123456789\ndata: chunk_beta_0123456789\ndata: chunk_gamma_0123456789\n\n") * 16
    crlf_stream = (b"data: crlf_event_payload_0123456789\r\n\r\n") * 8
    offs = array("q", [0] * 128)
    scanner = ntext.get_scan_sse_lf_batch_u8()

    def native_sse(buf: bytes):
        st, consumed, cnt = scanner(buf, 0, offs, 64)
        if st != ntext.SSE_COMPLETE:
            raise FallbackSignal("unsupported")
        return cnt

    disp_ok = AdaptiveDispatcher(native_sse, _stock_sse_decode, min_size=32, window=8, max_fallback_rate=0.5, reprobe_every=64)
    results.append(bench_ab("SSE multiline 16-event batch: stock Py -> Nytro scanner", lambda: _stock_sse_decode(multiline_batch), lambda: disp_ok(multiline_batch), inner=20))

    disp_fb = AdaptiveDispatcher(native_sse, _stock_sse_decode, min_size=32, window=8, max_fallback_rate=0.5, reprobe_every=64)
    # Warm up fallback circuit breaker on CRLF stream
    for _ in range(16):
        disp_fb(crlf_stream)
    results.append(bench_ab("SSE 100% CRLF fallback stream: stock Py -> AdaptiveDisp", lambda: _stock_sse_decode(crlf_stream), lambda: disp_fb(crlf_stream), inner=20))

    receipt = {
        "hardware": platform.platform(),
        "python": platform.python_version(),
        "results": results,
    }
    out_p = ROOT / "benchmarks" / "baselines" / "sdk_v101_abi_verifier_dispatch_receipt.json"
    out_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"Saved receipt: {out_p}")


if __name__ == "__main__":
    main()
