"""Pinned-runner overhead benchmark suite (#50, #56, #87).

Measures dispatch, SSE, UTF-8, radix prefix, and cosine numerical-boundary
overhead with CPU pinning where supported (Linux `sched_setaffinity`).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from typing import Any, Callable, Dict

import numpy as np

from nytro import dispatch
from nytro.stdlib import codecs, ml, serving, text


def _pin_cpu() -> bool:
    if hasattr(os, "sched_setaffinity"):
        try:
            os.sched_setaffinity(0, {0})
            return True
        except OSError:
            return False
    return False


def _bench_us(fn: Callable[[], Any], warmup: int = 10, rep: int = 80) -> Dict[str, float]:
    for _ in range(warmup):
        fn()
    ts = np.empty(rep, dtype=np.float64)
    for i in range(rep):
        t0 = time.perf_counter_ns()
        fn()
        ts[i] = (time.perf_counter_ns() - t0) / 1e3
    return {
        "p50_us": round(float(np.median(ts)), 2),
        "p95_us": round(float(np.percentile(ts, 95)), 2),
    }


def run_suite() -> Dict[str, Any]:
    pinned = _pin_cpu()
    rng = np.random.default_rng(20270102)
    results: Dict[str, Any] = {
        "meta": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu_pinned": pinned,
        },
        "benchmarks": {},
    }

    # 1. AdaptiveDispatcher overhead (#50, #56)
    disp = dispatch.AdaptiveDispatcher(native_fn=lambda x: x, fallback_fn=lambda x: x, min_size=0)
    results["benchmarks"]["adaptive_dispatcher_call"] = _bench_us(lambda: disp(1), warmup=20, rep=200)

    # 2. cosine_sim_f32 [-1, 1] boundary check (20,000 parallel pairs, #57/#87)
    excursions = 0
    for _ in range(20000):
        v = rng.standard_normal(64).astype(np.float32)
        c = ml.cosine_sim_f32(v, v)
        if c < -1.0 or c > 1.0:
            excursions += 1
    results["benchmarks"]["cosine_sim_f32_excursions_20k"] = excursions

    # 3. validate_utf8 (256 KB ASCII & mixed multibyte)
    raw_ascii = (b"hello world log line 12345 " * 10000)[:262144]
    raw_mixed = ("hello world नमस्ते " * 12000).encode("utf-8")[:262144]
    while True:
        try:
            raw_mixed.decode("utf-8")
            break
        except UnicodeDecodeError as exc:
            raw_mixed = raw_mixed[: exc.start]
    results["benchmarks"]["validate_utf8_ascii_256kb"] = _bench_us(lambda: codecs.validate_utf8(raw_ascii))
    results["benchmarks"]["validate_utf8_mixed_256kb"] = _bench_us(lambda: codecs.validate_utf8(raw_mixed))

    # 4. SSE_4000 scan (280 KB)
    sse_raw = bytearray(
        "".join(f'data: {{"type":"transcript","seq":{i},"text":"ok"}}\n\n' for i in range(4000)).encode("utf-8")
    )
    offsets = np.empty(16384, dtype=np.int64)
    results["benchmarks"]["scan_sse_lf_batch_4000"] = _bench_us(
        lambda: text.scan_sse_lf_batch_u8(sse_raw, offsets, start_pos=0), warmup=5, rep=60
    )

    # 5. radix_match_prefix_i64 (L=4,096)
    a = rng.integers(0, 50000, size=4096, dtype=np.int64)
    b = a.copy()
    b[3072:] = rng.integers(0, 50000, size=1024, dtype=np.int64)
    results["benchmarks"]["radix_match_prefix_4096"] = _bench_us(lambda: serving.radix_match_prefix_i64(a, b))
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()
    out = run_suite()
    text_json = json.dumps(out, indent=2)
    print(text_json)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            fh.write(text_json + "\n")


if __name__ == "__main__":
    main()
