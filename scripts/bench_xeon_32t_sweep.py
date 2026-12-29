#!/usr/bin/env python3
"""Reproducible 1T..32T Thread-Scaling & vLLM-Omni Host-Kernel Sweep.

Run on Intel Xeon (e.g., 6448H 32c AVX-512F) or Apple Silicon to verify thread
scaling after the PR #34 `nytro_runtime.c` pool upgrade and v94 SIMD bilinear +
zero-Numba ngram_lookup + kv_slot_gather additions.

Usage:
    python3 scripts/bench_xeon_32t_sweep.py
    python3 scripts/bench_xeon_32t_sweep.py --threads 1,4,8,16,32
"""

from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run_worker(nt: int, rounds: int) -> None:
    import numpy as np

    sys.path.insert(0, str(ROOT / "python"))
    from nytro.stdlib import audio, ml, reduce, serving, vision

    try:
        import torch

        torch.set_num_threads(nt)
        has_torch = True
    except ImportError:
        has_torch = False

    rng = np.random.default_rng(7)
    a262 = rng.standard_normal(262144).astype(np.float32)
    b262 = rng.standard_normal(262144).astype(np.float32)
    a1m = rng.standard_normal(1048576).astype(np.float32)
    o1m = np.empty_like(a1m)
    img512 = rng.integers(0, 256, size=(512, 512, 3), dtype=np.uint8)
    rgba1k = rng.integers(0, 256, size=(1024, 1024, 4), dtype=np.uint8)
    out_rgba = np.empty((196, 768), dtype=np.float32)
    av_v = np.zeros(65536, dtype=np.uint8)
    av_v[:30000] = 1
    av_a = np.zeros(65536, dtype=np.uint8)
    av_a[30000:] = 1
    toks = rng.integers(0, 16, size=4096, dtype=np.int32)
    pcm = rng.integers(-32768, 32768, size=480000, dtype=np.int16).tobytes()
    out_pcm = np.empty(480000, dtype=np.float32)

    # Warmup
    reduce.rel_l1_stats_f32(a262, b262)
    reduce.cosine_l2_stats_f32(a262, b262)
    reduce.mean_var_f32(a262)
    ml.gelu_f32(a1m, out=o1m)
    ml.bilinear_resize_rgb_u8(img512, 224, 224)
    vision.rgba_composite_bilinear_patchify_norm_u8(rgba1k, 224, 224, 16, out=out_rgba)
    serving.check_interleaved_av_u8(av_v, av_a)
    serving.ngram_lookup(toks, 2, 5, 8192, 5)
    audio.pcm16_trim_preemphasis_rms_clamp_f32(pcm, out=out_pcm)

    def med_us(fn) -> float:
        ts = []
        for _ in range(rounds):
            t0 = time.perf_counter()
            fn()
            ts.append((time.perf_counter() - t0) * 1e6)
        ts.sort()
        return ts[rounds // 2]

    rows = [
        ("rel_l1_stats_f32 (262K)", med_us(lambda: reduce.rel_l1_stats_f32(a262, b262))),
        ("cosine_l2_stats_f32 (262K)", med_us(lambda: reduce.cosine_l2_stats_f32(a262, b262))),
        ("mean_var_f32 (262K)", med_us(lambda: reduce.mean_var_f32(a262))),
        ("ml.gelu_f32 (1M, out=)", med_us(lambda: ml.gelu_f32(a1m, out=o1m))),
        ("ml.bilinear_resize_rgb_u8 (512->224)", med_us(lambda: ml.bilinear_resize_rgb_u8(img512, 224, 224))),
        ("vision.rgba_comp_bilin_patch (1K->224)", med_us(lambda: vision.rgba_composite_bilinear_patchify_norm_u8(rgba1k, 224, 224, 16, out=out_rgba))),
        ("serving.check_interleaved_av_u8 (65K)", med_us(lambda: serving.check_interleaved_av_u8(av_v, av_a))),
        ("serving.ngram_lookup (4K i32)", med_us(lambda: serving.ngram_lookup(toks, 2, 5, 8192, 5))),
        ("audio.pcm16_trim_preemph_rms (10s 48k)", med_us(lambda: audio.pcm16_trim_preemphasis_rms_clamp_f32(pcm, out=out_pcm))),
    ]
    pt_info = ""
    if has_torch:
        ta1m = torch.from_numpy(a1m)
        timg = torch.from_numpy(img512).permute(2, 0, 1).unsqueeze(0).float()
        torch.nn.functional.gelu(ta1m, approximate="tanh")
        torch.nn.functional.interpolate(timg, size=(224, 224), mode="bilinear", align_corners=False)
        pt_gelu = med_us(lambda: torch.nn.functional.gelu(ta1m, approximate="tanh"))
        pt_bilin = med_us(lambda: torch.nn.functional.interpolate(timg, size=(224, 224), mode="bilinear", align_corners=False))
        pt_info = f"  | PyTorch {nt}T: gelu(1M)={pt_gelu:.1f} us, bilin(512->224)={pt_bilin:.1f} us"

    print(f"\n=== NYTRO_NUM_THREADS={nt} ({platform.machine()} / {os.cpu_count()} logical CPUs){pt_info} ===")
    for name, us in rows:
        print(f"  {name:<42} {us:8.2f} us")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--threads", default="1,4,8,16,32")
    p.add_argument("--rounds", type=int, default=30)
    p.add_argument("--worker", type=int, default=0)
    args = p.parse_args()
    if args.worker > 0:
        _run_worker(args.worker, args.rounds)
        return
    max_cpus = os.cpu_count() or 1
    for tok in args.threads.split(","):
        nt = int(tok.strip())
        if nt > max_cpus:
            continue
        env = os.environ.copy()
        env["NYTRO_NUM_THREADS"] = str(nt)
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--worker", str(nt), "--rounds", str(args.rounds)],
            env=env,
            check=True,
        )


if __name__ == "__main__":
    main()
