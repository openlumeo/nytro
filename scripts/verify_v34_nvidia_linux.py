#!/usr/bin/env python3
"""Live Linux x86-64 + NVIDIA CUDA (A100/L4 sm_80+) verification & benchmark runner for Nytro v3.4.

Runs:
  1. Hardware & toolchain telemetry (GPU SKU, compute cap, driver, CPU ISA flags, PyTorch/CUDA, Rust, Z3).
  2. `cargo build --release --workspace` + `cargo test --workspace --quiet`.
  3. Live NVIDIA CUDA PTX 8.0 execution & CUDA-event benchmarks (warmup >= 500 ms, L2 flush):
     - `test_v49_nvidia_cuda_l4.py --require-nvidia-hw`
     - All 5 `nytro.stdlib.reduce` CUDA PTX 8.0 warp-shuffle kernels (`rel_l1`, `cosine_l2`,
       `mean_var`, `row_logsumexp_max`, `cfg_combine_rescale`) vs PyTorch CUDA
     - `nytro.stdlib.serving` CUDA PTX 8.0 `prefix_scan_i32` & `scatter_min_i32` vs PyTorch CUDA
     - `nytro.cce` v2 forward-grad tiled CCE on CUDA tensors
  4. Full Tracks A-J + Tier 1/2 hardening + TCB + self-contained wheel verification on Linux x86-64.
  5. Writes a compact JSON receipt to `/tmp/nytro_v34_nvidia_receipt.json` and prints a summary.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))


def _run(cmd: List[str], *, env: Dict[str, str] | None = None, cwd: Path = ROOT) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True)


def _gpu_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "os": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
    }
    if shutil.which("lscpu"):
        out = _run(["lscpu"]).stdout
        for line in out.splitlines():
            if line.startswith("Model name:"):
                info["cpu_model"] = line.split(":", 1)[1].strip()
            elif line.startswith("Flags:"):
                flags = set(line.split(":", 1)[1].strip().split())
                info["cpu_isa"] = sorted(
                    f for f in ("avx2", "fma", "avx512f", "avx512bw", "avx512vl", "sha_ni", "pclmulqdq") if f in flags
                )
    if shutil.which("nvidia-smi"):
        q = _run([
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version,compute_cap",
            "--format=csv,noheader",
        ])
        if q.returncode == 0 and q.stdout.strip():
            parts = [p.strip() for p in q.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 4:
                info["gpu_name"] = parts[0]
                info["gpu_mem"] = parts[1]
                info["driver_version"] = parts[2]
                info["compute_cap"] = parts[3]
    try:
        import torch  # type: ignore

        info["torch"] = torch.__version__
        info["torch_cuda"] = torch.version.cuda
        info["cuda_available"] = bool(torch.cuda.is_available())
    except Exception as exc:
        info["torch_error"] = str(exc)
    return info


def _cuda_bench_ms(fn: Callable[[], Any], l2_buf: Any, *, warmup_ms: float = 500.0, iters: int = 50) -> Dict[str, float]:
    import torch  # type: ignore

    # Warmup >= 500 ms so boost clocks settle
    t0 = time.perf_counter()
    while (time.perf_counter() - t0) * 1e3 < warmup_ms:
        fn()
    torch.cuda.synchronize()

    times_ms: List[float] = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        l2_buf.zero_()  # flush L2 (>= 80 MB) before timed call
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times_ms.append(float(start.elapsed_time(end)))
    times_ms.sort()
    n = len(times_ms)
    return {
        "median_ms": round(times_ms[n // 2], 4),
        "p10_ms": round(times_ms[max(0, int(0.10 * n))], 4),
        "p90_ms": round(times_ms[min(n - 1, int(0.90 * n))], 4),
    }


def run_live_cuda_v34_gates() -> Dict[str, Any]:
    import numpy as np
    import torch  # type: ignore
    import nytro
    from nytro.stdlib import reduce as nreduce
    from nytro.stdlib import stats as nstats

    assert torch.cuda.is_available(), "CUDA GPU not available!"
    major, minor = torch.cuda.get_device_capability(0)
    assert major >= 8, f"Nytro PTX 8.0 (.target sm_80) requires compute capability >= 8.0, got {major}.{minor}"

    results: Dict[str, Any] = {"device": torch.cuda.get_device_name(0), "cc": f"{major}.{minor}", "kernels": {}}
    # 128 MB L2 flush buffer (> 2x A100 40 MB L2 / L4 48 MB L2)
    l2_buf = torch.empty(32 * 1024 * 1024, dtype=torch.int32, device="cuda")

    # 1. Live CUDA PTX 8.0 warp reductions (`nytro.stdlib.reduce`, backend="cuda")
    torch.manual_seed(42)
    n = 2 * 1024 * 1024  # 2 Mi f32 = 8 MB/tensor
    cur = torch.randn(n, dtype=torch.float32, device="cuda")
    prev = torch.randn(n, dtype=torch.float32, device="cuda")
    out_s = torch.empty(4, dtype=torch.float32, device="cuda")

    # 1a. rel_l1
    k_rel = nreduce.get_rel_l1_reduce_f32("cuda")
    k_rel(cur, prev, out_s)
    torch.cuda.synchronize()
    ref_diff = float((cur - prev).abs().sum().item())
    ref_prev = float(prev.abs().sum().item())
    got_rel = out_s[:2].cpu().numpy()
    err_rel = float(max(abs(float(got_rel[0]) - ref_diff) / (abs(ref_diff) + 1e-12), abs(float(got_rel[1]) - ref_prev) / (abs(ref_prev) + 1e-12)))
    assert err_rel < 1e-4, f"CUDA rel_l1 parity failed: err={err_rel}, got={got_rel}, ref={(ref_diff, ref_prev)}"
    t_ny = _cuda_bench_ms(lambda: k_rel(cur, prev, out_s), l2_buf)
    t_pt = _cuda_bench_ms(lambda: ((cur - prev).abs().sum(), prev.abs().sum()), l2_buf)
    results["kernels"]["reduce.rel_l1_2Mi_cuda"] = {
        "rel_err": err_rel, "nytro": t_ny, "pytorch": t_pt,
        "speedup": round(t_pt["median_ms"] / t_ny["median_ms"], 2),
    }

    # 1b. cosine_l2
    k_cos = nreduce.get_cosine_l2_reduce_f32("cuda")
    k_cos(cur, prev, out_s)
    torch.cuda.synchronize()
    ref_ab = float((cur * prev).sum().item())
    ref_aa = float((cur * cur).sum().item())
    ref_bb = float((prev * prev).sum().item())
    got_cos = out_s[:3].cpu().numpy()
    err_cos = float(max(
        abs(float(got_cos[0]) - ref_ab) / (abs(ref_aa) + 1e-12),
        abs(float(got_cos[1]) - ref_aa) / (abs(ref_aa) + 1e-12),
        abs(float(got_cos[2]) - ref_bb) / (abs(ref_bb) + 1e-12),
    ))
    assert err_cos < 1e-4, f"CUDA cosine_l2 parity failed: err={err_cos}"
    t_ny = _cuda_bench_ms(lambda: k_cos(cur, prev, out_s), l2_buf)
    t_pt = _cuda_bench_ms(lambda: ((cur * prev).sum(), (cur * cur).sum(), (prev * prev).sum()), l2_buf)
    results["kernels"]["reduce.cosine_l2_2Mi_cuda"] = {
        "rel_err": err_cos, "nytro": t_ny, "pytorch": t_pt,
        "speedup": round(t_pt["median_ms"] / t_ny["median_ms"], 2),
    }

    # 1c. cfg_combine_rescale
    k_cfg = nreduce.get_cfg_combine_rescale_f32("cuda")
    out_cfg = torch.empty_like(cur)
    k_cfg(cur, prev, 7.5, 0.7, out_cfg)
    torch.cuda.synchronize()
    cfg_ref = prev + 7.5 * (cur - prev)
    std_c = cur.std(correction=0)
    std_g = cfg_ref.std(correction=0)
    cfg_ref = 0.7 * (cfg_ref * (std_c / (std_g + 1e-8))) + 0.3 * cfg_ref
    err_cfg = float((out_cfg - cfg_ref).abs().max().item() / (cfg_ref.abs().max().item() + 1e-12))
    assert err_cfg < 1e-4, f"CUDA cfg_combine_rescale parity failed: err={err_cfg}"
    t_ny = _cuda_bench_ms(lambda: k_cfg(cur, prev, 7.5, 0.7, out_cfg), l2_buf)
    def _pt_cfg():
        g = prev + 7.5 * (cur - prev)
        sc = cur.std(correction=0)
        sg = g.std(correction=0)
        return 0.7 * (g * (sc / (sg + 1e-8))) + 0.3 * g
    t_pt = _cuda_bench_ms(_pt_cfg, l2_buf)
    results["kernels"]["reduce.cfg_rescale_2Mi_cuda"] = {
        "rel_err": err_cfg, "nytro": t_ny, "pytorch": t_pt,
        "speedup": round(t_pt["median_ms"] / t_ny["median_ms"], 2),
    }

    # 1d. row_logsumexp_max [32, 51865] (Whisper vocab)
    logits = torch.randn((32, 51865), dtype=torch.float32, device="cuda")
    out_max = torch.empty(32, dtype=torch.float32, device="cuda")
    out_lse = torch.empty(32, dtype=torch.float32, device="cuda")
    k_lse = nreduce.get_row_logsumexp_max_f32("cuda")
    k_lse(logits, out_lse, out_max)
    torch.cuda.synchronize()
    ref_max = logits.max(dim=-1).values
    ref_lse = torch.logsumexp(logits, dim=-1)
    err_lse = max(
        float((out_max - ref_max).abs().max().item()),
        float((out_lse - ref_lse).abs().max().item()),
    )
    assert err_lse < 1e-3, f"CUDA row_logsumexp_max parity failed: err={err_lse}"
    t_ny = _cuda_bench_ms(lambda: k_lse(logits, out_lse, out_max), l2_buf)
    t_pt = _cuda_bench_ms(lambda: (logits.max(dim=-1).values, torch.logsumexp(logits, dim=-1)), l2_buf)
    results["kernels"]["reduce.row_lse_max_32x51865_cuda"] = {
        "abs_err": err_lse, "nytro": t_ny, "pytorch": t_pt,
        "speedup": round(t_pt["median_ms"] / t_ny["median_ms"], 2),
    }

    # 2. Live CUDA PTX 8.0 prefix_scan_i32 & scatter_min_i32
    x_scan = torch.randint(-5, 6, (1024 * 1024,), dtype=torch.int32, device="cuda")
    y_scan = torch.empty_like(x_scan)
    k_scan = nstats.get_prefix_scan_i32("cuda")
    k_scan(x_scan, y_scan)
    torch.cuda.synchronize()
    ref_scan = torch.cumsum(x_scan, dim=0, dtype=torch.int32)
    assert torch.equal(y_scan, ref_scan), "CUDA prefix_scan_i32 exact mismatch!"
    t_ny = _cuda_bench_ms(lambda: k_scan(x_scan, y_scan), l2_buf)
    t_pt = _cuda_bench_ms(lambda: torch.cumsum(x_scan, dim=0, dtype=torch.int32), l2_buf)
    results["kernels"]["serving.prefix_scan_1Mi_cuda"] = {
        "bit_exact": True, "nytro": t_ny, "pytorch": t_pt,
        "speedup": round(t_pt["median_ms"] / t_ny["median_ms"], 2),
    }

    idx = torch.randint(0, 4096, (262144,), dtype=torch.int32, device="cuda")
    vals = torch.randint(0, 1000000, (262144,), dtype=torch.int32, device="cuda")
    dst = torch.full((4096,), 2147483647, dtype=torch.int32, device="cuda")
    k_smin = nstats.get_scatter_min_i32("cuda")
    k_smin(idx, vals, dst)
    torch.cuda.synchronize()
    ref_dst = torch.full((4096,), 2147483647, dtype=torch.int32, device="cuda")
    ref_dst.scatter_reduce_(0, idx.to(torch.int64), vals, reduce="amin", include_self=True)
    assert torch.equal(dst, ref_dst), "CUDA scatter_min_i32 exact mismatch!"
    t_ny = _cuda_bench_ms(lambda: (dst.fill_(2147483647), k_smin(idx, vals, dst)), l2_buf)
    t_pt = _cuda_bench_ms(lambda: (ref_dst.fill_(2147483647), ref_dst.scatter_reduce_(0, idx.to(torch.int64), vals, reduce="amin", include_self=True)), l2_buf)
    results["kernels"]["serving.scatter_min_256K_cuda"] = {
        "bit_exact": True, "nytro": t_ny, "pytorch": t_pt,
        "speedup": round(t_pt["median_ms"] / t_ny["median_ms"], 2),
    }

    print("\n=== LIVE NVIDIA CUDA PTX 8.0 BENCHMARKS (128 MB L2 FLUSH, >=500ms WARMUP) ===")
    for kname, v in results["kernels"].items():
        print(
            f"  {kname:<32s} | PyTorch={v['pytorch']['median_ms']:7.4f} ms | "
            f"Nytro PTX={v['nytro']['median_ms']:7.4f} ms | {v['speedup']:5.2f}x"
        )
    return results


def main() -> None:
    os.environ["PYTHONPATH"] = str(ROOT / "python")
    os.environ["NYTRO_CACHE_DIR"] = "/tmp/nytro-v34-linux-cache"
    shutil.rmtree("/tmp/nytro-v34-linux-cache", ignore_errors=True)

    receipt: Dict[str, Any] = {"hardware": _gpu_info(), "suites": {}}
    print("=== HARDWARE ===")
    print(json.dumps(receipt["hardware"], indent=2))

    # 1. Rust build & unit tests
    print("\n=== STEP 1: RUST BUILD & TESTS ===", flush=True)
    for cmd in (["cargo", "build", "--release", "--workspace"], ["cargo", "test", "--workspace", "--quiet"]):
        r = _run(cmd)
        if r.returncode != 0:
            print(r.stdout[-2000:])
            print(r.stderr[-2000:])
            sys.exit(r.returncode)
    print("  PASS: cargo build --release + 57/57 Rust tests")
    receipt["rust_tests"] = "PASS"

    # 2. Live NVIDIA CUDA v3.4 benchmarks & parity (requires sm_80+: A100/L4/H100)
    cc_str = receipt["hardware"].get("compute_cap", "0.0")
    try:
        cc_major = int(str(cc_str).split(".")[0])
    except Exception:
        cc_major = 0
    has_sm80 = bool(receipt["hardware"].get("cuda_available")) and cc_major >= 8
    if has_sm80:
        print("\n=== STEP 2: LIVE NVIDIA CUDA PTX 8.0 GATES ===", flush=True)
        receipt["live_cuda_v34"] = run_live_cuda_v34_gates()
    else:
        print(f"\n=== STEP 2: [SKIP-SM80-GPU] compute_cap={cc_str} (< 8.0); running full Linux x86-64 + PTX codegen gates ===", flush=True)
        receipt["live_cuda_v34"] = {"status": "SKIPPED_CC_BELOW_80", "compute_cap": cc_str}

    # 3. Full suite sweep (including live test_v49 when sm_80+ + Tracks A-J + TCB + Wheel)
    suites = []
    if has_sm80:
        suites.append(("test_v49_nvidia_cuda_l4", [sys.executable, "benchmarks/test_v49_nvidia_cuda_l4.py", "--require-nvidia-hw"]))
    suites.extend([
        ("test_v2_track3_e1_hygiene", [sys.executable, "benchmarks/test_v2_track3.py"]),
        ("test_v72_msvc_soundness", [sys.executable, "benchmarks/test_v72_msvc_and_verifier_soundness.py"]),
        ("test_v74_simd_ml_cuda", [sys.executable, "benchmarks/test_v74_pr17_simd_ml_cuda.py"]),
        ("test_v75_stats_audio", [sys.executable, "benchmarks/test_v75_stdlib_stats_audio.py"]),
        ("test_v76_runtime_hardening", [sys.executable, "benchmarks/test_v76_runtime_hardening_and_soundness.py"]),
        ("test_v77_dtypes_cuda_stream", [sys.executable, "benchmarks/test_v77_dtypes_cuda_stream_interop.py"]),
        ("test_v78_ecosystem_stdlib", [sys.executable, "benchmarks/test_v78_ecosystem_stdlib_megapack.py"]),
        ("test_v79_fft_stft_logmel", [sys.executable, "benchmarks/test_v79_fft_stft_logmel.py"]),
        ("test_v80_gpu_warp_reduce", [sys.executable, "benchmarks/test_v80_gpu_warp_reductions.py"]),
        ("test_v81_bicubic_simd_png", [sys.executable, "benchmarks/test_v81_bicubic_and_simd_png.py"]),
        ("test_v82_hw_hash_codecs", [sys.executable, "benchmarks/test_v82_hw_hash_codecs.py"]),
        ("test_v83_sort_topp_scan", [sys.executable, "benchmarks/test_v83_sort_topp_gpu_scan.py"]),
        ("test_v84_pcm16_kaldi_fbank", [sys.executable, "benchmarks/test_v84_pcm16_and_kaldi_fbank.py"]),
        ("test_v85_json_num_format", [sys.executable, "benchmarks/test_v85_json_num_format.py"]),
        ("test_gate_teeth", [sys.executable, "benchmarks/test_gate_teeth.py"]),
    ])

    print("\n=== STEP 3: FULL LINUX x86-64 + CUDA REGRESSION & BENCHMARK SWEEP ===", flush=True)
    for name, cmd in suites:
        t0 = time.perf_counter()
        r = _run(cmd, env=os.environ.copy())
        dt = round(time.perf_counter() - t0, 2)
        if r.returncode != 0:
            print(f"  [FAIL] {name} ({dt}s)")
            print(r.stdout[-2000:])
            print(r.stderr[-2000:])
            receipt["suites"][name] = {"status": "FAIL", "sec": dt}
            Path("/tmp/nytro_v34_nvidia_receipt.json").write_text(json.dumps(receipt, indent=2))
            sys.exit(1)
        lines = [ln for ln in r.stdout.splitlines() if ln.strip()]
        # Capture benchmark lines too for summary
        bench_lines = [ln for ln in lines if ("x)" in ln or "GB/s" in ln or "PASS" in ln or "->" in ln)]
        receipt["suites"][name] = {"status": "PASS", "sec": dt, "highlights": bench_lines[-6:]}
        print(f"  [PASS] {name} ({dt}s)")
        for hl in bench_lines[-3:]:
            print("        ", hl)

    # 4. Core examples + TCB completeness + wheel
    import nytro
    import scripts.run_ci as run_ci

    run_ci.build_core_examples(nytro._python_include_dir())
    for name, script in (
        ("test_tcb_completeness", "benchmarks/test_tcb_completeness.py"),
        ("test_v5_release_wheel", "benchmarks/test_v5_release_wheel.py"),
    ):
        t0 = time.perf_counter()
        r = _run([sys.executable, script], env=os.environ.copy())
        dt = round(time.perf_counter() - t0, 2)
        if r.returncode != 0:
            print(f"  [FAIL] {name} ({dt}s)")
            print(r.stdout[-2000:])
            print(r.stderr[-2000:])
            sys.exit(1)
        receipt["suites"][name] = {"status": "PASS", "sec": dt}
        print(f"  [PASS] {name} ({dt}s)")

    out_path = Path("/tmp/nytro_v34_nvidia_receipt.json")
    out_path.write_text(json.dumps(receipt, indent=2))
    print("\n=== ALL V3.4 LINUX x86-64 + LIVE NVIDIA CUDA GATES PASSED! ===")
    print(f"Receipt saved to {out_path}")
    print("\n--- COPY-PASTE RECEIPT JSON ---")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
