#!/usr/bin/env python3
"""Live NVIDIA check: Programmatic Dependent Launch, stack use, output bits and bandwidth on a real GPU.

    python benchmarks/verify_hopper_pdl_live.py --out receipt      # writes receipt.json and receipt.csv

On `sm_90+` (H100, H200, B200) PDL must be active. On older devices (A100, L4, L40S) the run checks that
launches fall back to `cuLaunchKernel`; everything else is the same. Needs PyTorch with CUDA.

Without a GPU the script says so and exits 0, or 1 with `--require-gpu`. `--dry-run` runs the same code on
small CPU tensors with the `c` backend, to test the script itself.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

os.environ.setdefault("NYTRO_CUDA_PDL", "1")  # read when a kernel's module is loaded

HERE = Path(__file__).resolve().parent
for _p in (str(HERE), str(HERE.parent / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import nytro  # noqa: E402
from nytro import MutSlice, Slice, f32, i64, prange, requires, testing, verified  # noqa: E402
from nytro.stdlib import gpu_ops, mxfp, reduce  # noqa: E402

# Goals for the A100 (1,555 GB/s). Reported, never enforced: clocks and neighbours vary.
A100_GOALS = {"dequant_mxfp8_f32": ("gbps", 1100.0), "dequant_mxfp4_f32": ("gbps", 1100.0), "tp_fixed_order_sum_rmsnorm_f32": ("med_us", 80.0)}


def _affine(x: Slice[f32], out: MutSlice[f32], a: f32, b: f32) -> i64:
    requires(len(x) >= 1 and len(out) == len(x))
    for i in prange(0, len(x)):
        out[i] = x[i] * a + b
    return len(x)


def _stream(torch: Any, fn: Any) -> None:
    nytro.cuda_set_stream(fn, int(torch.cuda.current_stream().cuda_stream))


def check_pdl(torch: Any, dev: str) -> Dict[str, Any]:
    """Two dependent launches, (5 * 2 + 1) * 3 + 1 = 34, run directly and replayed from a CUDA Graph."""
    gpu = dev == "cuda"
    fn = verified(_affine, backend="cuda" if gpu else "c")
    n = 1 << 20 if gpu else 1000
    x, mid, out = (torch.full((n,), v, dtype=torch.float32, device=dev) for v in (5.0, 0.0, 0.0))

    def chain() -> None:
        if gpu:
            _stream(torch, fn)
        fn(x, mid, 2.0, 1.0)
        fn(mid, out, 3.0, 1.0)

    chain()
    assert bool((out == 34.0).all()), "dependent launches: wrong result"
    if not gpu:
        return {"graph_replays": 0}
    assert nytro.cuda_warmup(fn, 0, 0), nytro.cuda_info(fn)
    cap = torch.cuda.Stream()
    with torch.cuda.stream(cap):
        chain()
    cap.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=cap):
        chain()
    replays = 20
    for k in range(replays):
        # New input on every replay, so stale or early reads cannot pass.
        x.fill_(5.0 + k)
        mid.zero_()
        out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert bool((out == (5.0 + k) * 6.0 + 4.0).all()), f"graph replay {k}: wrong result"
    info = nytro.cuda_info(fn)
    hopper = info["cc_major"] >= 9
    assert info["cpu_fallbacks"] == 0 and info["zero_copy_device_dispatches"] > 0, info
    assert info["pdl_active"] is hopper, f"pdl_active={info['pdl_active']} on sm_{info['cc_major']}{info['cc_minor']}: {info['last_error']}"
    assert (info["pdl_launches"] > 0) is hopper, info
    _check_stack(info, "affine")
    keys = ("cc_major", "cc_minor", "launch_kernel_ex", "pdl_active", "pdl_launches", "ptx_sha256", "zero_local_stack_proved", "max_local_bytes_per_thread")
    return {"graph_replays": replays, **{k: info[k] for k in keys}}


def _check_stack(info: Dict[str, Any], name: str) -> None:
    assert info["zero_local_stack_proved"] is True, f"{name}: no zero-.local proof"
    assert info["max_local_bytes_per_thread"] == 0, f"{name}: the driver spills {info['max_local_bytes_per_thread']} B per thread"


def _same_bits(torch: Any, a: Any, b: Any) -> bool:
    a, b = a.cpu(), b.cpu()
    nan = a.isnan()
    return bool(torch.equal(nan, b.isnan()) and torch.equal(a[~nan].view(torch.int32), b[~nan].view(torch.int32)))


Case = Tuple[str, Callable[[], Any], Callable[[], Any], Any, int, Callable[[], None]]


def build_cases(torch: Any, dev: str) -> List[Case]:
    """(name, PyTorch eager, Nytro, kernel, bytes moved per call, correctness check)."""
    gpu, be = dev == "cuda", "cuda" if dev == "cuda" else "c"
    gen = torch.Generator(device=dev).manual_seed(0)
    side = 4096 if gpu else 256
    cases: List[Case] = []

    # MXFP decode. Every code and scale byte occurs, including NaN codes and NaN scales.
    for fmt, per_byte in (("mxfp8", 1), ("mxfp4", 2)):
        codes = torch.randint(0, 256, (side, side // per_byte), dtype=torch.uint8, device=dev, generator=gen)
        scales = torch.randint(0, 256, (side, side // 32), dtype=torch.uint8, device=dev, generator=gen)
        out = torch.empty((side, side), dtype=torch.float32, device=dev)
        code_lut, scale_lut = (torch.from_numpy(t.copy()).to(dev) for t in mxfp._luts(fmt, False, 1.0))
        decode = getattr(mxfp, f"dequant_{fmt}_f32")

        def eager(codes: Any = codes, scales: Any = scales, code_lut: Any = code_lut, scale_lut: Any = scale_lut, two: bool = per_byte == 2) -> Any:
            c = torch.stack((codes & 15, codes >> 4), -1).reshape(codes.shape[0], -1) if two else codes
            return code_lut[c.int()] * scale_lut[scales.int()].repeat_interleave(32, dim=1)

        def run(decode: Any = decode, codes: Any = codes, scales: Any = scales, out: Any = out) -> Any:
            return decode(codes, scales, out=out, on_nonfinite="propagate", backend=be)

        def check(decode: Any = decode, codes: Any = codes, scales: Any = scales, run: Any = run, eager: Any = eager) -> None:
            want = decode(codes.cpu(), scales.cpu(), on_nonfinite="propagate", backend="c")
            assert _same_bits(torch, run(), want), "GPU decode differs from the CPU kernel"
            assert _same_bits(torch, eager(), want), "the PyTorch baseline computes something else"

        kernel = getattr(mxfp, f"get_dequant_{fmt}_{'flat_' if gpu else ''}f32")(be)
        cases.append((f"dequant_{fmt}_f32", eager, run, kernel, codes.numel() + scales.numel() + 4 * out.numel(), check))

    tp, rows, hidden = (8, 256, 4096) if gpu else (4, 32, 256)
    partials = torch.randn((tp, rows, hidden), device=dev, generator=gen)
    weight = torch.randn(hidden, device=dev, generator=gen)
    tp_out, status = torch.empty((rows, hidden), device=dev), torch.empty(rows, dtype=torch.int32, device=dev)
    fused = reduce.tp_fixed_order_sum_rmsnorm_f32

    def tp_eager() -> Any:
        s = partials.sum(0)
        return s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + 1e-6) * weight

    def tp_run() -> Any:
        return fused(partials, weight, out=tp_out, out_status=status, backend=be)

    def tp_check() -> None:
        full = tp_run().clone()
        assert int(status.abs().sum()) == 0
        want = fused(partials.cpu(), weight.cpu(), backend="c")
        err = ((full.cpu() - want).abs() / want.abs().clamp_min(1e-30)).max()
        assert float(err) <= 2.0**-22, f"GPU and CPU kernels differ by {float(err):.1e}"
        for i in (0, rows // 2 + 1, rows - 1):
            assert _same_bits(torch, fused(partials[:, i:i + 1], weight, backend=be)[0], full[i]), "a row's bits depend on the batch"
        perm = list(reversed(range(tp)))
        assert _same_bits(torch, fused(partials[perm], weight, rank_ids=perm, backend=be), full), "bits depend on arrival order"
        hot = partials[:, :3].clone()
        hot[:, 1] = 3e38
        st = torch.empty(3, dtype=torch.int32, device=dev)
        assert bool(fused(hot, weight, out_status=st, backend=be).isfinite().all()) and st.tolist() == [0, 1, 0]

    kernel = (reduce.get_tp_fixed_order_sum_rmsnorm_coop_f32 if gpu else reduce.get_tp_fixed_order_sum_rmsnorm_f32)(be)
    # Traffic of an ideal single pass: read every partial and the weight once, write the output once.
    cases.append(("tp_fixed_order_sum_rmsnorm_f32", tp_eager, tp_run, kernel, 4 * (partials.numel() + weight.numel() + tp_out.numel()), tp_check))

    n = 32 << 20 if gpu else 1 << 16
    cur, prev = (torch.randn(n, device=dev, generator=gen) for _ in range(2))
    stats = torch.empty(2, device=dev)

    def l1_eager() -> Any:
        return torch.stack(((cur - prev).abs().sum(), prev.abs().sum()))

    def l1_run() -> Any:
        return reduce.rel_l1_stats_f32(cur, prev, out_stats=stats, return_tensors=True, backend=be)

    def l1_check() -> None:
        want = torch.stack(((cur.double() - prev.double()).abs().sum(), prev.double().abs().sum()))
        assert torch.allclose(l1_run().double(), want, rtol=1e-4)

    cases.append(("rel_l1_stats_f32", l1_eager, l1_run, reduce.get_rel_l1_reduce_f32(be), 8 * n, l1_check))

    shape = (2, 64, 65536) if gpu else (2, 8, 512)
    x = torch.randn(shape, device=dev, generator=gen)
    alpha, beta = (torch.rand(shape[1], device=dev, generator=gen) + 0.2 for _ in range(2))
    sn_out = torch.empty_like(x)

    def sn_eager() -> Any:
        a, b = alpha.view(1, -1, 1), beta.view(1, -1, 1)
        return x + (b + 1e-9).reciprocal() * torch.sin(a * x).pow(2)

    def sn_run() -> Any:
        return gpu_ops.snake_beta1d(x, alpha, beta, out=sn_out, backend=be)

    def sn_check() -> None:
        assert torch.allclose(sn_run(), sn_eager(), rtol=1e-4, atol=1e-4)

    cases.append(("snake_beta1d", sn_eager, sn_run, gpu_ops.get_snake_beta1d_f32(be), 8 * x.numel(), sn_check))
    return cases


def run_case(case: Case, dev: str, peak: Optional[float], rounds: int, goals: Dict[str, Tuple[str, float]]) -> Dict[str, Any]:
    name, eager, run, kernel, moved, check = case
    gpu = dev == "cuda"
    check()
    pair = testing.paired_bench(eager, run, rounds=rounds, inner=5 if gpu else 1, device=dev)
    roof = testing.roofline_bench(
        run, bytes_moved=moved, peak_gbps=peak, rounds=rounds, inner=10 if gpu else 1, target_kernel=kernel if gpu else None, device=dev
    )
    if gpu:
        assert roof["stack_delta_bytes"] == 0, f"{name}: CU_LIMIT_STACK_SIZE changed by {roof['stack_delta_bytes']} B"
        _check_stack(roof, name)
        assert nytro.cuda_info(kernel)["cpu_fallbacks"] == 0, name
    roof.update(case=name, eager_med_us=pair["a_med_us"], speedup_vs_eager=pair["speedup"])
    if name in goals:
        field, goal = goals[name]
        roof.update(goal=f"{field} {'>=' if field == 'gbps' else '<='} {goal:g}", goal_met=roof[field] >= goal if field == "gbps" else roof[field] <= goal)
    return roof


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", help="path prefix of the receipt; writes <out>.json and <out>.csv")
    ap.add_argument("--peak-gbps", type=float, help="memory bandwidth of this GPU, if the built-in table is wrong")
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--require-gpu", action="store_true", help="fail instead of skipping without an NVIDIA GPU")
    ap.add_argument("--dry-run", action="store_true", help="run on small CPU tensors to test this script")
    args = ap.parse_args()
    try:
        import torch
    except ImportError:
        torch = None  # type: ignore[assignment]
    live = torch is not None and torch.version.cuda is not None and torch.cuda.is_available()
    if torch is None or not (live or args.dry_run):
        print(f"SKIP: {'PyTorch is not installed' if torch is None else 'no NVIDIA GPU is visible to PyTorch'}; nothing was verified")
        return int(args.require_gpu)
    dev = "cpu" if args.dry_run else "cuda"
    name = "CPU dry run, no GPU was tested" if args.dry_run else torch.cuda.get_device_name()
    peak = args.peak_gbps
    if peak is None and dev == "cuda":
        from bench_v430_nvidia_gpu_vllm_omni import _peak_bw_gb_s

        peak = _peak_bw_gb_s(name) or None
    print(f"{name} | peak {peak or 'unknown'} GB/s")

    pdl = check_pdl(torch, dev)
    print(f"[PASS] dependent launches: {pdl}")
    receipts = []
    for case in build_cases(torch, dev):
        r = run_case(case, dev, peak, args.rounds, A100_GOALS if "A100" in name else {})
        receipts.append({"gpu": name, "dry_run": args.dry_run, "pdl_active": pdl.get("pdl_active"), "pdl_launches": pdl.get("pdl_launches"), **r})
        pct = f" ({r['pct_roofline']:.0f}% of peak)" if r["pct_roofline"] else ""
        goal = f" | goal {r['goal']}: {'met' if r['goal_met'] else 'MISSED'}" if "goal" in r else ""
        print(f"[PASS] {r['case']}: {r['med_us']:.2f} us, {r['gbps']:.0f} GB/s{pct}, {r['speedup_vs_eager']:.2f}x vs eager{goal}")
    if args.out:
        testing.write_receipt(receipts, f"{args.out}.json", f"{args.out}.csv")
        print(f"receipt: {args.out}.json, {args.out}.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
