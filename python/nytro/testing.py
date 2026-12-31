"""Paired latency benchmarks, roofline and stack-leak receipts (`nytro.testing`).

Works without NumPy, PyTorch or a GPU. On CUDA, kernels are timed with `torch.cuda.Event` and the driver's
per-thread stack limit is read before warmup and after the last round, so a kernel that makes the driver
grow its stack reservation shows up as `stack_delta_bytes`.

A value that could not be measured is `None`, never 0.
"""

from __future__ import annotations

import csv
import ctypes
import json
import math
import os
import platform
import statistics
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import nytro

__all__ = ["paired_bench", "roofline_bench", "write_receipt"]

_CU_LIMIT_STACK_SIZE = 1
_FLUSH_BYTES = 128 << 20  # larger than the L2 / last-level cache of any device we target


def _resolve_device(device: str) -> str:
    """`auto` is CUDA only if this process has already initialized it, so CPU runs never import torch."""
    if device == "auto":
        torch = sys.modules.get("torch")
        cuda = getattr(torch, "cuda", None)
        return "cuda" if cuda is not None and cuda.is_available() and cuda.is_initialized() else "cpu"
    if device != "cpu" and device.split(":")[0] != "cuda":
        raise ValueError(f"device must be 'auto', 'cpu', 'cuda' or 'cuda:N', got {device!r}")
    return device


class _CpuTimer:
    name = "perf_counter_ns"

    def __init__(self, flush: bool) -> None:
        self._buf = bytearray(_FLUSH_BYTES) if flush else None

    def flush(self) -> None:
        if self._buf is not None:
            bytes(self._buf)  # reads every line of the buffer and writes a fresh copy

    def time_us(self, fn: Callable[[], Any], inner: int) -> float:
        t0 = time.perf_counter_ns()
        for _ in range(inner):
            fn()
        return (time.perf_counter_ns() - t0) / 1e3 / inner

    def device_name(self) -> str:
        return platform.processor() or platform.machine()


class _CudaTimer:
    name = "torch.cuda.Event"

    def __init__(self, device: str, flush: bool) -> None:
        import torch  # type: ignore

        self._torch = torch
        self._dev = torch.device(device)
        self._buf = torch.empty(_FLUSH_BYTES, dtype=torch.uint8, device=self._dev) if flush else None

    def flush(self) -> None:
        if self._buf is not None:
            self._buf.fill_(0)

    def time_us(self, fn: Callable[[], Any], inner: int) -> float:
        cuda = self._torch.cuda
        with cuda.device(self._dev):
            start, end = cuda.Event(enable_timing=True), cuda.Event(enable_timing=True)
            start.record()
            for _ in range(inner):
                fn()
            end.record()
            end.synchronize()
        return float(start.elapsed_time(end)) * 1e3 / inner

    def device_name(self) -> str:
        return str(self._torch.cuda.get_device_name(self._dev))


def _timer(device: str, flush: bool) -> Any:
    return _CpuTimer(flush) if device == "cpu" else _CudaTimer(device, flush)


def _check_counts(**counts: Tuple[int, int]) -> None:
    for name, (value, low) in counts.items():
        if type(value) is not int or value < low:
            raise ValueError(f"{name} must be an int >= {low}, got {value!r}")


def _p95(xs: Sequence[float]) -> float:
    """Nearest-rank 95th percentile."""
    return sorted(xs)[math.ceil(0.95 * len(xs)) - 1]


def _header(schema: str, device: str, timer: Any) -> Dict[str, Any]:
    torch = sys.modules.get("torch")
    return {
        "schema": schema,
        "nytro_version": nytro.__version__,
        "python": platform.python_version(),
        "platform": f"{platform.system()}-{platform.machine()}",
        "torch": str(torch.__version__) if hasattr(torch, "__version__") else None,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": device,
        "device_name": timer.device_name(),
        "timer": timer.name,
    }


def paired_bench(
    fn_a: Callable[[], Any],
    fn_b: Callable[[], Any],
    *,
    rounds: int = 30,
    inner: int = 1,
    warmup: int = 10,
    flush_l2: bool = False,
    device: str = "auto",
) -> Dict[str, Any]:
    """Time baseline `fn_a` against candidate `fn_b`, alternating AB / BA so clock drift hits both equally.

    Each round times `inner` consecutive calls of each function. `speedup` is `a_med_us / b_med_us`;
    `delta_pct` is how much slower (+) or faster (-) `b` is. On CUDA only work the functions enqueue on the
    current stream is timed. Pass `device="cpu"` when benchmarking host code in a process that uses CUDA.
    """
    _check_counts(rounds=(rounds, 1), inner=(inner, 1), warmup=(warmup, 0))
    dev = _resolve_device(device)
    timer = _timer(dev, flush_l2)
    fns = {"a": fn_a, "b": fn_b}
    samples: Dict[str, List[float]] = {"a": [], "b": []}
    for i in range(warmup + rounds):
        for key in ("ab" if i % 2 == 0 else "ba"):
            timer.flush()
            us = timer.time_us(fns[key], inner)
            if i >= warmup:
                samples[key].append(us)
    a_med, b_med = (statistics.median(samples[k]) for k in "ab")
    return {
        **_header("nytro.paired_bench.v1", dev, timer),
        "rounds": rounds,
        "inner": inner,
        "warmup": warmup,
        "flush_l2": bool(flush_l2),
        "a_med_us": a_med,
        "b_med_us": b_med,
        "a_p95_us": _p95(samples["a"]),
        "b_p95_us": _p95(samples["b"]),
        "speedup": a_med / b_med if b_med > 0 else None,
        "delta_pct": (b_med / a_med - 1.0) * 100.0 if a_med > 0 else None,
        "a_samples_us": samples["a"],
        "b_samples_us": samples["b"],
    }


def _cuda_stack_limit(device: str) -> Optional[int]:
    """`cuCtxGetLimit(CU_LIMIT_STACK_SIZE)` of the device's current context, or None if unavailable."""
    if device == "cpu":
        return None
    import torch  # type: ignore

    names = ("nvcuda.dll",) if sys.platform == "win32" else ("libcuda.so.1", "libcuda.so")
    override = os.environ.get("NYTRO_CUDA_LIB")
    for name in (override,) if override else names:
        try:
            query = ctypes.CDLL(name).cuCtxGetLimit
        except (OSError, AttributeError):
            continue
        query.argtypes, query.restype = [ctypes.POINTER(ctypes.c_size_t), ctypes.c_int], ctypes.c_int
        value = ctypes.c_size_t(0)
        with torch.cuda.device(torch.device(device)):
            torch.cuda.synchronize()
            return int(value.value) if query(ctypes.byref(value), _CU_LIMIT_STACK_SIZE) == 0 else None
    return None


def roofline_bench(
    fn: Callable[[], Any],
    *,
    bytes_moved: int,
    flops: int = 0,
    peak_gbps: Optional[float] = None,
    peak_tflops: Optional[float] = None,
    rounds: int = 30,
    inner: int = 10,
    target_kernel: Optional[Any] = None,
    device: str = "auto",
) -> Dict[str, Any]:
    """Measure `fn` against the roofline `max(bytes_moved / peak_gbps, flops / peak_tflops)`.

    `bytes_moved` and `flops` are per call. `pct_roofline` is the best possible time over the measured
    median and `bound` names the limiting resource; both are None without a peak. On CUDA,
    `stack_delta_bytes` is the change in the driver's per-thread stack limit across warmup and all rounds,
    and `target_kernel` (a `@verified` CUDA kernel) adds its stack audit from `nytro.cuda_info`.
    """
    _check_counts(rounds=(rounds, 1), inner=(inner, 1), bytes_moved=(bytes_moved, 0), flops=(flops, 0))
    for name, peak in (("peak_gbps", peak_gbps), ("peak_tflops", peak_tflops)):
        if peak is not None and not (math.isfinite(peak) and peak > 0):
            raise ValueError(f"{name} must be finite and > 0, got {peak!r}")
    dev = _resolve_device(device)
    timer = _timer(dev, False)
    stack_before = _cuda_stack_limit(dev)
    for _ in range(3):
        timer.time_us(fn, inner)
    samples = [timer.time_us(fn, inner) for _ in range(rounds)]
    stack_after = _cuda_stack_limit(dev)

    med = statistics.median(samples)
    # 1 GB/s moves 1e3 bytes per microsecond; 1 TFLOP/s does 1e6 flops per microsecond.
    floors = {}
    if peak_gbps is not None and bytes_moved:
        floors["memory"] = bytes_moved / (peak_gbps * 1e3)
    if peak_tflops is not None and flops:
        floors["compute"] = flops / (peak_tflops * 1e6)
    bound = max(floors, key=floors.__getitem__) if floors else None
    known = stack_before is not None and stack_after is not None
    info = nytro.cuda_info(target_kernel) if target_kernel is not None else {}
    return {
        **_header("nytro.roofline_bench.v1", dev, timer),
        "rounds": rounds,
        "inner": inner,
        "bytes_moved": bytes_moved,
        "flops": flops,
        "med_us": med,
        "p95_us": _p95(samples),
        "gbps": bytes_moved / med / 1e3 if med > 0 else None,
        "tflops": flops / med / 1e6 if med > 0 else None,
        "peak_gbps": peak_gbps,
        "peak_tflops": peak_tflops,
        "bound": bound,
        "pct_roofline": floors[bound] / med * 100.0 if bound and med > 0 else None,
        "stack_limit_before_bytes": stack_before,
        "stack_limit_after_bytes": stack_after,
        "stack_delta_bytes": stack_after - stack_before if known else None,  # type: ignore[operator]
        "kernel": nytro.manifest(target_kernel)["function"] if target_kernel is not None else None,
        "pyvir_sha256": nytro.manifest(target_kernel)["pyvir_sha256"] if target_kernel is not None else None,
        "zero_local_stack_proved": info.get("zero_local_stack_proved"),
        "max_local_bytes_per_thread": info.get("max_local_bytes_per_thread"),
        "samples_us": samples,
    }


def write_receipt(
    receipt: Union[Dict[str, Any], Sequence[Dict[str, Any]]],
    json_path: Optional[Any] = None,
    csv_path: Optional[Any] = None,
) -> None:
    """Write one receipt, or a list of them, as JSON and/or CSV, replacing existing files atomically.

    The CSV has one row per receipt and leaves out the raw sample lists, which only the JSON keeps.
    NaN and Inf are rejected.
    """
    if json_path is None and csv_path is None:
        raise ValueError("write_receipt needs json_path and/or csv_path")
    receipts = [receipt] if isinstance(receipt, dict) else list(receipt)
    if not receipts:
        raise ValueError("write_receipt needs at least one receipt")
    text = json.dumps(receipt if isinstance(receipt, dict) else receipts, indent=2, allow_nan=False) + "\n"
    if json_path is not None:
        _replace(json_path, lambda f: f.write(text))
    if csv_path is not None:
        fields = list(dict.fromkeys(k for r in receipts for k, v in r.items() if not isinstance(v, (list, dict))))

        def _write(f: Any) -> None:
            w = csv.DictWriter(f, fields, extrasaction="ignore", lineterminator="\n")
            w.writeheader()
            w.writerows(receipts)

        _replace(csv_path, _write)


def _replace(path: Any, write: Callable[[Any], Any]) -> None:
    tmp = f"{os.fspath(path)}.tmp.{os.getpid()}"
    try:
        with open(tmp, "w", encoding="utf-8", newline="") as f:
            write(f)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
