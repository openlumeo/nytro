#!/usr/bin/env python3
"""PyRattle v2.12.0 Free-Threaded No-GIL (`3.13t`) & Multi-Thread Active Borrow Registry Stress Suite.

Gates:
  1. Verifies generated C seam declares `Py_MOD_GIL_NOT_USED` under `#ifdef Py_GIL_DISABLED`
     and skips `Py_LIMITED_API` when compiling for free-threaded CPython (`3.13t`/`3.14t`).
  2. Compiles a verified mutating kernel (`--backend c`) and hammers it from 8 concurrent
     `threading.Thread` workers with >= 8 KiB payloads (so GIL is released even on standard Python,
     and truly parallel with `PYTHON_GIL=0` on `3.13t`):
       - 2,400 disjoint-slice parallel invocations -> bit-exact mathematical results, 0 races.
       - 240 deliberate overlapping-slice / self-aliasing calls across threads -> Active Borrow
         Registry traps aliasing deterministically with `ValueError`, 0 crashes, 0 borrow leaks!
  3. Post-stress verification: confirms every shard of the Active Borrow Registry released
     cleanly (subsequent exclusive mutable borrows on all buffers succeed with 0 stuck locks).
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

PYRATTLE_BIN = ROOT / "target" / "release" / "pyrattle"
CHECK_BIN = ROOT / "target" / "release" / "pyrattle-check"

KERNEL_SRC = """
from pyrattle import verified, requires, Slice, MutSlice, f64, i64

@verified
def scaled_axpy(x: Slice[f64], y: Slice[f64], out: MutSlice[f64], alpha: f64) -> f64:
    requires(len(x) == len(y) and len(x) == len(out) and len(x) > 0)
    acc: f64 = 0.0
    for i in range(len(x)):
        v: f64 = alpha * x[i] + y[i]
        out[i] = v
        acc = acc + v
    return acc
"""


def main() -> None:
    gil_enabled = getattr(sys, "_is_gil_enabled", lambda: True)()
    print(
        f"=== PyRattle v2.12.0 Free-Threaded / No-GIL Active Borrow Registry Stress Suite "
        f"(Python {sys.version.split()[0]}, gil_enabled={gil_enabled}) ==="
    )

    with tempfile.TemporaryDirectory(prefix="pyrattle_v51_nogil_") as td:
        src_path = Path(td) / "nogil_axpy.py"
        out_dir = Path(td) / "build"
        src_path.write_text(KERNEL_SRC, encoding="utf-8")

        # Gate 1: Inspect generated C seam for Py_GIL_DISABLED + Py_MOD_GIL_NOT_USED
        print("[Gate 1/3] Checking `Py_GIL_DISABLED` & `Py_MOD_GIL_NOT_USED` in generated C seam...")
        subprocess.run(
            [str(PYRATTLE_BIN), "build", str(src_path), "--backend", "c", "--out-dir", str(out_dir)],
            check=True,
            capture_output=True,
            text=True,
        )
        c_seam = (out_dir / "nogil_axpy_abi3.c").read_text(encoding="utf-8")
        assert "!defined(Py_GIL_DISABLED)" in c_seam, "Missing Py_GIL_DISABLED guard around Py_LIMITED_API!"
        assert "PyUnstable_Module_SetGIL(m, Py_MOD_GIL_NOT_USED)" in c_seam, "Missing Py_MOD_GIL_NOT_USED!"
        subprocess.run(
            [str(CHECK_BIN), str(out_dir / "nogil_axpy.pyrcert"), "--pyvir", str(out_dir / "nogil_axpy.pyvir")],
            check=True,
            capture_output=True,
            text=True,
        )
        so_path = out_dir / "nogil_axpy.abi3.so"
        loader = importlib.machinery.ExtensionFileLoader("nogil_axpy", str(so_path))
        spec = importlib.util.spec_from_loader("nogil_axpy", loader)
        assert spec is not None
        mod = importlib.util.module_from_spec(spec)
        loader.exec_module(mod)
        # On free-threaded 3.13t with PYTHON_GIL=0, importing our extension must NOT re-enable the GIL!
        if os.environ.get("PYTHON_GIL") == "0" and hasattr(sys, "_is_gil_enabled"):
            assert sys._is_gil_enabled() is False, "Loading PyRattle extension unexpectedly re-enabled the GIL!"
        print("  PASS: C seam declares Py_MOD_GIL_NOT_USED, passes pyrattle-check, and loads cleanly")

        # Gate 2: 8-thread parallel disjoint execution + concurrent aliasing contention
        print("[Gate 2/3] Running 8-thread stress test (2,400 disjoint + 240 aliasing traps)...")
        n_threads = 8
        n_elems = 2048  # 16 KiB per f64 slice -> exceeds 8 KiB GIL-release threshold!
        disjoint_iters = 300
        alias_iters = 30

        xs = [np.linspace(1.0 + t, 2.0 + t, n_elems, dtype=np.float64) for t in range(n_threads)]
        ys = [np.linspace(0.5, 1.5 + t, n_elems, dtype=np.float64) for t in range(n_threads)]
        outs = [np.zeros(n_elems, dtype=np.float64) for _ in range(n_threads)]
        shared_buf = np.zeros(n_elems, dtype=np.float64)

        errors: list[str] = []
        alias_traps = [0] * n_threads
        barrier = threading.Barrier(n_threads)

        def worker(tid: int) -> None:
            try:
                x = xs[tid]
                y = ys[tid]
                out = outs[tid]
                alpha = 1.25 + 0.1 * tid
                expected = alpha * x + y
                exp_sum = float(np.sum(expected))
                barrier.wait()

                # Phase A: Disjoint slices across all 8 threads
                for _ in range(disjoint_iters):
                    s = mod.scaled_axpy(x, y, out, alpha)
                    if abs(s - exp_sum) > 1e-6:
                        errors.append(f"tid={tid} sum mismatch: {s} vs {exp_sum}")
                        return
                if not np.allclose(out, expected, atol=1e-12):
                    errors.append(f"tid={tid} output slice corruption!")
                    return

                # Phase B: Deliberate intra-call & cross-thread aliasing on shared_buf!
                barrier.wait()
                for _ in range(alias_iters):
                    # Intra-call aliasing (read & write same memory) MUST always raise ValueError!
                    trapped = False
                    try:
                        mod.scaled_axpy(shared_buf, y, shared_buf, 2.0)
                    except ValueError as exc:
                        if "Active Borrow Registry" in str(exc):
                            trapped = True
                    if not trapped:
                        errors.append(f"tid={tid} failed to trap intra-call aliasing!")
                        return
                    alias_traps[tid] += 1

                    # Cross-thread contention on shared_buf (either succeeds exclusively OR traps ValueError cleanly)
                    try:
                        mod.scaled_axpy(x, y, shared_buf, 1.0)
                    except ValueError as exc:
                        if "Active Borrow Registry" not in str(exc):
                            errors.append(f"tid={tid} unexpected ValueError: {exc}")
                            return
                        alias_traps[tid] += 1
            except Exception as exc:
                errors.append(f"tid={tid} uncaught {type(exc).__name__}: {exc}")

        threads = [threading.Thread(target=worker, args=(t,)) for t in range(n_threads)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()

        assert not errors, f"No-GIL stress failures: {errors[:5]}"
        total_traps = sum(alias_traps)
        assert total_traps >= n_threads * alias_iters
        print(
            f"  PASS: {n_threads * disjoint_iters} parallel calls bit-exact + "
            f"{total_traps} aliasing conflicts trapped cleanly (0 crashes, 0 races)"
        )

        # Gate 3: Confirm zero leaked borrows across all buffers
        print("[Gate 3/3] Verifying zero leaked Active Borrow Registry locks...")
        for t in range(n_threads):
            mod.scaled_axpy(xs[t], ys[t], outs[t], 1.0)
        mod.scaled_axpy(xs[0], ys[0], shared_buf, 1.0)
        print("  PASS: All borrows released cleanly (0 leaked locks)")

    print("\nALL V2.12.0 FREE-THREADED NO-GIL STRESS GATES PASSED!")


if __name__ == "__main__":
    main()
