"""Nytro v72: Cross-Platform MSVC `.pyd` JIT, `mul_ge`, Int-Divisor Float Div & Sound `f32` Literals.

Exercises end-to-end across macOS, Linux, and Windows MSVC (`cl.exe`):
  Gate 1: Live `@nytro.verified` JIT (`.pyd` on Windows, `.abi3.so` on macOS/Linux) combining:
          - `requires(len(x) >= rows * cols)` (`mul_ge` proved by both verifier & 384 KiB `nytro-check`)
          - `acc / total` where `total = rows * cols` (strictly positive integer float division)
          - `max(x[idx], 0.0) + 1.0` and `v + (-0.5)` (`f32` preserved with `f32`-finite untyped literals)
  Gate 2: Huge float literal `x_f32 + 1e100` soundly promotes to `f64` (never overflows `f32` to `+inf`).
  Gate 3: Adversarial unproven divisor `n >= 0` in `x / n` is rejected cold at compile time.
  Gate 4: Direct `nytro build` CLI emits native `.pyd` (Windows) / `.abi3.so` (POSIX), passes
          standalone `nytro-check`, and leaves zero MSVC side-output debris (`.obj`/`.exp`/`.lib`).
"""

from __future__ import annotations

import array
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import nytro
from nytro import MutSlice, Slice, VerificationError, f32, f64, finite, i64, requires, verified


@verified
def _mul_ge_int_div_f32_kernel(
    x: Slice[f32], out: MutSlice[f32], rows: i64, cols: i64
) -> f32:
    requires(rows >= 1 and rows <= 64)
    requires(cols >= 1 and cols <= 64)
    requires(len(x) >= rows * cols)
    requires(len(out) == len(x))
    acc: f32 = f32(0.0)
    for r in range(rows):
        for c in range(cols):
            idx: i64 = r * cols + c
            v: f32 = max(x[idx], 0.0) + 1.0 + (-0.5)
            out[idx] = v
            acc = acc + v
    total: i64 = rows * cols
    return acc / total


@verified
def _huge_lit_promotes_f64(x: f32) -> f64:
    requires(finite(x))
    return x + 1e100


def main() -> None:
    print("=== Nytro v72: MSVC `.pyd` JIT, `mul_ge`, Int-Divisor Float Div & Sound `f32` Literals ===")

    # Gate 1: Live @verified JIT combining mul_ge + int-div + f32 literals (+ negated literal)
    print("[Gate 1/4] Live `@verified` JIT (`mul_ge` + nonzero int float-div + `f32` literals)...")
    x = array.array("f", [-2.0, 1.0, 3.0, -5.0, 99.0])  # len=5 >= 2*2=4!
    out = array.array("f", [0.0, 0.0, 0.0, 0.0, 0.0])
    mean = _mul_ge_int_div_f32_kernel(x, out, 2, 2)
    expected = [0.5, 1.5, 3.5, 0.5, 0.0]
    for i, (got, exp) in enumerate(zip(out, expected)):
        assert abs(got - exp) < 1e-6, f"out[{i}]: got {got}, expected {exp}"
    assert abs(mean - 1.5) < 1e-6, f"mean: got {mean}, expected 1.5"
    reg = nytro._REGISTRY[_mul_ge_int_div_f32_kernel]
    want_suffix = ".pyd" if sys.platform == "win32" else ".abi3.so"
    assert reg["so_path"].endswith(want_suffix), f"Unexpected ext path: {reg['so_path']}"
    assert "VERIFIED OK" in reg["checker_output"]
    print(f"  PASS: JIT `{Path(reg['so_path']).name}` exact (mean={mean:.3f}, out={list(out)[:4]}) & TCB checked!")

    # Gate 2: Huge f64 literal paired with f32 promotes soundly to f64 (no +inf overflow!)
    print("[Gate 2/4] Verifying huge literal `f32 + 1e100` promotes soundly to finite `f64`...")
    big = _huge_lit_promotes_f64(1.5)
    assert math.isfinite(big) and abs(big - 1e100) / 1e100 < 1e-12, f"Unexpected result: {big}"
    print(f"  PASS: `_huge_lit_promotes_f64(1.5)` = {big:.6e} (finite f64, zero f32 overflow)")

    # Gate 3: Unproven zero-possible integer divisor rejected cold
    print("[Gate 3/4] Red-teaming unproven `n >= 0` integer divisor in float division...")
    rejected = False
    try:
        @verified
        def _bad_int_div(v: f32, n: i64) -> f32:
            requires(finite(v) and n >= 0 and n <= 100)
            return v / n
    except VerificationError:
        rejected = True
    assert rejected, "Unproven `n >= 0` divisor must be rejected by verifier!"
    print("  PASS: Unproven `n >= 0` float divisor rejected cold!")

    # Gate 4: Direct `nytro build` CLI emits platform extension, passes `nytro-check`, clean outputs
    print("[Gate 4/4] Verifying `nytro build` CLI artifact suffix, `nytro-check`, and side-output cleanup...")
    nytro_bin = nytro._bin_path("nytro")
    check_bin = nytro._bin_path("nytro-check")
    with tempfile.TemporaryDirectory(prefix="nytro_v72_cli_") as td:
        tmp = Path(td)
        src_py = tmp / "cli_smoke.py"
        src_py.write_text(
            "from nytro import verified, Slice, f32, i64, requires\n\n"
            "@verified\n"
            "def sum_f32_mul_ge(a: Slice[f32], r: i64, c: i64) -> f32:\n"
            "    requires(r >= 1 and r <= 32 and c >= 1 and c <= 32)\n"
            "    requires(len(a) >= r * c)\n"
            "    s: f32 = f32(0.0)\n"
            "    for i in range(r):\n"
            "        for j in range(c):\n"
            "            s = s + a[i * c + j] + 0.25\n"
            "    return s / (r * c)\n",
            encoding="utf-8",
        )
        out_dir = tmp / "out"
        env = os.environ.copy()
        env["NYTRO_PYTHON"] = sys.executable
        bld = subprocess.run(
            [nytro_bin, "build", str(src_py), "--out-dir", str(out_dir)],
            env=env,
            capture_output=True,
            text=True,
        )
        assert bld.returncode == 0, f"nytro build failed:\n{bld.stdout}\n{bld.stderr}"
        ext_path = out_dir / f"cli_smoke{want_suffix}"
        assert ext_path.is_file(), f"Missing expected compiled extension {ext_path}"
        # Confirm zero leftover MSVC side-outputs
        for leftover_ext in (".obj", ".exp", ".lib", ".pdb"):
            leftovers = list(out_dir.glob(f"*{leftover_ext}"))
            assert not leftovers, f"Leftover side-output files found: {leftovers}"
        chk = subprocess.run(
            [check_bin, str(out_dir / "cli_smoke.pyrcert"), "--pyvir", str(out_dir / "cli_smoke.pyvir")],
            capture_output=True,
            text=True,
        )
        assert chk.returncode == 0, f"nytro-check failed:\n{chk.stdout}\n{chk.stderr}"
        print(f"  PASS: `{ext_path.name}` built cleanly (0 side-output leaks) & `{chk.stdout.strip()}`")

    print("\nALL 4/4 V72 MSVC + VERIFIER SOUNDNESS GATES PASSED!")


if __name__ == "__main__":
    main()
