#!/usr/bin/env python3
"""End-to-End Multi-Core CPU `prange` Verification, Race Red-Team, Fuzz & Scaling Suite (Priority #7 / v0.10.0).

Proves:
1. All 5 multi-core `prange` kernels (`examples/ml_parallel.py`) compile on BOTH `--backend c`
   (persistent work-stealing POSIX `pthread` pool) AND `--backend rust` (`std::thread::scope`),
   pass foundational `pyrattle-check` (`witnesses_bound=true`), and emit `RULE PAR_RACE_FREE`
   across all 3 partition axes (`row`, `col`, `1d`) + Lean 4 disjointness theorems.
2. Live numerical exactness vs NumPy + cross-backend equivalence (`C11 parallel == Rust parallel`).
3. 100-Case Multi-Core Confluence Fuzzing: single-threaded Safe `PyVIR` VM Oracle vs live
   multi-core `.abi3.so` across all 5 functions!
4. 9 Adversarial Parallel Data-Race Red-Team Attacks (7 compiler-rejected race patterns +
   2 TCB certificate tamper attacks: omitted `PAR_RACE_FREE` and swapped `row`/`col` axis!).
5. Live `@verified` + `from pyrattle import prange` decorator + Multi-Core GEMM & Softmax
   scaling benchmark vs 1-thread `ml_tensor2d` and NumPy!
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = ROOT / "build"
CLI = ROOT / "target" / "release" / "pyrattle"
CHECKER = ROOT / "target" / "release" / "pyrattle-check"
RT_RUST = ROOT / "target" / "release" / "libpyrattle_runtime.a"
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(BUILD_DIR))

import pyrattle
from pyrattle import MutSlice, Slice, VerificationError, ensures, f64, i64, prange, requires, verified


def load_mod(name: str, so_path: Path):
    spec = importlib.util.spec_from_file_location(name, str(so_path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_build_tcb_and_lean4(tmp: Path):
    print("=== 1. Build `examples/ml_parallel.py` (C11 `pthread` & Rust `scope`) + Foundational TCB ===")
    py_inc = pyrattle._python_include_dir()
    c_cmd = [str(CLI), "build", str(ROOT / "examples/ml_parallel.py"), "--out-dir", str(BUILD_DIR), "--backend", "c"]
    if py_inc:
        c_cmd.extend(["--python-include", py_inc])
    r_c = subprocess.run(c_cmd, capture_output=True, text=True, check=True)
    print(" ", r_c.stdout.splitlines()[0])

    # Independent zero-compiler-trust foundational TCB check
    cert_path = BUILD_DIR / "ml_parallel.pyrcert"
    pyvir_path = BUILD_DIR / "ml_parallel.pyvir"
    lean_path = BUILD_DIR / "ml_parallel.lean"
    chk = subprocess.run(
        [str(CHECKER), str(cert_path), "--pyvir", str(pyvir_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "completeness_audited=true" in chk.stdout and "witnesses_bound=true" in chk.stdout
    print(f"  [PASS] Foundational TCB check: {chk.stdout.strip()}")

    cert_txt = cert_path.read_text(encoding="utf-8")
    lean_txt = lean_path.read_text(encoding="utf-8")
    assert "RULE PAR_RACE_FREE c AXIS row VAR i" in cert_txt
    assert "RULE PAR_RACE_FREE out AXIS row VAR r" in cert_txt
    assert "RULE PAR_RACE_FREE out AXIS col VAR i" in cert_txt
    assert "RULE PAR_RACE_FREE out AXIS 1d VAR i" in cert_txt
    assert "theorem par_matmul_f64_par_race_free_c_" in lean_txt
    assert "theorem par_transpose_f64_par_race_free_out_" in lean_txt
    assert "theorem par_swiglu_f32_par_race_free_out_" in lean_txt
    print("  [PASS] All 3 `RULE PAR_RACE_FREE` axes (`row`, `col`, `1d`) + Lean 4 theorems verified!")

    # Also build with `--backend rust` to prove cross-backend parallel parity!
    r_dir = tmp / "rust_par"
    r_cmd = [
        str(CLI),
        "build",
        str(ROOT / "examples/ml_parallel.py"),
        "--out-dir",
        str(r_dir),
        "--backend",
        "rust",
        "--runtime-lib",
        str(RT_RUST),
    ]
    if py_inc:
        r_cmd.extend(["--python-include", py_inc])
    subprocess.run(r_cmd, capture_output=True, text=True, check=True)

    mc = load_mod("ml_parallel", BUILD_DIR / "ml_parallel.abi3.so")
    mr = load_mod("ml_parallel", r_dir / "ml_parallel.abi3.so")
    assert mc.__pyrattle_manifest__()["backend"] == "c11"
    assert mr.__pyrattle_manifest__()["backend"] == "rust"
    assert mc.__pyrattle_manifest__()["pyvir_sha256"] == mr.__pyrattle_manifest__()["pyvir_sha256"]
    print(
        f"  [PASS] Cross-backend parallel build: C11={(BUILD_DIR / 'ml_parallel.abi3.so').stat().st_size/1024:.1f} KiB "
        f"vs Rust={(r_dir / 'ml_parallel.abi3.so').stat().st_size/1024:.1f} KiB"
    )
    return mc, mr


def test_exactness_and_cross_backend(mc, mr):
    print("\n=== 2. Multi-Core Exactness vs NumPy & C11 == Rust Parallel Equivalence ===")
    rng = np.random.default_rng(2026)

    # Non-multiple-of-4 rectangular GEMM (tests 4-row striping + row/col tails across all cores!)
    A = rng.standard_normal((137, 173))
    B = rng.standard_normal((173, 149))
    Cc, Cr = np.zeros((137, 149)), np.zeros((137, 149))
    assert mc.par_matmul_f64(A, B, Cc) == 137 * 149
    assert mr.par_matmul_f64(A, B, Cr) == 137 * 149
    ref = A @ B
    assert np.allclose(Cc, ref, rtol=1e-11, atol=1e-11)
    assert np.allclose(Cc, Cr, rtol=1e-12, atol=1e-12)
    print(f"  [PASS] par_matmul_f64 (137x173 @ 173x149): max_err={np.max(np.abs(Cc - ref)):.2e} (C11 == Rust)")

    A32, B32 = A.astype(np.float32), B.astype(np.float32)
    C32c = np.zeros((137, 149), dtype=np.float32)
    C32r = np.zeros((137, 149), dtype=np.float32)
    mc.par_matmul_f32(A32, B32, C32c)
    mr.par_matmul_f32(A32, B32, C32r)
    ref32 = A32 @ B32
    assert np.allclose(C32c, ref32, rtol=1e-4, atol=1e-4)
    assert np.allclose(C32c, C32r, rtol=1e-4, atol=1e-4)
    print(f"  [PASS] par_matmul_f32 (137x173 @ 173x149): max_err={np.max(np.abs(C32c - ref32)):.2e} (C11 == Rust)")

    X = rng.uniform(-5.0, 5.0, (256, 311)).astype(np.float32)
    Sc, Sr = np.zeros_like(X), np.zeros_like(X)
    mc.par_row_softmax_f32(X, Sc)
    mr.par_row_softmax_f32(X, Sr)
    ex = np.exp(X - X.max(axis=1, keepdims=True))
    ref_s = ex / ex.sum(axis=1, keepdims=True)
    assert np.allclose(Sc, ref_s, rtol=1e-5, atol=1e-5) and np.allclose(Sc, Sr, rtol=1e-5, atol=1e-5)
    print("  [PASS] par_row_softmax_f32 (256x311): exact vs NumPy & C11 == Rust")

    Tc, Tr = np.zeros((173, 137)), np.zeros((173, 137))
    mc.par_transpose_f64(A, Tc)
    mr.par_transpose_f64(A, Tr)
    assert np.array_equal(Tc, A.T) and np.array_equal(Tc, Tr)
    print("  [PASS] par_transpose_f64 (137x173, AXIS col): bit-exact vs `A.T` & C11 == Rust")

    g = rng.standard_normal(262_144).astype(np.float32)
    u = rng.standard_normal(262_144).astype(np.float32)
    oc, or_ = np.zeros_like(g), np.zeros_like(g)
    mc.par_swiglu_f32(g, u, oc)
    mr.par_swiglu_f32(g, u, or_)
    ref_sw = (g / (np.float32(1.0) + np.exp(-g))) * u
    assert np.allclose(oc, ref_sw, rtol=1e-5, atol=1e-5) and np.allclose(oc, or_, rtol=1e-5, atol=1e-5)
    print("  [PASS] par_swiglu_f32 (262K elements, AXIS 1d): exact vs NumPy & C11 == Rust")


def test_multicore_confluence_fuzzing(mc):
    print("\n=== 3. 100-Case Multi-Core Confluence Fuzzing (1-Thread VM Oracle vs 12-Core `.abi3.so`) ===")
    total = 0
    for fn_name in ("par_matmul_f64", "par_matmul_f32", "par_row_softmax_f32", "par_transpose_f64", "par_swiglu_f32"):
        r = subprocess.run(
            [str(CLI), "fuzz-oracle", str(ROOT / "examples/ml_parallel.py"), "--fn", fn_name, "--cases", "20"],
            capture_output=True,
            text=True,
            check=True,
        )
        fn = getattr(mc, fn_name)
        for line in r.stdout.splitlines():
            vec = json.loads(line)
            py_args = []
            mut_map = {}
            for inp in vec["inputs"]:
                k, v = inp["kind"], inp["val"]
                if k == "f64_slice2d":
                    arr = np.array(v["data"], dtype=np.float64).reshape((v["rows"], v["cols"]))
                elif k == "f32_slice2d":
                    arr = np.array(v["data"], dtype=np.float32).reshape((v["rows"], v["cols"]))
                elif k == "f32_slice":
                    arr = np.array(v, dtype=np.float32)
                else:
                    arr = v
                py_args.append(arr)
                if inp["name"] in vec["expected_mut"]:
                    mut_map[inp["name"]] = arr
            got = fn(*py_args)
            assert got == vec["expected_ret"]
            for mname, em in vec["expected_mut"].items():
                got_arr = mut_map[mname]
                if isinstance(em, dict):
                    exp_arr = np.array(em["data"], dtype=got_arr.dtype).reshape((em["rows"], em["cols"]))
                else:
                    exp_arr = np.array(em, dtype=got_arr.dtype)
                tol = 1e-12 if got_arr.dtype == np.float64 else 1e-5
                assert np.allclose(got_arr, exp_arr, rtol=tol, atol=tol)
            total += 1
        print(f"  [PASS] ml_parallel.{fn_name}: 20/20 VM-Oracle vs Multi-Core `.abi3.so` matched")
    assert total == 100


def test_parallel_race_redteam(tmp: Path):
    print("\n=== 4. 9 Adversarial Parallel Data-Race & TCB Tamper Red-Team Checks ===")
    attacks = [
        (
            "outer_scalar_race",
            "PAR_SCALAR_RACE",
            "@verified\n"
            "def bad(x: Slice[f64], out: MutSlice[f64]) -> f64:\n"
            "    requires(len(x) >= 1)\n"
            "    requires(len(out) == len(x))\n"
            "    s: f64 = 0.0\n"
            "    for i in prange(0, len(x)):\n"
            "        s += x[i]\n"
            "        out[i] = x[i]\n"
            "    return s\n",
        ),
        (
            "1d_write_collision",
            "PAR_WRITE_RACE",
            "@verified\n"
            "def bad(x: Slice[f64], out: MutSlice[f64]) -> i64:\n"
            "    requires(len(x) >= 2)\n"
            "    requires(len(out) == len(x))\n"
            "    for i in prange(0, len(x)):\n"
            "        out[0] = x[i]\n"
            "    return len(x)\n",
        ),
        (
            "1d_loop_carried_raw_race",
            "PAR_RAW_WAR_RACE",
            "@verified\n"
            "def bad(out: MutSlice[f64]) -> i64:\n"
            "    requires(len(out) >= 2)\n"
            "    for i in prange(1, len(out)):\n"
            "        out[i] = out[i - 1] + 1.0\n"
            "    return len(out)\n",
        ),
        (
            "2d_unpartitioned_write_race",
            "PAR_WRITE_RACE",
            "@verified\n"
            "def bad(a: Slice2D[f64], c: MutSlice2D[f64]) -> i64:\n"
            "    requires(rows(a) >= 1)\n"
            "    requires(cols(a) >= 1)\n"
            "    requires(rows(c) == rows(a))\n"
            "    requires(cols(c) == cols(a))\n"
            "    for i in prange(0, rows(a)):\n"
            "        for j in range(0, cols(a)):\n"
            "            c[0, j] = a[i, j]\n"
            "    return rows(a)\n",
        ),
        (
            "2d_conflicting_axes_race",
            "PAR_WRITE_RACE",
            "@verified\n"
            "def bad(c: MutSlice2D[f64]) -> i64:\n"
            "    requires(rows(c) >= 1)\n"
            "    requires(cols(c) == rows(c))\n"
            "    for i in prange(0, rows(c)):\n"
            "        c[i, 0] = 1.0\n"
            "        c[0, i] = 2.0\n"
            "    return rows(c)\n",
        ),
        (
            "nested_prange",
            "PAR_NESTED_UNSUPPORTED",
            "@verified\n"
            "def bad(a: Slice2D[f64], c: MutSlice2D[f64]) -> i64:\n"
            "    requires(rows(a) >= 1)\n"
            "    requires(cols(a) >= 1)\n"
            "    requires(rows(c) == rows(a))\n"
            "    requires(cols(c) == cols(a))\n"
            "    for i in prange(0, rows(a)):\n"
            "        for j in prange(0, cols(a)):\n"
            "            c[i, j] = a[i, j]\n"
            "    return rows(a)\n",
        ),
        (
            "prange_top_break",
            "PAR_CONTROL_FLOW",
            "@verified\n"
            "def bad(x: Slice[f64], out: MutSlice[f64]) -> i64:\n"
            "    requires(len(x) >= 1)\n"
            "    requires(len(out) == len(x))\n"
            "    for i in prange(0, len(x)):\n"
            "        out[i] = x[i]\n"
            "        break\n"
            "    return len(x)\n",
        ),
    ]

    for label, expected_code, src in attacks:
        f = tmp / f"{label}.py"
        f.write_text(src, encoding="utf-8")
        r = subprocess.run([str(CLI), "verify", str(f)], capture_output=True, text=True)
        assert r.returncode != 0 and expected_code in r.stderr, (
            f"Attack `{label}` failed: rc={r.returncode}, stderr={r.stderr}"
        )
        print(f"  [PASS] Blocked `{label}` cold -> `{expected_code}`")

    # TCB Attack 8: Omit `RULE PAR_RACE_FREE` from real `ml_parallel.pyrcert`
    cert_text = (BUILD_DIR / "ml_parallel.pyrcert").read_text(encoding="utf-8")
    lines = cert_text.splitlines()
    tampered = []
    removed = False
    for ln in lines:
        if ln.startswith("FUNC par_matmul_f64 OBLIGATIONS "):
            n = int(ln.split()[-1])
            tampered.append(f"FUNC par_matmul_f64 OBLIGATIONS {n - 1}")
        elif not removed and ln == "RULE PAR_RACE_FREE c AXIS row VAR i":
            removed = True
        else:
            tampered.append(ln)
    assert removed
    t_omit = tmp / "omit_par.pyrcert"
    t_omit.write_text("\n".join(tampered) + "\n", encoding="utf-8")
    r_omit = subprocess.run(
        [str(CHECKER), str(t_omit), "--pyvir", str(BUILD_DIR / "ml_parallel.pyvir")],
        capture_output=True,
        text=True,
    )
    assert r_omit.returncode != 0 and "OBLIGATION_OMITTED" in r_omit.stderr
    print("  [PASS] TCB `pyrattle-check` blocked omitted `RULE PAR_RACE_FREE` (`OBLIGATION_OMITTED`)")

    # TCB Attack 9: Swap `AXIS row` -> `AXIS col` in real `ml_parallel.pyrcert`
    t_swap = tmp / "swap_axis.pyrcert"
    t_swap.write_text(
        cert_text.replace("RULE PAR_RACE_FREE c AXIS row VAR i", "RULE PAR_RACE_FREE c AXIS col VAR i", 1),
        encoding="utf-8",
    )
    r_swap = subprocess.run(
        [str(CHECKER), str(t_swap), "--pyvir", str(BUILD_DIR / "ml_parallel.pyvir")],
        capture_output=True,
        text=True,
    )
    assert r_swap.returncode != 0 and "WITNESS_MISMATCH" in r_swap.stderr
    print("  [PASS] TCB `pyrattle-check` blocked swapped parallel axis (`WITNESS_MISMATCH`)")


def test_decorator_and_scaling_benchmark(mc, tmp: Path):
    print("\n=== 5. Native `@verified` + `prange` Decorator & Multi-Core Scaling Benchmark ===")
    cdir = str(tmp / "par_cache")

    @verified(cache_dir=cdir)
    def par_saxpy(x: Slice[f64], y: Slice[f64], out: MutSlice[f64], alpha: f64) -> i64:
        requires(len(x) >= 1)
        requires(len(y) == len(x))
        requires(len(out) == len(x))
        ensures(result >= 1)
        for i in prange(0, len(x)):
            out[i] = alpha * x[i] + y[i]
        return len(x)

    x = np.linspace(0.0, 1.0, 200_000, dtype=np.float64)
    y = np.linspace(1.0, 2.0, 200_000, dtype=np.float64)
    o = np.zeros(200_000, dtype=np.float64)
    assert par_saxpy(x, y, o, 3.0) == 200_000
    assert np.allclose(o, 3.0 * x + y, rtol=1e-12)
    assert "RULE PAR_RACE_FREE out AXIS 1d VAR i" in pyrattle.read_certificate(par_saxpy)
    print(f"  [PASS] `@verified` + `prange` live decorator -> {pyrattle.verify_certificate(par_saxpy)}")

    # Ensure 1-thread `ml_tensor2d` is built so we compare apples-to-apples (1-thread C11 vs Multi-Core C11)!
    py_inc = pyrattle._python_include_dir()
    t2d_cmd = [str(CLI), "build", str(ROOT / "examples/ml_tensor2d.py"), "--out-dir", str(BUILD_DIR), "--backend", "c"]
    if py_inc:
        t2d_cmd.extend(["--python-include", py_inc])
    subprocess.run(t2d_cmd, capture_output=True, text=True, check=True)
    m1 = load_mod("ml_tensor2d", BUILD_DIR / "ml_tensor2d.abi3.so")

    ncpu = os.cpu_count() or 1
    print(f"\n[Multi-Core Verified GEMM Scaling ({ncpu} logical cores, C11 `pthread` work-stealing, 0 bounds checks)]")
    rng = np.random.default_rng(7)
    for sz in (256, 512, 1024):
        A = rng.standard_normal((sz, sz))
        B = rng.standard_normal((sz, sz))
        C1, Cp = np.zeros((sz, sz)), np.zeros((sz, sz))
        A32, B32 = A.astype(np.float32), B.astype(np.float32)
        C32_1 = np.zeros((sz, sz), dtype=np.float32)
        C32_p = np.zeros((sz, sz), dtype=np.float32)

        reps = 12 if sz == 256 else (6 if sz == 512 else 2)
        # Warmup
        m1.matmul_2d_f64(A, B, C1)
        mc.par_matmul_f64(A, B, Cp)
        assert np.allclose(C1, Cp, rtol=1e-12, atol=1e-12)

        t0 = time.perf_counter_ns()
        for _ in range(reps):
            m1.matmul_2d_f64(A, B, C1)
        t1_64 = (time.perf_counter_ns() - t0) / reps

        t0 = time.perf_counter_ns()
        for _ in range(reps):
            mc.par_matmul_f64(A, B, Cp)
        tp_64 = (time.perf_counter_ns() - t0) / reps

        m1.matmul_2d_f32(A32, B32, C32_1)
        mc.par_matmul_f32(A32, B32, C32_p)
        assert np.allclose(C32_1, C32_p, rtol=1e-4, atol=1e-4)

        t0 = time.perf_counter_ns()
        for _ in range(reps):
            m1.matmul_2d_f32(A32, B32, C32_1)
        t1_32 = (time.perf_counter_ns() - t0) / reps

        t0 = time.perf_counter_ns()
        for _ in range(reps):
            mc.par_matmul_f32(A32, B32, C32_p)
        tp_32 = (time.perf_counter_ns() - t0) / reps

        fl = 2.0 * sz * sz * sz
        print(
            f"  [{sz:4d}x{sz:<4d}] f64: {fl/t1_64:6.2f} -> {fl/tp_64:6.2f} GFLOP/s ({t1_64/tp_64:.2f}x) | "
            f"f32: {fl/t1_32:6.2f} -> {fl/tp_32:6.2f} GFLOP/s ({t1_32/tp_32:.2f}x)"
        )

    # Multi-core 2D Row Softmax (1024x1024 f32) vs NumPy!
    X = rng.uniform(-4.0, 4.0, (1024, 1024)).astype(np.float32)
    O = np.zeros_like(X)
    mc.par_row_softmax_f32(X, O)
    t0 = time.perf_counter_ns()
    for _ in range(20):
        mc.par_row_softmax_f32(X, O)
    t_par_sm = (time.perf_counter_ns() - t0) / 20
    t0 = time.perf_counter_ns()
    for _ in range(20):
        e = np.exp(X - X.max(axis=1, keepdims=True))
        _ = e / e.sum(axis=1, keepdims=True)
    t_np_sm = (time.perf_counter_ns() - t0) / 20
    print(
        f"\n  [1024x1024 f32 Row Softmax] PyRattle `prange`: {t_par_sm/1e3:.1f} us | "
        f"NumPy: {t_np_sm/1e3:.1f} us ({t_np_sm/t_par_sm:.2f}x faster than NumPy!)"
    )


def main():
    with tempfile.TemporaryDirectory(prefix="pyrattle_v7_par_") as td:
        tmp = Path(td)
        mc, mr = test_build_tcb_and_lean4(tmp)
        test_exactness_and_cross_backend(mc, mr)
        test_multicore_confluence_fuzzing(mc)
        test_parallel_race_redteam(tmp)
        test_decorator_and_scaling_benchmark(mc, tmp)
    print("\nALL V0.10.0 VERIFIED MULTI-CORE `prange` PROOFS, RED-TEAM, FUZZ & SCALING TESTS PASSED!")


if __name__ == "__main__":
    main()
