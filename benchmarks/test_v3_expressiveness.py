#!/usr/bin/env python3
"""
Priority #3 Everyday Python Expressiveness, f32/i32, Helper Inlining & Packaging Test Suite (`v0.6.0`).

Verifies end-to-end:
1. Build & Foundational TCB Check (`witnesses_bound=true`) of `examples/ml_f32_helpers.py`
   (native `f32`/`i32` slices, `elif`, `continue`, `pass`, chained comparisons, backslash &
   multi-line expressions, `accum[i] += ...`, and verified helper inlining).
2. Exactness & performance vs NumPy `float32` / `int32` + `all_in` `i32` boundary guard +
   Active Borrow Registry aliasing trap on `f32`/`i32` + scalar `i32` overflow rejection.
3. Zero-copy DLPack `float32`/`int32` + Apache Arrow `'f'`/`'i'` PyCapsules.
4. Automated 150-case Safe `PyVIR` VM Oracle differential fuzzing on `f32` & `i32` kernels.
5. Native `import pyrattle` `@verified` auto-discovery of referenced `@verified` helper functions.
6. Soundness rejections: recursive helpers (`RECURSIVE_CALL`) and div-by-zero inside helpers.
7. Clean packaging & console script entrypoints (`pyproject.toml`, `pyrattle._cli`).
"""

import ctypes
import importlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CLI = ROOT / "target" / "release" / "pyrattle"
CHECKER = ROOT / "target" / "release" / "pyrattle-check"
RUNTIME = ROOT / "target" / "release" / "libpyrattle_runtime.a"
BUILD = ROOT / "build"

sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(BUILD))

# ---------------------------------------------------------------------------
# Minimal DLPack / Arrow capsule builders for float32 & int32 zero-copy tests
# ---------------------------------------------------------------------------
PyCapsule_New = ctypes.pythonapi.PyCapsule_New
PyCapsule_New.restype = ctypes.py_object
PyCapsule_New.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]


class DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]


class DLDataType(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]


class DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", DLDevice),
        ("ndim", ctypes.c_int32),
        ("dtype", DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


class DLManagedTensor(ctypes.Structure):
    _fields_ = [
        ("dl_tensor", DLTensor),
        ("manager_ctx", ctypes.c_void_p),
        ("deleter", ctypes.c_void_p),
    ]


class DLPackView:
    def __init__(self, arr: np.ndarray, code: int, bits: int):
        self._arr = arr
        self._shape = (ctypes.c_int64 * 1)(arr.shape[0])
        self._strides = (ctypes.c_int64 * 1)(1)
        self._mt = DLManagedTensor(
            DLTensor(
                arr.ctypes.data,
                DLDevice(1, 0),
                1,
                DLDataType(code, bits, 1),
                self._shape,
                self._strides,
                0,
            ),
            None,
            None,
        )

    def __dlpack__(self):
        return PyCapsule_New(ctypes.byref(self._mt), b"dltensor", None)


class ArrowSchema(ctypes.Structure):
    _fields_ = [
        ("format", ctypes.c_char_p),
        ("name", ctypes.c_char_p),
        ("metadata", ctypes.c_char_p),
        ("flags", ctypes.c_int64),
        ("n_children", ctypes.c_int64),
        ("children", ctypes.c_void_p),
        ("dictionary", ctypes.c_void_p),
        ("release", ctypes.c_void_p),
        ("private_data", ctypes.c_void_p),
    ]


class ArrowArray(ctypes.Structure):
    _fields_ = [
        ("length", ctypes.c_int64),
        ("null_count", ctypes.c_int64),
        ("offset", ctypes.c_int64),
        ("n_buffers", ctypes.c_int64),
        ("n_children", ctypes.c_int64),
        ("buffers", ctypes.POINTER(ctypes.c_void_p)),
        ("children", ctypes.c_void_p),
        ("dictionary", ctypes.c_void_p),
        ("release", ctypes.c_void_p),
        ("private_data", ctypes.c_void_p),
    ]


class ArrowView:
    def __init__(self, arr: np.ndarray, fmt: bytes):
        self._arr = arr
        self._bufs = (ctypes.c_void_p * 2)(None, arr.ctypes.data)
        self._schema = ArrowSchema(fmt, b"col", None, 0, 0, None, None, None, None)
        self._array = ArrowArray(arr.shape[0], 0, 0, 2, 0, self._bufs, None, None, None, None)

    def __arrow_c_array__(self):
        return (
            PyCapsule_New(ctypes.byref(self._schema), b"arrow_schema", None),
            PyCapsule_New(ctypes.byref(self._array), b"arrow_array", None),
        )


def test_build_and_tcb_check():
    print("=== 1. Build `ml_f32_helpers.py` & Foundational TCB Check ===")
    r = subprocess.run(
        [
            str(CLI),
            "build",
            str(ROOT / "examples" / "ml_f32_helpers.py"),
            "--out-dir",
            str(BUILD),
            "--runtime-lib",
            str(RUNTIME),
        ],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, f"build failed:\n{r.stdout}\n{r.stderr}"
    print(f"  [PASS] {r.stdout.splitlines()[0]}")

    chk = subprocess.run(
        [
            str(CHECKER),
            str(BUILD / "ml_f32_helpers.pyrcert"),
            "--pyvir",
            str(BUILD / "ml_f32_helpers.pyvir"),
        ],
        capture_output=True,
        text=True,
    )
    assert chk.returncode == 0 and "witnesses_bound=true" in chk.stdout, chk.stderr
    print(f"  [PASS] {chk.stdout.strip()}")


def test_live_f32_and_i32_execution():
    print("\n=== 2. Live NumPy f32/i32 Execution, Safety Guards & Benchmarks ===")
    mod = importlib.import_module("ml_f32_helpers")

    # 2a. swiglu_clamped_f32 (silu_f32 + clamp_f32 inlined!)
    rng = np.random.default_rng(42)
    gate = rng.uniform(-5.0, 5.0, 65536).astype(np.float32)
    up = rng.uniform(-3.0, 3.0, 65536).astype(np.float32)
    out = np.zeros_like(gate)
    n = mod.swiglu_clamped_f32(gate, up, out, 2.5)
    assert n == 65536
    ref = np.clip((gate / (np.float32(1.0) + np.exp(-gate))) * up, np.float32(-2.5), np.float32(2.5))
    assert np.allclose(out, ref, rtol=1e-5, atol=1e-6), f"max diff={np.max(np.abs(out - ref))}"
    print(f"  [PASS] swiglu_clamped_f32 exact vs NumPy float32 (max_err={np.max(np.abs(out - ref)):.2e})")

    # 2b. rmsnorm_f32 benchmark vs NumPy float32
    x = rng.uniform(-2.0, 2.0, 65536).astype(np.float32)
    w = rng.uniform(0.5, 1.5, 65536).astype(np.float32)
    y = np.zeros_like(x)
    inv = mod.rmsnorm_f32(x, w, y, 1e-5)
    ref_inv = np.float32(1.0 / np.sqrt(np.mean(x.astype(np.float64) ** 2) + 1e-5))
    ref_y = x * ref_inv * w
    assert np.allclose(y, ref_y, rtol=1e-5, atol=1e-6)

    iters = 200
    t0 = time.perf_counter()
    for _ in range(iters):
        mod.rmsnorm_f32(x, w, y, 1e-5)
    t_pyr = (time.perf_counter() - t0) * 1e6 / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        r_inv = np.float32(1.0 / np.sqrt(np.mean(x * x) + np.float32(1e-5)))
        _ = x * r_inv * w
    t_np = (time.perf_counter() - t0) * 1e6 / iters
    print(
        f"  [PASS] rmsnorm_f32 (N=65,536 f32, Higham f64 SIMD): PyRattle={t_pyr:.2f} us | "
        f"NumPy={t_np:.2f} us ({t_np / t_pyr:.2f}x)"
    )

    # 2c. book_mark_i32 (i32 slices + elif helper + chained cmp + continue + accum[i] += ...)
    px = np.array([1000, 5000, 25000, 80000], dtype=np.int32)
    qty = np.array([0, 10, 100, 50], dtype=np.int32)
    accum = np.array([10, 20, 30, 40], dtype=np.int32)
    fee = mod.book_mark_i32(px, qty, accum, 5)
    # idx 0: qty==0 -> skipped (continue); accum[0]=10
    # idx 1: notional=50,000 -> tier=10, bps=15 -> fee=75; accum[1]=95
    # idx 2: notional=2,500,000 -> tier=2, bps=7 -> fee=1750; accum[2]=1780
    # idx 3: notional=4,000,000 -> tier=2, bps=7 -> fee=2800; accum[3]=2840
    assert fee == 75 + 1750 + 2800, f"got fee={fee}"
    assert np.array_equal(accum, np.array([10, 95, 1780, 2840], dtype=np.int32))
    print(f"  [PASS] book_mark_i32 bit-exact (total_fee={fee}, accum={accum.tolist()})")

    # 2d. Safety guards: aliasing on f32, all_in on i32, chained cmp on base_bps, i32 overflow
    try:
        mod.swiglu_clamped_f32(gate, up, gate, 2.5)
        raise AssertionError("f32 aliasing should fail!")
    except ValueError as e:
        assert "Active Borrow Registry" in str(e)
    print("  [PASS] Active Borrow Registry trapped aliased f32 buffer")

    bad_px = np.array([200000], dtype=np.int32)
    try:
        mod.book_mark_i32(bad_px, np.array([1], dtype=np.int32), np.array([0], dtype=np.int32), 5)
        raise AssertionError("i32 all_in violation should fail!")
    except ValueError as e:
        assert "all_in(px" in str(e)
    print("  [PASS] Branchless i32 `all_in` boundary guard rejected out-of-range tick")

    try:
        mod.book_mark_i32(px, qty, accum, 999)
        raise AssertionError("chained requires(0 <= base_bps <= 500) should fail!")
    except ValueError as e:
        assert "precondition violated" in str(e)
    print("  [PASS] Chained precondition `0 <= base_bps <= 500` enforced at Python boundary")

    try:
        mod.book_mark_i32(px, qty, accum, 3_000_000_000)
        raise AssertionError("scalar i32 overflow should fail!")
    except ValueError as e:
        assert "i32 out of range" in str(e)
    print("  [PASS] Scalar `i32` boundary overflow rejected cleanly")

    # 2e. Zero-copy DLPack f32/i32 & Arrow 'f'/'i' PyCapsules
    print("\n=== 3. Zero-Copy DLPack & Arrow PyCapsules for `f32` and `i32` ===")
    g_small = np.array([-2.0, 0.5, 3.0, 4.0], dtype=np.float32)
    u_small = np.array([1.0, 2.0, 1.5, 2.0], dtype=np.float32)
    o_small = np.zeros(4, dtype=np.float32)
    mod.swiglu_clamped_f32(
        DLPackView(g_small, 2, 32),
        ArrowView(u_small, b"f"),
        DLPackView(o_small, 2, 32),
        2.0,
    )
    ref_small = np.clip(
        (g_small / (np.float32(1.0) + np.exp(-g_small))) * u_small,
        np.float32(-2.0),
        np.float32(2.0),
    )
    assert np.allclose(o_small, ref_small, rtol=1e-5)
    print(f"  [PASS] Zero-copy DLPack float32 + Arrow `f` -> swiglu_clamped_f32 exact ({o_small.round(3).tolist()})")

    acc2 = np.array([10, 20, 30, 40], dtype=np.int32)
    fee2 = mod.book_mark_i32(ArrowView(px, b"i"), DLPackView(qty, 0, 32), DLPackView(acc2, 0, 32), 5)
    assert fee2 == fee and np.array_equal(acc2, accum)
    print(f"  [PASS] Zero-copy Arrow `i` + DLPack int32 -> book_mark_i32 bit-exact (fee={fee2})")


def test_vm_differential_fuzzing():
    print("\n=== 4. Automated Differential Fuzzing: Safe VM Oracle vs `.abi3.so` (150 Cases) ===")
    mod = importlib.import_module("ml_f32_helpers")
    total = 0
    for fn_name in ("swiglu_clamped_f32", "rmsnorm_f32", "book_mark_i32"):
        r = subprocess.run(
            [str(CLI), "fuzz-oracle", str(ROOT / "examples" / "ml_f32_helpers.py"), "--fn", fn_name, "--cases", "50"],
            capture_output=True,
            text=True,
            check=True,
        )
        fn = getattr(mod, fn_name)
        max_rel = 0.0
        for line in r.stdout.splitlines():
            vec = json.loads(line)
            py_args = []
            mut_map = {}
            for inp in vec["inputs"]:
                k = inp["kind"]
                if k == "f32_slice":
                    arr = np.array(inp["val"], dtype=np.float32)
                    py_args.append(arr)
                    if inp["name"] in vec["expected_mut"]:
                        mut_map[inp["name"]] = arr
                elif k == "i32_slice":
                    arr = np.array(inp["val"], dtype=np.int32)
                    py_args.append(arr)
                    if inp["name"] in vec["expected_mut"]:
                        mut_map[inp["name"]] = arr
                elif k == "f32":
                    py_args.append(float(inp["val"]))
                elif k == "i32":
                    py_args.append(int(inp["val"]))
                else:
                    py_args.append(inp["val"])
            got = fn(*py_args)
            exp = vec["expected_ret"]
            if isinstance(exp, int):
                assert got == exp, f"{fn_name} case {vec['case']}: got {got} != {exp}"
            else:
                rel = abs(got - exp) / max(abs(exp), 1e-12)
                max_rel = max(max_rel, rel)
                assert rel < 1e-5, f"{fn_name} case {vec['case']}: got {got} != {exp} (rel={rel})"
            for mname, exp_arr in vec["expected_mut"].items():
                got_arr = mut_map[mname]
                if got_arr.dtype == np.int32:
                    assert np.array_equal(got_arr, np.array(exp_arr, dtype=np.int32))
                else:
                    ea = np.array(exp_arr, dtype=np.float32)
                    assert np.allclose(got_arr, ea, rtol=1e-5, atol=1e-5)
            total += 1
        print(f"  [PASS] ml_f32_helpers.{fn_name}: 50/50 VM-Oracle vs `.abi3.so` matched (max_rel={max_rel:.2e})")
    assert total == 150


def test_python_decorator_auto_helpers_and_negative_cases():
    print("\n=== 5. Native `import pyrattle` Auto-Helper Discovery & Negative Soundness Checks ===")
    import pyrattle
    from pyrattle import MutSlice, Slice, VerificationError, ensures, exp, f32, i64, requires, verified

    @verified
    def my_silu(x: f32) -> f32:
        return x / (f32(1.0) + exp(-x))

    @verified
    def my_clip(x: f32, lim: f32) -> f32:
        if x < -lim:
            return -lim
        elif x > lim:
            return lim
        else:
            return x

    # Auto-discovers `my_silu` & `my_clip` from closure/globals with ZERO boilerplate!
    @verified
    def fused_act_f32(x: Slice[f32], out: MutSlice[f32], lim: f32) -> i64:
        requires(len(x) >= 1)
        requires(len(out) == len(x))
        requires(lim > 0.0)
        ensures(result >= 1)
        for i in range(0, len(x)):
            out[i] = my_clip(my_silu(x[i]), lim)
        return len(x)

    arr = np.array([-3.0, 0.0, 2.0, 5.0], dtype=np.float32)
    out = np.zeros(4, dtype=np.float32)
    cnt = fused_act_f32(arr, out, 1.5)
    assert cnt == 4
    ref = np.clip(arr / (np.float32(1.0) + np.exp(-arr)), np.float32(-1.5), np.float32(1.5))
    assert np.allclose(out, ref, rtol=1e-5)
    chk = pyrattle.verify_certificate(fused_act_f32)
    assert "witnesses_bound=true" in chk
    print(f"  [PASS] `@verified` auto-discovered & inlined `my_silu` + `my_clip` -> {chk}")

    # Negative 1: Recursive helper rejected cold (`RECURSIVE_CALL`)
    with tempfile.TemporaryDirectory() as td:
        rec_py = Path(td) / "rec.py"
        rec_py.write_text(
            "@verified\ndef f(x: i64) -> i64:\n    return f(x)\n"
        )
        r_rec = subprocess.run([str(CLI), "verify", str(rec_py)], capture_output=True, text=True)
        assert r_rec.returncode != 0 and "RECURSIVE_CALL" in r_rec.stderr
        print(f"  [PASS] Recursive helper rejected: {r_rec.stderr.strip().splitlines()[-1]}")

        # Negative 2: Buggy helper (div-by-zero inside helper!) caught under caller context!
        bad_h = Path(td) / "bad_helper.py"
        bad_h.write_text(
            "@verified\ndef unsafe_inv(x: f32) -> f32:\n"
            "    return f32(1.0) / x\n\n"
            "@verified\ndef caller(a: Slice[f32], out: MutSlice[f32]) -> i64:\n"
            "    requires(len(a) >= 1)\n"
            "    requires(len(out) == len(a))\n"
            "    for i in range(0, len(a)):\n"
            "        out[i] = unsafe_inv(a[i])\n"
            "    return len(a)\n"
        )
        r_bh = subprocess.run([str(CLI), "verify", str(bad_h)], capture_output=True, text=True)
        assert r_bh.returncode != 0 and "DIV_BY_ZERO" in r_bh.stderr
        print("  [PASS] Unsafe division inside inlined helper caught (`DIV_BY_ZERO`)")

    # Packaging & CLI entrypoint check
    print("\n=== 6. Packaging (`pyproject.toml` + `pyrattle._cli`) Check ===")
    import pyrattle._cli as cli_mod

    assert tuple(int(x) for x in pyrattle.__version__.split(".")) >= (0, 6, 0)
    assert Path(pyrattle._bin_path("pyrattle")).is_file()
    assert Path(pyrattle._bin_path("pyrattle-check")).is_file()
    assert Path(pyrattle._bin_path("pyrattle-mcp")).is_file()
    assert Path(pyrattle._runtime_lib_path()).is_file()
    assert callable(cli_mod.main_cli) and callable(cli_mod.main_check) and callable(cli_mod.main_mcp)
    print(f"  [PASS] pyrattle v{pyrattle.__version__} package, binaries & CLI entrypoints verified")


if __name__ == "__main__":
    test_build_and_tcb_check()
    test_live_f32_and_i32_execution()
    test_vm_differential_fuzzing()
    test_python_decorator_auto_helpers_and_negative_cases()
    print("\nALL V0.6.0 EXPRESSIVENESS, F32/I32, AUTO-HELPER & PACKAGING TESTS PASSED!")
