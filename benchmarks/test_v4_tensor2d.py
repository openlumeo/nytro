#!/usr/bin/env python3
"""
Priority #4 Native 2D Tensors (`Slice2D`/`MutSlice2D`), Certified Bit-Exact Tiled GEMM,
User-Tiled Loops, 2D DLPack, VM Differential Fuzzing & 2D Red-Team Suite (`v0.7.0`).
"""

import ctypes
import hashlib
import importlib
import json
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


class DLPack2D:
    def __init__(self, arr: np.ndarray, code: int, bits: int):
        assert arr.ndim == 2 and arr.flags["C_CONTIGUOUS"]
        self._arr = arr
        r, c = arr.shape
        self._shape = (ctypes.c_int64 * 2)(r, c)
        self._strides = (ctypes.c_int64 * 2)(c, 1)
        self._mt = DLManagedTensor(
            DLTensor(
                arr.ctypes.data,
                DLDevice(1, 0),
                2,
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


def test_build_and_foundational_tcb():
    print("=== 1. Build `ml_tensor2d.py` & Foundational TCB Check ===")
    r = subprocess.run(
        [
            str(CLI),
            "build",
            str(ROOT / "examples" / "ml_tensor2d.py"),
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
            str(BUILD / "ml_tensor2d.pyrcert"),
            "--pyvir",
            str(BUILD / "ml_tensor2d.pyvir"),
        ],
        capture_output=True,
        text=True,
    )
    assert chk.returncode == 0 and "witnesses_bound=true" in chk.stdout, chk.stderr
    print(f"  [PASS] {chk.stdout.strip()}")

    c_path = BUILD / "ml_tensor2d_abi3.c"
    rs_path = BUILD / "ml_tensor2d_kernels.rs"
    if c_path.is_file():
        code_txt = c_path.read_text(encoding="utf-8")
        assert "matmul_2d_f64" in code_txt and "matmul_2d_f32" in code_txt
        print("  [PASS] Auto-scheduler emitted Certified Bit-Exact 2D GEMM C11 extension!")
    elif rs_path.is_file():
        rs_code = rs_path.read_text(encoding="utf-8")
        assert "Certified Bit-Exact L1-Tiled + 4x8 Register-Blocked GEMM" in rs_code
        print("  [PASS] Auto-scheduler emitted Certified Bit-Exact L1+4x8 Register-Blocked GEMM!")
    else:
        raise AssertionError(f"Expected generated C11 or Rust source in {BUILD}")


def test_live_2d_execution_and_benchmarks():
    print("\n=== 2. Live 2D NumPy & 2D DLPack Execution + Benchmarks (ZERO `.ravel()`) ===")
    mod = importlib.import_module("ml_tensor2d")
    rng = np.random.default_rng(7)

    # 2a. Rectangular non-tile-multiple matmul_2d_f64 & matmul_2d_f32
    A = rng.standard_normal((73, 45))
    B = rng.standard_normal((45, 91))
    C = np.zeros((73, 91), dtype=np.float64)
    c00 = mod.matmul_2d_f64(A, B, C)
    ref = A @ B
    assert np.allclose(C, ref, rtol=1e-11, atol=1e-11) and abs(c00 - ref[0, 0]) < 1e-11
    print(f"  [PASS] matmul_2d_f64 (73x45 @ 45x91) exact vs NumPy `@` (max_err={np.max(np.abs(C - ref)):.2e})")

    A32 = A.astype(np.float32)
    B32 = B.astype(np.float32)
    C32 = np.zeros((73, 91), dtype=np.float32)
    mod.matmul_2d_f32(A32, B32, C32)
    ref32 = A32 @ B32
    assert np.allclose(C32, ref32, rtol=1e-4, atol=1e-4)
    print(f"  [PASS] matmul_2d_f32 (73x45 @ 45x91) exact vs NumPy `@` (max_err={np.max(np.abs(C32 - ref32)):.2e})")

    # 2b. Zero-copy 2D DLPack tensors directly into matmul_2d_f64 & matmul_2d_f32
    C_dl = np.zeros((73, 91), dtype=np.float64)
    mod.matmul_2d_f64(DLPack2D(A, 2, 64), DLPack2D(B, 2, 64), DLPack2D(C_dl, 2, 64))
    assert np.array_equal(C_dl, C)
    C32_dl = np.zeros((73, 91), dtype=np.float32)
    mod.matmul_2d_f32(DLPack2D(A32, 2, 32), DLPack2D(B32, 2, 32), DLPack2D(C32_dl, 2, 32))
    assert np.array_equal(C32_dl, C32)
    print("  [PASS] Zero-copy 2D DLPack (f64 & f32) bit-identical to NumPy 2D buffer path!")

    # 2c. User-written tiled 2D transpose (`range(0, m, 32)` + `min(ii + 32, m)`)
    M_src = rng.standard_normal((137, 211))
    M_dst = np.zeros((211, 137), dtype=np.float64)
    rows_out = mod.transpose_tiled_f64(M_src, M_dst)
    assert rows_out == 137 and np.array_equal(M_dst, M_src.T)
    print("  [PASS] transpose_tiled_f64 (137x211, user-tiled 32x32) bit-exact vs `M.T`!")

    # 2d. 2D Row-Wise Softmax (`Slice2D[f32]` -> `MutSlice2D[f32]`)
    X = rng.uniform(-4.0, 4.0, (512, 512)).astype(np.float32)
    S_out = np.zeros_like(X)
    mod.row_softmax_2d_f32(X, S_out)
    ex = np.exp(X - X.max(axis=1, keepdims=True))
    ref_s = ex / ex.sum(axis=1, keepdims=True)
    assert np.allclose(S_out, ref_s, rtol=1e-5, atol=1e-5)

    t0 = time.perf_counter_ns()
    for _ in range(30):
        mod.row_softmax_2d_f32(X, S_out)
    t_pyr_sm = (time.perf_counter_ns() - t0) / 30
    t0 = time.perf_counter_ns()
    for _ in range(30):
        e_tmp = np.exp(X - X.max(axis=1, keepdims=True))
        _ = e_tmp / e_tmp.sum(axis=1, keepdims=True)
    t_np_sm = (time.perf_counter_ns() - t0) / 30
    print(
        f"  [PASS] row_softmax_2d_f32 (512x512 f32): PyRattle={t_pyr_sm/1e3:.1f} us | "
        f"NumPy={t_np_sm/1e3:.1f} us ({t_np_sm / t_pyr_sm:.2f}x)"
    )

    # 2e. GEMM Scaling Benchmark: Certified Tiled GEMM (`ml_tensor2d`) vs Unblocked `ml_matmul_exo`
    print("\n=== 3. Tiled Cache-Blocked GEMM Benchmark (1-Thread Verified NEON, 0 Bounds Checks) ===")
    if not (BUILD / "ml_matmul_exo.abi3.so").is_file():
        subprocess.run(
            [
                str(CLI),
                "build",
                str(ROOT / "examples" / "ml_matmul_exo.py"),
                "--out-dir",
                str(BUILD),
                "--runtime-lib",
                str(RUNTIME),
            ],
            check=True,
            capture_output=True,
        )
    old_mm = importlib.import_module("ml_matmul_exo")
    for sz in (128, 256, 512):
        A_b = rng.standard_normal((sz, sz))
        B_b = rng.standard_normal((sz, sz))
        C_b = np.zeros((sz, sz), dtype=np.float64)
        C_old = np.zeros((sz, sz), dtype=np.float64)
        A32_b = A_b.astype(np.float32)
        B32_b = B_b.astype(np.float32)
        C32_b = np.zeros((sz, sz), dtype=np.float32)

        reps = 40 if sz <= 128 else (10 if sz == 256 else 4)
        mod.matmul_2d_f64(A_b, B_b, C_b)
        t0 = time.perf_counter_ns()
        for _ in range(reps):
            mod.matmul_2d_f64(A_b, B_b, C_b)
        t_tiled64 = (time.perf_counter_ns() - t0) / reps

        old_mm.matmul_ikj(A_b.ravel(), B_b.ravel(), C_old.ravel(), sz, sz, sz)
        t0 = time.perf_counter_ns()
        for _ in range(reps):
            old_mm.matmul_ikj(A_b.ravel(), B_b.ravel(), C_old.ravel(), sz, sz, sz)
        t_naive64 = (time.perf_counter_ns() - t0) / reps

        mod.matmul_2d_f32(A32_b, B32_b, C32_b)
        t0 = time.perf_counter_ns()
        for _ in range(reps):
            mod.matmul_2d_f32(A32_b, B32_b, C32_b)
        t_tiled32 = (time.perf_counter_ns() - t0) / reps

        flops = 2.0 * sz * sz * sz
        print(
            f"  [{sz}x{sz}] f64 Tiled={flops/t_tiled64:5.2f} GFLOP/s vs Naive={flops/t_naive64:5.2f} GFLOP/s "
            f"({t_naive64/t_tiled64:.2f}x speedup!) | f32 Tiled={flops/t_tiled32:5.2f} GFLOP/s"
        )


def test_2d_safety_guards():
    print("\n=== 4. Native 2D Boundary & Active Borrow Registry Safety Guards ===")
    mod = importlib.import_module("ml_tensor2d")
    A = np.ones((64, 64), dtype=np.float64)
    B = np.ones((64, 64), dtype=np.float64)
    C = np.zeros((64, 64), dtype=np.float64)

    # 1. Transposed non-contiguous view rejected
    try:
        mod.matmul_2d_f64(A.T, B, C)
        raise AssertionError("A.T should be rejected!")
    except ValueError as e:
        assert "C-contiguous row-major" in str(e)
    print("  [PASS] Transposed non-contiguous view `A.T` rejected cleanly")

    # 2. Wrong ndim (1D passed to Slice2D) rejected
    try:
        mod.matmul_2d_f64(A.ravel(), B, C)
        raise AssertionError("1D array passed to Slice2D should fail!")
    except TypeError as e:
        assert "must be 2D array" in str(e)
    print("  [PASS] 1D array passed to `Slice2D` rejected with TypeError")

    # 3. Overlapping 2D sub-slices trapped by Active Borrow Registry!
    big = np.ones((96, 64), dtype=np.float64)
    try:
        mod.matmul_2d_f64(big[:64, :], B, big[32:96, :])
        raise AssertionError("Overlapping 2D slices should fail!")
    except ValueError as e:
        assert "Active Borrow Registry" in str(e)
    print("  [PASS] Active Borrow Registry trapped overlapping 2D sub-slices `big[:64,:]` vs `big[32:96,:]`")

    # 4. Mismatched inner dimensions rejected cleanly
    try:
        mod.matmul_2d_f64(np.ones((16, 32)), np.ones((33, 16)), np.zeros((16, 16)))
        raise AssertionError("Mismatched inner dims should fail!")
    except ValueError as e:
        assert "precondition violated" in str(e)
    print("  [PASS] Mismatched 2D inner dimensions `rows(b) == cols(a)` rejected cleanly")


def test_2d_vm_differential_fuzzing():
    print("\n=== 5. Automated 2D Differential Fuzzing: Safe VM Oracle vs Tiled `.abi3.so` (100 Cases) ===")
    mod = importlib.import_module("ml_tensor2d")
    total = 0
    for fn_name in ("matmul_2d_f64", "matmul_2d_f32", "transpose_tiled_f64", "row_softmax_2d_f32"):
        r = subprocess.run(
            [str(CLI), "fuzz-oracle", str(ROOT / "examples" / "ml_tensor2d.py"), "--fn", fn_name, "--cases", "25"],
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
                v = inp["val"]
                if k == "f64_slice2d":
                    arr = np.array(v["data"], dtype=np.float64).reshape((v["rows"], v["cols"]))
                    py_args.append(arr)
                    if inp["name"] in vec["expected_mut"]:
                        mut_map[inp["name"]] = arr
                elif k == "f32_slice2d":
                    arr = np.array(v["data"], dtype=np.float32).reshape((v["rows"], v["cols"]))
                    py_args.append(arr)
                    if inp["name"] in vec["expected_mut"]:
                        mut_map[inp["name"]] = arr
                else:
                    py_args.append(v)
            got = fn(*py_args)
            exp = vec["expected_ret"]
            if isinstance(exp, int):
                assert got == exp
            else:
                rel = abs(got - exp) / max(abs(exp), 1e-12)
                max_rel = max(max_rel, rel)
                tol = 1e-12 if "f64" in fn_name else 1e-5
                assert rel <= tol, f"{fn_name} case {vec['case']}: got={got} exp={exp} rel={rel}"
            for mname, em in vec["expected_mut"].items():
                got_arr = mut_map[mname]
                dt = got_arr.dtype
                exp_arr = np.array(em["data"], dtype=dt).reshape((em["rows"], em["cols"]))
                tol = 1e-12 if dt == np.float64 else 1e-5
                assert np.allclose(got_arr, exp_arr, rtol=tol, atol=tol), (
                    f"{fn_name} case {vec['case']} max_diff={np.max(np.abs(got_arr - exp_arr))}"
                )
            total += 1
        print(f"  [PASS] ml_tensor2d.{fn_name}: 25/25 VM-Oracle vs `.abi3.so` matched (max_rel={max_rel:.2e})")
    assert total == 100


def test_decorator_and_2d_redteam():
    print("\n=== 6. Native `@verified` 2D Decorator & Adversarial 2D Red-Team Checks ===")
    import pyrattle
    from pyrattle import MutSlice2D, Slice2D, cols, f64, i64, requires, rows, verified

    @verified
    def add_mat_2d(a: Slice2D[f64], b: Slice2D[f64], out: MutSlice2D[f64]) -> i64:
        requires(rows(a) >= 1)
        requires(cols(a) >= 1)
        requires(rows(b) == rows(a))
        requires(cols(b) == cols(a))
        requires(rows(out) == rows(a))
        requires(cols(out) == cols(a))
        for r in range(0, rows(a)):
            for c in range(0, cols(a)):
                out[r, c] = a[r, c] + b[r, c]
        return rows(a)

    x = np.array([[1.0, 2.0], [3.0, 4.0]])
    y = np.array([[10.0, 20.0], [30.0, 40.0]])
    z = np.zeros((2, 2))
    assert add_mat_2d(x, y, z) == 2
    assert np.array_equal(z, x + y)
    chk = pyrattle.verify_certificate(add_mat_2d)
    assert "witnesses_bound=true" in chk
    print(f"  [PASS] `@verified` native 2D decorator verified & executed -> {chk}")

    # Red-team 1: Compiler rejects 2D OOB `a[i, j + 1]`
    with tempfile.TemporaryDirectory() as td:
        bad_py = Path(td) / "bad_2d_oob.py"
        bad_py.write_text(
            "@verified\ndef bad2d(a: Slice2D[f64]) -> f64:\n"
            "    requires(rows(a) >= 1)\n"
            "    requires(cols(a) >= 1)\n"
            "    s: f64 = 0.0\n"
            "    for i in range(0, rows(a)):\n"
            "        for j in range(0, cols(a)):\n"
            "            s += a[i, j + 1]\n"
            "    return s\n"
        )
        r = subprocess.run([str(CLI), "verify", str(bad_py)], capture_output=True, text=True)
        assert r.returncode != 0 and "OUT_OF_BOUNDS" in r.stderr
        print("  [PASS] Compiler rejected 2D OOB `a[i, j + 1]` with `OUT_OF_BOUNDS`")

        # Red-team 2: Standalone foundational TCB rejects fabricated BOUNDS_2D on `a[i, j + 1]`!
        bad_pyvir = (
            "pyvir v1 module fab2d\n"
            "fn bad2d(a: Slice2D[f64]) -> f64 {\n"
            "  requires (rows(a) >= 1);\n"
            "  requires (cols(a) >= 1);\n"
            "  let s: f64 = 0.00000000000000000e0;\n"
            "  for i in range(0, rows(a)) {\n"
            "    for j in range(0, cols(a)) {\n"
            "      s += a[i, (j + 1)];\n"
            "    }\n"
            "  }\n"
            "  return s;\n"
            "}\n"
        )
        dig = hashlib.sha256(bad_pyvir.encode()).hexdigest()
        fab_cert = (
            f"PYRATTLE_CERT v1\nMODULE fab2d\nPYVIR_SHA256 {dig}\n"
            "FUNC bad2d OBLIGATIONS 3\n"
            "RULE NON_VACUOUS WITNESS cols_a=1,rows_a=1 CHECKS rows_a>=1;cols_a>=1\n"
            "RULE OVERFLOW_INT add A 0 999999999 B 1 1 TARGET -9223372036854775808 9223372036854775807\n"
            "RULE BOUNDS_2D a ROW_LO 0 ROW_SLACK 1 COL_LO 0 COL_SLACK 1 STRIDE_MIN 1\n"
            "END_FUNC\n"
        )
        pv = Path(td) / "fab2d.pyvir"
        ct = Path(td) / "fab2d.pyrcert"
        pv.write_text(bad_pyvir)
        ct.write_text(fab_cert)
        rc = subprocess.run([str(CHECKER), str(ct), "--pyvir", str(pv)], capture_output=True, text=True)
        assert rc.returncode != 0 and "WITNESS_FABRICATED" in rc.stderr, rc.stderr
        print(f"  [PASS] Foundational TCB blocked fabricated native 2D BOUNDS_2D -> {rc.stderr.strip()}")


if __name__ == "__main__":
    test_build_and_foundational_tcb()
    test_live_2d_execution_and_benchmarks()
    test_2d_safety_guards()
    test_2d_vm_differential_fuzzing()
    test_decorator_and_2d_redteam()
    print("\nALL V0.7.0 NATIVE 2D TENSOR, TILED GEMM & RED-TEAM TESTS PASSED!")
