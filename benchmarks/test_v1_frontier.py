#!/usr/bin/env python3
"""Live Frontier Verification Suite:
1. 3-Way Differential Fuzzing (`PyVIR` safe VM Oracle vs compiled `.abi3.so` LLVM -O3 + Higham SIMD)
   across ALL 8 verified functions in all 4 everyday verticals (400 edge + random cases).
2. Zero-Copy DLPack (`__dlpack__` / `"dltensor"` PyCapsule) + Apache Arrow C Data Interface
   (`__arrow_c_array__` / `"arrow_schema"` + `"arrow_array"` PyCapsule) live execution +
   Active Borrow Registry aliasing protection.
3. PEP 740 / OCI-ORAS Proof-Carrying Bundle verification + 1-byte binary tamper detection.
"""

import ctypes
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD_DIR = os.path.join(ROOT, "build")
PYRATTLE_BIN = os.path.join(ROOT, "target", "release", "pyrattle")
CHECKER_BIN = os.path.join(ROOT, "target", "release", "pyrattle-check")
sys.path.insert(0, BUILD_DIR)


# --- 1. Automated Differential Fuzzing (PyVIR Safe VM Oracle vs Compiled Native .abi3.so) ---
def run_differential_fuzzing():
    print("=== 1. Automated Differential Fuzzing: Safe `PyVIR` VM Oracle vs Compiled `.abi3.so` ===")
    targets = [
        ("ml_kernels", "examples/ml_kernels.py", "rmsnorm", 50, 1e-11),
        ("ml_kernels", "examples/ml_kernels.py", "softmax", 50, 1e-11),
        ("data_pipelines", "examples/data_pipelines.py", "masked_prefix_sum", 50, 1e-11),
        ("data_pipelines", "examples/data_pipelines.py", "masked_weighted_sum", 50, 1e-11),
        ("finance_engine", "examples/finance_engine.py", "fixed_point_vwap", 50, 0.0),
        ("finance_engine", "examples/finance_engine.py", "orderbook_net_notional", 50, 0.0),
        ("parser_codecs", "examples/parser_codecs.py", "decode_varints", 50, 0.0),
        ("parser_codecs", "examples/parser_codecs.py", "decode_rle_block", 50, 0.0),
    ]

    total_cases = 0
    for mod_name, py_rel, fn_name, n_cases, f64_tol in targets:
        mod = importlib.import_module(mod_name)
        native_fn = getattr(mod, fn_name)

        res = subprocess.run(
            [PYRATTLE_BIN, "fuzz-oracle", os.path.join(ROOT, py_rel), "--fn", fn_name, "--cases", str(n_cases)],
            capture_output=True,
            text=True,
            check=True,
        )
        lines = [ln for ln in res.stdout.splitlines() if ln.strip()]
        assert len(lines) == n_cases

        max_err = 0.0
        for ln in lines:
            vec = json.loads(ln)
            call_args = []
            mut_arrays = {}
            for inp in vec["inputs"]:
                k = inp["kind"]
                v = inp["val"]
                if k == "f64_slice":
                    arr = np.array(v, dtype=np.float64)
                    call_args.append(arr)
                    if inp["name"] in vec["expected_mut"]:
                        mut_arrays[inp["name"]] = arr
                elif k == "i64_slice":
                    arr = np.array(v, dtype=np.int64)
                    call_args.append(arr)
                    if inp["name"] in vec["expected_mut"]:
                        mut_arrays[inp["name"]] = arr
                elif k == "u8_slice":
                    arr = np.array(v, dtype=np.uint8)
                    call_args.append(arr)
                    if inp["name"] in vec["expected_mut"]:
                        mut_arrays[inp["name"]] = arr
                elif k == "f64":
                    call_args.append(float(v))
                elif k in ("i64", "u8"):
                    call_args.append(int(v))
                elif k == "bool":
                    call_args.append(bool(v))

            got_ret = native_fn(*call_args)
            exp_ret = vec["expected_ret"]
            if f64_tol == 0.0:
                assert got_ret == exp_ret, f"{fn_name} case {vec['case']}: ret {got_ret} != {exp_ret}"
            else:
                denom = max(1.0, abs(exp_ret))
                rel = abs(got_ret - exp_ret) / denom
                max_err = max(max_err, rel)
                assert rel <= f64_tol, f"{fn_name} case {vec['case']}: rel_err={rel:.3e} > {f64_tol}"

            for mname, exp_slice in vec["expected_mut"].items():
                got_arr = mut_arrays[mname]
                if f64_tol == 0.0:
                    assert got_arr.tolist() == exp_slice, f"{fn_name} case {vec['case']}: mut `{mname}` mismatch"
                else:
                    exp_arr = np.array(exp_slice, dtype=np.float64)
                    diff = np.max(np.abs(got_arr - exp_arr) / np.maximum(1.0, np.abs(exp_arr)))
                    max_err = max(max_err, float(diff))
                    assert diff <= f64_tol, f"{fn_name} case {vec['case']}: mut `{mname}` diff={diff:.3e}"

        total_cases += n_cases
        mode = "BIT-EXACT" if f64_tol == 0.0 else f"max_rel_err={max_err:.2e} <= {f64_tol:.0e}"
        print(f"  [PASS] {mod_name}.{fn_name}: {n_cases}/{n_cases} VM-Oracle vs `.abi3.so` matched ({mode})")

    print(f"  Total differential fuzz cases passed: {total_cases}/{total_cases} (zero divergences!)\n")


# --- 2. Zero-Copy DLPack (`dltensor`) & Apache Arrow (`arrow_array`) PyCapsule Protocol ---
PyCapsule_New = ctypes.pythonapi.PyCapsule_New
PyCapsule_New.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
PyCapsule_New.restype = ctypes.py_object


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


class MockDLPackTensor:
    """Spec-compliant zero-copy DLPack CPU tensor exporter (no PEP 3118 buffer protocol!)."""

    def __init__(self, arr: np.ndarray):
        self._arr = arr  # keep backing buffer alive
        self._shape = (ctypes.c_int64 * 1)(len(arr))
        self._strides = (ctypes.c_int64 * 1)(1)
        code, bits = (2, 64) if arr.dtype == np.float64 else (0, 64) if arr.dtype == np.int64 else (1, 8)
        self._mt = DLManagedTensor(
            DLTensor(
                ctypes.c_void_p(arr.ctypes.data),
                DLDevice(1, 0),  # kDLCPU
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


class MockArrowArray:
    """Spec-compliant zero-copy Apache Arrow C Data Interface exporter (`__arrow_c_array__`)."""

    def __init__(self, arr: np.ndarray):
        self._arr = arr
        fmt = b"g" if arr.dtype == np.float64 else b"l" if arr.dtype == np.int64 else b"C"
        self._buffers = (ctypes.c_void_p * 2)(None, ctypes.c_void_p(arr.ctypes.data))
        self._schema = ArrowSchema(fmt, b"", None, 0, 0, None, None, None, None)
        self._array = ArrowArray(len(arr), 0, 0, 2, 0, self._buffers, None, None, None, None)

    def __arrow_c_array__(self):
        c_schema = PyCapsule_New(ctypes.byref(self._schema), b"arrow_schema", None)
        c_array = PyCapsule_New(ctypes.byref(self._array), b"arrow_array", None)
        return (c_schema, c_array)


def run_dlpack_and_arrow_tests():
    print("=== 2. Zero-Copy DLPack (`dltensor`) & Apache Arrow C Data Interface Tests ===")
    ml_kernels = importlib.import_module("ml_kernels")
    data_pipelines = importlib.import_module("data_pipelines")

    # 2a. Zero-copy DLPack tensors passed directly into compiled `ml_kernels.rmsnorm`!
    x_np = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    w_np = np.array([1.5, 0.5, 1.0, 2.0, 0.25], dtype=np.float64)
    o_np = np.zeros(5, dtype=np.float64)

    dl_x = MockDLPackTensor(x_np)
    dl_w = MockDLPackTensor(w_np)
    dl_o = MockDLPackTensor(o_np)

    inv = ml_kernels.rmsnorm(dl_x, dl_w, dl_o, 1e-6)
    ref_inv = 1.0 / np.sqrt(np.mean(x_np * x_np) + 1e-6)
    assert np.isclose(inv, ref_inv, rtol=1e-12)
    assert np.allclose(o_np, x_np * ref_inv * w_np, rtol=1e-12)
    print(f"  [PASS] Zero-copy DLPack (`__dlpack__`) -> `rmsnorm` executed in-place on raw tensor memory (inv={inv:.6f})")

    # 2b. Active Borrow Registry STILL protects DLPack tensors against read/write aliasing!
    try:
        ml_kernels.rmsnorm(dl_x, dl_w, dl_x, 1e-6)
        raise AssertionError("Expected Borrow Registry ValueError on aliased DLPack tensors!")
    except ValueError as e:
        print(f"  [PASS] Active Borrow Registry trapped aliased DLPack tensors: {e}")

    # 2c. Zero-copy Apache Arrow C Data Interface (`__arrow_c_array__`) -> `data_pipelines.masked_weighted_sum`!
    vals_np = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    wts_np = np.array([0.5, 1.0, 2.0, 0.25], dtype=np.float64)
    mask_np = np.array([1, 0, 1, 1], dtype=np.uint8)

    ar_vals = MockArrowArray(vals_np)
    ar_wts = MockArrowArray(wts_np)
    ar_mask = MockArrowArray(mask_np)

    total = data_pipelines.masked_weighted_sum(ar_vals, ar_wts, ar_mask)
    assert np.isclose(total, 10.0 * 0.5 + 30.0 * 2.0 + 40.0 * 0.25)
    print(f"  [PASS] Zero-copy Arrow PyCapsule (`__arrow_c_array__`) -> `masked_weighted_sum` = {total:.2f}")

    # 2d. Immutable Arrow array passed to `MutSlice` MUST be rejected cleanly!
    try:
        data_pipelines.masked_prefix_sum(ar_vals, ar_mask, ar_vals)
        raise AssertionError("Expected TypeError when passing immutable Arrow array to MutSlice!")
    except TypeError as e:
        print(f"  [PASS] Immutable Arrow array rejected for MutSlice cleanly: {e}\n")


# --- 3. PEP 740 / OCI-ORAS Proof-Carrying Bundle Verification + Binary Tamper Detection ---
def run_pep740_bundle_tests():
    print("=== 3. PEP 740 / OCI-ORAS Proof-Carrying Bundle & 1-Byte Tamper Detection ===")
    for m in ("ml_kernels", "data_pipelines", "finance_engine", "parser_codecs"):
        prefix = os.path.join(BUILD_DIR, m)
        b_res = subprocess.run([PYRATTLE_BIN, "bundle", prefix], capture_output=True, text=True, check=True)
        bundle_json = os.path.join(BUILD_DIR, f"{m}.pyrattle-bundle.json")
        v_res = subprocess.run(
            [CHECKER_BIN, "--bundle", bundle_json], capture_output=True, text=True, check=True
        )
        print(f"  [PASS] {v_res.stdout.strip()}")

    # Adversarial test: flip 1 single byte in compiled `.abi3.so` and verify offline bundle rejection!
    with tempfile.TemporaryDirectory() as tmp:
        for ext in (".abi3.so", ".pyrcert", ".pyvir", ".smt2", ".pyrattle-bundle.json"):
            shutil.copy2(os.path.join(BUILD_DIR, f"finance_engine{ext}"), os.path.join(tmp, f"finance_engine{ext}"))
        tampered_so = os.path.join(tmp, "finance_engine.abi3.so")
        data = bytearray(open(tampered_so, "rb").read())
        data[len(data) // 2] ^= 0x01  # flip 1 single bit inside the compiled binary!
        open(tampered_so, "wb").write(data)

        bad = subprocess.run(
            [CHECKER_BIN, "--bundle", os.path.join(tmp, "finance_engine.pyrattle-bundle.json")],
            capture_output=True,
            text=True,
        )
        assert bad.returncode != 0 and "BINARY TAMPERING DETECTED" in bad.stderr
        print(f"  [PASS] 1-bit binary tamper caught by `pyrattle-check --bundle`: {bad.stderr.strip()}")


if __name__ == "__main__":
    run_differential_fuzzing()
    run_dlpack_and_arrow_tests()
    run_pep740_bundle_tests()
    print("\nALL V1 FRONTIER CHECKS (400 DIFF-FUZZ CASES + DLPACK + ARROW + PEP 740 BUNDLES) PASSED!")
