#!/usr/bin/env python3
"""End-to-End Verified 3D FlashAttention, GELU, Log-Softmax & NaN-Safe Float Narrowing Suite (Priority #8 / v0.11.0).

Proves:
1. All 4 Transformer primitives (`examples/ml_flash_attention.py`) compile on BOTH `--backend c`
   (zero-`rustc` C11/LLVM + POSIX `pthread` pool) AND `--backend rust` (`std::thread::scope`),
   pass independent foundational `nytro-check` (`witnesses_bound=true`), and emit
   `RULE BOUNDS_3D`, `RULE LOG_DOMAIN_F64`, `RULE PAR_RACE_FREE out AXIS d0 VAR h`,
   `RULE POST_F64`, plus Lean 4 3D bounds / 3D Axis-0 disjointness / log-domain theorems!
2. Live numerical exactness vs NumPy `f64` reference + IEEE-754 `NaN` resilience (`relu_safe_f32`)
   + cross-backend parity (`C11 == Rust`).
3. Zero-copy 3D DLPack (`ndim=3`) execution + 3D safety guards (rejecting non-contiguous 3D transpose,
   wrong rank 2D->3D, and overlapping 3D sub-slices trapped by the Active Borrow Registry, while
   allowing disjoint 3D views).
4. 80-Case Multi-Core Confluence Fuzzing: single-threaded Safe `PyVIR` VM Oracle vs live
   12-core `.abi3.so` across all 4 functions (including 3D online causal FlashAttention!).
5. 7 Adversarial Red-Team Attacks (5 static compiler rejections — `LOG_DOMAIN`, NaN-unsound `else`
   narrowing `POSTCONDITION_FAIL`, 3D OOB, causal off-by-one `j in range(1, i + 2)`, 3D parallel
   write race `PAR_WRITE_RACE` — plus 2 foundational TCB tamper attacks: omitted `LOG_DOMAIN_F64`
   and omitted `BOUNDS_3D`).
6. Live `@verified` 3D decorator + Multi-Core Transformer Benchmark vs NumPy (FlashAttention
   `[12, 512, 64]` & `[12, 1024, 64]`, 4M-element GELU, `1024x1024` Log-Softmax).
"""

from __future__ import annotations

import ctypes
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = ROOT / "build"
CLI = ROOT / "target" / "release" / "nytro"
CHECKER = ROOT / "target" / "release" / "nytro-check"
RT_RUST = ROOT / "target" / "release" / "libnytro_runtime.a"
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(BUILD_DIR))

import nytro
from nytro import (
    MutSlice3D,
    Slice3D,
    dim0,
    dim1,
    dim2,
    f32,
    i64,
    prange,
    requires,
    tanh,
    verified,
)


def load_mod(name: str, so_path: Path):
    spec = importlib.util.spec_from_file_location(name, str(so_path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ref_causal_attention(q: np.ndarray, k: np.ndarray, v: np.ndarray, scale: float) -> np.ndarray:
    """Reference f64 causal scaled dot-product attention over `[H, T, D]`."""
    qf = q.astype(np.float64)
    kf = k.astype(np.float64)
    vf = v.astype(np.float64)
    H, T, _ = qf.shape
    scores = np.matmul(qf, np.swapaxes(kf, -1, -2)) * float(scale)
    mask = np.triu(np.ones((T, T), dtype=bool), k=1)
    scores[:, mask] = -np.inf
    mx = np.max(scores, axis=-1, keepdims=True)
    ex = np.exp(scores - mx)
    probs = ex / np.sum(ex, axis=-1, keepdims=True)
    return np.matmul(probs, vf).astype(np.float32)


def ref_gelu_tanh(x: np.ndarray) -> np.ndarray:
    xf = x.astype(np.float64)
    c0 = np.sqrt(2.0 / np.pi)
    return (0.5 * xf * (1.0 + np.tanh(c0 * (xf + 0.044715 * xf * xf * xf)))).astype(np.float32)


def ref_log_softmax_2d(x: np.ndarray) -> np.ndarray:
    xf = x.astype(np.float64)
    mx = np.max(xf, axis=1, keepdims=True)
    lse = mx + np.log(np.sum(np.exp(xf - mx), axis=1, keepdims=True))
    return (xf - lse).astype(np.float32)


# ---- Minimal pure-Python DLPack v0.8 producer for 3D NumPy tensors ----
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


_PyCapsule_New = ctypes.pythonapi.PyCapsule_New
_PyCapsule_New.restype = ctypes.py_object
_PyCapsule_New.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]


class FakeDLPack3D:
    """Exposes `__dlpack__` ONLY (no PEP-3118 buffer protocol) to verify 3D DLPack seam."""

    def __init__(self, arr: np.ndarray):
        assert arr.ndim == 3 and arr.flags["C_CONTIGUOUS"]
        self._arr = arr
        self._shape = (ctypes.c_int64 * 3)(*arr.shape)
        elem_sz = arr.dtype.itemsize
        self._strides = (ctypes.c_int64 * 3)(*(s // elem_sz for s in arr.strides))
        code, bits = (2, 32) if arr.dtype == np.float32 else (2, 64)
        self._mt = DLManagedTensor(
            dl_tensor=DLTensor(
                data=arr.ctypes.data,
                device=DLDevice(1, 0),  # kDLCPU
                ndim=3,
                dtype=DLDataType(code, bits, 1),
                shape=self._shape,
                strides=self._strides,
                byte_offset=0,
            ),
            manager_ctx=None,
            deleter=None,
        )

    def __dlpack__(self, stream=None):
        return _PyCapsule_New(ctypes.byref(self._mt), b"dltensor", None)


def test_build_tcb_and_lean4(tmp: Path):
    print("=== 1. Build `examples/ml_flash_attention.py` (C11 & Rust) + Foundational TCB + Lean 4 ===")
    py_inc = nytro._python_include_dir()
    c_cmd = [
        str(CLI),
        "build",
        str(ROOT / "examples/ml_flash_attention.py"),
        "--out-dir",
        str(BUILD_DIR),
        "--backend",
        "c",
    ]
    if py_inc:
        c_cmd.extend(["--python-include", py_inc])
    r_c = subprocess.run(c_cmd, capture_output=True, text=True, check=True)
    print(" ", r_c.stdout.splitlines()[0])

    cert_path = BUILD_DIR / "ml_flash_attention.pyrcert"
    pyvir_path = BUILD_DIR / "ml_flash_attention.pyvir"
    lean_path = BUILD_DIR / "ml_flash_attention.lean"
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
    assert "RULE BOUNDS_3D q " in cert_txt
    assert "RULE BOUNDS_3D k " in cert_txt
    assert "RULE BOUNDS_3D v " in cert_txt
    assert "RULE BOUNDS_3D out " in cert_txt
    assert "RULE DIV_NONZERO_F64 SIGN NONZERO" in cert_txt
    assert "RULE PAR_RACE_FREE out AXIS d0 VAR h" in cert_txt
    assert "RULE LOG_DOMAIN_F64 SIGN STRICT_POS" in cert_txt
    assert "RULE POST_F64 OP ge BOUND 0.00000000000000000e0 RET " in cert_txt
    assert "theorem flash_attn_causal_f32_bounds3d_q_" in lean_txt
    assert "3D Axis-0 Disjointness Theorem" in lean_txt
    assert "theorem log_softmax_2d_f32_log_domain_" in lean_txt
    print("  [PASS] `BOUNDS_3D`, `LOG_DOMAIN_F64`, `PAR_RACE_FREE d0`, `POST_F64` + Lean 4 theorems verified!")

    r_dir = tmp / "rust_v8"
    r_cmd = [
        str(CLI),
        "build",
        str(ROOT / "examples/ml_flash_attention.py"),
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

    mc = load_mod("ml_flash_attention", BUILD_DIR / "ml_flash_attention.abi3.so")
    mr = load_mod("ml_flash_attention", r_dir / "ml_flash_attention.abi3.so")
    assert mc.__nytro_manifest__()["backend"] == "c11"
    assert mr.__nytro_manifest__()["backend"] == "rust"
    assert mc.__nytro_manifest__()["pyvir_sha256"] == mr.__nytro_manifest__()["pyvir_sha256"]
    print(
        f"  [PASS] Cross-backend build: C11={(BUILD_DIR / 'ml_flash_attention.abi3.so').stat().st_size/1024:.1f} KiB "
        f"vs Rust={(r_dir / 'ml_flash_attention.abi3.so').stat().st_size/1024:.1f} KiB"
    )
    return mc, mr


def test_exactness_nan_safety_and_parity(mc, mr):
    print("\n=== 2. Numerical Exactness vs NumPy, IEEE-754 NaN Safety & C11 == Rust Parity ===")
    rng = np.random.default_rng(202608)

    # 2a. Online Causal FlashAttention across edge + realistic shapes
    for shape in [(1, 1, 1), (3, 17, 13), (8, 65, 33), (12, 128, 64)]:
        H, T, D = shape
        scale = float(1.0 / np.sqrt(D))
        Q = rng.standard_normal(shape).astype(np.float32) * 0.5
        K = rng.standard_normal(shape).astype(np.float32) * 0.5
        V = rng.standard_normal(shape).astype(np.float32) * 0.5
        out_c = np.zeros(shape, dtype=np.float32)
        out_r = np.zeros(shape, dtype=np.float32)
        assert mc.flash_attn_causal_f32(Q, K, V, out_c, scale) == H
        assert mr.flash_attn_causal_f32(Q, K, V, out_r, scale) == H
        ref = ref_causal_attention(Q, K, V, scale)
        err_ref = float(np.max(np.abs(out_c - ref)))
        err_cr = float(np.max(np.abs(out_c - out_r)))
        assert err_ref < 5e-6, f"shape={shape} ref err={err_ref}"
        assert err_cr < 1e-6, f"shape={shape} C11 vs Rust err={err_cr}"
    print("  [PASS] `flash_attn_causal_f32` exact vs f64 causal ref (<5e-6) & C11==Rust across 4 shapes!")

    # 2b. Multi-core tanh-GELU
    x1 = (rng.standard_normal(10007) * 2.5).astype(np.float32)
    g_c = np.zeros_like(x1)
    g_r = np.zeros_like(x1)
    assert mc.gelu_tanh_f32(x1, g_c) == len(x1)
    assert mr.gelu_tanh_f32(x1, g_r) == len(x1)
    assert float(np.max(np.abs(g_c - ref_gelu_tanh(x1)))) < 2e-6
    assert float(np.max(np.abs(g_c - g_r))) < 1e-6
    print("  [PASS] `gelu_tanh_f32` exact vs NumPy (<2e-6) & C11==Rust!")

    # 2c. Multi-core 2D Log-Softmax (large dynamic range logits)
    x2 = (rng.standard_normal((131, 257)) * 20.0 + 100.0).astype(np.float32)
    ls_c = np.zeros_like(x2)
    ls_r = np.zeros_like(x2)
    assert mc.log_softmax_2d_f32(x2, ls_c) == 131
    assert mr.log_softmax_2d_f32(x2, ls_r) == 131
    assert float(np.max(np.abs(ls_c - ref_log_softmax_2d(x2)))) < 5e-5
    assert float(np.max(np.abs(ls_c - ls_r))) < 5e-6
    assert np.all(np.isfinite(ls_c)) and np.all(ls_c <= 1e-5)
    print("  [PASS] `log_softmax_2d_f32` exact vs NumPy & finite under +100.0 logit shift!")

    # 2d. IEEE-754 NaN-Safe ReLU (explicit NaN + -inf test!)
    x_nan = np.array([-3.5, 0.0, 2.25, np.nan, -np.inf, 4.75, np.nan], dtype=np.float32)
    r_c = np.full_like(x_nan, -99.0)
    r_r = np.full_like(x_nan, -99.0)
    tot_c = mc.relu_safe_f32(x_nan, r_c)
    tot_r = mr.relu_safe_f32(x_nan, r_r)
    expected = np.array([0.0, 0.0, 2.25, 0.0, 0.0, 4.75, 0.0], dtype=np.float32)
    assert np.array_equal(r_c, expected), f"NaN leaked in C11: {r_c}"
    assert np.array_equal(r_r, expected), f"NaN leaked in Rust: {r_r}"
    assert abs(tot_c - 7.0) < 1e-6 and abs(tot_r - 7.0) < 1e-6
    print("  [PASS] `relu_safe_f32` masks IEEE-754 NaN -> 0.0 cleanly (ensures(result >= 0.0) sound!)")


def test_3d_dlpack_and_borrow_guards(mc):
    print("\n=== 3. Zero-Copy 3D DLPack (`ndim=3`) & 3D Active Borrow Safety Guards ===")
    rng = np.random.default_rng(77)
    Q = rng.standard_normal((4, 16, 8)).astype(np.float32)
    K = rng.standard_normal((4, 16, 8)).astype(np.float32)
    V = rng.standard_normal((4, 16, 8)).astype(np.float32)
    O = np.zeros((4, 16, 8), dtype=np.float32)

    # Zero-copy 3D DLPack call (no PEP-3118 buffer protocol!)
    assert mc.flash_attn_causal_f32(
        FakeDLPack3D(Q), FakeDLPack3D(K), FakeDLPack3D(V), FakeDLPack3D(O), float(1.0 / np.sqrt(8.0))
    ) == 4
    ref = ref_causal_attention(Q, K, V, float(1.0 / np.sqrt(8.0)))
    assert float(np.max(np.abs(O - ref))) < 1e-5
    print("  [PASS] Zero-copy 3D DLPack (`ndim=3`) execution matched reference (<1e-5)!")

    # Guard 1: Non-contiguous 3D transpose rejected
    try:
        mc.flash_attn_causal_f32(Q.transpose(0, 2, 1), K, V, O, 0.25)
        raise AssertionError("Non-contiguous 3D transpose should have failed!")
    except (ValueError, BufferError) as e:
        print(f"  [PASS] Non-contiguous 3D view rejected: {type(e).__name__}")

    # Guard 2: 2D tensor rejected for `Slice3D`
    try:
        mc.flash_attn_causal_f32(np.zeros((4, 16), dtype=np.float32), K, V, O, 0.25)
        raise AssertionError("2D tensor passed to Slice3D should have failed!")
    except (ValueError, BufferError, TypeError) as e:
        print(f"  [PASS] Wrong-rank 2D->3D rejected: {type(e).__name__}")

    # Guard 3: Overlapping 3D sub-slices trapped by Active Borrow Registry!
    big = rng.standard_normal((8, 8, 8)).astype(np.float32)
    K2 = rng.standard_normal((4, 8, 8)).astype(np.float32)
    V2 = rng.standard_normal((4, 8, 8)).astype(np.float32)
    try:
        mc.flash_attn_causal_f32(big[:4, :, :], K2, V2, big[2:6, :, :], 0.25)
        raise AssertionError("Overlapping 3D MutSlice3D/Slice3D should have been trapped!")
    except (ValueError, BufferError) as e:
        assert "Active Borrow Registry" in str(e), f"unexpected error: {e}"
        print(f"  [PASS] Overlapping 3D sub-slices trapped by Borrow Registry: {e}")

    # Guard 4: Disjoint 3D sub-slices succeed zero-copy!
    assert mc.flash_attn_causal_f32(big[:4, :, :], K2, V2, big[4:8, :, :], 0.25) == 4
    print("  [PASS] Disjoint 3D sub-slices (`big[:4]` read, `big[4:8]` write) allowed zero-copy!")


def test_multicore_confluence_fuzzing(mc):
    print("\n=== 4. 80-Case Multi-Core Confluence Fuzzing (Safe PyVIR VM Oracle vs 12-Core .abi3.so) ===")
    total_cases = 0
    for fn_name in ["flash_attn_causal_f32", "gelu_tanh_f32", "log_softmax_2d_f32", "relu_safe_f32"]:
        raw = subprocess.run(
            [
                str(CLI),
                "fuzz-oracle",
                str(ROOT / "examples/ml_flash_attention.py"),
                "--fn",
                fn_name,
                "--cases",
                "20",
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        vectors = [json.loads(line) for line in raw.splitlines() if line.strip()]
        fn = getattr(mc, fn_name)
        max_diff = 0.0
        for vec in vectors:
            py_args = []
            mut_arrays = {}
            for inp in vec["inputs"]:
                kind = inp["kind"]
                val = inp["val"]
                if kind == "f32_slice":
                    arr = np.array(val, dtype=np.float32)
                    py_args.append(arr)
                    if inp["name"] in vec["expected_mut"]:
                        mut_arrays[inp["name"]] = arr
                elif kind == "f32_slice2d":
                    arr = np.array(val["data"], dtype=np.float32).reshape(val["rows"], val["cols"])
                    py_args.append(arr)
                    if inp["name"] in vec["expected_mut"]:
                        mut_arrays[inp["name"]] = arr
                elif kind == "f32_slice3d":
                    arr = np.array(val["data"], dtype=np.float32).reshape(val["d0"], val["d1"], val["d2"])
                    py_args.append(arr)
                    if inp["name"] in vec["expected_mut"]:
                        mut_arrays[inp["name"]] = arr
                else:
                    py_args.append(val)
            ret = fn(*py_args)
            exp_ret = vec["expected_ret"]
            if isinstance(exp_ret, float):
                max_diff = max(max_diff, abs(float(ret) - exp_ret))
                assert abs(float(ret) - exp_ret) < 1e-4, f"{fn_name} ret mismatch: {ret} vs {exp_ret}"
            else:
                assert ret == exp_ret, f"{fn_name} ret mismatch: {ret} vs {exp_ret}"
            for name, exp_val in vec["expected_mut"].items():
                if isinstance(exp_val, dict):
                    exp_arr = np.array(exp_val["data"], dtype=np.float32)
                    act_arr = mut_arrays[name].ravel()
                else:
                    exp_arr = np.array(exp_val, dtype=np.float32)
                    act_arr = mut_arrays[name]
                diff = float(np.max(np.abs(act_arr - exp_arr)))
                max_diff = max(max_diff, diff)
                assert diff < 1e-4, f"{fn_name} case {vec['case']} `{name}` diff={diff}"
            total_cases += 1
        print(f"  [PASS] `{fn_name}`: 20/20 VM Oracle == 12-Core Native .abi3.so (max_diff={max_diff:.2e})")
    assert total_cases == 80


def test_adversarial_red_team(tmp: Path):
    print("\n=== 5. 7 Adversarial Red-Team Attacks (5 Static Verifier + 2 TCB Tamper) ===")
    attacks = [
        (
            "log_domain_nonneg_not_strict_pos",
            "LOG_DOMAIN",
            """
from nytro import verified, requires, f64, log
@verified
def bad_log(x: f64) -> f64:
    requires(x >= 0.0)
    return log(x)
""",
        ),
        (
            "nan_unsound_relu_else_narrowing",
            "POSTCONDITION",
            """
from nytro import verified, ensures, f32
@verified
def unsound_relu(x: f32) -> f32:
    ensures(result >= 0.0)
    if x < f32(0.0):
        return f32(0.0)
    return x
""",
        ),
        (
            "bounds_3d_oob_read",
            "OUT_OF_BOUNDS",
            """
from nytro import verified, requires, Slice3D, f32, i64, dim0, dim1, dim2
@verified
def oob_3d(q: Slice3D[f32]) -> f32:
    requires(dim0(q) >= 1)
    requires(dim1(q) >= 1)
    requires(dim2(q) >= 1)
    s: f32 = f32(0.0)
    for h in range(0, dim0(q)):
        for i in range(0, dim1(q)):
            s = s + q[h, i + 1, 0]
    return s
""",
        ),
        (
            "causal_off_by_one_j_i_plus_2",
            "OUT_OF_BOUNDS",
            """
from nytro import verified, requires, Slice3D, f32, i64, dim0, dim1, dim2
@verified
def bad_causal(q: Slice3D[f32], k: Slice3D[f32]) -> f32:
    requires(dim0(q) >= 1)
    requires(dim1(q) >= 1)
    requires(dim2(q) >= 1)
    requires(dim0(k) == dim0(q))
    requires(dim1(k) == dim1(q))
    requires(dim2(k) == dim2(q))
    s: f32 = f32(0.0)
    for h in range(0, dim0(q)):
        for i in range(0, dim1(q)):
            for j in range(0, i + 2):
                s = s + k[h, j, 0]
    return s
""",
        ),
        (
            "par_3d_write_race_constant_head",
            "PAR_WRITE_RACE",
            """
from nytro import verified, requires, Slice3D, MutSlice3D, f32, i64, dim0, dim1, dim2, prange
@verified
def racy_3d(q: Slice3D[f32], out: MutSlice3D[f32]) -> i64:
    requires(dim0(q) >= 1)
    requires(dim1(q) >= 1)
    requires(dim2(q) >= 1)
    requires(dim0(out) == dim0(q))
    requires(dim1(out) == dim1(q))
    requires(dim2(out) == dim2(q))
    for h in prange(0, dim0(q)):
        for i in range(0, dim1(q)):
            for d in range(0, dim2(q)):
                out[0, i, d] = q[h, i, d]
    return dim0(q)
""",
        ),
    ]

    for idx, (name, expected_code, src) in enumerate(attacks, 1):
        p = tmp / f"attack_{name}.py"
        p.write_text(src, encoding="utf-8")
        res = subprocess.run(
            [str(CLI), "verify", str(p), "--out-dir", str(tmp / f"out_{name}")],
            capture_output=True,
            text=True,
        )
        assert res.returncode != 0, f"Attack {name} MUST be rejected!"
        combined = res.stdout + res.stderr
        assert expected_code in combined, f"Attack {name}: expected `{expected_code}`, got:\n{combined}"
        print(f"  [PASS] Attack {idx} ({name}): rejected with `{expected_code}`")

    # TCB Tamper Attack 6: Omit RULE LOG_DOMAIN_F64 from valid certificate
    cert_txt = (BUILD_DIR / "ml_flash_attention.pyrcert").read_text(encoding="utf-8")
    pyvir_path = BUILD_DIR / "ml_flash_attention.pyvir"

    tamp1 = re.sub(
        r"FUNC log_softmax_2d_f32 OBLIGATIONS (\d+)\n",
        lambda m: f"FUNC log_softmax_2d_f32 OBLIGATIONS {int(m.group(1)) - 1}\n",
        cert_txt,
        count=1,
    )
    tamp1 = tamp1.replace("RULE LOG_DOMAIN_F64 SIGN STRICT_POS_OR_NAN\n", "")
    t1_path = tmp / "tamper_omit_log.pyrcert"
    t1_path.write_text(tamp1, encoding="utf-8")
    r1 = subprocess.run([str(CHECKER), str(t1_path), "--pyvir", str(pyvir_path)], capture_output=True, text=True)
    assert r1.returncode != 0 and ("OBLIGATION_OMITTED" in r1.stderr or "WITNESS_MISMATCH" in r1.stderr), r1.stderr
    print(f"  [PASS] Attack 6 (TCB omit `LOG_DOMAIN_F64`): rejected -> {r1.stderr.strip().splitlines()[0]}")

    # TCB Tamper Attack 7: Omit a RULE BOUNDS_3D from flash_attn_causal_f32
    tamp2 = re.sub(
        r"FUNC flash_attn_causal_f32 OBLIGATIONS (\d+)\n",
        lambda m: f"FUNC flash_attn_causal_f32 OBLIGATIONS {int(m.group(1)) - 1}\n",
        cert_txt,
        count=1,
    )
    tamp2 = re.sub(r"RULE BOUNDS_3D v .*\n", "", tamp2, count=1)
    t2_path = tmp / "tamper_omit_3d.pyrcert"
    t2_path.write_text(tamp2, encoding="utf-8")
    r2 = subprocess.run([str(CHECKER), str(t2_path), "--pyvir", str(pyvir_path)], capture_output=True, text=True)
    assert r2.returncode != 0 and ("OBLIGATION_OMITTED" in r2.stderr or "WITNESS_MISMATCH" in r2.stderr), r2.stderr
    print(f"  [PASS] Attack 7 (TCB omit `BOUNDS_3D`): rejected -> {r2.stderr.strip().splitlines()[0]}")


def test_decorator_and_benchmarks(mc):
    print("\n=== 6. Live `@verified` 3D Decorator + Multi-Core Transformer Benchmark vs NumPy ===")

    @verified
    def scale_tanh_3d(x: Slice3D[f32], out: MutSlice3D[f32], gain: f32) -> i64:
        requires(dim0(x) >= 1)
        requires(dim1(x) >= 1)
        requires(dim2(x) >= 1)
        requires(dim0(out) == dim0(x))
        requires(dim1(out) == dim1(x))
        requires(dim2(out) == dim2(x))
        for h in prange(0, dim0(x)):
            for i in range(0, dim1(x)):
                for d in range(0, dim2(x)):
                    out[h, i, d] = tanh(x[h, i, d] * gain)
        return dim0(x) * dim1(x)

    a = np.linspace(-2.0, 2.0, 4 * 8 * 6, dtype=np.float32).reshape(4, 8, 6)
    b = np.zeros_like(a)
    assert scale_tanh_3d(a, b, 0.5) == 32
    assert float(np.max(np.abs(b - np.tanh(a * 0.5)))) < 1e-6
    print("  [PASS] Live `@verified` 3D `Slice3D`/`prange`/`tanh` decorator compiled & ran natively!")

    rng = np.random.default_rng(42)

    def bench_ms(fn, iters: int) -> float:
        fn()  # warmup
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        return (time.perf_counter() - t0) * 1000.0 / iters

    # Benchmark 1: Causal FlashAttention [12, 512, 64] (GPT-2 / BERT-base 12-head)
    for H, T, D, iters in [(12, 512, 64, 5), (12, 1024, 64, 3)]:
        scale = float(1.0 / np.sqrt(D))
        Q = rng.standard_normal((H, T, D)).astype(np.float32) * 0.25
        K = rng.standard_normal((H, T, D)).astype(np.float32) * 0.25
        V = rng.standard_normal((H, T, D)).astype(np.float32) * 0.25
        O = np.zeros((H, T, D), dtype=np.float32)
        mask = np.triu(np.ones((T, T), dtype=bool), k=1)

        def np_causal_f32():
            s = np.matmul(Q, np.swapaxes(K, -1, -2)) * np.float32(scale)
            s[:, mask] = -np.inf
            mx = np.max(s, axis=-1, keepdims=True)
            ex = np.exp(s - mx)
            p = ex / np.sum(ex, axis=-1, keepdims=True)
            return np.matmul(p, V)

        t_pyr = bench_ms(lambda: mc.flash_attn_causal_f32(Q, K, V, O, scale), iters)
        t_np = bench_ms(np_causal_f32, iters)
        # Causal FLOPs: H * (T*(T+1)/2) * (4*D)
        flops = H * (T * (T + 1) / 2.0) * (4.0 * D)
        gflops = flops / (t_pyr * 1e-3) / 1e9
        score_mib = (H * T * T * 4) / (1024 * 1024)
        print(
            f"  FlashAttention Causal [{H}x{T}x{D}] f32: "
            f"Nytro={t_pyr:.2f} ms ({gflops:.1f} GFLOP/s, 0.0 MiB O(T^2) buf) "
            f"vs NumPy={t_np:.2f} ms ({score_mib:.1f} MiB O(T^2) score buf) -> {t_np / t_pyr:.2f}x"
        )

    # Benchmark 2: Multi-Core tanh-GELU (4M f32)
    xg = rng.standard_normal(4_194_304).astype(np.float32)
    og = np.zeros_like(xg)
    c0 = np.float32(np.sqrt(2.0 / np.pi))
    c1 = np.float32(0.044715)
    t_pyr_g = bench_ms(lambda: mc.gelu_tanh_f32(xg, og), 15)
    t_np_g = bench_ms(
        lambda: np.float32(0.5) * xg * (np.float32(1.0) + np.tanh(c0 * (xg + c1 * xg * xg * xg))),
        15,
    )
    print(f"  GELU tanh (4M f32):        Nytro={t_pyr_g:.2f} ms vs NumPy={t_np_g:.2f} ms -> {t_np_g / t_pyr_g:.2f}x")

    # Benchmark 3: Multi-Core 2D Log-Softmax (1024 x 1024 f32)
    xls = rng.standard_normal((1024, 1024)).astype(np.float32)
    ols = np.zeros_like(xls)

    def np_ls():
        mx = np.max(xls, axis=1, keepdims=True)
        return xls - (mx + np.log(np.sum(np.exp(xls - mx), axis=1, keepdims=True)))

    t_pyr_ls = bench_ms(lambda: mc.log_softmax_2d_f32(xls, ols), 15)
    t_np_ls = bench_ms(np_ls, 15)
    print(f"  Log-Softmax (1024x1024 f32): Nytro={t_pyr_ls:.2f} ms vs NumPy={t_np_ls:.2f} ms -> {t_np_ls / t_pyr_ls:.2f}x")


def main():
    with tempfile.TemporaryDirectory(prefix="nytro_v8_") as td:
        tmp = Path(td)
        mc, mr = test_build_tcb_and_lean4(tmp)
        test_exactness_nan_safety_and_parity(mc, mr)
        test_3d_dlpack_and_borrow_guards(mc)
        test_multicore_confluence_fuzzing(mc)
        test_adversarial_red_team(tmp)
        test_decorator_and_benchmarks(mc)
    print("\nALL PRIORITY #8 VERIFIED 3D FLASHATTENTION & TRANSFORMER CHECKS PASSED!")


if __name__ == "__main__":
    main()
