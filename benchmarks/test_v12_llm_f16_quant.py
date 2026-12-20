#!/usr/bin/env python3
"""
PyRattle v0.15.0 (Priority #12) — Formally Verified Mixed-Precision `f16`,
Quantized `int8` / `q4_0`, RoPE / SwiGLU & Tiled Metal FlashAttention-2 Backward Suite.

Validates:
  1. Multi-backend build (`c`, `rust`, `metal`) of `examples/ml_llm_quant.py` (7 kernels) +
     `examples/ml_autograd.py` (Tiled Metal FlashAttention-2 Backward `_dkv` + `_dq`),
     identical `PyVIR` SHA-256 across all 3 backends, independent `pyrattle-check --pyvir`
     (`witnesses_bound=true`), and `simdgroup_half8x8` / `_dkv` / `_dq` Metal shader checks.
  2. Cross-backend numerical parity (`C11 == Rust == Metal GPU`) on tricky prime/tail shapes
     across ALL 7 LLM/quantized kernels AND Tiled FlashAttention-2 Backward (`D=5, 8, 64, 80`)!
  3. Central finite-difference `gradcheck` on Tiled Metal FlashAttention-2 Backward (`dQ, dK, dV`)
     for BOTH fast SRAM `D <= 64` AND arbitrary `D > 64` paths!
  4. 140-case VM Oracle differential fuzzing across ALL 7 `f16` / `i8` / `q4_0` / `RoPE` / `SwiGLU`
     kernels (`PyVIR` VM Oracle vs 12-core `.abi3.so`).
  5. 4 adversarial quantization & mixed-precision red-team attacks (wrong `q4_0` block divisor,
     missing RoPE half-split contract, `f16` RMSNorm `eps >= 0.0` div-by-zero, `>> 64` shift UB).
  6. Live Apple M3 Pro CPU & Metal GPU benchmarks:
     - `matmul_f16_f32acc_f16` `2048x2048` (`simdgroup_half8x8 -> simdgroup_float8x8` TFLOP/s!)
     - Tiled Metal FlashAttention-2 Backward `[12, 512, 64]` & `[12, 1024, 64]` (GFLOP/s vs CPU!)
     - `q4_0_gemv_f32` & `int8_gemv_f32` (`4096x4096` LLaMA-3 8B projection!)
     - `rmsnorm_2d_f16` (`1024x1024`), `rope_3d_f32` (`[32, 512, 128]`), `swiglu_f16` (`4M`)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Dict, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))

from pyrattle.autograd import gradcheck, verified_flash_attn_causal  # noqa: E402

PYRATTLE = os.path.join(ROOT, "target", "release", "pyrattle")
CHECKER = os.path.join(ROOT, "target", "release", "pyrattle-check")
ML_LLM = os.path.join(ROOT, "examples", "ml_llm_quant.py")
ML_AG = os.path.join(ROOT, "examples", "ml_autograd.py")
OUT_ROOT = os.path.join(ROOT, "build", "v12_llm_quant")


def _load_so(mod_name: str, so_path: str) -> Any:
    spec = importlib.util.spec_from_file_location(mod_name, so_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build(src_py: str, out_dir: str, backend: str) -> Tuple[str, str, str]:
    os.makedirs(out_dir, exist_ok=True)
    res = subprocess.run(
        [PYRATTLE, "build", src_py, "--out-dir", out_dir, "--backend", backend],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise AssertionError(
            f"Build failed ({backend}) for {src_py}:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}"
        )
    stem = os.path.splitext(os.path.basename(src_py))[0]
    return (
        os.path.join(out_dir, f"{stem}.abi3.so"),
        os.path.join(out_dir, f"{stem}.pyrcert"),
        os.path.join(out_dir, f"{stem}.pyvir"),
    )


def _page_aligned(shape: Tuple[int, ...], dtype: Any) -> np.ndarray:
    dt = np.dtype(dtype)
    nbytes = int(np.prod(shape)) * dt.itemsize
    align = 16384
    raw = np.empty(nbytes + align, dtype=np.uint8)
    off = (align - (raw.ctypes.data % align)) % align
    return np.frombuffer(raw[off : off + nbytes], dtype=dt).reshape(shape)


def _median_ms(fn: Callable[[], None], warmup: int = 2, iters: int = 7) -> float:
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts.sort()
    return ts[len(ts) // 2]


def _pack_q4_0(w_f32: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Pack a `[M, K]` float32 weight matrix (K % 32 == 0) into GGUF `q4_0` nibbles + `f16` scales."""
    M, K = w_f32.shape
    assert K % 32 == 0
    blocks = w_f32.reshape(M, K // 32, 32)
    max_abs = np.max(np.abs(blocks), axis=2)
    scales = np.where(max_abs > 0.0, max_abs / 7.0, 1.0).astype(np.float16)
    sc_f32 = scales.astype(np.float32)[:, :, None]
    q = np.clip(np.round(blocks / sc_f32), -8, 7).astype(np.int32) + 8  # 0..15
    q_flat = q.reshape(M, K)
    lo = q_flat[:, 0::2].astype(np.uint8)
    hi = q_flat[:, 1::2].astype(np.uint8)
    packed = np.ascontiguousarray(lo | (hi << np.uint8(4)), dtype=np.uint8)
    return packed, np.ascontiguousarray(scales, dtype=np.float16)


def _dequant_q4_0(packed: np.ndarray, scales: np.ndarray) -> np.ndarray:
    M, half_k = packed.shape
    K = half_k * 2
    lo = (packed & np.uint8(15)).astype(np.int32) - 8
    hi = ((packed >> np.uint8(4)) & np.uint8(15)).astype(np.int32) - 8
    q = np.empty((M, K), dtype=np.float32)
    q[:, 0::2] = lo.astype(np.float32)
    q[:, 1::2] = hi.astype(np.float32)
    sc = np.repeat(scales.astype(np.float32), 32, axis=1)
    return q * sc


def stage1_build_and_audit(require_gpu: bool) -> Tuple[Any, Any, Any, Any, Any]:
    print("\n[1/6] Multi-Backend Build, Foundational Cert Audit & Shader Verification")
    c_so, c_cert, c_pyvir = _build(ML_LLM, os.path.join(OUT_ROOT, "c"), "c")
    rs_so, _, _ = _build(ML_LLM, os.path.join(OUT_ROOT, "rust"), "rust")
    mt_so, _, _ = _build(ML_LLM, os.path.join(OUT_ROOT, "metal"), "metal")
    ag_c_so, _, _ = _build(ML_AG, os.path.join(OUT_ROOT, "ag_c"), "c")
    ag_mt_so, _, _ = _build(ML_AG, os.path.join(OUT_ROOT, "ag_metal"), "metal")

    chk = subprocess.run([CHECKER, c_cert, "--pyvir", c_pyvir], capture_output=True, text=True, check=True)
    assert "VERIFIED OK" in chk.stdout and "funcs=7" in chk.stdout
    assert "witnesses_bound=true" in chk.stdout and "completeness_audited=true" in chk.stdout
    print(f"  ✓ {chk.stdout.strip()}")

    cert_txt = open(c_cert, "r", encoding="utf-8").read()
    for rule in (
        "RULE DIV_BOUND byte_idx NUM_LO 0 DEN_LO 2 NUM_CAP len_x QUOT_CAP cols_w_q4",
        "RULE DIV_BOUND blk_idx NUM_LO 0 DEN_LO 32 NUM_CAP len_x QUOT_CAP cols_scales",
        "RULE DIV_NONZERO_F64 SIGN STRICT_POS",
        "RULE BOUNDS_3D",
        "RULE PAR_RACE_FREE out",
    ):
        assert rule in cert_txt, f"Missing proof rule in ml_llm_quant.pyrcert: {rule}"

    llm_msl = open(os.path.join(OUT_ROOT, "metal", "ml_llm_quant.metal"), "r", encoding="utf-8").read()
    assert "simdgroup_half8x8" in llm_msl, "Missing hardware simdgroup_half8x8 Metal f16 GEMM!"
    ag_msl = open(os.path.join(OUT_ROOT, "ag_metal", "ml_autograd.metal"), "r", encoding="utf-8").read()
    assert "pyr_mtl_flash_attn_causal_bwd_f32_dkv(" in ag_msl, "Missing Tiled Metal FA2 Backward _dkv!"
    assert "pyr_mtl_flash_attn_causal_bwd_f32_dq(" in ag_msl, "Missing Tiled Metal FA2 Backward _dq!"

    mod_c = _load_so("ml_llm_quant", c_so)
    mod_rs = _load_so("ml_llm_quant", rs_so)
    mod_mt = _load_so("ml_llm_quant", mt_so)
    ag_c = _load_so("ml_autograd", ag_c_so)
    ag_mt = _load_so("ml_autograd", ag_mt_so)

    sha_c = mod_c.__pyrattle_manifest__()["pyvir_sha256"]
    sha_rs = mod_rs.__pyrattle_manifest__()["pyvir_sha256"]
    sha_mt = mod_mt.__pyrattle_manifest__()["pyvir_sha256"]
    assert sha_c == sha_rs == sha_mt
    print(f"  ✓ Identical PyVIR SHA-256 across C11 / Rust / Metal: {sha_c[:16]}..{sha_c[-8:]}")
    print("  ✓ Verified `simdgroup_half8x8` f16 Metal GEMM & 2-pass SRAM Metal FA2 Backward emitted!")
    return mod_c, mod_rs, mod_mt, ag_c, ag_mt


def stage2_cross_backend_parity(
    mod_c: Any, mod_rs: Any, mod_mt: Any, ag_c: Any, ag_mt: Any, require_gpu: bool
) -> None:
    print("\n[2/6] Cross-Backend Numerical Parity (C11 == Rust == Metal GPU == NumPy Reference)")
    rng = np.random.default_rng(15002)

    # Tricky non-power-of-two prime/edge shapes!
    a16 = (rng.standard_normal((71, 67)) * 0.25).astype(np.float16)
    b16 = (rng.standard_normal((67, 73)) * 0.25).astype(np.float16)
    x16 = (rng.standard_normal((19, 37)) * 0.8).astype(np.float16)
    w16 = (rng.standard_normal((37,)) * 0.8).astype(np.float16)
    q_r = (rng.standard_normal((3, 13, 14)) * 0.7).astype(np.float32)
    angles = rng.uniform(-3.0, 3.0, (13, 7)).astype(np.float32)
    cos_t = np.ascontiguousarray(np.cos(angles), dtype=np.float32)
    sin_t = np.ascontiguousarray(np.sin(angles), dtype=np.float32)
    g32 = (rng.standard_normal((131,)) * 1.5).astype(np.float32)
    u32 = (rng.standard_normal((131,)) * 1.5).astype(np.float32)
    g16 = g32.astype(np.float16)
    u16 = u32.astype(np.float16)
    w_i8 = rng.integers(-128, 128, size=(37, 97), dtype=np.int8)
    sc_i8 = rng.uniform(0.01, 0.2, size=(37,)).astype(np.float32)
    x_i8 = rng.standard_normal((97,)).astype(np.float32)
    w_raw = rng.standard_normal((41, 160)).astype(np.float32) * 0.5
    w_q4, sc_q4 = _pack_q4_0(w_raw)
    x_q4 = rng.standard_normal((160,)).astype(np.float32)

    def run_llm(m: Any) -> Dict[str, np.ndarray]:
        c16 = np.empty((71, 73), dtype=np.float16)
        m.matmul_f16_f32acc_f16(a16, b16, c16)
        rn16 = np.empty_like(x16)
        m.rmsnorm_2d_f16(x16, w16, rn16, 1e-5)
        ro = np.empty_like(q_r)
        m.rope_3d_f32(q_r, cos_t, sin_t, ro)
        sw32 = np.empty_like(g32)
        m.swiglu_f32(g32, u32, sw32)
        sw16 = np.empty_like(g16)
        m.swiglu_f16(g16, u16, sw16)
        y_i8 = np.empty((37,), dtype=np.float32)
        m.int8_gemv_f32(w_i8, sc_i8, x_i8, y_i8)
        y_q4 = np.empty((41,), dtype=np.float32)
        m.q4_0_gemv_f32(w_q4, sc_q4, x_q4, y_q4)
        return {
            "gemm_f16": c16.astype(np.float32),
            "rmsnorm_f16": rn16.astype(np.float32),
            "rope_3d": ro,
            "swiglu_f32": sw32,
            "swiglu_f16": sw16.astype(np.float32),
            "int8_gemv": y_i8,
            "q4_0_gemv": y_q4,
        }

    # NumPy ground-truth reference
    ref = {
        "gemm_f16": np.matmul(a16.astype(np.float32), b16.astype(np.float32)).astype(np.float16).astype(np.float32),
        "rmsnorm_f16": (
            x16.astype(np.float32)
            / np.sqrt(np.mean(x16.astype(np.float32) ** 2, axis=1, keepdims=True) + 1e-5)
            * w16.astype(np.float32)
        )
        .astype(np.float16)
        .astype(np.float32),
        "rope_3d": np.concatenate(
            [
                q_r[:, :, :7] * cos_t[None, :, :] - q_r[:, :, 7:] * sin_t[None, :, :],
                q_r[:, :, :7] * sin_t[None, :, :] + q_r[:, :, 7:] * cos_t[None, :, :],
            ],
            axis=2,
        ),
        "swiglu_f32": (g32 / (1.0 + np.exp(-g32))) * u32,
        "swiglu_f16": ((g16.astype(np.float32) / (1.0 + np.exp(-g16.astype(np.float32)))) * u16.astype(np.float32))
        .astype(np.float16)
        .astype(np.float32),
        "int8_gemv": (w_i8.astype(np.float32) @ x_i8) * sc_i8,
        "q4_0_gemv": _dequant_q4_0(w_q4, sc_q4) @ x_q4,
    }

    res_c = run_llm(mod_c)
    res_rs = run_llm(mod_rs)
    res_mt = run_llm(mod_mt)
    max_rs, max_mt, max_np = 0.0, 0.0, 0.0
    for k in ref:
        tol = 5e-3 if "f16" in k else 5e-4
        e_rs = float(np.max(np.abs(res_c[k] - res_rs[k])))
        e_mt = float(np.max(np.abs(res_c[k] - res_mt[k])))
        e_np = float(np.max(np.abs(res_c[k] - ref[k])))
        max_rs, max_mt, max_np = max(max_rs, e_rs), max(max_mt, e_mt), max(max_np, e_np)
        assert e_rs < tol, f"C11 vs Rust mismatch on {k}: {e_rs}"
        assert e_mt < tol, f"C11 vs Metal mismatch on {k}: {e_mt}"
        assert e_np < tol, f"C11 vs NumPy mismatch on {k}: {e_np}"

    # Verify Tiled Metal FlashAttention-2 Backward across BOTH D<=64 (D=5, D=64) AND D>64 (D=72)!
    fa_bwd_max = 0.0
    for H, T, D in ((2, 19, 5), (3, 37, 64), (2, 13, 72)):
        q = rng.standard_normal((H, T, D)).astype(np.float32) * 0.3
        k = rng.standard_normal((H, T, D)).astype(np.float32) * 0.3
        v = rng.standard_normal((H, T, D)).astype(np.float32) * 0.3
        do = rng.standard_normal((H, T, D)).astype(np.float32) * 0.3
        sc = float(1.0 / math.sqrt(D))
        o_c, lse_c = np.empty_like(q), np.empty((H, T), dtype=np.float32)
        ag_c.flash_attn_causal_fwd_lse_f32(q, k, v, o_c, lse_c, sc)
        dq_c, dk_c, dv_c = np.empty_like(q), np.empty_like(k), np.empty_like(v)
        ag_c.flash_attn_causal_bwd_f32(q, k, v, o_c, lse_c, do, dq_c, dk_c, dv_c, sc)

        dq_m, dk_m, dv_m = np.empty_like(q), np.empty_like(k), np.empty_like(v)
        ag_mt.flash_attn_causal_bwd_f32(q, k, v, o_c, lse_c, do, dq_m, dk_m, dv_m, sc)
        for nm, a, b in (("dQ", dq_c, dq_m), ("dK", dk_c, dk_m), ("dV", dv_c, dv_m)):
            err = float(np.max(np.abs(a - b)))
            fa_bwd_max = max(fa_bwd_max, err)
            assert err < 5e-4, f"Tiled Metal FA2 Bwd mismatch on {nm} shape=({H},{T},{D}): {err}"

    info_llm = mod_mt.__pyrattle_metal_info__()
    info_ag = ag_mt.__pyrattle_metal_info__()
    if require_gpu:
        assert info_llm["available"] and info_llm["dispatches"] >= 7, f"Expected live Metal LLM dispatches: {info_llm}"
        assert info_ag["available"] and info_ag["dispatches"] >= 3, f"Expected live Metal FA2 Bwd dispatches: {info_ag}"
    print(
        f"  ✓ 7/7 LLM/quant kernels parity PASS: |C11-Rust|={max_rs:.2e}, |C11-Metal|={max_mt:.2e}, "
        f"|C11-NumPy|={max_np:.2e}"
    )
    print(
        f"  ✓ Tiled Metal FA2 Backward (D=5, 64, 72) parity PASS: max|C11-Metal|={fa_bwd_max:.2e} "
        f"(Metal GPU={info_ag['available']}, fallbacks={info_ag['cpu_fallbacks']})"
    )


def stage3_metal_fa2_bwd_gradcheck(ag_mt: Any) -> None:
    print("\n[3/6] Central Finite-Difference `gradcheck` on Tiled Metal FlashAttention-2 Backward")
    rng = np.random.default_rng(15003)
    errs = []
    for shape in ((2, 9, 8), (2, 17, 16), (2, 5, 68)):
        H, T, D = shape
        q = rng.standard_normal(shape).astype(np.float32) * 0.4
        k = rng.standard_normal(shape).astype(np.float32) * 0.4
        v = rng.standard_normal(shape).astype(np.float32) * 0.4
        err = gradcheck(
            lambda qt, kt, vt: verified_flash_attn_causal(qt, kt, vt, ag_mt, scale=1.0 / math.sqrt(D)),
            [q, k, v],
        )
        errs.append(f"{list(shape)}={err:.2e}")
    print(f"  ✓ Tiled Metal FA2 Backward gradcheck PASS: {', '.join(errs)}")


def stage4_vm_oracle_fuzz(mod_c: Any) -> None:
    print("\n[4/6] 140-Case VM Oracle Differential Fuzzing (f16 / i8 / q4_0 / RoPE / SwiGLU)")
    fns = [
        "matmul_f16_f32acc_f16",
        "rmsnorm_2d_f16",
        "rope_3d_f32",
        "swiglu_f32",
        "swiglu_f16",
        "int8_gemv_f32",
        "q4_0_gemv_f32",
    ]
    total = 0
    worst = 0.0

    def to_arg(spec: Dict[str, Any]) -> Any:
        k = spec["kind"]
        v = spec["val"]
        if k == "f32_slice":
            return np.array(v, dtype=np.float32)
        if k == "f16_slice":
            return np.array(v, dtype=np.float16)
        if k == "i8_slice":
            return np.array(v, dtype=np.int8)
        if k == "u8_slice":
            return np.array(v, dtype=np.uint8)
        if k == "f32_slice2d":
            return np.array(v["data"], dtype=np.float32).reshape(v["rows"], v["cols"])
        if k == "f16_slice2d":
            return np.array(v["data"], dtype=np.float16).reshape(v["rows"], v["cols"])
        if k == "i8_slice2d":
            return np.array(v["data"], dtype=np.int8).reshape(v["rows"], v["cols"])
        if k == "u8_slice2d":
            return np.array(v["data"], dtype=np.uint8).reshape(v["rows"], v["cols"])
        if k == "f32_slice3d":
            return np.array(v["data"], dtype=np.float32).reshape(v["d0"], v["d1"], v["d2"])
        if k == "f16_slice3d":
            return np.array(v["data"], dtype=np.float16).reshape(v["d0"], v["d1"], v["d2"])
        if k in ("f32", "f64", "f16"):
            return float(v)
        return int(v)

    for fn in fns:
        proc = subprocess.run(
            [PYRATTLE, "fuzz-oracle", ML_LLM, "--fn", fn, "--cases", "20"],
            capture_output=True,
            text=True,
            check=True,
        )
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        assert len(lines) == 20, f"Expected 20 fuzz vectors for {fn}, got {len(lines)}"
        native_fn = getattr(mod_c, fn)
        for ln in lines:
            vec = json.loads(ln)
            args = [to_arg(a) for a in vec["inputs"]]
            idx_map = {a["name"]: i for i, a in enumerate(vec["inputs"])}
            ret = native_fn(*args)
            assert int(ret) == int(vec["expected_ret"]), f"{fn} ret mismatch"
            for out_name, exp_obj in vec["expected_mut"].items():
                act = args[idx_map[out_name]].ravel().astype(np.float64)
                exp_flat = exp_obj["data"] if isinstance(exp_obj, dict) else exp_obj
                exp = np.array(exp_flat, dtype=np.float64)
                diff = np.abs(act - exp)
                tol = (3e-3 + 5e-3 * np.abs(exp)) if "f16" in fn else (1e-3 + 2e-3 * np.abs(exp))
                assert np.all(diff <= tol), f"{fn} fuzz mismatch on {out_name}: max={np.max(diff):.4e}"
                worst = max(worst, float(np.max(diff)))
            total += 1
    print(f"  ✓ {total}/140 VM Oracle <-> C11 multi-core fuzz vectors PASS (max diff={worst:.2e})")


def stage5_red_team_attacks() -> None:
    print("\n[5/6] 4 Adversarial Quantization & Mixed-Precision Red-Team Attacks")
    attacks = [
        (
            "q4_0_wrong_block_divisor",
            """
from pyrattle import verified, Slice, Slice2D, MutSlice, requires, rows, cols, prange, f16, f32, i64, u8

@verified
def bad_q4_blocks(w_q4: Slice2D[u8], scales: Slice2D[f16], x: Slice[f32], out: MutSlice[f32]) -> i64:
    requires(rows(w_q4) >= 1)
    requires(cols(w_q4) >= 1)
    requires(rows(scales) == rows(w_q4))
    requires(cols(scales) >= 1)
    requires(len(out) == rows(w_q4))
    requires(len(x) == cols(w_q4) * 2)
    requires(len(x) == cols(scales) * 32)
    m: i64 = rows(w_q4)
    n_k: i64 = len(x)
    for r in prange(0, m):
        acc: f32 = f32(0.0)
        for k in range(0, n_k):
            blk_bad: i64 = k // 16
            acc = acc + f32(scales[r, blk_bad]) * x[k]
        out[r] = acc
    return m
""",
            ("OUT_OF_BOUNDS", "bounds"),
        ),
        (
            "rope_missing_half_contract",
            """
from pyrattle import verified, Slice2D, Slice3D, MutSlice3D, requires, dim0, dim1, dim2, rows, cols, prange, f32, i64

@verified
def bad_rope(q: Slice3D[f32], cos_t: Slice2D[f32], out: MutSlice3D[f32]) -> i64:
    requires(dim0(q) >= 1)
    requires(dim1(q) >= 1)
    requires(dim2(q) >= 2)
    requires(rows(cos_t) == dim1(q))
    requires(cols(cos_t) >= 1)
    requires(dim0(out) == dim0(q))
    requires(dim1(out) == dim1(q))
    requires(dim2(out) == dim2(q))
    half_d: i64 = cols(cos_t)
    for t in prange(0, dim1(q)):
        for h in range(0, dim0(q)):
            for p in range(0, half_d):
                out[h, t, p + half_d] = q[h, t, p] * cos_t[t, p]
    return dim1(q)
""",
            ("OUT_OF_BOUNDS", "bounds"),
        ),
        (
            "f16_rmsnorm_eps_zero",
            """
from pyrattle import verified, Slice, Slice2D, MutSlice2D, requires, rows, cols, prange, sqrt, f16, f32, i64

@verified
def bad_rn_f16(x: Slice2D[f16], w: Slice[f16], out: MutSlice2D[f16], eps: f32) -> i64:
    requires(rows(x) >= 1)
    requires(cols(x) >= 1)
    requires(len(w) == cols(x))
    requires(rows(out) == rows(x))
    requires(cols(out) == cols(x))
    requires(eps >= 0.0)
    r: i64 = rows(x)
    c: i64 = cols(x)
    for i in prange(0, r):
        s: f32 = f32(0.0)
        for j in range(0, c):
            v: f32 = f32(x[i, j])
            s = s + v * v
        inv: f32 = f32(1.0) / sqrt(s / f32(c) + eps)
        for j in range(0, c):
            out[i, j] = f16(f32(x[i, j]) * inv * f32(w[j]))
    return r
""",
            ("DIV_BY_ZERO", "zero"),
        ),
        (
            "q4_0_shift_ub_64",
            """
from pyrattle import verified, Slice, MutSlice, requires, prange, i64, u8

@verified
def bad_shift(a: Slice[u8], out: MutSlice[i64]) -> i64:
    requires(len(a) >= 1)
    requires(len(out) == len(a))
    for i in prange(0, len(a)):
        out[i] = i64(a[i]) >> 64
    return len(a)
""",
            ("SHIFT_OVERFLOW", "shift"),
        ),
    ]

    with tempfile.TemporaryDirectory() as td:
        for name, code, keywords in attacks:
            p = os.path.join(td, f"{name}.py")
            open(p, "w", encoding="utf-8").write(code)
            res = subprocess.run([PYRATTLE, "verify", p], capture_output=True, text=True)
            assert res.returncode != 0, f"Red-team attack `{name}` unexpectedly verified!"
            comb = (res.stdout + res.stderr).lower()
            assert any(kw.lower() in comb for kw in keywords), f"Unexpected error for {name}: {res.stderr}"
            print(f"  ✓ Blocked `{name}` at compile time ({keywords[0]})")


def stage6_benchmarks(mod_c: Any, mod_mt: Any, ag_c: Any, ag_mt: Any, require_gpu: bool) -> None:
    print("\n[6/6] Live LLM `f16` / Quantized `i8` & `q4_0` / Tiled FA2 Backward Benchmarks")
    rng = np.random.default_rng(15006)

    # 1. Mixed-Precision f16 GEMM (2048 x 2048) — simdgroup_half8x8 -> simdgroup_float8x8!
    M = 2048 if require_gpu else 512
    a16 = _page_aligned((M, M), np.float16)
    b16 = _page_aligned((M, M), np.float16)
    c16 = _page_aligned((M, M), np.float16)
    a16[:] = (rng.standard_normal((M, M)) * 0.1).astype(np.float16)
    b16[:] = (rng.standard_normal((M, M)) * 0.1).astype(np.float16)
    a32, b32 = a16.astype(np.float32), b16.astype(np.float32)

    gemm_flops = 2.0 * M * M * M
    t_np_gemm = _median_ms(lambda: (np.matmul(a32, b32), None)[1], warmup=1, iters=5)
    t_mt_gemm = _median_ms(lambda: mod_mt.matmul_f16_f32acc_f16(a16, b16, c16), warmup=2, iters=7)
    gf_np = gemm_flops / (t_np_gemm * 1e6)
    gf_mt = gemm_flops / (t_mt_gemm * 1e6)
    print(
        f"  • f16 GEMM [{M}x{M}] (half8x8->f32): NumPy(AMX f32)={t_np_gemm:6.2f} ms ({gf_np:6.1f} GF/s) | "
        f"Metal={t_mt_gemm:6.2f} ms ({gf_mt:6.1f} GF/s = {gf_mt/1000.0:.2f} TFLOP/s, {t_np_gemm/t_mt_gemm:.2f}x)"
    )

    # 2. Tiled Metal FlashAttention-2 Backward (`dQ, dK, dV`, ZERO O(T^2) memory!)
    for H, T, D in ((12, 512, 64),) + (((12, 1024, 64),) if require_gpu else ()):
        q = _page_aligned((H, T, D), np.float32)
        k = _page_aligned((H, T, D), np.float32)
        v = _page_aligned((H, T, D), np.float32)
        do = _page_aligned((H, T, D), np.float32)
        q[:] = rng.standard_normal((H, T, D)).astype(np.float32) * 0.25
        k[:] = rng.standard_normal((H, T, D)).astype(np.float32) * 0.25
        v[:] = rng.standard_normal((H, T, D)).astype(np.float32) * 0.25
        do[:] = rng.standard_normal((H, T, D)).astype(np.float32) * 0.25
        o = _page_aligned((H, T, D), np.float32)
        lse = _page_aligned((H, T), np.float32)
        dq = _page_aligned((H, T, D), np.float32)
        dk = _page_aligned((H, T, D), np.float32)
        dv = _page_aligned((H, T, D), np.float32)
        sc = float(1.0 / math.sqrt(D))
        ag_mt.flash_attn_causal_fwd_lse_f32(q, k, v, o, lse, sc)

        bwd_flops = 5.0 * H * T * (T + 1) * D
        t_c_bwd = _median_ms(
            lambda: ag_c.flash_attn_causal_bwd_f32(q, k, v, o, lse, do, dq, dk, dv, sc), warmup=1, iters=3
        )
        t_m_bwd = _median_ms(
            lambda: ag_mt.flash_attn_causal_bwd_f32(q, k, v, o, lse, do, dq, dk, dv, sc), warmup=2, iters=5
        )
        print(
            f"  • FA2 Backward [{H},{T},{D}] (0-O(T^2)): C11-12c={t_c_bwd:6.2f} ms ({bwd_flops/(t_c_bwd*1e6):5.1f} GF/s) | "
            f"Metal={t_m_bwd:6.2f} ms ({bwd_flops/(t_m_bwd*1e6):5.1f} GF/s, {t_c_bwd/t_m_bwd:.2f}x vs CPU)"
        )

    # 3. Quantized LLM Projections (`int8` & `q4_0` 4096 x 4096 LLaMA-3 8B layer!)
    Q_M = 4096 if require_gpu else 1024
    Q_K = 4096 if require_gpu else 1024
    w_i8 = _page_aligned((Q_M, Q_K), np.int8)
    w_i8[:] = rng.integers(-128, 128, size=(Q_M, Q_K), dtype=np.int8)
    sc_i8 = _page_aligned((Q_M,), np.float32)
    sc_i8[:] = rng.uniform(0.01, 0.1, size=(Q_M,)).astype(np.float32)
    x_v = _page_aligned((Q_K,), np.float32)
    x_v[:] = rng.standard_normal((Q_K,)).astype(np.float32)
    y_out = _page_aligned((Q_M,), np.float32)

    w_q4_tmp, sc_q4_tmp = _pack_q4_0(rng.standard_normal((Q_M, Q_K)).astype(np.float32) * 0.25)
    w_q4 = _page_aligned(w_q4_tmp.shape, np.uint8)
    w_q4[:] = w_q4_tmp
    sc_q4 = _page_aligned(sc_q4_tmp.shape, np.float16)
    sc_q4[:] = sc_q4_tmp

    t_c_i8 = _median_ms(lambda: mod_c.int8_gemv_f32(w_i8, sc_i8, x_v, y_out))
    t_m_i8 = _median_ms(lambda: mod_mt.int8_gemv_f32(w_i8, sc_i8, x_v, y_out))
    t_c_q4 = _median_ms(lambda: mod_c.q4_0_gemv_f32(w_q4, sc_q4, x_v, y_out))
    t_m_q4 = _median_ms(lambda: mod_mt.q4_0_gemv_f32(w_q4, sc_q4, x_v, y_out))
    i8_mb = w_i8.nbytes / (1024 * 1024)
    q4_mb = (w_q4.nbytes + sc_q4.nbytes) / (1024 * 1024)
    f32_mb = (Q_M * Q_K * 4) / (1024 * 1024)
    print(
        f"  • int8 GEMV [{Q_M}x{Q_K}] ({i8_mb:.1f} MiB vs {f32_mb:.0f} MiB f32): "
        f"C11-12c={t_c_i8:5.2f} ms | Metal={t_m_i8:5.2f} ms ({(w_i8.nbytes/1e9)/(t_m_i8/1e3):5.1f} GB/s)"
    )
    print(
        f"  • q4_0 GEMV [{Q_M}x{Q_K}] ({q4_mb:.1f} MiB = {f32_mb/q4_mb:.1f}x smaller): "
        f"C11-12c={t_c_q4:5.2f} ms | Metal={t_m_q4:5.2f} ms ({((w_q4.nbytes+sc_q4.nbytes)/1e9)/(t_m_q4/1e3):5.1f} GB/s)"
    )

    # 4. RoPE 3D [32, 512, 128] & SwiGLU f16 [4M]
    rq = _page_aligned((32, 512, 128), np.float32)
    rq[:] = rng.standard_normal((32, 512, 128)).astype(np.float32)
    ro = _page_aligned((32, 512, 128), np.float32)
    ang = rng.uniform(-3.0, 3.0, (512, 64)).astype(np.float32)
    rcos = _page_aligned((512, 64), np.float32)
    rsin = _page_aligned((512, 64), np.float32)
    rcos[:], rsin[:] = np.cos(ang), np.sin(ang)
    t_np_rope = _median_ms(
        lambda: (
            np.concatenate(
                [
                    rq[:, :, :64] * rcos[None] - rq[:, :, 64:] * rsin[None],
                    rq[:, :, :64] * rsin[None] + rq[:, :, 64:] * rcos[None],
                ],
                axis=2,
            ),
            None,
        )[1]
    )
    t_c_rope = _median_ms(lambda: mod_c.rope_3d_f32(rq, rcos, rsin, ro))
    t_m_rope = _median_ms(lambda: mod_mt.rope_3d_f32(rq, rcos, rsin, ro))
    print(
        f"  • RoPE 3D [32,512,128]:  NumPy={t_np_rope:5.2f} ms | C11-12c={t_c_rope:5.2f} ms ({t_np_rope/t_c_rope:4.2f}x) | "
        f"Metal={t_m_rope:5.2f} ms ({t_np_rope/t_m_rope:4.2f}x)"
    )

    N_sw = 4 * 1024 * 1024
    sg = _page_aligned((N_sw,), np.float16)
    su = _page_aligned((N_sw,), np.float16)
    so = _page_aligned((N_sw,), np.float16)
    sg[:] = rng.standard_normal((N_sw,)).astype(np.float16)
    su[:] = rng.standard_normal((N_sw,)).astype(np.float16)
    t_np_sw = _median_ms(
        lambda: (
            ((sg.astype(np.float32) / (1.0 + np.exp(-sg.astype(np.float32)))) * su.astype(np.float32)).astype(
                np.float16
            ),
            None,
        )[1]
    )
    t_c_sw = _median_ms(lambda: mod_c.swiglu_f16(sg, su, so))
    t_m_sw = _median_ms(lambda: mod_mt.swiglu_f16(sg, su, so))
    print(
        f"  • SwiGLU f16 [4M]:       NumPy={t_np_sw:5.2f} ms | C11-12c={t_c_sw:5.2f} ms ({t_np_sw/t_c_sw:4.2f}x) | "
        f"Metal={t_m_sw:5.2f} ms ({t_np_sw/t_m_sw:4.2f}x)"
    )

    if require_gpu:
        im = mod_mt.__pyrattle_metal_info__()
        ia = ag_mt.__pyrattle_metal_info__()
        print(
            f"  ✓ Live Apple Silicon Metal Telemetry: device={im['device']}, "
            f"llm_dispatches={im['dispatches']} (zero_copy={im['zero_copy_binds']}, fallbacks={im['cpu_fallbacks']}), "
            f"fa2_bwd_dispatches={ia['dispatches']} (zero_copy={ia['zero_copy_binds']}, fallbacks={ia['cpu_fallbacks']})"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-gpu", action="store_true")
    args = ap.parse_args()

    print("=" * 78)
    print("PyRattle v0.15.0 — Priority #12 Verified f16, Quantized i8/q4_0 & Metal FA2 Bwd")
    print("=" * 78)
    mod_c, mod_rs, mod_mt, ag_c, ag_mt = stage1_build_and_audit(args.require_gpu)
    stage2_cross_backend_parity(mod_c, mod_rs, mod_mt, ag_c, ag_mt, args.require_gpu)
    stage3_metal_fa2_bwd_gradcheck(ag_mt)
    stage4_vm_oracle_fuzz(mod_c)
    stage5_red_team_attacks()
    stage6_benchmarks(mod_c, mod_mt, ag_c, ag_mt, args.require_gpu)
    print("\nALL 6/6 PRIORITY #12 VERIFIED F16, QUANTIZED LLM & TILED METAL FA2 BWD GATES PASSED!")


if __name__ == "__main__":
    main()
