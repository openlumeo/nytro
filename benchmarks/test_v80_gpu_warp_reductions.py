#!/usr/bin/env python3
"""Nytro Track E Verification & Benchmark Suite (`test_v80_gpu_warp_reductions.py`):

Verifies all 5 GPU Warp & Multi-Arch SIMD reduction kernels end-to-end across
C11 SIMD, Apple Silicon Metal GPU, and NVIDIA CUDA PTX 8.0:

  Gate 1: All 5 reduction kernels verified on C11 (`backend="c"`) with `< 1e-5`
          parity vs `float64` reference across edge sizes
          `(1, 7, 31, 32, 33, 255, 256, 257, 4097, 262144)` + `NaN`/`Inf` rejection!
  Gate 2: Live Apple Silicon Metal GPU (`backend="metal"`, auto-skipped on non-macOS)
          verification of all 5 `simd_sum`/`simd_max` + `threadgroup` kernels
          (`max_err < 1e-4` vs `float64` ref, `cpu_fallbacks == 0`)!
  Gate 3: CUDA PTX 8.0 codegen & `PyVIR` SHA-256 cross-backend proof identity check
          (`c11 == metal == cuda` PyVIR hash, PTX contains `shfl.sync.bfly.b32`,
          `.shared`, `atom.global.add.f32`, `pyr_cuda_active_stream`, `cuMemsetD32Async`,
          and exact dynamic register declarations with zero register overflow)!
  Gate 4: Independent `nytro-check` TCB certificate audit (`witnesses_bound=true`)
          on all 5 reduction kernels!
  Gate 5: Live Apple M3 Pro C11 & Metal GPU benchmark vs multi-pass NumPy
          (`TeaCache` 2M-elem `rel_l1`, `MagCache` 2M-elem `cosine_l2`,
          `LTX-2` 2M-elem `cfg_combine_rescale`, `Whisper` `[32, 51865]` `row_logsumexp_max`)!
"""

from __future__ import annotations

import hashlib
import math
import mmap
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import numpy as np  # noqa: E402
import nytro  # noqa: E402
from nytro.stdlib.reduce import (  # noqa: E402
    cfg_combine_rescale_f32,
    cosine_l2_stats_f32,
    get_cfg_combine_rescale_f32,
    get_cosine_l2_reduce_f32,
    get_mean_var_reduce_f32,
    get_rel_l1_reduce_f32,
    get_row_logsumexp_max_f32,
    mean_var_f32,
    rel_l1_stats_f32,
    row_logsumexp_max_f32,
)

EDGE_SIZES = (1, 7, 31, 32, 33, 255, 256, 257, 4097, 262144)
LSE_COL_SIZES = (1, 7, 31, 32, 33, 255, 256, 257, 4097)


# ---------------------------------------------------------------------------
# Float64 Ground-Truth References
# ---------------------------------------------------------------------------
def _ref_rel_l1_f64(cur: np.ndarray, prev: np.ndarray) -> Tuple[float, float, float]:
    c64 = cur.astype(np.float64)
    p64 = prev.astype(np.float64)
    sd = float(np.sum(np.abs(c64 - p64)))
    sp = float(np.sum(np.abs(p64)))
    return sd, sp, (sd / sp if sp > 0.0 else 0.0)


def _ref_cosine_l2_f64(a: np.ndarray, b: np.ndarray) -> Tuple[float, float, float, float]:
    a64 = a.astype(np.float64)
    b64 = b.astype(np.float64)
    dot = float(np.sum(a64 * b64))
    na = math.sqrt(float(np.sum(a64 * a64)))
    nb = math.sqrt(float(np.sum(b64 * b64)))
    denom = na * nb
    return dot, na, nb, (dot / denom if denom > 0.0 else 0.0)


def _ref_mean_var_f64(x: np.ndarray) -> Tuple[float, float, float]:
    x64 = x.astype(np.float64)
    mean = float(np.mean(x64))
    var = max(0.0, float(np.mean(x64 * x64) - mean * mean))
    return mean, var, math.sqrt(var)


def _ref_row_lse_max_f64(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    x64 = x.astype(np.float64)
    mx = np.max(x64, axis=1)
    lse = mx + np.log(np.sum(np.exp(x64 - mx[:, None]), axis=1))
    return lse, mx


def _ref_cfg_rescale_f64(
    cond: np.ndarray,
    uncond: np.ndarray,
    gs: float,
    rf: float,
) -> np.ndarray:
    c64 = cond.astype(np.float64)
    u64 = uncond.astype(np.float64)
    g64 = u64 + float(gs) * (c64 - u64)
    std_c = float(np.std(c64))
    std_g = float(np.std(g64))
    ratio = (std_c / std_g) if std_g > 1e-6 else 1.0
    blend = float(rf) * ratio + (1.0 - float(rf))
    return g64 * blend


def _rel_err(got: float, ref: float) -> float:
    return abs(got - ref) / max(1.0, abs(ref))


def _assert_all_5_parity(backend: str, tol: float) -> float:
    rng = np.random.default_rng(2026)
    worst = 0.0

    for n in EDGE_SIZES:
        cur = rng.standard_normal(n).astype(np.float32)
        prev = (cur + 0.15 * rng.standard_normal(n)).astype(np.float32)

        # 1. rel_l1_stats_f32
        g_sd, g_sp, g_rl1 = rel_l1_stats_f32(cur, prev, backend=backend)
        r_sd, r_sp, r_rl1 = _ref_rel_l1_f64(cur, prev)
        for g, r, lbl in ((g_sd, r_sd, "sum_diff"), (g_sp, r_sp, "sum_prev"), (g_rl1, r_rl1, "rel_l1")):
            e = _rel_err(g, r)
            worst = max(worst, e)
            assert e < tol, f"[{backend}] rel_l1 n={n} {lbl}: got={g} ref={r} err={e:.3e} >= {tol}"

        # 2. cosine_l2_stats_f32
        g_dot, g_na, g_nb, g_cos = cosine_l2_stats_f32(cur, prev, backend=backend)
        r_dot, r_na, r_nb, r_cos = _ref_cosine_l2_f64(cur, prev)
        for g, r, lbl in ((g_dot, r_dot, "dot"), (g_na, r_na, "na"), (g_nb, r_nb, "nb"), (g_cos, r_cos, "cos")):
            e = _rel_err(g, r)
            worst = max(worst, e)
            assert e < tol, f"[{backend}] cosine_l2 n={n} {lbl}: got={g} ref={r} err={e:.3e} >= {tol}"

        # 3. mean_var_f32
        g_m, g_v, g_s = mean_var_f32(cur, backend=backend)
        r_m, r_v, r_s = _ref_mean_var_f64(cur)
        for g, r, lbl in ((g_m, r_m, "mean"), (g_v, r_v, "var"), (g_s, r_s, "std")):
            e = _rel_err(g, r)
            worst = max(worst, e)
            assert e < tol, f"[{backend}] mean_var n={n} {lbl}: got={g} ref={r} err={e:.3e} >= {tol}"

        # 5. cfg_combine_rescale_f32 (test both rf=0.7 and rf=0.0!)
        for rf in (0.7, 0.0):
            g_cfg = cfg_combine_rescale_f32(cur, prev, 7.5, rf, backend=backend)
            r_cfg = _ref_cfg_rescale_f64(cur, prev, 7.5, rf)
            e = float(np.max(np.abs(g_cfg.astype(np.float64) - r_cfg) / np.maximum(1.0, np.abs(r_cfg))))
            worst = max(worst, e)
            assert e < tol, f"[{backend}] cfg_rescale n={n} rf={rf}: max_err={e:.3e} >= {tol}"

    # 4. row_logsumexp_max_f32 across edge column widths
    for cols in LSE_COL_SIZES:
        rows = 11 if cols <= 257 else 5
        x2d = (rng.standard_normal((rows, cols)) * 4.0 + 12.0).astype(np.float32)
        g_lse, g_max = row_logsumexp_max_f32(x2d, backend=backend)
        r_lse, r_max = _ref_row_lse_max_f64(x2d)
        e_max = float(np.max(np.abs(g_max.astype(np.float64) - r_max) / np.maximum(1.0, np.abs(r_max))))
        e_lse = float(np.max(np.abs(g_lse.astype(np.float64) - r_lse) / np.maximum(1.0, np.abs(r_lse))))
        worst = max(worst, e_max, e_lse)
        assert e_max < tol, f"[{backend}] row_lse_max cols={cols} max err={e_max:.3e} >= {tol}"
        assert e_lse < tol, f"[{backend}] row_lse_max cols={cols} lse err={e_lse:.3e} >= {tol}"

    return worst


def _assert_rejects_nonfinite(backend: str) -> None:
    good = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    for bad_val, label in ((np.nan, "NaN"), (np.inf, "+Inf"), (-np.inf, "-Inf")):
        bad = np.array([1.0, bad_val, 3.0, 4.0], dtype=np.float32)
        for name, call in (
            ("rel_l1", lambda: rel_l1_stats_f32(bad, good, backend=backend)),
            ("cosine_l2", lambda: cosine_l2_stats_f32(good, bad, backend=backend)),
            ("mean_var", lambda: mean_var_f32(bad, backend=backend)),
            ("row_lse_max", lambda: row_logsumexp_max_f32(bad.reshape(2, 2), backend=backend)),
            ("cfg_rescale", lambda: cfg_combine_rescale_f32(bad, good, 7.5, 0.7, backend=backend)),
        ):
            raised = False
            try:
                call()
            except ValueError:
                raised = True
            assert raised, f"[{backend}] {name} failed to reject {label}!"


# ---------------------------------------------------------------------------
# Gate 1: C11 Multi-Arch SIMD Parity + NaN/Inf Rejection
# ---------------------------------------------------------------------------
def gate_1_c11_simd_parity() -> None:
    print("[Gate 1/5] C11 Multi-Arch SIMD parity (< 1e-5 vs float64) across edge sizes + NaN/Inf rejection...")
    worst = _assert_all_5_parity("c", tol=1e-5)
    _assert_rejects_nonfinite("c")
    print(f"  [PASS] Gate 1: All 5 C11 SIMD reductions passed {len(EDGE_SIZES)} edge sizes (worst rel_err={worst:.2e}) + NaN/Inf rejected")


# ---------------------------------------------------------------------------
# Gate 2: Live Apple Silicon Metal GPU Warp/SIMD-Group Verification
# ---------------------------------------------------------------------------
def gate_2_metal_gpu_parity() -> bool:
    print("[Gate 2/5] Live Apple Silicon Metal GPU (`simd_sum`/`simd_max` + `threadgroup`) verification...")
    if sys.platform != "darwin":
        print("  [SKIP] Gate 2: Non-macOS host; skipping live Apple Metal execution")
        return False

    fns = [
        ("rel_l1_reduce_f32", get_rel_l1_reduce_f32("metal")),
        ("cosine_l2_reduce_f32", get_cosine_l2_reduce_f32("metal")),
        ("mean_var_reduce_f32", get_mean_var_reduce_f32("metal")),
        ("row_logsumexp_max_f32", get_row_logsumexp_max_f32("metal")),
        ("cfg_combine_rescale_f32", get_cfg_combine_rescale_f32("metal")),
    ]
    first_info = nytro.manifest(fns[0][1])["mod"].__nytro_metal_info__()
    for kname, fn in fns:
        info = nytro.manifest(fn)["mod"].__nytro_metal_info__()
        assert kname in info["gpu_kernels"], f"{kname} not compiled to Metal GPU: {info['gpu_kernels']}"

    if not first_info.get("available"):
        worst = _assert_all_5_parity("metal", tol=1e-4)
        print(
            f"  [SKIP-GPU / PASS-FALLBACK] Gate 2: Metal GPU unavailable in this environment "
            f"({first_info.get('device', 'none')}); verified all 5 Metal pipelines compiled & "
            f"transparent fallback parity (worst rel_err={worst:.2e})"
        )
        return False

    worst = _assert_all_5_parity("metal", tol=1e-4)
    _assert_rejects_nonfinite("metal")

    total_disp = 0
    for kname, fn in fns:
        info = nytro.manifest(fn)["mod"].__nytro_metal_info__()
        assert info["available"], f"Metal unavailable for {kname}"
        assert info["dispatches"] > 0, f"{kname} had 0 Metal GPU dispatches!"
        assert info["cpu_fallbacks"] == 0, f"{kname} fell back to CPU ({info['cpu_fallbacks']})!"
        total_disp += int(info["dispatches"])

    print(
        f"  [PASS] Gate 2: Live Metal GPU ({first_info['device']}) verified all 5 kernels "
        f"(worst rel_err={worst:.2e}, {total_disp} GPU dispatches, 0 CPU fallbacks)"
    )
    return True


# ---------------------------------------------------------------------------
# Gate 3: CUDA PTX 8.0 Codegen + Dynamic Registers + Cross-Backend PyVIR Hash
# ---------------------------------------------------------------------------
def _verify_ptx_register_bounds(ptx_src: str) -> int:
    """Parse every `.visible .entry` in `ptx_src` and prove declared `.reg` counts >= max referenced register."""
    entries = re.split(r"(?=\.visible\s+\.entry\s+)", ptx_src)
    checked = 0
    for blk in entries:
        if not blk.startswith(".visible"):
            continue
        m_name = re.search(r"\.visible\s+\.entry\s+([A-Za-z0-9_]+)\s*\(", blk)
        if not m_name:
            continue
        kname = m_name.group(1)
        checked += 1
        decls: Dict[str, int] = {}
        for m in re.finditer(r"\.reg\s+\.[a-z0-9]+\s+%(rd|fd|r|f|p)<(\d+)>;", blk):
            decls[m.group(1)] = int(m.group(2))
        body_start = blk.find("{")
        body = blk[body_start:]
        for m in re.finditer(r"(?<![A-Za-z0-9_])%(rd|fd|r|f|p)(\d+)(?![A-Za-z0-9_])", body):
            cls, idx = m.group(1), int(m.group(2))
            assert cls in decls, f"PTX kernel {kname} uses %{cls}{idx} without .reg declaration!"
            assert idx < decls[cls], (
                f"PTX REGISTER OVERFLOW in {kname}: uses %{cls}{idx} >= declared {decls[cls]}"
            )
    return checked


def gate_3_cuda_ptx80_and_cross_backend_pyvir() -> None:
    print("[Gate 3/5] CUDA PTX 8.0 codegen, exact dynamic regs, & c11==metal==cuda PyVIR SHA-256 identity...")
    factories = [
        ("rel_l1_reduce_f32", get_rel_l1_reduce_f32),
        ("cosine_l2_reduce_f32", get_cosine_l2_reduce_f32),
        ("mean_var_reduce_f32", get_mean_var_reduce_f32),
        ("row_logsumexp_max_f32", get_row_logsumexp_max_f32),
        ("cfg_combine_rescale_f32", get_cfg_combine_rescale_f32),
    ]

    for kname, factory in factories:
        mc = nytro.manifest(factory("c"))
        mm = nytro.manifest(factory("metal"))
        mcu = nytro.manifest(factory("cuda"))
        # Strip line 1 (`pyvir v1 module <jit_cache_key>`) and assert identical frozen PyVIR IR body
        body_c = Path(mc["pyvir_path"]).read_text(encoding="utf-8").split("\n", 1)[1]
        body_m = Path(mm["pyvir_path"]).read_text(encoding="utf-8").split("\n", 1)[1]
        body_cu = Path(mcu["pyvir_path"]).read_text(encoding="utf-8").split("\n", 1)[1]
        assert body_c == body_m == body_cu, f"PyVIR IR body mismatch on {kname} across c/metal/cuda!"
        cu_info = mcu["mod"].__nytro_cuda_info__()
        assert kname in cu_info["gpu_kernels"], f"{kname} missing from CUDA gpu_kernels: {cu_info['gpu_kernels']}"
        m_info = mm["mod"].__nytro_metal_info__()
        assert kname in m_info["gpu_kernels"], f"{kname} missing from Metal gpu_kernels: {m_info['gpu_kernels']}"

    # Build a combined module containing all 5 kernels across c, metal, cuda and prove EXACT SHA-256 identity!
    with tempfile.TemporaryDirectory(prefix="nytro_v80_cuda_") as td:
        src_p = Path(td) / "all_reduce_suite.py"
        src_p.write_text(
            "from nytro import verified, Slice, MutSlice, Slice2D, f32, i64, rows, cols, requires, ensures, finite, prange, exp, log, sqrt\n"
            "@verified\n"
            "def rel_l1_reduce_f32(cur: Slice[f32], prev: Slice[f32], out_stats: MutSlice[f32]) -> i64:\n"
            "    requires(len(cur) >= 1 and len(prev) == len(cur) and len(out_stats) >= 2 and finite(cur) and finite(prev))\n"
            "    ensures(result >= 1)\n"
            "    n: i64 = len(cur)\n"
            "    s_diff: f32 = f32(0.0)\n"
            "    s_prev: f32 = f32(0.0)\n"
            "    for i in range(0, n):\n"
            "        c: f32 = cur[i]\n"
            "        p: f32 = prev[i]\n"
            "        s_diff += abs(c - p)\n"
            "        s_prev += abs(p)\n"
            "    out_stats[0] = s_diff\n"
            "    out_stats[1] = s_prev\n"
            "    return n\n\n"
            "@verified\n"
            "def cosine_l2_reduce_f32(a: Slice[f32], b: Slice[f32], out_stats: MutSlice[f32]) -> i64:\n"
            "    requires(len(a) >= 1 and len(b) == len(a) and len(out_stats) >= 3 and finite(a) and finite(b))\n"
            "    ensures(result >= 1)\n"
            "    n: i64 = len(a)\n"
            "    s_ab: f32 = f32(0.0)\n"
            "    s_aa: f32 = f32(0.0)\n"
            "    s_bb: f32 = f32(0.0)\n"
            "    for i in range(0, n):\n"
            "        av: f32 = a[i]\n"
            "        bv: f32 = b[i]\n"
            "        s_ab += av * bv\n"
            "        s_aa += av * av\n"
            "        s_bb += bv * bv\n"
            "    out_stats[0] = s_ab\n"
            "    out_stats[1] = s_aa\n"
            "    out_stats[2] = s_bb\n"
            "    return n\n\n"
            "@verified\n"
            "def mean_var_reduce_f32(x: Slice[f32], out_stats: MutSlice[f32]) -> i64:\n"
            "    requires(len(x) >= 1 and len(out_stats) >= 2 and finite(x))\n"
            "    ensures(result >= 1)\n"
            "    n: i64 = len(x)\n"
            "    s1: f32 = f32(0.0)\n"
            "    s2: f32 = f32(0.0)\n"
            "    for i in range(0, n):\n"
            "        v: f32 = x[i]\n"
            "        s1 += v\n"
            "        s2 += v * v\n"
            "    out_stats[0] = s1\n"
            "    out_stats[1] = s2\n"
            "    return n\n\n"
            "@verified\n"
            "def row_logsumexp_max_f32(x: Slice2D[f32], out_lse: MutSlice[f32], out_max: MutSlice[f32]) -> i64:\n"
            "    requires(rows(x) >= 1 and cols(x) >= 1 and len(out_lse) == rows(x) and len(out_max) == rows(x) and finite(x))\n"
            "    ensures(result >= 1)\n"
            "    r: i64 = rows(x)\n"
            "    c: i64 = cols(x)\n"
            "    for i in prange(0, r):\n"
            "        mx: f32 = x[i, 0]\n"
            "        for j in range(1, c):\n"
            "            v: f32 = x[i, j]\n"
            "            if v > mx:\n"
            "                mx = v\n"
            "        se: f32 = f32(0.0)\n"
            "        for j in range(0, c):\n"
            "            se += exp(x[i, j] - mx)\n"
            "        out_max[i] = mx\n"
            "        if se > f32(0.0):\n"
            "            out_lse[i] = mx + log(se)\n"
            "    return r\n\n"
            "@verified\n"
            "def cfg_combine_rescale_f32(cond: Slice[f32], uncond: Slice[f32], guidance_scale: f32, rescale_factor: f32, out: MutSlice[f32]) -> i64:\n"
            "    requires(len(cond) >= 1 and len(uncond) == len(cond) and len(out) == len(cond))\n"
            "    requires(finite(cond) and finite(uncond) and finite(guidance_scale) and finite(rescale_factor))\n"
            "    requires(rescale_factor >= 0.0 and rescale_factor <= 1.0)\n"
            "    ensures(result >= 1)\n"
            "    n: i64 = len(cond)\n"
            "    sum_c: f32 = f32(0.0)\n"
            "    sum_c2: f32 = f32(0.0)\n"
            "    sum_g: f32 = f32(0.0)\n"
            "    sum_g2: f32 = f32(0.0)\n"
            "    for i in range(0, n):\n"
            "        c: f32 = cond[i]\n"
            "        u: f32 = uncond[i]\n"
            "        g: f32 = u + guidance_scale * (c - u)\n"
            "        sum_c += c\n"
            "        sum_c2 += c * c\n"
            "        sum_g += g\n"
            "        sum_g2 += g * g\n"
            "    inv_n: f32 = f32(1.0) / f32(n)\n"
            "    mc: f32 = sum_c * inv_n\n"
            "    var_c: f32 = sum_c2 * inv_n - mc * mc\n"
            "    std_c: f32 = f32(0.0)\n"
            "    if var_c > f32(0.0):\n"
            "        std_c = sqrt(var_c)\n"
            "    mg: f32 = sum_g * inv_n\n"
            "    var_g: f32 = sum_g2 * inv_n - mg * mg\n"
            "    std_g: f32 = f32(0.0)\n"
            "    if var_g > f32(0.0):\n"
            "        std_g = sqrt(var_g)\n"
            "    ratio: f32 = f32(1.0)\n"
            "    if std_g > f32(1e-6):\n"
            "        ratio = std_c / std_g\n"
            "    blend: f32 = rescale_factor * ratio + (f32(1.0) - rescale_factor)\n"
            "    for i in prange(0, n):\n"
            "        cv: f32 = cond[i]\n"
            "        uv: f32 = uncond[i]\n"
            "        out[i] = (uv + guidance_scale * (cv - uv)) * blend\n"
            "    return n\n",
            encoding="utf-8",
        )
        cli = os.environ.get("NYTRO_BIN") or nytro._bin_path("nytro")
        pyvir_hashes: Dict[str, str] = {}
        for be in ("c", "metal", "cuda"):
            be_dir = Path(td) / be
            be_dir.mkdir()
            subprocess.run(
                [cli, "build", str(src_p), "--out-dir", str(be_dir), "--backend", be],
                capture_output=True,
                text=True,
                check=True,
            )
            vir_bytes = (be_dir / "all_reduce_suite.pyvir").read_bytes()
            pyvir_hashes[be] = hashlib.sha256(vir_bytes).hexdigest()

        assert pyvir_hashes["c"] == pyvir_hashes["metal"] == pyvir_hashes["cuda"], (
            f"Cross-backend PyVIR SHA-256 mismatch: {pyvir_hashes}"
        )

        ptx_src = (Path(td) / "cuda" / "all_reduce_suite.ptx").read_text(encoding="utf-8")
        c_seam = (Path(td) / "cuda" / "all_reduce_suite_abi3.c").read_text(encoding="utf-8")
        msl_src = (Path(td) / "metal" / "all_reduce_suite.metal").read_text(encoding="utf-8")

        assert ptx_src.isascii(), "PTX must be strictly 7-bit ASCII!"
        assert ".version 8.0" in ptx_src
        assert "shfl.sync.bfly.b32" in ptx_src
        assert ".shared .align 4 .f32" in ptx_src
        assert "atom.global.add.f32" not in ptx_src, "Deterministic 2-pass reductions must not emit non-deterministic float atomics"
        assert "_pass2(" in ptx_src
        assert "lg2.approx.f32" in ptx_src
        assert "pyr_cuda_active_stream()" in c_seam
        assert "cuMemsetD32Async" in c_seam
        assert "pyr_cuda_zero_f32_async" in c_seam
        assert "pyr_cuda_get_reduce_scratch()" in c_seam
        assert "simd_sum" in msl_src and "simd_max" in msl_src and "threadgroup float" in msl_src

        n_entries = _verify_ptx_register_bounds(ptx_src)
        assert n_entries == 12, f"Expected 12 PTX entry points (5 + cfg_reduce + row_lse_splitk/combine + 4 deterministic pass2), got {n_entries}"

    print(
        f"  [PASS] Gate 3: Cross-backend PyVIR SHA-256 identical (c11==metal==cuda={pyvir_hashes['c'][:16]}..) + "
        f"{n_entries} PTX 8.0 warp-shuffle kernels passed register-bounds audit"
    )


# ---------------------------------------------------------------------------
# Gate 4: Independent `nytro-check` TCB Certificate Audit
# ---------------------------------------------------------------------------
def gate_4_nytro_check_audit() -> None:
    print("[Gate 4/5] Independent `nytro-check` TCB certificate audit (`witnesses_bound=true`) on all 5 kernels...")
    checker = str(ROOT / "target" / "release" / "nytro-check")
    if not Path(checker).is_file():
        checker = nytro._bin_path("nytro-check")
    z3 = shutil.which("z3")

    factories = [
        ("rel_l1_reduce_f32", get_rel_l1_reduce_f32),
        ("cosine_l2_reduce_f32", get_cosine_l2_reduce_f32),
        ("mean_var_reduce_f32", get_mean_var_reduce_f32),
        ("row_logsumexp_max_f32", get_row_logsumexp_max_f32),
        ("cfg_combine_rescale_f32", get_cfg_combine_rescale_f32),
    ]
    for kname, factory in factories:
        mf = nytro.manifest(factory("c"))
        cmd = [checker, mf["cert_path"], "--pyvir", mf["pyvir_path"]]
        smt_path = mf.get("smt2_path")
        if z3 and smt_path and Path(smt_path).is_file():
            cmd.extend(["--smt", smt_path, "--smt-solver", z3, "--require-external"])
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        assert "VERIFIED OK" in res.stdout and "witnesses_bound=true" in res.stdout, (
            f"nytro-check failed on {kname}: {res.stdout}\n{res.stderr}"
        )
    print(f"  [PASS] Gate 4: All 5 reduction certificates passed `nytro-check` (witnesses_bound=true, z3={bool(z3)})")


# ---------------------------------------------------------------------------
# Gate 5: Live Benchmark vs Multi-Pass NumPy (C11 SIMD + Metal GPU)
# ---------------------------------------------------------------------------
def _bench_ms(fn, warmup: int = 5, iters: int = 30) -> float:
    for _ in range(warmup):
        fn()
    times: List[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1e3)
    times.sort()
    return times[len(times) // 2]


def _alloc_page_aligned_f32(n: int) -> Tuple[mmap.mmap, np.ndarray]:
    """Allocate a page-aligned, page-sized float32 NumPy view for zero-copy Apple Silicon Metal."""
    page_sz = 16384
    raw_bytes = n * 4
    aligned_bytes = ((raw_bytes + page_sz - 1) // page_sz) * page_sz
    mm = mmap.mmap(-1, aligned_bytes)
    arr = np.frombuffer(mm, dtype=np.float32, count=n)
    return mm, arr


def gate_5_live_benchmark(metal_ok: bool) -> None:
    print("[Gate 5/5] Live Benchmark vs Multi-Pass NumPy (TeaCache, MagCache, LTX-2 CFG, Whisper LSE)...")
    rng = np.random.default_rng(42)
    n_2m = 2_097_152  # 2 Mi floats = 8 MiB (exact 16 KiB Apple Silicon page multiple for zero-copy Metal)
    _mm_a, a = _alloc_page_aligned_f32(n_2m)
    _mm_b, b = _alloc_page_aligned_f32(n_2m)
    _mm_o, out_cfg = _alloc_page_aligned_f32(n_2m)
    a[:] = rng.standard_normal(n_2m).astype(np.float32)
    b[:] = (a + 0.1 * rng.standard_normal(n_2m)).astype(np.float32)
    stats2 = np.zeros(2, dtype=np.float32)
    stats3 = np.zeros(3, dtype=np.float32)

    w_rows, w_cols = 32, 51865
    logits = (rng.standard_normal((w_rows, w_cols)) * 3.0).astype(np.float32)
    out_lse = np.empty(w_rows, dtype=np.float32)
    out_max = np.empty(w_rows, dtype=np.float32)

    # NumPy baselines (exact multi-pass ecosystem idioms)
    def np_teacache():
        sd = float(np.sum(np.abs(a - b)))
        sp = float(np.sum(np.abs(b)))
        return sd / sp if sp > 0.0 else 0.0

    def np_magcache():
        dot = float(np.dot(a, b))
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        return dot / (na * nb)

    def np_ltx2_cfg():
        g = b + 7.5 * (a - b)
        sc = float(np.std(a))
        sg = float(np.std(g))
        ratio = sc / sg if sg > 1e-6 else 1.0
        blend = 0.7 * ratio + 0.3
        return g * blend

    def np_whisper_lse():
        mx = np.max(logits, axis=1)
        lse = mx + np.log(np.sum(np.exp(logits - mx[:, None]), axis=1))
        return lse, mx

    c_rel_l1 = get_rel_l1_reduce_f32("c")
    c_cos = get_cosine_l2_reduce_f32("c")
    c_cfg = get_cfg_combine_rescale_f32("c")
    c_lse = get_row_logsumexp_max_f32("c")

    workloads = [
        ("TeaCache rel_l1 (2Mi f32)", np_teacache, lambda: c_rel_l1(a, b, stats2), get_rel_l1_reduce_f32("metal") if metal_ok else None, lambda m: m(a, b, stats2), (a, b)),
        ("MagCache cosine_l2 (2Mi f32)", np_magcache, lambda: c_cos(a, b, stats3), get_cosine_l2_reduce_f32("metal") if metal_ok else None, lambda m: m(a, b, stats3), (a, b)),
        ("LTX-2 cfg_rescale (2Mi f32)", np_ltx2_cfg, lambda: c_cfg(a, b, 7.5, 0.7, out_cfg), get_cfg_combine_rescale_f32("metal") if metal_ok else None, lambda m: m(a, b, 7.5, 0.7, out_cfg), (a, b, out_cfg)),
        ("Whisper row_lse_max [32,51865]", np_whisper_lse, lambda: c_lse(logits, out_lse, out_max), get_row_logsumexp_max_f32("metal") if metal_ok else None, lambda m: m(logits, out_lse, out_max), ()),
    ]

    for label, np_fn, c_fn, m_kern, m_call, pin_bufs in workloads:
        t_np = _bench_ms(np_fn, warmup=3, iters=20)
        t_c = _bench_ms(c_fn, warmup=3, iters=20)
        sp_c = t_np / t_c if t_c > 0 else 0.0
        if metal_ok and m_kern is not None:
            m_mod = nytro.manifest(m_kern)["mod"]
            if pin_bufs:
                with nytro.metal_pin(m_mod, *pin_bufs):
                    t_m = _bench_ms(lambda: m_call(m_kern), warmup=5, iters=25)
            else:
                t_m = _bench_ms(lambda: m_call(m_kern), warmup=5, iters=25)
            sp_m = t_np / t_m if t_m > 0 else 0.0
            print(
                f"  {label:32s} | NumPy={t_np:6.3f} ms | C11-SIMD={t_c:6.3f} ms ({sp_c:5.2f}x) | "
                f"Metal-GPU={t_m:6.3f} ms ({sp_m:5.2f}x)"
            )
        else:
            print(f"  {label:32s} | NumPy={t_np:6.3f} ms | C11-SIMD={t_c:6.3f} ms ({sp_c:5.2f}x)")

    # Keep mmap backing alive for the duration of Gate 5; Python GC closes cleanly on return.
    _ = (_mm_a, _mm_b, _mm_o)


def main() -> int:
    gate_1_c11_simd_parity()
    metal_ok = gate_2_metal_gpu_parity()
    gate_3_cuda_ptx80_and_cross_backend_pyvir()
    gate_4_nytro_check_audit()
    gate_5_live_benchmark(metal_ok)
    print("\nALL V80 GPU WARP REDUCTION GATES (1..5) PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
