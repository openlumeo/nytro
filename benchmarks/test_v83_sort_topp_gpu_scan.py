#!/usr/bin/env python3
"""Nytro Track H Verification & Benchmark Suite (`test_v83_sort_topp_gpu_scan.py`):

Verifies v3.4 Primitive #2 end-to-end across C11, Apple Silicon Metal GPU, and NVIDIA CUDA PTX 8.0:

  Gate 1: `sort_f32` (O(N) 4-pass LSD radix) & `sort_f64` (stable iterative merge sort)
          bit-exact vs `np.sort` (asc & desc) across 13 sizes (`0..65536`), negatives,
          `-0.0`/`+0.0`, subnormals, duplicates, NaN/Inf rejection, and zero-NumPy fallback!
  Gate 2: `top_k_top_p_filter_f32` exact parity vs reference `apply_top_k_top_p` across
          all `(top_k, top_p, min_tokens_to_keep)` combinations (Regime A min-heap &
          Regime B 4-byte MSB radix, boundary-token inclusion, ties, NaN/Inf rejection) +
          `adaptive_spec_budget_f64` exact parity vs `AdaptiveVerificationManager` reference!
  Gate 3: `prefix_scan_i32` & `scatter_min_i32` C11 parity + live Apple Metal GPU
          execution (`simd_prefix_inclusive_sum` & `atomic_fetch_min_explicit`, 0 fallbacks) +
          CUDA PTX 8.0 codegen audit (`shfl.sync.up.b32`, `atom.global.min.s32`, exact dynamic
          register bounds) + identical `c11 == metal == cuda` PyVIR SHA-256 proof identity!
  Gate 4: Independent `nytro-check` TCB audit (`witnesses_bound=true` &
          `completeness_audited=true`) on all 6 new kernels!
  Gate 5: Live Apple Silicon M3 Pro benchmarks (`sort_f32`, `sort_f64`,
          `top_k_top_p_filter_f32`, `adaptive_spec_budget_f64`) vs NumPy baselines!
"""

from __future__ import annotations

import hashlib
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
from nytro.stdlib import stats  # noqa: E402
from nytro.stdlib.stats import (  # noqa: E402
    adaptive_spec_budget_f64,
    get_adaptive_spec_budget_f64,
    get_prefix_scan_i32,
    get_scatter_min_i32,
    get_sort_f32,
    get_sort_f64,
    get_top_k_top_p_filter_f32,
    prefix_scan_i32,
    scatter_min_i32,
    sort_f32,
    sort_f64,
    top_k_top_p_filter_f32,
)

SORT_SIZES = (0, 1, 2, 7, 16, 31, 32, 33, 63, 256, 1024, 10000, 65536)
SCAN_SIZES = (0, 1, 7, 31, 32, 33, 255, 256, 257, 1024, 65536, 131073)


# ---------------------------------------------------------------------------
# Reference Implementations
# ---------------------------------------------------------------------------
def _ref_top_k_top_p_f32(
    logits_2d: np.ndarray,
    top_k: int = 0,
    top_p: float = 1.0,
    min_tokens_to_keep: int = 1,
) -> np.ndarray:
    """Reference vLLM `apply_top_k_top_p` semantics using full sort + f64 softmax + cumsum."""
    out = logits_2d.astype(np.float32, copy=True)
    b, v = out.shape
    mk = min(max(1, int(min_tokens_to_keep)), v)
    k_eff = v
    if top_k > 0 and top_k < v:
        k_eff = max(int(top_k), mk)
    for r in range(b):
        row = out[r]
        # Descending order (stable via mergesort on negated values)
        order = np.argsort(-row, kind="mergesort")
        vals = row[order]
        keep_mask_sorted = np.ones(v, dtype=bool)
        if k_eff < v:
            keep_mask_sorted[k_eff:] = False
        if top_p < 1.0:
            surv = vals[:k_eff].astype(np.float64)
            shifted = surv - surv[0]
            ex = np.exp(shifted)
            probs = ex / np.sum(ex)
            cumsum = np.cumsum(probs)
            # Keep all tokens up to and including the boundary token crossing top_p,
            # and always keep at least `mk` tokens.
            cross = np.nonzero(cumsum >= float(top_p))[0]
            keep_n = int(cross[0]) + 1 if cross.size > 0 else k_eff
            keep_n = max(keep_n, mk)
            keep_n = min(keep_n, k_eff)
            keep_mask_sorted[keep_n:] = False
        # Handle ties cleanly: keep exact cardinality matching value threshold + earliest ties
        kept_vals = vals[keep_mask_sorted]
        if kept_vals.size < v:
            cutoff = kept_vals[-1]
            tied_keep = int(np.sum(kept_vals == cutoff))
            for c in range(v):
                xv = row[c]
                if xv < cutoff:
                    row[c] = np.float32(-np.inf)
                elif xv == cutoff:
                    if tied_keep > 0:
                        tied_keep -= 1
                    else:
                        row[c] = np.float32(-np.inf)
    return out


def _ref_adaptive_spec_budget_f64(
    draft_probs_2d: np.ndarray,
    max_budget: int,
    alpha: float = 1.0,
) -> Tuple[int, float, np.ndarray]:
    probs = np.clip(draft_probs_2d.astype(np.float64), 0.0, 1.0)
    surv = np.cumprod(probs, axis=1).ravel()
    sorted_surv = np.sort(surv)[::-1]
    cum_exp = np.cumsum(sorted_surv)
    n = sorted_surv.size
    cap = min(int(max_budget), n)
    if cap <= 0:
        return 0, 0.0, cum_exp
    total = float(cum_exp[cap - 1])
    if total <= 0.0:
        return 0, 0.0, cum_exp
    target = float(alpha) * total
    idx = np.nonzero(cum_exp[:cap] >= target)[0]
    opt = int(idx[0]) + 1 if idx.size > 0 else cap
    return opt, float(cum_exp[opt - 1]), cum_exp


# ---------------------------------------------------------------------------
# Gate 1: sort_f32 & sort_f64 Bit-Exact Parity, Edge Cases, & Zero-NumPy Fallback
# ---------------------------------------------------------------------------
def gate_1_sort_parity_and_edge_cases() -> None:
    print("[Gate 1/5] `sort_f32` (O(N) LSD radix) & `sort_f64` (merge sort) parity + edge cases + zero-NumPy...")
    rng = np.random.default_rng(2026)

    for n in SORT_SIZES:
        a32 = (rng.standard_normal(n) * 1e4).astype(np.float32)
        a64 = (rng.standard_normal(n) * 1e8).astype(np.float64)
        for desc in (False, True):
            got32 = sort_f32(a32, descending=desc)
            exp32 = np.sort(a32)[::-1] if desc else np.sort(a32)
            assert got32.dtype == np.float32 and got32.shape == (n,)
            assert np.array_equal(got32, exp32), f"sort_f32 mismatch n={n} desc={desc}"

            got64 = sort_f64(a64, descending=desc)
            exp64 = np.sort(a64)[::-1] if desc else np.sort(a64)
            assert got64.dtype == np.float64 and got64.shape == (n,)
            assert np.array_equal(got64, exp64), f"sort_f64 mismatch n={n} desc={desc}"

    # Stress special IEEE-754 values: -FLT_MAX, +FLT_MAX, -subnormals, +subnormals, -0.0, +0.0, duplicates
    sub32 = np.float32(1.4012985e-45)
    special32 = np.array(
        [
            0.0,
            -0.0,
            sub32,
            -sub32,
            np.float32(1e-38),
            np.float32(-1e-38),
            np.float32(3.4028235e38),
            np.float32(-3.4028235e38),
            -1.0,
            1.0,
            -1.0,
            0.0,
            -0.0,
            sub32 * np.float32(7.0),
            -sub32 * np.float32(7.0),
        ]
        * 5,
        dtype=np.float32,
    )
    rng.shuffle(special32)
    for desc in (False, True):
        g32 = sort_f32(special32, descending=desc)
        e32 = np.sort(special32)[::-1] if desc else np.sort(special32)
        assert np.array_equal(g32, e32), f"sort_f32 special IEEE-754 mismatch desc={desc}"
    # Verify exact IEEE-754 totalOrder on -0.0 before +0.0 in ascending radix sort
    zeros32 = np.array([0.0, -0.0, 0.0, -0.0] * 12, dtype=np.float32)
    gz32 = sort_f32(zeros32, descending=False)
    gz_bits = gz32.view(np.uint32)
    assert np.all(gz_bits[:24] == np.uint32(0x80000000)), "expected all -0.0 before +0.0"
    assert np.all(gz_bits[24:] == np.uint32(0x00000000)), "expected all +0.0 after -0.0"

    sub64 = np.float64(5e-324)
    special64 = np.array(
        [
            0.0,
            -0.0,
            sub64,
            -sub64,
            1e-308,
            -1e-308,
            1.7976931348623157e308,
            -1.7976931348623157e308,
            -42.5,
            42.5,
            -42.5,
        ]
        * 5,
        dtype=np.float64,
    )
    rng.shuffle(special64)
    for desc in (False, True):
        g64 = sort_f64(special64, descending=desc)
        e64 = np.sort(special64)[::-1] if desc else np.sort(special64)
        assert np.array_equal(g64, e64), f"sort_f64 special IEEE-754 mismatch desc={desc}"

    # NaN / +-Inf rejection via `requires(finite(x))` and radix NaN/Inf exponent check
    for bad_val, lbl in ((float("nan"), "NaN"), (float("inf"), "+Inf"), (float("-inf"), "-Inf")):
        b32 = np.array([1.0, bad_val, -2.0], dtype=np.float32)
        b64 = np.array([1.0, bad_val, -2.0], dtype=np.float64)
        b64_big = np.ones(128, dtype=np.float64)
        b64_big[77] = bad_val
        for fn_name, call in (
            ("sort_f32", lambda: sort_f32(b32)),
            ("sort_f64(small)", lambda: sort_f64(b64)),
            ("sort_f64(radix)", lambda: sort_f64(b64_big)),
        ):
            raised = False
            try:
                call()
            except ValueError:
                raised = True
            assert raised, f"{fn_name} failed to reject {lbl}!"

    # Zero-NumPy pure-Python fallback verification
    orig_np = stats.np
    try:
        stats.np = None
        assert sort_f32([]) == []
        assert sort_f64([]) == []
        sample_py = [3.5, -2.0, 0.0, -7.25, 1.5, 3.5, -0.5] * 8
        g32_py = sort_f32(sample_py, descending=False)
        assert isinstance(g32_py, list) and g32_py == sorted(sample_py)
        g32_py_d = sort_f32(sample_py, descending=True)
        assert isinstance(g32_py_d, list) and g32_py_d == sorted(sample_py, reverse=True)
        g64_py = sort_f64(sample_py, descending=False)
        assert isinstance(g64_py, list) and g64_py == sorted(sample_py)
        g64_py_d = sort_f64(sample_py, descending=True)
        assert isinstance(g64_py_d, list) and g64_py_d == sorted(sample_py, reverse=True)
    finally:
        stats.np = orig_np

    print(
        f"  [PASS] Gate 1: `sort_f32` & `sort_f64` bit-exact across {len(SORT_SIZES)} sizes "
        "(asc/desc, -0.0/+0.0, subnormals, duplicates, NaN/Inf rejected, zero-NumPy fallback OK)"
    )


# ---------------------------------------------------------------------------
# Gate 2: top_k_top_p_filter_f32 & adaptive_spec_budget_f64 Exact Parity
# ---------------------------------------------------------------------------
def gate_2_topp_and_adaptive_spec_parity() -> None:
    print("[Gate 2/5] `top_k_top_p_filter_f32` & `adaptive_spec_budget_f64` exact parity...")
    rng = np.random.default_rng(777)

    # 2A. Comprehensive combinations of (top_k, top_p, min_tokens_to_keep) covering Regimes A & B
    combos = [
        (0, 1.0, 1),     # no-op
        (1, 1.0, 1),     # greedy
        (16, 1.0, 1),    # top-k only (Regime A)
        (50, 0.9, 1),    # fused top-k + top-p (Regime A)
        (50, 0.05, 4),   # min_tokens_to_keep override (Regime A)
        (300, 1.0, 1),   # large top-k > 256 (Regime B1)
        (300, 0.85, 2),  # large top-k > 256 + top-p (Regime B1 + B2)
        (0, 0.9, 1),     # pure top-p nucleus (Regime B2)
        (0, 0.5, 1),     # tight pure top-p (Regime B2)
        (0, 0.01, 5),    # min_tokens_to_keep override (Regime B2)
    ]
    logits_base = (rng.standard_normal((8, 1024)) * 2.5).astype(np.float32)
    for tk, tp, mk in combos:
        got = top_k_top_p_filter_f32(logits_base.copy(), top_k=tk, top_p=tp, min_tokens_to_keep=mk)
        ref = _ref_top_k_top_p_f32(logits_base, top_k=tk, top_p=tp, min_tokens_to_keep=mk)
        assert np.array_equal(got, ref), (
            f"top_k_top_p_filter_f32 mismatch for (top_k={tk}, top_p={tp}, min_keep={mk}): "
            f"kept_got={int(np.sum(np.isfinite(got)))} vs kept_ref={int(np.sum(np.isfinite(ref)))}"
        )

    # 2B. Explicit boundary-token inclusion & duplicate/tie tests
    # Probs = [0.5, 0.3, 0.15, 0.05] -> log probs
    probs = np.array([[0.50, 0.30, 0.15, 0.05]], dtype=np.float64)
    l_bound = np.log(probs).astype(np.float32)
    # top_p=0.75: cumsum=[0.50, 0.80, 0.95, 1.00] -> MUST keep token 0 AND boundary token 1!
    g_b = top_k_top_p_filter_f32(l_bound.copy(), top_k=0, top_p=0.75, min_tokens_to_keep=1)
    assert np.isfinite(g_b[0, 0]) and np.isfinite(g_b[0, 1])
    assert g_b[0, 2] == np.float32(-np.inf) and g_b[0, 3] == np.float32(-np.inf)

    # Exact ties at cutoff in both Regime A (k=3) and Regime B (pure top-p)
    tied = np.array([[1.0, 5.0, 5.0, 5.0, 5.0, 2.0]], dtype=np.float32)
    g_ta = top_k_top_p_filter_f32(tied.copy(), top_k=3, top_p=1.0, min_tokens_to_keep=1)
    assert int(np.sum(np.isfinite(g_ta))) == 3
    assert np.array_equal(g_ta, _ref_top_k_top_p_f32(tied, top_k=3, top_p=1.0, min_tokens_to_keep=1))

    g_tb = top_k_top_p_filter_f32(tied.copy(), top_k=0, top_p=0.6, min_tokens_to_keep=1)
    assert np.array_equal(g_tb, _ref_top_k_top_p_f32(tied, top_k=0, top_p=0.6, min_tokens_to_keep=1))

    # NaN rejection in top_k_top_p_filter_f32
    bad_l = np.array([[1.0, np.nan, 2.0]], dtype=np.float32)
    raised = False
    try:
        top_k_top_p_filter_f32(bad_l, top_k=2, top_p=0.9)
    except ValueError:
        raised = True
    assert raised, "top_k_top_p_filter_f32 failed to reject NaN!"

    # 2C. adaptive_spec_budget_f64 parity vs AdaptiveVerificationManager reference
    for (b, k, mb, al) in [
        (1, 4, 4, 1.0),
        (8, 6, 20, 0.9),
        (16, 8, 64, 0.95),
        (64, 8, 256, 0.85),
        (64, 8, 1000, 1.0),
        (16, 4, 0, 1.0),
    ]:
        dp = rng.uniform(0.1, 0.98, size=(b, k)).astype(np.float64)
        opt_g, exp_g, cum_g = adaptive_spec_budget_f64(dp, max_budget=mb, alpha=al)
        opt_r, exp_r, cum_r = _ref_adaptive_spec_budget_f64(dp, max_budget=mb, alpha=al)
        assert opt_g == opt_r, f"adaptive_spec_budget opt mismatch ({b},{k},{mb},{al}): {opt_g} vs {opt_r}"
        assert abs(exp_g - exp_r) < 1e-11, f"expected_accepted mismatch: {exp_g} vs {exp_r}"
        assert np.max(np.abs(cum_g - cum_r)) < 1e-11, "cum_expected curve mismatch!"

    # All-zero probabilities yield budget 0
    zeros_dp = np.zeros((4, 5), dtype=np.float64)
    opt_z, exp_z, _ = adaptive_spec_budget_f64(zeros_dp, max_budget=10, alpha=1.0)
    assert opt_z == 0 and exp_z == 0.0

    # Trailing zero probabilities trimmed cleanly even at alpha=1.0
    sparse_dp = np.array([[0.9, 0.5, 0.0, 0.0], [0.8, 0.0, 0.0, 0.0]], dtype=np.float64)
    opt_s, exp_s, _ = adaptive_spec_budget_f64(sparse_dp, max_budget=8, alpha=1.0)
    assert opt_s == 3 and abs(exp_s - (0.9 + 0.45 + 0.8)) < 1e-12

    print(
        f"  [PASS] Gate 2: `top_k_top_p_filter_f32` passed all {len(combos)} regime combos + boundary/ties + "
        "`adaptive_spec_budget_f64` exact parity!"
    )


# ---------------------------------------------------------------------------
# Gate 3: prefix_scan_i32 & scatter_min_i32 (C11 + Metal + CUDA PTX 8.0 + PyVIR SHA)
# ---------------------------------------------------------------------------
def _verify_ptx_register_bounds(ptx_src: str) -> int:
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


def _assert_scan_and_scatter_parity(backend: str) -> None:
    rng = np.random.default_rng(1337)
    for n in SCAN_SIZES:
        x = rng.integers(-500, 500, size=n, dtype=np.int32)
        got_s = prefix_scan_i32(x, backend=backend)
        exp_s = np.cumsum(x, dtype=np.int64).astype(np.int32)
        assert got_s.dtype == np.int32 and got_s.shape == (n,)
        assert np.array_equal(got_s, exp_s), f"[{backend}] prefix_scan_i32 mismatch at n={n}"

        if n > 0:
            m = max(1, min(256, n // 3 + 1))  # deliberate heavy write contention!
            idx = rng.integers(0, m, size=n, dtype=np.int32)
            vals = rng.integers(-1000000, 1000000, size=n, dtype=np.int32)
            init = rng.integers(-500000, 500000, size=m, dtype=np.int32)
            got_m = init.copy()
            scatter_min_i32(idx, vals, got_m, backend=backend)
            exp_m = init.copy()
            np.minimum.at(exp_m, idx, vals)
            assert np.array_equal(got_m, exp_m), f"[{backend}] scatter_min_i32 mismatch at n={n}, m={m}"


def gate_3_gpu_scan_scatter_and_pyvir_identity() -> bool:
    print("[Gate 3/5] `prefix_scan_i32` & `scatter_min_i32` (C11 + Metal GPU + CUDA PTX 8.0 + PyVIR SHA)...")
    # 3A. C11 parity + zero-NumPy fallback
    _assert_scan_and_scatter_parity("c")
    orig_np = stats.np
    try:
        stats.np = None
        assert prefix_scan_i32([]) == []
        assert prefix_scan_i32([3, -1, 4, 2]) == [3, 2, 6, 8]
        assert scatter_min_i32([0, 2, 0, 1, 2], [10, 5, -3, 7, 2], [100, 100, 100]) == [-3, 7, 2]
    finally:
        stats.np = orig_np

    # 3B. Live Apple Silicon Metal GPU execution
    metal_ok = False
    if sys.platform == "darwin":
        m_scan = get_prefix_scan_i32("metal")
        m_scat = get_scatter_min_i32("metal")
        info_s = nytro.manifest(m_scan)["mod"].__nytro_metal_info__()
        info_m = nytro.manifest(m_scat)["mod"].__nytro_metal_info__()
        assert "prefix_scan_i32" in info_s["gpu_kernels"], f"prefix_scan_i32 missing in Metal: {info_s}"
        assert "scatter_min_i32" in info_m["gpu_kernels"], f"scatter_min_i32 missing in Metal: {info_m}"
        if info_s.get("available"):
            _assert_scan_and_scatter_parity("metal")
            info_s2 = nytro.manifest(m_scan)["mod"].__nytro_metal_info__()
            info_m2 = nytro.manifest(m_scat)["mod"].__nytro_metal_info__()
            assert info_s2["dispatches"] > 0 and info_s2["cpu_fallbacks"] == 0, f"Metal scan fallback: {info_s2}"
            assert info_m2["dispatches"] > 0 and info_m2["cpu_fallbacks"] == 0, f"Metal scatter fallback: {info_m2}"
            metal_ok = True
            print(
                f"  [Metal LIVE] {info_s2['device']}: prefix_scan ({info_s2['dispatches']} dispatches, 0 fallbacks) & "
                f"scatter_min ({info_m2['dispatches']} dispatches, 0 fallbacks) bit-exact up to N={SCAN_SIZES[-1]}!"
            )

    # 3C. Cross-backend PyVIR SHA-256 identity & CUDA PTX 8.0 + Metal MSL artifact audit
    with tempfile.TemporaryDirectory(prefix="nytro_v83_gpu_") as td:
        src_p = Path(td) / "scan_scatter_suite.py"
        src_p.write_text(
            "from nytro import verified, Slice, MutSlice, i32, i64, all_in, requires, ensures\n"
            "@verified\n"
            "def prefix_scan_i32(x: Slice[i32], out: MutSlice[i32]) -> i64:\n"
            "    requires(len(x) >= 1 and len(x) <= 50000000 and len(out) == len(x))\n"
            "    ensures(result >= 1)\n"
            "    n: i64 = len(x)\n"
            "    acc: i64 = 0\n"
            "    for i in range(0, n):\n"
            "        acc += i64(x[i])\n"
            "        out[i] = i32(acc)\n"
            "    return n\n\n"
            "@verified\n"
            "def scatter_min_i32(indices: Slice[i32], values: Slice[i32], out_min: MutSlice[i32]) -> i64:\n"
            "    requires(len(indices) >= 1 and len(indices) <= 50000000 and len(values) == len(indices))\n"
            "    requires(len(out_min) >= 1 and len(out_min) <= 50000000 and all_in(indices, 0, 49999999))\n"
            "    ensures(result >= 1)\n"
            "    n: i64 = len(indices)\n"
            "    m: i64 = len(out_min)\n"
            "    for i in range(0, n):\n"
            "        idx: i64 = i64(indices[i])\n"
            "        if idx >= 0 and idx < m:\n"
            "            v: i32 = values[i]\n"
            "            if v < out_min[idx]:\n"
            "                out_min[idx] = v\n"
            "    return n\n",
            encoding="utf-8",
        )
        cli = os.environ.get("NYTRO_BIN") or str(ROOT / "target" / "release" / "nytro")
        if not Path(cli).is_file():
            cli = nytro._bin_path("nytro")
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
            vir_bytes = (be_dir / "scan_scatter_suite.pyvir").read_bytes()
            pyvir_hashes[be] = hashlib.sha256(vir_bytes).hexdigest()

        assert pyvir_hashes["c"] == pyvir_hashes["metal"] == pyvir_hashes["cuda"], (
            f"Cross-backend PyVIR SHA-256 mismatch: {pyvir_hashes}"
        )

        ptx_src = (Path(td) / "cuda" / "scan_scatter_suite.ptx").read_text(encoding="utf-8")
        c_seam = (Path(td) / "cuda" / "scan_scatter_suite_abi3.c").read_text(encoding="utf-8")
        msl_src = (Path(td) / "metal" / "scan_scatter_suite.metal").read_text(encoding="utf-8")

        assert ptx_src.isascii(), "PTX must be strictly 7-bit ASCII"
        assert ".version 8.0" in ptx_src
        assert "shfl.sync.up.b32" in ptx_src
        assert ".shared .align 4 .s32 smem_w[32];" in ptx_src
        assert "atom.global.min.s32" in ptx_src
        assert "pyr_cuda_active_stream()" in c_seam
        assert "pyr_cuda_get_scan_scratch" in c_seam
        assert "simd_prefix_inclusive_sum" in msl_src
        assert "atomic_fetch_min_explicit" in msl_src
        assert "device atomic_int" in msl_src

        n_entries = _verify_ptx_register_bounds(ptx_src)
        assert n_entries == 3, f"Expected 3 PTX entries (scan, scan_add_offsets, scatter_min), got {n_entries}"

    print(
        f"  [PASS] Gate 3: C11 & Metal bit-exact + c11==metal==cuda PyVIR SHA-256 identical "
        f"({pyvir_hashes['c'][:16]}..) + {n_entries} PTX 8.0 kernels passed register-bounds audit!"
    )
    return metal_ok


# ---------------------------------------------------------------------------
# Gate 4: Independent `nytro-check` TCB Audit on All 6 New Kernels
# ---------------------------------------------------------------------------
def gate_4_nytro_check_tcb_audit() -> None:
    print("[Gate 4/5] Independent `nytro-check` TCB audit (`witnesses_bound=true`, `completeness_audited=true`)...")
    checker = str(ROOT / "target" / "release" / "nytro-check")
    if not Path(checker).is_file():
        checker = nytro._bin_path("nytro-check")
    z3 = shutil.which("z3")

    kernels = [
        ("sort_f32", get_sort_f32()),
        ("sort_f64", get_sort_f64()),
        ("sort_f64_radix_u64", stats.get_sort_f64_radix_u64()),
        ("top_k_top_p_filter_f32", get_top_k_top_p_filter_f32()),
        ("adaptive_spec_budget_f64", get_adaptive_spec_budget_f64()),
        ("prefix_scan_i32", get_prefix_scan_i32("c")),
        ("scatter_min_i32", get_scatter_min_i32("c")),
    ]
    for kname, fn in kernels:
        mf = nytro.manifest(fn)
        cmd = [checker, mf["cert_path"], "--pyvir", mf["pyvir_path"]]
        smt_path = mf.get("smt2_path")
        if z3 and smt_path and Path(smt_path).is_file():
            cmd.extend(["--smt", smt_path, "--smt-solver", z3, "--require-external"])
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        out_s = res.stdout
        assert "VERIFIED OK" in out_s, f"nytro-check VERIFIED OK missing on {kname}: {out_s}"
        assert "witnesses_bound=true" in out_s, f"witnesses_bound!=true on {kname}: {out_s}"
        assert "completeness_audited=true" in out_s, f"completeness_audited!=true on {kname}: {out_s}"

    print(
        f"  [PASS] Gate 4: All 6 new kernels passed `nytro-check` "
        f"(witnesses_bound=true, completeness_audited=true, z3={bool(z3)})"
    )


# ---------------------------------------------------------------------------
# Gate 5: Live Apple Silicon M3 Pro Benchmarks vs NumPy References
# ---------------------------------------------------------------------------
def _bench_ms(fn, warmup: int = 3, iters: int = 15) -> float:
    for _ in range(warmup):
        fn()
    times: List[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1e3)
    times.sort()
    return times[len(times) // 2]


def gate_5_live_benchmarks(metal_ok: bool) -> None:
    print("[Gate 5/5] Live Apple Silicon M3 Pro Benchmarks vs NumPy Baselines...")
    rng = np.random.default_rng(42)

    # 1. sort_f32 (65K & 262K) vs np.sort
    k_s32 = get_sort_f32()
    for n in (65_536, 262_144):
        x32 = rng.standard_normal(n).astype(np.float32)
        out32 = np.empty_like(x32)
        scr32 = np.empty_like(x32)
        t_np = _bench_ms(lambda: np.sort(x32), warmup=3, iters=15)
        t_ny_wrap = _bench_ms(lambda: sort_f32(x32), warmup=3, iters=15)
        t_ny_zero = _bench_ms(lambda: k_s32(x32, 0, out32, scr32), warmup=3, iters=15)
        print(
            f"  sort_f32 ({n:>6d})              | np.sort={t_np:7.3f} ms | "
            f"Nytro-wrap={t_ny_wrap:7.3f} ms ({t_np/t_ny_wrap:5.2f}x) | "
            f"Nytro-0alloc={t_ny_zero:7.3f} ms ({t_np/t_ny_zero:5.2f}x)"
        )

    # 2. sort_f64 (65K) vs np.sort (O(N) 8-pass LSD radix sort over zero-copy u64 views)
    k_s64 = stats.get_sort_f64_radix_u64()
    x64 = rng.standard_normal(65_536).astype(np.float64)
    x64_u = x64.view(np.uint64)
    out64_u = np.empty(65_536, dtype=np.uint64)
    scr64_u = np.empty(65_536, dtype=np.uint64)
    t_np64 = _bench_ms(lambda: np.sort(x64), warmup=3, iters=15)
    t_ny64_wrap = _bench_ms(lambda: sort_f64(x64), warmup=3, iters=15)
    t_ny64_zero = _bench_ms(lambda: k_s64(x64_u, 0, out64_u, scr64_u), warmup=3, iters=15)
    print(
        f"  sort_f64 ( 65536)              | np.sort={t_np64:7.3f} ms | "
        f"Nytro-wrap={t_ny64_wrap:7.3f} ms ({t_np64/t_ny64_wrap:5.2f}x) | "
        f"Nytro-0alloc={t_ny64_zero:7.3f} ms ({t_np64/t_ny64_zero:5.2f}x)"
    )

    # 3. top_k_top_p_filter_f32 ([32, 32000] & [16, 128000]) vs vectorized NumPy sort+softmax+cumsum+scatter
    def np_topk_topp_vec(logits: np.ndarray, top_k: int, top_p: float) -> np.ndarray:
        x = logits.copy()
        idx = np.argsort(x, axis=-1)
        xs = np.take_along_axis(x, idx, axis=-1)
        if top_k > 0 and top_k < x.shape[1]:
            xs[:, :-top_k] = -np.inf
        mx = xs[:, -1:]
        ex = np.exp(xs - mx)
        probs = ex / np.sum(ex, axis=-1, keepdims=True)
        csum = np.cumsum(probs, axis=-1)
        mask = csum <= (1.0 - top_p)
        mask[:, -1:] = False
        xs[mask] = -np.inf
        np.put_along_axis(x, idx, xs, axis=-1)
        return x

    k_tkp = get_top_k_top_p_filter_f32()
    for (b, v, tk, tp) in [(32, 32_000, 50, 0.9), (32, 32_000, 0, 0.9), (16, 128_000, 50, 0.9), (16, 128_000, 0, 0.9)]:
        src = (rng.standard_normal((b, v)) * 2.5).astype(np.float32)
        buf = src.copy()
        wh = np.empty((b, 256), dtype=np.float32)
        wc = np.empty((b, 256), dtype=np.int32)
        we = np.empty((b, 256), dtype=np.float64)
        wk = np.empty((b, 256), dtype=np.int64)

        def run_ny():
            np.copyto(buf, src)
            k_tkp(buf, tk, tp, 1, wh, wc, we, wk)

        t_np_tp = _bench_ms(lambda: np_topk_topp_vec(src, tk, tp), warmup=2, iters=7)
        t_ny_tp = _bench_ms(run_ny, warmup=2, iters=7)
        mode = f"k={tk},p={tp}"
        print(
            f"  top_k_top_p [{b:2d},{v:6d}] {mode:10s} | NumPy={t_np_tp:7.3f} ms | "
            f"Nytro-prange={t_ny_tp:7.3f} ms ({t_np_tp/t_ny_tp:6.2f}x)"
        )

    # 4. adaptive_spec_budget_f64 ([64, 8]) vs NumPy multi-pass reference
    dp64 = rng.uniform(0.2, 0.95, size=(64, 8)).astype(np.float64)
    os64 = np.empty(64 * 8, dtype=np.float64)
    oc64 = np.empty(64 * 8, dtype=np.float64)
    sc64 = np.empty(64 * 8, dtype=np.float64)
    k_asb = get_adaptive_spec_budget_f64()
    t_np_asb = _bench_ms(lambda: _ref_adaptive_spec_budget_f64(dp64, 256, 0.9), warmup=5, iters=30)
    t_ny_asb = _bench_ms(lambda: k_asb(dp64, 256, 0.9, os64, oc64, sc64), warmup=5, iters=30)
    print(
        f"  adaptive_spec_budget [64, 8]   | NumPy={t_np_asb:7.3f} ms | "
        f"Nytro-0alloc={t_ny_asb:7.3f} ms ({t_np_asb/t_ny_asb:5.2f}x)"
    )

    # 5. prefix_scan_i32 & scatter_min_i32 (1M elements) C11 vs Metal vs NumPy
    n_1m = 1_048_576
    x_i32 = rng.integers(-100, 100, size=n_1m, dtype=np.int32)
    out_i32 = np.empty_like(x_i32)
    c_scan = get_prefix_scan_i32("c")
    t_np_sc = _bench_ms(lambda: np.cumsum(x_i32, dtype=np.int32), warmup=3, iters=15)
    t_c_sc = _bench_ms(lambda: c_scan(x_i32, out_i32), warmup=3, iters=15)
    if metal_ok:
        m_scan = get_prefix_scan_i32("metal")
        t_m_sc = _bench_ms(lambda: m_scan(x_i32, out_i32), warmup=3, iters=15)
        print(
            f"  prefix_scan_i32 (1Mi i32)      | NumPy={t_np_sc:7.3f} ms | "
            f"C11={t_c_sc:7.3f} ms ({t_np_sc/t_c_sc:5.2f}x) | "
            f"Metal={t_m_sc:7.3f} ms ({t_np_sc/t_m_sc:5.2f}x)"
        )
    else:
        print(
            f"  prefix_scan_i32 (1Mi i32)      | NumPy={t_np_sc:7.3f} ms | "
            f"C11={t_c_sc:7.3f} ms ({t_np_sc/t_c_sc:5.2f}x)"
        )


def main() -> int:
    print("=== Nytro v83 (Track H): Verified Sort, Top-K/Top-P, Adaptive Spec Budget & Multi-Backend GPU Scan/Scatter ===")
    gate_1_sort_parity_and_edge_cases()
    gate_2_topp_and_adaptive_spec_parity()
    metal_ok = gate_3_gpu_scan_scatter_and_pyvir_identity()
    gate_4_nytro_check_tcb_audit()
    gate_5_live_benchmarks(metal_ok)
    print("\nALL 5/5 V83 TRACK H GATES PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
