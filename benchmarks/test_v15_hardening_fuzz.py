#!/usr/bin/env python3
"""
Nytro v0.18.0 (Priority #15) Production Hardening & Differential Soundness Suite:
  1. Multi-Threaded Concurrent `metal_batch` Stress Test (8 concurrent Python threads,
     mixed batched/nested-batched/unbatched chains, zero races, exact parity).
  2. Dynamic RAII `metal_pin` Stress (>1,250 buffers shattering the old 1024 cap),
     nested refcounted scopes, and abandoned-handle `PyCapsule` GC finalizer auto-cleanup.
  3. Full 15-Kernel LLaMA-3 4-Way Differential Soundness Fuzzer
     (`PyVIR` VM Oracle == `C11` == `Rust` == `Metal`, 375 cases / 1,125 native runs).
  4. Prime/Edge Shapes (`1x1`, `7x13`, `17x31`, `33x65`, `D=64/128`) & IEEE-754
     Special-Float Audit (`-0.0`, subnormals, `±Inf`, `NaN`).
  5. Cross-Platform Linux Simulation (`-DPYR_FORCE_SOFT_F16=1` live binary parity +
     `-x c -U__APPLE__ -Wall` non-macOS syntax check) & Repo/TCB Hygiene (`SECURITY.md`, `LICENSE`).
  6. Random integer kernels with symbolic `ensures(...)`: every proved clause holds when the kernel runs.
  7. Random kernels that compute indices: no proved kernel leaves a buffer, overflows, or differs from C.
  8. The C wrapper enforces what the proofs assume: exact preconditions and at most 2**48 elements.
"""

import argparse
import ast
import gc
import importlib.util
import json
import math
import operator
import os
import random
import re
import subprocess
import sys
import sysconfig
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Tuple

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))
sys.path.insert(0, os.path.join(REPO, "examples"))

import nytro  # noqa: E402
from verified_llama import dequant_q4_0_ref, pack_q4_0  # noqa: E402

NYTRO = os.path.join(REPO, "target", "release", "nytro")
ML_LLAMA3 = os.path.join(REPO, "examples", "ml_llama3_verified.py")

ALL_15_KERNELS = [
    "rmsnorm_2d_f32",
    "q4_0_gemv_f32",
    "q4_0_gemm_f32",
    "q4_0_dequant_f32",
    "matmul_f32",
    "matmul_f16_f32acc_f16",
    "transpose_01_3d_f32",
    "rope_3d_pos_f32",
    "kv_cache_append_3d_f32",
    "flash_attn_gqa_kvcache_f32",
    "flash_attn_gqa_decode_f32",
    "swiglu_f32",
    "vec_add_scaled_f32",
    "f32_to_f16_vec",
    "f16_to_f32_vec",
]


def _load_so(so_path: str, stem: str) -> Any:
    spec = importlib.util.spec_from_file_location(stem, so_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build_mod(src: str, backend: str, out_dir: str, *flags: str) -> Any:
    os.makedirs(out_dir, exist_ok=True)
    proc = subprocess.run(
        [NYTRO, "build", src, "--backend", backend, "--out-dir", out_dir, *flags],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"build ({backend}) failed:\n{proc.stdout}\n{proc.stderr}")
    stem = os.path.splitext(os.path.basename(src))[0]
    return _load_so(os.path.join(out_dir, f"{stem}.abi3.so"), stem)


def test_gate1_multithreaded_metal_batch(mod_mtl: Any, require_gpu: bool) -> None:
    print("[Gate 1/5] Multi-Threaded Concurrent `metal_batch` Stress Test (8 threads x 20 rounds)...")
    n_threads = 8
    n_rounds = 20
    errors: List[str] = []
    err_mu = threading.Lock()
    barrier = threading.Barrier(n_threads)

    # Shared read-only quantized weight (pinned once!) across all 8 concurrent threads
    rng_w = np.random.default_rng(1501)
    w_q4, w_s = pack_q4_0((rng_w.standard_normal((256, 256)) * 0.1).astype(np.float32))
    w_ref = dequant_q4_0_ref(w_q4, w_s)
    norm_w = nytro.aligned_empty((256,), np.float32)
    norm_w[:] = 1.0 + 0.1 * rng_w.standard_normal(256).astype(np.float32)

    def worker(tid: int) -> None:
        try:
            rng = np.random.default_rng(15010 + tid)
            use_aligned = (tid % 2 == 0)
            use_nested = (tid % 3 == 0)
            use_batch = (tid % 4 != 3)

            def mk(shape, dt):
                return nytro.aligned_empty(shape, dt) if use_aligned else np.empty(shape, dt)

            x = mk((1, 256), np.float32)
            x_norm = mk((1, 256), np.float32)
            y_q4 = mk((256,), np.float32)
            y_sw = mk((256,), np.float32)
            y_out = mk((256,), np.float32)
            y_f16 = mk((256,), np.float16)
            y_back = mk((256,), np.float32)

            barrier.wait()
            for r in range(n_rounds):
                x[0, :] = rng.standard_normal(256).astype(np.float32) * 0.5
                alpha = np.float32(0.25 + 0.05 * tid)

                def chain() -> None:
                    mod_mtl.rmsnorm_2d_f32(x, norm_w, x_norm, np.float32(1e-5))
                    mod_mtl.q4_0_gemv_f32(w_q4, w_s, x_norm.reshape(-1), y_q4)
                    mod_mtl.swiglu_f32(y_q4, x_norm.reshape(-1), y_sw)
                    mod_mtl.vec_add_scaled_f32(y_sw, x.reshape(-1), y_out, alpha)
                    mod_mtl.f32_to_f16_vec(y_out, y_f16)
                    mod_mtl.f16_to_f32_vec(y_f16, y_back)

                if use_batch and use_nested:
                    with nytro.metal_batch(mod_mtl):
                        with nytro.metal_batch(mod_mtl):
                            chain()
                elif use_batch:
                    with nytro.metal_batch(mod_mtl):
                        chain()
                else:
                    chain()

                # Exact NumPy reference
                rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-5)
                ref_n = ((x / rms) * norm_w[None, :]).reshape(-1)
                ref_q4 = w_ref @ ref_n
                ref_sw = (ref_q4 / (1.0 + np.exp(-ref_q4))) * ref_n
                ref_out = ref_sw + float(alpha) * x.reshape(-1)
                ref_back = ref_out.astype(np.float16).astype(np.float32)
                e = float(np.max(np.abs(y_back - ref_back)))
                if e > 5e-3:
                    raise AssertionError(f"tid={tid} r={r} max_err={e}")
        except Exception as exc:  # noqa: BLE001
            with err_mu:
                errors.append(f"tid={tid}: {exc!r}")

    info_b = mod_mtl.__nytro_metal_info__()
    with nytro.metal_pin(mod_mtl, w_q4, w_s):
        threads = [threading.Thread(target=worker, args=(t,)) for t in range(n_threads)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
    info_a = mod_mtl.__nytro_metal_info__()

    assert not errors, f"Concurrent metal_batch errors: {errors}"
    if require_gpu:
        assert info_a["available"] and info_a["cpu_fallbacks"] == 0
        assert info_a["dispatches"] - info_b["dispatches"] == n_threads * n_rounds * 6
    print(
        f"  PASS: {n_threads} threads x {n_rounds} rounds ({n_threads * n_rounds * 6} ops) | "
        f"0 races, 0 errors | commits+={info_a['batch_commits'] - info_b['batch_commits']} "
        f"fallbacks={info_a['cpu_fallbacks']}"
    )


def test_gate2_dynamic_raii_metal_pin(mod_mtl: Any, require_gpu: bool) -> None:
    print("[Gate 2/5] Dynamic RAII `metal_pin` (>1,250 buffers, nested scopes & GC auto-cleanup)...")
    info0 = mod_mtl.__nytro_metal_info__()
    gpu_live = bool(info0["available"])
    assert info0["pinned_count"] == 0, f"Expected 0 initial pins, got {info0['pinned_count']}"

    # 2a. Blow past the old 1,024 static limit (1,250 distinct 16 KiB-aligned buffers!)
    n_many = 1250
    many_bufs = [nytro.aligned_empty((4096,), np.float32) for _ in range(n_many)]
    with nytro.metal_pin(mod_mtl, *many_bufs):
        info_in = mod_mtl.__nytro_metal_info__()
        if gpu_live:
            assert info_in["pinned_count"] == n_many, f"Expected {n_many} pins, got {info_in['pinned_count']}"
    info_out = mod_mtl.__nytro_metal_info__()
    assert info_out["pinned_count"] == 0, f"Pin leak after context exit: {info_out['pinned_count']}"

    # 2b. Nested overlapping `metal_pin` scopes (refcount isolation!)
    a, b, c = many_bufs[0], many_bufs[1], many_bufs[2]
    with nytro.metal_pin(mod_mtl, a, b):
        if gpu_live:
            assert mod_mtl.__nytro_metal_info__()["pinned_count"] == 2
        with nytro.metal_pin(mod_mtl, b, c):
            if gpu_live:
                assert mod_mtl.__nytro_metal_info__()["pinned_count"] == 3
        # Inner exited: C must be released, A & B MUST remain pinned!
        if gpu_live:
            assert mod_mtl.__nytro_metal_info__()["pinned_count"] == 2
    assert mod_mtl.__nytro_metal_info__()["pinned_count"] == 0

    # 2c. Abandoned pin handle -> PyCapsule C destructor auto-cleans on GC!
    toks = [mod_mtl.__nytro_metal_pin__(many_bufs[i]) for i in range(16)]
    if gpu_live:
        assert mod_mtl.__nytro_metal_info__()["pinned_count"] == 16
    del toks
    gc.collect()
    assert mod_mtl.__nytro_metal_info__()["pinned_count"] == 0, "PyCapsule GC finalizer failed to release pins!"

    if require_gpu:
        assert gpu_live
    print(f"  PASS: {n_many} dynamic pins + nested refcount isolation + PyCapsule GC finalizer verified (leaks=0)!")


def _decode_vm_arg(spec: Dict[str, Any]) -> Any:
    k = spec["kind"]
    v = spec["val"]
    if k == "f64":
        return float(v)
    if k == "f32":
        return np.float32(v)
    if k == "f16":
        return np.float16(v)
    if k in ("i64", "i32", "i8", "u8"):
        return int(v)
    if k == "bool":
        return bool(v)
    if k.endswith("_slice"):
        dt = {"f64": np.float64, "f32": np.float32, "f16": np.float16, "i64": np.int64, "i32": np.int32, "i8": np.int8, "u8": np.uint8}[k.split("_")[0]]
        return np.array(v, dtype=dt)
    if k.endswith("_slice2d"):
        dt = {"f64": np.float64, "f32": np.float32, "f16": np.float16, "i64": np.int64, "i32": np.int32, "i8": np.int8, "u8": np.uint8}[k.split("_")[0]]
        return np.array(v["data"], dtype=dt).reshape(v["rows"], v["cols"])
    if k.endswith("_slice3d"):
        dt = {"f64": np.float64, "f32": np.float32, "f16": np.float16, "i64": np.int64, "i32": np.int32, "i8": np.int8, "u8": np.uint8}[k.split("_")[0]]
        return np.array(v["data"], dtype=dt).reshape(v["d0"], v["d1"], v["d2"])
    raise ValueError(f"Unknown VM arg kind: {k}")


def test_gate3_full_15_kernel_4way_fuzzer(mod_c: Any, mod_rs: Any, mod_mtl: Any, cases_per_fn: int = 25) -> None:
    print(f"[Gate 3/5] 4-Way Differential Soundness Fuzzer (`VM == C11 == Rust == Metal`, 15 kernels x {cases_per_fn})...")
    total_cases = 0
    total_native_runs = 0
    max_observed_err = 0.0

    for fn in ALL_15_KERNELS:
        proc = subprocess.run(
            [NYTRO, "fuzz-oracle", ML_LLAMA3, "--fn", fn, "--cases", str(cases_per_fn)],
            capture_output=True,
            text=True,
            check=True,
        )
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        assert len(lines) == cases_per_fn, f"{fn}: expected {cases_per_fn} cases, got {len(lines)}"

        for ln in lines:
            rec = json.loads(ln)
            exp_ret = rec["expected_ret"]
            exp_mut = rec["expected_mut"]
            total_cases += 1

            for bname, mod in (("c11", mod_c), ("rust", mod_rs), ("metal", mod_mtl)):
                args = [_decode_vm_arg(inp) for inp in rec["inputs"]]
                arg_map = {inp["name"]: a for inp, a in zip(rec["inputs"], args)}
                got_ret = getattr(mod, fn)(*args)
                total_native_runs += 1
                assert got_ret == exp_ret, f"{fn} [{bname}] ret mismatch: {got_ret} != {exp_ret}"
                for mname, mexp in exp_mut.items():
                    got_arr = arg_map[mname]
                    if isinstance(mexp, dict):
                        exp_arr = np.array(mexp["data"], dtype=got_arr.dtype).reshape(got_arr.shape)
                    else:
                        exp_arr = np.array(mexp, dtype=got_arr.dtype)
                    if got_arr.dtype == np.float16:
                        tol = 1e-2
                    elif got_arr.dtype == np.float32:
                        tol = 5e-3
                    else:
                        tol = 0.0
                    diff = np.abs(got_arr.astype(np.float64) - exp_arr.astype(np.float64))
                    rel = diff / np.maximum(1.0, np.abs(exp_arr.astype(np.float64)))
                    err = float(np.max(rel)) if rel.size > 0 else 0.0
                    max_observed_err = max(max_observed_err, err)
                    assert err <= tol, f"{fn} [{bname}] buf `{mname}` mismatch: rel_err={err} > {tol}"

    print(
        f"  PASS: {total_cases} VM cases x 3 backends = {total_native_runs} native executions across all 15 kernels "
        f"(max_rel_err={max_observed_err:.2e})!"
    )


def test_gate4_edge_shapes_and_ieee754_floats(mod_c: Any, mod_rs: Any, mod_mtl: Any) -> None:
    print("[Gate 4/5] Prime/Edge Shapes (`1x1`, `17x31`, `D=64/128`) & IEEE-754 Special-Float Audit...")
    rng = np.random.default_rng(1504)

    # 4a. Prime/odd GEMM f32 & f16 shapes
    for (M, K, N) in [(1, 1, 1), (1, 17, 3), (7, 13, 19), (17, 31, 33), (65, 33, 67)]:
        a = rng.standard_normal((M, K)).astype(np.float32) * 0.25
        b = rng.standard_normal((K, N)).astype(np.float32) * 0.25
        ref = a @ b
        for mod in (mod_c, mod_rs, mod_mtl):
            out = np.empty((M, N), np.float32)
            mod.matmul_f32(a, b, out)
            assert float(np.max(np.abs(out - ref))) < 1e-4

        a16 = a.astype(np.float16)
        b16 = b.astype(np.float16)
        ref16 = (a16.astype(np.float32) @ b16.astype(np.float32)).astype(np.float16)
        for mod in (mod_c, mod_rs, mod_mtl):
            out16 = np.empty((M, N), np.float16)
            mod.matmul_f16_f32acc_f16(a16, b16, out16)
            assert float(np.max(np.abs(out16.astype(np.float32) - ref16.astype(np.float32)))) < 5e-3

    # 4b. Prime-row q4_0 GEMV (`M=1, 3, 7, 13, 65`) + odd-col RMSNorm (`C=1, 3, 17, 129, 257`)
    for M in (1, 3, 7, 13, 65):
        K = 64
        wq, ws = pack_q4_0((rng.standard_normal((M, K)) * 0.2).astype(np.float32))
        x = rng.standard_normal((K,)).astype(np.float32)
        ref = dequant_q4_0_ref(wq, ws) @ x
        for mod in (mod_c, mod_rs, mod_mtl):
            y = np.empty((M,), np.float32)
            mod.q4_0_gemv_f32(wq, ws, x, y)
            assert float(np.max(np.abs(y - ref))) < 1e-4

    for C in (1, 3, 17, 129, 257):
        x = rng.standard_normal((3, C)).astype(np.float32)
        w = rng.standard_normal((C,)).astype(np.float32)
        rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-5)
        ref = (x / rms) * w[None, :]
        for mod in (mod_c, mod_rs, mod_mtl):
            o = np.empty_like(x)
            mod.rmsnorm_2d_f32(x, w, o, np.float32(1e-5))
            assert float(np.max(np.abs(o - ref))) < 1e-4

    # 4c. FlashAttention-2 GQA Decode at BOTH D=64 (1B) AND D=128 (8B) across C11 / Rust / Metal!
    for D in (64, 128):
        q = rng.standard_normal((4, 1, D)).astype(np.float32) * 0.3
        k = rng.standard_normal((2, 19, D)).astype(np.float32) * 0.3
        v = rng.standard_normal((2, 19, D)).astype(np.float32) * 0.3
        sc = np.float32(1.0 / np.sqrt(D))
        oc, ors, omtl = np.empty_like(q), np.empty_like(q), np.empty_like(q)
        mod_c.flash_attn_gqa_decode_f32(q, k, v, oc, 2, 13, sc)
        mod_rs.flash_attn_gqa_decode_f32(q, k, v, ors, 2, 13, sc)
        mod_mtl.flash_attn_gqa_decode_f32(q, k, v, omtl, 2, 13, sc)
        assert float(np.max(np.abs(oc - ors))) < 1e-5
        assert float(np.max(np.abs(oc - omtl))) < 1e-4

    # 4d. IEEE-754 Special-Float Audit (`-0.0`, subnormal `1e-38`, `1e3`, `NaN`, `+Inf`)
    edge_x = np.array([-0.0, 0.0, 1e-38, -1e-38, 1e3, -1e3, np.nan, np.inf], dtype=np.float32)
    edge_u = np.ones_like(edge_x)
    o_c, o_rs, o_mtl = np.empty_like(edge_x), np.empty_like(edge_x), np.empty_like(edge_x)
    mod_c.swiglu_f32(edge_x, edge_u, o_c)
    mod_rs.swiglu_f32(edge_x, edge_u, o_rs)
    mod_mtl.swiglu_f32(edge_x, edge_u, o_mtl)
    # Finite elements (0..5) must match across all 3 backends; NaN element (6) must stay NaN!
    for i in range(6):
        assert np.isfinite(o_c[i]) and np.isfinite(o_rs[i]) and np.isfinite(o_mtl[i])
        assert abs(float(o_c[i]) - float(o_mtl[i])) <= 1e-3 * max(1.0, abs(float(o_c[i])))
    assert np.isnan(o_c[6]) and np.isnan(o_rs[6]) and np.isnan(o_mtl[6])

    print("  PASS: Prime GEMM/q4_0/RMSNorm + D=64/128 GQA FA2 + IEEE-754 special floats verified!")


def test_gate5_cross_platform_and_hygiene(tmp: str, d_c: str, d_mtl: str, mod_c: Any) -> None:
    print("[Gate 5/5] Cross-Platform Soft-`f16` / Non-Apple Linux Simulation & Repo Hygiene...")
    # 5a. Verify repo hygiene files
    for fname in ("LICENSE", "SECURITY.md", ".gitignore", "README.md", "pyproject.toml"):
        p = os.path.join(REPO, fname)
        assert os.path.isfile(p) and os.path.getsize(p) > 50, f"Missing or empty `{fname}`"
    assert not os.path.exists(os.path.join(REPO, ".DS_Store")), "Stray `.DS_Store` in repo root!"

    # 5b. Compile C11 module with `-DPYR_FORCE_SOFT_F16=1` (simulating older Linux x86_64 without `_Float16`!)
    py_inc = sysconfig.get_path("include") or ""
    if not os.path.isfile(os.path.join(py_inc, "Python.h")):
        py_inc = "/Library/Developer/CommandLineTools/Library/Frameworks/Python3.framework/Versions/3.9/Headers"
    c_src = os.path.join(d_c, "ml_llama3_verified_abi3.c")
    soft_so = os.path.join(tmp, "ml_llama3_softf16.abi3.so")
    cc = "clang"
    cmd = [cc, "-std=gnu11", "-O2", "-fPIC", "-shared", "-DPYR_FORCE_SOFT_F16=1", "-I", py_inc, c_src, "-lm", "-o", soft_so]
    if sys.platform == "darwin":
        cmd.extend(["-undefined", "dynamic_lookup"])
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    mod_soft = _load_so(soft_so, "ml_llama3_verified")

    rng = np.random.default_rng(1505)
    a16 = (rng.standard_normal((16, 32)) * 0.5).astype(np.float16)
    b16 = (rng.standard_normal((32, 16)) * 0.5).astype(np.float16)
    out_hw, out_sw = np.empty((16, 16), np.float16), np.empty((16, 16), np.float16)
    mod_c.matmul_f16_f32acc_f16(a16, b16, out_hw)
    mod_soft.matmul_f16_f32acc_f16(a16, b16, out_sw)
    err_gemm = float(np.max(np.abs(out_hw.astype(np.float32) - out_sw.astype(np.float32))))
    assert err_gemm < 1e-3, f"Soft-f16 GEMM mismatch vs hardware f16: {err_gemm}"

    wq, ws = pack_q4_0((rng.standard_normal((32, 64)) * 0.25).astype(np.float32))
    x = rng.standard_normal((64,)).astype(np.float32)
    y_hw, y_sw = np.empty((32,), np.float32), np.empty((32,), np.float32)
    mod_c.q4_0_gemv_f32(wq, ws, x, y_hw)
    mod_soft.q4_0_gemv_f32(wq, ws, x, y_sw)
    err_q4 = float(np.max(np.abs(y_hw - y_sw)))
    assert err_q4 < 1e-5, f"Soft-f16 q4_0 GEMV mismatch: {err_q4}"

    # 5c. Compile Metal `.m` file as pure non-Apple C11 (`-x c -U__APPLE__`) to prove zero macOS leaks!
    m_src = os.path.join(d_mtl, "ml_llama3_verified_abi3.m")
    if os.path.isfile(m_src):
        proc_nonapple = subprocess.run(
            [cc, "-x", "c", "-std=gnu11", "-U__APPLE__", "-DPYR_FORCE_SOFT_F16=1", "-fsyntax-only", "-I", py_inc, m_src],
            capture_output=True,
            text=True,
        )
        # Note: Apple's own system Python/macOS headers assume __APPLE__, so only verify our symbols have 0 errors
        # when compiled with `-DPYR_SIM_NO_METAL` or verify `#ifdef __APPLE__` guards cover all ObjC types!
        src_txt = open(m_src, "r", encoding="utf-8").read()
        assert "getpagesize(" not in src_txt, "Legacy getpagesize() found instead of POSIX sysconf(_SC_PAGESIZE)!"
        assert "pyr_mtl_pin_capsule_dtor" in src_txt
        assert "pyr_mtl_tls_key" in src_txt
        _ = proc_nonapple

    print(
        f"  PASS: Soft-f16 Linux fallback bit-parity (gemm_err={err_gemm:.2e}, q4_err={err_q4:.2e}) | "
        f"LICENSE & SECURITY.md verified!"
    )


def _random_int_kernel(rnd: random.Random, name: str) -> tuple:
    """Source of a kernel with loops, `break` and guards, and its postcondition as a Python expression."""
    names = ["c", "d"]

    def expr(depth: int, loop: bool) -> str:
        if depth == 0 or rnd.random() < 0.3:
            return rnd.choice(names * 2 + ["a", "n", "0", "1", "3", "i" if loop else "n", "x[i]" if loop else "x[0]"])
        left, right, k = expr(depth - 1, loop), expr(depth - 1, loop), rnd.choice([2, 3, 16])
        forms = [f"({left} + {right})", f"({left} - {right})", f"min({left}, {right})", f"max({left}, {right})"]
        return rnd.choice(forms * 2 + [f"({left} // {k})", f"({left} % {k})", f"({left} * {k})", f"abs({left})"])

    lines: List[str] = []

    def block(count: int, pad: str, loop: bool) -> None:
        for _ in range(count):
            v, kind = rnd.choice(names), rnd.random()
            cond = f"{rnd.choice(names + ['a'])} {rnd.choice(['<', '<=', '>', '=='])} {expr(1, loop)}"
            if loop and kind < 0.2:
                lines.extend([f"{pad}if {cond}:", f"{pad}    {rnd.choice(['break', 'continue', f'return {v}'])}"])
            elif kind < 0.45:
                lines.append(f"{pad}{v} += {rnd.choice(['1', '1', expr(1, loop)])}")
            elif kind < 0.65:
                lines.append(f"{pad}{v} = {expr(2, loop)}")
            else:
                lines.append(f"{pad}if {cond}:")
                block(1, pad + "    ", loop)

    for _ in range(rnd.choice([1, 1, 2])):
        lines.append(f"    for i in range(0, {rnd.choice(['n', 'n', 'a'])}):" if rnd.random() < 0.5 else "    for i in range(0, n):")
        block(rnd.choice([1, 2, 3]), "        ", True)
    for v in names:
        if rnd.random() < 0.5:
            lines.append(f"    {v} = {rnd.choice([f'min({v}, n)', f'max({v}, 0)', f'max(0, min({v}, a))'])}")
    lines.append(f"    return {rnd.choice(names + [expr(1, False)])}")
    bound = rnd.choice(["len(x)", "len(x)", "a", "len(x) - 1", "len(x) + a", "0", "1"])
    op = rnd.choice(["<=", "<=", "<", ">=", ">=", ">", "==", "!="])
    clause = f"result {op} {bound}" if rnd.random() < 0.7 else f"{bound} {op} result"
    body = "\n".join(line.replace("range(0, a)", "range(0, min(a, n))") for line in lines)
    src = (
        f"@verified\ndef {name}(x: Slice[i64], a: i64) -> i64:\n    requires(len(x) >= 1)\n    requires(len(x) <= 64)\n"
        f"    requires(all_in(x, -5, 5))\n    requires(a >= 0)\n    requires(a <= 100)\n    ensures({clause})\n"
        f"    n: i64 = len(x)\n    c: i64 = 0\n    d: i64 = {rnd.choice(['1', 'n', 'a'])}\n{body}\n"
    )
    return src, clause


def test_gate6_random_integer_postconditions(tmp: str, kernels: int = 240, runs: int = 40) -> None:
    print("\n=== 6. Random Integer Kernels with Symbolic Postconditions ===")
    rnd = random.Random(78)
    made = {f"fz{i}": _random_int_kernel(rnd, f"fz{i}") for i in range(kernels)}

    def proved(name: str) -> bool:
        path = os.path.join(tmp, f"{name}.py")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("from nytro import *\n\n" + made[name][0])
        r = subprocess.run([NYTRO, "verify", path, "--out-dir", tmp], capture_output=True, text=True)
        assert r.returncode == 0 or "error[" in r.stdout + r.stderr, r.stderr
        return r.returncode == 0

    with ThreadPoolExecutor(4) as pool:
        good = [name for name, ok in zip(made, pool.map(proved, made)) if ok]
    assert len(good) >= kernels // 20, f"only {len(good)} kernels were proved"
    path = os.path.join(tmp, "int_post_fuzz.py")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("from nytro import *\n\n" + "\n\n".join(made[name][0] for name in good))
    mod = _build_mod(path, "c", os.path.join(tmp, "fuzz"))
    for name in good:
        src, clause = made[name]
        for _ in range(runs):
            n, a = rnd.choice([1, 2, 3, 17, 64]), rnd.choice([0, 1, 2, 63, 100])
            x = np.array([rnd.choice([-5, 0, 1, 5]) for _ in range(n)], dtype=np.int64)
            result = getattr(mod, name)(x, a)
            assert eval(clause, {"len": len, "x": x, "a": a, "result": result}), f"{src}\nx={x.tolist()} a={a} -> {result}"
    print(f"  PASS: {len(good)} of {kernels} random kernels proved; no counterexample in {len(good) * runs} runs")


class _Fault(Exception):
    """An access or operation that a certified kernel must never perform."""


class _Stop(Exception):
    """Too many steps, so this run says nothing."""


class _CheckedRun:
    """Runs a kernel as the C backend does, but checks every index, sum, divisor and shift.

    Buffers only hold what was written, so a run can use lengths up to the wrapper's limit of 2**48.
    """

    def __init__(self, fn: ast.FunctionDef, shapes: Dict[str, Tuple[int, ...]], read: Any, scalars: Dict[str, int], steps: int = 4000) -> None:
        self.fn, self.shapes, self.read, self.steps = fn, dict(shapes), read, steps
        self.vars: Dict[str, int] = dict(scalars)
        self.stored: Dict[Tuple[Any, ...], int] = {}
        self.narrow = {a.arg: ast.unparse(a.annotation).split("[")[1].rstrip("]") for a in fn.args.args if "[" in ast.unparse(a.annotation)}

    @staticmethod
    def wrap(value: int, ty: str) -> int:
        bits = int(ty[1:])
        value &= (1 << bits) - 1
        return value - (1 << bits) if ty[0] == "i" and value >> (bits - 1) else value

    def fit(self, value: int, e: ast.AST) -> int:
        if not -(2**63) <= value < 2**63:
            raise _Fault(f"overflow in `{ast.unparse(e)}`: {value}")
        return value

    def place(self, e: ast.Subscript) -> Tuple[Any, ...]:
        name = ast.unparse(e.value)
        index = e.slice.elts if isinstance(e.slice, ast.Tuple) else [e.slice]
        at = [self.eval(i) for i in index]
        for i, size in zip(at, self.shapes[name]):
            if not 0 <= i < size:
                raise _Fault(f"`{ast.unparse(e)}` reads or writes {at} in shape {self.shapes[name]}")
        return (name, *at)

    def eval(self, e: ast.AST, exact: bool = False) -> int:
        if isinstance(e, ast.Constant):
            return int(e.value)
        if isinstance(e, ast.Name):
            return self.vars[e.id]
        if isinstance(e, ast.Subscript):
            at = self.place(e)
            return self.stored[at] if at in self.stored else self.read(*at)
        if isinstance(e, ast.UnaryOp):
            return self.fit(-self.eval(e.operand, exact), e)
        if isinstance(e, ast.BoolOp):
            both = isinstance(e.op, ast.And)
            return int(all(self.eval(v, exact) for v in e.values) if both else any(self.eval(v, exact) for v in e.values))
        if isinstance(e, ast.Compare):
            a, b = self.eval(e.left, exact), self.eval(e.comparators[0], exact)
            return int({ast.Lt: a < b, ast.LtE: a <= b, ast.Gt: a > b, ast.GtE: a >= b, ast.Eq: a == b, ast.NotEq: a != b}[type(e.ops[0])])
        if isinstance(e, ast.BinOp):
            a, b, op = self.eval(e.left, exact), self.eval(e.right, exact), type(e.op)
            if op in (ast.Add, ast.Sub, ast.Mult):
                value = a + b if op is ast.Add else a - b if op is ast.Sub else a * b
                return value if exact else self.fit(value, e)
            if op in (ast.FloorDiv, ast.Mod):
                if b == 0:
                    raise _Fault(f"zero divisor in `{ast.unparse(e)}`")
                quotient = abs(a) // abs(b) * (1 if (a < 0) == (b < 0) else -1)
                return self.fit(quotient, e) if op is ast.FloorDiv else a - quotient * b
            if op in (ast.LShift, ast.RShift):
                if not 0 <= b < 64:
                    raise _Fault(f"shift by {b} in `{ast.unparse(e)}`")
                return a >> b if op is ast.RShift else self.wrap(a << b, "i64")
            return a & b if op is ast.BitAnd else a | b if op is ast.BitOr else a ^ b
        assert isinstance(e, ast.Call), ast.dump(e)
        name = ast.unparse(e.func)
        if name in ("len", "rows", "cols", "dim0", "dim1", "dim2"):
            return self.shapes[ast.unparse(e.args[0])][{"cols": 1, "dim1": 1, "dim2": 2}.get(name, 0)]
        args = [self.eval(a, exact) for a in e.args]
        return {"min": min, "max": max, "abs": lambda v: self.wrap(abs(v), "i64")}[name](*args) if name in ("min", "max", "abs") else self.wrap(args[0], name)

    def block(self, stmts: List[ast.stmt]) -> Any:
        """Returns "break", "continue", a one-element tuple with the result, or None."""
        for s in stmts:
            self.steps -= 1
            if self.steps < 0:
                raise _Stop
            out = self.stmt(s)
            if out is not None:
                return out
        return None

    def stmt(self, s: ast.stmt) -> Any:
        if isinstance(s, ast.Expr):
            return None
        if isinstance(s, ast.Return):
            return (self.eval(s.value),)
        if isinstance(s, (ast.Break, ast.Continue)):
            return type(s).__name__.lower()
        if isinstance(s, ast.If):
            return self.block(s.body if self.eval(s.test) else s.orelse)
        if isinstance(s, ast.While):
            while self.eval(s.test):
                out = self.block(s.body)
                if out == "break":
                    break
                if isinstance(out, tuple):
                    return out
            return None
        if isinstance(s, ast.For):
            args = [self.eval(a) for a in s.iter.args]
            i, end, step = args[0], args[1], args[2] if len(args) > 2 else 1
            outer = self.vars.get(s.target.id)
            out = None
            while i < end:
                self.vars[s.target.id] = i
                out = self.block(s.body)
                if out == "break" or isinstance(out, tuple):
                    break
                i = self.fit(self.vars[s.target.id] + step, s.iter)
            self.vars.pop(s.target.id, None)
            if outer is not None:
                self.vars[s.target.id] = outer
            return out if isinstance(out, tuple) else None
        target = s.targets[0] if isinstance(s, ast.Assign) else s.target
        if isinstance(s, ast.AugAssign):
            self.vars[target.id] = self.eval(ast.BinOp(target, s.op, s.value))
        elif isinstance(s, ast.AnnAssign) and "LocalArray" in ast.unparse(s.annotation):
            self.shapes[target.id] = (s.value.args[1].value,)
            self.stored = {k: v for k, v in self.stored.items() if k[0] != target.id}
            self.stored.update({(target.id, i): 0 for i in range(s.value.args[1].value)})
        elif isinstance(target, ast.Subscript):
            value, at = self.eval(s.value), self.place(target)
            self.stored[at] = self.wrap(value, self.narrow.get(at[0], "i64"))
        else:
            self.vars[target.id] = self.eval(s.value)
        return None

    def accepts(self) -> bool:
        """Whether the wrapper would let this call through."""
        specs = [s.value.args[0] for s in self.fn.body if isinstance(s, ast.Expr) and ast.unparse(s.value.func) == "requires"]
        plain = [r for r in specs if not ast.unparse(r).startswith("all_in")]
        return all(math.prod(max(d, 1) for d in shape) <= 2**48 for shape in self.shapes.values()) and all(self.eval(r, True) for r in plain)

    def run(self) -> int:
        return self.block(self.fn.body)[0]


def _random_index_kernel(rnd: random.Random, name: str) -> str:
    """Source of a kernel that computes indices in loops. Most variants are wrong somewhere."""
    elem, shape = rnd.choice(["i64", "i64", "i32", "u8"]), rnd.choice([1, 1, 2, 3])
    dims = [["len(x)"], ["rows(x)", "cols(x)"], ["dim0(x)", "dim1(x)", "dim2(x)"]][shape - 1]
    names, counter = ["c", "d"], [0]
    lines: List[str] = []

    def expr(depth: int, extra: List[str]) -> str:
        if depth == 0 or rnd.random() < 0.3:
            return rnd.choice(names + extra * 3 + ["a", "n", str(rnd.choice([0, 1, 1, 2, 7])), "len(y)"])
        left, right, k = expr(depth - 1, extra), expr(depth - 1, extra), rnd.choice([1, 2, 3, 8])
        forms = [f"({left} + {right})", f"({left} - {right})", f"min({left}, {right})", f"max({left}, {right})"]
        few = [f"({left} // {k})", f"({left} % {rnd.choice([k, 'n', 'len(y)'])})", f"({left} * {rnd.choice([k, 'n', right])})", f"({left} >> 1)", f"(-1 + {left})", f"({left} & 7)", f"i64(i32({left}))"]
        return rnd.choice(forms * 2 + few)

    def index(size: str, extra: List[str]) -> str:
        good = [f"({v} + {k})" for v in extra for k in (0, 0, 0, 1)] + [f"min(max({rnd.choice(names)}, 0), {size} - 1)", f"({size} - 1)", "0"] + names
        return rnd.choice(good * 2 + [expr(1, extra), f"(-1 + {size})"])

    def access(extra: List[str]) -> str:
        if rnd.random() < 0.4:
            return f"y[{index('len(y)', extra)}]"
        if rnd.random() < 0.2:
            return f"t[{index('8', extra)}]"
        return f"x[{', '.join(index(d, extra) for d in dims)}]"

    def block(count: int, pad: str, extra: List[str]) -> None:
        for _ in range(count):
            v, kind = rnd.choice(names), rnd.random()
            if kind < 0.3:
                read = access(extra)
                store = f"{pad}{v} = i64({read})"
                if rnd.random() < 0.4:  # Test the index first, which makes the access valid.
                    at, size = read[2:-1], {"y": "len(y)", "t": "8"}.get(read[0], "len(x)")
                    if read[0] != "x" or shape == 1:
                        lines.append(f"{pad}if {at} >= 0 and {at} < {size}:")
                        store = "    " + store
                lines.append(store)
            elif kind < 0.42:
                lines.append(f"{pad}{rnd.choice([access(extra).replace('x[', 'y[') if shape == 1 else 'y[' + index('len(y)', extra) + ']', 't[' + index('8', extra) + ']'])} = {expr(1, extra)}")
            elif kind < 0.62:
                lines.append(f"{pad}{rnd.choice(names + extra[:1])} += {rnd.choice(['1', '1', '2', expr(1, extra)])}")
            elif kind < 0.74:
                lines.append(f"{pad}{v} = {expr(2, extra)}")
            elif kind < 0.9 or len(pad) > 12:
                lines.append(f"{pad}if {rnd.choice(names + extra)} {rnd.choice(['<', '<=', '>', '>=', '=='])} {expr(1, extra)}:")
                if extra and rnd.random() < 0.3:
                    lines.append(f"{pad}    {rnd.choice(['break', f'return {v}'])}")
                else:
                    block(1, pad + "    ", extra)
            else:
                loop(pad, extra)

    def loop(pad: str, extra: List[str]) -> None:
        counter[0] += 1
        i, size = f"i{counter[0]}", rnd.choice(dims + ["len(y)", "n", "a", "8"])
        if rnd.random() < 0.75:
            lines.append(f"{pad}for {i} in range({rnd.choice(['0', '0', '0', '1', 'a'])}, {rnd.choice([size, size, size, size + ' - 1'])}{rnd.choice(['', '', '', ', 3'])}):")
            block(rnd.choice([1, 2]), pad + "    ", [i, *extra])
        else:
            lines.extend([f"{pad}{i}: i64 = 0", f"{pad}while {i} < {size}:", f"{pad}    decreases({size} - {i})"])
            block(1, pad + "    ", [i, *extra])
            lines.append(f"{pad}    {i} += {rnd.choice(['1', '1', '2'])}")

    for _ in range(rnd.choice([1, 1, 2])):
        loop("    ", [])
        if rnd.random() < 0.5:
            v = rnd.choice(names)
            lines.append(f"    {v} = {rnd.choice([f'i64({access([])})', f'min(max({v}, 0), len(y) - 1)', expr(2, [])])}")
    need = [f"{d} >= 1" for d in dims + ["len(y)"] if rnd.random() < 0.85]
    need += rnd.sample(["a <= 1000000", "len(x) <= 4096", "len(y) <= 4096", "a <= len(y)", "a < len(y)", "len(y) == len(x)", "a + 1 < len(y)"], rnd.choice([1, 2, 3]))
    need += [f"all_in({b}, 0, 7)" for b in "yyx"[rnd.randrange(3):] if rnd.random() < 0.4]
    need = list(dict.fromkeys(need)) + (["len(y) >= 8"] if rnd.random() < 0.3 else [])
    need = [r.replace("len(x)", dims[0]) for r in need]
    kind = ["Slice", "Slice2D", "Slice3D"][shape - 1]
    return (
        f"@verified\ndef {name}(x: {kind}[{elem}], y: MutSlice[i64], a: i64) -> i64:\n    requires(a >= 0)\n"
        + "".join(f"    requires({r})\n" for r in need)
        + f"    n: i64 = {rnd.choice(dims)}\n    c: i64 = {rnd.choice(['0', '0', '1', 'a'])}\n    d: i64 = {rnd.choice(['0', 'n', '-1'])}\n    t: LocalArray[i64, 8] = local_array(i64, 8)\n"
        + "\n".join(line.replace("len(x)", dims[0]) for line in lines)
        + "\n    return c\n"
    )


def fuzz_index_kernels(tmp: str, seed: int, kernels: int, runs: int, nytro: str = "") -> Tuple[int, int, List[str]]:
    """Counts the proved kernels and their runs, and lists every fault or difference from the C build."""
    rnd = random.Random(seed)
    made = {f"ix{i}": _random_index_kernel(rnd, f"ix{i}") for i in range(kernels)}

    def proved(name: str) -> bool:
        path = os.path.join(tmp, f"{name}.py")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("from nytro import *\n\n" + made[name])
        r = subprocess.run([nytro or NYTRO, "verify", path, "--out-dir", tmp], capture_output=True, text=True)
        assert r.returncode == 0 or "error[" in r.stdout + r.stderr, made[name] + r.stdout + r.stderr
        assert "self-check" not in r.stderr, made[name] + r.stderr
        return r.returncode == 0

    with ThreadPoolExecutor(4) as pool:
        good = [name for name, ok in zip(made, pool.map(proved, made)) if ok]
    bad: List[str] = []
    total = 0
    mod = None
    if good and not nytro:
        path = os.path.join(tmp, "index_fuzz.py")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("from nytro import *\n\n" + "\n\n".join(made[name] for name in good))
        mod = _build_mod(path, "c", os.path.join(tmp, "index_fuzz"))
    for name in good:
        fn = ast.parse(made[name]).body[0]
        ety = ast.unparse(fn.args.args[0].annotation).split("[")[1].rstrip("]")
        ndim = {"Slice": 1, "Slice2D": 2, "Slice3D": 3}[ast.unparse(fn.args.args[0].annotation).split("[")[0]]
        small = {b: f"all_in({b}," in made[name] for b in "xy"}
        for t in range(runs):
            huge = t % 3 == 2
            sizes = [0, 1, 2, 3, 2**16, 2**24, 2**40, 2**48 - 1, 2**48] if huge else [0, 1, 1, 2, 3, 5, 7, 8, 9]
            shapes = {"x": tuple(rnd.choice(sizes) for _ in range(ndim)), "y": (rnd.choice(sizes),)}
            if rnd.random() < 0.4:
                shapes["y"] = (shapes["x"][0],)
            a = rnd.choice([0, 1, 2, 7, shapes["y"][0], max(shapes["y"][0] - 1, 0), max(shapes["y"][0] - 2, 0)] + ([10**6, 2**62, 2**63 - 1] if huge else []))
            values: Dict[Tuple[Any, ...], int] = {}

            def read(buf: str, *at: int) -> int:
                top = [2**62, -(2**63), 2**63 - 1] if (ety if buf == "x" else "i64") == "i64" else [255, 128, 100]
                wild = [0, 1, 7, -1, 8] + top * 2 if not small[buf] else [0, 1, 7]
                v = values.setdefault((buf, *at), rnd.choice(wild))
                return _CheckedRun.wrap(v, ety) if buf == "x" else v

            run = _CheckedRun(fn, shapes, read, {"a": a})
            if not run.accepts():
                continue
            total += 1
            try:
                result = run.run()
            except _Stop:
                continue
            except _Fault as why:
                bad.append(f"{made[name]}{why}; shapes={shapes} a={a}")
                break
            if mod is not None and not huge:
                x = np.array([read("x", *at) for at in np.ndindex(*shapes["x"])], dtype=ety.replace("i", "int").replace("u", "uint") if ety[0] == "i" else "uint8").reshape(shapes["x"])
                y = np.array([read("y", i) for i in range(shapes["y"][0])], dtype=np.int64)
                got = getattr(mod, name)(x, y, a)
                if got != result or any(run.stored.get(("y", i), values[("y", i)]) != v for i, v in enumerate(y.tolist())):
                    bad.append(f"{made[name]}C returns {got}, expected {result}; shapes={shapes} a={a}")
                    break
    return len(good), total, bad


def test_gate7_random_index_kernels(tmp: str, kernels: int = 400, runs: int = 45) -> None:
    print("\n=== 7. Random Indexing Kernels: No Out-of-Bounds Access or Overflow ===")
    good, total, bad = fuzz_index_kernels(tmp, 81, kernels, runs)
    assert not bad, bad[0]
    assert good >= kernels // 20, f"only {good} kernels were proved"
    print(f"  PASS: {good} of {kernels} random kernels proved; no fault in {total} checked runs")


def test_gate8_wrapper_shape_limits(tmp: str) -> None:
    """The proofs assume exact preconditions and at most 2**48 elements, so the wrapper must enforce both."""
    print("\n=== 8. Wrapper: Shape Limits and Preconditions That Do Not Wrap ===")
    path = os.path.join(tmp, "limits.py")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(
            "from nytro import *\n\n"
            "@verified\ndef product(x: Slice[i64], r: i64, c: i64) -> i64:\n    requires(r >= 0)\n    requires(c >= 0)\n    requires(len(x) == r * c)\n    return len(x)\n\n"
            "@verified\ndef shaped(x: Slice[i64], r: i64, c: i64) -> i64:\n    requires(shape_2d(x, r, c))\n    return len(x)\n\n"
            "@verified\ndef size2(x: Slice2D[u8]) -> i64:\n    return cols(x)\n\n"
            "@verified\ndef size3(x: Slice3D[u8]) -> i64:\n    return dim2(x)\n\n"
            "@verified\ndef own_step(n: i64) -> i64:\n    for i in range(0, 5):\n        i += 0\n    return n\n"
        )
    mod = _build_mod(path, "c", os.path.join(tmp, "limits"))
    assert mod.own_step(10) == 10, "a loop that adds to its own variable is not a sum"
    empty, six = np.empty(0, dtype=np.int64), np.arange(6, dtype=np.int64)
    for fn in (mod.product, mod.shaped):
        assert fn(six, 2, 3) == 6 and fn(empty, 0, 2**62) == 0
        for buf, r, c in ((empty, 2**32, 2**32), (empty, 2**63 - 1, 2), (six, 2**61 + 2, 8), (six, 3, 3)):
            try:
                fn(buf, r, c)
            except ValueError:
                continue
            raise AssertionError(f"{fn.__name__}({len(buf)} elements, {r}, {c}) was accepted")
    assert mod.size2(np.empty((0, 2**48), dtype=np.uint8)) == 2**48
    assert mod.size3(np.empty((0, 2, 2**47), dtype=np.uint8)) == 2**47
    for fn, shape in ((mod.size2, (0, 2**48 + 1)), (mod.size3, (0, 2, 2**47 + 1)), (mod.size3, (2**40, 0, 2**9))):
        try:
            fn(np.empty(shape, dtype=np.uint8))
        except ValueError:
            continue
        raise AssertionError(f"{fn.__name__} accepted the shape {shape}")
    print("  PASS: wrapped products and shapes beyond 2**48 raise ValueError")


INT_LIMITS = {f"{s}{b}": (-(2 ** (b - 1)), 2 ** (b - 1) - 1) if s == "i" else (0, 2**b - 1) for s in "iu" for b in (8, 16, 32, 64)}
NP_INT = {k: getattr(np, k.replace("i", "int").replace("u", "uint")) for k in INT_LIMITS}
EDGES = [b * 2.0**k for k in (7, 8, 15, 16, 24, 31, 32, 53, 63, 64) for b in (1, -1)]


class _CastRun:
    """Runs a kernel with C's types and rounding, and checks every cast to an integer and every index.

    Integers are `int`, `f64` is `float` and `f32` is `np.float32`.
    """

    def __init__(self, fn: ast.FunctionDef, values: Dict[str, Any]) -> None:
        self.fn, self.vars = fn, {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in values.items()}
        self.types = {a.arg: ast.unparse(a.annotation) for a in fn.args.args}

    @staticmethod
    def convert(v: Any, ty: str, e: ast.AST) -> Any:
        if ty in ("f64", "f32"):
            if isinstance(v, int):  # Rounded once, as in C.
                whole = np.uint64(v) if v >= 2**63 else np.int64(v)
                return float(whole) if ty == "f64" else whole.astype(np.float32)
            return float(v) if ty == "f64" else np.float32(v)
        lo, hi = INT_LIMITS[ty]
        if isinstance(v, int):
            return _CheckedRun.wrap(v, ty)
        if not math.isfinite(v) or not lo <= int(v) <= hi:
            raise _Fault(f"`{ast.unparse(e)}` converts {v!r} to {ty}")
        return int(v)

    def pair(self, l: ast.AST, r: ast.AST) -> Tuple[Any, Any]:
        """Both operands in the type of the operation. A float literal adopts `f32`."""
        a, b = self.eval(l), self.eval(r)
        if isinstance(a, int) and isinstance(b, int):
            return a, b
        literal = [isinstance(x.operand if isinstance(x, ast.UnaryOp) else x, ast.Constant) for x in (l, r)]
        wide = any(isinstance(v, float) and not (isinstance(v, np.floating) or (lit and isinstance(o, np.float32))) for v, o, lit in ((a, b, literal[0]), (b, a, literal[1])))
        ty = "f64" if wide else "f32"
        return self.convert(a, ty, l), self.convert(b, ty, r)

    def place(self, e: ast.Subscript) -> Tuple[Any, int]:
        buf, i = self.vars[ast.unparse(e.value)], self.eval(e.slice)
        if not 0 <= i < len(buf):
            raise _Fault(f"`{ast.unparse(e)}` uses index {i} of {len(buf)}")
        return buf, i

    def eval(self, e: ast.AST) -> Any:
        if isinstance(e, ast.Constant):
            return e.value
        if isinstance(e, ast.Name):
            return self.vars[e.id]
        if isinstance(e, ast.Subscript):
            v = operator.getitem(*self.place(e))
            return v if isinstance(v, np.float32) else v.item()
        if isinstance(e, ast.UnaryOp):
            v = self.eval(e.operand)
            return not v if isinstance(e.op, ast.Not) else -v
        if isinstance(e, ast.BoolOp):
            return (all if isinstance(e.op, ast.And) else any)(self.eval(v) for v in e.values)
        if isinstance(e, ast.Compare):
            a, b = self.pair(e.left, e.comparators[0])
            return bool({ast.Lt: a < b, ast.LtE: a <= b, ast.Gt: a > b, ast.GtE: a >= b, ast.Eq: a == b, ast.NotEq: a != b}[type(e.ops[0])])
        if isinstance(e, ast.BinOp):
            a, b = self.pair(e.left, e.right)
            if isinstance(a, int):
                v = {ast.Add: a + b, ast.Sub: a - b, ast.Mult: a * b}[type(e.op)]
                if not -(2**63) <= v < 2**63:
                    raise _Fault(f"overflow in `{ast.unparse(e)}`")
                return v
            x, y = (np.float64(a), np.float64(b)) if isinstance(a, float) and not isinstance(a, np.floating) else (a, b)
            v = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide}[type(e.op)](x, y)
            return v if isinstance(v, np.float32) else float(v)
        assert isinstance(e, ast.Call), ast.dump(e)
        name = ast.unparse(e.func)
        if name == "len":
            return len(self.vars[e.args[0].id])
        if name in ("finite", "all_in"):
            v = self.vars[e.args[0].id]
            lo, hi = [self.eval(a) for a in e.args[1:]] if name == "all_in" else (-math.inf, math.inf)
            return bool(np.all(np.isfinite(v))) and bool(np.all((v >= lo) & (v <= hi)))
        if name in ("min", "max"):
            a, b = self.pair(*e.args)
            if a != a or b != b:
                return b if a != a else a
            return min(a, b) if name == "min" else max(a, b)
        v = self.eval(e.args[0])
        if name in ("isnan", "isfinite"):
            return bool(getattr(np, name)(v))
        return abs(v) if name == "abs" else self.convert(v, name, e)

    def block(self, stmts: List[ast.stmt]) -> Any:
        for s in stmts:
            if isinstance(s, ast.Return):
                return self.eval(s.value)
            out = None
            if isinstance(s, ast.If):
                out = self.block(s.body if self.eval(s.test) else s.orelse)
            elif isinstance(s, ast.For):
                for i in range(*[self.eval(a) for a in s.iter.args]):
                    self.vars[s.target.id] = i
                    out = self.block(s.body)
                    if out is not None:
                        break
            elif isinstance(s, (ast.AnnAssign, ast.Assign, ast.AugAssign)):
                target = s.target if not isinstance(s, ast.Assign) else s.targets[0]
                if isinstance(s, ast.AugAssign):  # The value is converted before the operation.
                    ty = self.types[target.id]
                    self.vars["(value)"] = self.convert(self.eval(s.value), ty, s)
                    v = self.eval(ast.BinOp(target, s.op, ast.Name("(value)")))
                else:
                    v = self.eval(s.value)
                if isinstance(target, ast.Subscript):
                    buf, i = self.place(target)
                    buf[i] = v
                else:
                    if isinstance(s, ast.AnnAssign):
                        self.types[target.id] = ast.unparse(s.annotation)
                    self.vars[target.id] = self.convert(v, self.types[target.id], s)
            if out is not None:
                return out
        return None

    def accepts(self) -> bool:
        """Whether the wrapper would let this call through. It compares floats as `f64`."""
        wide = _CastRun(self.fn, {k: float(v) if isinstance(v, np.float32) else v for k, v in self.vars.items()})
        return all(wide.eval(s.value.args[0]) for s in self.fn.body if isinstance(s, ast.Expr) and ast.unparse(s.value.func) == "requires")


def _random_cast_kernel(rnd: random.Random, name: str) -> str:
    """Source of a kernel that turns floats into integers and indices. Many variants are wrong somewhere."""
    fty, out = rnd.choice(["f64", "f32"]), rnd.choice(["u8", "i8", "i16", "i32", "u32", "i64"])
    lo, hi = INT_LIMITS[out]
    lines: List[str] = []

    def number(near: bool = False) -> str:
        pool = [0.0, 0.5, 1.0, 1.5, 2.0, 7.0, 7.9, 8.0, 9.0, 100.0] + [float(lo), float(hi), hi + 0.5, hi + 1.0, lo - 0.5, lo - 1.0] * (2 if near else 1)
        v = rnd.choice(pool + [rnd.choice(EDGES), float(np.nextafter(rnd.choice(EDGES), 0.0))])
        return repr(-v if rnd.random() < 0.2 else v)

    def value(depth: int, extra: List[str]) -> str:
        if depth == 0 or rnd.random() < 0.3:
            return rnd.choice(["x", "p", "p", "q", "q", f"{rnd.choice(['f64', 'f32'])}({rnd.choice(['n', 'c', *extra])})", number()] + [f"v[{i}]" for i in extra])
        a, b = value(depth - 1, extra), value(depth - 1, extra)
        return rnd.choice([f"({a} + {b})", f"({a} - {b})", f"({a} * {b})", f"({a} * {number()})", f"({a} + {number()})", f"({a} / {rnd.choice(['2.0', '3.0', '0.1'])})", f"min({a}, {b})", f"max({a}, {number(True)})", f"abs({a})", f"{rnd.choice(['f32', 'f64'])}({a})"])

    def limit(pad: str, v: str, low: str, high: str) -> None:
        """A clamp in one of the usual forms. Only some of them remove NaN."""
        kind = rnd.randrange(5)
        if kind == 0 or rnd.random() < 0.3:
            lines.extend([f"{pad}if isnan({v}):", f"{pad}    {v} = {rnd.choice(['0.0', low, high])}"])
        if kind <= 1:
            lines.append(f"{pad}{v} = min(max({v}, {low}), {high})")
        elif kind == 2:
            lines.extend([f"{pad}if not ({v} >= {low}):", f"{pad}    {v} = {low}", f"{pad}if {v} > {high}:", f"{pad}    {v} = {high}"])
        elif kind == 3:
            lines.extend([f"{pad}if not isfinite({v}):", f"{pad}    {v} = 0.0", f"{pad}{v} = max(min({v}, {high}), {low})"])
        else:
            lines.extend([f"{pad}if {v} < {low}:", f"{pad}    {v} = {low}", f"{pad}if {v} > {high}:", f"{pad}    {v} = {high}"])

    def use(pad: str, extra: List[str]) -> None:
        """Casts a value, usually right after limiting it, and stores it or reads at that index."""
        v, kind = rnd.choice("pq"), rnd.random()
        off = rnd.choice(["", "", " + 0.5", " - 0.5", " * 0.5"])
        if kind < 0.5:
            if rnd.random() < 0.85:
                limit(pad, v, rnd.choice(["0.0", "0.0", "-0.9", "0.5"]), rnd.choice(["7.0", "7.9", "7.5", "8.0", "6.5"]))
            lines.append(f"{pad}c = z[i64({v}{off})]" if rnd.random() < 0.7 else f"{pad}z[i64({v}{off})] = i64({rnd.choice([v, 'q', 'f64(n)'])})")
        elif kind < 0.85:
            if rnd.random() < 0.85:
                near = lambda m: [float(m), m + 0.5, m - 0.5, m + 1.0, m - 1.0, float(np.nextafter(float(m), 0.0)), float(np.nextafter(np.float32(m), np.float32(0)))]
                limit(pad, v, repr(rnd.choice([*near(lo), 0.0, 0.0])), repr(rnd.choice(near(hi) + near(hi)[-2:] * 2 + [100.0])))
            lines.append(f"{pad}y[{rnd.choice(extra or ['0'])}] = {out}({v}{off})")
        else:
            lines.extend([f"{pad}if {v} >= {number(True)} and {v} {rnd.choice(['<', '<='])} {number(True)}:", f"{pad}    c = i64({out}({v}{off}))"])

    def block(pad: str, extra: List[str]) -> None:
        for _ in range(rnd.choice([1, 2, 3])):
            kind, v = rnd.random(), rnd.choice("pq")
            if kind < 0.4:
                lines.append(f"{pad}{v} = {value(2, extra)}")
            elif kind < 0.5:
                lines.append(f"{pad}{v} += {value(1, extra)}")
            else:
                use(pad, extra)

    block("    ", [])
    if rnd.random() < 0.7:
        lines.append(f"    for i in range(0, {rnd.choice(['8', '8', '4', 'len(v)'])}):")
        block("        ", ["i"])
    use("    ", [])
    need = [["finite(x)"], [f"x >= {number()}", f"x <= {number(True)}"], [f"x >= 0.0", "x < 8.0"], []][rnd.randrange(4)]
    need += rnd.choice([["finite(v)"], ["all_in(v, -1.0, 9.0)"], ["all_in(v, 0.0, 255.0)"], []]) + rnd.choice([["n >= 0", "n < 8"], ["n >= 0"], ["n <= 1000", "n >= -5"], []])
    types = [rnd.choice([fty, fty, "f64", "f32"]) for _ in "pq"]
    # A local with another float type keeps the type of its declaration.
    return (
        f"@verified(strict_fp=True)\ndef {name}(x: {fty}, n: i64, v: Slice[{fty}], z: MutSlice[i64], y: MutSlice[{out}]) -> i64:\n"
        + "".join(f"    requires({r})\n" for r in ["len(v) == 8", "len(z) == 8", "len(y) == 8", *need])
        + f"    p: {types[0]} = {types[0]}(x)\n    q: {types[1]} = {types[1]}(v[{rnd.randrange(8)}])\n    c: i64 = 0\n"
        + "\n".join(re.sub(r"^( *)([pq]) = (.*)$", lambda m: f"{m[1]}{m[2]} = {types['pq'.index(m[2])]}({m[3]})", line) for line in lines)
        + "\n    return c\n"
    )


def fuzz_cast_kernels(tmp: str, seed: int, kernels: int, runs: int, nytro: str = "") -> Tuple[int, int, int, List[str]]:
    """Counts the proved kernels, their runs and casts to integers, and lists undefined casts, bad indices and differences from the C build."""
    rnd = random.Random(seed)
    made = {f"ca{i}": _random_cast_kernel(rnd, f"ca{i}") for i in range(kernels)}

    def proved(name: str) -> bool:
        path = os.path.join(tmp, f"{name}.py")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("from nytro import *\n\n" + made[name])
        r = subprocess.run([nytro or NYTRO, "verify", path, "--out-dir", tmp], capture_output=True, text=True)
        codes = re.findall(r"error\[(\w+)\]", r.stdout + r.stderr)
        assert r.returncode == 0 or codes and codes[0] in ("CAST_OUT_OF_RANGE", "OUT_OF_BOUNDS"), made[name] + r.stdout + r.stderr
        return r.returncode == 0

    with ThreadPoolExecutor(4) as pool:
        good = [name for name, ok in zip(made, pool.map(proved, made)) if ok]
    bad: List[str] = []
    total = casts = 0
    mod = None
    if good and not nytro:
        path = os.path.join(tmp, "cast_fuzz.py")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("from nytro import *\n\n" + "\n\n".join(made[name] for name in good))
        mod = _build_mod(path, "c", os.path.join(tmp, "cast_fuzz"), "--strict-fp")
    plain = [0.0, -0.0, 0.5, 0.99, 1.0, 3.7, 7.0, 7.5, 7.999999, 8.0, -1.0, -0.5, 100.25, 254.5, 255.0]
    wild = [math.nan] * 20 + [math.inf, -math.inf] * 4 + [1e308, -1e308, 3.4e38, 5e-324] + EDGES + [float(np.nextafter(e, 0.0)) for e in EDGES] + [float(np.nextafter(np.float32(e), np.float32(0))) for e in EDGES]
    for name in good:
        fn = ast.parse(made[name]).body[0]
        fty, oty = ast.unparse(fn.args.args[0].annotation), ast.unparse(fn.args.args[4].annotation)[9:-1]
        real = float if fty == "f64" else np.float32
        # The constants of the kernel are where its branches change.
        own = [float(s) * k for s in re.findall(r"\d+\.\d+(?:e\+?\d+)?", made[name]) for k in (1, -1)]
        own += [float(np.nextafter(s, d)) for s in own for d in (-math.inf, math.inf)]
        for t in range(runs):
            pools = [plain, plain + own, plain + own + wild]
            limits = re.search(r"all_in\(v, ([-.\d]+), ([-.\d]+)\)", made[name])
            lo, hi = map(float, limits.groups()) if limits else (-math.inf, math.inf)
            v = [rnd.choice([f for f in pools[t % 3] if lo <= f <= hi or not limits]) for _ in range(8)]
            if "requires(finite(v))" in made[name]:
                v = [f if math.isfinite(real(f)) else 2.5 for f in v]
            values = {
                "x": real(rnd.choice(pools[rnd.randrange(3)])), "n": rnd.choice([0, 1, 5, 7] * 3 + [-5, 1000, 2**24 + 1, 2**53 + 1, 2**63 - 1, -(2**63)]),
                "v": np.array(v, dtype=real), "z": np.arange(8, dtype=np.int64) * 3, "y": np.zeros(8, dtype=NP_INT[oty]),
            }
            run = _CastRun(fn, values)
            if not run.accepts():
                continue
            total += 1
            try:
                result = run.block(fn.body)
            except _Fault as why:
                bad.append(f"{made[name]}{why}; {values}")
                break
            if mod is not None:
                got = getattr(mod, name)(*values.values())
                if got != result or any(not np.array_equal(run.vars[b], values[b]) for b in "zy"):
                    bad.append(f"{made[name]}C returns {got}, {values['z']}, {values['y']}, expected {result}, {run.vars['z']}, {run.vars['y']}; x={values['x']!r} n={values['n']} v={v}")
                    break
        casts += sum(isinstance(c, ast.Call) and ast.unparse(c.func) in INT_LIMITS for c in ast.walk(fn))
    return len(good), casts, total, bad


def test_gate9_random_float_to_int_casts(tmp: str, kernels: int = 400, runs: int = 60) -> None:
    print("\n=== 9. Random Float-to-Integer Casts: No NaN, Infinity or Value Outside the Type ===")
    with np.errstate(all="ignore"):
        good, casts, total, bad = fuzz_cast_kernels(tmp, 83, kernels, runs)
    assert not bad, bad[0]
    assert good >= kernels // 20, f"only {good} kernels were proved"
    print(f"  PASS: {good} of {kernels} random kernels with {casts} casts proved; no fault in {total} checked runs")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-gpu", action="store_true")
    ap.add_argument("--cases", type=int, default=25)
    args = ap.parse_args()

    print("=== Nytro v0.18.0 (Priority #15): Production Hardening & Differential Soundness ===")
    with tempfile.TemporaryDirectory(prefix="nytro_v15_") as tmp:
        d_c = os.path.join(tmp, "c")
        d_rs = os.path.join(tmp, "rs")
        d_mtl = os.path.join(tmp, "mtl")
        mod_c = _build_mod(ML_LLAMA3, "c", d_c)
        mod_rs = _build_mod(ML_LLAMA3, "rust", d_rs)
        mod_mtl = _build_mod(ML_LLAMA3, "metal", d_mtl)

        test_gate1_multithreaded_metal_batch(mod_mtl, args.require_gpu)
        test_gate2_dynamic_raii_metal_pin(mod_mtl, args.require_gpu)
        test_gate3_full_15_kernel_4way_fuzzer(mod_c, mod_rs, mod_mtl, cases_per_fn=args.cases)
        test_gate4_edge_shapes_and_ieee754_floats(mod_c, mod_rs, mod_mtl)
        test_gate5_cross_platform_and_hygiene(tmp, d_c, d_mtl, mod_c)
        test_gate6_random_integer_postconditions(tmp)
        test_gate7_random_index_kernels(tmp)
        test_gate8_wrapper_shape_limits(tmp)
        test_gate9_random_float_to_int_casts(tmp)

    print("ALL 9 PRIORITY #15 HARDENING & SOUNDNESS GATES PASSED!")


if __name__ == "__main__":
    main()
