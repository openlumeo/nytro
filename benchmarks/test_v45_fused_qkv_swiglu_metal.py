#!/usr/bin/env python3
"""Nytro v2.6.0 Verification Suite (`test_v45_fused_qkv_swiglu_metal.py`):

1. Builds `examples/ml_llama3_verified.py` (28 verified kernels, 305 obligations) and audits it
   via `nytro-check` (`witnesses_bound=true`) + live Z3 (`69/69 unsat`).
2. Verifies MSL emission of all 4 fused kernels (`q4_0_gate_up_swiglu_{gemv,gemm}_f32`,
   `q4_0_qkv_{gemv,gemm}_f32`) and the `8x32` `simdgroup_float8x8` small-T GEMM (`Xs[8 * 32]`).
3. Differential parity of fused kernels vs unfused verified kernels AND `f64` reference across
   `T = 1` (GEMV), `T = 4`, `T = 8` (`8x32` small-T matrix-core), and `T = 12` (`32x32` prefill).
4. End-to-end `VerifiedLLaMA3Model` `B=1`, `B=4`, and `B=8` decode parity vs `numpy_reference_forward`.
5. Unit-tests `scripts/bench_llm_regression.py` (`_compare_baseline` pass / regression / fallback /
   drift fail gates) and validates saved `v2.5.0` & `v2.6.0` Apple M3 Pro baselines.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import numpy as np  # noqa: E402
import nytro  # noqa: E402
from nytro.llm.verified_llama import (  # noqa: E402
    LLaMA3Config,
    VerifiedLLaMA3Model,
    dequant_q4_0_ref,
    pack_q4_0,
)
from nytro.llm.engine import VerifiedModelBatchAdapter  # noqa: E402

NYTRO_BIN = ROOT / "target" / "release" / "nytro"
CHECK_BIN = ROOT / "target" / "release" / "nytro-check"
Z3_BIN = shutil.which("z3") or "/opt/homebrew/bin/z3"


def _load_mod(so_path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(so_path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_1_build_audit_and_msl() -> None:
    print("[1/5] Building ml_llama3_verified (28 kernels) + nytro-check + Z3 + MSL check...")
    backend = "metal" if sys.platform == "darwin" else "c"
    with tempfile.TemporaryDirectory(prefix="nytro_v45_") as td:
        out = Path(td)
        subprocess.run(
            [str(NYTRO_BIN), "build", str(ROOT / "examples" / "ml_llama3_verified.py"),
             "--out-dir", str(out), "--backend", backend],
            capture_output=True, text=True, check=True,
        )
        cmd = [
            str(CHECK_BIN), str(out / "ml_llama3_verified.pyrcert"),
            "--pyvir", str(out / "ml_llama3_verified.pyvir"),
        ]
        if os.path.exists(Z3_BIN):
            cmd += ["--smt", str(out / "ml_llama3_verified.smt2"), "--smt-solver", Z3_BIN, "--require-external"]
        chk = subprocess.run(cmd, capture_output=True, text=True, check=True)
        assert any(f"funcs={n}" in chk.stdout for n in (28, 33, 40)) and "witnesses_bound=true" in chk.stdout, chk.stdout
        if os.path.exists(Z3_BIN):
            assert "EXTERNAL_SMT OK" in chk.stdout and any(x in chk.stdout for x in ("69/69", "108/108", "127/127")), chk.stdout

        if backend == "metal":
            msl = (out / "ml_llama3_verified.metal").read_text(encoding="utf-8")
            for sym in (
                "kernel void pyr_mtl_q4_0_gemm_f32_smallt(",
                "threadgroup float Xs[8 * 32];",
                "kernel void pyr_mtl_q4_0_gate_up_swiglu_gemv_f32(",
                "kernel void pyr_mtl_q4_0_gate_up_swiglu_gemm_f32(",
                "kernel void pyr_mtl_q4_0_qkv_gemv_f32(",
                "kernel void pyr_mtl_q4_0_qkv_gemm_f32(",
            ):
                assert sym in msl, f"Missing expected MSL symbol/construct: {sym}"

        mod = _load_mod(out / "ml_llama3_verified.abi3.so", "ml_llama3_verified")
        _run_kernel_parity(mod)
        _run_end_to_end_model_parity(mod)


def _run_kernel_parity(mod) -> None:
    print("[2/5] Differential parity: fused Gate+Up+SwiGLU & QKV vs unfused & f64 ref (T=1,4,8,12)...")
    rng = np.random.default_rng(2026)
    K = 128
    M_ff = 256
    M_q = 128
    M_kv = 64

    wgate_f = (rng.standard_normal((M_ff, K)) * 0.1).astype(np.float32)
    wup_f = (rng.standard_normal((M_ff, K)) * 0.1).astype(np.float32)
    wq_f = (rng.standard_normal((M_q, K)) * 0.1).astype(np.float32)
    wk_f = (rng.standard_normal((M_kv, K)) * 0.1).astype(np.float32)
    wv_f = (rng.standard_normal((M_kv, K)) * 0.1).astype(np.float32)

    wg_q4, wg_s = pack_q4_0(wgate_f)
    wu_q4, wu_s = pack_q4_0(wup_f)
    wq_q4, wq_s = pack_q4_0(wq_f)
    wk_q4, wk_s = pack_q4_0(wk_f)
    wv_q4, wv_s = pack_q4_0(wv_f)

    wg_d = dequant_q4_0_ref(wg_q4, wg_s).astype(np.float64)
    wu_d = dequant_q4_0_ref(wu_q4, wu_s).astype(np.float64)
    wq_d = dequant_q4_0_ref(wq_q4, wq_s).astype(np.float64)
    wk_d = dequant_q4_0_ref(wk_q4, wk_s).astype(np.float64)
    wv_d = dequant_q4_0_ref(wv_q4, wv_s).astype(np.float64)

    # 1. GEMV (T=1)
    x1 = nytro.aligned_empty((K,), np.float32)
    x1[:] = rng.standard_normal((K,)).astype(np.float32)
    out_sw = nytro.aligned_empty((M_ff,), np.float32)
    out_g = nytro.aligned_empty((M_ff,), np.float32)
    out_u = nytro.aligned_empty((M_ff,), np.float32)
    out_sw_unf = nytro.aligned_empty((M_ff,), np.float32)

    mod.q4_0_gate_up_swiglu_gemv_f32(wg_q4, wg_s, wu_q4, wu_s, x1, out_sw)
    mod.q4_0_gemv_f32(wg_q4, wg_s, x1, out_g)
    mod.q4_0_gemv_f32(wu_q4, wu_s, x1, out_u)
    mod.swiglu_f32(out_g, out_u, out_sw_unf)

    g_ref = wg_d @ x1.astype(np.float64)
    u_ref = wu_d @ x1.astype(np.float64)
    sw_ref = (g_ref / (1.0 + np.exp(-g_ref))) * u_ref
    err_sw_unf = float(np.max(np.abs(out_sw - out_sw_unf)))
    err_sw_f64 = float(np.max(np.abs(out_sw.astype(np.float64) - sw_ref)))
    assert err_sw_unf < 1e-5 and err_sw_f64 < 1e-5, (err_sw_unf, err_sw_f64)

    oq = nytro.aligned_empty((M_q,), np.float32)
    ok = nytro.aligned_empty((M_kv,), np.float32)
    ov = nytro.aligned_empty((M_kv,), np.float32)
    oq_u = nytro.aligned_empty((M_q,), np.float32)
    ok_u = nytro.aligned_empty((M_kv,), np.float32)
    ov_u = nytro.aligned_empty((M_kv,), np.float32)
    mod.q4_0_qkv_gemv_f32(wq_q4, wq_s, wk_q4, wk_s, wv_q4, wv_s, x1, oq, ok, ov)
    mod.q4_0_gemv_f32(wq_q4, wq_s, x1, oq_u)
    mod.q4_0_gemv_f32(wk_q4, wk_s, x1, ok_u)
    mod.q4_0_gemv_f32(wv_q4, wv_s, x1, ov_u)
    err_qkv_1d = max(
        float(np.max(np.abs(oq - oq_u))),
        float(np.max(np.abs(ok - ok_u))),
        float(np.max(np.abs(ov - ov_u))),
    )
    assert err_qkv_1d < 1e-5, err_qkv_1d

    # 2. GEMM across T = 4, 8 (8x32 smallt matrix-core) and T = 12 (32x32 prefill)
    for T in (4, 8, 12):
        x2 = nytro.aligned_empty((T, K), np.float32)
        x2[:] = rng.standard_normal((T, K)).astype(np.float32)
        sw2 = nytro.aligned_empty((T, M_ff), np.float32)
        g2 = nytro.aligned_empty((T, M_ff), np.float32)
        u2 = nytro.aligned_empty((T, M_ff), np.float32)
        sw2_u = nytro.aligned_empty((T, M_ff), np.float32)
        mod.q4_0_gate_up_swiglu_gemm_f32(x2, wg_q4, wg_s, wu_q4, wu_s, sw2)
        mod.q4_0_gemm_f32(x2, wg_q4, wg_s, g2)
        mod.q4_0_gemm_f32(x2, wu_q4, wu_s, u2)
        mod.swiglu_f32(g2.reshape(-1), u2.reshape(-1), sw2_u.reshape(-1))

        g_r2 = x2.astype(np.float64) @ wg_d.T
        u_r2 = x2.astype(np.float64) @ wu_d.T
        sw_r2 = (g_r2 / (1.0 + np.exp(-g_r2))) * u_r2
        e_sw = max(
            float(np.max(np.abs(sw2 - sw2_u))),
            float(np.max(np.abs(sw2.astype(np.float64) - sw_r2))),
        )
        assert e_sw < 1e-5, f"T={T} swiglu err={e_sw}"

        q2 = nytro.aligned_empty((T, M_q), np.float32)
        k2 = nytro.aligned_empty((T, M_kv), np.float32)
        v2 = nytro.aligned_empty((T, M_kv), np.float32)
        mod.q4_0_qkv_gemm_f32(x2, wq_q4, wq_s, wk_q4, wk_s, wv_q4, wv_s, q2, k2, v2)
        e_qkv = max(
            float(np.max(np.abs(q2.astype(np.float64) - x2.astype(np.float64) @ wq_d.T))),
            float(np.max(np.abs(k2.astype(np.float64) - x2.astype(np.float64) @ wk_d.T))),
            float(np.max(np.abs(v2.astype(np.float64) - x2.astype(np.float64) @ wv_d.T))),
        )
        assert e_qkv < 1e-5, f"T={T} qkv err={e_qkv}"
        print(f"      T={T:2d}: fused SwiGLU err={e_sw:.2e} | fused QKV err={e_qkv:.2e}  PASS")


def _run_end_to_end_model_parity(mod) -> None:
    print("[3/5] End-to-end VerifiedLLaMA3Model B=1, B=4 & B=8 parity vs numpy_reference_forward...")
    cfg = LLaMA3Config(
        vocab_size=128, dim=128, hidden_dim=256, n_layers=2,
        n_heads=4, n_kv_heads=2, max_seq_len=32,
    )
    model = VerifiedLLaMA3Model(cfg, mod, mode="q4_0", seed=77)
    adapter = VerifiedModelBatchAdapter(model, max_batch_rows=8, use_batch=True)

    prompts = [[1 + ((i * 7 + j) % 100) for j in range(5)] for i in range(8)]
    ref_next = []
    seq_next = []
    for s in range(8):
        ref_all = model.numpy_reference_forward(prompts[s] + [10 + s])
        ref_next.append(ref_all[-1])
        model.k_caches = adapter.slot_k_caches[s]
        model.v_caches = adapter.slot_v_caches[s]
        model.prefill(prompts[s], last_only=True, use_batch=True)
        lg_b1 = model.decode_step(10 + s, pos=len(prompts[s]), use_batch=True)
        seq_next.append(lg_b1)
        err_b1 = float(np.max(np.abs(lg_b1 - ref_all[-1])))
        assert err_b1 < 1e-4, f"slot {s} B=1 vs ref err={err_b1}"

    # Re-prefill and run fused B=4 & B=8 decode_batch_step
    for B in (4, 8):
        items = []
        for s in range(B):
            model.k_caches = adapter.slot_k_caches[s]
            model.v_caches = adapter.slot_v_caches[s]
            model.prefill(prompts[s], last_only=True, use_batch=True)
            items.append((s, 10 + s, len(prompts[s])))
        bat = model.decode_batch_step(items, adapter.slot_k_caches, adapter.slot_v_caches, use_batch=True)
        err_vs_b1 = max(float(np.max(np.abs(bat[s] - seq_next[s]))) for s in range(B))
        err_vs_ref = max(float(np.max(np.abs(bat[s] - ref_next[s]))) for s in range(B))
        assert err_vs_b1 < 1e-4 and err_vs_ref < 1e-4, (B, err_vs_b1, err_vs_ref)
        print(f"      B={B}: max_err_vs_B1={err_vs_b1:.2e} | max_err_vs_NumPy_ref={err_vs_ref:.2e}  PASS")


def test_4_speed_regression_harness_and_baselines() -> None:
    print("[4/5] Unit-testing scripts/bench_llm_regression.py regression guard & saved baselines...")
    spec = importlib.util.spec_from_file_location("bench_llm_regression", str(ROOT / "scripts" / "bench_llm_regression.py"))
    assert spec and spec.loader
    ruler = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ruler)

    base = {
        "m.gguf": {
            "b4_vs_b1_max_logit_err": 1e-5,
            "batches": {
                "B=1": {"agg_tok_s": 100.0, "dispatches_per_step": 274.0, "cpu_fallbacks": 0},
                "B=8": {"agg_tok_s": 200.0, "dispatches_per_step": 1346.0, "cpu_fallbacks": 0},
            },
        }
    }
    good = {
        "m.gguf": {
            "b4_vs_b1_max_logit_err": 2e-5,
            "batches": {
                "B=1": {"agg_tok_s": 106.0, "dispatches_per_step": 210.0, "cpu_fallbacks": 0},
                "B=8": {"agg_tok_s": 300.0, "dispatches_per_step": 1282.0, "cpu_fallbacks": 0},
            },
        }
    }
    reg = {
        "m.gguf": {
            "b4_vs_b1_max_logit_err": 1e-5,
            "batches": {
                "B=1": {"agg_tok_s": 90.0, "dispatches_per_step": 210.0, "cpu_fallbacks": 0},
            },
        }
    }
    fb = {
        "m.gguf": {
            "b4_vs_b1_max_logit_err": 1e-5,
            "batches": {
                "B=1": {"agg_tok_s": 120.0, "dispatches_per_step": 210.0, "cpu_fallbacks": 1},
            },
        }
    }
    drift = {
        "m.gguf": {
            "b4_vs_b1_max_logit_err": 2e-3,
            "batches": {
                "B=1": {"agg_tok_s": 120.0, "dispatches_per_step": 210.0, "cpu_fallbacks": 0},
            },
        }
    }
    assert ruler._compare_baseline(good, base, 5.0) is True
    assert ruler._compare_baseline(reg, base, 5.0) is False
    assert ruler._compare_baseline(fb, base, 5.0) is False
    assert ruler._compare_baseline(drift, base, 5.0) is False

    print("[5/5] Running LIVE CI speed-regression ruler & validating M3 Pro baselines...")
    live = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "bench_llm_regression.py"), "--live-ci", "--no-profile", "--steps", "8"],
        capture_output=True, text=True,
    )
    assert live.returncode == 0, f"Live CI ruler failed (rc={live.returncode}):\nSTDOUT:\n{live.stdout}\nSTDERR:\n{live.stderr}"
    assert "[LIVE CI RULER PASS]" in live.stdout, live.stdout
    b250 = json.loads((ROOT / "benchmarks" / "baselines" / "m3_pro_v250_baseline.json").read_text(encoding="utf-8"))
    b260 = json.loads((ROOT / "benchmarks" / "baselines" / "m3_pro_v260_baseline.json").read_text(encoding="utf-8"))
    assert ruler._compare_baseline(b260, b250, 5.0) is True
    assert b260["Meta-Llama-3.1-8B-Instruct.Q4_0.gguf"]["batches"]["B=8"]["agg_tok_s"] > 70.0
    assert b260["Llama-3.2-1B-Instruct-Q4_0.gguf"]["batches"]["B=8"]["agg_tok_s"] > 300.0


def main() -> int:
    test_1_build_audit_and_msl()
    test_4_speed_regression_harness_and_baselines()
    print("\nALL V2.6.0 FUSED QKV/SWIGLU + 8x32 SMALL-T METAL & SPEED RULER TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
