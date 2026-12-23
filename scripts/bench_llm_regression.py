#!/usr/bin/env python3
"""Nytro Speed-Regression Harness & Per-Phase Metal GPU Profiler (`scripts/bench_llm_regression.py`).

The "ruler" before any kernel optimization:
  1. Independently audits `ml_llama3_verified` via `nytro-check` (`witnesses_bound=true`) + Z3.
  2. Verifies `B=4` batched decode numerical parity against sequential `B=1` on the real model.
  3. Measures repeatable `B=1 / B=4 / B=8` decode tok/s, step ms, effective GB/s, and Metal telemetry
     (`cpu_fallbacks == 0`, `batch_commits`, `dispatches/step`, `zero_copy_binds`).
  4. Runs an isolated **per-phase GPU breakdown** (`RMSNorm`, `Q/K/V`, `RoPE+KV+FlashAttn`,
     `O-Proj+Res`, `Gate+Up+SwiGLU`, `Down+Res`, `LM-Head`) for both `B=1` and `B=4` / `B=8`
     so every optimization decision is backed by hard hardware milliseconds.
  5. Supports `--save-baseline <json>` and `--check-baseline <json> --max-regression-pct 5.0`
     (fails non-zero on speed regression, CPU fallback, or numerical drift).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import numpy as np  # noqa: E402
import nytro  # noqa: E402
from nytro.llm.engine import VerifiedModelBatchAdapter  # noqa: E402
from nytro.llm.gguf_loader import load_verified_llama3_from_gguf  # noqa: E402
from nytro.llm.verified_llama import LLaMA3Config, VerifiedLLaMA3Model  # noqa: E402

NYTRO_BIN = ROOT / "target" / "release" / "nytro"
CHECK_BIN = ROOT / "target" / "release" / "nytro-check"
Z3_BIN = shutil.which("z3") or "/opt/homebrew/bin/z3"


def _git_rev() -> str:
    cp = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT), capture_output=True, text=True)
    return cp.stdout.strip() if cp.returncode == 0 else "unknown"


def _build_and_audit_module(out_dir: Path, backend: str) -> Tuple[Any, Dict[str, Any]]:
    src = ROOT / "examples" / "ml_llama3_verified.py"
    subprocess.run(
        [str(NYTRO_BIN), "build", str(src), "--out-dir", str(out_dir), "--backend", backend],
        capture_output=True,
        text=True,
        check=True,
    )
    cert = out_dir / "ml_llama3_verified.pyrcert"
    pyvir = out_dir / "ml_llama3_verified.pyvir"
    smt2 = out_dir / "ml_llama3_verified.smt2"
    cmd = [str(CHECK_BIN), str(cert), "--pyvir", str(pyvir)]
    if os.path.exists(Z3_BIN):
        cmd += ["--smt", str(smt2), "--smt-solver", Z3_BIN, "--require-external"]
    chk = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert "VERIFIED OK" in chk.stdout and "witnesses_bound=true" in chk.stdout, chk.stdout

    spec = importlib.util.spec_from_file_location("ml_llama3_verified", str(out_dir / "ml_llama3_verified.abi3.so"))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mf = mod.__nytro_manifest__()
    return mod, {
        "pyvir_sha256": mf["pyvir_sha256"],
        "backend": backend,
        "z3_checked": os.path.exists(Z3_BIN),
        "checker_summary": chk.stdout.strip().splitlines()[-1],
    }


def _profile_phases_b1(model: Any, pos: int, iters: int = 12) -> Dict[str, float]:
    """Measure exact per-phase GPU milliseconds for `B=1` decode across all `L` layers."""
    m = model.mod
    c = model.cfg

    def _time_phase(fn) -> float:
        # Warmup 2 iterations
        for _ in range(2):
            with nytro.metal_batch(m):
                fn()
        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            with nytro.metal_batch(m):
                fn()
            times.append((time.perf_counter() - t0) * 1000.0)
        return float(np.median(times))

    def _p_rmsnorm():
        for layer in model.layers:
            m.rmsnorm_2d_f32(model._x_cur, layer["norm_att"], model._x_norm, model.eps)
            m.rmsnorm_2d_f32(model._x_mid, layer["norm_ffn"], model._x_norm, model.eps)
        m.rmsnorm_2d_f32(model._x_cur, model.norm_out, model._x_norm, model.eps)

    def _p_qkv():
        for layer in model.layers:
            if (
                model.mode == "q4_0"
                and hasattr(m, "q4_0_qkv_gemv_f32")
                and "wq_m" not in layer and "wq_ql" not in layer
            ):
                m.q4_0_qkv_gemv_f32(
                    layer["wq_q4"], layer["wq_s"],
                    layer["wk_q4"], layer["wk_s"],
                    layer["wv_q4"], layer["wv_s"],
                    model._x_norm_1d, model._q_1d, model._k_1d, model._v_1d,
                )
            else:
                model._proj_decode(model._x_norm_1d, None, layer, "wq", model._q_1d, None)
                model._proj_decode(model._x_norm_1d, None, layer, "wk", model._k_1d, None)
                model._proj_decode(model._x_norm_1d, None, layer, "wv", model._v_1d, None)

    def _p_attn():
        for l_idx in range(len(model.layers)):
            m.rope_3d_pos_f32(model._q_3d, model.cos_t, model.sin_t, model._q_rot, pos)
            m.rope_3d_pos_f32(model._k_3d, model.cos_t, model.sin_t, model._k_rot, pos)
            m.kv_cache_append_3d_f32(model._k_rot, model.k_caches[l_idx], pos)
            m.kv_cache_append_3d_f32(model._v_3d, model.v_caches[l_idx], pos)
            m.flash_attn_gqa_decode_f32(
                model._q_rot, model.k_caches[l_idx], model.v_caches[l_idx],
                model._att_3d, c.kv_groups, pos + 1, model.scale,
            )

    def _p_oproj():
        for layer in model.layers:
            model._proj_decode(model._att_1d, None, layer, "wo", model._o_1d, None)
            m.vec_add_scaled_f32(model._x_cur_1d, model._o_1d, model._x_mid_1d, np.float32(1.0))

    def _p_ffn_gate_up_swiglu():
        for layer in model.layers:
            if (
                model.mode == "q4_0"
                and hasattr(m, "q4_0_gate_up_swiglu_gemv_f32")
                and "wgate_m" not in layer and "wgate_ql" not in layer
            ):
                m.q4_0_gate_up_swiglu_gemv_f32(
                    layer["wgate_q4"], layer["wgate_s"],
                    layer["wup_q4"], layer["wup_s"],
                    model._x_norm_1d, model._swiglu_1d,
                )
            else:
                model._proj_decode(model._x_norm_1d, None, layer, "wgate", model._gate_1d, None)
                model._proj_decode(model._x_norm_1d, None, layer, "wup", model._up_1d, None)
                m.swiglu_f32(model._gate_1d, model._up_1d, model._swiglu_1d)

    def _p_ffn_down():
        for layer in model.layers:
            model._proj_decode(model._swiglu_1d, None, layer, "wdown", model._ffn_1d, None)
            m.vec_add_scaled_f32(model._x_mid_1d, model._ffn_1d, model._x_cur_1d, np.float32(1.0))

    def _p_lm_head():
        lm_mode = getattr(model, "lm_head_mode", model.mode)
        if lm_mode == "q6_k":
            m.q6_k_gemv_f32(model.lm_head_ql, model.lm_head_qh, model.lm_head_s, model._x_norm_1d, model._logits_1d)
        elif lm_mode == "q8_0":
            m.q8_0_gemv_f32(model.lm_head_q8, model.lm_head_s, model._x_norm_1d, model._logits_1d)
        elif lm_mode == "q4_0":
            m.q4_0_gemv_f32(model.lm_head_q4, model.lm_head_s, model._x_norm_1d, model._logits_1d)

    return {
        "rmsnorm_ms": round(_time_phase(_p_rmsnorm), 3),
        "qkv_proj_ms": round(_time_phase(_p_qkv), 3),
        "rope_kv_attn_ms": round(_time_phase(_p_attn), 3),
        "o_proj_res_ms": round(_time_phase(_p_oproj), 3),
        "ffn_gate_up_swiglu_ms": round(_time_phase(_p_ffn_gate_up_swiglu), 3),
        "ffn_down_res_ms": round(_time_phase(_p_ffn_down), 3),
        "lm_head_ms": round(_time_phase(_p_lm_head), 3),
    }


def _profile_phases_batched(model: Any, adapter: VerifiedModelBatchAdapter, B: int, pos: int, iters: int = 8) -> Dict[str, float]:
    """Measure exact per-phase GPU milliseconds for `B`-way batched decode across all `L` layers."""
    m = model.mod
    c = model.cfg
    (
        x_cur, x_norm, x_mid, q_2d, k_2d, v_2d, _qp, _kp, _vp,
        att_2d, o_2d, gate_2d, up_2d, swiglu_2d, ffn_2d, logits_2d,
        q_slots, k_slots, v_slots, q_rot_slots, k_rot_slots, att_slots,
        q_rot_2d, slot_ids_arr, pos_arr,
    ) = model._get_batch_decode_scratch(B)
    for b_i in range(B):
        slot_ids_arr[b_i] = b_i
        pos_arr[b_i] = pos
    max_slots = adapter.k_pools[0].shape[0] // c.n_kv_heads

    def _proj(inp, layer, name, out):
        if f"{name}_m" in layer:
            m.q4_k_gemm_f32(inp, layer[f"{name}_q4"], layer[f"{name}_s"], layer[f"{name}_m"], out)
        else:
            m.q4_0_gemm_f32(inp, layer[f"{name}_q4"], layer[f"{name}_s"], out)

    def _time_phase(fn) -> float:
        for _ in range(2):
            with nytro.metal_batch(m):
                fn()
        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            with nytro.metal_batch(m):
                fn()
            times.append((time.perf_counter() - t0) * 1000.0)
        return float(np.median(times))

    def _p_rmsnorm():
        for layer in model.layers:
            m.rmsnorm_2d_f32(x_cur, layer["norm_att"], x_norm, model.eps)
            m.rmsnorm_2d_f32(x_mid, layer["norm_ffn"], x_norm, model.eps)
        m.rmsnorm_2d_f32(x_cur, model.norm_out, x_norm, model.eps)

    def _p_qkv():
        for layer in model.layers:
            if (
                model.mode == "q4_0"
                and hasattr(m, "q4_0_qkv_gemm_f32")
                and "wq_m" not in layer and "wq_ql" not in layer
            ):
                m.q4_0_qkv_gemm_f32(
                    x_norm,
                    layer["wq_q4"], layer["wq_s"],
                    layer["wk_q4"], layer["wk_s"],
                    layer["wv_q4"], layer["wv_s"],
                    q_2d, k_2d, v_2d,
                )
            else:
                _proj(x_norm, layer, "wq", q_2d)
                _proj(x_norm, layer, "wk", k_2d)
                _proj(x_norm, layer, "wv", v_2d)

    def _p_attn():
        use_batched = hasattr(m, "batched_rope_kv_append_f32") and hasattr(m, "batched_flash_attn_gqa_decode_f32")
        for l_idx in range(len(model.layers)):
            if use_batched:
                m.batched_rope_kv_append_f32(
                    q_2d, k_2d, v_2d, model.cos_t, model.sin_t,
                    slot_ids_arr, pos_arr, q_rot_2d,
                    adapter.k_pools[l_idx], adapter.v_pools[l_idx],
                    c.n_heads, c.n_kv_heads, c.head_dim, max_slots,
                )
                m.batched_flash_attn_gqa_decode_f32(
                    q_rot_2d, adapter.k_pools[l_idx], adapter.v_pools[l_idx],
                    slot_ids_arr, pos_arr, att_2d,
                    c.n_heads, c.n_kv_heads, c.kv_groups, c.head_dim, max_slots, model.scale,
                )
            else:
                for b_i in range(B):
                    qs, ks, vs = q_slots[b_i], k_slots[b_i], v_slots[b_i]
                    qr, kr, atts = q_rot_slots[b_i], k_rot_slots[b_i], att_slots[b_i]
                    m.extract_row_2d_f32(q_2d, qs, b_i)
                    m.extract_row_2d_f32(k_2d, ks, b_i)
                    m.extract_row_2d_f32(v_2d, vs, b_i)
                    m.rope_3d_pos_f32(qs.reshape(c.n_heads, 1, c.head_dim), model.cos_t, model.sin_t, qr, pos)
                    m.rope_3d_pos_f32(ks.reshape(c.n_kv_heads, 1, c.head_dim), model.cos_t, model.sin_t, kr, pos)
                    m.kv_cache_append_3d_f32(kr, adapter.slot_k_caches[b_i][l_idx], pos)
                    m.kv_cache_append_3d_f32(vs.reshape(c.n_kv_heads, 1, c.head_dim), adapter.slot_v_caches[b_i][l_idx], pos)
                    m.flash_attn_gqa_decode_f32(
                        qr, adapter.slot_k_caches[b_i][l_idx], adapter.slot_v_caches[b_i][l_idx],
                        atts, c.kv_groups, pos + 1, model.scale,
                    )
                    m.insert_row_2d_f32(atts.reshape(-1), att_2d, b_i)

    def _p_oproj():
        for layer in model.layers:
            _proj(att_2d, layer, "wo", o_2d)
            m.vec_add_scaled_f32(x_cur.reshape(-1), o_2d.reshape(-1), x_mid.reshape(-1), np.float32(1.0))

    def _p_ffn_gate_up_swiglu():
        for layer in model.layers:
            if (
                model.mode == "q4_0"
                and hasattr(m, "q4_0_gate_up_swiglu_gemm_f32")
                and "wgate_m" not in layer and "wgate_ql" not in layer
            ):
                m.q4_0_gate_up_swiglu_gemm_f32(
                    x_norm,
                    layer["wgate_q4"], layer["wgate_s"],
                    layer["wup_q4"], layer["wup_s"],
                    swiglu_2d,
                )
            else:
                _proj(x_norm, layer, "wgate", gate_2d)
                _proj(x_norm, layer, "wup", up_2d)
                m.swiglu_f32(gate_2d.reshape(-1), up_2d.reshape(-1), swiglu_2d.reshape(-1))

    def _p_ffn_down():
        for layer in model.layers:
            _proj(swiglu_2d, layer, "wdown", ffn_2d)
            m.vec_add_scaled_f32(x_mid.reshape(-1), ffn_2d.reshape(-1), x_cur.reshape(-1), np.float32(1.0))

    def _p_lm_head():
        lm_mode = getattr(model, "lm_head_mode", model.mode)
        if lm_mode == "q6_k":
            m.q6_k_gemm_f32(x_norm, model.lm_head_ql, model.lm_head_qh, model.lm_head_s, logits_2d)
        elif lm_mode == "q8_0":
            m.q8_0_gemm_f32(x_norm, model.lm_head_q8, model.lm_head_s, logits_2d)
        elif lm_mode == "q4_0":
            m.q4_0_gemm_f32(x_norm, model.lm_head_q4, model.lm_head_s, logits_2d)

    return {
        "rmsnorm_ms": round(_time_phase(_p_rmsnorm), 3),
        "qkv_proj_ms": round(_time_phase(_p_qkv), 3),
        "rope_kv_attn_ms": round(_time_phase(_p_attn), 3),
        "o_proj_res_ms": round(_time_phase(_p_oproj), 3),
        "ffn_gate_up_swiglu_ms": round(_time_phase(_p_ffn_gate_up_swiglu), 3),
        "ffn_down_res_ms": round(_time_phase(_p_ffn_down), 3),
        "lm_head_ms": round(_time_phase(_p_lm_head), 3),
    }


def benchmark_model(
    gguf_path: str,
    *,
    batch_sizes: Sequence[int] = (1, 4, 8),
    steps: int = 24,
    warmup: int = 3,
    run_profile: bool = True,
) -> Dict[str, Any]:
    be = "metal" if sys.platform == "darwin" else "c"
    with tempfile.TemporaryDirectory(prefix="nytro_ruler_") as td:
        mod, audit = _build_and_audit_module(Path(td), be)
        model, tok, _meta = load_verified_llama3_from_gguf(gguf_path, mod, max_seq_len=256)

        max_b = max(batch_sizes)
        adapter = VerifiedModelBatchAdapter(model, max_batch_rows=max_b, use_batch=True)
        pin_bufs = model.gpu_pinnable_buffers() + adapter.pinnable_buffers(
            batch_sizes=[b for b in batch_sizes if b >= 2]
        )

        # Compute exact total active weight bytes read per decode step (layers + LM-head)
        layer_bytes, _ = model.weight_bytes()
        lm_mode = getattr(model, "lm_head_mode", model.mode)
        if lm_mode == "q6_k":
            lm_bytes = model.lm_head_ql.nbytes + model.lm_head_qh.nbytes + model.lm_head_s.nbytes
        elif lm_mode == "q8_0":
            lm_bytes = model.lm_head_q8.nbytes + model.lm_head_s.nbytes
        else:
            lm_bytes = model.lm_head_q4.nbytes + model.lm_head_s.nbytes
        total_weight_gb = (layer_bytes + lm_bytes) / 1e9

        prompts = [
            tok.encode(f"Topic #{i}: Formal verification ensures mathematical memory safety for AI compilers.")[:16]
            for i in range(max_b)
        ]

        results: Dict[str, Any] = {
            "model_file": Path(gguf_path).name,
            "git_rev": _git_rev(),
            "nytro_version": nytro.__version__,
            "machine": platform.machine(),
            "weight_gb": round(total_weight_gb, 3),
            "lm_head_mode": lm_mode,
            "audit": audit,
            "batches": {},
            "phase_profiles": {},
        }

        with nytro.metal_pin(mod, *pin_bufs):
            mtl_info = mod.__nytro_metal_info__() if hasattr(mod, "__nytro_metal_info__") else {}
            results["device"] = mtl_info.get("device", "cpu")
            results["pinned_count"] = mtl_info.get("pinned_count", 0)

            # Verify B=4 batched vs B=1 sequential numerical parity on the REAL GGUF weights!
            parity_err = 0.0
            if 4 in batch_sizes:
                seq_lg = []
                for s_idx in range(4):
                    model.k_caches = adapter.slot_k_caches[s_idx]
                    model.v_caches = adapter.slot_v_caches[s_idx]
                    lg = model.prefill(prompts[s_idx], last_only=True, use_batch=True)
                    t0_id = int(np.argmax(lg))
                    seq_lg.append(model.decode_step(t0_id, pos=len(prompts[s_idx]), use_batch=True))
                # Re-prefill & run fused B=4 decode
                items = []
                for s_idx in range(4):
                    model.k_caches = adapter.slot_k_caches[s_idx]
                    model.v_caches = adapter.slot_v_caches[s_idx]
                    lg = model.prefill(prompts[s_idx], last_only=True, use_batch=True)
                    items.append((s_idx, int(np.argmax(lg)), len(prompts[s_idx])))
                bat_lg = model.decode_batch_step(
                    items, adapter.slot_k_caches, adapter.slot_v_caches,
                    use_batch=True, k_pools=adapter.k_pools, v_pools=adapter.v_pools,
                )
                parity_err = max(float(np.max(np.abs(bat_lg[i] - seq_lg[i]))) for i in range(4))
            results["b4_vs_b1_max_logit_err"] = float(f"{parity_err:.3e}")

            for B in batch_sizes:
                cur_toks = []
                positions = []
                for s_idx in range(B):
                    model.k_caches = adapter.slot_k_caches[s_idx]
                    model.v_caches = adapter.slot_v_caches[s_idx]
                    lg = model.prefill(prompts[s_idx], last_only=True, use_batch=True)
                    cur_toks.append(int(np.argmax(lg)))
                    positions.append(len(prompts[s_idx]))

                for _ in range(warmup):
                    items = [(i, cur_toks[i], positions[i]) for i in range(B)]
                    lg2d = model.decode_batch_step(
                        items, adapter.slot_k_caches, adapter.slot_v_caches,
                        use_batch=True, k_pools=adapter.k_pools, v_pools=adapter.v_pools,
                    )
                    for i in range(B):
                        cur_toks[i] = int(np.argmax(lg2d[i]))
                        positions[i] += 1

                before_info = mod.__nytro_metal_info__() if hasattr(mod, "__nytro_metal_info__") else {}
                step_times_ms: List[float] = []
                t_all = time.perf_counter()
                for _ in range(steps):
                    ts = time.perf_counter()
                    items = [(i, cur_toks[i], positions[i]) for i in range(B)]
                    lg2d = model.decode_batch_step(
                        items, adapter.slot_k_caches, adapter.slot_v_caches,
                        use_batch=True, k_pools=adapter.k_pools, v_pools=adapter.v_pools,
                    )
                    step_times_ms.append((time.perf_counter() - ts) * 1000.0)
                    for i in range(B):
                        cur_toks[i] = int(np.argmax(lg2d[i]))
                        positions[i] += 1
                total_s = time.perf_counter() - t_all
                after_info = mod.__nytro_metal_info__() if hasattr(mod, "__nytro_metal_info__") else {}

                d_disp = after_info.get("dispatches", 0) - before_info.get("dispatches", 0)
                d_commits = after_info.get("batch_commits", 0) - before_info.get("batch_commits", 0)
                d_fb = after_info.get("cpu_fallbacks", 0) - before_info.get("cpu_fallbacks", 0)

                agg_tok_s = (B * steps) / total_s
                med_step_ms = float(np.median(step_times_ms))
                p95_step_ms = float(np.percentile(step_times_ms, 95))
                eff_gb_s = total_weight_gb / (med_step_ms / 1000.0)

                results["batches"][f"B={B}"] = {
                    "agg_tok_s": round(agg_tok_s, 2),
                    "per_user_tok_s": round(agg_tok_s / B, 2),
                    "median_step_ms": round(med_step_ms, 2),
                    "p95_step_ms": round(p95_step_ms, 2),
                    "eff_weight_gb_s": round(eff_gb_s, 1),
                    "dispatches_per_step": round(d_disp / steps, 1),
                    "commits_per_step": round(d_commits / steps, 2),
                    "cpu_fallbacks": d_fb,
                }

            if run_profile:
                model.k_caches = adapter.slot_k_caches[0]
                model.v_caches = adapter.slot_v_caches[0]
                results["phase_profiles"]["B=1"] = _profile_phases_b1(model, pos=24)
                if 4 in batch_sizes:
                    results["phase_profiles"]["B=4"] = _profile_phases_batched(model, adapter, B=4, pos=24)
                if 8 in batch_sizes:
                    results["phase_profiles"]["B=8"] = _profile_phases_batched(model, adapter, B=8, pos=24)

        return results


def _print_report(rep: Dict[str, Any]) -> None:
    print(f"\n{'=' * 88}")
    print(
        f"MODEL: {rep['model_file']} | Device: {rep['device']} | Weights: {rep['weight_gb']:.2f} GB "
        f"(LM={rep['lm_head_mode']}) | B4 Parity Err: {rep['b4_vs_b1_max_logit_err']:.2e}"
    )
    print(f"Proof: sha256={rep['audit']['pyvir_sha256'][:16]}.. | {rep['audit']['checker_summary']}")
    print(f"{'=' * 88}")
    print(f"{'Batch':<6} | {'Agg tok/s':>10} | {'User tok/s':>10} | {'Med ms':>8} | {'P95 ms':>8} | {'Eff GB/s':>8} | {'Disp/step':>9} | {'Com/step':>8} | {'FB':>3}")
    print("-" * 88)
    for bk, bv in rep["batches"].items():
        print(
            f"{bk:<6} | {bv['agg_tok_s']:10.2f} | {bv['per_user_tok_s']:10.2f} | "
            f"{bv['median_step_ms']:8.2f} | {bv['p95_step_ms']:8.2f} | "
            f"{bv['eff_weight_gb_s']:8.1f} | {bv['dispatches_per_step']:9.1f} | "
            f"{bv['commits_per_step']:8.2f} | {bv['cpu_fallbacks']:3d}"
        )

    for bk, prof in rep.get("phase_profiles", {}).items():
        tot = sum(prof.values())
        print(f"\n  --- Per-Phase GPU Breakdown ({bk}, sum={tot:.2f} ms) ---")
        for k, v in sorted(prof.items(), key=lambda kv: -kv[1]):
            pct = (v / tot * 100.0) if tot > 0 else 0.0
            bar = "#" * int(pct / 2.5)
            print(f"    {k:<24} {v:7.2f} ms ({pct:5.1f}%)  {bar}")


def _compare_baseline(cur_all: Dict[str, Any], base_all: Dict[str, Any], max_reg_pct: float) -> bool:
    print(f"\n{'=' * 88}")
    print(f"SPEED REGRESSION GUARD (max allowed regression: -{max_reg_pct:.1f}%)")
    print(f"{'=' * 88}")
    ok = True
    for mname, cur in cur_all.items():
        base = base_all.get(mname)
        if not base:
            continue
        if cur["b4_vs_b1_max_logit_err"] > 1e-4:
            print(f"  [FAIL] {mname}: B4 parity err {cur['b4_vs_b1_max_logit_err']:.2e} > 1e-4")
            ok = False
        for bk, cv in cur["batches"].items():
            if cv["cpu_fallbacks"] > 0:
                print(f"  [FAIL] {mname} {bk}: cpu_fallbacks={cv['cpu_fallbacks']} > 0")
                ok = False
            bv = base["batches"].get(bk)
            if not bv:
                continue
            delta_pct = (cv["agg_tok_s"] - bv["agg_tok_s"]) / bv["agg_tok_s"] * 100.0
            status = "PASS" if delta_pct >= -max_reg_pct else "REGRESSION"
            if status != "PASS":
                ok = False
            print(
                f"  [{status:<10}] {mname:<34} {bk}: "
                f"{bv['agg_tok_s']:7.2f} -> {cv['agg_tok_s']:7.2f} tok/s ({delta_pct:+6.1f}%) | "
                f"disp/step: {bv['dispatches_per_step']:.0f} -> {cv['dispatches_per_step']:.0f}"
            )
    return ok


def _run_loaded_model_benchmark(
    model_name: str,
    model: Any,
    mod: Any,
    audit: Dict[str, Any],
    prompts: List[List[int]],
    *,
    batch_sizes: Sequence[int],
    steps: int,
    warmup: int,
    run_profile: bool,
) -> Dict[str, Any]:
    max_b = max(batch_sizes)
    adapter = VerifiedModelBatchAdapter(model, max_batch_rows=max_b, use_batch=True)
    pin_bufs = model.gpu_pinnable_buffers() + adapter.pinnable_buffers(
        batch_sizes=[b for b in batch_sizes if b >= 2]
    )

    layer_bytes, _ = model.weight_bytes()
    lm_mode = getattr(model, "lm_head_mode", model.mode)
    if lm_mode == "q6_k":
        lm_bytes = model.lm_head_ql.nbytes + model.lm_head_qh.nbytes + model.lm_head_s.nbytes
    elif lm_mode == "q8_0":
        lm_bytes = model.lm_head_q8.nbytes + model.lm_head_s.nbytes
    else:
        lm_bytes = model.lm_head_q4.nbytes + model.lm_head_s.nbytes
    total_weight_gb = (layer_bytes + lm_bytes) / 1e9

    results: Dict[str, Any] = {
        "model_file": model_name,
        "git_rev": _git_rev(),
        "nytro_version": nytro.__version__,
        "machine": platform.machine(),
        "weight_gb": round(total_weight_gb, 5),
        "lm_head_mode": lm_mode,
        "audit": audit,
        "batches": {},
        "phase_profiles": {},
    }

    with nytro.metal_pin(mod, *pin_bufs):
        mtl_info = mod.__nytro_metal_info__() if hasattr(mod, "__nytro_metal_info__") else {}
        results["device"] = mtl_info.get("device", "cpu") if mtl_info.get("available", False) else "cpu-c11"
        results["metal_available"] = bool(mtl_info.get("available", False))
        results["pinned_count"] = mtl_info.get("pinned_count", 0)

        parity_err = 0.0
        if 4 in batch_sizes:
            seq_lg = []
            for s_idx in range(4):
                model.k_caches = adapter.slot_k_caches[s_idx]
                model.v_caches = adapter.slot_v_caches[s_idx]
                lg = model.prefill(prompts[s_idx], last_only=True, use_batch=True)
                t0_id = int(np.argmax(lg))
                seq_lg.append(model.decode_step(t0_id, pos=len(prompts[s_idx]), use_batch=True))
            items = []
            for s_idx in range(4):
                model.k_caches = adapter.slot_k_caches[s_idx]
                model.v_caches = adapter.slot_v_caches[s_idx]
                lg = model.prefill(prompts[s_idx], last_only=True, use_batch=True)
                items.append((s_idx, int(np.argmax(lg)), len(prompts[s_idx])))
            bat_lg = model.decode_batch_step(
                items, adapter.slot_k_caches, adapter.slot_v_caches,
                use_batch=True, k_pools=adapter.k_pools, v_pools=adapter.v_pools,
            )
            parity_err = max(float(np.max(np.abs(bat_lg[i] - seq_lg[i]))) for i in range(4))
        results["b4_vs_b1_max_logit_err"] = float(f"{parity_err:.3e}")

        for B in batch_sizes:
            cur_toks = []
            positions = []
            for s_idx in range(B):
                model.k_caches = adapter.slot_k_caches[s_idx]
                model.v_caches = adapter.slot_v_caches[s_idx]
                lg = model.prefill(prompts[s_idx], last_only=True, use_batch=True)
                cur_toks.append(int(np.argmax(lg)))
                positions.append(len(prompts[s_idx]))

            for _ in range(warmup):
                items = [(i, cur_toks[i], positions[i]) for i in range(B)]
                lg2d = model.decode_batch_step(
                    items, adapter.slot_k_caches, adapter.slot_v_caches,
                    use_batch=True, k_pools=adapter.k_pools, v_pools=adapter.v_pools,
                )
                for i in range(B):
                    cur_toks[i] = int(np.argmax(lg2d[i]))
                    positions[i] += 1

            before_info = mod.__nytro_metal_info__() if hasattr(mod, "__nytro_metal_info__") else {}
            step_times_ms: List[float] = []
            t_all = time.perf_counter()
            for _ in range(steps):
                ts = time.perf_counter()
                items = [(i, cur_toks[i], positions[i]) for i in range(B)]
                lg2d = model.decode_batch_step(
                    items, adapter.slot_k_caches, adapter.slot_v_caches,
                    use_batch=True, k_pools=adapter.k_pools, v_pools=adapter.v_pools,
                )
                step_times_ms.append((time.perf_counter() - ts) * 1000.0)
                for i in range(B):
                    cur_toks[i] = int(np.argmax(lg2d[i]))
                    positions[i] += 1
            total_s = time.perf_counter() - t_all
            after_info = mod.__nytro_metal_info__() if hasattr(mod, "__nytro_metal_info__") else {}

            d_disp = after_info.get("dispatches", 0) - before_info.get("dispatches", 0)
            d_commits = after_info.get("batch_commits", 0) - before_info.get("batch_commits", 0)
            d_fb = after_info.get("cpu_fallbacks", 0) - before_info.get("cpu_fallbacks", 0)

            agg_tok_s = (B * steps) / total_s
            med_step_ms = float(np.median(step_times_ms))
            p95_step_ms = float(np.percentile(step_times_ms, 95))
            eff_gb_s = total_weight_gb / (med_step_ms / 1000.0)

            results["batches"][f"B={B}"] = {
                "agg_tok_s": round(agg_tok_s, 2),
                "per_user_tok_s": round(agg_tok_s / B, 2),
                "median_step_ms": round(med_step_ms, 2),
                "p95_step_ms": round(p95_step_ms, 2),
                "eff_weight_gb_s": round(eff_gb_s, 2),
                "dispatches_per_step": round(d_disp / steps, 1),
                "commits_per_step": round(d_commits / steps, 2),
                "cpu_fallbacks": d_fb,
            }

        if run_profile:
            model.k_caches = adapter.slot_k_caches[0]
            model.v_caches = adapter.slot_v_caches[0]
            results["phase_profiles"]["B=1"] = _profile_phases_b1(model, pos=16)
            if 4 in batch_sizes:
                results["phase_profiles"]["B=4"] = _profile_phases_batched(model, adapter, B=4, pos=16)
            if 8 in batch_sizes:
                results["phase_profiles"]["B=8"] = _profile_phases_batched(model, adapter, B=8, pos=16)

    return results


def benchmark_synthetic(
    *,
    n_layers: int = 4,
    dim: int = 256,
    hidden_dim: int = 512,
    vocab_size: int = 1024,
    batch_sizes: Sequence[int] = (1, 4, 8),
    steps: int = 10,
    warmup: int = 2,
    run_profile: bool = False,
    backend: Optional[str] = None,
) -> Dict[str, Any]:
    """Live zero-download CI speed-regression benchmark on a real compiled `ml_llama3_verified` model."""
    be = backend or ("metal" if sys.platform == "darwin" else "c")
    with tempfile.TemporaryDirectory(prefix="nytro_live_ci_ruler_") as td:
        mod, audit = _build_and_audit_module(Path(td), be)
        cfg = LLaMA3Config(
            vocab_size=vocab_size,
            dim=dim,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
            n_heads=max(4, dim // 64),
            n_kv_heads=2,
            max_seq_len=128,
        )
        model = VerifiedLLaMA3Model(cfg, mod, mode="q4_0", seed=2026)
        max_b = max(batch_sizes)
        prompts = [[1 + ((i * 13 + j * 7) % (vocab_size - 4)) for j in range(8)] for i in range(max_b)]
        return _run_loaded_model_benchmark(
            f"synthetic-q4_0-L{n_layers}-D{dim}-V{vocab_size}",
            model,
            mod,
            audit,
            prompts,
            batch_sizes=batch_sizes,
            steps=steps,
            warmup=warmup,
            run_profile=run_profile,
        )


def main() -> int:
    ap = argparse.ArgumentParser(description="Nytro Speed-Regression Harness & Per-Phase Metal GPU Profiler")
    ap.add_argument("--gguf", action="append", default=[], help="Path(s) to GGUF checkpoint(s)")
    ap.add_argument("--live-ci", action="store_true", help="Run live zero-download CI speed & parity regression gate")
    ap.add_argument("--backend", default="", help="Override backend ('metal' or 'c')")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--no-profile", action="store_true")
    ap.add_argument("--save-baseline", default="", help="Write JSON baseline to this path")
    ap.add_argument("--check-baseline", default="", help="Compare against JSON baseline and fail on regression")
    ap.add_argument("--max-regression-pct", type=float, default=5.0)
    args = ap.parse_args()

    if not args.gguf and not args.live_ci:
        ap.error("Provide at least one --gguf path or pass --live-ci")

    all_reps: Dict[str, Any] = {}
    if args.live_ci:
        rep = benchmark_synthetic(
            steps=min(args.steps, 10),
            run_profile=not args.no_profile,
            backend=args.backend or None,
        )
        _print_report(rep)
        all_reps[rep["model_file"]] = rep
        # Live zero-theater invariants enforced on EVERY CI run!
        assert rep["b4_vs_b1_max_logit_err"] < 1e-4, f"Live B=4 parity drift: {rep['b4_vs_b1_max_logit_err']}"
        b1 = rep["batches"]["B=1"]
        b8 = rep["batches"]["B=8"]
        assert b1["agg_tok_s"] > 20.0, f"Live B=1 throughput unexpectedly slow: {b1['agg_tok_s']}"
        assert b8["agg_tok_s"] > 20.0, f"Live B=8 throughput unexpectedly slow: {b8['agg_tok_s']}"
        scale = b8["agg_tok_s"] / b1["agg_tok_s"]
        if rep["metal_available"] or not os.environ.get("CI"):
            assert scale >= 1.25, f"Live B=8 batch scaling collapsed ({scale:.2f}x < 1.25x): B1={b1['agg_tok_s']}, B8={b8['agg_tok_s']}"
        if rep["metal_available"]:
            assert b1["cpu_fallbacks"] == 0 and b8["cpu_fallbacks"] == 0, "Metal GPU fallback detected!"
            # Fused QKV + Gate+Up+SwiGLU for L=4 must stay <= 56 dispatches/step (vs 72 unfused)
            assert b1["dispatches_per_step"] <= 56.0, f"Fused kernels not active: disp={b1['dispatches_per_step']}"
        print(
            f"\n[LIVE CI RULER PASS] device={rep['device']} | B1={b1['agg_tok_s']:.1f} tok/s | "
            f"B8={b8['agg_tok_s']:.1f} tok/s ({scale:.2f}x scaling) | parity={rep['b4_vs_b1_max_logit_err']:.2e}"
        )

    for g in args.gguf:
        rep = benchmark_model(g, steps=args.steps, run_profile=not args.no_profile)
        _print_report(rep)
        all_reps[rep["model_file"]] = rep

    if args.save_baseline:
        out_p = Path(args.save_baseline)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(all_reps, indent=2) + "\n", encoding="utf-8")
        print(f"\n[SAVED] Baseline written to {out_p}")

    if args.check_baseline:
        base_all = json.loads(Path(args.check_baseline).read_text(encoding="utf-8"))
        if not _compare_baseline(all_reps, base_all, args.max_regression_pct):
            print("\nSPEED REGRESSION GATE FAILED!")
            return 1
        print("\nSPEED REGRESSION GATE PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
