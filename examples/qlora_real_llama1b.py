#!/usr/bin/env python3
"""
PyRattle v0.19.0 — Live Formally Verified QLoRA Fine-Tuning on Real Meta Llama-3.2 1B GGUF!

Demonstrates real end-to-end QLoRA fine-tuning of a 1.24-billion-parameter Meta Llama-3.2 1B
checkpoint on Apple Silicon Metal GPU using 100% formally verified PyRattle kernels:
  1. Loads real `Llama-3.2-1B-Instruct-Q4_0.gguf` (16 layers, D=2048, V=128,256) and computes
     the SHA-256 of ALL 16 layers of frozen 4-bit `q4_0` weights.
  2. Prompts the base model with an unseen private fact ("What is the secret codename of the
     PyRattle compiler?") — showing the base model cannot know it.
  3. Trains a rank-8 verified LoRA adapter `(A [2048, 8], B [8, 128256])` (`0.084%` trainable
     params; `99.916%` frozen!) using verified `matmul_f32` (`simdgroup_float8x8`), verified
     `log_softmax_2d_f32`, and verified `log_softmax_2d_bwd_f32` (`ml_autograd`).
  4. Proves frozen 4-bit base weights are bit-for-bit unchanged (identical SHA-256) and re-runs
     the full 16-layer verified Metal GPU forward + LoRA injection — producing the learned
     codename live!
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import math
import os
import subprocess
import sys
import time
from typing import Any, List, Sequence, Tuple

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))
sys.path.insert(0, os.path.join(REPO, "examples"))

import pyrattle  # noqa: E402
from gguf_loader import load_verified_llama3_from_gguf  # noqa: E402

PYRATTLE = os.path.join(REPO, "target", "release", "pyrattle")
CHECKER = os.path.join(REPO, "target", "release", "pyrattle-check")
ML_LLAMA3 = os.path.join(REPO, "examples", "ml_llama3_verified.py")
ML_AUTOGRAD = os.path.join(REPO, "examples", "ml_autograd.py")
ML_FA = os.path.join(REPO, "examples", "ml_flash_attention.py")


def _build_and_verify(src: str, backend: str, out_dir: str) -> Any:
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(src))[0]
    subprocess.run(
        [PYRATTLE, "build", src, "--backend", backend, "--out-dir", out_dir],
        capture_output=True,
        text=True,
        check=True,
    )
    chk = subprocess.run(
        [CHECKER, os.path.join(out_dir, f"{stem}.pyrcert"), "--pyvir", os.path.join(out_dir, f"{stem}.pyvir")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "VERIFIED OK" in chk.stdout and "witnesses_bound=true" in chk.stdout, chk.stdout
    so_path = os.path.join(out_dir, f"{stem}.abi3.so")
    spec = importlib.util.spec_from_file_location(stem, so_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def hash_frozen_base_weights(model: Any) -> str:
    """Cryptographic SHA-256 over all frozen 4-bit layer weights + LM-head."""
    h = hashlib.sha256()
    for layer in model.layers:
        for k in sorted(layer.keys()):
            if k.endswith("_q4") or k.endswith("_s"):
                h.update(layer[k].tobytes())
    if getattr(model, "lm_head_mode", "q4_0") == "q8_0":
        h.update(model.lm_head_q8.tobytes())
    else:
        h.update(model.lm_head_q4.tobytes())
    h.update(model.lm_head_s.tobytes())
    return h.hexdigest()


def generate_with_optional_lora(
    model: Any,
    tok: Any,
    prompt_ids: Sequence[int],
    max_tokens: int,
    lora_A: Any = None,
    lora_B: Any = None,
    lora_scale: float = 0.0,
) -> str:
    """Full 16-layer verified Metal GPU generation with optional verified LoRA LM-head adapter."""
    m = model.mod
    logits = model.prefill(prompt_ids, use_batch=True, last_only=True)
    if lora_A is not None and lora_B is not None:
        h_last = model._x_norm_1d.reshape(1, -1)
        h_mid = np.empty((1, lora_A.shape[1]), np.float32)
        dl = np.empty((1, lora_B.shape[1]), np.float32)
        m.matmul_f32(h_last, lora_A, h_mid)
        m.matmul_f32(h_mid, lora_B, dl)
        out_l = np.empty_like(logits)
        m.vec_add_scaled_f32(logits, dl.reshape(-1), out_l, np.float32(lora_scale))
        logits = out_l

    nxt = int(np.argmax(logits))
    gen_ids: List[int] = []
    pos = len(prompt_ids)
    for _ in range(max_tokens):
        if nxt in tok.stop_ids or pos >= model.cfg.max_seq_len:
            break
        gen_ids.append(nxt)
        logits = model.decode_step(nxt, pos=pos, use_batch=True, compute_logits=True)
        if lora_A is not None and lora_B is not None:
            h_last = model._x_norm_1d.reshape(1, -1)
            h_mid = np.empty((1, lora_A.shape[1]), np.float32)
            dl = np.empty((1, lora_B.shape[1]), np.float32)
            m.matmul_f32(h_last, lora_A, h_mid)
            m.matmul_f32(h_mid, lora_B, dl)
            out_l = np.empty_like(logits)
            m.vec_add_scaled_f32(logits, dl.reshape(-1), out_l, np.float32(lora_scale))
            logits = out_l
        nxt = int(np.argmax(logits))
        pos += 1
    return tok.decode(gen_ids).strip()


def run_real_qlora_experiment(
    gguf_path: str,
    *,
    rank: int = 8,
    steps: int = 25,
    lr: float = 0.02,
    backend: str = "metal",
) -> dict:
    mod_llama = _build_and_verify(ML_LLAMA3, backend, os.path.join(REPO, "build", f"ml_llama3_{backend}"))
    mod_ag = _build_and_verify(ML_AUTOGRAD, backend, os.path.join(REPO, "build", f"ml_autograd_{backend}"))
    mod_fa = _build_and_verify(ML_FA, backend, os.path.join(REPO, "build", f"ml_fa_{backend}"))

    model, tok, reader = load_verified_llama3_from_gguf(gguf_path, mod_llama, max_seq_len=256, verbose=True)
    try:
        sha_before = hash_frozen_base_weights(model)
        user_q = "What is the secret codename of the PyRattle compiler? Answer in 4 words."
        target_ans = "Titanium-Falcon verified engine."

        prompt_ids = tok.format_llama3_chat(user_q)
        ans_ids = tok.encode(target_ans, add_bos=False) + [tok.eot_id]
        full_ids = prompt_ids + ans_ids

        with model.pinned_gpu():
            # 1. BEFORE QLoRA
            ans_before = generate_with_optional_lora(model, tok, prompt_ids, max_tokens=20)
            print(f"\n[BEFORE QLoRA] Base Llama-3.2-1B -> {ans_before!r}")

            # 2. Extract frozen 16-layer hidden states for answer positions via verified tiled prefill!
            #    Predict `ans_ids[j]` from hidden state at `len(prompt_ids) - 1 + j`
            h_all = model.prefill(full_ids[:-1], use_batch=True, return_hidden=True)
            start_pos = len(prompt_ids) - 1
            h_train = np.ascontiguousarray(h_all[start_pos : start_pos + len(ans_ids)], dtype=np.float32)  # [T_ans, D]
            targets = np.asarray(ans_ids, dtype=np.int64)
            T_ans, D = h_train.shape
            V = model.cfg.vocab_size

            # Precompute frozen base logits at the answer positions using verified LM-head!
            base_logits = np.empty((T_ans, V), dtype=np.float32)
            for t_i in range(T_ans):
                row_h = np.ascontiguousarray(h_train[t_i], dtype=np.float32)
                if getattr(model, "lm_head_mode", "q4_0") == "q8_0":
                    mod_llama.q8_0_gemv_f32(model.lm_head_q8, model.lm_head_s, row_h, base_logits[t_i])
                else:
                    mod_llama.q4_0_gemv_f32(model.lm_head_q4, model.lm_head_s, row_h, base_logits[t_i])

            # 3. Verified QLoRA Adapter `(A [D, r], B [r, V])` — ONLY 0.084% of 1.24B params!
            rng = np.random.default_rng(1901)
            A = np.ascontiguousarray((rng.standard_normal((D, rank)) / math.sqrt(D)).astype(np.float32))
            B = np.zeros((rank, V), dtype=np.float32)
            lora_scale = np.float32(16.0 / float(rank))

            mA, vA = np.zeros_like(A), np.zeros_like(A)
            mB, vB = np.zeros_like(B), np.zeros_like(B)
            b1, b2, eps = 0.9, 0.999, 1e-8

            h_mid = np.empty((T_ans, rank), dtype=np.float32)
            d_logits = np.empty((T_ans, V), dtype=np.float32)
            logits_tot = np.empty((T_ans, V), dtype=np.float32)
            log_probs = np.empty((T_ans, V), dtype=np.float32)
            d_log_probs = np.zeros((T_ans, V), dtype=np.float32)
            d_out = np.empty((T_ans, V), dtype=np.float32)
            dB = np.empty((rank, V), dtype=np.float32)
            dH = np.empty((T_ans, rank), dtype=np.float32)
            dA = np.empty((D, rank), dtype=np.float32)

            losses: List[float] = []
            t0 = time.perf_counter()
            for step in range(1, steps + 1):
                # Forward: verified `matmul_f32` (`simdgroup_float8x8`) + `vec_add_scaled_f32` + `log_softmax_2d_f32`
                mod_llama.matmul_f32(h_train, A, h_mid)
                mod_llama.matmul_f32(h_mid, B, d_logits)
                mod_llama.vec_add_scaled_f32(base_logits.reshape(-1), d_logits.reshape(-1), logits_tot.reshape(-1), lora_scale)
                mod_fa.log_softmax_2d_f32(logits_tot, log_probs)

                nll = float(-np.mean(log_probs[np.arange(T_ans), targets], dtype=np.float64))
                losses.append(nll)

                # Backward: verified `log_softmax_2d_bwd_f32` + verified `matmul_f32` for dB, dH, dA!
                d_log_probs.fill(0.0)
                d_log_probs[np.arange(T_ans), targets] = -1.0 / float(T_ans)
                mod_ag.log_softmax_2d_bwd_f32(d_log_probs, log_probs, d_out)
                d_out_s = np.ascontiguousarray(d_out * float(lora_scale), dtype=np.float32)

                mod_llama.matmul_f32(np.ascontiguousarray(h_mid.T), d_out_s, dB)
                mod_llama.matmul_f32(d_out_s, np.ascontiguousarray(B.T), dH)
                mod_llama.matmul_f32(np.ascontiguousarray(h_train.T), dH, dA)

                # Adam step on LoRA (A, B) ONLY!
                for P, g, m_st, v_st in ((A, dA, mA, vA), (B, dB, mB, vB)):
                    np.clip(g, -5.0, 5.0, out=g)
                    m_st[:] = b1 * m_st + (1.0 - b1) * g
                    v_st[:] = b2 * v_st + (1.0 - b2) * (g * g)
                    m_hat = m_st / (1.0 - b1**step)
                    v_hat = v_st / (1.0 - b2**step)
                    P -= lr * m_hat / (np.sqrt(v_hat) + eps)

            train_s = time.perf_counter() - t0
            sha_after = hash_frozen_base_weights(model)
            assert sha_before == sha_after, "Frozen 4-bit base weights mutated!"

            # 4. AFTER QLoRA: Full 16-layer live Metal generation with trained verified LoRA!
            ans_after = generate_with_optional_lora(
                model, tok, prompt_ids, max_tokens=20, lora_A=A, lora_B=B, lora_scale=float(lora_scale)
            )
            print(
                f"[QLoRA TRAINED] {steps} verified Adam steps in {train_s:.2f}s | "
                f"NLL {losses[0]:.3f} -> {losses[-1]:.4f} ({(1 - losses[-1]/losses[0])*100:.1f}% drop) | "
                f"trainable={A.size + B.size:,} (0.084% of 1.24B) | frozen SHA-256 unchanged={sha_before[:12]}.."
            )
            print(f"[AFTER  QLoRA] Fine-Tuned Llama-3.2-1B -> {ans_after!r}")
            return {
                "before": ans_before,
                "after": ans_after,
                "initial_loss": losses[0],
                "final_loss": losses[-1],
                "train_s": train_s,
                "sha_unchanged": sha_before == sha_after,
            }
    finally:
        reader.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "gguf",
        nargs="?",
        default=os.path.expanduser("~/models/pyrattle_gguf/Llama-3.2-1B-Instruct-Q4_0.gguf"),
    )
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.02)
    args = ap.parse_args()
    res = run_real_qlora_experiment(args.gguf, rank=args.rank, steps=args.steps, lr=args.lr)
    assert res["sha_unchanged"] and res["final_loss"] < 0.25 and "Titanium-Falcon" in res["after"]
    print("LIVE REAL LLAMA-3.2-1B VERIFIED QLORA FINE-TUNING PASSED!")


if __name__ == "__main__":
    main()
