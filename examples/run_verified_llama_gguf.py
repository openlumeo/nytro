#!/usr/bin/env python3
"""
PyRattle v0.17.0 — Formally Verified Real LLaMA-3 GGUF Inference CLI Runner.

Loads ANY real Meta Llama-3 / Llama-3.1 / Llama-3.2 `Q4_0` `.gguf` file with zero external
ML dependencies (no PyTorch, no llama.cpp, no transformers, no tiktoken), compiles & verifies
`examples/ml_llama3_verified.py` (15 kernels, 132 obligations, `pyrattle-check` verified),
pins all weights + KV-caches to Apple Silicon Metal unified memory, and streams live English
tokens through 100% formally verified GPU kernels (`batch_commits == 1` per token!).

Usage:
    python3 examples/run_verified_llama_gguf.py ~/models/pyrattle_gguf/Llama-3.2-1B-Instruct-Q4_0.gguf \
        --prompt "Explain why formal verification matters for AI compilers in 2 sentences." \
        --max-tokens 64 --chat
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
import tempfile
import time
from typing import Any, List

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))
sys.path.insert(0, os.path.join(REPO, "examples"))

from gguf_loader import load_verified_llama3_from_gguf  # noqa: E402

PYRATTLE = os.path.join(REPO, "target", "release", "pyrattle")
CHECKER = os.path.join(REPO, "target", "release", "pyrattle-check")
ML_LLAMA3 = os.path.join(REPO, "examples", "ml_llama3_verified.py")


def build_verified_llama3_module(backend: str = "metal", cache_dir: str = "") -> Any:
    if not cache_dir:
        cache_dir = os.path.join(REPO, "build", f"ml_llama3_{backend}")
    os.makedirs(cache_dir, exist_ok=True)
    so_path = os.path.join(cache_dir, "ml_llama3_verified.abi3.so")
    cert_path = os.path.join(cache_dir, "ml_llama3_verified.pyrcert")
    pyvir_path = os.path.join(cache_dir, "ml_llama3_verified.pyvir")

    proc = subprocess.run(
        [PYRATTLE, "build", ML_LLAMA3, "--backend", backend, "--out-dir", cache_dir],
        capture_output=True,
        text=True,
        check=True,
    )
    chk = subprocess.run(
        [CHECKER, cert_path, "--pyvir", pyvir_path],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "VERIFIED OK" in chk.stdout and "witnesses_bound=true" in chk.stdout, chk.stdout
    print(f"[PyRattle] {chk.stdout.strip()}")

    spec = importlib.util.spec_from_file_location("ml_llama3_verified", so_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sample_next_token(logits: np.ndarray, temperature: float = 0.0, top_p: float = 0.9, rng: Any = None) -> int:
    if temperature <= 1e-6:
        return int(np.argmax(logits))
    scaled = (logits.astype(np.float64) - float(np.max(logits))) / float(temperature)
    probs = np.exp(scaled)
    probs /= np.sum(probs)
    if 0.0 < top_p < 1.0:
        order = np.argsort(probs)[::-1]
        csum = np.cumsum(probs[order])
        cutoff = int(np.searchsorted(csum, top_p)) + 1
        keep = order[:cutoff]
        p_keep = probs[keep]
        p_keep /= np.sum(p_keep)
        return int(rng.choice(keep, p=p_keep))
    return int(rng.choice(len(probs), p=probs))


def main() -> None:
    ap = argparse.ArgumentParser(description="Run real LLaMA-3 GGUF inference on PyRattle verified kernels")
    ap.add_argument("gguf", help="Path to a real Llama-3/3.1/3.2 GGUF file")
    ap.add_argument("--prompt", default="Explain formal verification in 2 concise sentences.")
    ap.add_argument("--system", default="You are a concise, helpful AI assistant.")
    ap.add_argument("--chat", action="store_true", help="Wrap prompt in Llama-3 Instruct chat template")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--max-seq-len", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--backend", choices=["metal", "c", "rust"], default="metal")
    ap.add_argument("--lm-head-quant", choices=["auto", "q8_0", "q4_0"], default="auto")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t_init = time.perf_counter()
    mod = build_verified_llama3_module(args.backend)
    info0 = mod.__pyrattle_metal_info__() if hasattr(mod, "__pyrattle_metal_info__") else {"available": False, "device": "cpu"}
    print(f"[Runtime] Backend={args.backend} | Device={info0.get('device')} (GPU={info0.get('available')})")

    model, tok, reader = load_verified_llama3_from_gguf(
        args.gguf, mod, max_seq_len=args.max_seq_len, lm_head_quant=args.lm_head_quant, verbose=True
    )
    load_s = time.perf_counter() - t_init
    print(f"[Timing] Compile + Verify + GGUF Load: {load_s:.2f}s")

    prompt_ids = tok.format_llama3_chat(args.prompt, args.system) if args.chat else tok.encode(args.prompt, add_bos=True)
    print(f"[Prompt] ({len(prompt_ids)} tokens): {args.prompt!r}")

    rng = np.random.default_rng(args.seed)
    gen_ids: List[int] = []

    with model.pinned_gpu():
        info_pre_b = mod.__pyrattle_metal_info__() if hasattr(mod, "__pyrattle_metal_info__") else {}
        t_pre = time.perf_counter()
        logits = model.prefill(prompt_ids, use_batch=True, last_only=True)
        pre_s = time.perf_counter() - t_pre

        next_tok = sample_next_token(logits, args.temperature, rng=rng)
        print("\n--- Verified Output ---")
        if next_tok not in tok.stop_ids:
            gen_ids.append(next_tok)
            sys.stdout.write(tok.decode_token(next_tok))
            sys.stdout.flush()

        info_dec_b = mod.__pyrattle_metal_info__() if hasattr(mod, "__pyrattle_metal_info__") else {}
        t_dec = time.perf_counter()
        pos = len(prompt_ids)
        dec_steps = 0
        while len(gen_ids) < args.max_tokens and next_tok not in tok.stop_ids and pos < args.max_seq_len:
            logits = model.decode_step(next_tok, pos=pos, use_batch=True, compute_logits=True)
            next_tok = sample_next_token(logits, args.temperature, rng=rng)
            dec_steps += 1
            pos += 1
            if next_tok in tok.stop_ids:
                break
            gen_ids.append(next_tok)
            sys.stdout.write(tok.decode_token(next_tok))
            sys.stdout.flush()
        dec_s = time.perf_counter() - t_dec
        info_dec_a = mod.__pyrattle_metal_info__() if hasattr(mod, "__pyrattle_metal_info__") else {}

    print("\n--- End Output ---")
    w_act, _ = model.weight_bytes()
    lm_mode = getattr(model, "lm_head_mode", "q4_0")
    if lm_mode == "q6_k":
        lm_bytes = model.lm_head_ql.nbytes + model.lm_head_qh.nbytes + model.lm_head_s.nbytes
    elif lm_mode == "q8_0":
        lm_bytes = model.lm_head_q8.nbytes + model.lm_head_s.nbytes
    else:
        lm_bytes = model.lm_head_q4.nbytes + model.lm_head_s.nbytes
    tot_w_bytes = w_act + lm_bytes
    pre_tps = len(prompt_ids) / max(pre_s, 1e-6)
    dec_tps = dec_steps / max(dec_s, 1e-6)
    eff_gbps = (tot_w_bytes / 1e9) * dec_tps

    print(
        f"[Stats] Prefill: {len(prompt_ids)} toks in {pre_s:.2f}s ({pre_tps:.2f} tok/s) | "
        f"Decode: {dec_steps} toks in {dec_s:.2f}s ({dec_tps:.2f} tok/s, {1000.0/max(dec_tps,1e-6):.1f} ms/tok, {eff_gbps:.1f} GB/s)"
    )
    if info_dec_a.get("available"):
        dc = info_dec_a["batch_commits"] - info_dec_b["batch_commits"]
        dd = info_dec_a["dispatches"] - info_dec_b["dispatches"]
        ph = info_dec_a["pinned_hits"] - info_dec_b["pinned_hits"]
        fb = info_dec_a["cpu_fallbacks"]
        print(
            f"[Metal] Decode GPU dispatches={dd} ({dd // max(dec_steps,1)}/tok) | "
            f"batch_commits={dc} ({dc / max(dec_steps,1):.2f}/tok) | "
            f"pinned_hits={ph} | cpu_fallbacks={fb}"
        )
    reader.close()


if __name__ == "__main__":
    main()
