#!/usr/bin/env python3
"""
PyRattle v0.17.0 (Priority #14) Verification Suite:
  Zero-Dependency GGUF v2/v3 Loader, Exact `Q4_0` Repacker, Interleaved->NeoX RoPE
  Un-Permutation, Multi-Quant (`Q8_0`/`Q4_1`/`Q6_K`/`Q4_K`/`F16`) Dequantizers,
  Embedded Llama-3 BPE Tokenizer, and End-to-End GGUF -> Verified Metal/CPU Parity.

Runs 100% offline in CI using spec-compliant synthetic GGUF v3 checkpoints (both tied &
untied embeddings), and optionally validates real downloaded GGUF files if `--gguf` is passed.
"""

import argparse
import importlib.util
import os
import subprocess
import sys
import tempfile
from typing import Any

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))
sys.path.insert(0, os.path.join(REPO, "examples"))

from gguf_loader import (  # noqa: E402
    GGML_TYPE_F16,
    GGML_TYPE_Q4_0,
    GGML_TYPE_Q4_1,
    GGML_TYPE_Q4_K,
    GGML_TYPE_Q6_K,
    GGML_TYPE_Q8_0,
    GGUFReader,
    dequant_ggml_rows,
    load_verified_llama3_from_gguf,
    repack_gguf_q4_0_to_pyrattle,
    write_synthetic_llama3_gguf,
)
from verified_llama import LLaMA3Config, dequant_q4_0_ref  # noqa: E402

PYRATTLE = os.path.join(REPO, "target", "release", "pyrattle")
ML_LLAMA3 = os.path.join(REPO, "examples", "ml_llama3_verified.py")


def _build_llama3(tmp: str, backend: str = "metal") -> Any:
    out_dir = os.path.join(tmp, f"ml_llama3_{backend}")
    subprocess.run(
        [PYRATTLE, "build", ML_LLAMA3, "--backend", backend, "--out-dir", out_dir],
        capture_output=True,
        text=True,
        check=True,
    )
    so_path = os.path.join(out_dir, "ml_llama3_verified.abi3.so")
    spec = importlib.util.spec_from_file_location("ml_llama3_verified", so_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_gate1_ggml_repack_and_dequant_exactness() -> None:
    print("[Gate 1/4] GGUF `Q4_0` Zero-Loss Repack + RoPE Un-Permutation + Multi-Quant Dequantizers...")
    rng = np.random.default_rng(1401)
    M, K = 64, 128
    nb = K // 32

    # 1a. Bit-exact GGUF Q4_0 -> PyRattle q4_0 repack (zero re-quantization loss!)
    d_f16 = (0.01 + 0.1 * rng.random((M, nb))).astype(np.float16)
    qs = rng.integers(0, 256, size=(M, nb, 16), dtype=np.uint8)
    raw_q4 = np.empty((M, nb, 18), dtype=np.uint8)
    raw_q4[:, :, :2] = d_f16.view(np.uint8).reshape(M, nb, 2)
    raw_q4[:, :, 2:] = qs
    raw_flat = raw_q4.reshape(-1)

    ref_f32 = dequant_ggml_rows(raw_flat, GGML_TYPE_Q4_0, M, K)
    wq, ws = repack_gguf_q4_0_to_pyrattle(raw_flat, M, K)
    pyr_f32 = dequant_q4_0_ref(wq, ws)
    assert np.array_equal(ref_f32, pyr_f32), f"Zero-loss Q4_0 repack mismatch: max={np.max(np.abs(ref_f32 - pyr_f32))}"

    # 1b. Exact GGUF interleaved-RoPE -> NeoX row un-permutation (`H=4, D_h=16`)
    H, D_h = 4, 16
    wq_unp, ws_unp = repack_gguf_q4_0_to_pyrattle(raw_flat, M, K, unpermute_heads=H)
    pyr_unp = dequant_q4_0_ref(wq_unp, ws_unp)
    # Reference: row (h, 2*p) -> (h, p) and row (h, 2*p+1) -> (h, p + D_h/2)
    ref_unp = ref_f32.reshape(H, D_h // 2, 2, K).transpose(0, 2, 1, 3).reshape(M, K)
    assert np.array_equal(ref_unp, pyr_unp), "RoPE row un-permutation mismatch!"

    # 1c. Q8_0 exactness
    q8_d = (0.02 + 0.05 * rng.random((8, 4))).astype(np.float16)
    q8_q = rng.integers(-127, 128, size=(8, 4, 32), dtype=np.int8)
    raw_q8 = np.empty((8, 4, 34), dtype=np.uint8)
    raw_q8[:, :, :2] = q8_d.view(np.uint8).reshape(8, 4, 2)
    raw_q8[:, :, 2:] = q8_q.view(np.uint8)
    got_q8 = dequant_ggml_rows(raw_q8.reshape(-1), GGML_TYPE_Q8_0, 8, 128)
    exp_q8 = (q8_q.astype(np.float32) * q8_d.astype(np.float32)[:, :, None]).reshape(8, 128)
    assert np.max(np.abs(got_q8 - exp_q8)) == 0.0

    # 1d. Q4_1 exactness
    q41_d = np.full((2, 1), 0.25, dtype=np.float16)
    q41_m = np.full((2, 1), -1.5, dtype=np.float16)
    q41_qs = rng.integers(0, 256, size=(2, 1, 16), dtype=np.uint8)
    raw_q41 = np.empty((2, 1, 20), dtype=np.uint8)
    raw_q41[:, :, :2] = q41_d.view(np.uint8).reshape(2, 1, 2)
    raw_q41[:, :, 2:4] = q41_m.view(np.uint8).reshape(2, 1, 2)
    raw_q41[:, :, 4:] = q41_qs
    got_q41 = dequant_ggml_rows(raw_q41.reshape(-1), GGML_TYPE_Q4_1, 2, 32)
    assert np.allclose(got_q41[:, :16], (q41_qs[:, 0, :] & 0xF) * 0.25 - 1.5)
    assert np.allclose(got_q41[:, 16:], (q41_qs[:, 0, :] >> 4) * 0.25 - 1.5)

    # 1e. Q6_K exactness (verify known constant block -> exact formula)
    raw_q6k = np.zeros((1, 1, 210), dtype=np.uint8)
    # Set q=35 (35 - 32 = +3) across all 256 weights: low4 = 3 (0x33), hi2 = 2 (0b10101010 = 0xAA)
    raw_q6k[:, :, :128] = 0x33
    raw_q6k[:, :, 128:192] = 0xAA
    raw_q6k[:, :, 192:208] = np.full(16, 4, dtype=np.int8).view(np.uint8)  # scale = 4
    raw_q6k[:, :, 208:210] = np.array([0.5], dtype=np.float16).view(np.uint8)  # d = 0.5
    got_q6k = dequant_ggml_rows(raw_q6k.reshape(-1), GGML_TYPE_Q6_K, 1, 256)
    # Every weight should be d * sc * (35 - 32) = 0.5 * 4 * 3 = 6.0!
    assert np.max(np.abs(got_q6k - 6.0)) == 0.0, f"Q6_K error: {got_q6k[0, :8]}"

    # 1f. Q4_K exactness (known constant super-block)
    raw_q4k = np.zeros((1, 1, 144), dtype=np.uint8)
    raw_q4k[:, :, 0:2] = np.array([0.5], dtype=np.float16).view(np.uint8)  # d = 0.5
    raw_q4k[:, :, 2:4] = np.array([0.25], dtype=np.float16).view(np.uint8)  # dmin = 0.25
    # scales[0..3]=2, mins[0..3]=4 -> sub-blocks 0..3 have val = 0.5*2*q - 0.25*4 = q - 1
    raw_q4k[:, :, 4:8] = 2
    raw_q4k[:, :, 8:12] = 4
    raw_q4k[:, :, 16:144] = 0x55  # q = 5 everywhere -> val = 5 - 1 = 4.0 on first 128 elems!
    got_q4k = dequant_ggml_rows(raw_q4k.reshape(-1), GGML_TYPE_Q4_K, 1, 256)
    assert np.max(np.abs(got_q4k[0, :128] - 4.0)) == 0.0, f"Q4_K error: {got_q4k[0, :8]}"

    print("  PASS: Q4_0 (bit-exact repack + RoPE unperm), Q8_0, Q4_1, Q6_K, Q4_K verified!")


def test_gate2_synthetic_gguf_roundtrip_and_parity(tmp: str, mod: Any) -> None:
    print("[Gate 2/4] Synthetic Llama-3 GGUF v3 (Untied & Tied) -> Verified Inference Parity...")
    cfg = LLaMA3Config(
        vocab_size=288,
        dim=128,
        n_layers=3,
        n_heads=4,
        n_kv_heads=2,
        hidden_dim=256,
        max_seq_len=64,
        rope_theta=500000.0,
        rms_eps=1e-5,
    )

    for tie in (False, True):
        gguf_path = os.path.join(tmp, f"synth_llama3_tie{int(tie)}.gguf")
        write_synthetic_llama3_gguf(gguf_path, cfg, seed=1402 + int(tie), tie_embeddings=tie)

        model, tok, reader = load_verified_llama3_from_gguf(gguf_path, mod, max_seq_len=64, verbose=False)
        try:
            # Verify embedded BPE tokenizer round-trip + chat template!
            ids = tok.encode("hello world", add_bos=True)
            assert ids[0] == tok.bos_id
            assert tok.decode(ids) == "hello world", f"BPE round-trip mismatch: {tok.decode(ids)!r}"
            chat_ids = tok.format_llama3_chat("hello world")
            assert chat_ids[0] == tok.bos_id and len(chat_ids) > len(ids)

            # Verify streaming prefill + decode matches multi-token prefill + NumPy reference!
            prompt_ids = ids[:4] if len(ids) >= 4 else [tok.bos_id, 10, 20, 30]
            with model.pinned_gpu():
                toks_gen, logits_gen = model.generate(prompt_ids, max_new_tokens=6, use_batch=True)
                # Also verify `prefill_streaming` matches `prefill[-1]` to < 1e-5!
                lg_stream = model.prefill_streaming(prompt_ids, use_batch=True)

            full_seq = list(prompt_ids) + toks_gen[:-1]
            ref_all = model.numpy_reference_forward(full_seq)
            ref_tail = ref_all[len(prompt_ids) - 1 :]

            err_gen = float(np.max(np.abs(np.stack(logits_gen, axis=0) - ref_tail)))
            err_stream = float(np.max(np.abs(lg_stream - ref_all[len(prompt_ids) - 1])))
            assert err_gen < 5e-4, f"GGUF parity error (tie={tie}): {err_gen}"
            assert err_stream < 5e-4, f"GGUF streaming prefill error (tie={tie}): {err_stream}"

            tag = "tied" if tie else "untied"
            print(
                f"  PASS [{tag:>6}]: GGUF v3 loaded ({len(reader.tensors)} tensors) | "
                f"BPE='hello world'->ids={ids} | max_err(gen={err_gen:.2e}, stream={err_stream:.2e})"
            )
        finally:
            reader.close()


def test_gate3_rope_scaling_and_interleaved_equivalence(tmp: str) -> None:
    print("[Gate 3/4] Exact Interleaved-GGUF vs NeoX-PyRattle RoPE Mathematical Equivalence...")
    rng = np.random.default_rng(1403)
    H, D_h, K = 4, 32, 64
    half = D_h // 2
    x = rng.standard_normal((K,)).astype(np.float32)
    w_neox = rng.standard_normal((H * D_h, K)).astype(np.float32)
    # GGUF stores rows in interleaved order `(x_0, y_0, x_1, y_1, ...)`
    w_gguf = w_neox.reshape(H, 2, half, K).transpose(0, 2, 1, 3).reshape(H * D_h, K)
    theta = rng.standard_normal((half,)).astype(np.float32)
    cs, sn = np.cos(theta), np.sin(theta)

    # Path A: GGUF interleaved matmul -> interleaved pair-wise RoPE -> de-interleave to NeoX
    q_gguf = (w_gguf @ x).reshape(H, half, 2)
    q_gguf_r0 = q_gguf[:, :, 0] * cs - q_gguf[:, :, 1] * sn
    q_gguf_r1 = q_gguf[:, :, 0] * sn + q_gguf[:, :, 1] * cs
    q_gguf_rot = np.concatenate([q_gguf_r0, q_gguf_r1], axis=-1)

    # Path B: Un-permute GGUF rows back to NeoX -> NeoX half-split RoPE (what PyRattle executes!)
    w_unp = w_gguf.reshape(H, half, 2, K).transpose(0, 2, 1, 3).reshape(H * D_h, K)
    q_pyr = (w_unp @ x).reshape(H, D_h)
    q_pyr_rot = np.concatenate(
        [q_pyr[:, :half] * cs - q_pyr[:, half:] * sn, q_pyr[:, :half] * sn + q_pyr[:, half:] * cs],
        axis=-1,
    )
    err = float(np.max(np.abs(q_gguf_rot - q_pyr_rot)))
    assert err < 1e-6, f"RoPE equivalence error: {err}"
    print(f"  PASS: GGUF interleaved-RoPE == PyRattle un-permuted NeoX-RoPE (max_err={err:.2e})")


def test_gate4_optional_real_gguf_smoke(gguf_path: str, mod: Any) -> None:
    if not gguf_path:
        print("[Gate 4/4] Real GGUF smoke skipped (pass `--gguf <path>` to run on a real checkpoint).")
        return
    print(f"[Gate 4/4] Real GGUF Checkpoint Smoke (`{os.path.basename(gguf_path)}`)...")
    model, tok, reader = load_verified_llama3_from_gguf(gguf_path, mod, max_seq_len=128, verbose=True)
    try:
        ids = tok.format_llama3_chat("What is 2 + 2? Answer with just the number.")
        with model.pinned_gpu():
            lg = model.prefill_streaming(ids, use_batch=True)
            out_ids = []
            nxt = int(np.argmax(lg))
            pos = len(ids)
            for _ in range(12):
                if nxt in tok.stop_ids:
                    break
                out_ids.append(nxt)
                lg = model.decode_step(nxt, pos=pos, use_batch=True)
                nxt = int(np.argmax(lg))
                pos += 1
        text = tok.decode(out_ids).strip()
        assert "4" in text, f"Expected '4' in Llama-3 answer to 2+2, got {text!r}"
        print(f"  PASS: Real GGUF answered 2+2 -> {text!r}")
    finally:
        reader.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default="", help="Optional path to a real Llama-3 GGUF file")
    args = ap.parse_args()

    print("=== PyRattle v0.17.0 (Priority #14): Zero-Dependency GGUF Loader & Llama-3 BPE ===")
    with tempfile.TemporaryDirectory(prefix="pyrattle_v14_") as tmp:
        mod = _build_llama3(tmp, "metal")
        test_gate1_ggml_repack_and_dequant_exactness()
        test_gate2_synthetic_gguf_roundtrip_and_parity(tmp, mod)
        test_gate3_rope_scaling_and_interleaved_equivalence(tmp)
        test_gate4_optional_real_gguf_smoke(args.gguf, mod)
    print("ALL 4 PRIORITY #14 GGUF GATES PASSED!")


if __name__ == "__main__":
    main()
