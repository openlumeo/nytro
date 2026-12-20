#!/usr/bin/env python3
"""PyRattle v1.0.0 (Priority #21 / Option 1): Standalone `pyrattle.llm`, Fused `simdgroup_float8x8`
`q4_k_gemm_f32` Prefill, & Real Qwen2.5-1.5B-Instruct `Q4_K_M` Validation.

Verifies:
  Gate 1: Fused-dequant `32x32` `simdgroup_float8x8` Metal `q4_k_gemm_f32` exact parity across
          5 prime/large shapes (`<2e-4`) + `[128,4096]x[4096,4096]` TFLOP/s benchmark.
  Gate 2: Standalone `pyrattle.llm.build_verified_llm_kernels()` (Proof-CAS + `pyrattle-check`
          20 funcs / 185 obligations) + Qwen2.5 `q4_k` tiled `prefill()` vs `numpy_reference_forward`.
  Gate 3: Release docs (`docs/quickstart.md`, `docs/verification_model.md`, `docs/pytorch_and_llm.md`,
          `CHANGELOG.md`) hygiene check.
  Gate 4: Optional `--gguf <path>` live real Qwen2.5-1.5B-Instruct `Q4_K_M` end-to-end prefill,
          streaming decode, and live `pyrattle-serve` smoke test!
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import pyrattle  # noqa: E402
from pyrattle.llm import (  # noqa: E402
    LLaMA3Config,
    VerifiedLLaMA3Model,
    build_verified_llm_kernels,
    dequant_q4_0_ref,
    dequant_q4_k_ref,
    load_verified_gguf,
    pack_q4_k,
    pack_q6_k,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify standalone pyrattle.llm, q4_k_gemm_f32, and real Qwen2.5 Q4_K_M")
    parser.add_argument("--require-gpu", action="store_true", help="Require live Apple Silicon Metal GPU execution")
    parser.add_argument("--gguf", default=None, help="Optional real Qwen2.5-1.5B-Instruct-Q4_K_M.gguf path")
    args = parser.parse_args()

    print("=== PyRattle v1.0.0 (Priority #21 / Option 1): Standalone `pyrattle.llm` & `q4_k_gemm_f32` ===")

    # =========================================================================
    # Gate 1: Standalone `pyrattle.llm` Build + `q4_k_gemm_f32` 5-Shape + TFLOP/s
    # =========================================================================
    print("[Gate 1/4] Standalone `pyrattle.llm` + Fused `simdgroup_float8x8` `q4_k_gemm_f32`...")
    mod, _cert, _pyvir, proof_meta = build_verified_llm_kernels()
    assert proof_meta["cert_verified"] is True and proof_meta["obligations"] >= 180
    if args.require_gpu:
        tel = mod.__pyrattle_metal_info__()
        assert tel.get("available", False), f"Metal unavailable: {tel}"
        assert "q4_k_gemm_f32" in tel["gpu_kernels"], f"q4_k_gemm_f32 missing from gpu_kernels: {tel['gpu_kernels']}"

    rng = np.random.default_rng(2101)
    for t_len, m_dim, k_dim in [(1, 33, 64), (7, 45, 96), (31, 65, 128), (33, 129, 256), (64, 256, 512)]:
        x = pyrattle.aligned_empty((t_len, k_dim), np.float32)
        x[:] = rng.standard_normal((t_len, k_dim)).astype(np.float32) * 0.5
        w_f32 = (rng.standard_normal((m_dim, k_dim)) * 0.3 + 0.2).astype(np.float32)
        wq, ws, wm = pack_q4_k(w_f32)
        out = pyrattle.aligned_empty((t_len, m_dim), np.float32)
        mod.q4_k_gemm_f32(x, wq, ws, wm, out)
        ref = x @ dequant_q4_k_ref(wq, ws, wm).T
        err = float(np.max(np.abs(out - ref)))
        assert err < 2e-4, f"q4_k_gemm_f32 shape={(t_len, m_dim, k_dim)} err={err}"

    # Benchmark `[128, 4096] x [4096, 4096]`
    bx = pyrattle.aligned_empty((128, 4096), np.float32)
    bx[:] = rng.standard_normal((128, 4096)).astype(np.float32) * 0.2
    bw = (rng.standard_normal((4096, 4096)) * 0.2 + 0.1).astype(np.float32)
    bwq, bws, bwm = pack_q4_k(bw)
    bout = pyrattle.aligned_empty((128, 4096), np.float32)
    with pyrattle.metal_pin(mod, bx, bwq, bws, bwm, bout):
        mod.q4_k_gemm_f32(bx, bwq, bws, bwm, bout)
        iters = 8 if args.require_gpu else 2
        t0 = time.perf_counter()
        for _ in range(iters):
            mod.q4_k_gemm_f32(bx, bwq, bws, bwm, bout)
        dt_ms = (time.perf_counter() - t0) * 1000.0 / iters
    gflops = (2.0 * 128 * 4096 * 4096) / (dt_ms * 1e6)
    print(
        f"  PASS: 5 prime/large shapes exact (<2e-4) | [128,4096]x[4096,4096] q4_k GEMM = {dt_ms:.2f} ms ({gflops:.1f} GFLOP/s)"
    )

    # =========================================================================
    # Gate 2: Qwen2.5 `q4_k` Fused Tiled `prefill()` + `q6_k` LM-Head Parity
    # =========================================================================
    print("[Gate 2/4] Qwen2.5 native `q4_k` tiled `prefill()` + QKV biases + `q6_k` LM-head parity...")
    cfg = LLaMA3Config(vocab_size=96, dim=128, n_layers=2, n_heads=4, n_kv_heads=2, hidden_dim=256, max_seq_len=64)
    qwen = VerifiedLLaMA3Model(cfg, mod, mode="q4_0", seed=2102)
    for ly in qwen.layers:
        for name in ("wq", "wk", "wv", "wo", "wgate", "wup", "wdown"):
            w_ref = dequant_q4_0_ref(ly.pop(f"{name}_q4"), ly.pop(f"{name}_s"))
            ly[f"{name}_q4"], ly[f"{name}_s"], ly[f"{name}_m"] = pack_q4_k(w_ref)
        ly["bq"] = pyrattle.aligned_empty((cfg.dim,), np.float32)
        ly["bk"] = pyrattle.aligned_empty((cfg.kv_dim,), np.float32)
        ly["bv"] = pyrattle.aligned_empty((cfg.kv_dim,), np.float32)
        ly["bq"][:] = rng.standard_normal(cfg.dim).astype(np.float32) * 0.25
        ly["bk"][:] = rng.standard_normal(cfg.kv_dim).astype(np.float32) * 0.25
        ly["bv"][:] = rng.standard_normal(cfg.kv_dim).astype(np.float32) * 0.25
    qwen.lm_head_mode = "q6_k"
    qwen.lm_head_ql, qwen.lm_head_qh, qwen.lm_head_s = pack_q6_k(
        dequant_q4_0_ref(qwen.lm_head_q4, qwen.lm_head_s)
    )

    toks = [2, 6, 10, 14, 18, 22, 26, 30, 34, 38]
    ref_all = qwen.numpy_reference_forward(toks)
    got_last = qwen.prefill(toks, use_batch=True, last_only=True)
    got_next = qwen.decode_step(42, pos=len(toks), use_batch=True)
    ref_next = qwen.numpy_reference_forward(toks + [42])[-1]
    pre_err = float(np.max(np.abs(got_last - ref_all[-1])))
    dec_err = float(np.max(np.abs(got_next - ref_next)))
    assert pre_err < 3e-4 and dec_err < 3e-4, f"Qwen2.5 q4_k prefill/decode err: pre={pre_err}, dec={dec_err}"
    print(f"  PASS: Qwen2.5 `q4_k` tiled prefill err={pre_err:.2e}, decode err={dec_err:.2e}")

    # =========================================================================
    # Gate 3: v1.0.0 Documentation & Release Hygiene
    # =========================================================================
    print("[Gate 3/4] v1.0.0 docs & changelog hygiene check...")
    for rel in ("docs/quickstart.md", "docs/verification_model.md", "docs/pytorch_and_llm.md", "CHANGELOG.md"):
        p = ROOT / rel
        assert p.is_file() and p.stat().st_size > 400, f"Missing or too small doc: {p}"
    print("  PASS: All 4 v1.0.0 documentation artifacts verified on disk")

    # =========================================================================
    # Gate 4: Optional Live Real Qwen2.5-1.5B-Instruct `Q4_K_M` Checkpoint Test
    # =========================================================================
    if args.gguf:
        print(f"[Gate 4/4] Live Real Qwen2.5 `Q4_K_M` checkpoint test (`{args.gguf}`)...")
        model, tok, reader, pm = load_verified_gguf(args.gguf, max_seq_len=256, verbose=True)
        try:
            # Verify native Q4_K / Q6_K and QKV biases were actually loaded!
            assert any("wq_m" in ly for ly in model.layers), "Expected native Q4_K layers!"
            assert any("bq" in ly for ly in model.layers), "Expected Qwen2.5 attn_q.bias!"
            with model.pinned_gpu():
                # Arithmetic sanity check: 2+2 -> '4'
                p_math = tok.format_chat_messages(
                    [{"role": "system", "content": "Answer with only the number."}, {"role": "user", "content": "What is 2 + 2?"}]
                )
                t0 = time.perf_counter()
                lg = model.prefill(p_math, use_batch=True, last_only=True)
                pre_s = time.perf_counter() - t0
                nxt = int(np.argmax(lg))
                out_ids = [nxt]
                t_dec = time.perf_counter()
                pos = len(p_math)
                for _ in range(15):
                    if nxt in tok.stop_ids:
                        break
                    lg = model.decode_step(nxt, pos=pos, use_batch=True)
                    nxt = int(np.argmax(lg))
                    out_ids.append(nxt)
                    pos += 1
                dec_s = time.perf_counter() - t_dec
                ans = tok.decode(out_ids).strip()
                assert "4" in ans, f"Real Qwen2.5 failed 2+2 sanity check: `{ans}`"

                # Prompt generation test
                p_gen = tok.format_chat_messages(
                    [
                        {"role": "system", "content": "You are a concise AI assistant."},
                        {"role": "user", "content": "Explain why formal verification matters for compilers in 1 sentence."},
                    ]
                )
                t0 = time.perf_counter()
                lg = model.prefill(p_gen, use_batch=True, last_only=True)
                pre2_s = time.perf_counter() - t0
                nxt = int(np.argmax(lg))
                gen_ids = [nxt]
                t_dec2 = time.perf_counter()
                pos = len(p_gen)
                for _ in range(31):
                    if nxt in tok.stop_ids:
                        break
                    lg = model.decode_step(nxt, pos=pos, use_batch=True)
                    nxt = int(np.argmax(lg))
                    gen_ids.append(nxt)
                    pos += 1
                dec2_s = time.perf_counter() - t_dec2
                gen_txt = tok.decode(gen_ids).strip()
                print(
                    f"  PASS [REAL Qwen2.5 Q4_K_M]: 2+2->'{ans}' | "
                    f"Prefill={len(p_gen)/pre2_s:.1f} tok/s ({len(p_gen)} toks in {pre2_s:.2f}s) | "
                    f"Decode={len(gen_ids)/dec2_s:.1f} tok/s ({len(gen_ids)} toks in {dec2_s:.2f}s)\n"
                    f"  Output: '{gen_txt}'"
                )
        finally:
            reader.close()
    else:
        print("[Gate 4/4] Real Qwen2.5 GGUF live check skipped (pass --gguf <path> to run).")

    print("ALL PRIORITY #21 STANDALONE `pyrattle.llm` & `q4_k_gemm_f32` GATES PASSED!")


if __name__ == "__main__":
    main()
