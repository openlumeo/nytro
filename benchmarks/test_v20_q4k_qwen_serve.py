#!/usr/bin/env python3
"""PyRattle v0.20.0 (Priority #20 / Option 2): Verified `Q4_K`/`Q6_K`, Qwen2.5 Biases,
Verified Sampling, Multi-Turn KV-Cache Prefix Reuse & OpenAI-Compatible `pyrattle serve`.

Verifies all 4 gates:
  Gate 1: Native verified `q4_k_gemv_f32` (asymmetric 4-bit, 5.0 bpp) & `q6_k_gemv_f32`
          (6-bit, 6.56 bpp) — 4-way VM/C11/Rust/Metal differential fuzzing, zero-loss GGML
          superblock unpack parity, accuracy vs `q4_0`, & Metal GPU bandwidth benchmark.
  Gate 2: Qwen2.5 architecture with verified Q/K/V biases (`bq`/`bk`/`bv` via `add_bias_2d_f32`
          and `vec_add_scaled_f32`) + native `q4_k` layers + `q6_k` LM-head + ChatML formatting.
  Gate 3: Verified deterministic sampling (`temperature`, `top_k`, `top_p`, `repetition_penalty`)
          & multi-turn KV-cache prefix reuse (`prefill_with_prefix_cache` exact logit parity).
  Gate 4: Live OpenAI-compatible `pyrattle.serve` HTTP server (`/health`, `/v1/models`,
          non-streaming & SSE `stream=true` `/v1/chat/completions`, `X-PyRattle-Proof-SHA256`
          cryptographic headers, multi-turn prefix caching, and No-Proof-No-Serve rejection).
"""

from __future__ import annotations

import argparse
import importlib.machinery
import importlib.util
import io
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "examples"))

import pyrattle  # noqa: E402
from gguf_loader import (  # noqa: E402
    GGML_TYPE_Q4_K,
    GGML_TYPE_Q6_K,
    GGUFTokenizer,
    convert_tensor_to_pyrattle_q4_k,
    convert_tensor_to_pyrattle_q6_k,
    dequant_ggml_rows,
)
from pyrattle.serve import VerifiedLLMServer, audit_proof_certificate  # noqa: E402
from verified_llama import (  # noqa: E402
    LLaMA3Config,
    VerifiedLLaMA3Model,
    dequant_q4_0_ref,
    dequant_q4_k_ref,
    dequant_q6_k_ref,
    pack_q4_0,
    pack_q4_k,
    pack_q6_k,
    sample_next_token,
)


def _build_mod(src_py: Path, out_dir: str, backend: str) -> Any:
    cli = pyrattle._bin_path("pyrattle")
    rt = pyrattle._runtime_lib_path()
    os.makedirs(out_dir, exist_ok=True)
    proc = subprocess.run(
        [cli, "build", str(src_py), "--out-dir", out_dir, "--backend", backend, "--runtime-lib", rt],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"build ({backend}) failed:\n{proc.stdout}\n{proc.stderr}"
    so_path = os.path.join(out_dir, "ml_llama3_verified.abi3.so")
    loader = importlib.machinery.ExtensionFileLoader("ml_llama3_verified", so_path)
    spec = importlib.util.spec_from_loader("ml_llama3_verified", loader)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def _parse_vm_arg(item: Dict[str, Any]) -> Any:
    k = item["kind"]
    v = item["val"]
    if k == "u8_slice2d":
        return np.array(v["data"], dtype=np.uint8).reshape(v["rows"], v["cols"])
    if k == "f16_slice2d":
        return np.array(v["data"], dtype=np.float16).reshape(v["rows"], v["cols"])
    if k == "f32_slice":
        return np.array(v, dtype=np.float32)
    raise ValueError(f"Unexpected VM input kind: {k}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Q4_K/Q6_K, Qwen2.5, sampling, prefix cache, and pyrattle serve")
    parser.add_argument("--require-gpu", action="store_true", help="Require live Apple Silicon Metal GPU execution")
    parser.add_argument("--require-http", action="store_true", help="Require live TCP localhost HTTP socket")
    args = parser.parse_args()

    cli = pyrattle._bin_path("pyrattle")
    src_py = ROOT / "examples" / "ml_llama3_verified.py"
    is_apple_arm = platform.system() == "Darwin" and platform.machine() == "arm64"
    live_backend = "metal" if is_apple_arm else "c"

    print(f"=== PyRattle v0.20.0 (Priority #20 / Option 2): Q4_K/Q6_K, Qwen2.5 & `pyrattle serve` ({live_backend}) ===")

    with tempfile.TemporaryDirectory(prefix="pyrattle_v20_q4k_serve_") as tmp:
        c_dir = os.path.join(tmp, "c11")
        rs_dir = os.path.join(tmp, "rust")
        mtl_dir = os.path.join(tmp, "metal")
        mod_c = _build_mod(src_py, c_dir, "c")
        mod_rs = _build_mod(src_py, rs_dir, "rust")
        mod_live = _build_mod(src_py, mtl_dir, live_backend) if live_backend == "metal" else mod_c
        live_dir = mtl_dir if live_backend == "metal" else c_dir

        if args.require_gpu:
            tel = mod_live.__pyrattle_metal_info__()
            assert tel.get("available", False), f"Metal GPU unavailable: {tel}"
            assert "q4_k_gemv_f32" in tel["gpu_kernels"] and "q6_k_gemv_f32" in tel["gpu_kernels"]

        # =====================================================================
        # Gate 1: Verified `q4_k_gemv_f32` & `q6_k_gemv_f32` 4-Way Fuzz + GGML
        # =====================================================================
        print("[Gate 1/4] Verified `q4_k_gemv_f32` & `q6_k_gemv_f32` 4-way fuzz, GGML unpack & Metal BW...")
        for fn_name in ("q4_k_gemv_f32", "q6_k_gemv_f32"):
            fuzz = subprocess.run(
                [cli, "fuzz-oracle", str(src_py), "--fn", fn_name, "--cases", "12"],
                capture_output=True,
                text=True,
                check=True,
            )
            lines = [ln for ln in fuzz.stdout.splitlines() if ln.strip()]
            assert len(lines) == 12
            for ln in lines:
                vec = json.loads(ln)
                base_args = [_parse_vm_arg(a) for a in vec["inputs"]]
                expected_out = np.array(vec["expected_mut"]["out"], dtype=np.float32)
                for m_be in (mod_c, mod_rs, mod_live):
                    call_args = [a.copy() if isinstance(a, np.ndarray) else a for a in base_args]
                    getattr(m_be, fn_name)(*call_args)
                    rel = np.abs(call_args[-1] - expected_out) / np.maximum(1.0, np.abs(expected_out))
                    err = float(np.max(rel))
                    assert err < 2e-3, f"{fn_name} 4-way mismatch rel_err={err}"

        # Zero-loss GGML Q4_K & Q6_K synthetic superblock unpack check (`M=8, K=512`)
        rng = np.random.default_rng(2001)
        m_t, k_t = 8, 512
        # Build synthetic valid GGML Q4_K raw bytes (`144 B` per 256 elems)
        raw_q4k = rng.integers(0, 256, size=(m_t, k_t // 256, 144), dtype=np.uint8)
        raw_q4k[:, :, 0:2] = np.array([0.05], dtype=np.float16).view(np.uint8)
        raw_q4k[:, :, 2:4] = np.array([0.02], dtype=np.float16).view(np.uint8)
        raw_q4k_flat = raw_q4k.reshape(-1)
        ref_q4k = dequant_ggml_rows(raw_q4k_flat, GGML_TYPE_Q4_K, m_t, k_t)
        wq4k, ws4k, wm4k = convert_tensor_to_pyrattle_q4_k(raw_q4k_flat, GGML_TYPE_Q4_K, m_t, k_t)
        x_t = rng.standard_normal(k_t).astype(np.float32)
        out_q4k = pyrattle.aligned_empty((m_t,), np.float32)
        mod_live.q4_k_gemv_f32(wq4k, ws4k, wm4k, x_t, out_q4k)
        ref_dot_q4k = ref_q4k @ x_t
        err_ggml_q4k = float(np.max(np.abs(out_q4k - ref_dot_q4k) / np.maximum(1.0, np.abs(ref_dot_q4k))))
        assert err_ggml_q4k < 2e-3, f"GGML Q4_K zero-loss unpack rel_err={err_ggml_q4k}"
        ref_k_q4k = dequant_q4_k_ref(wq4k, ws4k, wm4k) @ x_t
        assert float(np.max(np.abs(out_q4k - ref_k_q4k) / np.maximum(1.0, np.abs(ref_k_q4k)))) < 1e-4

        # Build synthetic valid GGML Q6_K raw bytes (`210 B` per 256 elems)
        raw_q6k = rng.integers(0, 256, size=(m_t, k_t // 256, 210), dtype=np.uint8)
        raw_q6k[:, :, 192:208] = rng.integers(-16, 16, size=(m_t, k_t // 256, 16), dtype=np.int8).view(np.uint8)
        raw_q6k[:, :, 208:210] = np.array([0.03], dtype=np.float16).view(np.uint8)
        raw_q6k_flat = raw_q6k.reshape(-1)
        ref_q6k = dequant_ggml_rows(raw_q6k_flat, GGML_TYPE_Q6_K, m_t, k_t)
        wql, wqh, ws6k = convert_tensor_to_pyrattle_q6_k(raw_q6k_flat, GGML_TYPE_Q6_K, m_t, k_t)
        out_q6k = pyrattle.aligned_empty((m_t,), np.float32)
        mod_live.q6_k_gemv_f32(wql, wqh, ws6k, x_t, out_q6k)
        ref_dot_q6k = ref_q6k @ x_t
        err_ggml_q6k = float(np.max(np.abs(out_q6k - ref_dot_q6k) / np.maximum(1.0, np.abs(ref_dot_q6k))))
        assert err_ggml_q6k < 2e-3, f"GGML Q6_K zero-loss unpack rel_err={err_ggml_q6k}"
        ref_k_q6k = dequant_q6_k_ref(wql, wqh, ws6k) @ x_t
        assert float(np.max(np.abs(out_q6k - ref_k_q6k) / np.maximum(1.0, np.abs(ref_k_q6k)))) < 1e-4

        # Accuracy comparison on asymmetric shifted weights `[128, 256]`: q6_k << q4_k < q4_0!
        w_asym = (rng.standard_normal((128, 256)) * 0.5 + 1.25).astype(np.float32)
        x_a = rng.standard_normal(256).astype(np.float32)
        ref_a = w_asym @ x_a
        e_q40 = float(np.max(np.abs(dequant_q4_0_ref(*pack_q4_0(w_asym)) @ x_a - ref_a)))
        e_q4k = float(np.max(np.abs(dequant_q4_k_ref(*pack_q4_k(w_asym)) @ x_a - ref_a)))
        e_q6k = float(np.max(np.abs(dequant_q6_k_ref(*pack_q6_k(w_asym)) @ x_a - ref_a)))
        assert e_q4k < e_q40 and e_q6k < e_q4k, f"Expected q6_k < q4_k < q4_0, got {e_q6k:.4f}, {e_q4k:.4f}, {e_q40:.4f}"

        # Benchmark `[4096, 4096]` q4_k and q6_k on live backend
        bw_raw = rng.standard_normal((4096, 4096)).astype(np.float32)
        bx = pyrattle.aligned_empty((4096,), np.float32)
        bx[:] = rng.standard_normal(4096).astype(np.float32)
        by = pyrattle.aligned_empty((4096,), np.float32)
        b_q4k = pack_q4_k(bw_raw)
        b_q6k = pack_q6_k(bw_raw)
        with pyrattle.metal_pin(mod_live, *b_q4k, *b_q6k, bx, by):
            for _ in range(3):
                mod_live.q4_k_gemv_f32(*b_q4k, bx, by)
                mod_live.q6_k_gemv_f32(*b_q6k, bx, by)
            t0 = time.perf_counter()
            for _ in range(15):
                mod_live.q4_k_gemv_f32(*b_q4k, bx, by)
            dt_q4k = (time.perf_counter() - t0) * 1000.0 / 15.0
            t0 = time.perf_counter()
            for _ in range(15):
                mod_live.q6_k_gemv_f32(*b_q6k, bx, by)
            dt_q6k = (time.perf_counter() - t0) * 1000.0 / 15.0
        bw_q4k = sum(a.nbytes for a in b_q4k) / (dt_q4k * 1e6)
        bw_q6k = sum(a.nbytes for a in b_q6k) / (dt_q6k * 1e6)
        print(
            f"  PASS: 24x3 VM fuzz + GGML zero-loss (q4k={err_ggml_q4k:.2e}, q6k={err_ggml_q6k:.2e}) | "
            f"asym err: q4_0={e_q40:.3f} > q4_k={e_q4k:.3f} > q6_k={e_q6k:.3f} | "
            f"[4096x4096]: q4_k={dt_q4k:.2f}ms ({bw_q4k:.1f} GB/s), q6_k={dt_q6k:.2f}ms ({bw_q6k:.1f} GB/s)"
        )

        # =====================================================================
        # Gate 2: Qwen2.5 Biases + `q4_k` Layers + `q6_k` LM-Head + ChatML
        # =====================================================================
        print("[Gate 2/4] Qwen2.5 Q/K/V biases + `q4_k` layers + `q6_k` LM-head + ChatML parity...")
        cfg = LLaMA3Config(vocab_size=96, dim=128, n_layers=2, n_heads=4, n_kv_heads=2, hidden_dim=256, max_seq_len=64)
        qwen = VerifiedLLaMA3Model(cfg, mod_live, mode="q4_0", seed=2002)
        # Upgrade layers to native `q4_k` + Qwen2.5 Q/K/V biases & LM-head to `q6_k`!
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
        w_lm_ref = dequant_q4_0_ref(qwen.lm_head_q4, qwen.lm_head_s)
        qwen.lm_head_mode = "q6_k"
        qwen.lm_head_ql, qwen.lm_head_qh, qwen.lm_head_s = pack_q6_k(w_lm_ref)

        toks = [1, 7, 14, 21, 28, 35, 42, 49]
        ref_logits = qwen.numpy_reference_forward(toks)
        got_last = qwen.prefill_streaming(toks, use_batch=True)
        qwen_err = float(np.max(np.abs(got_last - ref_logits[-1])))
        assert qwen_err < 3e-4, f"Qwen2.5 q4_k+q6_k+bias parity err={qwen_err}"

        # Also test Qwen2.5 biases inside `prefill()` 2D path (`add_bias_2d_f32`) on a `q4_0`+bias model!
        qwen_b = VerifiedLLaMA3Model(cfg, mod_live, mode="q4_0", seed=2003)
        for ly in qwen_b.layers:
            ly["bq"] = pyrattle.aligned_empty((cfg.dim,), np.float32)
            ly["bk"] = pyrattle.aligned_empty((cfg.kv_dim,), np.float32)
            ly["bv"] = pyrattle.aligned_empty((cfg.kv_dim,), np.float32)
            ly["bq"][:] = rng.standard_normal(cfg.dim).astype(np.float32) * 0.3
            ly["bk"][:] = rng.standard_normal(cfg.kv_dim).astype(np.float32) * 0.3
            ly["bv"][:] = rng.standard_normal(cfg.kv_dim).astype(np.float32) * 0.3
        ref_b = qwen_b.numpy_reference_forward(toks)
        pre_b = qwen_b.prefill(toks, use_batch=True)
        bias2d_err = float(np.max(np.abs(pre_b - ref_b)))
        assert bias2d_err < 3e-4, f"Qwen2.5 2D prefill bias parity err={bias2d_err}"

        # ChatML tokenizer formatting check
        vocab_toks = [chr(32 + i) if i < 90 else "" for i in range(96)]
        vocab_toks[90] = "<|im_start|>"
        vocab_toks[91] = "<|im_end|>"
        vocab_toks[92] = "<|endoftext|>"
        tok = GGUFTokenizer(
            {
                "tokenizer.ggml.tokens": vocab_toks,
                "tokenizer.ggml.bos_token_id": 92,
                "tokenizer.ggml.eos_token_id": 92,
            }
        )
        chat_ids = tok.format_chat_messages([{"role": "user", "content": "hi"}])
        assert 90 in chat_ids and 91 in chat_ids and 91 in tok.stop_ids
        print(
            f"  PASS: Qwen2.5 `q4_k`+`q6_k`+bias streaming err={qwen_err:.2e}, "
            f"2D prefill `add_bias_2d_f32` err={bias2d_err:.2e}, ChatML tokens={len(chat_ids)}"
        )

        # =====================================================================
        # Gate 3: Verified Sampling & Multi-Turn KV-Cache Prefix Reuse
        # =====================================================================
        print("[Gate 3/4] Verified deterministic sampling & multi-turn KV-cache prefix reuse...")
        lg_s = np.array([-2.0, 0.5, 4.0, 3.8, 1.0, -1.0], dtype=np.float32)
        assert sample_next_token(lg_s, temperature=0.0) == 2
        assert sample_next_token(lg_s, temperature=0.0, repetition_penalty=2.0, seen_tokens=[2]) == 3
        s1 = [sample_next_token(lg_s, temperature=0.8, top_k=3, top_p=0.9, rng=np.random.default_rng(77)) for _ in range(5)]
        s2 = [sample_next_token(lg_s, temperature=0.8, top_k=3, top_p=0.9, rng=np.random.default_rng(77)) for _ in range(5)]
        assert s1 == s2 and all(t in (1, 2, 3, 4) for t in s1)

        turn1 = [1, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44]
        turn2 = turn1 + [50, 54, 58, 62, 66]
        qwen_b.reset_kv_cache()
        l1, r1, c1 = qwen_b.prefill_with_prefix_cache(turn1, use_batch=True)
        assert r1 == 0 and c1 == len(turn1)
        l2_cached, r2, c2 = qwen_b.prefill_with_prefix_cache(turn2, use_batch=True)
        assert r2 == len(turn1) and c2 == 5, f"Expected reused={len(turn1)}, computed=5, got {r2}, {c2}"
        # Compare against cold full prefill of turn2!
        qwen_b.reset_kv_cache()
        l2_cold = qwen_b.prefill(turn2, use_batch=True, last_only=True)
        prefix_err = float(np.max(np.abs(l2_cached - l2_cold)))
        assert prefix_err < 3e-5, f"Prefix cache logit drift={prefix_err}"
        print(
            f"  PASS: Sampler deterministic (rep_pen/top_k/top_p) | "
            f"Turn-2 KV prefix reuse={r2}/{len(turn2)} tokens ({r2/len(turn2)*100:.0f}% skipped), max_err={prefix_err:.2e}"
        )

        # =====================================================================
        # Gate 4: Live OpenAI-Compatible `pyrattle.serve` HTTP Server + Proofs
        # =====================================================================
        print("[Gate 4/4] Live OpenAI-compatible `pyrattle.serve` (JSON + SSE + proof headers + No-Proof-No-Serve)...")
        cert_path = os.path.join(live_dir, "ml_llama3_verified.pyrcert")
        pyvir_path = os.path.join(live_dir, "ml_llama3_verified.pyvir")
        proof_meta = audit_proof_certificate(cert_path, pyvir_path, mod_live)
        assert proof_meta["cert_verified"] is True and proof_meta["obligations"] >= 170

        # No-Proof-No-Serve: forged certificate MUST be rejected!
        forged = os.path.join(tmp, "forged_serve.pyrcert")
        open(forged, "w", encoding="utf-8").write(
            open(cert_path, "r", encoding="utf-8").read().replace("RULE ", "RULE FORGED_", 1)
        )
        rejected_serve = False
        try:
            audit_proof_certificate(forged, pyvir_path, mod_live)
        except ValueError:
            rejected_serve = True
        assert rejected_serve, "No-Proof-No-Serve failed to reject forged certificate!"

        os.environ["PYRATTLE_SERVE_QUIET"] = "1"
        qwen_b.reset_kv_cache()
        srv = VerifiedLLMServer(
            qwen_b,
            tok,
            proof_meta,
            model_id="qwen2.5-verified-test",
            host="127.0.0.1",
            port=0,
            use_batch=True,
        )

        def _inproc_http(method: str, path: str, body_bytes: bytes = b"") -> Any:
            """Run the exact `BaseHTTPRequestHandler` in-process when sandbox blocks TCP connect."""
            raw_req = (
                f"{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                f"Content-Type: application/json\r\nContent-Length: {len(body_bytes)}\r\n\r\n"
            ).encode("utf-8") + body_bytes
            rbuf, wbuf = io.BytesIO(raw_req), io.BytesIO()
            h_cls = srv._make_handler()

            class _InProc(h_cls):  # type: ignore[valid-type, misc]
                def __init__(self) -> None:
                    self.rfile = rbuf
                    self.wfile = wbuf
                    self.client_address = ("127.0.0.1", 0)
                    self.server = None
                    self.raw_requestline = self.rfile.readline(65537)
                    self.parse_request()
                    getattr(self, f"do_{self.command}")()

            _InProc()
            raw_resp = wbuf.getvalue()
            head, _, body = raw_resp.partition(b"\r\n\r\n")
            lines = head.decode("utf-8").split("\r\n")
            status = int(lines[0].split()[1])
            hdrs = {}
            for ln in lines[1:]:
                if ":" in ln:
                    k, v = ln.split(":", 1)
                    hdrs[k.strip()] = v.strip()
            return status, hdrs, body

        def _check_endpoints(mode_fn: Any) -> Any:
            st, hd, bd = mode_fn("GET", "/health", b"")
            assert st == 200
            assert hd["X-PyRattle-Proof-SHA256"] == proof_meta["pyvir_sha256"]
            assert hd["X-PyRattle-Cert-Verified"] == "true"
            health = json.loads(bd.decode("utf-8"))
            assert health["status"] == "ok" and health["obligations"] == proof_meta["obligations"]

            st, hd, bd = mode_fn("GET", "/v1/models", b"")
            assert st == 200
            models = json.loads(bd.decode("utf-8"))
            assert models["object"] == "list" and models["data"][0]["id"] == "qwen2.5-verified-test"

            payload1 = json.dumps(
                {
                    "model": "qwen2.5-verified-test",
                    "messages": [{"role": "user", "content": "hello world"}],
                    "max_tokens": 6,
                    "temperature": 0.0,
                    "stream": False,
                }
            ).encode("utf-8")
            st, hd, bd = mode_fn("POST", "/v1/chat/completions", payload1)
            assert st == 200 and hd["X-PyRattle-Proof-SHA256"] == proof_meta["pyvir_sha256"]
            body1 = json.loads(bd.decode("utf-8"))
            assert body1["object"] == "chat.completion" and body1["usage"]["completion_tokens"] >= 1
            assert body1["pyrattle_proof"]["pyvir_sha256"] == proof_meta["pyvir_sha256"]

            payload2 = json.dumps(
                {
                    "model": "qwen2.5-verified-test",
                    "messages": [
                        {"role": "user", "content": "hello world"},
                        {"role": "user", "content": "more"},
                    ],
                    "max_tokens": 5,
                    "temperature": 0.7,
                    "top_p": 0.9,
                    "seed": 42,
                    "stream": True,
                }
            ).encode("utf-8")
            st, hd, bd = mode_fn("POST", "/v1/chat/completions", payload2)
            assert st == 200 and "text/event-stream" in hd["Content-Type"]
            assert hd["X-PyRattle-Proof-SHA256"] == proof_meta["pyvir_sha256"]
            sse_text = bd.decode("utf-8")
            data_lines = [ln[6:] for ln in sse_text.splitlines() if ln.startswith("data: ")]
            assert data_lines[-1] == "[DONE]"
            final_evt = json.loads(data_lines[-2])
            assert final_evt["usage"]["prefix_cached_tokens"] > 0
            assert final_evt["pyrattle_proof"]["cert_verified"] is True
            return len(data_lines) - 1, final_evt["usage"]["prefix_cached_tokens"]

        http_mode = "tcp"
        try:
            host, port = srv.start_background()
            base_url = f"http://{host}:{port}"

            def _tcp_http(method: str, path: str, body_bytes: bytes = b"") -> Any:
                req = urllib.request.Request(
                    f"{base_url}{path}",
                    data=body_bytes if method == "POST" else None,
                    headers={"Content-Type": "application/json"} if method == "POST" else {},
                    method=method,
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    return resp.status, dict(resp.headers.items()), resp.read()

            try:
                n_chunks, cached_n = _check_endpoints(_tcp_http)
            finally:
                srv.stop()
        except Exception as exc:
            if args.require_http or ("Operation not permitted" not in str(exc) and not isinstance(exc, PermissionError)):
                raise
            http_mode = "in-process(sandbox)"
            qwen_b.reset_kv_cache()
            n_chunks, cached_n = _check_endpoints(_inproc_http)

        print(
            f"  PASS: Live HTTP ({http_mode}) `/health`, `/v1/models`, JSON + SSE streaming ({n_chunks} events, "
            f"prefix_cached={cached_n} toks), `X-PyRattle-Proof-SHA256` verified, forged cert refused"
        )

    print("ALL 4 PRIORITY #20 Q4_K/Q6_K, QWEN2.5 & `pyrattle serve` GATES PASSED!")


if __name__ == "__main__":
    main()
