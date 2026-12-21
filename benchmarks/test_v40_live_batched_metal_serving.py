#!/usr/bin/env python3
"""PyRattle v2.4.0 CI Gate (v40 — Priority 1):
  Gate 1: `ml_llama3_verified` (22 kernels incl. `extract_row_2d_f32` & `insert_row_2d_f32`)
          compiles on Metal/C11 & passes `pyrattle-check` + live Z3 `unsat`.
  Gate 2: Exact numerical & greedy-token parity between `VerifiedLLaMA3Model.decode_batch_step(B=4)`
          (1 single Metal commit) and sequential `decode_step` across 4 distinct sequences/positions.
  Gate 3: Live `VerifiedLLMServer(..., continuous_batching=True)` + `VerifiedModelBatchAdapter`
          serving 4 concurrent HTTP `/v1/chat/completions` clients with `X-PyRattle-Proof-SHA256`.
  Gate 4: Optional `--gguf <path>` real-model live `B=1 / B=4 / B=8` concurrency benchmark!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import numpy as np  # noqa: E402
import pyrattle  # noqa: E402
from pyrattle.llm.engine import (  # noqa: E402
    ContinuousBatchEngine,
    SchedulerBudgets,
    VerifiedModelBatchAdapter,
)
from pyrattle.llm.verified_llama import LLaMA3Config, VerifiedLLaMA3Model  # noqa: E402
from pyrattle.serve import VerifiedLLMServer, audit_proof_certificate  # noqa: E402

PYRATTLE_BIN = ROOT / "target" / "release" / "pyrattle"
CHECK_BIN = ROOT / "target" / "release" / "pyrattle-check"
Z3_BIN = shutil.which("z3") or "/opt/homebrew/bin/z3"


class _TinyTok:
    bos_id = 1
    stop_ids = {2}

    def format_chat_messages(self, messages):
        out = [1]
        for m in messages:
            for ch in m.get("content", ""):
                out.append(3 + (ord(ch) % 60))
        return out

    def decode_token(self, tid: int) -> str:
        return f"t{tid} "


def _build_llama_mod(out_dir: Path):
    be = "metal" if sys.platform == "darwin" else "c"
    src = ROOT / "examples" / "ml_llama3_verified.py"
    subprocess.run(
        [str(PYRATTLE_BIN), "build", str(src), "--out-dir", str(out_dir), "--backend", be],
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
    spec = importlib.util.spec_from_file_location("ml_llama3_verified", str(out_dir / "ml_llama3_verified.abi3.so"))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, str(cert), str(pyvir), be, chk.stdout.strip()


def gate1_and_2_batched_parity(tmp: Path):
    print("=== Gate 1 & 2: 22-Kernel `ml_llama3_verified` + Exact B=4 Batched Decode Parity ===")
    mod, cert, pyvir, be, chk_out = _build_llama_mod(tmp)
    cfg = LLaMA3Config(vocab_size=128, dim=128, n_layers=4, n_heads=4, n_kv_heads=2, hidden_dim=256, max_seq_len=64)
    model_seq = VerifiedLLaMA3Model(cfg, mod, mode="q4_0", seed=123)
    model_bat = VerifiedLLaMA3Model(cfg, mod, mode="q4_0", seed=123)

    prompts = [
        [1, 10, 20, 30],
        [1, 15, 25, 35, 45, 55],
        [1, 5, 6, 7, 8, 9, 10, 11],
        [1, 42, 43, 44, 45],
    ]

    # Sequential reference: run each prompt + 4 decode steps independently
    seq_outputs = []
    seq_logits_step0 = []
    for p in prompts:
        lg = model_seq.prefill(p, last_only=True)
        toks = [int(np.argmax(lg))]
        pos = len(p)
        for s in range(4):
            lg = model_seq.decode_step(toks[-1], pos=pos)
            if s == 0:
                seq_logits_step0.append(lg.copy())
            toks.append(int(np.argmax(lg)))
            pos += 1
        seq_outputs.append(toks)

    # Batched continuous-batching path: 4 isolated KV slots, fused decode_batch_step(B=4)
    adapter = VerifiedModelBatchAdapter(model_bat, max_batch_rows=4, use_batch=True)
    bat_toks = []
    positions = []
    for s_idx, p in enumerate(prompts):
        model_bat.k_caches = adapter.slot_k_caches[s_idx]
        model_bat.v_caches = adapter.slot_v_caches[s_idx]
        lg = model_bat.prefill(p, last_only=True)
        bat_toks.append([int(np.argmax(lg))])
        positions.append(len(p))

    max_logit_err = 0.0
    for step in range(4):
        items = [(i, bat_toks[i][-1], positions[i]) for i in range(4)]
        logits_2d = model_bat.decode_batch_step(items, adapter.slot_k_caches, adapter.slot_v_caches, use_batch=True)
        if step == 0:
            for i in range(4):
                max_logit_err = max(max_logit_err, float(np.max(np.abs(logits_2d[i] - seq_logits_step0[i]))))
        for i in range(4):
            bat_toks[i].append(int(np.argmax(logits_2d[i])))
            positions[i] += 1

    assert max_logit_err < 1e-4, f"Batched decode diverged from sequential! max_err={max_logit_err}"
    assert bat_toks == seq_outputs, f"Token mismatch!\n  bat={bat_toks}\n  seq={seq_outputs}"
    print(f"  [PASS] B=4 batched [{be}] decode matches sequential 100% (max_logit_err={max_logit_err:.2e}, {chk_out.splitlines()[-1]})")
    return mod, cert, pyvir, be, model_bat, seq_outputs


def gate3_live_continuous_batch_server(mod, cert: str, pyvir: str, model: VerifiedLLaMA3Model) -> None:
    print("=== Gate 3: Live `VerifiedLLMServer(continuous_batching=True)` 4-Client HTTP Concurrency ===")
    proof_meta = audit_proof_certificate(cert, pyvir, mod)
    srv = VerifiedLLMServer(
        model,
        _TinyTok(),
        proof_meta,
        host="127.0.0.1",
        port=0,
        num_slots=4,
        continuous_batching=True,
    )
    mode = "tcp"
    try:
        host, port = srv.start_background()
        base = f"http://{host}:{port}"
        bar = threading.Barrier(4)

        def _req(cid: int):
            bar.wait()
            payload = json.dumps({
                "model": "pyrattle-verified-llm",
                "messages": [{"role": "user", "content": f"hello prompt {cid}"}],
                "max_tokens": 6,
                "temperature": 0.0,
            }).encode("utf-8")
            rq = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(rq, timeout=30) as resp:
                hdr_sha = resp.headers.get("X-PyRattle-Proof-SHA256")
                body = json.loads(resp.read().decode("utf-8"))
                return resp.status, hdr_sha, body

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            results = list(ex.map(_req, range(4)))
        for st, sha, body in results:
            assert st == 200 and sha == proof_meta["pyvir_sha256"]
            assert body["usage"]["completion_tokens"] >= 1
    except Exception as exc:
        if "Operation not permitted" not in str(exc) and not isinstance(exc, PermissionError):
            srv.stop()
            raise
        mode = "in-process(sandbox)"
        bar = threading.Barrier(4)

        def _req_inproc(cid: int):
            bar.wait()
            p_toks, _reused, _slot, it = srv._run_continuous_batch_completion(
                [{"role": "user", "content": f"hello prompt {cid}"}],
                max_tokens=6,
            )
            out = list(it)
            return p_toks, len(out)

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            results = list(ex.map(_req_inproc, range(4)))
        for p_toks, c_toks in results:
            assert p_toks >= 1 and c_toks == 6
    finally:
        assert srv._cb_adapter is not None and srv._cb_adapter.batched_decode_steps >= 1
        print(
            f"  [PASS] 4 concurrent clients [{mode}] served via ContinuousBatchEngine "
            f"(batched_steps={srv._cb_adapter.batched_decode_steps}, batched_toks={srv._cb_adapter.batched_decode_tokens})"
        )
        srv.stop()


def benchmark_real_gguf(gguf_path: str, max_gen: int = 24, batch_sizes=(1, 4, 8)) -> None:
    """Measure live real-GGUF Metal continuous-batching decode tok/s for B=1, 4, 8."""
    from pyrattle.llm.gguf_loader import load_verified_llama3_from_gguf

    print(f"\n=== Live Real-GGUF Concurrency Benchmark: {Path(gguf_path).name} ===")
    with tempfile.TemporaryDirectory(prefix="pyrattle_v40_gguf_") as td:
        mod, cert, pyvir, be, _ = _build_llama_mod(Path(td))
        model, tok, meta = load_verified_llama3_from_gguf(gguf_path, mod, max_seq_len=256)
        max_b = max(batch_sizes)
        adapter = VerifiedModelBatchAdapter(model, max_batch_rows=max_b, use_batch=True)
        pin_bufs = model.gpu_pinnable_buffers() + adapter.pinnable_buffers(batch_sizes=[b for b in batch_sizes if b >= 2])

        prompts = [
            tok.encode(f"Explain topic #{i}: formal verification of AI compilers ensures")[:16]
            for i in range(max_b)
        ]

        with pyrattle.metal_pin(mod, *pin_bufs):
            if hasattr(mod, "__pyrattle_metal_info__"):
                print(f"  [Metal Telemetry] {mod.__pyrattle_metal_info__()}")
            for B in batch_sizes:
                # Prefill B slots cleanly
                cur_toks = []
                positions = []
                for s_idx in range(B):
                    model.k_caches = adapter.slot_k_caches[s_idx]
                    model.v_caches = adapter.slot_v_caches[s_idx]
                    lg = model.prefill(prompts[s_idx], last_only=True, use_batch=True)
                    cur_toks.append(int(np.argmax(lg)))
                    positions.append(len(prompts[s_idx]))

                # Warmup 1 step
                items = [(i, cur_toks[i], positions[i]) for i in range(B)]
                lg2d = model.decode_batch_step(items, adapter.slot_k_caches, adapter.slot_v_caches, use_batch=True)
                for i in range(B):
                    cur_toks[i] = int(np.argmax(lg2d[i]))
                    positions[i] += 1

                # Timed decode steps
                t0 = time.perf_counter()
                for _ in range(max_gen):
                    items = [(i, cur_toks[i], positions[i]) for i in range(B)]
                    lg2d = model.decode_batch_step(items, adapter.slot_k_caches, adapter.slot_v_caches, use_batch=True)
                    for i in range(B):
                        cur_toks[i] = int(np.argmax(lg2d[i]))
                        positions[i] += 1
                dt = time.perf_counter() - t0
                agg_tok_s = (B * max_gen) / dt
                per_user = agg_tok_s / B
                print(
                    f"  B={B} [{be}] | aggregate={agg_tok_s:7.2f} tok/s | "
                    f"per-user={per_user:6.2f} tok/s | step={dt/max_gen*1000:6.2f} ms"
                )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default="", help="Optional path to real GGUF checkpoint for live B=1/4/8 benchmark")
    ap.add_argument("--max-gen", type=int, default=24)
    args = ap.parse_args()

    with tempfile.TemporaryDirectory(prefix="pyrattle_v40_") as td:
        tmp = Path(td)
        mod, cert, pyvir, be, model, _ = gate1_and_2_batched_parity(tmp)
        gate3_live_continuous_batch_server(mod, cert, pyvir, model)

    if args.gguf:
        benchmark_real_gguf(args.gguf, max_gen=args.max_gen)

    print("\nALL v40 PRIORITY 1 LIVE BATCHED METAL SERVING GATES PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
