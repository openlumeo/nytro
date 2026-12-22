#!/usr/bin/env python3
"""PyRattle v2.13.0 Live Verified BPE, Paged-KV Hot Path & Signed Differential Attestation Suite (`test_v53`).

Gates:
  1. Live `GGUFTokenizer.encode()` executes formally proved `bpe_merge_step_verified` (`WHILE_TERM` + `BOUNDS`)
     and increments `runtime_guards_status()["checks"]["bpe_merge_calls"]`.
  2. Live `VerifiedPagedKVPool` writes scattered KV pages via `paged_kv_write_f32` and runs GQA
     attention decode via `paged_attention_decode_f32` matching dense NumPy f64 attention (`< 1e-5`)
     with zero page leaks after release.
  3. Signed Multi-Backend Differential-Equivalence Attestation (`pyrattle.diff_attest`):
     generates a SHA-256-bound attestation across `c`, `rust`, `metal` (macOS), and `cuda`,
     verifies it fail-closed against `.pyvir` + `.pyrcert`, and proves 1-bit tampers on either
     the attestation or `.pyvir` are rejected with `DIFF_ATTEST_TAMPERED` / `DIFF_ATTEST_PYVIR_MISMATCH`.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from pyrattle.diff_attest import generate_diff_attestation, verify_diff_attestation
from pyrattle.llm.engine import VerifiedPagedKVPool
from pyrattle.llm.gguf_loader import GGUFTokenizer
from pyrattle.llm.runtime_guards import runtime_guards_status

PYRATTLE_BIN = ROOT / "target" / "release" / "pyrattle"


def gate_1_live_verified_bpe() -> None:
    print("[Gate 1/3] Live `GGUFTokenizer` invoking verified `bpe_merge_step_verified`...")
    # Minimal GPT-2 style BPE vocab + merges so "hello" merges h+e->he, l+l->ll, he+ll->hell, hell+o->hello
    tokens = ["<|begin_of_text|>", "<|end_of_text|>", "h", "e", "l", "o", "he", "ll", "hell", "hello", "Ġ", "w", "r", "d"]
    merges = ["h e", "l l", "he ll", "hell o"]
    meta = {
        "tokenizer.ggml.tokens": tokens,
        "tokenizer.ggml.merges": merges,
        "tokenizer.ggml.bos_token_id": 0,
        "tokenizer.ggml.eos_token_id": 1,
    }
    tok = GGUFTokenizer(meta)
    c0 = runtime_guards_status()["checks"]["bpe_merge_calls"]
    ids = tok.encode("hello", add_bos=True)
    c1 = runtime_guards_status()["checks"]["bpe_merge_calls"]
    assert ids == [0, 9], f"Expected [0, 9] ('hello'), got {ids}"
    assert c1 >= c0 + 4, f"Expected >= 4 verified BPE merge passes, got {c1 - c0}"
    assert tok.decode(ids) == "hello"
    print(f"  PASS: `GGUFTokenizer.encode('hello')` -> {ids} via {c1 - c0} verified `bpe_merge_step_verified` calls")


def gate_2_live_verified_paged_kv_pool() -> None:
    print("[Gate 2/3] Live `VerifiedPagedKVPool` (`paged_kv_write_f32` + `paged_attention_decode_f32`)...")
    rng = np.random.default_rng(2027)
    H_q, H_kv, D, BS, T = 8, 2, 32, 4, 11
    kv_groups = H_q // H_kv
    scale = 1.0 / math.sqrt(D)

    pool = VerifiedPagedKVPool(num_blocks=16, block_size=BS, n_kv_heads=H_kv, head_dim=D, max_reqs=4, max_blocks_per_req=8)
    k_hist = rng.standard_normal((T, H_kv, D)).astype(np.float32) * 0.4
    v_hist = rng.standard_normal((T, H_kv, D)).astype(np.float32) * 0.4
    q_cur = rng.standard_normal((H_q, D)).astype(np.float32) * 0.4

    st0 = runtime_guards_status()["checks"]
    for t in range(T):
        pool.write_token(req_slot=1, pos=t, k_in=k_hist[t], v_in=v_hist[t])
    out_paged = pool.attention_decode(req_slot=1, seq_len=T, q=q_cur, kv_groups=kv_groups, scale=scale)
    st1 = runtime_guards_status()["checks"]
    assert st1["paged_kv_writes"] >= st0["paged_kv_writes"] + T
    assert st1["paged_attn_calls"] >= st0["paged_attn_calls"] + 1

    # Dense f64 reference GQA attention
    ref = np.zeros((H_q, D), dtype=np.float64)
    for h in range(H_q):
        kvh = h // kv_groups
        scores = np.array([float(np.dot(q_cur[h].astype(np.float64), k_hist[t, kvh].astype(np.float64))) * scale for t in range(T)])
        scores -= np.max(scores)
        w = np.exp(scores)
        w /= np.sum(w)
        for t in range(T):
            ref[h] += w[t] * v_hist[t, kvh].astype(np.float64)

    max_err = float(np.max(np.abs(out_paged.astype(np.float64) - ref)))
    assert max_err < 1e-5, f"Paged attention error too large: {max_err}"
    pool.release_req(1)
    assert pool.allocator.num_free == 16, "Page leak after release_req!"
    print(f"  PASS: Live Paged-KV ({T} writes, 3 scattered pages) matches dense f64 GQA (max_err={max_err:.2e}, 0 leaks)")


def gate_3_signed_diff_attestation(tmp: Path) -> None:
    print("[Gate 3/3] Signed multi-backend differential-equivalence attestation & tamper detection...")
    src = ROOT / "examples" / "ml_kernels.py"
    rng = np.random.default_rng(99)
    x = rng.standard_normal(128).astype(np.float64)
    w = rng.uniform(0.5, 1.5, 128).astype(np.float64)
    out = np.zeros(128, dtype=np.float64)
    attest_p = tmp / "ml_kernels.diff_attest.json"

    doc = generate_diff_attestation(
        src,
        cases_by_fn={"rmsnorm": [(x, w, out, 1e-5)]},
        backends=("c", "rust", "metal", "cuda"),
        atol=1e-6,
        out_path=attest_p,
    )
    assert doc["passed"] is True and len(doc["backends_tested"]) >= 2, f"Expected >=2 backends tested: {doc}"

    # Build canonical .pyvir + .pyrcert to verify against
    ref_dir = tmp / "ref"
    ref_dir.mkdir()
    subprocess.run([str(PYRATTLE_BIN), "build", str(src), "--backend", "c", "--out-dir", str(ref_dir)], check=True, capture_output=True, text=True)
    verified = verify_diff_attestation(attest_p, ref_dir / "ml_kernels.pyvir", ref_dir / "ml_kernels.pyrcert")
    assert verified["attestation_sha256"] == doc["attestation_sha256"]

    # Tamper 1: flip 1 field inside diff_attest.json -> MUST fail with DIFF_ATTEST_TAMPERED
    tampered = dict(doc)
    tampered["atol"] = 999.0
    tampered_p = tmp / "tampered.diff_attest.json"
    tampered_p.write_text(json.dumps(tampered), encoding="utf-8")
    try:
        verify_diff_attestation(tampered_p, ref_dir / "ml_kernels.pyvir", ref_dir / "ml_kernels.pyrcert")
        raise AssertionError("Tampered diff attestation must be rejected!")
    except ValueError as exc:
        assert "DIFF_ATTEST_TAMPERED" in str(exc)

    # Tamper 2: mutate 1 byte of .pyvir -> MUST fail with DIFF_ATTEST_PYVIR_MISMATCH
    bad_pv = tmp / "bad.pyvir"
    bad_pv.write_bytes((ref_dir / "ml_kernels.pyvir").read_bytes() + b"\n")
    try:
        verify_diff_attestation(attest_p, bad_pv, ref_dir / "ml_kernels.pyrcert")
        raise AssertionError("Mismatched .pyvir must be rejected!")
    except ValueError as exc:
        assert "DIFF_ATTEST_PYVIR_MISMATCH" in str(exc)

    print(
        f"  PASS: Signed diff attestation verified across {doc['backends_tested']} "
        f"(max_err={doc['overall_max_abs_err']:.2e}, sha={doc['attestation_sha256'][:16]}..) + 2/2 tampers blocked"
    )


def main() -> None:
    print("=== PyRattle v2.13.0 Live Verified BPE, Paged-KV & Differential Attestation Suite ===")
    gate_1_live_verified_bpe()
    gate_2_live_verified_paged_kv_pool()
    with tempfile.TemporaryDirectory(prefix="pyrattle_v53_p3_") as td:
        gate_3_signed_diff_attestation(Path(td))
    print("\nALL V2.13.0 PRIORITY #3 VERIFICATION MOAT GATES PASSED!")


if __name__ == "__main__":
    main()
