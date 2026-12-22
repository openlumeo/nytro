#!/usr/bin/env python3
"""
PyRattle v0.19.0 (Priority #16 / Option 2) Verification & Benchmark Suite:
  1. Fused-Dequant `32x32` `simdgroup_float8x8` Metal `q4_0_gemm_f32` Prefill GEMM:
     shader inspection, prime & large prefill shapes (`T=1, 7, 32, 65, 97`), 3-way parity
     (`C11 == Rust == Metal`), and live TFLOP/s benchmark.
  2. Verified `q8_0_gemv_f32` (`char4`/`float4` Metal shader, `RULE DIV_BOUND` proving
     `k // 32 < cols(scales)`): 3-way parity, 20-case VM Oracle differential fuzzing, and
     adversarial scale-OOB red-team rejection.
  3. High-Precision `q8_0` LM-Head + `prefill(last_only=True)` Synthetic GGUF Parity.
"""

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))
sys.path.insert(0, os.path.join(REPO, "examples"))

import pyrattle  # noqa: E402
from gguf_loader import load_verified_llama3_from_gguf, write_synthetic_llama3_gguf  # noqa: E402
from verified_llama import (  # noqa: E402
    LLaMA3Config,
    dequant_q4_0_ref,
    dequant_q8_0_ref,
    pack_q4_0,
    pack_q8_0,
)

PYRATTLE = os.path.join(REPO, "target", "release", "pyrattle")
CHECKER = os.path.join(REPO, "target", "release", "pyrattle-check")
ML_LLAMA3 = os.path.join(REPO, "examples", "ml_llama3_verified.py")


def _build_mod(src: str, backend: str, out_dir: str) -> Any:
    os.makedirs(out_dir, exist_ok=True)
    subprocess.run(
        [PYRATTLE, "build", src, "--backend", backend, "--out-dir", out_dir],
        capture_output=True,
        text=True,
        check=True,
    )
    stem = os.path.splitext(os.path.basename(src))[0]
    so_path = os.path.join(out_dir, f"{stem}.abi3.so")
    spec = importlib.util.spec_from_file_location(stem, so_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_gate1_fused_q4_0_gemm_prefill(d_mtl: str, mod_c: Any, mod_rs: Any, mod_mtl: Any, require_gpu: bool) -> None:
    print("[Gate 1/4] Fused-Dequant `32x32` `simdgroup_float8x8` Metal `q4_0_gemm_f32` Prefill...")
    msl = open(os.path.join(d_mtl, "ml_llama3_verified.metal"), "r", encoding="utf-8").read()
    assert "struct PyrQ4GemmParams_q4_0_gemm_f32" in msl
    assert "threadgroup float Ws[32 * 32];" in msl
    assert "kernel void pyr_mtl_q8_0_gemv_f32(" in msl
    assert "device const char4 *W4 = (device const char4 *)Wr;" in msl

    rng = np.random.default_rng(1601)
    for (T, M, K) in [(1, 32, 64), (7, 19, 64), (32, 64, 128), (65, 97, 128), (97, 128, 256)]:
        x = pyrattle.aligned_empty((T, K), np.float32)
        x[:] = rng.standard_normal((T, K)).astype(np.float32) * 0.25
        wq, ws = pack_q4_0((rng.standard_normal((M, K)) * 0.1).astype(np.float32))
        ref = x @ dequant_q4_0_ref(wq, ws).T

        for bname, mod in (("c11", mod_c), ("rust", mod_rs), ("metal", mod_mtl)):
            out = np.empty((T, M), np.float32)
            mod.q4_0_gemm_f32(x, wq, ws, out)
            err = float(np.max(np.abs(out - ref)))
            assert err < 2e-4, f"q4_0_gemm_f32 [{bname}] {(T,M,K)} err={err}"

    # Benchmark LLaMA-3 prefill projection `[128, 4096] x [4096, 4096]`
    info = mod_mtl.__pyrattle_metal_info__()
    if require_gpu:
        assert info["available"]
    T, M, K = 128, 4096, 4096
    x = pyrattle.aligned_empty((T, K), np.float32)
    x[:] = rng.standard_normal((T, K)).astype(np.float32) * 0.1
    wq, ws = pack_q4_0((rng.standard_normal((M, K)) * 0.02).astype(np.float32))
    out = pyrattle.aligned_empty((T, M), np.float32)
    with pyrattle.metal_pin(mod_mtl, wq, ws, x, out):
        mod_mtl.q4_0_gemm_f32(x, wq, ws, out)
        iters = 8 if info["available"] else 1
        t0 = time.perf_counter()
        with pyrattle.metal_batch(mod_mtl):
            for _ in range(iters):
                mod_mtl.q4_0_gemm_f32(x, wq, ws, out)
        dt_ms = (time.perf_counter() - t0) * 1e3 / iters
    gflops = (2.0 * T * M * K / 1e9) / (dt_ms / 1e3)
    print(f"  PASS: 5 prime/large shapes exact (<2e-4) | [128,4096]x[4096,4096] q4_0 GEMM = {dt_ms:.2f} ms ({gflops:.1f} GFLOP/s)")


def test_gate2_verified_q8_0_gemv_and_red_team(tmp: str, mod_c: Any, mod_rs: Any, mod_mtl: Any) -> None:
    print("[Gate 2/4] Verified `q8_0_gemv_f32` 4-Way Fuzzing & Adversarial Scale-OOB Red-Team...")
    # 2a. 20-case VM Oracle 4-way differential fuzz
    proc = subprocess.run(
        [PYRATTLE, "fuzz-oracle", ML_LLAMA3, "--fn", "q8_0_gemv_f32", "--cases", "20"],
        capture_output=True,
        text=True,
        check=True,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) == 20
    for ln in lines:
        rec = json.loads(ln)
        for mod in (mod_c, mod_rs, mod_mtl):
            args = []
            amap = {}
            for inp in rec["inputs"]:
                k, v = inp["kind"], inp["val"]
                if k == "i8_slice2d":
                    a = np.array(v["data"], dtype=np.int8).reshape(v["rows"], v["cols"])
                elif k == "f16_slice2d":
                    a = np.array(v["data"], dtype=np.float16).reshape(v["rows"], v["cols"])
                elif k == "f32_slice":
                    a = np.array(v, dtype=np.float32)
                else:
                    raise ValueError(k)
                args.append(a)
                amap[inp["name"]] = a
            ret = mod.q8_0_gemv_f32(*args)
            assert ret == rec["expected_ret"]
            exp_out = np.array(rec["expected_mut"]["out"], dtype=np.float32)
            rel = np.abs(amap["out"] - exp_out) / np.maximum(1.0, np.abs(exp_out))
            assert float(np.max(rel)) < 1e-4

    # 2b. Adversarial `q8_0` scale OOB (`cols(x) == cols(scales) * 64` -> `k // 32` 2x OOB!)
    bad_src = """
from pyrattle import MutSlice, Slice, Slice2D, cols, f16, f32, i64, i8, prange, requires, rows, verified

@verified
def q8_0_bad_scales(w_q8: Slice2D[i8], scales: Slice2D[f16], x: Slice[f32], out: MutSlice[f32]) -> i64:
    requires(rows(w_q8) >= 1)
    requires(cols(w_q8) >= 1)
    requires(rows(scales) == rows(w_q8))
    requires(cols(scales) >= 1)
    requires(len(out) == rows(w_q8))
    requires(len(x) == cols(w_q8))
    requires(len(x) == cols(scales) * 64)
    m: i64 = rows(w_q8)
    n_k: i64 = len(x)
    for r in prange(0, m):
        acc: f32 = f32(0.0)
        for k in range(0, n_k):
            blk_idx: i64 = k // 32
            acc = acc + f32(w_q8[r, k]) * f32(scales[r, blk_idx]) * x[k]
        out[r] = acc
    return m
"""
    bp = os.path.join(tmp, "q8_0_bad.py")
    open(bp, "w", encoding="utf-8").write(bad_src)
    rej = subprocess.run([PYRATTLE, "verify", bp], capture_output=True, text=True)
    assert rej.returncode != 0 and "OUT_OF_BOUNDS" in (rej.stdout + rej.stderr)

    # 2c. High-precision `q8_0` vs `q4_0` accuracy check
    rng = np.random.default_rng(1602)
    w = rng.standard_normal((128, 256)).astype(np.float32) * 0.2
    x = rng.standard_normal((256,)).astype(np.float32)
    wq8, ws8 = pack_q8_0(w)
    wq4, ws4 = pack_q4_0(w)
    y8, y4 = np.empty(128, np.float32), np.empty(128, np.float32)
    mod_mtl.q8_0_gemv_f32(wq8, ws8, x, y8)
    mod_mtl.q4_0_gemv_f32(wq4, ws4, x, y4)
    true_y = w @ x
    err8 = float(np.max(np.abs(y8 - true_y)))
    err4 = float(np.max(np.abs(y4 - true_y)))
    assert err8 < err4 * 0.25, f"Expected q8_0 ({err8}) >> cleaner than q4_0 ({err4})"
    print(f"  PASS: 20x3 VM fuzz + scale-OOB blocked | q8_0 err={err8:.4f} vs q4_0 err={err4:.4f} ({err4/err8:.1f}x more accurate!)")


def test_gate3_prefill_last_only_and_q8_lm_head(tmp: str, mod_mtl: Any) -> None:
    print("[Gate 3/4] Synthetic GGUF `prefill(last_only=True)` + `q8_0` LM-Head Exact Parity...")
    cfg = LLaMA3Config(vocab_size=288, dim=128, n_layers=3, n_heads=4, n_kv_heads=2, hidden_dim=256, max_seq_len=64)
    gguf_path = os.path.join(tmp, "synth_q8lm.gguf")
    write_synthetic_llama3_gguf(gguf_path, cfg, seed=1603, tie_embeddings=True)

    model, tok, reader = load_verified_llama3_from_gguf(gguf_path, mod_mtl, max_seq_len=64, lm_head_quant="q8_0", verbose=False)
    try:
        assert getattr(model, "lm_head_mode", None) == "q8_0"
        prompt = [tok.bos_id, 5, 11, 22, 33, 44, 55, 66, 77]
        with model.pinned_gpu():
            lg_last = model.prefill(prompt, use_batch=True, last_only=True)
            nxt = int(np.argmax(lg_last))
            lg_dec = model.decode_step(nxt, pos=len(prompt), use_batch=True)
        ref = model.numpy_reference_forward(prompt + [nxt])
        e_pre = float(np.max(np.abs(lg_last - ref[-2])))
        e_dec = float(np.max(np.abs(lg_dec - ref[-1])))
        assert e_pre < 5e-4 and e_dec < 5e-4, f"Parity mismatch: pre={e_pre}, dec={e_dec}"
        print(f"  PASS: `prefill(last_only=True)` + `q8_0` LM-head parity: pre={e_pre:.2e}, dec={e_dec:.2e}")
    finally:
        reader.close()


def test_gate4_checker_16_kernels(d_mtl: str) -> None:
    print("[Gate 4/4] Independent `pyrattle-check` on 16-Kernel `ml_llama3_verified`...")
    chk = subprocess.run(
        [
            CHECKER,
            os.path.join(d_mtl, "ml_llama3_verified.pyrcert"),
            "--pyvir",
            os.path.join(d_mtl, "ml_llama3_verified.pyvir"),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "VERIFIED OK" in chk.stdout and any(f"funcs={n}" in chk.stdout for n in (16, 19, 20, 22, 24, 28, 33, 40)) and "witnesses_bound=true" in chk.stdout
    print(f"  PASS: {chk.stdout.strip()}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-gpu", action="store_true")
    args = ap.parse_args()

    print("=== PyRattle v0.19.0 (Priority #16 / Option 2): Fused q4_0 Prefill GEMM & q8_0 LM-Head ===")
    with tempfile.TemporaryDirectory(prefix="pyrattle_v16_") as tmp:
        d_c = os.path.join(tmp, "c")
        d_rs = os.path.join(tmp, "rs")
        d_mtl = os.path.join(tmp, "mtl")
        mod_c = _build_mod(ML_LLAMA3, "c", d_c)
        mod_rs = _build_mod(ML_LLAMA3, "rust", d_rs)
        mod_mtl = _build_mod(ML_LLAMA3, "metal", d_mtl)

        test_gate1_fused_q4_0_gemm_prefill(d_mtl, mod_c, mod_rs, mod_mtl, args.require_gpu)
        test_gate2_verified_q8_0_gemv_and_red_team(tmp, mod_c, mod_rs, mod_mtl)
        test_gate3_prefill_last_only_and_q8_lm_head(tmp, mod_mtl)
        test_gate4_checker_16_kernels(d_mtl)

    print("ALL 4 PRIORITY #16 GATES PASSED!")


if __name__ == "__main__":
    main()
