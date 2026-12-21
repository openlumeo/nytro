#!/usr/bin/env python3
"""PyRattle v2.3.0 CI Gate (v39 — Phase 3):
  Gate 1: Formally verified GGUF v2/v3 header & tensor-table parser + BPE merge loop + UTF-8 SSE
          boundary detector (`examples/verified_gguf_bpe.py`, hostile-input rejection + live Z3).
  Gate 2: Formally verified NVFP4 (E2M1) GEMV, MXFP8 (E4M3) GEMV & Fused Top-K MoE SwiGLU
          (`examples/verified_moe_nvfp4.py`, numerical parity vs f64 reference + live Z3).
  Gate 3: Formally verified Structured-Output Token Mask & `RULE BATCH_INVARIANT` 2D RMSNorm
          (`examples/verified_struct_mask_batch.py`, bit-identical batch=1 vs batch=8 + live Z3).
  Gate 4: Adversarial red-team for `RULE BATCH_INVARIANT` (compiler rejects `rows(...)` / cross-row
          leakage with `BATCH_INVARIANCE_VIOLATION`, and `pyrattle-check` TCB rejects omitted rule).
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import numpy as np  # noqa: E402

PYRATTLE_BIN = ROOT / "target" / "release" / "pyrattle"
CHECK_BIN = ROOT / "target" / "release" / "pyrattle-check"
Z3_BIN = shutil.which("z3") or "/opt/homebrew/bin/z3"


def _build_and_load(example_name: str, out_dir: Path):
    src = ROOT / "examples" / f"{example_name}.py"
    cp = subprocess.run(
        [str(PYRATTLE_BIN), "build", str(src), "--out-dir", str(out_dir), "--backend", "c"],
        capture_output=True,
        text=True,
        check=True,
    )
    cert = out_dir / f"{example_name}.pyrcert"
    pyvir = out_dir / f"{example_name}.pyvir"
    smt2 = out_dir / f"{example_name}.smt2"
    cmd = [str(CHECK_BIN), str(cert), "--pyvir", str(pyvir)]
    if os.path.exists(Z3_BIN):
        cmd += ["--smt", str(smt2), "--smt-solver", Z3_BIN, "--require-external"]
    chk = subprocess.run(cmd, capture_output=True, text=True, check=True)
    so_path = out_dir / f"{example_name}.abi3.so"
    spec = importlib.util.spec_from_file_location(example_name, str(so_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, cert.read_text(), chk.stdout.strip(), cp.stdout.strip()


# ---------------------------------------------------------------------------
# Gate 1: Verified GGUF Header/Tensor Parser + BPE Merge + UTF-8 SSE Deltas
# ---------------------------------------------------------------------------
def gate1_gguf_bpe_utf8(tmp: Path) -> None:
    print("=== Gate 1: Verified GGUF Parser, BPE Merge & UTF-8 Safe SSE Deltas ===")
    mod, _, chk_out, _ = _build_and_load("verified_gguf_bpe", tmp)

    # 1a. Valid GGUF v3 header (magic=0x46554747 'GGUF' LE, version=3, n_tensors=2, n_kv=4)
    hdr = struct.pack("<IIQQ", 0x46554747, 3, 2, 4) + b"\x00" * 40
    ver, nt, nkv = mod.parse_gguf_header_verified(np.frombuffer(hdr, dtype=np.uint8))
    assert (ver, nt, nkv) == (3, 2, 4), f"unexpected GGUF parse: {(ver, nt, nkv)}"

    # Hostile GGUF inputs: bad magic, bad version (99), truncated buffer (< 24B)
    bad_magic = struct.pack("<IIQQ", 0xDEADBEEF, 3, 2, 4)
    assert mod.parse_gguf_header_verified(np.frombuffer(bad_magic, dtype=np.uint8))[0] == -1
    bad_ver = struct.pack("<IIQQ", 0x46554747, 99, 2, 4)
    assert mod.parse_gguf_header_verified(np.frombuffer(bad_ver, dtype=np.uint8))[0] == -1
    trunc = b"GGUF\x03\x00\x00\x00"
    assert mod.parse_gguf_header_verified(np.frombuffer(trunc, dtype=np.uint8))[0] == -1

    # 1b. Tensor table bounds & overflow check (1 = valid, 0 = rejected)
    offsets = np.array([0, 4096], dtype=np.int64)
    nbytes = np.array([4096, 8192], dtype=np.int64)
    assert mod.validate_gguf_tensor_table(offsets, nbytes, 1024, 1024 + 12288) == 1
    # Out-of-file tensor rejected
    assert mod.validate_gguf_tensor_table(offsets, nbytes, 1024, 1024 + 8000) == 0
    # Negative offset rejected
    assert mod.validate_gguf_tensor_table(np.array([-32, 0], dtype=np.int64), nbytes, 1024, 65536) == 0

    # 1c. Verified in-place BPE merge loop: [1, 2, 3, 1, 2, 4] merge (1, 2) -> 99 => [99, 3, 99, 4]
    toks = np.array([1, 2, 3, 1, 2, 4], dtype=np.int32)
    new_len = mod.bpe_merge_step_verified(toks, 6, 1, 2, 99)
    assert new_len == 4 and toks[:new_len].tolist() == [99, 3, 99, 4], (new_len, toks)

    # 1d. Verified UTF-8 safe SSE boundary split (torn 4-byte emoji 🚀 = F0 9F 9A 80)
    raw_full = "Hello 🚀".encode("utf-8")
    torn = raw_full[:-2]  # ends mid-emoji (F0 9F)
    safe_n = mod.utf8_safe_sse_prefix(np.frombuffer(torn, dtype=np.uint8))
    assert torn[:safe_n].decode("utf-8") == "Hello ", f"torn split failed: safe_n={safe_n}"
    full_n = mod.utf8_safe_sse_prefix(np.frombuffer(raw_full, dtype=np.uint8))
    assert full_n == len(raw_full)

    print(f"  [PASS] GGUF v3 + hostile rejection + BPE + UTF-8 SSE verified ({chk_out.splitlines()[-1]})")


# ---------------------------------------------------------------------------
# Gate 2: Verified NVFP4 (E2M1), MXFP8 (E4M3) & Fused Top-K MoE SwiGLU
# ---------------------------------------------------------------------------
def gate2_nvfp4_mxfp8_moe(tmp: Path) -> None:
    print("=== Gate 2: Verified NVFP4, MXFP8 & Fused Top-K MoE SwiGLU ===")
    mod, _, chk_out, _ = _build_and_load("verified_moe_nvfp4", tmp)
    rng = np.random.default_rng(42)

    # 2a. NVFP4 (E2M1, group_size=16) exact reference check
    e2m1_lut = np.array(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=np.float64,
    )
    m, k = 32, 64
    w_fp4 = rng.integers(0, 256, size=(m, k // 2), dtype=np.uint8)
    scales_fp4 = rng.uniform(0.05, 0.5, size=(m, k // 16)).astype(np.float32)
    x = rng.normal(0.0, 1.0, size=(k,)).astype(np.float32)
    out_fp4 = np.zeros(m, dtype=np.float32)
    mod.nvfp4_gemv_f32(w_fp4, scales_fp4, x, out_fp4)

    ref_fp4 = np.zeros(m, dtype=np.float64)
    for r in range(m):
        for j in range(k):
            nib = (int(w_fp4[r, j // 2]) >> ((j & 1) * 4)) & 15
            ref_fp4[r] += e2m1_lut[nib] * float(scales_fp4[r, j // 16]) * float(x[j])
    err_fp4 = float(np.max(np.abs(out_fp4.astype(np.float64) - ref_fp4)))
    assert err_fp4 < 1e-4, f"NVFP4 max_err too large: {err_fp4}"

    # 2b. MXFP8 (E4M3, group_size=32) exact reference check
    e4m3_lut = np.zeros(256, dtype=np.float64)
    for code in range(256):
        s = (code >> 7) & 1
        e = (code >> 3) & 15
        mn = code & 7
        if e == 0:
            v = (mn / 8.0) * (2.0**-6)
        elif e == 15 and mn == 7:
            v = 0.0
        else:
            v = (1.0 + mn / 8.0) * (2.0 ** (e - 7))
        e4m3_lut[code] = -v if s else v
    w_e4m3 = rng.integers(0, 256, size=(m, k), dtype=np.uint8)
    scales_fp8 = rng.uniform(0.01, 0.2, size=(m, k // 32)).astype(np.float32)
    out_fp8 = np.zeros(m, dtype=np.float32)
    mod.mxfp8_gemv_f32(w_e4m3, scales_fp8, x, out_fp8)

    ref_fp8 = np.zeros(m, dtype=np.float64)
    for r in range(m):
        for j in range(k):
            ref_fp8[r] += e4m3_lut[int(w_e4m3[r, j])] * float(scales_fp8[r, j // 32]) * float(x[j])
    err_fp8 = float(np.max(np.abs(out_fp8.astype(np.float64) - ref_fp8)))
    assert err_fp8 < 1e-3, f"MXFP8 max_err too large: {err_fp8}"

    # 2c. Fused Top-K MoE Gather -> Gate+Up+SiLU -> Weighted Down-Project
    n_exp, d_model, d_ff, top_k = 8, 16, 24, 2
    xm = rng.normal(0.0, 0.5, size=(d_model,)).astype(np.float32)
    eids = np.array([2, 5], dtype=np.int32)
    ews = np.array([0.65, 0.35], dtype=np.float32)
    w_gate = rng.normal(0.0, 0.25, size=(n_exp, d_ff, d_model)).astype(np.float32)
    w_up = rng.normal(0.0, 0.25, size=(n_exp, d_ff, d_model)).astype(np.float32)
    w_down = rng.normal(0.0, 0.25, size=(n_exp, d_model, d_ff)).astype(np.float32)
    out_moe = np.zeros(d_model, dtype=np.float32)
    mod.moe_topk_fused_swiglu_f32(xm, eids, ews, w_gate, w_up, w_down, out_moe)

    ref_moe = np.zeros(d_model, dtype=np.float64)
    for eid, ew in zip(eids.tolist(), ews.tolist()):
        g = w_gate[eid].astype(np.float64) @ xm.astype(np.float64)
        u = w_up[eid].astype(np.float64) @ xm.astype(np.float64)
        act = (g / (1.0 + np.exp(-g))) * u
        ref_moe += float(ew) * (w_down[eid].astype(np.float64) @ act)
    err_moe = float(np.max(np.abs(out_moe.astype(np.float64) - ref_moe)))
    assert err_moe < 1e-5, f"Fused MoE max_err too large: {err_moe}"

    print(
        f"  [PASS] NVFP4 max_err={err_fp4:.2e}, MXFP8 max_err={err_fp8:.2e}, "
        f"Fused Top-K MoE max_err={err_moe:.2e} ({chk_out.splitlines()[-1]})"
    )


# ---------------------------------------------------------------------------
# Gate 3: Verified Structured Token Mask & Bit-Identical RULE BATCH_INVARIANT
# ---------------------------------------------------------------------------
def gate3_struct_mask_and_batch_invariant(tmp: Path) -> None:
    print("=== Gate 3: Structured-Output Token Mask & RULE BATCH_INVARIANT ===")
    mod, cert_txt, chk_out, _ = _build_and_load("verified_struct_mask_batch", tmp)
    assert "RULE BATCH_INVARIANT OUT out ROWS_INDEP 1" in cert_txt, "missing RULE BATCH_INVARIANT in cert!"

    # 3a. Structured token mask: allow only tokens {0, 5, 31, 32, 63, 100}
    n_vocab = 128
    logits = np.linspace(-2.0, 2.0, n_vocab, dtype=np.float32)
    orig = logits.copy()
    allowed_set = {0, 5, 31, 32, 63, 100}
    bitmask_u32 = np.zeros((n_vocab + 31) // 32, dtype=np.uint32)
    for t in allowed_set:
        bitmask_u32[t >> 5] |= np.uint32(1 << (t & 31))
    bitmask = bitmask_u32.view(np.int32)
    n_allowed = mod.apply_structured_token_mask_f32(logits, bitmask)
    assert n_allowed == len(allowed_set), f"expected {len(allowed_set)} allowed, got {n_allowed}"
    for t in range(n_vocab):
        if t in allowed_set:
            assert logits[t] == orig[t], f"allowed token {t} altered!"
        else:
            assert logits[t] <= -1e29, f"disallowed token {t} not masked!"

    # 3b. Bit-identical batch=1 vs batch=8 output under RULE BATCH_INVARIANT
    rng = np.random.default_rng(7)
    d = 64
    x8 = rng.normal(0.0, 1.5, size=(8, d)).astype(np.float32)
    w = rng.uniform(0.5, 1.5, size=(d,)).astype(np.float32)
    out8 = np.zeros((8, d), dtype=np.float32)
    mod.rmsnorm_batch_invariant_f32(x8, w, out8, np.float32(1e-5))

    for row_idx in range(8):
        x1 = np.ascontiguousarray(x8[row_idx : row_idx + 1, :])
        out1 = np.zeros((1, d), dtype=np.float32)
        mod.rmsnorm_batch_invariant_f32(x1, w, out1, np.float32(1e-5))
        # Exact bit-for-bit IEEE-754 identity!
        assert np.array_equal(out1[0].view(np.uint32), out8[row_idx].view(np.uint32)), (
            f"row {row_idx} diverged between batch=1 and batch=8!"
        )

    print(f"  [PASS] Token mask ({n_allowed}/{n_vocab}) & bit-exact batch=1 vs batch=8 ({chk_out.splitlines()[-1]})")


# ---------------------------------------------------------------------------
# Gate 4: Adversarial Red-Team for RULE BATCH_INVARIANT (Compiler + TCB)
# ---------------------------------------------------------------------------
def gate4_redteam_batch_invariant(tmp: Path) -> None:
    print("=== Gate 4: Red-Team BATCH_INVARIANCE_VIOLATION & TCB Omission ===")
    # 4a. Compiler must REJECT kernel that leaks `rows(x)` into per-row math
    bad_src = tmp / "bad_batch_leak.py"
    bad_src.write_text(
        """from pyrattle import Slice2D, MutSlice2D, f32, i64, rows, cols, requires, ensures, batch_invariant, verified

@verified
def leaky_norm(x: Slice2D[f32], out: MutSlice2D[f32]) -> None:
    requires(rows(x) >= 1)
    requires(cols(x) >= 1)
    requires(rows(out) == rows(x))
    requires(cols(out) == cols(x))
    ensures(batch_invariant(out))
    b: i64 = rows(x)
    d: i64 = cols(x)
    for r in range(0, b):
        for c in range(0, d):
            out[r, c] = x[r, c] / f32(b)
"""
    )
    cp = subprocess.run(
        [str(PYRATTLE_BIN), "build", str(bad_src), "--out-dir", str(tmp), "--backend", "c"],
        capture_output=True,
        text=True,
    )
    assert cp.returncode != 0 and "BATCH_INVARIANCE_VIOLATION" in (cp.stdout + cp.stderr), (
        f"expected BATCH_INVARIANCE_VIOLATION for rows(x) leak, got rc={cp.returncode}: {cp.stdout} {cp.stderr}"
    )

    # 4b. Compiler must REJECT cross-row read `x[0, c]`
    bad_cross = tmp / "bad_cross_row.py"
    bad_cross.write_text(
        """from pyrattle import Slice2D, MutSlice2D, f32, i64, rows, cols, requires, ensures, batch_invariant, verified

@verified
def cross_row_norm(x: Slice2D[f32], out: MutSlice2D[f32]) -> None:
    requires(rows(x) >= 1)
    requires(cols(x) >= 1)
    requires(rows(out) == rows(x))
    requires(cols(out) == cols(x))
    ensures(batch_invariant(out))
    b: i64 = rows(x)
    d: i64 = cols(x)
    for r in range(0, b):
        for c in range(0, d):
            out[r, c] = x[r, c] - x[0, c]
"""
    )
    cp2 = subprocess.run(
        [str(PYRATTLE_BIN), "build", str(bad_cross), "--out-dir", str(tmp), "--backend", "c"],
        capture_output=True,
        text=True,
    )
    assert cp2.returncode != 0 and "BATCH_INVARIANCE_VIOLATION" in (cp2.stdout + cp2.stderr), (
        f"expected BATCH_INVARIANCE_VIOLATION for cross-row read, got rc={cp2.returncode}"
    )

    # 4c. TCB `pyrattle-check` must REJECT certificate with omitted `RULE BATCH_INVARIANT`
    cert_path = tmp / "verified_struct_mask_batch.pyrcert"
    pyvir_path = tmp / "verified_struct_mask_batch.pyvir"
    tampered_lines = []
    for ln in cert_path.read_text().splitlines():
        if "RULE BATCH_INVARIANT" in ln:
            continue
        if ln.startswith("FUNC rmsnorm_batch_invariant_f32 "):
            parts = ln.split()
            parts[3] = str(int(parts[3]) - 1)
            ln = " ".join(parts)
        tampered_lines.append(ln)
    tampered_cert = tmp / "tampered_batch.pyrcert"
    tampered_cert.write_text("\n".join(tampered_lines) + "\n")
    chk = subprocess.run(
        [str(CHECK_BIN), str(tampered_cert), "--pyvir", str(pyvir_path)],
        capture_output=True,
        text=True,
    )
    assert chk.returncode != 0 and "OBLIGATION_OMITTED" in (chk.stdout + chk.stderr), (
        f"TCB failed to reject omitted BATCH_INVARIANT! rc={chk.returncode}: {chk.stdout} {chk.stderr}"
    )
    print("  [PASS] Red-team rejected rows(x) leak, cross-row x[0,c], and omitted TCB BATCH_INVARIANT!")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="pyrattle_v39_") as td:
        tmp = Path(td)
        gate1_gguf_bpe_utf8(tmp)
        gate2_nvfp4_mxfp8_moe(tmp)
        gate3_struct_mask_and_batch_invariant(tmp)
        gate4_redteam_batch_invariant(tmp)
    print("\nALL 4/4 PHASE 3 GATES PASSED (GGUF/BPE, NVFP4/MXFP8/MoE, Token Mask & BATCH_INVARIANT)!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
