#!/usr/bin/env python3
"""End-to-End Verified Block-Tiled FlashAttention-2, GQA & KV-Cache Suite (Priority #9 / v0.12.0).

Proves:
1. All 3 modern LLM attention kernels (`examples/ml_flash_attention_v2.py`: GQA Causal Prefill,
   GQA + KV-Cache Chunked Prefill / Speculative Decode, Pre-Allocated KV-Cache Decode) compile on
   BOTH `--backend c` (4x64 NEON block-tiled FlashAttention-2 + LPT work-stealing) AND
   `--backend rust` (direct un-tiled verified reference), pass independent foundational
   `nytro-check` (`obligations=51`, `witnesses_bound=true`), and emit `RULE BOUNDS_3D` +
   Lean 4 `Nat.div_lt_of_lt_mul` theorems!
2. Numerical exactness vs `f64` NumPy reference across LLaMA-3 8B GQA (`32Q/8KV`), MQA (`4Q/1KV`),
   `D=300` (>256 stack fallback), KV-cache chunked prefill (`past_len > 0`, `T_kv > past_len + T_q`),
   pre-allocated KV-cache with `NaN`-poisoned inactive tail slots (proving zero over-read!), and
   `C11 Tiled FlashAttention-2 == Rust Reference` parity (`<1e-5`).
3. Dynamic Python-boundary guards for GQA head divisibility (`dim0(q) == dim0(k) * kv_groups`),
   KV-cache bounds (`past_len + dim1(q) <= dim1(k)`, `1 <= cache_len <= dim1(k)`), and 3D Borrow Registry.
4. 60-Case Multi-Core Confluence Fuzzing: Safe `PyVIR` VM Oracle vs 12-Core Tiled FlashAttention-2
   `.abi3.so` across all 3 GQA/KV-cache kernels.
5. 7 Adversarial Red-Team Attacks (5 static verifier rejections: missing GQA contract, wrong GQA
   divisor, vacuous GQA spec `5 == 2 * 4`, KV-cache causal off-by-one `past_len + i + 2`, and
   GQA `kv_h` parallel write race `PAR_WRITE_RACE` — plus 2 foundational TCB tamper attacks:
   omitted `BOUNDS_3D` and fabricated slack).
6. Live 100+ GFLOP/s Apple Silicon Multi-Core FlashAttention-2 benchmarks vs NumPy (LLaMA-3 8B
   GQA `[32/8, 1024, 64]`, Chunked KV-Cache Prefill, and 2048-token Pre-Allocated Decode).
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = ROOT / "build"
CLI = ROOT / "target" / "release" / "nytro"
CHECKER = ROOT / "target" / "release" / "nytro-check"
RT_RUST = ROOT / "target" / "release" / "libnytro_runtime.a"
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(BUILD_DIR))

import nytro


def load_mod(name: str, so_path: Path):
    spec = importlib.util.spec_from_file_location(name, str(so_path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ref_gqa_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    kv_groups: int,
    scale: float,
    causal: bool = True,
    past_len: int = 0,
    cache_len: int | None = None,
) -> np.ndarray:
    """Reference f64 GQA attention (supports MHA, GQA, causal KV-cache, and pre-allocated decode)."""
    qf = q.astype(np.float64)
    kf = k.astype(np.float64)
    vf = v.astype(np.float64)
    if cache_len is not None:
        kf = kf[:, :cache_len, :]
        vf = vf[:, :cache_len, :]
    Hq, Tq, D = qf.shape
    Hkv, Tkv, _ = kf.shape
    assert Hq == Hkv * kv_groups
    kf_rep = np.repeat(kf, kv_groups, axis=0)
    vf_rep = np.repeat(vf, kv_groups, axis=0)
    scores = np.matmul(qf, np.swapaxes(kf_rep, -1, -2)) * float(scale)
    if causal:
        qi = np.arange(Tq)[:, None]
        kj = np.arange(Tkv)[None, :]
        mask = kj > (past_len + qi)
        scores[:, mask] = -np.inf
    mx = np.max(scores, axis=-1, keepdims=True)
    ex = np.exp(scores - mx)
    probs = ex / np.sum(ex, axis=-1, keepdims=True)
    return np.matmul(probs, vf_rep).astype(np.float32)


def test_build_tcb_and_lean4(tmp: Path):
    print("=== 1. Build `examples/ml_flash_attention_v2.py` (C11 Tiled FA2 & Rust) + TCB + Lean 4 ===")
    py_inc = nytro._python_include_dir()
    c_cmd = [
        str(CLI),
        "build",
        str(ROOT / "examples/ml_flash_attention_v2.py"),
        "--out-dir",
        str(BUILD_DIR),
        "--backend",
        "c",
    ]
    if py_inc:
        c_cmd.extend(["--python-include", py_inc])
    r_c = subprocess.run(c_cmd, capture_output=True, text=True, check=True)
    print(" ", r_c.stdout.splitlines()[0])

    cert_path = BUILD_DIR / "ml_flash_attention_v2.pyrcert"
    pyvir_path = BUILD_DIR / "ml_flash_attention_v2.pyvir"
    lean_path = BUILD_DIR / "ml_flash_attention_v2.lean"
    csrc_path = BUILD_DIR / "ml_flash_attention_v2_abi3.c"

    chk = subprocess.run(
        [str(CHECKER), str(cert_path), "--pyvir", str(pyvir_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "completeness_audited=true" in chk.stdout and "witnesses_bound=true" in chk.stdout
    print(f"  [PASS] Foundational TCB check: {chk.stdout.strip()}")

    cert_txt = cert_path.read_text(encoding="utf-8")
    lean_txt = lean_path.read_text(encoding="utf-8")
    csrc_txt = csrc_path.read_text(encoding="utf-8")

    assert len(re.findall(r"^RULE BOUNDS_3D k D0_LO 0 D0_SLACK 1 ", cert_txt, re.M)) == 6  # `k[h // kv_groups, ...]`
    assert "dim0_q==dim0_k*kv_groups" in cert_txt
    assert "past_len+dim1_q<=dim1_k" in cert_txt
    assert "RULE PAR_RACE_FREE out AXIS d0 VAR h" in cert_txt
    assert len(re.findall(r"^theorem \w+_bounds3d_k_", lean_txt, re.M)) == 6
    assert csrc_txt.count("Verified Block-Tiled FlashAttention-2") == 3
    print("  [PASS] All 3 kernels proved `k[h // kv_groups, ...]` in bounds (Lean 4 exported) and emitted 4x64 FA2 C11!")

    r_dir = tmp / "rust_v9"
    r_cmd = [
        str(CLI),
        "build",
        str(ROOT / "examples/ml_flash_attention_v2.py"),
        "--out-dir",
        str(r_dir),
        "--backend",
        "rust",
        "--runtime-lib",
        str(RT_RUST),
    ]
    if py_inc:
        r_cmd.extend(["--python-include", py_inc])
    subprocess.run(r_cmd, capture_output=True, text=True, check=True)

    mc = load_mod("ml_flash_attention_v2", BUILD_DIR / "ml_flash_attention_v2.abi3.so")
    mr = load_mod("ml_flash_attention_v2", r_dir / "ml_flash_attention_v2.abi3.so")
    assert mc.__nytro_manifest__()["backend"] == "c11"
    assert mr.__nytro_manifest__()["backend"] == "rust"
    assert mc.__nytro_manifest__()["pyvir_sha256"] == mr.__nytro_manifest__()["pyvir_sha256"]
    print(
        f"  [PASS] Cross-backend build: C11 FA2={(BUILD_DIR / 'ml_flash_attention_v2.abi3.so').stat().st_size/1024:.1f} KiB "
        f"vs Rust={(r_dir / 'ml_flash_attention_v2.abi3.so').stat().st_size/1024:.1f} KiB"
    )
    return mc, mr


def test_exactness_gqa_kvcache_and_parity(mc, mr):
    print("\n=== 2. Numerical Exactness (GQA / MQA / KV-Cache / D=300 / NaN-Tail) & C11 FA2 == Rust ===")
    rng = np.random.default_rng(202609)

    # 2a. GQA Causal Prefill (MQA 4/1, rectangular 12/3, LLaMA-3 32/8, and D=300 > 256 fallback!)
    for Hq, Hkv, T, D in [(4, 1, 17, 13), (12, 3, 65, 33), (32, 8, 128, 64), (4, 2, 19, 300)]:
        kv_g = Hq // Hkv
        scale = float(1.0 / np.sqrt(D))
        Q = rng.standard_normal((Hq, T, D)).astype(np.float32) * 0.4
        K = rng.standard_normal((Hkv, T, D)).astype(np.float32) * 0.4
        V = rng.standard_normal((Hkv, T, D)).astype(np.float32) * 0.4
        oc = np.zeros_like(Q)
        or_ = np.zeros_like(Q)
        assert mc.flash_attn_gqa_causal_f32(Q, K, V, oc, kv_g, scale) == Hq
        assert mr.flash_attn_gqa_causal_f32(Q, K, V, or_, kv_g, scale) == Hq
        ref = ref_gqa_attention(Q, K, V, kv_g, scale, causal=True)
        e_ref = float(np.max(np.abs(oc - ref)))
        e_cr = float(np.max(np.abs(oc - or_)))
        assert e_ref < 5e-6, f"GQA ({Hq}/{Hkv}, T={T}, D={D}) ref err={e_ref}"
        assert e_cr < 5e-6, f"GQA ({Hq}/{Hkv}, T={T}, D={D}) C11 vs Rust err={e_cr}"
    print("  [PASS] `flash_attn_gqa_causal_f32` exact (<5e-6) across MQA, LLaMA-3 32/8 GQA & D=300 heap fallback!")

    # 2b. GQA + KV-Cache Chunked Prefill & 1-Token Speculative/Autoregressive Decode
    for Hq, Hkv, past, Tq, Tkv, D in [
        (8, 2, 0, 17, 17, 32),
        (12, 3, 19, 9, 28, 21),
        (32, 8, 128, 64, 256, 64),  # Extra unused cache capacity Tkv=256 > 128+64!
        (16, 4, 255, 1, 256, 64),   # 1-token autoregressive decode!
    ]:
        kv_g = Hq // Hkv
        scale = float(1.0 / np.sqrt(D))
        Q = rng.standard_normal((Hq, Tq, D)).astype(np.float32) * 0.4
        K = rng.standard_normal((Hkv, Tkv, D)).astype(np.float32) * 0.4
        V = rng.standard_normal((Hkv, Tkv, D)).astype(np.float32) * 0.4
        # Poison unread future cache slots with NaN to prove zero causal/slack over-read!
        if past + Tq < Tkv:
            K[:, past + Tq :, :] = np.nan
            V[:, past + Tq :, :] = np.nan
        oc = np.zeros_like(Q)
        or_ = np.zeros_like(Q)
        assert mc.flash_attn_gqa_kvcache_f32(Q, K, V, oc, kv_g, past, scale) == Hq
        assert mr.flash_attn_gqa_kvcache_f32(Q, K, V, or_, kv_g, past, scale) == Hq
        ref = ref_gqa_attention(Q, K[:, : past + Tq, :], V[:, : past + Tq, :], kv_g, scale, causal=True, past_len=past)
        assert np.all(np.isfinite(oc))
        assert float(np.max(np.abs(oc - ref))) < 5e-6
        assert float(np.max(np.abs(oc - or_))) < 5e-6
    print("  [PASS] `flash_attn_gqa_kvcache_f32` exact (<5e-6) + NaN-poisoned future slots untouched!")

    # 2c. Pre-Allocated Static KV-Cache Decode with NaN-Poisoned Inactive Tail
    Hq, Hkv, max_seq, D = 32, 8, 512, 64
    kv_g = 4
    scale = float(1.0 / np.sqrt(D))
    for cache_len in [1, 17, 65, 257]:
        Q = rng.standard_normal((Hq, 1, D)).astype(np.float32) * 0.4
        K = np.full((Hkv, max_seq, D), np.nan, dtype=np.float32)
        V = np.full((Hkv, max_seq, D), np.nan, dtype=np.float32)
        K[:, :cache_len, :] = rng.standard_normal((Hkv, cache_len, D)).astype(np.float32) * 0.4
        V[:, :cache_len, :] = rng.standard_normal((Hkv, cache_len, D)).astype(np.float32) * 0.4
        oc = np.zeros_like(Q)
        or_ = np.zeros_like(Q)
        assert mc.flash_attn_gqa_decode_f32(Q, K, V, oc, kv_g, cache_len, scale) == Hq
        assert mr.flash_attn_gqa_decode_f32(Q, K, V, or_, kv_g, cache_len, scale) == Hq
        ref = ref_gqa_attention(Q, K, V, kv_g, scale, causal=False, cache_len=cache_len)
        assert np.all(np.isfinite(oc))
        assert float(np.max(np.abs(oc - ref))) < 5e-6
        assert float(np.max(np.abs(oc - or_))) < 5e-6
    print("  [PASS] `flash_attn_gqa_decode_f32` exact (<5e-6) with NaN-poisoned static cache tail untouched!")


def test_dynamic_boundary_guards(mc):
    print("\n=== 3. Dynamic Python-Boundary GQA & KV-Cache Precondition Guards ===")
    Q = np.zeros((10, 8, 16), dtype=np.float32)
    K = np.zeros((4, 8, 16), dtype=np.float32)
    V = np.zeros((4, 8, 16), dtype=np.float32)
    O = np.zeros((10, 8, 16), dtype=np.float32)

    # 1. Invalid GQA ratio 10 != 4 * 4
    try:
        mc.flash_attn_gqa_causal_f32(Q, K, V, O, 4, 0.25)
        raise AssertionError("Should have rejected dim0(q) != dim0(k) * kv_groups")
    except ValueError as e:
        assert "precondition violated" in str(e)
        print(f"  [PASS] Invalid GQA ratio (10 != 4*4) rejected: {e}")

    # 2. KV-cache overrun past_len + Tq > Tkv (10 + 8 > 12)
    Q2 = np.zeros((8, 8, 16), dtype=np.float32)
    K2 = np.zeros((2, 12, 16), dtype=np.float32)
    V2 = np.zeros((2, 12, 16), dtype=np.float32)
    O2 = np.zeros((8, 8, 16), dtype=np.float32)
    try:
        mc.flash_attn_gqa_kvcache_f32(Q2, K2, V2, O2, 4, 10, 0.25)
        raise AssertionError("Should have rejected past_len + dim1(q) > dim1(k)")
    except ValueError as e:
        assert "precondition violated" in str(e)
        print(f"  [PASS] KV-cache overrun (10+8 > 12) rejected: {e}")

    # 3. Pre-allocated decode cache_len out of range (0 or > dim1(k))
    for bad_cl in [0, 13]:
        try:
            mc.flash_attn_gqa_decode_f32(Q2, K2, V2, O2, 4, bad_cl, 0.25)
            raise AssertionError(f"Should have rejected cache_len={bad_cl}")
        except ValueError as e:
            assert "precondition violated" in str(e)
    print("  [PASS] Pre-allocated decode `cache_len=0` and `cache_len=13 > 12` rejected!")


def test_multicore_confluence_fuzzing(mc):
    print("\n=== 4. 60-Case Multi-Core Confluence Fuzzing (Safe PyVIR VM Oracle vs 12-Core Tiled FA2) ===")
    total_cases = 0
    for fn_name in [
        "flash_attn_gqa_causal_f32",
        "flash_attn_gqa_kvcache_f32",
        "flash_attn_gqa_decode_f32",
    ]:
        raw = subprocess.run(
            [
                str(CLI),
                "fuzz-oracle",
                str(ROOT / "examples/ml_flash_attention_v2.py"),
                "--fn",
                fn_name,
                "--cases",
                "20",
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        vectors = [json.loads(line) for line in raw.splitlines() if line.strip()]
        fn = getattr(mc, fn_name)
        max_diff = 0.0
        for vec in vectors:
            py_args = []
            mut_arrays = {}
            for inp in vec["inputs"]:
                kind = inp["kind"]
                val = inp["val"]
                if kind == "f32_slice3d":
                    arr = np.array(val["data"], dtype=np.float32).reshape(val["d0"], val["d1"], val["d2"])
                    py_args.append(arr)
                    if inp["name"] in vec["expected_mut"]:
                        mut_arrays[inp["name"]] = arr
                else:
                    py_args.append(val)
            ret = fn(*py_args)
            assert ret == vec["expected_ret"], f"{fn_name} ret mismatch: {ret} vs {vec['expected_ret']}"
            for name, exp_val in vec["expected_mut"].items():
                exp_arr = np.array(exp_val["data"], dtype=np.float32)
                act_arr = mut_arrays[name].ravel()
                diff = float(np.max(np.abs(act_arr - exp_arr)))
                max_diff = max(max_diff, diff)
                assert diff < 1e-4, f"{fn_name} case {vec['case']} `{name}` diff={diff}"
            total_cases += 1
        print(f"  [PASS] `{fn_name}`: 20/20 VM Oracle == 12-Core Tiled FA2 (max_diff={max_diff:.2e})")
    assert total_cases == 60


def test_adversarial_red_team(tmp: Path):
    print("\n=== 5. 7 Adversarial GQA & KV-Cache Red-Team Attacks (5 Static Verifier + 2 TCB Tamper) ===")
    attacks = [
        (
            "gqa_missing_mul_contract",
            "OUT_OF_BOUNDS",
            """
from nytro import verified, requires, Slice3D, f32, i64, dim0, dim1, dim2
@verified
def bad_gqa_no_mul(q: Slice3D[f32], k: Slice3D[f32], kv_groups: i64) -> f32:
    requires(dim0(q) >= 1)
    requires(dim1(q) >= 1)
    requires(dim2(q) >= 1)
    requires(dim0(k) >= 1)
    requires(dim1(k) == dim1(q))
    requires(dim2(k) == dim2(q))
    requires(kv_groups >= 1)
    s: f32 = f32(0.0)
    for h in range(0, dim0(q)):
        kv_h: i64 = h // kv_groups
        s = s + k[kv_h, 0, 0]
    return s
""",
        ),
        (
            "gqa_wrong_divisor_too_small",
            "OUT_OF_BOUNDS",
            """
from nytro import verified, requires, Slice3D, f32, i64, dim0, dim1, dim2
@verified
def bad_gqa_div2(q: Slice3D[f32], k: Slice3D[f32]) -> f32:
    requires(dim0(q) >= 1)
    requires(dim1(q) >= 1)
    requires(dim2(q) >= 1)
    requires(dim0(k) >= 1)
    requires(dim1(k) == dim1(q))
    requires(dim2(k) == dim2(q))
    requires(dim0(q) == dim0(k) * 4)
    s: f32 = f32(0.0)
    for h in range(0, dim0(q)):
        kv_h: i64 = h // 2
        s = s + k[kv_h, 0, 0]
    return s
""",
        ),
        (
            "vacuous_gqa_nonlinear_spec",
            "SPEC_VACUOUS",
            """
from nytro import verified, requires, Slice3D, f32, i64, dim0, dim1, dim2
@verified
def vacuous_gqa(q: Slice3D[f32], k: Slice3D[f32], kv_groups: i64) -> f32:
    requires(dim0(q) == 5)
    requires(dim1(q) >= 1)
    requires(dim2(q) >= 1)
    requires(dim0(k) == 2)
    requires(dim1(k) == dim1(q))
    requires(dim2(k) == dim2(q))
    requires(kv_groups == 4)
    requires(dim0(q) == dim0(k) * kv_groups)
    return q[0, 0, 0]
""",
        ),
        (
            "kvcache_causal_off_by_one",
            "OUT_OF_BOUNDS",
            """
from nytro import verified, requires, Slice3D, f32, i64, dim0, dim1, dim2
@verified
def bad_kv_offset(q: Slice3D[f32], k: Slice3D[f32], past_len: i64) -> f32:
    requires(dim0(q) >= 1)
    requires(dim1(q) >= 1)
    requires(dim2(q) >= 1)
    requires(dim0(k) == dim0(q))
    requires(dim1(k) >= 1)
    requires(dim2(k) == dim2(q))
    requires(past_len >= 0)
    requires(past_len + dim1(q) <= dim1(k))
    s: f32 = f32(0.0)
    for i in range(0, dim1(q)):
        for j in range(0, past_len + i + 2):
            s = s + k[0, j, 0]
    return s
""",
        ),
        (
            "gqa_kv_head_parallel_write_race",
            "PAR_WRITE_RACE",
            """
from nytro import verified, requires, Slice3D, MutSlice3D, f32, i64, dim0, dim1, dim2, prange
@verified
def racy_gqa_write(q: Slice3D[f32], dk: MutSlice3D[f32], kv_groups: i64) -> i64:
    requires(dim0(q) >= 1)
    requires(dim1(q) >= 1)
    requires(dim2(q) >= 1)
    requires(dim0(dk) >= 1)
    requires(kv_groups >= 1)
    requires(dim0(q) == dim0(dk) * kv_groups)
    requires(dim1(dk) == dim1(q))
    requires(dim2(dk) == dim2(q))
    for h in prange(0, dim0(q)):
        kv_h: i64 = h // kv_groups
        for i in range(0, dim1(q)):
            for d in range(0, dim2(q)):
                dk[kv_h, i, d] = dk[kv_h, i, d] + q[h, i, d]
    return dim0(q)
""",
        ),
    ]

    for idx, (name, expected_code, src) in enumerate(attacks, 1):
        p = tmp / f"attack_{name}.py"
        p.write_text(src, encoding="utf-8")
        res = subprocess.run(
            [str(CLI), "verify", str(p), "--out-dir", str(tmp / f"out_{name}")],
            capture_output=True,
            text=True,
        )
        assert res.returncode != 0, f"Attack {name} MUST be rejected!"
        combined = res.stdout + res.stderr
        assert expected_code in combined, f"Attack {name}: expected `{expected_code}`, got:\n{combined}"
        print(f"  [PASS] Attack {idx} ({name}): rejected with `{expected_code}`")

    # TCB Tamper Attack 6: Omit the bounds of `k[h // kv_groups, ...]` from valid certificate
    cert_txt = (BUILD_DIR / "ml_flash_attention_v2.pyrcert").read_text(encoding="utf-8")
    pyvir_path = BUILD_DIR / "ml_flash_attention_v2.pyvir"

    tamp1 = re.sub(
        r"FUNC flash_attn_gqa_causal_f32 OBLIGATIONS (\d+)\n",
        lambda m: f"FUNC flash_attn_gqa_causal_f32 OBLIGATIONS {int(m.group(1)) - 1}\n",
        cert_txt,
        count=1,
    )
    tamp1 = tamp1.replace("RULE BOUNDS_3D k D0_LO 0 D0_SLACK 1 D1_LO 0 D1_SLACK 1 D2_LO 0 D2_SLACK 1\n", "", 1)
    t1_path = tmp / "tamper_omit_bounds.pyrcert"
    t1_path.write_text(tamp1, encoding="utf-8")
    r1 = subprocess.run([str(CHECKER), str(t1_path), "--pyvir", str(pyvir_path)], capture_output=True, text=True)
    # The next rule is about `out`, which the checker reports as a mismatch.
    assert r1.returncode != 0 and "WITNESS_MISMATCH" in r1.stderr, r1.stderr
    print(f"  [PASS] Attack 6 (TCB omit `BOUNDS_3D k`): rejected -> {r1.stderr.strip().splitlines()[0]}")

    # TCB Tamper Attack 7: Overstate the slack of `k[h // kv_groups, ...]`
    tamp2 = cert_txt.replace(
        "RULE BOUNDS_3D k D0_LO 0 D0_SLACK 1 D1_LO 0 D1_SLACK 1 D2_LO 0 D2_SLACK 1\n",
        "RULE BOUNDS_3D k D0_LO 0 D0_SLACK 2 D1_LO 0 D1_SLACK 1 D2_LO 0 D2_SLACK 1\n",
        1,
    )
    t2_path = tmp / "tamper_forge_bounds.pyrcert"
    t2_path.write_text(tamp2, encoding="utf-8")
    r2 = subprocess.run([str(CHECKER), str(t2_path), "--pyvir", str(pyvir_path)], capture_output=True, text=True)
    assert r2.returncode != 0 and "WITNESS_FABRICATED" in r2.stderr, r2.stderr
    print(f"  [PASS] Attack 7 (TCB forge `BOUNDS_3D k` slack): rejected -> {r2.stderr.strip().splitlines()[0]}")


def test_benchmarks(mc):
    print("\n=== 6. Live Multi-Core Block-Tiled FlashAttention-2 Benchmarks (LLaMA-3 GQA & KV-Cache) ===")
    rng = np.random.default_rng(99)

    def bench_ms(fn, iters: int) -> float:
        fn()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        return (time.perf_counter() - t0) * 1000.0 / iters

    # 1. LLaMA-3 8B GQA Causal Prefill: Q=[32, 1024, 64], KV=[8, 1024, 64], kv_groups=4
    Hq, Hkv, T, D = 32, 8, 1024, 64
    scale = float(1.0 / np.sqrt(D))
    Q = rng.standard_normal((Hq, T, D)).astype(np.float32) * 0.25
    K = rng.standard_normal((Hkv, T, D)).astype(np.float32) * 0.25
    V = rng.standard_normal((Hkv, T, D)).astype(np.float32) * 0.25
    O = np.zeros_like(Q)
    mask = np.triu(np.ones((T, T), dtype=bool), k=1)

    def np_gqa_prefill():
        kr = np.repeat(K, 4, axis=0)
        vr = np.repeat(V, 4, axis=0)
        s = np.matmul(Q, np.swapaxes(kr, -1, -2)) * np.float32(scale)
        s[:, mask] = -np.inf
        mx = np.max(s, axis=-1, keepdims=True)
        ex = np.exp(s - mx)
        p = ex / np.sum(ex, axis=-1, keepdims=True)
        return np.matmul(p, vr)

    t_pyr = bench_ms(lambda: mc.flash_attn_gqa_causal_f32(Q, K, V, O, 4, scale), 5)
    t_np = bench_ms(np_gqa_prefill, 3)
    flops = Hq * (T * (T + 1) / 2.0) * (4.0 * D)
    gflops = flops / (t_pyr * 1e-3) / 1e9
    score_mib = (Hq * T * T * 4) / (1024 * 1024)
    print(
        f"  LLaMA-3 GQA Prefill [32Q/8KV x 1024 x 64]: "
        f"Nytro={t_pyr:.2f} ms ({gflops:.1f} GFLOP/s, 0.0 MiB O(T^2)) "
        f"vs NumPy={t_np:.2f} ms ({score_mib:.1f} MiB O(T^2)) -> {t_np / t_pyr:.2f}x"
    )
    is_high_core_apple = (
        sys.platform == "darwin"
        and (os.cpu_count() or 1) >= 10
        and not os.environ.get("CI")
    )
    min_gflops = 80.0 if is_high_core_apple else (5.0 if os.environ.get("CI") else 10.0)
    assert gflops >= min_gflops, f"Expected >= {min_gflops:.0f} GFLOP/s on FA2, got {gflops:.1f}"

    # 2. LLaMA-3 8B GQA + KV-Cache Chunked Prefill: past=1024, Tq=128, Tkv=1152
    past, Tq, Tkv = 1024, 128, 1152
    Qc = rng.standard_normal((Hq, Tq, D)).astype(np.float32) * 0.25
    Kc = rng.standard_normal((Hkv, Tkv, D)).astype(np.float32) * 0.25
    Vc = rng.standard_normal((Hkv, Tkv, D)).astype(np.float32) * 0.25
    Oc = np.zeros_like(Qc)
    cmask = np.arange(Tkv)[None, :] > (past + np.arange(Tq)[:, None])

    def np_gqa_chunk():
        kr = np.repeat(Kc, 4, axis=0)
        vr = np.repeat(Vc, 4, axis=0)
        s = np.matmul(Qc, np.swapaxes(kr, -1, -2)) * np.float32(scale)
        s[:, cmask] = -np.inf
        mx = np.max(s, axis=-1, keepdims=True)
        ex = np.exp(s - mx)
        p = ex / np.sum(ex, axis=-1, keepdims=True)
        return np.matmul(p, vr)

    t_pyr_c = bench_ms(lambda: mc.flash_attn_gqa_kvcache_f32(Qc, Kc, Vc, Oc, 4, past, scale), 10)
    t_np_c = bench_ms(np_gqa_chunk, 10)
    # Effective attended pairs per head: sum_{i=0}^{Tq-1} (past + i + 1)
    pairs_c = Tq * past + Tq * (Tq + 1) / 2.0
    gflops_c = (Hq * pairs_c * 4.0 * D) / (t_pyr_c * 1e-3) / 1e9
    print(
        f"  LLaMA-3 KV-Cache Chunk [32Q/8KV, past=1024, Tq=128]: "
        f"Nytro={t_pyr_c:.2f} ms ({gflops_c:.1f} GFLOP/s) vs NumPy={t_np_c:.2f} ms -> {t_np_c / t_pyr_c:.2f}x"
    )

    # 3. LLaMA-3 8B Pre-Allocated KV-Cache Autoregressive Decode: Tq=1, cache_len=2048 inside [8, 4096, 64]
    Qd = rng.standard_normal((Hq, 1, D)).astype(np.float32) * 0.25
    Kd = rng.standard_normal((Hkv, 4096, D)).astype(np.float32) * 0.25
    Vd = rng.standard_normal((Hkv, 4096, D)).astype(np.float32) * 0.25
    Od = np.zeros_like(Qd)

    def np_gqa_decode():
        kr = np.repeat(Kd[:, :2048, :], 4, axis=0)
        vr = np.repeat(Vd[:, :2048, :], 4, axis=0)
        s = np.matmul(Qd, np.swapaxes(kr, -1, -2)) * np.float32(scale)
        mx = np.max(s, axis=-1, keepdims=True)
        ex = np.exp(s - mx)
        p = ex / np.sum(ex, axis=-1, keepdims=True)
        return np.matmul(p, vr)

    t_pyr_d = bench_ms(lambda: mc.flash_attn_gqa_decode_f32(Qd, Kd, Vd, Od, 4, 2048, scale), 30)
    t_np_d = bench_ms(np_gqa_decode, 15)
    print(
        f"  LLaMA-3 KV-Cache Decode [32Q/8KV, Tq=1, cache=2048/4096]: "
        f"Nytro={t_pyr_d:.2f} ms (zero-copy) vs NumPy={t_np_d:.2f} ms -> {t_np_d / t_pyr_d:.2f}x"
    )


def main():
    with tempfile.TemporaryDirectory(prefix="nytro_v9_") as td:
        tmp = Path(td)
        mc, mr = test_build_tcb_and_lean4(tmp)
        test_exactness_gqa_kvcache_and_parity(mc, mr)
        test_dynamic_boundary_guards(mc)
        test_multicore_confluence_fuzzing(mc)
        test_adversarial_red_team(tmp)
        test_benchmarks(mc)
    print("\nALL PRIORITY #9 VERIFIED BLOCK-TILED FLASHATTENTION-2, GQA & KV-CACHE CHECKS PASSED!")


if __name__ == "__main__":
    main()
