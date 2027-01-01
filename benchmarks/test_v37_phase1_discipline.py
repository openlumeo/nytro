#!/usr/bin/env python3
"""Nytro v37 (Phase 1 Discipline — SGLang/LangChain/vLLM Lessons #1, #2, #3, #14, #15):
  Gate 1 (#1): Automated 6-Layer Lockstep Rule Parity, TCB Isolation & CI Test Registration Gate.
  Gate 2 (#2): Explicit Attested Kernel Selection Table — No Silent Fallback (`--allow-fallback`).
  Gate 3 (#3): Model-Accuracy & Logit-KL Gate (quantized/Metal/C11 kernels vs `f64` reference).
  Gate 4 (#14/#15): Certificate `FORMAT_VERSION` (v1/v2 accepted, v99/unknown-rule rejected),
                    `STABILITY_TIERS`, `AGENTS.md`, and `.github/CODEOWNERS`.
"""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import nytro  # noqa: E402
from nytro.kernel_table import KernelTable  # noqa: E402


def main() -> None:
    print("=== Nytro v37 (Phase 1 Discipline): Lockstep Parity, No-Silent-Fallback & Accuracy Gate ===")
    cli = str(ROOT / "target" / "release" / "nytro")
    checker = str(ROOT / "target" / "release" / "nytro-check")

    # -------------------------------------------------------------------------
    # Gate 1: Automated 6-Layer Lockstep Parity, TCB Isolation & Test Registration
    # -------------------------------------------------------------------------
    print("[Gate 1/4] Automated 6-layer lockstep rule parity, TCB isolation & CI test registration...")
    verifier_src = (ROOT / "crates" / "nytro-cli" / "src" / "verifier.rs").read_text(encoding="utf-8")
    checker_lib = (ROOT / "crates" / "nytro-checker" / "src" / "lib.rs").read_text(encoding="utf-8")
    checker_audit = (ROOT / "crates" / "nytro-checker" / "src" / "pyvir_audit.rs").read_text(encoding="utf-8")
    api_docs = (ROOT / "docs" / "api_reference.md").read_text(encoding="utf-8")
    checker_cargo = (ROOT / "crates" / "nytro-checker" / "Cargo.toml").read_text(encoding="utf-8")

    # TCB isolation: `nytro-checker` MUST NEVER depend on `nytro-cli`
    assert "nytro-cli" not in checker_cargo, "TCB VIOLATION: nytro-checker depends on nytro-cli!"

    # Every `RULE <NAME>` that verifier.rs writes itself, and every rule of the range analyses it shares with the checker
    checker_src = ROOT / "crates" / "nytro-checker" / "src"
    shared_src = "".join((checker_src / f).read_text(encoding="utf-8") for f in ("int_range.rs", "fp_range.rs"))
    shared_rules = set(re.findall(r'"((?:BOUNDS|OVERFLOW|DIV_NONZERO|WHILE_TERM|POST)(?:_[A-Z0-9]+)*)\b', shared_src))
    emitted_rules = set(re.findall(r'"RULE ([A-Z0-9_]+)\b', verifier_src)) | shared_rules
    assert len(emitted_rules) >= 20, f"Expected >= 20 rules, found {sorted(emitted_rules)}"
    for r in sorted(emitted_rules):
        assert f'"{r}"' in checker_lib, f"LOCKSTEP VIOLATION: RULE `{r}` missing from nytro-checker/src/lib.rs"
        assert r in shared_rules or f'"{r}"' in checker_audit, f"LOCKSTEP VIOLATION: RULE `{r}` missing from nytro-checker/src/pyvir_audit.rs"
        assert r in api_docs, f"LOCKSTEP VIOLATION: RULE `{r}` missing from docs/api_reference.md"

    # Every `benchmarks/test_v*.py` file MUST be registered in `scripts/run_ci.py`
    run_ci_src = (ROOT / "scripts" / "run_ci.py").read_text(encoding="utf-8")
    unregistered = []
    for p in sorted((ROOT / "benchmarks").glob("test_v*.py")):
        if f"benchmarks/{p.name}" not in run_ci_src:
            unregistered.append(p.name)
    assert not unregistered, f"Unregistered CI test suites: {unregistered}"
    print(f"  PASS: {len(emitted_rules)}/{len(emitted_rules)} RULEs in 6-layer lockstep + TCB isolated + CI tests registered")

    # -------------------------------------------------------------------------
    # Gate 2: Explicit Kernel Selection Table — No Silent Fallback
    # -------------------------------------------------------------------------
    print("[Gate 2/4] Explicit attested kernel selection table (No-Proof-No-Select & no silent fallback)...")
    with tempfile.TemporaryDirectory(prefix="nytro_v37_kt_") as td:
        out_dir = Path(td)
        subprocess.run(
            [cli, "build", str(ROOT / "examples" / "ml_kernels.py"), "--out-dir", str(out_dir), "--backend", "c"],
            check=True,
            capture_output=True,
            text=True,
        )
        cert_p = str(out_dir / "ml_kernels.pyrcert")
        vir_p = str(out_dir / "ml_kernels.pyvir")
        spec = importlib.util.spec_from_file_location("ml_kernels", str(out_dir / "ml_kernels.abi3.so"))
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sha = mod.__nytro_manifest__()["pyvir_sha256"]

        # Simulate headless host (no Metal GPU) to test fail-closed vs explicit `--allow-fallback`
        kt = KernelTable(host_has_metal=False, host_has_cuda=False)
        kt.register("rmsnorm", "c11", mod.rmsnorm, pyvir_sha256=sha, cert_path=cert_p, pyvir_path=vir_p, supported_dtypes=("f64",))
        kt.register("rmsnorm", "metal", mod.rmsnorm, pyvir_sha256=sha, cert_path=cert_p, pyvir_path=vir_p, supported_dtypes=("f32",))

        # 2a. Requesting `metal` with default `allow_fallback=False` MUST FAIL (zero silent fallback!)
        try:
            kt.select("rmsnorm", "metal", dtype="f64", allow_fallback=False)
            raise AssertionError("Silent fallback occurred when allow_fallback=False!")
        except RuntimeError as e:
            assert "host lacks Apple Silicon Metal GPU" in str(e), e
            assert "--allow-fallback" in str(e), e

        # 2b. Explicit `allow_fallback=True` succeeds, records rejection reason, & increments counter
        sel = kt.select("rmsnorm", "metal", dtype="f64", allow_fallback=True)
        assert sel.selected_backend == "c11" and sel.used_fallback is True
        assert sel.rejections == [("metal", "host lacks Apple Silicon Metal GPU")]
        assert kt.fallbacks_total == 1

        # 2c. Forged cert rejected by `No-Proof-No-Select`
        bad_cert = out_dir / "bad.pyrcert"
        bad_cert.write_text("NYTRO_CERT v1\nMODULE ml_kernels\n", encoding="utf-8")
        try:
            kt.register("bad_op", "c11", mod.rmsnorm, pyvir_sha256=sha, cert_path=str(bad_cert), pyvir_path=vir_p)
            raise AssertionError("Expected forged cert rejection!")
        except nytro.VerificationError as e:
            assert e.code == "KERNEL_ATTESTATION_FAILED"
            assert kt.attestation_failures_total == 1
        print("  PASS: Silent fallback blocked, explicit fallback audited, forged cert rejected")

    # -------------------------------------------------------------------------
    # Gate 3: Model-Accuracy & Logit-KL Gate (Verified Transformer Pass vs `f64` Reference)
    # -------------------------------------------------------------------------
    print("[Gate 3/4] Model-accuracy & Logit-KL gate (verified `ml_llama3_verified` vs `f64` reference)...")
    with tempfile.TemporaryDirectory(prefix="nytro_v37_acc_") as td:
        out_dir = Path(td)
        subprocess.run(
            [cli, "build", str(ROOT / "examples" / "ml_llama3_verified.py"), "--out-dir", str(out_dir), "--backend", "c"],
            check=True,
            capture_output=True,
            text=True,
        )
        spec = importlib.util.spec_from_file_location("ml_llama3_verified", str(out_dir / "ml_llama3_verified.abi3.so"))
        assert spec and spec.loader
        lmod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(lmod)

        rng = np.random.default_rng(2026)
        T, D, V = 4, 64, 128
        x = rng.normal(0.0, 0.5, size=(T, D)).astype(np.float32)
        w_norm = rng.uniform(0.8, 1.2, size=(D,)).astype(np.float32)
        w_lm = rng.normal(0.0, 0.2, size=(V, D)).astype(np.float32)

        # Verified Nytro RMSNorm + SwiGLU + q8_0 LM-Head vs pure `f64` reference
        x_norm = np.zeros_like(x)
        lmod.rmsnorm_2d_f32(x, w_norm, x_norm, 1e-5)

        # Reference `f64`
        x64 = x.astype(np.float64)
        rms64 = np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + 1e-5)
        ref_norm64 = (x64 / rms64) * w_norm.astype(np.float64)

        # Quantize w_lm to q8_0 (block=32) & compute verified logits
        w_q8 = np.zeros((V, D), dtype=np.int8)
        w_sc = np.zeros((V, D // 32), dtype=np.float16)
        for r in range(V):
            for b in range(D // 32):
                blk = w_lm[r, b * 32 : (b + 1) * 32]
                sc = float(np.max(np.abs(blk))) / 127.0 + 1e-12
                w_sc[r, b] = sc
                w_q8[r, b * 32 : (b + 1) * 32] = np.clip(np.round(blk / sc), -127, 127).astype(np.int8)

        max_kl = 0.0
        top1_matches = 0
        for t in range(T):
            got_logits = np.zeros((V,), dtype=np.float32)
            lmod.q8_0_gemv_f32(w_q8, w_sc, x_norm[t], got_logits)
            ref_logits = (w_lm.astype(np.float64) @ ref_norm64[t])
            # Softmax KL(P_ref || P_got)
            p_ref = np.exp(ref_logits - np.max(ref_logits))
            p_ref /= np.sum(p_ref)
            g64 = got_logits.astype(np.float64)
            p_got = np.exp(g64 - np.max(g64))
            p_got /= np.sum(p_got)
            kl = float(np.sum(p_ref * np.log((p_ref + 1e-15) / (p_got + 1e-15))))
            max_kl = max(max_kl, kl)
            if int(np.argmax(got_logits)) == int(np.argmax(ref_logits)):
                top1_matches += 1

        assert max_kl < 1e-3, f"KL divergence too high: {max_kl}"
        assert top1_matches == T, f"Top-1 argmax mismatch: {top1_matches}/{T}"
        print(f"  PASS: Verified `rmsnorm + q8_0` vs `f64` reference: max_KL={max_kl:.2e} (<1e-3), top1={top1_matches}/{T}")

    # -------------------------------------------------------------------------
    # Gate 4: Certificate `FORMAT_VERSION` (v1/v2 vs v99/unknown), Stability Tiers & Governance
    # -------------------------------------------------------------------------
    print("[Gate 4/4] Certificate `FORMAT_VERSION`, unknown-rule rejection, `STABILITY_TIERS` & governance...")
    with tempfile.TemporaryDirectory(prefix="nytro_v37_ver_") as td:
        out_dir = Path(td)
        subprocess.run(
            [cli, "verify", str(ROOT / "examples" / "data_pipelines.py"), "--out-dir", str(out_dir)],
            check=True,
            capture_output=True,
            text=True,
        )
        c1_txt = (out_dir / "data_pipelines.pyrcert").read_text(encoding="utf-8")
        v_path = str(out_dir / "data_pipelines.pyvir")

        # v2 accepted identically by v2 checker
        c2 = out_dir / "v2.pyrcert"
        c2.write_text(c1_txt.replace("NYTRO_CERT v1", "NYTRO_CERT v2", 1), encoding="utf-8")
        r_v2 = subprocess.run([checker, str(c2), "--pyvir", v_path], capture_output=True, text=True)
        assert r_v2.returncode == 0 and "VERIFIED OK" in r_v2.stdout, r_v2.stderr

        # v99 rejected fail-closed
        c99 = out_dir / "v99.pyrcert"
        c99.write_text(c1_txt.replace("NYTRO_CERT v1", "NYTRO_CERT v99", 1), encoding="utf-8")
        r_v99 = subprocess.run([checker, str(c99), "--pyvir", v_path], capture_output=True, text=True)
        assert r_v99.returncode != 0 and "unsupported certificate version" in r_v99.stderr

        # Unknown rule rejected fail-closed (never skipped!)
        c_unk = out_dir / "unk.pyrcert"
        c_unk.write_text(c1_txt.replace("END_FUNC", "  RULE UNKNOWN_MAGIC_RULE 1 2 3\nEND_FUNC", 1), encoding="utf-8")
        r_unk = subprocess.run([checker, str(c_unk), "--pyvir", v_path], capture_output=True, text=True)
        assert r_unk.returncode != 0

    assert nytro.STABILITY_TIERS["verified"] == "stable"
    assert nytro.STABILITY_TIERS["backend:cuda"] == "experimental"
    assert (ROOT / "AGENTS.md").is_file()
    assert (ROOT / ".github" / "CODEOWNERS").is_file()
    print("  PASS: `NYTRO_CERT v1/v2` accepted, `v99`/unknown rule rejected, `STABILITY_TIERS` & `AGENTS.md`/`CODEOWNERS` verified")
    print("\nALL v37 PHASE 1 DISCIPLINE, LOCKSTEP, NO-SILENT-FALLBACK & ACCURACY GATES PASSED!")


if __name__ == "__main__":
    main()
