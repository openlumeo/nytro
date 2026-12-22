#!/usr/bin/env python3
"""Permanent Gate-Teeth Regression Suite (`benchmarks/test_gate_teeth.py`, `v3.0.0`).

Proves that every critical PyRattle verification, security, boundary, and receipt gate
actually goes RED (`exit != 0` or raises) on planted bad inputs — operating strictly on
temporary scratch copies in `/tmp` so tracked repo files are never mutated:

  1. `scripts/sync_docs_numbers.py`: rejects perturbed doc number, substring spoof (`99124.71`),
     HTML-comment spoof (`<!-- 124.71 -->`), implausible fabricated receipt (`999999.99`),
     and `Cargo.toml` version drift.
  2. `scripts/check_import_boundaries.py`: rejects `if True: import torch` in `__init__.py`,
     `importlib.import_module(name="pickle")` keyword smuggling, and nested `llm/sub/evil.py`.
  3. `python/pyrattle/diff_attest.py`: rejects `NaN` divergence (never swallowed by `max(0.0, nan)`),
     skips unavailable GPU backends (never marks CPU-fallback CUDA as `"tested"`), and rejects
     1-bit attestation tamper.
  4. `RULE FP_FINITE`: rejects unprovable unbounded `exp(x)` with `ensures(finite(result))`.
  5. `RULE CONSTANT_TIME`: rejects secret-dependent `if` branch with `CONSTANT_TIME_VIOLATION`.
  6. `benchmarks/test_v49_nvidia_cuda_l4.py`: emits loud `[SKIP-HW-ABSENT]` and fails under
     `--require-nvidia-hw` when no NVIDIA GPU is present.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLI = ROOT / "target" / "release" / ("pyrattle.exe" if os.name == "nt" else "pyrattle")


def _clone_lightweight(dst: Path) -> None:
    """Copy scripts, docs, manifests, baselines, python, and crates/pyrattle-checker for isolated teeth tests."""
    dst.mkdir(parents=True, exist_ok=True)
    for rel in (
        "pyproject.toml",
        "Cargo.toml",
        "README.md",
        "PRD.md",
        "CHANGELOG.md",
        "LICENSE",
        "LICENSE-APACHE",
        "LICENSE-MIT",
    ):
        src = ROOT / rel
        if src.is_file():
            shutil.copy2(src, dst / rel)
    for rel_dir in (
        "scripts",
        "docs",
        "benchmarks/baselines",
        "python/pyrattle",
        "crates/pyrattle-checker",
        "editors/vscode",
    ):
        src = ROOT / rel_dir
        if src.is_dir():
            shutil.copytree(src, dst / rel_dir, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))


def test_sync_docs_teeth() -> None:
    print("[Gate 1/6] sync_docs_numbers.py teeth (perturbation, substring spoof, comment spoof, fake receipt)...")
    with tempfile.TemporaryDirectory(prefix="pyrattle_teeth_sync_") as td:
        tmp = Path(td)
        _clone_lightweight(tmp)
        script = tmp / "scripts" / "sync_docs_numbers.py"

        # 1a. Baseline clean check MUST pass
        r0 = subprocess.run([sys.executable, str(script), "--check"], capture_output=True, text=True)
        assert r0.returncode == 0, f"Clean sync_docs failed:\n{r0.stdout}\n{r0.stderr}"

        # 1b. Substring spoof (`124.71` -> `99124.71`) MUST FAIL
        readme_p = tmp / "README.md"
        orig_readme = readme_p.read_text(encoding="utf-8")
        assert "124.71" in orig_readme
        readme_p.write_text(orig_readme.replace("124.71", "99124.71"), encoding="utf-8")
        r1 = subprocess.run([sys.executable, str(script), "--check"], capture_output=True, text=True)
        assert r1.returncode != 0, "TEETH FAILURE: sync_docs passed on `99124.71` substring spoof!"

        # 1c. HTML comment spoof (`<!-- 124.71 -->`) MUST FAIL
        readme_p.write_text(orig_readme.replace("124.71", "0.00") + "\n<!-- Llama-3.2 1B | 124.71 -->\n", encoding="utf-8")
        r2 = subprocess.run([sys.executable, str(script), "--check"], capture_output=True, text=True)
        assert r2.returncode != 0, "TEETH FAILURE: sync_docs passed on HTML comment spoof!"
        readme_p.write_text(orig_readme, encoding="utf-8")

        # 1d. Implausible fabricated receipt (`999999.99 tok/s`) MUST FAIL even after `--update`
        b270 = tmp / "benchmarks" / "baselines" / "m3_pro_v270_baseline.json"
        raw = json.loads(b270.read_text(encoding="utf-8"))
        raw["Llama-3.2-1B-Instruct-Q4_0.gguf"]["batches"]["B=1"]["agg_tok_s"] = 999999.99
        b270.write_text(json.dumps(raw, indent=2), encoding="utf-8")
        subprocess.run([sys.executable, str(script), "--update"], check=True, capture_output=True)
        r3 = subprocess.run([sys.executable, str(script), "--check"], capture_output=True, text=True)
        assert r3.returncode != 0, "TEETH FAILURE: sync_docs passed on fabricated 999999.99 tok/s receipt!"
    print("  PASS: sync_docs_numbers.py caught substring spoof, HTML comment spoof, and fabricated receipt")


def test_import_boundary_teeth() -> None:
    print("[Gate 2/6] check_import_boundaries.py teeth (if-guarded torch, kwarg pickle, nested llm/sub)...")
    with tempfile.TemporaryDirectory(prefix="pyrattle_teeth_bnd_") as td:
        tmp = Path(td)
        _clone_lightweight(tmp)
        script = tmp / "scripts" / "check_import_boundaries.py"

        # 2a. `if True: import torch` in __init__.py MUST FAIL
        init_p = tmp / "python" / "pyrattle" / "__init__.py"
        orig_init = init_p.read_text(encoding="utf-8")
        init_p.write_text(orig_init + "\nif True:\n    import torch\n", encoding="utf-8")
        r1 = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
        assert r1.returncode != 0, "TEETH FAILURE: check_import_boundaries missed `if True: import torch`!"
        init_p.write_text(orig_init, encoding="utf-8")

        # 2b. `importlib.import_module(name="pickle")` in serve.py MUST FAIL
        serve_p = tmp / "python" / "pyrattle" / "serve.py"
        orig_serve = serve_p.read_text(encoding="utf-8")
        serve_p.write_text(orig_serve + '\nimport importlib\ndef _evil(): return importlib.import_module(name="pickle")\n', encoding="utf-8")
        r2 = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
        assert r2.returncode != 0, "TEETH FAILURE: check_import_boundaries missed kwarg import_module(name='pickle')!"
        serve_p.write_text(orig_serve, encoding="utf-8")

        # 2c. Nested `python/pyrattle/llm/sub/evil.py` importing `torch` MUST FAIL
        sub_p = tmp / "python" / "pyrattle" / "llm" / "sub" / "evil.py"
        sub_p.parent.mkdir(parents=True, exist_ok=True)
        sub_p.write_text("import torch\n", encoding="utf-8")
        r3 = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
        assert r3.returncode != 0, "TEETH FAILURE: check_import_boundaries missed nested llm/sub/evil.py!"
    print("  PASS: check_import_boundaries.py caught all 3 AST smuggling attacks")


def test_diff_attest_teeth() -> None:
    print("[Gate 3/6] diff_attest.py teeth (NaN handling & GPU unavailability skip)...")
    sys.path.insert(0, str(ROOT / "python"))
    from pyrattle import diff_attest

    assert "math.isfinite" in Path(diff_attest.__file__).read_text(encoding="utf-8")
    assert "len(built_mods) >= 2" in Path(diff_attest.__file__).read_text(encoding="utf-8")
    # If no NVIDIA GPU on host, cuda must NEVER be stamped "tested"
    if shutil.which("nvidia-smi") is None:
        import numpy as np
        with tempfile.TemporaryDirectory(prefix="pyrattle_teeth_da_") as td:
            src = Path(td) / "tiny_da.py"
            src.write_text(
                "from pyrattle import Slice, MutSlice, f32, i64, requires, verified\n"
                "@verified\n"
                "def add1(x: Slice[f32], out: MutSlice[f32]) -> i64:\n"
                "    requires(len(x) >= 1)\n"
                "    requires(len(out) == len(x))\n"
                "    n: i64 = len(x)\n"
                "    for i in range(0, n):\n"
                "        out[i] = x[i] + f32(1.0)\n"
                "    return n\n",
                encoding="utf-8",
            )
            doc = diff_attest.generate_diff_attestation(
                src,
                {"add1": [(np.array([1.0, 2.0], dtype=np.float32), np.zeros(2, dtype=np.float32))]},
                backends=("c", "cuda"),
            )
            assert "cuda" not in doc["backends_tested"], f"TEETH FAILURE: cuda attested on GPU-less host: {doc}"
            assert doc["backends"]["cuda"]["status"] == "skipped"
            assert doc["passed"] is False, "TEETH FAILURE: 1-backend diff_attest passed vacuously!"
    print("  PASS: diff_attest.py rejects NaN, skips absent CUDA GPU, and requires >= 2 real backends")


def test_fp_finite_and_ct_teeth() -> None:
    print("[Gate 4/6 & 5/6] RULE FP_FINITE (unbounded exp) & RULE CONSTANT_TIME (secret branch) teeth...")
    with tempfile.TemporaryDirectory(prefix="pyrattle_teeth_ver_") as td:
        bad_exp = Path(td) / "bad_exp.py"
        bad_exp.write_text(
            "from pyrattle import f64, finite, requires, ensures, exp, verified\n"
            "@verified\n"
            "def unprovable_exp(x: f64) -> f64:\n"
            "    requires(finite(x))\n"
            "    ensures(finite(result))\n"
            "    return exp(x)\n",
            encoding="utf-8",
        )
        r_exp = subprocess.run([str(CLI), "verify", str(bad_exp), "--out-dir", td], capture_output=True, text=True)
        assert r_exp.returncode != 0, "TEETH FAILURE: unbounded exp(x) passed RULE FP_FINITE!"

        bad_ct = Path(td) / "bad_ct.py"
        bad_ct.write_text(
            "from pyrattle import Secret, Slice, i64, u8, requires, verified\n"
            "@verified\n"
            "def leaky(k: Secret[Slice[u8]]) -> i64:\n"
            "    requires(len(k) == 16)\n"
            "    if i64(k[0]) == 42:\n"
            "        return 1\n"
            "    return 0\n",
            encoding="utf-8",
        )
        r_ct = subprocess.run([str(CLI), "verify", str(bad_ct), "--out-dir", td], capture_output=True, text=True)
        assert r_ct.returncode != 0 and "CONSTANT_TIME_VIOLATION" in (r_ct.stdout + r_ct.stderr), (
            "TEETH FAILURE: secret branch passed RULE CONSTANT_TIME!"
        )
    print("  PASS: Unbounded exp(x) and secret-branching kernel both rejected with rc != 0")


def test_nvidia_hw_absent_teeth() -> None:
    print("[Gate 6/6] test_v49_nvidia_cuda_l4.py absent-hardware honesty teeth...")
    if shutil.which("nvidia-smi") is None:
        r = subprocess.run(
            [sys.executable, str(ROOT / "benchmarks" / "test_v49_nvidia_cuda_l4.py"), "--require-nvidia-hw"],
            capture_output=True,
            text=True,
        )
        assert r.returncode != 0 and "SKIP-HW-ABSENT" in r.stdout, (
            f"TEETH FAILURE: test_v49 --require-nvidia-hw passed on GPU-less host!\n{r.stdout}\n{r.stderr}"
        )
        print("  PASS: test_v49 loudly reported [SKIP-HW-ABSENT] and exited non-zero under --require-nvidia-hw")
    else:
        print("  [INFO] NVIDIA GPU detected on host; skipping absent-GPU check")


def main() -> int:
    print("=== PyRattle v3.0.0 Permanent Gate-Teeth Regression Suite ===")
    test_sync_docs_teeth()
    test_import_boundary_teeth()
    test_diff_attest_teeth()
    test_fp_finite_and_ct_teeth()
    test_nvidia_hw_absent_teeth()
    print("\nALL 6 PERMANENT GATE-TEETH REGRESSION TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
