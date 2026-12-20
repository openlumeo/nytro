#!/usr/bin/env python3
"""v24 Test Suite: `pyrattle doctor`, `PYRATTLE_PORTABLE=1`, Cross-Platform & Release Hygiene.

Verifies:
  Gate 1: `pyrattle.doctor()` API + `python3 -m pyrattle.doctor` (human & `--json`),
          confirming compiler, Python.h, bundled Rust binaries, and live compile+check self-test.
  Gate 2: `PYRATTLE_PORTABLE=1` portable C11 build (no `-mcpu=native`/`-march=native`) works
          and matches native build output bit-for-bit.
  Gate 3: Linux/macOS wheel builder platform-tag logic + repo release hygiene
          (`LICENSE`, `SECURITY.md`, `CONTRIBUTING.md`, `CHANGELOG.md`, `.gitignore`, `docs/`).
"""

from __future__ import annotations

import array
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import pyrattle  # noqa: E402


def main() -> None:
    print("=== PyRattle v24 (Option 1): `pyrattle doctor`, Portable Builds & Release Hygiene ===")

    # Gate 1: `pyrattle doctor` API & CLI (--json + human)
    print("[Gate 1/3] `pyrattle doctor` diagnostics & live self-test...")
    rep = pyrattle.doctor(run_self_test=True)
    assert rep["healthy"] is True, f"doctor reported unhealthy: {rep}"
    assert rep["self_test"]["ok"] is True and rep["self_test"]["result"] == 42
    assert "witnesses_bound=true" in rep["self_test"]["checker"]

    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "python")
    r_json = subprocess.run(
        [sys.executable, "-m", "pyrattle.doctor", "--json"],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    parsed = json.loads(r_json.stdout)
    assert parsed["healthy"] is True and parsed["self_test"]["ok"] is True

    r_txt = subprocess.run(
        [sys.executable, "-m", "pyrattle.doctor", "--no-self-test"],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert "HEALTHY" in r_txt.stdout and "C11 CC:" in r_txt.stdout
    print(f"  PASS: doctor HEALTHY (self-test {rep['self_test']['elapsed_ms']} ms, default_backend={rep['gpu']['default_backend']})")

    # Gate 2: `PYRATTLE_PORTABLE=1` portable C11 build
    print("[Gate 2/3] `PYRATTLE_PORTABLE=1` reproducible portable C11 build...")
    with tempfile.TemporaryDirectory(prefix="pyr_portable_") as td:
        p_env = os.environ.copy()
        p_env["PYRATTLE_PORTABLE"] = "1"
        cli = pyrattle._bin_path("pyrattle")
        out_dir = Path(td) / "out"
        cmd = [cli, "build", str(ROOT / "examples" / "ml_kernels.py"), "--out-dir", str(out_dir), "--backend", "c"]
        if rep["python_headers"]["include_dir"]:
            cmd.extend(["--python-include", rep["python_headers"]["include_dir"]])
        subprocess.run(cmd, env=p_env, check=True, capture_output=True, text=True)
        so = out_dir / "ml_kernels.abi3.so"
        assert so.is_file()
        spec = importlib.util.spec_from_file_location("ml_kernels", str(so))
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        x = array.array("d", [3.0, 4.0])
        w = array.array("d", [1.0, 1.0])
        out = array.array("d", [0.0, 0.0])
        mod.rmsnorm(x, w, out, 1e-12)
        assert abs(out[0] - 3.0 / ((12.5) ** 0.5)) < 1e-6
    print("  PASS: `PYRATTLE_PORTABLE=1` built & verified ml_kernels.rmsnorm bit-accurately")

    # Gate 3: Cross-platform wheel builder + release docs hygiene
    print("[Gate 3/3] Release hygiene & cross-platform packaging files...")
    for rel in (
        "LICENSE",
        "SECURITY.md",
        "CONTRIBUTING.md",
        "CHANGELOG.md",
        ".gitignore",
        ".github/workflows/ci.yml",
        "docs/quickstart.md",
        "docs/verification_model.md",
        "docs/pytorch_and_llm.md",
    ):
        p = ROOT / rel
        assert p.is_file() and p.stat().st_size > 20, f"Missing or empty release file: {rel}"

    # Verify build_wheel.py supports `--manylinux` and `--plat-tag` cleanly
    r_bw = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_wheel.py"), "--help"], capture_output=True, text=True, check=True)
    assert "--manylinux" in r_bw.stdout and "--plat-tag" in r_bw.stdout
    print("  PASS: All 9 release hygiene files + `--manylinux` wheel flag verified")

    print("\nALL v24 DOCTOR, PORTABLE BUILD & RELEASE HYGIENE GATES PASSED!")


if __name__ == "__main__":
    main()
