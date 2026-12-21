#!/usr/bin/env python3
"""PyRattle v28: PyPI Packaging (`sdist` + `METADATA 2.1`), `pyrattle diff-proofs` & GitHub CI Audit.

Verifies:
  Gate 1: Deterministic PEP 625 `sdist` (`scripts/build_sdist.py`) + PyPI `METADATA 2.1`
          classifiers/URLs/extras/bundled `LICENSE` in wheel (`scripts/build_wheel.py`).
  Gate 2: `pyrattle diff-proofs` (`pyrattle.ci_tools`) verifies clean `@verified` modules
          with Z3 SMT + emits PR Markdown summary, and exits non-zero on OOB code.
  Gate 3: GitHub CI (`ci.yml`), multi-OS PyPI release (`release.yml`), reusable `action.yml`,
          issue/PR templates, `CODE_OF_CONDUCT.md`, and transparent TCB boundary docs.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))


def test_gate1_pypi_sdist_and_wheel(tmp: Path) -> None:
    print("[Gate 1/3] PyPI `METADATA 2.1`, bundled `LICENSE` & deterministic `sdist`...")
    out_dir = tmp / "dist"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "build_sdist.py"), "--out-dir", str(out_dir)], check=True)
    sdists = list(out_dir.glob("pyrattle-*.tar.gz"))
    assert len(sdists) == 1, f"Expected 1 sdist, got {sdists}"
    with tarfile.open(sdists[0], "r:gz") as tf:
        names = tf.getnames()
        assert any(n.endswith("/PKG-INFO") for n in names), "Missing PKG-INFO in sdist"
        assert any(n.endswith("/pyproject.toml") for n in names), "Missing pyproject.toml in sdist"
        assert any(n.endswith("/Cargo.toml") for n in names), "Missing Cargo.toml in sdist"
        assert any(n.endswith("/LICENSE") for n in names), "Missing LICENSE in sdist"
        assert any(n.endswith("/action.yml") for n in names), "Missing action.yml in sdist"
        for forbidden in ("/target/", "/.git/", "/__pycache__/", "/.venv_torch/"):
            assert not any(forbidden in n for n in names), f"Forbidden path leaked into sdist: {forbidden}"
        pkg_info = tf.extractfile([n for n in names if n.endswith("/PKG-INFO")][0]).read().decode("utf-8")
        assert "Metadata-Version: 2.1" in pkg_info and "Description-Content-Type: text/markdown" in pkg_info

    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "build_wheel.py"), "--skip-cargo", "--portable", "--out-dir", str(out_dir)],
        check=True,
    )
    wheels = list(out_dir.glob("pyrattle-*.whl"))
    assert len(wheels) == 1, f"Expected 1 wheel, got {wheels}"
    with zipfile.ZipFile(wheels[0], "r") as zf:
        wnames = set(zf.namelist())
        dist_info = [n.split("/")[0] for n in wnames if n.endswith(".dist-info/METADATA")][0]
        meta = zf.read(f"{dist_info}/METADATA").decode("utf-8")
        for req_hdr in (
            "Metadata-Version: 2.1",
            "Classifier: Topic :: Security",
            "Project-URL: Repository,",
            "Keywords:",
            "Provides-Extra: torch",
            "Description-Content-Type: text/markdown",
        ):
            assert req_hdr in meta, f"Missing PyPI METADATA header: {req_hdr}"
        assert f"{dist_info}/LICENSE" in wnames and f"{dist_info}/licenses/LICENSE" in wnames
        assert "pyrattle/ci_tools.py" in wnames
    print(f"  PASS: sdist ({sdists[0].stat().st_size / 1024:.1f} KiB) & PyPI METADATA 2.1 wheel verified")


def test_gate2_diff_proofs(tmp: Path) -> None:
    print("[Gate 2/3] `pyrattle diff-proofs` PR Markdown & JSON proof-diff gate...")
    md_out = tmp / "step_summary.md"
    env = {"PYTHONPATH": str(ROOT / "python"), **dict(__import__("os").environ)}
    r_ok = subprocess.run(
        [
            sys.executable,
            "-m",
            "pyrattle.ci_tools",
            str(ROOT / "examples" / "ml_kernels.py"),
            str(ROOT / "examples" / "verified_v11_expressiveness.py"),
            "--smt",
            "--json",
            "--markdown",
            str(md_out),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    rep = json.loads(r_ok.stdout)
    assert rep["ok"] is True and rep["passed"] == 2 and rep["total_obligations"] >= 40, f"Bad diff-proofs: {rep}"
    md_txt = md_out.read_text(encoding="utf-8")
    assert "PyRattle Proof-Diff Summary" in md_txt and "| File | Status |" in md_txt

    # Negative check: buggy OOB file MUST fail `diff-proofs` with non-zero exit code!
    bad_py = tmp / "bad_pr_kernel.py"
    bad_py.write_text(
        "from pyrattle import verified, requires, Slice, f64\n"
        "@verified\n"
        "def bad_oob(a: Slice[f64]) -> f64:\n"
        "    requires(len(a) >= 1)\n"
        "    s: f64 = 0.0\n"
        "    for i in range(0, len(a)):\n"
        "        s += a[i + 1]\n"
        "    return s\n",
        encoding="utf-8",
    )
    r_bad = subprocess.run(
        [sys.executable, "-m", "pyrattle.ci_tools", str(bad_py), "--json"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert r_bad.returncode == 1, f"Expected non-zero exit on OOB file, got {r_bad.returncode}"
    bad_rep = json.loads(r_bad.stdout)
    assert bad_rep["ok"] is False and bad_rep["failed"] == 1
    print(
        f"  PASS: `pyrattle diff-proofs` verified 2/2 modules ({rep['total_obligations']} obligations, "
        f"smt={rep['smt_solver']}) & rejected buggy PR kernel"
    )


def test_gate3_github_workflows_and_docs() -> None:
    print("[Gate 3/3] GitHub CI/Release workflows, composite `action.yml` & repo hygiene...")
    ci_yml = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    for tok in ("macos-14", "ubuntu-latest", "abi3-python-matrix", '"3.9"', '"3.11"', '"3.13"', "--require-smt", "PYRATTLE_PORTABLE=1"):
        assert tok in ci_yml, f"Missing `{tok}` in ci.yml"

    rel_yml = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    for tok in ("manylinux_2_28_", "macosx_11_0_arm64", "build_sdist.py", "gh-action-pypi-publish", "attestations: true", "SHA256SUMS.txt"):
        assert tok in rel_yml, f"Missing `{tok}` in release.yml"

    act_yml = (ROOT / "action.yml").read_text(encoding="utf-8")
    assert "pyrattle diff-proofs" in act_yml and "GITHUB_STEP_SUMMARY" in act_yml

    for rel_path in (
        ".github/ISSUE_TEMPLATE/bug_report.md",
        ".github/ISSUE_TEMPLATE/feature_request.md",
        ".github/PULL_REQUEST_TEMPLATE.md",
        "CODE_OF_CONDUCT.md",
        "CONTRIBUTING.md",
        "SECURITY.md",
        "LICENSE",
    ):
        assert (ROOT / rel_path).is_file(), f"Missing repo hygiene file: {rel_path}"

    vm_doc = (ROOT / "docs" / "verification_model.md").read_text(encoding="utf-8")
    assert "Explicit Trust Boundary" in vm_doc and "pyr_vec_expf" in vm_doc
    print("  PASS: `ci.yml`, `release.yml`, `action.yml`, issue/PR templates, CoC & TCB boundary docs verified")


def main() -> None:
    print("=== PyRattle v28: PyPI Packaging, `diff-proofs` & GitHub CI Audit ===")
    with tempfile.TemporaryDirectory(prefix="pyrattle_v28_pypi_ci_") as td:
        tmp = Path(td)
        test_gate1_pypi_sdist_and_wheel(tmp)
        test_gate2_diff_proofs(tmp)
        test_gate3_github_workflows_and_docs()
    print("\nALL v28 GITHUB / PYPI / CI PACKAGING GATES PASSED!")


if __name__ == "__main__":
    main()
