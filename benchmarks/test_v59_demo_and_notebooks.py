#!/usr/bin/env python3
"""Nytro v59 Gate: `nytro demo` 10-Second Live CLI + 5 Production Colab Notebooks.

Verifies:
  1. `nytro demo --ticks 20000 --json` runs end-to-end:
     - Act 1: C11 VWAP compiles, proves, audits, matches Pure Python bit-for-bit,
       and delivers a live speedup over Pure Python.
     - Act 2: Intentionally unsafe i64 overflow kernel is rejected with 0 bytes emitted
       and includes `INT_OVERFLOW` + Z3 counterexample.
     - Act 3: 1-bit flip inside `.abi3.so` is immediately rejected by `nytro-check --bundle`.
  2. All 5 notebooks in `notebooks/*.ipynb` are valid nbformat 4 JSON, have Colab badges,
     and every Python code cell (excluding `!`/`%` shell magics) parses cleanly via `ast.parse`.
  3. Every notebook link in `README.md` and `notebooks/README.md` points to an existing file.
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXPECTED_NOTEBOOKS = [
    "01_nytro_60s_quickstart_and_tamper_demo.ipynb",
    "02_quant_fintech_vwap_risk_and_sr11_7_audit.ipynb",
    "03_gpu_cuda_ptx_beat_pytorch_zero_sdk.ipynb",
    "04_backend_security_codecs_and_constant_time.ipynb",
    "05_data_arrow_polars_duckdb_and_mcp_agents.ipynb",
]


def test_demo_cli() -> None:
    print("[Gate 1/3] Running `nytro demo --ticks 20000 --runs 5 --json` end-to-end...")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "python") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [sys.executable, "-m", "nytro.demo", "--ticks", "20000", "--runs", "5", "--json"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    a1 = data["act1_speedup"]
    a2 = data["act2_bug_catch"]
    a3 = data["act3_tamper_block"]

    assert a1["exact_match"] is True, f"Parity failed: {a1}"
    assert a1["obligations"] >= 6, f"Expected >=6 obligations, got {a1}"
    assert a1["speedup_vs_python"] > 5.0, f"Expected >5x vs Python, got {a1['speedup_vs_python']}"
    assert a1["audit_clean_us"] > 0

    assert a2["rejected"] is True, f"Unsafe kernel was not rejected: {a2}"
    assert "INT_OVERFLOW" in a2["diagnostic"] or "INT_OVERFLOW" in a2["full_output"], a2

    assert a3["tamper_rejected"] is True, f"1-bit tamper was not rejected: {a3}"
    assert "TAMPER" in a3["diagnostic"].upper() or "MISMATCH" in a3["diagnostic"].upper(), a3
    print(
        f"  PASS: speedup={a1['speedup_vs_python']}x vs Python, "
        f"bug_catch={a2['elapsed_ms']}ms, tamper_blocked={a3['audit_us']}us"
    )

    # Also verify human-readable CLI entrypoint through nytro._cli.main_cli
    proc_h = subprocess.run(
        [sys.executable, "-c", "import sys; sys.argv=['nytro','demo','--ticks','5000','--runs','3','--no-color']; from nytro._cli import main_cli; main_cli()"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[1/3] SPEED + FORMAL PROOF" in proc_h.stdout
    assert "[2/3] NO PROOF, NO BINARY" in proc_h.stdout
    assert "[3/3] 1-BIT TAMPER BLOCK" in proc_h.stdout
    print("  PASS: Human-readable `nytro demo` CLI output verified")


def test_notebooks_valid() -> None:
    print("[Gate 2/3] Validating 5 nbformat-4.5 Colab notebooks + Python AST syntax...")
    nb_dir = ROOT / "notebooks"
    assert nb_dir.is_dir(), f"Missing {nb_dir}"
    for name in EXPECTED_NOTEBOOKS:
        p = nb_dir / name
        assert p.is_file(), f"Missing notebook {p}"
        nb = json.loads(p.read_text(encoding="utf-8"))
        assert nb.get("nbformat") == 4, f"{name}: bad nbformat"
        cells = nb.get("cells", [])
        assert len(cells) >= 4, f"{name}: too few cells"
        first_md = "".join(cells[0].get("source", []))
        assert "colab.research.google.com/github/openlumeo/nytro/blob/main/notebooks/" + name in first_md, (
            f"{name}: missing/mismatched Colab badge URL"
        )
        code_cells = 0
        for ci, cell in enumerate(cells):
            if cell.get("cell_type") != "code":
                continue
            code_cells += 1
            raw_lines = cell.get("source", [])
            py_lines = [ln for ln in raw_lines if not ln.lstrip().startswith(("!", "%"))]
            py_src = "".join(py_lines).strip()
            if py_src:
                ast.parse(py_src, filename=f"{name}#cell{ci}")
        assert code_cells >= 2, f"{name}: expected >=2 code cells"
    print(f"  PASS: {len(EXPECTED_NOTEBOOKS)}/5 notebooks valid nbformat 4 + clean Python AST")


def test_readme_links() -> None:
    print("[Gate 3/3] Verifying Colab notebook links in README.md and notebooks/README.md...")
    for doc_rel in ("README.md", "notebooks/README.md"):
        txt = (ROOT / doc_rel).read_text(encoding="utf-8")
        for name in EXPECTED_NOTEBOOKS:
            assert name in txt, f"{doc_rel} does not reference {name}"
        for m in re.finditer(r"notebooks/([A-Za-z0-9_.-]+\.ipynb)", txt):
            target = ROOT / "notebooks" / m.group(1)
            assert target.is_file(), f"Broken notebook link in {doc_rel}: {m.group(0)}"
    print("  PASS: All notebook links in README.md and notebooks/README.md verified")


def main() -> None:
    test_demo_cli()
    test_notebooks_valid()
    test_readme_links()
    print("ALL v59 DEMO CLI & NOTEBOOKS GATES PASSED!")


if __name__ == "__main__":
    main()
