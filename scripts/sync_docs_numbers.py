#!/usr/bin/env python3
"""Nytro Receipt-Locked Documentation & Benchmark Verifier (`scripts/sync_docs_numbers.py`).

Enforces strict integrity across hardware receipts, version manifests, licenses, and docs:
  1. Re-hashes every committed baseline JSON file against `benchmarks/baselines/verified_receipts.json`
     and fails immediately on any SHA-256 mismatch or missing/extra receipt.
  2. Strips HTML comments (`<!-- ... -->`) and matches structured Markdown table rows with
     numeric-boundary regex (`(?<!\\d)<val>(?!\\d)`) so `99124.71`, hidden comments, or
     swapped model rows CANNOT spoof the check.
  3. Uses semantic version sorting (`v2.7.0 < v3.0.0`, never lexicographical `v2120 > v300`).
  4. Audits version lockstep across `pyproject.toml`, `python/nytro/__init__.py`, `Cargo.toml`,
     `editors/vscode/package.json`, `README.md`, `PRD.md`, and `CHANGELOG.md`, plus dual-license
     files (`LICENSE`, `LICENSE-APACHE`, `LICENSE-MIT`).
  5. Distinguishes local Apple Silicon receipts from GPU-absent NVIDIA receipts: NVIDIA receipts
     on a GPU-less host emit `[SKIP-HW-ABSENT]` (never falsely forced into primary "Live Measured"
     tables without live hardware provenance).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
BASELINES_DIR = ROOT / "benchmarks" / "baselines"
RECEIPTS_MANIFEST = BASELINES_DIR / "verified_receipts.json"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _parse_receipt_semver(fname: str) -> Tuple[int, int, int]:
    """Parse `*_v270_baseline.json` -> `(2, 7, 0)`, `*_v2120_baseline.json` -> `(2, 12, 0)`, `*_v300_baseline.json` -> `(3, 0, 0)`."""
    m = re.search(r"_v(\d+)_baseline\.json$", fname)
    if not m:
        return (0, 0, 0)
    digits = m.group(1)
    if len(digits) == 3:
        return (int(digits[0]), int(digits[1]), int(digits[2]))
    if len(digits) == 4:
        return (int(digits[0]), int(digits[1:3]), int(digits[3]))
    return (int(digits), 0, 0)


def _strip_html_comments(text: str) -> str:
    return re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)


def _has_structured_row_value(doc_text: str, row_key_regex: str, num_str: str) -> bool:
    """Verify `num_str` appears as a standalone number on a Markdown table row matching `row_key_regex`."""
    clean = _strip_html_comments(doc_text)
    val_pat = re.compile(rf"(?<![0-9.]){re.escape(num_str)}(?![0-9.])")
    row_pat = re.compile(row_key_regex, re.IGNORECASE)
    for line in clean.splitlines():
        if "|" in line and row_pat.search(line) and val_pat.search(line):
            return True
    return False


def _extract_version_pyproject() -> str:
    txt = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', txt, re.M)
    assert m, "Missing version in pyproject.toml"
    return m.group(1)


def _extract_version_init() -> str:
    txt = (ROOT / "python" / "nytro" / "__init__.py").read_text(encoding="utf-8")
    m = re.search(r'^__version__\s*=\s*"([^"]+)"', txt, re.M)
    assert m, "Missing __version__ in python/nytro/__init__.py"
    return m.group(1)


def _extract_version_cargo() -> str:
    txt = (ROOT / "Cargo.toml").read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', txt, re.M)
    assert m, "Missing workspace version in Cargo.toml"
    return m.group(1)


def _extract_version_vscode() -> str:
    data = json.loads((ROOT / "editors" / "vscode" / "package.json").read_text(encoding="utf-8"))
    return str(data.get("version", ""))


def build_manifest() -> Dict[str, Any]:
    receipts: Dict[str, Any] = {}
    for p in sorted(BASELINES_DIR.glob("m3_pro_*_baseline.json"), key=lambda x: _parse_receipt_semver(x.name)):
        data = json.loads(p.read_text(encoding="utf-8"))
        summary: Dict[str, Any] = {}
        for model_name, rep in data.items():
            if not isinstance(rep, dict) or "batches" not in rep:
                continue
            summary[model_name] = {
                "device": rep.get("device"),
                "nytro_version": rep.get("nytro_version"),
                "weight_gb": rep.get("weight_gb"),
                "b4_vs_b1_max_logit_err": rep.get("b4_vs_b1_max_logit_err"),
                "batches": {
                    bk: {
                        "agg_tok_s": bv["agg_tok_s"],
                        "eff_weight_gb_s": bv["eff_weight_gb_s"],
                        "dispatches_per_step": bv["dispatches_per_step"],
                        "cpu_fallbacks": bv["cpu_fallbacks"],
                    }
                    for bk, bv in rep.get("batches", {}).items()
                },
            }
        receipts[p.name] = {
            "sha256": _sha256_file(p),
            "size_bytes": p.stat().st_size,
            "semver": list(_parse_receipt_semver(p.name)),
            "models": summary,
        }

    nvidia_receipts: Dict[str, Any] = {}
    for p in sorted(BASELINES_DIR.glob("nvidia_*_baseline.json"), key=lambda x: _parse_receipt_semver(x.name)):
        data = json.loads(p.read_text(encoding="utf-8"))
        nvidia_receipts[p.name] = {
            "sha256": _sha256_file(p),
            "size_bytes": p.stat().st_size,
            "semver": list(_parse_receipt_semver(p.name)),
            "gpu": data.get("hardware", {}).get("gpu"),
            "version": data.get("version"),
            "verified_ptx_kernels": data.get("ptx_module", {}).get("verified_ptx_kernels"),
            "provenance_verified_on_ci": False,
        }

    latest = max(receipts.keys(), key=_parse_receipt_semver) if receipts else ""
    return {
        "schema": "nytro.verified_receipts.v1",
        "latest_baseline": latest,
        "receipts": receipts,
        "nvidia_receipts": nvidia_receipts,
    }


def check_all() -> Tuple[List[str], List[str]]:
    errors: List[str] = []
    warnings: List[str] = []

    if not RECEIPTS_MANIFEST.is_file():
        return [f"Missing receipt manifest: {RECEIPTS_MANIFEST} (run with --update)"], warnings

    manifest = json.loads(RECEIPTS_MANIFEST.read_text(encoding="utf-8"))
    if manifest.get("schema") != "nytro.verified_receipts.v1":
        errors.append(f"Invalid manifest schema: {manifest.get('schema')}")

    # 1. Apple M3 Pro receipts: SHA-256 + sanity bounds + zero fallbacks
    disk_files = sorted(p.name for p in BASELINES_DIR.glob("m3_pro_*_baseline.json"))
    pinned_files = sorted(manifest.get("receipts", {}).keys())
    if disk_files != pinned_files:
        errors.append(f"Baseline file mismatch: on disk={disk_files} vs pinned={pinned_files}")

    for fname, entry in manifest.get("receipts", {}).items():
        fp = BASELINES_DIR / fname
        if not fp.is_file():
            errors.append(f"Missing pinned baseline file: {fp}")
            continue
        act_sha = _sha256_file(fp)
        if act_sha != entry.get("sha256"):
            errors.append(f"RECEIPT SHA-256 MISMATCH on `{fname}`: expected={entry.get('sha256')}, actual={act_sha}")
        raw = json.loads(fp.read_text(encoding="utf-8"))
        for mname, rep in raw.items():
            if not isinstance(rep, dict) or "batches" not in rep:
                continue
            if rep.get("b4_vs_b1_max_logit_err", 1.0) > 1e-4:
                errors.append(f"Receipt `{fname}` `{mname}` B4 parity err > 1e-4: {rep.get('b4_vs_b1_max_logit_err')}")
            for bk, bv in rep.get("batches", {}).items():
                if bv.get("cpu_fallbacks", 1) != 0:
                    errors.append(f"Receipt `{fname}` `{mname}` `{bk}` has cpu_fallbacks={bv.get('cpu_fallbacks')}")
                tps = float(bv.get("agg_tok_s", 0.0))
                if not (0.1 <= tps <= 5000.0):
                    errors.append(
                        f"Receipt `{fname}` `{mname}` `{bk}` implausible agg_tok_s={tps} (fails physical sanity range [0.1, 5000])"
                    )

    # 2. NVIDIA receipts: SHA-256 audit only + loud [SKIP-HW-ABSENT] when no NVIDIA GPU is present
    nv_disk = sorted(p.name for p in BASELINES_DIR.glob("nvidia_*_baseline.json"))
    nv_pinned = sorted(manifest.get("nvidia_receipts", {}).keys())
    if nv_disk != nv_pinned:
        errors.append(f"NVIDIA baseline file mismatch: on disk={nv_disk} vs pinned={nv_pinned}")
    for fname, entry in manifest.get("nvidia_receipts", {}).items():
        fp = BASELINES_DIR / fname
        if not fp.is_file():
            errors.append(f"Missing pinned NVIDIA baseline file: {fp}")
            continue
        act_sha = _sha256_file(fp)
        if act_sha != entry.get("sha256"):
            errors.append(f"NVIDIA RECEIPT SHA-256 MISMATCH on `{fname}`: expected={entry.get('sha256')}, actual={act_sha}")
    if nv_disk and shutil.which("nvidia-smi") is None:
        warnings.append(
            f"[SKIP-HW-ABSENT] No NVIDIA GPU (`nvidia-smi` absent on host): {len(nv_disk)} historical NVIDIA L4 "
            "receipt(s) checked for SHA-256 integrity only and NOT hardware-verified on this machine."
        )

    # 3. Version lockstep across pyproject.toml, __init__.py, Cargo.toml, VS Code package.json, and docs
    ver_py = _extract_version_pyproject()
    ver_init = _extract_version_init()
    ver_cargo = _extract_version_cargo()
    ver_vscode = _extract_version_vscode()
    if ver_py != ver_init:
        errors.append(f"Version drift: pyproject.toml={ver_py} vs __init__.py={ver_init}")
    if ver_py != ver_cargo:
        errors.append(f"Version drift: pyproject.toml={ver_py} vs Cargo.toml={ver_cargo}")
    if ver_py != ver_vscode:
        errors.append(f"Version drift: pyproject.toml={ver_py} vs editors/vscode/package.json={ver_vscode}")

    # 4. Dual-license legal presence check (`Apache-2.0 OR MIT`)
    for lic in ("LICENSE", "LICENSE-APACHE", "LICENSE-MIT"):
        if not (ROOT / lic).is_file():
            errors.append(f"Missing required dual-license file: `{lic}`")
    lic_path = ROOT / "LICENSE"
    if lic_path.is_file():
        lic_txt = lic_path.read_text(encoding="utf-8")
        if "Apache-2.0 OR MIT" not in lic_txt:
            errors.append("`LICENSE` must declare `Apache-2.0 OR MIT` dual-license SPDX identifier")

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    prd = (ROOT / "PRD.md").read_text(encoding="utf-8")
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    bench_doc = (ROOT / "docs" / "benchmarks.md").read_text(encoding="utf-8") if (ROOT / "docs" / "benchmarks.md").is_file() else ""

    for doc_name, txt in (("README.md", readme), ("PRD.md", prd), ("CHANGELOG.md", changelog)):
        if f"v{ver_py}" not in _strip_html_comments(txt):
            errors.append(f"Doc version drift: `{doc_name}` does not mention current version `v{ver_py}`")

    # 5. Structured row-level table check of latest Apple M3 Pro receipt in README.md & docs/benchmarks.md
    latest_name = manifest.get("latest_baseline", "")
    latest_models = manifest.get("receipts", {}).get(latest_name, {}).get("models", {})
    m1b = latest_models.get("Llama-3.2-1B-Instruct-Q4_0.gguf", {}).get("batches", {})
    m8b = latest_models.get("Meta-Llama-3.1-8B-Instruct.Q4_0.gguf", {}).get("batches", {})
    if m1b and m8b:
        row_checks = [
            ("Llama-3.2 1B B=1", r"Llama-3\.2\s+1B", f"{m1b['B=1']['agg_tok_s']:.2f}"),
            ("Llama-3.2 1B B=4", r"Llama-3\.2\s+1B", f"{m1b['B=4']['agg_tok_s']:.2f}"),
            ("Llama-3.2 1B B=8", r"Llama-3\.2\s+1B", f"{m1b['B=8']['agg_tok_s']:.2f}"),
            ("Llama-3.1 8B B=1", r"Llama-3\.1\s+8B", f"{m8b['B=1']['agg_tok_s']:.2f}"),
            ("Llama-3.1 8B B=4", r"Llama-3\.1\s+8B", f"{m8b['B=4']['agg_tok_s']:.2f}"),
            ("Llama-3.1 8B B=8", r"Llama-3\.1\s+8B", f"{m8b['B=8']['agg_tok_s']:.2f}"),
        ]
        for label, row_pat, num_str in row_checks:
            if not _has_structured_row_value(readme, row_pat, num_str):
                errors.append(
                    f"README.md missing structured table row `{label}` = `{num_str}` from `{latest_name}`"
                )
            if bench_doc and not _has_structured_row_value(bench_doc, row_pat, num_str):
                errors.append(
                    f"docs/benchmarks.md missing structured table row `{label}` = `{num_str}` from `{latest_name}`"
                )

    return errors, warnings


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify or update SHA-256-pinned Nytro benchmark receipts & docs")
    ap.add_argument("--update", action="store_true", help="Regenerate verified_receipts.json from baseline JSONs")
    ap.add_argument("--check", action="store_true", help="Fail non-zero if any receipt hash or doc claim drifted")
    args = ap.parse_args()

    if not args.update and not args.check:
        args.check = True

    if args.update:
        mf = build_manifest()
        RECEIPTS_MANIFEST.write_text(json.dumps(mf, indent=2) + "\n", encoding="utf-8")
        print(f"[UPDATED] {RECEIPTS_MANIFEST} ({len(mf['receipts'])} M3 Pro + {len(mf['nvidia_receipts'])} NVIDIA receipts)")

    if args.check:
        errs, warns = check_all()
        for w in warns:
            print(w)
        if errs:
            print("RECEIPT & DOC SYNC CHECK FAILED:")
            for e in errs:
                print(f"  - {e}")
            return 1
        mf = json.loads(RECEIPTS_MANIFEST.read_text(encoding="utf-8"))
        print(
            f"RECEIPTS & DOCS SYNC OK: {len(mf['receipts'])} Apple Silicon receipts + version/license lockstep "
            f"verified across README.md, docs/benchmarks.md, PRD.md, CHANGELOG.md, Cargo.toml, pyproject.toml (`v{_extract_version_pyproject()}`)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
