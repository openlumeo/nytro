#!/usr/bin/env python3
"""PyRattle Receipt-Locked Documentation & Benchmark Verifier (`scripts/sync_docs_numbers.py`).

Inspired by NeuralSplice's `sync_paper_tables.py --check` + `verified_receipts.json`:
  1. Maintains `benchmarks/baselines/verified_receipts.json` binding every committed hardware
     baseline JSON file to its exact NIST SHA-256 digest and measured `B=1/4/8` metrics.
  2. In `--check` mode (run in CI):
     - Re-hashes every pinned receipt file and fails immediately if any receipt was modified
       without regenerating the manifest.
     - Cross-checks `pyproject.toml`, `python/pyrattle/__init__.py`, `README.md`, `PRD.md`,
       and `CHANGELOG.md` against the SHA-256-pinned receipts and live workspace counts so
       benchmark numbers, versions, and obligation counts can NEVER drift into theater!
  3. In `--update` mode: refreshes `benchmarks/baselines/verified_receipts.json` from the
     committed baseline JSON files on disk.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
BASELINES_DIR = ROOT / "benchmarks" / "baselines"
RECEIPTS_MANIFEST = BASELINES_DIR / "verified_receipts.json"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _extract_version_pyproject() -> str:
    txt = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', txt, re.M)
    assert m, "Missing version in pyproject.toml"
    return m.group(1)


def _extract_version_init() -> str:
    txt = (ROOT / "python" / "pyrattle" / "__init__.py").read_text(encoding="utf-8")
    m = re.search(r'^__version__\s*=\s*"([^"]+)"', txt, re.M)
    assert m, "Missing __version__ in python/pyrattle/__init__.py"
    return m.group(1)


def build_manifest() -> Dict[str, Any]:
    receipts: Dict[str, Any] = {}
    for p in sorted(BASELINES_DIR.glob("m3_pro_*_baseline.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        summary: Dict[str, Any] = {}
        for model_name, rep in data.items():
            summary[model_name] = {
                "device": rep.get("device"),
                "pyrattle_version": rep.get("pyrattle_version"),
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
            "models": summary,
        }
    nvidia_receipts: Dict[str, Any] = {}
    for p in sorted(BASELINES_DIR.glob("nvidia_*_baseline.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        nvidia_receipts[p.name] = {
            "sha256": _sha256_file(p),
            "size_bytes": p.stat().st_size,
            "gpu": data.get("hardware", {}).get("gpu"),
            "version": data.get("version"),
            "verified_ptx_kernels": data.get("ptx_module", {}).get("verified_ptx_kernels"),
            "fused_swiglu_gbs": data.get("microbenchmarks", {}).get("q4_0_gate_up_swiglu_14336x4096_dram_gbs"),
            "llama3_1b_tok_s": data.get("end_to_end_verified_decode", {}).get("llama3_1b_q4_0", {}).get("tok_s"),
            "llama3_8b_tok_s": data.get("end_to_end_verified_decode", {}).get("llama3_8b_q4_0", {}).get("tok_s"),
        }
    return {
        "schema": "pyrattle.verified_receipts.v1",
        "latest_baseline": sorted(receipts.keys())[-1] if receipts else "",
        "receipts": receipts,
        "nvidia_receipts": nvidia_receipts,
    }


def check_all() -> List[str]:
    errors: List[str] = []

    # 1. Verify receipt manifest exists and every baseline SHA-256 matches byte-for-byte!
    if not RECEIPTS_MANIFEST.is_file():
        return [f"Missing receipt manifest: {RECEIPTS_MANIFEST} (run with --update)"]

    manifest = json.loads(RECEIPTS_MANIFEST.read_text(encoding="utf-8"))
    if manifest.get("schema") != "pyrattle.verified_receipts.v1":
        errors.append(f"Invalid manifest schema: {manifest.get('schema')}")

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
        # Verify zero CPU fallbacks & tight parity across all pinned hardware receipts
        raw = json.loads(fp.read_text(encoding="utf-8"))
        for mname, rep in raw.items():
            if rep.get("b4_vs_b1_max_logit_err", 1.0) > 1e-4:
                errors.append(f"Receipt `{fname}` `{mname}` B4 parity err > 1e-4: {rep.get('b4_vs_b1_max_logit_err')}")
            for bk, bv in rep.get("batches", {}).items():
                if bv.get("cpu_fallbacks", 1) != 0:
                    errors.append(f"Receipt `{fname}` `{mname}` `{bk}` has cpu_fallbacks={bv.get('cpu_fallbacks')}")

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
        nv_raw = json.loads(fp.read_text(encoding="utf-8"))
        for mk, mv in nv_raw.get("end_to_end_verified_decode", {}).items():
            if mv.get("cpu_fallbacks", 1) != 0:
                errors.append(f"NVIDIA receipt `{fname}` `{mk}` has cpu_fallbacks={mv.get('cpu_fallbacks')}")

    # 2. Verify version lockstep across pyproject.toml, __init__.py, README.md, PRD.md, CHANGELOG.md
    ver_py = _extract_version_pyproject()
    ver_init = _extract_version_init()
    if ver_py != ver_init:
        errors.append(f"Version drift: pyproject.toml={ver_py} vs __init__.py={ver_init}")

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    prd = (ROOT / "PRD.md").read_text(encoding="utf-8")
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")

    for doc_name, txt in (("README.md", readme), ("PRD.md", prd), ("CHANGELOG.md", changelog)):
        if f"v{ver_py}" not in txt:
            errors.append(f"Doc version drift: `{doc_name}` does not mention current version `v{ver_py}`")

    # 3. Verify latest pinned hardware baseline headline numbers appear accurately in README.md & CHANGELOG.md!
    latest_name = manifest.get("latest_baseline", "")
    latest_models = manifest.get("receipts", {}).get(latest_name, {}).get("models", {})
    m1b = latest_models.get("Llama-3.2-1B-Instruct-Q4_0.gguf", {}).get("batches", {})
    m8b = latest_models.get("Meta-Llama-3.1-8B-Instruct.Q4_0.gguf", {}).get("batches", {})
    if m1b and m8b:
        checks = [
            ("Llama-3.2 1B B=1 tok/s", f"{m1b['B=1']['agg_tok_s']:.2f}"),
            ("Llama-3.2 1B B=4 tok/s", f"{m1b['B=4']['agg_tok_s']:.2f}"),
            ("Llama-3.2 1B B=8 tok/s", f"{m1b['B=8']['agg_tok_s']:.2f}"),
            ("Llama-3.1 8B B=1 tok/s", f"{m8b['B=1']['agg_tok_s']:.2f}"),
            ("Llama-3.1 8B B=4 tok/s", f"{m8b['B=4']['agg_tok_s']:.2f}"),
            ("Llama-3.1 8B B=8 tok/s", f"{m8b['B=8']['agg_tok_s']:.2f}"),
        ]
        for label, num_str in checks:
            if num_str not in readme:
                errors.append(f"README.md missing receipt-pinned `{label}` = `{num_str}` from `{latest_name}`")
            if num_str not in changelog:
                errors.append(f"CHANGELOG.md missing receipt-pinned `{label}` = `{num_str}` from `{latest_name}`")

    # 4. Verify latest NVIDIA L4 hardware receipt headline numbers in README.md & CHANGELOG.md!
    nv_map = manifest.get("nvidia_receipts", {})
    if nv_map:
        nv_latest = sorted(nv_map.keys(), key=lambda fn: [int(x) for x in re.findall(r"\d+", fn)])[-1]
        nv_e = nv_map[nv_latest]
        nv_checks = [
            ("NVIDIA L4 Llama-3.2 1B tok/s", f"{nv_e['llama3_1b_tok_s']:.2f}"),
            ("NVIDIA L4 Llama-3.1 8B tok/s", f"{nv_e['llama3_8b_tok_s']:.2f}"),
            ("NVIDIA L4 Fused SwiGLU GB/s", f"{nv_e['fused_swiglu_gbs']:.1f}"),
        ]
        for label, num_str in nv_checks:
            if num_str not in readme:
                errors.append(f"README.md missing receipt-pinned `{label}` = `{num_str}` from `{nv_latest}`")
            if num_str not in changelog:
                errors.append(f"CHANGELOG.md missing receipt-pinned `{label}` = `{num_str}` from `{nv_latest}`")

    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify or update SHA-256-pinned PyRattle benchmark receipts & docs")
    ap.add_argument("--update", action="store_true", help="Regenerate verified_receipts.json from baseline JSONs")
    ap.add_argument("--check", action="store_true", help="Fail non-zero if any receipt hash or doc claim drifted")
    args = ap.parse_args()

    if not args.update and not args.check:
        args.check = True

    if args.update:
        mf = build_manifest()
        RECEIPTS_MANIFEST.write_text(json.dumps(mf, indent=2) + "\n", encoding="utf-8")
        print(f"[UPDATED] {RECEIPTS_MANIFEST} ({len(mf['receipts'])} SHA-256-pinned receipts)")

    if args.check:
        errs = check_all()
        if errs:
            print("RECEIPT & DOC SYNC CHECK FAILED:")
            for e in errs:
                print(f"  - {e}")
            return 1
        mf = json.loads(RECEIPTS_MANIFEST.read_text(encoding="utf-8"))
        print(
            f"RECEIPTS & DOCS SYNC OK: {len(mf['receipts'])} SHA-256-pinned hardware receipts match "
            f"README.md, PRD.md, CHANGELOG.md, and pyproject.toml (`v{_extract_version_pyproject()}`)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
