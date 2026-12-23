"""1-Command Model-Risk & Compliance Audit Dossier Generator (`pyrattle audit-report`).

Independently audits compiled PyRattle kernel bundles (`.pyvir`, `.pyrcert`, optional `.smt2`,
optional `.abi3.so` + bundle manifest) using the zero-dependency `pyrattle-check` TCB and
emits a structured Markdown or JSON compliance dossier (suitable for SR 11-7 / internal
model-risk validation / CI release attachments).
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import hmac
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pyrattle


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _parse_pyvir_contracts(pyvir_text: str) -> List[Dict[str, Any]]:
    funcs: List[Dict[str, Any]] = []
    cur: Optional[Dict[str, Any]] = None
    for raw in pyvir_text.splitlines():
        line = raw.strip()
        if line.startswith("fn "):
            m = re.match(r"^fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\((.*)\)\s*->\s*(.+?)\s*\{?$", line)
            if m:
                cur = {
                    "name": m.group(1),
                    "signature": f"{m.group(1)}({m.group(2)}) -> {m.group(3)}",
                    "requires": [],
                    "ensures": [],
                }
                funcs.append(cur)
        elif cur is not None:
            if line.startswith("requires "):
                cur["requires"].append(line[len("requires "):])
            elif line.startswith("ensures "):
                cur["ensures"].append(line[len("ensures "):])
    return funcs


def _parse_cert_rules(cert_text: str) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for raw in cert_text.splitlines():
        line = raw.strip()
        if line.startswith("RULE "):
            parts = line.split()
            if len(parts) >= 2:
                rule = parts[1]
                counts[rule] = counts.get(rule, 0) + 1
    return dict(sorted(counts.items()))


def generate_audit_report(
    target: str,
    *,
    require_smt: bool = False,
    require_strict_fp: bool = False,
    smt_solver: str = "z3",
) -> Dict[str, Any]:
    """Audit a compiled bundle prefix (e.g. `build/finance_engine`), `.pyrcert`, or directory."""
    tp = Path(target)
    if tp.is_dir():
        certs = sorted(tp.glob("*.pyrcert"))
        if not certs:
            raise FileNotFoundError(f"No .pyrcert files found in directory `{tp}`")
        stems = [c.with_suffix("") for c in certs]
    elif tp.suffix == ".pyrcert":
        stems = [tp.with_suffix("")]
    else:
        stems = [tp]

    checker = pyrattle._bin_path("pyrattle-check")
    z3_path = shutil.which(smt_solver)
    z3_ver = ""
    if z3_path:
        rv = subprocess.run([z3_path, "--version"], capture_output=True, text=True)
        z3_ver = (rv.stdout or rv.stderr).strip().splitlines()[0] if (rv.stdout or rv.stderr).strip() else ""

    modules: List[Dict[str, Any]] = []
    all_ok = True

    for stem in stems:
        cert_p = Path(f"{stem}.pyrcert")
        pyvir_p = Path(f"{stem}.pyvir")
        smt_p = Path(f"{stem}.smt2")
        so_p = Path(f"{stem}.abi3.so")
        bundle_p = Path(f"{stem}.bundle.json")

        if not cert_p.is_file() or not pyvir_p.is_file():
            raise FileNotFoundError(f"Missing `{cert_p}` or `{pyvir_p}`")

        # 1. Independent zero-dep TCB check (+ optional external Z3 SMT replay)
        cmd = [checker, str(cert_p), "--pyvir", str(pyvir_p)]
        smt_checked = False
        if smt_p.is_file() and (require_smt or z3_path):
            cmd.extend(["--smt", str(smt_p)])
            if z3_path:
                cmd.extend(["--smt-solver", z3_path])
            if require_smt:
                cmd.append("--require-external")
            smt_checked = True

        r_chk = subprocess.run(cmd, capture_output=True, text=True)
        tcb_ok = (
            r_chk.returncode == 0
            and "VERIFIED OK" in r_chk.stdout
            and "witnesses_bound=true" in r_chk.stdout
        )
        if require_smt and "EXTERNAL_SMT OK" not in r_chk.stdout:
            tcb_ok = False

        # 2. Optional bundle binary tamper check
        bundle_ok: Optional[bool] = None
        bundle_msg = ""
        if bundle_p.is_file():
            r_bun = subprocess.run([checker, "--bundle", str(bundle_p)], capture_output=True, text=True)
            bundle_ok = r_bun.returncode == 0 and "BUNDLE VERIFIED OK" in r_bun.stdout
            bundle_msg = (r_bun.stdout or r_bun.stderr).strip()
            if not bundle_ok:
                tcb_ok = False

        # 2b. Optional .abi3.so.sha256 sidecar constant-time tamper check
        so_sha_p = Path(f"{stem}.abi3.so.sha256")
        so_sidecar_ok: Optional[bool] = None
        if so_p.is_file() and so_sha_p.is_file():
            exp_so = so_sha_p.read_text(encoding="utf-8").strip().split()[0]
            act_so = _sha256_file(so_p)
            so_sidecar_ok = hmac.compare_digest(exp_so, act_so)
            if not so_sidecar_ok:
                tcb_ok = False

        # 3. Parse contracts & rule inventory
        pyvir_txt = pyvir_p.read_text(encoding="utf-8")
        cert_txt = cert_p.read_text(encoding="utf-8")
        funcs = _parse_pyvir_contracts(pyvir_txt)
        rules = _parse_cert_rules(cert_txt)
        strict_fp_compliant = rules.get("FLOAT_REASSOC_HIGHAM", 0) == 0
        if require_strict_fp and not strict_fp_compliant:
            tcb_ok = False

        if not tcb_ok:
            all_ok = False

        mod_entry: Dict[str, Any] = {
            "module": stem.name,
            "verified_ok": tcb_ok,
            "strict_fp_compliant": strict_fp_compliant,
            "tcb_output": (r_chk.stdout or r_chk.stderr).strip(),
            "smt_checked": smt_checked,
            "bundle_verified": bundle_ok,
            "so_sidecar_verified": so_sidecar_ok,
            "bundle_output": bundle_msg,
            "artifacts": {
                "pyvir_sha256": _sha256_file(pyvir_p),
                "pyrcert_sha256": _sha256_file(cert_p),
                "smt2_sha256": _sha256_file(smt_p) if smt_p.is_file() else None,
                "abi3_so_sha256": _sha256_file(so_p) if so_p.is_file() else None,
                "abi3_so_bytes": so_p.stat().st_size if so_p.is_file() else None,
            },
            "total_obligations": sum(rules.values()),
            "rule_counts": rules,
            "functions": funcs,
        }
        modules.append(mod_entry)

    return {
        "schema": "pyrattle.audit_dossier.v1",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pyrattle_version": pyrattle.__version__,
        "checker_binary": os.path.basename(checker),
        "smt_solver": z3_ver or ("unavailable" if not z3_path else smt_solver),
        "overall_status": "PASS" if all_ok else "FAIL",
        "trust_boundary": {
            "proved_on_pyvir": "Memory bounds, i64 overflow, shift UB, float domains & FP_FINITE, WHILE_TERM, PAR/GPU_RACE_FREE, CONSTANT_TIME, postconditions",
            "lowering_assurance": "4-way differential fuzzing (PyVIR VM == C11 == Rust == Metal) + optional TCB-bound PyVIR->C11 TV",
            "out_of_scope": "Outer Python orchestration / HTTP serving shell",
        },
        "modules": modules,
    }


def render_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = [
        f"# PyRattle Model-Risk & Compliance Audit Dossier (`v{report['pyrattle_version']}`)",
        "",
        f"- **Overall Verdict:** **{report['overall_status']}**",
        f"- **Generated (UTC):** `{report['generated_utc']}`",
        f"- **Independent TCB Checker:** `{report['checker_binary']}` (zero external crate deps)",
        f"- **External SMT Solver:** `{report['smt_solver']}`",
        "",
        "## Cryptographic Artifact Manifest",
        "",
        "| Module | Verdict | Obligations | Strict-FP | `PyVIR` SHA-256 | `.abi3.so` SHA-256 | Bundle Audit |",
        "|---|---|---:|---|---|---|---|",
    ]
    for m in report["modules"]:
        art = m["artifacts"]
        pv = art["pyvir_sha256"][:16] + ".."
        so = (art["abi3_so_sha256"][:16] + "..") if art["abi3_so_sha256"] else "—"
        bun = "PASS" if m["bundle_verified"] is True else ("FAIL" if m["bundle_verified"] is False else "N/A")
        sfp = "PASS (0 Higham reassoc)" if m.get("strict_fp_compliant", True) else "NON-STRICT (Higham reassoc)"
        verdict = "VERIFIED OK" if m["verified_ok"] else "REJECTED"
        lines.append(f"| `{m['module']}` | **{verdict}** | {m['total_obligations']} | {sfp} | `{pv}` | `{so}` | {bun} |")

    for m in report["modules"]:
        lines.extend([
            "",
            f"## Module: `{m['module']}`",
            "",
            f"- **TCB Output:** `{m['tcb_output'].splitlines()[0] if m['tcb_output'] else ''}`",
            f"- **Discharged Rules:** " + ", ".join(f"`{k}` ({v})" for k, v in m["rule_counts"].items()),
            "",
            "| Function | Preconditions (`requires`) | Postconditions (`ensures`) |",
            "|---|---|---|",
        ])
        for fn in m["functions"]:
            reqs = "; ".join(f"`{r}`" for r in fn["requires"]) or "—"
            enss = "; ".join(f"`{e}`" for e in fn["ensures"]) or "—"
            lines.append(f"| `{fn['signature']}` | {reqs} | {enss} |")

    lines.extend([
        "",
        "## Explicit Trust Boundary",
        "",
        f"- **Formally Proved (TCB):** {report['trust_boundary']['proved_on_pyvir']}.",
        f"- **Lowering Assurance:** {report['trust_boundary']['lowering_assurance']}.",
        f"- **Out of Scope:** {report['trust_boundary']['out_of_scope']}.",
        "",
    ])
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Generate a Model-Risk & Compliance Audit Dossier via pyrattle-check")
    ap.add_argument("target", help="Bundle prefix (e.g. build/finance_engine), .pyrcert file, or directory")
    ap.add_argument("--smt", action="store_true", help="Require live external Z3 SMT-LIB 2.6 unsat replay")
    ap.add_argument("--strict-fp", action="store_true", help="Require zero FLOAT_REASSOC_HIGHAM rules for bit-exact ARM64 <-> x86_64 replay")
    ap.add_argument("--format", choices=["md", "json"], default="md", help="Output format (default: md)")
    ap.add_argument("--out", default="", help="Optional output file path (prints to stdout if omitted)")
    args = ap.parse_args(argv)

    rep = generate_audit_report(args.target, require_smt=args.smt, require_strict_fp=args.strict_fp)
    rendered = json.dumps(rep, indent=2) + "\n" if args.format == "json" else render_markdown(rep)
    if args.out:
        Path(args.out).write_text(rendered, encoding="utf-8")
        print(f"Wrote audit dossier ({rep['overall_status']}) to {args.out}")
    else:
        sys.stdout.write(rendered)
    return 0 if rep["overall_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
