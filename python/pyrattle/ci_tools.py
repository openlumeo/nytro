"""CI & PR Proof-Diff Verification Tooling (`pyrattle diff-proofs`).

Discovers `@verified` Python modules (from explicit paths or `git diff --name-only <base>`),
runs `pyrattle verify` + independent `pyrattle-check` (+ optional Z3 `--smt` replay), and
emits a clean Markdown table / JSON report suitable for GitHub Actions PR summaries.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pyrattle


def _find_z3() -> Optional[str]:
    for cand in ("z3", "/opt/homebrew/bin/z3", "/usr/local/bin/z3", "/usr/bin/z3"):
        p = shutil.which(cand) if os.sep not in cand else (cand if os.path.isfile(cand) else None)
        if p:
            return p
    return None


def _contains_verified_decorator(path: Path) -> bool:
    try:
        txt = path.read_text(encoding="utf-8")
    except OSError:
        return False
    return bool(re.search(r"^\s*@verified\b", txt, flags=re.MULTILINE))


def discover_verified_files(
    paths: Sequence[str],
    *,
    git_base: Optional[str] = None,
) -> List[Path]:
    candidates: List[Path] = []
    if paths:
        for raw in paths:
            p = Path(raw)
            if p.is_file() and p.suffix == ".py":
                candidates.append(p)
            elif p.is_dir():
                for child in sorted(p.rglob("*.py")):
                    if "__pycache__" not in child.parts:
                        candidates.append(child)
    elif git_base:
        proc = subprocess.run(
            ["git", "diff", "--name-only", "--diff-filter=ACM", f"{git_base}...HEAD"],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            for line in proc.stdout.splitlines():
                p = Path(line.strip())
                if p.is_file() and p.suffix == ".py":
                    candidates.append(p)
    else:
        for p in sorted(Path(".").rglob("*.py")):
            if any(part in {".git", "__pycache__", "build", "dist", "target", ".venv_torch"} for part in p.parts):
                continue
            candidates.append(p)

    seen = set()
    out: List[Path] = []
    for p in candidates:
        rp = p.resolve()
        if rp in seen:
            continue
        seen.add(rp)
        if _contains_verified_decorator(p):
            out.append(p)
    return out


def verify_single_file(path: Path, *, use_smt: bool = False, smt_solver: Optional[str] = None) -> Dict[str, Any]:
    cli = pyrattle._bin_path("pyrattle")
    checker = pyrattle._bin_path("pyrattle-check")
    stem = path.stem

    with tempfile.TemporaryDirectory(prefix="pyrattle_diff_proof_") as td:
        env = os.environ.copy()
        env["PYRATTLE_CACHE_DIR"] = os.path.join(td, "cas")
        v = subprocess.run([cli, "verify", str(path), "--out-dir", td], env=env, capture_output=True, text=True)
        if v.returncode != 0:
            err = (v.stderr or v.stdout).strip().splitlines()
            return {
                "file": str(path),
                "status": "VERIFY_FAIL",
                "functions": 0,
                "obligations": 0,
                "smt_vcs": 0,
                "smt_checked": False,
                "pyvir_sha256": "",
                "error": err[-1] if err else "verification failed",
            }

        cert = os.path.join(td, f"{stem}.pyrcert")
        pyvir = os.path.join(td, f"{stem}.pyvir")
        smt2 = os.path.join(td, f"{stem}.smt2")
        smt_vcs = Path(smt2).read_text(encoding="utf-8").count("(check-sat)") if os.path.isfile(smt2) else 0

        cmd = [checker, cert, "--pyvir", pyvir]
        smt_checked = False
        if use_smt and os.path.isfile(smt2):
            cmd.extend(["--smt", smt2])
            if smt_solver:
                cmd.extend(["--smt-solver", smt_solver, "--require-external"])
                smt_checked = True

        chk = subprocess.run(cmd, capture_output=True, text=True)
        if chk.returncode != 0 or "witnesses_bound=true" not in chk.stdout:
            err = (chk.stderr or chk.stdout).strip().splitlines()
            return {
                "file": str(path),
                "status": "TCB_REJECTED",
                "functions": 0,
                "obligations": 0,
                "smt_vcs": smt_vcs,
                "smt_checked": smt_checked,
                "pyvir_sha256": "",
                "error": err[-1] if err else "pyrattle-check rejected",
            }

        funcs = 0
        obligations = 0
        sha = ""
        for tok in chk.stdout.split():
            if tok.startswith("funcs="):
                funcs = int(tok.split("=", 1)[1])
            elif tok.startswith("obligations="):
                obligations = int(tok.split("=", 1)[1])
            elif tok.startswith("sha256="):
                sha = tok.split("=", 1)[1]
        return {
            "file": str(path),
            "status": "PASS",
            "functions": funcs,
            "obligations": obligations,
            "smt_vcs": smt_vcs,
            "smt_checked": smt_checked,
            "pyvir_sha256": sha,
            "error": "",
        }


def render_markdown(report: Dict[str, Any]) -> str:
    lines = [
        f"## PyRattle Proof-Diff Summary (`v{pyrattle.__version__}`)",
        "",
        f"- **Status:** {'PASS' if report['ok'] else 'FAIL'}",
        f"- **Modules Verified:** `{report['passed']}/{report['total']}`",
        f"- **Total Proved Obligations:** `{report['total_obligations']}`",
        f"- **External SMT Solver:** `{report['smt_solver'] or 'none'}` (`{report['total_smt_vcs']}` VCs)",
        "",
        "| File | Status | Funcs | Obligations | SMT VCs | PyVIR SHA-256 |",
        "| :--- | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in report["results"]:
        sha_short = f"`{r['pyvir_sha256'][:12]}..`" if r["pyvir_sha256"] else "-"
        smt_cell = f"{r['smt_vcs']} ({'Z3 unsat' if r['smt_checked'] else 'emitted'})"
        lines.append(
            f"| `{r['file']}` | **{r['status']}** | {r['functions']} | {r['obligations']} | {smt_cell} | {sha_short} |"
        )
    return "\n".join(lines) + "\n"


def run_diff_proofs(
    paths: Sequence[str],
    *,
    git_base: Optional[str] = None,
    use_smt: bool = False,
    require_smt: bool = False,
) -> Dict[str, Any]:
    solver = _find_z3() if (use_smt or require_smt) else None
    if require_smt and solver is None:
        raise RuntimeError("`--require-smt` was passed but `z3` was not found in PATH")
    files = discover_verified_files(paths, git_base=git_base)
    results = [verify_single_file(p, use_smt=(use_smt or require_smt), smt_solver=solver) for p in files]
    passed = sum(1 for r in results if r["status"] == "PASS")
    return {
        "version": pyrattle.__version__,
        "ok": passed == len(results),
        "total": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "total_obligations": sum(r["obligations"] for r in results),
        "total_smt_vcs": sum(r["smt_vcs"] for r in results),
        "smt_solver": os.path.basename(solver) if solver else None,
        "results": results,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Verify @verified Python modules and emit a PR proof-diff report")
    parser.add_argument("paths", nargs="*", help="Files or directories to scan (default: current directory)")
    parser.add_argument("--git-base", default=None, help="Only check files changed since this Git ref (e.g. origin/main)")
    parser.add_argument("--smt", action="store_true", help="Replay generated .smt2 VCs via z3 if installed")
    parser.add_argument("--require-smt", action="store_true", help="Fail if z3 is unavailable")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print machine-readable JSON")
    parser.add_argument("--markdown", type=Path, default=None, help="Write Markdown table to this file (e.g. $GITHUB_STEP_SUMMARY)")
    args = parser.parse_args(argv)

    try:
        report = run_diff_proofs(
            args.paths,
            git_base=args.git_base,
            use_smt=args.smt,
            require_smt=args.require_smt,
        )
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    md = render_markdown(report)
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        with open(args.markdown, "a", encoding="utf-8") as f:
            f.write(md)

    if args.as_json:
        print(json.dumps(report, indent=2))
    else:
        print(md)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
