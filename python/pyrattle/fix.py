"""Self-Healing Proof Diagnostics & Auto-Fix CLI (`pyrattle fix`).

Connects to `pyrattle-mcp` (`pyrattle_explain` & `pyrattle_repair`) to:
  1. Display Rust-compiler-style caret diagnostics + live Z3 `(get-model)` concrete
     counterexamples + 1-line fix-it hints for any failing `@verified` Python file.
  2. Synthesize a multi-step, anti-gaming-audited CEGIS patch and display a unified diff.
  3. With `--apply`, atomically write the repaired source ONLY if the patched file passes
     full `pyrattle verify` + independent `pyrattle-check` (`witnesses_bound=true`).
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import pyrattle


def _safe_module_name(path_or_name: str) -> str:
    stem = Path(path_or_name).stem
    clean = re.sub(r"[^A-Za-z0-9_]", "_", stem)
    if not clean or not (clean[0].isalpha() or clean[0] == "_"):
        clean = f"mod_{clean}"
    return clean[:64]


def _mcp_call(tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    mcp_bin = pyrattle._bin_path("pyrattle-mcp")
    req = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": tool_name, "arguments": arguments},
    }
    proc = subprocess.run(
        [mcp_bin],
        input=json.dumps(req) + "\n",
        capture_output=True,
        text=True,
        check=True,
    )
    resp = json.loads(proc.stdout.strip())["result"]
    return json.loads(resp["content"][0]["text"])


def explain_source(source: str, module_name: str = "kernel") -> Dict[str, Any]:
    """Explain a `@verified` Python module: returns Z3 model, caret diagnostic, and optional verified patch."""
    return _mcp_call(
        "pyrattle_explain",
        {"module_name": _safe_module_name(module_name), "source": source},
    )


def fix_source(source: str, module_name: str = "kernel") -> Dict[str, Any]:
    """Run multi-step CEGIS proof repair on `@verified` Python source; never weakens specs into vacuity."""
    return _mcp_call(
        "pyrattle_repair",
        {"module_name": _safe_module_name(module_name), "source": source},
    )


def _unified_diff(filename: str, old_src: str, new_src: str) -> str:
    return "".join(
        difflib.unified_diff(
            old_src.splitlines(keepends=True),
            new_src.splitlines(keepends=True),
            fromfile=f"a/{filename}",
            tofile=f"b/{filename}",
        )
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="pyrattle fix",
        description="Diagnose failing @verified Python kernels with Z3 counterexamples and synthesize sound fixes",
    )
    parser.add_argument("file", type=Path, help="Path to a Python file containing @verified kernels")
    parser.add_argument("--apply", action="store_true", help="Write the verified fix back to <file> atomically")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON output")
    args = parser.parse_args(argv)

    if not args.file.is_file():
        print(f"ERROR: file not found: {args.file}", file=sys.stderr)
        return 2

    src = args.file.read_text(encoding="utf-8")
    mod_name = _safe_module_name(str(args.file))
    exp = explain_source(src, module_name=mod_name)

    if exp.get("status") == "PASS":
        out = {
            "status": "ALREADY_VERIFIED",
            "file": str(args.file),
            "obligations": exp.get("obligations", 0),
            "pyvir_sha256": exp.get("pyvir_sha256"),
            "applied": False,
        }
        if args.as_json:
            print(json.dumps(out, indent=2))
        else:
            print(
                f"OK: `{args.file}` already verifies cleanly "
                f"({out['obligations']} obligations, sha256={str(out['pyvir_sha256'])[:12]}..)."
            )
        return 0

    rep = fix_source(src, module_name=mod_name)
    repaired = bool(rep.get("repaired"))
    patched = rep.get("patched_source") if repaired else None
    diff_txt = _unified_diff(args.file.name, src, patched) if patched else ""

    applied = False
    if args.apply and patched:
        # Independent TCB verification BEFORE overwriting the user's file!
        with tempfile.TemporaryDirectory(prefix="pyrattle_fix_check_") as td:
            cand_py = Path(td) / f"{mod_name}.py"
            cand_py.write_text(patched, encoding="utf-8")
            env = os.environ.copy()
            env["PYRATTLE_CACHE_DIR"] = os.path.join(td, "cas")
            cli = pyrattle._bin_path("pyrattle")
            checker = pyrattle._bin_path("pyrattle-check")
            v = subprocess.run([cli, "verify", str(cand_py), "--out-dir", td], env=env, capture_output=True, text=True)
            chk = subprocess.run(
                [checker, os.path.join(td, f"{mod_name}.pyrcert"), "--pyvir", os.path.join(td, f"{mod_name}.pyvir")],
                capture_output=True,
                text=True,
            )
            if v.returncode != 0 or chk.returncode != 0 or "witnesses_bound=true" not in chk.stdout:
                print("ERROR: candidate patch failed independent pyrattle-check; file left untouched.", file=sys.stderr)
                return 1
        tmp_target = args.file.with_suffix(args.file.suffix + f".pyrattle_tmp.{os.getpid()}")
        tmp_target.write_text(patched, encoding="utf-8")
        os.replace(tmp_target, args.file)
        applied = True

    result_obj = {
        "status": "FIXED" if repaired else "NEEDS_MANUAL_FIX",
        "file": str(args.file),
        "repaired": repaired,
        "applied": applied,
        "strategy": rep.get("strategy"),
        "strategies_applied": rep.get("strategies_applied", []),
        "explanation": rep.get("explanation"),
        "error": exp.get("error"),
        "caret_diagnostic": exp.get("caret_diagnostic"),
        "diff": diff_txt,
    }

    if args.as_json:
        print(json.dumps(result_obj, indent=2))
    else:
        if exp.get("caret_diagnostic"):
            print(exp["caret_diagnostic"])
            print()
        if repaired:
            print(f"Suggested verified fix [{rep.get('strategy')}]: {rep.get('explanation')}")
            print(diff_txt.rstrip())
            if applied:
                print(f"\n[APPLIED] Verified fix written to `{args.file}` (re-checked via pyrattle-check).")
            else:
                print(f"\nRun `pyrattle fix {args.file} --apply` to apply this verified fix.")
        else:
            print(f"No automatic fix available [{rep.get('strategy')}]: {rep.get('explanation')}")
    return 0 if repaired else 1


if __name__ == "__main__":
    raise SystemExit(main())
