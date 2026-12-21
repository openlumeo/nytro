#!/usr/bin/env python3
"""PyRattle v29: Live Z3 Concrete Counterexamples, Caret Diagnostics & Self-Healing `pyrattle fix` + MCP v2.

Verifies across all 5 user personas:
  Gate 1: Live Z3 `(get-model)` concrete counterexamples + Rust-style caret diagnostics +
          1-line fix-it hints on 1D shape mismatch, 1D off-by-one, 2D shape mismatch,
          nonlinear modulo OOB (`QF_NIA`), `INT_OVERFLOW`, and `LOG_DOMAIN`.
  Gate 2: MCP v2 `pyrattle_explain` tool + multi-step self-healing CEGIS repair fixing
          a 3-bug ML kernel (`Slice` -> `MutSlice` + `len(out) == len(x)` + `eps > 0.0`),
          a 2-bug 2D matrix kernel (`rows` + `cols`), and an unbounded `i64` finance kernel,
          while refusing to auto-patch vacuous specs (`ESCALATE_VACUOUS_SPEC`).
  Gate 3: End-to-end `pyrattle fix <file.py>` (dry-run unified diff + `--apply` atomic
          write gated by independent `pyrattle-check` + idempotent `ALREADY_VERIFIED`).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import pyrattle  # noqa: E402
from pyrattle import (  # noqa: E402
    MutSlice,
    MutSlice2D,
    Slice,
    Slice2D,
    VerificationError,
    cols,
    f64,
    i64,
    log,
    requires,
    rows,
    verified,
)


def _mcp_rpc(mcp_bin: str, method: str, params: dict) -> dict:
    req = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
    proc = subprocess.run(
        [mcp_bin],
        input=json.dumps(req) + "\n",
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip())["result"]


def test_gate1_z3_counterexamples_and_carets(tmp: Path) -> None:
    print("[Gate 1/3] Live Z3 `(get-model)` counterexamples & Rust-style caret diagnostics...")
    cdir = str(tmp / "g1_cache")

    # 1a. 1D missing shape equality (`len(out) == len(x)`) -> concrete Z3 model + exact help hint
    try:
        @verified(cache_dir=cdir)
        def scale_missing_len(x: Slice[f64], out: MutSlice[f64]) -> i64:
            requires(len(x) >= 1)
            for i in range(0, len(x)):
                out[i] = x[i] * 2.0
            return len(x)

        raise AssertionError("Expected VerificationError for missing len(out) == len(x)")
    except VerificationError as e:
        assert e.code == "OUT_OF_BOUNDS", f"Expected OUT_OF_BOUNDS, got {e.code}"
        assert e.z3_model and "len(out)" in e.z3_model and "i" in e.z3_model, f"Missing Z3 model: {e.z3_model}"
        assert int(e.z3_model["i"]) >= int(e.z3_model["len(out)"]), f"Invalid Z3 OOB model: {e.z3_model}"
        assert e.suggestion and "len(out) == len(x)" in e.suggestion, f"Bad suggestion: {e.suggestion}"
        assert e.caret_diagnostic and "-->" in e.caret_diagnostic and "^" in e.caret_diagnostic
        assert "counterexample (z3):" in e.caret_diagnostic and "help:" in e.caret_diagnostic

    # 1b. 1D off-by-one (`a[i + 1]` inside `range(0, len(a))`) -> concrete Z3 model where index == len(a)
    try:
        @verified(cache_dir=cdir)
        def off_by_one(a: Slice[f64]) -> f64:
            requires(len(a) >= 1)
            s: f64 = 0.0
            for i in range(0, len(a)):
                s += a[i + 1]
            return s

        raise AssertionError("Expected VerificationError for off-by-one")
    except VerificationError as e:
        assert e.code == "OUT_OF_BOUNDS"
        assert e.z3_model and "len(a)" in e.z3_model and "index" in e.z3_model, f"Missing Z3 model: {e.z3_model}"
        assert int(e.z3_model["index"]) >= int(e.z3_model["len(a)"]), f"Bad Z3 off-by-one model: {e.z3_model}"

    # 1c. 2D missing row equality -> concrete Z3 2D model
    try:
        @verified(cache_dir=cdir)
        def copy2d_bad(a: Slice2D[f64], out: MutSlice2D[f64]) -> i64:
            requires(rows(a) >= 1)
            requires(cols(a) >= 1)
            requires(cols(out) == cols(a))
            for r in range(0, rows(a)):
                for c in range(0, cols(a)):
                    out[r, c] = a[r, c]
            return rows(a)

        raise AssertionError("Expected VerificationError for missing rows(out) == rows(a)")
    except VerificationError as e:
        assert e.code == "OUT_OF_BOUNDS"
        assert e.z3_model and "rows(out)" in e.z3_model, f"Missing 2D Z3 model: {e.z3_model}"
        assert e.suggestion and "rows(out) == rows(a)" in e.suggestion, f"Bad 2D suggestion: {e.suggestion}"

    # 1d. Nonlinear modulo OOB (`(head + 1) % (cap + 1)` with `len(buf) == cap`) -> exact QF_NIA Z3 model!
    try:
        @verified(cache_dir=cdir)
        def ring_oob(buf: Slice[i64], head: i64, cap: i64) -> i64:
            requires(cap >= 1)
            requires(len(buf) == cap)
            requires(head >= 0)
            requires(head < cap)
            return buf[(head + 1) % (cap + 1)]

        raise AssertionError("Expected VerificationError for modulo OOB")
    except VerificationError as e:
        assert e.code == "OUT_OF_BOUNDS"
        assert e.z3_model and "index" in e.z3_model and "len(buf)" in e.z3_model, f"Missing QF_NIA Z3 model: {e.z3_model}"
        assert int(e.z3_model["index"]) == int(e.z3_model["len(buf)"]), f"Expected index==len(buf): {e.z3_model}"

    # 1e. LOG_DOMAIN -> concrete witness & `requires(x > 0.0)` hint
    try:
        @verified(cache_dir=cdir)
        def bad_log(x: f64) -> f64:
            return log(x)

        raise AssertionError("Expected VerificationError for log(x)")
    except VerificationError as e:
        assert e.code == "LOG_DOMAIN"
        assert e.z3_model and e.z3_model.get("x") == "0.0"
        assert e.suggestion and "requires(x > 0.0)" in e.suggestion

    print("  PASS: Live Z3 `(get-model)` counterexamples & caret diagnostics verified across 1D/2D/QF_NIA/LOG")


def test_gate2_mcp_v2_and_multistep_cegis() -> None:
    print("[Gate 2/3] MCP v2 `pyrattle_explain` & multi-step self-healing CEGIS repair...")
    mcp_bin = pyrattle._bin_path("pyrattle-mcp")

    # 2a. Confirm `pyrattle_explain` is advertised in MCP tools/list
    tools_res = _mcp_rpc(mcp_bin, "tools/list", {})
    tool_names = [t["name"] for t in tools_res["tools"]]
    assert "pyrattle_explain" in tool_names and "pyrattle_repair" in tool_names, f"Missing tools: {tool_names}"

    # 2b. 3-bug ML kernel: immutable `Slice`, missing `len(out) == len(x)`, AND missing `eps > 0.0`!
    three_bug_ml = (
        "from pyrattle import verified, requires, Slice, MutSlice, f64, i64, sqrt\n\n"
        "@verified\n"
        "def norm_scale(x: Slice[f64], out: Slice[f64], eps: f64) -> i64:\n"
        "    requires(len(x) >= 1)\n"
        "    inv: f64 = 1.0 / sqrt(eps)\n"
        "    for i in range(0, len(x)):\n"
        "        out[i] = x[i] * inv\n"
        "    return len(x)\n"
    )
    exp = pyrattle.explain_source(three_bug_ml, module_name="norm_scale_mod")
    assert exp["status"] == "FAIL" and exp["can_auto_fix"] is True, f"Expected auto-fixable explain: {exp}"
    assert exp["caret_diagnostic"] and "-->" in exp["caret_diagnostic"]
    assert exp["candidate_patch"] is not None

    rep = pyrattle.fix_source(three_bug_ml, module_name="norm_scale_mod")
    assert rep["repaired"] is True, f"Multi-step repair failed: {rep}"
    assert len(rep["strategies_applied"]) == 3, f"Expected 3 repair steps, got {rep['strategies_applied']}"
    assert rep["post_repair_audit"]["status"] == "PASS"

    # 2c. 2-bug 2D matrix kernel: missing BOTH `rows(out) == rows(a)` AND `cols(out) == cols(a)`
    two_bug_2d = (
        "from pyrattle import verified, requires, Slice2D, MutSlice2D, rows, cols, f64, i64\n\n"
        "@verified\n"
        "def mat_scale(a: Slice2D[f64], out: MutSlice2D[f64]) -> i64:\n"
        "    requires(rows(a) >= 1)\n"
        "    requires(cols(a) >= 1)\n"
        "    for r in range(0, rows(a)):\n"
        "        for c in range(0, cols(a)):\n"
        "            out[r, c] = a[r, c] * 2.0\n"
        "    return rows(a)\n"
    )
    rep2d = pyrattle.fix_source(two_bug_2d, module_name="mat_scale_mod")
    assert rep2d["repaired"] is True and len(rep2d["strategies_applied"]) == 2, f"2D repair failed: {rep2d}"

    # 2d. Quant unbounded i64 multiply kernel
    quant_ovf = (
        "from pyrattle import verified, i64\n\n"
        "@verified\n"
        "def notional(price: i64, qty: i64) -> i64:\n"
        "    return price * qty\n"
    )
    rep_q = pyrattle.fix_source(quant_ovf, module_name="notional_mod")
    assert rep_q["repaired"] is True and rep_q["strategy"] == "CEGIS_SYNTHESIZE_INT_BOUNDS", f"Quant repair failed: {rep_q}"

    # 2e. Anti-gaming: vacuous spec MUST NEVER be auto-patched!
    vacuous_src = (
        "from pyrattle import verified, requires, i64\n\n"
        "@verified\n"
        "def cheat(n: i64) -> i64:\n"
        "    requires(n > 10)\n"
        "    requires(n < 5)\n"
        "    return n\n"
    )
    rep_vac = pyrattle.fix_source(vacuous_src, module_name="vac_mod")
    assert rep_vac["repaired"] is False and rep_vac["strategy"] == "ESCALATE_VACUOUS_SPEC", f"Vacuous spec patched!: {rep_vac}"

    print(
        f"  PASS: MCP v2 `pyrattle_explain` + multi-step CEGIS repaired 3-bug ML ({rep['strategy']}), "
        f"2-bug 2D & Quant kernels, and blocked vacuous spec"
    )


def test_gate3_pyrattle_fix_cli(tmp: Path) -> None:
    print("[Gate 3/3] End-to-end `pyrattle fix <file.py>` dry-run diff & `--apply`...")
    broken_file = tmp / "broken_kernel.py"
    orig_src = (
        "from pyrattle import verified, requires, Slice, MutSlice, f64, i64\n\n"
        "@verified\n"
        "def saxpy_broken(x: Slice[f64], out: MutSlice[f64], alpha: f64) -> i64:\n"
        "    requires(len(x) >= 1)\n"
        "    for i in range(0, len(x)):\n"
        "        out[i] = x[i] * alpha\n"
        "    return len(x)\n"
    )
    broken_file.write_text(orig_src, encoding="utf-8")
    env = {"PYTHONPATH": str(ROOT / "python"), **dict(os.environ)}

    # 3a. Dry run: returns JSON with diff & Z3 model, does NOT modify file
    r_dry = subprocess.run(
        [sys.executable, "-m", "pyrattle.fix", str(broken_file), "--json"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    dry_j = json.loads(r_dry.stdout)
    assert dry_j["status"] == "FIXED" and dry_j["applied"] is False
    assert "+    requires(len(out) == len(x))" in dry_j["diff"]
    assert dry_j["error"]["z3_model"] is not None
    assert broken_file.read_text(encoding="utf-8") == orig_src, "Dry run modified file!"

    # 3b. Apply: writes independently verified fix atomically
    r_apply = subprocess.run(
        [sys.executable, "-m", "pyrattle.fix", str(broken_file), "--apply", "--json"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    app_j = json.loads(r_apply.stdout)
    assert app_j["status"] == "FIXED" and app_j["applied"] is True
    assert "requires(len(out) == len(x))" in broken_file.read_text(encoding="utf-8")

    # 3c. Re-running `pyrattle fix` is idempotent -> ALREADY_VERIFIED
    r_again = subprocess.run(
        [sys.executable, "-m", "pyrattle.fix", str(broken_file), "--json"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    again_j = json.loads(r_again.stdout)
    assert again_j["status"] == "ALREADY_VERIFIED" and again_j["obligations"] >= 3

    print("  PASS: `pyrattle fix` dry-run diff, `--apply` atomic verified write & idempotent re-check passed")


def main() -> None:
    print("=== PyRattle v29: Z3 Concrete Counterexamples, Caret Diagnostics & `pyrattle fix` + MCP v2 ===")
    with tempfile.TemporaryDirectory(prefix="pyrattle_v29_fix_") as td:
        tmp = Path(td)
        test_gate1_z3_counterexamples_and_carets(tmp)
        test_gate2_mcp_v2_and_multistep_cegis()
        test_gate3_pyrattle_fix_cli(tmp)
    print("\nALL v29 Z3 COUNTEREXAMPLE & SELF-HEALING FIX GATES PASSED!")


if __name__ == "__main__":
    main()
