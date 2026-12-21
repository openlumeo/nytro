#!/usr/bin/env python3
"""PyRattle v2.5.0 CI Gate (v44 — Priority 3: Bounded `exp(x)` `FP_FINITE` Lemma & Certified `PyVIR -> C11` TV):
  Gate 1: Bounded `exp(x)` kernels (`examples/verified_bounded_exp_finance.py`: Black-Scholes discount,
          clamped Softmax denominator, explicit `x <= 80.0`) prove `RULE FP_FINITE`, pass `pyrattle-check`
          (`witnesses_bound=true`) + live Z3 `unsat`, and match `math.exp` numerically.
  Gate 2: Red-team confirms unbounded `exp(x)` AND `exp(x)` with `x <= 100.0` (> 80.0) are STILL REJECTED
          with `FP_NON_FINITE`!
  Gate 3: Certified `PyVIR -> C11` Translation Validation (`pyrattle.translation_validation`) proves
          bit-exact symbolic lowering equivalence via live Z3 across real verified modules, AND rejects
          a 1-character tampered C11 lowering with `TRANSLATION_MISMATCH`!
"""

from __future__ import annotations

import importlib.util
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import numpy as np  # noqa: E402
from pyrattle.translation_validation import (  # noqa: E402
    TranslationValidationError,
    validate_pyvir_to_c11,
)

PYRATTLE_BIN = ROOT / "target" / "release" / "pyrattle"
CHECK_BIN = ROOT / "target" / "release" / "pyrattle-check"
Z3_BIN = shutil.which("z3") or "/opt/homebrew/bin/z3"


def gate1_bounded_exp_fp_finite(tmp: Path) -> None:
    print("=== Gate 1: Bounded `exp(x)` `FP_FINITE` Lemma (Black-Scholes & Clamped Softmax) ===")
    src = ROOT / "examples" / "verified_bounded_exp_finance.py"
    subprocess.run(
        [str(PYRATTLE_BIN), "build", str(src), "--out-dir", str(tmp), "--backend", "c"],
        check=True,
        capture_output=True,
        text=True,
    )
    cert = tmp / "verified_bounded_exp_finance.pyrcert"
    pyvir = tmp / "verified_bounded_exp_finance.pyvir"
    smt2 = tmp / "verified_bounded_exp_finance.smt2"
    cert_txt = cert.read_text(encoding="utf-8")
    assert cert_txt.count("RULE FP_FINITE") == 3, f"Expected 3 RULE FP_FINITE, got:\n{cert_txt}"

    cmd = [str(CHECK_BIN), str(cert), "--pyvir", str(pyvir)]
    if os.path.exists(Z3_BIN):
        cmd += ["--smt", str(smt2), "--smt-solver", Z3_BIN, "--require-external"]
    chk = subprocess.run(cmd, check=True, capture_output=True, text=True)
    assert "VERIFIED OK" in chk.stdout and "witnesses_bound=true" in chk.stdout

    spec = importlib.util.spec_from_file_location(
        "verified_bounded_exp_finance", str(tmp / "verified_bounded_exp_finance.abi3.so")
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    pv = mod.black_scholes_discount_finite(0.05, 2.0, 1000.0)
    assert abs(pv - 1000.0 * math.exp(-0.10)) < 1e-10
    xs = np.array([-2.0, 0.0, 1.5, 3.0], dtype=np.float64)
    den = mod.clamped_softmax_denom_finite(xs, 3.0)
    ref_den = float(np.sum(np.exp(np.minimum(xs - 3.0, 0.0))))
    assert abs(den - ref_den) < 1e-12
    assert abs(mod.bounded_exp_scalar_finite(1.0) - math.e) < 1e-12
    print(f"  [PASS] 3/3 bounded `exp(x)` kernels proved `FP_FINITE` + TCB bound ({chk.stdout.strip().splitlines()[-1]})")


def gate2_redteam_unbounded_exp(tmp: Path) -> None:
    print("=== Gate 2: Red-Team Rejects Unbounded `exp(x)` and `x <= 100.0` (> 80.0) ===")
    for name, req_line in [
        ("bad_unbounded_exp.py", ""),
        ("bad_too_large_exp.py", "    requires(x <= 100.0)\n"),
    ]:
        p = tmp / name
        p.write_text(
            f"from pyrattle import f64, finite, exp, requires, ensures, verified\n\n"
            f"@verified\n"
            f"def f(x: f64) -> f64:\n"
            f"    requires(finite(x))\n"
            f"{req_line}"
            f"    ensures(finite(result))\n"
            f"    return exp(x)\n",
            encoding="utf-8",
        )
        cp = subprocess.run(
            [str(PYRATTLE_BIN), "build", str(p), "--out-dir", str(tmp), "--backend", "c"],
            capture_output=True,
            text=True,
        )
        assert cp.returncode != 0 and "FP_NON_FINITE" in (cp.stdout + cp.stderr), (
            f"Expected FP_NON_FINITE for {name}, got rc={cp.returncode}: {cp.stdout} {cp.stderr}"
        )
    print("  [PASS] Red-team rejected unbounded `exp(x)` and `x <= 100.0` (> 80.0) with FP_NON_FINITE")


def gate3_certified_pyvir_to_c11_tv(tmp: Path) -> None:
    print("=== Gate 3: Certified `PyVIR -> C11` Translation Validation (Live Z3) ===")
    # 3a. Prove equivalence across `verified_bounded_exp_finance` AND `finance_engine`!
    total_proved = 0
    for ex_name in ("verified_bounded_exp_finance", "finance_engine"):
        src = ROOT / "examples" / f"{ex_name}.py"
        if not (tmp / f"{ex_name}.pyvir").exists():
            subprocess.run(
                [str(PYRATTLE_BIN), "build", str(src), "--out-dir", str(tmp), "--backend", "c"],
                check=True,
                capture_output=True,
                text=True,
            )
        rep = validate_pyvir_to_c11(
            str(tmp / f"{ex_name}.pyvir"),
            str(tmp / f"{ex_name}_abi3.c"),
        )
        assert rep.functions_validated >= 2 and rep.expressions_proved_unsat >= 2
        total_proved += rep.expressions_proved_unsat
        print(
            f"  [PASS] TV `{rep.module_name}`: {rep.functions_validated} funcs, "
            f"{rep.expressions_proved_unsat} expressions proved `unsat` via Z3"
        )

    # 3b. Red-team: tamper 1 operator (`*` -> `+`) in emitted C11 -> MUST raise TRANSLATION_MISMATCH!
    c_file = tmp / "verified_bounded_exp_finance_abi3.c"
    c_orig = c_file.read_text(encoding="utf-8")
    tampered = c_orig.replace("((rate) * (maturity))", "((rate) + (maturity))", 1)
    assert tampered != c_orig, "Could not locate target expression to tamper in C11"
    tampered_path = tmp / "tampered_abi3.c"
    tampered_path.write_text(tampered, encoding="utf-8")

    caught = False
    try:
        validate_pyvir_to_c11(str(tmp / "verified_bounded_exp_finance.pyvir"), str(tampered_path))
    except TranslationValidationError as exc:
        caught = "TRANSLATION_MISMATCH" in str(exc)
    assert caught, "Translation Validation failed to catch tampered `* -> +` in C11!"
    print(f"  [PASS] Red-team caught 1-op C11 lowering bug (`* -> +`) with TRANSLATION_MISMATCH ({total_proved} total VCs proved)")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="pyrattle_v44_") as td:
        tmp = Path(td)
        gate1_bounded_exp_fp_finite(tmp)
        gate2_redteam_unbounded_exp(tmp)
        gate3_certified_pyvir_to_c11_tv(tmp)
    print("\nALL 3/3 v44 PRIORITY 3 BOUNDED-EXP FP_FINITE & PYVIR->C11 TV GATES PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
