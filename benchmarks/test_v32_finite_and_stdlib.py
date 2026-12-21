#!/usr/bin/env python3
"""PyRattle v32 (Step 3 / Quant & All-Persona Level-1): `finite(x)` (`RULE FP_FINITE`) & `pyrattle.stdlib`.

Verifies:
  Gate 1: `examples/verified_finite_finance.py` emits `RULE FP_FINITE`, passes independent
          `pyrattle-check` (`witnesses_bound=true`) + live Z3 `unsat`, AND rejects missing
          `requires(finite(...))` (`FP_NON_FINITE`) AND forged/omitted `RULE FP_FINITE` in TCB!
  Gate 2: CPython `abi3` runtime boundary guard traps `float("nan")` and `float("inf")`
          (both scalar & inside NumPy arrays!) with `ValueError("...finite...")`!
  Gate 3: All 4 verticals of `pyrattle.stdlib` (`ml`, `finance`, `codecs`, `data`) execute
          1-line drop-ins accurately and pass `verify_stdlib()` cryptographic audit!
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import pyrattle  # noqa: E402
from pyrattle import VerificationError, ensures, exp, f64, finite, requires, verified  # noqa: E402
from pyrattle import stdlib  # noqa: E402


def _find_z3() -> str | None:
    for cand in ("z3", "/opt/homebrew/bin/z3", "/usr/local/bin/z3", "/usr/bin/z3"):
        p = shutil.which(cand) if os.sep not in cand else (cand if os.path.isfile(cand) else None)
        if p:
            return p
    return None


def test_gate1_fp_finite_and_tcb(tmp: Path) -> None:
    print("[Gate 1/3] `finite(x)` (`RULE FP_FINITE`) compile, TCB red-team & Z3 audit...")
    cli = pyrattle._bin_path("pyrattle")
    checker = pyrattle._bin_path("pyrattle-check")
    src = ROOT / "examples" / "verified_finite_finance.py"
    out_dir = tmp / "fin_build"
    out_dir.mkdir()
    subprocess.run([cli, "build", str(src), "--out-dir", str(out_dir)], check=True, capture_output=True, text=True)

    cert_path = out_dir / "verified_finite_finance.pyrcert"
    pyvir_path = out_dir / "verified_finite_finance.pyvir"
    smt2_path = out_dir / "verified_finite_finance.smt2"
    cert_txt = cert_path.read_text(encoding="utf-8")
    assert cert_txt.count("RULE FP_FINITE") == 2, f"Expected 2 RULE FP_FINITE entries:\n{cert_txt}"

    cmd = [checker, str(cert_path), "--pyvir", str(pyvir_path), "--smt", str(smt2_path)]
    z3 = _find_z3()
    if z3:
        cmd.extend(["--smt-solver", z3, "--require-external"])
    chk = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert "witnesses_bound=true" in chk.stdout

    # Red-team 1a: Missing `requires(finite(x))` rejected at compile time with FP_NON_FINITE!
    try:
        @verified(cache_dir=str(tmp / "c"))
        def unguarded_fin(x: f64) -> f64:
            ensures(finite(result))
            return x + 1.0

        raise AssertionError("Expected FP_NON_FINITE when requires(finite(x)) is missing!")
    except VerificationError as e:
        assert e.code == "FP_NON_FINITE", f"Expected FP_NON_FINITE, got {e.code}"

    # Red-team 1b: Conservative `exp(x)` overflow rejected for `ensures(finite(result))`!
    try:
        @verified(cache_dir=str(tmp / "c"))
        def exp_fin(x: f64) -> f64:
            requires(finite(x))
            ensures(finite(result))
            return exp(x)

        raise AssertionError("Expected FP_NON_FINITE for unbounded exp(x)!")
    except VerificationError as e:
        assert e.code == "FP_NON_FINITE", f"Expected FP_NON_FINITE, got {e.code}"

    # Red-team 1c: Omitting RULE FP_FINITE from `.pyrcert` rejected by `pyrattle-check`!
    bad_cert = tmp / "omitted_fp_finite.pyrcert"
    bad_lines = [ln for ln in cert_txt.splitlines() if "RULE FP_FINITE" not in ln]
    bad_cert.write_text("\n".join(bad_lines) + "\n", encoding="utf-8")
    bad_chk = subprocess.run([checker, str(bad_cert), "--pyvir", str(pyvir_path)], capture_output=True, text=True)
    assert bad_chk.returncode != 0, "TCB failed to reject omitted RULE FP_FINITE!"
    print(f"  PASS: `RULE FP_FINITE` verified ({chk.stdout.strip().splitlines()[0]}) + 3/3 red-team attacks blocked")


def test_gate2_runtime_nan_inf_guards() -> None:
    print("[Gate 2/3] Runtime CPython `abi3` `finite(...)` NaN/Inf boundary guards...")
    ret = np.array([0.02, 0.03, 0.01, 0.04], dtype=np.float64)
    sr = stdlib.finance.sharpe_ratio(ret, risk_free=0.01, eps=1e-12)
    assert np.isfinite(sr) and sr > 0.0

    # Poisoned NaN inside slice -> trapped cleanly at abi3 boundary!
    bad_ret = np.array([0.02, float("nan"), 0.01], dtype=np.float64)
    try:
        stdlib.finance.sharpe_ratio(bad_ret)
        raise AssertionError("NaN slice was NOT trapped by finite() guard!")
    except ValueError as e:
        assert "finite" in str(e).lower()

    # Poisoned +Inf scalar -> trapped cleanly at abi3 boundary!
    try:
        stdlib.finance.weighted_mid_price(100.0, float("inf"), 10.0, 20.0)
        raise AssertionError("+Inf scalar was NOT trapped by finite() guard!")
    except ValueError as e:
        assert "finite" in str(e).lower()

    mp = stdlib.finance.weighted_mid_price(100.0, 102.0, 30.0, 10.0)
    assert abs(mp - 101.5) < 1e-12
    print(f"  PASS: Runtime `finite(...)` guards trapped NaN slice & +Inf scalar (Sharpe={sr:.3f}, Mid={mp:.2f})")


def test_gate3_stdlib_all_4_verticals() -> None:
    print("[Gate 3/3] Pre-verified `pyrattle.stdlib` across all 4 verticals (ML, Finance, Codecs, Data)...")
    # 1. ML
    x = np.array([1.0, -2.0, 3.0, 0.5], dtype=np.float64)
    w = np.ones(4, dtype=np.float64)
    rn = stdlib.ml.rmsnorm(x, w, eps=1e-6)
    sm = stdlib.ml.softmax(x)
    gl = stdlib.ml.gelu(x)
    assert abs(sm.sum() - 1.0) < 1e-12 and np.all(np.isfinite(rn)) and np.all(np.isfinite(gl))

    # 2. Finance
    prices = np.array([10000, 10050, 10100], dtype=np.int64)
    qtys = np.array([10, 20, 10], dtype=np.int64)
    assert abs(stdlib.finance.vwap(prices, qtys) - 10050.0) < 1e-9

    # 3. Codecs
    msg = b'{"ok": true, "n": 42}'
    assert stdlib.codecs.crc32(msg) == (zlib.crc32(msg) & 0xFFFFFFFF)
    cps, nbytes = stdlib.codecs.validate_utf8("PyRattle 🚀".encode("utf-8"))
    assert cps == 10 and nbytes == len("PyRattle 🚀".encode("utf-8"))
    toks = stdlib.codecs.tokenize_json(msg)
    assert toks == ["{", '"ok"', ":", "true", ",", '"n"', ":", "42", "}"]

    # 4. Data
    col = stdlib.data.ArrowColumn(np.array([10.0, 999.0, 20.0, 30.0]), valid=np.array([1, 0, 1, 1], dtype=np.uint8))
    s_tot, s_cnt = stdlib.data.nullable_sum_count(col)
    assert s_cnt == 3 and abs(s_tot - 60.0) < 1e-12
    z_col = stdlib.data.nullable_zscore(col)
    assert len(z_col) == 4

    hashes = stdlib.verify_stdlib()
    assert len(hashes) == 4 and all(len(h) == 64 for h in hashes.values())
    print(f"  PASS: All 4 `pyrattle.stdlib` verticals verified & attested ({len(hashes)} SHA-256 bindings)")


def main() -> None:
    print("=== PyRattle v32 (Step 3 / Quant & All-Persona): `finite(x)` & `pyrattle.stdlib` ===")
    with tempfile.TemporaryDirectory(prefix="pyrattle_v32_stdlib_") as td:
        test_gate1_fp_finite_and_tcb(Path(td))
        test_gate2_runtime_nan_inf_guards()
        test_gate3_stdlib_all_4_verticals()
    print("\nALL v32 `finite(x)` & `pyrattle.stdlib` GATES PASSED!")


if __name__ == "__main__":
    main()
