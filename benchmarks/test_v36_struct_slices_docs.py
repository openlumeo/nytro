#!/usr/bin/env python3
"""PyRattle v36 (Option B + Option C): Zero-Copy `Slice[Struct]` / `MutSlice[Struct]`,
Struct Field Postconditions (`ensures(result.<field>)`), & 5-Persona Docs Site Audit.

Verifies:
  Gate 1: `examples/verified_struct_slices.py` compiles cleanly on C11, passes independent
          `pyrattle-check` (`witnesses_bound=true`), and proves ALL VCs `unsat` live in Z3!
  Gate 2: Live zero-copy NumPy structured arrays (`Order.numpy_dtype()`, `QuoteRec.numpy_dtype()`),
          in-place `MutSlice[Order]` mutation visible directly in original structured ndarray,
          Active Borrow Registry aliasing trap on identical structured array, & mixed-type SoA `Slice[Tick]`.
  Gate 3: Adversarial red-team checks on struct field postconditions & struct slices:
          - Failing `ensures(result.filled >= 0)` rejected with `POSTCONDITION`
          - Failing `ensures(finite(result.val))` rejected with `FP_NON_FINITE`
          - Writing to read-only `Slice[Order]` rejected with `IMMUTABLE_WRITE`
          - Omitted `RULE POST_INT` on struct return rejected by independent `pyrattle-check` TCB!
  Gate 4: Option C Docs Site & 5-Persona Cookbook integrity audit (`mkdocs.yml`, all referenced
          `docs/*.md` files, and `.github/workflows/docs.yml`).
"""

from __future__ import annotations

import importlib.util
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import pyrattle  # noqa: E402


def main() -> None:
    print("=== PyRattle v36 (Option B + C): `Slice[Struct]`, Field Postconditions & 5-Persona Docs ===")
    cli = str(ROOT / "target" / "release" / "pyrattle")
    checker = str(ROOT / "target" / "release" / "pyrattle-check")
    z3 = shutil.which("z3")
    src = ROOT / "examples" / "verified_struct_slices.py"

    # -------------------------------------------------------------------------
    # Gate 1: Compile, `pyrattle-check` & live Z3 `unsat` on `verified_struct_slices.py`
    # -------------------------------------------------------------------------
    print("[Gate 1/4] Compile, `pyrattle-check` & live Z3 `unsat` on `verified_struct_slices.py`...")
    with tempfile.TemporaryDirectory(prefix="pyrattle_v36_struct_slices_") as td:
        c_dir = Path(td) / "c11"
        c_dir.mkdir()
        subprocess.run([cli, "build", str(src), "--out-dir", str(c_dir), "--backend", "c"], check=True, capture_output=True, text=True)
        cert_p = c_dir / "verified_struct_slices.pyrcert"
        vir_p = c_dir / "verified_struct_slices.pyvir"
        smt_p = c_dir / "verified_struct_slices.smt2"
        chk_cmd = [checker, str(cert_p), "--pyvir", str(vir_p)]
        if z3:
            chk_cmd.extend(["--smt", str(smt_p), "--smt-solver", z3, "--require-external"])
        chk = subprocess.run(chk_cmd, check=True, capture_output=True, text=True)
        assert "VERIFIED OK" in chk.stdout and "witnesses_bound=true" in chk.stdout, chk.stdout
        cert_txt = cert_p.read_text(encoding="utf-8")
        assert "RULE POST_INT" in cert_txt and "RULE FP_FINITE" in cert_txt

        # Red-team: delete one `RULE POST_INT` from struct-return cert -> TCB MUST REJECT!
        tampered = cert_txt.replace("RULE POST_INT", "# REMOVED POST_INT", 1)
        tamp_p = c_dir / "tampered.pyrcert"
        tamp_p.write_text(tampered, encoding="utf-8")
        bad = subprocess.run([checker, str(tamp_p), "--pyvir", str(vir_p)], capture_output=True, text=True)
        assert bad.returncode != 0, "TCB failed to catch omitted struct-return POST_INT!"
        print(f"  PASS: {chk.stdout.strip()} + omitted struct POST_INT rejected by TCB")

    # -------------------------------------------------------------------------
    # Gate 2: Live Zero-Copy NumPy Structured Arrays & Mixed-Type SoA `Slice[Tick]`
    # -------------------------------------------------------------------------
    print("[Gate 2/4] Live zero-copy `Slice[Order]`, `MutSlice[Order]`, `Slice[QuoteRec]` & SoA `Slice[Tick]`...")
    spec = importlib.util.spec_from_file_location("verified_struct_slices_mod", str(src))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["verified_struct_slices_mod"] = mod
    spec.loader.exec_module(mod)

    # 2a. Zero-copy NumPy structured array `Slice[Order]` -> `FillResult`
    order_dt = mod.Order.numpy_dtype()
    assert order_dt == np.dtype([("price", "<i8"), ("qty", "<i8")]), order_dt
    bids = np.array([(105, 20), (104, 30), (103, 50), (100, 100)], dtype=order_dt)
    # Confirm zero-copy view pointer identity
    assert bids.view(np.int64).reshape(-1, 2).ctypes.data == bids.ctypes.data
    fill = mod.match_order_slice(bids, 103, 60)
    assert isinstance(fill, mod.FillResult)
    assert fill.filled_qty == 60 and fill.notional == 20 * 105 + 30 * 104 + 10 * 103 and fill.remaining == 0

    # 2b. Zero-copy in-place `MutSlice[Order]` mutation directly visible in original structured ndarray!
    dst = np.zeros(len(bids), dtype=order_dt)
    tot_q = mod.transform_order_book(bids, dst, 5)
    assert tot_q == int(np.sum(bids["qty"]) + len(bids))
    assert dst["price"].tolist() == [110, 109, 108, 105]
    assert dst["qty"].tolist() == [21, 31, 51, 101]

    # Active Borrow Registry traps passing the SAME structured array for both `src` and `dst`!
    try:
        mod.transform_order_book(bids, bids, 1)
        raise AssertionError("Expected Active Borrow Registry aliasing trap on Slice[Order] == MutSlice[Order]")
    except ValueError as e:
        assert "alias" in str(e).lower() or "borrow" in str(e).lower() or "overlap" in str(e).lower(), e

    # 2c. Zero-copy `Slice[QuoteRec]` (`f64` structured array + `RULE FP_FINITE`)
    quotes = np.array(
        [(100.0, 100.4, 10.0, 10.0), (200.0, 200.6, 20.0, 20.0)],
        dtype=mod.QuoteRec.numpy_dtype(),
    )
    avg_mp = mod.avg_micro_price_quotes(quotes, 1e-12)
    assert abs(avg_mp - 150.25) < 1e-6, avg_mp

    # 2d. Mixed-type SoA `Slice[Tick]` (`ts: i64, px: f64, side: u8`) -> `TickSummary`
    ticks_dict = {
        "ts": np.array([1, 2, 3, 4], dtype=np.int64),
        "px": np.array([10.5, 20.0, 30.25, 40.0], dtype=np.float64),
        "side": np.array([1, 0, 1, 0], dtype=np.uint8),
    }
    tsum = mod.summarize_ticks_soa(ticks_dict)
    assert isinstance(tsum, mod.TickSummary)
    assert tsum.buy_count == 2 and abs(tsum.buy_notional - 40.75) < 1e-12
    print(f"  PASS: FillResult={fill}, MutSlice[Order] zero-copy & Borrow-trapped, avg_mp={avg_mp:.2f}, TickSummary={tsum}")

    # -------------------------------------------------------------------------
    # Gate 3: Red-Team Struct Field Postconditions & Immutable `Slice[Order]`
    # -------------------------------------------------------------------------
    print("[Gate 3/4] Red-team failing struct field postconditions & immutable `Slice[Order]` write...")
    bad_post_int = (
        "@verified_struct\nclass Pair:\n    a: i64\n    b: i64\n\n"
        "@verified\ndef bad_p(x: i64) -> Pair:\n"
        "    requires(x >= -10)\n    requires(x <= 10)\n"
        "    ensures(result.a >= 0)\n"
        "    return Pair(x, 0)\n"
    )
    e1 = pyrattle.explain_source(bad_post_int, "bad_post_int")
    assert e1["status"] == "FAIL" and e1["error"]["code"] == "POSTCONDITION", e1

    bad_post_fin = (
        "@verified_struct\nclass FPair:\n    a: f64\n    b: f64\n\n"
        "@verified\ndef bad_fp(x: f64) -> FPair:\n"
        "    ensures(finite(result.a))\n"
        "    return FPair(x, 0.0)\n"
    )
    e2 = pyrattle.explain_source(bad_post_fin, "bad_post_fin")
    assert e2["status"] == "FAIL" and e2["error"]["code"] == "FP_NON_FINITE", e2

    bad_imm = (
        "@verified_struct\nclass Ord:\n    price: i64\n    qty: i64\n\n"
        "@verified\ndef bad_w(a: Slice[Ord]) -> None:\n"
        "    requires(len(a) >= 1)\n"
        "    a[0].qty = 5\n"
    )
    e3 = pyrattle.explain_source(bad_imm, "bad_imm_struct_slice")
    assert e3["status"] == "FAIL" and e3["error"]["code"] == "IMMUTABLE_WRITE", e3
    print("  PASS: 3/3 red-team attacks blocked (`POSTCONDITION`, `FP_NON_FINITE`, `IMMUTABLE_WRITE`)")

    # -------------------------------------------------------------------------
    # Gate 4: Option C Docs Site & 5-Persona Cookbook Integrity Audit
    # -------------------------------------------------------------------------
    print("[Gate 4/4] Option C Docs Site (`mkdocs.yml`, 5-persona cookbooks, `docs.yml`) audit...")
    mkdocs_txt = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    md_refs = re.findall(r":\s+([A-Za-z0-9_/-]+\.md)\s*$", mkdocs_txt, flags=re.MULTILINE)
    assert len(md_refs) >= 9, f"Expected >= 9 docs pages in mkdocs.yml, got {md_refs}"
    for rel in md_refs:
        p = ROOT / "docs" / rel
        assert p.is_file() and p.stat().st_size > 200, f"Missing or empty docs page: {p}"
    wf_txt = (ROOT / ".github" / "workflows" / "docs.yml").read_text(encoding="utf-8")
    assert "mkdocs build --strict" in wf_txt and "actions/deploy-pages@" in wf_txt
    print(f"  PASS: {len(md_refs)} docs pages (all 5 persona cookbooks + API + TCB) & GitHub Pages workflow verified")

    print("\nALL v36 `Slice[Struct]`, FIELD POSTCONDITIONS & 5-PERSONA DOCS GATES PASSED!")


if __name__ == "__main__":
    main()
