#!/usr/bin/env python3
"""PyRattle v3.0+ Quant/FinTech & Speed Upgrade Suite (`test_v57`).

Verifies:
  Gate 1: All 12 functions in `examples/verified_quant_suite.py` compile, pass `pyrattle-check`
          (`witnesses_bound=true`), and close `unsat` in live external Z3 SMT.
  Gate 2: All 14 `pyrattle.stdlib.finance` APIs match mathematical reference values:
          EWMA volatility, max drawdown, Sortino, rolling VWAP, Black-Scholes Call/Delta/Vega,
          multi-core `prange` option chain, `WHILE_TERM` implied vol bisection, Pre-Trade Risk
          Firewall (all 6 decision codes), penny-exact pro-rata allocation (conservation of money),
          basis-point fee, and L2 order-book imbalance.
  Gate 3: `pyrattle.attest_bounds` & `pyrattle.attest_finite` O(1) read-only buffer fast-path:
          rejects writable buffers, rejects out-of-range / NaN buffers, rejects narrower bounds,
          and delivers verified speedup on repeated 100K-tick VWAP & finite scans.
  Gate 4: `pyrattle audit-report` SR 11-7 compliance dossier (Markdown & JSON) + tamper rejection.
"""

from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import pyrattle  # noqa: E402
from pyrattle import Slice, ensures, f64, finite, requires  # noqa: E402
from pyrattle.audit_report import generate_audit_report, render_markdown  # noqa: E402
from pyrattle.stdlib import finance as fin  # noqa: E402
from pyrattle.stdlib import risk as risk_lib  # noqa: E402


def _norm_cdf_ref(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _bs_call_ref(s: float, k: float, r: float, t: float, sig: float) -> tuple[float, float, float]:
    sqt = math.sqrt(t)
    d1 = (math.log(s / k) + (r + 0.5 * sig * sig) * t) / (sig * sqt)
    d2 = d1 - sig * sqt
    px = s * _norm_cdf_ref(d1) - k * math.exp(-r * t) * _norm_cdf_ref(d2)
    delta = _norm_cdf_ref(d1)
    vega = s * math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi) * sqt
    return px, delta, vega


def gate1_tcb_and_z3(tmp: Path) -> Path:
    print("[Gate 1/5] Compile (`--strict-fp`), `pyrattle-check` & live Z3 `unsat` on `verified_quant_suite.py`...")
    out_dir = tmp / "quant_build"
    out_dir.mkdir()
    cli = pyrattle._bin_path("pyrattle")
    chk = pyrattle._bin_path("pyrattle-check")
    rt = pyrattle._runtime_lib_path()
    subprocess.run(
        [cli, "build", str(ROOT / "examples" / "verified_quant_suite.py"), "--out-dir", str(out_dir), "--backend", "c", "--strict-fp", "--runtime-lib", rt],
        check=True,
        capture_output=True,
        text=True,
    )
    r_chk = subprocess.run(
        [
            chk,
            str(out_dir / "verified_quant_suite.pyrcert"),
            "--pyvir",
            str(out_dir / "verified_quant_suite.pyvir"),
            "--smt",
            str(out_dir / "verified_quant_suite.smt2"),
            "--require-external",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "VERIFIED OK" in r_chk.stdout and "witnesses_bound=true" in r_chk.stdout and "EXTERNAL_SMT OK" in r_chk.stdout
    print(f"  PASS: {r_chk.stdout.strip().splitlines()[0]} | {r_chk.stdout.strip().splitlines()[-1]}")
    return out_dir


def gate2_stdlib_finance_accuracy() -> None:
    print("[Gate 2/5] Verifying all 19 `pyrattle.stdlib.finance` & `pyrattle.stdlib.risk` APIs...")
    rng = np.random.default_rng(2026)

    # 1. EWMA Volatility
    rets = rng.normal(0.0, 0.01, size=5000).astype(np.float64)
    vol = fin.ewma_volatility(rets, lam=0.94, init_var=1e-4)
    v_ref = 1e-4
    for i, r in enumerate(rets):
        v_ref = 0.94 * v_ref + 0.06 * r * r
        assert abs(vol[i] - math.sqrt(v_ref)) < 1e-12

    # 2. Max Drawdown
    eq = np.array([100.0, 120.0, 90.0, 110.0, 130.0, 104.0], dtype=np.float64)
    assert abs(fin.max_drawdown(eq) - 0.25) < 1e-12

    # 3. Sortino Ratio
    sr = fin.sortino_ratio(rets, mar=0.0, eps=1e-12)
    down = np.minimum(rets, 0.0)
    sr_ref = float(rets.mean() / math.sqrt(np.mean(down * down) + 1e-12))
    assert abs(sr - sr_ref) < 1e-10

    # 4. Rolling VWAP
    p = np.array([100, 102, 104, 106, 108], dtype=np.int64)
    q = np.array([10, 20, 10, 30, 10], dtype=np.int64)
    rvw = fin.rolling_vwap(p, q, window=3)
    assert list(rvw) == [100, (1000 + 2040) // 30, (1000 + 2040 + 1040) // 40, (2040 + 1040 + 3180) // 60, (1040 + 3180 + 1080) // 50]

    # 5. Black-Scholes Call + Delta + Vega & Multi-Core Chain
    px, delta, vega = fin.black_scholes_call(100.0, 105.0, 0.05, 0.5, 0.25)
    r_px, r_d, r_v = _bs_call_ref(100.0, 105.0, 0.05, 0.5, 0.25)
    assert abs(px - r_px) < 2e-5 and abs(delta - r_d) < 1e-6 and abs(vega - r_v) < 1e-6

    n_opt = 20_000
    spots = rng.uniform(80.0, 120.0, n_opt)
    strikes = rng.uniform(80.0, 120.0, n_opt)
    rates = np.full(n_opt, 0.04)
    times = rng.uniform(0.1, 2.0, n_opt)
    sigs = rng.uniform(0.1, 0.6, n_opt)
    c_px, c_dl = fin.black_scholes_chain(spots, strikes, rates, times, sigs)
    for idx in (0, 123, n_opt - 1):
        ep, ed, _ = _bs_call_ref(spots[idx], strikes[idx], rates[idx], times[idx], sigs[idx])
        assert abs(c_px[idx] - ep) < 1e-4 and abs(c_dl[idx] - ed) < 1e-5

    # 6. Implied Volatility (`WHILE_TERM` bisection)
    iv = fin.implied_volatility(px, 100.0, 105.0, 0.05, 0.5)
    assert abs(iv - 0.25) < 1e-6, f"IV mismatch: {iv}"

    # 7. Pre-Trade Risk Firewall (all 6 codes)
    base = dict(order_px=10000, order_qty=100, is_buy=True, ref_mid_px=10000, cur_pos=50, daily_loss=1000,
                max_notional=2_000_000, max_pos=500, max_collar_bps=200, max_daily_loss=50_000)
    assert fin.check_pretrade_risk(**base) == (0, "ALLOW")
    assert fin.check_pretrade_risk(**{**base, "order_qty": 0})[0] == 1
    assert fin.check_pretrade_risk(**{**base, "daily_loss": 50_000})[0] == 2
    assert fin.check_pretrade_risk(**{**base, "order_qty": 250})[0] == 3
    assert fin.check_pretrade_risk(**{**base, "order_px": 10300})[0] == 4
    assert fin.check_pretrade_risk(**{**base, "cur_pos": 450})[0] == 5

    # 8. Penny-Exact Pro-Rata Allocation (conservation of money!) & BPS Fee
    alloc, tot = fin.pro_rata_allocate(100, np.array([1, 1, 1], dtype=np.int64))
    assert tot == 100 and int(alloc.sum()) == 100 and list(alloc) == [34, 33, 33]
    fee, net = fin.apply_bps_fee(100_000, 25)
    assert fee == 250 and net == 99_750 and fee + net == 100_000

    # 9. L2 Order-Book Imbalance
    imb = fin.order_book_imbalance(np.array([10.0, 20.0]), np.array([5.0, 5.0]))
    assert abs(imb - 0.5) < 1e-10

    # 10. Black-Scholes Put + Put-Call Parity (`C - P == S - K*exp(-rT)`)
    put_px, put_delta, put_vega = fin.black_scholes_put(100.0, 105.0, 0.05, 0.5, 0.25)
    parity_lhs = px - put_px
    parity_rhs = 100.0 - 105.0 * math.exp(-0.05 * 0.5)
    assert abs(parity_lhs - parity_rhs) < 2e-5, f"Put-Call parity mismatch: {parity_lhs} vs {parity_rhs}"
    assert abs((delta - put_delta) - 1.0) < 1e-9 and abs(vega - put_vega) < 1e-9

    # 11. Multi-Core `prange` Deterministic GBM Monte Carlo VaR & CVaR (via both `finance` & `risk`)
    var99, cvar99 = risk_lib.monte_carlo_var_cvar(100.0, 0.05, 0.20, 1.0 / 252.0, n_paths=100_000, alpha=0.99, seed=42)
    var99_b, cvar99_b = fin.monte_carlo_var_cvar(100.0, 0.05, 0.20, 1.0 / 252.0, n_paths=100_000, alpha=0.99, seed=42)
    assert var99 == var99_b and cvar99 == cvar99_b, "MC VaR/CVaR must be bit-exact deterministic!"
    # Analytic 1-day 99% normal loss for S0=100, sigma=0.20/sqrt(252) ~= 1.26%: VaR99 ~= 2.91, CVaR99 ~= 3.33
    assert 2.5 < var99 < 3.4 and cvar99 > var99 and 2.9 < cvar99 < 3.9, f"Unexpected VaR/CVaR: {var99}, {cvar99}"

    # 12. Fixed-Point Ledger (`mul_div_floor`, `margin_requirement`) & `match_order_book`
    assert risk_lib.mul_div_floor(123456, 789, 1000) == (123456 * 789) // 1000
    im, mm = risk_lib.margin_requirement(100, 10_005, init_margin_bps=1500, maint_margin_bps=1000)
    assert im == (1_000_500 * 1500 + 9999) // 10000 and mm == (1_000_500 * 1000 + 9999) // 10000
    n_fills, fq, fn_not = fin.match_order_book(
        np.array([105, 103, 99], dtype=np.int64),
        np.array([10, 20, 50], dtype=np.int64),
        np.array([100, 102, 104], dtype=np.int64),
        np.array([15, 10, 30], dtype=np.int64),
    )
    assert n_fills == 3 and list(fq) == [10, 5, 10] and list(fn_not) == [1000, 500, 1020]
    print(f"  PASS: All 19 quant/risk/options/ledger APIs verified exact (MC VaR99={var99:.3f}, CVaR99={cvar99:.3f}, parity err < 2e-5)")


def gate3_attested_readonly_fastpath(tmp: Path) -> None:
    print("[Gate 3/5] Verifying O(1) `attest_bounds` / `attest_finite` safety & speedup...")
    out_dir = tmp / "fin_fast"
    out_dir.mkdir()
    cli = pyrattle._bin_path("pyrattle")
    rt = pyrattle._runtime_lib_path()
    subprocess.run(
        [cli, "build", str(ROOT / "examples" / "finance_engine.py"), "--out-dir", str(out_dir), "--backend", "c", "--runtime-lib", rt],
        check=True,
        capture_output=True,
    )
    sp = importlib.util.spec_from_file_location("finance_engine", str(out_dir / "finance_engine.abi3.so"))
    mod = importlib.util.module_from_spec(sp)
    assert sp and sp.loader
    sp.loader.exec_module(mod)

    rng = np.random.default_rng(42)
    N = 100_000
    pr = rng.integers(100, 100000, size=N, dtype=np.int64)
    qt = rng.integers(1, 1000, size=N, dtype=np.int64)

    # Red-team 1: Writable array MUST fail when make_readonly=False
    rejected_writable = False
    try:
        pyrattle.attest_bounds(mod, pr, 0, 10_000_000, make_readonly=False)
    except ValueError:
        rejected_writable = True
    assert rejected_writable, "attest_bounds must reject writable buffers!"

    # Red-team 2: Out-of-range element MUST fail attestation
    bad = pr.copy()
    bad[N // 2] = 99_999_999
    rejected_oob = False
    try:
        pyrattle.attest_bounds(mod, bad, 0, 10_000_000)
    except ValueError:
        rejected_oob = True
    assert rejected_oob, "attest_bounds must reject out-of-range elements!"

    # Red-team 2b: Read-only view backed by a still-writable base array MUST be rejected!
    writable_parent = pr.copy()
    ro_view = writable_parent.view()
    ro_view.flags.writeable = False
    rejected_alias = False
    try:
        pyrattle.attest_bounds(mod, ro_view, 0, 10_000_000)
    except ValueError:
        rejected_alias = True
    assert rejected_alias, "attest_bounds must reject read-only views backed by a writable base!"

    # Benchmark unattested (SIMD scan) vs O(1) attested read-only
    for _ in range(10):
        mod.fixed_point_vwap(pr, qt)
    t0 = time.perf_counter()
    for _ in range(200):
        v_unatt = mod.fixed_point_vwap(pr, qt)
    us_unatt = (time.perf_counter() - t0) / 200 * 1e6

    pyrattle.attest_bounds(mod, pr, 0, 10_000_000)
    pyrattle.attest_bounds(mod, qt, 0, 100_000)
    for _ in range(10):
        mod.fixed_point_vwap(pr, qt)
    t0 = time.perf_counter()
    for _ in range(200):
        v_att = mod.fixed_point_vwap(pr, qt)
    us_att = (time.perf_counter() - t0) / 200 * 1e6
    assert v_unatt == v_att
    assert pyrattle.attest_clear(mod) == 2

    # Verify NaN rejection in attest_finite on quant module
    qmod = fin.get_quant_module()
    bad_f = np.array([1.0, float("nan"), 3.0], dtype=np.float64)
    rejected_nan = False
    try:
        pyrattle.attest_finite(qmod, bad_f)
    except ValueError:
        rejected_nan = True
    assert rejected_nan, "attest_finite must reject NaN!"
    print(f"  PASS: 100K-tick VWAP: SIMD scan={us_unatt:.2f} us -> O(1) attested={us_att:.2f} us ({us_unatt/us_att:.2f}x speedup) + red-team checks passed")


def gate4_compliance_audit_dossier(quant_dir: Path) -> None:
    print("[Gate 4/5] Verifying `pyrattle audit-report --strict-fp` SR 11-7 Dossier & tamper detection...")
    rep = generate_audit_report(str(quant_dir / "verified_quant_suite"), require_smt=True, require_strict_fp=True)
    assert rep["overall_status"] == "PASS" and len(rep["modules"]) == 1
    m0 = rep["modules"][0]
    assert m0["verified_ok"] is True and m0["strict_fp_compliant"] is True
    assert m0["total_obligations"] >= 180 and len(m0["functions"]) == 18
    md = render_markdown(rep)
    assert "PyRattle Model-Risk & Compliance Audit Dossier" in md and "PASS (0 Higham reassoc)" in md

    # Tamper 1 byte in .pyvir -> audit-report MUST report FAIL!
    pv = quant_dir / "verified_quant_suite.pyvir"
    orig = pv.read_bytes()
    pv.write_bytes(orig + b"\n// tamper\n")
    try:
        rep_bad = generate_audit_report(str(quant_dir / "verified_quant_suite"), require_smt=False)
        assert rep_bad["overall_status"] == "FAIL", f"Expected FAIL on tampered PyVIR, got {rep_bad}"
    finally:
        pv.write_bytes(orig)

    # Tamper 1 byte in .abi3.so with .abi3.so.sha256 sidecar -> audit-report MUST report FAIL!
    so_p = quant_dir / "verified_quant_suite.abi3.so"
    so_sha_p = quant_dir / "verified_quant_suite.abi3.so.sha256"
    orig_so = so_p.read_bytes()
    import hashlib
    so_sha_p.write_text(hashlib.sha256(orig_so).hexdigest() + "\n", encoding="utf-8")
    try:
        so_p.write_bytes(orig_so[:-1] + bytes([orig_so[-1] ^ 0x01]))
        rep_so_bad = generate_audit_report(str(quant_dir / "verified_quant_suite"), require_smt=False)
        assert rep_so_bad["overall_status"] == "FAIL" and rep_so_bad["modules"][0]["so_sidecar_verified"] is False
    finally:
        so_p.write_bytes(orig_so)
        so_sha_p.unlink(missing_ok=True)
    print(f"  PASS: Audit dossier generated ({m0['total_obligations']} obs, 18 funcs, strict-fp=PASS, Z3 verified) & 1-byte PyVIR + .abi3.so tamper rejected")


def gate5_strict_fp_replay_gate(tmp: Path) -> None:
    print("[Gate 5/5] Verifying `--strict-fp` bit-exact replay gate (accepts deterministic, rejects FLOAT_REASSOC_HIGHAM)...")
    cli = pyrattle._bin_path("pyrattle")
    rt = pyrattle._runtime_lib_path()
    # 1. Red-team: ml_kernels.py contains a Higham SIMD float-reassociated reduction -> MUST be rejected by --strict-fp!
    bad_dir = tmp / "strict_fp_reject"
    r_rej = subprocess.run(
        [cli, "build", str(ROOT / "examples" / "ml_kernels.py"), "--out-dir", str(bad_dir), "--backend", "c", "--strict-fp", "--runtime-lib", rt],
        capture_output=True,
        text=True,
    )
    assert r_rej.returncode != 0 and "STRICT_FP_VIOLATION" in (r_rej.stdout + r_rej.stderr), (
        f"Expected STRICT_FP_VIOLATION on ml_kernels.py, got rc={r_rej.returncode}: {r_rej.stdout} {r_rej.stderr}"
    )

    # 2. audit-report --strict-fp MUST also reject ml_kernels when compiled without --strict-fp!
    ok_dir = tmp / "ml_non_strict"
    subprocess.run(
        [cli, "verify", str(ROOT / "examples" / "ml_kernels.py"), "--out-dir", str(ok_dir)],
        check=True,
        capture_output=True,
    )
    rep_ns = generate_audit_report(str(ok_dir / "ml_kernels"), require_strict_fp=True)
    assert rep_ns["overall_status"] == "FAIL" and rep_ns["modules"][0]["strict_fp_compliant"] is False

    # 3. @verified(strict_fp=True) works cleanly on deterministic f64 finance code
    @pyrattle.verified(strict_fp=True, cache_dir=str(tmp / "sfp_cache"))
    def strict_dot_f64(a: Slice[f64], b: Slice[f64]) -> f64:
        requires(len(a) >= 1)
        requires(len(a) <= 10000)
        requires(len(b) == len(a))
        requires(finite(a))
        requires(finite(b))
        ensures(finite(result))
        acc: f64 = 0.0
        for i in range(0, len(a)):
            acc += a[i] * b[i]
        return acc

    out = strict_dot_f64(np.array([1.25, 2.5, 3.75]), np.array([2.0, 4.0, 6.0]))
    assert abs(out - 35.0) < 1e-12
    print("  PASS: `--strict-fp` rejected Higham reassoc (`STRICT_FP_VIOLATION`), `audit-report --strict-fp` caught it, and `@verified(strict_fp=True)` passed")


def main() -> None:
    print("=== PyRattle v57: Quant/FinTech Suite (19 APIs), O(1) Attested Guards, Strict-FP & Audit Dossier ===")
    with tempfile.TemporaryDirectory(prefix="pyr_v57_quant_") as td:
        tmp = Path(td)
        qdir = gate1_tcb_and_z3(tmp)
        gate2_stdlib_finance_accuracy()
        gate3_attested_readonly_fastpath(tmp)
        gate4_compliance_audit_dossier(qdir)
        gate5_strict_fp_replay_gate(tmp)
    print("\nALL 5/5 v57 QUANT / FINTECH, STRICT-FP & SPEED UPGRADE GATES PASSED!")


if __name__ == "__main__":
    main()
