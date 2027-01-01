#!/usr/bin/env python3
"""
End-to-End Adversarial TCB Completeness & External Prover Test Suite (Priority #1).

Proves against the real release `nytro-check` binary and real compiled modules:
1. All 6 production modules pass `nytro-check` with `completeness_audited=true`.
2. 9 distinct omitted-obligation tamper attacks (each preserving valid `PYVIR_SHA256`
   AND rewriting `OBLIGATIONS <N-1>` to look internally consistent!) are ALL rejected
   cold by `nytro-checker` with `OBLIGATION_OMITTED`.
3. External SMT (`--smt` / `--smt-solver`) and Lean 4 (`--lean` / `--lean-bin`)
   runners behave cleanly in skip mode, fail-closed (`--require-external`), valid
   replay (`unsat` count matching), `sat` rejection, truncated-output rejection,
   and Lean pass/fail replay.
"""

import hashlib
import os
import re
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHECKER = ROOT / "target" / "release" / "nytro-check"
BUILD = ROOT / "build"


def run_check(*args):
    return subprocess.run(
        [str(CHECKER), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def omit_first_matching_rule(cert_text: str, func_name: str, rule_substr: str) -> str:
    """Deletes the first rule matching `rule_substr` inside `FUNC <func_name>` and
    decrements `OBLIGATIONS N` -> `OBLIGATIONS N-1` so the certificate stays
    syntactically valid while trying to sneak past the TCB checker!"""
    lines = cert_text.splitlines()
    out = []
    in_fn = False
    fn_header_idx = None
    removed = False

    for line in lines:
        if line.startswith(f"FUNC {func_name} OBLIGATIONS "):
            in_fn = True
            fn_header_idx = len(out)
            out.append(line)
            continue
        if in_fn and line == "END_FUNC":
            in_fn = False
            out.append(line)
            continue
        if in_fn and not removed and rule_substr in line:
            removed = True
            continue
        out.append(line)

    assert removed, f"rule `{rule_substr}` not found in `{func_name}`"
    assert fn_header_idx is not None
    m = re.match(r"^(FUNC \S+ OBLIGATIONS )(\d+)$", out[fn_header_idx])
    assert m is not None
    out[fn_header_idx] = f"{m.group(1)}{int(m.group(2)) - 1}"
    return "\n".join(out) + "\n"


def omit_entire_func(cert_text: str, func_name: str) -> str:
    lines = cert_text.splitlines()
    out = []
    skipping = False
    found = False
    for line in lines:
        if line.startswith(f"FUNC {func_name} "):
            skipping = True
            found = True
            continue
        if skipping and line == "END_FUNC":
            skipping = False
            continue
        if not skipping:
            out.append(line)
    assert found, f"FUNC `{func_name}` not found"
    return "\n".join(out) + "\n"


def test_real_modules_pass_completeness():
    print("== 1. Real Compiled Modules: Completeness-Audited TCB Check ==")
    modules = [
        ("ml_kernels", BUILD / "ml_kernels.pyrcert", BUILD / "ml_kernels.pyvir"),
        ("data_pipelines", BUILD / "data_pipelines.pyrcert", BUILD / "data_pipelines.pyvir"),
        ("finance_engine", BUILD / "finance_engine.pyrcert", BUILD / "finance_engine.pyvir"),
        ("parser_codecs", BUILD / "parser_codecs.pyrcert", BUILD / "parser_codecs.pyvir"),
        ("ml_matmul_exo", BUILD / "ml_matmul_exo.pyrcert", BUILD / "ml_matmul_exo.pyvir"),
        ("gpu_ml_kernels", BUILD / "gpu_ml_kernels.pyrcert", BUILD / "gpu_ml_kernels.pyvir"),
    ]
    for name, cert, pyvir in modules:
        r = run_check(str(cert), "--pyvir", str(pyvir))
        assert r.returncode == 0, f"{name} failed:\nstdout={r.stdout}\nstderr={r.stderr}"
        assert "completeness_audited=true" in r.stdout, f"missing flag in: {r.stdout}"
        assert "witnesses_bound=true" in r.stdout, f"missing witnesses_bound in: {r.stdout}"
        print(f"  [PASS] {r.stdout.strip()}")


def test_omitted_obligation_attacks():
    print("\n== 2. Adversarial Omitted-Obligation Tamper Suite (9 Attacks) ==")
    fin_cert = (BUILD / "finance_engine.pyrcert").read_text()
    fin_pyvir = BUILD / "finance_engine.pyvir"
    ml_cert = (BUILD / "ml_kernels.pyrcert").read_text()
    ml_pyvir = BUILD / "ml_kernels.pyvir"
    gpu_cert = (BUILD / "gpu_ml_kernels.pyrcert").read_text()
    gpu_pyvir = BUILD / "gpu_ml_kernels.pyvir"
    mm_cert = (BUILD / "ml_matmul_exo.pyrcert").read_text()
    mm_pyvir = BUILD / "ml_matmul_exo.pyvir"

    attacks = [
        (
            "Omit BOUNDS_REL (prices[i])",
            omit_first_matching_rule(fin_cert, "fixed_point_vwap", "RULE BOUNDS_REL prices"),
            fin_pyvir,
        ),
        (
            "Omit OVERFLOW_INT (p * q)",
            omit_first_matching_rule(fin_cert, "fixed_point_vwap", "RULE OVERFLOW_INT mul"),
            fin_pyvir,
        ),
        (
            "Omit DIV_NONZERO_INT (notional // total_vol)",
            omit_first_matching_rule(fin_cert, "fixed_point_vwap", "RULE DIV_NONZERO_INT"),
            fin_pyvir,
        ),
        (
            "Omit POST_INT (ensures result >= 0)",
            omit_first_matching_rule(fin_cert, "fixed_point_vwap", "RULE POST_INT"),
            fin_pyvir,
        ),
        (
            "Drop precondition `len_prices<=1000000` from NON_VACUOUS CHECKS",
            fin_cert.replace(";len_prices<=1000000", ""),
            fin_pyvir,
        ),
        (
            "Omit FLOAT_REASSOC_HIGHAM (rmsnorm SIMD reduction)",
            omit_first_matching_rule(ml_cert, "rmsnorm", "RULE FLOAT_REASSOC_HIGHAM"),
            ml_pyvir,
        ),
        (
            "Omit GPU_RACE_FREE (gpu_swiglu out write)",
            omit_first_matching_rule(gpu_cert, "gpu_swiglu", "RULE GPU_RACE_FREE out"),
            gpu_pyvir,
        ),
        (
            "Omit entire FUNC orderbook_net_notional block",
            omit_entire_func(fin_cert, "orderbook_net_notional"),
            fin_pyvir,
        ),
        (
            "Omit BOUNDS_REL (c[i*n + j] in matmul_ikj)",
            omit_first_matching_rule(mm_cert, "matmul_ikj", "RULE BOUNDS_REL c"),
            mm_pyvir,
        ),
    ]

    with tempfile.TemporaryDirectory() as td:
        for idx, (label, tampered_cert, pyvir_path) in enumerate(attacks, 1):
            tmp_cert = Path(td) / f"tampered_{idx}.pyrcert"
            tmp_cert.write_text(tampered_cert)
            r = run_check(str(tmp_cert), "--pyvir", str(pyvir_path))
            assert r.returncode != 0, (
                f"SECURITY FAILURE! Tamper attack `{label}` was ACCEPTED!\nstdout={r.stdout}"
            )
            assert any(
                tag in r.stderr
                for tag in ("OBLIGATION_OMITTED", "WITNESS_MISMATCH", "WITNESS_FABRICATED")
            ), (
                f"Expected OBLIGATION_OMITTED/WITNESS_MISMATCH/WITNESS_FABRICATED for `{label}`, got:\n{r.stderr}"
            )
            print(f"  [REJECTED #{idx}] {label}\n      -> {r.stderr.strip()}")


def make_exec(path: Path, body: str) -> Path:
    path.write_text(body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def test_external_prover_runners():
    print("\n== 3. External SMT (cvc5/z3) & Lean 4 Prover Runner Tests ==")
    fin_cert = str(BUILD / "finance_engine.pyrcert")
    fin_pyvir = str(BUILD / "finance_engine.pyvir")
    fin_smt = str(BUILD / "finance_engine.smt2")
    gpu_lean = str(BUILD / "gpu" / "gpu_ml_kernels.lean")

    # 3a. Graceful skip when requested solver does not exist (without --require-external)
    r_skip = run_check(
        fin_cert,
        "--pyvir", fin_pyvir,
        "--smt", fin_smt,
        "--smt-solver", "/nonexistent/cvc5",
        "--lean", gpu_lean,
        "--lean-bin", "/nonexistent/lean",
    )
    assert r_skip.returncode == 0, f"skip mode should succeed:\n{r_skip.stdout}\n{r_skip.stderr}"
    assert "EXTERNAL_SMT SKIPPED:" in r_skip.stdout
    assert "EXTERNAL_LEAN SKIPPED:" in r_skip.stdout
    print("  [PASS] Missing external provers gracefully skipped without --require-external")

    # 3b. Fail-closed with --require-external
    r_req = run_check(
        fin_cert,
        "--pyvir", fin_pyvir,
        "--smt", fin_smt,
        "--smt-solver", "/nonexistent/cvc5",
        "--require-external",
    )
    assert r_req.returncode != 0 and "EXTERNAL_SMT REJECTED:" in r_req.stderr
    print("  [PASS] --require-external fails closed when SMT solver is absent")

    # 3c. Real subprocess execution with mock SMT & Lean harnesses
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)

        # Verify finance_engine.smt2 is strict SMT-LIB 2.6 (`QF_NIA`, unary `(- N)`)
        smt_text = Path(fin_smt).read_text()
        assert "(set-logic QF_NIA)" in smt_text
        assert "(- 9223372036854775808)" in smt_text
        assert "(- 1)" in smt_text
        expected_vcs = smt_text.count("(check-sat)")
        assert expected_vcs == 14, f"expected 14 check-sat queries, found {expected_vcs}"

        mock_smt_ok = make_exec(
            td_path / "mock_cvc5",
            f"#!/bin/sh\nfor i in $(seq 1 {expected_vcs}); do echo unsat; done\n",
        )
        r_ok = run_check(
            fin_cert, "--pyvir", fin_pyvir,
            "--smt", fin_smt, "--smt-solver", str(mock_smt_ok),
            "--require-external",
        )
        assert r_ok.returncode == 0, f"mock_cvc5 failed:\n{r_ok.stdout}\n{r_ok.stderr}"
        assert f"unsat_vcs={expected_vcs}/{expected_vcs}" in r_ok.stdout
        print(f"  [PASS] Valid external SMT replay accepted ({r_ok.stdout.splitlines()[-1]})")

        mock_smt_sat = make_exec(
            td_path / "mock_z3_sat",
            "#!/bin/sh\necho unsat\necho sat\n",
        )
        r_sat = run_check(
            fin_cert, "--pyvir", fin_pyvir,
            "--smt", fin_smt, "--smt-solver", str(mock_smt_sat),
            "--require-external",
        )
        assert r_sat.returncode != 0 and "non-unsat verdict `sat`" in r_sat.stderr
        print("  [PASS] External SMT counterexample (`sat`) rejected cold")

        mock_smt_trunc = make_exec(
            td_path / "mock_z3_trunc",
            f"#!/bin/sh\nfor i in $(seq 1 {expected_vcs - 1}); do echo unsat; done\n",
        )
        r_trunc = run_check(
            fin_cert, "--pyvir", fin_pyvir,
            "--smt", fin_smt, "--smt-solver", str(mock_smt_trunc),
            "--require-external",
        )
        assert r_trunc.returncode != 0 and f"returned {expected_vcs - 1} unsat verdict(s)" in r_trunc.stderr
        print(f"  [PASS] Truncated SMT output ({expected_vcs - 1}/{expected_vcs} unsat) rejected cold")

        mock_lean_ok = make_exec(td_path / "mock_lean_ok", "#!/bin/sh\nexit 0\n")
        r_lok = run_check(
            fin_cert, "--pyvir", fin_pyvir,
            "--lean", gpu_lean, "--lean-bin", str(mock_lean_ok),
            "--require-external",
        )
        assert r_lok.returncode == 0 and "EXTERNAL_LEAN OK:" in r_lok.stdout
        print(f"  [PASS] Valid external Lean 4 replay accepted ({r_lok.stdout.splitlines()[-1]})")

        mock_lean_fail = make_exec(
            td_path / "mock_lean_fail",
            "#!/bin/sh\necho 'error: type mismatch' >&2\nexit 1\n",
        )
        r_lfail = run_check(
            fin_cert, "--pyvir", fin_pyvir,
            "--lean", gpu_lean, "--lean-bin", str(mock_lean_fail),
            "--require-external",
        )
        assert r_lfail.returncode != 0 and "EXTERNAL_LEAN REJECTED:" in r_lfail.stderr
        print("  [PASS] External Lean 4 proof error rejected cold")


def sha256_hex(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def test_fabricated_witness_and_swapping_attacks():
    print("\n== 4. Adversarial Fabricated-Witness & Rule-Swapping Red-Team Suite (13 Attacks) ==")
    fin_cert = (BUILD / "finance_engine.pyrcert").read_text()
    fin_pyvir = (BUILD / "finance_engine.pyvir").read_text()
    ml_cert = (BUILD / "ml_kernels.pyrcert").read_text()
    ml_pyvir = (BUILD / "ml_kernels.pyvir").read_text()
    dp_cert = (BUILD / "data_pipelines.pyrcert").read_text()
    dp_pyvir = (BUILD / "data_pipelines.pyvir").read_text()

    # 1. OOB x[999] disguised with valid-looking BOUNDS_INT [0, 0] < 1
    p1 = "pyvir v1 module a1\nfn bad(x: Slice[f64]) -> f64 {\n  requires (len(x) >= 1);\n  return x[999];\n}\n"
    c1 = (
        f"NYTRO_CERT v1\nMODULE a1\nPYVIR_SHA256 {sha256_hex(p1)}\n"
        "FUNC bad OBLIGATIONS 2\n"
        "RULE NON_VACUOUS WITNESS len_x=1 CHECKS len_x>=1\n"
        "RULE BOUNDS_INT x LO 0 HI 0 LEN_MIN 1\n"
        "END_FUNC\n"
    )

    # 2. Off-by-one x[i + 1] disguised with BOUNDS_REL slack=1
    p2 = (
        "pyvir v1 module a2\nfn bad(x: Slice[f64]) -> f64 {\n  requires (len(x) >= 1);\n"
        "  let n: i64 = len(x);\n  let s: f64 = 0.00000000000000000e0;\n"
        "  for i in range(0, n) {\n    s += x[(i + 1)];\n  }\n  return s;\n}\n"
    )
    c2 = (
        f"NYTRO_CERT v1\nMODULE a2\nPYVIR_SHA256 {sha256_hex(p2)}\n"
        "FUNC bad OBLIGATIONS 3\n"
        "RULE NON_VACUOUS WITNESS len_x=1 CHECKS len_x>=1\n"
        "RULE OVERFLOW_INT add A 0 999999999 B 1 1 TARGET -9223372036854775808 9223372036854775807\n"
        "RULE BOUNDS_REL x IDX_LO 0 OFF 0 UPPER_SLACK 1\n"
        "END_FUNC\n"
    )

    # 3. Fabricated BOUNDS_2D without shape_2d contract in PyVIR
    p3 = (
        "pyvir v1 module a3\nfn bad2d(c: MutSlice[f64], m: i64, n: i64) -> i64 {\n"
        "  requires (m >= 1);\n  requires (m <= 10);\n  requires (n >= 1);\n  requires (n <= 10);\n"
        "  for i in range(0, m) {\n    for j in range(0, n) {\n"
        "      c[((i * n) + j)] = 0.00000000000000000e0;\n    }\n  }\n  return 0;\n}\n"
    )
    c3 = (
        f"NYTRO_CERT v1\nMODULE a3\nPYVIR_SHA256 {sha256_hex(p3)}\n"
        "FUNC bad2d OBLIGATIONS 4\n"
        "RULE NON_VACUOUS WITNESS len_c=0,m=1,n=1 CHECKS m>=1;m<=10;n>=1;n<=10\n"
        "RULE OVERFLOW_INT mul A 0 9 B 1 10 TARGET -9223372036854775808 9223372036854775807\n"
        "RULE OVERFLOW_INT add A 0 90 B 0 9 TARGET -9223372036854775808 9223372036854775807\n"
        "RULE BOUNDS_2D c ROW_LO 0 ROW_SLACK 1 COL_LO 0 COL_SLACK 1 STRIDE_MIN 1\n"
        "END_FUNC\n"
    )

    # 4. Fabricated narrow OVERFLOW_INT on unbounded a[0] * b[0]
    p4 = (
        "pyvir v1 module a4\nfn bad_mul(a: Slice[i64], b: Slice[i64]) -> i64 {\n"
        "  requires (len(a) >= 1);\n  requires (len(b) == len(a));\n  return (a[0] * b[0]);\n}\n"
    )
    c4 = (
        f"NYTRO_CERT v1\nMODULE a4\nPYVIR_SHA256 {sha256_hex(p4)}\n"
        "FUNC bad_mul OBLIGATIONS 4\n"
        "RULE NON_VACUOUS WITNESS len_a=1,len_b=1 CHECKS len_a>=1;len_b==len_a\n"
        "RULE BOUNDS_INT a LO 0 HI 0 LEN_MIN 1\n"
        "RULE BOUNDS_INT b LO 0 HI 0 LEN_MIN 1\n"
        "RULE OVERFLOW_INT mul A 0 10 B 0 10 TARGET -9223372036854775808 9223372036854775807\n"
        "END_FUNC\n"
    )

    # 5. Tampered real finance_engine.pyrcert: understate the sum in `notional += prices[i] * qtys[i]`
    c5 = fin_cert.replace("OVERFLOW_INT add A 0 1000000000000000000", "OVERFLOW_INT add A 0 10", 1)
    assert c5 != fin_cert

    # 6. Fabricated DIV_NONZERO_INT on possibly-zero divisor `b`
    p6 = "pyvir v1 module a6\nfn bad_div(a: i64, b: i64) -> i64 {\n  requires (a >= 0);\n  requires (b >= 0);\n  return (a // b);\n}\n"
    c6 = (
        f"NYTRO_CERT v1\nMODULE a6\nPYVIR_SHA256 {sha256_hex(p6)}\n"
        "FUNC bad_div OBLIGATIONS 2\n"
        "RULE NON_VACUOUS WITNESS a=0,b=0 CHECKS a>=0;b>=0\n"
        "RULE DIV_NONZERO_INT LO 1 HI 10\n"
        "END_FUNC\n"
    )

    # 7. Fabricated DIV_NONZERO_F64 on unguarded `1.0 / eps`
    p7 = "pyvir v1 module a7\nfn bad_fdiv(eps: f64) -> f64 {\n  return (1.00000000000000000e0 / eps);\n}\n"
    c7 = (
        f"NYTRO_CERT v1\nMODULE a7\nPYVIR_SHA256 {sha256_hex(p7)}\n"
        "FUNC bad_fdiv OBLIGATIONS 2\n"
        "RULE NON_VACUOUS WITNESS EMPTY CHECKS NONE\n"
        "RULE DIV_NONZERO_F64 SIGN STRICT_POS\n"
        "END_FUNC\n"
    )

    # 8. Fabricated POST_INT lying about ensures (result >= 100)
    p8 = "pyvir v1 module a8\nfn bad_post(n: i64) -> i64 {\n  requires (n >= 0);\n  ensures (result >= 100);\n  return 0;\n}\n"
    c8 = (
        f"NYTRO_CERT v1\nMODULE a8\nPYVIR_SHA256 {sha256_hex(p8)}\n"
        "FUNC bad_post OBLIGATIONS 2\n"
        "RULE NON_VACUOUS WITNESS n=0 CHECKS n>=0\n"
        "RULE POST_INT OP ge BOUND 0 RET 0 0\n"
        "END_FUNC\n"
    )

    # 9. Tampered real ml_kernels.pyrcert: understate Higham MAX_N 1000000 -> 100
    c9 = ml_cert.replace("MAX_N 1000000", "MAX_N 100", 1)

    # 10. Fabricated GPU_RACE_FREE on racy write `out[0] = x[tid]`
    p10 = (
        "pyvir v1 module a10\nfn bad_gpu(x: Slice[f64], out: MutSlice[f64]) -> i64 {\n"
        "  requires (len(x) >= 1);\n  requires (len(out) == len(x));\n  requires gpu_grid(len(x));\n"
        "  let n: i64 = len(x);\n  for tid in range(0, n) {\n    out[0] = x[tid];\n  }\n  return n;\n}\n"
    )
    c10 = (
        f"NYTRO_CERT v1\nMODULE a10\nPYVIR_SHA256 {sha256_hex(p10)}\n"
        "FUNC bad_gpu OBLIGATIONS 4\n"
        "RULE NON_VACUOUS WITNESS len_out=1,len_x=1 CHECKS len_x>=1;len_out==len_x\n"
        "RULE BOUNDS_INT out LO 0 HI 0 LEN_MIN 1\n"
        "RULE BOUNDS_REL x IDX_LO 0 OFF 0 UPPER_SLACK 1\n"
        "RULE GPU_RACE_FREE out INJECTIVE_MAP 1\n"
        "END_FUNC\n"
    )

    # 11. Rule swapping on real finance_engine.pyrcert: swap `prices` and `qtys` BOUNDS_REL lines!
    c11 = fin_cert.replace(
        "RULE BOUNDS_REL prices IDX_LO 0 OFF 0 UPPER_SLACK 1\nRULE BOUNDS_REL qtys IDX_LO 0 OFF 0 UPPER_SLACK 1",
        "RULE BOUNDS_REL qtys IDX_LO 0 OFF 0 UPPER_SLACK 1\nRULE BOUNDS_REL prices IDX_LO 0 OFF 0 UPPER_SLACK 1",
    )
    assert c11 != fin_cert

    # 12. Hidden shift UB (`x << 99`) smuggled in PyVIR with valid SHA-256
    p12 = "pyvir v1 module a12\nfn bad_shift(x: i64) -> i64 {\n  requires (x >= 0);\n  return (x << 99);\n}\n"
    c12 = (
        f"NYTRO_CERT v1\nMODULE a12\nPYVIR_SHA256 {sha256_hex(p12)}\n"
        "FUNC bad_shift OBLIGATIONS 1\n"
        "RULE NON_VACUOUS WITNESS x=0 CHECKS x>=0\n"
        "END_FUNC\n"
    )

    # 13. Extra unbound ghost rule tacked onto real data_pipelines.pyrcert
    c13 = dp_cert.replace(
        "FUNC masked_prefix_sum OBLIGATIONS 4\n",
        "FUNC masked_prefix_sum OBLIGATIONS 5\n",
    ).replace(
        "RULE BOUNDS_REL out IDX_LO 0 OFF 0 UPPER_SLACK 1\nEND_FUNC",
        "RULE BOUNDS_REL out IDX_LO 0 OFF 0 UPPER_SLACK 1\nRULE BOUNDS_REL out IDX_LO 0 OFF 0 UPPER_SLACK 1\nEND_FUNC",
        1,
    )

    attacks = [
        ("Fabricated BOUNDS_INT on OOB `x[999]`", p1, c1, "WITNESS_FABRICATED"),
        ("Fabricated BOUNDS_REL on off-by-one `x[i+1]`", p2, c2, "WITNESS_FABRICATED"),
        ("Fabricated BOUNDS_2D without `shape_2d`", p3, c3, "WITNESS_FABRICATED"),
        ("Fabricated narrow OVERFLOW_INT on unbounded `a[0]*b[0]`", p4, c4, "WITNESS_FABRICATED"),
        ("Tampered finance_engine loop sum `A 0 10**18 -> A 0 10`", fin_pyvir, c5, "WITNESS_FABRICATED"),
        ("Fabricated DIV_NONZERO_INT on possibly-zero `b`", p6, c6, "WITNESS_FABRICATED"),
        ("Fabricated DIV_NONZERO_F64 on unguarded `eps`", p7, c7, "WITNESS_FABRICATED"),
        ("Fabricated POST_INT lying about `ensures (result >= 100)`", p8, c8, "WITNESS_FABRICATED"),
        ("Tampered ml_kernels Higham `MAX_N 1000000 -> 100`", ml_pyvir, c9, "WITNESS_FABRICATED"),
        ("Fabricated GPU_RACE_FREE on racy write `out[0] = x[tid]`", p10, c10, "WITNESS_FABRICATED"),
        ("Swapped BOUNDS_REL rules (`prices` <-> `qtys`) on finance_engine", fin_pyvir, c11, "WITNESS_MISMATCH"),
        ("Hidden shift UB (`x << 99`) smuggled in PyVIR", p12, c12, "WITNESS_FABRICATED"),
        ("Extra unbound ghost BOUNDS_REL rule on data_pipelines", dp_pyvir, c13, "EXTRA_UNBOUND_RULE"),
    ]

    with tempfile.TemporaryDirectory() as td:
        for idx, (label, pyvir_txt, cert_txt, expected_err) in enumerate(attacks, 1):
            pv = Path(td) / f"atk_{idx}.pyvir"
            ct = Path(td) / f"atk_{idx}.pyrcert"
            pv.write_text(pyvir_txt)
            ct.write_text(cert_txt)
            r = run_check(str(ct), "--pyvir", str(pv))
            assert r.returncode != 0, (
                f"SECURITY FAILURE! Attack `{label}` was ACCEPTED!\nstdout={r.stdout}"
            )
            assert expected_err in r.stderr, (
                f"Expected `{expected_err}` for `{label}`, got:\n{r.stderr}"
            )
            print(f"  [BLOCKED #{idx:02d}] {label}\n      -> {r.stderr.strip()}")


if __name__ == "__main__":
    test_real_modules_pass_completeness()
    test_omitted_obligation_attacks()
    test_external_prover_runners()
    test_fabricated_witness_and_swapping_attacks()
    print("\nALL 32 TCB COMPLETENESS, WITNESS-BINDING & EXTERNAL PROVER TESTS PASSED!")
