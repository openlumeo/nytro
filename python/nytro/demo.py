"""10-second live interactive demo (`nytro demo`).

Runs end-to-end on the user's own hardware with zero external dependencies:
  Act 1: Compile & formally verify a fixed-point VWAP kernel -> live benchmark
         against Pure Python (and NumPy if installed), verifying exact bit-for-bit parity.
  Act 2: Feed a subtly buggy kernel (unbounded i64 overflow) -> watch Nytro refuse
         to emit a binary ("No Proof, No Binary") with an exact diagnostic.
  Act 3: Flip 1 single bit inside the compiled `.abi3.so` -> watch the standalone
         384 KiB `nytro-check --bundle` auditor reject it in microseconds pre-dlopen.
"""

from __future__ import annotations

import argparse
import array
import importlib.machinery
import importlib.util
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import sysconfig
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import nytro

_SAFE_VWAP_SRC = '''"""Verified fixed-point VWAP demo kernel (overflow, bounds, div-zero proved)."""

@verified
def fixed_point_vwap(prices: Slice[i64], qtys: Slice[i64]) -> i64:
    requires(len(prices) >= 1)
    requires(len(prices) <= 1000000)
    requires(len(qtys) == len(prices))
    requires(all_in(prices, 0, 10000000))
    requires(all_in(qtys, 0, 100000))
    ensures(result >= 0)

    n: i64 = len(prices)
    notional: i64 = 0
    total_vol: i64 = 0
    for i in range(0, n):
        p: i64 = prices[i]
        q: i64 = qtys[i]
        notional += p * q
        total_vol += q

    if total_vol > 0:
        return notional // total_vol
    return 0
'''

_BUGGY_VWAP_SRC = '''"""Intentionally unsafe VWAP (missing all_in bounds -> silent i64 overflow bug)."""

@verified
def unsafe_vwap(prices: Slice[i64], qtys: Slice[i64]) -> i64:
    requires(len(prices) >= 1)
    requires(len(prices) <= 1000000)
    requires(len(qtys) == len(prices))

    n: i64 = len(prices)
    notional: i64 = 0
    total_vol: i64 = 0
    for i in range(0, n):
        notional += prices[i] * qtys[i]
        total_vol += qtys[i]

    if total_vol > 0:
        return notional // total_vol
    return 0
'''


class _Style:
    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled

    def _wrap(self, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.enabled else text

    def bold(self, s: str) -> str:
        return self._wrap("1", s)

    def green(self, s: str) -> str:
        return self._wrap("1;32", s)

    def purple(self, s: str) -> str:
        return self._wrap("1;35", s)

    def red(self, s: str) -> str:
        return self._wrap("1;31", s)

    def dim(self, s: str) -> str:
        return self._wrap("2", s)


def _pure_python_vwap(prices: Any, qtys: Any) -> int:
    notional = 0
    total_vol = 0
    for p, q in zip(prices, qtys):
        notional += p * q
        total_vol += q
    return notional // total_vol if total_vol > 0 else 0


def _median_us(fn: Any, runs: int) -> float:
    fn()  # warmup
    samples: List[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1e6)
    return statistics.median(samples)


def _parse_rules(cert_text: str) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for line in cert_text.splitlines():
        s = line.strip()
        if s.startswith("RULE "):
            parts = s.split()
            if len(parts) >= 2:
                counts[parts[1]] = counts.get(parts[1], 0) + 1
    return dict(sorted(counts.items()))


def _load_extension(mod_name: str, so_path: Path) -> Any:
    loader = importlib.machinery.ExtensionFileLoader(mod_name, str(so_path))
    spec = importlib.util.spec_from_loader(mod_name, loader)
    if spec is None:
        raise RuntimeError(f"Could not create module spec for {so_path}")
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def _find_z3() -> Optional[str]:
    for cand in ("z3", "/opt/homebrew/bin/z3", "/usr/local/bin/z3", "/usr/bin/z3"):
        p = shutil.which(cand) if os.sep not in cand else (cand if os.path.isfile(cand) else None)
        if p:
            return p
    return None


def run_demo(ticks: int = 100_000, runs: int = 15) -> Dict[str, Any]:
    """Run all three live Nytro demo acts and return a structured result dict."""
    cli = nytro._bin_path("nytro")
    checker = nytro._bin_path("nytro-check")
    rt_lib = nytro._runtime_lib_path()
    py_inc = nytro._python_include_dir() or (sysconfig.get_path("include") or "")

    try:
        import numpy as np  # type: ignore[import-not-found]
    except ImportError:
        np = None  # type: ignore[assignment]

    with tempfile.TemporaryDirectory(prefix="nytro_demo_") as td:
        tmp = Path(td)
        safe_py = tmp / "demo_vwap.py"
        safe_py.write_text(_SAFE_VWAP_SRC, encoding="utf-8")
        out_dir = tmp / "build"
        out_dir.mkdir()

        # ------------------------------------------------------------------
        # Act 1: Compile, prove, bundle, audit & benchmark safe C11 kernel
        # ------------------------------------------------------------------
        build_cmd = [
            cli,
            "build",
            str(safe_py),
            "--out-dir",
            str(out_dir),
            "--backend",
            "c",
            "--strict-fp",
            "--runtime-lib",
            rt_lib,
        ]
        if py_inc and os.path.isfile(os.path.join(py_inc, "Python.h")):
            build_cmd.extend(["--python-include", py_inc])

        t_build0 = time.perf_counter()
        proc_build = subprocess.run(build_cmd, capture_output=True, text=True)
        build_ms = (time.perf_counter() - t_build0) * 1e3
        if proc_build.returncode != 0:
            raise RuntimeError(f"`nytro build` failed:\n{proc_build.stdout}\n{proc_build.stderr}")

        stem = out_dir / "demo_vwap"
        cert_path = Path(f"{stem}.pyrcert")
        pyvir_path = Path(f"{stem}.pyvir")
        smt_path = Path(f"{stem}.smt2")
        so_path = Path(f"{stem}.abi3.so")

        proc_bundle = subprocess.run([cli, "bundle", str(stem)], capture_output=True, text=True)
        if proc_bundle.returncode != 0:
            raise RuntimeError(f"`nytro bundle` failed:\n{proc_bundle.stdout}\n{proc_bundle.stderr}")
        bundle_path = Path(f"{stem}.nytro-bundle.json")

        # Audit clean bundle with standalone 384 KiB nytro-check
        t_chk0 = time.perf_counter()
        chk_clean = subprocess.run(
            [checker, "--bundle", str(bundle_path)],
            capture_output=True,
            text=True,
        )
        audit_clean_us = (time.perf_counter() - t_chk0) * 1e6
        if chk_clean.returncode != 0 or "VERIFIED OK" not in chk_clean.stdout:
            raise RuntimeError(f"`nytro-check --bundle` failed:\n{chk_clean.stdout}\n{chk_clean.stderr}")

        # Optional live Z3 replay on emitted SMT-LIB2
        z3_bin = _find_z3()
        z3_unsat_count: Optional[int] = None
        if z3_bin and smt_path.is_file():
            rz = subprocess.run([z3_bin, str(smt_path)], capture_output=True, text=True)
            if rz.returncode == 0:
                lines = [ln.strip() for ln in rz.stdout.splitlines() if ln.strip()]
                if lines and all(ln == "unsat" for ln in lines):
                    z3_unsat_count = len(lines)

        rules = _parse_rules(cert_path.read_text(encoding="utf-8"))
        mod = _load_extension("demo_vwap", so_path)

        # Prepare deterministic tick arrays
        if np is not None:
            idx = np.arange(ticks, dtype=np.int64)
            prices_buf = 100_00 + ((idx * 37) % 500)
            qtys_buf = 1 + ((idx * 13) % 100)
            prices_py = prices_buf.tolist()
            qtys_py = qtys_buf.tolist()
        else:
            prices_py = [100_00 + ((i * 37) % 500) for i in range(ticks)]
            qtys_py = [1 + ((i * 13) % 100) for i in range(ticks)]
            prices_buf = array.array("q", prices_py)
            qtys_buf = array.array("q", qtys_py)

        py_val = _pure_python_vwap(prices_py, qtys_py)
        nytro_val = int(mod.fixed_point_vwap(prices_buf, qtys_buf))
        exact_match = py_val == nytro_val
        if not exact_match:
            raise RuntimeError(f"Parity mismatch: python={py_val} vs nytro={nytro_val}")

        py_runs = max(3, min(7, runs))
        py_us = _median_us(lambda: _pure_python_vwap(prices_py, qtys_py), runs=py_runs)
        nytro_us = _median_us(lambda: mod.fixed_point_vwap(prices_buf, qtys_buf), runs=runs)

        numpy_us: Optional[float] = None
        nytro_attested_us: Optional[float] = None
        if np is not None:
            numpy_us = _median_us(
                lambda: int((prices_buf * qtys_buf).sum() // qtys_buf.sum()),
                runs=runs,
            )
            p_ro = nytro.attest_bounds(mod, prices_buf.copy(), 0, 10_000_000)
            q_ro = nytro.attest_bounds(mod, qtys_buf.copy(), 0, 100_000)
            nytro_attested_us = _median_us(lambda: mod.fixed_point_vwap(p_ro, q_ro), runs=runs)

        best_nytro_us = nytro_attested_us if nytro_attested_us is not None else nytro_us

        # ------------------------------------------------------------------
        # Act 2: Feed subtly buggy kernel -> No Proof, No Binary
        # ------------------------------------------------------------------
        buggy_py = tmp / "unsafe_vwap.py"
        buggy_py.write_text(_BUGGY_VWAP_SRC, encoding="utf-8")
        buggy_out = tmp / "buggy_build"
        buggy_out.mkdir()
        t_bug0 = time.perf_counter()
        proc_bug = subprocess.run(
            [cli, "verify", str(buggy_py), "--out-dir", str(buggy_out)],
            capture_output=True,
            text=True,
        )
        bug_ms = (time.perf_counter() - t_bug0) * 1e3
        bug_output = (proc_bug.stderr or proc_bug.stdout).strip()
        bug_rejected = proc_bug.returncode != 0 and not list(buggy_out.glob("*.abi3.so"))
        bug_lines = [ln.strip() for ln in bug_output.splitlines() if ln.strip()]
        bug_error_line = next((ln for ln in bug_lines if ln.startswith("error[")), bug_lines[0] if bug_lines else "Verification rejected")
        bug_ce_line = next((ln for ln in bug_lines if "counterexample" in ln), "")
        bug_help_line = next((ln for ln in bug_lines if ln.startswith("= help:")), "")

        # ------------------------------------------------------------------
        # Act 3: Flip 1 single bit in a separate copy of the .abi3.so -> tamper caught
        # (Never overwrite a live dlopen'd .so in place; on Linux ELF that corrupts
        # mapped pages and causes SIGSEGV.)
        # ------------------------------------------------------------------
        tamper_dir = tmp / "tamper_test"
        tamper_dir.mkdir()
        for src_artifact in (cert_path, pyvir_path, smt_path, so_path, bundle_path):
            if src_artifact.is_file():
                shutil.copy2(src_artifact, tamper_dir / src_artifact.name)
        tamper_so = tamper_dir / so_path.name
        tamper_bundle = tamper_dir / bundle_path.name

        so_bytes = bytearray(tamper_so.read_bytes())
        flip_offset = len(so_bytes) // 2
        before_byte = so_bytes[flip_offset]
        so_bytes[flip_offset] ^= 0x01
        after_byte = so_bytes[flip_offset]
        tamper_so.write_bytes(bytes(so_bytes))

        t_tamp0 = time.perf_counter()
        chk_tamper = subprocess.run(
            [checker, "--bundle", str(tamper_bundle)],
            capture_output=True,
            text=True,
        )
        tamper_audit_us = (time.perf_counter() - t_tamp0) * 1e6
        tamper_output = (chk_tamper.stderr or chk_tamper.stdout).strip()
        tamper_rejected = chk_tamper.returncode != 0
        tamper_reason = next(
            (ln.strip() for ln in tamper_output.splitlines() if ln.strip()),
            "Tampered binary rejected",
        )

        return {
            "nytro_version": nytro.__version__,
            "platform": f"{platform.system()} {platform.machine()}",
            "python": platform.python_version(),
            "numpy_available": np is not None,
            "z3_available": z3_bin is not None,
            "act1_speedup": {
                "ticks": ticks,
                "build_ms": round(build_ms, 1),
                "binary_bytes": len(so_bytes),
                "obligations": sum(rules.values()),
                "rules": rules,
                "z3_unsat": z3_unsat_count,
                "python_us": round(py_us, 2),
                "numpy_us": round(numpy_us, 2) if numpy_us is not None else None,
                "nytro_us": round(nytro_us, 2),
                "nytro_attested_us": round(nytro_attested_us, 2) if nytro_attested_us is not None else None,
                "speedup_vs_python": round(py_us / max(best_nytro_us, 1e-3), 1),
                "speedup_vs_numpy": round(numpy_us / max(best_nytro_us, 1e-3), 2) if numpy_us is not None else None,
                "vwap_value": nytro_val,
                "exact_match": exact_match,
                "audit_clean_us": round(audit_clean_us, 1),
            },
            "act2_bug_catch": {
                "rejected": bug_rejected,
                "elapsed_ms": round(bug_ms, 1),
                "diagnostic": bug_error_line,
                "counterexample": bug_ce_line,
                "help": bug_help_line,
                "full_output": bug_output,
            },
            "act3_tamper_block": {
                "tamper_rejected": tamper_rejected,
                "flip_offset": flip_offset,
                "byte_change": f"0x{before_byte:02x} -> 0x{after_byte:02x}",
                "audit_us": round(tamper_audit_us, 1),
                "diagnostic": tamper_reason,
            },
        }


def _format_human(res: Dict[str, Any], st: _Style) -> str:
    a1 = res["act1_speedup"]
    a2 = res["act2_bug_catch"]
    a3 = res["act3_tamper_block"]
    rule_summary = ", ".join(f"{k}({v})" for k, v in a1["rules"].items())
    lines: List[str] = []
    lines.append(st.bold(f"Nytro v{res['nytro_version']} Live Demo") + st.dim(f"  ({res['platform']} · Python {res['python']})"))
    lines.append(st.dim("=" * 72))

    # Act 1
    lines.append("")
    lines.append(st.green("[1/3] SPEED + FORMAL PROOF") + f"  Fixed-point VWAP on {a1['ticks']:,} ticks")
    z3_note = f" · Z3 {a1['z3_unsat']}/{a1['z3_unsat']} unsat" if a1["z3_unsat"] else ""
    lines.append(f"      Proved & compiled to C11 .abi3.so ({a1['binary_bytes'] / 1024:.1f} KiB) in {a1['build_ms']:.0f} ms{z3_note}")
    lines.append(f"      Discharged {a1['obligations']} obligations: {rule_summary}")
    lines.append(f"      Pure Python loop         : {a1['python_us']:9.1f} us")
    if a1["numpy_us"] is not None:
        lines.append(f"      NumPy (unchecked i64)    : {a1['numpy_us']:9.1f} us  (silent overflow risk)")
    lines.append(f"      Nytro C11 (verified)     : {a1['nytro_us']:9.1f} us  ({a1['python_us'] / max(a1['nytro_us'], 1e-3):.1f}x faster than Python)")
    if a1["nytro_attested_us"] is not None:
        vs_np = f", {a1['speedup_vs_numpy']:.2f}x vs NumPy" if a1["speedup_vs_numpy"] else ""
        lines.append(
            "      "
            + st.green(
                f"Nytro C11 (O(1) attested): {a1['nytro_attested_us']:9.1f} us  "
                f"({a1['speedup_vs_python']:.1f}x faster than Python{vs_np})"
            )
        )
    lines.append(f"      Bit-exact parity check   : vwap={a1['vwap_value']}  (exact_match={a1['exact_match']})")

    # Act 2
    lines.append("")
    lines.append(st.purple("[2/3] NO PROOF, NO BINARY") + "   Live silent i64 overflow catch")
    status2 = st.green("BLOCKED AT COMPILE TIME") if a2["rejected"] else st.red("UNEXPECTED PASS")
    lines.append(f"      Verdict                  : {status2} in {a2['elapsed_ms']:.1f} ms (0 bytes emitted)")
    lines.append(f"      Diagnostic               : {a2['diagnostic']}")
    if a2.get("counterexample"):
        lines.append(f"      Z3 counterexample        : {a2['counterexample'].lstrip('= ').strip()}")
    if a2.get("help"):
        lines.append(f"      Suggested fix            : {a2['help'].lstrip('= ').strip()}")

    # Act 3
    lines.append("")
    lines.append(st.purple("[3/3] 1-BIT TAMPER BLOCK") + "    Standalone 384 KiB nytro-check pre-dlopen audit")
    status3 = st.green("TAMPER REJECTED") if a3["tamper_rejected"] else st.red("UNEXPECTED PASS")
    lines.append(f"      Clean bundle audit       : VERIFIED OK in {a1['audit_clean_us']:.0f} us")
    lines.append(f"      Flipped 1 bit at offset  : byte {a3['flip_offset']} ({a3['byte_change']})")
    lines.append(f"      Tampered bundle verdict  : {status3} in {a3['audit_us']:.0f} us")
    lines.append(f"      Auditor message          : {a3['diagnostic']}")

    # Next steps
    lines.append("")
    lines.append(st.dim("-" * 72))
    lines.append(st.bold("Next steps:"))
    lines.append("  nytro doctor                         Check CPU, Apple Metal, NVIDIA CUDA & Z3")
    lines.append("  nytro mcp install --client cursor    Connect Claude Code, Cursor, Codex, or Gemini")
    lines.append("  https://nytro.openlumeo.com/docs     Docs & 5-persona cookbooks")
    lines.append("  https://github.com/openlumeo/nytro/tree/main/notebooks   1-click Colab notebooks")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="nytro demo",
        description="Run Nytro's 10-second live speedup, bug-catch, and 1-bit tamper demo on this machine.",
    )
    parser.add_argument("--ticks", type=int, default=100_000, help="Number of ticks for VWAP benchmark (default: 100000)")
    parser.add_argument("--runs", type=int, default=15, help="Timing iterations for median measurement (default: 15)")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit machine-readable JSON output")
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI color output")
    args = parser.parse_args(argv)

    if args.ticks < 10 or args.ticks > 1_000_000:
        sys.stderr.write("error: --ticks must be between 10 and 1000000\n")
        return 2

    res = run_demo(ticks=args.ticks, runs=max(3, args.runs))
    if args.as_json:
        print(json.dumps(res, indent=2))
    else:
        use_color = (not args.no_color) and (not os.environ.get("NO_COLOR")) and sys.stdout.isatty()
        print(_format_human(res, _Style(use_color)))
    ok = (
        res["act1_speedup"]["exact_match"]
        and res["act2_bug_catch"]["rejected"]
        and res["act3_tamper_block"]["tamper_rejected"]
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
