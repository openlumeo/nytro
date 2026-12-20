"""PyRattle Environment Diagnostics & Live Self-Test (`pyrattle doctor`).

Checks C11 compiler, `Python.h`, bundled Rust binaries (`pyrattle`, `pyrattle-check`,
`pyrattle-mcp`, `libpyrattle_runtime.a`), optional SMT solvers (`z3`/`cvc5`), optional
Python packages (`numpy`, `torch`), GPU backend readiness (Apple Silicon Metal / NVIDIA
`libcuda`), and runs a fast end-to-end compile + `pyrattle-check` + execute smoke test.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pyrattle


def _run_version(cmd: List[str]) -> Optional[str]:
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
        out = (res.stdout or res.stderr or "").strip()
        return out.splitlines()[0] if out else None
    except Exception:
        return None


def _detect_cc() -> Dict[str, Any]:
    env_cc = os.environ.get("CC", "").strip()
    candidates = [c for c in [env_cc, shutil.which("clang"), shutil.which("cc"), shutil.which("gcc")] if c]
    if not candidates:
        return {"ok": False, "path": None, "version": None}
    cc = candidates[0]
    return {"ok": True, "path": cc, "version": _run_version([cc, "--version"])}


def _detect_python_header() -> Dict[str, Any]:
    candidates: List[str] = []
    env_inc = os.environ.get("PYRATTLE_PYTHON_INCLUDE", "").strip()
    if env_inc:
        candidates.append(env_inc)
    for p in (sysconfig.get_path("include"), sysconfig.get_config_var("INCLUDEPY")):
        if p and p not in candidates:
            candidates.append(str(p))
    ver = f"{sys.version_info.major}.{sys.version_info.minor}"
    for p in (
        os.path.join(sys.base_prefix, "include", f"python{ver}"),
        f"/Library/Developer/CommandLineTools/Library/Frameworks/Python3.framework/Versions/{ver}/include/python{ver}",
        f"/Applications/Xcode.app/Contents/Developer/Library/Frameworks/Python3.framework/Versions/{ver}/include/python{ver}",
    ):
        if p not in candidates:
            candidates.append(p)
    py_cfg = shutil.which("python3-config")
    if py_cfg:
        try:
            out = subprocess.run([py_cfg, "--includes"], capture_output=True, text=True, timeout=5).stdout
            for tok in out.split():
                if tok.startswith("-I"):
                    d = tok[2:]
                    if d and d not in candidates:
                        candidates.append(d)
        except Exception:
            pass
    for inc in candidates:
        hdr = os.path.join(inc, "Python.h")
        if os.path.isfile(hdr):
            return {"ok": True, "include_dir": inc, "header": hdr}
    return {"ok": False, "include_dir": candidates[0] if candidates else None, "header": None}


def _detect_solver(name: str, extra_paths: List[str]) -> Dict[str, Any]:
    found = shutil.which(name)
    if not found:
        for p in extra_paths:
            if os.path.isfile(p) and os.access(p, os.X_OK):
                found = p
                break
    if not found:
        return {"available": False, "path": None, "version": None}
    return {"available": True, "path": found, "version": _run_version([found, "--version"])}


def _detect_gpu() -> Dict[str, Any]:
    sys_name = platform.system()
    arch = platform.machine().lower()
    metal_avail = sys_name == "Darwin" and arch in ("arm64", "aarch64")
    cuda_lib = None
    for cand in ("libcuda.so.1", "libcuda.so", ctypes.util.find_library("cuda")):
        if not cand:
            continue
        try:
            ctypes.CDLL(cand)
            cuda_lib = cand
            break
        except OSError:
            continue
    return {
        "metal_host_capable": metal_avail,
        "cuda_driver_available": cuda_lib is not None,
        "cuda_library": cuda_lib,
        "default_backend": "metal" if metal_avail else ("cuda" if cuda_lib else "c"),
    }


def _run_live_self_test() -> Dict[str, Any]:
    import array

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="pyrattle_doctor_") as td:
        src_py = Path(td) / "doctor_smoke.py"
        out_dir = Path(td) / "out"
        src_py.write_text(
            "from pyrattle import verified, requires, ensures, Slice, i64\n\n"
            "@verified\n"
            "def doctor_sum(x: Slice[i64]) -> i64:\n"
            "    requires(len(x) >= 1)\n"
            "    requires(len(x) <= 1024)\n"
            "    ensures(result >= 0)\n"
            "    total: i64 = 0\n"
            "    for i in range(0, len(x)):\n"
            "        v: i64 = x[i]\n"
            "        if v > 0 and v <= 1000:\n"
            "            total += v\n"
            "    return total\n",
            encoding="utf-8",
        )
        cli = pyrattle._bin_path("pyrattle")
        chk_bin = pyrattle._bin_path("pyrattle-check")
        py_inc = _detect_python_header().get("include_dir") or ""
        build_cmd = [cli, "build", str(src_py), "--out-dir", str(out_dir), "--backend", "c"]
        if py_inc:
            build_cmd.extend(["--python-include", py_inc])
        b_res = subprocess.run(build_cmd, capture_output=True, text=True)
        if b_res.returncode != 0:
            return {"ok": False, "error": (b_res.stderr or b_res.stdout).strip()}

        cert = out_dir / "doctor_smoke.pyrcert"
        pyvir = out_dir / "doctor_smoke.pyvir"
        so = out_dir / "doctor_smoke.abi3.so"
        c_res = subprocess.run([chk_bin, str(cert), "--pyvir", str(pyvir)], capture_output=True, text=True)
        if c_res.returncode != 0 or "witnesses_bound=true" not in c_res.stdout:
            return {"ok": False, "error": (c_res.stderr or c_res.stdout).strip()}

        spec = importlib.util.spec_from_file_location("doctor_smoke", str(so))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        got = mod.doctor_sum(array.array("q", [10, -5, 20, 12]))
        if got != 42:
            return {"ok": False, "error": f"expected 42, got {got}"}
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "ok": True,
            "result": got,
            "elapsed_ms": ms,
            "checker": c_res.stdout.strip(),
        }


def doctor(*, run_self_test: bool = True) -> Dict[str, Any]:
    """Run full PyRattle environment diagnostics and return a structured report."""
    bins: Dict[str, Any] = {}
    bins_ok = True
    for name in ("pyrattle", "pyrattle-check", "pyrattle-mcp"):
        try:
            p = pyrattle._bin_path(name)
            ok = os.path.isfile(p) and os.access(p, os.X_OK)
            bins[name] = {"ok": ok, "path": p}
            bins_ok = bins_ok and ok
        except Exception as exc:
            bins[name] = {"ok": False, "error": str(exc)}
            bins_ok = False

    try:
        rt = pyrattle._runtime_lib_path()
        rt_ok = os.path.isfile(rt)
        bins["libpyrattle_runtime.a"] = {"ok": rt_ok, "path": rt}
        bins_ok = bins_ok and rt_ok
    except Exception as exc:
        bins["libpyrattle_runtime.a"] = {"ok": False, "error": str(exc)}
        bins_ok = False

    cc = _detect_cc()
    py_hdr = _detect_python_header()
    z3 = _detect_solver("z3", ["/opt/homebrew/bin/z3", "/usr/local/bin/z3", "/usr/bin/z3"])
    cvc5 = _detect_solver("cvc5", ["/opt/homebrew/bin/cvc5", "/usr/local/bin/cvc5"])
    lean = _detect_solver("lean", ["/opt/homebrew/bin/lean"])
    gpu = _detect_gpu()

    py_pkgs: Dict[str, Optional[str]] = {}
    for pkg in ("numpy", "torch"):
        if importlib.util.find_spec(pkg) is not None:
            try:
                mod = __import__(pkg)
                py_pkgs[pkg] = getattr(mod, "__version__", "installed")
            except Exception:
                py_pkgs[pkg] = "error"
        else:
            py_pkgs[pkg] = None

    self_test: Optional[Dict[str, Any]] = None
    if run_self_test and bins_ok and cc["ok"] and py_hdr["ok"]:
        self_test = _run_live_self_test()
    elif run_self_test:
        self_test = {"ok": False, "error": "skipped due to missing prerequisite"}

    healthy = bool(bins_ok and cc["ok"] and py_hdr["ok"] and (self_test is None or self_test["ok"]))
    return {
        "healthy": healthy,
        "version": pyrattle.__version__,
        "platform": {
            "system": platform.system(),
            "machine": platform.machine(),
            "release": platform.release(),
            "python": platform.python_version(),
            "executable": sys.executable,
            "portable_mode": os.environ.get("PYRATTLE_PORTABLE", "") == "1",
        },
        "compiler": cc,
        "python_headers": py_hdr,
        "binaries": bins,
        "solvers": {"z3": z3, "cvc5": cvc5, "lean": lean},
        "packages": py_pkgs,
        "gpu": gpu,
        "self_test": self_test,
    }


def _print_report(rep: Dict[str, Any]) -> None:
    status = "HEALTHY" if rep["healthy"] else "ISSUES FOUND"
    print(f"PyRattle Doctor v{rep['version']} — [{status}]")
    p = rep["platform"]
    print(f"  Platform:  {p['system']} {p['machine']} | Python {p['python']} ({p['executable']})")
    cc = rep["compiler"]
    print(f"  C11 CC:    {'OK' if cc['ok'] else 'MISSING'} ({cc.get('path')} | {cc.get('version')})")
    hdr = rep["python_headers"]
    print(f"  Python.h:  {'OK' if hdr['ok'] else 'MISSING'} ({hdr.get('include_dir')})")
    for k, v in rep["binaries"].items():
        print(f"  Binary:    {k:<22} {'OK' if v['ok'] else 'MISSING'} ({v.get('path') or v.get('error')})")
    sol = rep["solvers"]
    z3_s = f"{sol['z3']['path']} ({sol['z3']['version']})" if sol["z3"]["available"] else "not installed (optional)"
    print(f"  Z3 SMT:    {z3_s}")
    pkgs = rep["packages"]
    print(f"  Packages:  numpy={pkgs.get('numpy') or 'not installed'}, torch={pkgs.get('torch') or 'not installed'}")
    gpu = rep["gpu"]
    print(
        f"  GPU Ready: metal={gpu['metal_host_capable']}, cuda_driver={gpu['cuda_driver_available']} "
        f"(default_backend={gpu['default_backend']})"
    )
    st = rep.get("self_test")
    if st is not None:
        if st["ok"]:
            print(f"  Self-Test: PASS ({st['elapsed_ms']} ms) -> {st['checker']}")
        else:
            print(f"  Self-Test: FAIL -> {st.get('error')}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="pyrattle doctor", description="Diagnose PyRattle environment & run smoke test.")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON diagnostics.")
    parser.add_argument("--no-self-test", action="store_true", help="Skip live compile+verify+execute smoke test.")
    args = parser.parse_args(argv)
    rep = doctor(run_self_test=not args.no_self_test)
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        _print_report(rep)
    return 0 if rep["healthy"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
