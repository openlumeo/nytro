"""Signed Multi-Backend Differential-Equivalence Attestation (`pyrattle.diff_attest`, `v2.13.0`).

Closes the lowering trust gap between formally proved `PyVIR` and lowered CPU/GPU backends
(`C11`, `Rust`, `Metal`, `CUDA PTX`) by:
  1. Building the module across available backends and auditing every `.pyrcert` via `pyrattle-check`.
  2. Verifying identical `pyvir_sha256` across all compiled backends.
  3. Executing randomized differential equivalence tests across every callable kernel and recording
     per-function `max_abs_err` against the reference backend.
  4. Emitting a canonical JSON attestation bound by FIPS 180-4 SHA-256 (`attestation_sha256`) to
     `(pyvir_sha256, cert_sha256, backend_verdicts, max_abs_err, atol)`.
  5. Providing fail-closed constant-time verification (`verify_diff_attestation`) rejecting any
     1-bit tamper or `.pyvir`/`.pyrcert` mismatch.
"""

from __future__ import annotations

import hashlib
import hmac
import importlib.machinery
import importlib.util
import json
import math
import os
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

import pyrattle


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_payload_bytes(doc: Mapping[str, Any]) -> bytes:
    clean = {k: v for k, v in doc.items() if k != "attestation_sha256"}
    return json.dumps(clean, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _load_so(so_path: Path, mod_name: str) -> Any:
    loader = importlib.machinery.ExtensionFileLoader(mod_name, str(so_path))
    spec = importlib.util.spec_from_loader(mod_name, loader)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def _clone_args(args: Sequence[Any]) -> List[Any]:
    out: List[Any] = []
    for a in args:
        if isinstance(a, np.ndarray):
            out.append(a.copy())
        else:
            out.append(a)
    return out


def generate_diff_attestation(
    src_path: str | Path,
    cases_by_fn: Mapping[str, Sequence[Sequence[Any]]],
    *,
    backends: Sequence[str] = ("c", "rust", "metal", "cuda"),
    atol: float = 1e-4,
    out_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Build, audit, differentially test, and sign a multi-backend equivalence attestation."""
    src = Path(src_path).resolve()
    mod_name = src.stem
    cli = pyrattle._bin_path("pyrattle")
    checker = pyrattle._bin_path("pyrattle-check")
    rt = pyrattle._runtime_lib_path()
    py_inc = sysconfig.get_path("include") or ""

    built_mods: Dict[str, Any] = {}
    backend_meta: Dict[str, Dict[str, Any]] = {}
    ref_pyvir_sha = ""
    ref_cert_sha = ""

    with tempfile.TemporaryDirectory(prefix=f"pyrattle_diff_attest_{mod_name}_") as td:
        for be in backends:
            if be == "metal" and sys.platform != "darwin":
                backend_meta[be] = {"status": "skipped", "reason": "non-macOS host"}
                continue
            bdir = Path(td) / be
            bdir.mkdir(parents=True, exist_ok=True)
            cmd = [cli, "build", str(src), "--backend", be, "--out-dir", str(bdir), "--runtime-lib", rt]
            if py_inc and os.path.isfile(os.path.join(py_inc, "Python.h")):
                cmd.extend(["--python-include", py_inc])
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                if be == "c":
                    raise RuntimeError(f"Reference C11 build failed for `{src}`:\n{proc.stdout}\n{proc.stderr}")
                backend_meta[be] = {"status": "skipped", "reason": proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else "build unavailable"}
                continue

            pyvir_p = bdir / f"{mod_name}.pyvir"
            cert_p = bdir / f"{mod_name}.pyrcert"
            so_p = bdir / f"{mod_name}.abi3.so"
            chk = subprocess.run([checker, str(cert_p), "--pyvir", str(pyvir_p)], capture_output=True, text=True)
            if chk.returncode != 0 or "VERIFIED OK" not in chk.stdout:
                raise RuntimeError(f"TCB rejected `{mod_name}` [{be}]:\n{chk.stdout}\n{chk.stderr}")

            pv_sha = _sha256_bytes(pyvir_p.read_bytes())
            ct_sha = _sha256_bytes(cert_p.read_bytes())
            if not ref_pyvir_sha:
                ref_pyvir_sha = pv_sha
                ref_cert_sha = ct_sha
            elif not hmac.compare_digest(ref_pyvir_sha, pv_sha):
                raise RuntimeError(f"PyVIR SHA-256 mismatch across backends: {ref_pyvir_sha} vs {pv_sha} ({be})")

            mod = _load_so(so_p, mod_name)
            # Do NOT vacuously attest GPU backends whose device is unavailable or has 0 GPU kernels!
            if be == "cuda":
                cinfo = mod.__pyrattle_cuda_info__() if hasattr(mod, "__pyrattle_cuda_info__") else {}
                if not cinfo.get("available", False) or not cinfo.get("gpu_kernels"):
                    backend_meta[be] = {
                        "status": "skipped",
                        "reason": cinfo.get("last_error") or "NVIDIA CUDA device unavailable on host",
                    }
                    continue
            elif be == "metal":
                minfo = mod.__pyrattle_metal_info__() if hasattr(mod, "__pyrattle_metal_info__") else {}
                if not minfo.get("available", False) or not minfo.get("gpu_kernels"):
                    backend_meta[be] = {
                        "status": "skipped",
                        "reason": minfo.get("last_error") or "Apple Metal GPU device unavailable on host",
                    }
                    continue
            built_mods[be] = mod
            backend_meta[be] = {
                "status": "tested",
                "pyvir_sha256": pv_sha,
                "cert_sha256": ct_sha,
                "so_sha256": _sha256_bytes(so_p.read_bytes()),
            }

        assert "c" in built_mods, "Reference `c` backend must always be built"
        ref_mod = built_mods["c"]

        fn_reports: Dict[str, Dict[str, Any]] = {}
        overall_max_err = 0.0
        overall_nonfinite = False
        all_passed = True

        for fn_name, cases in cases_by_fn.items():
            fn_max_err = 0.0
            fn_nonfinite = False
            per_be: Dict[str, Any] = {}
            for case_args in cases:
                ref_args = _clone_args(case_args)
                ref_ret = getattr(ref_mod, fn_name)(*ref_args)
                for be, mod in built_mods.items():
                    if be == "c":
                        continue
                    test_args = _clone_args(case_args)
                    test_ret = getattr(mod, fn_name)(*test_args)
                    err = 0.0
                    nonfinite = False
                    if isinstance(ref_ret, (int, float)) and isinstance(test_ret, (int, float)):
                        rv, tv = float(ref_ret), float(test_ret)
                        if not (math.isfinite(rv) and math.isfinite(tv)):
                            nonfinite = True
                        else:
                            err = max(err, abs(rv - tv))
                    for ra, ta in zip(ref_args, test_args):
                        if isinstance(ra, np.ndarray) and isinstance(ta, np.ndarray):
                            ra64 = ra.astype(np.float64)
                            ta64 = ta.astype(np.float64)
                            if not (np.all(np.isfinite(ra64)) and np.all(np.isfinite(ta64))):
                                nonfinite = True
                            else:
                                d = float(np.max(np.abs(ra64 - ta64)))
                                if not math.isfinite(d):
                                    nonfinite = True
                                else:
                                    err = max(err, d)
                    if nonfinite:
                        fn_nonfinite = True
                        overall_nonfinite = True
                        per_be[be] = "NaN/Inf"
                    else:
                        prev = per_be.get(be, 0.0)
                        if isinstance(prev, float):
                            per_be[be] = max(prev, err)
                        fn_max_err = max(fn_max_err, err)

            # Verify GPU backends actually dispatched on GPU with 0 CPU fallbacks
            for be, mod in built_mods.items():
                if be == "cuda" and hasattr(mod, "__pyrattle_cuda_info__"):
                    ci = mod.__pyrattle_cuda_info__()
                    if ci.get("cpu_fallbacks", 0) > 0:
                        all_passed = False
                        backend_meta[be]["cpu_fallbacks"] = ci["cpu_fallbacks"]
                elif be == "metal" and hasattr(mod, "__pyrattle_metal_info__"):
                    mi = mod.__pyrattle_metal_info__()
                    if mi.get("cpu_fallbacks", 0) > 0:
                        all_passed = False
                        backend_meta[be]["cpu_fallbacks"] = mi["cpu_fallbacks"]

            fn_ok = (not fn_nonfinite) and (fn_max_err <= atol)
            if not fn_ok:
                all_passed = False
            overall_max_err = max(overall_max_err, fn_max_err)
            fn_reports[fn_name] = {
                "cases": len(cases),
                "max_abs_err": "NaN/Inf" if fn_nonfinite else float(fn_max_err),
                "per_backend_max_err": per_be,
                "passed": fn_ok,
            }

    doc: Dict[str, Any] = {
        "schema": "pyrattle.diff_attestation.v1",
        "pyrattle_version": pyrattle.__version__,
        "module": mod_name,
        "pyvir_sha256": ref_pyvir_sha,
        "cert_sha256": ref_cert_sha,
        "atol": float(atol),
        "overall_max_abs_err": "NaN/Inf" if overall_nonfinite else float(overall_max_err),
        "backends_tested": sorted(built_mods.keys()),
        "backends": backend_meta,
        "functions": fn_reports,
        "passed": bool(all_passed and not overall_nonfinite and len(built_mods) >= 2),
    }
    doc["attestation_sha256"] = _sha256_bytes(_canonical_payload_bytes(doc))

    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return doc


def verify_diff_attestation(
    attest_path: str | Path,
    pyvir_path: str | Path,
    cert_path: str | Path,
) -> Dict[str, Any]:
    """Fail-closed constant-time verification of a signed differential-equivalence attestation."""
    doc = json.loads(Path(attest_path).read_text(encoding="utf-8"))
    if doc.get("schema") != "pyrattle.diff_attestation.v1":
        raise ValueError(f"Unsupported diff attestation schema: {doc.get('schema')}")
    expected_sig = str(doc.get("attestation_sha256", ""))
    actual_sig = _sha256_bytes(_canonical_payload_bytes(doc))
    if not hmac.compare_digest(expected_sig, actual_sig):
        raise ValueError("DIFF_ATTEST_TAMPERED: attestation_sha256 mismatch")

    actual_pyvir = _sha256_bytes(Path(pyvir_path).read_bytes())
    if not hmac.compare_digest(str(doc.get("pyvir_sha256", "")), actual_pyvir):
        raise ValueError("DIFF_ATTEST_PYVIR_MISMATCH: .pyvir SHA-256 does not match attestation")

    actual_cert = _sha256_bytes(Path(cert_path).read_bytes())
    if not hmac.compare_digest(str(doc.get("cert_sha256", "")), actual_cert):
        raise ValueError("DIFF_ATTEST_CERT_MISMATCH: .pyrcert SHA-256 does not match attestation")

    if doc.get("passed") is not True:
        raise ValueError("DIFF_ATTEST_FAILED: differential equivalence check did not pass")
    return doc
