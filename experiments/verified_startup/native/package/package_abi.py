#!/usr/bin/env python3
"""Generate and verify a deterministic proof-bound native ABI descriptor."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

EXPECTED = {
    "module": "receipt_scan",
    "functions": ["literal", "supplementary"],
    "obligations": 6,
    "pyvir_sha256": "a5f89de3c55d4209c39e30c11f844a6a316b2b0244903098cff64fb23a8cb418",
    "certificate_sha256": "d49e7856c4dcbc10b889c4247bbd56680da7985d2fea944d0d3ad6c2ce46b022",
    "smt2_sha256": "8d129023005438dc7beb22510ca3922e2c47ef556cc79e41635cd5ad2ab81996",
    "source_sha256": "88f6314f7d34d7ede27f28b48342983b18c59a393b071bb23a3556b24d737b03",
}
FUNCTIONS = {
    "literal": {
        "symbol": "receipt_scan_literal",
        "prototype": "nytro_status_t receipt_scan_literal(const uint8_t *buf_ptr, size_t buf_len, int64_t *out_ret)",
        "returns_via": "out_ret: int64_t (0 or 1); NYTRO_OK means valid call",
        "contract": "Returns 0 if any byte is <32 or ==127; otherwise 1. Empty input returns 1.",
    },
    "supplementary": {
        "symbol": "receipt_scan_supplementary",
        "prototype": "nytro_status_t receipt_scan_supplementary(const uint8_t *buf_ptr, size_t buf_len, int64_t *out_ret)",
        "returns_via": "out_ret: int64_t (0 or 1); NYTRO_OK means valid call",
        "contract": "Returns 1 if any byte is >=240; otherwise 0. Empty input returns 0.",
    },
}
ARTIFACT_NAMES = {
    "header": "receipt_scan.h",
    "static_library": "libreceipt_scan.a",
    "shared_library": "libreceipt_scan.so",
    "native_source": "receipt_scan_native.c",
    "smt2": "receipt_scan.smt2",
}
MANIFEST_KEYS = {
    "header": "header_sha256",
    "static_library": "static_lib_sha256",
    "shared_library": "shared_lib_sha256",
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def regular_file(directory: Path, filename: str) -> Path:
    path = directory / filename
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected regular non-symlink file: {path}")
    return path


def verify_checker(directory: Path, checker: Path) -> str:
    pyvir = regular_file(directory, "receipt_scan.pyvir")
    cert = regular_file(directory, "receipt_scan.pyrcert")
    smt2 = regular_file(directory, "receipt_scan.smt2")
    proc = subprocess.run(
        [str(checker), str(cert), "--pyvir", str(pyvir), "--smt", str(smt2)],
        check=False, capture_output=True, text=True,
    )
    output = proc.stdout + proc.stderr
    success = re.search(
        r"VERIFIED OK: module=`receipt_scan` funcs=2 obligations=6 "
        r"sha256=a5f89de3c55d\.\.4fb23a8cb418 pyvir_bound=true "
        r"completeness_audited=true witnesses_bound=true \(\d+ us\)", output,
    )
    if proc.returncode != 0 or not success:
        raise ValueError(f"independent checker rejected or incomplete: exit={proc.returncode}: {output.strip()}")
    return output


def collect_descriptor(directory: Path, source: Path, checker: Path) -> tuple[dict, str]:
    # Checker gate is deliberately first; no native export test or descriptor emission precedes it.
    checker_output = verify_checker(directory, checker)
    pyvir = regular_file(directory, "receipt_scan.pyvir")
    cert = regular_file(directory, "receipt_scan.pyrcert")
    smt2 = regular_file(directory, "receipt_scan.smt2")
    manifest_path = regular_file(directory, "receipt_scan.native-manifest.json")
    native = json.loads(manifest_path.read_text(encoding="utf-8"), object_pairs_hook=reject_duplicate_keys)
    if native.get("schema") != "nytro.native_lib.v1" or native.get("module") != EXPECTED["module"]:
        raise ValueError("native manifest schema/module mismatch")
    if native.get("backend") != "c" or native.get("python_dependency") is not False:
        raise ValueError("native manifest backend/dependency mismatch")
    if native.get("functions") != EXPECTED["functions"] or native.get("obligations_verified") != EXPECTED["obligations"]:
        raise ValueError("native manifest function/obligation mismatch")

    if sha(pyvir) != EXPECTED["pyvir_sha256"] or sha(cert) != EXPECTED["certificate_sha256"]:
        raise ValueError("canonical PyVIR/certificate digest mismatch")
    if sha(smt2) != EXPECTED["smt2_sha256"]:
        raise ValueError("canonical SMT2 digest mismatch")
    if sha(source) != EXPECTED["source_sha256"]:
        raise ValueError("receipt_scan.py source digest mismatch")
    if native.get("pyvir_sha256") != sha(pyvir) or native.get("pyrcert_sha256") != sha(cert):
        raise ValueError("native manifest does not bind exact proof bytes")

    artifacts = {key: regular_file(directory, filename) for key, filename in ARTIFACT_NAMES.items()}
    for key, manifest_key in MANIFEST_KEYS.items():
        if native.get(manifest_key) != sha(artifacts[key]):
            raise ValueError(f"native manifest {manifest_key} does not match {artifacts[key].name}")

    header = artifacts["header"].read_text(encoding="utf-8")
    for spec in FUNCTIONS.values():
        if spec["prototype"] + ";" not in header or spec["symbol"] + "_rt(" not in header:
            raise ValueError(f"generated header missing declaration: {spec['symbol']}")
    for key, flags in (("static_library", ["-g", "--defined-only"]),
                       ("shared_library", ["-D", "--defined-only"])):
        nm = subprocess.run(["nm", *flags, str(artifacts[key])], check=True, capture_output=True, text=True).stdout
        for spec in FUNCTIONS.values():
            if not re.search(r"\b" + re.escape(spec["symbol"]) + r"$", nm, re.M):
                raise ValueError(f"generated {key} missing export {spec['symbol']}")

    descriptor = {
        "schema": "nytro.native_abi.v1",
        "module": EXPECTED["module"],
        "backend": "c11",
        "toolchain": native.get("toolchain"),
        "python_dependency": False,
        "proof": {
            "pyvir": {"file": pyvir.name, "sha256": sha(pyvir)},
            "certificate": {"file": cert.name, "sha256": sha(cert)},
            "smt2": {"file": smt2.name, "sha256": sha(smt2)},
            "obligations_verified": EXPECTED["obligations"],
            "functions_verified": EXPECTED["functions"],
            "checker": "nytro-check receipt_scan.pyrcert --pyvir receipt_scan.pyvir --smt receipt_scan.smt2",
            "checker_result": "VERIFIED OK",
            "checker_flags": {
                "pyvir_bound": True,
                "completeness_audited": True,
                "witnesses_bound": True,
            },
        },
        "abi": {
            "header": "receipt_scan.h",
            "functions": FUNCTIONS,
            "status_contract": "NYTRO_OK=0; handle nonzero nytro_status_t before reading out_ret.",
        },
        "artifacts": {
            key: {"file": path.name, "sha256": sha(path)} for key, path in artifacts.items()
        },
        "source": {"file": source.name, "sha256": sha(source)},
    }
    return descriptor, checker_output


def stable_bytes(value: dict) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")


def write_atomic(path: Path, content: bytes) -> None:
    if path.is_symlink():
        raise ValueError(f"refusing symlink output: {path}")
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as temp:
        temp.write(content)
        temp_name = temp.name
    os.replace(temp_name, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=os.environ.get("NYTRO_ABI_DIR"))
    parser.add_argument("--checker", type=Path, default=os.environ.get("CHECKER_BIN"))
    parser.add_argument("--source", type=Path, default=Path(__file__).with_name("receipt_scan.py"))
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.out is None or args.checker is None:
        parser.error("set NYTRO_ABI_DIR and CHECKER_BIN or pass --out and --checker")
    directory = Path(args.out)
    checker = Path(args.checker)
    source = Path(args.source)
    if not directory.is_absolute():
        parser.error("NYTRO_ABI_DIR/--out must be an absolute path")
    if not directory.is_dir() or directory.is_symlink():
        parser.error("NYTRO_ABI_DIR/--out must be an existing non-symlink directory")
    target = directory / "abi.json"
    if not args.verify_only:
        if target.is_symlink():
            raise SystemExit(f"refusing symlink output: {target}")
        target.unlink(missing_ok=True)
    descriptor, checker_output = collect_descriptor(directory, source, checker)
    content = stable_bytes(descriptor)
    if args.verify_only:
        if not target.is_file() or target.is_symlink() or target.read_bytes() != content:
            raise SystemExit("existing abi.json is missing, tampered, or not canonical")
    else:
        write_atomic(target, content)
    log_path = directory / "nytro-check.log"
    if not log_path.is_symlink():
        write_atomic(log_path, checker_output.encode("utf-8"))
    print("VERIFIED OK: module=receipt_scan functions=2 obligations=6 flags=pyvir_bound,completeness_audited,witnesses_bound")
    print(f"ABI_SHA256={sha(target)}")

if __name__ == "__main__":
    main()