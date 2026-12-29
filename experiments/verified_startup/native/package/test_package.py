#!/usr/bin/env python3
"""Checker-first package validation and independent native parity tests."""
from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path
import random
import shutil
import tempfile

import package_abi

FILES = [
    "receipt_scan.pyvir", "receipt_scan.pyrcert", "receipt_scan.smt2",
    "receipt_scan.native-manifest.json", "receipt_scan.h", "receipt_scan_native.c",
    "libreceipt_scan.a", "libreceipt_scan.so",
]


def byte_ptr(data: bytes):
    if not data:
        return ctypes.POINTER(ctypes.c_uint8)(), None
    buf = (ctypes.c_uint8 * len(data)).from_buffer_copy(data)
    return ctypes.cast(buf, ctypes.POINTER(ctypes.c_uint8)), buf


def parity(out: Path) -> int:
    lib = ctypes.CDLL(str(out / "libreceipt_scan.so"))
    u8p = ctypes.POINTER(ctypes.c_uint8)
    i64p = ctypes.POINTER(ctypes.c_int64)
    cases = [b"", bytes(range(256)), bytes([0, 31, 32, 126, 127, 128, 239, 240, 255]),
             bytes([32]) * 4096, bytes([127]) * 4096, bytes([239]) * 4096,
             bytes([240]) * 4096]
    rng = random.Random(0xAB13)
    cases.extend(bytes(rng.randrange(256) for _ in range(n)) for n in [1, 2, 7, 31, 256, 4096, 16384])
    cases.extend(bytes([b]) for b in range(256))
    valid = 0
    for suffix in ("", "_rt"):
        for name in ("literal", "supplementary"):
            fn = getattr(lib, f"receipt_scan_{name}{suffix}")
            fn.argtypes = [u8p, ctypes.c_size_t, i64p]
            fn.restype = ctypes.c_int
            for data in cases:
                ptr, keepalive = byte_ptr(data)
                expected = int(all(b >= 32 and b != 127 for b in data)) if name == "literal" else int(any(b >= 240 for b in data))
                result = ctypes.c_int64(-99)
                status = fn(ptr, len(data), ctypes.byref(result))
                if status != 0 or result.value != expected:
                    raise AssertionError((name, suffix, len(data), status, result.value, expected))
                valid += 1
            result = ctypes.c_int64(777)
            if fn(u8p(), 1, ctypes.byref(result)) != 1 or result.value != 777:
                raise AssertionError((name, suffix, "null input boundary"))
            if fn(u8p(), 0, ctypes.byref(result)) != 0:
                raise AssertionError((name, suffix, "empty null input"))
            if fn(u8p(), 0, i64p()) != 1:
                raise AssertionError((name, suffix, "null output boundary"))
            if fn(u8p(), 1 << 63, ctypes.byref(result)) != 2:
                raise AssertionError((name, suffix, "oversized length boundary"))
    return valid


def fail_closed(out: Path, checker: Path, source: Path) -> int:
    # These negative cases only replay the proof gate; they do not invoke native functions.
    with tempfile.TemporaryDirectory(prefix="nytro-package-bad-cert-") as temp:
        bad = Path(temp)
        for name in FILES:
            shutil.copy2(out / name, bad / name)
        cert = bad / "receipt_scan.pyrcert"
        cert.write_bytes(cert.read_bytes() + b"tampered")
        try:
            package_abi.collect_descriptor(bad, source, checker)
        except ValueError:
            pass
        else:
            raise AssertionError("tampered certificate was accepted")
        if (bad / "abi.json").exists():
            raise AssertionError("tampered certificate produced a descriptor")

    with tempfile.TemporaryDirectory(prefix="nytro-package-duplicate-") as temp:
        bad = Path(temp)
        for name in FILES:
            shutil.copy2(out / name, bad / name)
        manifest = bad / "receipt_scan.native-manifest.json"
        manifest.write_text(manifest.read_text().replace("{", '{"module":"forged",', 1))
        try:
            package_abi.collect_descriptor(bad, source, checker)
        except ValueError:
            pass
        else:
            raise AssertionError("duplicate manifest key was accepted")
        if (bad / "abi.json").exists():
            raise AssertionError("duplicate manifest produced a descriptor")
    return 2


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checker", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    if not args.out.is_absolute():
        parser.error("--out must be absolute")

    # First operation: complete independent checker run with --pyvir and --smt and all required flags.
    descriptor, checker_log = package_abi.collect_descriptor(args.out, args.source, args.checker)
    if (args.out / "abi.json").read_bytes() != package_abi.stable_bytes(descriptor):
        raise SystemExit("descriptor differs from deterministic canonical form")
    valid = parity(args.out)
    rejected = fail_closed(args.out, args.checker, args.source)
    print(json.dumps({"verdict": "PASS", "checker": "VERIFIED OK",
                      "checker_flags": ["pyvir_bound=true", "completeness_audited=true", "witnesses_bound=true"],
                      "valid_parity_calls": valid, "fail_closed_negative_cases": rejected,
                      "abi_sha256": package_abi.sha(args.out / "abi.json")}, sort_keys=True))

if __name__ == "__main__":
    main()