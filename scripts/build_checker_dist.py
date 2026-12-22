#!/usr/bin/env python3
"""Build a standalone, auditor-pinnable `pyrattle-check` TCB release tarball.

Security & compliance teams can download, hash-pin, and run `pyrattle-check` independently
without installing the full PyRattle compiler or Python wheel.
"""

from __future__ import annotations

import hashlib
import io
import os
import platform
import re
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _read_version() -> str:
    txt = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', txt, re.M)
    assert m, "Could not parse version from pyproject.toml"
    return m.group(1)


def build_checker_tarball(out_dir: Path | None = None) -> Path:
    ver = _read_version()
    dest_dir = out_dir or (ROOT / "dist")
    dest_dir.mkdir(parents=True, exist_ok=True)

    checker_bin = ROOT / "target" / "release" / "pyrattle-check"
    if not checker_bin.is_file():
        raise FileNotFoundError(f"Missing release binary {checker_bin}; run `cargo build --release` first")

    sys_name = platform.system().lower()
    arch = platform.machine().lower()
    stem = f"pyrattle-check-{ver}-{sys_name}-{arch}"
    tar_path = dest_dir / f"{stem}.tar.gz"

    threat_model = (
        f"pyrattle-check v{ver} — Standalone Independent Foundational Proof Checker (TCB)\n"
        "Zero external Rust crate dependencies (`std` only).\n"
        "Enforces FIPS 180-4 SHA-256 PyVIR binding, closed rule allowlist, parser size caps\n"
        "(16 MiB cert/PyVIR, 200,000 obligations), FORMAT_VERSION v1/v2, and lockstep semantic\n"
        "witness auditing (`witnesses_bound=true`).\n"
    ).encode("utf-8")

    with tarfile.open(tar_path, "w:gz", format=tarfile.PAX_FORMAT) as tf:
        # 1. Executable `pyrattle-check` binary
        bin_bytes = checker_bin.read_bytes()
        ti = tarfile.TarInfo(name=f"{stem}/pyrattle-check")
        ti.size = len(bin_bytes)
        ti.mode = 0o755
        ti.mtime = 1700000000
        tf.addfile(ti, io.BytesIO(bin_bytes))

        # 2. Dual-license files (`LICENSE`, `LICENSE-APACHE`, `LICENSE-MIT`)
        for lic_name in ("LICENSE", "LICENSE-APACHE", "LICENSE-MIT"):
            lic_path = ROOT / lic_name
            if lic_path.is_file():
                lic_bytes = lic_path.read_bytes()
                ti_l = tarfile.TarInfo(name=f"{stem}/{lic_name}")
                ti_l.size = len(lic_bytes)
                ti_l.mode = 0o644
                ti_l.mtime = 1700000000
                tf.addfile(ti_l, io.BytesIO(lic_bytes))

        # 3. THREAT_MODEL.txt
        ti_t = tarfile.TarInfo(name=f"{stem}/THREAT_MODEL.txt")
        ti_t.size = len(threat_model)
        ti_t.mode = 0o644
        ti_t.mtime = 1700000000
        tf.addfile(ti_t, io.BytesIO(threat_model))

    sha = hashlib.sha256(tar_path.read_bytes()).hexdigest()
    (dest_dir / f"{stem}.tar.gz.sha256").write_text(f"{sha}  {tar_path.name}\n", encoding="utf-8")
    print(f"[PASS] Built standalone TCB tarball: {tar_path} ({tar_path.stat().st_size / 1024:.1f} KiB, sha256={sha[:16]}..)")
    return tar_path


if __name__ == "__main__":
    build_checker_tarball()
