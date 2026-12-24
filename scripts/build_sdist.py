#!/usr/bin/env python3
"""Zero-dependency PEP 625 source distribution (`sdist`) builder for Nytro.

Produces a deterministic, PyPI-compliant `dist/nytro-<version>.tar.gz` containing
`PKG-INFO` (Metadata-Version 2.1), Rust crates, Python package, build scripts, docs,
and legal files (excluding `target/`, `build/`, `dist/`, `.git/`, and local venvs).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import re
import tarfile
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parent.parent
FIXED_MTIME = 1767225600  # 2026-01-01T00:00:00Z

INCLUDE_ROOT_FILES = [
    "Cargo.toml",
    "Cargo.lock",
    "pyproject.toml",
    "README.md",
    "CHANGELOG.md",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "CODE_OF_CONDUCT.md",
    "LICENSE",
    "action.yml",
]

INCLUDE_DIRS = [
    "crates",
    "python",
    "scripts",
    "docs",
    "examples",
]

EXCLUDE_PARTS = {
    "__pycache__",
    ".pytest_cache",
    "target",
    "build",
    "dist",
    ".git",
    ".venv",
    "venv",
    ".venv_torch",
    "models",
}
EXCLUDE_SUFFIXES = {
    ".pyc",
    ".pyo",
    ".so",
    ".dylib",
    ".dll",
    ".pyd",
    ".a",
    ".o",
    ".whl",
    ".vsix",
    ".gguf",
    ".safetensors",
    ".pt",
    ".pth",
    ".key",
    ".pem",
    ".DS_Store",
}


def read_version() -> str:
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, flags=re.MULTILINE)
    if not m:
        raise RuntimeError("Could not find project version in pyproject.toml")
    return m.group(1)


def render_pkg_info(version: str) -> bytes:
    readme = (ROOT / "README.md").read_text(encoding="utf-8") if (ROOT / "README.md").is_file() else ""
    return (
        f"Metadata-Version: 2.1\n"
        f"Name: nytro\n"
        f"Version: {version}\n"
        f"Summary: Formally verified, proof-carrying, bounds-elided native Python kernels with "
        f"zero-rustc C11/LLVM & Apple Metal backends, CPython abi3, foundational witness-binding TCB, and No-GIL Active Borrow Registry\n"
        f"Home-page: https://github.com/openlumeo/nytro\n"
        f"Author: Nytro Contributors\n"
        f"License: Nytro Non-Commercial Research License (Free for research; commercial use requires permission from info@openlumeo.com)\n"
        f"Project-URL: Homepage, https://nytro.openlumeo.com/\n"
        f"Project-URL: Repository, https://github.com/openlumeo/nytro\n"
        f"Project-URL: Issues, https://github.com/openlumeo/nytro/issues\n"
        f"Requires-Python: >=3.9\n"
        f"Description-Content-Type: text/markdown\n\n"
        f"{readme}"
    ).encode("utf-8")


def collect_source_files() -> List[Path]:
    files: List[Path] = []
    for name in INCLUDE_ROOT_FILES:
        p = ROOT / name
        if p.is_file():
            files.append(p)
    for dname in INCLUDE_DIRS:
        d = ROOT / dname
        if not d.is_dir():
            continue
        for p in sorted(d.rglob("*")):
            if not p.is_file():
                continue
            if any(part in EXCLUDE_PARTS for part in p.parts):
                continue
            if p.suffix in EXCLUDE_SUFFIXES or p.name == ".DS_Store" or p.name.startswith(".env"):
                continue
            files.append(p)
    return sorted(set(files))


def build_sdist(out_dir: Path) -> Path:
    version = read_version()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"nytro-{version}"
    sdist_path = out_dir / f"{stem}.tar.gz"
    pkg_info = render_pkg_info(version)
    files = collect_source_files()

    with tarfile.open(sdist_path, "w:gz", format=tarfile.PAX_FORMAT) as tf:
        ti_pkg = tarfile.TarInfo(name=f"{stem}/PKG-INFO")
        ti_pkg.size = len(pkg_info)
        ti_pkg.mtime = FIXED_MTIME
        ti_pkg.mode = 0o644
        ti_pkg.uid = 0
        ti_pkg.gid = 0
        ti_pkg.uname = ""
        ti_pkg.gname = ""
        tf.addfile(ti_pkg, io.BytesIO(pkg_info))

        for path in files:
            rel = path.relative_to(ROOT).as_posix()
            data = path.read_bytes()
            ti = tarfile.TarInfo(name=f"{stem}/{rel}")
            ti.size = len(data)
            ti.mtime = FIXED_MTIME
            ti.mode = 0o755 if path.suffix == ".py" and path.parent.name == "scripts" else 0o644
            ti.uid = 0
            ti.gid = 0
            ti.uname = ""
            ti.gname = ""
            tf.addfile(ti, io.BytesIO(data))

    sha = hashlib.sha256(sdist_path.read_bytes()).hexdigest()
    print(
        f"[PASS] Built source distribution: {sdist_path} "
        f"({sdist_path.stat().st_size / 1024:.1f} KiB, {len(files) + 1} files, sha256={sha[:16]}..)"
    )
    return sdist_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build deterministic PEP 625 sdist for Nytro")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "dist", help="Output directory (default: dist/)")
    args = parser.parse_args()
    build_sdist(args.out_dir)


if __name__ == "__main__":
    main()
