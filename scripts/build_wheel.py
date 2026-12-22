#!/usr/bin/env python3
"""Zero-dependency PEP 427 self-contained platform wheel builder for PyRattle.

Builds release Rust binaries (`pyrattle`, `pyrattle-check`, `pyrattle-mcp`, and
`libpyrattle_runtime.a`) and packages them alongside the pure-Python `pyrattle`
package into a single self-contained platform wheel:

    dist/pyrattle-<version>-py3-none-<platform_tag>.whl

and writes `dist/SHA256SUMS.txt`. Uses only the Python standard library so it works
fully offline with zero external build dependencies.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import os
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import zipfile
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parent.parent
ZIP_TIMESTAMP = (2026, 1, 1, 0, 0, 0)


def read_version() -> str:
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, flags=re.MULTILINE)
    if not m:
        raise RuntimeError("Could not find project version in pyproject.toml")
    return m.group(1)


def detect_platform_tag(*, manylinux: bool = False) -> str:
    machine = platform.machine().lower()
    if sys.platform == "win32":
        return "win_amd64" if machine in ("amd64", "x86_64") else ("win_arm64" if machine in ("arm64", "aarch64") else "win32")
    if sys.platform == "darwin":
        if machine in ("arm64", "aarch64"):
            return "macosx_11_0_arm64"
        if machine in ("x86_64", "amd64"):
            return "macosx_10_15_x86_64"
    if sys.platform.startswith("linux") and manylinux:
        if machine in ("x86_64", "amd64"):
            return "manylinux_2_28_x86_64"
        if machine in ("arm64", "aarch64"):
            return "manylinux_2_28_aarch64"
    plat = sysconfig.get_platform().replace("-", "_").replace(".", "_")
    return plat


def record_hash(data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    b64 = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return f"sha256={b64}"


def add_bytes(
    zf: zipfile.ZipFile,
    records: List[Tuple[str, str, str]],
    arcname: str,
    data: bytes,
    mode: int = 0o100644,
) -> None:
    zi = zipfile.ZipInfo(arcname, date_time=ZIP_TIMESTAMP)
    zi.create_system = 3  # Unix POSIX permissions
    zi.external_attr = (mode & 0xFFFF) << 16
    zi.compress_type = zipfile.ZIP_DEFLATED
    zf.writestr(zi, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    records.append((arcname, record_hash(data), str(len(data))))


def build_tiny_c11_runtime_archive(work_dir: Path, *, portable: bool = False) -> Path:
    """Compile pure-C11 Active Borrow Registry (~8 KB) instead of 18 MB Rust-libstd staticlib."""
    csrc = ROOT / "crates" / "pyrattle-runtime" / "csrc" / "pyrattle_runtime.c"
    if not csrc.is_file():
        raise FileNotFoundError(f"Missing C11 runtime source: {csrc}")
    cc = os.environ.get("CC") or ("clang" if shutil.which("clang") else "cc")
    obj = work_dir / "pyrattle_runtime.o"
    arc = work_dir / "libpyrattle_runtime.a"
    cflags = [cc, "-std=gnu11", "-O3", "-fPIC"]
    if not portable and os.environ.get("PYRATTLE_PORTABLE", "0") != "1":
        pass  # Keep runtime archive maximally portable across CPUs by default
    cflags.extend(["-c", str(csrc), "-o", str(obj)])
    subprocess.run(cflags, check=True)
    subprocess.run(["ar", "rcs", str(arc), str(obj)], check=True)
    return arc


def build_wheel(
    out_dir: Path,
    skip_cargo: bool = False,
    plat_tag: str | None = None,
    manylinux: bool = False,
    portable: bool = False,
) -> Path:
    version = read_version()
    tag = plat_tag or detect_platform_tag(manylinux=manylinux)

    if not skip_cargo:
        print("[build-wheel] Running `cargo build --release`...")
        env = os.environ.copy()
        if portable:
            env["PYRATTLE_PORTABLE"] = "1"
        subprocess.run(
            ["cargo", "build", "--release", "--manifest-path", str(ROOT / "Cargo.toml")],
            env=env,
            check=True,
        )

    release_dir = ROOT / "target" / "release"
    ext = ".exe" if sys.platform == "win32" else ""
    exe_binaries = [
        (f"pyrattle{ext}", 0o100755),
        (f"pyrattle-check{ext}", 0o100755),
        (f"pyrattle-mcp{ext}", 0o100755),
    ]
    for name, _ in exe_binaries:
        path = release_dir / name
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing release artifact: {path}. Run without --skip-cargo or run `cargo build --release`."
            )

    py_dir = ROOT / "python" / "pyrattle"
    py_files = sorted(
        p for p in py_dir.rglob("*.py") if p.is_file() and "__pycache__" not in p.parts
    )
    if not py_files:
        raise FileNotFoundError(f"No Python files found in {py_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    wheel_name = f"pyrattle-{version}-py3-none-{tag}.whl"
    wheel_path = out_dir / wheel_name
    dist_info = f"pyrattle-{version}.dist-info"

    readme_text = (ROOT / "README.md").read_text(encoding="utf-8") if (ROOT / "README.md").is_file() else ""
    metadata = (
        f"Metadata-Version: 2.1\n"
        f"Name: pyrattle\n"
        f"Version: {version}\n"
        f"Summary: Formally verified, proof-carrying, bounds-elided native Python kernels with "
        f"zero-rustc C11/LLVM & Apple Metal backends, CPython abi3, foundational witness-binding TCB, and No-GIL Active Borrow Registry\n"
        f"Home-page: https://github.com/pyrattle/pyrattle\n"
        f"Author: PyRattle Contributors\n"
        f"License: Apache-2.0 OR MIT\n"
        f"Project-URL: Homepage, https://github.com/pyrattle/pyrattle\n"
        f"Project-URL: Repository, https://github.com/pyrattle/pyrattle\n"
        f"Project-URL: Issues, https://github.com/pyrattle/pyrattle/issues\n"
        f"Project-URL: Documentation, https://github.com/pyrattle/pyrattle/tree/main/docs\n"
        f"Project-URL: Changelog, https://github.com/pyrattle/pyrattle/blob/main/CHANGELOG.md\n"
        f"Keywords: formal-verification,compiler,python,smt,z3,abi3,metal,gpu,pytorch,llm,simd,memory-safety\n"
        f"Classifier: Development Status :: 4 - Beta\n"
        f"Classifier: Intended Audience :: Developers\n"
        f"Classifier: Intended Audience :: Financial and Insurance Industry\n"
        f"Classifier: Intended Audience :: Science/Research\n"
        f"Classifier: License :: OSI Approved :: Apache Software License\n"
        f"Classifier: License :: OSI Approved :: MIT License\n"
        f"Classifier: Operating System :: MacOS :: MacOS X\n"
        f"Classifier: Operating System :: POSIX :: Linux\n"
        f"Classifier: Programming Language :: C\n"
        f"Classifier: Programming Language :: Python :: 3\n"
        f"Classifier: Programming Language :: Python :: 3.9\n"
        f"Classifier: Programming Language :: Python :: 3.10\n"
        f"Classifier: Programming Language :: Python :: 3.11\n"
        f"Classifier: Programming Language :: Python :: 3.12\n"
        f"Classifier: Programming Language :: Python :: 3.13\n"
        f"Classifier: Programming Language :: Rust\n"
        f"Classifier: Topic :: Scientific/Engineering :: Artificial Intelligence\n"
        f"Classifier: Topic :: Security\n"
        f"Classifier: Topic :: Software Development :: Compilers\n"
        f"Requires-Python: >=3.9\n"
        f"Provides-Extra: numpy\n"
        f"Requires-Dist: numpy>=1.24; extra == \"numpy\"\n"
        f"Provides-Extra: llm\n"
        f"Requires-Dist: numpy>=1.24; extra == \"llm\"\n"
        f"Provides-Extra: torch\n"
        f"Requires-Dist: numpy>=1.24; extra == \"torch\"\n"
        f"Requires-Dist: torch>=2.2; extra == \"torch\"\n"
        f"Provides-Extra: dev\n"
        f"Requires-Dist: numpy>=1.24; extra == \"dev\"\n"
        f"Description-Content-Type: text/markdown\n\n"
        f"{readme_text}"
    ).encode("utf-8")

    wheel_meta = (
        f"Wheel-Version: 1.0\n"
        f"Generator: pyrattle-build-wheel ({version})\n"
        f"Root-Is-Purelib: false\n"
        f"Tag: py3-none-{tag}\n"
    ).encode("utf-8")

    entry_points = (
        "[console_scripts]\n"
        "pyrattle = pyrattle._cli:main_cli\n"
        "pyrattle-check = pyrattle._cli:main_check\n"
        "pyrattle-mcp = pyrattle._cli:main_mcp\n"
        "pyrattle-serve = pyrattle.serve:main\n"
    ).encode("utf-8")

    with tempfile.TemporaryDirectory(prefix="pyrattle_rt_build_") as td:
        rt_arc = build_tiny_c11_runtime_archive(Path(td), portable=portable)
        rt_bytes = rt_arc.read_bytes()

    records: List[Tuple[str, str, str]] = []
    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for py_file in py_files:
            rel = py_file.relative_to(py_dir).as_posix()
            add_bytes(zf, records, f"pyrattle/{rel}", py_file.read_bytes(), mode=0o100644)

        for kname in ("ml_llama3_verified.py", "verified_gguf_bpe.py", "verified_serving_kernels.py"):
            ksrc = ROOT / "examples" / kname
            if ksrc.is_file():
                add_bytes(zf, records, f"pyrattle/llm/{kname}", ksrc.read_bytes(), mode=0o100644)

        for bin_name, mode in exe_binaries:
            data = (release_dir / bin_name).read_bytes()
            add_bytes(zf, records, f"pyrattle/_bin/{bin_name}", data, mode=mode)

        add_bytes(zf, records, "pyrattle/_bin/libpyrattle_runtime.a", rt_bytes, mode=0o100644)

        add_bytes(zf, records, f"{dist_info}/METADATA", metadata, mode=0o100644)
        add_bytes(zf, records, f"{dist_info}/WHEEL", wheel_meta, mode=0o100644)
        add_bytes(zf, records, f"{dist_info}/entry_points.txt", entry_points, mode=0o100644)
        for lic_name in ("LICENSE", "LICENSE-APACHE", "LICENSE-MIT"):
            lic_path = ROOT / lic_name
            if lic_path.is_file():
                lic_bytes = lic_path.read_bytes()
                add_bytes(zf, records, f"{dist_info}/{lic_name}", lic_bytes, mode=0o100644)
                add_bytes(zf, records, f"{dist_info}/licenses/{lic_name}", lic_bytes, mode=0o100644)

        record_arc = f"{dist_info}/RECORD"
        record_lines = [f"{arc},{h},{sz}" for arc, h, sz in records]
        record_lines.append(f"{record_arc},,")
        record_bytes = ("\n".join(record_lines) + "\n").encode("utf-8")
        zi = zipfile.ZipInfo(record_arc, date_time=ZIP_TIMESTAMP)
        zi.create_system = 3
        zi.external_attr = (0o100644 & 0xFFFF) << 16
        zi.compress_type = zipfile.ZIP_DEFLATED
        zf.writestr(zi, record_bytes, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)

    wheel_bytes = wheel_path.read_bytes()
    wheel_sha256 = hashlib.sha256(wheel_bytes).hexdigest()
    sums_path = out_dir / "SHA256SUMS.txt"
    sums_path.write_text(f"{wheel_sha256}  {wheel_name}\n", encoding="utf-8")

    print(
        f"[PASS] Built self-contained wheel: {wheel_path} "
        f"({len(wheel_bytes) / (1024 * 1024):.2f} MiB, {len(records) + 1} files, "
        f"runtime={len(rt_bytes) / 1024:.1f} KiB)"
    )
    print(f"       SHA-256: {wheel_sha256}")
    print(f"       Manifest: {sums_path}")
    return wheel_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build self-contained PEP 427 wheel for PyRattle")
    parser.add_argument("--skip-cargo", action="store_true", help="Skip `cargo build --release`")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "dist", help="Output directory (default: dist/)")
    parser.add_argument("--plat-tag", type=str, default=None, help="Override PEP 427 platform tag")
    parser.add_argument("--manylinux", action="store_true", help="Use manylinux_2_28_* tag on Linux hosts")
    parser.add_argument("--portable", action="store_true", help="Enable PYRATTLE_PORTABLE=1 during Cargo/runtime build")
    args = parser.parse_args()
    build_wheel(
        out_dir=args.out_dir,
        skip_cargo=args.skip_cargo,
        plat_tag=args.plat_tag,
        manylinux=args.manylinux,
        portable=args.portable,
    )


if __name__ == "__main__":
    main()
