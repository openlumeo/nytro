#!/usr/bin/env python3
"""Zero-dependency PEP 427 self-contained platform wheel builder for Nytro.

Builds release Rust binaries (`nytro`, `nytro-check`, `nytro-mcp`, and
`libnytro_runtime.a`) and packages them alongside the pure-Python `nytro`
package into a single self-contained platform wheel:

    dist/nytro-<version>-py3-none-<platform_tag>.whl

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
    csrc = ROOT / "crates" / "nytro-runtime" / "csrc" / "nytro_runtime.c"
    if not csrc.is_file():
        raise FileNotFoundError(f"Missing C11 runtime source: {csrc}")
    cc = os.environ.get("CC") or ("clang" if shutil.which("clang") else "cc")
    obj = work_dir / "nytro_runtime.o"
    arc = work_dir / "libnytro_runtime.a"
    cflags = [cc, "-std=gnu11", "-O3", "-fPIC"]
    if not portable and os.environ.get("NYTRO_PORTABLE", "0") != "1":
        pass  # Keep runtime archive maximally portable across CPUs by default
    cflags.extend(["-c", str(csrc), "-o", str(obj)])
    subprocess.run(cflags, check=True)
    subprocess.run(["ar", "rcs", str(arc), str(obj)], check=True)
    return arc


def build_tiny_c11_shared_runtime(work_dir: Path, *, portable: bool = False) -> Path | None:
    """Compile pure-C11 process-wide shared runtime DSO (`libnytro_runtime.{dylib,so}`, ~50 KiB) on POSIX."""
    if sys.platform == "win32":
        return None
    csrc = ROOT / "crates" / "nytro-runtime" / "csrc" / "nytro_runtime.c"
    if not csrc.is_file():
        raise FileNotFoundError(f"Missing C11 runtime source: {csrc}")
    cc = os.environ.get("CC") or ("clang" if shutil.which("clang") else "cc")
    is_macos = sys.platform == "darwin"
    lib_name = "libnytro_runtime.dylib" if is_macos else "libnytro_runtime.so"
    out_path = work_dir / lib_name
    cmd = [cc, "-std=gnu11", "-O3", "-fPIC", "-shared", "-DNYTRO_BUILD_SHARED_RUNTIME"]
    if not portable and os.environ.get("NYTRO_PORTABLE", "0") != "1":
        pass  # Keep shared runtime DSO maximally portable across CPUs
    if is_macos:
        cmd.extend(["-install_name", "@rpath/libnytro_runtime.dylib"])
    cmd.append(str(csrc))
    if not is_macos:
        cmd.extend(["-lpthread", "-ldl"])
    cmd.extend(["-o", str(out_path)])
    subprocess.run(cmd, check=True)
    return out_path


def _checker_lib_filename() -> str:
    if sys.platform == "darwin":
        return "libnytro_checker.dylib"
    if sys.platform == "win32":
        return "nytro_checker.dll"
    return "libnytro_checker.so"


def prebuild_stdlib_kernels(
    work_dir: Path,
    release_dir: Path,
    *,
    portable: bool = False,
) -> Tuple[str, List[Tuple[str, bytes, int]]]:
    """AOT-compile `nytro.stdlib` `@verified` kernels for bundling into `nytro/_prebuilt/<cache_tag>/`."""
    pb_cache = work_dir / "stdlib_prebuilt_cache"
    pb_cache.mkdir(parents=True, exist_ok=True)
    ext_suffix = "pyd" if sys.platform == "win32" else "abi3.so"
    bin_ext = ".exe" if sys.platform == "win32" else ""

    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "python")
    env["NYTRO_CACHE_DIR"] = str(pb_cache)
    env["NYTRO_NYTRO_BIN"] = str(release_dir / f"nytro{bin_ext}")
    env["NYTRO_NYTRO_CHECK_BIN"] = str(release_dir / f"nytro-check{bin_ext}")
    env["NYTRO_NYTRO_MCP_BIN"] = str(release_dir / f"nytro-mcp{bin_ext}")
    checker_lib = release_dir / _checker_lib_filename()
    if checker_lib.is_file():
        env["NYTRO_CHECKER_LIB"] = str(checker_lib)
    if portable:
        env["NYTRO_PORTABLE"] = "1"
    else:
        env.pop("NYTRO_PORTABLE", None)

    driver = (
        "import inspect, sys, nytro\n"
        "from nytro import stdlib\n"
        "mods = [stdlib.ml, stdlib.finance, stdlib.codecs, stdlib.data, stdlib.stats, stdlib.audio, stdlib.vision, stdlib.serving, stdlib.reduce, stdlib.mxfp, stdlib.gpu_ops, stdlib.jsonfmt, stdlib.text, stdlib.gguf, stdlib.graph]\n"
        "built = 0\n"
        "for m in mods:\n"
        "    for name, obj in sorted(vars(m).items()):\n"
        "        if not name.startswith('get_') or name == 'get_quant_module' or not callable(obj):\n"
        "            continue\n"
        "        try:\n"
        "            sig = inspect.signature(obj)\n"
        "            if len(sig.parameters) == 0 or (m in (stdlib.reduce, stdlib.mxfp, stdlib.stats, stdlib.gpu_ops) and all(p.default is not inspect.Parameter.empty for p in sig.parameters.values())):\n"
        "                obj()\n"
        "                built += 1\n"
        "                # On Linux wheels, ALSO prebuild zero-nvcc CUDA PTX 8.0 `.abi3.so` kernels so slim runtime Docker images need zero gcc/nvcc!\n"
        "                if sys.platform == 'linux' and 'backend' in sig.parameters:\n"
        "                    obj('cuda')\n"
        "                    built += 1\n"
        "        except Exception as e:\n"
        "            print(f'[prebuild-stdlib] WARN {m.__name__}.{name}: {e}', flush=True)\n"
        "try:\n"
        "    from nytro.stdlib import crypto as _crypto\n"
        "    if hasattr(_crypto, '_load_kernels'):\n"
        "        _crypto._load_kernels()\n"
        "        built += 4\n"
        "except Exception as e:\n"
        "    print(f'[prebuild-stdlib] WARN crypto: {e}', flush=True)\n"
        "print('PREBUILT_TAG=' + nytro._prebuilt_cache_tag())\n"
        "print(f'PREBUILT_COUNT={built}')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", driver],
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Prebuild stdlib driver failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    cache_tag = ""
    for line in proc.stdout.splitlines():
        if line.startswith("PREBUILT_TAG="):
            cache_tag = line.split("=", 1)[1].strip()
    if not cache_tag:
        raise RuntimeError(f"Failed to determine prebuilt cache tag:\n{proc.stdout}\n{proc.stderr}")

    artifacts: List[Tuple[str, bytes, int]] = []
    so_pattern = f"*.{ext_suffix}"
    for so_file in sorted(pb_cache.glob(so_pattern)):
        stem = so_file.name[: -(len(ext_suffix) + 1)]
        sha_file = pb_cache / f"{so_file.name}.sha256"
        cert_file = pb_cache / f"{stem}.pyrcert"
        pyvir_file = pb_cache / f"{stem}.pyvir"
        smt2_file = pb_cache / f"{stem}.smt2"
        if not (sha_file.is_file() and cert_file.is_file() and pyvir_file.is_file()):
            continue
        for fpath, mode in (
            (so_file, 0o100755),
            (sha_file, 0o100644),
            (cert_file, 0o100644),
            (pyvir_file, 0o100644),
        ):
            artifacts.append((f"nytro/_prebuilt/{cache_tag}/{fpath.name}", fpath.read_bytes(), mode))
        if smt2_file.is_file():
            artifacts.append((f"nytro/_prebuilt/{cache_tag}/{smt2_file.name}", smt2_file.read_bytes(), 0o100644))
    return cache_tag, artifacts


def build_wheel(
    out_dir: Path,
    skip_cargo: bool = False,
    plat_tag: str | None = None,
    manylinux: bool = False,
    portable: bool = False,
    prebuild_stdlib: bool = False,
) -> Path:
    version = read_version()
    tag = plat_tag or detect_platform_tag(manylinux=manylinux)

    if not skip_cargo:
        print("[build-wheel] Running `cargo build --release`...")
        env = os.environ.copy()
        if portable:
            env["NYTRO_PORTABLE"] = "1"
        subprocess.run(
            ["cargo", "build", "--release", "--manifest-path", str(ROOT / "Cargo.toml")],
            env=env,
            check=True,
        )

    release_dir = ROOT / "target" / "release"
    ext = ".exe" if sys.platform == "win32" else ""
    exe_binaries = [
        (f"nytro{ext}", 0o100755),
        (f"nytro-check{ext}", 0o100755),
        (f"nytro-mcp{ext}", 0o100755),
    ]
    for name, _ in exe_binaries:
        path = release_dir / name
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing release artifact: {path}. Run without --skip-cargo or run `cargo build --release`."
            )

    py_dir = ROOT / "python" / "nytro"
    py_files = sorted(
        p for p in py_dir.rglob("*.py") if p.is_file() and "__pycache__" not in p.parts
    )
    if not py_files:
        raise FileNotFoundError(f"No Python files found in {py_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    wheel_name = f"nytro-{version}-py3-none-{tag}.whl"
    wheel_path = out_dir / wheel_name
    dist_info = f"nytro-{version}.dist-info"

    readme_text = (ROOT / "README.md").read_text(encoding="utf-8") if (ROOT / "README.md").is_file() else ""
    metadata = (
        f"Metadata-Version: 2.1\n"
        f"Name: nytro\n"
        f"Version: {version}\n"
        f"Summary: Formally verified, proof-carrying, bounds-elided native Python kernels with "
        f"zero-rustc C11/LLVM & Apple Metal backends, CPython abi3, foundational witness-binding TCB, and No-GIL Active Borrow Registry\n"
        f"Home-page: https://github.com/openlumeo/nytro\n"
        f"Author: Nytro Contributors\n"
        f"License: Apache-2.0 OR MIT\n"
        f"Project-URL: Homepage, https://nytro.openlumeo.com/\n"
        f"Project-URL: Repository, https://github.com/openlumeo/nytro\n"
        f"Project-URL: Issues, https://github.com/openlumeo/nytro/issues\n"
        f"Project-URL: Documentation, https://github.com/openlumeo/nytro/tree/main/docs\n"
        f"Project-URL: Changelog, https://github.com/openlumeo/nytro/blob/main/CHANGELOG.md\n"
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
        f"Generator: nytro-build-wheel ({version})\n"
        f"Root-Is-Purelib: false\n"
        f"Tag: py3-none-{tag}\n"
    ).encode("utf-8")

    entry_points = (
        "[console_scripts]\n"
        "nytro = nytro._cli:main_cli\n"
        "nytro-check = nytro._cli:main_check\n"
        "nytro-mcp = nytro._cli:main_mcp\n"
        "nytro-serve = nytro.serve:main\n"
    ).encode("utf-8")

    checker_lib_name = _checker_lib_filename()
    checker_lib_path = release_dir / checker_lib_name
    if not checker_lib_path.is_file():
        raise FileNotFoundError(
            f"Missing release artifact: {checker_lib_path}. Run without --skip-cargo or run `cargo build --release`."
        )
    checker_lib_bytes = checker_lib_path.read_bytes()

    with tempfile.TemporaryDirectory(prefix="nytro_rt_build_") as td:
        td_path = Path(td)
        rt_arc = build_tiny_c11_runtime_archive(td_path, portable=portable)
        rt_bytes = rt_arc.read_bytes()
        shared_rt_path = build_tiny_c11_shared_runtime(td_path, portable=portable)
        shared_rt_name = shared_rt_path.name if shared_rt_path is not None else None
        shared_rt_bytes = shared_rt_path.read_bytes() if shared_rt_path is not None else None
        prebuilt_tag = ""
        prebuilt_artifacts: List[Tuple[str, bytes, int]] = []
        if prebuild_stdlib:
            print("[build-wheel] Prebuilding verified `nytro.stdlib` AOT kernels...")
            prebuilt_tag, prebuilt_artifacts = prebuild_stdlib_kernels(
                td_path, release_dir, portable=portable
            )

    records: List[Tuple[str, str, str]] = []
    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for py_file in py_files:
            rel = py_file.relative_to(py_dir).as_posix()
            add_bytes(zf, records, f"nytro/{rel}", py_file.read_bytes(), mode=0o100644)

        for kname in ("ml_llama3_verified.py", "verified_gguf_bpe.py", "verified_serving_kernels.py"):
            ksrc = ROOT / "examples" / kname
            if ksrc.is_file():
                add_bytes(zf, records, f"nytro/llm/{kname}", ksrc.read_bytes(), mode=0o100644)

        for bin_name, mode in exe_binaries:
            data = (release_dir / bin_name).read_bytes()
            add_bytes(zf, records, f"nytro/_bin/{bin_name}", data, mode=mode)

        add_bytes(zf, records, f"nytro/_bin/{checker_lib_name}", checker_lib_bytes, mode=0o100755)
        add_bytes(zf, records, "nytro/_bin/libnytro_runtime.a", rt_bytes, mode=0o100644)
        if shared_rt_name is not None and shared_rt_bytes is not None:
            add_bytes(zf, records, f"nytro/_bin/{shared_rt_name}", shared_rt_bytes, mode=0o100755)

        for arcname, data, mode in prebuilt_artifacts:
            add_bytes(zf, records, arcname, data, mode=mode)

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

    pb_summary = f", prebuilt={len(prebuilt_artifacts)} files ({prebuilt_tag})" if prebuilt_artifacts else ""
    print(
        f"[PASS] Built self-contained wheel: {wheel_path} "
        f"({len(wheel_bytes) / (1024 * 1024):.2f} MiB, {len(records) + 1} files, "
        f"runtime={len(rt_bytes) / 1024:.1f} KiB, checker_ffi={len(checker_lib_bytes) / 1024:.1f} KiB{pb_summary})"
    )
    print(f"       SHA-256: {wheel_sha256}")
    print(f"       Manifest: {sums_path}")
    return wheel_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build self-contained PEP 427 wheel for Nytro")
    parser.add_argument("--skip-cargo", action="store_true", help="Skip `cargo build --release`")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "dist", help="Output directory (default: dist/)")
    parser.add_argument("--plat-tag", type=str, default=None, help="Override PEP 427 platform tag")
    parser.add_argument("--manylinux", action="store_true", help="Use manylinux_2_28_* tag on Linux hosts")
    parser.add_argument("--portable", action="store_true", help="Enable NYTRO_PORTABLE=1 during Cargo/runtime build")
    parser.add_argument(
        "--prebuild-stdlib",
        action="store_true",
        help="AOT-precompile `nytro.stdlib` verified kernels into `nytro/_prebuilt/<cache_tag>/`",
    )
    args = parser.parse_args()
    build_wheel(
        out_dir=args.out_dir,
        skip_cargo=args.skip_cargo,
        plat_tag=args.plat_tag,
        manylinux=args.manylinux,
        portable=args.portable,
        prebuild_stdlib=args.prebuild_stdlib,
    )


if __name__ == "__main__":
    main()
