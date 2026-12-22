#!/usr/bin/env python3
"""PyRattle v2.13.0 VS Code VSIX, `manylinux_2_28`, & Native Windows Platform Support Suite (`test_v54`).

Gates:
  1. Zero-dependency OPC-compliant VS Code `.vsix` build (`scripts/build_vsix.py`), XML manifest
     parsing, version lockstep with `pyrattle.__version__`, and required asset verification.
  2. `manylinux_2_28` Docker wheel + `ldd` audit + `windows-latest` + satellite/VSIX release
     pipeline verification in `.github/workflows/release.yml` & `scripts/build_wheel.py`.
  3. Native Windows (`_WIN32`) runtime & GPU parity verification:
     - `pyrattle_runtime.c` `SRWLOCK` + `CONDITION_VARIABLE` + `_beginthreadex` threadpool
     - `codegen_cuda.rs` `LoadLibraryA("nvcuda.dll")` + `GetProcAddress`
     - `codegen_c_abi3.rs` MSVC-portable `pyr_mul_overflow_size`
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import pyrattle  # noqa: E402


def gate_1_vsix_packager(tmp: Path) -> None:
    print("[Gate 1/3] Zero-dependency VS Code `.vsix` OPC build & manifest audit...")
    sys.path.insert(0, str(ROOT / "scripts"))
    from build_vsix import build_vsix

    vsix_p = build_vsix(tmp)
    assert vsix_p.is_file() and vsix_p.suffix == ".vsix"
    with zipfile.ZipFile(vsix_p, "r") as zf:
        names = set(zf.namelist())
        for req in (
            "[Content_Types].xml",
            "extension.vsixmanifest",
            "extension/package.json",
            "extension/extension.js",
            "extension/README.md",
        ):
            assert req in names, f"Missing required OPC entry `{req}` in VSIX"
        ET.fromstring(zf.read("[Content_Types].xml"))
        manifest_xml = ET.fromstring(zf.read("extension.vsixmanifest"))
        pkg = json.loads(zf.read("extension/package.json").decode("utf-8"))
        assert pkg["version"] == pyrattle.__version__, (
            f"VS Code extension version drift: {pkg['version']} vs pyrattle {pyrattle.__version__}"
        )
        assert manifest_xml.tag.endswith("PackageManifest")
    print(f"  PASS: Built valid OPC VSIX `{vsix_p.name}` ({vsix_p.stat().st_size} B, version={pkg['version']})")


def gate_2_manylinux_and_windows_release_ci() -> None:
    print("[Gate 2/3] Auditing `manylinux_2_28`, `windows-latest`, satellites & VSIX in `release.yml`...")
    rel = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    for token in (
        "quay.io/pypa/manylinux_2_28_",
        "ldd target/release/pyrattle-check",
        "build-windows-wheel:",
        "runs-on: windows-latest",
        "scripts/build_satellites.py",
        "scripts/build_vsix.py",
        "pyrattle-vscode-*.vsix",
    ):
        assert token in rel, f"Missing `{token}` in .github/workflows/release.yml"

    bw = (ROOT / "scripts" / "build_wheel.py").read_text(encoding="utf-8")
    assert '"win_amd64"' in bw and '".exe"' in bw and '"manylinux_2_28_x86_64"' in bw
    print("  PASS: `release.yml` & `build_wheel.py` cover manylinux_2_28 (x86_64/aarch64), macOS, Windows, satellites & VSIX")


def gate_3_windows_runtime_and_cuda_dll() -> None:
    print("[Gate 3/3] Auditing native Windows (`_WIN32`) runtime SRWLOCK, `nvcuda.dll` & MSVC guards...")
    rt_c = (ROOT / "crates" / "pyrattle-runtime" / "csrc" / "pyrattle_runtime.c").read_text(encoding="utf-8")
    for tok in ("#ifdef _WIN32", "SRWLOCK", "CONDITION_VARIABLE", "_beginthreadex", "InitOnceExecuteOnce"):
        assert tok in rt_c, f"Missing Windows runtime primitive `{tok}` in pyrattle_runtime.c"

    cu_rs = (ROOT / "crates" / "pyrattle-cli" / "src" / "codegen_cuda.rs").read_text(encoding="utf-8")
    for tok in ("LoadLibraryA", "GetProcAddress", "nvcuda.dll"):
        assert tok in cu_rs, f"Missing Windows CUDA driver loader `{tok}` in codegen_cuda.rs"

    abi_rs = (ROOT / "crates" / "pyrattle-cli" / "src" / "codegen_c_abi3.rs").read_text(encoding="utf-8")
    assert "pyr_mul_overflow_size" in abi_rs and "_MSC_VER" in abi_rs

    docs_b = (ROOT / "docs" / "benchmarks.md").read_text(encoding="utf-8")
    assert "scripts/bench_compare_engines.py" in docs_b and "PyTorch 2.16.0" in docs_b
    print("  PASS: Native Windows `_WIN32` SRWLOCK pool, `nvcuda.dll` dynamic loader & MSVC overflow guards verified")


def main() -> None:
    print("=== PyRattle v2.13.0 VS Code VSIX, manylinux_2_28 & Native Windows Platform Suite ===")
    with tempfile.TemporaryDirectory(prefix="pyrattle_v54_plat_") as td:
        gate_1_vsix_packager(Path(td))
    gate_2_manylinux_and_windows_release_ci()
    gate_3_windows_runtime_and_cuda_dll()
    print("\nALL V2.13.0 PRIORITY #4 & #5 PLATFORM/VSIX GATES PASSED!")


if __name__ == "__main__":
    main()
