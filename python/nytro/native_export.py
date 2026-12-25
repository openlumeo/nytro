"""Zero-Python Native Library Exporter (`nytro.export_native_lib`).

Exports verified Python `@verified` modules or functions directly to standalone
C11 / C++20 static (`lib<mod>.a`) & shared (`lib<mod>.dylib`/`.so`) libraries,
headers (`<mod>.h` with C++20 `std::span` wrappers), `CMakeLists.txt`,
pkg-config (`.pc`), cryptographic provenance manifests, and optional safe
zero-dependency Rust crates (`<mod>_rs/`).

Zero `Python.h` and zero `libpython` dependency in emitted artifacts.
"""

from __future__ import annotations

import inspect
import json
import subprocess
import tempfile
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Union


@dataclass(frozen=True)
class NativeLibReport:
    module_name: str
    out_dir: Path
    strict_fp: bool
    python_dependency: bool
    obligations_verified: int
    functions: List[str]
    pyvir_sha256: str
    pyrcert_sha256: str
    header_path: Path
    header_sha256: str
    static_lib_path: Path
    static_lib_sha256: str
    shared_lib_path: Path
    shared_lib_sha256: str
    cmake_path: Path
    pkgconfig_path: Path
    manifest_path: Path
    pyvir_path: Path
    cert_path: Path
    smt2_path: Path
    rust_crate_dir: Optional[Path] = None
    backend: str = "c"
    toolchain: str = "cc"
    gpu_artifact_path: Optional[Path] = None
    gpu_kernels: Optional[List[str]] = None
    import_lib_path: Optional[Path] = None
    hard_realtime: bool = False
    inline_header_path: Optional[Path] = None
    structs: Optional[List[str]] = None


def _extract_verified_source(target: Any) -> str:
    """Extract clean source code for a `@verified` Python function (or callable)."""
    import nytro

    if target in nytro._REGISTRY:
        info = nytro._REGISTRY[target]
        src = info.get("source")
        if isinstance(src, str) and src.strip():
            return src
    raw = textwrap.dedent(inspect.getsource(target))
    lines = raw.splitlines()
    # Keep `@verified` header if present; otherwise prepend `@verified`.
    has_decorator = any(ln.lstrip().startswith("@verified") for ln in lines[:4])
    if not has_decorator:
        raw = "@verified\n" + raw
    return raw


def export_native_lib(
    source_or_fn: Union[str, Path, Any],
    out_dir: Union[str, Path],
    *,
    strict_fp: bool = False,
    emit_rust_crate: bool = False,
    backend: str = "c",
    hard_realtime: bool = False,
    emit_header_only: bool = False,
    module_name: Optional[str] = None,
) -> NativeLibReport:
    """Compile a verified Python file, source string, or `@verified` function
    into a standalone zero-Python C11 / C++20 native library (+ optional Rust crate).

    Parameters
    ----------
    source_or_fn:
        Path to a `.py` file, raw Python source string containing `@verified`
        functions, or a live `@verified` Python function object.
    out_dir:
        Output directory where `<mod>.h`, `lib<mod>.a`, `lib<mod>.{dylib|so}`,
        `CMakeLists.txt`, `nytro-<mod>.pc`, `.pyvir`, `.pyrcert`, `.smt2`,
        `<mod>.native-manifest.json`, and optional `<mod>_rs/` are written.
    strict_fp:
        If True, compiles with `-ffp-contract=off -fno-fast-math` and rejects
        `FLOAT_REASSOC_HIGHAM` for bit-exact ARM64 <-> x86_64 and Python <-> C++20 parity.
    emit_rust_crate:
        If True, also emits a zero-dependency safe Rust crate `<mod>_rs/` wrapping `lib<mod>.a`.
    module_name:
        Optional module name when passing raw source text or a callable.
    """
    from nytro import _bin_path

    out_path = Path(out_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    nytro_bin = _bin_path("nytro")

    tmp_dir_ctx = None
    try:
        if isinstance(source_or_fn, Path) or (
            isinstance(source_or_fn, str)
            and "\n" not in source_or_fn
            and Path(source_or_fn).is_file()
        ):
            input_py = Path(source_or_fn).resolve()
            mod_name = input_py.stem.replace("-", "_")
        else:
            if callable(source_or_fn):
                src_text = _extract_verified_source(source_or_fn)
                mod_name = (module_name or getattr(source_or_fn, "__name__", "nytro_kernel")).replace(
                    "-", "_"
                )
            elif isinstance(source_or_fn, str):
                src_text = source_or_fn
                mod_name = (module_name or "nytro_kernel").replace("-", "_")
            else:
                raise TypeError(
                    "source_or_fn must be a .py file path, Python source string, or @verified function"
                )
            tmp_dir_ctx = tempfile.TemporaryDirectory(prefix="nytro_native_export_")
            input_py = Path(tmp_dir_ctx.name) / f"{mod_name}.py"
            input_py.write_text(src_text, encoding="utf-8")

        cmd = [
            nytro_bin,
            "build",
            str(input_py),
            "--emit-c-lib",
            "--backend",
            backend,
            "--out-dir",
            str(out_path),
        ]
        if emit_rust_crate:
            cmd.append("--emit-rust-crate")
        if strict_fp:
            cmd.append("--strict-fp")
        if hard_realtime:
            cmd.append("--hard-realtime")
        if emit_header_only:
            cmd.append("--emit-header-only")

        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()
            raise RuntimeError(f"Nytro native library export failed:\n{detail}")

        manifest_path = out_path / f"{mod_name}.native-manifest.json"
        if not manifest_path.is_file():
            raise RuntimeError(f"Missing expected native manifest: {manifest_path}")
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        rs_rel = data.get("rust_crate")
        rust_crate_dir = (out_path / rs_rel) if rs_rel else None
        gpu_rel = data.get("gpu_artifact")
        gpu_artifact_path = (out_path / gpu_rel) if gpu_rel else None
        imp_rel = data.get("import_lib")
        import_lib_path = (out_path / imp_rel) if imp_rel else None
        inl_rel = data.get("inline_header")
        inline_header_path = (out_path / inl_rel) if inl_rel else None

        return NativeLibReport(
            module_name=data["module"],
            out_dir=out_path,
            strict_fp=bool(data["strict_fp"]),
            python_dependency=bool(data["python_dependency"]),
            obligations_verified=int(data["obligations_verified"]),
            functions=list(data["functions"]),
            pyvir_sha256=str(data["pyvir_sha256"]),
            pyrcert_sha256=str(data["pyrcert_sha256"]),
            header_path=out_path / data["header"],
            header_sha256=str(data["header_sha256"]),
            static_lib_path=out_path / data["static_lib"],
            static_lib_sha256=str(data["static_lib_sha256"]),
            shared_lib_path=out_path / data["shared_lib"],
            shared_lib_sha256=str(data["shared_lib_sha256"]),
            cmake_path=out_path / data["cmake"],
            pkgconfig_path=out_path / data["pkgconfig"],
            manifest_path=manifest_path,
            pyvir_path=out_path / f"{mod_name}.pyvir",
            cert_path=out_path / f"{mod_name}.pyrcert",
            smt2_path=out_path / f"{mod_name}.smt2",
            rust_crate_dir=rust_crate_dir,
            backend=str(data.get("backend", "c")),
            toolchain=str(data.get("toolchain", "cc")),
            gpu_artifact_path=gpu_artifact_path,
            gpu_kernels=list(data.get("gpu_kernels") or []),
            import_lib_path=import_lib_path,
            hard_realtime=bool(data.get("hard_realtime", False)),
            inline_header_path=inline_header_path,
            structs=list(data.get("structs") or []),
        )
    finally:
        if tmp_dir_ctx is not None:
            tmp_dir_ctx.cleanup()
