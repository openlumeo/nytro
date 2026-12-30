from __future__ import annotations

import ast
import hashlib
import hmac
import json
import os
import platform
import posixpath
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path
from typing import Any

from .adapter import SOURCE as ADAPTER_SOURCE
from .proofs import build_proofs, replay
from .producer import check_rewrite, transform

_RESERVED_IDENTIFIERS = frozenset({"__nytro_bind", "__nytro_try_loop", "_nytro_project"})
_VALID_MODES = frozenset({"direct", "chunk"})
_MANIFEST_KEYS = frozenset({"mode", "abi", "platform", "files"})
_MAX_SOURCE_BYTES = 16 * 1024 * 1024


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _assert_not_symlink(path: Path) -> None:
    if path.is_symlink():
        raise ValueError(f"Symlinks are not allowed: {path}")


def _assert_supported_platform() -> None:
    if not sys.platform.startswith("linux"):
        raise RuntimeError(f"Unsupported platform {sys.platform!r}: Linux required")
    if platform.machine() not in ("x86_64", "AMD64"):
        raise RuntimeError(f"Unsupported architecture {platform.machine()!r}: x86_64 required")
    if sys.implementation.name != "cpython":
        raise RuntimeError(f"Unsupported runtime {sys.implementation.name!r}: CPython required")
    gil_disabled = sysconfig.get_config_var("Py_GIL_DISABLED")
    is_gil_enabled = getattr(sys, "_is_gil_enabled", None)
    if gil_disabled or (callable(is_gil_enabled) and not is_gil_enabled()):
        raise RuntimeError("Free-threaded Python without GIL is not supported")


def _walk_tree(root: Path, *, skip_pycache: bool = True) -> list[tuple[Path, str]]:
    _assert_not_symlink(root)
    if not root.is_dir():
        raise NotADirectoryError(f"Expected directory: {root}")
    entries: list[tuple[Path, str]] = []
    for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        current = Path(dirpath)
        kept_dirs: list[str] = []
        for dname in sorted(dirnames):
            dpath = current / dname
            _assert_not_symlink(dpath)
            if skip_pycache and dname == "__pycache__":
                continue
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs
        for fname in sorted(filenames):
            fpath = current / fname
            _assert_not_symlink(fpath)
            if not fpath.is_file():
                raise ValueError(f"Unsupported non-regular file: {fpath}")
            if skip_pycache and fname.endswith((".pyc", ".pyo")):
                continue
            rel_posix = fpath.relative_to(root).as_posix()
            entries.append((fpath, rel_posix))
    return entries


def _check_reserved_identifiers(source: str, filename: str) -> None:
    tree = ast.parse(source, filename=filename)
    for node in ast.walk(tree):
        names: tuple[str, ...] = ()
        if isinstance(node, ast.Name):
            names = (node.id,)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names = (node.name,)
        elif isinstance(node, ast.arg):
            names = (node.arg,)
        elif isinstance(node, ast.alias):
            names = (node.asname or node.name.split(".")[0],)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            names = tuple(node.names)
        for ident in names:
            if ident in _RESERVED_IDENTIFIERS:
                raise ValueError(f"Reserved identifier conflict in {filename}: {ident}")


def _binding_block(manifest_digest: str, relative_root: str) -> str:
    return (
        "try:\n"
        "    from nytro.optimizer.runtime import bind as __nytro_bind\n"
        "except ImportError:\n"
        "    def __nytro_try_loop(*_args, **_kwargs):\n"
        "        return None\n"
        "else:\n"
        f"    __nytro_try_loop = __nytro_bind(__file__, {manifest_digest!r}, {relative_root!r})\n"
        "_nytro_project = __nytro_try_loop\n"
    )


def _inject_binding(
    transformed_source: str,
    manifest_digest: str,
    relative_root: str,
    filename: str,
) -> str:
    tree = ast.parse(transformed_source, filename=filename)
    pos = int(ast.get_docstring(tree) is not None)
    while (
        pos < len(tree.body)
        and isinstance(tree.body[pos], ast.ImportFrom)
        and tree.body[pos].module == "__future__"
    ):
        pos += 1
    tree.body[pos:pos] = ast.parse(_binding_block(manifest_digest, relative_root)).body
    result = ast.unparse(tree) + "\n"
    compile(result, filename, "exec")
    return result


def _extract_embedded_digest(source: str, filename: str) -> str | None:
    tree = ast.parse(source, filename=filename)
    found: str | None = None
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "__nytro_bind"
        ):
            if (
                len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
                and isinstance(node.args[1].value, str)
            ):
                digest = node.args[1].value
                if found is not None and found != digest:
                    raise ValueError(f"Conflicting manifest digests in {filename}")
                found = digest
            else:
                raise ValueError(f"Malformed __nytro_bind call in {filename}")
    return found


def _compile_combined_c(combined_c: str, so_path: Path) -> None:
    include_dir = sysconfig.get_path("include")
    if not include_dir:
        raise RuntimeError("Could not locate Python C header include directory")
    plat_include = sysconfig.get_path("platinclude")
    cc = (os.environ.get("CC") or "cc").strip()
    if not cc or any(ch.isspace() or ch == "\x00" for ch in cc):
        raise RuntimeError(f"Invalid C compiler executable in CC: {cc!r}")
    if not os.path.isabs(cc) and shutil.which(cc) is None:
        raise RuntimeError(f"C compiler not found on PATH: {cc!r}")

    with tempfile.TemporaryDirectory(prefix="nytro-cc-") as cc_tmp:
        c_path = Path(cc_tmp) / "_nytro_loops.c"
        c_path.write_text(combined_c, encoding="utf-8")
        cmd = [
            cc,
            "-std=c11",
            "-O3",
            "-shared",
            "-fPIC",
            f"-I{include_dir}",
        ]
        if plat_include and plat_include != include_dir:
            cmd.append(f"-I{plat_include}")
        cmd.extend([str(c_path), "-o", str(so_path)])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=120)
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()
            raise RuntimeError(f"C compilation failed ({proc.returncode}): {detail}")


def _hash_nytro_dir(nytro_dir: Path) -> dict[str, str]:
    hashed: dict[str, str] = {}
    for fpath, rel_posix in _walk_tree(nytro_dir, skip_pycache=False):
        if rel_posix == "manifest.json":
            continue
        hashed[rel_posix] = _sha256_bytes(fpath.read_bytes())
    return hashed


def scan(src_dir: str | Path) -> dict[str, Any]:
    src_path = Path(src_dir)
    entries = _walk_tree(src_path, skip_pycache=True)
    modules: dict[str, list[dict[str, Any]]] = {}
    scanned_files = 0
    candidate_count = 0

    for fpath, rel_posix in entries:
        if not rel_posix.endswith(".py"):
            continue
        scanned_files += 1
        if fpath.stat().st_size > _MAX_SOURCE_BYTES:
            raise ValueError(f"Source file exceeds {_MAX_SOURCE_BYTES} byte limit: {rel_posix}")
        source = fpath.read_bytes().decode("utf-8")
        rewritten, metadata = transform(source, rel_posix)
        if metadata:
            _check_reserved_identifiers(source, rel_posix)
            check_rewrite(source, rewritten, metadata)
            modules[rel_posix] = list(metadata)
            candidate_count += len(metadata)

    return {
        "src_dir": str(src_path),
        "modules": modules,
        "scanned_files": scanned_files,
        "candidate_modules": len(modules),
        "candidate_count": candidate_count,
    }


def inspect_build(out: str | Path) -> dict[str, Any]:
    return _inspect(Path(out), staged=False)


def _inspect(out: Path, *, staged: bool) -> dict[str, Any]:
    out_path = Path(out)
    _assert_not_symlink(out_path)
    if not out_path.is_dir():
        raise NotADirectoryError(f"Build directory not found: {out_path}")

    nytro_dir = out_path / ".nytro"
    _assert_not_symlink(nytro_dir)
    if not nytro_dir.is_dir():
        raise FileNotFoundError(f"Missing .nytro directory in {out_path}")

    manifest_path = nytro_dir / "manifest.json"
    _assert_not_symlink(manifest_path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest.json in {nytro_dir}")

    manifest_bytes = manifest_path.read_bytes()
    manifest_digest = _sha256_bytes(manifest_bytes)
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    if not isinstance(manifest, dict) or set(manifest.keys()) != _MANIFEST_KEYS:
        raise ValueError("Invalid manifest.json schema")
    if manifest["mode"] not in _VALID_MODES:
        raise ValueError(f"Invalid manifest mode: {manifest['mode']!r}")
    manifest_files = manifest["files"]
    if not isinstance(manifest_files, dict):
        raise ValueError("Invalid manifest files mapping")

    actual_nytro = _hash_nytro_dir(nytro_dir)
    if set(actual_nytro.keys()) != set(manifest_files.keys()):
        missing = sorted(set(manifest_files.keys()) - set(actual_nytro.keys()))
        extra = sorted(set(actual_nytro.keys()) - set(manifest_files.keys()))
        raise ValueError(f".nytro file mismatch (missing={missing}, extra={extra})")
    for rel_posix, expected_hash in manifest_files.items():
        if not isinstance(expected_hash, str) or not hmac.compare_digest(
            actual_nytro[rel_posix], expected_hash
        ):
            raise ValueError(f"SHA-256 mismatch for .nytro/{rel_posix}")

    build_meta_path = out_path / "nytro-build.json"
    expected_transformed: dict[str, str] | None = None
    if not staged:
        _assert_not_symlink(build_meta_path)
        build_meta = json.loads(build_meta_path.read_bytes().decode("utf-8"))
        if not isinstance(build_meta, dict):
            raise ValueError("Invalid nytro-build.json payload")
        recorded_digest = build_meta.get("manifest_digest")
        if not isinstance(recorded_digest, str) or not hmac.compare_digest(
            recorded_digest, manifest_digest
        ):
            raise ValueError("nytro-build.json manifest_digest mismatch")
        raw_transformed = build_meta.get("transformed_hashes")
        if not isinstance(raw_transformed, dict):
            raise ValueError("Invalid transformed_hashes in nytro-build.json")
        expected_transformed = {str(k): str(v) for k, v in raw_transformed.items()}

    verified_transformed: dict[str, str] = {}
    out_resolved = out_path.resolve()
    if expected_transformed is not None:
        for rel_posix, expected_hash in sorted(expected_transformed.items()):
            mod_path = out_path / rel_posix
            _assert_not_symlink(mod_path)
            if not mod_path.resolve().is_relative_to(out_resolved) or not mod_path.is_file():
                raise ValueError(f"Missing or invalid transformed module: {rel_posix}")
            mod_bytes = mod_path.read_bytes()
            actual_hash = _sha256_bytes(mod_bytes)
            if not hmac.compare_digest(actual_hash, expected_hash):
                raise ValueError(f"SHA-256 mismatch for transformed module {rel_posix}")
            embedded = _extract_embedded_digest(mod_bytes.decode("utf-8"), rel_posix)
            if embedded is None or not hmac.compare_digest(embedded, manifest_digest):
                raise ValueError(f"Manifest digest mismatch in transformed module {rel_posix}")
            verified_transformed[rel_posix] = actual_hash

    for fpath, rel_posix in _walk_tree(out_path, skip_pycache=True):
        if rel_posix.startswith(".nytro/") or not rel_posix.endswith(".py"):
            continue
        source = fpath.read_bytes().decode("utf-8")
        embedded = _extract_embedded_digest(source, rel_posix)
        if embedded is not None:
            if not hmac.compare_digest(embedded, manifest_digest):
                raise ValueError(f"Manifest digest mismatch in {rel_posix}")
            verified_transformed.setdefault(rel_posix, _sha256_bytes(fpath.read_bytes()))

    if not verified_transformed or (not staged and expected_transformed != verified_transformed):
        raise ValueError("Missing or inconsistent transformed modules")
    if "_nytro_loops.so" not in actual_nytro:
        raise ValueError("Missing optimizer extension")
    proofs_dir = nytro_dir / "proofs"
    _assert_not_symlink(proofs_dir)
    if not proofs_dir.is_dir():
        raise FileNotFoundError(f"Missing proofs directory in {nytro_dir}")
    replay_result = replay(proofs_dir)
    if replay_result is not True:
        raise ValueError("Proof replay verification failed")

    return {
        "ok": True,
        "out_dir": str(out_path),
        "manifest_digest": manifest_digest,
        "mode": manifest["mode"],
        "abi": manifest["abi"],
        "platform": manifest["platform"],
        "nytro_files": dict(manifest_files),
        "transformed_files": verified_transformed,
        "replay": replay_result,
    }


def build(src_dir: str | Path, out_dir: str | Path, mode: str = "direct") -> dict[str, Any]:
    if mode not in _VALID_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {sorted(_VALID_MODES)}")
    _assert_supported_platform()

    src_path = Path(src_dir)
    out_path = Path(out_dir)
    _assert_not_symlink(src_path)
    if not src_path.is_dir():
        raise NotADirectoryError(f"Source directory not found: {src_path}")

    if out_path.exists() or out_path.is_symlink():
        raise FileExistsError(f"Output directory must not already exist: {out_path}")
    if not out_path.parent.exists() or not out_path.parent.is_dir():
        raise NotADirectoryError(f"Output parent directory does not exist: {out_path.parent}")

    src_resolved = src_path.resolve()
    out_resolved = out_path.resolve()
    if (
        out_resolved == src_resolved
        or out_resolved.is_relative_to(src_resolved)
        or src_resolved.is_relative_to(out_resolved)
    ):
        raise ValueError("Output directory must be outside source directory")

    entries = _walk_tree(src_path, skip_pycache=True)
    for _, rel_posix in entries:
        if rel_posix == ".nytro" or rel_posix.startswith(".nytro/") or rel_posix == "nytro-build.json":
            raise ValueError(f"Source tree contains reserved build path: {rel_posix}")

    staging_dir = Path(
        tempfile.mkdtemp(prefix=f".{out_path.name}.nytro-staging-", dir=str(out_path.parent))
    )
    try:
        source_hashes: dict[str, str] = {}
        pending_transformed: list[tuple[str, str, list[dict[str, Any]]]] = []
        candidates_meta: dict[str, list[dict[str, Any]]] = {}

        for src_file, rel_posix in entries:
            dst_file = staging_dir / rel_posix
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            raw_bytes = src_file.read_bytes()
            source_hashes[rel_posix] = _sha256_bytes(raw_bytes)

            if rel_posix.endswith(".py"):
                source = raw_bytes.decode("utf-8")
                transformed_src, metadata = transform(source, rel_posix)
                if metadata:
                    _check_reserved_identifiers(source, rel_posix)
                    check_rewrite(source, transformed_src, metadata)
                    pending_transformed.append((rel_posix, transformed_src, list(metadata)))
                    candidates_meta[rel_posix] = list(metadata)
                    continue

            dst_file.write_bytes(raw_bytes)
            shutil.copymode(src_file, dst_file)

        nytro_dir = staging_dir / ".nytro"
        proofs_dir = nytro_dir / "proofs"
        proofs_dir.mkdir(parents=True, exist_ok=False)

        if not pending_transformed:
            raise ValueError("No eligible loops found")
        verified_c = build_proofs(proofs_dir)
        if not isinstance(verified_c, str) or not verified_c.strip():
            raise RuntimeError("build_proofs did not return verified C source text")
        combined_c = verified_c.rstrip() + "\n\n" + ADAPTER_SOURCE.lstrip() + "\n"
        (nytro_dir / "adapter.c").write_text(combined_c, encoding="utf-8")
        _compile_combined_c(combined_c, nytro_dir / "_nytro_loops.so")

        manifest = {
            "mode": mode,
            "abi": sys.implementation.cache_tag,
            "platform": sysconfig.get_platform(),
            "files": _hash_nytro_dir(nytro_dir),
        }
        manifest_bytes = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
        (nytro_dir / "manifest.json").write_bytes(manifest_bytes)
        manifest_digest = _sha256_bytes(manifest_bytes)

        transformed_hashes: dict[str, str] = {}
        for rel_posix, transformed_src, _ in pending_transformed:
            rel_parent = Path(rel_posix).parent.as_posix()
            relative_root = posixpath.relpath(".", rel_parent)
            final_src = _inject_binding(transformed_src, manifest_digest, relative_root, rel_posix)
            final_bytes = final_src.encode("utf-8")
            dst_file = staging_dir / rel_posix
            dst_file.write_bytes(final_bytes)
            shutil.copymode(src_path / rel_posix, dst_file)
            transformed_hashes[rel_posix] = _sha256_bytes(final_bytes)

        source_hash = _sha256_bytes(json.dumps(source_hashes, sort_keys=True).encode("utf-8"))
        inspect_result = _inspect(staging_dir, staged=True)
        if inspect_result["transformed_files"] != transformed_hashes:
            raise RuntimeError("Staged transformed files did not match inspection results")

        inspect_metadata = {k: v for k, v in inspect_result.items() if k != "out_dir"}
        build_record = {
            "mode": mode,
            "manifest_digest": manifest_digest,
            "source_hash": source_hash,
            "source_hashes": source_hashes,
            "transformed_hashes": transformed_hashes,
            "modules": candidates_meta,
            "inspect": inspect_metadata,
        }
        (staging_dir / "nytro-build.json").write_bytes(
            (json.dumps(build_record, indent=2) + "\n").encode("utf-8")
        )

        if out_path.exists() or out_path.is_symlink():
            raise FileExistsError(f"Output directory appeared concurrently: {out_path}")
        os.rename(staging_dir, out_path)

        return {
            "out_dir": str(out_path),
            **build_record,
        }
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
