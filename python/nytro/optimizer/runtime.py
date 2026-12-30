"""Load proof-gated optimizer extensions or return an always-miss dispatcher.

Manifest, proof, platform and loader failures decline native dispatch. Exceptions
raised by a successfully loaded extension's ``run`` method propagate to its caller.
"""

from __future__ import annotations

import hashlib
import hmac
import importlib.util
import json
import os
import sys
import sysconfig
from pathlib import Path, PurePosixPath
from typing import Any, Callable

_MAX_MANIFEST_BYTES = 4 * 1024 * 1024
_MAX_ARTIFACT_BYTES = 64 * 1024 * 1024


def _read_bytes_bounded(path: Path, max_bytes: int) -> bytes | None:
    try:
        st = path.stat()
        if st.st_size > max_bytes:
            return None
        data = path.read_bytes()
        if len(data) > max_bytes:
            return None
        return data
    except OSError:
        return None


def _miss(kind: str, rows: object, arg: object) -> None:
    return None


def _gil_enabled() -> bool:
    check = getattr(sys, "_is_gil_enabled", None)
    return True if check is None else bool(check())


def _inside(base: Path, target: Path) -> bool:
    try:
        target.relative_to(base)
        return True
    except ValueError:
        return False


def _regular_nonsymlink(path: Path) -> bool:
    try:
        return not path.is_symlink() and path.is_file()
    except OSError:
        return False


def _has_symlink_below(base: Path, target: Path) -> bool:
    try:
        rel = target.relative_to(base)
    except ValueError:
        return True
    current = base
    for part in rel.parts:
        current = current / part
        if current.is_symlink():
            return True
    return False


def _safe_relative(raw: object) -> PurePosixPath | None:
    if not isinstance(raw, str) or not raw or "\\" in raw or "\x00" in raw:
        return None
    rel = PurePosixPath(raw)
    if rel.is_absolute() or any(part in ("", ".", "..") for part in rel.parts):
        return None
    return rel


def _load_manifest(meta: Path, manifest_digest: object) -> tuple[dict[str, Any], Path] | None:
    if (
        not isinstance(manifest_digest, str)
        or len(manifest_digest) != 64
        or any(ch not in "0123456789abcdef" for ch in manifest_digest)
    ):
        return None
    manifest_path = meta / "manifest.json"
    if not _regular_nonsymlink(manifest_path):
        return None
    raw = _read_bytes_bounded(manifest_path, _MAX_MANIFEST_BYTES)
    if raw is None:
        return None
    if not hmac.compare_digest(hashlib.sha256(raw).hexdigest(), manifest_digest):
        return None

    def reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate manifest key")
            result[key] = value
        return result

    try:
        doc = json.loads(raw.decode("utf-8"), object_pairs_hook=reject_duplicate_keys)
    except (UnicodeError, ValueError, TypeError):
        return None
    if not isinstance(doc, dict) or set(doc) != {"mode", "abi", "platform", "files"}:
        return None
    expected_abi = getattr(sys.implementation, "cache_tag", None)
    expected_platform = sysconfig.get_platform()
    if (
        doc.get("mode") not in ("direct", "chunk")
        or type(doc.get("abi")) is not str
        or doc["abi"] != expected_abi
        or type(doc.get("platform")) is not str
        or doc["platform"] != expected_platform
        or type(doc.get("files")) is not dict
    ):
        return None
    files = doc["files"]
    if not files:
        return None
    if "_nytro_loops.so" not in files or "proofs/proof-index.json" not in files:
        return None
    resolved_meta = meta.resolve(strict=True)
    for raw_name, digest in files.items():
        rel = _safe_relative(raw_name)
        if (
            rel is None
            or type(digest) is not str
            or len(digest) != 64
            or any(ch not in "0123456789abcdef" for ch in digest)
        ):
            return None
        candidate = meta.joinpath(*rel.parts)
        try:
            resolved = candidate.resolve(strict=True)
        except OSError:
            return None
        if (
            not _inside(resolved_meta, resolved)
            or _has_symlink_below(meta, candidate)
            or not _regular_nonsymlink(candidate)
        ):
            return None
        blob = _read_bytes_bounded(candidate, _MAX_ARTIFACT_BYTES)
        if blob is None or not hmac.compare_digest(hashlib.sha256(blob).hexdigest(), digest):
            return None
    # The proof index identifies the exact certificate, PyVIR and SMT inputs
    # that replay() will consume. Require each to be manifest-hashed as well.
    try:
        proof_index = json.loads((meta / "proofs" / "proof-index.json").read_text(encoding="utf-8"))
        records = proof_index["kernels"]
        if not isinstance(records, list) or not records:
            return None
        required_proofs = {"proofs/proof-index.json", "proofs/optimizer_proved_scalars.h"}
        for record in records:
            kernel = record["kernel"]
            if type(kernel) is not str or not kernel or "/" in kernel or "\\" in kernel:
                return None
            required_proofs.update(
                {
                    f"proofs/{kernel}/{kernel}.pyrcert",
                    f"proofs/{kernel}/{kernel}.pyvir",
                    f"proofs/{kernel}/{kernel}.smt2",
                }
            )
        if not required_proofs.issubset(files):
            return None
    except (OSError, ValueError, TypeError, KeyError):
        return None
    extension = meta / "_nytro_loops.so"
    if _has_symlink_below(meta, extension) or not _regular_nonsymlink(extension):
        return None
    try:
        resolved_extension = extension.resolve(strict=True)
    except OSError:
        return None
    if not _inside(resolved_meta, resolved_extension):
        return None
    return doc, extension


def _artifacts_match(meta: Path, manifest: dict[str, Any]) -> bool:
    """Recheck verified bytes after the external proof replay completes."""
    files = manifest.get("files")
    if type(files) is not dict:
        return False
    for raw_name, digest in files.items():
        rel = _safe_relative(raw_name)
        if rel is None or type(digest) is not str:
            return False
        path = meta.joinpath(*rel.parts)
        if _has_symlink_below(meta, path) or not _regular_nonsymlink(path):
            return False
        blob = _read_bytes_bounded(path, _MAX_ARTIFACT_BYTES)
        if blob is None or not hmac.compare_digest(hashlib.sha256(blob).hexdigest(), digest):
            return False
    return True


def _transformed_module_matches(root: Path, module_path: Path, manifest_digest: str) -> bool:
    """Verify this source module against the build record before loading code."""
    record_path = root / "nytro-build.json"
    if _has_symlink_below(root, record_path) or not _regular_nonsymlink(record_path):
        return False
    try:
        raw_record = _read_bytes_bounded(record_path, _MAX_MANIFEST_BYTES)
        if raw_record is None:
            return False
        record = json.loads(raw_record.decode("utf-8"))
        recorded_digest = record.get("manifest_digest") if isinstance(record, dict) else None
        if (
            not isinstance(record, dict)
            or not isinstance(recorded_digest, str)
            or not hmac.compare_digest(recorded_digest, manifest_digest)
            or type(record.get("transformed_hashes")) is not dict
        ):
            return False
        rel = module_path.relative_to(root).as_posix()
        expected = record["transformed_hashes"].get(rel)
        if (
            type(expected) is not str
            or len(expected) != 64
            or any(ch not in "0123456789abcdef" for ch in expected)
        ):
            return False
        if _has_symlink_below(root, module_path) or not _regular_nonsymlink(module_path):
            return False
        mod_bytes = _read_bytes_bounded(module_path, _MAX_ARTIFACT_BYTES)
        if mod_bytes is None:
            return False
        return hmac.compare_digest(hashlib.sha256(mod_bytes).hexdigest(), expected)
    except (OSError, UnicodeError, ValueError, TypeError):
        return False


def bind(
    module_file: str | os.PathLike[str], manifest_digest: str, relative_root: str | os.PathLike[str]
) -> Callable[[str, object, object], object]:
    """Return a guarded dispatcher, or an always-miss callable on bind failure.

    Proof replay runs before native code is mapped. ``relative_root`` may walk
    to an ancestor of the resolved module directory; artifact paths reject
    traversal and symlinks. Runtime errors from ``run`` remain visible.
    """
    try:
        if not _gil_enabled() or sys.gettrace() is not None or sys.getprofile() is not None:
            return _miss
        requested_module = Path(module_file)
        if requested_module.is_symlink():
            return _miss
        module_path = requested_module.resolve(strict=True)
        module_dir = module_path.parent
        rel_root = Path(relative_root)
        if rel_root.is_absolute() or (rel_root.parts and any(part != ".." for part in rel_root.parts)):
            return _miss
        # Parent-only relative roots are intentional for nested source modules.
        # module_dir is already resolved, so walking only ``..`` cannot cross a
        # symlink or select an arbitrary sibling tree.
        root = module_dir
        for _ in rel_root.parts:
            root = root.parent
        resolved_root = root.resolve(strict=True)
        if resolved_root != root:
            return _miss
        meta = resolved_root / ".nytro"
        if meta.is_symlink() or not meta.is_dir():
            return _miss
        verified = _load_manifest(meta, manifest_digest)
        if verified is None:
            return _miss
        doc, extension = verified

        # Import only after manifest contents and all listed hashes are checked.
        try:
            from .proofs import replay

            replay_result = replay(meta / "proofs")
        except Exception:
            return _miss
        if replay_result is not True:
            return _miss
        if not _artifacts_match(meta, doc):
            return _miss
        if not _transformed_module_matches(resolved_root, module_path, manifest_digest):
            return _miss

        spec = importlib.util.spec_from_file_location("_nytro_loops", extension)
        if spec is None or spec.loader is None:
            return _miss
        native = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(native)
        run = getattr(native, doc["mode"], None)
        if not callable(run):
            return _miss
        return run
    except Exception:
        return _miss
