"""Zero-dependency signed artifact manifest verification for precompiled Nytro artifacts.

Enforces fail-closed SHA-256 integrity checks, optional HMAC-SHA256 signatures
(constant-time compare), and path-traversal rejection so consumers can safely
load precompiled artifacts without invoking ``nvcc`` or runtime JIT compilers.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

MANIFEST_SCHEMA_VERSION = 1


def compute_sha256(path: Path) -> str:
    """Return lowercase hex SHA-256 digest of ``path``."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_payload_bytes(entries: Mapping[str, str], version: int) -> bytes:
    payload = {"schema_version": version, "artifacts": dict(sorted(entries.items()))}
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def build_manifest(
    base_dir: str | Path,
    relative_paths: Iterable[str],
    *,
    signing_key: bytes | None = None,
) -> dict[str, Any]:
    """Build a deterministic SHA-256 manifest (with optional HMAC-SHA256 signature)."""
    root = Path(base_dir).resolve()
    artifacts: dict[str, str] = {}
    for rel in relative_paths:
        rel_norm = rel.replace("\\", "/")
        candidate = (root / rel_norm).resolve()
        if root not in candidate.parents:
            raise ValueError(f"artifact path escapes base_dir: {rel!r}")
        if not candidate.is_file():
            raise FileNotFoundError(f"artifact missing: {candidate}")
        artifacts[rel_norm] = compute_sha256(candidate)
    manifest: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "artifacts": dict(sorted(artifacts.items())),
    }
    if signing_key is not None:
        sig = hmac.new(
            signing_key,
            _canonical_payload_bytes(manifest["artifacts"], MANIFEST_SCHEMA_VERSION),
            hashlib.sha256,
        ).hexdigest()
        manifest["signature_hmac_sha256"] = sig
    return manifest


def verify_artifact_manifest(
    manifest: Mapping[str, Any],
    base_dir: str | Path,
    *,
    signing_key: bytes | None = None,
) -> tuple[bool, str]:
    """Fail-closed verification returning ``(ok, reason)``.

    Never raises on tampering, missing files, path traversal, or bad signatures.
    """
    version = manifest.get("schema_version")
    if version != MANIFEST_SCHEMA_VERSION:
        return False, f"unsupported schema_version: {version!r}"
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, Mapping) or not artifacts:
        return False, "manifest artifacts must be a non-empty mapping"
    norm_entries: dict[str, str] = {}
    for rel, expected in artifacts.items():
        if not isinstance(rel, str) or not isinstance(expected, str):
            return False, "manifest keys and digests must be strings"
        norm_entries[rel.replace("\\", "/")] = expected.lower()
    if signing_key is not None:
        got_sig = manifest.get("signature_hmac_sha256")
        if not isinstance(got_sig, str):
            return False, "missing signature_hmac_sha256"
        expected_sig = hmac.new(
            signing_key,
            _canonical_payload_bytes(norm_entries, MANIFEST_SCHEMA_VERSION),
            hashlib.sha256,
        ).hexdigest()
        if not hmac.compare_digest(got_sig.lower(), expected_sig):
            return False, "invalid HMAC-SHA256 signature"
    root = Path(base_dir).resolve()
    for rel_norm, expected_hex in norm_entries.items():
        if rel_norm.startswith("/") or ".." in Path(rel_norm).parts:
            return False, f"unsafe artifact path: {rel_norm!r}"
        candidate = (root / rel_norm).resolve()
        if root not in candidate.parents:
            return False, f"artifact path escapes base_dir: {rel_norm!r}"
        if not candidate.is_file():
            return False, f"missing artifact: {rel_norm}"
        actual_hex = compute_sha256(candidate)
        if not hmac.compare_digest(actual_hex, expected_hex):
            return False, f"digest mismatch for {rel_norm}"
    return True, "ok"
