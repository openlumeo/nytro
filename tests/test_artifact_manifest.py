"""Tests for zero-nvcc signed artifact manifest binding."""

from pathlib import Path

from nytro.artifact_manifest import build_manifest, verify_artifact_manifest


def test_manifest_roundtrip_and_tamper_rejection(tmp_path: Path) -> None:
    art = tmp_path / "kernel.so"
    art.write_bytes(b"nytro-verified-artifact-bytes")
    key = b"ci-signing-key-32bytes-test-only"

    manifest = build_manifest(tmp_path, ["kernel.so"], signing_key=key)
    ok, reason = verify_artifact_manifest(manifest, tmp_path, signing_key=key)
    assert ok and reason == "ok"

    # Bad signing key must fail closed
    ok_bad_key, reason_bad_key = verify_artifact_manifest(manifest, tmp_path, signing_key=b"wrong")
    assert not ok_bad_key and "signature" in reason_bad_key

    # One-byte artifact tamper must fail closed
    art.write_bytes(b"nytro-verified-artifact-bytez")
    ok_tamper, reason_tamper = verify_artifact_manifest(manifest, tmp_path, signing_key=key)
    assert not ok_tamper and "digest mismatch" in reason_tamper


def test_manifest_rejects_path_traversal(tmp_path: Path) -> None:
    manifest = {"schema_version": 1, "artifacts": {"../evil.so": "0" * 64}}
    ok, reason = verify_artifact_manifest(manifest, tmp_path)
    assert not ok and "unsafe artifact path" in reason
