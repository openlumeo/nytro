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


def test_adaptive_dispatcher_manifest_gate(tmp_path: Path) -> None:
    from nytro.dispatch import AdaptiveDispatcher

    art = tmp_path / "kernel.so"
    art.write_bytes(b"good-bytes")
    key = b"dispatch-key-test"
    manifest = build_manifest(tmp_path, ["kernel.so"], signing_key=key)

    disp_ok = AdaptiveDispatcher(
        native_fn=lambda x: x + 1,
        fallback_fn=lambda x: x - 1,
        manifest=manifest,
        manifest_base_dir=tmp_path,
        manifest_signing_key=key,
    )
    assert disp_ok(10) == 11
    assert disp_ok.stats()["manifest_ok"] is True

    art.write_bytes(b"tampered!!")
    disp_bad = AdaptiveDispatcher(
        native_fn=lambda x: x + 1,
        fallback_fn=lambda x: x - 1,
        manifest=manifest,
        manifest_base_dir=tmp_path,
        manifest_signing_key=key,
    )
    assert disp_bad(10) == 9
    st = disp_bad.stats()
    assert st["manifest_ok"] is False
    assert st["reasons"]["manifest_rejected"] == 1
