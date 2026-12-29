#!/usr/bin/env python3
"""Private tamper and timeout controls for the standalone runtime."""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[3]
ABI = Path(os.environ["NYTRO_ABI_DIR"])
EXPECTED_MANIFEST = os.environ["NYTRO_ABI_MANIFEST_SHA256"]

def copy_project(destination: Path) -> None:
    destination.mkdir()
    for name in ("Cargo.toml", "build.rs"):
        source = ROOT / name
        if source.exists():
            shutil.copy2(source, destination / name)
    cargo = destination / "Cargo.toml"
    text = cargo.read_text()
    relative_dependency = 'path = "../../../../crates/nytro-checker"'
    dependency_count = text.count(relative_dependency)
    if dependency_count != 2:
        raise AssertionError(
            f"copied project: expected two local checker path dependencies, found {dependency_count}"
        )
    text = text.replace(
        relative_dependency,
        f'path = "{REPO_ROOT / "crates/nytro-checker"}"',
    )
    cargo.write_text(text)
    shutil.copytree(ROOT / "src", destination / "src")

def refresh_lock(project: Path) -> None:
    generated = subprocess.run(
        ["cargo", "generate-lockfile", "--offline", "--manifest-path",
         str(project / "Cargo.toml")],
        capture_output=True, timeout=90,
    )
    if generated.returncode != 0:
        detail = (generated.stdout + generated.stderr).decode("utf-8", "replace")
        raise AssertionError(f"offline lockfile generation failed: {detail}")

def replace_once(source: str, before: str, after: str, label: str) -> str:
    count = source.count(before)
    if count != 1:
        raise AssertionError(f"{label}: expected one injection anchor, found {count}")
    return source.replace(before, after, 1)

def reject_embedded_mutation(binary: Path, label: str, needle: bytes,
                             temp: Path) -> str:
    content = bytearray(binary.read_bytes())
    pos = content.find(needle)
    if pos < 0:
        raise AssertionError(f"{label}: embedded bytes not found")
    content[pos + len(needle) // 2] ^= 1
    mutant = temp / label.replace(" ", "-")
    mutant.write_bytes(content)
    mutant.chmod(0o700)
    run = subprocess.run([str(mutant)], capture_output=True, timeout=5)
    if run.returncode == 0 or run.stdout:
        raise AssertionError(f"{label}: mutation reached READY")
    return f"{label}: rejected before READY"

def main() -> None:
    binary = Path(sys.argv[1]).resolve()
    results = []
    with tempfile.TemporaryDirectory(prefix="verified-runtime-", dir="/var/tmp") as raw:
        temp = Path(raw)
        results.append(reject_embedded_mutation(
            binary, "changed-certificate", (ABI / "receipt_scan.pyrcert").read_bytes(), temp))
        results.append(reject_embedded_mutation(
            binary, "changed-abi-descriptor", (ABI / "abi.json").read_bytes(), temp))

        digest_project = temp / "digest-project"
        copy_project(digest_project)
        refresh_lock(digest_project)
        digest_build = subprocess.run(
            ["cargo", "build", "--release", "--locked", "--offline", "--manifest-path",
             str(digest_project / "Cargo.toml"), "--target-dir", str(temp / "digest-target")],
            env=dict(os.environ, NYTRO_ABI_DIR=str(ABI),
                     NYTRO_ABI_MANIFEST_SHA256="0" * 64),
            capture_output=True, timeout=90,
        )
        digest_output = (digest_build.stdout + digest_build.stderr).decode("utf-8", "replace")
        if digest_build.returncode == 0 or "externally supplied trusted SHA-256" not in digest_output:
            raise AssertionError("changed external descriptor pin was not rejected")
        results.append("changed external descriptor digest: rejected before link")

        copied_abi = temp / "abi"
        copied_abi.mkdir()
        for name in ("abi.json", "receipt_scan.pyvir", "receipt_scan.pyrcert",
                     "libreceipt_scan.a"):
            shutil.copy2(ABI / name, copied_abi / name)
        archive = copied_abi / "libreceipt_scan.a"
        bytes_mut = bytearray(archive.read_bytes())
        bytes_mut[len(bytes_mut) // 2] ^= 1
        archive.write_bytes(bytes_mut)
        tamper_project = temp / "archive-project"
        copy_project(tamper_project)
        refresh_lock(tamper_project)
        env = dict(os.environ, NYTRO_ABI_DIR=str(copied_abi),
                   NYTRO_ABI_MANIFEST_SHA256=EXPECTED_MANIFEST)
        built = subprocess.run(
            ["cargo", "build", "--release", "--locked", "--offline", "--manifest-path", str(tamper_project / "Cargo.toml"),
             "--target-dir", str(temp / "archive-target")],
            env=env, capture_output=True, timeout=90,
        )
        output = (built.stdout + built.stderr).decode("utf-8", "replace")
        if built.returncode == 0 or "static archive SHA-256 does not match abi.json" not in output:
            raise AssertionError("changed archive was not rejected before link")
        results.append("changed static archive: rejected before link")

        timeout_project = temp / "timeout-project"
        copy_project(timeout_project)
        source_path = timeout_project / "src/main.rs"
        source = source_path.read_text()
        source = replace_once(source,
            "fn _exit(status: i32) -> !;",
            "fn _exit(status: i32) -> !; fn usleep(micros: u32) -> i32;",
            "delayed checker declaration",
        )
        source = replace_once(source,
            "        if gate().is_err() {",
            "        unsafe { usleep(100_000); }\n        if gate().is_err() {",
            "delayed checker call",
        )
        source = replace_once(source, "poll(&mut exited, 1, 2000)",
                              "poll(&mut exited, 1, 10)", "short checker timeout")
        source_path.write_text(source)
        refresh_lock(timeout_project)
        timeout_build = subprocess.run(
            ["cargo", "build", "--release", "--locked", "--offline", "--manifest-path", str(timeout_project / "Cargo.toml"),
             "--target-dir", str(temp / "timeout-target")],
            env=dict(os.environ, NYTRO_ABI_DIR=str(ABI),
                     NYTRO_ABI_MANIFEST_SHA256=EXPECTED_MANIFEST),
            capture_output=True, timeout=90,
        )
        if timeout_build.returncode != 0:
            raise AssertionError("timeout-control build failed")
        timeout_bin = temp / "timeout-target/release/verified-startup-runtime"
        timeout_run = subprocess.run([str(timeout_bin)], capture_output=True, timeout=5)
        if timeout_run.returncode == 0 or timeout_run.stdout:
            raise AssertionError("delayed checker child reached READY")
        results.append("delayed checker child: killed and reaped before READY")
    print("\n".join(results))

if __name__ == "__main__":
    main()
