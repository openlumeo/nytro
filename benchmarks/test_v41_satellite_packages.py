#!/usr/bin/env python3
"""PyRattle v2.4.0 CI Gate (v41 — Priority 2: Satellite Wheels & Standalone TCB Artifact):
  Gate 1: `pyrattle-vllm` OOT plugin (`No-Proof-No-Register`, CUDA-graph safety refusal, live verified op execution).
  Gate 2: `langchain-pyrattle` (`No-Proof-No-Tool`, schema derivation, rejects unverified functions).
  Gate 3: Standalone `pyrattle-check` auditor release tarball (`scripts/build_checker_dist.py`)
          extracted into clean `/tmp` dir with zero compiler/Python wheel deps and verified live!
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INSTALLED_MODE = "--installed" in sys.argv
if not INSTALLED_MODE:
    sys.path.insert(0, str(ROOT / "python"))
    sys.path.insert(0, str(ROOT / "packages" / "pyrattle-vllm"))
    sys.path.insert(0, str(ROOT / "packages" / "langchain-pyrattle"))

import numpy as np  # noqa: E402
import pyrattle  # noqa: E402
import pyrattle_vllm  # noqa: E402
import langchain_pyrattle  # noqa: E402

if INSTALLED_MODE:
    for _mod in (pyrattle, pyrattle_vllm, langchain_pyrattle):
        _p = str(Path(_mod.__file__).resolve())
        assert str(ROOT / "packages") not in _p and str(ROOT / "python") not in _p, (
            f"--installed expected installed site-packages wheel, got source tree: {_p}"
        )


def gate1_pyrattle_vllm() -> None:
    print("=== Gate 1: `pyrattle-vllm` Out-of-Tree CustomOp Plugin (No-Proof-No-Register) ===")
    # 1a. Refuses unsafe CUDA-graph replay by default
    blocked = False
    try:
        pyrattle_vllm.register(cudagraph_mode="FULL")
    except RuntimeError as exc:
        blocked = "CUDA-graph replay" in str(exc)
    assert blocked, "pyrattle-vllm failed to block unsafe cudagraph_mode='FULL'!"

    # 1b. Registers verified ops cleanly under cudagraph_mode='NONE'
    reg = pyrattle_vllm.VerifiedOOTRegistry()
    ops = pyrattle_vllm.register(backend="c", cudagraph_mode="NONE", registry=reg)
    assert "rms_norm" in ops and "softmax" in ops
    assert ops["rms_norm"].obligations > 0 and len(ops["rms_norm"].pyvir_sha256) == 64

    # 1c. Live execution of registered verified RMSNorm op
    x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    w = np.ones(4, dtype=np.float64)
    out = np.zeros(4, dtype=np.float64)
    ops["rms_norm"].fn(x, w, out, 1e-6)
    rms = np.sqrt(np.mean(x * x) + 1e-6)
    assert np.max(np.abs(out - x / rms)) < 1e-6

    # 1d. Entry point metadata exists in pyproject.toml
    pp = (ROOT / "packages" / "pyrattle-vllm" / "pyproject.toml").read_text(encoding="utf-8")
    assert 'vllm.general_plugins' in pp and 'pyrattle_vllm:register' in pp
    print(f"  [PASS] pyrattle-vllm registered {len(ops)} verified ops + blocked unsafe CUDA-graph replay")


def gate2_langchain_pyrattle() -> None:
    print("=== Gate 2: `langchain-pyrattle` Verified Tools (No-Proof-No-Tool) ===")
    from pyrattle.stdlib import finance as std_fin

    # 2a. Unverified plain Python function MUST be rejected!
    def unsafe_py(x):
        return x + 1

    rejected = False
    try:
        langchain_pyrattle.verified_tool(unsafe_py)
    except langchain_pyrattle.ToolProofError:
        rejected = True
    assert rejected, "langchain-pyrattle failed to reject unverified Python function!"

    # 2b. Verified PyRattle stdlib kernel wraps cleanly with contract schema & SHA-256
    tool = langchain_pyrattle.verified_tool(std_fin.get_vwap(), name="verified_vwap")
    assert tool.name == "verified_vwap"
    assert tool.obligations > 0 and len(tool.pyvir_sha256) == 64
    assert tool.args_schema["x-pyrattle-pyvir-sha256"] == tool.pyvir_sha256

    prices = np.array([100, 102, 104], dtype=np.int64)
    vols = np.array([10, 20, 10], dtype=np.int64)
    res = tool.run(prices, vols)
    assert res == 102
    print(f"  [PASS] langchain-pyrattle tool `{tool.name}` verified (obs={tool.obligations}, vwap={res:.1f}) + unverified rejected")


def gate3_standalone_checker_tarball() -> None:
    print("=== Gate 3: Standalone `pyrattle-check` Auditor Tarball (Zero Compiler / Zero Wheel) ===")
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_checker_dist  # noqa: E402

    with tempfile.TemporaryDirectory(prefix="pyrattle_v41_tcb_") as td:
        tmp = Path(td)
        tar_path = build_checker_dist.build_checker_tarball(out_dir=tmp)
        sha_file = tmp / f"{tar_path.name}.sha256"
        assert tar_path.is_file() and sha_file.is_file()

        expected_sha = sha_file.read_text(encoding="utf-8").split()[0]
        actual_sha = hashlib.sha256(tar_path.read_bytes()).hexdigest()
        assert expected_sha == actual_sha, "Standalone checker SHA-256 mismatch!"

        extract_dir = tmp / "auditor_box"
        extract_dir.mkdir()
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(extract_dir)
            names = tf.getnames()
        assert any(n.endswith("/pyrattle-check") for n in names)
        assert any(n.endswith("/THREAT_MODEL.txt") for n in names)

        standalone_bin = next(extract_dir.rglob("pyrattle-check"))
        # Build one real example certificate and verify it with the extracted standalone TCB binary!
        build_dir = tmp / "cert_test"
        build_dir.mkdir()
        cli = str(ROOT / "target" / "release" / "pyrattle")
        subprocess.run(
            [cli, "build", str(ROOT / "examples" / "ml_kernels.py"), "--out-dir", str(build_dir), "--backend", "c"],
            check=True,
            capture_output=True,
            text=True,
        )
        chk = subprocess.run(
            [str(standalone_bin), str(build_dir / "ml_kernels.pyrcert"), "--pyvir", str(build_dir / "ml_kernels.pyvir")],
            check=True,
            capture_output=True,
            text=True,
        )
        assert "VERIFIED OK" in chk.stdout and "witnesses_bound=true" in chk.stdout
        print(
            f"  [PASS] Standalone auditor tarball ({tar_path.stat().st_size / 1024:.1f} KiB, sha={actual_sha[:12]}..) "
            f"independently verified `ml_kernels.pyrcert`"
        )


def main() -> int:
    gate1_pyrattle_vllm()
    gate2_langchain_pyrattle()
    gate3_standalone_checker_tarball()
    print("\nALL 3/3 v41 PRIORITY 2 SATELLITE PACKAGES & STANDALONE TCB GATES PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
