"""Gate v99: Toolchain-Fingerprinted CAS, Repo Graph Audit, Incremental Affected, Agent Install & Bitemporal Ledger."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from nytro import affected, agent_install, ledger, repo_graph


def test_repo_graph_audit_and_god_nodes() -> None:
    with tempfile.TemporaryDirectory(prefix="nytro_v99_audit_") as td:
        root = Path(td)
        (root / "shared_audio.py").write_text(
            "from scipy.signal import resample_poly\n"
            "def resample_audio(x):\n"
            "    return resample_poly(x, 1, 3)\n",
            encoding="utf-8",
        )
        (root / "video_export.py").write_text(
            "import torch\n"
            "def export_frames(video):\n"
            "    return video.clamp(0.0, 1.0).permute(0, 2, 3, 4, 1).round_().to(torch.uint8)\n",
            encoding="utf-8",
        )
        (root / "vocoder.py").write_text(
            "import torch\n"
            "from numba import njit\n"
            "@njit\n"
            "def ngram_match(tokens):\n"
            "    return tokens[0]\n"
            "def snake_act(x, a):\n"
            "    return x + (a + 1e-9).reciprocal() * torch.sin(a * x).pow(2)\n"
            "def bad_sync_loop(xs):\n"
            "    tot = 0.0\n"
            "    for t in xs:\n"
            "        tot += t.item()\n"
            "    return tot\n",
            encoding="utf-8",
        )
        # Multiple callers importing shared_audio -> makes shared_audio a god node
        for idx in range(4):
            (root / f"caller_{idx}.py").write_text(
                "from shared_audio import resample_audio\n"
                "def run(x):\n"
                "    return resample_audio(x)\n",
                encoding="utf-8",
            )

        rep = repo_graph.audit_repository(root, top_k=20)
        assert rep["schema"] == "nytro.audit.v1"
        assert rep["summary"]["python_files"] == 7
        cats = {h["category"] for h in rep["hotspots"]}
        for expected in ("NUMBA_JIT", "GPU_SYNC_BUBBLE", "POST_VAE_VIDEO_EXPORT", "UNFUSED_VOCODER_SNAKE", "AUDIO_DSP_HOST"):
            assert expected in cats, f"missing expected hotspot {expected} in {cats}"

        # Shared god-node fan-in boosts resample_audio
        god_labels = [g["label"] for g in rep["god_nodes"]]
        assert "resample_audio" in god_labels or "shared_audio" in god_labels, god_labels
    print("  [PASS] 1. nytro audit repo graph, god-node ranking & all 5 hotspot detectors verified")


def test_affected_reverse_blast_radius_and_fail_closed() -> None:
    with tempfile.TemporaryDirectory(prefix="nytro_v99_aff_") as td:
        root = Path(td)
        (root / "helper.py").write_text(
            "def scale_factor():\n"
            "    return 2.0\n",
            encoding="utf-8",
        )
        (root / "mid.py").write_text(
            "from helper import scale_factor\n"
            "def get_scale():\n"
            "    return scale_factor()\n",
            encoding="utf-8",
        )
        (root / "kernel_mod.py").write_text(
            "from nytro import verified\n"
            "from mid import get_scale\n"
            "@verified(backend='c')\n"
            "def fast_kernel(x):\n"
            "    return x\n",
            encoding="utf-8",
        )
        (root / "unrelated.py").write_text(
            "from nytro import verified\n"
            "@verified(backend='c')\n"
            "def untouched_kernel(x):\n"
            "    return x\n",
            encoding="utf-8",
        )

        # Test normalized relative `./helper.py` AND absolute path
        res = affected.compute_affected(root, ["./helper.py"])
        assert res["affected_verified_files"] == ["kernel_mod.py"], res
        assert [k["label"] for k in res["affected_verified_kernels"]] == ["fast_kernel"], res

        res_abs = affected.compute_affected(root, [str(root / "helper.py")])
        assert res_abs["affected_verified_files"] == ["kernel_mod.py"]

        # Unresolved target MUST fail closed with ValueError (never silently print 0 affected!)
        failed_closed = False
        try:
            affected.compute_affected(root, ["does_not_exist.py"])
        except ValueError:
            failed_closed = True
        assert failed_closed, "unresolved path must fail closed"
    print("  [PASS] 2. nytro affected reverse blast-radius, path normalization & fail-closed verified")


def test_agent_install_canonical_and_idempotent() -> None:
    with tempfile.TemporaryDirectory(prefix="nytro_v99_inst_") as td:
        root = Path(td)
        written1 = agent_install.install_agent_integration("all", project_root=root, dry_run=False)
        assert len(written1) >= 8
        # Verify plugin manifests are valid JSON and include nytro-mcp
        for rel in (".claude-plugin/plugin.json", ".codex-plugin/plugin.json", "gemini-extension.json"):
            data = json.loads((root / rel).read_text(encoding="utf-8"))
            assert data["name"] == "nytro"
            assert "nytro" in data["mcpServers"]
        # Verify idempotency on marked markdown sections (AGENTS.md / GEMINI.md / copilot-instructions.md)
        agents_before = (root / "AGENTS.md").read_text(encoding="utf-8")
        agent_install.install_agent_integration("codex", project_root=root, dry_run=False)
        agents_after = (root / "AGENTS.md").read_text(encoding="utf-8")
        assert agents_before == agents_after, "repeated install must be idempotent"
    print("  [PASS] 3. nytro install single-template generation, manifests & idempotency verified")


def test_bitemporal_ledger_confidence_and_regressions() -> None:
    with tempfile.TemporaryDirectory(prefix="nytro_v99_ledger_") as td:
        lpath = Path(td) / "nytro-ledger.json"
        data = ledger.load_ledger(lpath)

        # 1. Record PROVED kernel at T1
        st, _ = ledger.record_entry(
            data,
            kernel_id="gpu_ops.snake1d_bf16",
            commit="aaaa111",
            trust_tier="PROVED",
            pyvir_sha256="11" * 32,
            ptx_sha256="22" * 32,
            latency_us=1138.0,
            hardware="NVIDIA L4",
            source_location="gpu_ops.py:340",
            valid_time="2026-12-30T10:00:00Z",
            tx_time="2026-12-30T10:01:00Z",
        )
        assert st == "recorded"

        # 2. Line-number shift alone does NOT open a new version
        st_loc, _ = ledger.record_entry(
            data,
            kernel_id="gpu_ops.snake1d_bf16",
            commit="aaaa111",
            trust_tier="PROVED",
            pyvir_sha256="11" * 32,
            ptx_sha256="22" * 32,
            latency_us=1138.0,
            hardware="NVIDIA L4",
            source_location="gpu_ops.py:355",
            valid_time="2026-12-30T10:05:00Z",
            tx_time="2026-12-30T10:05:00Z",
        )
        assert st_loc == "location_updated"
        assert len(data["entries"]["gpu_ops.snake1d_bf16"]) == 1

        # 3. Confidence ladder blocks UNCHECKED from overwriting PROVED on same commit
        st_rej, _ = ledger.record_entry(
            data,
            kernel_id="gpu_ops.snake1d_bf16",
            commit="aaaa111",
            trust_tier="UNCHECKED",
            pyvir_sha256="11" * 32,
            latency_us=1138.0,
            valid_time="2026-12-30T10:10:00Z",
            tx_time="2026-12-30T10:10:00Z",
            policy="confidence",
        )
        assert st_rej == "rejected_lower_confidence"

        # 4. New commit with latency regression + trust downgrade
        st2, _ = ledger.record_entry(
            data,
            kernel_id="gpu_ops.snake1d_bf16",
            commit="bbbb222",
            trust_tier="AUDITED",
            pyvir_sha256="33" * 32,
            latency_us=1400.0,
            hardware="NVIDIA L4",
            source_location="gpu_ops.py:360",
            valid_time="2026-12-30T12:00:00Z",
            tx_time="2026-12-30T12:01:00Z",
        )
        assert st2 == "recorded"

        ledger.save_ledger(lpath, data)
        reloaded = ledger.load_ledger(lpath)

        # Bitemporal as-of query at T1 sees original PROVED entry & line 340
        snap_t1 = ledger.query_as_of(reloaded, valid_at="2026-12-30T10:02:00Z", tx_at="2026-12-30T10:02:00Z")
        assert snap_t1["gpu_ops.snake1d_bf16"]["commit"] == "aaaa111"
        assert snap_t1["gpu_ops.snake1d_bf16"]["source_location"] == "gpu_ops.py:340"

        # As-of T1+5m sees moved line 355 without a new version
        snap_t1b = ledger.query_as_of(reloaded, valid_at="2026-12-30T10:06:00Z", tx_at="2026-12-30T10:06:00Z")
        assert snap_t1b["gpu_ops.snake1d_bf16"]["source_location"] == "gpu_ops.py:355"

        # Regression check catches BOTH trust downgrade and +23.02% latency regression
        regs = ledger.find_regressions(reloaded, max_regression_pct=10.0)
        kinds = {r["kind"] for r in regs}
        assert kinds == {"trust_downgrade", "latency_regression"}, regs

        # Memory-bomb cap rejects oversized ledger
        prev_env = os.environ.get("NYTRO_MAX_LEDGER_BYTES")
        os.environ["NYTRO_MAX_LEDGER_BYTES"] = "32"
        try:
            capped = False
            try:
                ledger.load_ledger(lpath)
            except ValueError:
                capped = True
            assert capped, "oversized ledger must be rejected"
        finally:
            if prev_env is None:
                os.environ.pop("NYTRO_MAX_LEDGER_BYTES", None)
            else:
                os.environ["NYTRO_MAX_LEDGER_BYTES"] = prev_env
    print("  [PASS] 4. nytro ledger bitemporal as-of, line-churn suppression, confidence ladder & regressions verified")


def main() -> None:
    print("=== Gate v99: Toolchain CAS, Repo Graph Audit, Affected, Agent Install & Bitemporal Ledger ===")
    test_repo_graph_audit_and_god_nodes()
    test_affected_reverse_blast_radius_and_fail_closed()
    test_agent_install_canonical_and_idempotent()
    test_bitemporal_ledger_confidence_and_regressions()
    print("=== ALL GATE v99 CHECKS PASSED ===")


if __name__ == "__main__":
    main()
