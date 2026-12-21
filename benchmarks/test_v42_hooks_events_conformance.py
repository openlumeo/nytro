#!/usr/bin/env python3
"""PyRattle v2.4.0 CI Gate (v42 — Priority 3: Repair Hooks, JSONL Proof Events & Conformance Kit):
  Gate 1: Repair-loop governance hooks (`RepairBudget`, `SpecFreeze`, `ApprovalGate`, `SolverCache`,
          unwrappable TCB verification gate).
  Gate 2: Versioned JSONL Proof Event Stream (`pyrattle.proof_event.v1`), parent/child spans,
          and isolated read-only sink fault tolerance (`sink_errors` never alters verdict).
  Gate 3: Reusable `BackendConformance` & `ArrowUDFConformance` suites + staleness-proof
          versioned JIT cache key (`compute_jit_cache_key`).
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import pyrattle  # noqa: E402
from pyrattle.conformance import ArrowUDFConformance, BackendConformance  # noqa: E402
from pyrattle.proof_events import ProofEventStream, SCHEMA_VERSION, trace_build_and_check  # noqa: E402
from pyrattle.repair_hooks import (  # noqa: E402
    ApprovalGate,
    RepairBudget,
    RepairPolicyViolation,
    SolverCache,
    SpecFreeze,
    run_governed_patch,
)


def gate1_repair_hooks() -> None:
    print("=== Gate 1: Repair-Loop Governance Hooks (SpecFreeze, RepairBudget, ApprovalGate) ===")
    orig_src = (
        "def f(x, out):\n"
        "    requires(len(x) >= 1)\n"
        "    ensures(result >= 0)\n"
        "    return 0\n"
    )

    # 1a. SpecFreeze blocks removing `requires(len(x) >= 1)`
    blocked_spec = False
    try:
        run_governed_patch(
            orig_src,
            propose_fn=lambda s: s.replace("    requires(len(x) >= 1)\n", ""),
            verify_tcb_fn=lambda _: {"verified": True},
            hooks=[SpecFreeze()],
            apply=False,
        )
    except RepairPolicyViolation as exc:
        blocked_spec = "SpecFreeze" in str(exc)
    assert blocked_spec, "SpecFreeze failed to block weakened contract!"

    # 1b. ApprovalGate blocks `--apply` by default (even if TCB would pass!)
    blocked_apply = False
    with tempfile.TemporaryDirectory() as td:
        target = Path(td) / "kernel.py"
        target.write_text(orig_src, encoding="utf-8")
        try:
            run_governed_patch(
                orig_src,
                propose_fn=lambda s: s + "# repaired\n",
                verify_tcb_fn=lambda _: {"verified": True},
                hooks=[SpecFreeze(), ApprovalGate(approved=False)],
                apply=True,
                target_path=str(target),
            )
        except RepairPolicyViolation as exc:
            blocked_apply = "ApprovalGate" in str(exc)
        assert blocked_apply and target.read_text(encoding="utf-8") == orig_src

        # Proposal-only mode succeeds without writing disk
        res_prop = run_governed_patch(
            orig_src,
            propose_fn=lambda s: s + "# repaired\n",
            verify_tcb_fn=lambda _: {"verified": True},
            hooks=[SpecFreeze(), ApprovalGate(approved=False)],
            apply=False,
            target_path=str(target),
        )
        assert res_prop["verified"] and not res_prop["applied"]

        # Explicit approval succeeds AND writes disk
        res_ok = run_governed_patch(
            orig_src,
            propose_fn=lambda s: s + "# repaired\n",
            verify_tcb_fn=lambda _: {"verified": True},
            hooks=[SpecFreeze(), ApprovalGate(approved=True)],
            apply=True,
            target_path=str(target),
        )
        assert res_ok["verified"] and res_ok["applied"] and "# repaired" in target.read_text(encoding="utf-8")

    # 1c. RepairBudget enforces max_rounds & SolverCache tracks hits/misses
    bud = RepairBudget(max_rounds=1)
    run_governed_patch(orig_src, lambda s: s, lambda _: {"verified": True}, hooks=[bud])
    budget_hit = False
    try:
        run_governed_patch(orig_src, lambda s: s, lambda _: {"verified": True}, hooks=[bud])
    except RepairPolicyViolation:
        budget_hit = True
    assert budget_hit, "RepairBudget failed to trigger on round 2!"

    sc = SolverCache()
    assert sc.lookup("abc") is None
    sc.store("abc", "unsat")
    assert sc.lookup("abc") == "unsat" and sc.hits == 1 and sc.misses == 1
    print("  [PASS] SpecFreeze, ApprovalGate (default-deny), RepairBudget & SolverCache verified")


def gate2_proof_event_stream() -> None:
    print("=== Gate 2: Versioned JSONL Proof Event Stream & Sink Fault Isolation ===")
    with tempfile.TemporaryDirectory(prefix="pyrattle_v42_ev_") as td:
        tmp = Path(td)
        jsonl_file = tmp / "proof_events.jsonl"

        def _hostile_sink(_ev):
            raise RuntimeError("simulated telemetry sink outage")

        stream = ProofEventStream(jsonl_path=str(jsonl_file), sink=_hostile_sink)
        res = trace_build_and_check(
            str(ROOT / "examples" / "ml_kernels.py"),
            str(tmp / "out"),
            backend="c",
            stream=stream,
        )
        assert res["ok"] is True, "Hostile observational sink MUST NOT fail verification verdict!"
        assert res["sink_errors"] >= 2, f"Expected isolated sink errors, got {res['sink_errors']}"
        lines = [json.loads(ln) for ln in jsonl_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) >= 2
        assert lines[0]["schema_version"] == SCHEMA_VERSION and lines[0]["event_type"] == "build_start"
        assert lines[1]["event_type"] == "cert_check"
        assert lines[1]["parent_span_id"] == lines[0]["span_id"]
        assert lines[1]["attributes"]["verified"] is True and lines[1]["attributes"]["obligations"] > 0
        print(
            f"  [PASS] JSONL stream ({len(lines)} correlated spans, schema={SCHEMA_VERSION}, "
            f"sink_errors={res['sink_errors']} isolated)"
        )


def gate3_conformance_and_cache_key() -> None:
    print("=== Gate 3: BackendConformance + ArrowUDFConformance + Versioned JIT Cache Key ===")

    class TestC11Backend(BackendConformance):
        backend = "c"

    suite = unittest.TestSuite([
        unittest.defaultTestLoader.loadTestsFromTestCase(TestC11Backend),
        unittest.defaultTestLoader.loadTestsFromTestCase(ArrowUDFConformance),
    ])
    runner = unittest.TextTestRunner(verbosity=0)
    result = runner.run(suite)
    assert result.wasSuccessful(), f"Conformance suite failed: {result.failures} {result.errors}"

    # Verify versioned JIT cache key changes across version, backend, arch & PYRATTLE_PORTABLE
    k_base = pyrattle.compute_jit_cache_key("def f(): pass", "c", version="2.4.0", arch="arm64", portable="0")
    k_ver = pyrattle.compute_jit_cache_key("def f(): pass", "c", version="2.5.0", arch="arm64", portable="0")
    k_be = pyrattle.compute_jit_cache_key("def f(): pass", "metal", version="2.4.0", arch="arm64", portable="0")
    k_arch = pyrattle.compute_jit_cache_key("def f(): pass", "c", version="2.4.0", arch="x86_64", portable="0")
    k_port = pyrattle.compute_jit_cache_key("def f(): pass", "c", version="2.4.0", arch="arm64", portable="1")
    assert len({k_base, k_ver, k_be, k_arch, k_port}) == 5, "JIT cache key collision across config dimensions!"
    print(f"  [PASS] Conformance ({result.testsRun}/{result.testsRun} passed) + 5/5 distinct JIT cache keys verified")


def main() -> int:
    gate1_repair_hooks()
    gate2_proof_event_stream()
    gate3_conformance_and_cache_key()
    print("\nALL 3/3 v42 PRIORITY 3 REPAIR HOOKS, PROOF EVENTS & CONFORMANCE GATES PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
