"""Composable Governance Hooks for the Verify -> Repair CEGIS Loop (`pyrattle.repair_hooks`, `v2.4.0`).

Implements LangChain-inspired middleware around `pyrattle fix` / `pyrattle-mcp` while preserving
PyRattle's core trust boundary:
  - Hooks may inspect, budget, cache, freeze specs, or require human approval before disk writes.
  - **The final `pyrattle-check` TCB gate is NEVER wrappable or bypassable by any hook.**

Built-in hooks:
  - `RepairBudget(max_rounds=4, max_solver_calls=16)` — bounds repair iterations & solver calls.
  - `SpecFreeze()` — rejects any candidate patch that deletes or weakens `requires(...)`/`ensures(...)`.
  - `ApprovalGate(approved=False)` — ON by default; refuses writing patches to disk without explicit approval.
  - `SolverCache()` — records/replays solver lookups by `VC_SHA256` (test/dev aid; never replaces `pyrattle-check`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence


class RepairPolicyViolation(RuntimeError):
    """Raised when a governance hook blocks an unsafe, unapproved, or over-budget repair step."""


class RepairHook:
    """Base middleware hook for the PyRattle verify -> repair loop."""

    def before_repair(self, ctx: Dict[str, Any]) -> None:
        pass

    def after_counterexample(self, ctx: Dict[str, Any], counterexample: Dict[str, Any]) -> None:
        pass

    def wrap_patch(self, original_src: str, candidate_src: str, ctx: Dict[str, Any]) -> str:
        return candidate_src

    def after_repair(self, ctx: Dict[str, Any], result: Dict[str, Any]) -> None:
        pass


@dataclass
class RepairBudget(RepairHook):
    max_rounds: int = 4
    max_solver_calls: int = 16
    rounds_used: int = 0
    solver_calls_used: int = 0

    def before_repair(self, ctx: Dict[str, Any]) -> None:
        self.rounds_used += 1
        if self.rounds_used > self.max_rounds:
            raise RepairPolicyViolation(
                f"RepairBudget exceeded: round {self.rounds_used} > max_rounds={self.max_rounds}"
            )

    def record_solver_call(self) -> None:
        self.solver_calls_used += 1
        if self.solver_calls_used > self.max_solver_calls:
            raise RepairPolicyViolation(
                f"RepairBudget exceeded: solver calls {self.solver_calls_used} > max_solver_calls={self.max_solver_calls}"
            )


class SpecFreeze(RepairHook):
    """Blocks any candidate repair patch that deletes or alters existing `requires(...)`/`ensures(...)` lines."""

    _SPEC_RE = re.compile(r"^\s*(requires|ensures)\s*\(.+\)\s*$")

    @classmethod
    def _extract_specs(cls, src: str) -> List[str]:
        return [ln.strip() for ln in src.splitlines() if cls._SPEC_RE.match(ln)]

    def wrap_patch(self, original_src: str, candidate_src: str, ctx: Dict[str, Any]) -> str:
        orig_specs = self._extract_specs(original_src)
        cand_specs = set(self._extract_specs(candidate_src))
        removed = [s for s in orig_specs if s not in cand_specs]
        if removed:
            raise RepairPolicyViolation(
                f"SpecFreeze blocked patch weakening/removing existing contract(s): {removed}"
            )
        return candidate_src


@dataclass
class ApprovalGate(RepairHook):
    """Human-in-the-loop approval gate (default-deny for `--apply` file writes!)."""

    approved: bool = False
    approver_fn: Optional[Callable[[str, str], bool]] = None

    def wrap_patch(self, original_src: str, candidate_src: str, ctx: Dict[str, Any]) -> str:
        if not ctx.get("apply", False):
            # Proposal-only mode is always allowed
            return candidate_src
        if self.approved:
            return candidate_src
        if self.approver_fn is not None and bool(self.approver_fn(original_src, candidate_src)):
            return candidate_src
        raise RepairPolicyViolation(
            "ApprovalGate blocked `--apply` disk write: explicit human/session approval is required"
        )


@dataclass
class SolverCache(RepairHook):
    """In-memory solver cache keyed by `VC_SHA256` (observational speedup; never bypasses `pyrattle-check`)."""

    entries: Dict[str, str] = field(default_factory=dict)
    hits: int = 0
    misses: int = 0

    def lookup(self, vc_sha256: str) -> Optional[str]:
        if vc_sha256 in self.entries:
            self.hits += 1
            return self.entries[vc_sha256]
        self.misses += 1
        return None

    def store(self, vc_sha256: str, verdict: str) -> None:
        self.entries[vc_sha256] = verdict


def run_governed_patch(
    original_src: str,
    propose_fn: Callable[[str], str],
    verify_tcb_fn: Callable[[str], Dict[str, Any]],
    *,
    hooks: Optional[Sequence[RepairHook]] = None,
    apply: bool = False,
    target_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute a governed repair step: hooks -> candidate patch -> mandatory unwrapped TCB check!"""
    active_hooks: List[RepairHook] = list(hooks) if hooks is not None else [
        RepairBudget(),
        SpecFreeze(),
        ApprovalGate(approved=False),
    ]
    ctx: Dict[str, Any] = {"apply": apply, "target_path": target_path}

    for h in active_hooks:
        h.before_repair(ctx)

    candidate = propose_fn(original_src)

    # Apply patch middleware outermost-first
    for h in active_hooks:
        candidate = h.wrap_patch(original_src, candidate, ctx)

    # Mandatory, UNWRAPPABLE TCB verification gate (never delegated to hooks!)
    tcb_res = verify_tcb_fn(candidate)
    if not tcb_res.get("verified", False):
        raise RepairPolicyViolation(f"TCB gate rejected repaired candidate: {tcb_res}")

    wrote = False
    if apply and target_path:
        with open(target_path, "w", encoding="utf-8") as fh:
            fh.write(candidate)
        wrote = True

    out = {"verified": True, "applied": wrote, "candidate": candidate, "tcb": tcb_res}
    for h in active_hooks:
        h.after_repair(ctx, out)
    return out
