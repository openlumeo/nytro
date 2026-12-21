"""Versioned Read-Only JSONL Proof Event Stream (`pyrattle.proof_events`, `v2.4.0`).

Emits correlated parent/child span events (`pyrattle.proof_event.v1`) for:
  - `build_start`, `obligation_end`, `smt_query`, `counterexample`, `cert_check`,
    `attest`, `dlopen_verified`, `serve_request`

Strict Trust Invariant:
  The event stream is 100% read-only and observational — any exception raised by a user
  event sink is isolated (`sink_errors += 1`) and can NEVER alter a verification verdict!
"""

from __future__ import annotations

import json
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pyrattle

SCHEMA_VERSION = "pyrattle.proof_event.v1"

ALLOWED_EVENT_TYPES = frozenset({
    "build_start",
    "obligation_start",
    "obligation_end",
    "smt_query",
    "counterexample",
    "cert_check",
    "attest",
    "dlopen_verified",
    "serve_request",
})


@dataclass
class ProofEvent:
    event_type: str
    run_id: str
    span_id: str
    parent_span_id: Optional[str]
    ts_unix: float
    duration_ms: float = 0.0
    attributes: Dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def to_json_line(self) -> str:
        return json.dumps({
            "schema_version": self.schema_version,
            "event_type": self.event_type,
            "run_id": self.run_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "ts_unix": round(self.ts_unix, 6),
            "duration_ms": round(self.duration_ms, 3),
            "attributes": self.attributes,
        }, sort_keys=True)


class ProofEventStream:
    """In-memory / JSONL-file event collector with isolated sink error handling."""

    def __init__(
        self,
        *,
        jsonl_path: Optional[str] = None,
        sink: Optional[Callable[[ProofEvent], None]] = None,
        run_id: Optional[str] = None,
    ) -> None:
        self.run_id = run_id or uuid.uuid4().hex[:16]
        self.jsonl_path = jsonl_path
        self._sink = sink
        self.events: List[ProofEvent] = []
        self.sink_errors: int = 0

    def emit(
        self,
        event_type: str,
        *,
        parent_span_id: Optional[str] = None,
        duration_ms: float = 0.0,
        **attributes: Any,
    ) -> str:
        if event_type not in ALLOWED_EVENT_TYPES:
            raise ValueError(f"Unknown proof event type `{event_type}`")
        span_id = uuid.uuid4().hex[:12]
        ev = ProofEvent(
            event_type=event_type,
            run_id=self.run_id,
            span_id=span_id,
            parent_span_id=parent_span_id,
            ts_unix=time.time(),
            duration_ms=duration_ms,
            attributes=attributes,
        )
        self.events.append(ev)
        if self.jsonl_path is not None:
            try:
                with open(self.jsonl_path, "a", encoding="utf-8") as fh:
                    fh.write(ev.to_json_line() + "\n")
            except Exception:
                self.sink_errors += 1
        if self._sink is not None:
            try:
                self._sink(ev)
            except Exception:
                # Observational sink errors MUST NEVER alter a verification verdict!
                self.sink_errors += 1
        return span_id

    def to_jsonl(self) -> str:
        return "\n".join(ev.to_json_line() for ev in self.events) + ("\n" if self.events else "")


def trace_build_and_check(
    src_path: str,
    out_dir: str,
    *,
    backend: str = "c",
    stream: Optional[ProofEventStream] = None,
) -> Dict[str, Any]:
    """Run `pyrattle build` + `pyrattle-check` and emit correlated JSONL proof events."""
    st = stream or ProofEventStream()
    src = Path(src_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mod_name = src.stem

    root_span = st.emit("build_start", pyr_backend=backend, source=str(src))
    cli = pyrattle._bin_path("pyrattle")
    checker = pyrattle._bin_path("pyrattle-check")

    t0 = time.perf_counter()
    bcp = subprocess.run(
        [cli, "build", str(src), "--out-dir", str(out), "--backend", backend],
        capture_output=True,
        text=True,
    )
    b_ms = (time.perf_counter() - t0) * 1000.0
    if bcp.returncode != 0:
        st.emit(
            "counterexample",
            parent_span_id=root_span,
            duration_ms=b_ms,
            pyr_backend=backend,
            stderr=(bcp.stderr or bcp.stdout)[:500],
        )
        return {"ok": False, "events": st.events, "sink_errors": st.sink_errors}

    cert_p = out / f"{mod_name}.pyrcert"
    vir_p = out / f"{mod_name}.pyvir"
    t1 = time.perf_counter()
    ccp = subprocess.run([checker, str(cert_p), "--pyvir", str(vir_p)], capture_output=True, text=True)
    c_ms = (time.perf_counter() - t1) * 1000.0
    ok = ccp.returncode == 0 and "witnesses_bound=true" in ccp.stdout
    sha = ""
    obs = 0
    for tok in ccp.stdout.split():
        if tok.startswith("sha256="):
            sha = tok.split("=", 1)[1]
        elif tok.startswith("obligations="):
            obs = int(tok.split("=", 1)[1])

    st.emit(
        "cert_check",
        parent_span_id=root_span,
        duration_ms=c_ms,
        pyr_backend=backend,
        pyr_cert_sha=sha,
        obligations=obs,
        verified=ok,
    )
    return {"ok": ok, "sha256": sha, "obligations": obs, "events": st.events, "sink_errors": st.sink_errors}
