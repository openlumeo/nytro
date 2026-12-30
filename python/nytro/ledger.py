"""Append-only bitemporal proof & performance ledger (`nytro ledger`).

Tracks verified kernel proofs and hardware latency receipts across two orthogonal
time axes without touching the fast CAS binary lookup path:
  - `valid_time`: commit / artifact timestamp in the repository.
  - `tx_time`: recording / verification time (honors `NYTRO_NOW` for deterministic tests).

Features:
  - Append-only versions with `valid_to` / `tx_to` tombstones (never deletes history).
  - 3-tier trust confidence ladder: `PROVED` (3) > `AUDITED` (2) > `UNCHECKED` (1).
    Under the default `confidence` policy, a lower-trust record cannot silently clobber
    a `PROVED` fact unless explicitly forced via `--policy tx-latest`.
  - Line-churn suppression: moving a kernel to a different line (`source_location`)
    appends to `loc` without creating a spurious new proof version.
  - Memory-bomb guard: enforces `NYTRO_MAX_LEDGER_BYTES` (default 128 MiB) before parsing.
  - Regression detection: flags latency regressions or trust-tier downgrades between commits.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCHEMA = "nytro.bitemporal_ledger.v1"
DEFAULT_MAX_LEDGER_BYTES = 128 * 1024 * 1024

CONFIDENCE_RANK = {
    "PROVED": 3,
    "AUDITED": 2,
    "UNCHECKED": 1,
}

_NON_MATERIAL_KEYS = frozenset({"source_location", "notes"})


def now_iso() -> str:
    override = os.environ.get("NYTRO_NOW", "").strip()
    if override:
        return override
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def max_ledger_bytes() -> int:
    raw = os.environ.get("NYTRO_MAX_LEDGER_BYTES", "").strip().upper()
    if not raw:
        return DEFAULT_MAX_LEDGER_BYTES
    mult = 1
    if raw.endswith("GB"):
        mult, raw = 1024 * 1024 * 1024, raw[:-2].strip()
    elif raw.endswith("MB"):
        mult, raw = 1024 * 1024, raw[:-2].strip()
    elif raw.endswith("KB"):
        mult, raw = 1024, raw[:-2].strip()
    try:
        val = int(raw)
        return val * mult if val > 0 else DEFAULT_MAX_LEDGER_BYTES
    except ValueError:
        return DEFAULT_MAX_LEDGER_BYTES


def load_ledger(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {"schema": SCHEMA, "entries": {}}
    cap = max_ledger_bytes()
    size = path.stat().st_size
    if size > cap:
        raise ValueError(f"Ledger file {path} exceeds size cap ({size} > {cap} bytes)")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema") != SCHEMA or not isinstance(data.get("entries"), dict):
        raise ValueError(f"Invalid Nytro ledger schema in {path}")
    return data


def save_ledger(path: Path, data: Dict[str, Any]) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink ledger: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=2, sort_keys=True) + "\n"
    fd, tmp = tempfile.mkstemp(prefix=".nytro_ledger_", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _material_payload(attrs: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in attrs.items() if k not in _NON_MATERIAL_KEYS}


def record_entry(
    ledger: Dict[str, Any],
    *,
    kernel_id: str,
    commit: str,
    trust_tier: str,
    pyvir_sha256: str = "",
    ptx_sha256: str = "",
    latency_us: Optional[float] = None,
    hardware: str = "",
    source_location: str = "",
    valid_time: Optional[str] = None,
    tx_time: Optional[str] = None,
    policy: str = "confidence",
) -> Tuple[str, Dict[str, Any]]:
    tier = trust_tier.upper()
    if tier not in CONFIDENCE_RANK:
        raise ValueError(f"Unsupported trust_tier {trust_tier!r}; expected one of {tuple(CONFIDENCE_RANK)}")
    vt = valid_time or now_iso()
    tt = tx_time or now_iso()

    attrs: Dict[str, Any] = {
        "commit": commit,
        "trust_tier": tier,
        "pyvir_sha256": pyvir_sha256,
        "ptx_sha256": ptx_sha256,
        "latency_us": latency_us,
        "hardware": hardware,
        "source_location": source_location,
    }

    versions: List[Dict[str, Any]] = ledger["entries"].setdefault(kernel_id, [])
    active = [v for v in versions if v.get("tx_to") is None and v.get("valid_to") is None]
    if active:
        cur = active[-1]
        cur_attrs = cur["attrs"]
        # Pure line-churn move: same material proof/latency/commit, only source_location moved
        if _material_payload(cur_attrs) == _material_payload(attrs):
            if source_location and source_location != cur_attrs.get("source_location"):
                cur.setdefault("loc", []).append(
                    {"commit": commit, "valid_from": vt, "tx_from": tt, "source_location": source_location}
                )
            cur["seen"] = vt
            return "location_updated", cur

        # Confidence-ladder conflict check for the same commit
        cur_rank = CONFIDENCE_RANK.get(cur_attrs.get("trust_tier", "UNCHECKED"), 1)
        new_rank = CONFIDENCE_RANK[tier]
        if policy == "confidence" and cur_attrs.get("commit") == commit and new_rank < cur_rank:
            return "rejected_lower_confidence", cur

        # Supersede prior active version cleanly with tombstones
        if cur_attrs.get("commit") == commit:
            cur["tx_to"] = tt
        else:
            cur["valid_to"] = vt

    rec: Dict[str, Any] = {
        "valid_from": vt,
        "valid_to": None,
        "tx_from": tt,
        "tx_to": None,
        "attrs": attrs,
        "loc": [],
        "seen": vt,
    }
    versions.append(rec)
    return "recorded", rec


def query_as_of(
    ledger: Dict[str, Any],
    *,
    valid_at: Optional[str] = None,
    tx_at: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    vt = valid_at or "9999-12-31T23:59:59Z"
    tt = tx_at or "9999-12-31T23:59:59Z"
    snapshot: Dict[str, Dict[str, Any]] = {}
    for kid, versions in ledger["entries"].items():
        for v in versions:
            if v["valid_from"] <= vt and (v["valid_to"] is None or vt < v["valid_to"]):
                if v["tx_from"] <= tt and (v["tx_to"] is None or tt < v["tx_to"]):
                    attrs = dict(v["attrs"])
                    # Overlay latest visible source_location move
                    for loc in v.get("loc", ()):
                        if loc["valid_from"] <= vt and loc["tx_from"] <= tt:
                            attrs["source_location"] = loc["source_location"]
                    snapshot[kid] = attrs
    return snapshot


def find_regressions(
    ledger: Dict[str, Any],
    *,
    max_regression_pct: float = 10.0,
) -> List[Dict[str, Any]]:
    regressions: List[Dict[str, Any]] = []
    for kid, versions in ledger["entries"].items():
        live = [v for v in versions if v.get("tx_to") is None]
        if len(live) < 2:
            continue
        prev = live[-2]["attrs"]
        curr = live[-1]["attrs"]
        p_rank = CONFIDENCE_RANK.get(prev.get("trust_tier", "UNCHECKED"), 1)
        c_rank = CONFIDENCE_RANK.get(curr.get("trust_tier", "UNCHECKED"), 1)
        if c_rank < p_rank:
            regressions.append(
                {
                    "kernel_id": kid,
                    "kind": "trust_downgrade",
                    "prev_tier": prev.get("trust_tier"),
                    "curr_tier": curr.get("trust_tier"),
                    "prev_commit": prev.get("commit"),
                    "curr_commit": curr.get("commit"),
                }
            )
        p_lat = prev.get("latency_us")
        c_lat = curr.get("latency_us")
        if isinstance(p_lat, (int, float)) and isinstance(c_lat, (int, float)) and p_lat > 0:
            pct = 100.0 * (float(c_lat) - float(p_lat)) / float(p_lat)
            if pct > max_regression_pct:
                regressions.append(
                    {
                        "kernel_id": kid,
                        "kind": "latency_regression",
                        "prev_us": p_lat,
                        "curr_us": c_lat,
                        "delta_pct": round(pct, 2),
                        "prev_commit": prev.get("commit"),
                        "curr_commit": curr.get("commit"),
                    }
                )
    return regressions


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="nytro ledger",
        description="Append-only bitemporal proof & benchmark regression ledger.",
    )
    ap.add_argument("--file", default="nytro-ledger.json", help="Ledger JSON path (default: nytro-ledger.json)")
    sub = ap.add_subparsers(dest="subcmd", required=True)

    p_rec = sub.add_parser("record", help="Record a kernel proof / benchmark entry")
    p_rec.add_argument("--kernel", required=True)
    p_rec.add_argument("--commit", required=True)
    p_rec.add_argument("--tier", choices=("PROVED", "AUDITED", "UNCHECKED"), default="PROVED")
    p_rec.add_argument("--pyvir-sha", default="")
    p_rec.add_argument("--ptx-sha", default="")
    p_rec.add_argument("--latency-us", type=float, default=None)
    p_rec.add_argument("--hardware", default="")
    p_rec.add_argument("--loc", default="")
    p_rec.add_argument("--policy", choices=("confidence", "tx-latest"), default="confidence")

    p_asof = sub.add_parser("as-of", help="Query ledger snapshot as of valid/tx ISO timestamps")
    p_asof.add_argument("--valid-at", default=None)
    p_asof.add_argument("--tx-at", default=None)

    p_reg = sub.add_parser("regressions", help="Detect trust-tier downgrades or latency regressions")
    p_reg.add_argument("--max-regression-pct", type=float, default=10.0)

    ns = ap.parse_args(argv)
    path = Path(ns.file)
    ledger = load_ledger(path)

    if ns.subcmd == "record":
        status, rec = record_entry(
            ledger,
            kernel_id=ns.kernel,
            commit=ns.commit,
            trust_tier=ns.tier,
            pyvir_sha256=ns.pyvir_sha,
            ptx_sha256=ns.ptx_sha,
            latency_us=ns.latency_us,
            hardware=ns.hardware,
            source_location=ns.loc,
            policy=ns.policy,
        )
        save_ledger(path, ledger)
        print(json.dumps({"status": status, "kernel": ns.kernel, "record": rec}, indent=2))
        return 0 if status != "rejected_lower_confidence" else 1

    if ns.subcmd == "as-of":
        snap = query_as_of(ledger, valid_at=ns.valid_at, tx_at=ns.tx_at)
        print(json.dumps(snap, indent=2))
        return 0

    if ns.subcmd == "regressions":
        regs = find_regressions(ledger, max_regression_pct=ns.max_regression_pct)
        print(json.dumps({"regressions": regs, "count": len(regs)}, indent=2))
        return 1 if regs else 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
