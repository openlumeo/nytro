#!/usr/bin/env python3
"""PyRattle v2.12.0 Live Verified Serving Perimeter Boundary Suite (`test_v50_verified_serving_boundary.py`).

Tests Priority #3: pushing the formal proof boundary outward from compute kernels into the
live serving runtime (`GGUFReader`, `VerifiedModelBatchAdapter`, `VerifiedLLMServer`):
  1. Valid synthetic GGUF passes live `parse_gguf_header_verified` + `validate_gguf_tensor_table`
     and increments verified runtime guard counters.
  2. Hostile / malformed GGUFs (bad magic, truncated <24B, 64-bit count overflow DoS, and
     out-of-bounds tensor offset/size) are rejected BEFORE mmap tensor reads!
  3. Live `verified_check_distinct_slots` accepts pairwise-distinct KV batch slots and rejects
     duplicate or out-of-range slot assignments (`verify_distinct_slots_i32`).
  4. Live `verified_utf8_sse_split` (`utf8_safe_sse_prefix`) holds torn 4-byte emoji / 3-byte CJK
     UTF-8 bytes until completion and never emits broken replacement characters across SSE frames.
  5. Live `VerifiedLLMServer` `/health` & `/.well-known/oecp` report `verified_runtime_guards`
     with SHA-256-bound `pyvir_sha256` and live check counts.
"""

from __future__ import annotations

import json
import struct
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from pyrattle.llm import (
    LLaMA3Config,
    VerifiedLLaMA3Model,
    build_verified_llm_kernels,
    write_synthetic_llama3_gguf,
)
from pyrattle.llm.gguf_loader import GGUFReader, GGUFTokenizer
from pyrattle.llm.runtime_guards import (
    runtime_guards_status,
    verified_check_distinct_slots,
    verified_utf8_sse_split,
)
from pyrattle.serve import VerifiedLLMServer


def gate_1_live_gguf_verified_perimeter(tmp: Path) -> Path:
    print("[Gate 1/4] Live `GGUFReader` verified header & tensor-table perimeter...")
    gguf_path = tmp / "valid_tiny.gguf"
    cfg = LLaMA3Config(vocab_size=64, dim=64, hidden_dim=128, n_layers=1, n_heads=2, n_kv_heads=2, max_seq_len=32)
    write_synthetic_llama3_gguf(str(gguf_path), cfg)

    st0 = runtime_guards_status()
    with GGUFReader(str(gguf_path)) as rdr:
        assert rdr.version in (2, 3)
        assert len(rdr.tensors) > 0
    st1 = runtime_guards_status()
    assert st1["gguf_bpe_loaded"] is True
    assert len(st1["gguf_bpe_pyvir_sha256"]) == 64
    assert st1["checks"]["gguf_header_checks"] >= st0["checks"]["gguf_header_checks"] + 1
    assert st1["checks"]["gguf_tensor_table_checks"] >= st0["checks"]["gguf_tensor_table_checks"] + 1

    # Hostile 1: bad magic
    bad_magic = tmp / "bad_magic.gguf"
    bad_magic.write_bytes(b"NOPE" + b"\x00" * 64)
    try:
        GGUFReader(str(bad_magic))
        raise AssertionError("Bad magic GGUF must be rejected")
    except ValueError as exc:
        assert "verified" in str(exc).lower()

    # Hostile 2: truncated < 24 bytes
    trunc = tmp / "trunc.gguf"
    trunc.write_bytes(b"GGUF\x03\x00\x00\x00\x01\x00")
    try:
        GGUFReader(str(trunc))
        raise AssertionError("Truncated GGUF must be rejected")
    except ValueError as exc:
        assert "verified" in str(exc).lower()

    # Hostile 3: 64-bit tensor_count DoS overflow (upper 32 bits non-zero)
    dos = tmp / "dos_count.gguf"
    dos.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, (1 << 40), 0) + b"\x00" * 64)
    try:
        GGUFReader(str(dos))
        raise AssertionError("64-bit overflow tensor_count GGUF must be rejected")
    except ValueError as exc:
        assert "verified" in str(exc).lower()

    # Hostile 4: valid header & metadata, but truncated tensor payload (OOB tensor table!)
    raw = bytearray(gguf_path.read_bytes())
    truncated_payload = tmp / "oob_tensor.gguf"
    truncated_payload.write_bytes(bytes(raw[:-16]))
    try:
        GGUFReader(str(truncated_payload))
        raise AssertionError("Truncated tensor-payload GGUF must be rejected by validate_gguf_tensor_table")
    except ValueError as exc:
        assert "validate_gguf_tensor_table" in str(exc)

    print(
        f"  PASS: Valid GGUF verified + 4/4 hostile GGUFs rejected "
        f"(pyvir_sha={st1['gguf_bpe_pyvir_sha256'][:16]}..)"
    )
    return gguf_path


def gate_2_distinct_slot_guard() -> None:
    print("[Gate 2/4] Live `verify_distinct_slots_i32` KV-pool write injectivity guard...")
    verified_check_distinct_slots([0, 3, 5, 7], max_slots=8)
    for bad in ([0, 2, 2, 4], [-1, 0], [0, 8]):
        try:
            verified_check_distinct_slots(bad, max_slots=8)
            raise AssertionError(f"Expected rejection for slot_ids={bad}")
        except ValueError as exc:
            assert "verify_distinct_slots_i32" in str(exc)
    st = runtime_guards_status()
    assert st["serving_kernels_loaded"] is True
    assert len(st["serving_kernels_pyvir_sha256"]) == 64
    assert st["checks"]["distinct_slot_checks"] >= 4
    print(f"  PASS: Pairwise distinct slots verified + 3/3 aliasing/OOB batches rejected (pyvir_sha={st['serving_kernels_pyvir_sha256'][:16]}..)")


def gate_3_utf8_sse_guard() -> None:
    print("[Gate 3/4] Live `utf8_safe_sse_prefix` multi-byte UTF-8 SSE delta guard...")
    # 4-byte rocket emoji U+1F680 = F0 9F 9A 80, split across 2 streaming tokens!
    full = "Hi 🚀世界!".encode("utf-8")
    # Cut right inside the 4-byte emoji (after byte 2 of emoji)
    cut1 = full[:5]
    head1, tail1 = verified_utf8_sse_split(cut1)
    assert head1 == "Hi ", f"Expected 'Hi ', got {head1!r}"
    assert tail1 == b"\xf0\x9f", f"Expected held 2 bytes, got {tail1!r}"

    # Next chunk finishes emoji and cuts inside 3-byte CJK '世'
    cut2 = tail1 + full[5:9]
    head2, tail2 = verified_utf8_sse_split(cut2)
    assert head2 == "🚀", f"Expected rocket emoji, got {head2!r}"
    assert len(tail2) == 2

    # Final chunk completes CJK + '!'
    head3, tail3 = verified_utf8_sse_split(tail2 + full[9:])
    assert head3 == "世界!" and tail3 == b""
    assert head1 + head2 + head3 == "Hi 🚀世界!"
    print("  PASS: Torn 4-byte emoji + 3-byte CJK UTF-8 stream reassembled bit-exactly with 0 replacement chars")


def gate_4_live_server_attestation(gguf_path: Path) -> None:
    print("[Gate 4/4] Live `VerifiedLLMServer` `/health`, `/.well-known/oecp` & `VerifiedModelBatchAdapter` attestation...")
    from pyrattle.llm import load_verified_gguf
    from pyrattle.llm.engine import RequestState, ScheduledItem, VerifiedModelBatchAdapter

    m, tok, rdr, proof_meta = load_verified_gguf(str(gguf_path), max_seq_len=32, backend="c", verbose=False)
    try:
        adapter = VerifiedModelBatchAdapter(m, max_batch_rows=4, use_batch=False)
        r1 = RequestState(req_id=101, prompt_tokens=[1, 2], max_new_tokens=4, computed_tokens=2, generated_tokens=[3])
        r2 = RequestState(req_id=102, prompt_tokens=[1, 4], max_new_tokens=4, computed_tokens=2, generated_tokens=[5])
        it1 = ScheduledItem(req_id=101, num_tokens=1, is_prefill=False, new_pages_needed=0)
        it2 = ScheduledItem(req_id=102, num_tokens=1, is_prefill=False, new_pages_needed=0)

        st_before = runtime_guards_status()["checks"]["distinct_slot_checks"]
        out = adapter([(r1, it1), (r2, it2)])
        assert set(out.keys()) == {101, 102}
        st_after = runtime_guards_status()["checks"]["distinct_slot_checks"]
        assert st_after >= st_before + 1, "VerifiedModelBatchAdapter did not invoke verified_check_distinct_slots!"

        # Simulate a buggy scheduler aliasing two requests to the same KV slot -> MUST trap via verified kernel!
        adapter._req_to_slot[102] = adapter._req_to_slot[101]
        try:
            adapter([(r1, it1), (r2, it2)])
            raise AssertionError("Duplicate slot batch must be rejected by VerifiedModelBatchAdapter!")
        except ValueError as exc:
            assert "verify_distinct_slots_i32" in str(exc)

        srv = VerifiedLLMServer(m, tok, proof_meta, model_id="tiny-guard-test", host="127.0.0.1", port=0, num_slots=2)
        health = srv.health_payload()
        oecp = srv.oecp_capabilities()
        for name, doc in (("/health", health), ("/.well-known/oecp", oecp)):
            vg = doc.get("verified_runtime_guards")
            assert vg is not None, f"Missing verified_runtime_guards in {name}"
            assert vg["gguf_bpe_loaded"] is True and len(vg["gguf_bpe_pyvir_sha256"]) == 64
            assert vg["serving_kernels_loaded"] is True and len(vg["serving_kernels_pyvir_sha256"]) == 64
            assert vg["checks"]["gguf_header_checks"] >= 2
            assert vg["checks"]["distinct_slot_checks"] >= 3
            assert vg["checks"]["utf8_sse_checks"] >= 1
        print(
            f"  PASS: /health, /.well-known/oecp & batch adapter attest verified runtime guards "
            f"(checks={health['verified_runtime_guards']['checks']})"
        )
    finally:
        rdr.close()


def main() -> None:
    print("=== PyRattle v2.12.0 Live Verified Serving Perimeter Boundary Suite ===")
    with tempfile.TemporaryDirectory(prefix="pyrattle_v50_guards_") as td:
        gp = gate_1_live_gguf_verified_perimeter(Path(td))
        gate_2_distinct_slot_guard()
        gate_3_utf8_sse_guard()
        gate_4_live_server_attestation(gp)
    print("\nALL V2.12.0 LIVE VERIFIED SERVING PERIMETER GATES PASSED!")


if __name__ == "__main__":
    main()
