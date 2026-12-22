"""Live Formally Verified Serving Perimeter Guards (`pyrattle.llm.runtime_guards`).

Pushes PyRattle's proof boundary outward from compute kernels into the live serving
runtime perimeter (GGUF binary parsing, multi-slot KV-pool distinctness, and UTF-8
SSE streaming) using compiled, `pyrattle-check`-audited C11 `abi3` extensions built
from `verified_gguf_bpe.py` and `verified_serving_kernels.py`:

  1. `verified_validate_gguf_header`       -> `parse_gguf_header_verified` (zero OOB / zero i64 overflow)
  2. `verified_validate_gguf_tensor_table` -> `validate_gguf_tensor_table` (proves every tensor fits in file)
  3. `verified_check_distinct_slots`       -> `verify_distinct_slots_i32`  (proves injective slot-to-KV writes)
  4. `verified_utf8_sse_split`             -> `utf8_safe_sse_prefix`       (prevents torn multi-byte UTF-8 SSE)
"""

from __future__ import annotations

import hashlib
import hmac
import importlib.machinery
import importlib.util
import os
import subprocess
import sysconfig
import threading
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

import pyrattle

_LOCK = threading.Lock()
_GGUF_MOD: Any = None
_GGUF_META: Dict[str, Any] = {}
_SERVING_MOD: Any = None
_SERVING_META: Dict[str, Any] = {}

_COUNTERS: Dict[str, int] = {
    "gguf_header_checks": 0,
    "gguf_tensor_table_checks": 0,
    "distinct_slot_checks": 0,
    "utf8_sse_checks": 0,
    "bpe_merge_calls": 0,
    "paged_kv_writes": 0,
    "paged_attn_calls": 0,
}


def _locate_guard_source(filename: str) -> Path:
    packaged = Path(__file__).resolve().parent / filename
    if packaged.is_file():
        return packaged
    repo_ex = Path(__file__).resolve().parent.parent.parent.parent / "examples" / filename
    if repo_ex.is_file():
        return repo_ex
    raise FileNotFoundError(
        f"Could not locate verified guard source `{filename}` inside `pyrattle.llm` or `examples/`."
    )


def _build_and_audit_guard(mod_name: str, filename: str) -> Tuple[Any, Dict[str, Any]]:
    src_path = _locate_guard_source(filename)
    src_hash = hashlib.sha256(src_path.read_bytes()).hexdigest()[:16]
    base = Path(os.environ.get("PYRATTLE_CACHE_DIR", str(Path.home() / ".cache" / "pyrattle")))
    out_dir = base / "guards" / f"{pyrattle.__version__}_{src_hash}" / "c"
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(out_dir, 0o700)
    except OSError:
        pass

    so_path = out_dir / f"{mod_name}.abi3.so"
    so_sha_path = out_dir / f"{mod_name}.abi3.so.sha256"
    cert_path = out_dir / f"{mod_name}.pyrcert"
    pyvir_path = out_dir / f"{mod_name}.pyvir"

    cache_hit = so_path.is_file() and so_sha_path.is_file() and cert_path.is_file() and pyvir_path.is_file()
    if not cache_hit:
        cli = pyrattle._bin_path("pyrattle")
        rt = pyrattle._runtime_lib_path()
        cmd = [cli, "build", str(src_path), "--out-dir", str(out_dir), "--backend", "c", "--runtime-lib", rt]
        py_inc = sysconfig.get_path("include") or ""
        if py_inc and os.path.isfile(os.path.join(py_inc, "Python.h")):
            cmd.extend(["--python-include", py_inc])
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Failed to build verified guard `{mod_name}`:\n{proc.stdout}\n{proc.stderr}")

    # 1. Independently verify `.pyrcert` against frozen `.pyvir` BEFORE dlopen!
    checker = pyrattle._bin_path("pyrattle-check")
    chk = subprocess.run(
        [checker, str(cert_path), "--pyvir", str(pyvir_path)],
        capture_output=True,
        text=True,
    )
    if chk.returncode != 0 or "VERIFIED OK" not in chk.stdout or "witnesses_bound=true" not in chk.stdout:
        raise RuntimeError(
            f"No-Proof-No-Guard: `pyrattle-check` rejected `{mod_name}`:\n{chk.stdout}\n{chk.stderr}"
        )

    # 2. Verify `.abi3.so` SHA-256 sidecar BEFORE dlopen (constant-time)!
    actual_so_sha = hashlib.sha256(so_path.read_bytes()).hexdigest()
    if cache_hit:
        if not so_sha_path.is_file():
            raise RuntimeError(f"No-Proof-No-Guard: missing binary integrity sidecar `{so_sha_path}`")
        expected_so_sha = so_sha_path.read_text(encoding="utf-8").strip()
        if not hmac.compare_digest(expected_so_sha, actual_so_sha):
            raise RuntimeError(
                f"No-Proof-No-Guard: `.abi3.so` SHA-256 mismatch for cached guard `{mod_name}` (possible tampering)"
            )
    else:
        tmp_sha = out_dir / f"{mod_name}.abi3.so.sha256.tmp.{os.getpid()}"
        tmp_sha.write_text(actual_so_sha + "\n", encoding="utf-8")
        os.replace(tmp_sha, so_sha_path)

    loader = importlib.machinery.ExtensionFileLoader(mod_name, str(so_path))
    spec = importlib.util.spec_from_loader(mod_name, loader)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)

    # 3. Bind loaded native module's compiled-in PyVIR SHA-256 to `.pyvir` AND `.pyrcert`!
    pyvir_sha = hashlib.sha256(pyvir_path.read_bytes()).hexdigest()
    manifest_fn = getattr(mod, "__pyrattle_manifest__", None)
    if manifest_fn is None:
        raise RuntimeError(f"No-Proof-No-Guard: `{mod_name}` missing __pyrattle_manifest__()")
    mod_sha = str(manifest_fn().get("pyvir_sha256", ""))
    if not hmac.compare_digest(mod_sha, pyvir_sha):
        raise RuntimeError(
            f"No-Proof-No-Guard: loaded binary pyvir_sha256 `{mod_sha}` != `.pyvir` SHA-256 `{pyvir_sha}`"
        )
    expected_cert_line = f"PYVIR_SHA256 {pyvir_sha}"
    cert_lines = cert_path.read_text(encoding="utf-8").splitlines()
    if not any(hmac.compare_digest(ln.strip(), expected_cert_line) for ln in cert_lines):
        raise RuntimeError(f"No-Proof-No-Guard: `.pyrcert` does not bind `{pyvir_sha}` for `{mod_name}`")

    meta = {
        "module": mod_name,
        "pyvir_sha256": pyvir_sha,
        "cert_verified": True,
        "checker_line": chk.stdout.strip().splitlines()[-1],
    }
    return mod, meta


def _ensure_gguf_mod() -> Any:
    global _GGUF_MOD, _GGUF_META
    if _GGUF_MOD is not None:
        return _GGUF_MOD
    with _LOCK:
        if _GGUF_MOD is None:
            _GGUF_MOD, _GGUF_META = _build_and_audit_guard("verified_gguf_bpe", "verified_gguf_bpe.py")
    return _GGUF_MOD


def _ensure_serving_mod() -> Any:
    global _SERVING_MOD, _SERVING_META
    if _SERVING_MOD is not None:
        return _SERVING_MOD
    with _LOCK:
        if _SERVING_MOD is None:
            _SERVING_MOD, _SERVING_META = _build_and_audit_guard(
                "verified_serving_kernels", "verified_serving_kernels.py"
            )
    return _SERVING_MOD


def verified_validate_gguf_header(raw_header: bytes) -> Tuple[int, int, int]:
    """Validate a GGUF binary header via formally proved `parse_gguf_header_verified`.

    Returns `(version, n_tensors, n_kv)` or raises `ValueError` on malformed/hostile input.
    """
    if len(raw_header) == 0:
        raise ValueError("Empty GGUF file rejected by verified header guard")
    mod = _ensure_gguf_mod()
    arr = np.ascontiguousarray(np.frombuffer(raw_header[:24], dtype=np.uint8))
    ver, n_tensors, n_kv = mod.parse_gguf_header_verified(arr)
    _COUNTERS["gguf_header_checks"] += 1
    if int(ver) < 0:
        raise ValueError(
            "Malformed or hostile GGUF header rejected by formally verified `parse_gguf_header_verified`"
        )
    return int(ver), int(n_tensors), int(n_kv)


def verified_validate_gguf_tensor_table(
    offsets: Sequence[int],
    nbytes: Sequence[int],
    data_offset: int,
    file_len: int,
) -> None:
    """Prove every GGUF tensor `[data_offset + off, +nbytes)` fits inside `file_len` with zero overflow."""
    if not offsets:
        return
    if data_offset < 24 or data_offset > file_len:
        raise ValueError(
            f"Invalid GGUF data_offset={data_offset} for file_len={file_len} rejected by verified tensor guard"
        )
    mod = _ensure_gguf_mod()
    off_arr = np.ascontiguousarray(np.asarray(offsets, dtype=np.int64))
    sz_arr = np.ascontiguousarray(np.asarray(nbytes, dtype=np.int64))
    ok = int(mod.validate_gguf_tensor_table(off_arr, sz_arr, int(data_offset), int(file_len)))
    _COUNTERS["gguf_tensor_table_checks"] += 1
    if ok != 1:
        raise ValueError(
            "Out-of-bounds or overflowing GGUF tensor table rejected by formally verified `validate_gguf_tensor_table`"
        )


def verified_check_distinct_slots(slot_ids: Sequence[int], max_slots: int) -> None:
    """Prove all active slot IDs in a continuous batch are in `[0, max_slots)` and pairwise distinct."""
    if not slot_ids:
        return
    mod = _ensure_serving_mod()
    arr = np.ascontiguousarray(np.asarray(slot_ids, dtype=np.int32))
    ok = int(mod.verify_distinct_slots_i32(arr, int(max_slots)))
    _COUNTERS["distinct_slot_checks"] += 1
    if ok != 1:
        raise ValueError(
            f"Duplicate or out-of-range KV batch slot_ids={list(slot_ids)} (max_slots={max_slots}) "
            f"rejected by formally verified `verify_distinct_slots_i32`"
        )


def verified_utf8_sse_split(pending_bytes: bytes) -> Tuple[str, bytes]:
    """Split `pending_bytes` into `(complete_utf8_text, trailing_incomplete_bytes)` using verified `utf8_safe_sse_prefix`."""
    if not pending_bytes:
        return "", b""
    mod = _ensure_gguf_mod()
    arr = np.ascontiguousarray(np.frombuffer(pending_bytes, dtype=np.uint8))
    safe_len = int(mod.utf8_safe_sse_prefix(arr))
    _COUNTERS["utf8_sse_checks"] += 1
    if safe_len <= 0:
        return "", pending_bytes
    head = pending_bytes[:safe_len].decode("utf-8", errors="replace")
    tail = pending_bytes[safe_len:]
    return head, tail


def verified_bpe_merge_step(
    tokens_arr: np.ndarray,
    tok_len: int,
    merge_a: int,
    merge_b: int,
    merged_id: int,
) -> int:
    """Execute one formally proved (`WHILE_TERM` + `BOUNDS`) BPE merge pass via `bpe_merge_step_verified`."""
    mod = _ensure_gguf_mod()
    new_len = int(mod.bpe_merge_step_verified(tokens_arr, int(tok_len), int(merge_a), int(merge_b), int(merged_id)))
    _COUNTERS["bpe_merge_calls"] += 1
    return new_len


def verified_paged_kv_write(
    k_in: np.ndarray,
    v_in: np.ndarray,
    block_table: np.ndarray,
    k_pool: np.ndarray,
    v_pool: np.ndarray,
    req_id: int,
    pos: int,
    block_size: int,
) -> None:
    """Write a `[H_kv, D]` K/V token into paged physical blocks via verified `paged_kv_write_f32`."""
    mod = _ensure_serving_mod()
    mod.paged_kv_write_f32(k_in, v_in, block_table, k_pool, v_pool, int(req_id), int(pos), int(block_size))
    _COUNTERS["paged_kv_writes"] += 1


def verified_paged_attention_decode(
    q: np.ndarray,
    k_pool: np.ndarray,
    v_pool: np.ndarray,
    block_table: np.ndarray,
    out: np.ndarray,
    req_id: int,
    seq_len: int,
    block_size: int,
    kv_groups: int,
    scale: float,
) -> None:
    """Run verified GQA paged FlashAttention decode over physical blocks via `paged_attention_decode_f32`."""
    mod = _ensure_serving_mod()
    mod.paged_attention_decode_f32(
        q, k_pool, v_pool, block_table, out, int(req_id), int(seq_len), int(block_size), int(kv_groups), np.float32(scale)
    )
    _COUNTERS["paged_attn_calls"] += 1


def runtime_guards_status() -> Dict[str, Any]:
    """Return live proof attestation metadata & counters for all active verified runtime guards."""
    return {
        "gguf_bpe_loaded": _GGUF_MOD is not None,
        "gguf_bpe_pyvir_sha256": _GGUF_META.get("pyvir_sha256", ""),
        "serving_kernels_loaded": _SERVING_MOD is not None,
        "serving_kernels_pyvir_sha256": _SERVING_META.get("pyvir_sha256", ""),
        "checks": dict(_COUNTERS),
    }
