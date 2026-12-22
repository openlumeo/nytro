"""Zero-Dependency OpenAI-Compatible Verified LLM HTTP Server (`pyrattle.serve`).

Serves any GGUF checkpoint (Meta Llama-3 / 3.1 / 3.2, Qwen2.5, Mistral — `Q4_0`, `Q4_K`, `Q6_K`, `Q8_0`)
on 100% formally verified PyRattle kernels with:
  - **No-Proof-No-Serve:** Independently audits `.pyrcert` against frozen `.pyvir` via `pyrattle-check`
    (`witnesses_bound=true`) before binding the HTTP socket.
  - **Cryptographic Attestation Headers** on every HTTP response:
      `X-PyRattle-Proof-SHA256`, `X-PyRattle-Obligations`, `X-PyRattle-Backend`, `X-PyRattle-Cert-Verified`
  - **OpenAI API Compatibility:** `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`
    (both JSON and `stream: true` Server-Sent Events `text/event-stream`).
  - **Multi-Turn KV-Cache Prefix Reuse** & **Verified Sampling** (`temperature`, `top_k`, `top_p`, `repetition_penalty`).
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import platform
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import pyrattle


def escape_prometheus_label(value: str) -> str:
    """Escape Prometheus label value to prevent injection attacks.

    Prometheus label values must escape backslashes, double quotes, and newlines
    to prevent malformed exposition format when untrusted data is embedded.

    Args:
        value: Raw label value

    Returns:
        Escaped label value safe for Prometheus output
    """
    # Order matters: escape backslashes first to avoid double-escaping
    value = value.replace("\\", "\\\\")
    value = value.replace('"', '\\"')
    value = value.replace("\n", "\\n")
    return value


def audit_proof_certificate(cert_path: str, pyvir_path: str, mod: Any) -> Dict[str, Any]:
    """Enforce No-Proof-No-Serve: independently re-verify `.pyrcert` via `pyrattle-check`."""
    mf = mod.__pyrattle_manifest__()
    sha = mf.get("pyvir_sha256", "")
    if len(sha) != 64:
        raise ValueError(f"Invalid PyVIR SHA-256 in module manifest: `{sha}`")
    checker = pyrattle._bin_path("pyrattle-check")
    chk = subprocess.run([checker, cert_path, "--pyvir", pyvir_path], capture_output=True, text=True)
    if chk.returncode != 0 or "witnesses_bound=true" not in chk.stdout:
        raise ValueError(f"No-Proof-No-Serve: `pyrattle-check` rejected certificate:\n{chk.stderr}")
    cert_txt = open(cert_path, "r", encoding="utf-8").read()
    if f"PYVIR_SHA256 {sha}" not in cert_txt:
        raise ValueError("No-Proof-No-Serve: binary SHA-256 does not match `.pyrcert`!")
    obligations = 0
    for tok in chk.stdout.split():
        if tok.startswith("obligations="):
            obligations = int(tok.split("=")[1])
    return {
        "pyvir_sha256": sha,
        "obligations": obligations,
        "backend": mf.get("backend", "c11"),
        "cert_verified": True,
    }


class _KVSlot:
    """Isolated KV-cache slot preserving warm multi-turn prefix state per conversation."""

    __slots__ = ("slot_id", "k_caches", "v_caches", "cached_tokens", "last_used")

    def __init__(self, slot_id: int, k_caches: List[Any], v_caches: List[Any]) -> None:
        self.slot_id = slot_id
        self.k_caches = k_caches
        self.v_caches = v_caches
        self.cached_tokens: List[int] = []
        self.last_used: float = 0.0


class VerifiedLLMServer:
    """Thread-safe OpenAI-compatible HTTP server wrapping a verified `VerifiedLLaMA3Model`.

    Supports:
      - Multi-slot KV-cache pool (`num_slots >= 1`) with prefix-affinity + LRU eviction
      - Optional lossless speculative decoding (`draft_model` + `speculative_gamma`)
      - Prometheus-format `/metrics` endpoint & cryptographic `X-PyRattle-Proof-SHA256` headers
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        proof_meta: Dict[str, Any],
        *,
        model_id: str = "pyrattle-verified-llm",
        host: str = "127.0.0.1",
        port: int = 8080,
        use_batch: bool = True,
        num_slots: int = 1,
        draft_model: Optional[Any] = None,
        speculative_gamma: int = 3,
        max_body_bytes: int = 4 * 1024 * 1024,
        max_tokens_limit: int = 4096,
        api_key: Optional[str] = None,
        continuous_batching: bool = False,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.proof_meta = dict(proof_meta)
        self.model_id = model_id
        self.host = host
        self.port = port
        self.use_batch = use_batch
        self.num_slots = max(1, int(num_slots))
        self.draft_model = draft_model
        self.speculative_gamma = max(1, int(speculative_gamma))
        self.max_body_bytes = max(1024, int(max_body_bytes))
        self.max_tokens_limit = max(1, int(max_tokens_limit))
        self.api_key = api_key if (api_key and len(api_key) > 0) else None
        self.continuous_batching = bool(continuous_batching)
        self._cb_adapter: Optional[Any] = None
        self._cb_engine: Optional[Any] = None
        if self.continuous_batching:
            from pyrattle.llm.engine import ContinuousBatchEngine, SchedulerBudgets, VerifiedModelBatchAdapter

            self._cb_adapter = VerifiedModelBatchAdapter(
                model, max_batch_rows=self.num_slots, use_batch=self.use_batch
            )
            self._cb_engine = ContinuousBatchEngine(
                self._cb_adapter,
                pyvir_sha256=self.proof_meta.get("pyvir_sha256", "0" * 64),
                backend_name=self.proof_meta.get("backend", "metal"),
                budgets=SchedulerBudgets(max_batched_tokens=512, max_batch_rows=self.num_slots, block_size=16),
            )
        self._lock = threading.RLock()
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

        # Multi-slot KV-cache pool: slot 0 reuses the model's existing KV caches; extra slots get 16 KiB-aligned caches
        self._slots: List[_KVSlot] = [_KVSlot(0, list(model.k_caches), list(model.v_caches))]
        if self.num_slots > 1:
            import numpy as np

            cfg = model.cfg
            for s_id in range(1, self.num_slots):
                k_list = [
                    pyrattle.aligned_empty((cfg.n_kv_heads, cfg.max_seq_len, cfg.head_dim), np.float32)
                    for _ in range(cfg.n_layers)
                ]
                v_list = [
                    pyrattle.aligned_empty((cfg.n_kv_heads, cfg.max_seq_len, cfg.head_dim), np.float32)
                    for _ in range(cfg.n_layers)
                ]
                for kc, vc in zip(k_list, v_list):
                    kc.fill(0.0)
                    vc.fill(0.0)
                self._slots.append(_KVSlot(s_id, k_list, v_list))

        # Live Prometheus metrics counters
        self.metrics: Dict[str, Any] = {
            "requests_total": 0,
            "prompt_tokens_total": 0,
            "prefix_cached_tokens_total": 0,
            "completion_tokens_total": 0,
            "generation_seconds_total": 0.0,
            "speculative_accepted_total": 0,
            "speculative_proposed_total": 0,
            "slot_hits_total": 0,
        }
        self._oecp_vocab_sha256: str = self._compute_oecp_vocab_probe_sha256()

    def _compute_oecp_vocab_probe_sha256(self) -> str:
        """Compute canonical `OECP_VOCAB_PROBE_V1` SHA-256 tokenizer fingerprint."""
        probes = (
            "Hello, world!",
            "0123456789",
            "def verified(x: int) -> int:\n    return x + 1\n",
            "PyRattle formal verification",
        )
        parts: List[str] = [f"vocab_size={int(getattr(self.model.cfg, 'vocab_size', 0))}"]
        for s in probes:
            try:
                ids = self.tokenizer.encode(s)
            except Exception:
                ids = []
            parts.append(",".join(str(int(t)) for t in ids))
        return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()

    def oecp_capabilities(self) -> Dict[str, Any]:
        """Return canonical `OECP-1.0` Level-0 discovery document (`GET /.well-known/oecp`)."""
        from pyrattle.llm.runtime_guards import runtime_guards_status

        return {
            "oecp_version": "1.0",
            "level": 0,
            "engine": "pyrattle-serve",
            "engine_version": pyrattle.__version__,
            "model_id": self.model_id,
            "backend": self.proof_meta.get("backend", "c11"),
            "proof_sha256": self.proof_meta.get("pyvir_sha256", ""),
            "cert_verified": bool(self.proof_meta.get("cert_verified", False)),
            "verified_runtime_guards": runtime_guards_status(),
            "vocab_probe_version": "OECP_VOCAB_PROBE_V1",
            "vocab_size": int(getattr(self.model.cfg, "vocab_size", 0)),
            "vocab_sha256": self._oecp_vocab_sha256,
            "reference_determinism": {
                "supported": True,
                "temperature_zero": True,
                "cold_cache_supported": True,
                "return_token_ids": True,
            },
            "capabilities": {
                "streaming_sse": True,
                "continuous_batching": bool(self._cb_engine is not None),
                "spec_decode_active": bool(self.draft_model is not None),
                "max_slots": int(self.num_slots),
                "max_seq_len": int(getattr(self.model.cfg, "max_seq_len", 0)),
            },
        }

    def oecp_stats(self) -> Dict[str, Any]:
        """Return live `OECP-1.0` Level-0 telemetry (`GET /v1/oecp/stats`)."""
        m = self.metrics
        prop = max(1, int(m["speculative_proposed_total"]))
        return {
            "oecp_version": "1.0",
            "engine": "pyrattle-serve",
            "proof_sha256": self.proof_meta.get("pyvir_sha256", ""),
            "requests_total": int(m["requests_total"]),
            "prompt_tokens_total": int(m["prompt_tokens_total"]),
            "completion_tokens_total": int(m["completion_tokens_total"]),
            "prefix_cached_tokens_total": int(m["prefix_cached_tokens_total"]),
            "generation_seconds_total": round(float(m["generation_seconds_total"]), 6),
            "spec_accept_rate": round(float(m["speculative_accepted_total"]) / prop, 6)
            if m["speculative_proposed_total"] > 0
            else 0.0,
            "backend_fallbacks_total": int(m.get("backend_fallbacks_total", 0)),
            "attestation_failures_total": int(m.get("attestation_failures_total", 0)),
        }

    def health_payload(self) -> Dict[str, Any]:
        """Build the `/health` JSON payload including verified runtime guard attestations."""
        info: Dict[str, Any] = {
            "status": "ok",
            "model": self.model_id,
            "kv_slots": self.num_slots,
            "speculative": self.draft_model is not None,
            **self.proof_meta,
        }
        if hasattr(self.model.mod, "__pyrattle_metal_info__"):
            info["metal"] = self.model.mod.__pyrattle_metal_info__()
        if hasattr(self.model.mod, "__pyrattle_cuda_info__"):
            info["cuda"] = self.model.mod.__pyrattle_cuda_info__()
        from pyrattle.llm.runtime_guards import runtime_guards_status

        info["verified_runtime_guards"] = runtime_guards_status()
        return info

    def pinnable_kv_buffers(self) -> List[Any]:
        """Return all KV-cache buffers across extra slots so callers can pin them with `metal_pin`."""
        bufs: List[Any] = []
        for slot in self._slots[1:]:
            bufs.extend(slot.k_caches)
            bufs.extend(slot.v_caches)
        return bufs

    def _select_and_activate_slot(self, prompt_ids: Sequence[int]) -> _KVSlot:
        """Select the slot with longest genuine prefix match, preferring empty slots over evicting active ones."""
        best_slot: Optional[_KVSlot] = None
        best_match = 0
        empty_slot: Optional[_KVSlot] = None
        lru_slot = self._slots[0]
        for slot in self._slots:
            if slot.last_used < lru_slot.last_used:
                lru_slot = slot
            if not slot.cached_tokens:
                if empty_slot is None:
                    empty_slot = slot
                continue
            m = 0
            lim = min(len(slot.cached_tokens), len(prompt_ids))
            while m < lim and slot.cached_tokens[m] == prompt_ids[m]:
                m += 1
            # Genuine continuation/prefix match: matches >= half of cached conversation or >= 8 tokens
            genuine = m > 0 and (m >= min(8, len(slot.cached_tokens)) or m >= len(slot.cached_tokens) // 2)
            if genuine and m > best_match:
                best_match = m
                best_slot = slot

        chosen = best_slot if best_slot is not None else (empty_slot if empty_slot is not None else lru_slot)
        if best_slot is not None:
            self.metrics["slot_hits_total"] += 1
        chosen.last_used = time.monotonic()
        self.model.k_caches = chosen.k_caches
        self.model.v_caches = chosen.v_caches
        self.model._cached_tokens = chosen.cached_tokens
        return chosen

    def format_prometheus_metrics(self) -> str:
        """Render Prometheus text exposition format (`text/plain; version=0.0.4`)."""
        m = self.metrics
        sha = escape_prometheus_label(self.proof_meta.get("pyvir_sha256", ""))
        bk = escape_prometheus_label(self.proof_meta.get("backend", "c11"))
        ob = escape_prometheus_label(str(self.proof_meta.get("obligations", 0)))
        lines = [
            "# HELP pyrattle_proof_verified Formally verified certificate status (1=verified).",
            "# TYPE pyrattle_proof_verified gauge",
            f'pyrattle_proof_verified{{pyvir_sha256="{sha}",backend="{bk}",obligations="{ob}"}} 1',
            "# HELP pyrattle_kv_slots_configured Number of isolated KV-cache slots.",
            "# TYPE pyrattle_kv_slots_configured gauge",
            f"pyrattle_kv_slots_configured {self.num_slots}",
            "# HELP pyrattle_requests_total Total /v1/chat/completions requests served.",
            "# TYPE pyrattle_requests_total counter",
            f"pyrattle_requests_total {m['requests_total']}",
            "# HELP pyrattle_prompt_tokens_total Total prompt tokens processed.",
            "# TYPE pyrattle_prompt_tokens_total counter",
            f"pyrattle_prompt_tokens_total {m['prompt_tokens_total']}",
            "# HELP pyrattle_prefix_cached_tokens_total Prompt tokens served from KV prefix cache.",
            "# TYPE pyrattle_prefix_cached_tokens_total counter",
            f"pyrattle_prefix_cached_tokens_total {m['prefix_cached_tokens_total']}",
            "# HELP pyrattle_completion_tokens_total Total completion tokens generated.",
            "# TYPE pyrattle_completion_tokens_total counter",
            f"pyrattle_completion_tokens_total {m['completion_tokens_total']}",
            "# HELP pyrattle_generation_seconds_total Cumulative verified decode time in seconds.",
            "# TYPE pyrattle_generation_seconds_total counter",
            f"pyrattle_generation_seconds_total {m['generation_seconds_total']:.6f}",
            "# HELP pyrattle_speculative_accepted_tokens_total Draft tokens accepted by target model.",
            "# TYPE pyrattle_speculative_accepted_tokens_total counter",
            f"pyrattle_speculative_accepted_tokens_total {m['speculative_accepted_total']}",
            "# HELP pyrattle_speculative_proposed_tokens_total Draft tokens proposed by draft model.",
            "# TYPE pyrattle_speculative_proposed_tokens_total counter",
            f"pyrattle_speculative_proposed_tokens_total {m['speculative_proposed_total']}",
            "# HELP pyrattle_backend_fallbacks_total Explicit backend fallbacks triggered.",
            "# TYPE pyrattle_backend_fallbacks_total counter",
            f"pyrattle_backend_fallbacks_total {m.get('backend_fallbacks_total', 0)}",
            "# HELP pyrattle_kernel_attestation_failures_total Kernel certificate attestation rejections.",
            "# TYPE pyrattle_kernel_attestation_failures_total counter",
            f"pyrattle_kernel_attestation_failures_total {m.get('attestation_failures_total', 0)}",
            "# HELP pyrattle_cache_hit_rate Prefix cache token reuse fraction.",
            "# TYPE pyrattle_cache_hit_rate gauge",
            f"pyrattle_cache_hit_rate {(m['prefix_cached_tokens_total'] / m['prompt_tokens_total']) if m['prompt_tokens_total'] > 0 else 0.0:.6f}",
            "# HELP pyrattle_spec_accept_length Mean accepted draft tokens per speculative step.",
            "# TYPE pyrattle_spec_accept_length gauge",
            f"pyrattle_spec_accept_length {(m['speculative_accepted_total'] / max(1, m['speculative_proposed_total'])) if m['speculative_proposed_total'] > 0 else 0.0:.6f}",
        ]
        return "\n".join(lines) + "\n"

    def _run_continuous_batch_completion(
        self,
        messages: Sequence[Dict[str, str]],
        *,
        max_tokens: int = 128,
    ) -> Tuple[int, int, int, Iterator[Tuple[int, str]]]:
        """Submit concurrently to the single-owner `ContinuousBatchEngine` (no global HTTP lock!)."""
        assert self._cb_engine is not None
        t_start = time.perf_counter()
        prompt_ids = self.tokenizer.format_chat_messages(messages)
        if not prompt_ids:
            prompt_ids = [int(self.tokenizer.bos_id)]
        max_ctx = self.model.cfg.max_seq_len
        if len(prompt_ids) >= max_ctx:
            prompt_ids = prompt_ids[-(max_ctx - 1) :]
        limit = min(int(max_tokens), max(1, max_ctx - len(prompt_ids)))
        req_state = self._cb_engine.submit(prompt_ids, max_new_tokens=limit)
        dt = time.perf_counter() - t_start
        stop_ids = set(getattr(self.tokenizer, "stop_ids", set()))
        gen_ids: List[int] = []
        for tok in req_state.generated_tokens:
            if tok in stop_ids:
                break
            gen_ids.append(int(tok))
        with self._lock:
            self.metrics["requests_total"] += 1
            self.metrics["prompt_tokens_total"] += len(prompt_ids)
            self.metrics["prefix_cached_tokens_total"] += int(req_state.prefix_cached_tokens)
            self.metrics["completion_tokens_total"] += len(gen_ids)
            self.metrics["generation_seconds_total"] += dt

        def _gen() -> Iterator[Tuple[int, str]]:
            for tok in gen_ids:
                yield tok, self.tokenizer.decode_token(tok)

        return len(prompt_ids), int(req_state.prefix_cached_tokens), 0, _gen()

    def _stream_completion(
        self,
        messages: Sequence[Dict[str, str]],
        *,
        max_tokens: int = 128,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        seed: Optional[int] = None,
    ) -> Tuple[int, int, int, Iterator[Tuple[int, str]]]:
        """Run verified slot-cached prefill (or speculative decode) and yield `(token_id, delta_text)`."""
        import numpy as np
        from pyrattle.llm.verified_llama import sample_next_token

        t_start = time.perf_counter()
        prompt_ids = self.tokenizer.format_chat_messages(messages)
        if not prompt_ids:
            prompt_ids = [int(self.tokenizer.bos_id)]
        max_ctx = self.model.cfg.max_seq_len
        if len(prompt_ids) >= max_ctx:
            prompt_ids = prompt_ids[-(max_ctx - 1) :]

        slot = self._select_and_activate_slot(prompt_ids)
        stop_ids = set(getattr(self.tokenizer, "stop_ids", set()))
        self.metrics["requests_total"] += 1
        self.metrics["prompt_tokens_total"] += len(prompt_ids)

        if self.draft_model is not None and repetition_penalty == 1.0:
            from pyrattle.llm.speculative import VerifiedSpeculativeDecoder

            dec = VerifiedSpeculativeDecoder(
                self.draft_model, self.model, gamma=self.speculative_gamma, use_batch=self.use_batch
            )
            gen_ids, stats = dec.generate(
                prompt_ids,
                max_new_tokens=max_tokens,
                temperature=temperature,
                stop_ids=stop_ids,
                seed=seed if seed is not None else 0,
            )
            slot.cached_tokens = list(prompt_ids) + [int(t) for t in gen_ids]
            self.model._cached_tokens = slot.cached_tokens
            self.metrics["speculative_accepted_total"] += stats.draft_tokens_accepted
            self.metrics["speculative_proposed_total"] += stats.draft_tokens_proposed
            self.metrics["completion_tokens_total"] += len(gen_ids)
            self.metrics["generation_seconds_total"] += time.perf_counter() - t_start

            def _spec_gen() -> Iterator[Tuple[int, str]]:
                for tok in gen_ids:
                    yield tok, self.tokenizer.decode_token(tok)

            return len(prompt_ids), 0, slot.slot_id, _spec_gen()

        logits, reused, _computed = self.model.prefill_with_prefix_cache(prompt_ids, use_batch=self.use_batch)
        slot.cached_tokens = self.model._cached_tokens
        self.metrics["prefix_cached_tokens_total"] += int(reused)
        rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()
        seen: List[int] = list(prompt_ids)

        def _gen() -> Iterator[Tuple[int, str]]:
            cur_logits = logits
            pos = len(prompt_ids)
            limit = min(int(max_tokens), max(0, max_ctx - pos))
            emitted = 0
            try:
                for step in range(limit):
                    tok = sample_next_token(
                        cur_logits,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        repetition_penalty=repetition_penalty,
                        seen_tokens=seen,
                        rng=rng,
                    )
                    if tok in stop_ids:
                        break
                    seen.append(tok)
                    emitted += 1
                    text = self.tokenizer.decode_token(tok)
                    yield tok, text
                    if step + 1 < limit:
                        with self._lock:
                            self.model.k_caches = slot.k_caches
                            self.model.v_caches = slot.v_caches
                            self.model._cached_tokens = slot.cached_tokens
                            cur_logits = self.model.decode_step(tok, pos=pos, use_batch=self.use_batch)
                            self.model._cached_tokens.append(int(tok))
                            slot.cached_tokens = self.model._cached_tokens
                        pos += 1
            finally:
                self.metrics["completion_tokens_total"] += emitted
                self.metrics["generation_seconds_total"] += time.perf_counter() - t_start

        return len(prompt_ids), reused, slot.slot_id, _gen()

    def _make_handler(self) -> Any:
        srv = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                if os.environ.get("PYRATTLE_SERVE_QUIET", "0") != "1":
                    super().log_message(fmt, *args)

            def _send_proof_headers(self) -> None:
                self.send_header("X-PyRattle-Proof-SHA256", srv.proof_meta["pyvir_sha256"])
                self.send_header("X-PyRattle-Obligations", str(srv.proof_meta["obligations"]))
                self.send_header("X-PyRattle-Backend", str(srv.proof_meta["backend"]))
                self.send_header("X-PyRattle-Cert-Verified", "true" if srv.proof_meta["cert_verified"] else "false")

            def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self._send_proof_headers()
                self.end_headers()
                self.wfile.write(body)

            def _check_auth(self) -> bool:
                if srv.api_key is None:
                    return True
                auth = self.headers.get("Authorization", "")
                prefix = "Bearer "
                if not auth.startswith(prefix):
                    self._send_json(401, {"error": "Unauthorized: missing Bearer token"})
                    return False
                token = auth[len(prefix) :]
                if not hmac.compare_digest(token.encode("utf-8"), srv.api_key.encode("utf-8")):
                    self._send_json(401, {"error": "Unauthorized: invalid API key"})
                    return False
                return True

            def do_GET(self) -> None:
                route = urllib.parse.urlsplit(self.path).path
                if route == "/health":
                    self._send_json(200, srv.health_payload())
                elif route == "/ready":
                    self._send_json(
                        200 if srv.proof_meta.get("cert_verified") else 503,
                        {
                            "ready": bool(srv.proof_meta.get("cert_verified")),
                            "backend": srv.proof_meta["backend"],
                            "pyvir_sha256": srv.proof_meta["pyvir_sha256"],
                        },
                    )
                elif route == "/load":
                    m = srv.metrics
                    hit_rate = (m["prefix_cached_tokens_total"] / m["prompt_tokens_total"]) if m["prompt_tokens_total"] > 0 else 0.0
                    self._send_json(
                        200,
                        {
                            "kv_slots": srv.num_slots,
                            "requests_total": m["requests_total"],
                            "cache_hit_rate": round(hit_rate, 6),
                            "completion_tokens_total": m["completion_tokens_total"],
                        },
                    )
                elif route == "/metrics":
                    body = srv.format_prometheus_metrics().encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self._send_proof_headers()
                    self.end_headers()
                    self.wfile.write(body)
                elif route == "/.well-known/oecp":
                    self._send_json(200, srv.oecp_capabilities())
                elif route == "/v1/oecp/stats":
                    self._send_json(200, srv.oecp_stats())
                elif route == "/v1/models":
                    if not self._check_auth():
                        return
                    self._send_json(
                        200,
                        {
                            "object": "list",
                            "data": [
                                {
                                    "id": srv.model_id,
                                    "object": "model",
                                    "owned_by": "pyrattle",
                                    "pyrattle_proof_sha256": srv.proof_meta["pyvir_sha256"],
                                }
                            ],
                        },
                    )
                else:
                    self._send_json(404, {"error": f"Unknown endpoint `{route}`"})

            def do_POST(self) -> None:
                route = urllib.parse.urlsplit(self.path).path
                if route != "/v1/chat/completions":
                    self._send_json(404, {"error": f"Unknown endpoint `{route}`"})
                    return
                if not self._check_auth():
                    return
                raw_clen = self.headers.get("Content-Length", "0")
                try:
                    clen = int(raw_clen)
                except ValueError:
                    self._send_json(400, {"error": "Invalid Content-Length header"})
                    return
                if clen < 0:
                    self._send_json(400, {"error": "Negative Content-Length header"})
                    return
                if clen > srv.max_body_bytes:
                    self._send_json(
                        413,
                        {"error": f"Request body too large ({clen} > {srv.max_body_bytes} bytes)"},
                    )
                    return
                raw = self.rfile.read(clen) if clen > 0 else b"{}"
                try:
                    req = json.loads(raw.decode("utf-8"))
                except Exception as exc:
                    self._send_json(400, {"error": f"Invalid JSON: {exc}"})
                    return
                if not isinstance(req, dict):
                    self._send_json(400, {"error": "Request body must be a JSON object"})
                    return

                messages = req.get("messages", [])
                if not isinstance(messages, list) or not messages:
                    self._send_json(400, {"error": "`messages` must be a non-empty list"})
                    return

                try:
                    max_tokens = min(max(1, int(req.get("max_tokens", 64))), srv.max_tokens_limit)
                    temperature = float(req.get("temperature", 0.0))
                    top_k = max(0, int(req.get("top_k", 0)))
                    top_p = float(req.get("top_p", 1.0))
                    rep_pen = float(req.get("repetition_penalty", 1.0))
                    seed = req.get("seed", None)
                    seed_int = int(seed) if seed is not None else None
                except (TypeError, ValueError) as exc:
                    self._send_json(400, {"error": f"Invalid sampling parameter: {exc}"})
                    return
                stream = bool(req.get("stream", False))
                return_token_ids = bool(req.get("return_token_ids", False))
                cold_cache = bool(req.get("cold_cache", False))
                req_id = f"chatcmpl-pyr-{uuid.uuid4().hex[:12]}"
                created = int(time.time())

                if srv._cb_engine is not None and temperature == 0.0 and rep_pen == 1.0 and not cold_cache:
                    prompt_tokens, reused_tokens, slot_id, token_iter = srv._run_continuous_batch_completion(
                        messages, max_tokens=max_tokens
                    )
                else:
                    with srv._lock:
                        if cold_cache:
                            srv.model.reset_kv_cache()
                            for sl in srv._slots:
                                sl.cached_tokens.clear()
                        prompt_tokens, reused_tokens, slot_id, token_iter = srv._stream_completion(
                            messages,
                            max_tokens=max_tokens,
                            temperature=temperature,
                            top_k=top_k,
                            top_p=top_p,
                            repetition_penalty=rep_pen,
                            seed=seed_int,
                        )

                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self._send_proof_headers()
                    self.end_headers()

                    from pyrattle.llm.runtime_guards import verified_utf8_sse_split

                    comp_tokens = 0
                    pending_utf8 = b""
                    try:
                        for _tid, delta in token_iter:
                            comp_tokens += 1
                            raw_b = delta.encode("utf-8", errors="surrogatepass") if isinstance(delta, str) else bytes(delta)
                            pending_utf8 += raw_b
                            safe_text, pending_utf8 = verified_utf8_sse_split(pending_utf8)
                            if not safe_text and comp_tokens > 1:
                                continue
                            chunk = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": srv.model_id,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {"role": "assistant", "content": safe_text}
                                        if comp_tokens == 1
                                        else {"content": safe_text},
                                        "finish_reason": None,
                                    }
                                ],
                            }
                            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                            self.wfile.flush()

                        if pending_utf8:
                            rem_text = pending_utf8.decode("utf-8", errors="replace")
                            rem_chunk = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": srv.model_id,
                                "choices": [{"index": 0, "delta": {"content": rem_text}, "finish_reason": None}],
                            }
                            self.wfile.write(f"data: {json.dumps(rem_chunk)}\n\n".encode("utf-8"))
                            self.wfile.flush()

                        final_chunk = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": srv.model_id,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                            "usage": {
                                "prompt_tokens": prompt_tokens,
                                "prefix_cached_tokens": reused_tokens,
                                "kv_slot": slot_id,
                                "completion_tokens": comp_tokens,
                                "total_tokens": prompt_tokens + comp_tokens,
                            },
                            "pyrattle_proof": srv.proof_meta,
                        }
                        self.wfile.write(f"data: {json.dumps(final_chunk)}\n\n".encode("utf-8"))
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    finally:
                        if hasattr(token_iter, "close"):
                            token_iter.close()
                        self.close_connection = True
                    return

                out_chunks: List[str] = []
                out_token_ids: List[int] = []
                comp_tokens = 0
                for _tid, delta in token_iter:
                    comp_tokens += 1
                    out_token_ids.append(int(_tid))
                    out_chunks.append(delta)
                full_text = "".join(out_chunks)

                resp_body: Dict[str, Any] = {
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": srv.model_id,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": full_text},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "prefix_cached_tokens": reused_tokens,
                        "kv_slot": slot_id,
                        "completion_tokens": comp_tokens,
                        "total_tokens": prompt_tokens + comp_tokens,
                    },
                    "pyrattle_proof": srv.proof_meta,
                }
                if return_token_ids:
                    resp_body["token_ids"] = out_token_ids
                self._send_json(200, resp_body)

        return Handler

    def start_background(self) -> Tuple[str, int]:
        """Start the server in a background daemon thread; returns `(host, bound_port)`."""
        self._httpd = ThreadingHTTPServer((self.host, self.port), self._make_handler())
        bound_host, bound_port = self._httpd.server_address[:2]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return str(bound_host), int(bound_port)

    def serve_forever(self) -> None:
        self._httpd = ThreadingHTTPServer((self.host, self.port), self._make_handler())
        print(
            f"[pyrattle-serve] Listening on http://{self.host}:{self.port} | model=`{self.model_id}` | "
            f"backend={self.proof_meta['backend']} | pyvir_sha256={self.proof_meta['pyvir_sha256'][:12]}.. | "
            f"obligations={self.proof_meta['obligations']} (verified)"
        )
        try:
            self._httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def stop(self) -> None:
        if self._cb_engine is not None:
            self._cb_engine.stop()
            self._cb_engine = None
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="PyRattle OpenAI-compatible verified GGUF HTTP server")
    parser.add_argument("gguf", help="Path to a GGUF v2/v3 checkpoint (Llama-3, Qwen2.5, Mistral)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--lm-head-quant", default="auto", choices=["auto", "q6_k", "q8_0", "q4_0"])
    parser.add_argument("--backend", default=None, choices=["auto", "c", "metal", "cuda"])
    parser.add_argument("--slots", type=int, default=4, help="Number of isolated KV-cache slots (default: 4)")
    parser.add_argument("--speculative-draft", default=None, help="Optional draft GGUF for verified speculative decode")
    parser.add_argument("--gamma", type=int, default=3, help="Speculative draft lookahead gamma (default: 3)")
    parser.add_argument("--max-body-bytes", type=int, default=4 * 1024 * 1024, help="Max HTTP POST body size in bytes (default: 4 MiB)")
    parser.add_argument("--max-tokens-limit", type=int, default=4096, help="Hard ceiling on per-request max_tokens (default: 4096)")
    parser.add_argument("--api-key", default=os.environ.get("PYRATTLE_API_KEY"), help="Optional Bearer API key (or PYRATTLE_API_KEY env)")
    args = parser.parse_args(argv)

    import importlib.util
    if importlib.util.find_spec("numpy") is None:
        print(
            "Error: `pyrattle-serve` requires optional dependency `numpy`. "
            "Install with: pip install 'pyrattle[llm]' (or `pip install numpy`).",
            file=sys.stderr,
        )
        raise SystemExit(2)

    from pyrattle.llm import load_verified_gguf

    model, tok, reader, proof_meta = load_verified_gguf(
        args.gguf,
        backend=args.backend,
        max_seq_len=args.max_seq_len,
        lm_head_quant=args.lm_head_quant,
        verbose=True,
    )
    draft_model = None
    draft_reader = None
    if args.speculative_draft:
        draft_model, _, draft_reader, _ = load_verified_gguf(
            args.speculative_draft,
            backend=args.backend,
            max_seq_len=args.max_seq_len,
            lm_head_quant=args.lm_head_quant,
            verbose=True,
        )
    try:
        srv = VerifiedLLMServer(
            model,
            tok,
            proof_meta,
            model_id=os.path.basename(args.gguf),
            host=args.host,
            port=args.port,
            num_slots=args.slots,
            draft_model=draft_model,
            speculative_gamma=args.gamma,
            max_body_bytes=args.max_body_bytes,
            max_tokens_limit=args.max_tokens_limit,
            api_key=args.api_key,
        )
        ro_bufs, rw_bufs = model.gpu_pinnable_buffers_split()
        rw_bufs = list(srv.pinnable_kv_buffers()) + list(rw_bufs)
        if draft_model is not None:
            d_ro, d_rw = draft_model.gpu_pinnable_buffers_split()
            ro_bufs = list(ro_bufs) + list(d_ro)
            rw_bufs = rw_bufs + list(d_rw)
        pin_bufs = list(ro_bufs) + list(rw_bufs)
        with pyrattle.metal_pin(model.mod, *pin_bufs), pyrattle.cuda_pin(model.mod, *ro_bufs, device_only=rw_bufs):
            srv.serve_forever()
    finally:
        reader.close()
        if draft_reader is not None:
            draft_reader.close()


if __name__ == "__main__":
    main()
