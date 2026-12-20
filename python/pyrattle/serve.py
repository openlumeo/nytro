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
import json
import os
import platform
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import pyrattle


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


class VerifiedLLMServer:
    """Thread-safe OpenAI-compatible HTTP server wrapping a verified `VerifiedLLaMA3Model`."""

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
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.proof_meta = dict(proof_meta)
        self.model_id = model_id
        self.host = host
        self.port = port
        self.use_batch = use_batch
        self._lock = threading.Lock()
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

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
    ) -> Tuple[int, int, Iterator[Tuple[int, str]]]:
        """Run verified prefix-cached prefill and yield `(token_id, delta_text)` pairs."""
        import numpy as np
        from pyrattle.llm.verified_llama import sample_next_token

        prompt_ids = self.tokenizer.format_chat_messages(messages)
        if not prompt_ids:
            prompt_ids = [int(self.tokenizer.bos_id)]
        max_ctx = self.model.cfg.max_seq_len
        if len(prompt_ids) >= max_ctx:
            prompt_ids = prompt_ids[-(max_ctx - 1) :]

        logits, reused, _computed = self.model.prefill_with_prefix_cache(prompt_ids, use_batch=self.use_batch)
        rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()
        seen: List[int] = list(prompt_ids)
        stop_ids = set(getattr(self.tokenizer, "stop_ids", set()))

        def _gen() -> Iterator[Tuple[int, str]]:
            cur_logits = logits
            pos = len(prompt_ids)
            limit = min(int(max_tokens), max(0, max_ctx - pos))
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
                text = self.tokenizer.decode_token(tok)
                yield tok, text
                if step + 1 < limit:
                    cur_logits = self.model.decode_step(tok, pos=pos, use_batch=self.use_batch)
                    self.model._cached_tokens.append(int(tok))
                    pos += 1

        return len(prompt_ids), reused, _gen()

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

            def do_GET(self) -> None:
                if self.path == "/health":
                    info: Dict[str, Any] = {
                        "status": "ok",
                        "model": srv.model_id,
                        **srv.proof_meta,
                    }
                    if hasattr(srv.model.mod, "__pyrattle_metal_info__"):
                        info["metal"] = srv.model.mod.__pyrattle_metal_info__()
                    self._send_json(200, info)
                elif self.path == "/v1/models":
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
                    self._send_json(404, {"error": f"Unknown endpoint `{self.path}`"})

            def do_POST(self) -> None:
                if self.path != "/v1/chat/completions":
                    self._send_json(404, {"error": f"Unknown endpoint `{self.path}`"})
                    return
                clen = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(clen) if clen > 0 else b"{}"
                try:
                    req = json.loads(raw.decode("utf-8"))
                except Exception as exc:
                    self._send_json(400, {"error": f"Invalid JSON: {exc}"})
                    return

                messages = req.get("messages", [])
                if not isinstance(messages, list) or not messages:
                    self._send_json(400, {"error": "`messages` must be a non-empty list"})
                    return

                max_tokens = int(req.get("max_tokens", 64))
                temperature = float(req.get("temperature", 0.0))
                top_k = int(req.get("top_k", 0))
                top_p = float(req.get("top_p", 1.0))
                rep_pen = float(req.get("repetition_penalty", 1.0))
                seed = req.get("seed", None)
                stream = bool(req.get("stream", False))
                req_id = f"chatcmpl-pyr-{uuid.uuid4().hex[:12]}"
                created = int(time.time())

                with srv._lock:
                    prompt_tokens, reused_tokens, token_iter = srv._stream_completion(
                        messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        repetition_penalty=rep_pen,
                        seed=int(seed) if seed is not None else None,
                    )

                    if stream:
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Connection", "close")
                        self._send_proof_headers()
                        self.end_headers()

                        comp_tokens = 0
                        for _tid, delta in token_iter:
                            comp_tokens += 1
                            chunk = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": srv.model_id,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {"role": "assistant", "content": delta}
                                        if comp_tokens == 1
                                        else {"content": delta},
                                        "finish_reason": None,
                                    }
                                ],
                            }
                            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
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
                                "completion_tokens": comp_tokens,
                                "total_tokens": prompt_tokens + comp_tokens,
                            },
                            "pyrattle_proof": srv.proof_meta,
                        }
                        self.wfile.write(f"data: {json.dumps(final_chunk)}\n\n".encode("utf-8"))
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                        self.close_connection = True
                        return

                    out_chunks: List[str] = []
                    comp_tokens = 0
                    for _tid, delta in token_iter:
                        comp_tokens += 1
                        out_chunks.append(delta)
                    full_text = "".join(out_chunks)

                self._send_json(
                    200,
                    {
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
                            "completion_tokens": comp_tokens,
                            "total_tokens": prompt_tokens + comp_tokens,
                        },
                        "pyrattle_proof": srv.proof_meta,
                    },
                )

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
    parser.add_argument("--backend", default=None, choices=["c", "metal"])
    args = parser.parse_args(argv)

    from pyrattle.llm import load_verified_gguf

    model, tok, reader, proof_meta = load_verified_gguf(
        args.gguf,
        backend=args.backend,
        max_seq_len=args.max_seq_len,
        lm_head_quant=args.lm_head_quant,
        verbose=True,
    )
    try:
        with model.pinned_gpu():
            srv = VerifiedLLMServer(
                model,
                tok,
                proof_meta,
                model_id=os.path.basename(args.gguf),
                host=args.host,
                port=args.port,
            )
            srv.serve_forever()
    finally:
        reader.close()


if __name__ == "__main__":
    main()
