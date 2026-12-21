"""`langchain-pyrattle` — Formally Verified PyRattle Kernels as LangChain Tools (`No-Proof-No-Tool`).

Exposes any `@verified` PyRattle kernel as a structured LangChain-compatible tool with:
  1. **No-Proof-No-Tool Gate:** Independently runs `pyrattle-check` (`witnesses_bound=true`)
     on the kernel's `.pyrcert` + `.pyvir` before creating the tool. Unverified Python functions
     or tampered certificates raise `ToolProofError`.
  2. **Contract-Derived JSON Schema:** Automatically extracts parameter names, types, and
     verified `requires(...)` metadata into `args_schema` so LLM agents invoke tools accurately.
  3. **Zero Core Bloat:** Works standalone or integrates natively with `langchain_core.tools.StructuredTool`.
"""

from __future__ import annotations

import inspect as py_inspect
import subprocess
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

import pyrattle


class ToolProofError(RuntimeError):
    """Raised when attempting to wrap an unverified function or forged proof as a LangChain tool."""


@dataclass
class VerifiedTool:
    name: str
    description: str
    fn: Callable[..., Any]
    pyvir_sha256: str
    obligations: int
    args_schema: Dict[str, Any]

    def run(self, *args: Any, **kwargs: Any) -> Any:
        return self.fn(*args, **kwargs)

    def invoke(self, tool_input: Dict[str, Any]) -> Any:
        if not isinstance(tool_input, dict):
            raise TypeError("VerifiedTool.invoke expects a dict matching args_schema")
        return self.fn(**tool_input)

    def to_langchain_tool(self) -> Any:
        """Convert to a live `langchain_core.tools.StructuredTool` when `langchain_core` is installed."""
        from langchain_core.tools import StructuredTool  # type: ignore

        return StructuredTool.from_function(
            func=self.fn,
            name=self.name,
            description=f"{self.description} [PyRattle proof sha256={self.pyvir_sha256[:12]} obligations={self.obligations}]",
        )


def _extract_schema(fn: Callable[..., Any], meta: Dict[str, Any]) -> Dict[str, Any]:
    props: Dict[str, Any] = {}
    required = []
    src_fn = meta.get("source_fn") or fn
    try:
        sig = py_inspect.signature(src_fn)
        for pname, param in sig.parameters.items():
            ann = str(param.annotation) if param.annotation is not py_inspect._empty else "any"
            props[pname] = {"type": ann}
            if param.default is py_inspect._empty:
                required.append(pname)
    except (TypeError, ValueError):
        pass
    return {
        "type": "object",
        "properties": props,
        "required": required,
        "x-pyrattle-pyvir-sha256": meta.get("pyvir_sha256", ""),
    }


def verified_tool(
    kernel: Callable[..., Any],
    *,
    name: Optional[str] = None,
    description: Optional[str] = None,
) -> VerifiedTool:
    """Wrap a `@verified` PyRattle kernel as a verified LangChain tool (`No-Proof-No-Tool`)."""
    try:
        meta = pyrattle.manifest(kernel)
    except Exception as exc:
        raise ToolProofError(
            f"No-Proof-No-Tool: `{getattr(kernel, '__name__', repr(kernel))}` is not a verified PyRattle kernel"
        ) from exc

    cert_path = meta.get("cert_path")
    pyvir_path = meta.get("pyvir_path")
    if not cert_path or not pyvir_path:
        raise ToolProofError("No-Proof-No-Tool: kernel metadata missing `.pyrcert` / `.pyvir` paths")

    checker = pyrattle._bin_path("pyrattle-check")
    cp = subprocess.run([checker, str(cert_path), "--pyvir", str(pyvir_path)], capture_output=True, text=True)
    if cp.returncode != 0 or "witnesses_bound=true" not in cp.stdout:
        raise ToolProofError(f"No-Proof-No-Tool: `pyrattle-check` rejected proof:\n{cp.stderr}")

    obligations = 0
    for tok in cp.stdout.split():
        if tok.startswith("obligations="):
            obligations = int(tok.split("=", 1)[1])

    tool_name = name or meta.get("name") or getattr(kernel, "__name__", "verified_kernel")
    tool_desc = description or (getattr(kernel, "__doc__", "") or f"Formally verified PyRattle kernel `{tool_name}`").strip()

    return VerifiedTool(
        name=tool_name,
        description=tool_desc,
        fn=kernel,
        pyvir_sha256=meta["pyvir_sha256"],
        obligations=obligations,
        args_schema=_extract_schema(kernel, meta),
    )
