"""Explicit Attested Kernel Selection Table — No Silent Fallback (`pyrattle.kernel_table`).

Replaces silent backend fallback with an explicit, auditable kernel registry:
  - Every `(op, backend)` entry carries its `pyvir_sha256`, `.pyrcert`/`.pyvir` paths,
    and is independently audited by `pyrattle-check` before becoming selectable (`No-Proof-No-Select`).
  - Selection logs exact rejection reasons for every skipped candidate.
  - Fallback across backends (e.g. `metal -> c11` or `cuda -> c11`) is **DISABLED by default**
    and occurs ONLY when `allow_fallback=True` is explicitly requested, incrementing
    `fallbacks_total` (`pyrattle_backend_fallbacks_total`) and exposing `selected_backend`
    (`X-PyRattle-Backend`).
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import pyrattle


@dataclass
class KernelEntry:
    op: str
    backend: str  # "metal" | "c11" | "rust" | "cuda"
    fn: Callable[..., Any]
    pyvir_sha256: str
    cert_path: str
    pyvir_path: str
    supported_dtypes: Tuple[str, ...] = ("f32", "f16", "i64", "u8")
    attested: bool = False
    checker_summary: str = ""


@dataclass
class SelectionResult:
    op: str
    requested_backend: str
    selected_backend: str
    entry: KernelEntry
    used_fallback: bool
    rejections: List[Tuple[str, str]] = field(default_factory=list)


class KernelTable:
    """Audited `(op, backend)` kernel dispatch registry with fail-closed selection."""

    def __init__(self, *, host_has_metal: Optional[bool] = None, host_has_cuda: bool = False) -> None:
        self._entries: Dict[Tuple[str, str], KernelEntry] = {}
        self.host_has_metal = host_has_metal if host_has_metal is not None else self._detect_metal()
        self.host_has_cuda = host_has_cuda
        self.fallbacks_total: int = 0
        self.attestation_failures_total: int = 0

    @staticmethod
    def _detect_metal() -> bool:
        import platform
        import sys

        return sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64")

    def register(
        self,
        op: str,
        backend: str,
        fn: Callable[..., Any],
        *,
        pyvir_sha256: str,
        cert_path: str,
        pyvir_path: str,
        supported_dtypes: Sequence[str] = ("f32", "f16", "i64", "u8"),
    ) -> KernelEntry:
        """Independently audit `(cert_path, pyvir_path)` via `pyrattle-check` before registering."""
        checker = pyrattle._bin_path("pyrattle-check")
        chk = subprocess.run(
            [checker, cert_path, "--pyvir", pyvir_path],
            capture_output=True,
            text=True,
        )
        if chk.returncode != 0 or "witnesses_bound=true" not in chk.stdout:
            self.attestation_failures_total += 1
            raise pyrattle.VerificationError(
                f"No-Proof-No-Select: `pyrattle-check` rejected `{op}` [{backend}]: {chk.stderr.strip()}",
                code="KERNEL_ATTESTATION_FAILED",
            )
        be_norm = backend.strip().lower()
        if be_norm == "c":
            be_norm = "c11"
        entry = KernelEntry(
            op=op,
            backend=be_norm,
            fn=fn,
            pyvir_sha256=pyvir_sha256,
            cert_path=cert_path,
            pyvir_path=pyvir_path,
            supported_dtypes=tuple(supported_dtypes),
            attested=True,
            checker_summary=chk.stdout.strip(),
        )
        self._entries[(op, be_norm)] = entry
        return entry

    def select(
        self,
        op: str,
        backend: str = "metal",
        *,
        dtype: str = "f32",
        allow_fallback: bool = False,
        fallback_order: Sequence[str] = ("c11", "rust"),
    ) -> SelectionResult:
        """Explicitly select an attested kernel, logging exact rejection reasons (no silent fallback)."""
        req = "c11" if backend.strip().lower() == "c" else backend.strip().lower()
        candidates: List[str] = [req]
        if allow_fallback:
            for fb in fallback_order:
                fb_n = "c11" if fb == "c" else fb
                if fb_n not in candidates:
                    candidates.append(fb_n)

        rejections: List[Tuple[str, str]] = []
        for idx, cand in enumerate(candidates):
            if cand == "metal" and not self.host_has_metal:
                rejections.append((cand, "host lacks Apple Silicon Metal GPU"))
                continue
            if cand == "cuda" and not self.host_has_cuda:
                rejections.append((cand, "host lacks NVIDIA CUDA driver"))
                continue
            entry = self._entries.get((op, cand))
            if entry is None:
                rejections.append((cand, f"no attested kernel registered for ({op}, {cand})"))
                continue
            if not entry.attested:
                rejections.append((cand, "kernel not attested by pyrattle-check"))
                continue
            if dtype not in entry.supported_dtypes:
                rejections.append((cand, f"dtype `{dtype}` not supported by ({op}, {cand})"))
                continue
            used_fb = idx > 0
            if used_fb:
                self.fallbacks_total += 1
            return SelectionResult(
                op=op,
                requested_backend=req,
                selected_backend=cand,
                entry=entry,
                used_fallback=used_fb,
                rejections=rejections,
            )

        reason_str = "; ".join(f"{b}: {r}" for b, r in rejections) or "no candidates"
        hint = " (pass `--allow-fallback` / `allow_fallback=True` to permit explicit CPU fallback)" if not allow_fallback else ""
        raise RuntimeError(
            f"No selectable attested kernel for op `{op}` (requested={req}, dtype={dtype}): {reason_str}{hint}"
        )

    def attest_manifest(self) -> Dict[str, Any]:
        """Return full attested kernel table summary for `--bundle` & `/metrics`."""
        return {
            "entries": [
                {
                    "op": e.op,
                    "backend": e.backend,
                    "pyvir_sha256": e.pyvir_sha256,
                    "dtypes": list(e.supported_dtypes),
                    "attested": e.attested,
                }
                for e in self._entries.values()
            ],
            "fallbacks_total": self.fallbacks_total,
            "attestation_failures_total": self.attestation_failures_total,
        }
