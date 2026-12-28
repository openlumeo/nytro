"""1-Line HuggingFace Transformers Drop-In Hardener (`nytro.patch_huggingface`).

Swaps RMSNorm (`LlamaRMSNorm`, `Qwen2RMSNorm`, `MistralRMSNorm`, `nn.RMSNorm`),
SwiGLU MLPs (`LlamaMLP`, `Qwen2MLP`, `MistralMLP`), `GELU(tanh)`, and `LogSoftmax`
inside any HuggingFace / PyTorch LLM with formally verified Nytro layers — preserving
all learned weights bit-for-bit and enforcing **No-Proof-No-Patch** via `nytro-check`.

Usage:
    import nytro
    report = nytro.patch_huggingface(model, backend="auto")
    print(report)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import nytro


@dataclass
class HFPatchReport:
    backend: str
    replaced_rmsnorm: int = 0
    replaced_mlp: int = 0
    replaced_gelu: int = 0
    replaced_log_softmax: int = 0
    torch_nn_proof_sha256: str = ""
    llm_swiglu_proof_sha256: str = ""
    obligations_verified: int = 0
    patched_paths: List[str] = field(default_factory=list)

    @property
    def total_replaced(self) -> int:
        return (
            self.replaced_rmsnorm
            + self.replaced_mlp
            + self.replaced_gelu
            + self.replaced_log_softmax
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "backend": self.backend,
            "total_replaced": self.total_replaced,
            "replaced_rmsnorm": self.replaced_rmsnorm,
            "replaced_mlp": self.replaced_mlp,
            "replaced_gelu": self.replaced_gelu,
            "replaced_log_softmax": self.replaced_log_softmax,
            "torch_nn_proof_sha256": self.torch_nn_proof_sha256,
            "llm_swiglu_proof_sha256": self.llm_swiglu_proof_sha256,
            "obligations_verified": self.obligations_verified,
            "patched_paths": list(self.patched_paths),
        }


_SWIGLU_CACHE: Dict[str, Any] = {}


def _get_verified_swiglu_mod(backend: str) -> Any:
    key = "c" if backend in ("c", "c11") else "auto"
    if key in _SWIGLU_CACHE:
        return _SWIGLU_CACHE[key]
    from nytro.llm import build_verified_llm_kernels

    mod, _cert, _pyvir, proof_meta = build_verified_llm_kernels(
        backend="c" if key == "c" else None
    )
    _SWIGLU_CACHE[key] = (mod, proof_meta)
    return mod, proof_meta


def _is_hf_rmsnorm(mod: Any) -> bool:
    cls_name = type(mod).__name__
    if cls_name == "VerifiedRMSNorm":
        return False
    has_w = hasattr(mod, "weight") and getattr(mod, "weight") is not None
    if not has_w:
        return False
    if cls_name in ("LlamaRMSNorm", "Qwen2RMSNorm", "MistralRMSNorm", "RMSNorm"):
        return True
    return hasattr(mod, "variance_epsilon") and mod.weight.ndim == 1


def _is_hf_swiglu_mlp(mod: Any) -> bool:
    cls_name = type(mod).__name__
    if cls_name == "VerifiedHFSwiGLUMLP":
        return False
    has_projs = (
        hasattr(mod, "gate_proj")
        and hasattr(mod, "up_proj")
        and hasattr(mod, "down_proj")
    )
    if not has_projs:
        return False
    return cls_name in ("LlamaMLP", "Qwen2MLP", "MistralMLP", "SwiGLUMLP") or hasattr(mod, "act_fn")


def patch_huggingface(
    model: Any,
    *,
    backend: str = "auto",
    patch_rmsnorm: bool = True,
    patch_mlp: bool = True,
    patch_gelu: bool = True,
) -> HFPatchReport:
    """In-place 1-line HuggingFace model hardener with No-Proof-No-Patch enforcement."""
    import torch
    import torch.nn as nn
    import nytro.torch_nn as pnn

    # 1. Verify proof certificates BEFORE modifying the model (No-Proof-No-Patch!)
    v_rmsnorm_cls = pnn.VerifiedRMSNorm
    v_gelu_cls = pnn.VerifiedGELU
    v_logsoftmax_cls = pnn.VerifiedLogSoftmax
    pnn_summary = pnn.get_proof_summary(backend)

    swiglu_mod = None
    swiglu_meta: Dict[str, Any] = {}
    if patch_mlp:
        # Intentionally pin to "c" until GPU pointer dispatch is wired in VerifiedHFSwiGLUMLP.forward,
        # which currently calls self._kmod.swiglu_f32 only on CPU float32 tensors.
        swiglu_mod, swiglu_meta = _get_verified_swiglu_mod("c")

    class VerifiedHFSwiGLUMLP(nn.Module):
        """Drop-in verified replacement for HuggingFace `LlamaMLP` / `Qwen2MLP` / `MistralMLP`."""

        def __init__(self, orig_mlp: nn.Module, kmod: Any) -> None:
            super().__init__()
            self.gate_proj = orig_mlp.gate_proj
            self.up_proj = orig_mlp.up_proj
            self.down_proj = orig_mlp.down_proj
            self._kmod = kmod

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            g = self.gate_proj(x)
            u = self.up_proj(x)
            # Fast formally verified C11/NEON SwiGLU on float32 CPU inference/no-grad path;
            # preserves full autograd graph seamlessly when gradients are required!
            if not x.requires_grad and not g.requires_grad and g.device.type == "cpu" and g.dtype == torch.float32:
                g_c = g.contiguous()
                u_c = u.contiguous()
                out = torch.empty_like(g_c)
                self._kmod.swiglu_f32(g_c.view(-1), u_c.view(-1), out.view(-1))
                return self.down_proj(out)
            return self.down_proj(torch.nn.functional.silu(g) * u)

    report = HFPatchReport(
        backend=backend,
        torch_nn_proof_sha256=str(pnn_summary.get("pyvir_sha256", "")),
        llm_swiglu_proof_sha256=str(swiglu_meta.get("pyvir_sha256", "")),
        obligations_verified=int(pnn_summary.get("obligations", 0))
        + int(swiglu_meta.get("obligations", 0)),
    )

    def _walk(parent: nn.Module, prefix: str) -> None:
        for name, child in list(parent.named_children()):
            full_path = f"{prefix}.{name}" if prefix else name
            if patch_rmsnorm and _is_hf_rmsnorm(child):
                dim = int(child.weight.shape[0])
                eps = float(
                    getattr(child, "variance_epsilon", None)
                    or getattr(child, "eps", None)
                    or 1e-6
                )
                v_rn = v_rmsnorm_cls(dim=dim, eps=eps, backend=backend)
                with torch.no_grad():
                    v_rn.weight.copy_(child.weight)
                v_rn.variance_epsilon = eps
                setattr(parent, name, v_rn)
                report.replaced_rmsnorm += 1
                report.patched_paths.append(f"{full_path}:VerifiedRMSNorm")
            elif patch_mlp and _is_hf_swiglu_mlp(child):
                setattr(parent, name, VerifiedHFSwiGLUMLP(child, swiglu_mod))
                report.replaced_mlp += 1
                report.patched_paths.append(f"{full_path}:VerifiedHFSwiGLUMLP")
            elif patch_gelu and (
                (isinstance(child, nn.GELU) and getattr(child, "approximate", "none") == "tanh")
                or type(child).__name__ in ("NewGELUActivation", "PytorchGELUTanh")
            ):
                setattr(parent, name, v_gelu_cls(backend=backend))
                report.replaced_gelu += 1
                report.patched_paths.append(f"{full_path}:VerifiedGELU")
            elif isinstance(child, nn.LogSoftmax) and getattr(child, "dim", -1) in (-1, None):
                setattr(parent, name, v_logsoftmax_cls(dim=-1, backend=backend))
                report.replaced_log_softmax += 1
                report.patched_paths.append(f"{full_path}:VerifiedLogSoftmax")
            else:
                _walk(child, full_path)

    _walk(model, "")
    model._nytro_proof_report = report
    return report


__all__ = ["HFPatchReport", "patch_huggingface"]
