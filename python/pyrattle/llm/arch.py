"""Data-Driven Open-Weight Model Architecture Registry (`pyrattle.llm.arch`, `v2.13.0`).

Defines declarative `ArchSpec` records keyed by GGUF `general.architecture` so new open-weight
LLM families compose already-verified `PyVIR` kernels without branching core code paths:
  - `llama`    : Meta Llama-3 / 3.1 / 3.2 (SwiGLU, GQA, NeoX RoPE)
  - `qwen2`    : Qwen2 / Qwen2.5 (SwiGLU, QKV bias, GQA)
  - `qwen3`    : Qwen3 (per-head QK-RMSNorm via verified `rmsnorm_per_head_3d_f32`, SwiGLU, GQA)
  - `gemma2`   : Gemma-2 (GeGLU via verified `geglu_f32`, unit-offset RMSNorm, logit softcap via `softcap_tanh_1d_f32`)
  - `gemma3`   : Gemma-3 (GeGLU, QK-RMSNorm, sliding-window attention, logit softcap)
  - `mixtral`  : Mixtral 8x7B / 8x22B (sparse Top-K MoE FFN via verified `moe_topk_router_f32`)
  - `qwen2moe` : Qwen2/3-MoE (sparse Top-K MoE + shared expert)
  - `deepseek2`: DeepSeek-MoE / R1-Distill
  - `phi3`     : Microsoft Phi-3 / Phi-4 (SwiGLU, GQA)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional


@dataclass(frozen=True)
class ArchSpec:
    name: str
    activation: str = "swiglu"            # "swiglu" | "geglu"
    qk_rmsnorm: bool = False              # Qwen3 / Gemma-3 per-head Q/K RMSNorm
    rmsnorm_add_one: bool = False         # Gemma-2/3 `(1 + w)` unit-offset RMSNorm weights
    qkv_bias: bool = False                # Qwen2 / Qwen2.5 additive Q/K/V biases
    final_logit_softcap: float = 0.0      # > 0.0 triggers verified `softcap_tanh_1d_f32`
    attn_logit_softcap: float = 0.0
    sliding_window: int = 0               # > 0 triggers ring-buffer sliding window KV
    is_moe: bool = False                  # Sparse Top-K Mixture-of-Experts FFN
    default_top_k: int = 2
    chat_template: str = "llama3"         # "llama3" | "chatml" | "gemma"


ARCH_REGISTRY: Dict[str, ArchSpec] = {
    "llama": ArchSpec(name="llama", activation="swiglu", chat_template="llama3"),
    "qwen2": ArchSpec(name="qwen2", activation="swiglu", qkv_bias=True, chat_template="chatml"),
    "qwen3": ArchSpec(name="qwen3", activation="swiglu", qk_rmsnorm=True, chat_template="chatml"),
    "gemma2": ArchSpec(
        name="gemma2",
        activation="geglu",
        rmsnorm_add_one=True,
        final_logit_softcap=30.0,
        attn_logit_softcap=50.0,
        sliding_window=4096,
        chat_template="gemma",
    ),
    "gemma3": ArchSpec(
        name="gemma3",
        activation="geglu",
        qk_rmsnorm=True,
        rmsnorm_add_one=True,
        final_logit_softcap=30.0,
        sliding_window=1024,
        chat_template="gemma",
    ),
    "mixtral": ArchSpec(name="mixtral", activation="swiglu", is_moe=True, default_top_k=2, chat_template="llama3"),
    "qwen2moe": ArchSpec(
        name="qwen2moe", activation="swiglu", qkv_bias=True, is_moe=True, default_top_k=4, chat_template="chatml"
    ),
    "qwen3moe": ArchSpec(
        name="qwen3moe", activation="swiglu", qk_rmsnorm=True, is_moe=True, default_top_k=8, chat_template="chatml"
    ),
    "deepseek2": ArchSpec(name="deepseek2", activation="swiglu", is_moe=True, default_top_k=6, chat_template="chatml"),
    "phi3": ArchSpec(name="phi3", activation="swiglu", chat_template="chatml"),
}


def resolve_arch_spec(arch_name: Optional[str]) -> ArchSpec:
    """Resolve a GGUF `general.architecture` string to its declarative `ArchSpec`."""
    key = (arch_name or "llama").strip().lower()
    if key in ARCH_REGISTRY:
        return ARCH_REGISTRY[key]
    for k, spec in ARCH_REGISTRY.items():
        if key.startswith(k):
            return spec
    return ARCH_REGISTRY["llama"]
