# ML, PyTorch & Standalone LLM Cookbook

Replace fragile custom C++/Triton ops with formally verified C11/Metal kernels that pass `torch.compile(fullgraph=True)` and `torch.autograd.gradcheck` — or serve real GGUF LLMs with zero PyTorch / zero `llama.cpp`.

## 1. 1-Line HuggingFace Hardening (`No-Proof-No-Patch`)

```python
import pyrattle

# Replaces Llama/Qwen2/Mistral RMSNorm, SwiGLU MLP, GELU, & LogSoftmax in-place
# Refuses to patch any op whose .pyrcert fails independent `pyrattle-check`
pyrattle.patch_huggingface(model)
```

## 2. Drop-In `pyrattle.torch_nn` Modules (Zero `torch.compile` Graph Breaks)

```python
import torch
from pyrattle.torch_nn import VerifiedRMSNorm, VerifiedFlashAttention, replace_with_verified

norm = VerifiedRMSNorm(4096)
attn = VerifiedFlashAttention(causal=True)

# Or swap an entire existing nn.Module tree automatically:
replace_with_verified(my_transformer)
compiled = torch.compile(my_transformer, fullgraph=True)
```

## 3. Custom Apple Silicon Metal GPU Kernel (`@verified(target="metal")`)

```python
from pyrattle import Slice, MutSlice, f32, requires, prange, verified

@verified(target="metal")
def fused_silu_mul(gate: Slice[f32], up: Slice[f32], out: MutSlice[f32]) -> None:
    requires(len(gate) >= 1)
    requires(len(up) == len(gate))
    requires(len(out) == len(gate))
    for i in prange(0, len(gate)):
        g: f32 = gate[i]
        out[i] = (g / (f32(1.0) + exp(-g))) * up[i]
```

## 4. Standalone Verified OpenAI-Compatible LLM Server (`pyrattle-serve`)

```bash
# Serve Meta Llama-3.1 8B or Qwen2.5 Q4_K_M on 100% verified Metal GPU kernels
pyrattle-serve ~/models/Llama-3.2-1B-Instruct-Q4_0.gguf \
  --port 8080 \
  --slots 4 \
  --api-key "$MY_SECRET" \
  --max-body-bytes 1048576
```

Every HTTP response includes `X-PyRattle-Proof-SHA256` and Prometheus `/metrics` exposes `pyrattle_proof_verified{pyvir_sha256="..."} 1`.
