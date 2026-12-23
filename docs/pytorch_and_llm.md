# PyTorch Drop-In (`nytro.torch_nn`) & Verified LLM Serving (`nytro.llm`)

[Nytro website](https://nytro.openlumeo.com/)

## 1. Drop-In Verified PyTorch Layers

```python
import torch
from nytro.torch_nn import (
    VerifiedRMSNorm, VerifiedGELU, VerifiedLogSoftmax,
    VerifiedFlashAttention, VerifiedTransformerBlock, replace_with_verified,
)

# Build a verified Transformer block (0 graph breaks under torch.compile(fullgraph=True)!)
block = VerifiedTransformerBlock(d_model=512, n_heads=8, backend="auto")
compiled = torch.compile(block, fullgraph=True)

# Or harden any existing PyTorch model in-place (preserves all learned weights):
n_hardened = replace_with_verified(my_model, backend="auto")
```

With `backend="auto"` on Apple Silicon, `VerifiedRMSNorm`, `VerifiedGELU`, and `VerifiedLogSoftmax` run on 12-core NEON-vectorized verified C11 while `VerifiedFlashAttention` (forward + 2-pass SRAM backward) runs on Apple Metal GPU — both compiled from the **identical cryptographic `PyVIR` SHA-256**.

## 2. Standalone Verified LLM Inference, Speculative Decoding & Serving

```python
from nytro.llm import load_verified_gguf

# Supports Llama-3/3.1/3.2, Qwen2.5 (with QKV biases + ChatML), and Mistral GGUFs
# Native verified Q4_0, Q4_K (5.0 bpp), Q6_K (6.56 bpp), and Q8_0 kernels!
model, tok, reader, proof = load_verified_gguf("Qwen2.5-1.5B-Instruct-Q4_K_M.gguf")
with model.pinned_gpu():
    prompt_ids = tok.format_chat_messages([{"role": "user", "content": "Explain RoPE in 2 lines."}])
    logits, reused, computed = model.prefill_with_prefix_cache(prompt_ids)
```

Start an OpenAI-compatible streaming server directly from any directory:

```bash
nytro-serve Qwen2.5-1.5B-Instruct-Q4_K_M.gguf --port 8080
curl http://127.0.0.1:8080/health
```

Every HTTP response includes `X-Nytro-Proof-SHA256`, `X-Nytro-Obligations`, `X-Nytro-Backend`, and `X-Nytro-Cert-Verified: true`.
