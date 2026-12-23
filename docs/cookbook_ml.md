# ML, PyTorch & Standalone LLM Cookbook

**Who this guide is for:** ML systems engineers, inference runtime engineers, local LLM developers, and PyTorch/HuggingFace teams replacing fragile custom C++/CUDA/Triton kernels.

**How PyRattle fits with PyTorch:**
- **PyTorch** builds and trains your neural network.
- **PyRattle** mathematically proves and compiles the hot kernels (RMSNorm, SwiGLU, FlashAttention, Q4_0/Q4_K/Q6_K/Q8_0 GEMV/GEMM, RoPE, KV-cache) — either **plugged directly into PyTorch (`torch.compile(fullgraph=True)` + `gradcheck`)** or **completely standalone (`2.32 MiB` wheel, zero PyTorch, zero CUDA SDK, zero `llama.cpp`)**.

---

## Live-Measured ML & LLM Performance

### NVIDIA A100 (`sm_80`, Zero CUDA SDK, PTX 8.0 + Batched CUDA Graphs)

`30/30` PTX 8.0 LLM kernels verified (`0` register spills on `ptxas -arch=sm_80`, `127/127` Z3 `unsat`, `0` CPU fallbacks):

| ML / LLM Workload (NVIDIA A100) | PyTorch CUDA (Unverified) | **PyRattle Verified PTX 8.0** | Result |
|---|---:|---:|---|
| **RMSNorm** `[16, 4096]` (`f32`) | `15.7 µs` | **`13.1 µs`** | **`1.20×` faster** (`GPU_RACE_FREE`, `BATCH_INVARIANT`) |
| **SwiGLU** `[16 × 14336]` (`f32`) | `18.7 µs` | **`4.5 µs`** | **`4.16×` faster** (`err = 9.54e-7`) |
| **Fused Q4_0 Gate+Up+SwiGLU FFN** `[14336 × 4096]` | `184.3 µs` (`fp16`) | **`77.8 µs` (`849.6 GB/s`)** | **`2.37×` faster vs fp16** |
| **Llama-3.2 1B (`Q4_0`) Batched CUDA Graphs** (A100-80GB) | — | **`B=1: 359.7` · `B=4: 887.3` · `B=8: 1,049.6` · `B=16: 1,129.1 tok/s`** | **`4.45×` over ungraphed `B=4`**, `0.00e+00` graph parity |
| **Llama-3.2 1B (`Q4_0`) Batched CUDA Graphs** (A100-40GB, release tarball) | — | **`B=1: 325.2` · `B=4: 906.1` · `B=8: 1,057.6` · `B=16: 1,126.2 tok/s`** | `graphs_captured=3`, `graph_replays=132`, `0` fallbacks |
| **Compliance & Tamper Audit** | None | **Pre-`dlopen` `pyrattle-check` + `X-PyRattle-Proof-SHA256`** | Refuses unverified / tampered binaries |

### Apple M3 Pro (150 GB/s Unified Memory — Metal GPU & C11 CPU, Receipt-Locked)

| Real Checkpoint / Op (M3 Pro) | Baseline | **PyRattle `v3.0.0`** | Notes |
|---|---:|---:|---|
| **Llama-3.2 1B Instruct (`Q4_0`, 0.78 GB)** | — | **`B=1: 124.71` · `B=4: 277.02` · `B=8: 418.91 tok/s`** | `97.4 GB/s` (`B=1`), `0` CPU fallbacks |
| **Llama-3.1 8B Instruct (`Q4_0`, 4.39 GB)** | — | **`B=1: 25.61` · `B=4: 57.20` · `B=8: 97.17 tok/s`** | `112.4 GB/s` (`B=1`), `0` CPU fallbacks |
| **CPU RMSNorm** `[16, 4096]` (`f32`) | `84.18 µs` (PyTorch 2.16 CPU) | **`69.66 µs`** | **`1.21×` faster** |
| **CPU SwiGLU** `[16, 14336]` (`f32`) | `100.14 µs` (PyTorch 2.16 CPU) | **`82.52 µs`** | **`1.21×` faster** |
| **CPU Gemma-2/3 Logit Softcap** `[128,256]` | `143.16 µs` (PyTorch 2.16 CPU) | **`70.42 µs`** | **`2.03×` faster** |

*(See [Reproducible Benchmarks](benchmarks.md) and [PyTorch & LLM Guide](pytorch_and_llm.md) for full details.)*

---

## 1. 1-Line HuggingFace Hardening (`No-Proof-No-Patch`)

```python
import pyrattle

# Replaces Llama/Qwen2/Mistral RMSNorm, SwiGLU MLP, GELU, & LogSoftmax in-place.
# Refuses to patch any op whose .pyrcert fails independent `pyrattle-check`.
pyrattle.patch_huggingface(model)
```

---

## 2. Drop-In `pyrattle.torch_nn` Modules (Zero `torch.compile` Graph Breaks)

```python
import torch
from pyrattle.torch_nn import VerifiedRMSNorm, VerifiedFlashAttention, replace_with_verified

norm = VerifiedRMSNorm(4096)
attn = VerifiedFlashAttention(causal=True)

# Or swap an entire existing nn.Module tree automatically:
replace_with_verified(my_transformer, backend="auto")
compiled = torch.compile(my_transformer, fullgraph=True)
```

---

## 3. Custom Verified GPU Kernel (Apple Metal or Zero-SDK NVIDIA PTX)

```python
from pyrattle import Slice, MutSlice, f32, i64, exp, requires, prange, verified

# Use target="metal" on Apple Silicon, or build with --backend cuda on NVIDIA GPUs:
@verified(target="metal")
def fused_silu_mul(gate: Slice[f32], up: Slice[f32], out: MutSlice[f32]) -> i64:
    requires(len(gate) >= 1)
    requires(len(up) == len(gate))
    requires(len(out) == len(gate))
    for i in prange(0, len(gate)):
        g: f32 = gate[i]
        out[i] = (g / (f32(1.0) + exp(-g))) * up[i]
    return len(gate)
```

On NVIDIA GPUs, pin weights/activations once in VRAM and capture multi-kernel decode steps into a single `cuGraphLaunch`:

```python
with pyrattle.cuda_pin(mod, weights, scales, device_only=(scratch_out,)):
    pyrattle.cuda_graph_run(mod, key=1, fn=lambda: run_layer_step())
    mod.__pyrattle_cuda_readback__(scratch_out)
```

---

## 4. Standalone Verified OpenAI-Compatible LLM Server (`pyrattle-serve`)

Supports Llama-3/3.1/3.2, Qwen2.5/Qwen3, Mistral, Gemma-2/3, and sparse MoE GGUF models with continuous batching, paged KV cache, SHA-256 prefix cache, lossless speculative decoding, and verified UTF-8 SSE streaming:

```bash
# Apple Silicon Metal OR NVIDIA CUDA (--backend auto|metal|cuda|c)
pyrattle-serve ~/models/Llama-3.2-1B-Instruct-Q4_0.gguf \
  --backend auto \
  --port 8080 \
  --slots 4 \
  --api-key "$MY_SECRET" \
  --max-body-bytes 1048576
```

Every HTTP response attaches `X-PyRattle-Proof-SHA256`, `X-PyRattle-Backend`, and `X-PyRattle-Cert-Verified: true`; Prometheus `/metrics` exposes `pyrattle_proof_verified`, `pyrattle_backend_fallbacks_total`, `pyrattle_cache_hit_rate`, and `pyrattle_spec_accept_length`.

For vLLM users, install the satellite wheel `pip install pyrattle-vllm` to register verified CPU RMSNorm and SiLU-and-mul via `vllm.general_plugins` (`No-Proof-No-Register`).
