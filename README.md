<h1 align="center">
  <a href="https://nytro.openlumeo.com/" target="_blank" rel="noopener noreferrer">
    <img src="assets/nytro/nytro-banner-light.png" width="100%" alt="Nytro by OpenLumeo · Fast Python, proven safe.">
  </a>
</h1>

<p align="center">
  <strong>Nytro (<code>v4.1.0</code>) compiles Python to C++ and Tensor Core GPU speed, mathematically proven safe before it runs.</strong><br>
  Zero external Rust crates · Zero CUDA SDK · Zero runtime Python dependencies · 98+ prebuilt AOT stdlib kernels · Independent 384 KiB auditor
</p>

<p align="center">
  <a href="https://discord.gg/tBz9fPC3V" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/Discord-Join%20Community-5865F2?logo=discord&logoColor=white" alt="Join the Discord server"></a>
  <a href="mailto:info@openlumeo.com" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/Email-info%40openlumeo.com-EA4335?logo=gmail&logoColor=white" alt="Email info@openlumeo.com"></a>
</p>

<p align="center">
  <a href="https://pypi.org/project/nytro/" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/pypi/v/nytro?label=PyPI&color=0e6a47" alt="PyPI version"></a>
  <a href="https://pypi.org/project/nytro/" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/pypi/pyversions/nytro" alt="Supported Python versions"></a>
  <a href="https://github.com/openlumeo/nytro/actions/workflows/ci.yml" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/github/actions/workflow/status/openlumeo/nytro/ci.yml?branch=main&label=CI" alt="CI status"></a>
  <a href="https://github.com/openlumeo/nytro/actions/workflows/integrations.yml" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/github/actions/workflow/status/openlumeo/nytro/integrations.yml?branch=main&label=integrations" alt="Integration tests"></a>
  <a href="#license"><img src="https://img.shields.io/badge/license-Free%20for%20Research%20%7C%20Commercial%20License-6e4fa6" alt="License: Free for Research, Commercial License Required"></a>
</p>

<p align="center">
  <a href="https://nytro.openlumeo.com/" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/Website-0e6a47?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Nytro website"></a>
  <a href="https://nytro.openlumeo.com/docs" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/Docs-14201a?style=for-the-badge&logo=readthedocs&logoColor=white" alt="Nytro documentation"></a>
  <a href="https://pypi.org/project/nytro/" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/PyPI-14201a?style=for-the-badge&logo=pypi&logoColor=white" alt="Nytro on PyPI"></a>
  <a href="https://nytro.openlumeo.com/research/nytro-paper" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/Research%20Paper-14201a?style=for-the-badge&logo=arxiv&logoColor=white" alt="Read the Nytro research paper"></a>
</p>

<p align="center">
  <a href="#install">Install</a> ·
  <a href="#how-nytro-works">How It Works</a> ·
  <a href="#flagship-numbers-by-persona">Benchmarks</a> ·
  <a href="#getting-started">Getting Started</a> ·
  <a href="#repository-map">Repo Map</a> ·
  <a href="#contributing">Contributing</a> ·
  <a href="https://github.com/openlumeo/nytro/releases" target="_blank" rel="noopener noreferrer">Releases</a>
</p>

---

## Install

```bash
pip install nytro
```

Check your machine and run the 10-second live demo (benchmarks Pure Python vs NumPy vs verified C11, triggers a live Z3 overflow catch, and flips 1 bit in `.abi3.so` to show `nytro-check` blocking it):

```bash
nytro doctor
nytro demo
```

### Try in 60 Seconds (1-Click Google Colab)

Run Nytro live with zero local setup on free Google Colab or Apple Silicon ([`notebooks/`](notebooks/)):

| Notebook | Persona | Runtime | Launch |
| :--- | :--- | :--- | :--- |
| [60-Second Quickstart & 1-Bit Tamper Demo](notebooks/01_nytro_60s_quickstart_and_tamper_demo.ipynb) | Everyone | CPU (free) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/openlumeo/nytro/blob/main/notebooks/01_nytro_60s_quickstart_and_tamper_demo.ipynb) |
| [Quant VWAP, Pre-Trade Risk & SR 11-7 Audit](notebooks/02_quant_fintech_vwap_risk_and_sr11_7_audit.ipynb) | Quant & FinTech | CPU (free) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/openlumeo/nytro/blob/main/notebooks/02_quant_fintech_vwap_risk_and_sr11_7_audit.ipynb) |
| [Zero-SDK NVIDIA CUDA PTX 8.0 vs PyTorch](notebooks/03_gpu_cuda_ptx_beat_pytorch_zero_sdk.ipynb) | ML & GPU | L4 / A100 GPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/openlumeo/nytro/blob/main/notebooks/03_gpu_cuda_ptx_beat_pytorch_zero_sdk.ipynb) |
| [Verified UTF-8 & Constant-Time Crypto](notebooks/04_backend_security_codecs_and_constant_time.ipynb) | Backend & Security | CPU (free) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/openlumeo/nytro/blob/main/notebooks/04_backend_security_codecs_and_constant_time.ipynb) |
| [Zero-Copy Arrow UDFs & `nytro-mcp` Agents](notebooks/05_data_arrow_polars_duckdb_and_mcp_agents.ipynb) | Data & AI Agents | CPU (free) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/openlumeo/nytro/blob/main/notebooks/05_data_arrow_polars_duckdb_and_mcp_agents.ipynb) |

**Using an AI coding agent?** Connect Nytro's local MCP server so Claude Code, Codex, Gemini CLI, or Cursor can write and mathematically verify kernels automatically:

```bash
claude mcp add nytro -- nytro-mcp
```

> **Zero dependencies:** Prebuilt wheels (`~2.5 MiB`) require **Python 3.9+** and a C compiler (`clang` or `gcc`). No `rustc`, no NumPy, and no CUDA Toolkit required. Full multi-OS setup (macOS Apple Silicon, Linux `x86_64`/`ARM64`, Windows WSL, NVIDIA GPUs) is in the <a href="https://nytro.openlumeo.com/docs/install" target="_blank" rel="noopener noreferrer"><strong>Install &amp; Agent Setup Guide</strong></a>.

---

## Why Nytro?

Performance-critical Python teams usually face an ugly choice: keep code slow in Python, or rewrite hot loops in C++ / CUDA and risk out-of-bounds reads, silent 64-bit integer overflows, NaN/Inf bugs, infinite loops, data races, or tampered binaries.

Nytro eliminates that tradeoff with one strict discipline: **No Proof, No Binary.**

- **C++ & GPU speed, still Python:** Compiles `@verified` functions to vectorized C11 (multi-core `prange`), Rust, Apple Silicon Metal, and zero-SDK NVIDIA PTX 8.0 (`sm_80+`).
- **22 formal safety rules + live Z3 SMT:** Proves memory bounds, exact `i128` overflow freedom, divide-by-zero, finite math (`FP_FINITE`), `while` loop termination (`WHILE_TERM`), parallel race freedom, batch invariance, and constant-time crypto (`CONSTANT_TIME`) across `30/30` verified modules (`2,504` obligations, `1,397/1,397` live Z3 `unsat`).
- **Independent 384 KiB TCB auditor (`nytro-check`):** Completely isolated from the compiler with zero external crates. Audits proof certificates in `~130 µs` and rejects any 1-bit binary tampering before `dlopen`.
- **Drop-in ecosystem integration:** Works beside NumPy, PyTorch (`nytro.torch_nn`, `patch_huggingface`), Polars, DuckDB, Apache Arrow (`@verified_udf`), and Free-Threaded No-GIL Python (`3.13t`).

---

## How Nytro Works

```mermaid
flowchart LR
    PY["Typed Python<br/>@verified + requires(...)"] --> IR["Freeze PyVIR<br/>Canonical IR (SHA-256)"]
    IR --> VER["Two-Tier Verifier<br/>22 Rules + Z3 SMT"]
    VER -->|"Unsafe: NO BINARY"| FIX["Z3 Counterexample (&lt;20 ms)<br/>nytro fix / LSP / MCP"]
    VER -->|"All rules proved"| TCB["nytro-check (384 KiB)<br/>Independent TCB Audit (130 us)"]
    TCB -->|"1-Bit Flip"| BLK["BINARY_TAMPERED<br/>Blocked pre-dlopen"]
    TCB -->|"VERIFIED_OK"| CPU["C11 CPU (prange)<br/>461x vs Python"]
    TCB -->|"VERIFIED_OK"| MTL["Apple Metal<br/>419 tok/s (1B)"]
    TCB -->|"VERIFIED_OK"| GPU["NVIDIA PTX 8.0 Tensor Core<br/>1.12x vs PyTorch FlashAttn-2 (L4)"]

    style PY fill:#f3f6f3,stroke:#52605a,color:#0b0f08
    style IR fill:#f1ebfb,stroke:#6e4fa6,color:#0b0f08
    style VER fill:#fef6e4,stroke:#b45309,color:#0b0f08
    style TCB fill:#e7f6ed,stroke:#0e6a47,color:#0b0f08
    style FIX fill:#fdecec,stroke:#ae453d,color:#92332c
    style BLK fill:#fdecec,stroke:#ae453d,color:#92332c
    style CPU fill:#e7f6ed,stroke:#0e6a47,color:#0b5237
    style MTL fill:#e7f6ed,stroke:#0e6a47,color:#0b5237
    style GPU fill:#e7f6ed,stroke:#0e6a47,color:#0b5237
```

**See the safety gate in action:** give `scale()` 3 output slots and it runs at native speed; give it 2 slots and Nytro stops the call before writing a single byte.

<img src="assets/nytro/contract.svg" width="100%" alt="Scaling 1, -2 and 3.5 gives 2, -4 and 7. A two-element output fails the contract and stays unchanged.">

---

## Flagship Numbers by Persona

Every figure below was live-measured on physical hardware (Apple M3 Pro CPU/Metal, NVIDIA L4 `sm_89`, and NVIDIA A100-SXM4 40GB/80GB; `v4.1.0` Ada `sm_89` FP8 E4M3 Tensor Core GEMM (`141.7 TF`, `1.04×` cuBLASLt), Small-M Decode Split-K (`1.02×` cuBLAS), and 0-spill FA2 Fwd+Bwd+GQA/F16 PTX kernels live-verified on NVIDIA L4 with `ptxas -v -arch=sm_89` & `sm_90a` 0-error, `0 B`-spill assembly and `0` CPU fallbacks). Click any persona to open its interactive cookbook with copy-paste AI agent prompts.

| Persona | Headline Live Benchmarks | Key Formal Guarantees | Interactive Cookbook |
|---|---|---|---|
| **Quant & FinTech** | **461×** vs Python 100K VWAP (`28.23 µs`, beats `np.dot`) · **7.27×** vs PyTorch A100 1M FP64 options (`0.048 ms`) · **2.36×** vs hand C++ Max Drawdown (`68.94 µs`) · **259M fills/s** order book · **7/7** bit-exact Mac & Linux | `OVERFLOW_LOOP` (`i128`), `WHILE_TERM`, `FP_FINITE`, `--strict-fp`, 1-command SR 11-7 `nytro audit-report` | <a href="https://nytro.openlumeo.com/docs/finance" target="_blank" rel="noopener noreferrer">Quant Cookbook ↗</a> |
| **ML & AI Systems** | **1.12×** vs PyTorch FlashAttention-2 SDPA on L4 (`0.649 ms`, **52.9 TF**, **`+0.0 MB`**, **32.45×** vs Eager) · **97.3%** cuBLAS BF16 Tensor Core GEMM (`57.4 TF`) & **2.32×** fused LoRA+SiLU · **1.01×** vs Triton 3.8.0 SwiGLU BF16 (`224.2 GB/s`) & **11.06×** vs PyTorch RMSNorm (`228.9 GB/s`) · **256,000×** less CCE logit VRAM on A100 (**16 GiB → 64 KiB**) · **233.9×** `top_k_top_p` · **159.6×** GRPO · **1,129.1 tok/s** Llama-3.2 1B on A100 · **418.91 tok/s** 1B & **97.17 tok/s** 8B on M3 Pro Metal | `FP_FINITE` (NaN-proof RLVR), `LOG_DOMAIN_F64`, `DIV_BOUND`, `GPU_RACE_FREE`, `BATCH_INVARIANT`, GF(2) `LinearLayout` 0-bank-conflict SMEM prover & `Membar` race solver, 98+ prebuilt AOT stdlib kernels | <a href="https://nytro.openlumeo.com/docs/ai-models" target="_blank" rel="noopener noreferrer">ML &amp; LLM Cookbook ↗</a> |
| **Backend & Security** | **58.85 GB/s** ARM64 PMULL `crc32` (`1.49×` Apple `zlib`) · **36.5 GB/s** NEON `xxh3_128` · **23.0 GB/s** `adler32` · **3.39×** O(N) radix `sort_f64` (`0.502 ms`) · **177.6 MiB/s** zero-heap RFC 1951 DEFLATE (`380/380` Z3 unsat) · **18 to 26 GB/s** LZ4 · **2.96 GB/s** UTF-8 · **130 µs** 1-bit tamper rejection | `BOUNDS_LOCAL`, `WHILE_TERM` (zip-bomb proof), `RULE CONSTANT_TIME`, HW SHA-256, pre-`dlopen` SHA-256 | <a href="https://nytro.openlumeo.com/docs/security" target="_blank" rel="noopener noreferrer">Security Cookbook ↗</a> |
| **Data & Analytics** | **129×** vs Python 100K-row nullable Z-score UDF (`0.231 ms`, matches NumPy with zero temp mask copies) · zero-copy Arrow slices & UTF-8 strings | Zero-copy `__arrow_c_array__`, null-bitmap & non-zero slice-offset bounds, No-Proof-No-UDF | <a href="https://nytro.openlumeo.com/docs/data" target="_blank" rel="noopener noreferrer">Data Cookbook ↗</a> |
| **AI Coding & CI/CD** | **`<20 ms`** Z3 concrete counterexamples in `nytro lsp` & `nytro-mcp` · `30/30` modules & `1,397/1,397` live Z3 unsat in CI | `SpecFreeze` (blocks spec weakening), `nytro diff-proofs` PR gate, `langchain-nytro` No-Proof-No-Tool | <a href="https://nytro.openlumeo.com/docs/ai-coding" target="_blank" rel="noopener noreferrer">AI Agents Cookbook ↗</a> |

### Receipt-Locked Local LLM Decode Throughput (Apple M3 Pro Metal)

Backed by SHA-256-pinned hardware receipts in [`benchmarks/baselines/m3_pro_v270_baseline.json`](benchmarks/baselines/m3_pro_v270_baseline.json) and verified automatically in CI by [`scripts/sync_docs_numbers.py --check`](scripts/sync_docs_numbers.py) (`0` CPU fallbacks, `B=4 vs B=1` max logit error `<= 4.29e-5`).

<img src="assets/nytro/decode.svg" width="100%" alt="Aggregate decode throughput on Apple M3 Pro across batches of 1, 4 and 8.">

| Model (Q4_0 + Q6_K) | Batch 1 (tok/s) | Batch 4 (tok/s) | Batch 8 (tok/s) | Per User at B=8 | Fallbacks |
|---|---:|---:|---:|---:|---:|
| **Llama-3.2 1B Instruct** | **124.71** | **277.02** | **418.91** | 52.36 | `0` |
| **Llama-3.1 8B Instruct** | **25.61** | **57.20** | **97.17** | 12.15 | `0` |

> Full methodology, A100 FP64/LLM tables, bit-exact hex tables, and 1-command reproduction scripts: [`docs/benchmarks.md`](docs/benchmarks.md).

### Live Zero-SDK NVIDIA L4 (`sm_89`) Tensor Core & Triton-Pass Benchmarks (`v4.1.0`)

Measured live on NVIDIA L4 (`sm_89`, 23 GiB GDDR6, CUDA 13.0, PyTorch 2.14.1, Triton 3.8.0) with independent `nytro-check` TCB proof, `ptxas -v` **0 B spills across all kernels**, and **0 CPU fallbacks** ([`benchmarks/test_v88`](benchmarks/test_v88_gpu_phase2_triton_passes.py)–[`test_v92`](benchmarks/test_v92_gpu_phase45_fp8_gqa_bwd_decode.py)). Companion Hopper `sm_90a` WGMMA+`mbarrier`+`cp.async.bulk` PTX is assembled live via `ptxas -v -arch=sm_90a` (`58` regs, `0 B` spills, `32784 B` SMEM; runtime-gated on `cc_major >= 9`, awaiting live H100/H200 timing), and zero-SDK AMD ROCm/HIP (`--backend rocm`) emits verified CDNA2/CDNA3 MFMA + 64-lane wavefront `.hip` with transparent C11 fallback on non-AMD hosts:

| Verified Kernel (Pure Python `@verified`) | Nytro PTX 8.0 / 8.4 | Baseline (cuBLASLt / SDPA / cuBLAS / Triton / PyTorch) | Relative Speed | Extra VRAM |
|---|---:|---:|---:|---:|
| **Ada `sm_89` FP8 E4M3 Tensor Core GEMM (`4096³`)** | **`0.970 ms` (`141.7 TF`)** | `1.006 ms` cuBLASLt FP8 (`136.6 TF`) | **`1.04×` cuBLASLt FP8 · `2.47×` BF16** | **`+0.0 MB`** |
| **Small-M Decode Split-K BF16 (`16×4096×4096`)** | **`0.051 ms`** (`48` regs, `0 B` spill) | `0.052 ms` cuBLAS | **`1.02×` cuBLAS** | **`+0.0 MB`** |
| **Small-M Decode Split-K BF16 (`32×4096×4096`)** | **`0.061 ms`** (`48` regs, `0 B` spill) | `0.061 ms` cuBLAS | **`1.01×` cuBLAS** | **`+0.0 MB`** |
| **FlashAttention-2 Fwd+Bwd Causal `[32, 2048, 128]`** (`nytro.flash_attn`, 0 atomics, 0 spills) | **`3.266 ms` (`36.8 TF`)** | `3.179 ms` SDPA (`53.72 ms` Eager) | **`0.97×` SDPA · `20.81×` Eager** | **`+64.2 MB`** (`40.3×` less vs Eager) |
| **FlashAttention-2 Fwd+Bwd Full `[32, 1024, 64]`** (`nytro.flash_attn`, 0 atomics) | **`0.711 ms` (`42.3 TF`)** | `0.693 ms` PyTorch SDPA | **`0.97×` SDPA** | **`+16.1 MB`** (O/dQ/dK/dV/LSE only) |
| **FlashAttention-2 Fwd+Bwd F16 & GQA `[32/8, 2048, 128]`** | **`3.558 ms` F16 · `4.116 ms` GQA** | `3.318 ms` F16 · `3.424 ms` GQA SDPA | **`0.93×` F16 · `0.83×` GQA SDPA** | **`+64.2 MB`** |
| **FlashAttention-2 Fwd Causal `[32, 2048, 128]`** | **`0.621–0.649 ms` (`55.4 TF`)** | `0.706–0.725 ms` SDPA (`21.05 ms` Eager) | **`1.14×` SDPA · `33.92×` Eager** | **`+0.0 MB`** (`-1,284 MB`) |
| **Fused Tensor Core LoRA + SiLU (`4096×4096×64`)** | **`0.164 ms`** | `0.398 ms` PyTorch `F.silu(F.linear)` | **`2.43×` faster** | **`+0.0 MB`** |
| **Tensor Core GEMM BF16 NN (`4096³`)** | **`2.396 ms` (`57.4 TF`)** | `2.331 ms` cuBLAS (`59.0 TF`) | **`97.3%` of cuBLAS** | **`+0.0 MB`** |
| **SwiGLU BF16 (128-bit `AxisInfo` PTX)** | **`0.449 ms` (`224.2 GB/s`)** | `0.453 ms` Triton 3.8.0 | **`1.01×` vs Triton** | **`+0.0 MB`** |
| **RMSNorm BF16 (128-bit `AxisInfo` PTX)** | **`0.293 ms` (`228.9 GB/s`)** | `3.243 ms` PyTorch (`0.287 ms` Triton) | **`11.06×` PyTorch · `0.98×` Triton** | **`+0.0 MB`** |
| **Decoupled-Lookback `prefix_scan_i32` (`16Mi`)** | **`0.576 ms` (`233.2 GB/s`)** | `0.581 ms` PyTorch/CUB `cumsum` | **`1.01×` vs CUB** | **`+0.0 MB`** |

---

## Getting Started

New to Nytro? Read the full interactive walkthrough on the <a href="https://nytro.openlumeo.com/docs" target="_blank" rel="noopener noreferrer"><strong>Nytro Documentation Site</strong></a> (includes 1-click AI agent prompts, Excalidraw-style architecture diagrams, and multi-OS instructions).

### 1. Your First Verified Function (Zero External Dependencies)

Save as `scale.py` and run `python3 scale.py`:

```python
from array import array
from nytro import MutSlice, Slice, f32, i64, prange, requires, verified


@verified(backend="c")
def scale(x: Slice[f32], out: MutSlice[f32], factor: f32) -> i64:
    requires(len(x) >= 1)
    requires(len(out) == len(x))
    n: i64 = len(x)
    for i in prange(0, n):
        out[i] = x[i] * factor
    return n


if __name__ == "__main__":
    x = array("f", [1.0, -2.0, 3.5])
    out = array("f", [0.0]) * len(x)
    scale(x, out, 2.0)
    print(out.tolist())  # [2.0, -4.0, 7.0]
```

**Try breaking it:** change `out = array("f", [0.0]) * 2` and run again. Nytro raises a `ValueError` before touching memory.

**Audit the proof independently:**

```bash
nytro verify scale.py --out-dir build
nytro-check build/scale.pyrcert --pyvir build/scale.pyvir
nytro build scale.py --backend c --out-dir build   # or --backend metal / --backend cuda
```

### 2. Drop-In Examples (Finance, PyTorch, Local LLMs, Polars/DuckDB)

<details>
<summary><strong>Quant &amp; FinTech: Fixed-Point VWAP, Black-Scholes &amp; Pre-Trade Risk</strong> (<code>pip install 'nytro[numpy]'</code>)</summary>

```python
from nytro.stdlib import finance, risk

vwap = finance.vwap([10000, 10050, 9990], [100, 50, 200])
px, delta, vega = finance.black_scholes_call(100.0, 105.0, 0.05, 0.5, 0.25)
var99, cvar99 = risk.monte_carlo_var_cvar(100.0, 0.05, 0.20, 1/252, n_paths=1_000_000, alpha=0.99)
```

</details>

<details>
<summary><strong>PyTorch &amp; HuggingFace: Swap Layers in 1 Line</strong> (<code>pip install 'nytro[torch]'</code>)</summary>

```python
import nytro
from nytro.torch_nn import VerifiedCutCrossEntropy, VerifiedGRPOLoss, VerifiedDPOLoss

# 1-line verified fine-tuning & RLVR hardener (RMSNorm + SwiGLU fwd/bwd + Cut Cross-Entropy)
report = nytro.patch_training(hf_model, backend="auto")

# Zero-[N, V]-logit Cut Cross-Entropy & NaN-proof GRPO / DPO losses (0 torch.compile graph breaks!)
criterion = VerifiedCutCrossEntropy(ignore_index=-100, backend="auto")
loss = criterion(hidden_states, hf_model.lm_head.weight, targets)
grpo_loss, mean_kl = VerifiedGRPOLoss()(policy_logp, old_logp, ref_logp, advantages, mask)
```

</details>

<details>
<summary><strong>Local LLM Serving: OpenAI-Compatible Server</strong> (<code>pip install 'nytro[llm]'</code>)</summary>

```bash
nytro-serve ./Llama-3.2-1B-Instruct-Q4_0.gguf --host 127.0.0.1 --port 8080 --slots 4 --backend auto
```

</details>

<details>
<summary><strong>Polars, DuckDB &amp; Apache Arrow UDFs</strong> (<code>pip install 'nytro[numpy]' pyarrow</code>)</summary>

```python
from nytro.arrow_udf import polars_map_batches, register_duckdb_udf
from nytro.stdlib import data

register_duckdb_udf(con, "clean_zscore", data.nullable_zscore, return_type="DOUBLE")
```

</details>

---

## Documentation Map

Visit the <a href="https://nytro.openlumeo.com/docs" target="_blank" rel="noopener noreferrer"><strong>Hosted Docs Site (nytro.openlumeo.com/docs)</strong></a> or browse Markdown directly in [`docs/`](docs/):

| Section | Links |
|---|---|
| **Start Here** | <a href="https://nytro.openlumeo.com/docs" target="_blank" rel="noopener noreferrer">What is Nytro?</a> · <a href="https://nytro.openlumeo.com/docs/install" target="_blank" rel="noopener noreferrer">Install &amp; Agent Setup</a> · <a href="https://nytro.openlumeo.com/docs/first-function" target="_blank" rel="noopener noreferrer">Your First Verified Function</a> |
| **Learn** | <a href="https://nytro.openlumeo.com/docs/safe-functions" target="_blank" rel="noopener noreferrer">How Nytro Proves Safety</a> · <a href="https://nytro.openlumeo.com/docs/errors" target="_blank" rel="noopener noreferrer">Catch &amp; Fix Bugs Live</a> · <a href="https://nytro.openlumeo.com/docs/speed" target="_blank" rel="noopener noreferrer">Unlock C++ &amp; GPU Speed</a> |
| **Cookbooks** | <a href="https://nytro.openlumeo.com/docs/finance" target="_blank" rel="noopener noreferrer">Quant &amp; FinTech</a> · <a href="https://nytro.openlumeo.com/docs/ai-models" target="_blank" rel="noopener noreferrer">ML &amp; AI Systems</a> · <a href="https://nytro.openlumeo.com/docs/security" target="_blank" rel="noopener noreferrer">Backend &amp; Security</a> · <a href="https://nytro.openlumeo.com/docs/data" target="_blank" rel="noopener noreferrer">Data &amp; Analytics</a> · <a href="https://nytro.openlumeo.com/docs/ai-coding" target="_blank" rel="noopener noreferrer">AI Agents &amp; CI</a> |
| **Reference** | <a href="https://nytro.openlumeo.com/docs/types" target="_blank" rel="noopener noreferrer">Types &amp; Contracts</a> · <a href="https://nytro.openlumeo.com/docs/commands" target="_blank" rel="noopener noreferrer">CLI Commands</a> · <a href="https://nytro.openlumeo.com/docs/safety-rules" target="_blank" rel="noopener noreferrer">All 22 Safety Rules</a> · <a href="https://nytro.openlumeo.com/docs/limits" target="_blank" rel="noopener noreferrer">Trust Boundary</a> · <a href="https://nytro.openlumeo.com/docs/troubleshooting" target="_blank" rel="noopener noreferrer">Troubleshooting</a> |

---

## Honest Trust Boundary

```mermaid
flowchart LR
    Z1["1. Mathematically Proved<br/>22 rules on frozen PyVIR<br/>384 KiB nytro-check + Z3 SMT<br/>Pre-dlopen SHA-256"]
    Z2["2. Differentially Fuzzed + --tv<br/>PyVIR to C11 / Rust / Metal / PTX<br/>4-way fuzzer + C11 Z3 TV<br/>0 spills on ptxas sm_80"]
    Z3["3. Trusted Environment<br/>OS, clang/gcc, GPU driver<br/>HTTP/SSE server shell<br/>Surrounding Python code"]
    Z1 --> Z2 --> Z3

    style Z1 fill:#e7f6ed,stroke:#0e6a47,color:#0b5237
    style Z2 fill:#fef6e4,stroke:#b45309,color:#92400e
    style Z3 fill:#f3f6f3,stroke:#52605a,color:#1f2823
```

See [`docs/verification_model.md`](docs/verification_model.md) and [`SECURITY.md`](SECURITY.md) for full details.

---

## Downloads & Standalone Artifacts (`v4.1.0`)

Prebuilt wheels, the standalone 384 KiB `nytro-check` binary (no Python required), Homebrew CLI tarballs (`nytro` + `nytro-check` + `nytro-mcp`), the VS Code/Cursor `.vsix` extension, CycloneDX SBOM, and `SHA256SUMS.txt` are published on <a href="https://github.com/openlumeo/nytro/releases/tag/v4.1.0" target="_blank" rel="noopener noreferrer"><strong>GitHub Releases</strong></a> and <a href="https://pypi.org/project/nytro/" target="_blank" rel="noopener noreferrer"><strong>PyPI</strong></a> (OIDC Trusted Publishing + PEP 740 attestations):

| Artifact | Platform | Link |
|---|---|---|
| Python Wheel (`.whl`) | macOS Apple Silicon (`arm64`) | <a href="https://github.com/openlumeo/nytro/releases/download/v4.1.0/nytro-4.1.0-py3-none-macosx_11_0_arm64.whl" target="_blank" rel="noopener noreferrer">Download</a> |
| Python Wheel (`.whl`) | Linux `x86_64` (`manylinux_2_28`) | <a href="https://github.com/openlumeo/nytro/releases/download/v4.1.0/nytro-4.1.0-py3-none-manylinux_2_28_x86_64.whl" target="_blank" rel="noopener noreferrer">Download</a> |
| Python Wheel (`.whl`) | Linux `ARM64` (`manylinux_2_28`) | <a href="https://github.com/openlumeo/nytro/releases/download/v4.1.0/nytro-4.1.0-py3-none-manylinux_2_28_aarch64.whl" target="_blank" rel="noopener noreferrer">Download</a> |
| Homebrew CLI Tarballs (`.tar.gz`) | macOS `arm64` / Linux `x86_64` & `arm64` | <a href="https://github.com/openlumeo/nytro/releases/tag/v4.1.0" target="_blank" rel="noopener noreferrer">Release Assets</a> |
| Standalone `nytro-check` | macOS `arm64` / Linux `x86_64` & `arm64` | <a href="https://github.com/openlumeo/nytro/releases/tag/v4.1.0" target="_blank" rel="noopener noreferrer">Release Assets</a> |
| VS Code / Cursor Extension | `.vsix` (`nytro lsp`) | <a href="https://github.com/openlumeo/nytro/releases/download/v4.1.0/nytro-vscode-4.1.0.vsix" target="_blank" rel="noopener noreferrer">Download</a> |
| Source Tarball &amp; Checksums | PEP 625 `.tar.gz` + `SHA256SUMS.txt` | <a href="https://github.com/openlumeo/nytro/releases/download/v4.1.0/SHA256SUMS.txt" target="_blank" rel="noopener noreferrer">SHA256SUMS</a> |

---

## Repository Map

| Path | Responsibility |
|---|---|
| [`crates/nytro-checker`](crates/nytro-checker) | Zero-dependency independent TCB (`nytro-check`, 7,621 LOC): SHA-256 `PyVIR` binding, lockstep 22-rule witness auditor, `--tv` translation validation, external Z3/cvc5 runner |
| [`crates/nytro-runtime`](crates/nytro-runtime) | Minimal No-GIL runtime (510 LOC): 64-shard Active Borrow Interval Registry (`3.13t`), N-D strided injectivity guard, persistent `pthread` pool |
| [`crates/nytro-cli`](crates/nytro-cli) | Compiler frontend, AEgraph, Tier-0 + Z3 `QF_NIA` verifier, safe `PyVIR` VM oracle, C11/Rust/Metal/CUDA PTX 8.0 codegen, `nytro lsp`, `nytro-mcp`, `nytro fix` |
| [`python/nytro`](python/nytro) | Zero-dep Python API (`@verified`, `@verified_udf`, `cce.py`, `training.py`, `mlx_bridge.py`, `stdlib/{ml,finance,risk,codecs,crypto,data}`, `torch_nn`, `arrow_udf`, `llm/` incl. `gguf_export.py`, `serve.py`) |
| [`packaging/homebrew`](packaging/homebrew) | Standalone Homebrew tap formula (`nytro.rb`) for zero-dep `nytro`, `nytro-check`, and `nytro-mcp` binaries |
| [`packages/`](packages) | Optional satellite wheels: [`nytro-vllm`](packages/nytro-vllm) (`No-Proof-No-Register`) and [`langchain-nytro`](packages/langchain-nytro) (`No-Proof-No-Tool`) |
| [`examples/`](examples) | Standalone verified kernels (finance, ML/LLM, DEFLATE/LZ4/UTF-8, constant-time crypto, Arrow UDFs) |
| [`notebooks/`](notebooks) | 5 one-click Google Colab & Apple Silicon interactive notebooks across all 5 user personas |
| [`benchmarks/`](benchmarks) | Full verification & security test suites, gate-teeth suite (`test_gate_teeth.py`), and SHA-256 hardware baseline receipts |
| [`scripts/`](scripts) | CI runner (`run_ci.py`), receipt-locked doc verifier (`sync_docs_numbers.py`), import-boundary linter, wheel/sdist/checker builders |
| [`docs/`](docs) | In-repo Markdown guides, cookbooks, benchmarks, and API reference |

---

## Building from Source & Running Tests

Requires Git, Python 3.9+, Rust 1.88+, and a C11 compiler (`clang` or `gcc`):

```bash
git clone https://github.com/openlumeo/nytro.git
cd nytro
python3 -m venv .venv && source .venv/bin/activate
python3 scripts/build_wheel.py --portable
python3 -m pip install dist/nytro-*.whl
nytro doctor
```

Run the full verification, Z3, gate-teeth, and receipt-sync checks locally:

```bash
python3 scripts/run_ci.py                                # Full multi-stage CI suite
python3 benchmarks/test_v19_smt_cuda.py --require-smt    # Live Z3 SMT closure across all modules
python3 benchmarks/test_gate_teeth.py                    # Proves every gate fails on bad inputs
python3 scripts/sync_docs_numbers.py --check             # SHA-256 receipt & version lockstep check
python3 scripts/check_import_boundaries.py               # AST architecture boundary check
```

---

## Contributing, Reporting Issues & Security

We warmly welcome bug reports, new verified stdlib kernels, benchmark reproductions, and docs improvements!

- **How to contribute:** Read [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) before opening a PR (changes to `crates/nytro-checker` require TCB review per `CODEOWNERS`).
- **Report a bug or request a feature:** <a href="https://github.com/openlumeo/nytro/issues/new" target="_blank" rel="noopener noreferrer"><strong>Open a GitHub Issue</strong></a> (include your minimal snippet, backend, and the output of `nytro doctor`).
- **Report a security vulnerability:** Please do **not** open a public issue. Follow our private disclosure process in [`SECURITY.md`](SECURITY.md) or email <a href="mailto:info@openlumeo.com" target="_blank" rel="noopener noreferrer">`info@openlumeo.com`</a>.
- **Community & history:** <a href="https://discord.gg/tBz9fPC3V" target="_blank" rel="noopener noreferrer">Join Discord</a> · [`CHANGELOG.md`](CHANGELOG.md) · [`PRD.md`](PRD.md)

---

## License

Nytro is licensed under the **[Nytro Non-Commercial Research License (v1.0)](LICENSE)**:

- **Research & Non-Commercial Use (Free):** Free to use, study, modify, benchmark, and reproduce for non-commercial academic, educational, personal, and research purposes.
- **Commercial Use (Permission / License Required):** Any commercial activity (including production or business deployment, trading/fintech production use, SaaS/hosted offerings, commercial product integration, or commercial redistribution) requires prior written permission and a commercial license from OpenLumeo. Please contact <a href="mailto:info@openlumeo.com" target="_blank" rel="noopener noreferrer"><strong>`info@openlumeo.com`</strong></a> for commercial licensing.

---

## More from OpenLumeo

| [![India Gate, New Delhi](assets/nytro/open-books.svg)](https://books.openlumeo.com/) | [![Gateway of India, Mumbai](assets/nytro/office.svg)](https://openlumeo.com/blogs/introducing-lumeo-office) | [![Virupaksha gopuram, Hampi](assets/nytro/folio.svg)](https://openlumeo.com/blogs/folio-1-nano) |
|---|---|---|
| **<a href="https://books.openlumeo.com/" target="_blank" rel="noopener noreferrer">Open Books</a>** | **<a href="https://openlumeo.com/blogs/introducing-lumeo-office" target="_blank" rel="noopener noreferrer">Lumeo Office</a>** | **<a href="https://openlumeo.com/blogs/folio-1-nano" target="_blank" rel="noopener noreferrer">Folio 1 Nano</a>** |
| Check financial files against their totals. | Work with documents, spreadsheets and slides. | Classify tax documents locally. |
| <a href="https://books.openlumeo.com/docs" target="_blank" rel="noopener noreferrer">Docs</a> · <a href="https://github.com/openlumeo/OpenBooks" target="_blank" rel="noopener noreferrer">GitHub</a> | <a href="https://github.com/openlumeo/lumeo-docx" target="_blank" rel="noopener noreferrer">Word</a> · <a href="https://github.com/openlumeo/lumeo-xlsx" target="_blank" rel="noopener noreferrer">Excel</a> · <a href="https://github.com/openlumeo/lumeo-pptx" target="_blank" rel="noopener noreferrer">PowerPoint</a> | <a href="https://huggingface.co/open-lumeo/folio-1-nano" target="_blank" rel="noopener noreferrer">Hugging Face</a> · <a href="https://github.com/openlumeo/folio-1-nano" target="_blank" rel="noopener noreferrer">GitHub</a> |

---

<p align="center">
  <a href="https://openlumeo.com/" target="_blank" rel="noopener noreferrer"><strong>OpenLumeo</strong></a> ·
  <a href="https://openlumeo.com/research" target="_blank" rel="noopener noreferrer">Research</a> ·
  <a href="https://openlumeo.com/products" target="_blank" rel="noopener noreferrer">Products</a> ·
  <a href="https://openlumeo.com/blogs" target="_blank" rel="noopener noreferrer">Writing</a> ·
  <a href="https://github.com/openlumeo" target="_blank" rel="noopener noreferrer">GitHub</a>
</p>
