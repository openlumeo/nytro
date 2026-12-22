# `pyrattle` (`v2.13.0`) — Formally Verified Everyday Python

> **Native C11 / Apple Metal / NVIDIA CUDA PTX speed from everyday Python — mathematically proved safe on a frozen IR (`PyVIR`) and checked by a zero-dependency Trusted Computing Base (`pyrattle-check`).**

`pyrattle` compiles a typed `@verified` Python subset into bounds-elided, multi-core CPU (`C11`/`Rust`) and GPU (`Metal` / zero-CUDA-SDK dynamic `libcuda` PTX 8.0) `abi3` native extensions — with **zero external Rust crate dependencies**, **zero required Python runtime dependencies**, and **no `rustc` required on end-user machines** (`~2.2 MiB` self-contained PEP 427 wheel).

- **No proof, no run:** Every kernel ships with a SHA-256-bound `.pyrcert` certificate independently audited by `pyrattle-check` (+ optional live external Z3 `QF_NIA` SMT closure and TCB-bound `PyVIR → C11` translation validation).
- **Zero-copy No-GIL safety:** Sharded `[lo, hi)` Active Borrow Registry traps buffer aliasing before CPU or GPU dispatch across PEP 3118, NumPy, PyTorch DLPack, and Apache Arrow C Data Interface.
- **Full-stack verified LLM serving:** Built-in zero-dependency GGUF loader (`Q4_0`, `Q4_K`, `Q6_K`, `Q8_0`, `F16`, `F32`), OpenAI-compatible `pyrattle-serve` (`--backend metal | cuda | c | auto`), continuous batching, Adaptive-K speculation, and `OECP-1.0` endpoints.

---

## 30-Second Quick Start

### 1. Install & Check Your Host

```bash
pip install pyrattle          # or build locally: python3 scripts/build_wheel.py --portable
pyrattle doctor               # checks C11/Metal/CUDA/Z3 capabilities
```

### 2. Write a Formally Verified Native Kernel in Everyday Python

```python
import numpy as np
import pyrattle
from pyrattle import verified, requires, ensures, prange, Slice, MutSlice, f32, i64

@verified
def rmsnorm_vec(x: Slice[f32], w: Slice[f32], out: MutSlice[f32], eps: f32) -> i64:
    requires(len(x) >= 1)
    requires(len(w) == len(x))
    requires(len(out) == len(x))
    requires(eps > f32(0.0))

    n: i64 = len(x)
    ss: f32 = f32(0.0)
    for i in range(0, n):
        ss = ss + x[i] * x[i]
    inv: f32 = f32(1.0) / sqrt(ss / f32(n) + eps)
    for i in prange(0, n):
        out[i] = x[i] * inv * w[i]
    return n
```

```bash
pyrattle build my_kernel.py --backend metal --out-dir build   # or --backend c / --backend cuda
pyrattle-check build/my_kernel.pyrcert --pyvir build/my_kernel.pyvir
pyrattle fix broken_kernel.py --apply                          # Z3 counterexample + 1-click repair
```

### 3. Serve Any Local GGUF Model on Mac (Metal) or Linux (NVIDIA CUDA)

```bash
# Auto-detects Apple Silicon Metal or NVIDIA libcuda (zero CUDA SDK required)
pyrattle-serve Qwen2.5-1.5B-Instruct-Q4_K_M.gguf --port 8080 --slots 4 --backend auto
# Every HTTP response carries X-PyRattle-Backend & X-PyRattle-Proof-SHA256 attestation headers!
```

---

## Live Measured Hardware Benchmarks (SHA-256 Receipt-Locked)

All numbers below are pinned to raw hardware JSON receipts in [`benchmarks/baselines/`](benchmarks/baselines/) and automatically verified against this `README.md` in CI by [`scripts/sync_docs_numbers.py --check`](scripts/sync_docs_numbers.py).

> **Scope honesty:** Memory safety, integer/float bounds, `FP_FINITE`, termination (`WHILE_TERM`), and `PAR_RACE_FREE` are **proved on frozen `PyVIR`** and independently checked by `pyrattle-check` + Z3 (`28/28` modules, `2,033` obligations, `1,128/1,128` VCs `unsat` on both macOS Z3 `5.5.0` and Ubuntu 24.04 Z3 `4.8.12`). GPU/C11 lowering is differential-fuzzed 4-way against the `PyVIR` VM oracle, with TCB-bound `PyVIR → C11` translation validation (`pyrattle-check --tv`).

### Verified LLM Serving — Apple M3 Pro (Metal) vs. NVIDIA L4 (`--backend cuda` PTX 8.0)

| Hardware & Backend | Model & Checkpoint Type | Quant | `B=1` Decode | `B=4` Batched | `B=8` Batched | GPU Kernels / Step | Fallbacks |
|---|---|---|---:|---:|---:|---:|---:|
| **NVIDIA L4** (`sm_89`, 24 GB, 300 GB/s) | **Real HF `Qwen2.5-7B-Instruct`** (`Q4_K_M`, 4.03 GB, `V=152K`) | `Q4_K + Q6_K` | **32.97 tok/s** (`34.80` `q8_0` KV) | **76.15 tok/s** (`2.86e-5` err) | **88.20 tok/s** | `478` PTX (`0` spills) | **`0`** |
| **NVIDIA L4** (`sm_89`, 24 GB, 300 GB/s) | **Real HF `Qwen2.5-1.5B-Instruct`** (`Q4_K_M`, 0.81 GB, `V=152K`) | `Q4_K + Q6_K` | **105.84–117.64 tok/s** (`169.64` prefill) | **283.70 tok/s** (`1.00e-5` err) | **324.08 tok/s** | `478` PTX (`0` spills) | **`0`** |
| **NVIDIA L4** (`sm_89`, 24 GB, 300 GB/s) | Llama-3.2 1B *(pre-packed synthetic `Q4_0`, `V=128K`)* | `Q4_0` | **251.10 tok/s** (`3.98 ms`) | **622.91 tok/s** | **694.99 tok/s** | `162` PTX | **`0`** |
| **NVIDIA L4** (`sm_89`, 24 GB, 300 GB/s) | Llama-3.1 8B *(pre-packed synthetic `Q4_0`, `V=128K`)* | `Q4_0` | **51.28 tok/s** (`70.6%` peak BW) | **120.42 tok/s** | **131.95 tok/s** | `322` PTX | **`0`** |
| **Apple M3 Pro** (150 GB/s unified) | **Real Meta `Llama-3.2-1B-Instruct`** (`0.78 GB`, `V=128K`) | `Q4_0 + Q6_K` | **124.71 tok/s** (`476.5` prefill) | **277.02 tok/s** | **418.91 tok/s** | `162` Metal | **`0`** |
| **Apple M3 Pro** (150 GB/s unified) | **Real Meta `Llama-3.1-8B-Instruct`** (`4.39 GB`, `V=128K`) | `Q4_0 + Q6_K` | **25.61 tok/s** (`74.9%` peak BW) | **57.20 tok/s** | **97.17 tok/s** | `322` Metal | **`0`** |
| **Apple M3 Pro** (150 GB/s unified) | **Real HF `Qwen2.5-1.5B-Instruct`** (`1.07 GB`, `V=152K`) | `Q4_K + Q6_K` | **61.1 tok/s** (`137.2` prefill) | — | — | `808` pinned | **`0`** |

- **NVIDIA L4 fused microbenchmark:** `q4_0_gate_up_swiglu` `[14336×4096]` achieves **`250.2 GB/s`** (`264.4 µs`, `83.4%` of L4 peak, **`3.26×`** faster than PyTorch `2.14.1+cu130` CUDA `fp16` `862.4 µs`).
- **Live NVIDIA L4 real-GGUF verification:** Both `Qwen2.5-1.5B-Instruct-Q4_K_M.gguf` (`17+25 => '42'`) and `Qwen2.5-7B-Instruct-Q4_K_M.gguf` (`37*12 => '444'`, `3.76×` smaller `q8_0` KV cache at `34.80 tok/s` with `16/16` exact greedy parity) pass live `pyrattle-serve --backend cuda` (`X-PyRattle-Backend: cuda`, `0` CPU fallbacks) with **30/30** strict-ASCII verified LLM PTX kernels (now including fused `Q4_K` QKV & SwiGLU on both Metal and CUDA PTX) + declarative `Qwen3`, `Gemma-2/3`, and `Mixtral`/`Qwen-MoE` architecture specs.

### Everyday Python Domains (Apple M3 Pro, Formally Proved on `PyVIR`)

| Persona / Domain | Workload | Measured Speed | Proof Guarantee |
|---|---|---:|---|
| **ML / PyTorch** | `pyrattle.torch_nn` (`RMSNorm`, `GELU`, `LogSoftmax`, `FA2`) + `patch_huggingface` | Beats PyTorch 2.16 CPU/Metal on **5/5 ops** (`0` `torch.compile` graph breaks) | `BOUNDS`, `PAR_RACE_FREE`, `FP_FINITE`, `No-Proof-No-Op` |
| **Quant / FinTech** | Order-Book Matching, 100K-Tick VWAP, Bounded-`exp` Black-Scholes | **182.4M fills/s** (`73.3×` Python), `Slice[Struct]` zero-copy NumPy | `OVERFLOW_INT`, `WHILE_TERM`, `FP_FINITE` |
| **Data / Analytics** | `@verified_udf` over zero-copy Apache Arrow (`PyArrow` / `Polars` / `DuckDB`) | **57.5×** speedup on 100K-row nullable z-score UDF | `BOUNDS`, nullable validity + offset proofs |
| **Security / Codecs** | Full RFC 1951 Dynamic-Huffman `zlib`/`gzip`, LZ4, RFC 3629 UTF-8, JSON, Protobuf | **18.16 GB/s** LZ4 (`1,305×` Python), **177.6 MiB/s** `zlib`/`gzip`, **2.96 GB/s** UTF-8 | `WHILE_TERM`, `LocalArray` bounds, `66/66` zip-bombs rejected |
| **AI Agents & IDE** | `pyrattle lsp` (VS Code) + `pyrattle-mcp` + `pyrattle fix` | Live Z3 `(get-model)` concrete counterexamples + 1-click CEGIS repair | `pyrattle-check` gate + `SpecFreeze` + default-deny `ApprovalGate` |

---

## Documentation & Cookbooks

| Guide | What You'll Learn |
|---|---|
| [Quickstart](docs/quickstart.md) | Install, first `@verified` kernel, `pyrattle doctor`, and TCB audit |
| [Verification Model](docs/verification_model.md) | Frozen `PyVIR`, 21 proof rules, `pyrattle-check` TCB, Z3 `QF_NIA`, and `PyVIR → C11` TV |
| [Reproducible Benchmarks](docs/benchmarks.md) | 1-command `scripts/bench_compare_engines.py` harness & SHA-256 hardware receipts |
| [PyTorch & LLM Serving](docs/pytorch_and_llm.md) | `pyrattle.torch_nn`, `patch_huggingface`, `pyrattle.llm`, `pyrattle-serve`, Metal & CUDA PTX |
| [ML Cookbook](docs/cookbook_ml.md) | Custom FlashAttention-2, quantized GEMV/GEMM, and QLoRA |
| [Quant & Finance Cookbook](docs/cookbook_quant.md) | Fixed-point `i64` VWAP, `Slice[Struct]` order books, `finite(x)` Black-Scholes |
| [Data & Arrow UDF Cookbook](docs/cookbook_data.md) | Zero-copy `@verified_udf` for PyArrow, Polars, and DuckDB |
| [Security & Codecs Cookbook](docs/cookbook_security.md) | `LocalArray[T, N]`, `@verified_struct`, DEFLATE/`zlib`, LZ4, UTF-8, Protobuf |
| [IDE, LSP & CI Guide](docs/ide_and_ci.md) | `pyrattle lsp`, VS Code extension, `pyrattle-mcp`, `diff-proofs`, GitHub Actions |
| [API Reference](docs/api_reference.md) | Complete Python decorator, type, runtime, and CLI reference |
| [PRD](PRD.md) & [Changelog](CHANGELOG.md) | Full product requirements and complete `v0.16 → v2.13.0` release history |

---

## Workspace Layout

- [`crates/pyrattle-checker`](crates/pyrattle-checker) — Zero-dependency independent TCB (`pyrattle-check`): FIPS 180-4 SHA-256 `PyVIR` binding, lockstep foundational witness binder across all 21 proof rules, `PyVIR → C11` translation validation (`--tv`), and optional external Z3/Lean runners.
- [`crates/pyrattle-runtime`](crates/pyrattle-runtime) — Minimal No-GIL safety runtime: 64-shard `[lo, hi)` Active Borrow Registry + N-D strided self-aliasing guard + persistent POSIX `pthread` work-stealing pool.
- [`crates/pyrattle-cli`](crates/pyrattle-cli) — Compiler (`frontend`, `pyvir`, certifying `aegraph`, Tier-0 Flux + Tier-1 Z3 `QF_NIA` verifier, safe `vm` oracle, C11/Rust/Metal/CUDA PTX 8.0/CPython `abi3` codegen, `pyrattle-mcp`, `pyrattle lsp`, `pyrattle fix`).
- [`python/pyrattle`](python/pyrattle) — Zero-dep Python frontend (`@verified`, `torch_nn`, `patch_huggingface`, `arrow_udf`, `stdlib`, `llm/`, `serve.py`, `translation_validation.py`, `conformance.py`).
- [`packages/`](packages/) — Zero-core-bloat satellite packages: [`pyrattle-vllm`](packages/pyrattle-vllm) (`No-Proof-No-Register`) and [`langchain-pyrattle`](packages/langchain-pyrattle) (`No-Proof-No-Tool`).
- [`scripts/`](scripts/) & [`benchmarks/`](benchmarks/) — 65-stage CI runner (`scripts/run_ci.py`), reproducible engine/op comparison harness (`scripts/bench_compare_engines.py`), receipt-locked docs verifier (`scripts/sync_docs_numbers.py`), AST import-boundary linter (`scripts/check_import_boundaries.py`), PEP 427 wheel / PEP 625 sdist / satellite / standalone `pyrattle-check` tarball / VS Code `.vsix` builders.

---

## Running the Full Test & Verification Suite Locally

```bash
python3 scripts/run_ci.py                                # 60-stage full CI gate
python3 benchmarks/test_v19_smt_cuda.py --require-smt    # 28/28 modules, 1,128/1,128 live Z3 unsat
python3 scripts/sync_docs_numbers.py --check             # SHA-256 hardware receipt lock check
python3 scripts/check_import_boundaries.py               # 5-rule AST architecture boundary check
python3 scripts/build_wheel.py --portable                # ~2.2 MiB zero-rustc platform wheel
python3 scripts/build_sdist.py                           # deterministic PEP 625 sdist
python3 scripts/build_checker_dist.py                    # standalone pyrattle-check auditor tarball
```

---

## Supply Chain Security & Artifact Verification

Every tagged release via [`.github/workflows/release.yml`](.github/workflows/release.yml) publishes deterministic `macosx_arm64` + `manylinux_2_28` wheels, sdist, standalone `pyrattle-check` tarball, `SHA256SUMS.txt`, CycloneDX `sbom.json`, `PROVENANCE.txt`, and PyPI PEP 740 OIDC attestations:

```bash
sha256sum -c SHA256SUMS.txt
```

See [`SECURITY.md`](SECURITY.md) and [`CONTRIBUTING.md`](CONTRIBUTING.md) for security reporting, TCB review policy (`CODEOWNERS`), and contribution guidelines. Dual-licensed under **Apache-2.0 OR MIT** ([`LICENSE`](LICENSE)).
