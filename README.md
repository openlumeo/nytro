<h1 align="center">
  <a href="https://nytro.openlumeo.com/" target="_blank" rel="noopener noreferrer">
    <img src="assets/nytro/nytro-banner-light.png" width="100%" alt="Nytro by OpenLumeo · Fast Python, proven safe.">
  </a>
</h1>

<p align="center">
  <strong>Nytro (<code>v4.5.0</code>) compiles Python to native C11, Apple Metal, and zero-SDK NVIDIA PTX GPU speed, mathematically proven safe before it runs.</strong><br>
  Dual-licensed Apache-2.0 OR MIT · Zero external Rust crates · Zero CUDA SDK · Zero runtime Python dependencies · Prebuilt AOT CPU + PTX stdlib wheels
</p>

<p align="center">
  <a href="https://pypi.org/project/nytro/" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/pypi/v/nytro?label=PyPI&color=0e6a47" alt="PyPI version"></a>
  <a href="https://pypi.org/project/nytro/" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/pypi/pyversions/nytro" alt="Supported Python versions"></a>
  <a href="https://github.com/openlumeo/nytro/actions/workflows/ci.yml" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/github/actions/workflow/status/openlumeo/nytro/ci.yml?branch=main&label=CI" alt="CI status"></a>
  <a href="https://github.com/openlumeo/nytro/actions/workflows/integrations.yml" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/github/actions/workflow/status/openlumeo/nytro/integrations.yml?branch=main&label=integrations" alt="Integration tests"></a>
  <a href="#license"><img src="https://img.shields.io/badge/license-Apache--2.0%20OR%20MIT-blue" alt="License: Apache-2.0 OR MIT"></a>
  <a href="https://discord.gg/tBz9fPC3V" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/Discord-Community-5865F2?logo=discord&logoColor=white" alt="Join Discord"></a>
</p>

<p align="center">
  <a href="#what-is-nytro">What is Nytro</a> ·
  <a href="#use-cases">Use Cases</a> ·
  <a href="#contributing">Contributing</a> ·
  <a href="https://nytro.openlumeo.com/docs" target="_blank" rel="noopener noreferrer">Docs</a> ·
  <a href="docs/benchmarks.md">Benchmarks</a> ·
  <a href="https://github.com/openlumeo/nytro/releases" target="_blank" rel="noopener noreferrer">Releases</a>
</p>

---

## What is Nytro?

Nytro is an open-source (`Apache-2.0 OR MIT`) compiler, pre-verified standard library (`nytro.stdlib`), and independent proof auditor (`nytro-check`) for performance-critical Python.

Instead of choosing between slow Python loops and unsafe hand-written C++/CUDA extensions, Nytro enforces **No Proof, No Binary**:

1. **Write typed Python with `@verified` (or drop in `nytro.stdlib`):** Nytro lowers your function to canonical `PyVIR` and proves memory bounds, integer overflow freedom, divide-by-zero safety, finite floating-point math (`FP_FINITE`), loop termination, parallel race freedom, batch invariance, and constant-time crypto using 21 formal rules + live Z3 SMT.
2. **Independent pre-load audit:** Before any compiled binary loads, the isolated `nytro-check` TCB (`~9,100` LOC, zero external crates) verifies its SHA-256-bound proof certificate in `<0.2 ms` and blocks any 1-bit binary tampering before `dlopen`.
3. **Run at native C++ / GPU speed with zero heavy toolchain:** Ships self-contained `abi3` wheels (Python `3.9`–`3.14` + free-threaded No-GIL `3.13t`) with **154 prebuilt AOT `nytro.stdlib` kernels** — requiring **no C compiler, no `rustc`, no NumPy, and no CUDA Toolkit** for stdlib usage.

### Install & Try in 10 Seconds

```bash
pip install nytro
nytro doctor
nytro demo
```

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

x = array("f", [1.0, -2.0, 3.5])
out = array("f", [0.0]) * len(x)
scale(x, out, 2.0)  # [2.0, -4.0, 7.0] — stops cold if len(out) < len(x)
```

---

## Use Cases

| Use Case | What Nytro Replaces & Delivers | Try / Learn More |
| :--- | :--- | :--- |
| **Multimodal & LLM Serving (`vllm` / `vllm-omni`)** | Zero-intermediate vision/audio host ingress & egress (`RGBA`/NV12/Qwen-VL/EXIF Lanczos, Whisper mixed-radix `rfft400`, Kaldi FBank+LFR+CMVN, 65,536/65,536-exact G.711 u-law/A-law, 4-mode PCM16, `[0,1]`+`rint` GBR video export), zero-Numba `ngram_lookup`, MRv2 `kv_slot_gather_i64`, `per_span` AV scan, FP8/INT8 host quant, and zero-`nvcc` PTX 8.0 reductions (`__dlpack__` + `torch.compile(fullgraph=True)`). | [`docs/benchmarks.md`](docs/benchmarks.md) · [Colab Quickstart](notebooks/01_nytro_60s_quickstart_and_tamper_demo.ipynb) |
| **GPU ML Kernels & Fine-Tuning / RLVR** | Pure-Python `@verified(backend="cuda" \| "metal")` kernels: zero-SDK Ada `sm_89` FP8 Tensor Core GEMM (`1.04x` cuBLASLt), Tensor Core FlashAttention-2 Fwd+Bwd (`nytro.flash_attn`), Cut Cross-Entropy (`256,000x` less logit VRAM), NaN-proof `GRPO`/`DPO` losses, and 1-line `nytro.patch_training(model)`. | [GPU CUDA PTX Notebook](notebooks/03_gpu_cuda_ptx_beat_pytorch_zero_sdk.ipynb) · <a href="https://nytro.openlumeo.com/docs/ai-models" target="_blank" rel="noopener noreferrer">ML Docs</a> |
| **Quant & FinTech** | Fixed-point `i128`-overflow-proved VWAP, order-book matching, Black-Scholes & Monte Carlo VaR/CVaR, `--strict-fp` cross-platform determinism, and SR 11-7 proof audit dossiers (`nytro audit-report`). | [Quant & SR 11-7 Notebook](notebooks/02_quant_fintech_vwap_risk_and_sr11_7_audit.ipynb) · <a href="https://nytro.openlumeo.com/docs/finance" target="_blank" rel="noopener noreferrer">Quant Docs</a> |
| **Backend, Parsers & Security** | Bounds- and termination-proved binary codecs (`crc32`, `adler32`, HW `sha256`, SIMD `xxh3_128`, UTF-8 validator, DEFLATE/LZ4, Ryu JSON formatting), `RULE CONSTANT_TIME` crypto, and cross-platform PEP 740 `nytro.load_verified_bundle()`. | [Security & Codecs Notebook](notebooks/04_backend_security_codecs_and_constant_time.ipynb) · <a href="https://nytro.openlumeo.com/docs/security" target="_blank" rel="noopener noreferrer">Security Docs</a> |
| **Data Pipelines & AI Coding Agents** | Zero-copy Apache Arrow / Polars / DuckDB `@verified_udf` kernels plus built-in `nytro-mcp` (`claude mcp add nytro -- nytro-mcp`) and `nytro lsp` returning `<20 ms` Z3 counterexamples and 1-click fixes. | [Arrow UDF & MCP Notebook](notebooks/05_data_arrow_polars_duckdb_and_mcp_agents.ipynb) · <a href="https://nytro.openlumeo.com/docs/data" target="_blank" rel="noopener noreferrer">Data Docs</a> |

### Receipt-Locked Local LLM Decode (Apple M3 Pro Metal)

Verified automatically in CI against SHA-256-pinned hardware receipts ([`benchmarks/baselines/m3_pro_v270_baseline.json`](benchmarks/baselines/m3_pro_v270_baseline.json), `0` fallbacks; full Apple M3 Pro, NVIDIA L4 `sm_89`, and A100 tables live in [`docs/benchmarks.md`](docs/benchmarks.md)):

| Model (Q4_0 + Q6_K) | Batch 1 (tok/s) | Batch 4 (tok/s) | Batch 8 (tok/s) | Fallbacks |
|---|---:|---:|---:|---:|
| **Llama-3.2 1B Instruct** | **124.71** | **277.02** | **418.91** | `0` |
| **Llama-3.1 8B Instruct** | **25.61** | **57.20** | **97.17** | `0` |

---

## Contributing

We welcome bug reports, new verified `nytro.stdlib` kernels, benchmark reproductions, and documentation improvements!

### Build & Test Locally

Requires Git, Python `3.9+`, Rust `1.88+`, and a C11 compiler (`clang` or `gcc`):

```bash
git clone https://github.com/openlumeo/nytro.git
cd nytro
python3 -m venv .venv && source .venv/bin/activate
python3 scripts/build_wheel.py --portable --prebuild-stdlib
python3 -m pip install dist/nytro-*.whl
nytro doctor
```

Run verification suites before opening a PR:

```bash
cargo test --workspace --locked
python3 scripts/run_ci.py
python3 scripts/sync_docs_numbers.py --check
python3 scripts/check_import_boundaries.py
python3 benchmarks/test_gate_teeth.py
```

### Guidelines & Community

- **Pull Requests:** Read [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) first (changes to `crates/nytro-checker` require TCB review per `CODEOWNERS`).
- **Issues & Feature Requests:** [Open a GitHub Issue](https://github.com/openlumeo/nytro/issues/new) with your minimal reproducer, backend, and `nytro doctor` output.
- **Security Disclosures:** Follow [`SECURITY.md`](SECURITY.md) or email [`info@openlumeo.com`](mailto:info@openlumeo.com) (do not open a public issue for vulnerabilities).
- **Resources:** [Discord Community](https://discord.gg/tBz9fPC3V) · [Hosted Docs](https://nytro.openlumeo.com/docs) · [`CHANGELOG.md`](CHANGELOG.md) · [`docs/verification_model.md`](docs/verification_model.md)

---

## License

Dual-licensed under your choice of the **[Apache License 2.0](LICENSE-APACHE)** or the **[MIT License](LICENSE-MIT)** ([`LICENSE`](LICENSE)).

<p align="center">
  <a href="https://openlumeo.com/" target="_blank" rel="noopener noreferrer"><strong>OpenLumeo</strong></a> ·
  <a href="https://nytro.openlumeo.com/" target="_blank" rel="noopener noreferrer">Nytro</a> ·
  <a href="https://nytro.openlumeo.com/docs" target="_blank" rel="noopener noreferrer">Docs</a> ·
  <a href="https://github.com/openlumeo/nytro" target="_blank" rel="noopener noreferrer">GitHub</a>
</p>
