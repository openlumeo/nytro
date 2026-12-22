# `pyrattle` (`v3.0.0`) — Formally Verified Everyday Python

> **Native C11 / Apple Metal / Rust speed from everyday Python — mathematically proved safe on a frozen IR (`PyVIR`) and checked by a zero-dependency Trusted Computing Base (`pyrattle-check`).**

`pyrattle` compiles a typed `@verified` Python subset into bounds-elided, multi-core CPU (`C11`/`Rust`) and Apple Silicon Metal GPU (`--backend metal`, plus experimental `--backend cuda` PTX) `abi3` native extensions — with **zero external Rust crate dependencies**, **zero required Python runtime dependencies**, and **no `rustc` required on end-user machines** (`~2.3 MiB` self-contained PEP 427 wheel).

- **No proof, no run:** Every kernel ships with a SHA-256-bound `.pyrcert` certificate independently audited by `pyrattle-check` (+ optional live external Z3 `QF_NIA` SMT closure and TCB-bound `PyVIR → C11` translation validation).
- **Zero-copy No-GIL safety:** Sharded `[lo, hi)` Active Borrow Registry traps buffer aliasing before CPU or GPU dispatch across PEP 3118, `array.array`, NumPy, PyTorch DLPack, and Apache Arrow C Data Interface.
- **Full-stack verified LLM serving (optional `pyrattle[llm]`):** Built-in zero-dependency GGUF loader (`Q4_0`, `Q4_K`, `Q6_K`, `Q8_0`, `F16`, `F32`), OpenAI-compatible `pyrattle-serve`, continuous batching, and Adaptive-K speculation.

---

## Trust Boundary: PROVEN vs. Differentially Fuzzed vs. UNVERIFIED

| Layer | Assurance Status | What Is Enforced |
|---|---|---|
| **Frozen `PyVIR` kernel semantics** (`22` proof rules) | **FORMALLY PROVED** | Bounds (`1D`/`2D`/`3D`, `LocalArray`, `DIV_BOUND`, `BOUNDS_SMT`), signed `i64` overflow, shift UB, float domains & `FP_FINITE`, `while` termination (`WHILE_TERM`), parallel/GPU write race freedom (`PAR_RACE_FREE`/`GPU_RACE_FREE`), constant-time secret flow (`CONSTANT_TIME`), postconditions — audited by `pyrattle-check` (`~7.6K` LOC, zero external deps) + optional live Z3 `QF_NIA` replay (`29/29` modules, `2,307` obligations, `1,301/1,301` VCs `unsat`). |
| **`PyVIR → C11 / Rust / Metal / PTX` lowering** | **DIFFERENTIALLY FUZZED** (+ optional `PyVIR → C11` TV) | 4-way differential fuzzing (`PyVIR VM == C11 == Rust == Metal`), zero-warning builds, plus TCB-bound `PyVIR → C11` translation validation (`pyrattle-check --tv`). Not a CompCert-style machine-code proof. |
| **Host seams (`abi3`, Borrow Registry, pre-`dlopen` SHA-256)** | **HARDENED & TESTED** | 64-shard `[lo, hi)` No-GIL borrow registry, pre-`dlopen` `pyrattle-check` + constant-time `.abi3.so.sha256` verification, red-team tested. |
| **Serving shell (HTTP/SSE, scheduler, prefix cache, tokenizer) & `--backend cuda`** | **UNVERIFIED / EXPERIMENTAL** | Property-tested & hardened, but not covered by `.pyrcert`. `--backend cuda` PTX is **experimental** (mock-ABI tested on CI; no NVIDIA GPU hardware in CI). |

---

## 30-Second Quick Start

### 1. Install & Check Your Host (Zero `rustc`, Zero `numpy` Required)

```bash
pip install pyrattle          # or build locally: python3 scripts/build_wheel.py --portable
pyrattle doctor               # checks C11/Metal/CUDA/Z3 capabilities + live self-test
```

### 2. Write & Run a Formally Verified Native Kernel in Everyday Python

Save as `my_kernel.py` and run with `python3 my_kernel.py` (uses Python stdlib `array` only):

```python
import array
from pyrattle import verified, requires, prange, Slice, MutSlice, f32, i64, sqrt

@verified(backend="c")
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

if __name__ == "__main__":
    x = array.array("f", [1.0, 2.0, 3.0, 4.0])
    w = array.array("f", [1.0, 1.0, 1.0, 1.0])
    out = array.array("f", [0.0, 0.0, 0.0, 0.0])
    rmsnorm_vec(x, w, out, 1e-5)
    print("Verified RMSNorm output:", [round(v, 4) for v in out])
```

```bash
pyrattle build my_kernel.py --backend c --out-dir build         # or --backend metal on Apple Silicon
pyrattle-check build/my_kernel.pyrcert --pyvir build/my_kernel.pyvir
pyrattle fix my_kernel.py                                       # dry-run Z3 counterexample + CEGIS repair
```

### 3. Serve Local GGUF Models on Apple Silicon (`pyrattle[llm]`)

```bash
pip install 'pyrattle[llm]'   # installs optional NumPy dependency for GGUF serving
pyrattle-serve Llama-3.2-1B-Instruct-Q4_0.gguf --port 8080 --slots 4 --backend auto
# Every HTTP response carries X-PyRattle-Backend & X-PyRattle-Proof-SHA256 kernel attestation headers
```

---

## Live Measured Hardware Benchmarks (Apple M3 Pro, SHA-256 Receipt-Locked)

All numbers below are pinned to raw hardware JSON receipts in [`benchmarks/baselines/m3_pro_v270_baseline.json`](benchmarks/baselines/m3_pro_v270_baseline.json) and automatically verified against this `README.md` in CI by [`scripts/sync_docs_numbers.py --check`](scripts/sync_docs_numbers.py).

### Verified LLM Serving — Apple M3 Pro (150 GB/s Unified Memory, `--backend metal`)

| Hardware & Backend | Model & Checkpoint Type | Quant | `B=1` Decode | `B=4` Batched | `B=8` Batched | GPU Kernels / Step | Fallbacks |
|---|---|---|---:|---:|---:|---:|---:|
| **Apple M3 Pro** (150 GB/s unified) | **Meta Llama-3.2 1B Instruct** (`0.78 GB`, `V=128K`) | `Q4_0 + Q6_K` | **124.71 tok/s** (`97.4 GB/s`) | **277.02 tok/s** (`3.06e-5` err) | **418.91 tok/s** | `162` Metal (`B>1`) | **`0`** |
| **Apple M3 Pro** (150 GB/s unified) | **Meta Llama-3.1 8B Instruct** (`4.39 GB`, `V=128K`) | `Q4_0 + Q6_K` | **25.61 tok/s** (`112.4 GB/s`, `74.9%` peak BW) | **57.20 tok/s** (`4.29e-5` err) | **97.17 tok/s** | `322` Metal (`B>1`) | **`0`** |
| **Apple M3 Pro** (150 GB/s unified) | **Qwen2.5-1.5B-Instruct** (`1.07 GB`, `V=152K`) | `Q4_K + Q6_K` | **61.1 tok/s** (`137.2` prefill) | — | — | `808` pinned | **`0`** |

> **NVIDIA CUDA (`--backend cuda`) Status — Experimental / Unverified on CI:** `--backend cuda` emits zero-CUDA-SDK PTX 8.0 kernels dynamically loaded via `libcuda` (`30` verified LLM PTX kernels + zero-SDK CUDA Graphs). Because GitHub Actions CI does not provide NVIDIA GPU runners, `--backend cuda` is **experimental** and only mock-ABI validated in CI (`test_v49_nvidia_cuda_l4.py` emits `[SKIP-HW-ABSENT]` on GPU-less hosts). Historical community/Colab L4 JSON snapshots in `benchmarks/baselines/` are **not** CI-verified.

### Everyday Python Domains (Apple M3 Pro, Proved on `PyVIR`)

| Persona / Domain | Workload | Measured Speed (Apple M3 Pro) | Proof Guarantee |
|---|---|---|---|
| **ML / PyTorch** | `pyrattle.torch_nn` + `patch_huggingface` (`scripts/bench_compare_engines.py --ops-only --backend c`) | Beats PyTorch `2.16.0` CPU on **3/4 ops** (`RMSNorm 1.21×`, `SwiGLU 1.21×`, `Logit Softcap 2.03×`; `GeGLU 0.88×`), **`0` `torch.compile` graph breaks** | `BOUNDS`, `PAR_RACE_FREE`, `FP_FINITE`, `No-Proof-No-Op` |
| **Quant / FinTech** | Order-Book Matching, 100K-Tick VWAP, Bounded-`exp` Black-Scholes | **182.4M–241.2M fills/s** (`73×` Python), `45.6 µs` 100K-tick VWAP, `Slice[Struct]` zero-copy NumPy | `OVERFLOW_INT`, `WHILE_TERM`, `FP_FINITE` |
| **Data / Analytics** | `@verified_udf` over zero-copy Apache Arrow (`PyArrow` / `Polars` / `DuckDB`) | **57.5×** speedup on 100K-row nullable z-score UDF (`0.242 ms`) | `BOUNDS`, nullable validity + offset proofs |
| **Security / Codecs** | Full RFC 1951 Dynamic-Huffman `zlib`/`gzip`, LZ4, RFC 3629 UTF-8, JSON, Protobuf, ChaCha20/SHA-256 | **18.16 GB/s** LZ4, **177.6 MiB/s** `zlib`/`gzip`, **2.96 GB/s** UTF-8 | `WHILE_TERM`, `LocalArray` bounds, `CONSTANT_TIME`, `66/66` zip-bombs rejected |
| **AI Agents & IDE** | `pyrattle lsp` (VS Code) + `pyrattle-mcp` + `pyrattle fix` | Live Z3 `(get-model)` concrete counterexamples + CEGIS repair | `pyrattle-check` gate + `SpecFreeze` + default-deny `ApprovalGate` |

---

## Documentation & Cookbooks

| Guide | What You'll Learn |
|---|---|
| [Quickstart](docs/quickstart.md) | Install, first `@verified` kernel, `pyrattle doctor`, and TCB audit |
| [Verification Model](docs/verification_model.md) | Frozen `PyVIR`, 22 proof rules, `pyrattle-check` TCB, Z3 `QF_NIA`, and `PyVIR → C11` TV |
| [Reproducible Benchmarks](docs/benchmarks.md) | 1-command `scripts/bench_compare_engines.py` harness & SHA-256 hardware receipts |
| [PyTorch & LLM Serving](docs/pytorch_and_llm.md) | `pyrattle.torch_nn`, `patch_huggingface`, `pyrattle.llm`, `pyrattle-serve`, Metal & CUDA PTX |
| [ML Cookbook](docs/cookbook_ml.md) | Custom FlashAttention-2, quantized GEMV/GEMM, and QLoRA |
| [Quant & Finance Cookbook](docs/cookbook_quant.md) | Fixed-point `i64` VWAP, `Slice[Struct]` order books, `finite(x)` Black-Scholes |
| [Data & Arrow UDF Cookbook](docs/cookbook_data.md) | Zero-copy `@verified_udf` for PyArrow, Polars, and DuckDB |
| [Security & Codecs Cookbook](docs/cookbook_security.md) | `LocalArray[T, N]`, `@verified_struct`, DEFLATE/`zlib`, LZ4, UTF-8, Protobuf, Constant-Time Crypto |
| [IDE, LSP & CI Guide](docs/ide_and_ci.md) | `pyrattle lsp`, VS Code extension, `pyrattle-mcp`, `diff-proofs`, GitHub Actions |
| [API Reference](docs/api_reference.md) | Complete Python decorator, type, runtime, and CLI reference |
| [PRD](PRD.md) & [Changelog](CHANGELOG.md) | Full product requirements and complete `v0.16 → v3.0.0` release history |

---

## Workspace Layout

- [`crates/pyrattle-checker`](crates/pyrattle-checker) — Zero-dependency independent TCB (`pyrattle-check`, `~7.6K` LOC): FIPS 180-4 SHA-256 `PyVIR` binding, lockstep foundational witness binder across all 22 proof rules, `PyVIR → C11` translation validation (`--tv`), and optional external Z3/Lean runners.
- [`crates/pyrattle-runtime`](crates/pyrattle-runtime) — Minimal No-GIL safety runtime: 64-shard `[lo, hi)` Active Borrow Registry + N-D strided self-aliasing guard + persistent POSIX `pthread` work-stealing pool.
- [`crates/pyrattle-cli`](crates/pyrattle-cli) — Compiler (`frontend`, `pyvir`, certifying `aegraph`, Tier-0 Flux + Tier-1 Z3 `QF_NIA` verifier, safe `vm` oracle, C11/Rust/Metal/CUDA PTX 8.0/CPython `abi3` codegen, `pyrattle-mcp`, `pyrattle lsp`, `pyrattle fix`).
- [`python/pyrattle`](python/pyrattle) — Zero-dep Python frontend (`@verified`, `torch_nn`, `patch_huggingface`, `arrow_udf`, `stdlib`, `llm/`, `serve.py`, `translation_validation.py`, `conformance.py`).
- [`packages/`](packages/) — Zero-core-bloat satellite packages: [`pyrattle-vllm`](packages/pyrattle-vllm) (`No-Proof-No-Register`) and [`langchain-pyrattle`](packages/langchain-pyrattle) (`No-Proof-No-Tool`).
- [`scripts/`](scripts/) & [`benchmarks/`](benchmarks/) — 68-stage CI runner (`scripts/run_ci.py`), permanent gate-teeth suite (`benchmarks/test_gate_teeth.py`), reproducible engine/op comparison harness (`scripts/bench_compare_engines.py`), receipt-locked docs verifier (`scripts/sync_docs_numbers.py`), AST import-boundary linter (`scripts/check_import_boundaries.py`), PEP 427 wheel / PEP 625 sdist / satellite / standalone `pyrattle-check` tarball / VS Code `.vsix` builders.

---

## Running the Full Test & Verification Suite Locally

```bash
python3 scripts/run_ci.py                                # 68-stage full CI gate (incl. gate teeth)
python3 benchmarks/test_v19_smt_cuda.py --require-smt    # 29/29 modules, 1,301/1,301 live Z3 unsat
python3 benchmarks/test_gate_teeth.py                    # verify all 6 gates fail on planted bad inputs
python3 scripts/sync_docs_numbers.py --check             # SHA-256 hardware receipt + version/license check
python3 scripts/check_import_boundaries.py               # 5-rule AST architecture boundary check
python3 scripts/build_wheel.py --portable                # ~2.3 MiB zero-rustc platform wheel
python3 scripts/build_sdist.py                           # deterministic PEP 625 sdist
python3 scripts/build_checker_dist.py                    # standalone pyrattle-check auditor tarball
```

---

## Supply Chain Security & Artifact Verification

Every tagged release via [`.github/workflows/release.yml`](.github/workflows/release.yml) publishes deterministic `macosx_arm64` + `manylinux_2_28` (`x86_64` + `aarch64`) wheels, sdist, standalone `pyrattle-check` tarball, `SHA256SUMS.txt`, CycloneDX `sbom.json`, `PROVENANCE.txt`, and PyPI PEP 740 OIDC attestations:

```bash
sha256sum -c SHA256SUMS.txt
```

See [`SECURITY.md`](SECURITY.md) and [`CONTRIBUTING.md`](CONTRIBUTING.md) for security reporting, TCB review policy (`CODEOWNERS`), and contribution guidelines. Dual-licensed under **Apache-2.0 OR MIT** ([`LICENSE`](LICENSE), [`LICENSE-APACHE`](LICENSE-APACHE), [`LICENSE-MIT`](LICENSE-MIT)).
