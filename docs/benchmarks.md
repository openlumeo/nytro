# Reproducible Benchmarks & Hardware Receipts (`v3.0.0`)

Every benchmark on this page was **live-measured** on real hardware — never extrapolated — and clearly tagged with its exact machine, driver/compiler versions, and verification boundary. Local Apple Silicon LLM numbers are backed by **SHA-256-pinned hardware receipts** in `benchmarks/baselines/` checked on every commit by `python3 scripts/sync_docs_numbers.py --check`.

> **Honest Proof Boundary:** All PyRattle kernels below are mathematically proved safe on frozen `PyVIR` and independently audited by `pyrattle-check` + live Z3 SMT (**30/30 modules, 2,504 obligations, 1,397/1,397 VCs `unsat`**). Backend lowering (`PyVIR → C11 / Rust / Metal / CUDA PTX`) is validated via 4-way differential parity + optional TCB-bound `PyVIR → C11` translation validation (`pyrattle-check --tv`).

---

## 1. Quant & FinTech Benchmarks

### 1A. CPU Hot-Path Head-to-Head (Apple M3 Pro, C11 `.abi3.so`)

| Quant Workload | Pure Python | NumPy (Unchecked) | Hand-Written `clang++ -O3` | **PyRattle `v3.0.0` (Verified C11)** | What Is Mathematically Proved (on Frozen `PyVIR`) |
|---|---:|---:|---:|---:|---|
| **100K-Tick Fixed-Point VWAP** (`examples/finance_engine.py`) | `13,014 µs` | `34.93 µs` (`np.dot`) / `47.41 µs` | `25.12 µs` *(silent wrap risk)* | **`28.23 µs`** (`O(1)` attested; beats `np.dot`, `461×` Py) | `OVERFLOW_INT` + `OVERFLOW_LOOP` (`i128` exact), `DIV_NONZERO_INT`, `ensures(result >= 0)` |
| **1M-Tick Timestamp Binary Search** (`examples/verified_while_demos.py`) | `3.18 µs` | `1.43 µs` (scalar) | `1.14 µs` (`std::lower_bound`) | **`1.08 µs`** (**`1.06×` faster than raw C++**, 1D fast-path) | `WHILE_TERM` (`decreases`) + `BOUNDS_INT` |
| **100K Max Drawdown** (`pyrattle.stdlib.finance`) | `10,911 µs` | `987.0 µs` | `162.7 µs` | **`68.94 µs`** (**`14.3×` NumPy, `2.36×` raw C++**, `--strict-fp`) | `BOUNDS`, `DIV_NONZERO`, `FP_FINITE`, `ensures(result >= 0.0)` |
| **100K EWMA Volatility** (`pyrattle.stdlib.finance`) | `27.41 ms` | *(non-vectorizable)* | `0.141 ms` | **`0.313 ms`** (`0.343 ms` `--strict-fp`; `80×` Py) | `FP_FINITE`, `SQRT_DOMAIN`, `ensures(result >= 0.0)` |
| **100K European Option Chain** (`black_scholes_chain`, `prange`) | — | — | `4.34 ms` (1T) | **`0.322 ms`** (`0.356 ms` `--strict-fp`; **`12.2×` 1T C++**) | `PAR_RACE_FREE`, `FP_FINITE`, `LOG_DOMAIN`, `SQRT_DOMAIN` |
| **1M-Path Deterministic Monte Carlo GBM** (`monte_carlo_var_cvar`, `prange`) | — | `13.12 ms` | — | **`1.71 ms`** (`1.88 ms` `--strict-fp`; **`7.0×` NumPy**) | `PAR_RACE_FREE`, `FP_FINITE`, `OVERFLOW_INT` (bit-exact deterministic) |
| **Order-Book Matching (`60,014` fills, 50K×50K)** | `15.12 ms` | `52.04 ms` | `0.125 ms` | **`0.232 ms`** (`259M fills/s`, `65×` Py, `224×` NumPy) | `WHILE_TERM` (`decreases`), `BOUNDS_INT`, `OVERFLOW_INT` |
| **Pre-Trade Risk Firewall (`check_pretrade_risk`)** | — | — | — | **`0.13 µs/order`** (`~7.7–9.2M checks/sec`) | 6-rule kill-switch, `OVERFLOW_INT`, `ensures(0 <= result <= 5)` |
| **Implied Vol (`60`-iter bisection)** | — | — | — | **`0.91 µs/option`** (`err < 1e-6`, `--strict-fp`) | `WHILE_TERM` (guaranteed never to hang), `FP_FINITE` |
| **Compliance & Tamper Audit (`pyrattle-check` / `audit-report`)** | None | None | None | **`~130 µs` cert / `~423 µs` bundle** | FIPS 180-4 SHA-256 binds `.pyvir` ↔ `.pyrcert` ↔ `.abi3.so`; 1-bit flip rejected |

### 1B. Live NVIDIA A100-SXM4-40GB FP64 Quant GPU Benchmarks (Zero CUDA SDK, PTX 8.0)

Measured live on **NVIDIA A100-SXM4-40GB** (`sm_80`, Driver `580.82.07`, CUDA `13.0`, PyTorch `2.14.1+cu130`, Rust `1.88.0`, Z3 `4.8.12`, release tarball `pyrattle-3.0.0.tar.gz`):

| Quant GPU Workload (FP64) | PyTorch CUDA FP64 (Eager) | **PyRattle Verified PTX 8.0 (A100)** | Speedup vs PyTorch | Throughput | Max Error vs `--strict-fp` CPU | `ptxas -arch=sm_80` Audit |
|---|---:|---:|---:|---:|---:|---|
| **1,000,000-Option Black-Scholes Chain** (Call + Delta) | `0.350 ms` | **`0.048 ms` (`48 µs`)** | **`7.27×`** | **`20.78B options/sec`** | `px: 1.27e-5`, `delta: 1.20e-6` | `38` regs, `0` barriers, **`0` spills** |
| **10,000,000-Path Deterministic Monte Carlo GBM** (`VaR99=2.8774`, `CVaR99=3.2903`) | `0.758 ms` | **`0.190 ms` (`190 µs`)** | **`3.99×`** | **`52.63B paths/sec`** | `1.39e-5` | `31` regs, `0` barriers, **`0` spills** |

*(Telemetry: `dispatches=172`, `cpu_fallbacks=0`; `verified_quant_suite.py`: `18` funcs, `197` obligations, `96/96` live Z3 `unsat` in `24 ms`.)*

### 1C. Bit-Exact Cross-Architecture Replay (`--strict-fp`: Apple M3 Pro ARM64 ↔ Linux `x86_64`)

Compiled with `--strict-fp` (`-ffp-contract=off -fno-fast-math`, zero `FLOAT_REASSOC_HIGHAM` reductions verified by `pyrattle audit-report --strict-fp`):

| Kernel / Metric | Apple M3 Pro ARM64 (`clang`) | Linux `x86_64` (`gcc`) | Match |
|---|---|---|---|
| **10,000-step EWMA Volatility (`SHA-256`)** | `3981bbdd5ee2f72a...94b500ec` | `3981bbdd5ee2f72a...94b500ec` | **BIT-EXACT** |
| **Max Drawdown** | `0x1.95420a1cd89cbp-1` | `0x1.95420a1cd89cbp-1` | **BIT-EXACT** |
| **Sortino Ratio** | `-0x1.7b3928c74e6d0p-9` | `-0x1.7b3928c74e6d0p-9` | **BIT-EXACT** |
| **Black-Scholes Call / Delta / Vega** | `0x1.7f43405dd5af8p+2` (+2 exact) | `0x1.7f43405dd5af8p+2` (+2 exact) | **BIT-EXACT** |
| **Black-Scholes Put / Delta / Vega** | `0x1.0cac331c034bcp+3` (+2 exact) | `0x1.0cac331c034bcp+3` (+2 exact) | **BIT-EXACT** |
| **60-Iter Implied Volatility** | `0x1.fffffffffffc8p-3` | `0x1.fffffffffffc8p-3` | **BIT-EXACT** |
| **100K-Path `prange` MC `VaR99` / `CVaR99`** | `0x1.70510e0c09280p+1` / `0x1.a5f4ed718f90ap+1` | `0x1.70510e0c09280p+1` / `0x1.a5f4ed718f90ap+1` | **BIT-EXACT** |

---

## 2. ML / AI Systems Benchmarks (Apple Silicon Metal & NVIDIA A100 CUDA)

### 2A. Live Measured Apple M3 Pro (150 GB/s Unified Memory, Metal GPU — Receipt-Locked)

Receipt: `benchmarks/baselines/m3_pro_v270_baseline.json` · **0 CPU fallbacks** · `B=4 vs B=1` parity `<= 4.29e-5`

| Real Checkpoint (Q4_0 GGUF) | Weights | B=1 Decode | B=4 Aggregate | B=8 Aggregate | Dispatches / Step (B>1) |
|---|---:|---:|---:|---:|---:|
| **Meta Llama-3.2 1B Instruct** | 0.78 GB | **124.71 tok/s** (`97.4 GB/s`) | **277.02 tok/s** (2.22×) | **418.91 tok/s** (3.36×) | 162 |
| **Meta Llama-3.1 8B Instruct** | 4.39 GB | **25.61 tok/s** (`112.4 GB/s`) | **57.20 tok/s** (2.23×) | **97.17 tok/s** (3.79×) | 322 |

### 2B. Head-to-Head Verified CPU Ops vs PyTorch `2.16.0` (Apple M3 Pro)

Reproduce in 1 command: `python3 scripts/bench_compare_engines.py --ops-only --backend c` (`pyvir_sha256=965f42265231..`)

| Verified Op (`f32`) | PyRattle C11 (Verified) | PyTorch 2.16.0 CPU (Unverified) | Speedup |
|---|---:|---:|---:|
| **RMSNorm** `[16, 4096]` | **69.66 µs** | 84.18 µs | **1.21×** |
| **SwiGLU** `[16, 14336]` | **82.52 µs** | 100.14 µs | **1.21×** |
| **Gemma-2/3 Logit Softcap** `[128,256]` | **70.42 µs** | 143.16 µs | **2.03×** |
| **Gemma-2/3 GeGLU** `[16, 14336]` | 128.66 µs | **112.61 µs** | 0.88× |

### 2C. Live Measured NVIDIA A100 (`sm_80`) LLM Kernels & Batched CUDA Graphs (Zero CUDA SDK)

Measured live on **NVIDIA A100-SXM4-80GB & 40GB** (`sm_80`, Driver `580.82.07`, CUDA `13.0`, PyTorch `2.14.1+cu130`; `30/30` PTX 8.0 kernels with `0` register spills on `ptxas -arch=sm_80`, `127/127` Z3 `unsat`):

| ML / LLM GPU Workload (A100) | PyTorch CUDA (Unverified) | **PyRattle Verified PTX 8.0 (Zero CUDA SDK)** | Speedup / Notes |
|---|---:|---:|---|
| **RMSNorm** `[16, 4096]` (`f32`, A100-80GB) | `15.7 µs` | **`13.1 µs`** | **`1.20×` faster** (`GPU_RACE_FREE`, `BATCH_INVARIANT`) |
| **SwiGLU** `[16 × 14336]` (`f32`, A100-80GB) | `18.7 µs` | **`4.5 µs`** | **`4.16×` faster** (`err = 9.54e-7`) |
| **Fused Q4_0 Gate+Up+SwiGLU FFN** `[14336 × 4096]` (A100-80GB) | `184.3 µs` (`fp16`) | **`77.8 µs` (`849.6 GB/s`)** | **`2.37×` faster vs fp16**, 1 fused PTX kernel |
| **Llama-3.2 1B (`Q4_0`) Batched CUDA Graphs** (A100-80GB) | — | **`B=1: 359.7` · `B=4: 887.3` · `B=8: 1,049.6` · `B=16: 1,129.1 tok/s`** | **`4.45×` over ungraphed `B=4`**, `0.00e+00` graph parity, `0` fallbacks |
| **Llama-3.2 1B (`Q4_0`) Batched CUDA Graphs** (A100-40GB, release tarball) | — | **`B=1: 325.2` · `B=4: 906.1` · `B=8: 1,057.6` · `B=16: 1,126.2 tok/s`** | `graphs_captured=3`, `graph_replays=132`, `0` fallbacks |
| **Compliance & Tamper Audit** | None | **`X-PyRattle-Proof-SHA256` + pre-`dlopen` `.pyrcert` check** | Fails closed on any tampered binary or unattested kernel |

> **CI Note on NVIDIA CUDA:** Because public GitHub Actions runners do not provide NVIDIA GPUs, `benchmarks/test_v49_nvidia_cuda_l4.py` verifies PTX codegen + `[MOCK-CUDA-ABI]` on GPU-less CI hosts and prints `[SKIP-HW-ABSENT]` (or exits non-zero under `--require-nvidia-hw`). All A100 numbers above were live-measured on real NVIDIA A100 hardware and can be reproduced on any `sm_80+` GPU via `python3 benchmarks/test_v49_nvidia_cuda_l4.py --require-nvidia-hw`.

---

## 3. Backend & Security Codecs Benchmarks (Apple M3 Pro)

| Security / Codec Workload | Pure Python | CPython C Stdlib / Unverified C | Hand-Written `clang++ -O3` | **PyRattle `v3.0.0` (Verified C11)** | What Is Mathematically Proved (on Frozen `PyVIR`) |
|---|---:|---:|---:|---:|---|
| **RFC 1951 Dynamic-Huffman DEFLATE / `zlib` / `gzip`** (`examples/verified_deflate_full.py`) | ~`1–2 MiB/s` | C `zlib` (history of CVEs) | Fast, unproved | **`177.6 MiB/s`** (bit-exact vs CPython `zlib` L0/L1/L6/L9 + `gzip`) | **393 obligations, 380/380 Z3 `unsat` (28 ms)**, zero heap allocs (`LocalArray`), `WHILE_TERM` zip-bomb proof |
| **LZ4 Block Decompression** (`examples/verified_while_demos.py`) | Slow | C `lz4` (unproved) | Fast, unproved | **`18–26 GB/s`** | `WHILE_TERM` + `BOUNDS_INT` (zero OOB back-reference reads/writes) |
| **UTF-8 Validation** (`pyrattle.stdlib.codecs.validate_utf8`) | Slow | CPython C | Fast, unproved | **`2.96 GB/s`** | `BOUNDS_INT`, zero surrogate/overlong/truncated OOB reads |
| **IEEE CRC-32** (`pyrattle.stdlib.codecs.crc32`) | Slow | `zlib.crc32` (C) | Fast, unproved | **Native stack-LUT C11** (`LocalArray[i64, 256]`) | `BOUNDS_INT`, `OVERFLOW_INT`, unsigned `u32`/`ushr` safety |
| **Constant-Time Crypto (`ChaCha20` / `SHA-256` / HMAC)** | Timing-leaky | OpenSSL (huge C TCB) | Manual audit | **Verified C11 (`RULE CONSTANT_TIME`)** | **Zero secret-dependent branches or secret-indexed memory loads** (22nd proof rule) |
| **Standalone TCB & Tamper Audit** | None | None | None | **`384 KiB` `pyrattle-check` (~`130 µs`)** | Zero external Rust crates; 1-bit flip in `.abi3.so` / `.pyvir` rejected |

---

## 4. Data & Analytics Benchmarks (Apache Arrow / Polars / DuckDB, Apple M3 Pro)

| Data / UDF Workload (100K Rows) | Pure Python UDF | Pandas `2.3.3` / NumPy (Unchecked) | Hand-Written `clang++ -O3` | **PyRattle `v3.0.0` (`@verified_udf`)** | What Is Mathematically Proved |
|---|---:|---:|---:|---:|---|
| **Nullable Factor Z-Score UDF** (`benchmarks/test_v30_arrow_udf.py`) | `29.87 ms` | `0.225 ms` (NumPy mask temp copies, no Arrow bitmap) | `0.178 ms` (manual C++ ext) | **`0.231 ms`** (**`129×` Python**, `~1.03×` NumPy, zero-copy `__arrow_c_array__`) | `BOUNDS_INT`, `DIV_NONZERO`, `FP_FINITE`, null-bitmap & offset safety, No-Proof-No-UDF |
| **Zero-Copy Sliced Arrow Chunked Batch (`ArrowChunkedColumn`)** | Copies / Python loops | Copies on non-zero offsets | Custom C++/Rust | **Zero-copy offset-aware C11** | `BOUNDS_INT` across arbitrary slice offsets & chunk boundaries |
| **UTF-8 Arrow String Views (`mode="string"`)** | Row-by-row Python | Python object allocations | Manual C++ | **Zero-copy `(offsets, data, valid)` C11** | `BOUNDS_INT` on `offsets[i]..offsets[i+1]` into byte buffer |
| **UDF Compliance & Supply-Chain Audit** | None | None | None | **Pre-`dlopen` `pyrattle-check` + `audit-report`** | Unverified or tampered UDF cannot be registered into Polars/DuckDB |

---

## 5. AI Coding Agents, IDE & CI Benchmarks

| Agent / Platform / CI Workflow | Standard LLM / Unverified Coding Agent | Static Linter (`ruff` / `mypy`) | **PyRattle `v3.0.0` (`lsp` / `mcp` / `fix` / `diff-proofs`)** |
|---|---|---|---|
| **Bug Diagnosis on Native Math/Systems Code** | Runtime crash or silent wrong answer in prod | Catches syntax/types only (misses OOB, overflow, NaN, races) | **Concrete Z3 `(get-model)` counterexample in `< 20 ms`** (e.g., `len(x)=1, i=0 -> OOB`) |
| **Automated Self-Healing (`pyrattle fix` / `pyrattle_repair`)** | Trial-and-error edits; may weaken tests | None | **CEGIS repair loop + `SpecFreeze`** (never weakens specs into vacuity; proposes diff without writing files by default) |
| **CI Proof Regression Gate (`pyrattle diff-proofs`)** | Unit tests only (miss edge cases) | Style/type checks only | **Blocks PR if any obligation fails Z3 or `--strict-fp` regresses** (`30/30` modules, `1,397/1,397` VCs `unsat`) |
| **Agent Tool Safety (`langchain-pyrattle`)** | Executes arbitrary Python/C code | None | **"No-Proof-No-Tool"** — tool refuses to load unless `.pyrcert` passes `pyrattle-check` |

---

## 1-Command Local Reproduction

```bash
# 1. Local LLM comparison harness (auto-probes llama-bench & PyTorch if installed)
python3 scripts/bench_compare_engines.py \
    --gguf ~/models/pyrattle_gguf/Llama-3.2-1B-Instruct-Q4_0.gguf \
    --steps 16 \
    --batch-sizes 1,4,8 \
    --json-out /tmp/pyrattle_bench.json

# 2. CPU ops vs PyTorch
python3 scripts/bench_compare_engines.py --ops-only --backend c

# 3. Quant/FinTech 19-API suite, O(1) attested VWAP, --strict-fp & SR 11-7 audit-report
python3 benchmarks/test_v57_quant_fintech_suite.py

# 4. Full 30/30 live Z3 SMT closure (2,504 obligations, 1,397/1,397 VCs unsat)
python3 benchmarks/test_v19_smt_cuda.py --require-smt

# 5. Live NVIDIA GPU verification (on any sm_80+ A100/L4/H100 host)
python3 benchmarks/test_v49_nvidia_cuda_l4.py --require-nvidia-hw

# 6. Zero-theater CI speed-regression ruler & docs-receipt lock check
python3 scripts/bench_llm_regression.py --live-ci --no-profile --steps 10
python3 scripts/sync_docs_numbers.py --check
```
