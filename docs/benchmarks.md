# Reproducible Benchmarks & Hardware Receipts

Every local Apple Silicon performance number claimed by PyRattle is backed by a **SHA-256-pinned hardware receipt** in
`benchmarks/baselines/` verified on every commit by `python3 scripts/sync_docs_numbers.py --check`.

## 1-Command Local Reproduction

Run the reproducible comparison harness against any real `.gguf` checkpoint on your machine
(automatically probes `llama-bench` and `PyTorch` on the same host if installed):

```bash
python3 scripts/bench_compare_engines.py \
    --gguf ~/models/pyrattle_gguf/Llama-3.2-1B-Instruct-Q4_0.gguf \
    --steps 16 \
    --batch-sizes 1,4,8 \
    --json-out /tmp/pyrattle_bench.json
```

To run the zero-theater CI speed-regression ruler directly:

```bash
python3 scripts/bench_llm_regression.py --live-ci --no-profile --steps 10
```

## Live Measured Apple M3 Pro (150 GB/s Unified Memory, Metal GPU)

Receipt: `benchmarks/baselines/m3_pro_v270_baseline.json` · **0 CPU fallbacks** · `B=4 vs B=1` parity `<= 4.29e-5`

| Real Checkpoint (Q4_0 GGUF) | Weights | B=1 Decode | B=4 Aggregate | B=8 Aggregate | Dispatches / Step (B>1) |
|---|---:|---:|---:|---:|---:|
| **Meta Llama-3.2 1B Instruct** | 0.78 GB | **124.71 tok/s** (`97.4 GB/s`) | **277.02 tok/s** (2.22×) | **418.91 tok/s** (3.36×) | 162 |
| **Meta Llama-3.1 8B Instruct** | 4.39 GB | **25.61 tok/s** (`112.4 GB/s`) | **57.20 tok/s** (2.23×) | **97.17 tok/s** (3.79×) | 322 |

## Head-to-Head Verified CPU Ops vs PyTorch `2.16.0` (Apple M3 Pro)

Reproduce in 1 command: `python3 scripts/bench_compare_engines.py --ops-only --backend c` (`pyvir_sha256=965f42265231..`)

| Verified Op (f32) | PyRattle C11 (Verified) | PyTorch 2.16.0 CPU (Unverified) | Speedup |
|---|---:|---:|---:|
| **RMSNorm** `[16, 4096]` | **69.66 µs** | 84.18 µs | **1.21×** |
| **SwiGLU** `[16, 14336]` | **82.52 µs** | 100.14 µs | **1.21×** |
| **Gemma-2/3 Logit Softcap** `[128,256]` | **70.42 µs** | 143.16 µs | **2.03×** |
| **Gemma-2/3 GeGLU** `[16, 14336]` | 128.66 µs | **112.61 µs** | 0.88× |

*(When `llama-bench` or `mlx` is installed on your machine, `scripts/bench_compare_engines.py --gguf <model.gguf>` automatically probes and prints a live side-by-side table on the identical GGUF file.)*

## Experimental / Unverified on CI: NVIDIA CUDA (`--backend cuda` PTX 8.0)

PyRattle includes an experimental zero-CUDA-SDK PTX 8.0 backend (`--backend cuda`) with dynamic `libcuda` loading and CUDA Graph capture. Because GitHub Actions CI does not provide NVIDIA GPU hardware, NVIDIA GPU throughput is **not verified in CI**:

- On GPU-less hosts, `benchmarks/test_v49_nvidia_cuda_l4.py` verifies PTX codegen + mock CUDA Driver ABI (`[MOCK-CUDA-ABI]`) and explicitly prints `[SKIP-HW-ABSENT]` (or fails non-zero when invoked with `--require-nvidia-hw`).
- Historical Colab NVIDIA L4 JSON snapshots stored under `benchmarks/baselines/nvidia_l4_*.json` are hashed for integrity only and are **not** claimed as CI-reproducible benchmarks.
- To measure `--backend cuda` on your own NVIDIA GPU, run `python3 benchmarks/test_v49_nvidia_cuda_l4.py --require-nvidia-hw` and `python3 scripts/bench_compare_engines.py --gguf <model.gguf> --backend cuda`.

> **Verification scope:** All kernels above are mathematically proved safe on frozen PyVIR and audited by the zero-dependency `pyrattle-check` TCB (`29/29` modules, `2,307` obligations, `1,301/1,301` live Z3 SMT VCs `unsat`); backend lowering (C11, Metal, CUDA PTX) is verified by differential parity against the PyVIR-VM & C11 reference (`0` silent fallbacks), plus optional TCB-bound `PyVIR → C11` translation validation (`pyrattle-check --tv`).
