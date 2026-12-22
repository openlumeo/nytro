# Reproducible Benchmarks & Hardware Receipts

Every performance number claimed by PyRattle is backed by a **SHA-256-pinned hardware receipt** in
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

Receipt: `benchmarks/baselines/m3_pro_v260_baseline.json` · **0 CPU fallbacks** · `B=4 vs B=1` parity `<= 2.29e-5`

| Real Checkpoint (Q4_0 GGUF) | Weights | B=1 Decode | B=4 Aggregate | B=8 Aggregate | Dispatches / Step (B>1) |
|---|---:|---:|---:|---:|---:|
| **Meta Llama-3.2 1B Instruct** | 0.70 GB | **113.09 tok/s** | **318.08 tok/s** (2.81×) | **422.41 tok/s** (3.74×) | 162 |
| **Meta Llama-3.1 8B Instruct** | 4.22 GB | **21.68 tok/s** | **62.47 tok/s** (2.88×) | **87.30 tok/s** (4.03×) | 322 |

## Live Measured NVIDIA L4 (`sm_89`, 24 GB VRAM, 300 GB/s GDDR6, PTX 8.0)

Receipt: `benchmarks/baselines/nvidia_l4_v2120_baseline.json` · **26/26 PTX kernels (`ptxas -arch=sm_89`, 0 spills)** · **0 CPU fallbacks**

### Real HuggingFace GGUF Checkpoints (`Q4_K_M`, End-to-End Streaming + Continuous Batching)

| Real HuggingFace Checkpoint | Weights | Prefill | Decode (B=1) | q8_0 KV Decode | B=4 Aggregate | B=8 Aggregate |
|---|---:|---:|---:|---:|---:|---:|
| **Qwen2.5-1.5B-Instruct `Q4_K_M`** | 0.81 GB | 169.64 tok/s | **105.84–117.64 tok/s** | — | **283.70 tok/s** | **324.08 tok/s** (2.75×) |
| **Qwen2.5-7B-Instruct `Q4_K_M`** | 4.03 GB | 61.46 tok/s | **32.97 tok/s** (142.5 GB/s) | **34.80 tok/s** (3.76× smaller KV, 16/16 exact) | **76.15 tok/s** | **88.20 tok/s** (2.67×) |

### Pre-Packed `Q4_0` Decode & Microbenchmarks (Same NVIDIA L4)

| Benchmark | PyRattle PTX 8.0 | Comparison / Bandwidth |
|---|---:|---|
| **Fused `q4_0_gate_up_swiglu_gemv_f32` (`14336×4096`, DRAM-cold)** | **264.4 µs** | **250.2 GB/s (83.4% L4 peak)** · **3.26× faster than PyTorch 2.14 fp16** (862.4 µs) |
| **Llama-3.2 1B pre-packed `Q4_0`** | **251.10 tok/s** (B=1) | **622.91 tok/s** (B=4) · **694.99 tok/s** (B=8) · 162 dispatches/step |
| **Llama-3.1 8B pre-packed `Q4_0`** | **51.28 tok/s** (B=1) | **120.42 tok/s** (B=4) · **131.95 tok/s** (B=8) · 322 dispatches/step |

## Head-to-Head Verified CPU Ops vs PyTorch `2.16.0` (Apple M3 Pro)

Reproduce in 1 command: `.venv_torch/bin/python scripts/bench_compare_engines.py --ops-only --backend c` (`pyvir_sha256=965f42265231..`)

| Verified Op (f32) | PyRattle C11 (Verified) | PyTorch 2.16.0 CPU (Unverified) | Speedup |
|---|---:|---:|---:|
| **RMSNorm** `[16, 4096]` | **69.66 µs** | 84.18 µs | **1.21×** |
| **SwiGLU** `[16, 14336]` | **82.52 µs** | 100.14 µs | **1.21×** |
| **Gemma-2/3 Logit Softcap** `[128,256]` | **70.42 µs** | 143.16 µs | **2.03×** |
| **Gemma-2/3 GeGLU** `[16, 14336]` | 128.66 µs | 112.61 µs | 0.88× |

*(When `llama-bench` or `mlx` is installed on your machine, `scripts/bench_compare_engines.py --gguf <model.gguf>` automatically probes and prints a live side-by-side table on the identical GGUF file.)*

> **Verification scope:** All kernels above are mathematically proved safe on frozen PyVIR and audited by the zero-dependency `pyrattle-check` TCB (`1,128/1,128` live Z3 SMT VCs `unsat`); backend lowering (C11, Metal, CUDA PTX) is verified by differential parity against the PyVIR-VM & C11 reference (`0` silent fallbacks).
