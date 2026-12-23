# PyRattle (`v3.0.0`) — Formally Verified Everyday Python

**Speed without compromise. Security without trust.**

PyRattle compiles everyday `@verified` Python functions and `@verified_struct` records through a frozen canonical IR (`PyVIR`) into **bounds-elided, data-race-free native C11, Apple Metal GPU, Rust, and zero-CUDA-SDK NVIDIA PTX 8.0** extensions — **only after** mathematically proving safety and binding every binary to a cryptographic `.pyrcert` certificate audited by the standalone, zero-dependency **`pyrattle-check`** TCB and live **Z3 SMT-LIB 2.6** (`unsat`).

- **Zero external runtime dependencies** (`~2.32 MiB` self-contained wheel; no `rustc`, no `numpy`, no CUDA SDK required for core).
- **No-Proof-No-Run:** Flip even **1 single bit** in a compiled `.abi3.so` binary or `.pyvir` IR and `pyrattle-check` rejects it in microseconds before `dlopen`.
- **30/30 modules, 2,504 obligations, 1,397/1,397 live Z3 SMT VCs `unsat`** across 22 formal proof rules (verified on both macOS ARM64 and Linux `x86_64`).

---

## Where Should You Go? (Pick Your Persona)

Every role has its own dedicated cookbook with **real head-to-head numbers**, **copy-pasteable code**, and **compliance/audit workflows**:

| If you are a… | Start Here | What You Get Out of the Box | Headline Live Numbers |
|---|---|---|---|
| **Quant / FinTech Engineer** | **[Quant & FinTech Cookbook](cookbook_quant.md)** | 19 pre-verified APIs (`pyrattle.stdlib.finance` & `pyrattle.stdlib.risk`), `O(1)` attested read-only buffers, `Slice[Struct]` order books, `--strict-fp` ARM64↔x86_64 bit-exact replay, & 1-command SR 11-7 `pyrattle audit-report` | `28.2 µs` 100K VWAP (beats `np.dot`), `1.08 µs` 1M binsearch (beats `clang++ -O3`), `1.88 ms` 1M MC VaR (`7×` NumPy), **`48 µs` 1M Option Chain on A100 (`7.27×` PyTorch CUDA)** |
| **ML / AI Systems Engineer** | **[ML, PyTorch & LLM Cookbook](cookbook_ml.md)** + **[PyTorch & LLM Guide](pytorch_and_llm.md)** | 1-line `patch_huggingface(model)`, zero-graph-break `pyrattle.torch_nn` (`torch.compile`), standalone `pyrattle.llm` & `pyrattle-serve` (Metal + zero-SDK NVIDIA PTX + Batched CUDA Graphs), `pyrattle-vllm` CPU plugin | **A100:** SwiGLU `4.5 µs` (`4.1×` PyTorch), Fused Q4_0 FFN `849.6 GB/s` (`2.37×`), Llama-3.2 1B `B=16` **`1,126–1,129 tok/s`** · **M3 Pro Metal:** 1B `124.71→418.91 tok/s`, 8B `25.61→97.17 tok/s` |
| **Backend & Security Engineer** | **[Backend & Security Codecs Cookbook](cookbook_security.md)** | Formally verified Dynamic-Huffman RFC 1951 DEFLATE/`zlib`/`gzip`, LZ4, RFC 8259 JSON, Protobuf, UTF-8, CRC-32, `RULE CONSTANT_TIME` ChaCha20/SHA-256, & standalone `384 KiB` `pyrattle-check` auditor | **`177.6 MiB/s`** DEFLATE (`393` obs, `380/380` Z3 `unsat`), **`18–26 GB/s`** LZ4, **`2.96 GB/s`** UTF-8, `~130 µs` cert audit + 1-bit tamper rejection |
| **Data & Analytics Engineer** | **[Data, Arrow, Polars & DuckDB Cookbook](cookbook_data.md)** | 1-decorator `@verified_udf` over zero-copy Apache Arrow C Data Interface (`__arrow_c_array__`) with nullable validity bitmaps, UTF-8 string views, & `ArrowChunkedColumn` | **`0.231 ms`** 100K nullable Z-score (`129×` Python, zero-copy Arrow), `~1.03×` NumPy without temp mask copies, No-Proof-No-UDF |
| **AI Coding Agent / Platform / CI** | **[IDE (LSP), AI Agents & CI Guide](ide_and_ci.md)** | Built-in LSP 3.17 (`pyrattle lsp` + VS Code `.vsix`), `pyrattle-mcp` JSON-RPC v2, `pyrattle fix` Z3 concrete counterexamples & CEGIS repair, `langchain-pyrattle`, & GitHub Action (`pyrattle diff-proofs`) | Live Z3 `(get-model)` counterexamples in `< 20 ms`, safe dry-run diffs by default, `100%` PR proof gating |

Want to inspect every benchmark table across all 5 personas in one place? Jump straight to **[Reproducible Benchmarks & Hardware Receipts](benchmarks.md)**.

---

## How PyRattle Differs from PyTorch, NumPy, Numba & Raw C++

> **PyTorch builds and trains the neural network. PyRattle mathematically proves and compiles the mission-critical kernels — inside PyTorch, or completely without it.**

| Dimension | PyTorch (`torch` / Triton) | NumPy / Pandas | Raw C++ / Cython | **PyRattle (`v3.0.0`)** |
|---|---|---|---|---|
| **Primary Job** | Deep-learning training & model authoring | Vectorized array & DataFrame math | Manual native speed | **Formally verified native Python kernel compiler** |
| **Safety Proofs** | None (custom ops risk OOB, NaNs, GPU races) | None (silent `i64` wrap, NaN propagation) | None (CVEs, segfaults, UB, infinite loops) | **22 formal rules proved on frozen `PyVIR` + live Z3 `unsat`** |
| **Compliance & Tamper Audit** | None | None | Manual code review only | **`.pyrcert` + `.smt2` + pre-`dlopen` SHA-256 + `pyrattle audit-report`** |
| **Install Footprint** | `~2–4 GB` + CUDA libs | `~30–100 MB` | Separate C++/CMake toolchain | **`2.32 MiB` wheel, 0 external deps, 0 CUDA SDK** |
| **Stateful / Branching Logic** | Weak (order books, EWMA, DEFLATE, risk rules) | Cannot vectorize stateful loops | Fast, unproved | **Native (`while + decreases`, `LocalArray`, `Slice[Struct]`, `i64`)** |
| **Cross-Arch Bit-Exact FP** | Not guaranteed | Not guaranteed | Platform/FMA dependent | **`--strict-fp` proved 7/7 bit-exact ARM64 ↔ x86_64** |

---

## 30-Second Install & Health Check

```bash
pip install pyrattle
pyrattle doctor
```

Need multi-OS setup instructions (macOS Metal, Linux `manylinux_2_28`, NVIDIA A100/L4/H100 zero-SDK CUDA, Windows, or building from source)? Head to the **[Installation & Quickstart Guide](quickstart.md)**.

---

## Explicit Trust Boundary (Honest Security Model)

PyRattle is explicit about what is mathematically proved vs differentially tested (see [Verification & TCB Model](verification_model.md) for full details):

- **Formally Proved on Frozen `PyVIR` (Audited by Independent `pyrattle-check` + Z3):** Memory bounds (1D/2D/3D/struct/local), `i64` arithmetic & loop overflow, divide-by-zero, shift UB, float domain safety (`sqrt`, `log`, bounded `exp`) & `RULE FP_FINITE`, `while` termination (`WHILE_TERM`), parallel & GPU race freedom (`PAR_RACE_FREE` / `GPU_RACE_FREE`), constant-time secret handling (`CONSTANT_TIME`), `BATCH_INVARIANT`, and explicit `ensures(...)` postconditions.
- **Lowering Assurance:** `PyVIR → C11 / Rust / Metal / CUDA PTX` lowering is validated via 4-way differential fuzzing against the `PyVIR` VM reference oracle, plus optional TCB-bound `PyVIR → C11` translation validation (`pyrattle-check --tv`).
- **Out of Scope of `.pyrcert`:** Outer Python glue code, OS/GPU driver firmware, and unverified third-party libraries.
