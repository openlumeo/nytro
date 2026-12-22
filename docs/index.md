# PyRattle (`v3.0.0`) — Formally Verified Everyday Python

**PyRattle hardens the everyday Python layer** — compiling `@verified` Python functions and `@verified_struct` records through a frozen canonical IR (`PyVIR`) into **formally proved, bounds-elided native C11, Apple Metal GPU, Rust, and experimental dynamic CUDA PTX** extensions — independently audited by the zero-dependency **`pyrattle-check` TCB** and live **Z3 SMT-LIB 2.6** closure.

## Choose Your Persona Cookbook (5-Minute Onboarding)

| Persona | Start Here | Flagship Capability |
|---|---|---|
| **Quant / FinTech** | [Quant & FinTech Cookbook](cookbook_quant.md) | Zero-copy `Slice[Order]` structured arrays, `241M fills/s` LOB, `45.6 µs` overflow-proved VWAP, `finite(x)` `RULE FP_FINITE` |
| **ML / AI Systems** | [ML, PyTorch & LLM Cookbook](cookbook_ml.md) | 1-line `patch_huggingface(model)`, zero-graph-break `torch.compile`, real Meta Llama-3.1 8B & Qwen2.5 on verified Metal kernels |
| **Backend / Security** | [Backend & Security Cookbook](cookbook_security.md) | Full Dynamic-Huffman RFC 1951 DEFLATE + `zlib`/`gzip` (`177 MiB/s`), `18–26 GB/s` LZ4, `2.96 GB/s` UTF-8, JSON, Protobuf, `RULE CONSTANT_TIME` ChaCha20/SHA-256 |
| **Data / Analytics** | [Data, Arrow, Polars & DuckDB Cookbook](cookbook_data.md) | 1-decorator `@verified_udf` over zero-copy `__arrow_c_array__` with nullable bitmaps, UTF-8 string views, & `ArrowChunkedColumn` |
| **AI Agents & CI** | [IDE (`pyrattle lsp`), MCP v2 & CI Guide](ide_and_ci.md) | Built-in LSP 3.17 (VS Code/Cursor/Neovim), live Z3 counterexamples, 1-click Quick Fix, `pyrattle fix`, & `pyrattle diff-proofs` Action |

## 30-Second Install & Health Check

```bash
pip install pyrattle
pyrattle doctor
```

Every end-user wheel (`~2.3 MiB`) requires **zero `rustc`** and **zero external runtime dependencies**.
