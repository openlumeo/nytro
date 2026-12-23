# PyRattle API, CLI & `.pyrcert` Rule Reference

## Python Types & Contracts (`from pyrattle import ...`)
- **Decorators:**
  - `@verified(backend="c"|"rust"|"metal"|"cuda", target="...", strict_fp=False, infer=False, autograd=False)`
  - `@verified_struct` (stack value records & zero-copy `Slice[Struct]` / `MutSlice[Struct]`)
  - `@verified_udf(mode="aggregate"|"map"|"string", out_dtype=...)` (zero-copy Apache Arrow C Data Interface)
- **Scalars:** `i64`, `i32`, `i8`, `u8`, `f64`, `f32`, `f16`, `bool`, `None`
- **Buffers & Collections:** `Slice[T]`, `MutSlice[T]`, `Slice2D[T]`, `MutSlice2D[T]`, `Slice3D[T]`, `MutSlice3D[T]`, `Slice[Struct]`, `MutSlice[Struct]`, `LocalArray[T, N]` (`local_array(T, N)`, `1 <= N <= 65536`), `Tuple[T0, T1, ...]`
- **Contracts:** `requires(...)`, `ensures(...)` (supports `ensures(result.<field> >= 0)` & `ensures(finite(result.<field>))`), `all_in(buf, lo, hi)`, `finite(x)`, `invariant(...)`, `decreases(...)`, `secret(...)` (`RULE CONSTANT_TIME`)
- **Builtins:** `sqrt`, `exp`, `log`, `tanh`, `sin`, `cos`, `abs`, `min`, `max`, `u32`, `ushr`, `popcount`, `ctz`, `bitrev`, `prange`, `gpu_grid`, `len`, `rows`, `cols`, `dim0`, `dim1`, `dim2`
- **Runtime Acceleration Helpers:**
  - `pyrattle.attest_bounds(target, arr, lo, hi, make_readonly=True)` / `pyrattle.attest_finite(target, arr, make_readonly=True)` / `pyrattle.attest_clear(target)` — $O(1)$ read-only buffer guard attestation.
  - `pyrattle.metal_pin`, `pyrattle.metal_batch` — Apple Silicon unified-memory pinning & 1-commit GPU batching.
  - `pyrattle.cuda_pin`, `pyrattle.cuda_batch`, `pyrattle.cuda_graph_run` — Zero-CUDA-SDK persistent VRAM pinning, deferred-sync batching, & CUDA Graph capture/replay.
  - `pyrattle.patch_huggingface(model)` — 1-line No-Proof-No-Patch HuggingFace hardener.

## Pre-Verified Standard Library (`pyrattle.stdlib`)
- `pyrattle.stdlib.finance` (**19 APIs**, `--strict-fp` by default): `vwap`, `rolling_vwap`, `sharpe_ratio`, `sortino_ratio`, `max_drawdown`, `ewma_volatility`, `weighted_mid_price`, `order_book_imbalance`, `match_order_book`, `black_scholes_call`, `black_scholes_put`, `black_scholes_chain`, `implied_volatility`, `monte_carlo_var_cvar`, `check_pretrade_risk`, `pro_rata_allocate`, `apply_bps_fee`, `mul_div_floor`, `margin_requirement`.
- `pyrattle.stdlib.risk`: Curated alias exporting `check_pretrade_risk`, `RISK_DECISION_NAMES`, `monte_carlo_var_cvar`, `max_drawdown`, `ewma_volatility`, `margin_requirement`, `pro_rata_allocate`, `apply_bps_fee`, `mul_div_floor`.
- `pyrattle.stdlib.ml`: `rmsnorm`, `softmax`, `gelu`.
- `pyrattle.stdlib.codecs`: `crc32`, `validate_utf8`, `tokenize_json`, `deflate_decode_fixed`, `scan_protobuf`.
- `pyrattle.stdlib.data`: `nullable_sum_count`, `nullable_zscore`, `string_ascii_upper`.

## Console Commands
- `pyrattle verify <file.py> [--out-dir DIR] [--strict-fp]` — Verify + self-check with `pyrattle-check` + emit `.pyvir`/`.pyrcert`/`.smt2`
- `pyrattle build <file.py> --out-dir DIR [--backend c|rust|metal|cuda] [--strict-fp]` — Build verified `.abi3.so`
- `pyrattle audit-report <target> [--smt] [--strict-fp] [--format md|json] [--out FILE]` — Generate SR 11-7 / MiFID II compliance dossier + tamper check
- `pyrattle gpu-build <file.py> --out-dir DIR` — Emit `.metal`, `.ptx`, `.lean`
- `pyrattle lsp` — Start built-in LSP 3.17 stdio language server
- `pyrattle fix <file.py> [--apply] [--json]` — Self-healing CEGIS proof repair with Z3 counterexamples
- `pyrattle diff-proofs <files...> [--require-smt]` — PR proof-diff gate
- `pyrattle doctor [--json]` — Environment health & live compile/check self-test
- `pyrattle-check <cert> --pyvir <vir> [--smt <smt2> --require-external] [--bundle <prefix>]` — Independent zero-dep TCB
- `pyrattle-mcp` — Stdio JSON-RPC 2.0 MCP v2 server
- `pyrattle-serve <model.gguf> [--port 8080] [--slots 4] [--backend auto|metal|cuda|c] [--api-key KEY]` — Verified OpenAI-compatible LLM server

## `.pyrcert` Proof Rules (22 Formal Rules)
`NON_VACUOUS`, `BOUNDS_INT`, `BOUNDS_REL`, `BOUNDS_2D`, `BOUNDS_3D`, `DIV_BOUND`, `BOUNDS_SMT`, `OVERFLOW_INT`, `OVERFLOW_LOOP`, `DIV_NONZERO_INT`, `DIV_NONZERO_F64`, `LOG_DOMAIN_F64`, `FP_FINITE`, `WHILE_TERM`, `PAR_RACE_FREE`, `GPU_RACE_FREE`, `FLOAT_REASSOC_HIGHAM`, `AEGRAPH_REWRITE`, `POST_INT`, `POST_F64`, `BATCH_INVARIANT`, `CONSTANT_TIME`.
