# PyRattle API, CLI & `.pyrcert` Rule Reference

## Python Types & Contracts (`from pyrattle import ...`)
- **Decorators:** `@verified(backend="c"|"rust"|"metal", target="metal")`, `@verified_struct`, `@verified_udf(mode="aggregate"|"map"|"string")`
- **Scalars:** `i64`, `i32`, `i8`, `u8`, `f64`, `f32`, `f16`, `bool`, `None`
- **Buffers & Collections:** `Slice[T]`, `MutSlice[T]`, `Slice2D[T]`, `MutSlice2D[T]`, `Slice3D[T]`, `MutSlice3D[T]`, `Slice[Struct]`, `MutSlice[Struct]`, `LocalArray[T, N]` (`local_array(T, N)`, `1 <= N <= 65536`), `Tuple[T0, T1, ...]`
- **Contracts:** `requires(...)`, `ensures(...)` (supports `ensures(result.<field> >= 0)` & `ensures(finite(result.<field>))`), `all_in(buf, lo, hi)`, `finite(x)`, `invariant(...)`, `decreases(...)`
- **Builtins:** `sqrt`, `exp`, `log`, `tanh`, `sin`, `cos`, `abs`, `min`, `max`, `u32`, `ushr`, `popcount`, `ctz`, `bitrev`, `prange`, `gpu_grid`, `len`, `rows`, `cols`, `dim0`, `dim1`, `dim2`

## Console Commands
- `pyrattle verify <file.py>` — Verify + self-check with `pyrattle-check` + emit `.pyvir`/`.pyrcert`/`.smt2`
- `pyrattle build <file.py> --out-dir DIR [--backend c|rust|metal|cuda]` — Build verified `.abi3.so`
- `pyrattle gpu-build <file.py> --out-dir DIR` — Emit `.metal`, `.ptx`, `.lean`
- `pyrattle lsp` — Start built-in LSP 3.17 stdio language server
- `pyrattle fix <file.py> [--apply] [--json]` — Self-healing CEGIS proof repair
- `pyrattle diff-proofs <files...> [--require-smt]` — PR proof-diff gate
- `pyrattle doctor [--json]` — Environment health & live compile/check self-test
- `pyrattle-check <cert> --pyvir <vir> [--smt <smt2> --require-external] [--bundle <prefix>]` — Independent zero-dep TCB
- `pyrattle-mcp` — Stdio JSON-RPC 2.0 MCP v2 server
- `pyrattle-serve <model.gguf> [--port 8080] [--slots 4] [--api-key KEY]` — Verified OpenAI-compatible LLM server

## `.pyrcert` Proof Rules
`NON_VACUOUS`, `BOUNDS_INT`, `BOUNDS_REL`, `BOUNDS_2D`, `BOUNDS_3D`, `DIV_BOUND`, `BOUNDS_SMT`, `OVERFLOW_INT`, `OVERFLOW_LOOP`, `DIV_NONZERO_INT`, `DIV_NONZERO_F64`, `LOG_DOMAIN_F64`, `FP_FINITE`, `WHILE_TERM`, `PAR_RACE_FREE`, `GPU_RACE_FREE`, `FLOAT_REASSOC_HIGHAM`, `AEGRAPH_REWRITE`, `POST_INT`, `POST_F64`, `BATCH_INVARIANT`, `CONSTANT_TIME`.
