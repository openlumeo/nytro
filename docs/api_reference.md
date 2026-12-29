# Nytro API, CLI & `.pyrcert` Rule Reference

[Nytro website](https://nytro.openlumeo.com/)

## Python Types & Contracts (`from nytro import ...`)
- **Decorators:**
  - `@verified(backend="c"|"rust"|"metal"|"cuda", target="...", strict_fp=False, infer=False, autograd=False)`
  - `@verified_struct` (stack value records & zero-copy `Slice[Struct]` / `MutSlice[Struct]`)
  - `@verified_udf(mode="aggregate"|"map"|"string", out_dtype=...)` (zero-copy Apache Arrow C Data Interface)
- **Scalars:** `i64`, `i32`, `i8`, `u8`, `f64`, `f32`, `f16`, `bool`, `None`
- **Buffers & Collections:** `Slice[T]`, `MutSlice[T]`, `Slice2D[T]`, `MutSlice2D[T]`, `Slice3D[T]`, `MutSlice3D[T]`, `Slice[Struct]`, `MutSlice[Struct]`, `LocalArray[T, N]` (`local_array(T, N)`, `1 <= N <= 65536`), `Tuple[T0, T1, ...]`
- **Contracts:** `requires(...)`, `ensures(...)` (supports `ensures(result.<field> >= 0)` & `ensures(finite(result.<field>))`), `all_in(buf, lo, hi)`, `finite(x)`, `invariant(...)`, `decreases(...)`, `secret(...)` (`RULE CONSTANT_TIME`)
- **Builtins:** `sqrt`, `exp`, `log`, `tanh`, `sin`, `cos`, `abs`, `min`, `max`, `u32`, `ushr`, `popcount`, `ctz`, `bitrev`, `prange`, `gpu_grid`, `len`, `rows`, `cols`, `dim0`, `dim1`, `dim2`
- **Runtime Acceleration Helpers:**
  - `nytro.attest_bounds(target, arr, lo, hi, make_readonly=True)` / `nytro.attest_finite(target, arr, make_readonly=True)` / `nytro.attest_clear(target)` — $O(1)$ read-only buffer guard attestation.
  - `nytro.metal_pin`, `nytro.metal_batch` — Apple Silicon unified-memory pinning & 1-commit GPU batching.
  - `nytro.cuda_pin`, `nytro.cuda_batch`, `nytro.cuda_graph_run` — Zero-CUDA-SDK persistent VRAM pinning, deferred-sync batching, & CUDA Graph capture/replay.
  - `nytro.patch_huggingface(model)` — 1-line No-Proof-No-Patch HuggingFace hardener.

## Loading a prebuilt C11 extension on Linux

`nytro.load_verified_bundle(bundle_path, *, timeout=2.0)` returns a native
module. Pass the JSON file produced by `nytro bundle <prefix>`. This example
uses the `receipt_scan` fixture from `benchmarks/test_verified_bundle.py`.

```python
import nytro

scan = nytro.load_verified_bundle("/opt/kernels/v1/receipt_scan.nytro-bundle.json")
assert scan.literal(b"hello") == 1
assert scan.supplementary(b"hello") == 0
```

Keep the original v1 bundle JSON, `.abi3.so`, `.pyvir` and `.pyrcert` together
as regular files without symlinks. Each call runs `nytro-check --bundle` to
check all three artifact hashes and verify the certificate against the PyVIR.
The loader requires a successful exit, a matching report, and both
`completeness_audited=true` and `witnesses_bound=true` before loading native
code. It then compares the extension manifest with the bundle and certificate.
The checker does not verify the `.smt2` sidecar or run an external solver.

**Trust the publisher and build process before loading.** Bundle hashes cannot
authenticate the producer or prove that machine code implements the PyVIR.
Native initialization can run before the manifest comparison. Keep the entire
path immutable for the lifetime of the process, including between verification
and import. Deploy updates to a fresh directory. Use a trusted checker from
the package, the release build directory or `PATH`, or set
`NYTRO_NYTRO_CHECK_BIN` to its absolute path.

Use Linux with a compatible CPython exposing `os.POSIX_SPAWN_CLOSEFROM`,
`os.pidfd_open` and `signal.pidfd_send_signal`, and a kernel supporting pidfds.
Leave `SIGCHLD` at its default and let the loader alone reap its checker child.
The checker timeout is in seconds and excludes bundle reads in Python and
native import. Invalid timeouts raise `ValueError`. Unsupported platforms,
checker failures, timeouts and import failures raise `nytro.VerificationError`.

To reproduce the fixture and rejection tests from the repository root, install
the Rust toolchain, a C compiler and matching Python development headers, then run

```sh
cargo build --release --workspace
python3 benchmarks/test_verified_bundle.py -v
```

The Python suite skips on platforms missing the required Linux APIs.

## Pre-Verified Standard Library (`nytro.stdlib`)
- `nytro.stdlib.finance` (**19 APIs**, `--strict-fp` by default): `vwap`, `rolling_vwap`, `sharpe_ratio`, `sortino_ratio`, `max_drawdown`, `ewma_volatility`, `weighted_mid_price`, `order_book_imbalance`, `match_order_book`, `black_scholes_call`, `black_scholes_put`, `black_scholes_chain`, `implied_volatility`, `monte_carlo_var_cvar`, `check_pretrade_risk`, `pro_rata_allocate`, `apply_bps_fee`, `mul_div_floor`, `margin_requirement`.
- `nytro.stdlib.risk`: Curated alias exporting `check_pretrade_risk`, `RISK_DECISION_NAMES`, `monte_carlo_var_cvar`, `max_drawdown`, `ewma_volatility`, `margin_requirement`, `pro_rata_allocate`, `apply_bps_fee`, `mul_div_floor`.
- `nytro.stdlib.ml`: `rmsnorm`, `softmax`, `gelu`.
- `nytro.stdlib.codecs`: `crc32`, `validate_utf8`, `tokenize_json`, `deflate_decode_fixed`, `scan_protobuf`.
- `nytro.stdlib.data`: `nullable_sum_count`, `nullable_zscore`, `string_ascii_upper`.

## Console Commands
- `nytro verify <file.py> [--out-dir DIR] [--strict-fp]` — Verify + self-check with `nytro-check` + emit `.pyvir`/`.pyrcert`/`.smt2`
- `nytro build <file.py> --out-dir DIR [--backend c|rust|metal|cuda] [--strict-fp]` — Build verified `.abi3.so`
- `nytro audit-report <target> [--smt] [--strict-fp] [--format md|json] [--out FILE]` — Generate SR 11-7 / MiFID II compliance dossier + tamper check
- `nytro gpu-build <file.py> --out-dir DIR` — Emit `.metal`, `.ptx`, `.lean`
- `nytro lsp` — Start built-in LSP 3.17 stdio language server
- `nytro fix <file.py> [--apply] [--json]` — Self-healing CEGIS proof repair with Z3 counterexamples
- `nytro diff-proofs <files...> [--require-smt]` — PR proof-diff gate
- `nytro doctor [--json]` — Environment health & live compile/check self-test
- `nytro bundle <prefix>` — Write `<prefix>.nytro-bundle.json` for a built extension.
- `nytro-check --bundle <prefix>.nytro-bundle.json` — Independently check a bundle without loading its extension.
- `nytro-check <cert> --pyvir <vir> [--smt <smt2> --require-external]` — Independent zero-dep TCB
- `nytro-mcp` — Stdio JSON-RPC 2.0 MCP v2 server
- `nytro-serve <model.gguf> [--port 8080] [--slots 4] [--backend auto|metal|cuda|c] [--api-key KEY]` — Verified OpenAI-compatible LLM server

## `.pyrcert` Proof Rules (22 Formal Rules)
`NON_VACUOUS`, `BOUNDS_INT`, `BOUNDS_REL`, `BOUNDS_2D`, `BOUNDS_3D`, `DIV_BOUND`, `BOUNDS_SMT`, `OVERFLOW_INT`, `OVERFLOW_LOOP`, `DIV_NONZERO_INT`, `DIV_NONZERO_F64`, `LOG_DOMAIN_F64`, `FP_FINITE`, `WHILE_TERM`, `PAR_RACE_FREE`, `GPU_RACE_FREE`, `FLOAT_REASSOC_HIGHAM`, `AEGRAPH_REWRITE`, `POST_INT`, `POST_F64`, `BATCH_INVARIANT`, `CONSTANT_TIME`.
