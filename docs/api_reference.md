# Nytro API, CLI & `.pyrcert` Rule Reference

[Nytro website](https://nytro.openlumeo.com/)

## Python Types & Contracts (`from nytro import ...`)
- **Decorators:**
  - `@verified(backend="c"|"rust"|"metal"|"cuda", target="...", strict_fp=False, infer=False, autograd=False)`
  - `@verified_struct` (stack value records & zero-copy `Slice[Struct]` / `MutSlice[Struct]`)
  - `@verified_udf(mode="aggregate"|"map"|"string", out_dtype=...)` (zero-copy Apache Arrow C Data Interface)
- **Scalars:** `i64`, `i32`, `i8`, `u8`, `f64`, `f32`, `f16`, `bool`, `None`
- **Buffers & Collections:** `Slice[T]`, `MutSlice[T]`, `Slice2D[T]`, `MutSlice2D[T]`, `Slice3D[T]`, `MutSlice3D[T]`, `Slice[Struct]`, `MutSlice[Struct]`, `LocalArray[T, N]` (`local_array(T, N)`, `1 <= N <= 65536`), `Tuple[T0, T1, ...]`
- **Contracts:** `requires(...)`, `ensures(...)` (supports `ensures(result.<field> >= 0)` & `ensures(finite(result.<field>))`), `all_in(buf, lo, hi)` (integer, `f32` and `f64` buffers), `finite(x)`, `invariant(...)`, `decreases(...)`, `secret(...)` (`RULE CONSTANT_TIME`)
- **Builtins:** `sqrt`, `exp`, `log`, `tanh`, `sin`, `cos`, `abs`, `min`, `max`, `u32`, `ushr`, `popcount`, `ctz`, `bitrev`, `prange`, `gpu_grid`, `len`, `rows`, `cols`, `dim0`, `dim1`, `dim2`
- **Runtime Acceleration Helpers:**
  - `nytro.attest_bounds(target, arr, lo, hi, make_readonly=True)` / `nytro.attest_finite(target, arr, make_readonly=True)` / `nytro.attest_clear(target)` — $O(1)$ read-only buffer guard attestation.
  - `nytro.metal_pin`, `nytro.metal_batch` — Apple Silicon unified-memory pinning & 1-commit GPU batching.
  - `nytro.cuda_pin`, `nytro.cuda_batch`, `nytro.cuda_graph_run` — Zero-CUDA-SDK persistent VRAM pinning, deferred-sync batching, & CUDA Graph capture/replay.
  - `nytro.patch_huggingface(model)` — 1-line No-Proof-No-Patch HuggingFace hardener.
  - `nytro.load_verified_bundle(bundle_path, *, timeout=2.0)` — Cross-platform PEP 740 verified bundle rechecker & loader.

## GPU Launch Controls

CUDA hints on `@verified(backend="cuda")` / `@verified_module` (they do not change the verified `PyVIR`):

| Argument | Environment | PTX / effect |
|---|---|---|
| `maxnreg=16..255` | `NYTRO_CUDA_MAXNREG` | `.maxnreg` |
| `max_occupancy=1..32` | `NYTRO_CUDA_MINNCTAPERSM` | `.minnctapersm` (adds `.maxntid 256, 1, 1` if unset) |
| `maxntid=(x, y, z)`, product 256..1024 | `NYTRO_CUDA_MAXNTID` | `.maxntid` |
| `pdl=True` | `NYTRO_CUDA_PDL=0\|1` (run time, wins) | Programmatic Dependent Launch on `sm_90+` |

- `nytro.cuda_info(fn)["zero_local_stack_proved"]`: `nytro-checker` found no `.local` memory in the PTX. Kernels that declare a `LocalArray` report `False`.
- `nytro.cuda_info(fn)["max_local_bytes_per_thread"]`: per-thread local memory after driver JIT, including register spills. A tight `maxnreg` can make this non-zero even when the PTX audit passes. `-1` means unknown.
- `nytro.rocm_set_stream(fn, stream)`: thread-local HIP stream for live `kDLROCM` tensors (`0` = default stream, `None` = clear).
- `NYTRO_ROCM_HSACO_DIR`: prebuilt code objects named `<hip_sha256>-<arch>.hsaco`, with `:`, `+` and `-` in the arch written as `_`, `P` and `M`. These files are trusted, so point it only at a directory you control. `NYTRO_ROCM_CACHE_DIR` moves the compile cache (default `~/.cache/nytro/hsaco`).
- `NYTRO_ROCM_STRICT_FINITE=1`: reject `requires(finite(x))` on live ROCm tensors, which is otherwise not checked on the device (as with `NYTRO_CUDA_STRICT_FINITE`).

## Loading a Prebuilt Verified Bundle (`load_verified_bundle`)

`nytro.load_verified_bundle(bundle_path, *, timeout=2.0)` re-verifies and loads
a native extension module packaged by `nytro bundle <prefix>`:

```python
import nytro

scan = nytro.load_verified_bundle("/opt/kernels/v1/receipt_scan.nytro-bundle.json")
assert scan.literal(b"hello") == 1
assert scan.supplementary(b"hello") == 0
```

Keep the original v1 bundle JSON, compiled extension (`.abi3.so` on Linux/macOS
or `.pyd` on Windows), `.pyvir`, and `.pyrcert` together as regular files
without symlinks. Every call runs `nytro-check --bundle` to check all three
artifact SHA-256 digests in constant time and verify the certificate against the
PyVIR, requiring exit status `0`, a matching report, `completeness_audited=true`,
and `witnesses_bound=true` before loading native code. It then verifies the
loaded module's `__nytro_manifest__()` against the bundle and certificate. The
`.smt2` sidecar is outside `--bundle` verification.

**Trust model:** Bundle hashes bind artifacts together, not publisher identity,
and native initialization can run before the manifest check. Keep the bundle
directory immutable for the lifetime of the process (deploy updates to a fresh
directory) and resolve `nytro-check` from a trusted location (`_bin/`, build
directory, `PATH`, or `NYTRO_NYTRO_CHECK_BIN`).

On Linux Python 3.13+ with default `SIGCHLD`, the loader uses a low-overhead
`posix_spawn` + `pidfd` + `POSIX_SPAWN_CLOSEFROM` fast path; on macOS, Windows,
Linux Python 3.9–3.12, or custom `SIGCHLD` setups, it uses a bounded-output
`subprocess.Popen` path with the same fail-closed timeout and reaping checks.
Invalid timeouts raise `ValueError`; verification, timeout, or import failures
raise `nytro.VerificationError`.

### Errors
- `nytro.VerificationError`: the proof or its certificate was rejected. `code` names the rule.
- `nytro.ToolchainError`: the C, Rust, Metal, CUDA or ROCm toolchain is missing or failed (`code == "TOOLCHAIN_ERROR"`). It is a subclass of `VerificationError`, so catch it first to tell the two apart.

### `nytro.AdaptiveDispatcher`
`AdaptiveDispatcher(native_fn, fallback_fn, *, min_size=0, size_fn=None, window=16, max_fallback_rate=0.5, reprobe_every=32)` calls `native_fn` and falls back to `fallback_fn`. `native_fn` declines an input by returning `None`, or by returning or raising `FallbackSignal(reason)`. Other exceptions reach the caller. `min_size` applies to the first argument, passed by position or keyword. If too many calls in a window decline, native calls are skipped and tried again every `reprobe_every` calls. `stats()` returns the counters.

## Pre-Verified Standard Library (`nytro.stdlib`)
- `nytro.stdlib.finance` (**19 APIs**, `--strict-fp` by default): `vwap`, `rolling_vwap`, `sharpe_ratio`, `sortino_ratio`, `max_drawdown`, `ewma_volatility`, `weighted_mid_price`, `order_book_imbalance`, `match_order_book`, `black_scholes_call`, `black_scholes_put`, `black_scholes_chain`, `implied_volatility`, `monte_carlo_var_cvar`, `check_pretrade_risk`, `pro_rata_allocate`, `apply_bps_fee`, `mul_div_floor`, `margin_requirement`.
- `nytro.stdlib.risk`: Curated alias exporting `check_pretrade_risk`, `RISK_DECISION_NAMES`, `monte_carlo_var_cvar`, `max_drawdown`, `ewma_volatility`, `margin_requirement`, `pro_rata_allocate`, `apply_bps_fee`, `mul_div_floor`.
- `nytro.stdlib.ml`: `rmsnorm`, `softmax`, `gelu`.
- `nytro.stdlib.codecs`: `crc32`, `validate_utf8`, `tokenize_json`, `deflate_decode_fixed`, `scan_protobuf`.
- `nytro.stdlib.data`: `nullable_sum_count`, `nullable_zscore`, `string_ascii_upper`.
- `nytro.stdlib.text`: `has_supplementary`, `has_supplementary_or`, `stem_english`, `stem_english_batch`, `get_porter2_batch_u8`, `normalize_text`, `collapse_ascii_ws_u8`, `extract_first_json_object`, `json_object_span_u8`, `jaro_winkler_cdist_u8`.
- `nytro.stdlib.stats`: `binary_average_precision_u8`, `hamming_distance_matrix_u8`, `group_advantage_norm_f64`, `csr_scatter_f32`, `inv_freq_weights_f64`.
- `nytro.stdlib.audio`: `pcm16_mix_gain_clip_u8`, `pcm16_rms_dbfs_u8` (raw bytes or `int16` arrays).
- `nytro.stdlib.vision`: `box_iou_matrix_f32`, `polygon_contains_points_f32`.
- `nytro.stdlib.serving`: `sliding_window_rate_check_i64`.
- `nytro.stdlib.reduce`: `cosine_similarity_scaled_f64`, `batch_cosine_similarity_f64`.
- `nytro.stdlib.mxfp`: `dequant_mxfp8_f32`, `quant_mxfp8_u8`, `dequant_mxfp4_f32`, `quant_mxfp4_u8`, `mxfp8_gemm_f32`, `mxfp8_matvec_f32`, `BlockScale`, `FlexScale`.
- `nytro.stdlib.reduce.tp_fixed_order_sum_rmsnorm_f32`: see below.

### `nytro.stdlib.mxfp`: MXFP8 and MXFP4

```python
from nytro.stdlib import mxfp

codes, scales = mxfp.quant_mxfp8_u8(x)            # x: f32 [rows, cols]
y = mxfp.dequant_mxfp8_f32(codes, scales)         # exact decode
z = mxfp.mxfp8_gemm_f32(codes, scales, rhs)       # decode(codes) @ rhs
```

Every 32 elements of a row share one E8M0 scale byte `s`, worth `2**(s - 127)`; `scales` has shape
`[rows, ceil(cols / 32)]`. MXFP8 codes are E4M3FN bytes. MXFP4 codes are E2M1, two per byte with the even
element in the low nibble, so `cols` must be even. NumPy arrays and CPU or CUDA `torch.Tensor`s are accepted.

- **Decoding** is exact for every finite result, including `-0.0` and subnormals.
- **Quantizing** uses the smallest scale that avoids saturation and rounds half to even. It never emits an
  E4M3FN NaN code. NaN / Inf input raises on host arrays; on live CUDA tensors its block gets scale `0xFF`.
- **Non-finite results** come from NaN codes (`0x7F`, `0xFF`), the NaN scale (`0xFF`), or f32 overflow:

| `on_nonfinite` | Result | Host sync on CUDA |
|---|---|---|
| `"raise"` (default) | `ValueError` | yes |
| `"propagate"` | IEEE NaN / Inf | no |
| `"clamp"` (decode only) | NaN becomes 0, overflow becomes +/-FLT_MAX; proved by `ensures(finite(out))` | no |

`nytro.torch_bridge.register_mxfp_ops()` registers `torch.library` custom ops with fake kernels for
`torch.compile`. They accept `"propagate"` (default) and `"clamp"`.

### `nytro.stdlib.reduce.tp_fixed_order_sum_rmsnorm_f32`

`tp_fixed_order_sum_rmsnorm_f32(partials, weight, eps=1e-6, *, rank_ids=None, out=None, out_status=None)`
adds tensor-parallel partials `[tp, rows, hidden]` (or `[tp, rows * hidden]`) in rank order `0..tp-1`, then
applies RMSNorm. On a given backend the output bits of a row do not depend on the batch size, and
`rank_ids` makes them independent of the order in which partials arrived.

It needs the individual partials, so gather them (all-gather) instead of all-reducing. This costs `tp` times
the memory of an all-reduce result. A row that leaves the f32 range raises; for CUDA Graph capture pass an i32
`out_status[rows]` buffer to avoid the host read, and check it later.

## Plugins (`nytro.plugins`)

External packages register a `BackendPlugin` under the entry-point group `nytro.backends`, or a `StdlibPack`
under `nytro.stdlib_packs`.

```python
from nytro import plugins

plugins.list_plugins()                                # does not import them; .error explains rejections
fn = plugins.load_backend_plugin("tileir").compile(my_kernel)
pack = plugins.load_stdlib_pack("omni")               # pack.kernels["name"]
```

```python
# in the pack's own package
PACK = StdlibPack("omni", {"triple": PackKernel(pyvir_sha256="<64 hex>", bundle="/path/triple.nytro-bundle.json")})
```

- Core Nytro verifies a kernel before a backend sees it, and replays the certificate with `nytro-check`.
- The PyVIR, certificate and binary manifest must all match the expected `pyvir_sha256`.
- PTX text in the binary must pass the zero-`.local` audit (`nytro ptx-audit <file.ptx>`). There is no opt-out.
- Duplicate, malformed and built-in names are rejected with a `PluginError` whose `code` gives the reason.

Loading a plugin runs its Python code, and a hostile binary can lie about its manifest. These checks catch
mistakes and unverified kernels; they do not make an untrusted package safe to install.

## Benchmark Receipts (`nytro.testing`)

```python
from nytro import testing

r = testing.paired_bench(baseline, candidate, rounds=30)        # alternates AB / BA
s = testing.roofline_bench(step, bytes_moved=n, peak_gbps=300.0, target_kernel=kernel)
testing.write_receipt([r, s], "receipt.json", "receipt.csv")
```

- `paired_bench` reports medians, p95, `speedup` (`a / b`) and `delta_pct` (negative means `b` is faster).
- `roofline_bench` reports GB/s, TFLOP/s, `pct_roofline` against the peaks you pass, and on CUDA
  `stack_delta_bytes`: the change in `CU_LIMIT_STACK_SIZE` across warmup and all rounds.
- `device="auto"` selects CUDA only if this process has already initialized it through torch. Pass
  `device="cpu"` to time host code in such a process.
- A value that could not be measured is `None`, not 0.

### `nytro.stdlib.text.has_supplementary`

`has_supplementary(text: str) -> bool` is a host-Python predicate equivalent to
`any(ord(char) > 0xFFFF for char in text)`. It returns `True` when the string
contains a supplementary-plane code point. It does not classify emoji:

```python
from nytro.stdlib.text import has_supplementary

has_supplementary("𝄞")             # True: U+1D11E
has_supplementary("e\u0301")       # False: both code points are in the BMP
has_supplementary("\u2764")        # False: BMP heart symbol, despite emoji use
has_supplementary("\ud83d\ude00") # False: two surrogate code points
```

Exact `str` values get an ASCII check first. Strings through 1,024 code points
use regex directly. Longer strings regex-check the first 256 code points, then
probe progressive blocks beginning at 1,024 code points and growing by four up
to 65,536. ASCII blocks skip encoding; other blocks use strict UTF-16-LE length
checks. A surrogate encoding error resumes regex search from that block. The
long path uses one temporary substring and encoded byte string at a time.
`str` subclasses retain Python iteration behavior; non-strings raise `TypeError`.
This is host Python, not a verified kernel, and does not replace existing code
unless a caller opts in. Long no-match and late-match strings still require a
long scan.

### `nytro.stdlib.text.has_supplementary_or`

`has_supplementary_or(text: str, forbidden: str) -> bool` combines the
supplementary-code-point check with a search for one exact `str` character:

```python
from nytro.stdlib.text import has_supplementary_or

has_supplementary_or("hello\nworld", "\n")  # True
has_supplementary_or("hello", "\n")         # False
has_supplementary_or("hello𝄞", "\n")       # True
```

Use it only when both checks are independently required. Do not use it for
document-aware selection or a collapsed caret when a supplementary character
alone is acceptable. `forbidden` must be an exact `str` of length one;
non-strings raise `TypeError` and other lengths raise `ValueError`. String
subclasses preserve containment-before-iteration behavior. Exact strings check
the first code point and a 256-code-point supplementary prefix before searching
the remainder for `forbidden`, then use bounded tail checks.

## Console Commands
- `nytro verify <file.py> [--out-dir DIR] [--strict-fp]` — Verify + self-check with `nytro-check` + emit `.pyvir`/`.pyrcert`/`.smt2`
- `nytro build <file.py> --out-dir DIR [--backend c|rust|metal|cuda] [--strict-fp]` — Build verified `.abi3.so`
- `nytro bundle <prefix>` — Package compiled extension + `.pyrcert` + `.pyvir` + `.smt2` into a `.nytro-bundle.json` attestation bundle
- `nytro audit-report <target> [--smt] [--strict-fp] [--format md|json] [--out FILE]` — Generate SR 11-7 / MiFID II compliance dossier + tamper check
- `nytro gpu-build <file.py> --out-dir DIR` — Emit `.metal`, `.ptx`, `.lean`
- `nytro lsp` — Start built-in LSP 3.17 stdio language server
- `nytro fix <file.py> [--apply] [--json]` — Self-healing CEGIS proof repair with Z3 counterexamples
- `nytro diff-proofs <files...> [--require-smt]` — PR proof-diff gate
- `nytro doctor [--json]` — Environment health & live compile/check self-test
- `nytro-check <cert> --pyvir <vir> [--smt <smt2> --require-external] [--bundle <prefix>]` — Independent zero-dep TCB
- `nytro-mcp` — Stdio JSON-RPC 2.0 MCP v2 server
- `nytro-serve <model.gguf> [--port 8080] [--slots 4] [--backend auto|metal|cuda|c] [--api-key KEY]` — Verified OpenAI-compatible LLM server

## `.pyrcert` Proof Rules (22 Formal Rules)
`NON_VACUOUS`, `BOUNDS_INT`, `BOUNDS_REL`, `BOUNDS_2D`, `BOUNDS_3D`, `BOUNDS_SMT`, `OVERFLOW_INT`, `OVERFLOW_REL`, `CAST_FLOAT_INT`, `DIV_NONZERO_INT`, `DIV_NONZERO_F64`, `LOG_DOMAIN_F64`, `FP_FINITE`, `WHILE_TERM`, `PAR_RACE_FREE`, `GPU_RACE_FREE`, `FLOAT_REASSOC_HIGHAM`, `AEGRAPH_REWRITE`, `POST_INT`, `POST_F64`, `BATCH_INVARIANT`, `CONSTANT_TIME`.

`CAST_FLOAT_INT <type> LO <i> HI <i>` covers `i64(x)`, `u8(x)` and the other integer casts of a float. `x` must not be NaN, and its value rounded toward zero must fit the type; otherwise the error is `CAST_OUT_OF_RANGE`. `min` and `max` do not reliably remove NaN, so test for it before the clamp:

```python
v: f32 = x[i]
if isnan(v):
    v = 0.0
out[i] = u8(min(max(v, 0.0), 255.0))
```

`requires(finite(x))` or `requires(all_in(x, lo, hi))` also rules NaN out. Assigning a float to an integer variable, buffer or result without a cast is a `TYPE_MISMATCH`. A cast of a float inside `decreases` or `invariant` is always rejected; assign it to a variable first.

`POST_F64` covers comparisons of a float result with constants and lengths (`ensures(result >= 0.0)`, `ensures(result > 0.0 and result <= 1.0)`, `ensures(result[1] != 0.0)`). NaN satisfies none of them, so the inputs usually need `requires(finite(x))`. Other forms, such as `ensures(result >= y)` or `or`, are rejected.

`POST_INT` covers comparisons (also joined by `and`) between linear expressions of integer results, integer parameters, lengths and constants: `ensures(result <= len(x))`, `ensures(0 <= result and result < n)`, `ensures(result[0] + result[1] == rows(out))`. A parameter means the value the caller passed. Every path must return a value. Results that may overflow are unknown, so products of lengths usually need `requires` limits on them. Anything else in `ensures` is rejected, never skipped.
