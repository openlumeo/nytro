# Historical startup evidence

This directory records experiments performed against Nytro commit `879933a449b1d5db22bd08824f1b6cab3a78bb39`. That is the benchmarked source snapshot, not the later upstream base used by this pull request. These measurements explain the startup experiment. They are not benchmarks of this pull request against current `main`.

## Goal and result

The goal was to reduce fresh verified bundle readiness, preserve full independent proof checking, and test whether a new process could consistently meet P95 below 1 ms. On the tested small `receipt_scan` C11 bundle under WSL 2 with CPython 3.14.4, the goal was not reached.

The strongest public-client confirmation was 25.233 ms P95 for the combined minimal-import client and native checker launcher. The full Nytro package measured 66.358 and 66.401 ms P95 in the two control batches. The minimal-import path measured 27.281 and 28.878 ms. The package control took 2.43× and 2.30× as long at P95. All 1,000 public-client confirmation samples remained above 1 ms. These historical WSL measurements are not claims about native Linux or other workloads.

The custom C checker launcher did not explain most of the gain. The minimal-import verifier path contributed the consistent reduction. Embedding CPython was slower in the screening matrix. A native relay launching the Python client was measured separately because process and timer boundaries differ.

## Files

- `aggregate.csv` contains medians, interpolated P95, maxima, and strict below-1-ms counts for every supplied source aggregate.
- `raw-samples.csv` contains sanitized JSON sample rows. Timing fields ending in `_us` are microseconds. Earlier JSON also retains process wall time in its original milliseconds field.
- `checker-samples.csv` contains the independent checker microbenchmarks. Exclude rows with warmup=True for the reported medians. The padded fixture adds 256 KiB of whitespace and updates the proof bindings.

No host names, user names, home paths, checker paths, or proof paths are included in the CSVs. PIDs are only comparable within each dataset.

## Datasets and arms

| Dataset | Arms | Meaning |
|---|---|---|
| `Nytro-D-summary` | prior baseline and launch variants | Earlier command-line and bundle readiness measurements. Source CSV contains aggregates only. |
| `Startup-summary` | CPU masks, waits, PGO, and layouts | Earlier scheduling and verifier-stage studies. Source CSV contains 23 file groups, including screens. |
| `timing-1/2` | subprocess stock, API stock, API optimized | First public-loader comparison before strict ASCII byte decoding. The final-1/2 batches supersede these results. |
| `final-1/2` | same three arms | Fresh Python each sample. Subprocess arm swaps only the checker launcher. API arms use complete loader. |
| `matrix` | stock, nosite, slim, native, embed | Screening experiment. Its initial native build logged a CRLF shell error after producing a shared object. Treat this arm as exploratory. Embedded CPython was slower than the direct slim path. |
| `confirm-1/2` | stock, slim, native, lean, lean_native | Direct fresh-process confirmations after rebuilding. Lean uses the minimal-import verifier. Native swaps the Python checker subprocess launcher for a C launcher. |
| `confirm-relay-1/2` | slim, lean, lean_native | Native relay launches each Python client. Each Python client independently launches the checker. |
| `client-1/2` | stock, client, client_native, client_lean, client_both | Fresh-process test of the public standalone API. |
| `floor-samples` | isolated Python, no-site Python, frozen modules, printf | Launch-only diagnostic with no verification. It is not a lower bound for verified readiness. |

## Clock boundaries

In matrix and confirmation JSON, `launch_to_ready_us` starts in the parent just before Popen and stops upon receiving the child's flushed READY record after proof replay, extension load, and embedded-manifest validation. `internal_verified_ready_us` starts inside the child after arm-specific imports and ends when the verified loader returns. `process_total_to_parity_exit_us` includes later kernel tests and shutdown. The native relay adds `native_parent_dispatch_us`, which starts inside the relay before pipe setup and checker spawn. Its outer clock includes relay startup. These clocks are distinct.

Public-client tests also use a fresh interpreter and checker. Their internal interval includes client API setup, so compare end-to-end P95 across public-client arms. Do not compare that internal interval directly with the earlier slim harness, which starts after importing the verifier.

Earlier startup summary CSVs preserve their original measurement definitions. The timing and final JSON runs use isolated CPython and one new checker execution per row. Filesystem pages may be warm. No run establishes cold-cache latency.

P95 uses linear interpolation at (n-1)*0.95. Below 1 ms means strictly less than 1,000 microseconds. Maxima retain outliers. WSL measurements do not guarantee host-wide scheduling performance.

## Safety and validation

Final loader tests exercised valid receipt_scan loading and function parity, malformed and duplicate bundle fields, changed extension bytes, omitted certificate obligations, wrong and oversized checker responses, wrong exit status, checker timeout, reaping and descriptor cleanup, unsafe SIGCHLD refusal, concurrent calls, four loader combinations, and CLI success, rejection, and help.

The earlier nine-file verifier patch passed all 81 full CI stages under GCC 13.4. Z3 checked 30 modules, 2,504 obligations, and 1,397/1,397 UNSAT conditions, and rejected a tampered condition. That run predates these later startup prototypes. The opt-in prototype client suite passed seven tests in a private WSL stage. Every retained startup confirmation row passed 14 post-ready parity calls and manifest checks.

A separate GCC 15 CUDA compatibility patch passed its targeted Rust regression test and standalone Qwen2.5 fixture. The complete CI pass used GCC 13.4. This compatibility change is separate from the startup experiment.

## Limits

Measurements use one small prebuilt proof bundle, one WSL 2 machine, and CPython 3.14.4. They do not measure native Linux, larger kernels, cold storage, production traffic, contention, or broad hardware. A benchmark-only subprocess reference captures output before its size check and is not the production safety implementation. The optimized loader still runs the independent checker and full bundle gate. It does not cache a verdict or pre-start a verifier.

Treat these results as historical motivation for an opt-in research path. Re-run on the current PR base and representative deployment workloads before making performance or compatibility claims.
