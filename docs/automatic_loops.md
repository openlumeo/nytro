# Automatic loop optimization preview

`nytro optimize` is an experimental preview for a narrow set of Python numeric loops. It scans a trusted staging copy, emits transformed modules and a native extension, and retains the original Python path when an input guard declines native execution.

Use the benchmark below on representative workloads before deciding whether to keep a build. Results depend on input sizes, data validity, interpreter, compiler, and machine. Treat every speed result as workload-specific.

## Setup

The preview supports GIL-enabled CPython on Linux x86-64. It requires the active CPython development headers and a C compiler (`CC`, or `cc` by default). It also needs the native `nytro` and `nytro-check` binaries, available through the package, `PATH`, or `NYTRO_BIN` and `NYTRO_CHECK_BIN`. Proof generation and replay require Z3 or cvc5, available on `PATH` or through `NYTRO_SMT_SOLVER`.

Use a disposable staging project whose contents you trust. Keep the source tree free of symlinks. Keep the installed Nytro package and generated output immutable while importing or running the transformed project. Build output must be a new directory outside the source tree.

## Scan a source tree

```bash
mkdir -p ./build
nytro optimize scan ./staging-project --report ./build/scan-report.json
```

The report path must be new and outside the input tree. `scan` reads Python files without changing them and reports candidate loop sites. It only scans and never builds or executes an extension.

## Build

```bash
nytro optimize build ./staging-project --out ./build/optimized --mode direct --allow-fallback
```

`--allow-fallback` acknowledges that eligible calls can continue through Python when guards decline the native path. Proof checks still apply. Scalar C kernels are built from Nytro source, independently checked with `witnesses_bound=true`, and replayed with an external SMT solver before the adapter is compiled.

The output directory must be new. The build stages its work, validates proof and manifest evidence, and then publishes the completed tree. Source files with a recognized loop shape are transformed. Other files are copied into the output tree.

## Supported operations and bounds

Native dispatch requires an exact built-in `list`, with at most 1,000,000 rows. Booleans and integer subclasses are rejected by the native guards. Guard misses run the original Python loop.

- **Sum** supports exact integers from 0 through 1,000,000,000. The accumulated result can be at most 4,000,000,000,000,000,000.
- **Weighted sum** supports exact two-item tuples of exact integers, each from 0 through 1,000,000,000. The accumulated result can be at most 4,000,000,000,000,000,000.
- **Count** supports exact integers from 0 through 1,000,000,000 and an exact integer threshold in that same range. It counts rows where `x > threshold`.
- **Validation** supports exact integers from -1,000,000,000 through 1,000,000,000 and an exact limit from 0 through 1,000,000,000. It returns whether every value satisfies `0 <= x <= limit`. Negative values in the supported signed input range return `False`.
- **Price aggregation** supports exact three-item row tuples shaped as `(_, name, (x, y, z))`, an exact string model argument, exact string names equal to that argument, and exact integer fields from 0 through 10,000,000. Each column sum can be at most 4,000,000,000,000,000,000.
- **Observation projection** recognizes a narrow nested supplier loop and can project `enumerate(turn.usage)` pairs into the public list of `(thread_id, model, counts)` triples. Projection is eligible only for the expected plain object and exact field/container shapes, with immutable built-in values where fields are inspected. Unsupported values leave the original Python loop to run. A failed projection never partially appends rows before fallback.

Shapes, types, or values outside these domains decline native dispatch and preserve the Python implementation's behavior. Price dispatch also declines if the active module has replaced the built-ins `type`, `str`, or `int`.

## Modes and tradeoffs

`direct` decodes and consumes rows one at a time. `chunk` uses a bounded scratch buffer for up to 256 decoded rows, then consumes them. Validation keeps immediate early exit in both modes. Chunking can improve larger batches, while direct mode avoids staging rows. Workload measurements guide the choice. Small inputs can be dominated by dispatch and validation overhead.

The observation projection runs inside the existing observation pass and preserves its lock boundary. It leaves later pricing work outside that lock. A miss uses the original Python loop.

Weighted loops can resume after a safe prefix. Direct mode returns the accumulated prefix and a genuine list iterator positioned at the first unconsumed row. Chunk mode commits completed chunks. A decode miss resumes at the beginning of its uncommitted chunk, while an arithmetic-bound miss resumes at the first unconsumed row. If there is no completed prefix or a correctly positioned iterator cannot be obtained, the adapter reports a complete miss and Python reruns the original loop. Unsupported input types and values still use Python arithmetic from the resume point, preserving Python overloads and exceptions. Chunk mode may repeat up to one chunk of decoding after a decode miss.

Projection avoids copying a fresh output list. When the caller's row list is empty, the staged list becomes the returned list. Each projected `(thread_id, model, counts)` triple is still allocated. Exact acyclic triples are conditionally removed from GC tracking. GC stays enabled during normal operation and the measurements below.

The first import of a transformed module replays proof evidence before loading the native extension. This launches the checker and an external SMT solver, so import can cost substantially more than later function calls. `nytro optimize inspect` also replays proof evidence. Keep the built tree immutable during use.

## Inspect, run, and benchmark

```bash
nytro optimize inspect ./build/optimized
PYTHONPATH=./build/optimized python -m your_application
python benchmarks/bench_auto_loops.py --blocks 6 --seconds 0.2 --output ./build/auto-loop-benchmark.json
```

`inspect` verifies the output manifest, transformed-file hashes, proof artifacts, witness binding, and external SMT replay. Run the transformed project in a fresh process with the same immutable installation used to build it. The benchmark script builds its own fixtures and compares Python, direct, and chunk implementations across valid and fallback cases. Keep the Python baseline and compare end-to-end application results and timings for your workload.

## Recorded benchmark evidence

The following five cases were measured on an AMD Ryzen 5 5600H under WSL2 x86-64, GIL-enabled CPython 3.14.4, GCC 15.2.0, and Z3 5.5.0. Timed code was warmed before measurement. The campaign used ten paired seeds (43–52), 30 rotated blocks per seed, and at least 100 ms per variant per block. GC remained enabled. Import and proof/build time were excluded from the timed samples.

| Case | Rows/pairs | Reference µs | Direct µs | Chunk µs | Direct ratio (95% CI) | Chunk ratio (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `weighted_100k` | 100,000 | 3,746.907 | 781.335 | 875.008 | 4.810× [4.762, 5.000] | 4.308× [4.255, 4.433] |
| `weighted_tuple_fallback` | 4,096 | 134.350 | 134.082 | 134.435 | 1.000× [0.995, 1.003] | 0.999× [0.991, 1.002] |
| `weighted_late_fallback` | 4,096 | 136.321 | 22.786 | 33.840 | 5.991× [5.911, 6.001] | 4.068× [3.973, 4.085] |
| `weighted_interior_fallback` | 4,096 | 137.033 | 42.103 | 48.760 | 3.247× [2.873, 3.923] | 2.826× [2.551, 3.241] |
| `price_4096` | 4,096 | 1,434.740 | 221.382 | 210.793 | 6.430× [6.295, 6.531] | 6.774× [6.627, 6.873] |

Weighted-case ratios use the faster of the tested original Python loop and built-in generator for each seed. The reference column is the median of those per-seed references. Pricing ratios use the guarded Python batch in the local SDK fixture as the reference. Confidence intervals are 10,000 paired bootstrap samples of the median ratios. The tuple fallback is a guard-control case with measured parity and near-baseline overhead. For the other listed cases, both modes passed the campaign's configured lower-confidence-bound gates.

`price_4096` uses a guarded integer-batch control with one synthetic model, rates `(2, 1, 4)`, and 4,096 triples. It checks exact result and Decimal representation parity and records successful native preflight for direct and chunk. This synthetic control leaves production traffic uncharacterized. The measurement fixture starts from commit `cfbdbdcc4a6308425c91e70d30fca332f1bdd530` plus the local batch patch. The measured `costs.py` SHA-256 is `c0d19e137692b094c5b79f0b729293898532b604b52dc1e75abb23247f2cbc26`.

The evidence bundle contains `results/table.md`, `analyze.py`, `fixture-base.txt`, `measurement-fixture.patch`, and `fixture.sha256`. These results cover the listed synthetic and guarded loops. They make no application-wide speed claim.

## Current limits

- Linux x86-64 with GIL-enabled CPython, development headers, and a C compiler. Other platforms and runtimes are unsupported.
- Use trusted staging input. Symlinks are rejected. The tool expects cooperative project contents and provides no isolation boundary for hostile Python projects.
- Only the listed loop shapes and exact built-in types are recognized. Custom numeric classes, alternate containers, and other semantics stay on Python.
- Observation projection specializes one exact structural loop form and expected plain-object fields. Other SDK layouts and arbitrary object protocols are outside its scope.
- Validation, object access, extension dispatch, and proof replay remain real costs.
- Projection removes the fresh-list copy. It still allocates exact triples, and GC remains enabled.
- Scalar proofs establish the stated bounds and arithmetic operations. Structural audits check the transformed Python branches, while runtime checks hashes and replays proofs before loading the extension. Application-level correctness, every wrapper behavior, the host compiler, and performance improvement remain outside these checks.
