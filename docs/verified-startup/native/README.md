# Native verified startup results

## Repository version

**The repository version missed the consistent sub-1 ms P95 target.** Each batch contained 1,000 fresh launches of the static PIE built from this branch. CPU 6 was selected in the earlier prototype study. With an unrestricted parent the runtime still temporarily selects its current CPU when forking the checker. The clock includes this work.

| Parent placement | Three P95s in ms | Pooled P95 ms | Below 1 ms | Passing batches |
|---|---|---:|---:|---:|
| [CPU 6](samples/port-cpu6.csv) | 1.028 / 0.906 / 0.947 | 0.954 | 2,875/3,000 | 2/3 |
| [Unrestricted](samples/port-free.csv) | 1.260 / 1.225 / 1.114 | 1.207 | 2,355/3,000 | 0/3 |

[Batch summaries](port-summary.csv) use seed 55221 in both placements. Binary SHA-256 was `c655b05760df94f222be83e759ba697460624048f04323cedaf11a2bffe8dd60`. Each result includes successful checker replay and both callable smoke checks. Every accepted launch also passed 14 post-READY cases. These runs took place separately from the prototype campaigns. Host load varied and there is no paired causal comparison between the two versions.

## Historical prototype

On one Linux x86-64 WSL 2 machine, a fresh CPU-local verifier and statically linked kernel passed **all nine 1,000-launch batches with the benchmark parent pinned to CPU 6**. With an unrestricted parent only **six of nine** passed. A batch passes when its launch-to-READY P95 is strictly below 1 ms. The pooled P95 alone hides the failures.

These are measurements of the original research prototypes based on `326d2f2`, before the [repository port](https://github.com/openlumeo/nytro/tree/cd8a4b247e81cfd169a1b33e03e4e6890fb3d275/experiments/verified_startup/native/). The port makes paths configurable and removes timing from the pinned descriptor. Its binary can differ. The data describes a single two-function receipt scanner on an AMD Ryzen 5 5600H, Ubuntu WSL 2, Linux 6.18.33.1, CPython 3.14.4 for the control and Rust 1.99.0. No application-wide or portable latency guarantee follows.

### Prototype scheduling experiment

The runtime temporarily selects its current CPU before forking. Its verifier child inherits that placement, closes unrelated descriptors and replays the certificate. The parent restores its original CPU mask, waits for the checker to exit, validates its receipt and calls both functions on empty input before READY. The local variant also changes pipe handling. This experiment does not isolate affinity as the sole cause.

| Parent | Campaign and data | Three P95s in ms | Passing batches |
|---|---|---|---:|
| CPU 6 | [Paired](samples/local-compare6.csv) | 0.904 / 0.845 / 0.868 | 3/3 |
| CPU 6 | [Confirmation](samples/local-pinned-confirm.csv) | 0.886 / 0.875 / 0.873 | 3/3 |
| CPU 6 | [Rebuilt holdout](samples/local-rebuild-cpu6.csv) | 0.835 / 0.815 / 0.876 | 3/3 |
| Unrestricted | [Paired](samples/local-compare.csv) | 1.251 / 0.979 / 0.978 | 2/3 |
| Unrestricted | [Confirmation](samples/local-unrestricted-confirm.csv) | 1.010 / 0.964 / 0.948 | 2/3 |
| Unrestricted | [Rebuilt holdout](samples/local-rebuild-open.csv) | 0.911 / 0.925 / 1.007 | 2/3 |

| Parent | Under 1 ms | Median ms | P95 ms | P99 ms | Maximum ms |
|---|---:|---:|---:|---:|---:|
| CPU 6 | 8,806/9,000 | 0.636 | 0.861 | 1.108 | 1.767 |
| Unrestricted | 8,592/9,000 | 0.793 | 0.991 | 1.224 | 2.644 |

For each pool combine the `local-ready` and `local-rebuilt` rows from the three corresponding files. Both names refer to binary SHA-256 `74d080b0f33dcb651b15e6d4d481bda3528890f7da18730ae6abe42e8ed8868f`. The additional `receipt-scan` rows in the paired files are a different static control. Its three unrestricted P95s were 1.388 / 1.064 / 1.101 ms and its CPU 6 P95s were 0.981 / 0.926 / 0.922 ms. A separate unrestricted SCHED_BATCH experiment reached 1.055 / 1.031 / 0.969 ms and is excluded from both pools.

### Prototype comparison with Python

[Randomized matrix](samples/current-matrix.csv), unrestricted, 3 × 100 samples per arm. All three builds used byte-identical PyVIR, certificate and SMT files, with two functions and six obligations. The Python reference and external native path used the same checker executable. The external arm ran the checker before loading a pinned native shared object. The static arm used an isolated child forked from a freshly executed trusted program. The static archive was pinned during the build. Each launch rechecked the embedded proof. This changes the trust boundary from independently executing the checker and checking an external library on every launch.

| Arm | Median ms | Pooled P95 ms | Three P95s in ms |
|---|---:|---:|---|
| Lean Python with native checker launcher | 17.302 | 27.110 | 28.607 / 26.124 / 21.623 |
| Native shared library and external checker | 4.860 | 6.493 | 6.758 / 6.660 / 5.348 |
| Static Rust entry before local scheduling | 0.987 | 1.423 | 1.536 / 1.457 / 1.111 |

The Python control took 19.1 times as long as the static control at pooled P95. Comparing the Python number to the final fixed-CPU result would mix experiments. The five-obligation [older study](../README.md) used a different compiler snapshot.

## Other trials and failures

[All 153 batch summaries](batches.csv) cover 58 completed data files. Only the main comparisons above include individual rows. Diagnostic and superseded arms remain in the summary. Some use different trust or timing boundaries. The `pass` field only tests the latency threshold. It does not certify a configuration.

- The original static executable, also called `static-v2`, passed on CPU 6 at 0.863 / 0.994 / 0.897 ms. Its repeat missed at 2.222 / 1.864 / 1.906 ms, and unrestricted results were 2.049 / 2.971 / 2.269 ms. CPU 6 was selected after screening the 12 logical CPUs. The selected CPU and short campaigns limit generalization.
- In the native matrix, each arm ran 600 times per placement. Unrestricted / CPU 6 pooled P95 in ms was 2.105 / 1.778 for the dynamic Rust entry, 1.362 / 1.062 for static Rust, 1.437 / 1.085 for a static C entry with Rust checker and 1.348 / 1.088 for its compact build. The latter used LTO, section garbage collection and packed relocations. Optimizing Rust for size and packing relocations each missed two of three CPU 6 screening batches.
- Files named `early-*`, `diag-parent` and `python-smoke` are development screens. The parent-preflight arm did not isolate proof replay in a child. A Python smoke run with strings instead of byte buffers failed parity. An incomplete external-control run stopped during relinking. Both failures were excluded before restarting against frozen inputs.
- The PR carries the CPU-local runtime and driver. The other launcher and compiler variants in this table are historical controls.

## Measurement and safety

The C parent times from before pipe setup and posix_spawn to receiving the complete READY line, using CLOCK_MONOTONIC_RAW. Each launch creates a new process. File pages may remain cached. The parent only accepts a row after the exact DONE 14 message and successful exit. The 14 parity cases are outside the READY interval. They include byte boundaries and supplementary characters at either end of a long input. The application scan itself is outside this benchmark.

Raw `ns` and `total_ns` are nanoseconds. Summary times are microseconds. P95 uses linear interpolation at 0.95 × (n−1). PIDs identify samples within a run and can recur in different files. Run the [summarizer](https://github.com/openlumeo/nytro/blob/cd8a4b247e81cfd169a1b33e03e4e6890fb3d275/experiments/verified_startup/native/bench/summarize.py) on the individual files to reproduce batch quantiles.

The original compiler artifacts passed 1,080 valid calls and 16 boundary checks. The local release tests rejected changed embedded PyVIR, certificate and descriptor bytes before READY, and a changed archive before link. Separate controls exercised a slow checker, changed shared object and incomplete messages. The two rebuilds matched exactly on this host. No external solver ran in the timed loop. Before wider use, repeat on additional compiler outputs and native Linux under sustained load, and independently review the deployment trust model.
