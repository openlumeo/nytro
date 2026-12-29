# Native READY benchmark

This directory contains the fresh-process protocol benchmark, its smoke suite, the raw-CSV verifier, and a lightweight Python reference arm. It does not build or edit Nytro production code.

## Build and smoke

From the repository root in Ubuntu WSL:

```bash
bash experiments/verified_startup/native/bench/smoke.sh
/usr/bin/python3.14 -I -S -B experiments/verified_startup/native/bench/summarize.py --self-test
```

The smoke suite builds its benchmark binary under a fresh temporary directory and removes it on exit. For a reusable binary, choose a scratch path explicitly:

```bash
BENCH_BIN=/var/tmp/nytro-verified-startup-native-bench/bench \
  bash experiments/verified_startup/native/bench/build.sh
```

## Compare a standalone native executable with the staged Python arm

Use an existing private `verified_startup` stage that contains `client/nytro_client.py`, `proof/receipt_scan.nytro-bundle.json`, and the verified extension. The Python control is copied into that stage’s `client` directory so the benchmark can execute it directly as an absolute arm path. It imports only `sys` before the timed `nytro_client` import, uses the fixed six-obligation fixture manifest, prints READY after proof verification and callable/manifest checks, then runs the same 14 cases and prints DONE. There is no wrapper shell in the measured child.

```bash
bench_dir="$PWD/experiments/verified_startup/native/bench"
stage=/absolute/path/to/existing/private/stage
native_arm=/absolute/path/to/native/exec-ready
bench_bin=/var/tmp/nytro-verified-startup-native-bench/bench
raw=/var/tmp/nytro-verified-startup-native-bench/raw.csv
summary=/var/tmp/nytro-verified-startup-native-bench/summary.csv

BENCH_BIN="$bench_bin" bash "$bench_dir/build.sh"
install -m 700 "$bench_dir/python-control.py" "$stage/client/python-control.py"
"$bench_bin" 2 100 20261231 "$native_arm" "$stage/client/python-control.py" > "$raw"
/usr/bin/python3.14 -I -S -B "$bench_dir/summarize.py" "$raw" > "$summary"
cat "$summary"
```

`bench.c` requires every fresh child to emit exactly `READY\nDONE 14\n`, then close the pipe and exit zero. The CSV stores per-child launch-to-READY `ns` and launch-to-exit `total_ns`; arms are shuffled by the reproducible seed. It uses a 3 second deadline and preserves failed samples as errors rather than silently dropping them. The summarizer validates balanced arm/batch/round rows, reports Type 7 median/P95/P99 and a Wilson lower bound for samples under 1 ms, and marks P95 below 1 ms as pass. Retain the raw CSV with any reported summary.

The Python arm pins the fixture PyVIR SHA-256 `a5f89de3c55d4209c39e30c11f844a6a316b2b0244903098cff64fb23a8cb418`; update this control only when the shared fixture changes deliberately. Results describe fresh process startup on the tested host and stage, not a general application speedup.
