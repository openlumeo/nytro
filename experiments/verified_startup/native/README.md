# Standalone verified receipt scanner

This opt-in experiment uses Nytro’s existing C11 library emitter for a fixed two-function example. The Linux x86-64 executable needs no Python installation at runtime. The build and tests use Python. Nothing here changes the default loader, decorators or wheel.

## Build and verify

Use a trusted checkout on Linux x86-64 with GCC, static glibc development files, GNU binutils, Rust 1.88 or newer, Cargo, Bash, coreutils and Python 3.11+. The runtime uses Linux pidfds, close_range, and CPU affinity. The optional Python comparison needs the [separate Python stage](../README.md) and CPython 3.14. Run from the repository root on a filesystem that permits execution.

```bash
cargo build --workspace --release --locked
bash experiments/verified_startup/native/verify.sh
```

The script creates a fresh private package, runs the independent checker, validates native calls, builds a static PIE, runs tamper and timeout controls, and smoke-tests the benchmark protocol. The two CI launches test correctness only. Their timing is informational.

To retain an executable and measure it, use a fresh build directory. Only calculate the pin below from a package you just built and verified in your own trusted directory. For artifacts received from elsewhere, obtain the expected digest independently from the publisher. Never trust an adjacent checksum alone.

```bash
set -euo pipefail
umask 077
native="$PWD/experiments/verified_startup/native"
work=$(mktemp -d /var/tmp/nytro-native.XXXXXXXX)
export NYTRO_ABI_DIR="$work/package"
export CARGO_TARGET_DIR="$work/target"
bash "$native/package/build.sh"
bash "$native/package/test.sh"
export NYTRO_ABI_MANIFEST_SHA256
NYTRO_ABI_MANIFEST_SHA256=$(sha256sum "$NYTRO_ABI_DIR/abi.json" | cut -d ' ' -f1)
binary=$(bash "$native/runtime/build.sh")
bash "$native/runtime/test.sh" "$binary"
printf hello | "$binary" --scan
printf '%s\n' "$binary"
```

The expected scan output is `literal=1 supplementary=0`. Standard input is limited to 1 MiB. The literal flag is zero if a byte is below 32 or equals 127. The supplementary flag is one if any byte is at least 240. These are byte predicates, not Unicode validation. With no arguments the executable emits READY following successful verification and two smoke calls. It then runs 14 parity cases and emits DONE 14. A nonzero exit always invalidates the run.

## Measure fresh startup

```bash
BENCH_BIN="$work/bench" bash "$native/bench/build.sh"
"$work/bench" 3 1000 55222 "$binary" > "$work/free.csv"
python3 "$native/bench/summarize.py" "$work/free.csv"
# Select a permitted CPU for a separate fixed-placement comparison.
taskset -pc $$
taskset -c 6 "$work/bench" 3 1000 55221 "$binary" > "$work/fixed.csv"
python3 "$native/bench/summarize.py" "$work/fixed.csv"
```

Substitute an allowed CPU for 6. Report every batch, including misses. The benchmark includes fresh process creation and receipt of READY. Input processing and post-READY parity are outside the measured interval. See the [driver and Python comparison](bench/README.md) and [original measurements and raw samples](../../../docs/verified-startup/native/README.md).

## Trust and portability

- The packaging adapter checks the fixed fixture digests, native manifest, required exports, proof bindings and checker report before the tests call native functions. The descriptor records artifact hashes. Toolchain changes can change binary hashes. No execution duration is part of the descriptor.
- The build expects a trusted canonical descriptor digest. It validates the linked static archive and embeds the proof and descriptor. Use immutable, trusted inputs throughout compilation and protect the complete resulting executable during installation. Rebuild for each CPU family because the build targets the local CPU.
- Every launch forks a fresh verifier from a single-threaded executable. The child keeps only its receipt pipe, rechecks the embedded inputs, calls the independent checker library and requires module, counts, PyVIR binding, completeness, semantic witnesses and the linked kernel identity. The parent restores its CPU affinity, waits for the child with a pidfd, checks status and exact receipt through EOF, then calls the kernels. No proof verdict is cached. An unrestricted parent still uses temporary affinity during fork.
- This design trusts the installed executable, including the statically linked code. It does not rehash its own machine code or execute a separately installed verifier. Keep the original loader if you require those separate deployment boundaries. Solver-backed checks are separate from timed replay. This fixed fixture does not establish support for other signatures or programs.
