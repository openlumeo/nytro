# Native startup experiments

For the standalone Linux x86-64 receipt scanner without CPython at runtime, see the [native ABI experiment](native/README.md) and [benchmark results](../../docs/verified-startup/native/README.md).

These tools build a private Linux stage for comparing fresh Nytro bundle
verification paths. They do not modify the Nytro checkout. The stage builder
accepts the exact checker binary and proof directory explicitly, verifies both
the checker and `_bundle.py` SHA-256, and builds the native launcher, relay and
embedded CPython prototype in a new mode-0700 directory on WSL's `/var/tmp`
ext4 filesystem.

## Build a stage

From Ubuntu WSL, prepare a proof fixture using the repository's existing
verified-bundle test builder:

```bash
cd /path/to/nytro
cargo build --release --workspace
proof=$(mktemp -d /var/tmp/nytro-proof.XXXXXXXX)
python3.14 -I -c 'import os, pathlib, sys; sys.path.insert(0, os.path.abspath("benchmarks")); from test_verified_bundle import build_fixture; build_fixture(pathlib.Path(sys.argv[1]))' "$proof"
checker="$PWD/target/release/nytro-check"
checker_sha=$(sha256sum "$checker" | cut -d' ' -f1)
bundle_py_sha=$(sha256sum python/nytro/_bundle.py | cut -d' ' -f1)
cd experiments/verified_startup
bash stage.sh --checker "$checker" --proof-dir "$proof" \
  --checker-sha256 "$checker_sha" --bundle-py-sha256 "$bundle_py_sha" --dry-run
```

Build a new stage with those same inputs:

```bash
stage=$(bash stage.sh --checker "$checker" --proof-dir "$proof" \
  --checker-sha256 "$checker_sha" --bundle-py-sha256 "$bundle_py_sha")
printf 'Private experiment stage: %s\n' "$stage"
```

The builder copies regular Python source files from the complete `nytro`
package, preserving their relative directories. It compiles the Python sources
in the private stage with the same isolated pre-bytecompile step used for the
startup confirmations:

```bash
cd "$stage"
/usr/bin/python3.14 -I -m compileall -q \
  ready/python/nytro lean/min_bundle.py client/nytro_client.py
```

Keep the resulting private bytecode caches in place for benchmark runs. The
builder never copies source `__pycache__` directories or `.pyc` files.

The stage builder requires expected SHA-256 digests for the checker and Python
verifier. Derive them from trusted release inputs before staging. A digest does
not establish trust in its publisher. Keep the source tree, checker, proof
inputs and stage private and immutable during experiments. A failed build
retains its mode-0700 stage for diagnosis. A successful build prints one new
stage path.

## Try the standalone verifier

Run the Python checker launcher:

```bash
/usr/bin/python3.14 -I -S -B "$stage/client/nytro_client.py" \
  "$stage/proof/receipt_scan.nytro-bundle.json"
```

Try the built native process launcher:

```bash
/usr/bin/python3.14 -I -S -B "$stage/client/nytro_client.py" --native \
  "$stage/proof/receipt_scan.nytro-bundle.json"
```

Try the minimal-import verifier:

```bash
/usr/bin/python3.14 -I -S -B "$stage/client/nytro_client.py" --lean \
  "$stage/proof/receipt_scan.nytro-bundle.json"
```

`--native --lean` combines the experimental paths. The modes have no fallback.
The client requires Linux CPython 3.14 or newer, pidfd support and
`POSIX_SPAWN_CLOSEFROM`. The Python checker path also needs the documented
default `SIGCHLD` behavior and exclusive ownership of its child wait.

All modes run the independent full bundle checker before native extension
initialization, then validate the loaded extension manifest. The loader does
not check the `.smt2` sidecar. The publisher, stage, bundle directory and
checker must be trusted. Hashes do not authenticate the publisher, and a
manifest check after extension initialization cannot make hostile native code
safe. Keep paths immutable throughout verification and loading.

## Benchmarks

From the stage directory, the direct-run matrix records launch-to-ready and
the full verified loader interval independently:

```bash
cd "$stage"
/usr/bin/python3.14 -I -S -B harness/bench.py --root . --rounds 100 \
  --seed 20261229 --output "$stage"/stage-matrix.json
```

The import-minimal matrix adds lean verifier and native-relay arms:

```bash
cd "$stage"
/usr/bin/python3.14 -I -S -B lean/bench_lean.py --root . --rounds 100 \
  --seed 20261229 --output "$stage"/stage-lean.json
/usr/bin/python3.14 -I -S -B lean/bench_lean.py --root . --relay \
  --rounds 80 --seed 20261230 \
  --output "$stage"/stage-relay.json \
  --arms slim lean lean_native
```

The public-client matrix compares the package API with the staged standalone
client and its native and lean combinations:

```bash
cd "$stage"
/usr/bin/python3.14 -I -S -B client/bench_client.py --root . --rounds 100 \
  --seed 20261231 --output "$stage"/stage-client.json
```

This five-arm benchmark includes the standard `stock` Nytro package arm. The
stage therefore retains the complete package, in addition to `_bundle.py` for
the lower-import experiments.

Run the standalone client safety tests with the fixture directory selected:

```bash
cd "$stage"
NYTRO_TEST_PROOF_DIR="$stage/proof" /usr/bin/python3.14 -I -S -B \
  client/test_client.py -v
```

Every timed row creates a new client and checker process, applies full
independent bundle verification, loads the extension after success and checks
14 functional cases before accepting the sample. The parent launch clock
starts just before Python dispatch and stops when it receives the verified
`READY` record. The child clock covers the first full verified load after its
mode-specific imports. The relay report includes a separate clock beginning
inside the newly started relay before its own pipe setup and Python client launch.
The embedded CPython executable is tested as an alternate interpreter, with
the same verifier and client script. It may be slower because its own startup
work remains on the critical path.

Use two independent unpinned confirmation batches, report all observations and
linear-interpolated P95, and retain process wall time and maxima. Filesystem
pages can be warm. A shorter verifier interval does not imply a shorter
host-to-ready interval. Do not interpret a persistent or cached worker as a
fresh launch. The fixture is `receipt_scan`, so results do not generalize to
other bundles, hosts, storage states or concurrent production workloads.
