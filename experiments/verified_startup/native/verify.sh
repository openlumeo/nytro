#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
scratch=$(mktemp -d "${TMPDIR:-/var/tmp}/nytro-native-verify.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT

export NYTRO_ABI_DIR="$scratch/package"
export CARGO_TARGET_DIR="$scratch/cargo-target"
mkdir -p -- "$NYTRO_ABI_DIR" "$CARGO_TARGET_DIR"

bash "$here/package/build.sh"
bash "$here/package/test.sh"
export NYTRO_ABI_MANIFEST_SHA256
NYTRO_ABI_MANIFEST_SHA256=$(sha256sum "$NYTRO_ABI_DIR/abi.json" | cut -d ' ' -f 1)
[[ "$NYTRO_ABI_MANIFEST_SHA256" =~ ^[0-9a-f]{64}$ ]]

binary=$(bash "$here/runtime/build.sh")
bash "$here/runtime/test.sh" "$binary"

bash "$here/bench/smoke.sh"
python3 "$here/bench/summarize.py" --self-test

bench_bin="$scratch/bench"
BENCH_BIN="$bench_bin" bash "$here/bench/build.sh"
"$bench_bin" 2 1 12345 "$binary" >"$scratch/runtime-smoke.csv"
python3 "$here/bench/summarize.py" "$scratch/runtime-smoke.csv"

printf 'native verified-startup CI checks passed\n'
