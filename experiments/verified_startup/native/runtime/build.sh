#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
[[ -n "${NYTRO_ABI_DIR:-}" ]] || { echo 'NYTRO_ABI_DIR must be set' >&2; exit 2; }
[[ -n "${NYTRO_ABI_MANIFEST_SHA256:-}" ]] || { echo 'NYTRO_ABI_MANIFEST_SHA256 must be supplied from a trusted package pin' >&2; exit 2; }
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || { echo 'Linux x86_64 is required' >&2; exit 2; }
build_dir=${CARGO_TARGET_DIR:-$(mktemp -d "${TMPDIR:-/var/tmp}/verified-startup-runtime-build.XXXXXXXX")}
if [[ -e "$build_dir/release/verified-startup-runtime" ]]; then
  echo 'build target already contains an executable; choose a fresh CARGO_TARGET_DIR' >&2
  exit 2
fi
mkdir -p -- "$build_dir"
export CARGO_TARGET_DIR="$build_dir"
export RUSTFLAGS='-C target-feature=+crt-static -C target-cpu=native'
export CARGO_PROFILE_RELEASE_LTO=fat
export CARGO_PROFILE_RELEASE_PANIC=abort
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1
# The checker is a path dependency whose version follows the checked-out
# workspace. Refresh this ignored lockfile offline so --locked reflects that
# local version (including when this directory is copied into negative tests).
cargo generate-lockfile --offline --manifest-path "$here/Cargo.toml" >"$build_dir/lock.log" 2>&1 || {
  cat "$build_dir/lock.log" >&2
  exit 1
}
cargo build --release --locked --offline --manifest-path "$here/Cargo.toml" >"$build_dir/build.log" 2>&1 || {
  cat "$build_dir/build.log" >&2
  exit 1
}
binary="$build_dir/release/verified-startup-runtime"
[[ -x "$binary" ]] || { echo 'Cargo did not produce the runtime executable' >&2; exit 1; }
printf '%s\n' "$binary"
