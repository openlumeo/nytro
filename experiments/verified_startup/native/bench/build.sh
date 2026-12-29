#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
OUT="${BENCH_BIN:-${TMPDIR:-/var/tmp}/nytro-verified-startup-native-bench/bench}"
mkdir -p "$(dirname -- "$OUT")"
gcc -O2 -Wall -Wextra -Werror -std=gnu11 -o "$OUT" "$DIR/bench.c"
