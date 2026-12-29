#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
binary=${1:?pass the fresh executable path printed by build.sh}
[[ -x "$binary" ]] || { echo 'runtime executable is missing or not executable' >&2; exit 2; }
tmp=$(mktemp -d "${TMPDIR:-/var/tmp}/nytro-runtime-test.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT

"$binary" >"$tmp/ready.out" 2>"$tmp/ready.err"
[[ ! -s "$tmp/ready.err" ]]
[[ "$(cat "$tmp/ready.out")" == "$(printf 'READY\nDONE 14')" ]]
printf hello | "$binary" --scan >"$tmp/scan.out" 2>"$tmp/scan.err"
[[ ! -s "$tmp/scan.err" ]]
[[ "$(cat "$tmp/scan.out")" == 'literal=1 supplementary=0' ]]
if dd if=/dev/zero bs=1048577 count=1 status=none | "$binary" --scan >"$tmp/cap.out" 2>"$tmp/cap.err"; then
  echo 'oversized scan input was accepted' >&2; exit 1
fi
[[ ! -s "$tmp/cap.out" ]]
if "$binary" --bad >"$tmp/bad.out" 2>"$tmp/bad.err"; then
  echo 'unexpected CLI success' >&2; exit 1
fi
[[ ! -s "$tmp/bad.out" ]]

python3 "$here/negative_controls.py" "$binary"
echo 'positive and negative controls passed'
