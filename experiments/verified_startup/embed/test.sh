#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
./build.sh
scratch="$(mktemp -d /var/tmp/nytro-embed-test.XXXXXX)"
chmod 700 "$scratch"
trap 'rm -rf "$scratch"' EXIT
cat >"$scratch/probe.py" <<'PY'
import os, sys
assert sys.flags.isolated == 1, sys.flags
assert sys.flags.no_site == 1, sys.flags
assert sys.flags.dont_write_bytecode == 1, sys.flags
assert sys.argv == [sys.argv[0], "hello", "a b"], sys.argv
assert sys.flags.ignore_environment == 1, sys.flags
assert not any("site-packages" in p or p == "" for p in sys.path), sys.path
print("EMBED_OK", sys.version_info[:3], sys.flags, sys.argv, sys.path)
raise SystemExit(23)
PY
set +e
IGNORED=must-not-show PYTHONPATH=/tmp/user-site ./fastpy "$scratch/probe.py" hello "a b" >"$scratch/out" 2>"$scratch/err"
rc=$?
set -e
cat "$scratch/out"
cat "$scratch/err"
test "$rc" -eq 23
printf 'PASS isolated args env site exit=%s\n' "$rc"
