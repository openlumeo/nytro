#!/usr/bin/env bash
set -euo pipefail
stage=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd "$stage"
/usr/bin/python3.14 -I -S -B "$stage/lean/test.py"
/usr/bin/python3.14 -I -S -B -c 'import sys; sys.path.insert(0, sys.argv[1]); import min_bundle; m = min_bundle._load(sys.argv[2], sys.argv[3], 2.0); assert m.literal(b"hello") == 1 and m.literal(b"\x00") == 0 and m.supplementary(b"x" * 4096) == 0 and m.supplementary(b"x" * 4095 + b"\xf0") == 1; print("LEAN_READY_OK", m.__file__, m.__nytro_manifest__())' \
  "$stage/lean" "$stage/nytro-check" "$stage/proof/receipt_scan.nytro-bundle.json"
