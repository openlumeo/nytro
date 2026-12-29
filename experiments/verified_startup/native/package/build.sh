#!/usr/bin/env bash
set -euo pipefail
PACKAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$PACKAGE_DIR/../../../.." && pwd)"
: "${NYTRO_ABI_DIR:?Set NYTRO_ABI_DIR to an absolute output directory}"
case "$NYTRO_ABI_DIR" in /*) ;; *) echo "NYTRO_ABI_DIR must be absolute" >&2; exit 2 ;; esac
NYTRO_BIN="${NYTRO_BIN:-$REPO_ROOT/target/release/nytro}"
CHECKER_BIN="${CHECKER_BIN:-$REPO_ROOT/target/release/nytro-check}"
if [[ ! -x "$NYTRO_BIN" ]]; then echo "NYTRO_BIN is not executable: $NYTRO_BIN" >&2; exit 2; fi
if [[ ! -x "$CHECKER_BIN" ]]; then echo "CHECKER_BIN is not executable: $CHECKER_BIN" >&2; exit 2; fi
mkdir -p "$NYTRO_ABI_DIR"
if [[ -L "$NYTRO_ABI_DIR" || ! -d "$NYTRO_ABI_DIR" ]]; then echo "NYTRO_ABI_DIR must be a real directory" >&2; exit 2; fi
"$NYTRO_BIN" build "$PACKAGE_DIR/receipt_scan.py" --out-dir "$NYTRO_ABI_DIR" --backend c --emit-c-lib
python3 "$PACKAGE_DIR/package_abi.py" --out "$NYTRO_ABI_DIR" --checker "$CHECKER_BIN" --source "$PACKAGE_DIR/receipt_scan.py"