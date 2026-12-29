#!/usr/bin/env bash
set -euo pipefail
PACKAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${NYTRO_ABI_DIR:?Set NYTRO_ABI_DIR to the output made by build.sh}"
CHECKER_BIN="${CHECKER_BIN:-$(cd "$PACKAGE_DIR/../../../.." && pwd)/target/release/nytro-check}"
python3 "$PACKAGE_DIR/package_abi.py" --verify-only --out "$NYTRO_ABI_DIR" --checker "$CHECKER_BIN" --source "$PACKAGE_DIR/receipt_scan.py"
# No native test executes until package_abi.py has replayed the checker and validated the descriptor.
python3 "$PACKAGE_DIR/test_package.py" --out "$NYTRO_ABI_DIR" --checker "$CHECKER_BIN" --source "$PACKAGE_DIR/receipt_scan.py"