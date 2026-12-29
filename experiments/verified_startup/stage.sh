#!/usr/bin/env bash
set -euo pipefail
umask 077

usage() {
  cat <<'EOF'
Usage: stage.sh --checker FILE --proof-dir DIR [--dry-run]
                [--native-src DIR] [--ready-src DIR]
                [--checker-sha256 HEX] [--bundle-py-sha256 HEX]

Creates a new mode-0700 private stage under /var/tmp/nytro-stage.*.
The output path is printed on stdout. Existing stages are never reused.
EOF
}

NATIVE_SRC=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
READY_SRC=$(realpath -- "$NATIVE_SRC/../..")
CHECKER=
PROOF=
DRY_RUN=0
CHECKER_SHA=
BUNDLE_PY_SHA=

while (($#)); do
  case "$1" in
    --checker) CHECKER=${2:?--checker requires a path}; shift 2 ;;
    --proof-dir) PROOF=${2:?--proof-dir requires a path}; shift 2 ;;
    --native-src) NATIVE_SRC=${2:?--native-src requires a path}; shift 2 ;;
    --ready-src) READY_SRC=${2:?--ready-src requires a path}; shift 2 ;;
    --checker-sha256) CHECKER_SHA=${2:?--checker-sha256 requires a digest}; shift 2 ;;
    --bundle-py-sha256) BUNDLE_PY_SHA=${2:?--bundle-py-sha256 requires a digest}; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) printf 'Unknown argument: %s\n' "$1" >&2; usage >&2; exit 2 ;;
  esac
done

die() { printf 'stage: %s\n' "$*" >&2; exit 1; }
[[ -n "$CHECKER" && -n "$PROOF" && -n "$CHECKER_SHA" && -n "$BUNDLE_PY_SHA" ]] || { usage >&2; exit 2; }
[[ "$CHECKER_SHA" =~ ^[0-9a-f]{64}$ && "$BUNDLE_PY_SHA" =~ ^[0-9a-f]{64}$ ]] || die 'digests must be lowercase SHA-256 hex'
for command in realpath sha256sum find mktemp install cp gcc /usr/bin/python3.14-config; do
  command -v "$command" >/dev/null 2>&1 || die "missing required command $command"
done

[[ ! -L "$CHECKER" ]] || die 'checker input may not be a symlink'
[[ ! -L "$PROOF" ]] || die 'proof input directory may not be a symlink'
[[ ! -L "$NATIVE_SRC" && ! -L "$READY_SRC" ]] || die 'source roots may not be symlinks'
CHECKER=$(realpath -- "$CHECKER")
PROOF=$(realpath -- "$PROOF")
NATIVE_SRC=$(realpath -- "$NATIVE_SRC")
READY_SRC=$(realpath -- "$READY_SRC")
[[ -f "$CHECKER" ]] || die 'checker must be a regular file'
[[ -d "$PROOF" ]] || die 'proof directory must be a real directory'
[[ -f "$READY_SRC/python/nytro/_bundle.py" && -f "$NATIVE_SRC/client/nytro_client.py" ]] || die 'expected source files are missing'
[[ -f "$NATIVE_SRC/launcher/nytro_launch.c" && -f "$NATIVE_SRC/parent/relay.c" ]] || die 'launcher or relay sources are missing'

actual_checker=$(sha256sum -- "$CHECKER" | awk '{print $1}')
actual_bundle=$(sha256sum -- "$READY_SRC/python/nytro/_bundle.py" | awk '{print $1}')
[[ "$actual_checker" == "$CHECKER_SHA" ]] || die "checker SHA-256 mismatch: expected $CHECKER_SHA got $actual_checker"
[[ "$actual_bundle" == "$BUNDLE_PY_SHA" ]] || die "_bundle.py SHA-256 mismatch: expected $BUNDLE_PY_SHA got $actual_bundle"
[[ -f "$PROOF/receipt_scan.nytro-bundle.json" ]] || die 'receipt_scan bundle is missing'

if ((DRY_RUN)); then
  printf 'verified checker %s\nverified _bundle.py %s\n' "$actual_checker" "$actual_bundle"
  printf 'would create a new private /var/tmp/nytro-stage.* directory\n'
  printf 'would copy only Python/C sources and receipt fixture data, then build three local native tools\n'
  exit 0
fi

stage=$(mktemp -d /var/tmp/nytro-stage.XXXXXXXX)
chmod 700 "$stage"
cleanup_on_error() {
  status=$?
  if ((status != 0)); then
    printf 'stage build failed; private scratch retained for diagnosis: %s\n' "$stage" >&2
  fi
}
trap cleanup_on_error EXIT

install -D -m 700 "$CHECKER" "$stage/nytro-check"
mkdir -m 700 "$stage/proof" "$stage/ready" "$stage/ready/python" "$stage/ready/python/nytro" \
  "$stage/lean" "$stage/client" "$stage/harness" "$stage/launcher" "$stage/parent" "$stage/embed"
cp -a "$PROOF/." "$stage/proof/"
find "$stage/proof" -type d -exec chmod 700 {} +
find "$stage/proof" -type f -exec chmod 600 {} +
while IFS= read -r -d '' source_file; do
  relative=${source_file#"$READY_SRC/python/nytro/"}
  target="$stage/ready/python/nytro/$relative"
  mkdir -p "$(dirname "$target")"
  install -m 600 "$source_file" "$target"
done < <(find "$READY_SRC/python/nytro" -type f -name '*.py' -print0)
install -m 600 "$NATIVE_SRC/lean/min_bundle.py" "$stage/lean/min_bundle.py"
install -m 600 "$NATIVE_SRC/lean/test.py" "$stage/lean/test.py"
install -m 600 "$NATIVE_SRC/lean/test.sh" "$stage/lean/test.sh"
install -m 600 "$NATIVE_SRC/client/nytro_client.py" "$stage/client/nytro_client.py"
install -m 600 "$NATIVE_SRC/client/test_client.py" "$stage/client/test_client.py"
install -m 600 "$NATIVE_SRC/client/bench_client.py" "$stage/client/bench_client.py"
install -m 600 "$NATIVE_SRC/harness/bench.py" "$stage/harness/bench.py"
install -m 600 "$NATIVE_SRC/lean/bench_lean.py" "$stage/lean/bench_lean.py"
install -m 600 "$NATIVE_SRC/parent/bench_parent.py" "$stage/parent/bench_parent.py"
for file in launcher/nytro_launch.c launcher/build.sh launcher/test.py parent/relay.c parent/build.sh parent/test.sh embed/fastpy.c embed/build.sh embed/test.sh embed/ready.py; do
  install -m 600 "$NATIVE_SRC/$file" "$stage/$file"
done

(
  cd "$stage"
  for script in launcher/build.sh parent/build.sh parent/test.sh embed/build.sh embed/test.sh lean/test.sh; do
    sed -i 's/\r$//' "$script"
    chmod 700 "$script"
  done
  bash launcher/build.sh >&2
  bash parent/build.sh >&2
  bash embed/build.sh >&2
)

[[ $(sha256sum "$stage/ready/python/nytro/_bundle.py" | awk '{print $1}') == "$BUNDLE_PY_SHA" ]] || die 'staged verifier changed'
[[ $(sha256sum "$stage/nytro-check" | awk '{print $1}') == "$CHECKER_SHA" ]] || die 'staged checker changed'
(
  cd "$stage"
  /usr/bin/python3.14 -I -m compileall -q ready/python/nytro lean/min_bundle.py client/nytro_client.py
)
chmod -R go-rwx "$stage"
trap - EXIT
printf '%s\n' "$stage"
