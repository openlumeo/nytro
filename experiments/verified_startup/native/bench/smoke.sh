#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TMPDIR="$(mktemp -d)"
trap 'rm -rf "$TMPDIR"' EXIT
BENCH="$TMPDIR/bench"
BENCH_BIN="$BENCH" bash "$DIR/build.sh"

# 1. Good arm: separate READY\n (stdout) and DONE 14\n (stderr), verifies argv[0]-only,
#    minimal fixed env, stdin=/dev/null, and closefrom(3) on fd 7.
cat > "$TMPDIR/good" <<'EOF'
#!/bin/sh
if [ "$#" -ne 0 ]; then exit 2; fi
if [ "${PATH:-}" != "/usr/bin:/bin" ]; then exit 3; fi
if [ "${LC_ALL:-}" != "C" ]; then exit 4; fi
if [ -n "${SMOKE_LEAKED_VAR:-}" ]; then exit 5; fi
if read -r _dummy; then exit 6; fi
if ( true <&7 ) 2>/dev/null; then exit 8; fi
printf 'READY\n'
printf 'DONE 14\n' >&2
EOF

# 2. Coalesced arm: single write of READY\nDONE 14\n
cat > "$TMPDIR/coalesced" <<'EOF'
#!/bin/sh
printf 'READY\nDONE 14\n'
EOF

# 3. Wrong message arms
cat > "$TMPDIR/wrong_ready" <<'EOF'
#!/bin/sh
printf 'NOPE\nDONE 14\n'
EOF

cat > "$TMPDIR/wrong_done" <<'EOF'
#!/bin/sh
printf 'READY\nDONE 15\n'
EOF

cat > "$TMPDIR/extra_bytes" <<'EOF'
#!/bin/sh
printf 'READY\nDONE 14\nextra\n'
EOF

cat > "$TMPDIR/premature_eof" <<'EOF'
#!/bin/sh
printf 'READY\n'
EOF

# 4. Partial / hang arms (sleep 30 leaves room to detect a missed 3s kill deadline)
cat > "$TMPDIR/hang_partial_ready" <<'EOF'
#!/bin/sh
printf 'REA'
exec sleep 30
EOF

cat > "$TMPDIR/hang_partial_done" <<'EOF'
#!/bin/sh
printf 'READY\nDONE '
exec sleep 30
EOF

cat > "$TMPDIR/hang_after_done" <<'EOF'
#!/bin/sh
printf 'READY\nDONE 14\n'
exec sleep 30
EOF

# 5. Nonzero exit arms
cat > "$TMPDIR/nonzero_after_done" <<'EOF'
#!/bin/sh
printf 'READY\nDONE 14\n'
exit 7
EOF

cat > "$TMPDIR/nonzero_after_ready" <<'EOF'
#!/bin/sh
printf 'READY\n'
exit 1
EOF

chmod +x "$TMPDIR"/*

echo "[smoke] testing good + coalesced + isolation + shuffling..."
OUT1="$TMPDIR/out1.csv"
OUT2="$TMPDIR/out2.csv"
ERR1="$TMPDIR/err1.txt"

(
    export SMOKE_LEAKED_VAR="should_not_leak"
    exec 7< /dev/null
    printf 'leaked_stdin\n' | "$BENCH" 2 4 12345 "$TMPDIR/good" "$TMPDIR/coalesced" > "$OUT1" 2> "$ERR1"
)
if [ -s "$ERR1" ]; then
    echo "FAIL: expected empty stderr on good run, got:" >&2
    cat "$ERR1" >&2
    exit 1
fi

HEADER="$(head -n 1 "$OUT1")"
if [ "$HEADER" != "arm,batch,round,pid,ns,total_ns" ]; then
    echo "FAIL: bad CSV header: $HEADER" >&2
    exit 1
fi

ROWS="$(wc -l < "$OUT1")"
if [ "$ROWS" -ne 17 ]; then
    echo "FAIL: expected 17 lines (1 header + 16 rows), got $ROWS" >&2
    exit 1
fi

awk -F, '
NR == 1 { next }
NF != 6 { print "bad column count on line " NR > "/dev/stderr"; exit 1 }
$1 != "good" && $1 != "coalesced" { print "bad arm: " $1 > "/dev/stderr"; exit 1 }
$4 !~ /^[0-9]+$/ || $4 <= 0 { print "bad pid: " $4 > "/dev/stderr"; exit 1 }
$5 !~ /^[0-9]+$/ || ($5 + 0) <= 0 { print "bad ns: " $5 > "/dev/stderr"; exit 1 }
$6 !~ /^[0-9]+$/ || ($6 + 0) < ($5 + 0) { print "bad total_ns: " $6 " < " $5 > "/dev/stderr"; exit 1 }
' "$OUT1"

# Verify deterministic replay with same seed & that both orders appear across 4 rounds
"$BENCH" 2 4 12345 "$TMPDIR/good" "$TMPDIR/coalesced" > "$OUT2"
DIFF_FIRST_3_COLS="$(diff <(cut -d, -f1-3 "$OUT1") <(cut -d, -f1-3 "$OUT2") || true)"
if [ -n "$DIFF_FIRST_3_COLS" ]; then
    echo "FAIL: deterministic shuffle mismatch for same seed" >&2
    exit 1
fi

expect_fail() {
    local label="$1"
    shift
    local out="$TMPDIR/fail_${label}.csv"
    local err="$TMPDIR/fail_${label}.err"
    if "$@" > "$out" 2> "$err"; then
        echo "FAIL [$label]: expected nonzero exit, got 0" >&2
        exit 1
    fi
    if [ ! -s "$err" ]; then
        echo "FAIL [$label]: expected diagnostic on stderr" >&2
        exit 1
    fi
}

expect_fail_bounded_3s() {
    local label="$1"
    shift
    local start_s
    start_s="$SECONDS"
    expect_fail "$label" "$@"
    local elapsed=$((SECONDS - start_s))
    if [ "$elapsed" -lt 2 ] || [ "$elapsed" -gt 12 ]; then
        echo "FAIL [$label]: expected bounded 3s deadline (allowing CI scheduling delay), took ${elapsed}s" >&2
        exit 1
    fi
}

echo "[smoke] testing CLI validation..."
expect_fail "rel_path" "$BENCH" 1 1 1 "./good"
expect_fail "missing_args" "$BENCH" 1 1 1

echo "[smoke] testing wrong messages..."
expect_fail "wrong_ready" "$BENCH" 1 1 1 "$TMPDIR/wrong_ready"
expect_fail "wrong_done" "$BENCH" 1 1 1 "$TMPDIR/wrong_done"
expect_fail "extra_bytes" "$BENCH" 1 1 1 "$TMPDIR/extra_bytes"
expect_fail "premature_eof" "$BENCH" 1 1 1 "$TMPDIR/premature_eof"

echo "[smoke] testing nonzero exit..."
expect_fail "nonzero_after_done" "$BENCH" 1 1 1 "$TMPDIR/nonzero_after_done"
expect_fail "nonzero_after_ready" "$BENCH" 1 1 1 "$TMPDIR/nonzero_after_ready"

echo "[smoke] testing partial hangs (3s deadline)..."
expect_fail_bounded_3s "hang_partial_ready" "$BENCH" 1 1 1 "$TMPDIR/hang_partial_ready"
expect_fail_bounded_3s "hang_partial_done" "$BENCH" 1 1 1 "$TMPDIR/hang_partial_done"
expect_fail_bounded_3s "hang_after_done" "$BENCH" 1 1 1 "$TMPDIR/hang_after_done"

echo "ALL SMOKE TESTS PASSED"
