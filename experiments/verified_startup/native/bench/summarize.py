#!/usr/bin/env python3
"""Verify and summarize raw CSVs from Linux benchmark runs."""

from __future__ import annotations

import argparse
import bisect
import csv
import math
import os
import re
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Set, Tuple

REQUIRED_COLUMNS: Tuple[str, ...] = ("arm", "batch", "round", "pid", "ns", "total_ns")
OUTPUT_HEADER: Tuple[str, ...] = (
    "file",
    "arm",
    "batch",
    "n",
    "distinct_pids",
    "min_us",
    "median_us",
    "p95_us",
    "p99_us",
    "max_us",
    "under_1ms_count",
    "under_1ms_wilson_lb",
    "pass",
)
ONE_MS_NS = 1_000_000
PASS_P95_US_LIMIT = 1000.0
_INT_RE = re.compile(r"[+-]?[0-9]+")

try:
    from statistics import NormalDist

    Z_95 = NormalDist().inv_cdf(0.975)
except ImportError:  # Python < 3.8 fallback
    Z_95 = 1.959963984540054


class VerificationError(ValueError):
    """Raised when a raw benchmark CSV fails integrity verification."""


@dataclass
class _GroupAccumulator:
    ns_values: List[int] = field(default_factory=list)
    pids: Set[int] = field(default_factory=set)


@dataclass(frozen=True)
class SummaryRow:
    file: str
    arm: str
    batch: int
    n: int
    distinct_pids: int
    min_us: float
    median_us: float
    p95_us: float
    p99_us: float
    max_us: float
    under_1ms_count: int
    under_1ms_wilson_lb: float
    passed: bool

    def to_csv_fields(self) -> List[str]:
        return [
            self.file,
            self.arm,
            str(self.batch),
            str(self.n),
            str(self.distinct_pids),
            _format_float(self.min_us),
            _format_float(self.median_us),
            _format_float(self.p95_us),
            _format_float(self.p99_us),
            _format_float(self.max_us),
            str(self.under_1ms_count),
            _format_float(self.under_1ms_wilson_lb),
            "true" if self.passed else "false",
        ]


def _format_float(val: float) -> str:
    text = f"{val:.6f}".rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


def _parse_int(raw: str, col: str, path: str, line_num: int, min_val: int) -> int:
    text = raw.strip()
    if not _INT_RE.fullmatch(text):
        raise VerificationError(
            f"{path}:{line_num}: invalid integer for {col}: {raw!r}"
        )
    value = int(text)
    if value < min_val:
        raise VerificationError(
            f"{path}:{line_num}: {col} must be >= {min_val}, got {value}"
        )
    return value


def type7_quantile_us(sorted_ns: Sequence[int], q_num: int, q_den: int) -> float:
    """Compute Type 7 (inclusive linear interpolation) quantile in microseconds."""
    n = len(sorted_ns)
    if n == 0:
        raise ValueError("cannot compute quantile of empty sequence")
    if n == 1:
        return sorted_ns[0] / 1000.0
    pos_num = q_num * (n - 1)
    lo, rem = divmod(pos_num, q_den)
    if rem == 0:
        return sorted_ns[lo] / 1000.0
    frac = rem / q_den
    lo_val = sorted_ns[lo]
    hi_val = sorted_ns[lo + 1]
    return (lo_val + frac * (hi_val - lo_val)) / 1000.0


def wilson_lower_bound(successes: int, total: int, z: float = Z_95) -> float:
    """Compute the lower bound of the two-sided Wilson score confidence interval."""
    if total <= 0:
        raise ValueError("total must be positive")
    if successes < 0 or successes > total:
        raise ValueError("successes must be in [0, total]")
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = p + z2 / (2.0 * total)
    margin = z * math.sqrt((p * (1.0 - p)) / total + z2 / (4.0 * total * total))
    lb = (center - margin) / denom
    return max(0.0, min(1.0, lb))


def summarize_file(path: str) -> List[SummaryRow]:
    """Verify a raw benchmark CSV file and return per-(arm, batch) summary rows."""
    seen_keys: Set[Tuple[str, int, int]] = set()
    arm_pairs: Dict[str, Set[Tuple[int, int]]] = defaultdict(set)
    groups: Dict[Tuple[str, int], _GroupAccumulator] = defaultdict(_GroupAccumulator)

    with open(path, "r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames
        if fieldnames is None:
            raise VerificationError(f"{path}: empty file or missing CSV header")

        seen_cols: Set[str] = set()
        dup_cols: List[str] = []
        for col in fieldnames:
            if col in seen_cols:
                dup_cols.append(col)
            seen_cols.add(col)
        if dup_cols:
            raise VerificationError(
                f"{path}: duplicate header column(s): {', '.join(dup_cols)}"
            )

        missing = [col for col in REQUIRED_COLUMNS if col not in seen_cols]
        if missing:
            raise VerificationError(
                f"{path}: missing required column(s): {', '.join(missing)}"
            )

        for row in reader:
            line_num = reader.line_num
            if None in row:
                raise VerificationError(
                    f"{path}:{line_num}: row has more fields than header columns"
                )
            if any(row[col] is None for col in fieldnames):
                raise VerificationError(
                    f"{path}:{line_num}: row has fewer fields than header columns"
                )

            arm = row["arm"].strip()
            if not arm:
                raise VerificationError(f"{path}:{line_num}: empty arm value")

            batch = _parse_int(row["batch"], "batch", path, line_num, min_val=0)
            round_id = _parse_int(row["round"], "round", path, line_num, min_val=0)
            pid = _parse_int(row["pid"], "pid", path, line_num, min_val=1)
            ns = _parse_int(row["ns"], "ns", path, line_num, min_val=1)
            total_ns = _parse_int(row["total_ns"], "total_ns", path, line_num, min_val=1)

            if total_ns < ns:
                raise VerificationError(
                    f"{path}:{line_num}: total_ns ({total_ns}) < ns ({ns})"
                )

            key = (arm, batch, round_id)
            if key in seen_keys:
                raise VerificationError(
                    f"{path}:{line_num}: duplicate arm/batch/round {key}"
                )
            seen_keys.add(key)
            arm_pairs[arm].add((batch, round_id))

            group = groups[(arm, batch)]
            group.ns_values.append(ns)
            group.pids.add(pid)

    if not seen_keys:
        raise VerificationError(f"{path}: no data rows")

    arms = sorted(arm_pairs.keys())
    expected_pairs = arm_pairs[arms[0]]
    for arm in arms[1:]:
        actual_pairs = arm_pairs[arm]
        if actual_pairs != expected_pairs:
            missing_pairs = sorted(expected_pairs - actual_pairs)
            extra_pairs = sorted(actual_pairs - expected_pairs)
            details: List[str] = []
            if missing_pairs:
                details.append(f"missing {missing_pairs[:5]}")
            if extra_pairs:
                details.append(f"extra {extra_pairs[:5]}")
            raise VerificationError(
                f"{path}: unbalanced arms/rounds for arm {arm!r} vs {arms[0]!r} ({'; '.join(details)})"
            )

    summaries: List[SummaryRow] = []
    for arm, batch in sorted(groups.keys()):
        group = groups[(arm, batch)]
        ns_sorted = sorted(group.ns_values)
        n = len(ns_sorted)
        p95_us = type7_quantile_us(ns_sorted, 19, 20)
        under_1ms = bisect.bisect_left(ns_sorted, ONE_MS_NS)
        summaries.append(
            SummaryRow(
                file=path,
                arm=arm,
                batch=batch,
                n=n,
                distinct_pids=len(group.pids),
                min_us=ns_sorted[0] / 1000.0,
                median_us=type7_quantile_us(ns_sorted, 1, 2),
                p95_us=p95_us,
                p99_us=type7_quantile_us(ns_sorted, 99, 100),
                max_us=ns_sorted[-1] / 1000.0,
                under_1ms_count=under_1ms,
                under_1ms_wilson_lb=wilson_lower_bound(under_1ms, n),
                passed=p95_us < PASS_P95_US_LIMIT,
            )
        )
    return summaries


def _assert_fails(path: str, content: str, expected_substr: str) -> None:
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(content)
    try:
        summarize_file(path)
    except VerificationError as exc:
        if expected_substr not in str(exc):
            raise AssertionError(
                f"expected {expected_substr!r} in error {str(exc)!r}"
            ) from exc
        return
    raise AssertionError(f"expected VerificationError containing {expected_substr!r}")


def _run_self_test() -> None:
    # 1. Type 7 quantile checks
    assert type7_quantile_us([10_000], 19, 20) == 10.0
    seq_1_to_100 = [1000 * i for i in range(1, 101)]
    assert math.isclose(type7_quantile_us(seq_1_to_100, 1, 2), 50.5, abs_tol=1e-12)
    assert math.isclose(type7_quantile_us(seq_1_to_100, 19, 20), 95.05, abs_tol=1e-12)
    assert math.isclose(type7_quantile_us(seq_1_to_100, 99, 100), 99.01, abs_tol=1e-12)

    # 2. Wilson 95% lower bound checks
    assert wilson_lower_bound(0, 100) == 0.0
    expected_all = 100.0 / (100.0 + Z_95 * Z_95)
    assert math.isclose(wilson_lower_bound(100, 100), expected_all, abs_tol=1e-12)
    lb_95 = wilson_lower_bound(95, 100)
    assert 0.88 < lb_95 < 0.90

    with tempfile.TemporaryDirectory() as tmpdir:
        # 3. Valid balanced CSV with extra field and repeated PIDs
        valid_path = os.path.join(tmpdir, "valid.csv")
        valid_csv = "\n".join(
            [
                "arm,batch,round,pid,ns,total_ns,extra",
                "a,1,1,101,500000,600000,ok",
                "a,1,2,101,999999,1000000,ok",
                "a,1,3,102,1000000,1100000,ok",
                "b,1,1,201,1000000,1000000,ok",
                "b,1,2,201,1100000,1200000,ok",
                "b,1,3,201,1200000,1300000,ok",
            ]
        ) + "\n"
        with open(valid_path, "w", encoding="utf-8", newline="") as fh:
            fh.write(valid_csv)

        rows = summarize_file(valid_path)
        assert len(rows) == 2
        row_a, row_b = rows
        assert row_a.arm == "a" and row_a.batch == 1 and row_a.n == 3
        assert row_a.distinct_pids == 2
        assert row_a.min_us == 500.0
        assert row_a.median_us == 999.999
        assert math.isclose(row_a.p95_us, 999.9999, abs_tol=1e-9)
        assert row_a.max_us == 1000.0
        assert row_a.under_1ms_count == 2
        assert row_a.passed is True

        assert row_b.arm == "b" and row_b.distinct_pids == 1
        assert row_b.under_1ms_count == 0
        assert math.isclose(row_b.p95_us, 1190.0, abs_tol=1e-9)
        assert row_b.passed is False

        # 4. Verification failure cases (no dropping)
        bad_path = os.path.join(tmpdir, "bad.csv")
        _assert_fails(bad_path, "", "empty file")
        _assert_fails(bad_path, "arm,batch,round,pid,ns,total_ns\n", "no data rows")
        _assert_fails(
            bad_path,
            "arm,batch,round,pid,ns\na,1,1,10,100\n",
            "missing required column",
        )
        _assert_fails(
            bad_path,
            "arm,batch,round,pid,ns,total_ns,ns\na,1,1,10,100,100,100\n",
            "duplicate header column",
        )
        _assert_fails(
            bad_path,
            "arm,batch,round,pid,ns,total_ns\na,1,1,10,0,100\n",
            "ns must be >= 1",
        )
        _assert_fails(
            bad_path,
            "arm,batch,round,pid,ns,total_ns\na,1,1,10,200,100\n",
            "total_ns (100) < ns (200)",
        )
        _assert_fails(
            bad_path,
            "arm,batch,round,pid,ns,total_ns\na,1,1,10,12.5,100\n",
            "invalid integer for ns",
        )
        _assert_fails(
            bad_path,
            "arm,batch,round,pid,ns,total_ns\na,1,1,10,100,100,extra\n",
            "more fields",
        )
        _assert_fails(
            bad_path,
            "arm,batch,round,pid,ns,total_ns\na,1,1,10,100\n",
            "fewer fields",
        )
        _assert_fails(
            bad_path,
            "arm,batch,round,pid,ns,total_ns\na,1,1,10,100,100\na,1,1,11,110,110\n",
            "duplicate arm/batch/round",
        )
        _assert_fails(
            bad_path,
            "arm,batch,round,pid,ns,total_ns\n"
            "a,1,1,10,100,100\na,1,2,10,100,100\nb,1,1,11,100,100\n",
            "unbalanced arms/rounds",
        )

    print("self-test passed")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify and summarize raw CSVs from Linux benchmarks."
    )
    parser.add_argument("files", nargs="*", help="Raw benchmark CSV file(s)")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in unit/verification self-tests and exit",
    )
    args = parser.parse_args(argv)

    if args.self_test:
        _run_self_test()
        return 0

    if not args.files:
        parser.error("at least one CSV file is required unless --self-test is specified")

    all_rows: List[SummaryRow] = []
    try:
        for path in args.files:
            all_rows.extend(summarize_file(path))
    except (OSError, csv.Error, VerificationError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(OUTPUT_HEADER)
    for row in all_rows:
        writer.writerow(row.to_csv_fields())
    return 0


if __name__ == "__main__":
    sys.exit(main())
