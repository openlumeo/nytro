#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
import random
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

_PYTHON_DIR = str(Path(__file__).resolve().parents[1] / "python")
if _PYTHON_DIR not in sys.path:
    sys.path.insert(0, _PYTHON_DIR)

from nytro.optimizer import build  # noqa: E402

MODULE_FILENAME = "auto_loops_fixture.py"

FIXTURE_SOURCE = """\
def weighted(rows):
    total = 0
    for x, y in rows:
        total += x * y
    return total


def valid(rows, limit):
    for x in rows:
        if not 0 <= x <= limit:
            return False
    return True


def count(rows, threshold):
    total = 0
    for x in rows:
        if x > threshold:
            total += 1
    return total
"""


def _builtin_weighted(rows: list[tuple[int, int]]) -> int:
    return sum(x * y for x, y in rows)


def _builtin_valid(rows: list[int], limit: int) -> bool:
    return all(0 <= x <= limit for x in rows)


def _builtin_count(rows: list[int], threshold: int) -> int:
    return sum(1 for x in rows if x > threshold)


BUILTINS: dict[str, Callable[..., Any]] = {
    "weighted": _builtin_weighted,
    "valid": _builtin_valid,
    "count": _builtin_count,
}


def load_module(alias: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(alias, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {path}")
    module = importlib.util.module_from_spec(spec)
    parent = str(path.parent)
    added = parent not in sys.path
    if added:
        sys.path.insert(0, parent)
    try:
        sys.modules[alias] = module
        spec.loader.exec_module(module)
    finally:
        if added and parent in sys.path:
            sys.path.remove(parent)
    return module


def public_functions(module: Any) -> list[str]:
    return [name for name, obj in vars(module).items() if not name.startswith("_") and callable(obj)]


def make_cases(seed: int) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []

    def add_case(
        name: str, func: str, size: int, arity: int, builder: Callable[[random.Random], tuple[Any, ...]]
    ) -> None:
        rotations = 8 if size <= 16 else 4
        pool = []
        for idx in range(rotations):
            rng = random.Random(seed + len(cases) * 1009 + idx * 37)
            pool.append(builder(rng))
        cases.append(
            {
                "name": name,
                "function": func,
                "size": size,
                "arity": arity,
                "pool": pool,
            }
        )

    def weighted_builder(n: int) -> Callable[[random.Random], tuple[Any, ...]]:
        def _build(rng: random.Random) -> tuple[Any, ...]:
            rows = [(rng.randint(0, 1000), rng.randint(0, 1000)) for _ in range(n)]
            return (rows,)

        return _build

    def weighted_interior_fallback_builder(n: int) -> Callable[[random.Random], tuple[Any, ...]]:
        def _build(rng: random.Random) -> tuple[Any, ...]:
            rows = weighted_builder(n)(rng)[0]
            position = rng.randint((n * 70) // 100, min((n * 99) // 100, n - 2))
            rows[position] = (-1, rng.randint(0, 1000))
            return (rows,)

        return _build

    def valid_builder(n: int, mode: str) -> Callable[[random.Random], tuple[Any, ...]]:
        limit = 100_000

        def _build(rng: random.Random) -> tuple[Any, ...]:
            rows = [rng.randint(0, limit) for _ in range(n)]
            if mode == "first":
                rows[0] = -1
            elif mode == "last":
                rows[-1] = limit + 1
            return (rows, limit)

        return _build

    def count_builder(n: int) -> Callable[[random.Random], tuple[Any, ...]]:
        threshold = 50_000

        def _build(rng: random.Random) -> tuple[Any, ...]:
            half = n // 2
            above = [rng.randint(threshold + 1, 100_000) for _ in range(half)]
            below = [rng.randint(0, threshold) for _ in range(n - half)]
            rows = above + below
            rng.shuffle(rows)
            return (rows, threshold)

        return _build

    add_case("weighted_100k", "weighted", 100_000, 1, weighted_builder(100_000))
    add_case("weighted_n8", "weighted", 8, 1, weighted_builder(8))
    add_case("valid_65536", "valid", 65_536, 2, valid_builder(65_536, "all"))
    add_case("valid_n8", "valid", 8, 2, valid_builder(8, "all"))
    add_case("valid_invalid_first", "valid", 65_536, 2, valid_builder(65_536, "first"))
    add_case("valid_invalid_last", "valid", 65_536, 2, valid_builder(65_536, "last"))
    add_case("count_65536_50pct", "count", 65_536, 2, count_builder(65_536))
    add_case("count_n8", "count", 8, 2, count_builder(8))
    # A tuple input must decline immediately. The tail-invalid case is rejected
    # by the adapter's last-element preflight; the interior case reaches the
    # late fallback path after a valid tail passes that preflight.
    add_case(
        "weighted_tuple_fallback", "weighted", 4096, 1, lambda rng: (tuple(weighted_builder(4096)(rng)[0]),)
    )
    add_case(
        "weighted_late_fallback",
        "weighted",
        4096,
        1,
        lambda rng: (weighted_builder(4095)(rng)[0] + [(-1, 2)],),
    )
    add_case(
        "weighted_interior_fallback",
        "weighted",
        4096,
        1,
        weighted_interior_fallback_builder(4096),
    )
    return cases


def verify_case(case_name: str, impls: dict[str, Callable[..., Any]], pool: list[tuple[Any, ...]]) -> None:
    ref_fn = impls["python"]
    for idx, args in enumerate(pool):
        expected = ref_fn(*args)
        for label, fn in impls.items():
            if label == "python":
                continue
            actual = fn(*args)
            if actual != expected or type(actual) is not type(expected):
                raise AssertionError(
                    f"Verification mismatch in {case_name} [{label}] input#{idx}: "
                    f"got {actual!r} ({type(actual).__name__}), expected {expected!r} ({type(expected).__name__})"
                )


def _call_batch(fn: Callable[..., Any], ring: tuple[Any, ...], arity: int) -> None:
    if arity == 1:
        for a0 in ring:
            fn(a0)
    else:
        for a0, a1 in ring:
            fn(a0, a1)


def confirm_dispatch(module, name, pool):
    """Count full hits, safe resumptions, and complete misses outside timing."""
    dispatch = module.__nytro_try_loop
    counts = {"full_hits": 0, "partial_resumes": 0, "complete_misses": 0}

    def track(*args):
        result = dispatch(*args)
        if result is None:
            counts["complete_misses"] += 1
        elif type(result) is tuple:
            if (
                len(result) != 2
                or type(result[0]) is not int
                or len(args) < 2
                or type(result[1]) is not type(iter(args[1]))
            ):
                raise RuntimeError(f"malformed partial resume result: {result!r}")
            counts["partial_resumes"] += 1
        else:
            counts["full_hits"] += 1
        return result

    module.__nytro_try_loop = track
    try:
        for args in pool:
            getattr(module, name)(*args)
    finally:
        module.__nytro_try_loop = dispatch
    return counts


def prepare_ring(
    fn: Callable[..., Any],
    pool: list[tuple[Any, ...]],
    arity: int,
    warmup_target_ns: int = 10_000_000,
) -> tuple[int, tuple[Any, ...]]:
    for args in pool:
        fn(*args)

    batch = len(pool)
    while True:
        ring = tuple((pool * ((batch // len(pool)) + 1))[:batch])
        t0 = time.perf_counter_ns()
        _call_batch(fn, tuple(a[0] for a in ring) if arity == 1 else ring, arity)
        dt = time.perf_counter_ns() - t0
        if dt >= warmup_target_ns or batch >= 262_144:
            break
        batch *= 2

    if arity == 1:
        return batch, tuple(args[0] for args in ring)
    return batch, ring


def measure_variant(
    fn: Callable[..., Any],
    batch: int,
    ring: tuple[Any, ...],
    arity: int,
    target_ns: int,
) -> tuple[float, float]:
    calls = 0
    t0 = time.perf_counter_ns()
    if arity == 1:
        while True:
            for a0 in ring:
                fn(a0)
            calls += batch
            now = time.perf_counter_ns()
            if now - t0 >= target_ns:
                break
    else:
        while True:
            for a0, a1 in ring:
                fn(a0, a1)
            calls += batch
            now = time.perf_counter_ns()
            if now - t0 >= target_ns:
                break
    elapsed_ns = max(1, now - t0)
    ns_per_op = elapsed_ns / calls
    ops_per_s = (calls * 1_000_000_000.0) / elapsed_ns
    return ns_per_op, ops_per_s


def run_benchmarks(blocks: int, seconds: float, seed: int) -> dict[str, Any]:
    target_ns = max(1, int(seconds * 1_000_000_000))

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        src_dir = root / "src"
        direct_dir = root / "direct"
        chunk_dir = root / "chunk"
        src_dir.mkdir()

        src_file = src_dir / MODULE_FILENAME
        src_file.write_text(FIXTURE_SOURCE, encoding="utf-8")

        build(str(src_dir), str(direct_dir), mode="direct")
        build(str(src_dir), str(chunk_dir), mode="chunk")

        py_mod = load_module("_bench_auto_loops_py", src_file)
        direct_mod = load_module("_bench_auto_loops_direct", direct_dir / MODULE_FILENAME)
        chunk_mod = load_module("_bench_auto_loops_chunk", chunk_dir / MODULE_FILENAME)

        pub_funcs = public_functions(py_mod)
        cases = [c for c in make_cases(seed) if c["function"] in pub_funcs]

        results_out: list[dict[str, Any]] = []
        variant_names = ["python", "builtin", "direct", "chunk"]

        for case in cases:
            fname = case["function"]
            pool = case["pool"]
            arity = case["arity"]
            impls: dict[str, Callable[..., Any]] = {
                "python": getattr(py_mod, fname),
                "builtin": BUILTINS[fname],
                "direct": getattr(direct_mod, fname),
                "chunk": getattr(chunk_mod, fname),
            }

            verify_case(case["name"], impls, pool)

            hits = {
                key: confirm_dispatch(mod, fname, pool)
                for key, mod in (("direct", direct_mod), ("chunk", chunk_mod))
            }
            if case["name"] in {"weighted_100k", "valid_65536", "count_65536_50pct"}:
                if any(
                    counts["full_hits"] != len(pool)
                    or counts["partial_resumes"] != 0
                    or counts["complete_misses"] != 0
                    for counts in hits.values()
                ):
                    raise RuntimeError(f"native preflight failed for {case['name']}: {hits}")
            if case["name"] in {"weighted_late_fallback", "weighted_interior_fallback"}:
                if any(
                    counts["partial_resumes"] != len(pool)
                    or counts["full_hits"] != 0
                    or counts["complete_misses"] != 0
                    for counts in hits.values()
                ):
                    raise RuntimeError(f"weighted fallback did not resume for every fixture: {hits}")
            if case["name"] == "weighted_tuple_fallback":
                if any(
                    counts["complete_misses"] != len(pool)
                    or counts["full_hits"] != 0
                    or counts["partial_resumes"] != 0
                    for counts in hits.values()
                ):
                    raise RuntimeError(f"tuple fallback did not completely miss: {hits}")
            rings = {vname: prepare_ring(impls[vname], pool, arity) for vname in variant_names}
            block_ns: dict[str, list[float]] = {v: [] for v in variant_names}
            block_ops: dict[str, list[float]] = {v: [] for v in variant_names}

            for block in range(blocks):
                shift = block % len(variant_names)
                order = variant_names[shift:] + variant_names[:shift]
                if (block // len(variant_names)) % 2 == 1:
                    order.reverse()
                for vname in order:
                    batch, ring = rings[vname]
                    ns_val, ops_val = measure_variant(impls[vname], batch, ring, arity, target_ns)
                    block_ns[vname].append(ns_val)
                    block_ops[vname].append(ops_val)

            py_med = statistics.median(block_ns["python"])
            bi_med = statistics.median(block_ns["builtin"])
            case_results: dict[str, Any] = {}
            for vname in variant_names:
                ns_samples = block_ns[vname]
                ops_samples = block_ops[vname]
                med_ns = statistics.median(ns_samples)
                case_results[vname] = {
                    "median_ns": round(med_ns, 3),
                    "mean_ns": round(statistics.fmean(ns_samples), 3),
                    "min_ns": round(min(ns_samples), 3),
                    "max_ns": round(max(ns_samples), 3),
                    "median_ops_s": round(statistics.median(ops_samples), 3),
                    "mean_ops_s": round(statistics.fmean(ops_samples), 3),
                    "speedup_vs_python": round(py_med / med_ns, 3),
                    "speedup_vs_builtin": round(bi_med / med_ns, 3),
                    "block_ns": [round(x, 3) for x in ns_samples],
                    "block_ops_s": [round(x, 3) for x in ops_samples],
                }

            results_out.append(
                {
                    "name": case["name"],
                    "function": fname,
                    "size": case["size"],
                    "rotations": len(pool),
                    "results": case_results,
                    "native_hits": {
                        key: counts["full_hits"] + counts["partial_resumes"] for key, counts in hits.items()
                    },
                    "dispatch_counts": hits,
                    "resume_counts": {key: counts["partial_resumes"] for key, counts in hits.items()},
                }
            )

    return {
        "meta": {
            "python_version": sys.version.split()[0],
            "blocks": blocks,
            "seconds": seconds,
            "seed": seed,
            "public_functions": pub_funcs,
            "variants": variant_names,
        },
        "benchmarks": results_out,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark auto-compiled Python loops.")
    parser.add_argument("--blocks", type=int, default=6, help="Number of balanced measurement blocks.")
    parser.add_argument("--seconds", type=float, default=0.2, help="Target seconds per variant per block.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument("--output", type=str, default="-", help="Output JSON path or '-' for stdout.")
    args = parser.parse_args(argv)
    if args.blocks < 1:
        parser.error("--blocks must be >= 1")
    if args.seconds <= 0:
        parser.error("--seconds must be > 0")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = run_benchmarks(blocks=args.blocks, seconds=args.seconds, seed=args.seed)
    payload = json.dumps(report, indent=2) + "\n"
    if args.output == "-":
        sys.stdout.write(payload)
    else:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
