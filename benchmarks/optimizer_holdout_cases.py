#!/usr/bin/env python3
"""Held-out proof-gated native/fallback cases for renamed loop patterns."""

from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import sys
import sysconfig
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from nytro.optimizer import build, inspect_build, scan  # noqa: E402
from nytro import _bin_path  # noqa: E402


HOLDOUT_SOURCE = """\
def fold_units(sequence):
    accumulator = 0
    for unit in sequence:
        accumulator += unit
    return accumulator


def mix_pairs(sequence):
    accumulator = 0
    for left, right in sequence:
        accumulator += left * right
    return accumulator


def count_above(sequence, cutoff):
    accumulator = 0
    for item in sequence:
        if item > cutoff:
            accumulator += 1
    return accumulator


def within_range(sequence, ceiling):
    for item in sequence:
        if not 0 <= item <= ceiling:
            return False
    return True
"""


def _load(path: Path, alias: str):
    spec = importlib.util.spec_from_file_location(alias, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load built module {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tools_ready() -> bool:
    if not sys.platform.startswith("linux") or platform.machine() not in ("x86_64", "AMD64"):
        return False
    gil_check = getattr(sys, "_is_gil_enabled", None)
    if sysconfig.get_config_var("Py_GIL_DISABLED") or (callable(gil_check) and not gil_check()):
        return False
    try:
        nytro = _bin_path("nytro")
        checker = _bin_path("nytro-check")
    except FileNotFoundError:
        return False
    solver = os.environ.get("NYTRO_SMT_SOLVER") or shutil.which("z3") or shutil.which("cvc5")
    return bool(nytro and checker and solver)


class LateInt(int):
    """An int subclass must decline native decoding and use Python arithmetic."""


@unittest.skipUnless(_tools_ready(), "real Nytro/checker/SMT tools are required")
class OptimizerHoldoutCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls._tmp = tempfile.TemporaryDirectory(prefix="nytro-holdout-")
        base = Path(cls._tmp.name)
        source_dir = base / "src"
        source_dir.mkdir()
        source_file = source_dir / "heldout.py"
        source_file.write_text(HOLDOUT_SOURCE, encoding="utf-8")
        if scan(source_dir)["candidate_count"] != 4:
            raise AssertionError("held-out fixture must contain exactly four candidates")
        cls.modules = {}
        for mode in ("direct", "chunk"):
            output = base / f"build-{mode}"
            built = build(source_dir, output, mode=mode)
            inspected = inspect_build(output)
            if not inspected["ok"] or inspected["mode"] != mode:
                raise AssertionError(f"held-out {mode} build failed inspection: {inspected}")
            if inspected["manifest_digest"] != built["manifest_digest"]:
                raise AssertionError(f"held-out {mode} manifest digest changed")
            cls.modules[mode] = _load(output / "heldout.py", f"holdout_{mode}")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()
        super().tearDownClass()

    def test_native_hits_and_holdout_edges(self) -> None:
        rows = list(range(4096))
        pairs = [(i, i + 3) for i in range(1024)]
        for name, args in (
            ("fold_units", (rows,)),
            ("mix_pairs", (pairs,)),
            ("count_above", (rows, 2000)),
            ("within_range", (rows, 4095)),
        ):
            expected = getattr(self.modules["direct"], name)(*args)
            for mode, module in self.modules.items():
                self.assertEqual(getattr(module, name)(*args), expected)
                dispatcher = getattr(module, "__nytro_try_loop")
                self.assertEqual(dispatcher.__name__, mode)
                hit = dispatcher(
                    {
                        "fold_units": "sum",
                        "mix_pairs": "weighted",
                        "count_above": "count",
                        "within_range": "valid",
                    }[name],
                    args[0],
                    args[1] if len(args) > 1 else None,
                )
                self.assertIsNotNone(hit)
                if name == "mix_pairs":
                    self.assertIs(type(hit), int)

        for module in self.modules.values():
            # Late guard misses must rerun the source loop and retain exact Python results.
            late_ints = list(range(4096)) + [LateInt(7)]
            self.assertEqual(module.fold_units(late_ints), sum(late_ints))
            late_pairs = [(2, 3)] * 4096 + [(LateInt(5), 2)]
            partial = getattr(module, "__nytro_try_loop")("weighted", late_pairs, None)
            self.assertIs(type(partial), tuple)
            prefix, remainder = partial
            self.assertEqual(prefix, 4096 * 6)
            self.assertIs(type(remainder), type(iter([])))
            self.assertIs(next(remainder), late_pairs[-1])
            self.assertEqual(module.mix_pairs(late_pairs), sum(a * b for a, b in late_pairs))
            late_count = list(range(4096)) + [LateInt(5000)]
            self.assertEqual(module.count_above(late_count, 3000), sum(x > 3000 for x in late_count))
            late_valid = list(range(4096)) + [LateInt(1)]
            self.assertTrue(module.within_range(late_valid, 5000))
            self.assertFalse(module.within_range([0, 1, -(10**80)], 10))
            self.assertTrue(module.within_range([0, 1, 10**80], 10**100))
            self.assertFalse(module.within_range([0, 1, 10**80], 10))
            self.assertTrue(module.within_range([], 10))
            self.assertEqual(module.count_above([1, 2, 3], -1), 3)
            self.assertEqual(module.fold_units([4_000_000_000_000_000_001]), 4_000_000_000_000_000_001)
            # Five 10^18 products exceed the native 4*10^18 accumulator cap.
            self.assertEqual(module.mix_pairs([(10**9, 10**9)] * 5), 5 * 10**18)

    def test_side_effecting_addition_survives_late_miss(self) -> None:
        class Probe:
            def __init__(self, log, tag):
                self.log = log
                self.tag = tag

            def __radd__(self, other):
                self.log.append(("radd", self.tag, other))
                return self

            def __add__(self, other):
                self.log.append(("add", self.tag, getattr(other, "tag", other)))
                return self

        for module in self.modules.values():
            log = []
            a = Probe(log, "a")
            b = Probe(log, "b")
            result = module.fold_units([1] * 1024 + [a, b])
            self.assertIs(result, a)
            self.assertEqual(log, [("radd", "a", 1024), ("add", "a", "b")])

    def test_trace_and_profile_decline_native_dispatch(self) -> None:
        for module in self.modules.values():
            dispatcher = getattr(module, "__nytro_try_loop")
            for kind, rows, arg, function in (
                ("sum", [1, 2], None, module.fold_units),
                ("count", [1, 2], 1, lambda data, cutoff: module.count_above(data, cutoff)),
            ):
                prior = dispatcher(kind, rows, arg)
                self.assertIsNotNone(prior)
                try:
                    sys.settrace(lambda frame, event, value: None)
                    self.assertIsNone(dispatcher(kind, rows, arg))
                    if kind == "sum":
                        self.assertEqual(function(rows), 3)
                    else:
                        self.assertEqual(function(rows, arg), 1)
                finally:
                    sys.settrace(None)
                try:
                    sys.setprofile(lambda frame, event, value: None)
                    self.assertIsNone(dispatcher(kind, rows, arg))
                finally:
                    sys.setprofile(None)


if __name__ == "__main__":
    unittest.main()
