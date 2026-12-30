#!/usr/bin/env python3
"""Proof-gated integration cases for weighted late-miss resume."""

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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from nytro import _bin_path  # noqa: E402
from nytro.optimizer import build, inspect_build  # noqa: E402


FIXTURE = """def weighted(rows):
    total = 0
    for x, y in rows:
        total += x * y
    return total
"""


def tools_ready() -> bool:
    if not sys.platform.startswith("linux") or platform.machine() not in ("x86_64", "AMD64"):
        return False
    gil_check = getattr(sys, "_is_gil_enabled", None)
    if sysconfig.get_config_var("Py_GIL_DISABLED") or (callable(gil_check) and not gil_check()):
        return False
    try:
        _bin_path("nytro")
        _bin_path("nytro-check")
    except FileNotFoundError:
        return False
    return bool(os.environ.get("NYTRO_SMT_SOLVER") or shutil.which("z3") or shutil.which("cvc5"))


def load_module(path: Path, alias: str):
    spec = importlib.util.spec_from_file_location(alias, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load built module {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def resume_result(module, rows: list[tuple[object, object]], chunked: bool):
    result = module.__nytro_try_loop("weighted", rows, None)
    if result is None or type(result) is int:
        return result
    if type(result) is not tuple or len(result) != 2:
        raise AssertionError(f"invalid resume result {result!r}")
    prefix, iterator = result
    if type(prefix) is not int or type(iterator) is not type(iter(rows)):
        raise AssertionError("resume must return an exact prefix int and list iterator")
    return prefix, iterator


def resume_python(result, rows: list[tuple[object, object]]) -> int:
    if type(result) is int:
        return result
    if result is None:
        return sum(x * y for x, y in rows)
    prefix, iterator = result
    total = prefix
    for x, y in iterator:
        total += x * y
    return total


@unittest.skipUnless(tools_ready(), "real Nytro/checker/external SMT tools are required")
class WeightedResumeCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls._temp = tempfile.TemporaryDirectory(prefix="nytro-resume-")
        base = Path(cls._temp.name)
        source = base / "src"
        source.mkdir()
        (source / "resume_fixture.py").write_text(FIXTURE, encoding="utf-8")
        cls.modules = {}
        for mode in ("direct", "chunk"):
            out = base / f"build-{mode}"
            built = build(source, out, mode=mode)
            inspected = inspect_build(out)
            if not inspected.get("ok") or inspected.get("mode") != mode:
                raise AssertionError(f"{mode} build did not pass proof inspection: {inspected}")
            if inspected["manifest_digest"] != built["manifest_digest"]:
                raise AssertionError(f"{mode} build manifest changed during inspection")
            cls.modules[mode] = load_module(out / "resume_fixture.py", f"resume_{mode}")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._temp.cleanup()
        super().tearDownClass()

    def test_full_hit_and_zero_prefix_miss(self) -> None:
        for mode, module in self.modules.items():
            rows = [(i, i + 2) for i in range(400)]
            result = resume_result(module, rows, mode == "chunk")
            self.assertEqual(result, sum(x * y for x, y in rows))
            self.assertIs(type(result), int)
            self.assertIsNone(resume_result(module, [(-1, 3), (4, 5)], mode == "chunk"))
            self.assertEqual(module.weighted(rows), sum(x * y for x, y in rows))

    def test_direct_resume_starts_at_first_miss(self) -> None:
        rows = [(2, 3)] * 300 + [(-1, 7)] + [(5, 6)] * 299
        result = resume_result(self.modules["direct"], rows, False)
        self.assertIs(type(result), tuple)
        prefix, iterator = result
        self.assertEqual(prefix, 300 * 6)
        self.assertEqual(next(iterator), (-1, 7))
        self.assertEqual(
            resume_python(resume_result(self.modules["direct"], rows, False), rows),
            sum(x * y for x, y in rows),
        )
        self.assertEqual(self.modules["direct"].weighted(rows), sum(x * y for x, y in rows))

    def test_chunk_resume_preserves_uncommitted_chunk(self) -> None:
        rows = [(2, 3)] * 300 + [(-1, 7)] + [(5, 6)] * 299
        result = resume_result(self.modules["chunk"], rows, True)
        self.assertIs(type(result), tuple)
        prefix, iterator = result
        self.assertEqual(prefix, 256 * 6)
        self.assertEqual(next(iterator), (2, 3))
        self.assertEqual(
            resume_python(resume_result(self.modules["chunk"], rows, True), rows),
            sum(x * y for x, y in rows),
        )
        self.assertEqual(self.modules["chunk"].weighted(rows), sum(x * y for x, y in rows))

    def test_invalid_big_integer_resumes_without_losing_python_behavior(self) -> None:
        rows = [(2, 3)] * 300 + [(10**100, 7)] + [(5, 6)] * 299
        for mode, module in self.modules.items():
            result = resume_result(module, rows, mode == "chunk")
            self.assertIs(type(result), tuple)
            self.assertEqual(resume_python(result, rows), sum(x * y for x, y in rows))
            self.assertEqual(module.weighted(rows), sum(x * y for x, y in rows))

    def test_python_overload_and_error_are_deferred_to_iterator(self) -> None:
        class Multiplier:
            def __init__(self) -> None:
                self.calls = 0

            def __mul__(self, other):
                self.calls += 1
                return 13

        class Explodes:
            def __mul__(self, other):
                raise LookupError("preserved weighted fallback error")

        for mode, module in self.modules.items():
            value = Multiplier()
            rows = [(2, 3)] * 300 + [(value, 4)] + [(5, 6)] * 299
            result = resume_result(module, rows, mode == "chunk")
            self.assertIs(type(result), tuple)
            self.assertEqual(resume_python(result, rows), 300 * 6 + 13 + 299 * 30)
            self.assertEqual(value.calls, 1)
            self.assertEqual(module.weighted(rows), 300 * 6 + 13 + 299 * 30)
            self.assertEqual(value.calls, 2)

            error_rows = [(2, 3)] * 300 + [(Explodes(), 4)] + [(5, 6)] * 299
            error_result = resume_result(module, error_rows, mode == "chunk")
            self.assertIs(type(error_result), tuple)
            with self.assertRaisesRegex(LookupError, "preserved weighted fallback error"):
                resume_python(error_result, error_rows)
            with self.assertRaisesRegex(LookupError, "preserved weighted fallback error"):
                module.weighted(error_rows)

    def test_resumed_list_iterator_observes_list_mutation(self) -> None:
        for mode, module in self.modules.items():
            rows = [(2, 3)] * 300 + [(-1, 7), (5, 6)]
            result = resume_result(module, rows, mode == "chunk")
            self.assertIs(type(result), tuple)
            prefix, iterator = result
            rows[300] = (4, 5)
            rows.append((7, 8))
            total = prefix
            for x, y in iterator:
                total += x * y
            self.assertEqual(total, 300 * 6 + 20 + 30 + 56)

    def test_overflow_resumes_at_unconsumed_pair(self) -> None:
        rows = [(1_000_000_000, 1_000_000_000)] * 5
        for mode, module in self.modules.items():
            result = resume_result(module, rows, mode == "chunk")
            self.assertIs(type(result), tuple)
            prefix, iterator = result
            self.assertEqual(prefix, 4_000_000_000_000_000_000)
            self.assertEqual(next(iterator), rows[4])
            self.assertEqual(module.weighted(rows), 5_000_000_000_000_000_000)
            self.assertEqual(
                resume_python(resume_result(module, rows, mode == "chunk"), rows),
                5_000_000_000_000_000_000,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
