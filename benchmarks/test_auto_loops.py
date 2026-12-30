#!/usr/bin/env python3
"""Proof-gated integration and fallback parity tests for automatic loops.

This suite builds real verified artifacts and therefore requires the Nytro CLI,
nytro-check, and an external SMT solver. It is intentionally not a mocked native
adapter test.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import platform
import random
import shutil
import sys
import sysconfig
import tempfile
import unittest
from unittest import mock
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from nytro.optimizer import build, inspect_build, scan  # noqa: E402
from nytro.optimizer.runtime import bind  # noqa: E402
from nytro import _bin_path  # noqa: E402


SOURCE = """
def sum_rows(rows):
    total = 0
    for x in rows:
        total += x
    return total

def weighted_rows(rows):
    total = 0
    for x, y in rows:
        total += x * y
    return total

def count_rows(rows, threshold):
    total = 0
    for x in rows:
        if x > threshold:
            total += 1
    return total

def all_valid(rows, limit):
    for x in rows:
        if not 0 <= x <= limit:
            return False
    return True

def price_rows(rows, model):
    sx = sy = sz = 0
    for _, name, (x, y, z) in rows:
        if type(name) is not str or name != model:
            return None
        if type(x) is not int or type(y) is not int or type(z) is not int:
            return None
        if not (0 <= x <= 10_000_000 and 0 <= y <= 10_000_000 and 0 <= z <= 10_000_000):
            return None
        sx += x
        sy += y
        sz += z
    return sx, sy, sz
"""


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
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


@unittest.skipUnless(_tools_ready(), "real Nytro/checker/SMT tools are required")
class AutoLoopIntegration(unittest.TestCase):
    def test_direct_chunk_parity_tamper_and_nested_binding(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nytro-auto-loops-") as tmp:
            base = Path(tmp)
            source = base / "src"
            nested = source / "nested" / "deep"
            nested.mkdir(parents=True)
            (source / "__init__.py").write_text("", encoding="utf-8")
            (source / "nested" / "__init__.py").write_text("", encoding="utf-8")
            (nested / "loops.py").write_text(SOURCE, encoding="utf-8")
            scan_result = scan(source)
            self.assertEqual(scan_result["candidate_count"], 5)

            outputs: list[Path] = []
            modules = {}
            for mode in ("direct", "chunk"):
                out = base / f"build-{mode}"
                result = build(source, out, mode=mode)
                checked = inspect_build(out)
                self.assertTrue(checked["ok"])
                self.assertEqual(checked["mode"], mode)
                self.assertEqual(result["manifest_digest"], checked["manifest_digest"])
                outputs.append(out)
                modules[mode] = _load(out / "nested" / "deep" / "loops.py", f"auto_{mode}")

            rng = random.Random(20261230)
            ints = [rng.randrange(0, 10_000_001) for _ in range(777)]
            pairs = [(rng.randrange(0, 1_000_001), rng.randrange(0, 1_000_001)) for _ in range(513)]
            prices = [
                ("ignored", "model-a", (a, b, c))
                for a, b, c in (
                    (rng.randrange(10_000_001), rng.randrange(10_000_001), rng.randrange(10_000_001))
                    for _ in range(300)
                )
            ]
            prices += [("ignored", "model-b", (1, 2, 3))]
            for mode, module in modules.items():
                self.assertEqual(getattr(module, "__nytro_try_loop").__name__, mode)
                self.assertEqual(module.sum_rows(ints), sum(ints))
                self.assertEqual(module.weighted_rows(pairs), sum(x * y for x, y in pairs))
                self.assertEqual(module.count_rows(ints, 4_500_000), sum(x > 4_500_000 for x in ints))
                self.assertTrue(module.all_valid(ints, 10_000_000))
                self.assertEqual(
                    module.price_rows(prices[:-1], "model-a"),
                    tuple(sum(row[2][col] for row in prices[:-1]) for col in range(3)),
                )
                self.assertIsNone(module.price_rows(prices, "model-a"))
                # Guard misses execute the original Python loop and preserve results.
                self.assertEqual(module.sum_rows([1, True, 2]), 4)
                self.assertEqual(module.sum_rows((-3, 5)), 2)
                self.assertEqual(module.weighted_rows([(2, 3), (10**10, 2)]), 20_000_000_006)
                self.assertFalse(module.all_valid([1, 20, 2], 10))
                self.assertTrue(module.all_valid([True], 1))
                self.assertEqual(module.count_rows([1, 2], -1), 2)
                self.assertIsNone(module.price_rows([("ignored", "model-a", (True, 2, 3))], "model-a"))
                self.assertIsNone(
                    module.price_rows([("ignored", "model-a", (10_000_001, 2, 3))], "model-a")
                )
                with mock.patch.object(module, "type", lambda _value: int, create=True):
                    self.assertIsNone(module.price_rows(prices[:-1], "model-a"))
                with mock.patch.object(module, "str", int, create=True):
                    self.assertIsNone(module.price_rows(prices[:-1], "model-a"))
                with mock.patch.object(module, "int", str, create=True):
                    self.assertIsNone(module.price_rows(prices[:-1], "model-a"))

                late_bad = [(1, 2)] * 4095 + [(1, -1)]
                self.assertEqual(module.weighted_rows(late_bad), 8189)

            # A stale manifest digest and post-build artifact mutation both bind to miss.
            good = outputs[0] / "nested" / "deep" / "loops.py"
            manifest = outputs[0] / ".nytro" / "manifest.json"
            digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
            dispatch = bind(good, digest, "../..")
            self.assertEqual(dispatch.__name__, "direct")
            self.assertEqual(dispatch("sum", [1], None), 1)
            self.assertIsNone(bind(good, "0" * 64, "../..")("sum", [1], None))

            tampered = base / "tampered-build"
            shutil.copytree(outputs[1], tampered)
            changed = tampered / ".nytro" / "_nytro_loops.so"
            original = changed.read_bytes()
            try:
                changed.write_bytes(original + b"tamper")
                stale = tampered / "nested" / "deep" / "loops.py"
                stale_digest = hashlib.sha256(
                    (tampered / ".nytro" / "manifest.json").read_bytes()
                ).hexdigest()
                self.assertIsNone(bind(stale, stale_digest, "../..")("sum", [1], None))
            finally:
                changed.write_bytes(original)

            changed_source_tree = base / "tampered-source"
            shutil.copytree(outputs[0], changed_source_tree)
            changed_source = changed_source_tree / "nested" / "deep" / "loops.py"
            changed_source.write_text(
                changed_source.read_text(encoding="utf-8") + "# modified\n", encoding="utf-8"
            )
            self.assertIsNone(bind(changed_source, digest, "../..")("sum", [1], None))

            changed_proof_tree = base / "tampered-proof"
            shutil.copytree(outputs[0], changed_proof_tree)
            changed_proof = changed_proof_tree / ".nytro" / "proofs" / "opt_add" / "opt_add.pyvir"
            changed_proof.write_bytes(changed_proof.read_bytes() + b"tamper")
            proof_module = changed_proof_tree / "nested" / "deep" / "loops.py"
            self.assertIsNone(bind(proof_module, digest, "../..")("sum", [1], None))


class OptimizerHardeningTests(unittest.TestCase):
    def test_runtime_and_builder_hardening_guards(self) -> None:
        from nytro.optimizer.builder import _compile_combined_c
        from nytro.optimizer.runtime import _read_bytes_bounded

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "oversized.bin"
            p.write_bytes(b"A" * 64)
            self.assertEqual(_read_bytes_bounded(p, 64), b"A" * 64)
            self.assertIsNone(_read_bytes_bounded(p, 63))

            with mock.patch.dict(os.environ, {"CC": "bad compiler --flag"}):
                with self.assertRaises(RuntimeError):
                    _compile_combined_c("int x = 0;\n", Path(tmp) / "out.so")


if __name__ == "__main__":
    unittest.main()
