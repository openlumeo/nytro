"""Focused negative cases for the optimizer rewrite semantic audit."""

from __future__ import annotations

import ast
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from nytro.optimizer.audit import check_rewrite
from nytro.optimizer.producer import (
    check_rewrite as check_producer_rewrite,
    transform as producer_transform,
)
from nytro.optimizer.scanner import transform


SUM_SOURCE = """def sum_values(rows):
    total = 0
    for value in rows:
        total += value
    return total
"""

WEIGHTED_SOURCE = """def weighted(rows):
    total = 0
    for left, right in rows:
        total += left * right
    return total
"""

COUNT_SOURCE = """def count_above(rows, threshold):
    total = 0
    for value in rows:
        if value > threshold:
            total += 1
    return total
"""

VALID_SOURCE = """def all_valid(rows, limit):
    for value in rows:
        if not 0 <= value <= limit:
            return False
    return True
"""

PRICE_SOURCE = """def price_totals(rows, model):
    sx = sy = sz = 0
    for _, name, (x, y, z) in rows:
        if type(name) is not str or name != model:
            return None
        if type(x) is not int or type(y) is not int or type(z) is not int:
            return None
        if not (0 <= x <= 10000000 and 0 <= y <= 10000000 and 0 <= z <= 10000000):
            return None
        sx += x
        sy += y
        sz += z
    return sx, sy, sz
"""

PROJECT_SOURCE = """class Bucket:
    def observe(self, result):
        rows = []
        spawns = {}
        seen = set()
        for (thread_id, _), turn in self._turns.items():
            for child, model in turn.spawned.items():
                spawns[child] = turn, model
            parent, fallback = spawns.get(thread_id, (None, None))
            first = parent is not None and thread_id not in seen
            seen.add(thread_id)
            for index, (override, counts) in enumerate(turn.usage):
                if index == 0 and turn.unverified_first and not first:
                    result.incomplete_thread_ids.add(thread_id)
                    continue
                model = (turn.model or fallback) if override is None else override
                rows.append((thread_id, model, counts))
        return rows
"""


class RewriteAuditCases(unittest.TestCase):
    def _transformed(self, source: str, name: str = "audit_case.py") -> tuple[str, list[dict]]:
        transformed, metadata = transform(source, name)
        self.assertTrue(metadata, "fixture did not match a preview loop template")
        return transformed, metadata

    def test_accepts_supported_templates_and_early_return(self) -> None:
        for source in (SUM_SOURCE, WEIGHTED_SOURCE, COUNT_SOURCE, VALID_SOURCE, PRICE_SOURCE):
            transformed, metadata = self._transformed(source)
            check_rewrite(source, transformed, metadata)

    def test_rejects_wrong_helper_kind(self) -> None:
        transformed, metadata = self._transformed(SUM_SOURCE)
        self.assertIn("'sum'", transformed)
        with self.assertRaises(ValueError):
            check_rewrite(SUM_SOURCE, transformed.replace("'sum'", "'count'", 1), metadata)

    def test_rejects_wrong_rows_or_operand_mapping(self) -> None:
        transformed, metadata = self._transformed(COUNT_SOURCE)
        changed = transformed.replace("'count', rows, threshold", "'count', rows, other", 1)
        self.assertNotEqual(changed, transformed)
        with self.assertRaises(ValueError):
            check_rewrite(COUNT_SOURCE, changed, metadata)

    def test_rejects_wrong_miss_guard(self) -> None:
        transformed, metadata = self._transformed(SUM_SOURCE)
        changed = transformed.replace("is None", "is not None", 1)
        self.assertNotEqual(changed, transformed)
        with self.assertRaises(ValueError):
            check_rewrite(SUM_SOURCE, changed, metadata)

    def test_rejects_wrong_fast_target(self) -> None:
        transformed, metadata = self._transformed(SUM_SOURCE)
        changed = transformed.replace("total = __nytro_scan", "other = __nytro_scan", 1)
        self.assertNotEqual(changed, transformed)
        with self.assertRaises(ValueError):
            check_rewrite(SUM_SOURCE, changed, metadata)

    def test_rejects_changed_unrelated_operation(self) -> None:
        transformed, metadata = self._transformed(VALID_SOURCE)
        changed = transformed.replace("return True", "return False", 1)
        self.assertNotEqual(changed, transformed)
        with self.assertRaises(ValueError):
            check_rewrite(VALID_SOURCE, changed, metadata)

    def test_rejects_metadata_kind_or_count_drift(self) -> None:
        transformed, metadata = self._transformed(WEIGHTED_SOURCE)
        with self.assertRaises(ValueError):
            check_rewrite(WEIGHTED_SOURCE, transformed, [])
        bad = [dict(metadata[0], kind="sum")]
        with self.assertRaises(ValueError):
            check_rewrite(WEIGHTED_SOURCE, transformed, bad)

    def test_accepts_weighted_prefix_resume_and_rejects_tampering(self) -> None:
        transformed, metadata = self._transformed(WEIGHTED_SOURCE)
        check_rewrite(WEIGHTED_SOURCE, transformed, metadata)

        for tamper in ("iterator", "prefix", "integer_test"):
            tree = ast.parse(transformed)
            weighted_fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef))
            call_index = next(
                index
                for index, node in enumerate(weighted_fn.body)
                if isinstance(node, ast.Assign)
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id == "__nytro_try_loop"
            )
            branch = weighted_fn.body[call_index + 1]
            resume = branch.orelse[0]
            if tamper == "iterator":
                resume.orelse[1].iter = ast.Name(id="rows", ctx=ast.Load())
            elif tamper == "prefix":
                resume.orelse[0].targets[0].elts[0] = ast.Name(id="other", ctx=ast.Store())
            else:
                resume.test.comparators[0] = ast.Name(id="bool", ctx=ast.Load())
            changed = ast.unparse(tree)
            with self.assertRaises(ValueError, msg=f"accepted tampered weighted {tamper} resume"):
                check_rewrite(WEIGHTED_SOURCE, changed, metadata)

    def test_project_metadata_uses_original_lines_in_mixed_module(self) -> None:
        source = WEIGHTED_SOURCE + "\n" * 80 + PROJECT_SOURCE
        transformed, metadata = producer_transform(source, "mixed.py")
        check_producer_rewrite(source, transformed, metadata)
        expected_line = next(
            line_number
            for line_number, line in enumerate(source.splitlines(), 1)
            if "for index, (override, counts)" in line
        )
        project_entries = [entry for entry in metadata if entry["kind"] == "project"]
        self.assertEqual(len(project_entries), 1)
        self.assertEqual(project_entries[0]["line"], expected_line)

        bad_line = [dict(entry) for entry in metadata]
        project_index = next(i for i, entry in enumerate(bad_line) if entry["kind"] == "project")
        bad_line[project_index]["line"] += 1
        with self.assertRaises(ValueError):
            check_producer_rewrite(source, transformed, bad_line)
        missing = [entry for entry in metadata if entry["kind"] != "project"]
        with self.assertRaises(ValueError):
            check_producer_rewrite(source, transformed, missing)

    def test_project_rejects_module_level_enumerate_shadow(self) -> None:
        source = "enumerate = list\n" + PROJECT_SOURCE
        transformed, metadata = producer_transform(source, "shadowed-enumerate.py")
        self.assertEqual(metadata, [])
        self.assertNotIn("_nytro_project", transformed)
        unrelated_local = "def unrelated():\n    enumerate = list\n" + PROJECT_SOURCE
        transformed, metadata = producer_transform(unrelated_local, "unrelated-enumerate.py")
        self.assertEqual(len([entry for entry in metadata if entry["kind"] == "project"]), 1)
        check_producer_rewrite(unrelated_local, transformed, metadata)


if __name__ == "__main__":
    unittest.main(verbosity=2)
