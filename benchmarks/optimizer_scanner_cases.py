"""Focused semantic cases for the conservative optimizer loop scanner."""

from __future__ import annotations
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import importlib.util

_scanner_path = Path(__file__).resolve().parents[1] / "python" / "nytro" / "optimizer" / "scanner.py"
_spec = importlib.util.spec_from_file_location("nytro_optimizer_scanner_cases", _scanner_path)
_scanner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_scanner)
transform = _scanner.transform


def run_source(source, helper):
    rewritten, records = transform(source, "case.py")
    namespace = {"__nytro_try_loop": helper}
    exec(compile(rewritten, "case.py", "exec"), namespace)
    return namespace, records


class ScannerCases(unittest.TestCase):
    def test_sum_fast_and_fallback(self):
        source = "def f(rows):\n    total = 0\n    for x in rows:\n        total += x\n    return total\n"
        ns, records = run_source(source, lambda *args: 17)
        self.assertEqual((records[0]["kind"], ns["f"]([1, 2])), ("sum", 17))
        ns, _ = run_source(source, lambda *args: None)
        self.assertEqual(ns["f"]([1, 2]), 3)

    def test_weighted_count_valid(self):
        weighted = (
            "def f(rows):\n    total = 0\n    for x, y in rows:\n        total += x * y\n    return total\n"
        )
        ns, rec = run_source(weighted, lambda *args: 33)
        self.assertEqual((rec[0]["kind"], ns["f"]([(2, 4)])), ("weighted", 33))

        def partial(kind, rows, arg):
            self.assertEqual((kind, arg), ("weighted", None))
            remaining = iter(rows)
            prefix = 0
            for _ in range(2):
                left, right = next(remaining)
                prefix += left * right
            return prefix, remaining

        ns, rec = run_source(weighted, partial)
        self.assertEqual(rec[0]["kind"], "weighted")
        rows = [(2, 4), (3, 5), (7, 11), (13, 17)]
        self.assertEqual(ns["f"](rows), sum(x * y for x, y in rows))
        count = "def f(rows, threshold):\n    total = 0\n    for x in rows:\n        if x > threshold:\n            total += 1\n    return total\n"
        ns, rec = run_source(count, lambda *args: 2)
        self.assertEqual((rec[0]["kind"], ns["f"]([1, 4], 2)), ("count", 2))
        valid = "def f(rows, limit):\n    for x in rows:\n        if not 0 <= x <= limit:\n            return False\n    return True\n"
        ns, rec = run_source(valid, lambda *args: False)
        self.assertEqual((rec[0]["kind"], ns["f"]([1], 4)), ("valid", False))
        ns, _ = run_source(valid, lambda *args: None)
        self.assertFalse(ns["f"]([8], 4))

    def test_pricing_shape(self):
        source = "def price(rows, model):\n    sx = sy = sz = 0\n    for _, name, (x, y, z) in rows:\n        if type(name) is not str or name != model:\n            return None\n        if type(x) is not int or type(y) is not int or type(z) is not int:\n            return None\n        if not (0 <= x <= 10_000_000 and 0 <= y <= 10_000_000 and 0 <= z <= 10_000_000):\n            return None\n        sx += x\n        sy += y\n        sz += z\n    return sx, sy, sz\n"
        ns, rec = run_source(source, lambda *args: (3, 4, 5))
        self.assertEqual((rec[0]["kind"], ns["price"]([], "model")), ("price", (3, 4, 5)))

    def test_rejections_and_unique_temp(self):
        live = "def f(rows):\n    total = 0\n    for x in rows:\n        total += x\n    return total, x\n"
        dynamic = "def f(rows):\n    total = 0\n    for x in rows:\n        total += x\n    return total, locals()\n"
        float_init = (
            "def f(rows):\n    total = 0.0\n    for x in rows:\n        total += x\n    return total\n"
        )
        for source in (live, dynamic, float_init):
            self.assertEqual(transform(source, "unsafe.py")[1], [])
        source = "__nytro_scan_case_py = 1\ndef f(rows):\n    total = 0\n    for x in rows:\n        total += x\n    return total\n"
        rewritten, rec = transform(source, "case.py")
        self.assertTrue(rec)
        self.assertIn("__nytro_scan_case_py_1", rewritten)
        self.assertEqual(transform("total = 0\nfor x in rows:\n    total += x\n", "m.py")[1], [])
        valid_without_final_return = "def f(rows, limit):\n    for x in rows:\n        if not 0 <= x <= limit:\n            return False\n    side_effect()\n    return True\n"
        self.assertEqual(transform(valid_without_final_return, "v.py")[1], [])
        stale_closure = "def f(rows):\n    def get_x():\n        return x\n    total = 0\n    for x in rows:\n        total += x\n    return total, get_x()\n"
        self.assertEqual(transform(stale_closure, "closure.py")[1], [])
        method = "class C:\n    def f(self, rows):\n        total = 0\n        for x in rows:\n            total += x\n        return total\n"
        self.assertEqual(transform(method, "method.py")[1], [])
        class_source = "class C:\n    total = 0\n    for x in rows:\n        total += x\n"
        self.assertEqual(transform(class_source, "class.py")[1], [])
        shadow_helper = "def f(rows):\n    __nytro_try_loop = None\n    total = 0\n    for x in rows:\n        total += x\n    return total\n"
        self.assertEqual(transform(shadow_helper, "helper.py")[1], [])
        renamed_price = 'def price(rows, rates):\n    model, rate = "m", 1\n    aa = bb = cc = 0\n    for ignored, item, (u, v, w) in rows:\n        if type(item) is not str or item != model:\n            return None\n        if type(u) is not int or type(v) is not int or type(w) is not int:\n            return None\n        if not (0 <= u <= 10_000_000 and 0 <= v <= 10_000_000 and 0 <= w <= 10_000_000):\n            return None\n        aa += u\n        bb += v\n        cc += w\n    return aa, bb, cc\n'
        self.assertEqual(transform(renamed_price, "renamed.py")[1][0]["kind"], "price")
        shadowed_builtin = renamed_price.replace(
            "    aa = bb = cc = 0", "    type = str\n    aa = bb = cc = 0"
        )
        self.assertEqual(transform(shadowed_builtin, "shadow.py")[1], [])
        dynamic_builtin = "import builtins\nbuiltins.type = object\n" + renamed_price.split("\n", 1)[1]
        self.assertEqual(transform(dynamic_builtin, "dynamic-builtins.py")[1], [])
        builtin_dict_write = '__builtins__["type"] = object\n' + renamed_price.split("\n", 1)[1]
        self.assertEqual(transform(builtin_dict_write, "builtin-dict.py")[1], [])
        shadow_helper = "__nytro_try_loop = None\n" + source
        self.assertEqual(transform(shadow_helper, "global-helper.py")[1], [])
        duplicate_loop_name = (
            "def f(rows):\n    total = 0\n    for x, x in rows:\n        total += x\n    return total\n"
        )
        self.assertEqual(transform(duplicate_loop_name, "dup.py")[1], [])
        deleted_binding = "def f(rows):\n    total = 0\n    for x in rows:\n        total += x\n    del x\n    return total\n"
        self.assertEqual(transform(deleted_binding, "delete.py")[1], [])
        repeated_init = "def f(rows):\n    total = 0\n    total = 0\n    for x in rows:\n        total += x\n    return total\n"
        self.assertEqual(transform(repeated_init, "repeat.py")[1], [])
        bad = "def x(:"
        self.assertEqual(transform(bad, "bad.py"), (bad, []))


if __name__ == "__main__":
    unittest.main()
