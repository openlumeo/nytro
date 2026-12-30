"""Differential tests for scanner miss paths and conservative rejections."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

SCANNER_PATH = Path(__file__).resolve().parents[1] / "python" / "nytro" / "optimizer" / "scanner.py"
_spec = importlib.util.spec_from_file_location("nytro_optimizer_scanner_fallback_cases", SCANNER_PATH)
_scanner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_scanner)
transform = _scanner.transform


def evaluate(source, *, rewritten, call_args=(), traced=False, helper=lambda *args: None):
    code = transform(source, "fallback_case.py")[0] if rewritten else source
    events = []
    namespace = {
        "__nytro_try_loop": helper,
        "events": events,
    }
    exec(compile(code, "fallback_case.py", "exec"), namespace)
    trace_lines = []

    def trace(frame, event, arg):
        if frame.f_code.co_name == "run" and event == "line":
            trace_lines.append(frame.f_lineno)
        return trace

    try:
        if traced:
            sys.settrace(trace)
        value = namespace["run"](*(call_args(namespace) if callable(call_args) else call_args))
        return ("return", value, events, trace_lines)
    except BaseException as exc:
        return ("raise", type(exc), str(exc), events, trace_lines)
    finally:
        if traced:
            sys.settrace(None)


class FallbackCases(unittest.TestCase):
    def assert_fallback_equal(self, source):
        self.assertEqual(evaluate(source, rewritten=False), evaluate(source, rewritten=True))

    def test_sum_values_and_single_pass_generator(self):
        source = """def run(rows):
    total = 0
    for x in rows:
        total += x
    return total
"""
        self.assertTrue(transform(source, "sum.py")[1])

        def args(ns):
            def generated():
                for value in (1, True, -5, 10**80):
                    ns["events"].append(("yield", value))
                    yield value

            return (generated(),)

        self.assertEqual(
            evaluate(source, rewritten=False, call_args=args),
            evaluate(source, rewritten=True, call_args=args),
        )

    def test_count_and_weighted_custom_operators(self):
        count = """def run(rows, threshold):
    total = 0
    for x in rows:
        if x > threshold:
            total += 1
    return total
"""
        args = ([True, -1, 3, 10**100], 2)
        self.assertTrue(transform(count, "count.py")[1])
        self.assertEqual(
            evaluate(count, rewritten=False, call_args=args),
            evaluate(count, rewritten=True, call_args=args),
        )
        weighted = """class Number:
    def __init__(self, n): self.n = n
    def __mul__(self, other):
        events.append(("mul", self.n, other.n))
        return Number(self.n * other.n)
    def __radd__(self, other):
        events.append(("radd", other, self.n))
        return Number(other + self.n)
def run(rows):
    total = 0
    for x, y in rows:
        total += x * y
    return total.n
"""
        self.assertTrue(transform(weighted, "weighted.py")[1])

        def args(ns):
            return ([(ns["Number"](2), ns["Number"](3)), (ns["Number"](-1), ns["Number"](5))],)

        self.assertEqual(
            evaluate(weighted, rewritten=False, call_args=args),
            evaluate(weighted, rewritten=True, call_args=args),
        )

    def test_weighted_partial_resume_uses_unconsumed_iterator(self):
        source = "def run(rows):\n    total = 0\n    for x, y in rows:\n        total += x * y\n    return total\n"

        def partial(kind, rows, arg):
            self.assertEqual((kind, arg), ("weighted", None))
            remainder = iter(rows)
            prefix = 0
            for _ in range(2):
                x, y = next(remainder)
                prefix += x * y
            return prefix, remainder

        def args():
            return ([(2, 3), (4, 5), (7, 11), (13, 17)],)

        self.assertEqual(
            evaluate(source, rewritten=False, call_args=args),
            evaluate(source, rewritten=True, call_args=args, helper=partial),
        )

    def test_valid_early_return_invalid_tail_and_custom_comparison(self):
        source = """def run(values, limit):
    for x in values:
        if not 0 <= x <= limit:
            return False
    return True
"""
        args = ([1, 2, 99, 0], 10)
        self.assertTrue(transform(source, "valid.py")[1])
        self.assertEqual(
            evaluate(source, rewritten=False, call_args=args),
            evaluate(source, rewritten=True, call_args=args),
        )
        invalid_tail = ([1, 2, 3, -1], 10)
        self.assertEqual(
            evaluate(source, rewritten=False, call_args=invalid_tail),
            evaluate(source, rewritten=True, call_args=invalid_tail),
        )
        custom = """class Number:
    def __init__(self, n): self.n = n
    def __ge__(self, other):
        events.append(("ge", self.n, other))
        return self.n >= other
    def __le__(self, other):
        events.append(("le", self.n, other))
        return self.n <= other
def run(values, limit):
    for x in values:
        if not 0 <= x <= limit:
            return False
    return True
"""

        # The shape intentionally uses a custom comparison implementation;
        # helper miss must leave Python's operator dispatch in control.
        def args(ns):
            return ([ns["Number"](1), ns["Number"](-1)], 4)

        self.assertTrue(transform(custom, "custom.py")[1])
        self.assertEqual(
            evaluate(custom, rewritten=False, call_args=args),
            evaluate(custom, rewritten=True, call_args=args),
        )

    def test_live_variable_tracing_and_class_scope(self):
        live = """def run():
    total = 0
    for x in [2, 4]:
        total += x
    return total, x
"""
        self.assertEqual(transform(live, "live.py")[1], [])
        self.assert_fallback_equal(live)
        class_source = """class C:
    total = 0
    for x in (1, 2):
        total += x
"""
        self.assertEqual(transform(class_source, "class.py")[1], [])
        self.assert_fallback_equal(class_source)
        tracing = """def run(rows):
    total = 0
    for x in rows:
        total += x
    return total
"""
        self.assertTrue(transform(tracing, "tracing.py")[1])
        original_trace = evaluate(tracing, rewritten=False, call_args=([1, 2],), traced=True)
        transformed_trace = evaluate(tracing, rewritten=True, call_args=([1, 2],), traced=True)
        self.assertEqual(original_trace[1], transformed_trace[1])
        # Python tracing can observe the dispatch lines and changed line map;
        # record this limitation explicitly rather than claiming trace parity.
        self.assertNotEqual(original_trace[3], transformed_trace[3])


if __name__ == "__main__":
    unittest.main()
