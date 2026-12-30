import ast
import importlib.util
import gc
import os
import platform
import re
import sys
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from nytro.optimizer import build, inspect_build  # noqa: E402
from nytro.optimizer.producer import check_rewrite, transform  # noqa: E402

SOURCE = """from dataclasses import dataclass
@dataclass
class Record:
    usage: list
    model: str = "m"
    unverified_first: bool = False
    spawned: dict = None
class Bucket:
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


class ResultBox:
    def __init__(self):
        self.incomplete_thread_ids = set()


class CustomList(list):
    pass


class CountingRecord:
    def __init__(self, usage, model="m", unverified_first=False, spawned=None):
        self._usage = usage
        self.model = model
        self.unverified_first = unverified_first
        self.spawned = {} if spawned is None else spawned
        self.reads = 0

    @property
    def usage(self):
        self.reads += 1
        return self._usage


class MutatingModelRecord:
    def __init__(self, usage, unverified_first=False, spawned=None):
        self.usage = usage
        self.unverified_first = unverified_first
        self.spawned = {} if spawned is None else spawned
        self._count = 0

    @property
    def model(self):
        self._count += 1
        if self._count == 1:
            self.usage.append(("extra", {"k": -1}))
        return "m_mut"


class PlainRecord:
    """Structurally similar object that does not carry dataclass metadata."""

    def __init__(self, usage, model="m", unverified_first=False, spawned=None):
        self.usage = usage
        self.model = model
        self.unverified_first = unverified_first
        self.spawned = {} if spawned is None else spawned


class CustomLookupRecord:
    """A user-defined attribute lookup must keep the original Python path."""

    def __init__(self, usage, model="m", unverified_first=False, spawned=None):
        self.usage = usage
        self.model = model
        self.unverified_first = unverified_first
        self.spawned = {} if spawned is None else spawned

    def __getattribute__(self, name):
        return object.__getattribute__(self, name)


def _native_env_ready():
    if platform.system().lower() != "linux" or platform.machine().lower() != "x86_64":
        return False
    for name in ("NYTRO_BIN", "NYTRO_CHECK_BIN", "NYTRO_SMT_SOLVER"):
        val = os.environ.get(name)
        if not val or not os.path.exists(val):
            return False
    return True


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _observe_fn(source):
    for node in ast.parse(source).body:
        if isinstance(node, ast.ClassDef) and node.name == "Bucket":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "observe":
                    return item
    raise AssertionError("Bucket.observe not found")


class TransformAndAuditTests(unittest.TestCase):
    def test_valid_transform_and_metadata(self):
        rewritten, meta = transform(SOURCE, "fixture.py")
        self.assertIsNone(check_rewrite(SOURCE, rewritten, meta))
        self.assertEqual(len(meta), 1)
        self.assertEqual(meta[0]["kind"], "project")
        src_fn, rw_fn = _observe_fn(SOURCE), _observe_fn(rewritten)
        self.assertEqual(len(rw_fn.body), len(src_fn.body))
        for idx in (0, 1, 2, 4):
            self.assertEqual(ast.dump(rw_fn.body[idx]), ast.dump(src_fn.body[idx]))
        src_outer, rw_outer = src_fn.body[3], rw_fn.body[3]
        self.assertEqual(ast.dump(rw_outer.target), ast.dump(src_outer.target))
        self.assertEqual(ast.dump(rw_outer.iter), ast.dump(src_outer.iter))
        self.assertEqual(
            [ast.dump(s) for s in rw_outer.body[:-1]], [ast.dump(s) for s in src_outer.body[:-1]]
        )
        guard = rw_outer.body[-1]
        self.assertIsInstance(guard, ast.If)
        self.assertEqual(len(guard.orelse), 1)
        rebound = guard.orelse[0]
        self.assertIsInstance(rebound, ast.Assign)
        self.assertEqual(rebound.targets[0].id, "rows")
        self.assertIsInstance(rebound.value, ast.Name)
        self.assertEqual(rebound.value.id, "_nytro_project_result")
        self.assertEqual(len(guard.body), 1)
        self.assertEqual(ast.dump(guard.body[0]), ast.dump(src_outer.body[-1]))
        test = guard.test
        self.assertIsInstance(test, ast.Compare)
        self.assertEqual(len(test.ops), 1)
        self.assertIsInstance(test.ops[0], ast.Is)
        self.assertIsInstance(test.comparators[0], ast.Constant)
        self.assertIsNone(test.comparators[0].value)
        self.assertIsInstance(test.left, ast.NamedExpr)
        self.assertEqual(test.left.target.id, "_nytro_project_result")
        call = test.left.value
        self.assertIsInstance(call, ast.Call)
        self.assertIsInstance(call.func, ast.Name)
        self.assertEqual(call.func.id, "_nytro_project")
        self.assertFalse(call.keywords)
        self.assertEqual(len(call.args), 3)
        self.assertIsInstance(call.args[0], ast.Constant)
        self.assertEqual(call.args[0].value, "project")
        self.assertIsInstance(call.args[1], ast.Name)
        self.assertEqual(call.args[1].id, "turn")
        self.assertIsInstance(call.args[2], ast.Tuple)
        self.assertTrue(all(isinstance(e, ast.Name) for e in call.args[2].elts))
        self.assertEqual([e.id for e in call.args[2].elts], ["rows", "thread_id", "fallback", "first"])
        all_calls = [
            n
            for n in ast.walk(ast.parse(rewritten))
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "_nytro_project"
        ]
        self.assertEqual(len(all_calls), 1)

    def test_audit_rejects_altered_first_arg_guard_body(self):
        rewritten, meta = transform(SOURCE, "fixture.py")
        mutations = [
            re.sub(r"(['\"])project\1", "'other'", rewritten, count=1),
            rewritten.replace("is None:", "is not None:", 1),
            rewritten.replace(
                "(rows, thread_id, fallback, first)", "(rows, thread_id, fallback, False)", 1
            ),
            rewritten.replace(
                "rows.append((thread_id, model, counts))", "rows.append((thread_id, model, None))", 1
            ),
            rewritten.replace("rows = _nytro_project_result", "rows = None", 1),
        ]
        for mutated in mutations:
            self.assertNotEqual(mutated, rewritten)
            with self.assertRaises(ValueError):
                check_rewrite(SOURCE, mutated, meta)

    def test_no_optimization_variants(self):
        variants = [
            SOURCE.replace("        return rows\n", "        return rows, model\n", 1),
            SOURCE.replace("        seen = set()\n", "        seen = set()\n        enumerate = list\n", 1),
            SOURCE.replace(
                "rows.append((thread_id, model, counts))",
                "rows.append((thread_id, model, counts, index))",
                1,
            ),
        ]
        for variant in variants:
            self.assertNotEqual(variant, SOURCE)
            rewritten, meta = transform(variant, "fixture.py")
            self.assertEqual(meta, [])
            self.assertNotIn("_nytro_project", rewritten)

    def test_ordinary_shadowed_enumerate_stays_on_baseline_without_spy(self):
        shadowed = SOURCE.replace(
            "        rows = []\n",
            "        rows = []\n        enumerate = lambda usage: ((1, item) for item in usage)\n",
            1,
        )
        rewritten, meta = transform(shadowed, "shadowed_enumerate.py")
        self.assertEqual(shadowed, rewritten)
        self.assertEqual(meta, [])
        self.assertNotIn("_nytro_project", rewritten)
        compile(rewritten, "shadowed_enumerate.py", "exec")

    def test_project_result_name_collision_stays_on_baseline(self):
        collision = "_nytro_project_result = []\n" + SOURCE
        rewritten, meta = transform(collision, "project_result_collision.py")
        self.assertEqual(rewritten, collision)
        self.assertEqual(meta, [])


@unittest.skipUnless(_native_env_ready(), "native toolchain unavailable")
class NativeRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        root = Path(cls._tmp.name)
        src, out = root / "src", root / "out"
        src.mkdir()
        (src / "fixture.py").write_text(SOURCE, encoding="utf-8")
        build(src, out, mode="direct")
        cls.info = inspect_build(out)
        if not cls.info.get("ok"):
            raise AssertionError(f"inspect_build failed: {cls.info}")
        cls._out_str = str(out)
        sys.path.insert(0, cls._out_str)
        cls.base = _load_module("nytro_test_base", src / "fixture.py")
        cls.built = _load_module("nytro_test_built", out / "fixture.py")

    @classmethod
    def tearDownClass(cls):
        for name in ("nytro_test_base", "nytro_test_built"):
            sys.modules.pop(name, None)
        if cls._out_str in sys.path:
            sys.path.remove(cls._out_str)
        cls._tmp.cleanup()

    def _run_built(self, turns):
        bucket = self.built.Bucket()
        bucket._turns = turns
        res, calls = ResultBox(), []
        orig = self.built._nytro_project

        def spy(*args):
            out = orig(*args)
            calls.append(out is not None)
            return out

        self.built._nytro_project = spy
        try:
            rows = bucket.observe(res)
        finally:
            self.built._nytro_project = orig
        return rows, res, calls

    def _run_base(self, turns):
        bucket = self.base.Bucket()
        bucket._turns = turns
        res = ResultBox()
        return bucket.observe(res), res

    def test_hit_4096_rows_and_identity(self):
        self.assertTrue(self.info["ok"])
        usage = [(None, (i, 1, 2)) for i in range(4096)]
        tid, model = "t_hit", "m_hit"
        base_rows, _ = self._run_base({(tid, 0): self.base.Record(usage=usage, model=model, spawned={})})
        turns = {(tid, 0): self.built.Record(usage=usage, model=model, spawned={})}
        gc_before = gc.isenabled()
        rows1, _, calls1 = self._run_built(turns)
        self.assertEqual(gc.isenabled(), gc_before)
        self.assertEqual(calls1, [True])
        self.assertIs(type(rows1), list)
        self.assertEqual(rows1, base_rows)
        self.assertIsNot(rows1, base_rows)
        for (_, counts_in), row in zip(usage, rows1):
            self.assertIs(type(row), tuple)
            self.assertIs(row[0], tid)
            self.assertIs(row[1], model)
            self.assertIs(row[2], counts_in)
        rows2, _, calls2 = self._run_built(turns)
        self.assertEqual(calls2, [True])
        self.assertIsNot(rows2, rows1)
        self.assertIsNot(rows2[0], rows1[0])

    def test_fallbacks_and_baseline_equality(self):
        cases = [
            lambda m: m.Record(usage=CustomList([(None, (1, 2, 3)), ("ov", (4, 5, 6))]), spawned={}),
            lambda m: m.Record(
                usage=[(None, (1, 2, 3)), ("ov", (4, 5, 6))], unverified_first=True, spawned={}
            ),
            lambda m: MutatingModelRecord([(None, (1, 2, 3))]),
        ]
        for make_rec in cases:
            base_rows, base_res = self._run_base({("t1", 0): make_rec(self.base)})
            rows, res, calls = self._run_built({("t1", 0): make_rec(self.built)})
            self.assertEqual(calls, [False])
            self.assertEqual(rows, base_rows)
            self.assertEqual(res.incomplete_thread_ids, base_res.incomplete_thread_ids)
        b_cnt = CountingRecord([(None, (1, 2, 3)), (None, (4, 5, 6))])
        n_cnt = CountingRecord([(None, (1, 2, 3)), (None, (4, 5, 6))])
        base_rows, _ = self._run_base({("t1", 0): b_cnt})
        rows, _, calls = self._run_built({("t1", 0): n_cnt})
        self.assertEqual(calls, [False])
        self.assertEqual(rows, base_rows)
        self.assertEqual((b_cnt.reads, n_cnt.reads), (1, 1))

        def fake_enum(seq):
            return [(0, ("patched", (7, 8, 9)))]

        self.base.enumerate = fake_enum
        self.built.enumerate = fake_enum
        try:
            base_rows, _ = self._run_base(
                {("t1", 0): self.base.Record(usage=[(None, (1, 2, 3))], spawned={})}
            )
            bucket = self.built.Bucket()
            bucket._turns = {("t1", 0): self.built.Record(usage=[(None, (1, 2, 3))], spawned={})}
            rows = bucket.observe(ResultBox())
        finally:
            del self.base.enumerate
            del self.built.enumerate
        self.assertEqual(rows, base_rows)
        bad = [(None, (1, 2, 3)), ("bad",)]
        with self.assertRaises(ValueError):
            self._run_base({("t1", 0): self.base.Record(usage=bad, spawned={})})
        calls, orig = [], self.built._nytro_project

        def spy(*args):
            out = orig(*args)
            calls.append(out is not None)
            return out

        self.built._nytro_project = spy
        try:
            with self.assertRaises(ValueError):
                b = self.built.Bucket()
                b._turns = {("t1", 0): self.built.Record(usage=bad, spawned={})}
                b.observe(ResultBox())
        finally:
            self.built._nytro_project = orig
        self.assertEqual(calls, [False])


@unittest.skipUnless(_native_env_ready(), "native toolchain unavailable")
class NativeProjectionCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="nytro-projection-shapes-")
        root = Path(cls._tmp.name)
        src, out = root / "src", root / "out"
        src.mkdir()
        (src / "fixture.py").write_text(SOURCE, encoding="utf-8")
        built = build(src, out, mode="direct")
        cls.info = inspect_build(out)
        if not cls.info.get("ok") or cls.info["manifest_digest"] != built["manifest_digest"]:
            raise AssertionError(f"projection build did not pass proof inspection: {cls.info}")
        cls.base = _load_module("nytro_projection_shape_base", src / "fixture.py")
        cls.built = _load_module("nytro_projection_shape_built", out / "fixture.py")

    @classmethod
    def tearDownClass(cls):
        for name in ("nytro_projection_shape_base", "nytro_projection_shape_built"):
            sys.modules.pop(name, None)
        cls._tmp.cleanup()

    def _base_observe(self, turns):
        bucket = self.base.Bucket()
        bucket._turns = turns
        result = ResultBox()
        return bucket.observe(result), result

    def _built_observe(self, turns, spy=True):
        bucket = self.built.Bucket()
        bucket._turns = turns
        result = ResultBox()
        calls = []
        if not spy:
            return bucket.observe(result), result, calls
        original = self.built._nytro_project

        def observe_projection(*args):
            rows = args[2][0]
            before = len(rows)
            projected = original(*args)
            projected_len = len(projected) if type(projected) is list else None
            calls.append((projected is not None, before, len(rows), projected_len))
            return projected

        self.built._nytro_project = observe_projection
        try:
            rows = bucket.observe(result)
        finally:
            self.built._nytro_project = original
        return rows, result, calls

    def test_non_dataclass_subclass_descriptors_and_custom_lookup_decline(self):
        @dataclass
        class DescriptorSubclass(self.built.Record):
            marker: int = 0

            @property
            def model(self):
                return object.__getattribute__(self, "_project_model")

            def __init__(self, usage, model="m", unverified_first=False, spawned=None):
                self.usage = usage
                self._project_model = model
                self.unverified_first = unverified_first
                self.spawned = {} if spawned is None else spawned
                self.marker = 0

        shapes = (
            ("plain", PlainRecord),
            ("descriptor", DescriptorSubclass),
            ("custom_lookup", CustomLookupRecord),
        )
        for thread_id, record_type in shapes:
            usage = [(None, (1, 2, 3)), ("override", (4, 5, 6))]
            baseline_turns = {(thread_id, 0): self.base.Record(usage=usage, model="m", spawned={})}
            built_turns = {(thread_id, 0): record_type(usage=usage, model="m", spawned={})}
            baseline_rows, baseline_result = self._base_observe(baseline_turns)
            built_rows, built_result, calls = self._built_observe(built_turns)
            self.assertEqual(calls, [(False, 0, 0, None)])
            self.assertEqual(built_rows, baseline_rows)
            self.assertEqual(built_result.incomplete_thread_ids, baseline_result.incomplete_thread_ids)

    def test_nested_fallbacks_override_multiple_turns_and_missing_first(self):
        base_turns = {
            ("root", 0): self.base.Record(
                usage=[(None, (1, 2, 3))], model="root-model", spawned={"child": "child-fallback"}
            ),
            ("child", 0): self.base.Record(
                usage=[(None, (4, 5, 6)), ("explicit-override", (7, 8, 9))],
                model=None,
                spawned={"grandchild": "grandchild-fallback"},
            ),
            ("grandchild", 0): self.base.Record(usage=[(None, (10, 11, 12))], model="", spawned={}),
            ("missing-first", 0): self.base.Record(
                usage=[(None, (13, 14, 15))], model="skipped-model", unverified_first=True, spawned={}
            ),
        }
        built_turns = {
            ("root", 0): self.built.Record(
                usage=[(None, (1, 2, 3))], model="root-model", spawned={"child": "child-fallback"}
            ),
            ("child", 0): self.built.Record(
                usage=[(None, (4, 5, 6)), ("explicit-override", (7, 8, 9))],
                model=None,
                spawned={"grandchild": "grandchild-fallback"},
            ),
            ("grandchild", 0): self.built.Record(usage=[(None, (10, 11, 12))], model="", spawned={}),
            ("missing-first", 0): self.built.Record(
                usage=[(None, (13, 14, 15))], model="skipped-model", unverified_first=True, spawned={}
            ),
        }
        expected_rows, expected_result = self._base_observe(base_turns)
        actual_rows, actual_result, calls = self._built_observe(built_turns)
        self.assertEqual(actual_rows, expected_rows)
        self.assertEqual(actual_result.incomplete_thread_ids, expected_result.incomplete_thread_ids)
        self.assertEqual(
            [row[1] for row in actual_rows],
            ["root-model", "child-fallback", "explicit-override", "grandchild-fallback"],
        )
        self.assertEqual(
            calls,
            [(True, 0, 0, 1), (True, 1, 3, 3), (True, 3, 4, 4), (False, 4, 4, None)],
        )

    def test_late_invalid_counts_decline_without_partial_append(self):
        prefix = [(None, (i, 1, 2)) for i in range(300)]
        invalid_counts = (901, 902)
        usage = prefix + [(None, invalid_counts)] + [(None, (i, 3, 4)) for i in range(10)]
        base_turns = {
            ("first", 0): self.base.Record(usage=[(None, (1, 2, 3)), (None, (4, 5, 6))], spawned={}),
            ("late-invalid", 0): self.base.Record(usage=usage, spawned={}),
        }
        built_turns = {
            ("first", 0): self.built.Record(usage=[(None, (1, 2, 3)), (None, (4, 5, 6))], spawned={}),
            ("late-invalid", 0): self.built.Record(usage=usage, spawned={}),
        }
        expected_rows, expected_result = self._base_observe(base_turns)
        actual_rows, actual_result, calls = self._built_observe(built_turns)
        self.assertEqual(actual_rows, expected_rows)
        self.assertEqual(actual_result.incomplete_thread_ids, expected_result.incomplete_thread_ids)
        self.assertEqual(calls[0], (True, 0, 0, 2))
        self.assertEqual(calls[1], (False, 2, 2, None))


if __name__ == "__main__":
    unittest.main()
