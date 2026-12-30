#!/usr/bin/env python3
"""Behavioral safety checks for the opt-in host text-guard compiler."""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from nytro.text_guards import compile_guards  # noqa: E402


SOURCE = '''\
def inspect_text(config, text, begin, end):
    if begin < 0 or end > len(text) or "x" in text:
        return None
    if begin != end:
        get_op = getattr(getattr(config, "Feature", None), "transform", None)
        values = None
        get_other = getattr(getattr(config, "Optional", None), "map", None)
        if get_op is not None:
            values = get_op(text[begin:end])
        if values:
            return values
        if get_other is not None:
            values = get_other(values)
        if values:
            return values
    elif any(ord(ch) > 65535 for ch in text):
        return None
    return "ok"
'''


POSITIVE_SOURCE = '''\
def inspect_text(text, config, start, end):
    left = start
    right = end
    if left < 0 or right > len(text) or "A" in text:
        return None
    if left != right:
        optional = getattr(getattr(config, "Plugin", None), "call", None)
        values = None
        if optional is not None:
            values = optional()
        if values:
            return values
        elif any(ord(c) > 65535 for c in text):
            return None
    return "ok"
'''


PINNED_ALIAS_SOURCE = '''\
def pinned(text, start, end):
    left = start
    right = end
    if left < 0 or right > len(text) or "A" in text:
        return None
    if left != right:
        get_text_selections = getattr(
            getattr(Atspi, "Document", None), "get_text_selections", None
        )
        selections = None
        if get_text_selections is not None:
            selections = get_text_selections(text)
        if selections:
            return selections
        elif any(ord(c) > 65535 for c in text):
            return None
    return "ok"
'''


ADJACENT_SOURCE = '''\
def adjacent(text):
    if "x" in text:
        return None
    if any(ord(ch) > 65535 for ch in text):
        return None
    return "ok"
'''


EFFECTFUL_REJECT_SOURCE = '''\
def guarded(text, events, callback):
    if "x" in text:
        return None
    callback("before-later-reject")
    if any(ord(ch) > 65535 for ch in text):
        return None
    return "ok"
'''


MISMATCHED_RETURN_SOURCE = '''\
def branches(text, enabled, callback):
    if "x" in text:
        return None
    if enabled:
        callback("branch")
        return "enabled"
    if any(ord(ch) > 65535 for ch in text):
        return "unicode"
    return "ok"
'''


SHADOWED_ANY_SOURCE = '''\
def shadowed(text, any):
    if "x" in text:
        return None
    if any(ord(ch) > 65535 for ch in text):
        return None
    return "ok"
'''


UNBOUND_SOURCE = '''\
def lazy_names(text, enabled):
    if "x" in text:
        return None
    if enabled and missing_name(text):
        return "found"
    if any(ord(ch) > 65535 for ch in text):
        return None
    return "ok"
'''


def _load(source: str, optimized: bool, namespace: dict[str, Any] | None = None):
    scope = {} if namespace is None else namespace
    code = compile_guards(source, "<text-guard-test>") if optimized else compile(
        source, "<text-guard-test>", "exec"
    )
    exec(code, scope)
    return scope


def _code(source: str, optimized: bool):
    return compile_guards(source, "<text-guard-test>") if optimized else compile(
        source, "<text-guard-test>", "exec"
    )


def _assert_rewritten(test: unittest.TestCase, source: str, function_name: str):
    code = _code(source, True)
    test.assertIn("nytro.text_guards", code.co_names)
    function_codes = [value for value in code.co_consts if hasattr(value, "co_names")]
    function = next(value for value in function_codes if value.co_name == function_name)
    test.assertIn("_can_reject", function.co_names)
    return code


class TextGuardsSafetyTests(unittest.TestCase):
    def test_direct_and_nested_supported_shapes_are_non_noop(self) -> None:
        for source in (ADJACENT_SOURCE, POSITIVE_SOURCE):
            with self.subTest(shape="nested" if source is POSITIVE_SOURCE else "direct"):
                name = "inspect_text" if source is POSITIVE_SOURCE else "adjacent"
                _assert_rewritten(self, source, name)

    def test_target_shape_is_optimized_and_dynamic_plugin_is_reloaded(self) -> None:
        optimized_code = _assert_rewritten(self, POSITIVE_SOURCE, "inspect_text")

        config = SimpleNamespace()
        scope: dict[str, Any] = {"config": config}
        exec(optimized_code, scope)
        inspect_text = scope["inspect_text"]
        self.assertIsNone(inspect_text("\U0001f642abc", config, 0, 1))
        config.Plugin = SimpleNamespace(call=lambda: "new-value")
        self.assertEqual(inspect_text("\U0001f642abc", config, 0, 1), "new-value")
        del config.Plugin
        self.assertIsNone(inspect_text("\U0001f642abc", config, 0, 1))

    def test_generator_capture_before_guard_stays_bound_after_rejection(self) -> None:
        source = POSITIVE_SOURCE.replace(
            "    left = start\n",
            "    store.append((values for _ in (1,)))\n    left = start\n",
        )
        code = _code(source, True)
        function = next(value for value in code.co_consts
                        if hasattr(value, "co_names") and value.co_name == "inspect_text")
        self.assertNotIn("_can_reject", function.co_names)

        reference_store: list[object] = []
        reference = _load(source, False, {"store": reference_store})["inspect_text"]
        reference_result = reference("\U0001f642text", SimpleNamespace(), 0, 1)
        reference_value = next(reference_store[0])

        optimized_store: list[object] = []
        optimized = _load(source, True, {"store": optimized_store})["inspect_text"]
        optimized_result = optimized("\U0001f642text", SimpleNamespace(), 0, 1)
        optimized_value = next(optimized_store[0])

        self.assertIsNone(reference_result)
        self.assertIsNone(reference_value)
        self.assertEqual((optimized_result, optimized_value), (reference_result, reference_value))

    def test_exact_pinned_optional_alias_shape_is_rewritten(self) -> None:
        optimized_code = _assert_rewritten(self, PINNED_ALIAS_SOURCE, "pinned")
        scope: dict[str, Any] = {"Atspi": SimpleNamespace()}
        exec(optimized_code, scope)
        pinned = scope["pinned"]
        self.assertIsNone(pinned("\U0001f642text", 0, 1))
        calls: list[str] = []
        scope["Atspi"] = SimpleNamespace(
            Document=SimpleNamespace(
                get_text_selections=lambda text: calls.append(text) or ["selection"]
            )
        )
        self.assertEqual(pinned("\U0001f642text", 0, 1), ["selection"])
        self.assertEqual(calls, ["\U0001f642text"])

    def test_global_namespace_replacement_is_seen_on_each_call(self) -> None:
        scope: dict[str, Any] = {"Atspi": SimpleNamespace()}
        exec(_assert_rewritten(self, PINNED_ALIAS_SOURCE, "pinned"), scope)
        pinned = scope["pinned"]
        text = "\U0001f642text"
        self.assertIsNone(pinned(text, 0, 1))
        scope["Atspi"] = SimpleNamespace(
            Document=SimpleNamespace(get_text_selections=lambda _text: ["live"])
        )
        self.assertEqual(pinned(text, 0, 1), ["live"])
        scope["Atspi"] = SimpleNamespace()
        self.assertIsNone(pinned(text, 0, 1))

    def test_builtin_overrides_installed_after_compile_keep_source_behavior(self) -> None:
        code = _assert_rewritten(self, POSITIVE_SOURCE, "inspect_text")
        events: list[str] = []

        def dynamic_getattr(obj, name, default=None):
            events.append("getattr:" + name)
            return getattr(obj, name, default)

        def dynamic_any(values):
            events.append("any")
            return False

        def dynamic_ord(value):
            events.append("ord")
            return 0x10000

        config = SimpleNamespace()
        scope: dict[str, Any] = {
            "any": dynamic_any,
            "ord": dynamic_ord,
            "getattr": dynamic_getattr,
            "config": config,
        }
        exec(code, scope)
        result = scope["inspect_text"]("\U0001f642text", config, 0, 1)
        self.assertEqual(result, "ok")
        self.assertEqual(events, ["getattr:Plugin", "getattr:call", "any"])

    def test_annotated_unbound_local_keeps_marker_before_error(self) -> None:
        source = '''\
def annotated(text, config, start, end):
    left: int
    right = end
    if "A" in text:
        return None
    if left != right:
        optional = getattr(getattr(config, "Plugin", None), "call", None)
        values = None
        if optional is not None:
            values = optional()
            if values:
                return values
        elif any(ord(c) > 65535 for c in text):
            return None
    return "ok"
'''
        reference = _load(source, False)["annotated"]
        optimized = _load(source, True)["annotated"]
        self.assertIsNone(reference("A", None, 0, 1))
        self.assertEqual(reference("A", None, 0, 1), optimized("A", None, 0, 1))
        with self.assertRaises(UnboundLocalError):
            reference("plain", None, 0, 1)
        with self.assertRaises(UnboundLocalError):
            optimized("plain", None, 0, 1)

    def test_exception_bound_namespace_keeps_marker_before_error(self) -> None:
        source = '''\
def exception_bound(text, config, start, end):
    left = start
    right = end
    try:
        raise ValueError("bind then clear")
    except ValueError as config:
        pass
    if "A" in text:
        return None
    if left != right:
        optional = getattr(getattr(config, "Plugin", None), "call", None)
        values = None
        if optional is not None:
            values = optional()
            if values:
                return values
        elif any(ord(c) > 65535 for c in text):
            return None
    return "ok"
'''
        reference = _load(source, False)["exception_bound"]
        optimized = _load(source, True)["exception_bound"]
        self.assertIsNone(reference("A", SimpleNamespace(), 0, 1))
        self.assertEqual(reference("A", SimpleNamespace(), 0, 1),
                         optimized("A", SimpleNamespace(), 0, 1))
        with self.assertRaises(UnboundLocalError):
            reference("plain", SimpleNamespace(), 0, 1)
        with self.assertRaises(UnboundLocalError):
            optimized("plain", SimpleNamespace(), 0, 1)

    def test_alternate_threshold_preserves_exact_boundary(self) -> None:
        source = PINNED_ALIAS_SOURCE.replace("> 65535", "> 65534")
        _assert_rewritten(self, source, "pinned")
        scope = {"Atspi": SimpleNamespace()}
        reference = _load(source, False, scope)["pinned"]
        optimized_scope = {"Atspi": SimpleNamespace()}
        compiled = _load(source, True, optimized_scope)["pinned"]
        for text, expected in (("\ufffe", "ok"), ("\uffff", None)):
            with self.subTest(text=repr(text)):
                self.assertEqual(reference(text, 0, 1), expected)
                self.assertEqual(compiled(text, 0, 1), expected)

    def test_intrinsic_none_and_failure_fall_back_to_original(self) -> None:
        import nytro.text_guards as guards

        config = SimpleNamespace()
        scope: dict[str, Any] = {"config": config}
        exec(_assert_rewritten(self, POSITIVE_SOURCE, "inspect_text"), scope)
        inspect_text = scope["inspect_text"]

        def raising(_text):
            raise RuntimeError("intrinsic unavailable")

        with patch.object(guards, "_PYPY_UTF8CONTENT", None):
            self.assertIsNone(inspect_text("\U0001f642text", config, 0, 1))
            self.assertEqual(inspect_text("\uffff", config, 0, 1), "ok")
        with patch.object(guards, "_PYPY_UTF8CONTENT", raising):
            self.assertIsNone(inspect_text("\U0001f642text", config, 0, 1))
            self.assertEqual(inspect_text("\uffff", config, 0, 1), "ok")

    def test_nested_plugin_descriptor_respects_marker_short_circuit(self) -> None:
        inspect_text = _load(POSITIVE_SOURCE, True)["inspect_text"]

        class Plugin:
            @property
            def call(self):
                events.append("call descriptor")
                return lambda: "plugin-value"

        class Config:
            @property
            def Plugin(self):
                events.append("Plugin descriptor")
                return Plugin()

        events: list[str] = []
        self.assertIsNone(inspect_text("A marker", Config(), 0, 1))
        self.assertEqual(events, [])
        self.assertEqual(inspect_text("\U0001f642plain", Config(), 0, 1), "plugin-value")
        self.assertEqual(events, ["Plugin descriptor", "call descriptor"])

    def test_class_attributes_and_callback_registration_stay_dynamic(self) -> None:
        inspect_text = _load(POSITIVE_SOURCE, True)["inspect_text"]
        events: list[str] = []

        class Plugin:
            call = None

        class Config:
            pass

        Config.Plugin = Plugin

        config = Config()
        text = "\U0001f642plain"
        self.assertIsNone(inspect_text(text, config, 0, 1))
        Config.Plugin.call = lambda: events.append("registered") or "class-value"
        self.assertEqual(inspect_text(text, config, 0, 1), "class-value")
        self.assertEqual(events, ["registered"])

    def test_parameter_namespace_wins_over_same_named_global(self) -> None:
        global_namespace = SimpleNamespace()
        local_namespace = SimpleNamespace(Plugin=SimpleNamespace(call=lambda: "local-value"))
        scope: dict[str, Any] = {"config": global_namespace}
        exec(_code(POSITIVE_SOURCE, True), scope)
        inspect_text = scope["inspect_text"]
        self.assertEqual(inspect_text("\U0001f642text", local_namespace, 0, 1), "local-value")
        self.assertIsNone(inspect_text("\U0001f642text", None, 0, 1))

    def test_non_string_namespace_key_does_not_trigger_key_equality(self) -> None:
        events: list[str] = []

        class SideEffectKey:
            def __hash__(self):
                return hash("Plugin")

            def __eq__(self, _other):
                events.append("non-string key compared")
                return True

        config = SimpleNamespace()
        vars(config)[SideEffectKey()] = "unrelated"
        events.clear()
        reference = _load(POSITIVE_SOURCE, False, {"config": config})["inspect_text"]
        reference_result = reference("\U0001f642text", config, 0, 1)
        reference_events = events[:]
        events.clear()
        optimized = _load(POSITIVE_SOURCE, True, {"config": config})["inspect_text"]
        optimized_result = optimized("\U0001f642text", config, 0, 1)
        self.assertEqual(optimized_result, reference_result)
        self.assertEqual(events, reference_events)

    def test_deleted_locals_do_not_move_unbound_error_ahead_of_marker(self) -> None:
        source = '''\
def deleted(text, config, start, end):
    left = start
    right = end
    del left
    if "A" in text:
        return None
    if left != right:
        optional = getattr(getattr(config, "Plugin", None), "call", None)
        values = None
        if optional is not None:
            values = optional()
            if values:
                return values
        elif any(ord(c) > 65535 for c in text):
            return None
    return "ok"
'''
        reference = _load(source, False)["deleted"]
        optimized = _load(source, True)["deleted"]
        # The marker's early return must happen before the later unbound local.
        self.assertIsNone(reference("A", None, 0, 1))
        self.assertEqual(reference("A", None, 0, 1), optimized("A", None, 0, 1))
        with self.assertRaises(UnboundLocalError):
            reference("plain", None, 0, 1)
        with self.assertRaises(UnboundLocalError):
            optimized("plain", None, 0, 1)

    def test_helper_import_alias_does_not_capture_user_variable(self) -> None:
        source = POSITIVE_SOURCE.replace(
            "def inspect_text(text, config, start, end):",
            "def inspect_text(text, config, start, end, _nytro_text_guards):",
        )
        optimized_code = _assert_rewritten(self, source, "inspect_text")
        config = SimpleNamespace(Plugin=SimpleNamespace(call=lambda: "registered"))
        scope: dict[str, Any] = {}
        exec(optimized_code, scope)
        token = object()
        self.assertEqual(scope["inspect_text"]("\U0001f642", config, 0, 1, token), "registered")


    def test_globals_changed_after_compile_keep_builtin_lookup_semantics(self) -> None:
        code = _code(ADJACENT_SOURCE, True)
        events: list[str] = []

        def custom_ord(value):
            events.append("ord")
            return 0x10000

        def custom_any(values):
            events.append("any")
            return next(iter(values), False)

        scope: dict[str, Any] = {"any": custom_any, "ord": custom_ord}
        exec(code, scope)
        self.assertIsNone(scope["adjacent"]("\U0001f642plain"))
        self.assertEqual(events, ["any", "ord"])

    def test_supplementary_threshold_and_surrogate_pair(self) -> None:
        config = SimpleNamespace()
        scope: dict[str, Any] = {"config": config}
        exec(_code(POSITIVE_SOURCE, True), scope)
        inspect_text = scope["inspect_text"]
        for text, expected in (("\uffff", "ok"), ("\U00010000", None),
                               ("\ud83d\ude00", "ok")):
            with self.subTest(text=repr(text)):
                self.assertEqual(inspect_text(text, config, 0, 1), expected)
        self.assertEqual(inspect_text("\U00010000", config, 0, 0), "ok")

    def test_random_mixed_unicode_matches_reference(self) -> None:
        reference = _load(SOURCE, False)["inspect_text"]
        optimized = _load(SOURCE, True)["inspect_text"]
        rng = random.Random(0x7E57)
        alphabet = "abxΩ中\u0301\uffff\ud800\udfff\U0001f642\U0010ffff"
        for case in range(240):
            text = "".join(rng.choices(alphabet, k=rng.randrange(0, 160)))
            begin = rng.randrange(0, len(text) + 1)
            end = rng.randrange(begin, len(text) + 1)
            with self.subTest(case=case, size=len(text), begin=begin, end=end):
                self.assertEqual(reference(None, text, begin, end),
                                 optimized(None, text, begin, end))

    def test_dynamic_feature_descriptors_and_callback_mutation_order(self) -> None:
        def run(optimized: bool):
            events: list[str] = []

            class Feature:
                @property
                def transform(self):
                    events.append("transform lookup")

                    def transform_value(value):
                        events.append("transform callback")
                        config.mode = "changed"
                        return None

                    return transform_value

            class OptionalFeature:
                @property
                def map(self):
                    events.append("map lookup")

                    def map_value(value):
                        events.append("map callback")
                        return "mapped" if value is None else value

                    return map_value

            class Config:
                mode = "initial"

                @property
                def Feature(self):
                    events.append("Feature lookup:" + self.mode)
                    return Feature()

                @property
                def Optional(self):
                    events.append("Optional lookup:" + self.mode)
                    return OptionalFeature()

            config = Config()
            fn = _load(SOURCE, optimized)["inspect_text"]
            result = fn(config, "abc", 0, 1)
            return result, events

        self.assertEqual(run(False), run(True))

    def test_str_subclass_contains_iteration_and_exception_order(self) -> None:
        def run(optimized: bool, text_type: type[str]):
            events: list[str] = []

            class ObservableText(text_type):
                def __contains__(self, item: object) -> bool:
                    events.append("contains")
                    return False

                def __iter__(self):
                    events.append("iterate")
                    yield "a"
                    yield "\U0001f642"

            fn = _load(ADJACENT_SOURCE, optimized)["adjacent"]
            value = fn(ObservableText("ordinary"))
            return value, events

        self.assertEqual(run(False, str), run(True, str))

        class ContainsFailure(str):
            def __contains__(self, item: object) -> bool:
                raise LookupError("contains first")

            def __iter__(self):
                raise AssertionError("must not iterate after contains failure")

        for optimized in (False, True):
            fn = _load(ADJACENT_SOURCE, optimized)["adjacent"]
            with self.subTest(optimized=optimized):
                with self.assertRaisesRegex(LookupError, "contains first"):
                    fn(ContainsFailure("ordinary"))

    def test_custom_comparison_methods_keep_order(self) -> None:
        def run(optimized: bool):
            events: list[str] = []

            class Bound:
                def __init__(self, label: str, value: int):
                    self.label, self.value = label, value

                def __lt__(self, other):
                    events.append(self.label + " <")
                    return self.value < getattr(other, "value", other)

                def __gt__(self, other):
                    events.append(self.label + " >")
                    return self.value > getattr(other, "value", other)

                def __ne__(self, other):
                    events.append(self.label + " !=")
                    return self.value != getattr(other, "value", other)

            fn = _load(SOURCE, optimized)["inspect_text"]
            result = fn(None, "plain", Bound("begin", 1), Bound("end", 1))
            return result, events

        self.assertEqual(run(False), run(True))

    def test_shadowed_builtin_is_not_assumed(self) -> None:
        def custom_any(values):
            return False

        reference = _load(SHADOWED_ANY_SOURCE, False)["shadowed"]
        optimized_code = _code(SHADOWED_ANY_SOURCE, True)
        self.assertNotIn("nytro.text_guards", optimized_code.co_names)
        function_code = next(value for value in optimized_code.co_consts
                             if getattr(value, "co_name", None) == "shadowed")
        self.assertNotIn("_can_reject", function_code.co_names)
        optimized = _load(SHADOWED_ANY_SOURCE, True)["shadowed"]
        for fn in (reference, optimized):
            self.assertEqual(fn("\U0001f642", custom_any), "ok")

    def test_unbound_name_remains_lazy(self) -> None:
        for optimized in (False, True):
            fn = _load(UNBOUND_SOURCE, optimized)["lazy_names"]
            self.assertIsNone(fn("x", True))
            self.assertEqual(fn("plain", False), "ok")
            with self.assertRaises(NameError):
                fn("plain", True)

    def test_effectful_callback_before_later_reject_is_not_reordered(self) -> None:
        def run(optimized: bool):
            events: list[str] = []
            fn = _load(EFFECTFUL_REJECT_SOURCE, optimized)["guarded"]
            result = fn("\U0001f642", events, events.append)
            return result, events

        self.assertEqual(run(False), run(True))
        self.assertEqual(run(True), (None, ["before-later-reject"]))

    def test_mismatched_branch_returns_remain_unchanged(self) -> None:
        def run(optimized: bool, enabled: bool):
            events: list[str] = []
            fn = _load(MISMATCHED_RETURN_SOURCE, optimized)["branches"]
            result = fn("\U0001f642", enabled, events.append)
            return result, events

        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                self.assertEqual(run(False, enabled), run(True, enabled))

    def test_fast_reject_does_not_touch_dynamic_features(self) -> None:
        fn = _load(SOURCE, True)["inspect_text"]

        class Config:
            @property
            def Feature(self):
                raise AssertionError("feature lookup must follow initial rejection")

        self.assertIsNone(fn(Config(), "x", 0, 1))

    def test_same_line_semicolon_binding_is_declined(self) -> None:
        valid_same_line = (
            "def f(text):\n"
            "    if 'x' in text: return None\n"
            "    if any(ord(ch) > 65535 for ch in text): return None\n"
            "    return 'ok'\n"
        )
        fn_ref = _load(valid_same_line, False)["f"]
        fn_opt = _load(valid_same_line, True)["f"]
        for sample in ("plain", "x", "\U0001f642"):
            self.assertEqual(fn_ref(sample), fn_opt(sample))

        # Verify _text_guard_match declines when a prior statement shares end_lineno >= first.lineno.
        import ast
        from nytro._text_guard_match import matches
        tree = ast.parse(SOURCE)
        fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef))
        # Inject a preceding statement claiming end_lineno == first guard's lineno
        first_if_idx = next(i for i, s in enumerate(fn_node.body) if isinstance(s, ast.If))
        synthetic = ast.Pass(lineno=fn_node.body[first_if_idx].lineno, end_lineno=fn_node.body[first_if_idx].lineno, col_offset=4)
        fn_node.body.insert(first_if_idx, synthetic)
        self.assertEqual(list(matches(fn_node)), [])

    def test_compile_guards_validates_inputs_and_size_cap(self) -> None:
        import os
        from nytro.text_guards import compile_guards

        with self.assertRaises(TypeError):
            compile_guards(b"def f(): pass")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            compile_guards("def f(): pass", filename=123)  # type: ignore[arg-type]
        prev = os.environ.get("NYTRO_MAX_TEXT_GUARD_BYTES")
        try:
            os.environ["NYTRO_MAX_TEXT_GUARD_BYTES"] = "16"
            with self.assertRaises(ValueError):
                compile_guards("def f(text):\n    return text\n")
        finally:
            if prev is None:
                os.environ.pop("NYTRO_MAX_TEXT_GUARD_BYTES", None)
            else:
                os.environ["NYTRO_MAX_TEXT_GUARD_BYTES"] = prev


if __name__ == "__main__":
    unittest.main(verbosity=2)
