#!/usr/bin/env python3
"""Deterministic Unicode contract tests for nytro.stdlib.text.has_supplementary."""

from __future__ import annotations

import random
import sys
import tracemalloc
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from nytro.stdlib.text import has_supplementary, has_supplementary_or
from receipt_legacy import make_legacy_receipt


class ReceiptNode:
    def __init__(
        self,
        original: str = "abc",
        caret: int = 1,
        selection: tuple[int, int] | None = None,
        *,
        label: str = "entry field",
        fail_label: str | None = None,
        protected_at: int | None = None,
        noneditable_at: int | None = None,
        reported_count: int | None = None,
    ) -> None:
        self.original = original
        self.caret = caret
        self.selection = selection
        self.label = label
        self.fail_label = fail_label
        self.protected_at = protected_at
        self.noneditable_at = noneditable_at
        self.reported_count = len(original) if reported_count is None else reported_count
        self.state_reads = 0
        self.text_iface_reads = 0
        self.text_reads = 0

    def get_state_set(self):
        self.state_reads += 1
        return self

    def contains(self, state):
        if state == 1:  # Focused, checked on the first state read.
            return self.state_reads == 1
        if state == 2:  # Protected.
            return self.state_reads == self.protected_at
        if state == 3:  # Editable.
            return self.state_reads != self.noneditable_at
        return False

    def _label(self, name: str, value: str) -> str:
        if self.fail_label == name:
            raise RuntimeError(f"{name} unavailable")
        return value

    def get_role_name(self):
        return self._label("role", "entry")

    def get_name(self):
        return self._label("name", self.label)

    def get_accessible_id(self):
        return self._label("id", "field-1")

    def get_text_iface(self):
        self.text_iface_reads += 1
        return self


def _legacy_fixture(
    node: ReceiptNode,
    *,
    document: object | None = None,
    dynamic_document: bool = False,
):
    class TextApi:
        @staticmethod
        def get_caret_offset(text):
            return text.caret

        @staticmethod
        def get_n_selections(text):
            return int(text.selection is not None)

        @staticmethod
        def get_selection(text, _index):
            return SimpleNamespace(
                start_offset=text.selection[0], end_offset=text.selection[1]
            )

        @staticmethod
        def get_character_count(text):
            return text.reported_count

        @staticmethod
        def get_text(text, _start, _end):
            text.text_reads += 1
            return text.original

    if dynamic_document:
        TextApi.get_text_selections = staticmethod(lambda _text: [])

    atspi = SimpleNamespace(
        StateType=SimpleNamespace(FOCUSED=1, PROTECTED=2, EDITABLE=3),
        Text=TextApi,
        Document=document,
    )
    literal = lambda value: all(ord(char) >= 32 and ord(char) != 127 for char in value)
    receipt = make_legacy_receipt(
        atspi,
        literal,
        lambda _window, _predicate: None,
        lambda candidate, state: candidate.get_state_set().contains(state),
        lambda _window, _value: "source fallback",
    )
    return receipt, atspi


class TextSupplementaryTests(unittest.TestCase):
    def test_ascii_bmp_combining_and_empty(self) -> None:
        for value in (
            "",
            "ASCII only",
            "\x00\x7f\u0080\uffff",
            "e\u0301",
            "\u0301\u0327",
            "漢字 and \u20ac",
        ):
            with self.subTest(value=value):
                self.assertIs(has_supplementary(value), False)

    def test_supplementary_at_boundaries_and_end(self) -> None:
        emoji = "\U0001f600"
        for index in (0, 63, 64, 65, 257):
            value = "a" * index + emoji + "z"
            with self.subTest(index=index):
                self.assertIs(has_supplementary(value), True)
        self.assertIs(has_supplementary("a" * 65 + emoji), True)
        self.assertIs(has_supplementary("a" * 65), False)

    def test_surrogates_and_maximum_scalar(self) -> None:
        self.assertIs(has_supplementary("\ud800"), False)
        self.assertIs(has_supplementary("\udfff"), False)
        self.assertIs(has_supplementary("\ud83d\ude00"), False)
        self.assertIs(has_supplementary("\U0010ffff"), True)

    def test_prefix_short_and_chunk_boundaries(self) -> None:
        # Exercise each transition in the scanner using both BMP-only text and
        # the smallest supplementary scalar, U+10000.
        for length in (255, 256, 257, 1023, 1024, 1025, 65535, 65536, 65537):
            bmp = "x" * (length - 1) + "\u03a9"
            with self.subTest(length=length, supplementary=False):
                self.assertIs(has_supplementary(bmp), False)
            for index in sorted({0, min(255, length - 1), length - 1}):
                value = bmp[:index] + "\U00010000" + bmp[index + 1 :]
                with self.subTest(length=length, index=index, supplementary=True):
                    self.assertIs(has_supplementary(value), True)

    def test_long_surrogate_runs_fall_back_without_false_matches(self) -> None:
        # These code points look like UTF-16 pairs but remain two BMP Python
        # characters. Include them across the 65,536-character scan boundary.
        high_low_pairs = "\ud83d\ude00" * 32768
        self.assertEqual(len(high_low_pairs), 65536)
        self.assertIs(has_supplementary("x" + high_low_pairs + "y"), False)

        # A lone surrogate forces strict UTF-16 encoding to reject the block;
        # the direct regex fallback must still find a real scalar on either side.
        lone = "\ud800"
        self.assertIs(has_supplementary("x" * 2048 + lone + "\U00010000"), True)
        self.assertIs(has_supplementary("x" * 2048 + "\U00010000" + lone), True)
        self.assertIs(
            has_supplementary(high_low_pairs + lone + "\U00010000" + high_low_pairs),
            True,
        )

    def test_real_scalar_at_large_chunk_splits(self) -> None:
        scalar = "\U00010000"
        # Split positions after the 256-character prefix and 1K, 4K, 16K,
        # then capped 64K probes. Include positions beyond the first 64K.
        split_edges: list[int] = []
        boundary = 256
        for block_size in (1024, 4096, 16384, 65536, 65536):
            boundary += block_size
            split_edges.extend((boundary - 1, boundary, boundary + 1))
        for index in split_edges:
            value = "x" * index + scalar + "\u03a9"
            with self.subTest(index=index):
                self.assertIs(has_supplementary(value), True)

    def test_surrogate_interactions_beyond_first_large_block(self) -> None:
        scalar = "\U00010000"
        high, low, lone = "\ud83d", "\ude00", "\ud800"

        # A pair-like sequence straddling a progressive probe boundary remains
        # two BMP code points. A later real scalar must still be found.
        split = 87296
        pseudo_pair = "x" * (split - 1) + high + low + "x" * 70000
        self.assertIs(has_supplementary(pseudo_pair), False)
        self.assertIs(has_supplementary(pseudo_pair + scalar), True)

        # Exercise strict-encoding fallback with lone surrogates on either side
        # of real scalars well beyond the first 65,536-character region.
        self.assertIs(has_supplementary("x" * 87296 + lone + scalar), True)
        self.assertIs(has_supplementary("x" * 87296 + scalar + lone), True)

    def test_non_string_inputs_raise_type_error(self) -> None:
        for value in (None, 7, b"ascii", ["\U0001f600"], object()):
            with self.subTest(value=type(value).__name__):
                with self.assertRaises(TypeError):
                    has_supplementary(value)  # type: ignore[arg-type]

    def test_string_subclass_uses_its_iterator(self) -> None:
        events: list[str] = []

        class IteratingString(str):
            def __iter__(self):
                events.append("iter")
                yield "A"
                events.append("bmp")
                yield "\U0001f642"
                events.append("after")
                yield "B"

        value = IteratingString("ordinary BMP contents")
        self.assertIs(has_supplementary(value), True)
        self.assertEqual(events, ["iter", "bmp"])

    def test_large_strings_and_deterministic_random_inputs(self) -> None:
        self.assertIs(has_supplementary("x" * 1_000_000), False)
        self.assertIs(has_supplementary("x" * 999_999 + "\U0001f680"), True)

        rng = random.Random(0x5A17)
        for case in range(400):
            value = "".join(chr(rng.randrange(0x110000)) for _ in range(rng.randrange(129)))
            expected = any(ord(character) > 0xFFFF for character in value)
            with self.subTest(case=case, length=len(value)):
                self.assertIs(has_supplementary(value), expected)

    def test_early_match_does_not_materialize_the_full_input(self) -> None:
        # Avoid resetting or stopping a tracing session owned by the caller.
        if tracemalloc.is_tracing():
            self.skipTest("tracemalloc is already active outside this test")
        for index in (0, 64, 65, 128, 129, 256):
            value = "x" * index + "\U0001f600" + ("x" * (1_000_000 - index - 1))
            tracemalloc.start()
            try:
                self.assertIs(has_supplementary(value), True)
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            # A full-input copy exceeds this bound; prefix matches should use
            # only a small amount of temporary storage.
            with self.subTest(index=index):
                self.assertLess(peak, 1_000_000)


class TextSupplementaryOrTests(unittest.TestCase):
    def test_combined_predicate_matches_reference_at_boundaries(self) -> None:
        forbidden = "\ufffc"
        scalar = "\U00010000"
        lengths = (1, 256, 257, 511, 512, 513, 1023, 1024, 1025, 65536)
        positions = (0, 255, 256, 257, 511, 512, 513, 767, 1022, 1023, 1024)
        for length in lengths:
            for index in sorted({min(position, length - 1) for position in positions} | {length - 1}):
                for marker in (forbidden, scalar):
                    text = "x" * index + marker + "y" * (length - index - 1)
                    expected = forbidden in text or any(ord(char) > 0xFFFF for char in text)
                    with self.subTest(length=length, index=index, marker=hex(ord(marker))):
                        self.assertIs(has_supplementary_or(text, forbidden), expected)

    def test_absent_sentinel_and_surrogate_semantics(self) -> None:
        forbidden = "\ufffc"
        for text, expected in (
            ("", False),
            ("a" * 65536, False),
            ("\ud800", False),
            ("\udfff", False),
            ("\ud83d\ude00", False),
            ("\ud800" + "a" * 1024 + "\U00010000", True),
            ("\U0010ffff", True),
            ("\ud800", True),  # A surrogate can itself be the exact forbidden character.
        ):
            needle = "\ud800" if text == "\ud800" and expected else forbidden
            with self.subTest(text=repr(text), needle=repr(needle)):
                self.assertIs(has_supplementary_or(text, needle), expected)

    def test_long_deterministic_random_inputs(self) -> None:
        rng = random.Random(0xC0FFEE)
        alphabet = "abΩ\ufffc\ud800\udfff\U0001f600\U0010ffff"
        for case in range(100):
            text = "".join(rng.choices(alphabet, k=rng.randrange(1025, 5000)))
            forbidden = rng.choice(("\ufffc", "Ω", "\ud800"))
            expected = forbidden in text or any(ord(char) > 0xFFFF for char in text)
            with self.subTest(case=case, length=len(text), forbidden=hex(ord(forbidden))):
                self.assertIs(has_supplementary_or(text, forbidden), expected)

    def test_forbidden_must_be_one_exact_str_character(self) -> None:
        for forbidden in (None, 1, b"x", ["x"], str):
            with self.subTest(forbidden=type(forbidden).__name__):
                with self.assertRaises(TypeError):
                    has_supplementary_or("text", forbidden)  # type: ignore[arg-type]
        for forbidden in ("", "ab", "😀x"):
            with self.subTest(forbidden=repr(forbidden)):
                with self.assertRaises(ValueError):
                    has_supplementary_or("text", forbidden)

        class StringSubclass(str):
            pass

        with self.assertRaises(TypeError):
            has_supplementary_or("text", StringSubclass("x"))

    def test_subclass_contains_then_iteration_order(self) -> None:
        events: list[str] = []

        class ObservableString(str):
            def __contains__(self, item: object) -> bool:
                events.append("contains")
                return item == "!"

            def __iter__(self):
                events.append("iter")
                yield "\U0001f642"

        value = ObservableString("ignored")
        self.assertIs(has_supplementary_or(value, "!"), True)
        self.assertEqual(events, ["contains"])
        events.clear()
        self.assertIs(has_supplementary_or(value, "?"), True)
        self.assertEqual(events, ["contains", "iter"])

    def test_subclass_exception_propagation_and_short_circuit(self) -> None:
        class ContainsError(str):
            def __contains__(self, item: object) -> bool:
                raise LookupError("contains failed")

            def __iter__(self):
                raise AssertionError("iteration must not run")

        with self.assertRaisesRegex(LookupError, "contains failed"):
            has_supplementary_or(ContainsError("x"), "!")

        class IterError(str):
            def __contains__(self, item: object) -> bool:
                return False

            def __iter__(self):
                raise RuntimeError("iteration failed")

        with self.assertRaisesRegex(RuntimeError, "iteration failed"):
            has_supplementary_or(IterError("x"), "!")

        class InvalidText:
            pass

        with self.assertRaises(TypeError):
            has_supplementary_or(InvalidText(), "!")  # type: ignore[arg-type]


class LegacyReceiptGuardTests(unittest.TestCase):
    def test_state_changes_fail_closed_before_text_reads(self) -> None:
        for node in (
            ReceiptNode(protected_at=2),
            ReceiptNode(noneditable_at=3),
        ):
            receipt, _ = _legacy_fixture(node)
            self.assertIsNone(receipt(node, "!"))
            self.assertEqual(node.state_reads, 2 if node.protected_at else 3)
            self.assertEqual(node.text_iface_reads, 0)
            self.assertEqual(node.text_reads, 0)

    def test_sensitive_or_failed_labels_never_read_text(self) -> None:
        cases = [ReceiptNode(label=label) for label in (
            "password", "passcode", "secret", "one-time code", "verification code", "PIN"
        )]
        cases.extend(ReceiptNode(fail_label=field) for field in ("role", "name", "id"))
        for node in cases:
            with self.subTest(label=node.label, failure=node.fail_label):
                receipt, _ = _legacy_fixture(node)
                self.assertIsNone(receipt(node, "!"))
                self.assertEqual(node.text_iface_reads, 0)
                self.assertEqual(node.text_reads, 0)

    def test_selected_emoji_rejects_but_caret_emoji_is_allowed(self) -> None:
        selected = ReceiptNode("a\U0001f600b", caret=1, selection=(1, 2))
        receipt, _ = _legacy_fixture(selected)
        self.assertIsNone(receipt(selected, "!"))

        caret = ReceiptNode("a\U0001f600b", caret=2)
        receipt, _ = _legacy_fixture(caret)
        self.assertEqual(
            receipt(caret, "!"),
            (caret, caret, "a\U0001f600!b", 3),
        )

    def test_object_replacement_and_invalid_count_reject(self) -> None:
        for node in (
            ReceiptNode("a\ufffcb", caret=1),
            ReceiptNode("abc", caret=1, reported_count=4),
        ):
            with self.subTest(original=repr(node.original), count=node.reported_count):
                receipt, _ = _legacy_fixture(node)
                self.assertIsNone(receipt(node, "!"))

    def test_document_capability_delegates_before_node_reads(self) -> None:
        for document, dynamic in ((object(), False), (None, True)):
            node = ReceiptNode()
            receipt, _ = _legacy_fixture(
                node, document=document, dynamic_document=dynamic
            )
            self.assertEqual(receipt(node, "!"), "source fallback")
            self.assertEqual(node.state_reads, 0)
            self.assertEqual(node.text_iface_reads, 0)
            self.assertEqual(node.text_reads, 0)

    def test_literal_verifier_exception_propagates(self) -> None:
        node = ReceiptNode()

        def broken_literal(_value):
            raise ArithmeticError("verification failed")

        atspi = SimpleNamespace(
            StateType=SimpleNamespace(FOCUSED=1, PROTECTED=2, EDITABLE=3),
            Text=SimpleNamespace(),
        )
        receipt = make_legacy_receipt(
            atspi,
            broken_literal,
            lambda _window, _predicate: None,
            lambda candidate, state: candidate.get_state_set().contains(state),
            lambda _window, _value: None,
        )
        with self.assertRaisesRegex(ArithmeticError, "verification failed"):
            receipt(node, "!")
        self.assertEqual(node.state_reads, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
