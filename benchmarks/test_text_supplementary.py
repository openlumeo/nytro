#!/usr/bin/env python3
"""Deterministic Unicode contract tests for nytro.stdlib.text.has_supplementary."""

from __future__ import annotations

import random
import sys
import tracemalloc
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from nytro.stdlib.text import has_supplementary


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


if __name__ == "__main__":
    unittest.main(verbosity=2)
