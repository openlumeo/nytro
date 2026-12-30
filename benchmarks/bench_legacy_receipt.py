#!/usr/bin/env python3
"""Benchmark the pinned Orca receipt with core text guards or legacy adapters."""
#
# MIT License
#
# Copyright (c) 2026 Lovecast Inc.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import platform
import re
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))

PINNED_REVISION = "e931d284814a75741b1b1967e9026dbd41071251"
PINNED_RUNTIME_SHA256_LF = "9dbdce2a0d881fa22702626f8d27bfc333001e8a2d8b5643223c82fc8cfad150"
FUNCTIONS = (
    "attempt", "children", "text_attr", "name_of", "role_of", "has_state",
    "state_set_contains", "text_iface", "is_secure_node", "accessible_id",
    "first_descendant", "is_literal_text_character", "synthetic_text_receipt",
    "text_selection",
)


class Field:
    """Small AT-SPI-shaped receipt fixture, matching replay/bench.py."""

    def __init__(self, original: str, selected: bool = True, secured: bool = False):
        self.original = original
        self.selected = selected and bool(original)
        self.secured = secured

    def get_role_name(self):
        return "entry"

    def get_name(self):
        return "password" if self.secured else "field"

    def get_accessible_id(self):
        return "1"

    def get_state_set(self):
        return self

    def get_text_iface(self):
        return self

    def contains(self, state):
        return state in (1, 2)

    def get_caret_offset(self):
        return 0

    def get_n_selections(self):
        return int(self.selected)

    def get_selection(self, index):
        return SimpleNamespace(start_offset=0, end_offset=1)

    def get_character_count(self):
        return len(self.original)

    def get_text(self, start, end):
        return self.original[start:end]


def read_pinned_functions(runtime_path: Path) -> str:
    raw = runtime_path.read_bytes()
    canonical = raw.replace(b"\r\n", b"\n")
    digest = hashlib.sha256(canonical).hexdigest()
    if digest != PINNED_RUNTIME_SHA256_LF:
        raise SystemExit("runtime source failed the pinned SHA256 check")
    source = canonical.decode("utf-8")
    tree = ast.parse(source, filename=str(runtime_path))
    definitions = {
        node.name: node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    missing = [name for name in FUNCTIONS if name not in definitions]
    if missing:
        raise SystemExit("pinned runtime is missing required receipt helpers")
    lines = source.splitlines()
    snippet = "\n\n".join(
        "\n".join(lines[definitions[name].lineno - 1:definitions[name].end_lineno])
        for name in FUNCTIONS
    )
    return snippet


def make_scope(snippet: str, Atspi, mode: str = "original",
               literal: Callable | None = None, supplementary: Callable | None = None):
    text = snippet
    if mode == "pr45":
        text = text.replace(
            "all(is_literal_text_character(char) for char in value)", "literal(value)"
        ).replace(
            "any(ord(char) > 0xFFFF for char in original)", "supplementary(original)"
        )
    scope = {"re": re, "MAX_NODES": 1200, "MAX_DEPTH": 64, "Atspi": Atspi}
    if literal is not None:
        scope["literal"] = literal
    if supplementary is not None:
        scope["supplementary"] = supplementary
    exec(compile(text, "<sha256-pinned-orca-receipt>", "exec"), scope)
    return scope


def run_core_only(snippet: str, Atspi, args, warmup: int) -> int:
    # Keep this path independent from the legacy adapter and stdlib text API.
    # Both compiled variants receive the same exact pinned source string.
    from nytro.text_guards import compile_guards

    original_scope = {"re": re, "MAX_NODES": 1200, "MAX_DEPTH": 64, "Atspi": Atspi}
    compile_started = time.perf_counter_ns()
    original_code = compile(snippet, "<sha256-pinned-orca-receipt>", "exec", dont_inherit=True)
    original_compile_ns = time.perf_counter_ns() - compile_started
    exec(original_code, original_scope)
    guarded_scope = {"re": re, "MAX_NODES": 1200, "MAX_DEPTH": 64, "Atspi": Atspi}
    compile_started = time.perf_counter_ns()
    guarded_code = compile_guards(snippet, "<nytro-guarded>")
    guarded_compile_ns = time.perf_counter_ns() - compile_started
    exec(guarded_code, guarded_scope)
    variants = {
        "original": original_scope["synthetic_text_receipt"],
        "nytro_guarded": guarded_scope["synthetic_text_receipt"],
    }
    original_function_code = variants["original"].__code__
    guarded_function_code = variants["nytro_guarded"].__code__
    if (original_function_code.co_code == guarded_function_code.co_code
            and original_function_code.co_names == guarded_function_code.co_names):
        raise SystemExit("compile_guards produced unchanged synthetic_text_receipt code")

    reference_cases = [
        ("empty", Field(""), "Ω"),
        ("normal", Field("a" * 4096), "Orca café Ω"),
        ("emoji_first", Field("\U0001f600" + "a" * 65535), "Ω"),
        ("emoji_late", Field("a" * 65535 + "\U0001f600"), "Ω"),
        ("sentinel_selected", Field("left\ufffc right"), "Ω"),
        ("sentinel_unselected", Field("left\ufffc right", False), "Ω"),
        ("protected", Field("secret", True, True), "Ω"),
        ("no_selection", Field("ordinary", False), "Ω"),
        ("invalid_control", Field("has\x00control"), "Ω"),
        ("invalid_value", Field("plain"), "\x00"),
    ]
    rotating_fields = None
    if args.rotate_fields:
        rotating_fields = [
            Field("\U0001f600" + chr(0x21 + i) * 65535)
            for i in range(64)
        ]
        reference_cases.extend((f"rotating_{i:02d}", node, "Ω")
                               for i, node in enumerate(rotating_fields))
    for label, node, value in reference_cases:
        expected = variants["original"](node, value)
        for name, fn in variants.items():
            got = fn(node, value)
            if got != expected:
                raise SystemExit(f"parity failed before timing: {label}/{name}")

    early_node = Field("\U0001f600" + "a" * 65535)
    early_value = "Ω"
    timed_cases = {"early64k": [(early_node, early_value)]}
    if rotating_fields is not None:
        timed_cases["rotating_64_early64k"] = [(node, "Ω") for node in rotating_fields]

    # Warm each variant equally on the repeated early field, then rotate order
    # every block to balance first/last position effects.
    for fn in variants.values():
        for _ in range(warmup):
            fn(early_node, early_value)
    raw = {case: {name: [] for name in variants} for case in timed_cases}
    for case, entries in timed_cases.items():
        names = list(variants)
        for block in range(args.blocks):
            order = names[block % len(names):] + names[:block % len(names)]
            for name in order:
                fn = variants[name]
                started = time.perf_counter_ns()
                for i in range(args.iterations):
                    node, value = entries[i % len(entries)]
                    if fn(node, value) is not None:
                        raise RuntimeError("timed core-only case unexpectedly produced a receipt")
                elapsed = time.perf_counter_ns() - started
                raw[case][name].append({
                    "elapsed_ns": elapsed,
                    "ns_per_call": elapsed / args.iterations,
                })

    result = {
        "mode": "core-only",
        "pinned_revision": PINNED_REVISION,
        "runtime_sha256_after_crlf_to_lf": PINNED_RUNTIME_SHA256_LF,
        "python": sys.version,
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "warmup_calls_per_variant": warmup,
        "compile_ns": {
            "original_compile": original_compile_ns,
            "nytro_compile_guards": guarded_compile_ns,
        },
        "rotate_fields": args.rotate_fields,
        "rotating_field_count": len(rotating_fields) if rotating_fields is not None else 0,
        "blocks": args.blocks,
        "iterations_per_block": args.iterations,
        "parity": "passed",
        "parity_cases": [label for label, _, _ in reference_cases],
        "results": {
            case: {
                name: {
                    "raw_blocks": blocks,
                    "median_ns_per_call": statistics.median(
                        row["ns_per_call"] for row in blocks
                    ),
                    "median_us_per_call": statistics.median(
                        row["ns_per_call"] for row in blocks
                    ) / 1000.0,
                }
                for name, blocks in variants_raw.items()
            }
            for case, variants_raw in raw.items()
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for case, case_results in result["results"].items():
        print(case)
        for name, data in case_results.items():
            print(f"  {name}: {data['median_us_per_call']:.3f} us/call")
    print(f"raw samples: {args.output}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True,
                        help="local runtime.py from pinned Orca revision e931d284814a75741b1b1967e9026dbd41071251")
    parser.add_argument("--bundle", type=Path, help="verified receipt_scan bundle (required outside --core-only)")
    parser.add_argument("--core-only", action="store_true",
                        help="compare pinned original source with compile_guards of that same source")
    parser.add_argument("--warmup", type=int, default=None,
                        help="warmup calls per variant (default: 3000 in core mode, one in existing mode)")
    parser.add_argument("--rotate-fields", action="store_true",
                        help="in core mode, rotate through 64 separately allocated 65,536-code-point fields")
    parser.add_argument("--blocks", type=int, default=30)
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.blocks < 1 or args.iterations < 1:
        parser.error("--blocks and --iterations must be positive")
    if args.warmup is not None and args.warmup < 0:
        parser.error("--warmup cannot be negative")
    if args.rotate_fields and not args.core_only:
        parser.error("--rotate-fields is available only with --core-only")

    # Runtime bytes are only parsed/extracted after the canonical SHA256 gate.
    snippet = read_pinned_functions(args.runtime)
    Atspi = SimpleNamespace(Text=Field, StateType=SimpleNamespace(FOCUSED=1, EDITABLE=2, PROTECTED=3))
    if args.core_only:
        return run_core_only(snippet, Atspi, args, 3000 if args.warmup is None else args.warmup)
    if args.bundle is None:
        parser.error("--bundle is required unless --core-only is selected")

    from nytro.stdlib.text import has_supplementary
    from receipt_legacy import make_legacy_receipt

    import nytro
    kernel = nytro.load_verified_bundle(args.bundle.resolve())
    verified_literal = lambda text: bool(kernel.literal(text.encode("utf-8", "surrogatepass")))
    original_scope = make_scope(snippet, Atspi)
    original = original_scope["synthetic_text_receipt"]
    pr45_scope = make_scope(snippet, Atspi, "pr45", verified_literal, has_supplementary)
    pr45 = pr45_scope["synthetic_text_receipt"]
    legacy = make_legacy_receipt(
        Atspi, verified_literal, pr45_scope["first_descendant"], pr45_scope["has_state"],
        original,
    )
    if legacy is original:
        raise SystemExit("legacy adapter fell back to original receipt; fixture capability check failed")
    variants = {"original": original, "pr45": pr45, "legacy_verified": legacy}

    reference_cases = [
        ("empty", Field(""), "Ω"),
        ("normal", Field("a" * 4096), "Orca café Ω"),
        ("emoji_first", Field("\U0001f600" + "a" * 65535), "Ω"),
        ("emoji_late", Field("a" * 65535 + "\U0001f600"), "Ω"),
        ("sentinel_selected", Field("left\ufffc right"), "Ω"),
        ("sentinel_unselected", Field("left\ufffc right", False), "Ω"),
        ("protected", Field("secret", True, True), "Ω"),
        ("no_selection", Field("ordinary", False), "Ω"),
    ]
    for label, node, value in reference_cases:
        expected = original(node, value)
        for name, fn in variants.items():
            got = fn(node, value)
            if got != expected:
                raise SystemExit(f"parity failed before timing: {label}/{name}")

    # Time only the full early64k receipt case, with normal work objects reused.
    node = Field("\U0001f600" + "a" * 65535)
    value = "Ω"
    legacy_warmup = 1 if args.warmup is None else args.warmup
    for fn in variants.values():
        for _ in range(legacy_warmup):
            fn(node, value)
    samples = {name: [] for name in variants}
    elapsed_ns = {name: [] for name in variants}
    names = list(variants)
    for block in range(args.blocks):
        shift = block % len(names)
        order = names[shift:] + names[:shift]
        for name in order:
            fn = variants[name]
            started = time.perf_counter_ns()
            for _ in range(args.iterations):
                fn(node, value)
            elapsed = time.perf_counter_ns() - started
            elapsed_ns[name].append(elapsed)
            samples[name].append(elapsed / args.iterations)

    results = {
        "pinned_revision": PINNED_REVISION,
        "runtime_sha256_after_crlf_to_lf": PINNED_RUNTIME_SHA256_LF,
        "python": sys.version,
        "platform": platform.platform(),
        "case": "early64k (selected text begins with supplementary scalar)",
        "blocks": args.blocks,
        "iterations_per_block": args.iterations,
        "warmup_calls_per_variant": legacy_warmup,
        "parity_cases": [label for label, _, _ in reference_cases],
        "parity": "passed",
        "results": {
            name: {
                "elapsed_ns": elapsed_ns[name],
                "ns_per_call_samples": samples[name],
                "median_us_per_call": statistics.median(samples[name]) / 1000.0,
            }
            for name in variants
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    for name in variants:
        print(f"{name}: {results['results'][name]['median_us_per_call']:.3f} us/call")
    print(f"raw samples: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
