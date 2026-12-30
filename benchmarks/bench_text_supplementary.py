#!/usr/bin/env python3
"""Compare supplementary-codepoint detection implementations.

Run from a checkout with ``python benchmarks/bench_text_supplementary.py``.
Timing is opt-in evidence, so this script only runs when invoked directly.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from nytro.stdlib.text import has_supplementary, has_supplementary_or  # noqa: E402


Detector = Callable[[str], bool]


def _utf16_length(text: str) -> bool:
    """Use UTF-16 code-unit expansion while preserving explicit surrogates."""
    encoded = text.encode("utf-16-le", "surrogatepass")
    return len(encoded) > 2 * len(text)


def _cases() -> dict[str, str]:
    greek = "αβγδεζηθικλμνξοπρστυφχψω"
    ascii64k = "a" * 65536
    greek64k = (greek * 2731)[:65536]
    long_suffix = "a" * 65536
    return {
        "small_ascii": "plain text",
        "small_greek": "Καλημέρα κόσμε",
        "match_at_63": "a" * 63 + "😀" + long_suffix,
        "match_at_64": "a" * 64 + "😀" + long_suffix,
        "match_at_65": "a" * 65 + "😀" + long_suffix,
        "match_at_128": "a" * 128 + "😀" + long_suffix,
        "match_at_129": "a" * 129 + "😀" + long_suffix,
        "match_at_255": "a" * 255 + "😀" + long_suffix,
        "match_at_256": "a" * 256 + "😀" + long_suffix,
        "match_at_1280": "a" * 1280 + "😀" + long_suffix,
        "early64k": "😀" + "a" * 65535,
        "first_on_greek": "😀" + greek64k,
        "mid64k_greek": greek64k[:32768] + "😀" + greek64k[32768:65535],
        "end64k_greek": greek64k[:65535] + "😀",
        "64k_greek": greek64k,
        "1048576_greek": (greek * 43691)[:1_048_576],
        "64k_ascii": ascii64k,
        "lone_high_surrogate": "\ud800",
        "lone_low_surrogate": "\udfff",
        "adjacent_surrogate_pair": "\ud83d\ude00",
    }


def _detectors(bundle_path: Path | None) -> dict[str, Detector]:
    supplementary_re = re.compile(r"[\U00010000-\U0010ffff]")
    detectors: dict[str, Detector] = {
        "python_any_ord": lambda text: any(ord(ch) > 0xFFFF for ch in text),
        "regex_search": lambda text: supplementary_re.search(text) is not None,
        "utf16_length_surrogatepass": _utf16_length,
        "nytro_text": has_supplementary,
    }
    if bundle_path is not None:
        import nytro

        legacy = nytro.load_verified_bundle(bundle_path)
        legacy_supplementary = legacy.supplementary
        detectors["verified_bytes_bundle"] = lambda text: bool(
            legacy_supplementary(text.encode("utf-8", "surrogatepass"))
        )
    return detectors


def _calibrate_batch_size(
    detector: Detector,
    text: str,
    target_ns: int,
    calibration_threshold_ns: int,
) -> int:
    """Estimate a full target block from a shorter calibration sample."""
    repeats = 1
    elapsed = 0
    while True:
        start = time.perf_counter_ns()
        for _ in range(repeats):
            detector(text)
        elapsed = time.perf_counter_ns() - start
        if elapsed >= calibration_threshold_ns or repeats >= 1 << 24:
            break
        repeats *= 2
    ns_per_call = max(1.0, elapsed / repeats)
    return max(1, int(round(target_ns / ns_per_call)))


def _measure(
    cases: dict[str, str],
    detectors: dict[str, Detector],
    blocks: int,
    seconds: float,
    metadata: dict[str, object],
) -> dict[str, object]:
    target_ns = int(seconds * 1_000_000_000)
    calibration_ns = max(1, min(target_ns // 10, 1_000_000))
    fixed_calls = {
        (case_name, detector_name): _calibrate_batch_size(
            detector, text, target_ns, calibration_ns
        )
        for case_name, text in cases.items()
        for detector_name, detector in detectors.items()
    }
    method_names = list(detectors)
    raw: list[dict[str, object]] = []
    for case_index, (case_name, text) in enumerate(cases.items()):
        for block in range(blocks):
            shift = (block + case_index) % len(method_names)
            for detector_name in method_names[shift:] + method_names[:shift]:
                calls = fixed_calls[(case_name, detector_name)]
                detector = detectors[detector_name]
                start = time.perf_counter_ns()
                for _ in range(calls):
                    detector(text)
                elapsed = time.perf_counter_ns() - start
                raw.append(
                    {
                        "case": case_name,
                        "block": block,
                        "method": detector_name,
                        "calls": calls,
                        "ns_per_call": elapsed / calls,
                    }
                )

    medians: dict[str, dict[str, float]] = {}
    for case_name in cases:
        medians[case_name] = {}
        for detector_name in detectors:
            samples = [
                sample["ns_per_call"]
                for sample in raw
                if sample["case"] == case_name and sample["method"] == detector_name
            ]
            medians[case_name][detector_name] = statistics.median(samples)

    return {
        "metadata": {
            "python": sys.version,
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "blocks_per_case_method": blocks,
            "target_seconds_per_block": seconds,
            "target_ns_per_block": target_ns,
            "calibration_target_ns": calibration_ns,
            **metadata,
        },
        "medians_ns_per_call": medians,
        "raw_blocks": raw,
    }


def run(blocks: int, seconds: float, bundle_path: Path | None) -> dict[str, object]:
    if blocks < 1:
        raise ValueError("blocks must be positive")
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("seconds must be finite and positive")
    detectors = _detectors(bundle_path)
    cases = _cases()
    reference: Detector = lambda text: any(ord(ch) > 0xFFFF for ch in text)

    # Check every implementation against the original expression before timing.
    for case_name, text in cases.items():
        expected = reference(text)
        for detector_name, detector in detectors.items():
            actual = detector(text)
            if actual != expected:
                raise AssertionError(
                    f"{detector_name} disagrees with Python any() on {case_name}: "
                    f"expected {expected}, got {actual}"
                )

    return _measure(
        cases,
        detectors,
        blocks,
        seconds,
        {
            "bundle": str(bundle_path.resolve()) if bundle_path is not None else None,
            "parity_checked": True,
            "utf16_semantics": (
                "UTF-16LE length with surrogatepass; explicit surrogate code points, "
                "including adjacent pairs, are not treated as scalar supplementary code points"
            ),
        },
    )


def run_combined(blocks: int, seconds: float) -> dict[str, object]:
    """Compare the full forbidden-character-or-supplementary predicate."""
    if blocks < 1:
        raise ValueError("blocks must be positive")
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("seconds must be finite and positive")

    forbidden = "\ufffc"
    base = "a" * 65536
    greek = ("αβγδεζηθικλμνξοπρστυφχψω" * 2731)[:65535]
    cases = {
        "small_plain": "plain text",
        "small_forbidden": "plain\ufffctext",
        "forbidden_first64k": forbidden + base[1:],
        "forbidden_middle64k": base[:32768] + forbidden + base[32769:],
        "forbidden_last64k": base[:-1] + forbidden,
        "plain64k": base,
        "first_emoji64k": "\U0001f600" + base[1:],
        "first_emoji64k_greek": "\U0001f600" + greek,
        "long_no_match_greek": ("αβγδεζηθικλμνξοπρστυφχψω" * 43691)[:1_048_576],
        "last_emoji64k_greek": greek + "\U0001f600",
    }
    detectors: dict[str, Detector] = {
        "python_combined": lambda text: forbidden in text or any(
            ord(char) > 0xFFFF for char in text
        ),
        "pr45_combined": lambda text: forbidden in text or has_supplementary(text),
        "nytro_combined": lambda text: has_supplementary_or(text, forbidden),
    }

    for case_name, text in cases.items():
        expected = forbidden in text or any(ord(char) > 0xFFFF for char in text)
        for detector_name, detector in detectors.items():
            actual = detector(text)
            if actual != expected:
                raise AssertionError(
                    f"{detector_name} disagrees with combined reference on {case_name}: "
                    f"expected {expected}, got {actual}"
                )

    return _measure(
        cases,
        detectors,
        blocks,
        seconds,
        {
            "mode": "combined_forbidden_or_supplementary",
            "parity_checked": True,
            "semantics": "forbidden in text or any(ord(char) > 0xFFFF for char in text)",
        },
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blocks", type=int, default=15, help="rotated blocks per case and method")
    parser.add_argument("--seconds", type=float, default=0.01, help="target duration per timed block")
    parser.add_argument("--output", type=Path, default=Path("text-supplementary-bench.json"))
    parser.add_argument(
        "--bundle",
        type=Path,
        help="optional verified bundle containing the legacy supplementary(bytes) function",
    )
    parser.add_argument(
        "--combined",
        action="store_true",
        help="benchmark forbidden-character-or-supplementary receipt detection",
    )
    args = parser.parse_args()
    if args.blocks < 1:
        parser.error("--blocks must be positive")
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds must be finite and positive")
    if args.bundle is not None and not args.bundle.is_file():
        parser.error(f"bundle does not exist or is not a file: {args.bundle}")
    if args.combined and args.bundle is not None:
        parser.error("--bundle is only used by the default supplementary-only benchmark")

    result = (
        run_combined(args.blocks, args.seconds)
        if args.combined
        else run(args.blocks, args.seconds, args.bundle)
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output} ({len(result['raw_blocks'])} raw blocks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
