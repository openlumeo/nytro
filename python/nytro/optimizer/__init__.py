"""CLI and package entry point for ``nytro optimize``."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, Optional, Sequence

from .builder import build, inspect_build, scan

__all__ = ["build", "inspect_build", "scan", "main"]


def _emit_json(payload: Dict[str, Any]) -> str:
    text = json.dumps(payload, indent=2, default=str)
    sys.stdout.write(text + "\n")
    return text


def _is_within(path: Path, directory: Path) -> bool:
    try:
        path.relative_to(directory)
        return True
    except ValueError:
        return False


def _write_scan_report(source: Path, report: Path, text: str) -> None:
    """Create a report beside the input tree without replacing any path."""
    source_root = source.resolve(strict=True)
    destination = report.absolute()
    if destination.is_symlink():
        raise FileExistsError(f"Report path is a symbolic link: {destination}")
    resolved = destination.resolve(strict=False)
    if _is_within(resolved, source_root):
        raise ValueError(f"Report path must be outside scanned project: {destination}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    # Re-resolve after creating parents; this also catches a parent symlink
    # that resolves into the scanned tree.
    if destination.is_symlink():
        raise FileExistsError(f"Report path is a symbolic link: {destination}")
    resolved = destination.resolve(strict=False)
    source_root = source.resolve(strict=True)
    if _is_within(resolved, source_root):
        raise ValueError(f"Report path must be outside scanned project: {destination}")

    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    descriptor = os.open(destination, flags, 0o666)
    with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
        stream.write(text)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nytro optimize",
        description="Scan, build, and inspect Nytro optimization artifacts.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    scan_parser = subparsers.add_parser(
        "scan",
        help="Scan a source directory and emit a JSON report.",
    )
    scan_parser.add_argument("src", help="Source directory path.")
    scan_parser.add_argument(
        "--report",
        default=None,
        metavar="PATH",
        help="Optional output path for the JSON scan report.",
    )

    build_parser = subparsers.add_parser(
        "build",
        help="Build optimized artifacts from a source directory.",
    )
    build_parser.add_argument("src", help="Source directory path.")
    build_parser.add_argument(
        "--out",
        required=True,
        metavar="DIR",
        help="Output directory path.",
    )
    build_parser.add_argument(
        "--mode",
        choices=("direct", "chunk"),
        default="direct",
        help="Build mode (default: direct).",
    )
    build_parser.add_argument(
        "--allow-fallback",
        action="store_true",
        help="Explicitly allow guarded fallback.",
    )

    inspect_parser = subparsers.add_parser(
        "inspect",
        help="Inspect a built output directory.",
    )
    inspect_parser.add_argument("dir", help="Build directory path.")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the ``nytro optimize`` CLI with argv already after ``nytro optimize``."""
    parser = _build_parser()
    arg_list = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(arg_list)

    if args.command == "scan":
        try:
            source = Path(args.src)
            result = scan(source)
            if args.report is not None:
                report_text = json.dumps(result, indent=2, default=str) + "\n"
                _write_scan_report(source, Path(args.report), report_text)
        except Exception as exc:
            _emit_json({"ok": False, "command": "scan", "error": str(exc)})
            return 1
        _emit_json(result)
        return 1 if isinstance(result, dict) and result.get("ok") is False else 0

    if args.command == "build":
        if not args.allow_fallback:
            _emit_json(
                {
                    "ok": False,
                    "command": "build",
                    "error": ("nytro optimize build requires explicit --allow-fallback opt-in"),
                }
            )
            return 1
        try:
            result = build(Path(args.src), Path(args.out), mode=args.mode)
            _emit_json(result)
        except Exception as exc:
            _emit_json({"ok": False, "command": "build", "error": str(exc)})
            return 1
        return 0

    if args.command == "inspect":
        try:
            result = inspect_build(Path(args.dir))
            _emit_json(result)
        except Exception as exc:
            _emit_json({"ok": False, "command": "inspect", "error": str(exc)})
            return 1
        return 0

    _emit_json({"ok": False, "error": f"Unknown command: {args.command}"})
    return 2
