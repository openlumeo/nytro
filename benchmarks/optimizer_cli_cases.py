import contextlib
import io
import json
import os
import platform
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_DIR = REPO_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from nytro.optimizer import main, build, scan, inspect_build  # noqa: E402


def _is_linux_x86_64_cpython_gil() -> bool:
    is_linux = sys.platform.startswith("linux")
    is_x86_64 = platform.machine().lower() in ("x86_64", "amd64")
    is_cpython = platform.python_implementation() == "CPython"
    gil_fn = getattr(sys, "_is_gil_enabled", None)
    has_gil = True if gil_fn is None else bool(gil_fn())
    return is_linux and is_x86_64 and is_cpython and has_gil


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        try:
            rc = main(argv)
        except SystemExit as exc:
            if exc.code is None:
                rc = 0
            elif isinstance(exc.code, int):
                rc = exc.code
            else:
                rc = 1
    return rc, stdout.getvalue(), stderr.getvalue()


class OptimizerCliTests(unittest.TestCase):
    def test_exported_api_callables(self) -> None:
        for fn in (main, build, scan, inspect_build):
            self.assertTrue(callable(fn))

    def test_invalid_cli_inputs_return_nonzero_or_exit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "does_not_exist"
            for argv in ([], ["unknown-subcommand"], ["scan", str(missing)]):
                rc, _, _ = _run_cli(argv)
                self.assertNotEqual(rc, 0, f"Expected non-zero exit for {argv!r}")

    def test_scan_does_not_execute_arbitrary_module_code(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            src.mkdir()
            sentinel = root / "side_effect_sentinel.txt"
            (src / "mod.py").write_text(
                f"from pathlib import Path\n"
                f"Path({str(sentinel)!r}).write_text('executed', encoding='utf-8')\n\n"
                f"def sum_range(n):\n"
                f"    acc = 0\n"
                f"    for i in range(n):\n"
                f"        acc += i\n"
                f"    return acc\n",
                encoding="utf-8",
            )

            scan(str(src))
            self.assertFalse(sentinel.exists())

            rc, _, _ = _run_cli(["scan", str(src), "--report", str(src.parent / "report.json")])
            self.assertEqual(rc, 0)
            self.assertFalse(sentinel.exists())

    def test_scan_ignores_pycache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            pycache = src / "__pycache__"
            pycache.mkdir(parents=True)
            sentinel = root / "pycache_sentinel.txt"

            (src / "app.py").write_text(
                "def identity(x):\n    return x\n",
                encoding="utf-8",
            )
            (pycache / "cached_loop.py").write_text(
                f"from pathlib import Path\n"
                f"Path({str(sentinel)!r}).write_text('executed', encoding='utf-8')\n\n"
                f"def cached_sum(n):\n"
                f"    s = 0\n"
                f"    for i in range(n):\n"
                f"        s += i\n"
                f"    return s\n",
                encoding="utf-8",
            )

            rc, out, _ = _run_cli(["scan", str(src), "--report", str(src.parent / "report.json")])
            self.assertEqual(rc, 0)
            self.assertFalse(sentinel.exists())
            self.assertNotIn("__pycache__", out)
            self.assertNotIn("cached_loop", out)

    def test_scan_report_json_contains_candidate_count_or_modules(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            src.mkdir()
            (src / "kernels.py").write_text(
                "def dot_loop(n):\n"
                "    total = 0\n"
                "    for i in range(n):\n"
                "        total += i * 2\n"
                "    return total\n",
                encoding="utf-8",
            )

            rc, out, _ = _run_cli(["scan", str(src), "--report", str(src.parent / "report.json")])
            self.assertEqual(rc, 0)
            report = json.loads(out)
            self.assertIsInstance(report, dict)
            self.assertTrue("candidate_count" in report or "modules" in report)

    def test_scan_report_rejects_input_and_in_tree_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            src.mkdir()
            source = src / "kernel.py"
            original = "def total(rows):\n    value = 0\n    for x in rows:\n        value += x\n    return value\n"
            source.write_text(original, encoding="utf-8")

            for report in (source, src / "report.json", src / "nested" / "report.json"):
                rc, out, err = _run_cli(["scan", str(src), "--report", str(report)])
                self.assertNotEqual(rc, 0)
                self.assertEqual(err, "")
                self.assertFalse(report.exists() and report != source)
                self.assertEqual(json.loads(out)["ok"], False)
                self.assertEqual(source.read_text(encoding="utf-8"), original)

    def test_scan_report_never_replaces_existing_file_or_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            src.mkdir()
            (src / "kernel.py").write_text("def unchanged(x):\n    return x\n", encoding="utf-8")
            existing = root / "report.json"
            original = "keep-existing-report"
            existing.write_text(original, encoding="utf-8")

            rc, out, err = _run_cli(["scan", str(src), "--report", str(existing)])
            self.assertNotEqual(rc, 0)
            self.assertEqual(err, "")
            self.assertEqual(json.loads(out)["ok"], False)
            self.assertEqual(existing.read_text(encoding="utf-8"), original)

            target = root / "symlink-target.json"
            target.write_text("keep-symlink-target", encoding="utf-8")
            link = root / "report-link.json"
            try:
                os.symlink(target, link)
            except (OSError, NotImplementedError) as exc:
                self.skipTest(f"symlinks unavailable: {exc}")
            rc, out, err = _run_cli(["scan", str(src), "--report", str(link)])
            self.assertNotEqual(rc, 0)
            self.assertEqual(err, "")
            self.assertEqual(json.loads(out)["ok"], False)
            self.assertEqual(target.read_text(encoding="utf-8"), "keep-symlink-target")
            self.assertTrue(link.is_symlink())

    def test_scan_report_rejects_parent_symlink_into_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            src.mkdir()
            (src / "kernel.py").write_text("def unchanged(x):\n    return x\n", encoding="utf-8")
            link_dir = root / "report-parent"
            try:
                os.symlink(src, link_dir, target_is_directory=True)
            except (OSError, NotImplementedError) as exc:
                self.skipTest(f"symlinks unavailable: {exc}")

            report = link_dir / "report.json"
            rc, out, err = _run_cli(["scan", str(src), "--report", str(report)])
            self.assertNotEqual(rc, 0)
            self.assertEqual(err, "")
            self.assertEqual(json.loads(out)["ok"], False)
            self.assertFalse((src / "report.json").exists())

    def test_unsupported_functions_unchanged_and_no_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            src.mkdir()
            mod = src / "unsupported.py"
            original = (
                "async def fetch_value(x):\n"
                "    return await x\n\n"
                "def gen_values(n):\n"
                "    for i in range(n):\n"
                "        yield i\n\n"
                "def try_handler(x):\n"
                "    try:\n"
                "        return int(x)\n"
                "    except ValueError:\n"
                "        return 0\n"
            )
            mod.write_text(original, encoding="utf-8")

            scan(str(src))
            self.assertEqual(mod.read_text(encoding="utf-8"), original)

            rc, out, _ = _run_cli(["scan", str(src), "--report", str(src.parent / "report.json")])
            self.assertEqual(rc, 0)
            self.assertEqual(mod.read_text(encoding="utf-8"), original)

            report = json.loads(out)
            self.assertEqual(report["candidate_count"], 0)
            self.assertEqual(report["modules"], {})

    def test_inspect_missing_or_unreadable_manifest_returns_nonzero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing_dir = root / "missing_build"
            empty_dir = root / "empty_build"
            empty_dir.mkdir()

            rc_missing, _, _ = _run_cli(["inspect", str(missing_dir)])
            self.assertNotEqual(rc_missing, 0)

            rc_empty, _, _ = _run_cli(["inspect", str(empty_dir)])
            self.assertNotEqual(rc_empty, 0)

            corrupt_dir = root / "corrupt_build"
            corrupt_dir.mkdir()
            manifest = corrupt_dir / "manifest.json"
            manifest.write_text("{invalid json", encoding="utf-8")

            rc_corrupt_file, _, _ = _run_cli(["inspect", str(manifest)])
            self.assertNotEqual(rc_corrupt_file, 0)

            rc_corrupt_dir, _, _ = _run_cli(["inspect", str(corrupt_dir)])
            self.assertNotEqual(rc_corrupt_dir, 0)

            if os.name == "posix" and getattr(os, "geteuid", lambda: 0)() != 0:
                manifest.write_text('{"version": 1}', encoding="utf-8")
                os.chmod(manifest, 0o000)
                try:
                    rc_unreadable, _, _ = _run_cli(["inspect", str(manifest)])
                    self.assertNotEqual(rc_unreadable, 0)
                finally:
                    os.chmod(manifest, 0o644)

    @unittest.skipIf(
        _is_linux_x86_64_cpython_gil(),
        "Tests runtime error on non-(Linux x86_64 CPython with GIL) platforms",
    )
    def test_build_raises_runtime_error_on_unsupported_platform(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            out = root / "out"
            src.mkdir()
            (src / "mod.py").write_text(
                "def f(n):\n    return n + 1\n",
                encoding="utf-8",
            )

            with self.assertRaises(RuntimeError):
                build(str(src), str(out))
            self.assertFalse(out.exists())

    @unittest.skipUnless(
        _is_linux_x86_64_cpython_gil(),
        "Platform-specific build validation requires Linux x86_64 CPython with GIL",
    )
    def test_build_without_allow_fallback_refuses_without_side_effects(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            out = root / "out"
            src.mkdir()
            mod = src / "mod.py"
            original = "def add_loop(n):\n    s = 0\n    for i in range(n):\n        s += i\n    return s\n"
            mod.write_text(original, encoding="utf-8")

            rc, _, _ = _run_cli(["build", str(src), "--out", str(out)])
            self.assertNotEqual(rc, 0)
            self.assertFalse(out.exists())
            self.assertEqual(mod.read_text(encoding="utf-8"), original)

    @unittest.skipUnless(
        _is_linux_x86_64_cpython_gil(),
        "Platform-specific build validation requires Linux x86_64 CPython with GIL",
    )
    def test_build_rejects_project_with_symbolic_links(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            out = root / "out"
            src.mkdir()
            target = src / "real.py"
            target.write_text("def f(x):\n    return x\n", encoding="utf-8")
            os.symlink(target, src / "link.py")

            rc, _, _ = _run_cli(["build", str(src), "--out", str(out), "--allow-fallback"])
            self.assertNotEqual(rc, 0)
            self.assertFalse(out.exists())

    @unittest.skipUnless(
        _is_linux_x86_64_cpython_gil(),
        "Platform-specific build validation requires Linux x86_64 CPython with GIL",
    )
    def test_build_never_replaces_existing_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            out = root / "out"
            src.mkdir()
            out.mkdir()
            (src / "mod.py").write_text("def f(x):\n    return x\n", encoding="utf-8")
            keep = out / "keep.txt"
            keep.write_text("do-not-overwrite", encoding="utf-8")

            rc, _, _ = _run_cli(["build", str(src), "--out", str(out), "--allow-fallback"])
            self.assertNotEqual(rc, 0)
            self.assertEqual(keep.read_text(encoding="utf-8"), "do-not-overwrite")

    @unittest.skipUnless(
        _is_linux_x86_64_cpython_gil(),
        "Platform-specific build validation requires Linux x86_64 CPython with GIL",
    )
    def test_build_never_creates_output_within_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            src.mkdir()
            (src / "mod.py").write_text("def f(x):\n    return x\n", encoding="utf-8")
            out_inside = src / "build_out"

            rc, _, _ = _run_cli(["build", str(src), "--out", str(out_inside), "--allow-fallback"])
            self.assertNotEqual(rc, 0)
            self.assertFalse(out_inside.exists())


if __name__ == "__main__":
    unittest.main()
