"""Cross-platform verification & negative-security suite for `nytro.load_verified_bundle`.

Run directly with Python. `NYTRO_TEST_PROOF_DIR` selects a prebuilt `receipt_scan` fixture.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import sysconfig
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
import nytro
from nytro import _bundle

SOURCE = """@verified
def literal(buf: Slice[u8]) -> i64:
    result: i64 = 1
    for i in range(len(buf)):
        if buf[i] < 32:
            result = 0
        if buf[i] == 127:
            result = 0
    return result

@verified
def supplementary(buf: Slice[u8]) -> i64:
    result: i64 = 0
    for i in range(len(buf)):
        if buf[i] >= 240:
            result = 1
    return result
"""


def build_fixture(directory: Path) -> None:
    source = directory / "receipt_scan.py"
    source.write_text(SOURCE, encoding="utf-8")
    py_inc = nytro._python_include_dir() or sysconfig.get_path("include")
    cmd = [
        nytro._bin_path("nytro"),
        "build",
        str(source),
        "--out-dir",
        str(directory),
        "--runtime-lib",
        nytro._runtime_lib_path(),
    ]
    if py_inc:
        cmd.extend(["--python-include", py_inc])
    subprocess.run(cmd, check=True, cwd=directory)
    subprocess.run(
        [nytro._bin_path("nytro"), "bundle", str(source.with_suffix(""))],
        check=True,
    )


HAS_LINUX_PIDFD = _bundle._has_linux_pidfd()


class VerifiedBundle(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.proof = Path(tmp.name)
        if "NYTRO_TEST_PROOF_DIR" in os.environ:
            shutil.copytree(os.environ["NYTRO_TEST_PROOF_DIR"], cls.proof, dirs_exist_ok=True)
        else:
            build_fixture(cls.proof)
        cls.checker = nytro._bin_path("nytro-check")

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        shutil.copytree(self.proof, self.root, dirs_exist_ok=True)
        self.bundle = self.root / "receipt_scan.nytro-bundle.json"
        self.meta = json.loads(self.bundle.read_bytes())

    def rejected(self, **kwargs) -> None:
        with patch("importlib.util.module_from_spec") as create:
            with self.assertRaises(nytro.VerificationError):
                nytro.load_verified_bundle(self.bundle, **kwargs)
            create.assert_not_called()
        self.assertIsNone(sys.modules.get("receipt_scan"))
        self.assertIsNone(sys.modules.get("nytro._bundle.receipt_scan"))

    def test_load_and_reverify(self) -> None:
        module = nytro.load_verified_bundle(self.bundle)
        self.assertEqual(Path(module.__file__), self.root / self.meta["so_filename"])
        self.assertEqual(module.__nytro_manifest__()["pyvir_sha256"], self.meta["pyvir_sha256"])
        self.assertEqual(module.literal(b"hello"), 1)
        self.assertEqual(module.literal(b"hello\x7f"), 0)
        self.assertEqual(module.supplementary(b"x" * 4096), 0)
        self.assertEqual(module.supplementary(b"x" * 4095 + b"\xf0"), 1)
        self.assertIsNone(sys.modules.get("receipt_scan"))
        self.assertIsNone(sys.modules.get("nytro._bundle.receipt_scan"))
        (self.root / self.meta["pyrcert_filename"]).unlink()
        self.rejected()

    def test_portable_subprocess_fallback_path(self) -> None:
        # Exercise portable fallback explicitly even on Linux Python 3.13+.
        with patch.object(_bundle, "_has_linux_pidfd", return_value=False):
            module = nytro.load_verified_bundle(self.bundle)
            self.assertEqual(module.literal(b"ok"), 1)
            self.assertEqual(module.supplementary(b"\xf0"), 1)

    def test_tamper_each_artifact(self) -> None:
        for key in ("so_filename", "pyvir_filename", "pyrcert_filename"):
            with self.subTest(key=key):
                path = self.root / self.meta[key]
                original = path.read_bytes()
                path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
                self.rejected()
                path.write_bytes(original)

    def test_missing_obligation_even_with_updated_hash(self) -> None:
        path = self.root / self.meta["pyrcert_filename"]
        lines = path.read_text(encoding="utf-8").splitlines()
        lines.remove(next(line for line in lines if line.startswith("RULE BOUNDS_REL")))
        idx = next(i for i, line in enumerate(lines) if line.startswith("FUNC literal OBLIGATIONS "))
        count = int(lines[idx].rsplit(" ", 1)[1])
        lines[idx] = f"FUNC literal OBLIGATIONS {count - 1}"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        self.meta["obligations_verified"] -= 1
        self.meta["pyrcert_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.bundle.write_text(json.dumps(self.meta, indent=2), encoding="utf-8")
        self.rejected()

    def test_invalid_bundle(self) -> None:
        self.bundle.unlink()
        self.rejected()
        original = json.dumps(self.meta)
        so_name = self.meta["so_filename"]
        for value in (
            "{",
            "[]",
            '{"module": "other", ' + original[1:],
            original.replace(so_name, "../" + so_name),
            original.replace("receipt_scan", r"receipt\u005fscan"),
        ):
            with self.subTest(value=value[:32]):
                self.bundle.write_text(value, encoding="utf-8")
                self.rejected()

    @unittest.skipIf(os.name == "nt", "symlink creation may require elevated privileges on Windows")
    def test_symlink_rejected(self) -> None:
        path = self.root / self.meta["so_filename"]
        path.unlink()
        path.symlink_to(self.proof / path.name)
        self.rejected()

    def test_manifest_validation_and_private_module_cleanup(self) -> None:
        base_manifest = dict(
            module="receipt_scan",
            functions="literal,supplementary",
            backend="c11",
            pyvir_sha256=self.meta["pyvir_sha256"],
            cert_file=self.meta["pyrcert_filename"],
        )
        path = str(self.root / self.meta["so_filename"])

        # Reject any mutated required field, unknown backend, or wrong __file__
        for field in (*base_manifest, "__file__"):
            candidate = base_manifest.copy()
            module = SimpleNamespace(__file__=path, __nytro_manifest__=lambda c=candidate: c)
            if field == "__file__":
                module.__file__ += ".wrong"
            else:
                candidate[field] = "wrong"

            def publish(spec, m=module):
                sys.modules[spec.name] = m
                return m

            with (
                self.subTest(reject=field),
                patch("importlib.util.module_from_spec", publish),
                patch("importlib.machinery.ExtensionFileLoader.exec_module") as execute,
            ):
                with self.assertRaisesRegex(nytro.VerificationError, "manifest"):
                    nytro.load_verified_bundle(self.bundle)
                execute.assert_called_once_with(module)
                self.assertIsNone(sys.modules.get("nytro._bundle.receipt_scan"))

        # Accept other valid Nytro backends and forward-compatible extra manifest metadata
        for backend in ("rust", "metal", "cuda", "rocm"):
            candidate = dict(base_manifest, backend=backend, abi="abi3")
            module = SimpleNamespace(__file__=path, __nytro_manifest__=lambda c=candidate: c)

            def publish_ok(spec, m=module):
                sys.modules[spec.name] = m
                return m

            with (
                self.subTest(accept_backend=backend),
                patch("importlib.util.module_from_spec", publish_ok),
                patch("importlib.machinery.ExtensionFileLoader.exec_module"),
            ):
                loaded = nytro.load_verified_bundle(self.bundle)
                self.assertIs(loaded, module)
                self.assertIsNone(sys.modules.get("nytro._bundle.receipt_scan"))

    @unittest.skipUnless(HAS_LINUX_PIDFD, "requires Linux pidfd and POSIX_SPAWN_CLOSEFROM")
    def test_pidfd_failure_reaps_child(self) -> None:
        before = set(os.listdir("/proc/self/fd"))
        with patch.object(os, "pidfd_open", side_effect=OSError) as opened:
            self.rejected()
            pid = opened.call_args.args[0]
            with self.assertRaises(ChildProcessError):
                os.waitpid(pid, os.WNOHANG)
        self.assertEqual(set(os.listdir("/proc/self/fd")), before)

    def test_invalid_timeout(self) -> None:
        for value in (0, -1, True, float("nan"), float("inf"), 3_000_000):
            with self.subTest(value=value), self.assertRaises(ValueError):
                nytro.load_verified_bundle(self.bundle, timeout=value)

    def test_checker_failures(self) -> None:
        with patch.object(nytro, "_bin_path", side_effect=FileNotFoundError):
            self.rejected()
        with patch.object(nytro, "_bin_path", return_value=str(self.root / "missing")):
            self.rejected()

    def fake_checker(self, code: str):
        if os.name == "nt":
            script = self.root / "fake_checker.py"
            script.write_text("import os, sys, time\n" + code + "\n", encoding="utf-8")
            wrapper = self.root / "fake_checker.cmd"
            wrapper.write_text(f'@"{sys.executable}" -I "{script}" %*\r\n', encoding="utf-8")
            return patch.object(nytro, "_bin_path", return_value=str(wrapper))
        checker = self.root / "fake"
        checker.write_text(f"#!{sys.executable} -I\nimport os, time\n" + code + "\n", encoding="utf-8")
        checker.chmod(0o700)
        return patch.object(nytro, "_bin_path", return_value=str(checker))

    def test_evidence_and_exit_gate(self) -> None:
        good = subprocess.check_output([self.checker, "--bundle", str(self.bundle)])
        prefix = good.rsplit(b" (", 1)[0]
        obligations = self.meta["obligations_verified"]
        for output in (
            b"",
            good[:-1],
            good + good,
            good + b" ",
            good[:-1] + b"\r\n",
            good.replace(b"witnesses_bound=true", b"witnesses_bound=false"),
            good.replace(b"completeness_audited=true", b"completeness_audited=false"),
            good.replace(b"receipt_scan", b"other"),
            good.replace(b"funcs=2", b"funcs=3"),
            good.replace(
                f"obligations={obligations}".encode(),
                f"obligations={obligations + 1}".encode(),
            ),
            good.replace(self.meta["so_sha256"][:12].encode(), b"0" * 12),
            good.replace(self.meta["pyvir_sha256"][:12].encode(), b"0" * 12),
            *(
                prefix + b" (" + s + b" us)\n"
                for s in (b"1.5", b"-1", b"", b"NaN", b"\xff", b"1" * 21, b"18446744073709551616")
            ),
        ):
            self.assertNotEqual(output, good)
            with self.subTest(output=output), self.fake_checker(f"os.write(1, {output!r})"):
                self.rejected()
        tails = ["os._exit(1)", "os.write(2, b'extra')"]
        if os.name != "nt":
            tails.append("os.kill(os.getpid(), 9)")
        for tail in tails:
            with self.subTest(tail=tail), self.fake_checker(f"os.write(1, {good!r})\n{tail}"):
                self.rejected()

    def test_timeout_and_flood_cleanup(self) -> None:
        has_proc_fd = os.path.isdir("/proc/self/fd")
        for code in ("time.sleep(5)", "os.write(1, b'x' * 131072)"):
            with self.subTest(code=code), self.fake_checker(
                f"open({str(self.root / 'pid')!r}, 'w').write(str(os.getpid()))\n{code}"
            ):
                before = set(os.listdir("/proc/self/fd")) if has_proc_fd else None
                start = time.monotonic()
                self.rejected(timeout=0.5)
                self.assertLess(time.monotonic() - start, 2.5)
                if os.name != "nt" and (self.root / "pid").exists():
                    pid = int((self.root / "pid").read_text(encoding="utf-8"))
                    with self.assertRaises(ChildProcessError):
                        os.waitpid(pid, os.WNOHANG)
                if before is not None:
                    self.assertEqual(set(os.listdir("/proc/self/fd")), before)


if __name__ == "__main__":
    unittest.main()
