from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nytro_client


STAGE = Path(__file__).resolve().parent.parent
PROOF = STAGE / "proof"
BUNDLE = PROOF / "receipt_scan.nytro-bundle.json"


class StandaloneClientTests(unittest.TestCase):
    def test_python_loader_valid_bundle_and_kernel_results(self):
        module = nytro_client.load_verified_bundle(BUNDLE)
        self.assertEqual(module.__nytro_manifest__()["module"], "receipt_scan")
        self.assertEqual(module.literal(b"hello"), 1)
        self.assertEqual(module.literal(b"\x7f"), 0)
        self.assertEqual(module.supplementary(b"x" * 4096), 0)
        self.assertEqual(module.supplementary(b"x" * 4095 + b"\xf0"), 1)

    def test_native_launcher_matches_python_loader(self):
        python_verifier = nytro_client._verifier(False, False)
        native_verifier = nytro_client._verifier(False, True)
        lean_verifier = nytro_client._verifier(True, False)
        native_lean_verifier = nytro_client._verifier(True, True)
        self.assertIsNot(python_verifier, native_verifier)
        self.assertIsNot(lean_verifier, native_lean_verifier)
        original_python_run = python_verifier._run_checker
        native_run = native_verifier._run_checker
        self.assertTrue(callable(native_run))
        self.assertIs(python_verifier._run_checker, original_python_run)
        self.assertIsNot(python_verifier._run_checker, native_run)
        self.assertTrue(callable(lean_verifier._run_checker))
        self.assertTrue(callable(native_lean_verifier._run_checker))
        python_module = nytro_client.load_verified_bundle(BUNDLE)
        native_module = nytro_client.load_verified_bundle(BUNDLE, native=True)
        self.assertEqual(native_module.__nytro_manifest__(), python_module.__nytro_manifest__())
        cases = (b"", b"x", b"x" * 4096, b"x" * 4095 + b"\xf0", b"\x7f", b"\x80")
        for value in cases:
            self.assertEqual(native_module.literal(value), python_module.literal(value))
            self.assertEqual(native_module.supplementary(value), python_module.supplementary(value))

    def test_lean_and_combined_modes(self):
        reference = nytro_client.load_verified_bundle(BUNDLE)
        for native, lean in ((False, True), (True, True)):
            module = nytro_client.load_verified_bundle(BUNDLE, native=native, lean=lean)
            self.assertEqual(module.__nytro_manifest__(), reference.__nytro_manifest__())
            self.assertEqual(module.literal(b"hello"), reference.literal(b"hello"))
            self.assertEqual(module.supplementary(b"x" * 4095 + b"\xf0"),
                             reference.supplementary(b"x" * 4095 + b"\xf0"))

    def test_concurrent_calls_share_publication_lock(self):
        def load_one(index):
            return nytro_client.load_verified_bundle(
                BUNDLE, native=index % 2 == 1, lean=index % 3 == 1
            ).__nytro_manifest__()
        with ThreadPoolExecutor(max_workers=8) as pool:
            manifests = list(pool.map(load_one, range(24)))
        self.assertTrue(all(item == manifests[0] for item in manifests))
        for verifier in nytro_client._MODULES.values():
            self.assertIs(verifier._LOAD_LOCK, nytro_client._LOCK)

    def test_bad_timeout_and_native_flag(self):
        for value in (0, -1, float("inf"), float("nan"), 2147484, True, "2"):
            with self.subTest(timeout=value), self.assertRaises((ValueError, TypeError)):
                nytro_client.load_verified_bundle(BUNDLE, timeout=value)
        with self.assertRaises(TypeError):
            nytro_client.load_verified_bundle(BUNDLE, native=1)

    def test_modified_artifact_is_rejected_before_native_load(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for item in PROOF.iterdir():
                if item.is_file():
                    (root / item.name).write_bytes(item.read_bytes())
            so = root / "receipt_scan.abi3.so"
            content = bytearray(so.read_bytes())
            content[len(content) // 2] ^= 1
            so.write_bytes(content)
            with self.assertRaises(Exception):
                nytro_client.load_verified_bundle(root / BUNDLE.name, native=True)

    def test_cli_success_and_failure(self):
        base = [sys.executable, "-I", "-S", "-B", "-c",
                "import sys;sys.path.insert(0,sys.argv[1]);import nytro_client;"
                "raise SystemExit(nytro_client.main(sys.argv[2:]))",
                str(Path(__file__).resolve().parent)]
        good = subprocess.run(base + [str(BUNDLE)], text=True, capture_output=True, timeout=5)
        self.assertEqual(good.returncode, 0, good.stderr)
        self.assertIn("receipt_scan", good.stdout)
        lean = subprocess.run(base + ["--lean", str(BUNDLE)], text=True,
                              capture_output=True, timeout=5)
        self.assertEqual(lean.returncode, 0, lean.stderr)
        native_lean = subprocess.run(base + ["--lean", "--native", str(BUNDLE)],
                                     text=True, capture_output=True, timeout=5)
        self.assertEqual(native_lean.returncode, 0, native_lean.stderr)
        help_run = subprocess.run(base + ["--help"], text=True,
                                  capture_output=True, timeout=5)
        self.assertEqual(help_run.returncode, 0)
        self.assertIn("--lean", help_run.stdout)
        bad = subprocess.run(base + [str(BUNDLE.parent / "missing.json")],
                             text=True, capture_output=True, timeout=5)
        self.assertEqual(bad.returncode, 1)
        self.assertIn("rejected", bad.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
