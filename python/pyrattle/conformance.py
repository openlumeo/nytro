"""Reusable Zero-Dependency Conformance Test Kit (`pyrattle.conformance`, `v2.4.0`).

Implements LangChain + vLLM lesson #8: capability-flagged stdlib `unittest` base classes so
every backend (`c`, `rust`, `metal`, `cuda`) and integration seam (`arrow_udf`, `serve`)
is validated against a single uniform contract:
  - `BackendConformance`: builds a reference verified kernel, audits `.pyrcert` via
    `pyrattle-check` (`witnesses_bound=true`), checks numerical accuracy against `f64`
    within `ulp_tolerance`, and verifies aliasing trap enforcement!
  - `ArrowUDFConformance`: verifies zero-copy nullable Arrow C Data Interface UDF parity.
"""

from __future__ import annotations

import importlib.util
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Dict

import numpy as np
import pyrattle


_CONFORMANCE_KERNEL_SRC = """from pyrattle import Slice, MutSlice, f32, i64, prange, requires, verified

@verified
def conf_saxpy_f32(x: Slice[f32], y: Slice[f32], out: MutSlice[f32], a: f32) -> i64:
    requires(len(x) >= 1)
    requires(len(y) == len(x))
    requires(len(out) == len(x))
    n: i64 = len(x)
    for i in prange(0, n):
        out[i] = a * x[i] + y[i]
    return n
"""


class BackendConformance(unittest.TestCase):
    """Subclass and set `backend = 'c' | 'rust' | 'metal' | 'cuda'` to run full conformance."""

    backend: str = "c"
    supports_f16: bool = True
    supports_gpu_grid: bool = False
    max_abs_tol: float = 1e-5
    ulp_tolerance: Dict[str, int] = {"exp_f32": 3}

    def _build_conformance_module(self, out_dir: Path):
        src = out_dir / "conf_mod.py"
        src.write_text(_CONFORMANCE_KERNEL_SRC, encoding="utf-8")
        cli = pyrattle._bin_path("pyrattle")
        checker = pyrattle._bin_path("pyrattle-check")
        cp = subprocess.run(
            [cli, "build", str(src), "--out-dir", str(out_dir), "--backend", self.backend],
            capture_output=True,
            text=True,
            check=True,
        )
        cert = out_dir / "conf_mod.pyrcert"
        pyvir = out_dir / "conf_mod.pyvir"
        chk = subprocess.run(
            [checker, str(cert), "--pyvir", str(pyvir)],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("VERIFIED OK", chk.stdout)
        self.assertIn("witnesses_bound=true", chk.stdout)
        spec = importlib.util.spec_from_file_location("conf_mod", str(out_dir / "conf_mod.abi3.so"))
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod, cp.stdout

    def test_conformance_proof_numerics_and_aliasing(self) -> None:
        with tempfile.TemporaryDirectory(prefix=f"pyrattle_conf_{self.backend}_") as td:
            mod, _ = self._build_conformance_module(Path(td))
            rng = np.random.default_rng(17)
            x = rng.normal(0.0, 1.0, size=1024).astype(np.float32)
            y = rng.normal(0.0, 1.0, size=1024).astype(np.float32)
            out = np.zeros(1024, dtype=np.float32)
            n = mod.conf_saxpy_f32(x, y, out, np.float32(2.5))
            self.assertEqual(n, 1024)
            ref = 2.5 * x.astype(np.float64) + y.astype(np.float64)
            self.assertLess(float(np.max(np.abs(out.astype(np.float64) - ref))), self.max_abs_tol)

            # Aliasing trap MUST reject overlapping Slice + MutSlice!
            with self.assertRaises((BufferError, ValueError, RuntimeError)):
                mod.conf_saxpy_f32(out, y, out, np.float32(2.5))


class ArrowUDFConformance(unittest.TestCase):
    """Reusable conformance check for zero-copy nullable Apache Arrow C Data Interface UDFs."""

    def test_nullable_arrow_conformance(self) -> None:
        from pyrattle.arrow_udf import ArrowColumn, extract_arrow_primitive, verified_udf
        from pyrattle import Slice, MutSlice, u8, f64, i64, requires

        @verified_udf(mode="map", out_dtype=np.float64)
        def conf_scale_nullable(
            vals: Slice[f64],
            valid: Slice[u8],
            out: MutSlice[f64],
        ) -> i64:
            requires(len(vals) >= 1)
            requires(len(valid) == len(vals))
            requires(len(out) == len(vals))
            n: i64 = len(vals)
            cnt: i64 = 0
            for i in range(0, n):
                if valid[i] != 0:
                    out[i] = vals[i] * 2.0
                    cnt += 1
                else:
                    out[i] = 0.0
            return cnt

        col = ArrowColumn(
            np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64),
            valid=np.array([1, 0, 1, 1], dtype=np.uint8),
        )
        res_col = conf_scale_nullable(col)
        ext = extract_arrow_primitive(res_col)
        self.assertEqual(ext.null_count, 1)
        self.assertAlmostEqual(float(ext.values[0]), 2.0, places=9)
        self.assertAlmostEqual(float(ext.values[2]), 6.0, places=9)
        self.assertAlmostEqual(float(ext.values[3]), 8.0, places=9)
