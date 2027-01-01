#!/usr/bin/env python3
"""End-to-End Self-Contained Release Wheel Verification Suite (Priority #5 / v0.8.0).

Proves:
1. `scripts/build_wheel.py` builds a PEP 427 self-contained platform wheel containing
   `nytro`, `nytro-check`, `nytro-mcp`, and `libnytro_runtime.a` plus valid
   `METADATA`, `WHEEL`, `entry_points.txt`, `RECORD` SHA-256 hashes, POSIX `+x` modes,
   and `dist/SHA256SUMS.txt`.
2. Installing that wheel offline (`pip install --no-deps --no-index`) into a brand-new
   isolated virtual environment in `/tmp` works with ZERO access to the repo checkout,
   ZERO `sys.path` repo entries, and ZERO `NYTRO_*` overrides.
3. From `cwd=/tmp`, the installed wheel:
   - resolves all 3 Rust binaries + `libnytro_runtime.a` strictly from `site-packages/nytro/_bin/`,
   - compiles & executes `@verified` `f32` kernels with auto-discovered `@verified` helpers,
   - compiles & executes `@verified` native 2D `Slice2D[f64]`/`MutSlice2D[f64]` kernels over
     zero-copy 2D DLPack capsules (including Active Borrow Registry aliasing trap!),
   - rejects buggy OOB `@verified` functions with `VerificationError`,
   - runs all 3 installed console entrypoints (`nytro`, `nytro-check`, `nytro-mcp`)
     directly from `<venv>/bin/` with zero manual `--runtime-lib` / `--python-include` flags!
"""

from __future__ import annotations

import base64
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST_DIR = ROOT / "dist"
BUILD_WHEEL = ROOT / "scripts" / "build_wheel.py"


def pick_venv_python() -> str:
    """Choose a Python interpreter with `venv` + `pip` available offline."""
    candidates = []
    if sys.version_info >= (3, 10):
        candidates.append(sys.executable)
    for extra in ("/opt/homebrew/bin/python3.11", "/opt/homebrew/bin/python3.12", shutil.which("python3.11")):
        if extra and os.path.isfile(extra) and extra not in candidates:
            candidates.append(extra)
    if sys.executable not in candidates:
        candidates.append(sys.executable)

    for py in candidates:
        chk = subprocess.run(
            [py, "-c", "import venv, ensurepip"],
            capture_output=True,
            text=True,
        )
        if chk.returncode == 0:
            return py
    raise RuntimeError(f"No Python with venv+ensurepip found among: {candidates}")


def verify_wheel_archive(wheel_path: Path) -> None:
    print(f"=== 1. PEP 427 Wheel Integrity, RECORD SHA-256 & POSIX Permissions Audit ===")
    sums_path = DIST_DIR / "SHA256SUMS.txt"
    assert sums_path.is_file(), f"Missing {sums_path}"
    sums_line = sums_path.read_text(encoding="utf-8").strip()
    wheel_bytes = wheel_path.read_bytes()
    actual_sha = hashlib.sha256(wheel_bytes).hexdigest()
    assert sums_line == f"{actual_sha}  {wheel_path.name}", f"SHA256SUMS mismatch: {sums_line}"
    assert len(wheel_bytes) < 8_000_000, f"Wheel bloated beyond 8.0 MB: {len(wheel_bytes)} bytes"
    print(
        f"  [PASS] dist/SHA256SUMS.txt verified ({actual_sha[:16]}.. -> {wheel_path.name}, "
        f"{len(wheel_bytes) / (1024 * 1024):.2f} MiB < 8.0 MB target)"
    )

    with zipfile.ZipFile(wheel_path, "r") as zf:
        names = set(zf.namelist())
        record_candidates = [n for n in names if n.endswith(".dist-info/RECORD")]
        assert len(record_candidates) == 1
        record_name = record_candidates[0]
        dist_info = record_name.rsplit("/", 1)[0]

        wheel_meta = zf.read(f"{dist_info}/WHEEL").decode("utf-8")
        assert "Root-Is-Purelib: false" in wheel_meta
        assert "Tag: py3-none-" in wheel_meta

        ep_text = zf.read(f"{dist_info}/entry_points.txt").decode("utf-8")
        for script in ("nytro =", "nytro-check =", "nytro-mcp =", "nytro-serve ="):
            assert script in ep_text, f"Missing console script {script}"

        # Check all bundled native binaries and executable modes
        for exe in ("nytro/_bin/nytro", "nytro/_bin/nytro-check", "nytro/_bin/nytro-mcp"):
            assert exe in names, f"Missing bundled binary {exe}"
            info = zf.getinfo(exe)
            mode = (info.external_attr >> 16) & 0o777
            assert mode & 0o111 == 0o111, f"{exe} missing executable bits: {oct(mode)}"
        assert "nytro/_bin/libnytro_runtime.a" in names
        assert "nytro/arrow_udf.py" in names
        assert "nytro/autograd.py" in names
        assert "nytro/ci_tools.py" in names
        assert "nytro/doctor.py" in names
        assert "nytro/fix.py" in names
        assert "nytro/hf_patch.py" in names
        assert "nytro/kernel_table.py" in names
        assert "nytro/repair_hooks.py" in names
        assert "nytro/proof_events.py" in names
        assert "nytro/conformance.py" in names
        assert "nytro/translation_validation.py" in names
        assert "nytro/stdlib/__init__.py" in names
        assert "nytro/stdlib/ml.py" in names
        assert "nytro/stdlib/finance.py" in names
        assert "nytro/stdlib/codecs.py" in names
        assert "nytro/stdlib/data.py" in names
        assert "nytro/stdlib/vision.py" in names
        assert "nytro/stdlib/serving.py" in names
        assert "nytro/stdlib/reduce.py" in names
        assert "nytro/stdlib/jsonfmt.py" in names
        assert "nytro/stdlib/gguf.py" in names
        assert f"{dist_info}/licenses/LICENSE" in names
        assert "nytro/torch_bridge.py" in names
        assert "nytro/torch_nn.py" in names
        assert "nytro/serve.py" in names
        assert "nytro/llm/__init__.py" in names
        assert "nytro/llm/verified_llama.py" in names
        assert "nytro/llm/gguf_loader.py" in names
        assert "nytro/llm/speculative.py" in names
        assert "nytro/llm/ml_llama3_verified.py" in names
        assert "nytro/llm/engine.py" in names

        # Independently verify every SHA-256 entry in PEP 427 RECORD
        rec_lines = [ln for ln in zf.read(record_name).decode("utf-8").splitlines() if ln.strip()]
        seen_in_record = set()
        for ln in rec_lines:
            arc, h, sz = ln.split(",")
            seen_in_record.add(arc)
            if arc == record_name:
                assert h == "" and sz == ""
                continue
            data = zf.read(arc)
            expected_b64 = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
            assert h == f"sha256={expected_b64}", f"RECORD hash mismatch for {arc}"
            assert int(sz) == len(data), f"RECORD size mismatch for {arc}"
        assert seen_in_record == names, "RECORD file list does not match archive entries!"
        print(
            f"  [PASS] All {len(names)} archive entries verified against PEP 427 RECORD "
            f"(3 executable Rust bins + libnytro_runtime.a + console_scripts)"
        )


STANDALONE_SCRIPT = r'''
import array
import ctypes
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

repo_root = os.environ["FORBIDDEN_REPO_ROOT"]
venv_root = os.environ["EXPECTED_VENV_ROOT"]
tmp_dir = Path(os.environ["STANDALONE_TMP_DIR"])

# 0. Confirm ZERO rustc/rustup/cargo is available on PATH (true zero-rustc end-user machine!)
assert shutil.which("rustc") is None, f"Expected zero-rustc environment, found {shutil.which('rustc')}"
print("  [PASS] Confirmed ZERO `rustc` on PATH (pure Python + system cc/clang machine!)")

# 1. Confirm ZERO repo leakage
for p in sys.path:
    if p and os.path.abspath(p).startswith(os.path.abspath(repo_root)):
        raise AssertionError(f"Repo path leaked onto sys.path: {p}")

import nytro
from nytro import (
    MutSlice,
    MutSlice2D,
    Slice,
    Slice2D,
    VerificationError,
    cols,
    ensures,
    f32,
    f64,
    i64,
    prange,
    requires,
    rows,
    verified,
)

pkg_file = os.path.realpath(nytro.__file__)
venv_real = os.path.realpath(venv_root)
assert pkg_file.startswith(venv_real), f"nytro imported outside venv: {pkg_file}"
assert nytro.__version__ == "4.5.0"
assert nytro.STABILITY_TIERS.get("kernel_table") == "stable"
assert nytro.STABILITY_TIERS.get("repair_hooks") == "stable"
assert callable(nytro.batch_invariant)
assert callable(nytro.compute_jit_cache_key)
from nytro import (
    f16, i8, sin, cos, invariant, decreases, Tuple, doctor, patch_huggingface,
    explain_source, fix_source, verified_udf, verified_struct, LocalArray, local_array, u32, ushr,
    popcount, ctz, bitrev, finite,
)
assert callable(f16) and callable(i8) and callable(sin) and callable(cos) and callable(invariant) and callable(decreases)
assert callable(doctor) and callable(patch_huggingface) and callable(explain_source) and callable(fix_source) and Tuple is not None
assert callable(verified_udf) and callable(verified_struct) and callable(local_array) and callable(u32) and callable(ushr) and callable(popcount) and callable(ctz) and callable(bitrev) and callable(finite) and LocalArray is not None
import nytro.arrow_udf as _audf
assert os.path.realpath(_audf.__file__).startswith(venv_real), f"arrow_udf outside venv: {_audf.__file__}"
import nytro.stdlib as _pstd
assert os.path.realpath(_pstd.__file__).startswith(venv_real), f"stdlib outside venv: {_pstd.__file__}"
assert set(_pstd.catalog().keys()) == {"byteops", "ml", "finance", "risk", "codecs", "data", "stats", "audio", "vision", "serving", "reduce", "jsonfmt", "gguf", "graph", "text", "gpu_ops", "mxfp"}
import nytro.torch_bridge as _tb
assert os.path.realpath(_tb.__file__).startswith(venv_real), f"torch_bridge outside venv: {_tb.__file__}"
import nytro.llm as _pllm
assert os.path.realpath(_pllm.__file__).startswith(venv_real), f"nytro.llm outside venv: {_pllm.__file__}"
assert (Path(_pllm.__file__).parent / "ml_llama3_verified.py").is_file()
assert callable(nytro.metal_batch) and callable(nytro.metal_pin) and callable(nytro.aligned_empty)
try:
    import numpy as _np
    _a = nytro.aligned_empty((3, 5), "float32")
    assert _a.shape == (3, 5) and _a.ctypes.data % 16384 == 0
    with nytro.metal_batch():
        pass
except ImportError:
    pass

for bname in ("nytro", "nytro-check", "nytro-mcp"):
    bp = os.path.realpath(nytro._bin_path(bname))
    assert bp.startswith(venv_real) and os.access(bp, os.X_OK), f"Bad bundled bin {bname}: {bp}"
rt = os.path.realpath(nytro._runtime_lib_path())
assert rt.startswith(venv_real) and os.path.isfile(rt), f"Bad bundled runtime: {rt}"
print(f"  [PASS] Standalone import resolved inside venv site-packages: {pkg_file}")

# 2. Live `@verified` f32 kernel + auto-discovered `@verified` helper (zero NumPy!)
@verified
def relu_f32(v: f32) -> f32:
    if v < f32(0.0):
        return f32(0.0)
    return v

@verified
def scale_relu_f32(x: Slice[f32], out: MutSlice[f32], gain: f32) -> i64:
    requires(len(x) >= 1)
    requires(len(out) == len(x))
    requires(gain > 0.0)
    ensures(result >= 1)
    for i in prange(0, len(x)):
        out[i] = relu_f32(x[i]) * gain
    return len(x)

x_arr = array.array("f", [-3.0, 0.0, 2.0, 4.0])
o_arr = array.array("f", [0.0, 0.0, 0.0, 0.0])
cnt = scale_relu_f32(x_arr, o_arr, 2.5)
assert cnt == 4, f"unexpected cnt={cnt}"
assert [round(v, 3) for v in o_arr] == [0.0, 0.0, 5.0, 10.0], f"unexpected out={list(o_arr)}"
assert nytro.manifest(scale_relu_f32)["backend"] == "c11"
chk = nytro.verify_certificate(scale_relu_f32)
assert "witnesses_bound=true" in chk and "completeness_audited=true" in chk
print(f"  [PASS] Standalone zero-rustc `@verified` [c11] + auto-helper f32 kernel ran: {chk}")

# 3. Live `@verified` native 2D Slice2D/MutSlice2D via pure-stdlib ctypes DLPack2D capsule!
class DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]

class DLDataType(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]

class DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", DLDevice),
        ("ndim", ctypes.c_int32),
        ("dtype", DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]

class DLManagedTensor(ctypes.Structure):
    _fields_ = [
        ("dl_tensor", DLTensor),
        ("manager_ctx", ctypes.c_void_p),
        ("deleter", ctypes.c_void_p),
    ]

_PyCapsule_New = ctypes.pythonapi.PyCapsule_New
_PyCapsule_New.restype = ctypes.py_object
_PyCapsule_New.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]

class StdlibDLPack2D:
    def __init__(self, buf: array.array, r: int, c: int):
        self.buf = buf
        self.shape_arr = (ctypes.c_int64 * 2)(r, c)
        self.strides_arr = (ctypes.c_int64 * 2)(c, 1)
        addr, _ = buf.buffer_info()
        self.mt = DLManagedTensor(
            DLTensor(
                ctypes.c_void_p(addr),
                DLDevice(1, 0),
                2,
                DLDataType(2, 64, 1),
                self.shape_arr,
                self.strides_arr,
                0,
            ),
            None,
            None,
        )

    def __dlpack__(self, stream=None):
        return _PyCapsule_New(ctypes.byref(self.mt), b"dltensor", None)

@verified
def mat_add_2d(a: Slice2D[f64], b: Slice2D[f64], out: MutSlice2D[f64]) -> i64:
    requires(rows(a) >= 1)
    requires(rows(a) <= 65536)
    requires(cols(a) >= 1)
    requires(cols(a) <= 65536)
    requires(rows(b) == rows(a))
    requires(cols(b) == cols(a))
    requires(rows(out) == rows(a))
    requires(cols(out) == cols(a))
    ensures(result >= 1)
    for i in range(0, rows(a)):
        for j in range(0, cols(a)):
            out[i, j] = a[i, j] + b[i, j]
    return rows(a) * cols(a)

a_buf = array.array("d", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
b_buf = array.array("d", [10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
o_buf = array.array("d", [0.0] * 6)
n_el = mat_add_2d(StdlibDLPack2D(a_buf, 2, 3), StdlibDLPack2D(b_buf, 2, 3), StdlibDLPack2D(o_buf, 2, 3))
assert n_el == 6 and list(o_buf) == [11.0, 22.0, 33.0, 44.0, 55.0, 66.0]

# Active Borrow Registry MUST still trap 2D read+write aliasing inside installed wheel!
try:
    mat_add_2d(StdlibDLPack2D(a_buf, 2, 3), StdlibDLPack2D(b_buf, 2, 3), StdlibDLPack2D(a_buf, 2, 3))
    raise AssertionError("Aliased 2D DLPack call should have trapped!")
except ValueError as e:
    assert "aliasing" in str(e).lower() or "borrow" in str(e).lower()
print("  [PASS] Standalone 2D Slice2D/MutSlice2D via DLPack + Borrow Registry trap verified!")

# 4. Negative check: buggy OOB `@verified` rejected cold
try:
    @verified
    def oob_bad(a: Slice[f64]) -> f64:
        requires(len(a) >= 1)
        s: f64 = 0.0
        for i in range(0, len(a)):
            s += a[i + 1]
        return s
    raise AssertionError("Expected VerificationError!")
except VerificationError as e:
    assert "out-of-bounds" in str(e).lower(), f"unexpected VerificationError: {e}"
    print(f"  [PASS] Standalone buggy kernel rejected cold: [{e.code}] {e}")

# 5. Installed console scripts (`<venv>/bin/nytro`, `nytro-check`, `nytro-mcp`)
venv_bin = Path(venv_root) / "bin"
cli_src = tmp_dir / "standalone_cli_mod.py"
cli_src.write_text(
    "@verified\n"
    "def dot_f64(a: Slice[f64], b: Slice[f64]) -> f64:\n"
    "    requires(len(a) >= 1)\n"
    "    requires(len(b) == len(a))\n"
    "    s: f64 = 0.0\n"
    "    for i in range(0, len(a)):\n"
    "        s += a[i] * b[i]\n"
    "    return s\n",
    encoding="utf-8",
)
cli_out = tmp_dir / "cli_out"
# Notice: NO `--runtime-lib` and NO `--python-include` passed! Auto-discovered from wheel `_bin/`!
r_build = subprocess.run(
    [str(venv_bin / "nytro"), "build", str(cli_src), "--out-dir", str(cli_out)],
    cwd=str(tmp_dir),
    capture_output=True,
    text=True,
    check=True,
)
assert (cli_out / "standalone_cli_mod.abi3.so").is_file()
r_chk = subprocess.run(
    [
        str(venv_bin / "nytro-check"),
        str(cli_out / "standalone_cli_mod.pyrcert"),
        "--pyvir",
        str(cli_out / "standalone_cli_mod.pyvir"),
    ],
    cwd=str(tmp_dir),
    capture_output=True,
    text=True,
    check=True,
)
assert "witnesses_bound=true" in r_chk.stdout

mcp_req = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}) + "\n"
r_mcp = subprocess.run(
    [str(venv_bin / "nytro-mcp")],
    input=mcp_req,
    cwd=str(tmp_dir),
    capture_output=True,
    text=True,
    check=True,
)
mcp_info = json.loads(r_mcp.stdout.strip())["result"]["serverInfo"]
assert mcp_info["name"] == "nytro-mcp" and mcp_info["version"] == "4.5.0"
r_doc = subprocess.run(
    [str(venv_bin / "nytro"), "doctor", "--no-self-test", "--json"],
    cwd=str(tmp_dir),
    capture_output=True,
    text=True,
    check=True,
)
doc_info = json.loads(r_doc.stdout)
assert doc_info["healthy"] is True and doc_info["version"] == "4.5.0", f"Unexpected doctor output: {doc_info}"
r_srv = subprocess.run(
    [str(venv_bin / "nytro-serve"), "--help"],
    cwd=str(tmp_dir),
    capture_output=True,
    text=True,
    check=True,
)
assert "--port" in r_srv.stdout and "--slots" in r_srv.stdout
print(
    f"  [PASS] Installed console scripts verified from /tmp (zero rustc): "
    f"`nytro build` (zero flags), `nytro doctor` (HEALTHY), `nytro-check` (bound), "
    f"`nytro-mcp` (v{mcp_info['version']}), `nytro-serve --help`"
)
'''


def main() -> None:
    # 1. Build self-contained wheel (using already-built release binaries)
    subprocess.run(
        [sys.executable, str(BUILD_WHEEL), "--skip-cargo", "--out-dir", str(DIST_DIR)],
        check=True,
    )
    import re as _re
    wheels = sorted(DIST_DIR.glob("nytro-*.whl"), key=lambda p: [int(x) for x in _re.findall(r"\d+", p.name)])
    assert wheels, f"No wheel produced in {DIST_DIR}"
    wheel_path = wheels[-1]

    verify_wheel_archive(wheel_path)

    # 2. Install into brand-new isolated `/tmp` venv & execute standalone
    print("\n=== 2. Isolated `/tmp` Venv Install & 100% Standalone Verification ===")
    venv_py_host = pick_venv_python()
    with tempfile.TemporaryDirectory(prefix="nytro_wheel_test_") as td:
        tmp_path = Path(td)
        venv_dir = tmp_path / "venv"
        print(f"  Creating isolated venv with {venv_py_host} at {venv_dir}")
        subprocess.run([venv_py_host, "-m", "venv", str(venv_dir)], check=True)
        venv_py = venv_dir / "bin" / "python"

        subprocess.run(
            [
                str(venv_py),
                "-m",
                "pip",
                "install",
                "--no-deps",
                "--no-index",
                "--force-reinstall",
                str(wheel_path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        print(f"  [PASS] Offline `pip install --no-deps --no-index {wheel_path.name}` succeeded")

        # Build completely clean environment with ZERO repo paths AND ZERO rustc on PATH!
        raw_path_entries = os.environ.get("PATH", "/usr/bin:/bin").split(os.pathsep)
        no_rust_path = [
            p for p in raw_path_entries
            if p and not os.path.isfile(os.path.join(p, "rustc"))
        ]
        clean_env = {
            "PATH": os.pathsep.join([str(venv_dir / "bin"), *no_rust_path]),
            "HOME": str(tmp_path),
            "NYTRO_CACHE_DIR": str(tmp_path / "jit_cache"),
            "FORBIDDEN_REPO_ROOT": str(ROOT),
            "EXPECTED_VENV_ROOT": str(venv_dir),
            "STANDALONE_TMP_DIR": str(tmp_path),
        }
        # Preserve only C compiler/SDK env vars (deliberately NO RUSTUP_HOME / CARGO_HOME!)
        for keep in ("SDKROOT", "DEVELOPER_DIR", "CC", "TMPDIR", "USER"):
            if keep in os.environ:
                clean_env[keep] = os.environ[keep]

        script_file = tmp_path / "verify_standalone.py"
        script_file.write_text(STANDALONE_SCRIPT, encoding="utf-8")

        res = subprocess.run(
            [str(venv_py), str(script_file)],
            cwd=str(tmp_path),
            env=clean_env,
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            print("STDOUT:\n" + res.stdout)
            print("STDERR:\n" + res.stderr)
            raise SystemExit(res.returncode)
        print(res.stdout.strip())

    print("\nALL V2.8.0 ZERO-RUSTC SELF-CONTAINED WHEEL & STANDALONE INSTALL TESTS PASSED!")


if __name__ == "__main__":
    main()
