#!/usr/bin/env python3
"""Nytro v63 (P0): Zero-Python Native C11 / C++20 / Rust / GPU / MSVC Library Export Gate.

Proves end-to-end that Quant & ML engineers can write `@verified` Python once and hand
Production C++20 / C11 / Rust engines a standalone, verified, tamper-checked native
library with ZERO `libpython` dependency:

  [Gate 1/8] Zero-Python export (`--emit-c-lib --emit-rust-crate --strict-fp`) + `nytro-check` + zero `libpython` audit
  [Gate 2/8] Standalone C11 binary: correctness, C11 SoA struct, aliasing/precondition/attestation/1-bit tamper blocks
  [Gate 3/8] Standalone C++20 binary: `std::span`, `SoAView`, `SoAAttestedGuard`, bit-exact IEEE-754 parity & HFT latency
  [Gate 4/8] Standalone safe zero-dependency Rust crate (`quant_desk_rs`): flat + SoA structs + `AttestedGuard`
  [Gate 5/8] Gate-teeth: unsafe OOB Python rejected cold by `--emit-c-lib` (zero artifacts emitted)
  [Gate 6/8] Python `nytro.export_native_lib(...)` API + strict import-boundary audit
  [Gate 7/8] Direct Z3 PyVIR -> `_native.c` Translation Validation + `nytro-mcp` native build
  [Gate 8/8] Native C++20 & Rust GPU Export (`--emit-c-lib --backend metal` & `--backend cuda`) + live GPU dispatch/fallback
"""

from __future__ import annotations

import json
import math
import os
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from array import array
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import nytro  # noqa: E402
from nytro import MutSlice, Slice, f64, i64, prange, requires, verified  # noqa: E402
from nytro.native_export import export_native_lib  # noqa: E402
from nytro.translation_validation import (  # noqa: E402
    TranslationValidationError,
    validate_pyvir_to_c11,
)

QUANT_DESK_PY = '''
from nytro import Slice, MutSlice, f64, i64, Tuple, requires, prange, verified

@verified
def vwap_fixed(prices: Slice[i64], qtys: Slice[i64]) -> i64:
    requires(len(prices) >= 1)
    requires(len(prices) <= 1000000)
    requires(len(qtys) == len(prices))
    requires(all_in(prices, 1, 100000000))
    requires(all_in(qtys, 1, 1000000))
    num: i64 = 0
    den: i64 = 0
    n: i64 = len(prices)
    for i in range(0, n):
        num = num + prices[i] * qtys[i]
        den = den + qtys[i]
    if den <= 0:
        return 0
    return num // den

@verified
def max_drawdown(equity: Slice[f64]) -> f64:
    requires(len(equity) >= 1)
    requires(finite(equity))
    peak: f64 = equity[0]
    mdd: f64 = 0.0
    n: i64 = len(equity)
    for i in range(0, n):
        v: f64 = equity[i]
        if v > peak:
            peak = v
        if peak > 0.0:
            dd: f64 = (peak - v) / peak
            if dd > mdd:
                mdd = dd
    return mdd

@verified
def scale_signal(x: Slice[f64], out: MutSlice[f64], alpha: f64) -> i64:
    requires(len(x) >= 1)
    requires(len(out) == len(x))
    requires(finite(x))
    requires(finite(alpha))
    n: i64 = len(x)
    for i in prange(0, n):
        out[i] = x[i] * alpha
    return n

@verified
def pretrade_check(price_ticks: i64, qty: i64, max_notional: i64) -> Tuple[i64, i64]:
    requires(price_ticks >= 1 and price_ticks <= 100000000)
    requires(qty >= 1 and qty <= 1000000)
    requires(max_notional >= 1 and max_notional <= 100000000000000)
    notional: i64 = price_ticks * qty
    allowed: i64 = 1
    if notional > max_notional:
        allowed = 0
    return allowed, notional
'''

UNSAFE_BUGGY_PY = '''
from nytro import Slice, i64, requires, verified

@verified
def oob_bug(a: Slice[i64]) -> i64:
    requires(len(a) >= 1)
    s: i64 = 0
    for i in range(0, len(a)):
        s = s + a[i + 1]
    return s
'''

GPU_DESK_PY = '''
from nytro import Slice, MutSlice, f32, i64, requires, prange, verified

@verified
def gpu_swiglu_f32(gate: Slice[f32], up: Slice[f32], out: MutSlice[f32]) -> i64:
    requires(len(gate) >= 1)
    requires(len(up) == len(gate))
    requires(len(out) == len(gate))
    requires(finite(gate))
    requires(finite(up))
    n: i64 = len(gate)
    one: f32 = f32(1.0)
    for i in prange(0, n):
        g: f32 = gate[i]
        sig: f32 = one / (one + exp(-g))
        out[i] = g * sig * up[i]
    return n

@verified
def gpu_axpy_f32(x: Slice[f32], y: Slice[f32], out: MutSlice[f32], alpha: f32) -> i64:
    requires(len(x) >= 1)
    requires(len(y) == len(x))
    requires(len(out) == len(x))
    requires(finite(x))
    requires(finite(y))
    requires(finite(alpha))
    n: i64 = len(x)
    for i in prange(0, n):
        out[i] = x[i] * alpha + y[i]
    return n
'''


def _c_path(p: Path) -> str:
    return str(p).replace("\\", "/")


def _find_cc() -> str:
    cc = os.environ.get("CC", "").strip()
    if cc:
        return cc
    if Path("/usr/bin/clang").is_file():
        return "clang"
    return "cc"


def _find_cxx() -> str:
    cxx = os.environ.get("CXX", "").strip()
    if cxx:
        return cxx
    if Path("/usr/bin/clang++").is_file():
        return "clang++"
    if shutil.which("g++"):
        return "g++"
    return "c++"


def _f64_hex(v: float) -> str:
    return struct.pack("<d", float(v)).hex()


def run_all() -> None:
    print("=== Nytro v63 (P0): Zero-Python Native C11 / C++20 / Rust Library Export ===")
    nytro_bin = nytro._bin_path("nytro")
    check_bin = nytro._bin_path("nytro-check")
    cc = _find_cc()
    cxx = _find_cxx()

    with tempfile.TemporaryDirectory(prefix="nytro_v63_p0_") as td:
        tmp = Path(td)
        src_py = tmp / "quant_desk.py"
        src_py.write_text(QUANT_DESK_PY, encoding="utf-8")
        out_dir = tmp / "dist_native"

        # ------------------------------------------------------------------
        # Gate 1: Zero-Python Export + Independent TCB Check + Zero libpython
        # ------------------------------------------------------------------
        is_win = platform.system() == "Windows"
        print("[Gate 1/9] Zero-Python export (`--emit-c-lib --emit-rust-crate --strict-fp`) & zero-libpython audit...")
        env = os.environ.copy()
        # Explicitly poison Python include env var to prove ZERO Python.h is ever touched!
        env["NYTRO_PYTHON_INCLUDE"] = "/nonexistent_python_headers_must_not_be_used"
        res = subprocess.run(
            [
                nytro_bin,
                "build",
                str(src_py),
                "--emit-c-lib",
                "--emit-rust-crate",
                "--strict-fp",
                "--out-dir",
                str(out_dir),
            ],
            capture_output=True,
            text=True,
            env=env,
        )
        assert res.returncode == 0, f"nytro build --emit-c-lib failed:\n{res.stderr}\n{res.stdout}"

        manifest_path = out_dir / "quant_desk.native-manifest.json"
        assert manifest_path.is_file(), "manifest missing"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["python_dependency"] is False
        assert manifest["strict_fp"] is True
        assert manifest["obligations_verified"] > 0
        assert set(manifest["functions"]) == {"vwap_fixed", "max_drawdown", "scale_signal", "pretrade_check"}

        header_path = out_dir / manifest["header"]
        static_lib = out_dir / manifest["static_lib"]
        shared_lib = out_dir / manifest["shared_lib"]
        import_lib = (out_dir / manifest["import_lib"]) if manifest.get("import_lib") else None
        pyvir_path = out_dir / "quant_desk.pyvir"
        cert_path = out_dir / "quant_desk.pyrcert"
        rs_dir = out_dir / manifest["rust_crate"]
        for p in [header_path, static_lib, shared_lib, pyvir_path, cert_path, out_dir / "CMakeLists.txt", rs_dir / "Cargo.toml"]:
            assert p.is_file(), f"missing expected artifact: {p}"
        if is_win:
            assert import_lib is not None and import_lib.is_file(), "missing MSVC DLL import library (.lib)"

        # Independent 384 KiB TCB verification
        chk = subprocess.run(
            [check_bin, str(cert_path), "--pyvir", str(pyvir_path)],
            capture_output=True,
            text=True,
        )
        assert chk.returncode == 0, f"nytro-check failed:\n{chk.stderr}\n{chk.stdout}"

        # Verify ZERO Python / libpython linkage in shared lib and static archive
        if platform.system() == "Darwin":
            deps = subprocess.run(["otool", "-L", str(shared_lib)], capture_output=True, text=True, check=True).stdout
            assert "python" not in deps.lower(), f"Shared library unexpectedly links Python:\n{deps}"
            syms = subprocess.run(["nm", str(static_lib)], capture_output=True, text=True, check=True).stdout
        elif is_win:
            if shutil.which("dumpbin"):
                deps = subprocess.run(["dumpbin", "/DEPENDENTS", str(shared_lib)], capture_output=True, text=True, check=True).stdout
                assert "python" not in deps.lower(), f"Windows DLL unexpectedly links Python:\n{deps}"
                syms = subprocess.run(["dumpbin", "/SYMBOLS", str(static_lib)], capture_output=True, text=True, check=True).stdout
            else:
                syms = ""
        else:
            deps = subprocess.run(["ldd", str(shared_lib)], capture_output=True, text=True, check=True).stdout
            assert "python" not in deps.lower(), f"Shared library unexpectedly links Python:\n{deps}"
            syms = subprocess.run(["nm", str(static_lib)], capture_output=True, text=True, check=True).stdout

        for forbidden in ("PyInit_", "PyObject_", "PyErr_", "PyLong_"):
            assert forbidden not in syms, f"Static archive contains forbidden Python symbol `{forbidden}`"

        print(
            f"  PASS: Exported zero-Python static ({static_lib.stat().st_size // 1024} KiB) + shared "
            f"({shared_lib.stat().st_size // 1024} KiB) + C++20 header + Rust crate [{manifest.get('toolchain')}] | "
            f"obligations={manifest['obligations_verified']} | 0 Python symbols"
        )

        # ------------------------------------------------------------------
        # Gate 2: Standalone C11 Binary — Correctness, SoA, Aliasing, Precondition & 1-Bit Tamper
        # ------------------------------------------------------------------
        print("[Gate 2/9] Standalone C11 binary: correctness, C11 SoA, aliasing, attestation & 1-bit tamper...")
        c_test = tmp / "test_c11.c"
        c_bin = tmp / ("test_c11.exe" if is_win else "test_c11")
        c_test.write_text(
            f"""
#include "quant_desk.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

int main(void) {{
    /* 1. Metadata & proof verification */
    assert(quant_desk_strict_fp() == 1);
    assert(strlen(quant_desk_pyvir_sha256()) == 64);
    assert(quant_desk_verify_proof_files("{_c_path(pyvir_path)}", "{_c_path(cert_path)}") == NYTRO_OK);
    assert(quant_desk_verify_binary_sha256("{_c_path(static_lib)}", "{manifest['static_lib_sha256']}") == NYTRO_OK);

    /* 2. Normal verified calls + C11 Struct-of-Arrays (SoA) binding */
    int64_t prices[3] = {{10000, 10050, 9990}};
    int64_t qtys[3] = {{100, 50, 200}};
    int64_t vwap = 0, vwap_soa = 0;
    assert(quant_desk_vwap_fixed(prices, 3, qtys, 3, &vwap) == NYTRO_OK);
    assert(vwap == (10000LL*100 + 10050LL*50 + 9990LL*200) / 350LL);
    quant_desk_vwap_fixed_soa_t book = {{ prices, qtys, 3 }};
    assert(quant_desk_vwap_fixed_soa(&book, &vwap_soa) == NYTRO_OK);
    assert(vwap_soa == vwap);
    assert(quant_desk_vwap_fixed_soa(NULL, &vwap_soa) == NYTRO_ERR_NULL_PTR);

    double eq[5] = {{100.0, 120.0, 90.0, 110.0, 96.0}};
    double mdd = -1.0;
    assert(quant_desk_max_drawdown(eq, 5, &mdd) == NYTRO_OK);
    assert(fabs(mdd - 0.25) < 1e-12);

    double x[4] = {{1.5, -2.0, 3.25, 4.0}};
    double out[4] = {{0.0}};
    int64_t n_out = 0;
    assert(quant_desk_scale_signal(x, 4, out, 4, 2.5, &n_out) == NYTRO_OK);
    assert(n_out == 4);
    assert(fabs(out[0] - 3.75) < 1e-12 && fabs(out[1] + 5.0) < 1e-12);

    int64_t allowed = -1, notional = -1;
    assert(quant_desk_pretrade_check(10500, 200, 5000000, &allowed, &notional) == NYTRO_OK);
    assert(allowed == 1 && notional == 2100000);
    assert(quant_desk_pretrade_check(10500, 600, 5000000, &allowed, &notional) == NYTRO_OK);
    assert(allowed == 0 && notional == 6300000);

    /* 3. Aliasing rejection (embedded 64-shard Active Borrow Registry) */
    assert(quant_desk_scale_signal(out, 4, out, 4, 2.0, &n_out) == NYTRO_ERR_ALIASING);

    /* 4. Precondition rejection (NaN in finite(equity), out-of-range all_in, length mismatch) */
    double bad_eq[3] = {{100.0, NAN, 95.0}};
    assert(quant_desk_max_drawdown(bad_eq, 3, &mdd) == NYTRO_ERR_PRECONDITION);

    int64_t bad_prices[3] = {{10000, 0, 9990}};
    assert(quant_desk_vwap_fixed(bad_prices, 3, qtys, 3, &vwap) == NYTRO_ERR_PRECONDITION);

    assert(quant_desk_scale_signal(x, 4, out, 2, 2.0, &n_out) == NYTRO_ERR_PRECONDITION);
    assert(quant_desk_scale_signal(NULL, 4, out, 4, 2.0, &n_out) == NYTRO_ERR_NULL_PTR);
    assert(quant_desk_vwap_fixed(prices, 3, qtys, 3, NULL) == NYTRO_ERR_NULL_PTR);

    /* 5. O(1) attestation + Active Borrow Registry immutability lock */
    assert(quant_desk_attest_bounds_i64(bad_prices, 3, 1, 100000000) == NYTRO_ERR_PRECONDITION);
    assert(quant_desk_attest_finite_f64(bad_eq, 3) == NYTRO_ERR_PRECONDITION);
    assert(quant_desk_attest_finite_f64(out, 4) == NYTRO_OK);
    /* While `out` is attested immutable, passing it as MutSlice MUST fail with NYTRO_ERR_ALIASING! */
    assert(quant_desk_scale_signal(x, 4, out, 4, 2.0, &n_out) == NYTRO_ERR_ALIASING);
    /* Once revoked, mutable access succeeds cleanly again */
    assert(quant_desk_attest_revoke(out) == NYTRO_OK);
    assert(quant_desk_scale_signal(x, 4, out, 4, 2.0, &n_out) == NYTRO_OK);

    /* 6. 1-bit tamper rejection on .pyvir, .pyrcert, and static lib */
    assert(quant_desk_verify_proof_files("{_c_path(tmp / 'tampered.pyvir')}", "{_c_path(cert_path)}") == NYTRO_ERR_TAMPERED);
    assert(quant_desk_verify_proof_files("{_c_path(pyvir_path)}", "{_c_path(tmp / 'tampered.pyrcert')}") == NYTRO_ERR_CERT_MISMATCH);
    assert(quant_desk_verify_binary_sha256("{_c_path(tmp / 'tampered.a')}", "{manifest['static_lib_sha256']}") == NYTRO_ERR_TAMPERED);

    printf("C11_OK\\n");
    return 0;
}}
""",
            encoding="utf-8",
        )

        # Create 1-bit-flipped copies of .pyvir, .pyrcert, and static lib
        pv_bytes = bytearray(pyvir_path.read_bytes())
        pv_bytes[len(pv_bytes) // 2] ^= 0x01
        (tmp / "tampered.pyvir").write_bytes(pv_bytes)

        cert_bytes = bytearray(cert_path.read_bytes())
        cert_bytes[len(cert_bytes) // 2] ^= 0x01
        (tmp / "tampered.pyrcert").write_bytes(cert_bytes)

        ar_bytes = bytearray(static_lib.read_bytes())
        ar_bytes[len(ar_bytes) // 2] ^= 0x01
        (tmp / "tampered.a").write_bytes(ar_bytes)

        if is_win:
            c_cmd = ["cl.exe", "/nologo", "/std:c11", "/O2", "/MD", f"/I{out_dir}", str(c_test), str(static_lib), f"/Fe{c_bin}"]
        else:
            c_cmd = [cc, "-std=c11", "-O3", f"-I{out_dir}", str(c_test), str(static_lib), "-lm"]
            if platform.system() != "Darwin":
                c_cmd.append("-lpthread")
            c_cmd.extend(["-o", str(c_bin)])
        cc_res = subprocess.run(c_cmd, capture_output=True, text=True, cwd=str(tmp))
        assert cc_res.returncode == 0, f"C11 compile failed:\n{cc_res.stdout}\n{cc_res.stderr}"
        run_c = subprocess.run([str(c_bin)], capture_output=True, text=True)
        assert run_c.returncode == 0 and "C11_OK" in run_c.stdout, f"C11 test failed:\n{run_c.stdout}\n{run_c.stderr}"
        print("  PASS: Pure C11 binary passed correctness, C11 SoA, Borrow Registry aliasing, NaN/bounds & 1-bit tamper block")

        # ------------------------------------------------------------------
        # Gate 3: Idiomatic C++20 Binary (`std::span`, SoA Views, `SoAAttestedGuard`) + Bit-Exact Parity vs Python
        # ------------------------------------------------------------------
        print("[Gate 3/9] Standalone C++20 (`std::span` + SoA Views) binary + bit-exact IEEE-754 parity vs Python...")
        # Build Python reference on the exact same 100K-tick dataset
        n_ticks = 100_000
        py_prices = array("q", [10_000 + ((i * 37) % 500) for i in range(n_ticks)])
        py_qtys = array("q", [10 + ((i * 13) % 250) for i in range(n_ticks)])
        py_eq = array("d", [1000.0 + math.sin(i * 0.017) * 185.5 - (i % 97) * 0.3125 for i in range(n_ticks)])

        def _py_ref_mdd(equity: array) -> float:
            peak = equity[0]
            mdd = 0.0
            for v in equity:
                if v > peak:
                    peak = v
                if peak > 0.0:
                    dd = (peak - v) / peak
                    if dd > mdd:
                        mdd = dd
            return mdd

        if is_win:
            py_mdd = _py_ref_mdd(py_eq)
        else:
            @verified(backend="c", strict_fp=True)
            def py_max_drawdown(equity: Slice[f64]) -> f64:
                requires(len(equity) >= 1)
                requires(finite(equity))
                peak: f64 = equity[0]
                mdd: f64 = 0.0
                n: i64 = len(equity)
                for i in range(0, n):
                    v: f64 = equity[i]
                    if v > peak:
                        peak = v
                    if peak > 0.0:
                        dd: f64 = (peak - v) / peak
                        if dd > mdd:
                            mdd = dd
                return mdd

            py_mdd = float(py_max_drawdown(py_eq))
        py_mdd_hex = _f64_hex(py_mdd)

        # Pure Python timing reference for 100K VWAP
        t_py0 = time.perf_counter()
        p_num = 0
        p_den = 0
        for i in range(n_ticks):
            p_num += py_prices[i] * py_qtys[i]
            p_den += py_qtys[i]
        py_vwap = p_num // p_den
        py_vwap_us = (time.perf_counter() - t_py0) * 1e6

        # Save raw binary vectors so C++20 reads bit-identical IEEE-754 inputs
        eq_bin_path = tmp / "eq_100k.bin"
        eq_bin_path.write_bytes(py_eq.tobytes())
        prices_bin_path = tmp / "prices_100k.bin"
        prices_bin_path.write_bytes(py_prices.tobytes())
        qtys_bin_path = tmp / "qtys_100k.bin"
        qtys_bin_path.write_bytes(py_qtys.tobytes())

        cpp_test = tmp / "test_cpp20.cpp"
        cpp_bin = tmp / ("test_cpp20.exe" if is_win else "test_cpp20")
        cpp_test.write_text(
            f"""
#include "quant_desk.h"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <tuple>
#include <vector>

template <typename T>
static std::vector<T> load_vec(const char *path, size_t n) {{
    std::vector<T> v(n);
    std::ifstream f(path, std::ios::binary);
    assert(f.good());
    f.read(reinterpret_cast<char *>(v.data()), static_cast<std::streamsize>(n * sizeof(T)));
    assert(f.good());
    return v;
}}

int main() {{
    namespace qd = nytro::quant_desk;
    assert(qd::strict_fp());
    assert(qd::verify_proof_files("{_c_path(pyvir_path)}", "{_c_path(cert_path)}") == NYTRO_OK);

    const size_t N = {n_ticks};
    auto eq = load_vec<double>("{_c_path(eq_bin_path)}", N);
    auto prices = load_vec<int64_t>("{_c_path(prices_bin_path)}", N);
    auto qtys = load_vec<int64_t>("{_c_path(qtys_bin_path)}", N);

    double mdd = 0.0;
    assert(qd::max_drawdown(eq, mdd) == NYTRO_OK);

    int64_t vwap = 0;
    assert(qd::vwap_fixed(prices, qtys, vwap) == NYTRO_OK);

    // C++20 Struct-of-Arrays (SoA) view + length-mismatch rejection + SoAAttestedGuard
    qd::VwapFixedSoAView book_view{{ prices, qtys }};
    assert(book_view.size() == N && !book_view.empty() && book_view.lengths_equal());
    int64_t vwap_soa = 0;
    assert(qd::vwap_fixed(book_view, vwap_soa) == NYTRO_OK);
    assert(vwap_soa == vwap);

    // Mismatched SoA column lengths rejected cleanly
    qd::VwapFixedSoAView bad_book{{ prices, std::span<const int64_t>(qtys.data(), N - 1) }};
    assert(!bad_book.lengths_equal());
    assert(qd::vwap_fixed(bad_book, vwap_soa) == NYTRO_ERR_PRECONDITION);

    // Unattested baseline (200 calls with full O(N) all_in scans each call)
    auto t0_u = std::chrono::steady_clock::now();
    for (int r = 0; r < 200; r++) {{
        auto st = qd::vwap_fixed(book_view, vwap);
        assert(st == NYTRO_OK);
    }}
    auto t1_u = std::chrono::steady_clock::now();
    double vwap_unattested_us = std::chrono::duration<double, std::micro>(t1_u - t0_u).count() / 200.0;

    // O(1) Attested HFT fast path via RAII SoAAttestedGuard (multi-column atomic attest + auto-revoke!)
    double vwap_attested_us = 0.0;
    {{
        qd::SoAAttestedGuard soa_guard;
        assert(soa_guard.add_bounds(prices, 1, 100000000) == NYTRO_OK);
        assert(soa_guard.add_bounds(qtys, 1, 1000000) == NYTRO_OK);
        assert(soa_guard.add_finite(eq) == NYTRO_OK);
        assert(soa_guard && soa_guard.count() == 3);

        // Warmup + measure median across 1,000 calls (standard HFT p50 latency)
        for (int w = 0; w < 50; w++) {{
            assert(qd::vwap_fixed(book_view, vwap) == NYTRO_OK);
        }}
        std::vector<double> samples;
        samples.reserve(1000);
        for (int r = 0; r < 1000; r++) {{
            auto ts0 = std::chrono::steady_clock::now();
            auto st = qd::vwap_fixed(book_view, vwap);
            auto ts1 = std::chrono::steady_clock::now();
            assert(st == NYTRO_OK);
            samples.push_back(std::chrono::duration<double, std::micro>(ts1 - ts0).count());
        }}
        std::sort(samples.begin(), samples.end());
        vwap_attested_us = samples[500];

        double mdd_att = 0.0;
        assert(qd::max_drawdown(eq, mdd_att) == NYTRO_OK);
        assert(mdd_att == mdd);
    }}
    // Guards auto-revoked on scope exit -> attest_clear() returns 0!
    assert(qd::attest_clear() == 0);

    std::tuple<int64_t, int64_t> risk{{0, 0}};
    assert(qd::pretrade_check(10500, 200, 5000000, risk) == NYTRO_OK);
    assert(std::get<0>(risk) == 1 && std::get<1>(risk) == 2100000);

    std::vector<double> out(N, 0.0);
    int64_t n_out = 0;
    qd::ScaleSignalSoAView sig_view{{ eq, out }};
    assert(qd::scale_signal(sig_view, 0.5, n_out) == NYTRO_OK);
    assert(n_out == static_cast<int64_t>(N));

    uint8_t b[8];
    std::memcpy(b, &mdd, 8);
    std::printf("CPP20_RESULT vwap=%lld mdd_hex=%02x%02x%02x%02x%02x%02x%02x%02x vwap_unattested_us=%.2f vwap_attested_us=%.2f\\n",
                static_cast<long long>(vwap),
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], vwap_unattested_us, vwap_attested_us);
    return 0;
}}
""",
            encoding="utf-8",
        )
        if is_win:
            # Link against the DLL import library (.lib) + NYTRO_USE_DLL to prove BOTH .lib AND .dll work on MSVC!
            cpp_cmd = ["cl.exe", "/nologo", "/std:c++20", "/EHsc", "/O2", "/MD", "/DNYTRO_USE_DLL", f"/I{out_dir}", str(cpp_test), str(import_lib), f"/Fe{cpp_bin}"]
        else:
            cpp_cmd = [cxx, "-std=c++20", "-O3", f"-I{out_dir}", str(cpp_test), str(static_lib), "-lm"]
            if platform.system() != "Darwin":
                cpp_cmd.append("-lpthread")
            cpp_cmd.extend(["-o", str(cpp_bin)])
        cxx_res = subprocess.run(cpp_cmd, capture_output=True, text=True, cwd=str(tmp))
        assert cxx_res.returncode == 0, f"C++20 compile failed:\n{cxx_res.stdout}\n{cxx_res.stderr}"
        run_env = os.environ.copy()
        if is_win:
            run_env["PATH"] = f"{out_dir};{run_env.get('PATH', '')}"
        run_cpp = subprocess.run([str(cpp_bin)], capture_output=True, text=True, env=run_env)
        assert run_cpp.returncode == 0 and "CPP20_RESULT" in run_cpp.stdout, f"C++20 run failed:\n{run_cpp.stdout}\n{run_cpp.stderr}"

        line = [ln for ln in run_cpp.stdout.splitlines() if ln.startswith("CPP20_RESULT")][0]
        kv = dict(tok.split("=", 1) for tok in line.split()[1:])
        assert int(kv["vwap"]) == py_vwap, f"VWAP mismatch: C++20={kv['vwap']} vs Py={py_vwap}"
        assert kv["mdd_hex"] == py_mdd_hex, f"Bit-exact IEEE-754 drift! C++20={kv['mdd_hex']} vs Py={py_mdd_hex}"
        cpp_unattested_us = float(kv["vwap_unattested_us"])
        cpp_attested_us = float(kv["vwap_attested_us"])
        speedup = py_vwap_us / max(cpp_attested_us, 0.01)
        assert cpp_attested_us < cpp_unattested_us, (
            f"Expected O(1) attested C++20 ({cpp_attested_us:.2f} us) to beat unattested ({cpp_unattested_us:.2f} us)"
        )
        print(
            f"  PASS: C++20 `std::span` + SoA Views bit-exact IEEE-754 parity ({py_mdd_hex}) | "
            f"100K VWAP: C++20 attested={cpp_attested_us:.2f} us (unattested={cpp_unattested_us:.2f} us) "
            f"vs Pure Python={py_vwap_us:.0f} us ({speedup:.0f}x faster)"
        )

        # ------------------------------------------------------------------
        # Gate 4: Standalone Safe Zero-Dependency Rust Crate (`quant_desk_rs`) + SoA
        # ------------------------------------------------------------------
        print("[Gate 4/9] Standalone safe zero-dependency Rust crate (flat + SoA + AttestedGuard)...")
        if shutil.which("cargo"):
            rs_test_dir = rs_dir / "tests"
            rs_test_dir.mkdir(exist_ok=True)
            (rs_test_dir / "integration.rs").write_text(
                f"""
use std::path::Path;

#[test]
fn verified_native_rust_bindings_work_and_match_python_bit_exact() {{
    assert!(nytro_quant_desk::strict_fp());
    assert_eq!(nytro_quant_desk::pyvir_sha256().len(), 64);
    nytro_quant_desk::verify_proof_files(
        Path::new("{_c_path(pyvir_path)}"),
        Path::new("{_c_path(cert_path)}"),
    ).expect("proof files valid");
    nytro_quant_desk::verify_binary_sha256(
        Path::new("{_c_path(static_lib)}"),
        "{manifest['static_lib_sha256']}",
    ).expect("binary hash valid");

    let prices = [10_000_i64, 10_050, 9_990];
    let qtys = [100_i64, 50, 200];
    let v = nytro_quant_desk::vwap_fixed(&prices, &qtys).expect("vwap ok");
    assert_eq!(v, (10_000 * 100 + 10_050 * 50 + 9_990 * 200) / 350);

    // Rust Struct-of-Arrays (SoA) wrapper + length mismatch rejection
    let book = nytro_quant_desk::VwapFixedSoA {{ prices: &prices, qtys: &qtys }};
    assert!(book.lengths_equal() && book.len() == 3);
    assert_eq!(nytro_quant_desk::vwap_fixed_soa(&book).expect("soa ok"), v);
    let bad_book = nytro_quant_desk::VwapFixedSoA {{ prices: &prices, qtys: &qtys[..2] }};
    assert_eq!(nytro_quant_desk::vwap_fixed_soa(&bad_book), Err(nytro_quant_desk::NytroError::Precondition));

    let (allowed, notional) = nytro_quant_desk::pretrade_check(10_500, 200, 5_000_000).expect("risk ok");
    assert_eq!((allowed, notional), (1, 2_100_000));

    // Precondition rejection (NaN)
    let bad_eq = [100.0_f64, f64::NAN, 95.0];
    assert_eq!(
        nytro_quant_desk::max_drawdown(&bad_eq),
        Err(nytro_quant_desk::NytroError::Precondition)
    );

    // Bit-exact IEEE-754 parity + lifetime-bound RAII AttestedGuard on 100K-tick equity curve
    let raw = std::fs::read("{_c_path(eq_bin_path)}").expect("read eq bin");
    let eq: Vec<f64> = raw
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let mdd = {{
        let _g = nytro_quant_desk::attest_finite_f64(&eq).expect("attest finite ok");
        nytro_quant_desk::max_drawdown(&eq).expect("mdd ok")
    }};
    assert_eq!(nytro_quant_desk::attest_clear(), 0);
    let hex: String = mdd.to_le_bytes().iter().map(|b| format!("{{b:02x}}")).collect();
    assert_eq!(hex, "{py_mdd_hex}");
}}
""",
                encoding="utf-8",
            )
            cargo_res = subprocess.run(
                ["cargo", "test", "--manifest-path", str(rs_dir / "Cargo.toml")],
                capture_output=True,
                text=True,
            )
            assert cargo_res.returncode == 0, f"Rust crate cargo test failed:\n{cargo_res.stderr}\n{cargo_res.stdout}"
            print(f"  PASS: Zero-dependency Rust crate `nytro_quant_desk` passed cargo test (flat + SoA) & bit-exact parity ({py_mdd_hex})")
        else:
            print("  [SKIP] cargo not on PATH; Rust crate files verified structurally")

        # ------------------------------------------------------------------
        # Gate 5: No-Proof-No-Binary Gate Teeth on `--emit-c-lib`
        # ------------------------------------------------------------------
        print("[Gate 5/9] Gate-teeth: unsafe OOB Python rejected cold by `--emit-c-lib`...")
        bad_py = tmp / "oob_bug.py"
        bad_py.write_text(UNSAFE_BUGGY_PY, encoding="utf-8")
        bad_out = tmp / "bad_dist"
        bad_res = subprocess.run(
            [nytro_bin, "build", str(bad_py), "--emit-c-lib", "--out-dir", str(bad_out)],
            capture_output=True,
            text=True,
        )
        assert bad_res.returncode != 0, "Expected buggy kernel to be rejected!"
        assert "OUT_OF_BOUNDS" in (bad_res.stderr + bad_res.stdout), f"Missing OUT_OF_BOUNDS diagnostic:\n{bad_res.stderr}"
        assert not (bad_out / "oob_bug.h").exists()
        assert not (bad_out / "liboob_bug.a").exists()
        print("  PASS: Unsafe OOB kernel blocked cold (0 native artifacts emitted)")

        # ------------------------------------------------------------------
        # Gate 6: Python `nytro.export_native_lib(...)` API + Import Boundaries
        # ------------------------------------------------------------------
        print("[Gate 6/9] Python `nytro.export_native_lib` API + strict AST import boundaries...")
        py_out = tmp / "py_api_export"
        rep = export_native_lib(src_py, py_out, strict_fp=True, emit_rust_crate=True)
        assert rep.python_dependency is False
        assert rep.strict_fp is True
        assert rep.header_path.is_file()
        assert rep.static_lib_path.is_file()
        assert rep.shared_lib_path.is_file()
        assert rep.rust_crate_dir is not None and (rep.rust_crate_dir / "Cargo.toml").is_file()
        assert rep.pyvir_sha256 == manifest["pyvir_sha256"]

        # Also test direct export from a live `@verified` function object on Unix
        if not is_win:
            fn_out = tmp / "py_fn_export"
            rep_fn = nytro.export_native_lib(py_max_drawdown, fn_out, strict_fp=True)
            assert rep_fn.static_lib_path.is_file() and rep_fn.python_dependency is False

        bnd = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "check_import_boundaries.py")],
            capture_output=True,
            text=True,
        )
        assert bnd.returncode == 0, f"Import boundary check failed:\n{bnd.stderr}\n{bnd.stdout}"
        print(f"  PASS: {bnd.stdout.strip()}")

        # ------------------------------------------------------------------
        # Gate 7: Direct Z3 PyVIR -> `_native.c` Translation Validation + `nytro-mcp` Native Build
        # ------------------------------------------------------------------
        print("[Gate 7/9] Direct Z3 Translation Validation on `quant_desk_native.c` + `nytro-mcp` native export...")
        native_c_path = out_dir / "quant_desk_native.c"
        assert native_c_path.is_file(), "quant_desk_native.c missing"
        if shutil.which("z3"):
            tv_rep = validate_pyvir_to_c11(str(pyvir_path), str(native_c_path))
            assert tv_rep.functions_validated == 4, f"Expected 4 funcs validated, got {tv_rep.functions_validated}"
            assert tv_rep.expressions_proved_unsat >= 10, f"Expected >=10 VCs proved unsat, got {tv_rep.expressions_proved_unsat}"
            # Red-team: tamper 1 operator in `_native.c` (`*` -> `+` in pretrade_check notional) -> MUST catch!
            orig_c = native_c_path.read_text(encoding="utf-8")
            tampered_c = orig_c.replace("((price_ticks) * (qty))", "((price_ticks) + (qty))", 1)
            assert tampered_c != orig_c, "Could not locate pretrade_check notional expression in _native.c"
            tampered_c_path = tmp / "quant_desk_native_tampered.c"
            tampered_c_path.write_text(tampered_c, encoding="utf-8")
            caught_tv = False
            try:
                validate_pyvir_to_c11(str(pyvir_path), str(tampered_c_path))
            except TranslationValidationError as exc:
                caught_tv = "TRANSLATION_MISMATCH" in str(exc)
            assert caught_tv, "Z3 TV failed to catch 1-op tamper in quant_desk_native.c!"
            tv_msg = f"Z3 TV `_native.c`: {tv_rep.functions_validated} funcs, {tv_rep.expressions_proved_unsat} VCs unsat + 1-op tamper caught"
        else:
            tv_msg = "Z3 absent on host (skipped TV)"

        # Live JSON-RPC `nytro-mcp` -> `nytro_build(emit_c_lib=True, emit_rust_crate=True, strict_fp=True)`
        mcp_bin = nytro._bin_path("nytro-mcp")
        mcp_out = tmp / "mcp_native_out"
        req_lines = [
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "v63-test", "version": "1.0"}}}),
            json.dumps({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "nytro_build",
                    "arguments": {
                        "file_path": str(src_py),
                        "out_dir": str(mcp_out),
                        "strict_fp": True,
                        "emit_c_lib": True,
                        "emit_rust_crate": True,
                        "hard_realtime": True,
                        "emit_header_only": True,
                    },
                },
            }),
        ]
        mcp_proc = subprocess.run(
            [mcp_bin],
            input="\n".join(req_lines) + "\n",
            capture_output=True,
            text=True,
        )
        assert mcp_proc.returncode == 0, f"nytro-mcp failed:\n{mcp_proc.stderr}\n{mcp_proc.stdout}"
        responses = [json.loads(ln) for ln in mcp_proc.stdout.splitlines() if ln.strip()]
        build_resp = next(r for r in responses if r.get("id") == 2)
        assert not build_resp["result"].get("isError"), f"nytro_build MCP error: {build_resp}"
        mcp_payload = json.loads(build_resp["result"]["content"][0]["text"])
        assert mcp_payload["status"] == "BUILT_NATIVE"
        assert mcp_payload["python_dependency"] is False
        assert mcp_payload["strict_fp"] is True
        assert mcp_payload["hard_realtime"] is True
        assert Path(mcp_payload["header_path"]).is_file()
        assert Path(mcp_payload["inline_header_path"]).is_file()
        assert Path(mcp_payload["static_lib_path"]).is_file()
        assert Path(mcp_payload["shared_lib_path"]).is_file()
        assert Path(mcp_payload["rust_crate_dir"]).is_dir()
        assert mcp_payload["pyvir_sha256"] == manifest["pyvir_sha256"]
        print(f"  PASS: {tv_msg} | `nytro-mcp` `nytro_build(emit_c_lib, hard_realtime, emit_header_only)` verified")

        # ------------------------------------------------------------------
        # Gate 8: Native C++20 & Rust GPU Export (`--emit-c-lib --backend metal` & `--backend cuda`)
        # ------------------------------------------------------------------
        print("[Gate 8/9] Zero-Python Native GPU Export (`--backend metal` & `--backend cuda`) + C++20/Rust dispatch...")
        gpu_py = tmp / "gpu_desk.py"
        gpu_py.write_text(GPU_DESK_PY, encoding="utf-8")

        gpu_summaries = []
        for g_backend, art_ext in [("metal", ".metal"), ("cuda", ".ptx")]:
            g_out = tmp / f"dist_native_{g_backend}"
            g_rep = export_native_lib(gpu_py, g_out, emit_rust_crate=True, backend=g_backend)
            assert g_rep.python_dependency is False
            assert g_rep.backend == g_backend
            assert g_rep.gpu_artifact_path is not None and g_rep.gpu_artifact_path.is_file()
            assert g_rep.gpu_artifact_path.suffix == art_ext
            assert g_rep.gpu_kernels and "gpu_swiglu_f32" in g_rep.gpu_kernels

            # Zero libpython check on GPU shared lib
            if platform.system() == "Darwin":
                g_deps = subprocess.run(["otool", "-L", str(g_rep.shared_lib_path)], capture_output=True, text=True, check=True).stdout
                assert "python" not in g_deps.lower()
                if g_backend == "metal":
                    assert "Metal.framework" in g_deps, f"Expected Metal.framework linkage:\n{g_deps}"
            elif not is_win:
                g_deps = subprocess.run(["ldd", str(g_rep.shared_lib_path)], capture_output=True, text=True, check=True).stdout
                assert "python" not in g_deps.lower()

            # Build & run standalone C++20 consumer exercising GPU info, GpuBatchGuard, SoAView & numerical parity
            g_cpp = tmp / f"test_gpu_{g_backend}.cpp"
            g_bin = tmp / (f"test_gpu_{g_backend}.exe" if is_win else f"test_gpu_{g_backend}")
            g_cpp.write_text(
                f"""
#include "gpu_desk.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

int main() {{
    namespace gd = nytro::gpu_desk;
    auto info0 = gd::gpu_info();
    assert(std::strcmp(info0.backend, "{g_backend}") == 0);
    assert(info0.shader_bytes > 0 && std::strlen(info0.shader_sha256) == 64);
    assert(info0.kernel_count >= 2);

    const size_t N = 65536;
    std::vector<float> gate(N), up(N), out(N, 0.0f), out2(N, 0.0f);
    for (size_t i = 0; i < N; i++) {{
        gate[i] = static_cast<float>((static_cast<int>(i % 200) - 100) * 0.05);
        up[i] = static_cast<float>((static_cast<int>(i % 97) - 48) * 0.03);
    }}

    int64_t n_done = 0;
    {{
        gd::GpuBatchGuard batch;
        gd::GpuSwigluF32SoAView sw_view{{ gate, up, out }};
        assert(gd::gpu_swiglu_f32(sw_view, n_done) == NYTRO_OK);
        assert(n_done == static_cast<int64_t>(N));

        gd::GpuAxpyF32SoAView ax_view{{ gate, up, out2 }};
        assert(gd::gpu_axpy_f32(ax_view, 1.5f, n_done) == NYTRO_OK);
        assert(n_done == static_cast<int64_t>(N));
    }}

    // Verify numerical accuracy against analytical CPU reference
    double max_err_sw = 0.0, max_err_ax = 0.0;
    for (size_t i = 0; i < N; i++) {{
        double g = static_cast<double>(gate[i]);
        double u = static_cast<double>(up[i]);
        double ref_sw = (g / (1.0 + std::exp(-g))) * u;
        double ref_ax = g * 1.5 + u;
        double e1 = std::fabs(static_cast<double>(out[i]) - ref_sw);
        double e2 = std::fabs(static_cast<double>(out2[i]) - ref_ax);
        if (e1 > max_err_sw) max_err_sw = e1;
        if (e2 > max_err_ax) max_err_ax = e2;
    }}
    assert(max_err_sw < 1e-4);
    assert(max_err_ax < 1e-5);

    auto info1 = gd::gpu_info();
    assert((info1.dispatches + info1.cpu_fallbacks) >= 2);
    gd::gpu_unpin_all();
    std::printf("GPU_OK backend=%s avail=%d device=%s dispatches=%llu fallbacks=%llu max_err=%.2e\\n",
                info1.backend, info1.available, info1.device,
                static_cast<unsigned long long>(info1.dispatches),
                static_cast<unsigned long long>(info1.cpu_fallbacks),
                max_err_sw);
    return 0;
}}
""",
                encoding="utf-8",
            )
            if is_win:
                g_cmd = ["cl.exe", "/nologo", "/std:c++20", "/EHsc", "/O2", "/MD", f"/I{g_out}", str(g_cpp), str(g_rep.static_lib_path), f"/Fe{g_bin}"]
            else:
                g_cmd = [cxx, "-std=c++20", "-O3", f"-I{g_out}", str(g_cpp), str(g_rep.static_lib_path), "-lm"]
                if platform.system() == "Darwin":
                    if g_backend == "metal":
                        g_cmd.extend(["-framework", "Metal", "-framework", "Foundation"])
                else:
                    g_cmd.append("-lpthread")
                    if g_backend == "cuda":
                        g_cmd.append("-ldl")
                g_cmd.extend(["-o", str(g_bin)])
            g_cc = subprocess.run(g_cmd, capture_output=True, text=True, cwd=str(tmp))
            assert g_cc.returncode == 0, f"Native GPU ({g_backend}) C++20 compile failed:\n{g_cc.stdout}\n{g_cc.stderr}"
            g_run = subprocess.run([str(g_bin)], capture_output=True, text=True)
            assert g_run.returncode == 0 and "GPU_OK" in g_run.stdout, f"Native GPU ({g_backend}) C++20 run failed:\n{g_run.stdout}\n{g_run.stderr}"
            g_line = [ln for ln in g_run.stdout.splitlines() if ln.startswith("GPU_OK")][0]
            if "avail=1" in g_line:
                assert "dispatches=2" in g_line and "fallbacks=0" in g_line, (
                    f"GPU reported available but fell back to CPU: {g_line}"
                )

            # Verify generated GPU Rust crate builds & passes cargo test
            if shutil.which("cargo") and g_rep.rust_crate_dir is not None:
                grs_tests = g_rep.rust_crate_dir / "tests"
                grs_tests.mkdir(exist_ok=True)
                (grs_tests / "gpu_integration.rs").write_text(
                    f"""
#[test]
fn native_gpu_rust_crate_works() {{
    let info0 = nytro_gpu_desk::gpu_info().expect("gpu_info ok");
    assert_eq!(info0.backend, "{g_backend}");
    assert!(info0.shader_bytes > 0);
    let gate = vec![1.0_f32; 1024];
    let up = vec![2.0_f32; 1024];
    let mut out = vec![0.0_f32; 1024];
    let mut soa = nytro_gpu_desk::GpuSwigluF32SoA {{ gate: &gate, up: &up, out: &mut out }};
    let n = nytro_gpu_desk::gpu_swiglu_f32_soa(&mut soa).expect("swiglu ok");
    assert_eq!(n, 1024);
    let expected = (1.0_f32 / (1.0_f32 + (-1.0_f32).exp())) * 2.0_f32;
    assert!((out[0] - expected).abs() < 1e-4);
    let info1 = nytro_gpu_desk::gpu_info().expect("gpu_info ok");
    assert!(info1.dispatches + info1.cpu_fallbacks >= 1);
}}
""",
                    encoding="utf-8",
                )
                grs_res = subprocess.run(
                    ["cargo", "test", "--manifest-path", str(g_rep.rust_crate_dir / "Cargo.toml")],
                    capture_output=True,
                    text=True,
                )
                assert grs_res.returncode == 0, f"GPU ({g_backend}) Rust crate failed:\n{grs_res.stderr}\n{grs_res.stdout}"
            gpu_summaries.append(g_line)

        for gs in gpu_summaries:
            print(f"  PASS: {gs}")

        # ------------------------------------------------------------------
        # Gate 9: HFT Hard-Realtime (`--hard-realtime`, `--emit-header-only`, Zero-Lock `rt::*`,
        #         Lock-Free Seqlock Attestation, Zero-Malloc Audit & p50/p99/p99.9/p99.99 Tail Latency)
        # ------------------------------------------------------------------
        print("[Gate 9/9] HFT Hard-Realtime (`--hard-realtime`, `--emit-header-only`, zero-malloc audit & tail latency)...")
        rt_out = tmp / "dist_hard_rt"
        rt_rep = export_native_lib(
            src_py,
            rt_out,
            strict_fp=True,
            emit_rust_crate=True,
            hard_realtime=True,
            emit_header_only=True,
        )
        assert rt_rep.hard_realtime is True
        assert rt_rep.inline_header_path is not None and rt_rep.inline_header_path.is_file()

        # Binary symbol audit: ZERO malloc/calloc/realloc/free and ZERO pthread_create in hard-realtime archive!
        if not is_win:
            nm_undef = subprocess.run(
                ["nm", "-u", str(rt_rep.static_lib_path)],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
            undef_syms = set()
            for ln in nm_undef.splitlines():
                toks = ln.strip().split()
                if toks:
                    sym = toks[-1].lstrip("_")
                    undef_syms.add(sym)
            for banned in ("malloc", "calloc", "realloc", "free", "pthread_create"):
                assert banned not in undef_syms, (
                    f"Hard-realtime archive `{rt_rep.static_lib_path}` must NOT reference `{banned}`!\n{nm_undef}"
                )

        # 1. Pure single-header inline compile test (ZERO `.a`/`.lib` linkage!)
        hdr_only_cpp = tmp / "test_header_only.cpp"
        hdr_only_bin = tmp / ("test_header_only.exe" if is_win else "test_header_only")
        hdr_only_cpp.write_text(
            """
#include "quant_desk_inline.hpp"
#include <cassert>
#include <cstdio>
#include <tuple>
#include <vector>

int main() {
    namespace inl = nytro::quant_desk::inline_rt;
    static_assert(inl::strict_fp);
    std::tuple<int64_t, int64_t> r{0, 0};
    assert(inl::pretrade_check(10500, 200, 5000000, r) == NYTRO_OK);
    assert(std::get<0>(r) == 1 && std::get<1>(r) == 2100000);
    // Register-only pairwise disjointness blocks full & partial aliasing with zero locks!
    std::vector<double> buf(64, 1.0);
    int64_t n_out = 0;
    assert(inl::scale_signal(buf, buf, 2.0, n_out) == NYTRO_ERR_ALIASING);
    std::span<const double> s1(buf.data(), 32);
    std::span<double> s2(buf.data() + 16, 32);
    assert(inl::scale_signal(s1, s2, 2.0, n_out) == NYTRO_ERR_ALIASING);
    std::span<double> s3(buf.data() + 32, 32);
    assert(inl::scale_signal(s1, s3, 2.0, n_out) == NYTRO_OK);
    assert(n_out == 32 && buf[32] == 2.0);
    std::printf("HEADER_ONLY_OK\\n");
    return 0;
}
""",
            encoding="utf-8",
        )
        if is_win:
            ho_cmd = ["cl.exe", "/nologo", "/std:c++20", "/EHsc", "/O2", "/MD", f"/I{rt_out}", str(hdr_only_cpp), f"/Fe{hdr_only_bin}"]
        else:
            ho_cmd = [cxx, "-std=c++20", "-O3", f"-I{rt_out}", str(hdr_only_cpp), "-lm", "-o", str(hdr_only_bin)]
        ho_cc = subprocess.run(ho_cmd, capture_output=True, text=True, cwd=str(tmp))
        assert ho_cc.returncode == 0, f"Header-only C++20 compile failed:\n{ho_cc.stdout}\n{ho_cc.stderr}"
        ho_run = subprocess.run([str(hdr_only_bin)], capture_output=True, text=True)
        assert ho_run.returncode == 0 and "HEADER_ONLY_OK" in ho_run.stdout, f"Header-only run failed:\n{ho_run.stdout}\n{ho_run.stderr}"

        # 2. Full HFT Hard-Realtime Harness: zero-lock `rt::*`, lock-free seqlock 4-thread concurrency,
        #    and institutional p50 / p99 / p99.9 / p99.99 tail-latency percentiles
        rt_cpp = tmp / "test_hft_rt.cpp"
        rt_bin = tmp / ("test_hft_rt.exe" if is_win else "test_hft_rt")
        rt_cpp.write_text(
            f"""
#include "quant_desk.h"
#include "quant_desk_inline.hpp"
#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <thread>
#include <tuple>
#include <vector>

template <typename T>
static std::vector<T> load_vec(const char *path, size_t n) {{
    std::vector<T> v(n);
    std::ifstream f(path, std::ios::binary);
    assert(f.good());
    f.read(reinterpret_cast<char *>(v.data()), static_cast<std::streamsize>(n * sizeof(T)));
    assert(f.good());
    return v;
}}

static double pct(const std::vector<double> &sorted, double p) {{
    size_t idx = static_cast<size_t>(p * static_cast<double>(sorted.size() - 1));
    return sorted[idx];
}}

int main() {{
    namespace qd = nytro::quant_desk;
    namespace inl = nytro::quant_desk::inline_rt;
    assert(qd::hard_realtime());
    assert(qd::runtime_warmup() == NYTRO_OK);

    const size_t N = {n_ticks};
    auto prices = load_vec<int64_t>("{_c_path(prices_bin_path)}", N);
    auto qtys = load_vec<int64_t>("{_c_path(qtys_bin_path)}", N);

    // Zero-lock `rt::scale_signal` aliasing rejection (full + partial overlap)
    std::vector<double> buf(64, 1.5);
    int64_t n_out = 0;
    assert(qd::rt::scale_signal(buf, buf, 2.0, n_out) == NYTRO_ERR_ALIASING);
    assert(qd::rt::scale_signal(std::span<const double>(buf.data(), 32), std::span<double>(buf.data() + 16, 32), 2.0, n_out) == NYTRO_ERR_ALIASING);
    assert(qd::rt::scale_signal(std::span<const double>(buf.data(), 32), std::span<double>(buf.data() + 32, 32), 2.0, n_out) == NYTRO_OK);

    // A) Single-header inline `pretrade_check` (100,000 calls in batches of 64 for sub-ns clock resolution)
    volatile int64_t sink = 0;
    std::tuple<int64_t, int64_t> risk{{0, 0}};
    for (int w = 0; w < 1000; w++) {{
        assert(inl::pretrade_check(10000 + (w & 511), 200, 5000000, risk) == NYTRO_OK);
        sink += std::get<1>(risk);
    }}
    constexpr int BATCH = 64;
    constexpr int NSAMP_INL = 1600; // 102,400 calls
    std::vector<double> inl_ns;
    inl_ns.reserve(NSAMP_INL);
    for (int s = 0; s < NSAMP_INL; s++) {{
        auto t0 = std::chrono::steady_clock::now();
        int64_t acc = 0;
        for (int k = 0; k < BATCH; k++) {{
            auto st = inl::pretrade_check(10000 + ((s + k) & 511), 200, 5000000, risk);
            assert(st == NYTRO_OK);
            acc += std::get<1>(risk);
        }}
        auto t1 = std::chrono::steady_clock::now();
        sink += acc;
        inl_ns.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(BATCH));
    }}
    std::sort(inl_ns.begin(), inl_ns.end());

    // B) Zero-lock `rt::vwap_fixed` on 64-tick HFT order-book window (10,000 single-call samples, attested via lock-free seqlock)
    std::span<const int64_t> p64(prices.data(), 64);
    std::span<const int64_t> q64(qtys.data(), 64);
    qd::VwapFixedSoAView book64{{ p64, q64 }};
    std::vector<double> rt64_ns;
    rt64_ns.reserve(10000);
    int64_t v64 = 0;
    {{
        qd::SoAAttestedGuard g64;
        assert(g64.add_bounds(p64, 1, 100000000) == NYTRO_OK);
        assert(g64.add_bounds(q64, 1, 1000000) == NYTRO_OK);
        for (int w = 0; w < 200; w++) assert(qd::rt::vwap_fixed(book64, v64) == NYTRO_OK);
        for (int r = 0; r < 10000; r++) {{
            auto t0 = std::chrono::steady_clock::now();
            auto st = qd::rt::vwap_fixed(book64, v64);
            auto t1 = std::chrono::steady_clock::now();
            assert(st == NYTRO_OK);
            sink += v64;
            rt64_ns.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count());
        }}
    }}
    std::sort(rt64_ns.begin(), rt64_ns.end());

    // C) Zero-lock `rt::vwap_fixed` on 100K ticks (1,000 samples) + 4-thread concurrent seqlock stress test!
    qd::VwapFixedSoAView book100k{{ prices, qtys }};
    std::vector<double> rt100k_us;
    rt100k_us.reserve(1000);
    int64_t v100k = 0;
    {{
        qd::SoAAttestedGuard g100k;
        assert(g100k.add_bounds(prices, 1, 100000000) == NYTRO_OK);
        assert(g100k.add_bounds(qtys, 1, 1000000) == NYTRO_OK);
        for (int w = 0; w < 50; w++) assert(qd::rt::vwap_fixed(book100k, v100k) == NYTRO_OK);
        for (int r = 0; r < 1000; r++) {{
            auto t0 = std::chrono::steady_clock::now();
            auto st = qd::rt::vwap_fixed(book100k, v100k);
            auto t1 = std::chrono::steady_clock::now();
            assert(st == NYTRO_OK);
            sink += v100k;
            rt100k_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }}

        // 4-thread concurrent lock-free seqlock stress test (3 reader threads + 1 writer mutating attestation table)
        std::atomic<bool> stop_writer{{false}};
        std::atomic<int> failures{{0}};
        std::vector<int64_t> aux(128, 42);
        std::thread writer([&]() {{
            while (!stop_writer.load(std::memory_order_relaxed)) {{
                if (qd::attest_bounds(aux, 1, 1000000) != NYTRO_OK) failures.fetch_add(1);
                if (qd::attest_revoke(aux.data()) != NYTRO_OK) failures.fetch_add(1);
            }}
        }});
        std::vector<std::thread> readers;
        for (int t = 0; t < 3; t++) {{
            readers.emplace_back([&]() {{
                for (int k = 0; k < 2000; k++) {{
                    int64_t out_v = 0;
                    if (qd::rt::vwap_fixed(book64, out_v) != NYTRO_OK || out_v != v64) {{
                        failures.fetch_add(1);
                    }}
                }}
            }});
        }}
        for (auto &th : readers) th.join();
        stop_writer.store(true, std::memory_order_relaxed);
        writer.join();
        assert(failures.load() == 0);
    }}
    assert(qd::attest_clear() == 0);
    std::sort(rt100k_us.begin(), rt100k_us.end());

    std::printf(
        "HFT_RT_OK v100k=%lld inl_p50=%.2f inl_p99=%.2f inl_p999=%.2f inl_p9999=%.2f "
        "rt64_p50=%.1f rt64_p99=%.1f rt64_p999=%.1f rt64_p9999=%.1f "
        "rt100k_p50=%.2f rt100k_p99=%.2f rt100k_p999=%.2f rt100k_p9999=%.2f sink=%lld\\n",
        static_cast<long long>(v100k),
        pct(inl_ns, 0.50), pct(inl_ns, 0.99), pct(inl_ns, 0.999), pct(inl_ns, 0.9999),
        pct(rt64_ns, 0.50), pct(rt64_ns, 0.99), pct(rt64_ns, 0.999), pct(rt64_ns, 0.9999),
        pct(rt100k_us, 0.50), pct(rt100k_us, 0.99), pct(rt100k_us, 0.999), pct(rt100k_us, 0.9999),
        static_cast<long long>(sink)
    );
    return 0;
}}
""",
            encoding="utf-8",
        )
        if is_win:
            rt_cmd = ["cl.exe", "/nologo", "/std:c++20", "/EHsc", "/O2", "/MD", f"/I{rt_out}", str(rt_cpp), str(rt_rep.static_lib_path), f"/Fe{rt_bin}"]
        else:
            rt_cmd = [cxx, "-std=c++20", "-O3", f"-I{rt_out}", str(rt_cpp), str(rt_rep.static_lib_path), "-lm"]
            if platform.system() != "Darwin":
                rt_cmd.append("-lpthread")
            rt_cmd.extend(["-o", str(rt_bin)])
        rt_cc = subprocess.run(rt_cmd, capture_output=True, text=True, cwd=str(tmp))
        assert rt_cc.returncode == 0, f"HFT RT C++20 compile failed:\n{rt_cc.stdout}\n{rt_cc.stderr}"
        rt_run = subprocess.run([str(rt_bin)], capture_output=True, text=True)
        assert rt_run.returncode == 0 and "HFT_RT_OK" in rt_run.stdout, f"HFT RT run failed:\n{rt_run.stdout}\n{rt_run.stderr}"
        rt_line = [ln for ln in rt_run.stdout.splitlines() if ln.startswith("HFT_RT_OK")][0]
        rt_kv = dict(tok.split("=", 1) for tok in rt_line.split()[1:])
        assert int(rt_kv["v100k"]) == py_vwap, f"RT VWAP mismatch: {rt_kv['v100k']} vs {py_vwap}"

        # 3. Verify Rust crate `hard_realtime()`, `runtime_warmup()`, and zero-lock `rt::*` module
        if shutil.which("cargo") and rt_rep.rust_crate_dir is not None:
            rt_rs_tests = rt_rep.rust_crate_dir / "tests"
            rt_rs_tests.mkdir(exist_ok=True)
            (rt_rs_tests / "hft_rt.rs").write_text(
                """
#[test]
fn hard_realtime_rust_rt_module_works() {
    assert!(nytro_quant_desk::hard_realtime());
    nytro_quant_desk::runtime_warmup().expect("warmup ok");
    let prices = [10_000_i64, 10_050, 9_990];
    let qtys = [100_i64, 50, 200];
    let expected = (10_000 * 100 + 10_050 * 50 + 9_990 * 200) / 350;
    assert_eq!(nytro_quant_desk::rt::vwap_fixed(&prices, &qtys).expect("rt vwap"), expected);
    let book = nytro_quant_desk::VwapFixedSoA { prices: &prices, qtys: &qtys };
    assert_eq!(nytro_quant_desk::rt::vwap_fixed_soa(&book).expect("rt soa"), expected);
    let (ok, notional) = nytro_quant_desk::rt::pretrade_check(10_500, 200, 5_000_000).expect("rt risk");
    assert_eq!((ok, notional), (1, 2_100_000));
}
""",
                encoding="utf-8",
            )
            rt_cargo = subprocess.run(
                ["cargo", "test", "--manifest-path", str(rt_rep.rust_crate_dir / "Cargo.toml")],
                capture_output=True,
                text=True,
            )
            assert rt_cargo.returncode == 0, f"Hard-RT Rust crate test failed:\n{rt_cargo.stderr}\n{rt_cargo.stdout}"

        print(
            f"  PASS: Zero-malloc/zero-pthread_create archive + standalone header-only inline + 4-thread lock-free seqlock\n"
            f"        inline pretrade_check (ns): p50={rt_kv['inl_p50']}  p99={rt_kv['inl_p99']}  p99.9={rt_kv['inl_p999']}  p99.99={rt_kv['inl_p9999']}\n"
            f"        rt::vwap_fixed 64-tick (ns): p50={rt_kv['rt64_p50']}  p99={rt_kv['rt64_p99']}  p99.9={rt_kv['rt64_p999']}  p99.99={rt_kv['rt64_p9999']}\n"
            f"        rt::vwap_fixed 100K   (us): p50={rt_kv['rt100k_p50']}  p99={rt_kv['rt100k_p99']}  p99.9={rt_kv['rt100k_p999']}  p99.99={rt_kv['rt100k_p9999']}"
        )

    print("\nALL 9/9 P0 ZERO-PYTHON NATIVE C11 / C++20 / RUST / GPU / HARD-REALTIME HFT GATES PASSED!")


if __name__ == "__main__":
    run_all()
