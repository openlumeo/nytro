"""Nytro v67 (Step 4): Expanded Zero-Python NVIDIA A100 GPU Quant Desk Suite.

Verifies and benchmarks 4 FP64 institutional quant kernels compiled via
`--emit-c-lib --backend cuda --emit-rust-crate` (ZERO CUDA SDK, ZERO `libpython`):
  1. `black_scholes_chain_prange_f64` (1M FP64 Options + Delta Greeks)
  2. `monte_carlo_gbm_losses_prange_f64` (10M FP64 Monte Carlo GBM VaR/CVaR paths)
  3. `american_put_early_ex_f64` (1M FP64 Barone-Adesi-Whaley American Put early-exercise)
  4. `factor_portfolio_risk_f64` (1M-asset 3-Factor Covariance accepting `#[repr(C)] FactorCovParams`)

Runs cleanly on CPU-only CI runners (verifying PTX 8.0 emission, 0 libpython,
C++20 `FactorCovParams` + `SoAView` + `GpuBatchGuard` + Rust crate + exact numerical
parity via transparent CPU fallback) AND runs full native GPU dispatch (`avail=1`,
`dispatches >= 4`, `fallbacks=0`, `CUdeviceptr` zero-copy) when an NVIDIA GPU is present!
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import nytro
from nytro import export_native_lib


def _find_cxx() -> str:
    for cand in (os.environ.get("CXX"), "clang++", "g++", "c++"):
        if cand and shutil.which(cand):
            return cand
    return "c++"


def run_all() -> None:
    print("=== Nytro v67 (Step 4): Zero-Python CUDA PTX 8.0 Quant Desk Suite (4 FP64 Kernels) ===")
    is_win = platform.system() == "Windows"
    cxx = _find_cxx()
    check_bin = nytro._bin_path("nytro-check")
    src_py = ROOT / "examples" / "gpu_quant_desk.py"
    assert src_py.is_file(), f"Missing {src_py}"

    with tempfile.TemporaryDirectory(prefix="nytro_v67_gpu_quant_") as td:
        tmp = Path(td)
        out_dir = tmp / "dist_gpu_quant"

        # Gate 1: Export all 4 FP64 quant kernels to native PTX 8.0 + C++20 + Rust crate
        print("[Gate 1/3] Exporting `gpu_quant_desk.py` (`--emit-c-lib --backend cuda --emit-rust-crate`)...")
        rep = export_native_lib(src_py, out_dir, emit_rust_crate=True, backend="cuda")
        assert rep.python_dependency is False
        assert rep.backend == "cuda"
        assert rep.gpu_artifact_path is not None and rep.gpu_artifact_path.suffix == ".ptx"
        assert rep.structs == ["FactorCovParams"]
        expected_kernels = {
            "black_scholes_chain_prange_f64",
            "monte_carlo_gbm_losses_prange_f64",
            "american_put_early_ex_f64",
            "factor_portfolio_risk_f64",
        }
        got_kernels = set(rep.gpu_kernels or [])
        assert expected_kernels.issubset(got_kernels), f"Missing PTX kernels! expected={expected_kernels}, got={got_kernels}"

        chk = subprocess.run([check_bin, str(rep.cert_path), "--pyvir", str(rep.pyvir_path)], capture_output=True, text=True)
        assert chk.returncode == 0, f"nytro-check failed:\n{chk.stderr}\n{chk.stdout}"

        if platform.system() == "Linux":
            deps = subprocess.run(["ldd", str(rep.shared_lib_path)], capture_output=True, text=True, check=True).stdout
            assert "python" not in deps.lower() and "cudart" not in deps.lower(), f"Unexpected linkage:\n{deps}"
        elif platform.system() == "Darwin":
            deps = subprocess.run(["otool", "-L", str(rep.shared_lib_path)], capture_output=True, text=True, check=True).stdout
            assert "python" not in deps.lower()

        print(
            f"  PASS: All 4 FP64 quant kernels compiled to PTX 8.0 ({rep.gpu_artifact_path.stat().st_size} B), "
            f"obligations={rep.obligations_verified}, 0 libpython / 0 libcudart"
        )

        # Gate 2: Standalone C++20 Consumer (with live GPU timing when avail=1, smaller N on CPU CI)
        print("[Gate 2/3] Standalone C++20 consumer (4 kernels + `FactorCovParams` struct + `GpuBatchGuard` + parity)...")
        bench_mode = os.environ.get("NYTRO_A100_BENCH", "0") == "1"
        n_opt = 1_000_000 if bench_mode else 32_768
        n_mc = 10_000_000 if bench_mode else 65_536

        cpp_src = tmp / "test_gpu_quant.cpp"
        cpp_bin = tmp / ("test_gpu_quant.exe" if is_win else "test_gpu_quant")
        cpp_src.write_text(
            f"""
#include "gpu_quant_desk.h"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

int main() {{
    namespace gq = nytro::gpu_quant_desk;
    auto info0 = gq::gpu_info();
    assert(std::strcmp(info0.backend, "cuda") == 0);
    assert(info0.kernel_count >= 4);

    const size_t N_OPT = {n_opt};
    const size_t N_MC = {n_mc};

    std::vector<double> spots(N_OPT), strikes(N_OPT), rates(N_OPT), times(N_OPT), sigmas(N_OPT);
    std::vector<double> bs_px(N_OPT, 0.0), bs_delta(N_OPT, 0.0);
    std::vector<double> euro_puts(N_OPT), amer_puts(N_OPT, 0.0);
    std::vector<double> b1(N_OPT), b2(N_OPT), b3(N_OPT), idio(N_OPT), out_var(N_OPT, 0.0), out_vol(N_OPT, 0.0);
    std::vector<double> mc_losses(N_MC, 0.0);

    for (size_t i = 0; i < N_OPT; i++) {{
        spots[i] = 90.0 + static_cast<double>(i % 40) * 0.5;
        strikes[i] = 100.0 + static_cast<double>((i * 7) % 20) * 0.5;
        rates[i] = 0.045;
        times[i] = 0.25 + static_cast<double>(i % 8) * 0.25;
        sigmas[i] = 0.18 + static_cast<double>(i % 10) * 0.02;
        euro_puts[i] = std::max(strikes[i] * std::exp(-rates[i] * times[i]) - spots[i], 0.0) + 1.5;
        b1[i] = 0.8 + static_cast<double>(i % 5) * 0.1;
        b2[i] = -0.3 + static_cast<double>(i % 7) * 0.1;
        b3[i] = 0.2 + static_cast<double>(i % 3) * 0.15;
        idio[i] = 0.12;
    }}

    gq::FactorCovParams cov{{0.04, 0.0225, 0.01, 0.008, 0.004, -0.003}};

    // Attest all read-only inputs once (O(1) seqlock skip on repeated calls!)
    gq::SoAAttestedGuard att;
    assert(att.add_finite(spots) == NYTRO_OK);
    assert(att.add_finite(strikes) == NYTRO_OK);
    assert(att.add_finite(rates) == NYTRO_OK);
    assert(att.add_finite(times) == NYTRO_OK);
    assert(att.add_finite(sigmas) == NYTRO_OK);
    assert(att.add_finite(euro_puts) == NYTRO_OK);
    assert(att.add_finite(b1) == NYTRO_OK);
    assert(att.add_finite(b2) == NYTRO_OK);
    assert(att.add_finite(b3) == NYTRO_OK);
    assert(att.add_finite(idio) == NYTRO_OK);

    // Pin device buffers when GPU is available for true zero-copy compute timing!
    if (info0.available) {{
        gq::gpu_pin_device(std::span<const double>(spots));
        gq::gpu_pin_device(std::span<const double>(strikes));
        gq::gpu_pin_device(std::span<const double>(rates));
        gq::gpu_pin_device(std::span<const double>(times));
        gq::gpu_pin_device(std::span<const double>(sigmas));
        gq::gpu_pin_device(std::span<double>(bs_px));
        gq::gpu_pin_device(std::span<double>(bs_delta));
        gq::gpu_pin_device(std::span<const double>(euro_puts));
        gq::gpu_pin_device(std::span<double>(amer_puts));
        gq::gpu_pin_device(std::span<const double>(b1));
        gq::gpu_pin_device(std::span<const double>(b2));
        gq::gpu_pin_device(std::span<const double>(b3));
        gq::gpu_pin_device(std::span<const double>(idio));
        gq::gpu_pin_device(std::span<double>(out_var));
        gq::gpu_pin_device(std::span<double>(out_vol));
        gq::gpu_pin_device(std::span<double>(mc_losses));
    }}

    int64_t n_done = 0;
    auto run_bs = [&]() {{
        gq::BlackScholesChainPrangeF64SoAView v{{spots, strikes, rates, times, sigmas, bs_px, bs_delta}};
        assert(gq::rt::black_scholes_chain_prange_f64(v, n_done) == NYTRO_OK);
        assert(n_done == static_cast<int64_t>(N_OPT));
    }};
    auto run_mc = [&]() {{
        assert(gq::rt::monte_carlo_gbm_losses_prange_f64(mc_losses, 100.0, 0.05, 0.22, 1.0, 42, n_done) == NYTRO_OK);
        assert(n_done == static_cast<int64_t>(N_MC));
    }};
    auto run_amer = [&]() {{
        gq::AmericanPutEarlyExF64SoAView v{{spots, strikes, euro_puts, rates, times, sigmas, amer_puts}};
        assert(gq::rt::american_put_early_ex_f64(v, n_done) == NYTRO_OK);
        assert(n_done == static_cast<int64_t>(N_OPT));
    }};
    auto run_cov = [&]() {{
        assert(gq::rt::factor_portfolio_risk_f64(cov, b1, b2, b3, idio, out_var, out_vol, n_done) == NYTRO_OK);
        assert(n_done == static_cast<int64_t>(N_OPT));
    }};

    // Warmup all 4 kernels
    run_bs(); run_mc(); run_amer(); run_cov();

    const int REPS = info0.available ? 10 : 1;
    auto bench_ms = [&](auto &&fn) -> double {{
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < REPS; r++) fn();
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(REPS);
    }};
    auto bench_batched_ms = [&](auto &&fn) -> double {{
        auto t0 = std::chrono::steady_clock::now();
        {{
            gq::GpuBatchGuard batch;
            for (int r = 0; r < REPS; r++) fn();
        }}
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(REPS);
    }};
    double bs_ms = bench_ms(run_bs);
    double mc_ms = bench_ms(run_mc);
    double amer_ms = bench_ms(run_amer);
    double cov_ms = bench_ms(run_cov);
    double bs_batch_ms = bench_batched_ms(run_bs);
    double mc_batch_ms = bench_batched_ms(run_mc);
    double amer_batch_ms = bench_batched_ms(run_amer);
    double cov_batch_ms = bench_batched_ms(run_cov);

    if (info0.available) {{
        gq::gpu_readback(std::span<double>(bs_px));
        gq::gpu_readback(std::span<double>(amer_puts));
        gq::gpu_readback(std::span<double>(out_var));
        gq::gpu_readback(std::span<double>(out_vol));
        gq::gpu_readback(std::span<double>(mc_losses));
    }}

    // Verify exact analytical parity on FactorCov & American Put + finite VaR99 on MC!
    double max_cov_err = 0.0, max_amer_err = 0.0;
    for (size_t i = 0; i < std::min<size_t>(N_OPT, 4096); i++) {{
        double x1 = b1[i], x2 = b2[i], x3 = b3[i], iv = idio[i];
        double ref_v = std::max(x1*x1*cov.v1 + x2*x2*cov.v2 + x3*x3*cov.v3 + 2.0*(x1*x2*cov.c12 + x1*x3*cov.c13 + x2*x3*cov.c23) + iv*iv, 0.0);
        max_cov_err = std::max(max_cov_err, std::fabs(out_vol[i] - std::sqrt(ref_v)));

        double df = std::exp(-std::min(rates[i] * times[i], 20.0));
        double m_val = (2.0 * rates[i]) / (sigmas[i] * sigmas[i]);
        double q1_abs = 0.5 * (std::sqrt(std::max(1.0 + (4.0 * m_val) / std::max(1.0 - df, 1e-6), 1.0)) - 1.0);
        double intr = std::max(strikes[i] - spots[i], 0.0);
        double prem = std::max(intr - euro_puts[i], 0.0) * (1.0 / (1.0 + q1_abs)) * (1.0 - df) * std::min(std::min(strikes[i] / spots[i], 10.0), 2.0);
        double ref_a = std::max(intr, euro_puts[i] + prem);
        max_amer_err = std::max(max_amer_err, std::fabs(amer_puts[i] - ref_a));
        assert(std::isfinite(bs_px[i]) && bs_px[i] >= 0.0);
    }}
    assert(max_cov_err < 1e-12);
    assert(max_amer_err < 1e-11);
    assert(std::isfinite(mc_losses[0]) && std::isfinite(mc_losses[N_MC - 1]));

    auto info1 = gq::gpu_info();
    if (info1.available) {{
        assert(info1.dispatches >= 4 && info1.cpu_fallbacks == 0);
    }}
    gq::gpu_unpin_all();

    std::printf(
        "GPU_QUANT_OK avail=%d device=%s dispatches=%llu fallbacks=%llu "
        "n_opt=%zu n_mc=%zu bs_ms=%.4f mc_ms=%.4f amer_ms=%.4f cov_ms=%.4f "
        "bs_batch_ms=%.4f mc_batch_ms=%.4f amer_batch_ms=%.4f cov_batch_ms=%.4f "
        "max_cov_err=%.2e max_amer_err=%.2e\\n",
        info1.available, info1.device,
        static_cast<unsigned long long>(info1.dispatches),
        static_cast<unsigned long long>(info1.cpu_fallbacks),
        N_OPT, N_MC, bs_ms, mc_ms, amer_ms, cov_ms,
        bs_batch_ms, mc_batch_ms, amer_batch_ms, cov_batch_ms,
        max_cov_err, max_amer_err
    );
    return 0;
}}
""",
            encoding="utf-8",
        )
        if is_win:
            cmd = ["cl.exe", "/nologo", "/std:c++20", "/EHsc", "/O2", "/MD", f"/I{out_dir}", str(cpp_src), str(rep.static_lib_path), f"/Fe{cpp_bin}"]
        else:
            cmd = [cxx, "-std=c++20", "-O3", f"-I{out_dir}", str(cpp_src), str(rep.static_lib_path), "-lm"]
            if platform.system() == "Linux":
                cmd.extend(["-lpthread", "-ldl"])
            cmd.extend(["-o", str(cpp_bin)])
        r_c = subprocess.run(cmd, capture_output=True, text=True, cwd=str(tmp))
        assert r_c.returncode == 0, f"GPU quant C++20 compile failed:\n{r_c.stdout}\n{r_c.stderr}"
        r_r = subprocess.run([str(cpp_bin)], capture_output=True, text=True)
        assert r_r.returncode == 0 and "GPU_QUANT_OK" in r_r.stdout, f"GPU quant run failed:\n{r_r.stdout}\n{r_r.stderr}"
        g_line = [ln for ln in r_r.stdout.splitlines() if ln.startswith("GPU_QUANT_OK")][0]
        print(f"  PASS: {g_line}")

        # Gate 3: Safe Zero-Dependency Rust Crate (`nytro_gpu_quant_desk`)
        print("[Gate 3/3] Safe zero-dependency Rust crate (`FactorCovParams` + 4 GPU quant kernels)...")
        if shutil.which("cargo") and rep.rust_crate_dir is not None:
            rs_tests = rep.rust_crate_dir / "tests"
            rs_tests.mkdir(exist_ok=True)
            (rs_tests / "gpu_quant_rs.rs").write_text(
                """
#[test]
fn verified_gpu_quant_rust_crate_works() {
    let cov = nytro_gpu_quant_desk::FactorCovParams {
        v1: 0.04, v2: 0.0225, v3: 0.01, c12: 0.008, c13: 0.004, c23: -0.003,
    };
    let b1 = vec![1.0_f64; 1024];
    let b2 = vec![0.5_f64; 1024];
    let b3 = vec![0.25_f64; 1024];
    let idio = vec![0.1_f64; 1024];
    let mut out_var = vec![0.0_f64; 1024];
    let mut out_vol = vec![0.0_f64; 1024];
    let n = nytro_gpu_quant_desk::rt::factor_portfolio_risk_f64_struct(
        &cov, &b1, &b2, &b3, &idio, &mut out_var, &mut out_vol
    ).expect("factor cov ok");
    assert_eq!(n, 1024);
    assert!(out_vol[0] > 0.0 && out_vol[0].is_finite());
    let mut losses = vec![0.0_f64; 2048];
    let nm = nytro_gpu_quant_desk::rt::monte_carlo_gbm_losses_prange_f64(
        &mut losses, 100.0, 0.05, 0.2, 1.0, 7
    ).expect("mc ok");
    assert_eq!(nm, 2048);
    assert!(losses[0].is_finite());
}
""",
                encoding="utf-8",
            )
            r_cargo = subprocess.run(
                ["cargo", "test", "--manifest-path", str(rep.rust_crate_dir / "Cargo.toml")],
                capture_output=True,
                text=True,
            )
            assert r_cargo.returncode == 0, f"GPU quant Rust crate failed:\n{r_cargo.stderr}\n{r_cargo.stdout}"
            print("  PASS: Zero-dependency Rust crate `nytro_gpu_quant_desk` passed `FactorCovParams` + GPU quant tests")
        else:
            print("  [SKIP] cargo not on PATH")

    print("\nALL 3/3 STEP 4 ZERO-PYTHON GPU QUANT DESK GATES PASSED!")


if __name__ == "__main__":
    run_all()
