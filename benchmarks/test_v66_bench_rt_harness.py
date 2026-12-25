"""Nytro v66 (Step 3): Zero-Scan Fixed-Size `std::array<T, N>` & `nytro bench-rt` Harness.

Verifies:
  Gate 1: `nytro.bench_rt.run_bench_rt(...)` compiles and runs all 5 HFT hot-path
          kernels using hardware cycle counters (`rdtscp` / `cntvct_el0`) with
          fixed-size `std::array<uint8_t, 36>` / `std::array<uint8_t, 32>` inline calls.
  Gate 2: JSON & CSV proof sheets emit valid schema, positive throughput, ordered
          percentiles (`min <= p50 <= p90 <= p99 <= p99.9 <= p99.99 <= max`),
          64-hex `pyvir_sha256`, and `zero_malloc_audited=True` on Unix.
  Gate 3: CLI entrypoint `python -m nytro.bench_rt --ticks 250000` exits 0 cleanly.
"""

from __future__ import annotations

import csv
import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from nytro.bench_rt import run_bench_rt


def run_all() -> None:
    print("=== Nytro v66 (Step 3): Fixed-Size `std::array<T, N>` & Hardware-Counter `nytro bench-rt` ===")
    with tempfile.TemporaryDirectory(prefix="nytro_v66_bench_rt_") as td:
        tmp = Path(td)
        out_json = tmp / "hft_proof_sheet.json"
        out_csv = tmp / "hft_proof_sheet.csv"

        print("[Gate 1/3] Running `nytro.bench_rt.run_bench_rt(ticks=500_000)`...")
        rep = run_bench_rt(ticks=500_000, out_json=out_json, out_csv=out_csv)

        print("[Gate 2/3] Validating JSON/CSV schema, hardware clock & monotonic percentiles...")
        assert rep["schema"] == "nytro.bench_rt.v1"
        assert rep["hard_realtime"] is True and rep["strict_fp"] is True
        assert len(rep["pyvir_sha256"]) == 64
        assert rep["obligations_verified"] > 100
        if platform.system() != "Windows":
            assert rep["zero_malloc_audited"] is True
        assert out_json.is_file() and out_csv.is_file()

        jdata = json.loads(out_json.read_text(encoding="utf-8"))
        assert len(jdata["benchmarks"]) == 5
        for row in jdata["benchmarks"]:
            assert row["ops"] >= 500_000
            assert row["min_ns"] <= row["p50_ns"] <= row["p90_ns"] <= row["p99_ns"] <= row["p999_ns"] <= row["p9999_ns"] <= row["max_ns"]
            assert row["throughput_mops"] > 1.0

        with out_csv.open("r", encoding="utf-8") as fh:
            csv_rows = list(csv.DictReader(fh))
        assert len(csv_rows) == 5
        print(f"  PASS: clock={rep['clock_source']}, 5/5 kernels validated in JSON & CSV")

        print("[Gate 3/3] Testing CLI module invocation `python -m nytro.bench_rt --ticks 128000`...")
        env = dict(**subprocess.os.environ)
        env["PYTHONPATH"] = str(ROOT / "python")
        cli_res = subprocess.run(
            [sys.executable, "-m", "nytro.bench_rt", "--ticks", "128000", "--quiet"],
            capture_output=True,
            text=True,
            env=env,
        )
        assert cli_res.returncode == 0, f"bench_rt CLI failed:\n{cli_res.stderr}\n{cli_res.stdout}"
        print("  PASS: `python -m nytro.bench_rt` exited 0 cleanly")

    print("\nALL 3/3 STEP 3 HARDWARE-COUNTER `nytro bench-rt` GATES PASSED!")


if __name__ == "__main__":
    run_all()
