#!/usr/bin/env python3
"""Track A Verification Suite (`test_v76_runtime_hardening_and_soundness.py`):

Verifies all 5 P0 Runtime Hardening, Fork Safety, Lock-Safe Cache, In-Process FFI Verifier,
and AOT Prebuilt Stdlib Wheel gates end-to-end:

  Gate 1: POSIX `os.fork()` after executing a `prange` kernel succeeds in the child
          (runs `prange` again in child with a strict 5s timeout — proves zero deadlock!).
  Gate 2: 8 concurrent `multiprocessing` `spawn` workers compiling the exact same fresh
          `@verified` kernel into one shared `NYTRO_CACHE_DIR` all succeed with 0 races/errors.
  Gate 3: Shared process-wide Borrow Registry catches concurrent overlapping `MutSlice`
          aliasing across TWO distinct compiled `.abi3.so` modules (using threads).
  Gate 4: In-process `libnytro_checker` C-FFI verifies valid `.pyrcert` in `<1 ms` (prints
          exact measured latency vs subprocess) AND rejects tampered `.pyrcert` / `.abi3.so`.
  Gate 5: ISA-aware cache key distinguishes `NYTRO_PORTABLE=1` vs native (and `avx512f` vs `avx2`),
          and `--prebuild-stdlib` lookup loads verified kernels with ZERO C compiler (`CC=/nonexistent`).
"""

from __future__ import annotations

import array
import multiprocessing as mp
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import nytro  # noqa: E402
from nytro import (  # noqa: E402
    MutSlice,
    Slice,
    VerificationError,
    ensures,
    f64,
    i64,
    prange,
    requires,
    verified,
)


def _spawn_worker_compile_and_run(args: tuple[str, int, mp.synchronize.Barrier]) -> tuple[int, float, str]:
    cache_dir, worker_id, barrier = args
    os.environ["NYTRO_CACHE_DIR"] = cache_dir
    sys.path.insert(0, str(ROOT / "python"))

    import array as _arr
    import nytro as _nytro
    from nytro import MutSlice, Slice, ensures, f64, i64, requires, verified

    # Synchronize all 8 workers so they hit the exact same cold cache key simultaneously!
    barrier.wait(timeout=30.0)

    @verified(cache_dir=cache_dir)
    def concurrent_saxpy_v76(x: Slice[f64], y: MutSlice[f64], alpha: f64) -> i64:
        requires(len(x) >= 1)
        requires(len(y) == len(x))
        ensures(result >= 1)
        for i in range(0, len(x)):
            y[i] = y[i] + alpha * x[i]
        return len(x)

    xs = _arr.array("d", [1.0, 2.0, 3.0, 4.0])
    ys = _arr.array("d", [10.0, 20.0, 30.0, 40.0])
    n = concurrent_saxpy_v76(xs, ys, 2.0)
    assert n == 4
    expected = [12.0, 24.0, 36.0, 48.0]
    assert list(ys) == expected, f"worker {worker_id}: unexpected {list(ys)}"
    mf = _nytro.manifest(concurrent_saxpy_v76)
    return (worker_id, sum(ys), mf["pyvir_sha256"])


def _spawn_worker_entry(
    cache_dir: str,
    worker_id: int,
    barrier: Any,
    q: Any,
) -> None:
    try:
        res = _spawn_worker_compile_and_run((cache_dir, worker_id, barrier))
        q.put(("ok", res))
    except BaseException as exc:
        q.put(("err", (worker_id, repr(exc))))


def gate_1_fork_safe_prange(work_dir: Path) -> None:
    print("=== Gate 1: POSIX `os.fork()` Fork-Safe `prange` Thread Pool ===")
    if not hasattr(os, "fork"):
        print("  [SKIP] os.fork() not available on this platform")
        return

    cdir = str(work_dir / "gate1_cache")

    @verified(cache_dir=cdir)
    def par_scale_add_v76(x: Slice[f64], out: MutSlice[f64], gain: f64) -> i64:
        requires(len(x) >= 1)
        requires(len(out) == len(x))
        ensures(result >= 1)
        for i in prange(0, len(x)):
            out[i] = x[i] * gain + 1.0
        return len(x)

    n = 65536
    src = array.array("d", [float(i % 97) for i in range(n)])
    dst = array.array("d", [0.0] * n)

    # Trigger persistent `prange` worker pool initialization in the parent process!
    ret_parent = par_scale_add_v76(src, dst, 3.0)
    assert ret_parent == n
    assert dst[0] == 1.0 and dst[10] == 31.0 and dst[n - 1] == float((n - 1) % 97) * 3.0 + 1.0

    # Fork AFTER `prange` threads are live; child MUST reset pool & run `prange` without hanging!
    r_fd, w_fd = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(r_fd)
        try:
            child_dst = array.array("d", [0.0] * n)
            rc1 = par_scale_add_v76(src, child_dst, 5.0)
            rc2 = par_scale_add_v76(src, child_dst, 7.0)
            ok = (
                rc1 == n
                and rc2 == n
                and child_dst[0] == 1.0
                and child_dst[10] == 71.0
                and child_dst[n - 1] == float((n - 1) % 97) * 7.0 + 1.0
            )
            os.write(w_fd, b"OK" if ok else b"BAD_VALUE")
            os.close(w_fd)
            os._exit(0 if ok else 2)
        except BaseException as exc:
            try:
                os.write(w_fd, f"ERR:{exc}".encode("utf-8")[:200])
                os.close(w_fd)
            except OSError:
                pass
            os._exit(3)

    os.close(w_fd)
    t0 = time.perf_counter()
    deadline = t0 + 5.0
    exited = False
    status = 0
    while time.perf_counter() < deadline:
        wpid, st = os.waitpid(pid, os.WNOHANG)
        if wpid == pid:
            exited = True
            status = st
            break
        time.sleep(0.01)

    if not exited:
        try:
            os.kill(pid, 9)
            os.waitpid(pid, 0)
        except OSError:
            pass
        os.close(r_fd)
        raise AssertionError("DEADLOCK DETECTED: forked child hung in `prange` for >5.0s!")

    payload = os.read(r_fd, 256).decode("utf-8", errors="replace")
    os.close(r_fd)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0 and payload == "OK", (
        f"Child prange failed: status={status}, payload={payload!r}"
    )

    # Also verify parent pool still works cleanly after child exited!
    dst2 = array.array("d", [0.0] * n)
    assert par_scale_add_v76(src, dst2, 2.0) == n
    assert dst2[10] == 21.0
    print(f"  [PASS] Forked child executed 2x `prange` (N={n}) cleanly in {dt_ms:.1f} ms (0 deadlocks!)")


def gate_2_multiprocess_lock_safe_cache(work_dir: Path) -> None:
    print("=== Gate 2: 8 Concurrent `spawn` Workers Compiling Same Fresh Kernel into Shared Cache ===")
    shared_cache = str(work_dir / "gate2_shared_cache")
    os.makedirs(shared_cache, exist_ok=True)

    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(8)
    t0 = time.perf_counter()
    results = []
    errors = []

    q: mp.Queue = ctx.Queue()
    procs = [
        ctx.Process(target=_spawn_worker_entry, args=(shared_cache, wid, barrier, q))
        for wid in range(8)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=60.0)
        if p.is_alive():
            p.terminate()
            p.join()
            raise AssertionError("Spawn worker timed out compiling shared cache entry!")
    while not q.empty():
        tag, val = q.get_nowait()
        if tag == "ok":
            results.append(val)
        else:
            errors.append(val)

    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert not errors, f"Concurrent cache workers failed: {errors}"
    assert len(results) == 8, f"Expected 8 results, got {len(results)}"
    shas = {r[2] for r in results}
    assert len(shas) == 1, f"Divergent PyVIR hashes across workers: {shas}"
    assert all(r[1] == 120.0 for r in results), f"Unexpected sums: {results}"

    # Verify zero stale `.tmp.*` files left behind in shared cache
    leftover_tmp = [p.name for p in Path(shared_cache).glob("*.tmp.*")]
    assert not leftover_tmp, f"Stale temp files left behind: {leftover_tmp}"
    print(
        f"  [PASS] 8/8 concurrent `spawn` workers compiled & verified shared kernel in {dt_ms:.0f} ms "
        f"(sha256={next(iter(shas))[:12]}.., 0 races, 0 stale temps)"
    )


def gate_3_cross_module_shared_borrow_registry(work_dir: Path) -> None:
    print("=== Gate 3: Shared Process-Wide Borrow Registry Across Two Distinct `.abi3.so` Modules ===")
    assert nytro._ensure_shared_runtime_loaded(), (
        "Expected shared `libnytro_runtime` DSO to be loaded via RTLD_GLOBAL!"
    )

    cdir = str(work_dir / "gate3_cache")

    @verified(cache_dir=cdir)
    def hold_mut_mod_a_v76(out: MutSlice[f64], passes: i64) -> i64:
        requires(len(out) >= 1)
        requires(passes >= 1)
        requires(passes <= 200000)
        ensures(result >= 1)
        for _p in range(0, passes):
            for i in range(0, len(out)):
                out[i] = out[i] + 1.0
        return len(out)

    @verified(cache_dir=cdir)
    def touch_mut_mod_b_v76(out: MutSlice[f64]) -> i64:
        requires(len(out) >= 1)
        ensures(result >= 1)
        for i in range(0, len(out)):
            out[i] = out[i] + 100.0
        return len(out)

    so_a = nytro.manifest(hold_mut_mod_a_v76)["so_path"]
    so_b = nytro.manifest(touch_mut_mod_b_v76)["so_path"]
    assert so_a != so_b, f"Expected two distinct `.abi3.so` modules, got same path: {so_a}"

    # >= 64 KiB buffer (16384 f64s = 128 KiB) ensures C11 abi3 shim releases the GIL during kernel execution!
    n = 16384
    buf = array.array("d", [0.0] * n)
    sub_view = memoryview(buf)[100:200]  # Overlapping mutable sub-slice!

    # Calibrate passes so Module A holds the exclusive borrow for ~200 ms with GIL released
    t_cal = time.perf_counter()
    hold_mut_mod_a_v76(buf, 200)
    cal_s = max(time.perf_counter() - t_cal, 1e-4)
    passes = max(1000, min(150000, int(0.25 / cal_s * 200)))
    for i in range(n):
        buf[i] = 0.0

    started = threading.Event()
    caught_aliasing = threading.Event()
    mod_a_err: list[BaseException] = []
    mod_b_msgs: list[str] = []

    def worker_a() -> None:
        try:
            started.set()
            hold_mut_mod_a_v76(buf, passes)
        except BaseException as exc:
            mod_a_err.append(exc)

    def worker_b() -> None:
        started.wait(timeout=5.0)
        deadline = time.perf_counter() + 5.0
        while time.perf_counter() < deadline:
            try:
                touch_mut_mod_b_v76(sub_view)
            except ValueError as exc:
                msg = str(exc)
                if "aliasing" in msg.lower() or "borrow" in msg.lower():
                    mod_b_msgs.append(msg)
                    caught_aliasing.set()
                    return
            time.sleep(0.001)

    ta = threading.Thread(target=worker_a)
    tb = threading.Thread(target=worker_b)
    ta.start()
    tb.start()
    ta.join(timeout=15.0)
    tb.join(timeout=15.0)

    assert not mod_a_err, f"Module A raised unexpectedly: {mod_a_err}"
    assert caught_aliasing.is_set(), (
        "Shared Borrow Registry FAILED to catch concurrent overlapping MutSlice across 2 `.abi3.so` modules!"
    )

    # After Module A exits and releases its borrow, Module B MUST succeed cleanly on the same buffer!
    before_100 = buf[100]
    rc_after = touch_mut_mod_b_v76(sub_view)
    assert rc_after == 100 and buf[100] == before_100 + 100.0
    print(
        f"  [PASS] Cross-module MutSlice overlap trapped between `{Path(so_a).name}` and `{Path(so_b).name}`: "
        f"{mod_b_msgs[0]}"
    )


def gate_4_inprocess_ffi_verifier(work_dir: Path) -> None:
    print("=== Gate 4: In-Process `libnytro_checker` C-FFI Verifier (<1 ms) + Tamper Rejection ===")
    ffi_fn = nytro._get_checker_ffi()
    assert ffi_fn is not None, "Expected `libnytro_checker` C-FFI shared library to be loaded!"

    cdir = str(work_dir / "gate4_cache")

    @verified(cache_dir=cdir)
    def ffi_target_v76(a: Slice[f64], b: Slice[f64]) -> f64:
        requires(len(a) >= 1)
        requires(len(b) == len(a))
        s: f64 = 0.0
        for i in range(0, len(a)):
            s += a[i] * b[i]
        return s

    mf = nytro.manifest(ffi_target_v76)
    cert_path = mf["cert_path"]
    pyvir_path = mf["pyvir_path"]
    smt2_path = mf["smt2_path"]
    so_path = mf["so_path"]
    assert "VERIFIED OK" in mf["checker_output"]
    assert "witnesses_bound=true" in mf["checker_output"]

    # Warmup + benchmark 50 in-process FFI verifications
    nytro._verify_cert_before_load(cert_path, pyvir_path, smt2_path, fn_name="ffi_target_v76")
    ffi_times_ms = []
    for _ in range(50):
        t0 = time.perf_counter()
        out = nytro._verify_cert_before_load(cert_path, pyvir_path, smt2_path, fn_name="ffi_target_v76")
        ffi_times_ms.append((time.perf_counter() - t0) * 1000.0)
        assert "VERIFIED OK" in out

    med_ffi_ms = statistics.median(ffi_times_ms)
    assert med_ffi_ms < 1.0, f"In-process FFI verifier too slow: {med_ffi_ms:.3f} ms >= 1.0 ms"

    # Measure fallback subprocess latency for comparison
    old_disable = os.environ.get("NYTRO_DISABLE_FFI_CHECKER")
    os.environ["NYTRO_DISABLE_FFI_CHECKER"] = "1"
    try:
        sub_times_ms = []
        for _ in range(5):
            t0 = time.perf_counter()
            out_sub = nytro._verify_cert_before_load(cert_path, pyvir_path, smt2_path, fn_name="ffi_target_v76")
            sub_times_ms.append((time.perf_counter() - t0) * 1000.0)
            assert "VERIFIED OK" in out_sub
    finally:
        if old_disable is None:
            os.environ.pop("NYTRO_DISABLE_FFI_CHECKER", None)
        else:
            os.environ["NYTRO_DISABLE_FFI_CHECKER"] = old_disable
    med_sub_ms = statistics.median(sub_times_ms)

    # Tamper Test A: tampered `.pyrcert` MUST be rejected in-process!
    tampered_cert = work_dir / "tampered.pyrcert"
    raw_cert = Path(cert_path).read_text(encoding="utf-8")
    tampered_cert.write_text(raw_cert.replace("UPPER_SLACK 1", "UPPER_SLACK 0"), encoding="utf-8")
    if tampered_cert.read_text(encoding="utf-8") == raw_cert:
        tampered_cert.write_text(raw_cert + "\nRULE UNKNOWN_FORGED 1\n", encoding="utf-8")
    try:
        nytro._verify_cert_before_load(str(tampered_cert), pyvir_path, smt2_path, fn_name="ffi_target_v76")
        raise AssertionError("Tampered `.pyrcert` was NOT rejected by in-process FFI checker!")
    except VerificationError as exc:
        assert exc.code == "CERT_CHECK_FAILED", f"Unexpected error code: {exc.code}"

    # Tamper Test B: 1-byte tampered `.abi3.so` MUST be rejected BEFORE `dlopen`!
    tamper_dir = work_dir / "tamper_so"
    tamper_dir.mkdir(parents=True, exist_ok=True)
    bad_so = tamper_dir / Path(so_path).name
    bad_sha = tamper_dir / f"{Path(so_path).name}.sha256"
    so_bytes = bytearray(Path(so_path).read_bytes())
    so_bytes[-1] ^= 0xFF
    bad_so.write_bytes(bytes(so_bytes))
    shutil.copy2(f"{so_path}.sha256", bad_sha)
    try:
        nytro._load_and_verify_so(
            mf["module"],
            "ffi_target_v76",
            mf["source"],
            str(bad_so),
            cert_path,
            pyvir_path,
            smt2_path,
            cache_hit=True,
        )
        raise AssertionError("Tampered `.abi3.so` was NOT rejected before dlopen!")
    except VerificationError as exc:
        assert exc.code == "BINARY_TAMPERED", f"Unexpected error code: {exc.code}"

    print(
        f"  [PASS] In-process FFI verifier median={med_ffi_ms:.3f} ms vs subprocess={med_sub_ms:.2f} ms "
        f"({med_sub_ms / max(med_ffi_ms, 1e-6):.1f}x faster!) + tampered `.pyrcert` & `.abi3.so` rejected"
    )


def gate_5_isa_cache_key_and_prebuilt_stdlib(work_dir: Path) -> None:
    print("=== Gate 5: ISA-Aware Cache Key & AOT `--prebuild-stdlib` Zero-Compiler Load ===")
    # 5A. ISA detection & cache-key discrimination
    isa_port = nytro.detect_cpu_isa(portable="1")
    isa_native = nytro.detect_cpu_isa(portable="0")
    assert isa_port == "portable", f"Expected 'portable', got {isa_port!r}"
    assert isa_native != "portable", f"Expected native ISA fingerprint, got {isa_native!r}"

    sample_src = "@verified\ndef f(x: Slice[f64]) -> f64:\n    return 0.0\n"
    k_port = nytro.compute_jit_cache_key(sample_src, "c", portable="1")
    k_nat = nytro.compute_jit_cache_key(sample_src, "c", portable="0")
    assert k_port != k_nat, f"Expected distinct keys for portable vs native, both {k_port}"

    k_avx512 = nytro.compute_jit_cache_key(sample_src, "c", arch="x86_64", portable="0", isa="avx512f")
    k_avx2 = nytro.compute_jit_cache_key(sample_src, "c", arch="x86_64", portable="0", isa="avx2")
    assert k_avx512 != k_avx2, "Expected distinct keys for avx512f vs avx2!"
    print(
        f"  [PASS] ISA cache key: native={isa_native} ({k_nat}) vs portable={isa_port} ({k_port}); "
        f"avx512f ({k_avx512}) != avx2 ({k_avx2})"
    )

    # 5B. Build an AOT prebuilt wheel with `--prebuild-stdlib` into a temp dir and verify structure
    pb_dist = work_dir / "prebuilt_dist"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "build_wheel.py"),
            "--skip-cargo",
            "--prebuild-stdlib",
            "--out-dir",
            str(pb_dist),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    wheels = list(pb_dist.glob("nytro-*.whl"))
    assert len(wheels) == 1, f"Expected 1 wheel in {pb_dist}, got {wheels}"
    wheel_path = wheels[0]

    pb_extract = work_dir / "prebuilt_extract"
    with zipfile.ZipFile(wheel_path, "r") as zf:
        pb_entries = [n for n in zf.namelist() if n.startswith("nytro/_prebuilt/")]
        pb_sos = [n for n in pb_entries if n.endswith(".abi3.so") or n.endswith(".pyd")]
        pb_certs = [n for n in pb_entries if n.endswith(".pyrcert")]
        pb_shas = [n for n in pb_entries if n.endswith(".sha256")]
        assert len(pb_sos) >= 10, f"Expected >= 10 prebuilt stdlib kernels, got {len(pb_sos)}"
        assert len(pb_certs) == len(pb_sos) and len(pb_shas) == len(pb_sos)
        for name in pb_entries:
            zf.extract(name, pb_extract)

    # 5C. Load prebuilt stdlib kernel in a ZERO-COMPILER subprocess (`CC=/nonexistent`, empty `PATH`, fresh cache!)
    prebuilt_root = pb_extract / "nytro" / "_prebuilt"
    fresh_cache = work_dir / "zero_cc_cache"
    zero_cc_env = {
        "PATH": "/nonexistent",
        "CC": "/nonexistent/no-cc-here",
        "PYTHONPATH": str(ROOT / "python"),
        "NYTRO_CACHE_DIR": str(fresh_cache),
        "NYTRO_PREBUILT_DIR": str(prebuilt_root),
        "NYTRO_CHECKER_LIB": str(nytro._checker_lib_path() or ""),
        "NYTRO_SHARED_RUNTIME_LIB": str(nytro._shared_runtime_lib_path() or ""),
    }
    probe_code = (
        "import array, time, nytro\n"
        "from nytro.stdlib import ml\n"
        "t0 = time.perf_counter()\n"
        "fn = ml.get_rmsnorm()\n"
        "load_ms = (time.perf_counter() - t0) * 1000.0\n"
        "mf = nytro.manifest(fn)\n"
        "assert mf.get('prebuilt_hit') is True, f'Expected prebuilt_hit=True, got {mf}'\n"
        "x = array.array('d', [1.0, 2.0, 3.0, 4.0])\n"
        "w = array.array('d', [1.0, 1.0, 1.0, 1.0])\n"
        "o = array.array('d', [0.0, 0.0, 0.0, 0.0])\n"
        "inv = fn(x, w, o, 1e-6)\n"
        "assert inv > 0.0 and abs(o[0] - inv) < 1e-9\n"
        "print(f'PREBUILT_OK load_ms={load_ms:.3f} inv={inv:.6f}')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        env=zero_cc_env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Zero-compiler prebuilt load failed!\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "PREBUILT_OK" in proc.stdout, proc.stdout
    # Confirm fresh_cache remained untouched (0 compiled files in NYTRO_CACHE_DIR!)
    assert not fresh_cache.exists() or not list(fresh_cache.glob("*.abi3.so")), (
        f"Compiler unexpectedly wrote into fresh cache: {list(fresh_cache.iterdir())}"
    )
    print(
        f"  [PASS] `--prebuild-stdlib` bundled {len(pb_sos)} verified kernels; "
        f"zero-compiler subprocess loaded & verified `ml.rmsnorm`: {proc.stdout.strip()}"
    )


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="nytro_v76_hardening_") as td:
        work_dir = Path(td)
        gate_1_fork_safe_prange(work_dir)
        gate_2_multiprocess_lock_safe_cache(work_dir)
        gate_3_cross_module_shared_borrow_registry(work_dir)
        gate_4_inprocess_ffi_verifier(work_dir)
        gate_5_isa_cache_key_and_prebuilt_stdlib(work_dir)
    print("\nALL 5 TRACK-A RUNTIME HARDENING & SOUNDNESS GATES PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
