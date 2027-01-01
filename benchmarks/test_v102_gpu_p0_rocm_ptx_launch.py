#!/usr/bin/env python3
"""Nytro GPU P0 hardening gate, driven through recording mock drivers (no GPU needed).

1. ROCm: zero-copy `kDLROCM` on the active HIP stream, arch-dependent MFMA (incl. `gfx950`), HSACO cache.
2. CUDA: `.maxnreg` / `.minnctapersm` hints and the statically audited zero-`.local` PTX stack.
3. CUDA: `cuLaunchKernelEx` + Programmatic Dependent Launch with `cuLaunchKernel` fallback.
4. The live-hardware scripts skip cleanly without a GPU, and their HSACO check works against the mock.

The mocks check ABI, control flow and launch arguments. They do NOT execute PTX or HIP code.
Each scenario runs in its own process because driver state is per process.
"""

from __future__ import annotations

import ctypes
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (str(HERE), str(HERE.parent / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import nytro  # noqa: E402
from nytro import (  # noqa: E402
    MutSlice, MutSlice2D, Slice, Slice2D, bf16, cols, f32, finite, i64, prange, requires, rows, sqrt, verified,
)
from test_v77_dtypes_cuda_stream_interop import _DLPackTensorView  # noqa: E402

KDL_CUDA, KDL_ROCM = 2, 10
N = 1000


def _vec_scale(x: Slice[f32], out: MutSlice[f32], s: f32) -> i64:
    requires(len(x) >= 1 and len(out) == len(x))
    for i in prange(0, len(x)):
        out[i] = x[i] * s
    return len(x)


def _finite_scale(x: Slice[f32], out: MutSlice[f32]) -> i64:
    requires(len(x) >= 1 and len(out) == len(x))
    requires(finite(x))
    for i in prange(0, len(x)):
        out[i] = x[i] * f32(2.0)
    return len(x)


def _gemm(a: Slice2D[bf16], b: Slice2D[bf16], out: MutSlice2D[bf16]) -> i64:
    requires(rows(a) >= 1 and cols(a) >= 1 and rows(b) >= 1)
    requires(cols(b) == cols(a) and rows(out) == rows(a) and cols(out) == rows(b))
    for r in prange(0, rows(a)):
        for c in range(0, rows(b)):
            acc: f32 = f32(0.0)
            for k in range(0, cols(a)):
                acc += f32(a[r, k]) * f32(b[c, k])
            out[r, c] = bf16(acc)
    return rows(a)


def rmsnorm_2d_f32(x: Slice2D[f32], w: Slice[f32], out: MutSlice2D[f32], eps: f32) -> i64:
    requires(rows(x) >= 1 and cols(x) >= 1 and len(w) == cols(x))
    requires(rows(out) == rows(x) and cols(out) == cols(x) and eps > 0.0)
    for i in prange(0, rows(x)):
        ss: f32 = f32(0.0)
        for j in range(0, cols(x)):
            ss += x[i, j] * x[i, j]
        inv: f32 = f32(1.0) / sqrt(ss / f32(cols(x)) + eps)
        for j in range(0, cols(x)):
            out[i, j] = x[i, j] * inv * w[j]
    return rows(x)


class _Device(_DLPackTensorView):
    """Host array advertised as a GPU tensor; records the `stream=` its producer was handed."""

    def __init__(self, arr: np.ndarray, device_type: int, device_id: int = 0, code: int = 2) -> None:
        super().__init__(arr, code=code, bits=arr.itemsize * 8, device_type=device_type, device_id=device_id)
        self.ptr = arr.ctypes.data
        self.streams: List[Any] = []

    def __dlpack__(self, stream: Any = None) -> Any:
        self.streams.append(stream)
        return super().__dlpack__()


def _log(lib: str, reset: bool = True) -> List[str]:
    dll = ctypes.CDLL(lib)
    dll.mock_log.restype = ctypes.c_char_p
    out = dll.mock_log().decode().splitlines()
    if reset:
        dll.mock_reset()
    return out


def _x() -> np.ndarray:
    return np.arange(N, dtype=np.float32)


def _raises(fn: Any, *args: Any) -> str:
    try:
        fn(*args)
    except RuntimeError as e:
        return str(e)
    raise AssertionError("expected RuntimeError")


# --------------------------------------------------------------------------- children
def child_rocm_live() -> Dict[str, Any]:
    fn = verified(_vec_scale, backend="rocm")
    x, o = _Device(_x(), KDL_ROCM, 1), _Device(np.zeros(N, np.float32), KDL_ROCM, 1)
    assert fn(x, o, 2.0) == N
    first = x.streams[-1]
    _log(os.environ["NYTRO_ROCM_LIB"])
    nytro.rocm_set_stream(fn, 0)
    fn(x, o, 2.0)
    default = x.streams[-1]
    nytro.rocm_set_stream(fn, 0xBEEF0)
    fn(x, o, 2.0)
    log = _log(os.environ["NYTRO_ROCM_LIB"])
    return {"log": log, "streams": [first, default, x.streams[-1]], "ptr": x.ptr, "info": nytro.rocm_info(fn)}


def child_rocm_error() -> Dict[str, Any]:
    fn = verified(_vec_scale, backend="rocm")
    out = np.full(N, 7.0, np.float32)
    msg = _raises(fn, _Device(_x(), KDL_ROCM), _Device(out, KDL_ROCM), 2.0)
    try:
        fn(_Device(_x(), KDL_CUDA), _Device(out, KDL_CUDA), 2.0)
        cuda_rejected = False
    except (TypeError, ValueError, BufferError):
        cuda_rejected = True
    return {"msg": msg, "untouched": bool((out == 7.0).all()), "cuda_rejected": cuda_rejected}


def child_rocm_shapes() -> Dict[str, Any]:
    gemm, rms = verified(_gemm, backend="rocm"), verified(rmsnorm_2d_f32, backend="rocm")
    a, b, o = (np.zeros(s, np.uint16) for s in ((40, 24), (33, 24), (40, 33)))
    gemm(*(_Device(t, KDL_ROCM, code=4) for t in (a, b, o)))
    x, w, y = np.ones((5, 8), np.float32), np.ones(8, np.float32), np.zeros((5, 8), np.float32)
    err = ""
    try:
        rms(*(_Device(t, KDL_ROCM) for t in (x, w, y)), 1e-5)
    except RuntimeError as e:
        err = str(e)
    return {"log": _log(os.environ["NYTRO_ROCM_LIB"]), "err": err, "info": nytro.rocm_info(gemm)}


def child_rocm_host() -> Dict[str, Any]:
    fn = verified(_vec_scale, backend="rocm")
    fn(_x(), np.zeros(N, np.float32), 2.0)
    return {"log": _log(os.environ["NYTRO_ROCM_LIB"]), "info": nytro.rocm_info(fn)}


def child_rocm_finite() -> Dict[str, Any]:
    fn = verified(_finite_scale, backend="rocm")
    args = (_Device(_x(), KDL_ROCM), _Device(np.zeros(N, np.float32), KDL_ROCM))
    fn(*args)
    unchecked = nytro.rocm_info(fn)["device_finite_unchecked_count"]
    os.environ["NYTRO_ROCM_STRICT_FINITE"] = "1"
    try:
        fn(*args)
        strict = ""
    except Exception as e:  # noqa: BLE001
        strict = str(e)
    return {"unchecked": unchecked, "strict": strict}


def child_cuda() -> Dict[str, Any]:
    kw = json.loads(os.environ.get("CHILD_KW", "{}"))
    fn = verified(_vec_scale, backend="cuda", **kw)
    nytro.cuda_set_stream(fn, 0xC0DE0)
    x = _Device(_x(), KDL_CUDA)
    o = _Device(np.zeros(N, np.float32), KDL_CUDA)
    fn(x, o, 2.0)  # first call loads modules and the one-time scratch buffer
    load = [line for line in _log(os.environ["NYTRO_CUDA_LIB"]) if line.startswith("module")]
    fn(x, o, 2.0)
    return {"load": load, "log": _log(os.environ["NYTRO_CUDA_LIB"]), "ptr": x.ptr, "info": nytro.cuda_info(fn)}


# --------------------------------------------------------------------------- parent
def _launches(r: Dict[str, Any]) -> List[str]:
    return [line for line in r["log"] if line.startswith("launch")]


def main() -> None:
    td = Path(tempfile.mkdtemp(prefix="nytro_v102_"))
    try:
        _run(td)
    finally:
        shutil.rmtree(td, ignore_errors=True)


def _run(td: Path) -> None:
    libs = {"cuda": ["-DMOCK_CUDA"], "cuda_no_ex": ["-DMOCK_CUDA", "-DMOCK_NO_EX"], "hip": []}
    cc = os.environ.get("CC", "cc")
    for name, flags in libs.items():
        subprocess.run([cc, "-shared", "-fPIC", "-O1", *flags, str(HERE / "gpu_mock_driver.c"), "-o", str(td / f"{name}.so")], check=True)
    base = {k: v for k, v in os.environ.items() if not k.startswith(("NYTRO_CUDA_", "NYTRO_ROCM_", "MOCK_"))}
    base["NYTRO_CACHE_DIR"] = str(td / "jit")

    def run(name: str, **env: str) -> Dict[str, Any]:
        full = dict(base, NYTRO_ROCM_LIB=str(td / "hip.so"), NYTRO_HIPRTC_LIB=str(td / "hip.so"), NYTRO_CUDA_LIB=str(td / "cuda.so"))
        full.setdefault("NYTRO_ROCM_CACHE_DIR", str(td / f"hsaco_{name}_{abs(hash(tuple(sorted(env.items()))))}"))
        full.update(env)
        p = subprocess.run([sys.executable, __file__, "--child", name], env=full, capture_output=True, text=True, timeout=300)
        assert p.returncode == 0, f"{name} {env}\n{p.stdout}\n{p.stderr}"
        return json.loads(p.stdout.splitlines()[-1])

    with ThreadPoolExecutor(4) as ex:
        # Build each extension once before fanning out over the shared JIT cache.
        warm = [ex.submit(run, n, MOCK_ARCH="gfx942") for n in ("rocm_live", "rocm_shapes", "rocm_finite", "cuda")]
        live, cdna3, fin, plain = (f.result() for f in warm)
        hints = json.dumps({"maxnreg": 64, "max_occupancy": 4})
        jobs = {
            "cdna4": ("rocm_shapes", {"MOCK_ARCH": "gfx950:sramecc+:xnack-", "MOCK_ARCH_OFFSET": "900"}),
            "rdna4": ("rocm_shapes", {"MOCK_ARCH": "gfx1201"}),
            "unknown": ("rocm_shapes", {}),
            "error": ("rocm_error", {"MOCK_ARCH": "gfx942", "MOCK_LAUNCH_RC": "1"}),
            "pdl": ("cuda", {"NYTRO_CUDA_PDL": "1", "MOCK_SPILL": "48"}),
            "pdl_no_ex": ("cuda", {"NYTRO_CUDA_PDL": "1", "NYTRO_CUDA_LIB": str(td / "cuda_no_ex.so")}),
            "pdl_sm89": ("cuda", {"NYTRO_CUDA_PDL": "1", "MOCK_CC": "8"}),
            "pdl_rejected": ("cuda", {"NYTRO_CUDA_PDL": "1", "MOCK_REJECT_PDL": "1"}),
            "hints": ("cuda", {"CHILD_KW": hints}),
            "pdl_kw": ("cuda", {"CHILD_KW": json.dumps({"pdl": True})}),
            "pdl_kw_off": ("cuda", {"CHILD_KW": json.dumps({"pdl": True}), "NYTRO_CUDA_PDL": "0"}),
        }
        fut = {k: ex.submit(run, n, **e) for k, (n, e) in jobs.items()}
        r = {k: f.result() for k, f in fut.items()}

    # 1. ROCm zero-copy on the active stream; no allocation, copy or sync
    assert not [x for x in live["log"] if x.split()[0] in ("malloc", "memcpy", "sync")], live["log"]
    launches = _launches(live)
    assert len(launches) == 2 and f"stream=0 arg0={live['ptr']} dev=1" in launches[0], launches
    assert f"4,1,1 256,1,1 stream={0xBEEF0} arg0={live['ptr']} dev=1" in launches[1], launches
    assert live["log"][-1] == "set_device 0", "caller's current device must be restored"
    assert live["streams"] == [None, 0, 0xBEEF0], live["streams"]
    assert live["info"]["zero_copy_device_dispatches"] == 3 and live["info"]["active_stream"] == 0xBEEF0
    e = r["error"]
    assert "live GPU device tensor" in e["msg"] and e["untouched"] and e["cuda_rejected"], e
    assert fin["unchecked"] == 1 and "NYTRO_ROCM_STRICT_FINITE" in fin["strict"], fin
    print("[PASS] Gate 1/5: kDLROCM zero-copy launch, HIP stream handoff, device restore, fail-closed errors")

    # 2. Architecture-dependent code and launch shape
    for res, mfma in ((cdna3, True), (r["cdna4"], True), (r["rdna4"], False), (r["unknown"], False)):
        assert res["info"]["mfma"] is mfma, res["info"]
        assert ("3,3,1 64,1,1" if mfma else "3,3,1 16,16,1") in _launches(res)[0], res["log"]
        assert any(f"-DNYTRO_HIP_MFMA={int(mfma)}" in x for x in res["log"]), res["log"]
        assert bool(res["err"]) is not mfma, (res["info"], res["err"])
    assert r["cdna4"]["info"]["gcn_arch"] == "gfx950:sramecc+:xnack-"

    # HSACO resolution order: prebuilt -> cache -> hiprtc
    cache, pre = td / "hsaco", td / "prebuilt"
    env = {"MOCK_ARCH": "gfx950", "NYTRO_ROCM_CACHE_DIR": str(cache)}

    def source(**kw: str) -> List[Any]:
        info = run("rocm_host", **dict(env, **kw))["info"]
        return [info["hsaco_source"], info["hiprtc_compiles"]]

    assert source() == ["hiprtc", 1] and source() == ["cache", 0]
    (entry,) = cache.iterdir()
    assert entry.name.endswith("-gfx950-70200000.hsaco") and entry.stat().st_mode & 0o777 == 0o600
    blob = entry.read_bytes()
    entry.write_bytes(blob[:-1] + bytes([blob[-1] ^ 1]))
    assert source() == ["hiprtc", 1], "corrupt cache entry must be recompiled"
    entry.chmod(0o666)
    assert source() == ["hiprtc", 1], "cache entry writable by others must be ignored"
    assert source(MOCK_HIP_VERSION="70300000") == ["hiprtc", 1], "runtime version is part of the key"
    pre.mkdir()
    (pre / (entry.name.rsplit("-", 1)[0] + ".hsaco")).write_bytes(b"HSACO prebuilt" + bytes(32))
    assert source(NYTRO_ROCM_HSACO_DIR=str(pre), NYTRO_HIPRTC_LIB="/nonexistent") == ["prebuilt", 0]
    host = run("rocm_host", **env)["log"]
    kinds = [x.split()[0] for x in host if x.split()[0] not in ("set_device", "module")]
    assert kinds == ["malloc", "memcpy", "malloc", "memcpy", "launch", "sync", "memcpy"], host
    print("[PASS] Gate 2/5: CDNA3/CDNA4 MFMA, RDNA4/unknown fallback shapes, HSACO prebuilt/cache/hiprtc order")

    # 3. PTX occupancy hints and zero-`.local` audit
    assert plain["info"]["zero_local_stack_proved"] is True and plain["info"]["max_local_bytes_per_thread"] == 0
    assert r["pdl"]["info"]["max_local_bytes_per_thread"] == 48, "driver-side register spills must stay visible"
    extra = r["hints"]["info"]["ptx_bytes"] - plain["info"]["ptx_bytes"]
    directives = len(".maxntid 256, 1, 1 .minnctapersm 4 .maxnreg 64 ")
    assert extra > 0 and extra % directives == 0, "hints must reach the loaded PTX and add nothing else"
    assert r["pdl"]["info"]["ptx_sha256"] == plain["info"]["ptx_sha256"], "PDL must not change the audited PTX"
    for bad in ({"maxnreg": 4}, {"max_occupancy": 0}, {"maxntid": (64,)}):
        try:
            verified(_vec_scale, backend="cuda", **bad)
        except Exception as exc:  # noqa: BLE001
            assert "CUDA_TUNING" in str(exc), exc
        else:
            raise AssertionError(f"accepted {bad}")
    try:
        verified(_vec_scale, backend="c", maxnreg=64)
    except ValueError:
        pass
    else:
        raise AssertionError("CUDA hints must be rejected on other backends")
    print("[PASS] Gate 3/5: PTX occupancy hints validated, zero-.local proof and spill telemetry exposed")

    # 4. PDL
    for key in ("pdl", "pdl_kw"):
        res = r[key]
        (load,) = res["load"]
        assert "sm=90 entries=" in load, load
        n_entries, n_waits = (int(t.split("=")[1]) for t in load.split()[2:])
        assert n_entries == n_waits > 0, "every PDL entry must wait on its predecessor"
        (launch,) = _launches(res)
        assert launch.startswith("launch_ex ") and launch.endswith(f"stream={0xC0DE0} arg0={res['ptr']} attrs=1 id=6 flag=1"), launch
        assert res["info"]["pdl_active"] is True and res["info"]["pdl_launches"] == 2
    for res in (plain, r["hints"], r["pdl_no_ex"], r["pdl_sm89"], r["pdl_rejected"], r["pdl_kw_off"]):
        (launch,) = _launches(res)
        assert launch.startswith("launch ") and f"stream={0xC0DE0} arg0={res['ptr']}" in launch, launch
        assert res["info"]["pdl_active"] is False and "waits=0" in res["load"][-1]
    for res in (plain, r["pdl"]):
        assert not [x for x in res["log"] if not x.startswith("launch")], res["log"]
    assert r["pdl_no_ex"]["info"]["launch_kernel_ex"] is False
    print("[PASS] Gate 4/5: cuLaunchKernelEx PDL attribute + griddepcontrol.wait, with cuLaunchKernel fallback")

    # 5. Live-hardware scripts. An empty `torch` module stands in for "no PyTorch" on any machine.
    import verify_rocm_live

    (td / "no_torch").mkdir()
    (td / "no_torch" / "torch.py").write_text("raise ImportError\n")
    for name in ("verify_hopper_pdl_live.py", "verify_rocm_live.py"):
        for flags, rc in (([], 0), (["--require-gpu"], 1)):
            env = dict(base, PYTHONPATH=str(td / "no_torch"))
            p = subprocess.run([sys.executable, str(HERE / name), *flags], env=env, capture_output=True, text=True, timeout=300)
            assert p.returncode == rc and p.stdout.startswith("SKIP: PyTorch is not installed"), (name, flags, p)
    mock_env = {"NYTRO_ROCM_LIB": str(td / "hip.so"), "NYTRO_HIPRTC_LIB": str(td / "hip.so"), "MOCK_ARCH": "gfx942"}
    with mock.patch.dict(os.environ, dict(base, **mock_env), clear=True):
        verify_rocm_live.check_hsaco()
    print("[PASS] Gate 5/5: live-hardware scripts skip without a GPU; HSACO compile/cache/prebuilt check")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--child"]:
        print(json.dumps(globals()[f"child_{sys.argv[2]}"]()))
    else:
        main()
