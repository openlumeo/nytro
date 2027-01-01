#!/usr/bin/env python3
"""Nytro P1 gate: MXFP8 / MXFP4 numerics, plugin registry, roofline receipts, fixed-order TP reduction.

CUDA kernels are checked by evaluating their emitted PTX in software (`ptx_eval.py`), and the CUDA paths of
`nytro.testing` against the mock driver from the v102 gate. Neither replaces a run on a real GPU.
"""

from __future__ import annotations

import csv
import importlib.metadata
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import types
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (str(HERE), str(HERE.parent / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import nytro  # noqa: E402
from nytro import MutSlice, Slice, ensures, f32, finite, i64, plugins, prange, requires, testing  # noqa: E402
from nytro.stdlib import mxfp, reduce  # noqa: E402
from ptx_eval import embedded_ptx, run_ptx  # noqa: E402

FLT_MAX = float(np.finfo(np.float32).max)
TWO = Fraction(2)


def _rejects(exc: type, fn: Callable[..., Any], *args: Any, match: str = "", **kw: Any) -> Any:
    try:
        fn(*args, **kw)
    except exc as e:
        assert match in str(e), (match, str(e))
        return e
    raise AssertionError(f"expected {exc.__name__} ({match})")


def _ptx(getter: Any) -> str:
    fn = getter("cuda")
    assert nytro.cuda_info(fn)["zero_local_stack_proved"] is True, getter.__name__
    return embedded_ptx(nytro.manifest(fn)["so_path"])


# --------------------------------------------------------------------------- 1. MXFP reference (exact rationals)


def _e4m3(code: int) -> Optional[Fraction]:
    exp, man = (code >> 3) & 15, code & 7
    if code & 127 == 127:
        return None
    mag = Fraction(man, 512) if exp == 0 else Fraction(8 + man) * TWO ** (exp - 10)
    return -mag if code >> 7 else mag


E4M3 = [_e4m3(c) for c in range(256)]
_E2M1_MAG = [Fraction(0), Fraction(1, 2), Fraction(1), Fraction(3, 2), Fraction(2), Fraction(3), Fraction(4), Fraction(6)]
E2M1 = _E2M1_MAG + [-m for m in _E2M1_MAG]


def _expected_bits(table: List[Optional[Fraction]], code: int, scale: int, clamp: bool) -> Optional[int]:
    """Bit pattern of the decoded value, or None for NaN."""
    neg = code >= len(table) // 2
    v = table[code]
    if v is None or scale == 255:
        if not clamp:
            return None
        return 0x80000000 if v is not None and neg else 0
    v *= TWO ** (scale - 127)
    if abs(v) >= TWO**128:
        f = np.float32(FLT_MAX if clamp else math.inf)
        f = -f if neg else f
    else:
        f = np.float32(float(v))
        assert Fraction(float(f)) == v, "every in-range product must be exact in f32"
        f = np.copysign(f, np.float32(-1.0 if neg else 1.0))
    return int(f.view(np.uint32))


def _assert_bits(out: np.ndarray, want: List[List[Optional[int]]], what: str) -> None:
    bits, nan = out.view(np.uint32), np.isnan(out)
    for s, row in enumerate(want):
        for c, w in enumerate(row):
            assert (nan[s, c] if w is None else int(bits[s, c]) == w), (what, s, c, hex(bits[s, c]), w)


def _ref_quant(block: np.ndarray, mags: List[Fraction], sign_bit: int) -> Tuple[int, List[int]]:
    """Brute force: smallest non-saturating scale, then the nearest representable code, ties to even."""
    xs = [Fraction(float(v)) for v in block]
    peak = max(abs(v) for v in xs)
    scale = 127 if peak == 0 else next(s for s in range(255) if peak <= mags[-1] * TWO ** (s - 127))
    unit = TWO ** (scale - 127)
    codes = []
    for v, raw in zip(xs, block):
        # A code whose value would overflow f32 is not a candidate.
        best = min((abs(abs(v) - m * unit), c & 1, c) for c, m in enumerate(mags) if m * unit < TWO**128)
        codes.append(best[2] | (sign_bit if np.signbit(raw) else 0))
    return scale, codes


def _quant_blocks() -> List[np.ndarray]:
    rng = np.random.default_rng(0)
    f4 = np.float32
    blocks = [np.zeros(32, f4), np.full(32, -0.0, f4)]
    for _ in range(60):
        raw = rng.integers(0, 2**32, 32, dtype=np.uint32).view(f4)
        blocks.append(np.where(np.isfinite(raw), raw, f4(0)).astype(f4))
        blocks.append((rng.standard_normal(32) * 10.0 ** rng.integers(-44, 37)).astype(f4))
        blocks.append((rng.integers(-1024, 1024, 32) * 2.0 ** rng.integers(-149, 110)).astype(f4))  # ties
        blocks.append(rng.integers(0, 2**23, 32, dtype=np.uint32).view(f4).copy())  # subnormals
        top = (rng.random(32) * FLT_MAX).astype(f4)
        top[:3] = FLT_MAX, -FLT_MAX, -0.0
        blocks.append(top)
        mids = [float(E4M3[int(c)] + E4M3[int(c) + 1]) / 2 for c in rng.integers(0, 126, 32)]  # type: ignore[operator]
        blocks.append(np.array(mids, f4) * f4(2.0 ** int(rng.integers(-20, 20))))
    return blocks


def _aligned_to(a: np.ndarray, offset: int) -> np.ndarray:
    """Copy of `a` that starts `offset` bytes past a 64-byte boundary."""
    raw = np.empty(a.nbytes + 128, np.uint8)
    start = -raw.ctypes.data % 64 + offset
    out = raw[start:start + a.nbytes].view(a.dtype).reshape(a.shape)
    out[...] = a
    return out


def _same_bits(a: np.ndarray, b: np.ndarray) -> bool:
    na, nb = np.isnan(a), np.isnan(b)
    return bool((na == nb).all() and (a.view(np.uint32)[~na] == b.view(np.uint32)[~nb]).all())


def _check_flat_decode(fmt: str, clamp: bool, codes: np.ndarray, scales: np.ndarray, want: List[List[Optional[int]]]) -> None:
    """The table-free CUDA kernel for whole blocks: its PTX shape, and its bits against the exact values and the tables."""
    infix = "clamp_" if clamp else ""
    ptx = _ptx(getattr(mxfp, f"get_dequant_{fmt}_{infix}flat_f32"))
    assert "vec1d width=4" in ptx and "st.global.v4.f32" in ptx and "lut" not in ptx and ".local" not in ptx
    cpu = getattr(mxfp, f"get_dequant_{fmt}_{infix}f32")("c")
    shape = (len(want), len(want[0]))

    def run(c: np.ndarray, s: np.ndarray, flex: float, n: int) -> Tuple[np.ndarray, Dict[str, int]]:
        out = _aligned_to(np.full(n, 7, np.float32), 0)
        return out, run_ptx(ptx, n, codes=c.reshape(-1), scales=s.reshape(-1), flex=flex, out=out)

    c0, s0 = _aligned_to(codes, 0), _aligned_to(scales, 0)
    out, stats = run(c0, s0, 1.0, shape[0] * shape[1])
    _assert_bits(out.reshape(shape), want, f"{fmt} clamp={clamp} flat ptx")
    assert stats["global_loads"] == 2, "4 elements must take one load of codes and one of their shared scale byte"
    for flex in (0.5, 0.1, 3.0, 1e-38, 3e38):
        ref = np.empty(shape, np.float32)
        cpu(codes, scales, *mxfp._luts(fmt, clamp, mxfp._f32(flex)), ref)
        assert _same_bits(run(c0, s0, flex, ref.size)[0], ref.reshape(-1)), (fmt, clamp, flex)
        # Codes off the vector alignment take the scalar path.
        assert _same_bits(run(_aligned_to(codes, 1), s0, flex, ref.size)[0], ref.reshape(-1)), (fmt, clamp, flex, "scalar")
    rng = np.random.default_rng(7)
    rows, cols = (1024 if clamp else 4096), 4096
    c = rng.integers(0, 256, (rows, cols if fmt == "mxfp8" else cols // 2), np.uint8)
    s = rng.integers(0, 256, (rows, cols // 32), np.uint8)
    ref = np.empty((rows, cols), np.float32)
    cpu(c, s, *mxfp._luts(fmt, clamp, 1.0), ref)
    assert _same_bits(run(_aligned_to(c, 0), _aligned_to(s, 0), 1.0, ref.size)[0], ref.reshape(-1)), (fmt, clamp, "random")


def gate_mxfp() -> None:
    # Decode: every code x every scale byte, on the CPU kernel, the wrapper and the evaluated PTX.
    codes8 = np.tile(np.arange(256, dtype=np.uint8), (256, 1))
    scales8 = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 8, axis=1)
    codes4 = np.array([[lo | ((15 - lo) << 4) for lo in range(16)]] * 256, dtype=np.uint8)
    nibbles = [n for lo in range(16) for n in (lo, 15 - lo)]
    scales4 = np.arange(256, dtype=np.uint8)[:, None]
    cases = [
        ("mxfp8", codes8, scales8, E4M3, list(range(256)), mxfp.dequant_mxfp8_f32),
        ("mxfp4", codes4, scales4, E2M1, nibbles, mxfp.dequant_mxfp4_f32),
    ]
    for fmt, codes, scales, table, order, decode in cases:
        for mode in ("propagate", "clamp"):
            clamp = mode == "clamp"
            want = [[_expected_bits(table, c, s, clamp) for c in order] for s in range(256)]
            _assert_bits(decode(codes, scales, on_nonfinite=mode), want, f"{fmt} {mode} c")
            getter = getattr(mxfp, f"get_dequant_{fmt}_{'clamp_' if clamp else ''}f32")
            code_lut, scale_lut = mxfp._luts(fmt, clamp, 1.0)
            out = np.empty((256, len(order)), np.float32)
            run_ptx(_ptx(getter), 256, codes=codes, scales=scales, code_lut=code_lut, scale_lut=scale_lut, out=out)
            _assert_bits(out, want, f"{fmt} {mode} ptx")
            _check_flat_decode(fmt, clamp, codes, scales, want)

    # Quantize: exact against brute force on both backends, and never a NaN code for finite input.
    blocks = _quant_blocks()
    src = np.stack(blocks)
    for fmt, mags, sign, quant in (
        ("mxfp8", E4M3[:127], 128, mxfp.quant_mxfp8_u8),
        ("mxfp4", _E2M1_MAG, 8, mxfp.quant_mxfp4_u8),
    ):
        ref = [_ref_quant(b, mags, sign) for b in blocks]  # type: ignore[arg-type]
        ref_codes = np.array([c for _, c in ref], np.uint8)
        if fmt == "mxfp4":
            ref_codes = ref_codes[:, 0::2] | (ref_codes[:, 1::2] << 4)
        codes, scales = quant(src)
        assert (scales[:, 0] == [s for s, _ in ref]).all() and (codes == ref_codes).all(), fmt
        pc, ps = np.empty_like(codes), np.empty_like(scales)
        run_ptx(_ptx(getattr(mxfp, f"get_quant_{fmt}_u8")), len(src), src=src, out_codes=pc, out_scales=ps)
        assert (pc == codes).all() and (ps == scales).all(), f"{fmt} ptx"
        back = getattr(mxfp, f"dequant_{fmt}_f32")(codes, scales)
        again = quant(back)
        assert (getattr(mxfp, f"dequant_{fmt}_f32")(*again) == back).all(), "requantizing must be lossless"

        # Non-finite input: rejected on the host; marked with the NaN scale where the host cannot check.
        bad = np.ones((1, 64), np.float32)
        for v in (np.nan, np.inf, -np.inf):
            bad[0, 40] = v
            _rejects(ValueError, quant, bad, match="finite(src)")
            pc, ps = np.empty((1, codes.shape[1] * 2), np.uint8), np.empty((1, 2), np.uint8)
            run_ptx(_ptx(getattr(mxfp, f"get_quant_{fmt}_u8")), 1, src=bad, out_codes=pc, out_scales=ps)
            assert ps[0, 0] != 255 and ps[0, 1] == 255

    # Fail-closed decode, and shape / dtype validation.
    one = np.array([127], np.uint8)
    for code, scale in ((0x7F, 127), (0xFF, 127), (0, 255), (0x7E, 254)):
        _rejects(ValueError, mxfp.dequant_mxfp8_f32, np.array([code], np.uint8), np.array([scale], np.uint8), match="not finite")
    _rejects(ValueError, mxfp.dequant_mxfp4_f32, np.array([0x07], np.uint8), np.array([254], np.uint8), match="not finite")
    _rejects(ValueError, mxfp.dequant_mxfp8_f32, np.zeros(33, np.uint8), one, match="scales must have shape")
    _rejects(TypeError, mxfp.dequant_mxfp8_f32, np.zeros(3, np.int8), one, match="uint8")
    _rejects(ValueError, mxfp.quant_mxfp4_u8, np.ones(3, np.float32), match="even cols")
    _rejects(ValueError, mxfp.dequant_mxfp8_f32, np.zeros(3, np.uint8), one, out=np.zeros(3), match="out must be")
    _rejects(ValueError, mxfp.dequant_mxfp8_f32, np.zeros(3, np.uint8), one, on_nonfinite="ignore")
    for bad_scale in (0.0, -1.0, math.nan, math.inf):
        _rejects(ValueError, mxfp.FlexScale, bad_scale)

    # Scale metadata, short tail block and matrix products.
    rng = np.random.default_rng(1)
    w, x = rng.standard_normal((5, 70)).astype(np.float32), rng.standard_normal((70, 3)).astype(np.float32)
    codes, scales = mxfp.quant_mxfp8_u8(w)
    assert codes.shape == (5, 70) and scales.shape == (5, 3)
    dense = mxfp.dequant_mxfp8_f32(codes, scales)
    flexed = mxfp.dequant_mxfp8_f32(codes, mxfp.BlockScale(scales, mxfp.FlexScale(0.5)))
    assert (flexed == dense * np.float32(0.5)).all()
    ref_out = np.zeros((5, 3), np.float32)
    for k in range(70):
        ref_out += dense[:, k:k + 1] * x[k]
    got = mxfp.mxfp8_gemm_f32(codes, scales, x)
    assert (got == ref_out).all(), "gemm must equal the ordered f32 accumulation"
    assert (mxfp.mxfp8_matvec_f32(codes, scales, x[:, 0]) == got[:, 0]).all()
    code_lut, scale_lut = mxfp._luts("mxfp8", False, 1.0)
    out = np.empty_like(got)
    run_ptx(_ptx(mxfp.get_mxfp8_gemm_f32), 5, codes=codes, scales=scales, code_lut=code_lut, scale_lut=scale_lut, x=x, out=out)
    assert (out == got).all()
    codes[2, 7] = 0x7F
    _rejects(ValueError, mxfp.mxfp8_gemm_f32, codes, scales, x, match="not finite")
    assert np.isnan(mxfp.mxfp8_gemm_f32(codes, scales, x, on_nonfinite="propagate")[2]).all()
    print("[PASS] Gate 1/5: MXFP8/MXFP4 bit-exact for all codes x all E8M0 scales, RNE quantizers, fail-closed NaN (C + PTX)")


def gate_torch_ops() -> None:
    try:
        import torch
    except ImportError:
        print("[SKIP] Gate 2/5: torch not installed; MXFP custom ops not exercised")
        return
    from nytro.torch_bridge import register_mxfp_ops

    register_mxfp_ops(namespace="nytro_v103", backend="c")
    ops = torch.ops.nytro_v103
    x = torch.randn(3, 64)
    for fmt in ("mxfp8", "mxfp4"):
        quant, dequant = getattr(ops, f"quant_{fmt}"), getattr(ops, f"dequant_{fmt}")

        def roundtrip(t: Any, q: Any = quant, d: Any = dequant) -> Any:
            return d(*q(t), "propagate")

        want = roundtrip(x)
        assert torch.equal(want, torch.from_numpy(getattr(mxfp, f"dequant_{fmt}_f32")(*getattr(mxfp, f"quant_{fmt}_u8")(x.numpy()))))
        assert torch.equal(torch.compile(roundtrip, fullgraph=True, backend="aot_eager")(x), want)
        torch.library.opcheck(quant, (x,))
        torch.library.opcheck(dequant, (*quant(x), "clamp"))
        _rejects(ValueError, dequant, *quant(x), "raise", match="supports on_nonfinite")
    print("[PASS] Gate 2/5: MXFP torch custom ops match, opcheck clean, torch.compile(fullgraph=True)")


# --------------------------------------------------------------------------- 3. plugins


def scale_add(x: Slice[f32], out: MutSlice[f32]) -> i64:
    requires(len(x) >= 1 and len(out) == len(x))
    requires(finite(x))
    ensures(result >= 1)  # noqa: F821
    for i in prange(0, len(x)):
        out[i] = x[i] * f32(2.0)
    return len(x)


GOOD_PTX = b".version 7.8\n.target sm_80\n.address_size 64\n.visible .entry k() {\n    ret;\n}\n"
LOCAL_PTX = GOOD_PTX.replace(b"    ret;", b"    .local .align 8 .b8 depot[64];\n    ret;")


def _backend(name: str = "tileir", blob: bytes = GOOD_PTX, sha: Optional[str] = None, **manifest: Any) -> Any:
    seen: List[plugins.CompileRequest] = []

    def compile_(req: plugins.CompileRequest) -> str:
        seen.append(req)
        path = os.path.join(req.out_dir, "kernel.bin")
        Path(path).write_bytes(b"\x7fOBJ\0\xff\xfe" + blob + b"\0tail")
        return path

    def load(path: str) -> Any:
        def scale_add(x: Any, out: Any) -> int:
            out[:] = x * 2
            return len(x)

        mf = {"pyvir_sha256": sha or seen[-1].pyvir_sha256, "backend": name, **manifest}
        return types.SimpleNamespace(__nytro_manifest__=lambda: mf, scale_add=scale_add)

    return plugins.BackendPlugin(name=name, compile=compile_, load=load)


class _Registry:
    """Entry points served from memory, in both the Python 3.9 and the 3.10+ return shape."""

    def __init__(self, *entries: Tuple[str, str, Any], legacy: bool) -> None:
        self.module = types.ModuleType("nytro_v103_plugins")
        eps = []
        for i, (group, name, obj) in enumerate(entries):
            setattr(self.module, f"P{i}", obj)
            eps.append(importlib.metadata.EntryPoint(name, f"nytro_v103_plugins:P{i}", group))
        if legacy:
            result: Any = {}
            for ep in eps:
                result.setdefault(ep.group, []).append(ep)
        else:
            result = types.SimpleNamespace(select=lambda group: [e for e in eps if e.group == group])
        self.patches = [
            mock.patch.object(importlib.metadata, "entry_points", lambda: result),
            mock.patch.dict(sys.modules, {"nytro_v103_plugins": self.module}),
        ]

    def __enter__(self) -> None:
        for p in self.patches:
            p.start()

    def __exit__(self, *exc: Any) -> None:
        for p in reversed(self.patches):
            p.stop()


def _code(want: str, fn: Callable[..., Any], *args: Any) -> None:
    e = _rejects(plugins.PluginError, fn, *args)
    assert e.code == want, (want, e.code, str(e))


def gate_plugins(td: Path) -> None:
    be, pk = plugins.BACKEND_GROUP, plugins.PACK_GROUP
    kernel = mxfp.get_quant_mxfp8_u8("c")
    kname, sha = kernel.__name__, nytro.manifest(kernel)["pyvir_sha256"]

    def pack(key: str = kname, **kw: Any) -> Any:
        return plugins.StdlibPack("omni", {key: plugins.PackKernel(**{"pyvir_sha256": sha, "factory": lambda: kernel, **kw})})

    # Discovery and loading, in both entry-point API shapes.
    for legacy in (False, True):
        with _Registry((be, "tileir", _backend()), (pk, "omni", pack()), legacy=legacy):
            assert [(p.name, p.group, p.error) for p in plugins.list_plugins()] == [("tileir", be, None), ("omni", pk, None)]
            fn = plugins.load_backend_plugin("tileir").compile(scale_add)
            x, out = np.arange(4, dtype=np.float32), np.zeros(4, np.float32)
            assert fn(x, out) == 4 and (out == 2 * x).all()
            assert nytro.manifest(fn)["backend"] == "tileir" and "VERIFIED" in nytro.verify_certificate(fn).upper()
            loaded = plugins.load_stdlib_pack("omni")
            assert loaded.kernels[kname] is kernel
            assert isinstance(loaded.kernels, types.MappingProxyType)
            _code("PLUGIN_NOT_FOUND", plugins.load_stdlib_pack, "absent")

    # Bad registrations are listed with a reason, never imported, and cannot be loaded.
    entries = [(be, n, _backend()) for n in ("cuda", "Bad Name", "twin", "twin", "a-b", "a_b")]
    with _Registry(*entries, legacy=False):
        assert all(p.error for p in plugins.list_plugins()) and len(plugins.list_plugins()) == 6
        for name in ("cuda", "Bad Name", "twin", "a-b", "a_b"):
            _code("PLUGIN_BAD_REGISTRATION", plugins.load_backend_plugin, name)

    # Malformed or unverifiable packs.
    def plain(x: Any) -> Any:
        return x

    # A record claiming to be a verified kernel, planted in the registry for a plain Python function.
    forged = types.FunctionType(plain.__code__, {}, kname)
    nytro._REGISTRY[forged] = dict(nytro.manifest(kernel))
    other = nytro.manifest(mxfp.get_quant_mxfp4_u8("c"))["pyvir_sha256"]
    bad_packs = {
        "PLUGIN_MALFORMED": [
            {"name": "omni"}, plugins.StdlibPack("other", pack().kernels), plugins.StdlibPack("omni", {}),
            pack(pyvir_sha256=""), pack(pyvir_sha256=sha.upper()), pack(pyvir_sha256=None), pack(factory=None),
            pack(bundle="x"), pack(key="not an id"),
        ],
        "PLUGIN_API_VERSION": [plugins.StdlibPack("omni", pack().kernels, api_version=2)],
        "PLUGIN_UNVERIFIED": [pack(factory=lambda: plain), pack(factory=lambda: forged), pack(key="renamed")],
        "PLUGIN_HASH_MISMATCH": [pack(pyvir_sha256=other)],
    }
    try:
        for code, packs in bad_packs.items():
            for p in packs:
                with _Registry((pk, "omni", p), legacy=False):
                    _code(code, plugins.load_stdlib_pack, "omni")
    finally:
        del nytro._REGISTRY[forged]
    # A certificate edited after the build, or taken from another kernel, is caught on load.
    rec = nytro.manifest(kernel)
    tampered = td / "tampered.pyrcert"
    tampered.write_text(Path(rec["cert_path"]).read_text().replace(sha, other))
    for edit in ({"cert_path": str(tampered)}, {"cert_path": nytro.manifest(mxfp.get_quant_mxfp4_u8("c"))["cert_path"]}):
        with mock.patch.dict(nytro._REGISTRY[kernel], edit), _Registry((pk, "omni", pack()), legacy=False):
            _rejects(nytro.VerificationError, plugins.load_stdlib_pack, "omni")

    # Backends that misreport, skip verification or emit `.local` PTX.
    def compile_with(desc: Any) -> Any:
        with _Registry((be, "tileir", desc), legacy=False):
            return plugins.load_backend_plugin("tileir").compile(scale_add)

    def unverifiable(x: Slice[f32], out: MutSlice[f32]) -> i64:
        requires(len(x) >= 1)
        for i in prange(0, len(x)):
            out[i] = x[i]
        return len(x)

    def boom(_: Any) -> str:
        raise RuntimeError("codegen crashed")

    _code("PLUGIN_PTX_AUDIT", compile_with, _backend(blob=LOCAL_PTX))
    _code("PLUGIN_PTX_AUDIT", compile_with, _backend(blob=GOOD_PTX + b"\0" + LOCAL_PTX))
    _code("PLUGIN_HASH_MISMATCH", compile_with, _backend(sha="0" * 64))
    _code("PLUGIN_MALFORMED", compile_with, _backend(backend="cuda"))
    _code("PLUGIN_COMPILE_FAILED", compile_with, plugins.BackendPlugin("tileir", boom))
    _code("PLUGIN_MALFORMED", compile_with, plugins.BackendPlugin("tileir", lambda req: rec["so_path"]))
    _code("PLUGIN_LOAD_FAILED", compile_with, plugins.BackendPlugin("tileir", _backend().compile))
    calls: List[Any] = []
    with _Registry((be, "tileir", plugins.BackendPlugin("tileir", lambda req: calls.append(req) or "")), legacy=False):
        backend = plugins.load_backend_plugin("tileir")
        _rejects(nytro.VerificationError, backend.compile, unverifiable, match="out-of-bounds")
        assert not calls, "an unproved kernel must never reach the plugin"

    # A real installed distribution shipping a proof bundle, found through unmocked entry points.
    src = td / "pack_kernel.py"
    src.write_text(
        "from nytro import *\n\n\n@verified\ndef triple(x: Slice[i64], out: MutSlice[i64]) -> i64:\n"
        "    requires(len(x) >= 1 and len(out) == len(x))\n    for i in prange(0, len(x)):\n"
        "        out[i] = x[i]\n    return len(x)\n"
    )
    cli, include = nytro._bin_path("nytro"), nytro._python_include_dir()
    build = [cli, "build", str(src), "--out-dir", str(td), "--runtime-lib", nytro._runtime_lib_path()]
    build += ["--python-include", include] if include else []
    for cmd in (build, [cli, "bundle", str(td / "pack_kernel")]):
        p = subprocess.run(cmd, capture_output=True, text=True)
        assert p.returncode == 0, p.stdout + p.stderr
    bundle_sha = nytro._sha256_file(str(td / "pack_kernel.pyvir"))
    site = td / "site"
    (site / "omni_pack-1.0.dist-info").mkdir(parents=True)
    (site / "omni_pack-1.0.dist-info" / "METADATA").write_text("Metadata-Version: 2.1\nName: omni-pack\nVersion: 1.0\n")
    (site / "omni_pack-1.0.dist-info" / "entry_points.txt").write_text(f"[{pk}]\nomni = omni_pack:PACK\n")
    (site / "omni_pack.py").write_text(
        "from nytro.plugins import PackKernel, StdlibPack\n"
        f"PACK = StdlibPack('omni', {{'triple': PackKernel({bundle_sha!r}, bundle={str(td / 'pack_kernel.nytro-bundle.json')!r})}})\n"
    )
    sys.path.insert(0, str(site))
    try:
        (info,) = [p for p in plugins.list_plugins() if p.name == "omni"]
        assert info.error is None and "omni_pack" not in sys.modules, "listing must not import plugins"
        out64 = np.zeros(3, np.int64)
        assert plugins.load_stdlib_pack("omni").kernels["triple"](np.arange(3), out64) == 3 and (out64 == [0, 1, 2]).all()
        with open(td / "pack_kernel.pyvir", "a") as f:
            f.write("\n")
        _rejects(nytro.VerificationError, plugins.load_stdlib_pack, "omni")
    finally:
        sys.path.remove(str(site))
    print("[PASS] Gate 3/5: plugin discovery, duplicate/malformed/unverified rejection, PTX audit without opt-out")


# --------------------------------------------------------------------------- 4. nytro.testing


def child_cuda() -> Dict[str, Any]:
    """Runs in its own process with the mock driver and a stand-in for the parts of torch.cuda we use."""
    from test_v102_gpu_p0_rocm_ptx_launch import KDL_CUDA, _Device, _vec_scale

    clock = [0.0]

    class Event:
        def __init__(self, enable_timing: bool) -> None:
            assert enable_timing
            self.t = 0.0

        def record(self) -> None:
            clock[0] += 0.5  # ms
            self.t = clock[0]

        def synchronize(self) -> None:
            pass

        def elapsed_time(self, end: Any) -> float:
            return float(end.t - self.t)

    class Device:
        def __init__(self, _: Any) -> None:
            pass

        def __enter__(self) -> None:
            pass

        def __exit__(self, *exc: Any) -> None:
            pass

    fake = types.ModuleType("torch")
    fake.__dict__.update(
        __version__="0-mock", device=str,
        cuda=types.SimpleNamespace(
            is_available=lambda: True, is_initialized=lambda: True, device=Device, Event=Event,
            synchronize=lambda: None, get_device_name=lambda d: "MockGPU",
        ),
    )
    kernel = nytro.verified(_vec_scale, backend="cuda")
    x, out = (_Device(np.ones(1000, np.float32), KDL_CUDA) for _ in range(2))
    with mock.patch.dict(sys.modules, {"torch": fake}):
        roof = testing.roofline_bench(
            lambda: kernel(x, out, 2.0), bytes_moved=8000, peak_gbps=100.0, rounds=4, inner=2, target_kernel=kernel
        )
        pair = testing.paired_bench(lambda: None, lambda: None, rounds=2)
    return {"roof": roof, "pair": pair}


def gate_testing(td: Path) -> None:
    # Pairing order, warmup and arithmetic, on a fake clock.
    trace: List[str] = []
    now = [0]

    def step(name: str, ns: int) -> Callable[[], None]:
        def fn() -> None:
            trace.append(name)
            now[0] += ns
        return fn

    with mock.patch.object(testing.time, "perf_counter_ns", lambda: now[0]):
        r = testing.paired_bench(step("a", 3000), step("b", 1500), rounds=4, inner=2, warmup=1, device="cpu")
        assert "".join(trace) == "aabb" + "bbaa" + "aabb" + "bbaa" + "aabb"
        assert (r["a_med_us"], r["b_med_us"], r["a_p95_us"], r["speedup"], r["delta_pct"]) == (3.0, 1.5, 3.0, 2.0, -50.0)
        assert len(r["a_samples_us"]) == 4 and r["device"] == "cpu" and r["timer"] == "perf_counter_ns"
        # 8000 B in 2 us = 4 GB/s; 4000 flops in 2 us = 0.002 TFLOP/s.
        roof = testing.roofline_bench(step("r", 2000), bytes_moved=8000, flops=4000, peak_gbps=8.0, peak_tflops=0.02, device="cpu")
    assert (roof["med_us"], roof["gbps"], roof["tflops"], roof["bound"], roof["pct_roofline"]) == (2.0, 4.0, 0.002, "memory", 50.0)
    assert roof["stack_delta_bytes"] is None, "an unmeasured stack must not be reported as 0"
    free = testing.roofline_bench(lambda: None, bytes_moved=8, rounds=2, device="cpu")
    assert free["pct_roofline"] is None and free["bound"] is None
    assert testing.paired_bench(lambda: None, lambda: None, rounds=2, warmup=0, flush_l2=True, device="cpu")["flush_l2"] is True
    for kw in ({"rounds": 0}, {"inner": 0}, {"warmup": -1}, {"device": "tpu"}):
        _rejects(ValueError, testing.paired_bench, step("x", 1), step("x", 1), **kw)
    _rejects(ValueError, testing.roofline_bench, step("x", 1), bytes_moved=1, peak_gbps=0.0)

    # Receipts
    js, cs = td / "r.json", td / "r.csv"
    testing.write_receipt([r, roof], js, cs)
    assert json.loads(js.read_text()) == [r, roof]
    rows = list(csv.DictReader(cs.open()))
    assert len(rows) == 2 and float(rows[1]["gbps"]) == 4.0 and rows[1]["stack_delta_bytes"] == "" and "a_samples_us" not in rows[0]
    _rejects(ValueError, testing.write_receipt, {"x": math.nan}, js)
    assert json.loads(js.read_text()) == [r, roof], "a rejected receipt must not touch the existing file"
    _rejects(ValueError, testing.write_receipt, r)

    # Importing and running on the CPU needs neither torch nor numpy.
    probe = (
        "import sys; sys.modules['numpy'] = sys.modules['torch'] = None\n"
        "import nytro; r = nytro.testing.paired_bench(lambda: 1, lambda: 2, rounds=2); nytro.plugins.list_plugins()\n"
        "assert r['device'] == 'cpu' and nytro.testing.roofline_bench(lambda: 1, bytes_moved=1, rounds=1)['stack_delta_bytes'] is None"
    )
    env = dict(os.environ, PYTHONPATH=str(HERE.parent / "python"))
    p = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr

    # CUDA path against the mock driver: clean, leaking, and with the limit query failing or missing.
    lib = td / "cuda.so"
    cc = os.environ.get("CC", "cc")
    subprocess.run([cc, "-shared", "-fPIC", "-O1", "-DMOCK_CUDA", str(HERE / "gpu_mock_driver.c"), "-o", str(lib)], check=True)

    def run(**extra: str) -> Dict[str, Any]:
        full = {**env, "NYTRO_CUDA_LIB": str(lib), "MOCK_SPILL": "48", **extra}
        q = subprocess.run([sys.executable, __file__, "--child"], env=full, capture_output=True, text=True, timeout=300)
        assert q.returncode == 0, q.stdout + q.stderr
        return json.loads(q.stdout.splitlines()[-1])

    clean = run()
    with ThreadPoolExecutor(2) as ex:
        leak, failed = ex.map(lambda e: run(**e), ({"MOCK_STACK_GROW": "256"}, {"MOCK_LIMIT_ERROR": "201"}))
    c = clean["roof"]
    assert c["device"] == "cuda" and c["timer"] == "torch.cuda.Event" and c["med_us"] == 250.0, c
    assert c["stack_limit_before_bytes"] == 1024 and c["stack_delta_bytes"] == 0
    assert c["zero_local_stack_proved"] is True and c["max_local_bytes_per_thread"] == 48 and len(c["pyvir_sha256"]) == 64
    assert clean["pair"]["timer"] == "torch.cuda.Event" and clean["pair"]["speedup"] == 1.0
    assert leak["roof"]["stack_delta_bytes"] == 256 * (3 + 4) * 2, leak["roof"]["stack_delta_bytes"]
    assert failed["roof"]["stack_delta_bytes"] is None
    print("[PASS] Gate 4/5: paired AB/BA + roofline math, JSON/CSV receipts, torch-free CPU, mock CUDA stack-leak detection")


# --------------------------------------------------------------------------- 5. tensor-parallel reduction


def gate_tp() -> None:
    rng = np.random.default_rng(2)
    tp, batch, hidden = 4, 32, 96
    # Mixed magnitudes make the f32 rank sum depend on its order.
    p = (rng.standard_normal((tp, batch, hidden)) * 10.0 ** rng.integers(-3, 4, (tp, batch, hidden))).astype(np.float32)
    w = rng.standard_normal(hidden).astype(np.float32)
    f = reduce.tp_fixed_order_sum_rmsnorm_f32
    full = f(p, w)

    s = p[0].copy()
    for r in range(1, tp):
        s = s + p[r]
    ref = s.astype(np.float64)
    ref = ref / np.sqrt((ref**2).mean(-1, keepdims=True) + 1e-6) * w
    rel = np.abs(full - ref) / np.abs(ref)
    assert rel.max() < 4 * 2.0**-24, rel.max()

    cert = nytro.read_certificate(reduce.get_tp_fixed_order_sum_rmsnorm_f32("c"))
    assert "RULE BATCH_INVARIANT" in cert and "RULE FP_FINITE" in cert
    for i in range(batch):
        assert (f(p[:, i:i + 1], w)[0] == full[i]).all(), "B=1 must equal the same row of B=32"
    perm = [2, 0, 3, 1]
    assert (f(p[perm], w, rank_ids=perm) == full).all()
    assert (f(p[perm], w) != full).any(), "the data must be order-sensitive for this test to mean anything"
    assert (f(p.reshape(tp, -1), w).reshape(batch, hidden) == full).all()
    assert (f(p.reshape(tp, 4, 8, hidden), w).reshape(batch, hidden) == full).all()

    # CUDA runs one kernel: both passes over a row in one thread block.
    ptx = _ptx(reduce.get_tp_fixed_order_sum_rmsnorm_coop_f32)
    assert ptx.count(".entry") == 1 and ".local" not in ptx
    for needle in ("shfl.sync.bfly.b32", ".shared", "ld.global.v4.f32", "st.global.v4.f32"):
        assert needle in ptx, needle

    def on_gpu(part: np.ndarray, weight: np.ndarray, offset: int = 0) -> Tuple[np.ndarray, np.ndarray]:
        n, h = part.shape[1:]
        out, status = _aligned_to(np.empty((n, h), np.float32), offset), np.full(n, 9, np.int32)
        run_ptx(ptx, n, partials=_aligned_to(part, offset), weight=_aligned_to(weight, offset), eps=1e-6, out=out, status=status)
        return out, status

    for rows_ in (slice(0, 32), slice(5, 6)):
        for offset in (0, 4):
            out, status = on_gpu(p[:, rows_], w, offset)
            assert (out == full[rows_]).all() and not status.any(), "PTX must match the C backend bit for bit"
    # Row lengths that are not a multiple of 4 leave most rows misaligned; the sum must not depend on that.
    for tp_, h in ((1, 1), (2, 1027), (5, 2050), (3, 4096)):
        q = (rng.standard_normal((tp_, 5, h)) * 10.0 ** rng.integers(-3, 4, (tp_, 5, h))).astype(np.float32)
        q[:, 1, 0] = 3e38 if tp_ > 1 else 1.0
        wh = rng.standard_normal(h).astype(np.float32)
        st = np.zeros(5, np.int32)
        ref_c = f(q, wh, out_status=st)
        out, status = on_gpu(q, wh)
        assert (out == ref_c).all() and (status == st).all() and st.tolist() == [0, int(tp_ > 1), 0, 0, 0], (tp_, h, st)
        for i in range(5):
            assert (on_gpu(q[:, i:i + 1], wh)[0][0] == out[i]).all(), "B=1 must equal the same row of B=5"

    # Leaving the f32 range is reported per row and never written as NaN / Inf.
    hot = np.ones((2, 3, 4), np.float32)
    hot[:, 1] = 3e38
    status = np.zeros(3, np.int32)
    out = f(hot, np.ones(4), out_status=status)
    assert status.tolist() == [0, 1, 0] and np.isfinite(out).all()
    _rejects(ValueError, f, hot, np.ones(4), match="left the f32 range")
    big = f(np.full((2, 1, 4), 1e38, np.float32), np.ones(4))
    assert np.allclose(big, 1.0), "squares beyond f32 must not zero the row"
    hot[0, 0, 0] = np.nan
    _rejects(ValueError, f, hot, np.ones(4), match="finite(partials)")
    for bad in ([0, 0, 1, 2], [0, 1, 2], [1, 2, 3, 4]):
        _rejects(ValueError, f, p, w, rank_ids=bad, match="permutation")
    _rejects(ValueError, f, p, w[:-1], match="partials must be")
    _rejects(ValueError, f, p, w, eps=0.0, match="eps")
    print("[PASS] Gate 5/5: fixed-order TP sum + RMSNorm bit-exact for B=1 vs B=32 and any arrival order (C + PTX)")


def main(only: List[str]) -> None:
    td = Path(tempfile.mkdtemp(prefix="nytro_v103_"))
    gates = {
        "mxfp": gate_mxfp,
        "torch": gate_torch_ops,
        "plugins": lambda: gate_plugins(td),
        "testing": lambda: gate_testing(td),
        "tp": gate_tp,
    }
    try:
        for name in only or gates:
            gates[name]()
    finally:
        shutil.rmtree(td, ignore_errors=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--child"]:
        print(json.dumps(child_cuda()))
    else:
        main(sys.argv[1:])
