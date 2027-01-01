"""Nytro Python Package (`import nytro`).

Provides the `@nytro.verified` JIT/AOT decorator that:
1. Parses, hygienically inlines `@verified` helper functions, and optimizes via `PyVIR` + `AEgraph`.
2. Verifies memory safety, `i64`/`i32` overflow absence, division non-zero, Higham SIMD bounds,
   2D shapes, GPU race-freedom, and non-vacuous specs via Tier-0 Flux + foundational `nytro-check`.
3. Caches compiled `.abi3.so` + `.pyrcert` + `.pyvir` + `.smt2` under a zero-TCB Proof-CAS:
   every cache hit replays `.pyrcert` through `nytro-check` (completeness + witness binding)
   and validates the embedded `__nytro_manifest__()` SHA-256 hash inside `.abi3.so`.
4. Returns the raw CPython `METH_FASTCALL` C function directly (ZERO Python wrapper overhead!).
"""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
from dataclasses import dataclass
import functools
import hashlib
import hmac
import importlib.util
import inspect
import json
import math
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
import sysconfig
import textwrap
import threading
import time
from typing import Any, Dict, Generic, Iterator, List, Optional, Sequence, Set, Tuple, TypeVar, get_args, get_origin

__version__ = "4.5.0"

# Explicit API stability tiers (`stable` | `experimental` | `internal`)
STABILITY_TIERS: Dict[str, str] = {
    "verified": "stable",
    "verified_struct": "stable",
    "verified_udf": "stable",
    "nytro-check": "stable",
    "backend:c": "stable",
    "backend:rust": "stable",
    "backend:metal": "stable",
    "stdlib": "stable",
    "doctor": "stable",
    "diff-proofs": "stable",
    "fix": "stable",
    "lsp": "stable",
    "torch_nn": "stable",
    "patch_huggingface": "stable",
    "patch_training": "stable",
    "serve": "stable",
    "kernel_table": "stable",
    "batch_invariant": "stable",
    "repair_hooks": "stable",
    "proof_events": "stable",
    "conformance": "stable",
    "load_verified_bundle": "stable",
    "translation_validation": "experimental",
    "backend:cuda": "experimental",
    "backend:rocm": "experimental",
    "backend:lean4": "experimental",
    "llm.speculative": "experimental",
    "metal_batch": "experimental",
    "cuda_batch": "experimental",
}

T = TypeVar("T")


class Secret(Generic[T]):
    """Compile-time secret taint marker (`Secret[Slice[u8]]` / `Secret[i64]`) proving `RULE CONSTANT_TIME`."""


class Slice(Generic[T]):
    """Read-only zero-copy contiguous 1D buffer slice (`Slice[f64|f32|i64|i32|u8]`)."""


class MutSlice(Generic[T]):
    """Exclusive mutable zero-copy 1D buffer slice protected by the Active Borrow Registry."""


class Slice2D(Generic[T]):
    """Read-only zero-copy C-contiguous 2D matrix/tensor (`Slice2D[f64|f32|i64|i32|u8]`)."""


class MutSlice2D(Generic[T]):
    """Exclusive mutable zero-copy C-contiguous 2D tensor protected by the Active Borrow Registry."""


class Slice3D(Generic[T]):
    """Read-only zero-copy C-contiguous 3D tensor (`Slice3D[f64|f32|i64|i32|u8]`, shape `[D0, D1, D2]`)."""


class MutSlice3D(Generic[T]):
    """Exclusive mutable zero-copy C-contiguous 3D tensor protected by the Active Borrow Registry."""


class LocalArray(Generic[T]):
    """Compile-time-bounded stack scratch array (`local_array(T, N)`, `1 <= N <= 65536`)."""


def local_array(elem_ty: Any, length: int) -> List[Any]:
    """Runtime fallback for compile-time-bounded zero-initialized stack arrays."""
    zero: Any = 0.0 if elem_ty in (float, f64, f32, f16, bf16) else (False if elem_ty is bool else 0)
    return [zero] * int(length)


class u32(int):
    """Unsigned 32-bit type & runtime mask (`Slice[u32]` and `u32(x) == x & 0xFFFFFFFF`)."""

    def __new__(cls, x: int = 0) -> int:  # type: ignore[misc]
        return int(x) & 0xFFFFFFFF


def f32_to_u32(x: float) -> int:
    """Exact IEEE-754 float32 -> uint32 bitcast."""
    return int(struct.unpack("<I", struct.pack("<f", float(x)))[0])


def u32_to_f32(u: int) -> float:
    """Exact IEEE-754 uint32 -> float32 bitcast."""
    return float(struct.unpack("<f", struct.pack("<I", int(u) & 0xFFFFFFFF))[0])


def fp8_e4m3_to_f32(b: int) -> float:
    """Exact OCP / NVIDIA FP8 E4M3FN byte -> IEEE-754 float32 decoder."""
    u = int(b) & 0xFF
    s = (u >> 7) & 1
    e = (u >> 3) & 0xF
    m = u & 0x7
    if e == 0:
        v = float(m) * (1.0 / 512.0)
        return -v if s else v
    if e == 15 and m == 7:
        return float("nan")
    bits = (s << 31) | ((e + 120) << 23) | (m << 20)
    return float(struct.unpack("<f", struct.pack("<I", bits))[0])


def ushr(x: int, s: int) -> int:
    """Unsigned 64-bit logical right shift (`(x & 0xFFFFFFFFFFFFFFFF) >> s`)."""
    return (int(x) & 0xFFFFFFFFFFFFFFFF) >> int(s)


def popcount(x: int) -> int:
    """Population count of 64-bit integer (`0..=64`)."""
    return bin(int(x) & 0xFFFFFFFFFFFFFFFF).count("1")


def ctz(x: int) -> int:
    """Count trailing zeros of 64-bit integer (`0..=64`)."""
    v = int(x) & 0xFFFFFFFFFFFFFFFF
    if v == 0:
        return 64
    return (v & -v).bit_length() - 1


def bitrev(x: int, nbits: int) -> int:
    """Reverse the lowest `nbits` (`1..=16`) bits of `x` (RFC 1951 Huffman decoding)."""
    v = int(x)
    r = 0
    for _ in range(int(nbits)):
        r = (r << 1) | (v & 1)
        v >>= 1
    return r


def finite(x: Any) -> bool:
    """Floating-point finiteness contract (`requires(finite(x))` / `ensures(finite(result))`)."""
    if isinstance(x, (int, float)):
        return math.isfinite(x)
    return True


# Scalar type & cast aliases compatible with both runtime Python and Nytro static types
f64 = float
f32 = float
f16 = float
bf16 = float
i64 = int
i32 = int
i16 = int
i8 = int
u64 = int
u16 = int
u8 = int

# Builtin math & parallel loop aliases so editors & static type checkers resolve them cleanly
exp = math.exp
log = math.log
tanh = math.tanh
sin = math.sin
cos = math.cos
sqrt = math.sqrt
isfinite = math.isfinite
isnan = math.isnan
isinf = math.isinf
prange = range


def rows(mat: Any) -> int:
    """Return number of rows (`shape[0]`) of a `Slice2D` or `MutSlice2D`."""
    return int(mat.shape[0])


def cols(mat: Any) -> int:
    """Return number of columns (`shape[1]`) of a `Slice2D` or `MutSlice2D`."""
    return int(mat.shape[1])


def dim0(t: Any) -> int:
    """Return axis-0 length (`shape[0]`) of a `Slice3D` or `MutSlice3D`."""
    return int(t.shape[0])


def dim1(t: Any) -> int:
    """Return axis-1 length (`shape[1]`) of a `Slice3D` or `MutSlice3D`."""
    return int(t.shape[1])


def dim2(t: Any) -> int:
    """Return axis-2 length (`shape[2]`) of a `Slice3D` or `MutSlice3D`."""
    return int(t.shape[2])


def requires(cond: Any) -> None:
    """Static precondition marker (verified at compile time & enforced at Python boundary)."""


def ensures(cond: Any) -> None:
    """Static postcondition marker (formally proved by Nytro verifier)."""


def invariant(cond: Any) -> None:
    """Inductive `while`-loop invariant (proved at entry & preserved across iterations)."""


def decreases(measure: Any) -> None:
    """Well-founded `while`-loop termination measure (proved >= 0 and strictly decreasing)."""


def all_in(buf: Any, lo: float, hi: float) -> bool:
    """Every element of `buf` lies in `[lo, hi]` (constants; `f32`/`f64` buffers also reject NaN)."""
    return True


def shape_2d(buf: Any, rows: int, cols: int) -> bool:
    """2D row-major matrix shape contract (`len(buf) == rows * cols`)."""
    return True


def gpu_grid(n: Any) -> bool:
    """Parallel GPU grid marker proving zero cross-thread WAW/WAR/RAW data races."""
    return True


def fp_reassoc_tol(tol: float) -> bool:
    """Explicit Higham IEEE-754 relative error tolerance enabling verified 4-lane SIMD reduction."""
    return True


def batch_invariant(out: Any) -> bool:
    """Structural postcondition (`RULE BATCH_INVARIANT`): row `r` of `out` is independent of batch size `rows(...)`."""
    return True


class VerificationError(Exception):
    """Raised at `@verified` decoration time when Nytro rejects an unsafe or gaming kernel."""

    def __init__(
        self,
        message: str,
        code: str = "VERIFY_FAIL",
        line: Optional[int] = None,
        col: Optional[int] = None,
        counterexample: Optional[str] = None,
        z3_model: Optional[Dict[str, str]] = None,
        suggestion: Optional[str] = None,
        caret_diagnostic: Optional[str] = None,
        raw_json: Optional[Dict[str, Any]] = None,
    ):
        self.base_message = message
        self.code = code
        self.line = line
        self.col = col
        self.counterexample = counterexample
        self.z3_model = z3_model
        self.suggestion = suggestion
        self.caret_diagnostic = caret_diagnostic
        self.raw_json = raw_json
        parts = [message]
        if z3_model:
            ce_str = ", ".join(f"{k}={v}" for k, v in z3_model.items())
            parts.append(f"counterexample (z3): {ce_str}")
        elif counterexample:
            parts.append(f"counterexample: {counterexample}")
        if suggestion:
            parts.append(f"help: {suggestion}")
        super().__init__(" | ".join(parts))


class ToolchainError(VerificationError):
    """Raised when a native compiler/linker/toolchain dependency is unavailable."""


# Metadata registry keyed by the returned native C function object (avoids Python wrapper overhead!)
_REGISTRY: Dict[Any, Dict[str, Any]] = {}

# Process-wide shared runtime (`libnytro_runtime`) & in-process verifier (`libnytro_checker`) handles
_SHARED_RUNTIME_LIB: Any = None
_SHARED_RUNTIME_LOADED: bool = False
_SHARED_RUNTIME_LOCK = threading.Lock()
_CHECKER_FFI_LOCK = threading.Lock()
_CHECKER_FFI_INITIALIZED: bool = False
_CHECKER_FFI_LIB: Any = None
_CHECKER_FFI_FN: Any = None
_CACHE_THREAD_LOCKS_GUARD = threading.Lock()
_CACHE_THREAD_LOCKS: Dict[str, threading.Lock] = {}


def _pkg_dir() -> str:
    return os.path.dirname(os.path.abspath(__file__))


def _repo_root() -> str:
    return os.path.dirname(os.path.dirname(_pkg_dir()))


def _shared_lib_candidates(base_name: str) -> Tuple[str, ...]:
    if sys.platform == "darwin":
        return (f"lib{base_name}.dylib",)
    if sys.platform == "win32":
        return (f"{base_name}.dll", f"lib{base_name}.dll")
    return (f"lib{base_name}.so",)


def _shared_runtime_lib_path() -> Optional[str]:
    if os.name == "nt":
        return None
    env_p = os.environ.get("NYTRO_SHARED_RUNTIME_LIB")
    if env_p and os.path.isfile(env_p):
        return os.path.realpath(env_p)
    for lib_name in _shared_lib_candidates("nytro_runtime"):
        for cand in (
            os.path.join(_pkg_dir(), "_bin", lib_name),
            os.path.join(_repo_root(), "target", "release", lib_name),
            os.path.join(_repo_root(), "target", "debug", lib_name),
        ):
            if os.path.isfile(cand):
                return os.path.realpath(cand)
    return None


def _ensure_shared_runtime_loaded() -> bool:
    """Load `libnytro_runtime.{dylib,so}` once with `RTLD_GLOBAL` so all `.abi3.so`
    modules share one Active Borrow Registry and one fork-safe `prange` thread pool."""
    global _SHARED_RUNTIME_LIB, _SHARED_RUNTIME_LOADED
    if _SHARED_RUNTIME_LOADED:
        return _SHARED_RUNTIME_LIB is not None
    with _SHARED_RUNTIME_LOCK:
        if _SHARED_RUNTIME_LOADED:
            return _SHARED_RUNTIME_LIB is not None
        _SHARED_RUNTIME_LOADED = True
        if os.name == "nt":
            return False
        path = _shared_runtime_lib_path()
        if not path:
            return False
        try:
            rtld_global = getattr(ctypes, "RTLD_GLOBAL", 0)
            _SHARED_RUNTIME_LIB = ctypes.CDLL(path, mode=rtld_global)
            return True
        except OSError:
            _SHARED_RUNTIME_LIB = None
            return False


def _checker_lib_path() -> Optional[str]:
    env_p = os.environ.get("NYTRO_CHECKER_LIB")
    if env_p and os.path.isfile(env_p):
        return os.path.realpath(env_p)
    for lib_name in _shared_lib_candidates("nytro_checker"):
        for cand in (
            os.path.join(_pkg_dir(), "_bin", lib_name),
            os.path.join(_repo_root(), "target", "release", lib_name),
            os.path.join(_repo_root(), "target", "debug", lib_name),
        ):
            if os.path.isfile(cand):
                return os.path.realpath(cand)
    return None


def _get_checker_ffi() -> Any:
    """Load `libnytro_checker` once and return its bound `nytro_check_verify_cert_c` callable, or None."""
    global _CHECKER_FFI_INITIALIZED, _CHECKER_FFI_LIB, _CHECKER_FFI_FN
    if _CHECKER_FFI_INITIALIZED:
        return _CHECKER_FFI_FN
    with _CHECKER_FFI_LOCK:
        if _CHECKER_FFI_INITIALIZED:
            return _CHECKER_FFI_FN
        _CHECKER_FFI_INITIALIZED = True
        path = _checker_lib_path()
        if not path:
            return None
        try:
            lib = ctypes.CDLL(path)
            fn = lib.nytro_check_verify_cert_c
            fn.argtypes = [
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_size_t,
            ]
            fn.restype = ctypes.c_int32
            _CHECKER_FFI_LIB = lib
            _CHECKER_FFI_FN = fn
            return fn
        except (OSError, AttributeError):
            _CHECKER_FFI_LIB = None
            _CHECKER_FFI_FN = None
            return None


# Eagerly load shared process-wide runtime on POSIX (zero heavy deps, ~50 KiB DSO).
_ensure_shared_runtime_loaded()


def _is_native_executable(path: str) -> bool:
    """Reject Python console-script wrappers (prevents infinite os.execv loops)."""
    if not os.path.isfile(path):
        return False
    try:
        with open(path, "rb") as f:
            head = f.read(256)
        if head.startswith(b"#!") and (b"python" in head.lower() or b"nytro._cli" in head):
            return False
    except OSError:
        return False
    return True


def _bin_path(name: str) -> str:
    env_key = f"NYTRO_{name.upper().replace('-', '_')}_BIN"
    if env_key in os.environ:
        cand = os.environ[env_key]
        if _is_native_executable(cand):
            return cand
        raise FileNotFoundError(f"Environment variable `{env_key}` points to invalid binary: {cand}")
    names = (f"{name}.exe", name) if os.name == "nt" else (name,)
    for nm in names:
        for candidate in (
            os.path.join(_pkg_dir(), "_bin", nm),
            os.path.join(_repo_root(), "target", "release", nm),
        ):
            if _is_native_executable(candidate):
                return candidate
    for nm in names:
        which = shutil.which(nm)
        if which and _is_native_executable(which):
            return which
    raise FileNotFoundError(
        f"Native Nytro binary `{name}` not found in `_bin/`, `{_repo_root()}/target/release/`, or PATH. "
        "Install a prebuilt Nytro wheel or build native binaries with `cargo build --release --workspace`."
    )


def load_verified_bundle(bundle_path: Any, *, timeout: float = 2.0) -> Any:
    """Recheck and load a trusted immutable Nytro extension bundle (`.nytro-bundle.json`).

    Works cross-platform on Linux, macOS, and Windows (using a low-overhead
    `posix_spawn` + `pidfd` fast path on Linux Python 3.13+ with default `SIGCHLD`,
    and a bounded-output portable `subprocess.Popen` fallback elsewhere).

    Each call verifies the binary, certificate, and PyVIR via `nytro-check --bundle`,
    requires `completeness_audited=true` and `witnesses_bound=true`, and checks the
    loaded extension's `__nytro_manifest__()` against the bundle and certificate.
    The `.smt2` sidecar is outside `--bundle` verification. `timeout` (in seconds)
    bounds the `nytro-check` subprocess. Trust the publisher, directory, and checker
    resolution (`NYTRO_NYTRO_CHECK_BIN`, build directory, or `PATH`). Never replace
    files in a loaded directory.
    """
    if (
        type(timeout) not in (int, float)
        or not 0 < timeout <= 2147483
        or not math.isfinite(timeout)
    ):
        raise ValueError("timeout must be positive and fit poll's millisecond range")
    try:
        from ._bundle import _load

        return _load(_bin_path("nytro-check"), bundle_path, timeout)
    except Exception as exc:
        raise VerificationError(
            f"Bundle load failed: {exc}", code="BUNDLE_LOAD_FAILED"
        ) from exc


def _runtime_lib_path() -> str:
    if "NYTRO_RUNTIME_LIB" in os.environ:
        return os.path.realpath(os.environ["NYTRO_RUNTIME_LIB"])
    for candidate in (
        os.path.join(_pkg_dir(), "_bin", "libnytro_runtime.a"),
        os.path.join(_repo_root(), "target", "release", "libnytro_runtime.a"),
    ):
        if os.path.isfile(candidate):
            return os.path.realpath(candidate)
    raise FileNotFoundError(
        f"Nytro runtime staticlib `libnytro_runtime.a` not found. "
        f"Run `cargo build --release` in {_repo_root()}."
    )


def _python_include_dir() -> str:
    if os.environ.get("NYTRO_PYTHON_INCLUDE"):
        return os.path.realpath(os.environ["NYTRO_PYTHON_INCLUDE"])
    inc = sysconfig.get_path("include")
    if inc and os.path.isfile(os.path.join(inc, "Python.h")):
        return os.path.realpath(inc)
    for cand in (
        "/opt/homebrew/opt/python@3.11/Frameworks/Python.framework/Versions/3.11/include/python3.11",
        "/Library/Developer/CommandLineTools/Library/Frameworks/Python3.framework/Versions/3.9/Headers",
    ):
        if os.path.isfile(os.path.join(cand, "Python.h")):
            return os.path.realpath(cand)
    return ""


def _default_cache_dir() -> str:
    if os.environ.get("NYTRO_CACHE_DIR"):
        return os.environ["NYTRO_CACHE_DIR"]
    repo_cache = os.path.join(_repo_root(), "build", "jit_cache")
    if os.path.isdir(os.path.join(_repo_root(), "crates")):
        return repo_cache
    return os.path.join(os.path.expanduser("~"), ".cache", "nytro")


def _normalize_struct_source(cls: type) -> str:
    raw = textwrap.dedent(inspect.getsource(cls))
    lines = raw.splitlines()
    cls_idx = 0
    for idx, ln in enumerate(lines):
        if ln.lstrip().startswith("class "):
            cls_idx = idx
            break
    body = "\n".join(lines[cls_idx:])
    return "@verified_struct\n" + body + "\n"


_PYR_FIELD_TO_NP_FMT: Dict[str, str] = {
    "i64": "<i8",
    "int": "<i8",
    "i32": "<i4",
    "i8": "<i1",
    "u8": "<u1",
    "f64": "<f8",
    "float": "<f8",
    "f32": "<f4",
    "f16": "<f2",
}


def _parse_struct_field_types(src: str) -> List[Tuple[str, str]]:
    fields: List[Tuple[str, str]] = []
    in_body = False
    for line in src.splitlines():
        s = line.strip()
        if not in_body:
            if s.startswith("class "):
                in_body = True
            continue
        if not s or s.startswith("#") or s.startswith('"""') or s.startswith("'''") or s == "pass":
            continue
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*:\s*([A-Za-z_][A-Za-z0-9_]*)", s)
        if m:
            fields.append((m.group(1), m.group(2)))
    return fields


def verified_struct(cls: Any = None) -> Any:
    """Declare a stack-allocated, formally verified value struct (`@verified_struct`).

    Fields must be Nytro scalar types (`i64`, `i32`, `i8`, `u8`, `f64`, `f32`, `f16`, `bool`).
    Supports local mutation (`st.pos += 1`), field contracts (`requires(q.bid_sz > 0.0)`,
    `requires(finite(q.bid))`, `ensures(result.filled >= 0)`), helper passing, zero-copy
    `Slice[Struct]` / `MutSlice[Struct]` over NumPy structured arrays (`cls.numpy_dtype()`),
    and transparent Python object packing/unpacking.
    """

    def _decorate(target_cls: type) -> type:
        src = _normalize_struct_source(target_cls)
        dc_kwargs: Dict[str, Any] = {}
        if sys.version_info >= (3, 10):
            dc_kwargs["slots"] = True
        wrapped = dataclass(**dc_kwargs)(target_cls)
        field_types = _parse_struct_field_types(src)
        ann = getattr(target_cls, "__annotations__", {}) or {}
        if not field_types:
            field_types = [(k, "i64") for k in ann.keys()]
        wrapped.__nytro_struct__ = True  # type: ignore[attr-defined]
        wrapped.__nytro_struct_name__ = target_cls.__name__  # type: ignore[attr-defined]
        wrapped.__nytro_struct_fields__ = [k for k, _ in field_types]  # type: ignore[attr-defined]
        wrapped.__nytro_struct_field_types__ = field_types  # type: ignore[attr-defined]
        wrapped.__nytro_struct_source__ = src  # type: ignore[attr-defined]

        @classmethod
        def _numpy_dtype(c: type) -> Any:
            import numpy as np

            ft = getattr(c, "__nytro_struct_field_types__", [])
            return np.dtype([(fnm, _PYR_FIELD_TO_NP_FMT.get(fty, "<i8")) for fnm, fty in ft])

        wrapped.numpy_dtype = _numpy_dtype  # type: ignore[attr-defined]
        return wrapped

    if cls is not None:
        return _decorate(cls)
    return _decorate


def _is_verified_struct_cls(obj: Any) -> bool:
    return isinstance(obj, type) and bool(getattr(obj, "__nytro_struct__", False))


def _resolve_annotation_obj(ann: Any, scope: Dict[str, Any]) -> Any:
    if isinstance(ann, str):
        s = ann.strip()
        m = re.match(r"^(Slice|MutSlice)\s*\[\s*([A-Za-z_][A-Za-z0-9_]*)\s*\]$", s)
        if m:
            inner = scope.get(m.group(2))
            if _is_verified_struct_cls(inner):
                return (Slice if m.group(1) == "Slice" else MutSlice)[inner]
        return scope.get(s)
    return ann


def _struct_slice_spec(ann: Any, scope: Dict[str, Any]) -> Optional[Tuple[type, List[Tuple[str, str]], Optional[str]]]:
    resolved = _resolve_annotation_obj(ann, scope)
    orig = get_origin(resolved)
    if orig in (Slice, MutSlice):
        args = get_args(resolved)
        if args and _is_verified_struct_cls(args[0]):
            cls = args[0]
            ft: List[Tuple[str, str]] = list(getattr(cls, "__nytro_struct_field_types__", []))
            fmts = [_PYR_FIELD_TO_NP_FMT.get(t, "") for _, t in ft]
            uniform_fmt = fmts[0] if fmts and all(f == fmts[0] and f != "" for f in fmts) else None
            return (cls, ft, uniform_fmt)
    return None


def _collect_struct_sources(
    target_fn: Any,
    all_srcs: Sequence[str],
) -> List[str]:
    """Discovers `@verified_struct` classes referenced by `target_fn` or its helpers."""
    scope: Dict[str, Any] = {}
    if hasattr(target_fn, "__globals__") and isinstance(target_fn.__globals__, dict):
        scope.update(target_fn.__globals__)
    if getattr(target_fn, "__closure__", None) and getattr(target_fn, "__code__", None):
        for name, cell in zip(target_fn.__code__.co_freevars, target_fn.__closure__):
            try:
                scope[name] = cell.cell_contents
            except ValueError:
                pass
    combined = "\n".join(all_srcs)
    seen: Set[str] = set()
    ordered: List[str] = []
    for ident in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b", combined):
        if ident in seen:
            continue
        obj = scope.get(ident)
        if _is_verified_struct_cls(obj):
            seen.add(ident)
            ordered.append(obj.__nytro_struct_source__)
    return ordered


def _wrap_struct_abi(target_fn: Any, native_fn: Any) -> Any:
    """Transparently pack/unpack `@verified_struct` arguments & return values around `.abi3.so`."""
    scope: Dict[str, Any] = {}
    if hasattr(target_fn, "__globals__") and isinstance(target_fn.__globals__, dict):
        scope.update(target_fn.__globals__)
    if getattr(target_fn, "__closure__", None) and getattr(target_fn, "__code__", None):
        for name, cell in zip(target_fn.__code__.co_freevars, target_fn.__closure__):
            try:
                scope[name] = cell.cell_contents
            except ValueError:
                pass

    sig = inspect.signature(target_fn)
    # Kind per param: None (passthrough), ("struct", cls, fields), ("slice_aos", cls, fields, fmt), ("slice_soa", cls, fields)
    param_specs: List[Optional[Tuple[Any, ...]]] = []
    has_struct_param = False
    for p in sig.parameters.values():
        sl_spec = _struct_slice_spec(p.annotation, scope)
        if sl_spec is not None:
            has_struct_param = True
            scls, ft, ufmt = sl_spec
            if ufmt is not None:
                param_specs.append(("slice_aos", scls, ft, ufmt))
            else:
                param_specs.append(("slice_soa", scls, ft))
            continue
        resolved = _resolve_annotation_obj(p.annotation, scope)
        if _is_verified_struct_cls(resolved):
            has_struct_param = True
            param_specs.append(("struct", resolved, list(resolved.__nytro_struct_fields__)))
        else:
            param_specs.append(None)

    ret_resolved = _resolve_annotation_obj(sig.return_annotation, scope)
    ret_struct: Optional[Tuple[type, List[str]]] = (
        (ret_resolved, list(ret_resolved.__nytro_struct_fields__))
        if _is_verified_struct_cls(ret_resolved)
        else None
    )

    if not has_struct_param and ret_struct is None:
        return native_fn

    @functools.wraps(target_fn)
    def struct_wrapper(*args: Any) -> Any:
        if len(args) != len(param_specs):
            raise TypeError(
                f"{target_fn.__name__}() takes {len(param_specs)} positional argument(s) but {len(args)} were given"
            )
        flat: List[Any] = []
        for arg, spec in zip(args, param_specs):
            if spec is None:
                flat.append(arg)
            elif spec[0] == "struct":
                _, cls, fields = spec
                if not isinstance(arg, cls):
                    raise TypeError(
                        f"{target_fn.__name__}() expected `{cls.__name__}` instance, got `{type(arg).__name__}`"
                    )
                for fnm in fields:
                    flat.append(getattr(arg, fnm))
            elif spec[0] == "slice_aos":
                import numpy as np

                _, cls, ft, ufmt = spec
                ncols = len(ft)
                if isinstance(arg, np.ndarray) and arg.dtype.names is not None:
                    # 100% ZERO-COPY reinterpretation of contiguous NumPy structured array as (N, K)!
                    if not arg.flags["C_CONTIGUOUS"]:
                        raise ValueError(f"`Slice[{cls.__name__}]` requires C-contiguous structured array")
                    expected_dt = cls.numpy_dtype()
                    if arg.dtype != expected_dt:
                        raise TypeError(
                            f"`Slice[{cls.__name__}]` dtype mismatch: expected {expected_dt}, got {arg.dtype}"
                        )
                    view2d = arg.view(np.dtype(ufmt)).reshape(arg.shape[0], ncols)
                    flat.append(view2d)
                else:
                    flat.append(arg)
            elif spec[0] == "slice_soa":
                import numpy as np

                _, cls, ft = spec
                if isinstance(arg, dict):
                    for fnm, _ in ft:
                        flat.append(arg[fnm])
                elif isinstance(arg, np.ndarray) and arg.dtype.names is not None:
                    for fnm, _ in ft:
                        flat.append(np.ascontiguousarray(arg[fnm]))
                elif isinstance(arg, (tuple, list)) and len(arg) == len(ft):
                    flat.extend(arg)
                else:
                    raise TypeError(
                        f"`Slice[{cls.__name__}]` (mixed fields) expects a dict/tuple of field arrays or structured ndarray"
                    )
        res = native_fn(*flat)
        if ret_struct is None:
            return res
        ret_cls, ret_fields = ret_struct
        if len(ret_fields) >= 2:
            return ret_cls(*res)
        return ret_cls(res)

    _REGISTRY[struct_wrapper] = _REGISTRY[native_fn]
    return struct_wrapper


def _normalize_fn_source(fn: Any) -> str:
    raw = textwrap.dedent(inspect.getsource(fn))
    lines = raw.splitlines()
    def_idx = 0
    for idx, ln in enumerate(lines):
        if ln.lstrip().startswith("def "):
            def_idx = idx
            break
    body = "\n".join(lines[def_idx:])
    return "@verified\n" + body + "\n"


def _collect_helper_sources(
    target_fn: Any,
    target_src: str,
    explicit_helpers: Optional[Sequence[Any]],
) -> List[str]:
    """Discovers `@verified` helper functions referenced by `target_fn` (explicit or via globals/closure)."""
    scope: Dict[str, Any] = {}
    if hasattr(target_fn, "__globals__") and isinstance(target_fn.__globals__, dict):
        scope.update(target_fn.__globals__)
    if getattr(target_fn, "__closure__", None) and getattr(target_fn, "__code__", None):
        for name, cell in zip(target_fn.__code__.co_freevars, target_fn.__closure__):
            try:
                scope[name] = cell.cell_contents
            except ValueError:
                pass
    if explicit_helpers:
        for h in explicit_helpers:
            if h in _REGISTRY:
                scope[_REGISTRY[h]["function"]] = h

    seen: Set[str] = {target_fn.__name__}
    ordered_srcs: List[str] = []

    def visit(src: str, extra_objs: Optional[Sequence[Any]] = None) -> None:
        cand_objs: List[Any] = list(extra_objs or [])
        for ident in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", src):
            if ident in seen:
                continue
            obj = scope.get(ident)
            if obj is not None and obj in _REGISTRY:
                cand_objs.append(obj)
        for obj in cand_objs:
            meta = _REGISTRY.get(obj)
            if not meta:
                continue
            hname = meta["function"]
            if hname in seen:
                continue
            seen.add(hname)
            hsrc = meta["source"]
            # Depth-first so callee helper definitions appear cleanly before callers
            visit(hsrc)
            ordered_srcs.append(hsrc)

    visit(target_src, explicit_helpers)
    return ordered_srcs


def _darwin_sysctl_int(name: str) -> Optional[int]:
    """Query an integer sysctl on macOS in-process via libSystem (works even with empty PATH)."""
    try:
        libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        fn = libc.sysctlbyname
        fn.argtypes = [
            ctypes.c_char_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        fn.restype = ctypes.c_int
        val = ctypes.c_int32(0)
        sz = ctypes.c_size_t(ctypes.sizeof(val))
        if fn(name.encode("ascii"), ctypes.byref(val), ctypes.byref(sz), None, 0) == 0:
            return int(val.value)
    except (OSError, AttributeError):
        pass
    return None


@functools.lru_cache(maxsize=16)
def _probe_host_cpu_isa(mach: str) -> str:
    """Detect native CPU SIMD ISA fingerprint using zero external dependencies."""
    m = mach.lower()
    if m in ("arm64", "aarch64"):
        if sys.platform == "darwin":
            tags = ["neon"]
            if _darwin_sysctl_int("hw.optional.arm.FEAT_DotProd") == 1:
                tags.append("dotprod")
            if _darwin_sysctl_int("hw.optional.arm.FEAT_BF16") == 1:
                tags.append("bf16")
            if _darwin_sysctl_int("hw.optional.arm.FEAT_I8MM") == 1:
                tags.append("i8mm")
            return "_".join(tags)
        if sys.platform.startswith("linux"):
            try:
                with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        if line.lower().startswith("features"):
                            feats = set(line.split(":", 1)[-1].lower().split())
                            if "sve" in feats:
                                return "neon_sve"
                            tags = ["neon"]
                            if "asimddp" in feats:
                                tags.append("dotprod")
                            if "i8mm" in feats:
                                tags.append("i8mm")
                            return "_".join(tags)
            except OSError:
                pass
            return "neon"
        return "neon"

    if m in ("x86_64", "amd64"):
        if sys.platform.startswith("linux"):
            try:
                with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        if line.lower().startswith("flags"):
                            flags = set(line.split(":", 1)[-1].lower().split())
                            if "avx512f" in flags:
                                return "avx512f"
                            if "avx2" in flags:
                                return "avx2"
                            if "avx" in flags:
                                return "avx"
                            if "sse4_2" in flags:
                                return "sse4_2"
                            return "x86_64"
            except OSError:
                pass
            return "portable"
        if sys.platform == "darwin":
            if _darwin_sysctl_int("hw.optional.avx512f") == 1:
                return "avx512f"
            if _darwin_sysctl_int("hw.optional.avx2_0") == 1:
                return "avx2"
            if _darwin_sysctl_int("hw.optional.avx1_0") == 1:
                return "avx"
            if _darwin_sysctl_int("hw.optional.sse4_2") == 1:
                return "sse4_2"
            try:
                sysctl_bin = "/usr/sbin/sysctl" if os.path.isfile("/usr/sbin/sysctl") else "sysctl"
                proc = subprocess.run(
                    [sysctl_bin, "-n", "machdep.cpu.features", "machdep.cpu.leaf7_features"],
                    capture_output=True,
                    text=True,
                    timeout=2,
                )
                if proc.returncode == 0:
                    flags = set(proc.stdout.lower().split())
                    if "avx512f" in flags:
                        return "avx512f"
                    if "avx2" in flags:
                        return "avx2"
                    if "avx1.0" in flags or "avx" in flags:
                        return "avx"
                    if "sse4.2" in flags:
                        return "sse4_2"
                    return "x86_64"
            except (OSError, subprocess.SubprocessError):
                pass
            return "portable"
        if sys.platform == "win32":
            try:
                k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
                if k32.IsProcessorFeaturePresent(41):
                    return "avx512f"
                if k32.IsProcessorFeaturePresent(40):
                    return "avx2"
                if k32.IsProcessorFeaturePresent(39):
                    return "avx"
                if k32.IsProcessorFeaturePresent(38):
                    return "sse4_2"
            except (OSError, AttributeError):
                pass
            return "portable"
    return "portable"


def detect_cpu_isa(*, arch: Optional[str] = None, portable: Optional[str] = None) -> str:
    """Return CPU ISA fingerprint (`avx512f` / `avx2` / `neon*` / `portable`) for cache keying."""
    port = portable if portable is not None else os.environ.get("NYTRO_PORTABLE", "0")
    if str(port).strip().lower() in ("1", "true", "yes"):
        return "portable"
    mach = (arch if arch is not None else platform.machine()) or "unknown"
    return _probe_host_cpu_isa(mach.lower())


def _prebuilt_cache_tag(*, portable: Optional[str] = None, isa: Optional[str] = None) -> str:
    mach = (platform.machine() or "unknown").lower()
    isa_fp = isa if isa is not None else detect_cpu_isa(arch=mach, portable=portable)
    return f"{sys.platform}_{mach}_{isa_fp}"


def compute_jit_cache_key(
    bundle_src: str,
    backend: str,
    *,
    version: Optional[str] = None,
    arch: Optional[str] = None,
    portable: Optional[str] = None,
    isa: Optional[str] = None,
) -> str:
    """Compute a staleness-proof, ISA-aware JIT cache key over `(version, backend, platform, arch, isa, flags, source)`."""
    ver = version if version is not None else __version__
    mach = arch if arch is not None else platform.machine()
    port = portable if portable is not None else os.environ.get("NYTRO_PORTABLE", "0")
    isa_fp = isa if isa is not None else detect_cpu_isa(arch=mach, portable=port)
    payload = f"v={ver}\nbe={backend}\nos={sys.platform}\narch={mach}\nisa={isa_fp}\nportable={port}\n{bundle_src}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


@contextmanager
def _cache_file_lock(lock_path: str) -> Iterator[None]:
    """Cross-process + intra-process exclusive lock (`fcntl.flock` on POSIX, `msvcrt.locking` on Windows)."""
    with _CACHE_THREAD_LOCKS_GUARD:
        tlock = _CACHE_THREAD_LOCKS.get(lock_path)
        if tlock is None:
            tlock = threading.Lock()
            _CACHE_THREAD_LOCKS[lock_path] = tlock

    with tlock:
        os.makedirs(os.path.dirname(lock_path) or ".", mode=0o700, exist_ok=True)
        if os.name == "nt":
            import msvcrt

            fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
            locked = False
            try:
                if os.fstat(fd).st_size == 0:
                    os.write(fd, b"\x00")
                deadline = time.monotonic() + 120.0
                while True:
                    os.lseek(fd, 0, os.SEEK_SET)
                    try:
                        msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
                        locked = True
                        break
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise
                        time.sleep(0.02)
                yield
            finally:
                if locked:
                    try:
                        os.lseek(fd, 0, os.SEEK_SET)
                        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                    except OSError:
                        pass
                os.close(fd)
        else:
            import fcntl

            fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                yield
            finally:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                finally:
                    os.close(fd)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _verify_cert_before_load(
    cert_path: str,
    pyvir_path: str,
    smt2_path: Optional[str] = None,
    *,
    fn_name: str = "",
) -> str:
    """Independently replay `.pyrcert` against canonical `.pyvir` using in-process `libnytro_checker`
    C-FFI (`<0.2 ms`), falling back seamlessly to `nytro-check` subprocess if the shared library is absent."""
    label = fn_name or os.path.basename(cert_path)
    if os.environ.get("NYTRO_DISABLE_FFI_CHECKER", "0") != "1":
        ffi_fn = _get_checker_ffi()
        if ffi_fn is not None:
            err_buf = ctypes.create_string_buffer(4096)
            cert_b = os.fsencode(cert_path)
            pyvir_b = os.fsencode(pyvir_path) if pyvir_path else None
            smt2_b = os.fsencode(smt2_path) if (smt2_path and os.path.isfile(smt2_path)) else None
            rc = int(ffi_fn(cert_b, pyvir_b, smt2_b, err_buf, len(err_buf)))
            msg = err_buf.value.decode("utf-8", errors="replace").strip()
            if rc != 0:
                raise VerificationError(
                    f"Independent nytro-check rejected certificate for `{label}`: {msg}",
                    code="CERT_CHECK_FAILED",
                )
            return msg

    checker = _bin_path("nytro-check")
    chk = subprocess.run(
        [checker, cert_path, "--pyvir", pyvir_path],
        capture_output=True,
        text=True,
    )
    if chk.returncode != 0:
        raise VerificationError(
            f"Independent nytro-check rejected certificate for `{label}`: {chk.stderr.strip()}",
            code="CERT_CHECK_FAILED",
        )
    return chk.stdout.strip()


def _load_and_verify_so(
    mod_key: str,
    fn_name: str,
    fn_source: str,
    so_path: str,
    cert_path: str,
    pyvir_path: str,
    smt2_path: str,
    cache_hit: bool,
    prebuilt_hit: bool = False,
) -> Any:
    _ensure_shared_runtime_loaded()
    # ZERO CACHE TCB: Always replay `.pyrcert` through the standalone foundational checker!
    checker_output = _verify_cert_before_load(
        cert_path,
        pyvir_path,
        smt2_path,
        fn_name=fn_name,
    )

    # Verify cached `.abi3.so` SHA-256 BEFORE dlopen to prevent local cache-binary tampering!
    so_sha_path = f"{so_path}.sha256"
    actual_so_sha = _sha256_file(so_path)
    if cache_hit:
        if not os.path.isfile(so_sha_path):
            raise VerificationError(
                f"Missing binary integrity sidecar `{so_sha_path}` for cached `{fn_name}`",
                code="BINARY_TAMPERED",
            )
        with open(so_sha_path, "r", encoding="utf-8") as digest_file:
            expected_so_sha = digest_file.read().strip()
        if not hmac.compare_digest(expected_so_sha, actual_so_sha):
            raise VerificationError(
                f"Cached `.abi3.so` SHA-256 mismatch for `{fn_name}` (possible cache tampering!)",
                code="BINARY_TAMPERED",
            )
    else:
        tmp_sha = f"{so_sha_path}.tmp.{os.getpid()}.{threading.get_ident()}"
        try:
            with open(tmp_sha, "w", encoding="utf-8") as f:
                f.write(actual_so_sha + "\n")
            os.replace(tmp_sha, so_sha_path)
        except Exception:
            try:
                if os.path.exists(tmp_sha):
                    os.remove(tmp_sha)
            except OSError:
                pass
            raise

    spec = importlib.util.spec_from_file_location(mod_key, so_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load compiled Nytro extension: {so_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    mf = mod.__nytro_manifest__()
    with open(cert_path, "r", encoding="utf-8") as certificate_file:
        cert_text = certificate_file.read()
    expected_line = f"PYVIR_SHA256 {mf['pyvir_sha256']}"
    # Use constant-time substring search to prevent timing attacks on cryptographic digest.
    # Compare every byte against all lines (not early-exit on first mismatch).
    found = False
    for line in cert_text.splitlines():
        if hmac.compare_digest(line, expected_line):
            found = True
            break
    if not found:
        raise VerificationError(
            f"Binary-to-certificate SHA-256 mismatch for `{fn_name}`!",
            code="BINARY_CERT_MISMATCH",
        )

    native_fn = getattr(mod, fn_name)
    _REGISTRY[native_fn] = {
        "module": mod_key,
        "mod": mod,
        "function": fn_name,
        "backend": mf.get("backend", "c11"),
        "source": fn_source,
        "pyvir_sha256": mf["pyvir_sha256"],
        "cache_hit": cache_hit,
        "prebuilt_hit": prebuilt_hit,
        "so_path": so_path,
        "cert_path": cert_path,
        "pyvir_path": pyvir_path,
        "smt2_path": smt2_path,
        "checker_output": checker_output,
    }
    return native_fn


def _find_prebuilt_artifacts(
    fn_name: str,
    bundle_src: str,
    key_backend: str,
    mod_key: str,
    ext_suffix: str,
) -> Optional[Tuple[str, str, str, str, str]]:
    """Look up AOT prebuilt verified kernels in `nytro/_prebuilt/<cache_tag>/` (zero `cc` needed!)."""
    prebuilt_root = os.environ.get("NYTRO_PREBUILT_DIR") or os.path.join(_pkg_dir(), "_prebuilt")
    if not os.path.isdir(prebuilt_root):
        return None

    candidates: List[Tuple[str, str]] = [(_prebuilt_cache_tag(), mod_key)]
    port_env = os.environ.get("NYTRO_PORTABLE", "0").strip().lower()
    if port_env not in ("1", "true", "yes"):
        portable_hash = compute_jit_cache_key(
            bundle_src,
            key_backend,
            portable="1",
            isa="portable",
        )
        portable_mod_key = f"pyr_{fn_name}_{portable_hash}"
        candidates.append((_prebuilt_cache_tag(portable="1", isa="portable"), portable_mod_key))

    for tag, mkey in candidates:
        pdir = os.path.join(prebuilt_root, tag)
        if not os.path.isdir(pdir):
            continue
        so_p = os.path.join(pdir, f"{mkey}.{ext_suffix}")
        sha_p = f"{so_p}.sha256"
        cert_p = os.path.join(pdir, f"{mkey}.pyrcert")
        pyvir_p = os.path.join(pdir, f"{mkey}.pyvir")
        smt2_p = os.path.join(pdir, f"{mkey}.smt2")
        if os.path.isfile(so_p) and os.path.isfile(sha_p) and os.path.isfile(cert_p) and os.path.isfile(pyvir_p):
            return (mkey, so_p, cert_p, pyvir_p, smt2_p)
    return None


def _cuda_tuning_env(
    backend: str,
    *,
    maxnreg: Optional[int],
    max_occupancy: Optional[int],
    maxntid: Optional[Sequence[int]],
    pdl: Optional[bool],
) -> Tuple[Dict[str, str], str]:
    """Resolve CUDA launch hints to `(compiler environment, cache-key suffix)`.

    Decorator arguments win over the `NYTRO_CUDA_*` environment. The suffix is empty without hints, so
    existing cache keys and prebuilt wheels stay valid. Values are validated by the compiler.
    """
    args = {
        "NYTRO_CUDA_MAXNREG": None if maxnreg is None else str(int(maxnreg)),
        "NYTRO_CUDA_MINNCTAPERSM": None if max_occupancy is None else str(int(max_occupancy)),
        "NYTRO_CUDA_MAXNTID": None if maxntid is None else ",".join(str(int(d)) for d in maxntid),
        "NYTRO_CUDA_PDL_DEFAULT": None if pdl is None else str(int(bool(pdl))),
    }
    if backend != "cuda":
        used = [k for k, v in args.items() if v is not None]
        if used:
            raise ValueError(f"CUDA launch hints require backend='cuda', got backend={backend!r}")
        return {}, ""
    env = {k: os.environ.get(k, "").strip() if v is None else v for k, v in args.items()}
    tag = "".join(f"_{k[11:].lower()}={v}" for k, v in env.items() if v and (k, v) != ("NYTRO_CUDA_PDL_DEFAULT", "0"))
    return env, tag


def verified(
    fn: Any = None,
    *,
    cache_dir: Optional[str] = None,
    audit: bool = True,
    helpers: Optional[Sequence[Any]] = None,
    backend: Optional[str] = None,
    target: Optional[str] = None,
    infer: bool = False,
    autograd: bool = False,
    strict_fp: bool = False,
    allow_strided: bool = False,
    strided: bool = False,
    maxnreg: Optional[int] = None,
    max_occupancy: Optional[int] = None,
    maxntid: Optional[Sequence[int]] = None,
    pdl: Optional[bool] = None,
) -> Any:
    """Compile, formally verify, proof-check, and load a Python function as a native `.abi3.so` kernel.

    - `infer=True`: Symbolically synthesizes minimal sufficient `requires(...)` bounds/shape contracts
      before handing the code to `nytro-check` + Z3 (zero TCB weakening).
    - `autograd=True`: Symbolically differentiates the forward kernel into a formally proved
      `<fn>_backward` kernel audited by `nytro-check` + Z3 (retrievable via `nytro.backward(fn)`).
    - `maxnreg` / `max_occupancy` / `maxntid` (CUDA only): emit the `.maxnreg` / `.minnctapersm` /
      `.maxntid` PTX entry directives. `pdl=True` makes Programmatic Dependent Launch the default on
      `sm_90+`; `NYTRO_CUDA_PDL=0|1` overrides it at run time. These never change the verified `PyVIR`.
    """
    tuning = {"maxnreg": maxnreg, "max_occupancy": max_occupancy, "maxntid": maxntid, "pdl": pdl}

    def decorator(target_fn: Any) -> Any:
        single_src = _normalize_fn_source(target_fn)
        inferred_preds: List[str] = []
        bwd_name: Optional[str] = None
        bwd_src: Optional[str] = None
        if infer or autograd:
            from nytro.auto_verify import infer_contracts, synthesize_verified_backward

            if infer:
                single_src, inferred_preds = infer_contracts(single_src)
            if autograd:
                bwd_name, bwd_src = synthesize_verified_backward(single_src)

        helper_srcs = _collect_helper_sources(target_fn, single_src, helpers)
        struct_srcs = _collect_struct_sources(target_fn, helper_srcs + [single_src])
        extra_srcs = [bwd_src] if bwd_src is not None else []
        bundle_src = "\n".join(struct_srcs + helper_srcs + [single_src] + extra_srcs)

        be = (backend or target or os.environ.get("NYTRO_BACKEND") or "c").strip().lower()
        if be in ("rust", "rs"):
            be_norm = "rust"
        elif be in ("metal", "gpu", "mps"):
            be_norm = "metal"
        elif be in ("cuda", "ptx", "nvptx"):
            be_norm = "cuda"
        elif be in ("rocm", "hip", "amd"):
            be_norm = "rocm"
        else:
            be_norm = "c"

        fn_name = target_fn.__name__
        key_backend = f"{be_norm}_strictfp" if strict_fp else be_norm
        cuda_env, cuda_tag = _cuda_tuning_env(be_norm, **tuning)
        key_backend += cuda_tag
        src_hash = compute_jit_cache_key(bundle_src, key_backend)
        mod_key = f"pyr_{fn_name}_{src_hash}"

        cdir = cache_dir or _default_cache_dir()
        os.makedirs(cdir, mode=0o700, exist_ok=True)
        ext_suffix = "pyd" if sys.platform == "win32" else "abi3.so"
        so_path = os.path.join(cdir, f"{mod_key}.{ext_suffix}")
        so_sha_path = f"{so_path}.sha256"
        cert_path = os.path.join(cdir, f"{mod_key}.pyrcert")
        pyvir_path = os.path.join(cdir, f"{mod_key}.pyvir")
        smt2_path = os.path.join(cdir, f"{mod_key}.smt2")

        use_strided = bool(allow_strided or strided)

        def _finalize(loaded_fn: Any) -> Any:
            if use_strided:
                mod_obj = _REGISTRY[loaded_fn]["mod"]
                setter = getattr(mod_obj, "__nytro_set_allow_strided__", None)
                if setter is not None:
                    setter(True)
            if inferred_preds:
                _REGISTRY[loaded_fn]["inferred_contracts"] = list(inferred_preds)
            if bwd_name is not None:
                _REGISTRY[loaded_fn]["backward"] = getattr(_REGISTRY[loaded_fn]["mod"], bwd_name)
                _REGISTRY[loaded_fn]["backward_source"] = bwd_src
            return _wrap_struct_abi(target_fn, loaded_fn)

        # 1. Fast AOT prebuilt wheel lookup (`nytro/_prebuilt/<cache_tag>/`) — zero `cc` / `Python.h` needed!
        prebuilt = _find_prebuilt_artifacts(fn_name, bundle_src, key_backend, mod_key, ext_suffix)
        if prebuilt is not None:
            pb_mod_key, pb_so, pb_cert, pb_pyvir, pb_smt2 = prebuilt
            try:
                loaded = _load_and_verify_so(
                    pb_mod_key,
                    fn_name,
                    single_src,
                    pb_so,
                    pb_cert,
                    pb_pyvir,
                    pb_smt2,
                    cache_hit=True,
                    prebuilt_hit=True,
                )
                return _finalize(loaded)
            except (VerificationError, OSError):
                pass

        # 2. Fast zero-TCB cache hit: replay cert via in-process `libnytro_checker` and load `.abi3.so`!
        if (
            os.path.exists(so_path)
            and os.path.exists(so_sha_path)
            and os.path.exists(cert_path)
            and os.path.exists(pyvir_path)
        ):
            try:
                loaded = _load_and_verify_so(
                    mod_key,
                    fn_name,
                    single_src,
                    so_path,
                    cert_path,
                    pyvir_path,
                    smt2_path,
                    cache_hit=True,
                )
                return _finalize(loaded)
            except (VerificationError, OSError):
                pass

        # 3. Cross-process lock-safe JIT compile (`{mod_key}.lock`) + double-checked cache lookup!
        lock_path = os.path.join(cdir, f"{mod_key}.lock")
        with _cache_file_lock(lock_path):
            if (
                os.path.exists(so_path)
                and os.path.exists(so_sha_path)
                and os.path.exists(cert_path)
                and os.path.exists(pyvir_path)
            ):
                try:
                    loaded = _load_and_verify_so(
                        mod_key,
                        fn_name,
                        single_src,
                        so_path,
                        cert_path,
                        pyvir_path,
                        smt2_path,
                        cache_hit=True,
                    )
                    return _finalize(loaded)
                except (VerificationError, OSError):
                    pass

            rt_lib = ""
            if be_norm == "rust":
                rt_lib = _runtime_lib_path()
            else:
                try:
                    rt_lib = _runtime_lib_path()
                except FileNotFoundError:
                    rt_lib = ""

            if audit:
                mcp_bin = _bin_path("nytro-mcp")
                req_args: Dict[str, Any] = {
                    "module_name": mod_key,
                    "source": bundle_src,
                    "out_dir": cdir,
                    "backend": be_norm,
                    "python_include": _python_include_dir(),
                }
                if rt_lib:
                    req_args["runtime_lib"] = rt_lib
                req = {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {
                        "name": "nytro_build",
                        "arguments": req_args,
                    },
                }
                mcp_env = dict(os.environ, **cuda_env)
                mcp_env["NYTRO_MCP_ALLOW_CUSTOM_TOOLCHAIN"] = "1"
                mcp_env["NYTRO_PYTHON"] = sys.executable
                if strict_fp:
                    mcp_env["NYTRO_STRICT_FP"] = "1"
                proc = subprocess.run(
                    [mcp_bin],
                    input=json.dumps(req) + "\n",
                    capture_output=True,
                    text=True,
                    env=mcp_env,
                )
                if proc.returncode != 0 or not proc.stdout.strip():
                    raise VerificationError(f"nytro-mcp failed: {proc.stderr.strip()}")
                resp = json.loads(proc.stdout.strip())["result"]
                payload = json.loads(resp["content"][0]["text"])
                if resp["isError"]:
                    findings = payload.get("findings") or []
                    first = findings[0] if findings else {}
                    ve = payload.get("verify_error") or {}
                    err_msg = first.get("message") or ve.get("message") or payload.get("message") or str(payload)
                    err_code = first.get("code") or ve.get("code") or payload.get("status", "VERIFY_FAIL")
                    err_code_up = str(err_code).upper()
                    err_low = f"{err_code} {err_msg}".lower()
                    _is_proof_err = err_code_up.startswith(("VERIFY", "PARSE", "Z3", "PROOF", "CERT", "TYPE", "BOUNDS", "OVERFLOW"))
                    _is_toolchain = (not _is_proof_err) and any(
                        tok in err_low
                        for tok in (
                            "toolchain",
                            "no such file or directory",
                            "os error 2",
                            "compiler",
                            "python.h",
                            "clang",
                            "command not found",
                            "failed to spawn",
                        )
                    )
                    err_cls = ToolchainError if _is_toolchain else VerificationError
                    raise err_cls(
                        err_msg,
                        code="TOOLCHAIN_MISSING" if _is_toolchain and err_code == "VERIFY_FAIL" else err_code,
                        line=ve.get("line") or payload.get("line"),
                        col=ve.get("col") or payload.get("col"),
                        counterexample=ve.get("counterexample") or payload.get("counterexample"),
                        z3_model=ve.get("z3_model") or payload.get("z3_model"),
                        suggestion=ve.get("suggestion") or payload.get("suggestion"),
                        caret_diagnostic=payload.get("caret_diagnostic"),
                        raw_json=payload,
                    )
            else:
                py_tmp = os.path.join(cdir, f"{mod_key}.py")
                py_stage = f"{py_tmp}.tmp.{os.getpid()}.{threading.get_ident()}"
                with open(py_stage, "w", encoding="utf-8") as f:
                    f.write(bundle_src)
                os.replace(py_stage, py_tmp)
                cli = _bin_path("nytro")
                cmd = [cli, "build", py_tmp, "--out-dir", cdir, "--backend", be_norm]
                if strict_fp:
                    cmd.append("--strict-fp")
                if rt_lib:
                    cmd.extend(["--runtime-lib", rt_lib])
                py_inc = _python_include_dir()
                if py_inc:
                    cmd.extend(["--python-include", py_inc])
                cli_env = dict(os.environ, **cuda_env)
                cli_env["NYTRO_PYTHON"] = sys.executable
                res = subprocess.run(cmd, capture_output=True, text=True, env=cli_env)
                if res.returncode != 0:
                    err_txt = res.stderr.strip()
                    parsed = None
                    for ln in reversed(err_txt.splitlines()):
                        if ln.startswith("{") and ln.endswith("}"):
                            try:
                                parsed = json.loads(ln)
                                break
                            except json.JSONDecodeError:
                                pass
                    if parsed:
                        raise VerificationError(
                            parsed.get("message", err_txt),
                            code=parsed.get("code", "VERIFY_FAIL"),
                            line=parsed.get("line"),
                            col=parsed.get("col"),
                            counterexample=parsed.get("counterexample"),
                            z3_model=parsed.get("z3_model"),
                            suggestion=parsed.get("suggestion"),
                            caret_diagnostic=err_txt,
                            raw_json=parsed,
                        )
                    raise VerificationError(err_txt)

            loaded = _load_and_verify_so(
                mod_key,
                fn_name,
                single_src,
                so_path,
                cert_path,
                pyvir_path,
                smt2_path,
                cache_hit=False,
            )
            return _finalize(loaded)

    if fn is not None:
        return decorator(fn)
    return decorator


def manifest(fn: Any) -> Dict[str, Any]:
    """Return cryptographic manifest, paths, and cache-hit status for a `@verified` function."""
    if fn not in _REGISTRY:
        raise KeyError("Function was not compiled with `@nytro.verified`")
    return dict(_REGISTRY[fn])


def backward(fn: Any) -> Any:
    """Return the formally proved reverse-mode backward kernel synthesized by `@verified(autograd=True)`."""
    if fn not in _REGISTRY or "backward" not in _REGISTRY[fn]:
        raise KeyError("Function was not compiled with `@nytro.verified(autograd=True)`")
    return _REGISTRY[fn]["backward"]


def verify_certificate(fn: Any) -> str:
    """Re-run independent zero-compiler-trust certificate verification on a `@verified` function."""
    m = manifest(fn)
    return _verify_cert_before_load(
        m["cert_path"],
        m["pyvir_path"],
        m.get("smt2_path"),
        fn_name=m.get("function", ""),
    )


def read_certificate(fn: Any) -> str:
    """Return the raw `.pyrcert` formal proof certificate text for a `@verified` function."""
    return open(manifest(fn)["cert_path"], "r", encoding="utf-8").read()


def read_pyvir(fn: Any) -> str:
    """Return the canonical frozen `PyVIR` IR text for a `@verified` function."""
    return open(manifest(fn)["pyvir_path"], "r", encoding="utf-8").read()


def read_smt2(fn: Any) -> str:
    """Return the exported Tier-1 SMT-LIB2 obligations for a `@verified` function."""
    return open(manifest(fn)["smt2_path"], "r", encoding="utf-8").read()


def rocm_info(fn: Any) -> Dict[str, Any]:
    """Return AMD ROCm / HIP runtime telemetry for a `@verified(backend='rocm')` function."""
    m = manifest(fn)
    mod = m.get("mod")
    if mod is None or not hasattr(mod, "__nytro_rocm_info__"):
        return {
            "available": False,
            "backend": "rocm",
            "device": "none (not built with rocm backend)",
            "last_error": "",
            "hip_bytes": 0,
            "hip_sha256": "",
            "dispatches": 0,
            "cpu_fallbacks": 0,
            "gpu_kernels": [],
        }
    return mod.__nytro_rocm_info__()


def metal_info(fn: Any) -> Dict[str, Any]:
    """Return Apple Silicon Metal GPU runtime telemetry for a `@verified(target='metal')` function."""
    m = manifest(fn)
    mod = m.get("mod")
    if mod is None or not hasattr(mod, "__nytro_metal_info__"):
        return {
            "available": False,
            "device": "none (not built with metal backend)",
            "dispatches": 0,
            "batch_commits": 0,
            "zero_copy_binds": 0,
            "pinned_hits": 0,
            "pinned_count": 0,
            "cpu_fallbacks": 0,
            "gpu_kernels": [],
        }
    return mod.__nytro_metal_info__()


class metal_pin:
    """Context manager pinning 16 KiB-aligned NumPy buffers to persistent zero-copy Metal `MTLBuffer`s.

    Each pinned buffer receives an RAII `PyCapsule` handle with a C finalizer: exiting the
    context manager releases ONLY this block's handles (safe under nested or concurrent threads!),
    and even abandoned handles auto-release their `Py_buffer` locks upon Python GC.
    """

    def __init__(self, target: Any, *arrays: Any) -> None:
        if target in _REGISTRY:
            target = _REGISTRY[target].get("mod")
        self._mod = target
        self._arrays = arrays
        self._tokens: List[Any] = []

    def __enter__(self) -> "metal_pin":
        pin_fn = getattr(self._mod, "__nytro_metal_pin__", None)
        self._tokens = []
        if pin_fn is not None:
            for arr in self._arrays:
                pin_target = arr
                if getattr(arr, "nbytes", 0) % 16384 != 0 and hasattr(arr, "ctypes"):
                    arr_ptr = arr.ctypes.data
                    arr_nb = arr.nbytes
                    base = getattr(arr, "base", None)
                    while base is not None:
                        if (
                            hasattr(base, "ctypes")
                            and base.ctypes.data == arr_ptr
                            and getattr(base, "nbytes", 0) >= arr_nb
                            and getattr(base, "nbytes", 0) % 16384 == 0
                        ):
                            pin_target = base
                            break
                        base = getattr(base, "base", None)
                tok = pin_fn(pin_target)
                if tok is not None:
                    self._tokens.append(tok)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        unpin_fn = getattr(self._mod, "__nytro_metal_unpin__", None)
        if unpin_fn is not None:
            for tok in self._tokens:
                unpin_fn(tok)
        self._tokens = []
        return False


class metal_batch:
    """Context manager batching verified Metal GPU kernels into a single `MTLCommandBuffer`.

    Usage:
        with nytro.metal_batch(mod):
            mod.rmsnorm_2d_f32(...)
            mod.q4_0_gemv_f32(...)
            mod.flash_attn_gqa_decode_f32(...)
    Enqueues all kernels with zero intermediate CPU/GPU syncs and commits once on exit.
    Transparent no-op on CPU-only or headless hosts.
    """

    def __init__(self, *targets: Any) -> None:
        mods = []
        for t in targets:
            if t in _REGISTRY:
                t = _REGISTRY[t].get("mod")
            if t is not None and t not in mods:
                mods.append(t)
        self._mods = mods

    def __enter__(self) -> "metal_batch":
        for m in self._mods:
            fn = getattr(m, "__nytro_metal_batch_begin__", None)
            if fn is not None:
                fn()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        for m in reversed(self._mods):
            fn = getattr(m, "__nytro_metal_batch_end__", None)
            if fn is not None:
                fn()
        return False


class cuda_pin:
    """Context manager pinning buffers persistently in NVIDIA GPU VRAM for zero per-call PCIe copies.

    Usage:
        with nytro.cuda_pin(mod, w_q4, scales, device_only=(scratch_out,)):
            with nytro.cuda_batch(mod):
                mod.q4_0_gemv_f32(w_q4, scales, x, scratch_out)
            mod.__nytro_cuda_readback__(scratch_out)
    Transparent no-op on hosts without an NVIDIA GPU.
    """

    def __init__(self, target: Any, *arrays: Any, device_only: Sequence[Any] = ()) -> None:
        if target in _REGISTRY:
            target = _REGISTRY[target].get("mod")
        self._mod = target
        self._arrays = arrays
        self._device_only = tuple(device_only)

    def __enter__(self) -> "cuda_pin":
        pin_fn = getattr(self._mod, "__nytro_cuda_pin__", None)
        pin_dev_fn = getattr(self._mod, "__nytro_cuda_pin_device__", None)
        if pin_fn is not None:
            for arr in self._arrays:
                pin_fn(arr)
        if pin_dev_fn is not None:
            for arr in self._device_only:
                pin_dev_fn(arr)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        unpin_all = getattr(self._mod, "__nytro_cuda_unpin_all__", None)
        if unpin_all is not None:
            unpin_all()
        return False


class cuda_batch:
    """Context manager deferring `cuCtxSynchronize()` across verified CUDA PTX dispatches (1 commit/batch)."""

    def __init__(self, *targets: Any) -> None:
        mods = []
        for t in targets:
            if t in _REGISTRY:
                t = _REGISTRY[t].get("mod")
            if t is not None and t not in mods:
                mods.append(t)
        self._mods = mods

    def __enter__(self) -> "cuda_batch":
        for m in self._mods:
            fn = getattr(m, "__nytro_cuda_batch_begin__", None)
            if fn is not None:
                fn()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        for m in reversed(self._mods):
            fn = getattr(m, "__nytro_cuda_batch_end__", None)
            if fn is not None:
                fn()
        return False


def cuda_set_stream(target: Any, stream: Optional[int]) -> None:
    """Bind the thread-local active CUDA `CUstream` pointer (e.g. `torch.cuda.current_stream().cuda_stream`)."""
    if target in _REGISTRY:
        target = _REGISTRY[target].get("mod")
    fn = getattr(target, "__nytro_set_cuda_stream__", None)
    if fn is not None:
        fn(None if stream is None else int(stream))


def rocm_set_stream(target: Any, stream: Optional[int]) -> None:
    """Bind the thread-local active HIP `hipStream_t` (e.g. `torch.cuda.current_stream().cuda_stream` on ROCm).

    `0` is the HIP default stream; `None` clears the binding.
    """
    if target in _REGISTRY:
        target = _REGISTRY[target].get("mod")
    fn = getattr(target, "__nytro_set_rocm_stream__", None)
    if fn is not None:
        fn(None if stream is None else int(stream))


def cuda_warmup(target: Any, scratch_bytes: int = 0, device_id: int = -1) -> bool:
    """Pre-initialize CUDA context, PTX module & scratch buffers before `torch.cuda.CUDAGraph()` capture."""
    if target in _REGISTRY:
        target = _REGISTRY[target].get("mod")
    fn = getattr(target, "__nytro_cuda_warmup__", None)
    if fn is not None:
        return bool(fn(int(scratch_bytes), int(device_id)))
    return False


def cuda_info(target: Any) -> Dict[str, Any]:
    """Return live CUDA PTX runtime telemetry & soundness metadata for a verified CUDA kernel/module."""
    if target in _REGISTRY:
        target = _REGISTRY[target].get("mod")
    fn = getattr(target, "__nytro_cuda_info__", None)
    if fn is not None:
        return dict(fn())
    return {}


def cuda_graph_run(mod: Any, key: int, fn: Any) -> bool:
    """Capture-once & replay a verified CUDA kernel sequence as 1 single `cuGraphLaunch`.

    Requires all buffers touched by `fn` to be pinned via `nytro.cuda_pin` so device addresses
    and shapes remain invariant across replays. Returns `True` if replayed/captured via CUDA Graph,
    or `False` if executed via standard `cuda_batch` fallback.
    """
    if mod in _REGISTRY:
        mod = _REGISTRY[mod].get("mod")
    replay = getattr(mod, "__nytro_cuda_graph_replay__", None)
    if replay is not None and replay(int(key)):
        return True
    begin = getattr(mod, "__nytro_cuda_graph_begin__", None)
    end = getattr(mod, "__nytro_cuda_graph_end__", None)
    if begin is not None and end is not None and begin(int(key)):
        captured_ok = False
        try:
            fn()
        finally:
            captured_ok = bool(end(int(key)))
        if captured_ok:
            return True
    with cuda_batch(mod):
        fn()
    return False


def aligned_empty(shape: Any, dtype: Any = "float32", align: int = 16384) -> Any:
    """Allocate a 16 KiB Apple Silicon page-aligned NumPy array for zero-copy Metal GPU binds."""
    import numpy as np

    dt = np.dtype(dtype)
    if isinstance(shape, int):
        shape = (shape,)
    nbytes = 1
    for d in shape:
        nbytes *= int(d)
    nbytes *= dt.itemsize
    pad_bytes = ((nbytes + align - 1) // align) * align if nbytes > 0 else align
    raw = np.empty(pad_bytes + align, dtype=np.uint8)
    off = (align - (raw.ctypes.data % align)) % align
    aligned_page = raw[off : off + pad_bytes]
    count = nbytes // dt.itemsize if dt.itemsize > 0 else 0
    return np.frombuffer(aligned_page, dtype=dt, count=count).reshape(shape)


def doctor(*, run_self_test: bool = True) -> Dict[str, Any]:
    """Run Nytro environment diagnostics and optional live compile+check self-test."""
    from nytro.doctor import doctor as _doctor

    return _doctor(run_self_test=run_self_test)


def patch_huggingface(
    model: Any,
    *,
    backend: str = "auto",
    patch_rmsnorm: bool = True,
    patch_mlp: bool = True,
    patch_gelu: bool = True,
) -> Any:
    """1-line HuggingFace Transformers hardener (No-Proof-No-Patch)."""
    from nytro.hf_patch import patch_huggingface as _patch_hf

    return _patch_hf(
        model,
        backend=backend,
        patch_rmsnorm=patch_rmsnorm,
        patch_mlp=patch_mlp,
        patch_gelu=patch_gelu,
    )


def patch_training(
    model: Any,
    *,
    backend: str = "auto",
    patch_rmsnorm: bool = True,
    patch_mlp: bool = True,
    patch_gelu: bool = True,
    patch_loss: bool = True,
    ignore_index: int = -100,
) -> Any:
    """1-line verified LLM fine-tuning & RLVR/GRPO/DPO hardener (No-Proof-No-Patch)."""
    from nytro.training import patch_training as _patch_training

    return _patch_training(
        model,
        backend=backend,
        patch_rmsnorm=patch_rmsnorm,
        patch_mlp=patch_mlp,
        patch_gelu=patch_gelu,
        patch_loss=patch_loss,
        ignore_index=ignore_index,
    )


def explain_source(source: str, module_name: str = "kernel") -> Dict[str, Any]:
    """Explain a `@verified` failure with Z3 concrete counterexample, caret diagnostic, and optional fix."""
    from nytro.fix import explain_source as _explain_source

    return _explain_source(source, module_name=module_name)


def fix_source(source: str, module_name: str = "kernel") -> Dict[str, Any]:
    """Run multi-step CEGIS proof repair on `@verified` Python source (never weakens specs into vacuity)."""
    from nytro.fix import fix_source as _fix_source

    return _fix_source(source, module_name=module_name)


def verified_udf(
    fn: Any = None,
    *,
    mode: str = "aggregate",
    out_dtype: Any = None,
    cache_dir: Optional[str] = None,
    backend: Optional[str] = None,
) -> Any:
    """1-line zero-copy Arrow / Polars / DuckDB verified UDF decorator (No-Proof-No-UDF)."""
    from nytro.arrow_udf import verified_udf as _verified_udf

    kwargs: Dict[str, Any] = {"mode": mode, "cache_dir": cache_dir, "backend": backend}
    if out_dtype is not None:
        kwargs["out_dtype"] = out_dtype
    return _verified_udf(fn, **kwargs)


def _resolve_native_mod(target: Any) -> Any:
    if hasattr(target, "__nytro_attest_bounds__"):
        return target
    if target in _REGISTRY and _REGISTRY[target].get("mod") is not None:
        return _REGISTRY[target]["mod"]
    raise TypeError("Expected a `@verified` function or compiled Nytro native module")


def _ensure_no_writable_base(arr: Any) -> None:
    """Reject read-only views backed by a still-writable owning base array (prevents post-attestation aliasing mutation)."""
    cur = getattr(arr, "base", None)
    seen = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        flags = getattr(cur, "flags", None)
        if flags is not None and getattr(flags, "writeable", False):
            raise ValueError(
                "Cannot attest a view backed by a writable base array; mark the base array read-only or copy() first"
            )
        cur = getattr(cur, "base", None)


def export_native_lib(
    source_or_fn: Any,
    out_dir: Any,
    *,
    strict_fp: bool = False,
    emit_rust_crate: bool = False,
    backend: str = "c",
    hard_realtime: bool = False,
    emit_header_only: bool = False,
    module_name: Optional[str] = None,
) -> Any:
    """Export a verified Python file, source, or `@verified` function to a zero-Python C11/C++20 library (+ optional Rust crate)."""
    from nytro.native_export import export_native_lib as _export_native_lib

    return _export_native_lib(
        source_or_fn,
        out_dir,
        strict_fp=strict_fp,
        emit_rust_crate=emit_rust_crate,
        backend=backend,
        hard_realtime=hard_realtime,
        emit_header_only=emit_header_only,
        module_name=module_name,
    )


def attest_bounds(target: Any, arr: Any, lo: int, hi: int, *, make_readonly: bool = True) -> Any:
    """Verify & attest a read-only 1D i64 buffer in `[lo, hi]` once so subsequent calls skip O(N) `all_in` scans."""
    mod = _resolve_native_mod(target)
    _ensure_no_writable_base(arr)
    if make_readonly and hasattr(arr, "flags") and getattr(arr.flags, "writeable", False):
        arr.flags.writeable = False
    mod.__nytro_attest_bounds__(arr, int(lo), int(hi))
    return arr


def attest_finite(target: Any, arr: Any, *, make_readonly: bool = True) -> Any:
    """Verify & attest a read-only 1D f64/f32 buffer has zero NaN/Inf once so subsequent calls skip O(N) scans."""
    mod = _resolve_native_mod(target)
    _ensure_no_writable_base(arr)
    if make_readonly and hasattr(arr, "flags") and getattr(arr.flags, "writeable", False):
        arr.flags.writeable = False
    mod.__nytro_attest_finite__(arr)
    return arr


def attest_clear(target: Any) -> int:
    """Release all read-only attested buffer pins registered on `target`."""
    mod = _resolve_native_mod(target)
    return int(mod.__nytro_attest_clear__())


def Slice2DView(buf: Any, rows: int, cols: int) -> Any:
    """Zero-copy 2D C-contiguous view over a flat 1D buffer (`array.array`, `bytearray`, `memoryview`, `bytes`, or `ndarray`).

    Validates `rows * cols == len(buf)` once at construction so callers can pass 1D Python buffers
    directly into verified `Slice2D[T]` / `MutSlice2D[T]` kernels with 100% inner-loop bounds elision.
    """
    r = int(rows)
    c = int(cols)
    if r < 1 or c < 1:
        raise ValueError(f"Slice2DView requires rows >= 1 and cols >= 1, got ({r}, {c})")
    if hasattr(buf, "ndim") and hasattr(buf, "reshape") and hasattr(buf, "flags"):
        if getattr(buf, "ndim", 0) == 1 and getattr(buf.flags, "c_contiguous", False):
            if int(buf.shape[0]) != r * c:
                raise ValueError(f"Slice2DView length mismatch: len(buf)={buf.shape[0]} != {r} * {c}")
            return buf.reshape((r, c))
    mv = memoryview(buf)
    if mv.ndim != 1 or not mv.c_contiguous:
        raise ValueError("Slice2DView requires a C-contiguous 1D buffer")
    if len(mv) != r * c:
        raise ValueError(f"Slice2DView length mismatch: len(buf)={len(mv)} != {r} * {c}")
    fmt = mv.format
    if fmt == "B":
        return mv.cast("B", shape=(r, c))
    return mv.cast("B").cast(fmt, shape=(r, c))


def verified_module(
    *targets: Any,
    cache_dir: Optional[str] = None,
    helpers: Optional[Sequence[Any]] = None,
    backend: Optional[str] = None,
    target: Optional[str] = None,
    strict_fp: bool = False,
    allow_strided: bool = False,
    strided: bool = False,
    module_name: Optional[str] = None,
    maxnreg: Optional[int] = None,
    max_occupancy: Optional[int] = None,
    maxntid: Optional[Sequence[int]] = None,
    pdl: Optional[bool] = None,
) -> Any:
    """Compile, verify, and link a batch of kernels in a single `.c` translation unit & `.abi3.so` (issue #51 P1).

    Reduces multi-kernel cold-start compilation latency by 6x-10x (1 `nytro` + `nytro-check` + Clang
    invocation instead of N separate invocations). Usable either as a class decorator:

        @nytro.verified_module
        class MyKernels:
            def f1(a: Slice[f64]) -> f64: ...
            def f2(a: Slice[f64]) -> f64: ...

    or functionally:

        ns = nytro.verified_module(f1, f2, f3)
    """
    from types import SimpleNamespace

    tuning = {"maxnreg": maxnreg, "max_occupancy": max_occupancy, "maxntid": maxntid, "pdl": pdl}
    use_strided = bool(allow_strided or strided)

    def _compile_batch(fns: List[Any], host_cls: Optional[type] = None) -> Any:
        if not fns:
            raise ValueError("verified_module requires at least one kernel function")
        fn_srcs: List[str] = []
        fn_names: List[str] = []
        seen_names: set = set()
        all_helper_srcs: List[str] = []
        seen_helpers: set = set()
        all_struct_srcs: List[str] = []
        seen_structs: set = set()

        for fn_obj in fns:
            src = _normalize_fn_source(fn_obj)
            fn_srcs.append(src)
            fn_names.append(fn_obj.__name__)
            seen_names.add(fn_obj.__name__)

        for fn_obj, src in zip(fns, fn_srcs):
            for h_src in _collect_helper_sources(fn_obj, src, helpers):
                h_key = hashlib.sha256(h_src.encode("utf-8")).hexdigest()
                if h_key not in seen_helpers:
                    # Skip helpers that are already primary functions in this module
                    hdr = h_src.lstrip().splitlines()[0] if h_src.strip() else ""
                    if hdr.startswith("def "):
                        h_name = hdr[4:].split("(", 1)[0].strip()
                        if h_name in seen_names:
                            continue
                    seen_helpers.add(h_key)
                    all_helper_srcs.append(h_src)

        for fn_obj in fns:
            for s_src in _collect_struct_sources(fn_obj, all_helper_srcs + fn_srcs):
                s_key = hashlib.sha256(s_src.encode("utf-8")).hexdigest()
                if s_key not in seen_structs:
                    seen_structs.add(s_key)
                    all_struct_srcs.append(s_src)

        bundle_src = "\n".join(all_struct_srcs + all_helper_srcs + fn_srcs)

        be = (backend or target or os.environ.get("NYTRO_BACKEND") or "c").strip().lower()
        if be in ("rust", "rs"):
            be_norm = "rust"
        elif be in ("metal", "gpu", "mps"):
            be_norm = "metal"
        elif be in ("cuda", "ptx", "nvptx"):
            be_norm = "cuda"
        elif be in ("rocm", "hip", "amd"):
            be_norm = "rocm"
        else:
            be_norm = "c"

        base_name = module_name or (host_cls.__name__ if host_cls is not None else fn_names[0])
        base_clean = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in base_name)
        key_backend = f"{be_norm}_strictfp" if strict_fp else be_norm
        cuda_env, cuda_tag = _cuda_tuning_env(be_norm, **tuning)
        key_backend += cuda_tag
        src_hash = compute_jit_cache_key(bundle_src, key_backend)
        mod_key = f"pyrmod_{base_clean}_{src_hash}"

        cdir = cache_dir or _default_cache_dir()
        os.makedirs(cdir, mode=0o700, exist_ok=True)
        ext_suffix = "pyd" if sys.platform == "win32" else "abi3.so"
        so_path = os.path.join(cdir, f"{mod_key}.{ext_suffix}")
        so_sha_path = f"{so_path}.sha256"
        cert_path = os.path.join(cdir, f"{mod_key}.pyrcert")
        pyvir_path = os.path.join(cdir, f"{mod_key}.pyvir")
        smt2_path = os.path.join(cdir, f"{mod_key}.smt2")

        def _bind_all(primary_fn: Any) -> Any:
            base_meta = _REGISTRY[primary_fn]
            mod_obj = base_meta["mod"]
            if use_strided:
                setter = getattr(mod_obj, "__nytro_set_allow_strided__", None)
                if setter is not None:
                    setter(True)
            bound: Dict[str, Any] = {}
            for fn_obj, fname, fsrc in zip(fns, fn_names, fn_srcs):
                nfn = getattr(mod_obj, fname)
                if nfn not in _REGISTRY:
                    _REGISTRY[nfn] = dict(base_meta, function=fname, source=fsrc)
                wrapped = _wrap_struct_abi(fn_obj, nfn)
                bound[fname] = wrapped
            if host_cls is not None:
                for fname, wfn in bound.items():
                    setattr(host_cls, fname, staticmethod(wfn))
                host_cls.__nytro_module__ = mod_obj
                host_cls.__nytro_manifest__ = base_meta
                return host_cls
            ns = SimpleNamespace(**bound)
            ns.__nytro_module__ = mod_obj
            ns.__nytro_manifest__ = base_meta
            return ns

        if (
            os.path.exists(so_path)
            and os.path.exists(so_sha_path)
            and os.path.exists(cert_path)
            and os.path.exists(pyvir_path)
        ):
            try:
                loaded0 = _load_and_verify_so(
                    mod_key, fn_names[0], fn_srcs[0], so_path, cert_path, pyvir_path, smt2_path, cache_hit=True
                )
                return _bind_all(loaded0)
            except (VerificationError, OSError):
                pass

        lock_path = os.path.join(cdir, f"{mod_key}.lock")
        with _cache_file_lock(lock_path):
            if (
                os.path.exists(so_path)
                and os.path.exists(so_sha_path)
                and os.path.exists(cert_path)
                and os.path.exists(pyvir_path)
            ):
                try:
                    loaded0 = _load_and_verify_so(
                        mod_key, fn_names[0], fn_srcs[0], so_path, cert_path, pyvir_path, smt2_path, cache_hit=True
                    )
                    return _bind_all(loaded0)
                except (VerificationError, OSError):
                    pass

            rt_lib = ""
            if be_norm == "rust":
                rt_lib = _runtime_lib_path()
            else:
                try:
                    rt_lib = _runtime_lib_path()
                except FileNotFoundError:
                    rt_lib = ""
            py_inc = _python_include_dir()
            nytro_bin = _bin_path("nytro")

            py_tmp = os.path.join(cdir, f"{mod_key}.py")
            py_stage = f"{py_tmp}.tmp.{os.getpid()}.{threading.get_ident()}"
            with open(py_stage, "w", encoding="utf-8") as f:
                f.write(bundle_src)
            os.replace(py_stage, py_tmp)

            cmd = [
                nytro_bin,
                "build",
                py_tmp,
                "--out-dir",
                cdir,
                "--backend",
                be_norm,
            ]
            if py_inc:
                cmd.extend(["--python-include", py_inc])
            if rt_lib:
                cmd.extend(["--runtime-lib", rt_lib])
            if strict_fp:
                cmd.append("--strict-fp")

            cli_env = dict(os.environ, **cuda_env)
            cli_env["NYTRO_PYTHON"] = sys.executable
            res = subprocess.run(cmd, capture_output=True, text=True, env=cli_env, check=False)
            if res.returncode != 0:
                err_txt = (res.stderr or res.stdout).strip()
                parsed = None
                for ln in reversed(err_txt.splitlines()):
                    if ln.startswith("{") and ln.endswith("}"):
                        try:
                            parsed = json.loads(ln)
                            break
                        except json.JSONDecodeError:
                            pass
                if parsed:
                    raise VerificationError(
                        parsed.get("message", err_txt),
                        code=parsed.get("code", "VERIFY_FAIL"),
                        line=parsed.get("line"),
                        col=parsed.get("col"),
                        counterexample=parsed.get("counterexample"),
                        z3_model=parsed.get("z3_model"),
                        suggestion=parsed.get("suggestion"),
                        caret_diagnostic=err_txt,
                        raw_json=parsed,
                    )
                raise VerificationError(err_txt)

            loaded0 = _load_and_verify_so(
                mod_key, fn_names[0], fn_srcs[0], so_path, cert_path, pyvir_path, smt2_path, cache_hit=False
            )
            return _bind_all(loaded0)

    def _decorator(obj: Any) -> Any:
        if isinstance(obj, type):
            fns = []
            for k, v in obj.__dict__.items():
                if k.startswith("_"):
                    continue
                if isinstance(v, staticmethod):
                    v = v.__func__
                if inspect.isfunction(v):
                    fns.append(v)
            return _compile_batch(fns, host_cls=obj)
        raise TypeError("@verified_module decorates a class of kernel methods or accepts kernel functions directly")

    if len(targets) == 1 and isinstance(targets[0], type):
        return _decorator(targets[0])
    if targets:
        return _compile_batch(list(targets), host_cls=None)
    return _decorator


from nytro.dispatch import AdaptiveDispatcher, FallbackSignal  # noqa: E402,F401


def __getattr__(name: str) -> Any:
    if name in ("plugins", "testing"):
        return importlib.import_module(f"nytro.{name}")
    raise AttributeError(f"module 'nytro' has no attribute {name!r}")
