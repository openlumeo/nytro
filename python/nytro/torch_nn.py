"""Drop-In Formally-Verified PyTorch `nn.Module` Layers (`nytro.torch_nn`).

Zero-config, proof-carrying PyTorch modules backed by `nytro.torch_bridge`:
  - `VerifiedRMSNorm(dim, eps=1e-5, backend="auto")`
  - `VerifiedGELU(backend="auto")`
  - `VerifiedLogSoftmax(dim=-1, backend="auto")`
  - `VerifiedFlashAttention(d_model, n_heads, backend="auto")`
  - `VerifiedTransformerBlock(d_model, n_heads, mlp_mult=4, eps=1e-5, backend="auto")`
  - `replace_with_verified(model, backend="auto")` — swap standard PyTorch layers in-place!
  - `get_proof_summary(backend="auto")` — inspect cryptographic PyVIR SHA-256 & telemetry.

Key guarantees:
  1. **No-Proof-No-Op:** Every kernel is compiled from frozen `PyVIR`, independently audited by
     `nytro-check` (`witnesses_bound=true`), and cached in `~/.cache/nytro/torch_nn/`.
  2. **Zero Graph Breaks:** Works natively with `torch.compile(model, fullgraph=True)` and
     `torch.autograd.gradcheck` across both forward and backward passes.
  3. **Auto-Hybrid Performance (`backend="auto"`):** On Apple Silicon, binds bandwidth-bound ops
     (`RMSNorm`, `GELU`, `LogSoftmax`) to 12-core NEON-vectorized verified C11 (zero copy,
     sub-microsecond launch) and compute-bound `FlashAttention-2` (forward + 2-pass SRAM backward)
     to verified Apple Metal GPU — both sharing the **identical cryptographic `PyVIR` SHA-256**!
"""

from __future__ import annotations

import ctypes.util
import hashlib
import hmac
import importlib.machinery
import importlib.util
import math
import os
import platform
import subprocess
import sysconfig
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import nytro
from nytro.torch_bridge import RegisteredOpSpec, register_transformer_ops

# Self-contained formally-verified Transformer forward+backward kernel module (works from wheel!)
_VERIFIED_TORCH_NN_SRC = '''"""Self-contained Nytro verified Transformer ops for `nytro.torch_nn`."""
from nytro import (
    MutSlice, MutSlice2D, MutSlice3D, Slice, Slice2D, Slice3D,
    cols, dim0, dim1, dim2, exp, f32, i64, log, prange, requires, rows, sqrt, tanh, verified,
)

@verified
def rmsnorm_2d_fwd_f32(x: Slice2D[f32], w: Slice[f32], out: MutSlice2D[f32], rstd: MutSlice[f32], eps: f32) -> i64:
    requires(rows(x) >= 1)
    requires(cols(x) >= 1)
    requires(len(w) == cols(x))
    requires(rows(out) == rows(x))
    requires(cols(out) == cols(x))
    requires(len(rstd) == rows(x))
    requires(eps > 0.0)
    r: i64 = rows(x)
    c: i64 = cols(x)
    for i in prange(0, r):
        s: f32 = f32(0.0)
        for j in range(0, c):
            v: f32 = x[i, j]
            s = s + v * v
        inv: f32 = f32(1.0) / sqrt(s / f32(c) + eps)
        rstd[i] = inv
        for j in range(0, c):
            out[i, j] = x[i, j] * inv * w[j]
    return r

@verified
def rmsnorm_2d_bwd_dx_f32(dy: Slice2D[f32], x: Slice2D[f32], w: Slice[f32], rstd: Slice[f32], dx: MutSlice2D[f32]) -> i64:
    requires(rows(x) >= 1)
    requires(cols(x) >= 1)
    requires(rows(dy) == rows(x))
    requires(cols(dy) == cols(x))
    requires(len(w) == cols(x))
    requires(len(rstd) == rows(x))
    requires(rows(dx) == rows(x))
    requires(cols(dx) == cols(x))
    r: i64 = rows(x)
    c: i64 = cols(x)
    inv_c: f32 = f32(1.0) / f32(c)
    for i in prange(0, r):
        ri: f32 = rstd[i]
        dot_wx: f32 = f32(0.0)
        for j in range(0, c):
            dot_wx = dot_wx + dy[i, j] * w[j] * x[i, j]
        coeff: f32 = ri * ri * dot_wx * inv_c
        for j in range(0, c):
            dx[i, j] = ri * (dy[i, j] * w[j] - x[i, j] * coeff)
    return r

@verified
def rmsnorm_2d_bwd_dw_f32(dy: Slice2D[f32], x: Slice2D[f32], rstd: Slice[f32], dw: MutSlice[f32]) -> i64:
    requires(rows(x) >= 1)
    requires(cols(x) >= 1)
    requires(rows(dy) == rows(x))
    requires(cols(dy) == cols(x))
    requires(len(rstd) == rows(x))
    requires(len(dw) == cols(x))
    r: i64 = rows(x)
    c: i64 = cols(x)
    for j in prange(0, c):
        acc: f32 = f32(0.0)
        for i in range(0, r):
            acc = acc + dy[i, j] * x[i, j] * rstd[i]
        dw[j] = acc
    return c

@verified
def gelu_tanh_f32(x: Slice[f32], out: MutSlice[f32]) -> i64:
    requires(len(x) >= 1)
    requires(len(out) == len(x))
    n: i64 = len(x)
    c0: f32 = f32(0.7978845608028654)
    c1: f32 = f32(0.044715)
    half: f32 = f32(0.5)
    one: f32 = f32(1.0)
    for i in prange(0, n):
        v: f32 = x[i]
        inner: f32 = c0 * (v + c1 * v * v * v)
        out[i] = half * v * (one + tanh(inner))
    return n

@verified
def gelu_tanh_bwd_f32(x: Slice[f32], dy: Slice[f32], dx: MutSlice[f32]) -> i64:
    requires(len(x) >= 1)
    requires(len(dy) == len(x))
    requires(len(dx) == len(x))
    n: i64 = len(x)
    c0: f32 = f32(0.7978845608028654)
    c1: f32 = f32(0.044715)
    c3: f32 = f32(0.134145)
    half: f32 = f32(0.5)
    one: f32 = f32(1.0)
    for i in prange(0, n):
        v: f32 = x[i]
        v2: f32 = v * v
        inner: f32 = c0 * (v + c1 * v * v2)
        t: f32 = tanh(inner)
        sech2: f32 = one - t * t
        d_inner: f32 = c0 * (one + c3 * v2)
        dx[i] = dy[i] * (half * (one + t) + half * v * sech2 * d_inner)
    return n

@verified
def log_softmax_2d_f32(x: Slice2D[f32], out: MutSlice2D[f32]) -> i64:
    requires(rows(x) >= 1)
    requires(cols(x) >= 1)
    requires(rows(out) == rows(x))
    requires(cols(out) == cols(x))
    r: i64 = rows(x)
    c: i64 = cols(x)
    for i in prange(0, r):
        mx: f32 = x[i, 0]
        for j in range(1, c):
            mx = max(mx, x[i, j])
        s: f32 = f32(1.0)
        s = exp(x[i, 0] - mx)
        for j in range(1, c):
            s = s + exp(x[i, j] - mx)
        if s < f32(1.0):
            s = f32(1.0)
        lse: f32 = mx + log(s)
        for j in range(0, c):
            out[i, j] = x[i, j] - lse
    return r

@verified
def log_softmax_2d_bwd_f32(dy: Slice2D[f32], y: Slice2D[f32], dx: MutSlice2D[f32]) -> i64:
    requires(rows(y) >= 1)
    requires(cols(y) >= 1)
    requires(rows(dy) == rows(y))
    requires(cols(dy) == cols(y))
    requires(rows(dx) == rows(y))
    requires(cols(dx) == cols(y))
    r: i64 = rows(y)
    c: i64 = cols(y)
    for i in prange(0, r):
        sum_dy: f32 = f32(0.0)
        for j in range(0, c):
            sum_dy = sum_dy + dy[i, j]
        for j in range(0, c):
            dx[i, j] = dy[i, j] - exp(y[i, j]) * sum_dy
    return r

@verified
def flash_attn_causal_fwd_lse_f32(
    q: Slice3D[f32], k: Slice3D[f32], v: Slice3D[f32],
    out: MutSlice3D[f32], lse: MutSlice2D[f32], scale: f32,
) -> i64:
    requires(dim0(q) >= 1)
    requires(dim1(q) >= 1)
    requires(dim2(q) >= 1)
    requires(dim0(k) == dim0(q))
    requires(dim1(k) == dim1(q))
    requires(dim2(k) == dim2(q))
    requires(dim0(v) == dim0(q))
    requires(dim1(v) == dim1(q))
    requires(dim2(v) == dim2(q))
    requires(dim0(out) == dim0(q))
    requires(dim1(out) == dim1(q))
    requires(dim2(out) == dim2(q))
    requires(rows(lse) == dim0(q))
    requires(cols(lse) == dim1(q))
    requires(scale > 0.0)
    heads: i64 = dim0(q)
    seq_len: i64 = dim1(q)
    head_dim: i64 = dim2(q)
    for h in prange(0, heads):
        for i in range(0, seq_len):
            s0: f32 = f32(0.0)
            for d in range(0, head_dim):
                s0 += q[h, i, d] * k[h, 0, d]
            m_i: f32 = s0 * scale
            l_i: f32 = f32(1.0)
            for d in range(0, head_dim):
                out[h, i, d] = v[h, 0, d]
            for j in range(1, i + 1):
                s: f32 = f32(0.0)
                for d in range(0, head_dim):
                    s += q[h, i, d] * k[h, j, d]
                s = s * scale
                m_new: f32 = max(m_i, s)
                alpha: f32 = exp(m_i - m_new)
                p: f32 = exp(s - m_new)
                l_i = l_i * alpha + p
                m_i = m_new
                for d in range(0, head_dim):
                    out[h, i, d] = out[h, i, d] * alpha + p * v[h, j, d]
            inv_l: f32 = f32(1.0) / max(l_i, f32(1.0))
            for d in range(0, head_dim):
                out[h, i, d] = out[h, i, d] * inv_l
            lse[h, i] = m_i + log(max(l_i, f32(1.0)))
    return heads

@verified
def flash_attn_causal_bwd_f32(
    q: Slice3D[f32], k: Slice3D[f32], v: Slice3D[f32],
    out: Slice3D[f32], lse: Slice2D[f32], dout: Slice3D[f32],
    dq: MutSlice3D[f32], dk: MutSlice3D[f32], dv: MutSlice3D[f32], scale: f32,
) -> i64:
    requires(dim0(q) >= 1)
    requires(dim1(q) >= 1)
    requires(dim2(q) >= 1)
    requires(dim0(k) == dim0(q))
    requires(dim1(k) == dim1(q))
    requires(dim2(k) == dim2(q))
    requires(dim0(v) == dim0(q))
    requires(dim1(v) == dim1(q))
    requires(dim2(v) == dim2(q))
    requires(dim0(out) == dim0(q))
    requires(dim1(out) == dim1(q))
    requires(dim2(out) == dim2(q))
    requires(rows(lse) == dim0(q))
    requires(cols(lse) == dim1(q))
    requires(dim0(dout) == dim0(q))
    requires(dim1(dout) == dim1(q))
    requires(dim2(dout) == dim2(q))
    requires(dim0(dq) == dim0(q))
    requires(dim1(dq) == dim1(q))
    requires(dim2(dq) == dim2(q))
    requires(dim0(dk) == dim0(q))
    requires(dim1(dk) == dim1(q))
    requires(dim2(dk) == dim2(q))
    requires(dim0(dv) == dim0(q))
    requires(dim1(dv) == dim1(q))
    requires(dim2(dv) == dim2(q))
    requires(scale > 0.0)
    heads: i64 = dim0(q)
    seq_len: i64 = dim1(q)
    head_dim: i64 = dim2(q)
    for h in prange(0, heads):
        for j in range(0, seq_len):
            for d in range(0, head_dim):
                dk[h, j, d] = f32(0.0)
                dv[h, j, d] = f32(0.0)
        for i in range(0, seq_len):
            di_val: f32 = f32(0.0)
            for d in range(0, head_dim):
                di_val = di_val + dout[h, i, d] * out[h, i, d]
                dq[h, i, d] = f32(0.0)
            lse_i: f32 = lse[h, i]
            for j in range(0, i + 1):
                s: f32 = f32(0.0)
                dp: f32 = f32(0.0)
                for d in range(0, head_dim):
                    s = s + q[h, i, d] * k[h, j, d]
                    dp = dp + dout[h, i, d] * v[h, j, d]
                p: f32 = exp(s * scale - lse_i)
                ds: f32 = p * (dp - di_val) * scale
                for d in range(0, head_dim):
                    dq[h, i, d] = dq[h, i, d] + ds * k[h, j, d]
                    dk[h, j, d] = dk[h, j, d] + ds * q[h, i, d]
                    dv[h, j, d] = dv[h, j, d] + p * dout[h, i, d]
    return heads
'''

_BACKEND_MODS: Dict[str, Tuple[Any, str, str]] = {}
_REGISTERED_NS: Dict[str, Tuple[str, Dict[str, RegisteredOpSpec]]] = {}


def _cache_root() -> Path:
    base = Path(os.environ.get("NYTRO_CACHE_DIR", str(Path.home() / ".cache" / "nytro")))
    src_hash = hashlib.sha256(_VERIFIED_TORCH_NN_SRC.encode("utf-8")).hexdigest()[:16]
    return base / "torch_nn" / f"{nytro.__version__}_{src_hash}"


def _has_libcuda() -> bool:
    if platform.system() != "Linux":
        return False
    if ctypes.util.find_library("cuda") is not None:
        return True
    for candidate in (
        "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
        "/usr/lib/aarch64-linux-gnu/libcuda.so.1",
        "/usr/lib64/libcuda.so.1",
    ):
        if os.path.exists(candidate):
            return True
    return False


def _build_or_load_backend(backend: str) -> Tuple[Any, str, str]:
    """Compile (once, cached) and load the verified `.abi3.so` for `backend` (`c`, `metal`, or `cuda`)."""
    if backend in _BACKEND_MODS:
        return _BACKEND_MODS[backend]

    out_dir = _cache_root() / backend
    out_dir.mkdir(parents=True, exist_ok=True)
    mod_name = "nytro_torch_nn"
    src_path = out_dir / f"{mod_name}.py"
    so_path = out_dir / f"{mod_name}.abi3.so"
    so_sha_path = out_dir / f"{mod_name}.abi3.so.sha256"
    cert_path = out_dir / f"{mod_name}.pyrcert"
    pyvir_path = out_dir / f"{mod_name}.pyvir"

    # Treat missing `.abi3.so.sha256` sidecar gracefully as a cache miss (rebuilds & writes sidecar cleanly).
    cache_hit = so_path.is_file() and so_sha_path.is_file() and cert_path.is_file() and pyvir_path.is_file()
    if not cache_hit:
        src_path.write_text(_VERIFIED_TORCH_NN_SRC, encoding="utf-8")
        cli = nytro._bin_path("nytro")
        rt = nytro._runtime_lib_path()
        cmd = [cli, "build", str(src_path), "--out-dir", str(out_dir), "--backend", backend, "--runtime-lib", rt]
        py_inc = sysconfig.get_path("include") or ""
        if py_inc and os.path.isfile(os.path.join(py_inc, "Python.h")):
            cmd.extend(["--python-include", py_inc])
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Nytro torch_nn build ({backend}) failed:\n{proc.stdout}\n{proc.stderr}")

    # Pre-load TCB & binary integrity gate BEFORE `exec_module` / `dlopen`:
    checker = nytro._bin_path("nytro-check")
    chk = subprocess.run(
        [checker, str(cert_path), "--pyvir", str(pyvir_path)],
        capture_output=True,
        text=True,
    )
    if chk.returncode != 0:
        raise nytro.VerificationError(
            f"Pre-load `nytro-check` rejected `torch_nn` ({backend}): {chk.stderr.strip() or chk.stdout.strip()}",
            code="TCB_REJECTED",
        )
    actual_so_sha = hashlib.sha256(so_path.read_bytes()).hexdigest()
    if cache_hit and so_sha_path.is_file():
        expected_so_sha = so_sha_path.read_text(encoding="utf-8").strip()
        if not hmac.compare_digest(expected_so_sha, actual_so_sha):
            raise nytro.VerificationError(
                f"Cached `torch_nn` binary SHA-256 mismatch for `{backend}` (possible cache tampering!)",
                code="BINARY_TAMPERED",
            )
    else:
        tmp_sha = out_dir / f"{mod_name}.abi3.so.sha256.tmp.{os.getpid()}"
        tmp_sha.write_text(actual_so_sha + "\n", encoding="utf-8")
        os.replace(tmp_sha, so_sha_path)

    loader = importlib.machinery.ExtensionFileLoader(mod_name, str(so_path))
    spec = importlib.util.spec_from_loader(mod_name, loader)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    mf = mod.__nytro_manifest__()
    cert_text = cert_path.read_text(encoding="utf-8")
    expected_line = f"PYVIR_SHA256 {mf['pyvir_sha256']}"
    if not any(hmac.compare_digest(line, expected_line) for line in cert_text.splitlines()):
        raise nytro.VerificationError(
            f"Binary-to-certificate PYVIR_SHA256 mismatch for `torch_nn` ({backend})!",
            code="BINARY_CERT_MISMATCH",
        )
    _BACKEND_MODS[backend] = (mod, str(cert_path), str(pyvir_path))
    return _BACKEND_MODS[backend]


class _HybridVerifiedModule:
    """Routes bandwidth-bound ops to 12-core C11 and compute-bound FlashAttention-2 to Metal GPU,
    after proving both compiled `.abi3.so` modules share the EXACT SAME cryptographic `PyVIR` SHA-256!
    """

    def __init__(self, c_mod: Any, metal_mod: Any) -> None:
        c_mf = c_mod.__nytro_manifest__()
        m_mf = metal_mod.__nytro_manifest__()
        if c_mf["pyvir_sha256"] != m_mf["pyvir_sha256"]:
            raise ValueError("Hybrid C11/Metal PyVIR SHA-256 mismatch!")
        self._c = c_mod
        self._m = metal_mod
        self._mf = dict(c_mf)
        self._mf["backend"] = "hybrid(c11+metal)"

    def __nytro_manifest__(self) -> Dict[str, Any]:
        return dict(self._mf)

    def __nytro_metal_info__(self) -> Dict[str, Any]:
        return self._m.__nytro_metal_info__()

    # Bandwidth-bound ops -> 12-core NEON C11 (zero copy, sub-us launch)
    def rmsnorm_2d_fwd_f32(self, *args: Any) -> Any:
        return self._c.rmsnorm_2d_fwd_f32(*args)

    def rmsnorm_2d_bwd_dx_f32(self, *args: Any) -> Any:
        return self._c.rmsnorm_2d_bwd_dx_f32(*args)

    def rmsnorm_2d_bwd_dw_f32(self, *args: Any) -> Any:
        return self._c.rmsnorm_2d_bwd_dw_f32(*args)

    def gelu_tanh_f32(self, *args: Any) -> Any:
        return self._c.gelu_tanh_f32(*args)

    def gelu_tanh_bwd_f32(self, *args: Any) -> Any:
        return self._c.gelu_tanh_bwd_f32(*args)

    def log_softmax_2d_f32(self, *args: Any) -> Any:
        return self._c.log_softmax_2d_f32(*args)

    def log_softmax_2d_bwd_f32(self, *args: Any) -> Any:
        return self._c.log_softmax_2d_bwd_f32(*args)

    # Compute-bound O(T^2) FlashAttention-2 -> Apple Silicon Metal GPU!
    def flash_attn_causal_fwd_lse_f32(self, *args: Any) -> Any:
        return self._m.flash_attn_causal_fwd_lse_f32(*args)

    def flash_attn_causal_bwd_f32(self, *args: Any) -> Any:
        return self._m.flash_attn_causal_bwd_f32(*args)


def _ensure_registered(backend: str = "auto") -> Tuple[str, Dict[str, RegisteredOpSpec]]:
    if backend not in ("auto", "c", "metal", "cuda"):
        raise ValueError(f"Unsupported backend `{backend}` (expected 'auto', 'c', 'metal', or 'cuda')")
    if backend in _REGISTERED_NS:
        return _REGISTERED_NS[backend]

    import torch  # type: ignore

    if backend == "c":
        mod, cert, pyvir = _build_or_load_backend("c")
    elif backend == "metal":
        mod, cert, pyvir = _build_or_load_backend("metal")
    elif backend == "cuda":
        mod, cert, pyvir = _build_or_load_backend("cuda")
    else:
        c_mod, cert, pyvir = _build_or_load_backend("c")
        if platform.system() == "Darwin" and platform.machine() == "arm64":
            m_mod, _m_cert, _m_pyvir = _build_or_load_backend("metal")
            if hasattr(m_mod, "__nytro_metal_info__") and m_mod.__nytro_metal_info__().get("available", False):
                mod = _HybridVerifiedModule(c_mod, m_mod)
            else:
                mod = c_mod
        elif _has_libcuda():
            cu_mod, cu_cert, cu_pyvir = _build_or_load_backend("cuda")
            if hasattr(cu_mod, "__nytro_cuda_info__") and cu_mod.__nytro_cuda_info__().get("available", False):
                mod, cert, pyvir = cu_mod, cu_cert, cu_pyvir
            else:
                mod = c_mod
        else:
            mod = c_mod

    pyvir_prefix = mod.__nytro_manifest__()["pyvir_sha256"][:12]
    ns = f"nytro_nn_{backend}_{pyvir_prefix}"
    specs = register_transformer_ops(
        mod,
        mod,
        namespace=ns,
        torch_mod=torch,
        cert_paths={"autograd": (cert, pyvir), "fwd": (cert, pyvir)},
    )
    _REGISTERED_NS[backend] = (ns, specs)
    return ns, specs


def get_proof_summary(backend: str = "auto") -> Dict[str, Any]:
    """Return cryptographic PyVIR SHA-256, backend routing, and Metal/CUDA telemetry for `backend`."""
    ns, specs = _ensure_registered(backend)
    first = next(iter(specs.values()))
    summary: Dict[str, Any] = {
        "namespace": ns,
        "backend": first.backend,
        "pyvir_sha256": first.pyvir_sha256,
        "ops": sorted(specs.keys()),
    }
    if "metal" in _BACKEND_MODS:
        m_mod = _BACKEND_MODS["metal"][0]
        if hasattr(m_mod, "__nytro_metal_info__"):
            summary["metal"] = m_mod.__nytro_metal_info__()
    if "cuda" in _BACKEND_MODS:
        cu_mod = _BACKEND_MODS["cuda"][0]
        if hasattr(cu_mod, "__nytro_cuda_info__"):
            summary["cuda"] = cu_mod.__nytro_cuda_info__()
    return summary


# ---------------------------------------------------------------------------
# Drop-In PyTorch `nn.Module` Layers (lazy `torch` import so wheel stays 0-dep!)
# ---------------------------------------------------------------------------
def _require_torch_nn() -> Any:
    try:
        import torch  # type: ignore
        import torch.nn as nn  # type: ignore
    except ImportError as exc:
        raise ImportError("PyTorch (`torch >= 2.4`) is required to instantiate `nytro.torch_nn` layers.") from exc
    return torch, nn


class _LazyNNModuleMeta(type):
    """Allows importing `nytro.torch_nn` cleanly even when PyTorch is not installed."""


def _make_layers() -> Tuple[Any, ...]:
    torch, nn = _require_torch_nn()

    class VerifiedRMSNorm(nn.Module):
        """Drop-in formally-verified RMSNorm supporting arbitrary `[..., dim]` tensors."""

        def __init__(self, dim: int, eps: float = 1e-5, backend: str = "auto") -> None:
            super().__init__()
            self.dim = int(dim)
            self.eps = float(eps)
            self.backend = backend
            self.weight = nn.Parameter(torch.ones(self.dim, dtype=torch.float32))
            self._ns, _ = _ensure_registered(backend)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            orig_shape = x.shape
            x2d = x.reshape(-1, self.dim)
            op = getattr(torch.ops, self._ns).rmsnorm_2d
            out, _rstd = op(x2d, self.weight, self.eps)
            return out.reshape(orig_shape)

    class VerifiedGELU(nn.Module):
        """Drop-in formally-verified tanh-GELU (`nn.GELU(approximate='tanh')`)."""

        def __init__(self, backend: str = "auto") -> None:
            super().__init__()
            self.backend = backend
            self._ns, _ = _ensure_registered(backend)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            op = getattr(torch.ops, self._ns).gelu_tanh
            return op(x)

    class VerifiedLogSoftmax(nn.Module):
        """Drop-in formally-verified LogSoftmax over the last dimension (`[..., C]`)."""

        def __init__(self, dim: int = -1, backend: str = "auto") -> None:
            super().__init__()
            if dim != -1:
                raise ValueError("VerifiedLogSoftmax currently supports dim=-1")
            self.dim = dim
            self.backend = backend
            self._ns, _ = _ensure_registered(backend)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            orig_shape = x.shape
            c = orig_shape[-1]
            x2d = x.reshape(-1, c)
            op = getattr(torch.ops, self._ns).log_softmax_2d
            return op(x2d).reshape(orig_shape)

    class VerifiedFlashAttention(nn.Module):
        """Drop-in formally-verified Multi-Head Causal FlashAttention-2 (`[B, T, D]` or `[T, D]`)."""

        def __init__(self, d_model: int, n_heads: int, backend: str = "auto", bias: bool = False) -> None:
            super().__init__()
            if d_model % n_heads != 0:
                raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
            self.d_model = int(d_model)
            self.n_heads = int(n_heads)
            self.head_dim = self.d_model // self.n_heads
            self.scale = 1.0 / math.sqrt(self.head_dim)
            self.backend = backend
            self.qkv_proj = nn.Linear(self.d_model, 3 * self.d_model, bias=bias)
            self.out_proj = nn.Linear(self.d_model, self.d_model, bias=bias)
            self._ns, _ = _ensure_registered(backend)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            is_2d = x.ndim == 2
            if is_2d:
                x = x.unsqueeze(0)
            bsz, seq_len, _ = x.shape
            qkv = self.qkv_proj(x).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
            q = qkv[:, :, 0].permute(0, 2, 1, 3).contiguous().view(bsz * self.n_heads, seq_len, self.head_dim)
            k = qkv[:, :, 1].permute(0, 2, 1, 3).contiguous().view(bsz * self.n_heads, seq_len, self.head_dim)
            v = qkv[:, :, 2].permute(0, 2, 1, 3).contiguous().view(bsz * self.n_heads, seq_len, self.head_dim)
            op = getattr(torch.ops, self._ns).flash_attn_causal
            attn, _lse = op(q, k, v, self.scale)
            attn = attn.view(bsz, self.n_heads, seq_len, self.head_dim).permute(0, 2, 1, 3).contiguous()
            out = self.out_proj(attn.view(bsz, seq_len, self.d_model))
            return out.squeeze(0) if is_2d else out

    class VerifiedTransformerBlock(nn.Module):
        """Drop-in Pre-Norm Causal Transformer Block built 100% from verified Nytro layers."""

        def __init__(
            self,
            d_model: int,
            n_heads: int,
            mlp_mult: int = 4,
            eps: float = 1e-5,
            backend: str = "auto",
        ) -> None:
            super().__init__()
            self.norm1 = VerifiedRMSNorm(d_model, eps=eps, backend=backend)
            self.attn = VerifiedFlashAttention(d_model, n_heads, backend=backend)
            self.norm2 = VerifiedRMSNorm(d_model, eps=eps, backend=backend)
            self.fc1 = nn.Linear(d_model, d_model * mlp_mult, bias=False)
            self.act = VerifiedGELU(backend=backend)
            self.fc2 = nn.Linear(d_model * mlp_mult, d_model, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x + self.attn(self.norm1(x))
            x = x + self.fc2(self.act(self.fc1(self.norm2(x))))
            return x

    def replace_with_verified(module: nn.Module, backend: str = "auto") -> int:
        """In-place drop-in hardener: swaps `nn.RMSNorm`, `nn.GELU(tanh)`, and `nn.LogSoftmax`
        inside any existing PyTorch model with formally verified Nytro equivalents, preserving
        all learned weights identically! Returns number of hardened layers.
        """
        replaced = 0
        rms_cls = getattr(nn, "RMSNorm", None)
        for name, child in list(module.named_children()):
            if isinstance(child, nn.GELU) and getattr(child, "approximate", "none") == "tanh":
                setattr(module, name, VerifiedGELU(backend=backend))
                replaced += 1
            elif isinstance(child, nn.LogSoftmax) and getattr(child, "dim", -1) in (-1, None):
                setattr(module, name, VerifiedLogSoftmax(dim=-1, backend=backend))
                replaced += 1
            elif rms_cls is not None and isinstance(child, rms_cls) and len(child.normalized_shape) == 1:
                dim = int(child.normalized_shape[0])
                eps = float(child.eps) if child.eps is not None else 1e-5
                v_rn = VerifiedRMSNorm(dim=dim, eps=eps, backend=backend)
                if child.weight is not None:
                    with torch.no_grad():
                        v_rn.weight.copy_(child.weight)
                setattr(module, name, v_rn)
                replaced += 1
            else:
                replaced += replace_with_verified(child, backend=backend)
        return replaced

    return (
        VerifiedRMSNorm,
        VerifiedGELU,
        VerifiedLogSoftmax,
        VerifiedFlashAttention,
        VerifiedTransformerBlock,
        replace_with_verified,
    )


_LAYER_CACHE: Optional[Tuple[Any, ...]] = None


def __getattr__(name: str) -> Any:
    global _LAYER_CACHE
    if name in ("VerifiedCutCrossEntropy", "cut_cross_entropy_loss"):
        import nytro.cce as _cce

        return getattr(_cce, name)
    if name in (
        "VerifiedSwiGLU",
        "VerifiedRoPE",
        "VerifiedGRPOLoss",
        "VerifiedDPOLoss",
        "verified_swiglu",
        "verified_rope",
        "verified_token_logprobs",
        "verified_grpo_loss",
        "verified_dpo_loss",
        "patch_training",
    ):
        import nytro.training as _train

        return getattr(_train, name)
    exports = (
        "VerifiedRMSNorm",
        "VerifiedGELU",
        "VerifiedLogSoftmax",
        "VerifiedFlashAttention",
        "VerifiedTransformerBlock",
        "replace_with_verified",
    )
    if name in exports:
        if _LAYER_CACHE is None:
            _LAYER_CACHE = _make_layers()
        return _LAYER_CACHE[exports.index(name)]
    raise AttributeError(f"module `nytro.torch_nn` has no attribute `{name}`")


__all__ = [
    "VerifiedRMSNorm",
    "VerifiedGELU",
    "VerifiedLogSoftmax",
    "VerifiedFlashAttention",
    "VerifiedTransformerBlock",
    "VerifiedCutCrossEntropy",
    "cut_cross_entropy_loss",
    "VerifiedSwiGLU",
    "VerifiedRoPE",
    "VerifiedGRPOLoss",
    "VerifiedDPOLoss",
    "verified_swiglu",
    "verified_rope",
    "verified_token_logprobs",
    "verified_grpo_loss",
    "verified_dpo_loss",
    "patch_training",
    "replace_with_verified",
    "get_proof_summary",
]
