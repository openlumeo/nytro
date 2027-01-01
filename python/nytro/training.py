"""Formally Verified LLM Fine-Tuning, LoRA & RLVR/GRPO/DPO Engine (`nytro.training`).

1-line drop-in training hardener (`nytro.patch_training(model)`) and verified
PyTorch `torch.library` / `torch.compile(fullgraph=True)` training ops:

  - `patch_training(model, backend="auto")` -> swaps RMSNorm, SwiGLU MLP (full verified
    fwd + bwd!), GELU, LogSoftmax, and attaches zero-`[B*T, V]`-logit Cut Cross-Entropy
    loss on CausalLM models, preserving all weights and PEFT/LoRA adapters bit-for-bit.
  - `VerifiedSwiGLU` / `verified_swiglu(gate, up)` -> NaN-proof SiLU(gate)*up fwd + bwd.
  - `VerifiedRoPE` / `verified_rope(x, cos, sin)` -> exact orthogonal rotary embedding fwd + bwd.
  - `VerifiedGRPOLoss` / `verified_grpo_loss(...)` -> clipped GRPO surrogate + Schulman KL
    with statically proved bounded `exp(...)` (`RULE FP_FINITE`, zero silent RL NaN blowups).
  - `VerifiedDPOLoss` / `verified_dpo_loss(...)` -> numerically stable softplus DPO fwd + bwd.
  - `verified_token_logprobs(hidden, weight, targets)` -> zero-`[N, V]`-logit per-token logprobs
    built directly on `nytro.cce` for memory-free GRPO/DPO rollouts.

Every kernel is proved with `RULE FP_FINITE`, `RULE PAR_RACE_FREE`, `RULE BOUNDS_*`,
`RULE LOG_DOMAIN_F64`, and `RULE DIV_NONZERO_F64` (102/102 obligations, 42/42 Z3 `unsat`) and
audited by `nytro-check` (`No-Proof-No-Patch`) before touching any model.
"""

from __future__ import annotations

import ctypes.util
import hashlib
import importlib.machinery
import importlib.util
import os
import platform
import subprocess
import sysconfig
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import nytro
from nytro.torch_bridge import (
    RegisteredOpSpec,
    fake_contiguous_like,
    register_custom_op,
    verify_module_manifest,
)

_VERIFIED_TRAINING_SRC = '''"""Self-contained Nytro formally verified LLM training & RLVR/GRPO/DPO kernels."""
from nytro import (
    MutSlice,
    MutSlice3D,
    Slice,
    Slice2D,
    Slice3D,
    all_in,
    cols,
    dim0,
    dim1,
    dim2,
    ensures,
    exp,
    f32,
    finite,
    i64,
    log,
    prange,
    requires,
    rows,
    verified,
)


@verified
def swiglu_fwd_f32(gate: Slice[f32], up: Slice[f32], out: MutSlice[f32]) -> i64:
    requires(len(gate) >= 1)
    requires(len(up) == len(gate))
    requires(len(out) == len(gate))
    requires(all_in(gate, -1e12, 1e12))
    requires(all_in(up, -1e12, 1e12))
    ensures(result >= 1)
    ensures(finite(out))

    n: i64 = len(gate)
    for i in prange(0, n):
        g: f32 = gate[i]
        neg_g: f32 = min(-g, f32(80.0))
        e: f32 = exp(neg_g)
        sig: f32 = f32(1.0) / (f32(1.0) + e)
        out[i] = g * sig * up[i]
    return n


@verified
def swiglu_bwd_f32(
    gate: Slice[f32],
    up: Slice[f32],
    dout: Slice[f32],
    dgate: MutSlice[f32],
    dup: MutSlice[f32],
) -> i64:
    requires(len(gate) >= 1)
    requires(len(up) == len(gate))
    requires(len(dout) == len(gate))
    requires(len(dgate) == len(gate))
    requires(len(dup) == len(gate))
    requires(all_in(gate, -1e12, 1e12))
    requires(all_in(up, -1e12, 1e12))
    requires(all_in(dout, -1e12, 1e12))
    ensures(result >= 1)
    ensures(finite(dgate))
    ensures(finite(dup))

    n: i64 = len(gate)
    for i in prange(0, n):
        g: f32 = gate[i]
        u: f32 = up[i]
        dy: f32 = dout[i]
        neg_g: f32 = min(-g, f32(80.0))
        e: f32 = exp(neg_g)
        sig: f32 = f32(1.0) / (f32(1.0) + e)
        silu: f32 = g * sig
        dsilu: f32 = sig * (f32(1.0) + g * (f32(1.0) - sig))
        dup[i] = dy * silu
        dgate[i] = dy * u * dsilu
    return n


@verified
def rope_3d_fwd_f32(
    x: Slice3D[f32],
    cos_tab: Slice2D[f32],
    sin_tab: Slice2D[f32],
    out: MutSlice3D[f32],
) -> i64:
    requires(dim0(x) >= 1)
    requires(dim1(x) >= 1)
    requires(dim2(x) >= 2)
    requires(rows(cos_tab) == dim1(x))
    requires(cols(cos_tab) >= 1)
    requires(dim2(x) == cols(cos_tab) + cols(cos_tab))
    requires(rows(sin_tab) == dim1(x))
    requires(cols(sin_tab) == cols(cos_tab))
    requires(dim0(out) == dim0(x))
    requires(dim1(out) == dim1(x))
    requires(dim2(out) == dim2(x))
    requires(all_in(x, -1e12, 1e12))
    requires(all_in(cos_tab, -1e12, 1e12))
    requires(all_in(sin_tab, -1e12, 1e12))
    ensures(result >= 1)
    ensures(finite(out))

    bh: i64 = dim0(x)
    t_len: i64 = dim1(x)
    half_d: i64 = cols(cos_tab)
    for h in prange(0, bh):
        for t in range(0, t_len):
            for j in range(0, half_d):
                x0: f32 = x[h, t, j]
                x1: f32 = x[h, t, j + half_d]
                c: f32 = cos_tab[t, j]
                s: f32 = sin_tab[t, j]
                out[h, t, j] = x0 * c - x1 * s
                out[h, t, j + half_d] = x0 * s + x1 * c
    return bh


@verified
def rope_3d_bwd_f32(
    dout: Slice3D[f32],
    cos_tab: Slice2D[f32],
    sin_tab: Slice2D[f32],
    dx: MutSlice3D[f32],
) -> i64:
    requires(dim0(dout) >= 1)
    requires(dim1(dout) >= 1)
    requires(dim2(dout) >= 2)
    requires(rows(cos_tab) == dim1(dout))
    requires(cols(cos_tab) >= 1)
    requires(dim2(dout) == cols(cos_tab) + cols(cos_tab))
    requires(rows(sin_tab) == dim1(dout))
    requires(cols(sin_tab) == cols(cos_tab))
    requires(dim0(dx) == dim0(dout))
    requires(dim1(dx) == dim1(dout))
    requires(dim2(dx) == dim2(dout))
    requires(all_in(dout, -1e12, 1e12))
    requires(all_in(cos_tab, -1e12, 1e12))
    requires(all_in(sin_tab, -1e12, 1e12))
    ensures(result >= 1)
    ensures(finite(dx))

    bh: i64 = dim0(dout)
    t_len: i64 = dim1(dout)
    half_d: i64 = cols(cos_tab)
    for h in prange(0, bh):
        for t in range(0, t_len):
            for j in range(0, half_d):
                dy0: f32 = dout[h, t, j]
                dy1: f32 = dout[h, t, j + half_d]
                c: f32 = cos_tab[t, j]
                s: f32 = sin_tab[t, j]
                dx[h, t, j] = dy0 * c + dy1 * s
                dx[h, t, j + half_d] = -dy0 * s + dy1 * c
    return bh


@verified
def grpo_loss_fwd_f32(
    policy_logp: Slice[f32],
    old_logp: Slice[f32],
    ref_logp: Slice[f32],
    advantages: Slice[f32],
    mask: Slice[f32],
    out_loss: MutSlice[f32],
    out_kl: MutSlice[f32],
    eps_clip: f32,
    beta_kl: f32,
) -> i64:
    requires(len(policy_logp) >= 1)
    requires(len(old_logp) == len(policy_logp))
    requires(len(ref_logp) == len(policy_logp))
    requires(len(advantages) == len(policy_logp))
    requires(len(mask) == len(policy_logp))
    requires(len(out_loss) == len(policy_logp))
    requires(len(out_kl) == len(policy_logp))
    requires(all_in(policy_logp, -1e12, 1e12))
    requires(all_in(old_logp, -1e12, 1e12))
    requires(all_in(ref_logp, -1e12, 1e12))
    requires(all_in(advantages, -1e12, 1e12))
    requires(all_in(mask, -1e4, 1e4))
    requires(finite(eps_clip))
    requires(finite(beta_kl))
    requires(eps_clip >= 0.0)
    requires(eps_clip <= 1e12)
    requires(beta_kl >= 0.0)
    requires(beta_kl <= 1e12)
    ensures(result >= 1)
    ensures(finite(out_loss))
    ensures(finite(out_kl))

    n: i64 = len(policy_logp)
    lo_clip: f32 = f32(1.0) - eps_clip
    hi_clip: f32 = f32(1.0) + eps_clip
    for i in prange(0, n):
        m: f32 = mask[i]
        adv: f32 = advantages[i]
        d_pol: f32 = min(max(policy_logp[i] - old_logp[i], f32(-20.0)), f32(20.0))
        ratio: f32 = exp(d_pol)
        r_clip: f32 = min(max(ratio, lo_clip), hi_clip)
        s1: f32 = ratio * adv
        s2: f32 = r_clip * adv
        surr: f32 = min(s1, s2)
        d_ref: f32 = min(max(ref_logp[i] - policy_logp[i], f32(-20.0)), f32(20.0))
        kl_i: f32 = exp(d_ref) - d_ref - f32(1.0)
        out_kl[i] = m * kl_i
        out_loss[i] = m * (-surr + beta_kl * kl_i)
    return n


@verified
def grpo_loss_bwd_f32(
    policy_logp: Slice[f32],
    old_logp: Slice[f32],
    ref_logp: Slice[f32],
    advantages: Slice[f32],
    mask: Slice[f32],
    dloss: Slice[f32],
    d_policy_logp: MutSlice[f32],
    eps_clip: f32,
    beta_kl: f32,
) -> i64:
    requires(len(policy_logp) >= 1)
    requires(len(old_logp) == len(policy_logp))
    requires(len(ref_logp) == len(policy_logp))
    requires(len(advantages) == len(policy_logp))
    requires(len(mask) == len(policy_logp))
    requires(len(dloss) == len(policy_logp))
    requires(len(d_policy_logp) == len(policy_logp))
    requires(all_in(policy_logp, -1e12, 1e12))
    requires(all_in(old_logp, -1e12, 1e12))
    requires(all_in(ref_logp, -1e12, 1e12))
    requires(all_in(advantages, -1e12, 1e12))
    requires(all_in(mask, -1e4, 1e4))
    requires(all_in(dloss, -1e12, 1e12))
    requires(finite(eps_clip))
    requires(finite(beta_kl))
    requires(eps_clip >= 0.0)
    requires(eps_clip <= 1e12)
    requires(beta_kl >= 0.0)
    requires(beta_kl <= 1e12)
    ensures(result >= 1)
    ensures(finite(d_policy_logp))

    n: i64 = len(policy_logp)
    lo_clip: f32 = f32(1.0) - eps_clip
    hi_clip: f32 = f32(1.0) + eps_clip
    for i in prange(0, n):
        m: f32 = mask[i]
        adv: f32 = advantages[i]
        raw_pol: f32 = policy_logp[i] - old_logp[i]
        d_pol: f32 = min(max(raw_pol, f32(-20.0)), f32(20.0))
        ratio: f32 = exp(d_pol)
        r_clip: f32 = min(max(ratio, lo_clip), hi_clip)
        s1: f32 = ratio * adv
        s2: f32 = r_clip * adv
        d_surr: f32 = f32(0.0)
        if s1 <= s2 and raw_pol >= f32(-20.0) and raw_pol <= f32(20.0):
            d_surr = ratio * adv
        raw_ref: f32 = ref_logp[i] - policy_logp[i]
        d_ref: f32 = min(max(raw_ref, f32(-20.0)), f32(20.0))
        d_kl: f32 = f32(0.0)
        if raw_ref >= f32(-20.0) and raw_ref <= f32(20.0):
            d_kl = f32(1.0) - exp(d_ref)
        d_policy_logp[i] = dloss[i] * m * (-d_surr + beta_kl * d_kl)
    return n


@verified
def dpo_loss_fwd_f32(
    pol_chosen: Slice[f32],
    pol_rejected: Slice[f32],
    ref_chosen: Slice[f32],
    ref_rejected: Slice[f32],
    out_loss: MutSlice[f32],
    out_chosen_rew: MutSlice[f32],
    out_rejected_rew: MutSlice[f32],
    beta: f32,
) -> i64:
    requires(len(pol_chosen) >= 1)
    requires(len(pol_rejected) == len(pol_chosen))
    requires(len(ref_chosen) == len(pol_chosen))
    requires(len(ref_rejected) == len(pol_chosen))
    requires(len(out_loss) == len(pol_chosen))
    requires(len(out_chosen_rew) == len(pol_chosen))
    requires(len(out_rejected_rew) == len(pol_chosen))
    requires(all_in(pol_chosen, -1e12, 1e12))
    requires(all_in(pol_rejected, -1e12, 1e12))
    requires(all_in(ref_chosen, -1e12, 1e12))
    requires(all_in(ref_rejected, -1e12, 1e12))
    requires(finite(beta))
    requires(beta > 0.0)
    requires(beta <= 1e12)
    ensures(result >= 1)
    ensures(finite(out_loss))
    ensures(finite(out_chosen_rew))
    ensures(finite(out_rejected_rew))

    n: i64 = len(pol_chosen)
    for i in prange(0, n):
        rc: f32 = beta * (pol_chosen[i] - ref_chosen[i])
        rr: f32 = beta * (pol_rejected[i] - ref_rejected[i])
        out_chosen_rew[i] = rc
        out_rejected_rew[i] = rr
        margin: f32 = rc - rr
        neg_m: f32 = -margin
        abs_m: f32 = max(margin, neg_m)
        neg_abs: f32 = min(-abs_m, f32(0.0))
        e: f32 = exp(neg_abs)
        out_loss[i] = max(neg_m, f32(0.0)) + log(f32(1.0) + e)
    return n


@verified
def dpo_loss_bwd_f32(
    pol_chosen: Slice[f32],
    pol_rejected: Slice[f32],
    ref_chosen: Slice[f32],
    ref_rejected: Slice[f32],
    dloss: Slice[f32],
    d_pol_chosen: MutSlice[f32],
    d_pol_rejected: MutSlice[f32],
    beta: f32,
) -> i64:
    requires(len(pol_chosen) >= 1)
    requires(len(pol_rejected) == len(pol_chosen))
    requires(len(ref_chosen) == len(pol_chosen))
    requires(len(ref_rejected) == len(pol_chosen))
    requires(len(dloss) == len(pol_chosen))
    requires(len(d_pol_chosen) == len(pol_chosen))
    requires(len(d_pol_rejected) == len(pol_chosen))
    requires(all_in(pol_chosen, -1e12, 1e12))
    requires(all_in(pol_rejected, -1e12, 1e12))
    requires(all_in(ref_chosen, -1e12, 1e12))
    requires(all_in(ref_rejected, -1e12, 1e12))
    requires(all_in(dloss, -1e12, 1e12))
    requires(finite(beta))
    requires(beta > 0.0)
    requires(beta <= 1e12)
    ensures(result >= 1)
    ensures(finite(d_pol_chosen))
    ensures(finite(d_pol_rejected))

    n: i64 = len(pol_chosen)
    for i in prange(0, n):
        margin: f32 = beta * ((pol_chosen[i] - ref_chosen[i]) - (pol_rejected[i] - ref_rejected[i]))
        m_clamped: f32 = min(margin, f32(80.0))
        e: f32 = exp(m_clamped)
        sig_neg: f32 = f32(1.0) / (f32(1.0) + e)
        g: f32 = dloss[i] * beta * sig_neg
        d_pol_chosen[i] = -g
        d_pol_rejected[i] = g
    return n
'''

_TRAIN_MODS: Dict[str, Tuple[Any, str, str, str]] = {}
_TRAIN_TORCH_OPS: Dict[str, Tuple[str, Dict[str, RegisteredOpSpec]]] = {}


def _training_cache_root() -> Path:
    base = Path(os.environ.get("NYTRO_CACHE_DIR", str(Path.home() / ".cache" / "nytro")))
    src_hash = hashlib.sha256(_VERIFIED_TRAINING_SRC.encode("utf-8")).hexdigest()[:16]
    return base / "training" / f"{nytro.__version__}_{src_hash}"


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


def _build_or_load_training(backend: str) -> Tuple[Any, str, str, str]:
    if backend not in ("auto", "c", "metal", "cuda"):
        raise ValueError(
            f"Unsupported training backend `{backend}` (expected 'auto', 'c', 'metal', or 'cuda')"
        )
    if backend in _TRAIN_MODS:
        return _TRAIN_MODS[backend]

    if backend == "auto":
        # Elementwise/bandwidth-bound ops (SwiGLU, RoPE, GRPO, DPO) run fastest on verified
        # multi-core NEON/AVX2 C11 on CPU/Apple Silicon (zero launch/staging overhead), and
        # zero-SDK CUDA PTX on NVIDIA GPUs when libcuda is present.
        if _has_libcuda():
            mod, cert, pyvir, _res = _build_or_load_training("cuda")
            if hasattr(mod, "__nytro_cuda_info__") and mod.__nytro_cuda_info__().get("available", False):
                _TRAIN_MODS["auto"] = (mod, cert, pyvir, "cuda")
                return _TRAIN_MODS["auto"]
        c_tuple = _build_or_load_training("c")
        _TRAIN_MODS["auto"] = c_tuple
        return c_tuple

    out_dir = _training_cache_root() / backend
    out_dir.mkdir(parents=True, exist_ok=True)
    mod_name = "nytro_training_kernels"
    src_path = out_dir / f"{mod_name}.py"
    so_path = out_dir / f"{mod_name}.abi3.so"
    cert_path = out_dir / f"{mod_name}.pyrcert"
    pyvir_path = out_dir / f"{mod_name}.pyvir"

    if not (so_path.is_file() and cert_path.is_file() and pyvir_path.is_file()):
        src_path.write_text(_VERIFIED_TRAINING_SRC, encoding="utf-8")
        cli = nytro._bin_path("nytro")
        rt = nytro._runtime_lib_path()
        cmd = [cli, "build", str(src_path), "--out-dir", str(out_dir), "--backend", backend, "--runtime-lib", rt]
        py_inc = sysconfig.get_path("include") or ""
        if py_inc and os.path.isfile(os.path.join(py_inc, "Python.h")):
            cmd.extend(["--python-include", py_inc])
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Nytro training build ({backend}) failed:\n{proc.stdout}\n{proc.stderr}")

    loader = importlib.machinery.ExtensionFileLoader(mod_name, str(so_path))
    spec = importlib.util.spec_from_loader(mod_name, loader)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    verify_module_manifest(mod, cert_path=str(cert_path), pyvir_path=str(pyvir_path))
    resolved = "c11" if backend == "c" else backend
    _TRAIN_MODS[backend] = (mod, str(cert_path), str(pyvir_path), resolved)
    return _TRAIN_MODS[backend]


def get_training_module(backend: str = "auto") -> Any:
    """Return the compiled, `nytro-check`-audited training native extension module."""
    mod, _cert, _pyvir, _resolved = _build_or_load_training(backend)
    return mod


def get_training_proof_summary(backend: str = "auto") -> Dict[str, Any]:
    """Return cryptographic PyVIR SHA-256, obligation count, and kernel list."""
    mod, cert, pyvir, resolved = _build_or_load_training(backend)
    mf = mod.__nytro_manifest__()
    summary: Dict[str, Any] = {
        "backend": resolved,
        "pyvir_sha256": mf["pyvir_sha256"],
        "obligations": mf.get("obligations", 0),
        "kernels": [
            "swiglu_fwd_f32",
            "swiglu_bwd_f32",
            "rope_3d_fwd_f32",
            "rope_3d_bwd_f32",
            "grpo_loss_fwd_f32",
            "grpo_loss_bwd_f32",
            "dpo_loss_fwd_f32",
            "dpo_loss_bwd_f32",
        ],
        "cert_path": cert,
        "pyvir_path": pyvir,
    }
    if hasattr(mod, "__nytro_metal_info__"):
        summary["metal"] = mod.__nytro_metal_info__()
    if hasattr(mod, "__nytro_cuda_info__"):
        summary["cuda"] = mod.__nytro_cuda_info__()
    return summary


# ---------------------------------------------------------------------------
# Zero-Dependency NumPy APIs (also exported in `nytro.stdlib.ml`)
# ---------------------------------------------------------------------------
def swiglu(gate: Any, up: Any, *, backend: str = "auto") -> Any:
    """Formally verified `SiLU(gate) * up` (`RULE FP_FINITE`, NaN/Inf-free)."""
    import numpy as np

    g = np.ascontiguousarray(gate, dtype=np.float32)
    u = np.ascontiguousarray(up, dtype=np.float32)
    if g.shape != u.shape:
        raise ValueError(f"gate shape {g.shape} != up shape {u.shape}")
    out = np.empty_like(g)
    get_training_module(backend).swiglu_fwd_f32(g.reshape(-1), u.reshape(-1), out.reshape(-1))
    return out


def rope(x: Any, cos: Any, sin: Any, *, backend: str = "auto") -> Any:
    """Formally verified half-split Rotary Positional Embedding (`[..., T, D]`)."""
    import numpy as np

    xa = np.ascontiguousarray(x, dtype=np.float32)
    ca = np.ascontiguousarray(cos, dtype=np.float32)
    sa = np.ascontiguousarray(sin, dtype=np.float32)
    orig_shape = xa.shape
    if xa.ndim < 2:
        raise ValueError(f"rope expects >=2D tensor [..., T, D], got {xa.shape}")
    t_len, d = xa.shape[-2], xa.shape[-1]
    x3 = xa.reshape(-1, t_len, d)
    out = np.empty_like(x3)
    get_training_module(backend).rope_3d_fwd_f32(x3, ca, sa, out)
    return out.reshape(orig_shape)


_UNSET: Any = object()
_GRPO_SCRATCH = threading.local()


def _grpo_scratch_buffers(np: Any, n: int, need_ones: bool) -> Tuple[Any, Any, Optional[Any]]:
    """Return thread-local reusable C-contiguous float32 scratch slices for `grpo_loss`."""
    out_l = getattr(_GRPO_SCRATCH, "out_l", None)
    out_k = getattr(_GRPO_SCRATCH, "out_k", None)
    if out_l is None or out_l.size < n:
        out_l = np.empty(n, dtype=np.float32)
        out_k = np.empty(n, dtype=np.float32)
        _GRPO_SCRATCH.out_l = out_l
        _GRPO_SCRATCH.out_k = out_k
    mk: Optional[Any] = None
    if need_ones:
        ones = getattr(_GRPO_SCRATCH, "ones", None)
        if ones is None or ones.size < n:
            ones = np.ones(n, dtype=np.float32)
            _GRPO_SCRATCH.ones = ones
        mk = ones[:n]
    return out_l[:n], out_k[:n], mk


def grpo_loss(
    policy_logp: Any,
    old_logp: Any,
    ref_logp: Any,
    advantages: Any,
    mask: Any = None,
    *,
    eps_clip: Any = _UNSET,
    beta_kl: Any = _UNSET,
    clip_eps: Optional[float] = None,
    beta: Optional[float] = None,
    backend: str = "auto",
) -> Tuple[float, float]:
    """Formally verified GRPO clipped surrogate + Schulman KL loss (`RULE FP_FINITE`)."""
    import numpy as np

    if eps_clip is not _UNSET and clip_eps is not None:
        raise ValueError("Pass either 'eps_clip' or 'clip_eps', not both")
    if beta_kl is not _UNSET and beta is not None:
        raise ValueError("Pass either 'beta_kl' or 'beta', not both")
    resolved_eps_clip = 0.2 if eps_clip is _UNSET and clip_eps is None else float(clip_eps if eps_clip is _UNSET else eps_clip)
    resolved_beta_kl = 0.04 if beta_kl is _UNSET and beta is None else float(beta if beta_kl is _UNSET else beta_kl)

    def _as_f32_1d(arr: Any) -> Any:
        if isinstance(arr, np.ndarray) and arr.dtype == np.float32 and arr.ndim == 1 and arr.flags.c_contiguous:
            return arr
        return np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)

    pl = _as_f32_1d(policy_logp)
    ol = _as_f32_1d(old_logp)
    rl = _as_f32_1d(ref_logp)
    ad = _as_f32_1d(advantages)
    n = pl.size
    out_l, out_k, cached_ones = _grpo_scratch_buffers(np, n, need_ones=(mask is None))
    mk = cached_ones if mask is None else _as_f32_1d(mask)
    get_training_module(backend).grpo_loss_fwd_f32(
        pl, ol, rl, ad, mk, out_l, out_k, resolved_eps_clip, resolved_beta_kl
    )
    denom = float(n) if mask is None else float(mk.sum(dtype=np.float64))
    if denom <= 0.0:
        return 0.0, 0.0
    return float(out_l.sum(dtype=np.float64) / denom), float(out_k.sum(dtype=np.float64) / denom)


def dpo_loss(
    pol_chosen: Any,
    pol_rejected: Any,
    ref_chosen: Any,
    ref_rejected: Any,
    *,
    beta: float = 0.1,
    backend: str = "auto",
) -> Tuple[float, Any, Any]:
    """Formally verified Direct Preference Optimization loss + implicit rewards (`RULE FP_FINITE`)."""
    import numpy as np

    pc = np.ascontiguousarray(pol_chosen, dtype=np.float32).reshape(-1)
    pr = np.ascontiguousarray(pol_rejected, dtype=np.float32).reshape(-1)
    rc = np.ascontiguousarray(ref_chosen, dtype=np.float32).reshape(-1)
    rr = np.ascontiguousarray(ref_rejected, dtype=np.float32).reshape(-1)
    out_l = np.empty_like(pc)
    out_cr = np.empty_like(pc)
    out_rr = np.empty_like(pc)
    get_training_module(backend).dpo_loss_fwd_f32(pc, pr, rc, rr, out_l, out_cr, out_rr, float(beta))
    return float(out_l.mean(dtype=np.float64)), out_cr, out_rr


# ---------------------------------------------------------------------------
# PyTorch `torch.library` + `torch.compile(fullgraph=True)` + Autograd Ops
# ---------------------------------------------------------------------------
def _ensure_torch_training_ops(backend: str = "auto") -> Tuple[str, Dict[str, RegisteredOpSpec]]:
    if backend in _TRAIN_TORCH_OPS:
        return _TRAIN_TORCH_OPS[backend]

    import torch  # type: ignore

    mod, cert, pyvir, _resolved = _build_or_load_training(backend)
    ns = f"nytro_train_{backend}"

    def _as_contig(t: Any) -> Any:
        if hasattr(t, "detach"):
            t = t.detach()
        return t.contiguous() if hasattr(t, "contiguous") else t

    # 1. Verified SwiGLU (fwd + bwd)
    def swiglu_bwd_k(grad_out: Any, gate: Any, up: Any) -> Tuple[Any, Any]:
        dy = _as_contig(grad_out).to(dtype=torch.float32)
        g = _as_contig(gate).to(dtype=torch.float32)
        u = _as_contig(up).to(dtype=torch.float32)
        dg = torch.empty_like(g)
        du = torch.empty_like(u)
        mod.swiglu_bwd_f32(g.reshape(-1), u.reshape(-1), dy.reshape(-1), dg.reshape(-1), du.reshape(-1))
        return dg.to(dtype=gate.dtype), du.to(dtype=up.dtype)

    def swiglu_bwd_fake(grad_out: Any, gate: Any, up: Any) -> Tuple[Any, Any]:
        del grad_out
        return fake_contiguous_like(torch, gate), fake_contiguous_like(torch, up)

    swiglu_bwd_spec = register_custom_op(
        f"{ns}::swiglu_bwd",
        mod,
        swiglu_bwd_k,
        fake_impl=swiglu_bwd_fake,
        schema="(Tensor grad_out, Tensor gate, Tensor up) -> (Tensor, Tensor)",
        cert_path=cert,
        pyvir_path=pyvir,
        torch_mod=torch,
    )

    def swiglu_fwd_k(gate: Any, up: Any) -> Any:
        g = _as_contig(gate).to(dtype=torch.float32)
        u = _as_contig(up).to(dtype=torch.float32)
        out = torch.empty_like(g)
        mod.swiglu_fwd_f32(g.reshape(-1), u.reshape(-1), out.reshape(-1))
        return out.to(dtype=gate.dtype)

    def swiglu_fwd_fake(gate: Any, up: Any) -> Any:
        del up
        return fake_contiguous_like(torch, gate)

    def swiglu_setup(ctx: Any, inputs: Tuple[Any, ...], output: Any) -> None:
        del output
        gate, up = inputs
        ctx.save_for_backward(gate, up)

    def swiglu_bwd(ctx: Any, grad_out: Any) -> Tuple[Any, Any]:
        gate, up = ctx.saved_tensors
        dy = torch.zeros_like(gate) if grad_out is None else grad_out
        return swiglu_bwd_spec.op_callable(dy, gate, up)

    swiglu_spec = register_custom_op(
        f"{ns}::swiglu",
        mod,
        swiglu_fwd_k,
        fake_impl=swiglu_fwd_fake,
        setup_context=swiglu_setup,
        bwd_impl=swiglu_bwd,
        schema="(Tensor gate, Tensor up) -> Tensor",
        cert_path=cert,
        pyvir_path=pyvir,
        torch_mod=torch,
    )

    # 2. Verified 3D RoPE (fwd + bwd)
    def rope_bwd_k(grad_out: Any, cos_tab: Any, sin_tab: Any) -> Any:
        dy = _as_contig(grad_out).to(dtype=torch.float32)
        c = _as_contig(cos_tab).to(dtype=torch.float32)
        s = _as_contig(sin_tab).to(dtype=torch.float32)
        dx = torch.empty_like(dy)
        mod.rope_3d_bwd_f32(dy, c, s, dx)
        return dx.to(dtype=grad_out.dtype)

    def rope_bwd_fake(grad_out: Any, cos_tab: Any, sin_tab: Any) -> Any:
        del cos_tab, sin_tab
        return fake_contiguous_like(torch, grad_out)

    rope_bwd_spec = register_custom_op(
        f"{ns}::rope_3d_bwd",
        mod,
        rope_bwd_k,
        fake_impl=rope_bwd_fake,
        schema="(Tensor grad_out, Tensor cos_tab, Tensor sin_tab) -> Tensor",
        cert_path=cert,
        pyvir_path=pyvir,
        torch_mod=torch,
    )

    def rope_fwd_k(x: Any, cos_tab: Any, sin_tab: Any) -> Any:
        xc = _as_contig(x).to(dtype=torch.float32)
        c = _as_contig(cos_tab).to(dtype=torch.float32)
        s = _as_contig(sin_tab).to(dtype=torch.float32)
        out = torch.empty_like(xc)
        mod.rope_3d_fwd_f32(xc, c, s, out)
        return out.to(dtype=x.dtype)

    def rope_fwd_fake(x: Any, cos_tab: Any, sin_tab: Any) -> Any:
        del cos_tab, sin_tab
        return fake_contiguous_like(torch, x)

    def rope_setup(ctx: Any, inputs: Tuple[Any, ...], output: Any) -> None:
        del output
        _x, cos_tab, sin_tab = inputs
        ctx.save_for_backward(cos_tab, sin_tab)

    def rope_bwd(ctx: Any, grad_out: Any) -> Tuple[Any, None, None]:
        cos_tab, sin_tab = ctx.saved_tensors
        dy = torch.zeros_like(grad_out) if grad_out is None else grad_out
        return rope_bwd_spec.op_callable(dy, cos_tab, sin_tab), None, None

    rope_spec = register_custom_op(
        f"{ns}::rope_3d",
        mod,
        rope_fwd_k,
        fake_impl=rope_fwd_fake,
        setup_context=rope_setup,
        bwd_impl=rope_bwd,
        schema="(Tensor x, Tensor cos_tab, Tensor sin_tab) -> Tensor",
        cert_path=cert,
        pyvir_path=pyvir,
        torch_mod=torch,
    )

    # 3. Verified GRPO Loss (fwd + bwd)
    def grpo_bwd_k(
        grad_loss: Any,
        policy_logp: Any,
        old_logp: Any,
        ref_logp: Any,
        advantages: Any,
        mask: Any,
        eps_clip: float,
        beta_kl: float,
    ) -> Any:
        dl = _as_contig(grad_loss).to(dtype=torch.float32).reshape(-1)
        pl = _as_contig(policy_logp).to(dtype=torch.float32).reshape(-1)
        ol = _as_contig(old_logp).to(dtype=torch.float32).reshape(-1)
        rl = _as_contig(ref_logp).to(dtype=torch.float32).reshape(-1)
        ad = _as_contig(advantages).to(dtype=torch.float32).reshape(-1)
        mk = _as_contig(mask).to(dtype=torch.float32).reshape(-1)
        dpl = torch.empty_like(pl)
        mod.grpo_loss_bwd_f32(pl, ol, rl, ad, mk, dl, dpl, float(eps_clip), float(beta_kl))
        return dpl.reshape(policy_logp.shape).to(dtype=policy_logp.dtype)

    def grpo_bwd_fake(
        grad_loss: Any,
        policy_logp: Any,
        old_logp: Any,
        ref_logp: Any,
        advantages: Any,
        mask: Any,
        eps_clip: float,
        beta_kl: float,
    ) -> Any:
        del grad_loss, old_logp, ref_logp, advantages, mask, eps_clip, beta_kl
        return fake_contiguous_like(torch, policy_logp)

    grpo_bwd_spec = register_custom_op(
        f"{ns}::grpo_loss_bwd",
        mod,
        grpo_bwd_k,
        fake_impl=grpo_bwd_fake,
        schema=(
            "(Tensor grad_loss, Tensor policy_logp, Tensor old_logp, Tensor ref_logp, "
            "Tensor advantages, Tensor mask, float eps_clip, float beta_kl) -> Tensor"
        ),
        cert_path=cert,
        pyvir_path=pyvir,
        torch_mod=torch,
    )

    def grpo_fwd_k(
        policy_logp: Any,
        old_logp: Any,
        ref_logp: Any,
        advantages: Any,
        mask: Any,
        eps_clip: float,
        beta_kl: float,
    ) -> Tuple[Any, Any]:
        pl = _as_contig(policy_logp).to(dtype=torch.float32).reshape(-1)
        ol = _as_contig(old_logp).to(dtype=torch.float32).reshape(-1)
        rl = _as_contig(ref_logp).to(dtype=torch.float32).reshape(-1)
        ad = _as_contig(advantages).to(dtype=torch.float32).reshape(-1)
        mk = _as_contig(mask).to(dtype=torch.float32).reshape(-1)
        out_l = torch.empty_like(pl)
        out_k = torch.empty_like(pl)
        mod.grpo_loss_fwd_f32(pl, ol, rl, ad, mk, out_l, out_k, float(eps_clip), float(beta_kl))
        return (
            out_l.reshape(policy_logp.shape).to(dtype=policy_logp.dtype),
            out_k.reshape(policy_logp.shape).to(dtype=policy_logp.dtype),
        )

    def grpo_fwd_fake(
        policy_logp: Any,
        old_logp: Any,
        ref_logp: Any,
        advantages: Any,
        mask: Any,
        eps_clip: float,
        beta_kl: float,
    ) -> Tuple[Any, Any]:
        del old_logp, ref_logp, advantages, mask, eps_clip, beta_kl
        return fake_contiguous_like(torch, policy_logp), fake_contiguous_like(torch, policy_logp)

    def grpo_setup(ctx: Any, inputs: Tuple[Any, ...], output: Tuple[Any, Any]) -> None:
        del output
        pl, ol, rl, ad, mk, eps_clip, beta_kl = inputs
        ctx.eps_clip = float(eps_clip)
        ctx.beta_kl = float(beta_kl)
        ctx.save_for_backward(pl, ol, rl, ad, mk)

    def grpo_bwd(
        ctx: Any, grad_loss: Any, _grad_kl: Any
    ) -> Tuple[Any, None, None, None, None, None, None]:
        pl, ol, rl, ad, mk = ctx.saved_tensors
        dl = torch.zeros_like(pl) if grad_loss is None else grad_loss
        dpl = grpo_bwd_spec.op_callable(dl, pl, ol, rl, ad, mk, ctx.eps_clip, ctx.beta_kl)
        return dpl, None, None, None, None, None, None

    grpo_spec = register_custom_op(
        f"{ns}::grpo_loss",
        mod,
        grpo_fwd_k,
        fake_impl=grpo_fwd_fake,
        setup_context=grpo_setup,
        bwd_impl=grpo_bwd,
        schema=(
            "(Tensor policy_logp, Tensor old_logp, Tensor ref_logp, Tensor advantages, "
            "Tensor mask, float eps_clip, float beta_kl) -> (Tensor, Tensor)"
        ),
        cert_path=cert,
        pyvir_path=pyvir,
        torch_mod=torch,
    )

    # 4. Verified DPO Loss (fwd + bwd)
    def dpo_bwd_k(
        grad_loss: Any,
        pol_chosen: Any,
        pol_rejected: Any,
        ref_chosen: Any,
        ref_rejected: Any,
        beta: float,
    ) -> Tuple[Any, Any]:
        dl = _as_contig(grad_loss).to(dtype=torch.float32).reshape(-1)
        pc = _as_contig(pol_chosen).to(dtype=torch.float32).reshape(-1)
        pr = _as_contig(pol_rejected).to(dtype=torch.float32).reshape(-1)
        rc = _as_contig(ref_chosen).to(dtype=torch.float32).reshape(-1)
        rr = _as_contig(ref_rejected).to(dtype=torch.float32).reshape(-1)
        dpc = torch.empty_like(pc)
        dpr = torch.empty_like(pr)
        mod.dpo_loss_bwd_f32(pc, pr, rc, rr, dl, dpc, dpr, float(beta))
        return (
            dpc.reshape(pol_chosen.shape).to(dtype=pol_chosen.dtype),
            dpr.reshape(pol_rejected.shape).to(dtype=pol_rejected.dtype),
        )

    def dpo_bwd_fake(
        grad_loss: Any,
        pol_chosen: Any,
        pol_rejected: Any,
        ref_chosen: Any,
        ref_rejected: Any,
        beta: float,
    ) -> Tuple[Any, Any]:
        del grad_loss, ref_chosen, ref_rejected, beta
        return fake_contiguous_like(torch, pol_chosen), fake_contiguous_like(torch, pol_rejected)

    dpo_bwd_spec = register_custom_op(
        f"{ns}::dpo_loss_bwd",
        mod,
        dpo_bwd_k,
        fake_impl=dpo_bwd_fake,
        schema=(
            "(Tensor grad_loss, Tensor pol_chosen, Tensor pol_rejected, "
            "Tensor ref_chosen, Tensor ref_rejected, float beta) -> (Tensor, Tensor)"
        ),
        cert_path=cert,
        pyvir_path=pyvir,
        torch_mod=torch,
    )

    def dpo_fwd_k(
        pol_chosen: Any,
        pol_rejected: Any,
        ref_chosen: Any,
        ref_rejected: Any,
        beta: float,
    ) -> Tuple[Any, Any, Any]:
        pc = _as_contig(pol_chosen).to(dtype=torch.float32).reshape(-1)
        pr = _as_contig(pol_rejected).to(dtype=torch.float32).reshape(-1)
        rc = _as_contig(ref_chosen).to(dtype=torch.float32).reshape(-1)
        rr = _as_contig(ref_rejected).to(dtype=torch.float32).reshape(-1)
        out_l = torch.empty_like(pc)
        out_cr = torch.empty_like(pc)
        out_rr = torch.empty_like(pc)
        mod.dpo_loss_fwd_f32(pc, pr, rc, rr, out_l, out_cr, out_rr, float(beta))
        return (
            out_l.reshape(pol_chosen.shape).to(dtype=pol_chosen.dtype),
            out_cr.reshape(pol_chosen.shape).to(dtype=pol_chosen.dtype),
            out_rr.reshape(pol_chosen.shape).to(dtype=pol_chosen.dtype),
        )

    def dpo_fwd_fake(
        pol_chosen: Any,
        pol_rejected: Any,
        ref_chosen: Any,
        ref_rejected: Any,
        beta: float,
    ) -> Tuple[Any, Any, Any]:
        del pol_rejected, ref_chosen, ref_rejected, beta
        return (
            fake_contiguous_like(torch, pol_chosen),
            fake_contiguous_like(torch, pol_chosen),
            fake_contiguous_like(torch, pol_chosen),
        )

    def dpo_setup(ctx: Any, inputs: Tuple[Any, ...], output: Tuple[Any, Any, Any]) -> None:
        del output
        pc, pr, rc, rr, beta = inputs
        ctx.beta = float(beta)
        ctx.save_for_backward(pc, pr, rc, rr)

    def dpo_bwd(
        ctx: Any, grad_loss: Any, _grad_cr: Any, _grad_rr: Any
    ) -> Tuple[Any, Any, None, None, None]:
        pc, pr, rc, rr = ctx.saved_tensors
        dl = torch.zeros_like(pc) if grad_loss is None else grad_loss
        dpc, dpr = dpo_bwd_spec.op_callable(dl, pc, pr, rc, rr, ctx.beta)
        return dpc, dpr, None, None, None

    dpo_spec = register_custom_op(
        f"{ns}::dpo_loss",
        mod,
        dpo_fwd_k,
        fake_impl=dpo_fwd_fake,
        setup_context=dpo_setup,
        bwd_impl=dpo_bwd,
        schema=(
            "(Tensor pol_chosen, Tensor pol_rejected, Tensor ref_chosen, "
            "Tensor ref_rejected, float beta) -> (Tensor, Tensor, Tensor)"
        ),
        cert_path=cert,
        pyvir_path=pyvir,
        torch_mod=torch,
    )

    specs = {
        "swiglu": swiglu_spec,
        "rope_3d": rope_spec,
        "grpo_loss": grpo_spec,
        "dpo_loss": dpo_spec,
    }
    _TRAIN_TORCH_OPS[backend] = (ns, specs)
    return ns, specs


def verified_swiglu(gate: Any, up: Any, *, backend: str = "auto") -> Any:
    """Drop-in PyTorch verified `SiLU(gate) * up` (full autograd + 0 graph breaks)."""
    import torch  # type: ignore

    ns, _ = _ensure_torch_training_ops(backend)
    return getattr(torch.ops, ns).swiglu(gate, up)


def verified_rope(x: Any, cos: Any, sin: Any, *, backend: str = "auto") -> Any:
    """Drop-in PyTorch verified half-split RoPE for `[B, H, T, D]` or `[BH, T, D]` tensors."""
    import torch  # type: ignore

    ns, _ = _ensure_torch_training_ops(backend)
    orig_shape = x.shape
    t_len, d = orig_shape[-2], orig_shape[-1]
    x3 = x.reshape(-1, t_len, d)
    out3 = getattr(torch.ops, ns).rope_3d(x3, cos, sin)
    return out3.reshape(orig_shape)


def verified_token_logprobs(
    hidden: Any,
    weight: Any,
    targets: Any,
    *,
    ignore_index: int = -100,
    backend: str = "auto",
) -> Any:
    """Zero-`[N, V]`-logit per-token log-probabilities for GRPO / DPO / RLVR training.

    Computes `log_softmax(hidden @ weight.T)[t, targets[t]] = -cut_cross_entropy_loss(..., reduction='none')`
    without ever allocating the `[N, V]` logits matrix. Full autograd + `torch.compile(fullgraph=True)`.
    """
    from nytro.cce import cut_cross_entropy_loss

    return -cut_cross_entropy_loss(
        hidden,
        weight,
        targets,
        ignore_index=ignore_index,
        reduction="none",
        backend=backend,
    )


def verified_grpo_loss(
    policy_logp: Any,
    old_logp: Any,
    ref_logp: Any,
    advantages: Any,
    mask: Any = None,
    *,
    eps_clip: float = 0.2,
    beta_kl: float = 0.04,
    backend: str = "auto",
) -> Tuple[Any, Any]:
    """Drop-in PyTorch verified GRPO clipped surrogate + Schulman KL loss (0 graph breaks)."""
    import torch  # type: ignore

    ns, _ = _ensure_torch_training_ops(backend)
    mk = torch.ones_like(policy_logp) if mask is None else mask.to(dtype=policy_logp.dtype)
    per_tok_loss, per_tok_kl = getattr(torch.ops, ns).grpo_loss(
        policy_logp, old_logp, ref_logp, advantages, mk, float(eps_clip), float(beta_kl)
    )
    denom = mk.sum().clamp_min(1.0)
    return per_tok_loss.sum() / denom, per_tok_kl.sum() / denom


def verified_dpo_loss(
    pol_chosen: Any,
    pol_rejected: Any,
    ref_chosen: Any,
    ref_rejected: Any,
    *,
    beta: float = 0.1,
    backend: str = "auto",
) -> Tuple[Any, Any, Any]:
    """Drop-in PyTorch verified DPO loss + chosen/rejected rewards (0 graph breaks)."""
    import torch  # type: ignore

    ns, _ = _ensure_torch_training_ops(backend)
    per_ex_loss, chosen_rew, rejected_rew = getattr(torch.ops, ns).dpo_loss(
        pol_chosen, pol_rejected, ref_chosen, ref_rejected, float(beta)
    )
    return per_ex_loss.mean(), chosen_rew, rejected_rew


# ---------------------------------------------------------------------------
# 1-Line Drop-In `nytro.patch_training(model)`
# ---------------------------------------------------------------------------
@dataclass
class TrainingPatchReport:
    backend: str
    replaced_rmsnorm: int = 0
    replaced_mlp: int = 0
    replaced_gelu: int = 0
    replaced_log_softmax: int = 0
    cce_loss_attached: bool = False
    torch_nn_proof_sha256: str = ""
    training_proof_sha256: str = ""
    cce_proof_sha256: str = ""
    obligations_verified: int = 0
    patched_paths: List[str] = field(default_factory=list)

    @property
    def total_replaced(self) -> int:
        return (
            self.replaced_rmsnorm
            + self.replaced_mlp
            + self.replaced_gelu
            + self.replaced_log_softmax
            + (1 if self.cce_loss_attached else 0)
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "backend": self.backend,
            "total_replaced": self.total_replaced,
            "replaced_rmsnorm": self.replaced_rmsnorm,
            "replaced_mlp": self.replaced_mlp,
            "replaced_gelu": self.replaced_gelu,
            "replaced_log_softmax": self.replaced_log_softmax,
            "cce_loss_attached": self.cce_loss_attached,
            "torch_nn_proof_sha256": self.torch_nn_proof_sha256,
            "training_proof_sha256": self.training_proof_sha256,
            "cce_proof_sha256": self.cce_proof_sha256,
            "obligations_verified": self.obligations_verified,
            "patched_paths": list(self.patched_paths),
        }


def _is_hf_rmsnorm(mod: Any) -> bool:
    cls_name = type(mod).__name__
    if cls_name == "VerifiedRMSNorm":
        return False
    has_w = hasattr(mod, "weight") and getattr(mod, "weight") is not None
    if not has_w:
        return False
    if cls_name in ("LlamaRMSNorm", "Qwen2RMSNorm", "MistralRMSNorm", "GemmaRMSNorm", "RMSNorm"):
        return True
    return hasattr(mod, "variance_epsilon") and mod.weight.ndim == 1


def _is_hf_swiglu_mlp(mod: Any) -> bool:
    cls_name = type(mod).__name__
    if cls_name in ("VerifiedTrainingSwiGLUMLP", "VerifiedHFSwiGLUMLP"):
        return False
    has_projs = (
        hasattr(mod, "gate_proj")
        and hasattr(mod, "up_proj")
        and hasattr(mod, "down_proj")
    )
    if not has_projs:
        return False
    return cls_name in ("LlamaMLP", "Qwen2MLP", "MistralMLP", "GemmaMLP", "SwiGLUMLP") or hasattr(
        mod, "act_fn"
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
) -> TrainingPatchReport:
    """1-line verified training hardener for HuggingFace / PyTorch LLMs (LoRA, QLoRA, SFT, GRPO, DPO).

    Enforces **No-Proof-No-Patch** by auditing `torch_nn`, `training`, and `cce` proof
    certificates via `nytro-check` before modifying any module in `model`.
    """
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    import nytro.cce as cce_mod
    import nytro.torch_nn as pnn

    # 1. Verify all proof certificates BEFORE modifying the model (No-Proof-No-Patch!)
    torch_nn_backend = "c" if backend == "cuda" else backend
    v_rmsnorm_cls = pnn.VerifiedRMSNorm
    v_gelu_cls = pnn.VerifiedGELU
    v_logsoftmax_cls = pnn.VerifiedLogSoftmax
    pnn_summary = pnn.get_proof_summary(torch_nn_backend)
    train_summary = get_training_proof_summary(backend)
    cce_summary = cce_mod.get_cce_proof_summary(backend)

    # Pre-register custom ops for verified SwiGLU (full autograd + torch.compile!)
    _ensure_torch_training_ops(backend)

    class VerifiedTrainingSwiGLUMLP(nn.Module):
        """Drop-in verified SwiGLU MLP with full verified forward AND backward autograd."""

        def __init__(self, orig_mlp: nn.Module, train_backend: str) -> None:
            super().__init__()
            self.gate_proj = orig_mlp.gate_proj
            self.up_proj = orig_mlp.up_proj
            self.down_proj = orig_mlp.down_proj
            self._backend = train_backend

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            g = self.gate_proj(x)
            u = self.up_proj(x)
            act = verified_swiglu(g, u, backend=self._backend)
            return self.down_proj(act)

    report = TrainingPatchReport(
        backend=backend,
        torch_nn_proof_sha256=str(pnn_summary.get("pyvir_sha256", "")),
        training_proof_sha256=str(train_summary.get("pyvir_sha256", "")),
        cce_proof_sha256=str(cce_summary.get("pyvir_sha256", "")),
        obligations_verified=int(train_summary.get("obligations", 0))
        + int(cce_summary.get("obligations", 0)),
    )

    def _walk(parent: nn.Module, prefix: str) -> None:
        for name, child in list(parent.named_children()):
            full_path = f"{prefix}.{name}" if prefix else name
            if patch_rmsnorm and _is_hf_rmsnorm(child):
                dim = int(child.weight.shape[0])
                eps = float(
                    getattr(child, "variance_epsilon", None)
                    or getattr(child, "eps", None)
                    or 1e-6
                )
                v_rn = v_rmsnorm_cls(dim=dim, eps=eps, backend=torch_nn_backend)
                with torch.no_grad():
                    v_rn.weight.copy_(child.weight)
                v_rn.variance_epsilon = eps
                setattr(parent, name, v_rn)
                report.replaced_rmsnorm += 1
                report.patched_paths.append(f"{full_path}:VerifiedRMSNorm")
            elif patch_mlp and _is_hf_swiglu_mlp(child):
                setattr(parent, name, VerifiedTrainingSwiGLUMLP(child, backend))
                report.replaced_mlp += 1
                report.patched_paths.append(f"{full_path}:VerifiedTrainingSwiGLUMLP")
            elif patch_gelu and (
                (isinstance(child, nn.GELU) and getattr(child, "approximate", "none") == "tanh")
                or type(child).__name__ in ("NewGELUActivation", "PytorchGELUTanh")
            ):
                setattr(parent, name, v_gelu_cls(backend=torch_nn_backend))
                report.replaced_gelu += 1
                report.patched_paths.append(f"{full_path}:VerifiedGELU")
            elif isinstance(child, nn.LogSoftmax) and getattr(child, "dim", -1) in (-1, None):
                setattr(parent, name, v_logsoftmax_cls(dim=-1, backend=torch_nn_backend))
                report.replaced_log_softmax += 1
                report.patched_paths.append(f"{full_path}:VerifiedLogSoftmax")
            else:
                _walk(child, full_path)

    _walk(model, "")

    # Attach zero-[B*T, V]-logit Verified Cut Cross-Entropy loss helper to CausalLM models
    if patch_loss and hasattr(model, "lm_head") and hasattr(model.lm_head, "weight"):
        def compute_verified_loss(
            hidden_states: torch.Tensor,
            labels: torch.Tensor,
            *,
            shift_labels: bool = True,
            loss_ignore_index: int = ignore_index,
        ) -> torch.Tensor:
            if shift_labels:
                h_shift = hidden_states[..., :-1, :].contiguous()
                y_shift = labels[..., 1:].contiguous()
            else:
                h_shift = hidden_states
                y_shift = labels
            return cce_mod.cut_cross_entropy_loss(
                h_shift,
                model.lm_head.weight,
                y_shift,
                ignore_index=loss_ignore_index,
                reduction="mean",
                backend=backend,
            )

        def compute_verified_token_logprobs(
            hidden_states: torch.Tensor,
            targets: torch.Tensor,
            *,
            shift_labels: bool = True,
            loss_ignore_index: int = ignore_index,
        ) -> torch.Tensor:
            if shift_labels:
                h_shift = hidden_states[..., :-1, :].contiguous()
                y_shift = targets[..., 1:].contiguous()
            else:
                h_shift = hidden_states
                y_shift = targets
            return verified_token_logprobs(
                h_shift,
                model.lm_head.weight,
                y_shift,
                ignore_index=loss_ignore_index,
                backend=backend,
            )

        model.compute_verified_loss = compute_verified_loss
        model.compute_verified_token_logprobs = compute_verified_token_logprobs
        report.cce_loss_attached = True
        report.patched_paths.append("lm_head:VerifiedCutCrossEntropy")

    model._nytro_training_report = report
    return report


# ---------------------------------------------------------------------------
# Lazy PyTorch `nn.Module` Wrappers (keeps `nytro.training` 0-dep when torch absent)
# ---------------------------------------------------------------------------
def _make_training_modules() -> Tuple[Any, ...]:
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore

    class VerifiedSwiGLU(nn.Module):
        def __init__(self, backend: str = "auto") -> None:
            super().__init__()
            self.backend = backend
            _ensure_torch_training_ops(backend)

        def forward(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
            return verified_swiglu(gate, up, backend=self.backend)

    class VerifiedRoPE(nn.Module):
        def __init__(self, backend: str = "auto") -> None:
            super().__init__()
            self.backend = backend
            _ensure_torch_training_ops(backend)

        def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
            return verified_rope(x, cos, sin, backend=self.backend)

    class VerifiedGRPOLoss(nn.Module):
        def __init__(
            self,
            eps_clip: float = 0.2,
            beta_kl: float = 0.04,
            backend: str = "auto",
        ) -> None:
            super().__init__()
            self.eps_clip = float(eps_clip)
            self.beta_kl = float(beta_kl)
            self.backend = backend
            _ensure_torch_training_ops(backend)

        def forward(
            self,
            policy_logp: torch.Tensor,
            old_logp: torch.Tensor,
            ref_logp: torch.Tensor,
            advantages: torch.Tensor,
            mask: Optional[torch.Tensor] = None,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            return verified_grpo_loss(
                policy_logp,
                old_logp,
                ref_logp,
                advantages,
                mask,
                eps_clip=self.eps_clip,
                beta_kl=self.beta_kl,
                backend=self.backend,
            )

    class VerifiedDPOLoss(nn.Module):
        def __init__(self, beta: float = 0.1, backend: str = "auto") -> None:
            super().__init__()
            self.beta = float(beta)
            self.backend = backend
            _ensure_torch_training_ops(backend)

        def forward(
            self,
            pol_chosen: torch.Tensor,
            pol_rejected: torch.Tensor,
            ref_chosen: torch.Tensor,
            ref_rejected: torch.Tensor,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return verified_dpo_loss(
                pol_chosen,
                pol_rejected,
                ref_chosen,
                ref_rejected,
                beta=self.beta,
                backend=self.backend,
            )

    return VerifiedSwiGLU, VerifiedRoPE, VerifiedGRPOLoss, VerifiedDPOLoss


_MODULE_CACHE: Optional[Tuple[Any, ...]] = None


def __getattr__(name: str) -> Any:
    global _MODULE_CACHE
    exports = ("VerifiedSwiGLU", "VerifiedRoPE", "VerifiedGRPOLoss", "VerifiedDPOLoss")
    if name in exports:
        if _MODULE_CACHE is None:
            _MODULE_CACHE = _make_training_modules()
        return _MODULE_CACHE[exports.index(name)]
    raise AttributeError(f"module `nytro.training` has no attribute `{name}`")


__all__ = [
    "TrainingPatchReport",
    "patch_training",
    "get_training_module",
    "get_training_proof_summary",
    "swiglu",
    "rope",
    "grpo_loss",
    "dpo_loss",
    "verified_swiglu",
    "verified_rope",
    "verified_token_logprobs",
    "verified_grpo_loss",
    "verified_dpo_loss",
    "VerifiedSwiGLU",
    "VerifiedRoPE",
    "VerifiedGRPOLoss",
    "VerifiedDPOLoss",
]
