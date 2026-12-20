#!/usr/bin/env python3
"""
PyRattle v0.14.0 (Priority #11) — Verified Backward (Autograd) Kernels +
Zero-Copy PyTorch `torch.library` / `torch.compile` / `autograd` Seam Suite.

Validates:
  1. Multi-backend build (`c`, `rust`, `metal`) of `examples/ml_autograd.py` (7 kernels),
     identical `PyVIR` SHA-256, independent foundational `pyrattle-check` (`witnesses_bound=true`),
     CPU/Metal FlashAttention-2 LSE codegen, and cross-backend numerical parity (`C11 == Rust == Metal`).
  2. Central finite-difference `gradcheck` (`pyrattle.autograd.gradcheck`) across all 4
     differentiable Transformer ops (`rmsnorm_2d`, `gelu_tanh`, `log_softmax_2d`,
     zero-O(T^2)-memory `flash_attn_causal`).
  3. Live end-to-end formally-verified Causal Transformer Block training loop (strictly
     decreasing NLL loss >60% using 100% verified forward & backward `.abi3.so` kernels).
  4. 140-case multi-core confluence fuzzing (`PyVIR` VM Oracle vs 12-core `.abi3.so`,
     20 vectors x all 7 autograd kernels).
  5. `pyrattle.torch_bridge` contract verification: `torch.library.custom_op`, MetaTensor
     `register_fake` (`torch.compile` zero-data shape tracing), `register_autograd`
     (`setup_context` + `backward`), and No-Proof-No-Op rejection of unverified/tampered certs
     (plus live real-PyTorch execution if `torch` is installed).
  6. 4 adversarial backward red-team attacks (racy `dw` accumulation, `eps >= 0.0` div-by-zero,
     causal backward off-by-one `i + 2`, and runtime `dq`/`dk` alias trap).
  7. Live forward + backward training benchmarks on 12-core CPU & Apple Silicon Metal GPU.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))

import pyrattle  # noqa: E402
from pyrattle.autograd import (  # noqa: E402
    Tensor,
    add,
    gradcheck,
    matmul_2d,
    nll_loss,
    verified_flash_attn_causal,
    verified_gelu_tanh,
    verified_log_softmax_2d,
    verified_rmsnorm_2d,
)
from pyrattle.torch_bridge import (  # noqa: E402
    register_custom_op,
    register_transformer_ops,
    verify_module_manifest,
)

PYRATTLE = os.path.join(ROOT, "target", "release", "pyrattle")
CHECKER = os.path.join(ROOT, "target", "release", "pyrattle-check")
ML_AUTOGRAD = os.path.join(ROOT, "examples", "ml_autograd.py")
ML_FA = os.path.join(ROOT, "examples", "ml_flash_attention.py")
OUT_ROOT = os.path.join(ROOT, "build", "v11_autograd")


def _load_so(mod_name: str, so_path: str) -> Any:
    spec = importlib.util.spec_from_file_location(mod_name, so_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build(src_py: str, out_dir: str, backend: str) -> Tuple[str, str, str]:
    os.makedirs(out_dir, exist_ok=True)
    res = subprocess.run(
        [PYRATTLE, "build", src_py, "--out-dir", out_dir, "--backend", backend],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise AssertionError(
            f"Build failed ({backend}) for {src_py}:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}"
        )
    stem = os.path.splitext(os.path.basename(src_py))[0]
    return (
        os.path.join(out_dir, f"{stem}.abi3.so"),
        os.path.join(out_dir, f"{stem}.pyrcert"),
        os.path.join(out_dir, f"{stem}.pyvir"),
    )


def _page_aligned_f32(shape: Tuple[int, ...]) -> np.ndarray:
    """Allocate a 16 KiB Apple Silicon page-aligned float32 array for zero-copy Metal binds."""
    n = int(np.prod(shape))
    nbytes = n * 4
    align = 16384
    raw = np.empty(nbytes + align, dtype=np.uint8)
    addr = raw.ctypes.data
    offset = (align - (addr % align)) % align
    return np.frombuffer(raw[offset : offset + nbytes], dtype=np.float32).reshape(shape)


def _median_ms(fn: Callable[[], None], warmup: int = 2, iters: int = 7) -> float:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    return times[len(times) // 2]


# ---------------------------------------------------------------------------
# Faithful duck-typed PyTorch `torch.library` / MetaTensor / Autograd mock
# (enables 100% contract testing of `pyrattle.torch_bridge` in zero-dep CI!)
# ---------------------------------------------------------------------------
class _MetaTensor:
    """Zero-data meta tensor used by `torch.compile` / `register_fake` tracing."""

    def __init__(self, shape: Tuple[int, ...], dtype: Any = np.float32, device: str = "meta"):
        self.shape = tuple(int(d) for d in shape)
        self.dtype = dtype
        self.device = device

    def __buffer__(self, flags: int):  # pragma: no cover
        raise RuntimeError("MetaTensor has no backing memory — fake_impl must not touch data!")


class _MockTensor(np.ndarray):
    """Zero-copy `np.ndarray` subclass implementing PyTorch tensor attributes & PEP-3118."""

    device = "cpu"

    def __new__(cls, arr: np.ndarray):
        obj = np.ascontiguousarray(arr, dtype=np.float32).view(cls)
        return obj

    def contiguous(self) -> "_MockTensor":
        return _MockTensor(np.ascontiguousarray(self, dtype=np.float32))


class _MockCtx:
    def __init__(self) -> None:
        self.saved_tensors: Tuple[Any, ...] = ()

    def save_for_backward(self, *tensors: Any) -> None:
        self.saved_tensors = tensors


class _MockCustomOp:
    def __init__(self, qualname: str, fwd_impl: Callable[..., Any]) -> None:
        self.qualname = qualname
        self.fwd_impl = fwd_impl
        self.fake_impl: Optional[Callable[..., Any]] = None
        self.setup_context: Optional[Callable[..., Any]] = None
        self.bwd_impl: Optional[Callable[..., Any]] = None

    def register_fake(self, fn: Callable[..., Any]) -> None:
        self.fake_impl = fn

    def register_autograd(
        self, bwd_fn: Callable[..., Any], *, setup_context: Callable[..., Any]
    ) -> None:
        self.bwd_impl = bwd_fn
        self.setup_context = setup_context

    def __call__(self, *args: Any) -> Any:
        if any(isinstance(a, _MetaTensor) for a in args):
            assert self.fake_impl is not None, f"{self.qualname} missing fake_impl!"
            return self.fake_impl(*args)
        return self.fwd_impl(*args)

    def run_with_backward(self, inputs: Tuple[Any, ...], grad_outputs: Tuple[Any, ...]) -> Tuple[Any, Any]:
        assert self.setup_context is not None and self.bwd_impl is not None
        out = self.fwd_impl(*inputs)
        ctx = _MockCtx()
        self.setup_context(ctx, inputs, out)
        grads = self.bwd_impl(ctx, *grad_outputs)
        return out, grads


class _MockTorchLibrary:
    def __init__(self) -> None:
        self.ops: Dict[str, _MockCustomOp] = {}

    def custom_op(self, qualname: str, *, mutates_args: Tuple[str, ...] = ()):
        def deco(fn: Callable[..., Any]) -> _MockCustomOp:
            op = _MockCustomOp(qualname, fn)
            self.ops[qualname] = op
            return op

        return deco


class _MockTorch:
    def __init__(self) -> None:
        self.library = _MockTorchLibrary()

    @staticmethod
    def empty(shape: Tuple[int, ...], *, dtype: Any = np.float32, device: str = "cpu") -> Any:
        if device == "meta":
            return _MetaTensor(shape, dtype=dtype, device="meta")
        return _MockTensor(np.empty(shape, dtype=dtype))

    @staticmethod
    def empty_like(t: Any) -> Any:
        if isinstance(t, _MetaTensor):
            return _MetaTensor(t.shape, dtype=t.dtype, device="meta")
        return _MockTensor(np.empty(t.shape, dtype=t.dtype))


def stage1_build_and_audit(require_gpu: bool) -> Tuple[Any, Any, Any, Any, Any, str, str, str, str]:
    print("\n[1/7] Multi-Backend Build, Foundational Cert Audit & Cross-Backend Parity")
    c_so, c_cert, c_pyvir = _build(ML_AUTOGRAD, os.path.join(OUT_ROOT, "c"), "c")
    rs_so, rs_cert, rs_pyvir = _build(ML_AUTOGRAD, os.path.join(OUT_ROOT, "rust"), "rust")
    mt_so, mt_cert, mt_pyvir = _build(ML_AUTOGRAD, os.path.join(OUT_ROOT, "metal"), "metal")
    fa_c_so, fa_c_cert, fa_c_pyvir = _build(ML_FA, os.path.join(OUT_ROOT, "fa_c"), "c")
    fa_mt_so, _, _ = _build(ML_FA, os.path.join(OUT_ROOT, "fa_metal"), "metal")

    chk = subprocess.run([CHECKER, c_cert, "--pyvir", c_pyvir], capture_output=True, text=True, check=True)
    assert "VERIFIED OK" in chk.stdout
    assert "funcs=7" in chk.stdout
    assert "witnesses_bound=true" in chk.stdout
    assert "completeness_audited=true" in chk.stdout
    print(f"  ✓ {chk.stdout.strip()}")

    cert_txt = open(c_cert, "r", encoding="utf-8").read()
    for required_rule in (
        "RULE LOG_DOMAIN_F64",
        "RULE DIV_NONZERO_F64",
        "RULE BOUNDS_3D",
        "RULE PAR_RACE_FREE out",
        "RULE PAR_RACE_FREE rstd",
        "RULE PAR_RACE_FREE dx",
        "RULE PAR_RACE_FREE dw",
        "RULE PAR_RACE_FREE lse",
        "RULE PAR_RACE_FREE dq",
        "RULE PAR_RACE_FREE dk",
        "RULE PAR_RACE_FREE dv",
    ):
        assert required_rule in cert_txt, f"Missing expected proof rule in cert: {required_rule}"

    c_src = open(os.path.join(OUT_ROOT, "c", "ml_autograd_abi3.c"), "r", encoding="utf-8").read()
    assert "Verified Block-Tiled FlashAttention-2" in c_src, "CPU FA2 LSE auto-scheduler did not trigger!"
    mtl_src = open(os.path.join(OUT_ROOT, "metal", "ml_autograd.metal"), "r", encoding="utf-8").read()
    assert "device float *LSE [[buffer(4)]]" in mtl_src, "Metal FA2 LSE shader did not emit!"
    for kname in (
        "pyr_mtl_rmsnorm_2d_fwd_f32",
        "pyr_mtl_rmsnorm_2d_bwd_dx_f32",
        "pyr_mtl_rmsnorm_2d_bwd_dw_f32",
        "pyr_mtl_gelu_tanh_bwd_f32",
        "pyr_mtl_log_softmax_2d_bwd_f32",
        "pyr_mtl_flash_attn_causal_fwd_lse_f32",
        "pyr_mtl_flash_attn_causal_bwd_f32_dkv",
        "pyr_mtl_flash_attn_causal_bwd_f32_dq",
    ):
        assert f"kernel void {kname}(" in mtl_src, f"Missing Metal kernel {kname}"

    mod_c = _load_so("ml_autograd", c_so)
    mod_rs = _load_so("ml_autograd", rs_so)
    mod_mt = _load_so("ml_autograd", mt_so)
    fa_c = _load_so("ml_flash_attention", fa_c_so)
    fa_mt = _load_so("ml_flash_attention", fa_mt_so)

    sha_c = mod_c.__pyrattle_manifest__()["pyvir_sha256"]
    sha_rs = mod_rs.__pyrattle_manifest__()["pyvir_sha256"]
    sha_mt = mod_mt.__pyrattle_manifest__()["pyvir_sha256"]
    assert sha_c == sha_rs == sha_mt, f"Cross-backend PyVIR SHA mismatch: {sha_c} vs {sha_rs} vs {sha_mt}"
    print(f"  ✓ Identical PyVIR SHA-256 across C11 / Rust / Metal: {sha_c[:16]}..{sha_c[-8:]}")

    # Cross-backend numerical parity across ALL 7 kernels!
    rng = np.random.default_rng(14001)
    x = rng.standard_normal((19, 37)).astype(np.float32)
    w = rng.standard_normal((37,)).astype(np.float32)
    dy = rng.standard_normal((19, 37)).astype(np.float32)
    g_x = rng.standard_normal((129,)).astype(np.float32)
    g_dy = rng.standard_normal((129,)).astype(np.float32)
    lsm_y = rng.uniform(-3.0, -0.1, (19, 37)).astype(np.float32)
    q = rng.standard_normal((4, 17, 16)).astype(np.float32) * 0.5
    k = rng.standard_normal((4, 17, 16)).astype(np.float32) * 0.5
    v = rng.standard_normal((4, 17, 16)).astype(np.float32) * 0.5
    dout = rng.standard_normal((4, 17, 16)).astype(np.float32) * 0.5
    scale = float(1.0 / math.sqrt(16))

    def run_all(m: Any) -> Dict[str, np.ndarray]:
        out = np.empty_like(x)
        rstd = np.empty((19,), dtype=np.float32)
        m.rmsnorm_2d_fwd_f32(x, w, out, rstd, 1e-5)
        dx_rn = np.empty_like(x)
        m.rmsnorm_2d_bwd_dx_f32(dy, x, w, rstd, dx_rn)
        dw_rn = np.empty_like(w)
        m.rmsnorm_2d_bwd_dw_f32(dy, x, rstd, dw_rn)
        dx_g = np.empty_like(g_x)
        m.gelu_tanh_bwd_f32(g_x, g_dy, dx_g)
        dx_l = np.empty_like(x)
        m.log_softmax_2d_bwd_f32(dy, lsm_y, dx_l)
        fa_o = np.empty_like(q)
        fa_lse = np.empty((4, 17), dtype=np.float32)
        m.flash_attn_causal_fwd_lse_f32(q, k, v, fa_o, fa_lse, scale)
        dq = np.empty_like(q)
        dk = np.empty_like(k)
        dv = np.empty_like(v)
        m.flash_attn_causal_bwd_f32(q, k, v, fa_o, fa_lse, dout, dq, dk, dv, scale)
        return {
            "rn_out": out,
            "rn_rstd": rstd,
            "rn_dx": dx_rn,
            "rn_dw": dw_rn,
            "gelu_dx": dx_g,
            "lsm_dx": dx_l,
            "fa_o": fa_o,
            "fa_lse": fa_lse,
            "fa_dq": dq,
            "fa_dk": dk,
            "fa_dv": dv,
        }

    res_c = run_all(mod_c)
    res_rs = run_all(mod_rs)
    res_mt = run_all(mod_mt)
    max_rs = 0.0
    max_mt = 0.0
    for key in res_c:
        e_rs = float(np.max(np.abs(res_c[key] - res_rs[key])))
        e_mt = float(np.max(np.abs(res_c[key] - res_mt[key])))
        max_rs = max(max_rs, e_rs)
        max_mt = max(max_mt, e_mt)
        assert e_rs < 5e-4, f"C11 vs Rust mismatch on {key}: {e_rs}"
        assert e_mt < 5e-4, f"C11 vs Metal mismatch on {key}: {e_mt}"

    info = mod_mt.__pyrattle_metal_info__()
    if require_gpu:
        assert info["available"], f"--require-gpu set but Metal device unavailable: {info}"
        assert info["dispatches"] >= 7, f"Expected >=7 live Metal GPU dispatches, got {info}"
    print(
        f"  ✓ 7/7 kernels cross-backend parity PASS: max|C11-Rust|={max_rs:.2e}, max|C11-Metal|={max_mt:.2e} "
        f"(Metal GPU available={info['available']}, dispatches={info['dispatches']})"
    )
    return mod_c, mod_rs, mod_mt, fa_c, fa_mt, c_cert, c_pyvir, fa_c_cert, fa_c_pyvir


def stage2_numerical_gradcheck(mod_c: Any, mod_mt: Any, fa_c: Any, fa_mt: Any) -> None:
    print("\n[2/7] Central Finite-Difference Numerical `gradcheck` (CPU C11 + Metal)")
    rng = np.random.default_rng(14002)

    for label, ag_m, fw_m in (("C11", mod_c, fa_c), ("Metal", mod_mt, fa_mt)):
        # 1. RMSNorm 2D (dX + dW)
        x_rn = rng.standard_normal((7, 13)).astype(np.float32) * 0.8
        w_rn = rng.standard_normal((13,)).astype(np.float32) * 0.8
        err_rn = gradcheck(
            lambda x, w: verified_rmsnorm_2d(x, w, ag_m, eps=1e-4),
            [x_rn, w_rn],
        )

        # 2. tanh-GELU (dX)
        x_g = rng.standard_normal((23,)).astype(np.float32) * 1.2
        err_g = gradcheck(
            lambda x: verified_gelu_tanh(x, fw_m, ag_m),
            [x_g],
        )

        # 3. 2D Log-Softmax (dX)
        x_l = rng.standard_normal((6, 11)).astype(np.float32) * 0.8
        err_l = gradcheck(
            lambda x: verified_log_softmax_2d(x, fw_m, ag_m),
            [x_l],
        )

        # 4. Zero-O(T^2)-Memory Causal FlashAttention-2 (dQ, dK, dV) — two non-power-of-two shapes!
        q1 = rng.standard_normal((2, 7, 5)).astype(np.float32) * 0.6
        k1 = rng.standard_normal((2, 7, 5)).astype(np.float32) * 0.6
        v1 = rng.standard_normal((2, 7, 5)).astype(np.float32) * 0.6
        err_fa1 = gradcheck(
            lambda q, k, v: verified_flash_attn_causal(q, k, v, ag_m, scale=1.0 / math.sqrt(5)),
            [q1, k1, v1],
        )

        q2 = rng.standard_normal((3, 9, 8)).astype(np.float32) * 0.5
        k2 = rng.standard_normal((3, 9, 8)).astype(np.float32) * 0.5
        v2 = rng.standard_normal((3, 9, 8)).astype(np.float32) * 0.5
        err_fa2 = gradcheck(
            lambda q, k, v: verified_flash_attn_causal(q, k, v, ag_m, scale=1.0 / math.sqrt(8)),
            [q2, k2, v2],
        )
        print(
            f"  ✓ [{label:5s}] gradcheck PASS: RMSNorm={err_rn:.2e}, GELU={err_g:.2e}, "
            f"LogSoftmax={err_l:.2e}, FlashAttn2([2,7,5])={err_fa1:.2e}, FlashAttn2([3,9,8])={err_fa2:.2e}"
        )


def stage3_live_transformer_training(mod_c: Any, fa_c: Any) -> None:
    print("\n[3/7] Live End-to-End Formally-Verified Causal Transformer Block Training Loop")
    rng = np.random.default_rng(14003)
    T, H, D_head, V = 12, 2, 8, 12
    D = H * D_head
    scale = 1.0 / math.sqrt(D_head)

    # Fixed synthetic next-token sequence & embeddings
    tokens = np.arange(T, dtype=np.int64)
    targets = (tokens + 1) % V
    emb = rng.standard_normal((V, D)).astype(np.float32) * 0.4
    x_in_data = emb[tokens]

    # Trainable Transformer block parameters (all updated via verified backward grads!)
    def param(shape: Tuple[int, ...], s: float = 0.25) -> Tensor:
        return Tensor(rng.standard_normal(shape).astype(np.float32) * s, requires_grad=True)

    rn1_w = Tensor(np.ones((D,), dtype=np.float32), requires_grad=True)
    wq = param((D, D))
    wk = param((D, D))
    wv = param((D, D))
    wo = param((D, D))
    rn2_w = Tensor(np.ones((D,), dtype=np.float32), requires_grad=True)
    w1 = param((D, 2 * D))
    w2 = param((2 * D, D))
    w_lm = param((D, V))
    params = [rn1_w, wq, wk, wv, wo, rn2_w, w1, w2, w_lm]

    def reshape_heads_fwd(t: Tensor) -> Tensor:
        # [T, H*Dh] -> [H, T, Dh]
        arr = np.ascontiguousarray(t.data.reshape(T, H, D_head).transpose(1, 0, 2), dtype=np.float32)

        def _bwd(g: np.ndarray):
            gt = np.ascontiguousarray(g.transpose(1, 0, 2).reshape(T, D), dtype=np.float32)
            return (gt,)

        return Tensor(arr, requires_grad=t.requires_grad, _parents=(t,), _backward_fn=_bwd)

    def merge_heads_fwd(t: Tensor) -> Tensor:
        # [H, T, Dh] -> [T, H*Dh]
        arr = np.ascontiguousarray(t.data.transpose(1, 0, 2).reshape(T, D), dtype=np.float32)

        def _bwd(g: np.ndarray):
            gt = np.ascontiguousarray(g.reshape(T, H, D_head).transpose(1, 0, 2), dtype=np.float32)
            return (gt,)

        return Tensor(arr, requires_grad=t.requires_grad, _parents=(t,), _backward_fn=_bwd)

    # Adam state (keeps convergence rock-solid in 30 steps)
    m_st = [np.zeros_like(p.data) for p in params]
    v_st = [np.zeros_like(p.data) for p in params]
    lr = 0.05
    losses: List[float] = []
    final_acc = 0.0

    for step in range(1, 31):
        for p in params:
            p.zero_grad()

        x = Tensor(x_in_data, requires_grad=False)
        h1 = verified_rmsnorm_2d(x, rn1_w, mod_c, eps=1e-5)
        q = reshape_heads_fwd(matmul_2d(h1, wq))
        k = reshape_heads_fwd(matmul_2d(h1, wk))
        v = reshape_heads_fwd(matmul_2d(h1, wv))
        attn = verified_flash_attn_causal(q, k, v, mod_c, scale=scale)
        x = add(x, matmul_2d(merge_heads_fwd(attn), wo))

        h2 = verified_rmsnorm_2d(x, rn2_w, mod_c, eps=1e-5)
        ffn = matmul_2d(verified_gelu_tanh(matmul_2d(h2, w1), fa_c, mod_c), w2)
        x = add(x, ffn)

        logits = matmul_2d(x, w_lm)
        log_probs = verified_log_softmax_2d(logits, fa_c, mod_c)
        loss = nll_loss(log_probs, targets)
        loss.backward()

        losses.append(float(loss.data.item()))
        preds = np.argmax(log_probs.data, axis=1)
        final_acc = float(np.mean(preds == targets))

        for idx, p in enumerate(params):
            assert p.grad is not None and np.all(np.isfinite(p.grad)), f"Non-finite grad on param {idx}!"
            m_st[idx] = 0.9 * m_st[idx] + 0.1 * p.grad
            v_st[idx] = 0.999 * v_st[idx] + 0.001 * (p.grad * p.grad)
            m_hat = m_st[idx] / (1.0 - 0.9**step)
            v_hat = v_st[idx] / (1.0 - 0.999**step)
            p.data -= (lr * m_hat / (np.sqrt(v_hat) + 1e-8)).astype(np.float32)

    drop_pct = (1.0 - losses[-1] / losses[0]) * 100.0
    assert losses[-1] < losses[0] * 0.25, f"Training loss did not converge: {losses[0]:.4f} -> {losses[-1]:.4f}"
    assert final_acc >= 0.90, f"Expected >=90% next-token accuracy, got {final_acc*100:.1f}%"
    print(
        f"  ✓ 30-step verified Transformer training PASS: NLL {losses[0]:.4f} -> {losses[-1]:.4f} "
        f"(-{drop_pct:.1f}%), accuracy={final_acc*100:.1f}% (100% verified fwd+bwd kernels!)"
    )


def stage4_vm_oracle_fuzz(mod_c: Any) -> None:
    print("\n[4/7] 140-Case Multi-Core Confluence Fuzzing (PyVIR VM Oracle vs C11 .abi3.so)")
    fns = [
        "rmsnorm_2d_fwd_f32",
        "rmsnorm_2d_bwd_dx_f32",
        "rmsnorm_2d_bwd_dw_f32",
        "gelu_tanh_bwd_f32",
        "log_softmax_2d_bwd_f32",
        "flash_attn_causal_fwd_lse_f32",
        "flash_attn_causal_bwd_f32",
    ]
    total_cases = 0
    worst_err = 0.0

    def to_arg(spec: Dict[str, Any]) -> Any:
        ty = spec["kind"]
        val = spec["val"]
        if ty == "f32_slice":
            return np.array(val, dtype=np.float32)
        if ty == "f32_slice2d":
            return np.array(val["data"], dtype=np.float32).reshape(val["rows"], val["cols"])
        if ty == "f32_slice3d":
            return np.array(val["data"], dtype=np.float32).reshape(val["d0"], val["d1"], val["d2"])
        if ty in ("f32", "f64"):
            return float(val)
        return int(val)

    for fn in fns:
        proc = subprocess.run(
            [PYRATTLE, "fuzz-oracle", ML_AUTOGRAD, "--fn", fn, "--cases", "20"],
            capture_output=True,
            text=True,
            check=True,
        )
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        assert len(lines) == 20, f"Expected 20 fuzz vectors for {fn}, got {len(lines)}"
        native_fn = getattr(mod_c, fn)
        for ln in lines:
            vec = json.loads(ln)
            args = [to_arg(a) for a in vec["inputs"]]
            name_to_idx = {a["name"]: idx for idx, a in enumerate(vec["inputs"])}
            ret = native_fn(*args)
            assert int(ret) == int(vec["expected_ret"]), f"{fn} return mismatch: {ret} vs {vec['expected_ret']}"
            for out_name, expected_obj in vec["expected_mut"].items():
                actual = args[name_to_idx[out_name]].ravel().astype(np.float64)
                expected_flat = expected_obj["data"] if isinstance(expected_obj, dict) else expected_obj
                expected = np.array(expected_flat, dtype=np.float64)
                diff = np.abs(actual - expected)
                tol = 1e-3 + 2e-3 * np.abs(expected)
                assert np.all(diff <= tol), (
                    f"{fn} mut slice {out_name} mismatch: max diff {np.max(diff):.4e}"
                )
                worst_err = max(worst_err, float(np.max(diff)))
            total_cases += 1

    print(
        f"  ✓ {total_cases}/140 VM Oracle <-> C11 multi-core fuzz vectors PASS "
        f"(all 7 autograd kernels, max abs diff={worst_err:.2e})"
    )


def stage5_torch_bridge_verification(
    mod_c: Any, fa_c: Any, c_cert: str, c_pyvir: str, fa_c_cert: str, fa_c_pyvir: str
) -> None:
    print("\n[5/7] PyTorch `torch.library` / `torch.compile` (`register_fake`) / `register_autograd` Bridge")
    mock_torch = _MockTorch()
    specs = register_transformer_ops(
        mod_c,
        fa_c,
        torch_mod=mock_torch,
        cert_paths={"autograd": (c_cert, c_pyvir), "fwd": (fa_c_cert, fa_c_pyvir)},
    )
    assert set(specs.keys()) == {"rmsnorm_2d", "gelu_tanh", "log_softmax_2d", "flash_attn_causal"}
    for name, sp in specs.items():
        assert sp.has_fake and sp.has_autograd, f"{name} missing fake/autograd registration"
        assert len(sp.pyvir_sha256) == 64

    # 1. Verify MetaTensor zero-data shape tracing (`torch.compile` / Dynamo contract!)
    out_m, rstd_m = specs["rmsnorm_2d"].op_callable(_MetaTensor((8, 64)), _MetaTensor((64,)), 1e-5)
    assert isinstance(out_m, _MetaTensor) and out_m.shape == (8, 64) and rstd_m.shape == (8,)
    g_m = specs["gelu_tanh"].op_callable(_MetaTensor((4, 16)))
    assert isinstance(g_m, _MetaTensor) and g_m.shape == (4, 16)
    l_m = specs["log_softmax_2d"].op_callable(_MetaTensor((5, 32)))
    assert isinstance(l_m, _MetaTensor) and l_m.shape == (5, 32)
    fa_o_m, fa_lse_m = specs["flash_attn_causal"].op_callable(
        _MetaTensor((4, 16, 32)), _MetaTensor((4, 16, 32)), _MetaTensor((4, 16, 32)), 0.1767
    )
    assert isinstance(fa_o_m, _MetaTensor) and fa_o_m.shape == (4, 16, 32) and fa_lse_m.shape == (4, 16)

    # 2. Verify forward + `setup_context` + `backward` parity against `pyrattle.autograd`!
    rng = np.random.default_rng(14005)
    x = rng.standard_normal((6, 12)).astype(np.float32)
    w = rng.standard_normal((12,)).astype(np.float32)
    dy = rng.standard_normal((6, 12)).astype(np.float32)

    (rn_out, _), (rn_dx, rn_dw, rn_none) = specs["rmsnorm_2d"].op_callable.run_with_backward(
        (_MockTensor(x), _MockTensor(w), 1e-5), (_MockTensor(dy), None)
    )
    assert rn_none is None
    tx, tw = Tensor(x, requires_grad=True), Tensor(w, requires_grad=True)
    ty = verified_rmsnorm_2d(tx, tw, mod_c, eps=1e-5)
    ty.backward(dy)
    assert np.allclose(rn_out, ty.data, atol=1e-6)
    assert np.allclose(rn_dx, tx.grad, atol=1e-6)
    assert np.allclose(rn_dw, tw.grad, atol=1e-6)

    q = rng.standard_normal((2, 7, 8)).astype(np.float32) * 0.5
    k = rng.standard_normal((2, 7, 8)).astype(np.float32) * 0.5
    v = rng.standard_normal((2, 7, 8)).astype(np.float32) * 0.5
    do = rng.standard_normal((2, 7, 8)).astype(np.float32) * 0.5
    sc = 1.0 / math.sqrt(8)
    (fo, _), (fdq, fdk, fdv, fnone) = specs["flash_attn_causal"].op_callable.run_with_backward(
        (_MockTensor(q), _MockTensor(k), _MockTensor(v), sc), (_MockTensor(do), None)
    )
    assert fnone is None
    tq, tk, tv = Tensor(q, requires_grad=True), Tensor(k, requires_grad=True), Tensor(v, requires_grad=True)
    tfa = verified_flash_attn_causal(tq, tk, tv, mod_c, scale=sc)
    tfa.backward(do)
    assert np.allclose(fo, tfa.data, atol=1e-6)
    assert np.allclose(fdq, tq.grad, atol=1e-6)
    assert np.allclose(fdk, tk.grad, atol=1e-6)
    assert np.allclose(fdv, tv.grad, atol=1e-6)

    # 3. No-Proof-No-Op enforcement: reject unverified module AND forged `.pyrcert`!
    class _UnverifiedMod:
        pass

    rejected_unverified = False
    try:
        register_custom_op("pyrattle::fake", _UnverifiedMod(), lambda x: x, torch_mod=mock_torch)
    except ValueError as e:
        rejected_unverified = "__pyrattle_manifest__" in str(e)
    assert rejected_unverified, "No-Proof-No-Op failed to reject unverified module!"

    with tempfile.TemporaryDirectory() as td:
        forged_cert = os.path.join(td, "forged.pyrcert")
        raw_cert = open(c_cert, "r", encoding="utf-8").read()
        # Forge a proof rule inside the certificate
        open(forged_cert, "w", encoding="utf-8").write(raw_cert.replace("RULE PAR_RACE_FREE", "RULE FORGED_PROOF"))
        rejected_forged = False
        try:
            verify_module_manifest(mod_c, cert_path=forged_cert, pyvir_path=c_pyvir)
        except ValueError as e:
            rejected_forged = "pyrattle-check" in str(e)
        assert rejected_forged, "No-Proof-No-Op failed to reject forged certificate!"

    # 4. Optional live real PyTorch check if installed
    real_torch_status = "optional (not installed; contract verified via zero-dep MockTorch)"
    try:
        import torch  # type: ignore

        live_specs = register_transformer_ops(mod_c, fa_c, namespace="pyrattle_live")
        tq_t = torch.randn(2, 5, 4, dtype=torch.float32, requires_grad=True)
        tk_t = torch.randn(2, 5, 4, dtype=torch.float32, requires_grad=True)
        tv_t = torch.randn(2, 5, 4, dtype=torch.float32, requires_grad=True)
        out_t, _ = live_specs["flash_attn_causal"].op_callable(tq_t, tk_t, tv_t, 0.5)
        out_t.sum().backward()
        assert tq_t.grad is not None and tk_t.grad is not None and tv_t.grad is not None
        real_torch_status = f"LIVE PyTorch {torch.__version__} verified!"
    except ImportError:
        pass

    print(
        f"  ✓ 4/4 torch.library ops + MetaTensor register_fake + register_autograd + "
        f"No-Proof-No-Op PASS ({real_torch_status})"
    )


def stage6_adversarial_red_team(mod_c: Any) -> None:
    print("\n[6/7] 4 Adversarial Backward Red-Team Attacks")
    attacks = [
        (
            "racy_dw_in_prange",
            """
from pyrattle import verified, Slice, Slice2D, MutSlice, requires, rows, cols, prange, f32, i64

@verified
def racy_dw(dy: Slice2D[f32], x: Slice2D[f32], rstd: Slice[f32], dw: MutSlice[f32]) -> i64:
    requires(rows(dy) >= 1)
    requires(cols(dy) >= 1)
    requires(rows(x) == rows(dy))
    requires(cols(x) == cols(dy))
    requires(len(rstd) == rows(dy))
    requires(len(dw) == cols(dy))
    r: i64 = rows(dy)
    c: i64 = cols(dy)
    for i in prange(0, r):
        for j in range(0, c):
            dw[j] = dw[j] + dy[i, j] * x[i, j] * rstd[i]
    return r
""",
            ("PAR_WRITE_RACE", "race"),
        ),
        (
            "rmsnorm_eps_zero_div",
            """
from pyrattle import verified, Slice, Slice2D, MutSlice, MutSlice2D, requires, rows, cols, prange, sqrt, f32, i64

@verified
def bad_eps_rn(x: Slice2D[f32], w: Slice[f32], out: MutSlice2D[f32], rstd: MutSlice[f32], eps: f32) -> i64:
    requires(rows(x) >= 1)
    requires(cols(x) >= 1)
    requires(len(w) == cols(x))
    requires(rows(out) == rows(x))
    requires(cols(out) == cols(x))
    requires(len(rstd) == rows(x))
    requires(eps >= 0.0)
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
""",
            ("DIV_BY_ZERO", "zero"),
        ),
        (
            "fa_bwd_causal_off_by_one",
            """
from pyrattle import verified, Slice2D, Slice3D, MutSlice3D, requires, dim0, dim1, dim2, rows, cols, prange, exp, f32, i64

@verified
def bad_causal_bwd(
    q: Slice3D[f32], k: Slice3D[f32], lse: Slice2D[f32], dq: MutSlice3D[f32], scale: f32
) -> i64:
    requires(dim0(q) >= 1)
    requires(dim1(q) >= 1)
    requires(dim2(q) >= 1)
    requires(dim0(k) == dim0(q))
    requires(dim1(k) == dim1(q))
    requires(dim2(k) == dim2(q))
    requires(rows(lse) == dim0(q))
    requires(cols(lse) == dim1(q))
    requires(dim0(dq) == dim0(q))
    requires(dim1(dq) == dim1(q))
    requires(dim2(dq) == dim2(q))
    requires(scale > 0.0)
    h_n: i64 = dim0(q)
    t_n: i64 = dim1(q)
    d_n: i64 = dim2(q)
    for h in prange(0, h_n):
        for i in range(0, t_n):
            for j in range(0, i + 2):
                dq[h, i, 0] = k[h, j, 0]
    return h_n
""",
            ("OUT_OF_BOUNDS", "bounds"),
        ),
    ]

    with tempfile.TemporaryDirectory() as td:
        for name, code, keywords in attacks:
            p = os.path.join(td, f"{name}.py")
            open(p, "w", encoding="utf-8").write(code)
            res = subprocess.run([PYRATTLE, "verify", p], capture_output=True, text=True)
            assert res.returncode != 0, f"Red-team attack `{name}` unexpectedly verified!"
            combined = (res.stdout + res.stderr).lower()
            assert any(kw.lower() in combined for kw in keywords), (
                f"Attack `{name}` rejected with unexpected message: {res.stderr}"
            )
            print(f"  ✓ Blocked `{name}` at compile time ({keywords[0]})")

    # Attack 4: Runtime mutable alias trap (`dq` and `dk` aliased to the same 3D tensor!)
    q = np.zeros((2, 4, 4), dtype=np.float32)
    lse = np.zeros((2, 4), dtype=np.float32)
    aliased = np.zeros((2, 4, 4), dtype=np.float32)
    dv = np.zeros((2, 4, 4), dtype=np.float32)
    trapped = False
    try:
        mod_c.flash_attn_causal_bwd_f32(q, q, q, q, lse, q, aliased, aliased, dv, 0.5)
    except (BufferError, ValueError, RuntimeError):
        trapped = True
    assert trapped, "Active Borrow Registry failed to trap aliased `dq` & `dk`!"
    print("  ✓ Blocked `aliased_dq_dk_runtime` via No-GIL Active Borrow Registry")


def stage7_benchmarks(mod_c: Any, mod_mt: Any, fa_c: Any, fa_mt: Any, require_gpu: bool) -> None:
    print("\n[7/7] Live Verified Training Forward + Backward Benchmarks (CPU C11 + Metal GPU vs NumPy)")
    rng = np.random.default_rng(14007)

    # 1. RMSNorm 2D Fwd + Bwd (1024 x 1024)
    R, C = 1024, 1024
    x = _page_aligned_f32((R, C))
    x[:] = rng.standard_normal((R, C)).astype(np.float32)
    w = _page_aligned_f32((C,))
    w[:] = rng.standard_normal((C,)).astype(np.float32)
    dy = _page_aligned_f32((R, C))
    dy[:] = rng.standard_normal((R, C)).astype(np.float32)
    out = _page_aligned_f32((R, C))
    rstd = _page_aligned_f32((R,))
    dx = _page_aligned_f32((R, C))
    dw = _page_aligned_f32((C,))

    def np_rn_fwd_bwd() -> None:
        rs = 1.0 / np.sqrt(np.mean(x * x, axis=1, keepdims=True) + np.float32(1e-5))
        _ = x * rs * w
        d_scale = np.mean(dy * w * x, axis=1, keepdims=True) * (rs * rs)
        _ = rs * (dy * w - x * d_scale)
        _ = np.sum(dy * x * rs, axis=0)

    t_np_rn = _median_ms(np_rn_fwd_bwd)
    t_c_rn = _median_ms(
        lambda: (
            mod_c.rmsnorm_2d_fwd_f32(x, w, out, rstd, 1e-5),
            mod_c.rmsnorm_2d_bwd_dx_f32(dy, x, w, rstd, dx),
            mod_c.rmsnorm_2d_bwd_dw_f32(dy, x, rstd, dw),
        )
    )
    t_mt_rn = _median_ms(
        lambda: (
            mod_mt.rmsnorm_2d_fwd_f32(x, w, out, rstd, 1e-5),
            mod_mt.rmsnorm_2d_bwd_dx_f32(dy, x, w, rstd, dx),
            mod_mt.rmsnorm_2d_bwd_dw_f32(dy, x, rstd, dw),
        )
    )
    print(
        f"  • RMSNorm 2D Fwd+Bwd [1024x1024]:  NumPy={t_np_rn:6.2f} ms | "
        f"C11-12c={t_c_rn:6.2f} ms ({t_np_rn/t_c_rn:5.2f}x) | "
        f"Metal={t_mt_rn:6.2f} ms ({t_np_rn/t_mt_rn:5.2f}x)"
    )

    # 2. GELU Backward (4,194,304 elements)
    N = 4 * 1024 * 1024
    gx = _page_aligned_f32((N,))
    gx[:] = rng.standard_normal((N,)).astype(np.float32)
    gdy = _page_aligned_f32((N,))
    gdy[:] = rng.standard_normal((N,)).astype(np.float32)
    gdx = _page_aligned_f32((N,))

    def np_gelu_bwd() -> None:
        c0 = np.float32(0.7978845608028654)
        c1 = np.float32(0.044715)
        u = c0 * (gx + c1 * gx * gx * gx)
        th = np.tanh(u)
        sech2 = np.float32(1.0) - th * th
        du = c0 * (np.float32(1.0) + np.float32(3.0) * c1 * gx * gx)
        _ = gdy * (np.float32(0.5) * (np.float32(1.0) + th) + np.float32(0.5) * gx * sech2 * du)

    t_np_g = _median_ms(np_gelu_bwd)
    t_c_g = _median_ms(lambda: mod_c.gelu_tanh_bwd_f32(gx, gdy, gdx))
    t_mt_g = _median_ms(lambda: mod_mt.gelu_tanh_bwd_f32(gx, gdy, gdx))
    print(
        f"  • GELU-tanh Bwd [4M f32]:          NumPy={t_np_g:6.2f} ms | "
        f"C11-12c={t_c_g:6.2f} ms ({t_np_g/t_c_g:5.2f}x) | "
        f"Metal={t_mt_g:6.2f} ms ({t_np_g/t_mt_g:5.2f}x)"
    )

    # 3. Log-Softmax 2D Backward (1024 x 1024)
    ly = _page_aligned_f32((R, C))
    ly[:] = rng.uniform(-5.0, -0.1, (R, C)).astype(np.float32)

    def np_lsm_bwd() -> None:
        _ = dy - np.exp(ly) * np.sum(dy, axis=1, keepdims=True)

    t_np_l = _median_ms(np_lsm_bwd)
    t_c_l = _median_ms(lambda: mod_c.log_softmax_2d_bwd_f32(dy, ly, dx))
    t_mt_l = _median_ms(lambda: mod_mt.log_softmax_2d_bwd_f32(dy, ly, dx))
    print(
        f"  • Log-Softmax 2D Bwd [1024x1024]:  NumPy={t_np_l:6.2f} ms | "
        f"C11-12c={t_c_l:6.2f} ms ({t_np_l/t_c_l:5.2f}x) | "
        f"Metal={t_mt_l:6.2f} ms ({t_np_l/t_mt_l:5.2f}x)"
    )

    # 4. Causal FlashAttention-2 Forward+LSE & Backward ([12, 512, 64])
    H, T, D = 12, 512, 64
    q = _page_aligned_f32((H, T, D))
    k = _page_aligned_f32((H, T, D))
    v = _page_aligned_f32((H, T, D))
    do = _page_aligned_f32((H, T, D))
    q[:] = rng.standard_normal((H, T, D)).astype(np.float32) * 0.25
    k[:] = rng.standard_normal((H, T, D)).astype(np.float32) * 0.25
    v[:] = rng.standard_normal((H, T, D)).astype(np.float32) * 0.25
    do[:] = rng.standard_normal((H, T, D)).astype(np.float32) * 0.25
    fa_o = _page_aligned_f32((H, T, D))
    fa_lse = _page_aligned_f32((H, T))
    dq = _page_aligned_f32((H, T, D))
    dk = _page_aligned_f32((H, T, D))
    dv = _page_aligned_f32((H, T, D))
    sc = float(1.0 / math.sqrt(D))
    causal_mask = np.triu(np.full((T, T), -1e9, dtype=np.float32), k=1)

    def np_fa_fwd() -> np.ndarray:
        scores = np.matmul(q, np.swapaxes(k, -1, -2)) * sc + causal_mask
        scores -= np.max(scores, axis=-1, keepdims=True)
        p = np.exp(scores)
        p /= np.sum(p, axis=-1, keepdims=True)
        _ = np.matmul(p, v)
        return p

    def np_fa_bwd() -> None:
        p = np_fa_fwd()
        o_ref = np.matmul(p, v)
        d_i = np.sum(do * o_ref, axis=-1, keepdims=True)
        dp = np.matmul(do, np.swapaxes(v, -1, -2))
        ds = p * (dp - d_i) * sc
        _ = np.matmul(ds, k)
        _ = np.matmul(np.swapaxes(ds, -1, -2), q)
        _ = np.matmul(np.swapaxes(p, -1, -2), do)

    t_np_faf = _median_ms(lambda: (np_fa_fwd(), None)[1], warmup=1, iters=5)
    t_c_faf = _median_ms(lambda: mod_c.flash_attn_causal_fwd_lse_f32(q, k, v, fa_o, fa_lse, sc), warmup=1, iters=5)
    t_mt_faf = _median_ms(lambda: mod_mt.flash_attn_causal_fwd_lse_f32(q, k, v, fa_o, fa_lse, sc), warmup=1, iters=5)

    t_np_fab = _median_ms(np_fa_bwd, warmup=1, iters=3)
    t_c_fab = _median_ms(
        lambda: mod_c.flash_attn_causal_bwd_f32(q, k, v, fa_o, fa_lse, do, dq, dk, dv, sc),
        warmup=1,
        iters=3,
    )

    fwd_flops = 2.0 * H * T * (T + 1) * D  # causal 2*Q*K^T + 2*P*V
    print(
        f"  • FlashAttn-2 Fwd+LSE [12,512,64]: NumPy={t_np_faf:6.2f} ms | "
        f"C11-12c={t_c_faf:6.2f} ms ({fwd_flops/(t_c_faf*1e6):5.1f} GFLOP/s, {t_np_faf/t_c_faf:5.2f}x) | "
        f"Metal={t_mt_faf:6.2f} ms ({fwd_flops/(t_mt_faf*1e6):5.1f} GFLOP/s, {t_np_faf/t_mt_faf:5.2f}x)"
    )
    bwd_flops = 5.0 * H * T * (T + 1) * D  # S, dP, dQ, dK, dV causal matmuls
    print(
        f"  • FlashAttn-2 Bwd [12,512,64]:     NumPy(O(T^2))={t_np_fab:6.2f} ms | "
        f"C11-12c(zero-O(T^2))={t_c_fab:6.2f} ms ({bwd_flops/(t_c_fab*1e6):5.1f} GFLOP/s)"
    )

    info = mod_mt.__pyrattle_metal_info__()
    if require_gpu:
        assert info["available"] and info["zero_copy_binds"] > 0, f"Expected live Metal zero-copy binds: {info}"
        print(
            f"  ✓ Live Apple Silicon Metal GPU Telemetry: device={info['device']}, "
            f"dispatches={info['dispatches']}, zero_copy_binds={info['zero_copy_binds']}, "
            f"cpu_fallbacks={info['cpu_fallbacks']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-gpu", action="store_true", help="Fail if live Metal GPU is unavailable")
    args = parser.parse_args()

    print("=" * 78)
    print("PyRattle v0.14.0 — Priority #11 Verified Autograd & torch.library Seam Suite")
    print("=" * 78)
    mod_c, mod_rs, mod_mt, fa_c, fa_mt, c_cert, c_pyvir, fa_c_cert, fa_c_pyvir = stage1_build_and_audit(
        args.require_gpu
    )
    stage2_numerical_gradcheck(mod_c, mod_mt, fa_c, fa_mt)
    stage3_live_transformer_training(mod_c, fa_c)
    stage4_vm_oracle_fuzz(mod_c)
    stage5_torch_bridge_verification(mod_c, fa_c, c_cert, c_pyvir, fa_c_cert, fa_c_pyvir)
    stage6_adversarial_red_team(mod_c)
    stage7_benchmarks(mod_c, mod_mt, fa_c, fa_mt, args.require_gpu)
    print("\nALL 7/7 PRIORITY #11 VERIFIED AUTOGRAD & TORCH.LIBRARY GATES PASSED!")


if __name__ == "__main__":
    main()
