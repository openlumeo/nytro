"""Zero-Dependency Verified Autograd Tape & Numerical `gradcheck` Engine (`pyrattle.autograd`).

Provides:
- `Tensor`: lightweight NumPy-backed reverse-mode differentiable tensor with `.backward()`.
- `gradcheck`: central finite-difference Jacobian checker (`(f(x+h) - f(x-h)) / (2h)` in `f64`)
  for mathematically auditing any formally-verified forward+backward `.abi3.so` op pair.
- Built-in verified differentiable ops wrapping compiled `ml_autograd` / `ml_flash_attention`
  kernels (`rmsnorm_2d`, `gelu_tanh`, `log_softmax_2d`, `flash_attn_causal`, `matmul_2d`).
"""

from __future__ import annotations

from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np


class Tensor:
    """Lightweight reverse-mode differentiable `float32` tensor backed by C-contiguous NumPy arrays."""

    def __init__(
        self,
        data: np.ndarray,
        *,
        requires_grad: bool = False,
        _parents: Tuple["Tensor", ...] = (),
        _backward_fn: Optional[Callable[[np.ndarray], Tuple[Optional[np.ndarray], ...]]] = None,
    ) -> None:
        self.data = np.ascontiguousarray(data, dtype=np.float32)
        self.requires_grad = bool(requires_grad)
        self.grad: Optional[np.ndarray] = None
        self._parents = _parents
        self._backward_fn = _backward_fn

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.data.shape

    def zero_grad(self) -> None:
        self.grad = None

    def backward(self, grad_output: Optional[np.ndarray] = None) -> None:
        if grad_output is None:
            if self.data.size != 1:
                raise ValueError("grad_output must be specified for non-scalar tensors")
            grad_output = np.ones_like(self.data, dtype=np.float32)
        grad_output = np.ascontiguousarray(grad_output, dtype=np.float32)

        topo: List[Tensor] = []
        visited = set()

        def build(node: Tensor) -> None:
            nid = id(node)
            if nid in visited:
                return
            visited.add(nid)
            for p in node._parents:
                build(p)
            topo.append(node)

        build(self)
        self.grad = grad_output.copy()
        for node in reversed(topo):
            if node.grad is None or node._backward_fn is None:
                continue
            parent_grads = node._backward_fn(node.grad)
            for parent, pg in zip(node._parents, parent_grads):
                if parent.requires_grad and pg is not None:
                    pg32 = np.ascontiguousarray(pg, dtype=np.float32)
                    if parent.grad is None:
                        parent.grad = pg32
                    else:
                        parent.grad = parent.grad + pg32


def add(a: Tensor, b: Tensor) -> Tensor:
    out = a.data + b.data
    req = a.requires_grad or b.requires_grad

    def _bwd(g: np.ndarray):
        return (g if a.requires_grad else None, g if b.requires_grad else None)

    return Tensor(out, requires_grad=req, _parents=(a, b), _backward_fn=_bwd if req else None)


def matmul_2d(a: Tensor, b: Tensor, matmul_kernel: Optional[Callable[..., Any]] = None) -> Tensor:
    M, K = a.data.shape
    K2, N = b.data.shape
    assert K == K2
    out = np.empty((M, N), dtype=np.float32)
    if matmul_kernel is not None:
        matmul_kernel(a.data, b.data, out)
    else:
        np.matmul(a.data, b.data, out=out)
    req = a.requires_grad or b.requires_grad

    def _bwd(g: np.ndarray):
        da = None
        db = None
        if a.requires_grad:
            bt = np.ascontiguousarray(b.data.T, dtype=np.float32)
            da = np.empty((M, K), dtype=np.float32)
            if matmul_kernel is not None:
                matmul_kernel(g, bt, da)
            else:
                np.matmul(g, bt, out=da)
        if b.requires_grad:
            at = np.ascontiguousarray(a.data.T, dtype=np.float32)
            db = np.empty((K, N), dtype=np.float32)
            if matmul_kernel is not None:
                matmul_kernel(at, g, db)
            else:
                np.matmul(at, g, out=db)
        return (da, db)

    return Tensor(out, requires_grad=req, _parents=(a, b), _backward_fn=_bwd if req else None)


def verified_rmsnorm_2d(x: Tensor, w: Tensor, mod: Any, eps: float = 1e-5) -> Tensor:
    R, C = x.data.shape
    out = np.empty((R, C), dtype=np.float32)
    rstd = np.empty((R,), dtype=np.float32)
    mod.rmsnorm_2d_fwd_f32(x.data, w.data, out, rstd, float(eps))
    req = x.requires_grad or w.requires_grad

    def _bwd(dy: np.ndarray):
        dx = None
        dw = None
        if x.requires_grad:
            dx = np.empty_like(x.data)
            mod.rmsnorm_2d_bwd_dx_f32(dy, x.data, w.data, rstd, dx)
        if w.requires_grad:
            dw = np.empty_like(w.data)
            mod.rmsnorm_2d_bwd_dw_f32(dy, x.data, rstd, dw)
        return (dx, dw)

    return Tensor(out, requires_grad=req, _parents=(x, w), _backward_fn=_bwd if req else None)


def verified_gelu_tanh(x: Tensor, fwd_mod: Any, bwd_mod: Any) -> Tensor:
    orig_shape = x.data.shape
    x_flat = np.ascontiguousarray(x.data.reshape(-1), dtype=np.float32)
    out_flat = np.empty_like(x_flat)
    fwd_mod.gelu_tanh_f32(x_flat, out_flat)
    req = x.requires_grad

    def _bwd(dy: np.ndarray):
        if not x.requires_grad:
            return (None,)
        dy_flat = np.ascontiguousarray(dy.reshape(-1), dtype=np.float32)
        dx_flat = np.empty_like(x_flat)
        bwd_mod.gelu_tanh_bwd_f32(x_flat, dy_flat, dx_flat)
        return (dx_flat.reshape(orig_shape),)

    return Tensor(
        out_flat.reshape(orig_shape),
        requires_grad=req,
        _parents=(x,),
        _backward_fn=_bwd if req else None,
    )


def verified_log_softmax_2d(x: Tensor, fwd_mod: Any, bwd_mod: Any) -> Tensor:
    out = np.empty_like(x.data)
    fwd_mod.log_softmax_2d_f32(x.data, out)
    req = x.requires_grad

    def _bwd(dy: np.ndarray):
        if not x.requires_grad:
            return (None,)
        dx = np.empty_like(x.data)
        bwd_mod.log_softmax_2d_bwd_f32(dy, out, dx)
        return (dx,)

    return Tensor(out, requires_grad=req, _parents=(x,), _backward_fn=_bwd if req else None)


def verified_flash_attn_causal(q: Tensor, k: Tensor, v: Tensor, mod: Any, scale: float) -> Tensor:
    H, T, D = q.data.shape
    out = np.empty((H, T, D), dtype=np.float32)
    lse = np.empty((H, T), dtype=np.float32)
    mod.flash_attn_causal_fwd_lse_f32(q.data, k.data, v.data, out, lse, float(scale))
    req = q.requires_grad or k.requires_grad or v.requires_grad

    def _bwd(do: np.ndarray):
        dq = np.empty_like(q.data)
        dk = np.empty_like(k.data)
        dv = np.empty_like(v.data)
        mod.flash_attn_causal_bwd_f32(q.data, k.data, v.data, out, lse, do, dq, dk, dv, float(scale))
        return (
            dq if q.requires_grad else None,
            dk if k.requires_grad else None,
            dv if v.requires_grad else None,
        )

    return Tensor(out, requires_grad=req, _parents=(q, k, v), _backward_fn=_bwd if req else None)


def nll_loss(log_probs: Tensor, targets: np.ndarray) -> Tensor:
    """Mean negative log-likelihood loss over `[R, C]` log-probabilities and int targets `[R]`."""
    R, C = log_probs.data.shape
    targets = np.asarray(targets, dtype=np.int64)
    loss_val = -np.mean(log_probs.data[np.arange(R), targets], dtype=np.float64)

    def _bwd(g: np.ndarray):
        if not log_probs.requires_grad:
            return (None,)
        grad = np.zeros((R, C), dtype=np.float32)
        grad[np.arange(R), targets] = -float(g.item()) / float(R)
        return (grad,)

    return Tensor(
        np.array(loss_val, dtype=np.float32),
        requires_grad=log_probs.requires_grad,
        _parents=(log_probs,),
        _backward_fn=_bwd if log_probs.requires_grad else None,
    )


def gradcheck(
    fn: Callable[..., Tensor],
    inputs: Sequence[np.ndarray],
    *,
    eps: float = 2e-3,
    atol: float = 2e-3,
    rtol: float = 2e-2,
    seed: int = 202611,
) -> float:
    """Central finite-difference gradient check `(f(x+h) - f(x-h)) / (2h)` for `float32` verified ops.

    Computes a random linear scalar projection `L = sum(y * proj)` in `f64`, runs `y.backward(proj)`
    through the formally-verified backward `.abi3.so` kernel, and verifies every coordinate of every
    input gradient against central finite differences! Returns the maximum relative/absolute error.
    """
    rng = np.random.default_rng(seed)
    tensors = [Tensor(np.ascontiguousarray(arr, dtype=np.float32), requires_grad=True) for arr in inputs]
    y = fn(*tensors)
    proj = rng.standard_normal(y.shape).astype(np.float32)
    y.backward(proj)

    def eval_scalar(arrs: List[np.ndarray]) -> float:
        ts = [Tensor(a, requires_grad=False) for a in arrs]
        out = fn(*ts).data.astype(np.float64)
        return float(np.sum(out * proj.astype(np.float64)))

    max_err = 0.0
    base_arrs = [np.ascontiguousarray(a, dtype=np.float32) for a in inputs]
    for arg_idx, t in enumerate(tensors):
        assert t.grad is not None, f"gradcheck: input {arg_idx} received None gradient!"
        analytic = t.grad.ravel().astype(np.float64)
        num = np.zeros_like(analytic)
        for flat_i in range(analytic.size):
            p_arr = base_arrs[arg_idx].copy()
            m_arr = base_arrs[arg_idx].copy()
            p_arr.ravel()[flat_i] += np.float32(eps)
            m_arr.ravel()[flat_i] -= np.float32(eps)
            step = float(p_arr.ravel()[flat_i]) - float(m_arr.ravel()[flat_i])
            arrs_p = list(base_arrs)
            arrs_m = list(base_arrs)
            arrs_p[arg_idx] = p_arr
            arrs_m[arg_idx] = m_arr
            num[flat_i] = (eval_scalar(arrs_p) - eval_scalar(arrs_m)) / step

        diff = np.abs(analytic - num)
        tol = atol + rtol * np.abs(num)
        worst = float(np.max(diff))
        max_err = max(max_err, worst)
        bad = np.where(diff > tol)[0]
        if bad.size > 0:
            bi = int(bad[0])
            raise AssertionError(
                f"gradcheck failed on input {arg_idx} elem {bi}: "
                f"analytic={analytic[bi]:.6f} vs numerical={num[bi]:.6f} (diff={diff[bi]:.6e}, tol={tol[bi]:.6e})"
            )
    return max_err
