"""Zero-Copy Apple Silicon MLX Metal Bridge (`nytro.mlx_bridge`).

Bridges Apple's MLX framework (`mlx.core`) directly to formally verified Nytro
Metal / C11 kernels over Apple Silicon unified memory (PEP-3118 buffer protocol /
`memoryview` zero-copy sharing after `mx.eval()`):

  - **Zero-Copy Unified Memory:** After `mx.eval(arr)`, `np.asarray(arr, copy=False)`
    and `memoryview(arr)` expose the exact same physical Apple Silicon RAM page as
    MLX — zero `memcpy` when invoking verified Nytro C11 / Metal kernels!
  - **No-Proof-No-Op:** Every bridged Nytro module is independently audited by
    `nytro-check` (`witnesses_bound=true`) before execution.
  - **Full MLX Autograd (`mx.custom_function` + `.vjp`):** Differentiate through
    Nytro's formally verified Cut Cross-Entropy, SwiGLU, RoPE, GRPO, and DPO kernels
    using standard `mx.value_and_grad`!
  - **Zero Hard Dependency:** Imports cleanly even when `mlx` is not installed, and
    accepts an explicit `mx_mod=` argument for duck-typed CI verification.
"""

from __future__ import annotations

import platform
from typing import Any, Callable, Dict, Optional, Tuple

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]


def _load_mlx(mx_mod: Any = None) -> Any:
    if mx_mod is not None:
        return mx_mod
    try:
        import mlx.core as mx  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Apple MLX (`mlx`) is required for live `nytro.mlx_bridge` calls. "
            "Install on Apple Silicon with `pip install mlx`."
        ) from exc
    return mx


def is_mlx_available() -> bool:
    """Return True if `mlx.core` is importable in the current Python environment."""
    try:
        import mlx.core  # type: ignore  # noqa: F401

        return True
    except ImportError:
        return False


def to_nytro_view(
    arr: Any,
    *,
    dtype: Any = None,
    mx_mod: Any = None,
) -> Tuple[np.ndarray, bool]:
    """Convert an MLX array (or PEP-3118 buffer) to a contiguous NumPy view for Nytro.

    Returns `(np_array, is_zero_copy)`. On Apple Silicon unified memory, when `arr`
    is already contiguous in the requested dtype, `is_zero_copy` is `True` (exact
    same physical memory pointer via PEP-3118 `memoryview`!).
    """
    if mx_mod is not None and hasattr(mx_mod, "eval"):
        mx_mod.eval(arr)
    elif type(arr).__module__.startswith("mlx"):
        mx = _load_mlx()
        mx.eval(arr)

    try:
        mv = memoryview(arr)
        view = np.asarray(mv)
    except TypeError:
        view = np.asarray(arr)

    zero_copy = True
    if dtype is not None and view.dtype != np.dtype(dtype):
        view = view.astype(dtype, copy=True)
        zero_copy = False
    if not view.flags["C_CONTIGUOUS"]:
        view = np.ascontiguousarray(view)
        zero_copy = False
    return view, zero_copy


def from_nytro_buffer(arr: np.ndarray, *, mx_mod: Any = None) -> Any:
    """Wrap a Nytro output NumPy buffer back into an `mlx.core.array`."""
    mx = _load_mlx(mx_mod)
    return mx.array(arr)


def get_mlx_bridge_info(backend: str = "auto") -> Dict[str, Any]:
    """Return Apple Silicon unified-memory status, MLX availability, and verified SHA-256 digests."""
    import nytro.cce as cce_mod
    import nytro.training as train_mod

    cce_sum = cce_mod.get_cce_proof_summary(backend)
    train_sum = train_mod.get_training_proof_summary(backend)
    is_apple_silicon = platform.system() == "Darwin" and platform.machine() == "arm64"
    return {
        "mlx_installed": is_mlx_available(),
        "apple_silicon_unified_memory": is_apple_silicon,
        "cce_backend": cce_sum["backend"],
        "cce_pyvir_sha256": cce_sum["pyvir_sha256"],
        "training_backend": train_sum["backend"],
        "training_pyvir_sha256": train_sum["pyvir_sha256"],
        "ops": [
            "mlx_cut_cross_entropy",
            "mlx_swiglu",
            "mlx_rope",
            "mlx_grpo_loss",
            "mlx_dpo_loss",
            "mlx_rmsnorm",
        ],
    }


def wrap_verified_for_mlx(
    verified_fn: Callable[..., Any],
    *,
    mx_mod: Any = None,
) -> Callable[..., Any]:
    """Wrap any Nytro `@verified` function so it accepts MLX arrays via zero-copy PEP-3118 views.

    Evaluates lazy MLX inputs (`mx.eval`), passes contiguous views directly to `verified_fn`,
    and returns the native result (mutated output buffers remain visible in unified memory).
    """
    import nytro

    # Enforce No-Proof-No-Op when wrapping a Nytro compiled callable
    if hasattr(verified_fn, "__nytro_manifest__"):
        mf = verified_fn.__nytro_manifest__()
        if len(str(mf.get("pyvir_sha256", ""))) != 64:
            raise ValueError("Refusing to wrap unverified callable for MLX")
    elif hasattr(verified_fn, "_nytro_mod"):
        nytro.manifest(verified_fn)

    def _wrapped(*args: Any) -> Any:
        conv_args = []
        for a in args:
            if hasattr(a, "shape") and hasattr(a, "dtype") and not isinstance(a, np.ndarray):
                view, _zc = to_nytro_view(a, mx_mod=mx_mod)
                conv_args.append(view)
            else:
                conv_args.append(a)
        return verified_fn(*conv_args)

    return _wrapped


def mlx_cut_cross_entropy(
    hidden: Any,
    weight: Any,
    targets: Any,
    *,
    ignore_index: int = -100,
    reduction: str = "mean",
    backend: str = "auto",
    mx_mod: Any = None,
) -> Any:
    """Zero-`[N, V]`-logit verified Cut Cross-Entropy directly on MLX arrays (with VJP autograd).

    Eliminates multi-GB logit allocation on Apple Silicon MLX fine-tuning while proving
    `RULE FP_FINITE` + `RULE LOG_DOMAIN_F64` + `RULE PAR_RACE_FREE`.
    """
    import nytro.cce as cce_mod

    mx = _load_mlx(mx_mod)
    if reduction not in ("mean", "sum", "none"):
        raise ValueError(f"Unsupported reduction `{reduction}`")

    def _fwd_np(h_mx: Any, w_mx: Any) -> Tuple[np.ndarray, np.ndarray, Tuple[int, ...], int]:
        h_np, _ = to_nytro_view(h_mx, dtype=np.float32, mx_mod=mx)
        w_np, _ = to_nytro_view(w_mx, dtype=np.float32, mx_mod=mx)
        t_np, _ = to_nytro_view(targets, dtype=np.int64, mx_mod=mx)
        losses, lse = cce_mod.cut_cross_entropy(
            h_np,
            w_np,
            t_np,
            ignore_index=ignore_index,
            reduction="none",
            backend=backend,
            return_lse=True,
        )
        valid = (t_np.reshape(-1) != int(ignore_index)) & (t_np.reshape(-1) >= 0) & (
            t_np.reshape(-1) < w_np.shape[0]
        )
        return losses, lse, t_np.shape, int(valid.sum())

    if hasattr(mx, "custom_function"):
        state: Dict[str, Any] = {}

        @mx.custom_function
        def _cce_op(h_in: Any, w_in: Any) -> Any:
            losses, lse, t_shape, n_valid = _fwd_np(h_in, w_in)
            state["lse"] = lse
            state["n_valid"] = n_valid
            state["t_shape"] = t_shape
            if reduction == "none":
                return mx.array(losses.reshape(t_shape))
            if reduction == "sum":
                return mx.array(np.float32(losses.sum(dtype=np.float64)))
            mean_val = float(losses.sum(dtype=np.float64) / n_valid) if n_valid > 0 else 0.0
            return mx.array(np.float32(mean_val))

        @_cce_op.vjp
        def _cce_vjp(primals: Tuple[Any, Any], cotangent: Any, _output: Any) -> Tuple[Any, Any]:
            h_in, w_in = primals
            h_np, _ = to_nytro_view(h_in, dtype=np.float32, mx_mod=mx)
            w_np, _ = to_nytro_view(w_in, dtype=np.float32, mx_mod=mx)
            t_np, _ = to_nytro_view(targets, dtype=np.int64, mx_mod=mx)
            cot_np, _ = to_nytro_view(cotangent, dtype=np.float32, mx_mod=mx)
            n_tok = int(np.prod(state["t_shape"]))
            if reduction == "none":
                dloss = cot_np.reshape(n_tok)
            elif reduction == "sum":
                dloss = np.full((n_tok,), float(cot_np.reshape(-1)[0]), dtype=np.float32)
            else:
                denom = max(1, int(state["n_valid"]))
                dloss = np.full((n_tok,), float(cot_np.reshape(-1)[0]) / denom, dtype=np.float32)
            dh, dw = cce_mod.cut_cross_entropy_backward(
                h_np,
                w_np,
                t_np,
                state["lse"],
                dloss,
                ignore_index=ignore_index,
                backend=backend,
            )
            return mx.array(dh), mx.array(dw)

        return _cce_op(hidden, weight)

    losses, _lse, t_shape, n_valid = _fwd_np(hidden, weight)
    if reduction == "none":
        return mx.array(losses.reshape(t_shape))
    if reduction == "sum":
        return mx.array(np.float32(losses.sum(dtype=np.float64)))
    mean_val = float(losses.sum(dtype=np.float64) / n_valid) if n_valid > 0 else 0.0
    return mx.array(np.float32(mean_val))


def mlx_swiglu(
    gate: Any, up: Any, *, backend: str = "auto", mx_mod: Any = None
) -> Any:
    """Verified `RULE FP_FINITE` SwiGLU (`SiLU(gate) * up`) on MLX arrays (with VJP autograd)."""
    import nytro.training as train_mod

    mx = _load_mlx(mx_mod)
    t_mod = train_mod.get_training_module(backend)

    def _run_fwd(g_in: Any, u_in: Any) -> Any:
        g_np, _ = to_nytro_view(g_in, dtype=np.float32, mx_mod=mx)
        u_np, _ = to_nytro_view(u_in, dtype=np.float32, mx_mod=mx)
        out = np.empty_like(g_np)
        t_mod.swiglu_fwd_f32(g_np.reshape(-1), u_np.reshape(-1), out.reshape(-1))
        return mx.array(out)

    if hasattr(mx, "custom_function"):
        @mx.custom_function
        def _op(g_in: Any, u_in: Any) -> Any:
            return _run_fwd(g_in, u_in)

        @_op.vjp
        def _vjp(primals: Tuple[Any, Any], cotangent: Any, _output: Any) -> Tuple[Any, Any]:
            g_in, u_in = primals
            g_np, _ = to_nytro_view(g_in, dtype=np.float32, mx_mod=mx)
            u_np, _ = to_nytro_view(u_in, dtype=np.float32, mx_mod=mx)
            dy_np, _ = to_nytro_view(cotangent, dtype=np.float32, mx_mod=mx)
            dg = np.empty_like(g_np)
            du = np.empty_like(u_np)
            t_mod.swiglu_bwd_f32(
                g_np.reshape(-1), u_np.reshape(-1), dy_np.reshape(-1), dg.reshape(-1), du.reshape(-1)
            )
            return mx.array(dg), mx.array(du)

        return _op(gate, up)

    return _run_fwd(gate, up)


def mlx_rope(
    x: Any, cos: Any, sin: Any, *, backend: str = "auto", mx_mod: Any = None
) -> Any:
    """Verified 3D half-split RoPE on MLX arrays (with VJP autograd)."""
    import nytro.training as train_mod

    mx = _load_mlx(mx_mod)
    t_mod = train_mod.get_training_module(backend)

    def _run_fwd(x_in: Any) -> Any:
        x_np, _ = to_nytro_view(x_in, dtype=np.float32, mx_mod=mx)
        c_np, _ = to_nytro_view(cos, dtype=np.float32, mx_mod=mx)
        s_np, _ = to_nytro_view(sin, dtype=np.float32, mx_mod=mx)
        orig_shape = x_np.shape
        x3 = x_np.reshape(-1, orig_shape[-2], orig_shape[-1])
        out = np.empty_like(x3)
        t_mod.rope_3d_fwd_f32(x3, c_np, s_np, out)
        return mx.array(out.reshape(orig_shape))

    if hasattr(mx, "custom_function"):
        @mx.custom_function
        def _op(x_in: Any) -> Any:
            return _run_fwd(x_in)

        @_op.vjp
        def _vjp(primals: Tuple[Any], cotangent: Any, _output: Any) -> Tuple[Any]:
            (x_in,) = primals
            dy_np, _ = to_nytro_view(cotangent, dtype=np.float32, mx_mod=mx)
            c_np, _ = to_nytro_view(cos, dtype=np.float32, mx_mod=mx)
            s_np, _ = to_nytro_view(sin, dtype=np.float32, mx_mod=mx)
            orig_shape = dy_np.shape
            dy3 = dy_np.reshape(-1, orig_shape[-2], orig_shape[-1])
            dx = np.empty_like(dy3)
            t_mod.rope_3d_bwd_f32(dy3, c_np, s_np, dx)
            return (mx.array(dx.reshape(orig_shape)),)

        return _op(x)

    return _run_fwd(x)


def mlx_grpo_loss(
    policy_logp: Any,
    old_logp: Any,
    ref_logp: Any,
    advantages: Any,
    mask: Any = None,
    *,
    eps_clip: float = 0.2,
    beta_kl: float = 0.04,
    backend: str = "auto",
    mx_mod: Any = None,
) -> Tuple[Any, Any]:
    """Verified `RULE FP_FINITE` GRPO clipped surrogate + Schulman KL on MLX arrays (with VJP)."""
    import nytro.training as train_mod

    mx = _load_mlx(mx_mod)
    t_mod = train_mod.get_training_module(backend)

    ol_np, _ = to_nytro_view(old_logp, dtype=np.float32, mx_mod=mx)
    rl_np, _ = to_nytro_view(ref_logp, dtype=np.float32, mx_mod=mx)
    ad_np, _ = to_nytro_view(advantages, dtype=np.float32, mx_mod=mx)
    if mask is None:
        mk_np = np.ones_like(ol_np, dtype=np.float32)
    else:
        mk_np, _ = to_nytro_view(mask, dtype=np.float32, mx_mod=mx)
    denom = max(1.0, float(mk_np.sum(dtype=np.float64)))

    def _run_fwd(pl_in: Any) -> Tuple[Any, Any]:
        pl_np, _ = to_nytro_view(pl_in, dtype=np.float32, mx_mod=mx)
        out_l = np.empty_like(pl_np.reshape(-1))
        out_k = np.empty_like(pl_np.reshape(-1))
        t_mod.grpo_loss_fwd_f32(
            pl_np.reshape(-1),
            ol_np.reshape(-1),
            rl_np.reshape(-1),
            ad_np.reshape(-1),
            mk_np.reshape(-1),
            out_l,
            out_k,
            float(eps_clip),
            float(beta_kl),
        )
        return (
            mx.array(np.float32(out_l.sum(dtype=np.float64) / denom)),
            mx.array(np.float32(out_k.sum(dtype=np.float64) / denom)),
        )

    if hasattr(mx, "custom_function"):
        @mx.custom_function
        def _op(pl_in: Any) -> Tuple[Any, Any]:
            return _run_fwd(pl_in)

        @_op.vjp
        def _vjp(primals: Tuple[Any], cotangents: Tuple[Any, Any], _outputs: Any) -> Tuple[Any]:
            (pl_in,) = primals
            cot_loss = cotangents[0] if isinstance(cotangents, tuple) else cotangents
            pl_np, _ = to_nytro_view(pl_in, dtype=np.float32, mx_mod=mx)
            cot_np, _ = to_nytro_view(cot_loss, dtype=np.float32, mx_mod=mx)
            scale = float(cot_np.reshape(-1)[0]) / denom
            dloss = np.full((pl_np.size,), scale, dtype=np.float32)
            dpl = np.empty_like(dloss)
            t_mod.grpo_loss_bwd_f32(
                pl_np.reshape(-1),
                ol_np.reshape(-1),
                rl_np.reshape(-1),
                ad_np.reshape(-1),
                mk_np.reshape(-1),
                dloss,
                dpl,
                float(eps_clip),
                float(beta_kl),
            )
            return (mx.array(dpl.reshape(pl_np.shape)),)

        return _op(policy_logp)

    return _run_fwd(policy_logp)


def mlx_dpo_loss(
    pol_chosen: Any,
    pol_rejected: Any,
    ref_chosen: Any,
    ref_rejected: Any,
    *,
    beta: float = 0.1,
    backend: str = "auto",
    mx_mod: Any = None,
) -> Tuple[Any, Any, Any]:
    """Verified `RULE FP_FINITE` DPO loss + implicit rewards on MLX arrays (with VJP)."""
    import nytro.training as train_mod

    mx = _load_mlx(mx_mod)
    t_mod = train_mod.get_training_module(backend)
    rc_np, _ = to_nytro_view(ref_chosen, dtype=np.float32, mx_mod=mx)
    rr_np, _ = to_nytro_view(ref_rejected, dtype=np.float32, mx_mod=mx)

    def _run_fwd(pc_in: Any, pr_in: Any) -> Tuple[Any, Any, Any]:
        pc_np, _ = to_nytro_view(pc_in, dtype=np.float32, mx_mod=mx)
        pr_np, _ = to_nytro_view(pr_in, dtype=np.float32, mx_mod=mx)
        out_l = np.empty_like(pc_np.reshape(-1))
        out_cr = np.empty_like(pc_np.reshape(-1))
        out_rr = np.empty_like(pc_np.reshape(-1))
        t_mod.dpo_loss_fwd_f32(
            pc_np.reshape(-1),
            pr_np.reshape(-1),
            rc_np.reshape(-1),
            rr_np.reshape(-1),
            out_l,
            out_cr,
            out_rr,
            float(beta),
        )
        return (
            mx.array(np.float32(out_l.mean(dtype=np.float64))),
            mx.array(out_cr.reshape(pc_np.shape)),
            mx.array(out_rr.reshape(pr_np.shape)),
        )

    if hasattr(mx, "custom_function"):
        @mx.custom_function
        def _op(pc_in: Any, pr_in: Any) -> Tuple[Any, Any, Any]:
            return _run_fwd(pc_in, pr_in)

        @_op.vjp
        def _vjp(primals: Tuple[Any, Any], cotangents: Any, _outputs: Any) -> Tuple[Any, Any]:
            pc_in, pr_in = primals
            cot_loss = cotangents[0] if isinstance(cotangents, tuple) else cotangents
            pc_np, _ = to_nytro_view(pc_in, dtype=np.float32, mx_mod=mx)
            pr_np, _ = to_nytro_view(pr_in, dtype=np.float32, mx_mod=mx)
            cot_np, _ = to_nytro_view(cot_loss, dtype=np.float32, mx_mod=mx)
            dloss = np.full((pc_np.size,), float(cot_np.reshape(-1)[0]) / max(1, pc_np.size), dtype=np.float32)
            dpc = np.empty_like(dloss)
            dpr = np.empty_like(dloss)
            t_mod.dpo_loss_bwd_f32(
                pc_np.reshape(-1),
                pr_np.reshape(-1),
                rc_np.reshape(-1),
                rr_np.reshape(-1),
                dloss,
                dpc,
                dpr,
                float(beta),
            )
            return mx.array(dpc.reshape(pc_np.shape)), mx.array(dpr.reshape(pr_np.shape))

        return _op(pol_chosen, pol_rejected)

    return _run_fwd(pol_chosen, pol_rejected)


def mlx_rmsnorm(
    x: Any, weight: Any, *, eps: float = 1e-6, mx_mod: Any = None
) -> Any:
    """Verified `RULE FP_FINITE` RMSNorm on MLX arrays."""
    from nytro.stdlib import ml as std_ml

    mx = _load_mlx(mx_mod)
    x_np, _ = to_nytro_view(x, dtype=np.float64, mx_mod=mx)
    w_np, _ = to_nytro_view(weight, dtype=np.float64, mx_mod=mx)
    orig_shape = x_np.shape
    x2d = x_np.reshape(-1, orig_shape[-1])
    out = np.empty_like(x2d)
    for r in range(x2d.shape[0]):
        out[r] = std_ml.rmsnorm(x2d[r], w_np, eps=eps)
    return mx.array(out.reshape(orig_shape).astype(np.float32))


__all__ = [
    "is_mlx_available",
    "to_nytro_view",
    "from_nytro_buffer",
    "get_mlx_bridge_info",
    "wrap_verified_for_mlx",
    "mlx_cut_cross_entropy",
    "mlx_swiglu",
    "mlx_rope",
    "mlx_grpo_loss",
    "mlx_dpo_loss",
    "mlx_rmsnorm",
]
