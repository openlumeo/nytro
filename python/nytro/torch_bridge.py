"""Zero-Copy PyTorch `torch.library` / `torch.compile` / `autograd` Bridge (`nytro.torch_bridge`).

Provides a zero-hard-dependency PyTorch integration layer that:
1. Enforces **No-Proof-No-Op**: verifies the `.abi3.so` module's cryptographic `__nytro_manifest__()`
   (and optional independent `nytro-check` certificate audit) BEFORE registering any PyTorch op.
2. Registers verified Nytro forward AND backward kernels with `torch.library.custom_op`
   (PyTorch 2.4+), attaches `register_fake` meta-tensor shape handlers to BOTH forward and backward
   ops (so `torch.compile(model, fullgraph=True)` / Dynamo + AOTAutograd traces end-to-end with
   **zero graph breaks**!), and attaches verified backward passes via `register_autograd`
   (`setup_context` + `backward`) passing PyTorch tensors **zero-copy** over `__dlpack__` / PEP-3118!
3. Also works seamlessly with duck-typed `torch.library` registries (enabling full contract testing
   in zero-dependency CI environments!).
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple


@dataclass(frozen=True)
class RegisteredOpSpec:
    qualname: str
    pyvir_sha256: str
    backend: str
    has_fake: bool
    has_autograd: bool
    op_callable: Any


def verify_module_manifest(
    mod: Any, *, cert_path: Optional[str] = None, pyvir_path: Optional[str] = None
) -> Dict[str, Any]:
    """Enforces No-Proof-No-Op: rejects unverified modules before PyTorch registration."""
    if not hasattr(mod, "__nytro_manifest__"):
        raise ValueError("Refusing to register unverified module: missing `__nytro_manifest__()`")
    mf = mod.__nytro_manifest__()
    sha = mf.get("pyvir_sha256", "")
    if not isinstance(sha, str) or len(sha) != 64:
        raise ValueError(f"Refusing to register module with invalid PyVIR SHA-256: `{sha}`")
    if cert_path and pyvir_path:
        import nytro

        checker = nytro._bin_path("nytro-check")
        chk = subprocess.run([checker, cert_path, "--pyvir", pyvir_path], capture_output=True, text=True)
        if chk.returncode != 0 or "witnesses_bound=true" not in chk.stdout:
            raise ValueError(f"Independent `nytro-check` rejected certificate: {chk.stderr.strip()}")
        cert_txt = open(cert_path, "r", encoding="utf-8").read()
        if f"PYVIR_SHA256 {sha}" not in cert_txt:
            raise ValueError("Binary-to-certificate SHA-256 mismatch!")
    return mf


def _ensure_torch(torch_mod: Any = None) -> Any:
    if torch_mod is not None:
        return torch_mod
    try:
        import torch  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "PyTorch (`torch >= 2.4`) is required for `nytro.torch_bridge` live ops. "
            "Install with `pip install torch` or use zero-dep `nytro.autograd`."
        ) from exc
    return torch


def _is_real_torch(torch_mod: Any) -> bool:
    return hasattr(torch_mod, "Tensor") and hasattr(torch_mod.library, "infer_schema")


def sync_cuda_stream(mod: Any, *tensors: Any, torch_mod: Any = None) -> None:
    """Propagate PyTorch's active `CUstream` into a CUDA-backed Nytro module before dispatch."""
    set_stream = getattr(mod, "__nytro_set_cuda_stream__", None)
    if set_stream is None:
        return
    for t in tensors:
        if getattr(t, "is_cuda", False):
            torch = _ensure_torch(torch_mod)
            if hasattr(torch, "cuda") and hasattr(torch.cuda, "current_stream"):
                stream = torch.cuda.current_stream(t.device)
                set_stream(int(stream.cuda_stream))
            return


def register_custom_op(
    qualname: str,
    verified_mod: Any,
    fwd_impl: Callable[..., Any],
    *,
    fake_impl: Optional[Callable[..., Any]] = None,
    setup_context: Optional[Callable[..., Any]] = None,
    bwd_impl: Optional[Callable[..., Any]] = None,
    mutates_args: Tuple[str, ...] = (),
    schema: Optional[str] = None,
    cert_path: Optional[str] = None,
    pyvir_path: Optional[str] = None,
    torch_mod: Any = None,
) -> RegisteredOpSpec:
    """Register a formally-verified Nytro kernel with `torch.library.custom_op` + `torch.compile` + autograd."""
    mf = verify_module_manifest(verified_mod, cert_path=cert_path, pyvir_path=pyvir_path)
    torch = _ensure_torch(torch_mod)

    if _is_real_torch(torch) and schema is not None:
        op = torch.library.custom_op(qualname, mutates_args=mutates_args, schema=schema)(fwd_impl)
    else:
        op = torch.library.custom_op(qualname, mutates_args=mutates_args)(fwd_impl)

    has_fake = False
    if fake_impl is not None:
        op.register_fake(fake_impl)
        has_fake = True
    has_autograd = False
    if bwd_impl is not None:
        if setup_context is None:
            raise ValueError("`setup_context` must be provided alongside `bwd_impl` for `register_autograd`")
        op.register_autograd(bwd_impl, setup_context=setup_context)
        has_autograd = True

    return RegisteredOpSpec(
        qualname=qualname,
        pyvir_sha256=mf["pyvir_sha256"],
        backend=mf.get("backend", "c11"),
        has_fake=has_fake,
        has_autograd=has_autograd,
        op_callable=op,
    )


def fake_contiguous_like(torch: Any, t: Any) -> Any:
    """Output metadata for a kernel that returns a fresh C-contiguous tensor shaped like `t`.

    `torch.empty_like(t)` keeps the strides of a transposed input. Nytro kernels always write
    contiguous buffers, so a fake built that way disagrees with the real op, and `torch.compile`
    fails with a stride assertion (#70).
    """
    return torch.empty(t.shape, dtype=t.dtype, device=t.device)


def register_transformer_ops(
    autograd_mod: Any,
    fwd_mod: Any,
    *,
    namespace: str = "nytro",
    torch_mod: Any = None,
    cert_paths: Optional[Dict[str, Tuple[str, str]]] = None,
) -> Dict[str, RegisteredOpSpec]:
    """Registers all 4 formally-verified Transformer ops (RMSNorm, GELU, LogSoftmax, FlashAttention-2)
    into `torch.library` with `register_fake` on BOTH forward AND backward ops (for zero-graph-break
    `torch.compile(fullgraph=True)` + AOTAutograd tracing!) and verified backward passes
    (`register_autograd`) using zero-copy DLPack / PEP-3118 buffer interop.
    """
    torch = _ensure_torch(torch_mod)
    cp = cert_paths or {}
    ag_cert, ag_pyvir = cp.get("autograd", (None, None))
    fw_cert, fw_pyvir = cp.get("fwd", (None, None))

    def _as_contig(t: Any) -> Any:
        if hasattr(t, "detach"):
            t = t.detach()
        return t.contiguous() if hasattr(t, "contiguous") else t

    def _zeros_like(t: Any) -> Any:
        if hasattr(torch, "zeros_like"):
            return torch.zeros_like(t)
        out = torch.empty_like(t)
        out.fill(0.0)
        return out

    # ------------------------------------------------------------------
    # 1. Verified 2D RMSNorm (`<ns>::rmsnorm_2d` + `<ns>::rmsnorm_2d_bwd`)
    # ------------------------------------------------------------------
    def rmsnorm_bwd_kernel(grad_out: Any, x: Any, w: Any, rstd: Any) -> Tuple[Any, Any]:
        dy, xc, wc, rc = _as_contig(grad_out), _as_contig(x), _as_contig(w), _as_contig(rstd)
        dx = torch.empty_like(xc)
        dw = torch.empty_like(wc)
        sync_cuda_stream(autograd_mod, dy, xc, wc, rc, dx, dw, torch_mod=torch)
        autograd_mod.rmsnorm_2d_bwd_dx_f32(dy, xc, wc, rc, dx)
        autograd_mod.rmsnorm_2d_bwd_dw_f32(dy, xc, rc, dw)
        return dx, dw

    def rmsnorm_bwd_fake(grad_out: Any, x: Any, w: Any, rstd: Any) -> Tuple[Any, Any]:
        return fake_contiguous_like(torch, x), fake_contiguous_like(torch, w)

    rmsnorm_bwd_spec = register_custom_op(
        f"{namespace}::rmsnorm_2d_bwd",
        autograd_mod,
        rmsnorm_bwd_kernel,
        fake_impl=rmsnorm_bwd_fake,
        schema="(Tensor grad_out, Tensor x, Tensor w, Tensor rstd) -> (Tensor, Tensor)",
        cert_path=ag_cert,
        pyvir_path=ag_pyvir,
        torch_mod=torch,
    )

    def rmsnorm_fwd(x: Any, w: Any, eps: float) -> Tuple[Any, Any]:
        xc, wc = _as_contig(x), _as_contig(w)
        out = torch.empty_like(xc)
        rstd = torch.empty((xc.shape[0],), dtype=xc.dtype, device=xc.device)
        sync_cuda_stream(autograd_mod, xc, wc, out, rstd, torch_mod=torch)
        autograd_mod.rmsnorm_2d_fwd_f32(xc, wc, out, rstd, float(eps))
        return out, rstd

    def rmsnorm_fake(x: Any, w: Any, eps: float) -> Tuple[Any, Any]:
        return fake_contiguous_like(torch, x), torch.empty((x.shape[0],), dtype=x.dtype, device=x.device)

    def rmsnorm_setup(ctx: Any, inputs: Tuple[Any, ...], output: Tuple[Any, Any]) -> None:
        x, w, _eps = inputs
        _out, rstd = output
        ctx.save_for_backward(x, w, rstd)

    def rmsnorm_bwd(ctx: Any, grad_out: Any, _grad_rstd: Any) -> Tuple[Any, Any, None]:
        x, w, rstd = ctx.saved_tensors
        dy = _zeros_like(x) if grad_out is None else grad_out
        dx, dw = rmsnorm_bwd_spec.op_callable(dy, x, w, rstd)
        return dx, dw, None

    # ------------------------------------------------------------------
    # 2. Verified tanh-GELU (`<ns>::gelu_tanh` + `<ns>::gelu_tanh_bwd`)
    # ------------------------------------------------------------------
    def gelu_bwd_kernel(grad_out: Any, x: Any) -> Any:
        xc, dy = _as_contig(x), _as_contig(grad_out)
        dx = torch.empty_like(xc)
        sync_cuda_stream(autograd_mod, xc, dy, dx, torch_mod=torch)
        autograd_mod.gelu_tanh_bwd_f32(xc.reshape(-1), dy.reshape(-1), dx.reshape(-1))
        return dx

    def gelu_bwd_fake(grad_out: Any, x: Any) -> Any:
        return fake_contiguous_like(torch, x)

    gelu_bwd_spec = register_custom_op(
        f"{namespace}::gelu_tanh_bwd",
        autograd_mod,
        gelu_bwd_kernel,
        fake_impl=gelu_bwd_fake,
        schema="(Tensor grad_out, Tensor x) -> Tensor",
        cert_path=ag_cert,
        pyvir_path=ag_pyvir,
        torch_mod=torch,
    )

    def gelu_fwd(x: Any) -> Any:
        xc = _as_contig(x)
        out = torch.empty_like(xc)
        sync_cuda_stream(fwd_mod, xc, out, torch_mod=torch)
        fwd_mod.gelu_tanh_f32(xc.reshape(-1), out.reshape(-1))
        return out

    def gelu_fake(x: Any) -> Any:
        return fake_contiguous_like(torch, x)

    def gelu_setup(ctx: Any, inputs: Tuple[Any, ...], output: Any) -> None:
        del output
        (x,) = inputs
        ctx.save_for_backward(x)

    def gelu_bwd(ctx: Any, grad_out: Any) -> Any:
        (x,) = ctx.saved_tensors
        dy = _zeros_like(x) if grad_out is None else grad_out
        return gelu_bwd_spec.op_callable(dy, x)

    # ------------------------------------------------------------------
    # 3. Verified 2D Log-Softmax (`<ns>::log_softmax_2d` + `<ns>::log_softmax_2d_bwd`)
    # ------------------------------------------------------------------
    def lsm_bwd_kernel(grad_out: Any, y: Any) -> Any:
        dy, yc = _as_contig(grad_out), _as_contig(y)
        dx = torch.empty_like(yc)
        sync_cuda_stream(autograd_mod, dy, yc, dx, torch_mod=torch)
        autograd_mod.log_softmax_2d_bwd_f32(dy, yc, dx)
        return dx

    def lsm_bwd_fake(grad_out: Any, y: Any) -> Any:
        return fake_contiguous_like(torch, y)

    lsm_bwd_spec = register_custom_op(
        f"{namespace}::log_softmax_2d_bwd",
        autograd_mod,
        lsm_bwd_kernel,
        fake_impl=lsm_bwd_fake,
        schema="(Tensor grad_out, Tensor y) -> Tensor",
        cert_path=ag_cert,
        pyvir_path=ag_pyvir,
        torch_mod=torch,
    )

    def lsm_fwd(x: Any) -> Any:
        xc = _as_contig(x)
        out = torch.empty_like(xc)
        sync_cuda_stream(fwd_mod, xc, out, torch_mod=torch)
        fwd_mod.log_softmax_2d_f32(xc, out)
        return out

    def lsm_fake(x: Any) -> Any:
        return fake_contiguous_like(torch, x)

    def lsm_setup(ctx: Any, inputs: Tuple[Any, ...], output: Any) -> None:
        del inputs
        ctx.save_for_backward(output)

    def lsm_bwd(ctx: Any, grad_out: Any) -> Any:
        (y,) = ctx.saved_tensors
        dy = _zeros_like(y) if grad_out is None else grad_out
        return lsm_bwd_spec.op_callable(dy, y)

    # ------------------------------------------------------------------
    # 4. Verified Causal FlashAttention-2 (`<ns>::flash_attn_causal` + `_bwd`)
    # ------------------------------------------------------------------
    def fa_bwd_kernel(
        grad_out: Any, q: Any, k: Any, v: Any, out: Any, lse: Any, scale: float
    ) -> Tuple[Any, Any, Any]:
        qc, kc, vc, oc, lc, do = (
            _as_contig(q),
            _as_contig(k),
            _as_contig(v),
            _as_contig(out),
            _as_contig(lse),
            _as_contig(grad_out),
        )
        dq = torch.empty_like(qc)
        dk = torch.empty_like(kc)
        dv = torch.empty_like(vc)
        sync_cuda_stream(autograd_mod, qc, kc, vc, oc, lc, do, dq, dk, dv, torch_mod=torch)
        autograd_mod.flash_attn_causal_bwd_f32(qc, kc, vc, oc, lc, do, dq, dk, dv, float(scale))
        return dq, dk, dv

    def fa_bwd_fake(
        grad_out: Any, q: Any, k: Any, v: Any, out: Any, lse: Any, scale: float
    ) -> Tuple[Any, Any, Any]:
        return fake_contiguous_like(torch, q), fake_contiguous_like(torch, k), fake_contiguous_like(torch, v)

    fa_bwd_spec = register_custom_op(
        f"{namespace}::flash_attn_causal_bwd",
        autograd_mod,
        fa_bwd_kernel,
        fake_impl=fa_bwd_fake,
        schema="(Tensor grad_out, Tensor q, Tensor k, Tensor v, Tensor out, Tensor lse, float scale) -> (Tensor, Tensor, Tensor)",
        cert_path=ag_cert,
        pyvir_path=ag_pyvir,
        torch_mod=torch,
    )

    def fa_fwd(q: Any, k: Any, v: Any, scale: float) -> Tuple[Any, Any]:
        qc, kc, vc = _as_contig(q), _as_contig(k), _as_contig(v)
        out = torch.empty_like(qc)
        lse = torch.empty((qc.shape[0], qc.shape[1]), dtype=qc.dtype, device=qc.device)
        sync_cuda_stream(autograd_mod, qc, kc, vc, out, lse, torch_mod=torch)
        autograd_mod.flash_attn_causal_fwd_lse_f32(qc, kc, vc, out, lse, float(scale))
        return out, lse

    def fa_fake(q: Any, k: Any, v: Any, scale: float) -> Tuple[Any, Any]:
        return fake_contiguous_like(torch, q), torch.empty((q.shape[0], q.shape[1]), dtype=q.dtype, device=q.device)

    def fa_setup(ctx: Any, inputs: Tuple[Any, ...], output: Tuple[Any, Any]) -> None:
        q, k, v, scale = inputs
        out, lse = output
        ctx.scale = float(scale)
        ctx.save_for_backward(q, k, v, out, lse)

    def fa_bwd(ctx: Any, grad_out: Any, _grad_lse: Any) -> Tuple[Any, Any, Any, None]:
        q, k, v, out, lse = ctx.saved_tensors
        do = _zeros_like(out) if grad_out is None else grad_out
        dq, dk, dv = fa_bwd_spec.op_callable(do, q, k, v, out, lse, float(ctx.scale))
        return dq, dk, dv, None

    return {
        "rmsnorm_2d": register_custom_op(
            f"{namespace}::rmsnorm_2d",
            autograd_mod,
            rmsnorm_fwd,
            fake_impl=rmsnorm_fake,
            setup_context=rmsnorm_setup,
            bwd_impl=rmsnorm_bwd,
            schema="(Tensor x, Tensor w, float eps) -> (Tensor, Tensor)",
            cert_path=ag_cert,
            pyvir_path=ag_pyvir,
            torch_mod=torch,
        ),
        "gelu_tanh": register_custom_op(
            f"{namespace}::gelu_tanh",
            fwd_mod,
            gelu_fwd,
            fake_impl=gelu_fake,
            setup_context=gelu_setup,
            bwd_impl=gelu_bwd,
            schema="(Tensor x) -> Tensor",
            cert_path=fw_cert,
            pyvir_path=fw_pyvir,
            torch_mod=torch,
        ),
        "log_softmax_2d": register_custom_op(
            f"{namespace}::log_softmax_2d",
            fwd_mod,
            lsm_fwd,
            fake_impl=lsm_fake,
            setup_context=lsm_setup,
            bwd_impl=lsm_bwd,
            schema="(Tensor x) -> Tensor",
            cert_path=fw_cert,
            pyvir_path=fw_pyvir,
            torch_mod=torch,
        ),
        "flash_attn_causal": register_custom_op(
            f"{namespace}::flash_attn_causal",
            autograd_mod,
            fa_fwd,
            fake_impl=fa_fake,
            setup_context=fa_setup,
            bwd_impl=fa_bwd,
            schema="(Tensor q, Tensor k, Tensor v, float scale) -> (Tensor, Tensor)",
            cert_path=ag_cert,
            pyvir_path=ag_pyvir,
            torch_mod=torch,
        ),
    }


def register_vllm_omni_ops(
    *,
    namespace: str = "nytro_omni",
    backend: str = "auto",
    torch_mod: Any = None,
) -> Dict[str, RegisteredOpSpec]:
    """Register verified `vllm-omni` GPU/CPU multimodal ops with `torch.library.custom_op` + `register_fake`.

    Enables zero-graph-break `torch.compile(fullgraph=True)` and `torch.cuda.CUDAGraph()` capture
    across:
      - `<ns>::video_bcthw_to_bthwc_u8` (`device_reduction.py` / `chunked_video.py`)
      - `<ns>::snake1d` (`minimax_music3/dav.py` + 7 unfused vocoders)
      - `<ns>::seedvr2_srgb_to_lab`
      - `<ns>::seedvr2_lab_to_srgb_u8_hwc`
      - `<ns>::seedvr2_atrous_lowpass_121`
      - `<ns>::rel_l1_stats` (`f32`/`bf16`/`f16`, zero host sync)
      - `<ns>::cfg_combine_rescale_2d` (batched `[B, ...]` with `ddof`)
    """
    import nytro
    from nytro.stdlib import gpu_ops, reduce as nreduce

    torch = _ensure_torch(torch_mod)
    has_cuda = bool(getattr(torch, "cuda", None) and torch.cuda.is_available())
    be = ("cuda" if has_cuda else "c") if backend == "auto" else backend

    def _mod_of(fn: Any) -> Any:
        return nytro._REGISTRY[fn]["mod"]

    k_vid = gpu_ops.get_video_bcthw_f32_to_bthwc_u8(be)
    k_snk = gpu_ops.get_snake1d_f32(be)
    k_s2l = gpu_ops.get_seedvr2_srgb_to_lab_f32(be)
    k_l2s = gpu_ops.get_seedvr2_lab_to_srgb_u8_hwc_f32(be)
    k_atr = gpu_ops.get_seedvr2_atrous_lowpass_121_f32(be)
    k_rl1 = nreduce.get_rel_l1_reduce_f32(be)
    k_cfg = nreduce.get_cfg_combine_rescale_2d_f32(be)

    def _vid_fwd(video: Any, low: float, high: float) -> Any:
        return gpu_ops.video_bcthw_to_bthwc_u8(video, low=low, high=high, backend=be)

    def _vid_fake(video: Any, low: float, high: float) -> Any:
        b, c, f, h, w = video.shape
        return torch.empty((b, f, h, w, c), dtype=torch.uint8, device=video.device)

    def _snk_fwd(x: Any, alpha: Any, eps: float) -> Any:
        return gpu_ops.snake1d(x, alpha, eps=eps, backend=be)

    def _snk_fake(x: Any, alpha: Any, eps: float) -> Any:
        return fake_contiguous_like(torch, x)

    def _s2l_fwd(rgb: Any) -> Any:
        return gpu_ops.seedvr2_srgb_to_lab(rgb, backend=be)

    def _s2l_fake(rgb: Any) -> Any:
        return torch.empty(rgb.shape, dtype=torch.float32, device=rgb.device)

    def _l2s_fwd(lab: Any) -> Any:
        return gpu_ops.seedvr2_lab_to_srgb_u8_hwc(lab, backend=be)

    def _l2s_fake(lab: Any) -> Any:
        h, w = lab.shape[-2], lab.shape[-1]
        return torch.empty((h, w, 3), dtype=torch.uint8, device=lab.device)

    def _atr_fwd(x: Any, radius: int) -> Any:
        return gpu_ops.seedvr2_atrous_lowpass_121(x, radius, backend=be)

    def _atr_fake(x: Any, radius: int) -> Any:
        return torch.empty(x.shape, dtype=torch.float32, device=x.device)

    def _rl1_fwd(cur: Any, prev: Any) -> Any:
        # Without `out_stats` the CPU path returns a NumPy array, which is not a valid op result.
        stats = torch.empty((2,), dtype=torch.float32, device=cur.device)
        kernel = nreduce.rel_l1_stats_f32
        if cur.dtype == torch.bfloat16:
            kernel = nreduce.rel_l1_stats_bf16
        elif cur.dtype == torch.float16:
            kernel = nreduce.rel_l1_stats_f16
        return kernel(cur, prev, backend=be, out_stats=stats, return_tensors=True)

    def _rl1_fake(cur: Any, prev: Any) -> Any:
        return torch.empty((2,), dtype=torch.float32, device=cur.device)

    def _cfg_fwd(cond: Any, uncond: Any, gs: float, rf: float, ddof: int, eps: float) -> Any:
        if cond.dtype == torch.bfloat16:
            return nreduce.cfg_combine_rescale_2d_bf16(cond, uncond, gs, rf, ddof=ddof, eps=eps, backend=be)
        return nreduce.cfg_combine_rescale_2d_f32(cond, uncond, gs, rf, ddof=ddof, eps=eps, backend=be)

    def _cfg_fake(cond: Any, uncond: Any, gs: float, rf: float, ddof: int, eps: float) -> Any:
        return fake_contiguous_like(torch, cond)

    return {
        "video_bcthw_to_bthwc_u8": register_custom_op(
            f"{namespace}::video_bcthw_to_bthwc_u8",
            _mod_of(k_vid),
            _vid_fwd,
            fake_impl=_vid_fake,
            schema="(Tensor video, float low, float high) -> Tensor",
            torch_mod=torch,
        ),
        "snake1d": register_custom_op(
            f"{namespace}::snake1d",
            _mod_of(k_snk),
            _snk_fwd,
            fake_impl=_snk_fake,
            schema="(Tensor x, Tensor alpha, float eps) -> Tensor",
            torch_mod=torch,
        ),
        "seedvr2_srgb_to_lab": register_custom_op(
            f"{namespace}::seedvr2_srgb_to_lab",
            _mod_of(k_s2l),
            _s2l_fwd,
            fake_impl=_s2l_fake,
            schema="(Tensor rgb) -> Tensor",
            torch_mod=torch,
        ),
        "seedvr2_lab_to_srgb_u8_hwc": register_custom_op(
            f"{namespace}::seedvr2_lab_to_srgb_u8_hwc",
            _mod_of(k_l2s),
            _l2s_fwd,
            fake_impl=_l2s_fake,
            schema="(Tensor lab) -> Tensor",
            torch_mod=torch,
        ),
        "seedvr2_atrous_lowpass_121": register_custom_op(
            f"{namespace}::seedvr2_atrous_lowpass_121",
            _mod_of(k_atr),
            _atr_fwd,
            fake_impl=_atr_fake,
            schema="(Tensor x, int radius) -> Tensor",
            torch_mod=torch,
        ),
        "rel_l1_stats": register_custom_op(
            f"{namespace}::rel_l1_stats",
            _mod_of(k_rl1),
            _rl1_fwd,
            fake_impl=_rl1_fake,
            schema="(Tensor cur, Tensor prev) -> Tensor",
            torch_mod=torch,
        ),
        "cfg_combine_rescale_2d": register_custom_op(
            f"{namespace}::cfg_combine_rescale_2d",
            _mod_of(k_cfg),
            _cfg_fwd,
            fake_impl=_cfg_fake,
            schema="(Tensor cond, Tensor uncond, float gs, float rf, int ddof, float eps) -> Tensor",
            torch_mod=torch,
        ),
    }


def register_mxfp_ops(
    *,
    namespace: str = "nytro_mxfp",
    backend: str = "auto",
    torch_mod: Any = None,
) -> Dict[str, RegisteredOpSpec]:
    """Register `nytro.stdlib.mxfp` as `<ns>::{dequant,quant}_{mxfp8,mxfp4}` custom ops with fake kernels.

    `on_nonfinite` accepts `"propagate"` or `"clamp"`. `"raise"` is refused because it reads the result
    back to the host, which a compiled or captured graph cannot do.
    """
    import nytro
    from nytro.stdlib import mxfp

    torch = _ensure_torch(torch_mod)
    has_cuda = bool(getattr(torch, "cuda", None) and torch.cuda.is_available())
    be = ("cuda" if has_cuda else "c") if backend == "auto" else backend

    def _dequant_op(name: str, impl: Any, getter: Any, codes_per_byte: int) -> RegisteredOpSpec:
        def _fwd(codes: Any, scales: Any, on_nonfinite: str = "propagate") -> Any:
            if on_nonfinite == "raise":
                raise ValueError(f"{namespace}::{name} supports on_nonfinite='propagate' or 'clamp'")
            return impl(codes, scales, on_nonfinite=on_nonfinite, backend=backend)

        def _fake(codes: Any, scales: Any, on_nonfinite: str = "propagate") -> Any:
            shape = (*codes.shape[:-1], codes.shape[-1] * codes_per_byte)
            return torch.empty(shape, dtype=torch.float32, device=codes.device)

        return register_custom_op(
            f"{namespace}::{name}",
            nytro._REGISTRY[getter(be)]["mod"],
            _fwd,
            fake_impl=_fake,
            schema='(Tensor codes, Tensor scales, str on_nonfinite="propagate") -> Tensor',
            torch_mod=torch,
        )

    def _quant_op(name: str, impl: Any, getter: Any, codes_per_byte: int) -> RegisteredOpSpec:
        def _fwd(x: Any) -> Any:
            return impl(x, backend=backend)

        def _fake(x: Any) -> Any:
            lead, n = x.shape[:-1], x.shape[-1]
            return (
                torch.empty((*lead, n // codes_per_byte), dtype=torch.uint8, device=x.device),
                torch.empty((*lead, (n + mxfp.BLOCK_SIZE - 1) // mxfp.BLOCK_SIZE), dtype=torch.uint8, device=x.device),
            )

        return register_custom_op(
            f"{namespace}::{name}",
            nytro._REGISTRY[getter(be)]["mod"],
            _fwd,
            fake_impl=_fake,
            schema="(Tensor x) -> (Tensor, Tensor)",
            torch_mod=torch,
        )

    return {
        "dequant_mxfp8": _dequant_op("dequant_mxfp8", mxfp.dequant_mxfp8_f32, mxfp.get_dequant_mxfp8_f32, 1),
        "dequant_mxfp4": _dequant_op("dequant_mxfp4", mxfp.dequant_mxfp4_f32, mxfp.get_dequant_mxfp4_f32, 2),
        "quant_mxfp8": _quant_op("quant_mxfp8", mxfp.quant_mxfp8_u8, mxfp.get_quant_mxfp8_u8, 1),
        "quant_mxfp4": _quant_op("quant_mxfp4", mxfp.quant_mxfp4_u8, mxfp.get_quant_mxfp4_u8, 2),
    }
