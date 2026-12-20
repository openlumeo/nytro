#!/usr/bin/env python3
"""PyRattle v0.19.0 (Priority #17 / Option 3): Live PyTorch 2.x Integration Suite.

Verifies `pyrattle.torch_bridge` against a REAL PyTorch 2.x installation:
  Gate 1: `torch.library.custom_op` + `pyrattle-check` No-Proof-No-Op + `torch.library.opcheck`
          on all 4 formally-verified forward+backward Transformer ops (RMSNorm, GELU, LogSoftmax,
          Causal FlashAttention-2) with zero-copy DLPack interop.
  Gate 2: Official `torch.autograd.gradcheck` on all 4 verified autograd ops (including 2-pass
          SRAM FlashAttention-2 backward!).
  Gate 3: Real `torch.compile(model, fullgraph=True)` (ZERO graph breaks in forward & backward!)
          + live 30-step `torch.optim.Adam` Transformer training loop (loss drop >90%, 100% acc).
  Gate 4: Live No-Proof-No-Op rejection of unverified modules & forged `.pyrcert` certificates.
  Gate 5: Live PyRattle Verified (Metal GPU / C11) vs Native PyTorch benchmarks.

Run with:
  .venv_torch/bin/python benchmarks/test_v17_pytorch_live.py --require-torch [--require-gpu]
"""

from __future__ import annotations

import argparse
import math
import os
import platform
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any, Dict, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))


def _build_verified_module(
    src_py: Path, out_dir: str, backend: str
) -> Tuple[Any, str, str]:
    import pyrattle

    cli = pyrattle._bin_path("pyrattle")
    rt = pyrattle._runtime_lib_path()
    cmd = [cli, "build", str(src_py), "--out-dir", out_dir, "--backend", backend, "--runtime-lib", rt]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"build failed ({src_py.name}, {backend}):\n{proc.stdout}\n{proc.stderr}")

    import importlib.machinery
    import importlib.util

    mod_name = src_py.stem.replace("-", "_")
    so_path = os.path.join(out_dir, f"{mod_name}.abi3.so")
    cert_path = os.path.join(out_dir, f"{mod_name}.pyrcert")
    pyvir_path = os.path.join(out_dir, f"{mod_name}.pyvir")
    loader = importlib.machinery.ExtensionFileLoader(mod_name, so_path)
    spec = importlib.util.spec_from_loader(mod_name, loader)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod, cert_path, pyvir_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Live PyTorch 2.x verification for pyrattle.torch_bridge")
    parser.add_argument("--require-torch", action="store_true", help="Fail if PyTorch is not installed")
    parser.add_argument("--require-gpu", action="store_true", help="Require live Apple Silicon Metal GPU execution")
    parser.add_argument("--backend", default=None, choices=["c", "metal"], help="Override PyRattle backend")
    args = parser.parse_args()

    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except ImportError:
        if args.require_torch:
            raise
        print("[SKIP] PyTorch not installed in this Python interpreter (pass --require-torch in .venv_torch).")
        return

    import pyrattle
    from pyrattle.torch_bridge import register_custom_op, register_transformer_ops

    # Pick Metal on Apple Silicon macOS unless explicitly overridden
    backend = args.backend
    if backend is None:
        backend = "metal" if (platform.system() == "Darwin" and platform.machine() == "arm64") else "c"

    print(
        f"=== PyRattle v0.19.0 (Priority #17 / Option 3): Live PyTorch {torch.__version__} Integration "
        f"(backend={backend}) ==="
    )

    with tempfile.TemporaryDirectory(prefix="pyrattle_v17_torch_") as tmp:
        ag_dir = os.path.join(tmp, "ag")
        fw_dir = os.path.join(tmp, "fw")
        os.makedirs(ag_dir, exist_ok=True)
        os.makedirs(fw_dir, exist_ok=True)

        ag_mod, ag_cert, ag_pyvir = _build_verified_module(
            ROOT / "examples" / "ml_autograd.py", ag_dir, backend
        )
        fw_mod, fw_cert, fw_pyvir = _build_verified_module(
            ROOT / "examples" / "ml_flash_attention.py", fw_dir, backend
        )

        # Verify Metal availability if --require-gpu
        if args.require_gpu:
            assert backend == "metal", "--require-gpu requires --backend metal"
            assert hasattr(ag_mod, "__pyrattle_metal_info__"), "Missing __pyrattle_metal_info__"
            info = ag_mod.__pyrattle_metal_info__()
            assert info.get("available", False), f"Metal GPU unavailable: {info}"
            print(f"  [GPU] Live Apple Metal device: {info.get('device')} ({len(info.get('gpu_kernels', []))} autograd GPU kernels)")

        # =====================================================================
        # Gate 1: Register all 4 verified ops + `torch.library.opcheck` + Parity
        # =====================================================================
        print("[Gate 1/5] `torch.library.custom_op` + `pyrattle-check` + `torch.library.opcheck`...")
        specs = register_transformer_ops(
            ag_mod,
            fw_mod,
            namespace="pyrattle_v17",
            torch_mod=torch,
            cert_paths={"autograd": (ag_cert, ag_pyvir), "fwd": (fw_cert, fw_pyvir)},
        )
        assert set(specs.keys()) == {"rmsnorm_2d", "gelu_tanh", "log_softmax_2d", "flash_attn_causal"}
        for name, sp in specs.items():
            assert sp.has_fake and sp.has_autograd and len(sp.pyvir_sha256) == 64

        torch.manual_seed(1701)
        x2d = torch.randn(16, 64, dtype=torch.float32, requires_grad=True)
        w1d = torch.randn(64, dtype=torch.float32, requires_grad=True)

        # 1a. Forward parity vs native PyTorch
        rn_out, rn_rstd = torch.ops.pyrattle_v17.rmsnorm_2d(x2d, w1d, 1e-5)
        ref_rstd = torch.rsqrt((x2d.detach() ** 2).mean(dim=-1) + 1e-5)
        ref_rn = x2d.detach() * ref_rstd.unsqueeze(-1) * w1d.detach()
        err_rn = float((rn_out.detach() - ref_rn).abs().max().item())
        assert err_rn < 1e-4, f"rmsnorm parity err={err_rn}"

        gelu_out = torch.ops.pyrattle_v17.gelu_tanh(x2d)
        ref_gelu = F.gelu(x2d.detach(), approximate="tanh")
        err_gelu = float((gelu_out.detach() - ref_gelu).abs().max().item())
        assert err_gelu < 1e-4, f"gelu parity err={err_gelu}"

        lsm_out = torch.ops.pyrattle_v17.log_softmax_2d(x2d)
        ref_lsm = F.log_softmax(x2d.detach(), dim=-1)
        err_lsm = float((lsm_out.detach() - ref_lsm).abs().max().item())
        assert err_lsm < 1e-4, f"log_softmax parity err={err_lsm}"

        q = (torch.randn(4, 32, 32, dtype=torch.float32) * 0.5).requires_grad_(True)
        k = (torch.randn(4, 32, 32, dtype=torch.float32) * 0.5).requires_grad_(True)
        v = (torch.randn(4, 32, 32, dtype=torch.float32) * 0.5).requires_grad_(True)
        scale = 1.0 / math.sqrt(32)
        fa_out, _fa_lse = torch.ops.pyrattle_v17.flash_attn_causal(q, k, v, scale)
        ref_fa = F.scaled_dot_product_attention(
            q.detach().unsqueeze(0), k.detach().unsqueeze(0), v.detach().unsqueeze(0), is_causal=True, scale=scale
        ).squeeze(0)
        err_fa = float((fa_out.detach() - ref_fa).abs().max().item())
        assert err_fa < 2e-4, f"flash_attn parity err={err_fa}"

        # 1b. Official PyTorch `torch.library.opcheck` on ALL 4 ops!
        # Checks: schema, FakeTensor meta tracing, autograd registration, AOTAutograd static/dynamic dispatch!
        opcheck_tests = (
            "test_schema",
            "test_autograd_registration",
            "test_faketensor",
            "test_aot_dispatch_static",
            "test_aot_dispatch_dynamic",
        )
        torch.library.opcheck(torch.ops.pyrattle_v17.rmsnorm_2d, (x2d, w1d, 1e-5), test_utils=opcheck_tests)
        torch.library.opcheck(torch.ops.pyrattle_v17.gelu_tanh, (x2d,), test_utils=opcheck_tests)
        torch.library.opcheck(torch.ops.pyrattle_v17.log_softmax_2d, (x2d,), test_utils=opcheck_tests)
        torch.library.opcheck(torch.ops.pyrattle_v17.flash_attn_causal, (q, k, v, scale), test_utils=opcheck_tests)

        print(
            f"  PASS: 4/4 ops passed `torch.library.opcheck` (5 checks each) | "
            f"fwd max_err: rms={err_rn:.2e}, gelu={err_gelu:.2e}, lsm={err_lsm:.2e}, fa2={err_fa:.2e}"
        )

        # =====================================================================
        # Gate 2: Official `torch.autograd.gradcheck` on ALL 4 Verified Ops
        # =====================================================================
        print("[Gate 2/5] Official `torch.autograd.gradcheck` on all 4 verified autograd ops...")
        torch.manual_seed(1702)
        gx = (torch.randn(5, 8, dtype=torch.float32) * 0.7).requires_grad_(True)
        gw = (torch.randn(8, dtype=torch.float32) * 0.7).requires_grad_(True)

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Input #.*not a double precision")
            assert torch.autograd.gradcheck(
                lambda a, b: torch.ops.pyrattle_v17.rmsnorm_2d(a, b, 1e-5)[0],
                (gx, gw),
                eps=2e-3,
                atol=1e-2,
                rtol=2e-2,
                nondet_tol=1e-4,
                check_grad_dtypes=False,
            ), "gradcheck failed on rmsnorm_2d"

            assert torch.autograd.gradcheck(
                lambda a: torch.ops.pyrattle_v17.gelu_tanh(a),
                (gx,),
                eps=2e-3,
                atol=1e-2,
                rtol=2e-2,
                nondet_tol=1e-4,
                check_grad_dtypes=False,
            ), "gradcheck failed on gelu_tanh"

            assert torch.autograd.gradcheck(
                lambda a: torch.ops.pyrattle_v17.log_softmax_2d(a),
                (gx,),
                eps=2e-3,
                atol=1e-2,
                rtol=2e-2,
                nondet_tol=1e-4,
                check_grad_dtypes=False,
            ), "gradcheck failed on log_softmax_2d"

            gq = (torch.randn(2, 6, 8, dtype=torch.float32) * 0.5).requires_grad_(True)
            gk = (torch.randn(2, 6, 8, dtype=torch.float32) * 0.5).requires_grad_(True)
            gv = (torch.randn(2, 6, 8, dtype=torch.float32) * 0.5).requires_grad_(True)
            gscale = 1.0 / math.sqrt(8)
            assert torch.autograd.gradcheck(
                lambda qq, kk, vv: torch.ops.pyrattle_v17.flash_attn_causal(qq, kk, vv, gscale)[0],
                (gq, gk, gv),
                eps=2e-3,
                atol=1e-2,
                rtol=2e-2,
                nondet_tol=1e-4,
                check_grad_dtypes=False,
            ), "gradcheck failed on flash_attn_causal"

        # Also check exact analytical gradient parity vs PyTorch native autograd (< 2e-4)
        q2 = q.detach().clone().requires_grad_(True)
        k2 = k.detach().clone().requires_grad_(True)
        v2 = v.detach().clone().requires_grad_(True)
        do = torch.randn_like(q2)
        fa_o2, _ = torch.ops.pyrattle_v17.flash_attn_causal(q2, k2, v2, scale)
        fa_o2.backward(do)

        q3 = q.detach().clone().requires_grad_(True)
        k3 = k.detach().clone().requires_grad_(True)
        v3 = v.detach().clone().requires_grad_(True)
        ref_o3 = F.scaled_dot_product_attention(
            q3.unsqueeze(0), k3.unsqueeze(0), v3.unsqueeze(0), is_causal=True, scale=scale
        ).squeeze(0)
        ref_o3.backward(do)

        fa_bwd_err = max(
            float((q2.grad - q3.grad).abs().max().item()),
            float((k2.grad - k3.grad).abs().max().item()),
            float((v2.grad - v3.grad).abs().max().item()),
        )
        assert fa_bwd_err < 2e-4, f"FA2 analytical grad mismatch: {fa_bwd_err}"
        print(
            f"  PASS: 4/4 ops passed official `torch.autograd.gradcheck` | "
            f"FA2 analytical dQ/dK/dV max_err={fa_bwd_err:.2e}"
        )

        # =====================================================================
        # Gate 3: `torch.compile(model, fullgraph=True)` — ZERO Graph Breaks!
        # =====================================================================
        print("[Gate 3/5] Live `torch.compile(model, fullgraph=True)` (ZERO graph breaks) + Adam training...")

        class VerifiedPyTorchTransformer(nn.Module):
            def __init__(self, vocab: int = 32, d_model: int = 32, n_heads: int = 4) -> None:
                super().__init__()
                self.d_model = d_model
                self.n_heads = n_heads
                self.head_dim = d_model // n_heads
                self.scale = 1.0 / math.sqrt(self.head_dim)
                self.emb = nn.Embedding(vocab, d_model)
                self.norm1_w = nn.Parameter(torch.ones(d_model))
                self.wq = nn.Linear(d_model, d_model, bias=False)
                self.wk = nn.Linear(d_model, d_model, bias=False)
                self.wv = nn.Linear(d_model, d_model, bias=False)
                self.wo = nn.Linear(d_model, d_model, bias=False)
                self.norm2_w = nn.Parameter(torch.ones(d_model))
                self.w1 = nn.Linear(d_model, d_model * 2, bias=False)
                self.w2 = nn.Linear(d_model * 2, d_model, bias=False)
                self.lm_head = nn.Linear(d_model, vocab, bias=False)

            def forward(self, idx: torch.Tensor) -> torch.Tensor:
                t_len = idx.shape[0]
                x = self.emb(idx)  # [T, D]
                h, _ = torch.ops.pyrattle_v17.rmsnorm_2d(x, self.norm1_w, 1e-5)
                q_h = self.wq(h).view(t_len, self.n_heads, self.head_dim).transpose(0, 1).contiguous()
                k_h = self.wk(h).view(t_len, self.n_heads, self.head_dim).transpose(0, 1).contiguous()
                v_h = self.wv(h).view(t_len, self.n_heads, self.head_dim).transpose(0, 1).contiguous()
                attn, _ = torch.ops.pyrattle_v17.flash_attn_causal(q_h, k_h, v_h, self.scale)
                attn_2d = attn.transpose(0, 1).contiguous().view(t_len, self.d_model)
                x = x + self.wo(attn_2d)
                h2, _ = torch.ops.pyrattle_v17.rmsnorm_2d(x, self.norm2_w, 1e-5)
                ff = self.w2(torch.ops.pyrattle_v17.gelu_tanh(self.w1(h2)))
                x = x + ff
                logits = self.lm_head(x)
                return torch.ops.pyrattle_v17.log_softmax_2d(logits)

        torch.manual_seed(1703)
        model = VerifiedPyTorchTransformer(vocab=32, d_model=32, n_heads=4)
        tokens = torch.tensor([1, 5, 9, 13, 17, 21, 25, 29, 2, 6, 10, 14, 18, 22, 26, 30], dtype=torch.long)
        targets = torch.tensor([5, 9, 13, 17, 21, 25, 29, 2, 6, 10, 14, 18, 22, 26, 30, 1], dtype=torch.long)

        # Eager reference before compile
        with torch.no_grad():
            eager_out = model(tokens).clone()

        # Compile with `fullgraph=True`: FAILS IMMEDIATELY if even 1 graph break exists!
        compiled = torch.compile(model, fullgraph=True, backend="aot_eager")
        with torch.no_grad():
            comp_out = compiled(tokens)
        comp_err = float((eager_out - comp_out).abs().max().item())
        assert comp_err < 1e-5, f"compiled vs eager mismatch: {comp_err}"

        # Also inspect dynamo explain to prove graph_break_count == 0!
        explanation = torch._dynamo.explain(model)(tokens)
        assert explanation.graph_break_count == 0, f"Unexpected graph breaks: {explanation}"

        opt = torch.optim.Adam(model.parameters(), lr=3e-2)
        losses = []
        t0 = time.perf_counter()
        for _step in range(30):
            opt.zero_grad()
            log_probs = compiled(tokens)
            loss = F.nll_loss(log_probs, targets)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        train_dt = time.perf_counter() - t0

        with torch.no_grad():
            preds = compiled(tokens).argmax(dim=-1)
            acc = float((preds == targets).float().mean().item())

        drop_pct = (1.0 - losses[-1] / losses[0]) * 100.0
        assert drop_pct > 90.0, f"Expected >90% loss drop, got {drop_pct:.1f}% ({losses[0]:.3f}->{losses[-1]:.3f})"
        assert acc == 1.0, f"Expected 100% accuracy, got {acc*100:.1f}%"
        print(
            f"  PASS: `torch.compile(fullgraph=True)` graph_breaks=0 | eager_vs_compiled={comp_err:.2e} | "
            f"30 Adam steps in {train_dt:.2f}s: NLL {losses[0]:.3f} -> {losses[-1]:.4f} ({drop_pct:.1f}% drop, acc=100%)"
        )

        # =====================================================================
        # Gate 4: Live No-Proof-No-Op Enforcement in Real PyTorch
        # =====================================================================
        print("[Gate 4/5] Live No-Proof-No-Op enforcement (unverified module + tampered `.pyrcert`)...")

        class _UnverifiedModule:
            pass

        rejected_unverified = False
        try:
            register_custom_op(
                "pyrattle_v17::unverified_op",
                _UnverifiedModule(),
                lambda x: x,
                schema="(Tensor x) -> Tensor",
                torch_mod=torch,
            )
        except ValueError as e:
            rejected_unverified = "__pyrattle_manifest__" in str(e)
        assert rejected_unverified, "Failed to reject unverified module"

        forged_cert = os.path.join(tmp, "forged.pyrcert")
        raw_cert = open(ag_cert, "r", encoding="utf-8").read()
        open(forged_cert, "w", encoding="utf-8").write(raw_cert.replace("RULE ", "RULE FORGED_", 1))
        rejected_forged = False
        try:
            register_custom_op(
                "pyrattle_v17::forged_op",
                ag_mod,
                lambda x: x,
                schema="(Tensor x) -> Tensor",
                cert_path=forged_cert,
                pyvir_path=ag_pyvir,
                torch_mod=torch,
            )
        except ValueError as e:
            rejected_forged = "pyrattle-check" in str(e) or "SHA-256" in str(e)
        assert rejected_forged, "Failed to reject tampered certificate"
        print("  PASS: Unverified module AND forged `.pyrcert` blocked before `torch.library` registration")

        # =====================================================================
        # Gate 5: Live Benchmark — PyRattle Verified vs Native PyTorch
        # =====================================================================
        print(f"[Gate 5/5] Live Benchmark: PyRattle Verified ({backend}) vs Native PyTorch CPU...")

        def _bench(fn, warmup: int = 3, iters: int = 10) -> float:
            for _ in range(warmup):
                fn()
            t_start = time.perf_counter()
            for _ in range(iters):
                fn()
            return (time.perf_counter() - t_start) * 1000.0 / iters

        bx = torch.randn(1024, 4096, dtype=torch.float32)
        bw = torch.randn(4096, dtype=torch.float32)
        t_pyr_rms = _bench(lambda: torch.ops.pyrattle_v17.rmsnorm_2d(bx, bw, 1e-5))
        t_pt_rms = _bench(lambda: bx * torch.rsqrt((bx * bx).mean(dim=-1, keepdim=True) + 1e-5) * bw)

        t_pyr_gelu = _bench(lambda: torch.ops.pyrattle_v17.gelu_tanh(bx))
        t_pt_gelu = _bench(lambda: F.gelu(bx, approximate="tanh"))

        blx = torch.randn(512, 4096, dtype=torch.float32)
        t_pyr_lsm = _bench(lambda: torch.ops.pyrattle_v17.log_softmax_2d(blx))
        t_pt_lsm = _bench(lambda: F.log_softmax(blx, dim=-1))

        bq = torch.randn(12, 512, 64, dtype=torch.float32)
        bk = torch.randn(12, 512, 64, dtype=torch.float32)
        bv = torch.randn(12, 512, 64, dtype=torch.float32)
        bsc = 1.0 / math.sqrt(64)
        t_pyr_fa = _bench(lambda: torch.ops.pyrattle_v17.flash_attn_causal(bq, bk, bv, bsc), warmup=2, iters=6)
        t_pt_fa = _bench(
            lambda: F.scaled_dot_product_attention(
                bq.unsqueeze(0), bk.unsqueeze(0), bv.unsqueeze(0), is_causal=True, scale=bsc
            ),
            warmup=2,
            iters=6,
        )

        # Forward + Backward FlashAttention-2 benchmark
        def _fa_fwd_bwd_pyr():
            qq = bq.detach().clone().requires_grad_(True)
            kk = bk.detach().clone().requires_grad_(True)
            vv = bv.detach().clone().requires_grad_(True)
            o, _ = torch.ops.pyrattle_v17.flash_attn_causal(qq, kk, vv, bsc)
            o.sum().backward()

        def _fa_fwd_bwd_pt():
            qq = bq.detach().clone().requires_grad_(True)
            kk = bk.detach().clone().requires_grad_(True)
            vv = bv.detach().clone().requires_grad_(True)
            o = F.scaled_dot_product_attention(
                qq.unsqueeze(0), kk.unsqueeze(0), vv.unsqueeze(0), is_causal=True, scale=bsc
            )
            o.sum().backward()

        t_pyr_fab = _bench(_fa_fwd_bwd_pyr, warmup=2, iters=5)
        t_pt_fab = _bench(_fa_fwd_bwd_pt, warmup=2, iters=5)

        print(
            f"  RMSNorm [1024,4096]:       PyRattle({backend})={t_pyr_rms:6.2f} ms vs PyTorch CPU={t_pt_rms:6.2f} ms ({t_pt_rms/t_pyr_rms:.2f}x)\n"
            f"  GELU    [1024,4096]:       PyRattle({backend})={t_pyr_gelu:6.2f} ms vs PyTorch CPU={t_pt_gelu:6.2f} ms ({t_pt_gelu/t_pyr_gelu:.2f}x)\n"
            f"  LogSoft [512,4096]:        PyRattle({backend})={t_pyr_lsm:6.2f} ms vs PyTorch CPU={t_pt_lsm:6.2f} ms ({t_pt_lsm/t_pyr_lsm:.2f}x)\n"
            f"  FA2 Fwd [12,512,64]:       PyRattle({backend})={t_pyr_fa:6.2f} ms vs PyTorch CPU={t_pt_fa:6.2f} ms ({t_pt_fa/t_pyr_fa:.2f}x)\n"
            f"  FA2 Fwd+Bwd [12,512,64]:   PyRattle({backend})={t_pyr_fab:6.2f} ms vs PyTorch CPU={t_pt_fab:6.2f} ms ({t_pt_fab/t_pyr_fab:.2f}x)"
        )
        if args.require_gpu:
            ag_tel = ag_mod.__pyrattle_metal_info__()
            fw_tel = fw_mod.__pyrattle_metal_info__()
            total_disp = ag_tel["dispatches"] + fw_tel["dispatches"]
            assert total_disp > 50, f"Expected live Metal GPU dispatches, got {total_disp}"
            print(
                f"  [GPU Telemetry] total_metal_dispatches={total_disp} "
                f"(autograd={ag_tel['dispatches']}, fwd={fw_tel['dispatches']}, "
                f"zero_copy_binds={ag_tel['zero_copy_binds'] + fw_tel['zero_copy_binds']})"
            )

    print("ALL 5 PRIORITY #17 LIVE PYTORCH INTEGRATION GATES PASSED!")


if __name__ == "__main__":
    main()
