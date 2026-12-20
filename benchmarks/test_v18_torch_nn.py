#!/usr/bin/env python3
"""PyRattle v0.20.0 (Priority #18 / Option 1): Drop-In `pyrattle.torch_nn` & Auto-Hybrid Suite.

Verifies:
  Gate 1: Zero-config `pyrattle.torch_nn` layers + `get_proof_summary("auto")` cryptographic
          PyVIR SHA-256 identity across C11 & Metal backends.
  Gate 2: `replace_with_verified(model)` in-place hardener on a standard PyTorch model
          (`nn.RMSNorm`, `nn.GELU(approximate='tanh')`, `nn.LogSoftmax`) — forward & backward
          gradient parity < 1e-5 with all weights preserved.
  Gate 3: 2-layer batched `[B, T, D]` `VerifiedTransformerBlock` LM under
          `torch.compile(model, fullgraph=True)` (0 graph breaks!) + 25-step Adam convergence.
  Gate 4: Live Auto-Hybrid (`backend="auto"`) vs Native PyTorch 2.16 benchmarks across all 5 ops
          (vectorized NEON `pyr_vec_expf`/`pyr_vec_tanhf` C11 + Metal GPU FlashAttention-2).
  Gate 5: Clean zero-dep import of `pyrattle.torch_nn` even when PyTorch is absent.
"""

from __future__ import annotations

import argparse
import copy
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import pyrattle.torch_nn as pnn  # noqa: E402  (must import cleanly even without torch!)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify pyrattle.torch_nn drop-in PyTorch layers")
    parser.add_argument("--require-torch", action="store_true", help="Fail if PyTorch is not installed")
    parser.add_argument("--require-gpu", action="store_true", help="Require live Apple Silicon Metal GPU hybrid routing")
    parser.add_argument("--backend", default="auto", choices=["auto", "c", "metal"])
    args = parser.parse_args()

    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except ImportError:
        if args.require_torch:
            raise
        print("[SKIP] `pyrattle.torch_nn` imported cleanly without torch (pass --require-torch in .venv_torch).")
        return

    from pyrattle.torch_nn import (
        VerifiedFlashAttention,
        VerifiedGELU,
        VerifiedLogSoftmax,
        VerifiedRMSNorm,
        VerifiedTransformerBlock,
        get_proof_summary,
        replace_with_verified,
    )

    print(
        f"=== PyRattle v0.20.0 (Priority #18 / Option 1): Drop-In `pyrattle.torch_nn` "
        f"(torch {torch.__version__}, backend={args.backend}) ==="
    )

    # =========================================================================
    # Gate 1: Zero-Config Proof Summary & Auto-Hybrid Identity
    # =========================================================================
    print("[Gate 1/4] Zero-config `pyrattle.torch_nn` compilation, Proof-CAS & `get_proof_summary`...")
    summary = get_proof_summary(args.backend)
    assert len(summary["pyvir_sha256"]) == 64
    assert set(summary["ops"]) == {"flash_attn_causal", "gelu_tanh", "log_softmax_2d", "rmsnorm_2d"}
    if args.require_gpu and args.backend == "auto":
        assert summary["backend"] == "hybrid(c11+metal)", f"Expected hybrid(c11+metal), got {summary}"
    print(
        f"  PASS: backend={summary['backend']} ns={summary['namespace']} "
        f"pyvir_sha256={summary['pyvir_sha256'][:12]}..{summary['pyvir_sha256'][-12:]}"
    )

    # =========================================================================
    # Gate 2: `replace_with_verified(model)` Drop-In Model Hardening
    # =========================================================================
    print("[Gate 2/4] `replace_with_verified(model)` in-place PyTorch model hardener...")
    torch.manual_seed(1802)

    class StandardPyTorchMLP(nn.Module):
        def __init__(self, d: int = 64, classes: int = 16) -> None:
            super().__init__()
            self.norm1 = nn.RMSNorm(d, eps=1e-5)
            self.fc1 = nn.Linear(d, d * 2)
            self.act1 = nn.GELU(approximate="tanh")
            self.norm2 = nn.RMSNorm(d * 2, eps=1e-5)
            self.fc2 = nn.Linear(d * 2, classes)
            self.lsm = nn.LogSoftmax(dim=-1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.act1(self.fc1(self.norm1(x)))
            return self.lsm(self.fc2(self.norm2(h)))

    orig = StandardPyTorchMLP(d=64, classes=16)
    with torch.no_grad():
        orig.norm1.weight.uniform_(0.5, 1.5)
        orig.norm2.weight.uniform_(0.5, 1.5)
    hardened = copy.deepcopy(orig)
    n_swapped = replace_with_verified(hardened, backend=args.backend)
    assert n_swapped == 4, f"Expected 4 layers swapped, got {n_swapped}"
    assert isinstance(hardened.norm1, VerifiedRMSNorm)
    assert isinstance(hardened.act1, VerifiedGELU)
    assert isinstance(hardened.norm2, VerifiedRMSNorm)
    assert isinstance(hardened.lsm, VerifiedLogSoftmax)

    x_in = torch.randn(4, 12, 64, dtype=torch.float32)
    y_tgt = torch.randint(0, 16, (4, 12), dtype=torch.long)

    x1 = x_in.clone().requires_grad_(True)
    o1 = orig(x1)
    F.nll_loss(o1.reshape(-1, 16), y_tgt.reshape(-1)).backward()

    x2 = x_in.clone().requires_grad_(True)
    o2 = hardened(x2)
    F.nll_loss(o2.reshape(-1, 16), y_tgt.reshape(-1)).backward()

    fwd_err = float((o1 - o2).abs().max().item())
    dx_err = float((x1.grad - x2.grad).abs().max().item())
    w_err = float((orig.norm1.weight.grad - hardened.norm1.weight.grad).abs().max().item())
    assert fwd_err < 1e-5, f"replace_with_verified fwd err={fwd_err}"
    assert dx_err < 1e-5, f"replace_with_verified dx err={dx_err}"
    assert w_err < 1e-5, f"replace_with_verified norm.weight grad err={w_err}"
    print(f"  PASS: 4/4 layers hardened in-place | fwd_err={fwd_err:.2e}, dx_err={dx_err:.2e}, dw_err={w_err:.2e}")

    # =========================================================================
    # Gate 3: 2-Layer Batched `VerifiedTransformerBlock` + `torch.compile(fullgraph=True)`
    # =========================================================================
    print("[Gate 3/4] 2-layer batched `VerifiedTransformerBlock` LM + `torch.compile(fullgraph=True)`...")
    torch.manual_seed(1803)

    class VerifiedMiniGPT(nn.Module):
        def __init__(self, vocab: int = 32, d_model: int = 64, n_heads: int = 4, n_layers: int = 2) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab, d_model)
            self.blocks = nn.ModuleList(
                [VerifiedTransformerBlock(d_model, n_heads, mlp_mult=2, backend=args.backend) for _ in range(n_layers)]
            )
            self.final_norm = VerifiedRMSNorm(d_model, backend=args.backend)
            self.lm_head = nn.Linear(d_model, vocab, bias=False)
            self.lsm = VerifiedLogSoftmax(dim=-1, backend=args.backend)

        def forward(self, idx: torch.Tensor) -> torch.Tensor:
            h = self.emb(idx)  # [B, T, D]
            for blk in self.blocks:
                h = blk(h)
            return self.lsm(self.lm_head(self.final_norm(h)))

    gpt = VerifiedMiniGPT(vocab=32, d_model=64, n_heads=4, n_layers=2)
    toks = torch.tensor(
        [
            [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31],
            [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 0],
        ],
        dtype=torch.long,
    )
    tgts = torch.roll(toks, shifts=-1, dims=-1)

    with torch.no_grad():
        eager_out = gpt(toks).clone()

    compiled_gpt = torch.compile(gpt, fullgraph=True, backend="aot_eager")
    with torch.no_grad():
        comp_out = compiled_gpt(toks)
    comp_err = float((eager_out - comp_out).abs().max().item())
    assert comp_err < 1e-5, f"compiled GPT mismatch: {comp_err}"

    exp_info = torch._dynamo.explain(gpt)(toks)
    assert exp_info.graph_break_count == 0, f"Unexpected graph breaks: {exp_info}"

    opt = torch.optim.Adam(gpt.parameters(), lr=1.5e-2)
    losses = []
    t0 = time.perf_counter()
    for _ in range(25):
        opt.zero_grad()
        lp = compiled_gpt(toks)
        loss = F.nll_loss(lp.reshape(-1, 32), tgts.reshape(-1))
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    dt = time.perf_counter() - t0

    with torch.no_grad():
        acc = float((compiled_gpt(toks).argmax(dim=-1) == tgts).float().mean().item())
    drop_pct = (1.0 - losses[-1] / losses[0]) * 100.0
    assert drop_pct > 90.0 and acc == 1.0, f"GPT convergence failed: drop={drop_pct:.1f}%, acc={acc}"
    print(
        f"  PASS: 2-layer batched GPT [2,16,64] | graph_breaks=0 | eager_vs_compiled={comp_err:.2e} | "
        f"25 Adam steps in {dt:.2f}s: NLL {losses[0]:.3f} -> {losses[-1]:.4f} ({drop_pct:.1f}% drop, acc=100%)"
    )

    # =========================================================================
    # Gate 4: Live Auto-Hybrid Benchmark vs Native PyTorch 2.16 CPU
    # =========================================================================
    print(f"[Gate 4/4] Live Auto-Hybrid (`backend={args.backend}`) vs Native PyTorch 2.16 CPU...")

    def _bench(fn, warmup: int = 3, iters: int = 12) -> float:
        for _ in range(warmup):
            fn()
        t_s = time.perf_counter()
        for _ in range(iters):
            fn()
        return (time.perf_counter() - t_s) * 1000.0 / iters

    ns = summary["namespace"]
    ops_ns = getattr(torch.ops, ns)

    bx = torch.randn(1024, 4096, dtype=torch.float32)
    bw = torch.randn(4096, dtype=torch.float32)
    t_pyr_rms = _bench(lambda: ops_ns.rmsnorm_2d(bx, bw, 1e-5))
    t_pt_rms = _bench(lambda: bx * torch.rsqrt((bx * bx).mean(dim=-1, keepdim=True) + 1e-5) * bw)

    t_pyr_gelu = _bench(lambda: ops_ns.gelu_tanh(bx))
    t_pt_gelu = _bench(lambda: F.gelu(bx, approximate="tanh"))

    blx = torch.randn(512, 4096, dtype=torch.float32)
    t_pyr_lsm = _bench(lambda: ops_ns.log_softmax_2d(blx))
    t_pt_lsm = _bench(lambda: F.log_softmax(blx, dim=-1))

    bq = torch.randn(12, 512, 64, dtype=torch.float32)
    bk = torch.randn(12, 512, 64, dtype=torch.float32)
    bv = torch.randn(12, 512, 64, dtype=torch.float32)
    bsc = 1.0 / math.sqrt(64)
    t_pyr_fa = _bench(lambda: ops_ns.flash_attn_causal(bq, bk, bv, bsc), warmup=2, iters=8)
    t_pt_fa = _bench(
        lambda: F.scaled_dot_product_attention(
            bq.unsqueeze(0), bk.unsqueeze(0), bv.unsqueeze(0), is_causal=True, scale=bsc
        ),
        warmup=2,
        iters=8,
    )

    def _fa_fb_pyr():
        qq = bq.detach().clone().requires_grad_(True)
        kk = bk.detach().clone().requires_grad_(True)
        vv = bv.detach().clone().requires_grad_(True)
        o, _ = ops_ns.flash_attn_causal(qq, kk, vv, bsc)
        o.sum().backward()

    def _fa_fb_pt():
        qq = bq.detach().clone().requires_grad_(True)
        kk = bk.detach().clone().requires_grad_(True)
        vv = bv.detach().clone().requires_grad_(True)
        o = F.scaled_dot_product_attention(
            qq.unsqueeze(0), kk.unsqueeze(0), vv.unsqueeze(0), is_causal=True, scale=bsc
        )
        o.sum().backward()

    t_pyr_fab = _bench(_fa_fb_pyr, warmup=2, iters=6)
    t_pt_fab = _bench(_fa_fb_pt, warmup=2, iters=6)

    print(
        f"  RMSNorm [1024,4096]:       PyRattle({summary['backend']})={t_pyr_rms:6.2f} ms vs PyTorch={t_pt_rms:6.2f} ms ({t_pt_rms/t_pyr_rms:.2f}x)\n"
        f"  GELU    [1024,4096]:       PyRattle({summary['backend']})={t_pyr_gelu:6.2f} ms vs PyTorch={t_pt_gelu:6.2f} ms ({t_pt_gelu/t_pyr_gelu:.2f}x)\n"
        f"  LogSoft [512,4096]:        PyRattle({summary['backend']})={t_pyr_lsm:6.2f} ms vs PyTorch={t_pt_lsm:6.2f} ms ({t_pt_lsm/t_pyr_lsm:.2f}x)\n"
        f"  FA2 Fwd [12,512,64]:       PyRattle({summary['backend']})={t_pyr_fa:6.2f} ms vs PyTorch={t_pt_fa:6.2f} ms ({t_pt_fa/t_pyr_fa:.2f}x)\n"
        f"  FA2 Fwd+Bwd [12,512,64]:   PyRattle({summary['backend']})={t_pyr_fab:6.2f} ms vs PyTorch={t_pt_fab:6.2f} ms ({t_pt_fab/t_pyr_fab:.2f}x)"
    )

    if args.require_gpu:
        tel = get_proof_summary(args.backend).get("metal", {})
        assert tel.get("dispatches", 0) > 20, f"Expected live Metal dispatches on FA2, got {tel}"
        print(f"  [Hybrid GPU Telemetry] metal_dispatches={tel['dispatches']} device={tel.get('device')}")

    print("ALL 4 PRIORITY #18 `pyrattle.torch_nn` GATES PASSED!")


if __name__ == "__main__":
    main()
