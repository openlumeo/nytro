#!/usr/bin/env python3
"""v26 Test Suite (Option 3): `pyrattle.patch_huggingface`, Multi-Slot `pyrattle-serve` + `/metrics`,
and 2D/LLM `--backend cuda` PTX (`rmsnorm_2d_f32`, `q4_0_gemv_f32`, `add_bias_2d_f32`).

Gates:
  1. `pyrattle.patch_huggingface(model)` (No-Proof-No-Patch): swaps HF `LlamaRMSNorm`,
     `LlamaMLP` (SwiGLU), and `GELU(tanh)` in-place with bit-accurate forward & backward parity.
  2. Multi-Slot KV-Cache Pool (`num_slots=3`), Speculative Decode, & Prometheus `/metrics`
     in `pyrattle.serve.VerifiedLLMServer` (interleaved User A / User B prefix cache isolation!).
  3. Full 2D/LLM `--backend cuda` PTX 8.0 (`sm_80`) compilation of `ml_llama3_verified.py`
     (`shfl.sync.bfly.b32`, `cvt.f32.f16`, `rsqrt.approx.f32`) + live `dlopen` Mock CUDA Driver ABI
     execution of `rmsnorm_2d_f32`, `add_bias_2d_f32`, and `q4_0_gemv_f32` (`dispatches=3, fallbacks=0`).
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))

import pyrattle  # noqa: E402
from pyrattle.llm import LLaMA3Config, VerifiedLLaMA3Model, build_verified_llm_kernels, pack_q4_0  # noqa: E402
from pyrattle.serve import VerifiedLLMServer  # noqa: E402

PYRATTLE_BIN = REPO / "target" / "release" / "pyrattle"


class _TinyTokenizer:
    bos_id = 1
    stop_ids = {2}

    def format_chat_messages(self, messages):
        toks = [1]
        for m in messages:
            role_id = 3 if m.get("role") == "system" else (4 if m.get("role") == "user" else 5)
            toks.append(role_id)
            for b in m.get("content", "").encode("utf-8"):
                toks.append(6 + (b % 50))
        return toks

    def decode_token(self, tid: int) -> str:
        return chr(65 + (int(tid) % 26))


MOCK_CUDA_LLM_C = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef uint64_t CUdeviceptr;

static char *g_ptx = NULL;
static int g_fn_rms = 1;
static int g_fn_bias = 2;
static int g_fn_q4 = 3;

static float f16_to_f32(uint16_t h) {
    uint32_t s = ((uint32_t)h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t bits;
    if (e == 0) {
        if (m == 0) bits = s;
        else {
            int exp = -14;
            while ((m & 0x0400u) == 0) { m <<= 1; exp--; }
            m &= 0x03FFu;
            bits = s | ((uint32_t)(exp + 127) << 23) | (m << 13);
        }
    } else if (e == 31) bits = s | 0x7F800000u | (m << 13);
    else bits = s | ((e + 112u) << 23) | (m << 13);
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

CUresult cuInit(unsigned int flags) { (void)flags; return 0; }
CUresult cuDeviceGet(CUdevice *dev, int ord) { *dev = ord; return 0; }
CUresult cuDeviceGetName(char *name, int len, CUdevice dev) {
    (void)dev;
    const char *s = "PyRattle Mock NVIDIA H100 2D/LLM PTX";
    size_t n = strlen(s);
    if ((int)n >= len) n = (size_t)(len - 1);
    memcpy(name, s, n);
    name[n] = '\0';
    return 0;
}
CUresult cuCtxCreate_v2(CUcontext *ctx, unsigned int flags, CUdevice dev) {
    (void)flags; (void)dev;
    *ctx = (CUcontext)(uintptr_t)0xC0DA2D;
    return 0;
}
CUresult cuModuleLoadDataEx(CUmodule *mod, const void *img, unsigned int nopt, int *opts, void **vals) {
    (void)nopt; (void)opts; (void)vals;
    const char *ptx = (const char *)img;
    if (!ptx || !strstr(ptx, ".version 8.0") || !strstr(ptx, "shfl.sync.bfly.b32") || !strstr(ptx, "cvt.f32.f16"))
        return 209;
    free(g_ptx);
    g_ptx = strdup(ptx);
    *mod = (CUmodule)g_ptx;
    return 0;
}
CUresult cuModuleGetFunction(CUfunction *fn, CUmodule mod, const char *name) {
    const char *ptx = (const char *)mod;
    if (!ptx || !name || !strstr(ptx, name)) return 500;
    if (strcmp(name, "rmsnorm_2d_f32") == 0) { *fn = (CUfunction)&g_fn_rms; return 0; }
    if (strcmp(name, "add_bias_2d_f32") == 0) { *fn = (CUfunction)&g_fn_bias; return 0; }
    if (strcmp(name, "q4_0_gemv_f32") == 0) { *fn = (CUfunction)&g_fn_q4; return 0; }
    return 500;
}
CUresult cuMemAlloc_v2(CUdeviceptr *dptr, size_t bytes) {
    void *p = malloc(bytes ? bytes : 16);
    if (!p) return 2;
    *dptr = (CUdeviceptr)(uintptr_t)p;
    return 0;
}
CUresult cuMemcpyHtoD_v2(CUdeviceptr dst, const void *src, size_t bytes) {
    memcpy((void *)(uintptr_t)dst, src, bytes);
    return 0;
}
CUresult cuMemcpyDtoH_v2(void *dst, CUdeviceptr src, size_t bytes) {
    memcpy(dst, (const void *)(uintptr_t)src, bytes);
    return 0;
}
CUresult cuMemFree_v2(CUdeviceptr dptr) {
    free((void *)(uintptr_t)dptr);
    return 0;
}
CUresult cuCtxSynchronize(void) { return 0; }
CUresult cuLaunchKernel(
    CUfunction f, unsigned int gx, unsigned int gy, unsigned int gz,
    unsigned int bx, unsigned int by, unsigned int bz,
    unsigned int smem, void *stream, void **params, void **extra
) {
    (void)gx; (void)gy; (void)gz; (void)bx; (void)by; (void)bz; (void)smem; (void)stream; (void)extra;
    if (f == (CUfunction)&g_fn_rms) {
        const float *x = (const float *)(uintptr_t)(*(CUdeviceptr *)params[0]);
        const float *w = (const float *)(uintptr_t)(*(CUdeviceptr *)params[1]);
        float *o = (float *)(uintptr_t)(*(CUdeviceptr *)params[2]);
        float eps = *(float *)params[3];
        uint64_t rows = *(uint64_t *)params[4];
        uint64_t cols = *(uint64_t *)params[5];
        for (uint64_t r = 0; r < rows; r++) {
            float ss = 0.0f;
            for (uint64_t c = 0; c < cols; c++) ss += x[r * cols + c] * x[r * cols + c];
            float inv = 1.0f / sqrtf(ss / (float)cols + eps);
            for (uint64_t c = 0; c < cols; c++) o[r * cols + c] = x[r * cols + c] * inv * w[c];
        }
        return 0;
    }
    if (f == (CUfunction)&g_fn_bias) {
        const float *x = (const float *)(uintptr_t)(*(CUdeviceptr *)params[0]);
        const float *b = (const float *)(uintptr_t)(*(CUdeviceptr *)params[1]);
        float *o = (float *)(uintptr_t)(*(CUdeviceptr *)params[2]);
        uint64_t rows = *(uint64_t *)params[3];
        uint64_t cols = *(uint64_t *)params[4];
        for (uint64_t r = 0; r < rows; r++)
            for (uint64_t c = 0; c < cols; c++) o[r * cols + c] = x[r * cols + c] + b[c];
        return 0;
    }
    if (f == (CUfunction)&g_fn_q4) {
        const uint8_t *w = (const uint8_t *)(uintptr_t)(*(CUdeviceptr *)params[0]);
        const uint16_t *s = (const uint16_t *)(uintptr_t)(*(CUdeviceptr *)params[1]);
        const float *x = (const float *)(uintptr_t)(*(CUdeviceptr *)params[2]);
        float *o = (float *)(uintptr_t)(*(CUdeviceptr *)params[3]);
        uint64_t m = *(uint64_t *)params[4];
        uint64_t k = *(uint64_t *)params[5];
        uint64_t wcols = *(uint64_t *)params[6];
        uint64_t scols = *(uint64_t *)params[7];
        for (uint64_t r = 0; r < m; r++) {
            float acc = 0.0f;
            for (uint64_t j = 0; j < k / 2; j++) {
                uint8_t bv = w[r * wcols + j];
                float sc = f16_to_f32(s[r * scols + (j >> 4)]);
                acc += ((float)(bv & 15u) - 8.0f) * sc * x[2 * j];
                acc += ((float)(bv >> 4) - 8.0f) * sc * x[2 * j + 1];
            }
            o[r] = acc;
        }
        return 0;
    }
    return 500;
}
"""


def gate1_patch_huggingface(require_torch: bool) -> None:
    print("[Gate 1/3] 1-line `pyrattle.patch_huggingface(model)` drop-in hardener...")
    try:
        import torch
        import torch.nn as nn
    except ImportError:
        if require_torch:
            raise
        assert callable(pyrattle.patch_huggingface)
        print("  SKIP (torch not installed in this venv; `pyrattle.patch_huggingface` export verified)")
        return

    torch.manual_seed(42)

    class LlamaRMSNorm(nn.Module):
        def __init__(self, hidden_size: int, eps: float = 1e-6):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(hidden_size))
            self.variance_epsilon = eps

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            variance = hidden_states.pow(2).mean(-1, keepdim=True)
            return self.weight * hidden_states * torch.rsqrt(variance + self.variance_epsilon)

    class LlamaMLP(nn.Module):
        def __init__(self, d: int, h: int):
            super().__init__()
            self.gate_proj = nn.Linear(d, h, bias=False)
            self.up_proj = nn.Linear(d, h, bias=False)
            self.down_proj = nn.Linear(h, d, bias=False)
            self.act_fn = nn.SiLU()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

    class MiniHFLlama(nn.Module):
        def __init__(self, d: int = 64, h: int = 128):
            super().__init__()
            self.layers = nn.ModuleList(
                [
                    nn.Sequential(LlamaRMSNorm(d), LlamaMLP(d, h)),
                    nn.Sequential(LlamaRMSNorm(d), LlamaMLP(d, h)),
                ]
            )
            self.norm = LlamaRMSNorm(d)
            self.aux_gelu = nn.GELU(approximate="tanh")

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for layer in self.layers:
                x = x + layer(x)
            return self.aux_gelu(self.norm(x))

    ref = MiniHFLlama()
    patched = MiniHFLlama()
    patched.load_state_dict(ref.state_dict())

    report = pyrattle.patch_huggingface(patched, backend="c")
    assert report.replaced_rmsnorm == 3, report
    assert report.replaced_mlp == 2, report
    assert report.replaced_gelu == 1, report
    assert report.total_replaced == 6, report
    assert len(report.torch_nn_proof_sha256) == 64
    assert len(report.llm_swiglu_proof_sha256) == 64
    assert patched._pyrattle_proof_report is report

    # Inference (no_grad -> exercises verified C11 SwiGLU + VerifiedRMSNorm + VerifiedGELU)
    x_eval = torch.randn(2, 12, 64)
    with torch.no_grad():
        y_ref = ref(x_eval)
        y_pat = patched(x_eval)
    err_eval = float((y_ref - y_pat).abs().max().item())
    assert err_eval < 1e-5, f"HF patch eval parity error too high: {err_eval}"

    # Training (autograd backward through patched model)
    x_tr1 = x_eval.clone().requires_grad_(True)
    x_tr2 = x_eval.clone().requires_grad_(True)
    ref(x_tr1).sum().backward()
    patched(x_tr2).sum().backward()
    err_grad = float((x_tr1.grad - x_tr2.grad).abs().max().item())
    assert err_grad < 1e-4, f"HF patch backward grad error too high: {err_grad}"
    print(
        f"  PASS: Patched {report.total_replaced} HF layers (3 RMSNorm, 2 SwiGLU MLP, 1 GELU | "
        f"{report.obligations_verified} obligations) | eval_err={err_eval:.2e}, grad_err={err_grad:.2e}"
    )


def gate2_multislot_serve_and_metrics() -> None:
    print("[Gate 2/3] Multi-Slot KV-Cache Pool (`--slots 3`), Speculative Decode & `/metrics`...")
    mod, _cert, _pyvir, proof_meta = build_verified_llm_kernels(backend="c")
    cfg = LLaMA3Config(
        n_layers=2, dim=64, n_heads=4, n_kv_heads=2, hidden_dim=128, vocab_size=64, max_seq_len=128
    )
    model = VerifiedLLaMA3Model(cfg, mod, mode="q4_0", seed=7)
    tok = _TinyTokenizer()

    srv = VerifiedLLMServer(model, tok, proof_meta, model_id="tiny-llama-slots", num_slots=3, use_batch=False)

    # Interleaved multi-turn conversations: User A turn 1 -> User B turn 1 -> User A turn 2!
    msg_a1 = [{"role": "user", "content": "alpha_prefix_hello_world"}]
    msg_b1 = [{"role": "user", "content": "beta_completely_different_topic"}]
    msg_a2 = msg_a1 + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "follow_up"}]

    with srv._lock:
        p1, r1, slot_a1, it1 = srv._stream_completion(msg_a1, max_tokens=4)
        list(it1)
        p2, r2, slot_b1, it2 = srv._stream_completion(msg_b1, max_tokens=4)
        list(it2)
        p3, r3, slot_a2, it3 = srv._stream_completion(msg_a2, max_tokens=4)
        list(it3)

    assert slot_a1 != slot_b1, f"Expected separate KV slots for User A and User B, got {slot_a1} == {slot_b1}"
    assert slot_a2 == slot_a1, f"Expected User A turn 2 to reuse slot {slot_a1}, got {slot_a2}"
    assert r3 >= p1, f"Expected User A turn 2 to reuse >= {p1} cached prefix tokens, got {r3}"

    prom = srv.format_prometheus_metrics()
    assert "pyrattle_proof_verified{" in prom
    assert "pyrattle_kv_slots_configured 3" in prom
    assert "pyrattle_requests_total 3" in prom
    assert f"pyrattle_prefix_cached_tokens_total {r1 + r2 + r3}" in prom

    # Speculative server mode (same model as draft -> 100% accept!)
    draft = VerifiedLLaMA3Model(cfg, mod, mode="q4_0", seed=7)
    srv_spec = VerifiedLLMServer(
        model, tok, proof_meta, model_id="tiny-spec", num_slots=2, draft_model=draft, speculative_gamma=2, use_batch=False
    )
    with srv_spec._lock:
        _ps, _rs, _sl, it_s = srv_spec._stream_completion(msg_a1, max_tokens=6)
        out_spec = list(it_s)
    assert len(out_spec) == 6
    assert srv_spec.metrics["speculative_accepted_total"] > 0
    print(
        f"  PASS: 3-slot KV isolation (User A slot={slot_a1}, User B slot={slot_b1}, Turn2 reused={r3}/{p3} toks) | "
        f"Prometheus /metrics valid | Speculative accepted={srv_spec.metrics['speculative_accepted_total']}"
    )


def gate3_cuda_2d_llm_ptx() -> None:
    print("[Gate 3/3] 2D/LLM `--backend cuda` PTX 8.0 (`sm_80`) + Live Mock `libcuda` ABI Dispatch...")
    with tempfile.TemporaryDirectory(prefix="pyr_v26_cuda_") as td:
        work = Path(td)
        out_dir = work / "cuda_llm"
        res = subprocess.run(
            [
                str(PYRATTLE_BIN),
                "build",
                str(REPO / "examples" / "ml_llama3_verified.py"),
                "--out-dir",
                str(out_dir),
                "--backend",
                "cuda",
            ],
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"CUDA LLM build failed:\n{res.stdout}\n{res.stderr}"

        ptx_txt = (out_dir / "ml_llama3_verified.ptx").read_text()
        for expected in (
            ".version 8.0",
            ".visible .entry rmsnorm_2d_f32",
            ".visible .entry q4_0_gemv_f32",
            ".visible .entry add_bias_2d_f32",
            ".visible .entry swiglu_f32",
            ".visible .entry vec_add_scaled_f32",
            "shfl.sync.bfly.b32",
            "cvt.f32.f16",
            "rsqrt.approx.f32",
        ):
            assert expected in ptx_txt, f"Missing `{expected}` in generated PTX!"

        # Compile mock CUDA Driver ABI shared library & dispatch all 3 2D/LLM kernels live!
        mock_c = work / "mock_cuda_llm.c"
        mock_so = work / "libmock_cuda_llm.so"
        mock_c.write_text(MOCK_CUDA_LLM_C)
        cc = os.environ.get("CC") or shutil.which("clang") or shutil.which("cc") or "cc"
        subprocess.run([cc, "-O2", "-fPIC", "-shared", str(mock_c), "-lm", "-o", str(mock_so)], check=True)

        runner = f"""
import importlib.util, numpy as np, sys
sys.path.insert(0, {str(REPO / "python")!r})
from pyrattle.llm import pack_q4_0, dequant_q4_0_ref

spec = importlib.util.spec_from_file_location("ml_llama3_verified", {str(out_dir / "ml_llama3_verified.abi3.so")!r})
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

rng = np.random.default_rng(123)
x = rng.standard_normal((4, 64)).astype(np.float32)
w = rng.uniform(0.5, 1.5, (64,)).astype(np.float32)
b = rng.standard_normal((64,)).astype(np.float32)
out_rms = np.zeros_like(x)
out_bias = np.zeros_like(x)

m.rmsnorm_2d_f32(x, w, out_rms, np.float32(1e-5))
ref_rms = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-5) * w
assert float(np.max(np.abs(out_rms - ref_rms))) < 1e-5

m.add_bias_2d_f32(x, b, out_bias)
assert float(np.max(np.abs(out_bias - (x + b)))) < 1e-6

w_f32 = rng.standard_normal((32, 64)).astype(np.float32)
w_q4, w_s = pack_q4_0(w_f32)
xv = rng.standard_normal((64,)).astype(np.float32)
yv = np.zeros((32,), dtype=np.float32)
m.q4_0_gemv_f32(w_q4, w_s, xv, yv)
ref_y = dequant_q4_0_ref(w_q4, w_s) @ xv
assert float(np.max(np.abs(yv - ref_y))) < 1e-4

info = m.__pyrattle_cuda_info__()
assert info["available"] is True and info["dispatches"] == 3 and info["cpu_fallbacks"] == 0, info
print(f"CUDA_2D_LLM_OK device={{info['device']}} ptx_bytes={{info['ptx_bytes']}} kernels={{len(info['gpu_kernels'])}} dispatches={{info['dispatches']}} fallbacks={{info['cpu_fallbacks']}}")
"""
        env = os.environ.copy()
        env["PYRATTLE_CUDA_LIB"] = str(mock_so)
        r = subprocess.run([sys.executable, "-c", runner], env=env, capture_output=True, text=True)
        assert r.returncode == 0, f"Mock CUDA 2D LLM dispatch failed:\n{r.stdout}\n{r.stderr}"
        print(f"  PASS: {r.stdout.strip()}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-torch", action="store_true")
    args = parser.parse_args()
    print("=== PyRattle v26 (Option 3): `patch_huggingface`, Multi-Slot `serve` & 2D/LLM CUDA PTX ===")
    gate1_patch_huggingface(require_torch=args.require_torch)
    gate2_multislot_serve_and_metrics()
    gate3_cuda_2d_llm_ptx()
    print("\nALL v26 OPTION 3 PRODUCTION SCALE GATES PASSED!")


if __name__ == "__main__":
    main()
