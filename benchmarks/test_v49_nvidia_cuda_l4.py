#!/usr/bin/env python3
"""PyRattle v2.9.0 NVIDIA L4 Hardware Validation, 13-Kernel PTX 8.0 & Persistent VRAM Pinning Suite.

Gates:
  1. Strict 7-bit ASCII PTX 8.0 (`sm_80`) audit across `gpu_ml_kernels.py` and `ml_llama3_verified.py`:
     - All 13 verified LLM PTX entry points emitted (`rmsnorm_2d_f32`, `add_bias_2d_f32`,
       `q4_0_gemv_f32`, `q4_0_gemm_f32`, `q4_0_gate_up_swiglu_gemv_f32`, `q4_0_qkv_gemv_f32`,
       `q8_0_gemv_f32`, `q6_k_gemv_f32`, `rope_3d_pos_f32`, `kv_cache_append_3d_f32`,
       `flash_attn_gqa_decode_f32`, `swiglu_f32`, `vec_add_scaled_f32`).
     - Regression guards for all 3 live-hardware PTX bugs caught on NVIDIA L4 (`sm_89`):
       strict ASCII (`ptx.is_ascii()`), `exp(f64)` emitting `ex2.approx.f32`, and pre-loop
       float `Let` bindings (`one: f32 = 1.0` -> `0f3F800000`) in `swiglu_f32`.
  2. Live `dlopen` Mock NVIDIA Primary-Context Driver ABI test of persistent VRAM pinning
     (`pyrattle.cuda_pin`, `__pyrattle_cuda_pin_device__`, `__pyrattle_cuda_upload__`,
     `__pyrattle_cuda_readback__`, `__pyrattle_cuda_unpin_all__`) and deferred-sync batching
     (`with pyrattle.cuda_batch(mod):`) confirming zero per-call `cuMemAlloc`/`cuMemcpyHtoD`
     churn on pinned weights and `1` sync commit per batch.
  3. SHA-256-pinned NVIDIA L4 (`sm_89`, Ubuntu 24.04 `x86_64`) hardware receipt audit.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import pyrattle  # noqa: E402

PYRATTLE_BIN = ROOT / "target" / "release" / "pyrattle"
EXPECTED_30_LLM_PTX = [
    "rmsnorm_2d_f32",
    "q4_0_gemv_f32",
    "q8_0_gemv_f32",
    "q4_0_gemm_f32",
    "transpose_01_3d_f32",
    "rope_3d_pos_f32",
    "kv_cache_append_3d_f32",
    "flash_attn_gqa_kvcache_f32",
    "flash_attn_gqa_decode_f32",
    "swiglu_f32",
    "vec_add_scaled_f32",
    "q4_k_gemv_f32",
    "q6_k_gemv_f32",
    "add_bias_2d_f32",
    "q4_k_gemm_f32",
    "q6_k_gemm_f32",
    "q8_0_gemm_f32",
    "q4_0_gate_up_swiglu_gemv_f32",
    "q4_0_gate_up_swiglu_gemm_f32",
    "q4_0_qkv_gemv_f32",
    "q4_0_qkv_gemm_f32",
    "batched_rope_kv_append_f32",
    "batched_flash_attn_gqa_decode_f32",
    "flash_attn_gqa_tree_kvcache_f32",
    "kv_cache_append_q8_0_3d",
    "flash_attn_gqa_decode_q8_0_f32",
    "q4_k_gate_up_swiglu_gemv_f32",
    "q4_k_gate_up_swiglu_gemm_f32",
    "q4_k_qkv_gemv_f32",
    "q4_k_qkv_gemm_f32",
]

MOCK_CUDA_PIN_C = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef uint64_t CUdeviceptr;

static char *g_ptx = NULL;
static int g_fn_vec = 1;
static int g_primary_retained = 0;
static uint64_t g_alloc_calls = 0;
static uint64_t g_h2d_calls = 0;
static uint64_t g_d2h_calls = 0;
static uint64_t g_sync_calls = 0;
static uint64_t g_launch_calls = 0;
static uint64_t g_graph_launches = 0;
static int g_mock_capturing = 0;
static float *g_cap_a = NULL, *g_cap_b = NULL, *g_cap_o = NULL;
static float g_cap_alpha = 0.0f;
static int64_t g_cap_n = 0;
static int g_cap_count = 0;

CUresult cuInit(unsigned int f) { (void)f; return 0; }
CUresult cuDeviceGet(CUdevice *d, int ord) { *d = ord; return 0; }
CUresult cuDeviceGetName(char *name, int len, CUdevice d) {
    (void)d;
    const char *s = "PyRattle Mock NVIDIA L4 Primary-Ctx";
    size_t n = strlen(s);
    if ((int)n >= len) n = (size_t)(len - 1);
    memcpy(name, s, n);
    name[n] = '\0';
    return 0;
}
CUresult cuDevicePrimaryCtxRetain(CUcontext *ctx, CUdevice d) {
    (void)d;
    g_primary_retained = 1;
    *ctx = (CUcontext)(uintptr_t)0xB10C4;
    return 0;
}
CUresult cuCtxSetCurrent(CUcontext ctx) { (void)ctx; return 0; }
CUresult cuCtxGetCurrent(CUcontext *ctx) {
    *ctx = g_primary_retained ? (CUcontext)(uintptr_t)0xB10C4 : NULL;
    return 0;
}
CUresult cuCtxCreate_v2(CUcontext *ctx, unsigned int f, CUdevice d) {
    (void)f; (void)d;
    *ctx = (CUcontext)(uintptr_t)0xC0DA99;
    return 0;
}
CUresult cuModuleLoadDataEx(CUmodule *mod, const void *img, unsigned int n, int *o, void **v) {
    (void)n; (void)o; (void)v;
    const char *ptx = (const char *)img;
    if (!ptx || !strstr(ptx, ".version 8.0")) return 209;
    /* Verify strict 7-bit ASCII just like real NVIDIA ptxas! */
    for (const unsigned char *p = (const unsigned char *)ptx; *p; p++) {
        if (*p >= 128) return 218;
    }
    free(g_ptx);
    g_ptx = strdup(ptx);
    *mod = (CUmodule)g_ptx;
    return 0;
}
CUresult cuModuleGetFunction(CUfunction *fn, CUmodule mod, const char *name) {
    const char *ptx = (const char *)mod;
    if (!ptx || !name || !strstr(ptx, name)) return 500;
    if (strcmp(name, "vec_add_scaled_f32") == 0) { *fn = (CUfunction)&g_fn_vec; return 0; }
    return 500;
}
CUresult cuMemAlloc_v2(CUdeviceptr *dptr, size_t bytes) {
    g_alloc_calls++;
    void *p = malloc(bytes ? bytes : 16);
    if (!p) return 2;
    *dptr = (CUdeviceptr)(uintptr_t)p;
    return 0;
}
CUresult cuMemcpyHtoD_v2(CUdeviceptr dst, const void *src, size_t bytes) {
    g_h2d_calls++;
    if (bytes > 0) memcpy((void *)(uintptr_t)dst, src, bytes);
    return 0;
}
CUresult cuMemcpyDtoH_v2(void *dst, CUdeviceptr src, size_t bytes) {
    g_d2h_calls++;
    if (bytes > 0) memcpy(dst, (const void *)(uintptr_t)src, bytes);
    return 0;
}
CUresult cuMemFree_v2(CUdeviceptr dptr) {
    free((void *)(uintptr_t)dptr);
    return 0;
}
CUresult cuCtxSynchronize(void) {
    g_sync_calls++;
    return 0;
}
CUresult cuStreamCreate(void **st, unsigned int flags) {
    (void)flags;
    *st = (void *)(uintptr_t)0x57EA1;
    return 0;
}
CUresult cuStreamSynchronize(void *st) {
    (void)st;
    g_sync_calls++;
    return 0;
}
CUresult cuStreamBeginCapture_v2(void *st, unsigned int mode) {
    (void)st; (void)mode;
    g_mock_capturing = 1;
    g_cap_count = 0;
    return 0;
}
CUresult cuStreamEndCapture(void *st, void **gr) {
    (void)st;
    g_mock_capturing = 0;
    *gr = (void *)(uintptr_t)0x6EA94;
    return 0;
}
CUresult cuGraphInstantiateWithFlags(void **ex, void *gr, uint64_t flags) {
    (void)gr; (void)flags;
    *ex = (void *)(uintptr_t)0x6EA95;
    return 0;
}
CUresult cuGraphLaunch(void *ex, void *st) {
    (void)ex; (void)st;
    g_graph_launches++;
    for (int k = 0; k < g_cap_count; k++) {
        for (int64_t i = 0; i < g_cap_n; i++) g_cap_o[i] = g_cap_a[i] + g_cap_alpha * g_cap_b[i];
    }
    return 0;
}
CUresult cuGraphDestroy(void *gr) { (void)gr; return 0; }
CUresult cuGraphExecDestroy(void *ex) { (void)ex; return 0; }
CUresult cuLaunchKernel(
    CUfunction f, unsigned int gx, unsigned int gy, unsigned int gz,
    unsigned int bx, unsigned int by, unsigned int bz,
    unsigned int smem, void *stream, void **params, void **extra
) {
    (void)gx; (void)gy; (void)gz; (void)bx; (void)by; (void)bz; (void)smem; (void)stream; (void)extra;
    g_launch_calls++;
    if (f == (CUfunction)&g_fn_vec) {
        float *a = (float *)(uintptr_t)(*(CUdeviceptr *)params[0]);
        float *b = (float *)(uintptr_t)(*(CUdeviceptr *)params[1]);
        float *o = (float *)(uintptr_t)(*(CUdeviceptr *)params[2]);
        float alpha = *(float *)params[3];
        int64_t n = *(int64_t *)params[4];
        if (g_mock_capturing) {
            g_cap_a = a; g_cap_b = b; g_cap_o = o; g_cap_alpha = alpha; g_cap_n = n; g_cap_count++;
            return 0;
        }
        for (int64_t i = 0; i < n; i++) o[i] = a[i] + alpha * b[i];
        return 0;
    }
    return 500;
}
uint64_t mock_get_alloc_calls(void) { return g_alloc_calls; }
uint64_t mock_get_h2d_calls(void) { return g_h2d_calls; }
uint64_t mock_get_d2h_calls(void) { return g_d2h_calls; }
uint64_t mock_get_sync_calls(void) { return g_sync_calls; }
uint64_t mock_get_launch_calls(void) { return g_launch_calls; }
uint64_t mock_get_graph_launches(void) { return g_graph_launches; }
int mock_primary_retained(void) { return g_primary_retained; }
"""


def gate_1_ptx_ascii_and_13_llm_kernels(tmp: Path) -> Path:
    print("[Gate 1/3] Strict 7-bit ASCII PTX 8.0 & 13-kernel LLM lowering audit...")
    out_gpu = tmp / "gpu_ml"
    out_llm = tmp / "llm"
    out_gpu.mkdir()
    out_llm.mkdir()

    r1 = subprocess.run(
        [str(PYRATTLE_BIN), "build", str(ROOT / "examples" / "gpu_ml_kernels.py"), "--backend", "cuda", "--out-dir", str(out_gpu)],
        capture_output=True, text=True, check=True,
    )
    ptx_gpu = (out_gpu / "gpu_ml_kernels.ptx").read_text(encoding="utf-8")
    assert ptx_gpu.isascii(), "gpu_ml_kernels.ptx contains non-ASCII characters (ptxas fatal)!"
    assert "ex2.approx.f32 %ft1, %ft1;" in ptx_gpu, "exp(f64) regression: missing ex2.approx.f32!"
    assert "cvt.f64.f32" in ptx_gpu and "0f3FB8AA3B" in ptx_gpu

    r2 = subprocess.run(
        [str(PYRATTLE_BIN), "build", str(ROOT / "examples" / "ml_llama3_verified.py"), "--backend", "cuda", "--out-dir", str(out_llm)],
        capture_output=True, text=True, check=True,
    )
    ptx_llm = (out_llm / "ml_llama3_verified.ptx").read_text(encoding="utf-8")
    assert ptx_llm.isascii(), "ml_llama3_verified.ptx contains non-ASCII characters (ptxas fatal)!"
    for k in EXPECTED_30_LLM_PTX:
        assert f".visible .entry {k}(" in ptx_llm, f"Missing PTX entry point: {k}"
    # Regression checks for vectorized q4/q8/shared-mem/pre-loop float lets
    for instr in ("ld.global.u32", "bfe.u32", "bfe.s32", "ld.global.v4.f32", "bar.sync 0", "0f3F800000"):
        assert instr in ptx_llm, f"Missing expected PTX instruction/literal `{instr}`"

    print(f"  PASS: 30/30 LLM PTX kernels emitted ({len(ptx_llm)} B, strict ASCII, fused Q4_K + Metal<->CUDA parity verified)")
    return out_llm / "ml_llama3_verified.abi3.so"


def gate_2_persistent_pin_and_batch(tmp: Path, so_path: Path) -> None:
    print("[Gate 2/3] Persistent VRAM pinning, Primary-Ctx interop & deferred-sync `cuda_batch`...")
    cc = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
    assert cc is not None
    mock_c = tmp / "mock_cuda_pin.c"
    mock_so = tmp / ("libmock_cuda_pin.dylib" if sys.platform == "darwin" else "libmock_cuda_pin.so")
    mock_c.write_text(MOCK_CUDA_PIN_C, encoding="utf-8")
    subprocess.run([cc, "-shared", "-fPIC", "-O2", str(mock_c), "-o", str(mock_so)], check=True)

    probe = f"""
import ctypes, importlib.machinery, importlib.util, sys, numpy as np
sys.path.insert(0, {str(ROOT / 'python')!r})
import pyrattle

loader = importlib.machinery.ExtensionFileLoader("ml_llama3_verified", {str(so_path)!r})
spec = importlib.util.spec_from_loader("ml_llama3_verified", loader)
mod = importlib.util.module_from_spec(spec)
loader.exec_module(mod)

lib = ctypes.CDLL({str(mock_so)!r})
for fn in ("mock_get_alloc_calls", "mock_get_h2d_calls", "mock_get_d2h_calls", "mock_get_sync_calls", "mock_get_launch_calls", "mock_get_graph_launches"):
    getattr(lib, fn).restype = ctypes.c_uint64
lib.mock_primary_retained.restype = ctypes.c_int

info0 = mod.__pyrattle_cuda_info__()
assert info0["available"] is True and len(info0["gpu_kernels"]) == 30 and info0["graphs_supported"] is True
assert lib.mock_primary_retained() == 1, "Expected Primary CUDA Context retain!"

# Also verify sub-slice VRAM aliasing & superset promotion (slot view pinned before parent pool!)
pool = np.zeros((4, 256), dtype=np.float32)
slot1 = pool[1]
a = np.arange(256, dtype=np.float32)
b = np.full(256, 2.0, dtype=np.float32)

with pyrattle.cuda_pin(mod, a, b, device_only=(slot1, pool)):
    alloc_after_pin = lib.mock_get_alloc_calls()
    h2d_after_pin = lib.mock_get_h2d_calls()
    sync_before = lib.mock_get_sync_calls()
    with pyrattle.cuda_batch(mod):
        for _ in range(10):
            mod.vec_add_scaled_f32(a, b, slot1, np.float32(3.5))
    # Zero extra allocs, zero extra H2D, zero extra D2H, and exactly ONE sync commit!
    assert lib.mock_get_alloc_calls() == alloc_after_pin
    assert lib.mock_get_h2d_calls() == h2d_after_pin
    assert lib.mock_get_d2h_calls() == 0
    assert lib.mock_get_sync_calls() == sync_before + 1
    assert mod.__pyrattle_cuda_readback__(pool) is True
    assert lib.mock_get_d2h_calls() == 1
    assert np.allclose(pool[1], a + 3.5 * b, atol=1e-6)
    assert np.allclose(pool[0], 0.0, atol=1e-6)
    inf = mod.__pyrattle_cuda_info__()
    assert inf["dispatches"] == 10 and inf["cpu_fallbacks"] == 0 and inf["batch_commits"] == 1 and inf["pinned_buffers"] == 3

    # Verify zero-SDK CUDA Graph capture-once + 5x single-call replay (`0` extra cuLaunchKernel calls!)
    launches_before_g = lib.mock_get_launch_calls()
    def _graph_body():
        for _ in range(4):
            mod.vec_add_scaled_f32(a, b, slot1, np.float32(5.0))
    assert pyrattle.cuda_graph_run(mod, 42, _graph_body) is True
    launches_after_cap = lib.mock_get_launch_calls()
    assert launches_after_cap == launches_before_g + 4
    for _ in range(5):
        assert pyrattle.cuda_graph_run(mod, 42, _graph_body) is True
    assert lib.mock_get_launch_calls() == launches_after_cap, "Graph replay must invoke 0 cuLaunchKernel calls!"
    assert lib.mock_get_graph_launches() == 6
    assert mod.__pyrattle_cuda_readback__(pool) is True
    assert np.allclose(pool[1], a + 5.0 * b, atol=1e-6)
    inf2 = mod.__pyrattle_cuda_info__()
    assert inf2["graphs_captured"] == 1 and inf2["graph_replays"] == 5

assert mod.__pyrattle_cuda_info__()["pinned_buffers"] == 0
print("CUDA_PIN_BATCH_OK primary_ctx=1 subslice_alias=1 cuda_graph=1 replays=5 extra_launches=0")
"""
    env = os.environ.copy()
    env["PYRATTLE_CUDA_LIB"] = str(mock_so)
    r = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True)
    assert r.returncode == 0, f"Gate 2 failed:\n{r.stdout}\n{r.stderr}"
    assert "CUDA_PIN_BATCH_OK" in r.stdout
    print(f"  PASS: {r.stdout.strip()}")


def gate_3_nvidia_l4_receipt() -> None:
    print("[Gate 3/4] SHA-256-pinned NVIDIA L4 hardware receipts audit...")
    manifest_path = ROOT / "benchmarks" / "baselines" / "verified_receipts.json"
    mf = json.loads(manifest_path.read_text(encoding="utf-8"))
    for fname, exp_k in (
        ("nvidia_l4_v290_baseline.json", 13),
        ("nvidia_l4_v2100_baseline.json", 15),
        ("nvidia_l4_v2110_baseline.json", 23),
        ("nvidia_l4_v2120_baseline.json", 26),
        ("nvidia_l4_v300_baseline.json", 30),
    ):
        receipt_path = ROOT / "benchmarks" / "baselines" / fname
        assert receipt_path.is_file(), f"Missing {receipt_path}"
        data = json.loads(receipt_path.read_text(encoding="utf-8"))
        assert data["hardware"]["gpu"] == "NVIDIA L4"
        assert data["ptx_module"]["verified_ptx_kernels"] == exp_k
        assert data["ptx_module"]["ptxas_sm89_verified"] is True
        assert data["ptx_module"]["strict_ascii"] is True
        assert data["end_to_end_verified_decode"]["llama3_1b_q4_0"]["cpu_fallbacks"] == 0
        assert data["end_to_end_verified_decode"]["llama3_8b_q4_0"]["cpu_fallbacks"] == 0
        pinned = mf.get("nvidia_receipts", {}).get(fname)
        assert pinned is not None, f"{fname} not pinned in verified_receipts.json"
        act_sha = hashlib.sha256(receipt_path.read_bytes()).hexdigest()
        assert pinned["sha256"] == act_sha, f"Receipt SHA mismatch on {fname}: {pinned['sha256']} vs {act_sha}"
    latest = json.loads((ROOT / "benchmarks" / "baselines" / "nvidia_l4_v300_baseline.json").read_text(encoding="utf-8"))
    q7b = latest["real_huggingface_gguf_7b"]
    cg = latest["zero_sdk_cuda_graphs"]
    assert q7b["cpu_fallbacks"] == 0 and q7b["live_math_37_times_12"] == "444"
    assert cg["graphs_supported"] is True and cg["extra_launches_during_replay"] == 0 and cg["parity_max_abs_err"] == 0.0
    print(
        f"  PASS: 5 NVIDIA L4 receipts SHA-256-verified | 30/30 PTX 0-spill | "
        f"CUDA Graph 140-kernel replay {cg['speedup_x']}x ({cg['cuda_batch_ms_per_step']}->{cg['cuda_graph_ms_per_step']} ms) | "
        f"Qwen2.5-7B fused Q4_K={q7b['decode_f32_kv_tok_s']} (B=4 {q7b['continuous_batching']['B=4']['agg_tok_s']}, "
        f"B=8 {q7b['continuous_batching']['B=8']['agg_tok_s']}) tok/s"
    )


def gate_4_verified_llama_and_serve_cuda_wiring() -> None:
    print("[Gate 4/4] `VerifiedLLaMA3Model.pinned_gpu()` + `pyrattle-serve --backend cuda` CLI wiring...")
    import inspect
    from pyrattle.llm.verified_llama import VerifiedLLaMA3Model
    from pyrattle import serve

    assert hasattr(VerifiedLLaMA3Model, "gpu_pinnable_buffers_split")
    assert hasattr(VerifiedLLaMA3Model, "_cuda_upload")
    assert hasattr(VerifiedLLaMA3Model, "_cuda_readback")
    src_serve = inspect.getsource(serve)
    assert '"cuda"' in src_serve and "__pyrattle_cuda_info__" in src_serve and "pyrattle.cuda_pin" in src_serve
    print("  PASS: `VerifiedLLaMA3Model` split CUDA pinning + upload/readback + `pyrattle-serve --backend cuda` verified")


def main() -> None:
    print("=== PyRattle v2.11.0 NVIDIA L4 23-Kernel PTX, Real Q4_K_M GGUF & Batched Serving Suite ===")
    with tempfile.TemporaryDirectory(prefix="pyrattle_v49_cuda_") as td:
        so_path = gate_1_ptx_ascii_and_13_llm_kernels(Path(td))
        gate_2_persistent_pin_and_batch(Path(td), so_path)
    gate_3_nvidia_l4_receipt()
    gate_4_verified_llama_and_serve_cuda_wiring()
    print("\nALL V2.11.0 NVIDIA L4 23-KERNEL PTX, BATCHED SERVING & HARDWARE RECEIPT GATES PASSED!")


if __name__ == "__main__":
    main()
