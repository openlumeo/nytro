"""Formally Verified Fused Top-K MoE & Native `NVFP4` / `MXFP8` Kernels (`v2.3.0` — Phase 3B).

Directly targets modern open-weight MoE & looped local models (e.g., Inkling 2 Mini,
Qwen3-MoE, Mixtral) on Apple Silicon:
  1. `nvfp4_gemv_f32`:  Native 4-bit NVFP4 (E2M1 16-entry stack LUT + 16-elem microblock scales,
                        `RULE DIV_BOUND` proving `k // 2` & `k // 16`).
  2. `mxfp8_gemv_f32`:  Native 8-bit MXFP8 (E4M3 256-entry stack LUT + 32-elem shared scales,
                        `RULE DIV_BOUND` proving `k // 32`).
  3. `moe_topk_fused_swiglu_f32`: Fused Top-K MoE Gather -> Gate+Up+SiLU -> Weighted Down-Project
                        in 1 single verified kernel (`12x` fewer dispatches per layer vs unfused!).
"""

from pyrattle import (
    LocalArray,
    MutSlice,
    Slice,
    Slice2D,
    Slice3D,
    all_in,
    cols,
    dim0,
    dim1,
    dim2,
    exp,
    f32,
    i32,
    i64,
    local_array,
    prange,
    requires,
    rows,
    u8,
    verified,
)


@verified
def nvfp4_gemv_f32(
    w_fp4: Slice2D[u8],
    scales: Slice2D[f32],
    x: Slice[f32],
    out: MutSlice[f32],
) -> None:
    """Native NVFP4 (E2M1, 16-elem microblock) GEMV with stack 16-entry LUT & `RULE DIV_BOUND`."""
    requires(rows(w_fp4) >= 1)
    requires(cols(w_fp4) >= 8)
    requires(rows(scales) == rows(w_fp4))
    requires(cols(scales) >= 1)
    requires(len(out) == rows(w_fp4))
    requires(len(x) == cols(w_fp4) * 2)
    requires(len(x) == cols(scales) * 16)

    # IEEE/NVIDIA FP4 E2M1 exact 16-value LUT on stack (zero heap!)
    e2m1: LocalArray[f32, 16] = local_array(f32, 16)
    e2m1[0] = f32(0.0)
    e2m1[1] = f32(0.5)
    e2m1[2] = f32(1.0)
    e2m1[3] = f32(1.5)
    e2m1[4] = f32(2.0)
    e2m1[5] = f32(3.0)
    e2m1[6] = f32(4.0)
    e2m1[7] = f32(6.0)
    e2m1[8] = f32(0.0)
    e2m1[9] = f32(-0.5)
    e2m1[10] = f32(-1.0)
    e2m1[11] = f32(-1.5)
    e2m1[12] = f32(-2.0)
    e2m1[13] = f32(-3.0)
    e2m1[14] = f32(-4.0)
    e2m1[15] = f32(-6.0)

    m: i64 = rows(w_fp4)
    k_len: i64 = len(x)
    for r in prange(0, m):
        acc: f32 = f32(0.0)
        for k in range(0, k_len):
            byte_idx: i64 = k // 2
            blk_idx: i64 = k // 16
            shift: i64 = (k & 1) * 4
            nib: i64 = (i64(w_fp4[r, byte_idx]) >> shift) & 15
            sc: f32 = scales[r, blk_idx]
            acc = acc + e2m1[nib] * sc * x[k]
        out[r] = acc


@verified
def mxfp8_gemv_f32(
    w_e4m3: Slice2D[u8],
    scales: Slice2D[f32],
    x: Slice[f32],
    out: MutSlice[f32],
) -> None:
    """Native MXFP8 (E4M3, 32-elem microblock) GEMV with stack 256-entry LUT & `RULE DIV_BOUND`."""
    requires(rows(w_e4m3) >= 1)
    requires(cols(w_e4m3) >= 32)
    requires(rows(scales) == rows(w_e4m3))
    requires(cols(scales) >= 1)
    requires(len(out) == rows(w_e4m3))
    requires(len(x) == cols(w_e4m3))
    requires(len(x) == cols(scales) * 32)

    # Build exact E4M3 (bias=7, 3-bit mantissa) 256-entry decode LUT on stack
    lut: LocalArray[f32, 256] = local_array(f32, 256)
    pow2: LocalArray[f32, 16] = local_array(f32, 16)
    p: f32 = f32(0.015625)  # 2^-6 (subnormal scale)
    pow2[0] = p
    for e in range(1, 16):
        pow2[e] = p
        p = p * f32(2.0)

    for code in range(0, 256):
        sign_bit: i64 = (code >> 7) & 1
        exp_bits: i64 = (code >> 3) & 15
        mant: i64 = code & 7
        val: f32 = f32(0.0)
        if exp_bits == 0:
            val = (f32(mant) / f32(8.0)) * pow2[0]
        elif exp_bits == 15 and mant == 7:
            val = f32(0.0)  # E4M3 NaN encoding -> safe 0.0
        else:
            val = (f32(1.0) + f32(mant) / f32(8.0)) * pow2[exp_bits]
        if sign_bit != 0:
            val = -val
        lut[code] = val

    m: i64 = rows(w_e4m3)
    k_len: i64 = len(x)
    for r in prange(0, m):
        acc: f32 = f32(0.0)
        for k in range(0, k_len):
            blk_idx: i64 = k // 32
            sc: f32 = scales[r, blk_idx]
            w_val: f32 = lut[i64(w_e4m3[r, k]) & 255] * sc
            acc = acc + w_val * x[k]
        out[r] = acc


@verified
def moe_topk_fused_swiglu_f32(
    x: Slice[f32],
    expert_ids: Slice[i32],
    expert_weights: Slice[f32],
    w_gate: Slice3D[f32],
    w_up: Slice3D[f32],
    w_down: Slice3D[f32],
    out: MutSlice[f32],
) -> None:
    """Fused Top-K MoE Gather -> Gate+Up+SiLU -> Weighted Down-Project in 1 verified kernel!

    Collapses `top_k * 3` separate expert dispatches into 1 race-free kernel (`prange` over `d_out`).
    """
    requires(len(x) >= 1)
    requires(len(x) <= 4096)
    requires(len(out) == len(x))
    requires(len(expert_ids) >= 1)
    requires(len(expert_ids) <= 16)
    requires(len(expert_weights) == len(expert_ids))
    requires(dim0(w_gate) >= 1)
    requires(dim0(w_gate) <= 256)
    requires(dim1(w_gate) >= 1)
    requires(dim1(w_gate) <= 4096)
    requires(dim2(w_gate) == len(x))
    requires(dim0(w_up) == dim0(w_gate))
    requires(dim1(w_up) == dim1(w_gate))
    requires(dim2(w_up) == len(x))
    requires(dim0(w_down) == dim0(w_gate))
    requires(dim1(w_down) == len(x))
    requires(dim2(w_down) == dim1(w_gate))
    requires(all_in(expert_ids, 0, 255))

    n_exp: i64 = dim0(w_gate)
    d_ff: i64 = dim1(w_gate)
    d_model: i64 = len(x)
    top_k: i64 = len(expert_ids)

    # Atomic-free output-parallel `prange(0, d_model)` -> zero write races (`RULE PAR_RACE_FREE`)!
    for o in prange(0, d_model):
        acc_o: f32 = f32(0.0)
        for ki in range(0, top_k):
            eid: i64 = i64(expert_ids[ki])
            ew: f32 = expert_weights[ki]
            if eid >= 0 and eid < n_exp:
                exp_sum: f32 = f32(0.0)
                for h in range(0, d_ff):
                    g_val: f32 = f32(0.0)
                    u_val: f32 = f32(0.0)
                    for d in range(0, d_model):
                        xv: f32 = x[d]
                        g_val += w_gate[eid, h, d] * xv
                        u_val += w_up[eid, h, d] * xv
                    # SiLU(g) * u
                    sig: f32 = f32(1.0) / (f32(1.0) + exp(-g_val))
                    act: f32 = (g_val * sig) * u_val
                    exp_sum += w_down[eid, o, h] * act
                acc_o += ew * exp_sum
        out[o] = acc_o
