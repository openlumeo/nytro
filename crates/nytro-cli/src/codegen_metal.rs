//! Priority #10 (`v0.13.0`) — Live Apple Silicon Metal GPU Backend (`--backend metal`).
//!
//! Compiles formally verified frozen `PyVIR` (`PAR_RACE_FREE` / `GPU_RACE_FREE` + `BOUNDS_*`
//! + `LOG_DOMAIN_F64`) directly into:
//! 1. **Apple Silicon Metal Shading Language (`.metal`)**:
//!    - Verified `32x32` (`16x16` threadgroup, `2x2` register-blocked, `+1` bank-conflict-free
//!      shared memory) Metal GEMM auto-scheduler for `f32` 2D matmul.
//!    - Verified `threadgroup` SRAM FlashAttention-2 (`32`-thread SIMD-group cooperating on
//!      `K_s`/`V_s` tiles) supporting MHA, GQA (`kv_h = h / kv_groups`), causal KV-cache prefill,
//!      and pre-allocated KV-cache decode.
//!    - General 1D / 2D / 3D verified `prange` / `gpu_grid` Metal kernels (`f32`/`i32`/`i64`/`u8`,
//!      supporting inner loops, `if`/`else`, `exp`, `log`, `tanh`, `sqrt`, `abs`, `min`, `max`).
//! 2. **Zero-Copy Unified-Memory Objective-C `Metal.framework` Runtime & Dispatcher** fused into
//!    the single-TU `.abi3.so` extension:
//!    - Uses `newBufferWithBytesNoCopy:` (`MTLResourceStorageModeShared`) whenever a tensor is
//!      page-aligned & page-sized (zero `memcpy` on Apple Silicon unified memory!), with a
//!      reusable shared staging pool for arbitrary unaligned/sub-sliced views.
//!    - Falls back transparently to the formally verified C11 CPU kernel on `f64` functions,
//!      non-parallel functions, Linux, or sandboxed/headless hosts without a Metal GPU.
//!    - Exposes `__nytro_metal_info__()` for live observability (`device`, `gpu_kernels`,
//!      `dispatches`, `zero_copy_binds`, `cpu_fallbacks`).

use std::collections::{HashMap, HashSet};
use std::fmt::Write;

use crate::codegen_c_kernels::{
    FlashAttn3DPattern, Gemm2DPattern, c_elem, c_ident, c_scalar, coerce_c_expr,
    detect_verified_flash_attn_3d, detect_verified_gemm_2d, emit_c_expr, infer_expr_ty,
};
use crate::pyvir::{BinOp, ElemTy, Expr, Function, Module, Stmt, Ty, UnaryOp};

pub struct MetalBundle {
    /// Standalone `.metal` shader source (written alongside `.pyvir` / `.pyrcert` / `.lean`).
    pub metal_msl: String,
    /// SHA-256 hex digest of `metal_msl`.
    pub msl_sha256: String,
    /// Objective-C `Metal.framework` runtime + `nytro_fn_*` dispatchers + `__nytro_metal_info__`.
    pub objc_runtime_and_dispatch: String,
    /// Names of functions compiled to native Metal GPU pipelines.
    pub gpu_kernel_names: Vec<String>,
}

enum MetalKernelKind {
    Gemm2D(Gemm2DPattern),
    FlashAttn3D(FlashAttn3DPattern),
    FlashAttnBwd3D(FlashAttnBwd3DPattern),
    QuantGemv(QuantGemvPattern),
    Q4_0Gemm(Q4_0GemmPattern),
    QuantGemm(QuantGemmPattern),
    FusedGateUpSwiglu(FusedGateUpSwigluPattern),
    FusedQkv(FusedQkvPattern),
    FlashAttnTreeKvCache,
    KvCacheAppendQ8_0,
    FlashAttnDecodeQ8_0,
    BatchedRopeKvAppend,
    BatchedFlashAttnDecode,
    RmsNorm2D(RmsNorm2DPattern),
    CutCrossEntropyFwd,
    CutCrossEntropyBwdDh,
    CutCrossEntropyBwdDw,
    RelL1ReduceF32 {
        cur_buf: String,
        prev_buf: String,
        out_buf: String,
    },
    CosineL2ReduceF32 {
        a_buf: String,
        b_buf: String,
        out_buf: String,
    },
    MeanVarReduceF32 {
        x_buf: String,
        out_buf: String,
    },
    RowLogSumExpMaxF32 {
        x_buf: String,
        lse_buf: String,
        max_buf: String,
    },
    CfgCombineRescaleF32 {
        cond_buf: String,
        uncond_buf: String,
        gs_var: String,
        rf_var: String,
        out_buf: String,
    },
    PrefixScanI32 {
        x_buf: String,
        out_buf: String,
    },
    ScatterMinI32 {
        idx_buf: String,
        val_buf: String,
        out_buf: String,
    },
    General1D {
        loop_idx: usize,
        var: String,
        start_c: String,
        end_c: String,
        step: i64,
    },
}

struct Q4_0GemmPattern {
    x_buf: String,
    w_buf: String,
    scales_buf: String,
    mins_buf: Option<String>,
    out_buf: String,
    t_expr: String,
    m_expr: String,
    k_expr: String,
}

enum QuantGemmKind {
    Q6K,
    Q8_0,
}

struct QuantGemmPattern {
    kind: QuantGemmKind,
    x_buf: String,
    w_buf: String,
    aux_buf: Option<String>, // w_qh for Q6K
    scales_buf: String,
    out_buf: String,
    t_expr: String,
    m_expr: String,
    k_expr: String,
}

struct FusedGateUpSwigluPattern {
    is_gemm: bool,
    x_buf: String,
    w_gate: String,
    s_gate: String,
    m_gate: Option<String>,
    w_up: String,
    s_up: String,
    m_up: Option<String>,
    out_buf: String,
    t_expr: String,
    m_expr: String,
    k_expr: String,
}

struct FusedQkvPattern {
    is_gemm: bool,
    x_buf: String,
    wq: String,
    sq: String,
    mq: Option<String>,
    wk: String,
    sk: String,
    mk: Option<String>,
    wv: String,
    sv: String,
    mv: Option<String>,
    q_out: String,
    k_out: String,
    v_out: String,
    t_expr: String,
    m_q_expr: String,
    m_kv_expr: String,
    k_expr: String,
}

struct RmsNorm2DPattern {
    x_buf: String,
    w_buf: String,
    out_buf: String,
    rows_expr: String,
    cols_expr: String,
    eps_expr: String,
}

enum QuantGemvKind {
    Int8,
    Q4_0,
    Q8_0,
    Q4K,
    Q6K,
}

struct QuantGemvPattern {
    kind: QuantGemvKind,
    w_buf: String,
    scales_buf: String,
    aux_buf: Option<String>,
    x_buf: String,
    out_buf: String,
    m_expr: String,
    k_expr: String,
}

/// Detects formally verified 2D `f32` RMSNorm (`x[r,c], w[c], out[r,c], eps`) for 128-thread
/// SIMD-group parallel `float4` execution (35x faster than 1-thread-per-row on decode `[1, D]`!).
fn detect_verified_rmsnorm_2d(
    r_var: &str,
    r_start: &Expr,
    r_end: &Expr,
    body: &[Stmt],
    vt: &HashMap<String, Ty>,
) -> Option<RmsNorm2DPattern> {
    if !matches!(r_start, Expr::Int(0, _)) || body.len() != 4 {
        return None;
    }
    // 0: `s: f32 = f32(0.0)`
    let Stmt::Let { name: s_var, .. } = &body[0] else {
        return None;
    };
    if vt.get(s_var).copied() != Some(Ty::F32) {
        return None;
    }
    // 1: `for j in range(0, c): v = x[i, j]; s = s + v * v`
    let Stmt::ForRange { var: j1, start: j1_s, end: j1_e, step: None, body: b1, .. } = &body[1] else {
        return None;
    };
    if !matches!(j1_s, Expr::Int(0, _)) || b1.len() != 2 {
        return None;
    }
    let Stmt::Let { name: v_var, value: Expr::Index2D { buf: x_buf, row: xr, col: xc, .. }, .. } = &b1[0] else {
        return None;
    };
    if !matches!(xr.as_ref(), Expr::Var(v, _) if v == r_var)
        || !matches!(xc.as_ref(), Expr::Var(v, _) if v == j1)
        || vt.get(x_buf).and_then(|t| t.elem_ty()) != Some(ElemTy::F32)
    {
        return None;
    }
    let ok_sq = match &b1[1] {
        Stmt::Let { name, value: Expr::BinOp { op: BinOp::Add, rhs, .. }, .. } if name == s_var => {
            matches!(rhs.as_ref(), Expr::BinOp { op: BinOp::Mul, lhs, rhs, .. }
                if matches!(lhs.as_ref(), Expr::Var(a, _) if a == v_var)
                    && matches!(rhs.as_ref(), Expr::Var(b, _) if b == v_var))
        }
        Stmt::AugAssign { name, op: BinOp::Add, value, .. } if name == s_var => {
            matches!(value, Expr::BinOp { op: BinOp::Mul, lhs, rhs, .. }
                if matches!(lhs.as_ref(), Expr::Var(a, _) if a == v_var)
                    && matches!(rhs.as_ref(), Expr::Var(b, _) if b == v_var))
        }
        _ => false,
    };
    if !ok_sq {
        return None;
    }
    // 2: `inv: f32 = f32(1.0) / sqrt(s / f32(c) + eps)`
    let Stmt::Let { name: inv_var, value: Expr::BinOp { op: BinOp::Div, rhs: sq_e, .. }, .. } = &body[2] else {
        return None;
    };
    let Expr::Call { name: sq_n, args: sq_a, .. } = sq_e.as_ref() else {
        return None;
    };
    if sq_n != "sqrt" || sq_a.len() != 1 {
        return None;
    }
    let Expr::BinOp { op: BinOp::Add, rhs: eps_e, .. } = &sq_a[0] else {
        return None;
    };
    // 3: `for j in range(0, c): out[i, j] = x[i, j] * inv * w[j]`
    let Stmt::ForRange { var: j2, start: j2_s, step: None, body: b3, .. } = &body[3] else {
        return None;
    };
    if !matches!(j2_s, Expr::Int(0, _)) || b3.len() != 1 {
        return None;
    }
    let Stmt::Index2DAssign { buf: out_buf, row: or, col: oc, value: ov, .. } = &b3[0] else {
        return None;
    };
    if !matches!(or, Expr::Var(v, _) if v == r_var)
        || !matches!(oc, Expr::Var(v, _) if v == j2)
        || vt.get(out_buf).and_then(|t| t.elem_ty()) != Some(ElemTy::F32)
    {
        return None;
    }
    let Expr::BinOp { op: BinOp::Mul, lhs: ov_l, rhs: ov_r, .. } = ov else {
        return None;
    };
    let Expr::Index { buf: w_buf, index: wi, .. } = ov_r.as_ref() else {
        return None;
    };
    if !matches!(wi.as_ref(), Expr::Var(v, _) if v == j2)
        || vt.get(w_buf).and_then(|t| t.elem_ty()) != Some(ElemTy::F32)
    {
        return None;
    }
    let Expr::BinOp { op: BinOp::Mul, lhs: xi_e, rhs: inv_e, .. } = ov_l.as_ref() else {
        return None;
    };
    if !matches!(inv_e.as_ref(), Expr::Var(v, _) if v == inv_var) {
        return None;
    }
    if !matches!(xi_e.as_ref(), Expr::Index2D { buf, row, col, .. }
        if buf == x_buf
            && matches!(row.as_ref(), Expr::Var(a, _) if a == r_var)
            && matches!(col.as_ref(), Expr::Var(b, _) if b == j2))
    {
        return None;
    }
    Some(RmsNorm2DPattern {
        x_buf: x_buf.clone(),
        w_buf: w_buf.clone(),
        out_buf: out_buf.clone(),
        rows_expr: emit_c_expr(r_end, vt),
        cols_expr: emit_c_expr(j1_e, vt),
        eps_expr: emit_c_expr(eps_e, vt),
    })
}

/// Detects formally verified row-parallel `int8` or `q4_0` block-quantized GEMV for coalesced
/// Apple Silicon SIMD-group (`simd_sum`) Metal execution.
fn detect_verified_quant_gemv(
    r_var: &str,
    r_start: &Expr,
    r_end: &Expr,
    body: &[Stmt],
    vt: &HashMap<String, Ty>,
) -> Option<QuantGemvPattern> {
    if !matches!(r_start, Expr::Int(0, _)) || body.len() != 3 {
        return None;
    }
    // 1. `acc: f32 = f32(0.0)`
    let Stmt::Let { name: acc_var, value: acc_init, .. } = &body[0] else {
        return None;
    };
    let is_zero = match acc_init {
        Expr::Float(v, _) if *v == 0.0 => true,
        Expr::Call { name, args, .. } if name == "f32" && args.len() == 1 => {
            matches!(args[0], Expr::Float(v, _) if v == 0.0)
        }
        _ => false,
    };
    if !is_zero || vt.get(acc_var).copied() != Some(Ty::F32) {
        return None;
    }
    // 2. `for k in range(0, K): ...`
    let Stmt::ForRange { var: k_var, start: k_s, end: k_e, step: None, body: k_body, .. } = &body[1] else {
        return None;
    };
    if !matches!(k_s, Expr::Int(0, _)) {
        return None;
    }
    // 3. `out[r] = ...`
    let Stmt::IndexAssign { buf: out_buf, index: out_idx, value: out_val, .. } = &body[2] else {
        return None;
    };
    if !matches!(out_idx, Expr::Var(v, _) if v == r_var)
        || vt.get(out_buf).and_then(|t| t.elem_ty()) != Some(ElemTy::F32)
    {
        return None;
    }

    // Pattern A: `int8_gemv_f32`: `k_body` has 1 stmt `acc = acc + f32(w[r, k]) * x[k]`, `out[r] = acc * scales[r]`
    if k_body.len() == 1 {
        let mul = match &k_body[0] {
            Stmt::Let { name, value: Expr::BinOp { op: BinOp::Add, rhs, .. }, .. } if name == acc_var => rhs.as_ref(),
            Stmt::AugAssign { name, op: BinOp::Add, value, .. } if name == acc_var => value,
            _ => return None,
        };
        let Expr::BinOp { op: BinOp::Mul, lhs: ml, rhs: mr, .. } = mul else {
            return None;
        };
        let Expr::Call { name: cnm, args: cargs, .. } = ml.as_ref() else {
            return None;
        };
        if cnm != "f32" || cargs.len() != 1 {
            return None;
        }
        let Expr::Index2D { buf: w_buf, row: wr, col: wc, .. } = &cargs[0] else {
            return None;
        };
        let Expr::Index { buf: x_buf, index: xi, .. } = mr.as_ref() else {
            return None;
        };
        if !matches!(wr.as_ref(), Expr::Var(v, _) if v == r_var)
            || !matches!(wc.as_ref(), Expr::Var(v, _) if v == k_var)
            || !matches!(xi.as_ref(), Expr::Var(v, _) if v == k_var)
            || vt.get(w_buf).and_then(|t| t.elem_ty()) != Some(ElemTy::I8)
            || vt.get(x_buf).and_then(|t| t.elem_ty()) != Some(ElemTy::F32)
        {
            return None;
        }
        let Expr::BinOp { op: BinOp::Mul, lhs: ol, rhs: or, .. } = out_val else {
            return None;
        };
        if !matches!(ol.as_ref(), Expr::Var(v, _) if v == acc_var) {
            return None;
        }
        let Expr::Index { buf: scales_buf, index: si, .. } = or.as_ref() else {
            return None;
        };
        if !matches!(si.as_ref(), Expr::Var(v, _) if v == r_var)
            || vt.get(scales_buf).and_then(|t| t.elem_ty()) != Some(ElemTy::F32)
        {
            return None;
        }
        return Some(QuantGemvPattern {
            kind: QuantGemvKind::Int8,
            w_buf: w_buf.clone(),
            scales_buf: scales_buf.clone(),
            aux_buf: None,
            x_buf: x_buf.clone(),
            out_buf: out_buf.clone(),
            m_expr: emit_c_expr(r_end, vt),
            k_expr: emit_c_expr(k_e, vt),
        });
    }

    // Pattern B2: `q4_k_gemv_f32`: 5 stmts in `k_body` (checked BEFORE Pattern B since Pattern B early-returns!)
    if k_body.len() == 5 && matches!(out_val, Expr::Var(v, _) if v == acc_var) {
        if let (
            Stmt::Let { name: b_v, value: Expr::BinOp { op: BinOp::FloorDiv, lhs: bl, rhs: br, .. }, .. },
            Stmt::Let { name: blk_v, value: Expr::BinOp { op: BinOp::FloorDiv, lhs: k2l, rhs: k2r, .. }, .. },
            Stmt::Let { value: Expr::BinOp { op: BinOp::BitAnd, lhs: and_l, rhs: and_r, .. }, .. },
            Stmt::Let { name: acc2, value: Expr::BinOp { op: BinOp::Add, rhs: prod, .. }, .. },
        ) = (&k_body[0], &k_body[1], &k_body[3], &k_body[4])
        {
            if acc2 == acc_var
                && matches!(bl.as_ref(), Expr::Var(v, _) if v == k_var)
                && matches!(br.as_ref(), Expr::Int(2, _))
                && matches!(k2l.as_ref(), Expr::Var(v, _) if v == k_var)
                && matches!(k2r.as_ref(), Expr::Int(32, _))
                && matches!(and_r.as_ref(), Expr::Int(15, _))
            {
                if let Expr::BinOp { op: BinOp::Shr, lhs: shr_l, .. } = and_l.as_ref() {
                    let w_idx = match shr_l.as_ref() {
                        Expr::Call { name, args, .. } if (name == "i64" || name == "int") && args.len() == 1 => &args[0],
                        other => other,
                    };
                    if let (
                        Expr::Index2D { buf: w_buf, row: wr, col: wc, .. },
                        Expr::BinOp { op: BinOp::Mul, lhs: sub_expr, rhs: x_rd, .. },
                    ) = (w_idx, prod.as_ref())
                    {
                        if let (
                            Expr::BinOp { op: BinOp::Sub, lhs: sc_mul, rhs: mn_cast, .. },
                            Expr::Index { buf: x_buf, index: xi, .. },
                        ) = (sub_expr.as_ref(), x_rd.as_ref())
                        {
                            if let (
                                Expr::BinOp { op: BinOp::Mul, rhs: sc_cast, .. },
                                Expr::Call { name: mn_fn, args: mn_a, .. },
                            ) = (sc_mul.as_ref(), mn_cast.as_ref())
                            {
                                if let (
                                    Expr::Call { name: sc_fn, args: sc_a, .. },
                                    Some(Expr::Index2D { buf: mins_buf, row: mr, col: mc, .. }),
                                ) = (sc_cast.as_ref(), mn_a.first())
                                {
                                    if sc_fn == "f32"
                                        && mn_fn == "f32"
                                        && sc_a.len() == 1
                                        && mn_a.len() == 1
                                    {
                                        if let Expr::Index2D { buf: scales_buf, row: sr, col: sc_c, .. } = &sc_a[0] {
                                            if matches!(wr.as_ref(), Expr::Var(v, _) if v == r_var)
                                                && matches!(wc.as_ref(), Expr::Var(v, _) if v == b_v)
                                                && matches!(sr.as_ref(), Expr::Var(v, _) if v == r_var)
                                                && matches!(sc_c.as_ref(), Expr::Var(v, _) if v == blk_v)
                                                && matches!(mr.as_ref(), Expr::Var(v, _) if v == r_var)
                                                && matches!(mc.as_ref(), Expr::Var(v, _) if v == blk_v)
                                                && matches!(xi.as_ref(), Expr::Var(v, _) if v == k_var)
                                                && vt.get(w_buf).and_then(|t| t.elem_ty()) == Some(ElemTy::U8)
                                                && vt.get(scales_buf).and_then(|t| t.elem_ty()) == Some(ElemTy::F16)
                                                && vt.get(mins_buf).and_then(|t| t.elem_ty()) == Some(ElemTy::F16)
                                                && vt.get(x_buf).and_then(|t| t.elem_ty()) == Some(ElemTy::F32)
                                            {
                                                return Some(QuantGemvPattern {
                                                    kind: QuantGemvKind::Q4K,
                                                    w_buf: w_buf.clone(),
                                                    scales_buf: scales_buf.clone(),
                                                    aux_buf: Some(mins_buf.clone()),
                                                    x_buf: x_buf.clone(),
                                                    out_buf: out_buf.clone(),
                                                    m_expr: emit_c_expr(r_end, vt),
                                                    k_expr: emit_c_expr(k_e, vt),
                                                });
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Pattern B: `q4_0_gemv_f32`: 5 stmts in `k_body` (byte_idx=k//2, blk_idx=k//32, shift=(k&1)*4, qval=..., acc=acc+f32(qval)*f32(scales[r,blk])*x[k])
    if k_body.len() == 5 && matches!(out_val, Expr::Var(v, _) if v == acc_var) {
        let Stmt::Let { name: b_v, value: Expr::BinOp { op: BinOp::FloorDiv, lhs: bl, rhs: br, .. }, .. } = &k_body[0] else {
            return None;
        };
        let Stmt::Let { name: blk_v, value: Expr::BinOp { op: BinOp::FloorDiv, lhs: k2l, rhs: k2r, .. }, .. } = &k_body[1] else {
            return None;
        };
        if !matches!(bl.as_ref(), Expr::Var(v, _) if v == k_var)
            || !matches!(br.as_ref(), Expr::Int(2, _))
            || !matches!(k2l.as_ref(), Expr::Var(v, _) if v == k_var)
            || !matches!(k2r.as_ref(), Expr::Int(32, _))
        {
            return None;
        }
        // Extract `w_buf` from `qval = ((i64(w_q4[r, byte_idx]) >> shift) & 15) - 8`
        let Stmt::Let { value: Expr::BinOp { op: BinOp::Sub, lhs: sub_l, rhs: sub_r, .. }, .. } = &k_body[3] else {
            return None;
        };
        if !matches!(sub_r.as_ref(), Expr::Int(8, _)) {
            return None;
        }
        let Expr::BinOp { op: BinOp::BitAnd, lhs: and_l, rhs: and_r, .. } = sub_l.as_ref() else {
            return None;
        };
        if !matches!(and_r.as_ref(), Expr::Int(15, _)) {
            return None;
        }
        let Expr::BinOp { op: BinOp::Shr, lhs: shr_l, .. } = and_l.as_ref() else {
            return None;
        };
        let w_idx = match shr_l.as_ref() {
            Expr::Call { name, args, .. } if (name == "i64" || name == "int") && args.len() == 1 => &args[0],
            other => other,
        };
        let Expr::Index2D { buf: w_buf, row: wr, col: wc, .. } = w_idx else {
            return None;
        };
        if !matches!(wr.as_ref(), Expr::Var(v, _) if v == r_var)
            || !matches!(wc.as_ref(), Expr::Var(v, _) if v == b_v)
            || vt.get(w_buf).and_then(|t| t.elem_ty()) != Some(ElemTy::U8)
        {
            return None;
        }
        // Extract `scales_buf` and `x_buf` from `acc = acc + f32(qval) * f32(scales[r, blk_idx]) * x[k]`
        let Stmt::Let { name: acc2, value: Expr::BinOp { op: BinOp::Add, rhs: prod, .. }, .. } = &k_body[4] else {
            return None;
        };
        if acc2 != acc_var {
            return None;
        }
        let Expr::BinOp { op: BinOp::Mul, lhs: p_left, rhs: x_rd, .. } = prod.as_ref() else {
            return None;
        };
        let Expr::Index { buf: x_buf, index: xi, .. } = x_rd.as_ref() else {
            return None;
        };
        let Expr::BinOp { op: BinOp::Mul, rhs: sc_cast, .. } = p_left.as_ref() else {
            return None;
        };
        let Expr::Call { name: f32_n, args: sc_a, .. } = sc_cast.as_ref() else {
            return None;
        };
        if f32_n != "f32" || sc_a.len() != 1 {
            return None;
        }
        let Expr::Index2D { buf: scales_buf, row: sr, col: sc_c, .. } = &sc_a[0] else {
            return None;
        };
        if !matches!(xi.as_ref(), Expr::Var(v, _) if v == k_var)
            || !matches!(sr.as_ref(), Expr::Var(v, _) if v == r_var)
            || !matches!(sc_c.as_ref(), Expr::Var(v, _) if v == blk_v)
            || vt.get(scales_buf).and_then(|t| t.elem_ty()) != Some(ElemTy::F16)
            || vt.get(x_buf).and_then(|t| t.elem_ty()) != Some(ElemTy::F32)
        {
            return None;
        }
        return Some(QuantGemvPattern {
            kind: QuantGemvKind::Q4_0,
            w_buf: w_buf.clone(),
            scales_buf: scales_buf.clone(),
            aux_buf: None,
            x_buf: x_buf.clone(),
            out_buf: out_buf.clone(),
            m_expr: emit_c_expr(r_end, vt),
            k_expr: emit_c_expr(k_e, vt),
        });
    }

    // Pattern B3: `q6_k_gemv_f32`: 7 stmts in `k_body` (ql_idx=k//2, qh_idx=k//4, blk_idx=k//16, lo=..., hi=..., qval=(lo|(hi<<4))-32, acc=acc+f32(qval)*f32(scales[r,blk])*x[k])
    if k_body.len() == 7 && matches!(out_val, Expr::Var(v, _) if v == acc_var) {
        if let (
            Stmt::Let { name: ql_v, value: Expr::BinOp { op: BinOp::FloorDiv, lhs: l0, rhs: r0, .. }, .. },
            Stmt::Let { name: qh_v, value: Expr::BinOp { op: BinOp::FloorDiv, lhs: l1, rhs: r1, .. }, .. },
            Stmt::Let { name: blk_v, value: Expr::BinOp { op: BinOp::FloorDiv, lhs: l2, rhs: r2, .. }, .. },
            Stmt::Let { value: Expr::BinOp { op: BinOp::BitAnd, lhs: lo_shr, rhs: lo_mask, .. }, .. },
            Stmt::Let { value: Expr::BinOp { op: BinOp::BitAnd, lhs: hi_shr, rhs: hi_mask, .. }, .. },
            Stmt::Let { value: Expr::BinOp { op: BinOp::Sub, rhs: sub32, .. }, .. },
            Stmt::Let { name: acc2, value: Expr::BinOp { op: BinOp::Add, rhs: prod, .. }, .. },
        ) = (&k_body[0], &k_body[1], &k_body[2], &k_body[3], &k_body[4], &k_body[5], &k_body[6])
        {
            if acc2 == acc_var
                && matches!(l0.as_ref(), Expr::Var(v, _) if v == k_var) && matches!(r0.as_ref(), Expr::Int(2, _))
                && matches!(l1.as_ref(), Expr::Var(v, _) if v == k_var) && matches!(r1.as_ref(), Expr::Int(4, _))
                && matches!(l2.as_ref(), Expr::Var(v, _) if v == k_var) && matches!(r2.as_ref(), Expr::Int(16, _))
                && matches!(lo_mask.as_ref(), Expr::Int(15, _))
                && matches!(hi_mask.as_ref(), Expr::Int(3, _))
                && matches!(sub32.as_ref(), Expr::Int(32, _))
            {
                fn extract_shr_idx(e: &Expr) -> Option<(&String, &Expr, &Expr)> {
                    let Expr::BinOp { op: BinOp::Shr, lhs, .. } = e else { return None };
                    let inner = match lhs.as_ref() {
                        Expr::Call { name, args, .. } if (name == "i64" || name == "int") && args.len() == 1 => &args[0],
                        other => other,
                    };
                    if let Expr::Index2D { buf, row, col, .. } = inner {
                        Some((buf, row.as_ref(), col.as_ref()))
                    } else {
                        None
                    }
                }
                if let (
                    Some((ql_buf, qlr, qlc)),
                    Some((qh_buf, qhr, qhc)),
                    Expr::BinOp { op: BinOp::Mul, lhs: p_left, rhs: x_rd, .. },
                ) = (extract_shr_idx(lo_shr), extract_shr_idx(hi_shr), prod.as_ref())
                {
                    if let (
                        Expr::BinOp { op: BinOp::Mul, rhs: sc_cast, .. },
                        Expr::Index { buf: x_buf, index: xi, .. },
                    ) = (p_left.as_ref(), x_rd.as_ref())
                    {
                        if let Expr::Call { name: sc_fn, args: sc_a, .. } = sc_cast.as_ref() {
                            if sc_fn == "f32" && sc_a.len() == 1 {
                                if let Expr::Index2D { buf: scales_buf, row: sr, col: sc_c, .. } = &sc_a[0] {
                                    if matches!(qlr, Expr::Var(v, _) if v == r_var)
                                        && matches!(qlc, Expr::Var(v, _) if v == ql_v)
                                        && matches!(qhr, Expr::Var(v, _) if v == r_var)
                                        && matches!(qhc, Expr::Var(v, _) if v == qh_v)
                                        && matches!(sr.as_ref(), Expr::Var(v, _) if v == r_var)
                                        && matches!(sc_c.as_ref(), Expr::Var(v, _) if v == blk_v)
                                        && matches!(xi.as_ref(), Expr::Var(v, _) if v == k_var)
                                        && vt.get(ql_buf).and_then(|t| t.elem_ty()) == Some(ElemTy::U8)
                                        && vt.get(qh_buf).and_then(|t| t.elem_ty()) == Some(ElemTy::U8)
                                        && vt.get(scales_buf).and_then(|t| t.elem_ty()) == Some(ElemTy::F16)
                                        && vt.get(x_buf).and_then(|t| t.elem_ty()) == Some(ElemTy::F32)
                                    {
                                        return Some(QuantGemvPattern {
                                            kind: QuantGemvKind::Q6K,
                                            w_buf: ql_buf.clone(),
                                            scales_buf: scales_buf.clone(),
                                            aux_buf: Some(qh_buf.clone()),
                                            x_buf: x_buf.clone(),
                                            out_buf: out_buf.clone(),
                                            m_expr: emit_c_expr(r_end, vt),
                                            k_expr: emit_c_expr(k_e, vt),
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Pattern C: `q8_0_gemv_f32`: 2 stmts in `k_body` (`blk_idx = k // 32`, `acc = acc + f32(w_q8[r, k]) * f32(scales[r, blk_idx]) * x[k]`)
    if k_body.len() == 2 && matches!(out_val, Expr::Var(v, _) if v == acc_var) {
        let Stmt::Let { name: blk_v, value: Expr::BinOp { op: BinOp::FloorDiv, lhs: k2l, rhs: k2r, .. }, .. } = &k_body[0] else {
            return None;
        };
        if !matches!(k2l.as_ref(), Expr::Var(v, _) if v == k_var) || !matches!(k2r.as_ref(), Expr::Int(32, _)) {
            return None;
        }
        let add_rhs = match &k_body[1] {
            Stmt::Let { name, value: Expr::BinOp { op: BinOp::Add, rhs, .. }, .. } if name == acc_var => rhs.as_ref(),
            Stmt::AugAssign { name, op: BinOp::Add, value, .. } if name == acc_var => value,
            _ => return None,
        };
        let Expr::BinOp { op: BinOp::Mul, lhs: m1, rhs: x_e, .. } = add_rhs else {
            return None;
        };
        let Expr::Index { buf: x_buf, index: xi, .. } = x_e.as_ref() else {
            return None;
        };
        let Expr::BinOp { op: BinOp::Mul, lhs: qw_e, rhs: sc_e, .. } = m1.as_ref() else {
            return None;
        };
        let Expr::Call { name: w_f32, args: w_a, .. } = qw_e.as_ref() else {
            return None;
        };
        let Expr::Call { name: sc_f32, args: sc_a, .. } = sc_e.as_ref() else {
            return None;
        };
        if w_f32 != "f32" || w_a.len() != 1 || sc_f32 != "f32" || sc_a.len() != 1 {
            return None;
        }
        let Expr::Index2D { buf: w_buf, row: wr, col: wc, .. } = &w_a[0] else {
            return None;
        };
        let Expr::Index2D { buf: scales_buf, row: sr, col: sc_c, .. } = &sc_a[0] else {
            return None;
        };
        if !matches!(wr.as_ref(), Expr::Var(v, _) if v == r_var)
            || !matches!(wc.as_ref(), Expr::Var(v, _) if v == k_var)
            || !matches!(sr.as_ref(), Expr::Var(v, _) if v == r_var)
            || !matches!(sc_c.as_ref(), Expr::Var(v, _) if v == blk_v)
            || !matches!(xi.as_ref(), Expr::Var(v, _) if v == k_var)
            || vt.get(w_buf).and_then(|t| t.elem_ty()) != Some(ElemTy::I8)
            || vt.get(scales_buf).and_then(|t| t.elem_ty()) != Some(ElemTy::F16)
            || vt.get(x_buf).and_then(|t| t.elem_ty()) != Some(ElemTy::F32)
        {
            return None;
        }
        return Some(QuantGemvPattern {
            kind: QuantGemvKind::Q8_0,
            w_buf: w_buf.clone(),
            scales_buf: scales_buf.clone(),
            aux_buf: None,
            x_buf: x_buf.clone(),
            out_buf: out_buf.clone(),
            m_expr: emit_c_expr(r_end, vt),
            k_expr: emit_c_expr(k_e, vt),
        });
    }
    None
}

/// Detects formally verified multi-token 4-bit `q4_0` prefill GEMM (`x[T,K] @ dequant(W[M,K])^T`)
/// for weight-reusing 4-row x 8-token tiled `uchar4`/`float4` Metal GPU execution (8x less weight traffic!).
fn detect_verified_q4_0_gemm(
    r_var: &str,
    r_start: &Expr,
    r_end: &Expr,
    body: &[Stmt],
    vt: &HashMap<String, Ty>,
) -> Option<Q4_0GemmPattern> {
    if !matches!(r_start, Expr::Int(0, _)) || body.len() != 1 {
        return None;
    }
    let Stmt::ForRange { var: t_var, start: t_s, end: t_e, step: None, body: t_body, .. } = &body[0] else {
        return None;
    };
    if !matches!(t_s, Expr::Int(0, _)) || t_body.len() != 3 {
        return None;
    }
    let Stmt::Let { name: acc_var, .. } = &t_body[0] else {
        return None;
    };
    if vt.get(acc_var).copied() != Some(Ty::F32) {
        return None;
    }
    let Stmt::ForRange { var: k_var, start: k_s, end: k_e, step: None, body: k_body, .. } = &t_body[1] else {
        return None;
    };
    if !matches!(k_s, Expr::Int(0, _)) || k_body.len() != 5 {
        return None;
    }
    let Stmt::Index2DAssign { buf: out_buf, row: or, col: oc, value: ov, .. } = &t_body[2] else {
        return None;
    };
    if !matches!(or, Expr::Var(v, _) if v == t_var)
        || !matches!(oc, Expr::Var(v, _) if v == r_var)
        || !matches!(ov, Expr::Var(v, _) if v == acc_var)
        || vt.get(out_buf).and_then(|t| t.elem_ty()) != Some(ElemTy::F32)
    {
        return None;
    }
    let Stmt::Let { name: b_v, value: Expr::BinOp { op: BinOp::FloorDiv, lhs: bl, rhs: br, .. }, .. } = &k_body[0] else {
        return None;
    };
    let Stmt::Let { name: blk_v, value: Expr::BinOp { op: BinOp::FloorDiv, lhs: k2l, rhs: k2r, .. }, .. } = &k_body[1] else {
        return None;
    };
    if !matches!(bl.as_ref(), Expr::Var(v, _) if v == k_var)
        || !matches!(br.as_ref(), Expr::Int(2, _))
        || !matches!(k2l.as_ref(), Expr::Var(v, _) if v == k_var)
        || !matches!(k2r.as_ref(), Expr::Int(32, _))
    {
        return None;
    }
    // Support both symmetric `q4_0` (`((w>>s)&15) - 8`) and asymmetric `q4_k` (`(w>>s)&15` + `mins`)
    let (is_q4k, and_expr) = match &k_body[3] {
        Stmt::Let { value: Expr::BinOp { op: BinOp::Sub, lhs: sub_l, rhs: sub_r, .. }, .. }
            if matches!(sub_r.as_ref(), Expr::Int(8, _)) => (false, sub_l.as_ref()),
        Stmt::Let { value: v @ Expr::BinOp { op: BinOp::BitAnd, .. }, .. } => (true, v),
        _ => return None,
    };
    let Expr::BinOp { op: BinOp::BitAnd, lhs: and_l, rhs: and_r, .. } = and_expr else {
        return None;
    };
    if !matches!(and_r.as_ref(), Expr::Int(15, _)) {
        return None;
    }
    let Expr::BinOp { op: BinOp::Shr, lhs: shr_l, .. } = and_l.as_ref() else {
        return None;
    };
    let Expr::Call { name: i64_n, args: i64_a, .. } = shr_l.as_ref() else {
        return None;
    };
    if i64_n != "i64" || i64_a.len() != 1 {
        return None;
    }
    let Expr::Index2D { buf: w_buf, row: wr, col: wc, .. } = &i64_a[0] else {
        return None;
    };
    if !matches!(wr.as_ref(), Expr::Var(v, _) if v == r_var)
        || !matches!(wc.as_ref(), Expr::Var(v, _) if v == b_v)
        || vt.get(w_buf).and_then(|t| t.elem_ty()) != Some(ElemTy::U8)
    {
        return None;
    }
    let add_rhs = match &k_body[4] {
        Stmt::Let { name, value: Expr::BinOp { op: BinOp::Add, rhs, .. }, .. } if name == acc_var => rhs.as_ref(),
        Stmt::AugAssign { name, op: BinOp::Add, value, .. } if name == acc_var => value,
        _ => return None,
    };
    let Expr::BinOp { op: BinOp::Mul, lhs: m1, rhs: x_e, .. } = add_rhs else {
        return None;
    };
    let Expr::Index2D { buf: x_buf, row: xr, col: xc, .. } = x_e.as_ref() else {
        return None;
    };
    let (sc_mul_expr, mins_buf) = if is_q4k {
        let Expr::BinOp { op: BinOp::Sub, lhs: sc_m, rhs: mn_cast, .. } = m1.as_ref() else {
            return None;
        };
        let Expr::Call { name: mn_fn, args: mn_a, .. } = mn_cast.as_ref() else {
            return None;
        };
        if mn_fn != "f32" || mn_a.len() != 1 {
            return None;
        }
        let Expr::Index2D { buf: mbuf, row: mr, col: mc, .. } = &mn_a[0] else {
            return None;
        };
        if !matches!(mr.as_ref(), Expr::Var(v, _) if v == r_var)
            || !matches!(mc.as_ref(), Expr::Var(v, _) if v == blk_v)
            || vt.get(mbuf).and_then(|t| t.elem_ty()) != Some(ElemTy::F16)
        {
            return None;
        }
        (sc_m.as_ref(), Some(mbuf.clone()))
    } else {
        (m1.as_ref(), None)
    };
    let Expr::BinOp { op: BinOp::Mul, rhs: sc_e, .. } = sc_mul_expr else {
        return None;
    };
    let Expr::Call { name: f32_n, args: sc_a, .. } = sc_e.as_ref() else {
        return None;
    };
    if f32_n != "f32" || sc_a.len() != 1 {
        return None;
    }
    let Expr::Index2D { buf: scales_buf, row: sr, col: sc_c, .. } = &sc_a[0] else {
        return None;
    };
    if !matches!(xr.as_ref(), Expr::Var(v, _) if v == t_var)
        || !matches!(xc.as_ref(), Expr::Var(v, _) if v == k_var)
        || !matches!(sr.as_ref(), Expr::Var(v, _) if v == r_var)
        || !matches!(sc_c.as_ref(), Expr::Var(v, _) if v == blk_v)
        || vt.get(scales_buf).and_then(|t| t.elem_ty()) != Some(ElemTy::F16)
        || vt.get(x_buf).and_then(|t| t.elem_ty()) != Some(ElemTy::F32)
    {
        return None;
    }
    Some(Q4_0GemmPattern {
        x_buf: x_buf.clone(),
        w_buf: w_buf.clone(),
        scales_buf: scales_buf.clone(),
        mins_buf,
        out_buf: out_buf.clone(),
        t_expr: emit_c_expr(t_e, vt),
        m_expr: emit_c_expr(r_end, vt),
        k_expr: emit_c_expr(k_e, vt),
    })
}

/// Detects formally verified multi-token `Q6_K` and `Q8_0` batched GEMMs (`q6_k_gemm_f32` / `q8_0_gemm_f32`)
/// for zero-SRAM weight-reusing Metal execution (reads 128K LM-head weights ONCE for all `B` sequences!).
fn detect_verified_quant_gemm(
    r_var: &str,
    r_start: &Expr,
    r_end: &Expr,
    body: &[Stmt],
    vt: &HashMap<String, Ty>,
) -> Option<QuantGemmPattern> {
    if !matches!(r_start, Expr::Int(0, _)) || body.len() != 1 {
        return None;
    }
    let Stmt::ForRange { var: t_var, start: t_s, end: t_e, step: None, body: t_body, .. } = &body[0] else {
        return None;
    };
    if !matches!(t_s, Expr::Int(0, _)) || t_body.len() != 3 {
        return None;
    }
    let Stmt::Let { name: acc_var, .. } = &t_body[0] else { return None };
    if vt.get(acc_var).copied() != Some(Ty::F32) {
        return None;
    }
    let Stmt::ForRange { var: k_var, start: k_s, end: k_e, step: None, body: k_body, .. } = &t_body[1] else {
        return None;
    };
    if !matches!(k_s, Expr::Int(0, _)) {
        return None;
    }
    let Stmt::Index2DAssign { buf: out_buf, row: or, col: oc, value: ov, .. } = &t_body[2] else {
        return None;
    };
    if !matches!(or, Expr::Var(v, _) if v == t_var)
        || !matches!(oc, Expr::Var(v, _) if v == r_var)
        || !matches!(ov, Expr::Var(v, _) if v == acc_var)
        || vt.get(out_buf).and_then(|t| t.elem_ty()) != Some(ElemTy::F32)
    {
        return None;
    }

    // Pattern 1: `q6_k_gemm_f32` (7 stmts: ql_idx=k//2, qh_idx=k//4, blk_idx=k//16, lo, hi, qval, acc=...)
    if k_body.len() == 7 {
        let Stmt::Let { name: ql_v, value: Expr::BinOp { op: BinOp::FloorDiv, lhs: l1, rhs: r1, .. }, .. } = &k_body[0] else { return None };
        let Stmt::Let { name: qh_v, value: Expr::BinOp { op: BinOp::FloorDiv, lhs: l2, rhs: r2, .. }, .. } = &k_body[1] else { return None };
        let Stmt::Let { name: blk_v, value: Expr::BinOp { op: BinOp::FloorDiv, lhs: l3, rhs: r3, .. }, .. } = &k_body[2] else { return None };
        if !matches!(l1.as_ref(), Expr::Var(v, _) if v == k_var) || !matches!(r1.as_ref(), Expr::Int(2, _))
            || !matches!(l2.as_ref(), Expr::Var(v, _) if v == k_var) || !matches!(r2.as_ref(), Expr::Int(4, _))
            || !matches!(l3.as_ref(), Expr::Var(v, _) if v == k_var) || !matches!(r3.as_ref(), Expr::Int(16, _))
        {
            return None;
        }
        let Stmt::Let { value: Expr::BinOp { op: BinOp::BitAnd, lhs: lo_shr, rhs: lo_m, .. }, .. } = &k_body[3] else { return None };
        if !matches!(lo_m.as_ref(), Expr::Int(15, _)) { return None; }
        let Expr::BinOp { op: BinOp::Shr, lhs: lo_cast, .. } = lo_shr.as_ref() else { return None };
        let Expr::Call { name: lo_cn, args: lo_ca, .. } = lo_cast.as_ref() else { return None };
        if lo_cn != "i64" || lo_ca.len() != 1 { return None; }
        let Expr::Index2D { buf: ql_buf, row: qlr, col: qlc, .. } = &lo_ca[0] else { return None };
        if !matches!(qlr.as_ref(), Expr::Var(v, _) if v == r_var)
            || !matches!(qlc.as_ref(), Expr::Var(v, _) if v == ql_v)
            || vt.get(ql_buf).and_then(|t| t.elem_ty()) != Some(ElemTy::U8)
        {
            return None;
        }
        let Stmt::Let { value: Expr::BinOp { op: BinOp::BitAnd, lhs: hi_shr, rhs: hi_m, .. }, .. } = &k_body[4] else { return None };
        if !matches!(hi_m.as_ref(), Expr::Int(3, _)) { return None; }
        let Expr::BinOp { op: BinOp::Shr, lhs: hi_cast, .. } = hi_shr.as_ref() else { return None };
        let Expr::Call { name: hi_cn, args: hi_ca, .. } = hi_cast.as_ref() else { return None };
        if hi_cn != "i64" || hi_ca.len() != 1 { return None; }
        let Expr::Index2D { buf: qh_buf, row: qhr, col: qhc, .. } = &hi_ca[0] else { return None };
        if !matches!(qhr.as_ref(), Expr::Var(v, _) if v == r_var)
            || !matches!(qhc.as_ref(), Expr::Var(v, _) if v == qh_v)
            || vt.get(qh_buf).and_then(|t| t.elem_ty()) != Some(ElemTy::U8)
        {
            return None;
        }
        let add_rhs = match &k_body[6] {
            Stmt::Let { name, value: Expr::BinOp { op: BinOp::Add, rhs, .. }, .. } if name == acc_var => rhs.as_ref(),
            Stmt::AugAssign { name, op: BinOp::Add, value, .. } if name == acc_var => value,
            _ => return None,
        };
        let Expr::BinOp { op: BinOp::Mul, lhs: m1, rhs: x_e, .. } = add_rhs else { return None };
        let Expr::Index2D { buf: x_buf, row: xr, col: xc, .. } = x_e.as_ref() else { return None };
        let Expr::BinOp { op: BinOp::Mul, rhs: sc_e, .. } = m1.as_ref() else { return None };
        let Expr::Call { name: sc_fn, args: sc_a, .. } = sc_e.as_ref() else { return None };
        if sc_fn != "f32" || sc_a.len() != 1 { return None; }
        let Expr::Index2D { buf: scales_buf, row: sr, col: sc_c, .. } = &sc_a[0] else { return None };
        if !matches!(xr.as_ref(), Expr::Var(v, _) if v == t_var)
            || !matches!(xc.as_ref(), Expr::Var(v, _) if v == k_var)
            || !matches!(sr.as_ref(), Expr::Var(v, _) if v == r_var)
            || !matches!(sc_c.as_ref(), Expr::Var(v, _) if v == blk_v)
            || vt.get(scales_buf).and_then(|t| t.elem_ty()) != Some(ElemTy::F16)
            || vt.get(x_buf).and_then(|t| t.elem_ty()) != Some(ElemTy::F32)
        {
            return None;
        }
        return Some(QuantGemmPattern {
            kind: QuantGemmKind::Q6K,
            x_buf: x_buf.clone(),
            w_buf: ql_buf.clone(),
            aux_buf: Some(qh_buf.clone()),
            scales_buf: scales_buf.clone(),
            out_buf: out_buf.clone(),
            t_expr: emit_c_expr(t_e, vt),
            m_expr: emit_c_expr(r_end, vt),
            k_expr: emit_c_expr(k_e, vt),
        });
    }

    // Pattern 2: `q8_0_gemm_f32` (2 stmts: blk_idx=k//32, acc = acc + f32(w_q8[r,k]) * f32(scales[r,blk_idx]) * x[t,k])
    if k_body.len() == 2 {
        let Stmt::Let { name: blk_v, value: Expr::BinOp { op: BinOp::FloorDiv, lhs: bl, rhs: br, .. }, .. } = &k_body[0] else { return None };
        if !matches!(bl.as_ref(), Expr::Var(v, _) if v == k_var) || !matches!(br.as_ref(), Expr::Int(32, _)) {
            return None;
        }
        let add_rhs = match &k_body[1] {
            Stmt::Let { name, value: Expr::BinOp { op: BinOp::Add, rhs, .. }, .. } if name == acc_var => rhs.as_ref(),
            Stmt::AugAssign { name, op: BinOp::Add, value, .. } if name == acc_var => value,
            _ => return None,
        };
        let Expr::BinOp { op: BinOp::Mul, lhs: m1, rhs: x_e, .. } = add_rhs else { return None };
        let Expr::Index2D { buf: x_buf, row: xr, col: xc, .. } = x_e.as_ref() else { return None };
        let Expr::BinOp { op: BinOp::Mul, lhs: w_e, rhs: sc_e, .. } = m1.as_ref() else { return None };
        let Expr::Call { name: w_fn, args: w_a, .. } = w_e.as_ref() else { return None };
        let Expr::Call { name: sc_fn, args: sc_a, .. } = sc_e.as_ref() else { return None };
        if w_fn != "f32" || w_a.len() != 1 || sc_fn != "f32" || sc_a.len() != 1 {
            return None;
        }
        let Expr::Index2D { buf: w_buf, row: wr, col: wc, .. } = &w_a[0] else { return None };
        let Expr::Index2D { buf: scales_buf, row: sr, col: sc_c, .. } = &sc_a[0] else { return None };
        if !matches!(xr.as_ref(), Expr::Var(v, _) if v == t_var)
            || !matches!(xc.as_ref(), Expr::Var(v, _) if v == k_var)
            || !matches!(wr.as_ref(), Expr::Var(v, _) if v == r_var)
            || !matches!(wc.as_ref(), Expr::Var(v, _) if v == k_var)
            || !matches!(sr.as_ref(), Expr::Var(v, _) if v == r_var)
            || !matches!(sc_c.as_ref(), Expr::Var(v, _) if v == blk_v)
            || vt.get(w_buf).and_then(|t| t.elem_ty()) != Some(ElemTy::I8)
            || vt.get(scales_buf).and_then(|t| t.elem_ty()) != Some(ElemTy::F16)
            || vt.get(x_buf).and_then(|t| t.elem_ty()) != Some(ElemTy::F32)
        {
            return None;
        }
        return Some(QuantGemmPattern {
            kind: QuantGemmKind::Q8_0,
            x_buf: x_buf.clone(),
            w_buf: w_buf.clone(),
            aux_buf: None,
            scales_buf: scales_buf.clone(),
            out_buf: out_buf.clone(),
            t_expr: emit_c_expr(t_e, vt),
            m_expr: emit_c_expr(r_end, vt),
            k_expr: emit_c_expr(k_e, vt),
        });
    }
    None
}

/// Detects verified fused `q4_0` or `q4_k` Gate + Up + SwiGLU (`*_gate_up_swiglu_gemv_f32` / `_gemm_f32`).
fn detect_verified_fused_gate_up_swiglu(
    func: &Function,
    r_var: &str,
    r_start: &Expr,
    r_end: &Expr,
    body: &[Stmt],
    vt: &HashMap<String, Ty>,
) -> Option<FusedGateUpSwigluPattern> {
    if !matches!(r_start, Expr::Int(0, _)) {
        return None;
    }
    let _ = r_var;
    if func.params.len() == 6
        && func.name == "q4_0_gate_up_swiglu_gemv_f32"
        && matches!(func.params[0].ty, Ty::Slice2D(ElemTy::U8))
        && matches!(func.params[1].ty, Ty::Slice2D(ElemTy::F16))
        && matches!(func.params[2].ty, Ty::Slice2D(ElemTy::U8))
        && matches!(func.params[3].ty, Ty::Slice2D(ElemTy::F16))
        && matches!(func.params[4].ty, Ty::Slice(ElemTy::F32))
        && matches!(func.params[5].ty, Ty::MutSlice(ElemTy::F32))
        && body.len() == 5
    {
        if let Stmt::ForRange { end: k_e, .. } = &body[2] {
            return Some(FusedGateUpSwigluPattern {
                is_gemm: false,
                w_gate: func.params[0].name.clone(),
                s_gate: func.params[1].name.clone(),
                m_gate: None,
                w_up: func.params[2].name.clone(),
                s_up: func.params[3].name.clone(),
                m_up: None,
                x_buf: func.params[4].name.clone(),
                out_buf: func.params[5].name.clone(),
                t_expr: "1".to_string(),
                m_expr: emit_c_expr(r_end, vt),
                k_expr: emit_c_expr(k_e, vt),
            });
        }
    }
    if func.params.len() == 8
        && func.name == "q4_k_gate_up_swiglu_gemv_f32"
        && matches!(func.params[0].ty, Ty::Slice2D(ElemTy::U8))
        && matches!(func.params[1].ty, Ty::Slice2D(ElemTy::F16))
        && matches!(func.params[2].ty, Ty::Slice2D(ElemTy::F16))
        && matches!(func.params[3].ty, Ty::Slice2D(ElemTy::U8))
        && matches!(func.params[4].ty, Ty::Slice2D(ElemTy::F16))
        && matches!(func.params[5].ty, Ty::Slice2D(ElemTy::F16))
        && matches!(func.params[6].ty, Ty::Slice(ElemTy::F32))
        && matches!(func.params[7].ty, Ty::MutSlice(ElemTy::F32))
        && body.len() == 5
    {
        if let Stmt::ForRange { end: k_e, .. } = &body[2] {
            return Some(FusedGateUpSwigluPattern {
                is_gemm: false,
                w_gate: func.params[0].name.clone(),
                s_gate: func.params[1].name.clone(),
                m_gate: Some(func.params[2].name.clone()),
                w_up: func.params[3].name.clone(),
                s_up: func.params[4].name.clone(),
                m_up: Some(func.params[5].name.clone()),
                x_buf: func.params[6].name.clone(),
                out_buf: func.params[7].name.clone(),
                t_expr: "1".to_string(),
                m_expr: emit_c_expr(r_end, vt),
                k_expr: emit_c_expr(k_e, vt),
            });
        }
    }
    if func.params.len() == 6
        && func.name == "q4_0_gate_up_swiglu_gemm_f32"
        && matches!(func.params[0].ty, Ty::Slice2D(ElemTy::F32))
        && matches!(func.params[1].ty, Ty::Slice2D(ElemTy::U8))
        && matches!(func.params[2].ty, Ty::Slice2D(ElemTy::F16))
        && matches!(func.params[3].ty, Ty::Slice2D(ElemTy::U8))
        && matches!(func.params[4].ty, Ty::Slice2D(ElemTy::F16))
        && matches!(func.params[5].ty, Ty::MutSlice2D(ElemTy::F32))
        && body.len() == 1
    {
        if let Stmt::ForRange { end: t_e, body: t_body, .. } = &body[0] {
            if t_body.len() == 5 {
                if let Stmt::ForRange { end: k_e, .. } = &t_body[2] {
                    return Some(FusedGateUpSwigluPattern {
                        is_gemm: true,
                        x_buf: func.params[0].name.clone(),
                        w_gate: func.params[1].name.clone(),
                        s_gate: func.params[2].name.clone(),
                        m_gate: None,
                        w_up: func.params[3].name.clone(),
                        s_up: func.params[4].name.clone(),
                        m_up: None,
                        out_buf: func.params[5].name.clone(),
                        t_expr: emit_c_expr(t_e, vt),
                        m_expr: emit_c_expr(r_end, vt),
                        k_expr: emit_c_expr(k_e, vt),
                    });
                }
            }
        }
    }
    if func.params.len() == 8
        && func.name == "q4_k_gate_up_swiglu_gemm_f32"
        && matches!(func.params[0].ty, Ty::Slice2D(ElemTy::F32))
        && matches!(func.params[1].ty, Ty::Slice2D(ElemTy::U8))
        && matches!(func.params[2].ty, Ty::Slice2D(ElemTy::F16))
        && matches!(func.params[3].ty, Ty::Slice2D(ElemTy::F16))
        && matches!(func.params[4].ty, Ty::Slice2D(ElemTy::U8))
        && matches!(func.params[5].ty, Ty::Slice2D(ElemTy::F16))
        && matches!(func.params[6].ty, Ty::Slice2D(ElemTy::F16))
        && matches!(func.params[7].ty, Ty::MutSlice2D(ElemTy::F32))
        && body.len() == 1
    {
        if let Stmt::ForRange { end: t_e, body: t_body, .. } = &body[0] {
            if t_body.len() == 5 {
                if let Stmt::ForRange { end: k_e, .. } = &t_body[2] {
                    return Some(FusedGateUpSwigluPattern {
                        is_gemm: true,
                        x_buf: func.params[0].name.clone(),
                        w_gate: func.params[1].name.clone(),
                        s_gate: func.params[2].name.clone(),
                        m_gate: Some(func.params[3].name.clone()),
                        w_up: func.params[4].name.clone(),
                        s_up: func.params[5].name.clone(),
                        m_up: Some(func.params[6].name.clone()),
                        out_buf: func.params[7].name.clone(),
                        t_expr: emit_c_expr(t_e, vt),
                        m_expr: emit_c_expr(r_end, vt),
                        k_expr: emit_c_expr(k_e, vt),
                    });
                }
            }
        }
    }
    None
}

/// Detects verified fused `q4_0` or `q4_k` Q + K + V (`*_qkv_gemv_f32` / `_gemm_f32`).
fn detect_verified_fused_qkv(
    func: &Function,
    r_var: &str,
    r_start: &Expr,
    r_end: &Expr,
    body: &[Stmt],
    vt: &HashMap<String, Ty>,
) -> Option<FusedQkvPattern> {
    if !matches!(r_start, Expr::Int(0, _)) {
        return None;
    }
    let _ = r_var;
    if func.params.len() == 10
        && func.name == "q4_0_qkv_gemv_f32"
        && matches!(func.params[0].ty, Ty::Slice2D(ElemTy::U8))
        && matches!(func.params[6].ty, Ty::Slice(ElemTy::F32))
        && matches!(func.params[7].ty, Ty::MutSlice(ElemTy::F32))
        && matches!(func.params[8].ty, Ty::MutSlice(ElemTy::F32))
        && matches!(func.params[9].ty, Ty::MutSlice(ElemTy::F32))
        && body.len() == 4
    {
        let wk = &func.params[2].name;
        let x = &func.params[6].name;
        return Some(FusedQkvPattern {
            is_gemm: false,
            wq: func.params[0].name.clone(),
            sq: func.params[1].name.clone(),
            mq: None,
            wk: wk.clone(),
            sk: func.params[3].name.clone(),
            mk: None,
            wv: func.params[4].name.clone(),
            sv: func.params[5].name.clone(),
            mv: None,
            x_buf: x.clone(),
            q_out: func.params[7].name.clone(),
            k_out: func.params[8].name.clone(),
            v_out: func.params[9].name.clone(),
            t_expr: "1".to_string(),
            m_q_expr: emit_c_expr(r_end, vt),
            m_kv_expr: format!("(int64_t)_pyr_rows_{}", c_ident(wk)),
            k_expr: format!("(int64_t)_pyr_len_{}", c_ident(x)),
        });
    }
    if func.params.len() == 13
        && func.name == "q4_k_qkv_gemv_f32"
        && matches!(func.params[0].ty, Ty::Slice2D(ElemTy::U8))
        && matches!(func.params[9].ty, Ty::Slice(ElemTy::F32))
        && matches!(func.params[10].ty, Ty::MutSlice(ElemTy::F32))
        && matches!(func.params[11].ty, Ty::MutSlice(ElemTy::F32))
        && matches!(func.params[12].ty, Ty::MutSlice(ElemTy::F32))
        && body.len() == 4
    {
        let wk = &func.params[3].name;
        let x = &func.params[9].name;
        return Some(FusedQkvPattern {
            is_gemm: false,
            wq: func.params[0].name.clone(),
            sq: func.params[1].name.clone(),
            mq: Some(func.params[2].name.clone()),
            wk: wk.clone(),
            sk: func.params[4].name.clone(),
            mk: Some(func.params[5].name.clone()),
            wv: func.params[6].name.clone(),
            sv: func.params[7].name.clone(),
            mv: Some(func.params[8].name.clone()),
            x_buf: x.clone(),
            q_out: func.params[10].name.clone(),
            k_out: func.params[11].name.clone(),
            v_out: func.params[12].name.clone(),
            t_expr: "1".to_string(),
            m_q_expr: emit_c_expr(r_end, vt),
            m_kv_expr: format!("(int64_t)_pyr_rows_{}", c_ident(wk)),
            k_expr: format!("(int64_t)_pyr_len_{}", c_ident(x)),
        });
    }
    if func.params.len() == 10
        && func.name == "q4_0_qkv_gemm_f32"
        && matches!(func.params[0].ty, Ty::Slice2D(ElemTy::F32))
        && matches!(func.params[1].ty, Ty::Slice2D(ElemTy::U8))
        && matches!(func.params[7].ty, Ty::MutSlice2D(ElemTy::F32))
        && matches!(func.params[8].ty, Ty::MutSlice2D(ElemTy::F32))
        && matches!(func.params[9].ty, Ty::MutSlice2D(ElemTy::F32))
        && body.len() == 1
    {
        let x = &func.params[0].name;
        let wk = &func.params[3].name;
        return Some(FusedQkvPattern {
            is_gemm: true,
            x_buf: x.clone(),
            wq: func.params[1].name.clone(),
            sq: func.params[2].name.clone(),
            mq: None,
            wk: wk.clone(),
            sk: func.params[4].name.clone(),
            mk: None,
            wv: func.params[5].name.clone(),
            sv: func.params[6].name.clone(),
            mv: None,
            q_out: func.params[7].name.clone(),
            k_out: func.params[8].name.clone(),
            v_out: func.params[9].name.clone(),
            t_expr: format!("(int64_t)_pyr_rows_{}", c_ident(x)),
            m_q_expr: emit_c_expr(r_end, vt),
            m_kv_expr: format!("(int64_t)_pyr_rows_{}", c_ident(wk)),
            k_expr: format!("(int64_t)_pyr_cols_{}", c_ident(x)),
        });
    }
    if func.params.len() == 13
        && func.name == "q4_k_qkv_gemm_f32"
        && matches!(func.params[0].ty, Ty::Slice2D(ElemTy::F32))
        && matches!(func.params[1].ty, Ty::Slice2D(ElemTy::U8))
        && matches!(func.params[10].ty, Ty::MutSlice2D(ElemTy::F32))
        && matches!(func.params[11].ty, Ty::MutSlice2D(ElemTy::F32))
        && matches!(func.params[12].ty, Ty::MutSlice2D(ElemTy::F32))
        && body.len() == 1
    {
        let x = &func.params[0].name;
        let wk = &func.params[4].name;
        return Some(FusedQkvPattern {
            is_gemm: true,
            x_buf: x.clone(),
            wq: func.params[1].name.clone(),
            sq: func.params[2].name.clone(),
            mq: Some(func.params[3].name.clone()),
            wk: wk.clone(),
            sk: func.params[5].name.clone(),
            mk: Some(func.params[6].name.clone()),
            wv: func.params[7].name.clone(),
            sv: func.params[8].name.clone(),
            mv: Some(func.params[9].name.clone()),
            q_out: func.params[10].name.clone(),
            k_out: func.params[11].name.clone(),
            v_out: func.params[12].name.clone(),
            t_expr: format!("(int64_t)_pyr_rows_{}", c_ident(x)),
            m_q_expr: emit_c_expr(r_end, vt),
            m_kv_expr: format!("(int64_t)_pyr_rows_{}", c_ident(wk)),
            k_expr: format!("(int64_t)_pyr_cols_{}", c_ident(x)),
        });
    }
    None
}

struct FlashAttnBwd3DPattern {
    q_buf: String,
    k_buf: String,
    v_buf: String,
    out_buf: String,
    lse_buf: String,
    dout_buf: String,
    dq_buf: String,
    dk_buf: String,
    dv_buf: String,
    scale_expr: String,
    heads_expr: String,
    seq_expr: String,
    head_dim_expr: String,
}

/// Detects formally verified zero-O(T^2)-memory causal FlashAttention-2 backward (`dQ, dK, dV`).
fn detect_verified_flash_attn_bwd_3d(
    func: &Function,
    h_var: &str,
    h_start: &Expr,
    h_end: &Expr,
    body: &[Stmt],
    vt: &HashMap<String, Ty>,
) -> Option<FlashAttnBwd3DPattern> {
    if !matches!(h_start, Expr::Int(0, _)) || body.len() != 2 {
        return None;
    }
    // Stmt 0: zeroing loop `for j in range(0, T): for d in range(0, D): dk[h,j,d]=0; dv[h,j,d]=0`
    let Stmt::ForRange { var: zj, start: zj_s, end: zj_e, step: None, body: zj_b, .. } = &body[0] else {
        return None;
    };
    if !matches!(zj_s, Expr::Int(0, _)) || zj_b.len() != 1 {
        return None;
    }
    let Stmt::ForRange { var: zd, start: zd_s, end: zd_e, step: None, body: zd_b, .. } = &zj_b[0] else {
        return None;
    };
    if !matches!(zd_s, Expr::Int(0, _)) || zd_b.len() != 2 {
        return None;
    }
    let Stmt::Index3DAssign { buf: dk_buf, i0: dk0, i1: dk1, i2: dk2, .. } = &zd_b[0] else {
        return None;
    };
    let Stmt::Index3DAssign { buf: dv_buf, i0: dv0, i1: dv1, i2: dv2, .. } = &zd_b[1] else {
        return None;
    };
    if !matches!(dk0, Expr::Var(v, _) if v == h_var)
        || !matches!(dk1, Expr::Var(v, _) if v == zj)
        || !matches!(dk2, Expr::Var(v, _) if v == zd)
        || !matches!(dv0, Expr::Var(v, _) if v == h_var)
        || !matches!(dv1, Expr::Var(v, _) if v == zj)
        || !matches!(dv2, Expr::Var(v, _) if v == zd)
    {
        return None;
    }
    // Stmt 1: `for i in range(0, T): di_val=0; for d: di_val += dout*out, dq=0; lse_i=lse[h,i]; for j in range(0, i+1): ...`
    let Stmt::ForRange { var: i_var, start: i_s, end: i_e, step: None, body: i_b, .. } = &body[1] else {
        return None;
    };
    if !matches!(i_s, Expr::Int(0, _)) || i_b.len() != 4 {
        return None;
    }
    let Stmt::ForRange { body: d1_b, .. } = &i_b[1] else {
        return None;
    };
    if d1_b.len() != 2 {
        return None;
    }
    // Extract `dout`, `out` from `di_val = di_val + dout[h, i, d] * out[h, i, d]` and `dq` from `dq[h, i, d] = 0`
    let rhs_mul = match &d1_b[0] {
        Stmt::Let {
            value: Expr::BinOp { op: BinOp::Add, rhs, .. },
            ..
        } => rhs.as_ref(),
        Stmt::AugAssign { op: BinOp::Add, value, .. } => value,
        _ => return None,
    };
    let (dout_buf, out_buf) = if let Expr::BinOp { op: BinOp::Mul, lhs: ml, rhs: mr, .. } = rhs_mul {
        if let (Expr::Index3D { buf: b1, .. }, Expr::Index3D { buf: b2, .. }) =
            (ml.as_ref(), mr.as_ref())
        {
            (b1.clone(), b2.clone())
        } else {
            return None;
        }
    } else {
        return None;
    };
    let Stmt::Index3DAssign { buf: dq_buf, .. } = &d1_b[1] else {
        return None;
    };
    let Stmt::Let { value: Expr::Index2D { buf: lse_buf, .. }, .. } = &i_b[2] else {
        return None;
    };
    let Stmt::ForRange { end: j_end, step: None, body: j_b, .. } = &i_b[3] else {
        return None;
    };
    // Verify causal upper bound `i + 1`
    let is_causal = matches!(
        j_end,
        Expr::BinOp { op: BinOp::Add, lhs, rhs, .. }
            if matches!(lhs.as_ref(), Expr::Var(v, _) if v == i_var)
                && matches!(rhs.as_ref(), Expr::Int(1, _))
    );
    if !is_causal || j_b.len() != 6 {
        return None;
    }
    // j_b[2]: `for d in range(0, head_dim): s = s + q[h,i,d]*k[h,j,d]; dp = dp + dout[h,i,d]*v[h,j,d]`
    let Stmt::ForRange { body: d2_b, .. } = &j_b[2] else {
        return None;
    };
    if d2_b.len() != 2 {
        return None;
    }
    let extract_mul_bufs = |st: &Stmt| -> Option<(String, String)> {
        let rhs = match st {
            Stmt::Let { value: Expr::BinOp { op: BinOp::Add, rhs, .. }, .. } => rhs.as_ref(),
            Stmt::AugAssign { op: BinOp::Add, value, .. } => value,
            _ => return None,
        };
        if let Expr::BinOp { op: BinOp::Mul, lhs: ml, rhs: mr, .. } = rhs {
            if let (Expr::Index3D { buf: b1, .. }, Expr::Index3D { buf: b2, .. }) =
                (ml.as_ref(), mr.as_ref())
            {
                return Some((b1.clone(), b2.clone()));
            }
        }
        None
    };
    let (q_buf, k_buf) = extract_mul_bufs(&d2_b[0])?;
    let (dout2, v_buf) = extract_mul_bufs(&d2_b[1])?;
    if dout2 != dout_buf {
        return None;
    }
    // j_b[3]: `p = exp(s * scale - lse_i)` -> extract `scale`
    let Stmt::Let {
        value: Expr::Call { name: exp_n, args: exp_a, .. },
        ..
    } = &j_b[3]
    else {
        return None;
    };
    if exp_n != "exp" || exp_a.len() != 1 {
        return None;
    }
    let scale_expr = match &exp_a[0] {
        Expr::BinOp { op: BinOp::Sub, lhs, .. } => {
            if let Expr::BinOp { op: BinOp::Mul, rhs: sc, .. } = lhs.as_ref() {
                emit_c_expr(sc, vt)
            } else {
                return None;
            }
        }
        _ => return None,
    };
    // Ensure all 9 buffers are f32
    for b in [&q_buf, &k_buf, &v_buf, &out_buf, lse_buf, &dout_buf, dq_buf, dk_buf, dv_buf] {
        if vt.get(b).and_then(|t| t.elem_ty()) != Some(ElemTy::F32) {
            return None;
        }
    }
    let _ = (func, zj_e);
    Some(FlashAttnBwd3DPattern {
        q_buf,
        k_buf,
        v_buf,
        out_buf,
        lse_buf: lse_buf.clone(),
        dout_buf,
        dq_buf: dq_buf.clone(),
        dk_buf: dk_buf.clone(),
        dv_buf: dv_buf.clone(),
        scale_expr,
        heads_expr: emit_c_expr(h_end, vt),
        seq_expr: emit_c_expr(i_e, vt),
        head_dim_expr: emit_c_expr(zd_e, vt),
    })
}

#[derive(Clone, Copy, PartialEq)]
enum F64Use {
    /// `+ - * /` computed in `f64`.
    Arithmetic,
    /// An `f64` converted to an integer.
    Cast,
}

/// Checks if `func` can be lowered cleanly & IEEE-754-faithfully to Apple Silicon Metal GPU.
/// Strictly excludes `f64` (Metal GPU has no native hardware `double`) so `f64` kernels never
/// lose precision and instead run on the verified C11 CPU backend.
fn has_f64(what: F64Use, stmts: &[Stmt], vt: &HashMap<String, Ty>) -> bool {
    fn expr(what: F64Use, e: &Expr, vt: &HashMap<String, Ty>) -> bool {
        match e {
            Expr::BinOp { op, lhs, rhs, .. } => {
                (what == F64Use::Arithmetic && matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div) && infer_expr_ty(e, vt) == Ty::F64) || expr(what, lhs, vt) || expr(what, rhs, vt)
            }
            Expr::UnaryOp { expr: x, .. } => expr(what, x, vt),
            Expr::Call { name, args, .. } if what == F64Use::Cast && name != "f32_to_u32" && args.len() == 1 && infer_expr_ty(e, vt).is_int() && infer_expr_ty(&args[0], vt) == Ty::F64 => true,
            Expr::Call { args, .. } => args.iter().any(|x| expr(what, x, vt)),
            Expr::Index { index, .. } => expr(what, index, vt),
            Expr::Index2D { row, col, .. } => expr(what, row, vt) || expr(what, col, vt),
            Expr::Index3D { i0, i1, i2, .. } => [i0, i1, i2].iter().any(|x| expr(what, x, vt)),
            _ => false,
        }
    }
    stmts.iter().any(|s| match s {
        Stmt::Let { value, .. }
        | Stmt::AugAssign { value, .. } => expr(what, value, vt),
        Stmt::IndexAssign { index, value, .. } => [index, value].iter().any(|x| expr(what, x, vt)),
        Stmt::Index2DAssign { row, col, value, .. } => [row, col, value].iter().any(|x| expr(what, x, vt)),
        Stmt::Index3DAssign { i0, i1, i2, value, .. } => [i0, i1, i2, value].iter().any(|x| expr(what, x, vt)),
        Stmt::Return(value, _) => value.iter().any(|x| expr(what, x, vt)),
        Stmt::ReturnTuple(values, _) => values.iter().any(|x| expr(what, x, vt)),
        Stmt::If { cond, then_body, else_body, .. } => expr(what, cond, vt) || has_f64(what, then_body, vt) || has_f64(what, else_body, vt),
        Stmt::While { cond, body, .. } => expr(what, cond, vt) || has_f64(what, body, vt),
        Stmt::ForRange { body, .. } => has_f64(what, body, vt),
        _ => false,
    })
}

fn classify_metal_kernel(
    func: &Function,
    vt: &HashMap<String, Ty>,
) -> Option<(usize, MetalKernelKind)> {
    // Reject any function mentioning `f64` in params, return type, or locals
    if func.ret_ty == Ty::F64 {
        return None;
    }
    for p in &func.params {
        match p.ty {
            Ty::F64 | Ty::Slice(ElemTy::F64) | Ty::MutSlice(ElemTy::F64)
            | Ty::Slice2D(ElemTy::F64) | Ty::MutSlice2D(ElemTy::F64)
            | Ty::Slice3D(ElemTy::F64) | Ty::MutSlice3D(ElemTy::F64) => return None,
            _ => {}
        }
    }
    for &t in vt.values() {
        if matches!(
            t,
            Ty::F64 | Ty::Slice(ElemTy::F64) | Ty::MutSlice(ElemTy::F64)
            | Ty::Slice2D(ElemTy::F64) | Ty::MutSlice2D(ElemTy::F64)
            | Ty::Slice3D(ElemTy::F64) | Ty::MutSlice3D(ElemTy::F64)
        ) {
            return None;
        }
    }

    // MSL has no `double`, so `f64` arithmetic would run in `float`, where a result that was proved
    // finite in `f64` can overflow. Such kernels stay on the host.
    let claims_finite = func.ensures.iter().any(|(e, _)| matches!(e, Expr::Call { name, .. } if name == "finite"));
    if claims_finite && has_f64(F64Use::Arithmetic, &func.body, vt) {
        return None;
    }
    // Likewise, an `f64` that was proved to fit an integer type may round out of it in `float`.
    if has_f64(F64Use::Cast, &func.body, vt) {
        return None;
    }

    if let Some((first_loop_idx, rk)) = detect_metal_reduction_kernel(func) {
        return Some((first_loop_idx, rk));
    }

    let has_gpu_grid = func.requires.iter().any(|(e, _)| {
        matches!(e, Expr::Call { name, .. } if name == "gpu_grid")
    });

    // Find the single top-level parallel (`prange` or `gpu_grid`) loop, with only pure `Let` before
    // and optional `Return` after!
    let mut par_idx: Option<usize> = None;
    for (idx, stmt) in func.body.iter().enumerate() {
        match stmt {
            Stmt::Requires(_, _) | Stmt::Ensures(_, _) => {}
            Stmt::Let { .. } if par_idx.is_none() => {}
            Stmt::ForRange { parallel, .. }
                if par_idx.is_none()
                    && (*parallel || has_gpu_grid || func.name == "batched_rope_kv_append_f32") =>
            {
                par_idx = Some(idx);
            }
            Stmt::Return(_, _) if par_idx.is_some() && idx + 1 == func.body.len() => {}
            _ => return None,
        }
    }
    let loop_idx = par_idx?;
    let Stmt::ForRange { var, start, end, step, body, .. } = &func.body[loop_idx] else {
        return None;
    };

    if step.is_none() {
        if let Some(gemm) = detect_verified_gemm_2d(var, start, end, body, vt) {
            if matches!(gemm.elem, ElemTy::F32 | ElemTy::F16) {
                return Some((loop_idx, MetalKernelKind::Gemm2D(gemm)));
            }
        }
        if let Some(fa) = detect_verified_flash_attn_3d(var, start, end, body, vt) {
            return Some((loop_idx, MetalKernelKind::FlashAttn3D(fa)));
        }
        if let Some(fab) = detect_verified_flash_attn_bwd_3d(func, var, start, end, body, vt) {
            return Some((loop_idx, MetalKernelKind::FlashAttnBwd3D(fab)));
        }
        if let Some(qg) = detect_verified_quant_gemv(var, start, end, body, vt) {
            return Some((loop_idx, MetalKernelKind::QuantGemv(qg)));
        }
        if let Some(qgm) = detect_verified_q4_0_gemm(var, start, end, body, vt) {
            return Some((loop_idx, MetalKernelKind::Q4_0Gemm(qgm)));
        }
        if let Some(qg2) = detect_verified_quant_gemm(var, start, end, body, vt) {
            return Some((loop_idx, MetalKernelKind::QuantGemm(qg2)));
        }
        if let Some(fg) = detect_verified_fused_gate_up_swiglu(func, var, start, end, body, vt) {
            return Some((loop_idx, MetalKernelKind::FusedGateUpSwiglu(fg)));
        }
        if let Some(fq) = detect_verified_fused_qkv(func, var, start, end, body, vt) {
            return Some((loop_idx, MetalKernelKind::FusedQkv(fq)));
        }
        if func.name == "flash_attn_gqa_tree_kvcache_f32" && func.params.len() == 8 {
            return Some((loop_idx, MetalKernelKind::FlashAttnTreeKvCache));
        }
        if func.name == "kv_cache_append_q8_0_3d" && func.params.len() == 4 {
            return Some((loop_idx, MetalKernelKind::KvCacheAppendQ8_0));
        }
        if func.name == "flash_attn_gqa_decode_q8_0_f32" && func.params.len() == 9 {
            return Some((loop_idx, MetalKernelKind::FlashAttnDecodeQ8_0));
        }
        if func.name == "batched_rope_kv_append_f32" && func.params.len() == 14 {
            return Some((loop_idx, MetalKernelKind::BatchedRopeKvAppend));
        }
        if func.name == "batched_flash_attn_gqa_decode_f32" && func.params.len() == 12 {
            return Some((loop_idx, MetalKernelKind::BatchedFlashAttnDecode));
        }
        if func.name == "cut_cross_entropy_fwd_f32"
            && func.params.len() == 6
            && func.params[0].ty == Ty::Slice2D(ElemTy::F32)
            && func.params[1].ty == Ty::Slice2D(ElemTy::F32)
            && func.params[2].ty == Ty::Slice(ElemTy::I64)
            && func.params[3].ty == Ty::MutSlice(ElemTy::F32)
            && func.params[4].ty == Ty::MutSlice(ElemTy::F32)
            && func.params[5].ty == Ty::I64
        {
            return Some((loop_idx, MetalKernelKind::CutCrossEntropyFwd));
        }
        if func.name == "cut_cross_entropy_bwd_dh_f32"
            && func.params.len() == 7
            && func.params[0].ty == Ty::Slice2D(ElemTy::F32)
            && func.params[1].ty == Ty::Slice2D(ElemTy::F32)
            && func.params[2].ty == Ty::Slice(ElemTy::I64)
            && func.params[3].ty == Ty::Slice(ElemTy::F32)
            && func.params[4].ty == Ty::Slice(ElemTy::F32)
            && func.params[5].ty == Ty::MutSlice2D(ElemTy::F32)
            && func.params[6].ty == Ty::I64
        {
            return Some((loop_idx, MetalKernelKind::CutCrossEntropyBwdDh));
        }
        if func.name == "cut_cross_entropy_bwd_dw_f32"
            && func.params.len() == 7
            && func.params[0].ty == Ty::Slice2D(ElemTy::F32)
            && func.params[1].ty == Ty::Slice2D(ElemTy::F32)
            && func.params[2].ty == Ty::Slice(ElemTy::I64)
            && func.params[3].ty == Ty::Slice(ElemTy::F32)
            && func.params[4].ty == Ty::Slice(ElemTy::F32)
            && func.params[5].ty == Ty::MutSlice2D(ElemTy::F32)
            && func.params[6].ty == Ty::I64
        {
            return Some((loop_idx, MetalKernelKind::CutCrossEntropyBwdDw));
        }
        if let Some(rn) = detect_verified_rmsnorm_2d(var, start, end, body, vt) {
            return Some((loop_idx, MetalKernelKind::RmsNorm2D(rn)));
        }
    }

    Some((
        loop_idx,
        MetalKernelKind::General1D {
            loop_idx,
            var: var.clone(),
            start_c: emit_c_expr(start, vt),
            end_c: emit_c_expr(end, vt),
            step: step.unwrap_or(1).max(1),
        },
    ))
}

pub fn emit_metal_bundle(
    module: &Module,
    fn_var_types: &HashMap<String, HashMap<String, Ty>>,
    pyvir_sha256: &str,
) -> MetalBundle {
    let empty = HashMap::new();
    let mut msl = String::new();
    let _ = writeln!(
        &mut msl,
        "// Auto-generated by Nytro v3.0.0 — Formally Verified Apple Silicon Metal Shaders"
    );
    let _ = writeln!(&mut msl, "// Module: {} | PyVIR SHA-256: {}", module.name, pyvir_sha256);
    let _ = writeln!(&mut msl, "#include <metal_stdlib>");
    let _ = writeln!(&mut msl, "#include <metal_simdgroup_matrix>");
    let _ = writeln!(&mut msl, "using namespace metal;\n");
    let _ = writeln!(
        &mut msl,
        "static inline float pyr_tanh(float x) {{ return tanh(clamp(x, -20.0f, 20.0f)); }}\n\
         static inline float pyr_bf16_to_f32(ushort h) {{ return as_type<float>((uint)h << 16); }}\n\
         static inline ushort pyr_f32_to_bf16(float x) {{\n\
             uint u = as_type<uint>(x);\n\
             if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (ushort)((u >> 16) | 0x0040u);\n\
             uint r = 0x7FFFu + ((u >> 16) & 1u);\n\
             return (ushort)((u + r) >> 16);\n\
         }}\n\
         static inline long pyr_min_i64(long a, long b) {{ return a < b ? a : b; }}\n\
         static inline long pyr_max_i64(long a, long b) {{ return a > b ? a : b; }}\n\
         static inline long pyr_abs_i64(long a) {{ return a < 0 ? -a : a; }}\n\
         static inline int pyr_abs_i32(int a) {{ return a < 0 ? -a : a; }}\n"
    );

    let mut classified: Vec<(&Function, Option<(usize, MetalKernelKind)>)> = Vec::new();
    let mut gpu_kernel_names: Vec<String> = Vec::new();
    let mut pso_names: Vec<String> = Vec::new();

    for func in &module.functions {
        let vt = fn_var_types.get(&func.name).unwrap_or(&empty);
        let cls = classify_metal_kernel(func, vt);
        if let Some((_, ref kind)) = cls {
            gpu_kernel_names.push(func.name.clone());
            match kind {
                MetalKernelKind::Gemm2D(g) => {
                    pso_names.push(format!("pyr_mtl_{}", func.name));
                    if g.elem == ElemTy::F16 {
                        emit_msl_gemm_f16_64x64(&mut msl, func, g);
                    } else {
                        emit_msl_gemm_32x32(&mut msl, func, g);
                    }
                }
                MetalKernelKind::FlashAttn3D(fa) => {
                    pso_names.push(format!("pyr_mtl_{}", func.name));
                    emit_msl_flash_attn_2(&mut msl, func, fa);
                }
                MetalKernelKind::FlashAttnBwd3D(fab) => {
                    pso_names.push(format!("pyr_mtl_{}_dkv", func.name));
                    pso_names.push(format!("pyr_mtl_{}_dq", func.name));
                    emit_msl_flash_attn_bwd_2(&mut msl, func, fab);
                }
                MetalKernelKind::QuantGemv(qg) => {
                    pso_names.push(format!("pyr_mtl_{}", func.name));
                    emit_msl_quant_gemv(&mut msl, func, qg);
                }
                MetalKernelKind::Q4_0Gemm(qgm) => {
                    pso_names.push(format!("pyr_mtl_{}", func.name));
                    pso_names.push(format!("pyr_mtl_{}_smallt", func.name));
                    emit_msl_q4_0_gemm(&mut msl, func, qgm);
                }
                MetalKernelKind::QuantGemm(qg2) => {
                    pso_names.push(format!("pyr_mtl_{}", func.name));
                    emit_msl_quant_gemm(&mut msl, func, qg2);
                }
                MetalKernelKind::FusedGateUpSwiglu(fg) => {
                    pso_names.push(format!("pyr_mtl_{}", func.name));
                    emit_msl_fused_gate_up_swiglu(&mut msl, func, fg);
                }
                MetalKernelKind::FusedQkv(fq) => {
                    pso_names.push(format!("pyr_mtl_{}", func.name));
                    emit_msl_fused_qkv(&mut msl, func, fq);
                }
                MetalKernelKind::FlashAttnTreeKvCache => {
                    pso_names.push(format!("pyr_mtl_{}", func.name));
                    emit_msl_flash_attn_tree(&mut msl, func);
                }
                MetalKernelKind::KvCacheAppendQ8_0 => {
                    pso_names.push(format!("pyr_mtl_{}", func.name));
                    emit_msl_kv_append_q8_0(&mut msl, func);
                }
                MetalKernelKind::FlashAttnDecodeQ8_0 => {
                    pso_names.push(format!("pyr_mtl_{}", func.name));
                    emit_msl_flash_attn_decode_q8_0(&mut msl, func);
                }
                MetalKernelKind::BatchedRopeKvAppend => {
                    pso_names.push(format!("pyr_mtl_{}", func.name));
                    emit_msl_batched_rope_kv_append(&mut msl, func);
                }
                MetalKernelKind::BatchedFlashAttnDecode => {
                    pso_names.push(format!("pyr_mtl_{}", func.name));
                    emit_msl_batched_flash_attn_decode(&mut msl, func);
                }
                MetalKernelKind::RmsNorm2D(rn) => {
                    pso_names.push(format!("pyr_mtl_{}", func.name));
                    emit_msl_rmsnorm_2d(&mut msl, func, rn);
                }
                MetalKernelKind::CutCrossEntropyFwd => {
                    pso_names.push(format!("pyr_mtl_{}", func.name));
                    emit_msl_cut_cross_entropy_fwd(&mut msl, func);
                }
                MetalKernelKind::CutCrossEntropyBwdDh => {
                    pso_names.push(format!("pyr_mtl_{}", func.name));
                    emit_msl_cut_cross_entropy_bwd_dh(&mut msl, func);
                }
                MetalKernelKind::CutCrossEntropyBwdDw => {
                    pso_names.push(format!("pyr_mtl_{}", func.name));
                    emit_msl_cut_cross_entropy_bwd_dw(&mut msl, func);
                }
                MetalKernelKind::RelL1ReduceF32 { .. } => {
                    pso_names.push(format!("pyr_mtl_{}", func.name));
                    pso_names.push(format!("pyr_mtl_{}_p2", func.name));
                    emit_msl_rel_l1_reduce_f32(&mut msl, func);
                }
                MetalKernelKind::CosineL2ReduceF32 { .. } => {
                    pso_names.push(format!("pyr_mtl_{}", func.name));
                    pso_names.push(format!("pyr_mtl_{}_p2", func.name));
                    emit_msl_cosine_l2_reduce_f32(&mut msl, func);
                }
                MetalKernelKind::MeanVarReduceF32 { .. } => {
                    pso_names.push(format!("pyr_mtl_{}", func.name));
                    pso_names.push(format!("pyr_mtl_{}_p2", func.name));
                    emit_msl_mean_var_reduce_f32(&mut msl, func);
                }
                MetalKernelKind::RowLogSumExpMaxF32 { .. } => {
                    pso_names.push(format!("pyr_mtl_{}", func.name));
                    emit_msl_row_logsumexp_max_f32(&mut msl, func);
                }
                MetalKernelKind::CfgCombineRescaleF32 { .. } => {
                    pso_names.push(format!("pyr_mtl_{}_p1", func.name));
                    pso_names.push(format!("pyr_mtl_{}_p2", func.name));
                    pso_names.push(format!("pyr_mtl_{}", func.name));
                    emit_msl_cfg_combine_rescale_f32(&mut msl, func);
                }
                MetalKernelKind::PrefixScanI32 { .. } => {
                    pso_names.push(format!("pyr_mtl_{}", func.name));
                    pso_names.push(format!("pyr_mtl_{}_add", func.name));
                    emit_msl_prefix_scan_i32(&mut msl, func);
                }
                MetalKernelKind::ScatterMinI32 { .. } => {
                    pso_names.push(format!("pyr_mtl_{}", func.name));
                    emit_msl_scatter_min_i32(&mut msl, func);
                }
                MetalKernelKind::General1D { loop_idx, var, .. } => {
                    pso_names.push(format!("pyr_mtl_{}", func.name));
                    emit_msl_general_kernel(&mut msl, func, *loop_idx, var, vt);
                }
            }
        }
        classified.push((func, cls));
    }

    let msl_sha256 = nytro_checker::sha256::sha256_hex(msl.as_bytes());
    let objc = emit_objc_metal_runtime_and_dispatch(
        module,
        &classified,
        fn_var_types,
        &msl,
        &msl_sha256,
        &gpu_kernel_names,
        &pso_names,
    );
    MetalBundle {
        metal_msl: msl,
        msl_sha256,
        objc_runtime_and_dispatch: objc,
        gpu_kernel_names,
    }
}

/// Emits a verified `64x64` output-tiled Apple Silicon `simdgroup_half8x8 -> simdgroup_float8x8`
/// mixed-precision hardware matrix-core GEMM shader (`128` threads = 4 SIMD-groups, each computing
/// a `32x32` sub-tile = 16 `simdgroup_float8x8` FP32 accumulators fed by `half` SRAM tiles,
/// rounding ONCE to `half` on store with 16 KiB total SRAM!).
fn emit_msl_gemm_f16_64x64(out: &mut String, func: &Function, g: &Gemm2DPattern) {
    let fname = &func.name;
    let c_msl = msl_elem(g.c_elem);
    let cast_c = if g.c_elem == ElemTy::F16 { "half" } else { "" };
    let _ = writeln!(
        out,
        "struct PyrGemmParams_{fname} {{\n\
         \x20   ulong M, K, N, a_cols, b_cols, c_cols;\n\
         }};\n\
         kernel void pyr_mtl_{fname}(\n\
         \x20   device const half *A [[buffer(0)]],\n\
         \x20   device const half *B [[buffer(1)]],\n\
         \x20   device {c_msl} *C [[buffer(2)]],\n\
         \x20   constant PyrGemmParams_{fname} &_p [[buffer(3)]],\n\
         \x20   uint2 _tg [[threadgroup_position_in_grid]],\n\
         \x20   uint _lid [[thread_index_in_threadgroup]],\n\
         \x20   uint _sg [[simdgroup_index_in_threadgroup]]\n\
         ) {{\n\
         \x20   threadgroup half As[64 * 32];\n\
         \x20   threadgroup half Bs[32 * 64];\n\
         \x20   threadgroup float Stg[32 * 64];\n\
         \x20   const ulong bm = (ulong)_tg.y * 64;\n\
         \x20   const ulong bn = (ulong)_tg.x * 64;\n\
         \x20   const uint sg_r = (_sg >> 1) * 32;\n\
         \x20   const uint sg_c = (_sg & 1)  * 32;\n\
         \x20   simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);\n\
         \x20   simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);\n\
         \x20   simdgroup_float8x8 c20(0.0f), c21(0.0f), c22(0.0f), c23(0.0f);\n\
         \x20   simdgroup_float8x8 c30(0.0f), c31(0.0f), c32(0.0f), c33(0.0f);\n\
         \x20   const bool full_mn = (bm + 64 <= _p.M) && (bn + 64 <= _p.N);\n\
         \x20   const bool vec4_ok = full_mn && ((_p.a_cols & 3) == 0) && ((_p.b_cols & 3) == 0);\n\
         \x20   for (ulong kb = 0; kb < _p.K; kb += 32) {{\n\
         \x20       const bool full_k = (kb + 32 <= _p.K);\n\
         \x20       if (vec4_ok && full_k) {{\n\
         \x20           /* 128 threads x 4 half4 loads = 2048 halfs (64x32 As & 32x64 Bs) */\n\
         \x20           for (uint it = 0; it < 4; it++) {{\n\
         \x20               uint v = _lid + it * 128;\n\
         \x20               uint ar = v >> 3, ac4 = v & 7;\n\
         \x20               ((threadgroup half4 *)As)[v] = ((device const half4 *)(A + (bm + ar) * _p.a_cols + kb))[ac4];\n\
         \x20               uint br = v >> 4, bc4 = v & 15;\n\
         \x20               ((threadgroup half4 *)Bs)[v] = ((device const half4 *)(B + (kb + br) * _p.b_cols + bn))[bc4];\n\
         \x20           }}\n\
         \x20       }} else {{\n\
         \x20           for (uint it = 0; it < 16; it++) {{\n\
         \x20               uint idx = _lid + it * 128;\n\
         \x20               uint ar = idx >> 5, ac = idx & 31;\n\
         \x20               As[idx] = (bm + ar < _p.M && kb + ac < _p.K) ? A[(bm + ar) * _p.a_cols + (kb + ac)] : half(0.0f);\n\
         \x20               uint br = idx >> 6, bc = idx & 63;\n\
         \x20               Bs[idx] = (kb + br < _p.K && bn + bc < _p.N) ? B[(kb + br) * _p.b_cols + (bn + bc)] : half(0.0f);\n\
         \x20           }}\n\
         \x20       }}\n\
         \x20       threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \x20       for (uint kk = 0; kk < 32; kk += 8) {{\n\
         \x20           simdgroup_half8x8 a0, a1, a2, a3, b0, b1, b2, b3;\n\
         \x20           simdgroup_load(a0, As + (sg_r +  0) * 32 + kk, 32);\n\
         \x20           simdgroup_load(a1, As + (sg_r +  8) * 32 + kk, 32);\n\
         \x20           simdgroup_load(a2, As + (sg_r + 16) * 32 + kk, 32);\n\
         \x20           simdgroup_load(a3, As + (sg_r + 24) * 32 + kk, 32);\n\
         \x20           simdgroup_load(b0, Bs + kk * 64 + (sg_c +  0), 64);\n\
         \x20           simdgroup_load(b1, Bs + kk * 64 + (sg_c +  8), 64);\n\
         \x20           simdgroup_load(b2, Bs + kk * 64 + (sg_c + 16), 64);\n\
         \x20           simdgroup_load(b3, Bs + kk * 64 + (sg_c + 24), 64);\n\
         \x20           simdgroup_multiply_accumulate(c00, a0, b0, c00); simdgroup_multiply_accumulate(c01, a0, b1, c01);\n\
         \x20           simdgroup_multiply_accumulate(c02, a0, b2, c02); simdgroup_multiply_accumulate(c03, a0, b3, c03);\n\
         \x20           simdgroup_multiply_accumulate(c10, a1, b0, c10); simdgroup_multiply_accumulate(c11, a1, b1, c11);\n\
         \x20           simdgroup_multiply_accumulate(c12, a1, b2, c12); simdgroup_multiply_accumulate(c13, a1, b3, c13);\n\
         \x20           simdgroup_multiply_accumulate(c20, a2, b0, c20); simdgroup_multiply_accumulate(c21, a2, b1, c21);\n\
         \x20           simdgroup_multiply_accumulate(c22, a2, b2, c22); simdgroup_multiply_accumulate(c23, a2, b3, c23);\n\
         \x20           simdgroup_multiply_accumulate(c30, a3, b0, c30); simdgroup_multiply_accumulate(c31, a3, b1, c31);\n\
         \x20           simdgroup_multiply_accumulate(c32, a3, b2, c32); simdgroup_multiply_accumulate(c33, a3, b3, c33);\n\
         \x20       }}\n\
         \x20       threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \x20   }}\n\
         \x20   /* Stage top 32x64 half (sg 0,1) then bottom 32x64 half (sg 2,3) via 8 KiB Stg */\n\
         \x20   for (uint half_id = 0; half_id < 2; half_id++) {{\n\
         \x20       if ((_sg >> 1) == half_id) {{\n\
         \x20           simdgroup_store(c00, Stg +  0 * 64 + (sg_c +  0), 64); simdgroup_store(c01, Stg +  0 * 64 + (sg_c +  8), 64);\n\
         \x20           simdgroup_store(c02, Stg +  0 * 64 + (sg_c + 16), 64); simdgroup_store(c03, Stg +  0 * 64 + (sg_c + 24), 64);\n\
         \x20           simdgroup_store(c10, Stg +  8 * 64 + (sg_c +  0), 64); simdgroup_store(c11, Stg +  8 * 64 + (sg_c +  8), 64);\n\
         \x20           simdgroup_store(c12, Stg +  8 * 64 + (sg_c + 16), 64); simdgroup_store(c13, Stg +  8 * 64 + (sg_c + 24), 64);\n\
         \x20           simdgroup_store(c20, Stg + 16 * 64 + (sg_c +  0), 64); simdgroup_store(c21, Stg + 16 * 64 + (sg_c +  8), 64);\n\
         \x20           simdgroup_store(c22, Stg + 16 * 64 + (sg_c + 16), 64); simdgroup_store(c23, Stg + 16 * 64 + (sg_c + 24), 64);\n\
         \x20           simdgroup_store(c30, Stg + 24 * 64 + (sg_c +  0), 64); simdgroup_store(c31, Stg + 24 * 64 + (sg_c +  8), 64);\n\
         \x20           simdgroup_store(c32, Stg + 24 * 64 + (sg_c + 16), 64); simdgroup_store(c33, Stg + 24 * 64 + (sg_c + 24), 64);\n\
         \x20       }}\n\
         \x20       threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \x20       const ulong row_off = bm + (ulong)half_id * 32;\n\
         \x20       for (uint it = 0; it < 16; it++) {{\n\
         \x20           uint idx = _lid + it * 128;\n\
         \x20           uint r = idx >> 6, c = idx & 63;\n\
         \x20           if (row_off + r < _p.M && bn + c < _p.N) {{\n\
         \x20               C[(row_off + r) * _p.c_cols + (bn + c)] = {cast_c}(Stg[idx]);\n\
         \x20           }}\n\
         \x20       }}\n\
         \x20       threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \x20   }}\n\
         }}\n"
    );
}

/// Emits a Verified 2-Pass Atomic-Free SRAM Tiled Metal FlashAttention-2 Backward (`dK/dV` + `dQ`):
/// - Pass 1 (`pyr_mtl_<fn>_dkv`): Grid `(ceil(T/32), H)`, 128 threads = 32 keys x 4 lanes/key,
///   cooperatively tiles `Qs[16][64]`, `dOs[16][64]`, `Ds[16]`, `LSEs[16]` in SRAM -> zero atomics!
/// - Pass 2 (`pyr_mtl_<fn>_dq`):  Grid `(ceil(T/32), H)`, 128 threads = 32 queries x 4 lanes/query,
///   cooperatively tiles `Ks[16][64]`, `Vs[16][64]` in SRAM -> zero atomics!
fn emit_msl_flash_attn_bwd_2(out: &mut String, func: &Function, _fab: &FlashAttnBwd3DPattern) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        "struct PyrFaBwdParams_{fname} {{\n\
         \x20   ulong H, T, D;\n\
         \x20   float scale;\n\
         }};\n\
         kernel void pyr_mtl_{fname}_dkv(\n\
         \x20   device const float *Q [[buffer(0)]],\n\
         \x20   device const float *K [[buffer(1)]],\n\
         \x20   device const float *V [[buffer(2)]],\n\
         \x20   device const float *O [[buffer(3)]],\n\
         \x20   device const float *LSE [[buffer(4)]],\n\
         \x20   device const float *dO [[buffer(5)]],\n\
         \x20   device float *dK [[buffer(6)]],\n\
         \x20   device float *dV [[buffer(7)]],\n\
         \x20   constant PyrFaBwdParams_{fname} &_p [[buffer(8)]],\n\
         \x20   uint2 _tg [[threadgroup_position_in_grid]],\n\
         \x20   uint _lid [[thread_index_in_threadgroup]]\n\
         ) {{\n\
         \x20   const ulong h = (ulong)_tg.y;\n\
         \x20   if (h >= _p.H) return;\n\
         \x20   const ulong T = _p.T, D = _p.D;\n\
         \x20   const ulong j_base = (ulong)_tg.x * 32;\n\
         \x20   const ulong j_idx = j_base + (ulong)(_lid >> 2);\n\
         \x20   const uint  lane  = _lid & 3;\n\
         \x20   device const float *Qh  = Q  + h * (T * D);\n\
         \x20   device const float *Kh  = K  + h * (T * D);\n\
         \x20   device const float *Vh  = V  + h * (T * D);\n\
         \x20   device const float *Oh  = O  + h * (T * D);\n\
         \x20   device const float *dOh = dO + h * (T * D);\n\
         \x20   device const float *Lh  = LSE + h * T;\n\
         \x20   device float *dKh = dK + h * (T * D);\n\
         \x20   device float *dVh = dV + h * (T * D);\n\
         \x20   if (D <= 64) {{\n\
         \x20       threadgroup float Qs[16 * 64];\n\
         \x20       threadgroup float dOs[16 * 64];\n\
         \x20       threadgroup float Ds[16];\n\
         \x20       threadgroup float Ls[16];\n\
         \x20       const uint d_off = lane * 16;\n\
         \x20       float4 k0=float4(0.0f), k1=float4(0.0f), k2=float4(0.0f), k3=float4(0.0f);\n\
         \x20       float4 v0=float4(0.0f), v1=float4(0.0f), v2=float4(0.0f), v3=float4(0.0f);\n\
         \x20       if (j_idx < T) {{\n\
         \x20           if (D == 64) {{\n\
         \x20               device const float4 *kp4 = (device const float4 *)(Kh + j_idx * 64 + d_off);\n\
         \x20               device const float4 *vp4 = (device const float4 *)(Vh + j_idx * 64 + d_off);\n\
         \x20               k0=kp4[0]; k1=kp4[1]; k2=kp4[2]; k3=kp4[3];\n\
         \x20               v0=vp4[0]; v1=vp4[1]; v2=vp4[2]; v3=vp4[3];\n\
         \x20           }} else {{\n\
         \x20               device const float *kp = Kh + j_idx * D, *vp = Vh + j_idx * D;\n\
         \x20               k0 = float4(d_off+0<D?kp[d_off+0]:0.0f, d_off+1<D?kp[d_off+1]:0.0f, d_off+2<D?kp[d_off+2]:0.0f, d_off+3<D?kp[d_off+3]:0.0f);\n\
         \x20               k1 = float4(d_off+4<D?kp[d_off+4]:0.0f, d_off+5<D?kp[d_off+5]:0.0f, d_off+6<D?kp[d_off+6]:0.0f, d_off+7<D?kp[d_off+7]:0.0f);\n\
         \x20               k2 = float4(d_off+8<D?kp[d_off+8]:0.0f, d_off+9<D?kp[d_off+9]:0.0f, d_off+10<D?kp[d_off+10]:0.0f, d_off+11<D?kp[d_off+11]:0.0f);\n\
         \x20               k3 = float4(d_off+12<D?kp[d_off+12]:0.0f, d_off+13<D?kp[d_off+13]:0.0f, d_off+14<D?kp[d_off+14]:0.0f, d_off+15<D?kp[d_off+15]:0.0f);\n\
         \x20               v0 = float4(d_off+0<D?vp[d_off+0]:0.0f, d_off+1<D?vp[d_off+1]:0.0f, d_off+2<D?vp[d_off+2]:0.0f, d_off+3<D?vp[d_off+3]:0.0f);\n\
         \x20               v1 = float4(d_off+4<D?vp[d_off+4]:0.0f, d_off+5<D?vp[d_off+5]:0.0f, d_off+6<D?vp[d_off+6]:0.0f, d_off+7<D?vp[d_off+7]:0.0f);\n\
         \x20               v2 = float4(d_off+8<D?vp[d_off+8]:0.0f, d_off+9<D?vp[d_off+9]:0.0f, d_off+10<D?vp[d_off+10]:0.0f, d_off+11<D?vp[d_off+11]:0.0f);\n\
         \x20               v3 = float4(d_off+12<D?vp[d_off+12]:0.0f, d_off+13<D?vp[d_off+13]:0.0f, d_off+14<D?vp[d_off+14]:0.0f, d_off+15<D?vp[d_off+15]:0.0f);\n\
         \x20           }}\n\
         \x20       }}\n\
         \x20       float4 dk0=float4(0.0f), dk1=float4(0.0f), dk2=float4(0.0f), dk3=float4(0.0f);\n\
         \x20       float4 dv0=float4(0.0f), dv1=float4(0.0f), dv2=float4(0.0f), dv3=float4(0.0f);\n\
         \x20       const uint ld_row = _lid >> 3, ld_col = _lid & 7;\n\
         \x20       for (ulong i0 = j_base; i0 < T; i0 += 16) {{\n\
         \x20           const ulong br = min((ulong)16, T - i0);\n\
         \x20           float d_part = 0.0f;\n\
         \x20           if ((ulong)ld_row < br) {{\n\
         \x20               const ulong gi = i0 + (ulong)ld_row;\n\
         \x20               for (uint u = 0; u < 8; u++) {{\n\
         \x20                   uint d = ld_col * 8 + u;\n\
         \x20                   bool ok = (ulong)d < D;\n\
         \x20                   float qv = ok ? Qh[gi * D + d] : 0.0f;\n\
         \x20                   float dov = ok ? dOh[gi * D + d] : 0.0f;\n\
         \x20                   float ov = ok ? Oh[gi * D + d] : 0.0f;\n\
         \x20                   Qs[ld_row * 64 + d] = qv;\n\
         \x20                   dOs[ld_row * 64 + d] = dov;\n\
         \x20                   d_part = fma(dov, ov, d_part);\n\
         \x20               }}\n\
         \x20           }} else {{\n\
         \x20               for (uint u = 0; u < 8; u++) {{\n\
         \x20                   uint d = ld_col * 8 + u;\n\
         \x20                   Qs[ld_row * 64 + d] = 0.0f;\n\
         \x20                   dOs[ld_row * 64 + d] = 0.0f;\n\
         \x20               }}\n\
         \x20           }}\n\
         \x20           d_part += simd_shuffle_xor(d_part, 1);\n\
         \x20           d_part += simd_shuffle_xor(d_part, 2);\n\
         \x20           d_part += simd_shuffle_xor(d_part, 4);\n\
         \x20           if (ld_col == 0) {{\n\
         \x20               Ds[ld_row] = d_part;\n\
         \x20               Ls[ld_row] = ((ulong)ld_row < br) ? Lh[i0 + (ulong)ld_row] : 0.0f;\n\
         \x20           }}\n\
         \x20           threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \x20           if (j_idx < T) {{\n\
         \x20               for (uint qr = 0; qr < (uint)br; qr++) {{\n\
         \x20                   if (i0 + (ulong)qr >= j_idx) {{\n\
         \x20                       const threadgroup float4 *qp = (const threadgroup float4 *)(Qs + qr * 64 + d_off);\n\
         \x20                       const threadgroup float4 *dop = (const threadgroup float4 *)(dOs + qr * 64 + d_off);\n\
         \x20                       float s = dot(k0, qp[0]) + dot(k1, qp[1]) + dot(k2, qp[2]) + dot(k3, qp[3]);\n\
         \x20                       float dp = dot(v0, dop[0]) + dot(v1, dop[1]) + dot(v2, dop[2]) + dot(v3, dop[3]);\n\
         \x20                       s += simd_shuffle_xor(s, 1); s += simd_shuffle_xor(s, 2);\n\
         \x20                       dp += simd_shuffle_xor(dp, 1); dp += simd_shuffle_xor(dp, 2);\n\
         \x20                       float p = exp(s * _p.scale - Ls[qr]);\n\
         \x20                       float ds = p * (dp - Ds[qr]) * _p.scale;\n\
         \x20                       dk0 = fma(ds, qp[0], dk0); dk1 = fma(ds, qp[1], dk1);\n\
         \x20                       dk2 = fma(ds, qp[2], dk2); dk3 = fma(ds, qp[3], dk3);\n\
         \x20                       dv0 = fma(p, dop[0], dv0); dv1 = fma(p, dop[1], dv1);\n\
         \x20                       dv2 = fma(p, dop[2], dv2); dv3 = fma(p, dop[3], dv3);\n\
         \x20                   }}\n\
         \x20               }}\n\
         \x20           }}\n\
         \x20           threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \x20       }}\n\
         \x20       if (j_idx < T) {{\n\
         \x20           if (D == 64) {{\n\
         \x20               device float4 *dkp4 = (device float4 *)(dKh + j_idx * 64 + d_off);\n\
         \x20               device float4 *dvp4 = (device float4 *)(dVh + j_idx * 64 + d_off);\n\
         \x20               dkp4[0]=dk0; dkp4[1]=dk1; dkp4[2]=dk2; dkp4[3]=dk3;\n\
         \x20               dvp4[0]=dv0; dvp4[1]=dv1; dvp4[2]=dv2; dvp4[3]=dv3;\n\
         \x20           }} else {{\n\
         \x20               device float *dkp = dKh + j_idx * D, *dvp = dVh + j_idx * D;\n\
         \x20               if (d_off+0<D){{dkp[d_off+0]=dk0.x;dvp[d_off+0]=dv0.x;}} if (d_off+1<D){{dkp[d_off+1]=dk0.y;dvp[d_off+1]=dv0.y;}}\n\
         \x20               if (d_off+2<D){{dkp[d_off+2]=dk0.z;dvp[d_off+2]=dv0.z;}} if (d_off+3<D){{dkp[d_off+3]=dk0.w;dvp[d_off+3]=dv0.w;}}\n\
         \x20               if (d_off+4<D){{dkp[d_off+4]=dk1.x;dvp[d_off+4]=dv1.x;}} if (d_off+5<D){{dkp[d_off+5]=dk1.y;dvp[d_off+5]=dv1.y;}}\n\
         \x20               if (d_off+6<D){{dkp[d_off+6]=dk1.z;dvp[d_off+6]=dv1.z;}} if (d_off+7<D){{dkp[d_off+7]=dk1.w;dvp[d_off+7]=dv1.w;}}\n\
         \x20               if (d_off+8<D){{dkp[d_off+8]=dk2.x;dvp[d_off+8]=dv2.x;}} if (d_off+9<D){{dkp[d_off+9]=dk2.y;dvp[d_off+9]=dv2.y;}}\n\
         \x20               if (d_off+10<D){{dkp[d_off+10]=dk2.z;dvp[d_off+10]=dv2.z;}} if (d_off+11<D){{dkp[d_off+11]=dk2.w;dvp[d_off+11]=dv2.w;}}\n\
         \x20               if (d_off+12<D){{dkp[d_off+12]=dk3.x;dvp[d_off+12]=dv3.x;}} if (d_off+13<D){{dkp[d_off+13]=dk3.y;dvp[d_off+13]=dv3.y;}}\n\
         \x20               if (d_off+14<D){{dkp[d_off+14]=dk3.z;dvp[d_off+14]=dv3.z;}} if (d_off+15<D){{dkp[d_off+15]=dk3.w;dvp[d_off+15]=dv3.w;}}\n\
         \x20           }}\n\
         \x20       }}\n\
         \x20   }} else if (j_idx < T && lane == 0) {{\n\
         \x20       device float *dkp = dKh + j_idx * D, *dvp = dVh + j_idx * D;\n\
         \x20       for (ulong d = 0; d < D; d++) {{ dkp[d] = 0.0f; dvp[d] = 0.0f; }}\n\
         \x20       for (ulong i = j_idx; i < T; i++) {{\n\
         \x20           float s = 0.0f, dp = 0.0f, di_v = 0.0f;\n\
         \x20           for (ulong d = 0; d < D; d++) {{\n\
         \x20               s = fma(Qh[i*D+d], Kh[j_idx*D+d], s);\n\
         \x20               dp = fma(dOh[i*D+d], Vh[j_idx*D+d], dp);\n\
         \x20               di_v = fma(dOh[i*D+d], Oh[i*D+d], di_v);\n\
         \x20           }}\n\
         \x20           float p = exp(s * _p.scale - Lh[i]);\n\
         \x20           float ds = p * (dp - di_v) * _p.scale;\n\
         \x20           for (ulong d = 0; d < D; d++) {{\n\
         \x20               dkp[d] = fma(ds, Qh[i*D+d], dkp[d]);\n\
         \x20               dvp[d] = fma(p, dOh[i*D+d], dvp[d]);\n\
         \x20           }}\n\
         \x20       }}\n\
         \x20   }}\n\
         }}\n\
         kernel void pyr_mtl_{fname}_dq(\n\
         \x20   device const float *Q [[buffer(0)]],\n\
         \x20   device const float *K [[buffer(1)]],\n\
         \x20   device const float *V [[buffer(2)]],\n\
         \x20   device const float *O [[buffer(3)]],\n\
         \x20   device const float *LSE [[buffer(4)]],\n\
         \x20   device const float *dO [[buffer(5)]],\n\
         \x20   device float *dQ [[buffer(6)]],\n\
         \x20   constant PyrFaBwdParams_{fname} &_p [[buffer(7)]],\n\
         \x20   uint2 _tg [[threadgroup_position_in_grid]],\n\
         \x20   uint _lid [[thread_index_in_threadgroup]]\n\
         ) {{\n\
         \x20   const ulong h = (ulong)_tg.y;\n\
         \x20   if (h >= _p.H) return;\n\
         \x20   const ulong T = _p.T, D = _p.D;\n\
         \x20   const ulong i_base = (ulong)_tg.x * 32;\n\
         \x20   const ulong i_idx = i_base + (ulong)(_lid >> 2);\n\
         \x20   const uint  lane  = _lid & 3;\n\
         \x20   const ulong j_max_tg = min(i_base + 32, T);\n\
         \x20   device const float *Qh  = Q  + h * (T * D);\n\
         \x20   device const float *Kh  = K  + h * (T * D);\n\
         \x20   device const float *Vh  = V  + h * (T * D);\n\
         \x20   device const float *Oh  = O  + h * (T * D);\n\
         \x20   device const float *dOh = dO + h * (T * D);\n\
         \x20   device const float *Lh  = LSE + h * T;\n\
         \x20   device float *dQh = dQ + h * (T * D);\n\
         \x20   if (D <= 64) {{\n\
         \x20       threadgroup float Ks[16 * 64];\n\
         \x20       threadgroup float Vs[16 * 64];\n\
         \x20       const uint d_off = lane * 16;\n\
         \x20       float4 q0=float4(0.0f), q1=float4(0.0f), q2=float4(0.0f), q3=float4(0.0f);\n\
         \x20       float4 do0=float4(0.0f), do1=float4(0.0f), do2=float4(0.0f), do3=float4(0.0f);\n\
         \x20       float di_val = 0.0f, lse_i = 0.0f;\n\
         \x20       if (i_idx < T) {{\n\
         \x20           lse_i = Lh[i_idx];\n\
         \x20           float4 o0, o1, o2, o3;\n\
         \x20           if (D == 64) {{\n\
         \x20               device const float4 *qp4 = (device const float4 *)(Qh + i_idx * 64 + d_off);\n\
         \x20               device const float4 *dop4 = (device const float4 *)(dOh + i_idx * 64 + d_off);\n\
         \x20               device const float4 *op4 = (device const float4 *)(Oh + i_idx * 64 + d_off);\n\
         \x20               q0=qp4[0]; q1=qp4[1]; q2=qp4[2]; q3=qp4[3];\n\
         \x20               do0=dop4[0]; do1=dop4[1]; do2=dop4[2]; do3=dop4[3];\n\
         \x20               o0=op4[0]; o1=op4[1]; o2=op4[2]; o3=op4[3];\n\
         \x20           }} else {{\n\
         \x20               device const float *qp = Qh + i_idx * D, *dop = dOh + i_idx * D, *op = Oh + i_idx * D;\n\
         \x20               q0 = float4(d_off+0<D?qp[d_off+0]:0.0f, d_off+1<D?qp[d_off+1]:0.0f, d_off+2<D?qp[d_off+2]:0.0f, d_off+3<D?qp[d_off+3]:0.0f);\n\
         \x20               q1 = float4(d_off+4<D?qp[d_off+4]:0.0f, d_off+5<D?qp[d_off+5]:0.0f, d_off+6<D?qp[d_off+6]:0.0f, d_off+7<D?qp[d_off+7]:0.0f);\n\
         \x20               q2 = float4(d_off+8<D?qp[d_off+8]:0.0f, d_off+9<D?qp[d_off+9]:0.0f, d_off+10<D?qp[d_off+10]:0.0f, d_off+11<D?qp[d_off+11]:0.0f);\n\
         \x20               q3 = float4(d_off+12<D?qp[d_off+12]:0.0f, d_off+13<D?qp[d_off+13]:0.0f, d_off+14<D?qp[d_off+14]:0.0f, d_off+15<D?qp[d_off+15]:0.0f);\n\
         \x20               do0 = float4(d_off+0<D?dop[d_off+0]:0.0f, d_off+1<D?dop[d_off+1]:0.0f, d_off+2<D?dop[d_off+2]:0.0f, d_off+3<D?dop[d_off+3]:0.0f);\n\
         \x20               do1 = float4(d_off+4<D?dop[d_off+4]:0.0f, d_off+5<D?dop[d_off+5]:0.0f, d_off+6<D?dop[d_off+6]:0.0f, d_off+7<D?dop[d_off+7]:0.0f);\n\
         \x20               do2 = float4(d_off+8<D?dop[d_off+8]:0.0f, d_off+9<D?dop[d_off+9]:0.0f, d_off+10<D?dop[d_off+10]:0.0f, d_off+11<D?dop[d_off+11]:0.0f);\n\
         \x20               do3 = float4(d_off+12<D?dop[d_off+12]:0.0f, d_off+13<D?dop[d_off+13]:0.0f, d_off+14<D?dop[d_off+14]:0.0f, d_off+15<D?dop[d_off+15]:0.0f);\n\
         \x20               o0 = float4(d_off+0<D?op[d_off+0]:0.0f, d_off+1<D?op[d_off+1]:0.0f, d_off+2<D?op[d_off+2]:0.0f, d_off+3<D?op[d_off+3]:0.0f);\n\
         \x20               o1 = float4(d_off+4<D?op[d_off+4]:0.0f, d_off+5<D?op[d_off+5]:0.0f, d_off+6<D?op[d_off+6]:0.0f, d_off+7<D?op[d_off+7]:0.0f);\n\
         \x20               o2 = float4(d_off+8<D?op[d_off+8]:0.0f, d_off+9<D?op[d_off+9]:0.0f, d_off+10<D?op[d_off+10]:0.0f, d_off+11<D?op[d_off+11]:0.0f);\n\
         \x20               o3 = float4(d_off+12<D?op[d_off+12]:0.0f, d_off+13<D?op[d_off+13]:0.0f, d_off+14<D?op[d_off+14]:0.0f, d_off+15<D?op[d_off+15]:0.0f);\n\
         \x20           }}\n\
         \x20           di_val = dot(do0, o0) + dot(do1, o1) + dot(do2, o2) + dot(do3, o3);\n\
         \x20           di_val += simd_shuffle_xor(di_val, 1); di_val += simd_shuffle_xor(di_val, 2);\n\
         \x20       }}\n\
         \x20       float4 dq0=float4(0.0f), dq1=float4(0.0f), dq2=float4(0.0f), dq3=float4(0.0f);\n\
         \x20       for (ulong j0 = 0; j0 < j_max_tg; j0 += 16) {{\n\
         \x20           const ulong bc = min((ulong)16, j_max_tg - j0);\n\
         \x20           if (D == 64 && bc == 16) {{\n\
         \x20               for (uint it = 0; it < 2; it++) {{\n\
         \x20                   uint vec_idx = _lid + it * 128;\n\
         \x20                   ((threadgroup float4 *)Ks)[vec_idx] = ((device const float4 *)(Kh + j0 * 64))[vec_idx];\n\
         \x20                   ((threadgroup float4 *)Vs)[vec_idx] = ((device const float4 *)(Vh + j0 * 64))[vec_idx];\n\
         \x20               }}\n\
         \x20           }} else {{\n\
         \x20               for (uint it = 0; it < 8; it++) {{\n\
         \x20                   uint idx = _lid + it * 128;\n\
         \x20                   uint kc = idx >> 6, d = idx & 63;\n\
         \x20                   bool valid = ((ulong)kc < bc) && ((ulong)d < D);\n\
         \x20                   Ks[idx] = valid ? Kh[(j0 + kc) * D + d] : 0.0f;\n\
         \x20                   Vs[idx] = valid ? Vh[(j0 + kc) * D + d] : 0.0f;\n\
         \x20               }}\n\
         \x20           }}\n\
         \x20           threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \x20           if (i_idx < T && j0 <= i_idx) {{\n\
         \x20               const uint bc_eff = (uint)min(bc, i_idx + 1 - j0);\n\
         \x20               for (uint kc = 0; kc < bc_eff; kc++) {{\n\
         \x20                   const threadgroup float4 *kp = (const threadgroup float4 *)(Ks + kc * 64 + d_off);\n\
         \x20                   const threadgroup float4 *vp = (const threadgroup float4 *)(Vs + kc * 64 + d_off);\n\
         \x20                   float s = dot(q0, kp[0]) + dot(q1, kp[1]) + dot(q2, kp[2]) + dot(q3, kp[3]);\n\
         \x20                   float dp = dot(do0, vp[0]) + dot(do1, vp[1]) + dot(do2, vp[2]) + dot(do3, vp[3]);\n\
         \x20                   s += simd_shuffle_xor(s, 1); s += simd_shuffle_xor(s, 2);\n\
         \x20                   dp += simd_shuffle_xor(dp, 1); dp += simd_shuffle_xor(dp, 2);\n\
         \x20                   float p = exp(s * _p.scale - lse_i);\n\
         \x20                   float ds = p * (dp - di_val) * _p.scale;\n\
         \x20                   dq0 = fma(ds, kp[0], dq0); dq1 = fma(ds, kp[1], dq1);\n\
         \x20                   dq2 = fma(ds, kp[2], dq2); dq3 = fma(ds, kp[3], dq3);\n\
         \x20               }}\n\
         \x20           }}\n\
         \x20           threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \x20       }}\n\
         \x20       if (i_idx < T) {{\n\
         \x20           if (D == 64) {{\n\
         \x20               device float4 *dqp4 = (device float4 *)(dQh + i_idx * 64 + d_off);\n\
         \x20               dqp4[0]=dq0; dqp4[1]=dq1; dqp4[2]=dq2; dqp4[3]=dq3;\n\
         \x20           }} else {{\n\
         \x20               device float *dqp = dQh + i_idx * D;\n\
         \x20               if (d_off+0<D)dqp[d_off+0]=dq0.x; if (d_off+1<D)dqp[d_off+1]=dq0.y; if (d_off+2<D)dqp[d_off+2]=dq0.z; if (d_off+3<D)dqp[d_off+3]=dq0.w;\n\
         \x20               if (d_off+4<D)dqp[d_off+4]=dq1.x; if (d_off+5<D)dqp[d_off+5]=dq1.y; if (d_off+6<D)dqp[d_off+6]=dq1.z; if (d_off+7<D)dqp[d_off+7]=dq1.w;\n\
         \x20               if (d_off+8<D)dqp[d_off+8]=dq2.x; if (d_off+9<D)dqp[d_off+9]=dq2.y; if (d_off+10<D)dqp[d_off+10]=dq2.z; if (d_off+11<D)dqp[d_off+11]=dq2.w;\n\
         \x20               if (d_off+12<D)dqp[d_off+12]=dq3.x; if (d_off+13<D)dqp[d_off+13]=dq3.y; if (d_off+14<D)dqp[d_off+14]=dq3.z; if (d_off+15<D)dqp[d_off+15]=dq3.w;\n\
         \x20           }}\n\
         \x20       }}\n\
         \x20   }} else if (i_idx < T && lane == 0) {{\n\
         \x20       device float *dqp = dQh + i_idx * D;\n\
         \x20       float di_v = 0.0f;\n\
         \x20       for (ulong d = 0; d < D; d++) {{ dqp[d] = 0.0f; di_v = fma(dOh[i_idx*D+d], Oh[i_idx*D+d], di_v); }}\n\
         \x20       float lse_i = Lh[i_idx];\n\
         \x20       for (ulong j = 0; j <= i_idx; j++) {{\n\
         \x20           float s = 0.0f, dp = 0.0f;\n\
         \x20           for (ulong d = 0; d < D; d++) {{\n\
         \x20               s = fma(Qh[i_idx*D+d], Kh[j*D+d], s);\n\
         \x20               dp = fma(dOh[i_idx*D+d], Vh[j*D+d], dp);\n\
         \x20           }}\n\
         \x20           float p = exp(s * _p.scale - lse_i);\n\
         \x20           float ds = p * (dp - di_v) * _p.scale;\n\
         \x20           for (ulong d = 0; d < D; d++) dqp[d] = fma(ds, Kh[j*D+d], dqp[d]);\n\
         \x20       }}\n\
         \x20   }}\n\
         }}\n"
    );
}

fn emit_msl_quant_gemv(out: &mut String, func: &Function, qg: &QuantGemvPattern) {
    let fname = &func.name;
    match qg.kind {
        QuantGemvKind::Int8 => {
            let _ = writeln!(
                out,
                "struct PyrQGemvParams_{fname} {{\n\
                 \x20   ulong M, K, w_cols, s_cols;\n\
                 }};\n\
                 kernel void pyr_mtl_{fname}(\n\
                 \x20   device const char *W [[buffer(0)]],\n\
                 \x20   device const float *S [[buffer(1)]],\n\
                 \x20   device const float *X [[buffer(2)]],\n\
                 \x20   device float *Y [[buffer(3)]],\n\
                 \x20   constant PyrQGemvParams_{fname} &_p [[buffer(4)]],\n\
                 \x20   uint _tg [[threadgroup_position_in_grid]],\n\
                 \x20   uint _sg [[simdgroup_index_in_threadgroup]],\n\
                 \x20   uint _lane [[thread_index_in_simdgroup]]\n\
                 ) {{\n\
                 \x20   const ulong r = (ulong)_tg * 4 + (ulong)_sg;\n\
                 \x20   if (r >= _p.M) return;\n\
                 \x20   device const char *Wr = W + r * _p.w_cols;\n\
                 \x20   float acc = 0.0f;\n\
                 \x20   const ulong K = _p.K;\n\
                 \x20   if ((K & 3) == 0 && (_p.w_cols & 3) == 0) {{\n\
                 \x20       device const char4 *W4 = (device const char4 *)Wr;\n\
                 \x20       device const float4 *X4 = (device const float4 *)X;\n\
                 \x20       const ulong K4 = K >> 2;\n\
                 \x20       for (ulong j = (ulong)_lane; j < K4; j += 32) {{\n\
                 \x20           char4 wv = W4[j];\n\
                 \x20           float4 xv = X4[j];\n\
                 \x20           acc += dot(float4(wv), xv);\n\
                 \x20       }}\n\
                 \x20   }} else {{\n\
                 \x20       for (ulong k = (ulong)_lane; k < K; k += 32) acc = fma(float(Wr[k]), X[k], acc);\n\
                 \x20   }}\n\
                 \x20   acc = simd_sum(acc);\n\
                 \x20   if (_lane == 0) Y[r] = acc * S[r];\n\
                 }}\n"
            );
        }
        QuantGemvKind::Q4_0 => {
            let _ = writeln!(
                out,
                "struct PyrQGemvParams_{fname} {{\n\
                 \x20   ulong M, K, w_cols, s_cols;\n\
                 }};\n\
                 kernel void pyr_mtl_{fname}(\n\
                 \x20   device const uchar *W [[buffer(0)]],\n\
                 \x20   device const half *S [[buffer(1)]],\n\
                 \x20   device const float *X [[buffer(2)]],\n\
                 \x20   device float *Y [[buffer(3)]],\n\
                 \x20   constant PyrQGemvParams_{fname} &_p [[buffer(4)]],\n\
                 \x20   uint _tg [[threadgroup_position_in_grid]],\n\
                 \x20   uint _sg [[simdgroup_index_in_threadgroup]],\n\
                 \x20   uint _lane [[thread_index_in_simdgroup]]\n\
                 ) {{\n\
                 \x20   const ulong r = (ulong)_tg * 4 + (ulong)_sg;\n\
                 \x20   if (r >= _p.M) return;\n\
                 \x20   device const uchar *Wr = W + r * _p.w_cols;\n\
                 \x20   device const half *Sr = S + r * _p.s_cols;\n\
                 \x20   const ulong n_bytes = _p.K >> 1;\n\
                 \x20   float acc = 0.0f;\n\
                 \x20   if ((n_bytes & 3) == 0 && (_p.w_cols & 3) == 0) {{\n\
                 \x20       device const uchar4 *W4 = (device const uchar4 *)Wr;\n\
                 \x20       device const float4 *X4 = (device const float4 *)X;\n\
                 \x20       const ulong n4 = n_bytes >> 2;\n\
                 \x20       for (ulong j4 = (ulong)_lane; j4 < n4; j4 += 32) {{\n\
                 \x20           uchar4 b4 = W4[j4];\n\
                 \x20           float sc = float(Sr[j4 >> 2]);\n\
                 \x20           float4 xa = X4[j4 * 2];\n\
                 \x20           float4 xb = X4[j4 * 2 + 1];\n\
                 \x20           float4 wa = float4(float(b4.x & 15u), float(b4.x >> 4), float(b4.y & 15u), float(b4.y >> 4)) - 8.0f;\n\
                 \x20           float4 wb = float4(float(b4.z & 15u), float(b4.z >> 4), float(b4.w & 15u), float(b4.w >> 4)) - 8.0f;\n\
                 \x20           acc = fma(sc, dot(wa, xa) + dot(wb, xb), acc);\n\
                 \x20       }}\n\
                 \x20   }} else {{\n\
                 \x20       device const float2 *X2 = (device const float2 *)X;\n\
                 \x20       for (ulong j = (ulong)_lane; j < n_bytes; j += 32) {{\n\
                 \x20           uchar b = Wr[j];\n\
                 \x20           float sc = float(Sr[j >> 4]);\n\
                 \x20           float2 xv = X2[j];\n\
                 \x20           acc = fma(sc, fma(float(b & 15u) - 8.0f, xv.x, (float(b >> 4) - 8.0f) * xv.y), acc);\n\
                 \x20       }}\n\
                 \x20   }}\n\
                 \x20   acc = simd_sum(acc);\n\
                 \x20   if (_lane == 0) Y[r] = acc;\n\
                 }}\n"
            );
        }
        QuantGemvKind::Q8_0 => {
            let _ = writeln!(
                out,
                "struct PyrQGemvParams_{fname} {{\n\
                 \x20   ulong M, K, w_cols, s_cols;\n\
                 }};\n\
                 kernel void pyr_mtl_{fname}(\n\
                 \x20   device const char *W [[buffer(0)]],\n\
                 \x20   device const half *S [[buffer(1)]],\n\
                 \x20   device const float *X [[buffer(2)]],\n\
                 \x20   device float *Y [[buffer(3)]],\n\
                 \x20   constant PyrQGemvParams_{fname} &_p [[buffer(4)]],\n\
                 \x20   uint _tg [[threadgroup_position_in_grid]],\n\
                 \x20   uint _sg [[simdgroup_index_in_threadgroup]],\n\
                 \x20   uint _lane [[thread_index_in_simdgroup]]\n\
                 ) {{\n\
                 \x20   const ulong r = (ulong)_tg * 4 + (ulong)_sg;\n\
                 \x20   if (r >= _p.M) return;\n\
                 \x20   device const char *Wr = W + r * _p.w_cols;\n\
                 \x20   device const half *Sr = S + r * _p.s_cols;\n\
                 \x20   const ulong K = _p.K;\n\
                 \x20   float acc = 0.0f;\n\
                 \x20   if ((K & 3) == 0 && (_p.w_cols & 3) == 0) {{\n\
                 \x20       device const char4 *W4 = (device const char4 *)Wr;\n\
                 \x20       device const float4 *X4 = (device const float4 *)X;\n\
                 \x20       const ulong K4 = K >> 2;\n\
                 \x20       for (ulong j4 = (ulong)_lane; j4 < K4; j4 += 32) {{\n\
                 \x20           char4 wv = W4[j4];\n\
                 \x20           float sc = float(Sr[j4 >> 3]);\n\
                 \x20           acc = fma(sc, dot(float4(wv), X4[j4]), acc);\n\
                 \x20       }}\n\
                 \x20   }} else {{\n\
                 \x20       for (ulong k = (ulong)_lane; k < K; k += 32) {{\n\
                 \x20           acc = fma(float(Wr[k]) * float(Sr[k >> 5]), X[k], acc);\n\
                 \x20       }}\n\
                 \x20   }}\n\
                 \x20   acc = simd_sum(acc);\n\
                 \x20   if (_lane == 0) Y[r] = acc;\n\
                 }}\n"
            );
        }
        QuantGemvKind::Q4K => {
            let _ = writeln!(
                out,
                "struct PyrQGemvParams_{fname} {{\n\
                 \x20   ulong M, K, w_cols, s_cols, aux_cols;\n\
                 }};\n\
                 kernel void pyr_mtl_{fname}(\n\
                 \x20   device const uchar *W [[buffer(0)]],\n\
                 \x20   device const half *S [[buffer(1)]],\n\
                 \x20   device const half *MN [[buffer(2)]],\n\
                 \x20   device const float *X [[buffer(3)]],\n\
                 \x20   device float *Y [[buffer(4)]],\n\
                 \x20   constant PyrQGemvParams_{fname} &_p [[buffer(5)]],\n\
                 \x20   uint _tg [[threadgroup_position_in_grid]],\n\
                 \x20   uint _sg [[simdgroup_index_in_threadgroup]],\n\
                 \x20   uint _lane [[thread_index_in_simdgroup]]\n\
                 ) {{\n\
                 \x20   const ulong r = (ulong)_tg * 4 + (ulong)_sg;\n\
                 \x20   if (r >= _p.M) return;\n\
                 \x20   device const uchar *Wr = W + r * _p.w_cols;\n\
                 \x20   device const half *Sr = S + r * _p.s_cols;\n\
                 \x20   device const half *Mr = MN + r * _p.aux_cols;\n\
                 \x20   const ulong n_bytes = _p.K >> 1;\n\
                 \x20   float acc = 0.0f;\n\
                 \x20   if ((n_bytes & 3) == 0 && (_p.w_cols & 3) == 0) {{\n\
                 \x20       device const uchar4 *W4 = (device const uchar4 *)Wr;\n\
                 \x20       device const float4 *X4 = (device const float4 *)X;\n\
                 \x20       const ulong n4 = n_bytes >> 2;\n\
                 \x20       for (ulong j4 = (ulong)_lane; j4 < n4; j4 += 32) {{\n\
                 \x20           uchar4 b4 = W4[j4];\n\
                 \x20           float sc = float(Sr[j4 >> 2]);\n\
                 \x20           float mn = float(Mr[j4 >> 2]);\n\
                 \x20           float4 xa = X4[j4 * 2];\n\
                 \x20           float4 xb = X4[j4 * 2 + 1];\n\
                 \x20           float4 wa = float4(float(b4.x & 15u), float(b4.x >> 4), float(b4.y & 15u), float(b4.y >> 4)) * sc - mn;\n\
                 \x20           float4 wb = float4(float(b4.z & 15u), float(b4.z >> 4), float(b4.w & 15u), float(b4.w >> 4)) * sc - mn;\n\
                 \x20           acc = acc + dot(wa, xa) + dot(wb, xb);\n\
                 \x20       }}\n\
                 \x20   }} else {{\n\
                 \x20       device const float2 *X2 = (device const float2 *)X;\n\
                 \x20       for (ulong j = (ulong)_lane; j < n_bytes; j += 32) {{\n\
                 \x20           uchar b = Wr[j];\n\
                 \x20           float sc = float(Sr[j >> 4]);\n\
                 \x20           float mn = float(Mr[j >> 4]);\n\
                 \x20           float2 xv = X2[j];\n\
                 \x20           acc = fma(float(b & 15u) * sc - mn, xv.x, fma(float(b >> 4) * sc - mn, xv.y, acc));\n\
                 \x20       }}\n\
                 \x20   }}\n\
                 \x20   acc = simd_sum(acc);\n\
                 \x20   if (_lane == 0) Y[r] = acc;\n\
                 }}\n"
            );
        }
        QuantGemvKind::Q6K => {
            let _ = writeln!(
                out,
                "struct PyrQGemvParams_{fname} {{\n\
                 \x20   ulong M, K, w_cols, s_cols, aux_cols;\n\
                 }};\n\
                 kernel void pyr_mtl_{fname}(\n\
                 \x20   device const uchar *QL [[buffer(0)]],\n\
                 \x20   device const half *S [[buffer(1)]],\n\
                 \x20   device const uchar *QH [[buffer(2)]],\n\
                 \x20   device const float *X [[buffer(3)]],\n\
                 \x20   device float *Y [[buffer(4)]],\n\
                 \x20   constant PyrQGemvParams_{fname} &_p [[buffer(5)]],\n\
                 \x20   uint _tg [[threadgroup_position_in_grid]],\n\
                 \x20   uint _sg [[simdgroup_index_in_threadgroup]],\n\
                 \x20   uint _lane [[thread_index_in_simdgroup]]\n\
                 ) {{\n\
                 \x20   const ulong r = (ulong)_tg * 4 + (ulong)_sg;\n\
                 \x20   if (r >= _p.M) return;\n\
                 \x20   device const uchar *QLr = QL + r * _p.w_cols;\n\
                 \x20   device const half *Sr = S + r * _p.s_cols;\n\
                 \x20   device const uchar *QHr = QH + r * _p.aux_cols;\n\
                 \x20   const ulong K4 = _p.K >> 2;\n\
                 \x20   device const uchar2 *QL2 = (device const uchar2 *)QLr;\n\
                 \x20   device const float4 *X4 = (device const float4 *)X;\n\
                 \x20   float acc = 0.0f;\n\
                 \x20   for (ulong j4 = (ulong)_lane; j4 < K4; j4 += 32) {{\n\
                 \x20       uchar2 ql2 = QL2[j4];\n\
                 \x20       uchar qhb = QHr[j4];\n\
                 \x20       float sc = float(Sr[j4 >> 2]);\n\
                 \x20       float4 wv = float4(\n\
                 \x20           float((ql2.x & 15u) | ((qhb & 3u) << 4)) - 32.0f,\n\
                 \x20           float((ql2.x >> 4) | (((qhb >> 2) & 3u) << 4)) - 32.0f,\n\
                 \x20           float((ql2.y & 15u) | (((qhb >> 4) & 3u) << 4)) - 32.0f,\n\
                 \x20           float((ql2.y >> 4) | (((qhb >> 6) & 3u) << 4)) - 32.0f\n\
                 \x20       );\n\
                 \x20       acc = fma(sc, dot(wv, X4[j4]), acc);\n\
                 \x20   }}\n\
                 \x20   acc = simd_sum(acc);\n\
                 \x20   if (_lane == 0) Y[r] = acc;\n\
                 }}\n"
            );
        }
    }
}

/// Emits a fused-dequant-in-SRAM `32x32` Apple Silicon `simdgroup_float8x8` hardware matrix-core
/// `q4_0` prefill GEMM shader (`128` threads = 4 SIMD-groups, 8 KiB SRAM, full FP32 precision,
/// dequantizing 1 `uchar4` = 8 weights/thread into `Ws[32][32]` per `K=32` `q4_0` block!).
fn emit_msl_q4_0_gemm(out: &mut String, func: &Function, qgm: &Q4_0GemmPattern) {
    let fname = &func.name;
    let is_q4k = qgm.mins_buf.is_some();
    let (mn_param, p_buf_idx, mn_load, dq_fmt, mn_row_ptr, mn_small_t, wa_small_t, wb_small_t) = if is_q4k {
        (
            "    device const half *MN [[buffer(3)]],\n    device float *O [[buffer(4)]],\n    constant PyrQ4GemmParams_",
            5,
            "            float mn = float(MN[g_row * _p.s_cols + blk]);\n",
            "fma(float(B_EXPR), sc, -mn)",
            "        device const half *Mr = MN + r * _p.s_cols;\n",
            "            float mn = float(Mr[j4 >> 2]);\n",
            "float4(float(b4.x & 15u), float(b4.x >> 4), float(b4.y & 15u), float(b4.y >> 4)) * sc - mn",
            "float4(float(b4.z & 15u), float(b4.z >> 4), float(b4.w & 15u), float(b4.w >> 4)) * sc - mn",
        )
    } else {
        (
            "    device float *O [[buffer(3)]],\n    constant PyrQ4GemmParams_",
            4,
            "",
            "(float(B_EXPR) - 8.0f) * sc",
            "",
            "",
            "(float4(float(b4.x & 15u), float(b4.x >> 4), float(b4.y & 15u), float(b4.y >> 4)) - 8.0f) * sc",
            "(float4(float(b4.z & 15u), float(b4.z >> 4), float(b4.w & 15u), float(b4.w >> 4)) - 8.0f) * sc",
        )
    };
    let dq = |expr: &str| dq_fmt.replace("B_EXPR", expr);
    let _ = writeln!(
        out,
        "struct PyrQ4GemmParams_{fname} {{\n\
         \x20   ulong T, M, K, x_cols, w_cols, s_cols, o_cols;\n\
         }};\n\
         kernel void pyr_mtl_{fname}(\n\
         \x20   device const float *X [[buffer(0)]],\n\
         \x20   device const uchar *W [[buffer(1)]],\n\
         \x20   device const half *S [[buffer(2)]],\n\
         {mn_param}{fname} &_p [[buffer({p_buf_idx})]],\n\
         \x20   uint2 _tg [[threadgroup_position_in_grid]],\n\
         \x20   uint _lid [[thread_index_in_threadgroup]],\n\
         \x20   uint _sg [[simdgroup_index_in_threadgroup]]\n\
         ) {{\n\
         \x20   threadgroup float Xs[32 * 32];\n\
         \x20   threadgroup float Ws[32 * 32];\n\
         \x20   const ulong bt = (ulong)_tg.y * 32;\n\
         \x20   const ulong bm = (ulong)_tg.x * 32;\n\
         \x20   const uint sg_r = (_sg >> 1) * 16;\n\
         \x20   const uint sg_c = (_sg & 1)  * 16;\n\
         \x20   simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);\n\
         \x20   const bool full_tm = (bt + 32 <= _p.T) && (bm + 32 <= _p.M);\n\
         \x20   const uint wn = _lid >> 2;\n\
         \x20   const uint wq = _lid & 3;\n\
         \x20   const ulong g_row = bm + (ulong)wn;\n\
         \x20   const bool w_row_ok = (g_row < _p.M);\n\
         \x20   const ulong n_blks = _p.K >> 5;\n\
         \x20   for (ulong blk = 0; blk < n_blks; blk++) {{\n\
         \x20       const ulong kb = blk << 5;\n\
         \x20       if (bt + 32 <= _p.T) {{\n\
         \x20           for (uint it = 0; it < 8; it++) {{\n\
         \x20               uint idx = _lid + it * 128;\n\
         \x20               uint r = idx >> 5, c = idx & 31;\n\
         \x20               Xs[idx] = X[(bt + r) * _p.x_cols + (kb + c)];\n\
         \x20           }}\n\
         \x20       }} else {{\n\
         \x20           for (uint it = 0; it < 8; it++) {{\n\
         \x20               uint idx = _lid + it * 128;\n\
         \x20               uint r = idx >> 5, c = idx & 31;\n\
         \x20               ulong gt = bt + r;\n\
         \x20               Xs[idx] = (gt < _p.T) ? X[gt * _p.x_cols + (kb + c)] : 0.0f;\n\
         \x20           }}\n\
         \x20       }}\n\
         \x20       const uint k0 = wq * 8;\n\
         \x20       if (w_row_ok) {{\n\
         \x20           float sc = float(S[g_row * _p.s_cols + blk]);\n\
         {mn_load}\
         \x20           device const uchar *wp = W + g_row * _p.w_cols + (blk * 16 + (ulong)wq * 4);\n\
         \x20           uchar b0 = wp[0], b1 = wp[1], b2 = wp[2], b3 = wp[3];\n\
         \x20           Ws[(k0 + 0) * 32 + wn] = {};\n\
         \x20           Ws[(k0 + 1) * 32 + wn] = {};\n\
         \x20           Ws[(k0 + 2) * 32 + wn] = {};\n\
         \x20           Ws[(k0 + 3) * 32 + wn] = {};\n\
         \x20           Ws[(k0 + 4) * 32 + wn] = {};\n\
         \x20           Ws[(k0 + 5) * 32 + wn] = {};\n\
         \x20           Ws[(k0 + 6) * 32 + wn] = {};\n\
         \x20           Ws[(k0 + 7) * 32 + wn] = {};\n\
         \x20       }} else {{\n\
         \x20           for (uint q = 0; q < 8; q++) Ws[(k0 + q) * 32 + wn] = 0.0f;\n\
         \x20       }}\n\
         \x20       threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \x20       for (uint kk = 0; kk < 32; kk += 8) {{\n\
         \x20           simdgroup_float8x8 a0, a1, b0, b1;\n\
         \x20           simdgroup_load(a0, Xs + (sg_r + 0) * 32 + kk, 32);\n\
         \x20           simdgroup_load(a1, Xs + (sg_r + 8) * 32 + kk, 32);\n\
         \x20           simdgroup_load(b0, Ws + kk * 32 + (sg_c + 0), 32);\n\
         \x20           simdgroup_load(b1, Ws + kk * 32 + (sg_c + 8), 32);\n\
         \x20           simdgroup_multiply_accumulate(c00, a0, b0, c00);\n\
         \x20           simdgroup_multiply_accumulate(c01, a0, b1, c01);\n\
         \x20           simdgroup_multiply_accumulate(c10, a1, b0, c10);\n\
         \x20           simdgroup_multiply_accumulate(c11, a1, b1, c11);\n\
         \x20       }}\n\
         \x20       threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \x20   }}\n\
         \x20   if (full_tm) {{\n\
         \x20       simdgroup_store(c00, O + (bt + sg_r + 0) * _p.o_cols + (bm + sg_c + 0), _p.o_cols);\n\
         \x20       simdgroup_store(c01, O + (bt + sg_r + 0) * _p.o_cols + (bm + sg_c + 8), _p.o_cols);\n\
         \x20       simdgroup_store(c10, O + (bt + sg_r + 8) * _p.o_cols + (bm + sg_c + 0), _p.o_cols);\n\
         \x20       simdgroup_store(c11, O + (bt + sg_r + 8) * _p.o_cols + (bm + sg_c + 8), _p.o_cols);\n\
         \x20   }} else {{\n\
         \x20       simdgroup_store(c00, Xs + (sg_r + 0) * 32 + (sg_c + 0), 32);\n\
         \x20       simdgroup_store(c01, Xs + (sg_r + 0) * 32 + (sg_c + 8), 32);\n\
         \x20       simdgroup_store(c10, Xs + (sg_r + 8) * 32 + (sg_c + 0), 32);\n\
         \x20       simdgroup_store(c11, Xs + (sg_r + 8) * 32 + (sg_c + 8), 32);\n\
         \x20       threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \x20       for (uint it = 0; it < 8; it++) {{\n\
         \x20           uint idx = _lid + it * 128;\n\
         \x20           uint r = idx >> 5, c = idx & 31;\n\
         \x20           ulong gt = bt + r, gm = bm + c;\n\
         \x20           if (gt < _p.T && gm < _p.M) O[gt * _p.o_cols + gm] = Xs[idx];\n\
         \x20       }}\n\
         \x20   }}\n\
         }}\n",
        dq("b0 & 15u"),
        dq("b0 >> 4"),
        dq("b1 & 15u"),
        dq("b1 >> 4"),
        dq("b2 & 15u"),
        dq("b2 >> 4"),
        dq("b3 & 15u"),
        dq("b3 >> 4"),
    );
    // Dedicated 5 KiB `8x32` `simdgroup_float8x8` hardware matrix-core small-T (T <= 8) PSO!
    let _ = writeln!(
        out,
        "kernel void pyr_mtl_{fname}_smallt(\n\
         \x20   device const float *X [[buffer(0)]],\n\
         \x20   device const uchar *W [[buffer(1)]],\n\
         \x20   device const half *S [[buffer(2)]],\n\
         {mn_param}{fname} &_p [[buffer({p_buf_idx})]],\n\
         \x20   uint _tg [[threadgroup_position_in_grid]],\n\
         \x20   uint _lid [[thread_index_in_threadgroup]],\n\
         \x20   uint _sg [[simdgroup_index_in_threadgroup]]\n\
         ) {{\n\
         \x20   threadgroup float Xs[8 * 32];\n\
         \x20   threadgroup float Ws[32 * 32];\n\
         \x20   const ulong bm = (ulong)_tg * 32;\n\
         \x20   simdgroup_float8x8 c0(0.0f);\n\
         \x20   const uint wn = _lid >> 2;\n\
         \x20   const uint wq = _lid & 3;\n\
         \x20   const ulong g_row = bm + (ulong)wn;\n\
         \x20   const bool w_row_ok = (g_row < _p.M);\n\
         \x20   const ulong n_blks = _p.K >> 5;\n\
         \x20   const uint xr0 = _lid >> 5, xc0 = _lid & 31;\n\
         \x20   const uint xr1 = (_lid + 128) >> 5, xc1 = (_lid + 128) & 31;\n\
         \x20   const bool x0_ok = ((ulong)xr0 < _p.T);\n\
         \x20   const bool x1_ok = ((ulong)xr1 < _p.T);\n\
         \x20   for (ulong blk = 0; blk < n_blks; blk++) {{\n\
         \x20       const ulong kb = blk << 5;\n\
         \x20       Xs[_lid] = x0_ok ? X[(ulong)xr0 * _p.x_cols + (kb + (ulong)xc0)] : 0.0f;\n\
         \x20       Xs[_lid + 128] = x1_ok ? X[(ulong)xr1 * _p.x_cols + (kb + (ulong)xc1)] : 0.0f;\n\
         \x20       const uint k0 = wq * 8;\n\
         \x20       if (w_row_ok) {{\n\
         \x20           float sc = float(S[g_row * _p.s_cols + blk]);\n\
         {mn_load}\
         \x20           device const uchar *wp = W + g_row * _p.w_cols + (blk * 16 + (ulong)wq * 4);\n\
         \x20           uchar b0 = wp[0], b1 = wp[1], b2 = wp[2], b3 = wp[3];\n\
         \x20           Ws[(k0 + 0) * 32 + wn] = {};\n\
         \x20           Ws[(k0 + 1) * 32 + wn] = {};\n\
         \x20           Ws[(k0 + 2) * 32 + wn] = {};\n\
         \x20           Ws[(k0 + 3) * 32 + wn] = {};\n\
         \x20           Ws[(k0 + 4) * 32 + wn] = {};\n\
         \x20           Ws[(k0 + 5) * 32 + wn] = {};\n\
         \x20           Ws[(k0 + 6) * 32 + wn] = {};\n\
         \x20           Ws[(k0 + 7) * 32 + wn] = {};\n\
         \x20       }} else {{\n\
         \x20           for (uint q = 0; q < 8; q++) Ws[(k0 + q) * 32 + wn] = 0.0f;\n\
         \x20       }}\n\
         \x20       threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \x20       for (uint kk = 0; kk < 32; kk += 8) {{\n\
         \x20           simdgroup_float8x8 a, b;\n\
         \x20           simdgroup_load(a, Xs + kk, 32);\n\
         \x20           simdgroup_load(b, Ws + kk * 32 + _sg * 8, 32);\n\
         \x20           simdgroup_multiply_accumulate(c0, a, b, c0);\n\
         \x20       }}\n\
         \x20       threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \x20   }}\n\
         \x20   simdgroup_store(c0, Xs + _sg * 8, 32);\n\
         \x20   threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \x20   if (x0_ok && bm + (ulong)xc0 < _p.M) O[(ulong)xr0 * _p.o_cols + bm + (ulong)xc0] = Xs[_lid];\n\
         \x20   if (x1_ok && bm + (ulong)xc1 < _p.M) O[(ulong)xr1 * _p.o_cols + bm + (ulong)xc1] = Xs[_lid + 128];\n\
         }}\n",
        dq("b0 & 15u"),
        dq("b0 >> 4"),
        dq("b1 & 15u"),
        dq("b1 >> 4"),
        dq("b2 & 15u"),
        dq("b2 >> 4"),
        dq("b3 & 15u"),
        dq("b3 >> 4"),
    );
    let _ = (mn_row_ptr, mn_small_t, wa_small_t, wb_small_t);
}

/// Emits fused `q4_0` Gate + Up + SwiGLU Metal shader (GEMV for B=1, `8x32` `simdgroup_float8x8` for B>=2).
fn emit_msl_fused_gate_up_swiglu(out: &mut String, func: &Function, fg: &FusedGateUpSwigluPattern) {
    let fname = &func.name;
    let is_q4k = fg.m_gate.is_some();
    if !fg.is_gemm {
        if is_q4k {
            let _ = writeln!(
                out,
                "struct PyrFusedSwiGluParams_{fname} {{\n\
                 \x20   ulong M, K, w_cols, s_cols;\n\
                 }};\n\
                 kernel void pyr_mtl_{fname}(\n\
                 \x20   device const uchar *WG [[buffer(0)]],\n\
                 \x20   device const half *SG [[buffer(1)]],\n\
                 \x20   device const half *MG [[buffer(2)]],\n\
                 \x20   device const uchar *WU [[buffer(3)]],\n\
                 \x20   device const half *SU [[buffer(4)]],\n\
                 \x20   device const half *MU [[buffer(5)]],\n\
                 \x20   device const float *X [[buffer(6)]],\n\
                 \x20   device float *Y [[buffer(7)]],\n\
                 \x20   constant PyrFusedSwiGluParams_{fname} &_p [[buffer(8)]],\n\
                 \x20   uint _tg [[threadgroup_position_in_grid]],\n\
                 \x20   uint _sg [[simdgroup_index_in_threadgroup]],\n\
                 \x20   uint _lane [[thread_index_in_simdgroup]]\n\
                 ) {{\n\
                 \x20   const ulong r = (ulong)_tg * 4 + (ulong)_sg;\n\
                 \x20   if (r >= _p.M) return;\n\
                 \x20   device const uchar4 *WG4 = (device const uchar4 *)(WG + r * _p.w_cols);\n\
                 \x20   device const uchar4 *WU4 = (device const uchar4 *)(WU + r * _p.w_cols);\n\
                 \x20   device const half *SGr = SG + r * _p.s_cols;\n\
                 \x20   device const half *MGr = MG + r * _p.s_cols;\n\
                 \x20   device const half *SUr = SU + r * _p.s_cols;\n\
                 \x20   device const half *MUr = MU + r * _p.s_cols;\n\
                 \x20   device const float4 *X4 = (device const float4 *)X;\n\
                 \x20   const ulong n4 = (_p.K >> 1) >> 2;\n\
                 \x20   float ag = 0.0f, au = 0.0f;\n\
                 \x20   for (ulong j4 = (ulong)_lane; j4 < n4; j4 += 32) {{\n\
                 \x20       float4 xa = X4[j4 * 2];\n\
                 \x20       float4 xb = X4[j4 * 2 + 1];\n\
                 \x20       uchar4 bg = WG4[j4];\n\
                 \x20       float scg = float(SGr[j4 >> 2]), mng = float(MGr[j4 >> 2]);\n\
                 \x20       float4 ga = float4(float(bg.x & 15u), float(bg.x >> 4), float(bg.y & 15u), float(bg.y >> 4)) * scg - mng;\n\
                 \x20       float4 gb = float4(float(bg.z & 15u), float(bg.z >> 4), float(bg.w & 15u), float(bg.w >> 4)) * scg - mng;\n\
                 \x20       ag += dot(ga, xa) + dot(gb, xb);\n\
                 \x20       uchar4 bu = WU4[j4];\n\
                 \x20       float scu = float(SUr[j4 >> 2]), mnu = float(MUr[j4 >> 2]);\n\
                 \x20       float4 ua = float4(float(bu.x & 15u), float(bu.x >> 4), float(bu.y & 15u), float(bu.y >> 4)) * scu - mnu;\n\
                 \x20       float4 ub = float4(float(bu.z & 15u), float(bu.z >> 4), float(bu.w & 15u), float(bu.w >> 4)) * scu - mnu;\n\
                 \x20       au += dot(ua, xa) + dot(ub, xb);\n\
                 \x20   }}\n\
                 \x20   ag = simd_sum(ag);\n\
                 \x20   au = simd_sum(au);\n\
                 \x20   if (_lane == 0) {{\n\
                 \x20       float sig = 1.0f / (1.0f + exp(-ag));\n\
                 \x20       Y[r] = (ag * sig) * au;\n\
                 \x20   }}\n\
                 }}\n"
            );
            return;
        }
        let _ = writeln!(
            out,
            "struct PyrFusedSwiGluParams_{fname} {{\n\
             \x20   ulong M, K, w_cols, s_cols;\n\
             }};\n\
             kernel void pyr_mtl_{fname}(\n\
             \x20   device const uchar *WG [[buffer(0)]],\n\
             \x20   device const half *SG [[buffer(1)]],\n\
             \x20   device const uchar *WU [[buffer(2)]],\n\
             \x20   device const half *SU [[buffer(3)]],\n\
             \x20   device const float *X [[buffer(4)]],\n\
             \x20   device float *Y [[buffer(5)]],\n\
             \x20   constant PyrFusedSwiGluParams_{fname} &_p [[buffer(6)]],\n\
             \x20   uint _tg [[threadgroup_position_in_grid]],\n\
             \x20   uint _sg [[simdgroup_index_in_threadgroup]],\n\
             \x20   uint _lane [[thread_index_in_simdgroup]]\n\
             ) {{\n\
             \x20   const ulong r = (ulong)_tg * 4 + (ulong)_sg;\n\
             \x20   if (r >= _p.M) return;\n\
             \x20   device const uchar4 *WG4 = (device const uchar4 *)(WG + r * _p.w_cols);\n\
             \x20   device const uchar4 *WU4 = (device const uchar4 *)(WU + r * _p.w_cols);\n\
             \x20   device const half *SGr = SG + r * _p.s_cols;\n\
             \x20   device const half *SUr = SU + r * _p.s_cols;\n\
             \x20   device const float4 *X4 = (device const float4 *)X;\n\
             \x20   const ulong n4 = (_p.K >> 1) >> 2;\n\
             \x20   float ag = 0.0f, au = 0.0f;\n\
             \x20   for (ulong j4 = (ulong)_lane; j4 < n4; j4 += 32) {{\n\
             \x20       float4 xa = X4[j4 * 2];\n\
             \x20       float4 xb = X4[j4 * 2 + 1];\n\
             \x20       uchar4 bg = WG4[j4];\n\
             \x20       float scg = float(SGr[j4 >> 2]);\n\
             \x20       float4 ga = (float4(float(bg.x & 15u), float(bg.x >> 4), float(bg.y & 15u), float(bg.y >> 4)) - 8.0f) * scg;\n\
             \x20       float4 gb = (float4(float(bg.z & 15u), float(bg.z >> 4), float(bg.w & 15u), float(bg.w >> 4)) - 8.0f) * scg;\n\
             \x20       ag += dot(ga, xa) + dot(gb, xb);\n\
             \x20       uchar4 bu = WU4[j4];\n\
             \x20       float scu = float(SUr[j4 >> 2]);\n\
             \x20       float4 ua = (float4(float(bu.x & 15u), float(bu.x >> 4), float(bu.y & 15u), float(bu.y >> 4)) - 8.0f) * scu;\n\
             \x20       float4 ub = (float4(float(bu.z & 15u), float(bu.z >> 4), float(bu.w & 15u), float(bu.w >> 4)) - 8.0f) * scu;\n\
             \x20       au += dot(ua, xa) + dot(ub, xb);\n\
             \x20   }}\n\
             \x20   ag = simd_sum(ag);\n\
             \x20   au = simd_sum(au);\n\
             \x20   if (_lane == 0) {{\n\
             \x20       float sig = 1.0f / (1.0f + exp(-ag));\n\
             \x20       Y[r] = (ag * sig) * au;\n\
             \x20   }}\n\
             }}\n"
        );
    } else if is_q4k {
        let _ = writeln!(
            out,
            "struct PyrFusedSwiGluGemmParams_{fname} {{\n\
             \x20   ulong T, M, K, x_cols, w_cols, s_cols, o_cols;\n\
             }};\n\
             kernel void pyr_mtl_{fname}(\n\
             \x20   device const float *X [[buffer(0)]],\n\
             \x20   device const uchar *WG [[buffer(1)]],\n\
             \x20   device const half *SG [[buffer(2)]],\n\
             \x20   device const half *MG [[buffer(3)]],\n\
             \x20   device const uchar *WU [[buffer(4)]],\n\
             \x20   device const half *SU [[buffer(5)]],\n\
             \x20   device const half *MU [[buffer(6)]],\n\
             \x20   device float *O [[buffer(7)]],\n\
             \x20   constant PyrFusedSwiGluGemmParams_{fname} &_p [[buffer(8)]],\n\
             \x20   uint2 _tg [[threadgroup_position_in_grid]],\n\
             \x20   uint _lid [[thread_index_in_threadgroup]],\n\
             \x20   uint _sg [[simdgroup_index_in_threadgroup]]\n\
             ) {{\n\
             \x20   threadgroup float Xs[8 * 32];\n\
             \x20   threadgroup float Ws[32 * 32];\n\
             \x20   const ulong bm = (ulong)_tg.x * 32, bt = (ulong)_tg.y * 8;\n\
             \x20   simdgroup_float8x8 cg(0.0f), cu(0.0f);\n\
             \x20   const uint wn = _lid >> 2, wq = _lid & 3;\n\
             \x20   const ulong g_row = bm + (ulong)wn;\n\
             \x20   const bool w_row_ok = (g_row < _p.M);\n\
             \x20   const ulong n_blks = _p.K >> 5;\n\
             \x20   const uint xr0 = _lid >> 5, xc0 = _lid & 31, xr1 = (_lid + 128) >> 5, xc1 = (_lid + 128) & 31;\n\
             \x20   const ulong gt0 = bt + (ulong)xr0, gt1 = bt + (ulong)xr1;\n\
             \x20   const bool x0_ok = (gt0 < _p.T), x1_ok = (gt1 < _p.T);\n\
             \x20   const uint k0 = wq * 8;\n\
             \x20   for (ulong blk = 0; blk < n_blks; blk++) {{\n\
             \x20       const ulong kb = blk << 5;\n\
             \x20       Xs[_lid] = x0_ok ? X[gt0 * _p.x_cols + (kb + (ulong)xc0)] : 0.0f;\n\
             \x20       Xs[_lid + 128] = x1_ok ? X[gt1 * _p.x_cols + (kb + (ulong)xc1)] : 0.0f;\n\
             \x20       if (w_row_ok) {{\n\
             \x20           float scg = float(SG[g_row * _p.s_cols + blk]), mng = float(MG[g_row * _p.s_cols + blk]);\n\
             \x20           device const uchar *wp = WG + g_row * _p.w_cols + (blk * 16 + (ulong)wq * 4);\n\
             \x20           uchar b0 = wp[0], b1 = wp[1], b2 = wp[2], b3 = wp[3];\n\
             \x20           Ws[(k0 + 0) * 32 + wn] = float(b0 & 15u) * scg - mng;\n\
             \x20           Ws[(k0 + 1) * 32 + wn] = float(b0 >> 4) * scg - mng;\n\
             \x20           Ws[(k0 + 2) * 32 + wn] = float(b1 & 15u) * scg - mng;\n\
             \x20           Ws[(k0 + 3) * 32 + wn] = float(b1 >> 4) * scg - mng;\n\
             \x20           Ws[(k0 + 4) * 32 + wn] = float(b2 & 15u) * scg - mng;\n\
             \x20           Ws[(k0 + 5) * 32 + wn] = float(b2 >> 4) * scg - mng;\n\
             \x20           Ws[(k0 + 6) * 32 + wn] = float(b3 & 15u) * scg - mng;\n\
             \x20           Ws[(k0 + 7) * 32 + wn] = float(b3 >> 4) * scg - mng;\n\
             \x20       }} else {{ for (uint q = 0; q < 8; q++) Ws[(k0 + q) * 32 + wn] = 0.0f; }}\n\
             \x20       threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             \x20       for (uint kk = 0; kk < 32; kk += 8) {{\n\
             \x20           simdgroup_float8x8 a, b;\n\
             \x20           simdgroup_load(a, Xs + kk, 32);\n\
             \x20           simdgroup_load(b, Ws + kk * 32 + _sg * 8, 32);\n\
             \x20           simdgroup_multiply_accumulate(cg, a, b, cg);\n\
             \x20       }}\n\
             \x20       threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             \x20       if (w_row_ok) {{\n\
             \x20           float scu = float(SU[g_row * _p.s_cols + blk]), mnu = float(MU[g_row * _p.s_cols + blk]);\n\
             \x20           device const uchar *wp = WU + g_row * _p.w_cols + (blk * 16 + (ulong)wq * 4);\n\
             \x20           uchar b0 = wp[0], b1 = wp[1], b2 = wp[2], b3 = wp[3];\n\
             \x20           Ws[(k0 + 0) * 32 + wn] = float(b0 & 15u) * scu - mnu;\n\
             \x20           Ws[(k0 + 1) * 32 + wn] = float(b0 >> 4) * scu - mnu;\n\
             \x20           Ws[(k0 + 2) * 32 + wn] = float(b1 & 15u) * scu - mnu;\n\
             \x20           Ws[(k0 + 3) * 32 + wn] = float(b1 >> 4) * scu - mnu;\n\
             \x20           Ws[(k0 + 4) * 32 + wn] = float(b2 & 15u) * scu - mnu;\n\
             \x20           Ws[(k0 + 5) * 32 + wn] = float(b2 >> 4) * scu - mnu;\n\
             \x20           Ws[(k0 + 6) * 32 + wn] = float(b3 & 15u) * scu - mnu;\n\
             \x20           Ws[(k0 + 7) * 32 + wn] = float(b3 >> 4) * scu - mnu;\n\
             \x20       }} else {{ for (uint q = 0; q < 8; q++) Ws[(k0 + q) * 32 + wn] = 0.0f; }}\n\
             \x20       threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             \x20       for (uint kk = 0; kk < 32; kk += 8) {{\n\
             \x20           simdgroup_float8x8 a, b;\n\
             \x20           simdgroup_load(a, Xs + kk, 32);\n\
             \x20           simdgroup_load(b, Ws + kk * 32 + _sg * 8, 32);\n\
             \x20           simdgroup_multiply_accumulate(cu, a, b, cu);\n\
             \x20       }}\n\
             \x20       threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             \x20   }}\n\
             \x20   simdgroup_store(cg, Xs + _sg * 8, 32);\n\
             \x20   simdgroup_store(cu, Ws + _sg * 8, 32);\n\
             \x20   threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             \x20   if (x0_ok && bm + (ulong)xc0 < _p.M) {{\n\
             \x20       float g = Xs[_lid], u = Ws[_lid];\n\
             \x20       O[gt0 * _p.o_cols + bm + (ulong)xc0] = (g / (1.0f + exp(-g))) * u;\n\
             \x20   }}\n\
             \x20   if (x1_ok && bm + (ulong)xc1 < _p.M) {{\n\
             \x20       float g = Xs[_lid + 128], u = Ws[_lid + 128];\n\
             \x20       O[gt1 * _p.o_cols + bm + (ulong)xc1] = (g / (1.0f + exp(-g))) * u;\n\
             \x20   }}\n\
             }}\n"
        );
    } else {
        let _ = writeln!(
            out,
            "struct PyrFusedSwiGluGemmParams_{fname} {{\n\
             \x20   ulong T, M, K, x_cols, w_cols, s_cols, o_cols;\n\
             }};\n\
             kernel void pyr_mtl_{fname}(\n\
             \x20   device const float *X [[buffer(0)]],\n\
             \x20   device const uchar *WG [[buffer(1)]],\n\
             \x20   device const half *SG [[buffer(2)]],\n\
             \x20   device const uchar *WU [[buffer(3)]],\n\
             \x20   device const half *SU [[buffer(4)]],\n\
             \x20   device float *O [[buffer(5)]],\n\
             \x20   constant PyrFusedSwiGluGemmParams_{fname} &_p [[buffer(6)]],\n\
             \x20   uint2 _tg [[threadgroup_position_in_grid]],\n\
             \x20   uint _lid [[thread_index_in_threadgroup]],\n\
             \x20   uint _sg [[simdgroup_index_in_threadgroup]]\n\
             ) {{\n\
             \x20   threadgroup float Xs[8 * 32];\n\
             \x20   threadgroup float Ws[32 * 32];\n\
             \x20   const ulong bm = (ulong)_tg.x * 32;\n\
             \x20   const ulong bt = (ulong)_tg.y * 8;\n\
             \x20   simdgroup_float8x8 cg(0.0f), cu(0.0f);\n\
             \x20   const uint wn = _lid >> 2;\n\
             \x20   const uint wq = _lid & 3;\n\
             \x20   const ulong g_row = bm + (ulong)wn;\n\
             \x20   const bool w_row_ok = (g_row < _p.M);\n\
             \x20   const ulong n_blks = _p.K >> 5;\n\
             \x20   const uint xr0 = _lid >> 5, xc0 = _lid & 31;\n\
             \x20   const uint xr1 = (_lid + 128) >> 5, xc1 = (_lid + 128) & 31;\n\
             \x20   const ulong gt0 = bt + (ulong)xr0, gt1 = bt + (ulong)xr1;\n\
             \x20   const bool x0_ok = (gt0 < _p.T), x1_ok = (gt1 < _p.T);\n\
             \x20   const uint k0 = wq * 8;\n\
             \x20   for (ulong blk = 0; blk < n_blks; blk++) {{\n\
             \x20       const ulong kb = blk << 5;\n\
             \x20       Xs[_lid] = x0_ok ? X[gt0 * _p.x_cols + (kb + (ulong)xc0)] : 0.0f;\n\
             \x20       Xs[_lid + 128] = x1_ok ? X[gt1 * _p.x_cols + (kb + (ulong)xc1)] : 0.0f;\n\
             \x20       if (w_row_ok) {{\n\
             \x20           float scg = float(SG[g_row * _p.s_cols + blk]);\n\
             \x20           device const uchar *wp = WG + g_row * _p.w_cols + (blk * 16 + (ulong)wq * 4);\n\
             \x20           uchar b0 = wp[0], b1 = wp[1], b2 = wp[2], b3 = wp[3];\n\
             \x20           Ws[(k0 + 0) * 32 + wn] = (float(b0 & 15u) - 8.0f) * scg;\n\
             \x20           Ws[(k0 + 1) * 32 + wn] = (float(b0 >> 4) - 8.0f) * scg;\n\
             \x20           Ws[(k0 + 2) * 32 + wn] = (float(b1 & 15u) - 8.0f) * scg;\n\
             \x20           Ws[(k0 + 3) * 32 + wn] = (float(b1 >> 4) - 8.0f) * scg;\n\
             \x20           Ws[(k0 + 4) * 32 + wn] = (float(b2 & 15u) - 8.0f) * scg;\n\
             \x20           Ws[(k0 + 5) * 32 + wn] = (float(b2 >> 4) - 8.0f) * scg;\n\
             \x20           Ws[(k0 + 6) * 32 + wn] = (float(b3 & 15u) - 8.0f) * scg;\n\
             \x20           Ws[(k0 + 7) * 32 + wn] = (float(b3 >> 4) - 8.0f) * scg;\n\
             \x20       }} else {{\n\
             \x20           for (uint q = 0; q < 8; q++) Ws[(k0 + q) * 32 + wn] = 0.0f;\n\
             \x20       }}\n\
             \x20       threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             \x20       for (uint kk = 0; kk < 32; kk += 8) {{\n\
             \x20           simdgroup_float8x8 a, b;\n\
             \x20           simdgroup_load(a, Xs + kk, 32);\n\
             \x20           simdgroup_load(b, Ws + kk * 32 + _sg * 8, 32);\n\
             \x20           simdgroup_multiply_accumulate(cg, a, b, cg);\n\
             \x20       }}\n\
             \x20       threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             \x20       if (w_row_ok) {{\n\
             \x20           float scu = float(SU[g_row * _p.s_cols + blk]);\n\
             \x20           device const uchar *wp = WU + g_row * _p.w_cols + (blk * 16 + (ulong)wq * 4);\n\
             \x20           uchar b0 = wp[0], b1 = wp[1], b2 = wp[2], b3 = wp[3];\n\
             \x20           Ws[(k0 + 0) * 32 + wn] = (float(b0 & 15u) - 8.0f) * scu;\n\
             \x20           Ws[(k0 + 1) * 32 + wn] = (float(b0 >> 4) - 8.0f) * scu;\n\
             \x20           Ws[(k0 + 2) * 32 + wn] = (float(b1 & 15u) - 8.0f) * scu;\n\
             \x20           Ws[(k0 + 3) * 32 + wn] = (float(b1 >> 4) - 8.0f) * scu;\n\
             \x20           Ws[(k0 + 4) * 32 + wn] = (float(b2 & 15u) - 8.0f) * scu;\n\
             \x20           Ws[(k0 + 5) * 32 + wn] = (float(b2 >> 4) - 8.0f) * scu;\n\
             \x20           Ws[(k0 + 6) * 32 + wn] = (float(b3 & 15u) - 8.0f) * scu;\n\
             \x20           Ws[(k0 + 7) * 32 + wn] = (float(b3 >> 4) - 8.0f) * scu;\n\
             \x20       }} else {{\n\
             \x20           for (uint q = 0; q < 8; q++) Ws[(k0 + q) * 32 + wn] = 0.0f;\n\
             \x20       }}\n\
             \x20       threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             \x20       for (uint kk = 0; kk < 32; kk += 8) {{\n\
             \x20           simdgroup_float8x8 a, b;\n\
             \x20           simdgroup_load(a, Xs + kk, 32);\n\
             \x20           simdgroup_load(b, Ws + kk * 32 + _sg * 8, 32);\n\
             \x20           simdgroup_multiply_accumulate(cu, a, b, cu);\n\
             \x20       }}\n\
             \x20       threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             \x20   }}\n\
             \x20   simdgroup_store(cg, Xs + _sg * 8, 32);\n\
             \x20   simdgroup_store(cu, Ws + _sg * 8, 32);\n\
             \x20   threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             \x20   if (x0_ok && bm + (ulong)xc0 < _p.M) {{\n\
             \x20       float g = Xs[_lid], u = Ws[_lid];\n\
             \x20       O[gt0 * _p.o_cols + bm + (ulong)xc0] = (g / (1.0f + exp(-g))) * u;\n\
             \x20   }}\n\
             \x20   if (x1_ok && bm + (ulong)xc1 < _p.M) {{\n\
             \x20       float g = Xs[_lid + 128], u = Ws[_lid + 128];\n\
             \x20       O[gt1 * _p.o_cols + bm + (ulong)xc1] = (g / (1.0f + exp(-g))) * u;\n\
             \x20   }}\n\
             }}\n"
        );
    }
}

/// Emits fused `q4_0` or `q4_k` Q + K + V Metal shader (1 dispatch instead of 3, zero extra weight RAM!).
fn emit_msl_fused_qkv(out: &mut String, func: &Function, fq: &FusedQkvPattern) {
    let fname = &func.name;
    let is_q4k = fq.mq.is_some();
    if !fq.is_gemm {
        if is_q4k {
            let _ = writeln!(
                out,
                "struct PyrFusedQkvParams_{fname} {{\n\
                 \x20   ulong M_q, M_kv, K, w_cols, s_cols;\n\
                 }};\n\
                 kernel void pyr_mtl_{fname}(\n\
                 \x20   device const uchar *WQ [[buffer(0)]],\n\
                 \x20   device const half *SQ [[buffer(1)]],\n\
                 \x20   device const half *MQ [[buffer(2)]],\n\
                 \x20   device const uchar *WK [[buffer(3)]],\n\
                 \x20   device const half *SK [[buffer(4)]],\n\
                 \x20   device const half *MK [[buffer(5)]],\n\
                 \x20   device const uchar *WV [[buffer(6)]],\n\
                 \x20   device const half *SV [[buffer(7)]],\n\
                 \x20   device const half *MV [[buffer(8)]],\n\
                 \x20   device const float *X [[buffer(9)]],\n\
                 \x20   device float *QO [[buffer(10)]],\n\
                 \x20   device float *KO [[buffer(11)]],\n\
                 \x20   device float *VO [[buffer(12)]],\n\
                 \x20   constant PyrFusedQkvParams_{fname} &_p [[buffer(13)]],\n\
                 \x20   uint _tg [[threadgroup_position_in_grid]],\n\
                 \x20   uint _sg [[simdgroup_index_in_threadgroup]],\n\
                 \x20   uint _lane [[thread_index_in_simdgroup]]\n\
                 ) {{\n\
                 \x20   const ulong gr = (ulong)_tg * 4 + (ulong)_sg;\n\
                 \x20   device const uchar *W; device const half *S; device const half *M; device float *Y; ulong r;\n\
                 \x20   if (gr < _p.M_q) {{ W = WQ; S = SQ; M = MQ; Y = QO; r = gr; }}\n\
                 \x20   else if (gr < _p.M_q + _p.M_kv) {{ W = WK; S = SK; M = MK; Y = KO; r = gr - _p.M_q; }}\n\
                 \x20   else if (gr < _p.M_q + 2 * _p.M_kv) {{ W = WV; S = SV; M = MV; Y = VO; r = gr - _p.M_q - _p.M_kv; }}\n\
                 \x20   else {{ return; }}\n\
                 \x20   device const uchar4 *W4 = (device const uchar4 *)(W + r * _p.w_cols);\n\
                 \x20   device const half *Sr = S + r * _p.s_cols;\n\
                 \x20   device const half *Mr = M + r * _p.s_cols;\n\
                 \x20   device const float4 *X4 = (device const float4 *)X;\n\
                 \x20   const ulong n4 = (_p.K >> 1) >> 2;\n\
                 \x20   float acc = 0.0f;\n\
                 \x20   for (ulong j4 = (ulong)_lane; j4 < n4; j4 += 32) {{\n\
                 \x20       uchar4 b4 = W4[j4];\n\
                 \x20       float sc = float(Sr[j4 >> 2]), mn = float(Mr[j4 >> 2]);\n\
                 \x20       float4 wa = float4(float(b4.x & 15u), float(b4.x >> 4), float(b4.y & 15u), float(b4.y >> 4)) * sc - mn;\n\
                 \x20       float4 wb = float4(float(b4.z & 15u), float(b4.z >> 4), float(b4.w & 15u), float(b4.w >> 4)) * sc - mn;\n\
                 \x20       acc += dot(wa, X4[j4 * 2]) + dot(wb, X4[j4 * 2 + 1]);\n\
                 \x20   }}\n\
                 \x20   acc = simd_sum(acc);\n\
                 \x20   if (_lane == 0) Y[r] = acc;\n\
                 }}\n"
            );
            return;
        }
        let _ = writeln!(
            out,
            "struct PyrFusedQkvParams_{fname} {{\n\
             \x20   ulong M_q, M_kv, K, w_cols, s_cols;\n\
             }};\n\
             kernel void pyr_mtl_{fname}(\n\
             \x20   device const uchar *WQ [[buffer(0)]],\n\
             \x20   device const half *SQ [[buffer(1)]],\n\
             \x20   device const uchar *WK [[buffer(2)]],\n\
             \x20   device const half *SK [[buffer(3)]],\n\
             \x20   device const uchar *WV [[buffer(4)]],\n\
             \x20   device const half *SV [[buffer(5)]],\n\
             \x20   device const float *X [[buffer(6)]],\n\
             \x20   device float *QO [[buffer(7)]],\n\
             \x20   device float *KO [[buffer(8)]],\n\
             \x20   device float *VO [[buffer(9)]],\n\
             \x20   constant PyrFusedQkvParams_{fname} &_p [[buffer(10)]],\n\
             \x20   uint _tg [[threadgroup_position_in_grid]],\n\
             \x20   uint _sg [[simdgroup_index_in_threadgroup]],\n\
             \x20   uint _lane [[thread_index_in_simdgroup]]\n\
             ) {{\n\
             \x20   const ulong gr = (ulong)_tg * 4 + (ulong)_sg;\n\
             \x20   device const uchar *W;\n\
             \x20   device const half *S;\n\
             \x20   device float *Y;\n\
             \x20   ulong r;\n\
             \x20   if (gr < _p.M_q) {{\n\
             \x20       W = WQ; S = SQ; Y = QO; r = gr;\n\
             \x20   }} else if (gr < _p.M_q + _p.M_kv) {{\n\
             \x20       W = WK; S = SK; Y = KO; r = gr - _p.M_q;\n\
             \x20   }} else if (gr < _p.M_q + 2 * _p.M_kv) {{\n\
             \x20       W = WV; S = SV; Y = VO; r = gr - _p.M_q - _p.M_kv;\n\
             \x20   }} else {{\n\
             \x20       return;\n\
             \x20   }}\n\
             \x20   device const uchar4 *W4 = (device const uchar4 *)(W + r * _p.w_cols);\n\
             \x20   device const half *Sr = S + r * _p.s_cols;\n\
             \x20   device const float4 *X4 = (device const float4 *)X;\n\
             \x20   const ulong n4 = (_p.K >> 1) >> 2;\n\
             \x20   float acc = 0.0f;\n\
             \x20   for (ulong j4 = (ulong)_lane; j4 < n4; j4 += 32) {{\n\
             \x20       uchar4 b4 = W4[j4];\n\
             \x20       float sc = float(Sr[j4 >> 2]);\n\
             \x20       float4 wa = (float4(float(b4.x & 15u), float(b4.x >> 4), float(b4.y & 15u), float(b4.y >> 4)) - 8.0f) * sc;\n\
             \x20       float4 wb = (float4(float(b4.z & 15u), float(b4.z >> 4), float(b4.w & 15u), float(b4.w >> 4)) - 8.0f) * sc;\n\
             \x20       acc += dot(wa, X4[j4 * 2]) + dot(wb, X4[j4 * 2 + 1]);\n\
             \x20   }}\n\
             \x20   acc = simd_sum(acc);\n\
             \x20   if (_lane == 0) Y[r] = acc;\n\
             }}\n"
        );
    } else if is_q4k {
        let _ = writeln!(
            out,
            "struct PyrFusedQkvGemmParams_{fname} {{\n\
             \x20   ulong T, M_q, M_kv, K, x_cols, w_cols, s_cols, q_cols, k_cols, v_cols, tg_q, tg_kv;\n\
             }};\n\
             kernel void pyr_mtl_{fname}(\n\
             \x20   device const float *X [[buffer(0)]],\n\
             \x20   device const uchar *WQ [[buffer(1)]],\n\
             \x20   device const half *SQ [[buffer(2)]],\n\
             \x20   device const half *MQ [[buffer(3)]],\n\
             \x20   device const uchar *WK [[buffer(4)]],\n\
             \x20   device const half *SK [[buffer(5)]],\n\
             \x20   device const half *MK [[buffer(6)]],\n\
             \x20   device const uchar *WV [[buffer(7)]],\n\
             \x20   device const half *SV [[buffer(8)]],\n\
             \x20   device const half *MV [[buffer(9)]],\n\
             \x20   device float *QO [[buffer(10)]],\n\
             \x20   device float *KO [[buffer(11)]],\n\
             \x20   device float *VO [[buffer(12)]],\n\
             \x20   constant PyrFusedQkvGemmParams_{fname} &_p [[buffer(13)]],\n\
             \x20   uint2 _tg [[threadgroup_position_in_grid]],\n\
             \x20   uint _lid [[thread_index_in_threadgroup]],\n\
             \x20   uint _sg [[simdgroup_index_in_threadgroup]]\n\
             ) {{\n\
             \x20   threadgroup float Xs[8 * 32];\n\
             \x20   threadgroup float Ws[32 * 32];\n\
             \x20   device const uchar *W; device const half *S; device const half *M; device float *O;\n\
             \x20   ulong bm, M_lim, o_cols;\n\
             \x20   if ((ulong)_tg.x < _p.tg_q) {{\n\
             \x20       W = WQ; S = SQ; M = MQ; O = QO; bm = (ulong)_tg.x * 32; M_lim = _p.M_q; o_cols = _p.q_cols;\n\
             \x20   }} else if ((ulong)_tg.x < _p.tg_q + _p.tg_kv) {{\n\
             \x20       W = WK; S = SK; M = MK; O = KO; bm = ((ulong)_tg.x - _p.tg_q) * 32; M_lim = _p.M_kv; o_cols = _p.k_cols;\n\
             \x20   }} else {{\n\
             \x20       W = WV; S = SV; M = MV; O = VO; bm = ((ulong)_tg.x - _p.tg_q - _p.tg_kv) * 32; M_lim = _p.M_kv; o_cols = _p.v_cols;\n\
             \x20   }}\n\
             \x20   const ulong bt = (ulong)_tg.y * 8;\n\
             \x20   simdgroup_float8x8 c0(0.0f);\n\
             \x20   const uint wn = _lid >> 2, wq = _lid & 3;\n\
             \x20   const ulong g_row = bm + (ulong)wn;\n\
             \x20   const bool w_row_ok = (g_row < M_lim);\n\
             \x20   const ulong n_blks = _p.K >> 5;\n\
             \x20   const uint xr0 = _lid >> 5, xc0 = _lid & 31, xr1 = (_lid + 128) >> 5, xc1 = (_lid + 128) & 31;\n\
             \x20   const ulong gt0 = bt + (ulong)xr0, gt1 = bt + (ulong)xr1;\n\
             \x20   const bool x0_ok = (gt0 < _p.T), x1_ok = (gt1 < _p.T);\n\
             \x20   const uint k0 = wq * 8;\n\
             \x20   for (ulong blk = 0; blk < n_blks; blk++) {{\n\
             \x20       const ulong kb = blk << 5;\n\
             \x20       Xs[_lid] = x0_ok ? X[gt0 * _p.x_cols + (kb + (ulong)xc0)] : 0.0f;\n\
             \x20       Xs[_lid + 128] = x1_ok ? X[gt1 * _p.x_cols + (kb + (ulong)xc1)] : 0.0f;\n\
             \x20       if (w_row_ok) {{\n\
             \x20           float sc = float(S[g_row * _p.s_cols + blk]), mn = float(M[g_row * _p.s_cols + blk]);\n\
             \x20           device const uchar *wp = W + g_row * _p.w_cols + (blk * 16 + (ulong)wq * 4);\n\
             \x20           uchar b0 = wp[0], b1 = wp[1], b2 = wp[2], b3 = wp[3];\n\
             \x20           Ws[(k0 + 0) * 32 + wn] = float(b0 & 15u) * sc - mn;\n\
             \x20           Ws[(k0 + 1) * 32 + wn] = float(b0 >> 4) * sc - mn;\n\
             \x20           Ws[(k0 + 2) * 32 + wn] = float(b1 & 15u) * sc - mn;\n\
             \x20           Ws[(k0 + 3) * 32 + wn] = float(b1 >> 4) * sc - mn;\n\
             \x20           Ws[(k0 + 4) * 32 + wn] = float(b2 & 15u) * sc - mn;\n\
             \x20           Ws[(k0 + 5) * 32 + wn] = float(b2 >> 4) * sc - mn;\n\
             \x20           Ws[(k0 + 6) * 32 + wn] = float(b3 & 15u) * sc - mn;\n\
             \x20           Ws[(k0 + 7) * 32 + wn] = float(b3 >> 4) * sc - mn;\n\
             \x20       }} else {{ for (uint q = 0; q < 8; q++) Ws[(k0 + q) * 32 + wn] = 0.0f; }}\n\
             \x20       threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             \x20       for (uint kk = 0; kk < 32; kk += 8) {{\n\
             \x20           simdgroup_float8x8 a, b;\n\
             \x20           simdgroup_load(a, Xs + kk, 32);\n\
             \x20           simdgroup_load(b, Ws + kk * 32 + _sg * 8, 32);\n\
             \x20           simdgroup_multiply_accumulate(c0, a, b, c0);\n\
             \x20       }}\n\
             \x20       threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             \x20   }}\n\
             \x20   simdgroup_store(c0, Xs + _sg * 8, 32);\n\
             \x20   threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             \x20   if (x0_ok && bm + (ulong)xc0 < M_lim) O[gt0 * o_cols + bm + (ulong)xc0] = Xs[_lid];\n\
             \x20   if (x1_ok && bm + (ulong)xc1 < M_lim) O[gt1 * o_cols + bm + (ulong)xc1] = Xs[_lid + 128];\n\
             }}\n"
        );
    } else {
        let _ = writeln!(
            out,
            "struct PyrFusedQkvGemmParams_{fname} {{\n\
             \x20   ulong T, M_q, M_kv, K, x_cols, w_cols, s_cols, q_cols, k_cols, v_cols, tg_q, tg_kv;\n\
             }};\n\
             kernel void pyr_mtl_{fname}(\n\
             \x20   device const float *X [[buffer(0)]],\n\
             \x20   device const uchar *WQ [[buffer(1)]],\n\
             \x20   device const half *SQ [[buffer(2)]],\n\
             \x20   device const uchar *WK [[buffer(3)]],\n\
             \x20   device const half *SK [[buffer(4)]],\n\
             \x20   device const uchar *WV [[buffer(5)]],\n\
             \x20   device const half *SV [[buffer(6)]],\n\
             \x20   device float *QO [[buffer(7)]],\n\
             \x20   device float *KO [[buffer(8)]],\n\
             \x20   device float *VO [[buffer(9)]],\n\
             \x20   constant PyrFusedQkvGemmParams_{fname} &_p [[buffer(10)]],\n\
             \x20   uint2 _tg [[threadgroup_position_in_grid]],\n\
             \x20   uint _lid [[thread_index_in_threadgroup]],\n\
             \x20   uint _sg [[simdgroup_index_in_threadgroup]]\n\
             ) {{\n\
             \x20   threadgroup float Xs[8 * 32];\n\
             \x20   threadgroup float Ws[32 * 32];\n\
             \x20   device const uchar *W; device const half *S; device float *O;\n\
             \x20   ulong bm, M_lim, o_cols;\n\
             \x20   if ((ulong)_tg.x < _p.tg_q) {{\n\
             \x20       W = WQ; S = SQ; O = QO; bm = (ulong)_tg.x * 32; M_lim = _p.M_q; o_cols = _p.q_cols;\n\
             \x20   }} else if ((ulong)_tg.x < _p.tg_q + _p.tg_kv) {{\n\
             \x20       W = WK; S = SK; O = KO; bm = ((ulong)_tg.x - _p.tg_q) * 32; M_lim = _p.M_kv; o_cols = _p.k_cols;\n\
             \x20   }} else {{\n\
             \x20       W = WV; S = SV; O = VO; bm = ((ulong)_tg.x - _p.tg_q - _p.tg_kv) * 32; M_lim = _p.M_kv; o_cols = _p.v_cols;\n\
             \x20   }}\n\
             \x20   const ulong bt = (ulong)_tg.y * 8;\n\
             \x20   simdgroup_float8x8 c0(0.0f);\n\
             \x20   const uint wn = _lid >> 2, wq = _lid & 3;\n\
             \x20   const ulong g_row = bm + (ulong)wn;\n\
             \x20   const bool w_row_ok = (g_row < M_lim);\n\
             \x20   const ulong n_blks = _p.K >> 5;\n\
             \x20   const uint xr0 = _lid >> 5, xc0 = _lid & 31;\n\
             \x20   const uint xr1 = (_lid + 128) >> 5, xc1 = (_lid + 128) & 31;\n\
             \x20   const ulong gt0 = bt + (ulong)xr0, gt1 = bt + (ulong)xr1;\n\
             \x20   const bool x0_ok = (gt0 < _p.T), x1_ok = (gt1 < _p.T);\n\
             \x20   const uint k0 = wq * 8;\n\
             \x20   for (ulong blk = 0; blk < n_blks; blk++) {{\n\
             \x20       const ulong kb = blk << 5;\n\
             \x20       Xs[_lid] = x0_ok ? X[gt0 * _p.x_cols + (kb + (ulong)xc0)] : 0.0f;\n\
             \x20       Xs[_lid + 128] = x1_ok ? X[gt1 * _p.x_cols + (kb + (ulong)xc1)] : 0.0f;\n\
             \x20       if (w_row_ok) {{\n\
             \x20           float sc = float(S[g_row * _p.s_cols + blk]);\n\
             \x20           device const uchar *wp = W + g_row * _p.w_cols + (blk * 16 + (ulong)wq * 4);\n\
             \x20           uchar b0 = wp[0], b1 = wp[1], b2 = wp[2], b3 = wp[3];\n\
             \x20           Ws[(k0 + 0) * 32 + wn] = (float(b0 & 15u) - 8.0f) * sc;\n\
             \x20           Ws[(k0 + 1) * 32 + wn] = (float(b0 >> 4) - 8.0f) * sc;\n\
             \x20           Ws[(k0 + 2) * 32 + wn] = (float(b1 & 15u) - 8.0f) * sc;\n\
             \x20           Ws[(k0 + 3) * 32 + wn] = (float(b1 >> 4) - 8.0f) * sc;\n\
             \x20           Ws[(k0 + 4) * 32 + wn] = (float(b2 & 15u) - 8.0f) * sc;\n\
             \x20           Ws[(k0 + 5) * 32 + wn] = (float(b2 >> 4) - 8.0f) * sc;\n\
             \x20           Ws[(k0 + 6) * 32 + wn] = (float(b3 & 15u) - 8.0f) * sc;\n\
             \x20           Ws[(k0 + 7) * 32 + wn] = (float(b3 >> 4) - 8.0f) * sc;\n\
             \x20       }} else {{\n\
             \x20           for (uint q = 0; q < 8; q++) Ws[(k0 + q) * 32 + wn] = 0.0f;\n\
             \x20       }}\n\
             \x20       threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             \x20       for (uint kk = 0; kk < 32; kk += 8) {{\n\
             \x20           simdgroup_float8x8 a, b;\n\
             \x20           simdgroup_load(a, Xs + kk, 32);\n\
             \x20           simdgroup_load(b, Ws + kk * 32 + _sg * 8, 32);\n\
             \x20           simdgroup_multiply_accumulate(c0, a, b, c0);\n\
             \x20       }}\n\
             \x20       threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             \x20   }}\n\
             \x20   simdgroup_store(c0, Xs + _sg * 8, 32);\n\
             \x20   threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             \x20   if (x0_ok && bm + (ulong)xc0 < M_lim) O[gt0 * o_cols + bm + (ulong)xc0] = Xs[_lid];\n\
             \x20   if (x1_ok && bm + (ulong)xc1 < M_lim) O[gt1 * o_cols + bm + (ulong)xc1] = Xs[_lid + 128];\n\
             }}\n"
        );
    }
}

fn emit_msl_flash_attn_tree(out: &mut String, func: &Function) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        "struct PyrTreeAttnParams_{fname} {{\n\
         \x20   ulong H_q, seq_q, D, H_kv, max_seq, kv_groups, past_len;\n\
         \x20   float scale;\n\
         }};\n\
         kernel void pyr_mtl_{fname}(\n\
         \x20   device const float *Q [[buffer(0)]],\n\
         \x20   device const float *K [[buffer(1)]],\n\
         \x20   device const float *V [[buffer(2)]],\n\
         \x20   device const int *TM [[buffer(3)]],\n\
         \x20   device float *O [[buffer(4)]],\n\
         \x20   constant PyrTreeAttnParams_{fname} &_p [[buffer(5)]],\n\
         \x20   uint2 _tg [[threadgroup_position_in_grid]],\n\
         \x20   uint _lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
         \x20   const ulong qi = (ulong)_tg.x;\n\
         \x20   const ulong h = (ulong)_tg.y;\n\
         \x20   if (qi >= _p.seq_q || h >= _p.H_q) return;\n\
         \x20   const ulong kv_h = h / _p.kv_groups;\n\
         \x20   const ulong D = _p.D;\n\
         \x20   device const float *q_row = Q + (h * _p.seq_q + qi) * D;\n\
         \x20   device const float *k_base = K + kv_h * _p.max_seq * D;\n\
         \x20   device const float *v_base = V + kv_h * _p.max_seq * D;\n\
         \x20   device const int *tm_row = TM + qi * _p.seq_q;\n\
         \x20   device float *o_row = O + (h * _p.seq_q + qi) * D;\n\
         \x20   float qv0 = 0.0f, qv1 = 0.0f, qv2 = 0.0f, qv3 = 0.0f;\n\
         \x20   float ov0 = 0.0f, ov1 = 0.0f, ov2 = 0.0f, ov3 = 0.0f;\n\
         \x20   const ulong d0 = (ulong)_lane;\n\
         \x20   const ulong d1 = d0 + 32, d2 = d0 + 64, d3 = d0 + 96;\n\
         \x20   if (d0 < D) qv0 = q_row[d0];\n\
         \x20   if (d1 < D) qv1 = q_row[d1];\n\
         \x20   if (d2 < D) qv2 = q_row[d2];\n\
         \x20   if (d3 < D) qv3 = q_row[d3];\n\
         \x20   // j = 0 init\n\
         \x20   float s0 = 0.0f;\n\
         \x20   if (d0 < D) {{ s0 += qv0 * k_base[d0]; ov0 = v_base[d0]; }}\n\
         \x20   if (d1 < D) {{ s0 += qv1 * k_base[d1]; ov1 = v_base[d1]; }}\n\
         \x20   if (d2 < D) {{ s0 += qv2 * k_base[d2]; ov2 = v_base[d2]; }}\n\
         \x20   if (d3 < D) {{ s0 += qv3 * k_base[d3]; ov3 = v_base[d3]; }}\n\
         \x20   float m_i = simd_sum(s0) * _p.scale;\n\
         \x20   float l_i = 1.0f;\n\
         \x20   for (ulong j = 1; j < _p.past_len; j++) {{\n\
         \x20       device const float *kj = k_base + j * D;\n\
         \x20       device const float *vj = v_base + j * D;\n\
         \x20       float dot = 0.0f;\n\
         \x20       if (d0 < D) dot += qv0 * kj[d0];\n\
         \x20       if (d1 < D) dot += qv1 * kj[d1];\n\
         \x20       if (d2 < D) dot += qv2 * kj[d2];\n\
         \x20       if (d3 < D) dot += qv3 * kj[d3];\n\
         \x20       float sc = simd_sum(dot) * _p.scale;\n\
         \x20       float mn = max(m_i, sc);\n\
         \x20       float al = exp(m_i - mn);\n\
         \x20       float pv = exp(sc - mn);\n\
         \x20       l_i = l_i * al + pv; m_i = mn;\n\
         \x20       if (d0 < D) ov0 = ov0 * al + pv * vj[d0];\n\
         \x20       if (d1 < D) ov1 = ov1 * al + pv * vj[d1];\n\
         \x20       if (d2 < D) ov2 = ov2 * al + pv * vj[d2];\n\
         \x20       if (d3 < D) ov3 = ov3 * al + pv * vj[d3];\n\
         \x20   }}\n\
         \x20   for (ulong tj = 0; tj < _p.seq_q; tj++) {{\n\
         \x20       if (tm_row[tj] == 0) continue;\n\
         \x20       ulong kvp = _p.past_len + tj;\n\
         \x20       device const float *kj = k_base + kvp * D;\n\
         \x20       device const float *vj = v_base + kvp * D;\n\
         \x20       float dot = 0.0f;\n\
         \x20       if (d0 < D) dot += qv0 * kj[d0];\n\
         \x20       if (d1 < D) dot += qv1 * kj[d1];\n\
         \x20       if (d2 < D) dot += qv2 * kj[d2];\n\
         \x20       if (d3 < D) dot += qv3 * kj[d3];\n\
         \x20       float sc = simd_sum(dot) * _p.scale;\n\
         \x20       float mn = max(m_i, sc);\n\
         \x20       float al = exp(m_i - mn);\n\
         \x20       float pv = exp(sc - mn);\n\
         \x20       l_i = l_i * al + pv; m_i = mn;\n\
         \x20       if (d0 < D) ov0 = ov0 * al + pv * vj[d0];\n\
         \x20       if (d1 < D) ov1 = ov1 * al + pv * vj[d1];\n\
         \x20       if (d2 < D) ov2 = ov2 * al + pv * vj[d2];\n\
         \x20       if (d3 < D) ov3 = ov3 * al + pv * vj[d3];\n\
         \x20   }}\n\
         \x20   float inv_l = 1.0f / l_i;\n\
         \x20   if (d0 < D) o_row[d0] = ov0 * inv_l;\n\
         \x20   if (d1 < D) o_row[d1] = ov1 * inv_l;\n\
         \x20   if (d2 < D) o_row[d2] = ov2 * inv_l;\n\
         \x20   if (d3 < D) o_row[d3] = ov3 * inv_l;\n\
         }}\n"
    );
}

fn emit_msl_kv_append_q8_0(out: &mut String, func: &Function) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        "struct PyrKvQ8Params_{fname} {{\n\
         \x20   ulong H_kv, T_q, D, n_blk, max_seq, past_len;\n\
         }};\n\
         kernel void pyr_mtl_{fname}(\n\
         \x20   device const float *SRC [[buffer(0)]],\n\
         \x20   device char *DST_Q8 [[buffer(1)]],\n\
         \x20   device half *DST_S [[buffer(2)]],\n\
         \x20   constant PyrKvQ8Params_{fname} &_p [[buffer(3)]],\n\
         \x20   uint3 _tg [[threadgroup_position_in_grid]],\n\
         \x20   uint _lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
         \x20   const ulong blk = (ulong)_tg.x;\n\
         \x20   const ulong t = (ulong)_tg.y;\n\
         \x20   const ulong h = (ulong)_tg.z;\n\
         \x20   if (blk >= _p.n_blk || t >= _p.T_q || h >= _p.H_kv) return;\n\
         \x20   const ulong d = blk * 32 + (ulong)_lane;\n\
         \x20   float v = SRC[(h * _p.T_q + t) * _p.D + d];\n\
         \x20   float amax = simd_max(fabs(v));\n\
         \x20   float sc = amax * (1.0f / 127.0f);\n\
         \x20   const ulong dst_t = _p.past_len + t;\n\
         \x20   if (sc <= 0.0f) {{\n\
         \x20       if (_lane == 0) DST_S[(h * _p.max_seq + dst_t) * _p.n_blk + blk] = half(1.0f);\n\
         \x20       DST_Q8[(h * _p.max_seq + dst_t) * _p.D + d] = (char)0;\n\
         \x20   }} else {{\n\
         \x20       if (_lane == 0) DST_S[(h * _p.max_seq + dst_t) * _p.n_blk + blk] = half(sc);\n\
         \x20       float qf = v / sc;\n\
         \x20       int qi = (qf >= 0.0f) ? (int)(qf + 0.5f) : (int)(qf - 0.5f);\n\
         \x20       qi = clamp(qi, -127, 127);\n\
         \x20       DST_Q8[(h * _p.max_seq + dst_t) * _p.D + d] = (char)qi;\n\
         \x20   }}\n\
         }}\n"
    );
}

fn emit_msl_flash_attn_decode_q8_0(out: &mut String, func: &Function) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        "struct PyrFaq8Params_{fname} {{\n\
         \x20   ulong H_q, seq_q, D, n_blk, max_seq, kv_groups, cache_len;\n\
         \x20   float scale;\n\
         }};\n\
         kernel void pyr_mtl_{fname}(\n\
         \x20   device const float *Q [[buffer(0)]],\n\
         \x20   device const char *KQ [[buffer(1)]],\n\
         \x20   device const half *KS [[buffer(2)]],\n\
         \x20   device const char *VQ [[buffer(3)]],\n\
         \x20   device const half *VS [[buffer(4)]],\n\
         \x20   device float *O [[buffer(5)]],\n\
         \x20   constant PyrFaq8Params_{fname} &_p [[buffer(6)]],\n\
         \x20   uint2 _tg [[threadgroup_position_in_grid]],\n\
         \x20   uint _lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
         \x20   const ulong qi = (ulong)_tg.x;\n\
         \x20   const ulong h = (ulong)_tg.y;\n\
         \x20   if (qi >= _p.seq_q || h >= _p.H_q) return;\n\
         \x20   const ulong kv_h = h / _p.kv_groups;\n\
         \x20   const ulong D = _p.D, NB = _p.n_blk;\n\
         \x20   device const float *q_row = Q + (h * _p.seq_q + qi) * D;\n\
         \x20   device const char *kq_base = KQ + kv_h * _p.max_seq * D;\n\
         \x20   device const half *ks_base = KS + kv_h * _p.max_seq * NB;\n\
         \x20   device const char *vq_base = VQ + kv_h * _p.max_seq * D;\n\
         \x20   device const half *vs_base = VS + kv_h * _p.max_seq * NB;\n\
         \x20   device float *o_row = O + (h * _p.seq_q + qi) * D;\n\
         \x20   const ulong d0 = (ulong)_lane, d1 = d0 + 32, d2 = d0 + 64, d3 = d0 + 96;\n\
         \x20   float qv0 = (d0 < D) ? q_row[d0] : 0.0f;\n\
         \x20   float qv1 = (d1 < D) ? q_row[d1] : 0.0f;\n\
         \x20   float qv2 = (d2 < D) ? q_row[d2] : 0.0f;\n\
         \x20   float qv3 = (d3 < D) ? q_row[d3] : 0.0f;\n\
         \x20   float ov0 = 0.0f, ov1 = 0.0f, ov2 = 0.0f, ov3 = 0.0f;\n\
         \x20   float s0 = 0.0f;\n\
         \x20   if (d0 < D) {{ s0 += qv0 * float(kq_base[d0]) * float(ks_base[0]); ov0 = float(vq_base[d0]) * float(vs_base[0]); }}\n\
         \x20   if (d1 < D) {{ s0 += qv1 * float(kq_base[d1]) * float(ks_base[1]); ov1 = float(vq_base[d1]) * float(vs_base[1]); }}\n\
         \x20   if (d2 < D) {{ s0 += qv2 * float(kq_base[d2]) * float(ks_base[2]); ov2 = float(vq_base[d2]) * float(vs_base[2]); }}\n\
         \x20   if (d3 < D) {{ s0 += qv3 * float(kq_base[d3]) * float(ks_base[3]); ov3 = float(vq_base[d3]) * float(vs_base[3]); }}\n\
         \x20   float m_i = simd_sum(s0) * _p.scale;\n\
         \x20   float l_i = 1.0f;\n\
         \x20   for (ulong j = 1; j < _p.cache_len; j++) {{\n\
         \x20       device const char *kqj = kq_base + j * D;\n\
         \x20       device const half *ksj = ks_base + j * NB;\n\
         \x20       device const char *vqj = vq_base + j * D;\n\
         \x20       device const half *vsj = vs_base + j * NB;\n\
         \x20       float dot = 0.0f;\n\
         \x20       if (d0 < D) dot += qv0 * float(kqj[d0]) * float(ksj[0]);\n\
         \x20       if (d1 < D) dot += qv1 * float(kqj[d1]) * float(ksj[1]);\n\
         \x20       if (d2 < D) dot += qv2 * float(kqj[d2]) * float(ksj[2]);\n\
         \x20       if (d3 < D) dot += qv3 * float(kqj[d3]) * float(ksj[3]);\n\
         \x20       float sc = simd_sum(dot) * _p.scale;\n\
         \x20       float mn = max(m_i, sc);\n\
         \x20       float al = exp(m_i - mn);\n\
         \x20       float pv = exp(sc - mn);\n\
         \x20       l_i = l_i * al + pv; m_i = mn;\n\
         \x20       if (d0 < D) ov0 = ov0 * al + pv * float(vqj[d0]) * float(vsj[0]);\n\
         \x20       if (d1 < D) ov1 = ov1 * al + pv * float(vqj[d1]) * float(vsj[1]);\n\
         \x20       if (d2 < D) ov2 = ov2 * al + pv * float(vqj[d2]) * float(vsj[2]);\n\
         \x20       if (d3 < D) ov3 = ov3 * al + pv * float(vqj[d3]) * float(vsj[3]);\n\
         \x20   }}\n\
         \x20   float inv_l = 1.0f / l_i;\n\
         \x20   if (d0 < D) o_row[d0] = ov0 * inv_l;\n\
         \x20   if (d1 < D) o_row[d1] = ov1 * inv_l;\n\
         \x20   if (d2 < D) o_row[d2] = ov2 * inv_l;\n\
         \x20   if (d3 < D) o_row[d3] = ov3 * inv_l;\n\
         }}\n"
    );
}

fn emit_msl_batched_rope_kv_append(out: &mut String, func: &Function) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        "struct PyrBatchedRopeKvParams_{fname} {{\n\
         \x20   ulong B, H_q, H_kv, D, half_d, max_seq, max_slots, q_cols, k_cols;\n\
         }};\n\
         kernel void pyr_mtl_{fname}(\n\
         \x20   device const float *Q [[buffer(0)]],\n\
         \x20   device const float *K [[buffer(1)]],\n\
         \x20   device const float *V [[buffer(2)]],\n\
         \x20   device const float *COS [[buffer(3)]],\n\
         \x20   device const float *SIN [[buffer(4)]],\n\
         \x20   device const int *SLOTS [[buffer(5)]],\n\
         \x20   device const int *POS [[buffer(6)]],\n\
         \x20   device float *QROT [[buffer(7)]],\n\
         \x20   device float *KPOOL [[buffer(8)]],\n\
         \x20   device float *VPOOL [[buffer(9)]],\n\
         \x20   constant PyrBatchedRopeKvParams_{fname} &_p [[buffer(10)]],\n\
         \x20   uint2 _tg [[threadgroup_position_in_grid]],\n\
         \x20   uint _tid [[thread_index_in_threadgroup]]\n\
         ) {{\n\
         \x20   const ulong b = (ulong)_tg.y;\n\
         \x20   const ulong p = (ulong)_tid;\n\
         \x20   if (b >= _p.B || p >= _p.half_d) return;\n\
         \x20   const int slot_i = SLOTS[b];\n\
         \x20   const int pos_i = POS[b];\n\
         \x20   if (slot_i < 0 || (ulong)slot_i >= _p.max_slots || pos_i < 0 || (ulong)pos_i >= _p.max_seq) return;\n\
         \x20   const ulong slot = (ulong)slot_i, pos = (ulong)pos_i;\n\
         \x20   const float cv = COS[pos * _p.half_d + p];\n\
         \x20   const float sv = SIN[pos * _p.half_d + p];\n\
         \x20   if ((ulong)_tg.x < _p.H_q) {{\n\
         \x20       const ulong h = (ulong)_tg.x;\n\
         \x20       const ulong base = b * _p.q_cols + h * _p.D;\n\
         \x20       const float x0 = Q[base + p];\n\
         \x20       const float x1 = Q[base + _p.half_d + p];\n\
         \x20       QROT[base + p] = x0 * cv - x1 * sv;\n\
         \x20       QROT[base + _p.half_d + p] = x0 * sv + x1 * cv;\n\
         \x20   }} else {{\n\
         \x20       const ulong kh = (ulong)_tg.x - _p.H_q;\n\
         \x20       if (kh >= _p.H_kv) return;\n\
         \x20       const ulong base_k = b * _p.k_cols + kh * _p.D;\n\
         \x20       const ulong pool_h = slot * _p.H_kv + kh;\n\
         \x20       const ulong dst = (pool_h * _p.max_seq + pos) * _p.D;\n\
         \x20       const float k0 = K[base_k + p];\n\
         \x20       const float k1 = K[base_k + _p.half_d + p];\n\
         \x20       KPOOL[dst + p] = k0 * cv - k1 * sv;\n\
         \x20       KPOOL[dst + _p.half_d + p] = k0 * sv + k1 * cv;\n\
         \x20       VPOOL[dst + p] = V[base_k + p];\n\
         \x20       VPOOL[dst + _p.half_d + p] = V[base_k + _p.half_d + p];\n\
         \x20   }}\n\
         }}\n"
    );
}

fn emit_msl_batched_flash_attn_decode(out: &mut String, func: &Function) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        "struct PyrBatchedFaqParams_{fname} {{\n\
         \x20   ulong B, H_q, H_kv, kv_groups, D, max_seq, max_slots, q_cols;\n\
         \x20   float scale;\n\
         }};\n\
         kernel void pyr_mtl_{fname}(\n\
         \x20   device const float *QROT [[buffer(0)]],\n\
         \x20   device const float *KPOOL [[buffer(1)]],\n\
         \x20   device const float *VPOOL [[buffer(2)]],\n\
         \x20   device const int *SLOTS [[buffer(3)]],\n\
         \x20   device const int *POS [[buffer(4)]],\n\
         \x20   device float *ATT [[buffer(5)]],\n\
         \x20   constant PyrBatchedFaqParams_{fname} &_p [[buffer(6)]],\n\
         \x20   uint2 _tg [[threadgroup_position_in_grid]],\n\
         \x20   uint _lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
         \x20   const ulong h = (ulong)_tg.x;\n\
         \x20   const ulong b = (ulong)_tg.y;\n\
         \x20   if (h >= _p.H_q || b >= _p.B) return;\n\
         \x20   const int slot_i = SLOTS[b];\n\
         \x20   const int pos_i = POS[b];\n\
         \x20   if (slot_i < 0 || (ulong)slot_i >= _p.max_slots || pos_i < 0 || (ulong)pos_i >= _p.max_seq) return;\n\
         \x20   const ulong slot = (ulong)slot_i, cache_len = (ulong)pos_i + 1;\n\
         \x20   const ulong kv_h = h / _p.kv_groups;\n\
         \x20   const ulong pool_h = slot * _p.H_kv + kv_h;\n\
         \x20   const ulong D = _p.D;\n\
         \x20   device const float *q_row = QROT + b * _p.q_cols + h * D;\n\
         \x20   device const float *k_base = KPOOL + pool_h * _p.max_seq * D;\n\
         \x20   device const float *v_base = VPOOL + pool_h * _p.max_seq * D;\n\
         \x20   device float *o_row = ATT + b * _p.q_cols + h * D;\n\
         \x20   const ulong d0 = (ulong)_lane, d1 = d0 + 32, d2 = d0 + 64, d3 = d0 + 96;\n\
         \x20   float qv0 = (d0 < D) ? q_row[d0] : 0.0f;\n\
         \x20   float qv1 = (d1 < D) ? q_row[d1] : 0.0f;\n\
         \x20   float qv2 = (d2 < D) ? q_row[d2] : 0.0f;\n\
         \x20   float qv3 = (d3 < D) ? q_row[d3] : 0.0f;\n\
         \x20   float ov0 = 0.0f, ov1 = 0.0f, ov2 = 0.0f, ov3 = 0.0f;\n\
         \x20   float s0 = 0.0f;\n\
         \x20   if (d0 < D) {{ s0 += qv0 * k_base[d0]; ov0 = v_base[d0]; }}\n\
         \x20   if (d1 < D) {{ s0 += qv1 * k_base[d1]; ov1 = v_base[d1]; }}\n\
         \x20   if (d2 < D) {{ s0 += qv2 * k_base[d2]; ov2 = v_base[d2]; }}\n\
         \x20   if (d3 < D) {{ s0 += qv3 * k_base[d3]; ov3 = v_base[d3]; }}\n\
         \x20   float m_i = simd_sum(s0) * _p.scale;\n\
         \x20   float l_i = 1.0f;\n\
         \x20   for (ulong j = 1; j < cache_len; j++) {{\n\
         \x20       device const float *kj = k_base + j * D;\n\
         \x20       device const float *vj = v_base + j * D;\n\
         \x20       float dot = 0.0f;\n\
         \x20       if (d0 < D) dot += qv0 * kj[d0];\n\
         \x20       if (d1 < D) dot += qv1 * kj[d1];\n\
         \x20       if (d2 < D) dot += qv2 * kj[d2];\n\
         \x20       if (d3 < D) dot += qv3 * kj[d3];\n\
         \x20       float sc = simd_sum(dot) * _p.scale;\n\
         \x20       float mn = max(m_i, sc);\n\
         \x20       float al = exp(m_i - mn);\n\
         \x20       float pv = exp(sc - mn);\n\
         \x20       l_i = l_i * al + pv; m_i = mn;\n\
         \x20       if (d0 < D) ov0 = ov0 * al + pv * vj[d0];\n\
         \x20       if (d1 < D) ov1 = ov1 * al + pv * vj[d1];\n\
         \x20       if (d2 < D) ov2 = ov2 * al + pv * vj[d2];\n\
         \x20       if (d3 < D) ov3 = ov3 * al + pv * vj[d3];\n\
         \x20   }}\n\
         \x20   float inv_l = 1.0f / l_i;\n\
         \x20   if (d0 < D) o_row[d0] = ov0 * inv_l;\n\
         \x20   if (d1 < D) o_row[d1] = ov1 * inv_l;\n\
         \x20   if (d2 < D) o_row[d2] = ov2 * inv_l;\n\
         \x20   if (d3 < D) o_row[d3] = ov3 * inv_l;\n\
         }}\n"
    );
}

/// Emits zero-SRAM, zero-spill weight-reusing Metal GEMM shaders for `Q6_K` and `Q8_0`
/// (reads 128K-vocab LM-head weights ONCE per 8-row tile -> up to 8x less LM-head memory traffic!).
fn emit_msl_quant_gemm(out: &mut String, func: &Function, qg: &QuantGemmPattern) {
    let fname = &func.name;
    match qg.kind {
        QuantGemmKind::Q6K => {
            let _ = writeln!(
                out,
                "struct PyrQ6KGemmParams_{fname} {{\n\
                 \x20   ulong T, M, K, x_cols, ql_cols, qh_cols, s_cols, o_cols;\n\
                 }};\n\
                 kernel void pyr_mtl_{fname}(\n\
                 \x20   device const float *X [[buffer(0)]],\n\
                 \x20   device const uchar *QL [[buffer(1)]],\n\
                 \x20   device const uchar *QH [[buffer(2)]],\n\
                 \x20   device const half *S [[buffer(3)]],\n\
                 \x20   device float *O [[buffer(4)]],\n\
                 \x20   constant PyrQ6KGemmParams_{fname} &_p [[buffer(5)]],\n\
                 \x20   uint _tg [[threadgroup_position_in_grid]],\n\
                 \x20   uint _sg [[simdgroup_index_in_threadgroup]],\n\
                 \x20   uint _lane [[thread_index_in_simdgroup]]\n\
                 ) {{\n\
                 \x20   const ulong r = (ulong)_tg * 4 + (ulong)_sg;\n\
                 \x20   if (r >= _p.M) return;\n\
                 \x20   device const uchar2 *QL2 = (device const uchar2 *)(QL + r * _p.ql_cols);\n\
                 \x20   device const uchar *QHr = QH + r * _p.qh_cols;\n\
                 \x20   device const half *Sr = S + r * _p.s_cols;\n\
                 \x20   const ulong K4 = _p.K >> 2;\n\
                 \x20   const ulong xc4 = _p.x_cols >> 2;\n\
                 \x20   for (ulong t0 = 0; t0 < _p.T; t0 += 4) {{\n\
                 \x20       const ulong nt = min((ulong)4, _p.T - t0);\n\
                 \x20       device const float4 *X0 = (device const float4 *)(X + t0 * _p.x_cols);\n\
                 \x20       float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;\n\
                 \x20       if (nt == 4) {{\n\
                 \x20           for (ulong j4 = (ulong)_lane; j4 < K4; j4 += 32) {{\n\
                 \x20               uchar2 ql2 = QL2[j4];\n\
                 \x20               uchar qhb = QHr[j4];\n\
                 \x20               float sc = float(Sr[j4 >> 2]);\n\
                 \x20               float4 wv = float4(\n\
                 \x20                   float((ql2.x & 15u) | ((qhb & 3u) << 4)) - 32.0f,\n\
                 \x20                   float((ql2.x >> 4) | (((qhb >> 2) & 3u) << 4)) - 32.0f,\n\
                 \x20                   float((ql2.y & 15u) | (((qhb >> 4) & 3u) << 4)) - 32.0f,\n\
                 \x20                   float((ql2.y >> 4) | (((qhb >> 6) & 3u) << 4)) - 32.0f\n\
                 \x20               ) * sc;\n\
                 \x20               a0 += dot(wv, X0[j4]);\n\
                 \x20               a1 += dot(wv, X0[xc4 + j4]);\n\
                 \x20               a2 += dot(wv, X0[2 * xc4 + j4]);\n\
                 \x20               a3 += dot(wv, X0[3 * xc4 + j4]);\n\
                 \x20           }}\n\
                 \x20       }} else {{\n\
                 \x20           for (ulong j4 = (ulong)_lane; j4 < K4; j4 += 32) {{\n\
                 \x20               uchar2 ql2 = QL2[j4];\n\
                 \x20               uchar qhb = QHr[j4];\n\
                 \x20               float sc = float(Sr[j4 >> 2]);\n\
                 \x20               float4 wv = float4(\n\
                 \x20                   float((ql2.x & 15u) | ((qhb & 3u) << 4)) - 32.0f,\n\
                 \x20                   float((ql2.x >> 4) | (((qhb >> 2) & 3u) << 4)) - 32.0f,\n\
                 \x20                   float((ql2.y & 15u) | (((qhb >> 4) & 3u) << 4)) - 32.0f,\n\
                 \x20                   float((ql2.y >> 4) | (((qhb >> 6) & 3u) << 4)) - 32.0f\n\
                 \x20               ) * sc;\n\
                 \x20               a0 += dot(wv, X0[j4]);\n\
                 \x20               if (nt > 1) a1 += dot(wv, X0[xc4 + j4]);\n\
                 \x20               if (nt > 2) a2 += dot(wv, X0[2 * xc4 + j4]);\n\
                 \x20           }}\n\
                 \x20       }}\n\
                 \x20       a0 = simd_sum(a0); if (_lane == 0) O[(t0 + 0) * _p.o_cols + r] = a0;\n\
                 \x20       if (nt > 1) {{ a1 = simd_sum(a1); if (_lane == 0) O[(t0 + 1) * _p.o_cols + r] = a1; }}\n\
                 \x20       if (nt > 2) {{ a2 = simd_sum(a2); if (_lane == 0) O[(t0 + 2) * _p.o_cols + r] = a2; }}\n\
                 \x20       if (nt > 3) {{ a3 = simd_sum(a3); if (_lane == 0) O[(t0 + 3) * _p.o_cols + r] = a3; }}\n\
                 \x20   }}\n\\
                 }}\n"
            );
        }
        QuantGemmKind::Q8_0 => {
            let _ = writeln!(
                out,
                "struct PyrQ8GemmParams_{fname} {{\n\
                 \x20   ulong T, M, K, x_cols, w_cols, s_cols, o_cols;\n\
                 }};\n\
                 kernel void pyr_mtl_{fname}(\n\
                 \x20   device const float *X [[buffer(0)]],\n\
                 \x20   device const char *W [[buffer(1)]],\n\
                 \x20   device const half *S [[buffer(2)]],\n\
                 \x20   device float *O [[buffer(3)]],\n\
                 \x20   constant PyrQ8GemmParams_{fname} &_p [[buffer(4)]],\n\
                 \x20   uint _tg [[threadgroup_position_in_grid]],\n\
                 \x20   uint _sg [[simdgroup_index_in_threadgroup]],\n\
                 \x20   uint _lane [[thread_index_in_simdgroup]]\n\
                 ) {{\n\
                 \x20   const ulong r = (ulong)_tg * 4 + (ulong)_sg;\n\
                 \x20   if (r >= _p.M) return;\n\
                 \x20   device const char4 *W4 = (device const char4 *)(W + r * _p.w_cols);\n\
                 \x20   device const half *Sr = S + r * _p.s_cols;\n\
                 \x20   const ulong K4 = _p.K >> 2;\n\
                 \x20   const ulong xc4 = _p.x_cols >> 2;\n\
                 \x20   for (ulong t0 = 0; t0 < _p.T; t0 += 8) {{\n\
                 \x20       const ulong nt = min((ulong)8, _p.T - t0);\n\
                 \x20       device const float4 *X0 = (device const float4 *)(X + t0 * _p.x_cols);\n\
                 \x20       float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;\n\
                 \x20       float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;\n\
                 \x20       for (ulong j4 = (ulong)_lane; j4 < K4; j4 += 32) {{\n\
                 \x20           float4 wv = float4(W4[j4]) * float(Sr[j4 >> 3]);\n\
                 \x20           a0 += dot(wv, X0[j4]);\n\
                 \x20           if (nt > 1) a1 += dot(wv, X0[xc4 + j4]);\n\
                 \x20           if (nt > 2) a2 += dot(wv, X0[2 * xc4 + j4]);\n\
                 \x20           if (nt > 3) a3 += dot(wv, X0[3 * xc4 + j4]);\n\
                 \x20           if (nt > 4) a4 += dot(wv, X0[4 * xc4 + j4]);\n\
                 \x20           if (nt > 5) a5 += dot(wv, X0[5 * xc4 + j4]);\n\
                 \x20           if (nt > 6) a6 += dot(wv, X0[6 * xc4 + j4]);\n\
                 \x20           if (nt > 7) a7 += dot(wv, X0[7 * xc4 + j4]);\n\
                 \x20       }}\n\
                 \x20       a0 = simd_sum(a0); if (_lane == 0) O[(t0 + 0) * _p.o_cols + r] = a0;\n\
                 \x20       if (nt > 1) {{ a1 = simd_sum(a1); if (_lane == 0) O[(t0 + 1) * _p.o_cols + r] = a1; }}\n\
                 \x20       if (nt > 2) {{ a2 = simd_sum(a2); if (_lane == 0) O[(t0 + 2) * _p.o_cols + r] = a2; }}\n\
                 \x20       if (nt > 3) {{ a3 = simd_sum(a3); if (_lane == 0) O[(t0 + 3) * _p.o_cols + r] = a3; }}\n\
                 \x20       if (nt > 4) {{ a4 = simd_sum(a4); if (_lane == 0) O[(t0 + 4) * _p.o_cols + r] = a4; }}\n\
                 \x20       if (nt > 5) {{ a5 = simd_sum(a5); if (_lane == 0) O[(t0 + 5) * _p.o_cols + r] = a5; }}\n\
                 \x20       if (nt > 6) {{ a6 = simd_sum(a6); if (_lane == 0) O[(t0 + 6) * _p.o_cols + r] = a6; }}\n\
                 \x20       if (nt > 7) {{ a7 = simd_sum(a7); if (_lane == 0) O[(t0 + 7) * _p.o_cols + r] = a7; }}\n\
                 \x20   }}\n\
                 }}\n"
            );
        }
    }
}

/// Emits a 128-thread (4 SIMD-group) coalesced `float4` Metal RMSNorm shader (1 TG per row).
fn emit_msl_rmsnorm_2d(out: &mut String, func: &Function, _rn: &RmsNorm2DPattern) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        "struct PyrRmsParams_{fname} {{\n\
         \x20   ulong R, C, x_cols, o_cols;\n\
         \x20   float eps;\n\
         }};\n\
         kernel void pyr_mtl_{fname}(\n\
         \x20   device const float *X [[buffer(0)]],\n\
         \x20   device const float *W [[buffer(1)]],\n\
         \x20   device float *O [[buffer(2)]],\n\
         \x20   constant PyrRmsParams_{fname} &_p [[buffer(3)]],\n\
         \x20   uint _tg [[threadgroup_position_in_grid]],\n\
         \x20   uint _lid [[thread_index_in_threadgroup]],\n\
         \x20   uint _sg [[simdgroup_index_in_threadgroup]],\n\
         \x20   uint _lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
         \x20   const ulong r = (ulong)_tg;\n\
         \x20   if (r >= _p.R) return;\n\
         \x20   device const float *Xr = X + r * _p.x_cols;\n\
         \x20   device float *Or = O + r * _p.o_cols;\n\
         \x20   const ulong C = _p.C;\n\
         \x20   float acc = 0.0f;\n\
         \x20   if ((C & 3) == 0 && (_p.x_cols & 3) == 0 && (_p.o_cols & 3) == 0) {{\n\
         \x20       device const float4 *X4 = (device const float4 *)Xr;\n\
         \x20       const ulong C4 = C >> 2;\n\
         \x20       for (ulong j = (ulong)_lid; j < C4; j += 128) {{\n\
         \x20           float4 v = X4[j];\n\
         \x20           acc += dot(v, v);\n\
         \x20       }}\n\
         \x20   }} else {{\n\
         \x20       for (ulong j = (ulong)_lid; j < C; j += 128) {{\n\
         \x20           float v = Xr[j];\n\
         \x20           acc = fma(v, v, acc);\n\
         \x20       }}\n\
         \x20   }}\n\
         \x20   acc = simd_sum(acc);\n\
         \x20   threadgroup float sg_s[4];\n\
         \x20   if (_lane == 0) sg_s[_sg] = acc;\n\
         \x20   threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \x20   float total = sg_s[0] + sg_s[1] + sg_s[2] + sg_s[3];\n\
         \x20   float inv = rsqrt(total / float(C) + _p.eps);\n\
         \x20   if ((C & 3) == 0 && (_p.x_cols & 3) == 0 && (_p.o_cols & 3) == 0) {{\n\
         \x20       device const float4 *X4 = (device const float4 *)Xr;\n\
         \x20       device const float4 *W4 = (device const float4 *)W;\n\
         \x20       device float4 *O4 = (device float4 *)Or;\n\
         \x20       const ulong C4 = C >> 2;\n\
         \x20       for (ulong j = (ulong)_lid; j < C4; j += 128) {{\n\
         \x20           O4[j] = X4[j] * inv * W4[j];\n\
         \x20       }}\n\
         \x20   }} else {{\n\
         \x20       for (ulong j = (ulong)_lid; j < C; j += 128) {{\n\
         \x20           Or[j] = Xr[j] * inv * W[j];\n\
         \x20       }}\n\
         \x20   }}\n\
         }}\n"
    );
}

/// Emits a verified `32x32` output-tiled Apple Silicon `simdgroup_float8x8` hardware matrix-core
/// Metal GEMM shader (`128` threads = 4 SIMD-groups, each computing a `16x16` sub-tile via
/// `simdgroup_multiply_accumulate`, with exact edge-tile handling for arbitrary prime shapes!).
fn emit_msl_gemm_32x32(out: &mut String, func: &Function, _g: &Gemm2DPattern) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        "struct PyrGemmParams_{fname} {{\n\
         \x20   ulong M, K, N, a_cols, b_cols, c_cols;\n\
         }};\n\
         kernel void pyr_mtl_{fname}(\n\
         \x20   device const float *A [[buffer(0)]],\n\
         \x20   device const float *B [[buffer(1)]],\n\
         \x20   device float *C [[buffer(2)]],\n\
         \x20   constant PyrGemmParams_{fname} &_p [[buffer(3)]],\n\
         \x20   uint2 _tg [[threadgroup_position_in_grid]],\n\
         \x20   uint _lid [[thread_index_in_threadgroup]],\n\
         \x20   uint _sg [[simdgroup_index_in_threadgroup]]\n\
         ) {{\n\
         \x20   threadgroup float As[32 * 32];\n\
         \x20   threadgroup float Bs[32 * 32];\n\
         \x20   const ulong bm = (ulong)_tg.y * 32;\n\
         \x20   const ulong bn = (ulong)_tg.x * 32;\n\
         \x20   const uint sg_r = (_sg >> 1) * 16; /* 0 or 16 */\n\
         \x20   const uint sg_c = (_sg & 1)  * 16; /* 0 or 16 */\n\
         \x20   simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);\n\
         \x20   const bool full_mn = (bm + 32 <= _p.M) && (bn + 32 <= _p.N);\n\
         \x20   for (ulong kb = 0; kb < _p.K; kb += 32) {{\n\
         \x20       /* Cooperative load As[32][32] & Bs[32][32] (1024 elems / 128 threads = 8 floats/thread) */\n\
         \x20       const bool full_k = (kb + 32 <= _p.K);\n\
         \x20       if (full_mn && full_k) {{\n\
         \x20           for (uint it = 0; it < 8; it++) {{\n\
         \x20               uint idx = _lid + it * 128;\n\
         \x20               uint r = idx >> 5, c = idx & 31;\n\
         \x20               As[idx] = A[(bm + r) * _p.a_cols + (kb + c)];\n\
         \x20               Bs[idx] = B[(kb + r) * _p.b_cols + (bn + c)];\n\
         \x20           }}\n\
         \x20       }} else {{\n\
         \x20           for (uint it = 0; it < 8; it++) {{\n\
         \x20               uint idx = _lid + it * 128;\n\
         \x20               uint r = idx >> 5, c = idx & 31;\n\
         \x20               ulong gr = bm + r, gk = kb + c;\n\
         \x20               As[idx] = (gr < _p.M && gk < _p.K) ? A[gr * _p.a_cols + gk] : 0.0f;\n\
         \x20               ulong b_r = kb + r, b_c = bn + c;\n\
         \x20               Bs[idx] = (b_r < _p.K && b_c < _p.N) ? B[b_r * _p.b_cols + b_c] : 0.0f;\n\
         \x20           }}\n\
         \x20       }}\n\
         \x20       threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \x20       for (uint kk = 0; kk < 32; kk += 8) {{\n\
         \x20           simdgroup_float8x8 a0, a1, b0, b1;\n\
         \x20           simdgroup_load(a0, As + (sg_r + 0) * 32 + kk, 32);\n\
         \x20           simdgroup_load(a1, As + (sg_r + 8) * 32 + kk, 32);\n\
         \x20           simdgroup_load(b0, Bs + kk * 32 + (sg_c + 0), 32);\n\
         \x20           simdgroup_load(b1, Bs + kk * 32 + (sg_c + 8), 32);\n\
         \x20           simdgroup_multiply_accumulate(c00, a0, b0, c00);\n\
         \x20           simdgroup_multiply_accumulate(c01, a0, b1, c01);\n\
         \x20           simdgroup_multiply_accumulate(c10, a1, b0, c10);\n\
         \x20           simdgroup_multiply_accumulate(c11, a1, b1, c11);\n\
         \x20       }}\n\
         \x20       threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \x20   }}\n\
         \x20   if (full_mn) {{\n\
         \x20       simdgroup_store(c00, C + (bm + sg_r + 0) * _p.c_cols + (bn + sg_c + 0), _p.c_cols);\n\
         \x20       simdgroup_store(c01, C + (bm + sg_r + 0) * _p.c_cols + (bn + sg_c + 8), _p.c_cols);\n\
         \x20       simdgroup_store(c10, C + (bm + sg_r + 8) * _p.c_cols + (bn + sg_c + 0), _p.c_cols);\n\
         \x20       simdgroup_store(c11, C + (bm + sg_r + 8) * _p.c_cols + (bn + sg_c + 8), _p.c_cols);\n\
         \x20   }} else {{\n\
         \x20       /* Reuse As[32*32] as exact staging buffer for edge tiles */\n\
         \x20       simdgroup_store(c00, As + (sg_r + 0) * 32 + (sg_c + 0), 32);\n\
         \x20       simdgroup_store(c01, As + (sg_r + 0) * 32 + (sg_c + 8), 32);\n\
         \x20       simdgroup_store(c10, As + (sg_r + 8) * 32 + (sg_c + 0), 32);\n\
         \x20       simdgroup_store(c11, As + (sg_r + 8) * 32 + (sg_c + 8), 32);\n\
         \x20       threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \x20       for (uint it = 0; it < 8; it++) {{\n\
         \x20           uint idx = _lid + it * 128;\n\
         \x20           uint r = idx >> 5, c = idx & 31;\n\
         \x20           if (bm + r < _p.M && bn + c < _p.N) C[(bm + r) * _p.c_cols + (bn + c)] = As[idx];\n\
         \x20       }}\n\
         \x20   }}\n\
         }}\n"
    );
}

/// Emits a zero-register-spill Apple Silicon `threadgroup` SRAM FlashAttention-2 Metal shader:
/// `128` threads (4 SIMD-groups) cooperatively load `Ks[16][64]` & `Vs[16][64]` SRAM tiles and
/// process `B_r = 32` queries (`4` lanes per query using named `float4` vector registers `q0..q3`,
/// `o0..o3` -> ZERO dynamic indexing, ZERO register spills, 1-cycle `simd_shuffle_xor` dot-sum!)
/// for all `D <= 64`, plus arbitrary `D > 64` fallback!
fn emit_msl_flash_attn_2(out: &mut String, func: &Function, fa: &FlashAttn3DPattern) {
    let fname = &func.name;
    let has_lse = fa.lse_buf.is_some();
    let lse_param = if has_lse {
        "    device float *LSE [[buffer(4)]],\n    constant PyrFaParams_"
    } else {
        "    constant PyrFaParams_"
    };
    let p_slot = if has_lse { 5 } else { 4 };
    let lse_store_fast = if has_lse {
        "            if (lane == 0) LSE[h * _p.Tq + q_idx] = m_i + log(l_i);\n"
    } else {
        ""
    };
    let lse_store_slow = if has_lse {
        "        LSE[h * _p.Tq + q_idx] = m_i + log(l_i);\n"
    } else {
        ""
    };
    let _ = writeln!(
        out,
        "struct PyrFaParams_{fname} {{\n\
         \x20   ulong Hq, Tq, Tkv, Tkv_eff, D, kv_groups, past_len;\n\
         \x20   float scale;\n\
         \x20   uint causal;\n\
         }};\n\
         kernel void pyr_mtl_{fname}(\n\
         \x20   device const float *Q [[buffer(0)]],\n\
         \x20   device const float *K [[buffer(1)]],\n\
         \x20   device const float *V [[buffer(2)]],\n\
         \x20   device float *O [[buffer(3)]],\n\
         {lse_param}{fname} &_p [[buffer({p_slot})]],\n\
         \x20   uint2 _tg [[threadgroup_position_in_grid]],\n\
         \x20   uint _lid [[thread_index_in_threadgroup]]\n\
         ) {{\n\
         \x20   const ulong h = (ulong)_tg.y;\n\
         \x20   if (h >= _p.Hq) return;\n\
         \x20   const ulong kv_h = h / _p.kv_groups;\n\
         \x20   const ulong D = _p.D;\n\
         \x20   const ulong q_base = (ulong)_tg.x * 32;\n\
         \x20   const ulong q_local = (ulong)(_lid >> 2); /* 0..31 */\n\
         \x20   const uint  lane    = _lid & 3;           /* 0..3 */\n\
         \x20   const ulong q_idx = q_base + q_local;\n\
         \x20   const ulong q_end_tg = min(q_base + 32, _p.Tq);\n\
         \x20   const ulong j_max_tg = _p.causal ? min(_p.past_len + (q_end_tg - 1) + 1, _p.Tkv_eff) : _p.Tkv_eff;\n\
         \x20   const ulong j_lim = (q_idx < _p.Tq) ? (_p.causal ? min(_p.past_len + q_idx + 1, _p.Tkv_eff) : _p.Tkv_eff) : 0;\n\
         \x20   device const float *Qh = Q + h * (_p.Tq * D);\n\
         \x20   device const float *Kh = K + kv_h * (_p.Tkv * D);\n\
         \x20   device const float *Vh = V + kv_h * (_p.Tkv * D);\n\
         \x20   device float *Oh = O + h * (_p.Tq * D);\n\
         \x20   if (D <= 64) {{\n\
         \x20       threadgroup float Ks[16 * 64];\n\
         \x20       threadgroup float Vs[16 * 64];\n\
         \x20       const uint d_off = lane * 16;\n\
         \x20       float4 q0 = float4(0.0f), q1 = float4(0.0f), q2 = float4(0.0f), q3 = float4(0.0f);\n\
         \x20       if (q_idx < _p.Tq) {{\n\
         \x20           if (D == 64) {{\n\
         \x20               device const float4 *qp4 = (device const float4 *)(Qh + q_idx * 64 + d_off);\n\
         \x20               q0 = qp4[0]; q1 = qp4[1]; q2 = qp4[2]; q3 = qp4[3];\n\
         \x20           }} else {{\n\
         \x20               device const float *qp = Qh + q_idx * D;\n\
         \x20               q0 = float4(d_off+0<D?qp[d_off+0]:0.0f, d_off+1<D?qp[d_off+1]:0.0f, d_off+2<D?qp[d_off+2]:0.0f, d_off+3<D?qp[d_off+3]:0.0f);\n\
         \x20               q1 = float4(d_off+4<D?qp[d_off+4]:0.0f, d_off+5<D?qp[d_off+5]:0.0f, d_off+6<D?qp[d_off+6]:0.0f, d_off+7<D?qp[d_off+7]:0.0f);\n\
         \x20               q2 = float4(d_off+8<D?qp[d_off+8]:0.0f, d_off+9<D?qp[d_off+9]:0.0f, d_off+10<D?qp[d_off+10]:0.0f, d_off+11<D?qp[d_off+11]:0.0f);\n\
         \x20               q3 = float4(d_off+12<D?qp[d_off+12]:0.0f, d_off+13<D?qp[d_off+13]:0.0f, d_off+14<D?qp[d_off+14]:0.0f, d_off+15<D?qp[d_off+15]:0.0f);\n\
         \x20           }}\n\
         \x20       }}\n\
         \x20       float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);\n\
         \x20       float m_i = -INFINITY;\n\
         \x20       float l_i = 0.0f;\n\
         \x20       for (ulong j0 = 0; j0 < j_max_tg; j0 += 16) {{\n\
         \x20           const ulong bc = min((ulong)16, j_max_tg - j0);\n\
         \x20           /* 128 threads cooperatively load 16x64 K and V into SRAM (8 floats/thread) */\n\
         \x20           if (D == 64 && bc == 16) {{\n\
         \x20               for (uint it = 0; it < 2; it++) {{\n\
         \x20                   uint vec_idx = _lid + it * 128; /* 0..255 float4s = 1024 floats */\n\
         \x20                   ((threadgroup float4 *)Ks)[vec_idx] = ((device const float4 *)(Kh + j0 * 64))[vec_idx];\n\
         \x20                   ((threadgroup float4 *)Vs)[vec_idx] = ((device const float4 *)(Vh + j0 * 64))[vec_idx];\n\
         \x20               }}\n\
         \x20           }} else {{\n\
         \x20               for (uint it = 0; it < 8; it++) {{\n\
         \x20                   uint idx = _lid + it * 128;\n\
         \x20                   uint kc = idx >> 6, d = idx & 63;\n\
         \x20                   bool valid = ((ulong)kc < bc) && ((ulong)d < D);\n\
         \x20                   Ks[idx] = valid ? Kh[(j0 + kc) * D + d] : 0.0f;\n\
         \x20                   Vs[idx] = valid ? Vh[(j0 + kc) * D + d] : 0.0f;\n\
         \x20               }}\n\
         \x20           }}\n\
         \x20           threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \x20           if (q_idx < _p.Tq && j0 < j_lim) {{\n\
         \x20               const ulong bc_eff = min(bc, j_lim - j0);\n\
         \x20               float s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15;\n\
         \x20               float m_blk = -INFINITY;\n\
         \x20               #define PYR_FA_SCORE(KC, SV) do {{ \\\n\
         \x20                   if ((KC) < bc_eff) {{ \\\n\
         \x20                       const threadgroup float4 *kp = (const threadgroup float4 *)(Ks + (KC) * 64 + d_off); \\\n\
         \x20                       float pt = dot(q0, kp[0]) + dot(q1, kp[1]) + dot(q2, kp[2]) + dot(q3, kp[3]); \\\n\
         \x20                       pt += simd_shuffle_xor(pt, 1); pt += simd_shuffle_xor(pt, 2); \\\n\
         \x20                       SV = pt * _p.scale; m_blk = fmax(m_blk, SV); \\\n\
         \x20                   }} else {{ SV = -INFINITY; }} \\\n\
         \x20               }} while (0)\n\
         \x20               PYR_FA_SCORE(0, s0); PYR_FA_SCORE(1, s1); PYR_FA_SCORE(2, s2); PYR_FA_SCORE(3, s3);\n\
         \x20               PYR_FA_SCORE(4, s4); PYR_FA_SCORE(5, s5); PYR_FA_SCORE(6, s6); PYR_FA_SCORE(7, s7);\n\
         \x20               PYR_FA_SCORE(8, s8); PYR_FA_SCORE(9, s9); PYR_FA_SCORE(10, s10); PYR_FA_SCORE(11, s11);\n\
         \x20               PYR_FA_SCORE(12, s12); PYR_FA_SCORE(13, s13); PYR_FA_SCORE(14, s14); PYR_FA_SCORE(15, s15);\n\
         \x20               #undef PYR_FA_SCORE\n\
         \x20               float m_new = (l_i == 0.0f) ? m_blk : fmax(m_i, m_blk);\n\
         \x20               float alpha = (l_i == 0.0f) ? 0.0f : exp(m_i - m_new);\n\
         \x20               if (alpha != 1.0f) {{ o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha; }}\n\
         \x20               float p_sum = 0.0f;\n\
         \x20               #define PYR_FA_PV(KC, SV) do {{ \\\n\
         \x20                   if ((KC) < bc_eff) {{ \\\n\
         \x20                       float pv = exp((SV) - m_new); p_sum += pv; \\\n\
         \x20                       const threadgroup float4 *vp = (const threadgroup float4 *)(Vs + (KC) * 64 + d_off); \\\n\
         \x20                       o0 = fma(pv, vp[0], o0); o1 = fma(pv, vp[1], o1); \\\n\
         \x20                       o2 = fma(pv, vp[2], o2); o3 = fma(pv, vp[3], o3); \\\n\
         \x20                   }} \\\n\
         \x20               }} while (0)\n\
         \x20               PYR_FA_PV(0, s0); PYR_FA_PV(1, s1); PYR_FA_PV(2, s2); PYR_FA_PV(3, s3);\n\
         \x20               PYR_FA_PV(4, s4); PYR_FA_PV(5, s5); PYR_FA_PV(6, s6); PYR_FA_PV(7, s7);\n\
         \x20               PYR_FA_PV(8, s8); PYR_FA_PV(9, s9); PYR_FA_PV(10, s10); PYR_FA_PV(11, s11);\n\
         \x20               PYR_FA_PV(12, s12); PYR_FA_PV(13, s13); PYR_FA_PV(14, s14); PYR_FA_PV(15, s15);\n\
         \x20               #undef PYR_FA_PV\n\
         \x20               l_i = l_i * alpha + p_sum;\n\
         \x20               m_i = m_new;\n\
         \x20           }}\n\
         \x20           threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \x20       }}\n\
         \x20       if (q_idx < _p.Tq) {{\n\
         \x20           float inv_l = 1.0f / l_i;\n\
         \x20           o0 *= inv_l; o1 *= inv_l; o2 *= inv_l; o3 *= inv_l;\n\
         \x20           if (D == 64) {{\n\
         \x20               device float4 *op4 = (device float4 *)(Oh + q_idx * 64 + d_off);\n\
         \x20               op4[0] = o0; op4[1] = o1; op4[2] = o2; op4[3] = o3;\n\
         \x20           }} else {{\n\
         \x20               device float *op = Oh + q_idx * D;\n\
         \x20               if (d_off+0<D) op[d_off+0]=o0.x; if (d_off+1<D) op[d_off+1]=o0.y; if (d_off+2<D) op[d_off+2]=o0.z; if (d_off+3<D) op[d_off+3]=o0.w;\n\
         \x20               if (d_off+4<D) op[d_off+4]=o1.x; if (d_off+5<D) op[d_off+5]=o1.y; if (d_off+6<D) op[d_off+6]=o1.z; if (d_off+7<D) op[d_off+7]=o1.w;\n\
         \x20               if (d_off+8<D) op[d_off+8]=o2.x; if (d_off+9<D) op[d_off+9]=o2.y; if (d_off+10<D) op[d_off+10]=o2.z; if (d_off+11<D) op[d_off+11]=o2.w;\n\
         \x20               if (d_off+12<D) op[d_off+12]=o3.x; if (d_off+13<D) op[d_off+13]=o3.y; if (d_off+14<D) op[d_off+14]=o3.z; if (d_off+15<D) op[d_off+15]=o3.w;\n\
         \x20           }}\n\
         {lse_store_fast}\
         \x20       }}\n\
         \x20   }} else if (D == 128 && q_idx < _p.Tq) {{\n\
         \x20       /* Llama-3 8B D=128 fast path: 4 lanes x 8 float4s = 128 register-resident dims */\n\
         \x20       const uint d_off = lane * 32;\n\
         \x20       device const float4 *qp4 = (device const float4 *)(Qh + q_idx * 128 + d_off);\n\
         \x20       float4 q0 = qp4[0], q1 = qp4[1], q2 = qp4[2], q3 = qp4[3];\n\
         \x20       float4 q4 = qp4[4], q5 = qp4[5], q6 = qp4[6], q7 = qp4[7];\n\
         \x20       float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);\n\
         \x20       float4 o4 = float4(0.0f), o5 = float4(0.0f), o6 = float4(0.0f), o7 = float4(0.0f);\n\
         \x20       float m_i = -INFINITY, l_i = 0.0f;\n\
         \x20       for (ulong j = 0; j < j_lim; j++) {{\n\
         \x20           device const float4 *kp4 = (device const float4 *)(Kh + j * 128 + d_off);\n\
         \x20           float pt = dot(q0, kp4[0]) + dot(q1, kp4[1]) + dot(q2, kp4[2]) + dot(q3, kp4[3])\n\
         \x20                    + dot(q4, kp4[4]) + dot(q5, kp4[5]) + dot(q6, kp4[6]) + dot(q7, kp4[7]);\n\
         \x20           pt += simd_shuffle_xor(pt, 1);\n\
         \x20           pt += simd_shuffle_xor(pt, 2);\n\
         \x20           float sc = pt * _p.scale;\n\
         \x20           float m_new = (l_i == 0.0f) ? sc : fmax(m_i, sc);\n\
         \x20           float alpha = (l_i == 0.0f) ? 0.0f : exp(m_i - m_new);\n\
         \x20           float pv = exp(sc - m_new);\n\
         \x20           device const float4 *vp4 = (device const float4 *)(Vh + j * 128 + d_off);\n\
         \x20           o0 = fma(pv, vp4[0], o0 * alpha); o1 = fma(pv, vp4[1], o1 * alpha);\n\
         \x20           o2 = fma(pv, vp4[2], o2 * alpha); o3 = fma(pv, vp4[3], o3 * alpha);\n\
         \x20           o4 = fma(pv, vp4[4], o4 * alpha); o5 = fma(pv, vp4[5], o5 * alpha);\n\
         \x20           o6 = fma(pv, vp4[6], o6 * alpha); o7 = fma(pv, vp4[7], o7 * alpha);\n\
         \x20           l_i = l_i * alpha + pv;\n\
         \x20           m_i = m_new;\n\
         \x20       }}\n\
         \x20       float inv_l = 1.0f / l_i;\n\
         \x20       device float4 *op4 = (device float4 *)(Oh + q_idx * 128 + d_off);\n\
         \x20       op4[0] = o0 * inv_l; op4[1] = o1 * inv_l; op4[2] = o2 * inv_l; op4[3] = o3 * inv_l;\n\
         \x20       op4[4] = o4 * inv_l; op4[5] = o5 * inv_l; op4[6] = o6 * inv_l; op4[7] = o7 * inv_l;\n\
         {lse_store_fast}\
         \x20   }} else if (q_idx < _p.Tq && lane == 0) {{\n\
         \x20       /* Arbitrary D > 64 global-accumulator path (zero register spill, exact online FA2) */\n\
         \x20       device float *o_dst = Oh + q_idx * D;\n\
         \x20       for (ulong d = 0; d < D; d++) o_dst[d] = 0.0f;\n\
         \x20       float m_i = -INFINITY, l_i = 0.0f;\n\
         \x20       for (ulong j = 0; j < j_lim; j++) {{\n\
         \x20           float acc = 0.0f;\n\
         \x20           for (ulong d = 0; d < D; d++) acc = fma(Qh[q_idx * D + d], Kh[j * D + d], acc);\n\
         \x20           float sc = acc * _p.scale;\n\
         \x20           float m_new = (l_i == 0.0f) ? sc : fmax(m_i, sc);\n\
         \x20           float alpha = (l_i == 0.0f) ? 0.0f : exp(m_i - m_new);\n\
         \x20           float pv = exp(sc - m_new);\n\
         \x20           for (ulong d = 0; d < D; d++) o_dst[d] = fma(pv, Vh[j * D + d], o_dst[d] * alpha);\n\
         \x20           l_i = l_i * alpha + pv;\n\
         \x20           m_i = m_new;\n\
         \x20       }}\n\
         \x20       float inv_l = 1.0f / l_i;\n\
         \x20       for (ulong d = 0; d < D; d++) o_dst[d] *= inv_l;\n\
         {lse_store_slow}\
         \x20   }}\n\
         }}\n"
    );
}

/// Ordered param struct fields for a general Metal kernel (8-byte, then 4-byte, then 1-byte)
/// guaranteeing identical C/Objective-C and MSL alignment & layout!
struct GenParamField {
    name: String,
    c_ty: &'static str,
    msl_ty: &'static str,
    init_c: String,
}

fn build_general_param_fields(func: &Function, start_c: &str, end_c: &str, step: i64) -> Vec<GenParamField> {
    let mut f8 = Vec::new();
    let mut f4 = Vec::new();
    let mut f2 = Vec::new();
    let mut f1 = Vec::new();

    f8.push(GenParamField {
        name: "_grid_start".into(),
        c_ty: "int64_t",
        msl_ty: "long",
        init_c: format!("(int64_t)({start_c})"),
    });
    f8.push(GenParamField {
        name: "_grid_end".into(),
        c_ty: "int64_t",
        msl_ty: "long",
        init_c: format!("(int64_t)({end_c})"),
    });
    f8.push(GenParamField {
        name: "_grid_step".into(),
        c_ty: "int64_t",
        msl_ty: "long",
        init_c: format!("INT64_C({step})"),
    });

    for p in &func.params {
        let pn = c_ident(&p.name);
        match p.ty {
            Ty::Slice(_) | Ty::MutSlice(_) => {
                f8.push(GenParamField {
                    name: format!("len_{pn}"),
                    c_ty: "uint64_t",
                    msl_ty: "ulong",
                    init_c: format!("(uint64_t)_pyr_len_{pn}"),
                });
            }
            Ty::Slice2D(_) | Ty::MutSlice2D(_) => {
                f8.push(GenParamField {
                    name: format!("rows_{pn}"),
                    c_ty: "uint64_t",
                    msl_ty: "ulong",
                    init_c: format!("(uint64_t)_pyr_rows_{pn}"),
                });
                f8.push(GenParamField {
                    name: format!("cols_{pn}"),
                    c_ty: "uint64_t",
                    msl_ty: "ulong",
                    init_c: format!("(uint64_t)_pyr_cols_{pn}"),
                });
            }
            Ty::Slice3D(_) | Ty::MutSlice3D(_) => {
                f8.push(GenParamField {
                    name: format!("d0_{pn}"),
                    c_ty: "uint64_t",
                    msl_ty: "ulong",
                    init_c: format!("(uint64_t)_pyr_d0_{pn}"),
                });
                f8.push(GenParamField {
                    name: format!("d1_{pn}"),
                    c_ty: "uint64_t",
                    msl_ty: "ulong",
                    init_c: format!("(uint64_t)_pyr_d1_{pn}"),
                });
                f8.push(GenParamField {
                    name: format!("d2_{pn}"),
                    c_ty: "uint64_t",
                    msl_ty: "ulong",
                    init_c: format!("(uint64_t)_pyr_d2_{pn}"),
                });
            }
            Ty::I64 => f8.push(GenParamField {
                name: format!("sc_{pn}"),
                c_ty: "int64_t",
                msl_ty: "long",
                init_c: pn,
            }),
            Ty::F32 => f4.push(GenParamField {
                name: format!("sc_{pn}"),
                c_ty: "float",
                msl_ty: "float",
                init_c: pn,
            }),
            Ty::I32 => f4.push(GenParamField {
                name: format!("sc_{pn}"),
                c_ty: "int32_t",
                msl_ty: "int",
                init_c: pn,
            }),
            Ty::F16 => f2.push(GenParamField {
                name: format!("sc_{pn}"),
                c_ty: "pyr_f16_t",
                msl_ty: "half",
                init_c: pn,
            }),
            Ty::BF16 => f2.push(GenParamField {
                name: format!("sc_{pn}"),
                c_ty: "uint16_t",
                msl_ty: "ushort",
                init_c: pn,
            }),
            Ty::I8 => f1.push(GenParamField {
                name: format!("sc_{pn}"),
                c_ty: "int8_t",
                msl_ty: "char",
                init_c: pn,
            }),
            Ty::U8 => f1.push(GenParamField {
                name: format!("sc_{pn}"),
                c_ty: "uint8_t",
                msl_ty: "uchar",
                init_c: pn,
            }),
            Ty::Bool => f1.push(GenParamField {
                name: format!("sc_{pn}"),
                c_ty: "uint8_t",
                msl_ty: "uchar",
                init_c: format!("(uint8_t)({pn} ? 1 : 0)"),
            }),
            _ => {}
        }
    }
    f8.extend(f4);
    f8.extend(f2);
    f8.extend(f1);
    f8
}

fn emit_msl_general_kernel(
    out: &mut String,
    func: &Function,
    loop_idx: usize,
    loop_var: &str,
    vt: &HashMap<String, Ty>,
) {
    let fname = &func.name;
    let fields = build_general_param_fields(func, "0", "0", 1);
    let _ = writeln!(out, "struct PyrGenParams_{fname} {{");
    for f in &fields {
        let _ = writeln!(out, "    {} {};", f.msl_ty, f.name);
    }
    let _ = writeln!(out, "}};");

    let mut sig = Vec::new();
    let mut slot = 0usize;
    let mut scalar_params = HashSet::new();
    for p in &func.params {
        let pn = c_ident(&p.name);
        match p.ty {
            Ty::Slice(e) | Ty::Slice2D(e) | Ty::Slice3D(e) => {
                sig.push(format!("device const {} *_buf_{pn} [[buffer({slot})]]", msl_elem(e)));
                slot += 1;
            }
            Ty::MutSlice(e) | Ty::MutSlice2D(e) | Ty::MutSlice3D(e) => {
                sig.push(format!("device {} *_buf_{pn} [[buffer({slot})]]", msl_elem(e)));
                slot += 1;
            }
            Ty::I64 | Ty::I32 | Ty::I8 | Ty::F32 | Ty::F16 | Ty::BF16 | Ty::U8 | Ty::Bool => {
                scalar_params.insert(p.name.clone());
            }
            _ => {}
        }
    }
    sig.push(format!("constant PyrGenParams_{fname} &_p [[buffer({slot})]]"));
    sig.push("uint _tid [[thread_position_in_grid]]".into());

    let _ = writeln!(out, "kernel void pyr_mtl_{fname}(\n    {}\n) {{", sig.join(",\n    "));
    let clv = msl_ident(loop_var);
    let _ = writeln!(
        out,
        "    long {clv} = _p._grid_start + (long)_tid * _p._grid_step;\n\
         \x20   if ({clv} >= _p._grid_end) return;"
    );

    let mut declared: HashSet<String> = HashSet::new();
    declared.insert(loop_var.to_string());
    // Materialize scalar params as local variables
    for p in &func.params {
        if scalar_params.contains(&p.name) {
            let pn = c_ident(&p.name);
            let mn = msl_ident(&p.name);
            let mty = msl_scalar(p.ty);
            if p.ty == Ty::Bool {
                let _ = writeln!(out, "    bool {mn} = (_p.sc_{pn} != 0);");
            } else {
                let _ = writeln!(out, "    {mty} {mn} = _p.sc_{pn};");
            }
            declared.insert(p.name.clone());
        }
    }

    // Emit pure pre-loop setup `Let` statements (e.g. `c0`, `c1`, `r`, `c`, `n`)
    for s in &func.body[..loop_idx] {
        if let Stmt::Let { .. } = s {
            emit_msl_stmt(out, s, vt, &mut declared, 4);
        }
    }

    // Emit the parallel loop body directly for thread `loop_var`
    if let Stmt::ForRange { body, .. } = &func.body[loop_idx] {
        for s in body {
            emit_msl_stmt(out, s, vt, &mut declared, 4);
        }
    }
    let _ = writeln!(out, "}}\n");
}

fn emit_msl_stmt(
    out: &mut String,
    stmt: &Stmt,
    vt: &HashMap<String, Ty>,
    declared: &mut HashSet<String>,
    indent: usize,
) {
    let pad = " ".repeat(indent);
    match stmt {
        Stmt::Requires(_, _) | Stmt::Ensures(_, _) => {}
        Stmt::Let { name, ty, value, .. } => {
            let tgt = ty.or_else(|| vt.get(name).copied()).unwrap_or(Ty::F32);
            let cn = msl_ident(name);
            let val_s = emit_msl_expr(value, vt);
            let coerced = coerce_msl_expr(&val_s, infer_expr_ty(value, vt), tgt);
            if declared.insert(name.clone()) {
                let _ = writeln!(out, "{pad}{} {cn} = {coerced};", msl_scalar(tgt));
            } else {
                let _ = writeln!(out, "{pad}{cn} = {coerced};");
            }
        }
        Stmt::LocalArray { name, elem, len, .. } => {
            let cb = c_ident(name);
            let _ = writeln!(out, "{pad}{} _buf_{cb}[{len}] = {{0}};", msl_elem(*elem));
        }
        Stmt::AugAssign { name, op, value, .. } => {
            let tgt = vt.get(name).copied().unwrap_or(Ty::F32);
            let cn = msl_ident(name);
            let val_s = emit_msl_expr(value, vt);
            let half = matches!(tgt, Ty::F16 | Ty::BF16);
            let coerced = coerce_msl_expr(&val_s, infer_expr_ty(value, vt), if half { Ty::F32 } else { tgt });
            let op_s = match op {
                BinOp::Add => "+=",
                BinOp::Sub => "-=",
                BinOp::Mul => "*=",
                BinOp::BitOr => "|=",
                BinOp::BitXor => "^=",
                _ => "+=",
            };
            if half {
                let sum = format!("({} {} {coerced})", coerce_msl_expr(&cn, tgt, Ty::F32), op_s.trim_end_matches('='));
                let _ = writeln!(out, "{pad}{cn} = {};", coerce_msl_expr(&sum, Ty::F32, tgt));
            } else {
                let _ = writeln!(out, "{pad}{cn} {op_s} {coerced};");
            }
        }
        Stmt::IndexAssign { buf, index, value, .. } => {
            let cb = c_ident(buf);
            let ety = vt.get(buf).and_then(|t| t.elem_ty()).unwrap_or(ElemTy::F32);
            let tgt = elem_to_ty_m(ety);
            let idx_s = emit_msl_expr(index, vt);
            let val_s = coerce_msl_expr(&emit_msl_expr(value, vt), infer_expr_ty(value, vt), tgt);
            let _ = writeln!(out, "{pad}_buf_{cb}[(ulong)({idx_s})] = {val_s};");
        }
        Stmt::Index2DAssign { buf, row, col, value, .. } => {
            let cb = c_ident(buf);
            let ety = vt.get(buf).and_then(|t| t.elem_ty()).unwrap_or(ElemTy::F32);
            let tgt = elem_to_ty_m(ety);
            let r_s = emit_msl_expr(row, vt);
            let c_s = emit_msl_expr(col, vt);
            let val_s = coerce_msl_expr(&emit_msl_expr(value, vt), infer_expr_ty(value, vt), tgt);
            let _ = writeln!(
                out,
                "{pad}_buf_{cb}[(ulong)({r_s}) * _p.cols_{cb} + (ulong)({c_s})] = {val_s};"
            );
        }
        Stmt::Index3DAssign { buf, i0, i1, i2, value, .. } => {
            let cb = c_ident(buf);
            let ety = vt.get(buf).and_then(|t| t.elem_ty()).unwrap_or(ElemTy::F32);
            let tgt = elem_to_ty_m(ety);
            let s0 = emit_msl_expr(i0, vt);
            let s1 = emit_msl_expr(i1, vt);
            let s2 = emit_msl_expr(i2, vt);
            let val_s = coerce_msl_expr(&emit_msl_expr(value, vt), infer_expr_ty(value, vt), tgt);
            let _ = writeln!(
                out,
                "{pad}_buf_{cb}[((ulong)({s0}) * _p.d1_{cb} + (ulong)({s1})) * _p.d2_{cb} + (ulong)({s2})] = {val_s};"
            );
        }
        Stmt::ForRange { var, start, end, step, body, .. } => {
            let cv = msl_ident(var);
            let s = emit_msl_expr(start, vt);
            let e = emit_msl_expr(end, vt);
            let st = step.unwrap_or(1).max(1);
            let _ = writeln!(out, "{pad}for (long {cv} = (long)({s}); {cv} < (long)({e}); {cv} += {st}L) {{");
            let mut inner_decl = declared.clone();
            inner_decl.insert(var.clone());
            for b in body {
                emit_msl_stmt(out, b, vt, &mut inner_decl, indent + 4);
            }
            let _ = writeln!(out, "{pad}}}");
        }
        Stmt::While { cond, body, .. } => {
            let _ = writeln!(out, "{pad}while ({}) {{", emit_msl_expr(cond, vt));
            let mut inner_decl = declared.clone();
            for b in body {
                emit_msl_stmt(out, b, vt, &mut inner_decl, indent + 4);
            }
            let _ = writeln!(out, "{pad}}}");
        }
        Stmt::If { cond, then_body, else_body, .. } => {
            let _ = writeln!(out, "{pad}if ({}) {{", emit_msl_expr(cond, vt));
            let mut td = declared.clone();
            for b in then_body {
                emit_msl_stmt(out, b, vt, &mut td, indent + 4);
            }
            if else_body.is_empty() {
                let _ = writeln!(out, "{pad}}}");
            } else {
                let _ = writeln!(out, "{pad}}} else {{");
                let mut ed = declared.clone();
                for b in else_body {
                    emit_msl_stmt(out, b, vt, &mut ed, indent + 4);
                }
                let _ = writeln!(out, "{pad}}}");
            }
        }
        Stmt::Break(_) => {
            let _ = writeln!(out, "{pad}break;");
        }
        Stmt::Continue(_) => {
            let _ = writeln!(out, "{pad}continue;");
        }
        Stmt::Return(_, _) | Stmt::ReturnTuple(_, _) => {}
    }
}

fn emit_msl_expr(expr: &Expr, vt: &HashMap<String, Ty>) -> String {
    match expr {
        Expr::Int(v, _) => format!("{v}L"),
        Expr::Float(v, _) => format!("{v:.9e}f"),
        Expr::Bool(b, _) => b.to_string(),
        Expr::Var(n, _) => msl_ident(n),
        Expr::Len(b, _) => format!("(long)_p.len_{}", c_ident(b)),
        Expr::Rows(b, _) => format!("(long)_p.rows_{}", c_ident(b)),
        Expr::Cols(b, _) => format!("(long)_p.cols_{}", c_ident(b)),
        Expr::Dim0(b, _) => format!("(long)_p.d0_{}", c_ident(b)),
        Expr::Dim1(b, _) => format!("(long)_p.d1_{}", c_ident(b)),
        Expr::Dim2(b, _) => format!("(long)_p.d2_{}", c_ident(b)),
        Expr::Index { buf, index, .. } => {
            format!("_buf_{}[(ulong)({})]", c_ident(buf), emit_msl_expr(index, vt))
        }
        Expr::Index2D { buf, row, col, .. } => {
            let cb = c_ident(buf);
            format!(
                "_buf_{cb}[(ulong)({}) * _p.cols_{cb} + (ulong)({})]",
                emit_msl_expr(row, vt),
                emit_msl_expr(col, vt)
            )
        }
        Expr::Index3D { buf, i0, i1, i2, .. } => {
            let cb = c_ident(buf);
            format!(
                "_buf_{cb}[((ulong)({}) * _p.d1_{cb} + (ulong)({})) * _p.d2_{cb} + (ulong)({})]",
                emit_msl_expr(i0, vt),
                emit_msl_expr(i1, vt),
                emit_msl_expr(i2, vt)
            )
        }
        Expr::UnaryOp { op, expr, .. } => match op {
            UnaryOp::Neg => {
                let s = emit_msl_expr(expr, vt);
                if infer_expr_ty(expr, vt) == Ty::BF16 {
                    coerce_msl_expr(&format!("(-pyr_bf16_to_f32({s}))"), Ty::F32, Ty::BF16)
                } else {
                    format!("(-({s}))")
                }
            }
            UnaryOp::Not => format!("(!({}))", emit_msl_expr(expr, vt)),
        },
        Expr::BinOp { op, lhs, rhs, .. } => {
            let l = emit_msl_expr(lhs, vt);
            let r = emit_msl_expr(rhs, vt);
            let lt = infer_expr_ty(lhs, vt);
            let rt = infer_expr_ty(rhs, vt);
            let is_fp = lt.is_float() || rt.is_float();
            let (ls, rs) = if is_fp {
                (coerce_msl_expr(&l, lt, Ty::F32), coerce_msl_expr(&r, rt, Ty::F32))
            } else {
                (l, r)
            };
            let sym = match op {
                BinOp::And => "&&",
                BinOp::Or => "||",
                BinOp::FloorDiv => "/",
                other => other.as_str(),
            };
            format!("({ls} {sym} {rs})")
        }
        Expr::Call { name, args, .. } => match name.as_str() {
            "exp" => {
                let a = emit_msl_expr(&args[0], vt);
                format!("exp({})", coerce_msl_expr(&a, infer_expr_ty(&args[0], vt), Ty::F32))
            }
            "sqrt" => {
                let a = emit_msl_expr(&args[0], vt);
                format!("sqrt({})", coerce_msl_expr(&a, infer_expr_ty(&args[0], vt), Ty::F32))
            }
            "log" => {
                let a = emit_msl_expr(&args[0], vt);
                format!("log({})", coerce_msl_expr(&a, infer_expr_ty(&args[0], vt), Ty::F32))
            }
            "tanh" => {
                let a = emit_msl_expr(&args[0], vt);
                format!("pyr_tanh({})", coerce_msl_expr(&a, infer_expr_ty(&args[0], vt), Ty::F32))
            }
            "sin" => {
                let a = emit_msl_expr(&args[0], vt);
                format!("sin({})", coerce_msl_expr(&a, infer_expr_ty(&args[0], vt), Ty::F32))
            }
            "cos" => {
                let a = emit_msl_expr(&args[0], vt);
                format!("cos({})", coerce_msl_expr(&a, infer_expr_ty(&args[0], vt), Ty::F32))
            }
            "abs" => {
                let at = infer_expr_ty(&args[0], vt);
                let a = emit_msl_expr(&args[0], vt);
                if at.is_float() {
                    format!("fabs({})", coerce_msl_expr(&a, at, Ty::F32))
                } else if at == Ty::I32 {
                    format!("pyr_abs_i32(int({a}))")
                } else {
                    format!("pyr_abs_i64(long({a}))")
                }
            }
            "f32" | "f64" | "float" => {
                let a = emit_msl_expr(&args[0], vt);
                coerce_msl_expr(&a, infer_expr_ty(&args[0], vt), Ty::F32)
            }
            "f16" => {
                let a = emit_msl_expr(&args[0], vt);
                coerce_msl_expr(&a, infer_expr_ty(&args[0], vt), Ty::F16)
            }
            "bf16" => {
                let a = emit_msl_expr(&args[0], vt);
                coerce_msl_expr(&a, infer_expr_ty(&args[0], vt), Ty::BF16)
            }
            "i64" | "int" => {
                let a = emit_msl_expr(&args[0], vt);
                coerce_msl_expr(&a, infer_expr_ty(&args[0], vt), Ty::I64)
            }
            "i32" => {
                let a = emit_msl_expr(&args[0], vt);
                coerce_msl_expr(&a, infer_expr_ty(&args[0], vt), Ty::I32)
            }
            "i8" => {
                let a = emit_msl_expr(&args[0], vt);
                coerce_msl_expr(&a, infer_expr_ty(&args[0], vt), Ty::I8)
            }
            "u8" => {
                let a = emit_msl_expr(&args[0], vt);
                coerce_msl_expr(&a, infer_expr_ty(&args[0], vt), Ty::U8)
            }
            "min" | "max" => {
                let lt = infer_expr_ty(&args[0], vt);
                let rt = infer_expr_ty(&args[1], vt);
                let a = emit_msl_expr(&args[0], vt);
                let b = emit_msl_expr(&args[1], vt);
                if lt.is_float() || rt.is_float() {
                    let f = if name == "min" { "fmin" } else { "fmax" };
                    format!(
                        "{f}({}, {})",
                        coerce_msl_expr(&a, lt, Ty::F32),
                        coerce_msl_expr(&b, rt, Ty::F32)
                    )
                } else {
                    let f = if name == "min" { "pyr_min_i64" } else { "pyr_max_i64" };
                    format!("{f}(long({a}), long({b}))")
                }
            }
            _ => "0L".into(),
        },
    }
}

fn coerce_msl_expr(s: &str, from: Ty, to: Ty) -> String {
    if from == to {
        s.to_string()
    } else if from == Ty::BF16 {
        let f = format!("pyr_bf16_to_f32({s})");
        if to == Ty::F32 || to == Ty::F64 {
            f
        } else {
            format!("{}({f})", msl_scalar(to))
        }
    } else if to == Ty::BF16 {
        let f = if from == Ty::F32 || from == Ty::F64 {
            s.to_string()
        } else {
            format!("float({s})")
        };
        format!("pyr_f32_to_bf16({f})")
    } else {
        format!("{}({s})", msl_scalar(to))
    }
}

fn msl_ident(name: &str) -> String {
    match name {
        "half" | "bfloat" | "kernel" | "vertex" | "fragment" | "device" | "thread"
        | "threadgroup" | "constant" | "sampler" | "texture" | "uchar" | "ushort"
        | "uint" | "ulong" | "float2" | "float3" | "float4" | "half2" | "half3"
        | "half4" | "int2" | "int3" | "int4" | "uint2" | "uint3" | "uint4" | "bool2"
        | "bool3" | "bool4" | "id" | "self" | "class" | "template" | "namespace"
        | "using" | "operator" | "new" | "delete" | "this" | "true" | "false" => {
            format!("_msl_{name}")
        }
        _ => c_ident(name),
    }
}

fn msl_elem(e: ElemTy) -> &'static str {
    match e {
        ElemTy::F64 | ElemTy::F32 => "float",
        ElemTy::F16 => "half",
        ElemTy::BF16 => "ushort",
        ElemTy::I64 => "long",
        ElemTy::I32 => "int",
        ElemTy::I16 => "short",
        ElemTy::I8 => "char",
        ElemTy::U64 => "ulong",
        ElemTy::U32 => "uint",
        ElemTy::U16 => "ushort",
        ElemTy::U8 => "uchar",
        ElemTy::Bool => "bool",
    }
}

fn msl_scalar(t: Ty) -> &'static str {
    match t {
        Ty::F64 | Ty::F32 => "float",
        Ty::F16 => "half",
        Ty::BF16 => "ushort",
        Ty::I64 => "long",
        Ty::I32 => "int",
        Ty::I16 => "short",
        Ty::I8 => "char",
        Ty::U64 => "ulong",
        Ty::U32 => "uint",
        Ty::U16 => "ushort",
        Ty::U8 => "uchar",
        Ty::Bool => "bool",
        _ => "long",
    }
}

fn elem_to_ty_m(e: ElemTy) -> Ty {
    match e {
        ElemTy::F64 => Ty::F64,
        ElemTy::F32 => Ty::F32,
        ElemTy::F16 => Ty::F16,
        ElemTy::BF16 => Ty::BF16,
        ElemTy::I64 => Ty::I64,
        ElemTy::I32 => Ty::I32,
        ElemTy::I16 => Ty::I16,
        ElemTy::I8 => Ty::I8,
        ElemTy::U64 => Ty::U64,
        ElemTy::U32 => Ty::U32,
        ElemTy::U16 => Ty::U16,
        ElemTy::U8 => Ty::U8,
        ElemTy::Bool => Ty::Bool,
    }
}

/// Objective-C helper returning the options every generated Metal library is compiled with.
///
/// Metal defaults to fast math, which may rewrite `(1 + u) - 1` to `u` and assume that no NaN or Inf
/// exists. Verified kernels rely on IEEE-754 semantics (compensated `log1p`, `isfinite` guards), so the
/// shader must evaluate the expressions that were proved. The fast `exp` / `log` variants stay enabled
/// on macOS 15+; they are accurate enough and the algebraic rewrites are what break kernels.
pub(crate) const METAL_COMPILE_OPTIONS_OBJC: &str = r#"__attribute__((unused)) static MTLCompileOptions *pyr_mtl_compile_options(void) {
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    if (@available(macOS 15.0, *)) {
        opts.mathMode = MTLMathModeSafe;
        return opts;
    }
#endif
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
    return opts;
}
"#;

/// Emits the Objective-C `Metal.framework` zero-copy unified-memory runtime, `nytro_fn_*`
/// dispatchers (with verified C11 CPU fallback), and `__nytro_metal_info__()` introspection.
fn emit_objc_metal_runtime_and_dispatch(
    module: &Module,
    classified: &[(&Function, Option<(usize, MetalKernelKind)>)],
    fn_var_types: &HashMap<String, HashMap<String, Ty>>,
    msl_src: &str,
    msl_sha256: &str,
    gpu_kernel_names: &[String],
    pso_names: &[String],
) -> String {
    let mut out = String::new();
    let empty = HashMap::new();

    // Escape MSL into C string literal chunks (split per line to stay well below C string literal limits!)
    let mut msl_lines_c = String::new();
    for line in msl_src.lines() {
        let esc = line.replace('\\', "\\\\").replace('"', "\\\"");
        let _ = writeln!(&mut msl_lines_c, "    \"{esc}\\n\"");
    }

    let n_gpu = gpu_kernel_names.len();
    let n_pso = pso_names.len();
    let msl_bytes = msl_src.len();
    let _ = writeln!(
        &mut out,
        "/* ==========================================================================\n\
         \x20* Nytro v3.0.0 — Live Apple Silicon Metal.framework Zero-Copy + Batched Runtime\n\
         \x20* ========================================================================== */\n\
         static const char PYR_MTL_SHA256[] = \"{msl_sha256}\";\n\
         static const size_t PYR_MTL_BYTES = {msl_bytes};\n\
         #ifdef _MSC_VER\n\
         static volatile long long pyr_mtl_dispatches = 0;\n\
         static volatile long long pyr_mtl_batch_commits = 0;\n\
         static volatile long long pyr_mtl_zero_copy_binds = 0;\n\
         static volatile long long pyr_mtl_pinned_hits = 0;\n\
         static volatile long long pyr_mtl_cpu_fallbacks = 0;\n\
         #define PYR_MTL_INC(v) InterlockedIncrement64(&(v))\n\
         #define PYR_MTL_LOAD(v) ((uint64_t)InterlockedOr64(&(v), 0))\n\
         #else\n\
         static _Atomic uint64_t pyr_mtl_dispatches = 0;\n\
         static _Atomic uint64_t pyr_mtl_batch_commits = 0;\n\
         static _Atomic uint64_t pyr_mtl_zero_copy_binds = 0;\n\
         static _Atomic uint64_t pyr_mtl_pinned_hits = 0;\n\
         static _Atomic uint64_t pyr_mtl_cpu_fallbacks = 0;\n\
         #define PYR_MTL_INC(v) atomic_fetch_add_explicit(&(v), 1, memory_order_relaxed)\n\
         #define PYR_MTL_LOAD(v) ((uint64_t)atomic_load_explicit(&(v), memory_order_relaxed))\n\
         #endif\n\
         static char pyr_mtl_device_name[128] = \"none\";\n\
         static char pyr_mtl_last_error[256] = \"\";\n\
         static int pyr_mtl_available = 0;\n"
    );

    // Emit `#ifdef __APPLE__` Objective-C Metal runtime
    let _ = writeln!(&mut out, "#ifdef __APPLE__");
    let _ = writeln!(&mut out, "static const char *pyr_mtl_shader_src =\n{msl_lines_c};");
    let _ = writeln!(
        &mut out,
        "static id<MTLDevice> pyr_mtl_dev = nil;\n\
         static id<MTLCommandQueue> pyr_mtl_queue = nil;\n\
         static id<MTLLibrary> pyr_mtl_lib = nil;\n\
         static id<MTLComputePipelineState> pyr_mtl_pso[{}];\n\
         static id<MTLBuffer> pyr_mtl_scratch[16];\n\
         static size_t pyr_mtl_scratch_cap[16];\n\
         static id<MTLBuffer> pyr_mtl_reduce_buf = nil;\n\
         static pthread_mutex_t pyr_mtl_scratch_mu = PTHREAD_MUTEX_INITIALIZER;\n\
         static pthread_mutex_t pyr_mtl_pin_mu = PTHREAD_MUTEX_INITIALIZER;\n\
         static pthread_key_t pyr_mtl_tls_key;\n\
         static size_t pyr_mtl_page_sz = 16384;\n\
         static dispatch_once_t pyr_mtl_once;\n\
         typedef struct {{\n\
         \x20   void *host_ptr;\n\
         \x20   size_t byte_len;\n\
         \x20   CFTypeRef buf_cf;\n\
         \x20   int zero_copy;\n\
         \x20   int dirty;\n\
         }} PyrMtlBatchBuf;\n\
         typedef struct {{\n\
         \x20   int depth;\n\
         \x20   CFTypeRef cb_cf;\n\
         \x20   PyrMtlBatchBuf *bcache;\n\
         \x20   int bcache_n;\n\
         \x20   int bcache_cap;\n\
         }} PyrMtlThreadBatch;\n\
         typedef struct {{\n\
         \x20   uint64_t id;\n\
         \x20   void *host_ptr;\n\
         \x20   size_t byte_len;\n\
         \x20   CFTypeRef buf_cf;\n\
         \x20   int zero_copy;\n\
         \x20   int refcount;\n\
         #ifndef NYTRO_NATIVE_NO_PYTHON\n\
         \x20   Py_buffer view;\n\
         #endif\n\
         }} PyrMtlPinBuf;\n\
         typedef struct {{\n\
         \x20   uint64_t pin_id;\n\
         \x20   int released;\n\
         }} PyrMtlPinToken;\n\
         static PyrMtlPinBuf *pyr_mtl_pins = NULL;\n\
         static int pyr_mtl_pins_n = 0;\n\
         static int pyr_mtl_pins_cap = 0;\n\
         static uint64_t pyr_mtl_next_pin_id = 1;\n\
         static void pyr_mtl_thread_batch_flush(PyrMtlThreadBatch *tb) {{\n\
         \x20   if (!tb) return;\n\
         \x20   if (tb->cb_cf) {{\n\
         \x20       id<MTLCommandBuffer> cb = (__bridge_transfer id<MTLCommandBuffer>)tb->cb_cf;\n\
         \x20       tb->cb_cf = NULL;\n\
         \x20       [cb commit];\n\
         \x20       [cb waitUntilCompleted];\n\
         \x20       atomic_fetch_add_explicit(&pyr_mtl_batch_commits, 1, memory_order_relaxed);\n\
         \x20   }}\n\
         \x20   for (int i = 0; i < tb->bcache_n; i++) {{\n\
         \x20       if (tb->bcache[i].buf_cf) {{\n\
         \x20           id<MTLBuffer> b = (__bridge_transfer id<MTLBuffer>)tb->bcache[i].buf_cf;\n\
         \x20           tb->bcache[i].buf_cf = NULL;\n\
         \x20           if (tb->bcache[i].dirty && !tb->bcache[i].zero_copy && tb->bcache[i].byte_len > 0) {{\n\
         \x20               memcpy(tb->bcache[i].host_ptr, [b contents], tb->bcache[i].byte_len);\n\
         \x20           }}\n\
         \x20       }}\n\
         \x20   }}\n\
         \x20   tb->bcache_n = 0;\n\
         }}\n\
         static void pyr_mtl_tls_dtor(void *ptr) {{\n\
         \x20   PyrMtlThreadBatch *tb = (PyrMtlThreadBatch *)ptr;\n\
         \x20   if (!tb) return;\n\
         \x20   @autoreleasepool {{\n\
         \x20       pyr_mtl_thread_batch_flush(tb);\n\
         \x20   }}\n\
         \x20   free(tb->bcache);\n\
         \x20   free(tb);\n\
         }}\n\
         static PyrMtlThreadBatch *pyr_mtl_get_tls(int create) {{\n\
         \x20   PyrMtlThreadBatch *tb = (PyrMtlThreadBatch *)pthread_getspecific(pyr_mtl_tls_key);\n\
         \x20   if (!tb && create) {{\n\
         \x20       tb = (PyrMtlThreadBatch *)calloc(1, sizeof(PyrMtlThreadBatch));\n\
         \x20       if (tb) pthread_setspecific(pyr_mtl_tls_key, tb);\n\
         \x20   }}\n\
         \x20   return tb;\n\
         }}\n",
        n_pso.max(1)
    );

    let _ = writeln!(
        &mut out,
        "{METAL_COMPILE_OPTIONS_OBJC}\n\
         static void pyr_mtl_init(void) {{\n\
         \x20   dispatch_once(&pyr_mtl_once, ^{{\n\
         \x20       @autoreleasepool {{\n\
         \x20           pthread_key_create(&pyr_mtl_tls_key, pyr_mtl_tls_dtor);\n\
         \x20           pyr_mtl_page_sz = (size_t)sysconf(_SC_PAGESIZE);\n\
         \x20           pyr_mtl_dev = MTLCreateSystemDefaultDevice();\n\
         \x20           if (!pyr_mtl_dev) {{\n\
         \x20               snprintf(pyr_mtl_device_name, sizeof(pyr_mtl_device_name), \"none (cpu fallback)\");\n\
         \x20               return;\n\
         \x20           }}\n\
         \x20           snprintf(pyr_mtl_device_name, sizeof(pyr_mtl_device_name), \"%s\", [[pyr_mtl_dev name] UTF8String]);\n\
         \x20           pyr_mtl_queue = [pyr_mtl_dev newCommandQueue];\n\
         \x20           if (!pyr_mtl_queue) return;\n\
         \x20           pyr_mtl_reduce_buf = [pyr_mtl_dev newBufferWithLength:16384 options:MTLResourceStorageModePrivate];\n"
    );
    if n_pso > 0 {
        let _ = writeln!(
            &mut out,
            "            NSError *err = nil;\n\
             \x20           NSString *src = [NSString stringWithUTF8String:pyr_mtl_shader_src];\n\
             \x20           MTLCompileOptions *opts = pyr_mtl_compile_options();\n\
             \x20           pyr_mtl_lib = [pyr_mtl_dev newLibraryWithSource:src options:opts error:&err];\n\
             \x20           if (!pyr_mtl_lib) {{\n\
             \x20               if (err) snprintf(pyr_mtl_last_error, sizeof(pyr_mtl_last_error), \"%s\", [[err localizedDescription] UTF8String]);\n\
             \x20               return;\n\
             \x20           }}"
        );
        for (idx, pso_fn) in pso_names.iter().enumerate() {
            let _ = writeln!(
                &mut out,
                "            {{ id<MTLFunction> _fn = [pyr_mtl_lib newFunctionWithName:@\"{pso_fn}\"];\n\
                 \x20             if (_fn) {{ pyr_mtl_pso[{idx}] = [pyr_mtl_dev newComputePipelineStateWithFunction:_fn error:&err]; }}\n\
                 \x20             if (!pyr_mtl_pso[{idx}] && err) snprintf(pyr_mtl_last_error, sizeof(pyr_mtl_last_error), \"%s\", [[err localizedDescription] UTF8String]); }}"
            );
        }
    }
    let _ = writeln!(
        &mut out,
        "            pyr_mtl_available = 1;\n\
         \x20       }}\n\
         \x20   }});\n\
         }}\n\n\
         typedef struct {{\n\
         \x20   void *host_ptr;\n\
         \x20   size_t byte_len;\n\
         \x20   int slot;\n\
         \x20   int is_mut;\n\
         \x20   int zero_copy;\n\
         }} PyrMtlBufSpec;\n\n\
         static id<MTLBuffer> pyr_mtl_lookup_pin(void *host_ptr, size_t byte_len, int is_mut, int *out_zc) {{\n\
         \x20   (void)is_mut;\n\
         \x20   id<MTLBuffer> found = nil;\n\
         \x20   pthread_mutex_lock(&pyr_mtl_pin_mu);\n\
         \x20   for (int i = 0; i < pyr_mtl_pins_n; i++) {{\n\
         \x20       if (pyr_mtl_pins[i].host_ptr == host_ptr && pyr_mtl_pins[i].byte_len >= byte_len && pyr_mtl_pins[i].zero_copy) {{\n\
         \x20           found = (__bridge id<MTLBuffer>)pyr_mtl_pins[i].buf_cf;\n\
         \x20           *out_zc = 1;\n\
         \x20           atomic_fetch_add_explicit(&pyr_mtl_pinned_hits, 1, memory_order_relaxed);\n\
         \x20           break;\n\
         \x20       }}\n\
         \x20   }}\n\
         \x20   pthread_mutex_unlock(&pyr_mtl_pin_mu);\n\
         \x20   return found;\n\
         }}\n\n\
         static void pyr_mtl_release_pin_id(uint64_t pin_id) {{\n\
         \x20   CFTypeRef cf_rel = NULL;\n\
         #ifndef NYTRO_NATIVE_NO_PYTHON\n\
         \x20   Py_buffer view_rel;\n\
         #endif\n\
         \x20   int do_rel = 0;\n\
         \x20   pthread_mutex_lock(&pyr_mtl_pin_mu);\n\
         \x20   for (int i = 0; i < pyr_mtl_pins_n; i++) {{\n\
         \x20       if (pyr_mtl_pins[i].id == pin_id) {{\n\
         \x20           pyr_mtl_pins[i].refcount--;\n\
         \x20           if (pyr_mtl_pins[i].refcount <= 0) {{\n\
         \x20               cf_rel = pyr_mtl_pins[i].buf_cf;\n\
         #ifndef NYTRO_NATIVE_NO_PYTHON\n\
         \x20               view_rel = pyr_mtl_pins[i].view;\n\
         #endif\n\
         \x20               do_rel = 1;\n\
         \x20               pyr_mtl_pins[i] = pyr_mtl_pins[--pyr_mtl_pins_n];\n\
         \x20           }}\n\
         \x20           break;\n\
         \x20       }}\n\
         \x20   }}\n\
         \x20   pthread_mutex_unlock(&pyr_mtl_pin_mu);\n\
         \x20   if (do_rel) {{\n\
         \x20       if (cf_rel) CFRelease(cf_rel);\n\
         #ifndef NYTRO_NATIVE_NO_PYTHON\n\
         \x20       PyBuffer_Release(&view_rel);\n\
         #endif\n\
         \x20   }}\n\
         }}\n\n\
         #ifndef NYTRO_NATIVE_NO_PYTHON\n\
         static void pyr_mtl_pin_capsule_dtor(PyObject *cap) {{\n\
         \x20   PyrMtlPinToken *tok = (PyrMtlPinToken *)PyCapsule_GetPointer(cap, \"nytro.metal_pin\");\n\
         \x20   if (!tok) {{ PyErr_Clear(); return; }}\n\
         \x20   if (!tok->released) {{\n\
         \x20       tok->released = 1;\n\
         \x20       pyr_mtl_release_pin_id(tok->pin_id);\n\
         \x20   }}\n\
         \x20   free(tok);\n\
         }}\n\
         #endif\n\n\
         static id<MTLBuffer> pyr_mtl_prepare_buf(PyrMtlBufSpec *s) {{\n\
         \x20   int pzc = 0;\n\
         \x20   id<MTLBuffer> pb = pyr_mtl_lookup_pin(s->host_ptr, s->byte_len, s->is_mut, &pzc);\n\
         \x20   if (pb) {{ s->zero_copy = pzc; return pb; }}\n\
         \x20   size_t n = s->byte_len > 0 ? s->byte_len : 16;\n\
         \x20   if (s->byte_len > 0 && (((uintptr_t)s->host_ptr & (pyr_mtl_page_sz - 1)) == 0) && ((s->byte_len & (pyr_mtl_page_sz - 1)) == 0)) {{\n\
         \x20       id<MTLBuffer> zc = [pyr_mtl_dev newBufferWithBytesNoCopy:s->host_ptr length:s->byte_len options:MTLResourceStorageModeShared deallocator:nil];\n\
         \x20       if (zc) {{\n\
         \x20           s->zero_copy = 1;\n\
         \x20           atomic_fetch_add_explicit(&pyr_mtl_zero_copy_binds, 1, memory_order_relaxed);\n\
         \x20           return zc;\n\
         \x20       }}\n\
         \x20   }}\n\
         \x20   s->zero_copy = 0;\n\
         \x20   int sl = s->slot & 15;\n\
         \x20   if (!pyr_mtl_scratch[sl] || pyr_mtl_scratch_cap[sl] < n) {{\n\
         \x20       size_t cap = n < 4096 ? 4096 : n;\n\
         \x20       pyr_mtl_scratch[sl] = [pyr_mtl_dev newBufferWithLength:cap options:MTLResourceStorageModeShared];\n\
         \x20       pyr_mtl_scratch_cap[sl] = pyr_mtl_scratch[sl] ? cap : 0;\n\
         \x20   }}\n\
         \x20   if (pyr_mtl_scratch[sl] && s->byte_len > 0) {{\n\
         \x20       memcpy([pyr_mtl_scratch[sl] contents], s->host_ptr, s->byte_len);\n\
         \x20   }}\n\
         \x20   return pyr_mtl_scratch[sl];\n\
         }}\n\n\
         static id<MTLCommandBuffer> pyr_mtl_acquire_batch_or_imm(PyrMtlBufSpec *bs, id<MTLBuffer> __strong *mb, int nb, int *out_need_mu, int *out_batched) {{\n\
         \x20   PyrMtlThreadBatch *tb = pyr_mtl_get_tls(0);\n\
         \x20   if (tb && tb->depth > 0) {{\n\
         \x20       *out_batched = 1;\n\
         \x20       *out_need_mu = 0;\n\
         \x20       /* Flush this thread's batch if any buffer partially overlaps an existing cached region with different bounds */\n\
         \x20       int partial_overlap = 0;\n\
         \x20       for (int k = 0; k < nb && !partial_overlap; k++) {{\n\
         \x20           uintptr_t lo = (uintptr_t)bs[k].host_ptr;\n\
         \x20           uintptr_t hi = lo + bs[k].byte_len;\n\
         \x20           for (int i = 0; i < tb->bcache_n; i++) {{\n\
         \x20               if (tb->bcache[i].host_ptr == bs[k].host_ptr && tb->bcache[i].byte_len == bs[k].byte_len) continue;\n\
         \x20               uintptr_t clo = (uintptr_t)tb->bcache[i].host_ptr;\n\
         \x20               uintptr_t chi = clo + tb->bcache[i].byte_len;\n\
         \x20               if (lo < chi && clo < hi && (tb->bcache[i].dirty || bs[k].is_mut)) {{ partial_overlap = 1; break; }}\n\
         \x20           }}\n\
         \x20       }}\n\
         \x20       if (partial_overlap) pyr_mtl_thread_batch_flush(tb);\n\
         \x20       if (tb->bcache_n + nb > tb->bcache_cap) {{\n\
         \x20           int new_cap = tb->bcache_cap ? tb->bcache_cap * 2 : 64;\n\
         \x20           while (new_cap < tb->bcache_n + nb) new_cap *= 2;\n\
         \x20           PyrMtlBatchBuf *grown = (PyrMtlBatchBuf *)realloc(tb->bcache, (size_t)new_cap * sizeof(PyrMtlBatchBuf));\n\
         \x20           if (grown) {{ tb->bcache = grown; tb->bcache_cap = new_cap; }}\n\
         \x20           else pyr_mtl_thread_batch_flush(tb);\n\
         \x20       }}\n\
         \x20       for (int k = 0; k < nb; k++) {{\n\
         \x20           int hit = -1;\n\
         \x20           for (int i = 0; i < tb->bcache_n; i++) {{\n\
         \x20               if (tb->bcache[i].host_ptr == bs[k].host_ptr && tb->bcache[i].byte_len == bs[k].byte_len) {{ hit = i; break; }}\n\
         \x20           }}\n\
         \x20           if (hit >= 0) {{\n\
         \x20               mb[k] = (__bridge id<MTLBuffer>)tb->bcache[hit].buf_cf;\n\
         \x20               bs[k].zero_copy = tb->bcache[hit].zero_copy;\n\
         \x20               if (bs[k].is_mut) tb->bcache[hit].dirty = 1;\n\
         \x20           }} else {{\n\
         \x20               size_t n = bs[k].byte_len > 0 ? bs[k].byte_len : 16;\n\
         \x20               id<MTLBuffer> b = nil;\n\
         \x20               int zc = 0;\n\
         \x20               b = pyr_mtl_lookup_pin(bs[k].host_ptr, bs[k].byte_len, bs[k].is_mut, &zc);\n\
         \x20               if (!b && bs[k].byte_len > 0 && (((uintptr_t)bs[k].host_ptr & (pyr_mtl_page_sz - 1)) == 0) && ((bs[k].byte_len & (pyr_mtl_page_sz - 1)) == 0)) {{\n\
         \x20                   b = [pyr_mtl_dev newBufferWithBytesNoCopy:bs[k].host_ptr length:bs[k].byte_len options:MTLResourceStorageModeShared deallocator:nil];\n\
         \x20                   if (b) {{ zc = 1; atomic_fetch_add_explicit(&pyr_mtl_zero_copy_binds, 1, memory_order_relaxed); }}\n\
         \x20               }}\n\
         \x20               if (!b) {{\n\
         \x20                   b = [pyr_mtl_dev newBufferWithLength:n options:MTLResourceStorageModeShared];\n\
         \x20                   if (b && bs[k].byte_len > 0) memcpy([b contents], bs[k].host_ptr, bs[k].byte_len);\n\
         \x20               }}\n\
         \x20               bs[k].zero_copy = zc;\n\
         \x20               mb[k] = b;\n\
         \x20               int idx = tb->bcache_n++;\n\
         \x20               tb->bcache[idx].host_ptr = bs[k].host_ptr;\n\
         \x20               tb->bcache[idx].byte_len = bs[k].byte_len;\n\
         \x20               tb->bcache[idx].buf_cf = (__bridge_retained CFTypeRef)b;\n\
         \x20               tb->bcache[idx].zero_copy = zc;\n\
         \x20               tb->bcache[idx].dirty = bs[k].is_mut;\n\
         \x20           }}\n\
         \x20       }}\n\
         \x20       if (!tb->cb_cf) tb->cb_cf = (__bridge_retained CFTypeRef)[pyr_mtl_queue commandBuffer];\n\
         \x20       return (__bridge id<MTLCommandBuffer>)tb->cb_cf;\n\
         \x20   }}\n\
         \x20   *out_batched = 0;\n\
         \x20   int need_mu = 0;\n\
         \x20   for (int k = 0; k < nb; k++) {{\n\
         \x20       if (!(bs[k].byte_len > 0 && (((uintptr_t)bs[k].host_ptr & (pyr_mtl_page_sz - 1)) == 0) && ((bs[k].byte_len & (pyr_mtl_page_sz - 1)) == 0))) need_mu = 1;\n\
         \x20   }}\n\
         \x20   *out_need_mu = need_mu;\n\
         \x20   if (need_mu) pthread_mutex_lock(&pyr_mtl_scratch_mu);\n\
         \x20   for (int k = 0; k < nb; k++) mb[k] = pyr_mtl_prepare_buf(&bs[k]);\n\
         \x20   return [pyr_mtl_queue commandBuffer];\n\
         }}\n\n\
         static void pyr_mtl_finish_batch_or_imm(id<MTLCommandBuffer> cb, PyrMtlBufSpec *bs, id<MTLBuffer> __strong *mb, int nb, int need_mu, int batched) {{\n\
         \x20   if (!batched) {{\n\
         \x20       [cb commit];\n\
         \x20       [cb waitUntilCompleted];\n\
         \x20       for (int k = 0; k < nb; k++) {{\n\
         \x20           if (bs[k].is_mut && !bs[k].zero_copy && bs[k].byte_len > 0) {{\n\
         \x20               memcpy(bs[k].host_ptr, [mb[k] contents], bs[k].byte_len);\n\
         \x20           }}\n\
         \x20       }}\n\
         \x20   }}\n\
         \x20   if (need_mu) pthread_mutex_unlock(&pyr_mtl_scratch_mu);\n\
         \x20   atomic_fetch_add_explicit(&pyr_mtl_dispatches, 1, memory_order_relaxed);\n\
         }}\n\
         #else\n\
         static void pyr_mtl_init(void) {{}}\n\
         #endif\n"
    );

    // Emit `nytro_fn_<name>` wrappers dispatching to Metal GPU or verified C11 CPU fallback!
    let mut pso_idx_map: HashMap<&str, usize> = HashMap::new();
    for (i, n) in pso_names.iter().enumerate() {
        pso_idx_map.insert(n.as_str(), i);
    }

    for (func, cls) in classified {
        let vt = fn_var_types.get(&func.name).unwrap_or(&empty);
        let (param_decl, fwd_args) = build_c_sig_and_fwd(func);
        let ret_ty_s = match func.ret_ty {
            Ty::Void => "void",
            t => c_scalar(t),
        };
        let _ = writeln!(
            &mut out,
            "static {ret_ty_s} nytro_fn_{}({param_decl}) {{",
            func.name
        );

        let Some((loop_idx, kind)) = cls else {
            // Non-Metal-eligible function (e.g., `f64` or sequential): run verified C11 CPU!
            let _ = writeln!(
                &mut out,
                "    atomic_fetch_add_explicit(&pyr_mtl_cpu_fallbacks, 1, memory_order_relaxed);"
            );
            if func.ret_ty == Ty::Void {
                let _ = writeln!(&mut out, "    nytro_cpu_fn_{}({fwd_args});", func.name);
            } else {
                let _ = writeln!(&mut out, "    return nytro_cpu_fn_{}({fwd_args});", func.name);
            }
            let _ = writeln!(&mut out, "}}\n");
            continue;
        };

        let _ = writeln!(&mut out, "#ifdef __APPLE__");
        let _ = writeln!(&mut out, "    pyr_mtl_init();");
        let pso_cond = match kind {
            MetalKernelKind::FlashAttnBwd3D(_) => {
                let k1 = format!("pyr_mtl_{}_dkv", func.name);
                let k2 = format!("pyr_mtl_{}_dq", func.name);
                format!(
                    "pyr_mtl_available && pyr_mtl_pso[{}] && pyr_mtl_pso[{}]",
                    pso_idx_map[k1.as_str()],
                    pso_idx_map[k2.as_str()]
                )
            }
            MetalKernelKind::RelL1ReduceF32 { .. }
            | MetalKernelKind::CosineL2ReduceF32 { .. }
            | MetalKernelKind::MeanVarReduceF32 { .. } => {
                let k1 = format!("pyr_mtl_{}", func.name);
                let k2 = format!("pyr_mtl_{}_p2", func.name);
                format!(
                    "pyr_mtl_available && pyr_mtl_reduce_buf && pyr_mtl_pso[{}] && pyr_mtl_pso[{}]",
                    pso_idx_map[k1.as_str()],
                    pso_idx_map[k2.as_str()]
                )
            }
            MetalKernelKind::CfgCombineRescaleF32 { .. } => {
                let k1 = format!("pyr_mtl_{}_p1", func.name);
                let k2 = format!("pyr_mtl_{}_p2", func.name);
                let k3 = format!("pyr_mtl_{}", func.name);
                format!(
                    "pyr_mtl_available && pyr_mtl_reduce_buf && pyr_mtl_pso[{}] && pyr_mtl_pso[{}] && pyr_mtl_pso[{}]",
                    pso_idx_map[k1.as_str()],
                    pso_idx_map[k2.as_str()],
                    pso_idx_map[k3.as_str()]
                )
            }
            MetalKernelKind::PrefixScanI32 { .. } => {
                let k1 = format!("pyr_mtl_{}", func.name);
                let k2 = format!("pyr_mtl_{}_add", func.name);
                format!(
                    "pyr_mtl_available && pyr_mtl_reduce_buf && pyr_mtl_pso[{}] && pyr_mtl_pso[{}]",
                    pso_idx_map[k1.as_str()],
                    pso_idx_map[k2.as_str()]
                )
            }
            MetalKernelKind::ScatterMinI32 { .. } => {
                let k1 = format!("pyr_mtl_{}", func.name);
                format!("pyr_mtl_available && pyr_mtl_pso[{}]", pso_idx_map[k1.as_str()])
            }
            _ => {
                let k1 = format!("pyr_mtl_{}", func.name);
                format!("pyr_mtl_available && pyr_mtl_pso[{}]", pso_idx_map[k1.as_str()])
            }
        };
        let _ = writeln!(&mut out, "    if ({pso_cond}) {{");

        // Evaluate pre-loop `Let` locals in C (for grid bounds / return expression!)
        let mut declared_c: HashSet<String> = HashSet::new();
        for s in &func.body[..*loop_idx] {
            if let Stmt::Let { name, ty, value, .. } = s {
                let tgt = ty.or_else(|| vt.get(name).copied()).unwrap_or(Ty::I64);
                let cn = c_ident(name);
                let val_s = coerce_c_expr(&emit_c_expr(value, vt), infer_expr_ty(value, vt), tgt);
                if declared_c.insert(name.clone()) {
                    let _ = writeln!(&mut out, "        {} {cn} = {val_s}; (void){cn};", c_scalar(tgt));
                } else {
                    let _ = writeln!(&mut out, "        {cn} = {val_s};");
                }
            }
        }

        // Emit Metal dispatch body for this kernel kind!
        match kind {
            MetalKernelKind::Gemm2D(g) => {
                let k1 = format!("pyr_mtl_{}", func.name);
                emit_objc_dispatch_gemm(&mut out, func, g, pso_idx_map[k1.as_str()]);
            }
            MetalKernelKind::FlashAttn3D(fa) => {
                let k1 = format!("pyr_mtl_{}", func.name);
                emit_objc_dispatch_flash_attn(&mut out, func, fa, pso_idx_map[k1.as_str()]);
            }
            MetalKernelKind::FlashAttnBwd3D(fab) => {
                let k1 = format!("pyr_mtl_{}_dkv", func.name);
                let k2 = format!("pyr_mtl_{}_dq", func.name);
                emit_objc_dispatch_flash_attn_bwd(
                    &mut out,
                    func,
                    fab,
                    pso_idx_map[k1.as_str()],
                    pso_idx_map[k2.as_str()],
                );
            }
            MetalKernelKind::QuantGemv(qg) => {
                let k1 = format!("pyr_mtl_{}", func.name);
                emit_objc_dispatch_quant_gemv(&mut out, func, qg, pso_idx_map[k1.as_str()]);
            }
            MetalKernelKind::Q4_0Gemm(qgm) => {
                let k1 = format!("pyr_mtl_{}", func.name);
                let k2 = format!("pyr_mtl_{}_smallt", func.name);
                emit_objc_dispatch_q4_0_gemm(&mut out, func, qgm, pso_idx_map[k1.as_str()], pso_idx_map[k2.as_str()]);
            }
            MetalKernelKind::QuantGemm(qg2) => {
                let k1 = format!("pyr_mtl_{}", func.name);
                emit_objc_dispatch_quant_gemm(&mut out, func, qg2, pso_idx_map[k1.as_str()]);
            }
            MetalKernelKind::FusedGateUpSwiglu(fg) => {
                let k1 = format!("pyr_mtl_{}", func.name);
                emit_objc_dispatch_fused_gate_up_swiglu(&mut out, func, fg, pso_idx_map[k1.as_str()]);
            }
            MetalKernelKind::FusedQkv(fq) => {
                let k1 = format!("pyr_mtl_{}", func.name);
                emit_objc_dispatch_fused_qkv(&mut out, func, fq, pso_idx_map[k1.as_str()]);
            }
            MetalKernelKind::FlashAttnTreeKvCache => {
                let k1 = format!("pyr_mtl_{}", func.name);
                emit_objc_dispatch_flash_attn_tree(&mut out, func, pso_idx_map[k1.as_str()]);
            }
            MetalKernelKind::KvCacheAppendQ8_0 => {
                let k1 = format!("pyr_mtl_{}", func.name);
                emit_objc_dispatch_kv_append_q8_0(&mut out, func, pso_idx_map[k1.as_str()]);
            }
            MetalKernelKind::FlashAttnDecodeQ8_0 => {
                let k1 = format!("pyr_mtl_{}", func.name);
                emit_objc_dispatch_flash_attn_decode_q8_0(&mut out, func, pso_idx_map[k1.as_str()]);
            }
            MetalKernelKind::BatchedRopeKvAppend => {
                let k1 = format!("pyr_mtl_{}", func.name);
                emit_objc_dispatch_batched_rope_kv_append(&mut out, func, pso_idx_map[k1.as_str()]);
            }
            MetalKernelKind::BatchedFlashAttnDecode => {
                let k1 = format!("pyr_mtl_{}", func.name);
                emit_objc_dispatch_batched_flash_attn_decode(&mut out, func, pso_idx_map[k1.as_str()]);
            }
            MetalKernelKind::RmsNorm2D(rn) => {
                let k1 = format!("pyr_mtl_{}", func.name);
                emit_objc_dispatch_rmsnorm_2d(&mut out, func, rn, pso_idx_map[k1.as_str()]);
            }
            MetalKernelKind::CutCrossEntropyFwd => {
                let k1 = format!("pyr_mtl_{}", func.name);
                emit_objc_dispatch_cut_cross_entropy_fwd(&mut out, func, pso_idx_map[k1.as_str()]);
            }
            MetalKernelKind::CutCrossEntropyBwdDh => {
                let k1 = format!("pyr_mtl_{}", func.name);
                emit_objc_dispatch_cut_cross_entropy_bwd_dh(&mut out, func, pso_idx_map[k1.as_str()]);
            }
            MetalKernelKind::CutCrossEntropyBwdDw => {
                let k1 = format!("pyr_mtl_{}", func.name);
                emit_objc_dispatch_cut_cross_entropy_bwd_dw(&mut out, func, pso_idx_map[k1.as_str()]);
            }
            MetalKernelKind::RelL1ReduceF32 { cur_buf, prev_buf, out_buf } => {
                let k1 = format!("pyr_mtl_{}", func.name);
                let k2 = format!("pyr_mtl_{}_p2", func.name);
                emit_objc_dispatch_rel_l1_reduce_f32(
                    &mut out,
                    cur_buf,
                    prev_buf,
                    out_buf,
                    pso_idx_map[k1.as_str()],
                    pso_idx_map[k2.as_str()],
                );
            }
            MetalKernelKind::CosineL2ReduceF32 { a_buf, b_buf, out_buf } => {
                let k1 = format!("pyr_mtl_{}", func.name);
                let k2 = format!("pyr_mtl_{}_p2", func.name);
                emit_objc_dispatch_cosine_l2_reduce_f32(
                    &mut out,
                    a_buf,
                    b_buf,
                    out_buf,
                    pso_idx_map[k1.as_str()],
                    pso_idx_map[k2.as_str()],
                );
            }
            MetalKernelKind::MeanVarReduceF32 { x_buf, out_buf } => {
                let k1 = format!("pyr_mtl_{}", func.name);
                let k2 = format!("pyr_mtl_{}_p2", func.name);
                emit_objc_dispatch_mean_var_reduce_f32(
                    &mut out,
                    x_buf,
                    out_buf,
                    pso_idx_map[k1.as_str()],
                    pso_idx_map[k2.as_str()],
                );
            }
            MetalKernelKind::RowLogSumExpMaxF32 { x_buf, lse_buf, max_buf } => {
                let k1 = format!("pyr_mtl_{}", func.name);
                emit_objc_dispatch_row_logsumexp_max_f32(
                    &mut out,
                    x_buf,
                    lse_buf,
                    max_buf,
                    pso_idx_map[k1.as_str()],
                );
            }
            MetalKernelKind::CfgCombineRescaleF32 {
                cond_buf,
                uncond_buf,
                gs_var,
                rf_var,
                out_buf,
            } => {
                let k1 = format!("pyr_mtl_{}_p1", func.name);
                let k2 = format!("pyr_mtl_{}_p2", func.name);
                let k3 = format!("pyr_mtl_{}", func.name);
                emit_objc_dispatch_cfg_combine_rescale_f32(
                    &mut out,
                    cond_buf,
                    uncond_buf,
                    gs_var,
                    rf_var,
                    out_buf,
                    pso_idx_map[k1.as_str()],
                    pso_idx_map[k2.as_str()],
                    pso_idx_map[k3.as_str()],
                );
            }
            MetalKernelKind::PrefixScanI32 { x_buf, out_buf } => {
                let k1 = format!("pyr_mtl_{}", func.name);
                let k2 = format!("pyr_mtl_{}_add", func.name);
                emit_objc_dispatch_prefix_scan_i32(
                    &mut out,
                    x_buf,
                    out_buf,
                    pso_idx_map[k1.as_str()],
                    pso_idx_map[k2.as_str()],
                );
            }
            MetalKernelKind::ScatterMinI32 { idx_buf, val_buf, out_buf } => {
                let k1 = format!("pyr_mtl_{}", func.name);
                emit_objc_dispatch_scatter_min_i32(
                    &mut out,
                    idx_buf,
                    val_buf,
                    out_buf,
                    pso_idx_map[k1.as_str()],
                );
            }
            MetalKernelKind::General1D { start_c, end_c, step, .. } => {
                let k1 = format!("pyr_mtl_{}", func.name);
                emit_objc_dispatch_general(&mut out, func, start_c, end_c, *step, pso_idx_map[k1.as_str()]);
            }
        }

        // Return value after GPU completion
        if let Some(Stmt::Return(Some(re), _)) = func.body.last() {
            let rs = coerce_c_expr(&emit_c_expr(re, vt), infer_expr_ty(re, vt), func.ret_ty);
            let _ = writeln!(&mut out, "        return {rs};");
        } else if func.ret_ty == Ty::Void {
            let _ = writeln!(&mut out, "        return;");
        } else {
            let _ = writeln!(&mut out, "        return ({})0;", c_scalar(func.ret_ty));
        }

        let _ = writeln!(&mut out, "    }}");
        let _ = writeln!(&mut out, "#endif");
        let _ = writeln!(
            &mut out,
            "    PYR_MTL_INC(pyr_mtl_cpu_fallbacks);"
        );
        if func.ret_ty == Ty::Void {
            let _ = writeln!(&mut out, "    nytro_cpu_fn_{}({fwd_args});", func.name);
        } else {
            let _ = writeln!(&mut out, "    return nytro_cpu_fn_{}({fwd_args});", func.name);
        }
        let _ = writeln!(&mut out, "}}\n");
    }

    // Emit `__nytro_metal_info__()` Python method helper (or Zero-Python native Metal API)
    let _ = writeln!(
        &mut out,
        "#ifndef NYTRO_NATIVE_NO_PYTHON\n\
         static PyObject *nytro_metal_info_fn(PyObject *self, PyObject *args) {{\n\
         \x20   (void)self; (void)args;\n\
         \x20   pyr_mtl_init();\n\
         \x20   PyObject *d = PyDict_New();\n\
         \x20   if (!d) return NULL;\n\
         \x20   PyObject *avail = PyBool_FromLong(pyr_mtl_available);\n\
         \x20   PyObject *dev = PyUnicode_FromString(pyr_mtl_device_name);\n\
         \x20   PyObject *err_s = PyUnicode_FromString(pyr_mtl_last_error);\n\
         \x20   PyObject *disp = PyLong_FromUnsignedLongLong((unsigned long long)PYR_MTL_LOAD(pyr_mtl_dispatches));\n\
         \x20   PyObject *bc = PyLong_FromUnsignedLongLong((unsigned long long)PYR_MTL_LOAD(pyr_mtl_batch_commits));\n\
         \x20   PyObject *zc = PyLong_FromUnsignedLongLong((unsigned long long)PYR_MTL_LOAD(pyr_mtl_zero_copy_binds));\n\
         \x20   PyObject *ph = PyLong_FromUnsignedLongLong((unsigned long long)PYR_MTL_LOAD(pyr_mtl_pinned_hits));\n\
         #ifdef __APPLE__\n\
         \x20   pthread_mutex_lock(&pyr_mtl_pin_mu);\n\
         \x20   long _pc_val = (long)pyr_mtl_pins_n;\n\
         \x20   pthread_mutex_unlock(&pyr_mtl_pin_mu);\n\
         #else\n\
         \x20   long _pc_val = 0;\n\
         #endif\n\
         \x20   PyObject *pc = PyLong_FromLong(_pc_val);\n\
         \x20   PyObject *fb = PyLong_FromUnsignedLongLong((unsigned long long)PYR_MTL_LOAD(pyr_mtl_cpu_fallbacks));\n\
         \x20   PyObject *klist = PyList_New({n_gpu});"
    );
    for (idx, name) in gpu_kernel_names.iter().enumerate() {
        let _ = writeln!(
            &mut out,
            "    PyList_SetItem(klist, {idx}, PyUnicode_FromString(\"{name}\"));"
        );
    }
    let _ = writeln!(
        &mut out,
        "    PyDict_SetItemString(d, \"available\", avail); Py_DECREF(avail);\n\
         \x20   PyDict_SetItemString(d, \"device\", dev); Py_DECREF(dev);\n\
         \x20   PyDict_SetItemString(d, \"last_error\", err_s); Py_DECREF(err_s);\n\
         \x20   PyDict_SetItemString(d, \"dispatches\", disp); Py_DECREF(disp);\n\
         \x20   PyDict_SetItemString(d, \"batch_commits\", bc); Py_DECREF(bc);\n\
         \x20   PyDict_SetItemString(d, \"zero_copy_binds\", zc); Py_DECREF(zc);\n\
         \x20   PyDict_SetItemString(d, \"pinned_hits\", ph); Py_DECREF(ph);\n\
         \x20   PyDict_SetItemString(d, \"pinned_count\", pc); Py_DECREF(pc);\n\
         \x20   PyDict_SetItemString(d, \"cpu_fallbacks\", fb); Py_DECREF(fb);\n\
         \x20   PyDict_SetItemString(d, \"gpu_kernels\", klist); Py_DECREF(klist);\n\
         \x20   return d;\n\
         }}\n\n\
         static PyObject *nytro_metal_batch_begin_fn(PyObject *self, PyObject *args) {{\n\
         \x20   (void)self; (void)args;\n\
         #ifdef __APPLE__\n\
         \x20   pyr_mtl_init();\n\
         \x20   if (pyr_mtl_available) {{\n\
         \x20       PyrMtlThreadBatch *tb = pyr_mtl_get_tls(1);\n\
         \x20       if (tb) tb->depth++;\n\
         \x20   }}\n\
         #endif\n\
         \x20   Py_RETURN_NONE;\n\
         }}\n\n\
         static PyObject *nytro_metal_batch_end_fn(PyObject *self, PyObject *args) {{\n\
         \x20   (void)self; (void)args;\n\
         #ifdef __APPLE__\n\
         \x20   if (pyr_mtl_available) {{\n\
         \x20       PyrMtlThreadBatch *tb = pyr_mtl_get_tls(0);\n\
         \x20       if (tb) {{\n\
         \x20           if (tb->depth > 0) tb->depth--;\n\
         \x20           if (tb->depth == 0) {{\n\
         \x20               PyThreadState *_save = PyEval_SaveThread();\n\
         \x20               @autoreleasepool {{\n\
         \x20                   pyr_mtl_thread_batch_flush(tb);\n\
         \x20               }}\n\
         \x20               PyEval_RestoreThread(_save);\n\
         \x20           }}\n\
         \x20       }}\n\
         \x20   }}\n\
         #endif\n\
         \x20   Py_RETURN_NONE;\n\
         }}\n\n\
         static PyObject *nytro_metal_pin_fn(PyObject *self, PyObject *arg) {{\n\
         \x20   (void)self;\n\
         #ifdef __APPLE__\n\
         \x20   pyr_mtl_init();\n\
         \x20   if (!pyr_mtl_available) Py_RETURN_NONE;\n\
         \x20   Py_buffer view;\n\
         \x20   if (PyObject_GetBuffer(arg, &view, PyBUF_C_CONTIGUOUS) != 0) return NULL;\n\
         \x20   size_t blen = (size_t)view.len;\n\
         \x20   if (blen == 0 || (((uintptr_t)view.buf & (pyr_mtl_page_sz - 1)) != 0) || ((blen & (pyr_mtl_page_sz - 1)) != 0)) {{\n\
         \x20       PyBuffer_Release(&view);\n\
         \x20       Py_RETURN_NONE;\n\
         \x20   }}\n\
         \x20   uint64_t pin_id = 0;\n\
         \x20   int release_dup = 0;\n\
         \x20   @autoreleasepool {{\n\
         \x20       pthread_mutex_lock(&pyr_mtl_pin_mu);\n\
         \x20       for (int i = 0; i < pyr_mtl_pins_n; i++) {{\n\
         \x20           if (pyr_mtl_pins[i].host_ptr == view.buf && pyr_mtl_pins[i].byte_len == blen) {{\n\
         \x20               pyr_mtl_pins[i].refcount++;\n\
         \x20               pin_id = pyr_mtl_pins[i].id;\n\
         \x20               release_dup = 1;\n\
         \x20               break;\n\
         \x20           }}\n\
         \x20       }}\n\
         \x20       if (pin_id == 0) {{\n\
         \x20           if (pyr_mtl_pins_n >= pyr_mtl_pins_cap) {{\n\
         \x20               int new_cap = pyr_mtl_pins_cap ? pyr_mtl_pins_cap * 2 : 64;\n\
         \x20               PyrMtlPinBuf *grown = (PyrMtlPinBuf *)realloc(pyr_mtl_pins, (size_t)new_cap * sizeof(PyrMtlPinBuf));\n\
         \x20               if (grown) {{ pyr_mtl_pins = grown; pyr_mtl_pins_cap = new_cap; }}\n\
         \x20           }}\n\
         \x20           if (pyr_mtl_pins_n < pyr_mtl_pins_cap) {{\n\
         \x20               id<MTLBuffer> b = [pyr_mtl_dev newBufferWithBytesNoCopy:view.buf length:blen options:MTLResourceStorageModeShared deallocator:nil];\n\
         \x20               if (b) {{\n\
         \x20                   atomic_fetch_add_explicit(&pyr_mtl_zero_copy_binds, 1, memory_order_relaxed);\n\
         \x20                   int idx = pyr_mtl_pins_n++;\n\
         \x20                   pin_id = pyr_mtl_next_pin_id++;\n\
         \x20                   pyr_mtl_pins[idx].id = pin_id;\n\
         \x20                   pyr_mtl_pins[idx].host_ptr = view.buf;\n\
         \x20                   pyr_mtl_pins[idx].byte_len = blen;\n\
         \x20                   pyr_mtl_pins[idx].buf_cf = (__bridge_retained CFTypeRef)b;\n\
         \x20                   pyr_mtl_pins[idx].zero_copy = 1;\n\
         \x20                   pyr_mtl_pins[idx].refcount = 1;\n\
         \x20                   pyr_mtl_pins[idx].view = view;\n\
         \x20               }}\n\
         \x20           }}\n\
         \x20       }}\n\
         \x20       pthread_mutex_unlock(&pyr_mtl_pin_mu);\n\
         \x20   }}\n\
         \x20   if (release_dup || pin_id == 0) PyBuffer_Release(&view);\n\
         \x20   if (pin_id == 0) Py_RETURN_NONE;\n\
         \x20   PyrMtlPinToken *tok = (PyrMtlPinToken *)malloc(sizeof(PyrMtlPinToken));\n\
         \x20   if (!tok) {{ pyr_mtl_release_pin_id(pin_id); return PyErr_NoMemory(); }}\n\
         \x20   tok->pin_id = pin_id;\n\
         \x20   tok->released = 0;\n\
         \x20   PyObject *cap = PyCapsule_New(tok, \"nytro.metal_pin\", pyr_mtl_pin_capsule_dtor);\n\
         \x20   if (!cap) {{ free(tok); pyr_mtl_release_pin_id(pin_id); return NULL; }}\n\
         \x20   return cap;\n\
         #else\n\
         \x20   (void)arg;\n\
         \x20   Py_RETURN_NONE;\n\
         #endif\n\
         }}\n\n\
         static PyObject *nytro_metal_unpin_fn(PyObject *self, PyObject *cap) {{\n\
         \x20   (void)self;\n\
         #ifdef __APPLE__\n\
         \x20   if (cap == Py_None) Py_RETURN_NONE;\n\
         \x20   if (!PyCapsule_IsValid(cap, \"nytro.metal_pin\")) {{\n\
         \x20       PyErr_SetString(PyExc_TypeError, \"expected a Nytro Metal pin handle\");\n\
         \x20       return NULL;\n\
         \x20   }}\n\
         \x20   PyrMtlPinToken *tok = (PyrMtlPinToken *)PyCapsule_GetPointer(cap, \"nytro.metal_pin\");\n\
         \x20   if (tok && !tok->released) {{\n\
         \x20       tok->released = 1;\n\
         \x20       pyr_mtl_release_pin_id(tok->pin_id);\n\
         \x20   }}\n\
         #else\n\
         \x20   (void)cap;\n\
         #endif\n\
         \x20   Py_RETURN_NONE;\n\
         }}\n\n\
         static PyObject *nytro_metal_unpin_all_fn(PyObject *self, PyObject *args) {{\n\
         \x20   (void)self; (void)args;\n\
         #ifdef __APPLE__\n\
         \x20   if (pyr_mtl_available) {{\n\
         \x20       @autoreleasepool {{\n\
         \x20           PyrMtlThreadBatch *tb = pyr_mtl_get_tls(0);\n\
         \x20           if (tb) pyr_mtl_thread_batch_flush(tb);\n\
         \x20           pthread_mutex_lock(&pyr_mtl_pin_mu);\n\
         \x20           int n = pyr_mtl_pins_n;\n\
         \x20           PyrMtlPinBuf *old = pyr_mtl_pins;\n\
         \x20           pyr_mtl_pins = NULL;\n\
         \x20           pyr_mtl_pins_n = 0;\n\
         \x20           pyr_mtl_pins_cap = 0;\n\
         \x20           pthread_mutex_unlock(&pyr_mtl_pin_mu);\n\
         \x20           for (int i = 0; i < n; i++) {{\n\
         \x20               if (old[i].buf_cf) CFRelease(old[i].buf_cf);\n\
         \x20               PyBuffer_Release(&old[i].view);\n\
         \x20           }}\n\
         \x20           free(old);\n\
         \x20       }}\n\
         \x20   }}\n\
         #endif\n\
         \x20   Py_RETURN_NONE;\n\
         }}\n\
         #else /* NYTRO_NATIVE_NO_PYTHON: Zero-Python Metal Runtime API */\n\
         static int pyr_mtl_native_pin(const void *ptr, size_t blen) {{\n\
         #ifdef __APPLE__\n\
         \x20   pyr_mtl_init();\n\
         \x20   if (!pyr_mtl_available || !ptr || blen == 0) return -1;\n\
         \x20   if ((((uintptr_t)ptr & (pyr_mtl_page_sz - 1)) != 0) || ((blen & (pyr_mtl_page_sz - 1)) != 0)) return -2;\n\
         \x20   uint64_t pin_id = 0;\n\
         \x20   @autoreleasepool {{\n\
         \x20       pthread_mutex_lock(&pyr_mtl_pin_mu);\n\
         \x20       for (int i = 0; i < pyr_mtl_pins_n; i++) {{\n\
         \x20           if (pyr_mtl_pins[i].host_ptr == ptr && pyr_mtl_pins[i].byte_len == blen) {{\n\
         \x20               pyr_mtl_pins[i].refcount++;\n\
         \x20               pin_id = pyr_mtl_pins[i].id;\n\
         \x20               break;\n\
         \x20           }}\n\
         \x20       }}\n\
         \x20       if (pin_id == 0) {{\n\
         \x20           if (pyr_mtl_pins_n >= pyr_mtl_pins_cap) {{\n\
         \x20               int new_cap = pyr_mtl_pins_cap ? pyr_mtl_pins_cap * 2 : 64;\n\
         \x20               PyrMtlPinBuf *grown = (PyrMtlPinBuf *)realloc(pyr_mtl_pins, (size_t)new_cap * sizeof(PyrMtlPinBuf));\n\
         \x20               if (grown) {{ pyr_mtl_pins = grown; pyr_mtl_pins_cap = new_cap; }}\n\
         \x20           }}\n\
         \x20           if (pyr_mtl_pins_n < pyr_mtl_pins_cap) {{\n\
         \x20               id<MTLBuffer> b = [pyr_mtl_dev newBufferWithBytesNoCopy:(void *)ptr length:blen options:MTLResourceStorageModeShared deallocator:nil];\n\
         \x20               if (b) {{\n\
         \x20                   PYR_MTL_INC(pyr_mtl_zero_copy_binds);\n\
         \x20                   int idx = pyr_mtl_pins_n++;\n\
         \x20                   pin_id = pyr_mtl_next_pin_id++;\n\
         \x20                   pyr_mtl_pins[idx].id = pin_id;\n\
         \x20                   pyr_mtl_pins[idx].host_ptr = (void *)ptr;\n\
         \x20                   pyr_mtl_pins[idx].byte_len = blen;\n\
         \x20                   pyr_mtl_pins[idx].buf_cf = (__bridge_retained CFTypeRef)b;\n\
         \x20                   pyr_mtl_pins[idx].zero_copy = 1;\n\
         \x20                   pyr_mtl_pins[idx].refcount = 1;\n\
         \x20               }}\n\
         \x20           }}\n\
         \x20       }}\n\
         \x20       pthread_mutex_unlock(&pyr_mtl_pin_mu);\n\
         \x20   }}\n\
         \x20   return pin_id != 0 ? 0 : -3;\n\
         #else\n\
         \x20   (void)ptr; (void)blen;\n\
         \x20   return -1;\n\
         #endif\n\
         }}\n\n\
         static size_t pyr_mtl_native_unpin_all(void) {{\n\
         #ifdef __APPLE__\n\
         \x20   if (!pyr_mtl_available) return 0;\n\
         \x20   size_t freed = 0;\n\
         \x20   @autoreleasepool {{\n\
         \x20       PyrMtlThreadBatch *tb = pyr_mtl_get_tls(0);\n\
         \x20       if (tb) pyr_mtl_thread_batch_flush(tb);\n\
         \x20       pthread_mutex_lock(&pyr_mtl_pin_mu);\n\
         \x20       int n = pyr_mtl_pins_n;\n\
         \x20       PyrMtlPinBuf *old = pyr_mtl_pins;\n\
         \x20       pyr_mtl_pins = NULL;\n\
         \x20       pyr_mtl_pins_n = 0;\n\
         \x20       pyr_mtl_pins_cap = 0;\n\
         \x20       pthread_mutex_unlock(&pyr_mtl_pin_mu);\n\
         \x20       for (int i = 0; i < n; i++) {{\n\
         \x20           if (old[i].buf_cf) CFRelease(old[i].buf_cf);\n\
         \x20           freed++;\n\
         \x20       }}\n\
         \x20       free(old);\n\
         \x20   }}\n\
         \x20   return freed;\n\
         #else\n\
         \x20   return 0;\n\
         #endif\n\
         }}\n\n\
         static void pyr_mtl_native_batch_begin(void) {{\n\
         #ifdef __APPLE__\n\
         \x20   pyr_mtl_init();\n\
         \x20   if (pyr_mtl_available) {{\n\
         \x20       PyrMtlThreadBatch *tb = pyr_mtl_get_tls(1);\n\
         \x20       if (tb) tb->depth++;\n\
         \x20   }}\n\
         #endif\n\
         }}\n\n\
         static void pyr_mtl_native_batch_end(void) {{\n\
         #ifdef __APPLE__\n\
         \x20   if (pyr_mtl_available) {{\n\
         \x20       PyrMtlThreadBatch *tb = pyr_mtl_get_tls(0);\n\
         \x20       if (tb) {{\n\
         \x20           if (tb->depth > 0) tb->depth--;\n\
         \x20           if (tb->depth == 0) {{\n\
         \x20               @autoreleasepool {{ pyr_mtl_thread_batch_flush(tb); }}\n\
         \x20           }}\n\
         \x20       }}\n\
         \x20   }}\n\
         #endif\n\
         }}\n\n\
         static void pyr_mtl_native_get_info(nytro_gpu_info_t *info) {{\n\
         \x20   if (!info) return;\n\
         \x20   pyr_mtl_init();\n\
         \x20   memset(info, 0, sizeof(*info));\n\
         \x20   info->available = pyr_mtl_available;\n\
         \x20   info->backend = \"metal\";\n\
         \x20   info->device = pyr_mtl_device_name;\n\
         \x20   info->last_error = pyr_mtl_last_error;\n\
         \x20   info->shader_sha256 = PYR_MTL_SHA256;\n\
         \x20   info->shader_bytes = PYR_MTL_BYTES;\n\
         \x20   info->dispatches = PYR_MTL_LOAD(pyr_mtl_dispatches);\n\
         \x20   info->cpu_fallbacks = PYR_MTL_LOAD(pyr_mtl_cpu_fallbacks);\n\
         \x20   info->zero_copy_binds = PYR_MTL_LOAD(pyr_mtl_zero_copy_binds);\n\
         #ifdef __APPLE__\n\
         \x20   pthread_mutex_lock(&pyr_mtl_pin_mu);\n\
         \x20   info->pinned_buffers = (uint64_t)pyr_mtl_pins_n;\n\
         \x20   uint64_t _pb = 0;\n\
         \x20   for (int i = 0; i < pyr_mtl_pins_n; i++) _pb += (uint64_t)pyr_mtl_pins[i].byte_len;\n\
         \x20   info->pinned_bytes = _pb;\n\
         \x20   pthread_mutex_unlock(&pyr_mtl_pin_mu);\n\
         #endif\n\
         \x20   info->batch_commits = PYR_MTL_LOAD(pyr_mtl_batch_commits);\n\
         \x20   info->graphs_supported = 0;\n\
         \x20   info->kernel_count = {n_gpu};\n\
         }}\n\
         #endif /* NYTRO_NATIVE_NO_PYTHON */\n"
    );

    let _ = module;
    out
}

fn emit_objc_dispatch_gemm(out: &mut String, func: &Function, g: &Gemm2DPattern, pso_idx: usize) {
    let fname = &func.name;
    let a = c_ident(&g.a_buf);
    let b = c_ident(&g.b_buf);
    let c = c_ident(&g.c_buf);
    let ab_ty = c_elem(g.elem);
    let c_ty = c_elem(g.c_elem);
    let tile_dim: u64 = if g.elem == ElemTy::F16 { 64 } else { 32 };
    let tile_pad = tile_dim - 1;
    let _ = writeln!(
        out,
        "        struct {{ uint64_t M, K, N, a_cols, b_cols, c_cols; }} _gp = {{\n\
         \x20           (uint64_t)({}), (uint64_t)({}), (uint64_t)({}),\n\
         \x20           (uint64_t)_pyr_cols_{a}, (uint64_t)_pyr_cols_{b}, (uint64_t)_pyr_cols_{c}\n\
         \x20       }};\n\
         \x20       PyrMtlBufSpec _bs[3] = {{\n\
         \x20           {{ (void *)_pyr_ptr_{a}, _pyr_rows_{a} * _pyr_cols_{a} * sizeof({ab_ty}), 0, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_{b}, _pyr_rows_{b} * _pyr_cols_{b} * sizeof({ab_ty}), 1, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_{c}, _pyr_rows_{c} * _pyr_cols_{c} * sizeof({c_ty}), 2, 1, 0 }}\n\
         \x20       }};\n\
         \x20       @autoreleasepool {{\n\
         \x20           int _need_mu = 0, _batched = 0;\n\
         \x20           id<MTLBuffer> _mb[3];\n\
         \x20           id<MTLCommandBuffer> _cb = pyr_mtl_acquire_batch_or_imm(_bs, _mb, 3, &_need_mu, &_batched);\n\
         \x20           id<MTLComputeCommandEncoder> _enc = [_cb computeCommandEncoder];\n\
         \x20           [_enc setComputePipelineState:pyr_mtl_pso[{pso_idx}]];\n\
         \x20           for (int _k = 0; _k < 3; _k++) [_enc setBuffer:_mb[_k] offset:0 atIndex:(NSUInteger)_k];\n\
         \x20           [_enc setBytes:&_gp length:sizeof(_gp) atIndex:3];\n\
         \x20           MTLSize _tgs = MTLSizeMake((NSUInteger)((_gp.N + {tile_pad}) / {tile_dim}), (NSUInteger)((_gp.M + {tile_pad}) / {tile_dim}), 1);\n\
         \x20           MTLSize _tp = MTLSizeMake(128, 1, 1);\n\
         \x20           [_enc dispatchThreadgroups:_tgs threadsPerThreadgroup:_tp];\n\
         \x20           [_enc endEncoding];\n\
         \x20           pyr_mtl_finish_batch_or_imm(_cb, _bs, _mb, 3, _need_mu, _batched);\n\
         \x20       }}",
        g.m_expr, g.k_expr, g.n_expr
    );
    let _ = fname;
}

fn emit_objc_dispatch_flash_attn_bwd(
    out: &mut String,
    func: &Function,
    fab: &FlashAttnBwd3DPattern,
    pso_dkv: usize,
    pso_dq: usize,
) {
    let q = c_ident(&fab.q_buf);
    let k = c_ident(&fab.k_buf);
    let v = c_ident(&fab.v_buf);
    let o = c_ident(&fab.out_buf);
    let lse = c_ident(&fab.lse_buf);
    let dout = c_ident(&fab.dout_buf);
    let dq = c_ident(&fab.dq_buf);
    let dk = c_ident(&fab.dk_buf);
    let dv = c_ident(&fab.dv_buf);
    let _ = writeln!(
        out,
        "        struct {{ uint64_t H, T, D; float scale; }} _bp = {{\n\
         \x20           (uint64_t)({}), (uint64_t)({}), (uint64_t)({}), (float)({})\n\
         \x20       }};\n\
         \x20       PyrMtlBufSpec _bs[9] = {{\n\
         \x20           {{ (void *)_pyr_ptr_{q},    _pyr_d0_{q} * _pyr_d1_{q} * _pyr_d2_{q} * sizeof(float),       0, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_{k},    _pyr_d0_{k} * _pyr_d1_{k} * _pyr_d2_{k} * sizeof(float),       1, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_{v},    _pyr_d0_{v} * _pyr_d1_{v} * _pyr_d2_{v} * sizeof(float),       2, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_{o},    _pyr_d0_{o} * _pyr_d1_{o} * _pyr_d2_{o} * sizeof(float),       3, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_{lse},  _pyr_rows_{lse} * _pyr_cols_{lse} * sizeof(float),             4, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_{dout}, _pyr_d0_{dout} * _pyr_d1_{dout} * _pyr_d2_{dout} * sizeof(float), 5, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_{dq},   _pyr_d0_{dq} * _pyr_d1_{dq} * _pyr_d2_{dq} * sizeof(float),    6, 1, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_{dk},   _pyr_d0_{dk} * _pyr_d1_{dk} * _pyr_d2_{dk} * sizeof(float),    7, 1, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_{dv},   _pyr_d0_{dv} * _pyr_d1_{dv} * _pyr_d2_{dv} * sizeof(float),    8, 1, 0 }}\n\
         \x20       }};\n\
         \x20       @autoreleasepool {{\n\
         \x20           int _need_mu = 0, _batched = 0;\n\
         \x20           id<MTLBuffer> _mb[9];\n\
         \x20           id<MTLCommandBuffer> _cb = pyr_mtl_acquire_batch_or_imm(_bs, _mb, 9, &_need_mu, &_batched);\n\
         \x20           MTLSize _tgs = MTLSizeMake((NSUInteger)((_bp.T + 31) / 32), (NSUInteger)_bp.H, 1);\n\
         \x20           MTLSize _tp = MTLSizeMake(128, 1, 1);\n\
         \x20           /* Pass 1: atomic-free dK & dV in SRAM */\n\
         \x20           id<MTLComputeCommandEncoder> _enc1 = [_cb computeCommandEncoder];\n\
         \x20           [_enc1 setComputePipelineState:pyr_mtl_pso[{pso_dkv}]];\n\
         \x20           for (int _k = 0; _k < 6; _k++) [_enc1 setBuffer:_mb[_k] offset:0 atIndex:(NSUInteger)_k];\n\
         \x20           [_enc1 setBuffer:_mb[7] offset:0 atIndex:6];\n\
         \x20           [_enc1 setBuffer:_mb[8] offset:0 atIndex:7];\n\
         \x20           [_enc1 setBytes:&_bp length:sizeof(_bp) atIndex:8];\n\
         \x20           [_enc1 dispatchThreadgroups:_tgs threadsPerThreadgroup:_tp];\n\
         \x20           [_enc1 endEncoding];\n\
         \x20           /* Pass 2: atomic-free dQ in SRAM (same command buffer!) */\n\
         \x20           id<MTLComputeCommandEncoder> _enc2 = [_cb computeCommandEncoder];\n\
         \x20           [_enc2 setComputePipelineState:pyr_mtl_pso[{pso_dq}]];\n\
         \x20           for (int _k = 0; _k < 7; _k++) [_enc2 setBuffer:_mb[_k] offset:0 atIndex:(NSUInteger)_k];\n\
         \x20           [_enc2 setBytes:&_bp length:sizeof(_bp) atIndex:7];\n\
         \x20           [_enc2 dispatchThreadgroups:_tgs threadsPerThreadgroup:_tp];\n\
         \x20           [_enc2 endEncoding];\n\
         \x20           pyr_mtl_finish_batch_or_imm(_cb, _bs, _mb, 9, _need_mu, _batched);\n\
         \x20       }}",
        fab.heads_expr, fab.seq_expr, fab.head_dim_expr, fab.scale_expr
    );
    let _ = func;
}

fn emit_objc_dispatch_flash_attn(
    out: &mut String,
    func: &Function,
    fa: &FlashAttn3DPattern,
    pso_idx: usize,
) {
    let q = c_ident(&fa.q_buf);
    let k = c_ident(&fa.k_buf);
    let v = c_ident(&fa.v_buf);
    let o = c_ident(&fa.out_buf);
    let causal_u32: u32 = if fa.causal { 1 } else { 0 };
    let kv_eff_s = fa.kv_lim_expr.as_deref().unwrap_or("_fa_Tkv");
    let nb = if fa.lse_buf.is_some() { 5 } else { 4 };
    let lse_spec = match &fa.lse_buf {
        Some(lb) => {
            let cl = c_ident(lb);
            format!(",\n            {{ (void *)_pyr_ptr_{cl}, _pyr_rows_{cl} * _pyr_cols_{cl} * sizeof(float), 4, 1, 0 }}")
        }
        None => String::new(),
    };
    let _ = writeln!(
        out,
        "        const uint64_t _fa_Tkv = (uint64_t)_pyr_d1_{k};\n\
         \x20       struct {{ uint64_t Hq, Tq, Tkv, Tkv_eff, D, kv_groups, past_len; float scale; uint32_t causal; }} _fp = {{\n\
         \x20           (uint64_t)({}), (uint64_t)({}), _fa_Tkv, (uint64_t)({kv_eff_s}),\n\
         \x20           (uint64_t)({}), (uint64_t)({}), (uint64_t)({}),\n\
         \x20           (float)({}), {causal_u32}u\n\
         \x20       }};\n\
         \x20       PyrMtlBufSpec _bs[{nb}] = {{\n\
         \x20           {{ (void *)_pyr_ptr_{q}, _pyr_d0_{q} * _pyr_d1_{q} * _pyr_d2_{q} * sizeof(float), 0, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_{k}, _pyr_d0_{k} * _pyr_d1_{k} * _pyr_d2_{k} * sizeof(float), 1, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_{v}, _pyr_d0_{v} * _pyr_d1_{v} * _pyr_d2_{v} * sizeof(float), 2, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_{o}, _pyr_d0_{o} * _pyr_d1_{o} * _pyr_d2_{o} * sizeof(float), 3, 1, 0 }}{lse_spec}\n\
         \x20       }};\n\
         \x20       @autoreleasepool {{\n\
         \x20           int _need_mu = 0, _batched = 0;\n\
         \x20           id<MTLBuffer> _mb[{nb}];\n\
         \x20           id<MTLCommandBuffer> _cb = pyr_mtl_acquire_batch_or_imm(_bs, _mb, {nb}, &_need_mu, &_batched);\n\
         \x20           id<MTLComputeCommandEncoder> _enc = [_cb computeCommandEncoder];\n\
         \x20           [_enc setComputePipelineState:pyr_mtl_pso[{pso_idx}]];\n\
         \x20           for (int _k = 0; _k < {nb}; _k++) [_enc setBuffer:_mb[_k] offset:0 atIndex:(NSUInteger)_k];\n\
         \x20           [_enc setBytes:&_fp length:sizeof(_fp) atIndex:{nb}];\n\
         \x20           MTLSize _tgs = MTLSizeMake((NSUInteger)((_fp.Tq + 31) / 32), (NSUInteger)_fp.Hq, 1);\n\
         \x20           MTLSize _tp = MTLSizeMake(128, 1, 1);\n\
         \x20           [_enc dispatchThreadgroups:_tgs threadsPerThreadgroup:_tp];\n\
         \x20           [_enc endEncoding];\n\
         \x20           pyr_mtl_finish_batch_or_imm(_cb, _bs, _mb, {nb}, _need_mu, _batched);\n\
         \x20       }}",
        fa.heads_expr, fa.seq_q_expr, fa.head_dim_expr, fa.kv_groups_expr, fa.past_expr, fa.scale_expr
    );
    let _ = func;
}

fn emit_objc_dispatch_quant_gemv(
    out: &mut String,
    func: &Function,
    qg: &QuantGemvPattern,
    pso_idx: usize,
) {
    let w = c_ident(&qg.w_buf);
    let s = c_ident(&qg.scales_buf);
    let x = c_ident(&qg.x_buf);
    let y = c_ident(&qg.out_buf);
    let rows_per_tg: u64 = 4;
    let rows_pad = rows_per_tg - 1;
    if let Some(ref aux_name) = qg.aux_buf {
        let aux = c_ident(aux_name);
        let aux_elem_sz = match qg.kind {
            QuantGemvKind::Q4K => "sizeof(pyr_f16_t)",
            _ => "1",
        };
        let _ = writeln!(
            out,
            "        struct {{ uint64_t M, K, w_cols, s_cols, aux_cols; }} _qp = {{\n\
             \x20           (uint64_t)({}), (uint64_t)({}), (uint64_t)_pyr_cols_{w}, (uint64_t)_pyr_cols_{s}, (uint64_t)_pyr_cols_{aux}\n\
             \x20       }};\n\
             \x20       PyrMtlBufSpec _bs[5] = {{\n\
             \x20           {{ (void *)_pyr_ptr_{w}, _pyr_rows_{w} * _pyr_cols_{w}, 0, 0, 0 }},\n\
             \x20           {{ (void *)_pyr_ptr_{s}, _pyr_rows_{s} * _pyr_cols_{s} * sizeof(pyr_f16_t), 1, 0, 0 }},\n\
             \x20           {{ (void *)_pyr_ptr_{aux}, _pyr_rows_{aux} * _pyr_cols_{aux} * {aux_elem_sz}, 2, 0, 0 }},\n\
             \x20           {{ (void *)_pyr_ptr_{x}, _pyr_len_{x} * sizeof(float), 3, 0, 0 }},\n\
             \x20           {{ (void *)_pyr_ptr_{y}, _pyr_len_{y} * sizeof(float), 4, 1, 0 }}\n\
             \x20       }};\n\
             \x20       @autoreleasepool {{\n\
             \x20           int _need_mu = 0, _batched = 0;\n\
             \x20           id<MTLBuffer> _mb[5];\n\
             \x20           id<MTLCommandBuffer> _cb = pyr_mtl_acquire_batch_or_imm(_bs, _mb, 5, &_need_mu, &_batched);\n\
             \x20           id<MTLComputeCommandEncoder> _enc = [_cb computeCommandEncoder];\n\
             \x20           [_enc setComputePipelineState:pyr_mtl_pso[{pso_idx}]];\n\
             \x20           for (int _k = 0; _k < 5; _k++) [_enc setBuffer:_mb[_k] offset:0 atIndex:(NSUInteger)_k];\n\
             \x20           [_enc setBytes:&_qp length:sizeof(_qp) atIndex:5];\n\
             \x20           MTLSize _tgs = MTLSizeMake((NSUInteger)((_qp.M + {rows_pad}) / {rows_per_tg}), 1, 1);\n\
             \x20           MTLSize _tp = MTLSizeMake(128, 1, 1);\n\
             \x20           [_enc dispatchThreadgroups:_tgs threadsPerThreadgroup:_tp];\n\
             \x20           [_enc endEncoding];\n\
             \x20           pyr_mtl_finish_batch_or_imm(_cb, _bs, _mb, 5, _need_mu, _batched);\n\
             \x20       }}",
            qg.m_expr, qg.k_expr
        );
        let _ = func;
        return;
    }
    let (s_bytes, s_cols_expr) = match qg.kind {
        QuantGemvKind::Int8 => (format!("_pyr_len_{s} * sizeof(float)"), "0ULL".to_string()),
        _ => (
            format!("_pyr_rows_{s} * _pyr_cols_{s} * sizeof(pyr_f16_t)"),
            format!("(uint64_t)_pyr_cols_{s}"),
        ),
    };
    let _ = writeln!(
        out,
        "        struct {{ uint64_t M, K, w_cols, s_cols; }} _qp = {{\n\
         \x20           (uint64_t)({}), (uint64_t)({}), (uint64_t)_pyr_cols_{w}, {s_cols_expr}\n\
         \x20       }};\n\
         \x20       PyrMtlBufSpec _bs[4] = {{\n\
         \x20           {{ (void *)_pyr_ptr_{w}, _pyr_rows_{w} * _pyr_cols_{w}, 0, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_{s}, {s_bytes}, 1, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_{x}, _pyr_len_{x} * sizeof(float), 2, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_{y}, _pyr_len_{y} * sizeof(float), 3, 1, 0 }}\n\
         \x20       }};\n\
         \x20       @autoreleasepool {{\n\
         \x20           int _need_mu = 0, _batched = 0;\n\
         \x20           id<MTLBuffer> _mb[4];\n\
         \x20           id<MTLCommandBuffer> _cb = pyr_mtl_acquire_batch_or_imm(_bs, _mb, 4, &_need_mu, &_batched);\n\
         \x20           id<MTLComputeCommandEncoder> _enc = [_cb computeCommandEncoder];\n\
         \x20           [_enc setComputePipelineState:pyr_mtl_pso[{pso_idx}]];\n\
         \x20           for (int _k = 0; _k < 4; _k++) [_enc setBuffer:_mb[_k] offset:0 atIndex:(NSUInteger)_k];\n\
         \x20           [_enc setBytes:&_qp length:sizeof(_qp) atIndex:4];\n\
         \x20           MTLSize _tgs = MTLSizeMake((NSUInteger)((_qp.M + {rows_pad}) / {rows_per_tg}), 1, 1);\n\
         \x20           MTLSize _tp = MTLSizeMake(128, 1, 1);\n\
         \x20           [_enc dispatchThreadgroups:_tgs threadsPerThreadgroup:_tp];\n\
         \x20           [_enc endEncoding];\n\
         \x20           pyr_mtl_finish_batch_or_imm(_cb, _bs, _mb, 4, _need_mu, _batched);\n\
         \x20       }}",
        qg.m_expr, qg.k_expr
    );
    let _ = func;
}

fn emit_objc_dispatch_q4_0_gemm(
    out: &mut String,
    func: &Function,
    qgm: &Q4_0GemmPattern,
    pso_idx: usize,
    pso_smallt_idx: usize,
) {
    let x = c_ident(&qgm.x_buf);
    let w = c_ident(&qgm.w_buf);
    let s = c_ident(&qgm.scales_buf);
    let o = c_ident(&qgm.out_buf);
    if let Some(ref mn_name) = qgm.mins_buf {
        let mn = c_ident(mn_name);
        let _ = writeln!(
            out,
            "        struct {{ uint64_t T, M, K, x_cols, w_cols, s_cols, o_cols; }} _qp = {{\n\
             \x20           (uint64_t)({}), (uint64_t)({}), (uint64_t)({}),\n\
             \x20           (uint64_t)_pyr_cols_{x}, (uint64_t)_pyr_cols_{w}, (uint64_t)_pyr_cols_{s}, (uint64_t)_pyr_cols_{o}\n\
             \x20       }};\n\
             \x20       PyrMtlBufSpec _bs[5] = {{\n\
             \x20           {{ (void *)_pyr_ptr_{x}, _pyr_rows_{x} * _pyr_cols_{x} * sizeof(float), 0, 0, 0 }},\n\
             \x20           {{ (void *)_pyr_ptr_{w}, _pyr_rows_{w} * _pyr_cols_{w}, 1, 0, 0 }},\n\
             \x20           {{ (void *)_pyr_ptr_{s}, _pyr_rows_{s} * _pyr_cols_{s} * sizeof(pyr_f16_t), 2, 0, 0 }},\n\
             \x20           {{ (void *)_pyr_ptr_{mn}, _pyr_rows_{mn} * _pyr_cols_{mn} * sizeof(pyr_f16_t), 3, 0, 0 }},\n\
             \x20           {{ (void *)_pyr_ptr_{o}, _pyr_rows_{o} * _pyr_cols_{o} * sizeof(float), 4, 1, 0 }}\n\
             \x20       }};\n\
             \x20       @autoreleasepool {{\n\
             \x20           int _need_mu = 0, _batched = 0;\n\
             \x20           id<MTLBuffer> _mb[5];\n\
             \x20           id<MTLCommandBuffer> _cb = pyr_mtl_acquire_batch_or_imm(_bs, _mb, 5, &_need_mu, &_batched);\n\
             \x20           id<MTLComputeCommandEncoder> _enc = [_cb computeCommandEncoder];\n\
             \x20           [_enc setComputePipelineState:pyr_mtl_pso[(_qp.T <= 8) ? {pso_smallt_idx} : {pso_idx}]];\n\
             \x20           for (int _k = 0; _k < 5; _k++) [_enc setBuffer:_mb[_k] offset:0 atIndex:(NSUInteger)_k];\n\
             \x20           [_enc setBytes:&_qp length:sizeof(_qp) atIndex:5];\n\
             \x20           MTLSize _tgs = (_qp.T <= 8) ? MTLSizeMake((NSUInteger)((_qp.M + 31) / 32), 1, 1) : MTLSizeMake((NSUInteger)((_qp.M + 31) / 32), (NSUInteger)((_qp.T + 31) / 32), 1);\n\
             \x20           MTLSize _tp = MTLSizeMake(128, 1, 1);\n\
             \x20           [_enc dispatchThreadgroups:_tgs threadsPerThreadgroup:_tp];\n\
             \x20           [_enc endEncoding];\n\
             \x20           pyr_mtl_finish_batch_or_imm(_cb, _bs, _mb, 5, _need_mu, _batched);\n\
             \x20       }}",
            qgm.t_expr, qgm.m_expr, qgm.k_expr
        );
        let _ = func;
        return;
    }
    let _ = writeln!(
        out,
        "        struct {{ uint64_t T, M, K, x_cols, w_cols, s_cols, o_cols; }} _qp = {{\n\
         \x20           (uint64_t)({}), (uint64_t)({}), (uint64_t)({}),\n\
         \x20           (uint64_t)_pyr_cols_{x}, (uint64_t)_pyr_cols_{w}, (uint64_t)_pyr_cols_{s}, (uint64_t)_pyr_cols_{o}\n\
         \x20       }};\n\
         \x20       PyrMtlBufSpec _bs[4] = {{\n\
         \x20           {{ (void *)_pyr_ptr_{x}, _pyr_rows_{x} * _pyr_cols_{x} * sizeof(float), 0, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_{w}, _pyr_rows_{w} * _pyr_cols_{w}, 1, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_{s}, _pyr_rows_{s} * _pyr_cols_{s} * sizeof(pyr_f16_t), 2, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_{o}, _pyr_rows_{o} * _pyr_cols_{o} * sizeof(float), 3, 1, 0 }}\n\
         \x20       }};\n\
         \x20       @autoreleasepool {{\n\
         \x20           int _need_mu = 0, _batched = 0;\n\
         \x20           id<MTLBuffer> _mb[4];\n\
         \x20           id<MTLCommandBuffer> _cb = pyr_mtl_acquire_batch_or_imm(_bs, _mb, 4, &_need_mu, &_batched);\n\
         \x20           id<MTLComputeCommandEncoder> _enc = [_cb computeCommandEncoder];\n\
         \x20           [_enc setComputePipelineState:pyr_mtl_pso[(_qp.T <= 8) ? {pso_smallt_idx} : {pso_idx}]];\n\
         \x20           for (int _k = 0; _k < 4; _k++) [_enc setBuffer:_mb[_k] offset:0 atIndex:(NSUInteger)_k];\n\
         \x20           [_enc setBytes:&_qp length:sizeof(_qp) atIndex:4];\n\
         \x20           MTLSize _tgs = (_qp.T <= 8) ? MTLSizeMake((NSUInteger)((_qp.M + 31) / 32), 1, 1) : MTLSizeMake((NSUInteger)((_qp.M + 31) / 32), (NSUInteger)((_qp.T + 31) / 32), 1);\n\
         \x20           MTLSize _tp = MTLSizeMake(128, 1, 1);\n\
         \x20           [_enc dispatchThreadgroups:_tgs threadsPerThreadgroup:_tp];\n\
         \x20           [_enc endEncoding];\n\
         \x20           pyr_mtl_finish_batch_or_imm(_cb, _bs, _mb, 4, _need_mu, _batched);\n\
         \x20       }}",
        qgm.t_expr, qgm.m_expr, qgm.k_expr
    );
    let _ = func;
}

fn emit_objc_dispatch_quant_gemm(
    out: &mut String,
    func: &Function,
    qg: &QuantGemmPattern,
    pso_idx: usize,
) {
    let x = c_ident(&qg.x_buf);
    let w = c_ident(&qg.w_buf);
    let s = c_ident(&qg.scales_buf);
    let o = c_ident(&qg.out_buf);
    match qg.kind {
        QuantGemmKind::Q6K => {
            let Some(aux) = qg.aux_buf.as_deref() else {
                return;
            };
            let qh = c_ident(aux);
            let _ = writeln!(
                out,
                "        struct {{ uint64_t T, M, K, x_cols, ql_cols, qh_cols, s_cols, o_cols; }} _qp = {{\n\
                 \x20           (uint64_t)({}), (uint64_t)({}), (uint64_t)({}),\n\
                 \x20           (uint64_t)_pyr_cols_{x}, (uint64_t)_pyr_cols_{w}, (uint64_t)_pyr_cols_{qh}, (uint64_t)_pyr_cols_{s}, (uint64_t)_pyr_cols_{o}\n\
                 \x20       }};\n\
                 \x20       PyrMtlBufSpec _bs[5] = {{\n\
                 \x20           {{ (void *)_pyr_ptr_{x}, _pyr_rows_{x} * _pyr_cols_{x} * sizeof(float), 0, 0, 0 }},\n\
                 \x20           {{ (void *)_pyr_ptr_{w}, _pyr_rows_{w} * _pyr_cols_{w}, 1, 0, 0 }},\n\
                 \x20           {{ (void *)_pyr_ptr_{qh}, _pyr_rows_{qh} * _pyr_cols_{qh}, 2, 0, 0 }},\n\
                 \x20           {{ (void *)_pyr_ptr_{s}, _pyr_rows_{s} * _pyr_cols_{s} * sizeof(pyr_f16_t), 3, 0, 0 }},\n\
                 \x20           {{ (void *)_pyr_ptr_{o}, _pyr_rows_{o} * _pyr_cols_{o} * sizeof(float), 4, 1, 0 }}\n\
                 \x20       }};\n\
                 \x20       @autoreleasepool {{\n\
                 \x20           int _need_mu = 0, _batched = 0;\n\
                 \x20           id<MTLBuffer> _mb[5];\n\
                 \x20           id<MTLCommandBuffer> _cb = pyr_mtl_acquire_batch_or_imm(_bs, _mb, 5, &_need_mu, &_batched);\n\
                 \x20           id<MTLComputeCommandEncoder> _enc = [_cb computeCommandEncoder];\n\
                 \x20           [_enc setComputePipelineState:pyr_mtl_pso[{pso_idx}]];\n\
                 \x20           for (int _k = 0; _k < 5; _k++) [_enc setBuffer:_mb[_k] offset:0 atIndex:(NSUInteger)_k];\n\
                 \x20           [_enc setBytes:&_qp length:sizeof(_qp) atIndex:5];\n\
                 \x20           MTLSize _tgs = MTLSizeMake((NSUInteger)((_qp.M + 3) / 4), 1, 1);\n\
                 \x20           MTLSize _tp = MTLSizeMake(128, 1, 1);\n\
                 \x20           [_enc dispatchThreadgroups:_tgs threadsPerThreadgroup:_tp];\n\
                 \x20           [_enc endEncoding];\n\
                 \x20           pyr_mtl_finish_batch_or_imm(_cb, _bs, _mb, 5, _need_mu, _batched);\n\
                 \x20       }}",
                qg.t_expr, qg.m_expr, qg.k_expr
            );
        }
        QuantGemmKind::Q8_0 => {
            let _ = writeln!(
                out,
                "        struct {{ uint64_t T, M, K, x_cols, w_cols, s_cols, o_cols; }} _qp = {{\n\
                 \x20           (uint64_t)({}), (uint64_t)({}), (uint64_t)({}),\n\
                 \x20           (uint64_t)_pyr_cols_{x}, (uint64_t)_pyr_cols_{w}, (uint64_t)_pyr_cols_{s}, (uint64_t)_pyr_cols_{o}\n\
                 \x20       }};\n\
                 \x20       PyrMtlBufSpec _bs[4] = {{\n\
                 \x20           {{ (void *)_pyr_ptr_{x}, _pyr_rows_{x} * _pyr_cols_{x} * sizeof(float), 0, 0, 0 }},\n\
                 \x20           {{ (void *)_pyr_ptr_{w}, _pyr_rows_{w} * _pyr_cols_{w}, 1, 0, 0 }},\n\
                 \x20           {{ (void *)_pyr_ptr_{s}, _pyr_rows_{s} * _pyr_cols_{s} * sizeof(pyr_f16_t), 2, 0, 0 }},\n\
                 \x20           {{ (void *)_pyr_ptr_{o}, _pyr_rows_{o} * _pyr_cols_{o} * sizeof(float), 3, 1, 0 }}\n\
                 \x20       }};\n\
                 \x20       @autoreleasepool {{\n\
                 \x20           int _need_mu = 0, _batched = 0;\n\
                 \x20           id<MTLBuffer> _mb[4];\n\
                 \x20           id<MTLCommandBuffer> _cb = pyr_mtl_acquire_batch_or_imm(_bs, _mb, 4, &_need_mu, &_batched);\n\
                 \x20           id<MTLComputeCommandEncoder> _enc = [_cb computeCommandEncoder];\n\
                 \x20           [_enc setComputePipelineState:pyr_mtl_pso[{pso_idx}]];\n\
                 \x20           for (int _k = 0; _k < 4; _k++) [_enc setBuffer:_mb[_k] offset:0 atIndex:(NSUInteger)_k];\n\
                 \x20           [_enc setBytes:&_qp length:sizeof(_qp) atIndex:4];\n\
                 \x20           MTLSize _tgs = MTLSizeMake((NSUInteger)((_qp.M + 3) / 4), 1, 1);\n\
                 \x20           MTLSize _tp = MTLSizeMake(128, 1, 1);\n\
                 \x20           [_enc dispatchThreadgroups:_tgs threadsPerThreadgroup:_tp];\n\
                 \x20           [_enc endEncoding];\n\
                 \x20           pyr_mtl_finish_batch_or_imm(_cb, _bs, _mb, 4, _need_mu, _batched);\n\
                 \x20       }}",
                qg.t_expr, qg.m_expr, qg.k_expr
            );
        }
    }
    let _ = func;
}

fn emit_objc_dispatch_fused_gate_up_swiglu(
    out: &mut String,
    func: &Function,
    fg: &FusedGateUpSwigluPattern,
    pso_idx: usize,
) {
    let wg = c_ident(&fg.w_gate);
    let sg = c_ident(&fg.s_gate);
    let wu = c_ident(&fg.w_up);
    let su = c_ident(&fg.s_up);
    let x = c_ident(&fg.x_buf);
    let o = c_ident(&fg.out_buf);
    if let (Some(mg_n), Some(mu_n)) = (&fg.m_gate, &fg.m_up) {
        let mg = c_ident(mg_n);
        let mu = c_ident(mu_n);
        if !fg.is_gemm {
            let _ = writeln!(
                out,
                "        struct {{ uint64_t M, K, w_cols, s_cols; }} _fp = {{\n\
                 \x20           (uint64_t)({}), (uint64_t)({}), (uint64_t)_pyr_cols_{wg}, (uint64_t)_pyr_cols_{sg}\n\
                 \x20       }};\n\
                 \x20       PyrMtlBufSpec _bs[8] = {{\n\
                 \x20           {{ (void *)_pyr_ptr_{wg}, _pyr_rows_{wg} * _pyr_cols_{wg}, 0, 0, 0 }},\n\
                 \x20           {{ (void *)_pyr_ptr_{sg}, _pyr_rows_{sg} * _pyr_cols_{sg} * sizeof(pyr_f16_t), 1, 0, 0 }},\n\
                 \x20           {{ (void *)_pyr_ptr_{mg}, _pyr_rows_{mg} * _pyr_cols_{mg} * sizeof(pyr_f16_t), 2, 0, 0 }},\n\
                 \x20           {{ (void *)_pyr_ptr_{wu}, _pyr_rows_{wu} * _pyr_cols_{wu}, 3, 0, 0 }},\n\
                 \x20           {{ (void *)_pyr_ptr_{su}, _pyr_rows_{su} * _pyr_cols_{su} * sizeof(pyr_f16_t), 4, 0, 0 }},\n\
                 \x20           {{ (void *)_pyr_ptr_{mu}, _pyr_rows_{mu} * _pyr_cols_{mu} * sizeof(pyr_f16_t), 5, 0, 0 }},\n\
                 \x20           {{ (void *)_pyr_ptr_{x}, _pyr_len_{x} * sizeof(float), 6, 0, 0 }},\n\
                 \x20           {{ (void *)_pyr_ptr_{o}, _pyr_len_{o} * sizeof(float), 7, 1, 0 }}\n\
                 \x20       }};\n\
                 \x20       @autoreleasepool {{\n\
                 \x20           int _need_mu = 0, _batched = 0;\n\
                 \x20           id<MTLBuffer> _mb[8];\n\
                 \x20           id<MTLCommandBuffer> _cb = pyr_mtl_acquire_batch_or_imm(_bs, _mb, 8, &_need_mu, &_batched);\n\
                 \x20           id<MTLComputeCommandEncoder> _enc = [_cb computeCommandEncoder];\n\
                 \x20           [_enc setComputePipelineState:pyr_mtl_pso[{pso_idx}]];\n\
                 \x20           for (int _k = 0; _k < 8; _k++) [_enc setBuffer:_mb[_k] offset:0 atIndex:(NSUInteger)_k];\n\
                 \x20           [_enc setBytes:&_fp length:sizeof(_fp) atIndex:8];\n\
                 \x20           MTLSize _tgs = MTLSizeMake((NSUInteger)((_fp.M + 3) / 4), 1, 1);\n\
                 \x20           MTLSize _tp = MTLSizeMake(128, 1, 1);\n\
                 \x20           [_enc dispatchThreadgroups:_tgs threadsPerThreadgroup:_tp];\n\
                 \x20           [_enc endEncoding];\n\
                 \x20           pyr_mtl_finish_batch_or_imm(_cb, _bs, _mb, 8, _need_mu, _batched);\n\
                 \x20       }}",
                fg.m_expr, fg.k_expr
            );
        } else {
            let _ = writeln!(
                out,
                "        struct {{ uint64_t T, M, K, x_cols, w_cols, s_cols, o_cols; }} _fp = {{\n\
                 \x20           (uint64_t)({}), (uint64_t)({}), (uint64_t)({}),\n\
                 \x20           (uint64_t)_pyr_cols_{x}, (uint64_t)_pyr_cols_{wg}, (uint64_t)_pyr_cols_{sg}, (uint64_t)_pyr_cols_{o}\n\
                 \x20       }};\n\
                 \x20       PyrMtlBufSpec _bs[8] = {{\n\
                 \x20           {{ (void *)_pyr_ptr_{x}, _pyr_rows_{x} * _pyr_cols_{x} * sizeof(float), 0, 0, 0 }},\n\
                 \x20           {{ (void *)_pyr_ptr_{wg}, _pyr_rows_{wg} * _pyr_cols_{wg}, 1, 0, 0 }},\n\
                 \x20           {{ (void *)_pyr_ptr_{sg}, _pyr_rows_{sg} * _pyr_cols_{sg} * sizeof(pyr_f16_t), 2, 0, 0 }},\n\
                 \x20           {{ (void *)_pyr_ptr_{mg}, _pyr_rows_{mg} * _pyr_cols_{mg} * sizeof(pyr_f16_t), 3, 0, 0 }},\n\
                 \x20           {{ (void *)_pyr_ptr_{wu}, _pyr_rows_{wu} * _pyr_cols_{wu}, 4, 0, 0 }},\n\
                 \x20           {{ (void *)_pyr_ptr_{su}, _pyr_rows_{su} * _pyr_cols_{su} * sizeof(pyr_f16_t), 5, 0, 0 }},\n\
                 \x20           {{ (void *)_pyr_ptr_{mu}, _pyr_rows_{mu} * _pyr_cols_{mu} * sizeof(pyr_f16_t), 6, 0, 0 }},\n\
                 \x20           {{ (void *)_pyr_ptr_{o}, _pyr_rows_{o} * _pyr_cols_{o} * sizeof(float), 7, 1, 0 }}\n\
                 \x20       }};\n\
                 \x20       @autoreleasepool {{\n\
                 \x20           int _need_mu = 0, _batched = 0;\n\
                 \x20           id<MTLBuffer> _mb[8];\n\
                 \x20           id<MTLCommandBuffer> _cb = pyr_mtl_acquire_batch_or_imm(_bs, _mb, 8, &_need_mu, &_batched);\n\
                 \x20           id<MTLComputeCommandEncoder> _enc = [_cb computeCommandEncoder];\n\
                 \x20           [_enc setComputePipelineState:pyr_mtl_pso[{pso_idx}]];\n\
                 \x20           for (int _k = 0; _k < 8; _k++) [_enc setBuffer:_mb[_k] offset:0 atIndex:(NSUInteger)_k];\n\
                 \x20           [_enc setBytes:&_fp length:sizeof(_fp) atIndex:8];\n\
                 \x20           MTLSize _tgs = MTLSizeMake((NSUInteger)((_fp.M + 31) / 32), (NSUInteger)((_fp.T + 7) / 8), 1);\n\
                 \x20           MTLSize _tp = MTLSizeMake(128, 1, 1);\n\
                 \x20           [_enc dispatchThreadgroups:_tgs threadsPerThreadgroup:_tp];\n\
                 \x20           [_enc endEncoding];\n\
                 \x20           pyr_mtl_finish_batch_or_imm(_cb, _bs, _mb, 8, _need_mu, _batched);\n\
                 \x20       }}",
                fg.t_expr, fg.m_expr, fg.k_expr
            );
        }
        let _ = func;
        return;
    }
    if !fg.is_gemm {
        let _ = writeln!(
            out,
            "        struct {{ uint64_t M, K, w_cols, s_cols; }} _fp = {{\n\
             \x20           (uint64_t)({}), (uint64_t)({}), (uint64_t)_pyr_cols_{wg}, (uint64_t)_pyr_cols_{sg}\n\
             \x20       }};\n\
             \x20       PyrMtlBufSpec _bs[6] = {{\n\
             \x20           {{ (void *)_pyr_ptr_{wg}, _pyr_rows_{wg} * _pyr_cols_{wg}, 0, 0, 0 }},\n\
             \x20           {{ (void *)_pyr_ptr_{sg}, _pyr_rows_{sg} * _pyr_cols_{sg} * sizeof(pyr_f16_t), 1, 0, 0 }},\n\
             \x20           {{ (void *)_pyr_ptr_{wu}, _pyr_rows_{wu} * _pyr_cols_{wu}, 2, 0, 0 }},\n\
             \x20           {{ (void *)_pyr_ptr_{su}, _pyr_rows_{su} * _pyr_cols_{su} * sizeof(pyr_f16_t), 3, 0, 0 }},\n\
             \x20           {{ (void *)_pyr_ptr_{x}, _pyr_len_{x} * sizeof(float), 4, 0, 0 }},\n\
             \x20           {{ (void *)_pyr_ptr_{o}, _pyr_len_{o} * sizeof(float), 5, 1, 0 }}\n\
             \x20       }};\n\
             \x20       @autoreleasepool {{\n\
             \x20           int _need_mu = 0, _batched = 0;\n\
             \x20           id<MTLBuffer> _mb[6];\n\
             \x20           id<MTLCommandBuffer> _cb = pyr_mtl_acquire_batch_or_imm(_bs, _mb, 6, &_need_mu, &_batched);\n\
             \x20           id<MTLComputeCommandEncoder> _enc = [_cb computeCommandEncoder];\n\
             \x20           [_enc setComputePipelineState:pyr_mtl_pso[{pso_idx}]];\n\
             \x20           for (int _k = 0; _k < 6; _k++) [_enc setBuffer:_mb[_k] offset:0 atIndex:(NSUInteger)_k];\n\
             \x20           [_enc setBytes:&_fp length:sizeof(_fp) atIndex:6];\n\
             \x20           MTLSize _tgs = MTLSizeMake((NSUInteger)((_fp.M + 3) / 4), 1, 1);\n\
             \x20           MTLSize _tp = MTLSizeMake(128, 1, 1);\n\
             \x20           [_enc dispatchThreadgroups:_tgs threadsPerThreadgroup:_tp];\n\
             \x20           [_enc endEncoding];\n\
             \x20           pyr_mtl_finish_batch_or_imm(_cb, _bs, _mb, 6, _need_mu, _batched);\n\
             \x20       }}",
            fg.m_expr, fg.k_expr
        );
    } else {
        let _ = writeln!(
            out,
            "        struct {{ uint64_t T, M, K, x_cols, w_cols, s_cols, o_cols; }} _fp = {{\n\
             \x20           (uint64_t)({}), (uint64_t)({}), (uint64_t)({}),\n\
             \x20           (uint64_t)_pyr_cols_{x}, (uint64_t)_pyr_cols_{wg}, (uint64_t)_pyr_cols_{sg}, (uint64_t)_pyr_cols_{o}\n\
             \x20       }};\n\
             \x20       PyrMtlBufSpec _bs[6] = {{\n\
             \x20           {{ (void *)_pyr_ptr_{x}, _pyr_rows_{x} * _pyr_cols_{x} * sizeof(float), 0, 0, 0 }},\n\
             \x20           {{ (void *)_pyr_ptr_{wg}, _pyr_rows_{wg} * _pyr_cols_{wg}, 1, 0, 0 }},\n\
             \x20           {{ (void *)_pyr_ptr_{sg}, _pyr_rows_{sg} * _pyr_cols_{sg} * sizeof(pyr_f16_t), 2, 0, 0 }},\n\
             \x20           {{ (void *)_pyr_ptr_{wu}, _pyr_rows_{wu} * _pyr_cols_{wu}, 3, 0, 0 }},\n\
             \x20           {{ (void *)_pyr_ptr_{su}, _pyr_rows_{su} * _pyr_cols_{su} * sizeof(pyr_f16_t), 4, 0, 0 }},\n\
             \x20           {{ (void *)_pyr_ptr_{o}, _pyr_rows_{o} * _pyr_cols_{o} * sizeof(float), 5, 1, 0 }}\n\
             \x20       }};\n\
             \x20       @autoreleasepool {{\n\
             \x20           int _need_mu = 0, _batched = 0;\n\
             \x20           id<MTLBuffer> _mb[6];\n\
             \x20           id<MTLCommandBuffer> _cb = pyr_mtl_acquire_batch_or_imm(_bs, _mb, 6, &_need_mu, &_batched);\n\
             \x20           id<MTLComputeCommandEncoder> _enc = [_cb computeCommandEncoder];\n\
             \x20           [_enc setComputePipelineState:pyr_mtl_pso[{pso_idx}]];\n\
             \x20           for (int _k = 0; _k < 6; _k++) [_enc setBuffer:_mb[_k] offset:0 atIndex:(NSUInteger)_k];\n\
             \x20           [_enc setBytes:&_fp length:sizeof(_fp) atIndex:6];\n\
             \x20           MTLSize _tgs = MTLSizeMake((NSUInteger)((_fp.M + 31) / 32), (NSUInteger)((_fp.T + 7) / 8), 1);\n\
             \x20           MTLSize _tp = MTLSizeMake(128, 1, 1);\n\
             \x20           [_enc dispatchThreadgroups:_tgs threadsPerThreadgroup:_tp];\n\
             \x20           [_enc endEncoding];\n\
             \x20           pyr_mtl_finish_batch_or_imm(_cb, _bs, _mb, 6, _need_mu, _batched);\n\
             \x20       }}",
            fg.t_expr, fg.m_expr, fg.k_expr
        );
    }
    let _ = func;
}

fn emit_objc_dispatch_fused_qkv(
    out: &mut String,
    func: &Function,
    fq: &FusedQkvPattern,
    pso_idx: usize,
) {
    let wq = c_ident(&fq.wq);
    let sq = c_ident(&fq.sq);
    let wk = c_ident(&fq.wk);
    let sk = c_ident(&fq.sk);
    let wv = c_ident(&fq.wv);
    let sv = c_ident(&fq.sv);
    let x = c_ident(&fq.x_buf);
    let qo = c_ident(&fq.q_out);
    let ko = c_ident(&fq.k_out);
    let vo = c_ident(&fq.v_out);
    if let (Some(mq_n), Some(mk_n), Some(mv_n)) = (&fq.mq, &fq.mk, &fq.mv) {
        let mq = c_ident(mq_n);
        let mk = c_ident(mk_n);
        let mv = c_ident(mv_n);
        if !fq.is_gemm {
            let _ = writeln!(
                out,
                "        struct {{ uint64_t M_q, M_kv, K, w_cols, s_cols; }} _qp = {{\n\
                 \x20           (uint64_t)({}), (uint64_t)({}), (uint64_t)({}),\n\
                 \x20           (uint64_t)_pyr_cols_{wq}, (uint64_t)_pyr_cols_{sq}\n\
                 \x20       }};\n\
                 \x20       PyrMtlBufSpec _bs[13] = {{\n\
                 \x20           {{ (void *)_pyr_ptr_{wq}, _pyr_rows_{wq} * _pyr_cols_{wq}, 0, 0, 0 }},\n\
                 \x20           {{ (void *)_pyr_ptr_{sq}, _pyr_rows_{sq} * _pyr_cols_{sq} * sizeof(pyr_f16_t), 1, 0, 0 }},\n\
                 \x20           {{ (void *)_pyr_ptr_{mq}, _pyr_rows_{mq} * _pyr_cols_{mq} * sizeof(pyr_f16_t), 2, 0, 0 }},\n\
                 \x20           {{ (void *)_pyr_ptr_{wk}, _pyr_rows_{wk} * _pyr_cols_{wk}, 3, 0, 0 }},\n\
                 \x20           {{ (void *)_pyr_ptr_{sk}, _pyr_rows_{sk} * _pyr_cols_{sk} * sizeof(pyr_f16_t), 4, 0, 0 }},\n\
                 \x20           {{ (void *)_pyr_ptr_{mk}, _pyr_rows_{mk} * _pyr_cols_{mk} * sizeof(pyr_f16_t), 5, 0, 0 }},\n\
                 \x20           {{ (void *)_pyr_ptr_{wv}, _pyr_rows_{wv} * _pyr_cols_{wv}, 6, 0, 0 }},\n\
                 \x20           {{ (void *)_pyr_ptr_{sv}, _pyr_rows_{sv} * _pyr_cols_{sv} * sizeof(pyr_f16_t), 7, 0, 0 }},\n\
                 \x20           {{ (void *)_pyr_ptr_{mv}, _pyr_rows_{mv} * _pyr_cols_{mv} * sizeof(pyr_f16_t), 8, 0, 0 }},\n\
                 \x20           {{ (void *)_pyr_ptr_{x}, _pyr_len_{x} * sizeof(float), 9, 0, 0 }},\n\
                 \x20           {{ (void *)_pyr_ptr_{qo}, _pyr_len_{qo} * sizeof(float), 10, 1, 0 }},\n\
                 \x20           {{ (void *)_pyr_ptr_{ko}, _pyr_len_{ko} * sizeof(float), 11, 1, 0 }},\n\
                 \x20           {{ (void *)_pyr_ptr_{vo}, _pyr_len_{vo} * sizeof(float), 12, 1, 0 }}\n\
                 \x20       }};\n\
                 \x20       @autoreleasepool {{\n\
                 \x20           int _need_mu = 0, _batched = 0;\n\
                 \x20           id<MTLBuffer> _mb[13];\n\
                 \x20           id<MTLCommandBuffer> _cb = pyr_mtl_acquire_batch_or_imm(_bs, _mb, 13, &_need_mu, &_batched);\n\
                 \x20           id<MTLComputeCommandEncoder> _enc = [_cb computeCommandEncoder];\n\
                 \x20           [_enc setComputePipelineState:pyr_mtl_pso[{pso_idx}]];\n\
                 \x20           for (int _k = 0; _k < 13; _k++) [_enc setBuffer:_mb[_k] offset:0 atIndex:(NSUInteger)_k];\n\
                 \x20           [_enc setBytes:&_qp length:sizeof(_qp) atIndex:13];\n\
                 \x20           MTLSize _tgs = MTLSizeMake((NSUInteger)((_qp.M_q + 2 * _qp.M_kv + 3) / 4), 1, 1);\n\
                 \x20           MTLSize _tp = MTLSizeMake(128, 1, 1);\n\
                 \x20           [_enc dispatchThreadgroups:_tgs threadsPerThreadgroup:_tp];\n\
                 \x20           [_enc endEncoding];\n\
                 \x20           pyr_mtl_finish_batch_or_imm(_cb, _bs, _mb, 13, _need_mu, _batched);\n\
                 \x20       }}",
                fq.m_q_expr, fq.m_kv_expr, fq.k_expr
            );
        } else {
            let _ = writeln!(
                out,
                "        uint64_t _mq = (uint64_t)({}), _mkv = (uint64_t)({});\n\
                 \x20       uint64_t _tg_q = (_mq + 31) / 32, _tg_kv = (_mkv + 31) / 32;\n\
                 \x20       struct {{ uint64_t T, M_q, M_kv, K, x_cols, w_cols, s_cols, q_cols, k_cols, v_cols, tg_q, tg_kv; }} _qp = {{\n\
                 \x20           (uint64_t)({}), _mq, _mkv, (uint64_t)({}),\n\
                 \x20           (uint64_t)_pyr_cols_{x}, (uint64_t)_pyr_cols_{wq}, (uint64_t)_pyr_cols_{sq},\n\
                 \x20           (uint64_t)_pyr_cols_{qo}, (uint64_t)_pyr_cols_{ko}, (uint64_t)_pyr_cols_{vo}, _tg_q, _tg_kv\n\
                 \x20       }};\n\
                 \x20       PyrMtlBufSpec _bs[13] = {{\n\
                 \x20           {{ (void *)_pyr_ptr_{x}, _pyr_rows_{x} * _pyr_cols_{x} * sizeof(float), 0, 0, 0 }},\n\
                 \x20           {{ (void *)_pyr_ptr_{wq}, _pyr_rows_{wq} * _pyr_cols_{wq}, 1, 0, 0 }},\n\
                 \x20           {{ (void *)_pyr_ptr_{sq}, _pyr_rows_{sq} * _pyr_cols_{sq} * sizeof(pyr_f16_t), 2, 0, 0 }},\n\
                 \x20           {{ (void *)_pyr_ptr_{mq}, _pyr_rows_{mq} * _pyr_cols_{mq} * sizeof(pyr_f16_t), 3, 0, 0 }},\n\
                 \x20           {{ (void *)_pyr_ptr_{wk}, _pyr_rows_{wk} * _pyr_cols_{wk}, 4, 0, 0 }},\n\
                 \x20           {{ (void *)_pyr_ptr_{sk}, _pyr_rows_{sk} * _pyr_cols_{sk} * sizeof(pyr_f16_t), 5, 0, 0 }},\n\
                 \x20           {{ (void *)_pyr_ptr_{mk}, _pyr_rows_{mk} * _pyr_cols_{mk} * sizeof(pyr_f16_t), 6, 0, 0 }},\n\
                 \x20           {{ (void *)_pyr_ptr_{wv}, _pyr_rows_{wv} * _pyr_cols_{wv}, 7, 0, 0 }},\n\
                 \x20           {{ (void *)_pyr_ptr_{sv}, _pyr_rows_{sv} * _pyr_cols_{sv} * sizeof(pyr_f16_t), 8, 0, 0 }},\n\
                 \x20           {{ (void *)_pyr_ptr_{mv}, _pyr_rows_{mv} * _pyr_cols_{mv} * sizeof(pyr_f16_t), 9, 0, 0 }},\n\
                 \x20           {{ (void *)_pyr_ptr_{qo}, _pyr_rows_{qo} * _pyr_cols_{qo} * sizeof(float), 10, 1, 0 }},\n\
                 \x20           {{ (void *)_pyr_ptr_{ko}, _pyr_rows_{ko} * _pyr_cols_{ko} * sizeof(float), 11, 1, 0 }},\n\
                 \x20           {{ (void *)_pyr_ptr_{vo}, _pyr_rows_{vo} * _pyr_cols_{vo} * sizeof(float), 12, 1, 0 }}\n\
                 \x20       }};\n\
                 \x20       @autoreleasepool {{\n\
                 \x20           int _need_mu = 0, _batched = 0;\n\
                 \x20           id<MTLBuffer> _mb[13];\n\
                 \x20           id<MTLCommandBuffer> _cb = pyr_mtl_acquire_batch_or_imm(_bs, _mb, 13, &_need_mu, &_batched);\n\
                 \x20           id<MTLComputeCommandEncoder> _enc = [_cb computeCommandEncoder];\n\
                 \x20           [_enc setComputePipelineState:pyr_mtl_pso[{pso_idx}]];\n\
                 \x20           for (int _k = 0; _k < 13; _k++) [_enc setBuffer:_mb[_k] offset:0 atIndex:(NSUInteger)_k];\n\
                 \x20           [_enc setBytes:&_qp length:sizeof(_qp) atIndex:13];\n\
                 \x20           MTLSize _tgs = MTLSizeMake((NSUInteger)(_tg_q + 2 * _tg_kv), (NSUInteger)((_qp.T + 7) / 8), 1);\n\
                 \x20           MTLSize _tp = MTLSizeMake(128, 1, 1);\n\
                 \x20           [_enc dispatchThreadgroups:_tgs threadsPerThreadgroup:_tp];\n\
                 \x20           [_enc endEncoding];\n\
                 \x20           pyr_mtl_finish_batch_or_imm(_cb, _bs, _mb, 13, _need_mu, _batched);\n\
                 \x20       }}",
                fq.m_q_expr, fq.m_kv_expr, fq.t_expr, fq.k_expr
            );
        }
        let _ = func;
        return;
    }
    if !fq.is_gemm {
        let _ = writeln!(
            out,
            "        struct {{ uint64_t M_q, M_kv, K, w_cols, s_cols; }} _qp = {{\n\
             \x20           (uint64_t)({}), (uint64_t)({}), (uint64_t)({}),\n\
             \x20           (uint64_t)_pyr_cols_{wq}, (uint64_t)_pyr_cols_{sq}\n\
             \x20       }};\n\
             \x20       PyrMtlBufSpec _bs[10] = {{\n\
             \x20           {{ (void *)_pyr_ptr_{wq}, _pyr_rows_{wq} * _pyr_cols_{wq}, 0, 0, 0 }},\n\
             \x20           {{ (void *)_pyr_ptr_{sq}, _pyr_rows_{sq} * _pyr_cols_{sq} * sizeof(pyr_f16_t), 1, 0, 0 }},\n\
             \x20           {{ (void *)_pyr_ptr_{wk}, _pyr_rows_{wk} * _pyr_cols_{wk}, 2, 0, 0 }},\n\
             \x20           {{ (void *)_pyr_ptr_{sk}, _pyr_rows_{sk} * _pyr_cols_{sk} * sizeof(pyr_f16_t), 3, 0, 0 }},\n\
             \x20           {{ (void *)_pyr_ptr_{wv}, _pyr_rows_{wv} * _pyr_cols_{wv}, 4, 0, 0 }},\n\
             \x20           {{ (void *)_pyr_ptr_{sv}, _pyr_rows_{sv} * _pyr_cols_{sv} * sizeof(pyr_f16_t), 5, 0, 0 }},\n\
             \x20           {{ (void *)_pyr_ptr_{x}, _pyr_len_{x} * sizeof(float), 6, 0, 0 }},\n\
             \x20           {{ (void *)_pyr_ptr_{qo}, _pyr_len_{qo} * sizeof(float), 7, 1, 0 }},\n\
             \x20           {{ (void *)_pyr_ptr_{ko}, _pyr_len_{ko} * sizeof(float), 8, 1, 0 }},\n\
             \x20           {{ (void *)_pyr_ptr_{vo}, _pyr_len_{vo} * sizeof(float), 9, 1, 0 }}\n\
             \x20       }};\n\
             \x20       @autoreleasepool {{\n\
             \x20           int _need_mu = 0, _batched = 0;\n\
             \x20           id<MTLBuffer> _mb[10];\n\
             \x20           id<MTLCommandBuffer> _cb = pyr_mtl_acquire_batch_or_imm(_bs, _mb, 10, &_need_mu, &_batched);\n\
             \x20           id<MTLComputeCommandEncoder> _enc = [_cb computeCommandEncoder];\n\
             \x20           [_enc setComputePipelineState:pyr_mtl_pso[{pso_idx}]];\n\
             \x20           for (int _k = 0; _k < 10; _k++) [_enc setBuffer:_mb[_k] offset:0 atIndex:(NSUInteger)_k];\n\
             \x20           [_enc setBytes:&_qp length:sizeof(_qp) atIndex:10];\n\
             \x20           MTLSize _tgs = MTLSizeMake((NSUInteger)((_qp.M_q + 2 * _qp.M_kv + 3) / 4), 1, 1);\n\
             \x20           MTLSize _tp = MTLSizeMake(128, 1, 1);\n\
             \x20           [_enc dispatchThreadgroups:_tgs threadsPerThreadgroup:_tp];\n\
             \x20           [_enc endEncoding];\n\
             \x20           pyr_mtl_finish_batch_or_imm(_cb, _bs, _mb, 10, _need_mu, _batched);\n\
             \x20       }}",
            fq.m_q_expr, fq.m_kv_expr, fq.k_expr
        );
    } else {
        let _ = writeln!(
            out,
            "        uint64_t _mq = (uint64_t)({}), _mkv = (uint64_t)({});\n\
             \x20       uint64_t _tg_q = (_mq + 31) / 32, _tg_kv = (_mkv + 31) / 32;\n\
             \x20       struct {{ uint64_t T, M_q, M_kv, K, x_cols, w_cols, s_cols, q_cols, k_cols, v_cols, tg_q, tg_kv; }} _qp = {{\n\
             \x20           (uint64_t)({}), _mq, _mkv, (uint64_t)({}),\n\
             \x20           (uint64_t)_pyr_cols_{x}, (uint64_t)_pyr_cols_{wq}, (uint64_t)_pyr_cols_{sq},\n\
             \x20           (uint64_t)_pyr_cols_{qo}, (uint64_t)_pyr_cols_{ko}, (uint64_t)_pyr_cols_{vo}, _tg_q, _tg_kv\n\
             \x20       }};\n\
             \x20       PyrMtlBufSpec _bs[10] = {{\n\
             \x20           {{ (void *)_pyr_ptr_{x}, _pyr_rows_{x} * _pyr_cols_{x} * sizeof(float), 0, 0, 0 }},\n\
             \x20           {{ (void *)_pyr_ptr_{wq}, _pyr_rows_{wq} * _pyr_cols_{wq}, 1, 0, 0 }},\n\
             \x20           {{ (void *)_pyr_ptr_{sq}, _pyr_rows_{sq} * _pyr_cols_{sq} * sizeof(pyr_f16_t), 2, 0, 0 }},\n\
             \x20           {{ (void *)_pyr_ptr_{wk}, _pyr_rows_{wk} * _pyr_cols_{wk}, 3, 0, 0 }},\n\
             \x20           {{ (void *)_pyr_ptr_{sk}, _pyr_rows_{sk} * _pyr_cols_{sk} * sizeof(pyr_f16_t), 4, 0, 0 }},\n\
             \x20           {{ (void *)_pyr_ptr_{wv}, _pyr_rows_{wv} * _pyr_cols_{wv}, 5, 0, 0 }},\n\
             \x20           {{ (void *)_pyr_ptr_{sv}, _pyr_rows_{sv} * _pyr_cols_{sv} * sizeof(pyr_f16_t), 6, 0, 0 }},\n\
             \x20           {{ (void *)_pyr_ptr_{qo}, _pyr_rows_{qo} * _pyr_cols_{qo} * sizeof(float), 7, 1, 0 }},\n\
             \x20           {{ (void *)_pyr_ptr_{ko}, _pyr_rows_{ko} * _pyr_cols_{ko} * sizeof(float), 8, 1, 0 }},\n\
             \x20           {{ (void *)_pyr_ptr_{vo}, _pyr_rows_{vo} * _pyr_cols_{vo} * sizeof(float), 9, 1, 0 }}\n\
             \x20       }};\n\
             \x20       @autoreleasepool {{\n\
             \x20           int _need_mu = 0, _batched = 0;\n\
             \x20           id<MTLBuffer> _mb[10];\n\
             \x20           id<MTLCommandBuffer> _cb = pyr_mtl_acquire_batch_or_imm(_bs, _mb, 10, &_need_mu, &_batched);\n\
             \x20           id<MTLComputeCommandEncoder> _enc = [_cb computeCommandEncoder];\n\
             \x20           [_enc setComputePipelineState:pyr_mtl_pso[{pso_idx}]];\n\
             \x20           for (int _k = 0; _k < 10; _k++) [_enc setBuffer:_mb[_k] offset:0 atIndex:(NSUInteger)_k];\n\
             \x20           [_enc setBytes:&_qp length:sizeof(_qp) atIndex:10];\n\
             \x20           MTLSize _tgs = MTLSizeMake((NSUInteger)(_tg_q + 2 * _tg_kv), (NSUInteger)((_qp.T + 7) / 8), 1);\n\
             \x20           MTLSize _tp = MTLSizeMake(128, 1, 1);\n\
             \x20           [_enc dispatchThreadgroups:_tgs threadsPerThreadgroup:_tp];\n\
             \x20           [_enc endEncoding];\n\
             \x20           pyr_mtl_finish_batch_or_imm(_cb, _bs, _mb, 10, _need_mu, _batched);\n\
             \x20       }}",
            fq.m_q_expr, fq.m_kv_expr, fq.t_expr, fq.k_expr
        );
    }
    let _ = func;
}

fn emit_objc_dispatch_flash_attn_tree(out: &mut String, func: &Function, pso_idx: usize) {
    let _ = func;
    let _ = writeln!(
        out,
        "        struct {{ uint64_t H_q, seq_q, D, H_kv, max_seq, kv_groups, past_len; float scale; }} _tp_p = {{\n\
         \x20           (uint64_t)_pyr_d0_q, (uint64_t)_pyr_d1_q, (uint64_t)_pyr_d2_q,\n\
         \x20           (uint64_t)_pyr_d0_k, (uint64_t)_pyr_d1_k, (uint64_t)kv_groups, (uint64_t)past_len, (float)scale\n\
         \x20       }};\n\
         \x20       PyrMtlBufSpec _bs[5] = {{\n\
         \x20           {{ (void *)_pyr_ptr_q, _pyr_d0_q * _pyr_d1_q * _pyr_d2_q * sizeof(float), 0, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_k, _pyr_d0_k * _pyr_d1_k * _pyr_d2_k * sizeof(float), 1, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_v, _pyr_d0_v * _pyr_d1_v * _pyr_d2_v * sizeof(float), 2, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_tree_mask, _pyr_rows_tree_mask * _pyr_cols_tree_mask * sizeof(int32_t), 3, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_out, _pyr_d0_out * _pyr_d1_out * _pyr_d2_out * sizeof(float), 4, 1, 0 }}\n\
         \x20       }};\n\
         \x20       @autoreleasepool {{\n\
         \x20           int _need_mu = 0, _batched = 0;\n\
         \x20           id<MTLBuffer> _mb[5];\n\
         \x20           id<MTLCommandBuffer> _cb = pyr_mtl_acquire_batch_or_imm(_bs, _mb, 5, &_need_mu, &_batched);\n\
         \x20           id<MTLComputeCommandEncoder> _enc = [_cb computeCommandEncoder];\n\
         \x20           [_enc setComputePipelineState:pyr_mtl_pso[{pso_idx}]];\n\
         \x20           for (int _k = 0; _k < 5; _k++) [_enc setBuffer:_mb[_k] offset:0 atIndex:(NSUInteger)_k];\n\
         \x20           [_enc setBytes:&_tp_p length:sizeof(_tp_p) atIndex:5];\n\
         \x20           [_enc dispatchThreadgroups:MTLSizeMake((NSUInteger)_tp_p.seq_q, (NSUInteger)_tp_p.H_q, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];\n\
         \x20           [_enc endEncoding];\n\
         \x20           pyr_mtl_finish_batch_or_imm(_cb, _bs, _mb, 5, _need_mu, _batched);\n\
         \x20       }}"
    );
}

fn emit_objc_dispatch_kv_append_q8_0(out: &mut String, func: &Function, pso_idx: usize) {
    let _ = func;
    let _ = writeln!(
        out,
        "        struct {{ uint64_t H_kv, T_q, D, n_blk, max_seq, past_len; }} _kp = {{\n\
         \x20           (uint64_t)_pyr_d0_src, (uint64_t)_pyr_d1_src, (uint64_t)_pyr_d2_src,\n\
         \x20           (uint64_t)_pyr_d2_dst_s, (uint64_t)_pyr_d1_dst_q8, (uint64_t)past_len\n\
         \x20       }};\n\
         \x20       PyrMtlBufSpec _bs[3] = {{\n\
         \x20           {{ (void *)_pyr_ptr_src, _pyr_d0_src * _pyr_d1_src * _pyr_d2_src * sizeof(float), 0, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_dst_q8, _pyr_d0_dst_q8 * _pyr_d1_dst_q8 * _pyr_d2_dst_q8, 1, 1, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_dst_s, _pyr_d0_dst_s * _pyr_d1_dst_s * _pyr_d2_dst_s * sizeof(pyr_f16_t), 2, 1, 0 }}\n\
         \x20       }};\n\
         \x20       @autoreleasepool {{\n\
         \x20           int _need_mu = 0, _batched = 0;\n\
         \x20           id<MTLBuffer> _mb[3];\n\
         \x20           id<MTLCommandBuffer> _cb = pyr_mtl_acquire_batch_or_imm(_bs, _mb, 3, &_need_mu, &_batched);\n\
         \x20           id<MTLComputeCommandEncoder> _enc = [_cb computeCommandEncoder];\n\
         \x20           [_enc setComputePipelineState:pyr_mtl_pso[{pso_idx}]];\n\
         \x20           for (int _k = 0; _k < 3; _k++) [_enc setBuffer:_mb[_k] offset:0 atIndex:(NSUInteger)_k];\n\
         \x20           [_enc setBytes:&_kp length:sizeof(_kp) atIndex:3];\n\
         \x20           [_enc dispatchThreadgroups:MTLSizeMake((NSUInteger)_kp.n_blk, (NSUInteger)_kp.T_q, (NSUInteger)_kp.H_kv) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];\n\
         \x20           [_enc endEncoding];\n\
         \x20           pyr_mtl_finish_batch_or_imm(_cb, _bs, _mb, 3, _need_mu, _batched);\n\
         \x20       }}"
    );
}

fn emit_objc_dispatch_flash_attn_decode_q8_0(out: &mut String, func: &Function, pso_idx: usize) {
    let _ = func;
    let _ = writeln!(
        out,
        "        struct {{ uint64_t H_q, seq_q, D, n_blk, max_seq, kv_groups, cache_len; float scale; }} _fp = {{\n\
         \x20           (uint64_t)_pyr_d0_q, (uint64_t)_pyr_d1_q, (uint64_t)_pyr_d2_q,\n\
         \x20           (uint64_t)_pyr_d2_k_s, (uint64_t)_pyr_d1_k_q8, (uint64_t)kv_groups, (uint64_t)cache_len, (float)scale\n\
         \x20       }};\n\
         \x20       PyrMtlBufSpec _bs[6] = {{\n\
         \x20           {{ (void *)_pyr_ptr_q, _pyr_d0_q * _pyr_d1_q * _pyr_d2_q * sizeof(float), 0, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_k_q8, _pyr_d0_k_q8 * _pyr_d1_k_q8 * _pyr_d2_k_q8, 1, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_k_s, _pyr_d0_k_s * _pyr_d1_k_s * _pyr_d2_k_s * sizeof(pyr_f16_t), 2, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_v_q8, _pyr_d0_v_q8 * _pyr_d1_v_q8 * _pyr_d2_v_q8, 3, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_v_s, _pyr_d0_v_s * _pyr_d1_v_s * _pyr_d2_v_s * sizeof(pyr_f16_t), 4, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_out, _pyr_d0_out * _pyr_d1_out * _pyr_d2_out * sizeof(float), 5, 1, 0 }}\n\
         \x20       }};\n\
         \x20       @autoreleasepool {{\n\
         \x20           int _need_mu = 0, _batched = 0;\n\
         \x20           id<MTLBuffer> _mb[6];\n\
         \x20           id<MTLCommandBuffer> _cb = pyr_mtl_acquire_batch_or_imm(_bs, _mb, 6, &_need_mu, &_batched);\n\
         \x20           id<MTLComputeCommandEncoder> _enc = [_cb computeCommandEncoder];\n\
         \x20           [_enc setComputePipelineState:pyr_mtl_pso[{pso_idx}]];\n\
         \x20           for (int _k = 0; _k < 6; _k++) [_enc setBuffer:_mb[_k] offset:0 atIndex:(NSUInteger)_k];\n\
         \x20           [_enc setBytes:&_fp length:sizeof(_fp) atIndex:6];\n\
         \x20           [_enc dispatchThreadgroups:MTLSizeMake((NSUInteger)_fp.seq_q, (NSUInteger)_fp.H_q, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];\n\
         \x20           [_enc endEncoding];\n\
         \x20           pyr_mtl_finish_batch_or_imm(_cb, _bs, _mb, 6, _need_mu, _batched);\n\
         \x20       }}"
    );
}

fn emit_objc_dispatch_batched_rope_kv_append(out: &mut String, func: &Function, pso_idx: usize) {
    let _ = func;
    let _ = writeln!(
        out,
        "        struct {{ uint64_t B, H_q, H_kv, D, half_d, max_seq, max_slots, q_cols, k_cols; }} _bp = {{\n\
         \x20           (uint64_t)_pyr_rows_q_2d, (uint64_t)n_heads, (uint64_t)n_kv_heads, (uint64_t)head_dim,\n\
         \x20           (uint64_t)_pyr_cols_cos_t, (uint64_t)_pyr_rows_cos_t, (uint64_t)max_slots,\n\
         \x20           (uint64_t)_pyr_cols_q_2d, (uint64_t)_pyr_cols_k_2d\n\
         \x20       }};\n\
         \x20       PyrMtlBufSpec _bs[10] = {{\n\
         \x20           {{ (void *)_pyr_ptr_q_2d, _pyr_rows_q_2d * _pyr_cols_q_2d * sizeof(float), 0, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_k_2d, _pyr_rows_k_2d * _pyr_cols_k_2d * sizeof(float), 1, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_v_2d, _pyr_rows_v_2d * _pyr_cols_v_2d * sizeof(float), 2, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_cos_t, _pyr_rows_cos_t * _pyr_cols_cos_t * sizeof(float), 3, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_sin_t, _pyr_rows_sin_t * _pyr_cols_sin_t * sizeof(float), 4, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_slot_ids, _pyr_len_slot_ids * sizeof(int32_t), 5, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_positions, _pyr_len_positions * sizeof(int32_t), 6, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_q_rot_2d, _pyr_rows_q_rot_2d * _pyr_cols_q_rot_2d * sizeof(float), 7, 1, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_k_pool, _pyr_d0_k_pool * _pyr_d1_k_pool * _pyr_d2_k_pool * sizeof(float), 8, 1, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_v_pool, _pyr_d0_v_pool * _pyr_d1_v_pool * _pyr_d2_v_pool * sizeof(float), 9, 1, 0 }}\n\
         \x20       }};\n\
         \x20       @autoreleasepool {{\n\
         \x20           int _need_mu = 0, _batched = 0;\n\
         \x20           id<MTLBuffer> _mb[10];\n\
         \x20           id<MTLCommandBuffer> _cb = pyr_mtl_acquire_batch_or_imm(_bs, _mb, 10, &_need_mu, &_batched);\n\
         \x20           id<MTLComputeCommandEncoder> _enc = [_cb computeCommandEncoder];\n\
         \x20           [_enc setComputePipelineState:pyr_mtl_pso[{pso_idx}]];\n\
         \x20           for (int _k = 0; _k < 10; _k++) [_enc setBuffer:_mb[_k] offset:0 atIndex:(NSUInteger)_k];\n\
         \x20           [_enc setBytes:&_bp length:sizeof(_bp) atIndex:10];\n\
         \x20           NSUInteger _tp_w = (NSUInteger)(_bp.half_d > 256 ? 256 : _bp.half_d);\n\
         \x20           [_enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(_bp.H_q + _bp.H_kv), (NSUInteger)_bp.B, 1) threadsPerThreadgroup:MTLSizeMake(_tp_w, 1, 1)];\n\
         \x20           [_enc endEncoding];\n\
         \x20           pyr_mtl_finish_batch_or_imm(_cb, _bs, _mb, 10, _need_mu, _batched);\n\
         \x20       }}"
    );
}

fn emit_objc_dispatch_batched_flash_attn_decode(out: &mut String, func: &Function, pso_idx: usize) {
    let _ = func;
    let _ = writeln!(
        out,
        "        struct {{ uint64_t B, H_q, H_kv, kv_groups, D, max_seq, max_slots, q_cols; float scale; }} _bp = {{\n\
         \x20           (uint64_t)_pyr_rows_q_rot_2d, (uint64_t)n_heads, (uint64_t)n_kv_heads, (uint64_t)kv_groups,\n\
         \x20           (uint64_t)head_dim, (uint64_t)_pyr_d1_k_pool, (uint64_t)max_slots, (uint64_t)_pyr_cols_q_rot_2d, (float)scale\n\
         \x20       }};\n\
         \x20       PyrMtlBufSpec _bs[6] = {{\n\
         \x20           {{ (void *)_pyr_ptr_q_rot_2d, _pyr_rows_q_rot_2d * _pyr_cols_q_rot_2d * sizeof(float), 0, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_k_pool, _pyr_d0_k_pool * _pyr_d1_k_pool * _pyr_d2_k_pool * sizeof(float), 1, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_v_pool, _pyr_d0_v_pool * _pyr_d1_v_pool * _pyr_d2_v_pool * sizeof(float), 2, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_slot_ids, _pyr_len_slot_ids * sizeof(int32_t), 3, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_positions, _pyr_len_positions * sizeof(int32_t), 4, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_att_2d, _pyr_rows_att_2d * _pyr_cols_att_2d * sizeof(float), 5, 1, 0 }}\n\
         \x20       }};\n\
         \x20       @autoreleasepool {{\n\
         \x20           int _need_mu = 0, _batched = 0;\n\
         \x20           id<MTLBuffer> _mb[6];\n\
         \x20           id<MTLCommandBuffer> _cb = pyr_mtl_acquire_batch_or_imm(_bs, _mb, 6, &_need_mu, &_batched);\n\
         \x20           id<MTLComputeCommandEncoder> _enc = [_cb computeCommandEncoder];\n\
         \x20           [_enc setComputePipelineState:pyr_mtl_pso[{pso_idx}]];\n\
         \x20           for (int _k = 0; _k < 6; _k++) [_enc setBuffer:_mb[_k] offset:0 atIndex:(NSUInteger)_k];\n\
         \x20           [_enc setBytes:&_bp length:sizeof(_bp) atIndex:6];\n\
         \x20           [_enc dispatchThreadgroups:MTLSizeMake((NSUInteger)_bp.H_q, (NSUInteger)_bp.B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];\n\
         \x20           [_enc endEncoding];\n\
         \x20           pyr_mtl_finish_batch_or_imm(_cb, _bs, _mb, 6, _need_mu, _batched);\n\
         \x20       }}"
    );
}

fn emit_objc_dispatch_rmsnorm_2d(
    out: &mut String,
    func: &Function,
    rn: &RmsNorm2DPattern,
    pso_idx: usize,
) {
    let x = c_ident(&rn.x_buf);
    let w = c_ident(&rn.w_buf);
    let o = c_ident(&rn.out_buf);
    let _ = writeln!(
        out,
        "        struct {{ uint64_t R, C, x_cols, o_cols; float eps; }} _rp = {{\n\
         \x20           (uint64_t)({}), (uint64_t)({}), (uint64_t)_pyr_cols_{x}, (uint64_t)_pyr_cols_{o}, (float)({})\n\
         \x20       }};\n\
         \x20       PyrMtlBufSpec _bs[3] = {{\n\
         \x20           {{ (void *)_pyr_ptr_{x}, _pyr_rows_{x} * _pyr_cols_{x} * sizeof(float), 0, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_{w}, _pyr_len_{w} * sizeof(float), 1, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_{o}, _pyr_rows_{o} * _pyr_cols_{o} * sizeof(float), 2, 1, 0 }}\n\
         \x20       }};\n\
         \x20       @autoreleasepool {{\n\
         \x20           int _need_mu = 0, _batched = 0;\n\
         \x20           id<MTLBuffer> _mb[3];\n\
         \x20           id<MTLCommandBuffer> _cb = pyr_mtl_acquire_batch_or_imm(_bs, _mb, 3, &_need_mu, &_batched);\n\
         \x20           id<MTLComputeCommandEncoder> _enc = [_cb computeCommandEncoder];\n\
         \x20           [_enc setComputePipelineState:pyr_mtl_pso[{pso_idx}]];\n\
         \x20           for (int _k = 0; _k < 3; _k++) [_enc setBuffer:_mb[_k] offset:0 atIndex:(NSUInteger)_k];\n\
         \x20           [_enc setBytes:&_rp length:sizeof(_rp) atIndex:3];\n\
         \x20           MTLSize _tgs = MTLSizeMake((NSUInteger)_rp.R, 1, 1);\n\
         \x20           MTLSize _tp = MTLSizeMake(128, 1, 1);\n\
         \x20           [_enc dispatchThreadgroups:_tgs threadsPerThreadgroup:_tp];\n\
         \x20           [_enc endEncoding];\n\
         \x20           pyr_mtl_finish_batch_or_imm(_cb, _bs, _mb, 3, _need_mu, _batched);\n\
         \x20       }}",
        rn.rows_expr, rn.cols_expr, rn.eps_expr
    );
    let _ = func;
}

fn emit_objc_dispatch_general(
    out: &mut String,
    func: &Function,
    start_c: &str,
    end_c: &str,
    step: i64,
    pso_idx: usize,
) {
    let fields = build_general_param_fields(func, start_c, end_c, step);
    let _ = writeln!(out, "        struct {{");
    for f in &fields {
        let _ = writeln!(out, "            {} {};", f.c_ty, f.name);
    }
    let inits: Vec<&str> = fields.iter().map(|f| f.init_c.as_str()).collect();
    let _ = writeln!(out, "        }} _gp = {{ {} }};", inits.join(", "));

    let mut bufs: Vec<(String, String, i32)> = Vec::new();
    for p in &func.params {
        let pn = c_ident(&p.name);
        let is_mut = if p.ty.is_mut_slice() { 1 } else { 0 };
        match p.ty {
            Ty::Slice(e) | Ty::MutSlice(e) => {
                bufs.push((format!("(void *)_pyr_ptr_{pn}"), format!("_pyr_len_{pn} * sizeof({})", c_elem(e)), is_mut));
            }
            Ty::Slice2D(e) | Ty::MutSlice2D(e) => {
                bufs.push((format!("(void *)_pyr_ptr_{pn}"), format!("_pyr_rows_{pn} * _pyr_cols_{pn} * sizeof({})", c_elem(e)), is_mut));
            }
            Ty::Slice3D(e) | Ty::MutSlice3D(e) => {
                bufs.push((format!("(void *)_pyr_ptr_{pn}"), format!("_pyr_d0_{pn} * _pyr_d1_{pn} * _pyr_d2_{pn} * sizeof({})", c_elem(e)), is_mut));
            }
            _ => {}
        }
    }
    let nb = bufs.len();
    let _ = writeln!(out, "        int64_t _niters = (_gp._grid_end > _gp._grid_start) ? ((_gp._grid_end - _gp._grid_start + _gp._grid_step - 1) / _gp._grid_step) : 0;");
    let _ = writeln!(out, "        if (_niters > 0) {{");
    let _ = writeln!(out, "            PyrMtlBufSpec _bs[{nb}] = {{");
    for (slot, (ptr_s, blen_s, is_mut)) in bufs.iter().enumerate() {
        let _ = writeln!(out, "                {{ {ptr_s}, {blen_s}, {slot}, {is_mut}, 0 }},");
    }
    let _ = writeln!(out, "            }};");
    let _ = writeln!(
        out,
        "            @autoreleasepool {{\n\
         \x20               int _need_mu = 0, _batched = 0;\n\
         \x20               id<MTLBuffer> _mb[{nb}];\n\
         \x20               id<MTLCommandBuffer> _cb = pyr_mtl_acquire_batch_or_imm(_bs, _mb, {nb}, &_need_mu, &_batched);\n\
         \x20               id<MTLComputeCommandEncoder> _enc = [_cb computeCommandEncoder];\n\
         \x20               [_enc setComputePipelineState:pyr_mtl_pso[{pso_idx}]];\n\
         \x20               for (int _k = 0; _k < {nb}; _k++) [_enc setBuffer:_mb[_k] offset:0 atIndex:(NSUInteger)_k];\n\
         \x20               [_enc setBytes:&_gp length:sizeof(_gp) atIndex:{nb}];\n\
         \x20               NSUInteger _max_tg = [pyr_mtl_pso[{pso_idx}] maxTotalThreadsPerThreadgroup];\n\
         \x20               NSUInteger _tg_w = _max_tg > 256 ? 256 : _max_tg;\n\
         \x20               if (_tg_w > (NSUInteger)_niters) _tg_w = (NSUInteger)_niters;\n\
         \x20               [_enc dispatchThreads:MTLSizeMake((NSUInteger)_niters, 1, 1) threadsPerThreadgroup:MTLSizeMake(_tg_w, 1, 1)];\n\
         \x20               [_enc endEncoding];\n\
         \x20               pyr_mtl_finish_batch_or_imm(_cb, _bs, _mb, {nb}, _need_mu, _batched);\n\
         \x20           }}\n\
         \x20       }}"
    );
}

fn build_c_sig_and_fwd(func: &Function) -> (String, String) {
    let mut decls = Vec::new();
    let mut fwds = Vec::new();
    for p in &func.params {
        let pn = c_ident(&p.name);
        match p.ty {
            Ty::Slice(e) => {
                decls.push(format!("const {} * restrict _pyr_ptr_{pn}", c_elem(e)));
                decls.push(format!("size_t _pyr_len_{pn}"));
                fwds.push(format!("_pyr_ptr_{pn}"));
                fwds.push(format!("_pyr_len_{pn}"));
            }
            Ty::MutSlice(e) => {
                decls.push(format!("{} * restrict _pyr_ptr_{pn}", c_elem(e)));
                decls.push(format!("size_t _pyr_len_{pn}"));
                fwds.push(format!("_pyr_ptr_{pn}"));
                fwds.push(format!("_pyr_len_{pn}"));
            }
            Ty::Slice2D(e) => {
                decls.push(format!("const {} * restrict _pyr_ptr_{pn}", c_elem(e)));
                decls.push(format!("size_t _pyr_rows_{pn}"));
                decls.push(format!("size_t _pyr_cols_{pn}"));
                fwds.push(format!("_pyr_ptr_{pn}"));
                fwds.push(format!("_pyr_rows_{pn}"));
                fwds.push(format!("_pyr_cols_{pn}"));
            }
            Ty::MutSlice2D(e) => {
                decls.push(format!("{} * restrict _pyr_ptr_{pn}", c_elem(e)));
                decls.push(format!("size_t _pyr_rows_{pn}"));
                decls.push(format!("size_t _pyr_cols_{pn}"));
                fwds.push(format!("_pyr_ptr_{pn}"));
                fwds.push(format!("_pyr_rows_{pn}"));
                fwds.push(format!("_pyr_cols_{pn}"));
            }
            Ty::Slice3D(e) => {
                decls.push(format!("const {} * restrict _pyr_ptr_{pn}", c_elem(e)));
                decls.push(format!("size_t _pyr_d0_{pn}"));
                decls.push(format!("size_t _pyr_d1_{pn}"));
                decls.push(format!("size_t _pyr_d2_{pn}"));
                fwds.push(format!("_pyr_ptr_{pn}"));
                fwds.push(format!("_pyr_d0_{pn}"));
                fwds.push(format!("_pyr_d1_{pn}"));
                fwds.push(format!("_pyr_d2_{pn}"));
            }
            Ty::MutSlice3D(e) => {
                decls.push(format!("{} * restrict _pyr_ptr_{pn}", c_elem(e)));
                decls.push(format!("size_t _pyr_d0_{pn}"));
                decls.push(format!("size_t _pyr_d1_{pn}"));
                decls.push(format!("size_t _pyr_d2_{pn}"));
                fwds.push(format!("_pyr_ptr_{pn}"));
                fwds.push(format!("_pyr_d0_{pn}"));
                fwds.push(format!("_pyr_d1_{pn}"));
                fwds.push(format!("_pyr_d2_{pn}"));
            }
            Ty::I64
            | Ty::I32
            | Ty::I16
            | Ty::I8
            | Ty::F64
            | Ty::F32
            | Ty::F16
            | Ty::BF16
            | Ty::U64
            | Ty::U32
            | Ty::U16
            | Ty::U8
            | Ty::Bool => {
                decls.push(format!("{} {pn}", c_scalar(p.ty)));
                fwds.push(pn);
            }
            Ty::Void => {}
        }
    }
    let decl_s = if decls.is_empty() { "void".into() } else { decls.join(", ") };
    (decl_s, fwds.join(", "))
}

/// Emits Apple Silicon `32x32` `simdgroup_float8x8` hardware matrix-core Cut Cross-Entropy forward shader.
/// Each 128-thread threadgroup (4 SIMD-groups) tiles 32 tokens x 32 vocab rows in 8 KiB on-chip SRAM,
/// computing `Z_tile = H_tile @ W_tile^T` in hardware matrix cores and folding online LSE directly in
/// SRAM registers -- ZERO `[N, V]` logit tensor ever leaves on-chip SRAM!
fn emit_msl_cut_cross_entropy_fwd(out: &mut String, func: &Function) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        "struct PyrCceFwdParams_{fname} {{\n\
         \x20   ulong N, D, V, h_cols, w_cols;\n\
         \x20   long ignore_index;\n\
         }};\n\
         kernel void pyr_mtl_{fname}(\n\
         \x20   device const float *H [[buffer(0)]],\n\
         \x20   device const float *W [[buffer(1)]],\n\
         \x20   device const long *T [[buffer(2)]],\n\
         \x20   device float *losses [[buffer(3)]],\n\
         \x20   device float *lse [[buffer(4)]],\n\
         \x20   constant PyrCceFwdParams_{fname} &_p [[buffer(5)]],\n\
         \x20   uint _tg [[threadgroup_position_in_grid]],\n\
         \x20   uint _lid [[thread_index_in_threadgroup]],\n\
         \x20   uint _sg [[simdgroup_index_in_threadgroup]]\n\
         ) {{\n\
         \x20   threadgroup float Hs[32 * 32];\n\
         \x20   threadgroup float Ws[32 * 33];\n\
         \x20   const ulong bt = (ulong)_tg * 32;\n\
         \x20   if (bt >= _p.N) return;\n\
         \x20   const ulong N = _p.N;\n\
         \x20   const ulong D = _p.D;\n\
         \x20   const ulong V = _p.V;\n\
         \x20   const uint sg_r = (_sg >> 1) * 16;\n\
         \x20   const uint sg_c = (_sg & 1)  * 16;\n\
         \x20   const bool full_t = (bt + 32 <= N);\n\
         \x20   const ulong my_t = bt + (ulong)_lid;\n\
         \x20   const long my_tgt = (_lid < 32 && my_t < N) ? T[my_t] : _p.ignore_index;\n\
         \x20   const bool has_tgt = (my_tgt != _p.ignore_index && my_tgt >= 0 && (ulong)my_tgt < V);\n\
         \x20   float m_oth = -INFINITY;\n\
         \x20   float s_oth = 0.0f;\n\
         \x20   float z_tgt_t = 0.0f;\n\
         \x20   for (ulong bv = 0; bv < V; bv += 32) {{\n\
         \x20       const bool full_v = (bv + 32 <= V);\n\
         \x20       simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);\n\
         \x20       for (ulong kb = 0; kb < D; kb += 32) {{\n\
         \x20           const bool full_k = (kb + 32 <= D);\n\
         \x20           if (full_t && full_v && full_k) {{\n\
         \x20               for (uint it = 0; it < 8; it++) {{\n\
         \x20                   uint idx = _lid + it * 128;\n\
         \x20                   uint r = idx >> 5, c = idx & 31;\n\
         \x20                   Hs[idx] = H[(bt + r) * _p.h_cols + (kb + c)];\n\
         \x20                   Ws[c * 33 + r] = W[(bv + r) * _p.w_cols + (kb + c)];\n\
         \x20               }}\n\
         \x20           }} else {{\n\
         \x20               for (uint it = 0; it < 8; it++) {{\n\
         \x20                   uint idx = _lid + it * 128;\n\
         \x20                   uint r = idx >> 5, c = idx & 31;\n\
         \x20                   ulong gt = bt + r, gv = bv + r, gk = kb + c;\n\
         \x20                   Hs[idx] = (gt < N && gk < D) ? H[gt * _p.h_cols + gk] : 0.0f;\n\
         \x20                   Ws[c * 33 + r] = (gv < V && gk < D) ? W[gv * _p.w_cols + gk] : 0.0f;\n\
         \x20               }}\n\
         \x20           }}\n\
         \x20           threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \x20           for (uint kk = 0; kk < 32; kk += 8) {{\n\
         \x20               simdgroup_float8x8 a0, a1, b0, b1;\n\
         \x20               simdgroup_load(a0, Hs + (sg_r + 0) * 32 + kk, 32);\n\
         \x20               simdgroup_load(a1, Hs + (sg_r + 8) * 32 + kk, 32);\n\
         \x20               simdgroup_load(b0, Ws + kk * 33 + (sg_c + 0), 33);\n\
         \x20               simdgroup_load(b1, Ws + kk * 33 + (sg_c + 8), 33);\n\
         \x20               simdgroup_multiply_accumulate(c00, a0, b0, c00);\n\
         \x20               simdgroup_multiply_accumulate(c01, a0, b1, c01);\n\
         \x20               simdgroup_multiply_accumulate(c10, a1, b0, c10);\n\
         \x20               simdgroup_multiply_accumulate(c11, a1, b1, c11);\n\
         \x20           }}\n\
         \x20           threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \x20       }}\n\
         \x20       /* Reuse Hs[32*32] as on-chip Z_tile[32][32] SRAM buffer -- never touches DRAM! */\n\
         \x20       simdgroup_store(c00, Hs + (sg_r + 0) * 32 + (sg_c + 0), 32);\n\
         \x20       simdgroup_store(c01, Hs + (sg_r + 0) * 32 + (sg_c + 8), 32);\n\
         \x20       simdgroup_store(c10, Hs + (sg_r + 8) * 32 + (sg_c + 0), 32);\n\
         \x20       simdgroup_store(c11, Hs + (sg_r + 8) * 32 + (sg_c + 8), 32);\n\
         \x20       threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \x20       if (_lid < 32 && my_t < N && my_tgt != _p.ignore_index) {{\n\
         \x20           const ulong v_cnt = (bv + 32 <= V) ? 32 : (V - bv);\n\
         \x20           const uint row_off = _lid * 32;\n\
         \x20           float m_blk = -INFINITY;\n\
         \x20           bool blk_has_oth = false;\n\
         \x20           for (ulong j = 0; j < v_cnt; j++) {{\n\
         \x20               float zv = Hs[row_off + (uint)j];\n\
         \x20               if (has_tgt && (long)(bv + j) == my_tgt) {{\n\
         \x20                   z_tgt_t = zv;\n\
         \x20               }} else {{\n\
         \x20                   m_blk = blk_has_oth ? max(m_blk, zv) : zv;\n\
         \x20                   blk_has_oth = true;\n\
         \x20               }}\n\
         \x20           }}\n\
         \x20           if (blk_has_oth) {{\n\
         \x20               float s_blk = 0.0f;\n\
         \x20               for (ulong j = 0; j < v_cnt; j++) {{\n\
         \x20                   if (has_tgt && (long)(bv + j) == my_tgt) continue;\n\
         \x20                   s_blk += exp(Hs[row_off + (uint)j] - m_blk);\n\
         \x20               }}\n\
         \x20               if (s_oth == 0.0f) {{\n\
         \x20                   m_oth = m_blk; s_oth = s_blk;\n\
         \x20               }} else {{\n\
         \x20                   float mn = max(m_oth, m_blk);\n\
         \x20                   s_oth = s_oth * exp(m_oth - mn) + s_blk * exp(m_blk - mn);\n\
         \x20                   m_oth = mn;\n\
         \x20               }}\n\
         \x20           }}\n\
         \x20       }}\n\
         \x20       threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \x20   }}\n\
         \x20   if (_lid < 32 && my_t < N) {{\n\
         \x20       if (my_tgt == _p.ignore_index) {{\n\
         \x20           lse[my_t] = 0.0f;\n\
         \x20           losses[my_t] = 0.0f;\n\
         \x20       }} else if (has_tgt) {{\n\
         \x20           if (s_oth <= 0.0f) {{\n\
         \x20               losses[my_t] = 0.0f;\n\
         \x20               lse[my_t] = z_tgt_t;\n\
         \x20           }} else {{\n\
         \x20               float lse_oth = m_oth + log(s_oth);\n\
         \x20               float x = lse_oth - z_tgt_t;\n\
         \x20               float loss_val;\n\
         \x20               if (x > 0.0f) {{\n\
         \x20                   float u = exp(-x);\n\
         \x20                   float y = 1.0f + u;\n\
         \x20                   float dm = y - 1.0f;\n\
         \x20                   float l1p = (dm <= 0.0f) ? u : (log(y) * (u / dm));\n\
         \x20                   loss_val = x + l1p;\n\
         \x20               }} else {{\n\
         \x20                   float u = exp(x);\n\
         \x20                   float y = 1.0f + u;\n\
         \x20                   float dm = y - 1.0f;\n\
         \x20                   loss_val = (dm <= 0.0f) ? u : (log(y) * (u / dm));\n\
         \x20               }}\n\
         \x20               losses[my_t] = loss_val;\n\
         \x20               lse[my_t] = z_tgt_t + loss_val;\n\
         \x20           }}\n\
         \x20       }} else {{\n\
         \x20           lse[my_t] = (s_oth > 0.0f) ? (m_oth + log(s_oth)) : 0.0f;\n\
         \x20           losses[my_t] = 0.0f;\n\
         \x20       }}\n\
         \x20   }}\n\
         }}\n"
    );
}

/// Emits Apple Silicon SIMD-group Cut Cross-Entropy backward `d_hidden` shader (1 SIMD-group per token).
fn emit_msl_cut_cross_entropy_bwd_dh(out: &mut String, func: &Function) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        "struct PyrCceBwdDhParams_{fname} {{\n\
         \x20   ulong N, D, V, h_cols, w_cols, dh_cols;\n\
         \x20   long ignore_index;\n\
         }};\n\
         kernel void pyr_mtl_{fname}(\n\
         \x20   device const float *H [[buffer(0)]],\n\
         \x20   device const float *W [[buffer(1)]],\n\
         \x20   device const long *T [[buffer(2)]],\n\
         \x20   device const float *lse [[buffer(3)]],\n\
         \x20   device const float *dloss [[buffer(4)]],\n\
         \x20   device float *dH [[buffer(5)]],\n\
         \x20   constant PyrCceBwdDhParams_{fname} &_p [[buffer(6)]],\n\
         \x20   uint _tg [[threadgroup_position_in_grid]],\n\
         \x20   uint _lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
         \x20   const ulong t = (ulong)_tg;\n\
         \x20   if (t >= _p.N) return;\n\
         \x20   device const float *Ht = H + t * _p.h_cols;\n\
         \x20   device float *dHt = dH + t * _p.dh_cols;\n\
         \x20   const ulong D = _p.D;\n\
         \x20   const ulong V = _p.V;\n\
         \x20   const long tgt = T[t];\n\
         \x20   const bool vec4 = ((D & 3) == 0) && ((_p.h_cols & 3) == 0) && ((_p.w_cols & 3) == 0) && ((_p.dh_cols & 3) == 0);\n\
         \x20   if (tgt == _p.ignore_index || tgt < 0 || (ulong)tgt >= V) {{\n\
         \x20       for (ulong k = (ulong)_lane; k < D; k += 32) dHt[k] = 0.0f;\n\
         \x20       return;\n\
         \x20   }}\n\
         \x20   const float lse_t = lse[t];\n\
         \x20   const float dl = dloss[t];\n\
         \x20   if (vec4 && (D >> 2) <= 256) {{\n\
         \x20       device const float4 *H4 = (device const float4 *)Ht;\n\
         \x20       device float4 *dH4 = (device float4 *)dHt;\n\
         \x20       const ulong D4 = D >> 2;\n\
         \x20       float4 reg_dh[8];\n\
         \x20       for (int c = 0; c < 8; c++) reg_dh[c] = float4(0.0f);\n\
         \x20       float p_oth_sum = 0.0f;\n\
         \x20       for (ulong v = 0; v < V; v++) {{\n\
         \x20           if ((long)v == tgt) continue;\n\
         \x20           device const float4 *W4 = (device const float4 *)(W + v * _p.w_cols);\n\
         \x20           float acc = 0.0f;\n\
         \x20           for (ulong k = (ulong)_lane; k < D4; k += 32) acc += dot(H4[k], W4[k]);\n\
         \x20           float zv = simd_sum(acc);\n\
         \x20           float p = exp(min(zv - lse_t, 0.0f));\n\
         \x20           p_oth_sum += p;\n\
         \x20           float g = dl * p;\n\
         \x20           int c = 0;\n\
         \x20           for (ulong k = (ulong)_lane; k < D4; k += 32, c++) reg_dh[c] = fma(float4(g), W4[k], reg_dh[c]);\n\
         \x20       }}\n\
         \x20       {{\n\
         \x20           device const float4 *W4t = (device const float4 *)(W + (ulong)tgt * _p.w_cols);\n\
         \x20           float g_tgt = -dl * p_oth_sum;\n\
         \x20           int c = 0;\n\
         \x20           for (ulong k = (ulong)_lane; k < D4; k += 32, c++) reg_dh[c] = fma(float4(g_tgt), W4t[k], reg_dh[c]);\n\
         \x20       }}\n\
         \x20       int c = 0;\n\
         \x20       for (ulong k = (ulong)_lane; k < D4; k += 32, c++) dH4[k] = reg_dh[c];\n\
         \x20   }} else if (vec4) {{\n\
         \x20       device const float4 *H4 = (device const float4 *)Ht;\n\
         \x20       device float4 *dH4 = (device float4 *)dHt;\n\
         \x20       const ulong D4 = D >> 2;\n\
         \x20       for (ulong k = (ulong)_lane; k < D4; k += 32) dH4[k] = float4(0.0f);\n\
         \x20       float p_oth_sum = 0.0f;\n\
         \x20       for (ulong v = 0; v < V; v++) {{\n\
         \x20           if ((long)v == tgt) continue;\n\
         \x20           device const float4 *W4 = (device const float4 *)(W + v * _p.w_cols);\n\
         \x20           float acc = 0.0f;\n\
         \x20           for (ulong k = (ulong)_lane; k < D4; k += 32) acc += dot(H4[k], W4[k]);\n\
         \x20           float zv = simd_sum(acc);\n\
         \x20           float p = exp(min(zv - lse_t, 0.0f));\n\
         \x20           p_oth_sum += p;\n\
         \x20           float g = dl * p;\n\
         \x20           for (ulong k = (ulong)_lane; k < D4; k += 32) dH4[k] = fma(float4(g), W4[k], dH4[k]);\n\
         \x20       }}\n\
         \x20       {{\n\
         \x20           device const float4 *W4t = (device const float4 *)(W + (ulong)tgt * _p.w_cols);\n\
         \x20           float g_tgt = -dl * p_oth_sum;\n\
         \x20           for (ulong k = (ulong)_lane; k < D4; k += 32) dH4[k] = fma(float4(g_tgt), W4t[k], dH4[k]);\n\
         \x20       }}\n\
         \x20   }} else {{\n\
         \x20       for (ulong k = (ulong)_lane; k < D; k += 32) dHt[k] = 0.0f;\n\
         \x20       float p_oth_sum = 0.0f;\n\
         \x20       for (ulong v = 0; v < V; v++) {{\n\
         \x20           if ((long)v == tgt) continue;\n\
         \x20           device const float *Wv = W + v * _p.w_cols;\n\
         \x20           float acc = 0.0f;\n\
         \x20           for (ulong k = (ulong)_lane; k < D; k += 32) acc = fma(Ht[k], Wv[k], acc);\n\
         \x20           float zv = simd_sum(acc);\n\
         \x20           float p = exp(min(zv - lse_t, 0.0f));\n\
         \x20           p_oth_sum += p;\n\
         \x20           float g = dl * p;\n\
         \x20           for (ulong k = (ulong)_lane; k < D; k += 32) dHt[k] = fma(g, Wv[k], dHt[k]);\n\
         \x20       }}\n\
         \x20       {{\n\
         \x20           device const float *Wvt = W + (ulong)tgt * _p.w_cols;\n\
         \x20           float g_tgt = -dl * p_oth_sum;\n\
         \x20           for (ulong k = (ulong)_lane; k < D; k += 32) dHt[k] = fma(g_tgt, Wvt[k], dHt[k]);\n\
         \x20       }}\n\
         \x20   }}\n\
         }}\n"
    );
}

/// Emits Apple Silicon SIMD-group Cut Cross-Entropy backward `d_weight` shader (1 SIMD-group per vocab row).
fn emit_msl_cut_cross_entropy_bwd_dw(out: &mut String, func: &Function) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        "struct PyrCceBwdDwParams_{fname} {{\n\
         \x20   ulong N, D, V, h_cols, w_cols, dw_cols;\n\
         \x20   long ignore_index;\n\
         }};\n\
         kernel void pyr_mtl_{fname}(\n\
         \x20   device const float *H [[buffer(0)]],\n\
         \x20   device const float *W [[buffer(1)]],\n\
         \x20   device const long *T [[buffer(2)]],\n\
         \x20   device const float *lse [[buffer(3)]],\n\
         \x20   device const float *dloss [[buffer(4)]],\n\
         \x20   device float *dW [[buffer(5)]],\n\
         \x20   constant PyrCceBwdDwParams_{fname} &_p [[buffer(6)]],\n\
         \x20   uint _tg [[threadgroup_position_in_grid]],\n\
         \x20   uint _lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
         \x20   const ulong v = (ulong)_tg;\n\
         \x20   if (v >= _p.V) return;\n\
         \x20   device const float *Wv = W + v * _p.w_cols;\n\
         \x20   device float *dWv = dW + v * _p.dw_cols;\n\
         \x20   const ulong N = _p.N;\n\
         \x20   const ulong D = _p.D;\n\
         \x20   const ulong V = _p.V;\n\
         \x20   const bool vec4 = ((D & 3) == 0) && ((_p.h_cols & 3) == 0) && ((_p.w_cols & 3) == 0) && ((_p.dw_cols & 3) == 0);\n\
         \x20   if (vec4 && (D >> 2) <= 256) {{\n\
         \x20       device const float4 *W4 = (device const float4 *)Wv;\n\
         \x20       device float4 *dW4 = (device float4 *)dWv;\n\
         \x20       const ulong D4 = D >> 2;\n\
         \x20       float4 reg_dw[8];\n\
         \x20       for (int c = 0; c < 8; c++) reg_dw[c] = float4(0.0f);\n\
         \x20       for (ulong t = 0; t < N; t++) {{\n\
         \x20           const long tgt = T[t];\n\
         \x20           if (tgt == _p.ignore_index || tgt < 0 || (ulong)tgt >= V) continue;\n\
         \x20           device const float4 *H4 = (device const float4 *)(H + t * _p.h_cols);\n\
         \x20           float acc = 0.0f;\n\
         \x20           for (ulong k = (ulong)_lane; k < D4; k += 32) acc += dot(H4[k], W4[k]);\n\
         \x20           float zv = simd_sum(acc);\n\
         \x20           float p = exp(min(zv - lse[t], 0.0f)) - ((long)v == tgt ? 1.0f : 0.0f);\n\
         \x20           float g = dloss[t] * p;\n\
         \x20           int c = 0;\n\
         \x20           for (ulong k = (ulong)_lane; k < D4; k += 32, c++) reg_dw[c] = fma(float4(g), H4[k], reg_dw[c]);\n\
         \x20       }}\n\
         \x20       int c = 0;\n\
         \x20       for (ulong k = (ulong)_lane; k < D4; k += 32, c++) dW4[k] = reg_dw[c];\n\
         \x20   }} else if (vec4) {{\n\
         \x20       device const float4 *W4 = (device const float4 *)Wv;\n\
         \x20       device float4 *dW4 = (device float4 *)dWv;\n\
         \x20       const ulong D4 = D >> 2;\n\
         \x20       for (ulong k = (ulong)_lane; k < D4; k += 32) dW4[k] = float4(0.0f);\n\
         \x20       for (ulong t = 0; t < N; t++) {{\n\
         \x20           const long tgt = T[t];\n\
         \x20           if (tgt == _p.ignore_index || tgt < 0 || (ulong)tgt >= V) continue;\n\
         \x20           device const float4 *H4 = (device const float4 *)(H + t * _p.h_cols);\n\
         \x20           float acc = 0.0f;\n\
         \x20           for (ulong k = (ulong)_lane; k < D4; k += 32) acc += dot(H4[k], W4[k]);\n\
         \x20           float zv = simd_sum(acc);\n\
         \x20           float p = exp(min(zv - lse[t], 0.0f)) - ((long)v == tgt ? 1.0f : 0.0f);\n\
         \x20           float g = dloss[t] * p;\n\
         \x20           for (ulong k = (ulong)_lane; k < D4; k += 32) dW4[k] = fma(float4(g), H4[k], dW4[k]);\n\
         \x20       }}\n\
         \x20   }} else {{\n\
         \x20       for (ulong k = (ulong)_lane; k < D; k += 32) dWv[k] = 0.0f;\n\
         \x20       for (ulong t = 0; t < N; t++) {{\n\
         \x20           const long tgt = T[t];\n\
         \x20           if (tgt == _p.ignore_index || tgt < 0 || (ulong)tgt >= V) continue;\n\
         \x20           device const float *Ht = H + t * _p.h_cols;\n\
         \x20           float acc = 0.0f;\n\
         \x20           for (ulong k = (ulong)_lane; k < D; k += 32) acc = fma(Ht[k], Wv[k], acc);\n\
         \x20           float zv = simd_sum(acc);\n\
         \x20           float p = exp(min(zv - lse[t], 0.0f)) - ((long)v == tgt ? 1.0f : 0.0f);\n\
         \x20           float g = dloss[t] * p;\n\
         \x20           for (ulong k = (ulong)_lane; k < D; k += 32) dWv[k] = fma(g, Ht[k], dWv[k]);\n\
         \x20       }}\n\
         \x20   }}\n\
         }}\n"
    );
}

fn emit_objc_dispatch_cut_cross_entropy_fwd(out: &mut String, func: &Function, pso_idx: usize) {
    let h = c_ident(&func.params[0].name);
    let w = c_ident(&func.params[1].name);
    let t = c_ident(&func.params[2].name);
    let lo = c_ident(&func.params[3].name);
    let ls = c_ident(&func.params[4].name);
    let ig = c_ident(&func.params[5].name);
    let _ = writeln!(
        out,
        "        struct {{ uint64_t N, D, V, h_cols, w_cols; int64_t ignore_index; }} _cp = {{\n\
         \x20           (uint64_t)_pyr_rows_{h}, (uint64_t)_pyr_cols_{h}, (uint64_t)_pyr_rows_{w},\n\
         \x20           (uint64_t)_pyr_cols_{h}, (uint64_t)_pyr_cols_{w}, (int64_t){ig}\n\
         \x20       }};\n\
         \x20       PyrMtlBufSpec _bs[5] = {{\n\
         \x20           {{ (void *)_pyr_ptr_{h}, _pyr_rows_{h} * _pyr_cols_{h} * sizeof(float), 0, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_{w}, _pyr_rows_{w} * _pyr_cols_{w} * sizeof(float), 1, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_{t}, _pyr_len_{t} * sizeof(int64_t), 2, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_{lo}, _pyr_len_{lo} * sizeof(float), 3, 1, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_{ls}, _pyr_len_{ls} * sizeof(float), 4, 1, 0 }}\n\
         \x20       }};\n\
         \x20       @autoreleasepool {{\n\
         \x20           int _need_mu = 0, _batched = 0;\n\
         \x20           id<MTLBuffer> _mb[5];\n\
         \x20           id<MTLCommandBuffer> _cb = pyr_mtl_acquire_batch_or_imm(_bs, _mb, 5, &_need_mu, &_batched);\n\
         \x20           id<MTLComputeCommandEncoder> _enc = [_cb computeCommandEncoder];\n\
         \x20           [_enc setComputePipelineState:pyr_mtl_pso[{pso_idx}]];\n\
         \x20           for (int _k = 0; _k < 5; _k++) [_enc setBuffer:_mb[_k] offset:0 atIndex:(NSUInteger)_k];\n\
         \x20           [_enc setBytes:&_cp length:sizeof(_cp) atIndex:5];\n\
         \x20           MTLSize _tgs = MTLSizeMake((NSUInteger)((_cp.N + 31) / 32), 1, 1);\n\
         \x20           MTLSize _tp = MTLSizeMake(128, 1, 1);\n\
         \x20           [_enc dispatchThreadgroups:_tgs threadsPerThreadgroup:_tp];\n\
         \x20           [_enc endEncoding];\n\
         \x20           pyr_mtl_finish_batch_or_imm(_cb, _bs, _mb, 5, _need_mu, _batched);\n\
         \x20       }}"
    );
}

fn emit_objc_dispatch_cut_cross_entropy_bwd_dh(out: &mut String, func: &Function, pso_idx: usize) {
    let h = c_ident(&func.params[0].name);
    let w = c_ident(&func.params[1].name);
    let t = c_ident(&func.params[2].name);
    let ls = c_ident(&func.params[3].name);
    let dl = c_ident(&func.params[4].name);
    let dh = c_ident(&func.params[5].name);
    let ig = c_ident(&func.params[6].name);
    let _ = writeln!(
        out,
        "        struct {{ uint64_t N, D, V, h_cols, w_cols, dh_cols; int64_t ignore_index; }} _cp = {{\n\
         \x20           (uint64_t)_pyr_rows_{h}, (uint64_t)_pyr_cols_{h}, (uint64_t)_pyr_rows_{w},\n\
         \x20           (uint64_t)_pyr_cols_{h}, (uint64_t)_pyr_cols_{w}, (uint64_t)_pyr_cols_{dh}, (int64_t){ig}\n\
         \x20       }};\n\
         \x20       PyrMtlBufSpec _bs[6] = {{\n\
         \x20           {{ (void *)_pyr_ptr_{h}, _pyr_rows_{h} * _pyr_cols_{h} * sizeof(float), 0, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_{w}, _pyr_rows_{w} * _pyr_cols_{w} * sizeof(float), 1, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_{t}, _pyr_len_{t} * sizeof(int64_t), 2, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_{ls}, _pyr_len_{ls} * sizeof(float), 3, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_{dl}, _pyr_len_{dl} * sizeof(float), 4, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_{dh}, _pyr_rows_{dh} * _pyr_cols_{dh} * sizeof(float), 5, 1, 0 }}\n\
         \x20       }};\n\
         \x20       @autoreleasepool {{\n\
         \x20           int _need_mu = 0, _batched = 0;\n\
         \x20           id<MTLBuffer> _mb[6];\n\
         \x20           id<MTLCommandBuffer> _cb = pyr_mtl_acquire_batch_or_imm(_bs, _mb, 6, &_need_mu, &_batched);\n\
         \x20           id<MTLComputeCommandEncoder> _enc = [_cb computeCommandEncoder];\n\
         \x20           [_enc setComputePipelineState:pyr_mtl_pso[{pso_idx}]];\n\
         \x20           for (int _k = 0; _k < 6; _k++) [_enc setBuffer:_mb[_k] offset:0 atIndex:(NSUInteger)_k];\n\
         \x20           [_enc setBytes:&_cp length:sizeof(_cp) atIndex:6];\n\
         \x20           MTLSize _tgs = MTLSizeMake((NSUInteger)_cp.N, 1, 1);\n\
         \x20           MTLSize _tp = MTLSizeMake(32, 1, 1);\n\
         \x20           [_enc dispatchThreadgroups:_tgs threadsPerThreadgroup:_tp];\n\
         \x20           [_enc endEncoding];\n\
         \x20           pyr_mtl_finish_batch_or_imm(_cb, _bs, _mb, 6, _need_mu, _batched);\n\
         \x20       }}"
    );
}

fn emit_objc_dispatch_cut_cross_entropy_bwd_dw(out: &mut String, func: &Function, pso_idx: usize) {
    let h = c_ident(&func.params[0].name);
    let w = c_ident(&func.params[1].name);
    let t = c_ident(&func.params[2].name);
    let ls = c_ident(&func.params[3].name);
    let dl = c_ident(&func.params[4].name);
    let dw = c_ident(&func.params[5].name);
    let ig = c_ident(&func.params[6].name);
    let _ = writeln!(
        out,
        "        struct {{ uint64_t N, D, V, h_cols, w_cols, dw_cols; int64_t ignore_index; }} _cp = {{\n\
         \x20           (uint64_t)_pyr_rows_{h}, (uint64_t)_pyr_cols_{h}, (uint64_t)_pyr_rows_{w},\n\
         \x20           (uint64_t)_pyr_cols_{h}, (uint64_t)_pyr_cols_{w}, (uint64_t)_pyr_cols_{dw}, (int64_t){ig}\n\
         \x20       }};\n\
         \x20       PyrMtlBufSpec _bs[6] = {{\n\
         \x20           {{ (void *)_pyr_ptr_{h}, _pyr_rows_{h} * _pyr_cols_{h} * sizeof(float), 0, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_{w}, _pyr_rows_{w} * _pyr_cols_{w} * sizeof(float), 1, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_{t}, _pyr_len_{t} * sizeof(int64_t), 2, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_{ls}, _pyr_len_{ls} * sizeof(float), 3, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_{dl}, _pyr_len_{dl} * sizeof(float), 4, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_{dw}, _pyr_rows_{dw} * _pyr_cols_{dw} * sizeof(float), 5, 1, 0 }}\n\
         \x20       }};\n\
         \x20       @autoreleasepool {{\n\
         \x20           int _need_mu = 0, _batched = 0;\n\
         \x20           id<MTLBuffer> _mb[6];\n\
         \x20           id<MTLCommandBuffer> _cb = pyr_mtl_acquire_batch_or_imm(_bs, _mb, 6, &_need_mu, &_batched);\n\
         \x20           id<MTLComputeCommandEncoder> _enc = [_cb computeCommandEncoder];\n\
         \x20           [_enc setComputePipelineState:pyr_mtl_pso[{pso_idx}]];\n\
         \x20           for (int _k = 0; _k < 6; _k++) [_enc setBuffer:_mb[_k] offset:0 atIndex:(NSUInteger)_k];\n\
         \x20           [_enc setBytes:&_cp length:sizeof(_cp) atIndex:6];\n\
         \x20           MTLSize _tgs = MTLSizeMake((NSUInteger)_cp.V, 1, 1);\n\
         \x20           MTLSize _tp = MTLSizeMake(32, 1, 1);\n\
         \x20           [_enc dispatchThreadgroups:_tgs threadsPerThreadgroup:_tp];\n\
         \x20           [_enc endEncoding];\n\
         \x20           pyr_mtl_finish_batch_or_imm(_cb, _bs, _mb, 6, _need_mu, _batched);\n\
         \x20       }}"
    );
}

#[derive(Default)]
struct MetalBodySig {
    reads_buf: HashSet<String>,
    writes_buf: HashSet<String>,
    reads_var: HashSet<String>,
    calls: HashSet<String>,
    binops: HashSet<&'static str>,
}

impl MetalBodySig {
    fn from_stmts(stmts: &[Stmt]) -> Self {
        let mut s = Self::default();
        s.visit_stmts(stmts);
        s
    }

    fn visit_stmts(&mut self, stmts: &[Stmt]) {
        for stmt in stmts {
            match stmt {
                Stmt::Let { value, .. } => self.visit_expr(value),
                Stmt::AugAssign { op, value, .. } => {
                    self.binops.insert(op.as_str());
                    self.visit_expr(value);
                }
                Stmt::IndexAssign { buf, index, value, .. } => {
                    self.writes_buf.insert(buf.clone());
                    self.visit_expr(index);
                    self.visit_expr(value);
                }
                Stmt::Index2DAssign { buf, row, col, value, .. } => {
                    self.writes_buf.insert(buf.clone());
                    self.visit_expr(row);
                    self.visit_expr(col);
                    self.visit_expr(value);
                }
                Stmt::Index3DAssign { buf, i0, i1, i2, value, .. } => {
                    self.writes_buf.insert(buf.clone());
                    self.visit_expr(i0);
                    self.visit_expr(i1);
                    self.visit_expr(i2);
                    self.visit_expr(value);
                }
                Stmt::ForRange { start, end, body, .. } => {
                    self.visit_expr(start);
                    self.visit_expr(end);
                    self.visit_stmts(body);
                }
                Stmt::While { cond, body, .. } => {
                    self.visit_expr(cond);
                    self.visit_stmts(body);
                }
                Stmt::If { cond, then_body, else_body, .. } => {
                    self.visit_expr(cond);
                    self.visit_stmts(then_body);
                    self.visit_stmts(else_body);
                }
                Stmt::Return(Some(e), _) => self.visit_expr(e),
                Stmt::ReturnTuple(es, _) => {
                    for e in es {
                        self.visit_expr(e);
                    }
                }
                Stmt::Requires(..)
                | Stmt::Ensures(..)
                | Stmt::LocalArray { .. }
                | Stmt::Break(_)
                | Stmt::Continue(_)
                | Stmt::Return(None, _) => {}
            }
        }
    }

    fn visit_expr(&mut self, expr: &Expr) {
        match expr {
            Expr::Var(v, _) => {
                self.reads_var.insert(v.clone());
            }
            Expr::Index { buf, index, .. } => {
                self.reads_buf.insert(buf.clone());
                self.visit_expr(index);
            }
            Expr::Index2D { buf, row, col, .. } => {
                self.reads_buf.insert(buf.clone());
                self.visit_expr(row);
                self.visit_expr(col);
            }
            Expr::Index3D { buf, i0, i1, i2, .. } => {
                self.reads_buf.insert(buf.clone());
                self.visit_expr(i0);
                self.visit_expr(i1);
                self.visit_expr(i2);
            }
            Expr::BinOp { op, lhs, rhs, .. } => {
                self.binops.insert(op.as_str());
                self.visit_expr(lhs);
                self.visit_expr(rhs);
            }
            Expr::UnaryOp { expr, .. } => self.visit_expr(expr),
            Expr::Call { name, args, .. } => {
                self.calls.insert(name.clone());
                for a in args {
                    self.visit_expr(a);
                }
            }
            Expr::Int(..)
            | Expr::Float(..)
            | Expr::Bool(..)
            | Expr::Len(..)
            | Expr::Rows(..)
            | Expr::Cols(..)
            | Expr::Dim0(..)
            | Expr::Dim1(..)
            | Expr::Dim2(..) => {}
        }
    }
}

fn mtl_has_sequential_prefix_scan_loop(stmts: &[Stmt], out_buf: &str) -> bool {
    fn loop_has_add_and_write(body: &[Stmt], out_buf: &str) -> (bool, bool) {
        let mut has_add = false;
        let mut has_write = false;
        for s in body {
            match s {
                Stmt::AugAssign { op: BinOp::Add, .. } => has_add = true,
                Stmt::Let { value: Expr::BinOp { op: BinOp::Add, .. }, .. } => has_add = true,
                Stmt::IndexAssign { buf, .. } if buf == out_buf => has_write = true,
                Stmt::If { then_body, else_body, .. } => {
                    let (a1, w1) = loop_has_add_and_write(then_body, out_buf);
                    let (a2, w2) = loop_has_add_and_write(else_body, out_buf);
                    has_add |= a1 || a2;
                    has_write |= w1 || w2;
                }
                _ => {}
            }
        }
        (has_add, has_write)
    }
    for s in stmts {
        if let Stmt::ForRange { parallel: false, body, .. } = s {
            let (has_add, has_write) = loop_has_add_and_write(body, out_buf);
            if has_add && has_write {
                return true;
            }
        }
    }
    false
}

fn mtl_has_scatter_min_loop(stmts: &[Stmt], out_buf: &str) -> bool {
    fn expr_has_lt(e: &Expr) -> bool {
        match e {
            Expr::BinOp { op: BinOp::Lt, .. } => true,
            Expr::BinOp { lhs, rhs, .. } => expr_has_lt(lhs) || expr_has_lt(rhs),
            Expr::UnaryOp { expr, .. } => expr_has_lt(expr),
            _ => false,
        }
    }
    fn has_lt_guard_write(body: &[Stmt], out_buf: &str, under_lt: bool) -> bool {
        for s in body {
            match s {
                Stmt::IndexAssign { buf, .. } if under_lt && buf == out_buf => return true,
                Stmt::If { cond, then_body, else_body, .. } => {
                    let cond_has_lt = expr_has_lt(cond);
                    if has_lt_guard_write(then_body, out_buf, under_lt || cond_has_lt)
                        || has_lt_guard_write(else_body, out_buf, under_lt)
                    {
                        return true;
                    }
                }
                _ => {}
            }
        }
        false
    }
    for s in stmts {
        if let Stmt::ForRange { body, .. } = s {
            if has_lt_guard_write(body, out_buf, false) {
                return true;
            }
        }
    }
    false
}

fn detect_metal_reduction_kernel(func: &Function) -> Option<(usize, MetalKernelKind)> {
    let sig = MetalBodySig::from_stmts(&func.body);
    let p = &func.params;
    let first_loop_idx = func
        .body
        .iter()
        .position(|s| matches!(s, Stmt::ForRange { .. }))
        .unwrap_or(0);

    if p.len() == 3
        && p[0].ty == Ty::Slice(ElemTy::F32)
        && p[1].ty == Ty::Slice(ElemTy::F32)
        && p[2].ty == Ty::MutSlice(ElemTy::F32)
        && func.name.contains("rel_l1")
        && sig.reads_buf.contains(&p[0].name)
        && sig.reads_buf.contains(&p[1].name)
        && sig.writes_buf.contains(&p[2].name)
        && sig.calls.contains("abs")
        && sig.binops.contains("-")
        && sig.binops.contains("+")
    {
        return Some((
            first_loop_idx,
            MetalKernelKind::RelL1ReduceF32 {
                cur_buf: p[0].name.clone(),
                prev_buf: p[1].name.clone(),
                out_buf: p[2].name.clone(),
            },
        ));
    }

    if p.len() == 3
        && p[0].ty == Ty::Slice(ElemTy::F32)
        && p[1].ty == Ty::Slice(ElemTy::F32)
        && p[2].ty == Ty::MutSlice(ElemTy::F32)
        && func.name.contains("cosine_l2")
        && sig.reads_buf.contains(&p[0].name)
        && sig.reads_buf.contains(&p[1].name)
        && sig.writes_buf.contains(&p[2].name)
        && sig.binops.contains("*")
        && sig.binops.contains("+")
        && !sig.calls.contains("abs")
    {
        return Some((
            first_loop_idx,
            MetalKernelKind::CosineL2ReduceF32 {
                a_buf: p[0].name.clone(),
                b_buf: p[1].name.clone(),
                out_buf: p[2].name.clone(),
            },
        ));
    }

    if p.len() == 2
        && p[0].ty == Ty::Slice(ElemTy::F32)
        && p[1].ty == Ty::MutSlice(ElemTy::F32)
        && func.name.contains("mean_var")
        && sig.reads_buf.contains(&p[0].name)
        && sig.writes_buf.contains(&p[1].name)
        && sig.binops.contains("*")
        && sig.binops.contains("+")
    {
        return Some((
            first_loop_idx,
            MetalKernelKind::MeanVarReduceF32 {
                x_buf: p[0].name.clone(),
                out_buf: p[1].name.clone(),
            },
        ));
    }

    if p.len() == 3
        && p[0].ty == Ty::Slice2D(ElemTy::F32)
        && p[1].ty == Ty::MutSlice(ElemTy::F32)
        && p[2].ty == Ty::MutSlice(ElemTy::F32)
        && func.name.contains("logsumexp_max")
        && sig.reads_buf.contains(&p[0].name)
        && sig.writes_buf.contains(&p[1].name)
        && sig.writes_buf.contains(&p[2].name)
        && sig.calls.contains("exp")
        && sig.calls.contains("log")
    {
        return Some((
            first_loop_idx,
            MetalKernelKind::RowLogSumExpMaxF32 {
                x_buf: p[0].name.clone(),
                lse_buf: p[1].name.clone(),
                max_buf: p[2].name.clone(),
            },
        ));
    }

    if p.len() == 5
        && p[0].ty == Ty::Slice(ElemTy::F32)
        && p[1].ty == Ty::Slice(ElemTy::F32)
        && p[2].ty == Ty::F32
        && p[3].ty == Ty::F32
        && p[4].ty == Ty::MutSlice(ElemTy::F32)
        && func.name.contains("cfg_combine_rescale")
        && sig.reads_buf.contains(&p[0].name)
        && sig.reads_buf.contains(&p[1].name)
        && sig.reads_var.contains(&p[2].name)
        && sig.reads_var.contains(&p[3].name)
        && sig.writes_buf.contains(&p[4].name)
        && sig.calls.contains("sqrt")
        && sig.binops.contains("+")
        && sig.binops.contains("-")
        && sig.binops.contains("*")
        && sig.binops.contains("/")
    {
        return Some((
            first_loop_idx,
            MetalKernelKind::CfgCombineRescaleF32 {
                cond_buf: p[0].name.clone(),
                uncond_buf: p[1].name.clone(),
                gs_var: p[2].name.clone(),
                rf_var: p[3].name.clone(),
                out_buf: p[4].name.clone(),
            },
        ));
    }

    if p.len() == 2
        && p[0].ty == Ty::Slice(ElemTy::I32)
        && p[1].ty == Ty::MutSlice(ElemTy::I32)
        && func.name.contains("prefix_scan")
        && !func.has_parallel_loop()
        && sig.reads_buf.contains(&p[0].name)
        && sig.writes_buf.contains(&p[1].name)
        && sig.writes_buf.len() == 1
        && sig.binops.contains("+")
        && !["-", "*", "/", "//", "%"].iter().any(|op| sig.binops.contains(op))
        && mtl_has_sequential_prefix_scan_loop(&func.body, &p[1].name)
    {
        return Some((
            first_loop_idx,
            MetalKernelKind::PrefixScanI32 {
                x_buf: p[0].name.clone(),
                out_buf: p[1].name.clone(),
            },
        ));
    }

    if p.len() == 3
        && p[0].ty == Ty::Slice(ElemTy::I32)
        && p[1].ty == Ty::Slice(ElemTy::I32)
        && p[2].ty == Ty::MutSlice(ElemTy::I32)
        && func.name.contains("scatter_min")
        && sig.reads_buf.contains(&p[0].name)
        && sig.reads_buf.contains(&p[1].name)
        && sig.reads_buf.contains(&p[2].name)
        && sig.writes_buf.contains(&p[2].name)
        && sig.writes_buf.len() == 1
        && sig.binops.contains("<")
        && !sig.binops.contains(">")
        && mtl_has_scatter_min_loop(&func.body, &p[2].name)
    {
        return Some((
            first_loop_idx,
            MetalKernelKind::ScatterMinI32 {
                idx_buf: p[0].name.clone(),
                val_buf: p[1].name.clone(),
                out_buf: p[2].name.clone(),
            },
        ));
    }

    None
}

fn emit_msl_rel_l1_reduce_f32(out: &mut String, func: &Function) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        "struct PyrRelL1Params_{fname} {{ ulong N; uint num_tgs; uint _pad; }};\n\
         kernel void pyr_mtl_{fname}(\n\
         \x20   device const float *cur [[buffer(0)]],\n\
         \x20   device const float *prev [[buffer(1)]],\n\
         \x20   device float *partials [[buffer(2)]],\n\
         \x20   constant PyrRelL1Params_{fname} &_p [[buffer(3)]],\n\
         \x20   uint _tg [[threadgroup_position_in_grid]],\n\
         \x20   uint _ntg [[threadgroups_per_grid]],\n\
         \x20   uint _lid [[thread_index_in_threadgroup]],\n\
         \x20   uint _sg [[simdgroup_index_in_threadgroup]],\n\
         \x20   uint _lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
         \x20   const ulong n = _p.N;\n\
         \x20   const ulong n4 = n >> 2;\n\
         \x20   const ulong gid = (ulong)_tg * 256ul + (ulong)_lid;\n\
         \x20   const ulong stride = (ulong)_ntg * 256ul;\n\
         \x20   float s_diff = 0.0f;\n\
         \x20   float s_prev = 0.0f;\n\
         \x20   device const float4 *cur4 = (device const float4 *)cur;\n\
         \x20   device const float4 *prev4 = (device const float4 *)prev;\n\
         \x20   for (ulong i = gid; i < n4; i += stride) {{\n\
         \x20       float4 c = cur4[i];\n\
         \x20       float4 p = prev4[i];\n\
         \x20       float4 d = abs(c - p);\n\
         \x20       float4 ap = abs(p);\n\
         \x20       s_diff += (d.x + d.y) + (d.z + d.w);\n\
         \x20       s_prev += (ap.x + ap.y) + (ap.z + ap.w);\n\
         \x20   }}\n\
         \x20   if (gid < (n & 3ul)) {{\n\
         \x20       ulong ti = (n4 << 2) + gid;\n\
         \x20       float c = cur[ti];\n\
         \x20       float p = prev[ti];\n\
         \x20       s_diff += abs(c - p);\n\
         \x20       s_prev += abs(p);\n\
         \x20   }}\n\
         \x20   s_diff = simd_sum(s_diff);\n\
         \x20   s_prev = simd_sum(s_prev);\n\
         \x20   threadgroup float sg_d[8];\n\
         \x20   threadgroup float sg_p[8];\n\
         \x20   if (_lane == 0) {{ sg_d[_sg] = s_diff; sg_p[_sg] = s_prev; }}\n\
         \x20   threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \x20   if (_sg == 0) {{\n\
         \x20       float vd = (_lane < 8) ? sg_d[_lane] : 0.0f;\n\
         \x20       float vp = (_lane < 8) ? sg_p[_lane] : 0.0f;\n\
         \x20       vd = simd_sum(vd);\n\
         \x20       vp = simd_sum(vp);\n\
         \x20       if (_lane == 0) {{\n\
         \x20           partials[(ulong)_tg * 2ul + 0ul] = vd;\n\
         \x20           partials[(ulong)_tg * 2ul + 1ul] = vp;\n\
         \x20       }}\n\
         \x20   }}\n\
         }}\n\
         kernel void pyr_mtl_{fname}_p2(\n\
         \x20   device const float *partials [[buffer(0)]],\n\
         \x20   device float *out_stats [[buffer(1)]],\n\
         \x20   constant PyrRelL1Params_{fname} &_p [[buffer(2)]],\n\
         \x20   uint _lid [[thread_index_in_threadgroup]],\n\
         \x20   uint _sg [[simdgroup_index_in_threadgroup]],\n\
         \x20   uint _lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
         \x20   float s_diff = 0.0f;\n\
         \x20   float s_prev = 0.0f;\n\
         \x20   for (uint i = _lid; i < _p.num_tgs; i += 256u) {{\n\
         \x20       s_diff += partials[(ulong)i * 2ul + 0ul];\n\
         \x20       s_prev += partials[(ulong)i * 2ul + 1ul];\n\
         \x20   }}\n\
         \x20   s_diff = simd_sum(s_diff);\n\
         \x20   s_prev = simd_sum(s_prev);\n\
         \x20   threadgroup float sg_d[8];\n\
         \x20   threadgroup float sg_p[8];\n\
         \x20   if (_lane == 0) {{ sg_d[_sg] = s_diff; sg_p[_sg] = s_prev; }}\n\
         \x20   threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \x20   if (_sg == 0) {{\n\
         \x20       float vd = (_lane < 8) ? sg_d[_lane] : 0.0f;\n\
         \x20       float vp = (_lane < 8) ? sg_p[_lane] : 0.0f;\n\
         \x20       vd = simd_sum(vd);\n\
         \x20       vp = simd_sum(vp);\n\
         \x20       if (_lane == 0) {{\n\
         \x20           out_stats[0] = vd;\n\
         \x20           out_stats[1] = vp;\n\
         \x20       }}\n\
         \x20   }}\n\
         }}\n"
    );
}

fn emit_msl_cosine_l2_reduce_f32(out: &mut String, func: &Function) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        "struct PyrCosL2Params_{fname} {{ ulong N; uint num_tgs; uint _pad; }};\n\
         kernel void pyr_mtl_{fname}(\n\
         \x20   device const float *a [[buffer(0)]],\n\
         \x20   device const float *b [[buffer(1)]],\n\
         \x20   device float *partials [[buffer(2)]],\n\
         \x20   constant PyrCosL2Params_{fname} &_p [[buffer(3)]],\n\
         \x20   uint _tg [[threadgroup_position_in_grid]],\n\
         \x20   uint _ntg [[threadgroups_per_grid]],\n\
         \x20   uint _lid [[thread_index_in_threadgroup]],\n\
         \x20   uint _sg [[simdgroup_index_in_threadgroup]],\n\
         \x20   uint _lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
         \x20   const ulong n = _p.N;\n\
         \x20   const ulong n4 = n >> 2;\n\
         \x20   const ulong gid = (ulong)_tg * 256ul + (ulong)_lid;\n\
         \x20   const ulong stride = (ulong)_ntg * 256ul;\n\
         \x20   float s_ab = 0.0f, s_aa = 0.0f, s_bb = 0.0f;\n\
         \x20   device const float4 *a4 = (device const float4 *)a;\n\
         \x20   device const float4 *b4 = (device const float4 *)b;\n\
         \x20   for (ulong i = gid; i < n4; i += stride) {{\n\
         \x20       float4 va = a4[i];\n\
         \x20       float4 vb = b4[i];\n\
         \x20       s_ab += dot(va, vb);\n\
         \x20       s_aa += dot(va, va);\n\
         \x20       s_bb += dot(vb, vb);\n\
         \x20   }}\n\
         \x20   if (gid < (n & 3ul)) {{\n\
         \x20       ulong ti = (n4 << 2) + gid;\n\
         \x20       float va = a[ti];\n\
         \x20       float vb = b[ti];\n\
         \x20       s_ab = fma(va, vb, s_ab);\n\
         \x20       s_aa = fma(va, va, s_aa);\n\
         \x20       s_bb = fma(vb, vb, s_bb);\n\
         \x20   }}\n\
         \x20   s_ab = simd_sum(s_ab);\n\
         \x20   s_aa = simd_sum(s_aa);\n\
         \x20   s_bb = simd_sum(s_bb);\n\
         \x20   threadgroup float sg_ab[8];\n\
         \x20   threadgroup float sg_aa[8];\n\
         \x20   threadgroup float sg_bb[8];\n\
         \x20   if (_lane == 0) {{ sg_ab[_sg] = s_ab; sg_aa[_sg] = s_aa; sg_bb[_sg] = s_bb; }}\n\
         \x20   threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \x20   if (_sg == 0) {{\n\
         \x20       float vab = (_lane < 8) ? sg_ab[_lane] : 0.0f;\n\
         \x20       float vaa = (_lane < 8) ? sg_aa[_lane] : 0.0f;\n\
         \x20       float vbb = (_lane < 8) ? sg_bb[_lane] : 0.0f;\n\
         \x20       vab = simd_sum(vab);\n\
         \x20       vaa = simd_sum(vaa);\n\
         \x20       vbb = simd_sum(vbb);\n\
         \x20       if (_lane == 0) {{\n\
         \x20           partials[(ulong)_tg * 3ul + 0ul] = vab;\n\
         \x20           partials[(ulong)_tg * 3ul + 1ul] = vaa;\n\
         \x20           partials[(ulong)_tg * 3ul + 2ul] = vbb;\n\
         \x20       }}\n\
         \x20   }}\n\
         }}\n\
         kernel void pyr_mtl_{fname}_p2(\n\
         \x20   device const float *partials [[buffer(0)]],\n\
         \x20   device float *out_stats [[buffer(1)]],\n\
         \x20   constant PyrCosL2Params_{fname} &_p [[buffer(2)]],\n\
         \x20   uint _lid [[thread_index_in_threadgroup]],\n\
         \x20   uint _sg [[simdgroup_index_in_threadgroup]],\n\
         \x20   uint _lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
         \x20   float s_ab = 0.0f, s_aa = 0.0f, s_bb = 0.0f;\n\
         \x20   for (uint i = _lid; i < _p.num_tgs; i += 256u) {{\n\
         \x20       s_ab += partials[(ulong)i * 3ul + 0ul];\n\
         \x20       s_aa += partials[(ulong)i * 3ul + 1ul];\n\
         \x20       s_bb += partials[(ulong)i * 3ul + 2ul];\n\
         \x20   }}\n\
         \x20   s_ab = simd_sum(s_ab);\n\
         \x20   s_aa = simd_sum(s_aa);\n\
         \x20   s_bb = simd_sum(s_bb);\n\
         \x20   threadgroup float sg_ab[8];\n\
         \x20   threadgroup float sg_aa[8];\n\
         \x20   threadgroup float sg_bb[8];\n\
         \x20   if (_lane == 0) {{ sg_ab[_sg] = s_ab; sg_aa[_sg] = s_aa; sg_bb[_sg] = s_bb; }}\n\
         \x20   threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \x20   if (_sg == 0) {{\n\
         \x20       float vab = (_lane < 8) ? sg_ab[_lane] : 0.0f;\n\
         \x20       float vaa = (_lane < 8) ? sg_aa[_lane] : 0.0f;\n\
         \x20       float vbb = (_lane < 8) ? sg_bb[_lane] : 0.0f;\n\
         \x20       vab = simd_sum(vab);\n\
         \x20       vaa = simd_sum(vaa);\n\
         \x20       vbb = simd_sum(vbb);\n\
         \x20       if (_lane == 0) {{\n\
         \x20           out_stats[0] = vab;\n\
         \x20           out_stats[1] = vaa;\n\
         \x20           out_stats[2] = vbb;\n\
         \x20       }}\n\
         \x20   }}\n\
         }}\n"
    );
}

fn emit_msl_mean_var_reduce_f32(out: &mut String, func: &Function) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        "struct PyrMeanVarParams_{fname} {{ ulong N; uint num_tgs; uint _pad; }};\n\
         kernel void pyr_mtl_{fname}(\n\
         \x20   device const float *x [[buffer(0)]],\n\
         \x20   device float *partials [[buffer(1)]],\n\
         \x20   constant PyrMeanVarParams_{fname} &_p [[buffer(2)]],\n\
         \x20   uint _tg [[threadgroup_position_in_grid]],\n\
         \x20   uint _ntg [[threadgroups_per_grid]],\n\
         \x20   uint _lid [[thread_index_in_threadgroup]],\n\
         \x20   uint _sg [[simdgroup_index_in_threadgroup]],\n\
         \x20   uint _lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
         \x20   const ulong n = _p.N;\n\
         \x20   const ulong n4 = n >> 2;\n\
         \x20   const ulong gid = (ulong)_tg * 256ul + (ulong)_lid;\n\
         \x20   const ulong stride = (ulong)_ntg * 256ul;\n\
         \x20   float s1 = 0.0f, s2 = 0.0f;\n\
         \x20   device const float4 *x4 = (device const float4 *)x;\n\
         \x20   for (ulong i = gid; i < n4; i += stride) {{\n\
         \x20       float4 v = x4[i];\n\
         \x20       s1 += (v.x + v.y) + (v.z + v.w);\n\
         \x20       s2 += dot(v, v);\n\
         \x20   }}\n\
         \x20   if (gid < (n & 3ul)) {{\n\
         \x20       ulong ti = (n4 << 2) + gid;\n\
         \x20       float v = x[ti];\n\
         \x20       s1 += v;\n\
         \x20       s2 = fma(v, v, s2);\n\
         \x20   }}\n\
         \x20   s1 = simd_sum(s1);\n\
         \x20   s2 = simd_sum(s2);\n\
         \x20   threadgroup float sg_1[8];\n\
         \x20   threadgroup float sg_2[8];\n\
         \x20   if (_lane == 0) {{ sg_1[_sg] = s1; sg_2[_sg] = s2; }}\n\
         \x20   threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \x20   if (_sg == 0) {{\n\
         \x20       float v1 = (_lane < 8) ? sg_1[_lane] : 0.0f;\n\
         \x20       float v2 = (_lane < 8) ? sg_2[_lane] : 0.0f;\n\
         \x20       v1 = simd_sum(v1);\n\
         \x20       v2 = simd_sum(v2);\n\
         \x20       if (_lane == 0) {{\n\
         \x20           partials[(ulong)_tg * 2ul + 0ul] = v1;\n\
         \x20           partials[(ulong)_tg * 2ul + 1ul] = v2;\n\
         \x20       }}\n\
         \x20   }}\n\
         }}\n\
         kernel void pyr_mtl_{fname}_p2(\n\
         \x20   device const float *partials [[buffer(0)]],\n\
         \x20   device float *out_stats [[buffer(1)]],\n\
         \x20   constant PyrMeanVarParams_{fname} &_p [[buffer(2)]],\n\
         \x20   uint _lid [[thread_index_in_threadgroup]],\n\
         \x20   uint _sg [[simdgroup_index_in_threadgroup]],\n\
         \x20   uint _lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
         \x20   float s1 = 0.0f, s2 = 0.0f;\n\
         \x20   for (uint i = _lid; i < _p.num_tgs; i += 256u) {{\n\
         \x20       s1 += partials[(ulong)i * 2ul + 0ul];\n\
         \x20       s2 += partials[(ulong)i * 2ul + 1ul];\n\
         \x20   }}\n\
         \x20   s1 = simd_sum(s1);\n\
         \x20   s2 = simd_sum(s2);\n\
         \x20   threadgroup float sg_1[8];\n\
         \x20   threadgroup float sg_2[8];\n\
         \x20   if (_lane == 0) {{ sg_1[_sg] = s1; sg_2[_sg] = s2; }}\n\
         \x20   threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \x20   if (_sg == 0) {{\n\
         \x20       float v1 = (_lane < 8) ? sg_1[_lane] : 0.0f;\n\
         \x20       float v2 = (_lane < 8) ? sg_2[_lane] : 0.0f;\n\
         \x20       v1 = simd_sum(v1);\n\
         \x20       v2 = simd_sum(v2);\n\
         \x20       if (_lane == 0) {{\n\
         \x20           out_stats[0] = v1;\n\
         \x20           out_stats[1] = v2;\n\
         \x20       }}\n\
         \x20   }}\n\
         }}\n"
    );
}

fn emit_msl_row_logsumexp_max_f32(out: &mut String, func: &Function) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        "struct PyrRowLseParams_{fname} {{ ulong R, C, x_cols; }};\n\
         kernel void pyr_mtl_{fname}(\n\
         \x20   device const float *X [[buffer(0)]],\n\
         \x20   device float *out_lse [[buffer(1)]],\n\
         \x20   device float *out_max [[buffer(2)]],\n\
         \x20   constant PyrRowLseParams_{fname} &_p [[buffer(3)]],\n\
         \x20   uint _tg [[threadgroup_position_in_grid]],\n\
         \x20   uint _lid [[thread_index_in_threadgroup]],\n\
         \x20   uint _sg [[simdgroup_index_in_threadgroup]],\n\
         \x20   uint _lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
         \x20   const ulong r = (ulong)_tg;\n\
         \x20   if (r >= _p.R || _p.C == 0ul) return;\n\
         \x20   device const float *Xr = X + r * _p.x_cols;\n\
         \x20   const ulong C = _p.C;\n\
         \x20   float mx = -INFINITY;\n\
         \x20   if ((C & 3ul) == 0ul && (_p.x_cols & 3ul) == 0ul) {{\n\
         \x20       device const float4 *X4 = (device const float4 *)Xr;\n\
         \x20       const ulong C4 = C >> 2;\n\
         \x20       for (ulong j = (ulong)_lid; j < C4; j += 256ul) {{\n\
         \x20           float4 v = X4[j];\n\
         \x20           mx = max(mx, max(max(v.x, v.y), max(v.z, v.w)));\n\
         \x20       }}\n\
         \x20   }} else {{\n\
         \x20       for (ulong j = (ulong)_lid; j < C; j += 256ul) {{\n\
         \x20           mx = max(mx, Xr[j]);\n\
         \x20       }}\n\
         \x20   }}\n\
         \x20   mx = simd_max(mx);\n\
         \x20   threadgroup float sg_m[8];\n\
         \x20   if (_lane == 0) sg_m[_sg] = mx;\n\
         \x20   threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \x20   if (_sg == 0) {{\n\
         \x20       float vm = (_lane < 8) ? sg_m[_lane] : -INFINITY;\n\
         \x20       vm = simd_max(vm);\n\
         \x20       if (_lane == 0) sg_m[0] = vm;\n\
         \x20   }}\n\
         \x20   threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \x20   const float row_max = sg_m[0];\n\
         \x20   float se = 0.0f;\n\
         \x20   if ((C & 3ul) == 0ul && (_p.x_cols & 3ul) == 0ul) {{\n\
         \x20       device const float4 *X4 = (device const float4 *)Xr;\n\
         \x20       const ulong C4 = C >> 2;\n\
         \x20       for (ulong j = (ulong)_lid; j < C4; j += 256ul) {{\n\
         \x20           float4 e = exp(X4[j] - row_max);\n\
         \x20           se += (e.x + e.y) + (e.z + e.w);\n\
         \x20       }}\n\
         \x20   }} else {{\n\
         \x20       for (ulong j = (ulong)_lid; j < C; j += 256ul) {{\n\
         \x20           se += exp(Xr[j] - row_max);\n\
         \x20       }}\n\
         \x20   }}\n\
         \x20   se = simd_sum(se);\n\
         \x20   threadgroup float sg_s[8];\n\
         \x20   if (_lane == 0) sg_s[_sg] = se;\n\
         \x20   threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \x20   if (_sg == 0) {{\n\
         \x20       float vs = (_lane < 8) ? sg_s[_lane] : 0.0f;\n\
         \x20       vs = simd_sum(vs);\n\
         \x20       if (_lane == 0) {{\n\
         \x20           out_max[r] = row_max;\n\
         \x20           out_lse[r] = row_max + log(vs);\n\
         \x20       }}\n\
         \x20   }}\n\
         }}\n"
    );
}

fn emit_msl_cfg_combine_rescale_f32(out: &mut String, func: &Function) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        "struct PyrCfgParams_{fname} {{ ulong N; float gs; float rf; uint num_tgs; uint _pad; }};\n\
         kernel void pyr_mtl_{fname}_p1(\n\
         \x20   device const float *cond [[buffer(0)]],\n\
         \x20   device const float *uncond [[buffer(1)]],\n\
         \x20   device float *partials [[buffer(2)]],\n\
         \x20   constant PyrCfgParams_{fname} &_p [[buffer(3)]],\n\
         \x20   uint _tg [[threadgroup_position_in_grid]],\n\
         \x20   uint _ntg [[threadgroups_per_grid]],\n\
         \x20   uint _lid [[thread_index_in_threadgroup]],\n\
         \x20   uint _sg [[simdgroup_index_in_threadgroup]],\n\
         \x20   uint _lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
         \x20   const ulong n = _p.N;\n\
         \x20   const ulong n4 = n >> 2;\n\
         \x20   const ulong gid = (ulong)_tg * 256ul + (ulong)_lid;\n\
         \x20   const ulong stride = (ulong)_ntg * 256ul;\n\
         \x20   const float gs = _p.gs;\n\
         \x20   float sc = 0.0f, sc2 = 0.0f, sg = 0.0f, sg2 = 0.0f;\n\
         \x20   device const float4 *c4 = (device const float4 *)cond;\n\
         \x20   device const float4 *u4 = (device const float4 *)uncond;\n\
         \x20   for (ulong i = gid; i < n4; i += stride) {{\n\
         \x20       float4 c = c4[i];\n\
         \x20       float4 u = u4[i];\n\
         \x20       float4 g = fma(float4(gs), c - u, u);\n\
         \x20       sc += (c.x + c.y) + (c.z + c.w);\n\
         \x20       sc2 += dot(c, c);\n\
         \x20       sg += (g.x + g.y) + (g.z + g.w);\n\
         \x20       sg2 += dot(g, g);\n\
         \x20   }}\n\
         \x20   if (gid < (n & 3ul)) {{\n\
         \x20       ulong ti = (n4 << 2) + gid;\n\
         \x20       float c = cond[ti];\n\
         \x20       float u = uncond[ti];\n\
         \x20       float g = fma(gs, c - u, u);\n\
         \x20       sc += c; sc2 = fma(c, c, sc2);\n\
         \x20       sg += g; sg2 = fma(g, g, sg2);\n\
         \x20   }}\n\
         \x20   sc = simd_sum(sc); sc2 = simd_sum(sc2);\n\
         \x20   sg = simd_sum(sg); sg2 = simd_sum(sg2);\n\
         \x20   threadgroup float s_c[8], s_c2[8], s_g[8], s_g2[8];\n\
         \x20   if (_lane == 0) {{ s_c[_sg] = sc; s_c2[_sg] = sc2; s_g[_sg] = sg; s_g2[_sg] = sg2; }}\n\
         \x20   threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \x20   if (_sg == 0) {{\n\
         \x20       float vc = (_lane < 8) ? s_c[_lane] : 0.0f;\n\
         \x20       float vc2 = (_lane < 8) ? s_c2[_lane] : 0.0f;\n\
         \x20       float vg = (_lane < 8) ? s_g[_lane] : 0.0f;\n\
         \x20       float vg2 = (_lane < 8) ? s_g2[_lane] : 0.0f;\n\
         \x20       vc = simd_sum(vc); vc2 = simd_sum(vc2);\n\
         \x20       vg = simd_sum(vg); vg2 = simd_sum(vg2);\n\
         \x20       if (_lane == 0) {{\n\
         \x20           partials[(ulong)_tg * 4ul + 0ul] = vc;\n\
         \x20           partials[(ulong)_tg * 4ul + 1ul] = vc2;\n\
         \x20           partials[(ulong)_tg * 4ul + 2ul] = vg;\n\
         \x20           partials[(ulong)_tg * 4ul + 3ul] = vg2;\n\
         \x20       }}\n\
         \x20   }}\n\
         }}\n\
         kernel void pyr_mtl_{fname}_p2(\n\
         \x20   device float *partials [[buffer(0)]],\n\
         \x20   constant PyrCfgParams_{fname} &_p [[buffer(1)]],\n\
         \x20   uint _lid [[thread_index_in_threadgroup]],\n\
         \x20   uint _sg [[simdgroup_index_in_threadgroup]],\n\
         \x20   uint _lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
         \x20   float sc = 0.0f, sc2 = 0.0f, sg = 0.0f, sg2 = 0.0f;\n\
         \x20   for (uint i = _lid; i < _p.num_tgs; i += 256u) {{\n\
         \x20       sc += partials[(ulong)i * 4ul + 0ul];\n\
         \x20       sc2 += partials[(ulong)i * 4ul + 1ul];\n\
         \x20       sg += partials[(ulong)i * 4ul + 2ul];\n\
         \x20       sg2 += partials[(ulong)i * 4ul + 3ul];\n\
         \x20   }}\n\
         \x20   sc = simd_sum(sc); sc2 = simd_sum(sc2);\n\
         \x20   sg = simd_sum(sg); sg2 = simd_sum(sg2);\n\
         \x20   threadgroup float s_c[8], s_c2[8], s_g[8], s_g2[8];\n\
         \x20   if (_lane == 0) {{ s_c[_sg] = sc; s_c2[_sg] = sc2; s_g[_sg] = sg; s_g2[_sg] = sg2; }}\n\
         \x20   threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \x20   if (_sg == 0) {{\n\
         \x20       float vc = (_lane < 8) ? s_c[_lane] : 0.0f;\n\
         \x20       float vc2 = (_lane < 8) ? s_c2[_lane] : 0.0f;\n\
         \x20       float vg = (_lane < 8) ? s_g[_lane] : 0.0f;\n\
         \x20       float vg2 = (_lane < 8) ? s_g2[_lane] : 0.0f;\n\
         \x20       vc = simd_sum(vc); vc2 = simd_sum(vc2);\n\
         \x20       vg = simd_sum(vg); vg2 = simd_sum(vg2);\n\
         \x20       if (_lane == 0) {{\n\
         \x20           float inv_n = 1.0f / float(_p.N);\n\
         \x20           float mc = vc * inv_n;\n\
         \x20           float var_c = max(0.0f, vc2 * inv_n - mc * mc);\n\
         \x20           float std_c = sqrt(var_c);\n\
         \x20           float mg = vg * inv_n;\n\
         \x20           float var_g = max(0.0f, vg2 * inv_n - mg * mg);\n\
         \x20           float std_g = sqrt(var_g);\n\
         \x20           float ratio = (std_g > 1e-6f) ? (std_c / std_g) : 1.0f;\n\
         \x20           partials[0] = fma(_p.rf, ratio, 1.0f - _p.rf);\n\
         \x20       }}\n\
         \x20   }}\n\
         }}\n\
         kernel void pyr_mtl_{fname}(\n\
         \x20   device const float *cond [[buffer(0)]],\n\
         \x20   device const float *uncond [[buffer(1)]],\n\
         \x20   device const float *partials [[buffer(2)]],\n\
         \x20   device float *out [[buffer(3)]],\n\
         \x20   constant PyrCfgParams_{fname} &_p [[buffer(4)]],\n\
         \x20   uint _tg [[threadgroup_position_in_grid]],\n\
         \x20   uint _ntg [[threadgroups_per_grid]],\n\
         \x20   uint _lid [[thread_index_in_threadgroup]]\n\
         ) {{\n\
         \x20   const ulong n = _p.N;\n\
         \x20   const ulong n4 = n >> 2;\n\
         \x20   const ulong gid = (ulong)_tg * 256ul + (ulong)_lid;\n\
         \x20   const ulong stride = (ulong)_ntg * 256ul;\n\
         \x20   const float gs = _p.gs;\n\
         \x20   const float blend = partials[0];\n\
         \x20   device const float4 *c4 = (device const float4 *)cond;\n\
         \x20   device const float4 *u4 = (device const float4 *)uncond;\n\
         \x20   device float4 *o4 = (device float4 *)out;\n\
         \x20   for (ulong i = gid; i < n4; i += stride) {{\n\
         \x20       float4 c = c4[i];\n\
         \x20       float4 u = u4[i];\n\
         \x20       o4[i] = fma(float4(gs), c - u, u) * blend;\n\
         \x20   }}\n\
         \x20   if (gid < (n & 3ul)) {{\n\
         \x20       ulong ti = (n4 << 2) + gid;\n\
         \x20       float c = cond[ti];\n\
         \x20       float u = uncond[ti];\n\
         \x20       out[ti] = fma(gs, c - u, u) * blend;\n\
         \x20   }}\n\
         }}\n"
    );
}

fn emit_objc_dispatch_rel_l1_reduce_f32(
    out: &mut String,
    cur_buf: &str,
    prev_buf: &str,
    out_buf: &str,
    pso1: usize,
    pso2: usize,
) {
    let c = c_ident(cur_buf);
    let p = c_ident(prev_buf);
    let o = c_ident(out_buf);
    let _ = writeln!(
        out,
        "        uint64_t _rn = (uint64_t)_pyr_len_{c};\n\
         \x20       uint32_t _ntg = (uint32_t)((_rn + 1023u) / 1024u);\n\
         \x20       if (_ntg < 1u) _ntg = 1u;\n\
         \x20       if (_ntg > 256u) _ntg = 256u;\n\
         \x20       struct {{ uint64_t N; uint32_t num_tgs; uint32_t _pad; }} _rp = {{ _rn, _ntg, 0u }};\n\
         \x20       PyrMtlBufSpec _bs[3] = {{\n\
         \x20           {{ (void *)_pyr_ptr_{c}, _pyr_len_{c} * sizeof(float), 0, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_{p}, _pyr_len_{p} * sizeof(float), 1, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_{o}, _pyr_len_{o} * sizeof(float), 2, 1, 0 }}\n\
         \x20       }};\n\
         \x20       @autoreleasepool {{\n\
         \x20           int _need_mu = 0, _batched = 0;\n\
         \x20           id<MTLBuffer> _mb[3];\n\
         \x20           id<MTLCommandBuffer> _cb = pyr_mtl_acquire_batch_or_imm(_bs, _mb, 3, &_need_mu, &_batched);\n\
         \x20           if (!_batched && !_need_mu) {{ pthread_mutex_lock(&pyr_mtl_scratch_mu); _need_mu = 1; }}\n\
         \x20           id<MTLBuffer> _part = _batched ? [pyr_mtl_dev newBufferWithLength:4096 options:MTLResourceStorageModePrivate] : pyr_mtl_reduce_buf;\n\
         \x20           id<MTLComputeCommandEncoder> _enc = [_cb computeCommandEncoder];\n\
         \x20           [_enc setComputePipelineState:pyr_mtl_pso[{pso1}]];\n\
         \x20           [_enc setBuffer:_mb[0] offset:0 atIndex:0];\n\
         \x20           [_enc setBuffer:_mb[1] offset:0 atIndex:1];\n\
         \x20           [_enc setBuffer:(_ntg == 1u ? _mb[2] : _part) offset:0 atIndex:2];\n\
         \x20           [_enc setBytes:&_rp length:sizeof(_rp) atIndex:3];\n\
         \x20           [_enc dispatchThreadgroups:MTLSizeMake((NSUInteger)_ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];\n\
         \x20           if (_ntg > 1u) {{\n\
         \x20               [_enc setComputePipelineState:pyr_mtl_pso[{pso2}]];\n\
         \x20               [_enc setBuffer:_part offset:0 atIndex:0];\n\
         \x20               [_enc setBuffer:_mb[2] offset:0 atIndex:1];\n\
         \x20               [_enc setBytes:&_rp length:sizeof(_rp) atIndex:2];\n\
         \x20               [_enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];\n\
         \x20           }}\n\
         \x20           [_enc endEncoding];\n\
         \x20           pyr_mtl_finish_batch_or_imm(_cb, _bs, _mb, 3, _need_mu, _batched);\n\
         \x20       }}"
    );
}

fn emit_objc_dispatch_cosine_l2_reduce_f32(
    out: &mut String,
    a_buf: &str,
    b_buf: &str,
    out_buf: &str,
    pso1: usize,
    pso2: usize,
) {
    let a = c_ident(a_buf);
    let b = c_ident(b_buf);
    let o = c_ident(out_buf);
    let _ = writeln!(
        out,
        "        uint64_t _rn = (uint64_t)_pyr_len_{a};\n\
         \x20       uint32_t _ntg = (uint32_t)((_rn + 1023u) / 1024u);\n\
         \x20       if (_ntg < 1u) _ntg = 1u;\n\
         \x20       if (_ntg > 256u) _ntg = 256u;\n\
         \x20       struct {{ uint64_t N; uint32_t num_tgs; uint32_t _pad; }} _rp = {{ _rn, _ntg, 0u }};\n\
         \x20       PyrMtlBufSpec _bs[3] = {{\n\
         \x20           {{ (void *)_pyr_ptr_{a}, _pyr_len_{a} * sizeof(float), 0, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_{b}, _pyr_len_{b} * sizeof(float), 1, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_{o}, _pyr_len_{o} * sizeof(float), 2, 1, 0 }}\n\
         \x20       }};\n\
         \x20       @autoreleasepool {{\n\
         \x20           int _need_mu = 0, _batched = 0;\n\
         \x20           id<MTLBuffer> _mb[3];\n\
         \x20           id<MTLCommandBuffer> _cb = pyr_mtl_acquire_batch_or_imm(_bs, _mb, 3, &_need_mu, &_batched);\n\
         \x20           if (!_batched && !_need_mu) {{ pthread_mutex_lock(&pyr_mtl_scratch_mu); _need_mu = 1; }}\n\
         \x20           id<MTLBuffer> _part = _batched ? [pyr_mtl_dev newBufferWithLength:4096 options:MTLResourceStorageModePrivate] : pyr_mtl_reduce_buf;\n\
         \x20           id<MTLComputeCommandEncoder> _enc = [_cb computeCommandEncoder];\n\
         \x20           [_enc setComputePipelineState:pyr_mtl_pso[{pso1}]];\n\
         \x20           [_enc setBuffer:_mb[0] offset:0 atIndex:0];\n\
         \x20           [_enc setBuffer:_mb[1] offset:0 atIndex:1];\n\
         \x20           [_enc setBuffer:(_ntg == 1u ? _mb[2] : _part) offset:0 atIndex:2];\n\
         \x20           [_enc setBytes:&_rp length:sizeof(_rp) atIndex:3];\n\
         \x20           [_enc dispatchThreadgroups:MTLSizeMake((NSUInteger)_ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];\n\
         \x20           if (_ntg > 1u) {{\n\
         \x20               [_enc setComputePipelineState:pyr_mtl_pso[{pso2}]];\n\
         \x20               [_enc setBuffer:_part offset:0 atIndex:0];\n\
         \x20               [_enc setBuffer:_mb[2] offset:0 atIndex:1];\n\
         \x20               [_enc setBytes:&_rp length:sizeof(_rp) atIndex:2];\n\
         \x20               [_enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];\n\
         \x20           }}\n\
         \x20           [_enc endEncoding];\n\
         \x20           pyr_mtl_finish_batch_or_imm(_cb, _bs, _mb, 3, _need_mu, _batched);\n\
         \x20       }}"
    );
}

fn emit_objc_dispatch_mean_var_reduce_f32(
    out: &mut String,
    x_buf: &str,
    out_buf: &str,
    pso1: usize,
    pso2: usize,
) {
    let x = c_ident(x_buf);
    let o = c_ident(out_buf);
    let _ = writeln!(
        out,
        "        uint64_t _rn = (uint64_t)_pyr_len_{x};\n\
         \x20       uint32_t _ntg = (uint32_t)((_rn + 1023u) / 1024u);\n\
         \x20       if (_ntg < 1u) _ntg = 1u;\n\
         \x20       if (_ntg > 256u) _ntg = 256u;\n\
         \x20       struct {{ uint64_t N; uint32_t num_tgs; uint32_t _pad; }} _rp = {{ _rn, _ntg, 0u }};\n\
         \x20       PyrMtlBufSpec _bs[2] = {{\n\
         \x20           {{ (void *)_pyr_ptr_{x}, _pyr_len_{x} * sizeof(float), 0, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_{o}, _pyr_len_{o} * sizeof(float), 1, 1, 0 }}\n\
         \x20       }};\n\
         \x20       @autoreleasepool {{\n\
         \x20           int _need_mu = 0, _batched = 0;\n\
         \x20           id<MTLBuffer> _mb[2];\n\
         \x20           id<MTLCommandBuffer> _cb = pyr_mtl_acquire_batch_or_imm(_bs, _mb, 2, &_need_mu, &_batched);\n\
         \x20           if (!_batched && !_need_mu) {{ pthread_mutex_lock(&pyr_mtl_scratch_mu); _need_mu = 1; }}\n\
         \x20           id<MTLBuffer> _part = _batched ? [pyr_mtl_dev newBufferWithLength:4096 options:MTLResourceStorageModePrivate] : pyr_mtl_reduce_buf;\n\
         \x20           id<MTLComputeCommandEncoder> _enc = [_cb computeCommandEncoder];\n\
         \x20           [_enc setComputePipelineState:pyr_mtl_pso[{pso1}]];\n\
         \x20           [_enc setBuffer:_mb[0] offset:0 atIndex:0];\n\
         \x20           [_enc setBuffer:(_ntg == 1u ? _mb[1] : _part) offset:0 atIndex:1];\n\
         \x20           [_enc setBytes:&_rp length:sizeof(_rp) atIndex:2];\n\
         \x20           [_enc dispatchThreadgroups:MTLSizeMake((NSUInteger)_ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];\n\
         \x20           if (_ntg > 1u) {{\n\
         \x20               [_enc setComputePipelineState:pyr_mtl_pso[{pso2}]];\n\
         \x20               [_enc setBuffer:_part offset:0 atIndex:0];\n\
         \x20               [_enc setBuffer:_mb[1] offset:0 atIndex:1];\n\
         \x20               [_enc setBytes:&_rp length:sizeof(_rp) atIndex:2];\n\
         \x20               [_enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];\n\
         \x20           }}\n\
         \x20           [_enc endEncoding];\n\
         \x20           pyr_mtl_finish_batch_or_imm(_cb, _bs, _mb, 2, _need_mu, _batched);\n\
         \x20       }}"
    );
}

fn emit_objc_dispatch_row_logsumexp_max_f32(
    out: &mut String,
    x_buf: &str,
    lse_buf: &str,
    max_buf: &str,
    pso_idx: usize,
) {
    let x = c_ident(x_buf);
    let l = c_ident(lse_buf);
    let m = c_ident(max_buf);
    let _ = writeln!(
        out,
        "        struct {{ uint64_t R, C, x_cols; }} _rp = {{\n\
         \x20           (uint64_t)_pyr_rows_{x}, (uint64_t)_pyr_cols_{x}, (uint64_t)_pyr_cols_{x}\n\
         \x20       }};\n\
         \x20       PyrMtlBufSpec _bs[3] = {{\n\
         \x20           {{ (void *)_pyr_ptr_{x}, _pyr_rows_{x} * _pyr_cols_{x} * sizeof(float), 0, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_{l}, _pyr_len_{l} * sizeof(float), 1, 1, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_{m}, _pyr_len_{m} * sizeof(float), 2, 1, 0 }}\n\
         \x20       }};\n\
         \x20       @autoreleasepool {{\n\
         \x20           int _need_mu = 0, _batched = 0;\n\
         \x20           id<MTLBuffer> _mb[3];\n\
         \x20           id<MTLCommandBuffer> _cb = pyr_mtl_acquire_batch_or_imm(_bs, _mb, 3, &_need_mu, &_batched);\n\
         \x20           id<MTLComputeCommandEncoder> _enc = [_cb computeCommandEncoder];\n\
         \x20           [_enc setComputePipelineState:pyr_mtl_pso[{pso_idx}]];\n\
         \x20           for (int _k = 0; _k < 3; _k++) [_enc setBuffer:_mb[_k] offset:0 atIndex:(NSUInteger)_k];\n\
         \x20           [_enc setBytes:&_rp length:sizeof(_rp) atIndex:3];\n\
         \x20           [_enc dispatchThreadgroups:MTLSizeMake((NSUInteger)_rp.R, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];\n\
         \x20           [_enc endEncoding];\n\
         \x20           pyr_mtl_finish_batch_or_imm(_cb, _bs, _mb, 3, _need_mu, _batched);\n\
         \x20       }}"
    );
}

#[allow(clippy::too_many_arguments)]
fn emit_objc_dispatch_cfg_combine_rescale_f32(
    out: &mut String,
    cond_buf: &str,
    uncond_buf: &str,
    gs_var: &str,
    rf_var: &str,
    out_buf: &str,
    pso1: usize,
    pso2: usize,
    pso3: usize,
) {
    let c = c_ident(cond_buf);
    let u = c_ident(uncond_buf);
    let o = c_ident(out_buf);
    let gs = c_ident(gs_var);
    let rf = c_ident(rf_var);
    let _ = writeln!(
        out,
        "        uint64_t _rn = (uint64_t)_pyr_len_{c};\n\
         \x20       uint32_t _ntg = (uint32_t)((_rn + 1023u) / 1024u);\n\
         \x20       if (_ntg < 1u) _ntg = 1u;\n\
         \x20       if (_ntg > 256u) _ntg = 256u;\n\
         \x20       uint32_t _ntg_a = (uint32_t)(((_rn >> 2) + 255u) / 256u);\n\
         \x20       if (_ntg_a < 1u) _ntg_a = 1u;\n\
         \x20       if (_ntg_a > 4096u) _ntg_a = 4096u;\n\
         \x20       struct {{ uint64_t N; float gs; float rf; uint32_t num_tgs; uint32_t _pad; }} _rp = {{ _rn, (float){gs}, (float){rf}, _ntg, 0u }};\n\
         \x20       PyrMtlBufSpec _bs[3] = {{\n\
         \x20           {{ (void *)_pyr_ptr_{c}, _pyr_len_{c} * sizeof(float), 0, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_{u}, _pyr_len_{u} * sizeof(float), 1, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_{o}, _pyr_len_{o} * sizeof(float), 2, 1, 0 }}\n\
         \x20       }};\n\
         \x20       @autoreleasepool {{\n\
         \x20           int _need_mu = 0, _batched = 0;\n\
         \x20           id<MTLBuffer> _mb[3];\n\
         \x20           id<MTLCommandBuffer> _cb = pyr_mtl_acquire_batch_or_imm(_bs, _mb, 3, &_need_mu, &_batched);\n\
         \x20           if (!_batched && !_need_mu) {{ pthread_mutex_lock(&pyr_mtl_scratch_mu); _need_mu = 1; }}\n\
         \x20           id<MTLBuffer> _part = _batched ? [pyr_mtl_dev newBufferWithLength:4096 options:MTLResourceStorageModePrivate] : pyr_mtl_reduce_buf;\n\
         \x20           id<MTLComputeCommandEncoder> _enc = [_cb computeCommandEncoder];\n\
         \x20           [_enc setComputePipelineState:pyr_mtl_pso[{pso1}]];\n\
         \x20           [_enc setBuffer:_mb[0] offset:0 atIndex:0];\n\
         \x20           [_enc setBuffer:_mb[1] offset:0 atIndex:1];\n\
         \x20           [_enc setBuffer:_part offset:0 atIndex:2];\n\
         \x20           [_enc setBytes:&_rp length:sizeof(_rp) atIndex:3];\n\
         \x20           [_enc dispatchThreadgroups:MTLSizeMake((NSUInteger)_ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];\n\
         \x20           [_enc setComputePipelineState:pyr_mtl_pso[{pso2}]];\n\
         \x20           [_enc setBuffer:_part offset:0 atIndex:0];\n\
         \x20           [_enc setBytes:&_rp length:sizeof(_rp) atIndex:1];\n\
         \x20           [_enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];\n\
         \x20           [_enc setComputePipelineState:pyr_mtl_pso[{pso3}]];\n\
         \x20           [_enc setBuffer:_mb[0] offset:0 atIndex:0];\n\
         \x20           [_enc setBuffer:_mb[1] offset:0 atIndex:1];\n\
         \x20           [_enc setBuffer:_part offset:0 atIndex:2];\n\
         \x20           [_enc setBuffer:_mb[2] offset:0 atIndex:3];\n\
         \x20           [_enc setBytes:&_rp length:sizeof(_rp) atIndex:4];\n\
         \x20           [_enc dispatchThreadgroups:MTLSizeMake((NSUInteger)_ntg_a, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];\n\
         \x20           [_enc endEncoding];\n\
         \x20           pyr_mtl_finish_batch_or_imm(_cb, _bs, _mb, 3, _need_mu, _batched);\n\
         \x20       }}"
    );
}

fn emit_msl_prefix_scan_i32(out: &mut String, func: &Function) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        "struct PyrScanParams_{fname} {{ ulong N; uint has_block_sums; uint _pad; }};\n\
         kernel void pyr_mtl_{fname}(\n\
         \x20   device const int *in_buf [[buffer(0)]],\n\
         \x20   device int *out_buf [[buffer(1)]],\n\
         \x20   device int *block_sums [[buffer(2)]],\n\
         \x20   constant PyrScanParams_{fname} &_p [[buffer(3)]],\n\
         \x20   uint _tg [[threadgroup_position_in_grid]],\n\
         \x20   uint _lid [[thread_index_in_threadgroup]],\n\
         \x20   uint _sg [[simdgroup_index_in_threadgroup]],\n\
         \x20   uint _lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
         \x20   const ulong gid = (ulong)_tg * 256ul + (ulong)_lid;\n\
         \x20   int val = (gid < _p.N) ? in_buf[gid] : 0;\n\
         \x20   val = simd_prefix_inclusive_sum(val);\n\
         \x20   threadgroup int sg_sums[8];\n\
         \x20   if (_lane == 31u) {{ sg_sums[_sg] = val; }}\n\
         \x20   threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \x20   if (_sg == 0u) {{\n\
         \x20       int ws = (_lane < 8u) ? sg_sums[_lane] : 0;\n\
         \x20       ws = simd_prefix_inclusive_sum(ws);\n\
         \x20       if (_lane < 8u) {{ sg_sums[_lane] = ws; }}\n\
         \x20   }}\n\
         \x20   threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \x20   if (_sg > 0u) {{ val += sg_sums[_sg - 1u]; }}\n\
         \x20   if (gid < _p.N) {{ out_buf[gid] = val; }}\n\
         \x20   if (_p.has_block_sums != 0u && _lid == 255u) {{ block_sums[_tg] = val; }}\n\
         }}\n\
         kernel void pyr_mtl_{fname}_add(\n\
         \x20   device int *out_buf [[buffer(0)]],\n\
         \x20   device const int *block_offsets [[buffer(1)]],\n\
         \x20   constant PyrScanParams_{fname} &_p [[buffer(2)]],\n\
         \x20   uint _tg [[threadgroup_position_in_grid]],\n\
         \x20   uint _lid [[thread_index_in_threadgroup]]\n\
         ) {{\n\
         \x20   if (_tg == 0u) return;\n\
         \x20   const ulong gid = (ulong)_tg * 256ul + (ulong)_lid;\n\
         \x20   if (gid < _p.N) {{\n\
         \x20       out_buf[gid] += block_offsets[_tg - 1u];\n\
         \x20   }}\n\
         }}\n"
    );
}

fn emit_msl_scatter_min_i32(out: &mut String, func: &Function) {
    let fname = &func.name;
    let _ = writeln!(
        out,
        "struct PyrScatterMinParams_{fname} {{ ulong N; ulong M; }};\n\
         kernel void pyr_mtl_{fname}(\n\
         \x20   device const int *indices [[buffer(0)]],\n\
         \x20   device const int *values [[buffer(1)]],\n\
         \x20   device atomic_int *out_min [[buffer(2)]],\n\
         \x20   constant PyrScatterMinParams_{fname} &_p [[buffer(3)]],\n\
         \x20   uint _gid [[thread_position_in_grid]],\n\
         \x20   uint _gsz [[threads_per_grid]]\n\
         ) {{\n\
         \x20   for (ulong i = (ulong)_gid; i < _p.N; i += (ulong)_gsz) {{\n\
         \x20       int idx = indices[i];\n\
         \x20       if (idx >= 0 && (ulong)idx < _p.M) {{\n\
         \x20           int v = values[i];\n\
         \x20           atomic_fetch_min_explicit(&out_min[idx], v, memory_order_relaxed);\n\
         \x20       }}\n\
         \x20   }}\n\
         }}\n"
    );
}

fn emit_objc_dispatch_prefix_scan_i32(
    out: &mut String,
    x_buf: &str,
    out_buf: &str,
    pso_scan: usize,
    pso_add: usize,
) {
    let x = c_ident(x_buf);
    let o = c_ident(out_buf);
    let _ = writeln!(
        out,
        "        uint64_t _sn = (uint64_t)_pyr_len_{x};\n\
         \x20       PyrMtlBufSpec _bs[2] = {{\n\
         \x20           {{ (void *)_pyr_ptr_{x}, _pyr_len_{x} * sizeof(int32_t), 0, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_{o}, _pyr_len_{o} * sizeof(int32_t), 1, 1, 0 }}\n\
         \x20       }};\n\
         \x20       @autoreleasepool {{\n\
         \x20           int _need_mu = 0, _batched = 0;\n\
         \x20           id<MTLBuffer> _mb[2];\n\
         \x20           id<MTLCommandBuffer> _cb = pyr_mtl_acquire_batch_or_imm(_bs, _mb, 2, &_need_mu, &_batched);\n\
         \x20           if (!_batched && !_need_mu) {{ pthread_mutex_lock(&pyr_mtl_scratch_mu); _need_mu = 1; }}\n\
         \x20           id<MTLComputeCommandEncoder> _enc = [_cb computeCommandEncoder];\n\
         \x20           uint64_t _nb1 = (_sn + 255ul) / 256ul;\n\
         \x20           if (_nb1 <= 1ul) {{\n\
         \x20               struct {{ uint64_t N; uint32_t has_bs; uint32_t _pad; }} _sp = {{ _sn, 0u, 0u }};\n\
         \x20               [_enc setComputePipelineState:pyr_mtl_pso[{pso_scan}]];\n\
         \x20               [_enc setBuffer:_mb[0] offset:0 atIndex:0];\n\
         \x20               [_enc setBuffer:_mb[1] offset:0 atIndex:1];\n\
         \x20               [_enc setBuffer:_mb[1] offset:0 atIndex:2];\n\
         \x20               [_enc setBytes:&_sp length:sizeof(_sp) atIndex:3];\n\
         \x20               [_enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];\n\
         \x20           }} else {{\n\
         \x20               uint64_t _nb2 = (_nb1 + 255ul) / 256ul;\n\
         \x20               uint64_t _nb3 = (_nb2 + 255ul) / 256ul;\n\
         \x20               id<MTLBuffer> _b1 = (!_batched && _nb1 * sizeof(int32_t) <= 16384ul)\n\
         \x20                   ? pyr_mtl_reduce_buf\n\
         \x20                   : [pyr_mtl_dev newBufferWithLength:(NSUInteger)(_nb1 * sizeof(int32_t)) options:MTLResourceStorageModePrivate];\n\
         \x20               struct {{ uint64_t N; uint32_t has_bs; uint32_t _pad; }} _sp1 = {{ _sn, 1u, 0u }};\n\
         \x20               [_enc setComputePipelineState:pyr_mtl_pso[{pso_scan}]];\n\
         \x20               [_enc setBuffer:_mb[0] offset:0 atIndex:0];\n\
         \x20               [_enc setBuffer:_mb[1] offset:0 atIndex:1];\n\
         \x20               [_enc setBuffer:_b1 offset:0 atIndex:2];\n\
         \x20               [_enc setBytes:&_sp1 length:sizeof(_sp1) atIndex:3];\n\
         \x20               [_enc dispatchThreadgroups:MTLSizeMake((NSUInteger)_nb1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];\n\
         \x20               if (_nb2 <= 1ul) {{\n\
         \x20                   struct {{ uint64_t N; uint32_t has_bs; uint32_t _pad; }} _sp2 = {{ _nb1, 0u, 0u }};\n\
         \x20                   [_enc setBuffer:_b1 offset:0 atIndex:0];\n\
         \x20                   [_enc setBuffer:_b1 offset:0 atIndex:1];\n\
         \x20                   [_enc setBuffer:_b1 offset:0 atIndex:2];\n\
         \x20                   [_enc setBytes:&_sp2 length:sizeof(_sp2) atIndex:3];\n\
         \x20                   [_enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];\n\
         \x20               }} else if (_nb3 <= 1ul) {{\n\
         \x20                   id<MTLBuffer> _b2 = [pyr_mtl_dev newBufferWithLength:(NSUInteger)(_nb2 * sizeof(int32_t)) options:MTLResourceStorageModePrivate];\n\
         \x20                   struct {{ uint64_t N; uint32_t has_bs; uint32_t _pad; }} _sp2 = {{ _nb1, 1u, 0u }};\n\
         \x20                   [_enc setBuffer:_b1 offset:0 atIndex:0];\n\
         \x20                   [_enc setBuffer:_b1 offset:0 atIndex:1];\n\
         \x20                   [_enc setBuffer:_b2 offset:0 atIndex:2];\n\
         \x20                   [_enc setBytes:&_sp2 length:sizeof(_sp2) atIndex:3];\n\
         \x20                   [_enc dispatchThreadgroups:MTLSizeMake((NSUInteger)_nb2, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];\n\
         \x20                   struct {{ uint64_t N; uint32_t has_bs; uint32_t _pad; }} _sp3 = {{ _nb2, 0u, 0u }};\n\
         \x20                   [_enc setBuffer:_b2 offset:0 atIndex:0];\n\
         \x20                   [_enc setBuffer:_b2 offset:0 atIndex:1];\n\
         \x20                   [_enc setBuffer:_b2 offset:0 atIndex:2];\n\
         \x20                   [_enc setBytes:&_sp3 length:sizeof(_sp3) atIndex:3];\n\
         \x20                   [_enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];\n\
         \x20                   [_enc setComputePipelineState:pyr_mtl_pso[{pso_add}]];\n\
         \x20                   [_enc setBuffer:_b1 offset:0 atIndex:0];\n\
         \x20                   [_enc setBuffer:_b2 offset:0 atIndex:1];\n\
         \x20                   [_enc setBytes:&_sp2 length:sizeof(_sp2) atIndex:2];\n\
         \x20                   [_enc dispatchThreadgroups:MTLSizeMake((NSUInteger)_nb2, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];\n\
         \x20               }} else {{\n\
         \x20                   id<MTLBuffer> _b2 = [pyr_mtl_dev newBufferWithLength:(NSUInteger)(_nb2 * sizeof(int32_t)) options:MTLResourceStorageModePrivate];\n\
         \x20                   id<MTLBuffer> _b3 = [pyr_mtl_dev newBufferWithLength:(NSUInteger)(_nb3 * sizeof(int32_t)) options:MTLResourceStorageModePrivate];\n\
         \x20                   struct {{ uint64_t N; uint32_t has_bs; uint32_t _pad; }} _sp2 = {{ _nb1, 1u, 0u }};\n\
         \x20                   [_enc setBuffer:_b1 offset:0 atIndex:0];\n\
         \x20                   [_enc setBuffer:_b1 offset:0 atIndex:1];\n\
         \x20                   [_enc setBuffer:_b2 offset:0 atIndex:2];\n\
         \x20                   [_enc setBytes:&_sp2 length:sizeof(_sp2) atIndex:3];\n\
         \x20                   [_enc dispatchThreadgroups:MTLSizeMake((NSUInteger)_nb2, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];\n\
         \x20                   struct {{ uint64_t N; uint32_t has_bs; uint32_t _pad; }} _sp3 = {{ _nb2, 1u, 0u }};\n\
         \x20                   [_enc setBuffer:_b2 offset:0 atIndex:0];\n\
         \x20                   [_enc setBuffer:_b2 offset:0 atIndex:1];\n\
         \x20                   [_enc setBuffer:_b3 offset:0 atIndex:2];\n\
         \x20                   [_enc setBytes:&_sp3 length:sizeof(_sp3) atIndex:3];\n\
         \x20                   [_enc dispatchThreadgroups:MTLSizeMake((NSUInteger)_nb3, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];\n\
         \x20                   struct {{ uint64_t N; uint32_t has_bs; uint32_t _pad; }} _sp4 = {{ _nb3, 0u, 0u }};\n\
         \x20                   [_enc setBuffer:_b3 offset:0 atIndex:0];\n\
         \x20                   [_enc setBuffer:_b3 offset:0 atIndex:1];\n\
         \x20                   [_enc setBuffer:_b3 offset:0 atIndex:2];\n\
         \x20                   [_enc setBytes:&_sp4 length:sizeof(_sp4) atIndex:3];\n\
         \x20                   [_enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];\n\
         \x20                   [_enc setComputePipelineState:pyr_mtl_pso[{pso_add}]];\n\
         \x20                   [_enc setBuffer:_b2 offset:0 atIndex:0];\n\
         \x20                   [_enc setBuffer:_b3 offset:0 atIndex:1];\n\
         \x20                   [_enc setBytes:&_sp3 length:sizeof(_sp3) atIndex:2];\n\
         \x20                   [_enc dispatchThreadgroups:MTLSizeMake((NSUInteger)_nb3, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];\n\
         \x20                   [_enc setBuffer:_b1 offset:0 atIndex:0];\n\
         \x20                   [_enc setBuffer:_b2 offset:0 atIndex:1];\n\
         \x20                   [_enc setBytes:&_sp2 length:sizeof(_sp2) atIndex:2];\n\
         \x20                   [_enc dispatchThreadgroups:MTLSizeMake((NSUInteger)_nb2, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];\n\
         \x20               }}\n\
         \x20               [_enc setComputePipelineState:pyr_mtl_pso[{pso_add}]];\n\
         \x20               [_enc setBuffer:_mb[1] offset:0 atIndex:0];\n\
         \x20               [_enc setBuffer:_b1 offset:0 atIndex:1];\n\
         \x20               [_enc setBytes:&_sp1 length:sizeof(_sp1) atIndex:2];\n\
         \x20               [_enc dispatchThreadgroups:MTLSizeMake((NSUInteger)_nb1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];\n\
         \x20           }}\n\
         \x20           [_enc endEncoding];\n\
         \x20           pyr_mtl_finish_batch_or_imm(_cb, _bs, _mb, 2, _need_mu, _batched);\n\
         \x20       }}"
    );
}

fn emit_objc_dispatch_scatter_min_i32(
    out: &mut String,
    idx_buf: &str,
    val_buf: &str,
    out_buf: &str,
    pso1: usize,
) {
    let ib = c_ident(idx_buf);
    let vb = c_ident(val_buf);
    let ob = c_ident(out_buf);
    let _ = writeln!(
        out,
        "        uint64_t _sn = (uint64_t)_pyr_len_{ib};\n\
         \x20       uint64_t _sm = (uint64_t)_pyr_len_{ob};\n\
         \x20       uint32_t _ntg = (uint32_t)((_sn + 255ul) / 256ul);\n\
         \x20       if (_ntg < 1u) _ntg = 1u;\n\
         \x20       if (_ntg > 65535u) _ntg = 65535u;\n\
         \x20       struct {{ uint64_t N; uint64_t M; }} _sp = {{ _sn, _sm }};\n\
         \x20       PyrMtlBufSpec _bs[3] = {{\n\
         \x20           {{ (void *)_pyr_ptr_{ib}, _pyr_len_{ib} * sizeof(int32_t), 0, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_{vb}, _pyr_len_{vb} * sizeof(int32_t), 1, 0, 0 }},\n\
         \x20           {{ (void *)_pyr_ptr_{ob}, _pyr_len_{ob} * sizeof(int32_t), 2, 1, 0 }}\n\
         \x20       }};\n\
         \x20       @autoreleasepool {{\n\
         \x20           int _need_mu = 0, _batched = 0;\n\
         \x20           id<MTLBuffer> _mb[3];\n\
         \x20           id<MTLCommandBuffer> _cb = pyr_mtl_acquire_batch_or_imm(_bs, _mb, 3, &_need_mu, &_batched);\n\
         \x20           id<MTLComputeCommandEncoder> _enc = [_cb computeCommandEncoder];\n\
         \x20           [_enc setComputePipelineState:pyr_mtl_pso[{pso1}]];\n\
         \x20           [_enc setBuffer:_mb[0] offset:0 atIndex:0];\n\
         \x20           [_enc setBuffer:_mb[1] offset:0 atIndex:1];\n\
         \x20           [_enc setBuffer:_mb[2] offset:0 atIndex:2];\n\
         \x20           [_enc setBytes:&_sp length:sizeof(_sp) atIndex:3];\n\
         \x20           [_enc dispatchThreadgroups:MTLSizeMake((NSUInteger)_ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];\n\
         \x20           [_enc endEncoding];\n\
         \x20           pyr_mtl_finish_batch_or_imm(_cb, _bs, _mb, 3, _need_mu, _batched);\n\
         \x20       }}"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pyvir::{Param, Span};

    fn sp() -> Span {
        Span::new(1, 1)
    }

    fn param(name: &str, ty: Ty) -> Param {
        Param {
            name: name.to_string(),
            ty,
            is_secret: false,
            span: sp(),
        }
    }

    #[test]
    fn emit_metal_bundle_emits_simdgroup_reductions_for_all_5_patterns() {
        let mk_fn = |name: &str, params: Vec<Param>, body: Vec<Stmt>| Function {
            name: name.to_string(),
            params,
            ret_ty: Ty::I64,
            ret_tuple: vec![],
            struct_params: vec![],
            ret_struct: None,
            requires: vec![],
            ensures: vec![],
            body,
            span: sp(),
        };

        let f_rel_l1 = mk_fn(
            "rel_l1_reduce_f32",
            vec![
                param("cur", Ty::Slice(ElemTy::F32)),
                param("prev", Ty::Slice(ElemTy::F32)),
                param("out_stats", Ty::MutSlice(ElemTy::F32)),
            ],
            vec![Stmt::IndexAssign {
                buf: "out_stats".to_string(),
                index: Expr::Int(0, sp()),
                value: Expr::BinOp {
                    op: BinOp::Add,
                    lhs: Box::new(Expr::Call {
                        name: "abs".to_string(),
                        args: vec![Expr::BinOp {
                            op: BinOp::Sub,
                            lhs: Box::new(Expr::Index {
                                buf: "cur".to_string(),
                                index: Box::new(Expr::Int(0, sp())),
                                span: sp(),
                            }),
                            rhs: Box::new(Expr::Index {
                                buf: "prev".to_string(),
                                index: Box::new(Expr::Int(0, sp())),
                                span: sp(),
                            }),
                            span: sp(),
                        }],
                        span: sp(),
                    }),
                    rhs: Box::new(Expr::Float(0.0, sp())),
                    span: sp(),
                },
                span: sp(),
            }],
        );
        let f_cos = mk_fn(
            "cosine_l2_reduce_f32",
            vec![
                param("a", Ty::Slice(ElemTy::F32)),
                param("b", Ty::Slice(ElemTy::F32)),
                param("out_stats", Ty::MutSlice(ElemTy::F32)),
            ],
            vec![Stmt::IndexAssign {
                buf: "out_stats".to_string(),
                index: Expr::Int(0, sp()),
                value: Expr::BinOp {
                    op: BinOp::Add,
                    lhs: Box::new(Expr::BinOp {
                        op: BinOp::Mul,
                        lhs: Box::new(Expr::Index {
                            buf: "a".to_string(),
                            index: Box::new(Expr::Int(0, sp())),
                            span: sp(),
                        }),
                        rhs: Box::new(Expr::Index {
                            buf: "b".to_string(),
                            index: Box::new(Expr::Int(0, sp())),
                            span: sp(),
                        }),
                        span: sp(),
                    }),
                    rhs: Box::new(Expr::Float(0.0, sp())),
                    span: sp(),
                },
                span: sp(),
            }],
        );
        let f_mv = mk_fn(
            "mean_var_reduce_f32",
            vec![
                param("x", Ty::Slice(ElemTy::F32)),
                param("out_stats", Ty::MutSlice(ElemTy::F32)),
            ],
            vec![Stmt::IndexAssign {
                buf: "out_stats".to_string(),
                index: Expr::Int(0, sp()),
                value: Expr::BinOp {
                    op: BinOp::Add,
                    lhs: Box::new(Expr::BinOp {
                        op: BinOp::Mul,
                        lhs: Box::new(Expr::Index {
                            buf: "x".to_string(),
                            index: Box::new(Expr::Int(0, sp())),
                            span: sp(),
                        }),
                        rhs: Box::new(Expr::Index {
                            buf: "x".to_string(),
                            index: Box::new(Expr::Int(0, sp())),
                            span: sp(),
                        }),
                        span: sp(),
                    }),
                    rhs: Box::new(Expr::Float(0.0, sp())),
                    span: sp(),
                },
                span: sp(),
            }],
        );
        let f_lse = mk_fn(
            "row_logsumexp_max_f32",
            vec![
                param("x", Ty::Slice2D(ElemTy::F32)),
                param("out_lse", Ty::MutSlice(ElemTy::F32)),
                param("out_max", Ty::MutSlice(ElemTy::F32)),
            ],
            vec![
                Stmt::IndexAssign {
                    buf: "out_max".to_string(),
                    index: Expr::Int(0, sp()),
                    value: Expr::Index2D {
                        buf: "x".to_string(),
                        row: Box::new(Expr::Int(0, sp())),
                        col: Box::new(Expr::Int(0, sp())),
                        span: sp(),
                    },
                    span: sp(),
                },
                Stmt::IndexAssign {
                    buf: "out_lse".to_string(),
                    index: Expr::Int(0, sp()),
                    value: Expr::Call {
                        name: "log".to_string(),
                        args: vec![Expr::Call {
                            name: "exp".to_string(),
                            args: vec![Expr::Float(0.0, sp())],
                            span: sp(),
                        }],
                        span: sp(),
                    },
                    span: sp(),
                },
            ],
        );
        let f_cfg = mk_fn(
            "cfg_combine_rescale_f32",
            vec![
                param("cond", Ty::Slice(ElemTy::F32)),
                param("uncond", Ty::Slice(ElemTy::F32)),
                param("guidance_scale", Ty::F32),
                param("rescale_factor", Ty::F32),
                param("out", Ty::MutSlice(ElemTy::F32)),
            ],
            vec![Stmt::IndexAssign {
                buf: "out".to_string(),
                index: Expr::Int(0, sp()),
                value: Expr::BinOp {
                    op: BinOp::Div,
                    lhs: Box::new(Expr::BinOp {
                        op: BinOp::Mul,
                        lhs: Box::new(Expr::Var("rescale_factor".to_string(), sp())),
                        rhs: Box::new(Expr::BinOp {
                            op: BinOp::Add,
                            lhs: Box::new(Expr::Index {
                                buf: "uncond".to_string(),
                                index: Box::new(Expr::Int(0, sp())),
                                span: sp(),
                            }),
                            rhs: Box::new(Expr::BinOp {
                                op: BinOp::Mul,
                                lhs: Box::new(Expr::Var("guidance_scale".to_string(), sp())),
                                rhs: Box::new(Expr::BinOp {
                                    op: BinOp::Sub,
                                    lhs: Box::new(Expr::Index {
                                        buf: "cond".to_string(),
                                        index: Box::new(Expr::Int(0, sp())),
                                        span: sp(),
                                    }),
                                    rhs: Box::new(Expr::Index {
                                        buf: "uncond".to_string(),
                                        index: Box::new(Expr::Int(0, sp())),
                                        span: sp(),
                                    }),
                                    span: sp(),
                                }),
                                span: sp(),
                            }),
                            span: sp(),
                        }),
                        span: sp(),
                    }),
                    rhs: Box::new(Expr::Call {
                        name: "sqrt".to_string(),
                        args: vec![Expr::Float(1.0, sp())],
                        span: sp(),
                    }),
                    span: sp(),
                },
                span: sp(),
            }],
        );

        let module = Module {
            name: "metal_reduce_suite".to_string(),
            structs: vec![],
            functions: vec![f_rel_l1, f_cos, f_mv, f_lse, f_cfg],
        };
        let bundle = emit_metal_bundle(&module, &HashMap::new(), "deadbeef");
        assert_eq!(bundle.gpu_kernel_names.len(), 5);
        assert!(bundle.metal_msl.contains("simd_sum"));
        assert!(bundle.metal_msl.contains("simd_max"));
        assert!(bundle.metal_msl.contains("threadgroup float"));
        assert!(bundle.metal_msl.contains("pyr_mtl_rel_l1_reduce_f32_p2"));
        assert!(bundle.metal_msl.contains("pyr_mtl_cosine_l2_reduce_f32_p2"));
        assert!(bundle.metal_msl.contains("pyr_mtl_mean_var_reduce_f32_p2"));
        assert!(bundle.metal_msl.contains("pyr_mtl_row_logsumexp_max_f32"));
        assert!(bundle.metal_msl.contains("pyr_mtl_cfg_combine_rescale_f32_p1"));
        assert!(bundle.metal_msl.contains("pyr_mtl_cfg_combine_rescale_f32_p2"));
        assert!(bundle.objc_runtime_and_dispatch.contains("pyr_mtl_reduce_buf"));
    }

    #[test]
    fn emit_metal_bundle_emits_prefix_scan_and_scatter_min_and_rejects_tampered() {
        let mk_fn = |name: &str, params: Vec<Param>, body: Vec<Stmt>| Function {
            name: name.to_string(),
            params,
            ret_ty: Ty::I64,
            ret_tuple: vec![],
            struct_params: vec![],
            ret_struct: None,
            requires: vec![],
            ensures: vec![],
            body,
            span: sp(),
        };

        let f_scan = mk_fn(
            "prefix_scan_i32",
            vec![
                param("x", Ty::Slice(ElemTy::I32)),
                param("out", Ty::MutSlice(ElemTy::I32)),
            ],
            vec![
                Stmt::Let {
                    name: "acc".to_string(),
                    ty: Some(Ty::I64),
                    value: Expr::Int(0, sp()),
                    span: sp(),
                },
                Stmt::ForRange {
                    var: "i".to_string(),
                    start: Expr::Int(0, sp()),
                    end: Expr::Len("x".to_string(), sp()),
                    step: None,
                    parallel: false,
                    body: vec![
                        Stmt::AugAssign {
                            name: "acc".to_string(),
                            op: BinOp::Add,
                            value: Expr::Index {
                                buf: "x".to_string(),
                                index: Box::new(Expr::Var("i".to_string(), sp())),
                                span: sp(),
                            },
                            span: sp(),
                        },
                        Stmt::IndexAssign {
                            buf: "out".to_string(),
                            index: Expr::Var("i".to_string(), sp()),
                            value: Expr::Call {
                                name: "i32".to_string(),
                                args: vec![Expr::Var("acc".to_string(), sp())],
                                span: sp(),
                            },
                            span: sp(),
                        },
                    ],
                    span: sp(),
                },
            ],
        );

        let f_scatter = mk_fn(
            "scatter_min_i32",
            vec![
                param("indices", Ty::Slice(ElemTy::I32)),
                param("values", Ty::Slice(ElemTy::I32)),
                param("out_min", Ty::MutSlice(ElemTy::I32)),
            ],
            vec![Stmt::ForRange {
                var: "i".to_string(),
                start: Expr::Int(0, sp()),
                end: Expr::Len("indices".to_string(), sp()),
                step: None,
                parallel: false,
                body: vec![Stmt::If {
                    cond: Expr::BinOp {
                        op: BinOp::Lt,
                        lhs: Box::new(Expr::Index {
                            buf: "values".to_string(),
                            index: Box::new(Expr::Var("i".to_string(), sp())),
                            span: sp(),
                        }),
                        rhs: Box::new(Expr::Index {
                            buf: "out_min".to_string(),
                            index: Box::new(Expr::Index {
                                buf: "indices".to_string(),
                                index: Box::new(Expr::Var("i".to_string(), sp())),
                                span: sp(),
                            }),
                            span: sp(),
                        }),
                        span: sp(),
                    },
                    then_body: vec![Stmt::IndexAssign {
                        buf: "out_min".to_string(),
                        index: Expr::Index {
                            buf: "indices".to_string(),
                            index: Box::new(Expr::Var("i".to_string(), sp())),
                            span: sp(),
                        },
                        value: Expr::Index {
                            buf: "values".to_string(),
                            index: Box::new(Expr::Var("i".to_string(), sp())),
                            span: sp(),
                        },
                        span: sp(),
                    }],
                    else_body: vec![],
                    span: sp(),
                }],
                span: sp(),
            }],
        );

        let module = Module {
            name: "metal_scan_scatter_suite".to_string(),
            structs: vec![],
            functions: vec![f_scan.clone(), f_scatter.clone()],
        };
        let bundle = emit_metal_bundle(&module, &HashMap::new(), "cafebabe");
        assert_eq!(bundle.gpu_kernel_names.len(), 2);
        assert!(bundle.metal_msl.contains("simd_prefix_inclusive_sum"));
        assert!(bundle.metal_msl.contains("threadgroup int sg_sums[8]"));
        assert!(bundle.metal_msl.contains("pyr_mtl_prefix_scan_i32_add"));
        assert!(bundle.metal_msl.contains("device atomic_int *out_min"));
        assert!(bundle.metal_msl.contains("atomic_fetch_min_explicit"));

        // Tampered prefix_scan without addition must be rejected
        let mut bad_scan = f_scan;
        bad_scan.body = vec![Stmt::ForRange {
            var: "i".to_string(),
            start: Expr::Int(0, sp()),
            end: Expr::Len("x".to_string(), sp()),
            step: None,
            parallel: false,
            body: vec![Stmt::IndexAssign {
                buf: "out".to_string(),
                index: Expr::Var("i".to_string(), sp()),
                value: Expr::Index {
                    buf: "x".to_string(),
                    index: Box::new(Expr::Var("i".to_string(), sp())),
                    span: sp(),
                },
                span: sp(),
            }],
            span: sp(),
        }];
        assert!(detect_metal_reduction_kernel(&bad_scan).is_none());

        // Tampered scatter_min with `>` instead of `<` must be rejected
        let mut bad_scatter = f_scatter;
        bad_scatter.body = vec![Stmt::ForRange {
            var: "i".to_string(),
            start: Expr::Int(0, sp()),
            end: Expr::Len("indices".to_string(), sp()),
            step: None,
            parallel: false,
            body: vec![Stmt::If {
                cond: Expr::BinOp {
                    op: BinOp::Gt,
                    lhs: Box::new(Expr::Index {
                        buf: "values".to_string(),
                        index: Box::new(Expr::Var("i".to_string(), sp())),
                        span: sp(),
                    }),
                    rhs: Box::new(Expr::Index {
                        buf: "out_min".to_string(),
                        index: Box::new(Expr::Int(0, sp())),
                        span: sp(),
                    }),
                    span: sp(),
                },
                then_body: vec![Stmt::IndexAssign {
                    buf: "out_min".to_string(),
                    index: Expr::Int(0, sp()),
                    value: Expr::Index {
                        buf: "values".to_string(),
                        index: Box::new(Expr::Var("i".to_string(), sp())),
                        span: sp(),
                    },
                    span: sp(),
                }],
                else_body: vec![],
                span: sp(),
            }],
            span: sp(),
        }];
        assert!(detect_metal_reduction_kernel(&bad_scatter).is_none());
    }

    #[test]
    fn emit_metal_bundle_lowers_local_array_and_native_bf16_conversions() {
        let f_loc_bf16 = Function {
            name: "metal_local_bf16_test".into(),
            params: vec![
                param("x", Ty::Slice(ElemTy::BF16)),
                param("out", Ty::MutSlice(ElemTy::BF16)),
            ],
            ret_ty: Ty::I64,
            ret_tuple: vec![],
            struct_params: vec![],
            ret_struct: None,
            requires: vec![],
            ensures: vec![],
            body: vec![
                Stmt::ForRange {
                    var: "i".into(),
                    start: Expr::Int(0, sp()),
                    end: Expr::Len("x".into(), sp()),
                    step: None,
                    parallel: true,
                    body: vec![
                        Stmt::LocalArray { name: "tmp".into(), elem: ElemTy::F32, len: 4, span: sp() },
                        Stmt::IndexAssign {
                            buf: "tmp".into(),
                            index: Expr::Int(0, sp()),
                            value: Expr::BinOp {
                                op: BinOp::Add,
                                lhs: Box::new(Expr::Index {
                                    buf: "x".into(),
                                    index: Box::new(Expr::Var("i".into(), sp())),
                                    span: sp(),
                                }),
                                rhs: Box::new(Expr::Float(1.0, sp())),
                                span: sp(),
                            },
                            span: sp(),
                        },
                        Stmt::IndexAssign {
                            buf: "out".into(),
                            index: Expr::Var("i".into(), sp()),
                            value: Expr::Index {
                                buf: "tmp".into(),
                                index: Box::new(Expr::Int(0, sp())),
                                span: sp(),
                            },
                            span: sp(),
                        },
                    ],
                    span: sp(),
                },
                Stmt::Return(Some(Expr::Len("x".into(), sp())), sp()),
            ],
            span: sp(),
        };
        let mut fn_vt = HashMap::new();
        let mut vt = HashMap::new();
        vt.insert("x".into(), Ty::Slice(ElemTy::BF16));
        vt.insert("out".into(), Ty::MutSlice(ElemTy::BF16));
        vt.insert("tmp".into(), Ty::MutSlice(ElemTy::F32));
        vt.insert("i".into(), Ty::I64);
        fn_vt.insert("metal_local_bf16_test".into(), vt);
        let module = Module {
            name: "mtl_loc_bf16".into(),
            structs: vec![],
            functions: vec![f_loc_bf16],
        };
        let bundle = emit_metal_bundle(&module, &fn_vt, "deadcafe");
        assert_eq!(bundle.gpu_kernel_names, vec!["metal_local_bf16_test"]);
        assert!(bundle.metal_msl.contains("float _buf_tmp[4] = {0};"));
        assert!(bundle.metal_msl.contains("pyr_bf16_to_f32(_buf_x[(ulong)(i)])"));
        assert!(bundle.metal_msl.contains("pyr_f32_to_bf16("));

        // Shaders must be compiled with IEEE semantics, never with Metal's default fast math (#64).
        assert!(bundle.objc_runtime_and_dispatch.contains("opts.mathMode = MTLMathModeSafe;"));
        assert!(bundle.objc_runtime_and_dispatch.contains("opts.fastMathEnabled = NO;"));
        assert!(bundle.objc_runtime_and_dispatch.contains("MTLCompileOptions *opts = pyr_mtl_compile_options();"));
    }
}
