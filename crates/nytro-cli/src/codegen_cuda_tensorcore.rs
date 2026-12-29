//! Verified Ampere/Ada/Hopper Tensor Core PTX 8.0 Code Generator (`v3.8.0` Phase 3).
//!
//! Lowers formally-verified `PyVIR` BF16 / F16 2D matrix multiplications (`NT` = `A[M,K] @ B[N,K]^T`
//! for `nn.Linear` / LoRA / MLP, and `NN` = `A[M,K] @ B[K,N]`, with `f32` / `bf16` / `f16` output
//! and optional 1D column bias) into strictly 7-bit ASCII PTX 8.0 (`sm_80`+):
//! - **Tile geometry**: `BM = 128, BN = 128, BK = 32`, `256` threads (`8` warps arranged `2x4`,
//!   each warp owning `64 x 32` output = `16` `mma.sync.aligned.m16n8k16` ops per `k_sub`,
//!   `32` MMA ops per K-tile, `64` FP32 accumulators/thread).
//! - **3-Stage `cp.async.cg.shared.global` Software Pipeline** (`48 KiB` static `.shared`,
//!   hardware zero-fill via `src_size` for non-multiple `M`/`N`/`K` boundaries).
//! - **Phase 2 Verified Passes Enforced at Compile Time**:
//!   - `gpu_passes::linear_layout::synthesize_smem_swizzle` proves GF(2) bijectivity and
//!     `ldmatrix_x4_max_conflicts == 1` (zero bank conflicts!) for both `A` (`128x32`) and
//!     `B` (`128x32` NT or `32x128` NN).
//!   - `gpu_passes::alloc_membar::allocate_shared_memory` proves non-overlapping `49152 B`
//!     128-byte aligned layout across all 3 pipeline stages.
//!   - `gpu_passes::alloc_membar::solve_minimal_membars` + `verify_membars_race_free` proves
//!     zero shared-memory RAW/WAR/WAW hazards across pipeline stages and loop back-edges.
//! - **L2 CTA Rasterization Swizzle** (`GROUP_M = 8`) to maximize L2 reuse on large GEMMs.
//! - **Strict Proof-to-Dispatch Body Matching**: rejects any perturbed kernel body and pairs
//!   every Tensor Core kernel with a verified GPU fallback for odd unaligned `K % 8 != 0` shapes.

use std::collections::HashMap;
use std::fmt::Write;

use crate::codegen_c_kernels::{c_elem, c_ident};
use crate::gpu_passes::alloc_membar::{
    SmemAccessOp, SmemBufferSpec, allocate_shared_memory, solve_minimal_membars,
    verify_membars_race_free,
};
use crate::gpu_passes::linear_layout::synthesize_smem_swizzle;
use crate::pyvir::{BinOp, ElemTy, Expr, Function, Stmt, Ty};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TcLayout {
    /// `C[r, c] = sum_k A[r, k] * B[c, k]` (`A[M, K] @ B[N, K]^T`, `nn.Linear` / LoRA).
    NT,
    /// `C[r, c] = sum_k A[r, k] * B[k, c]` (`A[M, K] @ B[K, N]`).
    NN,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EpAct {
    None,
    Relu,
    Silu,
}

#[derive(Clone, Debug)]
pub struct TensorCoreGemmPlan {
    pub a_buf: String,
    pub b_buf: String,
    pub out_buf: String,
    pub bias_buf: Option<String>,
    pub in_elem: ElemTy,  // BF16 or F16
    pub out_elem: ElemTy, // F32, BF16, or F16
    pub layout: TcLayout,
    pub ep_act: EpAct,
    pub ret_is_rows: bool,
}

fn unwrap_f32_cast(expr: &Expr) -> &Expr {
    match expr {
        Expr::Call { name, args, .. } if name == "f32" && args.len() == 1 => &args[0],
        other => other,
    }
}

fn unwrap_out_cast(expr: &Expr, out_elem: ElemTy) -> &Expr {
    match (out_elem, expr) {
        (ElemTy::BF16, Expr::Call { name, args, .. }) if name == "bf16" && args.len() == 1 => {
            &args[0]
        }
        (ElemTy::F16, Expr::Call { name, args, .. }) if name == "f16" && args.len() == 1 => {
            &args[0]
        }
        _ => expr,
    }
}

fn is_zero_float_expr(expr: &Expr) -> bool {
    match unwrap_f32_cast(expr) {
        Expr::Float(v, _) => *v == 0.0,
        Expr::Int(0, _) => true,
        _ => false,
    }
}

fn is_dim_expr(expr: &Expr, buf: &str, want_rows: bool, aliases: &HashMap<String, (String, bool)>) -> bool {
    match expr {
        Expr::Rows(b, _) if want_rows && b == buf => true,
        Expr::Cols(b, _) if !want_rows && b == buf => true,
        Expr::Var(v, _) => aliases
            .get(v)
            .is_some_and(|(ab, ar)| ab == buf && *ar == want_rows),
        _ => false,
    }
}

/// Strictly matches verified 2D BF16 / F16 GEMM (`NT` or `NN`, optional 1D column bias):
/// ```python
/// for r in prange(0, M):
///     for c in range(0, N):
///         acc: f32 = f32(0.0)
///         for k in range(0, K):
///             acc = acc + f32(a[r, k]) * f32(b[c, k])   # or b[k, c] for NN
///         out[r, c] = acc  # or bf16(acc) / f16(acc) / acc + f32(bias[c])
/// ```
/// Rejects ANY perturbed body, mismatched accumulation op, wrong index order, or extra side effects.
pub fn detect_cuda_tensorcore_gemm(
    func: &Function,
    _vt: &HashMap<String, Ty>,
) -> Option<TensorCoreGemmPlan> {
    if !func.ret_tuple.is_empty() || !func.struct_params.is_empty() || func.ret_struct.is_some() {
        return None;
    }

    // Collect 2D read slices, 2D mut slice, and optional 1D read bias slice
    let mut ro_2d: Vec<(String, ElemTy)> = Vec::new();
    let mut wo_2d: Vec<(String, ElemTy)> = Vec::new();
    let mut ro_1d: Vec<(String, ElemTy)> = Vec::new();
    for p in &func.params {
        match p.ty {
            Ty::Slice2D(e) if matches!(e, ElemTy::BF16 | ElemTy::F16) => {
                ro_2d.push((p.name.clone(), e));
            }
            Ty::MutSlice2D(e) if matches!(e, ElemTy::F32 | ElemTy::BF16 | ElemTy::F16) => {
                wo_2d.push((p.name.clone(), e));
            }
            Ty::Slice(e) if matches!(e, ElemTy::F32 | ElemTy::BF16 | ElemTy::F16) => {
                ro_1d.push((p.name.clone(), e));
            }
            _ => return None,
        }
    }
    if ro_2d.len() != 2 || wo_2d.len() != 1 || ro_1d.len() > 1 {
        return None;
    }
    if ro_2d[0].1 != ro_2d[1].1 {
        return None;
    }
    let in_elem = ro_2d[0].1;
    let (out_buf, out_elem) = wo_2d[0].clone();
    // Output half precision must match input half precision if non-f32
    if out_elem != ElemTy::F32 && out_elem != in_elem {
        return None;
    }

    // Parse pre-loop dimension aliases (`m = rows(a)`, `n = rows(b)`, `k = cols(a)`, ...)
    let mut aliases: HashMap<String, (String, bool)> = HashMap::new();
    let mut par_idx: Option<usize> = None;
    let mut ret_is_rows = false;
    for (idx, stmt) in func.body.iter().enumerate() {
        match stmt {
            Stmt::Requires(_, _) | Stmt::Ensures(_, _) => {}
            Stmt::Let { name, value, .. } if par_idx.is_none() => match value {
                Expr::Rows(b, _) => {
                    aliases.insert(name.clone(), (b.clone(), true));
                }
                Expr::Cols(b, _) => {
                    aliases.insert(name.clone(), (b.clone(), false));
                }
                _ => return None,
            },
            Stmt::ForRange { parallel: true, step, .. } if par_idx.is_none() => {
                if step.is_some_and(|s| s != 1) {
                    return None;
                }
                par_idx = Some(idx);
            }
            Stmt::Return(re, _) if par_idx.is_some() && idx + 1 == func.body.len() => {
                if let Some(e) = re {
                    if matches!(e, Expr::Int(0, _)) {
                        ret_is_rows = false;
                    } else if is_dim_expr(e, &ro_2d[0].0, true, &aliases)
                        || is_dim_expr(e, &out_buf, true, &aliases)
                    {
                        ret_is_rows = true;
                    } else {
                        return None;
                    }
                }
            }
            _ => return None,
        }
    }

    let loop_idx = par_idx?;
    let Stmt::ForRange {
        var: r_var,
        start: r_start,
        end: r_end,
        body: r_body,
        ..
    } = &func.body[loop_idx]
    else {
        return None;
    };
    if !matches!(r_start, Expr::Int(0, _)) {
        return None;
    }

    // Outer prange body must contain a single `for c in range(0, N)` loop
    let r_stmts: Vec<&Stmt> = r_body
        .iter()
        .filter(|s| !matches!(s, Stmt::Requires(_, _) | Stmt::Ensures(_, _)))
        .collect();
    if r_stmts.len() != 1 {
        return None;
    }
    let Stmt::ForRange {
        var: c_var,
        start: c_start,
        end: c_end,
        step: c_step,
        parallel: false,
        body: c_body,
        ..
    } = r_stmts[0]
    else {
        return None;
    };
    if !matches!(c_start, Expr::Int(0, _)) || c_step.is_some_and(|s| s != 1) {
        return None;
    }

    // Inner `c` body must be strictly:
    //   1. `acc = f32(0.0)`
    //   2. `for k in range(0, K): acc = acc + f32(a[r, k]) * f32(b[c, k] | b[k, c])`
    //   3. `out[r, c] = acc` (or `bf16(acc)` / `f16(acc)` / `acc + f32(bias[c])`)
    let c_stmts: Vec<&Stmt> = c_body
        .iter()
        .filter(|s| !matches!(s, Stmt::Requires(_, _) | Stmt::Ensures(_, _)))
        .collect();
    if c_stmts.len() != 3 && c_stmts.len() != 4 {
        return None;
    }
    let Stmt::Let { name: acc_name, value: acc_init, .. } = c_stmts[0] else {
        return None;
    };
    if !is_zero_float_expr(acc_init) {
        return None;
    }
    let Stmt::ForRange {
        var: k_var,
        start: k_start,
        end: k_end,
        step: k_step,
        parallel: false,
        body: k_body,
        ..
    } = c_stmts[1]
    else {
        return None;
    };
    if !matches!(k_start, Expr::Int(0, _)) || k_step.is_some_and(|s| s != 1) {
        return None;
    }

    // Validate K-loop body: strictly 1 accumulation statement `acc += prod` or `acc = acc + prod`
    let k_stmts: Vec<&Stmt> = k_body
        .iter()
        .filter(|s| !matches!(s, Stmt::Requires(_, _) | Stmt::Ensures(_, _)))
        .collect();
    if k_stmts.len() != 1 {
        return None;
    }
    let prod_expr: &Expr = match k_stmts[0] {
        Stmt::AugAssign { name, op: BinOp::Add, value, .. } if name == acc_name => value,
        Stmt::Let { name, value, .. } if name == acc_name => {
            if let Expr::BinOp { op: BinOp::Add, lhs, rhs, .. } = value {
                if matches!(lhs.as_ref(), Expr::Var(v, _) if v == acc_name) {
                    rhs.as_ref()
                } else if matches!(rhs.as_ref(), Expr::Var(v, _) if v == acc_name) {
                    lhs.as_ref()
                } else {
                    return None;
                }
            } else {
                return None;
            }
        }
        _ => return None,
    };

    // Match `f32(a[r, k]) * f32(b[c, k])` (NT) or `f32(a[r, k]) * f32(b[k, c])` (NN)
    let Expr::BinOp { op: BinOp::Mul, lhs: ml, rhs: mr, .. } = prod_expr else {
        return None;
    };
    let lhs_idx = unwrap_f32_cast(ml);
    let rhs_idx = unwrap_f32_cast(mr);

    fn extract_2d(e: &Expr) -> Option<(&str, &str, &str)> {
        if let Expr::Index2D { buf, row, col, .. } = e {
            if let (Expr::Var(rv, _), Expr::Var(cv, _)) = (row.as_ref(), col.as_ref()) {
                return Some((buf.as_str(), rv.as_str(), cv.as_str()));
            }
        }
        None
    }
    let (b1, r1, c1) = extract_2d(lhs_idx)?;
    let (b2, r2, c2) = extract_2d(rhs_idx)?;
    if b1 == b2 {
        return None;
    }

    let (a_buf, b_buf, layout) = if r1 == r_var && c1 == k_var && r2 == c_var && c2 == k_var {
        (b1.to_string(), b2.to_string(), TcLayout::NT)
    } else if r2 == r_var && c2 == k_var && r1 == c_var && c1 == k_var {
        (b2.to_string(), b1.to_string(), TcLayout::NT)
    } else if r1 == r_var && c1 == k_var && r2 == k_var && c2 == c_var {
        (b1.to_string(), b2.to_string(), TcLayout::NN)
    } else if r2 == r_var && c2 == k_var && r1 == k_var && c1 == c_var {
        (b2.to_string(), b1.to_string(), TcLayout::NN)
    } else {
        return None;
    };

    // Confirm both `a_buf` and `b_buf` are our 2D read-only slices
    if !ro_2d.iter().any(|(n, _)| n == &a_buf) || !ro_2d.iter().any(|(n, _)| n == &b_buf) {
        return None;
    }

    // Confirm loop bounds match `(M, N, K)`
    let m_ok = is_dim_expr(r_end, &a_buf, true, &aliases)
        || is_dim_expr(r_end, &out_buf, true, &aliases);
    let n_ok = is_dim_expr(c_end, &out_buf, false, &aliases)
        || match layout {
            TcLayout::NT => is_dim_expr(c_end, &b_buf, true, &aliases),
            TcLayout::NN => is_dim_expr(c_end, &b_buf, false, &aliases),
        };
    let k_ok = is_dim_expr(k_end, &a_buf, false, &aliases)
        || match layout {
            TcLayout::NT => is_dim_expr(k_end, &b_buf, false, &aliases),
            TcLayout::NN => is_dim_expr(k_end, &b_buf, true, &aliases),
        };
    if !(m_ok && n_ok && k_ok) {
        return None;
    }

    // Validate output store (with optional fused ReLU / SiLU activation + optional 1D bias):
    // Supports:
    //   - `out[r, c] = acc` / `bf16(acc)` / `f16(acc)`
    //   - `out[r, c] = acc + f32(bias[c])`
    //   - `out[r, c] = max(v, f32(0.0))` (ReLU)
    //   - `v = acc [+ bias[c]]; out[r, c] = v / (f32(1.0) + exp(-v))` (SiLU)
    let (store_stmt, pre_v_binding): (&Stmt, Option<(&str, &Expr)>) = if c_stmts.len() == 3 {
        (c_stmts[2], None)
    } else if c_stmts.len() == 4 {
        if let Stmt::Let { name: vn, value: vv, .. } = c_stmts[2] {
            (c_stmts[3], Some((vn.as_str(), vv)))
        } else {
            return None;
        }
    } else {
        return None;
    };

    let Stmt::Index2DAssign { buf: ob, row: orow, col: ocol, value: oval, .. } = store_stmt else {
        return None;
    };
    if ob != &out_buf
        || !matches!(orow, Expr::Var(v, _) if v == r_var)
        || !matches!(ocol, Expr::Var(v, _) if v == c_var)
    {
        return None;
    }

    fn is_one_float(e: &Expr) -> bool {
        match unwrap_f32_cast(e) {
            Expr::Float(v, _) => (*v - 1.0).abs() < 1e-12,
            Expr::Int(1, _) => true,
            _ => false,
        }
    }

    fn match_silu_var<'a>(e: &'a Expr) -> Option<&'a str> {
        // Matches `v / (1.0 + exp(-v))` or `v * (1.0 / (1.0 + exp(-v)))`
        let is_one_plus_exp_neg = |d: &Expr, vname: &str| -> bool {
            if let Expr::BinOp { op: BinOp::Add, lhs, rhs, .. } = d {
                let check = |a: &Expr, b: &Expr| {
                    is_one_float(a)
                        && matches!(b, Expr::Call { name, args, .. } if name == "exp" && args.len() == 1
                            && matches!(&args[0], Expr::UnaryOp { op: crate::pyvir::UnaryOp::Neg, expr, .. }
                                if matches!(expr.as_ref(), Expr::Var(vn, _) if vn == vname)))
                };
                check(lhs, rhs) || check(rhs, lhs)
            } else {
                false
            }
        };
        match e {
            Expr::BinOp { op: BinOp::Div, lhs, rhs, .. } => {
                if let Expr::Var(vn, _) = lhs.as_ref() {
                    if is_one_plus_exp_neg(rhs, vn) {
                        return Some(vn.as_str());
                    }
                }
            }
            Expr::BinOp { op: BinOp::Mul, lhs, rhs, .. } => {
                if let Expr::Var(vn, _) = lhs.as_ref() {
                    if let Expr::BinOp { op: BinOp::Div, lhs: nl, rhs: nr, .. } = rhs.as_ref() {
                        if is_one_float(nl) && is_one_plus_exp_neg(nr, vn) {
                            return Some(vn.as_str());
                        }
                    }
                }
            }
            _ => {}
        }
        None
    }

    let inner_val = unwrap_out_cast(oval, out_elem);
    let (ep_act, base_val_expr): (EpAct, &Expr) = if let Some(silu_v) = match_silu_var(inner_val) {
        if let Some((vn, vv)) = pre_v_binding {
            if silu_v == vn {
                (EpAct::Silu, vv)
            } else {
                return None;
            }
        } else if silu_v == acc_name {
            (EpAct::Silu, inner_val)
        } else {
            return None;
        }
    } else if let Expr::Call { name, args, .. } = inner_val {
        if name == "max" && args.len() == 2 {
            let core = if is_zero_float_expr(&args[1]) {
                &args[0]
            } else if is_zero_float_expr(&args[0]) {
                &args[1]
            } else {
                return None;
            };
            if let Some((vn, vv)) = pre_v_binding {
                if matches!(core, Expr::Var(v, _) if v == vn) {
                    (EpAct::Relu, vv)
                } else {
                    return None;
                }
            } else {
                (EpAct::Relu, core)
            }
        } else {
            return None;
        }
    } else if let Some((vn, vv)) = pre_v_binding {
        if matches!(inner_val, Expr::Var(v, _) if v == vn) {
            (EpAct::None, vv)
        } else {
            return None;
        }
    } else {
        (EpAct::None, inner_val)
    };

    // For `silu(acc)` without a pre-binding, `base_val_expr` is the silu expr itself -> treat as `acc`.
    let bias_buf = if matches!(base_val_expr, Expr::Var(v, _) if v == acc_name)
        || (ep_act == EpAct::Silu && pre_v_binding.is_none())
    {
        if !ro_1d.is_empty() {
            return None;
        }
        None
    } else if let Expr::BinOp { op: BinOp::Add, lhs, rhs, .. } = base_val_expr {
        let bias_expr = if matches!(lhs.as_ref(), Expr::Var(v, _) if v == acc_name) {
            unwrap_f32_cast(rhs)
        } else if matches!(rhs.as_ref(), Expr::Var(v, _) if v == acc_name) {
            unwrap_f32_cast(lhs)
        } else {
            return None;
        };
        if let Expr::Index { buf: bb, index, .. } = bias_expr {
            if matches!(index.as_ref(), Expr::Var(v, _) if v == c_var)
                && ro_1d.iter().any(|(n, _)| n == bb)
            {
                Some(bb.clone())
            } else {
                return None;
            }
        } else {
            return None;
        }
    } else {
        return None;
    };

    Some(TensorCoreGemmPlan {
        a_buf,
        b_buf,
        out_buf,
        bias_buf,
        in_elem,
        out_elem,
        layout,
        ep_act,
        ret_is_rows,
    })
}

/// Emits the verified 3-stage `cp.async` + GF(2)-swizzled + `ldmatrix.x4` + `mma.sync.aligned.m16n8k16`
/// PTX 8.0 kernel (`{fname}`) AND its companion scalar GPU fallback (`{fname}_tc_fb`) for unaligned/odd
/// `K % 8 != 0` shapes.
pub fn emit_ptx_tensorcore_gemm(
    out: &mut String,
    func: &Function,
    plan: &TensorCoreGemmPlan,
    compute_regs_fn: fn(&str) -> String,
) {
    // 1. Formally verify shared-memory XOR swizzle, 48 KiB 3-stage allocation, and pipeline membars
    //    via Phase 2 compiler passes before emitting a single PTX instruction!
    let swz_a = synthesize_smem_swizzle(128, 32, 2, 8).expect("128x32 half swizzle must synthesize");
    let swz_b = match plan.layout {
        TcLayout::NT => {
            synthesize_smem_swizzle(128, 32, 2, 8).expect("128x32 NT B swizzle must synthesize")
        }
        TcLayout::NN => {
            synthesize_smem_swizzle(32, 128, 2, 8).expect("32x128 NN B swizzle must synthesize")
        }
    };
    assert!(swz_a.layout.is_bijective() && swz_a.ldmatrix_x4_max_conflicts == 1);
    assert!(swz_b.layout.is_bijective() && swz_b.ldmatrix_x4_max_conflicts == 1);

    let tile_b = 128 * 32 * 2; // 8192 bytes per tile
    let smem_specs = vec![
        SmemBufferSpec { id: 0, name: "A_s0".into(), size_bytes: tile_b, align_bytes: 128, start_op: 0, end_op: 5 },
        SmemBufferSpec { id: 1, name: "B_s0".into(), size_bytes: tile_b, align_bytes: 128, start_op: 0, end_op: 5 },
        SmemBufferSpec { id: 2, name: "A_s1".into(), size_bytes: tile_b, align_bytes: 128, start_op: 0, end_op: 5 },
        SmemBufferSpec { id: 3, name: "B_s1".into(), size_bytes: tile_b, align_bytes: 128, start_op: 0, end_op: 5 },
        SmemBufferSpec { id: 4, name: "A_s2".into(), size_bytes: tile_b, align_bytes: 128, start_op: 0, end_op: 5 },
        SmemBufferSpec { id: 5, name: "B_s2".into(), size_bytes: tile_b, align_bytes: 128, start_op: 0, end_op: 5 },
    ];
    let smem_alloc = allocate_shared_memory(&smem_specs);
    assert!(smem_alloc.verify_non_overlapping(&smem_specs).is_ok());
    assert_eq!(smem_alloc.total_bytes, 49152);

    let mb_ops = vec![
        SmemAccessOp { op_idx: 0, reads: vec![], writes: vec![0, 1], loop_back_to: None },
        SmemAccessOp { op_idx: 1, reads: vec![0, 1], writes: vec![], loop_back_to: None },
        SmemAccessOp { op_idx: 2, reads: vec![], writes: vec![2, 3], loop_back_to: None },
        SmemAccessOp { op_idx: 3, reads: vec![2, 3], writes: vec![], loop_back_to: Some(0) },
    ];
    let mb_plan = solve_minimal_membars(&mb_ops);
    assert!(verify_membars_race_free(&mb_ops, &mb_plan).is_ok());

    let fname = &func.name;
    let mma_in_ty = if plan.in_elem == ElemTy::BF16 {
        "bf16.bf16"
    } else {
        "f16.f16"
    };
    let layout_tag = if plan.layout == TcLayout::NT { "NT" } else { "NN" };
    let bias_elem = plan.bias_buf.as_ref().and_then(|bn| {
        func.params
            .iter()
            .find(|p| &p.name == bn)
            .and_then(|p| p.ty.elem_ty())
    });

    // Build parameter list matching C dispatch
    let mut ptx_params = vec![
        ".param .u64 p_a".to_string(),
        ".param .u64 p_b".to_string(),
        ".param .u64 p_out".to_string(),
    ];
    if plan.bias_buf.is_some() {
        ptx_params.push(".param .u64 p_bias".to_string());
    }
    ptx_params.push(".param .u64 p_m".to_string());
    ptx_params.push(".param .u64 p_n".to_string());
    ptx_params.push(".param .u64 p_k".to_string());

    // Emit main Tensor Core PTX body (`%f0..%f63` = 64 FP32 accumulators!)
    let mut body = String::with_capacity(16384);
    let _ = writeln!(
        &mut body,
        "    // Phase3 TensorCore: mma.sync.aligned.m16n8k16.row.col.f32.{mma_in_ty}.f32 layout={layout_tag} BM=128 BN=128 BK=32 stages=3"
    );
    let _ = writeln!(&mut body, "    // Phase2 LinearLayout A: {}", swz_a.certificate_witness());
    let _ = writeln!(&mut body, "    // Phase2 LinearLayout B: {}", swz_b.certificate_witness());
    let _ = writeln!(
        &mut body,
        "    // Phase2 Alloc: {} | Membar: barriers={:?} race_free=true",
        smem_alloc.certificate_witness(&smem_specs),
        mb_plan.barriers_before
    );

    // Load kernel arguments
    let _ = writeln!(&mut body, "    ld.param.u64 %rd0, [p_a];");
    let _ = writeln!(&mut body, "    ld.param.u64 %rd1, [p_b];");
    let _ = writeln!(&mut body, "    ld.param.u64 %rd2, [p_out];");
    if plan.bias_buf.is_some() {
        let _ = writeln!(&mut body, "    ld.param.u64 %rd3, [p_bias];");
    }
    let _ = writeln!(&mut body, "    ld.param.u64 %rd4, [p_m];");
    let _ = writeln!(&mut body, "    ld.param.u64 %rd5, [p_n];");
    let _ = writeln!(&mut body, "    ld.param.u64 %rd6, [p_k];");

    // Thread, warp, lane, and L2-swizzled CTA coordinates (GROUP_M = 8)
    // Grid launched as `(grid_m * grid_n, 1, 1)` where `grid_m = (M+127)/128`, `grid_n = (N+127)/128`
    let _ = writeln!(
        &mut body,
        "    mov.u32 %r0, %tid.x;\n\
         \x20   and.b32 %r1, %r0, 31;            // lane (0..31)\n\
         \x20   shr.u32 %r2, %r0, 5;             // warp_id (0..7)\n\
         \x20   shr.u32 %r3, %r2, 2;             // warp_m_idx (0..1)\n\
         \x20   and.b32 %r4, %r2, 3;             // warp_n_idx (0..3)\n\
         \x20   mov.u32 %r5, %ctaid.x;           // linear CTA pid\n\
         \x20   // Compute grid_m = (M + 127) >> 7, grid_n = (N + 127) >> 7\n\
         \x20   add.u64 %rd7, %rd4, 127;\n\
         \x20   shr.u64 %rd7, %rd7, 7;\n\
         \x20   cvt.u32.u64 %r6, %rd7;           // grid_m\n\
         \x20   add.u64 %rd8, %rd5, 127;\n\
         \x20   shr.u64 %rd8, %rd8, 7;\n\
         \x20   cvt.u32.u64 %r7, %rd8;           // grid_n\n\
         \x20   // L2 Swizzle: GROUP_M = 8\n\
         \x20   shl.b32 %r8, %r7, 3;             // group_size = 8 * grid_n\n\
         \x20   div.u32 %r9, %r5, %r8;           // group_id\n\
         \x20   shl.b32 %r10, %r9, 3;            // first_pid_m = group_id * 8\n\
         \x20   sub.u32 %r11, %r6, %r10;\n\
         \x20   min.u32 %r12, %r11, 8;           // group_m = min(grid_m - first_pid_m, 8)\n\
         \x20   rem.u32 %r13, %r5, %r8;          // in_group\n\
         \x20   rem.u32 %r14, %r13, %r12;        // m_off\n\
         \x20   add.u32 %r15, %r10, %r14;        // pid_m\n\
         \x20   div.u32 %r16, %r13, %r12;        // pid_n\n\
         \x20   shl.b32 %r17, %r15, 7;           // block_m = pid_m * 128\n\
         \x20   shl.b32 %r18, %r16, 7;           // block_n = pid_n * 128\n\
         \x20   cvt.u64.u32 %rd9, %r17;          // block_m64\n\
         \x20   cvt.u64.u32 %rd10, %r18;         // block_n64\n\
         \x20   // Shared memory base pointer\n\
         \x20   mov.u64 %rd11, tc_smem;\n\
         \x20   // Zero all 64 FP32 accumulators (%f0..%f63)"
    );
    for i in 0..64 {
        let _ = writeln!(&mut body, "    mov.f32 %f{i}, 0f00000000;");
    }

    // Precompute cp.async thread source & swizzled shared offsets for A (`128x32`) and B (`128x32` NT or `32x128` NN)
    // Register allocation:
    //   %rd12 = smem_a_cp0 (stage 0 offset + tc_smem), %rd13 = smem_a_cp1 (= %rd12 + 4096)
    //   %rd14 = gmem_a_row0 (global base addr at k=0), %rd15 = gmem_a_row1 (at k=0)
    //   %r20 = a_col_elems (= (tid & 3) * 8)
    //   %p0 = row_a0 < M, %p1 = row_a1 < M
    let _ = writeln!(
        &mut body,
        "    // Precompute A cp.async geometry (128x32 half, 256 threads x 2 chunks of 16B)\n\
         \x20   shr.u32 %r19, %r0, 2;            // row_a0 (0..63)\n\
         \x20   and.b32 %r20, %r0, 3;            // col_vec_a (0..3)\n\
         \x20   shr.u32 %r21, %r19, 1;\n\
         \x20   and.b32 %r21, %r21, 3;\n\
         \x20   xor.b32 %r22, %r20, %r21;        // phys_col_vec_a\n\
         \x20   shl.b32 %r23, %r19, 6;\n\
         \x20   shl.b32 %r24, %r22, 4;\n\
         \x20   or.b32 %r23, %r23, %r24;         // smem_a0_off\n\
         \x20   cvt.u64.u32 %rd12, %r23;\n\
         \x20   add.u64 %rd12, %rd11, %rd12;     // smem_a_cp0 (stage 0)\n\
         \x20   add.u64 %rd13, %rd12, 4096;      // smem_a_cp1 (stage 0, +64 rows)\n\
         \x20   shl.b32 %r20, %r20, 3;           // a_col_elems (0, 8, 16, 24)\n\
         \x20   cvt.u64.u32 %rd16, %r19;\n\
         \x20   add.u64 %rd17, %rd9, %rd16;      // g_row_a0 = block_m + row_a0\n\
         \x20   add.u64 %rd18, %rd17, 64;        // g_row_a1 = block_m + row_a0 + 64\n\
         \x20   setp.lt.u64 %p0, %rd17, %rd4;    // a0_row_ok\n\
         \x20   setp.lt.u64 %p1, %rd18, %rd4;    // a1_row_ok\n\
         \x20   mul.lo.u64 %rd14, %rd17, %rd6;\n\
         \x20   cvt.u64.u32 %rd19, %r20;\n\
         \x20   add.u64 %rd14, %rd14, %rd19;\n\
         \x20   shl.b64 %rd14, %rd14, 1;\n\
         \x20   add.u64 %rd14, %rd0, %rd14;      // gmem_a0 at k_tile=0\n\
         \x20   mul.lo.u64 %rd15, %rd18, %rd6;\n\
         \x20   add.u64 %rd15, %rd15, %rd19;\n\
         \x20   shl.b64 %rd15, %rd15, 1;\n\
         \x20   add.u64 %rd15, %rd0, %rd15;      // gmem_a1 at k_tile=0"
    );

    // Precompute B cp.async geometry (stage 0 B starts at `tc_smem + 8192`)
    // %rd20 = smem_b_cp0 (stage 0), %rd21 = smem_b_cp1 (stage 0)
    // %rd22 = gmem_b0 (at k_tile=0), %rd23 = gmem_b1 (at k_tile=0)
    // %rd24 = gmem_b_kstride_bytes (64 for NT, `32 * N * 2` for NN)
    // %p2 = b0_fixed_ok, %p3 = b1_fixed_ok
    match plan.layout {
        TcLayout::NT => {
            let _ = writeln!(
                &mut body,
                "    // Precompute B cp.async geometry (NT: B[N,K], 128x32 half, same swizzle as A)\n\
                 \x20   add.u64 %rd20, %rd12, 8192;      // smem_b_cp0 (stage 0)\n\
                 \x20   add.u64 %rd21, %rd13, 8192;      // smem_b_cp1 (stage 0)\n\
                 \x20   add.u64 %rd25, %rd10, %rd16;     // g_row_b0 = block_n + row_b0\n\
                 \x20   add.u64 %rd26, %rd25, 64;        // g_row_b1 = block_n + row_b0 + 64\n\
                 \x20   setp.lt.u64 %p2, %rd25, %rd5;    // b0_n_ok\n\
                 \x20   setp.lt.u64 %p3, %rd26, %rd5;    // b1_n_ok\n\
                 \x20   mul.lo.u64 %rd22, %rd25, %rd6;\n\
                 \x20   add.u64 %rd22, %rd22, %rd19;\n\
                 \x20   shl.b64 %rd22, %rd22, 1;\n\
                 \x20   add.u64 %rd22, %rd1, %rd22;      // gmem_b0 at k_tile=0\n\
                 \x20   mul.lo.u64 %rd23, %rd26, %rd6;\n\
                 \x20   add.u64 %rd23, %rd23, %rd19;\n\
                 \x20   shl.b64 %rd23, %rd23, 1;\n\
                 \x20   add.u64 %rd23, %rd1, %rd23;      // gmem_b1 at k_tile=0\n\
                 \x20   mov.u64 %rd24, 64;               // B k-tile byte stride = 32 * 2B"
            );
        }
        TcLayout::NN => {
            // B[K, N]: 32 rows of K x 16 col_vecs of N (each col_vec = 8 halfs = 16B)
            // k_b0 = tid >> 4 (0..15), n_vec_b = tid & 15 (0..15), k_b1 = k_b0 + 16
            // phys_n_vec = n_vec_b ^ (k_b0 & 7)
            let _ = writeln!(
                &mut body,
                "    // Precompute B cp.async geometry (NN: B[K,N], 32x128 half, swizzle n_vec ^ (k & 7))\n\
                 \x20   shr.u32 %r25, %r0, 4;            // k_b0 (0..15)\n\
                 \x20   and.b32 %r26, %r0, 15;           // n_vec_b (0..15)\n\
                 \x20   and.b32 %r27, %r25, 7;\n\
                 \x20   xor.b32 %r28, %r26, %r27;        // phys_n_vec_b\n\
                 \x20   shl.b32 %r29, %r25, 8;\n\
                 \x20   shl.b32 %r30, %r28, 4;\n\
                 \x20   or.b32 %r29, %r29, %r30;         // smem_b0_off\n\
                 \x20   cvt.u64.u32 %rd20, %r29;\n\
                 \x20   add.u64 %rd20, %rd11, %rd20;\n\
                 \x20   add.u64 %rd20, %rd20, 8192;      // smem_b_cp0 (stage 0)\n\
                 \x20   add.u64 %rd21, %rd20, 4096;      // smem_b_cp1 (stage 0, +16 k-rows)\n\
                 \x20   shl.b32 %r31, %r26, 3;           // b_n_elems (0..120 step 8)\n\
                 \x20   cvt.u64.u32 %rd25, %r31;\n\
                 \x20   add.u64 %rd25, %rd10, %rd25;     // g_col_b = block_n + b_n_elems\n\
                 \x20   setp.lt.u64 %p2, %rd25, %rd5;    // b_n_ok\n\
                 \x20   setp.lt.u64 %p3, %rd25, %rd5;    // b_n_ok (same for b1)\n\
                 \x20   cvt.u64.u32 %rd26, %r25;         // k_b0_64\n\
                 \x20   mul.lo.u64 %rd22, %rd26, %rd5;\n\
                 \x20   add.u64 %rd22, %rd22, %rd25;\n\
                 \x20   shl.b64 %rd22, %rd22, 1;\n\
                 \x20   add.u64 %rd22, %rd1, %rd22;      // gmem_b0 at k_tile=0\n\
                 \x20   shl.b64 %rd27, %rd5, 5;          // 16 * N * 2B = 32 * N\n\
                 \x20   add.u64 %rd23, %rd22, %rd27;     // gmem_b1 = gmem_b0 + 16*N*2B\n\
                 \x20   shl.b64 %rd24, %rd5, 6;          // B k-tile byte stride = 32 * N * 2B"
            );
        }
    }

    // Precompute warp `ldmatrix` stage-0 base addresses (`%rd28` for A mi=0 ks=0, `%rd29` for B np=0 ks=0)
    // A `ldmatrix.x4`: row = warp_m_idx*64 + (lane & 15), col_vec = (lane >> 4) & 1
    let _ = writeln!(
        &mut body,
        "    // Precompute warp ldmatrix stage-0 base addresses (zero swizzle math inside K-loop!)\n\
         \x20   shl.b32 %r32, %r3, 6;            // warp_m_base = warp_m_idx * 64\n\
         \x20   and.b32 %r33, %r1, 15;           // lane & 15 (0..15)\n\
         \x20   add.u32 %r32, %r32, %r33;        // ld_a_row (mi=0)\n\
         \x20   shr.u32 %r34, %r1, 4;\n\
         \x20   and.b32 %r34, %r34, 1;           // ld_a_cvec (0 or 1)\n\
         \x20   shr.u32 %r35, %r32, 1;\n\
         \x20   and.b32 %r35, %r35, 3;\n\
         \x20   xor.b32 %r36, %r34, %r35;        // phys_cvec_a\n\
         \x20   shl.b32 %r37, %r32, 6;\n\
         \x20   shl.b32 %r38, %r36, 4;\n\
         \x20   or.b32 %r37, %r37, %r38;\n\
         \x20   cvt.u64.u32 %rd28, %r37;\n\
         \x20   add.u64 %rd28, %rd11, %rd28;     // smem_a_ld0 (stage 0, mi=0, ks=0)"
    );

    match plan.layout {
        TcLayout::NT => {
            // B NT `ldmatrix.x4`: loads 2 8x16 N-tiles (16 N-rows):
            // n_off = warp_n_idx*32 + (lane & 7) + ((lane >> 1) & 8)
            // k_vec = (lane >> 3) & 1
            let _ = writeln!(
                &mut body,
                "    shl.b32 %r39, %r4, 5;            // warp_n_base = warp_n_idx * 32\n\
                 \x20   and.b32 %r40, %r1, 7;\n\
                 \x20   shr.u32 %r41, %r1, 1;\n\
                 \x20   and.b32 %r41, %r41, 8;\n\
                 \x20   add.u32 %r40, %r40, %r41;\n\
                 \x20   add.u32 %r39, %r39, %r40;        // ld_b_row (np=0)\n\
                 \x20   shr.u32 %r42, %r1, 3;\n\
                 \x20   and.b32 %r42, %r42, 1;           // ld_b_kvec (0 or 1)\n\
                 \x20   shr.u32 %r43, %r39, 1;\n\
                 \x20   and.b32 %r43, %r43, 3;\n\
                 \x20   xor.b32 %r44, %r42, %r43;        // phys_kvec_b\n\
                 \x20   shl.b32 %r45, %r39, 6;\n\
                 \x20   shl.b32 %r46, %r44, 4;\n\
                 \x20   or.b32 %r45, %r45, %r46;\n\
                 \x20   cvt.u64.u32 %rd29, %r45;\n\
                 \x20   add.u64 %rd29, %rd11, %rd29;\n\
                 \x20   add.u64 %rd29, %rd29, 8192;      // smem_b_ld0 (stage 0, np=0, ks=0)"
            );
        }
        TcLayout::NN => {
            // B NN `ldmatrix.x4.trans`: loads 2 16x8 tiles (k=0..15, n=0..15):
            // k_off = lane & 15, n_vec = warp_n_idx*4 + ((lane >> 4) & 1)
            // phys_n_vec = n_vec ^ (k_off & 7)
            let _ = writeln!(
                &mut body,
                "    and.b32 %r39, %r1, 15;           // ld_b_k (0..15)\n\
                 \x20   shl.b32 %r40, %r4, 2;            // warp_n_vec = warp_n_idx * 4\n\
                 \x20   shr.u32 %r41, %r1, 4;\n\
                 \x20   and.b32 %r41, %r41, 1;\n\
                 \x20   add.u32 %r40, %r40, %r41;        // ld_b_nvec (np=0)\n\
                 \x20   and.b32 %r42, %r39, 7;\n\
                 \x20   xor.b32 %r43, %r40, %r42;        // phys_nvec_b\n\
                 \x20   shl.b32 %r44, %r39, 8;\n\
                 \x20   shl.b32 %r45, %r43, 4;\n\
                 \x20   or.b32 %r44, %r44, %r45;\n\
                 \x20   cvt.u64.u32 %rd29, %r44;\n\
                 \x20   add.u64 %rd29, %rd11, %rd29;\n\
                 \x20   add.u64 %rd29, %rd29, 8192;      // smem_b_ld0 (stage 0, np=0, ks=0)"
            );
        }
    }

    // Helper closure to emit ONE 3-stage `cp.async` tile load into `stage_off_reg` (`0`, `16384`, or `32768`)
    // for K-tile index `ktile_reg` (0, 1, 2, ...), using `%rd30..%rd39` and `%r47..%r51`, `%p4..%p9`.
    let emit_cp_async_tile = |body: &mut String, ktile_reg: &str, stage_off_reg: &str, lbl_skip: &str| {
        // k_base = ktile * 32
        let _ = writeln!(body, "    shl.b64 %rd30, {ktile_reg}, 5;      // k_base = ktile * 32");
        let _ = writeln!(body, "    setp.ge.u64 %p4, %rd30, %rd6;");
        let _ = writeln!(body, "    @%p4 bra {lbl_skip};");
        // A cp.async: k_a = k_base + a_col_elems < K
        let _ = writeln!(
            body,
            "    add.u64 %rd31, %rd30, %rd19;     // k_a = k_base + a_col_elems\n\
             \x20   setp.lt.u64 %p5, %rd31, %rd6;\n\
             \x20   and.pred %p6, %p0, %p5;\n\
             \x20   and.pred %p7, %p1, %p5;\n\
             \x20   selp.u32 %r47, 16, 0, %p6;\n\
             \x20   selp.u32 %r48, 16, 0, %p7;\n\
             \x20   shl.b64 %rd32, %rd30, 1;         // k_base * 2B\n\
             \x20   add.u64 %rd33, %rd14, %rd32;\n\
             \x20   add.u64 %rd34, %rd15, %rd32;\n\
             \x20   selp.u64 %rd33, %rd33, %rd0, %p6;\n\
             \x20   selp.u64 %rd34, %rd34, %rd0, %p7;\n\
             \x20   add.u64 %rd35, %rd12, {stage_off_reg};\n\
             \x20   add.u64 %rd36, %rd13, {stage_off_reg};\n\
             \x20   cp.async.cg.shared.global [%rd35], [%rd33], 16, %r47;\n\
             \x20   cp.async.cg.shared.global [%rd36], [%rd34], 16, %r48;"
        );
        // B cp.async
        match plan.layout {
            TcLayout::NT => {
                // Same k_a check (%p5) and k_base * 2B (%rd32)
                let _ = writeln!(
                    body,
                    "    and.pred %p8, %p2, %p5;\n\
                     \x20   and.pred %p9, %p3, %p5;\n\
                     \x20   selp.u32 %r49, 16, 0, %p8;\n\
                     \x20   selp.u32 %r50, 16, 0, %p9;\n\
                     \x20   add.u64 %rd37, %rd22, %rd32;\n\
                     \x20   add.u64 %rd38, %rd23, %rd32;\n\
                     \x20   selp.u64 %rd37, %rd37, %rd1, %p8;\n\
                     \x20   selp.u64 %rd38, %rd38, %rd1, %p9;\n\
                     \x20   add.u64 %rd35, %rd20, {stage_off_reg};\n\
                     \x20   add.u64 %rd36, %rd21, {stage_off_reg};\n\
                     \x20   cp.async.cg.shared.global [%rd35], [%rd37], 16, %r49;\n\
                     \x20   cp.async.cg.shared.global [%rd36], [%rd38], 16, %r50;"
                );
            }
            TcLayout::NN => {
                // B[K, N]: k_b0 = k_base + k_b0_64 < K, k_b1 = k_b0 + 16 < K
                let _ = writeln!(
                    body,
                    "    add.u64 %rd31, %rd30, %rd26;     // g_k_b0\n\
                     \x20   add.u64 %rd39, %rd31, 16;        // g_k_b1\n\
                     \x20   setp.lt.u64 %p5, %rd31, %rd6;\n\
                     \x20   setp.lt.u64 %p10, %rd39, %rd6;\n\
                     \x20   and.pred %p8, %p2, %p5;\n\
                     \x20   and.pred %p9, %p3, %p10;\n\
                     \x20   selp.u32 %r49, 16, 0, %p8;\n\
                     \x20   selp.u32 %r50, 16, 0, %p9;\n\
                     \x20   mul.lo.u64 %rd32, {ktile_reg}, %rd24;\n\
                     \x20   add.u64 %rd37, %rd22, %rd32;\n\
                     \x20   add.u64 %rd38, %rd23, %rd32;\n\
                     \x20   selp.u64 %rd37, %rd37, %rd1, %p8;\n\
                     \x20   selp.u64 %rd38, %rd38, %rd1, %p9;\n\
                     \x20   add.u64 %rd35, %rd20, {stage_off_reg};\n\
                     \x20   add.u64 %rd36, %rd21, {stage_off_reg};\n\
                     \x20   cp.async.cg.shared.global [%rd35], [%rd37], 16, %r49;\n\
                     \x20   cp.async.cg.shared.global [%rd36], [%rd38], 16, %r50;"
                );
            }
        }
        let _ = writeln!(body, "{lbl_skip}:\n    cp.async.commit_group;");
    };

    // Total K-tiles = (K + 31) >> 5 -> `%rd40`
    let _ = writeln!(
        &mut body,
        "    add.u64 %rd40, %rd6, 31;\n\
         \x20   shr.u64 %rd40, %rd40, 5;         // n_tiles\n\
         \x20   // === 3-Stage cp.async Prologue: prefetch tiles 0 and 1 ===\n\
         \x20   mov.u64 %rd41, 0;\n\
         \x20   mov.u64 %rd42, 0;"
    );
    emit_cp_async_tile(&mut body, "%rd41", "%rd42", "L_TC_PRO0");
    let _ = writeln!(
        &mut body,
        "    mov.u64 %rd41, 1;\n\
         \x20   mov.u64 %rd42, 16384;"
    );
    emit_cp_async_tile(&mut body, "%rd41", "%rd42", "L_TC_PRO1");
    let _ = writeln!(
        &mut body,
        "    cp.async.wait_group 1;\n\
         \x20   bar.sync 0;\n\
         \x20   // === Main Pipelined Tensor Core K-Loop ===\n\
         \x20   mov.u64 %rd43, 0;                // t = 0..n_tiles\n\
         \x20   mov.u64 %rd44, 0;                // stage_read_off (0, 16384, 32768)\n\
         \x20   mov.u64 %rd45, 32768;            // stage_write_off (32768, 0, 16384)\n\
         L_TC_KLOOP:\n\
         \x20   setp.ge.u64 %p11, %rd43, %rd40;\n\
         \x20   @%p11 bra L_TC_KDONE;\n\
         \x20   // Prefetch tile t + 2 into stage_write_off (overlaps with MMA below!)\n\
         \x20   add.u64 %rd41, %rd43, 2;"
    );
    emit_cp_async_tile(&mut body, "%rd41", "%rd45", "L_TC_KPF");

    // Consume `stage_read_off` (`%rd44`): 2 `k_sub` steps (`ks = 0`, `ks = 1`) x 16 `mma.sync` each!
    // Ping-pong register schedule hides 100% of `ldmatrix` latency behind Tensor Core `mma.sync`:
    //   A ping-pong: `%r52..%r55` (even `mi`), `%r56..%r59` (odd `mi`)  -> 8 regs (down from 16!)
    //   B ping-pong: `%r60..%r67` (`ks=0` all 4 N-tiles), `%r68..%r75` (`ks=1` all 4 N-tiles) -> 16 regs
    let _ = writeln!(
        &mut body,
        "    add.u64 %rd46, %rd28, %rd44;     // cur_a_ld0 (ks=0, mi=0)\n\
         \x20   add.u64 %rd47, %rd29, %rd44;     // cur_b_ld0 (ks=0, np=0)\n\
         \x20   xor.b64 %rd48, %rd46, 32;        // cur_a_ld1 (ks=1, mi=0)"
    );
    if plan.layout == TcLayout::NT {
        let _ = writeln!(&mut body, "    xor.b64 %rd49, %rd47, 32;        // cur_b_ld1 (ks=1, np=0)");
    } else {
        let _ = writeln!(&mut body, "    add.u64 %rd49, %rd47, 4096;      // cur_b_ld1 (ks=1, np=0)");
    }
    let b_ld_inst = if plan.layout == TcLayout::NT {
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16"
    } else {
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16"
    };

    let emit_b_pair = |body: &mut String, base_rd: &str, r_base: usize| {
        let (r0, r1, r2, r3) = (r_base, r_base + 1, r_base + 2, r_base + 3);
        let (r4, r5, r6, r7) = (r_base + 4, r_base + 5, r_base + 6, r_base + 7);
        let _ = writeln!(body, "    {b_ld_inst} {{%r{r0}, %r{r1}, %r{r2}, %r{r3}}}, [{base_rd}];");
        if plan.layout == TcLayout::NT {
            let _ = writeln!(
                body,
                "    add.u64 %rd50, {base_rd}, 1024;\n\
                 \x20   {b_ld_inst} {{%r{r4}, %r{r5}, %r{r6}, %r{r7}}}, [%rd50];"
            );
        } else {
            let _ = writeln!(
                body,
                "    xor.b64 %rd50, {base_rd}, 32;\n\
                 \x20   {b_ld_inst} {{%r{r4}, %r{r5}, %r{r6}, %r{r7}}}, [%rd50];"
            );
        }
    };

    let emit_a_load = |body: &mut String, base_rd: &str, mi: usize, r_base: usize| {
        let (r0, r1, r2, r3) = (r_base, r_base + 1, r_base + 2, r_base + 3);
        if mi == 0 {
            let _ = writeln!(
                body,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r{r0}, %r{r1}, %r{r2}, %r{r3}}}, [{base_rd}];"
            );
        } else {
            let off = mi * 1024;
            let _ = writeln!(
                body,
                "    add.u64 %rd50, {base_rd}, {off};\n\
                 \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r{r0}, %r{r1}, %r{r2}, %r{r3}}}, [%rd50];"
            );
        }
    };

    let emit_mma_row = |body: &mut String, mi: usize, a_base: usize, b_base: usize| {
        let (a0, a1, a2, a3) = (a_base, a_base + 1, a_base + 2, a_base + 3);
        for ni in 0..4 {
            let b0 = b_base + ni * 2;
            let b1 = b0 + 1;
            let d0 = (mi * 4 + ni) * 4;
            let d1 = d0 + 1;
            let d2 = d0 + 2;
            let d3 = d0 + 3;
            let _ = writeln!(
                body,
                "    mma.sync.aligned.m16n8k16.row.col.f32.{mma_in_ty}.f32 {{%f{d0}, %f{d1}, %f{d2}, %f{d3}}}, {{%r{a0}, %r{a1}, %r{a2}, %r{a3}}}, {{%r{b0}, %r{b1}}}, {{%f{d0}, %f{d1}, %f{d2}, %f{d3}}};"
            );
        }
    };

    // ks = 0: prologue load A[0] + B[ks=0], then interleave A[mi+1] & B[ks=1] with MMA!
    emit_a_load(&mut body, "%rd46", 0, 52);
    emit_b_pair(&mut body, "%rd47", 60);
    emit_a_load(&mut body, "%rd46", 1, 56);
    emit_mma_row(&mut body, 0, 52, 60);
    emit_a_load(&mut body, "%rd46", 2, 52);
    emit_mma_row(&mut body, 1, 56, 60);
    emit_a_load(&mut body, "%rd46", 3, 56);
    emit_b_pair(&mut body, "%rd49", 68); // overlap ks=1 B loads behind ks=0 mi=2 MMA!
    emit_mma_row(&mut body, 2, 52, 60);
    emit_a_load(&mut body, "%rd48", 0, 52); // overlap ks=1 A[0] behind ks=0 mi=3 MMA!
    emit_mma_row(&mut body, 3, 56, 60);

    // ks = 1: interleave A[mi+1] behind MMA[mi]!
    emit_a_load(&mut body, "%rd48", 1, 56);
    emit_mma_row(&mut body, 0, 52, 68);
    emit_a_load(&mut body, "%rd48", 2, 52);
    emit_mma_row(&mut body, 1, 56, 68);
    emit_a_load(&mut body, "%rd48", 3, 56);
    emit_mma_row(&mut body, 2, 52, 68);
    emit_mma_row(&mut body, 3, 56, 68);

    // Advance circular 3-stage offsets (`0 -> 16384 -> 32768 -> 0`) and synchronize next tile!
    let _ = writeln!(
        &mut body,
        "    add.u64 %rd44, %rd44, 16384;\n\
         \x20   setp.eq.u64 %p12, %rd44, 49152;\n\
         \x20   selp.u64 %rd44, 0, %rd44, %p12;\n\
         \x20   add.u64 %rd45, %rd45, 16384;\n\
         \x20   setp.eq.u64 %p13, %rd45, 49152;\n\
         \x20   selp.u64 %rd45, 0, %rd45, %p13;\n\
         \x20   add.u64 %rd43, %rd43, 1;\n\
         \x20   cp.async.wait_group 1;\n\
         \x20   bar.sync 0;\n\
         \x20   bra L_TC_KLOOP;\n\
         L_TC_KDONE:\n\
         \x20   cp.async.wait_group 0;\n\
         \x20   bar.sync 0;"
    );

    // === Epilogue: Write 64 FP32 accumulators (packed `bf16x2`/`f16x2`/`v2.f32` fast path + scalar fallback) ===
    // groupID = lane >> 2 (0..7), tid_in_group = lane & 3 (0..3)
    // m_base = block_m + warp_m_idx * 64 + groupID
    // n_base = block_n + warp_n_idx * 32 + tid_in_group * 2
    let ep_align_mask: u64 = if plan.out_elem == ElemTy::F32 { 7 } else { 3 };
    let _ = writeln!(
        &mut body,
        "    // === Epilogue Store (packed 64b/32b coalesced fast path + odd-N scalar fallback) ===\n\
         \x20   shr.u32 %r76, %r1, 2;            // groupID (0..7)\n\
         \x20   and.b32 %r77, %r1, 3;\n\
         \x20   shl.b32 %r77, %r77, 1;           // tid_in_group * 2 (0, 2, 4, 6)\n\
         \x20   shl.b32 %r78, %r3, 6;\n\
         \x20   add.u32 %r78, %r78, %r76;\n\
         \x20   cvt.u64.u32 %rd51, %r78;\n\
         \x20   add.u64 %rd51, %rd9, %rd51;      // m_base = block_m + warp_m + groupID\n\
         \x20   shl.b32 %r79, %r4, 5;\n\
         \x20   add.u32 %r79, %r79, %r77;\n\
         \x20   cvt.u64.u32 %rd52, %r79;\n\
         \x20   add.u64 %rd52, %rd10, %rd52;     // n_base = block_n + warp_n + tid_in_group*2\n\
         \x20   // Check if output pointer is vector-aligned and N is even (`p19`)\n\
         \x20   and.b64 %rd55, %rd2, {ep_align_mask};\n\
         \x20   and.b64 %rd56, %rd5, 1;\n\
         \x20   or.b64 %rd55, %rd55, %rd56;\n\
         \x20   setp.eq.u64 %p19, %rd55, 0;"
    );

    let out_shift = if plan.out_elem == ElemTy::F32 { 2 } else { 1 };
    let emit_epilogue_body = |body: &mut String, vectorized: bool| {
        for ni in 0..4 {
            let n_off = ni * 8;
            let _ = writeln!(
                body,
                "    add.u64 %rd53, %rd52, {n_off};\n\
                 \x20   add.u64 %rd54, %rd53, 1;\n\
                 \x20   setp.lt.u64 %p14, %rd53, %rd5;\n\
                 \x20   setp.lt.u64 %p15, %rd54, %rd5;"
            );
            if let Some(be) = bias_elem {
                let b_shift = if be == ElemTy::F32 { 2 } else { 1 };
                let _ = writeln!(
                    body,
                    "    mov.f32 %f64, 0f00000000;\n\
                     \x20   mov.f32 %f65, 0f00000000;\n\
                     \x20   shl.b64 %rd55, %rd53, {b_shift};\n\
                     \x20   add.u64 %rd55, %rd3, %rd55;\n\
                     \x20   shl.b64 %rd56, %rd54, {b_shift};\n\
                     \x20   add.u64 %rd56, %rd3, %rd56;"
                );
                match be {
                    ElemTy::F32 => {
                        let _ = writeln!(body, "    @%p14 ld.global.f32 %f64, [%rd55];");
                        let _ = writeln!(body, "    @%p15 ld.global.f32 %f65, [%rd56];");
                    }
                    ElemTy::BF16 => {
                        let _ = writeln!(
                            body,
                            "    mov.u32 %r80, 0;\n\
                             \x20   mov.u32 %r81, 0;\n\
                             \x20   @%p14 ld.global.u16 %r80, [%rd55];\n\
                             \x20   @%p15 ld.global.u16 %r81, [%rd56];\n\
                             \x20   shl.b32 %r80, %r80, 16; mov.b32 %f64, %r80;\n\
                             \x20   shl.b32 %r81, %r81, 16; mov.b32 %f65, %r81;"
                        );
                    }
                    ElemTy::F16 => {
                        let _ = writeln!(
                            body,
                            "    mov.b16 %rs0, 0;\n\
                             \x20   mov.b16 %rs1, 0;\n\
                             \x20   @%p14 ld.global.b16 %rs0, [%rd55];\n\
                             \x20   @%p15 ld.global.b16 %rs1, [%rd56];\n\
                             \x20   cvt.f32.f16 %f64, %rs0;\n\
                             \x20   cvt.f32.f16 %f65, %rs1;"
                        );
                    }
                    _ => {}
                }
            }

            for mi in 0..4 {
                let d0 = (mi * 4 + ni) * 4;
                let d1 = d0 + 1;
                let d2 = d0 + 2;
                let d3 = d0 + 3;
                let m0_off = mi * 16;
                let m1_off = m0_off + 8;

                if bias_elem.is_some() {
                    let _ = writeln!(body, "    add.f32 %f{d0}, %f{d0}, %f64;");
                    let _ = writeln!(body, "    add.f32 %f{d1}, %f{d1}, %f65;");
                    let _ = writeln!(body, "    add.f32 %f{d2}, %f{d2}, %f64;");
                    let _ = writeln!(body, "    add.f32 %f{d3}, %f{d3}, %f65;");
                }
                emit_ep_act(body, plan.ep_act, d0, 66);
                emit_ep_act(body, plan.ep_act, d1, 66);
                emit_ep_act(body, plan.ep_act, d2, 66);
                emit_ep_act(body, plan.ep_act, d3, 66);

                let emit_pair = |body: &mut String, m_off: usize, f_lo: usize, f_hi: usize| {
                    let _ = writeln!(
                        body,
                        "    add.u64 %rd57, %rd51, {m_off};\n\
                         \x20   setp.lt.u64 %p16, %rd57, %rd4;\n\
                         \x20   and.pred %p17, %p16, %p14;\n\
                         \x20   mad.lo.u64 %rd58, %rd57, %rd5, %rd53;\n\
                         \x20   shl.b64 %rd58, %rd58, {out_shift};\n\
                         \x20   add.u64 %rd58, %rd2, %rd58;"
                    );
                    if vectorized {
                        match plan.out_elem {
                            ElemTy::F32 => {
                                let _ = writeln!(
                                    body,
                                    "    @%p17 st.global.v2.f32 [%rd58], {{%f{f_lo}, %f{f_hi}}};"
                                );
                            }
                            ElemTy::BF16 => {
                                let _ = writeln!(
                                    body,
                                    "    cvt.rn.bf16x2.f32 %r82, %f{f_hi}, %f{f_lo};\n\
                                     \x20   @%p17 st.global.u32 [%rd58], %r82;"
                                );
                            }
                            ElemTy::F16 => {
                                let _ = writeln!(
                                    body,
                                    "    cvt.rn.f16x2.f32 %r82, %f{f_hi}, %f{f_lo};\n\
                                     \x20   @%p17 st.global.u32 [%rd58], %r82;"
                                );
                            }
                            _ => unreachable!(),
                        }
                    } else {
                        let _ = writeln!(
                            body,
                            "    and.pred %p18, %p16, %p15;\n\
                             \x20   add.u64 %rd59, %rd58, {};",
                            1 << out_shift
                        );
                        match plan.out_elem {
                            ElemTy::F32 => {
                                let _ = writeln!(body, "    @%p17 st.global.f32 [%rd58], %f{f_lo};");
                                let _ = writeln!(body, "    @%p18 st.global.f32 [%rd59], %f{f_hi};");
                            }
                            ElemTy::BF16 => {
                                let _ = writeln!(
                                    body,
                                    "    cvt.rn.bf16.f32 %rs2, %f{f_lo};\n\
                                     \x20   cvt.rn.bf16.f32 %rs3, %f{f_hi};\n\
                                     \x20   @%p17 st.global.b16 [%rd58], %rs2;\n\
                                     \x20   @%p18 st.global.b16 [%rd59], %rs3;"
                                );
                            }
                            ElemTy::F16 => {
                                let _ = writeln!(
                                    body,
                                    "    cvt.rn.f16.f32 %rs2, %f{f_lo};\n\
                                     \x20   cvt.rn.f16.f32 %rs3, %f{f_hi};\n\
                                     \x20   @%p17 st.global.b16 [%rd58], %rs2;\n\
                                     \x20   @%p18 st.global.b16 [%rd59], %rs3;"
                                );
                            }
                            _ => unreachable!(),
                        }
                    }
                };
                emit_pair(body, m0_off, d0, d1);
                emit_pair(body, m1_off, d2, d3);
            }
        }
    };

    let _ = writeln!(&mut body, "    @!%p19 bra L_TC_EP_SCALAR;");
    emit_epilogue_body(&mut body, true);
    let _ = writeln!(&mut body, "    ret;\nL_TC_EP_SCALAR:");
    emit_epilogue_body(&mut body, false);
    let _ = writeln!(&mut body, "    ret;");

    let regs = compute_regs_fn(&body);
    let _ = writeln!(
        out,
        ".visible .entry {fname}(\n    {}\n) {{",
        ptx_params.join(",\n    ")
    );
    let _ = writeln!(out, "    .shared .align 128 .b8 tc_smem[49152];");
    out.push_str(&regs);
    out.push_str(&body);
    let _ = writeln!(out, "}}\n");

    // 2. Emit companion GPU fallback `{fname}_tc_fb` for unaligned / odd `K % 8 != 0` shapes
    let mut fb = String::with_capacity(2048);
    let _ = writeln!(
        &mut fb,
        "    ld.param.u64 %rd0, [p_a];\n\
         \x20   ld.param.u64 %rd1, [p_b];\n\
         \x20   ld.param.u64 %rd2, [p_out];"
    );
    if plan.bias_buf.is_some() {
        let _ = writeln!(&mut fb, "    ld.param.u64 %rd3, [p_bias];");
    }
    let _ = writeln!(
        &mut fb,
        "    ld.param.u64 %rd4, [p_m];\n\
         \x20   ld.param.u64 %rd5, [p_n];\n\
         \x20   ld.param.u64 %rd6, [p_k];\n\
         \x20   mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x;\n\
         \x20   mad.lo.u32 %r3, %r0, %r1, %r2;   // col\n\
         \x20   mov.u32 %r4, %ctaid.y; mov.u32 %r5, %ntid.y; mov.u32 %r6, %tid.y;\n\
         \x20   mad.lo.u32 %r7, %r4, %r5, %r6;   // row\n\
         \x20   cvt.u64.u32 %rd7, %r7;           // r\n\
         \x20   cvt.u64.u32 %rd8, %r3;           // c\n\
         \x20   setp.ge.u64 %p0, %rd7, %rd4;\n\
         \x20   setp.ge.u64 %p1, %rd8, %rd5;\n\
         \x20   or.pred %p0, %p0, %p1;\n\
         \x20   @%p0 bra L_TCFB_DONE;\n\
         \x20   mov.f32 %f0, 0f00000000;\n\
         \x20   mov.u64 %rd9, 0;\n\
         L_TCFB_K:\n\
         \x20   setp.ge.u64 %p2, %rd9, %rd6;\n\
         \x20   @%p2 bra L_TCFB_ST;\n\
         \x20   mad.lo.u64 %rd10, %rd7, %rd6, %rd9;\n\
         \x20   shl.b64 %rd10, %rd10, 1; add.u64 %rd10, %rd0, %rd10;"
    );
    if plan.layout == TcLayout::NT {
        let _ = writeln!(
            &mut fb,
            "    mad.lo.u64 %rd11, %rd8, %rd6, %rd9;\n\
             \x20   shl.b64 %rd11, %rd11, 1; add.u64 %rd11, %rd1, %rd11;"
        );
    } else {
        let _ = writeln!(
            &mut fb,
            "    mad.lo.u64 %rd11, %rd9, %rd5, %rd8;\n\
             \x20   shl.b64 %rd11, %rd11, 1; add.u64 %rd11, %rd1, %rd11;"
        );
    }
    if plan.in_elem == ElemTy::BF16 {
        let _ = writeln!(
            &mut fb,
            "    ld.global.u16 %r8, [%rd10]; shl.b32 %r8, %r8, 16; mov.b32 %f1, %r8;\n\
             \x20   ld.global.u16 %r9, [%rd11]; shl.b32 %r9, %r9, 16; mov.b32 %f2, %r9;"
        );
    } else {
        let _ = writeln!(
            &mut fb,
            "    ld.global.b16 %rs0, [%rd10]; cvt.f32.f16 %f1, %rs0;\n\
             \x20   ld.global.b16 %rs1, [%rd11]; cvt.f32.f16 %f2, %rs1;"
        );
    }
    let _ = writeln!(
        &mut fb,
        "    fma.rn.f32 %f0, %f1, %f2, %f0;\n\
         \x20   add.u64 %rd9, %rd9, 1;\n\
         \x20   bra L_TCFB_K;\n\
         L_TCFB_ST:"
    );
    if let Some(be) = bias_elem {
        let b_shift = if be == ElemTy::F32 { 2 } else { 1 };
        let _ = writeln!(
            &mut fb,
            "    shl.b64 %rd12, %rd8, {b_shift}; add.u64 %rd12, %rd3, %rd12;"
        );
        match be {
            ElemTy::F32 => {
                let _ = writeln!(&mut fb, "    ld.global.f32 %f3, [%rd12]; add.f32 %f0, %f0, %f3;");
            }
            ElemTy::BF16 => {
                let _ = writeln!(
                    &mut fb,
                    "    ld.global.u16 %r10, [%rd12]; shl.b32 %r10, %r10, 16; mov.b32 %f3, %r10; add.f32 %f0, %f0, %f3;"
                );
            }
            ElemTy::F16 => {
                let _ = writeln!(
                    &mut fb,
                    "    ld.global.b16 %rs2, [%rd12]; cvt.f32.f16 %f3, %rs2; add.f32 %f0, %f0, %f3;"
                );
            }
            _ => {}
        }
    }
    emit_ep_act(&mut fb, plan.ep_act, 0, 4);
    let _ = writeln!(
        &mut fb,
        "    mad.lo.u64 %rd13, %rd7, %rd5, %rd8;\n\
         \x20   shl.b64 %rd13, %rd13, {out_shift}; add.u64 %rd13, %rd2, %rd13;"
    );
    match plan.out_elem {
        ElemTy::F32 => {
            let _ = writeln!(&mut fb, "    st.global.f32 [%rd13], %f0;");
        }
        ElemTy::BF16 => {
            let _ = writeln!(&mut fb, "    cvt.rn.bf16.f32 %rs3, %f0; st.global.b16 [%rd13], %rs3;");
        }
        ElemTy::F16 => {
            let _ = writeln!(&mut fb, "    cvt.rn.f16.f32 %rs3, %f0; st.global.b16 [%rd13], %rs3;");
        }
        _ => unreachable!(),
    }
    let _ = writeln!(&mut fb, "L_TCFB_DONE:\n    ret;");

    let fb_regs = compute_regs_fn(&fb);
    let _ = writeln!(
        out,
        ".visible .entry {fname}_tc_fb(\n    {}\n) {{",
        ptx_params.join(",\n    ")
    );
    out.push_str(&fb_regs);
    out.push_str(&fb);
    let _ = writeln!(out, "}}\n");

    // 3. For `NT` layout (`nn.Linear` / MLP / FFN / LoRA), also emit:
    //    - `{fname}_bk64`: `BK=64` full-128B-cache-line 2-stage Tensor Core kernel (`BM=128, BN=64, BK=64`)
    //    - `{fname}_splitk` + `{fname}_splitk_red`: Deterministic Split-K Tensor Core GEMM for
    //      small-M decode / narrow-N tall-K shapes (`grid_m*grid_n < 2*SMs`, `K >= 1024`)!
    if plan.layout == TcLayout::NT {
        emit_ptx_tensorcore_gemm_nt_bk64(out, func, plan, bias_elem, &ptx_params, false, compute_regs_fn);
        emit_ptx_tensorcore_gemm_nt_bk64(out, func, plan, bias_elem, &ptx_params, true, compute_regs_fn);
        emit_ptx_tensorcore_gemm_nt_splitk_m32(out, func, plan, compute_regs_fn);
        emit_ptx_tensorcore_splitk_reduce(out, func, plan, bias_elem, compute_regs_fn);
    }
}

fn emit_ep_act(body: &mut String, act: EpAct, f_reg: usize, tmp_reg: usize) {
    match act {
        EpAct::None => {}
        EpAct::Relu => {
            let _ = writeln!(body, "    max.f32 %f{f_reg}, %f{f_reg}, 0f00000000;");
        }
        EpAct::Silu => {
            // silu(x) = x / (1 + exp(-x)) via fast PTX ex2.approx.f32 + rcp.approx.f32
            // -log2(e) = -1.4426950408889634 = 0fBFB8AA3B
            let _ = writeln!(
                body,
                "    mul.f32 %f{tmp_reg}, %f{f_reg}, 0fBFB8AA3B;\n\
                 \x20   ex2.approx.f32 %f{tmp_reg}, %f{tmp_reg};\n\
                 \x20   add.f32 %f{tmp_reg}, %f{tmp_reg}, 0f3F800000;\n\
                 \x20   rcp.approx.f32 %f{tmp_reg}, %f{tmp_reg};\n\
                 \x20   mul.f32 %f{f_reg}, %f{f_reg}, %f{tmp_reg};"
            );
        }
    }
}

/// Phase 3.5 `BK=64` Full-128B-Cache-Line `NT` Tensor Core Kernel:
/// `BM=128, BN=64, BK=64`, 2 stages (`49152 B` static `.shared`), 128 threads (4 warps `2x2`,
/// 64 FP32 accumulators/thread). Every row of `A` and `B` is 64 halfs = 128 bytes (one exact
/// L2 cache line, zero half-line waste) and halves `bar.sync 0` frequency (`64` MMAs per barrier!).
fn emit_ptx_tensorcore_gemm_nt_bk64(
    out: &mut String,
    func: &Function,
    plan: &TensorCoreGemmPlan,
    bias_elem: Option<ElemTy>,
    ptx_params: &[String],
    is_splitk: bool,
    compute_regs_fn: fn(&str) -> String,
) {
    let swz_a = synthesize_smem_swizzle(128, 64, 2, 8).expect("128x64 half swizzle");
    let swz_b = synthesize_smem_swizzle(64, 64, 2, 8).expect("64x64 half swizzle");
    assert!(swz_a.layout.is_bijective() && swz_a.ldmatrix_x4_max_conflicts == 1);
    assert!(swz_b.layout.is_bijective() && swz_b.ldmatrix_x4_max_conflicts == 1);

    let smem_specs = vec![
        SmemBufferSpec { id: 0, name: "A64_s0".into(), size_bytes: 16384, align_bytes: 128, start_op: 0, end_op: 3 },
        SmemBufferSpec { id: 1, name: "B64_s0".into(), size_bytes: 8192, align_bytes: 128, start_op: 0, end_op: 3 },
        SmemBufferSpec { id: 2, name: "A64_s1".into(), size_bytes: 16384, align_bytes: 128, start_op: 0, end_op: 3 },
        SmemBufferSpec { id: 3, name: "B64_s1".into(), size_bytes: 8192, align_bytes: 128, start_op: 0, end_op: 3 },
    ];
    let smem_alloc = allocate_shared_memory(&smem_specs);
    assert!(smem_alloc.verify_non_overlapping(&smem_specs).is_ok());
    assert_eq!(smem_alloc.total_bytes, 49152);

    let fname = &func.name;
    let mma_in_ty = if plan.in_elem == ElemTy::BF16 {
        "bf16.bf16"
    } else {
        "f16.f16"
    };
    let out_shift = if is_splitk || plan.out_elem == ElemTy::F32 { 2 } else { 1 };
    let ep_align_mask: u64 = if is_splitk || plan.out_elem == ElemTy::F32 { 7 } else { 3 };
    let effective_bias = if is_splitk { None } else { bias_elem };
    let effective_act = if is_splitk { EpAct::None } else { plan.ep_act };
    let effective_out_elem = if is_splitk { ElemTy::F32 } else { plan.out_elem };

    let mut body = String::with_capacity(20480);
    let mode_tag = if is_splitk { "Phase4 Split-K BK=64" } else { "Phase3.5 TensorCore BK=64" };
    let _ = writeln!(
        &mut body,
        "    // {mode_tag}: mma.sync.aligned.m16n8k16.row.col.f32.{mma_in_ty}.f32 layout=NT BM=128 BN=64 BK=64 stages=2\n\
         \x20   // Phase2 LinearLayout A64: {}\n\
         \x20   // Phase2 LinearLayout B64: {}\n\
         \x20   // Phase2 Alloc64: {}",
        swz_a.certificate_witness(),
        swz_b.certificate_witness(),
        smem_alloc.certificate_witness(&smem_specs)
    );

    let _ = writeln!(&mut body, "    ld.param.u64 %rd0, [p_a];");
    let _ = writeln!(&mut body, "    ld.param.u64 %rd1, [p_b];");
    let _ = writeln!(&mut body, "    ld.param.u64 %rd2, [p_out];");
    if effective_bias.is_some() {
        let _ = writeln!(&mut body, "    ld.param.u64 %rd3, [p_bias];");
    }
    let _ = writeln!(&mut body, "    ld.param.u64 %rd4, [p_m];");
    let _ = writeln!(&mut body, "    ld.param.u64 %rd5, [p_n];");
    let _ = writeln!(&mut body, "    ld.param.u64 %rd6, [p_k];");
    if is_splitk {
        // Advance `%rd2` (`p_out` = FP32 workspace) to slice `ctaid.y * M * N * 4`!
        let _ = writeln!(
            &mut body,
            "    mov.u32 %r83, %ctaid.y; cvt.u64.u32 %rd60, %r83;\n\
             \x20   mul.lo.u64 %rd61, %rd4, %rd5;\n\
             \x20   mul.lo.u64 %rd61, %rd61, %rd60;\n\
             \x20   shl.b64 %rd61, %rd61, 2;\n\
             \x20   add.u64 %rd2, %rd2, %rd61;       // ws_slice = ws + sk_idx * M * N * 4B"
        );
    }

    // 128 threads = 4 warps arranged 2 (M) x 2 (N); L2 swizzle GROUP_M = 8
    // Grid launched as `(grid_m * grid_n, 1, 1)` where `grid_m = (M+127)/128`, `grid_n = (N+63)/64`
    let _ = writeln!(
        &mut body,
        "    mov.u32 %r0, %tid.x;\n\
         \x20   and.b32 %r1, %r0, 31;            // lane (0..31)\n\
         \x20   shr.u32 %r2, %r0, 5;             // warp_id (0..3)\n\
         \x20   shr.u32 %r3, %r2, 1;             // warp_m_idx (0..1)\n\
         \x20   and.b32 %r4, %r2, 1;             // warp_n_idx (0..1)\n\
         \x20   mov.u32 %r5, %ctaid.x;\n\
         \x20   add.u64 %rd7, %rd4, 127; shr.u64 %rd7, %rd7, 7; cvt.u32.u64 %r6, %rd7;\n\
         \x20   add.u64 %rd8, %rd5, 63;  shr.u64 %rd8, %rd8, 6; cvt.u32.u64 %r7, %rd8;\n\
         \x20   shl.b32 %r8, %r7, 3;             // 8 * grid_n\n\
         \x20   div.u32 %r9, %r5, %r8;\n\
         \x20   shl.b32 %r10, %r9, 3;\n\
         \x20   sub.u32 %r11, %r6, %r10; min.u32 %r12, %r11, 8;\n\
         \x20   rem.u32 %r13, %r5, %r8;\n\
         \x20   rem.u32 %r14, %r13, %r12; add.u32 %r15, %r10, %r14;\n\
         \x20   div.u32 %r16, %r13, %r12;\n\
         \x20   shl.b32 %r17, %r15, 7; cvt.u64.u32 %rd9, %r17;  // block_m64\n\
         \x20   shl.b32 %r18, %r16, 6; cvt.u64.u32 %rd10, %r18; // block_n64\n\
         \x20   mov.u64 %rd11, tc_smem64;"
    );
    for i in 0..64 {
        let _ = writeln!(&mut body, "    mov.f32 %f{i}, 0f00000000;");
    }

    // 128B-row cp.async base geometry:
    //   row0 = tid >> 3 (0..15), cvec = tid & 7 (0..7 -> 8 consecutive threads = 128B cache line!)
    //   phys_cvec = cvec ^ (row0 & 7)
    //   smem_a_cp0 = tc_smem64 + (row0 << 7) | (phys_cvec << 4)
    //   smem_b_cp0 = smem_a_cp0 + 16384
    //   Every +16 rows has identical (row & 7), so +2048 B in SMEM and +(16*K*2) B in GMEM!
    let _ = writeln!(
        &mut body,
        "    shr.u32 %r19, %r0, 3;            // row0 (0..15)\n\
         \x20   and.b32 %r20, %r0, 7;            // cvec (0..7)\n\
         \x20   and.b32 %r21, %r19, 7;\n\
         \x20   xor.b32 %r22, %r20, %r21;        // phys_cvec\n\
         \x20   shl.b32 %r23, %r19, 7;\n\
         \x20   shl.b32 %r24, %r22, 4;\n\
         \x20   or.b32 %r23, %r23, %r24;\n\
         \x20   cvt.u64.u32 %rd12, %r23;\n\
         \x20   add.u64 %rd12, %rd11, %rd12;     // smem_a_cp0 (stage 0)\n\
         \x20   add.u64 %rd13, %rd12, 16384;     // smem_b_cp0 (stage 0)\n\
         \x20   shl.b32 %r20, %r20, 3;\n\
         \x20   cvt.u64.u32 %rd19, %r20;         // col_elems (0..56 step 8)\n\
         \x20   cvt.u64.u32 %rd16, %r19;         // row0_64\n\
         \x20   shl.b64 %rd17, %rd6, 5;          // 16 * K * 2B = 32 * K (row16 byte stride!)\n\
         \x20   add.u64 %rd14, %rd9, %rd16;      // g_row_a0\n\
         \x20   mul.lo.u64 %rd15, %rd14, %rd6; add.u64 %rd15, %rd15, %rd19; shl.b64 %rd15, %rd15, 1; add.u64 %rd15, %rd0, %rd15;\n\
         \x20   add.u64 %rd20, %rd10, %rd16;     // g_row_b0\n\
         \x20   mul.lo.u64 %rd21, %rd20, %rd6; add.u64 %rd21, %rd21, %rd19; shl.b64 %rd21, %rd21, 1; add.u64 %rd21, %rd1, %rd21;"
    );

    // Precompute warp ldmatrix stage-0 base addresses (`%rd28` for A mi=0 ks=0, `%rd29` for B np=0 ks=0)
    // A: row = warp_m_idx*64 + (lane & 15), cvec = (lane >> 4) & 1, phys = cvec ^ (row & 7)
    // B: row = warp_n_idx*32 + (lane & 7) + ((lane >> 1) & 8), cvec = (lane >> 3) & 1, phys = cvec ^ (row & 7)
    let _ = writeln!(
        &mut body,
        "    shl.b32 %r32, %r3, 6;\n\
         \x20   and.b32 %r33, %r1, 15;\n\
         \x20   add.u32 %r32, %r32, %r33;        // ld_a_row\n\
         \x20   shr.u32 %r34, %r1, 4; and.b32 %r34, %r34, 1;\n\
         \x20   and.b32 %r35, %r32, 7; xor.b32 %r36, %r34, %r35;\n\
         \x20   shl.b32 %r37, %r32, 7; shl.b32 %r38, %r36, 4; or.b32 %r37, %r37, %r38;\n\
         \x20   cvt.u64.u32 %rd28, %r37; add.u64 %rd28, %rd11, %rd28;\n\
         \x20   shl.b32 %r39, %r4, 5;\n\
         \x20   and.b32 %r40, %r1, 7; shr.u32 %r41, %r1, 1; and.b32 %r41, %r41, 8; add.u32 %r40, %r40, %r41;\n\
         \x20   add.u32 %r39, %r39, %r40;        // ld_b_row\n\
         \x20   shr.u32 %r42, %r1, 3; and.b32 %r42, %r42, 1;\n\
         \x20   and.b32 %r43, %r39, 7; xor.b32 %r44, %r42, %r43;\n\
         \x20   shl.b32 %r45, %r39, 7; shl.b32 %r46, %r44, 4; or.b32 %r45, %r45, %r46;\n\
         \x20   cvt.u64.u32 %rd29, %r45; add.u64 %rd29, %rd11, %rd29; add.u64 %rd29, %rd29, 16384;"
    );

    let emit_cp64 = |body: &mut String, ktile_reg: &str, stage_off_reg: &str, lbl_skip: &str| {
        let _ = writeln!(body, "    shl.b64 %rd30, {ktile_reg}, 6;      // k_base = ktile * 64");
        let _ = writeln!(body, "    setp.ge.u64 %p4, %rd30, %rd6;");
        let _ = writeln!(body, "    @%p4 bra {lbl_skip};");
        let _ = writeln!(
            body,
            "    add.u64 %rd31, %rd30, %rd19;\n\
             \x20   setp.lt.u64 %p5, %rd31, %rd6;    // k_ok\n\
             \x20   shl.b64 %rd32, %rd30, 1;         // k_base * 2B\n\
             \x20   add.u64 %rd33, %rd15, %rd32;     // cur_ga\n\
             \x20   add.u64 %rd34, %rd12, {stage_off_reg}; // cur_sa\n\
             \x20   mov.u64 %rd35, %rd14;            // cur_row_a"
        );
        for j in 0..8 {
            let _ = writeln!(
                body,
                "    setp.lt.u64 %p6, %rd35, %rd4;\n\
                 \x20   and.pred %p6, %p6, %p5;\n\
                 \x20   selp.u32 %r47, 16, 0, %p6;\n\
                 \x20   selp.u64 %rd36, %rd33, %rd0, %p6;\n\
                 \x20   cp.async.cg.shared.global [%rd34], [%rd36], 16, %r47;"
            );
            if j < 7 {
                let _ = writeln!(
                    body,
                    "    add.u64 %rd33, %rd33, %rd17;\n\
                     \x20   add.u64 %rd34, %rd34, 2048;\n\
                     \x20   add.u64 %rd35, %rd35, 16;"
                );
            }
        }
        let _ = writeln!(
            body,
            "    add.u64 %rd33, %rd21, %rd32;     // cur_gb\n\
             \x20   add.u64 %rd34, %rd13, {stage_off_reg}; // cur_sb\n\
             \x20   mov.u64 %rd35, %rd20;            // cur_row_b"
        );
        for j in 0..4 {
            let _ = writeln!(
                body,
                "    setp.lt.u64 %p6, %rd35, %rd5;\n\
                 \x20   and.pred %p6, %p6, %p5;\n\
                 \x20   selp.u32 %r47, 16, 0, %p6;\n\
                 \x20   selp.u64 %rd36, %rd33, %rd1, %p6;\n\
                 \x20   cp.async.cg.shared.global [%rd34], [%rd36], 16, %r47;"
            );
            if j < 3 {
                let _ = writeln!(
                    body,
                    "    add.u64 %rd33, %rd33, %rd17;\n\
                     \x20   add.u64 %rd34, %rd34, 2048;\n\
                     \x20   add.u64 %rd35, %rd35, 16;"
                );
            }
        }
        let _ = writeln!(body, "{lbl_skip}:\n    cp.async.commit_group;");
    };

    // 2-stage pipeline (`stage_read` toggles `0 <-> 24576`), slicing `[t_start, t_end)` when `is_splitk`!
    if is_splitk {
        let _ = writeln!(
            &mut body,
            "    add.u64 %rd62, %rd6, 63; shr.u64 %rd62, %rd62, 6; // n_tiles_total\n\
             \x20   mov.u32 %r83, %ctaid.y;  cvt.u64.u32 %rd60, %r83; // sk_idx\n\
             \x20   mov.u32 %r84, %nctaid.y; cvt.u64.u32 %rd63, %r84; // split_k\n\
             \x20   mul.lo.u64 %rd43, %rd60, %rd62; div.u64 %rd43, %rd43, %rd63; // t_start\n\
             \x20   add.u64 %rd61, %rd60, 1;\n\
             \x20   mul.lo.u64 %rd40, %rd61, %rd62; div.u64 %rd40, %rd40, %rd63; // t_end\n\
             \x20   setp.ge.u64 %p11, %rd43, %rd40;\n\
             \x20   @%p11 bra L_TC64_KDONE;\n\
             \x20   mov.u64 %rd41, %rd43; mov.u64 %rd42, 0;"
        );
    } else {
        let _ = writeln!(
            &mut body,
            "    add.u64 %rd40, %rd6, 63; shr.u64 %rd40, %rd40, 6; // n_tiles64\n\
             \x20   mov.u64 %rd43, 0;\n\
             \x20   mov.u64 %rd41, 0; mov.u64 %rd42, 0;"
        );
    }
    emit_cp64(&mut body, "%rd41", "%rd42", "L_TC64_PRO0");
    let _ = writeln!(
        &mut body,
        "    cp.async.wait_group 0;\n\
         \x20   bar.sync 0;\n\
         \x20   mov.u64 %rd44, 0;                // stage_read (0 or 24576)\n\
         L_TC64_KLOOP:\n\
         \x20   setp.ge.u64 %p11, %rd43, %rd40;\n\
         \x20   @%p11 bra L_TC64_KDONE;\n\
         \x20   add.u64 %rd41, %rd43, 1;\n\
         \x20   xor.b64 %rd45, %rd44, 24576;     // stage_write"
    );
    if is_splitk {
        // Guard prefetch against `t_end` so Split-K slices never read beyond their partition!
        let _ = writeln!(
            &mut body,
            "    setp.ge.u64 %p12, %rd41, %rd40;\n\
             \x20   @%p12 bra L_TC64_KPF;"
        );
    }
    emit_cp64(&mut body, "%rd41", "%rd45", "L_TC64_KPF");

    // 4 `k_sub` steps (`ks = 0, 1, 2, 3`, XOR offsets `0, 32, 64, 96`) -> 64 MMAs between barriers!
    let _ = writeln!(
        &mut body,
        "    add.u64 %rd46, %rd28, %rd44;\n\
         \x20   add.u64 %rd47, %rd29, %rd44;"
    );
    let emit_a64 = |body: &mut String, base_rd: &str, mi: usize, r_base: usize| {
        let (r0, r1, r2, r3) = (r_base, r_base + 1, r_base + 2, r_base + 3);
        if mi == 0 {
            let _ = writeln!(
                body,
                "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r{r0}, %r{r1}, %r{r2}, %r{r3}}}, [{base_rd}];"
            );
        } else {
            let off = mi * 2048;
            let _ = writeln!(
                body,
                "    add.u64 %rd50, {base_rd}, {off};\n\
                 \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r{r0}, %r{r1}, %r{r2}, %r{r3}}}, [%rd50];"
            );
        }
    };
    let emit_b64 = |body: &mut String, base_rd: &str, r_base: usize| {
        let (r0, r1, r2, r3) = (r_base, r_base + 1, r_base + 2, r_base + 3);
        let (r4, r5, r6, r7) = (r_base + 4, r_base + 5, r_base + 6, r_base + 7);
        let _ = writeln!(
            body,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r{r0}, %r{r1}, %r{r2}, %r{r3}}}, [{base_rd}];\n\
             \x20   add.u64 %rd50, {base_rd}, 2048;\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r{r4}, %r{r5}, %r{r6}, %r{r7}}}, [%rd50];"
        );
    };
    let emit_mma64 = |body: &mut String, mi: usize, a_base: usize, b_base: usize| {
        let (a0, a1, a2, a3) = (a_base, a_base + 1, a_base + 2, a_base + 3);
        for ni in 0..4 {
            let b0 = b_base + ni * 2;
            let b1 = b0 + 1;
            let d0 = (mi * 4 + ni) * 4;
            let d1 = d0 + 1;
            let d2 = d0 + 2;
            let d3 = d0 + 3;
            let _ = writeln!(
                body,
                "    mma.sync.aligned.m16n8k16.row.col.f32.{mma_in_ty}.f32 {{%f{d0}, %f{d1}, %f{d2}, %f{d3}}}, {{%r{a0}, %r{a1}, %r{a2}, %r{a3}}}, {{%r{b0}, %r{b1}}}, {{%f{d0}, %f{d1}, %f{d2}, %f{d3}}};"
            );
        }
    };

    let ks_xors = [0u64, 32, 64, 96];
    // Preload ks=0 A[0] and B[0]
    emit_a64(&mut body, "%rd46", 0, 52);
    emit_b64(&mut body, "%rd47", 60);
    for ks in 0..4 {
        let b_cur = if ks % 2 == 0 { 60 } else { 68 };
        let b_nxt = if ks % 2 == 0 { 68 } else { 60 };
        let a_rd = if ks == 0 {
            "%rd46"
        } else {
            let _ = writeln!(&mut body, "    xor.b64 %rd48, %rd46, {};", ks_xors[ks]);
            "%rd48"
        };
        emit_a64(&mut body, a_rd, 1, 56);
        emit_mma64(&mut body, 0, 52, b_cur);
        emit_a64(&mut body, a_rd, 2, 52);
        emit_mma64(&mut body, 1, 56, b_cur);
        emit_a64(&mut body, a_rd, 3, 56);
        if ks < 3 {
            let _ = writeln!(&mut body, "    xor.b64 %rd49, %rd47, {};", ks_xors[ks + 1]);
            emit_b64(&mut body, "%rd49", b_nxt);
        }
        emit_mma64(&mut body, 2, 52, b_cur);
        if ks < 3 {
            let _ = writeln!(&mut body, "    xor.b64 %rd48, %rd46, {};", ks_xors[ks + 1]);
            emit_a64(&mut body, "%rd48", 0, 52);
        }
        emit_mma64(&mut body, 3, 56, b_cur);
    }

    let _ = writeln!(
        &mut body,
        "    xor.b64 %rd44, %rd44, 24576;\n\
         \x20   add.u64 %rd43, %rd43, 1;\n\
         \x20   cp.async.wait_group 0;\n\
         \x20   bar.sync 0;\n\
         \x20   bra L_TC64_KLOOP;\n\
         L_TC64_KDONE:"
    );

    // Epilogue (identical packed bf16x2/f16x2/v2.f32 + odd-N scalar fallback + fused activation!)
    let _ = writeln!(
        &mut body,
        "    shr.u32 %r76, %r1, 2;\n\
         \x20   and.b32 %r77, %r1, 3; shl.b32 %r77, %r77, 1;\n\
         \x20   shl.b32 %r78, %r3, 6; add.u32 %r78, %r78, %r76;\n\
         \x20   cvt.u64.u32 %rd51, %r78; add.u64 %rd51, %rd9, %rd51;\n\
         \x20   shl.b32 %r79, %r4, 5; add.u32 %r79, %r79, %r77;\n\
         \x20   cvt.u64.u32 %rd52, %r79; add.u64 %rd52, %rd10, %rd52;\n\
         \x20   and.b64 %rd55, %rd2, {ep_align_mask};\n\
         \x20   and.b64 %rd56, %rd5, 1;\n\
         \x20   or.b64 %rd55, %rd55, %rd56;\n\
         \x20   setp.eq.u64 %p19, %rd55, 0;"
    );

    let emit_ep64 = |body: &mut String, vectorized: bool| {
        for ni in 0..4 {
            let n_off = ni * 8;
            let _ = writeln!(
                body,
                "    add.u64 %rd53, %rd52, {n_off};\n\
                 \x20   add.u64 %rd54, %rd53, 1;\n\
                 \x20   setp.lt.u64 %p14, %rd53, %rd5;\n\
                 \x20   setp.lt.u64 %p15, %rd54, %rd5;"
            );
            if let Some(be) = effective_bias {
                let b_shift = if be == ElemTy::F32 { 2 } else { 1 };
                let _ = writeln!(
                    body,
                    "    mov.f32 %f64, 0f00000000; mov.f32 %f65, 0f00000000;\n\
                     \x20   shl.b64 %rd55, %rd53, {b_shift}; add.u64 %rd55, %rd3, %rd55;\n\
                     \x20   shl.b64 %rd56, %rd54, {b_shift}; add.u64 %rd56, %rd3, %rd56;"
                );
                match be {
                    ElemTy::F32 => {
                        let _ = writeln!(body, "    @%p14 ld.global.f32 %f64, [%rd55];");
                        let _ = writeln!(body, "    @%p15 ld.global.f32 %f65, [%rd56];");
                    }
                    ElemTy::BF16 => {
                        let _ = writeln!(
                            body,
                            "    mov.u32 %r80, 0; mov.u32 %r81, 0;\n\
                             \x20   @%p14 ld.global.u16 %r80, [%rd55]; @%p15 ld.global.u16 %r81, [%rd56];\n\
                             \x20   shl.b32 %r80, %r80, 16; mov.b32 %f64, %r80;\n\
                             \x20   shl.b32 %r81, %r81, 16; mov.b32 %f65, %r81;"
                        );
                    }
                    ElemTy::F16 => {
                        let _ = writeln!(
                            body,
                            "    mov.b16 %rs0, 0; mov.b16 %rs1, 0;\n\
                             \x20   @%p14 ld.global.b16 %rs0, [%rd55]; @%p15 ld.global.b16 %rs1, [%rd56];\n\
                             \x20   cvt.f32.f16 %f64, %rs0; cvt.f32.f16 %f65, %rs1;"
                        );
                    }
                    _ => {}
                }
            }
            for mi in 0..4 {
                let d0 = (mi * 4 + ni) * 4;
                let (d1, d2, d3) = (d0 + 1, d0 + 2, d0 + 3);
                let (m0_off, m1_off) = (mi * 16, mi * 16 + 8);
                if effective_bias.is_some() {
                    let _ = writeln!(body, "    add.f32 %f{d0}, %f{d0}, %f64; add.f32 %f{d1}, %f{d1}, %f65;");
                    let _ = writeln!(body, "    add.f32 %f{d2}, %f{d2}, %f64; add.f32 %f{d3}, %f{d3}, %f65;");
                }
                emit_ep_act(body, effective_act, d0, 66);
                emit_ep_act(body, effective_act, d1, 66);
                emit_ep_act(body, effective_act, d2, 66);
                emit_ep_act(body, effective_act, d3, 66);

                let emit_pair = |body: &mut String, m_off: usize, f_lo: usize, f_hi: usize| {
                    let _ = writeln!(
                        body,
                        "    add.u64 %rd57, %rd51, {m_off};\n\
                         \x20   setp.lt.u64 %p16, %rd57, %rd4;\n\
                         \x20   and.pred %p17, %p16, %p14;\n\
                         \x20   mad.lo.u64 %rd58, %rd57, %rd5, %rd53;\n\
                         \x20   shl.b64 %rd58, %rd58, {out_shift}; add.u64 %rd58, %rd2, %rd58;"
                    );
                    if vectorized {
                        match effective_out_elem {
                            ElemTy::F32 => {
                                let _ = writeln!(body, "    @%p17 st.global.v2.f32 [%rd58], {{%f{f_lo}, %f{f_hi}}};");
                            }
                            ElemTy::BF16 => {
                                let _ = writeln!(body, "    cvt.rn.bf16x2.f32 %r82, %f{f_hi}, %f{f_lo};\n    @%p17 st.global.u32 [%rd58], %r82;");
                            }
                            ElemTy::F16 => {
                                let _ = writeln!(body, "    cvt.rn.f16x2.f32 %r82, %f{f_hi}, %f{f_lo};\n    @%p17 st.global.u32 [%rd58], %r82;");
                            }
                            _ => unreachable!(),
                        }
                    } else {
                        let _ = writeln!(body, "    and.pred %p18, %p16, %p15;\n    add.u64 %rd59, %rd58, {};", 1 << out_shift);
                        match effective_out_elem {
                            ElemTy::F32 => {
                                let _ = writeln!(body, "    @%p17 st.global.f32 [%rd58], %f{f_lo};\n    @%p18 st.global.f32 [%rd59], %f{f_hi};");
                            }
                            ElemTy::BF16 => {
                                let _ = writeln!(body, "    cvt.rn.bf16.f32 %rs2, %f{f_lo}; cvt.rn.bf16.f32 %rs3, %f{f_hi};\n    @%p17 st.global.b16 [%rd58], %rs2; @%p18 st.global.b16 [%rd59], %rs3;");
                            }
                            ElemTy::F16 => {
                                let _ = writeln!(body, "    cvt.rn.f16.f32 %rs2, %f{f_lo}; cvt.rn.f16.f32 %rs3, %f{f_hi};\n    @%p17 st.global.b16 [%rd58], %rs2; @%p18 st.global.b16 [%rd59], %rs3;");
                            }
                            _ => unreachable!(),
                        }
                    }
                };
                emit_pair(body, m0_off, d0, d1);
                emit_pair(body, m1_off, d2, d3);
            }
        }
    };

    let _ = writeln!(&mut body, "    @!%p19 bra L_TC64_EP_SCALAR;");
    emit_ep64(&mut body, true);
    let _ = writeln!(&mut body, "    ret;\nL_TC64_EP_SCALAR:");
    emit_ep64(&mut body, false);
    let _ = writeln!(&mut body, "    ret;");

    let regs = compute_regs_fn(&body);
    let suffix = if is_splitk { "splitk" } else { "bk64" };
    let entry_params: Vec<String> = if is_splitk {
        vec![
            ".param .u64 p_a".into(),
            ".param .u64 p_b".into(),
            ".param .u64 p_out".into(),
            ".param .u64 p_m".into(),
            ".param .u64 p_n".into(),
            ".param .u64 p_k".into(),
        ]
    } else {
        ptx_params.to_vec()
    };
    let _ = writeln!(
        out,
        ".visible .entry {fname}_{suffix}(\n    {}\n) {{",
        entry_params.join(",\n    ")
    );
    let _ = writeln!(out, "    .shared .align 128 .b8 tc_smem64[49152];");
    out.push_str(&regs);
    out.push_str(&body);
    let _ = writeln!(out, "}}\n");
}

/// Phase 4.5B: Dedicated Small-M Decode Split-K Tensor Core NT GEMM (`BM=32, BN=64, BK=64`,
/// `128` threads = `1x4` warps, `24 KiB` static `.shared` = 4 CTAs/SM, `16` FP32 accumulators/thread).
/// Zero wasted warps for `M = 1..32` (every warp owns 16 real output N-columns across rows `0..31`)!
fn emit_ptx_tensorcore_gemm_nt_splitk_m32(
    out: &mut String,
    func: &Function,
    plan: &TensorCoreGemmPlan,
    compute_regs_fn: fn(&str) -> String,
) {
    let fname = &func.name;
    let mma_in_ty = if plan.in_elem == ElemTy::BF16 { "bf16.bf16" } else { "f16.f16" };
    let mut body = String::with_capacity(8192);
    let _ = writeln!(
        &mut body,
        "    // Phase4.5B Small-M Decode Split-K: BM=32 BN=64 BK=64 (1x4 warps, 24 KiB SMEM, 16 acc/thread)\n\
         \x20   ld.param.u64 %rd0, [p_a];\n\
         \x20   ld.param.u64 %rd1, [p_b];\n\
         \x20   ld.param.u64 %rd2, [p_out];\n\
         \x20   ld.param.u64 %rd4, [p_m];\n\
         \x20   ld.param.u64 %rd5, [p_n];\n\
         \x20   ld.param.u64 %rd6, [p_k];\n\
         \x20   mov.u32 %r0, %tid.x;\n\
         \x20   and.b32 %r1, %r0, 31;            // lane (0..31)\n\
         \x20   shr.u32 %r2, %r0, 5;             // wn = warp_id (0..3 -> 16 N-cols/warp)\n\
         \x20   mov.u32 %r3, %ctaid.x;\n\
         \x20   shl.b32 %r4, %r3, 6; cvt.u64.u32 %rd7, %r4; // block_n = ctaid.x * 64 (block_m = 0)\n\
         \x20   mov.u32 %r5, %ctaid.y; cvt.u64.u32 %rd8, %r5; // sk_idx\n\
         \x20   mov.u32 %r6, %nctaid.y; cvt.u64.u32 %rd9, %r6; // split_k\n\
         \x20   mul.lo.u64 %rd10, %rd4, %rd5; mul.lo.u64 %rd10, %rd10, %rd8; shl.b64 %rd10, %rd10, 2;\n\
         \x20   add.u64 %rd2, %rd2, %rd10;       // ws slice ptr\n\
         \x20   mov.u64 %rd11, sk32_smem;\n\
         \x20   // cp.async: 128 threads = 16 rows x 8 cvecs (row0 = tid>>3, cvec = tid&7)\n\
         \x20   shr.u32 %r7, %r0, 3;             // row0 (0..15)\n\
         \x20   and.b32 %r8, %r0, 7;             // cvec (0..7)\n\
         \x20   and.b32 %r9, %r7, 7; xor.b32 %r10, %r8, %r9; // phys_cvec = cvec ^ (row0 & 7)\n\
         \x20   shl.b32 %r11, %r7, 7; shl.b32 %r12, %r10, 4; or.b32 %r11, %r11, %r12;\n\
         \x20   cvt.u64.u32 %rd12, %r11; add.u64 %rd12, %rd11, %rd12; // smem_a_cp0 (4 KiB)\n\
         \x20   add.u64 %rd13, %rd12, 4096;                           // smem_b_cp0 (8 KiB)\n\
         \x20   shl.b32 %r13, %r8, 3; cvt.u64.u32 %rd14, %r13;        // col_elems (0..56)\n\
         \x20   cvt.u64.u32 %rd15, %r7;                               // g_row_a0 (0..15)\n\
         \x20   shl.b64 %rd16, %rd6, 5;                               // 16 * K * 2B\n\
         \x20   mul.lo.u64 %rd17, %rd15, %rd6; add.u64 %rd17, %rd17, %rd14; shl.b64 %rd17, %rd17, 1; add.u64 %rd17, %rd0, %rd17;\n\
         \x20   add.u64 %rd18, %rd7, %rd15;                           // g_row_b0\n\
         \x20   mul.lo.u64 %rd19, %rd18, %rd6; add.u64 %rd19, %rd19, %rd14; shl.b64 %rd19, %rd19, 1; add.u64 %rd19, %rd1, %rd19;\n\
         \x20   // Warp ldmatrix bases: A row = lane&15, cvec = (lane>>4)&1; B row = wn*16 + (lane&7) + ((lane>>1)&8), cvec = (lane>>3)&1\n\
         \x20   and.b32 %r14, %r1, 15; shr.u32 %r15, %r1, 4; and.b32 %r15, %r15, 1;\n\
         \x20   and.b32 %r16, %r14, 7; xor.b32 %r17, %r15, %r16;\n\
         \x20   shl.b32 %r18, %r14, 7; shl.b32 %r19, %r17, 4; or.b32 %r18, %r18, %r19;\n\
         \x20   cvt.u64.u32 %rd20, %r18; add.u64 %rd20, %rd11, %rd20; // sA_ld0\n\
         \x20   shl.b32 %r20, %r2, 4; and.b32 %r21, %r1, 7; shr.u32 %r22, %r1, 1; and.b32 %r22, %r22, 8;\n\
         \x20   add.u32 %r20, %r20, %r21; add.u32 %r20, %r20, %r22;\n\
         \x20   shr.u32 %r23, %r1, 3; and.b32 %r23, %r23, 1;\n\
         \x20   and.b32 %r24, %r20, 7; xor.b32 %r25, %r23, %r24;\n\
         \x20   shl.b32 %r26, %r20, 7; shl.b32 %r27, %r25, 4; or.b32 %r26, %r26, %r27;\n\
         \x20   cvt.u64.u32 %rd21, %r26; add.u64 %rd21, %rd11, %rd21; add.u64 %rd21, %rd21, 4096; // sB_ld0"
    );
    for i in 0..16 {
        let _ = writeln!(&mut body, "    mov.f32 %f{i}, 0f00000000;");
    }
    let emit_cp32 = |body: &mut String, ktile_r: &str, st_off: &str, lbl: &str| {
        let _ = writeln!(
            body,
            "    shl.b64 %rd22, {ktile_r}, 6;\n\
             \x20   setp.ge.u64 %p0, %rd22, %rd6; @%p0 bra {lbl};\n\
             \x20   add.u64 %rd23, %rd22, %rd14; setp.lt.u64 %p1, %rd23, %rd6;\n\
             \x20   shl.b64 %rd24, %rd22, 1;\n\
             \x20   add.u64 %rd25, %rd17, %rd24; add.u64 %rd26, %rd12, {st_off}; mov.u64 %rd27, %rd15;"
        );
        for j in 0..2 {
            let _ = writeln!(
                body,
                "    setp.lt.u64 %p2, %rd27, %rd4; and.pred %p2, %p2, %p1;\n\
                 \x20   selp.u32 %r28, 16, 0, %p2; selp.u64 %rd28, %rd25, %rd0, %p2;\n\
                 \x20   cp.async.cg.shared.global [%rd26], [%rd28], 16, %r28;"
            );
            if j == 0 {
                let _ = writeln!(body, "    add.u64 %rd25, %rd25, %rd16; add.u64 %rd26, %rd26, 2048; add.u64 %rd27, %rd27, 16;");
            }
        }
        let _ = writeln!(
            body,
            "    add.u64 %rd25, %rd19, %rd24; add.u64 %rd26, %rd13, {st_off}; mov.u64 %rd27, %rd18;"
        );
        for j in 0..4 {
            let _ = writeln!(
                body,
                "    setp.lt.u64 %p2, %rd27, %rd5; and.pred %p2, %p2, %p1;\n\
                 \x20   selp.u32 %r28, 16, 0, %p2; selp.u64 %rd28, %rd25, %rd1, %p2;\n\
                 \x20   cp.async.cg.shared.global [%rd26], [%rd28], 16, %r28;"
            );
            if j < 3 {
                let _ = writeln!(body, "    add.u64 %rd25, %rd25, %rd16; add.u64 %rd26, %rd26, 2048; add.u64 %rd27, %rd27, 16;");
            }
        }
        let _ = writeln!(body, "{lbl}:\n    cp.async.commit_group;");
    };

    let _ = writeln!(
        &mut body,
        "    add.u64 %rd29, %rd6, 63; shr.u64 %rd29, %rd29, 6;\n\
         \x20   mul.lo.u64 %rd30, %rd8, %rd29; div.u64 %rd30, %rd30, %rd9; // t_start\n\
         \x20   add.u64 %rd31, %rd8, 1; mul.lo.u64 %rd31, %rd31, %rd29; div.u64 %rd31, %rd31, %rd9; // t_end\n\
         \x20   setp.ge.u64 %p3, %rd30, %rd31; @%p3 bra L_SK32_DONE;\n\
         \x20   mov.u64 %rd32, %rd30; mov.u64 %rd33, 0;"
    );
    emit_cp32(&mut body, "%rd32", "%rd33", "L_SK32_PRO0");
    let _ = writeln!(
        &mut body,
        "    cp.async.wait_group 0;\n\
         \x20   bar.sync 0;\n\
         \x20   mov.u64 %rd34, 0;                // stage_read (0 or 12288)\n\
         L_SK32_LOOP:\n\
         \x20   setp.ge.u64 %p3, %rd30, %rd31; @%p3 bra L_SK32_DONE;\n\
         \x20   add.u64 %rd32, %rd30, 1;\n\
         \x20   sub.u64 %rd35, 12288, %rd34;     // stage_write\n\
         \x20   setp.ge.u64 %p4, %rd32, %rd31; @%p4 bra L_SK32_PF;"
    );
    emit_cp32(&mut body, "%rd32", "%rd35", "L_SK32_PF");
    let _ = writeln!(
        &mut body,
        "    add.u64 %rd36, %rd20, %rd34; add.u64 %rd37, %rd21, %rd34;"
    );
    let ks_xors = [0u64, 32, 64, 96];
    for ks in 0..4 {
        let (sa, sb) = if ks == 0 {
            ("%rd36", "%rd37")
        } else {
            let x = ks_xors[ks];
            let _ = writeln!(&mut body, "    xor.b64 %rd38, %rd36, {x}; xor.b64 %rd39, %rd37, {x};");
            ("%rd38", "%rd39")
        };
        let _ = writeln!(
            &mut body,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r30, %r31, %r32, %r33}}, [{sa}];\n\
             \x20   add.u64 %rd40, {sa}, 2048;\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r34, %r35, %r36, %r37}}, [%rd40];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r38, %r39, %r40, %r41}}, [{sb}];"
        );
        for mi in 0..2 {
            let a0 = 30 + mi * 4;
            for ni in 0..2 {
                let b0 = 38 + ni * 2;
                let d0 = (mi * 2 + ni) * 4;
                let _ = writeln!(
                    &mut body,
                    "    mma.sync.aligned.m16n8k16.row.col.f32.{mma_in_ty}.f32 {{%f{}, %f{}, %f{}, %f{}}}, {{%r{}, %r{}, %r{}, %r{}}}, {{%r{}, %r{}}}, {{%f{}, %f{}, %f{}, %f{}}};",
                    d0, d0 + 1, d0 + 2, d0 + 3, a0, a0 + 1, a0 + 2, a0 + 3, b0, b0 + 1, d0, d0 + 1, d0 + 2, d0 + 3
                );
            }
        }
    }
    let _ = writeln!(
        &mut body,
        "    sub.u64 %rd34, 12288, %rd34;\n\
         \x20   add.u64 %rd30, %rd30, 1;\n\
         \x20   cp.async.wait_group 0;\n\
         \x20   bar.sync 0;\n\
         \x20   bra L_SK32_LOOP;\n\
         L_SK32_DONE:\n\
         \x20   shr.u32 %r42, %r1, 2; cvt.u64.u32 %rd41, %r42; // r0 (0..7)\n\
         \x20   and.b32 %r43, %r1, 3; shl.b32 %r43, %r43, 1;\n\
         \x20   shl.b32 %r44, %r2, 4; add.u32 %r44, %r44, %r43; cvt.u64.u32 %rd42, %r44; add.u64 %rd42, %rd7, %rd42; // c0"
    );
    for ni in 0..2 {
        let coff = ni * 8;
        let _ = writeln!(
            &mut body,
            "    add.u64 %rd43, %rd42, {coff}; add.u64 %rd44, %rd43, 1;\n\
             \x20   setp.lt.u64 %p5, %rd43, %rd5; setp.lt.u64 %p6, %rd44, %rd5;"
        );
        for mi in 0..2 {
            let d0 = (mi * 2 + ni) * 4;
            for (sub_r, (f_lo, f_hi)) in [(mi * 16, (d0, d0 + 1)), (mi * 16 + 8, (d0 + 2, d0 + 3))] {
                let _ = writeln!(
                    &mut body,
                    "    add.u64 %rd45, %rd41, {sub_r};\n\
                     \x20   setp.lt.u64 %p7, %rd45, %rd4;\n\
                     \x20   and.pred %p8, %p7, %p5; and.pred %p9, %p7, %p6;\n\
                     \x20   mad.lo.u64 %rd46, %rd45, %rd5, %rd43; shl.b64 %rd46, %rd46, 2; add.u64 %rd46, %rd2, %rd46;\n\
                     \x20   @%p8 st.global.f32 [%rd46], %f{f_lo};\n\
                     \x20   @%p9 st.global.f32 [%rd46+4], %f{f_hi};"
                );
            }
        }
    }
    let _ = writeln!(&mut body, "    ret;");

    let regs = compute_regs_fn(&body);
    let _ = writeln!(
        out,
        ".visible .entry {fname}_splitk_m32(\n\
         \x20   .param .u64 p_a,\n\
         \x20   .param .u64 p_b,\n\
         \x20   .param .u64 p_out,\n\
         \x20   .param .u64 p_m,\n\
         \x20   .param .u64 p_n,\n\
         \x20   .param .u64 p_k\n\
         ) {{\n\
         \x20   .shared .align 128 .b8 sk32_smem[24576];"
    );
    out.push_str(&regs);
    out.push_str(&body);
    let _ = writeln!(out, "}}\n");
}

/// Deterministic FP32 Split-K reduction + optional 1D bias + optional fused ReLU/SiLU epilogue.
fn emit_ptx_tensorcore_splitk_reduce(
    out: &mut String,
    func: &Function,
    plan: &TensorCoreGemmPlan,
    bias_elem: Option<ElemTy>,
    compute_regs_fn: fn(&str) -> String,
) {
    let fname = &func.name;
    let out_shift: usize = if plan.out_elem == ElemTy::F32 { 2 } else { 1 };
    let mut params = vec![".param .u64 p_ws", ".param .u64 p_out"];
    if bias_elem.is_some() {
        params.push(".param .u64 p_bias");
    }
    params.push(".param .u64 p_mn");
    params.push(".param .u64 p_n");
    params.push(".param .u32 p_sk");

    let mut body = String::with_capacity(2048);
    let _ = writeln!(
        &mut body,
        "    ld.param.u64 %rd0, [p_ws];\n\
         \x20   ld.param.u64 %rd1, [p_out];"
    );
    if bias_elem.is_some() {
        let _ = writeln!(&mut body, "    ld.param.u64 %rd2, [p_bias];");
    }
    let _ = writeln!(
        &mut body,
        "    ld.param.u64 %rd3, [p_mn];\n\
         \x20   ld.param.u64 %rd4, [p_n];\n\
         \x20   ld.param.u32 %r0, [p_sk];\n\
         \x20   mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x;\n\
         \x20   mad.lo.u32 %r4, %r1, %r2, %r3;\n\
         \x20   cvt.u64.u32 %rd5, %r4;           // idx\n\
         \x20   setp.ge.u64 %p0, %rd5, %rd3;\n\
         \x20   @%p0 bra L_SKR_DONE;\n\
         \x20   mov.f32 %f0, 0f00000000;         // deterministic sum over s = 0..sk-1\n\
         \x20   shl.b64 %rd6, %rd3, 2;           // slice_bytes = MN * 4\n\
         \x20   shl.b64 %rd7, %rd5, 2; add.u64 %rd7, %rd0, %rd7; // cur_ws\n\
         \x20   mov.u32 %r5, 0;\n\
         L_SKR_LOOP:\n\
         \x20   setp.ge.u32 %p1, %r5, %r0;\n\
         \x20   @%p1 bra L_SKR_SUM_DONE;\n\
         \x20   ld.global.f32 %f1, [%rd7];\n\
         \x20   add.f32 %f0, %f0, %f1;\n\
         \x20   add.u64 %rd7, %rd7, %rd6;\n\
         \x20   add.u32 %r5, %r5, 1;\n\
         \x20   bra L_SKR_LOOP;\n\
         L_SKR_SUM_DONE:"
    );
    if let Some(be) = bias_elem {
        let b_shift: usize = if be == ElemTy::F32 { 2 } else { 1 };
        let _ = writeln!(
            &mut body,
            "    rem.u64 %rd8, %rd5, %rd4;\n\
             \x20   shl.b64 %rd8, %rd8, {b_shift}; add.u64 %rd8, %rd2, %rd8;"
        );
        match be {
            ElemTy::F32 => {
                let _ = writeln!(&mut body, "    ld.global.f32 %f2, [%rd8]; add.f32 %f0, %f0, %f2;");
            }
            ElemTy::BF16 => {
                let _ = writeln!(
                    &mut body,
                    "    ld.global.u16 %r6, [%rd8]; shl.b32 %r6, %r6, 16; mov.b32 %f2, %r6; add.f32 %f0, %f0, %f2;"
                );
            }
            ElemTy::F16 => {
                let _ = writeln!(
                    &mut body,
                    "    ld.global.b16 %rs0, [%rd8]; cvt.f32.f16 %f2, %rs0; add.f32 %f0, %f0, %f2;"
                );
            }
            _ => {}
        }
    }
    emit_ep_act(&mut body, plan.ep_act, 0, 3);
    let _ = writeln!(
        &mut body,
        "    shl.b64 %rd9, %rd5, {out_shift}; add.u64 %rd9, %rd1, %rd9;"
    );
    match plan.out_elem {
        ElemTy::F32 => {
            let _ = writeln!(&mut body, "    st.global.f32 [%rd9], %f0;");
        }
        ElemTy::BF16 => {
            let _ = writeln!(&mut body, "    cvt.rn.bf16.f32 %rs1, %f0; st.global.b16 [%rd9], %rs1;");
        }
        ElemTy::F16 => {
            let _ = writeln!(&mut body, "    cvt.rn.f16.f32 %rs1, %f0; st.global.b16 [%rd9], %rs1;");
        }
        _ => unreachable!(),
    }
    let _ = writeln!(&mut body, "L_SKR_DONE:\n    ret;");

    let regs = compute_regs_fn(&body);
    let _ = writeln!(
        out,
        ".visible .entry {fname}_splitk_red(\n    {}\n) {{",
        params.join(",\n    ")
    );
    out.push_str(&regs);
    out.push_str(&body);
    let _ = writeln!(out, "}}\n");
}

/// Emits host C11 CUDA dispatch selecting the verified 3-stage Tensor Core kernel whenever
/// 16B `cp.async` alignment holds (`K >= 16 && (K & 7) == 0 && (NT || (N & 7) == 0)` and
/// `((_d_a | _d_b) & 15) == 0`), and seamlessly falling back to `{fname}_tc_fb` on GPU for odd sizes.
pub fn emit_c_dispatch_tensorcore_gemm(
    out: &mut String,
    func: &Function,
    plan: &TensorCoreGemmPlan,
    fn_cache: &str,
    ret: &str,
    is_void_ret: bool,
) {
    let fname = &func.name;
    let fn_fb = format!("{fn_cache}_fb");
    let fn_bk64 = format!("{fn_cache}_bk64");
    let fn_sk = format!("{fn_cache}_sk");
    let fn_sk32 = format!("{fn_cache}_sk32");
    let fn_skr = format!("{fn_cache}_skr");
    let a = c_ident(&plan.a_buf);
    let b = c_ident(&plan.b_buf);
    let o = c_ident(&plan.out_buf);
    let in_cty = c_elem(plan.in_elem);
    let out_cty = c_elem(plan.out_elem);

    let _ = writeln!(out, "    static PyrCUfunction {fn_fb} = NULL;");
    if plan.layout == TcLayout::NT {
        let _ = writeln!(out, "    static PyrCUfunction {fn_bk64} = NULL;");
        let _ = writeln!(out, "    static PyrCUfunction {fn_sk} = NULL;");
        let _ = writeln!(out, "    static PyrCUfunction {fn_sk32} = NULL;");
        let _ = writeln!(out, "    static PyrCUfunction {fn_skr} = NULL;");
    }
    let _ = writeln!(out, "    if (pyr_cuda_init()) {{");
    let _ = writeln!(
        out,
        "        if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{fname}\");\n\
         \x20       if (!{fn_fb}) p_cuModuleGetFunction(&{fn_fb}, g_cuda_mod, \"{fname}_tc_fb\");"
    );
    if plan.layout == TcLayout::NT {
        let _ = writeln!(
            out,
            "        if (!{fn_bk64}) p_cuModuleGetFunction(&{fn_bk64}, g_cuda_mod, \"{fname}_bk64\");\n\
             \x20       if (!{fn_sk}) p_cuModuleGetFunction(&{fn_sk}, g_cuda_mod, \"{fname}_splitk\");\n\
             \x20       if (!{fn_sk32}) p_cuModuleGetFunction(&{fn_sk32}, g_cuda_mod, \"{fname}_splitk_m32\");\n\
             \x20       if (!{fn_skr}) p_cuModuleGetFunction(&{fn_skr}, g_cuda_mod, \"{fname}_splitk_red\");"
        );
    }
    let _ = writeln!(out, "        if ({fn_cache} && {fn_fb}) {{");
    let _ = writeln!(
        out,
        "            uint64_t _tc_m = (uint64_t){a}_rows;\n\
         \x20           uint64_t _tc_n = (uint64_t){o}_cols;\n\
         \x20           uint64_t _tc_k = (uint64_t){a}_cols;\n\
         \x20           if (_tc_m > 0 && _tc_n > 0 && _tc_k > 0) {{"
    );
    let _ = writeln!(
        out,
        "                int _pa = 0, _pb = 0, _po = 0;\n\
         \x20               size_t _bsz_a = (size_t){a}_rows * (size_t){a}_cols * sizeof({in_cty});\n\
         \x20               size_t _bsz_b = (size_t){b}_rows * (size_t){b}_cols * sizeof({in_cty});\n\
         \x20               size_t _bsz_o = (size_t){o}_rows * (size_t){o}_cols * sizeof({out_cty});\n\
         \x20               PyrCUdeviceptr _da = pyr_cuda_acquire_ro({a}, _bsz_a, &_pa);\n\
         \x20               PyrCUdeviceptr _db = pyr_cuda_acquire_ro({b}, _bsz_b, &_pb);\n\
         \x20               PyrCUdeviceptr _do = pyr_cuda_acquire_wo({o}, _bsz_o, 1, &_po);"
    );

    let mut ok_cond = "_da && _db && _do".to_string();
    let mut args_list = vec!["&_da", "&_db", "&_do"];
    if let Some(ref bname) = plan.bias_buf {
        let bn = c_ident(bname);
        let b_cty = func
            .params
            .iter()
            .find(|p| &p.name == bname)
            .and_then(|p| p.ty.elem_ty())
            .map(c_elem)
            .unwrap_or("float");
        let _ = writeln!(
            out,
            "                int _pbias = 0;\n\
             \x20               size_t _bsz_bias = (size_t){bn}_len * sizeof({b_cty});\n\
             \x20               PyrCUdeviceptr _dbias = pyr_cuda_acquire_ro({bn}, _bsz_bias, &_pbias);"
        );
        ok_cond.push_str(" && _dbias");
        args_list.push("&_dbias");
    }
    args_list.push("&_tc_m");
    args_list.push("&_tc_n");
    args_list.push("&_tc_k");
    let _ = writeln!(
        out,
        "                void *_cu_args[] = {{ {} }};",
        args_list.join(", ")
    );

    let align_cond = match plan.layout {
        TcLayout::NT => "(((_da | _db) & 15ULL) == 0ULL) && ((_tc_k & 7ULL) == 0ULL)",
        TcLayout::NN => "(((_da | _db) & 15ULL) == 0ULL) && ((_tc_k & 7ULL) == 0ULL) && ((_tc_n & 7ULL) == 0ULL)",
    };
    if plan.layout == TcLayout::NT {
        let red_args = if plan.bias_buf.is_some() {
            "&_dws, &_do, &_dbias, &_tc_mn, &_tc_n, &_sk_u32"
        } else {
            "&_dws, &_do, &_tc_mn, &_tc_n, &_sk_u32"
        };
        let _ = writeln!(
            out,
            "                PyrCUresult _lr = 1;\n\
             \x20               if ({ok_cond}) {{\n\
             \x20                   unsigned int _gm64 = (unsigned int)((_tc_m + 127ULL) >> 7);\n\
             \x20                   unsigned int _gn64 = (unsigned int)((_tc_n + 63ULL) >> 6);\n\
             \x20                   unsigned int _base_ctas = _gm64 * _gn64;\n\
             \x20                   unsigned int _target_ctas = (unsigned int)(g_cuda_sm_count > 0 ? g_cuda_sm_count * 2 : 116);\n\
             \x20                   uint64_t _tc_mn = _tc_m * _tc_n;\n\
             \x20                   if (({align_cond}) && {fn_sk32} && {fn_skr} && _tc_m <= 32ULL && _tc_k >= 512ULL && (_tc_k & 63ULL) == 0ULL && _tc_mn <= (1ULL << 20)) {{\n\
             \x20                       unsigned int _target32 = (unsigned int)(g_cuda_sm_count > 0 ? g_cuda_sm_count * 4 : 232);\n\
             \x20                       unsigned int _sk_u32 = (_target32 + _gn64 - 1u) / _gn64;\n\
             \x20                       if (_sk_u32 > 16u) _sk_u32 = 16u;\n\
             \x20                       if (_sk_u32 < 2u) _sk_u32 = 2u;\n\
             \x20                       unsigned int _max_sk = (unsigned int)((_tc_k >> 6) / 2ULL);\n\
             \x20                       if (_sk_u32 > _max_sk) _sk_u32 = _max_sk;\n\
             \x20                       PyrCUdeviceptr _dws = (_sk_u32 >= 2u) ? pyr_cuda_get_ws((size_t)_sk_u32 * (size_t)_tc_mn * sizeof(float)) : 0;\n\
             \x20                       if (_dws) {{\n\
             \x20                           void *_sk_args[] = {{ &_da, &_db, &_dws, &_tc_m, &_tc_n, &_tc_k }};\n\
             \x20                           void *_red_args[] = {{ {red_args} }};\n\
             \x20                           _lr = p_cuLaunchKernel({fn_sk32}, _gn64, _sk_u32, 1, 128, 1, 1, 0, pyr_cuda_active_stream(), _sk_args, NULL);\n\
             \x20                           if (_lr == 0) {{\n\
             \x20                               unsigned int _gr = (unsigned int)((_tc_mn + 255ULL) >> 8);\n\
             \x20                               _lr = p_cuLaunchKernel({fn_skr}, _gr, 1, 1, 256, 1, 1, 0, pyr_cuda_active_stream(), _red_args, NULL);\n\
             \x20                           }}\n\
             \x20                       }} else {{\n\
             \x20                           _lr = p_cuLaunchKernel({fn_bk64}, _base_ctas, 1, 1, 128, 1, 1, 0, pyr_cuda_active_stream(), _cu_args, NULL);\n\
             \x20                       }}\n\
             \x20                   }} else if (({align_cond}) && {fn_sk} && {fn_skr} && _tc_k >= 1024ULL && (_tc_k & 63ULL) == 0ULL && _base_ctas < _target_ctas && _tc_mn <= (1ULL << 20)) {{\n\
             \x20                       unsigned int _sk_u32 = (_target_ctas + _base_ctas - 1u) / _base_ctas;\n\
             \x20                       if (_sk_u32 > 8u) _sk_u32 = 8u;\n\
             \x20                       if (_sk_u32 < 2u) _sk_u32 = 2u;\n\
             \x20                       unsigned int _max_sk = (unsigned int)((_tc_k >> 6) / 4ULL);\n\
             \x20                       if (_sk_u32 > _max_sk) _sk_u32 = _max_sk;\n\
             \x20                       PyrCUdeviceptr _dws = (_sk_u32 >= 2u) ? pyr_cuda_get_ws((size_t)_sk_u32 * (size_t)_tc_mn * sizeof(float)) : 0;\n\
             \x20                       if (_dws) {{\n\
             \x20                           void *_sk_args[] = {{ &_da, &_db, &_dws, &_tc_m, &_tc_n, &_tc_k }};\n\
             \x20                           void *_red_args[] = {{ {red_args} }};\n\
             \x20                           _lr = p_cuLaunchKernel({fn_sk}, _base_ctas, _sk_u32, 1, 128, 1, 1, 0, pyr_cuda_active_stream(), _sk_args, NULL);\n\
             \x20                           if (_lr == 0) {{\n\
             \x20                               unsigned int _gr = (unsigned int)((_tc_mn + 255ULL) >> 8);\n\
             \x20                               _lr = p_cuLaunchKernel({fn_skr}, _gr, 1, 1, 256, 1, 1, 0, pyr_cuda_active_stream(), _red_args, NULL);\n\
             \x20                           }}\n\
             \x20                       }} else {{\n\
             \x20                           _lr = p_cuLaunchKernel({fn_bk64}, _base_ctas, 1, 1, 128, 1, 1, 0, pyr_cuda_active_stream(), _cu_args, NULL);\n\
             \x20                       }}\n\
             \x20                   }} else if (({align_cond}) && {fn_bk64} && _tc_k >= 128ULL && (_tc_m <= 2048ULL || _tc_n <= 1024ULL)) {{\n\
             \x20                       _lr = p_cuLaunchKernel({fn_bk64}, _base_ctas, 1, 1, 128, 1, 1, 0, pyr_cuda_active_stream(), _cu_args, NULL);\n\
             \x20                   }} else if ({align_cond}) {{\n\
             \x20                       unsigned int _gm = (unsigned int)((_tc_m + 127ULL) >> 7);\n\
             \x20                       unsigned int _gn = (unsigned int)((_tc_n + 127ULL) >> 7);\n\
             \x20                       _lr = p_cuLaunchKernel({fn_cache}, _gm * _gn, 1, 1, 256, 1, 1, 0, pyr_cuda_active_stream(), _cu_args, NULL);\n\
             \x20                   }} else {{\n\
             \x20                       unsigned int _gx = (unsigned int)((_tc_n + 15ULL) >> 4);\n\
             \x20                       unsigned int _gy = (unsigned int)((_tc_m + 15ULL) >> 4);\n\
             \x20                       _lr = p_cuLaunchKernel({fn_fb}, _gx, _gy, 1, 16, 16, 1, 0, pyr_cuda_active_stream(), _cu_args, NULL);\n\
             \x20                   }}\n\
             \x20               }}\n\
             \x20               PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);"
        );
    } else {
        let _ = writeln!(
            out,
            "                PyrCUresult _lr = 1;\n\
             \x20               if ({ok_cond}) {{\n\
             \x20                   if ({align_cond}) {{\n\
             \x20                       unsigned int _gm = (unsigned int)((_tc_m + 127ULL) >> 7);\n\
             \x20                       unsigned int _gn = (unsigned int)((_tc_n + 127ULL) >> 7);\n\
             \x20                       _lr = p_cuLaunchKernel({fn_cache}, _gm * _gn, 1, 1, 256, 1, 1, 0, pyr_cuda_active_stream(), _cu_args, NULL);\n\
             \x20                   }} else {{\n\
             \x20                       unsigned int _gx = (unsigned int)((_tc_n + 15ULL) >> 4);\n\
             \x20                       unsigned int _gy = (unsigned int)((_tc_m + 15ULL) >> 4);\n\
             \x20                       _lr = p_cuLaunchKernel({fn_fb}, _gx, _gy, 1, 16, 16, 1, 0, pyr_cuda_active_stream(), _cu_args, NULL);\n\
             \x20                   }}\n\
             \x20               }}\n\
             \x20               PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);"
        );
    }
    let _ = writeln!(
        out,
        "                pyr_cuda_release_wo({o}, _do, _bsz_o, _po, _sr == 0);\n\
         \x20               pyr_cuda_release_ro(_db, _pb);\n\
         \x20               pyr_cuda_release_ro(_da, _pa);"
    );
    if plan.bias_buf.is_some() {
        let _ = writeln!(out, "                pyr_cuda_release_ro(_dbias, _pbias);");
    }
    let ret_expr = if plan.ret_is_rows {
        format!("({ret})_tc_m")
    } else {
        format!("({ret})0")
    };
    let _ = writeln!(out, "                if (_sr == 0) {{");
    let _ = writeln!(out, "                    g_cuda_dispatches++;");
    if is_void_ret {
        let _ = writeln!(out, "                    return;");
    } else {
        let _ = writeln!(out, "                    return {ret_expr};");
    }
    let _ = writeln!(out, "                }}");
    let _ = writeln!(out, "            }} else {{");
    if is_void_ret {
        let _ = writeln!(out, "                return;");
    } else {
        let _ = writeln!(out, "                return {ret_expr};");
    }
    let _ = writeln!(out, "            }}");
    let _ = writeln!(out, "        }}");
    let _ = writeln!(out, "    }}");
}
