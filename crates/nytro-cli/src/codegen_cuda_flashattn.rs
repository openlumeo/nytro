//! Verified Ampere/Ada/Hopper Tensor Core FlashAttention-2 PTX 8.0 Code Generator (`v3.9.0` Phase 3.5).
//!
//! Lowers formally-verified `PyVIR` 3D BF16 / F16 Scaled Dot-Product Attention (MHA and GQA,
//! Causal and Bidirectional/Full, `BF16` / `F16` / `F32` output) into strictly 7-bit ASCII PTX 8.0:
//! - **Tile geometry (FlashAttention-2 split-Q)**: `Br = 64, Bc = 64`, `128` threads (`4` warps,
//!   each warp owns `16` independent Q-rows -> zero inter-warp softmax synchronization!).
//! - **Specialized Head Dimensions**:
//!   - `D = 64` (`{fname}_fa64`): `Q` (`16x64`) preloaded once into 16 warp registers (zero SMEM Q
//!     reads inside KV loop!), `24 KiB` static `.shared` (4 CTAs/SM on Ada L4 `sm_89`).
//!   - `D = 128` (`{fname}_fa128`): `Q/K/V` in `48 KiB` static `.shared` (2 CTAs/SM on L4 `sm_89`).
//!   - Arbitrary `D` / unaligned fallback (`{fname}_fa_fb`): 1-warp-per-query-row exact FP32 GPU kernel.
//! - **Zero-SMEM Register-Resident `S -> P -> A` Bridge**:
//!   `mma.sync.aligned.m16n8k16` output `D` layout matches next-stage `mma.sync` input `A` layout
//!   identically; packing adjacent N-tiles via `cvt.rn.{bf16x2|f16x2}.f32` feeds `P` straight into
//!   `P @ V` in registers with zero shared-memory round-trips and zero warp shuffles!
//! - **Overlapped `cp.async` Pipeline**: `V[t]` prefetches behind `Q @ K[t]^T`; `K[t+1]` prefetches
//!   behind Warp Online Softmax + `P @ V[t]`.
//! - **Phase 2 Verified Passes Enforced at Compile Time**:
//!   `synthesize_smem_swizzle` (`ldmatrix_x4_max_conflicts == 1`), `allocate_shared_memory`, and
//!   `verify_membars_race_free`.

use std::collections::HashMap;
use std::fmt::Write;

use crate::codegen_c_kernels::{c_elem, c_ident};
use crate::gpu_passes::alloc_membar::{
    SmemAccessOp, SmemBufferSpec, allocate_shared_memory, solve_minimal_membars,
    verify_membars_race_free,
};
use crate::gpu_passes::linear_layout::synthesize_smem_swizzle;
use crate::pyvir::{BinOp, ElemTy, Expr, Function, Stmt, Ty};

#[derive(Clone, Debug)]
pub struct TensorCoreFlashAttnPlan {
    pub q_buf: String,
    pub k_buf: String,
    pub v_buf: String,
    pub out_buf: String,
    pub lse_buf: Option<String>,
    pub kv_groups_var: Option<String>,
    pub scale_var: String,
    pub in_elem: ElemTy,  // BF16 or F16
    pub out_elem: ElemTy, // F32, BF16, or F16
    pub causal: bool,
    pub ret_is_heads: bool,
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

fn is_zero_float(expr: &Expr) -> bool {
    match unwrap_f32_cast(expr) {
        Expr::Float(v, _) => *v == 0.0,
        Expr::Int(0, _) => true,
        _ => false,
    }
}

fn is_one_float(expr: &Expr) -> bool {
    match unwrap_f32_cast(expr) {
        Expr::Float(v, _) => (*v - 1.0).abs() < 1e-12,
        Expr::Int(1, _) => true,
        _ => false,
    }
}

/// `l` or `max(l, 1.0)`. A softmax denominator is at least 1, because its largest term is `exp(0)`.
fn is_denominator(expr: &Expr, l: &str) -> bool {
    is_var(expr, l) || matches!(expr, Expr::Call { name, args, .. } if name == "max" && args.len() == 2 && is_var(&args[0], l) && is_one_float(&args[1]))
}

fn is_neg_huge_float(expr: &Expr) -> bool {
    match unwrap_f32_cast(expr) {
        Expr::Float(v, _) => *v <= -1e20,
        Expr::UnaryOp {
            op: crate::pyvir::UnaryOp::Neg,
            expr: inner,
            ..
        } => matches!(unwrap_f32_cast(inner), Expr::Float(v, _) if *v >= 1e20),
        _ => false,
    }
}

fn is_dim3_expr(
    expr: &Expr,
    buf: &str,
    axis: u8,
    aliases: &HashMap<String, (String, u8)>,
) -> bool {
    match expr {
        Expr::Dim0(b, _) if axis == 0 && b == buf => true,
        Expr::Dim1(b, _) if axis == 1 && b == buf => true,
        Expr::Dim2(b, _) if axis == 2 && b == buf => true,
        Expr::Var(v, _) => aliases
            .get(v)
            .is_some_and(|(ab, ax)| ab == buf && *ax == axis),
        _ => false,
    }
}

fn is_var(expr: &Expr, name: &str) -> bool {
    matches!(expr, Expr::Var(v, _) if v == name)
}

fn is_causal_end(expr: &Expr, i_var: &str) -> bool {
    matches!(
        expr,
        Expr::BinOp { op: BinOp::Add, lhs, rhs, .. }
            if (is_var(lhs, i_var) && matches!(rhs.as_ref(), Expr::Int(1, _)))
                || (is_var(rhs, i_var) && matches!(lhs.as_ref(), Expr::Int(1, _)))
    )
}

/// Checks `acc = f32(0.0); for d in range(0, hd): acc += f32(q[h, i, d]) * f32(k[kv_h, j_expr, d])`
fn match_qk_dot_pair(
    init_stmt: &Stmt,
    loop_stmt: &Stmt,
    q_buf: &str,
    k_buf: &str,
    h_var: &str,
    kv_h_var: &str,
    i_var: &str,
    j_is_zero: bool,
    j_var: Option<&str>,
    aliases: &HashMap<String, (String, u8)>,
) -> Option<String> {
    let Stmt::Let { name: acc, value: init_v, .. } = init_stmt else {
        return None;
    };
    if !is_zero_float(init_v) {
        return None;
    }
    let Stmt::ForRange {
        var: d_var,
        start,
        end,
        step,
        parallel: false,
        body,
        ..
    } = loop_stmt
    else {
        return None;
    };
    if !matches!(start, Expr::Int(0, _)) || step.is_some_and(|s| s != 1) {
        return None;
    }
    if !(is_dim3_expr(end, q_buf, 2, aliases) || is_dim3_expr(end, k_buf, 2, aliases)) {
        return None;
    }
    let stmts: Vec<&Stmt> = body
        .iter()
        .filter(|s| !matches!(s, Stmt::Requires(_, _) | Stmt::Ensures(_, _)))
        .collect();
    if stmts.len() != 1 {
        return None;
    }
    let prod = match stmts[0] {
        Stmt::AugAssign { name, op: BinOp::Add, value, .. } if name == acc => value,
        Stmt::Let {
            name,
            value: Expr::BinOp { op: BinOp::Add, lhs, rhs, .. },
            ..
        } if name == acc => {
            if is_var(lhs, acc) {
                rhs.as_ref()
            } else if is_var(rhs, acc) {
                lhs.as_ref()
            } else {
                return None;
            }
        }
        _ => return None,
    };
    let Expr::BinOp { op: BinOp::Mul, lhs, rhs, .. } = prod else {
        return None;
    };
    let check_pair = |a: &Expr, b: &Expr| -> bool {
        let qa = unwrap_f32_cast(a);
        let kb = unwrap_f32_cast(b);
        let ok_q = matches!(
            qa,
            Expr::Index3D { buf, i0, i1, i2, .. }
                if buf == q_buf && is_var(i0, h_var) && is_var(i1, i_var) && is_var(i2, d_var)
        );
        let ok_k = matches!(
            kb,
            Expr::Index3D { buf, i0, i1, i2, .. }
                if buf == k_buf
                    && is_var(i0, kv_h_var)
                    && ((j_is_zero && matches!(i1.as_ref(), Expr::Int(0, _)))
                        || (!j_is_zero && j_var.is_some_and(|jv| is_var(i1, jv))))
                    && is_var(i2, d_var)
        );
        ok_q && ok_k
    };
    if check_pair(lhs, rhs) || check_pair(rhs, lhs) {
        Some(acc.clone())
    } else {
        None
    }
}

fn is_mul_vars(expr: &Expr, a: &str, b: &str) -> bool {
    matches!(
        expr,
        Expr::BinOp { op: BinOp::Mul, lhs, rhs, .. }
            if (is_var(lhs, a) && is_var(rhs, b)) || (is_var(lhs, b) && is_var(rhs, a))
    )
}

fn is_exp_sub(expr: &Expr, a: &str, b: &str) -> bool {
    matches!(
        expr,
        Expr::Call { name, args, .. }
            if name == "exp" && args.len() == 1
                && matches!(
                    &args[0],
                    Expr::BinOp { op: BinOp::Sub, lhs, rhs, .. } if is_var(lhs, a) && is_var(rhs, b)
                )
    )
}

fn is_exp_scaled_sub(expr: &Expr, s_var: &str, scale_var: &str, m_var: &str) -> bool {
    matches!(
        expr,
        Expr::Call { name, args, .. }
            if name == "exp" && args.len() == 1
                && matches!(
                    &args[0],
                    Expr::BinOp { op: BinOp::Sub, lhs, rhs, .. }
                        if is_mul_vars(lhs, s_var, scale_var) && is_var(rhs, m_var)
                )
    )
}

/// Strictly matches verified 3D BF16 / F16 Scaled Dot-Product Attention (MHA or GQA, Causal or Full).
///
/// Accepts both:
/// - **Style A (exact 3-pass FP32-accumulating attention)** for `BF16` / `F16` / `F32` output.
/// - **Style B (online-softmax attention, matching `examples/ml_flash_attention_v2.py`)** for `F32` output.
///
/// Rejects any perturbed body, wrong scaling, wrong softmax sign, or extra side effects.
pub fn detect_cuda_tensorcore_flashattn(
    func: &Function,
    _vt: &HashMap<String, Ty>,
) -> Option<TensorCoreFlashAttnPlan> {
    if !func.ret_tuple.is_empty() || !func.struct_params.is_empty() || func.ret_struct.is_some() {
        return None;
    }

    // Parameters: 3 ro Slice3D[bf16|f16] (q, k, v), 1 wo MutSlice3D[bf16|f16|f32] (out),
    // optional 1 wo MutSlice2D[f32] (lse), optional 1 i64 (kv_groups), and 1 f32 (scale).
    let mut ro_3d: Vec<(String, ElemTy)> = Vec::new();
    let mut wo_3d: Vec<(String, ElemTy)> = Vec::new();
    let mut wo_2d_f32: Vec<String> = Vec::new();
    let mut i64_params: Vec<String> = Vec::new();
    let mut f32_params: Vec<String> = Vec::new();
    for p in &func.params {
        match p.ty {
            Ty::Slice3D(e) if matches!(e, ElemTy::BF16 | ElemTy::F16) => {
                ro_3d.push((p.name.clone(), e));
            }
            Ty::MutSlice3D(e) if matches!(e, ElemTy::F32 | ElemTy::BF16 | ElemTy::F16) => {
                wo_3d.push((p.name.clone(), e));
            }
            Ty::MutSlice2D(ElemTy::F32) => wo_2d_f32.push(p.name.clone()),
            Ty::I64 => i64_params.push(p.name.clone()),
            Ty::F32 => f32_params.push(p.name.clone()),
            _ => return None,
        }
    }
    if ro_3d.len() != 3 || wo_3d.len() != 1 || wo_2d_f32.len() > 1 || i64_params.len() > 1 || f32_params.len() != 1 {
        return None;
    }
    let lse_buf = wo_2d_f32.into_iter().next();
    let in_elem = ro_3d[0].1;
    if ro_3d[1].1 != in_elem || ro_3d[2].1 != in_elem {
        return None;
    }
    let (out_buf, out_elem) = wo_3d[0].clone();
    if out_elem != ElemTy::F32 && out_elem != in_elem {
        return None;
    }
    let (q_buf, k_buf, v_buf) = (ro_3d[0].0.clone(), ro_3d[1].0.clone(), ro_3d[2].0.clone());
    let kv_groups_var = i64_params.into_iter().next();
    let scale_var = f32_params[0].clone();

    // Parse pre-loop dim aliases and find single `for h in prange(0, heads)`
    let mut aliases: HashMap<String, (String, u8)> = HashMap::new();
    let mut par_idx: Option<usize> = None;
    let mut ret_is_heads = false;
    for (idx, stmt) in func.body.iter().enumerate() {
        match stmt {
            Stmt::Requires(_, _) | Stmt::Ensures(_, _) => {}
            Stmt::Let { name, value, .. } if par_idx.is_none() => match value {
                Expr::Dim0(b, _) => {
                    aliases.insert(name.clone(), (b.clone(), 0));
                }
                Expr::Dim1(b, _) => {
                    aliases.insert(name.clone(), (b.clone(), 1));
                }
                Expr::Dim2(b, _) => {
                    aliases.insert(name.clone(), (b.clone(), 2));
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
                        ret_is_heads = false;
                    } else if is_dim3_expr(e, &q_buf, 0, &aliases)
                        || is_dim3_expr(e, &out_buf, 0, &aliases)
                    {
                        ret_is_heads = true;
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
        var: h_var,
        start: h_start,
        end: h_end,
        body: h_body,
        ..
    } = &func.body[loop_idx]
    else {
        return None;
    };
    if !matches!(h_start, Expr::Int(0, _))
        || !(is_dim3_expr(h_end, &q_buf, 0, &aliases) || is_dim3_expr(h_end, &out_buf, 0, &aliases))
    {
        return None;
    }

    let h_stmts: Vec<&Stmt> = h_body
        .iter()
        .filter(|s| !matches!(s, Stmt::Requires(_, _) | Stmt::Ensures(_, _)))
        .collect();

    // Optional `kv_h: i64 = h // kv_groups`
    let (kv_h_var, i_loop_stmt) = match (&kv_groups_var, h_stmts.as_slice()) {
        (Some(kvg), [Stmt::Let { name: kvh, value, .. }, loop_s]) => {
            let ok_div = matches!(
                value,
                Expr::BinOp { op: BinOp::FloorDiv, lhs, rhs, .. }
                    if is_var(lhs, h_var) && is_var(rhs, kvg)
            );
            if !ok_div {
                return None;
            }
            (kvh.as_str(), *loop_s)
        }
        (None, [loop_s]) => (h_var.as_str(), *loop_s),
        _ => return None,
    };

    let Stmt::ForRange {
        var: i_var,
        start: i_start,
        end: i_end,
        step: i_step,
        parallel: false,
        body: i_body,
        ..
    } = i_loop_stmt
    else {
        return None;
    };
    if !matches!(i_start, Expr::Int(0, _))
        || i_step.is_some_and(|s| s != 1)
        || !(is_dim3_expr(i_end, &q_buf, 1, &aliases) || is_dim3_expr(i_end, &out_buf, 1, &aliases))
    {
        return None;
    }

    let i_stmts: Vec<&Stmt> = i_body
        .iter()
        .filter(|s| !matches!(s, Stmt::Requires(_, _) | Stmt::Ensures(_, _)))
        .collect();

    // Helper: check `end_j` is either `i + 1` (causal) or `dim1(k)`/`dim1(v)` (full)
    let classify_end_j = |end_e: &Expr| -> Option<bool> {
        if is_causal_end(end_e, i_var) {
            Some(true)
        } else if is_dim3_expr(end_e, &k_buf, 1, &aliases) || is_dim3_expr(end_e, &v_buf, 1, &aliases)
        {
            Some(false)
        } else {
            None
        }
    };

    // === Style A: Exact 3-pass FP32-accumulating attention (supports BF16/F16/F32 output + optional LSE) ===
    if (5..=7).contains(&i_stmts.len()) {
        let try_style_a = || -> Option<bool> {
            let Stmt::Let { name: m_var, value: m_init, .. } = i_stmts[0] else {
                return None;
            };
            if !is_neg_huge_float(m_init) {
                return None;
            }
            // Pass 1: row max
            let Stmt::ForRange {
                var: j1,
                start: j1_s,
                end: j1_e,
                step: j1_st,
                parallel: false,
                body: j1_b,
                ..
            } = i_stmts[1]
            else {
                return None;
            };
            if !matches!(j1_s, Expr::Int(0, _)) || j1_st.is_some_and(|s| s != 1) {
                return None;
            }
            let causal = classify_end_j(j1_e)?;
            let j1_stmts: Vec<&Stmt> = j1_b
                .iter()
                .filter(|s| !matches!(s, Stmt::Requires(_, _) | Stmt::Ensures(_, _)))
                .collect();
            if j1_stmts.len() != 3 && j1_stmts.len() != 4 {
                return None;
            }
            let s1 = match_qk_dot_pair(
                j1_stmts[0], j1_stmts[1], &q_buf, &k_buf, h_var, kv_h_var, i_var, false, Some(j1), &aliases,
            )?;
            let ok_m_upd = if j1_stmts.len() == 3 {
                matches!(
                    j1_stmts[2],
                    Stmt::Let { name, value: Expr::Call { name: cn, args, .. }, .. }
                        if name == m_var && cn == "max" && args.len() == 2
                            && ((is_var(&args[0], m_var) && is_mul_vars(&args[1], &s1, &scale_var))
                                || (is_var(&args[1], m_var) && is_mul_vars(&args[0], &s1, &scale_var)))
                )
            } else {
                let sc_ok = matches!(
                    j1_stmts[2],
                    Stmt::Let { name, value, .. } if name == &s1 && is_mul_vars(value, &s1, &scale_var)
                );
                let mx_ok = matches!(
                    j1_stmts[3],
                    Stmt::Let { name, value: Expr::Call { name: cn, args, .. }, .. }
                        if name == m_var && cn == "max" && args.len() == 2
                            && ((is_var(&args[0], m_var) && is_var(&args[1], &s1))
                                || (is_var(&args[1], m_var) && is_var(&args[0], &s1)))
                );
                sc_ok && mx_ok
            };
            if !ok_m_upd {
                return None;
            }

            // Pass 2: row sum `l_i`
            let Stmt::Let { name: l_var, value: l_init, .. } = i_stmts[2] else {
                return None;
            };
            if !is_zero_float(l_init) {
                return None;
            }
            let Stmt::ForRange {
                var: j2,
                start: j2_s,
                end: j2_e,
                step: j2_st,
                parallel: false,
                body: j2_b,
                ..
            } = i_stmts[3]
            else {
                return None;
            };
            if !matches!(j2_s, Expr::Int(0, _))
                || j2_st.is_some_and(|s| s != 1)
                || classify_end_j(j2_e) != Some(causal)
            {
                return None;
            }
            let j2_stmts: Vec<&Stmt> = j2_b
                .iter()
                .filter(|s| !matches!(s, Stmt::Requires(_, _) | Stmt::Ensures(_, _)))
                .collect();
            if j2_stmts.len() != 3 {
                return None;
            }
            let s2 = match_qk_dot_pair(
                j2_stmts[0], j2_stmts[1], &q_buf, &k_buf, h_var, kv_h_var, i_var, false, Some(j2), &aliases,
            )?;
            let ok_l_upd = match j2_stmts[2] {
                Stmt::AugAssign { name, op: BinOp::Add, value, .. } if name == l_var => {
                    is_exp_scaled_sub(value, &s2, &scale_var, m_var)
                }
                Stmt::Let { name, value: Expr::BinOp { op: BinOp::Add, lhs, rhs, .. }, .. }
                    if name == l_var =>
                {
                    (is_var(lhs, l_var) && is_exp_scaled_sub(rhs, &s2, &scale_var, m_var))
                        || (is_var(rhs, l_var) && is_exp_scaled_sub(lhs, &s2, &scale_var, m_var))
                }
                _ => false,
            };
            if !ok_l_upd {
                return None;
            }

            // Optional `lse[h, i] = m_i + log(l_i | max(l_i, eps))` (required iff `lse_buf` is present!)
            let mut next_idx = 4usize;
            if let Some(ref lb) = lse_buf {
                if next_idx >= i_stmts.len() {
                    return None;
                }
                let ok_lse = match i_stmts[next_idx] {
                    Stmt::Index2DAssign { buf, row, col, value, .. }
                        if buf == lb && is_var(row, h_var) && is_var(col, i_var) =>
                    {
                        let is_log_l = |e: &Expr| -> bool {
                            matches!(
                                e,
                                Expr::Call { name, args, .. } if name == "log" && args.len() == 1
                                    && (is_var(&args[0], l_var)
                                        || matches!(&args[0], Expr::Call { name: mn, args: ma, .. }
                                            if mn == "max" && ma.len() == 2
                                                && (is_var(&ma[0], l_var) || is_var(&ma[1], l_var)))
                                        || matches!(&args[0], Expr::BinOp { op: BinOp::Add, lhs, rhs, .. }
                                            if is_var(lhs, l_var) || is_var(rhs, l_var)))
                            )
                        };
                        matches!(
                            value,
                            Expr::BinOp { op: BinOp::Add, lhs, rhs, .. }
                                if (is_var(lhs, m_var) && is_log_l(rhs))
                                    || (is_var(rhs, m_var) && is_log_l(lhs))
                        )
                    }
                    _ => false,
                };
                if !ok_lse {
                    return None;
                }
                next_idx += 1;
            }

            // Optional `inv_l = f32(1.0) / l_i`
            let (inv_l_var, out_loop) = if next_idx + 2 == i_stmts.len() {
                let Stmt::Let { name: inv_v, value: inv_e, .. } = i_stmts[next_idx] else {
                    return None;
                };
                let ok_inv = matches!(
                    inv_e,
                    Expr::BinOp { op: BinOp::Div, lhs, rhs, .. }
                        if is_one_float(lhs) && is_denominator(rhs, l_var)
                );
                if !ok_inv {
                    return None;
                }
                (Some(inv_v.as_str()), i_stmts[next_idx + 1])
            } else if next_idx + 1 == i_stmts.len() {
                (None, i_stmts[next_idx])
            } else {
                return None;
            };

            // Pass 3: `for t in range(0, hd): acc = 0; for j in range(0, end_j): ...; out[h, i, t] = cast(acc * inv_l | acc / l_i)`
            let Stmt::ForRange {
                var: t_var,
                start: t_s,
                end: t_e,
                step: t_st,
                parallel: false,
                body: t_b,
                ..
            } = out_loop
            else {
                return None;
            };
            if !matches!(t_s, Expr::Int(0, _))
                || t_st.is_some_and(|s| s != 1)
                || !(is_dim3_expr(t_e, &q_buf, 2, &aliases) || is_dim3_expr(t_e, &out_buf, 2, &aliases))
            {
                return None;
            }
            let t_stmts: Vec<&Stmt> = t_b
                .iter()
                .filter(|s| !matches!(s, Stmt::Requires(_, _) | Stmt::Ensures(_, _)))
                .collect();
            if t_stmts.len() != 3 {
                return None;
            }
            let Stmt::Let { name: acc_var, value: acc_init, .. } = t_stmts[0] else {
                return None;
            };
            if !is_zero_float(acc_init) {
                return None;
            }
            let Stmt::ForRange {
                var: j3,
                start: j3_s,
                end: j3_e,
                step: j3_st,
                parallel: false,
                body: j3_b,
                ..
            } = t_stmts[1]
            else {
                return None;
            };
            if !matches!(j3_s, Expr::Int(0, _))
                || j3_st.is_some_and(|s| s != 1)
                || classify_end_j(j3_e) != Some(causal)
            {
                return None;
            }
            let j3_stmts: Vec<&Stmt> = j3_b
                .iter()
                .filter(|s| !matches!(s, Stmt::Requires(_, _) | Stmt::Ensures(_, _)))
                .collect();
            if j3_stmts.len() != 3 {
                return None;
            }
            let s3 = match_qk_dot_pair(
                j3_stmts[0], j3_stmts[1], &q_buf, &k_buf, h_var, kv_h_var, i_var, false, Some(j3), &aliases,
            )?;
            let is_v_elem = |e: &Expr| -> bool {
                matches!(
                    unwrap_f32_cast(e),
                    Expr::Index3D { buf, i0, i1, i2, .. }
                        if buf == &v_buf && is_var(i0, kv_h_var) && is_var(i1, j3) && is_var(i2, t_var)
                )
            };
            let is_pv_prod = |e: &Expr| -> bool {
                matches!(
                    e,
                    Expr::BinOp { op: BinOp::Mul, lhs, rhs, .. }
                        if (is_exp_scaled_sub(lhs, &s3, &scale_var, m_var) && is_v_elem(rhs))
                            || (is_exp_scaled_sub(rhs, &s3, &scale_var, m_var) && is_v_elem(lhs))
                )
            };
            let ok_acc = match j3_stmts[2] {
                Stmt::AugAssign { name, op: BinOp::Add, value, .. } if name == acc_var => {
                    is_pv_prod(value)
                }
                Stmt::Let { name, value: Expr::BinOp { op: BinOp::Add, lhs, rhs, .. }, .. }
                    if name == acc_var =>
                {
                    (is_var(lhs, acc_var) && is_pv_prod(rhs))
                        || (is_var(rhs, acc_var) && is_pv_prod(lhs))
                }
                _ => false,
            };
            if !ok_acc {
                return None;
            }

            let Stmt::Index3DAssign { buf: ob, i0, i1, i2, value: oval, .. } = t_stmts[2] else {
                return None;
            };
            if ob != &out_buf || !is_var(i0, h_var) || !is_var(i1, i_var) || !is_var(i2, t_var) {
                return None;
            }
            let inner = unwrap_out_cast(oval, out_elem);
            let ok_norm = match inv_l_var {
                Some(inv_v) => is_mul_vars(inner, acc_var, inv_v),
                None => matches!(
                    inner,
                    Expr::BinOp { op: BinOp::Div, lhs, rhs, .. }
                        if is_var(lhs, acc_var) && is_denominator(rhs, l_var)
                ),
            };
            if ok_norm { Some(causal) } else { None }
        };

        if let Some(causal) = try_style_a() {
            return Some(TensorCoreFlashAttnPlan {
                q_buf,
                k_buf,
                v_buf,
                out_buf,
                lse_buf,
                kv_groups_var,
                scale_var,
                in_elem,
                out_elem,
                causal,
                ret_is_heads,
            });
        }
    }

    // === Style B: Online-softmax attention (for `out: MutSlice3D[f32]`, matching `ml_flash_attention_v2.py`) ===
    if lse_buf.is_none() && out_elem == ElemTy::F32 && i_stmts.len() == 8 {
        let try_style_b = || -> Option<bool> {
            let s0 = match_qk_dot_pair(
                i_stmts[0], i_stmts[1], &q_buf, &k_buf, h_var, kv_h_var, i_var, true, None, &aliases,
            )?;
            let Stmt::Let { name: m_var, value: m_init, .. } = i_stmts[2] else {
                return None;
            };
            if !is_mul_vars(m_init, &s0, &scale_var) {
                return None;
            }
            let Stmt::Let { name: l_var, value: l_init, .. } = i_stmts[3] else {
                return None;
            };
            if !is_one_float(l_init) {
                return None;
            }
            // Stmt 4: `for d in range(0, hd): out[h, i, d] = f32(v[kv_h, 0, d])`
            let Stmt::ForRange {
                var: d0_var,
                start: d0_s,
                end: d0_e,
                step: d0_st,
                parallel: false,
                body: d0_b,
                ..
            } = i_stmts[4]
            else {
                return None;
            };
            if !matches!(d0_s, Expr::Int(0, _))
                || d0_st.is_some_and(|s| s != 1)
                || !(is_dim3_expr(d0_e, &q_buf, 2, &aliases) || is_dim3_expr(d0_e, &out_buf, 2, &aliases))
                || d0_b.len() != 1
            {
                return None;
            }
            let ok_v0 = matches!(
                &d0_b[0],
                Stmt::Index3DAssign { buf, i0, i1, i2, value, .. }
                    if buf == &out_buf && is_var(i0, h_var) && is_var(i1, i_var) && is_var(i2, d0_var)
                        && matches!(
                            unwrap_f32_cast(value),
                            Expr::Index3D { buf: vb, i0: vi0, i1: vi1, i2: vi2, .. }
                                if vb == &v_buf && is_var(vi0, kv_h_var)
                                    && matches!(vi1.as_ref(), Expr::Int(0, _))
                                    && is_var(vi2, d0_var)
                        )
            );
            if !ok_v0 {
                return None;
            }

            // Stmt 5: `for j in range(1, end_j): ...`
            let Stmt::ForRange {
                var: j_var,
                start: j_s,
                end: j_e,
                step: j_st,
                parallel: false,
                body: j_b,
                ..
            } = i_stmts[5]
            else {
                return None;
            };
            if !matches!(j_s, Expr::Int(1, _)) || j_st.is_some_and(|s| s != 1) {
                return None;
            }
            let causal = classify_end_j(j_e)?;
            let js: Vec<&Stmt> = j_b
                .iter()
                .filter(|s| !matches!(s, Stmt::Requires(_, _) | Stmt::Ensures(_, _)))
                .collect();
            if js.len() != 9 {
                return None;
            }
            let sv = match_qk_dot_pair(
                js[0], js[1], &q_buf, &k_buf, h_var, kv_h_var, i_var, false, Some(j_var), &aliases,
            )?;
            if !matches!(js[2], Stmt::Let { name, value, .. } if name == &sv && is_mul_vars(value, &sv, &scale_var))
            {
                return None;
            }
            let Stmt::Let { name: mn_var, value: Expr::Call { name: mfn, args: margs, .. }, .. } = js[3] else {
                return None;
            };
            if mfn != "max"
                || margs.len() != 2
                || !((is_var(&margs[0], m_var) && is_var(&margs[1], &sv))
                    || (is_var(&margs[1], m_var) && is_var(&margs[0], &sv)))
            {
                return None;
            }
            let Stmt::Let { name: alpha_var, value: alpha_e, .. } = js[4] else {
                return None;
            };
            if !is_exp_sub(alpha_e, m_var, mn_var) {
                return None;
            }
            let Stmt::Let { name: p_var, value: p_e, .. } = js[5] else {
                return None;
            };
            if !is_exp_sub(p_e, &sv, mn_var) {
                return None;
            }
            let ok_l = matches!(
                js[6],
                Stmt::Let { name, value: Expr::BinOp { op: BinOp::Add, lhs, rhs, .. }, .. }
                    if name == l_var
                        && ((is_mul_vars(lhs, l_var, alpha_var) && is_var(rhs, p_var))
                            || (is_mul_vars(rhs, l_var, alpha_var) && is_var(lhs, p_var)))
            );
            let ok_m = matches!(js[7], Stmt::Let { name, value, .. } if name == m_var && is_var(value, mn_var));
            if !(ok_l && ok_m) {
                return None;
            }
            // js[8]: `for d in range(0, hd): out[h,i,d] = out[h,i,d] * alpha + p * f32(v[kv_h,j,d])`
            let Stmt::ForRange {
                var: dv,
                start: ds,
                end: de,
                step: dst,
                parallel: false,
                body: db,
                ..
            } = js[8]
            else {
                return None;
            };
            if !matches!(ds, Expr::Int(0, _))
                || dst.is_some_and(|s| s != 1)
                || !(is_dim3_expr(de, &q_buf, 2, &aliases) || is_dim3_expr(de, &out_buf, 2, &aliases))
                || db.len() != 1
            {
                return None;
            }
            let is_o_elem = |e: &Expr| -> bool {
                matches!(
                    e,
                    Expr::Index3D { buf, i0, i1, i2, .. }
                        if buf == &out_buf && is_var(i0, h_var) && is_var(i1, i_var) && is_var(i2, dv)
                )
            };
            let is_v_elem = |e: &Expr| -> bool {
                matches!(
                    unwrap_f32_cast(e),
                    Expr::Index3D { buf, i0, i1, i2, .. }
                        if buf == &v_buf && is_var(i0, kv_h_var) && is_var(i1, j_var) && is_var(i2, dv)
                )
            };
            let ok_o_upd = matches!(
                &db[0],
                Stmt::Index3DAssign {
                    buf,
                    i0,
                    i1,
                    i2,
                    value: Expr::BinOp { op: BinOp::Add, lhs, rhs, .. },
                    ..
                } if buf == &out_buf && is_var(i0, h_var) && is_var(i1, i_var) && is_var(i2, dv)
                    && matches!(lhs.as_ref(), Expr::BinOp { op: BinOp::Mul, lhs: l1, rhs: l2, .. }
                        if (is_o_elem(l1) && is_var(l2, alpha_var)) || (is_o_elem(l2) && is_var(l1, alpha_var)))
                    && matches!(rhs.as_ref(), Expr::BinOp { op: BinOp::Mul, lhs: r1, rhs: r2, .. }
                        if (is_var(r1, p_var) && is_v_elem(r2)) || (is_var(r2, p_var) && is_v_elem(r1)))
            );
            if !ok_o_upd {
                return None;
            }

            // Stmt 6: `inv_l = f32(1.0) / l_i`
            let Stmt::Let { name: inv_v, value: inv_e, .. } = i_stmts[6] else {
                return None;
            };
            if !matches!(inv_e, Expr::BinOp { op: BinOp::Div, lhs, rhs, .. } if is_one_float(lhs) && is_denominator(rhs, l_var))
            {
                return None;
            }
            // Stmt 7: `for d in range(0, hd): out[h, i, d] = out[h, i, d] * inv_l`
            let Stmt::ForRange {
                var: dn,
                start: dns,
                end: dne,
                step: dnst,
                parallel: false,
                body: dnb,
                ..
            } = i_stmts[7]
            else {
                return None;
            };
            if !matches!(dns, Expr::Int(0, _))
                || dnst.is_some_and(|s| s != 1)
                || !(is_dim3_expr(dne, &q_buf, 2, &aliases) || is_dim3_expr(dne, &out_buf, 2, &aliases))
                || dnb.len() != 1
            {
                return None;
            }
            let ok_norm = matches!(
                &dnb[0],
                Stmt::Index3DAssign { buf, i0, i1, i2, value: Expr::BinOp { op: BinOp::Mul, lhs, rhs, .. }, .. }
                    if buf == &out_buf && is_var(i0, h_var) && is_var(i1, i_var) && is_var(i2, dn)
                        && ((matches!(lhs.as_ref(), Expr::Index3D { buf: b, i0: a0, i1: a1, i2: a2, .. }
                                if b == &out_buf && is_var(a0, h_var) && is_var(a1, i_var) && is_var(a2, dn))
                                && is_var(rhs, inv_v))
                            || (matches!(rhs.as_ref(), Expr::Index3D { buf: b, i0: a0, i1: a1, i2: a2, .. }
                                if b == &out_buf && is_var(a0, h_var) && is_var(a1, i_var) && is_var(a2, dn))
                                && is_var(lhs, inv_v)))
            );
            if ok_norm { Some(causal) } else { None }
        };

        if let Some(causal) = try_style_b() {
            return Some(TensorCoreFlashAttnPlan {
                q_buf,
                k_buf,
                v_buf,
                out_buf,
                lse_buf: None,
                kv_groups_var,
                scale_var,
                in_elem,
                out_elem,
                causal,
                ret_is_heads,
            });
        }
    }

    None
}

/// Emits ALL PTX 8.0 entry points for a verified Tensor Core FlashAttention-2 function:
/// 1. `{fname}_fa64`: Hardware Tensor Core FlashAttention-2 for `D = 64` (`24 KiB` SMEM, Q in regs!)
/// 2. `{fname}_fa128`: Hardware Tensor Core FlashAttention-2 for `D = 128` (`48 KiB` SMEM!)
/// 3. `{fname}_fa_fb`: Warp-parallel exact FP32 GPU fallback for arbitrary `D` or unaligned pointers.
pub fn emit_ptx_tensorcore_flashattn(
    out: &mut String,
    func: &Function,
    plan: &TensorCoreFlashAttnPlan,
    compute_regs_fn: fn(&str) -> String,
) {
    emit_ptx_flashattn_tc_dim(out, func, plan, 64, compute_regs_fn);
    emit_ptx_flashattn_tc_dim(out, func, plan, 128, compute_regs_fn);
    emit_ptx_flashattn_gpu_fallback(out, func, plan, compute_regs_fn);
}

fn emit_ptx_flashattn_tc_dim(
    out: &mut String,
    func: &Function,
    plan: &TensorCoreFlashAttnPlan,
    head_dim: usize,
    compute_regs_fn: fn(&str) -> String,
) {
    debug_assert!(head_dim == 64 || head_dim == 128);
    let fname = &func.name;
    let entry_name = format!("{fname}_fa{head_dim}");
    let tile_bytes: usize = 64 * head_dim * 2; // 8192 for D=64, 16384 for D=128
    let smem_total: usize = tile_bytes * 3; // 24576 for D=64, 49152 for D=128
    let row_bytes: usize = head_dim * 2; // 128 for D=64, 256 for D=128
    let row_shift: usize = if head_dim == 64 { 7 } else { 8 };
    let d_shift: usize = if head_dim == 64 { 6 } else { 7 };

    // === Phase 2 Verified Passes Enforced at Compile Time ===
    let swz_tile = synthesize_smem_swizzle(64, head_dim, 2, 8).expect("64xD half swizzle");
    assert!(
        swz_tile.layout.is_bijective() && swz_tile.ldmatrix_x4_max_conflicts == 1,
        "Phase 2 LinearLayout swizzle must be bijective with 0 bank conflicts"
    );
    let smem_specs = vec![
        SmemBufferSpec {
            id: 0,
            name: format!("Q_64x{head_dim}"),
            size_bytes: tile_bytes,
            align_bytes: 256,
            start_op: 0,
            end_op: 7,
        },
        SmemBufferSpec {
            id: 1,
            name: format!("K_64x{head_dim}"),
            size_bytes: tile_bytes,
            align_bytes: 256,
            start_op: 0,
            end_op: 7,
        },
        SmemBufferSpec {
            id: 2,
            name: format!("V_64x{head_dim}"),
            size_bytes: tile_bytes,
            align_bytes: 256,
            start_op: 1,
            end_op: 7,
        },
    ];
    let smem_alloc = allocate_shared_memory(&smem_specs);
    assert!(smem_alloc.verify_non_overlapping(&smem_specs).is_ok());
    assert_eq!(smem_alloc.total_bytes, smem_total);

    let mem_ops = vec![
        SmemAccessOp { op_idx: 0, reads: vec![], writes: vec![0, 1], loop_back_to: None }, // cp.async Q, K[0]
        SmemAccessOp { op_idx: 1, reads: vec![0, 1], writes: vec![2], loop_back_to: None }, // Q@K^T + cp.async V[t]
        SmemAccessOp { op_idx: 2, reads: vec![2], writes: vec![1], loop_back_to: Some(1) }, // P@V[t] + cp.async K[t+1]
    ];
    let membar_plan = solve_minimal_membars(&mem_ops);
    assert!(verify_membars_race_free(&mem_ops, &membar_plan).is_ok());

    let mma_in_ty = if plan.in_elem == ElemTy::BF16 {
        "bf16.bf16"
    } else {
        "f16.f16"
    };
    let pack_ty = if plan.in_elem == ElemTy::BF16 {
        "bf16x2"
    } else {
        "f16x2"
    };
    let out_shift: usize = if plan.out_elem == ElemTy::F32 { 2 } else { 1 };
    let n_d_tiles = head_dim / 8; // 8 for D=64, 16 for D=128
    let n_o_regs = n_d_tiles * 4; // 32 for D=64, 64 for D=128
    let s_base = n_o_regs; // 32 for D=64, 64 for D=128
    let f_scale = s_base + 32;
    let f_m0 = s_base + 33;
    let f_m1 = s_base + 34;
    let f_l0 = s_base + 35;
    let f_l1 = s_base + 36;
    let f_mb0 = s_base + 37;
    let f_mb1 = s_base + 38;
    let f_a0 = s_base + 39;
    let f_a1 = s_base + 40;
    let f_ps0 = s_base + 41;
    let f_ps1 = s_base + 42;
    let f_t0 = s_base + 43;
    let f_t1 = s_base + 44;
    let f_shfl = s_base + 45;

    let mut body = String::with_capacity(32768);
    let causal_str = if plan.causal { "causal" } else { "full" };
    let _ = writeln!(
        &mut body,
        "    // Phase3.5 TensorCore FlashAttention-2: Br=64 Bc=64 D={head_dim} {causal_str} mma.sync.aligned.m16n8k16.row.col.f32.{mma_in_ty}.f32\n\
         \x20   // Phase2 LinearLayout QKV: {}\n\
         \x20   // Phase2 Alloc: {} | Membar: barriers={:?} race_free=true",
        swz_tile.certificate_witness(),
        smem_alloc.certificate_witness(&smem_specs),
        membar_plan.barriers_before
    );

    // Load parameters
    let _ = writeln!(
        &mut body,
        "    ld.param.u64 %rd0, [p_q];\n\
         \x20   ld.param.u64 %rd1, [p_k];\n\
         \x20   ld.param.u64 %rd2, [p_v];\n\
         \x20   ld.param.u64 %rd3, [p_out];\n\
         \x20   ld.param.u64 %rd4, [p_sq];\n\
         \x20   ld.param.u64 %rd5, [p_sk];\n\
         \x20   ld.param.u64 %rd22, [p_kvg];\n\
         \x20   ld.param.f32 %f{f_scale}, [p_scale];\n\
         \x20   mul.f32 %f{f_scale}, %f{f_scale}, 0f3FB8AA3B; // scale * log2(e)"
    );

    // Thread / warp / head geometry (128 threads = 4 warps x 16 Q-rows/warp)
    // For causal attention, reverse `q_tile = (nctaid.x - 1) - ctaid.x` so the longest causal CTAs
    // launch first and short CTAs backfill the tail wave (FlashAttention-2 wave-balance optimization!).
    let causal_rev_ptx = if plan.causal {
        "    mov.u32 %r7, %nctaid.x;\n\
         \x20   sub.u32 %r5, %r7, %r5;\n\
         \x20   sub.u32 %r5, %r5, 1;             // reverse q_tile for causal wave balance\n"
    } else {
        ""
    };
    let _ = writeln!(
        &mut body,
        "    mov.u32 %r0, %tid.x;\n\
         \x20   and.b32 %r1, %r0, 31;            // lane (0..31)\n\
         \x20   shr.u32 %r2, %r0, 5;             // warp_id (0..3)\n\
         \x20   shr.u32 %r3, %r1, 2;             // group (0..7)\n\
         \x20   and.b32 %r4, %r1, 3;             // tid_in_grp (0..3)\n\
         \x20   mov.u32 %r5, %ctaid.x;           // q_tile\n\
         {causal_rev_ptx}\
         \x20   mov.u32 %r6, %ctaid.y;           // h\n\
         \x20   cvt.u64.u32 %rd23, %r6;          // h_64\n\
         \x20   div.u64 %rd24, %rd23, %rd22;     // kv_h = h / kv_groups\n\
         \x20   // Advance Q/K/V/Out base pointers to head `h` / `kv_h`\n\
         \x20   mul.lo.u64 %rd25, %rd23, %rd4;   // h * Sq\n\
         \x20   shl.b64 %rd26, %rd25, {};        // h * Sq * D * 2B\n\
         \x20   add.u64 %rd0, %rd0, %rd26;       // q_head\n\
         \x20   shl.b64 %rd26, %rd25, {};        // h * Sq * D * out_bytes\n\
         \x20   add.u64 %rd3, %rd3, %rd26;       // out_head\n\
         \x20   mul.lo.u64 %rd25, %rd24, %rd5;   // kv_h * Sk\n\
         \x20   shl.b64 %rd26, %rd25, {};        // kv_h * Sk * D * 2B\n\
         \x20   add.u64 %rd1, %rd1, %rd26;       // k_head\n\
         \x20   add.u64 %rd2, %rd2, %rd26;       // v_head\n\
         \x20   shl.b32 %r8, %r5, 6;\n\
         \x20   cvt.u64.u32 %rd6, %r8;           // q_block_base = q_tile * 64\n\
         \x20   mov.u64 %rd7, fa_smem;\n\
         \x20   add.u64 %rd8, %rd7, {tile_bytes};           // smem_k\n\
         \x20   add.u64 %rd9, %rd7, {};                     // smem_v\n\
         \x20   // Global Q-rows owned by this thread (`g_q0`, `g_q1`) and lane K-col offset (`tid_in_grp*2`)\n\
         \x20   shl.b32 %r9, %r2, 4;\n\
         \x20   add.u32 %r9, %r9, %r3;\n\
         \x20   cvt.u64.u32 %rd19, %r9;\n\
         \x20   add.u64 %rd19, %rd6, %rd19;      // g_q0\n\
         \x20   add.u64 %rd20, %rd19, 8;         // g_q1\n\
         \x20   shl.b32 %r10, %r4, 1;\n\
         \x20   cvt.u64.u32 %rd21, %r10;         // k_col_lane = tid_in_grp * 2",
        d_shift + 1,
        d_shift + out_shift,
        d_shift + 1,
        tile_bytes * 2
    );

    // Initialize O accumulators to 0.0, m0=m1=-inf (0fFF800000), l0=l1=0.0
    for i in 0..n_o_regs {
        let _ = writeln!(&mut body, "    mov.f32 %f{i}, 0f00000000;");
    }
    let _ = writeln!(
        &mut body,
        "    mov.f32 %f{f_m0}, 0fFF800000;    // -inf\n\
         \x20   mov.f32 %f{f_m1}, 0fFF800000;\n\
         \x20   mov.f32 %f{f_l0}, 0f00000000;\n\
         \x20   mov.f32 %f{f_l1}, 0f00000000;"
    );

    // Precompute `cp.async` base offsets (`%rd10` = smem_cp_off, `%rd11` = g_cp_off_bytes, `%rd12` = row0_64)
    let (cp_iters, cp_row_step): (usize, usize) = if head_dim == 64 { (4, 16) } else { (8, 8) };
    if head_dim == 64 {
        // row0 = tid >> 3 (0..15), cvec = tid & 7 (0..7), phys = cvec ^ (row0 & 7)
        let _ = writeln!(
            &mut body,
            "    shr.u32 %r11, %r0, 3;            // row0 (0..15)\n\
             \x20   and.b32 %r12, %r0, 7;            // cvec (0..7)\n\
             \x20   and.b32 %r13, %r11, 7;\n\
             \x20   xor.b32 %r14, %r12, %r13;        // phys_cvec\n\
             \x20   shl.b32 %r15, %r11, 7;\n\
             \x20   shl.b32 %r16, %r14, 4;\n\
             \x20   or.b32 %r15, %r15, %r16;\n\
             \x20   cvt.u64.u32 %rd10, %r15;         // smem_cp_off\n\
             \x20   shl.b32 %r15, %r11, 7;\n\
             \x20   shl.b32 %r16, %r12, 4;\n\
             \x20   or.b32 %r15, %r15, %r16;\n\
             \x20   cvt.u64.u32 %rd11, %r15;         // g_cp_off_bytes\n\
             \x20   cvt.u64.u32 %rd12, %r11;         // row0_64"
        );
    } else {
        // D=128: row0 = tid >> 4 (0..7), cvec = tid & 15 (0..15), phys = cvec ^ (row0 & 7)
        let _ = writeln!(
            &mut body,
            "    shr.u32 %r11, %r0, 4;            // row0 (0..7)\n\
             \x20   and.b32 %r12, %r0, 15;           // cvec (0..15)\n\
             \x20   and.b32 %r13, %r11, 7;\n\
             \x20   xor.b32 %r14, %r12, %r13;        // phys_cvec\n\
             \x20   shl.b32 %r15, %r11, 8;\n\
             \x20   shl.b32 %r16, %r14, 4;\n\
             \x20   or.b32 %r15, %r15, %r16;\n\
             \x20   cvt.u64.u32 %rd10, %r15;         // smem_cp_off\n\
             \x20   shl.b32 %r15, %r11, 8;\n\
             \x20   shl.b32 %r16, %r12, 4;\n\
             \x20   or.b32 %r15, %r15, %r16;\n\
             \x20   cvt.u64.u32 %rd11, %r15;         // g_cp_off_bytes\n\
             \x20   cvt.u64.u32 %rd12, %r11;         // row0_64"
        );
    }

    // Precompute warp `ldmatrix` base addresses (`%rd13` Q, `%rd14` K, `%rd15` V)
    // Q: row = warp_id*16 + (lane & 15), cvec = (lane >> 4) & 1, phys = cvec ^ (row & 7)
    // K: row = (lane & 7) + ((lane >> 1) & 8), cvec = (lane >> 3) & 1, phys = cvec ^ (row & 7)
    // V (trans): k_row = lane & 15, dvec = (lane >> 4) & 1, phys = dvec ^ (k_row & 7)
    let _ = writeln!(
        &mut body,
        "    shl.b32 %r17, %r2, 4;\n\
         \x20   and.b32 %r18, %r1, 15;\n\
         \x20   add.u32 %r17, %r17, %r18;        // q_ld_row\n\
         \x20   shr.u32 %r19, %r1, 4; and.b32 %r19, %r19, 1;\n\
         \x20   and.b32 %r20, %r17, 7; xor.b32 %r21, %r19, %r20;\n\
         \x20   shl.b32 %r22, %r17, {row_shift}; shl.b32 %r23, %r21, 4; or.b32 %r22, %r22, %r23;\n\
         \x20   cvt.u64.u32 %rd13, %r22; add.u64 %rd13, %rd7, %rd13; // smem_q_ld0\n\
         \x20   and.b32 %r17, %r1, 7; shr.u32 %r18, %r1, 1; and.b32 %r18, %r18, 8; add.u32 %r17, %r17, %r18;\n\
         \x20   shr.u32 %r19, %r1, 3; and.b32 %r19, %r19, 1;\n\
         \x20   and.b32 %r20, %r17, 7; xor.b32 %r21, %r19, %r20;\n\
         \x20   shl.b32 %r22, %r17, {row_shift}; shl.b32 %r23, %r21, 4; or.b32 %r22, %r22, %r23;\n\
         \x20   cvt.u64.u32 %rd14, %r22; add.u64 %rd14, %rd8, %rd14; // smem_k_ld0\n\
         \x20   and.b32 %r17, %r1, 15;           // v_k_row\n\
         \x20   shr.u32 %r19, %r1, 4; and.b32 %r19, %r19, 1;\n\
         \x20   and.b32 %r20, %r17, 7; xor.b32 %r21, %r19, %r20;\n\
         \x20   shl.b32 %r22, %r17, {row_shift}; shl.b32 %r23, %r21, 4; or.b32 %r22, %r22, %r23;\n\
         \x20   cvt.u64.u32 %rd15, %r22; add.u64 %rd15, %rd9, %rd15; // smem_v_ld0"
    );

    // Helper: emit `cp.async` of a `64 x head_dim` tile from `g_base_reg` (at row `tile_row_reg`,
    // bounded by `max_rows_reg`) into `s_base_reg`.
    let emit_cp_qkv_tile = |body: &mut String,
                            g_base_reg: &str,
                            tile_row_reg: &str,
                            max_rows_reg: &str,
                            s_base_reg: &str| {
        let _ = writeln!(
            body,
            "    add.u64 %rd27, {tile_row_reg}, %rd12;         // cur_row\n\
             \x20   shl.b64 %rd28, {tile_row_reg}, {row_shift};\n\
             \x20   add.u64 %rd28, {g_base_reg}, %rd28;\n\
             \x20   add.u64 %rd28, %rd28, %rd11;                  // cur_gptr\n\
             \x20   add.u64 %rd29, {s_base_reg}, %rd10;           // cur_sptr"
        );
        for j in 0..cp_iters {
            let _ = writeln!(
                body,
                "    setp.lt.u64 %p0, %rd27, {max_rows_reg};\n\
                 \x20   selp.u32 %r28, 16, 0, %p0;\n\
                 \x20   selp.u64 %rd30, %rd28, {g_base_reg}, %p0;\n\
                 \x20   cp.async.cg.shared.global [%rd29], [%rd30], 16, %r28;"
            );
            if j + 1 < cp_iters {
                let _ = writeln!(
                    body,
                    "    add.u64 %rd27, %rd27, {cp_row_step};\n\
                     \x20   add.u64 %rd28, %rd28, 2048;\n\
                     \x20   add.u64 %rd29, %rd29, 2048;"
                );
            }
        }
    };

    // Compute `n_kv_tiles` (`%rd16`):
    // Causal: `kv_limit = min(q_block_base + 64, Sk)`, `n_kv_tiles = (kv_limit + 63) >> 6`.
    // Full:   `n_kv_tiles = (Sk + 63) >> 6`.
    if plan.causal {
        let _ = writeln!(
            &mut body,
            "    add.u64 %rd25, %rd6, 64;\n\
             \x20   min.u64 %rd25, %rd25, %rd5;\n\
             \x20   add.u64 %rd16, %rd25, 63; shr.u64 %rd16, %rd16, 6; // n_kv_tiles (causal)"
        );
    } else {
        let _ = writeln!(
            &mut body,
            "    add.u64 %rd16, %rd5, 63; shr.u64 %rd16, %rd16, 6; // n_kv_tiles (full)"
        );
    }

    // === Prologue: cp.async Q + cp.async K[0] ===
    emit_cp_qkv_tile(&mut body, "%rd0", "%rd6", "%rd4", "%rd7");
    let _ = writeln!(&mut body, "    mov.u64 %rd18, 0;");
    emit_cp_qkv_tile(&mut body, "%rd1", "%rd18", "%rd5", "%rd8");
    let _ = writeln!(
        &mut body,
        "    cp.async.commit_group;\n\
         \x20   cp.async.wait_group 0;\n\
         \x20   bar.sync 0;"
    );

    // For D=64, preload ALL 4 Q k-subtiles (`16x64`) into warp registers `%r48..%r63` ONCE!
    if head_dim == 64 {
        for ks in 0..4 {
            let r = 48 + ks * 4;
            if ks == 0 {
                let _ = writeln!(
                    &mut body,
                    "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r{}, %r{}, %r{}, %r{}}}, [%rd13];",
                    r, r + 1, r + 2, r + 3
                );
            } else {
                let xoff = ks * 32;
                let _ = writeln!(
                    &mut body,
                    "    xor.b64 %rd31, %rd13, {xoff};\n\
                     \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r{}, %r{}, %r{}, %r{}}}, [%rd31];",
                    r, r + 1, r + 2, r + 3
                );
            }
        }
    }

    // === Main Pipelined KV Loop (`t = 0 .. n_kv_tiles - 1`) ===
    let _ = writeln!(
        &mut body,
        "    mov.u64 %rd17, 0;                // t\n\
         L_FA_KVLOOP:\n\
         \x20   setp.ge.u64 %p1, %rd17, %rd16;\n\
         \x20   @%p1 bra L_FA_DONE;\n\
         \x20   shl.b64 %rd18, %rd17, 6;         // k_block_base = t * 64\n\
         \x20   // 1. Prefetch V[t] into smem_v (overlaps 100% with S = Q @ K[t]^T!)"
    );
    emit_cp_qkv_tile(&mut body, "%rd2", "%rd18", "%rd5", "%rd9");
    let _ = writeln!(&mut body, "    cp.async.commit_group;");

    // 2. Compute `S[16x64] = Q[16xD] @ K[64xD]^T` into `%f{s_base}..%f{s_base+31}`
    for i in 0..32 {
        let _ = writeln!(&mut body, "    mov.f32 %f{}, 0f00000000;", s_base + i);
    }
    let k_row16_bytes = 16 * row_bytes; // 2048 for D=64, 4096 for D=128
    let n_ks = head_dim / 16; // 4 for D=64, 8 for D=128
    for ks in 0..n_ks {
        let xoff = ks * 32;
        let q_reg_base = if head_dim == 64 {
            48 + ks * 4
        } else {
            if ks == 0 {
                let _ = writeln!(
                    &mut body,
                    "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r32, %r33, %r34, %r35}}, [%rd13];"
                );
            } else {
                let _ = writeln!(
                    &mut body,
                    "    xor.b64 %rd31, %rd13, {xoff};\n\
                     \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r32, %r33, %r34, %r35}}, [%rd31];"
                );
            }
            32
        };
        if ks == 0 {
            let _ = writeln!(&mut body, "    mov.u64 %rd32, %rd14;");
        } else {
            let _ = writeln!(&mut body, "    xor.b64 %rd32, %rd14, {xoff};");
        }
        // Ping-pong 4 pairs of 16 K-rows (8 N-tiles total) in `%r40..%r43` and `%r44..%r47`
        let _ = writeln!(
            &mut body,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r40, %r41, %r42, %r43}}, [%rd32];"
        );
        for np in 0..4 {
            let b_cur = if np % 2 == 0 { 40 } else { 44 };
            let b_nxt = if np % 2 == 0 { 44 } else { 40 };
            if np + 1 < 4 {
                let off = (np + 1) * k_row16_bytes;
                let _ = writeln!(
                    &mut body,
                    "    add.u64 %rd33, %rd32, {off};\n\
                     \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r{}, %r{}, %r{}, %r{}}}, [%rd33];",
                    b_nxt, b_nxt + 1, b_nxt + 2, b_nxt + 3
                );
            }
            for sub in 0..2 {
                let ni = np * 2 + sub;
                let d0 = s_base + ni * 4;
                let b0 = b_cur + sub * 2;
                let _ = writeln!(
                    &mut body,
                    "    mma.sync.aligned.m16n8k16.row.col.f32.{mma_in_ty}.f32 {{%f{}, %f{}, %f{}, %f{}}}, {{%r{}, %r{}, %r{}, %r{}}}, {{%r{}, %r{}}}, {{%f{}, %f{}, %f{}, %f{}}};",
                    d0, d0 + 1, d0 + 2, d0 + 3,
                    q_reg_base, q_reg_base + 1, q_reg_base + 2, q_reg_base + 3,
                    b0, b0 + 1,
                    d0, d0 + 1, d0 + 2, d0 + 3
                );
            }
        }
    }

    // 3. Wait for V[t] to land in smem_v and barrier before overwriting smem_k with K[t+1]
    let _ = writeln!(
        &mut body,
        "    cp.async.wait_group 0;\n\
         \x20   bar.sync 0;\n\
         \x20   // 4. Prefetch K[t+1] into smem_k (overlaps 100% with Softmax + P @ V[t]!)\n\
         \x20   add.u64 %rd34, %rd17, 1;\n\
         \x20   setp.ge.u64 %p2, %rd34, %rd16;\n\
         \x20   @%p2 bra L_FA_NO_KPF;\n\
         \x20   shl.b64 %rd35, %rd34, 6;"
    );
    emit_cp_qkv_tile(&mut body, "%rd1", "%rd35", "%rd5", "%rd8");
    let _ = writeln!(
        &mut body,
        "L_FA_NO_KPF:\n\
         \x20   cp.async.commit_group;"
    );

    // 5. Scale `S` by `scale * log2(e)`, apply boundary (+ causal) mask `-inf` ONLY on boundary/diagonal tiles,
    //    and compute Warp Online Softmax!
    let _ = writeln!(
        &mut body,
        "    // 5. Scale + Fast-Path Interior / Masked Boundary + Warp Online Softmax\n\
         \x20   mov.f32 %f{f_mb0}, 0fFF800000;\n\
         \x20   mov.f32 %f{f_mb1}, 0fFF800000;\n\
         \x20   add.u64 %rd37, %rd18, 64;\n\
         \x20   setp.le.u64 %p11, %rd37, %rd5;   // k_block_base + 64 <= Sk (no Sk boundary)"
    );
    if plan.causal {
        let _ = writeln!(
            &mut body,
            "    setp.le.u64 %p12, %rd37, %rd6;   // k_block_base + 64 <= q_block_base (strictly below diagonal!)\n\
             \x20   and.pred %p11, %p11, %p12;"
        );
    }
    let _ = writeln!(&mut body, "    @!%p11 bra L_FA_MASKED;");
    // Fast unmasked interior path: scale + max ONLY (saves 100+ mask instructions per interior KV block!)
    for ni in 0..8 {
        let d0 = s_base + ni * 4;
        let _ = writeln!(
            &mut body,
            "    mul.f32 %f{}, %f{}, %f{f_scale}; max.f32 %f{f_mb0}, %f{f_mb0}, %f{};\n\
             \x20   mul.f32 %f{}, %f{}, %f{f_scale}; max.f32 %f{f_mb0}, %f{f_mb0}, %f{};\n\
             \x20   mul.f32 %f{}, %f{}, %f{f_scale}; max.f32 %f{f_mb1}, %f{f_mb1}, %f{};\n\
             \x20   mul.f32 %f{}, %f{}, %f{f_scale}; max.f32 %f{f_mb1}, %f{f_mb1}, %f{};",
            d0, d0, d0,
            d0 + 1, d0 + 1, d0 + 1,
            d0 + 2, d0 + 2, d0 + 2,
            d0 + 3, d0 + 3, d0 + 3
        );
    }
    let _ = writeln!(
        &mut body,
        "    bra L_FA_MASK_DONE;\n\
         L_FA_MASKED:\n\
         \x20   add.u64 %rd36, %rd18, %rd21;     // k_col0 = k_block_base + tid_in_grp*2"
    );
    for ni in 0..8 {
        let d0 = s_base + ni * 4;
        let col_off0 = ni * 8;
        let col_off1 = col_off0 + 1;
        let _ = writeln!(
            &mut body,
            "    mul.f32 %f{}, %f{}, %f{f_scale};\n\
             \x20   mul.f32 %f{}, %f{}, %f{f_scale};\n\
             \x20   mul.f32 %f{}, %f{}, %f{f_scale};\n\
             \x20   mul.f32 %f{}, %f{}, %f{f_scale};\n\
             \x20   add.u64 %rd37, %rd36, {col_off0};\n\
             \x20   add.u64 %rd38, %rd36, {col_off1};\n\
             \x20   setp.lt.u64 %p3, %rd37, %rd5;\n\
             \x20   setp.lt.u64 %p4, %rd38, %rd5;",
            d0, d0,
            d0 + 1, d0 + 1,
            d0 + 2, d0 + 2,
            d0 + 3, d0 + 3
        );
        if plan.causal {
            let _ = writeln!(
                &mut body,
                "    setp.le.u64 %p5, %rd37, %rd19; and.pred %p5, %p5, %p3;\n\
                 \x20   setp.le.u64 %p6, %rd38, %rd19; and.pred %p6, %p6, %p4;\n\
                 \x20   setp.le.u64 %p7, %rd37, %rd20; and.pred %p7, %p7, %p3;\n\
                 \x20   setp.le.u64 %p8, %rd38, %rd20; and.pred %p8, %p8, %p4;\n\
                 \x20   selp.f32 %f{}, %f{}, 0fFF800000, %p5;\n\
                 \x20   selp.f32 %f{}, %f{}, 0fFF800000, %p6;\n\
                 \x20   selp.f32 %f{}, %f{}, 0fFF800000, %p7;\n\
                 \x20   selp.f32 %f{}, %f{}, 0fFF800000, %p8;",
                d0, d0,
                d0 + 1, d0 + 1,
                d0 + 2, d0 + 2,
                d0 + 3, d0 + 3
            );
        } else {
            let _ = writeln!(
                &mut body,
                "    selp.f32 %f{}, %f{}, 0fFF800000, %p3;\n\
                 \x20   selp.f32 %f{}, %f{}, 0fFF800000, %p4;\n\
                 \x20   selp.f32 %f{}, %f{}, 0fFF800000, %p3;\n\
                 \x20   selp.f32 %f{}, %f{}, 0fFF800000, %p4;",
                d0, d0,
                d0 + 1, d0 + 1,
                d0 + 2, d0 + 2,
                d0 + 3, d0 + 3
            );
        }
        let _ = writeln!(
            &mut body,
            "    max.f32 %f{f_mb0}, %f{f_mb0}, %f{};\n\
             \x20   max.f32 %f{f_mb0}, %f{f_mb0}, %f{};\n\
             \x20   max.f32 %f{f_mb1}, %f{f_mb1}, %f{};\n\
             \x20   max.f32 %f{f_mb1}, %f{f_mb1}, %f{};",
            d0, d0 + 1, d0 + 2, d0 + 3
        );
    }
    let _ = writeln!(&mut body, "L_FA_MASK_DONE:");

    // 4-thread butterfly max reduce (`off = 2`, `off = 1`) for row 0 and row 1
    let neg_1e30_hex = format!("0f{:08X}", (-1.0e30_f32).to_bits());
    let _ = writeln!(
        &mut body,
        "    shfl.sync.bfly.b32 %f{f_shfl}, %f{f_mb0}, 2, 31, 0xffffffff; max.f32 %f{f_mb0}, %f{f_mb0}, %f{f_shfl};\n\
         \x20   shfl.sync.bfly.b32 %f{f_shfl}, %f{f_mb0}, 1, 31, 0xffffffff; max.f32 %f{f_mb0}, %f{f_mb0}, %f{f_shfl};\n\
         \x20   shfl.sync.bfly.b32 %f{f_shfl}, %f{f_mb1}, 2, 31, 0xffffffff; max.f32 %f{f_mb1}, %f{f_mb1}, %f{f_shfl};\n\
         \x20   shfl.sync.bfly.b32 %f{f_shfl}, %f{f_mb1}, 1, 31, 0xffffffff; max.f32 %f{f_mb1}, %f{f_mb1}, %f{f_shfl};\n\
         \x20   // Branchless NaN-free m_new, m_safe, alpha = ex2(m_old - m_safe)\n\
         \x20   max.f32 %f{f_mb0}, %f{f_m0}, %f{f_mb0};\n\
         \x20   max.f32 %f{f_mb1}, %f{f_m1}, %f{f_mb1};\n\
         \x20   max.f32 %f{f_t0}, %f{f_mb0}, {neg_1e30_hex};\n\
         \x20   max.f32 %f{f_t1}, %f{f_mb1}, {neg_1e30_hex};\n\
         \x20   sub.f32 %f{f_a0}, %f{f_m0}, %f{f_t0}; ex2.approx.f32 %f{f_a0}, %f{f_a0};\n\
         \x20   sub.f32 %f{f_a1}, %f{f_m1}, %f{f_t1}; ex2.approx.f32 %f{f_a1}, %f{f_a1};\n\
         \x20   mov.f32 %f{f_m0}, %f{f_mb0};\n\
         \x20   mov.f32 %f{f_m1}, %f{f_mb1};"
    );

    // Rescale running O accumulators by `alpha0` (row 0) and `alpha1` (row 1)
    for di in 0..n_d_tiles {
        let o0 = di * 4;
        let _ = writeln!(
            &mut body,
            "    mul.f32 %f{}, %f{}, %f{f_a0}; mul.f32 %f{}, %f{}, %f{f_a0};\n\
             \x20   mul.f32 %f{}, %f{}, %f{f_a1}; mul.f32 %f{}, %f{}, %f{f_a1};",
            o0, o0, o0 + 1, o0 + 1, o0 + 2, o0 + 2, o0 + 3, o0 + 3
        );
    }

    // Exponentiate `P = ex2(S - m_safe)` in-place and accumulate `p_sum0, p_sum1`
    let _ = writeln!(
        &mut body,
        "    mov.f32 %f{f_ps0}, 0f00000000;\n\
         \x20   mov.f32 %f{f_ps1}, 0f00000000;"
    );
    for ni in 0..8 {
        let d0 = s_base + ni * 4;
        let _ = writeln!(
            &mut body,
            "    sub.f32 %f{}, %f{}, %f{f_t0}; ex2.approx.f32 %f{}, %f{}; add.f32 %f{f_ps0}, %f{f_ps0}, %f{};\n\
             \x20   sub.f32 %f{}, %f{}, %f{f_t0}; ex2.approx.f32 %f{}, %f{}; add.f32 %f{f_ps0}, %f{f_ps0}, %f{};\n\
             \x20   sub.f32 %f{}, %f{}, %f{f_t1}; ex2.approx.f32 %f{}, %f{}; add.f32 %f{f_ps1}, %f{f_ps1}, %f{};\n\
             \x20   sub.f32 %f{}, %f{}, %f{f_t1}; ex2.approx.f32 %f{}, %f{}; add.f32 %f{f_ps1}, %f{f_ps1}, %f{};",
            d0, d0, d0, d0, d0,
            d0 + 1, d0 + 1, d0 + 1, d0 + 1, d0 + 1,
            d0 + 2, d0 + 2, d0 + 2, d0 + 2, d0 + 2,
            d0 + 3, d0 + 3, d0 + 3, d0 + 3, d0 + 3
        );
    }
    let _ = writeln!(
        &mut body,
        "    shfl.sync.bfly.b32 %f{f_shfl}, %f{f_ps0}, 2, 31, 0xffffffff; add.f32 %f{f_ps0}, %f{f_ps0}, %f{f_shfl};\n\
         \x20   shfl.sync.bfly.b32 %f{f_shfl}, %f{f_ps0}, 1, 31, 0xffffffff; add.f32 %f{f_ps0}, %f{f_ps0}, %f{f_shfl};\n\
         \x20   shfl.sync.bfly.b32 %f{f_shfl}, %f{f_ps1}, 2, 31, 0xffffffff; add.f32 %f{f_ps1}, %f{f_ps1}, %f{f_shfl};\n\
         \x20   shfl.sync.bfly.b32 %f{f_shfl}, %f{f_ps1}, 1, 31, 0xffffffff; add.f32 %f{f_ps1}, %f{f_ps1}, %f{f_shfl};\n\
         \x20   fma.rn.f32 %f{f_l0}, %f{f_l0}, %f{f_a0}, %f{f_ps0};\n\
         \x20   fma.rn.f32 %f{f_l1}, %f{f_l1}, %f{f_a1}, %f{f_ps1};"
    );

    // 6. Compute `O[16xD] += P[16x64] @ V[64xD]` directly in registers (ZERO SMEM round-trip for P!)
    let n_dp = head_dim / 16; // 4 for D=64, 8 for D=128
    for ks in 0..4 {
        let p0 = s_base + (ks * 2) * 4;
        let p4 = s_base + (ks * 2 + 1) * 4;
        // Direct in-register pack of 16x16 P-tile into MMA A fragment `{%r32, %r33, %r34, %r35}`!
        let _ = writeln!(
            &mut body,
            "    cvt.rn.{pack_ty}.f32 %r32, %f{}, %f{};\n\
             \x20   cvt.rn.{pack_ty}.f32 %r33, %f{}, %f{};\n\
             \x20   cvt.rn.{pack_ty}.f32 %r34, %f{}, %f{};\n\
             \x20   cvt.rn.{pack_ty}.f32 %r35, %f{}, %f{};",
            p0 + 1, p0,
            p0 + 3, p0 + 2,
            p4 + 1, p4,
            p4 + 3, p4 + 2
        );
        let k_byte_off = ks * k_row16_bytes;
        if ks == 0 {
            let _ = writeln!(&mut body, "    mov.u64 %rd32, %rd15;");
        } else {
            let _ = writeln!(&mut body, "    add.u64 %rd32, %rd15, {k_byte_off};");
        }
        // Ping-pong `ldmatrix.x4.trans` over `dp = 0..n_dp` (each loads 2 N-tiles = 16 D-cols!)
        let _ = writeln!(
            &mut body,
            "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%r40, %r41, %r42, %r43}}, [%rd32];"
        );
        for dp in 0..n_dp {
            let b_cur = if dp % 2 == 0 { 40 } else { 44 };
            let b_nxt = if dp % 2 == 0 { 44 } else { 40 };
            if dp + 1 < n_dp {
                let dxor = (dp + 1) * 32;
                let _ = writeln!(
                    &mut body,
                    "    xor.b64 %rd33, %rd32, {dxor};\n\
                     \x20   ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%r{}, %r{}, %r{}, %r{}}}, [%rd33];",
                    b_nxt, b_nxt + 1, b_nxt + 2, b_nxt + 3
                );
            }
            for sub in 0..2 {
                let di = dp * 2 + sub;
                let o0 = di * 4;
                let b0 = b_cur + sub * 2;
                let _ = writeln!(
                    &mut body,
                    "    mma.sync.aligned.m16n8k16.row.col.f32.{mma_in_ty}.f32 {{%f{}, %f{}, %f{}, %f{}}}, {{%r32, %r33, %r34, %r35}}, {{%r{}, %r{}}}, {{%f{}, %f{}, %f{}, %f{}}};",
                    o0, o0 + 1, o0 + 2, o0 + 3,
                    b0, b0 + 1,
                    o0, o0 + 1, o0 + 2, o0 + 3
                );
            }
        }
    }

    // 7. Wait for K[t+1] prefetch and sync before next iteration overwrites smem_v!
    let _ = writeln!(
        &mut body,
        "    cp.async.wait_group 0;\n\
         \x20   bar.sync 0;\n\
         \x20   add.u64 %rd17, %rd17, 1;\n\
         \x20   bra L_FA_KVLOOP;\n\
         L_FA_DONE:"
    );

    // 8. Optional Natural-Log LSE Store (`lse[h, q] = (m_log2 + log2(l)) * ln(2)`) + Final Normalization!
    let _ = writeln!(
        &mut body,
        "    setp.lt.u64 %p9, %rd19, %rd4;    // g_q0 < Sq\n\
         \x20   setp.lt.u64 %p10, %rd20, %rd4;   // g_q1 < Sq"
    );
    if plan.lse_buf.is_some() {
        let _ = writeln!(
            &mut body,
            "    setp.eq.u32 %p13, %r4, 0;        // tid_in_grp == 0\n\
             \x20   and.pred %p14, %p9, %p13;\n\
             \x20   and.pred %p15, %p10, %p13;\n\
             \x20   lg2.approx.f32 %f{f_t0}, %f{f_l0}; add.f32 %f{f_t0}, %f{f_m0}, %f{f_t0}; mul.f32 %f{f_t0}, %f{f_t0}, 0f3F317218;\n\
             \x20   lg2.approx.f32 %f{f_t1}, %f{f_l1}; add.f32 %f{f_t1}, %f{f_m1}, %f{f_t1}; mul.f32 %f{f_t1}, %f{f_t1}, 0f3F317218;\n\
             \x20   ld.param.u64 %rd37, [p_lse];\n\
             \x20   cvt.u64.u32 %rd38, %r6;          // h\n\
             \x20   mad.lo.u64 %rd39, %rd38, %rd4, %rd19; shl.b64 %rd39, %rd39, 2; add.u64 %rd39, %rd37, %rd39;\n\
             \x20   @%p14 st.global.f32 [%rd39], %f{f_t0};\n\
             \x20   mad.lo.u64 %rd39, %rd38, %rd4, %rd20; shl.b64 %rd39, %rd39, 2; add.u64 %rd39, %rd37, %rd39;\n\
             \x20   @%p15 st.global.f32 [%rd39], %f{f_t1};"
        );
    }
    let _ = writeln!(
        &mut body,
        "    rcp.approx.f32 %f{f_l0}, %f{f_l0};\n\
         \x20   rcp.approx.f32 %f{f_l1}, %f{f_l1};\n\
         \x20   shl.b64 %rd37, %rd19, {};        // g_q0 * D * out_bytes\n\
         \x20   shl.b64 %rd38, %rd20, {};        // g_q1 * D * out_bytes\n\
         \x20   shl.b64 %rd39, %rd21, {out_shift}; // (tid_in_grp*2) * out_bytes\n\
         \x20   add.u64 %rd37, %rd3, %rd37; add.u64 %rd37, %rd37, %rd39;\n\
         \x20   add.u64 %rd38, %rd3, %rd38; add.u64 %rd38, %rd38, %rd39;",
        d_shift + out_shift,
        d_shift + out_shift
    );
    for di in 0..n_d_tiles {
        let o0 = di * 4;
        let col_bytes = (di * 8) << out_shift;
        let _ = writeln!(
            &mut body,
            "    mul.f32 %f{}, %f{}, %f{f_l0}; mul.f32 %f{}, %f{}, %f{f_l0};\n\
             \x20   mul.f32 %f{}, %f{}, %f{f_l1}; mul.f32 %f{}, %f{}, %f{f_l1};",
            o0, o0, o0 + 1, o0 + 1, o0 + 2, o0 + 2, o0 + 3, o0 + 3
        );
        match plan.out_elem {
            ElemTy::F32 => {
                let _ = writeln!(
                    &mut body,
                    "    @%p9  st.global.v2.f32 [%rd37+{col_bytes}], {{%f{}, %f{}}};\n\
                     \x20   @%p10 st.global.v2.f32 [%rd38+{col_bytes}], {{%f{}, %f{}}};",
                    o0, o0 + 1, o0 + 2, o0 + 3
                );
            }
            ElemTy::BF16 => {
                let _ = writeln!(
                    &mut body,
                    "    cvt.rn.bf16x2.f32 %r29, %f{}, %f{};\n\
                     \x20   cvt.rn.bf16x2.f32 %r30, %f{}, %f{};\n\
                     \x20   @%p9  st.global.u32 [%rd37+{col_bytes}], %r29;\n\
                     \x20   @%p10 st.global.u32 [%rd38+{col_bytes}], %r30;",
                    o0 + 1, o0, o0 + 3, o0 + 2
                );
            }
            ElemTy::F16 => {
                let _ = writeln!(
                    &mut body,
                    "    cvt.rn.f16x2.f32 %r29, %f{}, %f{};\n\
                     \x20   cvt.rn.f16x2.f32 %r30, %f{}, %f{};\n\
                     \x20   @%p9  st.global.u32 [%rd37+{col_bytes}], %r29;\n\
                     \x20   @%p10 st.global.u32 [%rd38+{col_bytes}], %r30;",
                    o0 + 1, o0, o0 + 3, o0 + 2
                );
            }
            _ => unreachable!(),
        }
    }
    let _ = writeln!(&mut body, "    ret;");

    let regs = compute_regs_fn(&body);
    let lse_param = if plan.lse_buf.is_some() {
        "\n    .param .u64 p_lse,"
    } else {
        ""
    };
    let _ = writeln!(
        out,
        ".visible .entry {entry_name}(\n\
         \x20   .param .u64 p_q,\n\
         \x20   .param .u64 p_k,\n\
         \x20   .param .u64 p_v,\n\
         \x20   .param .u64 p_out,{lse_param}\n\
         \x20   .param .u64 p_sq,\n\
         \x20   .param .u64 p_sk,\n\
         \x20   .param .u64 p_kvg,\n\
         \x20   .param .f32 p_scale\n\
         ) {{\n\
         \x20   .shared .align 256 .b8 fa_smem[{smem_total}];"
    );
    out.push_str(&regs);
    out.push_str(&body);
    let _ = writeln!(out, "}}\n");
}

/// Exact FP32 warp-per-query-row GPU fallback for arbitrary `head_dim` (non-64/128) or unaligned pointers.
/// Grid: `(Sq, H_q, 1)`, Block: `(32, 1, 1)` (1 warp per `(h, i)` query row, zero SMEM).
fn emit_ptx_flashattn_gpu_fallback(
    out: &mut String,
    func: &Function,
    plan: &TensorCoreFlashAttnPlan,
    compute_regs_fn: fn(&str) -> String,
) {
    let fname = &func.name;
    let load_half_to_f32 = |body: &mut String, dst_f: &str, ptr_rd: &str| {
        if plan.in_elem == ElemTy::BF16 {
            let _ = writeln!(
                body,
                "    ld.global.u16 %r10, [{ptr_rd}];\n\
                 \x20   shl.b32 %r10, %r10, 16;\n\
                 \x20   mov.b32 {dst_f}, %r10;"
            );
        } else {
            let _ = writeln!(
                body,
                "    ld.global.b16 %rs0, [{ptr_rd}];\n\
                 \x20   cvt.f32.f16 {dst_f}, %rs0;"
            );
        }
    };
    let out_shift: usize = if plan.out_elem == ElemTy::F32 { 2 } else { 1 };
    let mut body = String::with_capacity(4096);
    let _ = writeln!(
        &mut body,
        "    ld.param.u64 %rd0, [p_q];\n\
         \x20   ld.param.u64 %rd1, [p_k];\n\
         \x20   ld.param.u64 %rd2, [p_v];\n\
         \x20   ld.param.u64 %rd3, [p_out];\n\
         \x20   ld.param.u64 %rd4, [p_sq];\n\
         \x20   ld.param.u64 %rd5, [p_sk];\n\
         \x20   ld.param.u64 %rd6, [p_d];\n\
         \x20   ld.param.u64 %rd7, [p_kvg];\n\
         \x20   ld.param.f32 %f0, [p_scale];\n\
         \x20   mov.u32 %r0, %tid.x;             // lane (0..31)\n\
         \x20   cvt.u64.u32 %rd8, %r0;\n\
         \x20   mov.u32 %r1, %ctaid.x; cvt.u64.u32 %rd9, %r1;  // i\n\
         \x20   mov.u32 %r2, %ctaid.y; cvt.u64.u32 %rd10, %r2; // h\n\
         \x20   div.u64 %rd11, %rd10, %rd7;      // kv_h\n\
         \x20   // q_row_ptr = q + (h * Sq + i) * D * 2\n\
         \x20   mad.lo.u64 %rd12, %rd10, %rd4, %rd9;\n\
         \x20   mul.lo.u64 %rd13, %rd12, %rd6;\n\
         \x20   shl.b64 %rd14, %rd13, 1; add.u64 %rd14, %rd0, %rd14; // q_row\n\
         \x20   shl.b64 %rd15, %rd13, {out_shift}; add.u64 %rd15, %rd3, %rd15; // out_row\n\
         \x20   mul.lo.u64 %rd16, %rd11, %rd5; mul.lo.u64 %rd16, %rd16, %rd6;\n\
         \x20   shl.b64 %rd16, %rd16, 1;\n\
         \x20   add.u64 %rd1, %rd1, %rd16;       // k_head\n\
         \x20   add.u64 %rd2, %rd2, %rd16;       // v_head\n\
         \x20   shl.b64 %rd17, %rd6, 1;          // row_bytes_kv = D * 2"
    );
    if plan.causal {
        let _ = writeln!(
            &mut body,
            "    add.u64 %rd18, %rd9, 1; min.u64 %rd18, %rd18, %rd5; // end_j = min(i+1, Sk)"
        );
    } else {
        let _ = writeln!(&mut body, "    mov.u64 %rd18, %rd5;             // end_j = Sk");
    }

    // Pass 1: online `m_i` (`%f1`) and `l_i` (`%f2`) across `j in 0..end_j`
    let _ = writeln!(
        &mut body,
        "    mov.f32 %f1, 0fFF800000;         // m_i\n\
         \x20   mov.f32 %f2, 0f00000000;         // l_i\n\
         \x20   mov.u64 %rd19, 0;                // j\n\
         L_FAFB_P1_J:\n\
         \x20   setp.ge.u64 %p0, %rd19, %rd18;\n\
         \x20   @%p0 bra L_FAFB_P1_END;\n\
         \x20   mul.lo.u64 %rd20, %rd19, %rd17; add.u64 %rd20, %rd1, %rd20; // k_row\n\
         \x20   mov.f32 %f3, 0f00000000;         // partial dot\n\
         \x20   mov.u64 %rd21, %rd8;             // d = lane\n\
         L_FAFB_P1_D:\n\
         \x20   setp.ge.u64 %p1, %rd21, %rd6;\n\
         \x20   @%p1 bra L_FAFB_P1_DEND;\n\
         \x20   shl.b64 %rd22, %rd21, 1;\n\
         \x20   add.u64 %rd23, %rd14, %rd22;\n\
         \x20   add.u64 %rd24, %rd20, %rd22;"
    );
    load_half_to_f32(&mut body, "%f4", "%rd23");
    load_half_to_f32(&mut body, "%f5", "%rd24");
    let _ = writeln!(
        &mut body,
        "    fma.rn.f32 %f3, %f4, %f5, %f3;\n\
         \x20   add.u64 %rd21, %rd21, 32;\n\
         \x20   bra L_FAFB_P1_D;\n\
         L_FAFB_P1_DEND:\n\
         \x20   shfl.sync.bfly.b32 %f6, %f3, 16, 31, 0xffffffff; add.f32 %f3, %f3, %f6;\n\
         \x20   shfl.sync.bfly.b32 %f6, %f3, 8,  31, 0xffffffff; add.f32 %f3, %f3, %f6;\n\
         \x20   shfl.sync.bfly.b32 %f6, %f3, 4,  31, 0xffffffff; add.f32 %f3, %f3, %f6;\n\
         \x20   shfl.sync.bfly.b32 %f6, %f3, 2,  31, 0xffffffff; add.f32 %f3, %f3, %f6;\n\
         \x20   shfl.sync.bfly.b32 %f6, %f3, 1,  31, 0xffffffff; add.f32 %f3, %f3, %f6;\n\
         \x20   mul.f32 %f3, %f3, %f0;           // s = dot * scale\n\
         \x20   max.f32 %f7, %f1, %f3;           // m_new\n\
         \x20   sub.f32 %f8, %f1, %f7; mul.f32 %f8, %f8, 0f3FB8AA3B; ex2.approx.f32 %f8, %f8;\n\
         \x20   sub.f32 %f9, %f3, %f7; mul.f32 %f9, %f9, 0f3FB8AA3B; ex2.approx.f32 %f9, %f9;\n\
         \x20   fma.rn.f32 %f2, %f2, %f8, %f9;\n\
         \x20   mov.f32 %f1, %f7;\n\
         \x20   add.u64 %rd19, %rd19, 1;\n\
         \x20   bra L_FAFB_P1_J;\n\
         L_FAFB_P1_END:"
    );
    if plan.lse_buf.is_some() {
        let _ = writeln!(
            &mut body,
            "    setp.eq.u32 %p4, %r0, 0;\n\
             \x20   @!%p4 bra L_FAFB_LSE_SKIP;\n\
             \x20   lg2.approx.f32 %f12, %f2; mul.f32 %f12, %f12, 0f3F317218; add.f32 %f12, %f1, %f12;\n\
             \x20   ld.param.u64 %rd29, [p_lse];\n\
             \x20   shl.b64 %rd30, %rd12, 2; add.u64 %rd29, %rd29, %rd30;\n\
             \x20   st.global.f32 [%rd29], %f12;\n\
             L_FAFB_LSE_SKIP:"
        );
    }
    let _ = writeln!(
        &mut body,
        "    rcp.approx.f32 %f2, %f2;         // inv_l"
    );

    // Pass 2: for each 32-element chunk of D (`d_base = 0, 32, 64, ...`), lane computes `out[h, i, d_base + lane]`
    let _ = writeln!(
        &mut body,
        "    mov.u64 %rd25, 0;                // d_base\n\
         L_FAFB_P2_CHUNK:\n\
         \x20   setp.ge.u64 %p0, %rd25, %rd6;\n\
         \x20   @%p0 bra L_FAFB_DONE;\n\
         \x20   add.u64 %rd26, %rd25, %rd8;      // my_d = d_base + lane\n\
         \x20   setp.lt.u64 %p2, %rd26, %rd6;\n\
         \x20   mov.f32 %f10, 0f00000000;        // acc_v\n\
         \x20   mov.u64 %rd19, 0;                // j\n\
         L_FAFB_P2_J:\n\
         \x20   setp.ge.u64 %p3, %rd19, %rd18;\n\
         \x20   @%p3 bra L_FAFB_P2_JEND;\n\
         \x20   mul.lo.u64 %rd20, %rd19, %rd17; add.u64 %rd20, %rd1, %rd20;\n\
         \x20   mov.f32 %f3, 0f00000000;\n\
         \x20   mov.u64 %rd21, %rd8;\n\
         L_FAFB_P2_D:\n\
         \x20   setp.ge.u64 %p1, %rd21, %rd6;\n\
         \x20   @%p1 bra L_FAFB_P2_DEND;\n\
         \x20   shl.b64 %rd22, %rd21, 1;\n\
         \x20   add.u64 %rd23, %rd14, %rd22;\n\
         \x20   add.u64 %rd24, %rd20, %rd22;"
    );
    load_half_to_f32(&mut body, "%f4", "%rd23");
    load_half_to_f32(&mut body, "%f5", "%rd24");
    let _ = writeln!(
        &mut body,
        "    fma.rn.f32 %f3, %f4, %f5, %f3;\n\
         \x20   add.u64 %rd21, %rd21, 32;\n\
         \x20   bra L_FAFB_P2_D;\n\
         L_FAFB_P2_DEND:\n\
         \x20   shfl.sync.bfly.b32 %f6, %f3, 16, 31, 0xffffffff; add.f32 %f3, %f3, %f6;\n\
         \x20   shfl.sync.bfly.b32 %f6, %f3, 8,  31, 0xffffffff; add.f32 %f3, %f3, %f6;\n\
         \x20   shfl.sync.bfly.b32 %f6, %f3, 4,  31, 0xffffffff; add.f32 %f3, %f3, %f6;\n\
         \x20   shfl.sync.bfly.b32 %f6, %f3, 2,  31, 0xffffffff; add.f32 %f3, %f3, %f6;\n\
         \x20   shfl.sync.bfly.b32 %f6, %f3, 1,  31, 0xffffffff; add.f32 %f3, %f3, %f6;\n\
         \x20   mul.f32 %f3, %f3, %f0;\n\
         \x20   sub.f32 %f9, %f3, %f1; mul.f32 %f9, %f9, 0f3FB8AA3B; ex2.approx.f32 %f9, %f9;\n\
         \x20   @!%p2 bra L_FAFB_P2_SKIPV;\n\
         \x20   mul.lo.u64 %rd27, %rd19, %rd17; add.u64 %rd27, %rd2, %rd27;\n\
         \x20   shl.b64 %rd28, %rd26, 1; add.u64 %rd27, %rd27, %rd28;"
    );
    load_half_to_f32(&mut body, "%f11", "%rd27");
    let _ = writeln!(
        &mut body,
        "    fma.rn.f32 %f10, %f9, %f11, %f10;\n\
         L_FAFB_P2_SKIPV:\n\
         \x20   add.u64 %rd19, %rd19, 1;\n\
         \x20   bra L_FAFB_P2_J;\n\
         L_FAFB_P2_JEND:\n\
         \x20   @!%p2 bra L_FAFB_P2_NEXT;\n\
         \x20   mul.f32 %f10, %f10, %f2;\n\
         \x20   shl.b64 %rd28, %rd26, {out_shift}; add.u64 %rd28, %rd15, %rd28;"
    );
    match plan.out_elem {
        ElemTy::F32 => {
            let _ = writeln!(&mut body, "    st.global.f32 [%rd28], %f10;");
        }
        ElemTy::BF16 => {
            let _ = writeln!(
                &mut body,
                "    cvt.rn.bf16.f32 %rs1, %f10;\n    st.global.b16 [%rd28], %rs1;"
            );
        }
        ElemTy::F16 => {
            let _ = writeln!(
                &mut body,
                "    cvt.rn.f16.f32 %rs1, %f10;\n    st.global.b16 [%rd28], %rs1;"
            );
        }
        _ => unreachable!(),
    }
    let _ = writeln!(
        &mut body,
        "L_FAFB_P2_NEXT:\n\
         \x20   add.u64 %rd25, %rd25, 32;\n\
         \x20   bra L_FAFB_P2_CHUNK;\n\
         L_FAFB_DONE:\n\
         \x20   ret;"
    );

    let regs = compute_regs_fn(&body);
    let lse_param = if plan.lse_buf.is_some() {
        "\n    .param .u64 p_lse,"
    } else {
        ""
    };
    let _ = writeln!(
        out,
        ".visible .entry {fname}_fa_fb(\n\
         \x20   .param .u64 p_q,\n\
         \x20   .param .u64 p_k,\n\
         \x20   .param .u64 p_v,\n\
         \x20   .param .u64 p_out,{lse_param}\n\
         \x20   .param .u64 p_sq,\n\
         \x20   .param .u64 p_sk,\n\
         \x20   .param .u64 p_d,\n\
         \x20   .param .u64 p_kvg,\n\
         \x20   .param .f32 p_scale\n\
         ) {{"
    );
    out.push_str(&regs);
    out.push_str(&body);
    let _ = writeln!(out, "}}\n");
}

/// Emits host C11 CUDA dispatch selecting `{fname}_fa64` (`D==64`), `{fname}_fa128` (`D==128`),
/// or `{fname}_fa_fb` (arbitrary `D` or unaligned pointers) seamlessly on GPU!
pub fn emit_c_dispatch_tensorcore_flashattn(
    out: &mut String,
    func: &Function,
    plan: &TensorCoreFlashAttnPlan,
    fn_cache: &str,
    ret: &str,
    is_void_ret: bool,
) {
    let fname = &func.name;
    let fn64 = fn_cache;
    let fn128 = format!("{fn_cache}_fa128");
    let fnfb = format!("{fn_cache}_fafb");
    let q = c_ident(&plan.q_buf);
    let k = c_ident(&plan.k_buf);
    let v = c_ident(&plan.v_buf);
    let o = c_ident(&plan.out_buf);
    let sc = c_ident(&plan.scale_var);
    let kvg_expr = match &plan.kv_groups_var {
        Some(v) => format!("(uint64_t){}", c_ident(v)),
        None => "1ULL".to_string(),
    };
    let in_cty = c_elem(plan.in_elem);
    let out_cty = c_elem(plan.out_elem);
    let out_align_mask = if plan.out_elem == ElemTy::F32 { "7ULL" } else { "3ULL" };

    let _ = writeln!(
        out,
        "    static PyrCUfunction {fn128} = NULL;\n\
         \x20   static PyrCUfunction {fnfb} = NULL;\n\
         \x20   if (pyr_cuda_init()) {{\n\
         \x20       if (!{fn64})  p_cuModuleGetFunction(&{fn64},  g_cuda_mod, \"{fname}_fa64\");\n\
         \x20       if (!{fn128}) p_cuModuleGetFunction(&{fn128}, g_cuda_mod, \"{fname}_fa128\");\n\
         \x20       if (!{fnfb})  p_cuModuleGetFunction(&{fnfb},  g_cuda_mod, \"{fname}_fa_fb\");\n\
         \x20       if ({fn64} && {fn128} && {fnfb}) {{\n\
         \x20           uint64_t _fa_hq = (uint64_t){q}_d0;\n\
         \x20           uint64_t _fa_sq = (uint64_t){q}_d1;\n\
         \x20           uint64_t _fa_sk = (uint64_t){k}_d1;\n\
         \x20           uint64_t _fa_d  = (uint64_t){q}_d2;\n\
         \x20           uint64_t _fa_kvg = {kvg_expr};\n\
         \x20           float _fa_scale = (float){sc};\n\
         \x20           if (_fa_hq > 0 && _fa_sq > 0 && _fa_sk > 0 && _fa_d > 0) {{\n\
         \x20               int _pq = 0, _pk = 0, _pv = 0, _po = 0;\n\
         \x20               size_t _bsz_q = (size_t){q}_d0 * (size_t){q}_d1 * (size_t){q}_d2 * sizeof({in_cty});\n\
         \x20               size_t _bsz_k = (size_t){k}_d0 * (size_t){k}_d1 * (size_t){k}_d2 * sizeof({in_cty});\n\
         \x20               size_t _bsz_v = (size_t){v}_d0 * (size_t){v}_d1 * (size_t){v}_d2 * sizeof({in_cty});\n\
         \x20               size_t _bsz_o = (size_t){o}_d0 * (size_t){o}_d1 * (size_t){o}_d2 * sizeof({out_cty});\n\
         \x20               PyrCUdeviceptr _dq = pyr_cuda_acquire_ro({q}, _bsz_q, &_pq);\n\
         \x20               PyrCUdeviceptr _dk = pyr_cuda_acquire_ro({k}, _bsz_k, &_pk);\n\
         \x20               PyrCUdeviceptr _dv = pyr_cuda_acquire_ro({v}, _bsz_v, &_pv);\n\
         \x20               PyrCUdeviceptr _do = pyr_cuda_acquire_wo({o}, _bsz_o, 1, &_po);"
    );
    if let Some(ref lse_name) = plan.lse_buf {
        let lse_c = c_ident(lse_name);
        let _ = writeln!(
            out,
            "                int _plse = 0;\n\
             \x20               size_t _bsz_lse = (size_t){lse_c}_rows * (size_t){lse_c}_cols * sizeof(float);\n\
             \x20               PyrCUdeviceptr _dlse = pyr_cuda_acquire_wo({lse_c}, _bsz_lse, 1, &_plse);"
        );
    }
    let ok_cond = if plan.lse_buf.is_some() {
        "_dq && _dk && _dv && _do && _dlse"
    } else {
        "_dq && _dk && _dv && _do"
    };
    let tc_args = if plan.lse_buf.is_some() {
        "&_dq, &_dk, &_dv, &_do, &_dlse, &_fa_sq, &_fa_sk, &_fa_kvg, &_fa_scale"
    } else {
        "&_dq, &_dk, &_dv, &_do, &_fa_sq, &_fa_sk, &_fa_kvg, &_fa_scale"
    };
    let fb_args = if plan.lse_buf.is_some() {
        "&_dq, &_dk, &_dv, &_do, &_dlse, &_fa_sq, &_fa_sk, &_fa_d, &_fa_kvg, &_fa_scale"
    } else {
        "&_dq, &_dk, &_dv, &_do, &_fa_sq, &_fa_sk, &_fa_d, &_fa_kvg, &_fa_scale"
    };
    let _ = writeln!(
        out,
        "                PyrCUresult _lr = 1;\n\
         \x20               if ({ok_cond}) {{\n\
         \x20                   int _aligned = (((_dq | _dk | _dv) & 15ULL) == 0ULL) && ((_do & {out_align_mask}) == 0ULL);\n\
         \x20                   if (_aligned && (_fa_d == 64ULL || _fa_d == 128ULL)) {{\n\
         \x20                       void *_tc_args[] = {{ {tc_args} }};\n\
         \x20                       unsigned int _gq = (unsigned int)((_fa_sq + 63ULL) >> 6);\n\
         \x20                       PyrCUfunction _kfn = (_fa_d == 64ULL) ? {fn64} : {fn128};\n\
         \x20                       _lr = pyr_cuda_launch(_kfn, _gq, (unsigned int)_fa_hq, 1, 128, 1, 1, 0, pyr_cuda_active_stream(), _tc_args, NULL);\n\
         \x20                   }} else {{\n\
         \x20                       void *_fb_args[] = {{ {fb_args} }};\n\
         \x20                       _lr = pyr_cuda_launch({fnfb}, (unsigned int)_fa_sq, (unsigned int)_fa_hq, 1, 32, 1, 1, 0, pyr_cuda_active_stream(), _fb_args, NULL);\n\
         \x20                   }}\n\
         \x20               }}\n\
         \x20               PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);"
    );
    if let Some(ref lse_name) = plan.lse_buf {
        let lse_c = c_ident(lse_name);
        let _ = writeln!(
            out,
            "                pyr_cuda_release_wo({lse_c}, _dlse, _bsz_lse, _plse, _sr == 0);"
        );
    }
    let _ = writeln!(
        out,
        "                pyr_cuda_release_wo({o}, _do, _bsz_o, _po, _sr == 0);\n\
         \x20               pyr_cuda_release_ro(_dv, _pv);\n\
         \x20               pyr_cuda_release_ro(_dk, _pk);\n\
         \x20               pyr_cuda_release_ro(_dq, _pq);"
    );
    let ret_expr = if plan.ret_is_heads {
        format!("({ret})_fa_hq")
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
