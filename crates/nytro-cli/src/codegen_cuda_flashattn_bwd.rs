//! Verified Ampere/Ada/Hopper Tensor Core FlashAttention-2 Backward PTX 8.0 Code Generator (`v4.0.0` Phase 4A).
//!
//! Lowers formally-verified `PyVIR` 3D BF16/F16 FlashAttention-2 Backward (`dQ, dK, dV` from
//! `(Q, K, V, O, dO, LSE, scale)`, Causal or Bidirectional/Full, MHA or GQA) into deterministic,
//! zero-`atomicAdd`, zero-`NxN`-VRAM PTX 8.0 Tensor Core kernels:
//! 1. **`{fname}_bwd_prep`**: 1-warp-per-`(h, i)` row computes `D[h, i] = dot(dO[h, i, :], O[h, i, :])`
//!    into reusable `O(H*Sq)` device scratch (`256 KiB` at `[32, 2048]`).
//! 2. **`{fname}_bwd_dq_{64|128}`**: Split-Q Tensor Core `dQ` (`Br = 64, Bc = 32`, 128 threads = 4 warps
//!    x 16 Q-rows; `24 KiB` SMEM for `D=64`, `48 KiB` SMEM for `D=128`):
//!    `S = Q @ K^T` -> `P = exp2(S * scale_log2e - lse_log2)` -> `dP = dO @ V^T` ->
//!    `dS = P * (dP - D_i)` -> `dQ += dS @ K` (`ldmatrix.x4.trans`), ZERO SMEM round-trip for `P`/`dS`!
//! 3. **`{fname}_bwd_dkv_{64|128}`**: Split-KV Tensor Core `dK, dV` (`Bc = 64, Br = 32`, 128 threads =
//!    4 warps x 16 K/V-rows; `24 KiB` SMEM for `D=64`, `48 KiB` SMEM for `D=128`):
//!    `S^T = K @ Q^T` -> `P^T = exp2(S^T * scale_log2e - lse_log2[q])` -> `dV += P^T @ dO` ->
//!    `dP^T = V @ dO^T` -> `dS^T = P^T * (dP^T - D[q])` -> `dK += dS^T @ Q` (`ldmatrix.x4.trans`).
//!    Zero `atomicAdd` -> 100% bit-deterministic across runs!
//! 4. **`{fname}_bwd_dq_fb` & `{fname}_bwd_dkv_fb`**: Arbitrary-`D` / unaligned warp GPU fallbacks.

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
pub struct TensorCoreFlashAttnBwdPlan {
    pub q_buf: String,
    pub k_buf: String,
    pub v_buf: String,
    pub o_buf: String,
    pub do_buf: String,
    pub lse_buf: String,
    pub dq_buf: String,
    pub dk_buf: String,
    pub dv_buf: String,
    pub scale_var: String,
    pub in_elem: ElemTy,  // BF16 or F16
    pub out_elem: ElemTy, // BF16, F16, or F32
    pub causal: bool,
    pub ret_is_heads: bool,
}

fn unwrap_f32(expr: &Expr) -> &Expr {
    match expr {
        Expr::Call { name, args, .. } if name == "f32" && args.len() == 1 => &args[0],
        other => other,
    }
}

fn unwrap_out_cast(expr: &Expr, out_elem: ElemTy) -> &Expr {
    match (out_elem, expr) {
        (ElemTy::BF16, Expr::Call { name, args, .. }) if name == "bf16" && args.len() == 1 => &args[0],
        (ElemTy::F16, Expr::Call { name, args, .. }) if name == "f16" && args.len() == 1 => &args[0],
        _ => expr,
    }
}

fn is_var(expr: &Expr, name: &str) -> bool {
    matches!(expr, Expr::Var(v, _) if v == name)
}

fn is_zero_float(expr: &Expr) -> bool {
    match unwrap_f32(expr) {
        Expr::Float(v, _) => *v == 0.0,
        Expr::Int(0, _) => true,
        _ => false,
    }
}

fn is_dim3(expr: &Expr, buf: &str, axis: u8, aliases: &HashMap<String, (String, u8)>) -> bool {
    match expr {
        Expr::Dim0(b, _) if axis == 0 && b == buf => true,
        Expr::Dim1(b, _) if axis == 1 && b == buf => true,
        Expr::Dim2(b, _) if axis == 2 && b == buf => true,
        Expr::Var(v, _) => aliases.get(v).is_some_and(|(ab, ax)| ab == buf && *ax == axis),
        _ => false,
    }
}

fn is_mul_vars(expr: &Expr, a: &str, b: &str) -> bool {
    matches!(
        expr,
        Expr::BinOp { op: BinOp::Mul, lhs, rhs, .. }
            if (is_var(lhs, a) && is_var(rhs, b)) || (is_var(lhs, b) && is_var(rhs, a))
    )
}

fn is_idx3(expr: &Expr, buf: &str, v0: &str, v1: &str, v2: &str) -> bool {
    matches!(
        unwrap_f32(expr),
        Expr::Index3D { buf: b, i0, i1, i2, .. }
            if b == buf && is_var(i0, v0) && is_var(i1, v1) && is_var(i2, v2)
    )
}

fn is_dot_add_stmt(stmt: &Stmt, acc: &str, b1: &str, i1: &str, b2: &str, i2: &str, h: &str, d: &str) -> bool {
    let prod = match stmt {
        Stmt::AugAssign { name, op: BinOp::Add, value, .. } if name == acc => value,
        Stmt::Let { name, value: Expr::BinOp { op: BinOp::Add, lhs, rhs, .. }, .. } if name == acc => {
            if is_var(lhs, acc) {
                rhs.as_ref()
            } else if is_var(rhs, acc) {
                lhs.as_ref()
            } else {
                return false;
            }
        }
        _ => return false,
    };
    matches!(
        prod,
        Expr::BinOp { op: BinOp::Mul, lhs, rhs, .. }
            if (is_idx3(lhs, b1, h, i1, d) && is_idx3(rhs, b2, h, i2, d))
                || (is_idx3(rhs, b1, h, i1, d) && is_idx3(lhs, b2, h, i2, d))
    )
}

fn is_causal_j_end(expr: &Expr, i_var: &str) -> bool {
    matches!(
        expr,
        Expr::BinOp { op: BinOp::Add, lhs, rhs, .. }
            if (is_var(lhs, i_var) && matches!(rhs.as_ref(), Expr::Int(1, _)))
                || (is_var(rhs, i_var) && matches!(lhs.as_ref(), Expr::Int(1, _)))
    )
}

/// Strictly matches formally-verified 3D BF16/F16 FlashAttention-2 Backward (`dQ, dK, dV`):
/// - Parameters: `(q, k, v, out, dout: Slice3D[bf16|f16], lse: Slice2D[f32], dq, dk, dv: MutSlice3D[bf16|f16|f32], scale: f32)`
/// - Body: single `for h in prange(0, heads)` containing:
///   1. `for i in range(0, sq)` computing `D_i = dot(dO, O)` and `dQ[h, i, t] = cast(scale * sum_j (P * (dP - D_i)) * K[h, j, t])`
///   2. `for j in range(0, sk)` computing `dV[h, j, t] = cast(sum_i P * dO[h, i, t])` and `dK[h, j, t] = cast(scale * sum_i (P * (dP - D_i)) * Q[h, i, t])`
/// Rejects any perturbed formula (wrong sign `dP + D_i`, missing `* scale`, wrong causal bounds, or extra side effects).
pub fn detect_cuda_tensorcore_flashattn_bwd(
    func: &Function,
    _vt: &HashMap<String, Ty>,
) -> Option<TensorCoreFlashAttnBwdPlan> {
    if !func.ret_tuple.is_empty() || !func.struct_params.is_empty() || func.ret_struct.is_some() {
        return None;
    }

    let mut ro_3d: Vec<(String, ElemTy)> = Vec::new();
    let mut ro_2d_f32: Vec<String> = Vec::new();
    let mut wo_3d: Vec<(String, ElemTy)> = Vec::new();
    let mut f32_params: Vec<String> = Vec::new();
    for p in &func.params {
        match p.ty {
            Ty::Slice3D(e) if matches!(e, ElemTy::BF16 | ElemTy::F16) => {
                ro_3d.push((p.name.clone(), e));
            }
            Ty::Slice2D(ElemTy::F32) => ro_2d_f32.push(p.name.clone()),
            Ty::MutSlice3D(e) if matches!(e, ElemTy::F32 | ElemTy::BF16 | ElemTy::F16) => {
                wo_3d.push((p.name.clone(), e));
            }
            Ty::F32 => f32_params.push(p.name.clone()),
            _ => return None,
        }
    }
    if ro_3d.len() != 5 || ro_2d_f32.len() != 1 || wo_3d.len() != 3 || f32_params.len() != 1 {
        return None;
    }
    let in_elem = ro_3d[0].1;
    if ro_3d.iter().any(|(_, e)| *e != in_elem) {
        return None;
    }
    let out_elem = wo_3d[0].1;
    if wo_3d.iter().any(|(_, e)| *e != out_elem) || (out_elem != ElemTy::F32 && out_elem != in_elem) {
        return None;
    }
    let (q_buf, k_buf, v_buf, o_buf, do_buf) = (
        ro_3d[0].0.clone(),
        ro_3d[1].0.clone(),
        ro_3d[2].0.clone(),
        ro_3d[3].0.clone(),
        ro_3d[4].0.clone(),
    );
    let lse_buf = ro_2d_f32[0].clone();
    let (dq_buf, dk_buf, dv_buf) = (wo_3d[0].0.clone(), wo_3d[1].0.clone(), wo_3d[2].0.clone());
    let scale_var = f32_params[0].clone();

    let mut aliases: HashMap<String, (String, u8)> = HashMap::new();
    let mut par_idx: Option<usize> = None;
    let mut ret_is_heads = false;
    for (idx, stmt) in func.body.iter().enumerate() {
        match stmt {
            Stmt::Requires(_, _) | Stmt::Ensures(_, _) => {}
            Stmt::Let { name, value, .. } if par_idx.is_none() => match value {
                Expr::Dim0(b, _) => { aliases.insert(name.clone(), (b.clone(), 0)); }
                Expr::Dim1(b, _) => { aliases.insert(name.clone(), (b.clone(), 1)); }
                Expr::Dim2(b, _) => { aliases.insert(name.clone(), (b.clone(), 2)); }
                _ => return None,
            },
            Stmt::ForRange { parallel: true, step, .. } if par_idx.is_none() => {
                if step.is_some_and(|s| s != 1) { return None; }
                par_idx = Some(idx);
            }
            Stmt::Return(re, _) if par_idx.is_some() && idx + 1 == func.body.len() => {
                if let Some(e) = re {
                    if matches!(e, Expr::Int(0, _)) {
                        ret_is_heads = false;
                    } else if is_dim3(e, &q_buf, 0, &aliases) || is_dim3(e, &dq_buf, 0, &aliases) {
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
    let Stmt::ForRange { var: h_var, start: h_s, end: h_e, body: h_body, .. } = &func.body[loop_idx] else {
        return None;
    };
    if !matches!(h_s, Expr::Int(0, _))
        || !(is_dim3(h_e, &q_buf, 0, &aliases) || is_dim3(h_e, &dq_buf, 0, &aliases))
    {
        return None;
    }

    let is_hd_dim = |e: &Expr| {
        is_dim3(e, &q_buf, 2, &aliases)
            || is_dim3(e, &k_buf, 2, &aliases)
            || is_dim3(e, &v_buf, 2, &aliases)
    };
    let is_sk_dim = |e: &Expr| {
        is_dim3(e, &k_buf, 1, &aliases)
            || is_dim3(e, &v_buf, 1, &aliases)
            || is_dim3(e, &q_buf, 1, &aliases)
    };
    let h_stmts: Vec<&Stmt> = h_body
        .iter()
        .filter(|s| !matches!(s, Stmt::Requires(_, _) | Stmt::Ensures(_, _)))
        .collect();
    if h_stmts.len() != 2 {
        return None;
    }

    // === Part 1: `for i in range(0, sq)` computing D_i and dQ[h, i, t] ===
    let Stmt::ForRange {
        var: i_var, start: i_s, end: i_e, step: i_st, parallel: false, body: i_body, ..
    } = h_stmts[0] else { return None; };
    if !matches!(i_s, Expr::Int(0, _)) || i_st.is_some_and(|s| s != 1) || !is_dim3(i_e, &q_buf, 1, &aliases) {
        return None;
    }
    let is: Vec<&Stmt> = i_body.iter().filter(|s| !matches!(s, Stmt::Requires(_, _) | Stmt::Ensures(_, _))).collect();
    if is.len() != 4 {
        return None;
    }
    // is[0]: `di = 0.0`, is[1]: `for d in range(0, hd): di += dout[h,i,d] * out[h,i,d]`
    let Stmt::Let { name: di_var, value: di_init, .. } = is[0] else { return None; };
    if !is_zero_float(di_init) { return None; }
    let Stmt::ForRange { var: d0, start: d0s, end: d0e, step: d0st, parallel: false, body: d0b, .. } = is[1] else { return None; };
    if !matches!(d0s, Expr::Int(0, _)) || d0st.is_some_and(|s| s != 1) || !is_hd_dim(d0e) || d0b.len() != 1 {
        return None;
    }
    if !is_dot_add_stmt(&d0b[0], di_var, &do_buf, i_var, &o_buf, i_var, h_var, d0) {
        return None;
    }
    // is[2]: `li = lse[h, i]`
    let Stmt::Let { name: li_var, value: li_val, .. } = is[2] else { return None; };
    if !matches!(unwrap_f32(li_val), Expr::Index2D { buf, row, col, .. } if buf == &lse_buf && is_var(row, h_var) && is_var(col, i_var)) {
        return None;
    }
    // is[3]: `for t in range(0, hd): acc_dq = 0; for j in range(0, end_j): ...; dq[h,i,t] = cast(acc_dq * scale)`
    let Stmt::ForRange { var: t1, start: t1s, end: t1e, step: t1st, parallel: false, body: t1b, .. } = is[3] else { return None; };
    if !matches!(t1s, Expr::Int(0, _)) || t1st.is_some_and(|s| s != 1) || !is_hd_dim(t1e) {
        return None;
    }
    let t1s_v: Vec<&Stmt> = t1b.iter().filter(|s| !matches!(s, Stmt::Requires(_, _) | Stmt::Ensures(_, _))).collect();
    if t1s_v.len() != 3 { return None; }
    let Stmt::Let { name: acc_dq, value: adq_init, .. } = t1s_v[0] else { return None; };
    if !is_zero_float(adq_init) { return None; }
    let Stmt::ForRange { var: j1, start: j1s, end: j1e, step: j1st, parallel: false, body: j1b, .. } = t1s_v[1] else { return None; };
    if !matches!(j1s, Expr::Int(0, _)) || j1st.is_some_and(|s| s != 1) { return None; }
    let causal = if is_causal_j_end(j1e, i_var) {
        true
    } else if is_sk_dim(j1e) {
        false
    } else {
        return None;
    };
    let j1v: Vec<&Stmt> = j1b.iter().filter(|s| !matches!(s, Stmt::Requires(_, _) | Stmt::Ensures(_, _))).collect();
    if j1v.len() != 6 { return None; }
    let Stmt::Let { name: s_v, value: sv_init, .. } = j1v[0] else { return None; };
    let Stmt::Let { name: dp_v, value: dpv_init, .. } = j1v[1] else { return None; };
    if !is_zero_float(sv_init) || !is_zero_float(dpv_init) { return None; }
    let Stmt::ForRange { var: d1, start: d1s, end: d1e, step: d1st, parallel: false, body: d1b, .. } = j1v[2] else { return None; };
    if !matches!(d1s, Expr::Int(0, _)) || d1st.is_some_and(|s| s != 1) || !is_hd_dim(d1e) || d1b.len() != 2 {
        return None;
    }
    if !is_dot_add_stmt(&d1b[0], s_v, &q_buf, i_var, &k_buf, j1, h_var, d1)
        || !is_dot_add_stmt(&d1b[1], dp_v, &do_buf, i_var, &v_buf, j1, h_var, d1)
    {
        return None;
    }
    let Stmt::Let { name: p_v, value: p_e, .. } = j1v[3] else { return None; };
    let ok_p = matches!(
        p_e,
        Expr::Call { name, args, .. } if name == "exp" && args.len() == 1
            && matches!(&args[0], Expr::BinOp { op: BinOp::Sub, lhs, rhs, .. }
                if is_mul_vars(lhs, s_v, &scale_var) && is_var(rhs, li_var))
    );
    if !ok_p { return None; }
    let Stmt::Let { name: ds_v, value: ds_e, .. } = j1v[4] else { return None; };
    let is_dp_minus_di = |e: &Expr| matches!(e, Expr::BinOp { op: BinOp::Sub, lhs, rhs, .. } if is_var(lhs, dp_v) && is_var(rhs, di_var));
    let ok_ds = matches!(
        ds_e,
        Expr::BinOp { op: BinOp::Mul, lhs, rhs, .. }
            if (is_var(lhs, p_v) && is_dp_minus_di(rhs)) || (is_var(rhs, p_v) && is_dp_minus_di(lhs))
    );
    if !ok_ds { return None; }
    let ok_adq = match j1v[5] {
        Stmt::AugAssign { name, op: BinOp::Add, value: Expr::BinOp { op: BinOp::Mul, lhs, rhs, .. }, .. }
            if name == acc_dq =>
        {
            (is_var(lhs, ds_v) && is_idx3(rhs, &k_buf, h_var, j1, t1))
                || (is_var(rhs, ds_v) && is_idx3(lhs, &k_buf, h_var, j1, t1))
        }
        _ => false,
    };
    if !ok_adq { return None; }
    let Stmt::Index3DAssign { buf: dqb, i0, i1, i2, value: dqv, .. } = t1s_v[2] else { return None; };
    if dqb != &dq_buf || !is_var(i0, h_var) || !is_var(i1, i_var) || !is_var(i2, t1)
        || !is_mul_vars(unwrap_out_cast(dqv, out_elem), acc_dq, &scale_var)
    {
        return None;
    }

    // === Part 2: `for j in range(0, sk)` computing dV[h, j, t] and dK[h, j, t] ===
    let Stmt::ForRange {
        var: j2, start: j2s, end: j2e, step: j2st, parallel: false, body: j2_body, ..
    } = h_stmts[1] else { return None; };
    if !matches!(j2s, Expr::Int(0, _)) || j2st.is_some_and(|s| s != 1) || !is_sk_dim(j2e) {
        return None;
    }
    let j2s_v: Vec<&Stmt> = j2_body.iter().filter(|s| !matches!(s, Stmt::Requires(_, _) | Stmt::Ensures(_, _))).collect();
    if j2s_v.len() != 1 { return None; }
    let Stmt::ForRange { var: t2, start: t2s, end: t2e, step: t2st, parallel: false, body: t2b, .. } = j2s_v[0] else { return None; };
    if !matches!(t2s, Expr::Int(0, _)) || t2st.is_some_and(|s| s != 1) || !is_hd_dim(t2e) {
        return None;
    }
    let t2v: Vec<&Stmt> = t2b.iter().filter(|s| !matches!(s, Stmt::Requires(_, _) | Stmt::Ensures(_, _))).collect();
    if t2v.len() != 5 { return None; }
    let Stmt::Let { name: acc_dk, value: adk_init, .. } = t2v[0] else { return None; };
    let Stmt::Let { name: acc_dv, value: adv_init, .. } = t2v[1] else { return None; };
    if !is_zero_float(adk_init) || !is_zero_float(adv_init) { return None; }
    let Stmt::ForRange { var: i2, start: i2s, end: i2e, step: i2st, parallel: false, body: i2b, .. } = t2v[2] else { return None; };
    let start_i_ok = if causal { is_var(i2s, j2) } else { matches!(i2s, Expr::Int(0, _)) };
    if !start_i_ok || i2st.is_some_and(|s| s != 1) || !is_dim3(i2e, &q_buf, 1, &aliases) {
        return None;
    }
    let i2v: Vec<&Stmt> = i2b.iter().filter(|s| !matches!(s, Stmt::Requires(_, _) | Stmt::Ensures(_, _))).collect();
    if i2v.len() != 8 { return None; }
    let Stmt::Let { name: di2, value: di2_init, .. } = i2v[0] else { return None; };
    let Stmt::Let { name: s2, value: s2_init, .. } = i2v[1] else { return None; };
    let Stmt::Let { name: dp2, value: dp2_init, .. } = i2v[2] else { return None; };
    if !is_zero_float(di2_init) || !is_zero_float(s2_init) || !is_zero_float(dp2_init) { return None; }
    let Stmt::ForRange { var: d2, start: d2s, end: d2e, step: d2st, parallel: false, body: d2b, .. } = i2v[3] else { return None; };
    if !matches!(d2s, Expr::Int(0, _)) || d2st.is_some_and(|s| s != 1) || !is_dim3(d2e, &q_buf, 2, &aliases) || d2b.len() != 3 {
        return None;
    }
    if !is_dot_add_stmt(&d2b[0], di2, &do_buf, i2, &o_buf, i2, h_var, d2)
        || !is_dot_add_stmt(&d2b[1], s2, &q_buf, i2, &k_buf, j2, h_var, d2)
        || !is_dot_add_stmt(&d2b[2], dp2, &do_buf, i2, &v_buf, j2, h_var, d2)
    {
        return None;
    }
    let Stmt::Let { name: p2, value: p2_e, .. } = i2v[4] else { return None; };
    let ok_p2 = matches!(
        p2_e,
        Expr::Call { name, args, .. } if name == "exp" && args.len() == 1
            && matches!(&args[0], Expr::BinOp { op: BinOp::Sub, lhs, rhs, .. }
                if is_mul_vars(lhs, s2, &scale_var)
                    && matches!(unwrap_f32(rhs), Expr::Index2D { buf, row, col, .. }
                        if buf == &lse_buf && is_var(row, h_var) && is_var(col, i2)))
    );
    if !ok_p2 { return None; }
    let Stmt::Let { name: ds2, value: ds2_e, .. } = i2v[5] else { return None; };
    let is_dp2_sub_di2 = |e: &Expr| matches!(e, Expr::BinOp { op: BinOp::Sub, lhs, rhs, .. } if is_var(lhs, dp2) && is_var(rhs, di2));
    if !matches!(ds2_e, Expr::BinOp { op: BinOp::Mul, lhs, rhs, .. } if (is_var(lhs, p2) && is_dp2_sub_di2(rhs)) || (is_var(rhs, p2) && is_dp2_sub_di2(lhs))) {
        return None;
    }
    let ok_adv = matches!(
        i2v[6],
        Stmt::AugAssign { name, op: BinOp::Add, value: Expr::BinOp { op: BinOp::Mul, lhs, rhs, .. }, .. }
            if name == acc_dv
                && ((is_var(lhs, p2) && is_idx3(rhs, &do_buf, h_var, i2, t2))
                    || (is_var(rhs, p2) && is_idx3(lhs, &do_buf, h_var, i2, t2)))
    );
    let ok_adk = matches!(
        i2v[7],
        Stmt::AugAssign { name, op: BinOp::Add, value: Expr::BinOp { op: BinOp::Mul, lhs, rhs, .. }, .. }
            if name == acc_dk
                && ((is_var(lhs, ds2) && is_idx3(rhs, &q_buf, h_var, i2, t2))
                    || (is_var(rhs, ds2) && is_idx3(lhs, &q_buf, h_var, i2, t2)))
    );
    if !(ok_adv && ok_adk) { return None; }

    let Stmt::Index3DAssign { buf: dvb, i0: vi0, i1: vi1, i2: vi2, value: dvv, .. } = t2v[3] else { return None; };
    let Stmt::Index3DAssign { buf: dkb, i0: ki0, i1: ki1, i2: ki2, value: dkv, .. } = t2v[4] else { return None; };
    if dvb != &dv_buf || !is_var(vi0, h_var) || !is_var(vi1, j2) || !is_var(vi2, t2)
        || !is_var(unwrap_out_cast(dvv, out_elem), acc_dv)
    {
        return None;
    }
    if dkb != &dk_buf || !is_var(ki0, h_var) || !is_var(ki1, j2) || !is_var(ki2, t2)
        || !is_mul_vars(unwrap_out_cast(dkv, out_elem), acc_dk, &scale_var)
    {
        return None;
    }

    Some(TensorCoreFlashAttnBwdPlan {
        q_buf,
        k_buf,
        v_buf,
        o_buf,
        do_buf,
        lse_buf,
        dq_buf,
        dk_buf,
        dv_buf,
        scale_var,
        in_elem,
        out_elem,
        causal,
        ret_is_heads,
    })
}

pub fn emit_ptx_tensorcore_flashattn_bwd(
    out: &mut String,
    func: &Function,
    plan: &TensorCoreFlashAttnBwdPlan,
    compute_regs_fn: fn(&str) -> String,
) {
    emit_ptx_bwd_prep(out, func, plan, compute_regs_fn);
    emit_ptx_bwd_dq_tc(out, func, plan, 64, compute_regs_fn);
    emit_ptx_bwd_dq_tc(out, func, plan, 128, compute_regs_fn);
    emit_ptx_bwd_dkv_tc(out, func, plan, 64, compute_regs_fn);
    emit_ptx_bwd_dkv_tc(out, func, plan, 128, compute_regs_fn);
    emit_ptx_bwd_fb(out, func, plan, compute_regs_fn);
}

/// Kernel 1: `{fname}_bwd_prep` — computes `D[h, i] = dot(dO[h, i, :], O[h, i, :])` (1 warp per `(h, i)` row).
fn emit_ptx_bwd_prep(
    out: &mut String,
    func: &Function,
    plan: &TensorCoreFlashAttnBwdPlan,
    compute_regs_fn: fn(&str) -> String,
) {
    let fname = &func.name;
    let load_half = |body: &mut String, dst_f: &str, ptr_rd: &str| {
        if plan.in_elem == ElemTy::BF16 {
            let _ = writeln!(body, "    ld.global.u16 %r10, [{ptr_rd}]; shl.b32 %r10, %r10, 16; mov.b32 {dst_f}, %r10;");
        } else {
            let _ = writeln!(body, "    ld.global.b16 %rs0, [{ptr_rd}]; cvt.f32.f16 {dst_f}, %rs0;");
        }
    };
    let mut body = String::with_capacity(2048);
    let _ = writeln!(
        &mut body,
        "    ld.param.u64 %rd0, [p_o];\n\
         \x20   ld.param.u64 %rd1, [p_do];\n\
         \x20   ld.param.u64 %rd2, [p_delta];\n\
         \x20   ld.param.u64 %rd3, [p_sq];\n\
         \x20   ld.param.u64 %rd4, [p_d];\n\
         \x20   mov.u32 %r0, %tid.x; cvt.u64.u32 %rd5, %r0;\n\
         \x20   mov.u32 %r1, %ctaid.x; cvt.u64.u32 %rd6, %r1; // i\n\
         \x20   mov.u32 %r2, %ctaid.y; cvt.u64.u32 %rd7, %r2; // h\n\
         \x20   mad.lo.u64 %rd8, %rd7, %rd3, %rd6;            // row_idx = h * Sq + i\n\
         \x20   mul.lo.u64 %rd9, %rd8, %rd4; shl.b64 %rd9, %rd9, 1;\n\
         \x20   add.u64 %rd0, %rd0, %rd9;\n\
         \x20   add.u64 %rd1, %rd1, %rd9;\n\
         \x20   mov.f32 %f0, 0f00000000;\n\
         \x20   mov.u64 %rd10, %rd5;\n\
         L_PREP_D:\n\
         \x20   setp.ge.u64 %p0, %rd10, %rd4;\n\
         \x20   @%p0 bra L_PREP_RED;\n\
         \x20   shl.b64 %rd11, %rd10, 1;\n\
         \x20   add.u64 %rd12, %rd0, %rd11;\n\
         \x20   add.u64 %rd13, %rd1, %rd11;"
    );
    load_half(&mut body, "%f1", "%rd12");
    load_half(&mut body, "%f2", "%rd13");
    let _ = writeln!(
        &mut body,
        "    fma.rn.f32 %f0, %f1, %f2, %f0;\n\
         \x20   add.u64 %rd10, %rd10, 32;\n\
         \x20   bra L_PREP_D;\n\
         L_PREP_RED:\n\
         \x20   shfl.sync.bfly.b32 %f3, %f0, 16, 31, 0xffffffff; add.f32 %f0, %f0, %f3;\n\
         \x20   shfl.sync.bfly.b32 %f3, %f0, 8,  31, 0xffffffff; add.f32 %f0, %f0, %f3;\n\
         \x20   shfl.sync.bfly.b32 %f3, %f0, 4,  31, 0xffffffff; add.f32 %f0, %f0, %f3;\n\
         \x20   shfl.sync.bfly.b32 %f3, %f0, 2,  31, 0xffffffff; add.f32 %f0, %f0, %f3;\n\
         \x20   shfl.sync.bfly.b32 %f3, %f0, 1,  31, 0xffffffff; add.f32 %f0, %f0, %f3;\n\
         \x20   setp.eq.u32 %p1, %r0, 0;\n\
         \x20   shl.b64 %rd14, %rd8, 2; add.u64 %rd14, %rd2, %rd14;\n\
         \x20   @%p1 st.global.f32 [%rd14], %f0;\n\
         \x20   ret;"
    );
    let regs = compute_regs_fn(&body);
    let _ = writeln!(
        out,
        ".visible .entry {fname}_bwd_prep(\n\
         \x20   .param .u64 p_o,\n\
         \x20   .param .u64 p_do,\n\
         \x20   .param .u64 p_delta,\n\
         \x20   .param .u64 p_sq,\n\
         \x20   .param .u64 p_d\n\
         ) {{"
    );
    out.push_str(&regs);
    out.push_str(&body);
    let _ = writeln!(out, "}}\n");
}

/// Kernel 2: `{fname}_bwd_dq_{64|128}` — Split-Q Tensor Core `dQ` (`Br = 64, Bc = 32`, 128 threads,
/// `24 KiB` SMEM for `D=64`, `48 KiB` SMEM for `D=128`, ZERO `atomicAdd`, ZERO spills!).
fn emit_ptx_bwd_dq_tc(
    out: &mut String,
    func: &Function,
    plan: &TensorCoreFlashAttnBwdPlan,
    head_dim: usize,
    compute_regs_fn: fn(&str) -> String,
) {
    let fname = &func.name;
    let entry_name = format!("{fname}_bwd_dq_{head_dim}");
    let q_bytes: usize = 64 * head_dim * 2; // 8192 (D=64) or 16384 (D=128)
    let kv_bytes: usize = 32 * head_dim * 2; // 4096 (D=64) or 8192 (D=128)
    let smem_total: usize = q_bytes * 2 + kv_bytes * 2; // 24576 or 49152
    let row_bytes: usize = head_dim * 2;
    let row_shift: usize = if head_dim == 64 { 7 } else { 8 };
    let d_shift: usize = if head_dim == 64 { 6 } else { 7 };

    let swz_q = synthesize_smem_swizzle(64, head_dim, 2, 8).expect("64xD swizzle");
    let swz_kv = synthesize_smem_swizzle(32, head_dim, 2, 8).expect("32xD swizzle");
    assert!(swz_q.layout.is_bijective() && swz_q.ldmatrix_x4_max_conflicts == 1);
    assert!(swz_kv.layout.is_bijective() && swz_kv.ldmatrix_x4_max_conflicts == 1);
    let smem_specs = vec![
        SmemBufferSpec { id: 0, name: "Q".into(), size_bytes: q_bytes, align_bytes: 256, start_op: 0, end_op: 4 },
        SmemBufferSpec { id: 1, name: "dO".into(), size_bytes: q_bytes, align_bytes: 256, start_op: 0, end_op: 4 },
        SmemBufferSpec { id: 2, name: "K".into(), size_bytes: kv_bytes, align_bytes: 256, start_op: 1, end_op: 4 },
        SmemBufferSpec { id: 3, name: "V".into(), size_bytes: kv_bytes, align_bytes: 256, start_op: 1, end_op: 4 },
    ];
    let smem_alloc = allocate_shared_memory(&smem_specs);
    assert!(smem_alloc.verify_non_overlapping(&smem_specs).is_ok());
    assert_eq!(smem_alloc.total_bytes, smem_total);
    let mem_ops = vec![
        SmemAccessOp { op_idx: 0, reads: vec![], writes: vec![0, 1], loop_back_to: None },
        SmemAccessOp { op_idx: 1, reads: vec![], writes: vec![2, 3], loop_back_to: None },
        SmemAccessOp { op_idx: 2, reads: vec![0, 1, 2, 3], writes: vec![], loop_back_to: Some(1) },
    ];
    let membar_plan = solve_minimal_membars(&mem_ops);
    assert!(verify_membars_race_free(&mem_ops, &membar_plan).is_ok());

    let mma_in_ty = if plan.in_elem == ElemTy::BF16 { "bf16.bf16" } else { "f16.f16" };
    let pack_ty = if plan.in_elem == ElemTy::BF16 { "bf16x2" } else { "f16x2" };
    let out_shift: usize = if plan.out_elem == ElemTy::F32 { 2 } else { 1 };
    let n_d_tiles = head_dim / 8;
    let n_o_regs = n_d_tiles * 4; // 32 or 64 (`%f0..%f{n_o_regs-1}` = dQ accumulators)
    let s_base = n_o_regs; // 16 regs for S/P (`16x32` = 4 m16n8 tiles)
    let dp_base = s_base + 16; // 16 regs for dP/dS (`16x32` = 4 m16n8 tiles)
    let f_scale_raw = dp_base + 16;
    let f_scale_log2 = dp_base + 17;
    let f_lse0 = dp_base + 18;
    let f_lse1 = dp_base + 19;
    let f_d0 = dp_base + 20;
    let f_d1 = dp_base + 21;

    let mut body = String::with_capacity(32768);
    let _ = writeln!(
        &mut body,
        "    // Phase4A TensorCore FlashAttention-2 Backward dQ: Br=64 Bc=32 D={head_dim} causal={}\n\
         \x20   // Phase2 LinearLayout Q: {} | KV: {}\n\
         \x20   // Phase2 Alloc: {} | Membar: barriers={:?} race_free=true",
        plan.causal,
        swz_q.certificate_witness(),
        swz_kv.certificate_witness(),
        smem_alloc.certificate_witness(&smem_specs),
        membar_plan.barriers_before
    );

    let causal_rev_ptx = if plan.causal {
        "    mov.u32 %r7, %nctaid.x; sub.u32 %r5, %r7, %r5; sub.u32 %r5, %r5, 1;\n"
    } else {
        ""
    };
    let _ = writeln!(
        &mut body,
        "    ld.param.u64 %rd0, [p_q];\n\
         \x20   ld.param.u64 %rd1, [p_k];\n\
         \x20   ld.param.u64 %rd2, [p_v];\n\
         \x20   ld.param.u64 %rd3, [p_do];\n\
         \x20   ld.param.u64 %rd4, [p_lse];\n\
         \x20   ld.param.u64 %rd5, [p_delta];\n\
         \x20   ld.param.u64 %rd6, [p_dq];\n\
         \x20   ld.param.u64 %rd7, [p_sq];\n\
         \x20   ld.param.u64 %rd8, [p_sk];\n\
         \x20   ld.param.f32 %f{f_scale_raw}, [p_scale];\n\
         \x20   mul.f32 %f{f_scale_log2}, %f{f_scale_raw}, 0f3FB8AA3B;\n\
         \x20   mov.u32 %r0, %tid.x;\n\
         \x20   and.b32 %r1, %r0, 31;            // lane\n\
         \x20   shr.u32 %r2, %r0, 5;             // warp_id (0..3)\n\
         \x20   shr.u32 %r3, %r1, 2;             // group (0..7)\n\
         \x20   and.b32 %r4, %r1, 3;             // tid_in_grp (0..3)\n\
         \x20   mov.u32 %r5, %ctaid.x;\n\
         {causal_rev_ptx}\
         \x20   mov.u32 %r6, %ctaid.y; cvt.u64.u32 %rd24, %r6; // h\n\
         \x20   mul.lo.u64 %rd25, %rd24, %rd7;   // h * Sq\n\
         \x20   shl.b64 %rd26, %rd25, {};        // h * Sq * D * 2B\n\
         \x20   add.u64 %rd0, %rd0, %rd26;\n\
         \x20   add.u64 %rd3, %rd3, %rd26;\n\
         \x20   shl.b64 %rd26, %rd25, {};        // h * Sq * D * out_bytes\n\
         \x20   add.u64 %rd6, %rd6, %rd26;\n\
         \x20   shl.b64 %rd26, %rd25, 2;         // h * Sq * 4B\n\
         \x20   add.u64 %rd4, %rd4, %rd26;\n\
         \x20   add.u64 %rd5, %rd5, %rd26;\n\
         \x20   mul.lo.u64 %rd25, %rd24, %rd8; shl.b64 %rd26, %rd25, {};\n\
         \x20   add.u64 %rd1, %rd1, %rd26;\n\
         \x20   add.u64 %rd2, %rd2, %rd26;\n\
         \x20   shl.b32 %r8, %r5, 6; cvt.u64.u32 %rd9, %r8;    // q_block_base = q_tile * 64\n\
         \x20   mov.u64 %rd10, bwd_dq_smem;                     // smem_q\n\
         \x20   add.u64 %rd11, %rd10, {q_bytes};                // smem_do\n\
         \x20   add.u64 %rd12, %rd11, {q_bytes};                // smem_k\n\
         \x20   add.u64 %rd13, %rd12, {kv_bytes};               // smem_v\n\
         \x20   shl.b32 %r9, %r2, 4; add.u32 %r9, %r9, %r3;\n\
         \x20   cvt.u64.u32 %rd19, %r9; add.u64 %rd19, %rd9, %rd19; // g_q0\n\
         \x20   add.u64 %rd20, %rd19, 8;                            // g_q1\n\
         \x20   shl.b32 %r10, %r4, 1; cvt.u64.u32 %rd21, %r10;      // k_col_lane\n\
         \x20   // Load lse[g_q0/g_q1] * log2(e) and D[g_q0/g_q1] once into 4 scalar regs!\n\
         \x20   mov.f32 %f{f_lse0}, 0f00000000; mov.f32 %f{f_lse1}, 0f00000000;\n\
         \x20   mov.f32 %f{f_d0},   0f00000000; mov.f32 %f{f_d1},   0f00000000;\n\
         \x20   setp.lt.u64 %p9,  %rd19, %rd7;\n\
         \x20   setp.lt.u64 %p10, %rd20, %rd7;\n\
         \x20   shl.b64 %rd27, %rd19, 2; shl.b64 %rd28, %rd20, 2;\n\
         \x20   add.u64 %rd29, %rd4, %rd27; @%p9  ld.global.f32 %f{f_lse0}, [%rd29];\n\
         \x20   add.u64 %rd29, %rd4, %rd28; @%p10 ld.global.f32 %f{f_lse1}, [%rd29];\n\
         \x20   mul.f32 %f{f_lse0}, %f{f_lse0}, 0f3FB8AA3B; // lse_log2\n\
         \x20   mul.f32 %f{f_lse1}, %f{f_lse1}, 0f3FB8AA3B;\n\
         \x20   add.u64 %rd29, %rd5, %rd27; @%p9  ld.global.f32 %f{f_d0},   [%rd29];\n\
         \x20   add.u64 %rd29, %rd5, %rd28; @%p10 ld.global.f32 %f{f_d1},   [%rd29];",
        d_shift + 1,
        d_shift + out_shift,
        d_shift + 1
    );

    for i in 0..n_o_regs {
        let _ = writeln!(&mut body, "    mov.f32 %f{i}, 0f00000000;");
    }

    // `cp.async` base offsets (`%rd14` smem_cp_off, `%rd15` g_cp_off, `%rd16` row0)
    let (cp_q_iters, cp_kv_iters, cp_row_step): (usize, usize, usize) =
        if head_dim == 64 { (4, 2, 16) } else { (8, 4, 8) };
    let (tid_sh, cvec_mask): (usize, usize) = if head_dim == 64 { (3, 7) } else { (4, 15) };
    let _ = writeln!(
        &mut body,
        "    shr.u32 %r11, %r0, {tid_sh};\n\
         \x20   and.b32 %r12, %r0, {cvec_mask};\n\
         \x20   and.b32 %r13, %r11, 7; xor.b32 %r14, %r12, %r13;\n\
         \x20   shl.b32 %r15, %r11, {row_shift}; shl.b32 %r16, %r14, 4; or.b32 %r15, %r15, %r16;\n\
         \x20   cvt.u64.u32 %rd14, %r15;         // smem_cp_off\n\
         \x20   shl.b32 %r15, %r11, {row_shift}; shl.b32 %r16, %r12, 4; or.b32 %r15, %r15, %r16;\n\
         \x20   cvt.u64.u32 %rd15, %r15;         // g_cp_off_bytes\n\
         \x20   cvt.u64.u32 %rd16, %r11;         // row0"
    );

    // Precompute warp `ldmatrix` base addresses:
    // `%rd17` Q, `%rd18` dO, `%rd22` K (row-major for S=Q@K^T), `%rd23` V (row-major for dP=dO@V^T), `%rd39` K (trans for dQ+=dS@K)
    let _ = writeln!(
        &mut body,
        "    shl.b32 %r17, %r2, 4; and.b32 %r18, %r1, 15; add.u32 %r17, %r17, %r18;\n\
         \x20   shr.u32 %r19, %r1, 4; and.b32 %r19, %r19, 1;\n\
         \x20   and.b32 %r20, %r17, 7; xor.b32 %r21, %r19, %r20;\n\
         \x20   shl.b32 %r22, %r17, {row_shift}; shl.b32 %r23, %r21, 4; or.b32 %r22, %r22, %r23;\n\
         \x20   cvt.u64.u32 %rd17, %r22; add.u64 %rd17, %rd10, %rd17; // smem_q_ld0\n\
         \x20   add.u64 %rd18, %rd17, {q_bytes};                      // smem_do_ld0\n\
         \x20   and.b32 %r17, %r1, 7; shr.u32 %r18, %r1, 1; and.b32 %r18, %r18, 8; add.u32 %r17, %r17, %r18;\n\
         \x20   shr.u32 %r19, %r1, 3; and.b32 %r19, %r19, 1;\n\
         \x20   and.b32 %r20, %r17, 7; xor.b32 %r21, %r19, %r20;\n\
         \x20   shl.b32 %r22, %r17, {row_shift}; shl.b32 %r23, %r21, 4; or.b32 %r22, %r22, %r23;\n\
         \x20   cvt.u64.u32 %rd22, %r22; add.u64 %rd22, %rd12, %rd22; // smem_k_ld0\n\
         \x20   add.u64 %rd23, %rd22, {kv_bytes};                     // smem_v_ld0\n\
         \x20   and.b32 %r17, %r1, 15;\n\
         \x20   shr.u32 %r19, %r1, 4; and.b32 %r19, %r19, 1;\n\
         \x20   and.b32 %r20, %r17, 7; xor.b32 %r21, %r19, %r20;\n\
         \x20   shl.b32 %r22, %r17, {row_shift}; shl.b32 %r23, %r21, 4; or.b32 %r22, %r22, %r23;\n\
         \x20   cvt.u64.u32 %rd39, %r22; add.u64 %rd39, %rd12, %rd39; // smem_k_trans_ld0"
    );

    let emit_cp = |body: &mut String, g_base: &str, tile_row: &str, max_r: &str, s_base_r: &str, iters: usize| {
        let _ = writeln!(
            body,
            "    add.u64 %rd27, {tile_row}, %rd16;\n\
             \x20   shl.b64 %rd28, {tile_row}, {row_shift}; add.u64 %rd28, {g_base}, %rd28; add.u64 %rd28, %rd28, %rd15;\n\
             \x20   add.u64 %rd29, {s_base_r}, %rd14;"
        );
        for j in 0..iters {
            let _ = writeln!(
                body,
                "    setp.lt.u64 %p0, %rd27, {max_r};\n\
                 \x20   selp.u32 %r28, 16, 0, %p0;\n\
                 \x20   selp.u64 %rd30, %rd28, {g_base}, %p0;\n\
                 \x20   cp.async.cg.shared.global [%rd29], [%rd30], 16, %r28;"
            );
            if j + 1 < iters {
                let _ = writeln!(
                    body,
                    "    add.u64 %rd27, %rd27, {cp_row_step}; add.u64 %rd28, %rd28, 2048; add.u64 %rd29, %rd29, 2048;"
                );
            }
        }
    };

    // Prologue: load Q and dO tiles (`64 x D`) ONCE!
    emit_cp(&mut body, "%rd0", "%rd9", "%rd7", "%rd10", cp_q_iters);
    emit_cp(&mut body, "%rd3", "%rd9", "%rd7", "%rd11", cp_q_iters);
    let _ = writeln!(&mut body, "    cp.async.commit_group;\n    cp.async.wait_group 0;\n    bar.sync 0;");

    // Compute `n_kv_tiles` (`%rd34`) for `Bc = 32`
    if plan.causal {
        let _ = writeln!(
            &mut body,
            "    add.u64 %rd25, %rd9, 64; min.u64 %rd25, %rd25, %rd8;\n\
             \x20   add.u64 %rd34, %rd25, 31; shr.u64 %rd34, %rd34, 5;"
        );
    } else {
        let _ = writeln!(&mut body, "    add.u64 %rd34, %rd8, 31; shr.u64 %rd34, %rd34, 5;");
    }

    let k_row16_bytes = 16 * row_bytes;
    let n_ks = head_dim / 16;
    let n_dp = head_dim / 16;

    // Main KV loop (`t = 0 .. n_kv_tiles - 1`, `Bc = 32`)
    let _ = writeln!(
        &mut body,
        "    mov.u64 %rd35, 0;\n\
         L_DQ_KVLOOP:\n\
         \x20   setp.ge.u64 %p1, %rd35, %rd34;\n\
         \x20   @%p1 bra L_DQ_DONE;\n\
         \x20   shl.b64 %rd36, %rd35, 5;         // k_block_base = t * 32"
    );
    emit_cp(&mut body, "%rd1", "%rd36", "%rd8", "%rd12", cp_kv_iters);
    emit_cp(&mut body, "%rd2", "%rd36", "%rd8", "%rd13", cp_kv_iters);
    let _ = writeln!(&mut body, "    cp.async.commit_group;\n    cp.async.wait_group 0;\n    bar.sync 0;");

    // 1. S[16x32] = Q @ K^T and dP[16x32] = dO @ V^T
    for i in 0..16 {
        let _ = writeln!(&mut body, "    mov.f32 %f{}, 0f00000000; mov.f32 %f{}, 0f00000000;", s_base + i, dp_base + i);
    }
    for ks in 0..n_ks {
        let xoff = ks * 32;
        // S += Q_ks @ K_ks^T (`2` pairs of 16 K-rows = 4 N-tiles)
        if ks == 0 {
            let _ = writeln!(&mut body, "    mov.u64 %rd31, %rd17; mov.u64 %rd32, %rd22;");
        } else {
            let _ = writeln!(&mut body, "    xor.b64 %rd31, %rd17, {xoff}; xor.b64 %rd32, %rd22, {xoff};");
        }
        let _ = writeln!(
            &mut body,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r32, %r33, %r34, %r35}}, [%rd31];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r40, %r41, %r42, %r43}}, [%rd32];\n\
             \x20   add.u64 %rd33, %rd32, {k_row16_bytes};\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r44, %r45, %r46, %r47}}, [%rd33];"
        );
        for ni in 0..4 {
            let d0 = s_base + ni * 4;
            let b0 = 40 + ni * 2;
            let _ = writeln!(
                &mut body,
                "    mma.sync.aligned.m16n8k16.row.col.f32.{mma_in_ty}.f32 {{%f{}, %f{}, %f{}, %f{}}}, {{%r32, %r33, %r34, %r35}}, {{%r{}, %r{}}}, {{%f{}, %f{}, %f{}, %f{}}};",
                d0, d0 + 1, d0 + 2, d0 + 3, b0, b0 + 1, d0, d0 + 1, d0 + 2, d0 + 3
            );
        }
        // dP += dO_ks @ V_ks^T
        if ks == 0 {
            let _ = writeln!(&mut body, "    add.u64 %rd31, %rd17, {kv_bytes}; add.u64 %rd32, %rd22, {q_bytes};");
        } else {
            let _ = writeln!(&mut body, "    add.u64 %rd31, %rd17, {kv_bytes}; xor.b64 %rd31, %rd31, {xoff}; add.u64 %rd32, %rd22, {q_bytes}; xor.b64 %rd32, %rd32, {xoff};");
        }
        let _ = writeln!(
            &mut body,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r32, %r33, %r34, %r35}}, [%rd31];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r40, %r41, %r42, %r43}}, [%rd32];\n\
             \x20   add.u64 %rd33, %rd32, {k_row16_bytes};\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r44, %r45, %r46, %r47}}, [%rd33];"
        );
        for ni in 0..4 {
            let d0 = dp_base + ni * 4;
            let b0 = 40 + ni * 2;
            let _ = writeln!(
                &mut body,
                "    mma.sync.aligned.m16n8k16.row.col.f32.{mma_in_ty}.f32 {{%f{}, %f{}, %f{}, %f{}}}, {{%r32, %r33, %r34, %r35}}, {{%r{}, %r{}}}, {{%f{}, %f{}, %f{}, %f{}}};",
                d0, d0 + 1, d0 + 2, d0 + 3, b0, b0 + 1, d0, d0 + 1, d0 + 2, d0 + 3
            );
        }
    }

    // 2. Compute `P = exp2(S * scale_log2 - lse_log2)` (masked to 0.0 out-of-bounds/causal) & `dS = P * (dP - D_i)`!
    let _ = writeln!(&mut body, "    add.u64 %rd37, %rd36, %rd21;");
    for ni in 0..4 {
        let s0 = s_base + ni * 4;
        let dp0 = dp_base + ni * 4;
        let col0 = ni * 8;
        let col1 = col0 + 1;
        let _ = writeln!(
            &mut body,
            "    add.u64 %rd31, %rd37, {col0}; add.u64 %rd32, %rd37, {col1};\n\
             \x20   setp.lt.u64 %p3, %rd31, %rd8; setp.lt.u64 %p4, %rd32, %rd8;"
        );
        if plan.causal {
            let _ = writeln!(
                &mut body,
                "    setp.le.u64 %p5, %rd31, %rd19; and.pred %p5, %p5, %p3;\n\
                 \x20   setp.le.u64 %p6, %rd32, %rd19; and.pred %p6, %p6, %p4;\n\
                 \x20   setp.le.u64 %p7, %rd31, %rd20; and.pred %p7, %p7, %p3;\n\
                 \x20   setp.le.u64 %p8, %rd32, %rd20; and.pred %p8, %p8, %p4;"
            );
        } else {
            let _ = writeln!(
                &mut body,
                "    mov.pred %p5, %p3; mov.pred %p6, %p4; mov.pred %p7, %p3; mov.pred %p8, %p4;"
            );
        }
        for (sub, (pred, lse_r, d_r)) in [
            (0, ("%p5", f_lse0, f_d0)),
            (1, ("%p6", f_lse0, f_d0)),
            (2, ("%p7", f_lse1, f_d1)),
            (3, ("%p8", f_lse1, f_d1)),
        ] {
            let sr = s0 + sub;
            let dpr = dp0 + sub;
            let _ = writeln!(
                &mut body,
                "    mul.f32 %f{sr}, %f{sr}, %f{f_scale_log2}; sub.f32 %f{sr}, %f{sr}, %f{lse_r}; ex2.approx.f32 %f{sr}, %f{sr};\n\
                 \x20   selp.f32 %f{sr}, %f{sr}, 0f00000000, {pred};\n\
                 \x20   sub.f32 %f{dpr}, %f{dpr}, %f{d_r}; mul.f32 %f{dpr}, %f{sr}, %f{dpr};"
            );
        }
    }

    // 3. `dQ[16xD] += dS[16x32] @ K[32xD]` directly in registers (ZERO SMEM round-trip for dS!)
    for ks in 0..2 {
        let p0 = dp_base + (ks * 2) * 4;
        let p4 = dp_base + (ks * 2 + 1) * 4;
        let _ = writeln!(
            &mut body,
            "    cvt.rn.{pack_ty}.f32 %r32, %f{}, %f{};\n\
             \x20   cvt.rn.{pack_ty}.f32 %r33, %f{}, %f{};\n\
             \x20   cvt.rn.{pack_ty}.f32 %r34, %f{}, %f{};\n\
             \x20   cvt.rn.{pack_ty}.f32 %r35, %f{}, %f{};",
            p0 + 1, p0, p0 + 3, p0 + 2, p4 + 1, p4, p4 + 3, p4 + 2
        );
        if ks == 0 {
            let _ = writeln!(&mut body, "    mov.u64 %rd32, %rd39;");
        } else {
            let _ = writeln!(&mut body, "    add.u64 %rd32, %rd39, {k_row16_bytes};");
        }
        let _ = writeln!(&mut body, "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%r40, %r41, %r42, %r43}}, [%rd32];");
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
                    o0, o0 + 1, o0 + 2, o0 + 3, b0, b0 + 1, o0, o0 + 1, o0 + 2, o0 + 3
                );
            }
        }
    }

    let _ = writeln!(
        &mut body,
        "    bar.sync 0;\n\
         \x20   add.u64 %rd35, %rd35, 1;\n\
         \x20   bra L_DQ_KVLOOP;\n\
         L_DQ_DONE:\n\
         \x20   shl.b64 %rd37, %rd19, {};\n\
         \x20   shl.b64 %rd38, %rd20, {};\n\
         \x20   shl.b64 %rd33, %rd21, {out_shift};\n\
         \x20   add.u64 %rd37, %rd6, %rd37; add.u64 %rd37, %rd37, %rd33;\n\
         \x20   add.u64 %rd38, %rd6, %rd38; add.u64 %rd38, %rd38, %rd33;",
        d_shift + out_shift,
        d_shift + out_shift
    );
    for di in 0..n_d_tiles {
        let o0 = di * 4;
        let col_bytes = (di * 8) << out_shift;
        let _ = writeln!(
            &mut body,
            "    mul.f32 %f{}, %f{}, %f{f_scale_raw}; mul.f32 %f{}, %f{}, %f{f_scale_raw};\n\
             \x20   mul.f32 %f{}, %f{}, %f{f_scale_raw}; mul.f32 %f{}, %f{}, %f{f_scale_raw};",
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
                    "    cvt.rn.bf16x2.f32 %r29, %f{}, %f{}; cvt.rn.bf16x2.f32 %r30, %f{}, %f{};\n\
                     \x20   @%p9  st.global.u32 [%rd37+{col_bytes}], %r29;\n\
                     \x20   @%p10 st.global.u32 [%rd38+{col_bytes}], %r30;",
                    o0 + 1, o0, o0 + 3, o0 + 2
                );
            }
            ElemTy::F16 => {
                let _ = writeln!(
                    &mut body,
                    "    cvt.rn.f16x2.f32 %r29, %f{}, %f{}; cvt.rn.f16x2.f32 %r30, %f{}, %f{};\n\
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
    let _ = writeln!(
        out,
        ".visible .entry {entry_name}(\n\
         \x20   .param .u64 p_q,\n\
         \x20   .param .u64 p_k,\n\
         \x20   .param .u64 p_v,\n\
         \x20   .param .u64 p_do,\n\
         \x20   .param .u64 p_lse,\n\
         \x20   .param .u64 p_delta,\n\
         \x20   .param .u64 p_dq,\n\
         \x20   .param .u64 p_sq,\n\
         \x20   .param .u64 p_sk,\n\
         \x20   .param .f32 p_scale\n\
         ) {{\n\
         \x20   .shared .align 256 .b8 bwd_dq_smem[{smem_total}];"
    );
    out.push_str(&regs);
    out.push_str(&body);
    let _ = writeln!(out, "}}\n");
}

/// Kernel 3: `{fname}_bwd_dkv_{64|128}` — Split-KV Tensor Core `dK, dV` (`Bc = 64, Br = 32`, 128 threads,
/// `24 KiB` SMEM for `D=64`, `48 KiB` SMEM for `D=128`, ZERO `atomicAdd`, 100% deterministic!).
fn emit_ptx_bwd_dkv_tc(
    out: &mut String,
    func: &Function,
    plan: &TensorCoreFlashAttnBwdPlan,
    head_dim: usize,
    compute_regs_fn: fn(&str) -> String,
) {
    let fname = &func.name;
    let entry_name = format!("{fname}_bwd_dkv_{head_dim}");
    let kv_bytes: usize = 64 * head_dim * 2; // 8192 or 16384
    let q_bytes: usize = 32 * head_dim * 2; // 4096 or 8192
    let smem_total: usize = kv_bytes * 2 + q_bytes * 2; // 24576 or 49152
    let row_bytes: usize = head_dim * 2;
    let row_shift: usize = if head_dim == 64 { 7 } else { 8 };
    let d_shift: usize = if head_dim == 64 { 6 } else { 7 };

    let mma_in_ty = if plan.in_elem == ElemTy::BF16 { "bf16.bf16" } else { "f16.f16" };
    let pack_ty = if plan.in_elem == ElemTy::BF16 { "bf16x2" } else { "f16x2" };
    let out_shift: usize = if plan.out_elem == ElemTy::F32 { 2 } else { 1 };
    let n_d_tiles = head_dim / 8;
    let n_o_regs = n_d_tiles * 4; // 32 or 64
    let dk_base = 0usize; // `%f0..%f{n_o_regs-1}`
    let dv_base = n_o_regs; // `%f{n_o_regs}..%f{2*n_o_regs-1}`
    let s_base = 2 * n_o_regs; // 16 regs for S^T / P^T
    let dp_base = s_base + 16; // 16 regs for dP^T / dS^T
    let f_scale_raw = dp_base + 16;
    let f_scale_log2 = dp_base + 17;
    let f_lse_a = dp_base + 18;
    let f_lse_b = dp_base + 19;
    let f_d_a = dp_base + 20;
    let f_d_b = dp_base + 21;

    let mut body = String::with_capacity(32768);
    let _ = writeln!(
        &mut body,
        "    // Phase4.5C TensorCore FlashAttention-2 Backward dK/dV (0-spill reg-tight): Bc=64 Br=32 D={head_dim} causal={}\n\
         \x20   ld.param.u64 %rd0, [p_q];\n\
         \x20   ld.param.u64 %rd1, [p_k];\n\
         \x20   ld.param.u64 %rd2, [p_v];\n\
         \x20   ld.param.u64 %rd3, [p_do];\n\
         \x20   ld.param.u64 %rd4, [p_lse];\n\
         \x20   ld.param.u64 %rd5, [p_delta];\n\
         \x20   ld.param.u64 %rd7, [p_sq];\n\
         \x20   ld.param.u64 %rd8, [p_sk];\n\
         \x20   ld.param.f32 %f{f_scale_log2}, [p_scale];\n\
         \x20   mul.f32 %f{f_scale_log2}, %f{f_scale_log2}, 0f3FB8AA3B;\n\
         \x20   mov.u32 %r0, %tid.x;\n\
         \x20   and.b32 %r1, %r0, 31;\n\
         \x20   shr.u32 %r2, %r0, 5;\n\
         \x20   shr.u32 %r3, %r1, 2;\n\
         \x20   and.b32 %r4, %r1, 3;\n\
         \x20   mov.u32 %r5, %ctaid.x;           // k_tile (natural order = longest causal first!)\n\
         \x20   mov.u32 %r6, %ctaid.y; cvt.u64.u32 %rd24, %r6; // h\n\
         \x20   mul.lo.u64 %rd25, %rd24, %rd7; shl.b64 %rd26, %rd25, {};\n\
         \x20   add.u64 %rd0, %rd0, %rd26; add.u64 %rd3, %rd3, %rd26;\n\
         \x20   shl.b64 %rd26, %rd25, 2;\n\
         \x20   add.u64 %rd4, %rd4, %rd26; add.u64 %rd5, %rd5, %rd26;\n\
         \x20   mul.lo.u64 %rd25, %rd24, %rd8; shl.b64 %rd26, %rd25, {};\n\
         \x20   add.u64 %rd1, %rd1, %rd26; add.u64 %rd2, %rd2, %rd26;\n\
         \x20   shl.b32 %r8, %r5, 6; cvt.u64.u32 %rd9, %r8;    // k_block_base = k_tile * 64\n\
         \x20   mov.u64 %rd10, bwd_dkv_smem;                    // smem_k (64xD)\n\
         \x20   add.u64 %rd11, %rd10, {kv_bytes};               // smem_v (64xD)\n\
         \x20   add.u64 %rd12, %rd11, {kv_bytes};               // smem_q (32xD)\n\
         \x20   shl.b32 %r9, %r2, 4; add.u32 %r9, %r9, %r3;\n\
         \x20   cvt.u64.u32 %rd19, %r9; add.u64 %rd19, %rd9, %rd19; // g_k0\n\
         \x20   shl.b32 %r10, %r4, 1; cvt.u64.u32 %rd21, %r10;      // q_col_lane",
        plan.causal,
        d_shift + 1,
        d_shift + 1
    );

    for i in 0..(2 * n_o_regs) {
        let _ = writeln!(&mut body, "    mov.f32 %f{i}, 0f00000000;");
    }

    let (cp_kv_iters, cp_q_iters, cp_row_step): (usize, usize, usize) =
        if head_dim == 64 { (4, 2, 16) } else { (8, 4, 8) };
    let (tid_sh, cvec_mask): (usize, usize) = if head_dim == 64 { (3, 7) } else { (4, 15) };
    let _ = writeln!(
        &mut body,
        "    shr.u32 %r11, %r0, {tid_sh};\n\
         \x20   and.b32 %r12, %r0, {cvec_mask};\n\
         \x20   and.b32 %r13, %r11, 7; xor.b32 %r14, %r12, %r13;\n\
         \x20   shl.b32 %r15, %r11, {row_shift}; shl.b32 %r16, %r14, 4; or.b32 %r15, %r15, %r16;\n\
         \x20   cvt.u64.u32 %rd14, %r15;\n\
         \x20   shl.b32 %r15, %r11, {row_shift}; shl.b32 %r16, %r12, 4; or.b32 %r15, %r15, %r16;\n\
         \x20   cvt.u64.u32 %rd15, %r15;\n\
         \x20   cvt.u64.u32 %rd16, %r11;"
    );

    // Warp `ldmatrix` bases:
    // `%rd17` K (16xD), `%rd18` V (16xD), `%rd22` Q (row-major), `%rd23` dO (row-major),
    // `%rd39` Q (trans), `%rd41` dO (trans)
    let _ = writeln!(
        &mut body,
        "    shl.b32 %r17, %r2, 4; and.b32 %r18, %r1, 15; add.u32 %r17, %r17, %r18;\n\
         \x20   shr.u32 %r19, %r1, 4; and.b32 %r19, %r19, 1;\n\
         \x20   and.b32 %r20, %r17, 7; xor.b32 %r21, %r19, %r20;\n\
         \x20   shl.b32 %r22, %r17, {row_shift}; shl.b32 %r23, %r21, 4; or.b32 %r22, %r22, %r23;\n\
         \x20   cvt.u64.u32 %rd17, %r22; add.u64 %rd17, %rd10, %rd17; // smem_k_ld0\n\
         \x20   and.b32 %r17, %r1, 7; shr.u32 %r18, %r1, 1; and.b32 %r18, %r18, 8; add.u32 %r17, %r17, %r18;\n\
         \x20   shr.u32 %r19, %r1, 3; and.b32 %r19, %r19, 1;\n\
         \x20   and.b32 %r20, %r17, 7; xor.b32 %r21, %r19, %r20;\n\
         \x20   shl.b32 %r22, %r17, {row_shift}; shl.b32 %r23, %r21, 4; or.b32 %r22, %r22, %r23;\n\
         \x20   cvt.u64.u32 %rd22, %r22; add.u64 %rd22, %rd12, %rd22; // smem_q_ld0\n\
         \x20   and.b32 %r17, %r1, 15;\n\
         \x20   shr.u32 %r19, %r1, 4; and.b32 %r19, %r19, 1;\n\
         \x20   and.b32 %r20, %r17, 7; xor.b32 %r21, %r19, %r20;\n\
         \x20   shl.b32 %r22, %r17, {row_shift}; shl.b32 %r23, %r21, 4; or.b32 %r22, %r22, %r23;\n\
         \x20   cvt.u64.u32 %rd39, %r22; add.u64 %rd39, %rd12, %rd39; // smem_q_trans_ld0"
    );

    let emit_cp = |body: &mut String, g_base: &str, tile_row: &str, max_r: &str, s_base_r: &str, iters: usize| {
        let _ = writeln!(
            body,
            "    add.u64 %rd27, {tile_row}, %rd16;\n\
             \x20   shl.b64 %rd28, {tile_row}, {row_shift}; add.u64 %rd28, {g_base}, %rd28; add.u64 %rd28, %rd28, %rd15;\n\
             \x20   add.u64 %rd29, {s_base_r}, %rd14;"
        );
        for j in 0..iters {
            let _ = writeln!(
                body,
                "    setp.lt.u64 %p0, %rd27, {max_r};\n\
                 \x20   selp.u32 %r28, 16, 0, %p0;\n\
                 \x20   selp.u64 %rd30, %rd28, {g_base}, %p0;\n\
                 \x20   cp.async.cg.shared.global [%rd29], [%rd30], 16, %r28;"
            );
            if j + 1 < iters {
                let _ = writeln!(
                    body,
                    "    add.u64 %rd27, %rd27, {cp_row_step}; add.u64 %rd28, %rd28, 2048; add.u64 %rd29, %rd29, 2048;"
                );
            }
        }
    };

    // Prologue: load K and V (`64 x D`) ONCE!
    emit_cp(&mut body, "%rd1", "%rd9", "%rd8", "%rd10", cp_kv_iters);
    emit_cp(&mut body, "%rd2", "%rd9", "%rd8", "%rd11", cp_kv_iters);
    let _ = writeln!(&mut body, "    cp.async.commit_group;\n    cp.async.wait_group 0;\n    bar.sync 0;");

    // Q-tile loop range (`Br = 32`): causal starts at `t_start = k_block_base >> 5` (halves FLOPs!)
    let _ = writeln!(&mut body, "    add.u64 %rd34, %rd7, 31; shr.u64 %rd34, %rd34, 5; // n_q_tiles");
    if plan.causal {
        let _ = writeln!(&mut body, "    shr.u64 %rd35, %rd9, 5; // t = k_block_base / 32");
    } else {
        let _ = writeln!(&mut body, "    mov.u64 %rd35, 0;");
    }

    let q_row16_bytes = 16 * row_bytes;
    let n_ks = head_dim / 16;
    let n_dp = head_dim / 16;

    let _ = writeln!(
        &mut body,
        "L_DKV_QLOOP:\n\
         \x20   setp.ge.u64 %p1, %rd35, %rd34;\n\
         \x20   @%p1 bra L_DKV_DONE;\n\
         \x20   shl.b64 %rd36, %rd35, 5;         // q_block_base = t * 32"
    );
    emit_cp(&mut body, "%rd0", "%rd36", "%rd7", "%rd12", cp_q_iters);
    let _ = writeln!(&mut body, "    add.u64 %rd31, %rd12, {q_bytes};");
    emit_cp(&mut body, "%rd3", "%rd36", "%rd7", "%rd31", cp_q_iters);
    let _ = writeln!(&mut body, "    cp.async.commit_group;\n    cp.async.wait_group 0;\n    bar.sync 0;");

    // 1. S^T[16x32] = K @ Q^T and dP^T[16x32] = V @ dO^T
    for i in 0..16 {
        let _ = writeln!(&mut body, "    mov.f32 %f{}, 0f00000000; mov.f32 %f{}, 0f00000000;", s_base + i, dp_base + i);
    }
    for ks in 0..n_ks {
        let xoff = ks * 32;
        if ks == 0 {
            let _ = writeln!(&mut body, "    mov.u64 %rd31, %rd17; mov.u64 %rd32, %rd22;");
        } else {
            let _ = writeln!(&mut body, "    xor.b64 %rd31, %rd17, {xoff}; xor.b64 %rd32, %rd22, {xoff};");
        }
        let _ = writeln!(
            &mut body,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r32, %r33, %r34, %r35}}, [%rd31];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r40, %r41, %r42, %r43}}, [%rd32];\n\
             \x20   add.u64 %rd33, %rd32, {q_row16_bytes};\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r44, %r45, %r46, %r47}}, [%rd33];"
        );
        for ni in 0..4 {
            let d0 = s_base + ni * 4;
            let b0 = 40 + ni * 2;
            let _ = writeln!(
                &mut body,
                "    mma.sync.aligned.m16n8k16.row.col.f32.{mma_in_ty}.f32 {{%f{}, %f{}, %f{}, %f{}}}, {{%r32, %r33, %r34, %r35}}, {{%r{}, %r{}}}, {{%f{}, %f{}, %f{}, %f{}}};",
                d0, d0 + 1, d0 + 2, d0 + 3, b0, b0 + 1, d0, d0 + 1, d0 + 2, d0 + 3
            );
        }
        if ks == 0 {
            let _ = writeln!(&mut body, "    add.u64 %rd31, %rd17, {kv_bytes}; add.u64 %rd32, %rd22, {q_bytes};");
        } else {
            let _ = writeln!(&mut body, "    add.u64 %rd31, %rd17, {kv_bytes}; xor.b64 %rd31, %rd31, {xoff}; add.u64 %rd32, %rd22, {q_bytes}; xor.b64 %rd32, %rd32, {xoff};");
        }
        let _ = writeln!(
            &mut body,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r32, %r33, %r34, %r35}}, [%rd31];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r40, %r41, %r42, %r43}}, [%rd32];\n\
             \x20   add.u64 %rd33, %rd32, {q_row16_bytes};\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r44, %r45, %r46, %r47}}, [%rd33];"
        );
        for ni in 0..4 {
            let d0 = dp_base + ni * 4;
            let b0 = 40 + ni * 2;
            let _ = writeln!(
                &mut body,
                "    mma.sync.aligned.m16n8k16.row.col.f32.{mma_in_ty}.f32 {{%f{}, %f{}, %f{}, %f{}}}, {{%r32, %r33, %r34, %r35}}, {{%r{}, %r{}}}, {{%f{}, %f{}, %f{}, %f{}}};",
                d0, d0 + 1, d0 + 2, d0 + 3, b0, b0 + 1, d0, d0 + 1, d0 + 2, d0 + 3
            );
        }
    }

    // 2. Load L1-cached `lse[g_q]`, `D[g_q]` and compute `P^T` (in `s_base`) & `dS^T` (in `dp_base`)!
    let _ = writeln!(&mut body, "    add.u64 %rd37, %rd36, %rd21;");
    for ni in 0..4 {
        let s0 = s_base + ni * 4;
        let dp0 = dp_base + ni * 4;
        let col0 = ni * 8;
        let col1 = col0 + 1;
        let _ = writeln!(
            &mut body,
            "    add.u64 %rd31, %rd37, {col0}; add.u64 %rd32, %rd37, {col1};\n\
             \x20   setp.lt.u64 %p3, %rd31, %rd7; setp.lt.u64 %p4, %rd32, %rd7;\n\
             \x20   mov.f32 %f{f_lse_a}, 0f00000000; mov.f32 %f{f_lse_b}, 0f00000000;\n\
             \x20   mov.f32 %f{f_d_a},   0f00000000; mov.f32 %f{f_d_b},   0f00000000;\n\
             \x20   shl.b64 %rd27, %rd31, 2; shl.b64 %rd28, %rd32, 2;\n\
             \x20   add.u64 %rd29, %rd4, %rd27; @%p3 ld.global.f32 %f{f_lse_a}, [%rd29];\n\
             \x20   add.u64 %rd29, %rd4, %rd28; @%p4 ld.global.f32 %f{f_lse_b}, [%rd29];\n\
             \x20   mul.f32 %f{f_lse_a}, %f{f_lse_a}, 0f3FB8AA3B;\n\
             \x20   mul.f32 %f{f_lse_b}, %f{f_lse_b}, 0f3FB8AA3B;\n\
             \x20   add.u64 %rd29, %rd5, %rd27; @%p3 ld.global.f32 %f{f_d_a},   [%rd29];\n\
             \x20   add.u64 %rd29, %rd5, %rd28; @%p4 ld.global.f32 %f{f_d_b},   [%rd29];"
        );
        if plan.causal {
            // Causal: valid iff g_k <= g_q (i.e., g_q >= g_k) and g_q < Sq!
            let _ = writeln!(
                &mut body,
                "    add.u64 %rd29, %rd19, 8;\n\
                 \x20   setp.le.u64 %p5, %rd19, %rd31; and.pred %p5, %p5, %p3;\n\
                 \x20   setp.le.u64 %p6, %rd19, %rd32; and.pred %p6, %p6, %p4;\n\
                 \x20   setp.le.u64 %p7, %rd29, %rd31; and.pred %p7, %p7, %p3;\n\
                 \x20   setp.le.u64 %p8, %rd29, %rd32; and.pred %p8, %p8, %p4;"
            );
        } else {
            let _ = writeln!(
                &mut body,
                "    mov.pred %p5, %p3; mov.pred %p6, %p4; mov.pred %p7, %p3; mov.pred %p8, %p4;"
            );
        }
        for (sub, (pred, lse_r, d_r)) in [
            (0, ("%p5", f_lse_a, f_d_a)),
            (1, ("%p6", f_lse_b, f_d_b)),
            (2, ("%p7", f_lse_a, f_d_a)),
            (3, ("%p8", f_lse_b, f_d_b)),
        ] {
            let sr = s0 + sub;
            let dpr = dp0 + sub;
            let _ = writeln!(
                &mut body,
                "    mul.f32 %f{sr}, %f{sr}, %f{f_scale_log2}; sub.f32 %f{sr}, %f{sr}, %f{lse_r}; ex2.approx.f32 %f{sr}, %f{sr};\n\
                 \x20   selp.f32 %f{sr}, %f{sr}, 0f00000000, {pred};\n\
                 \x20   sub.f32 %f{dpr}, %f{dpr}, %f{d_r}; mul.f32 %f{dpr}, %f{sr}, %f{dpr};"
            );
        }
    }

    // 3. `dV[16xD] += P^T[16x32] @ dO[32xD]` AND `dK[16xD] += dS^T[16x32] @ Q[32xD]` directly in registers!
    for ks in 0..2 {
        // 3a. dV += P^T @ dO
        let p0 = s_base + (ks * 2) * 4;
        let p4 = s_base + (ks * 2 + 1) * 4;
        let _ = writeln!(
            &mut body,
            "    cvt.rn.{pack_ty}.f32 %r32, %f{}, %f{}; cvt.rn.{pack_ty}.f32 %r33, %f{}, %f{};\n\
             \x20   cvt.rn.{pack_ty}.f32 %r34, %f{}, %f{}; cvt.rn.{pack_ty}.f32 %r35, %f{}, %f{};",
            p0 + 1, p0, p0 + 3, p0 + 2, p4 + 1, p4, p4 + 3, p4 + 2
        );
        if ks == 0 {
            let _ = writeln!(&mut body, "    add.u64 %rd32, %rd39, {q_bytes};");
        } else {
            let _ = writeln!(&mut body, "    add.u64 %rd32, %rd39, {};", q_bytes + q_row16_bytes);
        }
        let _ = writeln!(&mut body, "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%r40, %r41, %r42, %r43}}, [%rd32];");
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
                let o0 = dv_base + di * 4;
                let b0 = b_cur + sub * 2;
                let _ = writeln!(
                    &mut body,
                    "    mma.sync.aligned.m16n8k16.row.col.f32.{mma_in_ty}.f32 {{%f{}, %f{}, %f{}, %f{}}}, {{%r32, %r33, %r34, %r35}}, {{%r{}, %r{}}}, {{%f{}, %f{}, %f{}, %f{}}};",
                    o0, o0 + 1, o0 + 2, o0 + 3, b0, b0 + 1, o0, o0 + 1, o0 + 2, o0 + 3
                );
            }
        }

        // 3b. dK += dS^T @ Q
        let q0 = dp_base + (ks * 2) * 4;
        let q4 = dp_base + (ks * 2 + 1) * 4;
        let _ = writeln!(
            &mut body,
            "    cvt.rn.{pack_ty}.f32 %r32, %f{}, %f{}; cvt.rn.{pack_ty}.f32 %r33, %f{}, %f{};\n\
             \x20   cvt.rn.{pack_ty}.f32 %r34, %f{}, %f{}; cvt.rn.{pack_ty}.f32 %r35, %f{}, %f{};",
            q0 + 1, q0, q0 + 3, q0 + 2, q4 + 1, q4, q4 + 3, q4 + 2
        );
        if ks == 0 {
            let _ = writeln!(&mut body, "    mov.u64 %rd32, %rd39;");
        } else {
            let _ = writeln!(&mut body, "    add.u64 %rd32, %rd39, {q_row16_bytes};");
        }
        let _ = writeln!(&mut body, "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%r40, %r41, %r42, %r43}}, [%rd32];");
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
                let o0 = dk_base + di * 4;
                let b0 = b_cur + sub * 2;
                let _ = writeln!(
                    &mut body,
                    "    mma.sync.aligned.m16n8k16.row.col.f32.{mma_in_ty}.f32 {{%f{}, %f{}, %f{}, %f{}}}, {{%r32, %r33, %r34, %r35}}, {{%r{}, %r{}}}, {{%f{}, %f{}, %f{}, %f{}}};",
                    o0, o0 + 1, o0 + 2, o0 + 3, b0, b0 + 1, o0, o0 + 1, o0 + 2, o0 + 3
                );
            }
        }
    }

    let _ = writeln!(
        &mut body,
        "    bar.sync 0;\n\
         \x20   add.u64 %rd35, %rd35, 1;\n\
         \x20   bra L_DKV_QLOOP;\n\
         L_DKV_DONE:\n\
         \x20   ld.param.u64 %rd6, [p_dk];\n\
         \x20   ld.param.u64 %rd40, [p_dv];\n\
         \x20   ld.param.u64 %rd8, [p_sk];\n\
         \x20   ld.param.f32 %f{f_scale_raw}, [p_scale];\n\
         \x20   mov.u32 %r6, %ctaid.y; cvt.u64.u32 %rd24, %r6;\n\
         \x20   mul.lo.u64 %rd25, %rd24, %rd8; shl.b64 %rd26, %rd25, {};\n\
         \x20   add.u64 %rd6, %rd6, %rd26; add.u64 %rd40, %rd40, %rd26;\n\
         \x20   add.u64 %rd20, %rd19, 8;\n\
         \x20   setp.lt.u64 %p9,  %rd19, %rd8;\n\
         \x20   setp.lt.u64 %p10, %rd20, %rd8;\n\
         \x20   shl.b64 %rd37, %rd19, {};\n\
         \x20   shl.b64 %rd38, %rd20, {};\n\
         \x20   shl.b64 %rd33, %rd21, {out_shift};\n\
         \x20   add.u64 %rd37, %rd37, %rd33;\n\
         \x20   add.u64 %rd38, %rd38, %rd33;\n\
         \x20   add.u64 %rd27, %rd6, %rd37;  add.u64 %rd28, %rd6, %rd38;   // dK ptrs\n\
         \x20   add.u64 %rd29, %rd40, %rd37; add.u64 %rd30, %rd40, %rd38;  // dV ptrs",
        d_shift + out_shift,
        d_shift + out_shift,
        d_shift + out_shift
    );
    for di in 0..n_d_tiles {
        let k0 = dk_base + di * 4;
        let v0 = dv_base + di * 4;
        let col_bytes = (di * 8) << out_shift;
        let _ = writeln!(
            &mut body,
            "    mul.f32 %f{}, %f{}, %f{f_scale_raw}; mul.f32 %f{}, %f{}, %f{f_scale_raw};\n\
             \x20   mul.f32 %f{}, %f{}, %f{f_scale_raw}; mul.f32 %f{}, %f{}, %f{f_scale_raw};",
            k0, k0, k0 + 1, k0 + 1, k0 + 2, k0 + 2, k0 + 3, k0 + 3
        );
        match plan.out_elem {
            ElemTy::F32 => {
                let _ = writeln!(
                    &mut body,
                    "    @%p9  st.global.v2.f32 [%rd27+{col_bytes}], {{%f{}, %f{}}};\n\
                     \x20   @%p10 st.global.v2.f32 [%rd28+{col_bytes}], {{%f{}, %f{}}};\n\
                     \x20   @%p9  st.global.v2.f32 [%rd29+{col_bytes}], {{%f{}, %f{}}};\n\
                     \x20   @%p10 st.global.v2.f32 [%rd30+{col_bytes}], {{%f{}, %f{}}};",
                    k0, k0 + 1, k0 + 2, k0 + 3, v0, v0 + 1, v0 + 2, v0 + 3
                );
            }
            ElemTy::BF16 => {
                let _ = writeln!(
                    &mut body,
                    "    cvt.rn.bf16x2.f32 %r29, %f{}, %f{}; cvt.rn.bf16x2.f32 %r30, %f{}, %f{};\n\
                     \x20   @%p9  st.global.u32 [%rd27+{col_bytes}], %r29;\n\
                     \x20   @%p10 st.global.u32 [%rd28+{col_bytes}], %r30;\n\
                     \x20   cvt.rn.bf16x2.f32 %r29, %f{}, %f{}; cvt.rn.bf16x2.f32 %r30, %f{}, %f{};\n\
                     \x20   @%p9  st.global.u32 [%rd29+{col_bytes}], %r29;\n\
                     \x20   @%p10 st.global.u32 [%rd30+{col_bytes}], %r30;",
                    k0 + 1, k0, k0 + 3, k0 + 2, v0 + 1, v0, v0 + 3, v0 + 2
                );
            }
            ElemTy::F16 => {
                let _ = writeln!(
                    &mut body,
                    "    cvt.rn.f16x2.f32 %r29, %f{}, %f{}; cvt.rn.f16x2.f32 %r30, %f{}, %f{};\n\
                     \x20   @%p9  st.global.u32 [%rd27+{col_bytes}], %r29;\n\
                     \x20   @%p10 st.global.u32 [%rd28+{col_bytes}], %r30;\n\
                     \x20   cvt.rn.f16x2.f32 %r29, %f{}, %f{}; cvt.rn.f16x2.f32 %r30, %f{}, %f{};\n\
                     \x20   @%p9  st.global.u32 [%rd29+{col_bytes}], %r29;\n\
                     \x20   @%p10 st.global.u32 [%rd30+{col_bytes}], %r30;",
                    k0 + 1, k0, k0 + 3, k0 + 2, v0 + 1, v0, v0 + 3, v0 + 2
                );
            }
            _ => unreachable!(),
        }
    }
    let _ = writeln!(&mut body, "    ret;");

    let regs = compute_regs_fn(&body);
    let _ = writeln!(
        out,
        ".visible .entry {entry_name}(\n\
         \x20   .param .u64 p_q,\n\
         \x20   .param .u64 p_k,\n\
         \x20   .param .u64 p_v,\n\
         \x20   .param .u64 p_do,\n\
         \x20   .param .u64 p_lse,\n\
         \x20   .param .u64 p_delta,\n\
         \x20   .param .u64 p_dk,\n\
         \x20   .param .u64 p_dv,\n\
         \x20   .param .u64 p_sq,\n\
         \x20   .param .u64 p_sk,\n\
         \x20   .param .f32 p_scale\n\
         ) {{\n\
         \x20   .shared .align 256 .b8 bwd_dkv_smem[{smem_total}];"
    );
    out.push_str(&regs);
    out.push_str(&body);
    let _ = writeln!(out, "}}\n");
}

/// Arbitrary-`D` / unaligned GPU fallback (`_bwd_dq_fb` and `_bwd_dkv_fb`, 1 warp per row).
fn emit_ptx_bwd_fb(
    out: &mut String,
    func: &Function,
    plan: &TensorCoreFlashAttnBwdPlan,
    compute_regs_fn: fn(&str) -> String,
) {
    let fname = &func.name;
    let out_shift: usize = if plan.out_elem == ElemTy::F32 { 2 } else { 1 };
    let load_half = |body: &mut String, dst_f: &str, ptr_rd: &str| {
        if plan.in_elem == ElemTy::BF16 {
            let _ = writeln!(body, "    ld.global.u16 %r10, [{ptr_rd}]; shl.b32 %r10, %r10, 16; mov.b32 {dst_f}, %r10;");
        } else {
            let _ = writeln!(body, "    ld.global.b16 %rs0, [{ptr_rd}]; cvt.f32.f16 {dst_f}, %rs0;");
        }
    };
    let store_out = |body: &mut String, src_f: &str, ptr_rd: &str| match plan.out_elem {
        ElemTy::F32 => { let _ = writeln!(body, "    st.global.f32 [{ptr_rd}], {src_f};"); }
        ElemTy::BF16 => { let _ = writeln!(body, "    cvt.rn.bf16.f32 %rs1, {src_f}; st.global.b16 [{ptr_rd}], %rs1;"); }
        ElemTy::F16 => { let _ = writeln!(body, "    cvt.rn.f16.f32 %rs1, {src_f}; st.global.b16 [{ptr_rd}], %rs1;"); }
        _ => unreachable!(),
    };

    // 1. `_bwd_dq_fb`: Grid `(Sq, H, 1)`, Block `(32, 1, 1)`
    let mut b1 = String::with_capacity(4096);
    let _ = writeln!(
        &mut b1,
        "    ld.param.u64 %rd0, [p_q]; ld.param.u64 %rd1, [p_k]; ld.param.u64 %rd2, [p_v];\n\
         \x20   ld.param.u64 %rd3, [p_do]; ld.param.u64 %rd4, [p_lse]; ld.param.u64 %rd5, [p_delta];\n\
         \x20   ld.param.u64 %rd6, [p_dq]; ld.param.u64 %rd7, [p_sq]; ld.param.u64 %rd8, [p_sk]; ld.param.u64 %rd9, [p_d];\n\
         \x20   ld.param.f32 %f0, [p_scale];\n\
         \x20   mov.u32 %r0, %tid.x; cvt.u64.u32 %rd10, %r0;\n\
         \x20   mov.u32 %r1, %ctaid.x; cvt.u64.u32 %rd11, %r1; // i\n\
         \x20   mov.u32 %r2, %ctaid.y; cvt.u64.u32 %rd12, %r2; // h\n\
         \x20   mad.lo.u64 %rd13, %rd12, %rd7, %rd11;\n\
         \x20   shl.b64 %rd14, %rd13, 2;\n\
         \x20   add.u64 %rd15, %rd4, %rd14; ld.global.f32 %f1, [%rd15]; // lse\n\
         \x20   add.u64 %rd15, %rd5, %rd14; ld.global.f32 %f2, [%rd15]; // D_i\n\
         \x20   mul.lo.u64 %rd16, %rd13, %rd9; shl.b64 %rd17, %rd16, 1;\n\
         \x20   add.u64 %rd18, %rd0, %rd17; // q_row\n\
         \x20   add.u64 %rd19, %rd3, %rd17; // do_row\n\
         \x20   shl.b64 %rd17, %rd16, {out_shift}; add.u64 %rd20, %rd6, %rd17; // dq_row\n\
         \x20   mul.lo.u64 %rd21, %rd12, %rd8; mul.lo.u64 %rd21, %rd21, %rd9; shl.b64 %rd21, %rd21, 1;\n\
         \x20   add.u64 %rd1, %rd1, %rd21; add.u64 %rd2, %rd2, %rd21;\n\
         \x20   shl.b64 %rd22, %rd9, 1; // D * 2"
    );
    if plan.causal {
        let _ = writeln!(&mut b1, "    add.u64 %rd23, %rd11, 1; min.u64 %rd23, %rd23, %rd8;");
    } else {
        let _ = writeln!(&mut b1, "    mov.u64 %rd23, %rd8;");
    }
    let _ = writeln!(
        &mut b1,
        "    mov.u64 %rd24, 0;\n\
         L_DQFB_CHUNK:\n\
         \x20   setp.ge.u64 %p0, %rd24, %rd9; @%p0 bra L_DQFB_DONE;\n\
         \x20   add.u64 %rd25, %rd24, %rd10; setp.lt.u64 %p1, %rd25, %rd9;\n\
         \x20   mov.f32 %f10, 0f00000000;\n\
         \x20   mov.u64 %rd26, 0;\n\
         L_DQFB_J:\n\
         \x20   setp.ge.u64 %p2, %rd26, %rd23; @%p2 bra L_DQFB_JEND;\n\
         \x20   mul.lo.u64 %rd27, %rd26, %rd22; add.u64 %rd28, %rd1, %rd27; add.u64 %rd29, %rd2, %rd27;\n\
         \x20   mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000;\n\
         \x20   mov.u64 %rd30, %rd10;\n\
         L_DQFB_D:\n\
         \x20   setp.ge.u64 %p3, %rd30, %rd9; @%p3 bra L_DQFB_DEND;\n\
         \x20   shl.b64 %rd31, %rd30, 1;\n\
         \x20   add.u64 %rd32, %rd18, %rd31; add.u64 %rd33, %rd28, %rd31;"
    );
    load_half(&mut b1, "%f5", "%rd32");
    load_half(&mut b1, "%f6", "%rd33");
    let _ = writeln!(&mut b1, "    fma.rn.f32 %f3, %f5, %f6, %f3;\n    add.u64 %rd32, %rd19, %rd31; add.u64 %rd33, %rd29, %rd31;");
    load_half(&mut b1, "%f5", "%rd32");
    load_half(&mut b1, "%f6", "%rd33");
    let _ = writeln!(
        &mut b1,
        "    fma.rn.f32 %f4, %f5, %f6, %f4;\n\
         \x20   add.u64 %rd30, %rd30, 32; bra L_DQFB_D;\n\
         L_DQFB_DEND:\n\
         \x20   shfl.sync.bfly.b32 %f7, %f3, 16, 31, 0xffffffff; add.f32 %f3, %f3, %f7;\n\
         \x20   shfl.sync.bfly.b32 %f7, %f3, 8,  31, 0xffffffff; add.f32 %f3, %f3, %f7;\n\
         \x20   shfl.sync.bfly.b32 %f7, %f3, 4,  31, 0xffffffff; add.f32 %f3, %f3, %f7;\n\
         \x20   shfl.sync.bfly.b32 %f7, %f3, 2,  31, 0xffffffff; add.f32 %f3, %f3, %f7;\n\
         \x20   shfl.sync.bfly.b32 %f7, %f3, 1,  31, 0xffffffff; add.f32 %f3, %f3, %f7;\n\
         \x20   shfl.sync.bfly.b32 %f7, %f4, 16, 31, 0xffffffff; add.f32 %f4, %f4, %f7;\n\
         \x20   shfl.sync.bfly.b32 %f7, %f4, 8,  31, 0xffffffff; add.f32 %f4, %f4, %f7;\n\
         \x20   shfl.sync.bfly.b32 %f7, %f4, 4,  31, 0xffffffff; add.f32 %f4, %f4, %f7;\n\
         \x20   shfl.sync.bfly.b32 %f7, %f4, 2,  31, 0xffffffff; add.f32 %f4, %f4, %f7;\n\
         \x20   shfl.sync.bfly.b32 %f7, %f4, 1,  31, 0xffffffff; add.f32 %f4, %f4, %f7;\n\
         \x20   mul.f32 %f3, %f3, %f0; sub.f32 %f3, %f3, %f1; mul.f32 %f3, %f3, 0f3FB8AA3B; ex2.approx.f32 %f3, %f3;\n\
         \x20   sub.f32 %f4, %f4, %f2; mul.f32 %f4, %f3, %f4;\n\
         \x20   @!%p1 bra L_DQFB_SKIP;\n\
         \x20   shl.b64 %rd31, %rd25, 1; add.u64 %rd32, %rd28, %rd31;"
    );
    load_half(&mut b1, "%f8", "%rd32");
    let _ = writeln!(
        &mut b1,
        "    fma.rn.f32 %f10, %f4, %f8, %f10;\n\
         L_DQFB_SKIP:\n\
         \x20   add.u64 %rd26, %rd26, 1; bra L_DQFB_J;\n\
         L_DQFB_JEND:\n\
         \x20   @!%p1 bra L_DQFB_NEXT;\n\
         \x20   mul.f32 %f10, %f10, %f0;\n\
         \x20   shl.b64 %rd31, %rd25, {out_shift}; add.u64 %rd32, %rd20, %rd31;"
    );
    store_out(&mut b1, "%f10", "%rd32");
    let _ = writeln!(&mut b1, "L_DQFB_NEXT:\n    add.u64 %rd24, %rd24, 32; bra L_DQFB_CHUNK;\nL_DQFB_DONE:\n    ret;");
    let r1 = compute_regs_fn(&b1);
    let _ = writeln!(
        out,
        ".visible .entry {fname}_bwd_dq_fb(\n\
         \x20   .param .u64 p_q, .param .u64 p_k, .param .u64 p_v, .param .u64 p_do,\n\
         \x20   .param .u64 p_lse, .param .u64 p_delta, .param .u64 p_dq,\n\
         \x20   .param .u64 p_sq, .param .u64 p_sk, .param .u64 p_d, .param .f32 p_scale\n\
         ) {{"
    );
    out.push_str(&r1);
    out.push_str(&b1);
    let _ = writeln!(out, "}}\n");

    // 2. `_bwd_dkv_fb`: Grid `(Sk, H, 1)`, Block `(32, 1, 1)`
    let mut b2 = String::with_capacity(4096);
    let _ = writeln!(
        &mut b2,
        "    ld.param.u64 %rd0, [p_q]; ld.param.u64 %rd1, [p_k]; ld.param.u64 %rd2, [p_v];\n\
         \x20   ld.param.u64 %rd3, [p_do]; ld.param.u64 %rd4, [p_lse]; ld.param.u64 %rd5, [p_delta];\n\
         \x20   ld.param.u64 %rd6, [p_dk]; ld.param.u64 %rd35, [p_dv];\n\
         \x20   ld.param.u64 %rd7, [p_sq]; ld.param.u64 %rd8, [p_sk]; ld.param.u64 %rd9, [p_d];\n\
         \x20   ld.param.f32 %f0, [p_scale];\n\
         \x20   mov.u32 %r0, %tid.x; cvt.u64.u32 %rd10, %r0;\n\
         \x20   mov.u32 %r1, %ctaid.x; cvt.u64.u32 %rd11, %r1; // j\n\
         \x20   mov.u32 %r2, %ctaid.y; cvt.u64.u32 %rd12, %r2; // h\n\
         \x20   mul.lo.u64 %rd13, %rd12, %rd7;\n\
         \x20   shl.b64 %rd14, %rd13, 2; add.u64 %rd4, %rd4, %rd14; add.u64 %rd5, %rd5, %rd14;\n\
         \x20   mul.lo.u64 %rd15, %rd13, %rd9; shl.b64 %rd15, %rd15, 1; add.u64 %rd0, %rd0, %rd15; add.u64 %rd3, %rd3, %rd15;\n\
         \x20   mad.lo.u64 %rd16, %rd12, %rd8, %rd11; mul.lo.u64 %rd16, %rd16, %rd9;\n\
         \x20   shl.b64 %rd17, %rd16, 1; add.u64 %rd18, %rd1, %rd17; add.u64 %rd19, %rd2, %rd17; // k_row, v_row\n\
         \x20   shl.b64 %rd17, %rd16, {out_shift}; add.u64 %rd20, %rd6, %rd17; add.u64 %rd21, %rd35, %rd17;\n\
         \x20   shl.b64 %rd22, %rd9, 1;"
    );
    let start_i = if plan.causal { "%rd11" } else { "0" };
    let _ = writeln!(
        &mut b2,
        "    mov.u64 %rd24, 0;\n\
         L_DKVFB_CHUNK:\n\
         \x20   setp.ge.u64 %p0, %rd24, %rd9; @%p0 bra L_DKVFB_DONE;\n\
         \x20   add.u64 %rd25, %rd24, %rd10; setp.lt.u64 %p1, %rd25, %rd9;\n\
         \x20   mov.f32 %f10, 0f00000000; mov.f32 %f11, 0f00000000; // acc_dk, acc_dv\n\
         \x20   mov.u64 %rd26, {start_i};\n\
         L_DKVFB_I:\n\
         \x20   setp.ge.u64 %p2, %rd26, %rd7; @%p2 bra L_DKVFB_IEND;\n\
         \x20   mul.lo.u64 %rd27, %rd26, %rd22; add.u64 %rd28, %rd0, %rd27; add.u64 %rd29, %rd3, %rd27;\n\
         \x20   shl.b64 %rd34, %rd26, 2;\n\
         \x20   add.u64 %rd32, %rd4, %rd34; ld.global.f32 %f1, [%rd32];\n\
         \x20   add.u64 %rd32, %rd5, %rd34; ld.global.f32 %f2, [%rd32];\n\
         \x20   mov.f32 %f3, 0f00000000; mov.f32 %f4, 0f00000000;\n\
         \x20   mov.u64 %rd30, %rd10;\n\
         L_DKVFB_D:\n\
         \x20   setp.ge.u64 %p3, %rd30, %rd9; @%p3 bra L_DKVFB_DEND;\n\
         \x20   shl.b64 %rd31, %rd30, 1;\n\
         \x20   add.u64 %rd32, %rd28, %rd31; add.u64 %rd33, %rd18, %rd31;"
    );
    load_half(&mut b2, "%f5", "%rd32");
    load_half(&mut b2, "%f6", "%rd33");
    let _ = writeln!(&mut b2, "    fma.rn.f32 %f3, %f5, %f6, %f3;\n    add.u64 %rd32, %rd29, %rd31; add.u64 %rd33, %rd19, %rd31;");
    load_half(&mut b2, "%f5", "%rd32");
    load_half(&mut b2, "%f6", "%rd33");
    let _ = writeln!(
        &mut b2,
        "    fma.rn.f32 %f4, %f5, %f6, %f4;\n\
         \x20   add.u64 %rd30, %rd30, 32; bra L_DKVFB_D;\n\
         L_DKVFB_DEND:\n\
         \x20   shfl.sync.bfly.b32 %f7, %f3, 16, 31, 0xffffffff; add.f32 %f3, %f3, %f7;\n\
         \x20   shfl.sync.bfly.b32 %f7, %f3, 8,  31, 0xffffffff; add.f32 %f3, %f3, %f7;\n\
         \x20   shfl.sync.bfly.b32 %f7, %f3, 4,  31, 0xffffffff; add.f32 %f3, %f3, %f7;\n\
         \x20   shfl.sync.bfly.b32 %f7, %f3, 2,  31, 0xffffffff; add.f32 %f3, %f3, %f7;\n\
         \x20   shfl.sync.bfly.b32 %f7, %f3, 1,  31, 0xffffffff; add.f32 %f3, %f3, %f7;\n\
         \x20   shfl.sync.bfly.b32 %f7, %f4, 16, 31, 0xffffffff; add.f32 %f4, %f4, %f7;\n\
         \x20   shfl.sync.bfly.b32 %f7, %f4, 8,  31, 0xffffffff; add.f32 %f4, %f4, %f7;\n\
         \x20   shfl.sync.bfly.b32 %f7, %f4, 4,  31, 0xffffffff; add.f32 %f4, %f4, %f7;\n\
         \x20   shfl.sync.bfly.b32 %f7, %f4, 2,  31, 0xffffffff; add.f32 %f4, %f4, %f7;\n\
         \x20   shfl.sync.bfly.b32 %f7, %f4, 1,  31, 0xffffffff; add.f32 %f4, %f4, %f7;\n\
         \x20   mul.f32 %f3, %f3, %f0; sub.f32 %f3, %f3, %f1; mul.f32 %f3, %f3, 0f3FB8AA3B; ex2.approx.f32 %f3, %f3;\n\
         \x20   sub.f32 %f4, %f4, %f2; mul.f32 %f4, %f3, %f4;\n\
         \x20   @!%p1 bra L_DKVFB_SKIP;\n\
         \x20   shl.b64 %rd31, %rd25, 1; add.u64 %rd32, %rd28, %rd31; add.u64 %rd33, %rd29, %rd31;"
    );
    load_half(&mut b2, "%f8", "%rd32");
    load_half(&mut b2, "%f9", "%rd33");
    let _ = writeln!(
        &mut b2,
        "    fma.rn.f32 %f10, %f4, %f8, %f10;\n\
         \x20   fma.rn.f32 %f11, %f3, %f9, %f11;\n\
         L_DKVFB_SKIP:\n\
         \x20   add.u64 %rd26, %rd26, 1; bra L_DKVFB_I;\n\
         L_DKVFB_IEND:\n\
         \x20   @!%p1 bra L_DKVFB_NEXT;\n\
         \x20   mul.f32 %f10, %f10, %f0;\n\
         \x20   shl.b64 %rd31, %rd25, {out_shift}; add.u64 %rd32, %rd20, %rd31; add.u64 %rd33, %rd21, %rd31;"
    );
    store_out(&mut b2, "%f10", "%rd32");
    store_out(&mut b2, "%f11", "%rd33");
    let _ = writeln!(&mut b2, "L_DKVFB_NEXT:\n    add.u64 %rd24, %rd24, 32; bra L_DKVFB_CHUNK;\nL_DKVFB_DONE:\n    ret;");
    let r2 = compute_regs_fn(&b2);
    let _ = writeln!(
        out,
        ".visible .entry {fname}_bwd_dkv_fb(\n\
         \x20   .param .u64 p_q, .param .u64 p_k, .param .u64 p_v, .param .u64 p_do,\n\
         \x20   .param .u64 p_lse, .param .u64 p_delta, .param .u64 p_dk, .param .u64 p_dv,\n\
         \x20   .param .u64 p_sq, .param .u64 p_sk, .param .u64 p_d, .param .f32 p_scale\n\
         ) {{"
    );
    out.push_str(&r2);
    out.push_str(&b2);
    let _ = writeln!(out, "}}\n");
}

pub fn emit_c_dispatch_tensorcore_flashattn_bwd(
    out: &mut String,
    func: &Function,
    plan: &TensorCoreFlashAttnBwdPlan,
    fn_cache: &str,
    ret: &str,
    is_void_ret: bool,
) {
    let fname = &func.name;
    let fn_prep = fn_cache;
    let fn_dq64 = format!("{fn_cache}_dq64");
    let fn_dq128 = format!("{fn_cache}_dq128");
    let fn_dkv64 = format!("{fn_cache}_dkv64");
    let fn_dkv128 = format!("{fn_cache}_dkv128");
    let fn_dqfb = format!("{fn_cache}_dqfb");
    let fn_dkvfb = format!("{fn_cache}_dkvfb");

    let q = c_ident(&plan.q_buf);
    let k = c_ident(&plan.k_buf);
    let v = c_ident(&plan.v_buf);
    let o = c_ident(&plan.o_buf);
    let dob = c_ident(&plan.do_buf);
    let lse = c_ident(&plan.lse_buf);
    let dq = c_ident(&plan.dq_buf);
    let dk = c_ident(&plan.dk_buf);
    let dv = c_ident(&plan.dv_buf);
    let sc = c_ident(&plan.scale_var);
    let in_cty = c_elem(plan.in_elem);
    let out_cty = c_elem(plan.out_elem);
    let out_align_mask = if plan.out_elem == ElemTy::F32 { "7ULL" } else { "3ULL" };

    let _ = writeln!(
        out,
        "    static PyrCUfunction {fn_dq64} = NULL, {fn_dq128} = NULL, {fn_dkv64} = NULL, {fn_dkv128} = NULL, {fn_dqfb} = NULL, {fn_dkvfb} = NULL;\n\
         \x20   if (pyr_cuda_init()) {{\n\
         \x20       if (!{fn_prep})   p_cuModuleGetFunction(&{fn_prep},   g_cuda_mod, \"{fname}_bwd_prep\");\n\
         \x20       if (!{fn_dq64})   p_cuModuleGetFunction(&{fn_dq64},   g_cuda_mod, \"{fname}_bwd_dq_64\");\n\
         \x20       if (!{fn_dq128})  p_cuModuleGetFunction(&{fn_dq128},  g_cuda_mod, \"{fname}_bwd_dq_128\");\n\
         \x20       if (!{fn_dkv64})  p_cuModuleGetFunction(&{fn_dkv64},  g_cuda_mod, \"{fname}_bwd_dkv_64\");\n\
         \x20       if (!{fn_dkv128}) p_cuModuleGetFunction(&{fn_dkv128}, g_cuda_mod, \"{fname}_bwd_dkv_128\");\n\
         \x20       if (!{fn_dqfb})   p_cuModuleGetFunction(&{fn_dqfb},   g_cuda_mod, \"{fname}_bwd_dq_fb\");\n\
         \x20       if (!{fn_dkvfb})  p_cuModuleGetFunction(&{fn_dkvfb},  g_cuda_mod, \"{fname}_bwd_dkv_fb\");\n\
         \x20       if ({fn_prep} && {fn_dq64} && {fn_dq128} && {fn_dkv64} && {fn_dkv128} && {fn_dqfb} && {fn_dkvfb}) {{\n\
         \x20           uint64_t _b_hq = (uint64_t){q}_d0, _b_sq = (uint64_t){q}_d1, _b_sk = (uint64_t){k}_d1, _b_d = (uint64_t){q}_d2;\n\
         \x20           float _b_scale = (float){sc};\n\
         \x20           if (_b_hq > 0 && _b_sq > 0 && _b_sk > 0 && _b_d > 0) {{\n\
         \x20               int _pq=0,_pk=0,_pv=0,_po=0,_pdo=0,_plse=0,_pdq=0,_pdk=0,_pdv=0;\n\
         \x20               size_t _bsz_q = (size_t){q}_d0*(size_t){q}_d1*(size_t){q}_d2*sizeof({in_cty});\n\
         \x20               size_t _bsz_k = (size_t){k}_d0*(size_t){k}_d1*(size_t){k}_d2*sizeof({in_cty});\n\
         \x20               size_t _bsz_l = (size_t){lse}_rows*(size_t){lse}_cols*sizeof(float);\n\
         \x20               size_t _bsz_dq = (size_t){dq}_d0*(size_t){dq}_d1*(size_t){dq}_d2*sizeof({out_cty});\n\
         \x20               size_t _bsz_dk = (size_t){dk}_d0*(size_t){dk}_d1*(size_t){dk}_d2*sizeof({out_cty});\n\
         \x20               PyrCUdeviceptr _dq_i = pyr_cuda_acquire_ro({q}, _bsz_q, &_pq);\n\
         \x20               PyrCUdeviceptr _dk_i = pyr_cuda_acquire_ro({k}, _bsz_k, &_pk);\n\
         \x20               PyrCUdeviceptr _dv_i = pyr_cuda_acquire_ro({v}, _bsz_k, &_pv);\n\
         \x20               PyrCUdeviceptr _do_i = pyr_cuda_acquire_ro({o}, _bsz_q, &_po);\n\
         \x20               PyrCUdeviceptr _ddo_i = pyr_cuda_acquire_ro({dob}, _bsz_q, &_pdo);\n\
         \x20               PyrCUdeviceptr _dlse = pyr_cuda_acquire_ro({lse}, _bsz_l, &_plse);\n\
         \x20               PyrCUdeviceptr _ddq = pyr_cuda_acquire_wo({dq}, _bsz_dq, 1, &_pdq);\n\
         \x20               PyrCUdeviceptr _ddk = pyr_cuda_acquire_wo({dk}, _bsz_dk, 1, &_pdk);\n\
         \x20               PyrCUdeviceptr _ddv = pyr_cuda_acquire_wo({dv}, _bsz_dk, 1, &_pdv);\n\
         \x20               PyrCUdeviceptr _ddelta = pyr_cuda_get_ws((size_t)_b_hq * (size_t)_b_sq * sizeof(float));\n\
         \x20               PyrCUresult _lr = 1;\n\
         \x20               if (_dq_i && _dk_i && _dv_i && _do_i && _ddo_i && _dlse && _ddq && _ddk && _ddv && _ddelta) {{\n\
         \x20                   PyrCUstream _st = pyr_cuda_active_stream();\n\
         \x20                   void *_prep_args[] = {{ &_do_i, &_ddo_i, &_ddelta, &_b_sq, &_b_d }};\n\
         \x20                   _lr = p_cuLaunchKernel({fn_prep}, (unsigned int)_b_sq, (unsigned int)_b_hq, 1, 32, 1, 1, 0, _st, _prep_args, NULL);\n\
         \x20                   int _aligned = (((_dq_i | _dk_i | _dv_i | _ddo_i) & 15ULL) == 0ULL) && (((_ddq | _ddk | _ddv) & {out_align_mask}) == 0ULL);\n\
         \x20                   if (_lr == 0 && _aligned && (_b_d == 64ULL || _b_d == 128ULL)) {{\n\
         \x20                       void *_dq_args[] = {{ &_dq_i, &_dk_i, &_dv_i, &_ddo_i, &_dlse, &_ddelta, &_ddq, &_b_sq, &_b_sk, &_b_scale }};\n\
         \x20                       void *_dkv_args[] = {{ &_dq_i, &_dk_i, &_dv_i, &_ddo_i, &_dlse, &_ddelta, &_ddk, &_ddv, &_b_sq, &_b_sk, &_b_scale }};\n\
         \x20                       unsigned int _gq = (unsigned int)((_b_sq + 63ULL) >> 6);\n\
         \x20                       unsigned int _gk = (unsigned int)((_b_sk + 63ULL) >> 6);\n\
         \x20                       _lr = p_cuLaunchKernel((_b_d == 64ULL) ? {fn_dq64} : {fn_dq128}, _gq, (unsigned int)_b_hq, 1, 128, 1, 1, 0, _st, _dq_args, NULL);\n\
         \x20                       if (_lr == 0) _lr = p_cuLaunchKernel((_b_d == 64ULL) ? {fn_dkv64} : {fn_dkv128}, _gk, (unsigned int)_b_hq, 1, 128, 1, 1, 0, _st, _dkv_args, NULL);\n\
         \x20                   }} else if (_lr == 0) {{\n\
         \x20                       void *_dq_args[] = {{ &_dq_i, &_dk_i, &_dv_i, &_ddo_i, &_dlse, &_ddelta, &_ddq, &_b_sq, &_b_sk, &_b_d, &_b_scale }};\n\
         \x20                       void *_dkv_args[] = {{ &_dq_i, &_dk_i, &_dv_i, &_ddo_i, &_dlse, &_ddelta, &_ddk, &_ddv, &_b_sq, &_b_sk, &_b_d, &_b_scale }};\n\
         \x20                       _lr = p_cuLaunchKernel({fn_dqfb}, (unsigned int)_b_sq, (unsigned int)_b_hq, 1, 32, 1, 1, 0, _st, _dq_args, NULL);\n\
         \x20                       if (_lr == 0) _lr = p_cuLaunchKernel({fn_dkvfb}, (unsigned int)_b_sk, (unsigned int)_b_hq, 1, 32, 1, 1, 0, _st, _dkv_args, NULL);\n\
         \x20                   }}\n\
         \x20               }}\n\
         \x20               PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);\n\
         \x20               pyr_cuda_release_wo({dv}, _ddv, _bsz_dk, _pdv, _sr == 0);\n\
         \x20               pyr_cuda_release_wo({dk}, _ddk, _bsz_dk, _pdk, _sr == 0);\n\
         \x20               pyr_cuda_release_wo({dq}, _ddq, _bsz_dq, _pdq, _sr == 0);\n\
         \x20               pyr_cuda_release_ro(_dlse, _plse); pyr_cuda_release_ro(_ddo_i, _pdo); pyr_cuda_release_ro(_do_i, _po);\n\
         \x20               pyr_cuda_release_ro(_dv_i, _pv); pyr_cuda_release_ro(_dk_i, _pk); pyr_cuda_release_ro(_dq_i, _pq);"
    );
    let ret_expr = if plan.ret_is_heads { format!("({ret})_b_hq") } else { format!("({ret})0") };
    let _ = writeln!(out, "                if (_sr == 0) {{ g_cuda_dispatches++;");
    if is_void_ret {
        let _ = writeln!(out, "                    return; }}");
    } else {
        let _ = writeln!(out, "                    return {ret_expr}; }}");
    }
    let _ = writeln!(out, "            }} else {{");
    if is_void_ret {
        let _ = writeln!(out, "                return; }}");
    } else {
        let _ = writeln!(out, "                return {ret_expr}; }}");
    }
    let _ = writeln!(out, "        }}\n    }}");
}
