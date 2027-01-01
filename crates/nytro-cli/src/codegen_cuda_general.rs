//! General Structured NVIDIA PTX 8.0 Code Generator (`v3.6.0` Phase 1).
//!
//! Lowers arbitrary formally-verified `PyVIR` 1D / 2D / 3D `prange` / `gpu_grid` kernels into
//! strictly 7-bit ASCII PTX 8.0 (`sm_80`, forward-compatible with Ada `sm_89` and Hopper `sm_90`):
//! - All 13 `ElemTy` types (`f64`, `f32`, `f16`, `bf16` via fast `ld.u16 + shl.b32 16` /
//!   `cvt.rn.bf16.f32`, `i64`, `i32`, `i16`, `i8`, `u64`, `u32`, `u16`, `u8`, `bool`).
//! - Arbitrary verified 1D/2D/3D buffer indexing, inner `for` / `while` / `if` / `else`,
//!   `AugAssign`, `break` / `continue`, thread-private `LocalArray[T, N]` (`.local .align 8 .b8`,
//!   automatically promoted to registers by `ptxas` for small constant-indexed arrays like
//!   4x4 Sinkhorn matrices), and math ops (`exp`, `log`, `sqrt`, `tanh`, `sin`, `cos`, `abs`,
//!   `min`, `max`, casts, bitwise, shifts, short-circuit `and`/`or`).
//! - Two execution modes selected automatically from verified IR structure:
//!   1. **Cooperative CTA-per-Row (`grid = rows, block = 256`)**: when an outer `prange` over
//!      rows contains pure inner reduction loops (`sum` / `max` / `min`) and/or row-elementwise
//!      loops (e.g. Speculative TV/LK-hybrid losses, `f16`/`bf16` RMSNorm, LayerNorm, Softmax),
//!      all 256 threads coalesce along columns and reduce via `shfl.sync.bfly.b32` + `.shared`.
//!   2. **Thread-per-Iteration (`block = 32 / 128 / 256` adaptive)**: for general 1D/2D/3D
//!      kernels including `LocalArray` per-row state (e.g. mHC Sinkhorn 4x4, `f16`/`bf16`
//!      SwiGLU, custom elementwise/fused ops).

use std::collections::{HashMap, HashSet};
use std::fmt::Write;

use crate::codegen_c_kernels::{c_elem, c_ident, c_scalar, coerce_c_expr, emit_c_expr, infer_expr_ty};
use crate::gpu_passes::alloc_membar::{SmemAccessOp, solve_minimal_membars, verify_membars_race_free};
use crate::gpu_passes::axis_info::{VectorizePlan, analyze_loop_vectorization};
use crate::pyvir::{BinOp, ElemTy, Expr, Function, Stmt, Ty, UnaryOp};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RedOp {
    Sum,
    Max,
    Min,
}

#[derive(Clone, Debug)]
pub struct RedAcc {
    pub name: String,
    pub op: RedOp,
    pub reg_kind: RegKind,
}

#[derive(Clone, Debug)]
pub enum CoopInnerPlan {
    Reduce {
        accs: Vec<RedAcc>,
        vec_plan: Option<VectorizePlan>,
    },
    Elementwise {
        vec_plan: Option<VectorizePlan>,
    },
}

#[derive(Clone, Debug)]
pub struct GeneralCudaPlan {
    pub loop_idx: usize,
    pub loop_var: String,
    pub start_c: String,
    pub end_c: String,
    pub step: i64,
    /// Pre-loop pure scalar `Let`s emitted in host C (for evaluating `start_c`, `end_c`, `ret_c`).
    pub pre_lets_c: Vec<(String, String, String)>, // (c_ty, c_name, init_expr_c)
    pub ret_c: Option<String>,
    /// If `Some`, maps each inner `ForRange` statement index inside the outer `prange` body to its
    /// cooperative 256-thread CTA-per-row lowering plan.
    pub coop_loops: Option<HashMap<usize, CoopInnerPlan>>,
    /// Phase 2 `AxisInfo` 128-bit vectorization plan for 1D elementwise `prange` (`step == 1`).
    pub vec_1d: Option<VectorizePlan>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegKind {
    F64,
    F32,
    I64,
    U64,
    I32,
    U32,
}

impl RegKind {
    fn from_ty(ty: Ty) -> Self {
        match ty {
            Ty::F64 => RegKind::F64,
            Ty::F32 | Ty::F16 | Ty::BF16 => RegKind::F32,
            Ty::I64 => RegKind::I64,
            Ty::U64 => RegKind::U64,
            Ty::I32 | Ty::I16 | Ty::I8 => RegKind::I32,
            Ty::U32 | Ty::U16 | Ty::U8 | Ty::Bool => RegKind::U32,
            _ => RegKind::I64,
        }
    }

    fn from_elem(e: ElemTy) -> Self {
        match e {
            ElemTy::F64 => RegKind::F64,
            ElemTy::F32 | ElemTy::F16 | ElemTy::BF16 => RegKind::F32,
            ElemTy::I64 => RegKind::I64,
            ElemTy::U64 => RegKind::U64,
            ElemTy::I32 | ElemTy::I16 | ElemTy::I8 => RegKind::I32,
            ElemTy::U32 | ElemTy::U16 | ElemTy::U8 | ElemTy::Bool => RegKind::U32,
        }
    }

    fn is_float(self) -> bool {
        matches!(self, RegKind::F32 | RegKind::F64)
    }

    fn is_64(self) -> bool {
        matches!(self, RegKind::F64 | RegKind::I64 | RegKind::U64)
    }

    fn ptx_arith_ty(self) -> &'static str {
        match self {
            RegKind::F64 => "f64",
            RegKind::F32 => "f32",
            RegKind::I64 => "s64",
            RegKind::U64 => "u64",
            RegKind::I32 => "s32",
            RegKind::U32 => "u32",
        }
    }

    fn ptx_bit_ty(self) -> &'static str {
        if self.is_64() { "b64" } else { "b32" }
    }
}

fn expr_reads_any_slice(expr: &Expr) -> bool {
    match expr {
        Expr::Index { .. } | Expr::Index2D { .. } | Expr::Index3D { .. } => true,
        Expr::UnaryOp { expr, .. } => expr_reads_any_slice(expr),
        Expr::BinOp { lhs, rhs, .. } => expr_reads_any_slice(lhs) || expr_reads_any_slice(rhs),
        Expr::Call { args, .. } => args.iter().any(expr_reads_any_slice),
        _ => false,
    }
}

/// `e` as host C. `f16` and `bf16` may be stored as bits, so this converts them to their value.
fn host_value(e: &Expr, vt: &HashMap<String, Ty>) -> String {
    let (x, t) = (emit_cuda_host_c_expr(e, vt), infer_expr_ty(e, vt));
    if matches!(t, Ty::F16 | Ty::BF16) { coerce_c_expr(&x, t, Ty::F32) } else { x }
}

/// Maps `Expr` to a host-C expression matching `codegen_cuda.rs`'s `c_param_sig_and_args` naming
/// (`{name}_len`, `{name}_rows`, `{name}_cols`, `{name}_d0`, `{name}_d1`, `{name}_d2`).
fn emit_cuda_host_c_expr(expr: &Expr, vt: &HashMap<String, Ty>) -> String {
    match expr {
        Expr::Int(v, _) => format!("INT64_C({v})"),
        Expr::Float(v, _) => format!("{v:.17e}"),
        Expr::Bool(b, _) => if *b { "true".into() } else { "false".into() },
        Expr::Var(n, _) => n.clone(),
        Expr::Len(b, _) => format!("(int64_t){b}_len"),
        Expr::Rows(b, _) => format!("(int64_t){b}_rows"),
        Expr::Cols(b, _) => format!("(int64_t){b}_cols"),
        Expr::Dim0(b, _) => format!("(int64_t){b}_d0"),
        Expr::Dim1(b, _) => format!("(int64_t){b}_d1"),
        Expr::Dim2(b, _) => format!("(int64_t){b}_d2"),
        Expr::UnaryOp { op, expr, .. } => match op {
            UnaryOp::Neg => {
                let (x, t) = (format!("(-({}))", host_value(expr, vt)), infer_expr_ty(expr, vt));
                if matches!(t, Ty::F16 | Ty::BF16) { coerce_c_expr(&x, Ty::F32, t) } else { x }
            }
            UnaryOp::Not => format!("(!({}))", emit_cuda_host_c_expr(expr, vt)),
        },
        Expr::BinOp { op, lhs, rhs, .. } => {
            let l = host_value(lhs, vt);
            let r = host_value(rhs, vt);
            let sym = match op {
                BinOp::And => "&&",
                BinOp::Or => "||",
                BinOp::FloorDiv => "/",
                other => other.as_str(),
            };
            format!("({l} {sym} {r})")
        }
        Expr::Call { name, args, .. } => {
            let _ = vt;
            match name.as_str() {
                "i64" | "int" if args.len() == 1 => {
                    format!("((int64_t)({}))", host_value(&args[0], vt))
                }
                "i32" if args.len() == 1 => {
                    format!("((int32_t)({}))", host_value(&args[0], vt))
                }
                "f32" if args.len() == 1 => {
                    format!("((float)({}))", host_value(&args[0], vt))
                }
                "f64" | "float" if args.len() == 1 => {
                    format!("((double)({}))", host_value(&args[0], vt))
                }
                "min" if args.len() == 2 => {
                    let (a, b) = (host_value(&args[0], vt), host_value(&args[1], vt));
                    format!("(({a}) < ({b}) ? ({a}) : ({b}))")
                }
                "max" if args.len() == 2 => {
                    let (a, b) = (host_value(&args[0], vt), host_value(&args[1], vt));
                    format!("(({a}) > ({b}) ? ({a}) : ({b}))")
                }
                _ => emit_c_expr(expr, vt),
            }
        }
        _ => "0".into(),
    }
}

fn is_supported_expr(expr: &Expr) -> bool {
    match expr {
        Expr::Int(_, _)
        | Expr::Float(_, _)
        | Expr::Bool(_, _)
        | Expr::Var(_, _)
        | Expr::Len(_, _)
        | Expr::Rows(_, _)
        | Expr::Cols(_, _)
        | Expr::Dim0(_, _)
        | Expr::Dim1(_, _)
        | Expr::Dim2(_, _) => true,
        Expr::Index { index, .. } => is_supported_expr(index),
        Expr::Index2D { row, col, .. } => is_supported_expr(row) && is_supported_expr(col),
        Expr::Index3D { i0, i1, i2, .. } => {
            is_supported_expr(i0) && is_supported_expr(i1) && is_supported_expr(i2)
        }
        Expr::UnaryOp { expr, .. } => is_supported_expr(expr),
        Expr::BinOp { lhs, rhs, .. } => is_supported_expr(lhs) && is_supported_expr(rhs),
        Expr::Call { name, args, .. } => match name.as_str() {
            "max" | "min" if args.len() == 2 => {
                is_supported_expr(&args[0]) && is_supported_expr(&args[1])
            }
            "abs" | "sqrt" | "exp" | "log" | "tanh" | "sin" | "cos" | "isnan" | "isfinite" | "isinf"
            | "f32" | "f64" | "float" | "f16" | "bf16" | "i64" | "int" | "i32" | "i16" | "i8"
            | "u64" | "u32" | "u16" | "u8" | "f32_to_u32" | "u32_to_f32"
                if args.len() == 1 =>
            {
                is_supported_expr(&args[0])
            }
            "select" if args.len() == 3 => {
                is_supported_expr(&args[0])
                    && is_supported_expr(&args[1])
                    && is_supported_expr(&args[2])
            }
            _ => false,
        },
    }
}

fn is_supported_stmts(stmts: &[Stmt], total_local_bytes: &mut usize) -> bool {
    for stmt in stmts {
        match stmt {
            Stmt::Requires(_, _) | Stmt::Ensures(_, _) => {}
            Stmt::Let { value, .. } => {
                if !is_supported_expr(value) {
                    return false;
                }
            }
            Stmt::LocalArray { elem, len, .. } => {
                if *len == 0 {
                    return false;
                }
                let bytes = len.saturating_mul(elem.byte_size());
                *total_local_bytes = total_local_bytes.saturating_add(bytes);
                if *total_local_bytes > 8192 {
                    return false;
                }
            }
            Stmt::AugAssign { op, value, .. } => {
                if !matches!(
                    op,
                    BinOp::Add
                        | BinOp::Sub
                        | BinOp::Mul
                        | BinOp::BitAnd
                        | BinOp::BitOr
                        | BinOp::BitXor
                ) || !is_supported_expr(value)
                {
                    return false;
                }
            }
            Stmt::IndexAssign { index, value, .. } => {
                if !is_supported_expr(index) || !is_supported_expr(value) {
                    return false;
                }
            }
            Stmt::Index2DAssign { row, col, value, .. } => {
                if !is_supported_expr(row)
                    || !is_supported_expr(col)
                    || !is_supported_expr(value)
                {
                    return false;
                }
            }
            Stmt::Index3DAssign { i0, i1, i2, value, .. } => {
                if !is_supported_expr(i0)
                    || !is_supported_expr(i1)
                    || !is_supported_expr(i2)
                    || !is_supported_expr(value)
                {
                    return false;
                }
            }
            Stmt::ForRange {
                start,
                end,
                step,
                parallel,
                body,
                ..
            } => {
                if *parallel || step.is_some_and(|s| s <= 0) {
                    return false;
                }
                if !is_supported_expr(start)
                    || !is_supported_expr(end)
                    || !is_supported_stmts(body, total_local_bytes)
                {
                    return false;
                }
            }
            Stmt::While { cond, body, .. } => {
                if !is_supported_expr(cond) || !is_supported_stmts(body, total_local_bytes) {
                    return false;
                }
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
                ..
            } => {
                if !is_supported_expr(cond)
                    || !is_supported_stmts(then_body, total_local_bytes)
                    || !is_supported_stmts(else_body, total_local_bytes)
                {
                    return false;
                }
            }
            Stmt::Break(_) | Stmt::Continue(_) => {}
            Stmt::Return(_, _) | Stmt::ReturnTuple(_, _) => return false,
        }
    }
    true
}

fn collect_expr_vars(expr: &Expr, out: &mut HashSet<String>) {
    match expr {
        Expr::Var(v, _) => {
            out.insert(v.clone());
        }
        Expr::Index { index, .. } => collect_expr_vars(index, out),
        Expr::Index2D { row, col, .. } => {
            collect_expr_vars(row, out);
            collect_expr_vars(col, out);
        }
        Expr::Index3D { i0, i1, i2, .. } => {
            collect_expr_vars(i0, out);
            collect_expr_vars(i1, out);
            collect_expr_vars(i2, out);
        }
        Expr::UnaryOp { expr, .. } => collect_expr_vars(expr, out),
        Expr::BinOp { lhs, rhs, .. } => {
            collect_expr_vars(lhs, out);
            collect_expr_vars(rhs, out);
        }
        Expr::Call { args, .. } => {
            for a in args {
                collect_expr_vars(a, out);
            }
        }
        _ => {}
    }
}

fn expr_contains_var(expr: &Expr, v: &str) -> bool {
    let mut s = HashSet::new();
    collect_expr_vars(expr, &mut s);
    s.contains(v)
}

/// True if `body` only assigns scalars that are local to the enclosing inner loop.
fn assigns_only_locals(body: &[Stmt], outer_vars: &HashSet<String>) -> bool {
    body.iter().all(|s| {
        matches!(s, Stmt::Let { name, .. } | Stmt::AugAssign { name, .. } if !outer_vars.contains(name))
    })
}

/// Expressions evaluated by `s`, including nested statements.
fn stmt_exprs<'a>(s: &'a Stmt, out: &mut Vec<&'a Expr>) {
    match s {
        Stmt::Let { value, .. } | Stmt::AugAssign { value, .. } => out.push(value),
        Stmt::IndexAssign { index, value, .. } => out.extend([index, value]),
        Stmt::Index2DAssign { row, col, value, .. } => out.extend([row, col, value]),
        Stmt::If { cond, then_body, else_body, .. } => {
            out.push(cond);
            then_body.iter().chain(else_body).for_each(|s| stmt_exprs(s, out));
        }
        Stmt::ForRange { start, end, body, .. } => {
            out.extend([start, end]);
            body.iter().for_each(|s| stmt_exprs(s, out));
        }
        _ => {}
    }
}

/// True if `e` reads a buffer in `written` anywhere but at the element this iteration writes.
fn reads_other_element(e: &Expr, written: &HashMap<String, String>) -> bool {
    let rec = |e: &Expr| reads_other_element(e, written);
    let other = |buf: &String| written.get(buf).is_some_and(|w| *w != e.format_canonical());
    match e {
        Expr::Index { buf, index, .. } => other(buf) || rec(index),
        Expr::Index2D { buf, row, col, .. } => other(buf) || rec(row) || rec(col),
        Expr::Index3D { buf, i0, i1, i2, .. } => other(buf) || rec(i0) || rec(i1) || rec(i2),
        Expr::UnaryOp { expr, .. } => rec(expr),
        Expr::BinOp { lhs, rhs, .. } => rec(lhs) || rec(rhs),
        Expr::Call { args, .. } => args.iter().any(rec),
        _ => false,
    }
}

/// Checks if a single inner `ForRange` inside an outer `prange(0, rows)` is a cooperative reduction loop
/// (which may also write `buf[row, col]`) or a pure cooperative elementwise loop.
fn classify_coop_inner_loop(
    outer_var: &str,
    c_var: &str,
    ibody: &[Stmt],
    outer_vars: &HashSet<String>,
    vt: &HashMap<String, Ty>,
) -> Option<CoopInnerPlan> {
    let mut has_buf_write = false;
    let mut elemwise_ok = true;
    let mut inner_locals: HashSet<String> = HashSet::new();
    inner_locals.insert(c_var.to_string());
    let mut red_map: HashMap<String, RedOp> = HashMap::new();
    let mut non_red_outer_mut = false;
    let mut reads_red_outside_update = false;
    // Written buffer -> source text of the element written.
    let mut written: HashMap<String, String> = HashMap::new();
    let mut only_2d_writes = true;

    // First check for any nested loops, LocalArray, Break/Continue, or buffer writes.
    for s in ibody {
        match s {
            Stmt::Requires(_, _) | Stmt::Ensures(_, _) => {}
            // A sequential loop over scalars of this iteration, e.g. a sum over the first axis of a 3D buffer.
            Stmt::ForRange { var, parallel: false, body, .. }
                if !outer_vars.contains(var) && assigns_only_locals(body, outer_vars) => {}
            Stmt::ForRange { .. }
            | Stmt::While { .. }
            | Stmt::LocalArray { .. }
            | Stmt::Break(_)
            | Stmt::Continue(_)
            | Stmt::Return(_, _)
            | Stmt::ReturnTuple(_, _) => return None,
            Stmt::IndexAssign { buf, index, .. } => {
                has_buf_write = true;
                only_2d_writes = false;
                written.insert(buf.clone(), format!("{buf}[{}]", index.format_canonical()));
                if !expr_contains_var(index, c_var) {
                    elemwise_ok = false;
                }
            }
            Stmt::Index2DAssign { buf, row, col, .. } => {
                has_buf_write = true;
                written.insert(
                    buf.clone(),
                    Expr::Index2D { buf: buf.clone(), row: Box::new(row.clone()), col: Box::new(col.clone()), span: row.span() }
                        .format_canonical(),
                );
                let row_ok = matches!(row, Expr::Var(v, _) if v == outer_var);
                let col_ok = matches!(col, Expr::Var(v, _) if v == c_var);
                if !(row_ok && col_ok) {
                    elemwise_ok = false;
                }
            }
            Stmt::Index3DAssign { .. } => {
                has_buf_write = true;
                elemwise_ok = false;
            }
            Stmt::Let { name, value, .. } => {
                if outer_vars.contains(name) {
                    // Check `acc = max(acc, rhs)` / `acc = min(acc, rhs)` / `acc = acc + rhs`
                    let matched = match value {
                        Expr::Call { name: cname, args, .. }
                            if (cname == "max" || cname == "min") && args.len() == 2 =>
                        {
                            let op = if cname == "max" { RedOp::Max } else { RedOp::Min };
                            let a0 = matches!(&args[0], Expr::Var(v, _) if v == name)
                                && !expr_contains_var(&args[1], name);
                            let a1 = matches!(&args[1], Expr::Var(v, _) if v == name)
                                && !expr_contains_var(&args[0], name);
                            if a0 || a1 { Some(op) } else { None }
                        }
                        Expr::BinOp { op: BinOp::Add, lhs, rhs, .. } => {
                            let a0 = matches!(lhs.as_ref(), Expr::Var(v, _) if v == name)
                                && !expr_contains_var(rhs, name);
                            let a1 = matches!(rhs.as_ref(), Expr::Var(v, _) if v == name)
                                && !expr_contains_var(lhs, name);
                            if a0 || a1 { Some(RedOp::Sum) } else { None }
                        }
                        _ => None,
                    };
                    if let Some(op) = matched {
                        if let Some(prev) = red_map.insert(name.clone(), op) {
                            if prev != op {
                                non_red_outer_mut = true;
                            }
                        }
                    } else {
                        non_red_outer_mut = true;
                    }
                } else {
                    inner_locals.insert(name.clone());
                }
            }
            Stmt::AugAssign { name, op, value, .. } => {
                if outer_vars.contains(name) {
                    if *op == BinOp::Add && !expr_contains_var(value, name) {
                        if let Some(prev) = red_map.insert(name.clone(), RedOp::Sum) {
                            if prev != RedOp::Sum {
                                non_red_outer_mut = true;
                            }
                        }
                    } else {
                        non_red_outer_mut = true;
                    }
                } else if !inner_locals.contains(name) {
                    non_red_outer_mut = true;
                }
            }
            Stmt::If { cond, then_body, else_body, .. } => {
                // Recognize `if x > acc: acc = x` (Max) or `if x < acc: acc = x` (Min)
                if else_body.is_empty() && then_body.len() == 1 {
                    if let (
                        Expr::BinOp { op, lhs, rhs, .. },
                        Stmt::Let { name, value, .. },
                    ) = (cond, &then_body[0])
                    {
                        if outer_vars.contains(name) {
                            let is_max = (*op == BinOp::Gt
                                && matches!(rhs.as_ref(), Expr::Var(v, _) if v == name)
                                && lhs.format_canonical() == value.format_canonical())
                                || (*op == BinOp::Lt
                                    && matches!(lhs.as_ref(), Expr::Var(v, _) if v == name)
                                    && rhs.format_canonical() == value.format_canonical());
                            let is_min = (*op == BinOp::Lt
                                && matches!(rhs.as_ref(), Expr::Var(v, _) if v == name)
                                && lhs.format_canonical() == value.format_canonical())
                                || (*op == BinOp::Gt
                                    && matches!(lhs.as_ref(), Expr::Var(v, _) if v == name)
                                    && rhs.format_canonical() == value.format_canonical());
                            if is_max && !expr_contains_var(value, name) {
                                if let Some(prev) = red_map.insert(name.clone(), RedOp::Max) {
                                    if prev != RedOp::Max {
                                        non_red_outer_mut = true;
                                    }
                                }
                                continue;
                            } else if is_min && !expr_contains_var(value, name) {
                                if let Some(prev) = red_map.insert(name.clone(), RedOp::Min) {
                                    if prev != RedOp::Min {
                                        non_red_outer_mut = true;
                                    }
                                }
                                continue;
                            }
                        }
                    }
                }
                // Any other `If` may only assign scalars of this iteration.
                if !assigns_only_locals(then_body, outer_vars) || !assigns_only_locals(else_body, outer_vars) {
                    return None;
                }
            }
        }
    }

    if non_red_outer_mut {
        return None;
    }

    // Columns of a row are spread over threads, so an iteration must not read what another one writes.
    let mut exprs = Vec::new();
    ibody.iter().for_each(|s| stmt_exprs(s, &mut exprs));
    if exprs.iter().any(|e| reads_other_element(e, &written)) {
        return None;
    }
    if has_buf_write && red_map.is_empty() {
        return elemwise_ok.then_some(CoopInnerPlan::Elementwise { vec_plan: None });
    }
    if red_map.is_empty() || (has_buf_write && !(elemwise_ok && only_2d_writes)) {
        return None;
    }

    // Ensure no reduction accumulator is read inside another statement (cross-iteration dependency).
    for s in ibody {
        match s {
            Stmt::Let { name, value, .. } if !red_map.contains_key(name) => {
                for rname in red_map.keys() {
                    if expr_contains_var(value, rname) {
                        reads_red_outside_update = true;
                    }
                }
            }
            Stmt::AugAssign { name, value, .. } => {
                for rname in red_map.keys() {
                    if rname != name && expr_contains_var(value, rname) {
                        reads_red_outside_update = true;
                    }
                }
            }
            Stmt::If { then_body, .. }
                if matches!(then_body.first(), Some(Stmt::Let { name, .. }) if red_map.contains_key(name)) => {}
            Stmt::If { .. } | Stmt::ForRange { .. } | Stmt::Index2DAssign { .. } => {
                let mut exprs = Vec::new();
                stmt_exprs(s, &mut exprs);
                reads_red_outside_update |= exprs.iter().any(|e| red_map.keys().any(|r| expr_contains_var(e, r)));
            }
            _ => {}
        }
    }
    if reads_red_outside_update {
        return None;
    }

    // Preserve deterministic order of reduction accumulators by sorting names.
    let mut accs: Vec<RedAcc> = Vec::with_capacity(red_map.len());
    let mut names: Vec<String> = red_map.keys().cloned().collect();
    names.sort();
    for name in names {
        let op = red_map[&name];
        let ty = vt.get(&name).copied().unwrap_or(Ty::F32);
        let rk = RegKind::from_ty(ty);
        if !matches!(rk, RegKind::F32 | RegKind::F64 | RegKind::I32 | RegKind::I64) {
            return None;
        }
        accs.push(RedAcc { name, op, reg_kind: rk });
    }
    Some(CoopInnerPlan::Reduce { accs, vec_plan: None })
}

/// Checks whether the outer `prange(0, M)` body qualifies for Cooperative CTA-per-Row execution
/// (`grid = M, block = 256`), guaranteeing coalesced column loads and 100% SM occupancy on
/// row-wise reductions (e.g. Speculative TV/LK losses, BF16/F16 RMSNorm, Softmax, LayerNorm).
fn try_build_coop_plan(
    func: &Function,
    outer_var: &str,
    outer_step: Option<i64>,
    body: &[Stmt],
    vt: &HashMap<String, Ty>,
) -> Option<HashMap<usize, CoopInnerPlan>> {
    if outer_step.is_some_and(|s| s != 1) {
        return None;
    }
    // Must operate on at least one 2D slice (otherwise 1D kernels should stay 1-thread-per-elem).
    if !func.params.iter().any(|p| p.ty.is_slice_2d()) {
        return None;
    }

    let mut outer_vars: HashSet<String> = HashSet::new();
    for p in &func.params {
        if !p.ty.is_any_slice() {
            outer_vars.insert(p.name.clone());
        }
    }
    outer_vars.insert(outer_var.to_string());

    let mut coop_loops = HashMap::new();
    let mut has_reduction = false;

    for (idx, stmt) in body.iter().enumerate() {
        match stmt {
            Stmt::Requires(_, _) | Stmt::Ensures(_, _) => {}
            Stmt::LocalArray { .. }
            | Stmt::While { .. }
            | Stmt::Break(_)
            | Stmt::Continue(_)
            | Stmt::Return(_, _)
            | Stmt::ReturnTuple(_, _) => return None,
            Stmt::Let { name, .. } => {
                outer_vars.insert(name.clone());
            }
            Stmt::AugAssign { .. }
            | Stmt::IndexAssign { .. }
            | Stmt::Index2DAssign { .. }
            | Stmt::Index3DAssign { .. } => {}
            Stmt::If { then_body, else_body, .. } => {
                // Only pure scalar-only `If` allowed at outer level in coop mode.
                let simple = |ss: &[Stmt]| {
                    ss.iter().all(|s| {
                        matches!(
                            s,
                            Stmt::Let { .. }
                                | Stmt::AugAssign { .. }
                                | Stmt::IndexAssign { .. }
                                | Stmt::Index2DAssign { .. }
                                | Stmt::Index3DAssign { .. }
                        )
                    })
                };
                if !simple(then_body) || !simple(else_body) {
                    return None;
                }
            }
            Stmt::ForRange {
                var: c_var,
                start: c_start,
                step: inner_step,
                parallel,
                body: ibody,
                ..
            } => {
                if *parallel || inner_step.is_some_and(|s| s != 1) {
                    return None;
                }
                let mut plan = classify_coop_inner_loop(outer_var, c_var, ibody, &outer_vars, vt)?;
                let vp = analyze_loop_vectorization(func, c_var, Some(outer_var), c_start, ibody, vt);
                match &mut plan {
                    CoopInnerPlan::Reduce { accs, vec_plan } => {
                        // Statement-major order changes the order of updates if a body updates a sum twice.
                        let updates = |acc: &RedAcc| ibody.iter().filter(|s| matches!(s, Stmt::Let { name, .. } | Stmt::AugAssign { name, .. } if *name == acc.name)).count();
                        *vec_plan = vp.filter(|vp| !vp.stmt_major || accs.iter().all(|a| updates(a) <= 1));
                        has_reduction = true;
                    }
                    CoopInnerPlan::Elementwise { vec_plan } => {
                        *vec_plan = vp;
                    }
                }
                coop_loops.insert(idx, plan);
            }
        }
    }

    if has_reduction {
        Some(coop_loops)
    } else {
        None
    }
}

pub fn detect_cuda_general_kernel(
    func: &Function,
    vt: &HashMap<String, Ty>,
) -> Option<GeneralCudaPlan> {
    if !func.ret_tuple.is_empty() || !func.struct_params.is_empty() || func.ret_struct.is_some() {
        return None;
    }

    let mut has_mut = false;
    for p in &func.params {
        if p.ty == Ty::Void {
            return None;
        }
        if p.ty.is_mut_slice() {
            has_mut = true;
        }
    }
    if !has_mut {
        return None;
    }

    let has_gpu_grid = func.requires.iter().any(|(e, _)| {
        matches!(e, Expr::Call { name, .. } if name == "gpu_grid")
    });

    let mut par_idx: Option<usize> = None;
    for (idx, stmt) in func.body.iter().enumerate() {
        match stmt {
            Stmt::Requires(_, _) | Stmt::Ensures(_, _) => {}
            Stmt::Let { value, .. } if par_idx.is_none() => {
                if expr_reads_any_slice(value) || !is_supported_expr(value) {
                    return None;
                }
            }
            Stmt::ForRange { parallel, step, .. }
                if par_idx.is_none() && (*parallel || has_gpu_grid) =>
            {
                if step.is_some_and(|s| s <= 0) {
                    return None;
                }
                par_idx = Some(idx);
            }
            Stmt::Return(re, _) if par_idx.is_some() && idx + 1 == func.body.len() => {
                if let Some(e) = re {
                    if expr_reads_any_slice(e) || !is_supported_expr(e) {
                        return None;
                    }
                }
            }
            _ => return None,
        }
    }
    let loop_idx = par_idx?;
    let Stmt::ForRange {
        var,
        start,
        end,
        step,
        body,
        ..
    } = &func.body[loop_idx]
    else {
        return None;
    };

    if expr_reads_any_slice(start)
        || expr_reads_any_slice(end)
        || !is_supported_expr(start)
        || !is_supported_expr(end)
    {
        return None;
    }

    let mut total_local_bytes = 0usize;
    if !is_supported_stmts(body, &mut total_local_bytes) {
        return None;
    }

    let mut pre_lets_c = Vec::new();
    for s in &func.body[..loop_idx] {
        if let Stmt::Let { name, ty, value, .. } = s {
            let t = ty.or_else(|| vt.get(name).copied()).unwrap_or(Ty::I64);
            let cty = c_scalar(t).to_string();
            let init = coerce_c_expr(&emit_cuda_host_c_expr(value, vt), infer_expr_ty(value, vt), t);
            pre_lets_c.push((cty, name.clone(), init));
        }
    }

    let ret_c = if let Some(Stmt::Return(Some(re), _)) = func.body.last() {
        Some(coerce_c_expr(
            &emit_cuda_host_c_expr(re, vt),
            infer_expr_ty(re, vt),
            func.ret_ty,
        ))
    } else {
        None
    };

    let coop_loops = try_build_coop_plan(func, var, *step, body, vt);
    let step_val = step.unwrap_or(1).max(1);
    let vec_1d = if coop_loops.is_none() && step_val == 1 {
        analyze_loop_vectorization(func, var, None, start, body, vt)
    } else {
        None
    };

    Some(GeneralCudaPlan {
        loop_idx,
        loop_var: var.clone(),
        start_c: emit_cuda_host_c_expr(start, vt),
        end_c: emit_cuda_host_c_expr(end, vt),
        step: step_val,
        pre_lets_c,
        ret_c,
        coop_loops,
        vec_1d,
    })
}

/// Active lane substitution context while unrolling a 128-bit vectorized `AxisInfo` step.
struct VecLaneState {
    axis_var: String,
    row_var: Option<String>,
    lane: usize,
    width: u32,
    aligned_start: bool,
    base_idx: String,
    /// Buffer -> (source text of its index, one register per lane).
    reads: HashMap<String, (String, Vec<(RegKind, String)>)>,
    /// 3D buffer -> (address of `[0, row, 0]`, bytes per step of the first index).
    planes: HashMap<String, (String, String)>,
    /// 3D loads of the current statement, by source text.
    loaded_3d: HashMap<String, Vec<(RegKind, String)>>,
    writes: HashMap<String, (bool, ElemTy, Vec<Option<(RegKind, String)>>)>,
}

/// Virtual register + PTX emitter context for `GeneralStructuredPTX`.
struct PtxGen<'a> {
    body: String,
    locals_hdr: String,
    vt: &'a HashMap<String, Ty>,
    /// Named scalar variables -> (RegKind, ptx_reg_name)
    vars: HashMap<String, (RegKind, String)>,
    /// Buffer pointers -> (base_ptr_reg, ElemTy, dims_regs: Vec<String>)
    bufs: HashMap<String, (String, ElemTy, Vec<String>)>,
    /// Thread-private `LocalArray`s -> (ptx_sym_name, ElemTy, len)
    local_arrays: HashMap<String, (String, ElemTy, usize)>,
    next_p: usize,
    next_rs: usize,
    next_r: usize,
    next_rd: usize,
    next_f: usize,
    next_fd: usize,
    next_lbl: usize,
    loop_stack: Vec<(String, String)>, // (continue_lbl, break_lbl)
    /// In cooperative CTA-per-row mode, `%r_tid` holds `%tid.x` for `tid == 0` scalar store guards.
    coop_tid_reg: Option<String>,
    /// Active Phase 2 `AxisInfo` vector lane substitution context (when emitting vectorized body).
    vec_lane: Option<VecLaneState>,
    /// Cooperative block reductions emitted so far; consecutive ones use different `.shared` slots.
    n_block_reduces: usize,
}

/// Addresses of a vector step's buffers, computed once per loop.
struct VecOrigins {
    bufs: HashMap<String, (ElemTy, String)>,
    planes: HashMap<String, (String, String)>,
}

impl<'a> PtxGen<'a> {
    fn new(vt: &'a HashMap<String, Ty>) -> Self {
        Self {
            body: String::with_capacity(4096),
            locals_hdr: String::new(),
            vt,
            vars: HashMap::new(),
            bufs: HashMap::new(),
            local_arrays: HashMap::new(),
            next_p: 0,
            next_rs: 0,
            next_r: 0,
            next_rd: 0,
            next_f: 0,
            next_fd: 0,
            next_lbl: 0,
            loop_stack: Vec::new(),
            coop_tid_reg: None,
            vec_lane: None,
            n_block_reduces: 0,
        }
    }

    fn alloc_p(&mut self) -> String {
        let r = format!("%p{}", self.next_p);
        self.next_p += 1;
        r
    }

    fn alloc_rs(&mut self) -> String {
        let r = format!("%rs{}", self.next_rs);
        self.next_rs += 1;
        r
    }

    fn alloc_r(&mut self) -> String {
        let r = format!("%r{}", self.next_r);
        self.next_r += 1;
        r
    }

    fn alloc_rd(&mut self) -> String {
        let r = format!("%rd{}", self.next_rd);
        self.next_rd += 1;
        r
    }

    fn alloc_f(&mut self) -> String {
        let r = format!("%f{}", self.next_f);
        self.next_f += 1;
        r
    }

    fn alloc_fd(&mut self) -> String {
        let r = format!("%fd{}", self.next_fd);
        self.next_fd += 1;
        r
    }

    fn alloc_reg(&mut self, rk: RegKind) -> String {
        match rk {
            RegKind::F64 => self.alloc_fd(),
            RegKind::F32 => self.alloc_f(),
            RegKind::I64 | RegKind::U64 => self.alloc_rd(),
            RegKind::I32 | RegKind::U32 => self.alloc_r(),
        }
    }

    fn alloc_lbl(&mut self, tag: &str) -> String {
        let id = self.next_lbl;
        self.next_lbl += 1;
        format!("L_G_{tag}_{id}")
    }

    fn coerce(&mut self, src: &str, from: RegKind, to: RegKind) -> String {
        if from == to {
            return src.to_string();
        }
        // Same width integer signedness reinterpret needs zero instructions
        if matches!(
            (from, to),
            (RegKind::I32, RegKind::U32)
                | (RegKind::U32, RegKind::I32)
                | (RegKind::I64, RegKind::U64)
                | (RegKind::U64, RegKind::I64)
        ) {
            return src.to_string();
        }
        let dst = self.alloc_reg(to);
        match (from, to) {
            (RegKind::F32, RegKind::F64) => {
                let _ = writeln!(&mut self.body, "    cvt.f64.f32 {dst}, {src};");
            }
            (RegKind::F64, RegKind::F32) => {
                let _ = writeln!(&mut self.body, "    cvt.rn.f32.f64 {dst}, {src};");
            }
            (RegKind::I64, RegKind::F32) => {
                let _ = writeln!(&mut self.body, "    cvt.rn.f32.s64 {dst}, {src};");
            }
            (RegKind::U64, RegKind::F32) => {
                let _ = writeln!(&mut self.body, "    cvt.rn.f32.u64 {dst}, {src};");
            }
            (RegKind::I32, RegKind::F32) => {
                let _ = writeln!(&mut self.body, "    cvt.rn.f32.s32 {dst}, {src};");
            }
            (RegKind::U32, RegKind::F32) => {
                let _ = writeln!(&mut self.body, "    cvt.rn.f32.u32 {dst}, {src};");
            }
            (RegKind::I64, RegKind::F64) => {
                let _ = writeln!(&mut self.body, "    cvt.rn.f64.s64 {dst}, {src};");
            }
            (RegKind::U64, RegKind::F64) => {
                let _ = writeln!(&mut self.body, "    cvt.rn.f64.u64 {dst}, {src};");
            }
            (RegKind::I32, RegKind::F64) => {
                let _ = writeln!(&mut self.body, "    cvt.rn.f64.s32 {dst}, {src};");
            }
            (RegKind::U32, RegKind::F64) => {
                let _ = writeln!(&mut self.body, "    cvt.rn.f64.u32 {dst}, {src};");
            }
            (RegKind::F32, RegKind::I64) => {
                let _ = writeln!(&mut self.body, "    cvt.rzi.s64.f32 {dst}, {src};");
            }
            (RegKind::F32, RegKind::U64) => {
                let _ = writeln!(&mut self.body, "    cvt.rzi.u64.f32 {dst}, {src};");
            }
            (RegKind::F32, RegKind::I32) => {
                let _ = writeln!(&mut self.body, "    cvt.rzi.s32.f32 {dst}, {src};");
            }
            (RegKind::F32, RegKind::U32) => {
                let _ = writeln!(&mut self.body, "    cvt.rzi.u32.f32 {dst}, {src};");
            }
            (RegKind::F64, RegKind::I64) => {
                let _ = writeln!(&mut self.body, "    cvt.rzi.s64.f64 {dst}, {src};");
            }
            (RegKind::F64, RegKind::U64) => {
                let _ = writeln!(&mut self.body, "    cvt.rzi.u64.f64 {dst}, {src};");
            }
            (RegKind::F64, RegKind::I32) => {
                let _ = writeln!(&mut self.body, "    cvt.rzi.s32.f64 {dst}, {src};");
            }
            (RegKind::F64, RegKind::U32) => {
                let _ = writeln!(&mut self.body, "    cvt.rzi.u32.f64 {dst}, {src};");
            }
            (RegKind::I32, RegKind::I64) => {
                let _ = writeln!(&mut self.body, "    cvt.s64.s32 {dst}, {src};");
            }
            (RegKind::I32, RegKind::U64) => {
                let _ = writeln!(&mut self.body, "    cvt.s64.s32 {dst}, {src};");
            }
            (RegKind::U32, RegKind::I64) | (RegKind::U32, RegKind::U64) => {
                let _ = writeln!(&mut self.body, "    cvt.u64.u32 {dst}, {src};");
            }
            (RegKind::I64, RegKind::I32)
            | (RegKind::I64, RegKind::U32)
            | (RegKind::U64, RegKind::I32)
            | (RegKind::U64, RegKind::U32) => {
                let _ = writeln!(&mut self.body, "    cvt.u32.u64 {dst}, {src};");
            }
            _ => unreachable!(),
        }
        dst
    }

    fn emit_mov(&mut self, dst: &str, src: &str, rk: RegKind) {
        if dst == src {
            return;
        }
        let ty = rk.ptx_arith_ty();
        let _ = writeln!(&mut self.body, "    mov.{ty} {dst}, {src};");
    }

    fn emit_load_elem(&mut self, space: &str, addr: &str, elem: ElemTy) -> (RegKind, String) {
        match elem {
            ElemTy::F64 => {
                let d = self.alloc_fd();
                let _ = writeln!(&mut self.body, "    ld.{space}.f64 {d}, [{addr}];");
                (RegKind::F64, d)
            }
            ElemTy::F32 => {
                let d = self.alloc_f();
                let _ = writeln!(&mut self.body, "    ld.{space}.f32 {d}, [{addr}];");
                (RegKind::F32, d)
            }
            ElemTy::F16 => {
                let h = self.alloc_rs();
                let d = self.alloc_f();
                let _ = writeln!(&mut self.body, "    ld.{space}.b16 {h}, [{addr}];");
                let _ = writeln!(&mut self.body, "    cvt.f32.f16 {d}, {h};");
                (RegKind::F32, d)
            }
            ElemTy::BF16 => {
                // Fast Triton-style integer-ALU BF16->F32 unpack (zero FP unit overhead)
                let t = self.alloc_r();
                let d = self.alloc_f();
                let _ = writeln!(&mut self.body, "    ld.{space}.u16 {t}, [{addr}];");
                let _ = writeln!(&mut self.body, "    shl.b32 {t}, {t}, 16;");
                let _ = writeln!(&mut self.body, "    mov.b32 {d}, {t};");
                (RegKind::F32, d)
            }
            ElemTy::I64 => {
                let d = self.alloc_rd();
                let _ = writeln!(&mut self.body, "    ld.{space}.s64 {d}, [{addr}];");
                (RegKind::I64, d)
            }
            ElemTy::U64 => {
                let d = self.alloc_rd();
                let _ = writeln!(&mut self.body, "    ld.{space}.u64 {d}, [{addr}];");
                (RegKind::U64, d)
            }
            ElemTy::I32 => {
                let d = self.alloc_r();
                let _ = writeln!(&mut self.body, "    ld.{space}.s32 {d}, [{addr}];");
                (RegKind::I32, d)
            }
            ElemTy::U32 => {
                let d = self.alloc_r();
                let _ = writeln!(&mut self.body, "    ld.{space}.u32 {d}, [{addr}];");
                (RegKind::U32, d)
            }
            ElemTy::I16 => {
                let d = self.alloc_r();
                let _ = writeln!(&mut self.body, "    ld.{space}.s16 {d}, [{addr}];");
                (RegKind::I32, d)
            }
            ElemTy::U16 => {
                let d = self.alloc_r();
                let _ = writeln!(&mut self.body, "    ld.{space}.u16 {d}, [{addr}];");
                (RegKind::U32, d)
            }
            ElemTy::I8 => {
                let d = self.alloc_r();
                let _ = writeln!(&mut self.body, "    ld.{space}.s8 {d}, [{addr}];");
                (RegKind::I32, d)
            }
            ElemTy::U8 | ElemTy::Bool => {
                let d = self.alloc_r();
                let _ = writeln!(&mut self.body, "    ld.{space}.u8 {d}, [{addr}];");
                (RegKind::U32, d)
            }
        }
    }

    fn emit_store_elem(&mut self, space: &str, addr: &str, elem: ElemTy, val: &str, v_rk: RegKind) {
        let tgt_rk = RegKind::from_elem(elem);
        let cval = self.coerce(val, v_rk, tgt_rk);
        match elem {
            ElemTy::F64 => {
                let _ = writeln!(&mut self.body, "    st.{space}.f64 [{addr}], {cval};");
            }
            ElemTy::F32 => {
                let _ = writeln!(&mut self.body, "    st.{space}.f32 [{addr}], {cval};");
            }
            ElemTy::F16 => {
                let h = self.alloc_rs();
                let _ = writeln!(&mut self.body, "    cvt.rn.f16.f32 {h}, {cval};");
                let _ = writeln!(&mut self.body, "    st.{space}.b16 [{addr}], {h};");
            }
            ElemTy::BF16 => {
                let h = self.alloc_rs();
                let _ = writeln!(&mut self.body, "    cvt.rn.bf16.f32 {h}, {cval};");
                let _ = writeln!(&mut self.body, "    st.{space}.b16 [{addr}], {h};");
            }
            ElemTy::I64 => {
                let _ = writeln!(&mut self.body, "    st.{space}.s64 [{addr}], {cval};");
            }
            ElemTy::U64 => {
                let _ = writeln!(&mut self.body, "    st.{space}.u64 [{addr}], {cval};");
            }
            ElemTy::I32 => {
                let _ = writeln!(&mut self.body, "    st.{space}.s32 [{addr}], {cval};");
            }
            ElemTy::U32 => {
                let _ = writeln!(&mut self.body, "    st.{space}.u32 [{addr}], {cval};");
            }
            ElemTy::I16 | ElemTy::U16 => {
                let _ = writeln!(&mut self.body, "    st.{space}.u16 [{addr}], {cval};");
            }
            ElemTy::I8 | ElemTy::U8 | ElemTy::Bool => {
                let _ = writeln!(&mut self.body, "    st.{space}.u8 [{addr}], {cval};");
            }
        }
    }

    fn emit_byte_addr(&mut self, base: &str, idx64: &str, elem: ElemTy) -> String {
        let shift = match elem.byte_size() {
            8 => 3u32,
            4 => 2,
            2 => 1,
            _ => 0,
        };
        let addr = self.alloc_rd();
        if shift == 0 {
            let _ = writeln!(&mut self.body, "    add.u64 {addr}, {base}, {idx64};");
        } else {
            let off = self.alloc_rd();
            let _ = writeln!(&mut self.body, "    shl.b64 {off}, {idx64}, {shift};");
            let _ = writeln!(&mut self.body, "    add.u64 {addr}, {base}, {off};");
        }
        addr
    }

    fn emit_cond_pred(&mut self, expr: &Expr) -> String {
        let (rk, reg) = self.emit_expr(expr, None);
        let p = self.alloc_p();
        match rk {
            RegKind::I64 | RegKind::U64 => {
                let _ = writeln!(&mut self.body, "    setp.ne.u64 {p}, {reg}, 0;");
            }
            RegKind::I32 | RegKind::U32 => {
                let _ = writeln!(&mut self.body, "    setp.ne.u32 {p}, {reg}, 0;");
            }
            RegKind::F32 => {
                let _ = writeln!(&mut self.body, "    setp.ne.f32 {p}, {reg}, 0f00000000;");
            }
            RegKind::F64 => {
                let _ = writeln!(&mut self.body, "    setp.ne.f64 {p}, {reg}, 0d0000000000000000;");
            }
        }
        p
    }

    fn emit_expr(&mut self, expr: &Expr, hint: Option<RegKind>) -> (RegKind, String) {
        match expr {
            Expr::Int(v, _) => {
                let rk = match hint {
                    Some(RegKind::I32) => RegKind::I32,
                    Some(RegKind::U32) => RegKind::U32,
                    Some(RegKind::U64) => RegKind::U64,
                    _ => RegKind::I64,
                };
                let d = self.alloc_reg(rk);
                match rk {
                    RegKind::I32 => {
                        let _ = writeln!(&mut self.body, "    mov.s32 {d}, {};", *v as i32);
                    }
                    RegKind::U32 => {
                        let _ = writeln!(&mut self.body, "    mov.u32 {d}, {};", *v as u32);
                    }
                    RegKind::U64 => {
                        let _ = writeln!(&mut self.body, "    mov.u64 {d}, 0x{:016X}U;", *v as u64);
                    }
                    _ => {
                        if *v == i64::MIN {
                            let _ = writeln!(&mut self.body, "    mov.b64 {d}, 0x8000000000000000U;");
                        } else {
                            let _ = writeln!(&mut self.body, "    mov.s64 {d}, {v};");
                        }
                    }
                }
                (rk, d)
            }
            Expr::Float(v, _) => {
                let rk = match hint {
                    Some(RegKind::F64) => RegKind::F64,
                    Some(RegKind::F32) => RegKind::F32,
                    _ => {
                        if v.is_finite() && (*v as f32).is_finite() {
                            RegKind::F32
                        } else {
                            RegKind::F64
                        }
                    }
                };
                let d = self.alloc_reg(rk);
                if rk == RegKind::F32 {
                    let _ = writeln!(&mut self.body, "    mov.f32 {d}, 0f{:08X};", (*v as f32).to_bits());
                } else {
                    let _ = writeln!(&mut self.body, "    mov.f64 {d}, 0d{:016X};", v.to_bits());
                }
                (rk, d)
            }
            Expr::Bool(b, _) => {
                let d = self.alloc_r();
                let _ = writeln!(&mut self.body, "    mov.u32 {d}, {};", if *b { 1 } else { 0 });
                (RegKind::U32, d)
            }
            Expr::Var(n, _) => {
                if let Some((rk, r)) = self.vars.get(n).cloned() {
                    (rk, r)
                } else {
                    let d = self.alloc_rd();
                    let _ = writeln!(&mut self.body, "    mov.s64 {d}, 0;");
                    (RegKind::I64, d)
                }
            }
            Expr::Len(b, _) => {
                if let Some((_, _, len)) = self.local_arrays.get(b) {
                    let len = *len;
                    let d = self.alloc_rd();
                    let _ = writeln!(&mut self.body, "    mov.s64 {d}, {len};");
                    return (RegKind::I64, d);
                }
                let r = self.bufs.get(b).and_then(|(_, _, ds)| ds.first()).cloned();
                (RegKind::I64, r.unwrap_or_else(|| { let d = self.alloc_rd(); let _ = writeln!(&mut self.body, "    mov.s64 {d}, 0;"); d }))
            }
            Expr::Rows(b, _) | Expr::Dim0(b, _) => {
                let r = self.bufs.get(b).and_then(|(_, _, ds)| ds.first()).cloned();
                (RegKind::I64, r.unwrap_or_else(|| { let d = self.alloc_rd(); let _ = writeln!(&mut self.body, "    mov.s64 {d}, 0;"); d }))
            }
            Expr::Cols(b, _) | Expr::Dim1(b, _) => {
                let r = self.bufs.get(b).and_then(|(_, _, ds)| ds.get(1)).cloned();
                (RegKind::I64, r.unwrap_or_else(|| { let d = self.alloc_rd(); let _ = writeln!(&mut self.body, "    mov.s64 {d}, 0;"); d }))
            }
            Expr::Dim2(b, _) => {
                let r = self.bufs.get(b).and_then(|(_, _, ds)| ds.get(2)).cloned();
                (RegKind::I64, r.unwrap_or_else(|| { let d = self.alloc_rd(); let _ = writeln!(&mut self.body, "    mov.s64 {d}, 0;"); d }))
            }
            Expr::Index { buf, index, .. } => {
                if let Some(ref vl) = self.vec_lane {
                    if let Some((_, regs)) = vl.reads.get(buf).filter(|(text, _)| *text == index.format_canonical()) {
                        return regs[vl.lane].clone();
                    }
                }
                let (irk, ireg) = self.emit_expr(index, Some(RegKind::I64));
                let idx64 = self.coerce(&ireg, irk, RegKind::I64);
                if let Some((sym, elem, _)) = self.local_arrays.get(buf).cloned() {
                    let base = self.alloc_rd();
                    let _ = writeln!(&mut self.body, "    mov.u64 {base}, {sym};");
                    let addr = self.emit_byte_addr(&base, &idx64, elem);
                    self.emit_load_elem("local", &addr, elem)
                } else if let Some((base, elem, _)) = self.bufs.get(buf).cloned() {
                    let addr = self.emit_byte_addr(&base, &idx64, elem);
                    self.emit_load_elem("global", &addr, elem)
                } else {
                    let d = self.alloc_f();
                    let _ = writeln!(&mut self.body, "    mov.f32 {d}, 0f00000000;");
                    (RegKind::F32, d)
                }
            }
            Expr::Index2D { buf, row, col, .. } => {
                if let Some(ref vl) = self.vec_lane {
                    let row_ok = vl
                        .row_var
                        .as_deref()
                        .is_some_and(|rv| matches!(row.as_ref(), Expr::Var(v, _) if v == rv));
                    if row_ok && matches!(col.as_ref(), Expr::Var(v, _) if v == &vl.axis_var) {
                        if let Some((_, regs)) = vl.reads.get(buf) {
                            return regs[vl.lane].clone();
                        }
                    }
                }
                let (rrk, rreg) = self.emit_expr(row, Some(RegKind::I64));
                let (crk, creg) = self.emit_expr(col, Some(RegKind::I64));
                let r64 = self.coerce(&rreg, rrk, RegKind::I64);
                let c64 = self.coerce(&creg, crk, RegKind::I64);
                if let Some((base, elem, dims)) = self.bufs.get(buf).cloned() {
                    let cols_r = dims[1].clone();
                    let flat = self.alloc_rd();
                    let _ = writeln!(&mut self.body, "    mad.lo.u64 {flat}, {r64}, {cols_r}, {c64};");
                    let addr = self.emit_byte_addr(&base, &flat, elem);
                    self.emit_load_elem("global", &addr, elem)
                } else {
                    let d = self.alloc_f();
                    let _ = writeln!(&mut self.body, "    mov.f32 {d}, 0f00000000;");
                    (RegKind::F32, d)
                }
            }
            Expr::Index3D { buf, i0, i1, i2, .. } => {
                if let Some(reg) = self.emit_lane_3d(expr, buf, i0) {
                    return reg;
                }
                let (k0, r0) = self.emit_expr(i0, Some(RegKind::I64));
                let (k1, r1) = self.emit_expr(i1, Some(RegKind::I64));
                let (k2, r2) = self.emit_expr(i2, Some(RegKind::I64));
                let v0 = self.coerce(&r0, k0, RegKind::I64);
                let v1 = self.coerce(&r1, k1, RegKind::I64);
                let v2 = self.coerce(&r2, k2, RegKind::I64);
                if let Some((base, elem, dims)) = self.bufs.get(buf).cloned() {
                    let d1_r = dims[1].clone();
                    let d2_r = dims[2].clone();
                    let t = self.alloc_rd();
                    let flat = self.alloc_rd();
                    let _ = writeln!(&mut self.body, "    mad.lo.u64 {t}, {v0}, {d1_r}, {v1};");
                    let _ = writeln!(&mut self.body, "    mad.lo.u64 {flat}, {t}, {d2_r}, {v2};");
                    let addr = self.emit_byte_addr(&base, &flat, elem);
                    self.emit_load_elem("global", &addr, elem)
                } else {
                    let d = self.alloc_f();
                    let _ = writeln!(&mut self.body, "    mov.f32 {d}, 0f00000000;");
                    (RegKind::F32, d)
                }
            }
            Expr::UnaryOp { op, expr, .. } => match op {
                UnaryOp::Neg => {
                    let (rk, a) = self.emit_expr(expr, hint);
                    match rk {
                        RegKind::F32 | RegKind::F64 | RegKind::I32 | RegKind::I64 => {
                            let d = self.alloc_reg(rk);
                            let _ = writeln!(&mut self.body, "    neg.{} {d}, {a};", rk.ptx_arith_ty());
                            (rk, d)
                        }
                        RegKind::U32 => {
                            let d = self.alloc_r();
                            let _ = writeln!(&mut self.body, "    neg.s32 {d}, {a};");
                            (RegKind::I32, d)
                        }
                        RegKind::U64 => {
                            let d = self.alloc_rd();
                            let _ = writeln!(&mut self.body, "    neg.s64 {d}, {a};");
                            (RegKind::I64, d)
                        }
                    }
                }
                UnaryOp::Not => {
                    let p = self.emit_cond_pred(expr);
                    let d = self.alloc_r();
                    let _ = writeln!(&mut self.body, "    selp.u32 {d}, 0, 1, {p};");
                    (RegKind::U32, d)
                }
            },
            Expr::BinOp { op: BinOp::And, lhs, rhs, .. } => {
                // Short-circuit `and`
                let res = self.alloc_r();
                let lbl_end = self.alloc_lbl("AND_END");
                let _ = writeln!(&mut self.body, "    mov.u32 {res}, 0;");
                let pl = self.emit_cond_pred(lhs);
                let _ = writeln!(&mut self.body, "    @!{pl} bra {lbl_end};");
                let pr = self.emit_cond_pred(rhs);
                let _ = writeln!(&mut self.body, "    selp.u32 {res}, 1, 0, {pr};");
                let _ = writeln!(&mut self.body, "{lbl_end}:");
                (RegKind::U32, res)
            }
            Expr::BinOp { op: BinOp::Or, lhs, rhs, .. } => {
                // Short-circuit `or`
                let res = self.alloc_r();
                let lbl_end = self.alloc_lbl("OR_END");
                let _ = writeln!(&mut self.body, "    mov.u32 {res}, 1;");
                let pl = self.emit_cond_pred(lhs);
                let _ = writeln!(&mut self.body, "    @{pl} bra {lbl_end};");
                let pr = self.emit_cond_pred(rhs);
                let _ = writeln!(&mut self.body, "    selp.u32 {res}, 1, 0, {pr};");
                let _ = writeln!(&mut self.body, "{lbl_end}:");
                (RegKind::U32, res)
            }
            Expr::BinOp { op, lhs, rhs, .. } => {
                if let Some(v) = self.lane_bits(expr) {
                    return self.emit_expr(&Expr::Int(v, expr.span()), hint);
                }
                let lt = infer_expr_ty(lhs, self.vt);
                let rt = infer_expr_ty(rhs, self.vt);
                let op_rk = Self::promote_binop_rk(*op, lt, rt, lhs, rhs, hint);
                let (lrk, lreg) = self.emit_expr(lhs, Some(op_rk));
                let (rrk, rreg) = self.emit_expr(
                    rhs,
                    if matches!(op, BinOp::Shl | BinOp::Shr) {
                        Some(RegKind::U32)
                    } else {
                        Some(op_rk)
                    },
                );
                let a = self.coerce(&lreg, lrk, op_rk);
                if matches!(op, BinOp::Shl | BinOp::Shr) {
                    let sh = self.coerce(&rreg, rrk, RegKind::U32);
                    let d = self.alloc_reg(op_rk);
                    match op {
                        BinOp::Shl => {
                            let _ = writeln!(&mut self.body, "    shl.{} {d}, {a}, {sh};", op_rk.ptx_bit_ty());
                        }
                        BinOp::Shr => {
                            let sty = match op_rk {
                                RegKind::I64 => "s64",
                                RegKind::U64 => "u64",
                                RegKind::I32 => "s32",
                                _ => "u32",
                            };
                            let _ = writeln!(&mut self.body, "    shr.{sty} {d}, {a}, {sh};");
                        }
                        _ => unreachable!(),
                    }
                    return (op_rk, d);
                }

                let b = self.coerce(&rreg, rrk, op_rk);
                match op {
                    BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne => {
                        let cmp = match op {
                            BinOp::Lt => "lt",
                            BinOp::Le => "le",
                            BinOp::Gt => "gt",
                            BinOp::Ge => "ge",
                            BinOp::Eq => "eq",
                            BinOp::Ne => "ne",
                            _ => unreachable!(),
                        };
                        let p = self.alloc_p();
                        let d = self.alloc_r();
                        let _ = writeln!(
                            &mut self.body,
                            "    setp.{cmp}.{} {p}, {a}, {b};\n    selp.u32 {d}, 1, 0, {p};",
                            op_rk.ptx_arith_ty()
                        );
                        (RegKind::U32, d)
                    }
                    BinOp::Add => {
                        let d = self.alloc_reg(op_rk);
                        let _ = writeln!(&mut self.body, "    add.{} {d}, {a}, {b};", op_rk.ptx_arith_ty());
                        (op_rk, d)
                    }
                    BinOp::Sub => {
                        let d = self.alloc_reg(op_rk);
                        let _ = writeln!(&mut self.body, "    sub.{} {d}, {a}, {b};", op_rk.ptx_arith_ty());
                        (op_rk, d)
                    }
                    BinOp::Mul => {
                        let d = self.alloc_reg(op_rk);
                        if op_rk.is_float() {
                            let _ = writeln!(&mut self.body, "    mul.{} {d}, {a}, {b};", op_rk.ptx_arith_ty());
                        } else {
                            let _ = writeln!(&mut self.body, "    mul.lo.{} {d}, {a}, {b};", op_rk.ptx_arith_ty());
                        }
                        (op_rk, d)
                    }
                    BinOp::Div => {
                        let d = self.alloc_reg(op_rk);
                        if op_rk.is_float() {
                            let _ = writeln!(&mut self.body, "    div.rn.{} {d}, {a}, {b};", op_rk.ptx_arith_ty());
                        } else {
                            let _ = writeln!(&mut self.body, "    div.{} {d}, {a}, {b};", op_rk.ptx_arith_ty());
                        }
                        (op_rk, d)
                    }
                    BinOp::FloorDiv => {
                        let d = self.alloc_reg(op_rk);
                        if op_rk.is_float() {
                            let t = self.alloc_reg(op_rk);
                            let _ = writeln!(&mut self.body, "    div.rn.{} {t}, {a}, {b};", op_rk.ptx_arith_ty());
                            let _ = writeln!(&mut self.body, "    cvt.rmi.{0}.{0} {d}, {t};", op_rk.ptx_arith_ty());
                        } else {
                            let _ = writeln!(&mut self.body, "    div.{} {d}, {a}, {b};", op_rk.ptx_arith_ty());
                        }
                        (op_rk, d)
                    }
                    BinOp::Mod => {
                        let d = self.alloc_reg(op_rk);
                        let _ = writeln!(&mut self.body, "    rem.{} {d}, {a}, {b};", op_rk.ptx_arith_ty());
                        (op_rk, d)
                    }
                    BinOp::BitAnd => {
                        let d = self.alloc_reg(op_rk);
                        let _ = writeln!(&mut self.body, "    and.{} {d}, {a}, {b};", op_rk.ptx_bit_ty());
                        (op_rk, d)
                    }
                    BinOp::BitOr => {
                        let d = self.alloc_reg(op_rk);
                        let _ = writeln!(&mut self.body, "    or.{} {d}, {a}, {b};", op_rk.ptx_bit_ty());
                        (op_rk, d)
                    }
                    BinOp::BitXor => {
                        let d = self.alloc_reg(op_rk);
                        let _ = writeln!(&mut self.body, "    xor.{} {d}, {a}, {b};", op_rk.ptx_bit_ty());
                        (op_rk, d)
                    }
                    BinOp::And | BinOp::Or | BinOp::Shl | BinOp::Shr => unreachable!(),
                }
            }
            Expr::Call { name, args, .. } => self.emit_call(name, args, hint),
        }
    }

    fn promote_binop_rk(
        op: BinOp,
        lt: Ty,
        rt: Ty,
        lhs: &Expr,
        rhs: &Expr,
        hint: Option<RegKind>,
    ) -> RegKind {
        if op == BinOp::Div || lt.is_float() || rt.is_float() {
            let fty = crate::pyvir::float_binop_ty(lt, rt, lhs, rhs);
            if fty == Ty::F64 && (lt == Ty::F64 || rt == Ty::F64 || hint == Some(RegKind::F64)) {
                RegKind::F64
            } else {
                RegKind::F32
            }
        } else {
            let lk = RegKind::from_ty(lt);
            let rk = RegKind::from_ty(rt);
            if lk == RegKind::I64 || rk == RegKind::I64 {
                RegKind::I64
            } else if lk == RegKind::U64 || rk == RegKind::U64 {
                RegKind::U64
            } else if lk == RegKind::I32 || rk == RegKind::I32 {
                RegKind::I32
            } else {
                RegKind::U32
            }
        }
    }

    /// `axis & mask` in an aligned vector step is a constant for each lane.
    fn lane_bits(&self, e: &Expr) -> Option<i64> {
        let vl = self.vec_lane.as_ref().filter(|vl| vl.aligned_start)?;
        match e {
            Expr::BinOp { op: BinOp::BitAnd, lhs, rhs, .. } => match (lhs.as_ref(), rhs.as_ref()) {
                (Expr::Var(v, _), Expr::Int(m, _)) if *v == vl.axis_var && (0..vl.width as i64).contains(m) => {
                    Some(vl.lane as i64 & m)
                }
                _ => None,
            },
            _ => None,
        }
    }

    /// `Some(b)` if `e` is known to lie in `0..2**b`.
    fn known_bits(&self, e: &Expr) -> Option<u32> {
        match e {
            Expr::Int(v, _) if *v >= 0 => Some(64 - v.leading_zeros()),
            Expr::Index { buf, .. } | Expr::Index2D { buf, .. } | Expr::Index3D { buf, .. } => {
                match self.bufs.get(buf)?.1 {
                    ElemTy::U8 | ElemTy::Bool => Some(8),
                    ElemTy::U16 => Some(16),
                    _ => None,
                }
            }
            Expr::BinOp { op, lhs, rhs, .. } => {
                let (l, r) = (self.known_bits(lhs), self.known_bits(rhs));
                match op {
                    BinOp::BitAnd => l.into_iter().chain(r).min(),
                    BinOp::BitOr | BinOp::BitXor => Some(l?.max(r?)),
                    BinOp::Add => Some(l?.max(r?) + 1),
                    BinOp::Shr => l,
                    _ => None,
                }
            }
            Expr::Call { name, args, .. } if matches!(name.as_str(), "i64" | "int" | "u32" | "u64") && args.len() == 1 => {
                self.known_bits(&args[0]).filter(|b| *b <= 32)
            }
            _ => None,
        }
    }

    /// Emits the low 32 bits of an integer expression, in 32-bit registers wherever the discarded high
    /// bits cannot affect them.
    fn emit_low32(&mut self, e: &Expr) -> String {
        if let Some(v) = self.lane_bits(e) {
            return self.emit_low32(&Expr::Int(v, e.span()));
        }
        match e {
            Expr::Int(v, _) => {
                let d = self.alloc_r();
                let _ = writeln!(&mut self.body, "    mov.u32 {d}, {};", *v as u32);
                d
            }
            Expr::BinOp { op, lhs, rhs, .. }
                if infer_expr_ty(lhs, self.vt).is_int()
                    && infer_expr_ty(rhs, self.vt).is_int()
                    && match op {
                        BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor | BinOp::Add | BinOp::Sub | BinOp::Mul => true,
                        BinOp::Shl => matches!(rhs.as_ref(), Expr::Int(k, _) if (0..32).contains(k)),
                        BinOp::Shr => self.known_bits(lhs).is_some_and(|b| b <= 32),
                        _ => false,
                    } =>
            {
                let inst = match op {
                    BinOp::BitAnd => "and.b32",
                    BinOp::BitOr => "or.b32",
                    BinOp::BitXor => "xor.b32",
                    BinOp::Add => "add.u32",
                    BinOp::Sub => "sub.u32",
                    BinOp::Mul => "mul.lo.u32",
                    BinOp::Shl => "shl.b32",
                    _ => "shr.u32",
                };
                let (a, b) = (self.emit_low32(lhs), self.emit_low32(rhs));
                let d = self.alloc_r();
                let _ = writeln!(&mut self.body, "    {inst} {d}, {a}, {b};");
                d
            }
            Expr::Call { name, args, .. }
                if matches!(name.as_str(), "i64" | "int" | "u64" | "u32" | "i32")
                    && args.len() == 1
                    && infer_expr_ty(&args[0], self.vt).is_int() =>
            {
                self.emit_low32(&args[0])
            }
            _ => {
                let (rk, r) = self.emit_expr(e, Some(RegKind::U32));
                self.coerce(&r, rk, RegKind::U32)
            }
        }
    }

    /// Register of the active lane for `buf[i0, row, axis]`; the whole vector is loaded at its first use.
    fn emit_lane_3d(&mut self, e: &Expr, buf: &str, i0: &Expr) -> Option<(RegKind, String)> {
        let vl = self.vec_lane.as_ref()?;
        let (row0, plane) = vl.planes.get(buf).cloned()?;
        let (lane, width, base_idx, key) = (vl.lane, vl.width, vl.base_idx.clone(), e.format_canonical());
        if !vl.loaded_3d.contains_key(&key) {
            let origin = if matches!(i0, Expr::Int(0, _)) {
                row0
            } else {
                let (k, r) = self.emit_expr(i0, Some(RegKind::I64));
                let i = self.coerce(&r, k, RegKind::I64);
                let d = self.alloc_rd();
                let _ = writeln!(&mut self.body, "    mad.lo.u64 {d}, {i}, {plane}, {row0};");
                d
            };
            let addr = self.emit_byte_addr(&origin, &base_idx, ElemTy::F32);
            let regs = self.emit_vec_load_global(&addr, ElemTy::F32, width);
            self.vec_lane.as_mut()?.loaded_3d.insert(key.clone(), regs);
        }
        self.vec_lane.as_ref()?.loaded_3d[&key].get(lane).cloned()
    }

    fn emit_call(&mut self, name: &str, args: &[Expr], hint: Option<RegKind>) -> (RegKind, String) {
        match name {
            "max" | "min" => {
                let lt = infer_expr_ty(&args[0], self.vt);
                let rt = infer_expr_ty(&args[1], self.vt);
                let rk = Self::promote_binop_rk(BinOp::Add, lt, rt, &args[0], &args[1], hint);
                let (k0, r0) = self.emit_expr(&args[0], Some(rk));
                let (k1, r1) = self.emit_expr(&args[1], Some(rk));
                let a = self.coerce(&r0, k0, rk);
                let b = self.coerce(&r1, k1, rk);
                let d = self.alloc_reg(rk);
                let _ = writeln!(&mut self.body, "    {name}.{} {d}, {a}, {b};", rk.ptx_arith_ty());
                (rk, d)
            }
            "abs" => {
                let (rk, a) = self.emit_expr(&args[0], hint);
                if matches!(rk, RegKind::U32 | RegKind::U64) {
                    return (rk, a);
                }
                let d = self.alloc_reg(rk);
                let _ = writeln!(&mut self.body, "    abs.{} {d}, {a};", rk.ptx_arith_ty());
                (rk, d)
            }
            "sqrt" => {
                let at = infer_expr_ty(&args[0], self.vt);
                let rk = if at == Ty::F64 { RegKind::F64 } else { RegKind::F32 };
                let (k0, r0) = self.emit_expr(&args[0], Some(rk));
                let a = self.coerce(&r0, k0, rk);
                let d = self.alloc_reg(rk);
                let _ = writeln!(&mut self.body, "    sqrt.rn.{} {d}, {a};", rk.ptx_arith_ty());
                (rk, d)
            }
            "exp" => {
                let at = infer_expr_ty(&args[0], self.vt);
                let want_f64 = at == Ty::F64;
                let (k0, r0) = self.emit_expr(&args[0], Some(RegKind::F32));
                let a = self.coerce(&r0, k0, RegKind::F32);
                let s = self.alloc_f();
                let d = self.alloc_f();
                let _ = writeln!(&mut self.body, "    mul.f32 {s}, {a}, 0f3FB8AA3B;");
                let _ = writeln!(&mut self.body, "    ex2.approx.f32 {d}, {s};");
                if want_f64 {
                    let d64 = self.coerce(&d, RegKind::F32, RegKind::F64);
                    (RegKind::F64, d64)
                } else {
                    (RegKind::F32, d)
                }
            }
            "log" => {
                let at = infer_expr_ty(&args[0], self.vt);
                let want_f64 = at == Ty::F64;
                let (k0, r0) = self.emit_expr(&args[0], Some(RegKind::F32));
                let a = self.coerce(&r0, k0, RegKind::F32);
                let s = self.alloc_f();
                let d = self.alloc_f();
                let _ = writeln!(&mut self.body, "    lg2.approx.f32 {s}, {a};");
                let _ = writeln!(&mut self.body, "    mul.f32 {d}, {s}, 0f3F317218;");
                if want_f64 {
                    let d64 = self.coerce(&d, RegKind::F32, RegKind::F64);
                    (RegKind::F64, d64)
                } else {
                    (RegKind::F32, d)
                }
            }
            "tanh" => {
                let at = infer_expr_ty(&args[0], self.vt);
                let want_f64 = at == Ty::F64;
                let (k0, r0) = self.emit_expr(&args[0], Some(RegKind::F32));
                let a = self.coerce(&r0, k0, RegKind::F32);
                let d = self.alloc_f();
                let _ = writeln!(&mut self.body, "    tanh.approx.f32 {d}, {a};");
                if want_f64 {
                    let d64 = self.coerce(&d, RegKind::F32, RegKind::F64);
                    (RegKind::F64, d64)
                } else {
                    (RegKind::F32, d)
                }
            }
            "sin" | "cos" => {
                let at = infer_expr_ty(&args[0], self.vt);
                let want_f64 = at == Ty::F64;
                let (k0, r0) = self.emit_expr(&args[0], Some(RegKind::F32));
                let a = self.coerce(&r0, k0, RegKind::F32);
                let d = self.alloc_f();
                let _ = writeln!(&mut self.body, "    {name}.approx.f32 {d}, {a};");
                if want_f64 {
                    let d64 = self.coerce(&d, RegKind::F32, RegKind::F64);
                    (RegKind::F64, d64)
                } else {
                    (RegKind::F32, d)
                }
            }
            "isnan" | "isfinite" | "isinf" => {
                let at = infer_expr_ty(&args[0], self.vt);
                let target_rk = if at == Ty::F64 { RegKind::F64 } else { RegKind::F32 };
                let (k0, r0) = self.emit_expr(&args[0], Some(target_rk));
                let a = self.coerce(&r0, k0, target_rk);
                let p = self.alloc_p();
                let d = self.alloc_r();
                let test_op = match name {
                    "isnan" => "notanumber",
                    "isfinite" => "finite",
                    _ => "infinite",
                };
                let _ = writeln!(
                    &mut self.body,
                    "    testp.{test_op}.{} {p}, {a};\n    selp.u32 {d}, 1, 0, {p};",
                    target_rk.ptx_arith_ty()
                );
                (RegKind::U32, d)
            }
            "f32" => {
                let (k0, r0) = self.emit_expr(&args[0], Some(RegKind::F32));
                let d = self.coerce(&r0, k0, RegKind::F32);
                (RegKind::F32, d)
            }
            "f64" | "float" => {
                let (k0, r0) = self.emit_expr(&args[0], Some(RegKind::F64));
                let d = self.coerce(&r0, k0, RegKind::F64);
                (RegKind::F64, d)
            }
            "f16" => {
                let (k0, r0) = self.emit_expr(&args[0], Some(RegKind::F32));
                let f = self.coerce(&r0, k0, RegKind::F32);
                let h = self.alloc_rs();
                let d = self.alloc_f();
                let _ = writeln!(&mut self.body, "    cvt.rn.f16.f32 {h}, {f};");
                let _ = writeln!(&mut self.body, "    cvt.f32.f16 {d}, {h};");
                (RegKind::F32, d)
            }
            "bf16" => {
                let (k0, r0) = self.emit_expr(&args[0], Some(RegKind::F32));
                let f = self.coerce(&r0, k0, RegKind::F32);
                let h = self.alloc_rs();
                let t = self.alloc_r();
                let d = self.alloc_f();
                let _ = writeln!(&mut self.body, "    cvt.rn.bf16.f32 {h}, {f};");
                let _ = writeln!(&mut self.body, "    cvt.u32.u16 {t}, {h};");
                let _ = writeln!(&mut self.body, "    shl.b32 {t}, {t}, 16;");
                let _ = writeln!(&mut self.body, "    mov.b32 {d}, {t};");
                (RegKind::F32, d)
            }
            "i64" | "int" => {
                let (k0, r0) = self.emit_expr(&args[0], Some(RegKind::I64));
                let d = self.coerce(&r0, k0, RegKind::I64);
                (RegKind::I64, d)
            }
            "u64" => {
                let (k0, r0) = self.emit_expr(&args[0], Some(RegKind::U64));
                let d = self.coerce(&r0, k0, RegKind::U64);
                (RegKind::U64, d)
            }
            "i32" => {
                let (k0, r0) = self.emit_expr(&args[0], Some(RegKind::I32));
                let d = self.coerce(&r0, k0, RegKind::I32);
                (RegKind::I32, d)
            }
            "u32" => {
                let (k0, r0) = self.emit_expr(&args[0], Some(RegKind::U32));
                let d = self.coerce(&r0, k0, RegKind::U32);
                (RegKind::U32, d)
            }
            "i16" => {
                let (k0, r0) = self.emit_expr(&args[0], Some(RegKind::I32));
                let r = self.coerce(&r0, k0, RegKind::I32);
                let d = self.alloc_r();
                let _ = writeln!(&mut self.body, "    shl.b32 {d}, {r}, 16;\n    shr.s32 {d}, {d}, 16;");
                (RegKind::I32, d)
            }
            "u16" => {
                let (k0, r0) = self.emit_expr(&args[0], Some(RegKind::U32));
                let r = self.coerce(&r0, k0, RegKind::U32);
                let d = self.alloc_r();
                let _ = writeln!(&mut self.body, "    and.b32 {d}, {r}, 65535;");
                (RegKind::U32, d)
            }
            "i8" => {
                let (k0, r0) = self.emit_expr(&args[0], Some(RegKind::I32));
                let r = self.coerce(&r0, k0, RegKind::I32);
                let d = self.alloc_r();
                let _ = writeln!(&mut self.body, "    shl.b32 {d}, {r}, 24;\n    shr.s32 {d}, {d}, 24;");
                (RegKind::I32, d)
            }
            "u8" => {
                let (k0, r0) = self.emit_expr(&args[0], Some(RegKind::U32));
                let r = self.coerce(&r0, k0, RegKind::U32);
                let d = self.alloc_r();
                let _ = writeln!(&mut self.body, "    and.b32 {d}, {r}, 255;");
                (RegKind::U32, d)
            }
            "f32_to_u32" => {
                let (k0, r0) = self.emit_expr(&args[0], Some(RegKind::F32));
                let f = self.coerce(&r0, k0, RegKind::F32);
                let d = self.alloc_r();
                let _ = writeln!(&mut self.body, "    mov.b32 {d}, {f};");
                (RegKind::U32, d)
            }
            "u32_to_f32" => {
                let u = self.emit_low32(&args[0]);
                let d = self.alloc_f();
                let _ = writeln!(&mut self.body, "    mov.b32 {d}, {u};");
                (RegKind::F32, d)
            }
            "select" => {
                let p = self.emit_cond_pred(&args[0]);
                let lt = infer_expr_ty(&args[1], self.vt);
                let rt = infer_expr_ty(&args[2], self.vt);
                let rk = Self::promote_binop_rk(BinOp::Add, lt, rt, &args[1], &args[2], hint);
                let (k1, r1) = self.emit_expr(&args[1], Some(rk));
                let (k2, r2) = self.emit_expr(&args[2], Some(rk));
                let a = self.coerce(&r1, k1, rk);
                let b = self.coerce(&r2, k2, rk);
                let d = self.alloc_reg(rk);
                let _ = writeln!(&mut self.body, "    selp.{} {d}, {a}, {b}, {p};", rk.ptx_arith_ty());
                (rk, d)
            }
            _ => {
                let d = self.alloc_rd();
                let _ = writeln!(&mut self.body, "    mov.s64 {d}, 0;");
                (RegKind::I64, d)
            }
        }
    }

    fn emit_stmt(&mut self, stmt: &Stmt, guard_scalar_stores: bool) {
        match stmt {
            Stmt::Requires(_, _) | Stmt::Ensures(_, _) | Stmt::Return(_, _) | Stmt::ReturnTuple(_, _) => {}
            Stmt::LocalArray { name, elem, len, .. } => {
                let sym = format!("loc_{}", c_ident(name));
                let bytes = len * elem.byte_size();
                if !self.local_arrays.contains_key(name) {
                    let _ = writeln!(&mut self.locals_hdr, "    .local .align 8 .b8 {sym}[{bytes}];");
                    self.local_arrays.insert(name.clone(), (sym.clone(), *elem, *len));
                }
                // Zero-initialize small local arrays (matches C `= {0}` semantics)
                let base = self.alloc_rd();
                let _ = writeln!(&mut self.body, "    mov.u64 {base}, {sym};");
                let zero_r = match RegKind::from_elem(*elem) {
                    RegKind::F64 => {
                        let z = self.alloc_fd();
                        let _ = writeln!(&mut self.body, "    mov.f64 {z}, 0d0000000000000000;");
                        (RegKind::F64, z)
                    }
                    RegKind::F32 => {
                        let z = self.alloc_f();
                        let _ = writeln!(&mut self.body, "    mov.f32 {z}, 0f00000000;");
                        (RegKind::F32, z)
                    }
                    RegKind::I64 | RegKind::U64 => {
                        let z = self.alloc_rd();
                        let _ = writeln!(&mut self.body, "    mov.u64 {z}, 0;");
                        (RegKind::U64, z)
                    }
                    RegKind::I32 | RegKind::U32 => {
                        let z = self.alloc_r();
                        let _ = writeln!(&mut self.body, "    mov.u32 {z}, 0;");
                        (RegKind::U32, z)
                    }
                };
                if *len <= 32 {
                    for k in 0..*len {
                        let off = k * elem.byte_size();
                        let addr = if off == 0 {
                            base.clone()
                        } else {
                            let a = self.alloc_rd();
                            let _ = writeln!(&mut self.body, "    add.u64 {a}, {base}, {off};");
                            a
                        };
                        self.emit_store_elem("local", &addr, *elem, &zero_r.1, zero_r.0);
                    }
                } else {
                    let idx = self.alloc_rd();
                    let p = self.alloc_p();
                    let lbl_z = self.alloc_lbl("ZLOC");
                    let lbl_ze = self.alloc_lbl("ZLOC_END");
                    let _ = writeln!(&mut self.body, "    mov.u64 {idx}, 0;");
                    let _ = writeln!(&mut self.body, "{lbl_z}:");
                    let _ = writeln!(&mut self.body, "    setp.ge.u64 {p}, {idx}, {len};");
                    let _ = writeln!(&mut self.body, "    @{p} bra {lbl_ze};");
                    let addr = self.emit_byte_addr(&base, &idx, *elem);
                    self.emit_store_elem("local", &addr, *elem, &zero_r.1, zero_r.0);
                    let _ = writeln!(&mut self.body, "    add.u64 {idx}, {idx}, 1;");
                    let _ = writeln!(&mut self.body, "    bra {lbl_z};");
                    let _ = writeln!(&mut self.body, "{lbl_ze}:");
                }
            }
            Stmt::Let { name, ty, value, .. } => {
                let tgt_ty = ty.or_else(|| self.vt.get(name).copied()).unwrap_or_else(|| infer_expr_ty(value, self.vt));
                let tgt_rk = RegKind::from_ty(tgt_ty);
                let (vrk, vreg) = self.emit_expr(value, Some(tgt_rk));
                let cval = self.coerce(&vreg, vrk, tgt_rk);
                if let Some((prev_rk, prev_reg)) = self.vars.get(name).cloned() {
                    if prev_rk == tgt_rk {
                        self.emit_mov(&prev_reg, &cval, tgt_rk);
                        return;
                    }
                }
                let dst = self.alloc_reg(tgt_rk);
                self.emit_mov(&dst, &cval, tgt_rk);
                self.vars.insert(name.clone(), (tgt_rk, dst));
            }
            Stmt::AugAssign { name, op, value, .. } => {
                if let Some((rk, dst)) = self.vars.get(name).cloned() {
                    let (vrk, vreg) = self.emit_expr(value, Some(rk));
                    let b = self.coerce(&vreg, vrk, rk);
                    match op {
                        BinOp::Add => {
                            let _ = writeln!(&mut self.body, "    add.{} {dst}, {dst}, {b};", rk.ptx_arith_ty());
                        }
                        BinOp::Sub => {
                            let _ = writeln!(&mut self.body, "    sub.{} {dst}, {dst}, {b};", rk.ptx_arith_ty());
                        }
                        BinOp::Mul => {
                            if rk.is_float() {
                                let _ = writeln!(&mut self.body, "    mul.{} {dst}, {dst}, {b};", rk.ptx_arith_ty());
                            } else {
                                let _ = writeln!(&mut self.body, "    mul.lo.{} {dst}, {dst}, {b};", rk.ptx_arith_ty());
                            }
                        }
                        BinOp::BitAnd => {
                            let _ = writeln!(&mut self.body, "    and.{} {dst}, {dst}, {b};", rk.ptx_bit_ty());
                        }
                        BinOp::BitOr => {
                            let _ = writeln!(&mut self.body, "    or.{} {dst}, {dst}, {b};", rk.ptx_bit_ty());
                        }
                        BinOp::BitXor => {
                            let _ = writeln!(&mut self.body, "    xor.{} {dst}, {dst}, {b};", rk.ptx_bit_ty());
                        }
                        _ => {}
                    }
                }
            }
            Stmt::IndexAssign { buf, index, value, .. } => {
                let vec_write_elem = self.vec_lane.as_ref().and_then(|vl| {
                    if matches!(index, Expr::Var(v, _) if v == &vl.axis_var) {
                        vl.writes.get(buf).and_then(|(is_2d, elem, _)| (!*is_2d).then_some(*elem))
                    } else {
                        None
                    }
                });
                if let Some(elem) = vec_write_elem {
                    let tgt_rk = RegKind::from_elem(elem);
                    let (vrk, vreg) = self.emit_expr(value, Some(tgt_rk));
                    let cval = self.coerce(&vreg, vrk, tgt_rk);
                    let sv = self.alloc_reg(tgt_rk);
                    self.emit_mov(&sv, &cval, tgt_rk);
                    if let Some(ref mut vl) = self.vec_lane {
                        let lane = vl.lane;
                        if let Some((_, _, slots)) = vl.writes.get_mut(buf) {
                            slots[lane] = Some((tgt_rk, sv));
                        }
                    }
                    return;
                }
                let skip_lbl = if guard_scalar_stores {
                    if let Some(tid_r) = self.coop_tid_reg.clone() {
                        let p = self.alloc_p();
                        let l = self.alloc_lbl("T0ST");
                        let _ = writeln!(&mut self.body, "    setp.ne.u32 {p}, {tid_r}, 0;\n    @{p} bra {l};");
                        Some(l)
                    } else {
                        None
                    }
                } else {
                    None
                };
                let (irk, ireg) = self.emit_expr(index, Some(RegKind::I64));
                let idx64 = self.coerce(&ireg, irk, RegKind::I64);
                if let Some((sym, elem, _)) = self.local_arrays.get(buf).cloned() {
                    let (vrk, vreg) = self.emit_expr(value, Some(RegKind::from_elem(elem)));
                    let base = self.alloc_rd();
                    let _ = writeln!(&mut self.body, "    mov.u64 {base}, {sym};");
                    let addr = self.emit_byte_addr(&base, &idx64, elem);
                    self.emit_store_elem("local", &addr, elem, &vreg, vrk);
                } else if let Some((base, elem, _)) = self.bufs.get(buf).cloned() {
                    let (vrk, vreg) = self.emit_expr(value, Some(RegKind::from_elem(elem)));
                    let addr = self.emit_byte_addr(&base, &idx64, elem);
                    self.emit_store_elem("global", &addr, elem, &vreg, vrk);
                }
                if let Some(l) = skip_lbl {
                    let _ = writeln!(&mut self.body, "{l}:");
                }
            }
            Stmt::Index2DAssign { buf, row, col, value, .. } => {
                let vec_write_elem = self.vec_lane.as_ref().and_then(|vl| {
                    let row_ok = vl
                        .row_var
                        .as_deref()
                        .is_some_and(|rv| matches!(row, Expr::Var(v, _) if v == rv));
                    if row_ok && matches!(col, Expr::Var(v, _) if v == &vl.axis_var) {
                        vl.writes.get(buf).and_then(|(is_2d, elem, _)| (*is_2d).then_some(*elem))
                    } else {
                        None
                    }
                });
                if let Some(elem) = vec_write_elem {
                    let tgt_rk = RegKind::from_elem(elem);
                    let (vrk, vreg) = self.emit_expr(value, Some(tgt_rk));
                    let cval = self.coerce(&vreg, vrk, tgt_rk);
                    let sv = self.alloc_reg(tgt_rk);
                    self.emit_mov(&sv, &cval, tgt_rk);
                    if let Some(ref mut vl) = self.vec_lane {
                        let lane = vl.lane;
                        if let Some((_, _, slots)) = vl.writes.get_mut(buf) {
                            slots[lane] = Some((tgt_rk, sv));
                        }
                    }
                    return;
                }
                let skip_lbl = if guard_scalar_stores {
                    if let Some(tid_r) = self.coop_tid_reg.clone() {
                        let p = self.alloc_p();
                        let l = self.alloc_lbl("T0ST2");
                        let _ = writeln!(&mut self.body, "    setp.ne.u32 {p}, {tid_r}, 0;\n    @{p} bra {l};");
                        Some(l)
                    } else {
                        None
                    }
                } else {
                    None
                };
                let (rrk, rreg) = self.emit_expr(row, Some(RegKind::I64));
                let (crk, creg) = self.emit_expr(col, Some(RegKind::I64));
                let r64 = self.coerce(&rreg, rrk, RegKind::I64);
                let c64 = self.coerce(&creg, crk, RegKind::I64);
                if let Some((base, elem, dims)) = self.bufs.get(buf).cloned() {
                    let (vrk, vreg) = self.emit_expr(value, Some(RegKind::from_elem(elem)));
                    let cols_r = dims[1].clone();
                    let flat = self.alloc_rd();
                    let _ = writeln!(&mut self.body, "    mad.lo.u64 {flat}, {r64}, {cols_r}, {c64};");
                    let addr = self.emit_byte_addr(&base, &flat, elem);
                    self.emit_store_elem("global", &addr, elem, &vreg, vrk);
                }
                if let Some(l) = skip_lbl {
                    let _ = writeln!(&mut self.body, "{l}:");
                }
            }
            Stmt::Index3DAssign { buf, i0, i1, i2, value, .. } => {
                let skip_lbl = if guard_scalar_stores {
                    if let Some(tid_r) = self.coop_tid_reg.clone() {
                        let p = self.alloc_p();
                        let l = self.alloc_lbl("T0ST3");
                        let _ = writeln!(&mut self.body, "    setp.ne.u32 {p}, {tid_r}, 0;\n    @{p} bra {l};");
                        Some(l)
                    } else {
                        None
                    }
                } else {
                    None
                };
                let (k0, r0) = self.emit_expr(i0, Some(RegKind::I64));
                let (k1, r1) = self.emit_expr(i1, Some(RegKind::I64));
                let (k2, r2) = self.emit_expr(i2, Some(RegKind::I64));
                let v0 = self.coerce(&r0, k0, RegKind::I64);
                let v1 = self.coerce(&r1, k1, RegKind::I64);
                let v2 = self.coerce(&r2, k2, RegKind::I64);
                if let Some((base, elem, dims)) = self.bufs.get(buf).cloned() {
                    let (vrk, vreg) = self.emit_expr(value, Some(RegKind::from_elem(elem)));
                    let d1_r = dims[1].clone();
                    let d2_r = dims[2].clone();
                    let t = self.alloc_rd();
                    let flat = self.alloc_rd();
                    let _ = writeln!(&mut self.body, "    mad.lo.u64 {t}, {v0}, {d1_r}, {v1};");
                    let _ = writeln!(&mut self.body, "    mad.lo.u64 {flat}, {t}, {d2_r}, {v2};");
                    let addr = self.emit_byte_addr(&base, &flat, elem);
                    self.emit_store_elem("global", &addr, elem, &vreg, vrk);
                }
                if let Some(l) = skip_lbl {
                    let _ = writeln!(&mut self.body, "{l}:");
                }
            }
            Stmt::ForRange { var, start, end, step, body, .. } => {
                let (srk, sreg) = self.emit_expr(start, Some(RegKind::I64));
                let (erk, ereg) = self.emit_expr(end, Some(RegKind::I64));
                let s64 = self.coerce(&sreg, srk, RegKind::I64);
                let e64 = self.coerce(&ereg, erk, RegKind::I64);
                let iv = self.alloc_rd();
                self.emit_mov(&iv, &s64, RegKind::I64);
                let prev = self.vars.insert(var.clone(), (RegKind::I64, iv.clone()));

                let lbl_hd = self.alloc_lbl("FOR");
                let lbl_ct = self.alloc_lbl("FOR_CONT");
                let lbl_br = self.alloc_lbl("FOR_END");
                let p = self.alloc_p();
                let st = step.unwrap_or(1).max(1);

                let _ = writeln!(&mut self.body, "{lbl_hd}:");
                let _ = writeln!(&mut self.body, "    setp.ge.s64 {p}, {iv}, {e64};");
                let _ = writeln!(&mut self.body, "    @{p} bra {lbl_br};");

                self.loop_stack.push((lbl_ct.clone(), lbl_br.clone()));
                for s in body {
                    self.emit_stmt(s, guard_scalar_stores);
                }
                self.loop_stack.pop();

                let _ = writeln!(&mut self.body, "{lbl_ct}:");
                let _ = writeln!(&mut self.body, "    add.s64 {iv}, {iv}, {st};");
                let _ = writeln!(&mut self.body, "    bra {lbl_hd};");
                let _ = writeln!(&mut self.body, "{lbl_br}:");

                if let Some(p_entry) = prev {
                    self.vars.insert(var.clone(), p_entry);
                }
            }
            Stmt::While { cond, body, .. } => {
                let lbl_hd = self.alloc_lbl("WH");
                let lbl_br = self.alloc_lbl("WH_END");
                let _ = writeln!(&mut self.body, "{lbl_hd}:");
                let p = self.emit_cond_pred(cond);
                let _ = writeln!(&mut self.body, "    @!{p} bra {lbl_br};");
                self.loop_stack.push((lbl_hd.clone(), lbl_br.clone()));
                for s in body {
                    self.emit_stmt(s, guard_scalar_stores);
                }
                self.loop_stack.pop();
                let _ = writeln!(&mut self.body, "    bra {lbl_hd};");
                let _ = writeln!(&mut self.body, "{lbl_br}:");
            }
            Stmt::If { cond, then_body, else_body, .. } => {
                let p = self.emit_cond_pred(cond);
                // `if c: v = w` with a plain `w` needs no branch.
                let moves = self.vec_lane.is_some()
                    && else_body.is_empty()
                    && then_body.iter().all(|s| {
                        matches!(s, Stmt::Let { name, value: Expr::Var(..) | Expr::Int(..) | Expr::Float(..), .. }
                            if self.vars.contains_key(name))
                    });
                if moves {
                    for s in then_body {
                        let Stmt::Let { name, value, .. } = s else { continue };
                        let (rk, dst) = self.vars[name].clone();
                        let (vrk, v) = self.emit_expr(value, Some(rk));
                        let v = self.coerce(&v, vrk, rk);
                        let _ = writeln!(&mut self.body, "    @{p} mov.{} {dst}, {v};", rk.ptx_arith_ty());
                    }
                } else if else_body.is_empty() {
                    let lbl_end = self.alloc_lbl("IF_END");
                    let _ = writeln!(&mut self.body, "    @!{p} bra {lbl_end};");
                    for s in then_body {
                        self.emit_stmt(s, guard_scalar_stores);
                    }
                    let _ = writeln!(&mut self.body, "{lbl_end}:");
                } else {
                    let lbl_else = self.alloc_lbl("ELSE");
                    let lbl_end = self.alloc_lbl("IF_END");
                    let _ = writeln!(&mut self.body, "    @!{p} bra {lbl_else};");
                    for s in then_body {
                        self.emit_stmt(s, guard_scalar_stores);
                    }
                    let _ = writeln!(&mut self.body, "    bra {lbl_end};");
                    let _ = writeln!(&mut self.body, "{lbl_else}:");
                    for s in else_body {
                        self.emit_stmt(s, guard_scalar_stores);
                    }
                    let _ = writeln!(&mut self.body, "{lbl_end}:");
                }
            }
            Stmt::Break(_) => {
                if let Some((_, br)) = self.loop_stack.last().cloned() {
                    let _ = writeln!(&mut self.body, "    bra {br};");
                }
            }
            Stmt::Continue(_) => {
                if let Some((ct, _)) = self.loop_stack.last().cloned() {
                    let _ = writeln!(&mut self.body, "    bra {ct};");
                }
            }
        }
    }

    /// Emits a warp-shuffle + `.shared` 256-thread block reduction + broadcast for one accumulator.
    /// Consecutive reductions alternate between two halves of `coop_smem`: nothing makes a fast thread wait
    /// for slow ones to read a broadcast before it stores the next partial.
    fn emit_coop_block_reduce(&mut self, acc_reg: &str, op: RedOp, rk: RegKind) {
        let tid = self.coop_tid_reg.clone().unwrap();
        let smem = if self.n_block_reduces % 2 == 0 { "coop_smem" } else { "coop_smem+128" };
        self.n_block_reduces += 1;
        let lane = self.alloc_r();
        let warp = self.alloc_r();
        let _ = writeln!(&mut self.body, "    and.b32 {lane}, {tid}, 31;");
        let _ = writeln!(&mut self.body, "    shr.u32 {warp}, {tid}, 5;");

        // 1. Warp butterfly reduction
        self.emit_warp_bfly_op(acc_reg, op, rk);

        // 2. Lane 0 of each of the 8 warps writes to `coop_smem[warp]`
        let p_l0 = self.alloc_p();
        let lbl_s1 = self.alloc_lbl("CR_S1");
        let _ = writeln!(&mut self.body, "    setp.ne.u32 {p_l0}, {lane}, 0;");
        let _ = writeln!(&mut self.body, "    @{p_l0} bra {lbl_s1};");
        let w64 = self.alloc_rd();
        let saddr = self.alloc_rd();
        let shift = if rk.is_64() { 3 } else { 2 };
        let _ = writeln!(&mut self.body, "    cvt.u64.u32 {w64}, {warp};");
        let _ = writeln!(&mut self.body, "    shl.b64 {w64}, {w64}, {shift};");
        let _ = writeln!(&mut self.body, "    mov.u64 {saddr}, {smem};");
        let _ = writeln!(&mut self.body, "    add.u64 {saddr}, {saddr}, {w64};");
        let _ = writeln!(&mut self.body, "    st.shared.{} [{saddr}], {acc_reg};", rk.ptx_arith_ty());
        let _ = writeln!(&mut self.body, "{lbl_s1}:\n    bar.sync 0;");

        // 3. Warp 0 reduces the 8 warp partials and broadcasts via `coop_smem[0]`
        let p_w0 = self.alloc_p();
        let p_lt8 = self.alloc_p();
        let lbl_bc = self.alloc_lbl("CR_BC");
        let _ = writeln!(&mut self.body, "    setp.ge.u32 {p_w0}, {tid}, 32;");
        let _ = writeln!(&mut self.body, "    @{p_w0} bra {lbl_bc};");
        let _ = writeln!(&mut self.body, "    setp.lt.u32 {p_lt8}, {tid}, 8;");
        self.emit_identity_init(acc_reg, op, rk);
        let t64 = self.alloc_rd();
        let saddr2 = self.alloc_rd();
        let _ = writeln!(&mut self.body, "    cvt.u64.u32 {t64}, {tid};");
        let _ = writeln!(&mut self.body, "    shl.b64 {t64}, {t64}, {shift};");
        let _ = writeln!(&mut self.body, "    mov.u64 {saddr2}, {smem};");
        let _ = writeln!(&mut self.body, "    add.u64 {saddr2}, {saddr2}, {t64};");
        let _ = writeln!(&mut self.body, "    @{p_lt8} ld.shared.{} {acc_reg}, [{saddr2}];", rk.ptx_arith_ty());
        self.emit_warp_bfly_op(acc_reg, op, rk);
        let p_t0 = self.alloc_p();
        let _ = writeln!(&mut self.body, "    setp.eq.u32 {p_t0}, {tid}, 0;");
        let _ = writeln!(&mut self.body, "    @{p_t0} st.shared.{} [{smem}], {acc_reg};", rk.ptx_arith_ty());
        let _ = writeln!(&mut self.body, "{lbl_bc}:\n    bar.sync 0;");
        let _ = writeln!(&mut self.body, "    ld.shared.{} {acc_reg}, [{smem}];", rk.ptx_arith_ty());
    }

    fn emit_identity_init(&mut self, reg: &str, op: RedOp, rk: RegKind) {
        match (op, rk) {
            (RedOp::Sum, RegKind::F32) => {
                let _ = writeln!(&mut self.body, "    mov.f32 {reg}, 0f00000000;");
            }
            (RedOp::Max, RegKind::F32) => {
                let _ = writeln!(&mut self.body, "    mov.f32 {reg}, 0fFF800000;");
            }
            (RedOp::Min, RegKind::F32) => {
                let _ = writeln!(&mut self.body, "    mov.f32 {reg}, 0f7F800000;");
            }
            (RedOp::Sum, RegKind::F64) => {
                let _ = writeln!(&mut self.body, "    mov.f64 {reg}, 0d0000000000000000;");
            }
            (RedOp::Max, RegKind::F64) => {
                let _ = writeln!(&mut self.body, "    mov.f64 {reg}, 0dFFF0000000000000;");
            }
            (RedOp::Min, RegKind::F64) => {
                let _ = writeln!(&mut self.body, "    mov.f64 {reg}, 0d7FF0000000000000;");
            }
            (RedOp::Sum, RegKind::I32) => {
                let _ = writeln!(&mut self.body, "    mov.s32 {reg}, 0;");
            }
            (RedOp::Max, RegKind::I32) => {
                let _ = writeln!(&mut self.body, "    mov.b32 {reg}, 0x80000000U;");
            }
            (RedOp::Min, RegKind::I32) => {
                let _ = writeln!(&mut self.body, "    mov.s32 {reg}, 2147483647;");
            }
            (RedOp::Sum, RegKind::I64) => {
                let _ = writeln!(&mut self.body, "    mov.s64 {reg}, 0;");
            }
            (RedOp::Max, RegKind::I64) => {
                let _ = writeln!(&mut self.body, "    mov.b64 {reg}, 0x8000000000000000U;");
            }
            (RedOp::Min, RegKind::I64) => {
                let _ = writeln!(&mut self.body, "    mov.s64 {reg}, 9223372036854775807;");
            }
            _ => {}
        }
    }

    fn emit_combine_op(&mut self, dst: &str, a: &str, b: &str, op: RedOp, rk: RegKind) {
        let inst = match op {
            RedOp::Sum => "add",
            RedOp::Max => "max",
            RedOp::Min => "min",
        };
        let _ = writeln!(&mut self.body, "    {inst}.{} {dst}, {a}, {b};", rk.ptx_arith_ty());
    }

    fn emit_warp_bfly_op(&mut self, acc_reg: &str, op: RedOp, rk: RegKind) {
        if rk.is_64() {
            let lo = self.alloc_r();
            let hi = self.alloc_r();
            let slo = self.alloc_r();
            let shi = self.alloc_r();
            let other = self.alloc_reg(rk);
            for off in [16u32, 8, 4, 2, 1] {
                let _ = writeln!(&mut self.body, "    mov.b64 {{{lo}, {hi}}}, {acc_reg};");
                let _ = writeln!(&mut self.body, "    shfl.sync.bfly.b32 {slo}, {lo}, {off}, 31, 0xffffffff;");
                let _ = writeln!(&mut self.body, "    shfl.sync.bfly.b32 {shi}, {hi}, {off}, 31, 0xffffffff;");
                let _ = writeln!(&mut self.body, "    mov.b64 {other}, {{{slo}, {shi}}};");
                self.emit_combine_op(acc_reg, acc_reg, &other, op, rk);
            }
        } else {
            let other = self.alloc_reg(rk);
            for off in [16u32, 8, 4, 2, 1] {
                let _ = writeln!(
                    &mut self.body,
                    "    shfl.sync.bfly.b32 {other}, {acc_reg}, {off}, 31, 0xffffffff;"
                );
                self.emit_combine_op(acc_reg, acc_reg, &other, op, rk);
            }
        }
    }

    /// Phase 2 `AxisInfo`: emits a single 128-bit / 64-bit / 32-bit hardware vector global load
    /// and unpacks `vw` scalar registers (`f32`/`s32`/`u32`).
    fn emit_vec_load_global(
        &mut self,
        addr: &str,
        elem: ElemTy,
        vw: u32,
    ) -> Vec<(RegKind, String)> {
        let mut out = Vec::with_capacity(vw as usize);
        match elem {
            ElemTy::F32 | ElemTy::I32 | ElemTy::U32 => {
                let rk = RegKind::from_elem(elem);
                let ptx_ty = match elem {
                    ElemTy::F32 => "f32",
                    ElemTy::I32 => "s32",
                    ElemTy::U32 => "u32",
                    _ => unreachable!(),
                };
                if vw == 4 {
                    let r0 = self.alloc_reg(rk);
                    let r1 = self.alloc_reg(rk);
                    let r2 = self.alloc_reg(rk);
                    let r3 = self.alloc_reg(rk);
                    let _ = writeln!(
                        &mut self.body,
                        "    ld.global.v4.{ptx_ty} {{{r0}, {r1}, {r2}, {r3}}}, [{addr}];"
                    );
                    out.extend([(rk, r0), (rk, r1), (rk, r2), (rk, r3)]);
                } else {
                    let r0 = self.alloc_reg(rk);
                    let r1 = self.alloc_reg(rk);
                    let _ = writeln!(
                        &mut self.body,
                        "    ld.global.v2.{ptx_ty} {{{r0}, {r1}}}, [{addr}];"
                    );
                    out.extend([(rk, r0), (rk, r1)]);
                }
            }
            ElemTy::BF16 => {
                let words: Vec<String> = match vw {
                    8 => {
                        let w0 = self.alloc_r();
                        let w1 = self.alloc_r();
                        let w2 = self.alloc_r();
                        let w3 = self.alloc_r();
                        let _ = writeln!(
                            &mut self.body,
                            "    ld.global.v4.u32 {{{w0}, {w1}, {w2}, {w3}}}, [{addr}];"
                        );
                        vec![w0, w1, w2, w3]
                    }
                    4 => {
                        let w0 = self.alloc_r();
                        let w1 = self.alloc_r();
                        let _ = writeln!(
                            &mut self.body,
                            "    ld.global.v2.u32 {{{w0}, {w1}}}, [{addr}];"
                        );
                        vec![w0, w1]
                    }
                    _ => {
                        let w0 = self.alloc_r();
                        let _ = writeln!(&mut self.body, "    ld.global.u32 {w0}, [{addr}];");
                        vec![w0]
                    }
                };
                for w in words {
                    let r_lo = self.alloc_r();
                    let r_hi = self.alloc_r();
                    let f_even = self.alloc_f();
                    let f_odd = self.alloc_f();
                    let _ = writeln!(&mut self.body, "    shl.b32 {r_lo}, {w}, 16;");
                    let _ = writeln!(&mut self.body, "    mov.b32 {f_even}, {r_lo};");
                    let _ = writeln!(&mut self.body, "    and.b32 {r_hi}, {w}, 0xFFFF0000U;");
                    let _ = writeln!(&mut self.body, "    mov.b32 {f_odd}, {r_hi};");
                    out.push((RegKind::F32, f_even));
                    out.push((RegKind::F32, f_odd));
                }
            }
            ElemTy::F16 => {
                let words: Vec<String> = match vw {
                    8 => {
                        let w0 = self.alloc_r();
                        let w1 = self.alloc_r();
                        let w2 = self.alloc_r();
                        let w3 = self.alloc_r();
                        let _ = writeln!(
                            &mut self.body,
                            "    ld.global.v4.u32 {{{w0}, {w1}, {w2}, {w3}}}, [{addr}];"
                        );
                        vec![w0, w1, w2, w3]
                    }
                    4 => {
                        let w0 = self.alloc_r();
                        let w1 = self.alloc_r();
                        let _ = writeln!(
                            &mut self.body,
                            "    ld.global.v2.u32 {{{w0}, {w1}}}, [{addr}];"
                        );
                        vec![w0, w1]
                    }
                    _ => {
                        let w0 = self.alloc_r();
                        let _ = writeln!(&mut self.body, "    ld.global.u32 {w0}, [{addr}];");
                        vec![w0]
                    }
                };
                for w in words {
                    let h_lo = self.alloc_rs();
                    let h_hi = self.alloc_rs();
                    let f_even = self.alloc_f();
                    let f_odd = self.alloc_f();
                    let _ = writeln!(&mut self.body, "    mov.b32 {{{h_lo}, {h_hi}}}, {w};");
                    let _ = writeln!(&mut self.body, "    cvt.f32.f16 {f_even}, {h_lo};");
                    let _ = writeln!(&mut self.body, "    cvt.f32.f16 {f_odd}, {h_hi};");
                    out.push((RegKind::F32, f_even));
                    out.push((RegKind::F32, f_odd));
                }
            }
            ElemTy::U8 if vw == 1 => out.push(self.emit_load_elem("global", addr, elem)),
            ElemTy::U8 => {
                let words: Vec<String> = (0..vw.div_ceil(4)).map(|_| self.alloc_r()).collect();
                let _ = match vw {
                    8 => writeln!(&mut self.body, "    ld.global.v2.u32 {{{}, {}}}, [{addr}];", words[0], words[1]),
                    4 => writeln!(&mut self.body, "    ld.global.u32 {}, [{addr}];", words[0]),
                    _ => writeln!(&mut self.body, "    ld.global.u16 {}, [{addr}];", words[0]),
                };
                for k in 0..vw as usize {
                    let d = self.alloc_r();
                    let _ = writeln!(&mut self.body, "    bfe.u32 {d}, {}, {}, 8;", words[k / 4], k % 4 * 8);
                    out.push((RegKind::U32, d));
                }
            }
            _ => unreachable!("AxisInfo only vectorizes F32/BF16/F16/I32/U32/U8"),
        }
        out
    }

    /// Phase 2 `AxisInfo`: packs `vw` scalar registers and emits a single 128-bit / 64-bit / 32-bit
    /// hardware vector global store (`cvt.rn.bf16x2.f32` / `cvt.rn.f16x2.f32` + `st.global.v4`).
    fn emit_vec_store_global(
        &mut self,
        addr: &str,
        elem: ElemTy,
        vals: &[(RegKind, String)],
    ) {
        let vw = vals.len();
        match elem {
            ElemTy::F32 | ElemTy::I32 | ElemTy::U32 => {
                let ptx_ty = match elem {
                    ElemTy::F32 => "f32",
                    ElemTy::I32 => "s32",
                    ElemTy::U32 => "u32",
                    _ => unreachable!(),
                };
                if vw == 4 {
                    let _ = writeln!(
                        &mut self.body,
                        "    st.global.v4.{ptx_ty} [{addr}], {{{}, {}, {}, {}}};",
                        vals[0].1, vals[1].1, vals[2].1, vals[3].1
                    );
                } else {
                    let _ = writeln!(
                        &mut self.body,
                        "    st.global.v2.{ptx_ty} [{addr}], {{{}, {}}};",
                        vals[0].1, vals[1].1
                    );
                }
            }
            ElemTy::BF16 | ElemTy::F16 => {
                let cvt_op = if elem == ElemTy::BF16 {
                    "cvt.rn.bf16x2.f32"
                } else {
                    "cvt.rn.f16x2.f32"
                };
                let mut words = Vec::with_capacity(vw / 2);
                for pair in vals.chunks_exact(2) {
                    let w = self.alloc_r();
                    // PTX 8.0 `cvt.rn.{bf16x2|f16x2}.f32 d, a, b`: `a` -> [31:16] (odd), `b` -> [15:0] (even).
                    let _ = writeln!(
                        &mut self.body,
                        "    {cvt_op} {w}, {}, {};",
                        pair[1].1, pair[0].1
                    );
                    words.push(w);
                }
                match words.len() {
                    4 => {
                        let _ = writeln!(
                            &mut self.body,
                            "    st.global.v4.u32 [{addr}], {{{}, {}, {}, {}}};",
                            words[0], words[1], words[2], words[3]
                        );
                    }
                    2 => {
                        let _ = writeln!(
                            &mut self.body,
                            "    st.global.v2.u32 [{addr}], {{{}, {}}};",
                            words[0], words[1]
                        );
                    }
                    _ => {
                        let _ = writeln!(
                            &mut self.body,
                            "    st.global.u32 [{addr}], {};",
                            words[0]
                        );
                    }
                }
            }
            _ => unreachable!("AxisInfo only vectorizes F32/BF16/F16/I32/U32"),
        }
    }

    /// Precomputes row-origin base pointers for all contiguous read/write buffers in `vp`.
    fn emit_vec_origins(&mut self, vp: &VectorizePlan, row_reg: Option<&str>) -> VecOrigins {
        let mut bufs: HashMap<String, (ElemTy, String)> = HashMap::new();
        for acc in vp.reads.iter().chain(vp.writes.iter()) {
            if bufs.contains_key(&acc.buf) {
                continue;
            }
            if let Some((base, elem, dims)) = self.bufs.get(&acc.buf).cloned() {
                let origin = if acc.is_2d {
                    let r64 = row_reg.expect("2D vector access requires row_reg");
                    let cols_r = dims[1].clone();
                    let row_elems = self.alloc_rd();
                    let _ = writeln!(&mut self.body, "    mul.lo.u64 {row_elems}, {r64}, {cols_r};");
                    self.emit_byte_addr(&base, &row_elems, elem)
                } else {
                    base
                };
                bufs.insert(acc.buf.clone(), (elem, origin));
            }
        }
        let mut planes = HashMap::new();
        for buf in &vp.reads_3d {
            if let Some((base, elem, dims)) = self.bufs.get(buf).cloned() {
                let r64 = row_reg.expect("3D vector access requires row_reg");
                let (row, plane) = (self.alloc_rd(), self.alloc_rd());
                let _ = writeln!(&mut self.body, "    mul.lo.u64 {row}, {r64}, {};", dims[2]);
                let row0 = self.emit_byte_addr(&base, &row, elem);
                let _ = writeln!(&mut self.body, "    mul.lo.u64 {plane}, {}, {};", dims[1], dims[2]);
                let _ = writeln!(&mut self.body, "    mul.lo.u64 {plane}, {plane}, {};", elem.byte_size());
                planes.insert(buf.clone(), (row0, plane));
            }
        }
        VecOrigins { bufs, planes }
    }

    /// Emits the runtime check of the vector path for the iterations `start_idx..end_idx`.
    /// Returns a predicate that is TRUE iff ANY buffer violates its hardware vector alignment, or a
    /// conditional read would leave its buffer.
    fn emit_vec_align_pred(&mut self, vp: &VectorizePlan, origins: &VecOrigins, start_idx: &str, end_idx: &str) -> String {
        let mis = self.alloc_rd();
        let _ = writeln!(&mut self.body, "    mov.u64 {mis}, 0;");
        let check = |cg: &mut Self, value: &str, bytes: u64| {
            let t = cg.alloc_rd();
            let _ = writeln!(&mut cg.body, "    and.b64 {t}, {value}, {};", bytes - 1);
            let _ = writeln!(&mut cg.body, "    or.b64 {mis}, {mis}, {t};");
        };
        let mut seen: HashSet<&str> = HashSet::new();
        for acc in vp.reads.iter().chain(&vp.writes) {
            if let Some((elem, origin)) = origins.bufs.get(&acc.buf).cloned().filter(|_| seen.insert(&acc.buf)) {
                let idx = self.emit_packed_index(start_idx, acc.div);
                let addr = self.emit_byte_addr(&origin, &idx, elem);
                check(self, &addr, (vp.width / acc.div) as u64 * elem.byte_size() as u64);
            }
        }
        for buf in &vp.reads_3d {
            if let Some((row0, plane)) = origins.planes.get(buf).cloned() {
                let addr = self.emit_byte_addr(&row0, start_idx, ElemTy::F32);
                check(self, &addr, vp.width as u64 * 4);
                check(self, &plane, vp.width as u64 * 4);
            }
        }
        let p_mis = self.alloc_p();
        let _ = writeln!(&mut self.body, "    setp.ne.u64 {p_mis}, {mis}, 0;");
        for acc in vp.reads.iter().filter(|a| a.check_len || a.limit.is_some()) {
            let Some((_, _, dims)) = self.bufs.get(&acc.buf).cloned() else { continue };
            let last = self.alloc_rd();
            let _ = writeln!(&mut self.body, "    sub.s64 {last}, {end_idx}, 1;");
            let idx = self.emit_packed_index(&last, acc.div);
            if acc.check_len {
                let p = self.alloc_p();
                let _ = writeln!(&mut self.body, "    setp.ge.s64 {p}, {idx}, {};", dims[acc.is_2d as usize]);
                let _ = writeln!(&mut self.body, "    or.pred {p_mis}, {p_mis}, {p};");
            }
            if let Some(limit) = &acc.limit {
                let (k, r) = self.emit_expr(limit, Some(RegKind::I64));
                let (r, p) = (self.coerce(&r, k, RegKind::I64), self.alloc_p());
                let _ = writeln!(&mut self.body, "    setp.gt.s64 {p}, {idx}, {r};");
                let _ = writeln!(&mut self.body, "    or.pred {p_mis}, {p_mis}, {p};");
            }
        }
        p_mis
    }

    /// `idx // div` for a power of two `div`.
    fn emit_packed_index(&mut self, idx: &str, div: u32) -> String {
        if div == 1 {
            return idx.to_string();
        }
        let d = self.alloc_rd();
        let _ = writeln!(&mut self.body, "    shr.s64 {d}, {idx}, {};", div.trailing_zeros());
        d
    }

    /// Emits ONE 128-bit vectorized step of `vp.width` lanes at `base_idx`:
    /// 1) Batch `ld.global.v4` / `v2` loads + unpack for all contiguous read buffers.
    /// 2) Unrolled `vw` scalar lane evaluations reusing `emit_stmt`.
    /// 3) Pack (`cvt.rn.bf16x2.f32` / `f16x2`) + batch `st.global.v4` / `v2` stores.
    ///
    /// `accs` are the scalars shared by all lanes (the loop's reduction accumulators).
    #[allow(clippy::too_many_arguments)]
    fn emit_vec_step(
        &mut self,
        vp: &VectorizePlan,
        axis_var: &str,
        row_var: Option<&str>,
        base_idx: &str,
        origins: &VecOrigins,
        body: &[Stmt],
        accs: &[RedAcc],
    ) {
        let vw = vp.width;
        let mut reads_map: HashMap<String, (String, Vec<(RegKind, String)>)> = HashMap::new();
        for acc in &vp.reads {
            if let Some((elem, origin)) = origins.bufs.get(&acc.buf).cloned() {
                let idx = self.emit_packed_index(base_idx, acc.div);
                let addr = self.emit_byte_addr(&origin, &idx, elem);
                let regs = self.emit_vec_load_global(&addr, elem, vw / acc.div);
                let lanes = (0..vw).map(|k| regs[(k / acc.div) as usize].clone()).collect();
                reads_map.insert(acc.buf.clone(), (acc.index.clone(), lanes));
            }
        }
        let mut writes_map: HashMap<String, (bool, ElemTy, Vec<Option<(RegKind, String)>>)> =
            HashMap::new();
        for acc in &vp.writes {
            writes_map.insert(acc.buf.clone(), (acc.is_2d, acc.elem, vec![None; vw as usize]));
        }

        self.vec_lane = Some(VecLaneState {
            axis_var: axis_var.to_string(),
            row_var: row_var.map(str::to_string),
            lane: 0,
            width: vw,
            aligned_start: vp.aligned_start,
            base_idx: base_idx.to_string(),
            reads: reads_map,
            planes: origins.planes.clone(),
            loaded_3d: HashMap::new(),
            writes: writes_map,
        });

        let prev_iv = self.vars.get(axis_var).cloned();
        let mut ivs = vec![base_idx.to_string()];
        if vp.stmt_major {
            for k in 1..vw {
                ivs.push(self.emit_lane_index(base_idx, k));
            }
            let mut locals: HashSet<&str> = HashSet::new();
            collect_let_names(body, &mut locals);
            locals.retain(|n| accs.iter().all(|a| a.name != *n));
            let mut lanes = vec![HashMap::new(); vw as usize];
            self.emit_stmt_major(body, axis_var, &ivs, &locals, &mut lanes, &vp.uniform_stmts);
            locals.iter().for_each(|n| {
                self.vars.remove(*n);
            });
        } else {
            for k in 0..vw {
                if let Some(ref mut vl) = self.vec_lane {
                    vl.lane = k as usize;
                }
                let iv = if k == 0 { base_idx.to_string() } else { self.emit_lane_index(base_idx, k) };
                self.vars.insert(axis_var.to_string(), (RegKind::I64, iv));
                for (i, s) in body.iter().enumerate() {
                    if k == 0 || !vp.uniform_stmts.contains(&i) {
                        self.emit_stmt(s, false);
                    }
                }
            }
        }
        if let Some(p) = prev_iv {
            self.vars.insert(axis_var.to_string(), p);
        }

        let finished = self.vec_lane.take().unwrap();
        for acc in &vp.writes {
            if let Some((_, elem, slots)) = finished.writes.get(&acc.buf) {
                let vals: Vec<(RegKind, String)> = slots
                    .iter()
                    .map(|s| s.clone().expect("vector write lane must be populated"))
                    .collect();
                if let Some((_, origin)) = origins.bufs.get(&acc.buf).cloned() {
                    let addr = self.emit_byte_addr(&origin, base_idx, *elem);
                    self.emit_vec_store_global(&addr, *elem, &vals);
                }
            }
        }
    }

    fn emit_lane_index(&mut self, base_idx: &str, k: u32) -> String {
        let iv = self.alloc_rd();
        let _ = writeln!(&mut self.body, "    add.s64 {iv}, {base_idx}, {k};");
        iv
    }

    /// Emits each statement for all lanes before the next one, so lanes share inner loops and the vector
    /// loads inside them. `lanes[k]` holds lane `k`'s registers for the body's own scalars (`locals`).
    fn emit_stmt_major(
        &mut self,
        body: &[Stmt],
        axis_var: &str,
        ivs: &[String],
        locals: &HashSet<&str>,
        lanes: &mut [HashMap<String, (RegKind, String)>],
        uniform: &[usize],
    ) {
        for (i, s) in body.iter().enumerate() {
            if let Stmt::ForRange { var, start, end, step, body: inner, .. } = s {
                let (sk, sr) = self.emit_expr(start, Some(RegKind::I64));
                let (ek, er) = self.emit_expr(end, Some(RegKind::I64));
                let (s64, e64) = (self.coerce(&sr, sk, RegKind::I64), self.coerce(&er, ek, RegKind::I64));
                let (iv, p) = (self.alloc_rd(), self.alloc_p());
                let (head, done) = (self.alloc_lbl("LANES_FOR"), self.alloc_lbl("LANES_END"));
                self.emit_mov(&iv, &s64, RegKind::I64);
                let _ = writeln!(&mut self.body, "{head}:\n    setp.ge.s64 {p}, {iv}, {e64};\n    @{p} bra {done};");
                let prev = self.vars.insert(var.clone(), (RegKind::I64, iv.clone()));
                self.emit_stmt_major(inner, axis_var, ivs, locals, lanes, &[]);
                match prev {
                    Some(prev) => self.vars.insert(var.clone(), prev),
                    None => self.vars.remove(var),
                };
                let _ = writeln!(&mut self.body, "    add.s64 {iv}, {iv}, {};\n    bra {head};\n{done}:", step.unwrap_or(1).max(1));
                continue;
            }
            if let Some(ref mut vl) = self.vec_lane {
                vl.loaded_3d.clear();
            }
            let n_emit = if uniform.contains(&i) { 1 } else { ivs.len() };
            for k in 0..n_emit {
                if let Some(ref mut vl) = self.vec_lane {
                    vl.lane = k;
                }
                self.vars.insert(axis_var.to_string(), (RegKind::I64, ivs[k].clone()));
                for name in locals {
                    match lanes[k].get(*name) {
                        Some(reg) => self.vars.insert(name.to_string(), reg.clone()),
                        None => self.vars.remove(*name),
                    };
                }
                self.emit_stmt(s, false);
                for name in locals {
                    if let Some(reg) = self.vars.get(*name) {
                        lanes[k].insert(name.to_string(), reg.clone());
                    }
                }
            }
            if n_emit == 1 {
                let first = lanes[0].clone();
                let mut set = HashSet::new();
                collect_let_names(std::slice::from_ref(s), &mut set);
                for lane in &mut lanes[1..] {
                    for name in &set {
                        if let Some(reg) = first.get(*name) {
                            lane.insert(name.to_string(), reg.clone());
                        }
                    }
                }
            }
        }
    }
}

fn collect_let_names<'a>(body: &'a [Stmt], out: &mut HashSet<&'a str>) {
    for s in body {
        match s {
            Stmt::Let { name, .. } => {
                out.insert(name);
            }
            Stmt::If { then_body, else_body, .. } => {
                collect_let_names(then_body, out);
                collect_let_names(else_body, out);
            }
            Stmt::ForRange { body, .. } => collect_let_names(body, out),
            _ => {}
        }
    }
}

fn ptx_scalar_param_decl(name: &str, ty: Ty) -> String {
    let ptx_ty = match ty {
        Ty::F64 => ".f64",
        Ty::F32 => ".f32",
        Ty::I64 => ".s64",
        Ty::U64 => ".u64",
        Ty::I32 => ".s32",
        Ty::U32 => ".u32",
        Ty::F16 => ".b16",
        Ty::BF16 | Ty::I16 | Ty::U16 => ".u16",
        Ty::I8 | Ty::U8 | Ty::Bool => ".u8",
        _ => ".s64",
    };
    format!(".param {ptx_ty} p_sc_{name}")
}

pub fn emit_ptx_general_kernel(
    out: &mut String,
    func: &Function,
    plan: &GeneralCudaPlan,
    vt: &HashMap<String, Ty>,
    compute_regs_fn: fn(&str) -> String,
) {
    let fname = &func.name;
    let is_coop = plan.coop_loops.is_some();

    let mut ptx_params = Vec::new();
    for p in &func.params {
        let pn = c_ident(&p.name);
        match p.ty {
            Ty::Slice(_) | Ty::MutSlice(_) => {
                ptx_params.push(format!(".param .u64 p_buf_{pn}"));
                ptx_params.push(format!(".param .u64 p_len_{pn}"));
            }
            Ty::Slice2D(_) | Ty::MutSlice2D(_) => {
                ptx_params.push(format!(".param .u64 p_buf_{pn}"));
                ptx_params.push(format!(".param .u64 p_rows_{pn}"));
                ptx_params.push(format!(".param .u64 p_cols_{pn}"));
            }
            Ty::Slice3D(_) | Ty::MutSlice3D(_) => {
                ptx_params.push(format!(".param .u64 p_buf_{pn}"));
                ptx_params.push(format!(".param .u64 p_d0_{pn}"));
                ptx_params.push(format!(".param .u64 p_d1_{pn}"));
                ptx_params.push(format!(".param .u64 p_d2_{pn}"));
            }
            _ => {
                ptx_params.push(ptx_scalar_param_decl(&pn, p.ty));
            }
        }
    }
    ptx_params.push(".param .s64 p_grid_start".into());
    ptx_params.push(".param .s64 p_grid_end".into());
    ptx_params.push(".param .s64 p_grid_step".into());

    let mut cg = PtxGen::new(vt);

    // 1. Compute outer loop index (`plan.loop_var`)
    let g_start = cg.alloc_rd();
    let g_end = cg.alloc_rd();
    let g_step = cg.alloc_rd();
    let _ = writeln!(&mut cg.body, "    ld.param.s64 {g_start}, [p_grid_start];");
    let _ = writeln!(&mut cg.body, "    ld.param.s64 {g_end}, [p_grid_end];");
    let _ = writeln!(&mut cg.body, "    ld.param.s64 {g_step}, [p_grid_step];");

    let loop_var_reg = cg.alloc_rd();
    let p_done = cg.alloc_p();
    if is_coop {
        // Cooperative CTA-per-Row: `ctaid.x` selects row, 256 threads cooperate on inner loops
        let cta = cg.alloc_r();
        let tid = cg.alloc_r();
        let cta64 = cg.alloc_rd();
        let _ = writeln!(&mut cg.body, "    mov.u32 {cta}, %ctaid.x;");
        let _ = writeln!(&mut cg.body, "    mov.u32 {tid}, %tid.x;");
        let _ = writeln!(&mut cg.body, "    cvt.u64.u32 {cta64}, {cta};");
        let _ = writeln!(&mut cg.body, "    add.s64 {loop_var_reg}, {g_start}, {cta64};");
        let _ = writeln!(&mut cg.body, "    setp.ge.s64 {p_done}, {loop_var_reg}, {g_end};");
        let _ = writeln!(&mut cg.body, "    @{p_done} bra L_GEN_DONE;");
        cg.coop_tid_reg = Some(tid);
    } else if let Some(ref vp1d) = plan.vec_1d {
        // Phase 2 `AxisInfo`: 128-bit vectorized thread-per-`vw`-elements (`base = g_start + gid * vw`)
        let vw = vp1d.width as i64;
        let _ = writeln!(
            &mut cg.body,
            "    // Phase2 AxisInfo: vec1d width={} bufs=[{}] static_aligned={}",
            vp1d.width,
            vp1d.contiguous_bufs.join(","),
            vp1d.statically_aligned
        );
        let cta = cg.alloc_r();
        let ntid = cg.alloc_r();
        let tid = cg.alloc_r();
        let gid32 = cg.alloc_r();
        let gid64 = cg.alloc_rd();
        let _ = writeln!(&mut cg.body, "    mov.u32 {cta}, %ctaid.x;");
        let _ = writeln!(&mut cg.body, "    mov.u32 {ntid}, %ntid.x;");
        let _ = writeln!(&mut cg.body, "    mov.u32 {tid}, %tid.x;");
        let _ = writeln!(&mut cg.body, "    mad.lo.u32 {gid32}, {cta}, {ntid}, {tid};");
        let _ = writeln!(&mut cg.body, "    cvt.u64.u32 {gid64}, {gid32};");
        let _ = writeln!(&mut cg.body, "    mad.lo.s64 {loop_var_reg}, {gid64}, {vw}, {g_start};");
        let _ = writeln!(&mut cg.body, "    setp.ge.s64 {p_done}, {loop_var_reg}, {g_end};");
        let _ = writeln!(&mut cg.body, "    @{p_done} bra L_GEN_DONE;");
    } else {
        // Thread-per-iteration
        let cta = cg.alloc_r();
        let ntid = cg.alloc_r();
        let tid = cg.alloc_r();
        let gid32 = cg.alloc_r();
        let gid64 = cg.alloc_rd();
        let _ = writeln!(&mut cg.body, "    mov.u32 {cta}, %ctaid.x;");
        let _ = writeln!(&mut cg.body, "    mov.u32 {ntid}, %ntid.x;");
        let _ = writeln!(&mut cg.body, "    mov.u32 {tid}, %tid.x;");
        let _ = writeln!(&mut cg.body, "    mad.lo.u32 {gid32}, {cta}, {ntid}, {tid};");
        let _ = writeln!(&mut cg.body, "    cvt.u64.u32 {gid64}, {gid32};");
        let _ = writeln!(&mut cg.body, "    mad.lo.s64 {loop_var_reg}, {gid64}, {g_step}, {g_start};");
        let _ = writeln!(&mut cg.body, "    setp.ge.s64 {p_done}, {loop_var_reg}, {g_end};");
        let _ = writeln!(&mut cg.body, "    @{p_done} bra L_GEN_DONE;");
    }
    cg.vars.insert(plan.loop_var.clone(), (RegKind::I64, loop_var_reg.clone()));

    // 2. Load buffer pointers, dimensions, and scalar params
    for p in &func.params {
        let pn = c_ident(&p.name);
        match p.ty {
            Ty::Slice(e) | Ty::MutSlice(e) => {
                let ptr = cg.alloc_rd();
                let len = cg.alloc_rd();
                let _ = writeln!(&mut cg.body, "    ld.param.u64 {ptr}, [p_buf_{pn}];");
                let _ = writeln!(&mut cg.body, "    ld.param.u64 {len}, [p_len_{pn}];");
                cg.bufs.insert(p.name.clone(), (ptr, e, vec![len]));
            }
            Ty::Slice2D(e) | Ty::MutSlice2D(e) => {
                let ptr = cg.alloc_rd();
                let r = cg.alloc_rd();
                let c = cg.alloc_rd();
                let _ = writeln!(&mut cg.body, "    ld.param.u64 {ptr}, [p_buf_{pn}];");
                let _ = writeln!(&mut cg.body, "    ld.param.u64 {r}, [p_rows_{pn}];");
                let _ = writeln!(&mut cg.body, "    ld.param.u64 {c}, [p_cols_{pn}];");
                cg.bufs.insert(p.name.clone(), (ptr, e, vec![r, c]));
            }
            Ty::Slice3D(e) | Ty::MutSlice3D(e) => {
                let ptr = cg.alloc_rd();
                let d0 = cg.alloc_rd();
                let d1 = cg.alloc_rd();
                let d2 = cg.alloc_rd();
                let _ = writeln!(&mut cg.body, "    ld.param.u64 {ptr}, [p_buf_{pn}];");
                let _ = writeln!(&mut cg.body, "    ld.param.u64 {d0}, [p_d0_{pn}];");
                let _ = writeln!(&mut cg.body, "    ld.param.u64 {d1}, [p_d1_{pn}];");
                let _ = writeln!(&mut cg.body, "    ld.param.u64 {d2}, [p_d2_{pn}];");
                cg.bufs.insert(p.name.clone(), (ptr, e, vec![d0, d1, d2]));
            }
            Ty::F64 => {
                let r = cg.alloc_fd();
                let _ = writeln!(&mut cg.body, "    ld.param.f64 {r}, [p_sc_{pn}];");
                cg.vars.insert(p.name.clone(), (RegKind::F64, r));
            }
            Ty::F32 => {
                let r = cg.alloc_f();
                let _ = writeln!(&mut cg.body, "    ld.param.f32 {r}, [p_sc_{pn}];");
                cg.vars.insert(p.name.clone(), (RegKind::F32, r));
            }
            Ty::F16 => {
                let h = cg.alloc_rs();
                let f = cg.alloc_f();
                let _ = writeln!(&mut cg.body, "    ld.param.b16 {h}, [p_sc_{pn}];");
                let _ = writeln!(&mut cg.body, "    cvt.f32.f16 {f}, {h};");
                cg.vars.insert(p.name.clone(), (RegKind::F32, f));
            }
            Ty::BF16 => {
                let t = cg.alloc_r();
                let f = cg.alloc_f();
                let _ = writeln!(&mut cg.body, "    ld.param.u16 {t}, [p_sc_{pn}];");
                let _ = writeln!(&mut cg.body, "    shl.b32 {t}, {t}, 16;");
                let _ = writeln!(&mut cg.body, "    mov.b32 {f}, {t};");
                cg.vars.insert(p.name.clone(), (RegKind::F32, f));
            }
            Ty::I64 => {
                let r = cg.alloc_rd();
                let _ = writeln!(&mut cg.body, "    ld.param.s64 {r}, [p_sc_{pn}];");
                cg.vars.insert(p.name.clone(), (RegKind::I64, r));
            }
            Ty::U64 => {
                let r = cg.alloc_rd();
                let _ = writeln!(&mut cg.body, "    ld.param.u64 {r}, [p_sc_{pn}];");
                cg.vars.insert(p.name.clone(), (RegKind::U64, r));
            }
            Ty::I32 => {
                let r = cg.alloc_r();
                let _ = writeln!(&mut cg.body, "    ld.param.s32 {r}, [p_sc_{pn}];");
                cg.vars.insert(p.name.clone(), (RegKind::I32, r));
            }
            Ty::U32 => {
                let r = cg.alloc_r();
                let _ = writeln!(&mut cg.body, "    ld.param.u32 {r}, [p_sc_{pn}];");
                cg.vars.insert(p.name.clone(), (RegKind::U32, r));
            }
            Ty::I16 => {
                let r = cg.alloc_r();
                let _ = writeln!(&mut cg.body, "    ld.param.u16 {r}, [p_sc_{pn}];");
                let _ = writeln!(&mut cg.body, "    shl.b32 {r}, {r}, 16;\n    shr.s32 {r}, {r}, 16;");
                cg.vars.insert(p.name.clone(), (RegKind::I32, r));
            }
            Ty::U16 => {
                let r = cg.alloc_r();
                let _ = writeln!(&mut cg.body, "    ld.param.u16 {r}, [p_sc_{pn}];");
                cg.vars.insert(p.name.clone(), (RegKind::U32, r));
            }
            Ty::I8 => {
                let r = cg.alloc_r();
                let _ = writeln!(&mut cg.body, "    ld.param.u8 {r}, [p_sc_{pn}];");
                let _ = writeln!(&mut cg.body, "    shl.b32 {r}, {r}, 24;\n    shr.s32 {r}, {r}, 24;");
                cg.vars.insert(p.name.clone(), (RegKind::I32, r));
            }
            Ty::U8 | Ty::Bool => {
                let r = cg.alloc_r();
                let _ = writeln!(&mut cg.body, "    ld.param.u8 {r}, [p_sc_{pn}];");
                cg.vars.insert(p.name.clone(), (RegKind::U32, r));
            }
            Ty::Void => {}
        }
    }

    // 3. Emit pre-loop pure scalar `Let`s
    for s in &func.body[..plan.loop_idx] {
        if let Stmt::Let { .. } = s {
            cg.emit_stmt(s, false);
        }
    }

    // 4. Emit the parallel loop body
    if let Stmt::ForRange { body, .. } = &func.body[plan.loop_idx] {
        if let Some(ref coop_map) = plan.coop_loops {
            // Audit cooperative `coop_smem` barrier placement via Phase 2 `Membar` cut solver
            let mut mb_ops: Vec<SmemAccessOp> = Vec::new();
            let mut op_id = 0usize;
            for cplan in coop_map.values() {
                if let CoopInnerPlan::Reduce { accs, .. } = cplan {
                    for _ in accs {
                        mb_ops.push(SmemAccessOp {
                            op_idx: op_id,
                            reads: vec![],
                            writes: vec![0],
                            loop_back_to: None,
                        });
                        op_id += 1;
                        mb_ops.push(SmemAccessOp {
                            op_idx: op_id,
                            reads: vec![0],
                            writes: vec![0],
                            loop_back_to: None,
                        });
                        op_id += 1;
                        mb_ops.push(SmemAccessOp {
                            op_idx: op_id,
                            reads: vec![0],
                            writes: vec![],
                            loop_back_to: None,
                        });
                        op_id += 1;
                    }
                }
            }
            if !mb_ops.is_empty() {
                let mb_plan = solve_minimal_membars(&mb_ops);
                let race_free = verify_membars_race_free(&mb_ops, &mb_plan).is_ok();
                let _ = writeln!(
                    &mut cg.body,
                    "    // Phase2 Membar: smem_ops={} min_barriers={} race_free={}",
                    mb_ops.len(),
                    mb_plan.barriers_before.len(),
                    race_free
                );
            }

            let tid_r = cg.coop_tid_reg.clone().unwrap();
            let tid64 = cg.alloc_rd();
            let _ = writeln!(&mut cg.body, "    cvt.u64.u32 {tid64}, {tid_r};");
            for (idx, s) in body.iter().enumerate() {
                if let Some(cplan) = coop_map.get(&idx) {
                    if let Stmt::ForRange { var, start, end, body: ibody, .. } = s {
                        let (srk, sreg) = cg.emit_expr(start, Some(RegKind::I64));
                        let (erk, ereg) = cg.emit_expr(end, Some(RegKind::I64));
                        let s64 = cg.coerce(&sreg, srk, RegKind::I64);
                        let e64 = cg.coerce(&ereg, erk, RegKind::I64);

                        match cplan {
                            CoopInnerPlan::Reduce { accs, vec_plan } => {
                                // Save pre-loop accumulator values and initialize per-thread identities
                                let mut saved = Vec::with_capacity(accs.len());
                                for acc in accs {
                                    let (_, cur_reg) = cg.vars.get(&acc.name).cloned().unwrap();
                                    let sav = cg.alloc_reg(acc.reg_kind);
                                    cg.emit_mov(&sav, &cur_reg, acc.reg_kind);
                                    cg.emit_identity_init(&cur_reg, acc.op, acc.reg_kind);
                                    saved.push((cur_reg, sav, acc.op, acc.reg_kind));
                                }

                                if let Some(vp) = vec_plan {
                                    let vw = vp.width as u64;
                                    let vw_shift = vp.width.trailing_zeros();
                                    let stride = 256u64 * vw;
                                    let _ = writeln!(
                                        &mut cg.body,
                                        "    // Phase2 AxisInfo: coop_reduce width={} bufs=[{}] static_aligned={}",
                                        vp.width,
                                        vp.contiguous_bufs.join(","),
                                        vp.statically_aligned
                                    );
                                    let vars_snap = cg.vars.clone();
                                    let origins = cg.emit_vec_origins(vp, Some(&loop_var_reg));
                                    let p_mis = cg.emit_vec_align_pred(vp, &origins, &s64, &e64);
                                    let lbl_scalar = cg.alloc_lbl("CR_SCALAR");
                                    let lbl_tail = cg.alloc_lbl("CR_TAIL");

                                    // Compute `vec_end = s64 + (max(0, e64 - s64) & !(vw - 1))`
                                    let len_r = cg.alloc_rd();
                                    let len_v = cg.alloc_rd();
                                    let vec_end = cg.alloc_rd();
                                    let mask_not = !(vw - 1);
                                    let _ = writeln!(&mut cg.body, "    sub.s64 {len_r}, {e64}, {s64};");
                                    let _ = writeln!(&mut cg.body, "    max.s64 {len_r}, {len_r}, 0;");
                                    let _ = writeln!(&mut cg.body, "    and.b64 {len_v}, {len_r}, 0x{mask_not:016X}U;");
                                    let _ = writeln!(&mut cg.body, "    add.s64 {vec_end}, {s64}, {len_v};");
                                    let iv = cg.alloc_rd();
                                    let t_off = cg.alloc_rd();
                                    let _ = writeln!(&mut cg.body, "    shl.b64 {t_off}, {tid64}, {vw_shift};");
                                    let _ = writeln!(&mut cg.body, "    add.s64 {iv}, {s64}, {t_off};");
                                    let _ = writeln!(&mut cg.body, "    @{p_mis} bra {lbl_scalar};");

                                    // 128-bit Vectorized Coalesced Loop
                                    let lbl_vh = cg.alloc_lbl("CR_VFOR");
                                    let pv = cg.alloc_p();
                                    let _ = writeln!(&mut cg.body, "{lbl_vh}:");
                                    let _ = writeln!(&mut cg.body, "    setp.ge.s64 {pv}, {iv}, {vec_end};");
                                    let _ = writeln!(&mut cg.body, "    @{pv} bra {lbl_tail};");
                                    cg.emit_vec_step(vp, var, Some(&plan.loop_var), &iv, &origins, ibody, accs);
                                    let _ = writeln!(&mut cg.body, "    add.s64 {iv}, {iv}, {stride};");
                                    let _ = writeln!(&mut cg.body, "    bra {lbl_vh};");

                                    // Unaligned Scalar Fallback. Each thread takes the same elements in the same
                                    // order as above, so a float sum does not depend on the row's alignment.
                                    cg.vars = vars_snap.clone();
                                    let lbl_sh = lbl_scalar;
                                    let ps = cg.alloc_p();
                                    let _ = writeln!(&mut cg.body, "{lbl_sh}:");
                                    let _ = writeln!(&mut cg.body, "    setp.ge.s64 {ps}, {iv}, {vec_end};");
                                    let _ = writeln!(&mut cg.body, "    @{ps} bra {lbl_tail};");
                                    for k in 0..vp.width {
                                        let ivk = if k == 0 { iv.clone() } else { cg.emit_lane_index(&iv, k) };
                                        cg.vars.insert(var.clone(), (RegKind::I64, ivk));
                                        for is in ibody {
                                            cg.emit_stmt(is, false);
                                        }
                                    }
                                    let _ = writeln!(&mut cg.body, "    add.s64 {iv}, {iv}, {stride};");
                                    let _ = writeln!(&mut cg.body, "    bra {lbl_sh};");

                                    // Tail Loop (`vec_end .. e64`)
                                    cg.vars = vars_snap.clone();
                                    let _ = writeln!(&mut cg.body, "{lbl_tail}:");
                                    let iv_t = cg.alloc_rd();
                                    let _ = writeln!(&mut cg.body, "    add.s64 {iv_t}, {vec_end}, {tid64};");
                                    cg.vars.insert(var.clone(), (RegKind::I64, iv_t.clone()));
                                    let lbl_th = cg.alloc_lbl("CR_TFOR");
                                    let lbl_te = cg.alloc_lbl("CR_TEND");
                                    let pt = cg.alloc_p();
                                    let _ = writeln!(&mut cg.body, "{lbl_th}:");
                                    let _ = writeln!(&mut cg.body, "    setp.ge.s64 {pt}, {iv_t}, {e64};");
                                    let _ = writeln!(&mut cg.body, "    @{pt} bra {lbl_te};");
                                    for is in ibody {
                                        cg.emit_stmt(is, false);
                                    }
                                    let _ = writeln!(&mut cg.body, "    add.s64 {iv_t}, {iv_t}, 256;");
                                    let _ = writeln!(&mut cg.body, "    bra {lbl_th};");
                                    let _ = writeln!(&mut cg.body, "{lbl_te}:");
                                    cg.vars = vars_snap;
                                } else {
                                    // Coalesced 256-thread strided inner loop
                                    let iv = cg.alloc_rd();
                                    let _ = writeln!(&mut cg.body, "    add.s64 {iv}, {s64}, {tid64};");
                                    let prev = cg.vars.insert(var.clone(), (RegKind::I64, iv.clone()));
                                    let lbl_hd = cg.alloc_lbl("CR_FOR");
                                    let lbl_br = cg.alloc_lbl("CR_END");
                                    let p = cg.alloc_p();
                                    let _ = writeln!(&mut cg.body, "{lbl_hd}:");
                                    let _ = writeln!(&mut cg.body, "    setp.ge.s64 {p}, {iv}, {e64};");
                                    let _ = writeln!(&mut cg.body, "    @{p} bra {lbl_br};");
                                    for is in ibody {
                                        cg.emit_stmt(is, false);
                                    }
                                    let _ = writeln!(&mut cg.body, "    add.s64 {iv}, {iv}, 256;");
                                    let _ = writeln!(&mut cg.body, "    bra {lbl_hd};");
                                    let _ = writeln!(&mut cg.body, "{lbl_br}:");
                                    if let Some(p_entry) = prev {
                                        cg.vars.insert(var.clone(), p_entry);
                                    }
                                }

                                // Block-wide reduction + broadcast + combine with saved pre-loop init
                                for (cur_reg, sav, op, rk) in saved {
                                    cg.emit_coop_block_reduce(&cur_reg, op, rk);
                                    cg.emit_combine_op(&cur_reg, &sav, &cur_reg, op, rk);
                                }
                            }
                            CoopInnerPlan::Elementwise { vec_plan } => {
                                if let Some(vp) = vec_plan {
                                    let vw = vp.width as u64;
                                    let vw_shift = vp.width.trailing_zeros();
                                    let stride = 256u64 * vw;
                                    let _ = writeln!(
                                        &mut cg.body,
                                        "    // Phase2 AxisInfo: coop_elemwise width={} bufs=[{}] static_aligned={}",
                                        vp.width,
                                        vp.contiguous_bufs.join(","),
                                        vp.statically_aligned
                                    );
                                    let vars_snap = cg.vars.clone();
                                    let origins = cg.emit_vec_origins(vp, Some(&loop_var_reg));
                                    let p_mis = cg.emit_vec_align_pred(vp, &origins, &s64, &e64);
                                    let lbl_scalar = cg.alloc_lbl("CE_SCALAR");
                                    let lbl_done = cg.alloc_lbl("CE_DONE");
                                    let _ = writeln!(&mut cg.body, "    @{p_mis} bra {lbl_scalar};");

                                    let len_r = cg.alloc_rd();
                                    let len_v = cg.alloc_rd();
                                    let vec_end = cg.alloc_rd();
                                    let mask_not = !(vw - 1);
                                    let _ = writeln!(&mut cg.body, "    sub.s64 {len_r}, {e64}, {s64};");
                                    let _ = writeln!(&mut cg.body, "    max.s64 {len_r}, {len_r}, 0;");
                                    let _ = writeln!(&mut cg.body, "    and.b64 {len_v}, {len_r}, 0x{mask_not:016X}U;");
                                    let _ = writeln!(&mut cg.body, "    add.s64 {vec_end}, {s64}, {len_v};");

                                    let iv = cg.alloc_rd();
                                    let t_off = cg.alloc_rd();
                                    let _ = writeln!(&mut cg.body, "    shl.b64 {t_off}, {tid64}, {vw_shift};");
                                    let _ = writeln!(&mut cg.body, "    add.s64 {iv}, {s64}, {t_off};");
                                    let lbl_vh = cg.alloc_lbl("CE_VFOR");
                                    let lbl_ve = cg.alloc_lbl("CE_VEND");
                                    let pv = cg.alloc_p();
                                    let _ = writeln!(&mut cg.body, "{lbl_vh}:");
                                    let _ = writeln!(&mut cg.body, "    setp.ge.s64 {pv}, {iv}, {vec_end};");
                                    let _ = writeln!(&mut cg.body, "    @{pv} bra {lbl_ve};");
                                    cg.emit_vec_step(vp, var, Some(&plan.loop_var), &iv, &origins, ibody, &[]);
                                    let _ = writeln!(&mut cg.body, "    add.s64 {iv}, {iv}, {stride};");
                                    let _ = writeln!(&mut cg.body, "    bra {lbl_vh};");
                                    let _ = writeln!(&mut cg.body, "{lbl_ve}:");

                                    // Tail Loop (`vec_end .. e64`)
                                    cg.vars = vars_snap.clone();
                                    let iv_t = cg.alloc_rd();
                                    let _ = writeln!(&mut cg.body, "    add.s64 {iv_t}, {vec_end}, {tid64};");
                                    cg.vars.insert(var.clone(), (RegKind::I64, iv_t.clone()));
                                    let lbl_th = cg.alloc_lbl("CE_TFOR");
                                    let lbl_te = cg.alloc_lbl("CE_TEND");
                                    let pt = cg.alloc_p();
                                    let _ = writeln!(&mut cg.body, "{lbl_th}:");
                                    let _ = writeln!(&mut cg.body, "    setp.ge.s64 {pt}, {iv_t}, {e64};");
                                    let _ = writeln!(&mut cg.body, "    @{pt} bra {lbl_te};");
                                    for is in ibody {
                                        cg.emit_stmt(is, false);
                                    }
                                    let _ = writeln!(&mut cg.body, "    add.s64 {iv_t}, {iv_t}, 256;");
                                    let _ = writeln!(&mut cg.body, "    bra {lbl_th};");
                                    let _ = writeln!(&mut cg.body, "{lbl_te}:\n    bra {lbl_done};");

                                    // Unaligned Scalar Fallback
                                    cg.vars = vars_snap.clone();
                                    let _ = writeln!(&mut cg.body, "{lbl_scalar}:");
                                    let iv_s = cg.alloc_rd();
                                    let _ = writeln!(&mut cg.body, "    add.s64 {iv_s}, {s64}, {tid64};");
                                    cg.vars.insert(var.clone(), (RegKind::I64, iv_s.clone()));
                                    let lbl_sh = cg.alloc_lbl("CE_SFOR");
                                    let lbl_se = cg.alloc_lbl("CE_SEND");
                                    let ps = cg.alloc_p();
                                    let _ = writeln!(&mut cg.body, "{lbl_sh}:");
                                    let _ = writeln!(&mut cg.body, "    setp.ge.s64 {ps}, {iv_s}, {e64};");
                                    let _ = writeln!(&mut cg.body, "    @{ps} bra {lbl_se};");
                                    for is in ibody {
                                        cg.emit_stmt(is, false);
                                    }
                                    let _ = writeln!(&mut cg.body, "    add.s64 {iv_s}, {iv_s}, 256;");
                                    let _ = writeln!(&mut cg.body, "    bra {lbl_sh};");
                                    let _ = writeln!(&mut cg.body, "{lbl_se}:\n{lbl_done}:");
                                    cg.vars = vars_snap;
                                } else {
                                    let iv = cg.alloc_rd();
                                    let _ = writeln!(&mut cg.body, "    add.s64 {iv}, {s64}, {tid64};");
                                    let prev = cg.vars.insert(var.clone(), (RegKind::I64, iv.clone()));
                                    let lbl_hd = cg.alloc_lbl("CE_FOR");
                                    let lbl_br = cg.alloc_lbl("CE_END");
                                    let p = cg.alloc_p();
                                    let _ = writeln!(&mut cg.body, "{lbl_hd}:");
                                    let _ = writeln!(&mut cg.body, "    setp.ge.s64 {p}, {iv}, {e64};");
                                    let _ = writeln!(&mut cg.body, "    @{p} bra {lbl_br};");
                                    for is in ibody {
                                        cg.emit_stmt(is, false);
                                    }
                                    let _ = writeln!(&mut cg.body, "    add.s64 {iv}, {iv}, 256;");
                                    let _ = writeln!(&mut cg.body, "    bra {lbl_hd};");
                                    let _ = writeln!(&mut cg.body, "{lbl_br}:");
                                    if let Some(p_entry) = prev {
                                        cg.vars.insert(var.clone(), p_entry);
                                    }
                                }
                                // Safe barrier if more statements follow
                                if idx + 1 < body.len() {
                                    let _ = writeln!(&mut cg.body, "    bar.sync 0;");
                                }
                            }
                        }
                    }
                } else {
                    cg.emit_stmt(s, true);
                }
            }
        } else if let Some(ref vp1d) = plan.vec_1d {
            // Phase 2 `AxisInfo` 128-bit Vectorized 1D Elementwise Path + Tail/Unaligned Scalar Fallback
            let vw = vp1d.width as i64;
            let vars_snap = cg.vars.clone();
            let origins = cg.emit_vec_origins(vp1d, None);
            let base_end = cg.alloc_rd();
            let p_tail = cg.alloc_p();
            let lbl_tail = cg.alloc_lbl("V1D_TAIL");
            let _ = writeln!(&mut cg.body, "    add.s64 {base_end}, {loop_var_reg}, {vw};");
            let p_mis = cg.emit_vec_align_pred(vp1d, &origins, &loop_var_reg, &base_end);
            let _ = writeln!(&mut cg.body, "    setp.gt.s64 {p_tail}, {base_end}, {g_end};");
            let _ = writeln!(&mut cg.body, "    @{p_tail} bra {lbl_tail};");
            let _ = writeln!(&mut cg.body, "    @{p_mis} bra {lbl_tail};");

            cg.emit_vec_step(vp1d, &plan.loop_var, None, &loop_var_reg, &origins, body, &[]);
            let _ = writeln!(&mut cg.body, "    bra L_GEN_DONE;");

            // Scalar tail / unaligned fallback for `[loop_var_reg .. min(loop_var_reg + vw, g_end))`
            cg.vars = vars_snap;
            let _ = writeln!(&mut cg.body, "{lbl_tail}:");
            let end_k = cg.alloc_rd();
            let iv_t = cg.alloc_rd();
            let p_t = cg.alloc_p();
            let lbl_th = cg.alloc_lbl("V1D_TFOR");
            let _ = writeln!(&mut cg.body, "    min.s64 {end_k}, {base_end}, {g_end};");
            let _ = writeln!(&mut cg.body, "    mov.s64 {iv_t}, {loop_var_reg};");
            cg.vars.insert(plan.loop_var.clone(), (RegKind::I64, iv_t.clone()));
            let _ = writeln!(&mut cg.body, "{lbl_th}:");
            let _ = writeln!(&mut cg.body, "    setp.ge.s64 {p_t}, {iv_t}, {end_k};");
            let _ = writeln!(&mut cg.body, "    @{p_t} bra L_GEN_DONE;");
            for s in body {
                cg.emit_stmt(s, false);
            }
            let _ = writeln!(&mut cg.body, "    add.s64 {iv_t}, {iv_t}, 1;");
            let _ = writeln!(&mut cg.body, "    bra {lbl_th};");
        } else {
            for s in body {
                cg.emit_stmt(s, false);
            }
        }
    }

    let _ = writeln!(&mut cg.body, "L_GEN_DONE:\n    ret;");

    let regs = compute_regs_fn(&cg.body);
    let _ = writeln!(
        out,
        ".visible .entry {fname}(\n    {}\n) {{",
        ptx_params.join(",\n    ")
    );
    if is_coop {
        let _ = writeln!(out, "    .shared .align 8 .b8 coop_smem[256];");
    }
    if !cg.locals_hdr.is_empty() {
        out.push_str(&cg.locals_hdr);
    }
    out.push_str(&regs);
    out.push_str(&cg.body);
    let _ = writeln!(out, "}}\n");
}

pub fn emit_c_dispatch_general_kernel(
    out: &mut String,
    func: &Function,
    plan: &GeneralCudaPlan,
    fn_cache: &str,
    ret: &str,
    is_void_ret: bool,
) {
    let fname = &func.name;
    let is_coop = plan.coop_loops.is_some();

    let _ = writeln!(out, "    if (pyr_cuda_init()) {{");
    let _ = writeln!(
        out,
        "        if (!{fn_cache}) p_cuModuleGetFunction(&{fn_cache}, g_cuda_mod, \"{fname}\");"
    );
    let _ = writeln!(out, "        if ({fn_cache}) {{");

    // Pre-loop pure scalar `Let`s in host C so `start_c`, `end_c`, `ret_c` evaluate cleanly
    for (cty, lname, init_c) in &plan.pre_lets_c {
        let _ = writeln!(out, "            {cty} {lname} = {init_c};");
    }

    let _ = writeln!(out, "            int64_t _g_start = (int64_t)({});", plan.start_c);
    let _ = writeln!(out, "            int64_t _g_end = (int64_t)({});", plan.end_c);
    let _ = writeln!(out, "            int64_t _g_step = INT64_C({});", plan.step);
    let _ = writeln!(
        out,
        "            int64_t _g_iters = (_g_end > _g_start) ? ((_g_end - _g_start + _g_step - 1) / _g_step) : 0;"
    );
    let _ = writeln!(out, "            if (_g_iters > 0) {{");

    let mut dev_ptrs: Vec<(String, String, bool, String, String)> = Vec::new();
    let mut arg_ptrs: Vec<String> = Vec::new();
    let mut ok_conds: Vec<String> = Vec::new();

    for p in &func.params {
        let pn = &p.name;
        match p.ty {
            Ty::Slice(e) => {
                let dvar = format!("_d_{pn}");
                let pvar = format!("_p_{pn}");
                let lvar = format!("_u64_len_{pn}");
                let bsz = format!("(size_t){pn}_len * sizeof({})", c_elem(e));
                let _ = writeln!(out, "                int {pvar} = 0;");
                let _ = writeln!(out, "                size_t _bsz_{pn} = {bsz};");
                let _ = writeln!(
                    out,
                    "                PyrCUdeviceptr {dvar} = (_bsz_{pn} > 0) ? pyr_cuda_acquire_ro({pn}, _bsz_{pn}, &{pvar}) : 0;"
                );
                let _ = writeln!(out, "                uint64_t {lvar} = (uint64_t){pn}_len;");
                ok_conds.push(format!("(_bsz_{pn} == 0 || {dvar})"));
                dev_ptrs.push((dvar.clone(), pvar, false, pn.clone(), format!("_bsz_{pn}")));
                arg_ptrs.push(format!("&{dvar}"));
                arg_ptrs.push(format!("&{lvar}"));
            }
            Ty::MutSlice(e) => {
                let dvar = format!("_d_{pn}");
                let pvar = format!("_p_{pn}");
                let lvar = format!("_u64_len_{pn}");
                let bsz = format!("(size_t){pn}_len * sizeof({})", c_elem(e));
                let _ = writeln!(out, "                int {pvar} = 0;");
                let _ = writeln!(out, "                size_t _bsz_{pn} = {bsz};");
                let _ = writeln!(
                    out,
                    "                PyrCUdeviceptr {dvar} = (_bsz_{pn} > 0) ? pyr_cuda_acquire_wo({pn}, _bsz_{pn}, 1, &{pvar}) : 0;"
                );
                let _ = writeln!(out, "                uint64_t {lvar} = (uint64_t){pn}_len;");
                ok_conds.push(format!("(_bsz_{pn} == 0 || {dvar})"));
                dev_ptrs.push((dvar.clone(), pvar, true, pn.clone(), format!("_bsz_{pn}")));
                arg_ptrs.push(format!("&{dvar}"));
                arg_ptrs.push(format!("&{lvar}"));
            }
            Ty::Slice2D(e) => {
                let dvar = format!("_d_{pn}");
                let pvar = format!("_p_{pn}");
                let rvar = format!("_u64_r_{pn}");
                let cvar = format!("_u64_c_{pn}");
                let bsz = format!("(size_t){pn}_rows * (size_t){pn}_cols * sizeof({})", c_elem(e));
                let _ = writeln!(out, "                int {pvar} = 0;");
                let _ = writeln!(out, "                size_t _bsz_{pn} = {bsz};");
                let _ = writeln!(
                    out,
                    "                PyrCUdeviceptr {dvar} = (_bsz_{pn} > 0) ? pyr_cuda_acquire_ro({pn}, _bsz_{pn}, &{pvar}) : 0;"
                );
                let _ = writeln!(out, "                uint64_t {rvar} = (uint64_t){pn}_rows;");
                let _ = writeln!(out, "                uint64_t {cvar} = (uint64_t){pn}_cols;");
                ok_conds.push(format!("(_bsz_{pn} == 0 || {dvar})"));
                dev_ptrs.push((dvar.clone(), pvar, false, pn.clone(), format!("_bsz_{pn}")));
                arg_ptrs.push(format!("&{dvar}"));
                arg_ptrs.push(format!("&{rvar}"));
                arg_ptrs.push(format!("&{cvar}"));
            }
            Ty::MutSlice2D(e) => {
                let dvar = format!("_d_{pn}");
                let pvar = format!("_p_{pn}");
                let rvar = format!("_u64_r_{pn}");
                let cvar = format!("_u64_c_{pn}");
                let bsz = format!("(size_t){pn}_rows * (size_t){pn}_cols * sizeof({})", c_elem(e));
                let _ = writeln!(out, "                int {pvar} = 0;");
                let _ = writeln!(out, "                size_t _bsz_{pn} = {bsz};");
                let _ = writeln!(
                    out,
                    "                PyrCUdeviceptr {dvar} = (_bsz_{pn} > 0) ? pyr_cuda_acquire_wo({pn}, _bsz_{pn}, 1, &{pvar}) : 0;"
                );
                let _ = writeln!(out, "                uint64_t {rvar} = (uint64_t){pn}_rows;");
                let _ = writeln!(out, "                uint64_t {cvar} = (uint64_t){pn}_cols;");
                ok_conds.push(format!("(_bsz_{pn} == 0 || {dvar})"));
                dev_ptrs.push((dvar.clone(), pvar, true, pn.clone(), format!("_bsz_{pn}")));
                arg_ptrs.push(format!("&{dvar}"));
                arg_ptrs.push(format!("&{rvar}"));
                arg_ptrs.push(format!("&{cvar}"));
            }
            Ty::Slice3D(e) => {
                let dvar = format!("_d_{pn}");
                let pvar = format!("_p_{pn}");
                let d0v = format!("_u64_d0_{pn}");
                let d1v = format!("_u64_d1_{pn}");
                let d2v = format!("_u64_d2_{pn}");
                let bsz = format!(
                    "(size_t){pn}_d0 * (size_t){pn}_d1 * (size_t){pn}_d2 * sizeof({})",
                    c_elem(e)
                );
                let _ = writeln!(out, "                int {pvar} = 0;");
                let _ = writeln!(out, "                size_t _bsz_{pn} = {bsz};");
                let _ = writeln!(
                    out,
                    "                PyrCUdeviceptr {dvar} = (_bsz_{pn} > 0) ? pyr_cuda_acquire_ro({pn}, _bsz_{pn}, &{pvar}) : 0;"
                );
                let _ = writeln!(out, "                uint64_t {d0v} = (uint64_t){pn}_d0;");
                let _ = writeln!(out, "                uint64_t {d1v} = (uint64_t){pn}_d1;");
                let _ = writeln!(out, "                uint64_t {d2v} = (uint64_t){pn}_d2;");
                ok_conds.push(format!("(_bsz_{pn} == 0 || {dvar})"));
                dev_ptrs.push((dvar.clone(), pvar, false, pn.clone(), format!("_bsz_{pn}")));
                arg_ptrs.push(format!("&{dvar}"));
                arg_ptrs.push(format!("&{d0v}"));
                arg_ptrs.push(format!("&{d1v}"));
                arg_ptrs.push(format!("&{d2v}"));
            }
            Ty::MutSlice3D(e) => {
                let dvar = format!("_d_{pn}");
                let pvar = format!("_p_{pn}");
                let d0v = format!("_u64_d0_{pn}");
                let d1v = format!("_u64_d1_{pn}");
                let d2v = format!("_u64_d2_{pn}");
                let bsz = format!(
                    "(size_t){pn}_d0 * (size_t){pn}_d1 * (size_t){pn}_d2 * sizeof({})",
                    c_elem(e)
                );
                let _ = writeln!(out, "                int {pvar} = 0;");
                let _ = writeln!(out, "                size_t _bsz_{pn} = {bsz};");
                let _ = writeln!(
                    out,
                    "                PyrCUdeviceptr {dvar} = (_bsz_{pn} > 0) ? pyr_cuda_acquire_wo({pn}, _bsz_{pn}, 1, &{pvar}) : 0;"
                );
                let _ = writeln!(out, "                uint64_t {d0v} = (uint64_t){pn}_d0;");
                let _ = writeln!(out, "                uint64_t {d1v} = (uint64_t){pn}_d1;");
                let _ = writeln!(out, "                uint64_t {d2v} = (uint64_t){pn}_d2;");
                ok_conds.push(format!("(_bsz_{pn} == 0 || {dvar})"));
                dev_ptrs.push((dvar.clone(), pvar, true, pn.clone(), format!("_bsz_{pn}")));
                arg_ptrs.push(format!("&{dvar}"));
                arg_ptrs.push(format!("&{d0v}"));
                arg_ptrs.push(format!("&{d1v}"));
                arg_ptrs.push(format!("&{d2v}"));
            }
            Ty::Bool => {
                let bvar = format!("_u8_sc_{pn}");
                let _ = writeln!(out, "                uint8_t {bvar} = (uint8_t)({pn} ? 1 : 0);");
                arg_ptrs.push(format!("&{bvar}"));
            }
            _ => {
                arg_ptrs.push(format!("&{pn}"));
            }
        }
    }

    arg_ptrs.push("&_g_start".into());
    arg_ptrs.push("&_g_end".into());
    arg_ptrs.push("&_g_step".into());
    let _ = writeln!(
        out,
        "                void *_cu_args[] = {{ {} }};",
        arg_ptrs.join(", ")
    );

    if is_coop {
        let _ = writeln!(
            out,
            "                unsigned int _bx = 256u;\n\
             \x20               unsigned int _gx = (unsigned int)_g_iters;"
        );
    } else if let Some(ref vp1d) = plan.vec_1d {
        let vw = vp1d.width as i64;
        let _ = writeln!(
            out,
            "                int64_t _g_vec_threads = (_g_iters + INT64_C({vw}) - 1) / INT64_C({vw});\n\
             \x20               unsigned int _bx = (_g_vec_threads <= 2048) ? 32u : ((_g_vec_threads <= 16384) ? 128u : 256u);\n\
             \x20               unsigned int _gx = (unsigned int)((_g_vec_threads + (int64_t)_bx - 1) / (int64_t)_bx);"
        );
    } else {
        // Adaptive block sizing so small-row 2D kernels still spread across SMs
        let _ = writeln!(
            out,
            "                unsigned int _bx = (_g_iters <= 2048) ? 32u : ((_g_iters <= 16384) ? 128u : 256u);\n\
             \x20               unsigned int _gx = (unsigned int)((_g_iters + (int64_t)_bx - 1) / (int64_t)_bx);"
        );
    }

    let ok_expr = if ok_conds.is_empty() {
        "1".to_string()
    } else {
        ok_conds.join(" && ")
    };
    let _ = writeln!(
        out,
        "                PyrCUresult _lr = ({ok_expr}) ? pyr_cuda_launch({fn_cache}, _gx, 1, 1, _bx, 1, 1, 0, pyr_cuda_active_stream(), _cu_args, NULL) : 1;\n\
         \x20               PyrCUresult _sr = pyr_cuda_maybe_sync(_lr);"
    );

    for (dvar, pvar, is_mut, pname, bsz_var) in &dev_ptrs {
        if *is_mut {
            let _ = writeln!(
                out,
                "                pyr_cuda_release_wo({pname}, {dvar}, {bsz_var}, {pvar}, _sr == 0);"
            );
        } else {
            let _ = writeln!(out, "                pyr_cuda_release_ro({dvar}, {pvar});");
        }
    }

    let _ = writeln!(out, "                if (_sr == 0) {{");
    let _ = writeln!(out, "                    g_cuda_dispatches++;");
    if is_void_ret {
        let _ = writeln!(out, "                    return;");
    } else if let Some(ref rc) = plan.ret_c {
        let _ = writeln!(out, "                    return ({ret})({rc});");
    } else {
        let _ = writeln!(out, "                    return ({ret})0;");
    }
    let _ = writeln!(out, "                }}");
    let _ = writeln!(out, "            }} else {{");
    if is_void_ret {
        let _ = writeln!(out, "                return;");
    } else if let Some(ref rc) = plan.ret_c {
        let _ = writeln!(out, "                return ({ret})({rc});");
    } else {
        let _ = writeln!(out, "                return ({ret})0;");
    }
    let _ = writeln!(out, "            }}");
    let _ = writeln!(out, "        }}");
    let _ = writeln!(out, "    }}");
}
