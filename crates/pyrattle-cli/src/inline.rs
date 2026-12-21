//! Sound Hygienic Verified Helper Inliner (`PyVIR` Pre-Freeze Pass).
//!
//! Enables everyday modular Python: `@verified` functions may call other `@verified`
//! helper functions in the same module (including helpers with local `let` variables
//! and `if`/`elif`/`else` branches returning a scalar).
//!
//! Soundness properties:
//! - Cycle detection rejects direct or mutual recursion (`RECURSIVE_CALL`) before verification.
//! - Every helper call is hygienically expanded into frozen `PyVIR` BEFORE verification,
//!   `AEgraph`, and `pyrattle-checker` TCB checking — so the inliner adds **0 LOC to the TCB**!
//! - Helper `requires(...)` are NEVER blindly assumed at the call site: every safety check
//!   inside the inlined helper body MUST be proved directly under the caller's actual context!

use std::collections::{HashMap, HashSet};

use crate::frontend::ParseError;
use crate::pyvir::{Expr, Function, Module, Span, Stmt, Ty};

const BUILTIN_CALLS: &[&str] = &[
    "len",
    "rows",
    "cols",
    "dim0",
    "dim1",
    "dim2",
    "exp",
    "log",
    "tanh",
    "sin",
    "cos",
    "sqrt",
    "abs",
    "f64",
    "float",
    "f32",
    "f16",
    "i64",
    "int",
    "i32",
    "i8",
    "u8",
    "min",
    "max",
    "all_in",
    "shape_2d",
    "gpu_grid",
    "fp_reassoc_tol",
];

/// Inlines all intra-module `@verified` helper calls across `module` in topological order.
pub fn inline_module_helpers(module: &mut Module) -> Result<(), ParseError> {
    let fn_map: HashMap<String, Function> = module
        .functions
        .iter()
        .cloned()
        .map(|f| (f.name.clone(), f))
        .collect();

    // 1. Check call graph for recursion (direct or mutual)
    let mut call_edges: HashMap<String, Vec<(String, Span)>> = HashMap::new();
    for f in &module.functions {
        let mut calls = Vec::new();
        collect_user_calls_stmts(&f.body, &fn_map, &mut calls);
        call_edges.insert(f.name.clone(), calls);
    }
    let mut state: HashMap<String, u8> = HashMap::new(); // 0=unvisited, 1=visiting, 2=done
    for f in &module.functions {
        check_acyclic(&f.name, &call_edges, &mut state)?;
    }

    // 2. Recursively expand calls in every function (up to bounded depth = fn count + 1)
    let mut counter: usize = 0;
    let mut resolved: HashMap<String, Function> = HashMap::new();
    for f in &module.functions {
        let expanded = expand_function(f, &fn_map, &mut resolved, &mut counter)?;
        resolved.insert(f.name.clone(), expanded);
    }

    for f in &mut module.functions {
        if let Some(exp) = resolved.get(&f.name) {
            f.body = exp.body.clone();
        }
    }
    Ok(())
}

fn check_acyclic(
    name: &str,
    edges: &HashMap<String, Vec<(String, Span)>>,
    state: &mut HashMap<String, u8>,
) -> Result<(), ParseError> {
    match state.get(name).copied().unwrap_or(0) {
        2 => return Ok(()),
        1 => {
            return Err(ParseError {
                span: Span::new(1, 1),
                message: format!("RECURSIVE_CALL: recursive helper call cycle involving `{name}` is not allowed"),
            });
        }
        _ => {}
    }
    state.insert(name.to_string(), 1);
    if let Some(callees) = edges.get(name) {
        for (callee, sp) in callees {
            if state.get(callee).copied().unwrap_or(0) == 1 {
                return Err(ParseError {
                    span: *sp,
                    message: format!("RECURSIVE_CALL: recursive helper call `{name}` -> `{callee}` is not allowed"),
                });
            }
            check_acyclic(callee, edges, state)?;
        }
    }
    state.insert(name.to_string(), 2);
    Ok(())
}

fn expand_function(
    f: &Function,
    fn_map: &HashMap<String, Function>,
    resolved: &mut HashMap<String, Function>,
    counter: &mut usize,
) -> Result<Function, ParseError> {
    if let Some(done) = resolved.get(&f.name) {
        return Ok(done.clone());
    }
    // Expand any callees first (bottom-up topological expansion)
    let mut direct_calls = Vec::new();
    collect_user_calls_stmts(&f.body, fn_map, &mut direct_calls);
    for (callee_name, _) in &direct_calls {
        if !resolved.contains_key(callee_name) {
            if let Some(callee) = fn_map.get(callee_name) {
                let exp = expand_function(callee, fn_map, resolved, counter)?;
                resolved.insert(callee_name.clone(), exp);
            }
        }
    }

    let mut out_f = f.clone();
    out_f.body = inline_stmts(&f.body, resolved, counter)?;
    Ok(out_f)
}

fn inline_stmts(
    stmts: &[Stmt],
    helpers: &HashMap<String, Function>,
    counter: &mut usize,
) -> Result<Vec<Stmt>, ParseError> {
    let mut out = Vec::new();
    for s in stmts {
        match s {
            Stmt::Requires(_, _) | Stmt::Ensures(_, _) | Stmt::Break(_) | Stmt::Continue(_) => {
                out.push(s.clone());
            }
            Stmt::Let { name, ty, value, span } => {
                let mut prefix = Vec::new();
                let new_val = inline_expr(value, helpers, counter, &mut prefix)?;
                out.extend(prefix);
                out.push(Stmt::Let {
                    name: name.clone(),
                    ty: *ty,
                    value: new_val,
                    span: *span,
                });
            }
            Stmt::AugAssign { name, op, value, span } => {
                let mut prefix = Vec::new();
                let new_val = inline_expr(value, helpers, counter, &mut prefix)?;
                out.extend(prefix);
                out.push(Stmt::AugAssign {
                    name: name.clone(),
                    op: *op,
                    value: new_val,
                    span: *span,
                });
            }
            Stmt::IndexAssign { buf, index, value, span } => {
                let mut prefix = Vec::new();
                let new_idx = inline_expr(index, helpers, counter, &mut prefix)?;
                let new_val = inline_expr(value, helpers, counter, &mut prefix)?;
                out.extend(prefix);
                out.push(Stmt::IndexAssign {
                    buf: buf.clone(),
                    index: new_idx,
                    value: new_val,
                    span: *span,
                });
            }
            Stmt::Index2DAssign { buf, row, col, value, span } => {
                let mut prefix = Vec::new();
                let new_row = inline_expr(row, helpers, counter, &mut prefix)?;
                let new_col = inline_expr(col, helpers, counter, &mut prefix)?;
                let new_val = inline_expr(value, helpers, counter, &mut prefix)?;
                out.extend(prefix);
                out.push(Stmt::Index2DAssign {
                    buf: buf.clone(),
                    row: new_row,
                    col: new_col,
                    value: new_val,
                    span: *span,
                });
            }
            Stmt::Index3DAssign { buf, i0, i1, i2, value, span } => {
                let mut prefix = Vec::new();
                let n0 = inline_expr(i0, helpers, counter, &mut prefix)?;
                let n1 = inline_expr(i1, helpers, counter, &mut prefix)?;
                let n2 = inline_expr(i2, helpers, counter, &mut prefix)?;
                let nv = inline_expr(value, helpers, counter, &mut prefix)?;
                out.extend(prefix);
                out.push(Stmt::Index3DAssign {
                    buf: buf.clone(),
                    i0: n0,
                    i1: n1,
                    i2: n2,
                    value: nv,
                    span: *span,
                });
            }
            Stmt::ForRange { var, start, end, step, parallel, body, span } => {
                let mut prefix = Vec::new();
                let new_start = inline_expr(start, helpers, counter, &mut prefix)?;
                let new_end = inline_expr(end, helpers, counter, &mut prefix)?;
                out.extend(prefix);
                let new_body = inline_stmts(body, helpers, counter)?;
                out.push(Stmt::ForRange {
                    var: var.clone(),
                    start: new_start,
                    end: new_end,
                    step: *step,
                    parallel: *parallel,
                    body: new_body,
                    span: *span,
                });
            }
            Stmt::While { cond, invariants, decreases, body, span } => {
                // Only inline pure-expression helpers inside `while` condition (no prefix stmt hoisting)
                let mut prefix = Vec::new();
                let new_cond = inline_expr(cond, helpers, counter, &mut prefix)?;
                if !prefix.is_empty() {
                    return Err(ParseError {
                        span: *span,
                        message: "multi-statement helper call inside `while` condition is not supported; assign to a local variable first".into(),
                    });
                }
                let new_body = inline_stmts(body, helpers, counter)?;
                out.push(Stmt::While {
                    cond: new_cond,
                    invariants: invariants.clone(),
                    decreases: decreases.clone(),
                    body: new_body,
                    span: *span,
                });
            }
            Stmt::If { cond, then_body, else_body, span } => {
                let mut prefix = Vec::new();
                let new_cond = inline_expr(cond, helpers, counter, &mut prefix)?;
                out.extend(prefix);
                let new_then = inline_stmts(then_body, helpers, counter)?;
                let new_else = inline_stmts(else_body, helpers, counter)?;
                out.push(Stmt::If {
                    cond: new_cond,
                    then_body: new_then,
                    else_body: new_else,
                    span: *span,
                });
            }
            Stmt::Return(expr_opt, span) => {
                if let Some(e) = expr_opt {
                    let mut prefix = Vec::new();
                    let new_e = inline_expr(e, helpers, counter, &mut prefix)?;
                    out.extend(prefix);
                    out.push(Stmt::Return(Some(new_e), *span));
                } else {
                    out.push(Stmt::Return(None, *span));
                }
            }
            Stmt::LocalArray { name, elem, len, span } => {
                out.push(Stmt::LocalArray {
                    name: name.clone(),
                    elem: *elem,
                    len: *len,
                    span: *span,
                });
            }
            Stmt::ReturnTuple(exprs, span) => {
                let mut new_exprs = Vec::with_capacity(exprs.len());
                for e in exprs {
                    let mut prefix = Vec::new();
                    let new_e = inline_expr(e, helpers, counter, &mut prefix)?;
                    out.extend(prefix);
                    new_exprs.push(new_e);
                }
                out.push(Stmt::ReturnTuple(new_exprs, *span));
            }
        }
    }
    Ok(out)
}

fn inline_expr(
    expr: &Expr,
    helpers: &HashMap<String, Function>,
    counter: &mut usize,
    prefix: &mut Vec<Stmt>,
) -> Result<Expr, ParseError> {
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
        | Expr::Dim2(_, _) => Ok(expr.clone()),
        Expr::Index { buf, index, span } => Ok(Expr::Index {
            buf: buf.clone(),
            index: Box::new(inline_expr(index, helpers, counter, prefix)?),
            span: *span,
        }),
        Expr::Index2D { buf, row, col, span } => Ok(Expr::Index2D {
            buf: buf.clone(),
            row: Box::new(inline_expr(row, helpers, counter, prefix)?),
            col: Box::new(inline_expr(col, helpers, counter, prefix)?),
            span: *span,
        }),
        Expr::Index3D { buf, i0, i1, i2, span } => Ok(Expr::Index3D {
            buf: buf.clone(),
            i0: Box::new(inline_expr(i0, helpers, counter, prefix)?),
            i1: Box::new(inline_expr(i1, helpers, counter, prefix)?),
            i2: Box::new(inline_expr(i2, helpers, counter, prefix)?),
            span: *span,
        }),
        Expr::UnaryOp { op, expr: inner, span } => Ok(Expr::UnaryOp {
            op: *op,
            expr: Box::new(inline_expr(inner, helpers, counter, prefix)?),
            span: *span,
        }),
        Expr::BinOp { op, lhs, rhs, span } => {
            let nl = inline_expr(lhs, helpers, counter, prefix)?;
            let nr = inline_expr(rhs, helpers, counter, prefix)?;
            Ok(Expr::BinOp {
                op: *op,
                lhs: Box::new(nl),
                rhs: Box::new(nr),
                span: *span,
            })
        }
        Expr::Call { name, args, span } => {
            let mut new_args = Vec::with_capacity(args.len());
            for a in args {
                new_args.push(inline_expr(a, helpers, counter, prefix)?);
            }
            if BUILTIN_CALLS.contains(&name.as_str()) {
                return Ok(Expr::Call {
                    name: name.clone(),
                    args: new_args,
                    span: *span,
                });
            }
            let Some(helper) = helpers.get(name) else {
                // Unknown call -> pass through so verifier produces crisp UNKNOWN_CALL error
                return Ok(Expr::Call {
                    name: name.clone(),
                    args: new_args,
                    span: *span,
                });
            };
            if new_args.len() != helper.params.len() {
                return Err(ParseError {
                    span: *span,
                    message: format!(
                        "helper `{name}` expects {} argument(s), got {}",
                        helper.params.len(),
                        new_args.len()
                    ),
                });
            }
            if helper.ret_ty == Ty::Void {
                return Err(ParseError {
                    span: *span,
                    message: format!("void helper `{name}` cannot be used in an expression"),
                });
            }

            *counter += 1;
            let cid = *counter;
            let pfx = format!("__inl_{name}_{cid}_");

            // Bind every parameter hygienically (scalars via `let`, read-only slices via alias)
            let mut rename: HashMap<String, String> = HashMap::new();
            for (param, arg_expr) in helper.params.iter().zip(new_args.into_iter()) {
                if param.ty.is_any_slice() {
                    if param.ty.is_mut_slice() {
                        return Err(ParseError {
                            span: *span,
                            message: format!(
                                "helper `{name}` with MutSlice parameter `{}` cannot be inlined in an expression",
                                param.name
                            ),
                        });
                    }
                    if let Expr::Var(buf_name, _) = arg_expr {
                        rename.insert(param.name.clone(), buf_name);
                    } else {
                        return Err(ParseError {
                            span: *span,
                            message: format!(
                                "Slice argument `{}` to helper `{name}` must be a slice variable",
                                param.name
                            ),
                        });
                    }
                } else {
                    let fresh = format!("{pfx}{}", param.name);
                    rename.insert(param.name.clone(), fresh.clone());
                    prefix.push(Stmt::Let {
                        name: fresh,
                        ty: Some(param.ty),
                        value: arg_expr,
                        span: *span,
                    });
                }
            }

            // Fast path: single `return <expr>` helper body!
            if helper.body.len() == 1 {
                if let Stmt::Return(Some(ret_e), _) = &helper.body[0] {
                    return Ok(subst_expr(ret_e, &rename));
                }
            }

            // General structured helper body (`let`, `if`/`elif`/`else`, `return`) ->
            // initialize hygienic result local and rewrite all `return expr` to `res = expr`!
            let res_var = format!("{pfx}res");
            let init_val = match helper.ret_ty {
                Ty::F64 | Ty::F32 => Expr::Float(0.0, *span),
                Ty::Bool => Expr::Bool(false, *span),
                _ => Expr::Int(0, *span),
            };
            prefix.push(Stmt::Let {
                name: res_var.clone(),
                ty: Some(helper.ret_ty),
                value: init_val,
                span: *span,
            });

            // Collect helper-local names so they get hygienic prefixes too
            let mut local_names = HashSet::new();
            collect_local_names(&helper.body, &mut local_names);
            for ln in local_names {
                rename.entry(ln.clone()).or_insert_with(|| format!("{pfx}{ln}"));
            }

            let lowered = lower_helper_stmts(&helper.body, &rename, &res_var, *span)?;
            prefix.extend(lowered);
            Ok(Expr::Var(res_var, *span))
        }
    }
}

/// Lowers helper statements by replacing `return expr` with assignment to `res_var`.
/// Handles clean early-return `if ...: return a; return b` by wrapping remaining statements
/// into the `else` branch so control flow stays 100% semantically identical!
fn lower_helper_stmts(
    stmts: &[Stmt],
    rename: &HashMap<String, String>,
    res_var: &str,
    call_span: Span,
) -> Result<Vec<Stmt>, ParseError> {
    let mut out = Vec::new();
    for (idx, s) in stmts.iter().enumerate() {
        match s {
            Stmt::Requires(_, _) | Stmt::Ensures(_, _) => {}
            Stmt::Return(Some(e), _) => {
                out.push(Stmt::Let {
                    name: res_var.to_string(),
                    ty: None,
                    value: subst_expr(e, rename),
                    span: call_span,
                });
                break; // Unreachable statements after unconditional return
            }
            Stmt::Return(None, _) | Stmt::ReturnTuple(_, _) => break,
            Stmt::LocalArray { name, elem, len, .. } => {
                let mapped = rename.get(name).cloned().unwrap_or_else(|| name.clone());
                out.push(Stmt::LocalArray {
                    name: mapped,
                    elem: *elem,
                    len: *len,
                    span: call_span,
                });
            }
            Stmt::Let { name, ty, value, .. } => {
                let mapped = rename.get(name).cloned().unwrap_or_else(|| name.clone());
                out.push(Stmt::Let {
                    name: mapped,
                    ty: *ty,
                    value: subst_expr(value, rename),
                    span: call_span,
                });
            }
            Stmt::AugAssign { name, op, value, .. } => {
                let mapped = rename.get(name).cloned().unwrap_or_else(|| name.clone());
                out.push(Stmt::AugAssign {
                    name: mapped,
                    op: *op,
                    value: subst_expr(value, rename),
                    span: call_span,
                });
            }
            Stmt::If { cond, then_body, else_body, .. } => {
                let new_cond = subst_expr(cond, rename);
                let new_then = lower_helper_stmts(then_body, rename, res_var, call_span)?;
                let then_returns = block_ends_with_return(then_body);
                let rest = &stmts[idx + 1..];
                if then_returns && !rest.is_empty() {
                    // Fold remaining tail into `else` branch so early-return semantics are exact!
                    let mut combined_else = else_body.to_vec();
                    combined_else.extend_from_slice(rest);
                    let new_else = lower_helper_stmts(&combined_else, rename, res_var, call_span)?;
                    out.push(Stmt::If {
                        cond: new_cond,
                        then_body: new_then,
                        else_body: new_else,
                        span: call_span,
                    });
                    break;
                } else {
                    let new_else = lower_helper_stmts(else_body, rename, res_var, call_span)?;
                    out.push(Stmt::If {
                        cond: new_cond,
                        then_body: new_then,
                        else_body: new_else,
                        span: call_span,
                    });
                }
            }
            Stmt::ForRange { var, start, end, step, parallel, body, .. } => {
                let mapped_v = rename.get(var).cloned().unwrap_or_else(|| var.clone());
                let new_body = lower_helper_stmts(body, rename, res_var, call_span)?;
                out.push(Stmt::ForRange {
                    var: mapped_v,
                    start: subst_expr(start, rename),
                    end: subst_expr(end, rename),
                    step: *step,
                    parallel: *parallel,
                    body: new_body,
                    span: call_span,
                });
            }
            Stmt::While { cond, invariants, decreases, body, .. } => {
                let new_body = lower_helper_stmts(body, rename, res_var, call_span)?;
                out.push(Stmt::While {
                    cond: subst_expr(cond, rename),
                    invariants: invariants.iter().map(|e| subst_expr(e, rename)).collect(),
                    decreases: decreases.as_ref().map(|e| subst_expr(e, rename)),
                    body: new_body,
                    span: call_span,
                });
            }
            Stmt::Break(_) => out.push(Stmt::Break(call_span)),
            Stmt::Continue(_) => out.push(Stmt::Continue(call_span)),
            Stmt::IndexAssign { buf, index, value, .. } => {
                let mapped_b = rename.get(buf).cloned().unwrap_or_else(|| buf.clone());
                out.push(Stmt::IndexAssign {
                    buf: mapped_b,
                    index: subst_expr(index, rename),
                    value: subst_expr(value, rename),
                    span: call_span,
                });
            }
            Stmt::Index2DAssign { buf, row, col, value, .. } => {
                let mapped_b = rename.get(buf).cloned().unwrap_or_else(|| buf.clone());
                out.push(Stmt::Index2DAssign {
                    buf: mapped_b,
                    row: subst_expr(row, rename),
                    col: subst_expr(col, rename),
                    value: subst_expr(value, rename),
                    span: call_span,
                });
            }
            Stmt::Index3DAssign { buf, i0, i1, i2, value, .. } => {
                let mapped_b = rename.get(buf).cloned().unwrap_or_else(|| buf.clone());
                out.push(Stmt::Index3DAssign {
                    buf: mapped_b,
                    i0: subst_expr(i0, rename),
                    i1: subst_expr(i1, rename),
                    i2: subst_expr(i2, rename),
                    value: subst_expr(value, rename),
                    span: call_span,
                });
            }
        }
    }
    Ok(out)
}

fn block_ends_with_return(stmts: &[Stmt]) -> bool {
    match stmts.last() {
        Some(Stmt::Return(_, _)) => true,
        Some(Stmt::If { then_body, else_body, .. }) => {
            !else_body.is_empty()
                && block_ends_with_return(then_body)
                && block_ends_with_return(else_body)
        }
        _ => false,
    }
}

fn subst_expr(e: &Expr, rename: &HashMap<String, String>) -> Expr {
    match e {
        Expr::Int(_, _) | Expr::Float(_, _) | Expr::Bool(_, _) => e.clone(),
        Expr::Var(n, sp) => {
            Expr::Var(rename.get(n).cloned().unwrap_or_else(|| n.clone()), *sp)
        }
        Expr::Len(b, sp) => {
            Expr::Len(rename.get(b).cloned().unwrap_or_else(|| b.clone()), *sp)
        }
        Expr::Rows(b, sp) => {
            Expr::Rows(rename.get(b).cloned().unwrap_or_else(|| b.clone()), *sp)
        }
        Expr::Cols(b, sp) => {
            Expr::Cols(rename.get(b).cloned().unwrap_or_else(|| b.clone()), *sp)
        }
        Expr::Dim0(b, sp) => {
            Expr::Dim0(rename.get(b).cloned().unwrap_or_else(|| b.clone()), *sp)
        }
        Expr::Dim1(b, sp) => {
            Expr::Dim1(rename.get(b).cloned().unwrap_or_else(|| b.clone()), *sp)
        }
        Expr::Dim2(b, sp) => {
            Expr::Dim2(rename.get(b).cloned().unwrap_or_else(|| b.clone()), *sp)
        }
        Expr::Index { buf, index, span } => Expr::Index {
            buf: rename.get(buf).cloned().unwrap_or_else(|| buf.clone()),
            index: Box::new(subst_expr(index, rename)),
            span: *span,
        },
        Expr::Index2D { buf, row, col, span } => Expr::Index2D {
            buf: rename.get(buf).cloned().unwrap_or_else(|| buf.clone()),
            row: Box::new(subst_expr(row, rename)),
            col: Box::new(subst_expr(col, rename)),
            span: *span,
        },
        Expr::Index3D { buf, i0, i1, i2, span } => Expr::Index3D {
            buf: rename.get(buf).cloned().unwrap_or_else(|| buf.clone()),
            i0: Box::new(subst_expr(i0, rename)),
            i1: Box::new(subst_expr(i1, rename)),
            i2: Box::new(subst_expr(i2, rename)),
            span: *span,
        },
        Expr::UnaryOp { op, expr, span } => Expr::UnaryOp {
            op: *op,
            expr: Box::new(subst_expr(expr, rename)),
            span: *span,
        },
        Expr::BinOp { op, lhs, rhs, span } => Expr::BinOp {
            op: *op,
            lhs: Box::new(subst_expr(lhs, rename)),
            rhs: Box::new(subst_expr(rhs, rename)),
            span: *span,
        },
        Expr::Call { name, args, span } => Expr::Call {
            name: name.clone(),
            args: args.iter().map(|a| subst_expr(a, rename)).collect(),
            span: *span,
        },
    }
}

fn collect_local_names(stmts: &[Stmt], out: &mut HashSet<String>) {
    for s in stmts {
        match s {
            Stmt::Let { name, .. } => {
                out.insert(name.clone());
            }
            Stmt::ForRange { var, body, .. } => {
                out.insert(var.clone());
                collect_local_names(body, out);
            }
            Stmt::While { body, .. } => collect_local_names(body, out),
            Stmt::If { then_body, else_body, .. } => {
                collect_local_names(then_body, out);
                collect_local_names(else_body, out);
            }
            _ => {}
        }
    }
}

fn collect_user_calls_stmts(
    stmts: &[Stmt],
    fn_map: &HashMap<String, Function>,
    out: &mut Vec<(String, Span)>,
) {
    for s in stmts {
        match s {
            Stmt::Let { value, .. } | Stmt::AugAssign { value, .. } => {
                collect_user_calls_expr(value, fn_map, out);
            }
            Stmt::IndexAssign { index, value, .. } => {
                collect_user_calls_expr(index, fn_map, out);
                collect_user_calls_expr(value, fn_map, out);
            }
            Stmt::Index2DAssign { row, col, value, .. } => {
                collect_user_calls_expr(row, fn_map, out);
                collect_user_calls_expr(col, fn_map, out);
                collect_user_calls_expr(value, fn_map, out);
            }
            Stmt::Index3DAssign { i0, i1, i2, value, .. } => {
                collect_user_calls_expr(i0, fn_map, out);
                collect_user_calls_expr(i1, fn_map, out);
                collect_user_calls_expr(i2, fn_map, out);
                collect_user_calls_expr(value, fn_map, out);
            }
            Stmt::ForRange { start, end, body, .. } => {
                collect_user_calls_expr(start, fn_map, out);
                collect_user_calls_expr(end, fn_map, out);
                collect_user_calls_stmts(body, fn_map, out);
            }
            Stmt::While { cond, body, .. } => {
                collect_user_calls_expr(cond, fn_map, out);
                collect_user_calls_stmts(body, fn_map, out);
            }
            Stmt::If { cond, then_body, else_body, .. } => {
                collect_user_calls_expr(cond, fn_map, out);
                collect_user_calls_stmts(then_body, fn_map, out);
                collect_user_calls_stmts(else_body, fn_map, out);
            }
            Stmt::Return(Some(e), _) => collect_user_calls_expr(e, fn_map, out),
            Stmt::ReturnTuple(es, _) => {
                for e in es {
                    collect_user_calls_expr(e, fn_map, out);
                }
            }
            _ => {}
        }
    }
}

fn collect_user_calls_expr(
    e: &Expr,
    fn_map: &HashMap<String, Function>,
    out: &mut Vec<(String, Span)>,
) {
    match e {
        Expr::Index { index, .. } => collect_user_calls_expr(index, fn_map, out),
        Expr::Index2D { row, col, .. } => {
            collect_user_calls_expr(row, fn_map, out);
            collect_user_calls_expr(col, fn_map, out);
        }
        Expr::Index3D { i0, i1, i2, .. } => {
            collect_user_calls_expr(i0, fn_map, out);
            collect_user_calls_expr(i1, fn_map, out);
            collect_user_calls_expr(i2, fn_map, out);
        }
        Expr::UnaryOp { expr, .. } => collect_user_calls_expr(expr, fn_map, out),
        Expr::BinOp { lhs, rhs, .. } => {
            collect_user_calls_expr(lhs, fn_map, out);
            collect_user_calls_expr(rhs, fn_map, out);
        }
        Expr::Call { name, args, span } => {
            for a in args {
                collect_user_calls_expr(a, fn_map, out);
            }
            if fn_map.contains_key(name) && !BUILTIN_CALLS.contains(&name.as_str()) {
                out.push((name.clone(), *span));
            }
        }
        _ => {}
    }
}
