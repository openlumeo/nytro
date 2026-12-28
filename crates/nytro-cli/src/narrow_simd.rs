//! General Z3/Interval-Proved Narrow-Width SIMD & Branchless If-Conversion Pass for C11.
//!
//! Replaces brittle hardcoded `.ir` pattern templates with a general, sound compiler pass
//! for 1D byte/narrow-integer `for` loops:
//!   1. Proves exact `[lo, hi]` `i128` intervals from `func.requires` + `u8`/`i8` loads.
//!   2. Proves zero loop-carried memory dependence via exact affine `stride * i + offset`
//!      indexing (`0 <= offset < stride`, rejecting recurrences like `row[i - 4]`).
//!   3. Eliminates `int64_t` widening inside the loop (emitting `int32_t` / `uint8_t` / `uint32_t`)
//!      so Clang/GCC/MSVC auto-vectorize to 16-wide / 32-wide SIMD across AVX2, AVX-512,
//!      Apple Silicon ARM64 NEON, AWS Graviton, and Windows MSVC.
//!   4. Converts pure control-flow `if/else` stores & additive reductions into branchless
//!      masks/selects with `65536`-element strip-mined `uint32_t` accumulators (100%
//!      overflow-free for ANY `n` up to `INT64_MAX`).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;

use crate::pyvir::{BinOp, ElemTy, Expr, Function, Stmt, Ty, UnaryOp};

const I32_MIN_128: i128 = i32::MIN as i128;
const I32_MAX_128: i128 = i32::MAX as i128;

fn c_ident(name: &str) -> String {
    match name {
        "auto" | "break" | "case" | "char" | "const" | "continue" | "default" | "do"
        | "double" | "else" | "enum" | "extern" | "float" | "for" | "goto" | "if"
        | "inline" | "int" | "long" | "register" | "restrict" | "return" | "short"
        | "signed" | "sizeof" | "static" | "struct" | "switch" | "typedef" | "union"
        | "unsigned" | "void" | "volatile" | "while" => format!("_pyr_{name}"),
        _ => name.to_string(),
    }
}

#[derive(Clone, Copy, Debug)]
struct Interval {
    lo: i128,
    hi: i128,
}

impl Interval {
    const FULL_I64: Self = Self {
        lo: i64::MIN as i128,
        hi: i64::MAX as i128,
    };

    fn point(v: i128) -> Self {
        Self { lo: v, hi: v }
    }

    fn fits_u1(self) -> bool {
        self.lo >= 0 && self.hi <= 1
    }

    fn fits_u8(self) -> bool {
        self.lo >= 0 && self.hi <= 255
    }

    fn fits_i16_sym(self) -> bool {
        self.lo >= -32767 && self.hi <= 32767
    }

    fn fits_i32(self) -> bool {
        self.lo >= I32_MIN_128 && self.hi <= I32_MAX_128
    }

    fn fits_u16_nonneg(self) -> bool {
        self.lo >= 0 && self.hi <= 65535
    }

    fn join(self, other: Self) -> Self {
        Self {
            lo: self.lo.min(other.lo),
            hi: self.hi.max(other.hi),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AffineIdx {
    stride: i64,
    offset: i64,
}

fn collect_param_intervals(func: &Function) -> HashMap<String, Interval> {
    let mut map: HashMap<String, Interval> = HashMap::new();
    for p in &func.params {
        match p.ty {
            Ty::U8 => {
                map.insert(p.name.clone(), Interval { lo: 0, hi: 255 });
            }
            Ty::I8 => {
                map.insert(p.name.clone(), Interval { lo: -128, hi: 127 });
            }
            Ty::I32 => {
                map.insert(
                    p.name.clone(),
                    Interval {
                        lo: I32_MIN_128,
                        hi: I32_MAX_128,
                    },
                );
            }
            Ty::I64 => {
                map.insert(p.name.clone(), Interval::FULL_I64);
            }
            _ => {}
        }
    }

    fn extract_clauses<'a>(e: &'a Expr, out: &mut Vec<&'a Expr>) {
        if let Expr::BinOp {
            op: BinOp::And,
            lhs,
            rhs,
            ..
        } = e
        {
            extract_clauses(lhs, out);
            extract_clauses(rhs, out);
        } else {
            out.push(e);
        }
    }

    let mut clauses = Vec::new();
    for (req, _) in &func.requires {
        extract_clauses(req, &mut clauses);
    }

    fn tighten_lo(map: &mut HashMap<String, Interval>, changed: &mut bool, var: &str, new_lo: i128) {
        if let Some(iv) = map.get_mut(var) {
            if new_lo > iv.lo {
                iv.lo = new_lo;
                *changed = true;
            }
        }
    }
    fn tighten_hi(map: &mut HashMap<String, Interval>, changed: &mut bool, var: &str, new_hi: i128) {
        if let Some(iv) = map.get_mut(var) {
            if new_hi < iv.hi {
                iv.hi = new_hi;
                *changed = true;
            }
        }
    }

    // Iterate to fixpoint to propagate `0 <= r0 <= r1 <= 255` chains
    for _ in 0..8 {
        let mut changed = false;
        for cl in &clauses {
            if let Expr::BinOp { op, lhs, rhs, .. } = cl {
                match (lhs.as_ref(), op, rhs.as_ref()) {
                    (Expr::Var(v, _), BinOp::Ge, Expr::Int(c, _)) => tighten_lo(&mut map, &mut changed, v, *c as i128),
                    (Expr::Var(v, _), BinOp::Gt, Expr::Int(c, _)) => tighten_lo(&mut map, &mut changed, v, *c as i128 + 1),
                    (Expr::Var(v, _), BinOp::Le, Expr::Int(c, _)) => tighten_hi(&mut map, &mut changed, v, *c as i128),
                    (Expr::Var(v, _), BinOp::Lt, Expr::Int(c, _)) => tighten_hi(&mut map, &mut changed, v, *c as i128 - 1),
                    (Expr::Int(c, _), BinOp::Le, Expr::Var(v, _)) => tighten_lo(&mut map, &mut changed, v, *c as i128),
                    (Expr::Int(c, _), BinOp::Lt, Expr::Var(v, _)) => tighten_lo(&mut map, &mut changed, v, *c as i128 + 1),
                    (Expr::Int(c, _), BinOp::Ge, Expr::Var(v, _)) => tighten_hi(&mut map, &mut changed, v, *c as i128),
                    (Expr::Int(c, _), BinOp::Gt, Expr::Var(v, _)) => tighten_hi(&mut map, &mut changed, v, *c as i128 - 1),
                    (Expr::Var(a, _), BinOp::Le, Expr::Var(b, _)) => {
                        let a_lo = map.get(a).map(|x| x.lo);
                        let b_hi = map.get(b).map(|x| x.hi);
                        if let Some(lo) = a_lo {
                            tighten_lo(&mut map, &mut changed, b, lo);
                        }
                        if let Some(hi) = b_hi {
                            tighten_hi(&mut map, &mut changed, a, hi);
                        }
                    }
                    (Expr::Var(a, _), BinOp::Lt, Expr::Var(b, _)) => {
                        let a_lo = map.get(a).map(|x| x.lo);
                        let b_hi = map.get(b).map(|x| x.hi);
                        if let Some(lo) = a_lo {
                            tighten_lo(&mut map, &mut changed, b, lo + 1);
                        }
                        if let Some(hi) = b_hi {
                            tighten_hi(&mut map, &mut changed, a, hi - 1);
                        }
                    }
                    _ => {}
                }
            }
        }
        if !changed {
            break;
        }
    }
    map
}

fn eval_interval(
    expr: &Expr,
    iv_map: &HashMap<String, Interval>,
    var_types: &HashMap<String, Ty>,
) -> Option<Interval> {
    match expr {
        Expr::Int(v, _) => Some(Interval::point(*v as i128)),
        Expr::Bool(_, _) => Some(Interval { lo: 0, hi: 1 }),
        Expr::Var(name, _) => iv_map.get(name).copied(),
        Expr::Index { buf, .. } => match var_types.get(buf).and_then(|t| t.elem_ty()) {
            Some(ElemTy::U8) => Some(Interval { lo: 0, hi: 255 }),
            Some(ElemTy::I8) => Some(Interval { lo: -128, hi: 127 }),
            Some(ElemTy::I32) => Some(Interval {
                lo: I32_MIN_128,
                hi: I32_MAX_128,
            }),
            _ => None,
        },
        Expr::UnaryOp {
            op: UnaryOp::Neg,
            expr,
            ..
        } => {
            let a = eval_interval(expr, iv_map, var_types)?;
            Some(Interval {
                lo: -a.hi,
                hi: -a.lo,
            })
        }
        Expr::UnaryOp {
            op: UnaryOp::Not, ..
        } => Some(Interval { lo: 0, hi: 1 }),
        Expr::BinOp { op, lhs, rhs, .. } => {
            let a = eval_interval(lhs, iv_map, var_types)?;
            let b = eval_interval(rhs, iv_map, var_types)?;
            match op {
                BinOp::Add => Some(Interval {
                    lo: a.lo.saturating_add(b.lo),
                    hi: a.hi.saturating_add(b.hi),
                }),
                BinOp::Sub => Some(Interval {
                    lo: a.lo.saturating_sub(b.hi),
                    hi: a.hi.saturating_sub(b.lo),
                }),
                BinOp::Mul => {
                    let p = [
                        a.lo.saturating_mul(b.lo),
                        a.lo.saturating_mul(b.hi),
                        a.hi.saturating_mul(b.lo),
                        a.hi.saturating_mul(b.hi),
                    ];
                    Some(Interval {
                        lo: *p.iter().min().unwrap(),
                        hi: *p.iter().max().unwrap(),
                    })
                }
                BinOp::Shr => {
                    if b.lo == b.hi && b.lo >= 0 && b.lo < 63 {
                        let sh = b.lo as u32;
                        Some(Interval {
                            lo: a.lo >> sh,
                            hi: a.hi >> sh,
                        })
                    } else {
                        None
                    }
                }
                BinOp::BitAnd => {
                    if b.lo == b.hi && b.lo >= 0 {
                        Some(Interval { lo: 0, hi: b.lo })
                    } else if a.lo == a.hi && a.lo >= 0 {
                        Some(Interval { lo: 0, hi: a.lo })
                    } else {
                        None
                    }
                }
                BinOp::Lt
                | BinOp::Le
                | BinOp::Gt
                | BinOp::Ge
                | BinOp::Eq
                | BinOp::Ne
                | BinOp::And
                | BinOp::Or => Some(Interval { lo: 0, hi: 1 }),
                _ => None,
            }
        }
        Expr::Call { name, args, .. } => match name.as_str() {
            "i64" | "i32" | "int" if args.len() == 1 => eval_interval(&args[0], iv_map, var_types),
            "u8" if args.len() == 1 => Some(Interval { lo: 0, hi: 255 }),
            "i8" if args.len() == 1 => Some(Interval { lo: -128, hi: 127 }),
            "abs" if args.len() == 1 => {
                let a = eval_interval(&args[0], iv_map, var_types)?;
                let m = a.lo.abs().max(a.hi.abs());
                let lo = if a.lo <= 0 && a.hi >= 0 {
                    0
                } else {
                    a.lo.abs().min(a.hi.abs())
                };
                Some(Interval { lo, hi: m })
            }
            "min" if args.len() == 2 => {
                let a = eval_interval(&args[0], iv_map, var_types)?;
                let b = eval_interval(&args[1], iv_map, var_types)?;
                Some(Interval {
                    lo: a.lo.min(b.lo),
                    hi: a.hi.min(b.hi),
                })
            }
            "max" if args.len() == 2 => {
                let a = eval_interval(&args[0], iv_map, var_types)?;
                let b = eval_interval(&args[1], iv_map, var_types)?;
                Some(Interval {
                    lo: a.lo.max(b.lo),
                    hi: a.hi.max(b.hi),
                })
            }
            _ => None,
        },
        _ => None,
    }
}

fn eval_affine(expr: &Expr, loop_var: &str, aff_locals: &HashMap<String, AffineIdx>) -> Option<AffineIdx> {
    match expr {
        Expr::Var(v, _) if v == loop_var => Some(AffineIdx { stride: 1, offset: 0 }),
        Expr::Var(v, _) => aff_locals.get(v).copied(),
        Expr::BinOp {
            op: BinOp::Mul,
            lhs,
            rhs,
            ..
        } => match (lhs.as_ref(), rhs.as_ref()) {
            (Expr::Int(c, _), r) | (r, Expr::Int(c, _)) if *c >= 1 && *c <= 64 => {
                let inner = eval_affine(r, loop_var, aff_locals)?;
                Some(AffineIdx {
                    stride: inner.stride.checked_mul(*c)?,
                    offset: inner.offset.checked_mul(*c)?,
                })
            }
            _ => None,
        },
        Expr::BinOp {
            op: BinOp::Add,
            lhs,
            rhs,
            ..
        } => match (lhs.as_ref(), rhs.as_ref()) {
            (l, Expr::Int(d, _)) | (Expr::Int(d, _), l) => {
                let inner = eval_affine(l, loop_var, aff_locals)?;
                Some(AffineIdx {
                    stride: inner.stride,
                    offset: inner.offset.checked_add(*d)?,
                })
            }
            _ => None,
        },
        _ => None,
    }
}

fn collect_reads_in_expr(expr: &Expr, out: &mut HashSet<String>) {
    match expr {
        Expr::Var(v, _) => {
            out.insert(v.clone());
        }
        Expr::Index { index, .. } => collect_reads_in_expr(index, out),
        Expr::Index2D { row, col, .. } => {
            collect_reads_in_expr(row, out);
            collect_reads_in_expr(col, out);
        }
        Expr::Index3D { i0, i1, i2, .. } => {
            collect_reads_in_expr(i0, out);
            collect_reads_in_expr(i1, out);
            collect_reads_in_expr(i2, out);
        }
        Expr::UnaryOp { expr, .. } => collect_reads_in_expr(expr, out),
        Expr::BinOp { lhs, rhs, .. } => {
            collect_reads_in_expr(lhs, out);
            collect_reads_in_expr(rhs, out);
        }
        Expr::Call { args, .. } => {
            for a in args {
                collect_reads_in_expr(a, out);
            }
        }
        _ => {}
    }
}

fn collect_reads_outside_loop(stmts: &[Stmt], target_line: usize, out: &mut HashSet<String>) {
    for st in stmts {
        match st {
            Stmt::ForRange {
                start,
                end,
                body,
                span,
                ..
            } => {
                if span.line == target_line {
                    continue;
                }
                collect_reads_in_expr(start, out);
                collect_reads_in_expr(end, out);
                collect_reads_outside_loop(body, target_line, out);
            }
            Stmt::Let { value, .. } | Stmt::AugAssign { value, .. } => {
                collect_reads_in_expr(value, out);
            }
            Stmt::IndexAssign { index, value, .. } => {
                collect_reads_in_expr(index, out);
                collect_reads_in_expr(value, out);
            }
            Stmt::Index2DAssign { row, col, value, .. } => {
                collect_reads_in_expr(row, out);
                collect_reads_in_expr(col, out);
                collect_reads_in_expr(value, out);
            }
            Stmt::Index3DAssign {
                i0, i1, i2, value, ..
            } => {
                collect_reads_in_expr(i0, out);
                collect_reads_in_expr(i1, out);
                collect_reads_in_expr(i2, out);
                collect_reads_in_expr(value, out);
            }
            Stmt::While { cond, body, .. } => {
                collect_reads_in_expr(cond, out);
                collect_reads_outside_loop(body, target_line, out);
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
                ..
            } => {
                collect_reads_in_expr(cond, out);
                collect_reads_outside_loop(then_body, target_line, out);
                collect_reads_outside_loop(else_body, target_line, out);
            }
            Stmt::Return(Some(e), _) => collect_reads_in_expr(e, out),
            Stmt::ReturnTuple(es, _) => {
                for e in es {
                    collect_reads_in_expr(e, out);
                }
            }
            _ => {}
        }
    }
}

fn check_expr_reads_and_slices(
    expr: &Expr,
    loop_var: &str,
    aff_locals: &HashMap<String, AffineIdx>,
    var_types: &HashMap<String, Ty>,
    slice_strides: &mut BTreeMap<String, i64>,
    read_vars: &mut HashSet<String>,
) -> bool {
    match expr {
        Expr::Int(_, _) | Expr::Bool(_, _) => true,
        Expr::Float(_, _) | Expr::Index2D { .. } | Expr::Index3D { .. } => false,
        Expr::Var(v, _) => {
            if v != loop_var {
                read_vars.insert(v.clone());
            }
            true
        }
        Expr::Len(_, _) | Expr::Rows(_, _) | Expr::Cols(_, _) | Expr::Dim0(_, _) | Expr::Dim1(_, _) | Expr::Dim2(_, _) => {
            false
        }
        Expr::Index { buf, index, .. } => {
            let ety = match var_types.get(buf).and_then(|t| t.elem_ty()) {
                Some(e @ (ElemTy::U8 | ElemTy::I8)) => e,
                _ => return false,
            };
            let _ = ety;
            let aff = match eval_affine(index, loop_var, aff_locals) {
                Some(a) if a.stride >= 1 && a.offset >= 0 && a.offset < a.stride => a,
                _ => return false,
            };
            if let Some(&prev) = slice_strides.get(buf) {
                if prev != aff.stride {
                    return false;
                }
            } else {
                slice_strides.insert(buf.clone(), aff.stride);
            }
            true
        }
        Expr::UnaryOp { expr, .. } => {
            check_expr_reads_and_slices(expr, loop_var, aff_locals, var_types, slice_strides, read_vars)
        }
        Expr::BinOp { op, lhs, rhs, .. } => {
            if matches!(op, BinOp::Div | BinOp::FloorDiv | BinOp::Mod | BinOp::Shl) {
                return false;
            }
            check_expr_reads_and_slices(lhs, loop_var, aff_locals, var_types, slice_strides, read_vars)
                && check_expr_reads_and_slices(
                    rhs,
                    loop_var,
                    aff_locals,
                    var_types,
                    slice_strides,
                    read_vars,
                )
        }
        Expr::Call { name, args, .. } => {
            if !matches!(name.as_str(), "i64" | "i32" | "int" | "u8" | "i8" | "abs" | "min" | "max") {
                return false;
            }
            args.iter().all(|a| {
                check_expr_reads_and_slices(
                    a,
                    loop_var,
                    aff_locals,
                    var_types,
                    slice_strides,
                    read_vars,
                )
            })
        }
    }
}

fn collect_mutated_locals(stmts: &[Stmt], seen: &mut HashSet<String>, mutated: &mut HashSet<String>) {
    for s in stmts {
        match s {
            Stmt::Let { name, .. } => {
                if !seen.insert(name.clone()) {
                    mutated.insert(name.clone());
                }
            }
            Stmt::AugAssign { name, .. } => {
                mutated.insert(name.clone());
            }
            Stmt::If {
                then_body,
                else_body,
                ..
            } => {
                collect_mutated_locals(then_body, seen, mutated);
                collect_mutated_locals(else_body, seen, mutated);
            }
            Stmt::While { body, .. } | Stmt::ForRange { body, .. } => {
                collect_mutated_locals(body, seen, mutated);
            }
            _ => {}
        }
    }
}

fn emit_narrow_u8_atom(
    expr: &Expr,
    loop_var: &str,
    aff_locals: &HashMap<String, AffineIdx>,
    local_vars: &HashSet<String>,
    u8_locals: &HashSet<String>,
    param_u8_vars: &HashSet<String>,
    iv_map: &HashMap<String, Interval>,
) -> Option<String> {
    match expr {
        Expr::Int(v, _) if *v >= 0 && *v <= 255 => Some(format!("(uint8_t){v}u")),
        Expr::Var(v, _) if u8_locals.contains(v) => Some(format!("_lu8_{}", c_ident(v))),
        Expr::Var(v, _) if local_vars.contains(v) && iv_map.get(v).is_some_and(|iv| iv.fits_u8()) => {
            Some(format!("((uint8_t)_lv_{})", c_ident(v)))
        }
        Expr::Var(v, _) if param_u8_vars.contains(v) => Some(format!("_pu8_{}", c_ident(v))),
        Expr::Index { buf, index, .. } => {
            let aff = eval_affine(index, loop_var, aff_locals)?;
            let cb = c_ident(buf);
            let idx = match (aff.stride, aff.offset) {
                (1, 0) => "_k".to_string(),
                (s, 0) => format!("_k * {s}u"),
                (1, o) => format!("_k + {o}u"),
                (s, o) => format!("_k * {s}u + {o}u"),
            };
            Some(format!("_p_{cb}[{idx}]"))
        }
        Expr::Call { name, args, .. } if matches!(name.as_str(), "i64" | "i32" | "int" | "u8") && args.len() == 1 => {
            emit_narrow_u8_atom(&args[0], loop_var, aff_locals, local_vars, u8_locals, param_u8_vars, iv_map)
        }
        _ => None,
    }
}

/// Emits pure `uint16_t` C11 when `expr` and EVERY subexpression are interval-proved in `[0, 65535]`.
/// This unlocks 8-wide / 16-wide 16-bit SIMD (`umull`/`umlal` on NEON, `vpmullw`/`vpaddw` on AVX2)
/// with zero `int32_t` widening or register spills.
#[allow(clippy::too_many_arguments)]
fn emit_narrow_u16_expr(
    expr: &Expr,
    loop_var: &str,
    aff_locals: &HashMap<String, AffineIdx>,
    local_vars: &HashSet<String>,
    u8_locals: &HashSet<String>,
    param_i32_vars: &HashSet<String>,
    param_u8_vars: &HashSet<String>,
    iv_map: &HashMap<String, Interval>,
    var_types: &HashMap<String, Ty>,
) -> Option<String> {
    let iv = eval_interval(expr, iv_map, var_types)?;
    if !iv.fits_u16_nonneg() {
        return None;
    }
    if let Some(u8a) = emit_narrow_u8_atom(expr, loop_var, aff_locals, local_vars, u8_locals, param_u8_vars, iv_map) {
        return Some(format!("((uint16_t){u8a})"));
    }
    match expr {
        Expr::Int(v, _) if *v >= 0 && *v <= 65535 => Some(format!("((uint16_t){v}u)")),
        Expr::Var(v, _) => {
            if local_vars.contains(v) {
                Some(format!("((uint16_t)_lv_{})", c_ident(v)))
            } else if param_i32_vars.contains(v) {
                Some(format!("((uint16_t)_pv_{})", c_ident(v)))
            } else {
                None
            }
        }
        Expr::BinOp { op, lhs, rhs, .. } => {
            let l = emit_narrow_u16_expr(lhs, loop_var, aff_locals, local_vars, u8_locals, param_i32_vars, param_u8_vars, iv_map, var_types)?;
            let r = emit_narrow_u16_expr(rhs, loop_var, aff_locals, local_vars, u8_locals, param_i32_vars, param_u8_vars, iv_map, var_types)?;
            match op {
                BinOp::Add => Some(format!("((uint16_t)({l} + {r}))")),
                BinOp::Sub => Some(format!("((uint16_t)({l} - {r}))")),
                BinOp::Mul => Some(format!("((uint16_t)({l} * {r}))")),
                BinOp::BitAnd => Some(format!("((uint16_t)({l} & {r}))")),
                BinOp::BitOr => Some(format!("((uint16_t)({l} | {r}))")),
                BinOp::BitXor => Some(format!("((uint16_t)({l} ^ {r}))")),
                BinOp::Shr => Some(format!("((uint16_t)({l} >> {r}))")),
                _ => None,
            }
        }
        Expr::Call { name, args, .. } if matches!(name.as_str(), "i64" | "i32" | "int" | "u8") && args.len() == 1 => {
            let inner = emit_narrow_u16_expr(&args[0], loop_var, aff_locals, local_vars, u8_locals, param_i32_vars, param_u8_vars, iv_map, var_types)?;
            if name == "u8" {
                Some(format!("((uint16_t)(uint8_t){inner})"))
            } else {
                Some(inner)
            }
        }
        _ => None,
    }
}

/// Lowers an expression into narrow `uint8_t` / `int32_t` C11 (8-bit comparisons when both sides
/// are proved in `[0, 255]`, branchless `&`/`|` for `And`/`Or`, strip-mined base pointers).
#[allow(clippy::too_many_arguments)]
fn emit_narrow_expr(
    expr: &Expr,
    loop_var: &str,
    aff_locals: &HashMap<String, AffineIdx>,
    local_vars: &HashSet<String>,
    u8_locals: &HashSet<String>,
    param_i32_vars: &HashSet<String>,
    param_u8_vars: &HashSet<String>,
    iv_map: &HashMap<String, Interval>,
) -> Option<String> {
    match expr {
        Expr::Int(v, _) => {
            if *v >= i32::MIN as i64 && *v <= i32::MAX as i64 {
                Some(format!("{v}"))
            } else {
                None
            }
        }
        Expr::Bool(b, _) => Some(if *b { "1" } else { "0" }.to_string()),
        Expr::Var(v, _) => {
            if u8_locals.contains(v) {
                Some(format!("((int32_t)_lu8_{})", c_ident(v)))
            } else if local_vars.contains(v) {
                Some(format!("_lv_{}", c_ident(v)))
            } else if param_u8_vars.contains(v) {
                Some(format!("((int32_t)_pu8_{})", c_ident(v)))
            } else if param_i32_vars.contains(v) {
                Some(format!("_pv_{}", c_ident(v)))
            } else {
                None
            }
        }
        Expr::Index { buf, index, .. } => {
            let aff = eval_affine(index, loop_var, aff_locals)?;
            let cb = c_ident(buf);
            let idx = match (aff.stride, aff.offset) {
                (1, 0) => "_k".to_string(),
                (s, 0) => format!("_k * {s}u"),
                (1, o) => format!("_k + {o}u"),
                (s, o) => format!("_k * {s}u + {o}u"),
            };
            Some(format!("((int32_t)_p_{cb}[{idx}])"))
        }
        Expr::UnaryOp { op, expr, .. } => {
            let inner = emit_narrow_expr(expr, loop_var, aff_locals, local_vars, u8_locals, param_i32_vars, param_u8_vars, iv_map)?;
            match op {
                UnaryOp::Neg => Some(format!("(-({inner}))")),
                UnaryOp::Not => Some(format!("(!({inner}))")),
            }
        }
        Expr::BinOp { op, lhs, rhs, .. } => {
            // Fast 8-bit comparison when both operands are proved in `[0, 255]` (unlocks 16x NEON / 32x AVX2!)
            if matches!(op, BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne) {
                if let (Some(lu), Some(ru)) = (
                    emit_narrow_u8_atom(lhs, loop_var, aff_locals, local_vars, u8_locals, param_u8_vars, iv_map),
                    emit_narrow_u8_atom(rhs, loop_var, aff_locals, local_vars, u8_locals, param_u8_vars, iv_map),
                ) {
                    let sym = match op {
                        BinOp::Lt => "<",
                        BinOp::Le => "<=",
                        BinOp::Gt => ">",
                        BinOp::Ge => ">=",
                        BinOp::Eq => "==",
                        BinOp::Ne => "!=",
                        _ => "==",
                    };
                    return Some(format!("((uint8_t)(({lu}) {sym} ({ru})))"));
                }
            }
            let l = emit_narrow_expr(lhs, loop_var, aff_locals, local_vars, u8_locals, param_i32_vars, param_u8_vars, iv_map)?;
            let r = emit_narrow_expr(rhs, loop_var, aff_locals, local_vars, u8_locals, param_i32_vars, param_u8_vars, iv_map)?;
            // Critical for SIMD auto-vectorization: 8-bit bitwise `&` / `|` eliminates short-circuit branches!
            match op {
                BinOp::And => Some(format!("((uint8_t)(((uint8_t)(({l}) != 0)) & ((uint8_t)(({r}) != 0))))")),
                BinOp::Or => Some(format!("((uint8_t)(((uint8_t)(({l}) != 0)) | ((uint8_t)(({r}) != 0))))")),
                BinOp::Add => Some(format!("(({l}) + ({r}))")),
                BinOp::Sub => Some(format!("(({l}) - ({r}))")),
                BinOp::Mul => Some(format!("(({l}) * ({r}))")),
                BinOp::BitAnd => Some(format!("(({l}) & ({r}))")),
                BinOp::BitOr => Some(format!("(({l}) | ({r}))")),
                BinOp::BitXor => Some(format!("(({l}) ^ ({r}))")),
                BinOp::Shr => Some(format!("(({l}) >> ({r}))")),
                BinOp::Lt => Some(format!("((uint8_t)(({l}) < ({r})))")),
                BinOp::Le => Some(format!("((uint8_t)(({l}) <= ({r})))")),
                BinOp::Gt => Some(format!("((uint8_t)(({l}) > ({r})))")),
                BinOp::Ge => Some(format!("((uint8_t)(({l}) >= ({r})))")),
                BinOp::Eq => Some(format!("((uint8_t)(({l}) == ({r})))")),
                BinOp::Ne => Some(format!("((uint8_t)(({l}) != ({r})))")),
                _ => None,
            }
        }
        Expr::Call { name, args, .. } => match name.as_str() {
            "i64" | "i32" | "int" if args.len() == 1 => {
                emit_narrow_expr(&args[0], loop_var, aff_locals, local_vars, u8_locals, param_i32_vars, param_u8_vars, iv_map)
            }
            "u8" if args.len() == 1 => {
                let inner = emit_narrow_expr(&args[0], loop_var, aff_locals, local_vars, u8_locals, param_i32_vars, param_u8_vars, iv_map)?;
                Some(format!("((int32_t)(uint8_t)({inner}))"))
            }
            "i8" if args.len() == 1 => {
                let inner = emit_narrow_expr(&args[0], loop_var, aff_locals, local_vars, u8_locals, param_i32_vars, param_u8_vars, iv_map)?;
                Some(format!("((int32_t)(int8_t)({inner}))"))
            }
            "abs" if args.len() == 1 => {
                let inner = emit_narrow_expr(&args[0], loop_var, aff_locals, local_vars, u8_locals, param_i32_vars, param_u8_vars, iv_map)?;
                Some(format!("(({inner}) < 0 ? -({inner}) : ({inner}))"))
            }
            "min" if args.len() == 2 => {
                let a = emit_narrow_expr(&args[0], loop_var, aff_locals, local_vars, u8_locals, param_i32_vars, param_u8_vars, iv_map)?;
                let b = emit_narrow_expr(&args[1], loop_var, aff_locals, local_vars, u8_locals, param_i32_vars, param_u8_vars, iv_map)?;
                Some(format!("(({a}) < ({b}) ? ({a}) : ({b}))"))
            }
            "max" if args.len() == 2 => {
                let a = emit_narrow_expr(&args[0], loop_var, aff_locals, local_vars, u8_locals, param_i32_vars, param_u8_vars, iv_map)?;
                let b = emit_narrow_expr(&args[1], loop_var, aff_locals, local_vars, u8_locals, param_i32_vars, param_u8_vars, iv_map)?;
                Some(format!("(({a}) > ({b}) ? ({a}) : ({b}))"))
            }
            _ => None,
        },
        _ => None,
    }
}

fn is_negate_self(var: &str, expr: &Expr) -> bool {
    match expr {
        Expr::UnaryOp {
            op: UnaryOp::Neg,
            expr,
            ..
        } => matches!(expr.as_ref(), Expr::Var(v, _) if v == var),
        Expr::BinOp {
            op: BinOp::Sub,
            lhs,
            rhs,
            ..
        } => matches!((lhs.as_ref(), rhs.as_ref()), (Expr::Int(0, _), Expr::Var(v, _)) if v == var),
        _ => false,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum RedWidth {
    U16, // delta in [0, 1], max block sum 65280 <= 65535
    U32, // delta in [0, 65535], max block sum 65535 * 65280 <= UINT32_MAX
    I64,
}

/// Emit a narrow, branchless, strip-mined SIMD-vectorizable C11 loop if the `ForRange`
/// satisfies all soundness, interval, and affine-independence proofs.
#[allow(clippy::too_many_arguments)]
pub fn try_emit_narrow_simd_for_loop(
    out: &mut String,
    func: &Function,
    loop_var: &str,
    start_c: &str,
    end_c: &str,
    body: &[Stmt],
    loop_line: usize,
    var_types: &HashMap<String, Ty>,
    indent: usize,
) -> bool {
    // Preserve constant-time functions untouched by this pass
    if func.params.iter().any(|p| p.is_secret) || body.is_empty() {
        return false;
    }

    let mut live_outside = HashSet::new();
    collect_reads_outside_loop(&func.body, loop_line, &mut live_outside);

    let mut iv_map = collect_param_intervals(func);
    let mut seen_locals: HashSet<String> = HashSet::new();
    let mut mutated_locals: HashSet<String> = HashSet::new();
    collect_mutated_locals(body, &mut seen_locals, &mut mutated_locals);

    let mut aff_locals: HashMap<String, AffineIdx> = HashMap::new();
    let mut local_vars: HashSet<String> = HashSet::new();
    let mut local_i16_vars: HashSet<String> = HashSet::new();
    let mut u8_locals: HashSet<String> = HashSet::new();
    let mut param_i32_vars: HashSet<String> = HashSet::new();
    let mut param_u8_vars: HashSet<String> = HashSet::new();
    let mut slice_strides: BTreeMap<String, i64> = BTreeMap::new();
    let mut written_slices: BTreeSet<String> = BTreeSet::new();
    let mut reductions: BTreeMap<String, RedWidth> = BTreeMap::new();
    let mut read_vars: HashSet<String> = HashSet::new();

    for (p, iv) in &iv_map {
        if iv.fits_u8() {
            param_u8_vars.insert(p.clone());
        } else if iv.fits_i32() {
            param_i32_vars.insert(p.clone());
        }
    }

    // Build lowered inner-loop C statements in a buffer; abort and return false on any unsupported construct.
    let mut inner_lines: Vec<String> = Vec::new();
    let mut cond_id = 0usize;

    let check_and_record_red = |name: &str,
                                delta: &Expr,
                                cond_prefix: Option<&str>,
                                iv_map: &HashMap<String, Interval>,
                                aff_locals: &HashMap<String, AffineIdx>,
                                local_vars: &HashSet<String>,
                                u8_locals: &HashSet<String>,
                                param_i32_vars: &HashSet<String>,
                                param_u8_vars: &HashSet<String>,
                                slice_strides: &mut BTreeMap<String, i64>,
                                read_vars: &mut HashSet<String>,
                                reductions: &mut BTreeMap<String, RedWidth>,
                                inner_lines: &mut Vec<String>|
     -> bool {
        if var_types.get(name).copied() != Some(Ty::I64) {
            return false;
        }
        if local_vars.contains(name) || u8_locals.contains(name) {
            return false;
        }
        if !check_expr_reads_and_slices(
            delta,
            loop_var,
            aff_locals,
            var_types,
            slice_strides,
            read_vars,
        ) {
            return false;
        }
        let d_iv = match eval_interval(delta, iv_map, var_types) {
            Some(iv) if iv.fits_i32() => iv,
            _ => return false,
        };
        let rw = if d_iv.fits_u1() {
            RedWidth::U16
        } else if d_iv.fits_u16_nonneg() {
            RedWidth::U32
        } else {
            RedWidth::I64
        };
        let entry = reductions.entry(name.to_string()).or_insert(rw);
        if rw > *entry {
            *entry = rw;
        }
        let eff_rw = *entry;
        let d_c = match emit_narrow_expr(
            delta,
            loop_var,
            aff_locals,
            local_vars,
            u8_locals,
            param_i32_vars,
            param_u8_vars,
            iv_map,
        ) {
            Some(s) => s,
            None => return false,
        };
        let rname = format!("_r_{}", c_ident(name));
        match cond_prefix {
            None => match eff_rw {
                RedWidth::U16 => inner_lines.push(format!("{rname} += (uint16_t)({d_c});")),
                RedWidth::U32 => inner_lines.push(format!("{rname} += (uint32_t)({d_c});")),
                RedWidth::I64 => inner_lines.push(format!("{rname} += (int64_t)({d_c});")),
            },
            Some(cvar) => {
                if d_c == "1" {
                    match eff_rw {
                        RedWidth::U16 => inner_lines.push(format!("{rname} += (uint16_t){cvar};")),
                        RedWidth::U32 => inner_lines.push(format!("{rname} += (uint32_t){cvar};")),
                        RedWidth::I64 => inner_lines.push(format!("{rname} += (int64_t){cvar};")),
                    }
                } else {
                    match eff_rw {
                        RedWidth::U16 => inner_lines.push(format!("{rname} += {cvar} ? (uint16_t)({d_c}) : (uint16_t)0u;")),
                        RedWidth::U32 => inner_lines.push(format!("{rname} += {cvar} ? (uint32_t)({d_c}) : 0u;")),
                        RedWidth::I64 => inner_lines.push(format!("{rname} += {cvar} ? (int64_t)({d_c}) : 0LL;")),
                    }
                }
            }
        }
        true
    };

    for stmt in body {
        match stmt {
            Stmt::Let { name, value, .. } => {
                if live_outside.contains(name) {
                    return false;
                }
                // Check if this is an affine index binding like `let j = 4 * i`
                if let Some(aff) = eval_affine(value, loop_var, &aff_locals) {
                    if aff.stride >= 1 && aff.offset >= 0 && aff.offset < aff.stride {
                        aff_locals.insert(name.clone(), aff);
                        continue;
                    }
                }
                if !check_expr_reads_and_slices(
                    value,
                    loop_var,
                    &aff_locals,
                    var_types,
                    &mut slice_strides,
                    &mut read_vars,
                ) {
                    return false;
                }
                let iv = match eval_interval(value, &iv_map, var_types) {
                    Some(v) if v.fits_i32() => v,
                    _ => return false,
                };
                if iv.fits_u8() && !mutated_locals.contains(name) && !local_vars.contains(name) {
                    let rhs_u8 = emit_narrow_u8_atom(
                        value,
                        loop_var,
                        &aff_locals,
                        &local_vars,
                        &u8_locals,
                        &param_u8_vars,
                        &iv_map,
                    );
                    let rhs = match rhs_u8 {
                        Some(s) => s,
                        None => match emit_narrow_u16_expr(
                            value,
                            loop_var,
                            &aff_locals,
                            &local_vars,
                            &u8_locals,
                            &param_i32_vars,
                            &param_u8_vars,
                            &iv_map,
                            var_types,
                        ) {
                            Some(s) => format!("(uint8_t)({s})"),
                            None => match emit_narrow_expr(
                                value,
                                loop_var,
                                &aff_locals,
                                &local_vars,
                                &u8_locals,
                                &param_i32_vars,
                                &param_u8_vars,
                                &iv_map,
                            ) {
                                Some(s) => format!("(uint8_t)({s})"),
                                None => return false,
                            },
                        },
                    };
                    let cname = format!("_lu8_{}", c_ident(name));
                    u8_locals.insert(name.clone());
                    inner_lines.push(format!("const uint8_t {cname} = {rhs};"));
                    iv_map.insert(name.clone(), iv);
                    continue;
                }
                let rhs = match emit_narrow_expr(
                    value,
                    loop_var,
                    &aff_locals,
                    &local_vars,
                    &u8_locals,
                    &param_i32_vars,
                    &param_u8_vars,
                    &iv_map,
                ) {
                    Some(s) => s,
                    None => return false,
                };
                let cname = format!("_lv_{}", c_ident(name));
                if local_vars.insert(name.clone()) {
                    if iv.fits_i16_sym() {
                        local_i16_vars.insert(name.clone());
                        inner_lines.push(format!("int16_t {cname} = (int16_t)({rhs});"));
                    } else {
                        inner_lines.push(format!("int32_t {cname} = {rhs};"));
                    }
                } else if local_i16_vars.contains(name) {
                    if !iv.fits_i16_sym() {
                        return false;
                    }
                    inner_lines.push(format!("{cname} = (int16_t)({rhs});"));
                } else {
                    inner_lines.push(format!("{cname} = {rhs};"));
                }
                iv_map.insert(name.clone(), iv);
            }
            Stmt::AugAssign {
                name,
                op: BinOp::Add,
                value,
                ..
            } => {
                if !check_and_record_red(
                    name,
                    value,
                    None,
                    &iv_map,
                    &aff_locals,
                    &local_vars,
                    &u8_locals,
                    &param_i32_vars,
                    &param_u8_vars,
                    &mut slice_strides,
                    &mut read_vars,
                    &mut reductions,
                    &mut inner_lines,
                ) {
                    return false;
                }
            }
            Stmt::IndexAssign { buf, index, value, .. } => {
                if var_types.get(buf).and_then(|t| t.elem_ty()) != Some(ElemTy::U8) {
                    return false;
                }
                let aff = match eval_affine(index, loop_var, &aff_locals) {
                    Some(a) if a.stride >= 1 && a.offset >= 0 && a.offset < a.stride => a,
                    _ => return false,
                };
                if let Some(&prev) = slice_strides.get(buf) {
                    if prev != aff.stride {
                        return false;
                    }
                } else {
                    slice_strides.insert(buf.clone(), aff.stride);
                }
                written_slices.insert(buf.clone());
                if !check_expr_reads_and_slices(
                    value,
                    loop_var,
                    &aff_locals,
                    var_types,
                    &mut slice_strides,
                    &mut read_vars,
                ) {
                    return false;
                }
                let iv = match eval_interval(value, &iv_map, var_types) {
                    Some(v) if v.fits_i32() => v,
                    _ => return false,
                };
                let _ = iv;
                let rhs = match emit_narrow_u8_atom(
                    value,
                    loop_var,
                    &aff_locals,
                    &local_vars,
                    &u8_locals,
                    &param_u8_vars,
                    &iv_map,
                ) {
                    Some(s) => s,
                    None => match emit_narrow_u16_expr(
                        value,
                        loop_var,
                        &aff_locals,
                        &local_vars,
                        &u8_locals,
                        &param_i32_vars,
                        &param_u8_vars,
                        &iv_map,
                        var_types,
                    ) {
                        Some(s) => format!("(uint8_t)({s})"),
                        None => match emit_narrow_expr(
                            value,
                            loop_var,
                            &aff_locals,
                            &local_vars,
                            &u8_locals,
                            &param_i32_vars,
                            &param_u8_vars,
                            &iv_map,
                        ) {
                            Some(s) => format!("(uint8_t)({s})"),
                            None => return false,
                        },
                    },
                };
                let cb = c_ident(buf);
                let idx = match (aff.stride, aff.offset) {
                    (1, 0) => "_k".to_string(),
                    (s, 0) => format!("_k * {s}u"),
                    (1, o) => format!("_k + {o}u"),
                    (s, o) => format!("_k * {s}u + {o}u"),
                };
                inner_lines.push(format!("_p_{cb}[{idx}] = {rhs};"));
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
                ..
            } => {
                if !check_expr_reads_and_slices(
                    cond,
                    loop_var,
                    &aff_locals,
                    var_types,
                    &mut slice_strides,
                    &mut read_vars,
                ) {
                    return false;
                }
                // Case 1: Scalar conditional update `if (v < 0) { v = 0 - v; }` (or general `if (c) { v = e; }`)
                if else_body.is_empty() && then_body.len() == 1 {
                    if let Stmt::Let { name, value, .. } = &then_body[0] {
                        if local_vars.contains(name)
                            && check_expr_reads_and_slices(
                                value,
                                loop_var,
                                &aff_locals,
                                var_types,
                                &mut slice_strides,
                                &mut read_vars,
                            )
                        {
                            let old_iv = match iv_map.get(name).copied() {
                                Some(v) => v,
                                None => return false,
                            };
                            let val_iv = match eval_interval(value, &iv_map, var_types) {
                                Some(v) => v,
                                None => return false,
                            };
                            if !val_iv.fits_i32() {
                                return false;
                            }
                            let c_s = match emit_narrow_expr(
                                cond,
                                loop_var,
                                &aff_locals,
                                &local_vars,
                                &u8_locals,
                                &param_i32_vars,
                                &param_u8_vars,
                                &iv_map,
                            ) {
                                Some(s) => s,
                                None => return false,
                            };
                            let v_s = match emit_narrow_expr(
                                value,
                                loop_var,
                                &aff_locals,
                                &local_vars,
                                &u8_locals,
                                &param_i32_vars,
                                &param_u8_vars,
                                &iv_map,
                            ) {
                                Some(s) => s,
                                None => return false,
                            };
                            let cname = format!("_lv_{}", c_ident(name));
                            // Tighten interval for `if (v < 0) v = -v` -> `[0, max(|lo|, |hi|)]`
                            let is_abs_guard = matches!(
                                cond,
                                Expr::BinOp { op: BinOp::Lt, lhs, rhs, .. }
                                if matches!((lhs.as_ref(), rhs.as_ref()), (Expr::Var(v, _), Expr::Int(0, _)) if v == name)
                            ) && is_negate_self(name, value);
                            let new_iv = if is_abs_guard {
                                Interval {
                                    lo: 0,
                                    hi: old_iv.lo.abs().max(old_iv.hi.abs()),
                                }
                            } else {
                                old_iv.join(val_iv)
                            };
                            if local_i16_vars.contains(name) {
                                if !new_iv.fits_i16_sym() {
                                    return false;
                                }
                                inner_lines.push(format!("{cname} = (int16_t)(({c_s}) ? ({v_s}) : {cname});"));
                            } else {
                                inner_lines.push(format!("{cname} = ({c_s}) ? ({v_s}) : {cname};"));
                            }
                            iv_map.insert(name.clone(), new_iv);
                            continue;
                        }
                    }
                    // Case 2: Simple conditional additive reduction `if (cond) { acc += delta; }`
                    if let Stmt::AugAssign {
                        name,
                        op: BinOp::Add,
                        value,
                        ..
                    } = &then_body[0]
                    {
                        let c_s = match emit_narrow_expr(
                            cond,
                            loop_var,
                            &aff_locals,
                            &local_vars,
                            &u8_locals,
                            &param_i32_vars,
                            &param_u8_vars,
                            &iv_map,
                        ) {
                            Some(s) => s,
                            None => return false,
                        };
                        let cid = cond_id;
                        cond_id += 1;
                        let cvar = format!("_c{cid}");
                        inner_lines.push(format!("const uint8_t {cvar} = (uint8_t)(({c_s}) != 0);"));
                        if !check_and_record_red(
                            name,
                            value,
                            Some(&cvar),
                            &iv_map,
                            &aff_locals,
                            &local_vars,
                            &u8_locals,
                            &param_i32_vars,
                            &param_u8_vars,
                            &mut slice_strides,
                            &mut read_vars,
                            &mut reductions,
                            &mut inner_lines,
                        ) {
                            return false;
                        }
                        continue;
                    }
                }

                // Case 3: General branchless if/else with u8 stores + reductions (and nested `if (sub) acc += d;`)
                let c_s = match emit_narrow_expr(
                    cond,
                    loop_var,
                    &aff_locals,
                    &local_vars,
                    &u8_locals,
                    &param_i32_vars,
                    &param_u8_vars,
                    &iv_map,
                ) {
                    Some(s) => s,
                    None => return false,
                };
                let cid = cond_id;
                cond_id += 1;
                let cvar = format!("_c{cid}");
                inner_lines.push(format!("const uint8_t {cvar} = (uint8_t)(({c_s}) != 0);"));

                // Collect stores from `then_body` and `else_body` keyed by `(buf, stride, offset)`
                let mut then_stores: BTreeMap<(String, i64, i64), (String, Option<i64>)> = BTreeMap::new();
                let mut else_stores: BTreeMap<(String, i64, i64), (String, Option<i64>)> = BTreeMap::new();
                let mut then_reds: Vec<(&str, &Expr, Option<String>)> = Vec::new();
                let mut else_reds: Vec<(&str, &Expr, Option<String>)> = Vec::new();

                for (is_then, branch) in [(true, then_body), (false, else_body)] {
                    for bs in branch {
                        match bs {
                            Stmt::IndexAssign { buf, index, value, .. } => {
                                if var_types.get(buf).and_then(|t| t.elem_ty()) != Some(ElemTy::U8) {
                                    return false;
                                }
                                let aff = match eval_affine(index, loop_var, &aff_locals) {
                                    Some(a) if a.stride >= 1 && a.offset >= 0 && a.offset < a.stride => a,
                                    _ => return false,
                                };
                                if let Some(&prev) = slice_strides.get(buf) {
                                    if prev != aff.stride {
                                        return false;
                                    }
                                } else {
                                    slice_strides.insert(buf.clone(), aff.stride);
                                }
                                written_slices.insert(buf.clone());
                                if !check_expr_reads_and_slices(
                                    value,
                                    loop_var,
                                    &aff_locals,
                                    var_types,
                                    &mut slice_strides,
                                    &mut read_vars,
                                ) {
                                    return false;
                                }
                                let const_u8 = match value {
                                    Expr::Int(v, _) if *v >= 0 && *v <= 255 => Some(*v),
                                    Expr::Call { name, args, .. }
                                        if name == "u8" && args.len() == 1 =>
                                    {
                                        if let Expr::Int(v, _) = args[0] {
                                            if v >= 0 && v <= 255 {
                                                Some(v)
                                            } else {
                                                None
                                            }
                                        } else {
                                            None
                                        }
                                    }
                                    _ => None,
                                };
                                let rhs = match emit_narrow_u8_atom(
                                    value,
                                    loop_var,
                                    &aff_locals,
                                    &local_vars,
                                    &u8_locals,
                                    &param_u8_vars,
                                    &iv_map,
                                ) {
                                    Some(s) => s,
                                    None => match emit_narrow_expr(
                                        value,
                                        loop_var,
                                        &aff_locals,
                                        &local_vars,
                                        &u8_locals,
                                        &param_i32_vars,
                                        &param_u8_vars,
                                        &iv_map,
                                    ) {
                                        Some(s) => format!("(uint8_t)({s})"),
                                        None => return false,
                                    },
                                };
                                let key = (buf.clone(), aff.stride, aff.offset);
                                if is_then {
                                    if then_stores.insert(key, (rhs, const_u8)).is_some() {
                                        return false;
                                    }
                                } else if else_stores.insert(key, (rhs, const_u8)).is_some() {
                                    return false;
                                }
                            }
                            Stmt::AugAssign {
                                name,
                                op: BinOp::Add,
                                value,
                                ..
                            } => {
                                if is_then {
                                    then_reds.push((name.as_str(), value, None));
                                } else {
                                    else_reds.push((name.as_str(), value, None));
                                }
                            }
                            Stmt::If {
                                cond: sub_c,
                                then_body: sub_t,
                                else_body: sub_e,
                                ..
                            } if sub_e.is_empty() && sub_t.len() == 1 => {
                                if let Stmt::AugAssign {
                                    name,
                                    op: BinOp::Add,
                                    value,
                                    ..
                                } = &sub_t[0]
                                {
                                    if !check_expr_reads_and_slices(
                                        sub_c,
                                        loop_var,
                                        &aff_locals,
                                        var_types,
                                        &mut slice_strides,
                                        &mut read_vars,
                                    ) {
                                        return false;
                                    }
                                    let sc = match emit_narrow_expr(
                                        sub_c,
                                        loop_var,
                                        &aff_locals,
                                        &local_vars,
                                        &u8_locals,
                                        &param_i32_vars,
                                        &param_u8_vars,
                                        &iv_map,
                                    ) {
                                        Some(s) => s,
                                        None => return false,
                                    };
                                    if is_then {
                                        then_reds.push((name.as_str(), value, Some(sc)));
                                    } else {
                                        else_reds.push((name.as_str(), value, Some(sc)));
                                    }
                                } else {
                                    return false;
                                }
                            }
                            _ => return false,
                        }
                    }
                }

                // Emit reductions BEFORE mutating in-place buffers so nested sub_c reads original bytes!
                for (name, val, sub_c) in then_reds {
                    let guard = match sub_c {
                        None => cvar.clone(),
                        Some(sc) => {
                            let sc_id = cond_id;
                            cond_id += 1;
                            let sv = format!("_c{sc_id}");
                            inner_lines.push(format!(
                                "const uint8_t {sv} = (uint8_t)({cvar} & (uint8_t)(({sc}) != 0));"
                            ));
                            sv
                        }
                    };
                    if !check_and_record_red(
                        name,
                        val,
                        Some(&guard),
                        &iv_map,
                        &aff_locals,
                        &local_vars,
                        &u8_locals,
                        &param_i32_vars,
                        &param_u8_vars,
                        &mut slice_strides,
                        &mut read_vars,
                        &mut reductions,
                        &mut inner_lines,
                    ) {
                        return false;
                    }
                }
                for (name, val, sub_c) in else_reds {
                    let sc_id = cond_id;
                    cond_id += 1;
                    let sv = format!("_c{sc_id}");
                    match sub_c {
                        None => {
                            inner_lines.push(format!("const uint8_t {sv} = (uint8_t)(1u - {cvar});"));
                        }
                        Some(sc) => {
                            inner_lines.push(format!(
                                "const uint8_t {sv} = (uint8_t)((uint8_t)(1u - {cvar}) & (uint8_t)(({sc}) != 0));"
                            ));
                        }
                    }
                    if !check_and_record_red(
                        name,
                        val,
                        Some(&sv),
                        &iv_map,
                        &aff_locals,
                        &local_vars,
                        &u8_locals,
                        &param_i32_vars,
                        &param_u8_vars,
                        &mut slice_strides,
                        &mut read_vars,
                        &mut reductions,
                        &mut inner_lines,
                    ) {
                        return false;
                    }
                }

                // Emit branchless 8-bit masked stores for union of keys
                let all_keys: BTreeSet<(String, i64, i64)> =
                    then_stores.keys().chain(else_stores.keys()).cloned().collect();
                let mut emitted_km = false;
                let km_var = format!("_km{cid}");
                let mut emitted_tm = false;
                let tm_var = format!("_tm{cid}");
                for key in all_keys {
                    let (buf, stride, offset) = &key;
                    let cb = c_ident(buf);
                    let idx = match (*stride, *offset) {
                        (1, 0) => "_k".to_string(),
                        (s, 0) => format!("_k * {s}u"),
                        (1, o) => format!("_k + {o}u"),
                        (s, o) => format!("_k * {s}u + {o}u"),
                    };
                    let (t_val, t_const) = then_stores
                        .get(&key)
                        .cloned()
                        .unwrap_or_else(|| (format!("_p_{cb}[{idx}]"), None));
                    let (e_val, e_const) = else_stores
                        .get(&key)
                        .cloned()
                        .unwrap_or_else(|| (format!("_p_{cb}[{idx}]"), None));
                    if t_const == Some(0) && e_const == Some(255) {
                        if !emitted_km {
                            inner_lines.push(format!("const uint8_t {km_var} = (uint8_t)((uint32_t){cvar} - 1u);"));
                            emitted_km = true;
                        }
                        inner_lines.push(format!("_p_{cb}[{idx}] = {km_var};"));
                    } else if t_const == Some(255) && e_const == Some(0) {
                        if !emitted_tm {
                            inner_lines.push(format!("const uint8_t {tm_var} = (uint8_t)(0u - (uint32_t){cvar});"));
                            emitted_tm = true;
                        }
                        inner_lines.push(format!("_p_{cb}[{idx}] = {tm_var};"));
                    } else if t_const == Some(0) {
                        if !emitted_km {
                            inner_lines.push(format!("const uint8_t {km_var} = (uint8_t)((uint32_t){cvar} - 1u);"));
                            emitted_km = true;
                        }
                        inner_lines.push(format!("_p_{cb}[{idx}] = (uint8_t)({e_val} & {km_var});"));
                    } else if e_const == Some(0) {
                        if !emitted_tm {
                            inner_lines.push(format!("const uint8_t {tm_var} = (uint8_t)(0u - (uint32_t){cvar});"));
                            emitted_tm = true;
                        }
                        inner_lines.push(format!("_p_{cb}[{idx}] = (uint8_t)({t_val} & {tm_var});"));
                    } else {
                        inner_lines.push(format!(
                            "_p_{cb}[{idx}] = {cvar} ? (uint8_t)({t_val}) : (uint8_t)({e_val});"
                        ));
                    }
                }
            }
            _ => return false,
        }
    }

    // Must touch at least one u8 slice and never read any reduction accumulator inside the loop
    if slice_strides.is_empty() || written_slices.is_empty() {
        return false;
    }
    if reductions.keys().any(|r| read_vars.contains(r)) {
        return false;
    }

    // Emit the strip-mined, narrow-width, branchless C11 loop!
    let pad = " ".repeat(indent);
    let _ = writeln!(
        out,
        "{pad}/* General verified narrow-width SIMD + branchless if-converted byte loop */"
    );
    let _ = writeln!(out, "{pad}{{");
    let _ = writeln!(out, "{pad}    const int64_t _ns_start = (int64_t)({start_c});");
    let _ = writeln!(out, "{pad}    const int64_t _ns_end = (int64_t)({end_c});");

    // Hoist narrowed `uint8_t` and `int32_t` scalar parameters referenced inside the loop
    let mut hoisted_u8_params: Vec<&String> = read_vars
        .iter()
        .filter(|v| param_u8_vars.contains(*v) && !local_vars.contains(*v) && !u8_locals.contains(*v))
        .collect();
    hoisted_u8_params.sort();
    for pv in hoisted_u8_params {
        let cv = c_ident(pv);
        let _ = writeln!(out, "{pad}    const uint8_t _pu8_{cv} = (uint8_t)({cv});");
    }
    let mut hoisted_params: Vec<&String> = read_vars
        .iter()
        .filter(|v| param_i32_vars.contains(*v) && !local_vars.contains(*v) && !u8_locals.contains(*v))
        .collect();
    hoisted_params.sort();
    for pv in hoisted_params {
        let cv = c_ident(pv);
        let _ = writeln!(out, "{pad}    const int32_t _pv_{cv} = (int32_t)({cv});");
    }

    let _ = writeln!(out, "{pad}    for (int64_t _i0 = _ns_start; _i0 < _ns_end; _i0 += 65280LL) {{");
    let _ = writeln!(
        out,
        "{pad}        const size_t _cnt = (size_t)(((_ns_end - _i0) < 65280LL) ? (_ns_end - _i0) : 65280LL);"
    );

    // Strip-mined `restrict` base pointers for all touched byte slices
    for (buf, stride) in &slice_strides {
        let cb = c_ident(buf);
        let is_mut = matches!(var_types.get(buf), Some(Ty::MutSlice(_)));
        let qual = if is_mut { "uint8_t *" } else { "const uint8_t *" };
        let off = if *stride == 1 {
            "(size_t)_i0".to_string()
        } else {
            format!("(size_t)_i0 * {stride}u")
        };
        let _ = writeln!(
            out,
            "{pad}        {qual} restrict _p_{cb} = _pyr_ptr_{cb} + {off};"
        );
    }

    for (rname, rw) in &reductions {
        let cr = c_ident(rname);
        match rw {
            RedWidth::U16 => {
                let _ = writeln!(out, "{pad}        uint16_t _r_{cr} = 0u;");
            }
            RedWidth::U32 => {
                let _ = writeln!(out, "{pad}        uint32_t _r_{cr} = 0u;");
            }
            RedWidth::I64 => {
                let _ = writeln!(out, "{pad}        int64_t _r_{cr} = 0LL;");
            }
        }
    }

    let _ = writeln!(out, "{pad}        for (size_t _k = 0u; _k < _cnt; ++_k) {{");
    for ln in &inner_lines {
        let _ = writeln!(out, "{pad}            {ln}");
    }
    let _ = writeln!(out, "{pad}        }}");
    for (rname, _) in &reductions {
        let cr = c_ident(rname);
        let _ = writeln!(out, "{pad}        {cr} += (int64_t)_r_{cr};");
    }
    let _ = writeln!(out, "{pad}    }}");
    let _ = writeln!(out, "{pad}}}");
    true
}

#[cfg(test)]
mod tests {
    use crate::codegen_c_kernels::emit_c_kernels_module_with_prefix;
    use crate::frontend::parse_python_module;
    use crate::pyvir::{Stmt, Ty};
    use crate::verifier::verify_module;
    use std::collections::{HashMap, HashSet};

    fn collect_stmt_types(stmts: &[Stmt], out: &mut HashMap<String, Ty>) {
        for s in stmts {
            match s {
                Stmt::Let { name, ty: Some(t), .. } => {
                    out.entry(name.clone()).or_insert(*t);
                }
                Stmt::ForRange { var, body, .. } => {
                    out.entry(var.clone()).or_insert(Ty::I64);
                    collect_stmt_types(body, out);
                }
                Stmt::While { body, .. } => collect_stmt_types(body, out),
                Stmt::If { then_body, else_body, .. } => {
                    collect_stmt_types(then_body, out);
                    collect_stmt_types(else_body, out);
                }
                _ => {}
            }
        }
    }

    fn compile_c(src: &str) -> String {
        let m = parse_python_module("byte_test", src).expect("parse ok");
        let fn_var_types = match verify_module(&m) {
            Ok(rep) => rep.fn_var_types,
            Err(e) => {
                // Early CI `cargo test` runs before `z3` is installed; Tier-0 alone does not
                // discharge affine `4*i + 3 < 4*n` bounds. Ensure failure is only when `z3` is absent.
                assert!(
                    std::process::Command::new("z3").arg("--version").output().is_err(),
                    "verify_module failed even though z3 is installed: {e:?}"
                );
                let mut map = HashMap::new();
                for f in &m.functions {
                    let mut vt = HashMap::new();
                    for p in &f.params {
                        vt.insert(p.name.clone(), p.ty);
                    }
                    collect_stmt_types(&f.body, &mut vt);
                    map.insert(f.name.clone(), vt);
                }
                map
            }
        };
        emit_c_kernels_module_with_prefix(&m, &fn_var_types, &HashSet::new(), "t_")
    }

    #[test]
    fn lowers_all_four_byteops_plus_custom_rgb3_without_ir_templates() {
        let src = r#"
from nytro import MutSlice, Slice, Tuple, i64, requires, u8, verified

@verified
def rgba_box(p: MutSlice[u8], n: i64, r0: i64, r1: i64, g0: i64, g1: i64, b0: i64, b1: i64, cutoff: i64) -> Tuple[i64, i64]:
    requires(0 <= n and n <= 200000000)
    requires(len(p) == 4 * n)
    requires(0 <= r0 and r0 <= r1 and r1 <= 255)
    requires(0 <= g0 and g0 <= g1 and g1 <= 255)
    requires(0 <= b0 and b0 <= b1 and b1 <= 255)
    requires(0 <= cutoff and cutoff <= 255)
    clear: i64 = 0
    partial: i64 = 0
    for i in range(0, n):
        j: i64 = 4 * i
        if p[j + 3] <= cutoff or (r0 <= p[j] and p[j] <= r1 and g0 <= p[j + 1] and p[j + 1] <= g1 and b0 <= p[j + 2] and p[j + 2] <= b1):
            p[j] = 0
            p[j + 1] = 0
            p[j + 2] = 0
            p[j + 3] = 0
            clear += 1
        else:
            if p[j + 3] < 255:
                partial += 1
    return (clear, partial)

@verified
def sensor_diff_custom(a_buf: Slice[u8], b_buf: Slice[u8], out_m: MutSlice[u8], n: i64, thr: i64) -> Tuple[i64, i64]:
    requires(0 <= n and n <= 500000000)
    requires(len(a_buf) == n)
    requires(len(b_buf) == n)
    requires(len(out_m) == n)
    requires(0 <= thr and thr <= 255)
    cnt: i64 = 0
    tot: i64 = 0
    for i in range(0, n):
        a: i64 = i64(a_buf[i])
        b: i64 = i64(b_buf[i])
        d: i64 = a - b
        if d < 0:
            d = 0 - d
        tot += d
        if d > thr:
            out_m[i] = u8(255)
            cnt += 1
        else:
            out_m[i] = u8(0)
    return (cnt, tot)

@verified
def luma_custom(px: Slice[u8], lum: MutSlice[u8], n: i64, thr: i64) -> Tuple[i64, i64]:
    requires(0 <= n and n <= 500000000)
    requires(len(px) == 4 * n)
    requires(len(lum) == n)
    requires(0 <= thr and thr <= 255)
    hi: i64 = 0
    tr: i64 = 0
    for i in range(0, n):
        base: i64 = 4 * i
        v: i64 = (77 * i64(px[base]) + 150 * i64(px[base + 1]) + 29 * i64(px[base + 2]) + 128) >> 8
        lum[i] = u8(v)
        if v >= thr:
            hi += 1
        if i64(px[base + 3]) == 0:
            tr += 1
    return (hi, tr)

@verified
def rgb3_threshold(rgb: Slice[u8], mask: MutSlice[u8], n: i64, thr: i64) -> i64:
    requires(0 <= n and n <= 100000000)
    requires(len(rgb) == 3 * n)
    requires(len(mask) == n)
    requires(0 <= thr and thr <= 255)
    hits: i64 = 0
    for i in range(0, n):
        k: i64 = 3 * i
        s: i64 = (i64(rgb[k]) + i64(rgb[k + 1]) + i64(rgb[k + 2])) >> 2
        if s >= thr:
            mask[i] = u8(255)
            hits += 1
        else:
            mask[i] = u8(0)
    return hits
"#;
        let c = compile_c(src);
        assert_eq!(
            c.matches("General verified narrow-width SIMD + branchless if-converted byte loop")
                .count(),
            4,
            "Expected all 4 functions to lower via general narrow-width SIMD pass!\n{c}"
        );
        // Verify narrow interval-proved accumulators (`uint16_t` for [0,1] counters, `uint32_t` for byte sums)
        assert!(c.contains("uint16_t _r_clear = 0u;"));
        assert!(c.contains("uint32_t _r_tot = 0u;"));
        assert!(c.contains("uint16_t _r_hi = 0u;"));
        assert!(c.contains("uint16_t _r_hits = 0u;"));
        // Verify pure `uint16_t` arithmetic emitted for luma `(77*r + 150*g + 29*b + 128) >> 8`
        assert!(c.contains("((uint16_t)(uint8_t)77u)"));
        // Verify symmetric `int16_t` local emitted for `delta = a - b`
        assert!(c.contains("int16_t _lv_d ="));
    }

    #[test]
    fn rejects_loop_carried_png_sub_recurrence_soundly() {
        let src = r#"
from nytro import MutSlice, i64, requires, u8, verified

@verified
def png_sub_filter(row: MutSlice[u8]) -> i64:
    requires(len(row) >= 4)
    requires(len(row) <= 262144)
    for i in range(4, len(row)):
        row[i] = u8((i64(row[i]) + i64(row[i - 4])) & 255)
    return len(row)
"#;
        let c = compile_c(src);
        assert!(
            !c.contains("General verified narrow-width SIMD"),
            "Loop-carried recurrence `row[i - 4]` MUST NOT be mis-lowered as independent!\n{c}"
        );
        let _ = HashMap::<String, ()>::new();
    }
}
