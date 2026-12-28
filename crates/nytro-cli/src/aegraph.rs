//! `v1` Certifying Acyclic E-Graph (`AEgraph`) Algebraic Mid-End behind Frozen `PyVIR` (`T1.2`).
//!
//! Performs linear-time hash-consed e-node construction + exact algebraic & IEEE-754
//! bit-identical rewrites on `PyVIR` expressions while recording every rewrite rule
//! applied as an auditable `AEGRAPH_REWRITE` certificate witness checked by `nytro-checker`.
//!
//! Certified exact-identity rule table:
//! - `INT_ADD_ZERO`: `x + 0 -> x`, `0 + x -> x`
//! - `INT_SUB_ZERO`: `x - 0 -> x`
//! - `INT_MUL_ONE`: `x * 1 -> x`, `1 * x -> x`
//! - `INT_CONST_FOLD`: exact `i64` compile-time folding (overflow/div-by-zero checked)
//! - `FP_POW2_DIV_TO_MUL`: `x / 2^k -> x * 2^-k` (100% bit-exact in IEEE-754 binary64!)
//! - `FP_MUL_TWO_TO_ADD`: `x * 2.0 -> x + x` (100% bit-exact in IEEE-754 binary64!)
//! - `CSE_HASHCONS`: hash-consed duplicate compound e-node tracking

use std::collections::BTreeMap;

use crate::pyvir::{BinOp, Expr, Function, Module, Stmt};

#[derive(Clone, Debug, Default)]
pub struct AegraphStats {
    pub rule_counts: BTreeMap<&'static str, usize>,
    pub unique_enodes: usize,
}

impl AegraphStats {
    fn record(&mut self, rule: &'static str) {
        *self.rule_counts.entry(rule).or_insert(0) += 1;
    }

    pub fn total_rewrites(&self) -> usize {
        self.rule_counts.values().sum()
    }
}

/// Optimizes a `Module` in-place via linear-time Acyclic E-Graph rewriting and returns
/// per-function rewrite statistics for `.pyrcert` certification.
pub fn optimize_module(module: &mut Module) -> BTreeMap<String, AegraphStats> {
    let mut out = BTreeMap::new();
    for func in &mut module.functions {
        let stats = optimize_function(func);
        out.insert(func.name.clone(), stats);
    }
    out
}

fn optimize_function(func: &mut Function) -> AegraphStats {
    let mut stats = AegraphStats::default();
    let mut seen_nodes: std::collections::HashSet<String> = std::collections::HashSet::new();
    opt_stmts(&mut func.body, &mut stats, &mut seen_nodes);
    stats.unique_enodes = seen_nodes.len();
    stats
}

fn opt_stmts(
    stmts: &mut [Stmt],
    stats: &mut AegraphStats,
    seen: &mut std::collections::HashSet<String>,
) {
    for stmt in stmts {
        match stmt {
            Stmt::Let { value, .. } | Stmt::AugAssign { value, .. } => {
                *value = opt_expr(value.clone(), stats, seen);
            }
            Stmt::IndexAssign { index, value, .. } => {
                *index = opt_expr(index.clone(), stats, seen);
                *value = opt_expr(value.clone(), stats, seen);
            }
            Stmt::Index2DAssign { row, col, value, .. } => {
                *row = opt_expr(row.clone(), stats, seen);
                *col = opt_expr(col.clone(), stats, seen);
                *value = opt_expr(value.clone(), stats, seen);
            }
            Stmt::Index3DAssign { i0, i1, i2, value, .. } => {
                *i0 = opt_expr(i0.clone(), stats, seen);
                *i1 = opt_expr(i1.clone(), stats, seen);
                *i2 = opt_expr(i2.clone(), stats, seen);
                *value = opt_expr(value.clone(), stats, seen);
            }
            Stmt::ForRange { start, end, body, .. } => {
                *start = opt_expr(start.clone(), stats, seen);
                *end = opt_expr(end.clone(), stats, seen);
                opt_stmts(body, stats, seen);
            }
            Stmt::While { cond, body, .. } => {
                *cond = opt_expr(cond.clone(), stats, seen);
                opt_stmts(body, stats, seen);
            }
            Stmt::If { cond, then_body, else_body, .. } => {
                *cond = opt_expr(cond.clone(), stats, seen);
                opt_stmts(then_body, stats, seen);
                opt_stmts(else_body, stats, seen);
            }
            Stmt::Return(Some(e), _) => {
                *e = opt_expr(e.clone(), stats, seen);
            }
            Stmt::ReturnTuple(es, _) => {
                for e in es.iter_mut() {
                    *e = opt_expr(e.clone(), stats, seen);
                }
            }
            _ => {}
        }
    }
}

fn opt_expr(
    expr: Expr,
    stats: &mut AegraphStats,
    seen: &mut std::collections::HashSet<String>,
) -> Expr {
    let rewritten = match expr {
        Expr::Index { buf, index, span } => Expr::Index {
            buf,
            index: Box::new(opt_expr(*index, stats, seen)),
            span,
        },
        Expr::Index2D { buf, row, col, span } => Expr::Index2D {
            buf,
            row: Box::new(opt_expr(*row, stats, seen)),
            col: Box::new(opt_expr(*col, stats, seen)),
            span,
        },
        Expr::Index3D { buf, i0, i1, i2, span } => Expr::Index3D {
            buf,
            i0: Box::new(opt_expr(*i0, stats, seen)),
            i1: Box::new(opt_expr(*i1, stats, seen)),
            i2: Box::new(opt_expr(*i2, stats, seen)),
            span,
        },
        Expr::UnaryOp { op, expr: inner, span } => {
            let opt_inner = opt_expr(*inner, stats, seen);
            match (op, &opt_inner) {
                (crate::pyvir::UnaryOp::Neg, Expr::Int(v, _)) => {
                    if let Some(neg) = v.checked_neg() {
                        stats.record("INT_CONST_FOLD");
                        Expr::Int(neg, span)
                    } else {
                        Expr::UnaryOp { op, expr: Box::new(opt_inner), span }
                    }
                }
                _ => Expr::UnaryOp { op, expr: Box::new(opt_inner), span },
            }
        }
        Expr::Call { name, args, span } => Expr::Call {
            name,
            args: args.into_iter().map(|a| opt_expr(a, stats, seen)).collect(),
            span,
        },
        Expr::BinOp { op, lhs, rhs, span } => {
            let l = opt_expr(*lhs, stats, seen);
            let r = opt_expr(*rhs, stats, seen);
            match (op, &l, &r) {
                // Exact integer constant folding (overflow-checked)
                (BinOp::Add, Expr::Int(a, _), Expr::Int(b, _)) => {
                    if let Some(v) = a.checked_add(*b) {
                        stats.record("INT_CONST_FOLD");
                        Expr::Int(v, span)
                    } else {
                        Expr::BinOp { op, lhs: Box::new(l), rhs: Box::new(r), span }
                    }
                }
                (BinOp::Sub, Expr::Int(a, _), Expr::Int(b, _)) => {
                    if let Some(v) = a.checked_sub(*b) {
                        stats.record("INT_CONST_FOLD");
                        Expr::Int(v, span)
                    } else {
                        Expr::BinOp { op, lhs: Box::new(l), rhs: Box::new(r), span }
                    }
                }
                (BinOp::Mul, Expr::Int(a, _), Expr::Int(b, _)) => {
                    if let Some(v) = a.checked_mul(*b) {
                        stats.record("INT_CONST_FOLD");
                        Expr::Int(v, span)
                    } else {
                        Expr::BinOp { op, lhs: Box::new(l), rhs: Box::new(r), span }
                    }
                }
                // Non-negative integer floor div & mod (identical across Python/Rust/VM)
                (BinOp::FloorDiv, Expr::Int(a, _), Expr::Int(b, _)) if *a >= 0 && *b > 0 => {
                    stats.record("INT_CONST_FOLD");
                    Expr::Int(a / b, span)
                }
                (BinOp::Mod, Expr::Int(a, _), Expr::Int(b, _)) if *a >= 0 && *b > 0 => {
                    stats.record("INT_CONST_FOLD");
                    Expr::Int(a % b, span)
                }
                // Exact bitwise constant folding
                (BinOp::BitAnd, Expr::Int(a, _), Expr::Int(b, _)) => {
                    stats.record("INT_CONST_FOLD");
                    Expr::Int(a & b, span)
                }
                (BinOp::BitOr, Expr::Int(a, _), Expr::Int(b, _)) => {
                    stats.record("INT_CONST_FOLD");
                    Expr::Int(a | b, span)
                }
                (BinOp::BitXor, Expr::Int(a, _), Expr::Int(b, _)) => {
                    stats.record("INT_CONST_FOLD");
                    Expr::Int(a ^ b, span)
                }
                // Non-overflowing shift constant folding on non-negative integers
                (BinOp::Shl, Expr::Int(a, _), Expr::Int(b, _))
                    if *a >= 0 && (0..63).contains(b) =>
                {
                    let shifted = a << b;
                    if shifted >= 0 && (shifted >> b) == *a {
                        stats.record("INT_CONST_FOLD");
                        Expr::Int(shifted, span)
                    } else {
                        Expr::BinOp { op, lhs: Box::new(l), rhs: Box::new(r), span }
                    }
                }
                (BinOp::Shr, Expr::Int(a, _), Expr::Int(b, _))
                    if *a >= 0 && (0..64).contains(b) =>
                {
                    stats.record("INT_CONST_FOLD");
                    Expr::Int(a >> b, span)
                }
                // Integer algebraic identities
                (BinOp::Add, _, Expr::Int(0, _)) => {
                    stats.record("INT_ADD_ZERO");
                    l
                }
                (BinOp::Add, Expr::Int(0, _), _) => {
                    stats.record("INT_ADD_ZERO");
                    r
                }
                (BinOp::Sub, _, Expr::Int(0, _)) => {
                    stats.record("INT_SUB_ZERO");
                    l
                }
                (BinOp::Mul, _, Expr::Int(1, _)) => {
                    stats.record("INT_MUL_ONE");
                    l
                }
                (BinOp::Mul, Expr::Int(1, _), _) => {
                    stats.record("INT_MUL_ONE");
                    r
                }
                // IEEE-754 100% bit-exact power-of-2 division -> reciprocal multiplication!
                (BinOp::Div, _, Expr::Float(c, _)) if is_exact_ieee_pow2(*c) => {
                    stats.record("FP_POW2_DIV_TO_MUL");
                    Expr::BinOp {
                        op: BinOp::Mul,
                        lhs: Box::new(l),
                        rhs: Box::new(Expr::Float(1.0 / *c, span)),
                        span,
                    }
                }
                // IEEE-754 100% bit-exact `* 2.0` -> `x + x` (when `l` is a cheap Var)
                (BinOp::Mul, Expr::Var(_, _), Expr::Float(c, _)) if *c == 2.0 => {
                    stats.record("FP_MUL_TWO_TO_ADD");
                    Expr::BinOp {
                        op: BinOp::Add,
                        lhs: Box::new(l.clone()),
                        rhs: Box::new(l),
                        span,
                    }
                }
                _ => Expr::BinOp {
                    op,
                    lhs: Box::new(l),
                    rhs: Box::new(r),
                    span,
                },
            }
        }
        other => other,
    };

    let key = rewritten.format_canonical();
    if !seen.insert(key) && is_compound_enode(&rewritten) {
        stats.record("CSE_HASHCONS");
    }
    rewritten
}

/// True for non-leaf e-nodes whose canonical repetition is meaningful for `CSE_HASHCONS`.
fn is_compound_enode(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::BinOp { .. }
            | Expr::UnaryOp { .. }
            | Expr::Call { .. }
            | Expr::Index { .. }
            | Expr::Index2D { .. }
            | Expr::Index3D { .. }
    )
}

/// True iff `c` is a finite non-zero normal power of two (`2^k`, `-120 <= k <= 120`),
/// guaranteeing `1.0 / c` is exact and `x / c == x * (1.0 / c)` bit-for-bit in BOTH
/// IEEE-754 binary32 (`f32`) and binary64 (`f64`).
fn is_exact_ieee_pow2(c: f64) -> bool {
    if !c.is_finite() || c == 0.0 {
        return false;
    }
    let bits = c.abs().to_bits();
    let frac = bits & ((1u64 << 52) - 1);
    let exp = ((bits >> 52) & 0x7FF) as i32 - 1023;
    frac == 0 && (-120..=120).contains(&exp) && exp != 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend::parse_python_module;

    #[test]
    fn rewrites_exact_int_and_ieee_pow2_identities() {
        let src = r#"
@verified
def scale_half(x: Slice[f64], out: MutSlice[f64]) -> f64:
    requires(len(x) >= 1)
    requires(len(out) == len(x))
    n: i64 = len(x) + 0
    for i in range(0, n):
        s: f64 = x[i]
        v: f64 = s * 2.0
        out[i] = v / 4.0
    return out[0]
"#;
        let mut m = parse_python_module("ae_test", src).unwrap();
        let stats = optimize_module(&mut m);
        let st = &stats["scale_half"];
        assert_eq!(st.rule_counts.get("INT_ADD_ZERO"), Some(&1));
        assert_eq!(st.rule_counts.get("FP_MUL_TWO_TO_ADD"), Some(&1));
        assert_eq!(st.rule_counts.get("FP_POW2_DIV_TO_MUL"), Some(&1));
    }

    #[test]
    fn folds_exact_int_ops_and_guards_unsafe_cases() {
        let src = r#"
@verified
def int_folds(x: i64) -> i64:
    a: i64 = (7 // 2) + (7 % 2)
    b: i64 = (6 & 3) | (1 ^ 2)
    c: i64 = (3 << 2) + (16 >> 2)
    d: i64 = -(5)
    e: i64 = 1 // 0
    return a + b + c + d + e + x
"#;
        let mut m = parse_python_module("ae_int_fold", src).unwrap();
        let stats = optimize_module(&mut m);
        let st = &stats["int_folds"];
        // `-(5)` may parse directly as literal `Int(-5)`, so the 9 binary folds are:
        // (7//2), (7%2), +, (6&3), (1^2), |, (3<<2), (16>>2), +.
        assert_eq!(st.rule_counts.get("INT_CONST_FOLD"), Some(&9));
        // 1 // 0 must remain unfolded (no division by zero at compile time)
        let body = &m.functions[0].body;
        let e_stmt = body.iter().find_map(|s| match s {
            Stmt::Let { name, value, .. } if name == "e" => Some(value),
            _ => None,
        });
        assert!(matches!(e_stmt, Some(Expr::BinOp { op: BinOp::FloorDiv, .. })));
    }

    #[test]
    fn rewrites_nested_identities_and_tracks_cse_hashcons() {
        let src = r#"
@verified
def nested_and_cse(x: Slice[f64], out: MutSlice[f64]) -> f64:
    requires(len(x) >= 1)
    requires(len(out) == len(x))
    n: i64 = ((len(x) + (2 - 2)) * 1) - 0
    for i in range(0, n):
        a: f64 = x[i] / 2.0
        b: f64 = x[i] / 2.0
        c: f64 = x[i] / 3.0
        out[i] = a + b + c
    return out[0]
"#;
        let mut m = parse_python_module("ae_nested_cse", src).unwrap();
        let stats = optimize_module(&mut m);
        let st = &stats["nested_and_cse"];
        assert_eq!(st.rule_counts.get("INT_CONST_FOLD"), Some(&1));
        assert_eq!(st.rule_counts.get("INT_ADD_ZERO"), Some(&1));
        assert_eq!(st.rule_counts.get("INT_MUL_ONE"), Some(&1));
        assert_eq!(st.rule_counts.get("INT_SUB_ZERO"), Some(&1));
        // Only x[i] / 2.0 is rewritten; x[i] / 3.0 must NOT be rewritten
        assert_eq!(st.rule_counts.get("FP_POW2_DIV_TO_MUL"), Some(&2));
        // Duplicate x[i] (2 hits) and duplicate (x[i] * 0.5) (1 hit) -> CSE_HASHCONS >= 3
        assert!(st.rule_counts.get("CSE_HASHCONS").copied().unwrap_or(0) >= 3);
    }
}
