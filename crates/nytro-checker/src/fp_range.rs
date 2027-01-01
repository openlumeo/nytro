//! Checks all `ensures` clauses, and proves those about floats.
//!
//! Float range analysis behind `RULE FP_FINITE`, `POST_F64`, `DIV_NONZERO_F64` and `LOG_DOMAIN_F64`.
//!
//! Integer clauses are proved by `int_range`. A clause that neither analysis can prove is an error.
//! This analysis runs first and tells `int_range` what each float cast to an integer can hold (`Casts`).
//!
//! This is the only source of facts about floats: the compiler asks it for proofs and error messages,
//! and the checker repeats it. It walks canonical PyVIR with an interval and a may-be-NaN flag per
//! variable and buffer.
//!
//! Rules that carry the soundness argument:
//! - Endpoints are computed in `f64` and rounded to the operation's type. For `+ - * / sqrt` on `f32`
//!   that equals the directly rounded result, and rounding is monotone, so endpoints bound every value.
//! - Results within 0.1% of the type's maximum count as overflow unless the exact value cannot exceed
//!   it. This covers FMA contraction and approximate GPU division.
//! - A contracted product is used unrounded, so product ranges include the exact value too.
//! - Operands of `/`, `sqrt` and `log` may be NaN: the result is then NaN, which no postcondition
//!   accepts. Every other value must lie in the domain.
//! - A loop invariant is found by joining iterations, then widening whatever still grows. A sum
//!   `s = s + e` over `n` iterations satisfies `|s| <= |s0| + 2 n |e|`, because rounding to nearest
//!   never moves `s + e` further than `|e|` (`s` itself is a candidate).
//! - GPUs may flush subnormal `f32` values to zero, so `f32` divisors and `log` arguments must be normal.

use std::collections::{HashMap, HashSet};

use crate::CheckError;
use crate::int_range::{self, IntReport, IntResult, type_range};
use crate::pyvir_audit::{VElem, VExpr, VFn, VStmt, VTy, float_binop_vty, parse_pyvir_module};

/// The weakest sign witness that holds for every operand of one kind in a statement, or the operand
/// that has none.
pub type Domain = Result<&'static str, String>;

/// The weakest witnesses for operands of `/`, `sqrt` and `log`.
const WEAKEST: [&str; 3] = ["NONZERO", "NON_NEG", "STRICT_POS_OR_NAN"];

/// A postcondition at one `return`.
#[derive(Clone, Debug)]
pub struct Post {
    /// `POST_F64` or `POST_INT`.
    pub rule: &'static str,
    /// Position among the `and`-separated parts of all `ensures` clauses.
    pub clause: usize,
    /// Position in the returned tuple.
    pub value: usize,
    /// Operands of the rule, or why there is no proof.
    pub witness: Result<String, String>,
}

/// Result for one PyVIR statement. Reports are listed in pre-order, one per statement. Code that cannot
/// run has the weakest witnesses and no posts.
#[derive(Clone, Debug)]
pub struct StmtReport {
    pub line: usize,
    /// For `if`: the condition may compare a NaN, so its negation proves nothing.
    pub cond_may_be_nan: bool,
    /// Divisors of `/`: `STRICT_POS`, `STRICT_NEG` or `NONZERO` (which may be NaN).
    pub divisors: Domain,
    /// Arguments of `sqrt`: `NON_NEG`, may be NaN.
    pub sqrt_args: Domain,
    /// Arguments of `log`: `STRICT_POS`, or `STRICT_POS_OR_NAN`.
    pub log_args: Domain,
    /// For `s += e`: `e` is not negative, but may be NaN.
    pub addend_nonneg: bool,
    pub posts: Vec<Post>,
    /// Written (`0`) or returned (tuple index) values not proved finite, with the reason.
    pub non_finite: Vec<(usize, String)>,
    /// Integer obligations, and whether the statement can run.
    pub ints: IntReport,
}

/// Result for one function.
#[derive(Clone, Debug, Default)]
pub struct FnReport {
    pub stmts: Vec<StmtReport>,
    /// `ensures` clauses that no statement checks: their position and the reason.
    pub unchecked: Vec<(usize, String)>,
    /// The preconditions contradict each other.
    pub vacuous: bool,
    /// The first statement that gives a name a second meaning, and why that is not allowed.
    pub reused: Option<(usize, String)>,
}

/// Analyzes every function in canonical PyVIR.
pub fn analyze_pyvir(text: &str) -> Result<HashMap<String, FnReport>, CheckError> {
    Ok(parse_pyvir_module(text)?.iter().map(|f| (f.name.clone(), analyze_fn(f, true))).collect())
}

/// With `vcs`, integer obligations also carry their SMT problems.
pub(crate) fn analyze_fn(f: &VFn, vcs: bool) -> FnReport {
    let mut a = Analyzer { func: Some(f), types: f.params.iter().cloned().collect(), recording: true, entry: true, ..Default::default() };
    a.number(&f.body);
    while a.find_products(&f.body) {}
    let mut st = State::default();
    for (name, ty) in &f.params {
        st.vars.insert(name.clone(), a.top(ty.elem().map(elem_ty).unwrap_or(*ty)));
    }
    // Equalities between lengths propagate in both directions, so a few rounds reach chains of them.
    for _ in 0..3 {
        for (req, _) in f.requires.iter().filter(|(r, _)| checked_at_entry(r)) {
            a.refine(&mut st, req, true);
        }
    }
    a.entry = false;
    let fp_end = a.block(&f.body, st).is_some();
    let IntResult { reports: ints, posts, end_reachable, vacuous } = int_range::analyze(f, vcs, &a.casts);
    for (r, ints) in a.reports.iter_mut().zip(ints) {
        r.ints = ints;
        // No entry for this line means that it cannot run.
        match posts.get(&r.line) {
            Some(found) => r.posts.iter_mut().filter(|p| p.rule == "POST_INT").for_each(|p| *p = found.iter().find(|q| q.clause == p.clause).unwrap_or(p).clone()),
            None => r.posts.retain(|p| p.rule != "POST_INT"),
        }
    }
    let falls_through = fp_end && end_reachable;
    FnReport { stmts: a.reports, unchecked: unchecked_clauses(f, falls_through), vacuous, reused: int_range::reused_name(f) }
}

/// Clauses that are not checked at every exit or at every write, so that nothing proves them.
fn unchecked_clauses(f: &VFn, falls_through: bool) -> Vec<(usize, String)> {
    let n = f.ret.len();
    let no_value = falls_through || returns_nothing(&f.body);
    let why = |e: &VExpr| {
        let about_result = || no_value.then(|| format!("`{}` can end without returning a value", f.name));
        match e {
            VExpr::Call { name, args } if name == "batch_invariant" => {
                (!matches!(&args[..], [VExpr::Var(_)])).then(|| "`batch_invariant` takes one buffer".to_string())
            }
            VExpr::Call { name, args } if name == "finite" => match &args[..] {
                [VExpr::Var(v)] if result_index(v, n).is_some() => about_result(),
                [VExpr::Var(v)] if f.params.iter().any(|(p, t)| p == v && t.is_mut_slice() && t.elem().is_some_and(|x| elem_ty(x).is_float())) => None,
                _ => Some("`finite` can only promise something about a returned value or a writable float buffer".to_string()),
            },
            VExpr::BinOp { op, .. } if flip(op).is_some() && !int_range::results_in(&name_results(e, n), n).is_empty() => about_result(),
            _ => Some(unsupported()),
        }
    };
    f.ensures.iter().flat_map(|(e, _)| conjuncts(e)).enumerate().filter_map(|(i, e)| why(e).map(|w| (i, w))).collect()
}

fn unsupported() -> String {
    "this form of postcondition is not supported".into()
}

/// True if `stmts` contain a `return` without a value.
fn returns_nothing(stmts: &[VStmt]) -> bool {
    stmts.iter().any(|s| match s {
        VStmt::Return { value, .. } => value.is_none(),
        VStmt::ForRange { body, .. } | VStmt::While { body, .. } => returns_nothing(body),
        VStmt::If { then_body, else_body, .. } => returns_nothing(then_body) || returns_nothing(else_body),
        _ => false,
    })
}

const TWO_63: f64 = 9223372036854775808.0;
const INT_TOP: R = R { lo: -TWO_63, hi: 2.0 * TWO_63, nan: false };
/// Up to here every integer is an `f64`, and so are sums and differences with 1.
const EXACT: f64 = 9e15;
const MAX_LEN: f64 = int_range::MAX_DIM as f64;
/// `exp` is accepted up to here on every backend, including those that evaluate it in `f32`.
const EXP_MAX_ARG: f64 = 80.0;
const F32_MIN_NORMAL: f64 = 1.2e-38;

/// All non-NaN values lie in `[lo, hi]` (infinities included); `nan` tells whether NaN is possible.
#[derive(Clone, Copy, Debug, PartialEq)]
struct R {
    lo: f64,
    hi: f64,
    nan: bool,
}

impl R {
    const TOP: R = R { lo: f64::NEG_INFINITY, hi: f64::INFINITY, nan: true };

    fn of(lo: f64, hi: f64) -> R {
        R { lo, hi, nan: false }
    }
    fn join(self, o: R) -> R {
        R { lo: self.lo.min(o.lo), hi: self.hi.max(o.hi), nan: self.nan || o.nan }
    }
    fn meet(self, o: R) -> R {
        R { lo: self.lo.max(o.lo), hi: self.hi.min(o.hi), nan: self.nan && o.nan }
    }
    fn within(self, o: R) -> bool {
        self.lo >= o.lo && self.hi <= o.hi && (o.nan || !self.nan)
    }
    fn finite(self) -> bool {
        !self.nan && self.lo.is_finite() && self.hi.is_finite()
    }
    fn mag(self) -> f64 {
        self.lo.abs().max(self.hi.abs())
    }
    fn has_zero(self) -> bool {
        self.lo <= 0.0 && self.hi >= 0.0
    }
    fn neg(self) -> R {
        R { lo: -self.hi, hi: -self.lo, nan: self.nan }
    }
    /// Smallest interval around the four endpoint combinations of a function monotone in each argument.
    fn corners(self, o: R, nan: bool, f: impl Fn(f64, f64) -> f64) -> R {
        let c = [f(self.lo, o.lo), f(self.lo, o.hi), f(self.hi, o.lo), f(self.hi, o.hi)];
        R { lo: c.iter().copied().fold(f64::INFINITY, f64::min), hi: c.iter().copied().fold(f64::NEG_INFINITY, f64::max), nan }
    }
    /// Counts results that reach past 99.9% of `max` as overflow.
    fn guard(mut self, max: f64) -> R {
        if self.hi > max * 0.999 {
            self.hi = f64::INFINITY;
        }
        if self.lo < -max * 0.999 {
            self.lo = f64::NEG_INFINITY;
        }
        self
    }
}

/// What `int_range` needs to know about casts from floats to integers.
#[derive(Default)]
pub(crate) struct Casts {
    /// `x op e` of `x op= e`, or the element that is written. Both analyses use these copies, so that the
    /// same address means the same expression.
    pub(crate) whole: HashMap<*const VStmt, VExpr>,
    /// Every value that the operand of a cast can have, by the address of the cast.
    operands: HashMap<*const VExpr, R>,
    /// Statements that can run as far as this analysis knows.
    seen: HashSet<*const VStmt>,
}

impl Casts {
    fn collect(&mut self, stmts: &[VStmt]) {
        for s in stmts {
            match s {
                VStmt::AugAssign { name, op, value, .. } => {
                    self.whole.insert(s, VExpr::BinOp { op: op.clone(), lhs: Box::new(VExpr::Var(name.clone())), rhs: Box::new(value.clone()) });
                }
                VStmt::IndexAssign { .. } | VStmt::Index2DAssign { .. } | VStmt::Index3DAssign { .. } => {
                    self.whole.insert(s, write_target(s));
                }
                VStmt::ForRange { body, .. } | VStmt::While { body, .. } => self.collect(body),
                VStmt::If { then_body, else_body, .. } => {
                    self.collect(then_body);
                    self.collect(else_body);
                }
                _ => {}
            }
        }
    }

    /// The results of the cast `e` to `ty`, if C defines all of them.
    pub(crate) fn proved(&self, e: &VExpr, ty: VTy) -> Option<(i128, i128)> {
        truncated(*self.operands.get(&(e as *const VExpr))?, ty)
    }

    /// True if this analysis has shown that `s` never runs.
    pub(crate) fn dead(&self, s: &VStmt) -> bool {
        !self.seen.contains(&(s as *const VStmt))
    }

    pub(crate) fn may_be_nan(&self, e: &VExpr) -> bool {
        self.operands.get(&(e as *const VExpr)).is_none_or(|r| r.nan)
    }

    pub(crate) fn show_operand(&self, e: &VExpr) -> String {
        self.operands.get(&(e as *const VExpr)).map_or("unknown".into(), |r| show_range(*r))
    }
}

/// Converts `r` to the integer type `ty`: drops the fraction, as C does. `None` if that may be undefined,
/// which C11 6.3.1.4 says for NaN and for every value whose integral part `ty` cannot hold.
fn truncated(r: R, ty: VTy) -> Option<(i128, i128)> {
    if !r.finite() {
        return None;
    }
    // Exact below 2^127, and saturated, so outside every type, above that.
    let (lo, hi) = (r.lo.trunc() as i128, r.hi.trunc() as i128);
    let (min, max) = type_range(ty);
    (min <= lo && lo <= hi && hi <= max).then_some((lo, hi))
}

/// True for the calls that convert a float to an integer type by value.
pub(crate) fn int_cast(name: &str) -> Option<VTy> {
    // `f32_to_u32` reads the bits of its argument.
    cast_ty(name).filter(|t| !t.is_float() && name != "f32_to_u32")
}

#[derive(Clone, Default)]
struct State {
    /// Scalars, buffer elements (by buffer name) and lengths (by `dim_key`).
    vars: HashMap<String, R>,
    /// `(a, b)`: `a <= b` holds because `b = max(a, _)`.
    le: HashSet<(String, String)>,
}

impl State {
    fn join(mut self, o: &State) -> State {
        self.vars.retain(|k, _| o.vars.contains_key(k));
        for (k, r) in self.vars.iter_mut() {
            *r = r.join(o.vars[k]);
        }
        self.le.retain(|p| o.le.contains(p));
        self
    }
}

fn join_opt(a: Option<State>, b: Option<State>) -> Option<State> {
    match (a, b) {
        (Some(a), Some(b)) => Some(a.join(&b)),
        (a, b) => a.or(b),
    }
}

/// How one loop iteration changes a variable: it is either reset to a bounded value or grows by `v = v + e`.
#[derive(Clone, Copy)]
struct Delta {
    bounded: bool,
    /// Values assigned by resets.
    reset: Option<R>,
    neg: f64,
    pos: f64,
    /// Number of `v * a` steps with `|a| <= 1`.
    scalings: f64,
}

/// Collects `Delta`s for one enclosing loop. `inner` lists the loops entered below it: their iteration
/// count and the buffers in which each iteration touches its own elements.
#[derive(Clone, Default)]
struct Frame {
    inner: Vec<(f64, HashSet<String>)>,
    deltas: HashMap<String, Delta>,
}

#[derive(Default)]
struct Analyzer<'f> {
    func: Option<&'f VFn>,
    types: HashMap<String, VTy>,
    casts: Casts,
    /// True while reading preconditions. The wrapper leaves casts out of them.
    entry: bool,
    reports: Vec<StmtReport>,
    ids: HashMap<*const VStmt, usize>,
    /// Variables assigned from a product. Contraction may fuse `x * y - m`, so `x * y <= m` gives no sign.
    products: HashSet<String>,
    /// Why each scalar was last assigned a value that may not be finite.
    origins: HashMap<String, String>,
    /// False while a loop is still searching for its invariant.
    recording: bool,
    frames: Vec<Frame>,
    /// States at `break` and `continue` of each enclosing loop.
    jumps: Vec<(Option<State>, Option<State>)>,
}

impl Analyzer<'_> {
    fn number(&mut self, stmts: &[VStmt]) {
        self.casts.collect(stmts);
        self.number_block(stmts);
    }

    fn number_block(&mut self, stmts: &[VStmt]) {
        for s in stmts {
            self.ids.insert(s as *const VStmt, self.reports.len());
            self.reports.push(StmtReport {
                line: stmt_line(s),
                cond_may_be_nan: false,
                divisors: Ok(WEAKEST[0]),
                sqrt_args: Ok(WEAKEST[1]),
                log_args: Ok(WEAKEST[2]),
                addend_nonneg: false,
                posts: Vec::new(),
                non_finite: Vec::new(),
                ints: IntReport::default(),
            });
            match s {
                VStmt::ForRange { body, .. } | VStmt::While { body, .. } => self.number_block(body),
                VStmt::If { then_body, else_body, .. } => {
                    self.number_block(then_body);
                    self.number_block(else_body);
                }
                _ => {}
            }
        }
    }

    /// Adds variables assigned from products or from copies of them. Returns whether any was new.
    fn find_products(&mut self, stmts: &[VStmt]) -> bool {
        let mut new = false;
        for s in stmts {
            new |= match s {
                VStmt::Let { name, value, .. } if self.is_product(value) => self.products.insert(name.clone()),
                VStmt::AugAssign { name, op, .. } if op == "*" => self.products.insert(name.clone()),
                VStmt::ForRange { body, .. } | VStmt::While { body, .. } => self.find_products(body),
                VStmt::If { then_body, else_body, .. } => self.find_products(then_body) | self.find_products(else_body),
                _ => false,
            };
        }
        new
    }

    /// True if `e` is a product, or passes one through a copy, negation or call.
    fn is_product(&self, e: &VExpr) -> bool {
        match e {
            VExpr::Var(v) => self.products.contains(v),
            VExpr::BinOp { op, .. } => op == "*",
            VExpr::UnaryNeg(x) => self.is_product(x),
            VExpr::Call { args, .. } => args.iter().any(|x| self.is_product(x)),
            _ => false,
        }
    }

    // ---------------------------------------------------------------- types

    fn fmax(&self, ty: VTy) -> f64 {
        match ty {
            VTy::F64 => f64::MAX,
            VTy::F16 => 65504.0,
            VTy::BF16 => 3.3895313892515355e38,
            _ => f32::MAX as f64,
        }
    }

    /// Every value a variable of type `ty` can hold.
    fn top(&self, ty: VTy) -> R {
        match ty {
            VTy::I32 => R::of(i32::MIN as f64, i32::MAX as f64),
            VTy::I16 => R::of(-32768.0, 32767.0),
            VTy::I8 => R::of(-128.0, 127.0),
            VTy::U32 => R::of(0.0, u32::MAX as f64),
            VTy::U16 => R::of(0.0, 65535.0),
            VTy::U8 => R::of(0.0, 255.0),
            VTy::Bool => R::of(0.0, 1.0),
            VTy::I64 => R::of(-TWO_63, TWO_63),
            VTy::U64 => R::of(0.0, 2.0 * TWO_63),
            _ => R::TOP,
        }
    }

    /// Converts to `ty`: rounds floats, and gives up on integers that leave the type.
    fn fit(&self, ty: VTy, r: R) -> R {
        if !ty.is_float() {
            let top = self.top(ty);
            return if r.within(top) { r } else { top };
        }
        let max = self.fmax(ty);
        let (lo, hi) = match ty {
            VTy::F64 => (r.lo, r.hi),
            VTy::F16 | VTy::BF16 => {
                let pad = if ty == VTy::F16 { 1.0 / 1024.0 } else { 1.0 / 128.0 };
                // Half a step above the largest finite value rounds to infinity.
                let over = max * (1.0 + pad / 4.0);
                let out = |x: f64| if x.abs() >= over { x * f64::INFINITY } else { (x * (1.0 + pad)).clamp(-max, max) };
                // Moving an endpoint towards zero must not lose values, so pad outwards only. Values
                // below the smallest normal number may round to zero.
                let tiny = if ty == VTy::F16 { 6.2e-5 } else { F32_MIN_NORMAL };
                let inner = |x: f64| if x.abs() < tiny { 0.0 } else { x * (1.0 - pad) };
                (if r.lo < 0.0 { out(r.lo) } else { inner(r.lo) }, if r.hi > 0.0 { out(r.hi) } else { inner(r.hi) })
            }
            _ => {
                // Outwards, so that the range also covers a contracted operand before rounding.
                let out = |x: f64, up: bool| {
                    let y = x as f32 as f64;
                    let wide = if y.is_finite() && if up { y < x } else { y > x } { step32(y, up) } else { y };
                    if wide.is_finite() { wide } else { y }
                };
                (out(r.lo, false), out(r.hi, true))
            }
        };
        R { lo, hi, nan: r.nan }
    }

    /// Like `fit`, for a value of type `from`. The top of the `i64` range is rounded to 2^63, which is a
    /// possible `u64` but wraps in `i64`.
    fn convert(&self, from: VTy, ty: VTy, r: R) -> R {
        if (from == VTy::U64 && ty == VTy::I64 && r.hi >= TWO_63) || (from.is_float() && !ty.is_float()) { self.top(ty) } else { self.fit(ty, r) }
    }

    fn var(&self, st: &State, name: &str) -> R {
        st.vars.get(name).copied().unwrap_or_else(|| match self.types.get(name) {
            Some(t) => self.top(t.elem().map(elem_ty).unwrap_or(*t)),
            None => R::TOP,
        })
    }

    // ---------------------------------------------------------------- expressions

    fn eval(&self, st: &State, e: &VExpr) -> (VTy, R) {
        if let Some(key) = dim_key(e) {
            return (VTy::I64, st.vars.get(&key).copied().unwrap_or(R::of(0.0, MAX_LEN)));
        }
        match e {
            VExpr::Int(v) => (VTy::I64, R::of(*v as f64, *v as f64)),
            VExpr::Float(v) if v.is_finite() => (VTy::F64, R::of(*v, *v)),
            VExpr::Bool(_) => (VTy::Bool, R::of(0.0, 1.0)),
            VExpr::Var(v) => (self.types.get(v).copied().unwrap_or(VTy::F64), self.var(st, v)),
            VExpr::Index { buf, .. } | VExpr::Index2D { buf, .. } | VExpr::Index3D { buf, .. } => {
                let ty = self.types.get(buf).and_then(|t| t.elem()).map(elem_ty).unwrap_or(VTy::F64);
                (ty, self.var(st, buf))
            }
            VExpr::UnaryNeg(x) => {
                let (t, r) = self.eval(st, x);
                (t, if t.is_float() { r.neg() } else { self.fit(VTy::I64, r.neg()) })
            }
            VExpr::BinOp { op, lhs, rhs } => {
                let ((lt, a), (rt, b)) = (self.eval(st, lhs), self.eval(st, rhs));
                if !matches!(op.as_str(), "+" | "-" | "*" | "/" | "//" | "%" | "<<" | ">>" | "&" | "|" | "^" | "**") {
                    return (VTy::Bool, R::of(0.0, 1.0));
                }
                if !(lt.is_float() || rt.is_float()) {
                    // Unsigned operands may wrap, so their results must stay inside the operand type.
                    let r = int_op(op, a, b);
                    let fits = [lt, rt].iter().all(|t| r.within(self.top(if self.top(*t).lo == 0.0 { *t } else { VTy::I64 })));
                    return (if lt == VTy::U64 || rt == VTy::U64 { VTy::U64 } else { VTy::I64 }, if fits { r } else { INT_TOP });
                }
                let ty = float_binop_vty(lt, rt, lhs, rhs);
                // A product at the largest finite value may be larger before rounding, which a sum can see.
                let side = |e: &VExpr, r: R| {
                    let r = self.fit(ty, r);
                    let max = self.fmax(ty);
                    if (op != "+" && op != "-") || !self.is_product(e) { r } else {
                        R { lo: if r.lo <= -max { f64::NEG_INFINITY } else { r.lo }, hi: if r.hi >= max { f64::INFINITY } else { r.hi }, nan: r.nan }
                    }
                };
                let (a, b) = (side(lhs, a), side(rhs, b));
                let mut r = self.fit(ty, self.float_op(ty, op, a, b, lhs == rhs && (op == "*" || !self.is_product(lhs))));
                if let (true, VExpr::Var(x), VExpr::Var(m)) = (op == "-", lhs.as_ref(), rhs.as_ref()) {
                    if (x == m && !self.products.contains(x)) || st.le.contains(&(x.clone(), m.clone())) {
                        r.hi = r.hi.min(0.0);
                    }
                }
                (ty, r)
            }
            VExpr::Call { name, args } => self.call(st, name, args),
            _ => (VTy::F64, R::TOP),
        }
    }

    fn float_op(&self, ty: VTy, op: &str, a: R, b: R, same: bool) -> R {
        let max = self.fmax(ty);
        let nan = a.nan || b.nan;
        match op {
            "-" if !same => self.float_op(ty, "+", a, b.neg(), false),
            "+" => {
                let nan = nan || (a.hi == f64::INFINITY && b.lo == f64::NEG_INFINITY) || (a.lo == f64::NEG_INFINITY && b.hi == f64::INFINITY);
                let or = |x: f64, d: f64| if x.is_nan() { d } else { x };
                let r = R { lo: or(a.lo + b.lo, f64::NEG_INFINITY), hi: or(a.hi + b.hi, f64::INFINITY), nan };
                // A term too small to matter cannot push a contracted product over the limit.
                if a.mag().min(b.mag()) > max * 2f64.powi(-30) { r.guard(max) } else { r }
            }
            "-" => R { lo: 0.0, hi: 0.0, nan: nan || !a.finite() },
            "*" => {
                let nan = nan || (!same && ((a.has_zero() && b.mag().is_infinite()) || (b.has_zero() && a.mag().is_infinite())));
                let mul = |x: f64, y: f64, up: bool| {
                    let p = x * y;
                    let rest = x.mul_add(y, -p);
                    if x == 0.0 || y == 0.0 { 0.0 } else if p.is_finite() && if up { rest > 0.0 } else { rest < 0.0 } { step64(p, up) } else { p }
                };
                let mut r = R { lo: a.corners(b, nan, |x, y| mul(x, y, false)).lo, ..a.corners(b, nan, |x, y| mul(x, y, true)) };
                if same {
                    let m = a.lo.abs().min(a.hi.abs());
                    r.lo = if a.has_zero() { 0.0 } else { mul(m, m, false) };
                }
                if a.mag() <= 1.0 || b.mag() <= 1.0 { r } else { r.guard(max) }
            }
            // A contracted divisor can be half as large, hence the halved limit.
            "/" if b.lo.max(-b.hi) >= if ty == VTy::F64 { f64::from_bits(1) } else { F32_MIN_NORMAL } => {
                let nan = nan || (a.mag().is_infinite() && b.mag().is_infinite());
                a.corners(b, nan, |x, y| if y.is_infinite() && x.is_infinite() { x * y.signum() } else { x / y }).guard(max / 2.0)
            }
            _ => R::TOP,
        }
    }

    fn call(&self, st: &State, name: &str, args: &[VExpr]) -> (VTy, R) {
        let Some((t, a)) = args.first().map(|x| self.eval(st, x)) else { return (VTy::F64, R::TOP) };
        // Single-argument math runs in f32 for f32 and narrower inputs, else in f64.
        let ft = if matches!(t, VTy::F32 | VTy::F16 | VTy::BF16) { VTy::F32 } else { VTy::F64 };
        match name {
            "exp" => {
                let hi = if a.hi > EXP_MAX_ARG { f64::INFINITY } else if a.hi <= 0.0 { (a.hi.exp() * 1.001).min(1.0) } else { a.hi.exp() * 1.001 };
                let lo = a.lo.exp() * 0.999;
                (ft, self.fit(ft, R { lo: if lo < F32_MIN_NORMAL { 0.0 } else { lo }, hi, nan: a.nan }))
            }
            "log" => {
                // GPUs may flush subnormal inputs to zero.
                let zero = if ft == VTy::F32 { F32_MIN_NORMAL } else { 0.0 };
                let lo = if a.lo <= zero { f64::NEG_INFINITY } else { a.lo.ln() - 1e-3 };
                (ft, R { lo, hi: if a.hi <= 0.0 { 0.0 } else { a.hi.ln() + 1e-3 }, nan: a.nan || a.lo < 0.0 })
            }
            "sqrt" => {
                (ft, self.fit(ft, R { lo: a.lo.max(0.0).sqrt() * 0.999999, hi: a.hi.max(0.0).sqrt() * 1.000001, nan: a.nan || a.lo < 0.0 }))
            }
            "tanh" => (ft, R { lo: if a.lo >= 0.0 { 0.0 } else { -1.001 }, hi: if a.hi <= 0.0 { 0.0 } else { 1.001 }, nan: a.nan }),
            "sin" | "cos" => (ft, R { lo: -1.001, hi: 1.001, nan: !a.finite() }),
            "abs" => {
                let r = R { lo: if a.has_zero() { 0.0 } else { a.lo.abs().min(a.hi.abs()) }, hi: a.mag(), nan: a.nan };
                if t.is_float() { (if t == VTy::F64 { t } else { VTy::F32 }, r) } else { (VTy::I64, if a.lo <= -TWO_63 { INT_TOP } else { self.convert(t, VTy::I64, r) }) }
            }
            // With one NaN operand, scalar min/max return the other one, and vector or GPU code either.
            "min" | "max" if args.len() == 2 => {
                let (u, b) = self.eval(st, &args[1]);
                let float = t.is_float() || u.is_float();
                let ty = if float { float_binop_vty(t, u, &args[0], &args[1]) } else { VTy::I64 };
                let (a, b) = (self.convert(t, ty, a), self.convert(u, ty, b));
                let nan = a.nan || b.nan;
                let mut r = if name == "min" { R { lo: a.lo.min(b.lo), hi: a.hi.min(b.hi), nan } } else { R { lo: a.lo.max(b.lo), hi: a.hi.max(b.hi), nan } };
                if a.nan {
                    r = r.join(b);
                }
                if b.nan {
                    r = r.join(a);
                }
                (ty, r)
            }
            "fp8_e4m3_to_f32" => (VTy::F32, R { lo: -448.0, hi: 448.0, nan: true }),
            "u32_to_f32" => (VTy::F32, R::TOP),
            "isfinite" | "isnan" | "isinf" => (VTy::Bool, R::of(0.0, 1.0)),
            _ => match cast_ty(name) {
                Some(_) if self.entry => (t, a),
                Some(ty) => match int_cast(name).filter(|_| t.is_float()).and_then(|ty| truncated(a, ty)) {
                    Some((lo, hi)) => (ty, R::of(lo as f64, hi as f64)),
                    // A cast that is not proved can give any value of the target type.
                    None => (ty, self.convert(t, ty, a)),
                },
                // Shifting by zero keeps the sign.
                None if name == "ushr" => (VTy::I64, if a.lo >= 0.0 { R::of(0.0, a.hi.min(TWO_63)) } else { INT_TOP }),
                None if matches!(name, "popcount" | "ctz" | "bitrev") => (VTy::I64, R::of(0.0, 65536.0)),
                None => (VTy::F64, R::TOP),
            },
        }
    }

    /// Records the operands of casts to integers in `e`, for one state in which `s` evaluates it.
    fn note_casts(&mut self, st: &State, e: &VExpr) {
        let mut found = vec![];
        self.find_casts(st, e, &mut found);
        for (e, r) in found {
            self.casts.operands.entry(e).and_modify(|old| *old = old.join(r)).or_insert(r);
        }
    }

    fn find_casts(&self, st: &State, e: &VExpr, found: &mut Vec<(*const VExpr, R)>) {
        children(e).into_iter().for_each(|x| self.find_casts(st, x, found));
        if let VExpr::Call { name, args } = e {
            if let (Some(_), [x]) = (int_cast(name), &args[..]) {
                let (ty, r) = self.eval(st, x);
                if ty.is_float() {
                    // CUDA keeps an `f16` variable in an `f32` register, where it can be a little above 65504.
                    let far = |x: f64| if ty == VTy::F16 && x.abs() >= 65504.0 { x * 1.0003 } else { x };
                    found.push((e, R { lo: far(r.lo), hi: far(r.hi), nan: r.nan }));
                }
            }
        }
    }

    /// Records the sign witnesses for the operands of `/`, `sqrt` and `log` in `exprs`, and its casts.
    fn report_domains(&mut self, s: &VStmt, st: &State, exprs: &[&VExpr]) {
        if !self.recording {
            return;
        }
        self.casts.seen.insert(s);
        let whole = std::mem::take(&mut self.casts.whole);
        match (s, whole.get(&(s as *const VStmt))) {
            // Only the condition: `exprs` also has the measure, which the loop head evaluates in other states.
            (VStmt::While { cond, .. }, _) => self.note_casts(st, cond),
            (VStmt::IndexAssign { value, .. } | VStmt::Index2DAssign { value, .. } | VStmt::Index3DAssign { value, .. }, Some(e)) => {
                self.note_casts(st, e);
                self.note_casts(st, value);
            }
            (_, Some(e)) => self.note_casts(st, e),
            _ => exprs.iter().for_each(|e| self.note_casts(st, e)),
        }
        self.casts.whole = whole;
        let mut found: [Option<Domain>; 3] = [None, None, None];
        for e in exprs {
            self.domains(st, e, &mut found);
        }
        let [div, sqrt, log] = [0, 1, 2].map(|i| found[i].take().unwrap_or(Ok(WEAKEST[i])));
        self.report(s, |rep| (rep.divisors, rep.sqrt_args, rep.log_args) = (div, sqrt, log));
    }

    fn domains(&self, st: &State, e: &VExpr, found: &mut [Option<Domain>; 3]) {
        for x in children(e) {
            self.domains(st, x, found);
        }
        let (kind, arg, r) = match e {
            VExpr::BinOp { op, lhs, rhs } if op == "/" => {
                let ((lt, _), (rt, b)) = (self.eval(st, lhs), self.eval(st, rhs));
                (0, rhs.as_ref(), self.fit(float_binop_vty(lt, rt, lhs, rhs), b))
            }
            VExpr::Call { name, args } if args.len() == 1 && (name == "sqrt" || name == "log") => (if name == "sqrt" { 1 } else { 2 }, &args[0], self.eval(st, &args[0]).1),
            _ => return,
        };
        let weakest = WEAKEST[kind];
        let sign = match kind {
            0 | 2 if r.lo > 0.0 => Some(if r.nan { weakest } else { "STRICT_POS" }),
            0 if r.hi < 0.0 => Some(if r.nan { weakest } else { "STRICT_NEG" }),
            1 if r.lo >= 0.0 => Some(weakest),
            _ => None,
        };
        found[kind] = Some(match (found[kind].take(), sign) {
            (Some(Err(why)), _) => Err(why),
            (_, None) => Err(show_expr(arg)),
            (None, Some(new)) => Ok(new),
            (Some(Ok(old)), Some(new)) => Ok(if old == new { new } else { weakest }),
        });
    }

    // ---------------------------------------------------------------- postconditions

    /// Checks the `ensures` clauses about floats for the returned `values`.
    fn posts(&self, st: &State, values: &[(VTy, R)]) -> Vec<Post> {
        let Some(f) = self.func else { return Vec::new() };
        let names: Vec<[String; 2]> = if f.ret.len() == 1 {
            vec![["result".into(), "ret".into()]]
        } else {
            (0..values.len()).map(|i| [format!("__pyr_ret_{i}"), String::new()]).collect()
        };
        let index = |v: &String| names.iter().position(|n| n.contains(v));
        // Evaluates a clause with the returned values, lengths and constants only.
        let (mut spec, mut at) = (Analyzer { types: f.params.iter().cloned().collect(), ..Default::default() }, State::default());
        at.vars.extend(st.vars.iter().filter(|(k, _)| k.contains(' ')).map(|(k, r)| (k.clone(), *r)));
        for (n, (ty, r)) in names.iter().flatten().zip(values.iter().flat_map(|v| [v, v])) {
            spec.types.insert(n.clone(), *ty);
            at.vars.insert(n.clone(), *r);
        }
        let mut out = Vec::new();
        for (clause, e) in f.ensures.iter().flat_map(|(e, _)| conjuncts(e)).enumerate() {
            let e = &if matches!(e, VExpr::BinOp { .. }) { name_results(e, names.len()) } else { e.clone() };
            let mut vars = Vec::new();
            free_vars(e, &mut vars);
            let value = vars.iter().filter_map(index).min();
            let witness = match e {
                VExpr::Call { name, args } if name == "batch_invariant" || (name == "finite" && matches!(&args[..], [VExpr::Var(v)] if index(v).is_some() || is_buffer(f, v))) => continue,
                VExpr::BinOp { op, lhs, rhs } if value.is_some() && flip(op).is_some() => {
                    let (a, b) = (spec.eval(&at, lhs), spec.eval(&at, rhs));
                    if !a.0.is_float() && !b.0.is_float() {
                        // `analyze_fn` puts in the result of `int_range`.
                        out.push(Post { rule: "POST_INT", clause, value: value.unwrap_or(0), witness: Err(unsupported()) });
                        continue;
                    }
                    if vars.iter().any(|v| index(v).is_none()) {
                        Err("only comparisons with constants and lengths are supported".to_string())
                    } else {
                        let on_left = { let mut l = Vec::new(); free_vars(lhs, &mut l); !l.is_empty() };
                        let (op, x, a, b) = if on_left { (op.as_str(), lhs, a.1, b.1) } else { (flip(op).unwrap_or(op), rhs, b.1, a.1) };
                        compare(op, a, b).ok_or_else(|| format!("`{}` is in {}", show_expr(x), show_range(a)))
                    }
                }
                _ => Err(unsupported()),
            };
            out.push(Post { rule: "POST_F64", clause, value: value.unwrap_or(0), witness });
        }
        out
    }

    // ---------------------------------------------------------------- conditions

    fn may_compare_nan(&self, st: &State, c: &VExpr) -> bool {
        match c {
            VExpr::UnaryNot(x) => self.may_compare_nan(st, x),
            VExpr::BinOp { op, lhs, rhs } if op == "and" || op == "or" => self.may_compare_nan(st, lhs) || self.may_compare_nan(st, rhs),
            VExpr::BinOp { lhs, rhs, .. } => self.eval(st, lhs).1.nan || self.eval(st, rhs).1.nan,
            _ => false,
        }
    }

    /// Narrows `st` to the states where `c` evaluates to `truth`. Returns false if there are none.
    fn refine(&self, st: &mut State, c: &VExpr, truth: bool) -> bool {
        match c {
            VExpr::UnaryNot(x) => self.refine(st, x, !truth),
            VExpr::BinOp { op, lhs, rhs } if op == "and" || op == "or" => {
                if (op == "and") == truth {
                    return self.refine(st, lhs, truth) && self.refine(st, rhs, truth);
                }
                let (mut l, mut r) = (st.clone(), st.clone());
                let (lk, rk) = (self.refine(&mut l, lhs, truth), self.refine(&mut r, rhs, truth));
                match join_opt(lk.then_some(l), rk.then_some(r)) {
                    Some(j) => *st = j,
                    None => return false,
                }
                true
            }
            VExpr::BinOp { op, lhs, rhs } => {
                let (a, b) = (self.eval(st, lhs), self.eval(st, rhs));
                if matches!((op.as_str(), truth), ("!=", true) | ("==", false)) {
                    // `n != c` moves an integer endpoint that equals the constant `c`.
                    if let (VExpr::Var(v), false, true) = (lhs.as_ref(), a.0.is_float() || b.0.is_float(), b.1.lo == b.1.hi && b.1.mag() < 9e15) {
                        let (c, mut r) = (b.1.lo, a.1);
                        (r.lo, r.hi) = (if r.lo == c { c + 1.0 } else { r.lo }, if r.hi == c { c - 1.0 } else { r.hi });
                        st.vars.insert(v.clone(), r);
                        return r.lo <= r.hi;
                    }
                }
                // C compares these as unsigned numbers, so a negative one counts as large.
                if !self.entry && !a.0.is_float() && !b.0.is_float() && ((a.0 == VTy::U64 && b.1.lo < 0.0) || (b.0 == VTy::U64 && a.1.lo < 0.0)) {
                    return true;
                }
                let op = match (op.as_str(), truth) {
                    ("<", true) | (">=", false) => "<",
                    ("<=", true) | (">", false) => "<=",
                    (">", true) | ("<=", false) => ">",
                    (">=", true) | ("<", false) => ">=",
                    ("==", true) | ("!=", false) => "==",
                    _ => return true,
                };
                // A comparison that came out true had no NaN operand; `==` proved by `!=` being false likewise.
                let ordered = truth || matches!(c, VExpr::BinOp { op, .. } if op == "!=");
                self.bound(st, lhs, a.1, op, b, ordered) && self.bound(st, rhs, b.1, flip(op).unwrap_or(op), a, ordered)
            }
            VExpr::Call { name, args } => {
                let Some(VExpr::Var(v)) = args.first() else { return true };
                let (ty, old) = (self.types.get(v).map(|t| t.elem().map(elem_ty).unwrap_or(*t)).unwrap_or(VTy::F64), self.var(st, v));
                let max = self.fmax(ty);
                let new = match (name.as_str(), truth) {
                    ("finite" | "isfinite", true) if ty.is_float() => R { nan: false, ..old.meet(R::of(-max, max)) },
                    ("isnan", false) => R { nan: false, ..old },
                    // The boundary checks element ranges for every buffer type except these.
                    ("all_in", true) if args.len() == 3 && ty != VTy::F16 && ty != VTy::BF16 && self.types.get(v).is_some_and(|t| t.elem().is_some()) => R { nan: false, ..old.meet(self.fit(ty, R::of(self.eval(st, &args[1]).1.lo, self.eval(st, &args[2]).1.hi))) },
                    _ => return true,
                };
                st.vars.insert(v.clone(), new);
                true
            }
            _ => true,
        }
    }

    /// Applies `e op other` to the variable or length `e`.
    fn bound(&self, st: &mut State, e: &VExpr, old: R, op: &str, (oty, o): (VTy, R), ordered: bool) -> bool {
        let (key, ty) = match (dim_key(e), e) {
            (Some(k), _) => (k, VTy::I64),
            (None, VExpr::Var(v)) => (v.clone(), self.types.get(v).copied().unwrap_or(VTy::F64)),
            _ => return true,
        };
        if o.nan && !ordered {
            return true; // The comparison may have failed only because the other side was NaN.
        }
        // The comparison saw the rounded product, which may be one step off the exact one.
        // It has the same sign, and `eval` handles a sum that it pushes over the limit.
        let exact = |x: f64, up: bool| {
            if !self.products.contains(&key) || !ty.is_float() || x == 0.0 || !x.is_finite() {
                return x;
            }
            let y = if ty == VTy::F64 { step64(x, !up) } else { step32(x, !up) };
            if y == 0.0 || y.is_infinite() { x } else { y }
        };
        // The limit on `e` given an endpoint of the other side: one step inside it for strict comparisons.
        let limit = |x: f64, up: bool| -> f64 {
            let strict = op == "<" || op == ">";
            if !ty.is_float() && !oty.is_float() {
                return if strict && x.abs() < EXACT { if up { x + 1.0 } else { x - 1.0 } } else { x };
            }
            if !ty.is_float() {
                // `e` was rounded to the type of the float before the comparison.
                let off = if x.abs() < 16777216.0 { 0.0 } else { x.abs() * 1.2e-7 };
                return if up { x - off } else { x + off };
            }
            let f32ish = ty != VTy::F64;
            let y = if f32ish { x as f32 as f64 } else { x };
            if !y.is_finite() {
                return x;
            }
            if y != x {
                // An inexact constant may be compared in either precision, so allow one extra step.
                return if f32ish { step32(y, !up) } else { y };
            }
            match (strict, f32ish) {
                (false, _) => y,
                (true, true) => step32(y, up),
                (true, false) => step64(y, up),
            }
        };
        let mut new = old;
        if matches!(op, "<" | "<=" | "==") {
            new.hi = new.hi.min(exact(limit(o.hi, false), false));
        }
        if matches!(op, ">" | ">=" | "==") {
            new.lo = new.lo.max(exact(limit(o.lo, true), true));
        }
        new.nan = new.nan && !ordered;
        let feasible = new.lo <= new.hi || new.nan;
        if new.lo > new.hi && new.nan {
            new = R { nan: true, ..old };
        }
        st.vars.insert(key, new);
        feasible
    }

    // ---------------------------------------------------------------- statements

    fn block(&mut self, stmts: &[VStmt], mut st: State) -> Option<State> {
        for s in stmts {
            st = self.stmt(s, st)?;
        }
        Some(st)
    }

    fn report(&mut self, s: &VStmt, f: impl FnOnce(&mut StmtReport)) {
        if self.recording {
            f(&mut self.reports[self.ids[&(s as *const VStmt)]]);
        }
    }

    fn stmt(&mut self, s: &VStmt, mut st: State) -> Option<State> {
        // For `while`, this covers a loop that is never entered; `looped` records the general case.
        self.report_domains(s, &st, &stmt_exprs(s));
        match s {
            VStmt::LocalArray { name, elem, .. } => {
                self.types.insert(name.clone(), VTy::MutSlice(*elem));
                self.assign(&mut st, name, R::of(0.0, 0.0), R::of(0.0, 0.0), None);
            }
            VStmt::Let { name, ty, value, .. } => {
                let (ety, r) = self.eval(&st, value);
                let ty = ty.or_else(|| self.types.get(name).copied()).unwrap_or(ety);
                let delta = self.added(&st, &VExpr::Var(name.clone()), value);
                let r = self.convert(ety, ty, r);
                self.note_origin(&st, name, value, ty, r, delta.is_some());
                self.types.insert(name.clone(), ty);
                self.assign(&mut st, name, r, r, delta);
                if let VExpr::Call { name: f, args } = value {
                    for a in args.iter().filter(|_| f == "max" && args.len() == 2) {
                        if let VExpr::Var(v) = a {
                            if v != name && !self.products.contains(v) && self.types.get(v) == Some(&ty) {
                                st.le.insert((v.clone(), name.clone()));
                            }
                        }
                    }
                }
            }
            VStmt::AugAssign { name, op, value, .. } => {
                let target = VExpr::Var(name.clone());
                let (vty, v) = self.eval(&st, value);
                let ty = self.types.get(name).copied().unwrap_or(vty);
                // The backends convert the value first. An `f64` can become infinite there, or be rounded up.
                let narrowed = ty.is_float() && ty != VTy::F64 && vty == VTy::F64;
                let rhs = if narrowed { VExpr::Call { name: "f32".into(), args: vec![value.clone()] } } else { value.clone() };
                let full = VExpr::BinOp { op: op.clone(), lhs: Box::new(target.clone()), rhs: Box::new(rhs) };
                let (ety, r) = self.eval(&st, &full);
                let delta = self.added(&st, &target, &full);
                let nonneg = op == "+" && v.lo >= 0.0;
                self.report(s, |rep| rep.addend_nonneg = nonneg);
                let r = self.convert(ety, ty, r);
                self.note_origin(&st, name, &full, ty, r, delta.is_some());
                self.assign(&mut st, name, r, r, delta);
            }
            VStmt::IndexAssign { buf, value, .. } | VStmt::Index2DAssign { buf, value, .. } | VStmt::Index3DAssign { buf, value, .. } => {
                let target = write_target(s);
                let ty = self.types.get(buf).and_then(|t| t.elem()).map(elem_ty).unwrap_or(VTy::F64);
                let (ety, r) = self.eval(&st, value);
                let r = self.convert(ety, ty, r);
                if ty.is_float() && !r.finite() {
                    let why = self.explain(&st, value, ty);
                    self.report(s, |rep| rep.non_finite = vec![(0, why)]);
                }
                let delta = self.added(&st, &target, value);
                let joined = self.var(&st, buf).join(r);
                self.assign(&mut st, buf, joined, r, delta);
            }
            VStmt::If { cond, then_body, else_body, .. } => {
                if self.may_compare_nan(&st, cond) {
                    self.report(s, |rep| rep.cond_may_be_nan = true);
                }
                let (mut t, mut e) = (st.clone(), st);
                let (tk, ek) = (self.refine(&mut t, cond, true), self.refine(&mut e, cond, false));
                let t = if tk { self.block(then_body, t) } else { None };
                let e = if ek { self.block(else_body, e) } else { None };
                return join_opt(t, e);
            }
            VStmt::ForRange { var, start, end, step, body, .. } => {
                let (a, b) = (self.eval(&st, start).1, self.eval(&st, end).1);
                let writes = collect_writes(body);
                let mut n = ((b.hi - a.lo) / step.unwrap_or(1) as f64).ceil().max(0.0);
                self.types.insert(var.clone(), VTy::I64);
                let mut range = R::of(a.lo, if b.hi.abs() < EXACT { b.hi - 1.0 } else { b.hi });
                let any = self.top(VTy::I64);
                if writes.contains(var) && n > 0.0 {
                    // The body moves `var`, so its values and the number of iterations are unknown.
                    (n, range) = (f64::INFINITY, any);
                }
                let own = writes.iter().filter(|w| !writes.contains(var) && touches_own_elements(body, w, var)).cloned().collect();
                let mut exit = self.looped(s, st, Some((var, range)), None, n, a.hi < b.lo, own, body)?;
                // The backends give the loop its own variable, so `var` may have an older value here.
                exit.le.retain(|(x, y)| x != var && y != var);
                exit.vars.insert(var.clone(), any);
                return Some(exit);
            }
            VStmt::While { cond, decreases, body, .. } => {
                // The measure is proved to start non-negative and to drop by at least one per iteration.
                let n = decreases.as_ref().map(|m| self.eval(&st, m).1.hi + 1.0).unwrap_or(f64::INFINITY);
                return self.looped(s, st, None, Some(cond), n.max(0.0), false, HashSet::new(), body);
            }
            VStmt::Break | VStmt::Continue => {
                if let Some((brk, cont)) = self.jumps.last_mut() {
                    let slot = if matches!(s, VStmt::Break) { brk } else { cont };
                    *slot = join_opt(slot.take(), Some(st));
                }
                return None;
            }
            VStmt::Return { value, .. } => {
                self.check_returns(s, &st, value.as_slice());
                return None;
            }
            VStmt::ReturnTuple { values, .. } => {
                self.check_returns(s, &st, values);
                return None;
            }
        }
        Some(st)
    }

    fn check_returns(&mut self, s: &VStmt, st: &State, values: &[VExpr]) {
        let mut returned = Vec::new();
        for (i, v) in values.iter().enumerate() {
            let (ety, r) = self.eval(st, v);
            let ty = self.func.and_then(|f| f.ret.get(i)).copied().unwrap_or(ety);
            let r = self.convert(ety, ty, r);
            if ty.is_float() && !r.finite() {
                let why = self.explain(st, v, ty);
                self.report(s, |rep| rep.non_finite.push((i, why)));
            }
            returned.push((ty, r));
        }
        if self.recording && !values.is_empty() {
            let posts = self.posts(st, &returned);
            self.report(s, |rep| rep.posts = posts);
        }
    }

    /// Assigns `r`. `value` is what this statement stores, which for a buffer write is only part of `r`.
    fn assign(&mut self, st: &mut State, name: &str, r: R, value: R, delta: Option<(R, bool)>) {
        st.le.retain(|(a, b)| a != name && b != name);
        st.vars.insert(name.to_string(), r);
        for f in &mut self.frames {
            let times: f64 = f.inner.iter().filter(|(_, own)| !own.contains(name)).map(|(n, _)| *n).product();
            let d = f.deltas.entry(name.to_string()).or_insert(Delta { bounded: true, reset: None, neg: 0.0, pos: 0.0, scalings: 0.0 });
            match delta {
                Some((e, scaled)) if e.finite() && times.is_finite() => {
                    d.neg += times * e.lo.min(0.0);
                    d.pos += times * e.hi.max(0.0);
                    d.scalings += if scaled { times } else { 0.0 };
                }
                _ if value.finite() => d.reset = Some(d.reset.map(|x| x.join(value)).unwrap_or(value)),
                _ => d.bounded = false,
            }
        }
    }

    /// Splits `value` into `target + e`, or `target * a + e` with `|a| <= 1`. Returns `e` and whether it is scaled.
    fn added(&self, st: &State, target: &VExpr, value: &VExpr) -> Option<(R, bool)> {
        if value == target {
            return Some((R::of(0.0, 0.0), false));
        }
        let VExpr::BinOp { op, lhs, rhs } = value else { return None };
        let other = |x: &VExpr| self.eval(st, x).1;
        // Negative and positive parts add up separately: `s + 1 - 1` may still drift by rounding.
        let plus = |(e, s): (R, bool), r: R| (R { lo: e.lo + r.lo.min(0.0), hi: e.hi + r.hi.max(0.0), nan: e.nan || r.nan }, s);
        match op.as_str() {
            "+" => self.added(st, target, lhs).map(|d| plus(d, other(rhs))).or_else(|| self.added(st, target, rhs).map(|d| plus(d, other(lhs)))),
            "-" => self.added(st, target, lhs).map(|d| plus(d, other(rhs).neg())),
            "*" => {
                let a = if **lhs == *target { other(rhs) } else if **rhs == *target { other(lhs) } else { return None };
                (a.lo >= 0.0 && a.hi <= 1.0 && !a.nan).then_some((R::of(0.0, 0.0), true))
            }
            _ => None,
        }
    }

    // ---------------------------------------------------------------- loops

    /// Runs the body once from `head`; returns the state at the end of the iteration and at `break`.
    fn pass(&mut self, head: &State, var: Option<(&String, R)>, cond: Option<&VExpr>, body: &[VStmt]) -> (Option<State>, Option<State>) {
        let mut st = head.clone();
        if let Some((v, r)) = var {
            st.vars.insert(v.clone(), r);
        }
        self.jumps.push((None, None));
        let feasible = cond.map(|c| self.refine(&mut st, c, true)).unwrap_or(true);
        let end = if feasible { self.block(body, st) } else { None };
        let (brk, cont) = self.jumps.pop().unwrap_or_default();
        (join_opt(end, cont), brk)
    }

    /// Runs `s` from `entry` for at most `n` iterations, and at least one if `entered`.
    #[allow(clippy::too_many_arguments)]
    fn looped(&mut self, s: &VStmt, entry: State, var: Option<(&String, R)>, cond: Option<&VExpr>, n: f64, entered: bool, own: HashSet<String>, body: &[VStmt]) -> Option<State> {
        if n == 0.0 {
            return Some(entry);
        }
        let writes = collect_writes(body);
        let mut head = entry.clone();
        head.le.retain(|(a, b)| !writes.contains(a) && !writes.contains(b));
        // Elements that only the current iteration touches still have their value from before the loop.
        let after = |end: &Option<State>| {
            let mut s = end.as_ref().map(|e| entry.clone().join(e)).unwrap_or_else(|| entry.clone());
            s.vars.extend(own.iter().filter_map(|b| entry.vars.get(b).map(|r| (b.clone(), *r))));
            s
        };
        let (outer, was_recording) = (std::mem::take(&mut self.frames), std::mem::replace(&mut self.recording, false));

        // 1. Join iterations until nothing grows; widen what still grows after two rounds.
        let mut widened = false;
        for round in 0.. {
            let next = after(&self.pass(&head, var, cond, body).0);
            head.vars.retain(|k, _| next.vars.contains_key(k));
            let grown: Vec<String> = head.vars.iter().filter(|(k, r)| !next.vars[*k].within(**r)).map(|(k, _)| k.clone()).collect();
            if grown.is_empty() {
                break;
            }
            widened |= round >= 2;
            for k in grown {
                let (old, new) = (head.vars[&k], next.vars[&k]);
                let ty = self.types.get(&k).map(|t| t.elem().map(elem_ty).unwrap_or(*t));
                let r = match (round, ty) {
                    (0 | 1, _) => old.join(new),
                    // Try a large finite range first, so that `min(max(v, a), b)` in the body can confirm it.
                    (2, Some(t)) if t.is_float() && old.join(new).mag() < self.fmax(t) * 1e-8 => {
                        let big = self.fmax(t) * 1e-8;
                        let grow = |x: f64, y: f64, far: f64| if x == y { x } else if x * far > 0.0 { far } else { 0.0 };
                        let j = old.join(new);
                        R { lo: grow(j.lo, old.lo, -big), hi: grow(j.hi, old.hi, big), nan: j.nan }
                    }
                    (_, Some(t)) => self.top(t),
                    _ => R::TOP,
                };
                head.vars.insert(k, r);
            }
        }
        // 2. Tighten widened variables with the bound on sums. Each step starts from a sound invariant.
        let mut sums: HashMap<String, R> = HashMap::new();
        for _ in 0..if widened { 3 } else { 1 } {
            self.frames = vec![Frame::default()];
            let end = self.pass(&head, var, cond, body).0;
            for (name, d) in self.frames.pop().map(|f| f.deltas).unwrap_or_default() {
                if let (true, Some(r0)) = (d.bounded, entry.vars.get(&name)) {
                    let times = if own.contains(&name) { 1.0 } else { n };
                    let r0 = d.reset.map(|x| r0.join(x)).unwrap_or(*r0);
                    if let Some(r) = self.sum_bound(&name, r0, d, times) {
                        let r = sums.get(&name).map(|s| s.meet(r)).unwrap_or(r);
                        sums.insert(name, r);
                    }
                }
            }
            let next = after(&end);
            let before = head.clone();
            for (k, r) in head.vars.iter_mut() {
                *r = r.meet(next.vars[k]);
                if let (Some(s), false) = (sums.get(k), own.contains(k)) {
                    *r = r.meet(*s);
                }
            }
            if before.vars == head.vars {
                break;
            }
        }
        // 3. Record results under the final invariant, and feed the sums of the enclosing loops.
        self.frames = outer;
        self.recording = was_recording;
        if cond.is_some() {
            self.report_domains(s, &head, &stmt_exprs(s));
        }
        for f in &mut self.frames {
            f.inner.push((n, own.clone()));
        }
        let (end, brk) = self.pass(&head, var, cond, body);
        for f in &mut self.frames {
            f.inner.pop();
        }
        let mut exit = match end {
            Some(e) if entered => e,
            Some(e) => entry.clone().join(&e),
            None if entered => return brk,
            None => entry.clone(),
        };
        exit.le.retain(|p| head.le.contains(p));
        for (k, s) in &sums {
            if let Some(r) = exit.vars.get_mut(k) {
                *r = r.meet(*s);
            }
        }
        if let Some(c) = cond {
            if !self.refine(&mut exit, c, false) {
                return brk;
            }
        }
        join_opt(Some(exit), brk)
    }

    /// Range of `v` after up to `times` iterations that each add at most `d` to `r0`.
    fn sum_bound(&self, name: &str, r0: R, d: Delta, times: f64) -> Option<R> {
        let ty = self.types.get(name).map(|t| t.elem().map(elem_ty).unwrap_or(*t))?;
        if !r0.finite() {
            return None;
        }
        // Integer sums are exact. The extra 0.1% covers rounding of products and of vector lane sums.
        let k = if ty.is_float() { 2.002 * times } else { times * (1.0 + 1e-12) };
        let (mut lo, mut hi) = (r0.lo, r0.hi);
        let mut grow = 1.0;
        if d.scalings > 0.0 {
            // Scaling moves values towards zero; an approximate `exp` may exceed 1 by a few ulps.
            (lo, hi) = (lo.min(0.0), hi.max(0.0));
            grow = (times * d.scalings * 2f64.powi(-21)).exp();
        }
        let r = R::of((lo + k * d.neg) * grow, (hi + k * d.pos) * grow);
        let limit = if ty.is_float() { self.fmax(ty) * 0.999 } else { 9.2e18 };
        (r.mag() <= limit).then(|| self.fit(ty, r))
    }

    // ---------------------------------------------------------------- diagnostics

    fn note_origin(&mut self, st: &State, name: &str, value: &VExpr, ty: VTy, r: R, sum: bool) {
        if !self.recording || !ty.is_float() || r.finite() {
            return;
        }
        let why = if sum { format!("`{}` is added up in a loop without a proved bound", show_expr(value)) } else { self.explain(st, value, ty) };
        self.origins.insert(name.to_string(), why);
    }

    /// Names the innermost sub-expression that leaves the finite range although its operands do not.
    fn explain(&self, st: &State, e: &VExpr, store: VTy) -> String {
        let bad = |x: &VExpr| {
            let (t, r) = self.eval(st, x);
            t.is_float() && !r.finite()
        };
        let operands: Vec<&VExpr> = match e {
            VExpr::UnaryNeg(x) => vec![x],
            VExpr::BinOp { lhs, rhs, .. } => vec![lhs, rhs],
            VExpr::Call { args, .. } => args.iter().collect(),
            _ => vec![],
        };
        if let Some(x) = operands.iter().find(|x| bad(x)) {
            return self.explain(st, x, self.eval(st, x).0);
        }
        let show = show_range;
        let (ty, r) = self.eval(st, e);
        if operands.is_empty() {
            let origin = matches!(e, VExpr::Var(_)).then(|| self.origins.get(&show_expr(e))).flatten();
            return match origin {
                Some(why) => format!("`{}` may not be finite: {why}", show_expr(e)),
                None => format!("`{}` has no finite bound (range {})", show_expr(e), show(r)),
            };
        }
        let ranges: Vec<String> = operands.iter().map(|x| format!("`{}` in {}", show_expr(x), show(self.eval(st, x).1))).collect();
        let what = if r.finite() { format!("does not fit {store:?}") } else { format!("can overflow or be NaN in {ty:?}") };
        format!("`{}` {what}, with {}", show_expr(e), ranges.join(" and "))
    }
}

fn show_range(r: R) -> String {
    format!("[{:.3e}, {:.3e}]{}", r.lo, r.hi, if r.nan { " or NaN" } else { "" })
}

/// The `POST_F64` witness for `a op b`, if every pair of values satisfies it.
fn compare(op: &str, a: R, b: R) -> Option<String> {
    let (name, bound, ok) = match op {
        ">=" => ("ge", b.hi, a.lo >= b.hi),
        ">" => ("gt", b.hi, a.lo > b.hi),
        "<=" => ("le", b.lo, a.hi <= b.lo),
        "<" => ("lt", b.lo, a.hi < b.lo),
        "==" => ("eq", b.lo, a.lo == a.hi && b.lo == b.hi && a.lo == b.lo),
        "!=" if a.hi < b.lo => ("ne", b.lo, true),
        _ => ("ne", b.hi, a.lo > b.hi),
    };
    (ok && !a.nan && !b.nan).then(|| format!("OP {name} BOUND {bound:.17e} RET {:.17e} {:.17e}", a.lo, a.hi))
}

/// The comparison with its operands swapped; `None` if `op` is not a comparison.
pub(crate) fn flip(op: &str) -> Option<&'static str> {
    Some(match op {
        "<" => ">",
        "<=" => ">=",
        ">" => "<",
        ">=" => "<=",
        "==" => "==",
        "!=" => "!=",
        _ => return None,
    })
}

/// The parts of `a and b and ...`, left to right.
pub(crate) fn conjuncts(e: &VExpr) -> Vec<&VExpr> {
    match e {
        VExpr::BinOp { op, lhs, rhs } if op == "and" => [conjuncts(lhs), conjuncts(rhs)].concat(),
        _ => vec![e],
    }
}

/// Position of the returned value that `name` stands for, out of `n`.
pub(crate) fn result_index(name: &str, n: usize) -> Option<usize> {
    match name.strip_prefix("__pyr_ret_") {
        Some(i) => i.parse().ok().filter(|i| n > 1 && *i < n),
        None => (n == 1 && (name == "result" || name == "ret")).then_some(0),
    }
}

/// Replaces `result[i]` by the name of the returned value.
pub(crate) fn name_results(e: &VExpr, n: usize) -> VExpr {
    match e {
        VExpr::Index { buf, index } if buf == "result" || buf == "ret" => match index.as_ref() {
            VExpr::Int(i) if n > 1 && (0..n as i128).contains(i) => VExpr::Var(format!("__pyr_ret_{i}")),
            _ => e.clone(),
        },
        VExpr::UnaryNeg(x) => VExpr::UnaryNeg(Box::new(name_results(x, n))),
        VExpr::BinOp { op, lhs, rhs } => VExpr::BinOp { op: op.clone(), lhs: Box::new(name_results(lhs, n)), rhs: Box::new(name_results(rhs, n)) },
        VExpr::Call { name, args } => VExpr::Call { name: name.clone(), args: args.iter().map(|a| name_results(a, n)).collect() },
        _ => e.clone(),
    }
}

fn is_buffer(f: &VFn, name: &str) -> bool {
    f.params.iter().any(|(n, t)| n == name && t.elem().is_some())
}

/// Variables and buffers read by `e`; lengths do not count.
fn free_vars(e: &VExpr, out: &mut Vec<String>) {
    match e {
        VExpr::Var(v) | VExpr::Index { buf: v, .. } | VExpr::Index2D { buf: v, .. } | VExpr::Index3D { buf: v, .. } => out.push(v.clone()),
        _ => {}
    }
    for x in children(e) {
        free_vars(x, out);
    }
}

pub(crate) fn children(e: &VExpr) -> Vec<&VExpr> {
    match e {
        VExpr::Index { index, .. } => vec![index],
        VExpr::Index2D { row, col, .. } => vec![row, col],
        VExpr::Index3D { i0, i1, i2, .. } => vec![i0, i1, i2],
        VExpr::UnaryNeg(x) | VExpr::UnaryNot(x) => vec![x],
        VExpr::BinOp { lhs, rhs, .. } => vec![lhs, rhs],
        VExpr::Call { args, .. } => args.iter().collect(),
        _ => vec![],
    }
}

/// The expressions that `s` itself evaluates, without those of nested statements.
pub(crate) fn stmt_exprs(s: &VStmt) -> Vec<&VExpr> {
    match s {
        VStmt::Let { value, .. } | VStmt::AugAssign { value, .. } => vec![value],
        VStmt::IndexAssign { index, value, .. } => vec![index, value],
        VStmt::Index2DAssign { row, col, value, .. } => vec![row, col, value],
        VStmt::Index3DAssign { i0, i1, i2, value, .. } => vec![i0, i1, i2, value],
        VStmt::ForRange { start, end, .. } => vec![start, end],
        VStmt::While { cond, invariants, decreases, .. } => std::iter::once(cond).chain(invariants).chain(decreases).collect(),
        VStmt::If { cond, .. } => vec![cond],
        VStmt::Return { value, .. } => value.iter().collect(),
        VStmt::ReturnTuple { values, .. } => values.iter().collect(),
        VStmt::LocalArray { .. } | VStmt::Break | VStmt::Continue => vec![],
    }
}

fn int_op(op: &str, a: R, b: R) -> R {
    let pad = |r: R| if r.mag() < EXACT { r } else { R::of(r.lo - r.lo.abs() * 1e-15, r.hi + r.hi.abs() * 1e-15) };
    match op {
        "+" => pad(R::of(a.lo + b.lo, a.hi + b.hi)),
        "-" => pad(R::of(a.lo - b.hi, a.hi - b.lo)),
        "*" => pad(a.corners(b, false, |x, y| x * y)),
        // C rounds towards zero.
        "//" | "/" if b.lo >= 1.0 => pad(a.corners(b, false, |x, y| (x / y).trunc())),
        "%" if b.lo >= 1.0 => R::of(if a.lo >= 0.0 { 0.0 } else { -b.hi }, b.hi),
        ">>" if a.lo >= 0.0 => R::of(0.0, a.hi),
        "&" if a.lo >= 0.0 || b.lo >= 0.0 => R::of(0.0, if a.lo < 0.0 { b.hi } else if b.lo < 0.0 { a.hi } else { a.hi.min(b.hi) }),
        "|" | "^" if a.lo >= 0.0 && b.lo >= 0.0 => pad(R::of(0.0, a.hi + b.hi)),
        _ => INT_TOP,
    }
}

fn step32(x: f64, up: bool) -> f64 {
    let x = x as f32;
    let next = if x == 0.0 { f32::from_bits(1) } else if (x > 0.0) == up { f32::from_bits(x.to_bits() + 1) } else { f32::from_bits(x.to_bits() - 1) };
    (if x == 0.0 && !up { -next } else { next }) as f64
}

fn step64(x: f64, up: bool) -> f64 {
    let next = if x == 0.0 { f64::from_bits(1) } else if (x > 0.0) == up { f64::from_bits(x.to_bits() + 1) } else { f64::from_bits(x.to_bits() - 1) };
    if x == 0.0 && !up { -next } else { next }
}

pub(crate) fn elem_ty(e: VElem) -> VTy {
    match e {
        VElem::F64 => VTy::F64,
        VElem::F32 => VTy::F32,
        VElem::F16 => VTy::F16,
        VElem::BF16 => VTy::BF16,
        VElem::I64 => VTy::I64,
        VElem::I32 => VTy::I32,
        VElem::I16 => VTy::I16,
        VElem::I8 => VTy::I8,
        VElem::U64 => VTy::U64,
        VElem::U32 => VTy::U32,
        VElem::U16 => VTy::U16,
        VElem::U8 => VTy::U8,
        VElem::Bool => VTy::Bool,
    }
}

pub(crate) fn cast_ty(name: &str) -> Option<VTy> {
    Some(match name {
        "f64" | "float" => VTy::F64,
        "f32" => VTy::F32,
        "f16" => VTy::F16,
        "bf16" => VTy::BF16,
        "i64" | "int" => VTy::I64,
        "i32" => VTy::I32,
        "i16" => VTy::I16,
        "i8" => VTy::I8,
        "u64" => VTy::U64,
        "u32" | "f32_to_u32" => VTy::U32,
        "u16" => VTy::U16,
        "u8" => VTy::U8,
        _ => return None,
    })
}

pub(crate) fn dim_key(e: &VExpr) -> Option<String> {
    Some(match e {
        VExpr::Len(b) => format!("len {b}"),
        VExpr::Rows(b) => format!("rows {b}"),
        VExpr::Cols(b) => format!("cols {b}"),
        VExpr::Dim0(b) => format!("dim0 {b}"),
        VExpr::Dim1(b) => format!("dim1 {b}"),
        VExpr::Dim2(b) => format!("dim2 {b}"),
        _ => return None,
    })
}

/// True for preconditions the generated wrapper tests before calling the kernel.
pub(crate) fn checked_at_entry(e: &VExpr) -> bool {
    match e {
        VExpr::BinOp { op, lhs, rhs } if op == "and" => checked_at_entry(lhs) && checked_at_entry(rhs),
        VExpr::Call { name, .. } if name == "finite" || name == "all_in" => true,
        _ => is_entry_predicate(e),
    }
}

fn is_entry_predicate(e: &VExpr) -> bool {
    match e {
        VExpr::Int(_) | VExpr::Float(_) | VExpr::Var(_) => true,
        VExpr::UnaryNeg(x) => is_entry_predicate(x),
        VExpr::BinOp { op, lhs, rhs } => {
            matches!(op.as_str(), "+" | "-" | "*" | "<" | "<=" | ">" | ">=" | "==" | "!=" | "and" | "or") && is_entry_predicate(lhs) && is_entry_predicate(rhs)
        }
        VExpr::Call { name, args } => args.len() == 1 && cast_ty(name).is_some() && is_entry_predicate(&args[0]),
        _ => dim_key(e).is_some(),
    }
}

pub(crate) fn stmt_line(s: &VStmt) -> usize {
    match s {
        VStmt::Let { line, .. }
        | VStmt::LocalArray { line, .. }
        | VStmt::AugAssign { line, .. }
        | VStmt::IndexAssign { line, .. }
        | VStmt::Index2DAssign { line, .. }
        | VStmt::Index3DAssign { line, .. }
        | VStmt::ForRange { line, .. }
        | VStmt::While { line, .. }
        | VStmt::If { line, .. }
        | VStmt::Return { line, .. }
        | VStmt::ReturnTuple { line, .. } => *line,
        VStmt::Break | VStmt::Continue => 0,
    }
}

/// The element a buffer write stores to, as the expression that reads it back.
pub(crate) fn write_target(s: &VStmt) -> VExpr {
    let b = |e: &VExpr| Box::new(e.clone());
    match s {
        VStmt::IndexAssign { buf, index, .. } => VExpr::Index { buf: buf.clone(), index: b(index) },
        VStmt::Index2DAssign { buf, row, col, .. } => VExpr::Index2D { buf: buf.clone(), row: b(row), col: b(col) },
        VStmt::Index3DAssign { buf, i0, i1, i2, .. } => VExpr::Index3D { buf: buf.clone(), i0: b(i0), i1: b(i1), i2: b(i2) },
        _ => VExpr::Bool(false),
    }
}

/// Names of all variables and buffers assigned anywhere in `stmts`.
pub(crate) fn collect_writes(stmts: &[VStmt]) -> HashSet<String> {
    let mut out = HashSet::new();
    for s in stmts {
        match s {
            VStmt::Let { name, .. } | VStmt::LocalArray { name, .. } | VStmt::AugAssign { name, .. } => {
                out.insert(name.clone());
            }
            VStmt::IndexAssign { buf, .. } | VStmt::Index2DAssign { buf, .. } | VStmt::Index3DAssign { buf, .. } => {
                out.insert(buf.clone());
            }
            VStmt::ForRange { var, body, .. } => {
                out.insert(var.clone());
                out.extend(collect_writes(body));
            }
            VStmt::While { body, .. } => out.extend(collect_writes(body)),
            VStmt::If { then_body, else_body, .. } => {
                out.extend(collect_writes(then_body));
                out.extend(collect_writes(else_body));
            }
            _ => {}
        }
    }
    out
}

/// True if every access to `buf` in the loop body uses `var` itself as the same index component, so
/// that no two iterations touch the same element.
fn touches_own_elements(body: &[VStmt], buf: &str, var: &str) -> bool {
    let mut accesses: Vec<Vec<&VExpr>> = Vec::new();
    for s in body {
        stmt_accesses(s, buf, &mut accesses);
    }
    let is_var = |e: Option<&&VExpr>| matches!(e, Some(VExpr::Var(v)) if v == var);
    !accesses.is_empty() && !collect_writes(body).contains(var) && (0..3).any(|axis| accesses.iter().all(|a| is_var(a.get(axis))))
}

fn stmt_accesses<'a>(s: &'a VStmt, buf: &str, out: &mut Vec<Vec<&'a VExpr>>) {
    match s {
        VStmt::IndexAssign { buf: b, index, .. } if b == buf => out.push(vec![index]),
        VStmt::Index2DAssign { buf: b, row, col, .. } if b == buf => out.push(vec![row, col]),
        VStmt::Index3DAssign { buf: b, i0, i1, i2, .. } if b == buf => out.push(vec![i0, i1, i2]),
        VStmt::LocalArray { name, .. } if name == buf => out.push(vec![]), // Re-created in every iteration: not partitioned.
        _ => {}
    }
    for e in stmt_exprs(s) {
        expr_accesses(e, buf, out);
    }
    let blocks: [&[VStmt]; 2] = match s {
        VStmt::ForRange { body, .. } | VStmt::While { body, .. } => [body, &[]],
        VStmt::If { then_body, else_body, .. } => [then_body, else_body],
        _ => [&[], &[]],
    };
    for s in blocks.into_iter().flatten() {
        stmt_accesses(s, buf, out);
    }
}

fn expr_accesses<'a>(e: &'a VExpr, buf: &str, out: &mut Vec<Vec<&'a VExpr>>) {
    for x in children(e) {
        expr_accesses(x, buf, out);
    }
    if matches!(e, VExpr::Index { buf: b, .. } | VExpr::Index2D { buf: b, .. } | VExpr::Index3D { buf: b, .. } if b == buf) {
        out.push(children(e));
    }
}

pub(crate) fn show_expr(e: &VExpr) -> String {
    let list = |v: &[&VExpr]| v.iter().map(|x| show_expr(x)).collect::<Vec<_>>().join(", ");
    match e {
        VExpr::Int(v) => v.to_string(),
        VExpr::Float(v) => format!("{v:?}"),
        VExpr::Bool(v) => v.to_string(),
        VExpr::Var(v) => v.clone(),
        VExpr::Index { buf, index } => format!("{buf}[{}]", show_expr(index)),
        VExpr::Index2D { buf, row, col } => format!("{buf}[{}]", list(&[row, col])),
        VExpr::Index3D { buf, i0, i1, i2 } => format!("{buf}[{}]", list(&[i0, i1, i2])),
        VExpr::UnaryNeg(x) => format!("-{}", show_expr(x)),
        VExpr::UnaryNot(x) => format!("not {}", show_expr(x)),
        VExpr::BinOp { op, lhs, rhs } => format!("({} {op} {})", show_expr(lhs), show_expr(rhs)),
        VExpr::Call { name, args } => format!("{name}({})", list(&args.iter().collect::<Vec<_>>())),
        _ => dim_key(e).map(|k| k.replace(' ', "(") + ")").unwrap_or_default(),
    }
}
