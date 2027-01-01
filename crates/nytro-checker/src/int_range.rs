//! The integer analysis: index bounds, overflow, divisors, shifts, loop invariants, termination and
//! integer postconditions.
//!
//! This is the only source of integer facts. The compiler turns its results into certificate rules and
//! error messages, and the checker repeats it. It walks canonical PyVIR with a difference-bound matrix
//! (`x - y <= c` for all pairs of variables and lengths), a few longer linear facts (`x + 2*y - z <= c`),
//! products of variables (`row * cols`) as variables of their own, and the element range of each buffer.
//!
//! Rules that carry the soundness argument:
//! - Values are exact `i128` integers. An operation whose result may leave its machine type gives an
//!   unknown value of that type, so no fact survives a possible wrap-around.
//! - At the head of a loop only facts hold that are true on entry and after every iteration. They are
//!   found by joining iterations and widening, so nothing from before the loop outlives a write in it.
//! - `s = s + e` over at most `n` iterations moves `s` by at most `n * |e|`. For `while`, `n` comes from
//!   `decreases(m)`, after checking here that `m` is not negative and drops in every iteration.
//! - A loop is left through its condition or through `break`; both states are joined.
//! - Writing to a buffer adds the written value to the range of its elements, also for later iterations.
//! - Only preconditions and limits that the generated wrapper tests are assumed (`MAX_DIM`). It evaluates
//!   preconditions without wrap-around.
//! - In a postcondition, a parameter means the value that the caller passed.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::rc::Rc;

use crate::fp_range::{Casts, Post, cast_ty, elem_ty, checked_at_entry, children, collect_writes, conjuncts, dim_key, flip, int_cast, name_results, result_index, show_expr, stmt_exprs};
use crate::pyvir_audit::{VExpr, VFn, VStmt, VTy};

const INF: i128 = 1 << 100;
/// Coefficients and constants beyond this are not tracked, which keeps sums of products below `INF`.
const MAX_COEF: i128 = 1 << 20;
const MAX_CONST: i128 = 1 << 70;
const MAX_TERMS: usize = 6;
const MAX_FACTS: usize = 32;
const MAX_PRODUCTS: usize = 48;
/// The generated wrapper rejects buffers whose dimensions, or the product of those that are not zero,
/// exceed this. No machine can hold such a buffer, but an empty one can claim any shape.
pub const MAX_DIM: i128 = 1 << 48;

/// Integer postconditions per PyVIR line of a `return`. A `return` that cannot run has no entry.
pub(crate) type IntPosts = HashMap<usize, Vec<Post>>;

/// What the analysis found at one statement.
#[derive(Clone, Debug, Default)]
pub struct IntReport {
    /// False if the statement can never run. Nothing else is reported then.
    pub reachable: bool,
    /// The obligations of the statement, in evaluation order.
    pub checks: Vec<Check>,
    /// For `for`: the most iterations that one run of the loop makes.
    pub iterations: i128,
}

/// One obligation: the certificate rule that discharges it, or why it is not proved.
#[derive(Clone, Debug)]
pub struct Check {
    pub rule: Result<String, Failure>,
    /// The obligation as an SMT problem that is unsatisfiable if it holds. Only made on request or on failure.
    pub vc: Option<Vc>,
}

#[derive(Clone, Debug)]
pub struct Failure {
    pub code: &'static str,
    pub message: String,
    pub detail: String,
    /// Example values for the message.
    pub values: Vec<(String, String)>,
    pub hint: String,
    /// Set for a 1D access, which an SMT solver may still prove.
    pub buf: Option<String>,
}

/// Declarations and assertions in SMT-LIB, and the names and terms to show from a model.
#[derive(Clone, Debug)]
pub struct Vc {
    pub text: String,
    pub terms: Vec<(String, String)>,
}

impl Vc {
    /// A complete input for an SMT solver.
    pub fn script(&self) -> String {
        format!("{}(check-sat)\n", self.text)
    }
}

pub(crate) struct IntResult {
    /// In the order in which the statements are written, as in `fp_range`.
    pub(crate) reports: Vec<IntReport>,
    pub(crate) posts: IntPosts,
    pub(crate) end_reachable: bool,
    pub(crate) vacuous: bool,
}

/// The first statement, in written order, that gives a name a second meaning, and why that is not allowed.
/// The backends declare each name once per function and compile every use with that type, while arrays are
/// scoped to their block. Each name therefore needs one type, and an array must not hide another name.
pub(crate) fn reused_name(f: &VFn) -> Option<(usize, String)> {
    fn walk<'f>(stmts: &'f [VStmt], k: &mut usize, types: &mut HashMap<&'f str, VTy>, arrays: &mut Vec<&'f str>) -> Option<(usize, String)> {
        let outer = arrays.len();
        for s in stmts {
            let at = *k;
            *k += 1;
            let declared = match s {
                VStmt::Let { name, ty, .. } => Some((name.as_str(), ty.or(types.get(name.as_str()).copied()))),
                VStmt::ForRange { var, .. } => Some((var.as_str(), Some(VTy::I64))),
                VStmt::LocalArray { name, elem, .. } => Some((name.as_str(), Some(VTy::MutSlice(*elem)))),
                _ => None,
            };
            if let Some((name, ty)) = declared {
                let Some(ty) = ty else { return Some((at, format!("`{name}` needs a type where it is first assigned"))) };
                if types.insert(name, ty).is_some_and(|old| old != ty) {
                    return Some((at, format!("`{name}` is already declared with another type; use a new name")));
                }
                if matches!(s, VStmt::LocalArray { .. }) {
                    if arrays.contains(&name) {
                        return Some((at, format!("the array `{name}` hides another `{name}`; use a new name")));
                    }
                    arrays.push(name);
                }
            }
            let blocks: [&[VStmt]; 2] = match s {
                VStmt::ForRange { body, .. } | VStmt::While { body, .. } => [body, &[]],
                VStmt::If { then_body, else_body, .. } => [then_body, else_body],
                _ => [&[], &[]],
            };
            for b in blocks {
                let found = walk(b, k, types, arrays);
                if found.is_some() {
                    return found;
                }
            }
        }
        arrays.truncate(outer);
        None
    }
    walk(&f.body, &mut 0, &mut f.params.iter().map(|(n, t)| (n.as_str(), *t)).collect(), &mut f.params.iter().map(|(n, _)| n.as_str()).collect())
}

/// Analyzes `f`. With `vcs`, every obligation also carries its SMT problem. `casts` has what the analysis
/// of floats found out about casts from them.
pub(crate) fn analyze(f: &VFn, vcs: bool, casts: &Casts) -> IntResult {
    let mut a = Analyzer::new(f, casts);
    a.vcs = vcs;
    a.number(&f.body);
    let mut st = a.initial_state();
    // A bound found late can tighten an earlier clause, so go through them again.
    a.entry = true;
    let mut possible = true;
    for _ in 0..3 {
        st.facts.clear();
        for req in f.requires.iter().flat_map(|(r, _)| conjuncts(r)).filter(|r| checked_at_entry(r) || matches!(r, VExpr::Call { name, .. } if name == "shape_2d")) {
            possible &= a.refine(&mut st, req, true);
        }
    }
    a.entry = false;
    for (name, _) in &f.params {
        if let (Some(&x), Some(&old)) = (a.names.get(name), a.names.get(&format!("old {name}"))) {
            let r = st.range(x);
            a.store(&mut st, old, &Val::exact(VTy::I64, Lin::var(x), r));
        }
    }
    let end = if possible { a.block(&f.body, st) } else { None };
    IntResult { vacuous: !possible, reports: a.reports, posts: a.posts, end_reachable: end.is_some() }
}

// -------------------------------------------------------------------- linear forms

/// `sum(coefficient * variable) + c`, sorted by variable.
#[derive(Clone, Debug, PartialEq)]
struct Lin {
    t: Vec<(usize, i128)>,
    c: i128,
}

impl Lin {
    fn num(c: i128) -> Lin {
        Lin { t: vec![], c }
    }
    fn var(x: usize) -> Lin {
        Lin { t: vec![(x, 1)], c: 0 }
    }
    /// `self + k * o`, or `None` if the result is too large to track.
    fn add(&self, o: &Lin, k: i128) -> Option<Lin> {
        let c = self.c + o.c * k;
        let (mut p, mut q) = (&self.t[..], &o.t[..]);
        let mut t = Vec::with_capacity((p.len() + q.len()).min(MAX_TERMS));
        while let Some(x) = p.first().into_iter().chain(q.first()).map(|v| v.0).min() {
            let take = |l: &mut &[(usize, i128)]| match l.split_first() {
                Some((v, rest)) if v.0 == x => {
                    *l = rest;
                    v.1
                }
                _ => 0,
            };
            let a = take(&mut p) + take(&mut q) * k;
            if a != 0 {
                if t.len() == MAX_TERMS || a.abs() > MAX_COEF {
                    return None;
                }
                t.push((x, a));
            }
        }
        (c.abs() <= MAX_CONST).then_some(Lin { t, c })
    }
    fn scale(&self, k: i128) -> Option<Lin> {
        if k.abs() > MAX_COEF { None } else { Lin::num(0).add(self, k) }
    }
    fn plus(mut self, c: i128) -> Lin {
        self.c += c;
        self
    }
    fn coef(&self, x: usize) -> i128 {
        self.t.iter().find(|p| p.0 == x).map_or(0, |p| p.1)
    }
    /// The same form with the term `a * x` replaced by `a * y + b * z`. Variable 0 stands for 0.
    fn replace(&self, x: usize, a: i128, y: usize, b: i128, z: usize) -> Option<Lin> {
        let mut by = Lin::num(0);
        for (v, k) in [(y, a), (z, b)].into_iter().filter(|p| p.0 != 0 && p.1 != 0) {
            by = by.add(&Lin::var(v), k)?;
        }
        by.add(&Lin::var(x), -a).and_then(|by| self.add(&by, 1))
    }
}

/// An abstract value: `hi` and `lo` list linear upper and lower bounds, `r` is the numeric range.
#[derive(Clone, Debug)]
struct Val {
    ty: VTy,
    /// Set if the value equals this linear form.
    exact: Option<Lin>,
    hi: Vec<Lin>,
    lo: Vec<Lin>,
    r: (i128, i128),
    /// `(k, l)` if the value is `l` divided by `k`, rounded down.
    quotient: Option<(i128, Lin)>,
}

impl Val {
    fn range(ty: VTy, r: (i128, i128)) -> Val {
        let exact = (r.0 == r.1).then(|| Lin::num(r.0));
        Val { ty, exact, hi: vec![Lin::num(r.1)], lo: vec![Lin::num(r.0)], r, quotient: None }
    }
    fn exact(ty: VTy, l: Lin, r: (i128, i128)) -> Val {
        Val { ty, exact: Some(l.clone()), hi: vec![l.clone()], lo: vec![l], r, quotient: None }
    }
    fn top(ty: VTy) -> Val {
        Val::range(ty, type_range(ty))
    }
    /// Adds the numeric range to the linear bounds.
    fn closed(ty: VTy, hi: Vec<Lin>, lo: Vec<Lin>, r: (i128, i128)) -> Val {
        let (mut hi, mut lo) = (few(hi), few(lo));
        hi.push(Lin::num(r.1));
        lo.push(Lin::num(r.0));
        Val { ty, exact: (r.0 == r.1).then(|| Lin::num(r.0)), hi, lo, r, quotient: None }
    }
}

/// Enough different bounds for one value. Constants are not needed, because `Val::r` has them.
fn few(ls: Vec<Lin>) -> Vec<Lin> {
    let mut out: Vec<Lin> = vec![];
    for l in ls {
        if out.len() < 6 && !l.t.is_empty() && !out.contains(&l) {
            out.push(l);
        }
    }
    out
}

/// Every value that a variable of type `ty` can hold. Floats have no range here.
pub(crate) fn type_range(ty: VTy) -> (i128, i128) {
    match ty {
        VTy::I64 => (i64::MIN as i128, i64::MAX as i128),
        VTy::I32 => (i32::MIN as i128, i32::MAX as i128),
        VTy::I16 => (i16::MIN as i128, i16::MAX as i128),
        VTy::I8 => (i8::MIN as i128, i8::MAX as i128),
        VTy::U64 => (0, u64::MAX as i128),
        VTy::U32 => (0, u32::MAX as i128),
        VTy::U16 => (0, u16::MAX as i128),
        VTy::U8 => (0, u8::MAX as i128),
        VTy::Bool => (0, 1),
        _ => (-MAX_CONST, MAX_CONST),
    }
}

fn is_int(ty: VTy) -> bool {
    ty.is_int() || ty == VTy::Bool
}

fn within(r: (i128, i128), o: (i128, i128)) -> bool {
    r.0 >= o.0 && r.1 <= o.1
}

fn hull(r: (i128, i128), o: (i128, i128)) -> (i128, i128) {
    (r.0.min(o.0), r.1.max(o.1))
}

/// Range of a product, cut off at `INF`.
fn product_range(a: (i128, i128), b: (i128, i128)) -> (i128, i128) {
    let c = [(a.0, b.0), (a.0, b.1), (a.1, b.0), (a.1, b.1)].map(|(x, y)| x.saturating_mul(y).clamp(-INF, INF));
    (c.into_iter().fold(INF, i128::min), c.into_iter().fold(-INF, i128::max))
}

// -------------------------------------------------------------------- states

/// Products of two or three variables that the function or its preconditions mention. Each one is a
/// variable whose value is always the product of its factors' current values.
#[derive(Debug, Default)]
struct Products {
    /// Sorted factors of each product, and the variable that holds it.
    all: Vec<(Vec<usize>, usize)>,
    by_factors: HashMap<Vec<usize>, usize>,
    /// For a product `x`: all ways to write it as `u * rest`, with the other products `v * rest`.
    splits: HashMap<usize, Vec<Split>>,
}

#[derive(Debug)]
struct Split {
    u: usize,
    rest: usize,
    /// `(product, v)`
    others: Vec<(usize, usize)>,
}

impl Products {
    fn new(all: Vec<(Vec<usize>, usize)>) -> Products {
        let by_factors: HashMap<_, _> = all.iter().cloned().collect();
        let node = |of: &[usize]| if let [x] = of { Some(*x) } else { by_factors.get(of).copied() };
        let mut ways = vec![];
        for (of, x) in &all {
            for i in 0..of.len() {
                if i > 0 && of[i] == of[i - 1] {
                    continue;
                }
                let rest = [&of[..i], &of[i + 1..]].concat();
                if let Some(r) = node(&rest) {
                    ways.push((*x, of[i], r));
                    if rest.len() > 1 {
                        ways.push((*x, r, of[i]));
                    }
                }
            }
        }
        ways.sort();
        ways.dedup();
        let mut splits: HashMap<usize, Vec<Split>> = HashMap::new();
        for &(x, u, rest) in &ways {
            let others = ways.iter().filter(|w| w.2 == rest && w.0 != x).map(|w| (w.0, w.1)).collect();
            splits.entry(x).or_default().push(Split { u, rest, others });
        }
        Products { all, by_factors, splits }
    }

    fn factors(&self, x: usize) -> Vec<usize> {
        self.all.iter().find(|p| p.1 == x).map_or(vec![x], |p| p.0.clone())
    }

    /// `l` times the product of `by`, if all the products in it are known.
    fn times(&self, l: &Lin, by: &[usize]) -> Option<Lin> {
        let node = |mut of: Vec<usize>| {
            of.sort();
            if let [x] = of[..] { Some(x) } else { self.by_factors.get(&of).copied() }
        };
        let mut out = Lin::num(0);
        if l.c != 0 {
            out = out.add(&Lin::var(node(by.to_vec())?), l.c)?;
        }
        for &(x, a) in &l.t {
            out = out.add(&Lin::var(node([self.factors(x), by.to_vec()].concat())?), a)?;
        }
        Some(out)
    }
}

/// Upper bounds on variables and on their differences. Variable 0 is the number 0.
#[derive(Clone, Debug, PartialEq)]
struct Bounds {
    /// Upper bounds on `x` and on `-x`. The first entry is negative if the state is not possible.
    sides: Vec<(i128, i128)>,
    /// `(y, c)` in `less[x]` means `x - y <= c`, and `(y, c)` in `more[x]` means `y - x <= c`. Both are sorted,
    /// and only hold what the ranges of `x` and `y` do not already say.
    less: Vec<Vec<(usize, i128)>>,
    more: Vec<Vec<(usize, i128)>>,
}

impl Bounds {
    fn new(n: usize) -> Bounds {
        let mut sides = vec![(INF, INF); n];
        sides[0] = (0, 0);
        Bounds { sides, less: vec![vec![]; n], more: vec![vec![]; n] }
    }

    /// What the ranges say about `x - y`.
    fn apart(&self, x: usize, y: usize) -> i128 {
        (self.sides[x].0 + self.sides[y].1).min(INF)
    }

    fn diff(&self, x: usize, y: usize) -> i128 {
        if x == y {
            return self.sides[0].0.min(0);
        }
        match (x, y) {
            (0, _) => self.sides[y].1,
            (_, 0) => self.sides[x].0,
            _ => self.less[x].binary_search_by_key(&y, |p| p.0).map_or(INF, |i| self.less[x][i].1).min(self.apart(x, y)),
        }
    }

    /// Records `x - y <= c`, and nothing that follows from it.
    fn put(&mut self, x: usize, y: usize, c: i128) {
        if c >= self.diff(x, y) {
            return;
        }
        match (x, y) {
            _ if x == y => self.sides[0] = (-1, -1),
            (0, _) => self.sides[y].1 = c,
            (_, 0) => self.sides[x].0 = c,
            _ => {
                for (list, other) in [(&mut self.less[x], y), (&mut self.more[y], x)] {
                    match list.binary_search_by_key(&other, |p| p.0) {
                        Ok(i) => list[i].1 = c,
                        Err(i) => list.insert(i, (other, c)),
                    }
                }
            }
        }
    }

    /// All `(y, c)` with a known `y - x <= c` and with a known `x - y <= c`, including 0.
    fn around(&self, x: usize) -> [Vec<(usize, i128)>; 2] {
        let with = |list: &[(usize, i128)], c: i128| list.iter().copied().chain([(0, c)]).filter(|p| p.1 < INF / 2 && x != 0).collect();
        [with(&self.more[x], self.sides[x].1), with(&self.less[x], self.sides[x].0)]
    }

    /// Records `x - y <= c`, and tightens all pairs with a path over it.
    fn bound(&mut self, x: usize, y: usize, c: i128) {
        if c >= self.diff(x, y) {
            return;
        }
        let ([mut from, _], [_, mut to]) = (self.around(x), self.around(y));
        from.push((x, 0));
        to.push((y, 0));
        for (a, p) in from {
            to.iter().for_each(|&(b, q)| self.put(a, b, p + c + q));
        }
    }

    /// Tightens all pairs with paths through `x`.
    fn close_over(&mut self, x: usize) {
        let [from, to] = self.around(x);
        for (a, p) in from {
            to.iter().for_each(|&(b, q)| self.put(a, b, p + q));
        }
    }

    /// Follows all paths, and drops what the ranges say already.
    fn close(&mut self) {
        (1..self.sides.len()).for_each(|x| self.close_over(x));
        let sides = &self.sides;
        for (x, list) in self.less.iter_mut().enumerate() {
            list.retain(|&(y, c)| c < sides[x].0 + sides[y].1);
        }
        for (x, list) in self.more.iter_mut().enumerate() {
            list.retain(|&(y, c)| c < sides[y].0 + sides[x].1);
        }
    }

    fn forget(&mut self, x: usize) {
        self.sides[x] = (INF, INF);
        for (y, _) in std::mem::take(&mut self.less[x]) {
            self.more[y].retain(|p| p.0 != x);
        }
        for (y, _) in std::mem::take(&mut self.more[x]) {
            self.less[y].retain(|p| p.0 != x);
        }
    }

    /// Builds new bounds, where `f` gives the bound on `x - y` for the pairs for which it can differ from
    /// what the new ranges say: those that `self` or `o` list, and `pairs`, which depend on the new ranges.
    fn merge(&self, o: &Bounds, mut f: impl FnMut(usize, usize) -> i128, pairs: impl Fn(&Bounds) -> Vec<(usize, usize)>) -> Bounds {
        let mut out = Bounds::new(self.sides.len());
        for x in 1..self.sides.len() {
            out.sides[x] = (f(x, 0), f(0, x));
        }
        let listed = |b: &Bounds| b.less.iter().enumerate().flat_map(|(x, l)| l.iter().map(move |p| (x, p.0))).collect::<Vec<_>>();
        let mut all = [listed(self), listed(o), pairs(&out)].concat();
        all.sort();
        all.dedup();
        for (x, y) in all {
            let c = f(x, y);
            if c < out.apart(x, y) {
                out.less[x].push((y, c));
                out.more[y].push((x, c));
            }
        }
        out
    }

    fn join(&self, o: &Bounds) -> Bounds {
        self.merge(o, |x, y| self.diff(x, y).max(o.diff(x, y)), |_| self.crossing(o))
    }

    /// Pairs for which the ranges of a join say too little: `x` is larger in one state, and `y` smaller in the other.
    fn crossing(&self, o: &Bounds) -> Vec<(usize, usize)> {
        let n = self.sides.len();
        let pairs = |a: &Bounds, b: &Bounds| {
            let ys: Vec<usize> = (1..n).filter(|&y| b.sides[y].1 > a.sides[y].1).collect();
            let xs = (1..n).filter(|&x| a.sides[x].0 > b.sides[x].0);
            xs.flat_map(|x| ys.iter().filter(move |y| **y != x).map(move |y| (x, *y)).collect::<Vec<_>>()).collect::<Vec<_>>()
        };
        [pairs(self, o), pairs(o, self)].concat()
    }

    fn feasible(&self) -> bool {
        self.sides.iter().all(|s| s.0 + s.1 >= 0)
    }
}

/// What holds at one point of the program.
#[derive(Clone, Debug)]
struct State {
    b: Bounds,
    /// Linear forms that are at most 0.
    facts: Vec<Lin>,
    /// Ranges of the elements of integer buffers.
    elems: Vec<(i128, i128)>,
    products: Rc<Products>,
    /// A form whose upper bound survives `join`, for a termination measure that drops differently on each path.
    watched: Option<Rc<Lin>>,
}

impl PartialEq for State {
    fn eq(&self, o: &State) -> bool {
        self.b == o.b && self.facts == o.facts && self.elems == o.elems
    }
}

impl State {
    fn new(n: usize) -> State {
        State { b: Bounds::new(n), facts: vec![], elems: vec![], products: Rc::new(Products::default()), watched: None }
    }

    fn diff(&self, x: usize, y: usize) -> i128 {
        self.b.diff(x, y)
    }

    fn range(&self, x: usize) -> (i128, i128) {
        (-self.diff(0, x), self.diff(x, 0))
    }

    /// Upper bound of `l` from ranges and differences; `INF` if there is none.
    fn upper0(&self, l: &Lin) -> i128 {
        fn go(s: &State, t: &[(usize, i128)]) -> i128 {
            let Some((&(x, a), rest)) = t.split_first() else { return 0 };
            if let (1, [(y, -1)]) | (-1, [(y, 1)]) = (a, rest) {
                return if a > 0 { s.diff(x, *y) } else { s.diff(*y, x) };
            }
            let scaled = |b: i128, k: i128| if b >= INF / 2 { INF } else { (b * k).min(INF) };
            let sum = |p: i128, q: i128| if p >= INF / 2 || q >= INF / 2 { INF } else { p + q };
            let alone = scaled(if a > 0 { s.diff(x, 0) } else { s.diff(0, x) }, a.abs());
            let mut best = sum(alone, go(s, rest));
            for (i, &(y, b)) in rest.iter().enumerate() {
                if (a > 0) != (b > 0) {
                    let m = a.abs().min(b.abs());
                    let pair = scaled(if a > 0 { s.diff(x, y) } else { s.diff(y, x) }, m);
                    let mut left = rest.to_vec();
                    left[i].1 -= m * b.signum();
                    if left[i].1 == 0 {
                        left.remove(i);
                    }
                    if a.abs() > m {
                        left.push((x, a - m * a.signum()));
                    }
                    best = best.min(sum(pair, go(s, &left)));
                }
            }
            best
        }
        let b = go(self, &l.t);
        if b >= INF / 2 { INF } else { b + l.c }
    }

    /// Like `upper0`, and also uses up to `depth` linear facts and comparisons of products.
    fn upper(&self, l: &Lin, depth: usize) -> i128 {
        let mut best = self.upper0(l);
        if depth == 0 || l.t.is_empty() {
            return best;
        }
        for f in &self.facts {
            if let Some((b, a)) = f.t.iter().map(|&(x, a)| (l.coef(x), a)).find(|(b, a)| a * b > 0) {
                // `l = (l - k * f) + k * f <= l - k * f`.
                let k = if b % a == 0 { b / a } else { 1 };
                if let Some(rest) = l.add(f, -k) {
                    best = best.min(self.upper(&rest, depth - 1));
                }
                // `m * l <= m * l - f`, and `l` is an integer.
                let m = a / b;
                if m > 1 && a % b == 0 {
                    if let Some(bound) = l.scale(m).and_then(|l| l.add(f, -1)).map(|l| self.upper(&l, depth - 1)).filter(|b| b.abs() < INF / 2) {
                        best = best.min(bound.div_euclid(m));
                    }
                }
            }
        }
        for &(x, a) in &l.t {
            for s in self.products.splits.get(&x).into_iter().flatten() {
                // `x = u * rest`. If `u <= v + d` and `rest >= 0`, then `x <= v * rest + d * rest`.
                let rest = self.range(s.rest);
                if rest.0 < 0 {
                    continue;
                }
                let most = product_range(self.range(s.u), rest);
                let most = if a > 0 { most.1 } else { -most.0 };
                if most.abs() < INF / 2 {
                    if let Some(others) = l.add(&Lin::var(x), -a).map(|l| self.upper(&l, depth - 1)).filter(|b| *b < INF / 2) {
                        best = best.min(others + a.abs() * most);
                    }
                }
                for &(y, v) in s.others.iter().chain([&(0, 0)]) {
                    let d = if a > 0 { self.diff(s.u, v) } else { self.diff(v, s.u) };
                    if d.abs() <= MAX_COEF {
                        if let Some(l) = l.replace(x, a, y, a.abs() * d, s.rest) {
                            best = best.min(self.upper(&l, depth - 1));
                        }
                    }
                }
            }
        }
        best
    }

    fn lower(&self, l: &Lin, depth: usize) -> i128 {
        l.scale(-1).map_or(-INF, |m| -self.upper(&m, depth))
    }

    fn equal(&self, x: usize, y: usize) -> bool {
        self.diff(x, y) == 0 && self.diff(y, x) == 0
    }

    fn feasible(&self) -> bool {
        self.b.feasible()
    }

    fn bound(&mut self, x: usize, y: usize, c: i128) {
        self.b.bound(x, y, c);
    }

    /// Records `l <= 0`.
    fn assume(&mut self, l: &Lin) {
        for (i, &(x, a)) in l.t.iter().enumerate() {
            // `a*x <= -(rest)`, with the largest value that `-rest` can have.
            let rest = Lin { t: [&l.t[..i], &l.t[i + 1..]].concat(), c: l.c };
            let most = -self.lower(&rest, 1);
            if most < INF / 2 {
                if a > 0 { self.bound(x, 0, most.div_euclid(a)) } else { self.bound(0, x, most.div_euclid(-a)) }
            }
            for (j, &(y, b)) in l.t.iter().enumerate() {
                if a == 1 && b == -1 {
                    let t = l.t.iter().enumerate().filter(|(k, _)| *k != i && *k != j).map(|(_, p)| *p).collect();
                    let most = -self.lower(&Lin { t, c: l.c }, 1);
                    if most < INF / 2 {
                        self.bound(x, y, most);
                    }
                }
            }
        }
        if l.t.is_empty() && l.c > 0 {
            self.b.sides[0] = (-1, -1);
        }
        self.keep_fact(l.clone());
    }

    fn keep_fact(&mut self, l: Lin) {
        let pair = l.t.len() == 2 && l.t[0].1 + l.t[1].1 == 0 && l.t[0].1.abs() == 1;
        if l.t.len() < 2 || pair {
            return;
        }
        if let Some(f) = self.facts.iter_mut().find(|f| f.t == l.t) {
            f.c = f.c.max(l.c);
        } else if self.facts.len() < MAX_FACTS {
            self.facts.push(l);
        }
    }

    /// `x := v`. The bounds of `v` may mention the old value of `x`.
    fn set(&mut self, x: usize, v: &Val) {
        // The new bounds on `x - y` for `k = 1`, or on `y - x` for `k = -1`. Variables that have nothing to do
        // with the bounds of `v` only relate to `x` through their ranges.
        let mut new: Vec<(usize, i128, i128)> = vec![];
        for (l, k) in v.hi.iter().map(|l| (l, 1)).chain(v.lo.iter().map(|l| (l, -1))) {
            let near = |z: usize| if k > 0 { &self.b.less[z] } else { &self.b.more[z] };
            match l.t[..] {
                [] => {}
                [(z, 1)] => new.extend(near(z).iter().copied().chain([(z, 0)]).map(|(y, d)| (y, k, d + k * l.c))),
                _ => {
                    let mut ys: Vec<usize> = l.t.iter().flat_map(|&(z, a)| near(z).iter().filter(move |_| a > 0).map(|p| p.0).chain([z])).collect();
                    ys.extend(self.facts.iter().filter(|f| f.t.iter().any(|p| l.coef(p.0) != 0)).flat_map(|f| f.t.iter().map(|p| p.0)));
                    ys.sort();
                    ys.dedup();
                    for y in ys {
                        let c = l.scale(k).and_then(|l| l.add(&Lin::var(y), -k)).map_or(INF, |l| self.upper(&l, 1));
                        new.push((y, k, c));
                    }
                }
            }
        }
        // Facts about the old value carry over if it can be computed back from the new one.
        let back = v.exact.as_ref().and_then(|l| {
            let a = l.coef(x);
            if a.abs() != 1 { None } else { Lin::var(x).scale(a)?.add(&l.add(&Lin::var(x), -a)?, -a) }
        });
        let old = std::mem::take(&mut self.facts);
        for f in old {
            let a = f.coef(x);
            if a == 0 {
                self.facts.push(f);
            } else if let Some(g) = back.as_ref().and_then(|b| f.add(&Lin::var(x), -a)?.add(b, a)) {
                self.keep_fact(g);
            }
        }
        for (ls, k) in [(&v.hi, 1), (&v.lo, -1)] {
            for l in ls.iter().filter(|l| l.coef(x) == 0) {
                if let Some(f) = Lin::var(x).add(l, -1).and_then(|f| f.scale(k)) {
                    self.keep_fact(f);
                }
            }
        }
        self.b.forget(x);
        self.b.sides[x] = (v.r.1.min(INF), (-v.r.0).min(INF));
        for (y, k, c) in new.into_iter().filter(|p| p.0 != x && p.2 < INF / 2) {
            if k > 0 { self.b.put(x, y, c) } else { self.b.put(y, x, c) }
        }
        // Only distances from and to `x` are new, so close those, and then the paths through `x`.
        let [from, to] = self.b.around(x);
        for (y, c) in from.into_iter().filter(|p| p.0 != 0) {
            self.b.around(y)[0].iter().for_each(|&(z, d)| self.b.put(z, x, d + c));
        }
        for (y, c) in to.into_iter().filter(|p| p.0 != 0) {
            self.b.around(y)[1].iter().for_each(|&(z, d)| self.b.put(x, z, c + d));
        }
        self.b.close_over(x);
    }

    fn knows(&self, fact: &Lin) -> bool {
        self.facts.contains(fact) || self.upper(fact, 1) <= 0
    }

    fn join(&self, o: &State) -> State {
        let mut facts: Vec<Lin> = self.facts.iter().filter(|f| o.knows(f)).cloned().collect();
        for f in &o.facts {
            if facts.len() < MAX_FACTS && !facts.iter().any(|g| g.t == f.t) && self.knows(f) {
                facts.push(f.clone());
            }
        }
        let elems = self.elems.iter().zip(&o.elems).map(|(a, b)| hull(*a, *b)).collect();
        if let Some(w) = &self.watched {
            let most = self.upper(w, 2).max(o.upper(w, 2));
            if most < INF / 2 {
                facts.push((**w).clone().plus(-most));
            }
        }
        State { b: self.b.join(&o.b), facts, elems, products: self.products.clone(), watched: self.watched.clone() }
    }
}

fn join_opt(a: Option<State>, b: Option<State>) -> Option<State> {
    match (a, b) {
        (Some(a), Some(b)) => Some(a.join(&b)),
        (a, b) => a.or(b),
    }
}

// -------------------------------------------------------------------- analysis

/// How one loop iteration changes a variable: it is set to a value in `reset`, or moved by `v = v + e`.
#[derive(Clone, Copy)]
struct Delta {
    bounded: bool,
    reset: Option<(i128, i128)>,
    neg: i128,
    pos: i128,
}

/// Collects `Delta`s for one enclosing loop. `inner` lists the iteration limits of the loops below it.
#[derive(Default)]
struct Frame {
    inner: Vec<Option<i128>>,
    deltas: HashMap<String, Delta>,
}

enum Head<'s> {
    /// `hi` and `lo` bound the limit, in terms of variables that the body does not change.
    For { i: usize, step: i128, hi: Vec<Lin>, lo: Vec<Lin> },
    While { cond: &'s VExpr, decreases: Option<&'s VExpr> },
}

struct Analyzer<'f> {
    func: &'f VFn,
    casts: &'f Casts,
    types: HashMap<String, VTy>,
    /// Tracked variables: integer scalars, lengths, parameters on entry (`old n`), loop limits that the
    /// body can change (`limit i`), and copies for termination measures. Products are kept in `products`.
    names: HashMap<String, usize>,
    /// The names behind `names`, for messages and SMT problems. Empty for products.
    shown: Vec<String>,
    products: Rc<Products>,
    /// For a variable that equals another one throughout, such as `m` after `m = rows(a)`: the one that
    /// stands for both in products.
    same: HashMap<usize, usize>,
    /// Products that contain each variable.
    within: HashMap<usize, Vec<usize>>,
    /// Integer buffers, as positions in `State::elems`.
    buffers: HashMap<String, usize>,
    /// True while reading preconditions, which the wrapper evaluates without wrap-around.
    entry: bool,
    vcs: bool,
    ids: HashMap<*const VStmt, usize>,
    reports: Vec<IntReport>,
    posts: IntPosts,
    recording: bool,
    /// True while a loop around the current one still looks for its first invariant. Inner loops may then
    /// continue from their last result instead of starting over.
    rough: bool,
    frames: Vec<Frame>,
    jumps: Vec<(Option<State>, Option<State>)>,
    /// The last results for a loop body, and the state they were found from.
    found: HashMap<*const VStmt, Found>,
}

#[derive(Clone)]
struct Found {
    entry: State,
    given: Option<i128>,
    head: State,
    limit: Option<i128>,
    /// For `while` with `decreases`: the smallest measure and the largest change, or why it may not end.
    measured: Option<Result<(i128, i128), (bool, String)>>,
    /// True if this continued from another result, so that a new search may find more.
    quick: bool,
}

impl<'f> Analyzer<'f> {
    fn new(f: &'f VFn, casts: &'f Casts) -> Self {
        let mut a = Analyzer {
            func: f,
            casts,
            types: f.params.iter().cloned().collect(),
            names: HashMap::from([("0".to_string(), 0)]),
            shown: vec!["0".into()],
            products: Rc::new(Products::default()),
            same: HashMap::new(),
            within: HashMap::new(),
            buffers: HashMap::new(),
            entry: false,
            vcs: false,
            ids: HashMap::new(),
            reports: vec![],
            posts: IntPosts::new(),
            recording: true,
            rough: false,
            frames: vec![],
            jumps: vec![],
            found: HashMap::new(),
        };
        let mut clash = HashSet::new();
        a.declare(&f.body, &mut clash);
        let mut exprs: Vec<&VExpr> = f.requires.iter().chain(&f.ensures).map(|(e, _)| e).collect();
        all_exprs(&f.body, &mut exprs);
        let written = collect_writes(&f.body);
        let mut names: BTreeSet<String> = a.types.iter().filter(|(n, t)| is_int(**t) && !clash.contains(*n)).map(|(n, _)| n.clone()).collect();
        exprs.iter().for_each(|e| lengths(e, &mut names));
        for s in all_stmts(&f.body) {
            match s {
                VStmt::IndexAssign { buf, .. } | VStmt::LocalArray { name: buf, .. } => {
                    names.insert(format!("len {buf}"));
                }
                VStmt::Index2DAssign { buf, .. } => names.extend(["rows", "cols"].map(|d| format!("{d} {buf}"))),
                VStmt::Index3DAssign { buf, .. } => names.extend(["dim0", "dim1", "dim2"].map(|d| format!("{d} {buf}"))),
                VStmt::ForRange { var, end, body, .. } => {
                    let writes = collect_writes(body);
                    let mut used = vec![];
                    variables(end, &mut used);
                    if used.iter().any(|v| writes.contains(v)) {
                        names.insert(format!("limit {var}"));
                    }
                }
                VStmt::While { decreases: Some(m), .. } => {
                    let mut used = vec![];
                    variables(m, &mut used);
                    names.extend((0..used.len().min(MAX_TERMS)).map(|k| format!("copy {k}")));
                }
                _ => {}
            }
        }
        for c in f.ensures.iter().flat_map(|(e, _)| conjuncts(e)).filter(|e| is_int_clause(f, e)) {
            let mut used = vec![];
            variables(c, &mut used);
            names.extend(f.params.iter().filter(|(p, t)| is_int(*t) && used.contains(p) && written.contains(p)).map(|(p, _)| format!("old {p}")));
        }
        for n in names {
            a.names.insert(n.clone(), a.shown.len());
            a.shown.push(n);
        }
        let same = equal_names(f, &|n| a.names.contains_key(n), &written);
        a.same = same.iter().map(|(x, y)| (a.names[x], a.names[y])).collect();
        let mut all: Vec<(Vec<usize>, usize)> = vec![];
        for p in find_products(f, &exprs, &|n| a.names.contains_key(n), &written, &same) {
            let mut of: Vec<usize> = p.iter().map(|n| a.names[n]).collect();
            of.sort();
            let x = a.shown.len();
            for v in of.iter().collect::<BTreeSet<_>>() {
                a.within.entry(*v).or_default().push(x);
            }
            all.push((of, x));
            a.shown.push(String::new());
        }
        a.products = Rc::new(Products::new(all));
        let mut buffers: Vec<&String> = a.types.iter().filter(|(_, t)| t.elem().is_some_and(|e| is_int(elem_ty(e)))).map(|(n, _)| n).collect();
        buffers.sort();
        a.buffers = buffers.into_iter().enumerate().map(|(i, n)| (n.clone(), i)).collect();
        a
    }

    fn number(&mut self, body: &'f [VStmt]) {
        for s in all_stmts(body) {
            self.ids.insert(s, self.reports.len());
            self.reports.push(IntReport::default());
        }
    }

    fn blank(&self) -> State {
        let mut st = State::new(self.shown.len());
        st.products = self.products.clone();
        st.elems = vec![(-INF, INF); self.buffers.len()];
        for (b, i) in &self.buffers {
            st.elems[*i] = self.elem_range(b);
        }
        st
    }

    fn elem_range(&self, buf: &str) -> (i128, i128) {
        self.types.get(buf).and_then(|t| t.elem()).map_or((-INF, INF), |e| type_range(elem_ty(e)))
    }

    /// What holds before the preconditions: the ranges of types, and the limits on dimensions.
    fn initial_state(&self) -> State {
        let mut st = self.blank();
        for (n, &x) in self.names.iter().filter(|(_, x)| **x != 0) {
            let r = match n.split_once(' ') {
                Some(("old" | "limit" | "copy", _)) => continue,
                Some(_) => (0, MAX_DIM),
                None => type_range(self.types[n]),
            };
            st.bound(x, 0, r.1);
            st.bound(0, x, -r.0);
        }
        for (of, x) in &self.products.all {
            let mut r = of.iter().fold((1, 1), |r, v| product_range(r, st.range(*v)));
            // The dimensions of one buffer, or variables that the preconditions make equal to them.
            let equals = |dims: &[&str], b: &str| {
                let mut all: Vec<usize> = dims.iter().filter_map(|d| self.names.get(&format!("{d} {b}"))).map(|x| *self.same.get(x).unwrap_or(x)).collect();
                of.iter().all(|x| all.iter().position(|y| y == x).map(|i| all.remove(i)).is_some())
            };
            if self.func.params.iter().any(|(b, _)| equals(&["rows", "cols"], b) || equals(&["dim0", "dim1", "dim2"], b)) {
                r = (0, MAX_DIM);
            }
            st.bound(*x, 0, r.1);
            st.bound(0, *x, -r.0);
        }
        for (b, lo, hi) in self.func.requires.iter().flat_map(|(r, _)| conjuncts(r)).filter_map(all_in) {
            // The wrapper checks integer elements. `bool` elements are left out.
            if let (Some(&i), true) = (self.buffers.get(b), self.types[b].elem().is_some_and(|e| elem_ty(e).is_int())) {
                st.elems[i] = (st.elems[i].0.max(lo), st.elems[i].1.min(hi));
            }
        }
        st
    }

    /// Finds the type of every scalar. A name with two types goes to `clash`.
    fn declare(&mut self, stmts: &[VStmt], clash: &mut HashSet<String>) {
        for s in stmts {
            match s {
                VStmt::Let { name, ty, value, .. } => {
                    let old = self.types.get(name).copied();
                    let new = ty.or(old).unwrap_or_else(|| self.static_ty(value));
                    if old.is_some_and(|t| t != new) {
                        clash.insert(name.clone());
                    }
                    self.types.insert(name.clone(), new);
                }
                VStmt::LocalArray { name, elem, .. } => {
                    if self.types.insert(name.clone(), VTy::MutSlice(*elem)).is_some() {
                        clash.insert(name.clone());
                    }
                }
                VStmt::ForRange { var, body, .. } => {
                    if self.types.insert(var.clone(), VTy::I64).is_some_and(|t| t != VTy::I64) {
                        clash.insert(var.clone());
                    }
                    self.declare(body, clash);
                }
                VStmt::While { body, .. } => self.declare(body, clash),
                VStmt::If { then_body, else_body, .. } => {
                    self.declare(then_body, clash);
                    self.declare(else_body, clash);
                }
                _ => {}
            }
        }
    }

    fn static_ty(&self, e: &VExpr) -> VTy {
        self.eval(&self.blank(), e).ty
    }

    // ---------------------------------------------------------------- expressions

    fn eval(&self, st: &State, e: &VExpr) -> Val {
        if let Some(key) = dim_key(e) {
            return match self.names.get(&key) {
                Some(&x) => Val::exact(VTy::I64, Lin::var(self.stands_for(st, x)), st.range(x)),
                None => Val::range(VTy::I64, (0, MAX_DIM)),
            };
        }
        match e {
            VExpr::Int(v) => Val::range(VTy::I64, (*v, *v)),
            VExpr::Bool(b) => Val::range(VTy::Bool, (*b as i128, *b as i128)),
            VExpr::Float(_) => Val::top(VTy::F64),
            VExpr::Var(v) => {
                let ty = self.types.get(v).copied().unwrap_or(VTy::I64);
                match self.names.get(v) {
                    Some(&x) => Val::exact(ty, Lin::var(self.stands_for(st, x)), st.range(x)),
                    // An untracked name may be declared with two types, so assume nothing about its range.
                    None => Val::range(ty, (-MAX_CONST, MAX_CONST)),
                }
            }
            VExpr::Index { buf, .. } | VExpr::Index2D { buf, .. } | VExpr::Index3D { buf, .. } => {
                let Some(elem) = self.types.get(buf).and_then(|t| t.elem()) else { return Val::top(VTy::F64) };
                let ty = elem_ty(elem);
                Val::range(ty, self.buffers.get(buf).and_then(|i| st.elems.get(*i)).copied().unwrap_or(type_range(ty)))
            }
            VExpr::UnaryNeg(x) => {
                let v = self.eval(st, x);
                if !is_int(v.ty) {
                    return v;
                }
                if self.entry {
                    return self.arith(st, "-", &Val::range(VTy::I64, (0, 0)), &v);
                }
                // C computes this in the type of `x`, or in 32 bits if that is narrower.
                let ty = self.narrow(v.ty);
                let neg = self.arith(st, "-", &Val::range(ty, (0, 0)), &v);
                match v.ty {
                    VTy::I64 | VTy::U32 | VTy::U64 => self.fit(neg, ty),
                    // The backends do not agree on these.
                    VTy::U8 | VTy::U16 | VTy::Bool => Val::top(VTy::I64),
                    _ if within(neg.r, type_range(ty)) => Val { ty: VTy::I64, ..neg },
                    _ => Val::top(VTy::I64),
                }
            }
            VExpr::UnaryNot(_) => Val::top(VTy::Bool),
            VExpr::BinOp { op, .. } if flip(op).is_some() || op == "and" || op == "or" => Val::top(VTy::Bool),
            VExpr::BinOp { op, lhs, rhs } => {
                let (a, b) = (self.eval(st, lhs), self.eval(st, rhs));
                if !is_int(a.ty) || !is_int(b.ty) {
                    return Val::top(VTy::F64);
                }
                let v = self.arith(st, op, &a, &b);
                // A square is not negative. `arith` gives the full range of the type if it may wrap.
                if op == "*" && lhs == rhs && v.r != type_range(v.ty) { Val { r: (v.r.0.max(0), v.r.1), lo: [v.lo, vec![Lin::num(0)]].concat(), ..v } } else { v }
            }
            VExpr::Call { name, args } => self.call(st, e, name, args),
            _ => Val::top(VTy::F64),
        }
    }

    /// Keeps `v` if it fits `ty`; otherwise the stored value can be anything.
    fn fit(&self, v: Val, ty: VTy) -> Val {
        if is_int(ty) && is_int(v.ty) && within(v.r, type_range(ty)) { Val { ty, ..v } } else { Val::top(ty) }
    }

    /// The type of C arithmetic on a single `ty`.
    fn narrow(&self, ty: VTy) -> VTy {
        if matches!(ty, VTy::I64 | VTy::U64 | VTy::U32) { ty } else { VTy::I32 }
    }

    /// The type in which an operation on `a` and `b` is computed.
    fn common(&self, a: VTy, b: VTy) -> VTy {
        if !self.entry && (a == VTy::U64 || b == VTy::U64) { VTy::U64 } else { VTy::I64 }
    }

    fn arith(&self, st: &State, op: &str, a: &Val, b: &Val) -> Val {
        let ty = self.common(a.ty, b.ty);
        if self.entry {
            // The wrapper rejects a call for which this leaves its type.
            return self.exact(st, ty, op, a, b).unwrap_or(Val::range(ty, (-INF, INF)));
        }
        // Converting an operand to the common type may already change it.
        if !within(a.r, type_range(ty)) || !within(b.r, type_range(ty)) {
            return Val::top(ty);
        }
        self.exact(st, ty, op, a, b).map_or(Val::top(ty), |v| self.fit(v, ty))
    }

    /// The result before it is stored in `ty`; `None` if nothing is known about it.
    fn exact(&self, st: &State, ty: VTy, op: &str, a: &Val, b: &Val) -> Option<Val> {
        let pairs = |xs: &[Lin], ys: &[Lin], k: i128| -> Vec<Lin> { xs.iter().flat_map(|x| ys.iter().filter_map(move |y| x.add(y, k))).collect() };
        let shifted = |ls: &[Lin], c: i128| -> Vec<Lin> { ls.iter().map(|l| l.clone().plus(c)).collect() };
        let sum = |bhi: &[Lin], blo: &[Lin], k: i128, r: (i128, i128)| {
            let (hi, lo) = (pairs(&a.hi, bhi, k), pairs(&a.lo, blo, k));
            let exact = a.exact.as_ref().zip(b.exact.as_ref()).and_then(|(x, y)| x.add(y, k));
            self.linear(st, ty, exact, few(hi), few(lo), r)
        };
        Some(match op {
            "+" => sum(&b.hi, &b.lo, 1, (a.r.0 + b.r.0, a.r.1 + b.r.1)),
            "-" => sum(&b.lo, &b.hi, -1, (a.r.0 - b.r.1, a.r.1 - b.r.0)),
            "*" if b.r.0 == b.r.1 => self.scaled(st, ty, a, b.r.0),
            "*" if a.r.0 == a.r.1 => self.scaled(st, ty, b, a.r.0),
            "*" => {
                let by = |ls: &[Lin], k: &Val| -> Vec<Lin> { k.exact.iter().filter(|_| k.r.0 >= 0).flat_map(|k| ls.iter().filter_map(|l| self.multiply(st, l, k))).collect() };
                let exact = a.exact.as_ref().zip(b.exact.as_ref()).and_then(|(x, y)| self.multiply(st, x, y));
                self.linear(st, ty, exact, [by(&a.hi, b), by(&b.hi, a)].concat(), [by(&a.lo, b), by(&b.lo, a)].concat(), product_range(a.r, b.r))
            }
            // Generated code rounds towards zero, Python down. The bounds below hold for both.
            "//" if b.r.0 >= 1 => {
                let r = (if a.r.0 >= 0 { a.r.0 / b.r.1 } else { a.r.0.div_euclid(b.r.0) }, a.r.1.max(0) / b.r.0);
                if a.r.0 < 0 {
                    return Some(Val::range(ty, r));
                }
                let mut hi = vec![];
                // `a < v * b` gives `a // b < v`.
                if let Some(d) = b.exact.as_ref().filter(|l| l.c == 0 && l.t.len() == 1 && l.t[0].1 == 1).map(|l| self.stand_in(st, l.t[0].0).unwrap_or(l.t[0].0)) {
                    for (x, s) in self.products.splits.iter().flat_map(|(x, ss)| ss.iter().map(move |s| (x, s))).filter(|(_, s)| s.rest == d) {
                        let over = a.hi.iter().filter_map(|l| l.add(&Lin::var(*x), -1)).map(|l| st.upper(&l, 1)).min().unwrap_or(INF);
                        if over < b.r.0 {
                            hi.push(Lin::var(s.u).plus(if over < 0 { -1 } else { 0 }));
                        }
                    }
                    hi.sort_by_key(|l| (l.t[0].0, l.c));
                }
                let k = b.r.0;
                if k == b.r.1 {
                    hi.extend(a.hi.iter().filter(|l| l.t.iter().all(|p| p.1 % k == 0)).map(|l| Lin { t: l.t.iter().map(|p| (p.0, p.1 / k)).collect(), c: l.c.div_euclid(k) }));
                }
                hi.extend(shifted(&a.hi, if k >= 2 && a.r.0 >= 1 { -1 } else { 0 }));
                let quotient = a.exact.clone().filter(|_| k == b.r.1).map(|l| (k, l));
                Val { quotient, ..Val::closed(ty, hi, vec![], r) }
            }
            "%" if b.r.0 >= 1 => {
                let hi = shifted(&b.hi, -1);
                let most = b.r.1 - 1;
                if a.r.0 >= 0 { Val::closed(ty, [hi, a.hi.clone()].concat(), vec![], (0, most.min(a.r.1))) } else { Val::closed(ty, hi, vec![], (-most, most)) }
            }
            "<<" if b.r.0 == b.r.1 && (0..63).contains(&b.r.0) && a.r.0 >= 0 => self.scaled(st, ty, a, 1 << b.r.0),
            "<<" if b.r.0 >= 0 && b.r.1 < 64 && a.r.0 >= 0 => Val::range(ty, (a.r.0 << b.r.0, a.r.1.saturating_mul(1 << b.r.1).min(INF))),
            ">>" if b.r.0 == b.r.1 && (0..64).contains(&b.r.0) => {
                let r = (a.r.0 >> b.r.0, a.r.1 >> b.r.0);
                let quotient = a.exact.clone().filter(|_| a.r.0 >= 0).map(|l| (1 << b.r.0, l));
                Val { quotient, ..Val::closed(ty, if a.r.0 >= 0 { a.hi.clone() } else { vec![] }, vec![], r) }
            }
            ">>" if b.r.0 >= 0 && b.r.1 < 64 && a.r.0 >= 0 => Val::closed(ty, a.hi.clone(), vec![], (0, a.r.1)),
            "&" if a.r.0 >= 0 || b.r.0 >= 0 => {
                let (mut hi, mut most) = (vec![], i128::MAX);
                for x in [a, b].into_iter().filter(|x| x.r.0 >= 0) {
                    hi.extend(x.hi.iter().cloned());
                    most = most.min(x.r.1);
                }
                Val::closed(ty, hi, vec![], (0, most))
            }
            "|" | "^" if a.r.0 >= 0 && b.r.0 >= 0 => {
                let most = ((a.r.1.max(b.r.1) + 1) as u128).next_power_of_two() as i128 - 1;
                let or = op == "|";
                Val::closed(ty, vec![], if or { [a.lo.clone(), b.lo.clone()].concat() } else { vec![] }, (if or { a.r.0.max(b.r.0) } else { 0 }, most))
            }
            _ => return None,
        })
    }

    /// The variable that facts and products use for `x`: one that equals it throughout, if that is known here.
    fn stands_for(&self, st: &State, x: usize) -> usize {
        self.same.get(&x).copied().filter(|y| st.equal(x, *y)).unwrap_or(x)
    }

    /// The product that equals `x` now, as in `plane = rows * cols`, or the variable that stands for `x`.
    fn stand_in(&self, st: &State, x: usize) -> Option<usize> {
        let y = self.stands_for(st, x);
        if y != x { Some(y) } else { self.products.all.iter().map(|p| p.1).find(|y| *y != x && st.equal(x, *y)) }
    }

    fn expand(&self, st: &State, l: &Lin) -> Lin {
        let mut out = l.clone();
        for &(x, k) in &l.t {
            if let Some(m) = self.stand_in(st, x).and_then(|y| out.replace(x, k, y, 0, 0)) {
                out = m;
            }
        }
        out
    }

    /// The product of two linear forms, if the products of their variables are tracked.
    fn multiply(&self, st: &State, a: &Lin, b: &Lin) -> Option<Lin> {
        let times = |a: &Lin, b: &Lin| {
            b.t.iter().try_fold(a.scale(b.c)?, |sum, &(x, k)| sum.add(&self.products.times(a, &self.products.factors(x))?, k))
        };
        times(&self.expand(st, a), &self.expand(st, b)).or_else(|| times(a, b))
    }

    fn scaled(&self, st: &State, ty: VTy, a: &Val, k: i128) -> Val {
        let each = |ls: &[Lin]| ls.iter().filter_map(|l| l.scale(k)).collect::<Vec<_>>();
        let (x, y) = (a.r.0.saturating_mul(k), a.r.1.saturating_mul(k));
        let (hi, lo) = if k >= 0 { (each(&a.hi), each(&a.lo)) } else { (each(&a.lo), each(&a.hi)) };
        let (mut hi, mut lo) = (hi, lo);
        if let Some((d, l)) = a.quotient.as_ref().filter(|(d, _)| k > 0 && k % d == 0) {
            // `d * (l // d)` lies in `[l - d + 1, l]`.
            hi.extend(l.scale(k / d));
            lo.extend(l.clone().plus(1 - d).scale(k / d));
        }
        self.linear(st, ty, a.exact.as_ref().and_then(|l| l.scale(k)), hi, lo, (x.min(y).max(-INF), x.max(y).min(INF)))
    }

    /// A value with the given bounds; `r` is improved with what `st` knows about them.
    fn linear(&self, st: &State, ty: VTy, exact: Option<Lin>, hi: Vec<Lin>, lo: Vec<Lin>, r: (i128, i128)) -> Val {
        let r = (r.0.max(-INF), r.1.min(INF));
        let depth = |l: &Lin| if l.t.iter().any(|p| self.products.splits.contains_key(&p.0)) { 2 } else { 1 };
        let bounds = |ls: &[Lin], up: bool| ls.iter().chain(&exact).map(|l| if up { st.upper(l, depth(l)) } else { st.lower(l, depth(l)) }).collect::<Vec<_>>();
        let most = bounds(&hi, true).into_iter().fold(r.1, i128::min);
        let least = bounds(&lo, false).into_iter().fold(r.0, i128::max);
        match exact {
            Some(l) => {
                // `row + j` with `row = i * n` also has the bounds of `i * n + j`.
                let (mut r, m) = ((least, most), self.expand(st, &l));
                if m != l && l.t.len() > 1 {
                    r = (r.0.max(st.lower(&m, 2)), r.1.min(st.upper(&m, 2)));
                }
                Val::exact(ty, l, r)
            }
            None => Val::closed(ty, hi, lo, (least, most)),
        }
    }

    fn call(&self, st: &State, e: &VExpr, name: &str, args: &[VExpr]) -> Val {
        let Some(a) = args.first().map(|x| self.eval(st, x)) else { return Val::top(VTy::F64) };
        let word = |v: &Val| self.fit(v.clone(), VTy::I64);
        match name {
            "min" | "max" if args.len() == 2 => {
                let b = self.eval(st, &args[1]);
                if !is_int(a.ty) || !is_int(b.ty) {
                    return Val::top(VTy::F64);
                }
                let (a, b) = (word(&a), word(&b));
                // `max(a, b) <= u` needs both operands below `u`, `min(a, b) <= u` only one. Lower bounds mirror this.
                let both = |x: &Val, y: &Val, up: bool| -> Vec<Lin> {
                    let (own, other) = if up { (&x.hi, &y.hi) } else { (&x.lo, &y.lo) };
                    let holds = |l: &Lin| other.iter().any(|o| if up { o.add(l, -1) } else { l.add(o, -1) }.is_some_and(|d| st.upper(&d, 1) <= 0));
                    own.iter().filter(|l| holds(l)).cloned().collect()
                };
                let all = |x: &[Lin], y: &[Lin]| [x, y].concat();
                let (hi, lo, r) = if name == "max" {
                    ([both(&a, &b, true), both(&b, &a, true)].concat(), all(&a.lo, &b.lo), (a.r.0.max(b.r.0), a.r.1.max(b.r.1)))
                } else {
                    (all(&a.hi, &b.hi), [both(&a, &b, false), both(&b, &a, false)].concat(), (a.r.0.min(b.r.0), a.r.1.min(b.r.1)))
                };
                Val::closed(VTy::I64, hi, lo, r)
            }
            "abs" if is_int(a.ty) => {
                if a.r.1 > i64::MAX as i128 {
                    return Val::top(a.ty);
                }
                if a.r.0 >= 0 {
                    return a;
                }
                let most = a.r.1.max(-a.r.0);
                let least = if a.r.1 < 0 { -a.r.1 } else { 0 };
                self.fit(Val::range(a.ty, (least, most)), a.ty)
            }
            // The shift works on the 64-bit pattern, and the result is read as a signed number.
            "ushr" if args.len() == 2 => {
                let (a, k) = (word(&a), self.eval(st, &args[1]));
                if !is_int(k.ty) || k.r.0 < 0 || k.r.1 > 63 {
                    Val::top(VTy::I64)
                } else if a.r.0 >= 0 {
                    Val::closed(VTy::I64, a.hi.clone(), vec![], (a.r.0 >> k.r.1, a.r.1 >> k.r.0))
                } else if k.r.0 >= 1 {
                    Val::range(VTy::I64, (0, (1 << (64 - k.r.0)) - 1))
                } else {
                    Val::top(VTy::I64)
                }
            }
            "popcount" | "ctz" => Val::range(VTy::I64, (0, 64)),
            // Reverses the low `n` bits and drops the others.
            "bitrev" => match args.get(1) {
                Some(VExpr::Int(n @ 1..=16)) => Val::range(VTy::I64, (0, (1 << n) - 1)),
                _ => Val::top(VTy::I64),
            },
            "isfinite" | "isnan" | "isinf" => Val::top(VTy::Bool),
            _ => match cast_ty(name) {
                // The wrapper leaves casts out.
                Some(_) if self.entry => a,
                Some(ty) if !is_int(a.ty) && is_int(ty) => Val::range(ty, self.casts.proved(e, ty).filter(|_| int_cast(name).is_some()).unwrap_or(type_range(ty))),
                Some(ty) => self.fit(a, ty),
                None => Val::top(VTy::F64),
            },
        }
    }

    // ---------------------------------------------------------------- conditions

    /// Narrows `st` to the states where `c` evaluates to `truth`. Returns false if there are none.
    fn refine(&self, st: &mut State, c: &VExpr, truth: bool) -> bool {
        match c {
            VExpr::Bool(b) => *b == truth,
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
                let ty = self.common(a.ty, b.ty);
                // A comparison sees the operands after conversion to their common type.
                // The wrapper computes preconditions exactly, or rejects the call.
                let exact = self.entry && ty == VTy::I64;
                if !is_int(a.ty) || !is_int(b.ty) || !(exact || within(a.r, type_range(ty)) && within(b.r, type_range(ty))) {
                    return true;
                }
                let op = match (op.as_str(), truth) {
                    ("<", true) | (">=", false) => "<",
                    ("<=", true) | (">", false) => "<=",
                    (">", true) | ("<=", false) => ">",
                    (">=", true) | ("<", false) => ">=",
                    ("==", true) | ("!=", false) => "==",
                    ("!=", true) | ("==", false) => "!=",
                    _ => return true,
                };
                // `x <= y` holds for every lower bound of `x` and upper bound of `y`.
                let le = |st: &mut State, x: &Val, y: &Val, c: i128| {
                    for l in x.lo.iter().flat_map(|p| y.hi.iter().filter_map(move |q| p.add(q, -1))) {
                        st.assume(&l.plus(c));
                    }
                };
                match op {
                    "<" => le(st, &a, &b, 1),
                    "<=" => le(st, &a, &b, 0),
                    ">" => le(st, &b, &a, 1),
                    ">=" => le(st, &b, &a, 0),
                    "==" => {
                        le(st, &a, &b, 0);
                        le(st, &b, &a, 0);
                    }
                    _ => {
                        // `x != y` moves a bound that equals the excluded value.
                        if let Some(d) = a.exact.as_ref().zip(b.exact.as_ref()).and_then(|(x, y)| x.add(y, -1)) {
                            if st.upper(&d, 1) == 0 {
                                le(st, &a, &b, 1);
                            } else if st.lower(&d, 1) == 0 {
                                le(st, &b, &a, 1);
                            }
                        }
                    }
                }
                st.feasible()
            }
            // `len(buf) == r * c`, with neither of them negative.
            VExpr::Call { name, args } if self.entry && name == "shape_2d" && args.len() == 3 => {
                let VExpr::Var(buf) = &args[0] else { return true };
                let bin = |op: &str, l: VExpr, r: VExpr| VExpr::BinOp { op: op.into(), lhs: Box::new(l), rhs: Box::new(r) };
                let size = bin("*", args[1].clone(), args[2].clone());
                args[1..].iter().all(|a| self.refine(st, &bin(">=", a.clone(), VExpr::Int(0)), true)) && self.refine(st, &bin("==", VExpr::Len(buf.clone()), size), true)
            }
            _ => true,
        }
    }

    /// True if `c` is proved in `st`.
    fn holds(&self, st: &State, c: &VExpr) -> bool {
        match c {
            VExpr::Bool(b) => *b,
            VExpr::BinOp { op, lhs, rhs } if op == "and" => self.holds(st, lhs) && self.holds(st, rhs),
            VExpr::BinOp { op, lhs, rhs } if op == "or" => self.holds(st, lhs) || self.holds(st, rhs),
            VExpr::BinOp { op, lhs, rhs } => {
                let (a, b) = (self.eval(st, lhs), self.eval(st, rhs));
                let t = type_range(self.common(a.ty, b.ty));
                if !is_int(a.ty) || !is_int(b.ty) || !within(a.r, t) || !within(b.r, t) {
                    return false;
                }
                let le = |x: &Val, y: &Val, c: i128| self.most_between(st, x, y) + c <= 0;
                match op.as_str() {
                    "<" => le(&a, &b, 1),
                    "<=" => le(&a, &b, 0),
                    ">" => le(&b, &a, 1),
                    ">=" => le(&b, &a, 0),
                    "==" => le(&a, &b, 0) && le(&b, &a, 0),
                    "!=" => le(&a, &b, 1) || le(&b, &a, 1),
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// The largest value of `x - y`.
    fn most_between(&self, st: &State, x: &Val, y: &Val) -> i128 {
        let sides = x.hi.iter().flat_map(|p| y.lo.iter().filter_map(move |q| p.add(q, -1)));
        sides.map(|l| (self.expand(st, &l), l)).map(|(m, l)| if m == l { st.upper(&l, 2) } else { st.upper(&l, 2).min(st.upper(&m, 2)) }).chain([x.r.1 - y.r.0]).min().unwrap_or(INF)
    }

    // ---------------------------------------------------------------- obligations

    fn push(&mut self, s: &VStmt, rule: Result<String, Failure>, vc: Option<Vc>) {
        self.reports[self.ids[&(s as *const VStmt)]].checks.push(Check { rule, vc });
    }

    /// Records the obligations of `e` in the order in which it is evaluated.
    fn check_expr(&mut self, s: &VStmt, st: &State, e: &VExpr) {
        if !self.recording {
            return;
        }
        for x in children(e) {
            self.check_expr(s, st, x);
        }
        match e {
            VExpr::Index { .. } | VExpr::Index2D { .. } | VExpr::Index3D { .. } => self.check_bounds(s, st, e),
            VExpr::UnaryNeg(x) => {
                let v = self.eval(st, x);
                if is_int(v.ty) {
                    self.check_arith(s, st, "-", &Val::range(v.ty, (0, 0)), &v, None, e);
                }
            }
            VExpr::BinOp { op, lhs, rhs } if flip(op).is_none() && op != "and" && op != "or" => {
                let (a, b) = (self.eval(st, lhs), self.eval(st, rhs));
                if is_int(a.ty) && is_int(b.ty) {
                    self.check_op(s, st, op, &a, &b, None, e, rhs);
                } else if !matches!(op.as_str(), "+" | "-" | "*" | "/") {
                    for (v, x) in [(&a, lhs), (&b, rhs)] {
                        self.check_int(s, v, x, &format!("`{op}` needs integers"));
                    }
                }
            }
            VExpr::Call { name, args } if name == "ushr" && args.len() == 2 => {
                let k = self.eval(st, &args[1]);
                self.check_shift(s, &k, &args[1]);
                self.need_ints(s, st, name, args);
            }
            VExpr::Call { name, args } if matches!(name.as_str(), "popcount" | "ctz" | "bitrev") => self.need_ints(s, st, name, args),
            VExpr::Call { name, args } if args.len() == 1 => {
                if let Some(ty) = int_cast(name).filter(|_| !is_int(self.eval(st, &args[0]).ty)) {
                    self.check_cast(s, e, name, ty, &args[0]);
                }
            }
            _ => {}
        }
    }

    /// C11 leaves the conversion undefined unless the integer type can hold the integral part.
    fn check_cast(&mut self, s: &VStmt, e: &VExpr, name: &str, ty: VTy, x: &VExpr) {
        let (min, max) = type_range(ty);
        let t = format!("{ty:?}").to_lowercase();
        let proved = self.casts.proved(e, ty).or(self.casts.dead(s).then_some((min, max)));
        let rule = match proved {
            Some((lo, hi)) => Ok(format!("CAST_FLOAT_INT {t} LO {lo} HI {hi}")),
            None => {
                let x = show_expr(x);
                let (least, most) = float_limits(ty);
                let nan = if self.casts.may_be_nan(e) { format!(". That keeps NaN, so also replace it with `if isnan(...)`, or add `requires(finite(...))` or `requires(all_in(buf, lo, hi))` for the input") } else { String::new() };
                Err(Failure {
                    code: "CAST_OUT_OF_RANGE",
                    message: format!("`{name}({x})` may be undefined: `{x}` is not proved to be a number that fits {t}"),
                    detail: format!("`{x}` is in {}; {t} holds [{min}, {max}]", self.casts.show_operand(e)),
                    values: vec![],
                    hint: format!("limit `{x}` before the cast, e.g. with `min(max({x}, {least:?}), {most:?})`{nan}"),
                    buf: None,
                })
            }
        };
        let vc = proved.filter(|_| self.vcs).map(|r| ranges_vc(&[("r.x", r)], &format!("(and (<= {} r.x) (<= r.x {}))", smt_num(min), smt_num(max))));
        self.push(s, rule, vc);
    }

    /// Rejects a float where an integer is needed. Only a cast converts one.
    fn check_int(&mut self, s: &VStmt, v: &Val, e: &VExpr, what: &str) {
        if self.recording && !is_int(v.ty) {
            let e = show_expr(e);
            self.push(s, Err(Failure { code: "TYPE_MISMATCH", message: format!("{what}, but `{e}` is a float"), detail: String::new(), values: vec![], hint: format!("convert it with a cast, e.g. `i64({e})`"), buf: None }), None);
        }
    }

    fn need_ints(&mut self, s: &VStmt, st: &State, name: &str, args: &[VExpr]) {
        for x in args {
            self.check_int(s, &self.eval(st, x), x, &format!("`{name}` needs integers"));
        }
    }

    /// `to` is the variable's type in `x op= e`, where the operation is computed in that type.
    #[allow(clippy::too_many_arguments)]
    fn check_op(&mut self, s: &VStmt, st: &State, op: &str, a: &Val, b: &Val, to: Option<VTy>, e: &VExpr, rhs: &VExpr) {
        match op {
            "+" | "-" | "*" => self.check_arith(s, st, op, a, b, to, e),
            "/" | "//" | "%" => {
                let ty = self.common(a.ty, b.ty);
                let d = show_expr(rhs);
                let wraps = ty == VTy::I64 && a.r.0 <= i64::MIN as i128 && b.r.0 <= -1 && b.r.1 >= -1;
                let rule = if b.r.0 <= 0 && b.r.1 >= 0 {
                    Err(Failure {
                        code: "DIV_BY_ZERO",
                        message: format!("integer divisor `{d}` interval [{}, {}] may be zero", b.r.0, b.r.1),
                        detail: format!("{d} = 0"),
                        values: vec![(d.clone(), "0".into())],
                        hint: format!("add `requires({d} >= 1)`"),
                        buf: None,
                    })
                } else if wraps || !within(b.r, type_range(ty)) || !within(a.r, type_range(ty)) {
                    Err(overflow(op, a.r, b.r, None, ty, e))
                } else {
                    Ok(format!("DIV_NONZERO_INT LO {} HI {}", b.r.0, b.r.1))
                };
                let vc = self.vcs.then(|| ranges_vc(&[("r.d", b.r)], "(not (= r.d 0))"));
                self.push(s, rule, vc);
            }
            "<<" | ">>" => self.check_shift(s, b, rhs),
            _ => {}
        }
    }

    fn check_shift(&mut self, s: &VStmt, k: &Val, e: &VExpr) {
        if k.r.0 < 0 || k.r.1 > 63 {
            let e = show_expr(e);
            let message = format!("shift amount `{e}` interval [{}, {}] outside safe [0, 63]", k.r.0, k.r.1);
            let detail = format!("shift = {}", if k.r.0 < 0 { k.r.0 } else { k.r.1 });
            self.push(s, Err(Failure { code: "SHIFT_OVERFLOW", message, detail, values: vec![], hint: format!("limit `{e}` to 0..63"), buf: None }), None);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_arith(&mut self, s: &VStmt, st: &State, op: &str, a: &Val, b: &Val, to: Option<VTy>, e: &VExpr) {
        let ty = self.common(a.ty, b.ty);
        let target = type_range(to.unwrap_or(ty));
        let exact = self.exact(st, ty, op, a, b).map_or((-INF, INF), |v| v.r);
        // What the operand ranges alone say.
        let (name, sign, plain) = match op {
            "+" => ("add", "+", (a.r.0 + b.r.0, a.r.1 + b.r.1)),
            "-" => ("sub", "-", (a.r.0 - b.r.1, a.r.1 - b.r.0)),
            _ => ("mul", "*", product_range(a.r, b.r)),
        };
        let operands = within(a.r, type_range(ty)) && within(b.r, type_range(ty)) && (to.is_none() || within(b.r, target));
        let rule = if operands && within(plain, target) {
            Ok(format!("OVERFLOW_INT {name} A {} {} B {} {} TARGET {} {}", a.r.0, a.r.1, b.r.0, b.r.1, target.0, target.1))
        } else if operands && within(exact, target) {
            Ok(format!("OVERFLOW_REL {name} LO {} HI {} TARGET {} {}", exact.0, exact.1, target.0, target.1))
        } else {
            Err(overflow(op, a.r, b.r, Some(exact), to.unwrap_or(ty), e))
        };
        let vc = self.vcs.then(|| {
            let goal = |x: &str| format!("(and (<= {} {x}) (<= {x} {}))", smt_num(target.0), smt_num(target.1));
            if within(plain, target) { ranges_vc(&[("r.a", a.r), ("r.b", b.r)], &goal(&format!("({sign} r.a r.b)"))) } else { self.vc(st, &[e], |t| goal(&t[0])) }
        });
        self.push(s, rule, vc);
    }

    /// The index expressions of an access, with the length that limits each.
    fn axes<'e>(&self, access: &'e VExpr) -> (String, Vec<(&'static str, &'e VExpr)>) {
        match access {
            VExpr::Index { buf, index } => (buf.clone(), vec![("len", index)]),
            VExpr::Index2D { buf, row, col } => (buf.clone(), vec![("rows", row), ("cols", col)]),
            VExpr::Index3D { buf, i0, i1, i2 } => (buf.clone(), vec![("dim0", i0), ("dim1", i1), ("dim2", i2)]),
            _ => (String::new(), vec![]),
        }
    }

    fn check_bounds(&mut self, s: &VStmt, st: &State, access: &VExpr) {
        let (buf, axes) = self.axes(access);
        let mut proved = vec![];
        for (dim, index) in &axes {
            let size_of = dim_expr(dim, &buf);
            let (v, size) = (self.eval(st, index), self.eval(st, &size_of));
            let least = v.lo.iter().map(|l| st.lower(l, 2)).fold(v.r.0, i128::max);
            // Smallest distance from the index to the end.
            let slack = -self.most_between(st, &v, &size);
            if is_int(v.ty) && least >= 0 && slack >= 1 {
                proved.push((least, v.r.1, size.r.0, slack));
                continue;
            }
            let (shown, limit) = (show_expr(index), show_expr(&size_of));
            let message = match (axes.len(), *dim) {
                (1, _) => format!("potential out-of-bounds access `{}`", show_expr(access)),
                (2, d) => format!("potential 2D {} out-of-bounds `{}`", &d[..3], show_expr(access)),
                (_, d) => format!("potential 3D {d} out-of-bounds `{}`", show_expr(access)),
            };
            let side = |x: i128| if x.abs() >= INF / 2 { "unlimited".to_string() } else { x.to_string() };
            let distance = if slack <= -INF / 2 { String::new() } else { format!(", and up to {} past `{limit} - 1`", 1 - slack) };
            let failure = Failure {
                code: "OUT_OF_BOUNDS",
                message,
                detail: format!("cannot prove 0 <= {shown} < {limit} (the index is in [{}, {}]{distance})", side(least), side(v.r.1)),
                values: vec![],
                hint: self.bounds_hint(st, dim, &buf, &v, &shown),
                buf: (axes.len() == 1).then(|| buf.clone()),
            };
            let vc = self.vc(st, &[index, &size_of], |t| format!("(and (<= 0 {}) (< {} {}))", t[0], t[0], t[1]));
            self.push(s, Err(failure), Some(vc));
            return;
        }
        let rule = match proved[..] {
            [(lo, hi, len, _)] if hi < len => format!("BOUNDS_INT {buf} LO {lo} HI {hi} LEN_MIN {len}"),
            [(lo, _, _, slack)] => format!("BOUNDS_REL {buf} IDX_LO {lo} OFF 0 UPPER_SLACK {slack}"),
            [r, c] => format!("BOUNDS_2D {buf} ROW_LO {} ROW_SLACK {} COL_LO {} COL_SLACK {} STRIDE_MIN {}", r.0, r.3, c.0, c.3, c.2.max(1)),
            [x, y, z] => format!("BOUNDS_3D {buf} D0_LO {} D0_SLACK {} D1_LO {} D1_SLACK {} D2_LO {} D2_SLACK {}", x.0, x.3, y.0, y.3, z.0, z.3),
            _ => return,
        };
        let vc = self.vcs.then(|| {
            let sizes: Vec<VExpr> = axes.iter().map(|(d, _)| dim_expr(d, &buf)).collect();
            let terms: Vec<&VExpr> = axes.iter().map(|a| a.1).chain(&sizes).collect();
            let k = axes.len();
            self.vc(st, &terms, |t| format!("(and {})", (0..k).map(|i| format!("(<= 0 {}) (< {} {})", t[i], t[i], t[k + i])).collect::<Vec<_>>().join(" ")))
        });
        self.push(s, Ok(rule), vc);
    }

    fn bounds_hint(&self, st: &State, dim: &str, buf: &str, v: &Val, shown: &str) -> String {
        if let Some(l) = &v.exact {
            if dim == "len" && l.t.len() == 1 && l.c > 0 {
                return format!("tighten loop upper bound by `{0}` (e.g. `range(0, len({buf}) - {0})`) or guard `{shown} < len({buf})`", l.c);
            }
            // The index stays within the same dimension of another buffer.
            let others = self.shown.iter().enumerate().filter_map(|(x, n)| n.split_once(' ').filter(|(d, b)| *d == dim && *b != buf).map(|(_, b)| (x, b)));
            for (x, other) in others {
                if l.add(&Lin::var(x), -1).is_some_and(|d| st.upper0(&d) <= -1) {
                    let eq = format!("requires({dim}({buf}) == {dim}({other}))");
                    return if dim == "len" { format!("add `{eq}` (or `requires(len({buf}) >= len({other}))`)") } else { format!("add `{eq}`") };
                }
            }
        }
        format!("add a precondition ensuring `0 <= {shown} < {dim}({buf})`")
    }

    /// The claim `goal(terms)` in state `st`, negated, as an SMT problem.
    fn vc(&self, st: &State, exprs: &[&VExpr], goal: impl Fn(&[String]) -> String) -> Vc {
        let mut used = BTreeSet::new();
        let mut extra = vec![];
        let terms: Vec<String> = exprs.iter().map(|e| self.smt(st, e, &mut used, &mut extra)).collect();
        let direct = used.clone();
        for _ in 0..2 {
            for f in st.facts.iter().filter(|f| f.t.iter().any(|p| used.contains(&p.0))).collect::<Vec<_>>() {
                used.extend(f.t.iter().map(|p| p.0));
            }
            // `len(c)`, if it equals `m * n`.
            used.extend((1..self.shown.len()).filter(|y| used.iter().any(|x| st.equal(*x, *y))).collect::<Vec<_>>());
            for (of, x) in &self.products.all {
                if used.contains(x) || of.iter().all(|v| used.contains(v)) {
                    used.insert(*x);
                    used.extend(of);
                }
            }
        }
        let name = |x: usize| if self.shown[x].is_empty() { format!("p.{x}") } else { format!("v.{}", self.shown[x].replace(' ', "_")) };
        let sum = |l: &Lin| format!("(+ {} {})", l.t.iter().map(|(x, a)| format!("(* {} {})", smt_num(*a), name(*x))).collect::<Vec<_>>().join(" "), smt_num(l.c));
        let mut text = String::new();
        for x in &used {
            text += &format!("(declare-const {} Int)\n", name(*x));
        }
        for (of, x) in self.products.all.iter().filter(|p| used.contains(&p.1)) {
            text += &format!("(assert (= {} (* {})))\n", name(*x), of.iter().map(|v| name(*v)).collect::<Vec<_>>().join(" "));
        }
        for &x in &used {
            let r = st.range(x);
            for (bound, op) in [(r.0, ">="), (r.1, "<=")] {
                if bound.abs() < INF / 2 {
                    text += &format!("(assert ({op} {} {}))\n", name(x), smt_num(bound));
                }
            }
            for &y in used.iter().filter(|y| **y != x) {
                let d = st.diff(x, y);
                if d < INF / 2 && d < r.1.saturating_sub(st.range(y).0) {
                    text += &format!("(assert (<= (- {} {}) {}))\n", name(x), name(y), smt_num(d));
                }
            }
        }
        for f in st.facts.iter().filter(|f| f.t.iter().all(|p| used.contains(&p.0))) {
            text += &format!("(assert (<= {} 0))\n", sum(f));
        }
        for (x, v) in &extra {
            text += &format!("(declare-const {x} Int)\n(assert (and (<= {} {x}) (<= {x} {})))\n", smt_num(v.r.0), smt_num(v.r.1));
            for (ls, op) in [(&v.hi, "<="), (&v.lo, ">=")] {
                for l in ls.iter().filter(|l| !l.t.is_empty() && l.t.iter().all(|p| used.contains(&p.0))) {
                    text += &format!("(assert ({op} {x} {}))\n", sum(l));
                }
            }
        }
        text += &format!("(assert (not {}))\n", goal(&terms));
        let mut shown: Vec<(String, String)> = direct.iter().filter(|x| !self.shown[**x].is_empty()).map(|x| (self.shown[*x].replace(' ', "_"), name(*x))).collect();
        if !shown.iter().any(|(_, t)| *t == terms[0]) {
            shown.push(("_idx".into(), terms[0].clone()));
        }
        Vc { text, terms: shown }
    }

    /// `e` as an SMT term. What has no exact counterpart becomes a constant in `extra` with its known range.
    fn smt(&self, st: &State, e: &VExpr, used: &mut BTreeSet<usize>, extra: &mut Vec<(String, Val)>) -> String {
        let v = self.eval(st, e);
        if let (VExpr::Var(_), Some([(x, 1)])) | (VExpr::Len(_) | VExpr::Rows(_) | VExpr::Cols(_) | VExpr::Dim0(_) | VExpr::Dim1(_) | VExpr::Dim2(_), Some([(x, 1)])) = (e, v.exact.as_ref().map(|l| &l.t[..])) {
            used.insert(*x);
            return format!("v.{}", self.shown[*x].replace(' ', "_"));
        }
        match e {
            VExpr::Int(k) => return smt_num(*k),
            // Nothing wraps if the result fits, and rounding does not matter for values that are not negative.
            VExpr::BinOp { op, lhs, rhs } if v.r != type_range(v.ty) && matches!(op.as_str(), "+" | "-" | "*" | "//" | "%") => {
                let (a, b) = (self.eval(st, lhs), self.eval(st, rhs));
                let sign = match op.as_str() {
                    "//" | "%" if a.r.0 < 0 || b.r.0 < 1 => None,
                    "//" => Some("div"),
                    "%" => Some("mod"),
                    other => Some(other),
                };
                if let Some(sign) = sign {
                    let (l, r) = (self.smt(st, lhs, used, extra), self.smt(st, rhs, used, extra));
                    return format!("({sign} {l} {r})");
                }
            }
            _ => {}
        }
        let x = format!("t.{}", extra.len());
        extra.push((x.clone(), v));
        x
    }

    // ---------------------------------------------------------------- statements

    fn block(&mut self, stmts: &[VStmt], mut st: State) -> Option<State> {
        for s in stmts {
            st = self.stmt(s, st)?;
        }
        Some(st)
    }

    fn stmt(&mut self, s: &VStmt, mut st: State) -> Option<State> {
        if self.recording {
            self.reports[self.ids[&(s as *const VStmt)]].reachable = true;
        }
        match s {
            VStmt::Let { name, value, .. } => {
                self.check_expr(s, &st, value);
                if self.types.get(name).is_some_and(|t| t.is_int()) {
                    self.check_int(s, &self.eval(&st, value), value, &format!("`{name}` is an integer"));
                }
                self.assign(&mut st, name, value);
            }
            VStmt::AugAssign { name, .. } => {
                let casts = self.casts;
                let Some(full @ VExpr::BinOp { op, lhs, rhs }) = casts.whole.get(&(s as *const VStmt)) else { return None };
                self.check_expr(s, &st, rhs);
                if self.recording {
                    let (a, b) = (self.eval(&st, lhs), self.eval(&st, rhs));
                    if is_int(a.ty) && is_int(b.ty) {
                        self.check_op(s, &st, op, &a, &b, Some(a.ty), full, rhs);
                    } else if is_int(a.ty) {
                        self.check_int(s, &b, rhs, &format!("`{name}` is an integer"));
                    } else if !matches!(op.as_str(), "+" | "-" | "*" | "/") {
                        self.check_int(s, &a, lhs, &format!("`{op}` needs integers"));
                    }
                }
                self.assign(&mut st, name, full);
            }
            VStmt::LocalArray { name, len, .. } => {
                if let Some(&x) = self.names.get(&format!("len {name}")) {
                    self.store(&mut st, x, &Val::range(VTy::I64, (*len as i128, *len as i128)));
                }
                if let Some(&i) = self.buffers.get(name) {
                    st.elems[i] = (0, 0);
                }
            }
            VStmt::IndexAssign { buf, value, .. } | VStmt::Index2DAssign { buf, value, .. } | VStmt::Index3DAssign { buf, value, .. } => {
                let casts = self.casts;
                self.check_expr(s, &st, casts.whole.get(&(s as *const VStmt))?);
                self.check_expr(s, &st, value);
                if let Some(&i) = self.buffers.get(buf) {
                    self.check_int(s, &self.eval(&st, value), value, &format!("`{buf}` holds integers"));
                    let ty = self.types[buf].elem().map_or(VTy::I64, elem_ty);
                    st.elems[i] = hull(st.elems[i], self.fit(self.eval(&st, value), ty).r);
                }
            }
            VStmt::If { cond, then_body, else_body, .. } => {
                self.check_expr(s, &st, cond);
                let (mut t, mut e) = (st.clone(), st);
                let (tk, ek) = (self.refine(&mut t, cond, true), self.refine(&mut e, cond, false));
                let t = if tk { self.block(then_body, t) } else { None };
                let e = if ek { self.block(else_body, e) } else { None };
                return join_opt(t, e);
            }
            VStmt::ForRange { var, start, end, step, parallel, body, .. } => {
                for e in [start, end] {
                    self.check_expr(s, &st, e);
                    self.check_int(s, &self.eval(&st, e), e, "`range` needs integers");
                }
                return self.for_range(s, st, var, start, end, step.unwrap_or(1) as i128, *parallel, body);
            }
            VStmt::While { cond, invariants, decreases, body, .. } => {
                let mut shaky = vec![];
                if self.recording {
                    for inv in invariants {
                        self.check_expr(s, &st, inv);
                        shaky.push(!self.holds(&st, inv));
                    }
                }
                return self.looped(s, st, Head::While { cond, decreases: decreases.as_ref() }, None, invariants, &shaky, body);
            }
            VStmt::Break | VStmt::Continue => {
                if let Some((brk, cont)) = self.jumps.last_mut() {
                    let slot = if matches!(s, VStmt::Break) { brk } else { cont };
                    *slot = join_opt(slot.take(), Some(st));
                }
                return None;
            }
            VStmt::Return { value, .. } => {
                value.iter().for_each(|v| self.check_expr(s, &st, v));
                self.check_return(s, &st, value.as_slice());
                return None;
            }
            VStmt::ReturnTuple { values, .. } => {
                values.iter().for_each(|v| self.check_expr(s, &st, v));
                self.check_return(s, &st, values);
                return None;
            }
        }
        Some(st)
    }

    /// `x := v`, together with the products that contain `x`.
    fn store(&self, st: &mut State, x: usize, v: &Val) {
        let Some(products) = self.within.get(&x) else { return st.set(x, v) };
        let mentions = |l: &Lin| l.t.iter().any(|p| products.contains(&p.0));
        // If `v` is written in terms of these products, `x` has to change first, and they keep only a range.
        let first = v.hi.iter().chain(&v.lo).any(mentions);
        let new: Vec<(usize, Val)> = products
            .iter()
            .map(|&p| {
                let mut rest = self.products.factors(p);
                let at = rest.iter().position(|y| *y == x).unwrap_or(0);
                rest.remove(at);
                let r = rest.iter().fold(v.r, |r, y| product_range(r, if *y == x { v.r } else { st.range(*y) }));
                let exact = v.exact.as_ref().filter(|_| !first && !rest.contains(&x)).and_then(|l| self.products.times(l, &rest));
                (p, exact.map_or(Val::range(VTy::I64, r), |l| Val::exact(VTy::I64, l, r)))
            })
            .collect();
        if first {
            st.set(x, v);
        }
        for (p, v) in &new {
            st.set(*p, v);
        }
        if !first {
            st.set(x, v);
        }
    }

    fn assign(&mut self, st: &mut State, name: &str, value: &VExpr) {
        let Some(&x) = self.names.get(name) else { return };
        let v = self.fit(self.eval(st, value), self.types[name]);
        let delta = self.added(st, name, value);
        for f in &mut self.frames {
            let times = f.inner.iter().try_fold(1i128, |p, n| n.and_then(|n| p.checked_mul(n)));
            let d = f.deltas.entry(name.to_string()).or_insert(Delta { bounded: true, reset: None, neg: 0, pos: 0 });
            match (delta, times) {
                (Some((lo, hi)), Some(times)) => {
                    d.neg = d.neg.saturating_add(times.saturating_mul(lo.min(0)));
                    d.pos = d.pos.saturating_add(times.saturating_mul(hi.max(0)));
                }
                (Some(_), None) => d.bounded = false,
                (None, _) => d.reset = Some(d.reset.map_or(v.r, |r| hull(r, v.r))),
            }
        }
        // The divisor and dividend of `x = a // b`, unless they change with `x`.
        let exact_of = |e: &VExpr| self.eval(st, e).exact.filter(|l| l.coef(x) == 0 && !self.within.get(&x).is_some_and(|ps| l.t.iter().any(|p| ps.contains(&p.0))));
        let parts = match value {
            VExpr::BinOp { op, lhs, rhs } if op == "//" && v.quotient.is_none() && self.eval(st, lhs).r.0 >= 0 && self.eval(st, rhs).r.0 >= 1 => exact_of(lhs).zip(exact_of(rhs)),
            _ => None,
        };
        self.store(st, x, &v);
        // `q = a // b` gives `q * b <= a <= q * b + b - 1`.
        let around = match (&v.quotient, parts) {
            (Some((k, a)), _) if a.coef(x) == 0 => Lin::var(x).scale(*k).map(|qb| (qb, a.clone(), Lin::num(*k))),
            (None, Some((a, b))) => self.multiply(st, &Lin::var(x), &b).map(|qb| (qb, a, b)),
            _ => None,
        };
        if let Some((qb, a, b)) = around {
            for l in [qb.add(&a, -1), a.add(&qb, -1).and_then(|l| l.add(&b, -1)).map(|l| l.plus(1))].into_iter().flatten() {
                st.assume(&l);
            }
        }
    }

    /// The range of `e` if `value` is `target + e`. Negative and positive parts are kept apart, so that
    /// the sum after any prefix of the additions is covered too.
    fn added(&self, st: &State, target: &str, value: &VExpr) -> Option<(i128, i128)> {
        let other = |x: &VExpr| {
            let v = self.eval(st, x);
            is_int(v.ty).then_some(v.r)
        };
        match value {
            VExpr::Var(v) if v == target => Some((0, 0)),
            VExpr::BinOp { op, lhs, rhs } if op == "+" => {
                let (d, e) = self.added(st, target, lhs).zip(other(rhs)).or_else(|| self.added(st, target, rhs).zip(other(lhs)))?;
                Some((d.0 + e.0.min(0), d.1 + e.1.max(0)))
            }
            VExpr::BinOp { op, lhs, rhs } if op == "-" => {
                let (d, e) = self.added(st, target, lhs).zip(other(rhs))?;
                Some((d.0 - e.1.max(0), d.1 - e.0.min(0)))
            }
            _ => None,
        }
    }

    /// `name` may hold anything from here on.
    fn forget(&mut self, st: &mut State, name: &str) {
        if let Some(&i) = self.buffers.get(name) {
            st.elems[i] = self.elem_range(name);
        }
        let Some(&x) = self.names.get(name) else { return };
        self.store(st, x, &Val::top(self.types[name]));
        for f in &mut self.frames {
            f.deltas.insert(name.to_string(), Delta { bounded: false, reset: None, neg: 0, pos: 0 });
        }
    }

    // ---------------------------------------------------------------- loops

    #[allow(clippy::too_many_arguments)]
    fn for_range(&mut self, s: &VStmt, mut st: State, var: &str, start: &VExpr, end: &VExpr, step: i128, parallel: bool, body: &[VStmt]) -> Option<State> {
        let (a, b) = (self.fit(self.eval(&st, start), VTy::I64), self.fit(self.eval(&st, end), VTy::I64));
        let writes = collect_writes(body);
        // `i + step` must not wrap past the limit.
        let wraps = step < 1 || b.r.1 + step - 1 > i64::MAX as i128;
        if wraps && self.recording {
            let e = VExpr::BinOp { op: "+".into(), lhs: Box::new(VExpr::Var(var.into())), rhs: Box::new(VExpr::Int(step)) };
            self.push(s, Err(overflow("+", b.r, (step, step), None, VTy::I64, &e)), None);
        }
        let exit = match self.names.get(var).copied() {
            Some(i) if !wraps && !writes.contains(var) => {
                let span = a.lo.iter().flat_map(|l| b.hi.iter().filter_map(move |h| h.add(l, -1))).map(|l| st.upper(&l, 2)).min().unwrap_or(INF);
                let n = (span.clamp(0, INF) + step - 1) / step;
                // The limit is computed once, so the body cannot move it.
                let (mut hi, mut lo) = (b.hi.clone(), b.lo.clone());
                let limit = self.names.get(&format!("limit {var}")).copied();
                if let Some(limit) = limit {
                    st.set(limit, &b);
                    hi.push(Lin::var(limit));
                    lo.push(Lin::var(limit));
                }
                let changed = |x: &usize| self.products.factors(*x).iter().any(|y| *y == i || writes.contains(&self.shown[*y]) || self.shown[*y].strip_prefix("len ").is_some_and(|b| writes.contains(b) && !self.func.params.iter().any(|(p, _)| p == b)));
                hi.retain(|l| !l.t.iter().any(|(x, _)| changed(x)));
                lo.retain(|l| !l.t.iter().any(|(x, _)| changed(x)));
                self.store(&mut st, i, &a);
                if self.recording {
                    self.reports[self.ids[&(s as *const VStmt)]].iterations = n;
                }
                let out = self.looped(s, st, Head::For { i, step, hi, lo }, Some(n), &[], &[], body);
                out.map(|mut o| {
                    if let Some(limit) = limit {
                        o.set(limit, &Val::range(VTy::I64, (-INF, INF)));
                    }
                    o
                })
            }
            // The body changes `i` itself, so the loop may run any number of times.
            _ => {
                if self.recording {
                    self.reports[self.ids[&(s as *const VStmt)]].iterations = INF;
                }
                self.forget(&mut st, var);
                let any = VExpr::Call { name: "isnan".into(), args: vec![] };
                self.looped(s, st, Head::While { cond: &any, decreases: None }, None, &[], &[], body)
            }
        };
        let mut exit = exit?;
        self.forget(&mut exit, var);
        if parallel {
            // Variables assigned in a parallel body are private to each thread.
            for w in writes.iter().filter(|w| self.names.contains_key(*w)).collect::<BTreeSet<_>>() {
                self.forget(&mut exit, w);
            }
        }
        Some(exit)
    }

    /// Runs the body once from `head`; returns the state before the next iteration and at `break`.
    fn pass(&mut self, head: &State, kind: &Head<'_>, body: &[VStmt]) -> (Option<State>, Option<State>) {
        let mut st = head.clone();
        let enters = match kind {
            Head::For { i, hi, .. } => {
                hi.iter().filter_map(|l| Lin::var(*i).add(l, -1)).for_each(|l| st.assume(&l.plus(1)));
                st.feasible()
            }
            Head::While { cond, .. } => self.refine(&mut st, cond, true),
        };
        self.jumps.push((None, None));
        let end = if enters { self.block(body, st) } else { None };
        let (brk, cont) = self.jumps.pop().unwrap_or_default();
        let mut next = join_opt(end, cont);
        if let (Some(n), Head::For { i, step, .. }) = (&mut next, kind) {
            let (lo, hi) = n.range(*i);
            self.store(n, *i, &Val::exact(VTy::I64, Lin::var(*i).plus(*step), (lo + step, hi + step)));
        }
        (next, brk)
    }

    /// Finds a state that holds before every iteration, and how many iterations there can be.
    /// `start` holds the last result for the loop, from which a pass of an outer loop goes on.
    fn invariant(&mut self, entry: State, start: Option<State>, kind: &Head<'_>, given: Option<i128>, invariants: &[VExpr], body: &[VStmt]) -> Found {
        // Bounds that the types and the declared invariants claim. They are only candidates.
        let (types_only, any) = (self.initial_state(), self.blank());
        let mut claimed = types_only.clone();
        for inv in invariants {
            self.refine(&mut claimed, inv, true);
        }
        let (outer, was_recording) = (std::mem::take(&mut self.frames), std::mem::replace(&mut self.recording, false));
        // What the body cannot change stays as it is on entry.
        let writes = collect_writes(body);
        let mut fixed: Vec<bool> = self.shown.iter()
            .map(|n| match n.split_once(' ') {
                Some(("limit", _)) => false,
                Some((_, b)) => self.func.params.iter().any(|(p, _)| p == b) || !writes.contains(b),
                None => !n.is_empty() && !writes.contains(n),
            })
            .collect();
        if let Head::For { i, .. } = kind {
            fixed[*i] = false;
        }
        self.products.all.iter().for_each(|(of, x)| fixed[*x] = of.iter().all(|y| *y == 0 || fixed[*y]));
        let with_entry = |s: &State| {
            let mut out = entry.join(s);
            out.b = entry.b.merge(&s.b, |x, y| if fixed[x] && fixed[y] { entry.diff(x, y) } else { entry.diff(x, y).max(s.diff(x, y)) }, |_| entry.b.crossing(&s.b));
            out
        };
        let after = |next: &Option<State>| next.as_ref().map_or_else(|| entry.clone(), with_entry);

        // 1. Join iterations until nothing grows. What still grows after two rounds moves to the next of:
        //    -1, 0 or 1 (as in `pos <= cap`), a claimed bound, the range of its type, no bound.
        let quick = start.is_some();
        let outer_rough = std::mem::replace(&mut self.rough, true);
        let mut head = after(&start);
        head.facts.extend(claimed.facts.iter().filter(|f| entry.knows(f)).cloned());
        for round in 0.. {
            let next = after(&self.pass(&closed(&head), kind, body).0);
            let mut stable = true;
            let widen = |old: i128, new: i128, claims: [i128; 2]| {
                let known = [-1, 0, 1, claims[0], claims[1]];
                if round < 2 { new.max(old) } else { known.into_iter().filter(|c| *c >= new && round < 12).min().unwrap_or(INF) }
            };
            // `INF` is the top, so every bound grows a limited number of times.
            let (old, new) = (&head.b, &next.b);
            let grown = old.merge(
                new,
                |x, y| {
                    let (a, b) = (old.diff(x, y), new.diff(x, y));
                    if b > a && a < INF { widen(a, b, [claimed.diff(x, y), types_only.diff(x, y)]) } else { a }
                },
                // A bound on a difference can stay while the ranges grow.
                |out| {
                    let n = out.sides.len();
                    let (up, down): (Vec<usize>, Vec<usize>) = ((1..n).filter(|&x| out.sides[x].0 != old.sides[x].0).collect(), (1..n).filter(|&y| out.sides[y].1 != old.sides[y].1).collect());
                    let all = up.iter().flat_map(|&x| (1..n).map(move |y| (x, y))).chain(down.iter().flat_map(|&y| (1..n).map(move |x| (x, y))));
                    all.filter(|(x, y)| x != y).collect()
                },
            );
            if grown != *old {
                stable = false;
                head.b = grown;
            }
            for k in 0..head.elems.len() {
                let (old, new) = (head.elems[k], next.elems[k]);
                if !within(new, old) {
                    stable = false;
                    let (claim, all) = (types_only.elems[k], any.elems[k]);
                    let lo = if new.0 < old.0 { -widen(-old.0, -new.0, [-claim.0, -all.0]) } else { old.0 };
                    let hi = if new.1 > old.1 { widen(old.1, new.1, [claim.1, all.1]) } else { old.1 };
                    head.elems[k] = (lo.max(all.0), hi.min(all.1));
                }
            }
            let before = head.facts.len();
            head.facts.retain(|f| next.knows(f));
            if stable && head.facts.len() == before {
                break;
            }
        }
        self.rough = outer_rough;
        let mut head = closed(&head);

        // 2. The declared invariants hold at the head if they hold on entry and one iteration keeps them.
        if !invariants.is_empty() && invariants.iter().all(|i| self.holds(&entry, i)) {
            let mut with = head.clone();
            let feasible = invariants.iter().all(|i| self.refine(&mut with, i, true));
            if feasible && self.pass(&with, kind, body).0.is_none_or(|next| invariants.iter().all(|i| self.holds(&next, i))) {
                head = with;
            }
        }

        // 3. Each further pass starts from a sound invariant, so its result is one too.
        let measured = match kind {
            Head::While { cond, decreases: Some(m) } => Some(self.measure(&head, cond, m, body)),
            _ => None,
        };
        let limit = match (kind, &measured) {
            (Head::While { decreases: Some(m), .. }, Some(Ok(_))) => Some(self.eval(&entry, m).r.1.max(0) + 1),
            _ => given.filter(|l| *l < INF / 2),
        };
        let mut sums: BTreeMap<usize, (i128, i128)> = BTreeMap::new();
        for _ in 0..3 {
            self.frames = vec![Frame::default()];
            let next = self.pass(&head, kind, body).0;
            for (name, d) in self.frames.pop().map(|f| f.deltas).unwrap_or_default() {
                let x = self.names[&name];
                let (e, t) = (entry.range(x), type_range(self.types[&name]));
                let start = d.reset.map_or(e, |r| hull(r, e));
                // A side that never moves needs no iteration limit.
                let far = |step: i128| if step == 0 { Some(0) } else { limit.map(|n| n.saturating_mul(step)) };
                if let (true, Some(neg), Some(pos)) = (d.bounded, far(d.neg), far(d.pos)) {
                    let r = (start.0.saturating_add(neg), start.1.saturating_add(pos));
                    if within(r, t) {
                        let s = sums.entry(x).or_insert(r);
                        *s = (s.0.max(r.0), s.1.min(r.1));
                    }
                }
            }
            let mut better = after(&next);
            for (x, r) in &sums {
                better.bound(*x, 0, r.1);
                better.bound(0, *x, -r.0);
            }
            if better == head {
                break;
            }
            head = better;
        }
        // The last passes may find a better measure, or lose precision that the first one had.
        let measured = match kind {
            Head::While { cond, decreases: Some(m) } if !matches!(measured, Some(Ok(_))) => Some(self.measure(&head, cond, m, body)),
            _ => measured,
        };
        (self.frames, self.recording) = (outer, was_recording);
        Found { entry, given, head, limit, measured, quick }
    }

    #[allow(clippy::too_many_arguments)]
    fn looped(&mut self, s: &VStmt, entry: State, kind: Head<'_>, given: Option<i128>, invariants: &[VExpr], shaky: &[bool], body: &[VStmt]) -> Option<State> {
        let found = match self.found.get(&body.as_ptr()) {
            Some(f) if f.entry == entry && f.given == given && !(f.quick && !self.rough) => f.clone(),
            last => {
                let start = last.filter(|_| self.rough).map(|f| f.head.clone());
                let f = self.invariant(entry, start, &kind, given, invariants, body);
                self.found.insert(body.as_ptr(), f.clone());
                f
            }
        };
        let head = found.head;
        if let (Head::While { cond, decreases }, true) = (&kind, self.recording) {
            self.check_while(s, &head, cond, *decreases, invariants, shaky, found.measured);
        }
        // Record results under the invariant, and feed the sums of the enclosing loops.
        for f in &mut self.frames {
            f.inner.push(found.limit);
        }
        let (_, brk) = self.pass(&head, &kind, body);
        for f in &mut self.frames {
            f.inner.pop();
        }
        let mut exit = head;
        let leaves = match &kind {
            Head::For { i, lo, .. } => {
                lo.iter().filter_map(|l| l.add(&Lin::var(*i), -1)).for_each(|l| exit.assume(&l));
                exit.feasible()
            }
            Head::While { cond, .. } => self.refine(&mut exit, cond, false),
        };
        join_opt(leaves.then_some(exit), brk)
    }

    #[allow(clippy::too_many_arguments)]
    fn check_while(&mut self, s: &VStmt, head: &State, cond: &VExpr, decreases: Option<&VExpr>, invariants: &[VExpr], shaky: &[bool], measured: Option<Result<(i128, i128), (bool, String)>>) {
        let fail = |code, message, detail: String, hint: String| Err(Failure { code, message, detail, values: vec![], hint, buf: None });
        for (inv, shaky) in invariants.iter().zip(shaky) {
            let shown = show_expr(inv);
            if *shaky {
                self.push(s, fail("INVARIANT_ENTRY", format!("while-loop invariant `{shown}` not proved at loop entry"), String::new(), "make it true before the loop".into()), None);
            } else if !self.holds(head, inv) {
                self.push(s, fail("INVARIANT_PRESERVATION", format!("while-loop invariant `{shown}` is not preserved across loop body"), String::new(), "strengthen the invariants or the loop condition".into()), None);
            }
        }
        self.check_expr(s, head, cond);
        let mut body = head.clone();
        if let (Some(m), true) = (decreases, self.refine(&mut body, cond, true)) {
            self.check_expr(s, &body, m);
            let shown = show_expr(m);
            let rule = match measured {
                Some(Ok((lo, change))) => Ok(format!("WHILE_TERM {} ENTRY_LO {lo} DELTA_MAX {change}", shown.replace(' ', ""))),
                Some(Err((true, why))) => fail("TERMINATION_NONNEG", format!("termination measure `{shown}` may be negative at loop iteration start ({why})"), why, format!("keep `{shown}` at 0 or more while the loop runs")),
                Some(Err((false, why))) => fail("TERMINATION_FAIL", format!("termination measure `{shown}` may not decrease ({why})"), format!("{why} (possible infinite loop)"), format!("ensure `{shown}` strictly decreases on every branch of the `while` loop")),
                None => return,
            };
            let vc = match measured_range(&rule) {
                Some((lo, change)) if self.vcs => Some(Vc {
                    text: format!("(declare-const m.0 Int)\n(declare-const m.1 Int)\n(assert (and (>= m.0 {lo}) (<= (- m.1 m.0) {})))\n(assert (not (and (>= m.0 0) (< m.1 m.0))))\n", smt_num(change)),
                    terms: vec![],
                }),
                _ => None,
            };
            self.push(s, rule, vc);
        }
    }

    /// Checks that the measure `m` is not negative and drops in every iteration. Returns its smallest
    /// value and its largest change, or why not; the flag tells whether `m` may be negative.
    fn measure(&mut self, head: &State, cond: &VExpr, m: &VExpr, body: &[VStmt]) -> Result<(i128, i128), (bool, String)> {
        let mut st = head.clone();
        if !self.refine(&mut st, cond, true) {
            return Ok((0, -1));
        }
        let start = self.eval(&st, m);
        let least = start.lo.iter().map(|l| st.lower(l, 2)).fold(start.r.0, i128::max);
        if least < 0 {
            return Err((true, if least <= -INF / 2 { "no lower limit".into() } else { format!("min={least}") }));
        }
        let unknown = || (false, "its change is not known".to_string());
        let old = start.exact.clone().ok_or_else(unknown)?;
        // The old value is written in terms of copies, which the body cannot change.
        let mut copies = Lin::num(old.c);
        let writes = collect_writes(body);
        for (k, &(x, a)) in old.t.iter().enumerate() {
            let name = &self.shown[x];
            if !name.is_empty() && !writes.contains(name) {
                copies = copies.add(&Lin::var(x), a).ok_or_else(unknown)?;
                continue;
            }
            let &copy = self.names.get(&format!("copy {k}")).ok_or_else(unknown)?;
            st.set(copy, &Val::exact(VTy::I64, Lin::var(x), st.range(x)));
            copies = copies.add(&Lin::var(copy), a).ok_or_else(unknown)?;
        }
        st.watched = old.add(&copies, -1).map(Rc::new);
        self.jumps.push((None, None));
        // Earlier results do not relate the copies to anything.
        let rough = std::mem::replace(&mut self.rough, false);
        let end = self.block(body, st);
        self.rough = rough;
        let (_, cont) = self.jumps.pop().unwrap_or_default();
        let Some(next) = join_opt(end, cont) else { return Ok((least, -1)) };
        let new = self.eval(&next, m);
        let change = new.hi.iter().filter_map(|l| l.add(&copies, -1)).map(|l| next.upper(&l, 2)).min().unwrap_or(INF);
        if change > -1 {
            return Err((false, if change >= INF / 2 { "its change is not known".into() } else { format!("max delta={change} >= 0") }));
        }
        Ok((least, change))
    }

    // ---------------------------------------------------------------- postconditions

    fn check_return(&mut self, s: &VStmt, st: &State, values: &[VExpr]) {
        if !self.recording || values.is_empty() {
            return;
        }
        let f = self.func;
        for (v, _) in values.iter().zip(&f.ret).filter(|(_, t)| t.is_int()) {
            self.check_int(s, &self.eval(st, v), v, &format!("`{}` returns an integer", f.name));
        }
        let returned: Vec<Val> = values.iter().zip(&f.ret).map(|(v, t)| self.fit(self.eval(st, v), *t)).collect();
        let mut out = Vec::new();
        for (clause, e) in f.ensures.iter().flat_map(|(e, _)| conjuncts(e)).enumerate().filter(|(_, e)| is_int_clause(f, e)) {
            let e = name_results(e, f.ret.len());
            let value = results_in(&e, f.ret.len()).into_iter().min().unwrap_or(0);
            out.push(Post { rule: "POST_INT", clause, value, witness: self.prove(st, &e, &returned) });
        }
        let line = match s {
            VStmt::Return { line, .. } | VStmt::ReturnTuple { line, .. } => *line,
            _ => return,
        };
        self.posts.insert(line, out);
    }

    /// Operands of `RULE POST_INT` for a comparison, or why it is not proved.
    fn prove(&self, st: &State, e: &VExpr, returned: &[Val]) -> Result<String, String> {
        let VExpr::BinOp { op, lhs, rhs } = e else { return Err("this form of postcondition is not supported".into()) };
        let side = |x: &VExpr| self.spec_form(x, returned.len());
        let (l, r) = (side(lhs)?, side(rhs)?);
        // Against a constant, the witness shows the value itself; otherwise the difference of both sides.
        let (op, form, bound, shown) = if r.1.is_empty() && r.0.t.is_empty() {
            (op.as_str(), l.clone(), r.0.c, show_expr(lhs))
        } else if l.1.is_empty() && l.0.t.is_empty() {
            (flip(op).unwrap_or(op), r.clone(), l.0.c, show_expr(rhs))
        } else {
            let too_large = || "the numbers in this postcondition are too large".to_string();
            let mut of = l.1.clone();
            for (i, a) in &r.1 {
                *of.entry(*i).or_insert(0) -= a;
            }
            of.retain(|_, a| *a != 0);
            (op.as_str(), (l.0.add(&r.0, -1).ok_or_else(too_large)?, of), 0, format!("{} - {}", show_expr(lhs), show_expr(rhs)))
        };
        let shown = (0..returned.len()).fold(shown, |s, i| s.replace(&format!("__pyr_ret_{i}"), &format!("result[{i}]")));
        let hi = self.bound_result(st, &form, returned);
        let lo = -self.bound_result(st, &(form.0.scale(-1).unwrap_or(Lin::num(INF)), form.1.iter().map(|(i, a)| (*i, -a)).collect()), returned);
        let (name, ok) = match op {
            ">=" => ("ge", lo >= bound),
            ">" => ("gt", lo > bound),
            "<=" => ("le", hi <= bound),
            "<" => ("lt", hi < bound),
            "==" => ("eq", lo == bound && hi == bound),
            _ => ("ne", lo > bound || hi < bound),
        };
        let limit = |v: i128| v.clamp(-INF, INF);
        let (lo, hi) = (limit(lo), limit(hi));
        if ok {
            let of = if form.0 == Lin::num(0) && form.1.len() == 1 && form.1.values().all(|a| *a == 1) { String::new() } else { format!(" OF {}", shown.replace(' ', "")) };
            return Ok(format!("OP {name} BOUND {bound} RET {lo} {hi}{of}"));
        }
        let show = |v: i128, side: &str| if v.abs() >= INF / 2 { format!("no {side} limit") } else { v.to_string() };
        Err(format!("`{shown}` is in [{}, {}]", show(lo, "lower"), show(hi, "upper")))
    }

    /// Upper bound of `form + sum(coefficient * returned value)`.
    fn bound_result(&self, st: &State, form: &SpecForm, returned: &[Val]) -> i128 {
        let mut options = vec![form.0.clone()];
        for (i, a) in &form.1 {
            let v = &returned[*i];
            let of = if *a > 0 { &v.hi } else { &v.lo };
            let edge = Lin::num(if *a > 0 { v.r.1 } else { v.r.0 });
            options = options.iter().flat_map(|o| of.iter().chain([&edge]).filter_map(|l| o.add(l, *a))).take(64).collect();
        }
        options.iter().map(|l| st.upper(l, 2)).min().unwrap_or(INF)
    }

    /// Splits one side of a clause into a linear form over parameters and lengths, and the returned
    /// values in it. Clauses are about exact integers, so nothing wraps here.
    fn spec_form(&self, e: &VExpr, n: usize) -> Result<SpecForm, String> {
        let unsupported = || format!("`{}` is not a linear expression of returned values, integer parameters, lengths and constants", show_expr(e));
        let of = |x: usize| Ok((Lin::var(x), HashMap::new()));
        if let Some(key) = dim_key(e) {
            return self.names.get(&key).map_or_else(|| Err(unsupported()), |x| of(*x));
        }
        match e {
            VExpr::Int(v) if v.abs() <= MAX_CONST => Ok((Lin::num(*v), HashMap::new())),
            VExpr::Bool(b) => Ok((Lin::num(*b as i128), HashMap::new())),
            VExpr::Var(v) => match result_index(v, n) {
                Some(i) => Ok((Lin::num(0), HashMap::from([(i, 1)]))),
                None if self.func.params.iter().any(|(p, t)| p == v && is_int(*t)) => {
                    self.names.get(&format!("old {v}")).or_else(|| self.names.get(v)).map_or_else(|| Err(unsupported()), |x| of(*x))
                }
                None => Err(unsupported()),
            },
            VExpr::UnaryNeg(x) => scale_form(&self.spec_form(x, n)?, -1).ok_or_else(unsupported),
            VExpr::BinOp { op, lhs, rhs } if op == "+" || op == "-" => {
                let (l, r) = (self.spec_form(lhs, n)?, self.spec_form(rhs, n)?);
                let k = if op == "+" { 1 } else { -1 };
                let mut of = l.1;
                for (i, a) in &r.1 {
                    *of.entry(*i).or_insert(0) += a * k;
                }
                of.retain(|_, a| *a != 0 && a.abs() <= MAX_COEF);
                Ok((l.0.add(&r.0, k).ok_or_else(unsupported)?, of))
            }
            VExpr::BinOp { op, lhs, rhs } if op == "*" => {
                let (l, r) = (self.spec_form(lhs, n)?, self.spec_form(rhs, n)?);
                let constant = |f: &SpecForm| (f.1.is_empty() && f.0.t.is_empty()).then_some(f.0.c);
                match (constant(&l), constant(&r)) {
                    (_, Some(k)) => scale_form(&l, k).ok_or_else(unsupported),
                    (Some(k), _) => scale_form(&r, k).ok_or_else(unsupported),
                    _ => Err(unsupported()),
                }
            }
            _ => Err(unsupported()),
        }
    }
}

/// A linear form plus coefficients of returned values.
type SpecForm = (Lin, HashMap<usize, i128>);

fn scale_form(f: &SpecForm, k: i128) -> Option<SpecForm> {
    let of: HashMap<usize, i128> = f.1.iter().map(|(i, a)| a.checked_mul(k).filter(|v| v.abs() <= MAX_COEF).map(|v| (*i, v))).collect::<Option<_>>()?;
    Some((f.0.scale(k)?, of.into_iter().filter(|(_, a)| *a != 0).collect()))
}

fn closed(s: &State) -> State {
    let mut s = s.clone();
    s.b.close();
    s
}

fn all_in(e: &VExpr) -> Option<(&str, i128, i128)> {
    let num = |e: &VExpr| match e {
        VExpr::Int(v) => Some(*v),
        VExpr::UnaryNeg(x) => if let VExpr::Int(v) = x.as_ref() { Some(-v) } else { None },
        _ => None,
    };
    match e {
        VExpr::Call { name, args } if name == "all_in" && args.len() == 3 => match &args[0] {
            VExpr::Var(b) => Some((b, num(&args[1])?, num(&args[2])?)),
            _ => None,
        },
        _ => None,
    }
}

fn overflow(op: &str, a: (i128, i128), b: (i128, i128), result: Option<(i128, i128)>, ty: VTy, e: &VExpr) -> Failure {
    let t = format!("{ty:?}").to_lowercase();
    let name = match op { "+" => "add", "-" => "sub", "*" => "mul", other => other };
    let r = result.unwrap_or(type_range(VTy::Void));
    let (x, y, z) = if r.1 > type_range(ty).1 { (a.1, if op == "-" { b.0 } else { b.1 }, r.1) } else { (a.0, if op == "-" { b.1 } else { b.0 }, r.0) };
    let shown = result.map_or(String::new(), |r| format!(" = [{}, {}]", r.0, r.1));
    Failure {
        code: "INT_OVERFLOW",
        message: format!("{t} `{name}` may overflow in `{}`: [{}, {}] {name} [{}, {}]{shown}", show_expr(e), a.0, a.1, b.0, b.1),
        detail: format!("a={x}, b={y}, result={z} outside {t}"),
        values: vec![("lhs".into(), x.to_string()), ("rhs".into(), y.to_string()), ("result".into(), z.to_string())],
        hint: "add `requires(all_in(buf, lo, hi))`, a length limit such as `requires(len(buf) <= 1000000)`, or integer parameter bounds (e.g. `requires(x >= -1000000)` and `requires(x <= 1000000)`)".into(),
        buf: None,
    }
}

fn smt_num(v: i128) -> String {
    if v < 0 { format!("(- {})", -v) } else { v.to_string() }
}

/// Limits to suggest: safe to cast to `ty` in `f32` and `f64` alike.
fn float_limits(ty: VTy) -> (f64, f64) {
    match ty {
        VTy::I64 => (-9e18, 9e18),
        VTy::U64 => (0.0, 1.8e19),
        // The largest `f32` below 2^31 and 2^32.
        VTy::I32 => (i32::MIN as f64, 2147483520.0),
        VTy::U32 => (0.0, 4294967040.0),
        _ => (type_range(ty).0 as f64, type_range(ty).1 as f64),
    }
}

/// An SMT problem about variables of which only the ranges matter.
fn ranges_vc(vars: &[(&str, (i128, i128))], goal: &str) -> Vc {
    let text = vars.iter().map(|(x, r)| format!("(declare-const {x} Int)\n(assert (and (<= {} {x}) (<= {x} {})))\n", smt_num(r.0), smt_num(r.1))).collect::<String>();
    Vc { text: text + &format!("(assert (not {goal}))\n"), terms: vec![] }
}

/// The two numbers of a `WHILE_TERM` rule.
fn measured_range(rule: &Result<String, Failure>) -> Option<(i128, i128)> {
    let words: Vec<&str> = rule.as_ref().ok()?.split(' ').collect();
    Some((words.get(3)?.parse().ok()?, words.get(5)?.parse().ok()?))
}

fn dim_expr(dim: &str, buf: &str) -> VExpr {
    let b = buf.to_string();
    match dim {
        "len" => VExpr::Len(b),
        "rows" => VExpr::Rows(b),
        "cols" => VExpr::Cols(b),
        "dim0" => VExpr::Dim0(b),
        "dim1" => VExpr::Dim1(b),
        _ => VExpr::Dim2(b),
    }
}

// -------------------------------------------------------------------- clauses

/// The returned values that `e` mentions, after `name_results`.
pub(crate) fn results_in(e: &VExpr, n: usize) -> Vec<usize> {
    let mut out: Vec<usize> = children(e).into_iter().flat_map(|x| results_in(x, n)).collect();
    if let VExpr::Var(v) = e {
        out.extend(result_index(v, n));
    }
    out
}

/// True for a comparison that mentions a returned value and no float.
pub(crate) fn is_int_clause(f: &VFn, e: &VExpr) -> bool {
    let n = f.ret.len();
    let e = &name_results(e, n);
    fn has_float(f: &VFn, e: &VExpr, n: usize) -> bool {
        let of_type = |t: VTy| !is_int(t) && dim_key(e).is_none();
        match e {
            VExpr::Float(_) => true,
            VExpr::Var(v) => match result_index(v, n) {
                Some(i) => of_type(f.ret[i]),
                None => f.params.iter().any(|(p, t)| p == v && t.is_float()),
            },
            VExpr::Index { buf, .. } | VExpr::Index2D { buf, .. } | VExpr::Index3D { buf, .. } => {
                f.params.iter().any(|(p, t)| p == buf && t.elem().is_some_and(|x| elem_ty(x).is_float()))
            }
            VExpr::BinOp { op, .. } if op == "/" => true,
            VExpr::Call { name, args } => cast_ty(name).map_or(!matches!(name.as_str(), "min" | "max" | "abs"), |t| t.is_float()) || args.iter().any(|a| has_float(f, a, n)),
            _ => children(e).into_iter().any(|x| has_float(f, x, n)),
        }
    }
    matches!(e, VExpr::BinOp { op, .. } if flip(op).is_some()) && !results_in(e, n).is_empty() && !has_float(f, e, n)
}

// -------------------------------------------------------------------- tracked variables and products

/// All statements, in the order in which they are written.
fn all_stmts(stmts: &[VStmt]) -> Vec<&VStmt> {
    let mut out = vec![];
    for s in stmts {
        out.push(s);
        match s {
            VStmt::ForRange { body, .. } | VStmt::While { body, .. } => out.extend(all_stmts(body)),
            VStmt::If { then_body, else_body, .. } => {
                out.extend(all_stmts(then_body));
                out.extend(all_stmts(else_body));
            }
            _ => {}
        }
    }
    out
}

fn all_exprs<'e>(stmts: &'e [VStmt], out: &mut Vec<&'e VExpr>) {
    all_stmts(stmts).into_iter().for_each(|s| out.extend(stmt_exprs(s)));
}

/// Adds the lengths that `e` mentions or that limit its accesses.
fn lengths(e: &VExpr, out: &mut BTreeSet<String>) {
    out.extend(dim_key(e));
    match e {
        VExpr::Index { buf, .. } => out.extend([format!("len {buf}")]),
        VExpr::Index2D { buf, .. } => out.extend(["rows", "cols"].map(|d| format!("{d} {buf}"))),
        VExpr::Index3D { buf, .. } => out.extend(["dim0", "dim1", "dim2"].map(|d| format!("{d} {buf}"))),
        VExpr::Call { name, args } if name == "shape_2d" => {
            if let Some(VExpr::Var(b)) = args.first() {
                out.insert(format!("len {b}"));
            }
        }
        _ => {}
    }
    children(e).into_iter().for_each(|x| lengths(x, out));
}

/// Adds the variables and lengths in `e`.
fn variables(e: &VExpr, out: &mut Vec<String>) {
    let name = if let VExpr::Var(v) = e { Some(v.clone()) } else { dim_key(e) };
    out.extend(name.filter(|n| !out.contains(n)));
    children(e).into_iter().for_each(|x| variables(x, out));
}

/// The products in `e` after multiplying out, as sorted lists of names. `None` if `e` is no polynomial of
/// tracked variables with at most three factors per term.
fn terms(e: &VExpr, tracked: &dyn Fn(&str) -> bool) -> Option<BTreeSet<Vec<String>>> {
    let one = |n: String| tracked(&n).then(|| BTreeSet::from([vec![n]]));
    if let Some(key) = dim_key(e) {
        return one(key);
    }
    match e {
        VExpr::Int(_) => Some(BTreeSet::from([vec![]])),
        VExpr::Var(v) => one(v.clone()),
        VExpr::UnaryNeg(x) => terms(x, tracked),
        VExpr::Call { name, args } if args.len() == 1 && matches!(name.as_str(), "i64" | "int") => terms(&args[0], tracked),
        VExpr::BinOp { op, lhs, rhs } if matches!(op.as_str(), "+" | "-" | "*") => {
            let (l, r) = (terms(lhs, tracked)?, terms(rhs, tracked)?);
            if op != "*" {
                return Some(l.union(&r).cloned().collect());
            }
            let all: BTreeSet<Vec<String>> = l.iter().flat_map(|x| r.iter().map(move |y| sorted([x.clone(), y.clone()].concat()))).collect();
            (all.len() <= 12 && all.iter().all(|t| t.len() <= 3)).then_some(all)
        }
        _ => None,
    }
}

fn sorted(mut v: Vec<String>) -> Vec<String> {
    v.sort();
    v
}

/// Names that hold the same value throughout, because a precondition says so or because one is a copy of
/// the other, with the first name of each group.
fn equal_names(f: &VFn, tracked: &dyn Fn(&str) -> bool, written: &HashSet<String>) -> HashMap<String, String> {
    let param = |n: &String| f.params.iter().any(|(p, _)| p == n);
    let fixed = |n: &String| tracked(n) && !(param(n) && written.contains(n));
    let name = |e: &VExpr| if let VExpr::Var(v) = e { Some(v.clone()) } else { dim_key(e) };
    let mut pairs: Vec<(String, String)> = vec![];
    for r in f.requires.iter().flat_map(|(r, _)| conjuncts(r)) {
        if let VExpr::BinOp { op, lhs, rhs } = r {
            pairs.extend(name(lhs).zip(name(rhs)).filter(|(a, b)| op == "==" && fixed(a) && fixed(b) && !(written.contains(a) || written.contains(b))));
        }
    }
    let mut copies: BTreeMap<String, Vec<Option<String>>> = BTreeMap::new();
    for s in all_stmts(&f.body) {
        match s {
            VStmt::Let { name: n, value, .. } => copies.entry(n.clone()).or_default().push(name(value)),
            VStmt::AugAssign { name: n, .. } | VStmt::ForRange { var: n, .. } => copies.entry(n.clone()).or_default().push(None),
            _ => {}
        }
    }
    for (n, from) in copies {
        if let [Some(m)] = &from[..] {
            if !param(&n) && fixed(&n) && fixed(m) && (!written.contains(m) || m.contains(' ')) {
                pairs.push((n, m.clone()));
            }
        }
    }
    let mut same: HashMap<String, String> = HashMap::new();
    for _ in 0..pairs.len() {
        let mut changed = false;
        for (a, b) in &pairs {
            // Dimensions and parameters have their value from the start, unlike local variables.
            let first = [a, b].map(|x| same.get(x).unwrap_or(x).clone()).into_iter().min_by_key(|x| (!x.contains(' '), !param(x), x.clone())).unwrap_or_default();
            for x in [a, b] {
                if *same.get(x).unwrap_or(x) != first {
                    same.insert(x.clone(), first.clone());
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    same
}

/// The variables that indices, loops, conditions on such variables and results depend on.
fn steering(f: &VFn) -> HashSet<String> {
    fn indices<'e>(e: &'e VExpr, out: &mut Vec<&'e VExpr>) {
        if matches!(e, VExpr::Index { .. } | VExpr::Index2D { .. } | VExpr::Index3D { .. }) {
            out.extend(children(e));
        }
        children(e).into_iter().for_each(|x| indices(x, out));
    }
    let (mut roots, mut conds, mut values, mut out) = (vec![], vec![], vec![], HashSet::new());
    roots.extend(f.ensures.iter().map(|(e, _)| e));
    for s in all_stmts(&f.body) {
        stmt_exprs(s).into_iter().for_each(|e| indices(e, &mut roots));
        match s {
            VStmt::Let { name, value, .. } | VStmt::AugAssign { name, value, .. } => values.push((name, value)),
            VStmt::IndexAssign { index, .. } => roots.push(index),
            VStmt::Index2DAssign { row, col, .. } => roots.extend([row, col]),
            VStmt::Index3DAssign { i0, i1, i2, .. } => roots.extend([i0, i1, i2]),
            VStmt::If { cond, .. } => conds.push(cond),
            VStmt::ForRange { .. } | VStmt::While { .. } | VStmt::Return { .. } | VStmt::ReturnTuple { .. } => roots.extend(stmt_exprs(s)),
            _ => {}
        }
    }
    let used = |e: &VExpr| {
        let mut out = vec![];
        variables(e, &mut out);
        out
    };
    roots.into_iter().for_each(|e| out.extend(used(e)));
    loop {
        let before = out.len();
        for (name, value) in &values {
            if out.contains(*name) {
                out.extend(used(value));
            }
        }
        for c in &conds {
            let names = used(c);
            if names.iter().any(|n| out.contains(n)) {
                out.extend(names);
            }
        }
        if out.len() == before {
            return out;
        }
    }
}

/// The products to track: those in the code and its preconditions, and those that limit them, such as
/// `rows * cols` for `i * cols` with `i < rows`.
fn find_products(f: &VFn, exprs: &[&VExpr], tracked: &dyn Fn(&str) -> bool, written: &HashSet<String>, same: &HashMap<String, String>) -> Vec<Vec<String>> {
    let plain = |p: &[String]| sorted(p.iter().map(|n| same.get(n).unwrap_or(n).clone()).collect());
    let mut found: BTreeSet<Vec<String>> = BTreeSet::new();
    fn collect(e: &VExpr, tracked: &dyn Fn(&str) -> bool, out: &mut BTreeSet<Vec<String>>) {
        if let (VExpr::BinOp { op, .. }, Some(ts)) = (e, terms(e, tracked)) {
            if op == "*" {
                out.extend(ts.into_iter().filter(|t| t.len() >= 2));
            }
        }
        if let VExpr::Call { name, args } = e {
            if let ("shape_2d", [_, r, c]) = (name.as_str(), &args[..]) {
                collect(&VExpr::BinOp { op: "*".into(), lhs: Box::new(r.clone()), rhs: Box::new(c.clone()) }, tracked, out);
            }
        }
        children(e).into_iter().for_each(|x| collect(x, tracked, out));
    }
    exprs.iter().for_each(|e| collect(e, tracked, &mut found));
    found = found.iter().map(|p| plain(p)).collect();
    // A product that is only data, such as `pixel * weight`, needs no more than its range.
    let steering = steering(f);
    let param = |n: &String| f.params.iter().any(|(p, _)| p == n);
    found.retain(|p| p.iter().all(|n| n.contains(' ') || (param(n) && !written.contains(n)) || steering.contains(n)));
    if found.is_empty() {
        return vec![];
    }
    // `a` near `b`: some comparison, loop limit or assignment relates them, so one may limit the other.
    let mut near: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut relate = |a: &VExpr, b: &VExpr, both: bool| {
        let (mut x, mut y) = (vec![], vec![]);
        variables(a, &mut x);
        variables(b, &mut y);
        let one = |n: &String| same.get(n).unwrap_or(n).clone();
        let x: Vec<String> = x.iter().filter(|n| tracked(n)).map(one).collect();
        let y: Vec<String> = y.iter().filter(|n| tracked(n)).map(one).collect();
        for (p, q) in x.iter().flat_map(|p| y.iter().map(move |q| (p, q))).filter(|(p, q)| p != q) {
            near.entry(p.clone()).or_default().insert(q.clone());
            if both {
                near.entry(q.clone()).or_default().insert(p.clone());
            }
        }
    };
    fn comparisons<'e>(e: &'e VExpr, out: &mut Vec<(&'e VExpr, &'e VExpr)>) {
        if let VExpr::BinOp { op, lhs, rhs } = e {
            if flip(op).is_some() {
                out.push((lhs, rhs));
            }
        }
        children(e).into_iter().for_each(|x| comparisons(x, out));
    }
    let mut pairs = vec![];
    exprs.iter().for_each(|e| comparisons(e, &mut pairs));
    pairs.into_iter().for_each(|(a, b)| relate(a, b, true));
    let mut defined: BTreeMap<String, Vec<&VExpr>> = BTreeMap::new();
    for s in all_stmts(&f.body) {
        match s {
            VStmt::Let { name, value, .. } => {
                relate(&VExpr::Var(name.clone()), value, false);
                defined.entry(name.clone()).or_default().push(value);
            }
            VStmt::AugAssign { name, value, .. } => defined.entry(name.clone()).or_default().push(value),
            VStmt::ForRange { var, end, .. } => relate(&VExpr::Var(var.clone()), end, false),
            _ => {}
        }
    }
    // Names that never change: lengths and parameters, and variables computed once from such names.
    let mut fixed: HashSet<String> = near.values().flatten().chain(near.keys()).filter(|n| n.contains(' ') || (!written.contains(*n) && f.params.iter().any(|(p, _)| p == *n))).cloned().collect();
    for _ in 0..2 {
        for (n, values) in &defined {
            let mut used = vec![];
            values.iter().for_each(|v| variables(v, &mut used));
            if values.len() == 1 && !f.params.iter().any(|(p, _)| p == n) && !used.is_empty() && used.iter().all(|u| fixed.contains(u) || f.params.iter().any(|(p, _)| p == u && !written.contains(p))) {
                fixed.insert(n.clone());
            }
        }
    }
    let limits = |n: &String| -> BTreeSet<String> {
        let (mut seen, mut next) = (BTreeSet::from([n.clone()]), vec![n.clone()]);
        while let Some(x) = next.pop() {
            for y in near.get(&x).into_iter().flatten() {
                if seen.insert(y.clone()) && !fixed.contains(y) {
                    next.push(y.clone());
                }
            }
        }
        seen.into_iter().filter(|y| y != n && fixed.contains(y)).collect()
    };
    let swap = |p: &[String], i: usize, by: &[String]| sorted([&p[..i], by, &p[i + 1..]].concat());
    for _ in 0..2 {
        for p in found.clone() {
            for (i, n) in p.iter().enumerate() {
                // `plane = rows * cols` stands for its product.
                if let Some([value]) = defined.get(n).map(|v| &v[..]) {
                    if let Some(by) = terms(value, tracked).filter(|t| t.len() == 1).and_then(|t| t.into_iter().next()).filter(|t| !t.is_empty()) {
                        found.insert(plain(&swap(&p, i, &by)));
                    }
                }
                found.extend(limits(n).into_iter().map(|y| plain(&swap(&p, i, &[y]))));
            }
            found.retain(|p| (2..=3).contains(&p.len()));
            if found.len() > MAX_PRODUCTS {
                break;
            }
        }
    }
    // Two products of three factors are compared through the pair that they share.
    let triples: Vec<Vec<String>> = found.iter().filter(|p| p.len() == 3).cloned().collect();
    let pairs = |p: &Vec<String>| -> BTreeSet<Vec<String>> { (0..3).map(|i| swap(p, i, &[])).collect() };
    for (i, p) in triples.iter().enumerate() {
        for q in &triples[..i] {
            found.extend(pairs(p).intersection(&pairs(q)).cloned());
        }
    }
    found.into_iter().take(2 * MAX_PRODUCTS).collect()
}
