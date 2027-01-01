//! Integer analysis behind `RULE POST_INT`.
//!
//! This is the only source of facts for integer postconditions: the compiler asks it for proofs and
//! error messages, and the checker repeats it. It walks canonical PyVIR with a difference-bound matrix
//! (`x - y <= c` for all pairs of variables and lengths) plus a few longer linear facts (`x + 2*y - z <= c`).
//!
//! Rules that carry the soundness argument:
//! - Values are exact `i128` integers. An operation whose result may leave its machine type gives an
//!   unknown value of that type, so no fact survives a possible wrap-around.
//! - At the head of a loop only facts hold that are true on entry and after every iteration. They are
//!   found by joining iterations and widening, so nothing from before the loop outlives a write in it.
//! - `s = s + e` over at most `n` iterations moves `s` by at most `n * |e|`. For `while`, `n` comes from
//!   `decreases(m)`, after checking here that `m` is not negative and drops in every iteration.
//! - A loop is left through its condition or through `break`; both states are joined.
//! - Only preconditions that the generated wrapper tests are assumed, and no default length limit.
//! - In a postcondition, a parameter means the value that the caller passed.

use std::collections::{BTreeSet, HashMap, HashSet};

use crate::fp_range::{Post, cast_ty, checked_at_entry, children, collect_writes, conjuncts, dim_key, flip, name_results, result_index, show_expr, stmt_exprs};
use crate::pyvir_audit::{VElem, VExpr, VFn, VStmt, VTy};

const INF: i128 = 1 << 100;
/// Coefficients and constants beyond this are not tracked, which keeps sums of products below `INF`.
const MAX_COEF: i128 = 1 << 20;
const MAX_CONST: i128 = 1 << 70;
const MAX_TERMS: usize = 6;
const MAX_FACTS: usize = 32;

/// Integer postconditions per PyVIR line of a `return`. A `return` that cannot run has no entry.
pub(crate) type IntPosts = HashMap<usize, Vec<Post>>;

/// Checks the integer clauses of `f`. Also tells whether the end of the body can be reached.
pub(crate) fn analyze(f: &VFn) -> (IntPosts, bool) {
    let mut a = Analyzer::new(f);
    let mut st = State::new(a.names.len());
    for (name, r) in a.initial_ranges() {
        let x = a.names[&name];
        st.set(x, &Val::range(VTy::I64, r));
    }
    for (name, _) in f.params.iter().filter(|(n, _)| a.names.contains_key(&format!("old {n}"))) {
        let (x, old) = (a.names[name], a.names[&format!("old {name}")]);
        st.set(old, &Val::exact(VTy::I64, Lin::var(x), st.range(x)));
    }
    // A bound found late can show that an earlier clause does not wrap, so go through them again.
    a.entry = true;
    for _ in 0..3 {
        for (req, _) in f.requires.iter().flat_map(|(r, l)| conjuncts(r).into_iter().map(move |c| (c, l))).filter(|(r, _)| checked_at_entry(r) || matches!(r, VExpr::Call { name, .. } if name == "shape_2d")) {
            a.refine(&mut st, req, true);
        }
    }
    a.entry = false;
    let end = a.block(&f.body, st);
    (a.posts, end.is_some())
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
        let mut t = self.t.clone();
        for &(x, a) in &o.t {
            match t.binary_search_by_key(&x, |p| p.0) {
                Ok(i) => t[i].1 += a * k,
                Err(i) => t.insert(i, (x, a * k)),
            }
        }
        t.retain(|p| p.1 != 0);
        let c = self.c + o.c * k;
        (t.len() <= MAX_TERMS && c.abs() <= MAX_CONST && t.iter().all(|p| p.1.abs() <= MAX_COEF)).then_some(Lin { t, c })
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
}

impl Val {
    fn range(ty: VTy, r: (i128, i128)) -> Val {
        let exact = (r.0 == r.1).then(|| Lin::num(r.0));
        Val { ty, exact, hi: vec![Lin::num(r.1)], lo: vec![Lin::num(r.0)], r }
    }
    fn exact(ty: VTy, l: Lin, r: (i128, i128)) -> Val {
        Val { ty, exact: Some(l.clone()), hi: vec![l.clone()], lo: vec![l], r }
    }
    fn top(ty: VTy) -> Val {
        Val::range(ty, type_range(ty))
    }
    /// Adds the numeric range to the linear bounds.
    fn closed(ty: VTy, mut hi: Vec<Lin>, mut lo: Vec<Lin>, r: (i128, i128)) -> Val {
        hi.truncate(6);
        lo.truncate(6);
        hi.push(Lin::num(r.1));
        lo.push(Lin::num(r.0));
        Val { ty, exact: (r.0 == r.1).then(|| Lin::num(r.0)), hi, lo, r }
    }
}

/// Every value that a variable of type `ty` can hold. Floats have no range here.
fn type_range(ty: VTy) -> (i128, i128) {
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

// -------------------------------------------------------------------- states

/// `d[x * n + y]` is an upper bound on `x - y`. Variable 0 is the number 0.
#[derive(Clone, Debug, PartialEq)]
struct State {
    n: usize,
    d: Vec<i128>,
    /// Linear forms that are at most 0.
    facts: Vec<Lin>,
}

impl State {
    fn new(n: usize) -> State {
        let mut d = vec![INF; n * n];
        for x in 0..n {
            d[x * n + x] = 0;
        }
        State { n, d, facts: vec![] }
    }

    fn diff(&self, x: usize, y: usize) -> i128 {
        self.d[x * self.n + y]
    }

    fn range(&self, x: usize) -> (i128, i128) {
        (-self.diff(0, x), self.diff(x, 0))
    }

    /// Upper bound of `l` from ranges and differences; `INF` if there is none.
    fn upper0(&self, l: &Lin) -> i128 {
        fn go(s: &State, t: &[(usize, i128)]) -> i128 {
            let Some((&(x, a), rest)) = t.split_first() else { return 0 };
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

    /// Like `upper0`, and also uses up to `depth` linear facts.
    fn upper(&self, l: &Lin, depth: usize) -> i128 {
        let mut best = self.upper0(l);
        if depth == 0 || l.t.is_empty() {
            return best;
        }
        for f in &self.facts {
            if f.t.iter().any(|&(x, a)| l.coef(x) * a > 0) {
                // `l = (l - f) + f <= l - f`.
                if let Some(rest) = l.add(f, -1) {
                    best = best.min(self.upper(&rest, depth - 1));
                }
            }
        }
        best
    }

    fn lower(&self, l: &Lin, depth: usize) -> i128 {
        l.scale(-1).map_or(-INF, |m| -self.upper(&m, depth))
    }

    /// Tightens all pairs with paths through `x`.
    fn close_over(&mut self, x: usize) {
        let n = self.n;
        for a in 0..n {
            let ax = self.d[a * n + x];
            if ax >= INF / 2 {
                continue;
            }
            for b in 0..n {
                let xb = self.d[x * n + b];
                if xb < INF / 2 && ax + xb < self.d[a * n + b] {
                    self.d[a * n + b] = ax + xb;
                }
            }
        }
    }

    fn feasible(&self) -> bool {
        (0..self.n).all(|x| self.diff(x, x) >= 0)
    }

    /// Records `x - y <= c`, and tightens all pairs with a path over it.
    fn bound(&mut self, x: usize, y: usize, c: i128) {
        let n = self.n;
        if c >= self.diff(x, y) {
            return;
        }
        let from_y = self.d[y * n..(y + 1) * n].to_vec();
        for a in 0..n {
            let ay = self.d[a * n + x] + c;
            // If this does not improve `a - y`, it does not improve `a - b` either.
            if ay >= INF / 2 || ay >= self.d[a * n + y] {
                continue;
            }
            for (old, yb) in self.d[a * n..(a + 1) * n].iter_mut().zip(&from_y) {
                if *yb < INF / 2 {
                    *old = (*old).min(ay + yb);
                }
            }
        }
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
            self.d[0] = -1;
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
        let n = self.n;
        let best = |s: &State, ls: &[Lin], k: i128, y: usize| {
            let bound = |l: &Lin| match l.t[..] {
                // The common case: a constant against the range of `y`.
                [] => Some(if k > 0 { s.diff(0, y) } else { s.diff(y, 0) }).filter(|d| *d < INF / 2).map(|d| d + k * l.c),
                _ => Some(s.upper(&l.scale(k)?.add(&Lin::var(y), -k)?, 1)),
            };
            ls.iter().filter_map(bound).min().filter(|b| *b < INF / 2).unwrap_or(INF)
        };
        let mut row = vec![(INF, INF); n];
        row[0] = (v.r.1.min(INF), (-v.r.0).min(INF));
        for (y, r) in row.iter_mut().enumerate().skip(1).filter(|(y, _)| *y != x) {
            *r = (best(self, &v.hi, 1, y), best(self, &v.lo, -1, y));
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
        for (y, (hi, lo)) in row.into_iter().enumerate().filter(|(y, _)| *y != x) {
            self.d[x * n + y] = hi;
            self.d[y * n + x] = lo;
        }
        // Only distances from and to `x` are new, so close those, and then the paths through `x`.
        for y in (0..n).filter(|y| *y != x) {
            let (xy, yx) = (self.d[x * n + y], self.d[y * n + x]);
            for z in 0..n {
                if xy < INF / 2 && self.d[y * n + z] < INF / 2 {
                    self.d[x * n + z] = self.d[x * n + z].min(xy + self.d[y * n + z]);
                }
                if yx < INF / 2 && self.d[z * n + y] < INF / 2 {
                    self.d[z * n + x] = self.d[z * n + x].min(self.d[z * n + y] + yx);
                }
            }
        }
        self.close_over(x);
    }

    fn join(&self, o: &State) -> State {
        let d = self.d.iter().zip(&o.d).map(|(a, b)| *a.max(b)).collect();
        let mut facts: Vec<Lin> = self.facts.iter().filter(|f| o.upper(f, 1) <= 0).cloned().collect();
        for f in &o.facts {
            if facts.len() < MAX_FACTS && !facts.iter().any(|g| g.t == f.t) && self.upper(f, 1) <= 0 {
                facts.push(f.clone());
            }
        }
        State { n: self.n, d, facts }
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
    For { var: &'s str, step: i128 },
    While { cond: &'s VExpr, decreases: Option<&'s VExpr> },
}

struct Analyzer<'f> {
    func: &'f VFn,
    types: HashMap<String, VTy>,
    /// Tracked variables: integer scalars, lengths, parameters on entry (`old n`) and values fixed by a loop.
    names: HashMap<String, usize>,
    /// Loop variables that are also assigned elsewhere.
    shared: HashSet<String>,
    /// Element ranges of buffers that are never written.
    elems: HashMap<String, (i128, i128)>,
    /// True while reading preconditions, which the wrapper evaluates with C's narrower arithmetic.
    entry: bool,
    posts: IntPosts,
    recording: bool,
    frames: Vec<Frame>,
    jumps: Vec<(Option<State>, Option<State>)>,
    /// The last invariant and iteration limit found for a loop body, and the state they were found from.
    found: HashMap<*const VStmt, Found>,
}

struct Found {
    entry: State,
    given: Option<i128>,
    head: State,
    limit: Option<i128>,
}

impl<'f> Analyzer<'f> {
    fn new(f: &'f VFn) -> Self {
        let mut a = Analyzer {
            func: f,
            types: f.params.iter().cloned().collect(),
            names: HashMap::from([("0".to_string(), 0)]),
            shared: HashSet::new(),
            elems: HashMap::new(),
            entry: false,
            posts: IntPosts::new(),
            recording: true,
            frames: vec![],
            jumps: vec![],
            found: HashMap::new(),
        };
        let (mut clash, mut loop_vars) = (HashSet::new(), HashSet::new());
        a.declare(&f.body, &mut clash, &mut loop_vars);
        let mut assigned: HashSet<String> = f.params.iter().map(|(p, _)| p.clone()).collect();
        assigned_names(&f.body, &mut assigned);
        a.shared = loop_vars.intersection(&assigned).cloned().collect();
        let written = collect_writes(&f.body);
        for (b, lo, hi) in f.requires.iter().flat_map(|(r, _)| conjuncts(r)).filter_map(all_in) {
            // The wrapper checks integer elements. `bool` elements are left out.
            let elem = a.types.get(b).and_then(|t| t.elem()).map(elem_range);
            if let (Some(Some(t)), false) = (elem, written.contains(b)) {
                let old = a.elems.get(b).copied().unwrap_or(t);
                a.elems.insert(b.to_string(), (old.0.max(lo), old.1.min(hi)));
            }
        }
        // Only variables that can affect an integer clause are tracked.
        let clauses: Vec<&VExpr> = f.ensures.iter().flat_map(|(e, _)| conjuncts(e)).filter(|e| is_int_clause(f, e)).collect();
        if clauses.is_empty() {
            return a;
        }
        let mut wanted = HashSet::new();
        returned(&f.body, f, &clauses, &mut wanted);
        for c in &clauses {
            mentioned(c, &mut wanted);
        }
        while grow(&f.body, &mut wanted) | grow_requires(f, &mut wanted) {}
        let mut names: BTreeSet<String> = wanted
            .into_iter()
            .filter(|n| n.contains(' ') || (a.types.get(n).is_some_and(|t| is_int(*t)) && !clash.contains(n)))
            .collect();
        for (p, _) in &f.params {
            let in_clause = clauses.iter().any(|c| { let mut m = HashSet::new(); mentioned(c, &mut m); m.contains(p) });
            if names.contains(p) && written.contains(p) && in_clause {
                names.insert(format!("old {p}"));
            }
        }
        for n in names {
            let i = a.names.len();
            a.names.insert(n, i);
        }
        a
    }

    /// Finds the type of every scalar. A name with two types goes to `clash`.
    fn declare(&mut self, stmts: &[VStmt], clash: &mut HashSet<String>, loop_vars: &mut HashSet<String>) {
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
                    loop_vars.insert(var.clone());
                    if self.types.insert(var.clone(), VTy::I64).is_some_and(|t| t != VTy::I64) {
                        clash.insert(var.clone());
                    }
                    self.declare(body, clash, loop_vars);
                }
                VStmt::While { body, .. } => self.declare(body, clash, loop_vars),
                VStmt::If { then_body, else_body, .. } => {
                    self.declare(then_body, clash, loop_vars);
                    self.declare(else_body, clash, loop_vars);
                }
                _ => {}
            }
        }
    }

    fn static_ty(&self, e: &VExpr) -> VTy {
        self.eval(&State::new(self.names.len()), e).ty
    }

    /// What is known about each tracked variable before the preconditions.
    fn initial_ranges(&self) -> Vec<(String, (i128, i128))> {
        let range = |n: &String| match n.split_once(' ') {
            Some(("old" | "limit" | "copy", _)) => (-INF, INF),
            None => type_range(self.types.get(n).copied().unwrap_or(VTy::I64)),
            Some(_) => (0, i64::MAX as i128),
        };
        self.names.iter().filter(|(_, i)| **i != 0).map(|(n, _)| (n.clone(), range(n))).collect()
    }

    // ---------------------------------------------------------------- expressions

    fn eval(&self, st: &State, e: &VExpr) -> Val {
        if let Some(key) = dim_key(e) {
            return match self.names.get(&key) {
                Some(&x) => Val::exact(VTy::I64, Lin::var(x), st.range(x)),
                None => Val::range(VTy::I64, (0, i64::MAX as i128)),
            };
        }
        match e {
            VExpr::Int(v) => Val::range(VTy::I64, (*v, *v)),
            VExpr::Bool(b) => Val::range(VTy::Bool, (*b as i128, *b as i128)),
            VExpr::Float(_) => Val::top(VTy::F64),
            VExpr::Var(v) => {
                let ty = self.types.get(v).copied().unwrap_or(VTy::I64);
                match self.names.get(v) {
                    Some(&x) => Val::exact(ty, Lin::var(x), st.range(x)),
                    // An untracked name may be declared with two types, so assume nothing about its range.
                    None => Val::range(ty, (-MAX_CONST, MAX_CONST)),
                }
            }
            VExpr::Index { buf, .. } | VExpr::Index2D { buf, .. } | VExpr::Index3D { buf, .. } => {
                let Some(elem) = self.types.get(buf).and_then(|t| t.elem()) else { return Val::top(VTy::F64) };
                let ty = crate::fp_range::elem_ty(elem);
                Val::range(ty, self.elems.get(buf).copied().unwrap_or(type_range(ty)))
            }
            VExpr::UnaryNeg(x) => {
                let v = self.eval(st, x);
                if !is_int(v.ty) {
                    return v;
                }
                // C computes this in the type of `x`, or in 32 bits if that is narrower.
                let ty = self.narrow(v.ty);
                let neg = self.arith(st, "-", &Val::range(ty, (0, 0)), &v);
                match v.ty {
                    VTy::I64 | VTy::U32 | VTy::U64 => self.fit(neg, ty),
                    // The backends do not agree on these.
                    VTy::U8 | VTy::U16 | VTy::Bool if !self.entry => Val::top(VTy::I64),
                    _ if within(neg.r, type_range(ty)) => Val { ty: if self.entry { ty } else { VTy::I64 }, ..neg },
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
                if op == "*" && lhs == rhs && v.r != type_range(v.ty) { Val::range(v.ty, (v.r.0.max(0), v.r.1)) } else { v }
            }
            VExpr::Call { name, args } => self.call(st, name, args),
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
        let wide = |t: VTy| matches!(t, VTy::I64 | VTy::U64);
        if a == VTy::U64 || b == VTy::U64 {
            VTy::U64
        } else if self.entry && !wide(a) && !wide(b) {
            if a == VTy::U32 || b == VTy::U32 { VTy::U32 } else { VTy::I32 }
        } else {
            VTy::I64
        }
    }

    fn arith(&self, st: &State, op: &str, a: &Val, b: &Val) -> Val {
        let ty = self.common(a.ty, b.ty);
        // Converting an operand to the common type may already change it.
        if !within(a.r, type_range(ty)) || !within(b.r, type_range(ty)) {
            return Val::top(ty);
        }
        let pairs = |xs: &[Lin], ys: &[Lin], k: i128| -> Vec<Lin> { xs.iter().flat_map(|x| ys.iter().filter_map(move |y| x.add(y, k))).collect() };
        let shifted = |ls: &[Lin], c: i128| -> Vec<Lin> { ls.iter().map(|l| l.clone().plus(c)).collect() };
        let sum = |bhi: &[Lin], blo: &[Lin], k: i128, r: (i128, i128)| {
            let (hi, lo) = (pairs(&a.hi, bhi, k), pairs(&a.lo, blo, k));
            let exact = a.exact.as_ref().zip(b.exact.as_ref()).and_then(|(x, y)| x.add(y, k));
            self.linear(st, ty, exact, hi, lo, r)
        };
        let v = match op {
            "+" => sum(&b.hi, &b.lo, 1, (a.r.0 + b.r.0, a.r.1 + b.r.1)),
            "-" => sum(&b.lo, &b.hi, -1, (a.r.0 - b.r.1, a.r.1 - b.r.0)),
            "*" if b.r.0 == b.r.1 => self.scaled(st, ty, a, b.r.0),
            "*" if a.r.0 == a.r.1 => self.scaled(st, ty, b, a.r.0),
            "*" => {
                let c = [(a.r.0, b.r.0), (a.r.0, b.r.1), (a.r.1, b.r.0), (a.r.1, b.r.1)].map(|(x, y)| x.saturating_mul(y));
                Val::range(ty, (c.into_iter().fold(i128::MAX, i128::min), c.into_iter().fold(i128::MIN, i128::max)))
            }
            // Generated code rounds towards zero, Python down. The bounds below hold for both.
            "//" if b.r.0 >= 1 => {
                let r = (if a.r.0 >= 0 { a.r.0 / b.r.1 } else { a.r.0.div_euclid(b.r.0) }, a.r.1.max(0) / b.r.0);
                if a.r.0 < 0 {
                    return self.fit(Val::range(ty, r), ty);
                }
                let mut hi = shifted(&a.hi, if b.r.0 >= 2 && a.r.0 >= 1 { -1 } else { 0 });
                let k = b.r.0;
                if k == b.r.1 {
                    hi.extend(a.hi.iter().filter(|l| l.t.iter().all(|p| p.1 % k == 0)).map(|l| Lin { t: l.t.iter().map(|p| (p.0, p.1 / k)).collect(), c: l.c.div_euclid(k) }));
                    hi.rotate_right(1);
                }
                Val::closed(ty, hi, vec![], r)
            }
            "%" if b.r.0 >= 1 => {
                let hi = shifted(&b.hi, -1);
                let most = b.r.1 - 1;
                if a.r.0 >= 0 { Val::closed(ty, [hi, a.hi.clone()].concat(), vec![], (0, most.min(a.r.1))) } else { Val::closed(ty, hi, vec![], (-most, most)) }
            }
            "<<" if b.r.0 == b.r.1 && (0..63).contains(&b.r.0) && a.r.0 >= 0 => self.scaled(st, ty, a, 1 << b.r.0),
            ">>" if b.r.0 == b.r.1 && (0..64).contains(&b.r.0) => {
                let r = (a.r.0 >> b.r.0, a.r.1 >> b.r.0);
                Val::closed(ty, if a.r.0 >= 0 { a.hi.clone() } else { vec![] }, vec![], r)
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
            _ => return Val::top(ty),
        };
        self.fit(v, ty)
    }

    fn scaled(&self, st: &State, ty: VTy, a: &Val, k: i128) -> Val {
        let each = |ls: &[Lin]| ls.iter().filter_map(|l| l.scale(k)).collect::<Vec<_>>();
        let (x, y) = (a.r.0.saturating_mul(k), a.r.1.saturating_mul(k));
        let (hi, lo) = if k >= 0 { (each(&a.hi), each(&a.lo)) } else { (each(&a.lo), each(&a.hi)) };
        self.linear(st, ty, a.exact.as_ref().and_then(|l| l.scale(k)), hi, lo, (x.min(y), x.max(y)))
    }

    /// A value with the given bounds; `r` is improved with what `st` knows about them.
    fn linear(&self, st: &State, ty: VTy, exact: Option<Lin>, hi: Vec<Lin>, lo: Vec<Lin>, r: (i128, i128)) -> Val {
        let most = hi.iter().map(|l| st.upper(l, 1)).fold(r.1, i128::min);
        let least = lo.iter().map(|l| st.lower(l, 1)).fold(r.0, i128::max);
        match exact {
            Some(l) => Val::exact(ty, l, (least, most)),
            None => Val::closed(ty, hi, lo, (least, most)),
        }
    }

    fn call(&self, st: &State, name: &str, args: &[VExpr]) -> Val {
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
            "bitrev" => Val::top(VTy::I64),
            "isfinite" | "isnan" | "isinf" => Val::top(VTy::Bool),
            _ => match cast_ty(name) {
                // The wrapper leaves casts out.
                Some(_) if self.entry => a,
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
                if !is_int(a.ty) || !is_int(b.ty) || !within(a.r, type_range(ty)) || !within(b.r, type_range(ty)) {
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
            VExpr::Call { name, args } if self.entry && name == "shape_2d" && args.len() == 3 => {
                for a in &args[1..] {
                    let ge0 = VExpr::BinOp { op: ">=".into(), lhs: Box::new(a.clone()), rhs: Box::new(VExpr::Int(0)) };
                    self.refine(st, &ge0, true);
                }
                true
            }
            _ => true,
        }
    }

    // ---------------------------------------------------------------- statements

    fn block(&mut self, stmts: &[VStmt], mut st: State) -> Option<State> {
        for s in stmts {
            st = self.stmt(s, st)?;
        }
        Some(st)
    }

    fn stmt(&mut self, s: &VStmt, mut st: State) -> Option<State> {
        match s {
            VStmt::Let { name, value, .. } => self.assign(&mut st, name, value),
            VStmt::AugAssign { name, op, value, .. } => {
                let full = VExpr::BinOp { op: op.clone(), lhs: Box::new(VExpr::Var(name.clone())), rhs: Box::new(value.clone()) };
                self.assign(&mut st, name, &full);
            }
            VStmt::LocalArray { name, len, .. } => {
                if let Some(&x) = self.names.get(&format!("len {name}")) {
                    st.set(x, &Val::range(VTy::I64, (*len as i128, *len as i128)));
                }
            }
            VStmt::IndexAssign { .. } | VStmt::Index2DAssign { .. } | VStmt::Index3DAssign { .. } => {}
            VStmt::If { cond, then_body, else_body, .. } => {
                let (mut t, mut e) = (st.clone(), st);
                let (tk, ek) = (self.refine(&mut t, cond, true), self.refine(&mut e, cond, false));
                let t = if tk { self.block(then_body, t) } else { None };
                let e = if ek { self.block(else_body, e) } else { None };
                return join_opt(t, e);
            }
            VStmt::ForRange { var, start, end, step, parallel, body, .. } => return self.for_range(st, var, start, end, step.unwrap_or(1) as i128, *parallel, body),
            VStmt::While { cond, invariants, decreases, body, .. } => {
                if !self.matters(body) {
                    return self.skip(st, Some(cond), body);
                }
                let head = Head::While { cond, decreases: decreases.as_ref() };
                return self.looped(st, head, None, invariants, body);
            }
            VStmt::Break | VStmt::Continue => {
                if let Some((brk, cont)) = self.jumps.last_mut() {
                    let slot = if matches!(s, VStmt::Break) { brk } else { cont };
                    *slot = join_opt(slot.take(), Some(st));
                }
                return None;
            }
            VStmt::Return { value, .. } => {
                self.check_return(s, &st, value.as_slice());
                return None;
            }
            VStmt::ReturnTuple { values, .. } => {
                self.check_return(s, &st, values);
                return None;
            }
        }
        Some(st)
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
                (None, _) => d.reset = Some(d.reset.map_or(v.r, |r| (r.0.min(v.r.0), r.1.max(v.r.1)))),
            }
        }
        st.set(x, &v);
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

    /// True if a loop body returns or assigns a tracked variable.
    fn matters(&self, body: &[VStmt]) -> bool {
        body.iter().any(|s| match s {
            VStmt::Let { name, .. } | VStmt::AugAssign { name, .. } => self.names.contains_key(name),
            VStmt::LocalArray { name, .. } => self.names.contains_key(&format!("len {name}")),
            VStmt::ForRange { var, body, .. } => self.shared.contains(var) && self.names.contains_key(var) || self.matters(body),
            VStmt::While { body, .. } => self.matters(body),
            VStmt::If { then_body, else_body, .. } => self.matters(then_body) || self.matters(else_body),
            VStmt::Return { .. } | VStmt::ReturnTuple { .. } => true,
            _ => false,
        })
    }

    /// State after a loop that changes nothing tracked. Without `break`, its condition is false then.
    fn skip(&self, mut st: State, cond: Option<&VExpr>, body: &[VStmt]) -> Option<State> {
        match cond {
            Some(c) if !has_break(body) => self.refine(&mut st, c, false).then_some(st),
            _ => Some(st),
        }
    }

    /// `name` may hold anything from here on.
    fn forget(&mut self, st: &mut State, name: &str) {
        let Some(&x) = self.names.get(name) else { return };
        st.set(x, &Val::top(self.types[name]));
        for f in &mut self.frames {
            f.deltas.insert(name.to_string(), Delta { bounded: false, reset: None, neg: 0, pos: 0 });
        }
    }

    // ---------------------------------------------------------------- loops

    #[allow(clippy::too_many_arguments)]
    fn for_range(&mut self, mut st: State, var: &str, start: &VExpr, end: &VExpr, step: i128, parallel: bool, body: &[VStmt]) -> Option<State> {
        if !self.matters(body) {
            self.forget(&mut st, var);
            return Some(st);
        }
        let (a, b) = (self.fit(self.eval(&st, start), VTy::I64), self.fit(self.eval(&st, end), VTy::I64));
        // Without a variable of its own, the loop may run any number of times.
        let exit = match self.names.get(var).copied() {
            // `i + step` must not wrap past the limit, and the body must not change `i`.
            Some(i) if (1..=i64::MAX as i128 - b.r.1 + 1).contains(&step) && !collect_writes(body).contains(var) && self.names.contains_key(&limit_name(var)) => {
                // The limit is computed once, so the body cannot move it.
                let limit = self.names[&limit_name(var)];
                let outer = st.clone();
                st.set(limit, &b);
                st.set(i, &a);
                let span = a.lo.iter().flat_map(|l| b.hi.iter().filter_map(move |h| h.add(l, -1))).map(|l| outer.upper(&l, 1)).min().unwrap_or(INF);
                let n = (span.max(0) + step - 1) / step;
                let out = self.looped(st, Head::For { var, step }, Some(n), &[], body);
                out.map(|mut o| {
                    o.set(limit, &Val::range(VTy::I64, (-INF, INF)));
                    o
                })
            }
            _ => {
                self.forget(&mut st, var);
                let any = VExpr::Call { name: "isnan".into(), args: vec![] };
                self.looped(st, Head::While { cond: &any, decreases: None }, None, &[], body)
            }
        };
        let mut exit = exit?;
        self.forget(&mut exit, var);
        if parallel {
            // Variables assigned in a parallel body are private to each thread.
            for w in collect_writes(body) {
                self.forget(&mut exit, &w);
            }
        }
        Some(exit)
    }

    /// Runs the body once from `head`; returns the state before the next iteration and at `break`.
    fn pass(&mut self, head: &State, kind: &Head<'_>, body: &[VStmt]) -> (Option<State>, Option<State>) {
        let mut st = head.clone();
        let enters = match kind {
            Head::For { var, .. } => {
                let (i, limit) = (self.names[*var], self.names[&limit_name(var)]);
                st.bound(i, limit, -1);
                st.feasible()
            }
            Head::While { cond, .. } => self.refine(&mut st, cond, true),
        };
        self.jumps.push((None, None));
        let end = if enters { self.block(body, st) } else { None };
        let (brk, cont) = self.jumps.pop().unwrap_or_default();
        let mut next = join_opt(end, cont);
        if let (Some(n), Head::For { var, step }) = (&mut next, kind) {
            let i = self.names[*var];
            let (lo, hi) = n.range(i);
            n.set(i, &Val::exact(VTy::I64, Lin::var(i).plus(*step), (lo + step, hi + step)));
        }
        (next, brk)
    }

    /// Finds a state that holds before every iteration, and how many iterations there can be.
    fn invariant(&mut self, entry: &State, kind: &Head<'_>, limit: Option<i128>, invariants: &[VExpr], body: &[VStmt]) -> (State, Option<i128>) {
        let n = entry.n;
        // Differences and facts that the declared invariants claim. They are only candidates.
        let mut claimed = State::new(n);
        for (x, r) in self.names.iter().filter(|(k, i)| **i != 0 && !k.contains(' ')).map(|(k, i)| (*i, type_range(self.types.get(k).copied().unwrap_or(VTy::I64)))) {
            claimed.bound(x, 0, r.1);
            claimed.bound(0, x, -r.0);
        }
        let types_only = claimed.clone();
        for inv in invariants {
            self.refine(&mut claimed, inv, true);
        }
        let (outer, was_recording) = (std::mem::take(&mut self.frames), std::mem::replace(&mut self.recording, false));
        let after = |next: &Option<State>| next.as_ref().map_or_else(|| entry.clone(), |s| entry.join(s));

        // 1. Join iterations until nothing grows. What still grows after two rounds moves to the next of:
        //    -1, 0 or 1 (as in `pos <= cap`), a claimed bound, the range of its type, no bound.
        let mut head = entry.clone();
        head.facts.extend(claimed.facts.iter().filter(|f| entry.upper(f, 1) <= 0).cloned());
        for round in 0.. {
            let next = after(&self.pass(&closed(&head), kind, body).0);
            let mut stable = true;
            for k in 0..n * n {
                let (old, new) = (head.d[k], next.d[k]);
                // `INF` is the top, so every entry grows a limited number of times.
                if new <= old || old >= INF {
                    continue;
                }
                stable = false;
                let known = [-1, 0, 1, claimed.d[k], types_only.d[k]];
                head.d[k] = if round < 2 { new } else { known.into_iter().filter(|c| *c >= new && round < 12).min().unwrap_or(INF) };
            }
            let before = head.facts.len();
            head.facts.retain(|f| next.upper(f, 1) <= 0);
            if stable && head.facts.len() == before {
                break;
            }
        }
        let mut head = closed(&head);

        // 2. Each further pass starts from a sound invariant, so its result is one too.
        let measured = match kind {
            Head::While { cond, decreases: Some(m) } => self.measure(entry, &head, cond, m, body),
            _ => None,
        };
        let limit = limit.filter(|l| *l < INF / 2).or(measured);
        let mut sums: HashMap<usize, (i128, i128)> = HashMap::new();
        for _ in 0..3 {
            self.frames = vec![Frame::default()];
            let next = self.pass(&head, kind, body).0;
            for (name, d) in self.frames.pop().map(|f| f.deltas).unwrap_or_default() {
                let x = self.names[&name];
                let (e, t) = (entry.range(x), type_range(self.types[&name]));
                let start = d.reset.map_or(e, |r| (r.0.min(e.0), r.1.max(e.1)));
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
        (self.frames, self.recording) = (outer, was_recording);
        (head, limit)
    }

    fn looped(&mut self, entry: State, kind: Head<'_>, given: Option<i128>, invariants: &[VExpr], body: &[VStmt]) -> Option<State> {
        let (head, limit) = match self.found.get(&body.as_ptr()) {
            Some(f) if f.entry == entry && f.given == given => (f.head.clone(), f.limit),
            _ => {
                let (head, limit) = self.invariant(&entry, &kind, given, invariants, body);
                self.found.insert(body.as_ptr(), Found { entry, given, head: head.clone(), limit });
                (head, limit)
            }
        };
        // Record results under the invariant, and feed the sums of the enclosing loops.
        for f in &mut self.frames {
            f.inner.push(limit);
        }
        let (_, brk) = self.pass(&head, &kind, body);
        for f in &mut self.frames {
            f.inner.pop();
        }
        let mut exit = head;
        let leaves = match &kind {
            Head::For { var, .. } => {
                exit.bound(self.names[&limit_name(var)], self.names[*var], 0);
                exit.feasible()
            }
            Head::While { cond, .. } => self.refine(&mut exit, cond, false),
        };
        join_opt(leaves.then_some(exit), brk)
    }

    /// Checks that the measure `m` is not negative and drops in every iteration. Returns how many
    /// iterations that allows.
    fn measure(&mut self, entry: &State, head: &State, cond: &VExpr, m: &VExpr, body: &[VStmt]) -> Option<i128> {
        let mut st = head.clone();
        if !self.refine(&mut st, cond, true) {
            return Some(0);
        }
        let start = self.eval(&st, m);
        let old = start.exact.clone().filter(|_| start.r.0 >= 0)?;
        // The old value is written in terms of copies, which the body cannot change.
        let mut copies = Lin::num(old.c);
        for (k, &(x, a)) in old.t.iter().enumerate() {
            let &copy = self.names.get(&format!("copy {k}"))?;
            st.set(copy, &Val::exact(VTy::I64, Lin::var(x), st.range(x)));
            copies = copies.add(&Lin::var(copy), a)?;
        }
        self.jumps.push((None, None));
        let end = self.block(body, st);
        let (_, cont) = self.jumps.pop().unwrap_or_default();
        if let Some(next) = join_opt(end, cont) {
            let new = self.eval(&next, m).exact?;
            if next.upper(&new.add(&copies, -1)?, 1) > -1 {
                return None;
            }
        }
        Some(self.eval(entry, m).r.1.max(0) + 1)
    }

    // ---------------------------------------------------------------- postconditions

    fn check_return(&mut self, s: &VStmt, st: &State, values: &[VExpr]) {
        if !self.recording || values.is_empty() {
            return;
        }
        let f = self.func;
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
    for x in 0..s.n {
        s.close_over(x);
    }
    s
}

fn limit_name(var: &str) -> String {
    format!("limit {var}")
}

fn elem_range(e: VElem) -> Option<(i128, i128)> {
    let ty = crate::fp_range::elem_ty(e);
    ty.is_int().then(|| type_range(ty))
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

/// Adds the names that `let` and `+=` assign.
fn assigned_names(stmts: &[VStmt], out: &mut HashSet<String>) {
    for s in stmts {
        match s {
            VStmt::Let { name, .. } | VStmt::AugAssign { name, .. } => {
                out.insert(name.clone());
            }
            VStmt::ForRange { body, .. } | VStmt::While { body, .. } => assigned_names(body, out),
            VStmt::If { then_body, else_body, .. } => {
                assigned_names(then_body, out);
                assigned_names(else_body, out);
            }
            _ => {}
        }
    }
}

fn has_break(body: &[VStmt]) -> bool {
    body.iter().any(|s| match s {
        VStmt::Break => true,
        VStmt::If { then_body, else_body, .. } => has_break(then_body) || has_break(else_body),
        _ => false,
    })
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
                f.params.iter().any(|(p, t)| p == buf && t.elem().is_some_and(|x| crate::fp_range::elem_ty(x).is_float()))
            }
            VExpr::BinOp { op, .. } if op == "/" => true,
            VExpr::Call { name, args } => cast_ty(name).map_or(!matches!(name.as_str(), "min" | "max" | "abs"), |t| t.is_float()) || args.iter().any(|a| has_float(f, a, n)),
            _ => children(e).into_iter().any(|x| has_float(f, x, n)),
        }
    }
    matches!(e, VExpr::BinOp { op, .. } if flip(op).is_some()) && !results_in(e, n).is_empty() && !has_float(f, e, n)
}

// -------------------------------------------------------------------- relevant variables

/// Adds the variables and lengths in `e`.
fn mentioned(e: &VExpr, out: &mut HashSet<String>) {
    if let Some(key) = dim_key(e) {
        out.insert(key);
    }
    if let VExpr::Var(v) = e {
        out.insert(v.clone());
    }
    for x in children(e) {
        mentioned(x, out);
    }
}

/// Adds the variables in returned values that integer clauses are about.
fn returned(stmts: &[VStmt], f: &VFn, clauses: &[&VExpr], out: &mut HashSet<String>) {
    let of: HashSet<usize> = clauses.iter().flat_map(|c| results_in(&name_results(c, f.ret.len()), f.ret.len())).collect();
    for s in stmts {
        match s {
            VStmt::Return { value: Some(v), .. } => mentioned(v, out),
            VStmt::ReturnTuple { values, .. } => values.iter().enumerate().filter(|(i, _)| of.contains(i)).for_each(|(_, v)| mentioned(v, out)),
            VStmt::ForRange { body, .. } | VStmt::While { body, .. } => returned(body, f, clauses, out),
            VStmt::If { then_body, else_body, .. } => {
                returned(then_body, f, clauses, out);
                returned(else_body, f, clauses, out);
            }
            _ => {}
        }
    }
}

/// Adds what the values in `out` are computed from, including the conditions around their assignments.
/// Returns whether anything was new.
fn grow(stmts: &[VStmt], out: &mut HashSet<String>) -> bool {
    fn touches(stmts: &[VStmt], out: &HashSet<String>) -> bool {
        stmts.iter().any(|s| match s {
            VStmt::Let { name, .. } | VStmt::AugAssign { name, .. } => out.contains(name),
            VStmt::ForRange { body, .. } | VStmt::While { body, .. } => touches(body, out),
            VStmt::If { then_body, else_body, .. } => touches(then_body, out) || touches(else_body, out),
            VStmt::Return { value: Some(v), .. } => !matches!(v, VExpr::Int(_) | VExpr::Bool(_)) && dim_key(v).is_none(),
            VStmt::ReturnTuple { .. } => true,
            _ => false,
        })
    }
    let before = out.len();
    for s in stmts {
        match s {
            VStmt::Let { name, value, .. } | VStmt::AugAssign { name, value, .. } if out.contains(name) => mentioned(value, out),
            VStmt::ForRange { var, body, .. } if touches(body, out) => {
                out.insert(var.clone());
                out.insert(limit_name(var));
                stmt_exprs(s).into_iter().for_each(|e| mentioned(e, out));
                grow(body, out);
            }
            VStmt::While { body, decreases, .. } if touches(body, out) => {
                stmt_exprs(s).into_iter().for_each(|e| mentioned(e, out));
                if decreases.is_some() {
                    (0..MAX_TERMS).for_each(|k| { out.insert(format!("copy {k}")); });
                }
                grow(body, out);
            }
            VStmt::If { then_body, else_body, .. } if touches(then_body, out) || touches(else_body, out) => {
                stmt_exprs(s).into_iter().for_each(|e| mentioned(e, out));
                grow(then_body, out);
                grow(else_body, out);
            }
            VStmt::If { cond, then_body, else_body, .. } => {
                // A guard such as `if pos + 8 > cap: return -1` limits the variables in it.
                let mut guard = HashSet::new();
                mentioned(cond, &mut guard);
                if (jumps(then_body) || jumps(else_body)) && guard.iter().any(|v| out.contains(v)) {
                    out.extend(guard);
                }
                grow(then_body, out);
                grow(else_body, out);
            }
            _ => {}
        }
    }
    out.len() != before
}

/// True if `stmts` end by leaving the block.
fn jumps(stmts: &[VStmt]) -> bool {
    matches!(stmts.last(), Some(VStmt::Return { .. } | VStmt::ReturnTuple { .. } | VStmt::Break | VStmt::Continue))
}

/// Adds the variables that a precondition relates to one in `out`.
fn grow_requires(f: &VFn, out: &mut HashSet<String>) -> bool {
    let before = out.len();
    for c in f.requires.iter().flat_map(|(r, _)| conjuncts(r)) {
        let mut m = HashSet::new();
        mentioned(c, &mut m);
        if m.iter().any(|v| out.contains(v)) {
            out.extend(m);
        }
    }
    out.len() != before
}
