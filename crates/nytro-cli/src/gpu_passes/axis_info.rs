//! Static `AxisInfo` Divisibility, Contiguity, Constancy & 128-bit Vectorization Pass.
//!
//! Inspired by Triton's `lib/Analysis/AxisInfo.cpp` lattice:
//! For any integer expression evaluated along a parallel thread/column axis `t`,
//! tracks:
//! - `contiguity`: largest power-of-2 run of consecutive `t` values whose results
//!   increase by strictly `+1` (stride-1 coalesced memory access!).
//! - `divisibility`: largest power-of-2 guaranteed to divide the expression value
//!   (mined from constants, shifts, multiplications, and `func.requires` contracts).
//! - `constancy`: largest power-of-2 run of consecutive `t` values where the
//!   expression evaluates to the exact same value (warp-uniform / broadcastable!).
//! - `const_val`: optional exact compile-time integer constant.

use std::collections::{HashMap, HashSet};

use crate::pyvir::{BinOp, ElemTy, Expr, Function, Stmt, Ty, UnaryOp};

/// Power-of-2 lattice element (mirrors Triton's `AxisInfo` for 1D thread/column axis).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AxisInfo {
    pub contiguity: u32,
    pub divisibility: u32,
    pub constancy: u32,
    pub const_val: Option<i64>,
}

/// Cap on tracked power-of-2 alignment/vectorization (128 elements covers up to 1024-bit).
pub const MAX_AXIS_POW2: u32 = 128;

impl AxisInfo {
    /// Conservative bottom element (unknown non-contiguous, 1-aligned, non-constant).
    pub const fn unknown() -> Self {
        Self {
            contiguity: 1,
            divisibility: 1,
            constancy: 1,
            const_val: None,
        }
    }

    /// A uniform scalar (invariant across all lanes in a warp / vector width).
    pub const fn uniform(divisibility: u32) -> Self {
        Self {
            contiguity: 1,
            divisibility: if divisibility == 0 { 1 } else { divisibility },
            constancy: MAX_AXIS_POW2,
            const_val: None,
        }
    }

    /// A compile-time constant integer `v`.
    pub fn constant(v: i64) -> Self {
        Self {
            contiguity: 1,
            divisibility: pow2_divisibility(v),
            constancy: MAX_AXIS_POW2,
            const_val: Some(v),
        }
    }

    /// The primary stride-1 thread/column axis `t` (e.g. `i` in `prange(0, n)` or
    /// `c` in cooperative `for c in range(0, cols)`), aligned to `base_div` at vector starts.
    pub const fn axis_var(base_div: u32) -> Self {
        Self {
            contiguity: MAX_AXIS_POW2,
            divisibility: if base_div == 0 { 1 } else { base_div },
            constancy: 1,
            const_val: None,
        }
    }

    /// Lattice join (conservative meet of two control-flow paths).
    pub fn join(self, other: Self) -> Self {
        Self {
            contiguity: gcd_pow2(self.contiguity, other.contiguity),
            divisibility: gcd_pow2(self.divisibility, other.divisibility),
            constancy: gcd_pow2(self.constancy, other.constancy),
            const_val: if self.const_val == other.const_val {
                self.const_val
            } else {
                None
            },
        }
    }

    pub fn add(self, rhs: Self) -> Self {
        if let (Some(a), Some(b)) = (self.const_val, rhs.const_val) {
            if let Some(s) = a.checked_add(b) {
                return Self::constant(s);
            }
        }
        let div = gcd_pow2(self.divisibility, rhs.divisibility);
        // Contiguous + uniform => contiguous (capped by the uniform operand's constancy & alignment)
        let cont = if self.contiguity > 1 && rhs.constancy > 1 {
            self.contiguity.min(rhs.constancy)
        } else if rhs.contiguity > 1 && self.constancy > 1 {
            rhs.contiguity.min(self.constancy)
        } else {
            1
        };
        let cnst = gcd_pow2(self.constancy, rhs.constancy);
        Self {
            contiguity: cont,
            divisibility: div,
            constancy: cnst,
            const_val: None,
        }
    }

    pub fn sub(self, rhs: Self) -> Self {
        if let (Some(a), Some(b)) = (self.const_val, rhs.const_val) {
            if let Some(d) = a.checked_sub(b) {
                return Self::constant(d);
            }
        }
        let div = gcd_pow2(self.divisibility, rhs.divisibility);
        // Contiguous - uniform => contiguous
        let cont = if self.contiguity > 1 && rhs.constancy > 1 {
            self.contiguity.min(rhs.constancy)
        } else {
            1
        };
        let cnst = gcd_pow2(self.constancy, rhs.constancy);
        Self {
            contiguity: cont,
            divisibility: div,
            constancy: cnst,
            const_val: None,
        }
    }

    pub fn mul(self, rhs: Self) -> Self {
        if let (Some(a), Some(b)) = (self.const_val, rhs.const_val) {
            if let Some(p) = a.checked_mul(b) {
                return Self::constant(p);
            }
        }
        if self.const_val == Some(1) {
            return rhs;
        }
        if rhs.const_val == Some(1) {
            return self;
        }
        let div = sat_mul_pow2(self.divisibility, rhs.divisibility);
        let cnst = gcd_pow2(self.constancy, rhs.constancy);
        Self {
            contiguity: 1,
            divisibility: div,
            constancy: cnst,
            const_val: None,
        }
    }

    pub fn shl(self, rhs: Self) -> Self {
        if let Some(k) = rhs.const_val {
            if (0..=6).contains(&k) {
                let factor = 1u32 << (k as u32);
                if let Some(a) = self.const_val {
                    if let Some(v) = a.checked_shl(k as u32) {
                        return Self::constant(v);
                    }
                }
                return Self {
                    contiguity: 1,
                    divisibility: sat_mul_pow2(self.divisibility, factor),
                    constancy: self.constancy,
                    const_val: None,
                };
            }
        }
        Self::unknown()
    }

    pub fn div_const(self, rhs: Self) -> Self {
        if let Some(d) = rhs.const_val {
            if d > 0 && (d as u64).is_power_of_two() {
                let du = (d as u64).min(MAX_AXIS_POW2 as u64) as u32;
                if let Some(a) = self.const_val {
                    return Self::constant(a / d);
                }
                // Contiguous axis divided by power-of-2 `d` becomes constant over `d` lanes
                let cnst = if self.contiguity >= du && self.divisibility >= du {
                    du
                } else {
                    self.constancy
                };
                let div = (self.divisibility / du).max(1);
                return Self {
                    contiguity: 1,
                    divisibility: div,
                    constancy: cnst,
                    const_val: None,
                };
            }
        }
        Self::unknown()
    }
}

/// Largest power-of-2 <= `MAX_AXIS_POW2` dividing `v` (`0` is divisible by `MAX_AXIS_POW2`).
pub fn pow2_divisibility(v: i64) -> u32 {
    if v == 0 {
        return MAX_AXIS_POW2;
    }
    let tz = v.unsigned_abs().trailing_zeros().min(7);
    (1u32 << tz).min(MAX_AXIS_POW2)
}

#[inline]
fn gcd_pow2(a: u32, b: u32) -> u32 {
    a.min(b).max(1)
}

#[inline]
fn sat_mul_pow2(a: u32, b: u32) -> u32 {
    a.saturating_mul(b).min(MAX_AXIS_POW2).max(1)
}

/// Environment mapping symbolic variables and buffer dimensions to their static `AxisInfo`.
#[derive(Clone, Debug, Default)]
pub struct AxisEnv {
    pub vars: HashMap<String, AxisInfo>,
    pub buf_len_div: HashMap<String, u32>,
    pub buf_cols_div: HashMap<String, u32>,
    pub buf_d2_div: HashMap<String, u32>,
}

impl AxisEnv {
    /// Seeds an `AxisEnv` from a function's parameters, `requires(...)` contracts, and
    /// active parallel axis variable (`axis_var`).
    pub fn from_function(func: &Function, axis_var: &str, uniform_vars: &[&str]) -> Self {
        let mut env = Self::default();
        for p in &func.params {
            if !p.ty.is_any_slice() {
                env.vars.insert(p.name.clone(), AxisInfo::uniform(1));
            }
        }
        for &uv in uniform_vars {
            env.vars.insert(uv.to_string(), AxisInfo::uniform(1));
        }
        env.vars.insert(axis_var.to_string(), AxisInfo::axis_var(MAX_AXIS_POW2));

        // Harvest alignment/divisibility contracts from `func.requires`
        for (req, _) in &func.requires {
            env.harvest_requires(req);
        }
        env
    }

    fn harvest_requires(&mut self, expr: &Expr) {
        match expr {
            Expr::BinOp { op: BinOp::And, lhs, rhs, .. } => {
                self.harvest_requires(lhs);
                self.harvest_requires(rhs);
            }
            Expr::BinOp { op: BinOp::Eq, lhs, rhs, .. } => {
                // Pattern 1: `cols(x) == 4096` / `len(x) == 1024` / `dim2(x) == 64`
                if let Expr::Int(k, _) = rhs.as_ref() {
                    let d = pow2_divisibility(*k);
                    self.record_dim_div(lhs, d);
                } else if let Expr::Int(k, _) = lhs.as_ref() {
                    let d = pow2_divisibility(*k);
                    self.record_dim_div(rhs, d);
                }
                // Pattern 2: `cols(x) % 4 == 0` / `(len(x) & 3) == 0`
                if matches!(rhs.as_ref(), Expr::Int(0, _)) {
                    self.harvest_mod_zero(lhs);
                } else if matches!(lhs.as_ref(), Expr::Int(0, _)) {
                    self.harvest_mod_zero(rhs);
                }
            }
            _ => {}
        }
    }

    fn harvest_mod_zero(&mut self, expr: &Expr) {
        if let Expr::BinOp { op, lhs, rhs, .. } = expr {
            if *op == BinOp::Mod {
                if let Expr::Int(k, _) = rhs.as_ref() {
                    if *k > 0 {
                        self.record_dim_div(lhs, pow2_divisibility(*k));
                    }
                }
            } else if *op == BinOp::BitAnd {
                if let Expr::Int(mask, _) = rhs.as_ref() {
                    let m = *mask + 1;
                    if m > 0 && (m as u64).is_power_of_two() {
                        self.record_dim_div(lhs, pow2_divisibility(m));
                    }
                }
            }
        }
    }

    fn record_dim_div(&mut self, expr: &Expr, div: u32) {
        match expr {
            Expr::Len(b, _) => {
                let e = self.buf_len_div.entry(b.clone()).or_insert(1);
                *e = (*e).max(div);
            }
            Expr::Cols(b, _) => {
                let e = self.buf_cols_div.entry(b.clone()).or_insert(1);
                *e = (*e).max(div);
            }
            Expr::Dim2(b, _) => {
                let e = self.buf_d2_div.entry(b.clone()).or_insert(1);
                *e = (*e).max(div);
            }
            Expr::Var(v, _) => {
                let cur = self.vars.get(v).copied().unwrap_or(AxisInfo::uniform(1));
                self.vars.insert(
                    v.clone(),
                    AxisInfo {
                        divisibility: cur.divisibility.max(div),
                        ..cur
                    },
                );
            }
            _ => {}
        }
    }

    pub fn eval(&self, expr: &Expr) -> AxisInfo {
        match expr {
            Expr::Int(v, _) => AxisInfo::constant(*v),
            Expr::Var(n, _) => self.vars.get(n).copied().unwrap_or(AxisInfo::unknown()),
            Expr::Len(b, _) => AxisInfo::uniform(*self.buf_len_div.get(b).unwrap_or(&1)),
            Expr::Rows(_, _) => AxisInfo::uniform(1),
            Expr::Cols(b, _) => AxisInfo::uniform(*self.buf_cols_div.get(b).unwrap_or(&1)),
            Expr::Dim0(_, _) | Expr::Dim1(_, _) => AxisInfo::uniform(1),
            Expr::Dim2(b, _) => AxisInfo::uniform(*self.buf_d2_div.get(b).unwrap_or(&1)),
            Expr::UnaryOp { op: UnaryOp::Neg, expr, .. } => {
                let a = self.eval(expr);
                if let Some(v) = a.const_val {
                    if let Some(nv) = v.checked_neg() {
                        return AxisInfo::constant(nv);
                    }
                }
                AxisInfo {
                    contiguity: 1,
                    divisibility: a.divisibility,
                    constancy: a.constancy,
                    const_val: None,
                }
            }
            Expr::BinOp { op, lhs, rhs, .. } => {
                let l = self.eval(lhs);
                let r = self.eval(rhs);
                match op {
                    BinOp::Add => l.add(r),
                    BinOp::Sub => l.sub(r),
                    BinOp::Mul => l.mul(r),
                    BinOp::Shl => l.shl(r),
                    BinOp::FloorDiv => l.div_const(r),
                    BinOp::Shr => {
                        if let Some(k) = r.const_val {
                            if (0..=6).contains(&k) {
                                return l.div_const(AxisInfo::constant(1i64 << k));
                            }
                        }
                        AxisInfo::unknown()
                    }
                    _ => AxisInfo::unknown(),
                }
            }
            Expr::Call { name, args, .. }
                if matches!(name.as_str(), "i64" | "int" | "i32" | "u64" | "u32")
                    && args.len() == 1 =>
            {
                self.eval(&args[0])
            }
            _ => AxisInfo::unknown(),
        }
    }
}

/// Computes the maximum hardware vectorization width (in elements) up to 128 bits (`16` bytes)
/// for a memory access with `elem` element type and index `AxisInfo`.
/// When `allow_runtime_align_guard` is true, allows vectorization even if static `divisibility`
/// is 1 because the emitter guards the vector loop with a runtime alignment & tail check.
pub fn max_vector_width(elem: ElemTy, idx_info: AxisInfo, allow_runtime_align_guard: bool) -> u32 {
    let bytes = elem.byte_size() as u32;
    if bytes == 0 || bytes > 16 {
        return 1;
    }
    let hw_max = (16 / bytes).min(8); // 8 for bf16/f16/u16, 4 for f32/i32, 2 for f64/i64
    let mut vw = hw_max.min(idx_info.contiguity);
    if !allow_runtime_align_guard {
        vw = vw.min(idx_info.divisibility);
    }
    // Snap down to power of 2
    if vw >= 8 {
        8
    } else if vw >= 4 {
        4
    } else if vw >= 2 {
        2
    } else {
        1
    }
}

/// A memory access along the parallel axis that one vector load or store can serve.
#[derive(Clone, Debug)]
pub struct ContigAccess {
    pub buf: String,
    pub elem: ElemTy,
    pub is_2d: bool,
    /// Source text of the (column) index: the axis variable itself, or a packed index.
    pub index: String,
    /// `1` for `buf[i]`; `K` for a packed read `buf[i // K]`, where `K` lanes share one element.
    pub div: u32,
    /// The source reads the buffer under a condition, so the vector path must check at run time that the
    /// whole vector is inside the buffer.
    pub check_len: bool,
    /// The source clamps a packed index to this value; the vector path must check that it never does.
    pub limit: Option<Expr>,
}

/// Vectorization plan produced by `AxisInfo` analysis for a 1D `prange` or cooperative 2D inner loop.
#[derive(Clone, Debug)]
pub struct VectorizePlan {
    /// Vector factor `vw` (`2`, `4`, or `8` elements per thread per iteration).
    pub width: u32,
    /// Buffers accessed with stride-1 contiguous indexing along `axis_var` (candidates for `v4`/`v2` load/store).
    pub contiguous_bufs: Vec<String>,
    /// Contiguous reads loaded once per vector step.
    pub reads: Vec<ContigAccess>,
    /// Contiguous writes stored once per vector step.
    pub writes: Vec<ContigAccess>,
    /// `f32` buffers read as `buf[<same for all lanes>, row, axis]`, loaded where they are used.
    pub reads_3d: Vec<String>,
    /// True if every contiguous buffer's static stride/length is already proven aligned to `width`.
    pub statically_aligned: bool,
    /// The loop starts at a multiple of `width`, so lane `k` of a step has `axis % width == k`.
    pub aligned_start: bool,
    /// Top-level body statements that compute the same values in every lane; emitted once per step.
    pub uniform_stmts: Vec<usize>,
    /// Emit each statement for all lanes before the next one (needed for inner loops and `reads_3d`).
    pub stmt_major: bool,
}

/// `axis // K` or `axis >> k` for a power of two `K >= 2`.
fn axis_div(e: &Expr, axis: &str) -> Option<u32> {
    let Expr::BinOp { op, lhs, rhs, .. } = e else { return None };
    let (Expr::Var(v, _), Expr::Int(k, _)) = (lhs.as_ref(), rhs.as_ref()) else { return None };
    match op {
        _ if v != axis => None,
        BinOp::FloorDiv if *k >= 2 && *k <= 1 << 20 && (*k as u64).is_power_of_two() => Some(*k as u32),
        BinOp::Shr if (1..=20).contains(k) => Some(1 << *k),
        _ => None,
    }
}

fn any_expr(e: &Expr, f: &mut dyn FnMut(&Expr) -> bool) -> bool {
    f(e) || match e {
        Expr::Index { index, .. } => any_expr(index, f),
        Expr::Index2D { row, col, .. } => any_expr(row, f) || any_expr(col, f),
        Expr::Index3D { i0, i1, i2, .. } => any_expr(i0, f) || any_expr(i1, f) || any_expr(i2, f),
        Expr::UnaryOp { expr, .. } => any_expr(expr, f),
        Expr::BinOp { lhs, rhs, .. } => any_expr(lhs, f) || any_expr(rhs, f),
        Expr::Call { args, .. } => args.iter().any(|a| any_expr(a, f)),
        _ => false,
    }
}

/// Calls `f` on every statement, nested ones included.
fn each_stmt<'a>(body: &'a [Stmt], f: &mut dyn FnMut(&'a Stmt)) {
    for s in body {
        f(s);
        match s {
            Stmt::If { then_body, else_body, .. } => {
                each_stmt(then_body, f);
                each_stmt(else_body, f);
            }
            Stmt::ForRange { body, .. } | Stmt::While { body, .. } => each_stmt(body, f),
            _ => {}
        }
    }
}

fn assigned_names(body: &[Stmt]) -> HashSet<&str> {
    let mut names = HashSet::new();
    each_stmt(body, &mut |s| {
        if let Stmt::Let { name, .. } | Stmt::AugAssign { name, .. } | Stmt::ForRange { var: name, .. } = s {
            names.insert(name.as_str());
        }
    });
    names
}

/// Finds the top-level statements whose results are the same for all lanes of an aligned `width`-wide step.
fn uniform_stmts(body: &[Stmt], axis: &str, width: u32, written: &HashSet<String>) -> Vec<usize> {
    let assigned = assigned_names(body);
    let mut uniform = assigned.clone();
    // A name whose first assignment reads the name itself carries a value into the body (an accumulator).
    let mut seen = HashSet::new();
    each_stmt(body, &mut |s| {
        if let Stmt::Let { name, value, .. } = s {
            if seen.insert(name.as_str()) && any_expr(value, &mut |e| matches!(e, Expr::Var(v, _) if v == name)) {
                uniform.remove(name.as_str());
            }
        }
    });
    fn same(e: &Expr, axis: &str, width: u32, written: &HashSet<String>, assigned: &HashSet<&str>, uniform: &HashSet<&str>) -> bool {
        let rec = |e: &Expr| same(e, axis, width, written, assigned, uniform);
        if axis_div(e, axis).is_some_and(|k| k >= width) {
            return true;
        }
        match e {
            Expr::Var(v, _) => v != axis && (!assigned.contains(v.as_str()) || uniform.contains(v.as_str())),
            Expr::Index { buf, index, .. } => !written.contains(buf) && rec(index),
            Expr::Index2D { buf, row, col, .. } => !written.contains(buf) && rec(row) && rec(col),
            Expr::Index3D { .. } => false,
            Expr::UnaryOp { expr, .. } => rec(expr),
            Expr::BinOp { lhs, rhs, .. } => rec(lhs) && rec(rhs),
            Expr::Call { args, .. } => args.iter().all(rec),
            _ => true,
        }
    }
    loop {
        let ok = |s: &Stmt| -> bool {
            let same = |e: &Expr| same(e, axis, width, written, &assigned, &uniform);
            let pure_let = |s: &Stmt| matches!(s, Stmt::Let { name, value, .. } if uniform.contains(name.as_str()) && same(value));
            match s {
                Stmt::If { cond, then_body, else_body, .. } => same(cond) && then_body.iter().chain(else_body).all(pure_let),
                _ => pure_let(s),
            }
        };
        let hoisted: Vec<usize> = (0..body.len()).filter(|&i| ok(&body[i])).collect();
        let mut drop: HashSet<&str> = HashSet::new();
        for (i, s) in body.iter().enumerate().filter(|(i, _)| !hoisted.contains(i)) {
            drop.extend(assigned_names(std::slice::from_ref(s)));
            // Later lanes see only the final value, so a per-lane statement must not read an earlier one.
            let later: HashSet<&str> = hoisted.iter().filter(|&&h| h > i).flat_map(|&h| assigned_names(&body[h..=h])).collect();
            each_stmt(std::slice::from_ref(s), &mut |s| {
                let exprs: Vec<&Expr> = match s {
                    Stmt::Let { value, .. } | Stmt::AugAssign { value, .. } => vec![value],
                    Stmt::IndexAssign { index, value, .. } => vec![index, value],
                    Stmt::Index2DAssign { row, col, value, .. } => vec![row, col, value],
                    Stmt::If { cond, .. } => vec![cond],
                    Stmt::ForRange { start, end, .. } => vec![start, end],
                    _ => vec![],
                };
                for e in exprs {
                    any_expr(e, &mut |e| {
                        if let Expr::Var(v, _) = e {
                            drop.extend(later.get(v.as_str()).copied());
                        }
                        false
                    });
                }
            });
        }
        let before = uniform.len();
        uniform.retain(|n| !drop.contains(n));
        if uniform.len() == before {
            return hoisted;
        }
    }
}

struct Scan<'a> {
    axis: &'a str,
    row: Option<&'a str>,
    env: AxisEnv,
    elems: HashMap<&'a str, ElemTy>,
    assigned: HashSet<&'a str>,
    nested_vars: HashSet<&'a str>,
    /// Variables that hold a packed index, with their divisor and the limit they are clamped to.
    packed_vars: HashMap<&'a str, (u32, Option<&'a Expr>)>,
    width: u32,
    static_aligned: bool,
    aligned_start: bool,
    uniform_bufs: HashSet<String>,
    reads: HashMap<String, ContigAccess>,
    writes: HashMap<String, ContigAccess>,
    reads_3d: HashSet<String>,
}

impl<'a> Scan<'a> {
    /// Same value in all lanes, and not computed by the loop body (enclosing loop variables are fine).
    fn outer_scalar(&self, e: &Expr) -> bool {
        !any_expr(e, &mut |e| match e {
            Expr::Var(v, _) => {
                v == self.axis || (self.assigned.contains(v.as_str()) && !self.nested_vars.contains(v.as_str()))
            }
            Expr::Index { .. } | Expr::Index2D { .. } | Expr::Index3D { .. } => true,
            _ => false,
        })
    }

    /// Records `v = axis // K`, optionally followed at once by `if v > limit: v = limit`.
    fn find_packed_vars(&mut self, body: &'a [Stmt], times_assigned: &HashMap<&str, usize>) {
        for (i, s) in body.iter().enumerate() {
            let Stmt::Let { name, value, .. } = s else { continue };
            let Some(k) = axis_div(value, self.axis) else { continue };
            let limit = match body.get(i + 1) {
                Some(Stmt::If { cond: Expr::BinOp { op: BinOp::Gt, lhs, rhs, .. }, then_body, else_body, .. })
                    if matches!(lhs.as_ref(), Expr::Var(v, _) if v == name)
                        && else_body.is_empty()
                        && self.outer_scalar(rhs)
                        && matches!(then_body.as_slice(), [Stmt::Let { name: n, value: v, .. }]
                            if n == name && v.format_canonical() == rhs.format_canonical()) =>
                {
                    Some(rhs.as_ref())
                }
                _ => None,
            };
            if times_assigned[name.as_str()] == 1 + limit.is_some() as usize {
                self.packed_vars.insert(name, (k, limit));
            }
        }
    }

    /// Divisor and clamp limit of a packed index: `axis // K` or a variable from `find_packed_vars`.
    fn packed(&self, e: &Expr) -> Option<(u32, Option<&'a Expr>)> {
        match e {
            Expr::Var(v, _) => self.packed_vars.get(v.as_str()).copied(),
            _ => axis_div(e, self.axis).map(|k| (k, None)),
        }
    }

    fn is_axis(&self, e: &Expr) -> bool {
        matches!(e, Expr::Var(v, _) if v == self.axis)
    }

    fn is_row(&self, e: &Expr) -> bool {
        matches!((e, self.row), (Expr::Var(v, _), Some(r)) if v == r)
    }

    fn add_read(&mut self, acc: ContigAccess) -> bool {
        let buf = &acc.buf;
        // Disallow reading a buffer AFTER it was written in the same body, or mixed uniform+contig
        if self.writes.contains_key(buf) || self.uniform_bufs.contains(buf) {
            return false;
        }
        if let Some(prev) = self.reads.get_mut(buf) {
            prev.check_len |= acc.check_len;
            return prev.is_2d == acc.is_2d && prev.index == acc.index;
        }
        self.reads.insert(buf.clone(), acc);
        true
    }

    /// Narrows the vector width for an access by `index`; false if it cannot be vectorized.
    fn narrow(&mut self, elem: ElemTy, index: &Expr, static_div: Option<u32>) -> bool {
        let info = self.env.eval(index);
        let w = max_vector_width(elem, info, true);
        if w < 2 {
            return false;
        }
        self.static_aligned &= match static_div {
            Some(d) => d >= w,
            None => max_vector_width(elem, info, false) >= w,
        };
        self.width = self.width.min(w);
        true
    }

    /// Visits a read expression. `cond` is true where the source may skip evaluating it.
    fn expr(&mut self, e: &Expr, cond: bool) -> bool {
        match e {
            Expr::Index { buf, index, .. } => {
                let Some(&elem) = self.elems.get(buf.as_str()) else {
                    return false;
                };
                if self.env.eval(index).constancy >= 8 {
                    // Uniform broadcast load (e.g. `scale[row]`): safe at any vector width
                    // as long as the same buffer is not also contiguously accessed.
                    if self.reads.contains_key(buf) || self.writes.contains_key(buf) {
                        return false;
                    }
                    self.uniform_bufs.insert(buf.clone());
                    return true;
                }
                let acc = ContigAccess {
                    buf: buf.clone(),
                    elem,
                    is_2d: false,
                    index: index.format_canonical(),
                    div: 1,
                    check_len: cond,
                    limit: None,
                };
                if !self.is_axis(index) {
                    return match self.packed(index) {
                        Some((div, limit)) if elem == ElemTy::U8 && self.aligned_start => {
                            self.static_aligned = false;
                            self.add_read(ContigAccess { div, limit: limit.cloned(), ..acc })
                        }
                        _ => false,
                    };
                }
                matches!(elem, ElemTy::F32 | ElemTy::BF16 | ElemTy::F16 | ElemTy::I32 | ElemTy::U32 | ElemTy::U8)
                    && self.narrow(elem, index, None)
                    && self.add_read(acc)
            }
            Expr::Index2D { buf, row, col, .. } => {
                let Some(&elem) = self.elems.get(buf.as_str()) else {
                    return false;
                };
                let cols_div = *self.env.buf_cols_div.get(buf).unwrap_or(&1);
                matches!(elem, ElemTy::F32 | ElemTy::BF16 | ElemTy::F16 | ElemTy::I32 | ElemTy::U32 | ElemTy::U8)
                    && self.is_row(row)
                    && self.is_axis(col)
                    && self.narrow(elem, col, Some(cols_div))
                    && self.add_read(ContigAccess {
                        buf: buf.clone(),
                        elem,
                        is_2d: true,
                        index: col.format_canonical(),
                        div: 1,
                        check_len: cond,
                        limit: None,
                    })
            }
            Expr::Index3D { buf, i0, i1, i2, .. } => {
                // Loaded at the first lane that needs it, which must dominate the other lanes.
                if cond
                    || self.elems.get(buf.as_str()) != Some(&ElemTy::F32)
                    || self.writes.contains_key(buf)
                    || !(self.is_row(i1) && self.is_axis(i2) && self.outer_scalar(i0))
                {
                    return false;
                }
                self.static_aligned = false;
                self.width = self.width.min(4);
                self.reads_3d.insert(buf.clone());
                true
            }
            Expr::UnaryOp { expr, .. } => self.expr(expr, cond),
            Expr::BinOp { op, lhs, rhs, .. } => {
                self.expr(lhs, cond) && self.expr(rhs, cond || matches!(op, BinOp::And | BinOp::Or))
            }
            Expr::Call { args, .. } => args.iter().all(|a| self.expr(a, cond)),
            _ => true,
        }
    }

    fn write(&mut self, buf: &str, index: &Expr, is_2d: bool) -> bool {
        let Some(&elem) = self.elems.get(buf) else {
            return false;
        };
        if !matches!(elem, ElemTy::F32 | ElemTy::BF16 | ElemTy::F16 | ElemTy::I32 | ElemTy::U32)
            || self.uniform_bufs.contains(buf)
            || self.reads_3d.contains(buf)
            || self.reads.get(buf).is_some_and(|r| r.div != 1)
            || self.writes.contains_key(buf)
            || !self.is_axis(index)
        {
            return false;
        }
        let static_div = is_2d.then(|| *self.env.buf_cols_div.get(buf).unwrap_or(&1));
        if !self.narrow(elem, index, static_div) {
            return false;
        }
        let acc = ContigAccess { buf: buf.into(), elem, is_2d, index: index.format_canonical(), div: 1, check_len: false, limit: None };
        self.writes.insert(buf.into(), acc);
        true
    }
}

/// Analyzes a 1D `prange(0, n)` body (or inner cooperative `for c in range(0, cols)` body) using `AxisInfo`
/// to determine if all memory accesses along `axis_var` are stride-1 contiguous (or packed bytes) and
/// eligible for 128-bit hardware vectorization (`ld.global.v4.f32`, `ld.global.v4.u32` for 8x bf16/f16).
/// Cooperative bodies may contain inner loops over scalars, such as a sum over the first axis of a 3D buffer.
pub fn analyze_loop_vectorization(
    func: &Function,
    axis_var: &str,
    row_var: Option<&str>,
    start: &Expr,
    body: &[Stmt],
    vt: &HashMap<String, Ty>,
) -> Option<VectorizePlan> {
    let uniform_vars: Vec<&str> = row_var.into_iter().collect();
    let mut env = AxisEnv::from_function(func, axis_var, &uniform_vars);

    // Propagate pre-loop pure scalar `Let`s if present
    for s in &func.body {
        if let Stmt::Let { name, value, .. } = s {
            let info = env.eval(value);
            env.vars.insert(name.clone(), info);
        } else if matches!(s, Stmt::ForRange { .. }) {
            break;
        }
    }

    let mut written: HashSet<String> = HashSet::new();
    let mut times_assigned: HashMap<&str, usize> = HashMap::new();
    each_stmt(body, &mut |s| match s {
        Stmt::IndexAssign { buf, .. } | Stmt::Index2DAssign { buf, .. } | Stmt::Index3DAssign { buf, .. } => {
            written.insert(buf.clone());
        }
        Stmt::Let { name, .. } | Stmt::AugAssign { name, .. } => *times_assigned.entry(name).or_insert(0) += 1,
        _ => {}
    });
    let mut scan = Scan {
        axis: axis_var,
        row: row_var,
        env,
        elems: func.params.iter().filter_map(|p| Some((p.name.as_str(), p.ty.elem_ty()?))).collect(),
        assigned: assigned_names(body),
        nested_vars: HashSet::new(),
        packed_vars: HashMap::new(),
        width: 8,
        static_aligned: true,
        aligned_start: matches!(start, Expr::Int(v, _) if v % 8 == 0),
        uniform_bufs: HashSet::new(),
        reads: HashMap::new(),
        writes: HashMap::new(),
        reads_3d: HashSet::new(),
    };
    scan.find_packed_vars(body, &times_assigned);
    let mut nested = false;

    for stmt in body {
        let ok = match stmt {
            Stmt::Requires(_, _) | Stmt::Ensures(_, _) => true,
            Stmt::Let { name, value, .. } => {
                let ok = scan.expr(value, false);
                if vt.get(name).is_some_and(|t| t.is_int()) {
                    let info = scan.env.eval(value);
                    scan.env.vars.insert(name.clone(), info);
                }
                ok
            }
            Stmt::AugAssign { value, .. } => scan.expr(value, false),
            // Visit the RHS first so in-place `x[i] = x[i] * s` records the read before the write.
            Stmt::IndexAssign { buf, index, value, .. } => scan.expr(value, false) && scan.write(buf, index, false),
            Stmt::Index2DAssign { buf, row, col, value, .. } => {
                scan.expr(value, false) && scan.is_row(row) && scan.write(buf, col, true)
            }
            // Pure scalar `If` (e.g. `if xp > mp: mp = xp`).
            Stmt::If { cond, then_body, else_body, .. } => {
                scan.expr(cond, false)
                    && then_body.iter().chain(else_body).all(|s| match s {
                        Stmt::Let { value, .. } | Stmt::AugAssign { value, .. } => scan.expr(value, true),
                        _ => false,
                    })
            }
            Stmt::ForRange { var, start, end, parallel: false, body: inner, .. } if row_var.is_some() => {
                nested = true;
                let bounds_ok = scan.outer_scalar(start) && scan.outer_scalar(end);
                scan.nested_vars.insert(var);
                scan.env.vars.insert(var.clone(), AxisInfo::uniform(1));
                bounds_ok
                    && inner.iter().all(|s| match s {
                        Stmt::Let { value, .. } | Stmt::AugAssign { value, .. } => scan.expr(value, false),
                        _ => false,
                    })
            }
            _ => false,
        };
        if !ok {
            return None;
        }
    }

    let width = scan.width;
    if (scan.reads.is_empty() && scan.writes.is_empty() && scan.reads_3d.is_empty())
        || width < 2
        || scan.reads.values().any(|r| r.div > width)
    {
        return None;
    }

    let sorted = |m: HashMap<String, ContigAccess>| {
        let mut v: Vec<ContigAccess> = m.into_values().collect();
        v.sort_by(|a, b| a.buf.cmp(&b.buf));
        v
    };
    let (reads, writes) = (sorted(scan.reads), sorted(scan.writes));
    let mut reads_3d: Vec<String> = scan.reads_3d.into_iter().collect();
    reads_3d.sort();
    let mut contiguous_bufs: Vec<String> =
        reads.iter().chain(&writes).map(|a| a.buf.clone()).chain(reads_3d.iter().cloned()).collect();
    contiguous_bufs.sort();
    contiguous_bufs.dedup();
    Some(VectorizePlan {
        width,
        contiguous_bufs,
        reads,
        writes,
        stmt_major: nested || !reads_3d.is_empty(),
        reads_3d,
        statically_aligned: scan.static_aligned,
        aligned_start: scan.aligned_start,
        uniform_stmts: if scan.aligned_start { uniform_stmts(body, axis_var, width, &written) } else { Vec::new() },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pyvir::{Param, Span};

    fn sp() -> Span {
        Span::new(1, 1)
    }

    #[test]
    fn axis_info_mines_requires_contracts_and_selects_128bit_vector_widths() {
        let func = Function {
            name: "rmsnorm_bf16_vec".into(),
            params: vec![
                Param { name: "x".into(), ty: Ty::Slice2D(ElemTy::BF16), is_secret: false, span: sp() },
                Param { name: "w".into(), ty: Ty::Slice(ElemTy::BF16), is_secret: false, span: sp() },
                Param { name: "out".into(), ty: Ty::MutSlice2D(ElemTy::BF16), is_secret: false, span: sp() },
            ],
            ret_ty: Ty::I64,
            ret_tuple: vec![],
            struct_params: vec![],
            ret_struct: None,
            requires: vec![(
                Expr::BinOp {
                    op: BinOp::Eq,
                    lhs: Box::new(Expr::BinOp {
                        op: BinOp::Mod,
                        lhs: Box::new(Expr::Cols("x".into(), sp())),
                        rhs: Box::new(Expr::Int(8, sp())),
                        span: sp(),
                    }),
                    rhs: Box::new(Expr::Int(0, sp())),
                    span: sp(),
                },
                sp(),
            )],
            ensures: vec![],
            body: vec![],
            span: sp(),
        };

        let env = AxisEnv::from_function(&func, "c", &["r"]);
        // `r * cols(x) + c` must be contiguous with divisibility 8!
        let flat = Expr::BinOp {
            op: BinOp::Add,
            lhs: Box::new(Expr::BinOp {
                op: BinOp::Mul,
                lhs: Box::new(Expr::Var("r".into(), sp())),
                rhs: Box::new(Expr::Cols("x".into(), sp())),
                span: sp(),
            }),
            rhs: Box::new(Expr::Var("c".into(), sp())),
            span: sp(),
        };
        let info = env.eval(&flat);
        assert_eq!(info.contiguity, MAX_AXIS_POW2);
        assert_eq!(info.divisibility, 8);
        assert_eq!(max_vector_width(ElemTy::BF16, info, false), 8);
        assert_eq!(max_vector_width(ElemTy::F32, info, false), 4);
        assert_eq!(max_vector_width(ElemTy::F64, info, false), 2);
    }

    #[test]
    fn axis_info_rejects_strided_or_indirect_access_from_vectorization() {
        let func = Function {
            name: "gather_indirect".into(),
            params: vec![
                Param { name: "x".into(), ty: Ty::Slice(ElemTy::F32), is_secret: false, span: sp() },
                Param { name: "idx".into(), ty: Ty::Slice(ElemTy::I64), is_secret: false, span: sp() },
                Param { name: "out".into(), ty: Ty::MutSlice(ElemTy::F32), is_secret: false, span: sp() },
            ],
            ret_ty: Ty::I64,
            ret_tuple: vec![],
            struct_params: vec![],
            ret_struct: None,
            requires: vec![],
            ensures: vec![],
            body: vec![],
            span: sp(),
        };
        let body = vec![Stmt::IndexAssign {
            buf: "out".into(),
            index: Expr::Var("i".into(), sp()),
            value: Expr::Index {
                buf: "x".into(),
                index: Box::new(Expr::Index {
                    buf: "idx".into(),
                    index: Box::new(Expr::Var("i".into(), sp())),
                    span: sp(),
                }),
                span: sp(),
            },
            span: sp(),
        }];
        assert!(analyze_loop_vectorization(&func, "i", None, &Expr::Int(0, sp()), &body, &HashMap::new()).is_none());
    }
}
