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

/// A contiguous memory access along the parallel axis discovered by `AxisInfo`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContigAccess {
    pub buf: String,
    pub elem: ElemTy,
    pub is_2d: bool,
}

/// Vectorization plan produced by `AxisInfo` analysis for a 1D `prange` or cooperative 2D inner loop.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VectorizePlan {
    /// Vector factor `vw` (`2`, `4`, or `8` elements per thread per iteration).
    pub width: u32,
    /// Buffers accessed with stride-1 contiguous indexing along `axis_var` (candidates for `v4`/`v2` load/store).
    pub contiguous_bufs: Vec<String>,
    /// Contiguous read buffers `(buf, elem, is_2d)` loaded once per vector step.
    pub reads: Vec<ContigAccess>,
    /// Contiguous write buffers `(buf, elem, is_2d)` stored once per vector step.
    pub writes: Vec<ContigAccess>,
    /// True if every contiguous buffer's static stride/length is already proven aligned to `width`.
    pub statically_aligned: bool,
}

/// Analyzes a straight-line 1D `prange(0, n)` body (or inner cooperative `for c in range(0, cols)` body)
/// using `AxisInfo` to determine if all memory accesses along `axis_var` are stride-1 contiguous
/// and eligible for 128-bit hardware vectorization (`ld.global.v4.f32`, `ld.global.v4.u32` for 8x bf16/f16).
pub fn analyze_loop_vectorization(
    func: &Function,
    axis_var: &str,
    row_var: Option<&str>,
    body: &[Stmt],
    vt: &HashMap<String, Ty>,
) -> Option<VectorizePlan> {
    // Only vectorize bodies with no nested loops, no LocalArray, no control-flow break/continue,
    // and simple straight-line or `if x > m: m = x` statements.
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

    let mut bufs_elem: HashMap<String, ElemTy> = HashMap::new();
    for p in &func.params {
        if let Some(e) = p.ty.elem_ty() {
            bufs_elem.insert(p.name.clone(), e);
        }
    }

    let mut vw_cap: u32 = 8;
    let mut static_aligned = true;
    let mut contig_bufs: HashSet<String> = HashSet::new();
    let mut uniform_bufs: HashSet<String> = HashSet::new();
    let mut read_map: HashMap<String, (ElemTy, bool)> = HashMap::new();
    let mut write_map: HashMap<String, (ElemTy, bool)> = HashMap::new();
    let mut write_counts: HashMap<String, usize> = HashMap::new();
    let mut any_axis_mem = false;

    #[allow(clippy::too_many_arguments)]
    fn visit_expr(
        expr: &Expr,
        axis_var: &str,
        row_var: Option<&str>,
        env: &AxisEnv,
        bufs_elem: &HashMap<String, ElemTy>,
        vw_cap: &mut u32,
        static_aligned: &mut bool,
        contig_bufs: &mut HashSet<String>,
        uniform_bufs: &mut HashSet<String>,
        read_map: &mut HashMap<String, (ElemTy, bool)>,
        write_map: &HashMap<String, (ElemTy, bool)>,
        any_axis_mem: &mut bool,
    ) -> bool {
        match expr {
            Expr::Index { buf, index, .. } => {
                let Some(&elem) = bufs_elem.get(buf) else {
                    return false;
                };
                let idx_info = env.eval(index);
                if idx_info.constancy >= 8 {
                    // Uniform broadcast load (e.g. `scale[row]`): safe at any vector width
                    // as long as the same buffer is not also contiguously accessed.
                    if contig_bufs.contains(buf) || write_map.contains_key(buf) {
                        return false;
                    }
                    uniform_bufs.insert(buf.clone());
                    return true;
                }
                if !matches!(elem, ElemTy::F32 | ElemTy::BF16 | ElemTy::F16 | ElemTy::I32 | ElemTy::U32) {
                    return false;
                }
                // Disallow reading a buffer AFTER it was written in the same body, or mixed uniform+contig
                if write_map.contains_key(buf) || uniform_bufs.contains(buf) {
                    return false;
                }
                // Must be direct `Var(axis_var)` for exact 128-bit vector load rewrite
                if !matches!(index.as_ref(), Expr::Var(v, _) if v == axis_var) {
                    return false;
                }
                if let Some(&(_, prev_2d)) = read_map.get(buf) {
                    if prev_2d {
                        return false;
                    }
                }
                let w = max_vector_width(elem, idx_info, true);
                if w < 2 {
                    return false;
                }
                let w_static = max_vector_width(elem, idx_info, false);
                if w_static < w {
                    *static_aligned = false;
                }
                *vw_cap = (*vw_cap).min(w);
                contig_bufs.insert(buf.clone());
                read_map.insert(buf.clone(), (elem, false));
                *any_axis_mem = true;
                true
            }
            Expr::Index2D { buf, row, col, .. } => {
                let Some(&elem) = bufs_elem.get(buf) else {
                    return false;
                };
                if !matches!(elem, ElemTy::F32 | ElemTy::BF16 | ElemTy::F16 | ElemTy::I32 | ElemTy::U32) {
                    return false;
                }
                if write_map.contains_key(buf) || uniform_bufs.contains(buf) {
                    return false;
                }
                let row_ok = match row_var {
                    Some(rv) => matches!(row.as_ref(), Expr::Var(v, _) if v == rv),
                    None => false,
                };
                let col_ok = matches!(col.as_ref(), Expr::Var(v, _) if v == axis_var);
                if !(row_ok && col_ok) {
                    return false;
                }
                if let Some(&(_, prev_2d)) = read_map.get(buf) {
                    if !prev_2d {
                        return false;
                    }
                }
                let col_info = env.eval(col);
                let w = max_vector_width(elem, col_info, true);
                if w < 2 {
                    return false;
                }
                let cols_div = *env.buf_cols_div.get(buf).unwrap_or(&1);
                if cols_div < w {
                    *static_aligned = false;
                }
                *vw_cap = (*vw_cap).min(w);
                contig_bufs.insert(buf.clone());
                read_map.insert(buf.clone(), (elem, true));
                *any_axis_mem = true;
                true
            }
            Expr::Index3D { .. } => false,
            Expr::UnaryOp { expr, .. } => visit_expr(
                expr, axis_var, row_var, env, bufs_elem, vw_cap, static_aligned,
                contig_bufs, uniform_bufs, read_map, write_map, any_axis_mem,
            ),
            Expr::BinOp { lhs, rhs, .. } => {
                visit_expr(
                    lhs, axis_var, row_var, env, bufs_elem, vw_cap, static_aligned,
                    contig_bufs, uniform_bufs, read_map, write_map, any_axis_mem,
                ) && visit_expr(
                    rhs, axis_var, row_var, env, bufs_elem, vw_cap, static_aligned,
                    contig_bufs, uniform_bufs, read_map, write_map, any_axis_mem,
                )
            }
            Expr::Call { args, .. } => args.iter().all(|a| {
                visit_expr(
                    a, axis_var, row_var, env, bufs_elem, vw_cap, static_aligned,
                    contig_bufs, uniform_bufs, read_map, write_map, any_axis_mem,
                )
            }),
            _ => true,
        }
    }

    for stmt in body {
        match stmt {
            Stmt::Requires(_, _) | Stmt::Ensures(_, _) => {}
            Stmt::Let { name, value, .. } => {
                if !visit_expr(
                    value, axis_var, row_var, &env, &bufs_elem, &mut vw_cap, &mut static_aligned,
                    &mut contig_bufs, &mut uniform_bufs, &mut read_map, &write_map, &mut any_axis_mem,
                ) {
                    return None;
                }
                if vt.get(name).is_some_and(|t| t.is_int()) {
                    let info = env.eval(value);
                    env.vars.insert(name.clone(), info);
                }
            }
            Stmt::AugAssign { value, .. } => {
                if !visit_expr(
                    value, axis_var, row_var, &env, &bufs_elem, &mut vw_cap, &mut static_aligned,
                    &mut contig_bufs, &mut uniform_bufs, &mut read_map, &write_map, &mut any_axis_mem,
                ) {
                    return None;
                }
            }
            Stmt::IndexAssign { buf, index, value, .. } => {
                // Evaluate RHS first so in-place `x[i] = x[i] * s` records read before write!
                if !visit_expr(
                    value, axis_var, row_var, &env, &bufs_elem, &mut vw_cap, &mut static_aligned,
                    &mut contig_bufs, &mut uniform_bufs, &mut read_map, &write_map, &mut any_axis_mem,
                ) {
                    return None;
                }
                let Some(&elem) = bufs_elem.get(buf) else {
                    return None;
                };
                if !matches!(elem, ElemTy::F32 | ElemTy::BF16 | ElemTy::F16 | ElemTy::I32 | ElemTy::U32) {
                    return None;
                }
                if uniform_bufs.contains(buf) {
                    return None;
                }
                if !matches!(index, Expr::Var(v, _) if v == axis_var) {
                    return None;
                }
                let cnt = write_counts.entry(buf.clone()).or_insert(0);
                *cnt += 1;
                if *cnt > 1 {
                    return None;
                }
                let idx_info = env.eval(index);
                let w = max_vector_width(elem, idx_info, true);
                if w < 2 {
                    return None;
                }
                if max_vector_width(elem, idx_info, false) < w {
                    static_aligned = false;
                }
                vw_cap = vw_cap.min(w);
                contig_bufs.insert(buf.clone());
                write_map.insert(buf.clone(), (elem, false));
                any_axis_mem = true;
            }
            Stmt::Index2DAssign { buf, row, col, value, .. } => {
                if !visit_expr(
                    value, axis_var, row_var, &env, &bufs_elem, &mut vw_cap, &mut static_aligned,
                    &mut contig_bufs, &mut uniform_bufs, &mut read_map, &write_map, &mut any_axis_mem,
                ) {
                    return None;
                }
                let Some(&elem) = bufs_elem.get(buf) else {
                    return None;
                };
                if !matches!(elem, ElemTy::F32 | ElemTy::BF16 | ElemTy::F16 | ElemTy::I32 | ElemTy::U32) {
                    return None;
                }
                if uniform_bufs.contains(buf) {
                    return None;
                }
                let row_ok = match row_var {
                    Some(rv) => matches!(row, Expr::Var(v, _) if v == rv),
                    None => false,
                };
                let col_ok = matches!(col, Expr::Var(v, _) if v == axis_var);
                if !(row_ok && col_ok) {
                    return None;
                }
                let cnt = write_counts.entry(buf.clone()).or_insert(0);
                *cnt += 1;
                if *cnt > 1 {
                    return None;
                }
                let w = max_vector_width(elem, env.eval(col), true);
                if w < 2 {
                    return None;
                }
                if *env.buf_cols_div.get(buf).unwrap_or(&1) < w {
                    static_aligned = false;
                }
                vw_cap = vw_cap.min(w);
                contig_bufs.insert(buf.clone());
                write_map.insert(buf.clone(), (elem, true));
                any_axis_mem = true;
            }
            Stmt::If { cond, then_body, else_body, .. } => {
                // Allow pure scalar `If` (e.g. `if xp > mp: mp = xp`) inside vectorized reduction loops,
                // verifying every RHS expression inside both branches as well!
                if !visit_expr(
                    cond, axis_var, row_var, &env, &bufs_elem, &mut vw_cap, &mut static_aligned,
                    &mut contig_bufs, &mut uniform_bufs, &mut read_map, &write_map, &mut any_axis_mem,
                ) {
                    return None;
                }
                for branch in [then_body, else_body] {
                    for s in branch {
                        match s {
                            Stmt::Let { value, .. } | Stmt::AugAssign { value, .. } => {
                                if !visit_expr(
                                    value, axis_var, row_var, &env, &bufs_elem, &mut vw_cap, &mut static_aligned,
                                    &mut contig_bufs, &mut uniform_bufs, &mut read_map, &write_map, &mut any_axis_mem,
                                ) {
                                    return None;
                                }
                            }
                            _ => return None,
                        }
                    }
                }
            }
            _ => return None,
        }
    }

    if !any_axis_mem || vw_cap < 2 {
        return None;
    }

    let mut bufs_sorted: Vec<String> = contig_bufs.into_iter().collect();
    bufs_sorted.sort();
    let mut reads: Vec<ContigAccess> = read_map
        .into_iter()
        .map(|(buf, (elem, is_2d))| ContigAccess { buf, elem, is_2d })
        .collect();
    reads.sort_by(|a, b| a.buf.cmp(&b.buf));
    let mut writes: Vec<ContigAccess> = write_map
        .into_iter()
        .map(|(buf, (elem, is_2d))| ContigAccess { buf, elem, is_2d })
        .collect();
    writes.sort_by(|a, b| a.buf.cmp(&b.buf));

    Some(VectorizePlan {
        width: vw_cap,
        contiguous_bufs: bufs_sorted,
        reads,
        writes,
        statically_aligned: static_aligned,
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
        assert!(analyze_loop_vectorization(&func, "i", None, &body, &HashMap::new()).is_none());
    }
}
