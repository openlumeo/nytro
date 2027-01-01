//! Independent Foundational `PyVIR` Semantic Witness Binder inside `nytro-checker` TCB.
//!
//! Closes BOTH classic proof-carrying-compiler soundness holes with zero compiler dependencies:
//! 1. **Omitted-obligation hole (`OBLIGATION_OMITTED`)**: every safety-critical site in canonical
//!    frozen `.pyvir` MUST have a matching rule at that exact point in `.pyrcert`.
//! 2. **Fabricated-witness / rule-swapping hole (`WITNESS_FABRICATED` / `WITNESS_MISMATCH`)**:
//!    instead of trusting `.pyrcert`'s claimed bounds, intervals, loop counts, tolerances, or
//!    GPU injectivity flags, this module independently parses `.pyvir` into a minimal private AST,
//!    runs its own self-contained Difference Bound Matrix (`MiniDbm`), `i128` interval & `f64`
//!    sign abstract interpreter, and checks in lockstep that EVERY popped `.pyrcert` witness
//!    is **mathematically entailed** by `.pyvir`'s semantic state at that exact program point.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
use std::io::Write as _;
use std::process::{Command, Stdio};

use crate::sha256::sha256_hex;
use crate::{CheckError, err};

const INF: i128 = 1i128 << 100;
const DEFAULT_MAX_LEN: i128 = 1_000_000_000;

/// Structured, pre-checked `.pyrcert` proof rule collected by `nytro-checker`.
#[derive(Clone, Debug)]
pub enum CertRule {
    NonVacuous {
        witness: HashMap<String, i128>,
        checks: HashSet<String>,
        line: usize,
    },
    BoundsRel {
        buf: String,
        idx_lo: i128,
        off: i128,
        upper_slack: i128,
        line: usize,
    },
    BoundsInt {
        buf: String,
        lo: i128,
        hi: i128,
        len_min: i128,
        line: usize,
    },
    Bounds2D {
        buf: String,
        row_lo: i128,
        row_slack: i128,
        col_lo: i128,
        col_slack: i128,
        stride_min: i128,
        line: usize,
    },
    Bounds3D {
        buf: String,
        d0_lo: i128,
        d0_slack: i128,
        d1_lo: i128,
        d1_slack: i128,
        d2_lo: i128,
        d2_slack: i128,
        line: usize,
    },
    LogDomainF64 {
        sign: String,
        line: usize,
    },
    DivBound {
        dst: String,
        num_lo: i128,
        den_lo: i128,
        num_cap: String,
        quot_cap: String,
        line: usize,
    },
    OverflowInt {
        op: String,
        a_lo: i128,
        a_hi: i128,
        b_lo: i128,
        b_hi: i128,
        t_lo: i128,
        t_hi: i128,
        line: usize,
    },
    OverflowLoop {
        init_lo: i128,
        init_hi: i128,
        step_lo: i128,
        step_hi: i128,
        max_iters: i128,
        t_lo: i128,
        t_hi: i128,
        line: usize,
    },
    DivNonzeroInt {
        lo: i128,
        hi: i128,
        line: usize,
    },
    DivNonzeroF64 {
        sign: String,
        line: usize,
    },
    PostInt {
        op: String,
        bound: i128,
        ret_lo: i128,
        ret_hi: i128,
        line: usize,
    },
    PostIntRel {
        op: String,
        line: usize,
    },
    PostF64 {
        prop: String,
        sign: String,
        line: usize,
    },
    FloatReassocHigham {
        max_n: u64,
        lanes: u64,
        tol: f64,
        line: usize,
    },
    GpuRaceFree {
        buf: String,
        line: usize,
    },
    ParRaceFree {
        buf: String,
        axis: String,
        var: String,
        line: usize,
    },
    WhileTerm {
        #[allow(dead_code)]
        measure: String,
        entry_lo: i128,
        delta_max: i128,
        line: usize,
    },
    BoundsSmt {
        buf: String,
        vc_sha256: String,
        line: usize,
    },
    FpFinite {
        #[allow(dead_code)]
        sources: usize,
        line: usize,
    },
    BatchInvariant {
        out: String,
        line: usize,
    },
    ConstantTime {
        secrets: usize,
        line: usize,
    },
    AegraphRewrite {
        #[allow(dead_code)]
        kind: String,
        #[allow(dead_code)]
        count: usize,
        #[allow(dead_code)]
        line: usize,
    },
}

impl CertRule {
    fn kind_name(&self) -> &'static str {
        match self {
            CertRule::NonVacuous { .. } => "NON_VACUOUS",
            CertRule::BoundsRel { .. } => "BOUNDS_REL",
            CertRule::BoundsInt { .. } => "BOUNDS_INT",
            CertRule::Bounds2D { .. } => "BOUNDS_2D",
            CertRule::Bounds3D { .. } => "BOUNDS_3D",
            CertRule::LogDomainF64 { .. } => "LOG_DOMAIN_F64",
            CertRule::DivBound { .. } => "DIV_BOUND",
            CertRule::OverflowInt { .. } => "OVERFLOW_INT",
            CertRule::OverflowLoop { .. } => "OVERFLOW_LOOP",
            CertRule::DivNonzeroInt { .. } => "DIV_NONZERO_INT",
            CertRule::DivNonzeroF64 { .. } => "DIV_NONZERO_F64",
            CertRule::PostInt { .. } => "POST_INT",
            CertRule::PostIntRel { .. } => "POST_INT_REL",
            CertRule::PostF64 { .. } => "POST_F64",
            CertRule::FloatReassocHigham { .. } => "FLOAT_REASSOC_HIGHAM",
            CertRule::GpuRaceFree { .. } => "GPU_RACE_FREE",
            CertRule::ParRaceFree { .. } => "PAR_RACE_FREE",
            CertRule::WhileTerm { .. } => "WHILE_TERM",
            CertRule::BoundsSmt { .. } => "BOUNDS_SMT",
            CertRule::FpFinite { .. } => "FP_FINITE",
            CertRule::BatchInvariant { .. } => "BATCH_INVARIANT",
            CertRule::ConstantTime { .. } => "CONSTANT_TIME",
            CertRule::AegraphRewrite { .. } => "AEGRAPH_REWRITE",
        }
    }

    fn line(&self) -> usize {
        match self {
            CertRule::NonVacuous { line, .. }
            | CertRule::BoundsRel { line, .. }
            | CertRule::BoundsInt { line, .. }
            | CertRule::Bounds2D { line, .. }
            | CertRule::Bounds3D { line, .. }
            | CertRule::LogDomainF64 { line, .. }
            | CertRule::DivBound { line, .. }
            | CertRule::OverflowInt { line, .. }
            | CertRule::OverflowLoop { line, .. }
            | CertRule::DivNonzeroInt { line, .. }
            | CertRule::DivNonzeroF64 { line, .. }
            | CertRule::PostInt { line, .. }
            | CertRule::PostIntRel { line, .. }
            | CertRule::PostF64 { line, .. }
            | CertRule::FloatReassocHigham { line, .. }
            | CertRule::GpuRaceFree { line, .. }
            | CertRule::ParRaceFree { line, .. }
            | CertRule::WhileTerm { line, .. }
            | CertRule::BoundsSmt { line, .. }
            | CertRule::FpFinite { line, .. }
            | CertRule::BatchInvariant { line, .. }
            | CertRule::ConstantTime { line, .. }
            | CertRule::AegraphRewrite { line, .. } => *line,
        }
    }
}

/// Ordered rule list parsed from a single `FUNC` block in `.pyrcert`.
#[derive(Clone, Debug, Default)]
pub struct CertFnRecord {
    pub rules: Vec<CertRule>,
}

/// Independently parses canonical `.pyvir`, runs foundational semantic reconstruction,
/// and validates every single `.pyrcert` witness in lockstep against `.pyvir`.
pub fn audit_completeness_and_witnesses(
    pyvir_text: &str,
    cert_funcs: &HashMap<String, CertFnRecord>,
) -> Result<(), CheckError> {
    let pyvir_fns = parse_pyvir_module(pyvir_text)?;
    if pyvir_fns.is_empty() {
        return Err(err(1, "PyVIR contains zero functions"));
    }

    let mut seen_pyvir = HashSet::new();
    for vfn in &pyvir_fns {
        seen_pyvir.insert(vfn.name.as_str());
        let Some(cert_rec) = cert_funcs.get(&vfn.name) else {
            return Err(err(
                vfn.start_line,
                format!(
                    "OBLIGATION_OMITTED: function `{}` exists in PyVIR but is missing from .pyrcert",
                    vfn.name
                ),
            ));
        };
        audit_function(vfn, cert_rec)?;
    }

    for cert_fn in cert_funcs.keys() {
        if !seen_pyvir.contains(cert_fn.as_str()) {
            return Err(err(
                1,
                format!(
                    "CERTIFICATE_MISMATCH: .pyrcert lists function `{cert_fn}` not present in PyVIR"
                ),
            ));
        }
    }

    Ok(())
}

// ============================================================================
// 1. Minimal Private PyVIR AST & Deterministic Parser (~240 LOC)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VElem {
    F64,
    F32,
    F16,
    BF16,
    I64,
    I32,
    I16,
    I8,
    U64,
    U32,
    U16,
    U8,
    Bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VTy {
    I64,
    I32,
    I16,
    I8,
    F64,
    F32,
    F16,
    BF16,
    U64,
    U32,
    U16,
    U8,
    Bool,
    Slice(VElem),
    MutSlice(VElem),
    Slice2D(VElem),
    MutSlice2D(VElem),
    Slice3D(VElem),
    MutSlice3D(VElem),
    Void,
}

impl VTy {
    fn is_int(self) -> bool {
        matches!(
            self,
            VTy::I64 | VTy::I32 | VTy::I16 | VTy::I8 | VTy::U64 | VTy::U32 | VTy::U16 | VTy::U8
        )
    }
    fn is_float(self) -> bool {
        matches!(self, VTy::F64 | VTy::F32 | VTy::F16 | VTy::BF16)
    }
    fn is_slice(self) -> bool {
        matches!(self, VTy::Slice(_) | VTy::MutSlice(_))
    }
    fn is_slice_2d(self) -> bool {
        matches!(self, VTy::Slice2D(_) | VTy::MutSlice2D(_))
    }
    fn is_slice_3d(self) -> bool {
        matches!(self, VTy::Slice3D(_) | VTy::MutSlice3D(_))
    }
    fn is_mut_slice(self) -> bool {
        matches!(self, VTy::MutSlice(_) | VTy::MutSlice2D(_) | VTy::MutSlice3D(_))
    }
    fn elem(self) -> Option<VElem> {
        match self {
            VTy::Slice(e)
            | VTy::MutSlice(e)
            | VTy::Slice2D(e)
            | VTy::MutSlice2D(e)
            | VTy::Slice3D(e)
            | VTy::MutSlice3D(e) => Some(e),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
enum VExpr {
    Int(i128),
    Float(f64),
    Bool(bool),
    Var(String),
    Len(String),
    Rows(String),
    Cols(String),
    Dim0(String),
    Dim1(String),
    Dim2(String),
    Index { buf: String, index: Box<VExpr> },
    Index2D { buf: String, row: Box<VExpr>, col: Box<VExpr> },
    Index3D { buf: String, i0: Box<VExpr>, i1: Box<VExpr>, i2: Box<VExpr> },
    UnaryNeg(Box<VExpr>),
    UnaryNot(Box<VExpr>),
    BinOp { op: String, lhs: Box<VExpr>, rhs: Box<VExpr> },
    Call { name: String, args: Vec<VExpr> },
}

fn is_f32_safe_vfloat(expr: &VExpr) -> bool {
    match expr {
        VExpr::Float(v) => v.is_finite() && (*v as f32).is_finite(),
        VExpr::UnaryNeg(inner) => {
            matches!(inner.as_ref(), VExpr::Float(v) if v.is_finite() && (*v as f32).is_finite())
        }
        _ => false,
    }
}

fn float_binop_vty(lt: VTy, rt: VTy, lhs: &VExpr, rhs: &VExpr) -> VTy {
    if (matches!(lt, VTy::F32 | VTy::F16 | VTy::BF16) && is_f32_safe_vfloat(rhs))
        || (matches!(rt, VTy::F32 | VTy::F16 | VTy::BF16) && is_f32_safe_vfloat(lhs))
    {
        VTy::F32
    } else if lt == VTy::F64 || rt == VTy::F64 {
        VTy::F64
    } else {
        VTy::F32
    }
}

#[derive(Clone, Debug)]
enum VStmt {
    Let { name: String, ty: Option<VTy>, value: VExpr, line: usize },
    LocalArray { name: String, elem: VElem, len: usize, #[allow(dead_code)] line: usize },
    AugAssign { name: String, op: String, value: VExpr, line: usize },
    IndexAssign { buf: String, index: VExpr, value: VExpr, line: usize },
    Index2DAssign { buf: String, row: VExpr, col: VExpr, value: VExpr, line: usize },
    Index3DAssign { buf: String, i0: VExpr, i1: VExpr, i2: VExpr, value: VExpr, line: usize },
    ForRange { var: String, start: VExpr, end: VExpr, step: Option<i64>, parallel: bool, body: Vec<VStmt>, line: usize },
    While { cond: VExpr, invariants: Vec<VExpr>, decreases: Option<VExpr>, body: Vec<VStmt>, line: usize },
    If { cond: VExpr, then_body: Vec<VStmt>, else_body: Vec<VStmt>, line: usize },
    Break,
    Continue,
    Return { value: Option<VExpr>, line: usize },
    ReturnTuple { values: Vec<VExpr>, line: usize },
}

#[derive(Clone, Debug)]
struct VFn {
    name: String,
    start_line: usize,
    params: Vec<(String, VTy)>,
    secret_params: Vec<String>,
    requires: Vec<(VExpr, usize)>,
    ensures: Vec<(VExpr, usize)>,
    body: Vec<VStmt>,
}

fn parse_pyvir_module(text: &str) -> Result<Vec<VFn>, CheckError> {
    let lines: Vec<(usize, &str)> = text
        .lines()
        .enumerate()
        .map(|(i, l)| (i + 1, l.trim()))
        .collect();
    let mut i = 0usize;
    let mut fns = Vec::new();

    while i < lines.len() {
        let (ln, line) = lines[i];
        if line.is_empty() || line.starts_with("pyvir ") {
            i += 1;
            continue;
        }
        if let Some(rest) = line.strip_prefix("fn ") {
            let (name, params, secret_params) = parse_fn_header(rest, ln)?;
            i += 1;
            let mut requires = Vec::new();
            let mut ensures = Vec::new();
            let (body, ended_else) =
                parse_block(&lines, &mut i, Some((&mut requires, &mut ensures)), ln)?;
            if ended_else {
                return Err(err(ln, "unexpected `} else {` closing PyVIR function"));
            }
            fns.push(VFn {
                name,
                start_line: ln,
                params,
                secret_params,
                requires,
                ensures,
                body,
            });
            continue;
        }
        return Err(err(ln, format!("unexpected top-level PyVIR line `{line}`")));
    }
    Ok(fns)
}

fn parse_fn_header(
    rest: &str,
    ln: usize,
) -> Result<(String, Vec<(String, VTy)>, Vec<String>), CheckError> {
    let lp = rest.find('(').ok_or_else(|| err(ln, "malformed PyVIR fn header"))?;
    let rp = rest.find(')').ok_or_else(|| err(ln, "malformed PyVIR fn header"))?;
    let name = rest[..lp].trim().to_string();
    let pstr = rest[lp + 1..rp].trim();
    let mut params = Vec::new();
    let mut secret_params = Vec::new();
    if !pstr.is_empty() {
        for part in pstr.split(',') {
            let (pn, pt) = part
                .split_once(':')
                .ok_or_else(|| err(ln, "malformed PyVIR parameter"))?;
            let pname = pn.trim().to_string();
            let pty_str = pt.trim();
            let inner_ty = if let Some(inner) =
                pty_str.strip_prefix("Secret[").and_then(|s| s.strip_suffix(']'))
            {
                secret_params.push(pname.clone());
                inner.trim()
            } else {
                pty_str
            };
            params.push((pname, parse_ty(inner_ty, ln)?));
        }
    }
    Ok((name, params, secret_params))
}

fn parse_elem_ty(s: &str, ln: usize) -> Result<VElem, CheckError> {
    match s {
        "f64" => Ok(VElem::F64),
        "f32" => Ok(VElem::F32),
        "f16" => Ok(VElem::F16),
        "bf16" => Ok(VElem::BF16),
        "i64" => Ok(VElem::I64),
        "i32" => Ok(VElem::I32),
        "i16" => Ok(VElem::I16),
        "i8" => Ok(VElem::I8),
        "u64" => Ok(VElem::U64),
        "u32" => Ok(VElem::U32),
        "u16" => Ok(VElem::U16),
        "u8" => Ok(VElem::U8),
        "bool" => Ok(VElem::Bool),
        other => Err(err(ln, format!("unsupported PyVIR element type `{other}`"))),
    }
}

fn parse_ty(s: &str, ln: usize) -> Result<VTy, CheckError> {
    match s {
        "i64" => Ok(VTy::I64),
        "i32" => Ok(VTy::I32),
        "i16" => Ok(VTy::I16),
        "i8" => Ok(VTy::I8),
        "f64" => Ok(VTy::F64),
        "f32" => Ok(VTy::F32),
        "f16" => Ok(VTy::F16),
        "bf16" => Ok(VTy::BF16),
        "u64" => Ok(VTy::U64),
        "u32" => Ok(VTy::U32),
        "u16" => Ok(VTy::U16),
        "u8" => Ok(VTy::U8),
        "bool" => Ok(VTy::Bool),
        "None" => Ok(VTy::Void),
        _ => {
            if let Some(inner) = s.strip_prefix("Slice[").and_then(|x| x.strip_suffix(']')) {
                Ok(VTy::Slice(parse_elem_ty(inner, ln)?))
            } else if let Some(inner) = s.strip_prefix("MutSlice[").and_then(|x| x.strip_suffix(']')) {
                Ok(VTy::MutSlice(parse_elem_ty(inner, ln)?))
            } else if let Some(inner) = s.strip_prefix("Slice2D[").and_then(|x| x.strip_suffix(']')) {
                Ok(VTy::Slice2D(parse_elem_ty(inner, ln)?))
            } else if let Some(inner) = s.strip_prefix("MutSlice2D[").and_then(|x| x.strip_suffix(']')) {
                Ok(VTy::MutSlice2D(parse_elem_ty(inner, ln)?))
            } else if let Some(inner) = s.strip_prefix("Slice3D[").and_then(|x| x.strip_suffix(']')) {
                Ok(VTy::Slice3D(parse_elem_ty(inner, ln)?))
            } else if let Some(inner) = s.strip_prefix("MutSlice3D[").and_then(|x| x.strip_suffix(']')) {
                Ok(VTy::MutSlice3D(parse_elem_ty(inner, ln)?))
            } else {
                Err(err(ln, format!("unsupported PyVIR type `{s}`")))
            }
        }
    }
}

fn parse_block(
    lines: &[(usize, &str)],
    i: &mut usize,
    mut specs: Option<(&mut Vec<(VExpr, usize)>, &mut Vec<(VExpr, usize)>)>,
    open_ln: usize,
) -> Result<(Vec<VStmt>, bool), CheckError> {
    let mut stmts = Vec::new();
    while *i < lines.len() {
        let (ln, line) = lines[*i];
        if line.is_empty() {
            *i += 1;
            continue;
        }
        if line == "}" {
            *i += 1;
            return Ok((stmts, false));
        }
        if line == "} else {" {
            // Caller (`if`) handles `} else {`
            return Ok((stmts, true));
        }
        if let Some(req) = line.strip_prefix("requires ") {
            let expr = parse_expr(req.trim_end_matches(';').trim(), ln)?;
            if let Some((reqs, _)) = specs.as_mut() {
                reqs.push((expr, ln));
            }
            *i += 1;
            continue;
        }
        if let Some(ens) = line.strip_prefix("ensures ") {
            let expr = parse_expr(ens.trim_end_matches(';').trim(), ln)?;
            if let Some((_, enss)) = specs.as_mut() {
                enss.push((expr, ln));
            }
            *i += 1;
            continue;
        }
        if let Some(rest) = line.strip_prefix("local_array ") {
            let trimmed = rest.trim_end_matches(';').trim();
            let (name_s, ty_s) = trimmed
                .split_once(':')
                .ok_or_else(|| err(ln, "malformed PyVIR `local_array` declaration"))?;
            let ty_s = ty_s.trim();
            let (elem_s, len_br) = ty_s
                .split_once('[')
                .ok_or_else(|| err(ln, "malformed PyVIR `local_array` type"))?;
            let len_s = len_br
                .strip_suffix(']')
                .ok_or_else(|| err(ln, "malformed PyVIR `local_array` length"))?;
            let elem = parse_elem_ty(elem_s.trim(), ln)?;
            let len: usize = len_s
                .trim()
                .parse()
                .map_err(|_| err(ln, "invalid `local_array` length"))?;
            if !(1..=65536).contains(&len) {
                return Err(err(ln, "local_array length out of 1..=65536"));
            }
            stmts.push(VStmt::LocalArray {
                name: name_s.trim().to_string(),
                elem,
                len,
                line: ln,
            });
            *i += 1;
            continue;
        }
        if line == "break;" {
            stmts.push(VStmt::Break);
            *i += 1;
            continue;
        }
        if line == "continue;" {
            stmts.push(VStmt::Continue);
            *i += 1;
            continue;
        }
        if line == "return;" {
            stmts.push(VStmt::Return { value: None, line: ln });
            *i += 1;
            continue;
        }
        if let Some(ret) = line.strip_prefix("return ") {
            let r_s = ret.trim_end_matches(';').trim();
            if r_s.starts_with('(') && r_s.ends_with(')') && parens_match_outer(r_s) {
                let inner = &r_s[1..r_s.len() - 1];
                let parts = split_top_commas(inner);
                if parts.len() >= 2 {
                    let mut values = Vec::with_capacity(parts.len());
                    for p in parts {
                        values.push(parse_expr(p, ln)?);
                    }
                    stmts.push(VStmt::ReturnTuple { values, line: ln });
                    *i += 1;
                    continue;
                }
            }
            let expr = parse_expr(r_s, ln)?;
            stmts.push(VStmt::Return { value: Some(expr), line: ln });
            *i += 1;
            continue;
        }
        if let Some(rest) = line.strip_prefix("for ") {
            // `for <var> in range(<start>, <end>[, <step>]) {` or `prange(...)`
            let (var, after_var, parallel) = if let Some((v, a)) = rest.split_once(" in prange(") {
                (v, a, true)
            } else if let Some((v, a)) = rest.split_once(" in range(") {
                (v, a, false)
            } else {
                return Err(err(ln, "malformed PyVIR `for` header"));
            };
            let inside = after_var
                .trim_end_matches('{')
                .trim()
                .strip_suffix(')')
                .ok_or_else(|| err(ln, "malformed PyVIR `for range/prange(...)`"))?;
            let parts = split_top_commas(inside);
            if parts.len() != 2 && parts.len() != 3 {
                return Err(err(ln, "PyVIR `range/prange(...)` must have 2 or 3 arguments"));
            }
            let start = parse_expr(parts[0], ln)?;
            let end = parse_expr(parts[1], ln)?;
            let step = if parts.len() == 3 {
                let s = parts[2]
                    .parse::<i64>()
                    .map_err(|_| err(ln, "PyVIR `range` step must be positive integer"))?;
                if s < 1 {
                    return Err(err(ln, "PyVIR `range` step must be >= 1"));
                }
                Some(s)
            } else {
                None
            };
            *i += 1;
            let (body, ended_else) = parse_block(lines, i, None, ln)?;
            if ended_else {
                return Err(err(ln, "unexpected `} else {` closing PyVIR `for` block"));
            }
            stmts.push(VStmt::ForRange {
                var: var.trim().to_string(),
                start,
                end,
                step,
                parallel,
                body,
                line: ln,
            });
            continue;
        }
        if let Some(rest) = line.strip_prefix("while ") {
            let cond_s = rest.trim_end_matches('{').trim();
            let cond = parse_expr(cond_s, ln)?;
            *i += 1;
            let mut invariants = Vec::new();
            let mut decreases = None;
            while *i < lines.len() {
                let (cln, cline) = lines[*i];
                if cline.is_empty() {
                    *i += 1;
                    continue;
                }
                if let Some(inv_s) = cline.strip_prefix("invariant ") {
                    invariants.push(parse_expr(inv_s.trim_end_matches(';').trim(), cln)?);
                    *i += 1;
                    continue;
                }
                if let Some(dec_s) = cline.strip_prefix("decreases ") {
                    decreases = Some(parse_expr(dec_s.trim_end_matches(';').trim(), cln)?);
                    *i += 1;
                    continue;
                }
                break;
            }
            let (body, ended_else) = parse_block(lines, i, None, ln)?;
            if ended_else {
                return Err(err(ln, "unexpected `} else {` closing PyVIR `while` block"));
            }
            stmts.push(VStmt::While { cond, invariants, decreases, body, line: ln });
            continue;
        }
        if let Some(rest) = line.strip_prefix("if ") {
            let cond_s = rest.trim_end_matches('{').trim();
            let cond = parse_expr(cond_s, ln)?;
            *i += 1;
            let (then_body, ended_else) = parse_block(lines, i, None, ln)?;
            let else_body = if ended_else && *i < lines.len() && lines[*i].1 == "} else {" {
                *i += 1;
                let (eb, eb_else) = parse_block(lines, i, None, ln)?;
                if eb_else {
                    return Err(err(ln, "unexpected `} else {` closing PyVIR `else` block"));
                }
                eb
            } else {
                Vec::new()
            };
            stmts.push(VStmt::If { cond, then_body, else_body, line: ln });
            continue;
        }
        if let Some(rest) = line.strip_prefix("let ") {
            let (lhs, rhs) = rest
                .split_once(" = ")
                .ok_or_else(|| err(ln, "malformed PyVIR `let` statement"))?;
            let (vname, ty_s) = lhs
                .split_once(": ")
                .ok_or_else(|| err(ln, "malformed PyVIR `let` type"))?;
            let ty = parse_ty(ty_s.trim(), ln)?;
            let value = parse_expr(rhs.trim_end_matches(';').trim(), ln)?;
            stmts.push(VStmt::Let {
                name: vname.trim().to_string(),
                ty: Some(ty),
                value,
                line: ln,
            });
            *i += 1;
            continue;
        }
        if let Some((lhs, op, rhs)) = split_aug_assign(line) {
            let value = parse_expr(rhs.trim_end_matches(';').trim(), ln)?;
            stmts.push(VStmt::AugAssign {
                name: lhs.trim().to_string(),
                op: op.to_string(),
                value,
                line: ln,
            });
            *i += 1;
            continue;
        }
        if let Some((lhs, rhs)) = line.split_once(" = ") {
            let lhs_t = lhs.trim();
            let rhs_e = parse_expr(rhs.trim_end_matches(';').trim(), ln)?;
            if let Some(br) = find_top_char(lhs_t, '[') {
                if lhs_t.ends_with(']') {
                    let buf = lhs_t[..br].trim().to_string();
                    let inside = &lhs_t[br + 1..lhs_t.len() - 1];
                    let parts = split_top_commas(inside);
                    if parts.len() == 3 {
                        let e0 = parse_expr(parts[0], ln)?;
                        let e1 = parse_expr(parts[1], ln)?;
                        let e2 = parse_expr(parts[2], ln)?;
                        stmts.push(VStmt::Index3DAssign { buf, i0: e0, i1: e1, i2: e2, value: rhs_e, line: ln });
                    } else if parts.len() == 2 {
                        let r_e = parse_expr(parts[0], ln)?;
                        let c_e = parse_expr(parts[1], ln)?;
                        stmts.push(VStmt::Index2DAssign { buf, row: r_e, col: c_e, value: rhs_e, line: ln });
                    } else {
                        let idx_e = parse_expr(inside, ln)?;
                        stmts.push(VStmt::IndexAssign { buf, index: idx_e, value: rhs_e, line: ln });
                    }
                    *i += 1;
                    continue;
                }
            }
            stmts.push(VStmt::Let {
                name: lhs_t.to_string(),
                ty: None,
                value: rhs_e,
                line: ln,
            });
            *i += 1;
            continue;
        }
        return Err(err(ln, format!("unrecognized PyVIR statement `{line}`")));
    }
    Err(err(open_ln, "unterminated PyVIR `{` block"))
}

fn parse_expr(raw: &str, ln: usize) -> Result<VExpr, CheckError> {
    let s = raw.trim();
    if s.is_empty() {
        return Err(err(ln, "empty PyVIR expression"));
    }
    if s.starts_with('(') && s.ends_with(')') && parens_match_outer(s) {
        let inner = &s[1..s.len() - 1];
        if let Some(u) = inner.strip_prefix('-') {
            return Ok(VExpr::UnaryNeg(Box::new(parse_expr(u, ln)?)));
        }
        if let Some(u) = inner.strip_prefix("not ") {
            return Ok(VExpr::UnaryNot(Box::new(parse_expr(u, ln)?)));
        }
        if let Some((lhs, op, rhs)) = split_top_binop(inner) {
            return Ok(VExpr::BinOp {
                op: op.to_string(),
                lhs: Box::new(parse_expr(lhs, ln)?),
                rhs: Box::new(parse_expr(rhs, ln)?),
            });
        }
        return parse_expr(inner, ln);
    }
    if let Some(br) = find_top_char(s, '[') {
        if s.ends_with(']') {
            let buf = s[..br].trim().to_string();
            let inside = &s[br + 1..s.len() - 1];
            let parts = split_top_commas(inside);
            if parts.len() == 3 {
                let i0 = parse_expr(parts[0], ln)?;
                let i1 = parse_expr(parts[1], ln)?;
                let i2 = parse_expr(parts[2], ln)?;
                return Ok(VExpr::Index3D { buf, i0: Box::new(i0), i1: Box::new(i1), i2: Box::new(i2) });
            }
            if parts.len() == 2 {
                let row = parse_expr(parts[0], ln)?;
                let col = parse_expr(parts[1], ln)?;
                return Ok(VExpr::Index2D { buf, row: Box::new(row), col: Box::new(col) });
            }
            let idx = parse_expr(inside, ln)?;
            return Ok(VExpr::Index { buf, index: Box::new(idx) });
        }
    }
    if let Some(lp) = find_top_char(s, '(') {
        if s.ends_with(')') {
            let fname = s[..lp].trim();
            let args_s = &s[lp + 1..s.len() - 1];
            let mut args = Vec::new();
            for a in split_top_commas(args_s) {
                if !a.is_empty() {
                    args.push(parse_expr(a, ln)?);
                }
            }
            if fname == "len" && args.len() == 1 {
                if let VExpr::Var(buf) = &args[0] {
                    return Ok(VExpr::Len(buf.clone()));
                }
            }
            if fname == "rows" && args.len() == 1 {
                if let VExpr::Var(buf) = &args[0] {
                    return Ok(VExpr::Rows(buf.clone()));
                }
            }
            if fname == "cols" && args.len() == 1 {
                if let VExpr::Var(buf) = &args[0] {
                    return Ok(VExpr::Cols(buf.clone()));
                }
            }
            if fname == "dim0" && args.len() == 1 {
                if let VExpr::Var(buf) = &args[0] {
                    return Ok(VExpr::Dim0(buf.clone()));
                }
            }
            if fname == "dim1" && args.len() == 1 {
                if let VExpr::Var(buf) = &args[0] {
                    return Ok(VExpr::Dim1(buf.clone()));
                }
            }
            if fname == "dim2" && args.len() == 1 {
                if let VExpr::Var(buf) = &args[0] {
                    return Ok(VExpr::Dim2(buf.clone()));
                }
            }
            return Ok(VExpr::Call { name: fname.to_string(), args });
        }
    }
    if s == "true" {
        return Ok(VExpr::Bool(true));
    }
    if s == "false" {
        return Ok(VExpr::Bool(false));
    }
    if let Ok(iv) = s.parse::<i128>() {
        return Ok(VExpr::Int(iv));
    }
    if (s.contains('.') || s.contains('e') || s.contains('E')) && s.parse::<f64>().is_ok() {
        return Ok(VExpr::Float(s.parse::<f64>().unwrap()));
    }
    Ok(VExpr::Var(s.to_string()))
}

// ============================================================================
// 2. Self-Contained Difference Bound Matrix & Semantic Environment (~170 LOC)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FSign {
    Any,
    NonNeg,
    StrictPos,
    StrictNeg,
}

impl FSign {
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (FSign::StrictPos, FSign::StrictPos) => FSign::StrictPos,
            (FSign::StrictNeg, FSign::StrictNeg) => FSign::StrictNeg,
            (FSign::NonNeg | FSign::StrictPos, FSign::NonNeg | FSign::StrictPos) => FSign::NonNeg,
            _ => FSign::Any,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum MulFactor {
    Var(String),
    Const(i128),
}

#[derive(Clone, Debug)]
struct MiniDbm {
    nodes: Vec<String>,
    idx: HashMap<String, usize>,
    dist: Vec<Vec<i128>>,
    sum_le: Vec<(String, String, String)>,
    /// Recorded multiplicative upper bounds `(lhs, rhs, fac, is_eq)` meaning `lhs <= rhs * fac` (or `==`).
    mul_le: Vec<(String, String, MulFactor, bool)>,
    /// Recorded multiplicative lower bounds `(lhs, rhs, fac)` meaning `lhs >= rhs * fac`.
    mul_ge: Vec<(String, String, MulFactor)>,
}

impl MiniDbm {
    fn new() -> Self {
        let mut d = Self {
            nodes: Vec::new(),
            idx: HashMap::new(),
            dist: Vec::new(),
            sum_le: Vec::new(),
            mul_le: Vec::new(),
            mul_ge: Vec::new(),
        };
        d.node("0");
        d
    }

    fn node(&mut self, name: &str) -> usize {
        if let Some(&i) = self.idx.get(name) {
            return i;
        }
        let i = self.nodes.len();
        self.nodes.push(name.to_string());
        self.idx.insert(name.to_string(), i);
        for row in &mut self.dist {
            row.push(INF);
        }
        let mut nr = vec![INF; i + 1];
        nr[i] = 0;
        self.dist.push(nr);
        i
    }

    /// Constraint `u - v <= w` (edge `v -> u` weight `w`).
    fn add_diff(&mut self, u: &str, v: &str, w: i128) {
        let ui = self.node(u);
        let vi = self.node(v);
        if w < self.dist[vi][ui] {
            self.dist[vi][ui] = w;
        }
    }

    fn add_upper(&mut self, u: &str, hi: i128) {
        self.add_diff(u, "0", hi);
    }

    fn add_lower(&mut self, u: &str, lo: i128) {
        self.add_diff("0", u, -lo);
    }

    fn forget_and_set(&mut self, u: &str, lo: i128, hi: i128) {
        let ui = self.node(u);
        let n = self.nodes.len();
        for k in 0..n {
            if k != ui {
                self.dist[ui][k] = INF;
                self.dist[k][ui] = INF;
            }
        }
        self.dist[ui][ui] = 0;
        self.sum_le.retain(|(a, b, c)| a != u && b != u && c != u);
        self.mul_le.retain(|(a, b, f, _)| {
            a != u && b != u && !matches!(f, MulFactor::Var(fv) if fv == u)
        });
        self.mul_ge.retain(|(a, b, f)| {
            a != u && b != u && !matches!(f, MulFactor::Var(fv) if fv == u)
        });
        self.add_lower(u, lo);
        self.add_upper(u, hi);
    }

    fn shift_var_relational(
        &mut self,
        u: &str,
        step_lo: i128,
        step_hi: i128,
        step_var: Option<&str>,
        new_lo: i128,
        new_hi: i128,
    ) {
        let mut old_v_minus_u = Vec::new();
        let mut old_u_minus_v = Vec::new();
        for v in &self.nodes {
            if v == u || v == "0" {
                continue;
            }
            if let Some(d) = self.max_diff(v, u) {
                old_v_minus_u.push((v.clone(), d));
            }
            if let Some(d) = self.max_diff(u, v) {
                old_u_minus_v.push((v.clone(), d));
            }
        }
        let mut new_caps = Vec::new();
        if let Some(sv) = step_var {
            for (a, b, cap) in &self.sum_le {
                if (a == u && b == sv) || (b == u && a == sv) {
                    new_caps.push(cap.clone());
                }
            }
        }
        self.forget_and_set(u, new_lo, new_hi);
        for (v, d) in old_v_minus_u {
            if step_lo > i64::MIN as i128 / 2 && step_lo < i64::MAX as i128 / 2 {
                self.add_diff(&v, u, d.saturating_sub(step_lo));
            }
        }
        for (v, d) in old_u_minus_v {
            if step_hi > i64::MIN as i128 / 2 && step_hi < i64::MAX as i128 / 2 {
                self.add_diff(u, &v, d.saturating_add(step_hi));
            }
        }
        for cap in new_caps {
            self.add_diff(u, &cap, 0);
        }
    }

    fn close(&mut self) -> bool {
        let n = self.nodes.len();
        for k in 0..n {
            for i in 0..n {
                let dik = self.dist[i][k];
                if dik >= INF / 2 {
                    continue;
                }
                for j in 0..n {
                    let dkj = self.dist[k][j];
                    if dkj >= INF / 2 {
                        continue;
                    }
                    let c = dik.saturating_add(dkj);
                    if c < self.dist[i][j] {
                        self.dist[i][j] = c;
                    }
                }
            }
            if self.dist[k][k] < 0 {
                return false;
            }
        }
        true
    }

    fn interval(&self, u: &str) -> (i128, i128) {
        let Some(&ui) = self.idx.get(u) else {
            return (i64::MIN as i128, i64::MAX as i128);
        };
        let lo = if self.dist[ui][0] >= INF / 2 { i64::MIN as i128 } else { -self.dist[ui][0] };
        let hi = if self.dist[0][ui] >= INF / 2 { i64::MAX as i128 } else { self.dist[0][ui] };
        (lo, hi)
    }

    fn max_diff(&self, u: &str, v: &str) -> Option<i128> {
        let &ui = self.idx.get(u)?;
        let &vi = self.idx.get(v)?;
        let d = self.dist[vi][ui];
        if d >= INF / 2 { None } else { Some(d) }
    }
}

#[derive(Clone, Debug)]
struct AuditEnv {
    types: HashMap<String, VTy>,
    dbm: MiniDbm,
    elem_bounds: HashMap<String, (i128, i128)>,
    f64_signs: HashMap<String, FSign>,
    fp_reassoc_tol: Option<f64>,
    shapes_2d: HashMap<String, (String, String)>,
    gpu_grid_var: Option<String>,
    expr_defs: HashMap<String, VExpr>,
    finite_vars: HashSet<String>,
    float_upper: HashMap<String, f64>,
    float_le_pairs: HashSet<(String, String)>,
}

impl AuditEnv {
    fn new() -> Self {
        Self {
            types: HashMap::new(),
            dbm: MiniDbm::new(),
            elem_bounds: HashMap::new(),
            f64_signs: HashMap::new(),
            fp_reassoc_tol: None,
            shapes_2d: HashMap::new(),
            gpu_grid_var: None,
            expr_defs: HashMap::new(),
            finite_vars: HashSet::new(),
            float_upper: HashMap::new(),
            float_le_pairs: HashSet::new(),
        }
    }

    fn invalidate_float_rel(&mut self, var: &str) {
        self.float_le_pairs.retain(|(a, b)| a != var && b != var);
    }

    fn invalidate_expr_def(&mut self, var: &str) {
        self.expr_defs.remove(var);
        self.expr_defs.retain(|_, rhs| !vexpr_mentions_var(rhs, var));
    }

    fn join_from(&mut self, a: &AuditEnv, b: &AuditEnv, mutated: &[String]) {
        let existing_nodes = self.dbm.nodes.clone();
        for name in mutated {
            self.invalidate_expr_def(name);
            if !(a.finite_vars.contains(name) && b.finite_vars.contains(name)) {
                self.finite_vars.remove(name);
            }
            let Some(&ty) = self.types.get(name) else { continue };
            if ty.is_int() {
                let (alo, ahi) = a.dbm.interval(name);
                let (blo, bhi) = b.dbm.interval(name);
                let mut rel_uv = Vec::new();
                let mut rel_vu = Vec::new();
                for other in &existing_nodes {
                    if other == name || other == "0" {
                        continue;
                    }
                    if let (Some(da), Some(db)) =
                        (a.dbm.max_diff(name, other), b.dbm.max_diff(name, other))
                    {
                        rel_uv.push((other.clone(), da.max(db)));
                    }
                    if let (Some(da), Some(db)) =
                        (a.dbm.max_diff(other, name), b.dbm.max_diff(other, name))
                    {
                        rel_vu.push((other.clone(), da.max(db)));
                    }
                }
                self.dbm.forget_and_set(name, alo.min(blo), ahi.max(bhi));
                for (other, d) in rel_uv {
                    self.dbm.add_diff(name, &other, d);
                }
                for (other, d) in rel_vu {
                    self.dbm.add_diff(&other, name, d);
                }
            } else if ty.is_float() {
                self.invalidate_float_rel(name);
                let sa = a.f64_signs.get(name).copied().unwrap_or(FSign::Any);
                let sb = b.f64_signs.get(name).copied().unwrap_or(FSign::Any);
                self.f64_signs.insert(name.clone(), sa.join(sb));
                match (a.float_upper.get(name).copied(), b.float_upper.get(name).copied()) {
                    (Some(ua), Some(ub)) => {
                        self.float_upper.insert(name.clone(), ua.max(ub));
                    }
                    _ => {
                        self.float_upper.remove(name);
                    }
                }
            }
        }
        self.float_le_pairs.retain(|p| a.float_le_pairs.contains(p) && b.float_le_pairs.contains(p));
        self.dbm.close();
    }
}

#[derive(Clone, Debug)]
enum Lin {
    Const(i128),
    VarPlus(String, i128),
    VarPlusVar(String, String, i128),
}

// ============================================================================
// 3. Lockstep Semantic Witness Replayer
// ============================================================================

struct RuleCursor<'a> {
    fn_name: &'a str,
    rules: &'a [CertRule],
    pos: usize,
}

impl<'a> RuleCursor<'a> {
    fn pop(&mut self, expected_desc: &str, pyvir_line: usize) -> Result<&'a CertRule, CheckError> {
        if self.pos >= self.rules.len() {
            return Err(err(
                pyvir_line,
                format!(
                    "OBLIGATION_OMITTED: function `{}` missing `{expected_desc}` at PyVIR line {pyvir_line}",
                    self.fn_name
                ),
            ));
        }
        let r = &self.rules[self.pos];
        self.pos += 1;
        Ok(r)
    }

    fn drain_trailing_aegraph(&mut self, pyvir_line: usize) -> Result<(), CheckError> {
        while self.pos < self.rules.len() {
            if matches!(self.rules[self.pos], CertRule::AegraphRewrite { .. }) {
                self.pos += 1;
            } else {
                let extra = &self.rules[self.pos];
                return Err(err(
                    extra.line(),
                    format!(
                        "EXTRA_UNBOUND_RULE: function `{}` has unconsumed rule `{}` not bound to any PyVIR site (fn at line {pyvir_line})",
                        self.fn_name,
                        extra.kind_name()
                    ),
                ));
            }
        }
        Ok(())
    }
}

fn audit_function(vfn: &VFn, cert: &CertFnRecord) -> Result<(), CheckError> {
    let mut env = AuditEnv::new();
    for (pname, pty) in &vfn.params {
        env.types.insert(pname.clone(), *pty);
        match pty {
            VTy::I64 => {
                env.dbm.add_lower(pname, i64::MIN as i128);
                env.dbm.add_upper(pname, i64::MAX as i128);
            }
            VTy::I32 => {
                env.dbm.add_lower(pname, i32::MIN as i128);
                env.dbm.add_upper(pname, i32::MAX as i128);
            }
            VTy::I16 => {
                env.dbm.add_lower(pname, i16::MIN as i128);
                env.dbm.add_upper(pname, i16::MAX as i128);
            }
            VTy::I8 => {
                env.dbm.add_lower(pname, -128);
                env.dbm.add_upper(pname, 127);
            }
            VTy::U64 => {
                env.dbm.add_lower(pname, 0);
                env.dbm.add_upper(pname, u64::MAX as i128);
            }
            VTy::U32 => {
                env.dbm.add_lower(pname, 0);
                env.dbm.add_upper(pname, u32::MAX as i128);
            }
            VTy::U16 => {
                env.dbm.add_lower(pname, 0);
                env.dbm.add_upper(pname, u16::MAX as i128);
            }
            VTy::U8 => {
                env.dbm.add_lower(pname, 0);
                env.dbm.add_upper(pname, 255);
            }
            VTy::F64 | VTy::F32 | VTy::F16 | VTy::BF16 => {
                env.f64_signs.insert(pname.clone(), FSign::Any);
            }
            VTy::Slice(e) | VTy::MutSlice(e) => {
                let ln = format!("len_{pname}");
                env.dbm.add_lower(&ln, 0);
                env.dbm.add_upper(&ln, DEFAULT_MAX_LEN);
                if let Some(eb) = default_velem_int_bounds(*e) {
                    env.elem_bounds.insert(pname.clone(), eb);
                }
            }
            VTy::Slice2D(e) | VTy::MutSlice2D(e) => {
                let rn = format!("rows_{pname}");
                let cn = format!("cols_{pname}");
                env.dbm.add_lower(&rn, 0);
                env.dbm.add_upper(&rn, DEFAULT_MAX_LEN);
                env.dbm.add_lower(&cn, 0);
                env.dbm.add_upper(&cn, DEFAULT_MAX_LEN);
                if let Some(eb) = default_velem_int_bounds(*e) {
                    env.elem_bounds.insert(pname.clone(), eb);
                }
            }
            VTy::Slice3D(e) | VTy::MutSlice3D(e) => {
                for prefix in ["dim0", "dim1", "dim2"] {
                    let dn = format!("{prefix}_{pname}");
                    env.dbm.add_lower(&dn, 0);
                    env.dbm.add_upper(&dn, DEFAULT_MAX_LEN);
                }
                if let Some(eb) = default_velem_int_bounds(*e) {
                    env.elem_bounds.insert(pname.clone(), eb);
                }
            }
            VTy::Bool | VTy::Void => {}
        }
    }

    let mut required_precond_strs = Vec::new();
    for (req, ln) in &vfn.requires {
        assume_expr(&mut env, req, Some(&mut required_precond_strs), *ln)?;
    }
    if env.dbm.close() {
        for (buf, (rv, cv)) in env.shapes_2d.clone() {
            let (rlo, rhi) = env.dbm.interval(&rv);
            let (clo, chi) = env.dbm.interval(&cv);
            let ln = format!("len_{buf}");
            if rlo >= 0 && clo >= 0 {
                env.dbm.add_lower(&ln, rlo.saturating_mul(clo));
            }
            if rhi >= 0 && chi >= 0 && rhi < 1_000_000 && chi < 1_000_000 {
                env.dbm.add_upper(&ln, rhi.saturating_mul(chi));
            }
        }
        // Sound linear consequences of `a + b <= lim` (when a, b >= 0) and `lhs == rhs * fac` (when rhs, fac >= 1)!
        for (a, b, lim) in env.dbm.sum_le.clone() {
            let (a_lo, _) = env.dbm.interval(&a);
            let (b_lo, _) = env.dbm.interval(&b);
            if b_lo >= 0 {
                env.dbm.add_diff(&a, &lim, -b_lo);
            }
            if a_lo >= 0 {
                env.dbm.add_diff(&b, &lim, -a_lo);
            }
        }
        for (lhs, rhs, fac, is_eq) in env.dbm.mul_le.clone() {
            if is_eq {
                let (r_lo, _) = env.dbm.interval(&rhs);
                match fac {
                    MulFactor::Var(fv) => {
                        let (f_lo, _) = env.dbm.interval(&fv);
                        if r_lo >= 1 && f_lo >= 1 {
                            env.dbm.add_diff(&rhs, &lhs, 0);
                            env.dbm.add_diff(&fv, &lhs, 0);
                        }
                    }
                    MulFactor::Const(c) if c >= 1 && r_lo >= 1 => {
                        env.dbm.add_diff(&rhs, &lhs, 0);
                    }
                    _ => {}
                }
            }
        }
        for (lhs, rhs, fac) in env.dbm.mul_ge.clone() {
            let (r_lo, _) = env.dbm.interval(&rhs);
            match fac {
                MulFactor::Var(fv) => {
                    let (f_lo, _) = env.dbm.interval(&fv);
                    if r_lo >= 0 && f_lo >= 0 {
                        env.dbm.add_lower(&lhs, r_lo.saturating_mul(f_lo));
                    }
                    if r_lo >= 1 && f_lo >= 1 {
                        env.dbm.add_diff(&rhs, &lhs, 0);
                        env.dbm.add_diff(&fv, &lhs, 0);
                    }
                }
                MulFactor::Const(c) => {
                    if r_lo >= 0 && c >= 0 {
                        env.dbm.add_lower(&lhs, r_lo.saturating_mul(c));
                    }
                    if c >= 1 && r_lo >= 1 {
                        env.dbm.add_diff(&rhs, &lhs, 0);
                    }
                }
            }
        }
    }
    if !env.dbm.close() {
        return Err(err(
            vfn.start_line,
            format!(
                "WITNESS_FABRICATED: function `{}` has contradictory/vacuous PyVIR preconditions",
                vfn.name
            ),
        ));
    }

    let mut cur = RuleCursor {
        fn_name: &vfn.name,
        rules: &cert.rules,
        pos: 0,
    };

    // 1. First rule MUST be NON_VACUOUS and must check EVERY simple integer precondition in PyVIR!
    let first = cur.pop("NON_VACUOUS", vfn.start_line)?;
    let CertRule::NonVacuous { witness, checks, .. } = first else {
        return Err(err(
            first.line(),
            format!(
                "WITNESS_MISMATCH: function `{}` first rule must be NON_VACUOUS, found `{}`",
                vfn.name,
                first.kind_name()
            ),
        ));
    };
    for p in &required_precond_strs {
        if !checks.contains(p) {
            return Err(err(
                vfn.start_line,
                format!(
                    "OBLIGATION_OMITTED: function `{}` dropped precondition `{p}` from NON_VACUOUS witness checks",
                    vfn.name
                ),
            ));
        }
    }
    // Independently check `witness` satisfies every integer `requires` clause in `.pyvir`!
    for (req, ln) in &vfn.requires {
        verify_witness_satisfies_int_precond(req, witness, &vfn.name, *ln)?;
    }

    // 2. Walk statements in lockstep with `.pyrcert` rule stream!
    let mut saw_higham = false;
    audit_block(&mut env, &vfn.body, &vfn.ensures, None, &mut cur, &mut saw_higham)?;

    if env.fp_reassoc_tol.is_some() && !saw_higham {
        return Err(err(
            vfn.start_line,
            format!(
                "OBLIGATION_OMITTED: function `{}` declares fp_reassoc_tol(...) without RULE FLOAT_REASSOC_HIGHAM",
                vfn.name
            ),
        ));
    }

    // 2b. Independently audit every `ensures(batch_invariant(out))` against PyVIR AST!
    for (ens, ln) in &vfn.ensures {
        if let VExpr::Call { name, args } = ens {
            if name == "batch_invariant" && args.len() == 1 {
                if let VExpr::Var(out_name) = &args[0] {
                    let rule = cur.pop("BATCH_INVARIANT", *ln)?;
                    match rule {
                        CertRule::BatchInvariant { out, line: rln } => {
                            if out != out_name {
                                return Err(err(
                                    *rln,
                                    format!(
                                        "WITNESS_MISMATCH: BATCH_INVARIANT targets `{out}`, PyVIR requires `{out_name}`"
                                    ),
                                ));
                            }
                            let is_mut_2d = vfn.params.iter().any(|(pn, pt)| {
                                pn == out_name && matches!(pt, VTy::MutSlice2D(_))
                            });
                            if !is_mut_2d || check_vfn_batch_invariant(&vfn.body, out_name).is_err() {
                                return Err(err(
                                    *rln,
                                    format!(
                                        "WITNESS_FABRICATED: BATCH_INVARIANT claimed for `{out_name}`, but PyVIR body violates per-row batch invariance"
                                    ),
                                ));
                            }
                        }
                        other => {
                            return Err(err(
                                other.line(),
                                format!(
                                    "OBLIGATION_OMITTED: expected BATCH_INVARIANT for `{out_name}` at line {ln}, found `{}`",
                                    other.kind_name()
                                ),
                            ));
                        }
                    }
                }
            }
        }
    }

    // 2c. Independently audit `RULE CONSTANT_TIME` against frozen PyVIR for any `Secret[...]` param!
    if !vfn.secret_params.is_empty() {
        let rule = cur.pop("CONSTANT_TIME", vfn.start_line)?;
        match rule {
            CertRule::ConstantTime { secrets, line: rln } => {
                if *secrets != vfn.secret_params.len() {
                    return Err(err(
                        *rln,
                        format!(
                            "WITNESS_MISMATCH: CONSTANT_TIME claims {secrets} secrets, PyVIR declares {}",
                            vfn.secret_params.len()
                        ),
                    ));
                }
                if check_vfn_constant_time(&vfn.body, &vfn.secret_params).is_err() {
                    return Err(err(
                        *rln,
                        format!(
                            "WITNESS_FABRICATED: CONSTANT_TIME claimed for `{}`, but PyVIR body leaks secret via branch, index, or division",
                            vfn.name
                        ),
                    ));
                }
            }
            other => {
                return Err(err(
                    other.line(),
                    format!(
                        "OBLIGATION_OMITTED: expected CONSTANT_TIME for `{}` (declares {} Secret param(s)), found `{}`",
                        vfn.name,
                        vfn.secret_params.len(),
                        other.kind_name()
                    ),
                ));
            }
        }
    }

    // 3. Ensure no leftover unconsumed non-AEgraph rules remain!
    cur.drain_trailing_aegraph(vfn.start_line)?;
    Ok(())
}

fn verify_witness_satisfies_int_precond(
    req: &VExpr,
    witness: &HashMap<String, i128>,
    fn_name: &str,
    ln: usize,
) -> Result<(), CheckError> {
    match req {
        VExpr::BinOp { op, lhs, rhs } if op == "and" => {
            verify_witness_satisfies_int_precond(lhs, witness, fn_name, ln)?;
            verify_witness_satisfies_int_precond(rhs, witness, fn_name, ln)
        }
        VExpr::BinOp { op, lhs, rhs }
            if matches!(op.as_str(), "<=" | ">=" | "==" | "!=" | "<" | ">") =>
        {
            if let (Some(lv), Some(rv)) = (eval_lin_in_witness(lhs, witness), eval_lin_in_witness(rhs, witness)) {
                let ok = match op.as_str() {
                    "<=" => lv <= rv,
                    ">=" => lv >= rv,
                    "==" => lv == rv,
                    "!=" => lv != rv,
                    "<" => lv < rv,
                    ">" => lv > rv,
                    _ => true,
                };
                if !ok {
                    return Err(err(
                        ln,
                        format!(
                            "WITNESS_FABRICATED: function `{fn_name}` NON_VACUOUS witness violates PyVIR requires ({lv} {op} {rv})"
                        ),
                    ));
                }
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn eval_lin_in_witness(e: &VExpr, w: &HashMap<String, i128>) -> Option<i128> {
    match e {
        VExpr::Int(v) => Some(*v),
        VExpr::UnaryNeg(inner) => eval_lin_in_witness(inner, w).map(|v| -v),
        VExpr::Var(n) => w.get(n).copied(),
        VExpr::Len(b) => w.get(&format!("len_{b}")).copied(),
        VExpr::Rows(b) => w.get(&format!("rows_{b}")).copied(),
        VExpr::Cols(b) => w.get(&format!("cols_{b}")).copied(),
        VExpr::Dim0(b) => w.get(&format!("dim0_{b}")).copied(),
        VExpr::Dim1(b) => w.get(&format!("dim1_{b}")).copied(),
        VExpr::Dim2(b) => w.get(&format!("dim2_{b}")).copied(),
        VExpr::BinOp { op, lhs, rhs } if op == "+" => {
            Some(eval_lin_in_witness(lhs, w)? + eval_lin_in_witness(rhs, w)?)
        }
        VExpr::BinOp { op, lhs, rhs } if op == "-" => {
            Some(eval_lin_in_witness(lhs, w)? - eval_lin_in_witness(rhs, w)?)
        }
        VExpr::BinOp { op, lhs, rhs } if op == "*" => {
            eval_lin_in_witness(lhs, w)?.checked_mul(eval_lin_in_witness(rhs, w)?)
        }
        _ => None,
    }
}

fn audit_block(
    env: &mut AuditEnv,
    stmts: &[VStmt],
    ensures: &[(VExpr, usize)],
    loop_max_iters: Option<i128>,
    cur: &mut RuleCursor<'_>,
    saw_higham: &mut bool,
) -> Result<(), CheckError> {
    for stmt in stmts {
        audit_stmt(env, stmt, ensures, loop_max_iters, cur, saw_higham)?;
    }
    Ok(())
}

fn audit_block_collecting_leaves(
    env: &mut AuditEnv,
    stmts: &[VStmt],
    ensures: &[(VExpr, usize)],
    cur: &mut RuleCursor<'_>,
    saw_higham: &mut bool,
    leaves: &mut Vec<AuditEnv>,
) -> Result<(), CheckError> {
    for (idx, stmt) in stmts.iter().enumerate() {
        match stmt {
            VStmt::Return { .. } | VStmt::ReturnTuple { .. } | VStmt::Break => {
                audit_stmt(env, stmt, ensures, None, cur, saw_higham)?;
                return Ok(());
            }
            VStmt::Continue => {
                leaves.push(env.clone());
                return Ok(());
            }
            VStmt::If { cond, then_body, else_body, line }
                if else_body.is_empty() && then_body.iter().any(|s| matches!(s, VStmt::Continue)) =>
            {
                let _ = audit_expr(env, cond, *line, cur)?;
                let mut then_env = env.clone();
                assume_expr(&mut then_env, cond, None, *line)?;
                if then_env.dbm.close() {
                    audit_block_collecting_leaves(
                        &mut then_env,
                        then_body,
                        ensures,
                        cur,
                        saw_higham,
                        leaves,
                    )?;
                }
                let mut else_env = env.clone();
                if !is_float_cmp(cond, env) {
                    if let Some(neg) = negate_cmp(cond) {
                        assume_expr(&mut else_env, &neg, None, *line)?;
                    }
                }
                if else_env.dbm.close() {
                    *env = else_env;
                } else {
                    return Ok(());
                }
            }
            VStmt::If { cond, then_body, else_body, line } if idx + 1 == stmts.len() => {
                let _ = audit_expr(env, cond, *line, cur)?;
                let mut then_env = env.clone();
                assume_expr(&mut then_env, cond, None, *line)?;
                if then_env.dbm.close() {
                    audit_block_collecting_leaves(
                        &mut then_env,
                        then_body,
                        ensures,
                        cur,
                        saw_higham,
                        leaves,
                    )?;
                }
                let mut else_env = env.clone();
                if !is_float_cmp(cond, env) {
                    if let Some(neg) = negate_cmp(cond) {
                        assume_expr(&mut else_env, &neg, None, *line)?;
                    }
                }
                if else_env.dbm.close() {
                    if else_body.is_empty() {
                        leaves.push(else_env);
                    } else {
                        audit_block_collecting_leaves(
                            &mut else_env,
                            else_body,
                            ensures,
                            cur,
                            saw_higham,
                            leaves,
                        )?;
                    }
                }
                return Ok(());
            }
            _ => {
                audit_stmt(env, stmt, ensures, None, cur, saw_higham)?;
            }
        }
    }
    leaves.push(env.clone());
    Ok(())
}

fn audit_stmt(
    env: &mut AuditEnv,
    stmt: &VStmt,
    ensures: &[(VExpr, usize)],
    loop_max_iters: Option<i128>,
    cur: &mut RuleCursor<'_>,
    saw_higham: &mut bool,
) -> Result<(), CheckError> {
    match stmt {
        VStmt::Break | VStmt::Continue => Ok(()),
        VStmt::LocalArray { name, elem, len, .. } => {
            let len_node = format!("len_{name}");
            env.types.insert(name.clone(), VTy::MutSlice(*elem));
            env.dbm.forget_and_set(&len_node, *len as i128, *len as i128);
            env.dbm.close();
            if matches!(elem, VElem::F64 | VElem::F32 | VElem::F16 | VElem::BF16) {
                env.finite_vars.insert(name.clone());
            }
            Ok(())
        }
        VStmt::Let { name, ty, value, line } => {
            let (vty, viv, vfs) = audit_expr(env, value, *line, cur)?;
            let rhs_finite = is_vexpr_finite(env, value);
            let rty = ty.unwrap_or(vty);
            env.types.insert(name.clone(), rty);
            if rhs_finite {
                env.finite_vars.insert(name.clone());
            } else {
                env.finite_vars.remove(name);
            }
            if rty.is_int() {
                let (lo, hi) = viv.unwrap_or((i64::MIN as i128, i64::MAX as i128));
                // Derive Euclidean floor-division quotient bound BEFORE overwriting `name` in DBM!
                let div_bound = if let VExpr::BinOp { op, lhs, rhs } = value {
                    if op == "//" {
                        derive_div_bound_audit(env, lhs, rhs)
                    } else {
                        None
                    }
                } else {
                    None
                };
                // Midpoint theorem: `mid = lo + (hi - lo) // 2` with `lo < hi` => `lo <= mid <= hi - 1`
                let midpoint_pair = match value {
                    VExpr::BinOp { op, lhs, rhs } if op == "+" => {
                        if let (
                            VExpr::Var(a),
                            VExpr::BinOp { op: dop, lhs: num, rhs: den },
                        ) = (lhs.as_ref(), rhs.as_ref())
                        {
                            if dop == "//" && matches!(den.as_ref(), VExpr::Int(2)) {
                                if let VExpr::BinOp { op: sop, lhs: b_e, rhs: a2_e } = num.as_ref() {
                                    if sop == "-" {
                                        if let (VExpr::Var(b), VExpr::Var(a2)) = (b_e.as_ref(), a2_e.as_ref()) {
                                            if a == a2 && env.dbm.max_diff(a, b).map(|d| d <= -1).unwrap_or(false) {
                                                Some((a.clone(), b.clone()))
                                            } else {
                                                None
                                            }
                                        } else {
                                            None
                                        }
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                let self_shift = match value {
                    VExpr::Var(v) if v == name => Some((0, 0, None)),
                    VExpr::BinOp { op, lhs, rhs }
                        if op == "+" && matches!(lhs.as_ref(), VExpr::Var(v) if v == name) =>
                    {
                        match rhs.as_ref() {
                            VExpr::Int(c) => Some((*c, *c, None)),
                            VExpr::Var(s) => {
                                let (rlo, rhi) = env.dbm.interval(s);
                                Some((rlo, rhi, Some(s.clone())))
                            }
                            _ => None,
                        }
                    }
                    VExpr::BinOp { op, lhs, rhs }
                        if op == "-" && matches!(lhs.as_ref(), VExpr::Var(v) if v == name) =>
                    {
                        match rhs.as_ref() {
                            VExpr::Int(c) => Some((-*c, -*c, None)),
                            VExpr::Var(s) => {
                                let (rlo, rhi) = env.dbm.interval(s);
                                Some((-rhi, -rlo, None))
                            }
                            _ => None,
                        }
                    }
                    _ => None,
                };
                if let Some((slo, shi, sv)) = self_shift {
                    env.dbm.shift_var_relational(name, slo, shi, sv.as_deref(), lo, hi);
                } else {
                    env.dbm.forget_and_set(name, lo, hi);
                    if let Some(Lin::VarPlus(rv, off)) = extract_lin(value) {
                        if rv != *name {
                            env.dbm.add_diff(name, &rv, off);
                            env.dbm.add_diff(&rv, name, -off);
                        }
                    }
                }
                if let Some((a, b)) = midpoint_pair {
                    env.dbm.add_diff(&a, name, 0);
                    env.dbm.add_diff(name, &b, -1);
                }
                if let Some((act_num_lo, act_den_lo, act_num_cap, act_quot_cap)) = div_bound {
                    let rule = cur.pop(&format!("DIV_BOUND {name}"), *line)?;
                    match rule {
                        CertRule::DivBound {
                            dst,
                            num_lo,
                            den_lo,
                            num_cap,
                            quot_cap,
                            line: rln,
                        } => {
                            if dst != name
                                || *num_lo > act_num_lo
                                || *den_lo > act_den_lo
                                || num_cap != &act_num_cap
                                || quot_cap != &act_quot_cap
                            {
                                return Err(err(
                                    *rln,
                                    format!(
                                        "WITNESS_FABRICATED: DIV_BOUND `{dst}` ({num_lo}, {den_lo}, {num_cap}->{quot_cap}) disagrees with PyVIR `{name}` ({act_num_lo}, {act_den_lo}, {act_num_cap}->{act_quot_cap}) at line {line}"
                                    ),
                                ));
                            }
                            env.dbm.add_lower(name, 0);
                            env.dbm.add_diff(name, &act_quot_cap, -1);
                        }
                        other => {
                            return Err(err(
                                other.line(),
                                format!(
                                    "OBLIGATION_OMITTED: expected DIV_BOUND for `{name}` at PyVIR line {line}, found `{}`",
                                    other.kind_name()
                                ),
                            ));
                        }
                    }
                }
                env.dbm.close();
                env.invalidate_expr_def(name);
                if !vexpr_mentions_var(value, name) {
                    env.expr_defs.insert(name.clone(), value.clone());
                }
            } else if rty.is_float() {
                env.invalidate_float_rel(name);
                env.f64_signs.insert(name.clone(), vfs);
                if let Some(u) = vexpr_float_upper(env, value) {
                    env.float_upper.insert(name.clone(), u);
                } else {
                    env.float_upper.remove(name);
                }
                if let VExpr::Call { name: cname, args } = value {
                    if cname == "max" && args.len() == 2 {
                        for arg in args {
                            if let VExpr::Var(av) = arg {
                                if av != name {
                                    env.float_le_pairs.insert((av.clone(), name.clone()));
                                }
                            }
                        }
                    }
                }
            }
            Ok(())
        }
        VStmt::AugAssign { name, op, value, line } => {
            let vty = env
                .types
                .get(name)
                .copied()
                .ok_or_else(|| err(*line, format!("unbound variable `{name}` in PyVIR")))?;
            let (_, r_iv, r_fs) = audit_expr(env, value, *line, cur)?;
            if vty.is_float() {
                env.invalidate_float_rel(name);
                if !(env.finite_vars.contains(name) && is_vexpr_finite(env, value)) {
                    env.finite_vars.remove(name);
                }
                let c = env.f64_signs.get(name).copied().unwrap_or(FSign::Any);
                let next = match op.as_str() {
                    "+" => match (c, r_fs) {
                        (FSign::StrictPos, FSign::NonNeg | FSign::StrictPos)
                        | (FSign::NonNeg, FSign::StrictPos) => FSign::StrictPos,
                        (FSign::NonNeg, FSign::NonNeg) => FSign::NonNeg,
                        _ => FSign::Any,
                    },
                    _ => FSign::Any,
                };
                env.f64_signs.insert(name.clone(), next);
                env.float_upper.remove(name);
                return Ok(());
            }
            if vty.is_int() {
                env.invalidate_expr_def(name);
                let (cur_lo, cur_hi) = env.dbm.interval(name);
                let (r_lo, r_hi) = r_iv.unwrap_or((i64::MIN as i128, i64::MAX as i128));
                match op.as_str() {
                    "+" | "-" => {
                        let (step_lo, step_hi) =
                            if op == "+" { (r_lo, r_hi) } else { (-r_hi, -r_lo) };
                        if let Some(act_iters) = loop_max_iters {
                            let rule = cur.pop("OVERFLOW_LOOP", *line)?;
                            match rule {
                                CertRule::OverflowLoop {
                                    init_lo,
                                    init_hi,
                                    step_lo: c_slo,
                                    step_hi: c_shi,
                                    max_iters: c_iters,
                                    t_lo,
                                    t_hi,
                                    line: rln,
                                } => {
                                    if cur_lo < *init_lo
                                        || cur_hi > *init_hi
                                        || step_lo < *c_slo
                                        || step_hi > *c_shi
                                        || act_iters > *c_iters
                                        || *t_lo < i64::MIN as i128
                                        || *t_hi > i64::MAX as i128
                                    {
                                        return Err(err(
                                            *rln,
                                            format!(
                                                "WITNESS_FABRICATED: OVERFLOW_LOOP for `{name}` at PyVIR line {line} does not cover derived init=[{cur_lo},{cur_hi}], step=[{step_lo},{step_hi}], iters={act_iters}"
                                            ),
                                        ));
                                    }
                                    let min_d =
                                        if step_lo < 0 { step_lo.saturating_mul(act_iters) } else { 0 };
                                    let max_d =
                                        if step_hi > 0 { step_hi.saturating_mul(act_iters) } else { 0 };
                                    let fin_lo = cur_lo.saturating_add(min_d);
                                    let fin_hi = cur_hi.saturating_add(max_d);
                                    env.dbm.forget_and_set(name, fin_lo, fin_hi);
                                    env.dbm.close();
                                }
                                other => {
                                    return Err(err(
                                        other.line(),
                                        format!(
                                            "OBLIGATION_OMITTED: expected OVERFLOW_LOOP for `{name}` at PyVIR line {line}, found `{}`",
                                            other.kind_name()
                                        ),
                                    ));
                                }
                            }
                        } else {
                            let op_name = if op == "+" { "add" } else { "sub" };
                            let (nlo, nhi) =
                                bind_overflow_int(op_name, cur_lo, cur_hi, r_lo, r_hi, *line, cur)?;
                            let step_var = if op == "+" {
                                match value {
                                    VExpr::Var(sv) => Some(sv.as_str()),
                                    _ => None,
                                }
                            } else {
                                None
                            };
                            env.dbm.shift_var_relational(name, step_lo, step_hi, step_var, nlo, nhi);
                            env.dbm.close();
                        }
                    }
                    "*" => {
                        let (nlo, nhi) =
                            bind_overflow_int("mul", cur_lo, cur_hi, r_lo, r_hi, *line, cur)?;
                        env.dbm.forget_and_set(name, nlo, nhi);
                        env.dbm.close();
                    }
                    "|" | "^" => {
                        let nlo = if cur_lo >= 0 && r_lo >= 0 { 0 } else { i64::MIN as i128 };
                        env.dbm.forget_and_set(name, nlo, i64::MAX as i128);
                        env.dbm.close();
                    }
                    _ => {}
                }
            }
            Ok(())
        }
        VStmt::IndexAssign { buf, index, value, line } => {
            let bty = env
                .types
                .get(buf)
                .copied()
                .ok_or_else(|| err(*line, format!("unknown buffer `{buf}` in PyVIR")))?;
            if !bty.is_mut_slice() {
                return Err(err(
                    *line,
                    format!("IMMUTABLE_WRITE_IN_PYVIR: write to read-only Slice `{buf}`"),
                ));
            }
            bind_bounds(env, buf, index, *line, cur)?;
            let _ = audit_expr(env, value, *line, cur)?;
            bind_ensured_buf_finite(ensures, env, buf, value, *line, cur)?;
            Ok(())
        }
        VStmt::Index2DAssign { buf, row, col, value, line } => {
            let bty = env
                .types
                .get(buf)
                .copied()
                .ok_or_else(|| err(*line, format!("unknown 2D buffer `{buf}` in PyVIR")))?;
            if !bty.is_slice_2d() {
                return Err(err(*line, format!("2D write on non-2D buffer `{buf}` in PyVIR")));
            }
            if !bty.is_mut_slice() {
                return Err(err(
                    *line,
                    format!("IMMUTABLE_WRITE_IN_PYVIR: write to read-only Slice2D `{buf}`"),
                ));
            }
            bind_bounds_2d_native(env, buf, row, col, *line, cur)?;
            let _ = audit_expr(env, value, *line, cur)?;
            bind_ensured_buf_finite(ensures, env, buf, value, *line, cur)?;
            Ok(())
        }
        VStmt::Index3DAssign { buf, i0, i1, i2, value, line } => {
            let bty = env
                .types
                .get(buf)
                .copied()
                .ok_or_else(|| err(*line, format!("unknown 3D buffer `{buf}` in PyVIR")))?;
            if !bty.is_slice_3d() {
                return Err(err(*line, format!("3D write on non-Slice3D `{buf}` in PyVIR")));
            }
            if !bty.is_mut_slice() {
                return Err(err(
                    *line,
                    format!("IMMUTABLE_WRITE_IN_PYVIR: write to read-only Slice3D `{buf}`"),
                ));
            }
            bind_bounds_3d_native(env, buf, i0, i1, i2, *line, cur)?;
            let _ = audit_expr(env, value, *line, cur)?;
            bind_ensured_buf_finite(ensures, env, buf, value, *line, cur)?;
            Ok(())
        }
        VStmt::ForRange { var, start, end, step, parallel, body, line } => {
            let (_, st_iv, _) = audit_expr(env, start, *line, cur)?;
            let (_, end_iv, _) = audit_expr(env, end, *line, cur)?;
            let (st_lo, _) = st_iv.unwrap_or((0, 0));
            let (_, end_hi) = end_iv.unwrap_or((DEFAULT_MAX_LEN, DEFAULT_MAX_LEN));
            let step_i = step.unwrap_or(1).max(1) as i128;
            let max_iters = ((end_hi - st_lo).max(0) + step_i - 1) / step_i;

            let mut body_env = env.clone();
            body_env.invalidate_expr_def(var);
            body_env.types.insert(var.clone(), VTy::I64);
            body_env.dbm.forget_and_set(var, st_lo, (end_hi - 1).max(st_lo));
            for ub in extract_upper_lins(end) {
                match ub {
                    Lin::VarPlus(ev, e_off) => {
                        body_env.dbm.add_diff(var, &ev, e_off - 1);
                    }
                    Lin::VarPlusVar(a, b, off) => {
                        // Sound 3-var sum upper bound: if `a <= sa + d1`, `b <= sb + d2`, and `sa + sb <= slim`,
                        // then `var <= (a + b + off) - 1 <= slim + d1 + d2 + off - 1`!
                        for (sa, sb, slim) in &env.dbm.sum_le {
                            let d_direct = match (env.dbm.max_diff(&a, sa), env.dbm.max_diff(&b, sb)) {
                                (Some(d1), Some(d2)) => Some(d1 + d2),
                                _ => None,
                            };
                            let d_swap = match (env.dbm.max_diff(&a, sb), env.dbm.max_diff(&b, sa)) {
                                (Some(d1), Some(d2)) => Some(d1 + d2),
                                _ => None,
                            };
                            let best_d = match (d_direct, d_swap) {
                                (Some(x), Some(y)) => Some(x.min(y)),
                                (Some(x), None) | (None, Some(x)) => Some(x),
                                (None, None) => None,
                            };
                            if let Some(d_sum) = best_d {
                                body_env.dbm.add_diff(var, slim, d_sum + off - 1);
                            }
                        }
                    }
                    Lin::Const(_) => {}
                }
            }
            if let Some(Lin::VarPlus(sv, s_off)) = extract_lin(start) {
                body_env.dbm.add_diff(&sv, var, -s_off);
            }
            if !body_env.dbm.close() {
                return Ok(());
            }

            let eff_iters = match loop_max_iters {
                Some(outer) => outer.saturating_mul(max_iters.max(1)),
                None => max_iters,
            };
            audit_block(&mut body_env, body, ensures, Some(eff_iters), cur, saw_higham)?;

            // Independently verify multi-core CPU `prange` data-race freedom & bind PAR_RACE_FREE!
            if *parallel {
                let written_par = verify_par_loop_race_free(var, body, env, *line)?;
                for (wbuf, waxis) in written_par {
                    let rule = cur.pop(&format!("PAR_RACE_FREE {wbuf} AXIS {waxis} VAR {var}"), *line)?;
                    match rule {
                        CertRule::ParRaceFree { buf, axis, var: rvar, line: rln } => {
                            if buf != &wbuf || axis != waxis || rvar != var {
                                return Err(err(
                                    *rln,
                                    format!(
                                        "WITNESS_MISMATCH: PAR_RACE_FREE expected ({wbuf}, {waxis}, {var}), cert gave ({buf}, {axis}, {rvar})"
                                    ),
                                ));
                            }
                        }
                        other => {
                            return Err(err(
                                other.line(),
                                format!(
                                    "OBLIGATION_OMITTED: parallel function `{}` expected RULE PAR_RACE_FREE `{wbuf}`, found `{}`",
                                    cur.fn_name,
                                    other.kind_name()
                                ),
                            ));
                        }
                    }
                }
            }

            // Independently verify GPU race-freedom for outermost grid loop!
            if env.gpu_grid_var.is_some() && loop_max_iters.is_none() {
                let mut written = Vec::new();
                verify_gpu_writes_injective(var, body, env, &mut written)?;
                for wbuf in written {
                    let rule = cur.pop(&format!("GPU_RACE_FREE {wbuf}"), *line)?;
                    match rule {
                        CertRule::GpuRaceFree { buf, .. } if buf == &wbuf => {}
                        other => {
                            return Err(err(
                                other.line(),
                                format!(
                                    "OBLIGATION_OMITTED: GPU function `{}` expected RULE GPU_RACE_FREE `{wbuf}`, found `{}`",
                                    cur.fn_name,
                                    other.kind_name()
                                ),
                            ));
                        }
                    }
                }
            }

            // Independently verify Higham 4-lane SIMD reassociation witness!
            if let Some(actual_tol) = env.fp_reassoc_tol {
                if let Some(delta_expr) = detect_pure_f64_sum_loop(body, env) {
                    let delta_sign = infer_f64_sign_readonly(&body_env, delta_expr);
                    if matches!(delta_sign, FSign::NonNeg | FSign::StrictPos) {
                        let rule = cur.pop("FLOAT_REASSOC_HIGHAM", *line)?;
                        match rule {
                            CertRule::FloatReassocHigham { max_n, lanes, tol, line: rln } => {
                                let act_max_n = max_iters.max(0) as u64;
                                if *max_n < act_max_n
                                    || *tol > actual_tol * (1.0 + 1e-12)
                                    || *lanes < 2
                                {
                                    return Err(err(
                                        *rln,
                                        format!(
                                            "WITNESS_FABRICATED: FLOAT_REASSOC_HIGHAM (max_n={max_n}, tol={tol:.3e}) disagrees with PyVIR (max_n>={act_max_n}, tol<={actual_tol:.3e})"
                                        ),
                                    ));
                                }
                                *saw_higham = true;
                            }
                            other => {
                                return Err(err(
                                    other.line(),
                                    format!(
                                        "OBLIGATION_OMITTED: expected FLOAT_REASSOC_HIGHAM at PyVIR line {line}, found `{}`",
                                        other.kind_name()
                                    ),
                                ));
                            }
                        }
                    }
                }
            }

            // Propagate mutated loop-carried variables back into `env`
            let mut mutated = Vec::new();
            collect_assigned_vars(body, &mut mutated);
            for name in mutated {
                if name == *var {
                    continue;
                }
                env.invalidate_expr_def(&name);
                let Some(&ty) = env.types.get(&name) else { continue };
                if ty.is_int() {
                    let (pre_lo, pre_hi) = env.dbm.interval(&name);
                    let (post_lo, post_hi) = body_env.dbm.interval(&name);
                    if pre_lo != post_lo || pre_hi != post_hi {
                        env.dbm.forget_and_set(&name, pre_lo.min(post_lo), pre_hi.max(post_hi));
                    }
                } else if ty.is_float() {
                    let s_pre = env.f64_signs.get(&name).copied().unwrap_or(FSign::Any);
                    let s_post = body_env.f64_signs.get(&name).copied().unwrap_or(FSign::Any);
                    let guaranteed_nonempty = match (extract_lin(start), extract_lin(end)) {
                        (Some(Lin::Const(s)), Some(Lin::VarPlus(ev, e_off))) => {
                            let (ev_lo, _) = env.dbm.interval(&ev);
                            ev_lo + e_off > s
                        }
                        (Some(Lin::Const(s)), Some(Lin::Const(e))) => e > s,
                        _ => false,
                    };
                    if guaranteed_nonempty && s_post == FSign::StrictPos {
                        env.f64_signs.insert(name, FSign::StrictPos);
                    } else {
                        env.f64_signs.insert(name, s_pre.join(s_post));
                    }
                }
            }
            env.dbm.close();
            Ok(())
        }
        VStmt::While { cond, invariants, decreases, body, line } => {
            // 1. Base case: prove every declared `invariant(...)` holds BEFORE entering the loop!
            for inv in invariants {
                let _ = audit_expr(env, inv, *line, cur)?;
                if !prove_int_cond_audit(env, inv) {
                    return Err(err(
                        *line,
                        format!(
                            "WITNESS_FABRICATED: while-loop invariant not proved at loop entry (PyVIR line {line})"
                        ),
                    ));
                }
            }

            let mut mutated = Vec::new();
            collect_assigned_vars(body, &mut mutated);

            let mut body_env = env.clone();
            let has_loop_specs = !invariants.is_empty() || decreases.is_some();
            for v in &mutated {
                body_env.invalidate_expr_def(v);
                if body_env.types.get(v).map(|t| t.is_int()).unwrap_or(false) {
                    if has_loop_specs {
                        body_env.dbm.forget_and_set(v, i64::MIN as i128, i64::MAX as i128);
                    } else {
                        let (lo, _) = body_env.dbm.interval(v);
                        let slo = if lo >= 0 { 0 } else { i64::MIN as i128 };
                        let shi = if lo >= 0 { DEFAULT_MAX_LEN } else { i64::MAX as i128 };
                        body_env.dbm.forget_and_set(v, slo, shi);
                    }
                }
            }
            for inv in invariants {
                assume_expr(&mut body_env, inv, None, *line)?;
            }
            body_env.dbm.close();
            let _ = audit_expr(&body_env, cond, *line, cur)?;
            assume_expr(&mut body_env, cond, None, *line)?;

            if body_env.dbm.close() {
                let mut act_entry_lo = 0i128;
                if let Some(meas) = decreases {
                    let _ = audit_expr(&body_env, meas, *line, cur)?;
                    let Some(mlo) = eval_measure_lo_audit(&body_env, meas) else {
                        return Err(err(
                            *line,
                            format!(
                                "WITNESS_FABRICATED: cannot lower-bound while termination measure at PyVIR line {line}"
                            ),
                        ));
                    };
                    if mlo < 0 {
                        return Err(err(
                            *line,
                            format!(
                                "WITNESS_FABRICATED: while termination measure may be negative (min={mlo}) at PyVIR line {line}"
                            ),
                        ));
                    }
                    act_entry_lo = mlo;
                    let mut mvars = Vec::new();
                    collect_vexpr_vars(meas, &mut mvars);
                    for mv in &mvars {
                        let ghost = format!("_pyr_old_{mv}");
                        let (glo, ghi) = body_env.dbm.interval(mv);
                        body_env.dbm.forget_and_set(&ghost, glo, ghi);
                        body_env.dbm.add_diff(&ghost, mv, 0);
                        body_env.dbm.add_diff(mv, &ghost, 0);
                    }
                    body_env.dbm.close();
                }

                let mut leaf_envs = Vec::new();
                if invariants.is_empty() && decreases.is_none() {
                    audit_block(&mut body_env, body, ensures, None, cur, saw_higham)?;
                } else {
                    audit_block_collecting_leaves(
                        &mut body_env,
                        body,
                        ensures,
                        cur,
                        saw_higham,
                        &mut leaf_envs,
                    )?;
                }

                if !invariants.is_empty() || decreases.is_some() {
                    let mut act_worst_delta: i128 = -1;
                    for leaf in &leaf_envs {
                        for inv in invariants {
                            if !prove_int_cond_audit(leaf, inv) {
                                return Err(err(
                                    *line,
                                    format!(
                                        "WITNESS_FABRICATED: while-loop invariant not preserved across body at PyVIR line {line}"
                                    ),
                                ));
                            }
                        }
                        if let Some(meas) = decreases {
                            let Some(dmax) = measure_delta_max_audit(leaf, meas) else {
                                return Err(err(
                                    *line,
                                    format!(
                                        "WITNESS_FABRICATED: while termination measure change unbounded at PyVIR line {line}"
                                    ),
                                ));
                            };
                            if dmax >= 0 {
                                return Err(err(
                                    *line,
                                    format!(
                                        "WITNESS_FABRICATED: while termination measure fails to strictly decrease (delta_max={dmax}) at PyVIR line {line}"
                                    ),
                                ));
                            }
                            if dmax > act_worst_delta {
                                act_worst_delta = dmax;
                            }
                        }
                    }
                    if decreases.is_some() {
                        let rule = cur.pop("WHILE_TERM", *line)?;
                        match rule {
                            CertRule::WhileTerm { entry_lo, delta_max, line: rln, .. } => {
                                if *entry_lo > act_entry_lo
                                    || *delta_max < act_worst_delta
                                    || *entry_lo < 0
                                    || *delta_max > -1
                                {
                                    return Err(err(
                                        *rln,
                                        format!(
                                            "WITNESS_FABRICATED: WHILE_TERM claims entry_lo={entry_lo}, delta_max={delta_max}, but PyVIR line {line} has entry_lo={act_entry_lo}, delta_max={act_worst_delta}"
                                        ),
                                    ));
                                }
                            }
                            other => {
                                return Err(err(
                                    other.line(),
                                    format!(
                                        "OBLIGATION_OMITTED: expected WHILE_TERM at PyVIR line {line}, found `{}`",
                                        other.kind_name()
                                    ),
                                ));
                            }
                        }
                    }
                }
            }

            for v in &mutated {
                env.invalidate_expr_def(v);
                if env.types.get(v).map(|t| t.is_int()).unwrap_or(false) {
                    if has_loop_specs {
                        env.dbm.forget_and_set(v, i64::MIN as i128, i64::MAX as i128);
                    } else {
                        let (lo, _) = env.dbm.interval(v);
                        let slo = if lo >= 0 { 0 } else { i64::MIN as i128 };
                        let shi = if lo >= 0 { DEFAULT_MAX_LEN } else { i64::MAX as i128 };
                        env.dbm.forget_and_set(v, slo, shi);
                    }
                }
            }
            for inv in invariants {
                assume_expr(env, inv, None, *line)?;
            }
            if !is_float_cmp(cond, env) {
                if let Some(neg) = negate_cmp(cond) {
                    assume_expr(env, &neg, None, *line)?;
                }
            }
            env.dbm.close();
            Ok(())
        }
        VStmt::If { cond, then_body, else_body, line } => {
            let _ = audit_expr(env, cond, *line, cur)?;
            let mut then_env = env.clone();
            assume_expr(&mut then_env, cond, None, *line)?;
            let then_ok = then_env.dbm.close();
            if then_ok {
                audit_block(&mut then_env, then_body, ensures, loop_max_iters, cur, saw_higham)?;
            }
            let mut else_env = env.clone();
            if !is_float_cmp(cond, env) || is_vexpr_finite(env, cond) {
                if let Some(neg) = negate_cmp(cond) {
                    assume_expr(&mut else_env, &neg, None, *line)?;
                }
            }
            let else_ok = else_env.dbm.close();
            if else_ok && !else_body.is_empty() {
                audit_block(&mut else_env, else_body, ensures, loop_max_iters, cur, saw_higham)?;
            }
            let then_exits = block_always_exits(then_body);
            let else_exits = !else_body.is_empty() && block_always_exits(else_body);
            if then_exits && !else_exits && else_ok {
                *env = else_env;
            } else if else_exits && !then_exits && then_ok {
                *env = then_env;
            } else if then_ok && !else_ok && !then_exits {
                *env = then_env;
            } else if else_ok && !then_ok && !else_exits {
                *env = else_env;
            } else if then_ok && else_ok {
                let mut mutated = Vec::new();
                collect_assigned_vars(then_body, &mut mutated);
                collect_assigned_vars(else_body, &mut mutated);
                env.join_from(&then_env, &else_env, &mutated);
            }
            Ok(())
        }
        VStmt::Return { value, line } => {
            if let Some(expr) = value {
                let (rty, r_iv, r_fs) = audit_expr(env, expr, *line, cur)?;
                let rfin = is_vexpr_finite(env, expr);
                bind_ensures(ensures, env, None, Some(expr), rty, r_iv, r_fs, rfin, *line, cur)?;
            }
            Ok(())
        }
        VStmt::ReturnTuple { values, line } => {
            for (idx, expr) in values.iter().enumerate() {
                let (rty, r_iv, r_fs) = audit_expr(env, expr, *line, cur)?;
                let rfin = is_vexpr_finite(env, expr);
                let target = format!("__pyr_ret_{idx}");
                bind_ensures(ensures, env, Some(&target), Some(expr), rty, r_iv, r_fs, rfin, *line, cur)?;
            }
            Ok(())
        }
    }
}

fn audit_expr(
    env: &AuditEnv,
    expr: &VExpr,
    line: usize,
    cur: &mut RuleCursor<'_>,
) -> Result<(VTy, Option<(i128, i128)>, FSign), CheckError> {
    match expr {
        VExpr::Int(v) => Ok((VTy::I64, Some((*v, *v)), FSign::Any)),
        VExpr::Float(v) => {
            let s = if *v > 0.0 {
                FSign::StrictPos
            } else if *v == 0.0 {
                FSign::NonNeg
            } else if *v < 0.0 {
                FSign::StrictNeg
            } else {
                FSign::Any
            };
            Ok((VTy::F64, None, s))
        }
        VExpr::Bool(_) => Ok((VTy::Bool, None, FSign::Any)),
        VExpr::Var(name) => {
            let ty = env
                .types
                .get(name)
                .copied()
                .ok_or_else(|| err(line, format!("undefined variable `{name}` in PyVIR")))?;
            if ty.is_int() {
                Ok((ty, Some(env.dbm.interval(name)), FSign::Any))
            } else if ty.is_float() {
                Ok((ty, None, env.f64_signs.get(name).copied().unwrap_or(FSign::Any)))
            } else {
                Ok((ty, None, FSign::Any))
            }
        }
        VExpr::Len(buf) => {
            if !env.types.get(buf).map(|t| t.is_slice()).unwrap_or(false) {
                return Err(err(line, format!("`len({buf})` on non-slice in PyVIR")));
            }
            Ok((VTy::I64, Some(env.dbm.interval(&format!("len_{buf}"))), FSign::Any))
        }
        VExpr::Rows(buf) => {
            if !env.types.get(buf).map(|t| t.is_slice_2d()).unwrap_or(false) {
                return Err(err(line, format!("`rows({buf})` on non-Slice2D in PyVIR")));
            }
            Ok((VTy::I64, Some(env.dbm.interval(&format!("rows_{buf}"))), FSign::Any))
        }
        VExpr::Cols(buf) => {
            if !env.types.get(buf).map(|t| t.is_slice_2d()).unwrap_or(false) {
                return Err(err(line, format!("`cols({buf})` on non-Slice2D in PyVIR")));
            }
            Ok((VTy::I64, Some(env.dbm.interval(&format!("cols_{buf}"))), FSign::Any))
        }
        VExpr::Dim0(buf) | VExpr::Dim1(buf) | VExpr::Dim2(buf) => {
            if !env.types.get(buf).map(|t| t.is_slice_3d()).unwrap_or(false) {
                return Err(err(line, format!("`dim0/dim1/dim2({buf})` on non-Slice3D in PyVIR")));
            }
            let prefix = match expr {
                VExpr::Dim0(_) => "dim0",
                VExpr::Dim1(_) => "dim1",
                _ => "dim2",
            };
            Ok((VTy::I64, Some(env.dbm.interval(&format!("{prefix}_{buf}"))), FSign::Any))
        }
        VExpr::Index3D { buf, i0, i1, i2 } => {
            let bty = env
                .types
                .get(buf)
                .copied()
                .ok_or_else(|| err(line, format!("unknown 3D buffer `{buf}` in PyVIR")))?;
            if !bty.is_slice_3d() {
                return Err(err(line, format!("3D index on non-Slice3D `{buf}` in PyVIR")));
            }
            let ety = bty.elem().unwrap();
            bind_bounds_3d_native(env, buf, i0, i1, i2, line, cur)?;
            Ok(velem_read_result(env, buf, ety))
        }
        VExpr::Index2D { buf, row, col } => {
            let bty = env
                .types
                .get(buf)
                .copied()
                .ok_or_else(|| err(line, format!("unknown 2D buffer `{buf}` in PyVIR")))?;
            if !bty.is_slice_2d() {
                return Err(err(line, format!("2D index on non-Slice2D `{buf}` in PyVIR")));
            }
            let ety = bty.elem().unwrap();
            bind_bounds_2d_native(env, buf, row, col, line, cur)?;
            Ok(velem_read_result(env, buf, ety))
        }
        VExpr::Index { buf, index } => {
            let bty = env
                .types
                .get(buf)
                .copied()
                .ok_or_else(|| err(line, format!("unknown buffer `{buf}` in PyVIR")))?;
            let ety = bty
                .elem()
                .ok_or_else(|| err(line, format!("`{buf}` is not indexable in PyVIR")))?;
            bind_bounds(env, buf, index, line, cur)?;
            Ok(velem_read_result(env, buf, ety))
        }
        VExpr::UnaryNeg(inner) => {
            let (ty, iv, fs) = audit_expr(env, inner, line, cur)?;
            if ty.is_int() {
                let (lo, hi) = iv.unwrap_or((i64::MIN as i128, i64::MAX as i128));
                let (nlo, nhi) = bind_overflow_int("sub", 0, 0, lo, hi, line, cur)?;
                Ok((VTy::I64, Some((nlo, nhi)), FSign::Any))
            } else {
                let nfs = match fs {
                    FSign::StrictPos => FSign::StrictNeg,
                    FSign::StrictNeg => FSign::StrictPos,
                    _ => FSign::Any,
                };
                Ok((if matches!(ty, VTy::F32 | VTy::F16 | VTy::BF16) { VTy::F32 } else { VTy::F64 }, None, nfs))
            }
        }
        VExpr::UnaryNot(inner) => {
            let _ = audit_expr(env, inner, line, cur)?;
            Ok((VTy::Bool, None, FSign::Any))
        }
        VExpr::BinOp { op, lhs, rhs } => {
            let (lt, li, lfs) = audit_expr(env, lhs, line, cur)?;
            let (rt, ri, rfs) = audit_expr(env, rhs, line, cur)?;
            if matches!(op.as_str(), "<" | "<=" | ">" | ">=" | "==" | "!=" | "and" | "or") {
                return Ok((VTy::Bool, None, FSign::Any));
            }
            if lt.is_float() || rt.is_float() {
                let res_ty = float_binop_vty(lt, rt, lhs, rhs);
                let sign = match op.as_str() {
                    "+" => match (lfs, rfs) {
                        (FSign::StrictPos, FSign::NonNeg | FSign::StrictPos)
                        | (FSign::NonNeg, FSign::StrictPos) => FSign::StrictPos,
                        (FSign::NonNeg, FSign::NonNeg) => FSign::NonNeg,
                        _ => FSign::Any,
                    },
                    "*" => {
                        if lhs == rhs {
                            FSign::NonNeg
                        } else {
                            match (lfs, rfs) {
                                (FSign::StrictPos, FSign::StrictPos)
                                | (FSign::StrictNeg, FSign::StrictNeg) => FSign::StrictPos,
                                (
                                    FSign::NonNeg | FSign::StrictPos,
                                    FSign::NonNeg | FSign::StrictPos,
                                ) => FSign::NonNeg,
                                _ => FSign::Any,
                            }
                        }
                    }
                    "/" => {
                        let effective_rfs = if rfs == FSign::Any && rt.is_int() && res_ty != VTy::F16 {
                            match ri {
                                Some((lo, _)) if lo > 0 => FSign::StrictPos,
                                Some((_, hi)) if hi < 0 => FSign::StrictNeg,
                                _ => rfs,
                            }
                        } else {
                            rfs
                        };
                        let rule = cur.pop("DIV_NONZERO_F64", line)?;
                        match rule {
                            CertRule::DivNonzeroF64 { sign: c_sign, line: rln } => {
                                let ok = match (c_sign.as_str(), effective_rfs) {
                                    ("STRICT_POS", FSign::StrictPos) => true,
                                    ("STRICT_NEG", FSign::StrictNeg) => true,
                                    _ => false,
                                };
                                if !ok {
                                    return Err(err(
                                        *rln,
                                        format!(
                                            "WITNESS_FABRICATED: DIV_NONZERO_F64 claims `{c_sign}` at PyVIR line {line}, but divisor sign is `{effective_rfs:?}`"
                                        ),
                                    ));
                                }
                                if effective_rfs == FSign::StrictPos {
                                    match lfs {
                                        FSign::StrictPos => FSign::StrictPos,
                                        FSign::NonNeg => FSign::NonNeg,
                                        _ => FSign::Any,
                                    }
                                } else {
                                    FSign::Any
                                }
                            }
                            other => {
                                return Err(err(
                                    other.line(),
                                    format!(
                                        "OBLIGATION_OMITTED: expected DIV_NONZERO_F64 at PyVIR line {line}, found `{}`",
                                        other.kind_name()
                                    ),
                                ));
                            }
                        }
                    }
                    _ => FSign::Any,
                };
                return Ok((res_ty, None, sign));
            }

            // Integer arithmetic
            let is_u64_op = lt == VTy::U64 || rt == VTy::U64;
            let (alo, ahi) = li.unwrap_or(if lt == VTy::U64 {
                (0, u64::MAX as i128)
            } else {
                (i64::MIN as i128, i64::MAX as i128)
            });
            let (blo, bhi) = ri.unwrap_or(if rt == VTy::U64 {
                (0, u64::MAX as i128)
            } else {
                (i64::MIN as i128, i64::MAX as i128)
            });
            match op.as_str() {
                "+" => {
                    if is_u64_op {
                        let lo = alo.saturating_add(blo);
                        let hi = ahi.saturating_add(bhi);
                        if lo < 0 || hi > u64::MAX as i128 {
                            return Err(err(line, format!("WITNESS_FABRICATED: u64 add overflow [{lo}, {hi}] at PyVIR line {line}")));
                        }
                        Ok((VTy::U64, Some((lo, hi)), FSign::Any))
                    } else {
                        let (lo, hi) = bind_overflow_int("add", alo, ahi, blo, bhi, line, cur)?;
                        Ok((VTy::I64, Some((lo, hi)), FSign::Any))
                    }
                }
                "-" => {
                    if is_u64_op {
                        let lo = alo.saturating_sub(bhi);
                        let hi = ahi.saturating_sub(blo);
                        if lo < 0 || hi > u64::MAX as i128 {
                            return Err(err(line, format!("WITNESS_FABRICATED: u64 sub overflow [{lo}, {hi}] at PyVIR line {line}")));
                        }
                        Ok((VTy::U64, Some((lo, hi)), FSign::Any))
                    } else {
                        let (mut lo, mut hi) = bind_overflow_int("sub", alo, ahi, blo, bhi, line, cur)?;
                        if let (Some(Lin::VarPlus(a, oa)), Some(Lin::VarPlus(b, ob))) =
                            (extract_lin(lhs), extract_lin(rhs))
                        {
                            if let Some(d) = env.dbm.max_diff(&b, &a) {
                                lo = lo.max((-d).saturating_add(oa - ob));
                            }
                            if let Some(d) = env.dbm.max_diff(&a, &b) {
                                hi = hi.min(d.saturating_add(oa - ob));
                            }
                            if lo > hi {
                                lo = hi;
                            }
                        }
                        Ok((VTy::I64, Some((lo, hi)), FSign::Any))
                    }
                }
                "*" => {
                    if is_u64_op {
                        let lo = alo.saturating_mul(blo);
                        let hi = ahi.saturating_mul(bhi);
                        if alo < 0 || blo < 0 || hi > u64::MAX as i128 {
                            return Err(err(line, format!("WITNESS_FABRICATED: u64 mul overflow [{lo}, {hi}] at PyVIR line {line}")));
                        }
                        Ok((VTy::U64, Some((lo, hi)), FSign::Any))
                    } else {
                        let (mut lo, mut hi) = bind_overflow_int("mul", alo, ahi, blo, bhi, line, cur)?;
                        if lhs == rhs {
                            let a2 = alo.saturating_mul(alo);
                            let b2 = ahi.saturating_mul(ahi);
                            hi = a2.max(b2);
                            lo = if alo <= 0 && ahi >= 0 { 0 } else { a2.min(b2) };
                        }
                        Ok((VTy::I64, Some((lo, hi)), FSign::Any))
                    }
                }
                "/" | "//" | "%" => {
                    let rule = cur.pop("DIV_NONZERO_INT", line)?;
                    match rule {
                        CertRule::DivNonzeroInt { lo: c_lo, hi: c_hi, line: rln } => {
                            if blo < *c_lo || bhi > *c_hi {
                                return Err(err(
                                    *rln,
                                    format!(
                                        "WITNESS_FABRICATED: DIV_NONZERO_INT claims [{c_lo}, {c_hi}] at PyVIR line {line}, but actual divisor range is [{blo}, {bhi}]"
                                    ),
                                ));
                            }
                        }
                        other => {
                            return Err(err(
                                other.line(),
                                format!(
                                    "OBLIGATION_OMITTED: expected DIV_NONZERO_INT at PyVIR line {line}, found `{}`",
                                    other.kind_name()
                                ),
                            ));
                        }
                    }
                    let (lo, hi) = if op == "%" && blo > 0 {
                        (0, bhi - 1)
                    } else if alo >= 0 && blo > 0 {
                        (alo / bhi, ahi / blo)
                    } else if is_u64_op {
                        (0, u64::MAX as i128)
                    } else {
                        (i64::MIN as i128, i64::MAX as i128)
                    };
                    Ok((if is_u64_op { VTy::U64 } else { VTy::I64 }, Some((lo, hi)), FSign::Any))
                }
                "&" => {
                    let iv = if blo >= 0 && bhi >= 0 {
                        (0, bhi)
                    } else if alo >= 0 && ahi >= 0 {
                        (0, ahi)
                    } else if is_u64_op {
                        (0, u64::MAX as i128)
                    } else {
                        (i64::MIN as i128, i64::MAX as i128)
                    };
                    Ok((if is_u64_op { VTy::U64 } else { VTy::I64 }, Some(iv), FSign::Any))
                }
                "|" | "^" => {
                    if is_u64_op {
                        let m = ahi.max(bhi).max(0);
                        let pow2_mask = if m <= 0 {
                            0
                        } else {
                            let bits = 128 - m.leading_zeros();
                            if bits >= 64 { u64::MAX as i128 } else { (1i128 << bits) - 1 }
                        };
                        Ok((VTy::U64, Some((0, pow2_mask.min(u64::MAX as i128))), FSign::Any))
                    } else {
                        let lo = if alo >= 0 && blo >= 0 { 0 } else { i64::MIN as i128 };
                        let hi = if alo >= 0 && blo >= 0 {
                            let m = ahi.max(bhi);
                            let pow2_mask = if m <= 0 {
                                0
                            } else {
                                let bits = 128 - m.leading_zeros();
                                if bits >= 63 { i64::MAX as i128 } else { (1i128 << bits) - 1 }
                            };
                            pow2_mask.min(i64::MAX as i128)
                        } else {
                            i64::MAX as i128
                        };
                        Ok((VTy::I64, Some((lo, hi)), FSign::Any))
                    }
                }
                "<<" | ">>" => {
                    if blo < 0 || bhi > 63 {
                        return Err(err(
                            line,
                            format!(
                                "WITNESS_FABRICATED: shift amount [{blo}, {bhi}] outside safe [0, 63] at PyVIR line {line}"
                            ),
                        ));
                    }
                    if is_u64_op {
                        let iv = if op == ">>" && alo >= 0 {
                            (alo >> bhi.min(63), ahi >> blo.min(63))
                        } else if op == "<<" && alo >= 0 && bhi <= 63 {
                            if let Some(shi) = ahi.checked_shl(bhi as u32) {
                                if shi <= u64::MAX as i128 {
                                    (alo << (blo as u32), shi)
                                } else {
                                    (0, u64::MAX as i128)
                                }
                            } else {
                                (0, u64::MAX as i128)
                            }
                        } else {
                            (0, u64::MAX as i128)
                        };
                        Ok((VTy::U64, Some(iv), FSign::Any))
                    } else {
                        let iv = if op == ">>" && alo >= 0 {
                            (alo >> bhi.min(62), ahi >> blo.min(62))
                        } else if op == "<<" && alo >= 0 && bhi <= 62 {
                            if let Some(shi) = ahi.checked_shl(bhi as u32) {
                                if shi <= i64::MAX as i128 {
                                    (alo << (blo as u32), shi)
                                } else {
                                    (i64::MIN as i128, i64::MAX as i128)
                                }
                            } else {
                                (i64::MIN as i128, i64::MAX as i128)
                            }
                        } else {
                            (i64::MIN as i128, i64::MAX as i128)
                        };
                        Ok((VTy::I64, Some(iv), FSign::Any))
                    }
                }
                _ => Ok((VTy::I64, Some((i64::MIN as i128, i64::MAX as i128)), FSign::Any)),
            }
        }
        VExpr::Call { name, args } => match name.as_str() {
            "exp" if args.len() == 1 => {
                let (at, _, _) = audit_expr(env, &args[0], line, cur)?;
                Ok((if matches!(at, VTy::F32 | VTy::F16 | VTy::BF16) { VTy::F32 } else { VTy::F64 }, None, FSign::StrictPos))
            }
            "sqrt" if args.len() == 1 => {
                let (at, _, s) = audit_expr(env, &args[0], line, cur)?;
                let ft = if matches!(at, VTy::F32 | VTy::F16 | VTy::BF16) { VTy::F32 } else { VTy::F64 };
                match s {
                    FSign::StrictPos => Ok((ft, None, FSign::StrictPos)),
                    FSign::NonNeg => Ok((ft, None, FSign::NonNeg)),
                    _ => Err(err(
                        line,
                        format!(
                            "WITNESS_FABRICATED: `sqrt(...)` argument not proved non-negative at PyVIR line {line}"
                        ),
                    )),
                }
            }
            "log" if args.len() == 1 => {
                let (at, _, s) = audit_expr(env, &args[0], line, cur)?;
                let ft = if matches!(at, VTy::F32 | VTy::F16 | VTy::BF16) { VTy::F32 } else { VTy::F64 };
                let rule = cur.pop("LOG_DOMAIN_F64", line)?;
                match rule {
                    CertRule::LogDomainF64 { sign, line: rln } => {
                        if sign != "STRICT_POS" || s != FSign::StrictPos {
                            return Err(err(
                                *rln,
                                format!(
                                    "WITNESS_FABRICATED: LOG_DOMAIN_F64 claims `{sign}` at PyVIR line {line}, but argument sign is `{s:?}`"
                                ),
                            ));
                        }
                        Ok((ft, None, FSign::Any))
                    }
                    other => Err(err(
                        other.line(),
                        format!(
                            "OBLIGATION_OMITTED: expected LOG_DOMAIN_F64 at PyVIR line {line}, found `{}`",
                            other.kind_name()
                        ),
                    )),
                }
            }
            "tanh" if args.len() == 1 => {
                let (at, _, s) = audit_expr(env, &args[0], line, cur)?;
                let ft = if matches!(at, VTy::F32 | VTy::F16 | VTy::BF16) { VTy::F32 } else { VTy::F64 };
                Ok((ft, None, s))
            }
            "sin" | "cos" if args.len() == 1 => {
                let (at, _, _) = audit_expr(env, &args[0], line, cur)?;
                let ft = if matches!(at, VTy::F32 | VTy::F16 | VTy::BF16) { VTy::F32 } else { VTy::F64 };
                Ok((ft, None, FSign::Any))
            }
            "abs" if args.len() == 1 => {
                let (t, iv, _) = audit_expr(env, &args[0], line, cur)?;
                if t.is_float() {
                    Ok((if matches!(t, VTy::F16 | VTy::BF16) { VTy::F32 } else { t }, None, FSign::NonNeg))
                } else {
                    let (lo, hi) = iv.unwrap_or((i64::MIN as i128, i64::MAX as i128));
                    Ok((VTy::I64, Some((0, lo.abs().max(hi.abs()).min(i64::MAX as i128))), FSign::Any))
                }
            }
            "isfinite" | "isnan" | "isinf" if args.len() == 1 => {
                let _ = audit_expr(env, &args[0], line, cur)?;
                Ok((VTy::Bool, None, FSign::Any))
            }
            "f32_to_u32" if args.len() == 1 => {
                let _ = audit_expr(env, &args[0], line, cur)?;
                Ok((VTy::U32, Some((0, u32::MAX as i128)), FSign::Any))
            }
            "u32_to_f32" if args.len() == 1 => {
                let _ = audit_expr(env, &args[0], line, cur)?;
                Ok((VTy::F32, None, FSign::Any))
            }
            "fp8_e4m3_to_f32" if args.len() == 1 => {
                let _ = audit_expr(env, &args[0], line, cur)?;
                Ok((VTy::F32, None, FSign::Any))
            }
            "f64" | "float" | "f32" | "f16" | "bf16" if args.len() == 1 => {
                let (t, iv, fs) = audit_expr(env, &args[0], line, cur)?;
                let dst = match name.as_str() {
                    "f32" => VTy::F32,
                    "f16" => VTy::F16,
                    "bf16" => VTy::BF16,
                    _ => VTy::F64,
                };
                let is_narrow = matches!(dst, VTy::F16 | VTy::BF16);
                if t.is_float() {
                    let out_s = if is_narrow {
                        match fs {
                            FSign::StrictPos | FSign::NonNeg => FSign::NonNeg,
                            _ => FSign::Any,
                        }
                    } else {
                        fs
                    };
                    return Ok((dst, None, out_s));
                }
                let s = match iv {
                    Some((lo, _)) if lo > 0 && !is_narrow => FSign::StrictPos,
                    Some((lo, _)) if lo >= 0 => FSign::NonNeg,
                    Some((_, hi)) if hi < 0 && !is_narrow => FSign::StrictNeg,
                    _ => FSign::Any,
                };
                Ok((dst, None, s))
            }
            "i64" | "int" if args.len() == 1 => {
                let (_, iv, _) = audit_expr(env, &args[0], line, cur)?;
                Ok((VTy::I64, iv, FSign::Any))
            }
            "i32" if args.len() == 1 => {
                let (_, iv, _) = audit_expr(env, &args[0], line, cur)?;
                let clamped = match iv {
                    Some((lo, hi)) if lo >= i32::MIN as i128 && hi <= i32::MAX as i128 => (lo, hi),
                    _ => (i32::MIN as i128, i32::MAX as i128),
                };
                Ok((VTy::I32, Some(clamped), FSign::Any))
            }
            "i16" if args.len() == 1 => {
                let (_, iv, _) = audit_expr(env, &args[0], line, cur)?;
                let clamped = match iv {
                    Some((lo, hi)) if lo >= i16::MIN as i128 && hi <= i16::MAX as i128 => (lo, hi),
                    _ => (i16::MIN as i128, i16::MAX as i128),
                };
                Ok((VTy::I16, Some(clamped), FSign::Any))
            }
            "u16" if args.len() == 1 => {
                let (_, iv, _) = audit_expr(env, &args[0], line, cur)?;
                let clamped = match iv {
                    Some((lo, hi)) if lo >= 0 && hi <= u16::MAX as i128 => (lo, hi),
                    _ => (0, u16::MAX as i128),
                };
                Ok((VTy::U16, Some(clamped), FSign::Any))
            }
            "u32" if args.len() == 1 => {
                let _ = audit_expr(env, &args[0], line, cur)?;
                Ok((VTy::I64, Some((0, 0xFFFF_FFFF)), FSign::Any))
            }
            "u64" if args.len() == 1 => {
                let (_, iv, _) = audit_expr(env, &args[0], line, cur)?;
                let clamped = match iv {
                    Some((lo, hi)) if lo >= 0 && hi <= u64::MAX as i128 => (lo, hi),
                    _ => (0, u64::MAX as i128),
                };
                Ok((VTy::U64, Some(clamped), FSign::Any))
            }
            "ushr" if args.len() == 2 => {
                let _ = audit_expr(env, &args[0], line, cur)?;
                let (_, siv, _) = audit_expr(env, &args[1], line, cur)?;
                let (slo, shi) = siv.unwrap_or((i64::MIN as i128, i64::MAX as i128));
                if slo < 0 || shi > 63 {
                    return Err(err(
                        line,
                        format!("WITNESS_FABRICATED: ushr shift [{slo}, {shi}] outside [0, 63] at PyVIR line {line}"),
                    ));
                }
                let hi = if slo >= 1 {
                    ((1u128 << (64 - slo.min(63) as u32)) - 1) as i128
                } else {
                    i64::MAX as i128
                };
                Ok((VTy::I64, Some((0, hi.min(i64::MAX as i128))), FSign::Any))
            }
            "popcount" | "ctz" if args.len() == 1 => {
                let _ = audit_expr(env, &args[0], line, cur)?;
                Ok((VTy::I64, Some((0, 64)), FSign::Any))
            }
            "bitrev" if args.len() == 2 => {
                let _ = audit_expr(env, &args[0], line, cur)?;
                let Some(nb) = const_int(&args[1]) else {
                    return Err(err(line, "WITNESS_FABRICATED: bitrev nbits must be constant"));
                };
                if !(1..=16).contains(&nb) {
                    return Err(err(line, format!("WITNESS_FABRICATED: bitrev nbits={nb} outside 1..=16")));
                }
                Ok((VTy::I64, Some((0, (1i128 << nb) - 1)), FSign::Any))
            }
            "i8" if args.len() == 1 => {
                let (_, iv, _) = audit_expr(env, &args[0], line, cur)?;
                let clamped = match iv {
                    Some((lo, hi)) if lo >= -128 && hi <= 127 => (lo, hi),
                    _ => (-128, 127),
                };
                Ok((VTy::I8, Some(clamped), FSign::Any))
            }
            "u8" if args.len() == 1 => {
                let _ = audit_expr(env, &args[0], line, cur)?;
                Ok((VTy::U8, Some((0, 255)), FSign::Any))
            }
            "min" | "max" if args.len() == 2 => {
                let (lt, li, lfs) = audit_expr(env, &args[0], line, cur)?;
                let (rt, ri, rfs) = audit_expr(env, &args[1], line, cur)?;
                if lt.is_float() || rt.is_float() {
                    let ft = float_binop_vty(lt, rt, &args[0], &args[1]);
                    let fsign = if name == "max" {
                        match (lfs, rfs) {
                            (FSign::StrictPos, _) | (_, FSign::StrictPos) => FSign::StrictPos,
                            (FSign::NonNeg, _) | (_, FSign::NonNeg) => FSign::NonNeg,
                            _ => lfs.join(rfs),
                        }
                    } else {
                        lfs.join(rfs)
                    };
                    return Ok((ft, None, fsign));
                }
                let (alo, ahi) = li.unwrap_or((i64::MIN as i128, i64::MAX as i128));
                let (blo, bhi) = ri.unwrap_or((i64::MIN as i128, i64::MAX as i128));
                let pair = if name == "min" {
                    (alo.min(blo), ahi.min(bhi))
                } else {
                    (alo.max(blo), ahi.max(bhi))
                };
                Ok((VTy::I64, Some(pair), FSign::Any))
            }
            other => Err(err(line, format!("unsupported builtin call `{other}` in PyVIR"))),
        },
    }
}

fn bind_bounds(
    env: &AuditEnv,
    buf: &str,
    index: &VExpr,
    line: usize,
    cur: &mut RuleCursor<'_>,
) -> Result<(), CheckError> {
    let (_, idx_iv, _) = audit_expr(env, index, line, cur)?;
    let len_node = format!("len_{buf}");
    let (act_len_lo, _) = env.dbm.interval(&len_node);

    let rule = cur.pop(&format!("BOUNDS_* {buf}"), line)?;
    match rule {
        CertRule::BoundsInt { buf: rbuf, lo, hi, len_min, line: rln } => {
            if rbuf != buf {
                return Err(err(
                    *rln,
                    format!(
                        "WITNESS_MISMATCH: expected bounds proof for `{buf}` at PyVIR line {line}, found BOUNDS_INT `{rbuf}`"
                    ),
                ));
            }
            let (act_lo, act_hi) = idx_iv.unwrap_or((i64::MIN as i128, i64::MAX as i128));
            if act_lo < *lo || act_hi > *hi || *len_min > act_len_lo {
                return Err(err(
                    *rln,
                    format!(
                        "WITNESS_FABRICATED: BOUNDS_INT `{buf}` claims idx=[{lo},{hi}], len_min={len_min}, but PyVIR line {line} has idx=[{act_lo},{act_hi}], len_min={act_len_lo}"
                    ),
                ));
            }
            Ok(())
        }
        CertRule::BoundsRel { buf: rbuf, idx_lo, off, upper_slack, line: rln } => {
            if rbuf != buf {
                return Err(err(
                    *rln,
                    format!(
                        "WITNESS_MISMATCH: expected bounds proof for `{buf}` at PyVIR line {line}, found BOUNDS_REL `{rbuf}`"
                    ),
                ));
            }
            let claimed_lo = idx_lo.saturating_add(*off);
            let entailed = match extract_lin(index) {
                Some(Lin::VarPlus(v, act_off)) => {
                    let (v_lo, _) = env.dbm.interval(&v);
                    let act_lo = v_lo.saturating_add(act_off);
                    let act_slack = env.dbm.max_diff(&v, &len_node).map(|d| -(d + act_off));
                    act_lo >= claimed_lo && act_slack.map(|s| s >= *upper_slack).unwrap_or(false)
                }
                Some(Lin::VarPlusVar(a, b, act_off)) => {
                    let (alo, _) = env.dbm.interval(&a);
                    let (blo, _) = env.dbm.interval(&b);
                    let act_lo = alo.saturating_add(blo).saturating_add(act_off);
                    if act_lo < claimed_lo {
                        false
                    } else {
                        let mut ok = false;
                        for (sa, sb, slim) in &env.dbm.sum_le {
                            let ls_opt = if slim == &len_node {
                                Some(0)
                            } else {
                                env.dbm.max_diff(slim, &len_node)
                            };
                            if let Some(ls) = ls_opt {
                                let pd_opt = if a == *sa {
                                    env.dbm.max_diff(&b, sb)
                                } else if b == *sa {
                                    env.dbm.max_diff(&a, sb)
                                } else if a == *sb {
                                    env.dbm.max_diff(&b, sa)
                                } else if b == *sb {
                                    env.dbm.max_diff(&a, sa)
                                } else {
                                    None
                                };
                                if let Some(pd) = pd_opt {
                                    let act_slack = -(ls + pd + act_off);
                                    if act_slack >= *upper_slack {
                                        ok = true;
                                        break;
                                    }
                                }
                            }
                        }
                        ok
                    }
                }
                _ => false,
            };
            if !entailed {
                return Err(err(
                    *rln,
                    format!(
                        "WITNESS_FABRICATED: BOUNDS_REL `{buf}` (idx_lo={idx_lo}, off={off}, slack={upper_slack}) is NOT entailed by PyVIR line {line}"
                    ),
                ));
            }
            Ok(())
        }
        CertRule::Bounds2D {
            buf: rbuf,
            row_lo,
            row_slack,
            col_lo,
            col_slack,
            stride_min,
            line: rln,
        } => {
            if rbuf != buf {
                return Err(err(
                    *rln,
                    format!(
                        "WITNESS_MISMATCH: expected bounds proof for `{buf}` at PyVIR line {line}, found BOUNDS_2D `{rbuf}`"
                    ),
                ));
            }
            let entailed = (*row_lo >= 0
                && *row_slack >= 1
                && *col_lo >= 0
                && *col_slack >= 1
                && *stride_min >= 1)
                && ((|| {
                    let (m_lhs, m_rhs, c_var) =
                        extract_2d_index_resolved(index, &env.expr_defs)?;
                    let mut shape_candidates: Vec<(String, String)> = Vec::new();
                    if let Some((rv, cv)) = env.shapes_2d.get(buf) {
                        shape_candidates.push((rv.clone(), cv.clone()));
                    }
                    for (lhs, rhs, fac) in &env.dbm.mul_ge {
                        if let MulFactor::Var(fv) = fac {
                            if lhs == &len_node
                                || env.dbm.max_diff(lhs, &len_node).is_some_and(|d| d <= 0)
                            {
                                shape_candidates.push((rhs.clone(), fv.clone()));
                            }
                        }
                    }
                    for (lhs, rhs, fac, is_eq) in &env.dbm.mul_le {
                        if *is_eq {
                            if let MulFactor::Var(fv) = fac {
                                if lhs == &len_node
                                    || env.dbm.max_diff(lhs, &len_node).is_some_and(|d| d <= 0)
                                {
                                    shape_candidates.push((rhs.clone(), fv.clone()));
                                    if fv != rhs {
                                        shape_candidates.push((fv.clone(), rhs.clone()));
                                    }
                                }
                            }
                        }
                    }
                    let (act_c_lo, _) = env.dbm.interval(&c_var);
                    for (rows_v, cols_v) in &shape_candidates {
                        let r_var = if m_rhs == *cols_v {
                            &m_lhs
                        } else if m_lhs == *cols_v {
                            &m_rhs
                        } else {
                            continue;
                        };
                        let (act_r_lo, _) = env.dbm.interval(r_var);
                        let (act_s_lo, _) = env.dbm.interval(cols_v);
                        let Some(rd) = env.dbm.max_diff(r_var, rows_v) else {
                            continue;
                        };
                        let Some(cd) = env.dbm.max_diff(&c_var, cols_v) else {
                            continue;
                        };
                        let act_r_slack = -rd;
                        let act_c_slack = -cd;
                        if act_r_lo >= *row_lo
                            && act_r_slack >= *row_slack
                            && act_c_lo >= *col_lo
                            && act_c_slack >= *col_slack
                            && act_s_lo >= *stride_min
                        {
                            return Some(());
                        }
                    }
                    None
                })()
                .is_some()
                || (|| {
                    let (r_var, stride_k, off_c) =
                        extract_const_stride_index_resolved(index, &env.expr_defs)?;
                    if stride_k < 1 || off_c < 0 || off_c >= stride_k {
                        return None;
                    }
                    let mut rows_candidates: Vec<String> = Vec::new();
                    for (lhs, rhs, fac) in &env.dbm.mul_ge {
                        if let MulFactor::Const(c) = fac {
                            if *c == stride_k
                                && (lhs == &len_node
                                    || env.dbm.max_diff(lhs, &len_node).is_some_and(|d| d <= 0))
                            {
                                rows_candidates.push(rhs.clone());
                            }
                        }
                    }
                    for (lhs, rhs, fac, is_eq) in &env.dbm.mul_le {
                        if *is_eq {
                            if let MulFactor::Const(c) = fac {
                                if *c == stride_k
                                    && (lhs == &len_node
                                        || env.dbm.max_diff(lhs, &len_node).is_some_and(|d| d <= 0))
                                {
                                    rows_candidates.push(rhs.clone());
                                }
                            }
                        }
                    }
                    let (act_r_lo, _) = env.dbm.interval(&r_var);
                    let act_c_lo = off_c;
                    let act_c_slack = stride_k - off_c;
                    for rows_v in &rows_candidates {
                        let Some(rd) = env.dbm.max_diff(&r_var, rows_v) else {
                            continue;
                        };
                        let act_r_slack = -rd;
                        if act_r_lo >= *row_lo
                            && act_r_slack >= *row_slack
                            && act_c_lo >= *col_lo
                            && act_c_slack >= *col_slack
                            && stride_k >= *stride_min
                        {
                            return Some(());
                        }
                    }
                    None
                })()
                .is_some());
            if !entailed {
                return Err(err(
                    *rln,
                    format!(
                        "WITNESS_FABRICATED: BOUNDS_2D `{buf}` is NOT entailed by PyVIR shape_2d/indices at line {line}"
                    ),
                ));
            }
            Ok(())
        }
        CertRule::BoundsSmt { buf: rbuf, vc_sha256, line: rln } => {
            if rbuf != buf {
                return Err(err(
                    *rln,
                    format!(
                        "WITNESS_MISMATCH: expected bounds proof for `{buf}` at PyVIR line {line}, found BOUNDS_SMT `{rbuf}`"
                    ),
                ));
            }
            let Some(act_vc) = build_bounds_smt_vc_audit(env, buf, index) else {
                return Err(err(
                    *rln,
                    format!(
                        "WITNESS_FABRICATED: cannot reconstruct SMT bounds VC for `{buf}` at PyVIR line {line}"
                    ),
                ));
            };
            let act_sha = sha256_hex(act_vc.as_bytes());
            if act_sha != *vc_sha256 {
                return Err(err(
                    *rln,
                    format!(
                        "WITNESS_FABRICATED: BOUNDS_SMT `{buf}` VC_SHA256 mismatch at PyVIR line {line} (cert={vc_sha256}, actual={act_sha})"
                    ),
                ));
            }
            if !run_z3_unsat_audit(&act_vc) {
                return Err(err(
                    *rln,
                    format!(
                        "WITNESS_FABRICATED: BOUNDS_SMT `{buf}` VC at PyVIR line {line} NOT proved unsat by independent Z3"
                    ),
                ));
            }
            Ok(())
        }
        other => Err(err(
            other.line(),
            format!(
                "OBLIGATION_OMITTED: expected BOUNDS_* for `{buf}` at PyVIR line {line}, found `{}`",
                other.kind_name()
            ),
        )),
    }
}

fn bind_bounds_2d_native(
    env: &AuditEnv,
    buf: &str,
    row: &VExpr,
    col: &VExpr,
    line: usize,
    cur: &mut RuleCursor<'_>,
) -> Result<(), CheckError> {
    let (_, row_iv, _) = audit_expr(env, row, line, cur)?;
    let (_, col_iv, _) = audit_expr(env, col, line, cur)?;
    let rows_node = format!("rows_{buf}");
    let cols_node = format!("cols_{buf}");

    let prove_dim = |expr: &VExpr, iv: Option<(i128, i128)>, dim_node: &str| -> Option<(i128, i128)> {
        let (dim_lo, _) = env.dbm.interval(dim_node);
        if let Some((lo, hi)) = iv {
            if lo >= 0 && lo <= hi && hi < dim_lo {
                return Some((lo, dim_lo - hi));
            }
        }
        if let Some(lin) = extract_lin(expr) {
            match lin {
                Lin::VarPlus(v, off) => {
                    let (v_lo, _) = env.dbm.interval(&v);
                    if let Some(d) = env.dbm.max_diff(&v, dim_node) {
                        let lo = v_lo.saturating_add(off);
                        let slack = -(d + off);
                        if lo >= 0 && slack >= 1 {
                            return Some((lo, slack));
                        }
                    }
                }
                Lin::VarPlusVar(a, b, off) => {
                    let (a_lo, _) = env.dbm.interval(&a);
                    let (b_lo, _) = env.dbm.interval(&b);
                    let lo = a_lo.saturating_add(b_lo).saturating_add(off);
                    if lo >= 0 {
                        for (sa, sb, slim) in &env.dbm.sum_le {
                            let lim_slack = if slim == dim_node {
                                Some(0)
                            } else {
                                env.dbm.max_diff(slim, dim_node)
                            };
                            if let Some(ls) = lim_slack {
                                let pair_d = if let (Some(d1), Some(d2)) =
                                    (env.dbm.max_diff(&a, sa), env.dbm.max_diff(&b, sb))
                                {
                                    Some(d1 + d2)
                                } else if let (Some(d1), Some(d2)) =
                                    (env.dbm.max_diff(&a, sb), env.dbm.max_diff(&b, sa))
                                {
                                    Some(d1 + d2)
                                } else {
                                    None
                                };
                                if let Some(pd) = pair_d {
                                    let slack = -(ls + pd + off);
                                    if slack >= 1 {
                                        return Some((lo, slack));
                                    }
                                }
                            }
                        }
                    }
                }
                Lin::Const(_) => {}
            }
        }
        None
    };

    let rule = cur.pop(&format!("BOUNDS_2D {buf}"), line)?;
    match rule {
        CertRule::Bounds2D {
            buf: rbuf,
            row_lo,
            row_slack,
            col_lo,
            col_slack,
            stride_min,
            line: rln,
        } => {
            if rbuf != buf {
                return Err(err(
                    *rln,
                    format!(
                        "WITNESS_MISMATCH: expected BOUNDS_2D for `{buf}` at PyVIR line {line}, found BOUNDS_2D `{rbuf}`"
                    ),
                ));
            }
            let Some((act_r_lo, act_r_slack)) = prove_dim(row, row_iv, &rows_node) else {
                return Err(err(
                    *rln,
                    format!(
                        "WITNESS_FABRICATED: BOUNDS_2D `{buf}` row index at PyVIR line {line} is NOT proved in [0, rows({buf}))"
                    ),
                ));
            };
            let Some((act_c_lo, act_c_slack)) = prove_dim(col, col_iv, &cols_node) else {
                return Err(err(
                    *rln,
                    format!(
                        "WITNESS_FABRICATED: BOUNDS_2D `{buf}` col index at PyVIR line {line} is NOT proved in [0, cols({buf}))"
                    ),
                ));
            };
            let (act_cols_lo, _) = env.dbm.interval(&cols_node);
            let act_stride = act_cols_lo.max(1);
            if act_r_lo < *row_lo
                || act_r_slack < *row_slack
                || act_c_lo < *col_lo
                || act_c_slack < *col_slack
                || act_stride < *stride_min
            {
                return Err(err(
                    *rln,
                    format!(
                        "WITNESS_FABRICATED: BOUNDS_2D `{buf}` witness exceeds derived bounds at PyVIR line {line}"
                    ),
                ));
            }
            Ok(())
        }
        other => Err(err(
            other.line(),
            format!(
                "OBLIGATION_OMITTED: expected BOUNDS_2D for `{buf}` at PyVIR line {line}, found `{}`",
                other.kind_name()
            ),
        )),
    }
}

fn bind_bounds_3d_native(
    env: &AuditEnv,
    buf: &str,
    i0: &VExpr,
    i1: &VExpr,
    i2: &VExpr,
    line: usize,
    cur: &mut RuleCursor<'_>,
) -> Result<(), CheckError> {
    let (_, iv0, _) = audit_expr(env, i0, line, cur)?;
    let (_, iv1, _) = audit_expr(env, i1, line, cur)?;
    let (_, iv2, _) = audit_expr(env, i2, line, cur)?;

    let prove_dim = |expr: &VExpr, iv: Option<(i128, i128)>, dim_node: &str| -> Option<(i128, i128)> {
        let (dim_lo, _) = env.dbm.interval(dim_node);
        if let Some((lo, hi)) = iv {
            if lo >= 0 && lo <= hi && hi < dim_lo {
                return Some((lo, dim_lo - hi));
            }
        }
        if let Some(lin) = extract_lin(expr) {
            match lin {
                Lin::VarPlus(v, off) => {
                    let (v_lo, _) = env.dbm.interval(&v);
                    if let Some(d) = env.dbm.max_diff(&v, dim_node) {
                        let lo = v_lo.saturating_add(off);
                        let slack = -(d + off);
                        if lo >= 0 && slack >= 1 {
                            return Some((lo, slack));
                        }
                    }
                }
                Lin::VarPlusVar(a, b, off) => {
                    let (a_lo, _) = env.dbm.interval(&a);
                    let (b_lo, _) = env.dbm.interval(&b);
                    let lo = a_lo.saturating_add(b_lo).saturating_add(off);
                    if lo >= 0 {
                        for (sa, sb, slim) in &env.dbm.sum_le {
                            let lim_slack = if slim == dim_node {
                                Some(0)
                            } else {
                                env.dbm.max_diff(slim, dim_node)
                            };
                            if let Some(ls) = lim_slack {
                                let pair_d = if let (Some(d1), Some(d2)) =
                                    (env.dbm.max_diff(&a, sa), env.dbm.max_diff(&b, sb))
                                {
                                    Some(d1 + d2)
                                } else if let (Some(d1), Some(d2)) =
                                    (env.dbm.max_diff(&a, sb), env.dbm.max_diff(&b, sa))
                                {
                                    Some(d1 + d2)
                                } else {
                                    None
                                };
                                if let Some(pd) = pair_d {
                                    let slack = -(ls + pd + off);
                                    if slack >= 1 {
                                        return Some((lo, slack));
                                    }
                                }
                            }
                        }
                    }
                }
                Lin::Const(_) => {}
            }
        }
        None
    };

    let rule = cur.pop(&format!("BOUNDS_3D {buf}"), line)?;
    match rule {
        CertRule::Bounds3D {
            buf: rbuf,
            d0_lo,
            d0_slack,
            d1_lo,
            d1_slack,
            d2_lo,
            d2_slack,
            line: rln,
        } => {
            if rbuf != buf {
                return Err(err(
                    *rln,
                    format!(
                        "WITNESS_MISMATCH: expected BOUNDS_3D for `{buf}` at PyVIR line {line}, found BOUNDS_3D `{rbuf}`"
                    ),
                ));
            }
            let Some((a0_lo, a0_sl)) = prove_dim(i0, iv0, &format!("dim0_{buf}")) else {
                return Err(err(*rln, format!("WITNESS_FABRICATED: BOUNDS_3D `{buf}` dim0 not proved at line {line}")));
            };
            let Some((a1_lo, a1_sl)) = prove_dim(i1, iv1, &format!("dim1_{buf}")) else {
                return Err(err(*rln, format!("WITNESS_FABRICATED: BOUNDS_3D `{buf}` dim1 not proved at line {line}")));
            };
            let Some((a2_lo, a2_sl)) = prove_dim(i2, iv2, &format!("dim2_{buf}")) else {
                return Err(err(*rln, format!("WITNESS_FABRICATED: BOUNDS_3D `{buf}` dim2 not proved at line {line}")));
            };
            if a0_lo < *d0_lo
                || a0_sl < *d0_slack
                || a1_lo < *d1_lo
                || a1_sl < *d1_slack
                || a2_lo < *d2_lo
                || a2_sl < *d2_slack
            {
                return Err(err(
                    *rln,
                    format!("WITNESS_FABRICATED: BOUNDS_3D `{buf}` witness exceeds derived bounds at line {line}"),
                ));
            }
            Ok(())
        }
        other => Err(err(
            other.line(),
            format!(
                "OBLIGATION_OMITTED: expected BOUNDS_3D for `{buf}` at PyVIR line {line}, found `{}`",
                other.kind_name()
            ),
        )),
    }
}

fn bind_overflow_int(
    expected_op: &str,
    act_a_lo: i128,
    act_a_hi: i128,
    act_b_lo: i128,
    act_b_hi: i128,
    line: usize,
    cur: &mut RuleCursor<'_>,
) -> Result<(i128, i128), CheckError> {
    let rule = cur.pop(&format!("OVERFLOW_INT {expected_op}"), line)?;
    match rule {
        CertRule::OverflowInt { op, a_lo, a_hi, b_lo, b_hi, t_lo, t_hi, line: rln } => {
            if op != expected_op {
                return Err(err(
                    *rln,
                    format!(
                        "WITNESS_MISMATCH: expected OVERFLOW_INT `{expected_op}` at PyVIR line {line}, found `{op}`"
                    ),
                ));
            }
            if act_a_lo < *a_lo
                || act_a_hi > *a_hi
                || act_b_lo < *b_lo
                || act_b_hi > *b_hi
                || *t_lo < i64::MIN as i128
                || *t_hi > i64::MAX as i128
            {
                return Err(err(
                    *rln,
                    format!(
                        "WITNESS_FABRICATED: OVERFLOW_INT `{op}` claims A=[{a_lo},{a_hi}] B=[{b_lo},{b_hi}] at PyVIR line {line}, but derived operands are A=[{act_a_lo},{act_a_hi}] B=[{act_b_lo},{act_b_hi}]"
                    ),
                ));
            }
            let (rlo, rhi) = match expected_op {
                "add" => (act_a_lo.saturating_add(act_b_lo), act_a_hi.saturating_add(act_b_hi)),
                "sub" => (act_a_lo.saturating_sub(act_b_hi), act_a_hi.saturating_sub(act_b_lo)),
                "mul" => {
                    let p1 = act_a_lo.saturating_mul(act_b_lo);
                    let p2 = act_a_lo.saturating_mul(act_b_hi);
                    let p3 = act_a_hi.saturating_mul(act_b_lo);
                    let p4 = act_a_hi.saturating_mul(act_b_hi);
                    (p1.min(p2).min(p3).min(p4), p1.max(p2).max(p3).max(p4))
                }
                _ => (i64::MIN as i128, i64::MAX as i128),
            };
            Ok((rlo, rhi))
        }
        other => Err(err(
            other.line(),
            format!(
                "OBLIGATION_OMITTED: expected OVERFLOW_INT `{expected_op}` at PyVIR line {line}, found `{}`",
                other.kind_name()
            ),
        )),
    }
}

fn default_velem_int_bounds(ety: VElem) -> Option<(i128, i128)> {
    match ety {
        VElem::U8 => Some((0, 255)),
        VElem::I8 => Some((-128, 127)),
        VElem::U16 => Some((0, u16::MAX as i128)),
        VElem::I16 => Some((i16::MIN as i128, i16::MAX as i128)),
        VElem::U32 => Some((0, u32::MAX as i128)),
        VElem::I32 => Some((i32::MIN as i128, i32::MAX as i128)),
        VElem::U64 => Some((0, u64::MAX as i128)),
        VElem::I64 | VElem::F64 | VElem::F32 | VElem::F16 | VElem::BF16 | VElem::Bool => None,
    }
}

fn velem_read_result(env: &AuditEnv, buf: &str, ety: VElem) -> (VTy, Option<(i128, i128)>, FSign) {
    match ety {
        VElem::F64 => (VTy::F64, None, FSign::Any),
        VElem::F32 => (VTy::F32, None, FSign::Any),
        VElem::F16 => (VTy::F16, None, FSign::Any),
        VElem::BF16 => (VTy::BF16, None, FSign::Any),
        VElem::Bool => (VTy::Bool, None, FSign::Any),
        VElem::I8 => {
            let b = env.elem_bounds.get(buf).copied().unwrap_or((-128, 127));
            (VTy::I8, Some((b.0.max(-128), b.1.min(127))), FSign::Any)
        }
        VElem::U8 => {
            let b = env.elem_bounds.get(buf).copied().unwrap_or((0, 255));
            (VTy::U8, Some((b.0.max(0), b.1.min(255))), FSign::Any)
        }
        VElem::I16 => {
            let b = env
                .elem_bounds
                .get(buf)
                .copied()
                .unwrap_or((i16::MIN as i128, i16::MAX as i128));
            (VTy::I16, Some((b.0.max(i16::MIN as i128), b.1.min(i16::MAX as i128))), FSign::Any)
        }
        VElem::U16 => {
            let b = env.elem_bounds.get(buf).copied().unwrap_or((0, u16::MAX as i128));
            (VTy::U16, Some((b.0.max(0), b.1.min(u16::MAX as i128))), FSign::Any)
        }
        VElem::I32 => {
            let b = env
                .elem_bounds
                .get(buf)
                .copied()
                .unwrap_or((i32::MIN as i128, i32::MAX as i128));
            (VTy::I32, Some(b), FSign::Any)
        }
        VElem::U32 => {
            let b = env.elem_bounds.get(buf).copied().unwrap_or((0, u32::MAX as i128));
            (VTy::U32, Some((b.0.max(0), b.1.min(u32::MAX as i128))), FSign::Any)
        }
        VElem::I64 => {
            let b = env
                .elem_bounds
                .get(buf)
                .copied()
                .unwrap_or((i64::MIN as i128, i64::MAX as i128));
            (VTy::I64, Some(b), FSign::Any)
        }
        VElem::U64 => {
            let b = env.elem_bounds.get(buf).copied().unwrap_or((0, u64::MAX as i128));
            (VTy::U64, Some((b.0.max(0), b.1.min(u64::MAX as i128))), FSign::Any)
        }
    }
}

fn is_vexpr_finite(env: &AuditEnv, expr: &VExpr) -> bool {
    match expr {
        VExpr::Int(_) | VExpr::Bool(_) => true,
        VExpr::Float(v) => v.is_finite(),
        VExpr::Len(_)
        | VExpr::Rows(_)
        | VExpr::Cols(_)
        | VExpr::Dim0(_)
        | VExpr::Dim1(_)
        | VExpr::Dim2(_) => true,
        VExpr::Var(v) => {
            env.types.get(v).map(|t| t.is_int() || *t == VTy::Bool).unwrap_or(false)
                || env.finite_vars.contains(v)
        }
        VExpr::Index { buf, .. } | VExpr::Index2D { buf, .. } | VExpr::Index3D { buf, .. } => {
            env.types
                .get(buf)
                .and_then(|t| t.elem())
                .map(|e| {
                    matches!(
                        e,
                        VElem::I64
                            | VElem::I32
                            | VElem::I16
                            | VElem::I8
                            | VElem::U64
                            | VElem::U32
                            | VElem::U16
                            | VElem::U8
                            | VElem::Bool
                    )
                })
                .unwrap_or(false)
                || env.finite_vars.contains(buf)
        }
        VExpr::UnaryNeg(inner) | VExpr::UnaryNot(inner) => is_vexpr_finite(env, inner),
        VExpr::BinOp { lhs, rhs, .. } => is_vexpr_finite(env, lhs) && is_vexpr_finite(env, rhs),
        VExpr::Call { name, args } => match name.as_str() {
            "exp" => {
                args.len() == 1
                    && is_vexpr_finite(env, &args[0])
                    && vexpr_float_upper(env, &args[0]).map(|u| u <= 80.0).unwrap_or(false)
            }
            "u32_to_f32" => false,
            "isfinite" | "isnan" | "isinf" => true,
            _ => args.iter().all(|a| is_vexpr_finite(env, a)),
        },
    }
}

fn vexpr_float_sign_quick(env: &AuditEnv, expr: &VExpr) -> FSign {
    match expr {
        VExpr::Float(v) => {
            if *v > 0.0 { FSign::StrictPos } else if *v == 0.0 { FSign::NonNeg } else if *v < 0.0 { FSign::StrictNeg } else { FSign::Any }
        }
        VExpr::Var(v) => env.f64_signs.get(v).copied().unwrap_or(FSign::Any),
        VExpr::BinOp { op, lhs, rhs } if op == "*" => {
            match (vexpr_float_sign_quick(env, lhs), vexpr_float_sign_quick(env, rhs)) {
                (FSign::StrictPos, FSign::StrictPos) => FSign::StrictPos,
                (FSign::NonNeg | FSign::StrictPos, FSign::NonNeg | FSign::StrictPos) => FSign::NonNeg,
                _ => FSign::Any,
            }
        }
        VExpr::BinOp { op, lhs, rhs } if op == "+" => {
            match (vexpr_float_sign_quick(env, lhs), vexpr_float_sign_quick(env, rhs)) {
                (FSign::StrictPos, FSign::NonNeg | FSign::StrictPos)
                | (FSign::NonNeg, FSign::StrictPos) => FSign::StrictPos,
                (FSign::NonNeg, FSign::NonNeg) => FSign::NonNeg,
                _ => FSign::Any,
            }
        }
        VExpr::Call { name, args } if matches!(name.as_str(), "abs" | "sqrt") && args.len() == 1 => FSign::NonNeg,
        VExpr::Call { name, args } if matches!(name.as_str(), "f32" | "f64") && args.len() == 1 => {
            vexpr_float_sign_quick(env, &args[0])
        }
        _ => FSign::Any,
    }
}

fn vexpr_float_upper(env: &AuditEnv, expr: &VExpr) -> Option<f64> {
    match expr {
        VExpr::Float(v) if v.is_finite() => Some(*v),
        VExpr::Int(v) => Some(*v as f64),
        VExpr::Var(v) => {
            if let Some(&u) = env.float_upper.get(v) {
                Some(u)
            } else if matches!(env.f64_signs.get(v), Some(FSign::StrictNeg)) {
                Some(0.0)
            } else {
                None
            }
        }
        VExpr::UnaryNeg(inner) => {
            if let Some(c) = const_float(inner) {
                if c.is_finite() { return Some(-c); }
            }
            if matches!(vexpr_float_sign_quick(env, inner), FSign::NonNeg | FSign::StrictPos) {
                Some(0.0)
            } else {
                None
            }
        }
        VExpr::BinOp { op, lhs, rhs } if op == "-" => {
            if let (VExpr::Var(a), VExpr::Var(b)) = (lhs.as_ref(), rhs.as_ref()) {
                if a == b || env.float_le_pairs.contains(&(a.clone(), b.clone())) {
                    return Some(0.0);
                }
            }
            None
        }
        VExpr::Call { name, args } if name == "min" && args.len() == 2 => {
            match (vexpr_float_upper(env, &args[0]), vexpr_float_upper(env, &args[1])) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            }
        }
        VExpr::Call { name, args } if matches!(name.as_str(), "f32" | "f64") && args.len() == 1 => {
            vexpr_float_upper(env, &args[0])
        }
        _ => None,
    }
}

fn bind_ensured_buf_finite(
    ensures: &[(VExpr, usize)],
    env: &AuditEnv,
    buf: &str,
    value: &VExpr,
    line: usize,
    cur: &mut RuleCursor<'_>,
) -> Result<(), CheckError> {
    let needs_finite = ensures.iter().any(|(ens, _)| {
        matches!(
            ens,
            VExpr::Call { name, args }
                if name == "finite"
                    && args.len() == 1
                    && matches!(&args[0], VExpr::Var(v) if v == buf)
        )
    });
    if !needs_finite {
        return Ok(());
    }
    if !is_vexpr_finite(env, value) {
        return Err(err(
            line,
            format!("WITNESS_FABRICATED: write to `{buf}` at PyVIR line {line} not proved finite for `ensures(finite({buf}))`"),
        ));
    }
    let rule = cur.pop("FP_FINITE", line)?;
    match rule {
        CertRule::FpFinite { .. } => Ok(()),
        other => Err(err(
            other.line(),
            format!(
                "OBLIGATION_OMITTED: expected FP_FINITE for write to `{buf}` at PyVIR line {line}, found `{}`",
                other.kind_name()
            ),
        )),
    }
}

fn bind_ensures(
    ensures: &[(VExpr, usize)],
    env: &AuditEnv,
    target_var: Option<&str>,
    ret_expr: Option<&VExpr>,
    rty: VTy,
    r_iv: Option<(i128, i128)>,
    r_fs: FSign,
    rfin: bool,
    line: usize,
    cur: &mut RuleCursor<'_>,
) -> Result<(), CheckError> {
    let matches_target = |v: &str| match target_var {
        None => v == "result" || v == "ret",
        Some(t) => v == t,
    };
    for (ens, _) in ensures {
        if let VExpr::Call { name, args } = ens {
            if name == "finite"
                && args.len() == 1
                && matches!(&args[0], VExpr::Var(v) if matches_target(v))
            {
                let rule = cur.pop("FP_FINITE", line)?;
                match rule {
                    CertRule::FpFinite { line: rln, .. } => {
                        if !rfin {
                            return Err(err(
                                *rln,
                                format!("WITNESS_FABRICATED: FP_FINITE claimed at PyVIR line {line}, but return value is not proved finite"),
                            ));
                        }
                    }
                    other => {
                        return Err(err(
                            other.line(),
                            format!(
                                "OBLIGATION_OMITTED: expected FP_FINITE at PyVIR line {line}, found `{}`",
                                other.kind_name()
                            ),
                        ));
                    }
                }
                continue;
            }
        }
        if let VExpr::BinOp { op, lhs, rhs } = ens {
            if matches!(lhs.as_ref(), VExpr::Var(v) if matches_target(v)) {
                if rty.is_int() {
                    if let Some(bound) = const_int(rhs) {
                        let exp_op = match op.as_str() {
                            ">=" => "ge",
                            ">" => "gt",
                            "<=" => "le",
                            "<" => "lt",
                            _ => continue,
                        };
                        let (act_lo, act_hi) = r_iv.unwrap_or((i64::MIN as i128, i64::MAX as i128));
                        let rule = cur.pop("POST_INT", line)?;
                        match rule {
                            CertRule::PostInt { op: cop, bound: cb, ret_lo, ret_hi, line: rln } => {
                                if cop != exp_op
                                    || *cb != bound
                                    || act_lo < *ret_lo
                                    || act_hi > *ret_hi
                                {
                                    return Err(err(
                                        *rln,
                                        format!(
                                            "WITNESS_FABRICATED: POST_INT ({cop} {cb}, ret=[{ret_lo},{ret_hi}]) does not match PyVIR ensures ({exp_op} {bound}) with derived ret=[{act_lo},{act_hi}] at line {line}"
                                        ),
                                    ));
                                }
                            }
                            other => {
                                return Err(err(
                                    other.line(),
                                    format!(
                                        "OBLIGATION_OMITTED: expected POST_INT at PyVIR line {line}, found `{}`",
                                        other.kind_name()
                                    ),
                                ));
                            }
                        }
                    } else {
                        // Issue #78: symbolic integer postcondition (e.g. result <= len(x), result < n).
                        // Independently prove against AuditEnv DBM and fail closed if unproved.
                        let exp_op = match op.as_str() {
                            ">=" => "ge",
                            ">" => "gt",
                            "<=" => "le",
                            "<" => "lt",
                            "==" => "eq",
                            _ => {
                                return Err(err(
                                    line,
                                    format!("OBLIGATION_UNSUPPORTED: unsupported symbolic integer ensures operator `{op}` at PyVIR line {line}"),
                                ));
                            }
                        };
                        let cond_ok = match ret_expr {
                            Some(re) => prove_int_cond_audit(
                                env,
                                &VExpr::BinOp {
                                    op: op.clone(),
                                    lhs: Box::new(re.clone()),
                                    rhs: rhs.clone(),
                                },
                            ),
                            None => false,
                        };
                        let rule = cur.pop("POST_INT_REL", line)?;
                        match rule {
                            CertRule::PostIntRel { op: cop, line: rln } => {
                                if cop != exp_op || !cond_ok {
                                    return Err(err(
                                        *rln,
                                        format!(
                                            "WITNESS_FABRICATED: POST_INT_REL ({cop}) does not soundly entail PyVIR symbolic ensures ({exp_op}) at line {line}"
                                        ),
                                    ));
                                }
                            }
                            other => {
                                return Err(err(
                                    other.line(),
                                    format!(
                                        "OBLIGATION_OMITTED: expected POST_INT_REL at PyVIR line {line}, found `{}`",
                                        other.kind_name()
                                    ),
                                ));
                            }
                        }
                    }
                } else if rty.is_float() {
                    if let Some(fb) = const_float(rhs) {
                        if fb == 0.0 && matches!(op.as_str(), ">=" | ">") {
                            let exp_prop = if op == ">=" { "NON_NEG" } else { "STRICT_POS" };
                            let rule = cur.pop("POST_F64", line)?;
                            match rule {
                                CertRule::PostF64 { prop, sign, line: rln } => {
                                    let sign_ok = match (sign.as_str(), r_fs) {
                                        ("STRICT_POS", FSign::StrictPos) => true,
                                        ("NON_NEG", FSign::NonNeg | FSign::StrictPos) => true,
                                        _ => false,
                                    };
                                    if prop != exp_prop || !sign_ok {
                                        return Err(err(
                                            *rln,
                                            format!(
                                                "WITNESS_FABRICATED: POST_F64 ({prop}, {sign}) does not match PyVIR ensures ({exp_prop}) with derived f64 sign `{r_fs:?}` at line {line}"
                                            ),
                                        ));
                                    }
                                }
                                other => {
                                    return Err(err(
                                        other.line(),
                                        format!(
                                            "OBLIGATION_OMITTED: expected POST_F64 at PyVIR line {line}, found `{}`",
                                            other.kind_name()
                                        ),
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

// ============================================================================
// 4. Semantic Helpers (Assumptions, GPU Injectivity, Higham Pure-Sum Detection)
// ============================================================================

fn assume_expr(
    env: &mut AuditEnv,
    expr: &VExpr,
    mut record_preconds: Option<&mut Vec<String>>,
    line: usize,
) -> Result<(), CheckError> {
    match expr {
        VExpr::BinOp { op, lhs, rhs } if op == "and" => {
            assume_expr(env, lhs, record_preconds.as_deref_mut(), line)?;
            assume_expr(env, rhs, record_preconds, line)?;
            Ok(())
        }
        VExpr::Call { name, args } if name == "shape_2d" && args.len() == 3 => {
            if let (VExpr::Var(buf), VExpr::Var(r), VExpr::Var(c)) = (&args[0], &args[1], &args[2]) {
                env.shapes_2d.insert(buf.clone(), (r.clone(), c.clone()));
            }
            Ok(())
        }
        VExpr::Call { name, args } if name == "gpu_grid" && args.len() == 1 => {
            match &args[0] {
                VExpr::Var(v) => env.gpu_grid_var = Some(v.clone()),
                VExpr::Len(b) => env.gpu_grid_var = Some(format!("len_{b}")),
                _ => {}
            }
            Ok(())
        }
        VExpr::Call { name, args } if name == "fp_reassoc_tol" && args.len() == 1 => {
            if let Some(tol) = const_float(&args[0]) {
                if !tol.is_finite() || tol <= 0.0 {
                    return Err(err(line, "WITNESS_FABRICATED: non-positive fp_reassoc_tol in PyVIR"));
                }
                env.fp_reassoc_tol = Some(tol);
            }
            Ok(())
        }
        VExpr::Call { name, args } if matches!(name.as_str(), "finite" | "isfinite") && args.len() == 1 => {
            if let VExpr::Var(v) = &args[0] {
                env.finite_vars.insert(v.clone());
            }
            Ok(())
        }
        VExpr::Call { name, args } if name == "all_in" && args.len() == 3 => {
            if let (VExpr::Var(buf), Some(lo), Some(hi)) =
                (&args[0], const_int(&args[1]), const_int(&args[2]))
            {
                if lo > hi {
                    return Err(err(
                        line,
                        format!("WITNESS_FABRICATED: vacuous all_in({buf}, {lo}, {hi}) in PyVIR"),
                    ));
                }
                env.elem_bounds.insert(buf.clone(), (lo, hi));
            }
            Ok(())
        }
        VExpr::BinOp { op, lhs, rhs }
            if matches!(op.as_str(), "<" | "<=" | ">" | ">=" | "==" | "!=") =>
        {
            let float_cmp = match (lhs.as_ref(), rhs.as_ref()) {
                (VExpr::Var(v), r) if env.types.get(v).map(|t| t.is_float()).unwrap_or(false) => {
                    const_float(r).map(|fv| (v.clone(), op.as_str(), fv))
                }
                (l, VExpr::Var(v)) if env.types.get(v).map(|t| t.is_float()).unwrap_or(false) => {
                    let flipped = match op.as_str() {
                        "<" => ">",
                        "<=" => ">=",
                        ">" => "<",
                        ">=" => "<=",
                        other => other,
                    };
                    const_float(l).map(|fv| (v.clone(), flipped, fv))
                }
                _ => None,
            };
            if let Some((v, fop, fv)) = float_cmp {
                if fv.is_finite() && matches!(fop, "<=" | "<" | "==") {
                    let next_u = env
                        .float_upper
                        .get(&v)
                        .copied()
                        .map(|prev| prev.min(fv))
                        .unwrap_or(fv);
                    env.float_upper.insert(v.clone(), next_u);
                }
                if fop == ">" && fv >= 0.0 {
                    env.f64_signs.insert(v, FSign::StrictPos);
                } else if fop == ">=" && fv > 0.0 {
                    env.f64_signs.insert(v, FSign::StrictPos);
                } else if fop == ">=" && fv >= 0.0 {
                    env.f64_signs.insert(v, FSign::NonNeg);
                } else if fop == "<" && fv <= 0.0 {
                    env.f64_signs.insert(v, FSign::StrictNeg);
                }
                return Ok(());
            }
            assume_int_cmp(env, op, lhs, rhs, record_preconds);
            Ok(())
        }
        _ => Ok(()),
    }
}

fn assume_int_cmp(
    env: &mut AuditEnv,
    op: &str,
    lhs: &VExpr,
    rhs: &VExpr,
    record_preconds: Option<&mut Vec<String>>,
) {
    match (extract_lin(lhs), extract_lin(rhs)) {
        (Some(Lin::VarPlus(u, u_off)), Some(Lin::Const(c))) => {
            let rhs_c = c - u_off;
            match op {
                "<" => env.dbm.add_upper(&u, rhs_c - 1),
                "<=" => env.dbm.add_upper(&u, rhs_c),
                ">" => env.dbm.add_lower(&u, rhs_c + 1),
                ">=" => env.dbm.add_lower(&u, rhs_c),
                "==" => {
                    env.dbm.add_lower(&u, rhs_c);
                    env.dbm.add_upper(&u, rhs_c);
                }
                _ => {}
            }
            if u_off == 0 {
                if let Some(rec) = record_preconds {
                    rec.push(format!("{u}{op}{c}"));
                }
            }
        }
        (Some(Lin::Const(_)), Some(Lin::VarPlus(_, _))) => {
            let flipped = match op {
                "<" => ">",
                "<=" => ">=",
                ">" => "<",
                ">=" => "<=",
                other => other,
            };
            assume_int_cmp(env, flipped, rhs, lhs, record_preconds);
        }
        (Some(Lin::VarPlus(u, u_off)), Some(Lin::VarPlus(v, v_off))) => {
            let diff = v_off - u_off;
            match op {
                "<" => env.dbm.add_diff(&u, &v, diff - 1),
                "<=" => env.dbm.add_diff(&u, &v, diff),
                ">" => env.dbm.add_diff(&v, &u, -diff - 1),
                ">=" => env.dbm.add_diff(&v, &u, -diff),
                "==" => {
                    env.dbm.add_diff(&u, &v, diff);
                    env.dbm.add_diff(&v, &u, -diff);
                }
                _ => {}
            }
            if u_off == 0 && v_off == 0 {
                if let Some(rec) = record_preconds {
                    rec.push(format!("{u}{op}{v}"));
                }
            }
        }
        (Some(Lin::VarPlusVar(a, b, 0)), Some(Lin::VarPlus(lim, 0)))
            if matches!(op, "<=" | "<" | "==") =>
        {
            if let Some(rec) = record_preconds {
                rec.push(format!("{a}+{b}{op}{lim}"));
            }
            env.dbm.sum_le.push((a, b, lim));
        }
        (Some(Lin::VarPlus(lim, 0)), Some(Lin::VarPlusVar(a, b, 0)))
            if matches!(op, ">=" | ">" | "==") =>
        {
            let norm_op = match op {
                ">=" => "<=",
                ">" => "<",
                _ => "==",
            };
            if let Some(rec) = record_preconds {
                rec.push(format!("{a}+{b}{norm_op}{lim}"));
            }
            env.dbm.sum_le.push((a, b, lim));
        }
        _ => {
            // Multiplicative GQA/tiling bounds: `A == B * C` or `A <= B * C` (and flipped `B * C >= A` / `B * C == A`)
            let mul_pair = if let (Some(Lin::VarPlus(a, 0)), Some((b, fac))) =
                (extract_lin(lhs), extract_mul_rhs(rhs))
            {
                if matches!(op, "<=" | "==") {
                    Some((a, b, fac, op == "=="))
                } else {
                    None
                }
            } else if let (Some((b, fac)), Some(Lin::VarPlus(a, 0))) =
                (extract_mul_rhs(lhs), extract_lin(rhs))
            {
                if matches!(op, ">=" | "==") {
                    Some((a, b, fac, op == "=="))
                } else {
                    None
                }
            } else {
                None
            };
            if let Some((a, b, fac, is_eq)) = mul_pair {
                if let Some(rec) = record_preconds {
                    let sym = if is_eq { "==" } else { "<=" };
                    let f_s = match &fac {
                        MulFactor::Var(v) => v.clone(),
                        MulFactor::Const(c) => c.to_string(),
                    };
                    rec.push(format!("{a}{sym}{b}*{f_s}"));
                }
                let comm = if let MulFactor::Var(ref fv) = fac {
                    if fv != &b {
                        Some((a.clone(), fv.clone(), MulFactor::Var(b.clone()), is_eq))
                    } else {
                        None
                    }
                } else {
                    None
                };
                env.dbm.mul_le.push((a, b, fac, is_eq));
                if let Some(c) = comm {
                    env.dbm.mul_le.push(c);
                }
            } else {
                // Multiplicative lower bounds: `A >= B * C` or flipped `B * C <= A`
                let mul_ge_pair = if let (Some(Lin::VarPlus(a, 0)), Some((b, fac))) =
                    (extract_lin(lhs), extract_mul_rhs(rhs))
                {
                    if op == ">=" {
                        Some((a, b, fac))
                    } else {
                        None
                    }
                } else if let (Some((b, fac)), Some(Lin::VarPlus(a, 0))) =
                    (extract_mul_rhs(lhs), extract_lin(rhs))
                {
                    if op == "<=" {
                        Some((a, b, fac))
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some((a, b, fac)) = mul_ge_pair {
                    if let Some(rec) = record_preconds {
                        let f_s = match &fac {
                            MulFactor::Var(v) => v.clone(),
                            MulFactor::Const(c) => c.to_string(),
                        };
                        rec.push(format!("{a}>={b}*{f_s}"));
                    }
                    let comm = if let MulFactor::Var(ref fv) = fac {
                        if fv != &b {
                            Some((a.clone(), fv.clone(), MulFactor::Var(b.clone())))
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    env.dbm.mul_ge.push((a, b, fac));
                    if let Some(c) = comm {
                        env.dbm.mul_ge.push(c);
                    }
                }
            }
        }
    }
}

fn verify_gpu_writes_injective(
    tid_var: &str,
    body: &[VStmt],
    env: &AuditEnv,
    written: &mut Vec<String>,
) -> Result<(), CheckError> {
    for s in body {
        match s {
            VStmt::IndexAssign { buf, index, line, .. } => {
                let is_inj = matches!(index, VExpr::Var(v) if v == tid_var);
                if !is_inj {
                    return Err(err(
                        *line,
                        format!(
                            "WITNESS_FABRICATED: GPU write to `{buf}` at PyVIR line {line} is NOT injective on thread ID `{tid_var}` (data race!)"
                        ),
                    ));
                }
                if !written.contains(buf) {
                    written.push(buf.clone());
                }
            }
            VStmt::AugAssign { name, line, .. } if env.types.contains_key(name) => {
                return Err(err(
                    *line,
                    format!(
                        "WITNESS_FABRICATED: GPU cross-thread scalar mutation on `{name}` at PyVIR line {line}"
                    ),
                ));
            }
            VStmt::If { then_body, else_body, .. } => {
                verify_gpu_writes_injective(tid_var, then_body, env, written)?;
                verify_gpu_writes_injective(tid_var, else_body, env, written)?;
            }
            VStmt::ForRange { body: b, .. } | VStmt::While { body: b, .. } => {
                verify_gpu_writes_injective(tid_var, b, env, written)?;
            }
            _ => {}
        }
    }
    Ok(())
}

/// Independently verifies multi-core CPU `prange` data-race freedom directly on frozen `PyVIR`
/// inside the zero-compiler-trust TCB (`nytro-checker`).
fn verify_par_loop_race_free(
    par_var: &str,
    body: &[VStmt],
    outer_env: &AuditEnv,
    loop_line: usize,
) -> Result<Vec<(String, &'static str)>, CheckError> {
    let mut buf_axes: Vec<(String, &'static str)> = Vec::new();
    let mut priv_arrays: HashSet<String> = HashSet::new();
    audit_par_pass1_writes(par_var, body, outer_env, 0, loop_line, &mut priv_arrays, &mut buf_axes)?;
    audit_par_pass2_reads(par_var, body, &buf_axes)?;
    Ok(buf_axes)
}

fn record_audit_par_axis(
    buf: &str,
    axis: &'static str,
    line: usize,
    buf_axes: &mut Vec<(String, &'static str)>,
) -> Result<(), CheckError> {
    if let Some((_, prev)) = buf_axes.iter().find(|(b, _)| b == buf) {
        if *prev != axis {
            return Err(err(
                line,
                format!(
                    "WITNESS_FABRICATED: parallel write to `{buf}` at PyVIR line {line} mixes axes `{prev}` and `{axis}` (data race!)"
                ),
            ));
        }
        return Ok(());
    }
    buf_axes.push((buf.to_string(), axis));
    Ok(())
}

fn audit_par_pass1_writes(
    par_var: &str,
    stmts: &[VStmt],
    outer_env: &AuditEnv,
    seq_depth: usize,
    loop_line: usize,
    priv_arrays: &mut HashSet<String>,
    buf_axes: &mut Vec<(String, &'static str)>,
) -> Result<(), CheckError> {
    for s in stmts {
        match s {
            VStmt::LocalArray { name, line, .. } => {
                if name == par_var || outer_env.types.contains_key(name) {
                    return Err(err(
                        *line,
                        format!(
                            "WITNESS_FABRICATED: parallel `prange` local_array `{name}` shadows outer binding at PyVIR line {line}"
                        ),
                    ));
                }
                priv_arrays.insert(name.clone());
            }
            VStmt::Let { name, line, .. } | VStmt::AugAssign { name, line, .. } => {
                if name == par_var || outer_env.types.contains_key(name) {
                    return Err(err(
                        *line,
                        format!(
                            "WITNESS_FABRICATED: parallel `prange` mutates outer-scope scalar `{name}` at PyVIR line {line} (data race!)"
                        ),
                    ));
                }
            }
            VStmt::IndexAssign { buf, index, line, .. } => {
                if priv_arrays.contains(buf) {
                    continue;
                }
                if !matches!(index, VExpr::Var(v) if v == par_var) {
                    return Err(err(
                        *line,
                        format!(
                            "WITNESS_FABRICATED: parallel 1D write to `{buf}` at PyVIR line {line} is NOT injective on `{par_var}` (data race!)"
                        ),
                    ));
                }
                record_audit_par_axis(buf, "1d", *line, buf_axes)?;
            }
            VStmt::Index2DAssign { buf, row, col, line, .. } => {
                let axis = if matches!(row, VExpr::Var(v) if v == par_var) {
                    "row"
                } else if matches!(col, VExpr::Var(v) if v == par_var) {
                    "col"
                } else {
                    return Err(err(
                        *line,
                        format!(
                            "WITNESS_FABRICATED: parallel 2D write to `{buf}` at PyVIR line {line} is NOT partitioned by `{par_var}` (data race!)"
                        ),
                    ));
                };
                record_audit_par_axis(buf, axis, *line, buf_axes)?;
            }
            VStmt::Index3DAssign { buf, i0, i1, i2, line, .. } => {
                let axis = if matches!(i0, VExpr::Var(v) if v == par_var) {
                    "d0"
                } else if matches!(i1, VExpr::Var(v) if v == par_var) {
                    "d1"
                } else if matches!(i2, VExpr::Var(v) if v == par_var) {
                    "d2"
                } else {
                    return Err(err(
                        *line,
                        format!(
                            "WITNESS_FABRICATED: parallel 3D write to `{buf}` at PyVIR line {line} is NOT partitioned by `{par_var}` (data race!)"
                        ),
                    ));
                };
                record_audit_par_axis(buf, axis, *line, buf_axes)?;
            }
            VStmt::ForRange { parallel: true, line, .. } => {
                return Err(err(
                    *line,
                    format!("WITNESS_FABRICATED: nested `prange` at PyVIR line {line} is forbidden"),
                ));
            }
            VStmt::ForRange { parallel: false, body, .. } | VStmt::While { body, .. } => {
                audit_par_pass1_writes(par_var, body, outer_env, seq_depth + 1, loop_line, priv_arrays, buf_axes)?;
            }
            VStmt::If { then_body, else_body, .. } => {
                audit_par_pass1_writes(par_var, then_body, outer_env, seq_depth, loop_line, priv_arrays, buf_axes)?;
                audit_par_pass1_writes(par_var, else_body, outer_env, seq_depth, loop_line, priv_arrays, buf_axes)?;
            }
            VStmt::Break if seq_depth == 0 => {
                return Err(err(
                    loop_line,
                    format!("WITNESS_FABRICATED: top-level `break` inside `prange` at PyVIR line {loop_line}"),
                ));
            }
            VStmt::Return { line, .. } => {
                return Err(err(
                    *line,
                    format!("WITNESS_FABRICATED: `return` inside `prange` at PyVIR line {line}"),
                ));
            }
            _ => {}
        }
    }
    Ok(())
}

fn audit_par_pass2_reads(
    par_var: &str,
    stmts: &[VStmt],
    buf_axes: &[(String, &'static str)],
) -> Result<(), CheckError> {
    for s in stmts {
        match s {
            VStmt::Let { value, line, .. } | VStmt::AugAssign { value, line, .. } => {
                audit_par_expr_reads(par_var, value, *line, buf_axes)?;
            }
            VStmt::IndexAssign { index, value, line, .. } => {
                audit_par_expr_reads(par_var, index, *line, buf_axes)?;
                audit_par_expr_reads(par_var, value, *line, buf_axes)?;
            }
            VStmt::Index2DAssign { row, col, value, line, .. } => {
                audit_par_expr_reads(par_var, row, *line, buf_axes)?;
                audit_par_expr_reads(par_var, col, *line, buf_axes)?;
                audit_par_expr_reads(par_var, value, *line, buf_axes)?;
            }
            VStmt::Index3DAssign { i0, i1, i2, value, line, .. } => {
                audit_par_expr_reads(par_var, i0, *line, buf_axes)?;
                audit_par_expr_reads(par_var, i1, *line, buf_axes)?;
                audit_par_expr_reads(par_var, i2, *line, buf_axes)?;
                audit_par_expr_reads(par_var, value, *line, buf_axes)?;
            }
            VStmt::ForRange { start, end, body, line, .. } => {
                audit_par_expr_reads(par_var, start, *line, buf_axes)?;
                audit_par_expr_reads(par_var, end, *line, buf_axes)?;
                audit_par_pass2_reads(par_var, body, buf_axes)?;
            }
            VStmt::While { cond, body, line, .. } => {
                audit_par_expr_reads(par_var, cond, *line, buf_axes)?;
                audit_par_pass2_reads(par_var, body, buf_axes)?;
            }
            VStmt::If { cond, then_body, else_body, line } => {
                audit_par_expr_reads(par_var, cond, *line, buf_axes)?;
                audit_par_pass2_reads(par_var, then_body, buf_axes)?;
                audit_par_pass2_reads(par_var, else_body, buf_axes)?;
            }
            _ => {}
        }
    }
    Ok(())
}

fn audit_par_expr_reads(
    par_var: &str,
    e: &VExpr,
    line: usize,
    buf_axes: &[(String, &'static str)],
) -> Result<(), CheckError> {
    match e {
        VExpr::Index { buf, index } => {
            if let Some((_, axis)) = buf_axes.iter().find(|(b, _)| b == buf) {
                if *axis != "1d" || !matches!(index.as_ref(), VExpr::Var(v) if v == par_var) {
                    return Err(err(
                        line,
                        format!(
                            "WITNESS_FABRICATED: parallel RAW/WAR read of `{buf}` outside thread `{par_var}`'s partition at PyVIR line {line}"
                        ),
                    ));
                }
            }
            audit_par_expr_reads(par_var, index, line, buf_axes)
        }
        VExpr::Index2D { buf, row, col } => {
            if let Some((_, axis)) = buf_axes.iter().find(|(b, _)| b == buf) {
                let ok = match *axis {
                    "row" => matches!(row.as_ref(), VExpr::Var(v) if v == par_var),
                    "col" => matches!(col.as_ref(), VExpr::Var(v) if v == par_var),
                    _ => false,
                };
                if !ok {
                    return Err(err(
                        line,
                        format!(
                            "WITNESS_FABRICATED: parallel 2D RAW/WAR read of `{buf}` outside `{axis}` partition of `{par_var}` at PyVIR line {line}"
                        ),
                    ));
                }
            }
            audit_par_expr_reads(par_var, row, line, buf_axes)?;
            audit_par_expr_reads(par_var, col, line, buf_axes)
        }
        VExpr::Index3D { buf, i0, i1, i2 } => {
            if let Some((_, axis)) = buf_axes.iter().find(|(b, _)| b == buf) {
                let ok = match *axis {
                    "d0" => matches!(i0.as_ref(), VExpr::Var(v) if v == par_var),
                    "d1" => matches!(i1.as_ref(), VExpr::Var(v) if v == par_var),
                    "d2" => matches!(i2.as_ref(), VExpr::Var(v) if v == par_var),
                    _ => false,
                };
                if !ok {
                    return Err(err(
                        line,
                        format!(
                            "WITNESS_FABRICATED: parallel 3D RAW/WAR read of `{buf}` outside `{axis}` partition of `{par_var}` at PyVIR line {line}"
                        ),
                    ));
                }
            }
            audit_par_expr_reads(par_var, i0, line, buf_axes)?;
            audit_par_expr_reads(par_var, i1, line, buf_axes)?;
            audit_par_expr_reads(par_var, i2, line, buf_axes)
        }
        VExpr::BinOp { lhs, rhs, .. } => {
            audit_par_expr_reads(par_var, lhs, line, buf_axes)?;
            audit_par_expr_reads(par_var, rhs, line, buf_axes)
        }
        VExpr::UnaryNeg(inner) | VExpr::UnaryNot(inner) => {
            audit_par_expr_reads(par_var, inner, line, buf_axes)
        }
        VExpr::Call { args, .. } => {
            for a in args {
                audit_par_expr_reads(par_var, a, line, buf_axes)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn detect_pure_f64_sum_loop<'a>(body: &'a [VStmt], outer_env: &AuditEnv) -> Option<&'a VExpr> {
    let mut found: Option<&'a VExpr> = None;
    for s in body {
        match s {
            VStmt::Let { .. } => {}
            VStmt::AugAssign { name, op, value, .. }
                if op == "+" && outer_env.types.get(name) == Some(&VTy::F64) =>
            {
                if found.is_some() {
                    return None;
                }
                found = Some(value);
            }
            _ => return None,
        }
    }
    found
}

fn infer_f64_sign_readonly(env: &AuditEnv, expr: &VExpr) -> FSign {
    match expr {
        VExpr::Float(v) => {
            if *v > 0.0 {
                FSign::StrictPos
            } else if *v == 0.0 {
                FSign::NonNeg
            } else if *v < 0.0 {
                FSign::StrictNeg
            } else {
                FSign::Any
            }
        }
        VExpr::Var(n) => env.f64_signs.get(n).copied().unwrap_or(FSign::Any),
        VExpr::Call { name, .. } if name == "exp" => FSign::StrictPos,
        VExpr::Call { name, args } if name == "abs" && args.len() == 1 => FSign::NonNeg,
        VExpr::Call { name, args } if name == "sqrt" && args.len() == 1 => {
            infer_f64_sign_readonly(env, &args[0])
        }
        VExpr::BinOp { op, lhs, rhs } => {
            let ls = infer_f64_sign_readonly(env, lhs);
            let rs = infer_f64_sign_readonly(env, rhs);
            match op.as_str() {
                "*" if lhs == rhs => FSign::NonNeg,
                "*" => match (ls, rs) {
                    (FSign::StrictPos, FSign::StrictPos) | (FSign::StrictNeg, FSign::StrictNeg) => {
                        FSign::StrictPos
                    }
                    (FSign::NonNeg | FSign::StrictPos, FSign::NonNeg | FSign::StrictPos) => {
                        FSign::NonNeg
                    }
                    _ => FSign::Any,
                },
                "+" => match (ls, rs) {
                    (FSign::StrictPos, FSign::NonNeg | FSign::StrictPos)
                    | (FSign::NonNeg, FSign::StrictPos) => FSign::StrictPos,
                    (FSign::NonNeg, FSign::NonNeg) => FSign::NonNeg,
                    _ => FSign::Any,
                },
                _ => FSign::Any,
            }
        }
        _ => FSign::Any,
    }
}

fn const_int(e: &VExpr) -> Option<i128> {
    match e {
        VExpr::Int(v) => Some(*v),
        VExpr::UnaryNeg(inner) => const_int(inner).map(|v| -v),
        _ => None,
    }
}

fn const_float(e: &VExpr) -> Option<f64> {
    match e {
        VExpr::Float(v) => Some(*v),
        VExpr::Int(v) => Some(*v as f64),
        VExpr::UnaryNeg(inner) => const_float(inner).map(|v| -v),
        VExpr::Call { name, args }
            if matches!(name.as_str(), "f32" | "f64" | "float") && args.len() == 1 =>
        {
            const_float(&args[0])
        }
        _ => None,
    }
}

fn is_float_cmp(e: &VExpr, env: &AuditEnv) -> bool {
    let VExpr::BinOp { op, lhs, rhs } = e else { return false };
    if matches!(op.as_str(), "and" | "or") {
        return is_float_cmp(lhs, env) || is_float_cmp(rhs, env);
    }
    if !matches!(op.as_str(), "<" | "<=" | ">" | ">=" | "==" | "!=") {
        return false;
    }
    let expr_is_float = |x: &VExpr| match x {
        VExpr::Float(_) => true,
        VExpr::Var(v) => env.types.get(v).map(|t| t.is_float()).unwrap_or(false),
        VExpr::Call { name, .. } if matches!(name.as_str(), "f32" | "f64" | "f16" | "bf16" | "float") => true,
        _ => false,
    };
    expr_is_float(lhs) || expr_is_float(rhs)
}

fn extract_upper_lins(e: &VExpr) -> Vec<Lin> {
    if let VExpr::Call { name, args } = e {
        if name == "min" && args.len() == 2 {
            let mut out = extract_upper_lins(&args[0]);
            out.extend(extract_upper_lins(&args[1]));
            return out;
        }
    }
    extract_lin(e).into_iter().collect()
}

fn extract_lin(e: &VExpr) -> Option<Lin> {
    match e {
        VExpr::Int(v) => Some(Lin::Const(*v)),
        VExpr::Var(v) => Some(Lin::VarPlus(v.clone(), 0)),
        VExpr::Len(b) => Some(Lin::VarPlus(format!("len_{b}"), 0)),
        VExpr::Rows(b) => Some(Lin::VarPlus(format!("rows_{b}"), 0)),
        VExpr::Cols(b) => Some(Lin::VarPlus(format!("cols_{b}"), 0)),
        VExpr::Dim0(b) => Some(Lin::VarPlus(format!("dim0_{b}"), 0)),
        VExpr::Dim1(b) => Some(Lin::VarPlus(format!("dim1_{b}"), 0)),
        VExpr::Dim2(b) => Some(Lin::VarPlus(format!("dim2_{b}"), 0)),
        VExpr::BinOp { op, lhs, rhs } if op == "+" => match (extract_lin(lhs)?, extract_lin(rhs)?) {
            (Lin::Const(a), Lin::Const(b)) => Some(Lin::Const(a + b)),
            (Lin::VarPlus(v, o), Lin::Const(c)) | (Lin::Const(c), Lin::VarPlus(v, o)) => {
                Some(Lin::VarPlus(v, o + c))
            }
            (Lin::VarPlus(a, oa), Lin::VarPlus(b, ob)) => Some(Lin::VarPlusVar(a, b, oa + ob)),
            (Lin::VarPlusVar(a, b, o), Lin::Const(c)) | (Lin::Const(c), Lin::VarPlusVar(a, b, o)) => {
                Some(Lin::VarPlusVar(a, b, o + c))
            }
            _ => None,
        },
        VExpr::BinOp { op, lhs, rhs } if op == "-" => match (extract_lin(lhs)?, extract_lin(rhs)?) {
            (Lin::Const(a), Lin::Const(b)) => Some(Lin::Const(a - b)),
            (Lin::VarPlus(v, o), Lin::Const(c)) => Some(Lin::VarPlus(v, o - c)),
            _ => None,
        },
        _ => None,
    }
}

fn extract_const_stride_index_resolved(
    e: &VExpr,
    expr_defs: &HashMap<String, VExpr>,
) -> Option<(String, i128, i128)> {
    let const_i = |x: &VExpr| -> Option<i128> {
        let xr = match x {
            VExpr::Var(v) => expr_defs.get(v).unwrap_or(x),
            _ => x,
        };
        match xr {
            VExpr::Int(k) => Some(*k),
            _ => None,
        }
    };
    let resolved = match e {
        VExpr::Var(v) => expr_defs.get(v).unwrap_or(e),
        _ => e,
    };
    let match_const_mul = |m: &VExpr| -> Option<(String, i128)> {
        let m_res = match m {
            VExpr::Var(v) => expr_defs.get(v).unwrap_or(m),
            _ => m,
        };
        if let VExpr::BinOp { op: mop, lhs, rhs } = m_res {
            if mop == "*" {
                return match (lhs.as_ref(), rhs.as_ref()) {
                    (VExpr::Var(v), r) => const_i(r).map(|k| (v.clone(), k)),
                    (l, VExpr::Var(v)) => const_i(l).map(|k| (v.clone(), k)),
                    _ => None,
                };
            }
        }
        None
    };
    if let VExpr::BinOp { op, lhs, rhs } = resolved {
        if op == "+" {
            if let (Some((v, k)), Some(off)) = (match_const_mul(lhs), const_i(rhs)) {
                return Some((v, k, off));
            }
            if let (Some(off), Some((v, k))) = (const_i(lhs), match_const_mul(rhs)) {
                return Some((v, k, off));
            }
            return None;
        }
    }
    match_const_mul(resolved).map(|(v, k)| (v, k, 0))
}

fn extract_2d_index_resolved(
    e: &VExpr,
    expr_defs: &HashMap<String, VExpr>,
) -> Option<(String, String, String)> {
    let resolved = match e {
        VExpr::Var(v) => expr_defs.get(v).unwrap_or(e),
        _ => e,
    };
    let VExpr::BinOp { op, lhs, rhs } = resolved else {
        return None;
    };
    if op != "+" {
        return None;
    }
    let match_mul = |m: &VExpr| -> Option<(String, String)> {
        let m_res = match m {
            VExpr::Var(v) => expr_defs.get(v).unwrap_or(m),
            _ => m,
        };
        if let VExpr::BinOp { op: mop, lhs: a, rhs: b } = m_res {
            if mop == "*" {
                if let (VExpr::Var(u), VExpr::Var(v)) = (a.as_ref(), b.as_ref()) {
                    return Some((u.clone(), v.clone()));
                }
            }
        }
        None
    };
    if let (Some((r, s)), VExpr::Var(c)) = (match_mul(lhs), rhs.as_ref()) {
        return Some((r, s, c.clone()));
    }
    if let (VExpr::Var(c), Some((r, s))) = (lhs.as_ref(), match_mul(rhs)) {
        return Some((r, s, c.clone()));
    }
    None
}

fn negate_cmp(e: &VExpr) -> Option<VExpr> {
    match e {
        VExpr::BinOp { op, lhs, rhs } if op == "or" => {
            match (negate_cmp(lhs), negate_cmp(rhs)) {
                (Some(l), Some(r)) => Some(VExpr::BinOp {
                    op: "and".to_string(),
                    lhs: Box::new(l),
                    rhs: Box::new(r),
                }),
                (Some(l), None) => Some(l),
                (None, Some(r)) => Some(r),
                (None, None) => None,
            }
        }
        VExpr::UnaryNot(inner) => Some((**inner).clone()),
        VExpr::BinOp { op, lhs, rhs } => {
            let inv = match op.as_str() {
                "<" => ">=",
                "<=" => ">",
                ">" => "<=",
                ">=" => "<",
                "==" => "!=",
                "!=" => "==",
                _ => return None,
            };
            Some(VExpr::BinOp { op: inv.to_string(), lhs: lhs.clone(), rhs: rhs.clone() })
        }
        _ => None,
    }
}

fn block_always_exits(stmts: &[VStmt]) -> bool {
    stmts
        .iter()
        .any(|s| matches!(s, VStmt::Return { .. } | VStmt::ReturnTuple { .. } | VStmt::Break | VStmt::Continue))
}

fn collect_assigned_vars(stmts: &[VStmt], out: &mut Vec<String>) {
    for s in stmts {
        match s {
            VStmt::Let { name, .. } | VStmt::AugAssign { name, .. } => {
                if !out.contains(name) {
                    out.push(name.clone());
                }
            }
            VStmt::ForRange { body, .. } | VStmt::While { body, .. } => {
                collect_assigned_vars(body, out);
            }
            VStmt::If { then_body, else_body, .. } => {
                collect_assigned_vars(then_body, out);
                collect_assigned_vars(else_body, out);
            }
            _ => {}
        }
    }
}

// ============================================================================
// 5. Lexical S-expression / Parenthesis Utilities
// ============================================================================

fn split_aug_assign(line: &str) -> Option<(&str, &'static str, &str)> {
    for (pat, op) in [(" += ", "+"), (" -= ", "-"), (" *= ", "*"), (" |= ", "|"), (" ^= ", "^")] {
        if let Some((l, r)) = line.split_once(pat) {
            return Some((l, op, r));
        }
    }
    None
}

fn parens_match_outer(s: &str) -> bool {
    let mut depth = 0i32;
    for (i, b) in s.bytes().enumerate() {
        match b {
            b'(' => depth += 1,
            b')' => {
                depth -= 1;
                if depth == 0 && i + 1 < s.len() {
                    return false;
                }
            }
            _ => {}
        }
    }
    depth == 0
}

fn find_top_char(s: &str, target: char) -> Option<usize> {
    let mut p = 0i32;
    let mut b = 0i32;
    for (i, ch) in s.char_indices() {
        if ch == target && p == 0 && b == 0 {
            return Some(i);
        }
        match ch {
            '(' => p += 1,
            ')' => p -= 1,
            '[' => b += 1,
            ']' => b -= 1,
            _ => {}
        }
    }
    None
}

fn split_top_commas(s: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut p = 0i32;
    let mut b = 0i32;
    let mut start = 0usize;
    for (i, ch) in s.char_indices() {
        match ch {
            '(' => p += 1,
            ')' => p -= 1,
            '[' => b += 1,
            ']' => b -= 1,
            ',' if p == 0 && b == 0 => {
                parts.push(s[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    if start < s.len() {
        parts.push(s[start..].trim());
    }
    parts
}

fn split_top_binop(s: &str) -> Option<(&str, &str, &str)> {
    let mut p = 0i32;
    let mut b = 0i32;
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'(' => p += 1,
            b')' => p -= 1,
            b'[' => b += 1,
            b']' => b -= 1,
            b' ' if p == 0 && b == 0 => {
                let rest = &s[i + 1..];
                for op in [
                    "// ", "<= ", ">= ", "== ", "!= ", "<< ", ">> ", "and ", "or ", "+ ", "- ",
                    "* ", "/ ", "% ", "& ", "| ", "^ ", "< ", "> ",
                ] {
                    if rest.starts_with(op) {
                        let lhs = s[..i].trim();
                        let rhs = rest[op.len()..].trim();
                        return Some((lhs, op.trim(), rhs));
                    }
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

fn extract_mul_rhs(e: &VExpr) -> Option<(String, MulFactor)> {
    let VExpr::BinOp { op, lhs, rhs } = e else {
        return None;
    };
    if op != "*" {
        return None;
    }
    match (extract_lin(lhs)?, extract_lin(rhs)?) {
        (Lin::VarPlus(b, 0), Lin::VarPlus(c, 0)) => Some((b, MulFactor::Var(c))),
        (Lin::VarPlus(b, 0), Lin::Const(c)) if c >= 1 => Some((b, MulFactor::Const(c))),
        (Lin::Const(c), Lin::VarPlus(b, 0)) if c >= 1 => Some((b, MulFactor::Const(c))),
        _ => None,
    }
}

fn derive_div_bound_audit(
    env: &AuditEnv,
    lhs: &VExpr,
    rhs: &VExpr,
) -> Option<(i128, i128, String, String)> {
    let Lin::VarPlus(x_var, x_off) = extract_lin(lhs)? else {
        return None;
    };
    let (xv_lo, _) = env.dbm.interval(&x_var);
    let x_lo = xv_lo.saturating_add(x_off);
    if x_lo < 0 {
        return None;
    }
    let (den_var_opt, den_lo) = match extract_lin(rhs)? {
        Lin::Const(c) if c >= 1 => (None, c),
        Lin::VarPlus(dv, d_off) => {
            let (dv_lo, _) = env.dbm.interval(&dv);
            let lo = dv_lo.saturating_add(d_off);
            if lo < 1 {
                return None;
            }
            (if d_off == 0 { Some(dv) } else { None }, lo)
        }
        _ => return None,
    };
    let mut best: Option<(i128, (i128, i128, String, String))> = None;
    for (num_cap, quot_cap, fac, _) in &env.dbm.mul_le {
        let Some(d) = env.dbm.max_diff(&x_var, num_cap) else {
            continue;
        };
        if d + x_off > -1 {
            continue;
        }
        let score: Option<i128> = match fac {
            MulFactor::Const(c) if den_lo >= *c => Some(*c),
            MulFactor::Var(fv) => match &den_var_opt {
                Some(dv) if dv == fv => Some(i128::MAX),
                Some(dv) if env.dbm.max_diff(fv, dv).map(|diff| diff <= 0).unwrap_or(false) => {
                    Some(i128::MAX - 1)
                }
                _ => None,
            },
            _ => None,
        };
        if let Some(sc) = score {
            if best.as_ref().map(|(bsc, _)| sc > *bsc).unwrap_or(true) {
                best = Some((sc, (x_lo, den_lo, num_cap.clone(), quot_cap.clone())));
            }
        }
    }
    best.map(|(_, r)| r)
}

fn prove_int_cond_audit(env: &AuditEnv, cond: &VExpr) -> bool {
    match cond {
        VExpr::BinOp { op, lhs, rhs } if op == "and" => {
            prove_int_cond_audit(env, lhs) && prove_int_cond_audit(env, rhs)
        }
        VExpr::BinOp { op, lhs, rhs }
            if matches!(op.as_str(), "<" | "<=" | ">" | ">=" | "==") =>
        {
            let check_le = |a_e: &VExpr, b_e: &VExpr, slack: i128| -> bool {
                if let (Some(la), Some(ra)) = (extract_lin(a_e), extract_lin(b_e)) {
                    match (la, ra) {
                        (Lin::Const(c1), Lin::Const(c2)) => return c1 - c2 <= slack,
                        (Lin::VarPlus(v, o), Lin::Const(c)) => {
                            let (_, hi) = env.dbm.interval(&v);
                            return hi.saturating_add(o).saturating_sub(c) <= slack;
                        }
                        (Lin::Const(c), Lin::VarPlus(v, o)) => {
                            let (lo, _) = env.dbm.interval(&v);
                            return c.saturating_sub(lo.saturating_add(o)) <= slack;
                        }
                        (Lin::VarPlus(v1, o1), Lin::VarPlus(v2, o2)) => {
                            if v1 == v2 {
                                return o1 - o2 <= slack;
                            }
                            if let Some(d) = env.dbm.max_diff(&v1, &v2) {
                                if d.saturating_add(o1 - o2) <= slack {
                                    return true;
                                }
                            }
                            let (_, hi1) = env.dbm.interval(&v1);
                            let (lo2, _) = env.dbm.interval(&v2);
                            if hi1 < i64::MAX as i128 / 2 && lo2 > i64::MIN as i128 / 2 {
                                return hi1.saturating_add(o1).saturating_sub(lo2.saturating_add(o2)) <= slack;
                            }
                        }
                        _ => {}
                    }
                }
                false
            };
            match op.as_str() {
                "<=" => check_le(lhs, rhs, 0),
                "<" => check_le(lhs, rhs, -1),
                ">=" => check_le(rhs, lhs, 0),
                ">" => check_le(rhs, lhs, -1),
                "==" => check_le(lhs, rhs, 0) && check_le(rhs, lhs, 0),
                _ => false,
            }
        }
        _ => false,
    }
}

fn eval_measure_lo_audit(env: &AuditEnv, meas: &VExpr) -> Option<i128> {
    match meas {
        VExpr::Int(c) => Some(*c),
        VExpr::Var(v) => Some(env.dbm.interval(v).0),
        VExpr::Len(b) => Some(env.dbm.interval(&format!("len_{b}")).0),
        VExpr::BinOp { op, lhs, rhs } if op == "-" => {
            if let (Some(Lin::VarPlus(a, oa)), Some(Lin::VarPlus(b, ob))) =
                (extract_lin(lhs), extract_lin(rhs))
            {
                if a == b {
                    return Some(oa - ob);
                }
                if let Some(d) = env.dbm.max_diff(&b, &a) {
                    return Some((-d).saturating_add(oa - ob));
                }
            }
            let l_lo = eval_measure_lo_audit(env, lhs)?;
            let r_hi = eval_measure_hi_audit(env, rhs)?;
            if l_lo > i64::MIN as i128 / 2 && r_hi < i64::MAX as i128 / 2 {
                Some(l_lo - r_hi)
            } else {
                None
            }
        }
        VExpr::BinOp { op, lhs, rhs } if op == "+" => {
            let a = eval_measure_lo_audit(env, lhs)?;
            let b = eval_measure_lo_audit(env, rhs)?;
            if a > i64::MIN as i128 / 2 && b > i64::MIN as i128 / 2 {
                Some(a.saturating_add(b))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn eval_measure_hi_audit(env: &AuditEnv, meas: &VExpr) -> Option<i128> {
    match meas {
        VExpr::Int(c) => Some(*c),
        VExpr::Var(v) => Some(env.dbm.interval(v).1),
        VExpr::Len(b) => Some(env.dbm.interval(&format!("len_{b}")).1),
        VExpr::BinOp { op, lhs, rhs } if op == "+" => {
            Some(eval_measure_hi_audit(env, lhs)?.saturating_add(eval_measure_hi_audit(env, rhs)?))
        }
        VExpr::BinOp { op, lhs, rhs } if op == "-" => {
            Some(eval_measure_hi_audit(env, lhs)?.saturating_sub(eval_measure_lo_audit(env, rhs)?))
        }
        _ => None,
    }
}

fn measure_delta_max_audit(leaf: &AuditEnv, meas: &VExpr) -> Option<i128> {
    match meas {
        VExpr::Int(_) | VExpr::Len(_) => Some(0),
        VExpr::Var(v) => {
            let ghost = format!("_pyr_old_{v}");
            leaf.dbm.max_diff(v, &ghost)
        }
        VExpr::BinOp { op, lhs, rhs } if op == "-" => {
            let dl = measure_delta_max_audit(leaf, lhs)?;
            let dr_neg = measure_neg_delta_max_audit(leaf, rhs)?;
            Some(dl.saturating_add(dr_neg))
        }
        VExpr::BinOp { op, lhs, rhs } if op == "+" => {
            let dl = measure_delta_max_audit(leaf, lhs)?;
            let dr = measure_delta_max_audit(leaf, rhs)?;
            Some(dl.saturating_add(dr))
        }
        _ => None,
    }
}

fn measure_neg_delta_max_audit(leaf: &AuditEnv, meas: &VExpr) -> Option<i128> {
    match meas {
        VExpr::Int(_) | VExpr::Len(_) => Some(0),
        VExpr::Var(v) => {
            let ghost = format!("_pyr_old_{v}");
            leaf.dbm.max_diff(&ghost, v)
        }
        VExpr::BinOp { op, lhs, rhs } if op == "+" => {
            Some(measure_neg_delta_max_audit(leaf, lhs)?.saturating_add(measure_neg_delta_max_audit(leaf, rhs)?))
        }
        VExpr::BinOp { op, lhs, rhs } if op == "-" => {
            Some(measure_neg_delta_max_audit(leaf, lhs)?.saturating_add(measure_delta_max_audit(leaf, rhs)?))
        }
        _ => None,
    }
}

fn collect_vexpr_vars(expr: &VExpr, out: &mut Vec<String>) {
    match expr {
        VExpr::Var(v) => {
            if !out.contains(v) {
                out.push(v.clone());
            }
        }
        VExpr::BinOp { lhs, rhs, .. } => {
            collect_vexpr_vars(lhs, out);
            collect_vexpr_vars(rhs, out);
        }
        VExpr::UnaryNeg(e) | VExpr::UnaryNot(e) => collect_vexpr_vars(e, out),
        VExpr::Call { args, .. } => {
            for a in args {
                collect_vexpr_vars(a, out);
            }
        }
        _ => {}
    }
}

fn smt_int_audit(v: i128) -> String {
    if v < 0 {
        format!("(- {})", -v)
    } else {
        v.to_string()
    }
}

fn vexpr_mentions_var(expr: &VExpr, target: &str) -> bool {
    match expr {
        VExpr::Var(v) => v == target,
        VExpr::BinOp { lhs, rhs, .. } => {
            vexpr_mentions_var(lhs, target) || vexpr_mentions_var(rhs, target)
        }
        VExpr::UnaryNeg(e) | VExpr::UnaryNot(e) => vexpr_mentions_var(e, target),
        VExpr::Call { args, .. } => args.iter().any(|a| vexpr_mentions_var(a, target)),
        VExpr::Index { index, .. } => vexpr_mentions_var(index, target),
        VExpr::Index2D { row, col, .. } => {
            vexpr_mentions_var(row, target) || vexpr_mentions_var(col, target)
        }
        VExpr::Index3D { i0, i1, i2, .. } => {
            vexpr_mentions_var(i0, target)
                || vexpr_mentions_var(i1, target)
                || vexpr_mentions_var(i2, target)
        }
        _ => false,
    }
}

fn vexpr_to_smt_int(
    env: &AuditEnv,
    expr: &VExpr,
    syms: &mut BTreeSet<String>,
    depth: usize,
) -> Option<String> {
    if depth > 6 {
        return None;
    }
    match expr {
        VExpr::Int(v) => Some(smt_int_audit(*v)),
        VExpr::Var(v) => {
            if let Some(def) = env.expr_defs.get(v) {
                if let Some(expanded) = vexpr_to_smt_int(env, def, syms, depth + 1) {
                    return Some(expanded);
                }
            }
            syms.insert(v.clone());
            Some(v.clone())
        }
        VExpr::Len(b) => {
            let n = format!("len_{b}");
            syms.insert(n.clone());
            Some(n)
        }
        VExpr::Rows(b) => {
            let n = format!("rows_{b}");
            syms.insert(n.clone());
            Some(n)
        }
        VExpr::Cols(b) => {
            let n = format!("cols_{b}");
            syms.insert(n.clone());
            Some(n)
        }
        VExpr::Dim0(b) => {
            let n = format!("dim0_{b}");
            syms.insert(n.clone());
            Some(n)
        }
        VExpr::Dim1(b) => {
            let n = format!("dim1_{b}");
            syms.insert(n.clone());
            Some(n)
        }
        VExpr::Dim2(b) => {
            let n = format!("dim2_{b}");
            syms.insert(n.clone());
            Some(n)
        }
        VExpr::UnaryNeg(inner) => {
            Some(format!("(- {})", vexpr_to_smt_int(env, inner, syms, depth + 1)?))
        }
        VExpr::BinOp { op, lhs, rhs } => {
            let ls = vexpr_to_smt_int(env, lhs, syms, depth + 1)?;
            let rs = vexpr_to_smt_int(env, rhs, syms, depth + 1)?;
            match op.as_str() {
                "+" => Some(format!("(+ {ls} {rs})")),
                "-" => Some(format!("(- {ls} {rs})")),
                "*" => Some(format!("(* {ls} {rs})")),
                "//" => {
                    let l_lo = eval_measure_lo_audit(env, lhs)?;
                    let r_lo = eval_measure_lo_audit(env, rhs)?;
                    if l_lo >= 0 && r_lo >= 1 {
                        Some(format!("(div {ls} {rs})"))
                    } else {
                        None
                    }
                }
                "%" => {
                    let l_lo = eval_measure_lo_audit(env, lhs)?;
                    let r_lo = eval_measure_lo_audit(env, rhs)?;
                    if l_lo >= 0 && r_lo >= 1 {
                        Some(format!("(mod {ls} {rs})"))
                    } else {
                        None
                    }
                }
                _ => None,
            }
        }
        _ => None,
    }
}

fn build_bounds_smt_vc_audit(env: &AuditEnv, buf: &str, index: &VExpr) -> Option<String> {
    let mut syms: BTreeSet<String> = BTreeSet::new();
    let len_node = format!("len_{buf}");
    syms.insert(len_node.clone());
    let idx_smt = vexpr_to_smt_int(env, index, &mut syms, 0)?;

    let mut added = true;
    for _ in 0..2 {
        if !added {
            break;
        }
        added = false;
        for (a, b, c) in &env.dbm.sum_le {
            if syms.contains(a) || syms.contains(b) || syms.contains(c) {
                added |= syms.insert(a.clone());
                added |= syms.insert(b.clone());
                added |= syms.insert(c.clone());
            }
        }
        for (lhs, rhs, fac, _) in &env.dbm.mul_le {
            let fac_in = match fac {
                MulFactor::Var(fv) => syms.contains(fv),
                MulFactor::Const(_) => false,
            };
            if syms.contains(lhs) || syms.contains(rhs) || fac_in {
                added |= syms.insert(lhs.clone());
                added |= syms.insert(rhs.clone());
                if let MulFactor::Var(fv) = fac {
                    added |= syms.insert(fv.clone());
                }
            }
        }
        for (lhs, rhs, fac) in &env.dbm.mul_ge {
            let fac_in = match fac {
                MulFactor::Var(fv) => syms.contains(fv),
                MulFactor::Const(_) => false,
            };
            if syms.contains(lhs) || syms.contains(rhs) || fac_in {
                added |= syms.insert(lhs.clone());
                added |= syms.insert(rhs.clone());
                if let MulFactor::Var(fv) = fac {
                    added |= syms.insert(fv.clone());
                }
            }
        }
    }

    let mut full = String::new();
    let _ = writeln!(&mut full, "(set-logic QF_NIA)");
    for s in &syms {
        let _ = writeln!(&mut full, "(declare-const {s} Int)");
    }

    let mut asserts: BTreeSet<String> = BTreeSet::new();
    for s in &syms {
        let (lo, hi) = env.dbm.interval(s);
        if lo > i64::MIN as i128 / 2 {
            asserts.insert(format!("(assert (>= {s} {}))", smt_int_audit(lo)));
        }
        if hi < i64::MAX as i128 / 2 {
            asserts.insert(format!("(assert (<= {s} {}))", smt_int_audit(hi)));
        }
    }
    for u in &syms {
        for v in &syms {
            if u != v {
                if let Some(d) = env.dbm.max_diff(u, v) {
                    if d > i64::MIN as i128 / 2 && d < i64::MAX as i128 / 2 {
                        asserts.insert(format!("(assert (<= (- {u} {v}) {}))", smt_int_audit(d)));
                    }
                }
            }
        }
    }
    for (a, b, c) in &env.dbm.sum_le {
        if syms.contains(a) && syms.contains(b) && syms.contains(c) {
            asserts.insert(format!("(assert (<= (+ {a} {b}) {c}))"));
        }
    }
    for (lhs, rhs, fac, is_eq) in &env.dbm.mul_le {
        let fac_s = match fac {
            MulFactor::Var(fv) if syms.contains(fv) => fv.clone(),
            MulFactor::Const(c) => smt_int_audit(*c),
            _ => continue,
        };
        if syms.contains(lhs) && syms.contains(rhs) {
            let op_s = if *is_eq { "=" } else { "<=" };
            asserts.insert(format!("(assert ({op_s} {lhs} (* {rhs} {fac_s})))"));
        }
    }
    for (lhs, rhs, fac) in &env.dbm.mul_ge {
        let fac_s = match fac {
            MulFactor::Var(fv) if syms.contains(fv) => fv.clone(),
            MulFactor::Const(c) => smt_int_audit(*c),
            _ => continue,
        };
        if syms.contains(lhs) && syms.contains(rhs) {
            asserts.insert(format!("(assert (>= {lhs} (* {rhs} {fac_s})))"));
        }
    }
    for a in &asserts {
        let _ = writeln!(&mut full, "{a}");
    }
    let _ = writeln!(&mut full, "(assert (not (and (>= {idx_smt} 0) (< {idx_smt} {len_node}))))");
    let _ = writeln!(&mut full, "(check-sat)");
    Some(full)
}

fn find_z3_bin_audit() -> Option<String> {
    if let Ok(p) = std::env::var("NYTRO_SMT_SOLVER") {
        if !p.trim().is_empty() && std::path::Path::new(&p).is_file() {
            return Some(p);
        }
    }
    for cand in ["/opt/homebrew/bin/z3", "/usr/local/bin/z3", "/usr/bin/z3"] {
        if std::path::Path::new(cand).is_file() {
            return Some(cand.to_string());
        }
    }
    if Command::new("z3").arg("--version").output().map(|o| o.status.success()).unwrap_or(false) {
        return Some("z3".to_string());
    }
    None
}

fn run_z3_unsat_audit(smt2: &str) -> bool {
    let Some(z3) = find_z3_bin_audit() else {
        return false;
    };
    let Ok(mut child) = Command::new(z3)
        .args(["-in", "-T:2", "tactic.default_tactic=smt"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
    else {
        return false;
    };
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(smt2.as_bytes());
    }
    let Ok(out) = child.wait_with_output() else {
        return false;
    };
    if !out.status.success() {
        return false;
    }
    String::from_utf8_lossy(&out.stdout).trim() == "unsat"
}

fn vexpr_depends_on_batch_rows(e: &VExpr, tainted: &HashSet<String>) -> bool {
    match e {
        VExpr::Rows(_) => true,
        VExpr::Var(v) => tainted.contains(v),
        VExpr::Index { index, .. } => vexpr_depends_on_batch_rows(index, tainted),
        VExpr::Index2D { row, col, .. } => {
            vexpr_depends_on_batch_rows(row, tainted) || vexpr_depends_on_batch_rows(col, tainted)
        }
        VExpr::Index3D { i0, i1, i2, .. } => {
            vexpr_depends_on_batch_rows(i0, tainted)
                || vexpr_depends_on_batch_rows(i1, tainted)
                || vexpr_depends_on_batch_rows(i2, tainted)
        }
        VExpr::UnaryNeg(inner) | VExpr::UnaryNot(inner) => vexpr_depends_on_batch_rows(inner, tainted),
        VExpr::BinOp { lhs, rhs, .. } => {
            vexpr_depends_on_batch_rows(lhs, tainted) || vexpr_depends_on_batch_rows(rhs, tainted)
        }
        VExpr::Call { args, .. } => args.iter().any(|a| vexpr_depends_on_batch_rows(a, tainted)),
        _ => false,
    }
}

fn check_vrow_body_batch_invariant(
    stmts: &[VStmt],
    row_var: &str,
    out_name: &str,
    tainted: &HashSet<String>,
    saw_out_write: &mut bool,
) -> Result<(), ()> {
    fn check_vexpr(e: &VExpr, row_var: &str, tainted: &HashSet<String>) -> Result<(), ()> {
        if vexpr_depends_on_batch_rows(e, tainted) {
            return Err(());
        }
        match e {
            VExpr::Index { index, .. } => check_vexpr(index, row_var, tainted),
            VExpr::Index2D { row, col, .. } => {
                if !matches!(row.as_ref(), VExpr::Var(v) if v == row_var) {
                    return Err(());
                }
                check_vexpr(col, row_var, tainted)
            }
            VExpr::Index3D { i0, i1, i2, .. } => {
                check_vexpr(i0, row_var, tainted)?;
                check_vexpr(i1, row_var, tainted)?;
                check_vexpr(i2, row_var, tainted)
            }
            VExpr::UnaryNeg(inner) | VExpr::UnaryNot(inner) => check_vexpr(inner, row_var, tainted),
            VExpr::BinOp { lhs, rhs, .. } => {
                check_vexpr(lhs, row_var, tainted)?;
                check_vexpr(rhs, row_var, tainted)
            }
            VExpr::Call { args, .. } => {
                for a in args {
                    check_vexpr(a, row_var, tainted)?;
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    for s in stmts {
        match s {
            VStmt::LocalArray { .. } | VStmt::Break | VStmt::Continue => {}
            VStmt::Let { value, .. } | VStmt::AugAssign { value, .. } => {
                check_vexpr(value, row_var, tainted)?;
            }
            VStmt::IndexAssign { buf, index, value, .. } => {
                if buf == out_name {
                    return Err(());
                }
                check_vexpr(index, row_var, tainted)?;
                check_vexpr(value, row_var, tainted)?;
            }
            VStmt::Index2DAssign { buf, row, col, value, .. } => {
                if !matches!(row, VExpr::Var(v) if v == row_var) {
                    return Err(());
                }
                if buf == out_name {
                    *saw_out_write = true;
                }
                check_vexpr(col, row_var, tainted)?;
                check_vexpr(value, row_var, tainted)?;
            }
            VStmt::Index3DAssign { buf, i0, i1, i2, value, .. } => {
                if buf == out_name {
                    return Err(());
                }
                check_vexpr(i0, row_var, tainted)?;
                check_vexpr(i1, row_var, tainted)?;
                check_vexpr(i2, row_var, tainted)?;
                check_vexpr(value, row_var, tainted)?;
            }
            VStmt::ForRange { start, end, body, .. } => {
                check_vexpr(start, row_var, tainted)?;
                check_vexpr(end, row_var, tainted)?;
                check_vrow_body_batch_invariant(body, row_var, out_name, tainted, saw_out_write)?;
            }
            VStmt::While { cond, body, .. } => {
                check_vexpr(cond, row_var, tainted)?;
                check_vrow_body_batch_invariant(body, row_var, out_name, tainted, saw_out_write)?;
            }
            VStmt::If { cond, then_body, else_body, .. } => {
                check_vexpr(cond, row_var, tainted)?;
                check_vrow_body_batch_invariant(then_body, row_var, out_name, tainted, saw_out_write)?;
                check_vrow_body_batch_invariant(else_body, row_var, out_name, tainted, saw_out_write)?;
            }
            VStmt::Return { value: Some(v), .. } => check_vexpr(v, row_var, tainted)?,
            VStmt::Return { value: None, .. } => {}
            VStmt::ReturnTuple { values, .. } => {
                for v in values {
                    check_vexpr(v, row_var, tainted)?;
                }
            }
        }
    }
    Ok(())
}

fn check_vfn_batch_invariant(body: &[VStmt], out_name: &str) -> Result<(), ()> {
    let mut tainted: HashSet<String> = HashSet::new();
    let mut saw_row_loop_writing_out = false;
    for s in body {
        match s {
            VStmt::LocalArray { .. }
            | VStmt::Break
            | VStmt::Continue
            | VStmt::Return { .. }
            | VStmt::ReturnTuple { .. } => {}
            VStmt::Let { name, value, .. } | VStmt::AugAssign { name, value, .. } => {
                if vexpr_depends_on_batch_rows(value, &tainted) {
                    tainted.insert(name.clone());
                }
            }
            VStmt::IndexAssign { buf, .. }
            | VStmt::Index2DAssign { buf, .. }
            | VStmt::Index3DAssign { buf, .. } => {
                if buf == out_name {
                    return Err(());
                }
            }
            VStmt::ForRange { var, body: loop_body, .. } => {
                let mut wrote_out = false;
                check_vrow_body_batch_invariant(loop_body, var, out_name, &tainted, &mut wrote_out)?;
                if wrote_out {
                    saw_row_loop_writing_out = true;
                }
            }
            VStmt::While { .. } | VStmt::If { .. } => return Err(()),
        }
    }
    if !saw_row_loop_writing_out {
        return Err(());
    }
    Ok(())
}

fn vexpr_is_secret(e: &VExpr, tainted: &HashSet<String>) -> bool {
    match e {
        VExpr::Int(_)
        | VExpr::Float(_)
        | VExpr::Bool(_)
        | VExpr::Len(_)
        | VExpr::Rows(_)
        | VExpr::Cols(_)
        | VExpr::Dim0(_)
        | VExpr::Dim1(_)
        | VExpr::Dim2(_) => false,
        VExpr::Var(v) => tainted.contains(v),
        VExpr::Index { buf, index } => tainted.contains(buf) || vexpr_is_secret(index, tainted),
        VExpr::Index2D { buf, row, col } => {
            tainted.contains(buf) || vexpr_is_secret(row, tainted) || vexpr_is_secret(col, tainted)
        }
        VExpr::Index3D { buf, i0, i1, i2 } => {
            tainted.contains(buf)
                || vexpr_is_secret(i0, tainted)
                || vexpr_is_secret(i1, tainted)
                || vexpr_is_secret(i2, tainted)
        }
        VExpr::BinOp { lhs, rhs, .. } => {
            vexpr_is_secret(lhs, tainted) || vexpr_is_secret(rhs, tainted)
        }
        VExpr::UnaryNeg(expr) | VExpr::UnaryNot(expr) => vexpr_is_secret(expr, tainted),
        VExpr::Call { args, .. } => args.iter().any(|a| vexpr_is_secret(a, tainted)),
    }
}

fn check_vexpr_ct(e: &VExpr, tainted: &HashSet<String>) -> Result<(), ()> {
    match e {
        VExpr::Int(_)
        | VExpr::Float(_)
        | VExpr::Bool(_)
        | VExpr::Var(_)
        | VExpr::Len(_)
        | VExpr::Rows(_)
        | VExpr::Cols(_)
        | VExpr::Dim0(_)
        | VExpr::Dim1(_)
        | VExpr::Dim2(_) => Ok(()),
        VExpr::Index { index, .. } => {
            check_vexpr_ct(index, tainted)?;
            if vexpr_is_secret(index, tainted) {
                return Err(());
            }
            Ok(())
        }
        VExpr::Index2D { row, col, .. } => {
            check_vexpr_ct(row, tainted)?;
            check_vexpr_ct(col, tainted)?;
            if vexpr_is_secret(row, tainted) || vexpr_is_secret(col, tainted) {
                return Err(());
            }
            Ok(())
        }
        VExpr::Index3D { i0, i1, i2, .. } => {
            check_vexpr_ct(i0, tainted)?;
            check_vexpr_ct(i1, tainted)?;
            check_vexpr_ct(i2, tainted)?;
            if vexpr_is_secret(i0, tainted)
                || vexpr_is_secret(i1, tainted)
                || vexpr_is_secret(i2, tainted)
            {
                return Err(());
            }
            Ok(())
        }
        VExpr::BinOp { op, lhs, rhs } => {
            check_vexpr_ct(lhs, tainted)?;
            check_vexpr_ct(rhs, tainted)?;
            if matches!(op.as_str(), "/" | "//" | "%")
                && (vexpr_is_secret(lhs, tainted) || vexpr_is_secret(rhs, tainted))
            {
                return Err(());
            }
            Ok(())
        }
        VExpr::UnaryNeg(expr) | VExpr::UnaryNot(expr) => check_vexpr_ct(expr, tainted),
        VExpr::Call { args, .. } => {
            for a in args {
                check_vexpr_ct(a, tainted)?;
            }
            Ok(())
        }
    }
}

fn check_vblock_ct(stmts: &[VStmt], tainted: &mut HashSet<String>) -> Result<(), ()> {
    for s in stmts {
        match s {
            VStmt::LocalArray { .. } | VStmt::Break | VStmt::Continue => {}
            VStmt::Let { name, value, .. } => {
                check_vexpr_ct(value, tainted)?;
                if vexpr_is_secret(value, tainted) {
                    tainted.insert(name.clone());
                }
            }
            VStmt::AugAssign { name, op, value, .. } => {
                check_vexpr_ct(value, tainted)?;
                if matches!(op.as_str(), "/" | "//" | "%")
                    && (tainted.contains(name) || vexpr_is_secret(value, tainted))
                {
                    return Err(());
                }
                if vexpr_is_secret(value, tainted) {
                    tainted.insert(name.clone());
                }
            }
            VStmt::IndexAssign { buf, index, value, .. } => {
                check_vexpr_ct(index, tainted)?;
                if vexpr_is_secret(index, tainted) {
                    return Err(());
                }
                check_vexpr_ct(value, tainted)?;
                if vexpr_is_secret(value, tainted) {
                    tainted.insert(buf.clone());
                }
            }
            VStmt::Index2DAssign { buf, row, col, value, .. } => {
                check_vexpr_ct(row, tainted)?;
                check_vexpr_ct(col, tainted)?;
                if vexpr_is_secret(row, tainted) || vexpr_is_secret(col, tainted) {
                    return Err(());
                }
                check_vexpr_ct(value, tainted)?;
                if vexpr_is_secret(value, tainted) {
                    tainted.insert(buf.clone());
                }
            }
            VStmt::Index3DAssign { buf, i0, i1, i2, value, .. } => {
                check_vexpr_ct(i0, tainted)?;
                check_vexpr_ct(i1, tainted)?;
                check_vexpr_ct(i2, tainted)?;
                if vexpr_is_secret(i0, tainted)
                    || vexpr_is_secret(i1, tainted)
                    || vexpr_is_secret(i2, tainted)
                {
                    return Err(());
                }
                check_vexpr_ct(value, tainted)?;
                if vexpr_is_secret(value, tainted) {
                    tainted.insert(buf.clone());
                }
            }
            VStmt::If { cond, then_body, else_body, .. } => {
                check_vexpr_ct(cond, tainted)?;
                if vexpr_is_secret(cond, tainted) {
                    return Err(());
                }
                let mut t1 = tainted.clone();
                let mut t2 = tainted.clone();
                check_vblock_ct(then_body, &mut t1)?;
                check_vblock_ct(else_body, &mut t2)?;
                for v in t1.into_iter().chain(t2.into_iter()) {
                    tainted.insert(v);
                }
            }
            VStmt::ForRange { start, end, body, .. } => {
                check_vexpr_ct(start, tainted)?;
                check_vexpr_ct(end, tainted)?;
                if vexpr_is_secret(start, tainted) || vexpr_is_secret(end, tainted) {
                    return Err(());
                }
                for _ in 0..=body.len() + 2 {
                    let before = tainted.len();
                    check_vblock_ct(body, tainted)?;
                    if tainted.len() == before {
                        break;
                    }
                }
            }
            VStmt::While { cond, body, .. } => {
                for _ in 0..=body.len() + 2 {
                    let before = tainted.len();
                    check_vexpr_ct(cond, tainted)?;
                    if vexpr_is_secret(cond, tainted) {
                        return Err(());
                    }
                    check_vblock_ct(body, tainted)?;
                    if tainted.len() == before {
                        break;
                    }
                }
            }
            VStmt::Return { value: Some(v), .. } => check_vexpr_ct(v, tainted)?,
            VStmt::Return { value: None, .. } => {}
            VStmt::ReturnTuple { values, .. } => {
                for v in values {
                    check_vexpr_ct(v, tainted)?;
                }
            }
        }
    }
    Ok(())
}

fn check_vfn_constant_time(body: &[VStmt], secret_params: &[String]) -> Result<(), ()> {
    let mut tainted: HashSet<String> = secret_params.iter().cloned().collect();
    check_vblock_ct(body, &mut tainted)
}
