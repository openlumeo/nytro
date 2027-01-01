//! Independent Foundational `PyVIR` Semantic Witness Binder inside `nytro-checker` TCB.
//!
//! Closes BOTH classic proof-carrying-compiler soundness holes with zero compiler dependencies:
//! 1. **Omitted-obligation hole (`OBLIGATION_OMITTED`)**: every safety-critical site in canonical
//!    frozen `.pyvir` MUST have a matching rule at that exact point in `.pyrcert`.
//! 2. **Fabricated-witness / rule-swapping hole (`WITNESS_FABRICATED` / `WITNESS_MISMATCH`)**:
//!    instead of trusting `.pyrcert`'s claimed bounds, intervals, loop counts, tolerances, or
//!    GPU injectivity flags, this module independently parses `.pyvir` into a minimal private AST,
//!    runs the integer analysis (`int_range`) and the float analysis (`fp_range`) on it, and checks in
//!    lockstep that EVERY popped `.pyrcert` witness is what they derive at that exact program point.

use std::collections::{HashMap, HashSet};
use std::io::Write as _;
use std::process::{Command, Stdio};
use std::rc::Rc;

use crate::fp_range::{FnReport, StmtReport, analyze_fn, conjuncts, elem_ty, stmt_line, write_target};
use crate::int_range::{Check, Failure};
use crate::sha256::sha256_hex;
use crate::{CheckError, err};

/// Structured, pre-checked `.pyrcert` proof rule collected by `nytro-checker`.
#[derive(Clone, Debug)]
pub enum CertRule {
    NonVacuous {
        witness: HashMap<String, i128>,
        checks: HashSet<String>,
        line: usize,
    },
    /// An integer obligation (`BOUNDS_*`, `OVERFLOW_*`, `DIV_NONZERO_INT`, `WHILE_TERM`), as written
    /// after `RULE`. `int_range` derives the only text that is accepted.
    Int {
        text: String,
        line: usize,
    },
    LogDomainF64 {
        sign: String,
        line: usize,
    },
    DivNonzeroF64 {
        sign: String,
        line: usize,
    },
    PostInt {
        witness: String,
        line: usize,
    },
    PostF64 {
        /// `OP <op> BOUND <c> RET <lo> <hi>`
        witness: String,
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
    fn kind_name(&self) -> &str {
        match self {
            CertRule::NonVacuous { .. } => "NON_VACUOUS",
            CertRule::Int { text, .. } => text.split(' ').next().unwrap_or(""),
            CertRule::LogDomainF64 { .. } => "LOG_DOMAIN_F64",
            CertRule::DivNonzeroF64 { .. } => "DIV_NONZERO_F64",
            CertRule::PostInt { .. } => "POST_INT",
            CertRule::PostF64 { .. } => "POST_F64",
            CertRule::FloatReassocHigham { .. } => "FLOAT_REASSOC_HIGHAM",
            CertRule::GpuRaceFree { .. } => "GPU_RACE_FREE",
            CertRule::ParRaceFree { .. } => "PAR_RACE_FREE",
            CertRule::FpFinite { .. } => "FP_FINITE",
            CertRule::BatchInvariant { .. } => "BATCH_INVARIANT",
            CertRule::ConstantTime { .. } => "CONSTANT_TIME",
            CertRule::AegraphRewrite { .. } => "AEGRAPH_REWRITE",
        }
    }

    fn line(&self) -> usize {
        match self {
            CertRule::NonVacuous { line, .. }
            | CertRule::Int { line, .. }
            | CertRule::LogDomainF64 { line, .. }
            | CertRule::DivNonzeroF64 { line, .. }
            | CertRule::PostInt { line, .. }
            | CertRule::PostF64 { line, .. }
            | CertRule::FloatReassocHigham { line, .. }
            | CertRule::GpuRaceFree { line, .. }
            | CertRule::ParRaceFree { line, .. }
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
pub(crate) enum VElem {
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
pub(crate) enum VTy {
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
    pub(crate) fn is_int(self) -> bool {
        matches!(
            self,
            VTy::I64 | VTy::I32 | VTy::I16 | VTy::I8 | VTy::U64 | VTy::U32 | VTy::U16 | VTy::U8
        )
    }
    pub(crate) fn is_float(self) -> bool {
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
    pub(crate) fn is_mut_slice(self) -> bool {
        matches!(self, VTy::MutSlice(_) | VTy::MutSlice2D(_) | VTy::MutSlice3D(_))
    }
    pub(crate) fn elem(self) -> Option<VElem> {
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
pub(crate) enum VExpr {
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

pub(crate) fn float_binop_vty(lt: VTy, rt: VTy, lhs: &VExpr, rhs: &VExpr) -> VTy {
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
pub(crate) enum VStmt {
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
pub(crate) struct VFn {
    pub(crate) name: String,
    start_line: usize,
    pub(crate) params: Vec<(String, VTy)>,
    secret_params: Vec<String>,
    pub(crate) requires: Vec<(VExpr, usize)>,
    pub(crate) ensures: Vec<(VExpr, usize)>,
    /// Return types; one per element for a tuple.
    pub(crate) ret: Vec<VTy>,
    pub(crate) body: Vec<VStmt>,
}

pub(crate) fn parse_pyvir_module(text: &str) -> Result<Vec<VFn>, CheckError> {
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
            let ret = parse_return_types(rest, ln)?;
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
                ret,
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

/// `... -> f64 {` or `... -> Tuple[f64, i64] {`
fn parse_return_types(rest: &str, ln: usize) -> Result<Vec<VTy>, CheckError> {
    let (_, ret) = rest.rsplit_once("->").ok_or_else(|| err(ln, "malformed PyVIR fn header"))?;
    let ret = ret.trim().trim_end_matches('{').trim();
    let parts = ret.strip_prefix("Tuple[").and_then(|r| r.strip_suffix(']')).unwrap_or(ret);
    parts.split(',').map(|t| parse_ty(t.trim(), ln)).collect()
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
            let Some((_, enss)) = specs.as_mut() else {
                return Err(err(ln, "UNPROVED_POSTCONDITION: `ensures` inside a nested block"));
            };
            enss.push((expr, ln));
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
        if let Some((lhs, op, rhs)) = split_top_binop(inner) {
            return Ok(VExpr::BinOp {
                op: op.to_string(),
                lhs: Box::new(parse_expr(lhs, ln)?),
                rhs: Box::new(parse_expr(rhs, ln)?),
            });
        }
        if let Some(u) = inner.strip_prefix('-') {
            return Ok(VExpr::UnaryNeg(Box::new(parse_expr(u, ln)?)));
        }
        if let Some(u) = inner.strip_prefix("not ") {
            return Ok(VExpr::UnaryNot(Box::new(parse_expr(u, ln)?)));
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
// 2. Environment of the walk. All value ranges come from `fp_range` and `int_range`.
// ============================================================================

#[derive(Clone, Debug)]
struct AuditEnv {
    types: HashMap<String, VTy>,
    fp_reassoc_tol: Option<f64>,
    gpu_grid_var: Option<String>,
    /// Results of the range analyses by PyVIR line.
    fp_ranges: Rc<HashMap<usize, StmtReport>>,
}

impl AuditEnv {
    /// Why value `idx` written or returned at `line` is not proved finite (`None` if it is).
    fn non_finite(&self, line: usize, idx: usize) -> Option<&str> {
        let Some(report) = self.fp_ranges.get(&line) else { return Some("the range analysis has no result for this line") };
        report.non_finite.iter().find(|(i, _)| *i == idx).map(|(_, why)| why.as_str())
    }
}

#[derive(Clone, Debug)]
enum MulFactor {
    Var(String),
    Const(i128),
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
    let FnReport { stmts, unchecked, vacuous, reused } = analyze_fn(vfn, false);
    if let Some((i, why)) = reused {
        return Err(err(stmts[i].line.max(vfn.start_line), format!("NAME_REUSED: function `{}`: {why}", vfn.name)));
    }
    let mut env = AuditEnv {
        types: vfn.params.iter().cloned().collect(),
        fp_reassoc_tol: None,
        gpu_grid_var: None,
        fp_ranges: Rc::new(stmts.into_iter().map(|r| (r.line, r)).collect()),
    };
    let mut required_precond_strs = Vec::new();
    for (req, ln) in &vfn.requires {
        read_precondition(&mut env, req, &mut required_precond_strs, *ln)?;
    }
    if vacuous {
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
    audit_block(&mut env, &vfn.body, &vfn.ensures, false, &mut cur, &mut saw_higham)?;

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
    for (ens, ln) in vfn.ensures.iter().flat_map(|(e, ln)| conjuncts(e).into_iter().map(move |c| (c, ln))) {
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

    // Every other clause was checked at each `return` or write, unless it is listed here.
    if let Some((clause, why)) = unchecked.first() {
        return Err(err(vfn.start_line, format!("UNPROVED_POSTCONDITION: `ensures` clause {} of function `{}`: {why}", clause + 1, vfn.name)));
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
    in_loop: bool,
    cur: &mut RuleCursor<'_>,
    saw_higham: &mut bool,
) -> Result<(), CheckError> {
    for stmt in stmts {
        if matches!(stmt, VStmt::Break | VStmt::Continue) {
            return Ok(());
        }
        let line = stmt_line(stmt);
        let report = env.fp_ranges.get(&line).ok_or_else(|| err(line, "statement without a range report"))?;
        // Code that cannot run needs no proof, and nothing after it in this block can run.
        if !report.ints.reachable {
            return Ok(());
        }
        bind_ints(&report.ints.checks, line, cur)?;
        audit_stmt(env, stmt, ensures, in_loop, cur, saw_higham)?;
    }
    Ok(())
}

/// Binds the integer obligations of one statement to the rules that `int_range` derives for them.
fn bind_ints(checks: &[Check], line: usize, cur: &mut RuleCursor<'_>) -> Result<(), CheckError> {
    for check in checks {
        let not_proved = |f: &Failure| err(line, format!("WITNESS_FABRICATED: PyVIR line {line} is not proved: {} ({})", f.message, f.detail));
        let (expected, vc) = match (&check.rule, &check.vc) {
            (Ok(rule), _) => (rule.clone(), None),
            // Only an SMT solver may still prove it.
            (Err(Failure { buf: Some(buf), .. }), Some(vc)) => (format!("BOUNDS_SMT {buf} VC_SHA256 {}", sha256_hex(vc.text.as_bytes())), Some(vc)),
            (Err(f), _) => return Err(not_proved(f)),
        };
        let rule = cur.pop(&expected, line)?;
        let kind = expected.split(' ').next().unwrap_or("");
        let text = match rule {
            CertRule::Int { text, .. } if rule.kind_name() == kind => text,
            _ => {
                if let (Err(f), CertRule::Int { .. }) = (&check.rule, rule) {
                    return Err(not_proved(f));
                }
                return Err(err(
                    rule.line(),
                    format!("OBLIGATION_OMITTED: expected `{expected}` at PyVIR line {line}, found `{}`", rule.kind_name()),
                ));
            }
        };
        if *text != expected {
            let buf = |t: &str| t.split(' ').nth(1).map(str::to_string);
            let code = if kind.starts_with("BOUNDS") && buf(text) != buf(&expected) { "WITNESS_MISMATCH" } else { "WITNESS_FABRICATED" };
            return Err(err(rule.line(), format!("{code}: certificate claims `{text}` at PyVIR line {line}, but the analysis gives `{expected}`")));
        }
        if let (Some(vc), Err(f)) = (vc, &check.rule) {
            if !run_z3_unsat_audit(&vc.script()) {
                return Err(not_proved(f));
            }
        }
    }
    Ok(())
}

fn audit_stmt(
    env: &mut AuditEnv,
    stmt: &VStmt,
    ensures: &[(VExpr, usize)],
    in_loop: bool,
    cur: &mut RuleCursor<'_>,
    saw_higham: &mut bool,
) -> Result<(), CheckError> {
    match stmt {
        VStmt::Break | VStmt::Continue => Ok(()),
        VStmt::LocalArray { name, elem, .. } => {
            env.types.insert(name.clone(), VTy::MutSlice(*elem));
            Ok(())
        }
        VStmt::Let { name, ty, value, line } => {
            let vty = audit_expr(env, value, *line, cur)?;
            env.types.insert(name.clone(), ty.unwrap_or(vty));
            Ok(())
        }
        VStmt::AugAssign { name, value, line, .. } => {
            if !env.types.contains_key(name) {
                return Err(err(*line, format!("unbound variable `{name}` in PyVIR")));
            }
            audit_expr(env, value, *line, cur)?;
            Ok(())
        }
        VStmt::IndexAssign { buf, value, line, .. } | VStmt::Index2DAssign { buf, value, line, .. } | VStmt::Index3DAssign { buf, value, line, .. } => {
            audit_expr(env, &write_target(stmt), *line, cur)?;
            if !env.types.get(buf).is_some_and(|t| t.is_mut_slice()) {
                return Err(err(*line, format!("IMMUTABLE_WRITE_IN_PYVIR: write to read-only buffer `{buf}`")));
            }
            audit_expr(env, value, *line, cur)?;
            bind_ensured_buf_finite(ensures, env, buf, *line, cur)
        }
        VStmt::ForRange { var, start, end, parallel, body, line, .. } => {
            audit_expr(env, start, *line, cur)?;
            audit_expr(env, end, *line, cur)?;
            let mut body_env = env.clone();
            body_env.types.insert(var.clone(), VTy::I64);
            audit_block(&mut body_env, body, ensures, true, cur, saw_higham)?;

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
            if env.gpu_grid_var.is_some() && !in_loop {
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
                if let Some(sum_line) = detect_pure_f64_sum_loop(body, env) {
                    if env.fp_ranges.get(&sum_line).is_some_and(|r| r.addend_nonneg) {
                        let rule = cur.pop("FLOAT_REASSOC_HIGHAM", *line)?;
                        match rule {
                            CertRule::FloatReassocHigham { max_n, lanes, tol, line: rln } => {
                                let act_max_n = env.fp_ranges.get(line).map_or(u64::MAX, |r| r.ints.iterations.clamp(0, u64::MAX as i128) as u64);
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

            Ok(())
        }
        VStmt::While { cond, invariants, decreases, body, line } => {
            for e in invariants.iter().chain([cond]).chain(decreases) {
                audit_expr(env, e, *line, cur)?;
            }
            audit_block(&mut env.clone(), body, ensures, in_loop, cur, saw_higham)
        }
        VStmt::If { cond, then_body, else_body, line } => {
            audit_expr(env, cond, *line, cur)?;
            let (mut then_env, mut else_env) = (env.clone(), env.clone());
            audit_block(&mut then_env, then_body, ensures, in_loop, cur, saw_higham)?;
            audit_block(&mut else_env, else_body, ensures, in_loop, cur, saw_higham)?;
            // If only one branch goes on, its variables stay defined.
            let skipped = |b: &[VStmt]| b.first().is_some_and(|s| !matches!(s, VStmt::Break | VStmt::Continue) && !env.fp_ranges.get(&stmt_line(s)).is_some_and(|r| r.ints.reachable));
            let ends = |b: &[VStmt]| skipped(b) || block_always_exits(b);
            match (ends(then_body), ends(else_body)) {
                (true, false) => *env = else_env,
                (false, true) => *env = then_env,
                _ => {}
            }
            Ok(())
        }
        VStmt::Return { value, line } => {
            if let Some(expr) = value {
                audit_expr(env, expr, *line, cur)?;
                bind_ensures(ensures, env, 0, None, *line, cur)?;
            }
            Ok(())
        }
        VStmt::ReturnTuple { values, line } => {
            for (idx, expr) in values.iter().enumerate() {
                audit_expr(env, expr, *line, cur)?;
                let target = format!("__pyr_ret_{idx}");
                bind_ensures(ensures, env, idx, Some(&target), *line, cur)?;
            }
            Ok(())
        }
    }
}

/// Returns the type of `expr` and binds the rules of its floating-point operations.
fn audit_expr(env: &AuditEnv, expr: &VExpr, line: usize, cur: &mut RuleCursor<'_>) -> Result<VTy, CheckError> {
    let buffer = |buf: &str, what: &str, ok: fn(VTy) -> bool| match env.types.get(buf) {
        Some(t) if ok(*t) => Ok(*t),
        _ => Err(err(line, format!("{what} on `{buf}`, which has no such dimensions in PyVIR"))),
    };
    let element = |t: VTy| t.elem().map(elem_ty).ok_or_else(|| err(line, "element type missing in PyVIR"));
    match expr {
        VExpr::Int(_) => Ok(VTy::I64),
        VExpr::Float(_) => Ok(VTy::F64),
        VExpr::Bool(_) => Ok(VTy::Bool),
        VExpr::Var(name) => env.types.get(name).copied().ok_or_else(|| err(line, format!("undefined variable `{name}` in PyVIR"))),
        VExpr::Len(buf) => buffer(buf, "`len`", VTy::is_slice).map(|_| VTy::I64),
        VExpr::Rows(buf) | VExpr::Cols(buf) => buffer(buf, "`rows`/`cols`", VTy::is_slice_2d).map(|_| VTy::I64),
        VExpr::Dim0(buf) | VExpr::Dim1(buf) | VExpr::Dim2(buf) => buffer(buf, "`dim0`/`dim1`/`dim2`", VTy::is_slice_3d).map(|_| VTy::I64),
        VExpr::Index { buf, index } => {
            audit_expr(env, index, line, cur)?;
            element(buffer(buf, "1D index", |t| t.elem().is_some())?)
        }
        VExpr::Index2D { buf, row, col } => {
            audit_expr(env, row, line, cur)?;
            audit_expr(env, col, line, cur)?;
            element(buffer(buf, "2D index", VTy::is_slice_2d)?)
        }
        VExpr::Index3D { buf, i0, i1, i2 } => {
            for i in [i0, i1, i2] {
                audit_expr(env, i, line, cur)?;
            }
            element(buffer(buf, "3D index", VTy::is_slice_3d)?)
        }
        VExpr::UnaryNeg(inner) => {
            let ty = audit_expr(env, inner, line, cur)?;
            Ok(if ty.is_int() { VTy::I64 } else { math_ty(ty) })
        }
        VExpr::UnaryNot(inner) => audit_expr(env, inner, line, cur).map(|_| VTy::Bool),
        VExpr::BinOp { op, lhs, rhs } => {
            let lt = audit_expr(env, lhs, line, cur)?;
            let rt = audit_expr(env, rhs, line, cur)?;
            if matches!(op.as_str(), "<" | "<=" | ">" | ">=" | "==" | "!=" | "and" | "or") {
                return Ok(VTy::Bool);
            }
            if lt.is_float() || rt.is_float() {
                let res_ty = float_binop_vty(lt, rt, lhs, rhs);
                if op == "/" {
                    let rule = cur.pop("DIV_NONZERO_F64", line)?;
                    let proved = env.fp_ranges.get(&line).and_then(|r| r.divisors.clone().ok());
                    match rule {
                        CertRule::DivNonzeroF64 { sign, .. } if proved == Some(sign.as_str()) => {}
                        CertRule::DivNonzeroF64 { sign, line: rln } => {
                            return Err(err(
                                *rln,
                                format!("WITNESS_FABRICATED: DIV_NONZERO_F64 claims `{sign}` at PyVIR line {line}, but the divisors are proved `{proved:?}`"),
                            ));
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
                return Ok(res_ty);
            }
            Ok(if lt == VTy::U64 || rt == VTy::U64 { VTy::U64 } else { VTy::I64 })
        }
        VExpr::Call { name, args } => {
            let tys = args.iter().map(|a| audit_expr(env, a, line, cur)).collect::<Result<Vec<_>, _>>()?;
            match (name.as_str(), &tys[..]) {
                ("sqrt", &[at]) => {
                    if !env.fp_ranges.get(&line).is_some_and(|r| r.sqrt_args.is_ok()) {
                        return Err(err(
                            line,
                            format!("WITNESS_FABRICATED: `sqrt(...)` argument not proved non-negative at PyVIR line {line}"),
                        ));
                    }
                    Ok(math_ty(at))
                }
                ("log", &[at]) => {
                    let proved = env.fp_ranges.get(&line).and_then(|r| r.log_args.clone().ok());
                    let rule = cur.pop("LOG_DOMAIN_F64", line)?;
                    match rule {
                        CertRule::LogDomainF64 { sign, .. } if proved == Some(sign.as_str()) => Ok(math_ty(at)),
                        CertRule::LogDomainF64 { sign, line: rln } => Err(err(
                            *rln,
                            format!("WITNESS_FABRICATED: LOG_DOMAIN_F64 claims `{sign}` at PyVIR line {line}, but the arguments are proved `{proved:?}`"),
                        )),
                        other => Err(err(
                            other.line(),
                            format!(
                                "OBLIGATION_OMITTED: expected LOG_DOMAIN_F64 at PyVIR line {line}, found `{}`",
                                other.kind_name()
                            ),
                        )),
                    }
                }
                ("exp" | "tanh" | "sin" | "cos", &[at]) => Ok(math_ty(at)),
                ("abs", &[t]) => Ok(if !t.is_float() { VTy::I64 } else { math_ty(t) }),
                ("isfinite" | "isnan" | "isinf", [_]) => Ok(VTy::Bool),
                ("f32" | "u32_to_f32" | "fp8_e4m3_to_f32", [_]) => Ok(VTy::F32),
                ("f64" | "float", [_]) => Ok(VTy::F64),
                ("f16", [_]) => Ok(VTy::F16),
                ("bf16", [_]) => Ok(VTy::BF16),
                ("i64" | "int" | "u32" | "popcount" | "ctz", [_]) | ("ushr", [_, _]) => Ok(VTy::I64),
                ("i32", [_]) => Ok(VTy::I32),
                ("i16", [_]) => Ok(VTy::I16),
                ("i8", [_]) => Ok(VTy::I8),
                ("u64", [_]) => Ok(VTy::U64),
                ("f32_to_u32", [_]) => Ok(VTy::U32),
                ("u16", [_]) => Ok(VTy::U16),
                ("u8", [_]) => Ok(VTy::U8),
                ("bitrev", [_, _]) => match const_int(&args[1]) {
                    Some(1..=16) => Ok(VTy::I64),
                    _ => Err(err(line, "WITNESS_FABRICATED: bitrev nbits must be a constant in 1..=16")),
                },
                ("min" | "max", &[lt, rt]) => Ok(if lt.is_float() || rt.is_float() { float_binop_vty(lt, rt, &args[0], &args[1]) } else { VTy::I64 }),
                _ => Err(err(line, format!("unsupported builtin call `{name}` in PyVIR"))),
            }
        }
    }
}

fn math_ty(arg: VTy) -> VTy {
    if matches!(arg, VTy::F32 | VTy::F16 | VTy::BF16) { VTy::F32 } else { VTy::F64 }
}

fn bind_ensured_buf_finite(
    ensures: &[(VExpr, usize)],
    env: &AuditEnv,
    buf: &str,
    line: usize,
    cur: &mut RuleCursor<'_>,
) -> Result<(), CheckError> {
    let needs_finite = ensures.iter().flat_map(|(e, _)| conjuncts(e)).any(|ens| {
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
    if let Some(why) = env.non_finite(line, 0) {
        return Err(err(
            line,
            format!("WITNESS_FABRICATED: write to `{buf}` at PyVIR line {line} not proved finite for `ensures(finite({buf}))`: {why}"),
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
    value: usize,
    target_var: Option<&str>,
    line: usize,
    cur: &mut RuleCursor<'_>,
) -> Result<(), CheckError> {
    let matches_target = |v: &str| match target_var {
        None => v == "result" || v == "ret",
        Some(t) => v == t,
    };
    let non_finite = env.non_finite(line, value);
    let posts = &env.fp_ranges.get(&line).ok_or_else(|| err(line, "return statement without a range report"))?.posts;
    for (clause, ens) in ensures.iter().flat_map(|(e, _)| conjuncts(e)).enumerate() {
        if let VExpr::Call { name, args } = ens {
            if name == "finite"
                && args.len() == 1
                && matches!(&args[0], VExpr::Var(v) if matches_target(v))
            {
                let rule = cur.pop("FP_FINITE", line)?;
                match rule {
                    CertRule::FpFinite { line: rln, .. } => {
                        if let Some(why) = non_finite {
                            return Err(err(
                                *rln,
                                format!("WITNESS_FABRICATED: FP_FINITE claimed at PyVIR line {line}, but return value is not proved finite: {why}"),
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
        if let Some(post) = posts.iter().find(|p| p.clause == clause && p.value == value) {
            let expected = post.witness.as_ref().map_err(|why| {
                err(line, format!("WITNESS_FABRICATED: postcondition at PyVIR line {line} is not proved: {why}"))
            })?;
            let rule = cur.pop(post.rule, line)?;
            match rule {
                CertRule::PostF64 { witness, .. } | CertRule::PostInt { witness, .. } if rule.kind_name() == post.rule => {
                    if witness != expected {
                        return Err(err(
                            rule.line(),
                            format!("WITNESS_FABRICATED: {} claims `{witness}` at PyVIR line {line}, but the range analysis gives `{expected}`", post.rule),
                        ));
                    }
                }
                other => {
                    return Err(err(
                        other.line(),
                        format!("OBLIGATION_OMITTED: expected {} at PyVIR line {line}, found `{}`", post.rule, other.kind_name()),
                    ));
                }
            }
        }
    }
    Ok(())
}

// ============================================================================
// 4. Semantic Helpers (Assumptions, GPU Injectivity, Higham Pure-Sum Detection)
// ============================================================================

/// Reads the preconditions that are not about ranges, and lists the conditions that the witness must check.
fn read_precondition(env: &mut AuditEnv, expr: &VExpr, checks: &mut Vec<String>, line: usize) -> Result<(), CheckError> {
    match expr {
        VExpr::BinOp { op, lhs, rhs } if op == "and" => {
            read_precondition(env, lhs, checks, line)?;
            read_precondition(env, rhs, checks, line)?;
        }
        VExpr::Call { name, args } if name == "gpu_grid" && args.len() == 1 => match &args[0] {
            VExpr::Var(v) => env.gpu_grid_var = Some(v.clone()),
            VExpr::Len(b) => env.gpu_grid_var = Some(format!("len_{b}")),
            _ => {}
        },
        VExpr::Call { name, args } if name == "fp_reassoc_tol" && args.len() == 1 => {
            if let Some(tol) = const_float(&args[0]) {
                if !tol.is_finite() || tol <= 0.0 {
                    return Err(err(line, "WITNESS_FABRICATED: non-positive fp_reassoc_tol in PyVIR"));
                }
                env.fp_reassoc_tol = Some(tol);
            }
        }
        VExpr::Call { name, args } if name == "all_in" && args.len() == 3 => {
            if let (VExpr::Var(buf), Some(lo), Some(hi)) = (&args[0], const_int(&args[1]), const_int(&args[2])) {
                if lo > hi {
                    return Err(err(line, format!("WITNESS_FABRICATED: vacuous all_in({buf}, {lo}, {hi}) in PyVIR")));
                }
            }
        }
        VExpr::BinOp { op, lhs, rhs } if matches!(op.as_str(), "<" | "<=" | ">" | ">=" | "==" | "!=") => {
            let is_float = |e: &VExpr| matches!(e, VExpr::Var(v) if env.types.get(v).is_some_and(|t| t.is_float()));
            if !is_float(lhs) && !is_float(rhs) {
                checks.extend(witness_check(op, lhs, rhs));
            }
        }
        _ => {}
    }
    Ok(())
}

/// The form in which NON_VACUOUS lists `lhs op rhs`, if it has one.
fn witness_check(op: &str, lhs: &VExpr, rhs: &VExpr) -> Option<String> {
    let flipped = match op {
        "<" => ">",
        "<=" => ">=",
        ">" => "<",
        ">=" => "<=",
        other => other,
    };
    match (extract_lin(lhs), extract_lin(rhs)) {
        (Some(Lin::VarPlus(u, 0)), Some(Lin::Const(c))) => Some(format!("{u}{op}{c}")),
        (Some(Lin::Const(c)), Some(Lin::VarPlus(u, 0))) => Some(format!("{u}{flipped}{c}")),
        (Some(Lin::VarPlus(u, 0)), Some(Lin::VarPlus(v, 0))) => Some(format!("{u}{op}{v}")),
        (Some(Lin::VarPlusVar(a, b, 0)), Some(Lin::VarPlus(lim, 0))) if matches!(op, "<=" | "<" | "==") => Some(format!("{a}+{b}{op}{lim}")),
        (Some(Lin::VarPlus(lim, 0)), Some(Lin::VarPlusVar(a, b, 0))) if matches!(op, ">=" | ">" | "==") => Some(format!("{a}+{b}{flipped}{lim}")),
        (left, right) => {
            // `a <= b * c`, `a == b * c` and `a >= b * c`, also with the sides swapped.
            let (a, (b, fac), op) = match (left, extract_mul_rhs(rhs), extract_mul_rhs(lhs), right) {
                (Some(Lin::VarPlus(a, 0)), Some(m), _, _) => (a, m, op),
                (_, _, Some(m), Some(Lin::VarPlus(a, 0))) => (a, m, flipped),
                _ => return None,
            };
            let fac = match fac {
                MulFactor::Var(v) => v,
                MulFactor::Const(c) => c.to_string(),
            };
            matches!(op, "<=" | "==" | ">=").then(|| format!("{a}{op}{b}*{fac}"))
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

/// Line of the only `s += e` in a loop body that does nothing else.
fn detect_pure_f64_sum_loop(body: &[VStmt], outer_env: &AuditEnv) -> Option<usize> {
    let mut found = None;
    for s in body {
        match s {
            VStmt::Let { .. } => {}
            VStmt::AugAssign { name, op, line, .. }
                if op == "+" && outer_env.types.get(name) == Some(&VTy::F64) =>
            {
                if found.is_some() {
                    return None;
                }
                found = Some(*line);
            }
            _ => return None,
        }
    }
    found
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

fn block_always_exits(stmts: &[VStmt]) -> bool {
    stmts
        .iter()
        .any(|s| matches!(s, VStmt::Return { .. } | VStmt::ReturnTuple { .. } | VStmt::Break | VStmt::Continue))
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
