//! Frozen `PyVIR` Intermediate Representation & Canonical Deterministic Serializer.
//!
//! `PyVIR` is the strict architectural boundary between:
//! - Frontend (`mvs_flux_liquid` Python surface syntax)
//! - Verifier (Tier-0 Flux liquid/relational verifier + `.pyrcert` / `.smt2` export)
//! - Backend (`v0` Rust/LLVM bounds-elided emitter; swappable in `v1` for `AEgraph`/Cranelift)

use std::fmt::{self, Write};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub line: usize,
    pub col: usize,
}

impl Span {
    pub const fn new(line: usize, col: usize) -> Self {
        Self { line, col }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ElemTy {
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

impl ElemTy {
    pub fn as_str(&self) -> &'static str {
        match self {
            ElemTy::F64 => "f64",
            ElemTy::F32 => "f32",
            ElemTy::F16 => "f16",
            ElemTy::BF16 => "bf16",
            ElemTy::I64 => "i64",
            ElemTy::I32 => "i32",
            ElemTy::I16 => "i16",
            ElemTy::I8 => "i8",
            ElemTy::U64 => "u64",
            ElemTy::U32 => "u32",
            ElemTy::U16 => "u16",
            ElemTy::U8 => "u8",
            ElemTy::Bool => "bool",
        }
    }

    pub fn byte_size(&self) -> usize {
        match self {
            ElemTy::F64 | ElemTy::I64 | ElemTy::U64 => 8,
            ElemTy::F32 | ElemTy::I32 | ElemTy::U32 => 4,
            ElemTy::F16 | ElemTy::BF16 | ElemTy::I16 | ElemTy::U16 => 2,
            ElemTy::I8 | ElemTy::U8 | ElemTy::Bool => 1,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Ty {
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
    Slice(ElemTy),
    MutSlice(ElemTy),
    Slice2D(ElemTy),
    MutSlice2D(ElemTy),
    Slice3D(ElemTy),
    MutSlice3D(ElemTy),
    Void,
}

impl Ty {
    pub fn is_slice(&self) -> bool {
        matches!(self, Ty::Slice(_) | Ty::MutSlice(_))
    }

    pub fn is_slice_2d(&self) -> bool {
        matches!(self, Ty::Slice2D(_) | Ty::MutSlice2D(_))
    }

    pub fn is_slice_3d(&self) -> bool {
        matches!(self, Ty::Slice3D(_) | Ty::MutSlice3D(_))
    }

    pub fn is_any_slice(&self) -> bool {
        self.is_slice() || self.is_slice_2d() || self.is_slice_3d()
    }

    pub fn is_mut_slice(&self) -> bool {
        matches!(self, Ty::MutSlice(_) | Ty::MutSlice2D(_) | Ty::MutSlice3D(_))
    }

    pub fn elem_ty(&self) -> Option<ElemTy> {
        match self {
            Ty::Slice(e)
            | Ty::MutSlice(e)
            | Ty::Slice2D(e)
            | Ty::MutSlice2D(e)
            | Ty::Slice3D(e)
            | Ty::MutSlice3D(e) => Some(*e),
            _ => None,
        }
    }

    pub fn is_int(&self) -> bool {
        matches!(
            self,
            Ty::I64 | Ty::I32 | Ty::I16 | Ty::I8 | Ty::U64 | Ty::U32 | Ty::U16 | Ty::U8
        )
    }

    pub fn is_float(&self) -> bool {
        matches!(self, Ty::F64 | Ty::F32 | Ty::F16 | Ty::BF16)
    }
}

/// Returns `true` iff `expr` is an untyped float literal (or negated float literal)
/// that converts cleanly to finite IEEE-754 `f32` (never overflowing to `+/-inf`).
pub fn is_f32_safe_float_lit(expr: &Expr) -> bool {
    match expr {
        Expr::Float(v, _) => v.is_finite() && (*v as f32).is_finite(),
        Expr::UnaryOp { op: UnaryOp::Neg, expr: inner, .. } => {
            matches!(inner.as_ref(), Expr::Float(v, _) if v.is_finite() && ((*v) as f32).is_finite())
        }
        _ => false,
    }
}

/// Shared float result type for binary ops and `min`/`max`:
/// preserves `Ty::F32` when an `f32`/`f16`/`bf16` operand is paired with an `f32`-finite
/// untyped float literal (e.g. `x_f32 + 1.0`, `max(x_f32, 0.0)`), while promoting
/// huge literals (e.g. `1e100`) or explicit `f64` operands to `Ty::F64`.
pub fn float_binop_ty(lt: Ty, rt: Ty, lhs: &Expr, rhs: &Expr) -> Ty {
    if (matches!(lt, Ty::F32 | Ty::F16 | Ty::BF16) && is_f32_safe_float_lit(rhs))
        || (matches!(rt, Ty::F32 | Ty::F16 | Ty::BF16) && is_f32_safe_float_lit(lhs))
    {
        Ty::F32
    } else if lt == Ty::F64 || rt == Ty::F64 {
        Ty::F64
    } else {
        Ty::F32
    }
}

impl fmt::Display for Ty {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Ty::I64 => write!(f, "i64"),
            Ty::I32 => write!(f, "i32"),
            Ty::I16 => write!(f, "i16"),
            Ty::I8 => write!(f, "i8"),
            Ty::F64 => write!(f, "f64"),
            Ty::F32 => write!(f, "f32"),
            Ty::F16 => write!(f, "f16"),
            Ty::BF16 => write!(f, "bf16"),
            Ty::U64 => write!(f, "u64"),
            Ty::U32 => write!(f, "u32"),
            Ty::U16 => write!(f, "u16"),
            Ty::U8 => write!(f, "u8"),
            Ty::Bool => write!(f, "bool"),
            Ty::Slice(e) => write!(f, "Slice[{}]", e.as_str()),
            Ty::MutSlice(e) => write!(f, "MutSlice[{}]", e.as_str()),
            Ty::Slice2D(e) => write!(f, "Slice2D[{}]", e.as_str()),
            Ty::MutSlice2D(e) => write!(f, "MutSlice2D[{}]", e.as_str()),
            Ty::Slice3D(e) => write!(f, "Slice3D[{}]", e.as_str()),
            Ty::MutSlice3D(e) => write!(f, "MutSlice3D[{}]", e.as_str()),
            Ty::Void => write!(f, "None"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    FloorDiv,
    Mod,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
    And,
    Or,
}

impl BinOp {
    pub fn as_str(&self) -> &'static str {
        match self {
            BinOp::Add => "+",
            BinOp::Sub => "-",
            BinOp::Mul => "*",
            BinOp::Div => "/",
            BinOp::FloorDiv => "//",
            BinOp::Mod => "%",
            BinOp::BitAnd => "&",
            BinOp::BitOr => "|",
            BinOp::BitXor => "^",
            BinOp::Shl => "<<",
            BinOp::Shr => ">>",
            BinOp::Lt => "<",
            BinOp::Le => "<=",
            BinOp::Gt => ">",
            BinOp::Ge => ">=",
            BinOp::Eq => "==",
            BinOp::Ne => "!=",
            BinOp::And => "and",
            BinOp::Or => "or",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnaryOp {
    Neg,
    Not,
}

#[derive(Clone, Debug)]
pub enum Expr {
    Int(i64, Span),
    Float(f64, Span),
    Bool(bool, Span),
    Var(String, Span),
    Len(String, Span),
    Rows(String, Span),
    Cols(String, Span),
    Dim0(String, Span),
    Dim1(String, Span),
    Dim2(String, Span),
    Index {
        buf: String,
        index: Box<Expr>,
        span: Span,
    },
    Index2D {
        buf: String,
        row: Box<Expr>,
        col: Box<Expr>,
        span: Span,
    },
    Index3D {
        buf: String,
        i0: Box<Expr>,
        i1: Box<Expr>,
        i2: Box<Expr>,
        span: Span,
    },
    BinOp {
        op: BinOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
        span: Span,
    },
    UnaryOp {
        op: UnaryOp,
        expr: Box<Expr>,
        span: Span,
    },
    Call {
        name: String,
        args: Vec<Expr>,
        span: Span,
    },
}

impl Expr {
    pub fn span(&self) -> Span {
        match self {
            Expr::Int(_, s)
            | Expr::Float(_, s)
            | Expr::Bool(_, s)
            | Expr::Var(_, s)
            | Expr::Len(_, s)
            | Expr::Rows(_, s)
            | Expr::Cols(_, s)
            | Expr::Dim0(_, s)
            | Expr::Dim1(_, s)
            | Expr::Dim2(_, s)
            | Expr::Index { span: s, .. }
            | Expr::Index2D { span: s, .. }
            | Expr::Index3D { span: s, .. }
            | Expr::BinOp { span: s, .. }
            | Expr::UnaryOp { span: s, .. }
            | Expr::Call { span: s, .. } => *s,
        }
    }

    pub fn format_canonical(&self) -> String {
        match self {
            Expr::Int(v, _) => v.to_string(),
            Expr::Float(v, _) => format!("{v:.17e}"),
            Expr::Bool(b, _) => b.to_string(),
            Expr::Var(name, _) => name.clone(),
            Expr::Len(buf, _) => format!("len({buf})"),
            Expr::Rows(buf, _) => format!("rows({buf})"),
            Expr::Cols(buf, _) => format!("cols({buf})"),
            Expr::Dim0(buf, _) => format!("dim0({buf})"),
            Expr::Dim1(buf, _) => format!("dim1({buf})"),
            Expr::Dim2(buf, _) => format!("dim2({buf})"),
            Expr::Index { buf, index, .. } => format!("{buf}[{}]", index.format_canonical()),
            Expr::Index2D { buf, row, col, .. } => {
                format!("{buf}[{}, {}]", row.format_canonical(), col.format_canonical())
            }
            Expr::Index3D { buf, i0, i1, i2, .. } => {
                format!(
                    "{buf}[{}, {}, {}]",
                    i0.format_canonical(),
                    i1.format_canonical(),
                    i2.format_canonical()
                )
            }
            Expr::BinOp { op, lhs, rhs, .. } => format!(
                "({} {} {})",
                lhs.format_canonical(),
                op.as_str(),
                rhs.format_canonical()
            ),
            Expr::UnaryOp { op, expr, .. } => match op {
                UnaryOp::Neg => format!("(-{})", expr.format_canonical()),
                UnaryOp::Not => format!("(not {})", expr.format_canonical()),
            },
            Expr::Call { name, args, .. } => {
                let a: Vec<String> = args.iter().map(|e| e.format_canonical()).collect();
                format!("{name}({})", a.join(", "))
            }
        }
    }
}

#[derive(Clone, Debug)]
pub enum Stmt {
    Requires(Expr, Span),
    Ensures(Expr, Span),
    Let {
        name: String,
        ty: Option<Ty>,
        value: Expr,
        span: Span,
    },
    LocalArray {
        name: String,
        elem: ElemTy,
        len: usize,
        span: Span,
    },
    AugAssign {
        name: String,
        op: BinOp,
        value: Expr,
        span: Span,
    },
    IndexAssign {
        buf: String,
        index: Expr,
        value: Expr,
        span: Span,
    },
    Index2DAssign {
        buf: String,
        row: Expr,
        col: Expr,
        value: Expr,
        span: Span,
    },
    Index3DAssign {
        buf: String,
        i0: Expr,
        i1: Expr,
        i2: Expr,
        value: Expr,
        span: Span,
    },
    ForRange {
        var: String,
        start: Expr,
        end: Expr,
        step: Option<i64>,
        parallel: bool,
        body: Vec<Stmt>,
        span: Span,
    },
    While {
        cond: Expr,
        invariants: Vec<Expr>,
        decreases: Option<Expr>,
        body: Vec<Stmt>,
        span: Span,
    },
    If {
        cond: Expr,
        then_body: Vec<Stmt>,
        else_body: Vec<Stmt>,
        span: Span,
    },
    Break(Span),
    Continue(Span),
    Return(Option<Expr>, Span),
    ReturnTuple(Vec<Expr>, Span),
}

impl Stmt {
    pub fn span(&self) -> Span {
        match self {
            Stmt::Requires(_, s)
            | Stmt::Ensures(_, s)
            | Stmt::Let { span: s, .. }
            | Stmt::LocalArray { span: s, .. }
            | Stmt::AugAssign { span: s, .. }
            | Stmt::IndexAssign { span: s, .. }
            | Stmt::Index2DAssign { span: s, .. }
            | Stmt::Index3DAssign { span: s, .. }
            | Stmt::ForRange { span: s, .. }
            | Stmt::While { span: s, .. }
            | Stmt::If { span: s, .. }
            | Stmt::Break(s)
            | Stmt::Continue(s)
            | Stmt::Return(_, s)
            | Stmt::ReturnTuple(_, s) => *s,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Param {
    pub name: String,
    pub ty: Ty,
    pub is_secret: bool,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StructDef {
    pub name: String,
    pub fields: Vec<(String, Ty)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StructParamGroup {
    pub param_name: String,
    pub struct_name: String,
    pub start_param_idx: usize,
    pub field_count: usize,
}

#[derive(Clone, Debug)]
pub struct Function {
    pub name: String,
    pub params: Vec<Param>,
    pub ret_ty: Ty,
    pub ret_tuple: Vec<Ty>,
    pub struct_params: Vec<StructParamGroup>,
    pub ret_struct: Option<String>,
    pub requires: Vec<(Expr, Span)>,
    pub ensures: Vec<(Expr, Span)>,
    pub body: Vec<Stmt>,
    pub span: Span,
}

impl Function {
    pub fn has_parallel_loop(&self) -> bool {
        fn stmts_has_par(stmts: &[Stmt]) -> bool {
            for s in stmts {
                match s {
                    Stmt::ForRange { parallel: true, .. } => return true,
                    Stmt::ForRange { body, .. } | Stmt::While { body, .. } => {
                        if stmts_has_par(body) {
                            return true;
                        }
                    }
                    Stmt::If { then_body, else_body, .. } => {
                        if stmts_has_par(then_body) || stmts_has_par(else_body) {
                            return true;
                        }
                    }
                    _ => {}
                }
            }
            false
        }
        stmts_has_par(&self.body)
    }
}

#[derive(Clone, Debug)]
pub struct Module {
    pub name: String,
    pub functions: Vec<Function>,
    pub structs: Vec<StructDef>,
}

impl Module {
    /// Deterministic canonical serialization of `PyVIR` used for cryptographic SHA-256
    /// binding between `.pyvir`, `.pyrcert`, and the compiled `.abi3.so` extension.
    pub fn to_canonical_pyvir(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(&mut out, "pyvir v1 module {}", self.name);
        for f in &self.functions {
            let params: Vec<String> = f
                .params
                .iter()
                .map(|p| {
                    if p.is_secret {
                        format!("{}: Secret[{}]", p.name, p.ty)
                    } else {
                        format!("{}: {}", p.name, p.ty)
                    }
                })
                .collect();
            let ret_str = if !f.ret_tuple.is_empty() {
                let ts: Vec<String> = f.ret_tuple.iter().map(|t| t.to_string()).collect();
                format!("Tuple[{}]", ts.join(", "))
            } else {
                f.ret_ty.to_string()
            };
            let _ = writeln!(
                &mut out,
                "fn {}({}) -> {} {{",
                f.name,
                params.join(", "),
                ret_str
            );
            for (r, _) in &f.requires {
                let _ = writeln!(&mut out, "  requires {};", r.format_canonical());
            }
            for (e, _) in &f.ensures {
                let _ = writeln!(&mut out, "  ensures {};", e.format_canonical());
            }
            write_stmts(&mut out, &f.body, 2);
            let _ = writeln!(&mut out, "}}");
        }
        out
    }
}

fn write_stmts(out: &mut String, stmts: &[Stmt], indent: usize) {
    let pad = " ".repeat(indent);
    for s in stmts {
        match s {
            Stmt::Requires(e, _) => {
                let _ = writeln!(out, "{pad}requires {};", e.format_canonical());
            }
            Stmt::Ensures(e, _) => {
                let _ = writeln!(out, "{pad}ensures {};", e.format_canonical());
            }
            Stmt::Let { name, ty, value, .. } => {
                if let Some(t) = ty {
                    let _ = writeln!(out, "{pad}let {name}: {t} = {};", value.format_canonical());
                } else {
                    let _ = writeln!(out, "{pad}{name} = {};", value.format_canonical());
                }
            }
            Stmt::LocalArray { name, elem, len, .. } => {
                let _ = writeln!(out, "{pad}local_array {name}: {}[{len}];", elem.as_str());
            }
            Stmt::AugAssign { name, op, value, .. } => {
                let _ = writeln!(out, "{pad}{name} {}= {};", op.as_str(), value.format_canonical());
            }
            Stmt::IndexAssign { buf, index, value, .. } => {
                let _ = writeln!(
                    out,
                    "{pad}{buf}[{}] = {};",
                    index.format_canonical(),
                    value.format_canonical()
                );
            }
            Stmt::Index2DAssign { buf, row, col, value, .. } => {
                let _ = writeln!(
                    out,
                    "{pad}{buf}[{}, {}] = {};",
                    row.format_canonical(),
                    col.format_canonical(),
                    value.format_canonical()
                );
            }
            Stmt::Index3DAssign { buf, i0, i1, i2, value, .. } => {
                let _ = writeln!(
                    out,
                    "{pad}{buf}[{}, {}, {}] = {};",
                    i0.format_canonical(),
                    i1.format_canonical(),
                    i2.format_canonical(),
                    value.format_canonical()
                );
            }
            Stmt::ForRange { var, start, end, step, parallel, body, .. } => {
                let rkw = if *parallel { "prange" } else { "range" };
                if let Some(st) = step {
                    let _ = writeln!(
                        out,
                        "{pad}for {var} in {rkw}({}, {}, {st}) {{",
                        start.format_canonical(),
                        end.format_canonical()
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "{pad}for {var} in {rkw}({}, {}) {{",
                        start.format_canonical(),
                        end.format_canonical()
                    );
                }
                write_stmts(out, body, indent + 2);
                let _ = writeln!(out, "{pad}}}");
            }
            Stmt::While { cond, invariants, decreases, body, .. } => {
                let _ = writeln!(out, "{pad}while {} {{", cond.format_canonical());
                for inv in invariants {
                    let _ = writeln!(out, "{pad}  invariant {}", inv.format_canonical());
                }
                if let Some(meas) = decreases {
                    let _ = writeln!(out, "{pad}  decreases {}", meas.format_canonical());
                }
                write_stmts(out, body, indent + 2);
                let _ = writeln!(out, "{pad}}}");
            }
            Stmt::If { cond, then_body, else_body, .. } => {
                let _ = writeln!(out, "{pad}if {} {{", cond.format_canonical());
                write_stmts(out, then_body, indent + 2);
                if else_body.is_empty() {
                    let _ = writeln!(out, "{pad}}}");
                } else {
                    let _ = writeln!(out, "{pad}}} else {{");
                    write_stmts(out, else_body, indent + 2);
                    let _ = writeln!(out, "{pad}}}");
                }
            }
            Stmt::Break(_) => {
                let _ = writeln!(out, "{pad}break;");
            }
            Stmt::Continue(_) => {
                let _ = writeln!(out, "{pad}continue;");
            }
            Stmt::Return(expr, _) => {
                if let Some(e) = expr {
                    let _ = writeln!(out, "{pad}return {};", e.format_canonical());
                } else {
                    let _ = writeln!(out, "{pad}return;");
                }
            }
            Stmt::ReturnTuple(exprs, _) => {
                let parts: Vec<String> = exprs.iter().map(|e| e.format_canonical()).collect();
                let _ = writeln!(out, "{pad}return ({});", parts.join(", "));
            }
        }
    }
}
