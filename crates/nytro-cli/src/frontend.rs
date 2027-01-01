//! Indentation-aware Python `@verified` / `@nytro.verified` frontend parser.
//!
//! Extracts all functions decorated with `@verified` or `@nytro.verified` from
//! a standard `.py` file (ignoring surrounding Python imports, tests, or docstrings)
//! and lowers them directly into frozen `PyVIR`.

use std::collections::HashMap;

use crate::pyvir::{
    BinOp, ElemTy, Expr, Function, Module, Param, Span, Stmt, StructDef, StructParamGroup, Ty,
    UnaryOp,
};

#[derive(Clone, Debug, PartialEq)]
enum TokKind {
    Ident(String),
    Int(i64),
    Float(f64),
    Str(String),
    Newline,
    Indent,
    Dedent,
    LParen,
    RParen,
    LBracket,
    RBracket,
    Colon,
    Comma,
    Arrow,
    At,
    Dot,
    Plus,
    Minus,
    Star,
    Slash,
    SlashSlash,
    Percent,
    Amp,
    Pipe,
    Caret,
    Shl,
    Shr,
    Eq,
    EqEq,
    NotEq,
    Lt,
    Le,
    Gt,
    Ge,
    PlusEq,
    MinusEq,
    StarEq,
    PipeEq,
    CaretEq,
    Eof,
}

#[derive(Clone, Debug)]
struct Token {
    kind: TokKind,
    span: Span,
}

#[derive(Clone, Debug)]
pub struct ParseError {
    pub span: Span,
    pub message: String,
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "parse error at {}:{}: {}", self.span.line, self.span.col, self.message)
    }
}

/// Writes the type into the first assignment of each name, so that PyVIR shows what the backends use.
fn add_types(stmts: &mut [Stmt], types: &mut HashMap<String, Ty>) {
    for s in stmts {
        match s {
            Stmt::Let { name, ty, value, .. } => {
                if ty.is_none() && !types.contains_key(name) {
                    *ty = Some(crate::codegen_c_kernels::infer_expr_ty(value, types));
                }
                if let Some(t) = ty {
                    types.insert(name.clone(), *t);
                }
            }
            Stmt::LocalArray { name, elem, .. } => {
                types.insert(name.clone(), Ty::MutSlice(*elem));
            }
            Stmt::ForRange { var, body, .. } => {
                types.insert(var.clone(), Ty::I64);
                add_types(body, types);
            }
            Stmt::While { body, .. } => add_types(body, types),
            Stmt::If { then_body, else_body, .. } => {
                add_types(then_body, types);
                add_types(else_body, types);
            }
            _ => {}
        }
    }
}

pub fn parse_python_module(module_name: &str, src: &str) -> Result<Module, ParseError> {
    let tokens = tokenize(src)?;
    let mut parser = Parser {
        tokens,
        pos: 0,
        struct_defs: HashMap::new(),
        struct_order: Vec::new(),
        local_structs: HashMap::new(),
        struct_slices: HashMap::new(),
        current_ret_struct: None,
    };
    let mut module = parser.parse_module(module_name)?;
    crate::inline::inline_module_helpers(&mut module)?;
    for f in &mut module.functions {
        add_types(&mut f.body, &mut f.params.iter().map(|p| (p.name.clone(), p.ty)).collect());
    }
    Ok(module)
}

fn tokenize(src: &str) -> Result<Vec<Token>, ParseError> {
    let mut out = Vec::new();
    let mut indent_stack: Vec<usize> = vec![0];
    let mut paren_depth: usize = 0;
    let mut in_triple_quote: Option<u8> = None;
    let mut line_continued = false;

    for (line_idx, raw_line) in src.lines().enumerate() {
        let line_no = line_idx + 1;
        let bytes = raw_line.as_bytes();
        let mut i = 0usize;

        // If inside a multi-line triple-quoted Python docstring, skip until closing """ / '''
        if let Some(q) = in_triple_quote {
            while i + 2 < bytes.len() {
                if bytes[i] == q && bytes[i + 1] == q && bytes[i + 2] == q {
                    in_triple_quote = None;
                    i += 3;
                    break;
                }
                i += 1;
            }
            if in_triple_quote.is_some() {
                continue;
            }
            while i < bytes.len() && (bytes[i] == b' ' || bytes[i] == b'\t' || bytes[i] == b'\r') {
                i += 1;
            }
            if i >= bytes.len() || bytes[i] == b'#' {
                continue;
            }
        }

        while i < bytes.len() && (bytes[i] == b' ' || bytes[i] == b'\t') {
            i += 1;
        }
        // Skip empty / comment-only lines
        if i >= bytes.len() || bytes[i] == b'#' {
            continue;
        }

        // Indentation tracking (only when not inside brackets/parens or backslash continuation)
        if paren_depth == 0 && !line_continued {
            let indent = i;
            let cur = *indent_stack.last().unwrap();
            if indent > cur {
                indent_stack.push(indent);
                out.push(Token {
                    kind: TokKind::Indent,
                    span: Span::new(line_no, 1),
                });
            } else if indent < cur {
                while let Some(&top) = indent_stack.last() {
                    if indent < top {
                        indent_stack.pop();
                        out.push(Token {
                            kind: TokKind::Dedent,
                            span: Span::new(line_no, 1),
                        });
                    } else {
                        break;
                    }
                }
                if *indent_stack.last().unwrap() != indent {
                    return Err(ParseError {
                        span: Span::new(line_no, 1),
                        message: "inconsistent indentation".into(),
                    });
                }
            }
        }

        let mut ends_with_backslash = false;
        while i < bytes.len() {
            let b = bytes[i];
            if b == b' ' || b == b'\t' || b == b'\r' {
                i += 1;
                continue;
            }
            if b == b'\\' {
                // Python explicit backslash line continuation
                let mut k = i + 1;
                while k < bytes.len() && (bytes[k] == b' ' || bytes[k] == b'\t' || bytes[k] == b'\r') {
                    k += 1;
                }
                if k >= bytes.len() {
                    ends_with_backslash = true;
                    break;
                }
            }
            if b == b'#' {
                break;
            }
            let span = Span::new(line_no, i + 1);

            // Triple-quoted (single-line or multi-line) or single-quoted strings
            if b == b'"' || b == b'\'' {
                let quote = b;
                if i + 2 < bytes.len() && bytes[i + 1] == quote && bytes[i + 2] == quote {
                    i += 3;
                    let start = i;
                    let mut closed = false;
                    while i + 2 < bytes.len() {
                        if bytes[i] == quote && bytes[i + 1] == quote && bytes[i + 2] == quote {
                            closed = true;
                            break;
                        }
                        i += 1;
                    }
                    let s = raw_line[start..i.min(bytes.len())].to_string();
                    out.push(Token { kind: TokKind::Str(s), span });
                    if closed {
                        i = (i + 3).min(bytes.len());
                    } else {
                        in_triple_quote = Some(quote);
                        break;
                    }
                    continue;
                }
                i += 1;
                let start = i;
                while i < bytes.len() && bytes[i] != quote {
                    if bytes[i] == b'\\' && i + 1 < bytes.len() {
                        i += 2;
                    } else {
                        i += 1;
                    }
                }
                let s = raw_line[start..i].to_string();
                if i < bytes.len() {
                    i += 1;
                }
                out.push(Token { kind: TokKind::Str(s), span });
                continue;
            }

            // Identifiers & keywords
            if b.is_ascii_alphabetic() || b == b'_' {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                out.push(Token {
                    kind: TokKind::Ident(raw_line[start..i].to_string()),
                    span,
                });
                continue;
            }

            // Numbers (int, hex 0x.., float incl. 1e-6)
            if b.is_ascii_digit() {
                let start = i;
                if b == b'0' && i + 1 < bytes.len() && (bytes[i + 1] == b'x' || bytes[i + 1] == b'X') {
                    i += 2;
                    while i < bytes.len() && (bytes[i].is_ascii_hexdigit() || bytes[i] == b'_') {
                        i += 1;
                    }
                    let clean = raw_line[start + 2..i].replace('_', "");
                    let val = i64::from_str_radix(&clean, 16).map_err(|_| ParseError {
                        span,
                        message: format!("invalid hex literal `{}`", &raw_line[start..i]),
                    })?;
                    out.push(Token { kind: TokKind::Int(val), span });
                    continue;
                }
                let mut is_float = false;
                while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                    i += 1;
                }
                if i < bytes.len() && bytes[i] == b'.' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit() {
                    is_float = true;
                    i += 1;
                    while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                        i += 1;
                    }
                }
                if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
                    is_float = true;
                    i += 1;
                    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
                        i += 1;
                    }
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                }
                let clean = raw_line[start..i].replace('_', "");
                if is_float {
                    let v = clean.parse::<f64>().map_err(|_| ParseError {
                        span,
                        message: format!("invalid float literal `{clean}`"),
                    })?;
                    out.push(Token { kind: TokKind::Float(v), span });
                } else {
                    let v = clean.parse::<i64>().map_err(|_| ParseError {
                        span,
                        message: format!("invalid integer literal `{clean}`"),
                    })?;
                    out.push(Token { kind: TokKind::Int(v), span });
                }
                continue;
            }

            // Two-char operators
            let next = bytes.get(i + 1).copied();
            let two = match (b, next) {
                (b'-', Some(b'>')) => Some(TokKind::Arrow),
                (b'/', Some(b'/')) => Some(TokKind::SlashSlash),
                (b'<', Some(b'<')) => Some(TokKind::Shl),
                (b'>', Some(b'>')) => Some(TokKind::Shr),
                (b'=', Some(b'=')) => Some(TokKind::EqEq),
                (b'!', Some(b'=')) => Some(TokKind::NotEq),
                (b'<', Some(b'=')) => Some(TokKind::Le),
                (b'>', Some(b'=')) => Some(TokKind::Ge),
                (b'+', Some(b'=')) => Some(TokKind::PlusEq),
                (b'-', Some(b'=')) => Some(TokKind::MinusEq),
                (b'*', Some(b'=')) => Some(TokKind::StarEq),
                (b'|', Some(b'=')) => Some(TokKind::PipeEq),
                (b'^', Some(b'=')) => Some(TokKind::CaretEq),
                _ => None,
            };
            if let Some(kind) = two {
                out.push(Token { kind, span });
                i += 2;
                continue;
            }

            // Single-char operators & punctuation
            let kind = match b {
                b'(' => {
                    paren_depth += 1;
                    TokKind::LParen
                }
                b')' => {
                    paren_depth = paren_depth.saturating_sub(1);
                    TokKind::RParen
                }
                b'[' => {
                    paren_depth += 1;
                    TokKind::LBracket
                }
                b']' => {
                    paren_depth = paren_depth.saturating_sub(1);
                    TokKind::RBracket
                }
                b':' => TokKind::Colon,
                b',' => TokKind::Comma,
                b'@' => TokKind::At,
                b'.' => TokKind::Dot,
                b'+' => TokKind::Plus,
                b'-' => TokKind::Minus,
                b'*' => TokKind::Star,
                b'/' => TokKind::Slash,
                b'%' => TokKind::Percent,
                b'&' => TokKind::Amp,
                b'|' => TokKind::Pipe,
                b'^' => TokKind::Caret,
                b'=' => TokKind::Eq,
                b'<' => TokKind::Lt,
                b'>' => TokKind::Gt,
                other => {
                    // Ignore unknown top-level Python punctuation outside verified funcs?
                    return Err(ParseError {
                        span,
                        message: format!("unexpected character `{}`", other as char),
                    });
                }
            };
            out.push(Token { kind, span });
            i += 1;
        }

        line_continued = ends_with_backslash;
        if paren_depth == 0 && !ends_with_backslash {
            out.push(Token {
                kind: TokKind::Newline,
                span: Span::new(line_no, bytes.len() + 1),
            });
        }
    }

    while indent_stack.len() > 1 {
        indent_stack.pop();
        out.push(Token {
            kind: TokKind::Dedent,
            span: Span::new(src.lines().count() + 1, 1),
        });
    }
    out.push(Token {
        kind: TokKind::Eof,
        span: Span::new(src.lines().count() + 1, 1),
    });
    Ok(out)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DecoratorKind {
    Verified,
    VerifiedStruct,
    Dataclass,
    Other,
}

#[derive(Clone, Debug)]
struct StructSliceMeta {
    struct_name: String,
    uniform_elem: Option<ElemTy>,
    is_mut: bool,
}

fn scalar_ty_to_elem(ty: Ty) -> Option<ElemTy> {
    match ty {
        Ty::F64 => Some(ElemTy::F64),
        Ty::F32 => Some(ElemTy::F32),
        Ty::F16 => Some(ElemTy::F16),
        Ty::BF16 => Some(ElemTy::BF16),
        Ty::I64 => Some(ElemTy::I64),
        Ty::I32 => Some(ElemTy::I32),
        Ty::I16 => Some(ElemTy::I16),
        Ty::I8 => Some(ElemTy::I8),
        Ty::U64 => Some(ElemTy::U64),
        Ty::U32 => Some(ElemTy::U32),
        Ty::U16 => Some(ElemTy::U16),
        Ty::U8 => Some(ElemTy::U8),
        Ty::Bool => Some(ElemTy::Bool),
        _ => None,
    }
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    struct_defs: HashMap<String, Vec<(String, Ty)>>,
    struct_order: Vec<String>,
    local_structs: HashMap<String, String>,
    struct_slices: HashMap<String, StructSliceMeta>,
    current_ret_struct: Option<String>,
}

impl Parser {
    fn peek(&self) -> &Token {
        &self.tokens[self.pos.min(self.tokens.len() - 1)]
    }

    fn peek_at(&self, offset: usize) -> &Token {
        &self.tokens[(self.pos + offset).min(self.tokens.len() - 1)]
    }

    fn bump(&mut self) -> Token {
        let t = self.peek().clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        t
    }

    fn eat_newlines(&mut self) {
        while matches!(self.peek().kind, TokKind::Newline) {
            self.bump();
        }
    }

    fn expect(&mut self, expected: TokKind) -> Result<Token, ParseError> {
        let t = self.bump();
        if t.kind == expected {
            Ok(t)
        } else {
            Err(ParseError {
                span: t.span,
                message: format!("expected {:?}, got {:?}", expected, t.kind),
            })
        }
    }

    fn expect_ident(&mut self) -> Result<(String, Span), ParseError> {
        let t = self.bump();
        match t.kind {
            TokKind::Ident(s) => Ok((s, t.span)),
            other => Err(ParseError {
                span: t.span,
                message: format!("expected identifier, got {:?}", other),
            }),
        }
    }

    fn is_kw(&self, kw: &str) -> bool {
        matches!(&self.peek().kind, TokKind::Ident(s) if s == kw)
    }

    fn parse_module(&mut self, module_name: &str) -> Result<Module, ParseError> {
        let mut functions = Vec::new();
        loop {
            self.eat_newlines();
            if matches!(self.peek().kind, TokKind::Eof) {
                break;
            }
            if matches!(self.peek().kind, TokKind::At) {
                let dec = self.parse_decorator()?;
                self.eat_newlines();
                match dec {
                    DecoratorKind::Verified if self.is_kw("def") => {
                        functions.push(self.parse_function()?);
                    }
                    DecoratorKind::VerifiedStruct if self.is_kw("class") => {
                        self.parse_verified_struct()?;
                    }
                    DecoratorKind::Dataclass if self.is_kw("class") => {
                        let saved_pos = self.pos;
                        if self.parse_verified_struct().is_err() {
                            self.pos = saved_pos;
                            self.skip_top_level_item();
                        }
                    }
                    _ => {
                        self.skip_top_level_item();
                    }
                }
            } else {
                // Skip non-verified top-level Python code (imports, benchmarks, helper functions)
                self.skip_top_level_item();
            }
        }
        if functions.is_empty() {
            return Err(ParseError {
                span: Span::new(1, 1),
                message: "no `@verified` or `@nytro.verified` functions found in module".into(),
            });
        }
        let structs = self
            .struct_order
            .iter()
            .filter_map(|name| {
                self.struct_defs.get(name).map(|fields| StructDef {
                    name: name.clone(),
                    fields: fields.clone(),
                })
            })
            .collect();
        Ok(Module {
            name: module_name.to_string(),
            functions,
            structs,
        })
    }

    fn parse_decorator(&mut self) -> Result<DecoratorKind, ParseError> {
        self.expect(TokKind::At)?;
        let (mut name, _) = self.expect_ident()?;
        while matches!(self.peek().kind, TokKind::Dot) {
            self.bump();
            let (part, _) = self.expect_ident()?;
            name.push('.');
            name.push_str(&part);
        }
        if matches!(self.peek().kind, TokKind::LParen) {
            let mut depth = 0usize;
            while !matches!(self.peek().kind, TokKind::Eof) {
                match self.bump().kind {
                    TokKind::LParen => depth += 1,
                    TokKind::RParen => {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                    _ => {}
                }
            }
        }
        match name.as_str() {
            "verified" | "nytro.verified" => Ok(DecoratorKind::Verified),
            "verified_struct" | "nytro.verified_struct" => Ok(DecoratorKind::VerifiedStruct),
            "dataclass" | "dataclasses.dataclass" => Ok(DecoratorKind::Dataclass),
            _ => Ok(DecoratorKind::Other),
        }
    }

    fn parse_verified_struct(&mut self) -> Result<(), ParseError> {
        let cls_tok = self.bump(); // `class`
        let (sname, sspan) = self.expect_ident()?;
        // Optional empty base list `class Foo():`
        if matches!(self.peek().kind, TokKind::LParen) {
            self.bump();
            while !matches!(self.peek().kind, TokKind::RParen | TokKind::Eof) {
                self.bump();
            }
            self.expect(TokKind::RParen)?;
        }
        self.expect(TokKind::Colon)?;
        self.eat_newlines();
        self.expect(TokKind::Indent)?;
        let mut fields: Vec<(String, Ty)> = Vec::new();
        loop {
            self.eat_newlines();
            if matches!(self.peek().kind, TokKind::Dedent | TokKind::Eof) {
                break;
            }
            if matches!(self.peek().kind, TokKind::Str(_)) || self.is_kw("pass") {
                self.bump();
                self.eat_newlines();
                continue;
            }
            let (fname, fspan) = self.expect_ident()?;
            self.expect(TokKind::Colon)?;
            let fty = self.parse_type()?;
            if fty.is_any_slice() || fty == Ty::Void {
                return Err(ParseError {
                    span: fspan,
                    message: format!(
                        "@verified_struct `{sname}` field `{fname}` must be a scalar type, got `{fty}`"
                    ),
                });
            }
            if fields.iter().any(|(n, _)| n == &fname) {
                return Err(ParseError {
                    span: fspan,
                    message: format!("duplicate field `{fname}` in @verified_struct `{sname}`"),
                });
            }
            // Allow optional default value ignored during schema parsing? No, require pure schema or skip `= expr` cleanly
            if matches!(self.peek().kind, TokKind::Eq) {
                self.bump();
                let _ = self.parse_expr()?;
            }
            fields.push((fname, fty));
            self.eat_newlines();
        }
        if matches!(self.peek().kind, TokKind::Dedent) {
            self.bump();
        }
        if fields.is_empty() {
            return Err(ParseError {
                span: cls_tok.span,
                message: format!("@verified_struct `{sname}` must declare at least 1 typed field"),
            });
        }
        if self.struct_defs.contains_key(&sname) {
            return Err(ParseError {
                span: sspan,
                message: format!("duplicate @verified_struct `{sname}`"),
            });
        }
        self.struct_order.push(sname.clone());
        self.struct_defs.insert(sname, fields);
        Ok(())
    }

    fn skip_top_level_item(&mut self) {
        // Consume until end of line, plus any indented block belonging to it
        while !matches!(self.peek().kind, TokKind::Newline | TokKind::Eof) {
            self.bump();
        }
        self.eat_newlines();
        if matches!(self.peek().kind, TokKind::Indent) {
            let mut depth = 0usize;
            while !matches!(self.peek().kind, TokKind::Eof) {
                match self.bump().kind {
                    TokKind::Indent => depth += 1,
                    TokKind::Dedent => {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    fn parse_function(&mut self) -> Result<Function, ParseError> {
        self.local_structs.clear();
        self.struct_slices.clear();
        self.current_ret_struct = None;
        let def_tok = self.bump(); // `def`
        let (name, _) = self.expect_ident()?;
        self.expect(TokKind::LParen)?;
        let mut params = Vec::new();
        let mut struct_params: Vec<StructParamGroup> = Vec::new();
        let mut auto_requires: Vec<(Expr, Span)> = Vec::new();
        while !matches!(self.peek().kind, TokKind::RParen | TokKind::Eof) {
            let (pname, pspan) = self.expect_ident()?;
            self.expect(TokKind::Colon)?;
            // 1. Check `Slice[Struct]` / `MutSlice[Struct]`!
            let slice_struct_param = if let TokKind::Ident(wrapper) = &self.peek().kind {
                if (wrapper == "Slice" || wrapper == "MutSlice")
                    && matches!(self.peek_at(1).kind, TokKind::LBracket)
                {
                    if let TokKind::Ident(inner) = &self.peek_at(2).kind {
                        self.struct_defs
                            .get(inner)
                            .cloned()
                            .map(|flds| (wrapper == "MutSlice", inner.clone(), flds))
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };
            if let Some((is_mut, sname, fields)) = slice_struct_param {
                self.bump(); // Slice / MutSlice
                self.bump(); // [
                self.bump(); // sname
                self.expect(TokKind::RBracket)?;
                let mut elems: Vec<ElemTy> = Vec::with_capacity(fields.len());
                for (fname, fty) in &fields {
                    let Some(e) = scalar_ty_to_elem(*fty) else {
                        return Err(ParseError {
                            span: pspan,
                            message: format!(
                                "Slice[{sname}] field `{fname}` type `{fty}` is not supported in structured buffers"
                            ),
                        });
                    };
                    elems.push(e);
                }
                let all_same = elems.iter().all(|&e| e == elems[0]);
                if all_same {
                    let e0 = elems[0];
                    params.push(Param {
                        name: pname.clone(),
                        ty: if is_mut { Ty::MutSlice2D(e0) } else { Ty::Slice2D(e0) },
                        is_secret: false,
                        span: pspan,
                    });
                    auto_requires.push((
                        Expr::BinOp {
                            op: BinOp::Eq,
                            lhs: Box::new(Expr::Cols(pname.clone(), pspan)),
                            rhs: Box::new(Expr::Int(fields.len() as i64, pspan)),
                            span: pspan,
                        },
                        pspan,
                    ));
                    self.struct_slices.insert(
                        pname,
                        StructSliceMeta {
                            struct_name: sname,
                            uniform_elem: Some(e0),
                            is_mut,
                        },
                    );
                } else {
                    // Mixed-field struct slice -> SoA column slices `pname__field`
                    let first_col = format!("{pname}__{}", fields[0].0);
                    for ((fname, _), e) in fields.iter().zip(elems.into_iter()) {
                        let col_name = format!("{pname}__{fname}");
                        params.push(Param {
                            name: col_name.clone(),
                            ty: if is_mut { Ty::MutSlice(e) } else { Ty::Slice(e) },
                            is_secret: false,
                            span: pspan,
                        });
                        if col_name != first_col {
                            auto_requires.push((
                                Expr::BinOp {
                                    op: BinOp::Eq,
                                    lhs: Box::new(Expr::Len(col_name, pspan)),
                                    rhs: Box::new(Expr::Len(first_col.clone(), pspan)),
                                    span: pspan,
                                },
                                pspan,
                            ));
                        }
                    }
                    self.struct_slices.insert(
                        pname,
                        StructSliceMeta {
                            struct_name: sname,
                            uniform_elem: None,
                            is_mut,
                        },
                    );
                }
            } else {
                // 2. Check scalar `@verified_struct` parameter!
                let struct_param = if let TokKind::Ident(tn) = &self.peek().kind {
                    self.struct_defs.get(tn).cloned().map(|flds| (tn.clone(), flds))
                } else {
                    None
                };
                if let Some((sname, fields)) = struct_param {
                    self.bump();
                    self.local_structs.insert(pname.clone(), sname.clone());
                    let start_idx = params.len();
                    let field_count = fields.len();
                    for (fname, fty) in fields {
                        params.push(Param {
                            name: format!("{pname}__{fname}"),
                            ty: fty,
                            is_secret: false,
                            span: pspan,
                        });
                    }
                    struct_params.push(StructParamGroup {
                        param_name: pname,
                        struct_name: sname,
                        start_param_idx: start_idx,
                        field_count,
                    });
                } else if matches!(&self.peek().kind, TokKind::Ident(s) if s == "Secret") {
                    self.bump();
                    self.expect(TokKind::LBracket)?;
                    let pty = self.parse_type()?;
                    self.expect(TokKind::RBracket)?;
                    params.push(Param {
                        name: pname,
                        ty: pty,
                        is_secret: true,
                        span: pspan,
                    });
                } else {
                    let pty = self.parse_type()?;
                    params.push(Param {
                        name: pname,
                        ty: pty,
                        is_secret: false,
                        span: pspan,
                    });
                }
            }
            if matches!(self.peek().kind, TokKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(TokKind::RParen)?;
        let mut ret_tuple = Vec::new();
        let ret_ty = if matches!(self.peek().kind, TokKind::Arrow) {
            self.bump();
            let struct_ret = if let TokKind::Ident(tn) = &self.peek().kind {
                self.struct_defs.get(tn).cloned().map(|flds| (tn.clone(), flds))
            } else {
                None
            };
            if let Some((sname, fields)) = struct_ret {
                self.bump();
                self.current_ret_struct = Some(sname);
                if fields.len() >= 2 {
                    for (_, fty) in fields {
                        ret_tuple.push(fty);
                    }
                    Ty::Void
                } else {
                    fields[0].1
                }
            } else if matches!(&self.peek().kind, TokKind::Ident(s) if s == "Tuple" || s == "tuple") {
                let tsp = self.bump().span;
                self.expect(TokKind::LBracket)?;
                while !matches!(self.peek().kind, TokKind::RBracket | TokKind::Eof) {
                    let elem_ty = self.parse_type()?;
                    if elem_ty.is_any_slice() || elem_ty == Ty::Void {
                        return Err(ParseError {
                            span: tsp,
                            message: format!("Tuple return element must be scalar, got `{elem_ty}`"),
                        });
                    }
                    ret_tuple.push(elem_ty);
                    if matches!(self.peek().kind, TokKind::Comma) {
                        self.bump();
                    } else {
                        break;
                    }
                }
                self.expect(TokKind::RBracket)?;
                if ret_tuple.len() < 2 {
                    return Err(ParseError {
                        span: tsp,
                        message: "Tuple return type requires at least 2 element types".into(),
                    });
                }
                Ty::Void
            } else {
                self.parse_type()?
            }
        } else {
            Ty::Void
        };
        self.expect(TokKind::Colon)?;
        self.eat_newlines();
        let raw_body = self.parse_block()?;

        let mut requires = auto_requires;
        let mut ensures = Vec::new();
        let mut body = Vec::new();
        for stmt in raw_body {
            match stmt {
                Stmt::Requires(e, sp) => requires.push((e, sp)),
                Stmt::Ensures(e, sp) => ensures.push((e, sp)),
                other => body.push(other),
            }
        }

        Ok(Function {
            name,
            params,
            ret_ty,
            ret_tuple,
            struct_params,
            ret_struct: self.current_ret_struct.clone(),
            requires,
            ensures,
            body,
            span: def_tok.span,
        })
    }

    fn parse_type(&mut self) -> Result<Ty, ParseError> {
        let (name, span) = self.expect_ident()?;
        match name.as_str() {
            "i64" | "int" => Ok(Ty::I64),
            "i32" => Ok(Ty::I32),
            "i16" => Ok(Ty::I16),
            "i8" => Ok(Ty::I8),
            "f64" | "float" => Ok(Ty::F64),
            "f32" => Ok(Ty::F32),
            "f16" => Ok(Ty::F16),
            "bf16" => Ok(Ty::BF16),
            "u64" => Ok(Ty::U64),
            "u32" => Ok(Ty::U32),
            "u16" => Ok(Ty::U16),
            "u8" => Ok(Ty::U8),
            "bool" => Ok(Ty::Bool),
            "None" => Ok(Ty::Void),
            "Slice" | "MutSlice" | "Slice2D" | "MutSlice2D" | "Slice3D" | "MutSlice3D" => {
                self.expect(TokKind::LBracket)?;
                let (inner, ispan) = self.expect_ident()?;
                self.expect(TokKind::RBracket)?;
                let ety = match inner.as_str() {
                    "f64" | "float" => ElemTy::F64,
                    "f32" => ElemTy::F32,
                    "f16" => ElemTy::F16,
                    "bf16" => ElemTy::BF16,
                    "i64" | "int" => ElemTy::I64,
                    "i32" => ElemTy::I32,
                    "i16" => ElemTy::I16,
                    "i8" => ElemTy::I8,
                    "u64" => ElemTy::U64,
                    "u32" => ElemTy::U32,
                    "u16" => ElemTy::U16,
                    "u8" => ElemTy::U8,
                    "bool" => ElemTy::Bool,
                    other => {
                        return Err(ParseError {
                            span: ispan,
                            message: format!("unsupported Slice element type `{other}`"),
                        });
                    }
                };
                match name.as_str() {
                    "Slice" => Ok(Ty::Slice(ety)),
                    "MutSlice" => Ok(Ty::MutSlice(ety)),
                    "Slice2D" => Ok(Ty::Slice2D(ety)),
                    "MutSlice2D" => Ok(Ty::MutSlice2D(ety)),
                    "Slice3D" => Ok(Ty::Slice3D(ety)),
                    "MutSlice3D" => Ok(Ty::MutSlice3D(ety)),
                    _ => unreachable!(),
                }
            }
            "LocalArray" => {
                self.expect(TokKind::LBracket)?;
                let (inner, ispan) = self.expect_ident()?;
                let ety = match inner.as_str() {
                    "f64" | "float" => ElemTy::F64,
                    "f32" => ElemTy::F32,
                    "f16" => ElemTy::F16,
                    "bf16" => ElemTy::BF16,
                    "i64" | "int" => ElemTy::I64,
                    "i32" => ElemTy::I32,
                    "i16" => ElemTy::I16,
                    "i8" => ElemTy::I8,
                    "u64" => ElemTy::U64,
                    "u32" => ElemTy::U32,
                    "u16" => ElemTy::U16,
                    "u8" => ElemTy::U8,
                    "bool" => ElemTy::Bool,
                    other => {
                        return Err(ParseError {
                            span: ispan,
                            message: format!("unsupported LocalArray element type `{other}`"),
                        });
                    }
                };
                self.expect(TokKind::Comma)?;
                let _n = match self.bump().kind {
                    TokKind::Int(v) if (1..=65536).contains(&v) => v as usize,
                    _ => {
                        return Err(ParseError {
                            span,
                            message: "LocalArray length must be an integer constant in 1..=65536".into(),
                        });
                    }
                };
                self.expect(TokKind::RBracket)?;
                Ok(Ty::MutSlice(ety))
            }
            other => Err(ParseError {
                span,
                message: format!("unsupported Nytro type `{other}`"),
            }),
        }
    }

    fn parse_block(&mut self) -> Result<Vec<Stmt>, ParseError> {
        self.expect(TokKind::Indent)?;
        let mut stmts = Vec::new();
        loop {
            self.eat_newlines();
            if matches!(self.peek().kind, TokKind::Dedent | TokKind::Eof) {
                break;
            }
            // Skip standalone docstring literals and `pass` no-op statements
            if matches!(self.peek().kind, TokKind::Str(_)) || self.is_kw("pass") {
                self.bump();
                self.eat_newlines();
                continue;
            }
            self.parse_stmt_into(&mut stmts)?;
        }
        if matches!(self.peek().kind, TokKind::Dedent) {
            self.bump();
        }
        Ok(stmts)
    }

    fn parse_struct_ctor_args(
        &mut self,
        sname: &str,
        span: Span,
    ) -> Result<Vec<(String, Ty, Expr)>, ParseError> {
        let fields = self
            .struct_defs
            .get(sname)
            .cloned()
            .ok_or_else(|| ParseError {
                span,
                message: format!("unknown @verified_struct `{sname}`"),
            })?;
        self.expect(TokKind::LParen)?;
        let mut positional: Vec<Expr> = Vec::new();
        let mut named: HashMap<String, Expr> = HashMap::new();
        while !matches!(self.peek().kind, TokKind::RParen | TokKind::Eof) {
            // Check for keyword arg `field=expr`
            if let TokKind::Ident(k) = &self.peek().kind {
                if matches!(self.peek_at(1).kind, TokKind::Eq) {
                    let kname = k.clone();
                    let ksp = self.bump().span;
                    self.bump(); // `=`
                    let val = self.parse_expr()?;
                    if named.insert(kname.clone(), val).is_some() {
                        return Err(ParseError {
                            span: ksp,
                            message: format!("duplicate keyword argument `{kname}` in `{sname}(...)`"),
                        });
                    }
                    if matches!(self.peek().kind, TokKind::Comma) {
                        self.bump();
                    } else {
                        break;
                    }
                    continue;
                }
            }
            if !named.is_empty() {
                return Err(ParseError {
                    span: self.peek().span,
                    message: format!("positional argument follows keyword argument in `{sname}(...)`"),
                });
            }
            positional.push(self.parse_expr()?);
            if matches!(self.peek().kind, TokKind::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(TokKind::RParen)?;

        if positional.len() + named.len() != fields.len() {
            return Err(ParseError {
                span,
                message: format!(
                    "`{sname}(...)` expects {} field(s), got {}",
                    fields.len(),
                    positional.len() + named.len()
                ),
            });
        }
        let mut out = Vec::with_capacity(fields.len());
        for (idx, (fname, fty)) in fields.into_iter().enumerate() {
            let expr = if idx < positional.len() {
                positional[idx].clone()
            } else if let Some(v) = named.remove(&fname) {
                v
            } else {
                return Err(ParseError {
                    span,
                    message: format!("missing field `{fname}` in `{sname}(...)`"),
                });
            };
            out.push((fname, fty, expr));
        }
        if let Some((extra, _)) = named.into_iter().next() {
            return Err(ParseError {
                span,
                message: format!("unknown field `{extra}` in `{sname}(...)`"),
            });
        }
        Ok(out)
    }

    fn resolve_struct_field(
        &self,
        var: &str,
        field: &str,
        span: Span,
    ) -> Result<String, ParseError> {
        if var == "result" || var == "ret" {
            if let Some(ret_sname) = &self.current_ret_struct {
                let fields = self.struct_defs.get(ret_sname).unwrap();
                let Some(idx) = fields.iter().position(|(n, _)| n == field) else {
                    return Err(ParseError {
                        span,
                        message: format!("unknown field `{field}` on return @verified_struct `{ret_sname}`"),
                    });
                };
                if fields.len() == 1 {
                    return Ok("result".to_string());
                }
                return Ok(format!("__pyr_ret_{idx}"));
            }
        }
        let Some(sname) = self.local_structs.get(var) else {
            return Err(ParseError {
                span,
                message: format!("`{var}` is not a @verified_struct variable (cannot access `.{field}`)"),
            });
        };
        let fields = self.struct_defs.get(sname).unwrap();
        if !fields.iter().any(|(n, _)| n == field) {
            return Err(ParseError {
                span,
                message: format!("unknown field `{field}` on @verified_struct `{sname}`"),
            });
        }
        Ok(format!("{var}__{field}"))
    }

    fn resolve_struct_slice_field_idx(
        &self,
        meta: &StructSliceMeta,
        field: &str,
        span: Span,
    ) -> Result<usize, ParseError> {
        let fields = self.struct_defs.get(&meta.struct_name).unwrap();
        fields.iter().position(|(n, _)| n == field).ok_or_else(|| ParseError {
            span,
            message: format!(
                "unknown field `{field}` on @verified_struct `{}`",
                meta.struct_name
            ),
        })
    }

    fn parse_stmt_into(&mut self, out: &mut Vec<Stmt>) -> Result<(), ParseError> {
        if self.is_kw("return") {
            // Handle `return StructName(...)` and `return struct_var`!
            if let Some(ret_sname) = self.current_ret_struct.clone() {
                let saved = self.pos;
                let sp = self.bump().span; // `return`
                if let TokKind::Ident(id) = &self.peek().kind {
                    if id == &ret_sname && matches!(self.peek_at(1).kind, TokKind::LParen) {
                        self.bump();
                        let fvals = self.parse_struct_ctor_args(&ret_sname, sp)?;
                        self.eat_newlines();
                        let exprs: Vec<Expr> = fvals.into_iter().map(|(_, _, e)| e).collect();
                        if exprs.len() >= 2 {
                            out.push(Stmt::ReturnTuple(exprs, sp));
                        } else {
                            out.push(Stmt::Return(Some(exprs.into_iter().next().unwrap()), sp));
                        }
                        return Ok(());
                    }
                    if let Some(var_sname) = self.local_structs.get(id).cloned() {
                        if matches!(
                            self.peek_at(1).kind,
                            TokKind::Newline | TokKind::Dedent | TokKind::Eof
                        ) {
                            let vname = id.clone();
                            self.bump();
                            if var_sname != ret_sname {
                                return Err(ParseError {
                                    span: sp,
                                    message: format!(
                                        "cannot return `{var_sname}` from function returning `{ret_sname}`"
                                    ),
                                });
                            }
                            self.eat_newlines();
                            let fields = self.struct_defs.get(&ret_sname).unwrap().clone();
                            let exprs: Vec<Expr> = fields
                                .into_iter()
                                .map(|(fnm, _)| Expr::Var(format!("{vname}__{fnm}"), sp))
                                .collect();
                            if exprs.len() >= 2 {
                                out.push(Stmt::ReturnTuple(exprs, sp));
                            } else {
                                out.push(Stmt::Return(Some(exprs.into_iter().next().unwrap()), sp));
                            }
                            return Ok(());
                        }
                    }
                }
                self.pos = saved;
            }
        }

        // Check for struct declaration (`st: Struct = ...`), untyped struct init (`st = Struct(...)`),
        // struct copy (`st2 = st`), or field assignment (`st.f = ...` / `st.f += ...`)!
        if let TokKind::Ident(lhs_name) = &self.peek().kind {
            let lhs_name = lhs_name.clone();
            let span = self.peek().span;
            // 1. `st.field = expr` or `st.field op= expr`
            if matches!(self.peek_at(1).kind, TokKind::Dot) {
                self.bump(); // `lhs_name`
                self.bump(); // `.`
                let (field, fspan) = self.expect_ident()?;
                let flat = self.resolve_struct_field(&lhs_name, &field, fspan)?;
                match self.peek().kind {
                    TokKind::Eq => {
                        self.bump();
                        let value = self.parse_expr()?;
                        self.eat_newlines();
                        out.push(Stmt::Let {
                            name: flat,
                            ty: None,
                            value,
                            span,
                        });
                        return Ok(());
                    }
                    TokKind::PlusEq
                    | TokKind::MinusEq
                    | TokKind::StarEq
                    | TokKind::PipeEq
                    | TokKind::CaretEq => {
                        let op = match self.bump().kind {
                            TokKind::PlusEq => BinOp::Add,
                            TokKind::MinusEq => BinOp::Sub,
                            TokKind::StarEq => BinOp::Mul,
                            TokKind::PipeEq => BinOp::BitOr,
                            TokKind::CaretEq => BinOp::BitXor,
                            _ => unreachable!(),
                        };
                        let value = self.parse_expr()?;
                        self.eat_newlines();
                        out.push(Stmt::AugAssign {
                            name: flat,
                            op,
                            value,
                            span,
                        });
                        return Ok(());
                    }
                    _ => {
                        return Err(ParseError {
                            span: self.peek().span,
                            message: format!("expected `=` or augmented assignment after `{lhs_name}.{field}`"),
                        });
                    }
                }
            }

            // 1b. Struct slice element write: `out[idx].field = expr` / `out[idx].field op= expr`
            //     OR whole struct write: `out[idx] = Order(...)` / `out[idx] = order_var`!
            if matches!(self.peek_at(1).kind, TokKind::LBracket)
                && self.struct_slices.contains_key(&lhs_name)
            {
                let meta = self.struct_slices.get(&lhs_name).unwrap().clone();
                let _ = meta.is_mut; // mutability enforced by verifier (`IMMUTABLE_WRITE`)
                self.bump(); // lhs_name
                self.bump(); // [
                let idx_expr = self.parse_expr()?;
                self.expect(TokKind::RBracket)?;
                if matches!(self.peek().kind, TokKind::Dot) {
                    self.bump(); // .
                    let (field, fspan) = self.expect_ident()?;
                    let fidx = self.resolve_struct_slice_field_idx(&meta, &field, fspan)?;
                    match self.peek().kind {
                        TokKind::Eq => {
                            self.bump();
                            let value = self.parse_expr()?;
                            self.eat_newlines();
                            if meta.uniform_elem.is_some() {
                                out.push(Stmt::Index2DAssign {
                                    buf: lhs_name,
                                    row: idx_expr,
                                    col: Expr::Int(fidx as i64, fspan),
                                    value,
                                    span,
                                });
                            } else {
                                out.push(Stmt::IndexAssign {
                                    buf: format!("{lhs_name}__{field}"),
                                    index: idx_expr,
                                    value,
                                    span,
                                });
                            }
                            return Ok(());
                        }
                        TokKind::PlusEq
                        | TokKind::MinusEq
                        | TokKind::StarEq
                        | TokKind::PipeEq
                        | TokKind::CaretEq => {
                            let op = match self.bump().kind {
                                TokKind::PlusEq => BinOp::Add,
                                TokKind::MinusEq => BinOp::Sub,
                                TokKind::StarEq => BinOp::Mul,
                                TokKind::PipeEq => BinOp::BitOr,
                                TokKind::CaretEq => BinOp::BitXor,
                                _ => unreachable!(),
                            };
                            let rhs = self.parse_expr()?;
                            self.eat_newlines();
                            if meta.uniform_elem.is_some() {
                                let read_e = Expr::Index2D {
                                    buf: lhs_name.clone(),
                                    row: Box::new(idx_expr.clone()),
                                    col: Box::new(Expr::Int(fidx as i64, fspan)),
                                    span,
                                };
                                out.push(Stmt::Index2DAssign {
                                    buf: lhs_name,
                                    row: idx_expr,
                                    col: Expr::Int(fidx as i64, fspan),
                                    value: Expr::BinOp {
                                        op,
                                        lhs: Box::new(read_e),
                                        rhs: Box::new(rhs),
                                        span,
                                    },
                                    span,
                                });
                            } else {
                                let col_buf = format!("{lhs_name}__{field}");
                                let read_e = Expr::Index {
                                    buf: col_buf.clone(),
                                    index: Box::new(idx_expr.clone()),
                                    span,
                                };
                                out.push(Stmt::IndexAssign {
                                    buf: col_buf,
                                    index: idx_expr,
                                    value: Expr::BinOp {
                                        op,
                                        lhs: Box::new(read_e),
                                        rhs: Box::new(rhs),
                                        span,
                                    },
                                    span,
                                });
                            }
                            return Ok(());
                        }
                        _ => {
                            return Err(ParseError {
                                span: self.peek().span,
                                message: format!("expected `=` or augmented assignment after `{lhs_name}[...].{field}`"),
                            });
                        }
                    }
                }
                // Whole-struct assignment `out[idx] = Struct(...)` or `out[idx] = struct_var`
                self.expect(TokKind::Eq)?;
                let fields = self.struct_defs.get(&meta.struct_name).unwrap().clone();
                let mut field_vals: Vec<(String, Expr)> = Vec::new();
                if let TokKind::Ident(rhs_id) = &self.peek().kind {
                    if rhs_id == &meta.struct_name && matches!(self.peek_at(1).kind, TokKind::LParen) {
                        self.bump();
                        let parsed = self.parse_struct_ctor_args(&meta.struct_name, span)?;
                        self.eat_newlines();
                        for (fnm, _, e) in parsed {
                            field_vals.push((fnm, e));
                        }
                    } else if let Some(rhs_sname) = self.local_structs.get(rhs_id).cloned() {
                        let rhs_var = rhs_id.clone();
                        if rhs_sname != meta.struct_name {
                            return Err(ParseError {
                                span,
                                message: format!("type mismatch: expected `{}`, got `{rhs_sname}`", meta.struct_name),
                            });
                        }
                        self.bump();
                        self.eat_newlines();
                        for (fnm, _) in &fields {
                            field_vals.push((fnm.clone(), Expr::Var(format!("{rhs_var}__{fnm}"), span)));
                        }
                    } else {
                        return Err(ParseError {
                            span: self.peek().span,
                            message: format!("expected `{}(...)` or `{}` value for `{lhs_name}[...] = ...`", meta.struct_name, meta.struct_name),
                        });
                    }
                }
                for (fidx, (fnm, val_e)) in field_vals.into_iter().enumerate() {
                    if meta.uniform_elem.is_some() {
                        out.push(Stmt::Index2DAssign {
                            buf: lhs_name.clone(),
                            row: idx_expr.clone(),
                            col: Expr::Int(fidx as i64, span),
                            value: val_e,
                            span,
                        });
                    } else {
                        out.push(Stmt::IndexAssign {
                            buf: format!("{lhs_name}__{fnm}"),
                            index: idx_expr.clone(),
                            value: val_e,
                            span,
                        });
                    }
                }
                return Ok(());
            }

            // 2. Typed struct declaration: `st: StructName = StructName(...)`, `other_st`, or `slice[i]`
            if matches!(self.peek_at(1).kind, TokKind::Colon) {
                if let TokKind::Ident(tn) = &self.peek_at(2).kind {
                    if self.struct_defs.contains_key(tn) {
                        let sname = tn.clone();
                        self.bump(); // lhs_name
                        self.bump(); // :
                        self.bump(); // sname
                        self.expect(TokKind::Eq)?;
                        let is_first = !self.local_structs.contains_key(&lhs_name);
                        self.local_structs.insert(lhs_name.clone(), sname.clone());
                        if let TokKind::Ident(rhs_id) = &self.peek().kind {
                            if rhs_id == &sname && matches!(self.peek_at(1).kind, TokKind::LParen) {
                                self.bump();
                                let fvals = self.parse_struct_ctor_args(&sname, span)?;
                                self.eat_newlines();
                                for (fname, fty, expr) in fvals {
                                    out.push(Stmt::Let {
                                        name: format!("{lhs_name}__{fname}"),
                                        ty: if is_first { Some(fty) } else { None },
                                        value: expr,
                                        span,
                                    });
                                }
                                return Ok(());
                            }
                            if let Some(smeta) = self.struct_slices.get(rhs_id).cloned() {
                                if matches!(self.peek_at(1).kind, TokKind::LBracket) {
                                    let sbuf = rhs_id.clone();
                                    if smeta.struct_name != sname {
                                        return Err(ParseError {
                                            span,
                                            message: format!("type mismatch: expected `{sname}`, got `{}`", smeta.struct_name),
                                        });
                                    }
                                    self.bump(); // sbuf
                                    self.bump(); // [
                                    let idx_e = self.parse_expr()?;
                                    self.expect(TokKind::RBracket)?;
                                    self.eat_newlines();
                                    let fields = self.struct_defs.get(&sname).unwrap().clone();
                                    for (fidx, (fname, fty)) in fields.into_iter().enumerate() {
                                        let read_e = if smeta.uniform_elem.is_some() {
                                            Expr::Index2D {
                                                buf: sbuf.clone(),
                                                row: Box::new(idx_e.clone()),
                                                col: Box::new(Expr::Int(fidx as i64, span)),
                                                span,
                                            }
                                        } else {
                                            Expr::Index {
                                                buf: format!("{sbuf}__{fname}"),
                                                index: Box::new(idx_e.clone()),
                                                span,
                                            }
                                        };
                                        out.push(Stmt::Let {
                                            name: format!("{lhs_name}__{fname}"),
                                            ty: if is_first { Some(fty) } else { None },
                                            value: read_e,
                                            span,
                                        });
                                    }
                                    return Ok(());
                                }
                            }
                            if let Some(rhs_sname) = self.local_structs.get(rhs_id).cloned() {
                                let rhs_var = rhs_id.clone();
                                if rhs_sname != sname {
                                    return Err(ParseError {
                                        span,
                                        message: format!("type mismatch: expected `{sname}`, got `{rhs_sname}`"),
                                    });
                                }
                                self.bump();
                                self.eat_newlines();
                                let fields = self.struct_defs.get(&sname).unwrap().clone();
                                for (fname, fty) in fields {
                                    out.push(Stmt::Let {
                                        name: format!("{lhs_name}__{fname}"),
                                        ty: if is_first { Some(fty) } else { None },
                                        value: Expr::Var(format!("{rhs_var}__{fname}"), span),
                                        span,
                                    });
                                }
                                return Ok(());
                            }
                        }
                        return Err(ParseError {
                            span: self.peek().span,
                            message: format!("expected `{sname}(...)`, `{sname}` variable, or `Slice[{sname}]` element"),
                        });
                    }
                }
            }

            // 3. Untyped struct init or copy: `st = StructName(...)` or `st2 = st`
            if matches!(self.peek_at(1).kind, TokKind::Eq) {
                if let TokKind::Ident(rhs_id) = &self.peek_at(2).kind {
                    if self.struct_defs.contains_key(rhs_id)
                        && matches!(self.peek_at(3).kind, TokKind::LParen)
                    {
                        let sname = rhs_id.clone();
                        self.bump(); // lhs_name
                        self.bump(); // =
                        self.bump(); // sname
                        let fvals = self.parse_struct_ctor_args(&sname, span)?;
                        self.eat_newlines();
                        let is_first = !self.local_structs.contains_key(&lhs_name);
                        self.local_structs.insert(lhs_name.clone(), sname);
                        for (fname, fty, expr) in fvals {
                            out.push(Stmt::Let {
                                name: format!("{lhs_name}__{fname}"),
                                ty: if is_first { Some(fty) } else { None },
                                value: expr,
                                span,
                            });
                        }
                        return Ok(());
                    }
                    if let Some(rhs_sname) = self.local_structs.get(rhs_id).cloned() {
                        if matches!(
                            self.peek_at(3).kind,
                            TokKind::Newline | TokKind::Dedent | TokKind::Eof
                        ) {
                            let rhs_var = rhs_id.clone();
                            self.bump(); // lhs_name
                            self.bump(); // =
                            self.bump(); // rhs_var
                            self.eat_newlines();
                            let is_first = !self.local_structs.contains_key(&lhs_name);
                            self.local_structs.insert(lhs_name.clone(), rhs_sname.clone());
                            let fields = self.struct_defs.get(&rhs_sname).unwrap().clone();
                            for (fname, fty) in fields {
                                out.push(Stmt::Let {
                                    name: format!("{lhs_name}__{fname}"),
                                    ty: if is_first { Some(fty) } else { None },
                                    value: Expr::Var(format!("{rhs_var}__{fname}"), span),
                                    span,
                                });
                            }
                            return Ok(());
                        }
                    }
                }
            }
        }

        out.push(self.parse_stmt()?);
        Ok(())
    }

    fn parse_stmt(&mut self) -> Result<Stmt, ParseError> {
        if self.is_kw("requires") {
            let sp = self.bump().span;
            self.expect(TokKind::LParen)?;
            let e = self.parse_expr()?;
            self.expect(TokKind::RParen)?;
            self.eat_newlines();
            return Ok(Stmt::Requires(e, sp));
        }
        if self.is_kw("ensures") {
            let sp = self.bump().span;
            self.expect(TokKind::LParen)?;
            let e = self.parse_expr()?;
            self.expect(TokKind::RParen)?;
            self.eat_newlines();
            return Ok(Stmt::Ensures(e, sp));
        }
        if self.is_kw("return") {
            let sp = self.bump().span;
            if matches!(self.peek().kind, TokKind::Newline | TokKind::Dedent | TokKind::Eof) {
                self.eat_newlines();
                return Ok(Stmt::Return(None, sp));
            }
            // Support parenthesized `return (e0, e1, ...)` AND unparenthesized `return e0, e1, ...`
            if matches!(self.peek().kind, TokKind::LParen) {
                let saved = self.pos;
                self.bump();
                if let Ok(first) = self.parse_expr() {
                    if matches!(self.peek().kind, TokKind::Comma) {
                        let mut elems = vec![first];
                        while matches!(self.peek().kind, TokKind::Comma) {
                            self.bump();
                            if matches!(self.peek().kind, TokKind::RParen) {
                                break;
                            }
                            elems.push(self.parse_expr()?);
                        }
                        self.expect(TokKind::RParen)?;
                        self.eat_newlines();
                        return Ok(Stmt::ReturnTuple(elems, sp));
                    }
                }
                self.pos = saved;
            }
            let e = self.parse_expr()?;
            if matches!(self.peek().kind, TokKind::Comma) {
                let mut elems = vec![e];
                while matches!(self.peek().kind, TokKind::Comma) {
                    self.bump();
                    if matches!(self.peek().kind, TokKind::Newline | TokKind::Dedent | TokKind::Eof) {
                        break;
                    }
                    elems.push(self.parse_expr()?);
                }
                self.eat_newlines();
                return Ok(Stmt::ReturnTuple(elems, sp));
            }
            self.eat_newlines();
            return Ok(Stmt::Return(Some(e), sp));
        }
        if self.is_kw("break") {
            let sp = self.bump().span;
            self.eat_newlines();
            return Ok(Stmt::Break(sp));
        }
        if self.is_kw("continue") {
            let sp = self.bump().span;
            self.eat_newlines();
            return Ok(Stmt::Continue(sp));
        }
        if self.is_kw("for") {
            return self.parse_for();
        }
        if self.is_kw("while") {
            return self.parse_while();
        }
        if self.is_kw("if") {
            return self.parse_if();
        }

        // Assignment, typed let, augmented assignment, or index assignment
        let (name, span) = self.expect_ident()?;
        match self.peek().kind {
            TokKind::Colon => {
                self.bump();
                let ty = self.parse_type()?;
                self.expect(TokKind::Eq)?;
                let value = self.parse_expr()?;
                self.eat_newlines();
                if let Some(la) = try_as_local_array(&name, &value, span)? {
                    return Ok(la);
                }
                Ok(Stmt::Let {
                    name,
                    ty: Some(ty),
                    value,
                    span,
                })
            }
            TokKind::Eq => {
                self.bump();
                let value = self.parse_expr()?;
                self.eat_newlines();
                if let Some(la) = try_as_local_array(&name, &value, span)? {
                    return Ok(la);
                }
                Ok(Stmt::Let {
                    name,
                    ty: None,
                    value,
                    span,
                })
            }
            TokKind::PlusEq | TokKind::MinusEq | TokKind::StarEq | TokKind::PipeEq | TokKind::CaretEq => {
                let op = match self.bump().kind {
                    TokKind::PlusEq => BinOp::Add,
                    TokKind::MinusEq => BinOp::Sub,
                    TokKind::StarEq => BinOp::Mul,
                    TokKind::PipeEq => BinOp::BitOr,
                    TokKind::CaretEq => BinOp::BitXor,
                    _ => unreachable!(),
                };
                let value = self.parse_expr()?;
                self.eat_newlines();
                Ok(Stmt::AugAssign {
                    name,
                    op,
                    value,
                    span,
                })
            }
            TokKind::LBracket => {
                self.bump();
                let first_idx = self.parse_expr()?;
                let second_idx = if matches!(self.peek().kind, TokKind::Comma) {
                    self.bump();
                    Some(self.parse_expr()?)
                } else {
                    None
                };
                let third_idx = if second_idx.is_some() && matches!(self.peek().kind, TokKind::Comma) {
                    self.bump();
                    Some(self.parse_expr()?)
                } else {
                    None
                };
                self.expect(TokKind::RBracket)?;
                match self.peek().kind {
                    TokKind::Eq => {
                        self.bump();
                        let value = self.parse_expr()?;
                        self.eat_newlines();
                        match (second_idx, third_idx) {
                            (Some(i1), Some(i2)) => Ok(Stmt::Index3DAssign {
                                buf: name,
                                i0: first_idx,
                                i1,
                                i2,
                                value,
                                span,
                            }),
                            (Some(col), None) => Ok(Stmt::Index2DAssign {
                                buf: name,
                                row: first_idx,
                                col,
                                value,
                                span,
                            }),
                            _ => Ok(Stmt::IndexAssign {
                                buf: name,
                                index: first_idx,
                                value,
                                span,
                            }),
                        }
                    }
                    TokKind::PlusEq | TokKind::MinusEq | TokKind::StarEq | TokKind::PipeEq | TokKind::CaretEq => {
                        // Desugar `buf[idx] op= val`, `buf[r, c] op= val`, and `buf[b, t, d] op= val` cleanly!
                        let op = match self.bump().kind {
                            TokKind::PlusEq => BinOp::Add,
                            TokKind::MinusEq => BinOp::Sub,
                            TokKind::StarEq => BinOp::Mul,
                            TokKind::PipeEq => BinOp::BitOr,
                            TokKind::CaretEq => BinOp::BitXor,
                            _ => unreachable!(),
                        };
                        let rhs = self.parse_expr()?;
                        self.eat_newlines();
                        match (second_idx, third_idx) {
                            (Some(i1), Some(i2)) => {
                                let read_slot = Expr::Index3D {
                                    buf: name.clone(),
                                    i0: Box::new(first_idx.clone()),
                                    i1: Box::new(i1.clone()),
                                    i2: Box::new(i2.clone()),
                                    span,
                                };
                                Ok(Stmt::Index3DAssign {
                                    buf: name,
                                    i0: first_idx,
                                    i1,
                                    i2,
                                    value: Expr::BinOp {
                                        op,
                                        lhs: Box::new(read_slot),
                                        rhs: Box::new(rhs),
                                        span,
                                    },
                                    span,
                                })
                            }
                            (Some(col), None) => {
                                let read_slot = Expr::Index2D {
                                    buf: name.clone(),
                                    row: Box::new(first_idx.clone()),
                                    col: Box::new(col.clone()),
                                    span,
                                };
                                Ok(Stmt::Index2DAssign {
                                    buf: name,
                                    row: first_idx,
                                    col,
                                    value: Expr::BinOp {
                                        op,
                                        lhs: Box::new(read_slot),
                                        rhs: Box::new(rhs),
                                        span,
                                    },
                                    span,
                                })
                            }
                            _ => {
                                let read_slot = Expr::Index {
                                    buf: name.clone(),
                                    index: Box::new(first_idx.clone()),
                                    span,
                                };
                                Ok(Stmt::IndexAssign {
                                    buf: name,
                                    index: first_idx,
                                    value: Expr::BinOp {
                                        op,
                                        lhs: Box::new(read_slot),
                                        rhs: Box::new(rhs),
                                        span,
                                    },
                                    span,
                                })
                            }
                        }
                    }
                    _ => Err(ParseError {
                        span: self.peek().span,
                        message: format!("expected `=` or augmented assignment after `{name}[...]`"),
                    }),
                }
            }
            _ => Err(ParseError {
                span,
                message: format!("unexpected statement starting with `{name}`"),
            }),
        }
    }

    fn parse_for(&mut self) -> Result<Stmt, ParseError> {
        let sp = self.bump().span; // `for`
        let (var, _) = self.expect_ident()?;
        let (in_kw, in_sp) = self.expect_ident()?;
        if in_kw != "in" {
            return Err(ParseError {
                span: in_sp,
                message: "expected `in` in for loop".into(),
            });
        }
        let (range_kw, r_sp) = self.expect_ident()?;
        let parallel = match range_kw.as_str() {
            "range" => false,
            "prange" => true,
            _ => {
                return Err(ParseError {
                    span: r_sp,
                    message: "Nytro supports `for i in range(...)` and `for i in prange(...)` loops".into(),
                });
            }
        };
        self.expect(TokKind::LParen)?;
        let first = self.parse_expr()?;
        let (start, end, step) = if matches!(self.peek().kind, TokKind::Comma) {
            self.bump();
            let second = self.parse_expr()?;
            let step_opt = if matches!(self.peek().kind, TokKind::Comma) {
                self.bump();
                let third = self.parse_expr()?;
                match third {
                    Expr::Int(s, _) if s >= 1 => {
                        if s == 1 { None } else { Some(s) }
                    }
                    _ => {
                        return Err(ParseError {
                            span: sp,
                            message: "Nytro `range(start, end, step)` requires a positive constant integer step".into(),
                        });
                    }
                }
            } else {
                None
            };
            (first, second, step_opt)
        } else {
            (Expr::Int(0, sp), first, None)
        };
        self.expect(TokKind::RParen)?;
        self.expect(TokKind::Colon)?;
        self.eat_newlines();
        let body = self.parse_block()?;
        Ok(Stmt::ForRange {
            var,
            start,
            end,
            step,
            parallel,
            body,
            span: sp,
        })
    }

    fn parse_while(&mut self) -> Result<Stmt, ParseError> {
        let sp = self.bump().span;
        let cond = self.parse_expr()?;
        self.expect(TokKind::Colon)?;
        self.eat_newlines();
        self.expect(TokKind::Indent)?;
        let mut invariants = Vec::new();
        let mut decreases = None;
        let mut body = Vec::new();
        while !matches!(self.peek().kind, TokKind::Dedent | TokKind::Eof) {
            if matches!(self.peek().kind, TokKind::Newline) {
                self.bump();
                continue;
            }
            if matches!(self.peek().kind, TokKind::Str(_)) || self.is_kw("pass") {
                self.bump();
                self.eat_newlines();
                continue;
            }
            if body.is_empty() && self.is_kw("invariant") {
                self.bump();
                self.expect(TokKind::LParen)?;
                let inv = self.parse_expr()?;
                self.expect(TokKind::RParen)?;
                self.eat_newlines();
                invariants.push(inv);
                continue;
            }
            if body.is_empty() && self.is_kw("decreases") {
                let dsp = self.bump().span;
                self.expect(TokKind::LParen)?;
                let meas = self.parse_expr()?;
                self.expect(TokKind::RParen)?;
                self.eat_newlines();
                if decreases.is_some() {
                    return Err(ParseError {
                        span: dsp,
                        message: "duplicate `decreases(...)` clause on the same `while` loop".into(),
                    });
                }
                decreases = Some(meas);
                continue;
            }
            self.parse_stmt_into(&mut body)?;
        }
        if matches!(self.peek().kind, TokKind::Dedent) {
            self.bump();
        }
        Ok(Stmt::While {
            cond,
            invariants,
            decreases,
            body,
            span: sp,
        })
    }

    fn parse_if(&mut self) -> Result<Stmt, ParseError> {
        let sp = self.bump().span; // `if` or `elif`
        let cond = self.parse_expr()?;
        self.expect(TokKind::Colon)?;
        self.eat_newlines();
        let then_body = self.parse_block()?;
        self.eat_newlines();
        let else_body = if self.is_kw("elif") {
            vec![self.parse_if()?]
        } else if self.is_kw("else") {
            self.bump();
            self.expect(TokKind::Colon)?;
            self.eat_newlines();
            self.parse_block()?
        } else {
            Vec::new()
        };
        Ok(Stmt::If {
            cond,
            then_body,
            else_body,
            span: sp,
        })
    }

    fn parse_expr(&mut self) -> Result<Expr, ParseError> {
        self.parse_or()
    }

    fn parse_or(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_and()?;
        while self.is_kw("or") {
            let sp = self.bump().span;
            let rhs = self.parse_and()?;
            lhs = Expr::BinOp {
                op: BinOp::Or,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
                span: sp,
            };
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_not()?;
        while self.is_kw("and") {
            let sp = self.bump().span;
            let rhs = self.parse_not()?;
            lhs = Expr::BinOp {
                op: BinOp::And,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
                span: sp,
            };
        }
        Ok(lhs)
    }

    fn parse_not(&mut self) -> Result<Expr, ParseError> {
        if self.is_kw("not") {
            let sp = self.bump().span;
            let e = self.parse_not()?;
            return Ok(Expr::UnaryOp {
                op: UnaryOp::Not,
                expr: Box::new(e),
                span: sp,
            });
        }
        self.parse_cmp()
    }

    fn parse_cmp(&mut self) -> Result<Expr, ParseError> {
        // Supports standard Python chained comparisons: `0 <= x <= 10` -> `(0 <= x) and (x <= 10)`!
        let mut prev = self.parse_bitor()?;
        let mut combined: Option<Expr> = None;
        loop {
            let op = match self.peek().kind {
                TokKind::Lt => BinOp::Lt,
                TokKind::Le => BinOp::Le,
                TokKind::Gt => BinOp::Gt,
                TokKind::Ge => BinOp::Ge,
                TokKind::EqEq => BinOp::Eq,
                TokKind::NotEq => BinOp::Ne,
                _ => break,
            };
            let sp = self.bump().span;
            let rhs = self.parse_bitor()?;
            let cmp = Expr::BinOp {
                op,
                lhs: Box::new(prev),
                rhs: Box::new(rhs.clone()),
                span: sp,
            };
            combined = Some(match combined {
                None => cmp,
                Some(acc) => Expr::BinOp {
                    op: BinOp::And,
                    lhs: Box::new(acc),
                    rhs: Box::new(cmp),
                    span: sp,
                },
            });
            prev = rhs;
        }
        Ok(combined.unwrap_or(prev))
    }

    fn parse_bitor(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_bitxor()?;
        while matches!(self.peek().kind, TokKind::Pipe) {
            let sp = self.bump().span;
            let rhs = self.parse_bitxor()?;
            lhs = Expr::BinOp {
                op: BinOp::BitOr,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
                span: sp,
            };
        }
        Ok(lhs)
    }

    fn parse_bitxor(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_bitand()?;
        while matches!(self.peek().kind, TokKind::Caret) {
            let sp = self.bump().span;
            let rhs = self.parse_bitand()?;
            lhs = Expr::BinOp {
                op: BinOp::BitXor,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
                span: sp,
            };
        }
        Ok(lhs)
    }

    fn parse_bitand(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_shift()?;
        while matches!(self.peek().kind, TokKind::Amp) {
            let sp = self.bump().span;
            let rhs = self.parse_shift()?;
            lhs = Expr::BinOp {
                op: BinOp::BitAnd,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
                span: sp,
            };
        }
        Ok(lhs)
    }

    fn parse_shift(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_add()?;
        loop {
            let op = match self.peek().kind {
                TokKind::Shl => BinOp::Shl,
                TokKind::Shr => BinOp::Shr,
                _ => break,
            };
            let sp = self.bump().span;
            let rhs = self.parse_add()?;
            lhs = Expr::BinOp {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
                span: sp,
            };
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_mul()?;
        loop {
            let op = match self.peek().kind {
                TokKind::Plus => BinOp::Add,
                TokKind::Minus => BinOp::Sub,
                _ => break,
            };
            let sp = self.bump().span;
            let rhs = self.parse_mul()?;
            lhs = Expr::BinOp {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
                span: sp,
            };
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_unary()?;
        loop {
            let op = match self.peek().kind {
                TokKind::Star => BinOp::Mul,
                TokKind::Slash => BinOp::Div,
                TokKind::SlashSlash => BinOp::FloorDiv,
                TokKind::Percent => BinOp::Mod,
                _ => break,
            };
            let sp = self.bump().span;
            let rhs = self.parse_unary()?;
            lhs = Expr::BinOp {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
                span: sp,
            };
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Expr, ParseError> {
        if matches!(self.peek().kind, TokKind::Plus) {
            self.bump();
            return self.parse_unary();
        }
        if matches!(self.peek().kind, TokKind::Minus) {
            let sp = self.bump().span;
            let e = self.parse_unary()?;
            if let Expr::Int(v, _) = e {
                return Ok(Expr::Int(-v, sp));
            }
            if let Expr::Float(v, _) = e {
                return Ok(Expr::Float(-v, sp));
            }
            return Ok(Expr::UnaryOp {
                op: UnaryOp::Neg,
                expr: Box::new(e),
                span: sp,
            });
        }
        self.parse_primary()
    }

    fn parse_primary(&mut self) -> Result<Expr, ParseError> {
        let tok = self.bump();
        match tok.kind {
            TokKind::Int(v) => Ok(Expr::Int(v, tok.span)),
            TokKind::Float(v) => Ok(Expr::Float(v, tok.span)),
            TokKind::LParen => {
                let e = self.parse_expr()?;
                self.expect(TokKind::RParen)?;
                Ok(e)
            }
            TokKind::Ident(name) => {
                if name == "True" {
                    return Ok(Expr::Bool(true, tok.span));
                }
                if name == "False" {
                    return Ok(Expr::Bool(false, tok.span));
                }
                if matches!(self.peek().kind, TokKind::LParen) {
                    self.bump();
                    let mut args = Vec::new();
                    while !matches!(self.peek().kind, TokKind::RParen | TokKind::Eof) {
                        args.push(self.parse_expr()?);
                        if matches!(self.peek().kind, TokKind::Comma) {
                            self.bump();
                        } else {
                            break;
                        }
                    }
                    self.expect(TokKind::RParen)?;
                    if name == "len" && args.len() == 1 {
                        if let Expr::Var(buf, _) = &args[0] {
                            if let Some(smeta) = self.struct_slices.get(buf) {
                                if smeta.uniform_elem.is_some() {
                                    return Ok(Expr::Rows(buf.clone(), tok.span));
                                }
                                let f0 = &self.struct_defs.get(&smeta.struct_name).unwrap()[0].0;
                                return Ok(Expr::Len(format!("{buf}__{f0}"), tok.span));
                            }
                            return Ok(Expr::Len(buf.clone(), tok.span));
                        }
                    }
                    if name == "rows" && args.len() == 1 {
                        if let Expr::Var(buf, _) = &args[0] {
                            return Ok(Expr::Rows(buf.clone(), tok.span));
                        }
                    }
                    if name == "cols" && args.len() == 1 {
                        if let Expr::Var(buf, _) = &args[0] {
                            return Ok(Expr::Cols(buf.clone(), tok.span));
                        }
                    }
                    if name == "dim0" && args.len() == 1 {
                        if let Expr::Var(buf, _) = &args[0] {
                            return Ok(Expr::Dim0(buf.clone(), tok.span));
                        }
                    }
                    if name == "dim1" && args.len() == 1 {
                        if let Expr::Var(buf, _) = &args[0] {
                            return Ok(Expr::Dim1(buf.clone(), tok.span));
                        }
                    }
                    if name == "dim2" && args.len() == 1 {
                        if let Expr::Var(buf, _) = &args[0] {
                            return Ok(Expr::Dim2(buf.clone(), tok.span));
                        }
                    }
                    // Expand any `@verified_struct` variable passed to a helper call into its scalar fields!
                    let mut expanded_args = Vec::with_capacity(args.len());
                    for a in args {
                        if let Expr::Var(ref vname, sp) = a {
                            if let Some(sname) = self.local_structs.get(vname) {
                                if let Some(flds) = self.struct_defs.get(sname) {
                                    for (fnm, _) in flds {
                                        expanded_args.push(Expr::Var(format!("{vname}__{fnm}"), sp));
                                    }
                                    continue;
                                }
                            }
                        }
                        expanded_args.push(a);
                    }
                    return Ok(Expr::Call {
                        name,
                        args: expanded_args,
                        span: tok.span,
                    });
                }
                if matches!(self.peek().kind, TokKind::Dot) {
                    self.bump();
                    let (field, fspan) = self.expect_ident()?;
                    let flat = self.resolve_struct_field(&name, &field, fspan)?;
                    return Ok(Expr::Var(flat, tok.span));
                }
                if matches!(self.peek().kind, TokKind::LBracket) {
                    self.bump();
                    let first = self.parse_expr()?;
                    if matches!(self.peek().kind, TokKind::Comma) {
                        self.bump();
                        let second = self.parse_expr()?;
                        if matches!(self.peek().kind, TokKind::Comma) {
                            self.bump();
                            let third = self.parse_expr()?;
                            self.expect(TokKind::RBracket)?;
                            return Ok(Expr::Index3D {
                                buf: name,
                                i0: Box::new(first),
                                i1: Box::new(second),
                                i2: Box::new(third),
                                span: tok.span,
                            });
                        }
                        self.expect(TokKind::RBracket)?;
                        return Ok(Expr::Index2D {
                            buf: name,
                            row: Box::new(first),
                            col: Box::new(second),
                            span: tok.span,
                        });
                    }
                    self.expect(TokKind::RBracket)?;
                    if matches!(self.peek().kind, TokKind::Dot) {
                        if let Some(smeta) = self.struct_slices.get(&name).cloned() {
                            self.bump(); // .
                            let (field, fspan) = self.expect_ident()?;
                            let fidx = self.resolve_struct_slice_field_idx(&smeta, &field, fspan)?;
                            if smeta.uniform_elem.is_some() {
                                return Ok(Expr::Index2D {
                                    buf: name,
                                    row: Box::new(first),
                                    col: Box::new(Expr::Int(fidx as i64, fspan)),
                                    span: tok.span,
                                });
                            }
                            return Ok(Expr::Index {
                                buf: format!("{name}__{field}"),
                                index: Box::new(first),
                                span: tok.span,
                            });
                        }
                    }
                    return Ok(Expr::Index {
                        buf: name,
                        index: Box::new(first),
                        span: tok.span,
                    });
                }
                // Check for unused peek_at just to keep compiler happy if needed
                let _ = self.peek_at(0);
                Ok(Expr::Var(name, tok.span))
            }
            other => Err(ParseError {
                span: tok.span,
                message: format!("unexpected token in expression: {:?}", other),
            }),
        }
    }
}

fn try_as_local_array(var_name: &str, value: &Expr, span: Span) -> Result<Option<Stmt>, ParseError> {
    if let Expr::Call { name, args, .. } = value {
        if name == "local_array" {
            if args.len() != 2 {
                return Err(ParseError {
                    span,
                    message: "local_array(elem_ty, N) expects 2 arguments".into(),
                });
            }
            let elem = match &args[0] {
                Expr::Var(t, _) => match t.as_str() {
                    "i64" => ElemTy::I64,
                    "i32" => ElemTy::I32,
                    "i16" => ElemTy::I16,
                    "i8" => ElemTy::I8,
                    "u64" => ElemTy::U64,
                    "u32" => ElemTy::U32,
                    "u16" => ElemTy::U16,
                    "u8" => ElemTy::U8,
                    "f64" => ElemTy::F64,
                    "f32" => ElemTy::F32,
                    "f16" => ElemTy::F16,
                    "bf16" => ElemTy::BF16,
                    "bool" => ElemTy::Bool,
                    other => {
                        return Err(ParseError {
                            span,
                            message: format!("unsupported local_array element type `{other}`"),
                        });
                    }
                },
                _ => {
                    return Err(ParseError {
                        span,
                        message: "first argument to local_array must be a type name (e.g. i64, i32, u8, f64)".into(),
                    });
                }
            };
            let len = match &args[1] {
                Expr::Int(n, _) if (1..=65536).contains(n) => *n as usize,
                _ => {
                    return Err(ParseError {
                        span,
                        message: "local_array length N must be a compile-time integer constant in 1..=65536".into(),
                    });
                }
            };
            return Ok(Some(Stmt::LocalArray {
                name: var_name.to_string(),
                elem,
                len,
                span,
            }));
        }
    }
    Ok(None)
}
