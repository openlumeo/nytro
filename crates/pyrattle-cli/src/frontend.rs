//! Indentation-aware Python `@verified` / `@pyrattle.verified` frontend parser.
//!
//! Extracts all functions decorated with `@verified` or `@pyrattle.verified` from
//! a standard `.py` file (ignoring surrounding Python imports, tests, or docstrings)
//! and lowers them directly into frozen `PyVIR`.

use crate::pyvir::{BinOp, ElemTy, Expr, Function, Module, Param, Span, Stmt, Ty, UnaryOp};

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

pub fn parse_python_module(module_name: &str, src: &str) -> Result<Module, ParseError> {
    let tokens = tokenize(src)?;
    let mut parser = Parser { tokens, pos: 0 };
    let mut module = parser.parse_module(module_name)?;
    crate::inline::inline_module_helpers(&mut module)?;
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

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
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
                let is_verified = self.parse_decorator()?;
                self.eat_newlines();
                if is_verified && self.is_kw("def") {
                    functions.push(self.parse_function()?);
                } else {
                    self.skip_top_level_item();
                }
            } else {
                // Skip non-verified top-level Python code (imports, benchmarks, helper functions)
                self.skip_top_level_item();
            }
        }
        if functions.is_empty() {
            return Err(ParseError {
                span: Span::new(1, 1),
                message: "no `@verified` or `@pyrattle.verified` functions found in module".into(),
            });
        }
        Ok(Module {
            name: module_name.to_string(),
            functions,
        })
    }

    fn parse_decorator(&mut self) -> Result<bool, ParseError> {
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
        Ok(name == "verified" || name == "pyrattle.verified")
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
        let def_tok = self.bump(); // `def`
        let (name, _) = self.expect_ident()?;
        self.expect(TokKind::LParen)?;
        let mut params = Vec::new();
        while !matches!(self.peek().kind, TokKind::RParen | TokKind::Eof) {
            let (pname, pspan) = self.expect_ident()?;
            self.expect(TokKind::Colon)?;
            let pty = self.parse_type()?;
            params.push(Param {
                name: pname,
                ty: pty,
                span: pspan,
            });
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
            if matches!(&self.peek().kind, TokKind::Ident(s) if s == "Tuple" || s == "tuple") {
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

        let mut requires = Vec::new();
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
            "i8" => Ok(Ty::I8),
            "f64" | "float" => Ok(Ty::F64),
            "f32" => Ok(Ty::F32),
            "f16" => Ok(Ty::F16),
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
                    "i64" | "int" => ElemTy::I64,
                    "i32" => ElemTy::I32,
                    "i8" => ElemTy::I8,
                    "u8" => ElemTy::U8,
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
                    "i64" | "int" => ElemTy::I64,
                    "i32" => ElemTy::I32,
                    "i8" => ElemTy::I8,
                    "u8" => ElemTy::U8,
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
                message: format!("unsupported PyRattle type `{other}`"),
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
            stmts.push(self.parse_stmt()?);
        }
        if matches!(self.peek().kind, TokKind::Dedent) {
            self.bump();
        }
        Ok(stmts)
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
                    message: "PyRattle supports `for i in range(...)` and `for i in prange(...)` loops".into(),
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
                            message: "PyRattle `range(start, end, step)` requires a positive constant integer step".into(),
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
            body.push(self.parse_stmt()?);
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
                    return Ok(Expr::Call {
                        name,
                        args,
                        span: tok.span,
                    });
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
                    "i8" => ElemTy::I8,
                    "u8" => ElemTy::U8,
                    "f64" => ElemTy::F64,
                    "f32" => ElemTy::F32,
                    "f16" => ElemTy::F16,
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
