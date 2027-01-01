//! Tier-0 Flux Liquid + Difference-Logic (IDL) + Overflow + Anti-Gaming Verifier.
//!
//! Features:
//! - Exact Difference Bound Matrix (`DiffGraph`) with Floyd-Warshall transitive closure
//!   proving relational bounds (`0 <= i + off < len(buf)`) with **0% manual bounds annotations**.
//! - Exact `i128` interval arithmetic proving absence of `i64` integer overflow in both
//!   straight-line expressions (`OVERFLOW_INT`) and bounded `for`-loop accumulators (`OVERFLOW_LOOP`).
//! - Floating-point sign & strict-positivity refinement (`F64Sign`) proving `div != 0.0`
//!   (e.g., `sqrt(mean_sq + eps) > 0.0` in RMSNorm, `sum_exp > 0.0` in Softmax).
//! - Spec Anti-Gaming Gate: derives a concrete satisfying integer witness from the shortest-path
//!   potential `-dist[u][0]` and rejects vacuous/contradictory `requires(...)` (`SPEC_VACUOUS`).
//! - Emits BOTH:
//!   1. A machine-checkable `.pyrcert` certificate independently verified by `nytro-checker`.
//!   2. Standard `.smt2` (SMT-LIB2) verification conditions for Tier-1 `cvc5`/Carcara replay.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
use std::io::Write as _;
use std::process::{Command, Stdio};

use nytro_checker::sha256::sha256_hex;

use crate::pyvir::{BinOp, ElemTy, Expr, Function, Module, Span, Stmt, Ty, UnaryOp};

const INF: i128 = 1i128 << 100;
const DEFAULT_MAX_LEN: i128 = 1_000_000_000; // 1B elements default upper bound

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum F64Sign {
    Any,
    NonNeg,
    StrictPos,
    StrictNeg,
}

impl F64Sign {
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (F64Sign::StrictPos, F64Sign::StrictPos) => F64Sign::StrictPos,
            (F64Sign::StrictNeg, F64Sign::StrictNeg) => F64Sign::StrictNeg,
            (F64Sign::NonNeg | F64Sign::StrictPos, F64Sign::NonNeg | F64Sign::StrictPos) => {
                F64Sign::NonNeg
            }
            _ => F64Sign::Any,
        }
    }
}

#[derive(Clone, Debug)]
pub struct VerifyError {
    pub code: &'static str,
    pub function: String,
    pub span: Span,
    pub message: String,
    pub counterexample: Option<String>,
    /// Concrete `(symbol, value)` assignments extracted from Z3 `(get-model)` or interval witnesses.
    pub z3_model: Option<Vec<(String, String)>>,
    /// Concrete 1-line fix-it suggestion for humans and AI coding agents.
    pub suggestion: Option<String>,
}

fn json_escape_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out
}

pub fn humanize_smt_sym(sym: &str) -> String {
    if let Some(rest) = sym.strip_prefix("len_") {
        return format!("len({rest})");
    }
    if let Some(rest) = sym.strip_prefix("rows_") {
        return format!("rows({rest})");
    }
    if let Some(rest) = sym.strip_prefix("cols_") {
        return format!("cols({rest})");
    }
    if let Some(rest) = sym.strip_prefix("dim0_") {
        return format!("dim0({rest})");
    }
    if let Some(rest) = sym.strip_prefix("dim1_") {
        return format!("dim1({rest})");
    }
    if let Some(rest) = sym.strip_prefix("dim2_") {
        return format!("dim2({rest})");
    }
    if sym == "_idx" {
        return "index".into();
    }
    sym.to_string()
}

impl VerifyError {
    pub fn with_details(
        mut self,
        z3_model: Option<Vec<(String, String)>>,
        suggestion: Option<String>,
    ) -> Self {
        if z3_model.is_some() {
            self.z3_model = z3_model;
        }
        if suggestion.is_some() {
            self.suggestion = suggestion;
        }
        self
    }

    pub fn format_model_inline(&self) -> Option<String> {
        let model = self.z3_model.as_ref()?;
        if model.is_empty() {
            return None;
        }
        let parts: Vec<String> = model
            .iter()
            .map(|(k, v)| format!("{} = {v}", humanize_smt_sym(k)))
            .collect();
        Some(parts.join(", "))
    }

    /// Render a Rust-compiler-style source-span caret diagnostic with Z3 counterexample & fix hint.
    pub fn format_diagnostic(&self, filename: &str, src: &str) -> String {
        let mut out = String::new();
        let _ = writeln!(&mut out, "error[{}]: {}", self.code, self.message);
        let _ = writeln!(
            &mut out,
            "  --> {}:{}:{} (in `{}`)",
            filename, self.span.line, self.span.col, self.function
        );
        let lines: Vec<&str> = src.lines().collect();
        if self.span.line >= 1 && self.span.line <= lines.len() {
            let line_idx = self.span.line - 1;
            let width = self.span.line.to_string().len().max(2);
            let pad = " ".repeat(width);
            let _ = writeln!(&mut out, "{pad} |");
            if line_idx > 0 {
                let _ = writeln!(&mut out, "{:>width$} | {}", line_idx, lines[line_idx - 1]);
            }
            let cur_line = lines[line_idx];
            let _ = writeln!(&mut out, "{:>width$} | {}", self.span.line, cur_line);
            let col0 = self.span.col.saturating_sub(1).min(cur_line.len());
            let trimmed_start = cur_line.len() - cur_line.trim_start().len();
            let caret_start = if col0 > trimmed_start { col0 } else { trimmed_start };
            let remaining = cur_line.len().saturating_sub(caret_start).max(1);
            let caret_len = remaining.min(24).max(1);
            let _ = writeln!(
                &mut out,
                "{pad} | {}{}",
                " ".repeat(caret_start),
                "^".repeat(caret_len)
            );
            let _ = writeln!(&mut out, "{pad} |");
        }
        if let Some(m) = self.format_model_inline() {
            let _ = writeln!(&mut out, "  = counterexample (z3): {m}");
        } else if let Some(ce) = &self.counterexample {
            let _ = writeln!(&mut out, "  = counterexample: {ce}");
        }
        if let Some(help) = &self.suggestion {
            let _ = writeln!(&mut out, "  = help: {help}");
        }
        out.trim_end().to_string()
    }

    pub fn to_json(&self) -> String {
        let ce = match &self.counterexample {
            Some(s) => format!("\"{}\"", json_escape_str(s)),
            None => "null".into(),
        };
        let z3_j = match &self.z3_model {
            Some(pairs) if !pairs.is_empty() => {
                let kvs: Vec<String> = pairs
                    .iter()
                    .map(|(k, v)| {
                        format!(
                            "\"{}\":\"{}\"",
                            json_escape_str(&humanize_smt_sym(k)),
                            json_escape_str(v)
                        )
                    })
                    .collect();
                format!("{{{}}}", kvs.join(","))
            }
            _ => "null".into(),
        };
        let sug_j = match &self.suggestion {
            Some(s) => format!("\"{}\"", json_escape_str(s)),
            None => "null".into(),
        };
        format!(
            "{{\"status\":\"FAIL\",\"code\":\"{}\",\"function\":\"{}\",\"line\":{},\"col\":{},\"message\":\"{}\",\"counterexample\":{},\"z3_model\":{},\"suggestion\":{}}}",
            self.code,
            json_escape_str(&self.function),
            self.span.line,
            self.span.col,
            json_escape_str(&self.message),
            ce,
            z3_j,
            sug_j
        )
    }
}

impl std::fmt::Display for VerifyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "[{}] {} ({}:{}): {}",
            self.code, self.function, self.span.line, self.span.col, self.message
        )?;
        if let Some(m) = self.format_model_inline() {
            write!(f, " | counterexample (z3): {m}")?;
        } else if let Some(ce) = &self.counterexample {
            write!(f, " | counterexample: {ce}")?;
        }
        if let Some(help) = &self.suggestion {
            write!(f, " | help: {help}")?;
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct VerifiedArtifacts {
    pub pyvir_text: String,
    pub pyvir_sha256: String,
    pub pyrcert_text: String,
    pub smt2_text: String,
    pub total_obligations: usize,
    /// Per-function inferred variable types (needed by Rust codegen).
    pub fn_var_types: HashMap<String, HashMap<String, Ty>>,
    /// Loops formally certified by `FLOAT_REASSOC_HIGHAM` for 4-lane SIMD tree reduction.
    pub simd_reducible_loops: HashSet<(String, usize)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum MulFactor {
    Var(String),
    Const(i128),
}

/// Difference Bound Matrix representing constraints `u - v <= w` via directed edges `v -> u` weight `w`.
#[derive(Clone, Debug)]
struct DiffGraph {
    nodes: Vec<String>,
    index: HashMap<String, usize>,
    dist: Vec<Vec<i128>>,
    /// Recorded 3-variable sum upper bounds `(a, b, limit)` meaning `a + b <= limit`.
    sum_le: Vec<(String, String, String)>,
    /// Recorded multiplicative upper bounds `(lhs, rhs, factor, is_eq)` meaning `lhs <= rhs * factor` (or `==`).
    mul_le: Vec<(String, String, MulFactor, bool)>,
    /// Recorded multiplicative lower bounds `(lhs, rhs, factor)` meaning `lhs >= rhs * factor`.
    mul_ge: Vec<(String, String, MulFactor)>,
}

impl DiffGraph {
    fn new() -> Self {
        let mut g = Self {
            nodes: Vec::new(),
            index: HashMap::new(),
            dist: Vec::new(),
            sum_le: Vec::new(),
            mul_le: Vec::new(),
            mul_ge: Vec::new(),
        };
        g.ensure_node("0");
        g
    }

    fn ensure_node(&mut self, name: &str) -> usize {
        if let Some(&idx) = self.index.get(name) {
            return idx;
        }
        let idx = self.nodes.len();
        self.nodes.push(name.to_string());
        self.index.insert(name.to_string(), idx);
        for row in &mut self.dist {
            row.push(INF);
        }
        let mut new_row = vec![INF; idx + 1];
        new_row[idx] = 0;
        self.dist.push(new_row);
        idx
    }

    /// Adds constraint `u - v <= w` (edge `v -> u` with weight `w`).
    fn add_diff(&mut self, u: &str, v: &str, w: i128) {
        let ui = self.ensure_node(u);
        let vi = self.ensure_node(v);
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

    /// Removes all relational facts involving `u` (used when `u` is reassigned),
    /// then resets `u` to `[lo, hi]`.
    fn forget_and_set_interval(&mut self, u: &str, lo: i128, hi: i128) {
        let ui = self.ensure_node(u);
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

    /// Relational transfer function for `u := u + [step_lo, step_hi]`:
    /// preserves `v - u <= d - step_lo` and `u - v <= d + step_hi` plus `sum_le(u, step_var, cap) => u_new <= cap`!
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
        self.forget_and_set_interval(u, new_lo, new_hi);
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

    /// Runs Floyd-Warshall transitive closure. Returns `false` if a negative cycle exists (unsatisfiable!).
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
                    let cand = dik.saturating_add(dkj);
                    if cand < self.dist[i][j] {
                        self.dist[i][j] = cand;
                    }
                }
            }
            if self.dist[k][k] < 0 {
                return false;
            }
        }
        true
    }

    /// Returns tightest known interval `[lo, hi]` for node `u`.
    fn interval(&self, u: &str) -> (i128, i128) {
        let Some(&ui) = self.index.get(u) else {
            return (i64::MIN as i128, i64::MAX as i128);
        };
        let lo = if self.dist[ui][0] >= INF / 2 {
            i64::MIN as i128
        } else {
            -self.dist[ui][0]
        };
        let hi = if self.dist[0][ui] >= INF / 2 {
            i64::MAX as i128
        } else {
            self.dist[0][ui]
        };
        (lo, hi)
    }

    /// Returns upper bound `c` such that `u - v <= c`, if known.
    fn max_diff(&self, u: &str, v: &str) -> Option<i128> {
        let &ui = self.index.get(u)?;
        let &vi = self.index.get(v)?;
        let d = self.dist[vi][ui];
        if d >= INF / 2 { None } else { Some(d) }
    }

    /// Constructs a guaranteed-valid concrete assignment for all nodes (assuming `close() == true`):
    /// `val(u) = -dist[u][0]`, clamped cleanly if unbounded below.
    fn concrete_witness(&self) -> BTreeMap<String, i128> {
        let mut map = BTreeMap::new();
        for (idx, name) in self.nodes.iter().enumerate() {
            if name == "0" {
                continue;
            }
            let val = if self.dist[idx][0] < INF / 2 {
                -self.dist[idx][0]
            } else if self.dist[0][idx] < INF / 2 {
                self.dist[0][idx]
            } else {
                0
            };
            map.insert(name.clone(), val);
        }
        map
    }
}

#[derive(Clone, Debug)]
struct FluxEnv {
    types: HashMap<String, Ty>,
    graph: DiffGraph,
    elem_bounds: HashMap<String, (i128, i128)>,
    f64_signs: HashMap<String, F64Sign>,
    /// Optional explicit Higham relative error tolerance from `requires(fp_reassoc_tol(tol))`.
    fp_reassoc_tol: Option<f64>,
    /// Declared 2D row-major buffer shapes: `buf -> (rows_var, cols_var)` from `requires(shape_2d(buf, r, c))`.
    shapes_2d: HashMap<String, (String, String)>,
    /// Optional GPU parallel grid upper-bound var from `requires(gpu_grid(n))`.
    gpu_grid_var: Option<String>,
    /// Active pure integer `let` expression bindings for Tier-1 SMT VC reconstruction.
    expr_defs: HashMap<String, Expr>,
    /// Variables and float buffers proved finite (not NaN/Inf) via `requires(finite(...))` or derivation.
    finite_vars: HashSet<String>,
    /// Sound upper bounds `v <= u` for float variables (used by bounded `exp(x)` `FP_FINITE` lemma).
    float_upper: HashMap<String, f64>,
    /// Sound pairwise float dominance `a <= b` (e.g., from `b = max(a, c)` -> `a - b <= 0.0`).
    float_le_pairs: HashSet<(String, String)>,
}

impl FluxEnv {
    fn new() -> Self {
        Self {
            types: HashMap::new(),
            graph: DiffGraph::new(),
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
        self.expr_defs.retain(|_, rhs| !expr_mentions_var(rhs, var));
    }

    fn join_from(&mut self, a: &FluxEnv, b: &FluxEnv, mutated: &[String]) {
        // Sound Miné DBM join (`max(d_a, d_b)`) on variables mutated inside the branches;
        // preserves every relational inequality (e.g. `ip <= src_len`, `_pyr_old_ip < ip`)
        // that holds on BOTH branches!
        let existing_nodes = self.graph.nodes.clone();
        for name in mutated {
            self.invalidate_expr_def(name);
            if !(a.finite_vars.contains(name) && b.finite_vars.contains(name)) {
                self.finite_vars.remove(name);
            }
            let Some(ty) = self.types.get(name).copied() else {
                continue;
            };
            if ty.is_int() {
                let (a_lo, a_hi) = a.graph.interval(name);
                let (b_lo, b_hi) = b.graph.interval(name);
                let mut rel_uv = Vec::new();
                let mut rel_vu = Vec::new();
                for other in &existing_nodes {
                    if other == name || other == "0" {
                        continue;
                    }
                    if let (Some(da), Some(db)) =
                        (a.graph.max_diff(name, other), b.graph.max_diff(name, other))
                    {
                        rel_uv.push((other.clone(), da.max(db)));
                    }
                    if let (Some(da), Some(db)) =
                        (a.graph.max_diff(other, name), b.graph.max_diff(other, name))
                    {
                        rel_vu.push((other.clone(), da.max(db)));
                    }
                }
                self.graph
                    .forget_and_set_interval(name, a_lo.min(b_lo), a_hi.max(b_hi));
                for (other, d) in rel_uv {
                    self.graph.add_diff(name, &other, d);
                }
                for (other, d) in rel_vu {
                    self.graph.add_diff(&other, name, d);
                }
            } else if ty.is_float() {
                self.invalidate_float_rel(name);
                let sa = a.f64_signs.get(name).copied().unwrap_or(F64Sign::Any);
                let sb = b.f64_signs.get(name).copied().unwrap_or(F64Sign::Any);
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
        self.graph.close();
    }
}

/// Linear expression `var + offset` (or constant `offset`) extracted for difference-logic checks.
#[derive(Clone, Debug)]
enum LinAtom {
    Const(i128),
    VarPlus(String, i128),
    VarPlusVar(String, String, i128),
}

pub fn verify_module(module: &Module) -> Result<VerifiedArtifacts, VerifyError> {
    verify_module_with_aegraph(module, None)
}

pub fn verify_module_with_aegraph(
    module: &Module,
    aegraph_stats: Option<&BTreeMap<String, crate::aegraph::AegraphStats>>,
) -> Result<VerifiedArtifacts, VerifyError> {
    let pyvir_text = module.to_canonical_pyvir();
    let pyvir_sha256 = sha256_hex(pyvir_text.as_bytes());

    let mut cert = String::new();
    let _ = writeln!(&mut cert, "NYTRO_CERT v1");
    let _ = writeln!(&mut cert, "MODULE {}", module.name);
    let _ = writeln!(&mut cert, "PYVIR_SHA256 {pyvir_sha256}");

    let mut smt2 = String::new();
    let _ = writeln!(
        &mut smt2,
        "; Nytro Tier-1 SMT-LIB2 Verification Conditions (ready for cvc5 --dump-proofs / Carcara)"
    );
    let _ = writeln!(&mut smt2, "; Module: {} | PyVIR SHA-256: {}", module.name, pyvir_sha256);
    let _ = writeln!(&mut smt2, "(set-logic QF_NIA)");

    let mut total_obligations = 0usize;
    let mut fn_var_types = HashMap::new();
    let mut simd_reducible_loops = HashSet::new();

    for func in &module.functions {
        let mut verifier = FnVerifier::new(func);
        let mut rules = verifier.verify_function()?;
        if let Some(ae_map) = aegraph_stats {
            if let Some(st) = ae_map.get(&func.name) {
                for (kind, &cnt) in &st.rule_counts {
                    if cnt > 0 {
                        rules.push(format!("RULE AEGRAPH_REWRITE KIND {kind} COUNT {cnt}"));
                    }
                }
            }
        }
        total_obligations += rules.len();
        let _ = writeln!(&mut cert, "FUNC {} OBLIGATIONS {}", func.name, rules.len());
        for r in &rules {
            let _ = writeln!(&mut cert, "{r}");
        }
        let _ = writeln!(&mut cert, "END_FUNC");
        smt2.push_str(&verifier.smt2_buf);
        fn_var_types.insert(func.name.clone(), verifier.all_var_types);
        for line in verifier.simd_reducible_lines {
            simd_reducible_loops.insert((func.name.clone(), line));
        }
    }

    // Self-audit through the independent `nytro-checker` TCB crate!
    nytro_checker::verify_certificate(&cert, Some(&pyvir_text)).map_err(|e| VerifyError {
        code: "CERT_SELF_CHECK_FAILED",
        function: module.name.clone(),
        span: Span::new(1, 1),
        message: format!("independent nytro-checker rejected generated cert: {e}"),
        counterexample: None,
        z3_model: None,
        suggestion: None,
    })?;

    Ok(VerifiedArtifacts {
        pyvir_text,
        pyvir_sha256,
        pyrcert_text: cert,
        smt2_text: smt2,
        total_obligations,
        fn_var_types,
        simd_reducible_loops,
    })
}

struct FnVerifier<'a> {
    func: &'a Function,
    rules: Vec<String>,
    smt2_buf: String,
    all_var_types: HashMap<String, Ty>,
    req_checks_for_cert: Vec<String>,
    simd_reducible_lines: Vec<usize>,
}

impl<'a> FnVerifier<'a> {
    fn new(func: &'a Function) -> Self {
        Self {
            func,
            rules: Vec::new(),
            smt2_buf: String::new(),
            all_var_types: HashMap::new(),
            req_checks_for_cert: Vec::new(),
            simd_reducible_lines: Vec::new(),
        }
    }

    fn fail(
        &self,
        code: &'static str,
        span: Span,
        msg: impl Into<String>,
        ce: Option<String>,
    ) -> VerifyError {
        VerifyError {
            code,
            function: self.func.name.clone(),
            span,
            message: msg.into(),
            counterexample: ce,
            z3_model: None,
            suggestion: None,
        }
    }

    fn verify_function(&mut self) -> Result<Vec<String>, VerifyError> {
        let mut env = FluxEnv::new();
        let _ = writeln!(&mut self.smt2_buf, "\n; --- Function: {} ---", self.func.name);
        let _ = writeln!(&mut self.smt2_buf, "(push 1)");

        // 1. Register parameters with default domain intervals
        for p in &self.func.params {
            env.types.insert(p.name.clone(), p.ty);
            self.all_var_types.insert(p.name.clone(), p.ty);
            match p.ty {
                Ty::I64 => {
                    env.graph.add_lower(&p.name, i64::MIN as i128);
                    env.graph.add_upper(&p.name, i64::MAX as i128);
                    let _ = writeln!(&mut self.smt2_buf, "(declare-const {} Int)", p.name);
                }
                Ty::I32 => {
                    env.graph.add_lower(&p.name, i32::MIN as i128);
                    env.graph.add_upper(&p.name, i32::MAX as i128);
                    let _ = writeln!(&mut self.smt2_buf, "(declare-const {} Int)", p.name);
                    let _ = writeln!(
                        &mut self.smt2_buf,
                        "(assert (and (<= {} {}) (<= {} {})))",
                        smt_int(i32::MIN as i128),
                        p.name,
                        p.name,
                        i32::MAX
                    );
                }
                Ty::I16 => {
                    env.graph.add_lower(&p.name, i16::MIN as i128);
                    env.graph.add_upper(&p.name, i16::MAX as i128);
                    let _ = writeln!(&mut self.smt2_buf, "(declare-const {} Int)", p.name);
                    let _ = writeln!(
                        &mut self.smt2_buf,
                        "(assert (and (<= {} {}) (<= {} {})))",
                        smt_int(i16::MIN as i128),
                        p.name,
                        p.name,
                        i16::MAX
                    );
                }
                Ty::I8 => {
                    env.graph.add_lower(&p.name, -128);
                    env.graph.add_upper(&p.name, 127);
                    let _ = writeln!(&mut self.smt2_buf, "(declare-const {} Int)", p.name);
                    let _ = writeln!(&mut self.smt2_buf, "(assert (and (<= (- 128) {}) (<= {} 127)))", p.name, p.name);
                }
                Ty::U64 => {
                    env.graph.add_lower(&p.name, 0);
                    env.graph.add_upper(&p.name, u64::MAX as i128);
                    let _ = writeln!(&mut self.smt2_buf, "(declare-const {} Int)", p.name);
                    let _ = writeln!(
                        &mut self.smt2_buf,
                        "(assert (and (<= 0 {}) (<= {} {})))",
                        p.name,
                        p.name,
                        u64::MAX
                    );
                }
                Ty::U32 => {
                    env.graph.add_lower(&p.name, 0);
                    env.graph.add_upper(&p.name, u32::MAX as i128);
                    let _ = writeln!(&mut self.smt2_buf, "(declare-const {} Int)", p.name);
                    let _ = writeln!(
                        &mut self.smt2_buf,
                        "(assert (and (<= 0 {}) (<= {} {})))",
                        p.name,
                        p.name,
                        u32::MAX
                    );
                }
                Ty::U16 => {
                    env.graph.add_lower(&p.name, 0);
                    env.graph.add_upper(&p.name, u16::MAX as i128);
                    let _ = writeln!(&mut self.smt2_buf, "(declare-const {} Int)", p.name);
                    let _ = writeln!(
                        &mut self.smt2_buf,
                        "(assert (and (<= 0 {}) (<= {} {})))",
                        p.name,
                        p.name,
                        u16::MAX
                    );
                }
                Ty::U8 => {
                    env.graph.add_lower(&p.name, 0);
                    env.graph.add_upper(&p.name, 255);
                    let _ = writeln!(&mut self.smt2_buf, "(declare-const {} Int)", p.name);
                    let _ = writeln!(&mut self.smt2_buf, "(assert (and (<= 0 {}) (<= {} 255)))", p.name, p.name);
                }
                Ty::F64 | Ty::F32 | Ty::F16 | Ty::BF16 => {
                    env.f64_signs.insert(p.name.clone(), F64Sign::Any);
                }
                Ty::Slice(ety) | Ty::MutSlice(ety) => {
                    let len_node = format!("len_{}", p.name);
                    env.graph.add_lower(&len_node, 0);
                    env.graph.add_upper(&len_node, DEFAULT_MAX_LEN);
                    if let Some(eb) = default_elem_int_bounds(ety) {
                        env.elem_bounds.insert(p.name.clone(), eb);
                    }
                    let _ = writeln!(&mut self.smt2_buf, "(declare-const {} Int)", len_node);
                    let _ = writeln!(&mut self.smt2_buf, "(assert (>= {} 0))", len_node);
                }
                Ty::Slice2D(ety) | Ty::MutSlice2D(ety) => {
                    let r_node = format!("rows_{}", p.name);
                    let c_node = format!("cols_{}", p.name);
                    env.graph.add_lower(&r_node, 0);
                    env.graph.add_upper(&r_node, DEFAULT_MAX_LEN);
                    env.graph.add_lower(&c_node, 0);
                    env.graph.add_upper(&c_node, DEFAULT_MAX_LEN);
                    if let Some(eb) = default_elem_int_bounds(ety) {
                        env.elem_bounds.insert(p.name.clone(), eb);
                    }
                    let _ = writeln!(&mut self.smt2_buf, "(declare-const {} Int)", r_node);
                    let _ = writeln!(&mut self.smt2_buf, "(assert (>= {} 0))", r_node);
                    let _ = writeln!(&mut self.smt2_buf, "(declare-const {} Int)", c_node);
                    let _ = writeln!(&mut self.smt2_buf, "(assert (>= {} 0))", c_node);
                }
                Ty::Slice3D(ety) | Ty::MutSlice3D(ety) => {
                    for prefix in ["dim0", "dim1", "dim2"] {
                        let d_node = format!("{prefix}_{}", p.name);
                        env.graph.add_lower(&d_node, 0);
                        env.graph.add_upper(&d_node, DEFAULT_MAX_LEN);
                        let _ = writeln!(&mut self.smt2_buf, "(declare-const {} Int)", d_node);
                        let _ = writeln!(&mut self.smt2_buf, "(assert (>= {} 0))", d_node);
                    }
                    if let Some(eb) = default_elem_int_bounds(ety) {
                        env.elem_bounds.insert(p.name.clone(), eb);
                    }
                }
                Ty::Bool | Ty::Void => {}
            }
        }
        // Declare compile-time-bounded stack `LocalArray[T, N]` lengths in SMT2 preamble
        {
            fn collect_la(stmts: &[Stmt], out: &mut Vec<(String, usize)>) {
                for s in stmts {
                    match s {
                        Stmt::LocalArray { name, len, .. } => {
                            if !out.iter().any(|(n, _)| n == name) {
                                out.push((name.clone(), *len));
                            }
                        }
                        Stmt::ForRange { body, .. } | Stmt::While { body, .. } => {
                            collect_la(body, out);
                        }
                        Stmt::If { then_body, else_body, .. } => {
                            collect_la(then_body, out);
                            collect_la(else_body, out);
                        }
                        _ => {}
                    }
                }
            }
            let mut local_arrays = Vec::new();
            collect_la(&self.func.body, &mut local_arrays);
            for (la_name, la_len) in local_arrays {
                let len_node = format!("len_{la_name}");
                let _ = writeln!(&mut self.smt2_buf, "(declare-const {} Int)", len_node);
                let _ = writeln!(&mut self.smt2_buf, "(assert (= {} {}))", len_node, la_len);
            }
        }

        // 2. Ingest `requires(...)` preconditions
        for (req, sp) in &self.func.requires {
            self.assume_expr(&mut env, req, true, *sp)?;
        }

        // Propagate lower/upper length bounds implied by `shape_2d`, `sum_le`, and `mul_le`!
        if env.graph.close() {
            for (buf, (rv, cv)) in env.shapes_2d.clone() {
                let (rlo, rhi) = env.graph.interval(&rv);
                let (clo, chi) = env.graph.interval(&cv);
                let len_node = format!("len_{buf}");
                if rlo >= 0 && clo >= 0 {
                    env.graph.add_lower(&len_node, rlo.saturating_mul(clo));
                }
                if rhi >= 0 && chi >= 0 && rhi < 1_000_000 && chi < 1_000_000 {
                    env.graph.add_upper(&len_node, rhi.saturating_mul(chi));
                }
            }
            for (a, b, lim) in env.graph.sum_le.clone() {
                let (a_lo, _) = env.graph.interval(&a);
                let (b_lo, _) = env.graph.interval(&b);
                if b_lo >= 0 {
                    env.graph.add_diff(&a, &lim, -b_lo);
                }
                if a_lo >= 0 {
                    env.graph.add_diff(&b, &lim, -a_lo);
                }
            }
            for (lhs, rhs, fac, is_eq) in env.graph.mul_le.clone() {
                if is_eq {
                    let (r_lo, _) = env.graph.interval(&rhs);
                    match fac {
                        MulFactor::Var(fv) => {
                            let (f_lo, _) = env.graph.interval(&fv);
                            if r_lo >= 1 && f_lo >= 1 {
                                env.graph.add_diff(&rhs, &lhs, 0);
                                env.graph.add_diff(&fv, &lhs, 0);
                            }
                        }
                        MulFactor::Const(c) if c >= 1 && r_lo >= 1 => {
                            env.graph.add_diff(&rhs, &lhs, 0);
                        }
                        _ => {}
                    }
                }
            }
            for (lhs, rhs, fac) in env.graph.mul_ge.clone() {
                let (r_lo, _) = env.graph.interval(&rhs);
                match fac {
                    MulFactor::Var(fv) => {
                        let (f_lo, _) = env.graph.interval(&fv);
                        if r_lo >= 0 && f_lo >= 0 {
                            env.graph.add_lower(&lhs, r_lo.saturating_mul(f_lo));
                        }
                        if r_lo >= 1 && f_lo >= 1 {
                            env.graph.add_diff(&rhs, &lhs, 0);
                            env.graph.add_diff(&fv, &lhs, 0);
                        }
                    }
                    MulFactor::Const(c) => {
                        if r_lo >= 0 && c >= 0 {
                            env.graph.add_lower(&lhs, r_lo.saturating_mul(c));
                        }
                        if c >= 1 && r_lo >= 1 {
                            env.graph.add_diff(&rhs, &lhs, 0);
                        }
                    }
                }
            }
        }

        // 3. Anti-Gaming Spec-Vacuity Gate: check satisfiability & emit concrete witness!
        if !env.graph.close() {
            return Err(self.fail(
                "SPEC_VACUOUS",
                self.func.span,
                "preconditions (`requires`) are contradictory / unsatisfiable (vacuous spec rejected by anti-gaming gate)",
                Some("negative cycle in precondition difference graph".into()),
            ));
        }
        let mut witness = env.graph.concrete_witness();
        // Fixpoint-refine witness for nonlinear multiplicative (`dim0_q == dim0_k * kv_groups`)
        // and 3-var additive (`past_len + dim1_q <= dim1_k`) preconditions, propagating DBM edges!
        let propagate_up = |w: &mut BTreeMap<String, i128>, g: &DiffGraph| {
            let n = g.nodes.len();
            for _ in 0..n.min(16) {
                let mut changed = false;
                for (ui, u_name) in g.nodes.iter().enumerate() {
                    if u_name == "0" {
                        continue;
                    }
                    let Some(&u_val) = w.get(u_name) else {
                        continue;
                    };
                    for (vi, v_name) in g.nodes.iter().enumerate() {
                        if v_name == "0" || ui == vi {
                            continue;
                        }
                        let d = g.dist[vi][ui]; // u - v <= d  ==>  v >= u - d
                        if d < INF / 2 {
                            let req_v = u_val.saturating_sub(d);
                            if let Some(cur_v) = w.get_mut(v_name) {
                                if req_v > *cur_v {
                                    *cur_v = req_v;
                                    changed = true;
                                }
                            }
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
        };
        for _ in 0..8 {
            let mut changed = false;
            for (a, b, lim) in &env.graph.sum_le {
                if let (Some(&av), Some(&bv), Some(&lv)) = (witness.get(a), witness.get(b), witness.get(lim)) {
                    let s = av.saturating_add(bv);
                    if s > lv {
                        witness.insert(lim.clone(), s);
                        changed = true;
                    }
                }
            }
            for (lhs, rhs, fac, is_eq) in &env.graph.mul_le {
                let fv = match fac {
                    MulFactor::Var(v) => witness.get(v).copied(),
                    MulFactor::Const(c) => Some(*c),
                };
                if let (Some(&lv), Some(&rv), Some(fv)) = (witness.get(lhs), witness.get(rhs), fv) {
                    let prod = rv.saturating_mul(fv);
                    if *is_eq && lv < prod {
                        witness.insert(lhs.clone(), prod);
                        changed = true;
                    } else if lv > prod && fv > 0 {
                        let new_r = (lv + fv - 1) / fv;
                        witness.insert(rhs.clone(), new_r);
                        if *is_eq {
                            witness.insert(lhs.clone(), new_r.saturating_mul(fv));
                        }
                        changed = true;
                    }
                }
            }
            for (lhs, rhs, fac) in &env.graph.mul_ge {
                let fv = match fac {
                    MulFactor::Var(v) => witness.get(v).copied(),
                    MulFactor::Const(c) => Some(*c),
                };
                if let (Some(&lv), Some(&rv), Some(fv)) = (witness.get(lhs), witness.get(rhs), fv) {
                    if let Some(prod) = rv.checked_mul(fv) {
                        if prod >= i64::MIN as i128 && prod <= i64::MAX as i128 && lv < prod {
                            witness.insert(lhs.clone(), prod);
                            changed = true;
                        }
                    }
                }
            }
            // Refine witness for general nonlinear / bilinear preconditions such as
            // `len(dp) == (len(a) + 1) * (len(b) + 1)` or `len(buf) >= rows * cols`.
            for (req, _) in &self.func.requires {
                if let Expr::BinOp { op, lhs, rhs, .. } = req {
                    let target_var = match lhs.as_ref() {
                        Expr::Var(v, _) => Some(v.clone()),
                        Expr::Len(b, _) => Some(format!("len_{b}")),
                        Expr::Rows(b, _) => Some(format!("rows_{b}")),
                        Expr::Cols(b, _) => Some(format!("cols_{b}")),
                        Expr::Dim0(b, _) => Some(format!("dim0_{b}")),
                        Expr::Dim1(b, _) => Some(format!("dim1_{b}")),
                        Expr::Dim2(b, _) => Some(format!("dim2_{b}")),
                        _ => None,
                    };
                    if let (Some(lv_name), Some(rv)) = (target_var, eval_int_in_witness(rhs, &witness)) {
                        if rv >= i64::MIN as i128 && rv <= i64::MAX as i128 {
                            if let Some(&lv) = witness.get(&lv_name) {
                                let should_update = match op {
                                    BinOp::Eq => lv != rv,
                                    BinOp::Ge => lv < rv,
                                    BinOp::Gt => lv <= rv,
                                    _ => false,
                                };
                                if should_update {
                                    let new_v = if *op == BinOp::Gt { rv.saturating_add(1) } else { rv };
                                    if new_v <= i64::MAX as i128 {
                                        witness.insert(lv_name, new_v);
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if changed {
                propagate_up(&mut witness, &env.graph);
            } else {
                break;
            }
        }
        // Independently validate witness against every integer `requires` clause (rejects vacuous nonlinear specs!)
        for (req, sp) in &self.func.requires {
            if !witness_satisfies_int_req(req, &witness) {
                return Err(self.fail(
                    "SPEC_VACUOUS",
                    *sp,
                    format!(
                        "preconditions (`requires`) are contradictory / unsatisfiable for `{}` (vacuous nonlinear spec rejected)",
                        req.format_canonical()
                    ),
                    Some(format!("witness={witness:?}")),
                ));
            }
        }
        // Verify witness explicitly satisfies all recorded checks
        let witness_str = if witness.is_empty() {
            "EMPTY".to_string()
        } else {
            witness
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect::<Vec<_>>()
                .join(",")
        };
        let checks_str = if self.req_checks_for_cert.is_empty() {
            "NONE".to_string()
        } else {
            self.req_checks_for_cert.join(";")
        };
        self.rules.push(format!(
            "RULE NON_VACUOUS WITNESS {witness_str} CHECKS {checks_str}"
        ));

        // 4. Verify function body statements
        self.verify_block(&mut env, &self.func.body, None)?;

        // 5. Verify structural `ensures(batch_invariant(out))` postconditions (`RULE BATCH_INVARIANT`)
        self.verify_batch_invariant_ensures()?;

        // 6. Verify side-channel constant-time taint freedom (`RULE CONSTANT_TIME`) for `Secret[...]` params
        self.verify_constant_time()?;

        let _ = writeln!(&mut self.smt2_buf, "(pop 1)");
        Ok(self.rules.clone())
    }

    /// Structural batch-invariance proof (`RULE BATCH_INVARIANT`, SGLang lesson #16):
    /// Proves that row `r` of `out` depends ONLY on row `r` and per-row extents (`cols(...)`),
    /// never on batch size `rows(...)` or any cross-row element `buf[r', c]` with `r' != r`.
    fn verify_batch_invariant_ensures(&mut self) -> Result<(), VerifyError> {
        for (ens, esp) in &self.func.ensures {
            let Expr::Call { name, args, .. } = ens else { continue };
            if name != "batch_invariant" {
                continue;
            }
            let Some(Expr::Var(out_name, _)) = args.first() else {
                return Err(self.fail(
                    "BAD_SPEC",
                    *esp,
                    "invalid `batch_invariant(out)` syntax (expected 1 MutSlice2D parameter name)",
                    None,
                ));
            };
            if args.len() != 1 {
                return Err(self.fail(
                    "BAD_SPEC",
                    *esp,
                    "invalid `batch_invariant(out)` syntax (expected 1 argument)",
                    None,
                ));
            }
            let is_mut_2d = self
                .func
                .params
                .iter()
                .any(|p| p.name == *out_name && matches!(p.ty, Ty::MutSlice2D(_)));
            if !is_mut_2d {
                return Err(self.fail(
                    "BATCH_INVARIANCE_VIOLATION",
                    *esp,
                    format!("`batch_invariant({out_name})` requires `{out_name}` to be a `MutSlice2D` parameter"),
                    None,
                ));
            }
            if let Err(reason) = check_fn_batch_invariant(&self.func.body, out_name) {
                return Err(self.fail(
                    "BATCH_INVARIANCE_VIOLATION",
                    *esp,
                    format!("`ensures(batch_invariant({out_name}))` failed: {reason}"),
                    Some("batch-size=1 vs batch-size=B may diverge (depends on `rows(...)` or cross-row index)".into()),
                ));
            }
            self.rules
                .push(format!("RULE BATCH_INVARIANT OUT {out_name} ROWS_INDEP 1"));
        }
        Ok(())
    }

    /// Formal constant-time side-channel verification (`RULE CONSTANT_TIME`, v3.0.0):
    /// Proves via flow-sensitive fixpoint secret taint analysis that no `Secret[...]` parameter
    /// (nor any value derived from it) can ever influence:
    /// 1. Any branch or loop condition/bound (`if` / `while` / `for` — zero control-flow timing leaks),
    /// 2. Any memory or stack-array index (`buf[idx]` — zero cache-timing / S-box side channels), or
    /// 3. Any variable-time hardware division/modulo (`/` / `//` / `%`).
    fn verify_constant_time(&mut self) -> Result<(), VerifyError> {
        let secret_params: Vec<String> = self
            .func
            .params
            .iter()
            .filter(|p| p.is_secret)
            .map(|p| p.name.clone())
            .collect();
        if secret_params.is_empty() {
            return Ok(());
        }
        if let Err((sp, reason)) = check_fn_constant_time(&self.func.body, &secret_params) {
            return Err(self.fail(
                "CONSTANT_TIME_VIOLATION",
                sp,
                format!("constant-time side-channel check failed: {reason}"),
                Some(
                    "Secret values may only flow through constant-time arithmetic/bitwise ops (`+`, `-`, `*`, `&`, `|`, `^`, `<<`, `>>`); use branchless bitmasks instead of secret `if`/indexing/`/`"
                        .into(),
                ),
            ));
        }
        self.rules.push(format!(
            "RULE CONSTANT_TIME SECRETS {} BRANCH_FREE 1 INDEX_FREE 1 DIV_FREE 1",
            secret_params.len()
        ));
        Ok(())
    }

    fn assume_expr(
        &mut self,
        env: &mut FluxEnv,
        expr: &Expr,
        record_for_cert: bool,
        span: Span,
    ) -> Result<(), VerifyError> {
        match expr {
            Expr::BinOp { op: BinOp::And, lhs, rhs, .. } => {
                self.assume_expr(env, lhs, record_for_cert, span)?;
                self.assume_expr(env, rhs, record_for_cert, span)?;
                Ok(())
            }
            // 2D matrix shape contract: `shape_2d(buf, rows, cols)` => `len(buf) == rows * cols`
            Expr::Call { name, args, .. } if name == "shape_2d" && args.len() == 3 => {
                if let (Expr::Var(buf, _), Expr::Var(rows, _), Expr::Var(cols, _)) =
                    (&args[0], &args[1], &args[2])
                {
                    env.shapes_2d.insert(buf.clone(), (rows.clone(), cols.clone()));
                    let _ = writeln!(
                        &mut self.smt2_buf,
                        "(assert (= len_{buf} (* {rows} {cols})))"
                    );
                    return Ok(());
                }
                Err(self.fail("BAD_SPEC", span, "invalid `shape_2d(buf, rows, cols)` syntax", None))
            }
            // GPU parallel grid marker: `gpu_grid(n)` enables strict GPU data-race freedom verification!
            Expr::Call { name, args, .. } if name == "gpu_grid" && args.len() == 1 => {
                if let Expr::Var(nvar, _) = &args[0] {
                    env.gpu_grid_var = Some(nvar.clone());
                    return Ok(());
                }
                if let Expr::Len(buf, _) = &args[0] {
                    env.gpu_grid_var = Some(format!("len_{buf}"));
                    return Ok(());
                }
                Err(self.fail("BAD_SPEC", span, "invalid `gpu_grid(n)` syntax", None))
            }
            // Explicit IEEE-754 Higham reassociation error tolerance: `fp_reassoc_tol(1e-10)`
            Expr::Call { name, args, .. } if name == "fp_reassoc_tol" && args.len() == 1 => {
                if let Some(tol) = const_float_expr(&args[0]) {
                    if !tol.is_finite() || tol <= 0.0 {
                        return Err(self.fail(
                            "BAD_SPEC",
                            span,
                            "fp_reassoc_tol(tol) requires a positive finite float tolerance",
                            None,
                        ));
                    }
                    env.fp_reassoc_tol = Some(tol);
                    return Ok(());
                }
                Err(self.fail("BAD_SPEC", span, "invalid `fp_reassoc_tol(tol)` syntax", None))
            }
            // Floating-point finiteness contract or runtime branch guard: `finite(x)` / `isfinite(x)`
            Expr::Call { name, args, .. } if matches!(name.as_str(), "finite" | "isfinite") && args.len() == 1 => {
                if let Expr::Var(v, _) = &args[0] {
                    env.finite_vars.insert(v.clone());
                    return Ok(());
                }
                if name == "isfinite" {
                    return Ok(());
                }
                Err(self.fail("BAD_SPEC", span, "invalid `finite(var)` syntax", None))
            }
            // Liquid element-bound refinement: `all_in(buf, lo, hi)`
            Expr::Call { name, args, .. } if name == "all_in" && args.len() == 3 => {
                if let (Expr::Var(buf, _), Some(lo), Some(hi)) = (
                    &args[0],
                    const_int_expr(&args[1]),
                    const_int_expr(&args[2]),
                ) {
                    if lo > hi {
                        return Err(self.fail(
                            "SPEC_VACUOUS",
                            span,
                            format!("all_in({buf}, {lo}, {hi}) has empty range {lo} > {hi}"),
                            None,
                        ));
                    }
                    env.elem_bounds.insert(buf.clone(), (lo, hi));
                    return Ok(());
                }
                Err(self.fail("BAD_SPEC", span, "invalid `all_in(buf, lo, hi)` syntax", None))
            }
            Expr::BinOp { op, lhs, rhs, .. }
                if matches!(op, BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne) =>
            {
                // Handle f64/f32 sign preconditions & NaN-safe branch narrowing (`x > 0.0`, `0.0 <= x`, `x >= f32(0.0)`)
                let float_cmp = match (lhs.as_ref(), rhs.as_ref()) {
                    (Expr::Var(v, _), r) if env.types.get(v).map(|t| t.is_float()).unwrap_or(false) => {
                        const_float_expr(r).map(|fv| (v.clone(), *op, fv))
                    }
                    (l, Expr::Var(v, _)) if env.types.get(v).map(|t| t.is_float()).unwrap_or(false) => {
                        const_float_expr(l).map(|fv| (v.clone(), flip_cmp(*op), fv))
                    }
                    _ => None,
                };
                if let Some((v, fop, fval)) = float_cmp {
                    if fval.is_finite() && matches!(fop, BinOp::Le | BinOp::Lt | BinOp::Eq) {
                        let next_u = env
                            .float_upper
                            .get(&v)
                            .copied()
                            .map(|prev| prev.min(fval))
                            .unwrap_or(fval);
                        env.float_upper.insert(v.clone(), next_u);
                    }
                    if fop == BinOp::Gt && fval >= 0.0 {
                        env.f64_signs.insert(v, F64Sign::StrictPos);
                    } else if fop == BinOp::Ge && fval > 0.0 {
                        env.f64_signs.insert(v, F64Sign::StrictPos);
                    } else if fop == BinOp::Ge && fval >= 0.0 {
                        env.f64_signs.insert(v, F64Sign::NonNeg);
                    } else if fop == BinOp::Lt && fval <= 0.0 {
                        env.f64_signs.insert(v, F64Sign::StrictNeg);
                    }
                    return Ok(());
                }
                self.assume_int_cmp(env, *op, lhs, rhs, record_for_cert);
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn assume_int_cmp(
        &mut self,
        env: &mut FluxEnv,
        op: BinOp,
        lhs: &Expr,
        rhs: &Expr,
        record_for_cert: bool,
    ) {
        let la = extract_lin_atom(lhs);
        let ra = extract_lin_atom(rhs);
        match (la, ra) {
            (Some(LinAtom::VarPlus(u, u_off)), Some(LinAtom::Const(c))) => {
                // u + u_off <op> c  ==>  u <op> c - u_off
                let rhs_c = c - u_off;
                match op {
                    BinOp::Lt => env.graph.add_upper(&u, rhs_c - 1),
                    BinOp::Le => env.graph.add_upper(&u, rhs_c),
                    BinOp::Gt => env.graph.add_lower(&u, rhs_c + 1),
                    BinOp::Ge => env.graph.add_lower(&u, rhs_c),
                    BinOp::Eq => {
                        env.graph.add_lower(&u, rhs_c);
                        env.graph.add_upper(&u, rhs_c);
                    }
                    _ => {}
                }
                if record_for_cert && u_off == 0 {
                    if let Some(sym) = cmp_sym(op) {
                        self.req_checks_for_cert.push(format!("{u}{sym}{c}"));
                        let smt_op = smt_cmp_op(sym);
                        let _ = writeln!(&mut self.smt2_buf, "(assert ({smt_op} {u} {}))", smt_int(c));
                    }
                }
            }
            (Some(LinAtom::Const(c)), Some(LinAtom::VarPlus(v, v_off))) => {
                let flipped = flip_cmp(op);
                self.assume_int_cmp(env, flipped, rhs, lhs, record_for_cert);
                let _ = (c, v, v_off);
            }
            (Some(LinAtom::VarPlus(u, u_off)), Some(LinAtom::VarPlus(v, v_off))) => {
                // u + u_off <op> v + v_off  ==>  u - v <op> v_off - u_off
                let diff = v_off - u_off;
                match op {
                    BinOp::Lt => env.graph.add_diff(&u, &v, diff - 1),
                    BinOp::Le => env.graph.add_diff(&u, &v, diff),
                    BinOp::Gt => env.graph.add_diff(&v, &u, -diff - 1),
                    BinOp::Ge => env.graph.add_diff(&v, &u, -diff),
                    BinOp::Eq => {
                        env.graph.add_diff(&u, &v, diff);
                        env.graph.add_diff(&v, &u, -diff);
                    }
                    _ => {}
                }
                if record_for_cert && u_off == 0 && v_off == 0 {
                    if let Some(sym) = cmp_sym(op) {
                        self.req_checks_for_cert.push(format!("{u}{sym}{v}"));
                        let smt_op = smt_cmp_op(sym);
                        let _ = writeln!(&mut self.smt2_buf, "(assert ({smt_op} {u} {v}))");
                    }
                }
            }
            // 3-variable sum guard: `a + b <= limit`, `a + b < limit`, or `a + b == limit`
            (Some(LinAtom::VarPlusVar(a, b, 0)), Some(LinAtom::VarPlus(limit, 0)))
                if matches!(op, BinOp::Le | BinOp::Lt | BinOp::Eq) =>
            {
                if record_for_cert {
                    if let Some(sym) = cmp_sym(op) {
                        self.req_checks_for_cert.push(format!("{a}+{b}{sym}{limit}"));
                        let smt_op = smt_cmp_op(sym);
                        let _ = writeln!(&mut self.smt2_buf, "(assert ({smt_op} (+ {a} {b}) {limit}))");
                    }
                }
                env.graph.sum_le.push((a, b, limit));
            }
            (Some(LinAtom::VarPlus(limit, 0)), Some(LinAtom::VarPlusVar(a, b, 0)))
                if matches!(op, BinOp::Ge | BinOp::Gt | BinOp::Eq) =>
            {
                let norm_op = match op {
                    BinOp::Ge => BinOp::Le,
                    BinOp::Gt => BinOp::Lt,
                    _ => BinOp::Eq,
                };
                if record_for_cert {
                    if let Some(sym) = cmp_sym(norm_op) {
                        self.req_checks_for_cert.push(format!("{a}+{b}{sym}{limit}"));
                        let smt_op = smt_cmp_op(sym);
                        let _ = writeln!(&mut self.smt2_buf, "(assert ({smt_op} (+ {a} {b}) {limit}))");
                    }
                }
                env.graph.sum_le.push((a, b, limit));
            }
            _ => {
                // Multiplicative GQA/tiling bounds: `A == B * C` or `A <= B * C` (and flipped `B * C >= A` / `B * C == A`)
                let mul_pair = if let (Some(LinAtom::VarPlus(a, 0)), Some((b, fac))) =
                    (extract_lin_atom(lhs), extract_mul_rhs(rhs))
                {
                    if matches!(op, BinOp::Le | BinOp::Eq) {
                        Some((a, b, fac, op == BinOp::Eq))
                    } else {
                        None
                    }
                } else if let (Some((b, fac)), Some(LinAtom::VarPlus(a, 0))) =
                    (extract_mul_rhs(lhs), extract_lin_atom(rhs))
                {
                    if matches!(op, BinOp::Ge | BinOp::Eq) {
                        Some((a, b, fac, op == BinOp::Eq))
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some((a, b, fac, is_eq)) = mul_pair {
                    if record_for_cert {
                        let sym = if is_eq { "==" } else { "<=" };
                        let f_s = match &fac {
                            MulFactor::Var(v) => v.clone(),
                            MulFactor::Const(c) => c.to_string(),
                        };
                        self.req_checks_for_cert.push(format!("{a}{sym}{b}*{f_s}"));
                        let smt_op = smt_cmp_op(sym);
                        let _ = writeln!(&mut self.smt2_buf, "(assert ({smt_op} {a} (* {b} {f_s})))");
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
                    env.graph.mul_le.push((a, b, fac, is_eq));
                    if let Some(c) = comm {
                        env.graph.mul_le.push(c);
                    }
                } else {
                    // Multiplicative lower bounds: `A >= B * C` or flipped `B * C <= A`
                    let mul_ge_pair = if let (Some(LinAtom::VarPlus(a, 0)), Some((b, fac))) =
                        (extract_lin_atom(lhs), extract_mul_rhs(rhs))
                    {
                        if op == BinOp::Ge {
                            Some((a, b, fac))
                        } else {
                            None
                        }
                    } else if let (Some((b, fac)), Some(LinAtom::VarPlus(a, 0))) =
                        (extract_mul_rhs(lhs), extract_lin_atom(rhs))
                    {
                        if op == BinOp::Le {
                            Some((a, b, fac))
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    if let Some((a, b, fac)) = mul_ge_pair {
                        if record_for_cert {
                            let f_s = match &fac {
                                MulFactor::Var(v) => v.clone(),
                                MulFactor::Const(c) => c.to_string(),
                            };
                            self.req_checks_for_cert.push(format!("{a}>={b}*{f_s}"));
                            let _ = writeln!(&mut self.smt2_buf, "(assert (>= {a} (* {b} {f_s})))");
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
                        env.graph.mul_ge.push((a, b, fac));
                        if let Some(c) = comm {
                            env.graph.mul_ge.push(c);
                        }
                    }
                }
            }
        }
    }

    fn verify_block(
        &mut self,
        env: &mut FluxEnv,
        stmts: &[Stmt],
        loop_max_iters: Option<i128>,
    ) -> Result<(), VerifyError> {
        for stmt in stmts {
            self.verify_stmt(env, stmt, loop_max_iters)?;
        }
        Ok(())
    }

    /// Verifies a `while` loop body while preserving distinct non-exiting leaf environments
    /// across tail `if`/`elif`/`else` branches and `continue` statements for sharp
    /// invariant-preservation & `decreases(...)` termination proofs!
    fn verify_block_collecting_leaves(
        &mut self,
        env: &mut FluxEnv,
        stmts: &[Stmt],
        leaves: &mut Vec<FluxEnv>,
    ) -> Result<(), VerifyError> {
        for (idx, stmt) in stmts.iter().enumerate() {
            match stmt {
                Stmt::Return(_, _) | Stmt::ReturnTuple(_, _) | Stmt::Break(_) => {
                    self.verify_stmt(env, stmt, None)?;
                    return Ok(());
                }
                Stmt::Continue(_) => {
                    leaves.push(env.clone());
                    return Ok(());
                }
                Stmt::If { cond, then_body, else_body, span }
                    if else_body.is_empty() && then_body.iter().any(|s| matches!(s, Stmt::Continue(_))) =>
                {
                    let _ = self.verify_expr(env, cond, *span)?;
                    let mut then_env = env.clone();
                    self.assume_expr(&mut then_env, cond, false, *span)?;
                    if then_env.graph.close() {
                        self.verify_block_collecting_leaves(&mut then_env, then_body, leaves)?;
                    }
                    let mut else_env = env.clone();
                    if !is_float_cmp(cond, env) {
                        if let Some(neg) = negate_cmp(cond) {
                            self.assume_expr(&mut else_env, &neg, false, *span)?;
                        }
                    }
                    if else_env.graph.close() {
                        *env = else_env;
                    } else {
                        return Ok(());
                    }
                }
                Stmt::If { cond, then_body, else_body, span } if idx + 1 == stmts.len() => {
                    let _ = self.verify_expr(env, cond, *span)?;
                    let mut then_env = env.clone();
                    self.assume_expr(&mut then_env, cond, false, *span)?;
                    if then_env.graph.close() {
                        self.verify_block_collecting_leaves(&mut then_env, then_body, leaves)?;
                    }
                    let mut else_env = env.clone();
                    if !is_float_cmp(cond, env) {
                        if let Some(neg) = negate_cmp(cond) {
                            self.assume_expr(&mut else_env, &neg, false, *span)?;
                        }
                    }
                    if else_env.graph.close() {
                        if else_body.is_empty() {
                            leaves.push(else_env);
                        } else {
                            self.verify_block_collecting_leaves(&mut else_env, else_body, leaves)?;
                        }
                    }
                    return Ok(());
                }
                _ => {
                    self.verify_stmt(env, stmt, None)?;
                }
            }
        }
        leaves.push(env.clone());
        Ok(())
    }

    fn verify_stmt(
        &mut self,
        env: &mut FluxEnv,
        stmt: &Stmt,
        loop_max_iters: Option<i128>,
    ) -> Result<(), VerifyError> {
        match stmt {
            Stmt::Requires(_, _) | Stmt::Ensures(_, _) | Stmt::Break(_) | Stmt::Continue(_) => {
                Ok(())
            }
            Stmt::LocalArray { name, elem, len, .. } => {
                let len_node = format!("len_{name}");
                env.types.insert(name.clone(), Ty::MutSlice(*elem));
                self.all_var_types.insert(name.clone(), Ty::MutSlice(*elem));
                env.graph.forget_and_set_interval(&len_node, *len as i128, *len as i128);
                env.graph.close();
                if matches!(elem, ElemTy::F64 | ElemTy::F32 | ElemTy::F16 | ElemTy::BF16) {
                    env.finite_vars.insert(name.clone());
                }
                Ok(())
            }
            Stmt::Let { name, ty, value, span } => {
                let (val_ty, val_int, val_f64) = self.verify_expr(env, value, *span)?;
                let rhs_finite = is_expr_finite(env, value);
                let resolved_ty = ty.unwrap_or(val_ty);
                env.types.insert(name.clone(), resolved_ty);
                self.all_var_types.insert(name.clone(), resolved_ty);
                if rhs_finite {
                    env.finite_vars.insert(name.clone());
                } else {
                    env.finite_vars.remove(name);
                }
                if resolved_ty.is_int() {
                    let (lo, hi) = val_int.unwrap_or((i64::MIN as i128, i64::MAX as i128));
                    let div_bound = if let Expr::BinOp { op: BinOp::FloorDiv, lhs, rhs, .. } = value {
                        derive_div_bound_flux(env, lhs, rhs)
                    } else {
                        None
                    };
                    // Detect midpoint `mid = lo + (hi - lo) // 2` where `lo < hi` => `lo <= mid <= hi - 1`!
                    let midpoint_pair = match value {
                        Expr::BinOp { op: BinOp::Add, lhs, rhs, .. } => {
                            if let (
                                Expr::Var(a, _),
                                Expr::BinOp { op: BinOp::FloorDiv, lhs: num, rhs: den, .. },
                            ) = (lhs.as_ref(), rhs.as_ref())
                            {
                                if matches!(den.as_ref(), Expr::Int(2, _)) {
                                    if let Expr::BinOp { op: BinOp::Sub, lhs: b_e, rhs: a2_e, .. } = num.as_ref() {
                                        if let (Expr::Var(b, _), Expr::Var(a2, _)) = (b_e.as_ref(), a2_e.as_ref()) {
                                            if a == a2 && env.graph.max_diff(a, b).map(|d| d <= -1).unwrap_or(false) {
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
                        }
                        _ => None,
                    };
                    // Detect self-update `x = x + off` / `x = x - off` to preserve relational diffs!
                    // IMPORTANT: read-only bounds lookup (do NOT re-call verify_expr, which already ran above!)
                    let self_shift = match value {
                        Expr::Var(v, _) if v == name => Some((0, 0, None)),
                        Expr::BinOp { op: BinOp::Add, lhs, rhs, .. }
                            if matches!(lhs.as_ref(), Expr::Var(v, _) if v == name) =>
                        {
                            match rhs.as_ref() {
                                Expr::Int(c, _) => Some((*c as i128, *c as i128, None)),
                                Expr::Var(s, _) => {
                                    let (rlo, rhi) = env.graph.interval(s);
                                    Some((rlo, rhi, Some(s.clone())))
                                }
                                _ => None,
                            }
                        }
                        Expr::BinOp { op: BinOp::Sub, lhs, rhs, .. }
                            if matches!(lhs.as_ref(), Expr::Var(v, _) if v == name) =>
                        {
                            match rhs.as_ref() {
                                Expr::Int(c, _) => Some((-(*c as i128), -(*c as i128), None)),
                                Expr::Var(s, _) => {
                                    let (rlo, rhi) = env.graph.interval(s);
                                    Some((-rhi, -rlo, None))
                                }
                                _ => None,
                            }
                        }
                        _ => None,
                    };
                    if let Some((slo, shi, sv)) = self_shift {
                        env.graph.shift_var_relational(name, slo, shi, sv.as_deref(), lo, hi);
                    } else {
                        env.graph.forget_and_set_interval(name, lo, hi);
                        if let Some(LinAtom::VarPlus(rhs_v, off)) = extract_lin_atom(value) {
                            if rhs_v != *name {
                                env.graph.add_diff(name, &rhs_v, off);
                                env.graph.add_diff(&rhs_v, name, -off);
                            }
                        }
                    }
                    if let Some((a, b)) = midpoint_pair {
                        env.graph.add_diff(&a, name, 0);
                        env.graph.add_diff(name, &b, -1);
                    }
                    if let Some((num_lo, den_lo, num_cap, quot_cap)) = div_bound {
                        env.graph.add_lower(name, 0);
                        env.graph.add_diff(name, &quot_cap, -1);
                        self.rules.push(format!(
                            "RULE DIV_BOUND {name} NUM_LO {num_lo} DEN_LO {den_lo} NUM_CAP {num_cap} QUOT_CAP {quot_cap}"
                        ));
                    }
                    env.graph.close();
                    env.invalidate_expr_def(name);
                    if !expr_mentions_var(value, name) {
                        env.expr_defs.insert(name.clone(), value.clone());
                    }
                } else if resolved_ty.is_float() {
                    env.invalidate_float_rel(name);
                    env.f64_signs.insert(name.clone(), val_f64);
                    if let Some(u) = expr_float_upper(env, value) {
                        env.float_upper.insert(name.clone(), u);
                    } else {
                        env.float_upper.remove(name);
                    }
                    // `m = max(a, b)` implies `a <= m` and `b <= m` (for `exp(a - m)` / `exp(b - m)` finiteness!).
                    if let Expr::Call { name: cname, args, .. } = value {
                        if cname == "max" && args.len() == 2 {
                            for arg in args {
                                if let Expr::Var(av, _) = arg {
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
            Stmt::AugAssign { name, op, value, span } => {
                let var_ty = env.types.get(name).copied().ok_or_else(|| {
                    self.fail("UNBOUND_VAR", *span, format!("variable `{name}` not defined"), None)
                })?;
                let (_, rhs_int, rhs_f64) = self.verify_expr(env, value, *span)?;
                if var_ty.is_float() {
                    env.invalidate_float_rel(name);
                    env.float_upper.remove(name);
                    if !(env.finite_vars.contains(name) && is_expr_finite(env, value)) {
                        env.finite_vars.remove(name);
                    }
                    let cur = env.f64_signs.get(name).copied().unwrap_or(F64Sign::Any);
                    let next = match op {
                        BinOp::Add => match (cur, rhs_f64) {
                            (F64Sign::StrictPos, F64Sign::NonNeg | F64Sign::StrictPos)
                            | (F64Sign::NonNeg, F64Sign::StrictPos) => F64Sign::StrictPos,
                            (F64Sign::NonNeg, F64Sign::NonNeg) => F64Sign::NonNeg,
                            _ => F64Sign::Any,
                        },
                        _ => F64Sign::Any,
                    };
                    env.f64_signs.insert(name.clone(), next);
                    return Ok(());
                }
                if var_ty.is_int() {
                    env.invalidate_expr_def(name);
                    let (cur_lo, cur_hi) = env.graph.interval(name);
                    let (r_lo, r_hi) = rhs_int.unwrap_or((i64::MIN as i128, i64::MAX as i128));
                    match op {
                        BinOp::Add | BinOp::Sub => {
                            let (step_lo, step_hi) = if *op == BinOp::Add {
                                (r_lo, r_hi)
                            } else {
                                (-r_hi, -r_lo)
                            };
                            if let Some(iters) = loop_max_iters {
                                // Bounded loop accumulator overflow proof!
                                let min_d = if step_lo < 0 { step_lo.saturating_mul(iters) } else { 0 };
                                let max_d = if step_hi > 0 { step_hi.saturating_mul(iters) } else { 0 };
                                let fin_lo = cur_lo.saturating_add(min_d);
                                let fin_hi = cur_hi.saturating_add(max_d);
                                if fin_lo < i64::MIN as i128 || fin_hi > i64::MAX as i128 {
                                    return Err(self.fail(
                                        "INT_OVERFLOW",
                                        *span,
                                        format!(
                                            "loop accumulator `{name}` may overflow i64 over up to {iters} iterations (range [{fin_lo}, {fin_hi}])"
                                        ),
                                        Some(format!("init=[{cur_lo},{cur_hi}], step=[{step_lo},{step_hi}], iters={iters}")),
                                    ));
                                }
                                self.rules.push(format!(
                                    "RULE OVERFLOW_LOOP INIT {cur_lo} {cur_hi} STEP {step_lo} {step_hi} MAX_ITERS {iters} TARGET {} {}",
                                    i64::MIN,
                                    i64::MAX
                                ));
                                env.graph.forget_and_set_interval(name, fin_lo, fin_hi);
                                env.graph.close();
                            } else {
                                let op_name = if *op == BinOp::Add { "add" } else { "sub" };
                                let (nlo, nhi) = self.check_int_binop(op_name, cur_lo, cur_hi, r_lo, r_hi, *span)?;
                                let step_var = if *op == BinOp::Add {
                                    match value {
                                        Expr::Var(sv, _) => Some(sv.as_str()),
                                        _ => None,
                                    }
                                } else {
                                    None
                                };
                                env.graph.shift_var_relational(name, step_lo, step_hi, step_var, nlo, nhi);
                                env.graph.close();
                            }
                        }
                        BinOp::Mul => {
                            let (nlo, nhi) = self.check_int_binop("mul", cur_lo, cur_hi, r_lo, r_hi, *span)?;
                            env.graph.forget_and_set_interval(name, nlo, nhi);
                            env.graph.close();
                        }
                        BinOp::BitOr | BinOp::BitXor => {
                            // Bitwise OR/XOR on non-negative ints stays non-negative and within i64
                            let nlo = if cur_lo >= 0 && r_lo >= 0 { 0 } else { i64::MIN as i128 };
                            let nhi = i64::MAX as i128;
                            env.graph.forget_and_set_interval(name, nlo, nhi);
                            env.graph.close();
                        }
                        _ => {}
                    }
                }
                Ok(())
            }
            Stmt::IndexAssign { buf, index, value, span } => {
                let buf_ty = env.types.get(buf).copied().ok_or_else(|| {
                    self.fail("UNBOUND_BUF", *span, format!("unknown buffer `{buf}`"), None)
                })?;
                if !buf_ty.is_mut_slice() {
                    return Err(self
                        .fail(
                            "IMMUTABLE_WRITE",
                            *span,
                            format!("cannot mutate read-only `Slice` `{buf}` (declare as `MutSlice[...]`)"),
                            None,
                        )
                        .with_details(
                            None,
                            Some(format!("change parameter `{buf}: Slice[...]` to `{buf}: MutSlice[...]`")),
                        ));
                }
                self.verify_bounds(env, buf, index, *span)?;
                let _ = self.verify_expr(env, value, *span)?;
                self.check_ensured_buf_finite(env, buf, value, *span)?;
                Ok(())
            }
            Stmt::Index2DAssign { buf, row, col, value, span } => {
                let buf_ty = env.types.get(buf).copied().ok_or_else(|| {
                    self.fail("UNBOUND_BUF", *span, format!("unknown 2D buffer `{buf}`"), None)
                })?;
                if !buf_ty.is_slice_2d() {
                    return Err(self.fail(
                        "NOT_2D_SLICE",
                        *span,
                        format!("2D indexing `{buf}[r, c]` requires `Slice2D` or `MutSlice2D`"),
                        None,
                    ));
                }
                if !buf_ty.is_mut_slice() {
                    return Err(self
                        .fail(
                            "IMMUTABLE_WRITE",
                            *span,
                            format!("cannot mutate read-only `Slice2D` `{buf}` (declare as `MutSlice2D[...]`)"),
                            None,
                        )
                        .with_details(
                            None,
                            Some(format!("change parameter `{buf}: Slice2D[...]` to `{buf}: MutSlice2D[...]`")),
                        ));
                }
                self.verify_bounds_2d_native(env, buf, row, col, *span)?;
                let _ = self.verify_expr(env, value, *span)?;
                self.check_ensured_buf_finite(env, buf, value, *span)?;
                Ok(())
            }
            Stmt::Index3DAssign { buf, i0, i1, i2, value, span } => {
                let buf_ty = env.types.get(buf).copied().ok_or_else(|| {
                    self.fail("UNBOUND_BUF", *span, format!("unknown 3D buffer `{buf}`"), None)
                })?;
                if !buf_ty.is_slice_3d() {
                    return Err(self.fail(
                        "NOT_3D_SLICE",
                        *span,
                        format!("3D indexing `{buf}[i0, i1, i2]` requires `Slice3D` or `MutSlice3D`"),
                        None,
                    ));
                }
                if !buf_ty.is_mut_slice() {
                    return Err(self
                        .fail(
                            "IMMUTABLE_WRITE",
                            *span,
                            format!("cannot mutate read-only `Slice3D` `{buf}` (declare as `MutSlice3D[...]`)"),
                            None,
                        )
                        .with_details(
                            None,
                            Some(format!("change parameter `{buf}: Slice3D[...]` to `{buf}: MutSlice3D[...]`")),
                        ));
                }
                self.verify_bounds_3d_native(env, buf, i0, i1, i2, *span)?;
                let _ = self.verify_expr(env, value, *span)?;
                self.check_ensured_buf_finite(env, buf, value, *span)?;
                Ok(())
            }
            Stmt::ForRange { var, start, end, step, parallel, body, span } => {
                let (_, st_int, _) = self.verify_expr(env, start, *span)?;
                let (_, end_int, _) = self.verify_expr(env, end, *span)?;
                let (st_lo, _) = st_int.unwrap_or((0, 0));
                let (_, end_hi) = end_int.unwrap_or((DEFAULT_MAX_LEN, DEFAULT_MAX_LEN));
                let step_i = step.unwrap_or(1).max(1) as i128;
                let max_iters = ((end_hi - st_lo).max(0) + step_i - 1) / step_i;

                // Build loop body Flux environment with automatic Tier-0 liquid bounds:
                // `start <= var < end` (including `min(ii + B, m)` tiled upper bounds!)
                let mut body_env = env.clone();
                body_env.invalidate_expr_def(var);
                body_env.types.insert(var.clone(), Ty::I64);
                self.all_var_types.insert(var.clone(), Ty::I64);
                body_env.graph.forget_and_set_interval(var, st_lo, (end_hi - 1).max(st_lo));

                // Add relational bounds: `var >= start` and `var <= e - 1` for every upper bound in `end`
                for ub in extract_upper_lin_atoms(end) {
                    match ub {
                        LinAtom::VarPlus(ev, e_off) => {
                            body_env.graph.add_diff(var, &ev, e_off - 1);
                        }
                        LinAtom::VarPlusVar(a, b, off) => {
                            for (sa, sb, slim) in &env.graph.sum_le {
                                let d_direct = match (env.graph.max_diff(&a, sa), env.graph.max_diff(&b, sb)) {
                                    (Some(d1), Some(d2)) => Some(d1 + d2),
                                    _ => None,
                                };
                                let d_swap = match (env.graph.max_diff(&a, sb), env.graph.max_diff(&b, sa)) {
                                    (Some(d1), Some(d2)) => Some(d1 + d2),
                                    _ => None,
                                };
                                let best_d = match (d_direct, d_swap) {
                                    (Some(x), Some(y)) => Some(x.min(y)),
                                    (Some(x), None) | (None, Some(x)) => Some(x),
                                    (None, None) => None,
                                };
                                if let Some(d_sum) = best_d {
                                    body_env.graph.add_diff(var, slim, d_sum + off - 1);
                                }
                            }
                        }
                        LinAtom::Const(_) => {}
                    }
                }
                if let Some(LinAtom::VarPlus(sv, s_off)) = extract_lin_atom(start) {
                    body_env.graph.add_diff(&sv, var, -s_off);
                }
                if !body_env.graph.close() {
                    // Loop never executes (empty range); safe trivially!
                    return Ok(());
                }

                // Check body with `loop_max_iters` for sound accumulator bounds!
                let effective_iters = match loop_max_iters {
                    Some(outer) => outer.saturating_mul(max_iters.max(1)),
                    None => max_iters,
                };
                self.verify_block(&mut body_env, body, Some(effective_iters))?;

                // If this is a multi-core CPU `prange(...)` loop, formally prove zero WAW/WAR/RAW
                // data races, zero outer-scope scalar races, and thread-disjoint partition ownership!
                if *parallel {
                    let written_par_bufs = check_par_loop_race_free(
                        &self.func.name,
                        var,
                        body,
                        env,
                        *span,
                    )?;
                    for (b, axis) in written_par_bufs {
                        self.rules.push(format!("RULE PAR_RACE_FREE {b} AXIS {axis} VAR {var}"));
                    }
                }

                // If `gpu_grid(...)` is active on this function and this loop runs over the parallel grid,
                // formally prove zero GPU cross-thread WAW / WAR / RAW data races!
                if env.gpu_grid_var.is_some() && loop_max_iters.is_none() {
                    let mut written_gpu_bufs: Vec<String> = Vec::new();
                    check_gpu_loop_race_free(
                        &self.func.name,
                        var,
                        body,
                        env,
                        &mut written_gpu_bufs,
                    )?;
                    for b in written_gpu_bufs {
                        self.rules.push(format!("RULE GPU_RACE_FREE {b} INJECTIVE_MAP 1"));
                    }
                }

                // If `fp_reassoc_tol(tol)` is active and this loop is a pure single-accumulator
                // non-negative f64 sum reduction, formally prove Higham's 4-lane tree-reduction
                // error bound and certify it for NEON/AVX 4-lane SIMD codegen!
                if let Some(tol) = env.fp_reassoc_tol {
                    if let Some((acc_name, delta_expr)) = detect_pure_f64_sum_loop(body, env) {
                        let saved_rules_len = self.rules.len();
                        let saved_smt_len = self.smt2_buf.len();
                        let (_, _, delta_sign) = self.verify_expr(&body_env, delta_expr, *span)?;
                        // `delta_expr` was already verified inside `verify_block`; avoid phantom duplicate rules!
                        self.rules.truncate(saved_rules_len);
                        self.smt2_buf.truncate(saved_smt_len);
                        if matches!(delta_sign, F64Sign::NonNeg | F64Sign::StrictPos) {
                            let max_n = max_iters.max(0) as u64;
                            let k = max_n.div_ceil(4).saturating_add(2);
                            let u = f64::from_bits(0x3CA0_0000_0000_0000); // exact 2^-53
                            let ku = (k as f64) * u;
                            let gamma = if ku < 0.5 { ku / (1.0 - ku) } else { f64::INFINITY };
                            if gamma > tol {
                                return Err(self.fail(
                                    "FLOAT_REASSOC_TOL",
                                    *span,
                                    format!(
                                        "cannot prove 4-lane SIMD reduction on `{acc_name}` within tol={tol:.3e}: Higham bound gamma_{k}={gamma:.3e} for max_n={max_n}"
                                    ),
                                    Some(format!(
                                        "max_n={max_n}, gamma={gamma:.3e} > tol={tol:.3e}; tighten len upper bound or increase fp_reassoc_tol"
                                    )),
                                ));
                            }
                            self.rules.push(format!(
                                "RULE FLOAT_REASSOC_HIGHAM MAX_N {max_n} LANES 4 TOL {tol:.17e}"
                            ));
                            self.simd_reducible_lines.push(span.line);
                        }
                    }
                }

                // Propagate widened loop-carried variables back into `env` (ONLY variables mutated in body!)
                let mut loop_mutated = Vec::new();
                collect_assigned_vars(body, &mut loop_mutated);
                for name in loop_mutated {
                    if name == *var {
                        continue;
                    }
                    env.invalidate_expr_def(&name);
                    let Some(ty) = env.types.get(&name).copied() else {
                        continue;
                    };
                    if ty.is_int() {
                        let (pre_lo, pre_hi) = env.graph.interval(&name);
                        let (post_lo, post_hi) = body_env.graph.interval(&name);
                        if pre_lo != post_lo || pre_hi != post_hi {
                            env.graph.forget_and_set_interval(
                                &name,
                                pre_lo.min(post_lo),
                                pre_hi.max(post_hi),
                            );
                        }
                    } else if ty.is_float() {
                        let s_pre = env.f64_signs.get(&name).copied().unwrap_or(F64Sign::Any);
                        let s_post = body_env.f64_signs.get(&name).copied().unwrap_or(F64Sign::Any);
                        // If loop is guaranteed to run >= 1 iteration (e.g., `len(x) >= 1`),
                        // a variable initialized to 0.0 and incremented by StrictPos becomes StrictPos!
                        let guaranteed_nonempty = match (extract_lin_atom(start), extract_lin_atom(end)) {
                            (Some(LinAtom::Const(s)), Some(LinAtom::VarPlus(ev, e_off))) => {
                                let (ev_lo, _) = env.graph.interval(&ev);
                                ev_lo + e_off > s
                            }
                            (Some(LinAtom::Const(s)), Some(LinAtom::Const(e))) => e > s,
                            _ => false,
                        };
                        if guaranteed_nonempty && s_post == F64Sign::StrictPos {
                            env.f64_signs.insert(name, F64Sign::StrictPos);
                        } else {
                            env.f64_signs.insert(name, s_pre.join(s_post));
                        }
                    }
                }
                env.graph.close();
                Ok(())
            }
            Stmt::While { cond, invariants, decreases, body, span } => {
                // 1. Base case: prove every declared `invariant(...)` holds BEFORE entering the loop!
                for inv in invariants {
                    let _ = self.verify_expr(env, inv, *span)?;
                    if !prove_int_cond(env, inv) {
                        return Err(self.fail(
                            "INVARIANT_ENTRY",
                            *span,
                            format!(
                                "while-loop invariant `{}` not proved at loop entry",
                                inv.format_canonical()
                            ),
                            None,
                        ));
                    }
                }

                // 2. Inductive hypothesis: widen mutated variables, then assume invariants + cond
                let mut mutated = Vec::new();
                collect_assigned_vars(body, &mut mutated);

                let mut body_env = env.clone();
                let has_loop_specs = !invariants.is_empty() || decreases.is_some();
                for v in &mutated {
                    body_env.invalidate_expr_def(v);
                    if body_env.types.get(v).map(|t| t.is_int()).unwrap_or(false) {
                        if has_loop_specs {
                            // 100% sound inductive widening: only proved `invariant(...)` clauses constrain mutated vars!
                            body_env.graph.forget_and_set_interval(v, i64::MIN as i128, i64::MAX as i128);
                        } else {
                            let (lo, _) = body_env.graph.interval(v);
                            let safe_lo = if lo >= 0 { 0 } else { i64::MIN as i128 };
                            let safe_hi = if lo >= 0 { DEFAULT_MAX_LEN } else { i64::MAX as i128 };
                            body_env.graph.forget_and_set_interval(v, safe_lo, safe_hi);
                        }
                    }
                }
                for inv in invariants {
                    self.assume_expr(&mut body_env, inv, false, *span)?;
                }
                body_env.graph.close();
                // Verify the loop condition expression itself (catches overflow/bounds/div in `while cond`)!
                let _ = self.verify_expr(&body_env, cond, *span)?;
                self.assume_expr(&mut body_env, cond, false, *span)?;

                if body_env.graph.close() {
                    // 3. Well-founded termination setup: prove measure >= 0 & snapshot ghost `_pyr_old_*`
                    let mut entry_meas_lo = 0i128;
                    if let Some(meas) = decreases {
                        let _ = self.verify_expr(&body_env, meas, *span)?;
                        let Some(mlo) = eval_measure_lo(&body_env, meas) else {
                            return Err(self.fail(
                                "TERMINATION_NONNEG",
                                *span,
                                format!(
                                    "cannot lower-bound termination measure `{}`",
                                    meas.format_canonical()
                                ),
                                None,
                            ));
                        };
                        if mlo < 0 {
                            return Err(self.fail(
                                "TERMINATION_NONNEG",
                                *span,
                                format!(
                                    "termination measure `{}` may be negative at loop iteration start (min={mlo})",
                                    meas.format_canonical()
                                ),
                                Some(format!("measure_min={mlo} < 0")),
                            ));
                        }
                        entry_meas_lo = mlo;
                        let mut mvars = Vec::new();
                        collect_expr_vars(meas, &mut mvars);
                        for mv in &mvars {
                            let ghost = format!("_pyr_old_{mv}");
                            let (glo, ghi) = body_env.graph.interval(mv);
                            body_env.graph.forget_and_set_interval(&ghost, glo, ghi);
                            body_env.graph.add_diff(&ghost, mv, 0);
                            body_env.graph.add_diff(mv, &ghost, 0);
                        }
                        body_env.graph.close();
                    }

                    // 4. Verify body (branch-aware when invariants/decreases are present!)
                    let mut leaf_envs = Vec::new();
                    if invariants.is_empty() && decreases.is_none() {
                        self.verify_block(&mut body_env, body, None)?;
                    } else {
                        self.verify_block_collecting_leaves(&mut body_env, body, &mut leaf_envs)?;
                    }

                    // 5. Prove invariant preservation & strict termination decrease on EVERY non-exiting path!
                    if !invariants.is_empty() || decreases.is_some() {
                        let mut worst_delta: i128 = -1;
                        for leaf in &leaf_envs {
                            for inv in invariants {
                                if !prove_int_cond(leaf, inv) {
                                    return Err(self.fail(
                                        "INVARIANT_PRESERVATION",
                                        *span,
                                        format!(
                                            "while-loop invariant `{}` is not preserved across loop body",
                                            inv.format_canonical()
                                        ),
                                        None,
                                    ));
                                }
                            }
                            if let Some(meas) = decreases {
                                let Some(dmax) = measure_delta_max(leaf, meas) else {
                                    return Err(self.fail(
                                        "TERMINATION_FAIL",
                                        *span,
                                        format!(
                                            "cannot prove termination measure `{}` strictly decreases on every iteration",
                                            meas.format_canonical()
                                        ),
                                        Some("measure change unbounded (possible infinite loop)".into()),
                                    ));
                                };
                                if dmax >= 0 {
                                    return Err(self
                                        .fail(
                                            "TERMINATION_FAIL",
                                            *span,
                                            format!(
                                                "termination measure `{}` may not decrease (max delta={dmax} >= 0)",
                                                meas.format_canonical()
                                            ),
                                            Some(format!("delta_max={dmax} >= 0 (possible infinite loop)")),
                                        )
                                        .with_details(
                                            Some(vec![("delta_max".into(), dmax.to_string())]),
                                            Some(format!(
                                                "ensure `{}` strictly decreases on every branch of the `while` loop",
                                                meas.format_canonical()
                                            )),
                                        ));
                                }
                                if dmax > worst_delta {
                                    worst_delta = dmax;
                                }
                            }
                        }
                        if let Some(meas) = decreases {
                            let m_canon = meas.format_canonical().replace(' ', "");
                            self.rules.push(format!(
                                "RULE WHILE_TERM {m_canon} ENTRY_LO {entry_meas_lo} DELTA_MAX {worst_delta}"
                            ));
                            let _ = writeln!(
                                &mut self.smt2_buf,
                                "; VC WHILE_TERM {m_canon} at line {}\n(push 1) (declare-const _m0 Int) (declare-const _m1 Int) (assert (and (>= _m0 {entry_meas_lo}) (<= (- _m1 _m0) {worst_delta}))) (assert (not (and (>= _m0 0) (< _m1 _m0)))) (check-sat) (pop 1)",
                                span.line
                            );
                        }
                    }
                }

                // 6. Post-loop: mutated vars widened conservatively, then assume invariants + !cond
                for v in &mutated {
                    env.invalidate_expr_def(v);
                    if env.types.get(v).map(|t| t.is_int()).unwrap_or(false) {
                        if has_loop_specs {
                            env.graph.forget_and_set_interval(v, i64::MIN as i128, i64::MAX as i128);
                        } else {
                            let (lo, _) = env.graph.interval(v);
                            let safe_lo = if lo >= 0 { 0 } else { i64::MIN as i128 };
                            let safe_hi = if lo >= 0 { DEFAULT_MAX_LEN } else { i64::MAX as i128 };
                            env.graph.forget_and_set_interval(v, safe_lo, safe_hi);
                        }
                    }
                }
                for inv in invariants {
                    self.assume_expr(env, inv, false, *span)?;
                }
                if !is_float_cmp(cond, env) {
                    if let Some(neg) = negate_cmp(cond) {
                        self.assume_expr(env, &neg, false, *span)?;
                    }
                }
                env.graph.close();
                Ok(())
            }
            Stmt::If { cond, then_body, else_body, span } => {
                let _ = self.verify_expr(env, cond, *span)?;
                let mut then_env = env.clone();
                self.assume_expr(&mut then_env, cond, false, *span)?;
                let then_feasible = then_env.graph.close();
                if then_feasible {
                    self.verify_block(&mut then_env, then_body, loop_max_iters)?;
                }

                let mut else_env = env.clone();
                // IEEE-754 trichotomy: negating a float comparison is sound iff both operands are proved finite (no NaN)!
                if !is_float_cmp(cond, env) || is_expr_finite(env, cond) {
                    if let Some(neg) = negate_cmp(cond) {
                        self.assume_expr(&mut else_env, &neg, false, *span)?;
                    }
                }
                let else_feasible = else_env.graph.close();
                if else_feasible && !else_body.is_empty() {
                    self.verify_block(&mut else_env, else_body, loop_max_iters)?;
                }

                // If then-branch always exits (return/break), post-if environment IS else_env!
                let then_exits = block_always_exits(then_body);
                let else_exits = !else_body.is_empty() && block_always_exits(else_body);
                if then_exits && !else_exits && else_feasible {
                    *env = else_env;
                } else if else_exits && !then_exits && then_feasible {
                    *env = then_env;
                } else if then_feasible && !else_feasible && !then_exits {
                    *env = then_env;
                } else if else_feasible && !then_feasible && !else_exits {
                    *env = else_env;
                } else if then_feasible && else_feasible {
                    let mut mutated = Vec::new();
                    collect_assigned_vars(then_body, &mut mutated);
                    collect_assigned_vars(else_body, &mut mutated);
                    env.join_from(&then_env, &else_env, &mutated);
                }
                Ok(())
            }
            Stmt::Return(expr_opt, span) => {
                if !self.func.ret_tuple.is_empty() {
                    return Err(self.fail(
                        "RETURN_TUPLE_ARITY",
                        *span,
                        format!(
                            "function `{}` declares Tuple return of arity {}, cannot return single value",
                            self.func.name,
                            self.func.ret_tuple.len()
                        ),
                        None,
                    ));
                }
                if let Some(expr) = expr_opt {
                    let (rty, rint, rf64) = self.verify_expr(env, expr, *span)?;
                    let rfin = is_expr_finite(env, expr);
                    self.check_ensures(env, None, Some(expr), rty, rint, rf64, rfin, env.finite_vars.len(), *span)?;
                }
                Ok(())
            }
            Stmt::ReturnTuple(exprs, span) => {
                if exprs.len() != self.func.ret_tuple.len() {
                    return Err(self.fail(
                        "RETURN_TUPLE_ARITY",
                        *span,
                        format!(
                            "function `{}` expects Tuple of arity {}, got {}",
                            self.func.name,
                            self.func.ret_tuple.len(),
                            exprs.len()
                        ),
                        None,
                    ));
                }
                for (idx, expr) in exprs.iter().enumerate() {
                    let (rty, rint, rf64) = self.verify_expr(env, expr, *span)?;
                    let rfin = is_expr_finite(env, expr);
                    let target = format!("__pyr_ret_{idx}");
                    self.check_ensures(
                        env,
                        Some(&target),
                        Some(expr),
                        rty,
                        rint,
                        rf64,
                        rfin,
                        env.finite_vars.len(),
                        *span,
                    )?;
                }
                Ok(())
            }
        }
    }

    fn verify_expr(
        &mut self,
        env: &FluxEnv,
        expr: &Expr,
        parent_span: Span,
    ) -> Result<(Ty, Option<(i128, i128)>, F64Sign), VerifyError> {
        match expr {
            Expr::Int(v, _) => {
                let iv = *v as i128;
                Ok((Ty::I64, Some((iv, iv)), F64Sign::Any))
            }
            Expr::Float(v, _) => {
                let s = if *v > 0.0 {
                    F64Sign::StrictPos
                } else if *v == 0.0 {
                    F64Sign::NonNeg
                } else if *v < 0.0 {
                    F64Sign::StrictNeg
                } else {
                    F64Sign::Any
                };
                Ok((Ty::F64, None, s))
            }
            Expr::Bool(_, _) => Ok((Ty::Bool, None, F64Sign::Any)),
            Expr::Var(name, sp) => {
                let ty = env.types.get(name).copied().ok_or_else(|| {
                    self.fail("UNBOUND_VAR", *sp, format!("undefined variable `{name}`"), None)
                })?;
                if ty.is_int() {
                    Ok((ty, Some(env.graph.interval(name)), F64Sign::Any))
                } else if ty.is_float() {
                    Ok((ty, None, env.f64_signs.get(name).copied().unwrap_or(F64Sign::Any)))
                } else {
                    Ok((ty, None, F64Sign::Any))
                }
            }
            Expr::Len(buf, sp) => {
                if !env.types.get(buf).map(|t| t.is_slice()).unwrap_or(false) {
                    return Err(self.fail(
                        "BAD_LEN",
                        *sp,
                        format!("`len({buf})` requires a 1D Slice or MutSlice"),
                        None,
                    ));
                }
                let node = format!("len_{buf}");
                Ok((Ty::I64, Some(env.graph.interval(&node)), F64Sign::Any))
            }
            Expr::Rows(buf, sp) => {
                if !env.types.get(buf).map(|t| t.is_slice_2d()).unwrap_or(false) {
                    return Err(self.fail(
                        "BAD_ROWS",
                        *sp,
                        format!("`rows({buf})` requires a Slice2D or MutSlice2D"),
                        None,
                    ));
                }
                let node = format!("rows_{buf}");
                Ok((Ty::I64, Some(env.graph.interval(&node)), F64Sign::Any))
            }
            Expr::Cols(buf, sp) => {
                if !env.types.get(buf).map(|t| t.is_slice_2d()).unwrap_or(false) {
                    return Err(self.fail(
                        "BAD_COLS",
                        *sp,
                        format!("`cols({buf})` requires a Slice2D or MutSlice2D"),
                        None,
                    ));
                }
                let node = format!("cols_{buf}");
                Ok((Ty::I64, Some(env.graph.interval(&node)), F64Sign::Any))
            }
            Expr::Dim0(buf, sp) | Expr::Dim1(buf, sp) | Expr::Dim2(buf, sp) => {
                if !env.types.get(buf).map(|t| t.is_slice_3d()).unwrap_or(false) {
                    return Err(self.fail(
                        "BAD_DIM3D",
                        *sp,
                        format!("`dim0/dim1/dim2({buf})` requires a Slice3D or MutSlice3D"),
                        None,
                    ));
                }
                let prefix = match expr {
                    Expr::Dim0(_, _) => "dim0",
                    Expr::Dim1(_, _) => "dim1",
                    _ => "dim2",
                };
                let node = format!("{prefix}_{buf}");
                Ok((Ty::I64, Some(env.graph.interval(&node)), F64Sign::Any))
            }
            Expr::Index3D { buf, i0, i1, i2, span } => {
                let buf_ty = env.types.get(buf).copied().ok_or_else(|| {
                    self.fail("UNBOUND_BUF", *span, format!("unknown 3D buffer `{buf}`"), None)
                })?;
                if !buf_ty.is_slice_3d() {
                    return Err(self.fail(
                        "NOT_3D_SLICE",
                        *span,
                        format!("3D indexing `{buf}[i0, i1, i2]` requires `Slice3D` or `MutSlice3D`"),
                        None,
                    ));
                }
                let ety = buf_ty.elem_ty().unwrap();
                self.verify_bounds_3d_native(env, buf, i0, i1, i2, *span)?;
                Ok(elem_read_result(env, buf, ety))
            }
            Expr::Index2D { buf, row, col, span } => {
                let buf_ty = env.types.get(buf).copied().ok_or_else(|| {
                    self.fail("UNBOUND_BUF", *span, format!("unknown 2D buffer `{buf}`"), None)
                })?;
                if !buf_ty.is_slice_2d() {
                    return Err(self.fail(
                        "NOT_2D_SLICE",
                        *span,
                        format!("2D indexing `{buf}[r, c]` requires `Slice2D` or `MutSlice2D`"),
                        None,
                    ));
                }
                let ety = buf_ty.elem_ty().unwrap();
                self.verify_bounds_2d_native(env, buf, row, col, *span)?;
                Ok(elem_read_result(env, buf, ety))
            }
            Expr::Index { buf, index, span } => {
                let buf_ty = env.types.get(buf).copied().ok_or_else(|| {
                    self.fail("UNBOUND_BUF", *span, format!("unknown buffer `{buf}`"), None)
                })?;
                let ety = buf_ty.elem_ty().ok_or_else(|| {
                    self.fail("NOT_INDEXABLE", *span, format!("`{buf}` is not a Slice"), None)
                })?;
                self.verify_bounds(env, buf, index, *span)?;
                Ok(elem_read_result(env, buf, ety))
            }
            Expr::UnaryOp { op, expr, span } => {
                let (ty, iv, fs) = self.verify_expr(env, expr, *span)?;
                match op {
                    UnaryOp::Neg => {
                        if ty.is_int() {
                            let (lo, hi) = iv.unwrap_or((i64::MIN as i128, i64::MAX as i128));
                            let (nlo, nhi) = self.check_int_binop("sub", 0, 0, lo, hi, *span)?;
                            Ok((Ty::I64, Some((nlo, nhi)), F64Sign::Any))
                        } else {
                            let nfs = match fs {
                                F64Sign::StrictPos => F64Sign::StrictNeg,
                                F64Sign::StrictNeg => F64Sign::StrictPos,
                                _ => F64Sign::Any,
                            };
                            Ok((if matches!(ty, Ty::F32 | Ty::F16 | Ty::BF16) { Ty::F32 } else { Ty::F64 }, None, nfs))
                        }
                    }
                    UnaryOp::Not => Ok((Ty::Bool, None, F64Sign::Any)),
                }
            }
            Expr::BinOp { op, lhs, rhs, span } => {
                let (lt, li, lfs) = self.verify_expr(env, lhs, *span)?;
                let (rt, ri, rfs) = self.verify_expr(env, rhs, *span)?;
                if matches!(
                    op,
                    BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne | BinOp::And | BinOp::Or
                ) {
                    return Ok((Ty::Bool, None, F64Sign::Any));
                }
                if lt.is_float() || rt.is_float() {
                    let res_ty = crate::pyvir::float_binop_ty(lt, rt, lhs, rhs);
                    let sign = match op {
                        BinOp::Add => match (lfs, rfs) {
                            (F64Sign::StrictPos, F64Sign::NonNeg | F64Sign::StrictPos)
                            | (F64Sign::NonNeg, F64Sign::StrictPos) => F64Sign::StrictPos,
                            (F64Sign::NonNeg, F64Sign::NonNeg) => F64Sign::NonNeg,
                            _ => F64Sign::Any,
                        },
                        BinOp::Mul => {
                            // `x * x` is always NonNeg!
                            if lhs.format_canonical() == rhs.format_canonical() {
                                F64Sign::NonNeg
                            } else {
                                match (lfs, rfs) {
                                    (F64Sign::StrictPos, F64Sign::StrictPos)
                                    | (F64Sign::StrictNeg, F64Sign::StrictNeg) => F64Sign::StrictPos,
                                    (F64Sign::NonNeg | F64Sign::StrictPos, F64Sign::NonNeg | F64Sign::StrictPos) => {
                                        F64Sign::NonNeg
                                    }
                                    _ => F64Sign::Any,
                                }
                            }
                        }
                        BinOp::Div => {
                            let effective_rfs = if rfs == F64Sign::Any && rt.is_int() && !matches!(res_ty, Ty::F16 | Ty::BF16) {
                                match ri {
                                    Some((lo, _)) if lo > 0 => F64Sign::StrictPos,
                                    Some((_, hi)) if hi < 0 => F64Sign::StrictNeg,
                                    _ => rfs,
                                }
                            } else {
                                rfs
                            };
                            match effective_rfs {
                                F64Sign::StrictPos => {
                                    self.rules.push("RULE DIV_NONZERO_F64 SIGN STRICT_POS".into());
                                    match lfs {
                                        F64Sign::StrictPos => F64Sign::StrictPos,
                                        F64Sign::NonNeg => F64Sign::NonNeg,
                                        _ => F64Sign::Any,
                                    }
                                }
                                F64Sign::StrictNeg => {
                                    self.rules.push("RULE DIV_NONZERO_F64 SIGN STRICT_NEG".into());
                                    F64Sign::Any
                                }
                                _ => {
                                    let rhs_s = rhs.format_canonical();
                                    return Err(self
                                        .fail(
                                            "DIV_BY_ZERO",
                                            *span,
                                            format!(
                                                "floating-point divisor `{rhs_s}` not proved strictly non-zero"
                                            ),
                                            Some(format!("{rhs_s} = 0.0")),
                                        )
                                        .with_details(
                                            Some(vec![(rhs_s.clone(), "0.0".into())]),
                                            Some(format!("add `requires({rhs_s} > 0.0)`")),
                                        ));
                                }
                            }
                        }
                        _ => F64Sign::Any,
                    };
                    return Ok((res_ty, None, sign));
                }

                // Integer arithmetic
                let is_u64_op = lt == Ty::U64 || rt == Ty::U64;
                let (alo, ahi) = li.unwrap_or(if lt == Ty::U64 {
                    (0, u64::MAX as i128)
                } else {
                    (i64::MIN as i128, i64::MAX as i128)
                });
                let (blo, bhi) = ri.unwrap_or(if rt == Ty::U64 {
                    (0, u64::MAX as i128)
                } else {
                    (i64::MIN as i128, i64::MAX as i128)
                });
                match op {
                    BinOp::Add => {
                        if is_u64_op {
                            let lo = alo.saturating_add(blo);
                            let hi = ahi.saturating_add(bhi);
                            if lo < 0 || hi > u64::MAX as i128 {
                                return Err(self.fail(
                                    "INT_OVERFLOW",
                                    *span,
                                    format!("u64 addition interval [{lo}, {hi}] may overflow u64"),
                                    Some(format!("sum = {hi}")),
                                ));
                            }
                            Ok((Ty::U64, Some((lo, hi)), F64Sign::Any))
                        } else {
                            let (lo, hi) = self.check_int_binop("add", alo, ahi, blo, bhi, *span)?;
                            Ok((Ty::I64, Some((lo, hi)), F64Sign::Any))
                        }
                    }
                    BinOp::Sub => {
                        if is_u64_op {
                            let lo = alo.saturating_sub(bhi);
                            let hi = ahi.saturating_sub(blo);
                            if lo < 0 || hi > u64::MAX as i128 {
                                return Err(self.fail(
                                    "INT_OVERFLOW",
                                    *span,
                                    format!("u64 subtraction interval [{lo}, {hi}] may underflow/overflow u64"),
                                    Some(format!("diff = {lo}")),
                                ));
                            }
                            Ok((Ty::U64, Some((lo, hi)), F64Sign::Any))
                        } else {
                            let (mut lo, mut hi) = self.check_int_binop("sub", alo, ahi, blo, bhi, *span)?;
                            if let (Some(LinAtom::VarPlus(a, oa)), Some(LinAtom::VarPlus(b, ob))) =
                                (extract_lin_atom(lhs), extract_lin_atom(rhs))
                            {
                                if let Some(d) = env.graph.max_diff(&b, &a) {
                                    lo = lo.max((-d).saturating_add(oa - ob));
                                }
                                if let Some(d) = env.graph.max_diff(&a, &b) {
                                    hi = hi.min(d.saturating_add(oa - ob));
                                }
                                if lo > hi {
                                    lo = hi;
                                }
                            }
                            Ok((Ty::I64, Some((lo, hi)), F64Sign::Any))
                        }
                    }
                    BinOp::Mul => {
                        if is_u64_op {
                            let lo = alo.saturating_mul(blo);
                            let hi = ahi.saturating_mul(bhi);
                            if alo < 0 || blo < 0 || hi > u64::MAX as i128 {
                                return Err(self.fail(
                                    "INT_OVERFLOW",
                                    *span,
                                    format!("u64 multiplication interval [{lo}, {hi}] may overflow u64"),
                                    Some(format!("prod = {hi}")),
                                ));
                            }
                            Ok((Ty::U64, Some((lo, hi)), F64Sign::Any))
                        } else {
                            let (mut lo, mut hi) = self.check_int_binop("mul", alo, ahi, blo, bhi, *span)?;
                            // Exact self-squaring rule: `x * x >= 0` whenever lhs and rhs are the same pure expr.
                            if lhs.format_canonical() == rhs.format_canonical() {
                                let a2 = alo.saturating_mul(alo);
                                let b2 = ahi.saturating_mul(ahi);
                                hi = a2.max(b2);
                                lo = if alo <= 0 && ahi >= 0 { 0 } else { a2.min(b2) };
                            }
                            Ok((Ty::I64, Some((lo, hi)), F64Sign::Any))
                        }
                    }
                    BinOp::FloorDiv | BinOp::Div | BinOp::Mod => {
                        if blo <= 0 && bhi >= 0 {
                            let rhs_s = rhs.format_canonical();
                            return Err(self
                                .fail(
                                    "DIV_BY_ZERO",
                                    *span,
                                    format!(
                                        "integer divisor `{rhs_s}` interval [{blo}, {bhi}] may be zero"
                                    ),
                                    Some(format!("{rhs_s} = 0")),
                                )
                                .with_details(
                                    Some(vec![(rhs_s.clone(), "0".into())]),
                                    Some(format!("add `requires({rhs_s} >= 1)`")),
                                ));
                        }
                        self.rules.push(format!("RULE DIV_NONZERO_INT LO {blo} HI {bhi}"));
                        let (lo, hi) = if *op == BinOp::Mod && blo > 0 {
                            (0, bhi - 1)
                        } else if alo >= 0 && blo > 0 {
                            (alo / bhi, ahi / blo)
                        } else if is_u64_op {
                            (0, u64::MAX as i128)
                        } else {
                            (i64::MIN as i128, i64::MAX as i128)
                        };
                        Ok((if is_u64_op { Ty::U64 } else { Ty::I64 }, Some((lo, hi)), F64Sign::Any))
                    }
                    BinOp::BitAnd => {
                        let (lo, hi) = if blo >= 0 && bhi >= 0 {
                            (0, bhi)
                        } else if alo >= 0 && ahi >= 0 {
                            (0, ahi)
                        } else if is_u64_op {
                            (0, u64::MAX as i128)
                        } else {
                            (i64::MIN as i128, i64::MAX as i128)
                        };
                        Ok((if is_u64_op { Ty::U64 } else { Ty::I64 }, Some((lo, hi)), F64Sign::Any))
                    }
                    BinOp::BitOr | BinOp::BitXor => {
                        if is_u64_op {
                            let m = ahi.max(bhi).max(0);
                            let pow2_mask = if m <= 0 {
                                0
                            } else {
                                let bits = 128 - m.leading_zeros();
                                if bits >= 64 { u64::MAX as i128 } else { (1i128 << bits) - 1 }
                            };
                            Ok((Ty::U64, Some((0, pow2_mask.min(u64::MAX as i128))), F64Sign::Any))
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
                            Ok((Ty::I64, Some((lo, hi)), F64Sign::Any))
                        }
                    }
                    BinOp::Shl | BinOp::Shr => {
                        if blo < 0 || bhi > 63 {
                            return Err(self.fail(
                                "SHIFT_OVERFLOW",
                                *span,
                                format!(
                                    "shift amount `{}` interval [{blo}, {bhi}] outside safe [0, 63]",
                                    rhs.format_canonical()
                                ),
                                Some(format!("shift = {bhi}")),
                            ));
                        }
                        if is_u64_op {
                            let (lo, hi) = if *op == BinOp::Shr && alo >= 0 {
                                (alo >> bhi.min(63), ahi >> blo.min(63))
                            } else if *op == BinOp::Shl && alo >= 0 && bhi <= 63 {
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
                            Ok((Ty::U64, Some((lo, hi)), F64Sign::Any))
                        } else {
                            let (lo, hi) = if *op == BinOp::Shr && alo >= 0 {
                                (alo >> bhi.min(62), ahi >> blo.min(62))
                            } else if *op == BinOp::Shl && alo >= 0 && bhi <= 62 {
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
                            Ok((Ty::I64, Some((lo, hi)), F64Sign::Any))
                        }
                    }
                    _ => Ok((Ty::I64, Some((i64::MIN as i128, i64::MAX as i128)), F64Sign::Any)),
                }
            }
            Expr::Call { name, args, span } => {
                match name.as_str() {
                    "exp" if args.len() == 1 => {
                        let (at, _, _) = self.verify_expr(env, &args[0], *span)?;
                        Ok((if matches!(at, Ty::F32 | Ty::F16 | Ty::BF16) { Ty::F32 } else { Ty::F64 }, None, F64Sign::StrictPos))
                    }
                    "sqrt" if args.len() == 1 => {
                        let (at, _, s) = self.verify_expr(env, &args[0], *span)?;
                        let out = match s {
                            F64Sign::StrictPos => F64Sign::StrictPos,
                            F64Sign::NonNeg => F64Sign::NonNeg,
                            _ => {
                                let arg_s = args[0].format_canonical();
                                return Err(self
                                    .fail(
                                        "SQRT_DOMAIN",
                                        *span,
                                        format!("argument `{arg_s}` to `sqrt(...)` not proved non-negative"),
                                        Some(format!("{arg_s} = -1.0")),
                                    )
                                    .with_details(
                                        Some(vec![(arg_s.clone(), "-1.0".into())]),
                                        Some(format!("add `requires({arg_s} > 0.0)` or `requires({arg_s} >= 0.0)`")),
                                    ));
                            }
                        };
                        Ok((if matches!(at, Ty::F32 | Ty::F16 | Ty::BF16) { Ty::F32 } else { Ty::F64 }, None, out))
                    }
                    "log" if args.len() == 1 => {
                        let (at, _, s) = self.verify_expr(env, &args[0], *span)?;
                        if s != F64Sign::StrictPos {
                            let arg_s = args[0].format_canonical();
                            return Err(self
                                .fail(
                                    "LOG_DOMAIN",
                                    *span,
                                    format!("argument `{arg_s}` to `log(...)` not proved strictly positive (> 0.0)"),
                                    Some(format!("{arg_s} = 0.0 (log(0) -> -inf)")),
                                )
                                .with_details(
                                    Some(vec![(arg_s.clone(), "0.0".into())]),
                                    Some(format!("add `requires({arg_s} > 0.0)`")),
                                ));
                        }
                        self.rules.push("RULE LOG_DOMAIN_F64 SIGN STRICT_POS".to_string());
                        Ok((if matches!(at, Ty::F32 | Ty::F16 | Ty::BF16) { Ty::F32 } else { Ty::F64 }, None, F64Sign::Any))
                    }
                    "tanh" if args.len() == 1 => {
                        let (at, _, s) = self.verify_expr(env, &args[0], *span)?;
                        Ok((if matches!(at, Ty::F32 | Ty::F16 | Ty::BF16) { Ty::F32 } else { Ty::F64 }, None, s))
                    }
                    "sin" | "cos" if args.len() == 1 => {
                        let (at, _, _) = self.verify_expr(env, &args[0], *span)?;
                        Ok((if matches!(at, Ty::F32 | Ty::F16 | Ty::BF16) { Ty::F32 } else { Ty::F64 }, None, F64Sign::Any))
                    }
                    "abs" if args.len() == 1 => {
                        let (t, iv, _) = self.verify_expr(env, &args[0], *span)?;
                        if t.is_float() {
                            Ok((if matches!(t, Ty::F16 | Ty::BF16) { Ty::F32 } else { t }, None, F64Sign::NonNeg))
                        } else {
                            let (lo, hi) = iv.unwrap_or((i64::MIN as i128, i64::MAX as i128));
                            let max_mag = lo.abs().max(hi.abs()).min(i64::MAX as i128);
                            Ok((Ty::I64, Some((0, max_mag)), F64Sign::Any))
                        }
                    }
                    "isfinite" | "isnan" | "isinf" if args.len() == 1 => {
                        let (t, _, _) = self.verify_expr(env, &args[0], *span)?;
                        if !t.is_float() {
                            return Err(self.fail(
                                "TYPE_ERROR",
                                *span,
                                format!("`{name}(...)` requires a floating-point argument, got `{t}`"),
                                None,
                            ));
                        }
                        Ok((Ty::Bool, None, F64Sign::Any))
                    }
                    "f32_to_u32" if args.len() == 1 => {
                        let _ = self.verify_expr(env, &args[0], *span)?;
                        Ok((Ty::U32, Some((0, u32::MAX as i128)), F64Sign::Any))
                    }
                    "u32_to_f32" if args.len() == 1 => {
                        let _ = self.verify_expr(env, &args[0], *span)?;
                        Ok((Ty::F32, None, F64Sign::Any))
                    }
                    "fp8_e4m3_to_f32" if args.len() == 1 => {
                        let _ = self.verify_expr(env, &args[0], *span)?;
                        Ok((Ty::F32, None, F64Sign::Any))
                    }
                    "f64" | "float" | "f32" | "f16" | "bf16" if args.len() == 1 => {
                        let (t, iv, fs) = self.verify_expr(env, &args[0], *span)?;
                        let dst = match name.as_str() {
                            "f32" => Ty::F32,
                            "f16" => Ty::F16,
                            "bf16" => Ty::BF16,
                            _ => Ty::F64,
                        };
                        let is_narrow = matches!(dst, Ty::F16 | Ty::BF16);
                        if t.is_float() {
                            // Narrowing to f16/bf16 can round a small StrictPos down to +0.0 -> NonNeg!
                            let out_s = if is_narrow {
                                match fs {
                                    F64Sign::StrictPos | F64Sign::NonNeg => F64Sign::NonNeg,
                                    _ => F64Sign::Any,
                                }
                            } else {
                                fs
                            };
                            return Ok((dst, None, out_s));
                        }
                        let s = match iv {
                            Some((lo, _)) if lo > 0 && !is_narrow => F64Sign::StrictPos,
                            Some((lo, _)) if lo >= 0 => F64Sign::NonNeg,
                            Some((_, hi)) if hi < 0 && !is_narrow => F64Sign::StrictNeg,
                            _ => F64Sign::Any,
                        };
                        Ok((dst, None, s))
                    }
                    "i64" | "int" if args.len() == 1 => {
                        let (_, iv, _) = self.verify_expr(env, &args[0], *span)?;
                        Ok((Ty::I64, iv, F64Sign::Any))
                    }
                    "i32" if args.len() == 1 => {
                        let (_, iv, _) = self.verify_expr(env, &args[0], *span)?;
                        let clamped = match iv {
                            Some((lo, hi))
                                if lo >= i32::MIN as i128 && hi <= i32::MAX as i128 =>
                            {
                                (lo, hi)
                            }
                            _ => (i32::MIN as i128, i32::MAX as i128),
                        };
                        Ok((Ty::I32, Some(clamped), F64Sign::Any))
                    }
                    "i16" if args.len() == 1 => {
                        let (_, iv, _) = self.verify_expr(env, &args[0], *span)?;
                        let clamped = match iv {
                            Some((lo, hi))
                                if lo >= i16::MIN as i128 && hi <= i16::MAX as i128 =>
                            {
                                (lo, hi)
                            }
                            _ => (i16::MIN as i128, i16::MAX as i128),
                        };
                        Ok((Ty::I16, Some(clamped), F64Sign::Any))
                    }
                    "u16" if args.len() == 1 => {
                        let (_, iv, _) = self.verify_expr(env, &args[0], *span)?;
                        let clamped = match iv {
                            Some((lo, hi)) if lo >= 0 && hi <= u16::MAX as i128 => (lo, hi),
                            _ => (0, u16::MAX as i128),
                        };
                        Ok((Ty::U16, Some(clamped), F64Sign::Any))
                    }
                    "u32" if args.len() == 1 => {
                        let _ = self.verify_expr(env, &args[0], *span)?;
                        Ok((Ty::I64, Some((0, 0xFFFF_FFFF)), F64Sign::Any))
                    }
                    "u64" if args.len() == 1 => {
                        let (_, iv, _) = self.verify_expr(env, &args[0], *span)?;
                        let clamped = match iv {
                            Some((lo, hi)) if lo >= 0 && hi <= u64::MAX as i128 => (lo, hi),
                            _ => (0, u64::MAX as i128),
                        };
                        Ok((Ty::U64, Some(clamped), F64Sign::Any))
                    }
                    "ushr" if args.len() == 2 => {
                        let (_, _, _) = self.verify_expr(env, &args[0], *span)?;
                        let (_, siv, _) = self.verify_expr(env, &args[1], *span)?;
                        let (slo, shi) = siv.unwrap_or((i64::MIN as i128, i64::MAX as i128));
                        if slo < 0 || shi > 63 {
                            return Err(self.fail(
                                "SHIFT_OVERFLOW",
                                *span,
                                format!("unsigned shift amount `{}` interval [{slo}, {shi}] outside [0, 63]", args[1].format_canonical()),
                                Some(format!("shift = {shi}")),
                            ));
                        }
                        let hi = if slo >= 1 {
                            ((1u128 << (64 - slo.min(63) as u32)) - 1) as i128
                        } else {
                            i64::MAX as i128
                        };
                        Ok((Ty::I64, Some((0, hi.min(i64::MAX as i128))), F64Sign::Any))
                    }
                    "popcount" | "ctz" if args.len() == 1 => {
                        let _ = self.verify_expr(env, &args[0], *span)?;
                        Ok((Ty::I64, Some((0, 64)), F64Sign::Any))
                    }
                    "bitrev" if args.len() == 2 => {
                        let _ = self.verify_expr(env, &args[0], *span)?;
                        let Some(nb) = const_int_expr(&args[1]) else {
                            return Err(self.fail("BAD_SPEC", *span, "bitrev(x, nbits) requires compile-time integer nbits in 1..=16", None));
                        };
                        if !(1..=16).contains(&nb) {
                            return Err(self.fail("SHIFT_OVERFLOW", *span, format!("bitrev nbits={nb} outside 1..=16"), Some(format!("nbits = {nb}"))));
                        }
                        Ok((Ty::I64, Some((0, (1i128 << nb) - 1)), F64Sign::Any))
                    }
                    "i8" if args.len() == 1 => {
                        let (_, iv, _) = self.verify_expr(env, &args[0], *span)?;
                        let clamped = match iv {
                            Some((lo, hi)) if lo >= -128 && hi <= 127 => (lo, hi),
                            _ => (-128, 127),
                        };
                        Ok((Ty::I8, Some(clamped), F64Sign::Any))
                    }
                    "u8" if args.len() == 1 => {
                        let _ = self.verify_expr(env, &args[0], *span)?;
                        Ok((Ty::U8, Some((0, 255)), F64Sign::Any))
                    }
                    "min" | "max" if args.len() == 2 => {
                        let (lt, li, lfs) = self.verify_expr(env, &args[0], *span)?;
                        let (rt, ri, rfs) = self.verify_expr(env, &args[1], *span)?;
                        if lt.is_float() || rt.is_float() {
                            let ft = crate::pyvir::float_binop_ty(lt, rt, &args[0], &args[1]);
                            let fsign = if name == "max" {
                                // IEEE-754 `fmax`/`maxNum`: max(x, c) >= c even if x is NaN!
                                match (lfs, rfs) {
                                    (F64Sign::StrictPos, _) | (_, F64Sign::StrictPos) => F64Sign::StrictPos,
                                    (F64Sign::NonNeg, _) | (_, F64Sign::NonNeg) => F64Sign::NonNeg,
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
                        Ok((Ty::I64, Some(pair), F64Sign::Any))
                    }
                    other => Err(self.fail(
                        "UNKNOWN_CALL",
                        *span,
                        format!("unsupported builtin call `{other}`"),
                        None,
                    )),
                }
            }
        }
        .map_err(|mut e| {
            if e.span.line == 0 {
                e.span = parent_span;
            }
            e
        })
    }

    fn verify_bounds(
        &mut self,
        env: &FluxEnv,
        buf: &str,
        index: &Expr,
        span: Span,
    ) -> Result<(), VerifyError> {
        let (_, idx_iv, _) = self.verify_expr(env, index, span)?;
        let len_node = format!("len_{buf}");
        let (len_lo, _) = env.graph.interval(&len_node);

        // 1. Concrete interval proof: `0 <= idx_lo <= idx_hi < len_lo`
        if let Some((ilo, ihi)) = idx_iv {
            if ilo >= 0 && ilo <= ihi && ihi < len_lo {
                self.rules.push(format!(
                    "RULE BOUNDS_INT {buf} LO {ilo} HI {ihi} LEN_MIN {len_lo}"
                ));
                let _ = writeln!(
                    &mut self.smt2_buf,
                    "; VC BOUNDS_INT {buf} at line {}\n(push 1) (declare-const _idx Int) (assert (and (<= {} _idx) (<= _idx {}))) (assert (<= {} {len_node})) (assert (not (and (<= 0 _idx) (< _idx {len_node})))) (check-sat) (pop 1)",
                    span.line,
                    smt_int(ilo),
                    smt_int(ihi),
                    smt_int(len_lo),
                );
                return Ok(());
            }
        }

        // 2. Relational difference proof (`idx = var + off`): `lo(var) + off >= 0` AND `var - len_buf <= -(off + 1)`
        if let Some(atom) = extract_lin_atom(index) {
            match atom {
                LinAtom::VarPlus(v, off) => {
                    let (v_lo, _) = env.graph.interval(&v);
                    if let Some(d) = env.graph.max_diff(&v, &len_node) {
                        let slack = -(d + off);
                        if v_lo + off >= 0 && slack >= 1 {
                            self.rules.push(format!(
                                "RULE BOUNDS_REL {buf} IDX_LO {v_lo} OFF {off} UPPER_SLACK {slack}"
                            ));
                            let _ = writeln!(
                                &mut self.smt2_buf,
                                "; VC BOUNDS_REL {buf}[{v}+{off}] at line {}\n(push 1) (declare-const _v Int) (assert (<= {} _v)) (assert (<= (- _v {len_node}) {})) (assert (not (and (<= 0 (+ _v {})) (< (+ _v {}) {len_node})))) (check-sat) (pop 1)",
                                span.line,
                                smt_int(v_lo),
                                smt_int(d),
                                smt_int(off),
                                smt_int(off),
                            );
                            return Ok(());
                        }
                    }
                }
                // 3. 3-variable sum guard (`idx = a + b + off`): e.g. `out[out_pos + k]` where
                //    `out_pos + count <= len_out` and `k < count`!
                LinAtom::VarPlusVar(a, b, off) => {
                    let (a_lo, _) = env.graph.interval(&a);
                    let (b_lo, _) = env.graph.interval(&b);
                    let sum_lo = a_lo.saturating_add(b_lo);
                    if sum_lo + off >= 0 {
                        for (sa, sb, slim) in &env.graph.sum_le {
                            // Check if `slim <= len_buf`
                            let lim_slack = if slim == &len_node {
                                Some(0)
                            } else {
                                env.graph.max_diff(slim, &len_node)
                            };
                            if let Some(ls) = lim_slack {
                                // Match (a == sa && b < sb) or symmetric permutations
                                let pair_d = if a == *sa {
                                    env.graph.max_diff(&b, sb)
                                } else if b == *sa {
                                    env.graph.max_diff(&a, sb)
                                } else if a == *sb {
                                    env.graph.max_diff(&b, sa)
                                } else if b == *sb {
                                    env.graph.max_diff(&a, sa)
                                } else {
                                    None
                                };
                                if let Some(pd) = pair_d {
                                    // a + b + off <= slim + pd + off <= len_buf + ls + pd + off
                                    let slack = -(ls + pd + off);
                                    if slack >= 1 {
                                        self.rules.push(format!(
                                            "RULE BOUNDS_REL {buf} IDX_LO {sum_lo} OFF {off} UPPER_SLACK {slack}"
                                        ));
                                        return Ok(());
                                    }
                                }
                            }
                        }
                    }
                }
                LinAtom::Const(_) => {}
            }
        }

        // 4. 2D Row-Major Matrix Bounds Proof (`buf[row * cols + col]` or `idx = row * cols + col; buf[idx]`):
        //    Works under `requires(shape_2d(buf, rows, cols))` OR `requires(len(buf) >= rows * cols)`
        //    (including transitively via `len(out) == len(x) >= rows * cols`):
        //    `0 <= row < rows && 0 <= col < cols && cols >= 1 => 0 <= row * cols + col < rows * cols <= len(buf)`!
        if let Some((m_lhs, m_rhs, c_var)) = extract_2d_index_resolved(index, &env.expr_defs) {
            let mut shape_candidates: Vec<(String, String)> = Vec::new();
            if let Some((rv, cv)) = env.shapes_2d.get(buf) {
                shape_candidates.push((rv.clone(), cv.clone()));
            }
            for (lhs, rhs, fac) in &env.graph.mul_ge {
                if let MulFactor::Var(fv) = fac {
                    if lhs == &len_node
                        || env.graph.max_diff(lhs, &len_node).is_some_and(|d| d <= 0)
                    {
                        shape_candidates.push((rhs.clone(), fv.clone()));
                    }
                }
            }
            for (lhs, rhs, fac, is_eq) in &env.graph.mul_le {
                if *is_eq {
                    if let MulFactor::Var(fv) = fac {
                        if lhs == &len_node
                            || env.graph.max_diff(lhs, &len_node).is_some_and(|d| d <= 0)
                        {
                            shape_candidates.push((rhs.clone(), fv.clone()));
                            if fv != rhs {
                                shape_candidates.push((fv.clone(), rhs.clone()));
                            }
                        }
                    }
                }
            }
            let (c_lo, _) = env.graph.interval(&c_var);
            for (rows_v, cols_v) in &shape_candidates {
                let r_var = if m_rhs == *cols_v {
                    &m_lhs
                } else if m_lhs == *cols_v {
                    &m_rhs
                } else {
                    continue;
                };
                let (r_lo, _) = env.graph.interval(r_var);
                let (stride_lo, _) = env.graph.interval(cols_v);
                if let (Some(rd), Some(cd)) =
                    (env.graph.max_diff(r_var, rows_v), env.graph.max_diff(&c_var, cols_v))
                {
                    let r_slack = -rd;
                    let c_slack = -cd;
                    if r_lo >= 0 && r_slack >= 1 && c_lo >= 0 && c_slack >= 1 && stride_lo >= 1 {
                        self.rules.push(format!(
                            "RULE BOUNDS_2D {buf} ROW_LO {r_lo} ROW_SLACK {r_slack} COL_LO {c_lo} COL_SLACK {c_slack} STRIDE_MIN {stride_lo}"
                        ));
                        let _ = writeln!(
                            &mut self.smt2_buf,
                            "; VC BOUNDS_2D {buf} at line {}\n(push 1) (declare-const _r Int) (declare-const _c Int) (declare-const _rows Int) (declare-const _cols Int) (assert (and (>= _cols 1) (>= len_{buf} (* _rows _cols)) (<= 0 _r) (< _r _rows) (<= 0 _c) (< _c _cols))) (assert (not (and (<= 0 (+ (* _r _cols) _c)) (< (+ (* _r _cols) _c) len_{buf})))) (check-sat) (pop 1)",
                            span.line
                        );
                        return Ok(());
                    }
                }
            }
        }

        // 4b. Constant-stride 1D bounds proof (`buf[k * i + off]` / `buf[i * k]` under
        //     `len(buf) >= n * k` or `len(buf) == n * k`, with `0 <= i < n`, `0 <= off < k`, `k >= 1`).
        if let Some((r_var, stride_k, off_c)) =
            extract_const_stride_index_resolved(index, &env.expr_defs)
        {
            if stride_k >= 1 && off_c >= 0 && off_c < stride_k {
                let mut rows_candidates: Vec<String> = Vec::new();
                for (lhs, rhs, fac) in &env.graph.mul_ge {
                    if let MulFactor::Const(c) = fac {
                        if *c == stride_k
                            && (lhs == &len_node
                                || env.graph.max_diff(lhs, &len_node).is_some_and(|d| d <= 0))
                        {
                            rows_candidates.push(rhs.clone());
                        }
                    }
                }
                for (lhs, rhs, fac, is_eq) in &env.graph.mul_le {
                    if *is_eq {
                        if let MulFactor::Const(c) = fac {
                            if *c == stride_k
                                && (lhs == &len_node
                                    || env.graph.max_diff(lhs, &len_node).is_some_and(|d| d <= 0))
                            {
                                rows_candidates.push(rhs.clone());
                            }
                        }
                    }
                }
                let (r_lo, _) = env.graph.interval(&r_var);
                for rows_v in &rows_candidates {
                    if let Some(rd) = env.graph.max_diff(&r_var, rows_v) {
                        let r_slack = -rd;
                        let c_slack = stride_k - off_c;
                        if r_lo >= 0 && r_slack >= 1 && c_slack >= 1 {
                            self.rules.push(format!(
                                "RULE BOUNDS_2D {buf} ROW_LO {r_lo} ROW_SLACK {r_slack} COL_LO {off_c} COL_SLACK {c_slack} STRIDE_MIN {stride_k}"
                            ));
                            let _ = writeln!(
                                &mut self.smt2_buf,
                                "; VC BOUNDS_2D {buf} (const-stride) at line {}\n(push 1) (declare-const _r Int) (declare-const _rows Int) (assert (and (>= len_{buf} (* _rows {stride_k})) (<= 0 _r) (< _r _rows))) (assert (not (and (<= 0 (+ (* _r {stride_k}) {off_c})) (< (+ (* _r {stride_k}) {off_c}) len_{buf})))) (check-sat) (pop 1)",
                                span.line
                            );
                            return Ok(());
                        }
                    }
                }
            }
        }

        // 5. Tier-1 Z3 SMT Escalation: discharge nonlinear / modulo / strided bounds via QF_NIA
        //    and bind the exact VC SHA-256 into `.pyrcert` for independent `nytro-check` replay!
        //    If Z3 returns `sat`, extract concrete `(var, val)` counterexample model immediately!
        let mut z3_model: Option<Vec<(String, String)>> = None;
        if let Some((vc_full, vc_push_body, syms, idx_smt)) = build_bounds_smt_vc(env, buf, index) {
            match run_z3_check_and_model(&vc_full, &syms, Some(&idx_smt)) {
                Z3Outcome::Unsat => {
                    let vc_sha = sha256_hex(vc_full.as_bytes());
                    self.rules.push(format!("RULE BOUNDS_SMT {buf} VC_SHA256 {vc_sha}"));
                    let _ = writeln!(
                        &mut self.smt2_buf,
                        "; VC BOUNDS_SMT {buf} at line {} sha256={vc_sha}\n(push 1)\n{vc_push_body}(check-sat)\n(pop 1)",
                        span.line
                    );
                    return Ok(());
                }
                Z3Outcome::Sat(model) if !model.is_empty() => {
                    z3_model = Some(model);
                }
                _ => {}
            }
        }

        let idx_canon = index.format_canonical();
        let sug = suggest_1d_bounds_fix(env, buf, index, &idx_canon);
        let ce = if let Some(ref m) = z3_model {
            let parts: Vec<String> = m
                .iter()
                .map(|(k, v)| format!("{}={v}", humanize_smt_sym(k)))
                .collect();
            format!("Z3 model: {} (violates 0 <= {idx_canon} < len({buf}))", parts.join(", "))
        } else {
            format!(
                "cannot prove 0 <= {idx_canon} < len({buf}) (derived index interval={:?}, min len({buf})={len_lo})",
                idx_iv
            )
        };
        Err(self
            .fail(
                "OUT_OF_BOUNDS",
                span,
                format!("potential out-of-bounds access `{buf}[{idx_canon}]`"),
                Some(ce),
            )
            .with_details(z3_model, sug))
    }

    /// Formally proves native 2D bounds `0 <= row < rows(buf)` AND `0 <= col < cols(buf)`
    /// for `Slice2D`/`MutSlice2D` indexing `buf[row, col]` and emits `RULE BOUNDS_2D`.
    fn verify_bounds_2d_native(
        &mut self,
        env: &FluxEnv,
        buf: &str,
        row: &Expr,
        col: &Expr,
        span: Span,
    ) -> Result<(), VerifyError> {
        let (_, row_iv, _) = self.verify_expr(env, row, span)?;
        let (_, col_iv, _) = self.verify_expr(env, col, span)?;
        let rows_node = format!("rows_{buf}");
        let cols_node = format!("cols_{buf}");

        let prove_dim = |expr: &Expr, iv: Option<(i128, i128)>, dim_node: &str| -> Option<(i128, i128)> {
            let (dim_lo, _) = env.graph.interval(dim_node);
            // 1. Concrete interval proof: `0 <= lo <= hi < dim_lo`
            if let Some((lo, hi)) = iv {
                if lo >= 0 && lo <= hi && hi < dim_lo {
                    return Some((lo, dim_lo - hi));
                }
            }
            // 2. Relational proof: `var + off >= 0` and `var - dim_node <= -(off + 1)`
            if let Some(lin) = extract_lin_atom(expr) {
                match lin {
                    LinAtom::VarPlus(v, off) => {
                        let (v_lo, _) = env.graph.interval(&v);
                        if let Some(d) = env.graph.max_diff(&v, dim_node) {
                            let lo = v_lo.saturating_add(off);
                            let slack = -(d + off);
                            if lo >= 0 && slack >= 1 {
                                return Some((lo, slack));
                            }
                        }
                    }
                    LinAtom::VarPlusVar(a, b, off) => {
                        let (a_lo, _) = env.graph.interval(&a);
                        let (b_lo, _) = env.graph.interval(&b);
                        let lo = a_lo.saturating_add(b_lo).saturating_add(off);
                        if lo >= 0 {
                            for (sa, sb, slim) in &env.graph.sum_le {
                                let lim_slack = if slim == dim_node {
                                    Some(0)
                                } else {
                                    env.graph.max_diff(slim, dim_node)
                                };
                                if let Some(ls) = lim_slack {
                                    let pair_d = if let (Some(d1), Some(d2)) =
                                        (env.graph.max_diff(&a, sa), env.graph.max_diff(&b, sb))
                                    {
                                        Some(d1 + d2)
                                    } else if let (Some(d1), Some(d2)) =
                                        (env.graph.max_diff(&a, sb), env.graph.max_diff(&b, sa))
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
                    LinAtom::Const(_) => {}
                }
            }
            None
        };

        let Some((r_lo, r_slack)) = prove_dim(row, row_iv, &rows_node) else {
            let z3_m = query_dim_bounds_model(env, &rows_node, row);
            let sug = suggest_dim_bounds_fix(env, "rows", buf, row);
            return Err(self
                .fail(
                    "OUT_OF_BOUNDS",
                    span,
                    format!(
                        "potential 2D row out-of-bounds `{buf}[{}, {}]`",
                        row.format_canonical(),
                        col.format_canonical()
                    ),
                    Some(format!(
                        "cannot prove 0 <= {} < rows({buf}) (row interval={:?})",
                        row.format_canonical(),
                        row_iv
                    )),
                )
                .with_details(z3_m, sug));
        };
        let Some((c_lo, c_slack)) = prove_dim(col, col_iv, &cols_node) else {
            let z3_m = query_dim_bounds_model(env, &cols_node, col);
            let sug = suggest_dim_bounds_fix(env, "cols", buf, col);
            return Err(self
                .fail(
                    "OUT_OF_BOUNDS",
                    span,
                    format!(
                        "potential 2D col out-of-bounds `{buf}[{}, {}]`",
                        row.format_canonical(),
                        col.format_canonical()
                    ),
                    Some(format!(
                        "cannot prove 0 <= {} < cols({buf}) (col interval={:?})",
                        col.format_canonical(),
                        col_iv
                    )),
                )
                .with_details(z3_m, sug));
        };
        let (cols_lo, _) = env.graph.interval(&cols_node);
        // Since `0 <= col <= cols(buf) - c_slack` with `c_slack >= 1`, `cols(buf) >= 1` holds!
        let stride_min = cols_lo.max(1);
        self.rules.push(format!(
            "RULE BOUNDS_2D {buf} ROW_LO {r_lo} ROW_SLACK {r_slack} COL_LO {c_lo} COL_SLACK {c_slack} STRIDE_MIN {stride_min}"
        ));
        Ok(())
    }

    /// Formally proves native 3D bounds `0 <= i0 < dim0(buf)`, `0 <= i1 < dim1(buf)`,
    /// and `0 <= i2 < dim2(buf)` for `Slice3D`/`MutSlice3D` indexing `buf[i0, i1, i2]`
    /// and emits `RULE BOUNDS_3D`.
    fn verify_bounds_3d_native(
        &mut self,
        env: &FluxEnv,
        buf: &str,
        i0: &Expr,
        i1: &Expr,
        i2: &Expr,
        span: Span,
    ) -> Result<(), VerifyError> {
        let (_, iv0, _) = self.verify_expr(env, i0, span)?;
        let (_, iv1, _) = self.verify_expr(env, i1, span)?;
        let (_, iv2, _) = self.verify_expr(env, i2, span)?;

        let prove_dim = |expr: &Expr, iv: Option<(i128, i128)>, dim_node: &str| -> Option<(i128, i128)> {
            let (dim_lo, _) = env.graph.interval(dim_node);
            if let Some((lo, hi)) = iv {
                if lo >= 0 && lo <= hi && hi < dim_lo {
                    return Some((lo, dim_lo - hi));
                }
            }
            if let Some(lin) = extract_lin_atom(expr) {
                match lin {
                    LinAtom::VarPlus(v, off) => {
                        let (v_lo, _) = env.graph.interval(&v);
                        if let Some(d) = env.graph.max_diff(&v, dim_node) {
                            let lo = v_lo.saturating_add(off);
                            let slack = -(d + off);
                            if lo >= 0 && slack >= 1 {
                                return Some((lo, slack));
                            }
                        }
                    }
                    LinAtom::VarPlusVar(a, b, off) => {
                        let (a_lo, _) = env.graph.interval(&a);
                        let (b_lo, _) = env.graph.interval(&b);
                        let lo = a_lo.saturating_add(b_lo).saturating_add(off);
                        if lo >= 0 {
                            for (sa, sb, slim) in &env.graph.sum_le {
                                let lim_slack = if slim == dim_node {
                                    Some(0)
                                } else {
                                    env.graph.max_diff(slim, dim_node)
                                };
                                if let Some(ls) = lim_slack {
                                    let pair_d = if let (Some(d1), Some(d2)) =
                                        (env.graph.max_diff(&a, sa), env.graph.max_diff(&b, sb))
                                    {
                                        Some(d1 + d2)
                                    } else if let (Some(d1), Some(d2)) =
                                        (env.graph.max_diff(&a, sb), env.graph.max_diff(&b, sa))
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
                    LinAtom::Const(_) => {}
                }
            }
            None
        };

        let Some((d0_lo, d0_slack)) = prove_dim(i0, iv0, &format!("dim0_{buf}")) else {
            let dnode = format!("dim0_{buf}");
            let z3_m = query_dim_bounds_model(env, &dnode, i0);
            let sug = suggest_dim_bounds_fix(env, "dim0", buf, i0);
            return Err(self
                .fail(
                    "OUT_OF_BOUNDS",
                    span,
                    format!("potential 3D dim0 out-of-bounds `{buf}[{}, {}, {}]`", i0.format_canonical(), i1.format_canonical(), i2.format_canonical()),
                    Some(format!("cannot prove 0 <= {} < dim0({buf}) (interval={:?})", i0.format_canonical(), iv0)),
                )
                .with_details(z3_m, sug));
        };
        let Some((d1_lo, d1_slack)) = prove_dim(i1, iv1, &format!("dim1_{buf}")) else {
            let dnode = format!("dim1_{buf}");
            let z3_m = query_dim_bounds_model(env, &dnode, i1);
            let sug = suggest_dim_bounds_fix(env, "dim1", buf, i1);
            return Err(self
                .fail(
                    "OUT_OF_BOUNDS",
                    span,
                    format!("potential 3D dim1 out-of-bounds `{buf}[{}, {}, {}]`", i0.format_canonical(), i1.format_canonical(), i2.format_canonical()),
                    Some(format!("cannot prove 0 <= {} < dim1({buf}) (interval={:?})", i1.format_canonical(), iv1)),
                )
                .with_details(z3_m, sug));
        };
        let Some((d2_lo, d2_slack)) = prove_dim(i2, iv2, &format!("dim2_{buf}")) else {
            let dnode = format!("dim2_{buf}");
            let z3_m = query_dim_bounds_model(env, &dnode, i2);
            let sug = suggest_dim_bounds_fix(env, "dim2", buf, i2);
            return Err(self
                .fail(
                    "OUT_OF_BOUNDS",
                    span,
                    format!("potential 3D dim2 out-of-bounds `{buf}[{}, {}, {}]`", i0.format_canonical(), i1.format_canonical(), i2.format_canonical()),
                    Some(format!("cannot prove 0 <= {} < dim2({buf}) (interval={:?})", i2.format_canonical(), iv2)),
                )
                .with_details(z3_m, sug));
        };
        self.rules.push(format!(
            "RULE BOUNDS_3D {buf} D0_LO {d0_lo} D0_SLACK {d0_slack} D1_LO {d1_lo} D1_SLACK {d1_slack} D2_LO {d2_lo} D2_SLACK {d2_slack}"
        ));
        Ok(())
    }

    fn check_int_binop(
        &mut self,
        op: &str,
        a_lo: i128,
        a_hi: i128,
        b_lo: i128,
        b_hi: i128,
        span: Span,
    ) -> Result<(i128, i128), VerifyError> {
        let (r_lo, r_hi) = match op {
            "add" => (a_lo.saturating_add(b_lo), a_hi.saturating_add(b_hi)),
            "sub" => (a_lo.saturating_sub(b_hi), a_hi.saturating_sub(b_lo)),
            "mul" => {
                let p1 = a_lo.saturating_mul(b_lo);
                let p2 = a_lo.saturating_mul(b_hi);
                let p3 = a_hi.saturating_mul(b_lo);
                let p4 = a_hi.saturating_mul(b_hi);
                (p1.min(p2).min(p3).min(p4), p1.max(p2).max(p3).max(p4))
            }
            _ => (i64::MIN as i128, i64::MAX as i128),
        };
        if r_lo < i64::MIN as i128 || r_hi > i64::MAX as i128 {
            let (wa, wb, wr) = if r_hi > i64::MAX as i128 {
                (a_hi, b_hi, r_hi)
            } else {
                (a_lo, b_lo, r_lo)
            };
            return Err(self
                .fail(
                    "INT_OVERFLOW",
                    span,
                    format!(
                        "i64 `{op}` may overflow: [{a_lo}, {a_hi}] {op} [{b_lo}, {b_hi}] = [{r_lo}, {r_hi}]"
                    ),
                    Some(format!("a={wa}, b={wb}, result={wr} outside i64")),
                )
                .with_details(
                    Some(vec![
                        ("lhs".into(), wa.to_string()),
                        ("rhs".into(), wb.to_string()),
                        ("result".into(), wr.to_string()),
                    ]),
                    Some("add `requires(all_in(buf, lo, hi))` or integer parameter bounds (e.g. `requires(x >= -1000000)` and `requires(x <= 1000000)`)".into()),
                ));
        }
        self.rules.push(format!(
            "RULE OVERFLOW_INT {op} A {a_lo} {a_hi} B {b_lo} {b_hi} TARGET {} {}",
            i64::MIN,
            i64::MAX
        ));
        let smt_op = match op {
            "add" => "+",
            "sub" => "-",
            _ => "*",
        };
        let _ = writeln!(
            &mut self.smt2_buf,
            "; VC OVERFLOW_INT {op} at line {}\n(push 1) (declare-const _a Int) (declare-const _b Int) (assert (and (<= {} _a) (<= _a {}) (<= {} _b) (<= _b {}))) (assert (not (and (<= {} ({smt_op} _a _b)) (<= ({smt_op} _a _b) {})))) (check-sat) (pop 1)",
            span.line,
            smt_int(a_lo),
            smt_int(a_hi),
            smt_int(b_lo),
            smt_int(b_hi),
            smt_int(i64::MIN as i128),
            smt_int(i64::MAX as i128),
        );
        Ok((r_lo, r_hi))
    }

    fn check_ensured_buf_finite(
        &mut self,
        env: &FluxEnv,
        buf: &str,
        value: &Expr,
        span: Span,
    ) -> Result<(), VerifyError> {
        let needs_finite = self.func.ensures.iter().any(|(ens, _)| {
            matches!(
                ens,
                Expr::Call { name, args, .. }
                    if name == "finite"
                        && args.len() == 1
                        && matches!(&args[0], Expr::Var(v, _) if v == buf)
            )
        });
        if !needs_finite {
            return Ok(());
        }
        if !is_expr_finite(env, value) {
            return Err(self
                .fail(
                    "FP_NON_FINITE",
                    span,
                    format!(
                        "write to `{buf}` not proved finite for `ensures(finite({buf}))` (unconstrained float input or unbounded exp)"
                    ),
                    Some(format!("{buf}[...] = NaN or Inf")),
                )
                .with_details(
                    Some(vec![(buf.to_string(), "NaN/Inf".into())]),
                    Some("ensure every input is `finite(...)` and every `exp(x)` has a proved upper bound `x <= 80.0`".into()),
                ));
        }
        self.rules.push(format!("RULE FP_FINITE SOURCES {}", env.finite_vars.len()));
        Ok(())
    }

    fn check_ensures(
        &mut self,
        env: &FluxEnv,
        target_var: Option<&str>,
        ret_expr: Option<&Expr>,
        rty: Ty,
        rint: Option<(i128, i128)>,
        rf64: F64Sign,
        rfin: bool,
        n_finite_sources: usize,
        span: Span,
    ) -> Result<(), VerifyError> {
        let matches_target = |v: &str| match target_var {
            None => v == "result" || v == "ret",
            Some(t) => v == t,
        };
        for (ens, esp) in &self.func.ensures {
            if let Expr::Call { name, args, .. } = ens {
                if name == "finite"
                    && args.len() == 1
                    && matches!(&args[0], Expr::Var(v, _) if matches_target(v))
                {
                    if !rfin {
                        return Err(self
                            .fail(
                                "FP_NON_FINITE",
                                *esp,
                                format!("return expression not proved finite for `ensures({})`", ens.format_canonical()),
                                Some("return = NaN or Inf (unconstrained float input or unbounded exp)".into()),
                            )
                            .with_details(
                                Some(vec![("result".into(), "NaN/Inf".into())]),
                                Some("add `requires(finite(...))` for float parameters/buffers used in the return value".into()),
                            ));
                    }
                    self.rules.push(format!("RULE FP_FINITE SOURCES {n_finite_sources}"));
                    continue;
                }
            }
            if let Expr::BinOp { op, lhs, rhs, .. } = ens {
                if matches!(lhs.as_ref(), Expr::Var(v, _) if matches_target(v)) {
                    if rty.is_int() {
                        if let Some(bound) = const_int_expr(rhs) {
                            let (rlo, rhi) = rint.unwrap_or((i64::MIN as i128, i64::MAX as i128));
                            let (ok, op_str) = match op {
                                BinOp::Ge => (rlo >= bound, "ge"),
                                BinOp::Gt => (rlo > bound, "gt"),
                                BinOp::Le => (rhi <= bound, "le"),
                                BinOp::Lt => (rhi < bound, "lt"),
                                _ => (true, "ge"),
                            };
                            if !ok {
                                return Err(self.fail(
                                    "POSTCONDITION",
                                    *esp,
                                    format!(
                                        "return interval [{rlo}, {rhi}] fails `ensures({})`",
                                        ens.format_canonical()
                                    ),
                                    Some(format!("return = {rlo} (at line {})", span.line)),
                                ));
                            }
                            self.rules.push(format!(
                                "RULE POST_INT OP {op_str} BOUND {bound} RET {rlo} {rhi}"
                            ));
                        } else {
                            // Issue #78: prove symbolic integer postconditions (e.g. result <= len(x))
                            // using DBM relational constraints, and fail closed if unproved.
                            let op_str = match op {
                                BinOp::Ge => "ge",
                                BinOp::Gt => "gt",
                                BinOp::Le => "le",
                                BinOp::Lt => "lt",
                                BinOp::Eq => "eq",
                                _ => {
                                    return Err(self.fail(
                                        "POSTCONDITION",
                                        *esp,
                                        format!(
                                            "unsupported symbolic integer postcondition `ensures({})`",
                                            ens.format_canonical()
                                        ),
                                        Some(format!("unsupported operator at line {}", span.line)),
                                    ));
                                }
                            };
                            let rel_ok = match ret_expr {
                                Some(re) => prove_int_cond(
                                    env,
                                    &Expr::BinOp {
                                        op: *op,
                                        lhs: Box::new(re.clone()),
                                        rhs: rhs.clone(),
                                        span: *esp,
                                    },
                                ),
                                None => false,
                            };
                            if !rel_ok {
                                return Err(self.fail(
                                    "POSTCONDITION",
                                    *esp,
                                    format!(
                                        "return expression does not prove symbolic `ensures({})`",
                                        ens.format_canonical()
                                    ),
                                    Some(format!("unproved symbolic postcondition at line {}", span.line)),
                                ));
                            }
                            self.rules.push(format!("RULE POST_INT_REL OP {op_str}"));
                        }
                    } else if rty.is_float() {
                        if let Some(fb) = const_float_expr(rhs) {
                            if fb == 0.0 && matches!(op, BinOp::Ge | BinOp::Gt) {
                                let (prop, ok) = if *op == BinOp::Ge {
                                    ("NON_NEG", matches!(rf64, F64Sign::NonNeg | F64Sign::StrictPos))
                                } else {
                                    ("STRICT_POS", rf64 == F64Sign::StrictPos)
                                };
                                if !ok {
                                    return Err(self.fail(
                                        "POSTCONDITION",
                                        *esp,
                                        format!(
                                            "return f64 sign {:?} fails `ensures({})`",
                                            rf64,
                                            ens.format_canonical()
                                        ),
                                        Some("return = -1.0".into()),
                                    ));
                                }
                                let sign_tok = match rf64 {
                                    F64Sign::StrictPos => "STRICT_POS",
                                    F64Sign::NonNeg => "NON_NEG",
                                    _ => "ANY",
                                };
                                self.rules.push(format!(
                                    "RULE POST_F64 PROP {prop} SIGN {sign_tok}"
                                ));
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

fn default_elem_int_bounds(ety: ElemTy) -> Option<(i128, i128)> {
    match ety {
        ElemTy::U8 => Some((0, 255)),
        ElemTy::I8 => Some((-128, 127)),
        ElemTy::U16 => Some((0, u16::MAX as i128)),
        ElemTy::I16 => Some((i16::MIN as i128, i16::MAX as i128)),
        ElemTy::U32 => Some((0, u32::MAX as i128)),
        ElemTy::I32 => Some((i32::MIN as i128, i32::MAX as i128)),
        ElemTy::U64 => Some((0, u64::MAX as i128)),
        ElemTy::I64 | ElemTy::F64 | ElemTy::F32 | ElemTy::F16 | ElemTy::BF16 | ElemTy::Bool => None,
    }
}

fn elem_read_result(env: &FluxEnv, buf: &str, ety: ElemTy) -> (Ty, Option<(i128, i128)>, F64Sign) {
    match ety {
        ElemTy::F64 => (Ty::F64, None, F64Sign::Any),
        ElemTy::F32 => (Ty::F32, None, F64Sign::Any),
        ElemTy::F16 => (Ty::F16, None, F64Sign::Any),
        ElemTy::BF16 => (Ty::BF16, None, F64Sign::Any),
        ElemTy::Bool => (Ty::Bool, None, F64Sign::Any),
        ElemTy::I8 => {
            let b = env.elem_bounds.get(buf).copied().unwrap_or((-128, 127));
            (Ty::I8, Some((b.0.max(-128), b.1.min(127))), F64Sign::Any)
        }
        ElemTy::U8 => {
            let b = env.elem_bounds.get(buf).copied().unwrap_or((0, 255));
            (Ty::U8, Some((b.0.max(0), b.1.min(255))), F64Sign::Any)
        }
        ElemTy::I16 => {
            let b = env
                .elem_bounds
                .get(buf)
                .copied()
                .unwrap_or((i16::MIN as i128, i16::MAX as i128));
            (Ty::I16, Some((b.0.max(i16::MIN as i128), b.1.min(i16::MAX as i128))), F64Sign::Any)
        }
        ElemTy::U16 => {
            let b = env.elem_bounds.get(buf).copied().unwrap_or((0, u16::MAX as i128));
            (Ty::U16, Some((b.0.max(0), b.1.min(u16::MAX as i128))), F64Sign::Any)
        }
        ElemTy::I32 => {
            let b = env
                .elem_bounds
                .get(buf)
                .copied()
                .unwrap_or((i32::MIN as i128, i32::MAX as i128));
            (Ty::I32, Some(b), F64Sign::Any)
        }
        ElemTy::U32 => {
            let b = env.elem_bounds.get(buf).copied().unwrap_or((0, u32::MAX as i128));
            (Ty::U32, Some((b.0.max(0), b.1.min(u32::MAX as i128))), F64Sign::Any)
        }
        ElemTy::I64 => {
            let b = env
                .elem_bounds
                .get(buf)
                .copied()
                .unwrap_or((i64::MIN as i128, i64::MAX as i128));
            (Ty::I64, Some(b), F64Sign::Any)
        }
        ElemTy::U64 => {
            let b = env.elem_bounds.get(buf).copied().unwrap_or((0, u64::MAX as i128));
            (Ty::U64, Some((b.0.max(0), b.1.min(u64::MAX as i128))), F64Sign::Any)
        }
    }
}

fn is_expr_finite(env: &FluxEnv, expr: &Expr) -> bool {
    match expr {
        Expr::Int(_, _) | Expr::Bool(_, _) => true,
        Expr::Float(v, _) => v.is_finite(),
        Expr::Len(_, _)
        | Expr::Rows(_, _)
        | Expr::Cols(_, _)
        | Expr::Dim0(_, _)
        | Expr::Dim1(_, _)
        | Expr::Dim2(_, _) => true,
        Expr::Var(v, _) => {
            env.types.get(v).map(|t| t.is_int() || *t == Ty::Bool).unwrap_or(false)
                || env.finite_vars.contains(v)
        }
        Expr::Index { buf, .. } | Expr::Index2D { buf, .. } | Expr::Index3D { buf, .. } => {
            env.types
                .get(buf)
                .and_then(|t| t.elem_ty())
                .map(|e| {
                    matches!(
                        e,
                        ElemTy::I64
                            | ElemTy::I32
                            | ElemTy::I16
                            | ElemTy::I8
                            | ElemTy::U64
                            | ElemTy::U32
                            | ElemTy::U16
                            | ElemTy::U8
                            | ElemTy::Bool
                    )
                })
                .unwrap_or(false)
                || env.finite_vars.contains(buf)
        }
        Expr::UnaryOp { expr: inner, .. } => is_expr_finite(env, inner),
        Expr::BinOp { lhs, rhs, .. } => is_expr_finite(env, lhs) && is_expr_finite(env, rhs),
        Expr::Call { name, args, .. } => match name.as_str() {
            "exp" => {
                // Bounded exp(x) FP_FINITE lemma: finite(x) AND x <= 80.0 => exp(x) finite in both f32 and f64!
                args.len() == 1
                    && is_expr_finite(env, &args[0])
                    && expr_float_upper(env, &args[0]).map(|u| u <= 80.0).unwrap_or(false)
            }
            "u32_to_f32" => false,
            "isfinite" | "isnan" | "isinf" => true,
            _ => args.iter().all(|a| is_expr_finite(env, a)),
        },
    }
}

fn expr_float_sign_quick(env: &FluxEnv, expr: &Expr) -> F64Sign {
    match expr {
        Expr::Float(v, _) => {
            if *v > 0.0 { F64Sign::StrictPos } else if *v == 0.0 { F64Sign::NonNeg } else if *v < 0.0 { F64Sign::StrictNeg } else { F64Sign::Any }
        }
        Expr::Var(v, _) => env.f64_signs.get(v).copied().unwrap_or(F64Sign::Any),
        Expr::BinOp { op: BinOp::Mul, lhs, rhs, .. } => {
            match (expr_float_sign_quick(env, lhs), expr_float_sign_quick(env, rhs)) {
                (F64Sign::StrictPos, F64Sign::StrictPos) => F64Sign::StrictPos,
                (F64Sign::NonNeg | F64Sign::StrictPos, F64Sign::NonNeg | F64Sign::StrictPos) => F64Sign::NonNeg,
                _ => F64Sign::Any,
            }
        }
        Expr::BinOp { op: BinOp::Add, lhs, rhs, .. } => {
            match (expr_float_sign_quick(env, lhs), expr_float_sign_quick(env, rhs)) {
                (F64Sign::StrictPos, F64Sign::NonNeg | F64Sign::StrictPos)
                | (F64Sign::NonNeg, F64Sign::StrictPos) => F64Sign::StrictPos,
                (F64Sign::NonNeg, F64Sign::NonNeg) => F64Sign::NonNeg,
                _ => F64Sign::Any,
            }
        }
        Expr::Call { name, args, .. } if matches!(name.as_str(), "abs" | "sqrt") && args.len() == 1 => F64Sign::NonNeg,
        Expr::Call { name, args, .. } if matches!(name.as_str(), "f32" | "f64") && args.len() == 1 => {
            expr_float_sign_quick(env, &args[0])
        }
        _ => F64Sign::Any,
    }
}

fn expr_float_upper(env: &FluxEnv, expr: &Expr) -> Option<f64> {
    match expr {
        Expr::Float(v, _) if v.is_finite() => Some(*v),
        Expr::Int(v, _) => Some(*v as f64),
        Expr::Var(v, _) => {
            if let Some(&u) = env.float_upper.get(v) {
                Some(u)
            } else if matches!(env.f64_signs.get(v), Some(F64Sign::StrictNeg)) {
                Some(0.0)
            } else {
                None
            }
        }
        Expr::UnaryOp { op: UnaryOp::Neg, expr: inner, .. } => {
            if let Some(c) = const_float_expr(inner) {
                if c.is_finite() { return Some(-c); }
            }
            if matches!(expr_float_sign_quick(env, inner), F64Sign::NonNeg | F64Sign::StrictPos) {
                Some(0.0)
            } else {
                None
            }
        }
        Expr::BinOp { op: BinOp::Sub, lhs, rhs, .. } => {
            if let (Expr::Var(a, _), Expr::Var(b, _)) = (lhs.as_ref(), rhs.as_ref()) {
                if a == b || env.float_le_pairs.contains(&(a.clone(), b.clone())) {
                    return Some(0.0);
                }
            }
            None
        }
        Expr::Call { name, args, .. } if name == "min" && args.len() == 2 => {
            match (expr_float_upper(env, &args[0]), expr_float_upper(env, &args[1])) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            }
        }
        Expr::Call { name, args, .. } if matches!(name.as_str(), "f32" | "f64") && args.len() == 1 => {
            expr_float_upper(env, &args[0])
        }
        _ => None,
    }
}

fn smt_int(v: i128) -> String {
    if v < 0 {
        format!("(- {})", v.unsigned_abs())
    } else {
        v.to_string()
    }
}

fn smt_cmp_op(sym: &str) -> &str {
    match sym {
        "==" => "=",
        "!=" => "distinct",
        other => other,
    }
}

fn const_int_expr(e: &Expr) -> Option<i128> {
    match e {
        Expr::Int(v, _) => Some(*v as i128),
        Expr::UnaryOp { op: UnaryOp::Neg, expr, .. } => const_int_expr(expr).map(|v| -v),
        _ => None,
    }
}

fn const_float_expr(e: &Expr) -> Option<f64> {
    match e {
        Expr::Float(v, _) => Some(*v),
        Expr::Int(v, _) => Some(*v as f64),
        Expr::UnaryOp { op: UnaryOp::Neg, expr, .. } => const_float_expr(expr).map(|v| -v),
        Expr::Call { name, args, .. }
            if matches!(name.as_str(), "f32" | "f64" | "float") && args.len() == 1 =>
        {
            const_float_expr(&args[0])
        }
        _ => None,
    }
}

fn is_float_cmp(e: &Expr, env: &FluxEnv) -> bool {
    let Expr::BinOp { op, lhs, rhs, .. } = e else {
        return false;
    };
    if matches!(op, BinOp::And | BinOp::Or) {
        return is_float_cmp(lhs, env) || is_float_cmp(rhs, env);
    }
    if !matches!(op, BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne) {
        return false;
    }
    let expr_is_float = |x: &Expr| match x {
        Expr::Float(_, _) => true,
        Expr::Var(v, _) => env.types.get(v).map(|t| t.is_float()).unwrap_or(false),
        Expr::Call { name, .. } if matches!(name.as_str(), "f32" | "f64" | "f16" | "bf16" | "float") => true,
        _ => false,
    };
    expr_is_float(lhs) || expr_is_float(rhs)
}

fn extract_upper_lin_atoms(e: &Expr) -> Vec<LinAtom> {
    if let Expr::Call { name, args, .. } = e {
        if name == "min" && args.len() == 2 {
            let mut out = extract_upper_lin_atoms(&args[0]);
            out.extend(extract_upper_lin_atoms(&args[1]));
            return out;
        }
    }
    extract_lin_atom(e).into_iter().collect()
}

fn extract_lin_atom(e: &Expr) -> Option<LinAtom> {
    match e {
        Expr::Int(v, _) => Some(LinAtom::Const(*v as i128)),
        Expr::Var(v, _) => Some(LinAtom::VarPlus(v.clone(), 0)),
        Expr::Len(buf, _) => Some(LinAtom::VarPlus(format!("len_{buf}"), 0)),
        Expr::Rows(buf, _) => Some(LinAtom::VarPlus(format!("rows_{buf}"), 0)),
        Expr::Cols(buf, _) => Some(LinAtom::VarPlus(format!("cols_{buf}"), 0)),
        Expr::Dim0(buf, _) => Some(LinAtom::VarPlus(format!("dim0_{buf}"), 0)),
        Expr::Dim1(buf, _) => Some(LinAtom::VarPlus(format!("dim1_{buf}"), 0)),
        Expr::Dim2(buf, _) => Some(LinAtom::VarPlus(format!("dim2_{buf}"), 0)),
        Expr::BinOp { op: BinOp::Add, lhs, rhs, .. } => match (extract_lin_atom(lhs)?, extract_lin_atom(rhs)?) {
            (LinAtom::Const(a), LinAtom::Const(b)) => Some(LinAtom::Const(a + b)),
            (LinAtom::VarPlus(v, o), LinAtom::Const(c))
            | (LinAtom::Const(c), LinAtom::VarPlus(v, o)) => Some(LinAtom::VarPlus(v, o + c)),
            (LinAtom::VarPlus(v1, o1), LinAtom::VarPlus(v2, o2)) => {
                Some(LinAtom::VarPlusVar(v1, v2, o1 + o2))
            }
            (LinAtom::VarPlusVar(v1, v2, o), LinAtom::Const(c))
            | (LinAtom::Const(c), LinAtom::VarPlusVar(v1, v2, o)) => {
                Some(LinAtom::VarPlusVar(v1, v2, o + c))
            }
            _ => None,
        },
        Expr::BinOp { op: BinOp::Sub, lhs, rhs, .. } => match (extract_lin_atom(lhs)?, extract_lin_atom(rhs)?) {
            (LinAtom::Const(a), LinAtom::Const(b)) => Some(LinAtom::Const(a - b)),
            (LinAtom::VarPlus(v, o), LinAtom::Const(c)) => Some(LinAtom::VarPlus(v, o - c)),
            _ => None,
        },
        _ => None,
    }
}

fn flip_cmp(op: BinOp) -> BinOp {
    match op {
        BinOp::Lt => BinOp::Gt,
        BinOp::Le => BinOp::Ge,
        BinOp::Gt => BinOp::Lt,
        BinOp::Ge => BinOp::Le,
        other => other,
    }
}

fn negate_cmp(e: &Expr) -> Option<Expr> {
    match e {
        Expr::BinOp { op: BinOp::Or, lhs, rhs, span } => {
            // De Morgan's Law: !(A or B) == (!A and !B)
            // Enables disjunctive clamp propagation: `if b < 0 or b >= n: b = n` -> else has `b >= 0 and b < n`!
            match (negate_cmp(lhs), negate_cmp(rhs)) {
                (Some(l), Some(r)) => Some(Expr::BinOp {
                    op: BinOp::And,
                    lhs: Box::new(l),
                    rhs: Box::new(r),
                    span: *span,
                }),
                (Some(l), None) => Some(l),
                (None, Some(r)) => Some(r),
                (None, None) => None,
            }
        }
        Expr::UnaryOp { op: UnaryOp::Not, expr, .. } => Some((**expr).clone()),
        Expr::BinOp { op, lhs, rhs, span } => {
            let neg = match op {
                BinOp::Lt => BinOp::Ge,
                BinOp::Le => BinOp::Gt,
                BinOp::Gt => BinOp::Le,
                BinOp::Ge => BinOp::Lt,
                BinOp::Eq => BinOp::Ne,
                BinOp::Ne => BinOp::Eq,
                _ => return None,
            };
            Some(Expr::BinOp {
                op: neg,
                lhs: lhs.clone(),
                rhs: rhs.clone(),
                span: *span,
            })
        }
        _ => None,
    }
}

fn cmp_sym(op: BinOp) -> Option<&'static str> {
    match op {
        BinOp::Lt => Some("<"),
        BinOp::Le => Some("<="),
        BinOp::Gt => Some(">"),
        BinOp::Ge => Some(">="),
        BinOp::Eq => Some("=="),
        BinOp::Ne => Some("!="),
        _ => None,
    }
}

fn collect_assigned_vars(stmts: &[Stmt], out: &mut Vec<String>) {
    for s in stmts {
        match s {
            Stmt::Let { name, .. } | Stmt::AugAssign { name, .. } => {
                if !out.contains(name) {
                    out.push(name.clone());
                }
            }
            Stmt::ForRange { body, .. } | Stmt::While { body, .. } => {
                collect_assigned_vars(body, out);
            }
            Stmt::If { then_body, else_body, .. } => {
                collect_assigned_vars(then_body, out);
                collect_assigned_vars(else_body, out);
            }
            _ => {}
        }
    }
}

fn block_always_exits(stmts: &[Stmt]) -> bool {
    stmts
        .iter()
        .any(|s| matches!(s, Stmt::Return(_, _) | Stmt::ReturnTuple(_, _) | Stmt::Break(_) | Stmt::Continue(_)))
}

/// Detects a pure single-accumulator f64 summation loop eligible for Higham-proved 4-lane SIMD:
/// zero side-effects, optional pure local `let` temps, ending in `acc += expr` on an outer `f64` var.
fn detect_pure_f64_sum_loop<'a>(
    body: &'a [Stmt],
    outer_env: &FluxEnv,
) -> Option<(&'a str, &'a Expr)> {
    let last = body.last()?;
    let Stmt::AugAssign {
        name: acc,
        op: BinOp::Add,
        value: delta,
        ..
    } = last
    else {
        return None;
    };
    if outer_env.types.get(acc) != Some(&Ty::F64) {
        return None;
    }
    // Preceding statements must be pure local `Let` bindings (not mutating outer vars or slices)
    for s in &body[..body.len() - 1] {
        match s {
            Stmt::Let { name, .. } if !outer_env.types.contains_key(name) => {}
            _ => return None,
        }
    }
    Some((acc.as_str(), delta))
}

/// Matches `k * i + off`, `i * k + off`, `off + k * i`, `off + i * k`, `k * i`, or `i * k`
/// where `k` is a positive integer constant and `off` is an integer constant.
fn extract_const_stride_index_resolved(
    e: &Expr,
    expr_defs: &HashMap<String, Expr>,
) -> Option<(String, i128, i128)> {
    let resolved = match e {
        Expr::Var(v, _) => expr_defs.get(v).unwrap_or(e),
        _ => e,
    };
    let match_const_mul = |m: &Expr| -> Option<(String, i128)> {
        let m_res = match m {
            Expr::Var(v, _) => expr_defs.get(v).unwrap_or(m),
            _ => m,
        };
        if let Expr::BinOp { op: BinOp::Mul, lhs, rhs, .. } = m_res {
            match (lhs.as_ref(), rhs.as_ref()) {
                (Expr::Var(v, _), r) => const_int_expr(r).map(|k| (v.clone(), k)),
                (l, Expr::Var(v, _)) => const_int_expr(l).map(|k| (v.clone(), k)),
                _ => None,
            }
        } else {
            None
        }
    };
    if let Expr::BinOp { op: BinOp::Add, lhs, rhs, .. } = resolved {
        if let (Some((v, k)), Some(off)) = (match_const_mul(lhs), const_int_expr(rhs)) {
            return Some((v, k, off));
        }
        if let (Some(off), Some((v, k))) = (const_int_expr(lhs), match_const_mul(rhs)) {
            return Some((v, k, off));
        }
        None
    } else {
        match_const_mul(resolved).map(|(v, k)| (v, k, 0))
    }
}

/// Matches `a * b + c` (or `c + a * b`) for 2D row-major matrix indexing, resolving pure `let`
/// bindings (e.g., `idx = r * cols + c` or `row_off = r * cols; idx = row_off + c`) through `expr_defs`.
fn extract_2d_index_resolved(
    e: &Expr,
    expr_defs: &HashMap<String, Expr>,
) -> Option<(String, String, String)> {
    let resolved = match e {
        Expr::Var(v, _) => expr_defs.get(v).unwrap_or(e),
        _ => e,
    };
    let Expr::BinOp { op: BinOp::Add, lhs, rhs, .. } = resolved else {
        return None;
    };
    let match_mul = |m: &Expr| -> Option<(String, String)> {
        let m_res = match m {
            Expr::Var(v, _) => expr_defs.get(v).unwrap_or(m),
            _ => m,
        };
        if let Expr::BinOp { op: BinOp::Mul, lhs: a, rhs: b, .. } = m_res {
            if let (Expr::Var(u, _), Expr::Var(v, _)) = (a.as_ref(), b.as_ref()) {
                return Some((u.clone(), v.clone()));
            }
        }
        None
    };
    if let (Some((r, s)), Expr::Var(c, _)) = (match_mul(lhs), rhs.as_ref()) {
        return Some((r, s, c.clone()));
    }
    if let (Expr::Var(c, _), Some((r, s))) = (lhs.as_ref(), match_mul(rhs)) {
        return Some((r, s, c.clone()));
    }
    None
}

/// Formally verifies GPU grid loop data-race freedom (injective thread write ownership +
/// no cross-thread MutSlice reads + no shared outer scalar mutations).
fn check_gpu_loop_race_free(
    fn_name: &str,
    tid_var: &str,
    stmts: &[Stmt],
    outer_env: &FluxEnv,
    written_bufs: &mut Vec<String>,
) -> Result<(), VerifyError> {
    for stmt in stmts {
        match stmt {
            Stmt::IndexAssign { buf, index, value, span } => {
                // Every write MUST target exact thread index `tid_var` (injective ownership!)
                if !matches!(index, Expr::Var(v, _) if v == tid_var) {
                    return Err(VerifyError {
                        code: "GPU_WRITE_RACE",
                        function: fn_name.to_string(),
                        span: *span,
                        message: format!(
                            "GPU data race: write `{buf}[{}]` is not thread-injective on `{tid_var}` (distinct GPU threads collide!)",
                            index.format_canonical()
                        ),
                        counterexample: Some(format!(
                            "threads t1=0, t2=1 collide writing `{buf}` at non-injective index `{}`",
                            index.format_canonical()
                        )),
                        z3_model: None,
                        suggestion: Some(format!("index `{buf}` by `{tid_var}` directly so every GPU thread writes a disjoint element")),
                    });
                }
                check_gpu_expr_no_mut_cross_read(fn_name, tid_var, value, outer_env)?;
                if !written_bufs.contains(buf) {
                    written_bufs.push(buf.clone());
                }
            }
            Stmt::AugAssign { name, span, .. } if outer_env.types.contains_key(name) => {
                return Err(VerifyError {
                    code: "GPU_SHARED_SCALAR_RACE",
                    function: fn_name.to_string(),
                    span: *span,
                    message: format!(
                        "GPU data race: concurrent threads mutate shared scalar `{name}` without atomic/reduction"
                    ),
                    counterexample: Some(format!("threads t1=0, t2=1 race on `{name}`")),
                    z3_model: None,
                    suggestion: Some(format!("compute `{name}` in a sequential loop or write per-thread outputs to a MutSlice")),
                });
            }
            Stmt::Let { value, .. } | Stmt::AugAssign { value, .. } => {
                check_gpu_expr_no_mut_cross_read(fn_name, tid_var, value, outer_env)?;
            }
            Stmt::If { cond, then_body, else_body, .. } => {
                check_gpu_expr_no_mut_cross_read(fn_name, tid_var, cond, outer_env)?;
                check_gpu_loop_race_free(fn_name, tid_var, then_body, outer_env, written_bufs)?;
                check_gpu_loop_race_free(fn_name, tid_var, else_body, outer_env, written_bufs)?;
            }
            _ => {}
        }
    }
    Ok(())
}

fn check_gpu_expr_no_mut_cross_read(
    fn_name: &str,
    tid_var: &str,
    e: &Expr,
    outer_env: &FluxEnv,
) -> Result<(), VerifyError> {
    match e {
        Expr::Index { buf, index, span } => {
            if outer_env.types.get(buf).map(|t| t.is_mut_slice()).unwrap_or(false)
                && !matches!(index.as_ref(), Expr::Var(v, _) if v == tid_var)
            {
                return Err(VerifyError {
                    code: "GPU_READ_WRITE_RACE",
                    function: fn_name.to_string(),
                    span: *span,
                    message: format!(
                        "GPU WAR/RAW hazard: reading MutSlice `{buf}[{}]` at non-local thread index",
                        index.format_canonical()
                    ),
                    counterexample: Some(format!("thread t1 reads `{buf}` modified concurrently by t2")),
                    z3_model: None,
                    suggestion: Some(format!("read `{buf}` only at thread index `{tid_var}` or pass a separate read-only `Slice`")),
                });
            }
            check_gpu_expr_no_mut_cross_read(fn_name, tid_var, index, outer_env)
        }
        Expr::BinOp { lhs, rhs, .. } => {
            check_gpu_expr_no_mut_cross_read(fn_name, tid_var, lhs, outer_env)?;
            check_gpu_expr_no_mut_cross_read(fn_name, tid_var, rhs, outer_env)
        }
        Expr::UnaryOp { expr, .. } => {
            check_gpu_expr_no_mut_cross_read(fn_name, tid_var, expr, outer_env)
        }
        Expr::Call { args, .. } => {
            for a in args {
                check_gpu_expr_no_mut_cross_read(fn_name, tid_var, a, outer_env)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Formally verifies multi-core CPU `prange` loop data-race freedom in 2 sound passes:
/// - Pass 1: Rejects nested `prange`, outer-scope scalar mutations (`PAR_SCALAR_RACE`),
///   illegal `return` or top-level `break` (`PAR_CONTROL_FLOW`), and verifies every
///   1D/2D mutable write is strictly partitioned along `par_var` (`1d` / `row` / `col`)
///   with consistent axis ownership per buffer (`PAR_WRITE_RACE`).
/// - Pass 2: Verifies every read of any written `MutSlice`/`MutSlice2D` inside the `prange`
///   body stays strictly inside thread `par_var`'s owned partition (zero RAW/WAR races:
///   `PAR_RAW_WAR_RACE`).
fn check_par_loop_race_free(
    fn_name: &str,
    par_var: &str,
    body: &[Stmt],
    outer_env: &FluxEnv,
    _loop_span: Span,
) -> Result<Vec<(String, &'static str)>, VerifyError> {
    let mut buf_axes: Vec<(String, &'static str)> = Vec::new();
    let mut priv_arrays: std::collections::HashSet<String> = std::collections::HashSet::new();
    check_par_pass1_writes(fn_name, par_var, body, outer_env, 0, &mut priv_arrays, &mut buf_axes)?;
    check_par_pass2_reads(fn_name, par_var, body, &buf_axes)?;
    Ok(buf_axes)
}

fn record_par_axis(
    fn_name: &str,
    buf: &str,
    axis: &'static str,
    span: Span,
    buf_axes: &mut Vec<(String, &'static str)>,
) -> Result<(), VerifyError> {
    if let Some((_, prev)) = buf_axes.iter().find(|(b, _)| b == buf) {
        if *prev != axis {
            return Err(VerifyError {
                code: "PAR_WRITE_RACE",
                function: fn_name.to_string(),
                span,
                message: format!(
                    "parallel data race: buffer `{buf}` written along conflicting axes `{prev}` and `{axis}`"
                ),
                counterexample: Some(format!(
                    "thread t1=0 writing along `{prev}` collides with thread t2=1 writing along `{axis}` on `{buf}`"
                )),
                z3_model: None,
                suggestion: Some(format!("write `{buf}` consistently along `{prev}` inside `prange`")),
            });
        }
        return Ok(());
    }
    buf_axes.push((buf.to_string(), axis));
    Ok(())
}

fn check_par_pass1_writes(
    fn_name: &str,
    par_var: &str,
    stmts: &[Stmt],
    outer_env: &FluxEnv,
    seq_loop_depth: usize,
    priv_arrays: &mut std::collections::HashSet<String>,
    buf_axes: &mut Vec<(String, &'static str)>,
) -> Result<(), VerifyError> {
    for stmt in stmts {
        match stmt {
            Stmt::LocalArray { name, span, .. } => {
                if name == par_var || outer_env.types.contains_key(name) {
                    return Err(VerifyError {
                        code: "PAR_SCALAR_RACE",
                        function: fn_name.to_string(),
                        span: *span,
                        message: format!(
                            "parallel data race: `prange` local_array `{name}` shadows outer-scope binding"
                        ),
                        counterexample: Some(format!(
                            "local array `{name}` inside `prange` conflicts with outer binding `{name}`"
                        )),
                        z3_model: None,
                        suggestion: Some(format!("rename thread-private local_array `{name}` to a fresh identifier")),
                    });
                }
                priv_arrays.insert(name.clone());
            }
            Stmt::Let { name, span, .. } | Stmt::AugAssign { name, span, .. } => {
                if name == par_var || outer_env.types.contains_key(name) {
                    return Err(VerifyError {
                        code: "PAR_SCALAR_RACE",
                        function: fn_name.to_string(),
                        span: *span,
                        message: format!(
                            "parallel data race: `prange` body mutates outer-scope scalar `{name}` concurrently across threads"
                        ),
                        counterexample: Some(format!(
                            "threads t1=0 and t2=1 race updating shared scalar `{name}`"
                        )),
                        z3_model: None,
                        suggestion: Some(format!("move `{name}` inside the `prange` body or use a sequential `range(...)` loop")),
                    });
                }
            }
            Stmt::IndexAssign { buf, index, span, .. } => {
                if priv_arrays.contains(buf) {
                    continue;
                }
                if !matches!(index, Expr::Var(v, _) if v == par_var) {
                    return Err(VerifyError {
                        code: "PAR_WRITE_RACE",
                        function: fn_name.to_string(),
                        span: *span,
                        message: format!(
                            "parallel data race: 1D write `{buf}[{}]` is not thread-disjoint on `prange` index `{par_var}`",
                            index.format_canonical()
                        ),
                        counterexample: Some(format!(
                            "threads t1=0, t2=1 can collide writing `{buf}[{}]`",
                            index.format_canonical()
                        )),
                        z3_model: None,
                        suggestion: Some(format!("partition writes to `{buf}` directly by `{par_var}` (`{buf}[{par_var}] = ...`)")),
                    });
                }
                record_par_axis(fn_name, buf, "1d", *span, buf_axes)?;
            }
            Stmt::Index2DAssign { buf, row, col, span, .. } => {
                let row_is_par = matches!(row, Expr::Var(v, _) if v == par_var);
                let col_is_par = matches!(col, Expr::Var(v, _) if v == par_var);
                let axis = if row_is_par {
                    "row"
                } else if col_is_par {
                    "col"
                } else {
                    return Err(VerifyError {
                        code: "PAR_WRITE_RACE",
                        function: fn_name.to_string(),
                        span: *span,
                        message: format!(
                            "parallel data race: 2D write `{buf}[{}, {}]` is not partitioned by `prange` index `{par_var}` on row or col",
                            row.format_canonical(),
                            col.format_canonical()
                        ),
                        counterexample: Some(format!(
                            "threads t1=0, t2=1 can collide writing `{buf}[{}, {}]`",
                            row.format_canonical(),
                            col.format_canonical()
                        )),
                        z3_model: None,
                        suggestion: Some(format!("partition 2D writes to `{buf}` by `{par_var}` on either row or col")),
                    });
                };
                record_par_axis(fn_name, buf, axis, *span, buf_axes)?;
            }
            Stmt::Index3DAssign { buf, i0, i1, i2, span, .. } => {
                let axis = if matches!(i0, Expr::Var(v, _) if v == par_var) {
                    "d0"
                } else if matches!(i1, Expr::Var(v, _) if v == par_var) {
                    "d1"
                } else if matches!(i2, Expr::Var(v, _) if v == par_var) {
                    "d2"
                } else {
                    return Err(VerifyError {
                        code: "PAR_WRITE_RACE",
                        function: fn_name.to_string(),
                        span: *span,
                        message: format!(
                            "parallel data race: 3D write `{buf}[{}, {}, {}]` is not partitioned by `prange` index `{par_var}`",
                            i0.format_canonical(),
                            i1.format_canonical(),
                            i2.format_canonical()
                        ),
                        counterexample: Some(format!(
                            "threads t1=0, t2=1 can collide writing 3D tensor `{buf}`"
                        )),
                        z3_model: None,
                        suggestion: Some(format!("partition 3D writes to `{buf}` by `{par_var}` on one axis")),
                    });
                };
                record_par_axis(fn_name, buf, axis, *span, buf_axes)?;
            }
            Stmt::ForRange { parallel: true, span, .. } => {
                return Err(VerifyError {
                    code: "PAR_NESTED_UNSUPPORTED",
                    function: fn_name.to_string(),
                    span: *span,
                    message: "nested `prange(...)` inside `prange(...)` is not supported; parallelize the outer loop only".into(),
                    counterexample: None,
                    z3_model: None,
                    suggestion: Some("change the inner `prange(...)` to `range(...)`".into()),
                });
            }
            Stmt::ForRange { parallel: false, body, .. } | Stmt::While { body, .. } => {
                check_par_pass1_writes(fn_name, par_var, body, outer_env, seq_loop_depth + 1, priv_arrays, buf_axes)?;
            }
            Stmt::If { then_body, else_body, .. } => {
                check_par_pass1_writes(fn_name, par_var, then_body, outer_env, seq_loop_depth, priv_arrays, buf_axes)?;
                check_par_pass1_writes(fn_name, par_var, else_body, outer_env, seq_loop_depth, priv_arrays, buf_axes)?;
            }
            Stmt::Break(span) if seq_loop_depth == 0 => {
                return Err(VerifyError {
                    code: "PAR_CONTROL_FLOW",
                    function: fn_name.to_string(),
                    span: *span,
                    message: "`break` directly inside `prange(...)` is forbidden (parallel iterations have no sequential abort order)".into(),
                    counterexample: None,
                    z3_model: None,
                    suggestion: Some("use a sequential `range(...)` loop when `break` is required".into()),
                });
            }
            Stmt::Return(_, span) => {
                return Err(VerifyError {
                    code: "PAR_CONTROL_FLOW",
                    function: fn_name.to_string(),
                    span: *span,
                    message: "`return` inside `prange(...)` is forbidden (parallel iterations cannot early-return)".into(),
                    counterexample: None,
                    z3_model: None,
                    suggestion: Some("write outputs inside `prange(...)` and `return` after the loop".into()),
                });
            }
            _ => {}
        }
    }
    Ok(())
}

fn check_par_pass2_reads(
    fn_name: &str,
    par_var: &str,
    stmts: &[Stmt],
    buf_axes: &[(String, &'static str)],
) -> Result<(), VerifyError> {
    for stmt in stmts {
        match stmt {
            Stmt::Let { value, .. } | Stmt::AugAssign { value, .. } => {
                check_par_expr_reads(fn_name, par_var, value, buf_axes)?;
            }
            Stmt::IndexAssign { index, value, .. } => {
                check_par_expr_reads(fn_name, par_var, index, buf_axes)?;
                check_par_expr_reads(fn_name, par_var, value, buf_axes)?;
            }
            Stmt::Index2DAssign { row, col, value, .. } => {
                check_par_expr_reads(fn_name, par_var, row, buf_axes)?;
                check_par_expr_reads(fn_name, par_var, col, buf_axes)?;
                check_par_expr_reads(fn_name, par_var, value, buf_axes)?;
            }
            Stmt::Index3DAssign { i0, i1, i2, value, .. } => {
                check_par_expr_reads(fn_name, par_var, i0, buf_axes)?;
                check_par_expr_reads(fn_name, par_var, i1, buf_axes)?;
                check_par_expr_reads(fn_name, par_var, i2, buf_axes)?;
                check_par_expr_reads(fn_name, par_var, value, buf_axes)?;
            }
            Stmt::ForRange { start, end, body, .. } => {
                check_par_expr_reads(fn_name, par_var, start, buf_axes)?;
                check_par_expr_reads(fn_name, par_var, end, buf_axes)?;
                check_par_pass2_reads(fn_name, par_var, body, buf_axes)?;
            }
            Stmt::While { cond, body, .. } => {
                check_par_expr_reads(fn_name, par_var, cond, buf_axes)?;
                check_par_pass2_reads(fn_name, par_var, body, buf_axes)?;
            }
            Stmt::If { cond, then_body, else_body, .. } => {
                check_par_expr_reads(fn_name, par_var, cond, buf_axes)?;
                check_par_pass2_reads(fn_name, par_var, then_body, buf_axes)?;
                check_par_pass2_reads(fn_name, par_var, else_body, buf_axes)?;
            }
            _ => {}
        }
    }
    Ok(())
}

fn check_par_expr_reads(
    fn_name: &str,
    par_var: &str,
    e: &Expr,
    buf_axes: &[(String, &'static str)],
) -> Result<(), VerifyError> {
    match e {
        Expr::Index { buf, index, span } => {
            if let Some((_, axis)) = buf_axes.iter().find(|(b, _)| b == buf) {
                if *axis != "1d" || !matches!(index.as_ref(), Expr::Var(v, _) if v == par_var) {
                    return Err(VerifyError {
                        code: "PAR_RAW_WAR_RACE",
                        function: fn_name.to_string(),
                        span: *span,
                        message: format!(
                            "parallel RAW/WAR hazard: reading concurrently written buffer `{buf}[{}]` outside thread `{par_var}`'s partition",
                            index.format_canonical()
                        ),
                        counterexample: Some(format!(
                            "thread t1 reads `{buf}[{}]` concurrently modified by another thread",
                            index.format_canonical()
                        )),
                        z3_model: None,
                        suggestion: Some(format!("read from a separate input `Slice` or index `{buf}` by `{par_var}`")),
                    });
                }
            }
            check_par_expr_reads(fn_name, par_var, index, buf_axes)
        }
        Expr::Index2D { buf, row, col, span } => {
            if let Some((_, axis)) = buf_axes.iter().find(|(b, _)| b == buf) {
                let ok = match *axis {
                    "row" => matches!(row.as_ref(), Expr::Var(v, _) if v == par_var),
                    "col" => matches!(col.as_ref(), Expr::Var(v, _) if v == par_var),
                    _ => false,
                };
                if !ok {
                    return Err(VerifyError {
                        code: "PAR_RAW_WAR_RACE",
                        function: fn_name.to_string(),
                        span: *span,
                        message: format!(
                            "parallel RAW/WAR hazard: reading concurrently written 2D buffer `{buf}[{}, {}]` outside `{axis}` partition of `{par_var}`",
                            row.format_canonical(),
                            col.format_canonical()
                        ),
                        counterexample: Some(format!(
                            "thread t1 reads `{buf}[{}, {}]` concurrently modified by another thread",
                            row.format_canonical(),
                            col.format_canonical()
                        )),
                        z3_model: None,
                        suggestion: Some(format!("read `{buf}` only inside thread `{par_var}`'s owned `{axis}` partition")),
                    });
                }
            }
            check_par_expr_reads(fn_name, par_var, row, buf_axes)?;
            check_par_expr_reads(fn_name, par_var, col, buf_axes)
        }
        Expr::Index3D { buf, i0, i1, i2, span } => {
            if let Some((_, axis)) = buf_axes.iter().find(|(b, _)| b == buf) {
                let ok = match *axis {
                    "d0" => matches!(i0.as_ref(), Expr::Var(v, _) if v == par_var),
                    "d1" => matches!(i1.as_ref(), Expr::Var(v, _) if v == par_var),
                    "d2" => matches!(i2.as_ref(), Expr::Var(v, _) if v == par_var),
                    _ => false,
                };
                if !ok {
                    return Err(VerifyError {
                        code: "PAR_RAW_WAR_RACE",
                        function: fn_name.to_string(),
                        span: *span,
                        message: format!(
                            "parallel RAW/WAR hazard: reading concurrently written 3D buffer `{buf}[{}, {}, {}]` outside `{axis}` partition of `{par_var}`",
                            i0.format_canonical(),
                            i1.format_canonical(),
                            i2.format_canonical()
                        ),
                        counterexample: Some(format!("thread t1 reads 3D `{buf}` modified concurrently by another thread")),
                        z3_model: None,
                        suggestion: Some(format!("read 3D `{buf}` only inside thread `{par_var}`'s owned `{axis}` partition")),
                    });
                }
            }
            check_par_expr_reads(fn_name, par_var, i0, buf_axes)?;
            check_par_expr_reads(fn_name, par_var, i1, buf_axes)?;
            check_par_expr_reads(fn_name, par_var, i2, buf_axes)
        }
        Expr::BinOp { lhs, rhs, .. } => {
            check_par_expr_reads(fn_name, par_var, lhs, buf_axes)?;
            check_par_expr_reads(fn_name, par_var, rhs, buf_axes)
        }
        Expr::UnaryOp { expr, .. } => check_par_expr_reads(fn_name, par_var, expr, buf_axes),
        Expr::Call { args, .. } => {
            for a in args {
                check_par_expr_reads(fn_name, par_var, a, buf_axes)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn extract_mul_rhs(e: &Expr) -> Option<(String, MulFactor)> {
    let Expr::BinOp { op: BinOp::Mul, lhs, rhs, .. } = e else {
        return None;
    };
    match (extract_lin_atom(lhs)?, extract_lin_atom(rhs)?) {
        (LinAtom::VarPlus(b, 0), LinAtom::VarPlus(c, 0)) => Some((b, MulFactor::Var(c))),
        (LinAtom::VarPlus(b, 0), LinAtom::Const(c)) if c >= 1 => Some((b, MulFactor::Const(c))),
        (LinAtom::Const(c), LinAtom::VarPlus(b, 0)) if c >= 1 => Some((b, MulFactor::Const(c))),
        _ => None,
    }
}

fn derive_div_bound_flux(
    env: &FluxEnv,
    lhs: &Expr,
    rhs: &Expr,
) -> Option<(i128, i128, String, String)> {
    let LinAtom::VarPlus(x_var, x_off) = extract_lin_atom(lhs)? else {
        return None;
    };
    let (xv_lo, _) = env.graph.interval(&x_var);
    let x_lo = xv_lo.saturating_add(x_off);
    if x_lo < 0 {
        return None;
    }
    let (den_var_opt, den_lo) = match extract_lin_atom(rhs)? {
        LinAtom::Const(c) if c >= 1 => (None, c),
        LinAtom::VarPlus(dv, d_off) => {
            let (dv_lo, _) = env.graph.interval(&dv);
            let lo = dv_lo.saturating_add(d_off);
            if lo < 1 {
                return None;
            }
            (if d_off == 0 { Some(dv) } else { None }, lo)
        }
        _ => return None,
    };
    let mut best: Option<(i128, (i128, i128, String, String))> = None;
    for (num_cap, quot_cap, fac, _) in &env.graph.mul_le {
        let Some(d) = env.graph.max_diff(&x_var, num_cap) else {
            continue;
        };
        if d + x_off > -1 {
            continue;
        }
        let score: Option<i128> = match fac {
            MulFactor::Const(c) if den_lo >= *c => Some(*c),
            MulFactor::Var(fv) => match &den_var_opt {
                Some(dv) if dv == fv => Some(i128::MAX),
                Some(dv) if env.graph.max_diff(fv, dv).map(|diff| diff <= 0).unwrap_or(false) => {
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

fn eval_int_in_witness(e: &Expr, w: &BTreeMap<String, i128>) -> Option<i128> {
    match e {
        Expr::Int(v, _) => Some(*v as i128),
        Expr::UnaryOp { op: UnaryOp::Neg, expr, .. } => eval_int_in_witness(expr, w).map(|v| -v),
        Expr::Var(n, _) => w.get(n).copied(),
        Expr::Len(b, _) => w.get(&format!("len_{b}")).copied(),
        Expr::Rows(b, _) => w.get(&format!("rows_{b}")).copied(),
        Expr::Cols(b, _) => w.get(&format!("cols_{b}")).copied(),
        Expr::Dim0(b, _) => w.get(&format!("dim0_{b}")).copied(),
        Expr::Dim1(b, _) => w.get(&format!("dim1_{b}")).copied(),
        Expr::Dim2(b, _) => w.get(&format!("dim2_{b}")).copied(),
        Expr::BinOp { op: BinOp::Add, lhs, rhs, .. } => {
            eval_int_in_witness(lhs, w)?.checked_add(eval_int_in_witness(rhs, w)?)
        }
        Expr::BinOp { op: BinOp::Sub, lhs, rhs, .. } => {
            eval_int_in_witness(lhs, w)?.checked_sub(eval_int_in_witness(rhs, w)?)
        }
        Expr::BinOp { op: BinOp::Mul, lhs, rhs, .. } => {
            eval_int_in_witness(lhs, w)?.checked_mul(eval_int_in_witness(rhs, w)?)
        }
        _ => None,
    }
}

fn witness_satisfies_int_req(req: &Expr, w: &BTreeMap<String, i128>) -> bool {
    match req {
        Expr::BinOp { op: BinOp::And, lhs, rhs, .. } => {
            witness_satisfies_int_req(lhs, w) && witness_satisfies_int_req(rhs, w)
        }
        Expr::BinOp { op, lhs, rhs, .. }
            if matches!(op, BinOp::Le | BinOp::Ge | BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Gt) =>
        {
            if let (Some(lv), Some(rv)) = (eval_int_in_witness(lhs, w), eval_int_in_witness(rhs, w)) {
                match op {
                    BinOp::Le => lv <= rv,
                    BinOp::Ge => lv >= rv,
                    BinOp::Eq => lv == rv,
                    BinOp::Ne => lv != rv,
                    BinOp::Lt => lv < rv,
                    BinOp::Gt => lv > rv,
                    _ => true,
                }
            } else {
                true
            }
        }
        _ => true,
    }
}

/// Proves an integer comparison or `and`-conjunction directly from the DBM `FluxEnv`.
fn prove_int_cond(env: &FluxEnv, cond: &Expr) -> bool {
    match cond {
        Expr::BinOp { op: BinOp::And, lhs, rhs, .. } => {
            prove_int_cond(env, lhs) && prove_int_cond(env, rhs)
        }
        Expr::BinOp { op, lhs, rhs, .. }
            if matches!(op, BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq) =>
        {
            // Normalize `lhs <op> rhs` into checking `a - b <= c` (and for `==`, both directions)
            let check_le = |a_e: &Expr, b_e: &Expr, slack: i128| -> bool {
                // Check `a_e - b_e <= slack`
                if let (Some(la), Some(ra)) = (extract_lin_atom(a_e), extract_lin_atom(b_e)) {
                    match (la, ra) {
                        (LinAtom::Const(c1), LinAtom::Const(c2)) => return c1 - c2 <= slack,
                        (LinAtom::VarPlus(v, o), LinAtom::Const(c)) => {
                            let (_, hi) = env.graph.interval(&v);
                            return hi.saturating_add(o).saturating_sub(c) <= slack;
                        }
                        (LinAtom::Const(c), LinAtom::VarPlus(v, o)) => {
                            let (lo, _) = env.graph.interval(&v);
                            return c.saturating_sub(lo.saturating_add(o)) <= slack;
                        }
                        (LinAtom::VarPlus(v1, o1), LinAtom::VarPlus(v2, o2)) => {
                            if v1 == v2 {
                                return o1 - o2 <= slack;
                            }
                            if let Some(d) = env.graph.max_diff(&v1, &v2) {
                                if d.saturating_add(o1 - o2) <= slack {
                                    return true;
                                }
                            }
                            let (_, hi1) = env.graph.interval(&v1);
                            let (lo2, _) = env.graph.interval(&v2);
                            if hi1 < i64::MAX as i128 / 2 && lo2 > i64::MIN as i128 / 2 {
                                return hi1.saturating_add(o1).saturating_sub(lo2.saturating_add(o2)) <= slack;
                            }
                        }
                        _ => {}
                    }
                }
                false
            };
            match op {
                BinOp::Le => check_le(lhs, rhs, 0),
                BinOp::Lt => check_le(lhs, rhs, -1),
                BinOp::Ge => check_le(rhs, lhs, 0),
                BinOp::Gt => check_le(rhs, lhs, -1),
                BinOp::Eq => check_le(lhs, rhs, 0) && check_le(rhs, lhs, 0),
                _ => false,
            }
        }
        _ => false,
    }
}

/// Lower-bounds an affine termination measure expression `meas` in `env`.
fn eval_measure_lo(env: &FluxEnv, meas: &Expr) -> Option<i128> {
    match meas {
        Expr::Int(c, _) => Some(*c as i128),
        Expr::Var(v, _) => Some(env.graph.interval(v).0),
        Expr::Len(b, _) => Some(env.graph.interval(&format!("len_{b}")).0),
        Expr::BinOp { op: BinOp::Sub, lhs, rhs, .. } => {
            if let (Some(LinAtom::VarPlus(a, oa)), Some(LinAtom::VarPlus(b, ob))) =
                (extract_lin_atom(lhs), extract_lin_atom(rhs))
            {
                if a == b {
                    return Some(oa - ob);
                }
                if let Some(d) = env.graph.max_diff(&b, &a) {
                    // `b - a <= d` => `a - b >= -d`
                    return Some((-d).saturating_add(oa - ob));
                }
            }
            let l_lo = eval_measure_lo(env, lhs)?;
            let r_hi = eval_measure_hi(env, rhs)?;
            if l_lo > i64::MIN as i128 / 2 && r_hi < i64::MAX as i128 / 2 {
                Some(l_lo - r_hi)
            } else {
                None
            }
        }
        Expr::BinOp { op: BinOp::Add, lhs, rhs, .. } => {
            let a = eval_measure_lo(env, lhs)?;
            let b = eval_measure_lo(env, rhs)?;
            if a > i64::MIN as i128 / 2 && b > i64::MIN as i128 / 2 {
                Some(a.saturating_add(b))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn eval_measure_hi(env: &FluxEnv, meas: &Expr) -> Option<i128> {
    match meas {
        Expr::Int(c, _) => Some(*c as i128),
        Expr::Var(v, _) => Some(env.graph.interval(v).1),
        Expr::Len(b, _) => Some(env.graph.interval(&format!("len_{b}")).1),
        Expr::BinOp { op: BinOp::Add, lhs, rhs, .. } => {
            Some(eval_measure_hi(env, lhs)?.saturating_add(eval_measure_hi(env, rhs)?))
        }
        Expr::BinOp { op: BinOp::Sub, lhs, rhs, .. } => {
            Some(eval_measure_hi(env, lhs)?.saturating_sub(eval_measure_lo(env, rhs)?))
        }
        _ => None,
    }
}

/// Upper-bounds `meas(leaf_env) - meas(_pyr_old_*)`: returning `Some(d)` with `d <= -1`
/// formally proves strict termination progress!
fn measure_delta_max(leaf: &FluxEnv, meas: &Expr) -> Option<i128> {
    match meas {
        Expr::Int(_, _) | Expr::Len(_, _) => Some(0),
        Expr::Var(v, _) => {
            let ghost = format!("_pyr_old_{v}");
            leaf.graph.max_diff(v, &ghost)
        }
        Expr::BinOp { op: BinOp::Sub, lhs, rhs, .. } => {
            // `(lhs_new - rhs_new) - (lhs_old - rhs_old) = (lhs_new - lhs_old) + (rhs_old - rhs_new)`
            let dl = measure_delta_max(leaf, lhs)?;
            let dr_neg = measure_neg_delta_max(leaf, rhs)?;
            Some(dl.saturating_add(dr_neg))
        }
        Expr::BinOp { op: BinOp::Add, lhs, rhs, .. } => {
            let dl = measure_delta_max(leaf, lhs)?;
            let dr = measure_delta_max(leaf, rhs)?;
            Some(dl.saturating_add(dr))
        }
        _ => None,
    }
}

/// Upper-bounds `expr(_pyr_old_*) - expr(leaf_env)`.
fn measure_neg_delta_max(leaf: &FluxEnv, meas: &Expr) -> Option<i128> {
    match meas {
        Expr::Int(_, _) | Expr::Len(_, _) => Some(0),
        Expr::Var(v, _) => {
            let ghost = format!("_pyr_old_{v}");
            leaf.graph.max_diff(&ghost, v)
        }
        Expr::BinOp { op: BinOp::Add, lhs, rhs, .. } => {
            Some(measure_neg_delta_max(leaf, lhs)?.saturating_add(measure_neg_delta_max(leaf, rhs)?))
        }
        Expr::BinOp { op: BinOp::Sub, lhs, rhs, .. } => {
            Some(measure_neg_delta_max(leaf, lhs)?.saturating_add(measure_delta_max(leaf, rhs)?))
        }
        _ => None,
    }
}

fn collect_expr_vars(expr: &Expr, out: &mut Vec<String>) {
    match expr {
        Expr::Var(v, _) => {
            if !out.contains(v) {
                out.push(v.clone());
            }
        }
        Expr::BinOp { lhs, rhs, .. } => {
            collect_expr_vars(lhs, out);
            collect_expr_vars(rhs, out);
        }
        Expr::UnaryOp { expr, .. } => collect_expr_vars(expr, out),
        Expr::Call { args, .. } => {
            for a in args {
                collect_expr_vars(a, out);
            }
        }
        _ => {}
    }
}

fn expr_mentions_var(expr: &Expr, target: &str) -> bool {
    match expr {
        Expr::Var(v, _) => v == target,
        Expr::BinOp { lhs, rhs, .. } => {
            expr_mentions_var(lhs, target) || expr_mentions_var(rhs, target)
        }
        Expr::UnaryOp { expr, .. } => expr_mentions_var(expr, target),
        Expr::Call { args, .. } => args.iter().any(|a| expr_mentions_var(a, target)),
        Expr::Index { index, .. } => expr_mentions_var(index, target),
        Expr::Index2D { row, col, .. } => {
            expr_mentions_var(row, target) || expr_mentions_var(col, target)
        }
        Expr::Index3D { i0, i1, i2, .. } => {
            expr_mentions_var(i0, target)
                || expr_mentions_var(i1, target)
                || expr_mentions_var(i2, target)
        }
        _ => false,
    }
}

fn expr_to_smt_int(
    env: &FluxEnv,
    expr: &Expr,
    syms: &mut BTreeSet<String>,
    depth: usize,
) -> Option<String> {
    if depth > 6 {
        return None;
    }
    match expr {
        Expr::Int(v, _) => Some(smt_int(*v as i128)),
        Expr::Var(v, _) => {
            if let Some(def) = env.expr_defs.get(v) {
                if let Some(expanded) = expr_to_smt_int(env, def, syms, depth + 1) {
                    return Some(expanded);
                }
            }
            syms.insert(v.clone());
            Some(v.clone())
        }
        Expr::Len(b, _) => {
            let n = format!("len_{b}");
            syms.insert(n.clone());
            Some(n)
        }
        Expr::Rows(b, _) => {
            let n = format!("rows_{b}");
            syms.insert(n.clone());
            Some(n)
        }
        Expr::Cols(b, _) => {
            let n = format!("cols_{b}");
            syms.insert(n.clone());
            Some(n)
        }
        Expr::Dim0(b, _) => {
            let n = format!("dim0_{b}");
            syms.insert(n.clone());
            Some(n)
        }
        Expr::Dim1(b, _) => {
            let n = format!("dim1_{b}");
            syms.insert(n.clone());
            Some(n)
        }
        Expr::Dim2(b, _) => {
            let n = format!("dim2_{b}");
            syms.insert(n.clone());
            Some(n)
        }
        Expr::UnaryOp { op: UnaryOp::Neg, expr, .. } => {
            Some(format!("(- {})", expr_to_smt_int(env, expr, syms, depth + 1)?))
        }
        Expr::BinOp { op, lhs, rhs, .. } => {
            let ls = expr_to_smt_int(env, lhs, syms, depth + 1)?;
            let rs = expr_to_smt_int(env, rhs, syms, depth + 1)?;
            match op {
                BinOp::Add => Some(format!("(+ {ls} {rs})")),
                BinOp::Sub => Some(format!("(- {ls} {rs})")),
                BinOp::Mul => Some(format!("(* {ls} {rs})")),
                BinOp::FloorDiv => {
                    let l_lo = eval_measure_lo(env, lhs)?;
                    let r_lo = eval_measure_lo(env, rhs)?;
                    if l_lo >= 0 && r_lo >= 1 {
                        Some(format!("(div {ls} {rs})"))
                    } else {
                        None
                    }
                }
                BinOp::Mod => {
                    let l_lo = eval_measure_lo(env, lhs)?;
                    let r_lo = eval_measure_lo(env, rhs)?;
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

fn build_bounds_smt_vc(env: &FluxEnv, buf: &str, index: &Expr) -> Option<(String, String, Vec<String>, String)> {
    let mut syms: BTreeSet<String> = BTreeSet::new();
    let len_node = format!("len_{buf}");
    syms.insert(len_node.clone());
    let idx_smt = expr_to_smt_int(env, index, &mut syms, 0)?;

    let mut added = true;
    for _ in 0..2 {
        if !added {
            break;
        }
        added = false;
        for (a, b, c) in &env.graph.sum_le {
            if syms.contains(a) || syms.contains(b) || syms.contains(c) {
                added |= syms.insert(a.clone());
                added |= syms.insert(b.clone());
                added |= syms.insert(c.clone());
            }
        }
        for (lhs, rhs, fac, _) in &env.graph.mul_le {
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
        for (lhs, rhs, fac) in &env.graph.mul_ge {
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
        let (lo, hi) = env.graph.interval(s);
        if lo > i64::MIN as i128 / 2 {
            asserts.insert(format!("(assert (>= {s} {}))", smt_int(lo)));
        }
        if hi < i64::MAX as i128 / 2 {
            asserts.insert(format!("(assert (<= {s} {}))", smt_int(hi)));
        }
    }
    for u in &syms {
        for v in &syms {
            if u != v {
                if let Some(d) = env.graph.max_diff(u, v) {
                    if d > i64::MIN as i128 / 2 && d < i64::MAX as i128 / 2 {
                        asserts.insert(format!("(assert (<= (- {u} {v}) {}))", smt_int(d)));
                    }
                }
            }
        }
    }
    for (a, b, c) in &env.graph.sum_le {
        if syms.contains(a) && syms.contains(b) && syms.contains(c) {
            asserts.insert(format!("(assert (<= (+ {a} {b}) {c}))"));
        }
    }
    for (lhs, rhs, fac, is_eq) in &env.graph.mul_le {
        let fac_s = match fac {
            MulFactor::Var(fv) if syms.contains(fv) => fv.clone(),
            MulFactor::Const(c) => smt_int(*c),
            _ => continue,
        };
        if syms.contains(lhs) && syms.contains(rhs) {
            let op_s = if *is_eq { "=" } else { "<=" };
            asserts.insert(format!("(assert ({op_s} {lhs} (* {rhs} {fac_s})))"));
        }
    }
    for (lhs, rhs, fac) in &env.graph.mul_ge {
        let fac_s = match fac {
            MulFactor::Var(fv) if syms.contains(fv) => fv.clone(),
            MulFactor::Const(c) => smt_int(*c),
            _ => continue,
        };
        if syms.contains(lhs) && syms.contains(rhs) {
            asserts.insert(format!("(assert (>= {lhs} (* {rhs} {fac_s})))"));
        }
    }
    for a in &asserts {
        let _ = writeln!(&mut full, "{a}");
    }
    let goal = format!("(assert (not (and (>= {idx_smt} 0) (< {idx_smt} {len_node}))))");
    let _ = writeln!(&mut full, "{goal}");
    let _ = writeln!(&mut full, "(check-sat)");

    let mut push_body = String::new();
    let rename = |expr_s: &str| -> String {
        let mut out = String::with_capacity(expr_s.len() + 32);
        let bytes = expr_s.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
                let st = i;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                let tok = &expr_s[st..i];
                if syms.contains(tok) {
                    out.push_str("_smt_");
                }
                out.push_str(tok);
            } else {
                out.push(bytes[i] as char);
                i += 1;
            }
        }
        out
    };
    for s in &syms {
        let _ = writeln!(&mut push_body, "(declare-const _smt_{s} Int)");
    }
    for a in &asserts {
        let _ = writeln!(&mut push_body, "{}", rename(a));
    }
    let _ = writeln!(&mut push_body, "{}", rename(&goal));

    let syms_vec: Vec<String> = syms.into_iter().collect();
    Some((full, push_body, syms_vec, idx_smt))
}

#[derive(Clone, Debug)]
enum Z3Outcome {
    Unsat,
    Sat(Vec<(String, String)>),
    Unknown,
}

fn find_z3_bin() -> Option<String> {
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

/// Runs Z3 on `smt2` (which ends with `(check-sat)`).
/// - If `unsat`, returns `Z3Outcome::Unsat` immediately.
/// - If `sat`, queries `(get-value (...))` in the SAME Z3 session (when `vars` is non-empty)
///   and extracts exact concrete `(symbol, integer_value)` counterexample assignments!
fn run_z3_check_and_model(
    smt2: &str,
    vars: &[String],
    idx_smt: Option<&str>,
) -> Z3Outcome {
    let Some(z3) = find_z3_bin() else {
        return Z3Outcome::Unknown;
    };
    let mut query = smt2.to_string();
    let mut eval_labels: Vec<String> = Vec::new();
    if !vars.is_empty() || idx_smt.is_some() {
        let mut terms: Vec<String> = Vec::new();
        for v in vars {
            terms.push(v.clone());
            eval_labels.push(v.clone());
        }
        if let Some(ix) = idx_smt {
            if !vars.iter().any(|v| v == ix) {
                terms.push(ix.to_string());
                eval_labels.push("_idx".to_string());
            }
        }
        if !terms.is_empty() {
            let _ = writeln!(&mut query, "(get-value ({}))", terms.join(" "));
        }
    }
    let Ok(mut child) = Command::new(z3)
        .args(["-in", "-T:2", "tactic.default_tactic=smt"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
    else {
        return Z3Outcome::Unknown;
    };
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(query.as_bytes());
    }
    let Ok(out) = child.wait_with_output() else {
        return Z3Outcome::Unknown;
    };
    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut lines = stdout.lines();
    let first = lines.next().unwrap_or("").trim();
    if first == "unsat" {
        return Z3Outcome::Unsat;
    }
    if first == "sat" {
        let rest: String = lines.collect::<Vec<_>>().join(" ");
        let vals = parse_z3_get_value(&rest, &eval_labels);
        return Z3Outcome::Sat(vals);
    }
    Z3Outcome::Unknown
}

/// Parses Z3 `(get-value (...))` output `((x 0) (len_a 1) ((+ x 1) (- 2)))` into `(label, value)` pairs.
fn parse_z3_get_value(raw: &str, labels: &[String]) -> Vec<(String, String)> {
    let trimmed = raw.trim();
    if !trimmed.starts_with('(') || !trimmed.ends_with(')') {
        return Vec::new();
    }
    let inner = &trimmed[1..trimmed.len() - 1];
    let bytes = inner.as_bytes();
    let mut pairs: Vec<String> = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        if bytes[i] == b'(' {
            let start = i;
            let mut depth = 0i32;
            while i < bytes.len() {
                if bytes[i] == b'(' {
                    depth += 1;
                } else if bytes[i] == b')' {
                    depth -= 1;
                    if depth == 0 {
                        i += 1;
                        break;
                    }
                }
                i += 1;
            }
            pairs.push(inner[start..i].to_string());
        } else {
            i += 1;
        }
    }

    let mut out = Vec::new();
    for (idx, p) in pairs.iter().enumerate() {
        let p_in = p.trim();
        if !(p_in.starts_with('(') && p_in.ends_with(')')) {
            continue;
        }
        let body = p_in[1..p_in.len() - 1].trim();
        // Skip first S-expr (the term), read the second S-expr (the value)
        let b = body.as_bytes();
        let mut pos = 0;
        if b.first() == Some(&b'(') {
            let mut depth = 0i32;
            while pos < b.len() {
                if b[pos] == b'(' {
                    depth += 1;
                } else if b[pos] == b')' {
                    depth -= 1;
                    if depth == 0 {
                        pos += 1;
                        break;
                    }
                }
                pos += 1;
            }
        } else {
            while pos < b.len() && !b[pos].is_ascii_whitespace() {
                pos += 1;
            }
        }
        let val_raw = body[pos..].trim();
        let val_clean = if val_raw.starts_with("(- ") && val_raw.ends_with(')') {
            format!("-{}", val_raw[3..val_raw.len() - 1].trim())
        } else {
            val_raw.to_string()
        };
        if let Some(lbl) = labels.get(idx) {
            if !val_clean.is_empty() {
                out.push((lbl.clone(), val_clean));
            }
        }
    }
    out
}

/// Queries Z3 for a concrete counterexample violating `0 <= expr < dim_node` (for 2D/3D bounds).
fn query_dim_bounds_model(env: &FluxEnv, dim_node: &str, expr: &Expr) -> Option<Vec<(String, String)>> {
    let mut syms: BTreeSet<String> = BTreeSet::new();
    syms.insert(dim_node.to_string());
    let idx_smt = expr_to_smt_int(env, expr, &mut syms, 0)?;

    let mut smt = String::new();
    let _ = writeln!(&mut smt, "(set-logic QF_NIA)");
    for s in &syms {
        let _ = writeln!(&mut smt, "(declare-const {s} Int)");
    }
    for s in &syms {
        let (lo, hi) = env.graph.interval(s);
        if lo > i64::MIN as i128 / 2 {
            let _ = writeln!(&mut smt, "(assert (>= {s} {}))", smt_int(lo));
        }
        if hi < i64::MAX as i128 / 2 {
            let _ = writeln!(&mut smt, "(assert (<= {s} {}))", smt_int(hi));
        }
    }
    for u in &syms {
        for v in &syms {
            if u != v {
                if let Some(d) = env.graph.max_diff(u, v) {
                    if d > i64::MIN as i128 / 2 && d < i64::MAX as i128 / 2 {
                        let _ = writeln!(&mut smt, "(assert (<= (- {u} {v}) {}))", smt_int(d));
                    }
                }
            }
        }
    }
    let _ = writeln!(&mut smt, "(assert (not (and (>= {idx_smt} 0) (< {idx_smt} {dim_node}))))");
    let _ = writeln!(&mut smt, "(check-sat)");

    let syms_vec: Vec<String> = syms.into_iter().collect();
    match run_z3_check_and_model(&smt, &syms_vec, Some(&idx_smt)) {
        Z3Outcome::Sat(m) if !m.is_empty() => Some(m),
        _ => None,
    }
}

fn suggest_1d_bounds_fix(env: &FluxEnv, buf: &str, index: &Expr, idx_canon: &str) -> Option<String> {
    if let Some(LinAtom::VarPlus(v, off)) = extract_lin_atom(index) {
        if off > 0 {
            return Some(format!(
                "tighten loop upper bound by `{off}` (e.g. `range(0, len({buf}) - {off})`) or guard `{idx_canon} < len({buf})`"
            ));
        }
        if off == 0 {
            // Check if `v` is bounded by another slice's length `len_<other>`!
            for node in &env.graph.nodes {
                if let Some(other) = node.strip_prefix("len_") {
                    if other != buf {
                        if let Some(d) = env.graph.max_diff(&v, node) {
                            if d <= -1 {
                                return Some(format!(
                                    "add `requires(len({buf}) == len({other}))` (or `requires(len({buf}) >= len({other}))`)"
                                ));
                            }
                        }
                    }
                }
            }
        }
    }
    Some(format!("add a precondition ensuring `0 <= {idx_canon} < len({buf})`"))
}

fn suggest_dim_bounds_fix(env: &FluxEnv, dim_fn: &str, buf: &str, index: &Expr) -> Option<String> {
    let prefix = format!("{dim_fn}_");
    if let Some(LinAtom::VarPlus(v, off)) = extract_lin_atom(index) {
        if off == 0 {
            for node in &env.graph.nodes {
                if let Some(other) = node.strip_prefix(&prefix) {
                    if other != buf {
                        if let Some(d) = env.graph.max_diff(&v, node) {
                            if d <= -1 {
                                return Some(format!(
                                    "add `requires({dim_fn}({buf}) == {dim_fn}({other}))`"
                                ));
                            }
                        }
                    }
                }
            }
        }
    }
    Some(format!(
        "add a precondition ensuring `0 <= {} < {dim_fn}({buf})`",
        index.format_canonical()
    ))
}

/// Checks if an expression references `rows(...)` or any batch-size-tainted variable.
fn expr_depends_on_batch_rows(e: &Expr, tainted: &HashSet<String>) -> bool {
    match e {
        Expr::Rows(_, _) => true,
        Expr::Var(v, _) => tainted.contains(v),
        Expr::Index { index, .. } => expr_depends_on_batch_rows(index, tainted),
        Expr::Index2D { row, col, .. } => {
            expr_depends_on_batch_rows(row, tainted) || expr_depends_on_batch_rows(col, tainted)
        }
        Expr::Index3D { i0, i1, i2, .. } => {
            expr_depends_on_batch_rows(i0, tainted)
                || expr_depends_on_batch_rows(i1, tainted)
                || expr_depends_on_batch_rows(i2, tainted)
        }
        Expr::BinOp { lhs, rhs, .. } => {
            expr_depends_on_batch_rows(lhs, tainted) || expr_depends_on_batch_rows(rhs, tainted)
        }
        Expr::UnaryOp { expr, .. } => expr_depends_on_batch_rows(expr, tainted),
        Expr::Call { args, .. } => args.iter().any(|a| expr_depends_on_batch_rows(a, tainted)),
        _ => false,
    }
}

/// Checks inside a row-`r` loop body that no expression references `rows(...)`/tainted vars
/// and every 2D read/write uses `r` as its row index (zero cross-row dependencies).
fn check_row_body_batch_invariant(
    stmts: &[Stmt],
    row_var: &str,
    out_name: &str,
    tainted: &HashSet<String>,
    saw_out_write: &mut bool,
) -> Result<(), String> {
    fn check_expr(e: &Expr, row_var: &str, tainted: &HashSet<String>) -> Result<(), String> {
        if expr_depends_on_batch_rows(e, tainted) {
            return Err(format!(
                "expression `{}` inside row loop depends on batch size `rows(...)`",
                e.format_canonical()
            ));
        }
        match e {
            Expr::Index { index, .. } => check_expr(index, row_var, tainted),
            Expr::Index2D { buf, row, col, .. } => {
                if !matches!(row.as_ref(), Expr::Var(v, _) if v == row_var) {
                    return Err(format!(
                        "2D read `{buf}[{}, ...]` uses non-row-local index (expected `{row_var}`)",
                        row.format_canonical()
                    ));
                }
                check_expr(col, row_var, tainted)
            }
            Expr::Index3D { i0, i1, i2, .. } => {
                check_expr(i0, row_var, tainted)?;
                check_expr(i1, row_var, tainted)?;
                check_expr(i2, row_var, tainted)
            }
            Expr::BinOp { lhs, rhs, .. } => {
                check_expr(lhs, row_var, tainted)?;
                check_expr(rhs, row_var, tainted)
            }
            Expr::UnaryOp { expr, .. } => check_expr(expr, row_var, tainted),
            Expr::Call { args, .. } => {
                for a in args {
                    check_expr(a, row_var, tainted)?;
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    for s in stmts {
        match s {
            Stmt::Requires(_, _) | Stmt::Ensures(_, _) | Stmt::LocalArray { .. }
            | Stmt::Break(_) | Stmt::Continue(_) => {}
            Stmt::Let { value, .. } | Stmt::AugAssign { value, .. } => {
                check_expr(value, row_var, tainted)?;
            }
            Stmt::IndexAssign { buf, index, value, .. } => {
                if buf == out_name {
                    return Err(format!("flat 1D write to `{out_name}` breaks 2D row invariance"));
                }
                check_expr(index, row_var, tainted)?;
                check_expr(value, row_var, tainted)?;
            }
            Stmt::Index2DAssign { buf, row, col, value, .. } => {
                if !matches!(row, Expr::Var(v, _) if v == row_var) {
                    return Err(format!(
                        "2D write `{buf}[{}, ...]` uses non-row-local index (expected `{row_var}`)",
                        row.format_canonical()
                    ));
                }
                if buf == out_name {
                    *saw_out_write = true;
                }
                check_expr(col, row_var, tainted)?;
                check_expr(value, row_var, tainted)?;
            }
            Stmt::Index3DAssign { buf, i0, i1, i2, value, .. } => {
                if buf == out_name {
                    return Err(format!("3D write to `{out_name}` breaks 2D row invariance"));
                }
                check_expr(i0, row_var, tainted)?;
                check_expr(i1, row_var, tainted)?;
                check_expr(i2, row_var, tainted)?;
                check_expr(value, row_var, tainted)?;
            }
            Stmt::ForRange { start, end, body, .. } => {
                check_expr(start, row_var, tainted)?;
                check_expr(end, row_var, tainted)?;
                check_row_body_batch_invariant(body, row_var, out_name, tainted, saw_out_write)?;
            }
            Stmt::While { cond, body, .. } => {
                check_expr(cond, row_var, tainted)?;
                check_row_body_batch_invariant(body, row_var, out_name, tainted, saw_out_write)?;
            }
            Stmt::If { cond, then_body, else_body, .. } => {
                check_expr(cond, row_var, tainted)?;
                check_row_body_batch_invariant(then_body, row_var, out_name, tainted, saw_out_write)?;
                check_row_body_batch_invariant(else_body, row_var, out_name, tainted, saw_out_write)?;
            }
            Stmt::Return(Some(v), _) => check_expr(v, row_var, tainted)?,
            Stmt::Return(None, _) => {}
            Stmt::ReturnTuple(vs, _) => {
                for v in vs {
                    check_expr(v, row_var, tainted)?;
                }
            }
        }
    }
    Ok(())
}

fn check_fn_batch_invariant(body: &[Stmt], out_name: &str) -> Result<(), String> {
    let mut tainted: HashSet<String> = HashSet::new();
    let mut saw_row_loop_writing_out = false;
    for s in body {
        match s {
            Stmt::Requires(_, _) | Stmt::Ensures(_, _) | Stmt::LocalArray { .. }
            | Stmt::Break(_) | Stmt::Continue(_) | Stmt::Return(_, _) | Stmt::ReturnTuple(_, _) => {}
            Stmt::Let { name, value, .. } => {
                if expr_depends_on_batch_rows(value, &tainted) {
                    tainted.insert(name.clone());
                }
            }
            Stmt::AugAssign { name, value, .. } => {
                if expr_depends_on_batch_rows(value, &tainted) {
                    tainted.insert(name.clone());
                }
            }
            Stmt::IndexAssign { buf, .. } | Stmt::Index2DAssign { buf, .. } | Stmt::Index3DAssign { buf, .. } => {
                if buf == out_name {
                    return Err(format!("write to `{out_name}` outside top-level per-row loop"));
                }
            }
            Stmt::ForRange { var, body: loop_body, .. } => {
                let mut wrote_out = false;
                check_row_body_batch_invariant(loop_body, var, out_name, &tainted, &mut wrote_out)?;
                if wrote_out {
                    saw_row_loop_writing_out = true;
                }
            }
            Stmt::While { .. } | Stmt::If { .. } => {
                return Err("top-level `while`/`if` outside per-row loop cannot prove `batch_invariant`".into());
            }
        }
    }
    if !saw_row_loop_writing_out {
        return Err(format!("no per-row loop writing `{out_name}[r, ...]` found"));
    }
    Ok(())
}

fn expr_is_secret(e: &Expr, tainted: &HashSet<String>) -> bool {
    match e {
        Expr::Int(_, _)
        | Expr::Float(_, _)
        | Expr::Bool(_, _)
        | Expr::Len(_, _)
        | Expr::Rows(_, _)
        | Expr::Cols(_, _)
        | Expr::Dim0(_, _)
        | Expr::Dim1(_, _)
        | Expr::Dim2(_, _) => false,
        Expr::Var(v, _) => tainted.contains(v),
        Expr::Index { buf, index, .. } => tainted.contains(buf) || expr_is_secret(index, tainted),
        Expr::Index2D { buf, row, col, .. } => {
            tainted.contains(buf) || expr_is_secret(row, tainted) || expr_is_secret(col, tainted)
        }
        Expr::Index3D { buf, i0, i1, i2, .. } => {
            tainted.contains(buf)
                || expr_is_secret(i0, tainted)
                || expr_is_secret(i1, tainted)
                || expr_is_secret(i2, tainted)
        }
        Expr::BinOp { lhs, rhs, .. } => expr_is_secret(lhs, tainted) || expr_is_secret(rhs, tainted),
        Expr::UnaryOp { expr, .. } => expr_is_secret(expr, tainted),
        Expr::Call { args, .. } => args.iter().any(|a| expr_is_secret(a, tainted)),
    }
}

fn check_expr_ct(e: &Expr, tainted: &HashSet<String>) -> Result<(), (Span, String)> {
    match e {
        Expr::Int(_, _)
        | Expr::Float(_, _)
        | Expr::Bool(_, _)
        | Expr::Var(_, _)
        | Expr::Len(_, _)
        | Expr::Rows(_, _)
        | Expr::Cols(_, _)
        | Expr::Dim0(_, _)
        | Expr::Dim1(_, _)
        | Expr::Dim2(_, _) => Ok(()),
        Expr::Index { buf, index, span } => {
            check_expr_ct(index, tainted)?;
            if expr_is_secret(index, tainted) {
                return Err((
                    *span,
                    format!(
                        "secret-dependent array index `{buf}[{}]` (cache-timing side channel)",
                        index.format_canonical()
                    ),
                ));
            }
            Ok(())
        }
        Expr::Index2D { buf, row, col, span } => {
            check_expr_ct(row, tainted)?;
            check_expr_ct(col, tainted)?;
            if expr_is_secret(row, tainted) || expr_is_secret(col, tainted) {
                return Err((
                    *span,
                    format!("secret-dependent 2D array index on `{buf}` (cache-timing side channel)"),
                ));
            }
            Ok(())
        }
        Expr::Index3D { buf, i0, i1, i2, span } => {
            check_expr_ct(i0, tainted)?;
            check_expr_ct(i1, tainted)?;
            check_expr_ct(i2, tainted)?;
            if expr_is_secret(i0, tainted)
                || expr_is_secret(i1, tainted)
                || expr_is_secret(i2, tainted)
            {
                return Err((
                    *span,
                    format!("secret-dependent 3D array index on `{buf}` (cache-timing side channel)"),
                ));
            }
            Ok(())
        }
        Expr::BinOp { op, lhs, rhs, span } => {
            check_expr_ct(lhs, tainted)?;
            check_expr_ct(rhs, tainted)?;
            if matches!(op, BinOp::Div | BinOp::FloorDiv | BinOp::Mod)
                && (expr_is_secret(lhs, tainted) || expr_is_secret(rhs, tainted))
            {
                return Err((
                    *span,
                    format!(
                        "secret-dependent `{}` operation (variable-time hardware division side channel)",
                        op.as_str()
                    ),
                ));
            }
            Ok(())
        }
        Expr::UnaryOp { expr, .. } => check_expr_ct(expr, tainted),
        Expr::Call { args, .. } => {
            for a in args {
                check_expr_ct(a, tainted)?;
            }
            Ok(())
        }
    }
}

fn check_block_ct(stmts: &[Stmt], tainted: &mut HashSet<String>) -> Result<(), (Span, String)> {
    for s in stmts {
        match s {
            Stmt::Requires(_, _)
            | Stmt::Ensures(_, _)
            | Stmt::LocalArray { .. }
            | Stmt::Break(_)
            | Stmt::Continue(_) => {}
            Stmt::Let { name, value, .. } => {
                check_expr_ct(value, tainted)?;
                if expr_is_secret(value, tainted) {
                    tainted.insert(name.clone());
                }
            }
            Stmt::AugAssign { name, op, value, span } => {
                check_expr_ct(value, tainted)?;
                if matches!(op, BinOp::Div | BinOp::FloorDiv | BinOp::Mod)
                    && (tainted.contains(name) || expr_is_secret(value, tainted))
                {
                    return Err((
                        *span,
                        format!(
                            "secret-dependent `{}=` operation (variable-time hardware division side channel)",
                            op.as_str()
                        ),
                    ));
                }
                if expr_is_secret(value, tainted) {
                    tainted.insert(name.clone());
                }
            }
            Stmt::IndexAssign { buf, index, value, span } => {
                check_expr_ct(index, tainted)?;
                if expr_is_secret(index, tainted) {
                    return Err((
                        *span,
                        format!(
                            "secret-dependent write index `{buf}[{}]` (cache-timing side channel)",
                            index.format_canonical()
                        ),
                    ));
                }
                check_expr_ct(value, tainted)?;
                if expr_is_secret(value, tainted) {
                    tainted.insert(buf.clone());
                }
            }
            Stmt::Index2DAssign { buf, row, col, value, span } => {
                check_expr_ct(row, tainted)?;
                check_expr_ct(col, tainted)?;
                if expr_is_secret(row, tainted) || expr_is_secret(col, tainted) {
                    return Err((
                        *span,
                        format!("secret-dependent 2D write index on `{buf}` (cache-timing side channel)"),
                    ));
                }
                check_expr_ct(value, tainted)?;
                if expr_is_secret(value, tainted) {
                    tainted.insert(buf.clone());
                }
            }
            Stmt::Index3DAssign { buf, i0, i1, i2, value, span } => {
                check_expr_ct(i0, tainted)?;
                check_expr_ct(i1, tainted)?;
                check_expr_ct(i2, tainted)?;
                if expr_is_secret(i0, tainted)
                    || expr_is_secret(i1, tainted)
                    || expr_is_secret(i2, tainted)
                {
                    return Err((
                        *span,
                        format!("secret-dependent 3D write index on `{buf}` (cache-timing side channel)"),
                    ));
                }
                check_expr_ct(value, tainted)?;
                if expr_is_secret(value, tainted) {
                    tainted.insert(buf.clone());
                }
            }
            Stmt::If { cond, then_body, else_body, span } => {
                check_expr_ct(cond, tainted)?;
                if expr_is_secret(cond, tainted) {
                    return Err((
                        *span,
                        format!(
                            "secret-dependent `if {}` branch (control-flow timing side channel)",
                            cond.format_canonical()
                        ),
                    ));
                }
                let mut t1 = tainted.clone();
                let mut t2 = tainted.clone();
                check_block_ct(then_body, &mut t1)?;
                check_block_ct(else_body, &mut t2)?;
                for v in t1.into_iter().chain(t2.into_iter()) {
                    tainted.insert(v);
                }
            }
            Stmt::ForRange { start, end, body, span, .. } => {
                check_expr_ct(start, tainted)?;
                check_expr_ct(end, tainted)?;
                if expr_is_secret(start, tainted) || expr_is_secret(end, tainted) {
                    return Err((
                        *span,
                        "secret-dependent `for` loop bound (control-flow timing side channel)"
                            .into(),
                    ));
                }
                // Fixpoint loop-carried taint propagation
                for _ in 0..=body.len() + 2 {
                    let before = tainted.len();
                    check_block_ct(body, tainted)?;
                    if tainted.len() == before {
                        break;
                    }
                }
            }
            Stmt::While { cond, body, span, .. } => {
                for _ in 0..=body.len() + 2 {
                    let before = tainted.len();
                    check_expr_ct(cond, tainted)?;
                    if expr_is_secret(cond, tainted) {
                        return Err((
                            *span,
                            format!(
                                "secret-dependent `while {}` loop condition (control-flow timing side channel)",
                                cond.format_canonical()
                            ),
                        ));
                    }
                    check_block_ct(body, tainted)?;
                    if tainted.len() == before {
                        break;
                    }
                }
            }
            Stmt::Return(Some(v), _) => check_expr_ct(v, tainted)?,
            Stmt::Return(None, _) => {}
            Stmt::ReturnTuple(vs, _) => {
                for v in vs {
                    check_expr_ct(v, tainted)?;
                }
            }
        }
    }
    Ok(())
}

fn check_fn_constant_time(body: &[Stmt], secret_params: &[String]) -> Result<(), (Span, String)> {
    let mut tainted: HashSet<String> = secret_params.iter().cloned().collect();
    check_block_ct(body, &mut tainted)
}
