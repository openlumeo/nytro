//! Tier-0 Flux Liquid + Difference-Logic (IDL) + Overflow + Anti-Gaming Verifier.
//!
//! Features:
//! - Integer facts from `nytro_checker::int_range`, which finds loop invariants itself: index bounds,
//!   overflow, divisors, termination and postconditions with **0% manual bounds annotations**.
//! - Floating-point facts from `nytro_checker::fp_range` proving `div != 0.0`
//!   (e.g., `sqrt(mean_sq + eps) > 0.0` in RMSNorm, `sum_exp > 0.0` in Softmax).
//! - Spec Anti-Gaming Gate: derives a concrete satisfying integer witness from the shortest-path
//!   potential `-dist[u][0]` and rejects vacuous/contradictory `requires(...)` (`SPEC_VACUOUS`).
//! - Emits BOTH:
//!   1. A machine-checkable `.pyrcert` certificate independently verified by `nytro-checker`.
//!   2. Standard `.smt2` (SMT-LIB2) verification conditions for Tier-1 `cvc5`/Carcara replay.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::io::Write as _;
use std::process::{Command, Stdio};

use nytro_checker::fp_range::{Domain, FnReport, StmtReport};
use nytro_checker::int_range::{Check, MAX_DIM, Vc};
use nytro_checker::sha256::sha256_hex;

use crate::pyvir::{BinOp, ElemTy, Expr, Function, Module, Span, Stmt, Ty, UnaryOp};

const INF: i128 = 1i128 << 100;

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
    /// Optional explicit Higham relative error tolerance from `requires(fp_reassoc_tol(tol))`.
    fp_reassoc_tol: Option<f64>,
    /// Declared 2D row-major buffer shapes: `buf -> (rows_var, cols_var)` from `requires(shape_2d(buf, r, c))`.
    shapes_2d: HashMap<String, (String, String)>,
    /// Optional GPU parallel grid upper-bound var from `requires(gpu_grid(n))`.
    gpu_grid_var: Option<String>,
}

impl FluxEnv {
    fn new() -> Self {
        Self {
            types: HashMap::new(),
            graph: DiffGraph::new(),
            fp_reassoc_tol: None,
            shapes_2d: HashMap::new(),
            gpu_grid_var: None,
        }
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

    // PyVIR that does not parse is rejected by the self-audit below.
    let mut fp_ranges = nytro_checker::fp_range::analyze_pyvir(&pyvir_text).unwrap_or_default();
    for func in &module.functions {
        let mut verifier = FnVerifier::new(func, fp_ranges.remove(&func.name).unwrap_or_default());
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
    /// A name with a second meaning, which the backends cannot represent.
    reused: Option<(Span, String)>,
    req_checks_for_cert: Vec<String>,
    simd_reducible_lines: Vec<usize>,
    /// Float range results, computed by the checker's own analysis.
    fp_ranges: HashMap<*const Stmt, StmtReport>,
    /// `ensures` clauses that no statement checks, with the reason.
    unchecked: Vec<(usize, String)>,
    /// The statement being verified, for lookups in `fp_ranges`.
    current: *const Stmt,
    /// Only types are checked, because the code cannot run or already has an error.
    types_only: bool,
}

const POST_F64_HINT: &str = "NaN satisfies no comparison: exclude it with `requires(finite(x))`, `requires(all_in(buf, lo, hi))` or `isfinite(...)`; note that products, quotients and `exp` can underflow to 0.0";

const POST_INT_HINT: &str = "clamp the value before returning it, or add the missing `requires(...)` or loop `invariant(...)`; an integer clause compares returned values with integer parameters, lengths and constants";

const FP_FINITE_HINT: &str = "bound the inputs (`requires(all_in(buf, lo, hi))`, `requires(x <= c)`, a length limit), widen to f64, clamp the result, or guard it with `isfinite(...)`; `exp(x)` needs `x <= 80.0`";

/// Statements in the pre-order used by `nytro_checker::fp_range`.
fn collect_stmts<'s>(stmts: &'s [Stmt], out: &mut Vec<&'s Stmt>) {
    for s in stmts {
        match s {
            Stmt::Requires(_, _) | Stmt::Ensures(_, _) => continue,
            _ => out.push(s),
        }
        match s {
            Stmt::ForRange { body, .. } | Stmt::While { body, .. } => collect_stmts(body, out),
            Stmt::If { then_body, else_body, .. } => {
                collect_stmts(then_body, out);
                collect_stmts(else_body, out);
            }
            _ => {}
        }
    }
}

impl<'a> FnVerifier<'a> {
    fn new(func: &'a Function, FnReport { stmts: reports, unchecked, reused, .. }: FnReport) -> Self {
        let mut stmts = Vec::new();
        collect_stmts(&func.body, &mut stmts);
        debug_assert!(reports.is_empty() || stmts.len() == reports.len());
        let reused = reused.and_then(|(i, why)| Some((stmts.get(i)?.span(), why)));
        Self {
            fp_ranges: stmts.into_iter().map(|s| s as *const Stmt).zip(reports).collect(),
            unchecked,
            reused,
            current: std::ptr::null(),
            types_only: false,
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
        if let Some((span, why)) = self.reused.take() {
            return Err(self.fail("NAME_REUSED", span, why, None));
        }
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
                Ty::F64 | Ty::F32 | Ty::F16 | Ty::BF16 => {}
                Ty::Slice(_) | Ty::MutSlice(_) => {
                    let len_node = format!("len_{}", p.name);
                    env.graph.add_lower(&len_node, 0);
                    env.graph.add_upper(&len_node, MAX_DIM);
                    let _ = writeln!(&mut self.smt2_buf, "(declare-const {} Int)", len_node);
                    let _ = writeln!(&mut self.smt2_buf, "(assert (>= {} 0))", len_node);
                }
                Ty::Slice2D(_) | Ty::MutSlice2D(_) => {
                    let r_node = format!("rows_{}", p.name);
                    let c_node = format!("cols_{}", p.name);
                    env.graph.add_lower(&r_node, 0);
                    env.graph.add_upper(&r_node, MAX_DIM);
                    env.graph.add_lower(&c_node, 0);
                    env.graph.add_upper(&c_node, MAX_DIM);
                    let _ = writeln!(&mut self.smt2_buf, "(declare-const {} Int)", r_node);
                    let _ = writeln!(&mut self.smt2_buf, "(assert (>= {} 0))", r_node);
                    let _ = writeln!(&mut self.smt2_buf, "(declare-const {} Int)", c_node);
                    let _ = writeln!(&mut self.smt2_buf, "(assert (>= {} 0))", c_node);
                }
                Ty::Slice3D(_) | Ty::MutSlice3D(_) => {
                    for prefix in ["dim0", "dim1", "dim2"] {
                        let d_node = format!("{prefix}_{}", p.name);
                        env.graph.add_lower(&d_node, 0);
                        env.graph.add_upper(&d_node, MAX_DIM);
                        let _ = writeln!(&mut self.smt2_buf, "(declare-const {} Int)", d_node);
                        let _ = writeln!(&mut self.smt2_buf, "(assert (>= {} 0))", d_node);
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
        self.verify_block(&mut env, &self.func.body, false)?;

        // 5. Verify structural `ensures(batch_invariant(out))` postconditions (`RULE BATCH_INVARIANT`)
        self.verify_batch_invariant_ensures()?;
        self.reject_unchecked_ensures()?;

        // 6. Verify side-channel constant-time taint freedom (`RULE CONSTANT_TIME`) for `Secret[...]` params
        self.verify_constant_time()?;

        let _ = writeln!(&mut self.smt2_buf, "(pop 1)");
        Ok(self.rules.clone())
    }

    /// Structural batch-invariance proof (`RULE BATCH_INVARIANT`, SGLang lesson #16):
    /// Proves that row `r` of `out` depends ONLY on row `r` and per-row extents (`cols(...)`),
    /// never on batch size `rows(...)` or any cross-row element `buf[r', c]` with `r' != r`.
    fn verify_batch_invariant_ensures(&mut self) -> Result<(), VerifyError> {
        for (ens, esp) in self.func.ensures.iter().flat_map(|(e, sp)| conjuncts(e).into_iter().map(move |c| (c, sp))) {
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

    /// Every clause is proved at each `return` or write, or as a batch invariant. Reports the first that is not.
    fn reject_unchecked_ensures(&self) -> Result<(), VerifyError> {
        let Some((clause, why)) = self.unchecked.first() else { return Ok(()) };
        let clauses = self.func.ensures.iter().flat_map(|(e, sp)| conjuncts(e).into_iter().map(move |c| (c, *sp)));
        let (text, span) = clauses.clone().nth(*clause).map_or((String::new(), self.func.span), |(c, sp)| (c.format_canonical(), sp));
        Err(self.fail("POSTCONDITION", span, format!("`ensures({text})` is not proved: {why}"), None).with_details(None, Some(POST_INT_HINT.into())))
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
                if name == "isfinite" || matches!(&args[0], Expr::Var(_, _)) {
                    return Ok(());
                }
                Err(self.fail("BAD_SPEC", span, "invalid `finite(var)` syntax", None))
            }
            // Liquid element-bound refinement: `all_in(buf, lo, hi)`
            Expr::Call { name, args, .. } if name == "all_in" && args.len() == 3 => {
                // `f32`/`f64` buffers take float bounds; only the float range analysis uses them.
                if let (Expr::Var(buf, _), Some(lo), Some(hi)) =
                    (&args[0], const_float_expr(&args[1]), const_float_expr(&args[2]))
                {
                    let elem = env.types.get(buf).and_then(|t| t.elem_ty());
                    if matches!(elem, Some(ElemTy::F32 | ElemTy::F64)) {
                        if !(lo <= hi && lo.is_finite() && hi.is_finite()) {
                            return Err(self.fail("SPEC_VACUOUS", span, format!("all_in({buf}, {lo}, {hi}) needs finite bounds with lo <= hi"), None));
                        }
                        return Ok(());
                    }
                    if matches!(elem, Some(ElemTy::F16 | ElemTy::BF16)) {
                        return Err(self.fail("BAD_SPEC", span, format!("`all_in` is not supported on f16/bf16 buffer `{buf}`; use `finite({buf})`"), None));
                    }
                }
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
                    return Ok(());
                }
                Err(self.fail("BAD_SPEC", span, "invalid `all_in(buf, lo, hi)` syntax", None))
            }
            Expr::BinOp { op, lhs, rhs, .. }
                if matches!(op, BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne) =>
            {
                // Comparisons with floats are left to `fp_range`; as integer facts they would be off by one.
                let is_float = |e: &Expr| matches!(e, Expr::Var(v, _) if env.types.get(v).is_some_and(|t| t.is_float()));
                if is_float(lhs) || is_float(rhs) {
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

    fn verify_block(&mut self, env: &mut FluxEnv, stmts: &[Stmt], in_loop: bool) -> Result<(), VerifyError> {
        let outer = self.types_only;
        for stmt in stmts {
            let report = self.fp_ranges.get(&(stmt as *const Stmt));
            // Code that cannot run needs no proof, as in the checker. Code generation still needs its types.
            self.types_only |= report.is_some_and(|r| !r.ints.reachable) && !matches!(stmt, Stmt::Requires(..) | Stmt::Ensures(..));
            let checks = report.filter(|_| !self.types_only).map(|r| r.ints.checks.clone()).unwrap_or_default();
            if let Err(e) = self.verify_ints(&checks, stmt.span()) {
                // A wrong type or an unknown name explains more than what follows from it.
                self.types_only = true;
                let heads: Vec<&Expr> = match stmt {
                    Stmt::ForRange { start, end, .. } => vec![start, end],
                    Stmt::While { cond, invariants, decreases, .. } => invariants.iter().chain([cond]).chain(decreases).collect(),
                    Stmt::If { cond, .. } => vec![cond],
                    _ => {
                        self.verify_stmt(env, stmt, in_loop)?;
                        vec![]
                    }
                };
                for h in heads {
                    self.verify_expr(env, h, stmt.span())?;
                }
                return Err(e);
            }
            self.verify_stmt(env, stmt, in_loop)?;
        }
        self.types_only = outer;
        Ok(())
    }

    /// Turns the integer obligations of one statement into rules, or the first one that is not proved into an error.
    fn verify_ints(&mut self, checks: &[Check], span: Span) -> Result<(), VerifyError> {
        for Check { rule, vc } in checks {
            let failure = match rule {
                Ok(rule) => {
                    self.rules.push(format!("RULE {rule}"));
                    self.write_vc(rule, vc.as_ref(), span);
                    continue;
                }
                Err(f) => f,
            };
            let mut values = failure.values.clone();
            let mut detail = failure.detail.clone();
            if let Some(vc) = vc {
                match (run_z3_check_and_model(vc), &failure.buf) {
                    (Z3Outcome::Unsat, Some(buf)) => {
                        let rule = format!("BOUNDS_SMT {buf} VC_SHA256 {}", sha256_hex(vc.text.as_bytes()));
                        self.rules.push(format!("RULE {rule}"));
                        self.write_vc(&rule, Some(vc), span);
                        continue;
                    }
                    (Z3Outcome::Sat(model), _) if !model.is_empty() => {
                        let shown: Vec<String> = model.iter().map(|(k, v)| format!("{}={v}", humanize_smt_sym(k))).collect();
                        detail = format!("Z3 model: {} ({detail})", shown.join(", "));
                        values = model;
                    }
                    _ => {}
                }
            }
            return Err(self
                .fail(failure.code, span, failure.message.clone(), Some(detail).filter(|d| !d.is_empty()))
                .with_details(Some(values).filter(|v| !v.is_empty()), Some(failure.hint.clone())));
        }
        Ok(())
    }

    fn write_vc(&mut self, rule: &str, vc: Option<&Vc>, span: Span) {
        if let Some(vc) = vc {
            let _ = writeln!(&mut self.smt2_buf, "; VC {rule} at line {}\n(push 1)\n{}(pop 1)", span.line, vc.script());
        }
    }

    fn verify_stmt(&mut self, env: &mut FluxEnv, stmt: &Stmt, in_loop: bool) -> Result<(), VerifyError> {
        let outer = std::mem::replace(&mut self.current, stmt);
        let res = self.verify_stmt_inner(env, stmt, in_loop);
        self.current = outer;
        res
    }

    fn verify_stmt_inner(
        &mut self,
        env: &mut FluxEnv,
        stmt: &Stmt,
        in_loop: bool,
    ) -> Result<(), VerifyError> {
        match stmt {
            Stmt::Requires(_, _) | Stmt::Break(_) | Stmt::Continue(_) => Ok(()),
            Stmt::Ensures(e, span) => Err(self.fail(
                "POSTCONDITION",
                *span,
                format!("`ensures({})` is not proved: it is inside a nested block; move it to the top of the function", e.format_canonical()),
                None,
            )),
            Stmt::LocalArray { name, elem, .. } => {
                env.types.insert(name.clone(), Ty::MutSlice(*elem));
                self.all_var_types.insert(name.clone(), Ty::MutSlice(*elem));
                Ok(())
            }
            Stmt::Let { name, ty, value, span } => {
                let val_ty = self.verify_expr(env, value, *span)?;
                // An assignment without a type keeps the declared one, as in `AugAssign`.
                let resolved_ty = ty.or(self.all_var_types.get(name).copied()).unwrap_or(val_ty);
                if ty.is_none() && resolved_ty.is_int() && val_ty.is_float() {
                    return Err(self
                        .fail("TYPE_MISMATCH", *span, format!("`{name}` is declared as `{resolved_ty}`, but this assigns a `{val_ty}`"), None)
                        .with_details(None, Some(format!("convert the value with `{resolved_ty}(...)`, or use a new name"))));
                }
                env.types.insert(name.clone(), resolved_ty);
                self.all_var_types.insert(name.clone(), resolved_ty);
                Ok(())
            }
            Stmt::AugAssign { name, value, span, .. } => {
                if !env.types.contains_key(name) {
                    return Err(self.fail("UNBOUND_VAR", *span, format!("variable `{name}` not defined"), None));
                }
                self.verify_expr(env, value, *span)?;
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
                self.verify_expr(env, index, *span)?;
                self.verify_expr(env, value, *span)?;
                self.check_ensured_buf_finite(stmt, buf, *span)?;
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
                for e in [row, col, value] {
                    self.verify_expr(env, e, *span)?;
                }
                self.check_ensured_buf_finite(stmt, buf, *span)?;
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
                for e in [i0, i1, i2, value] {
                    self.verify_expr(env, e, *span)?;
                }
                self.check_ensured_buf_finite(stmt, buf, *span)?;
                Ok(())
            }
            Stmt::ForRange { var, start, end, parallel, body, span, .. } => {
                self.verify_expr(env, start, *span)?;
                self.verify_expr(env, end, *span)?;
                let mut body_env = env.clone();
                body_env.types.insert(var.clone(), Ty::I64);
                self.all_var_types.insert(var.clone(), Ty::I64);
                self.verify_block(&mut body_env, body, true)?;
                if self.types_only {
                    return Ok(());
                }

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
                if env.gpu_grid_var.is_some() && !in_loop {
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
                    if let Some((acc_name, sum)) = detect_pure_f64_sum_loop(body, env) {
                        if self.fp_ranges.get(&(sum as *const Stmt)).is_some_and(|r| r.addend_nonneg) {
                            let max_n = self.fp_ranges.get(&(stmt as *const Stmt)).map_or(u64::MAX, |r| r.ints.iterations.clamp(0, u64::MAX as i128) as u64);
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

                Ok(())
            }
            Stmt::While { cond, invariants, decreases, body, span } => {
                for e in invariants.iter().chain([cond]).chain(decreases) {
                    self.verify_expr(env, e, *span)?;
                }
                self.verify_block(&mut env.clone(), body, in_loop)
            }
            Stmt::If { cond, then_body, else_body, span } => {
                self.verify_expr(env, cond, *span)?;
                let (mut then_env, mut else_env) = (env.clone(), env.clone());
                self.verify_block(&mut then_env, then_body, in_loop)?;
                self.verify_block(&mut else_env, else_body, in_loop)?;
                // If only one branch goes on, its variables stay defined, as in the checker.
                let skipped = |b: &[Stmt]| b.first().is_some_and(|s| !matches!(s, Stmt::Break(_) | Stmt::Continue(_)) && self.fp_ranges.get(&(s as *const Stmt)).is_some_and(|r| !r.ints.reachable));
                let ends = |b: &[Stmt]| skipped(b) || block_always_exits(b);
                match (ends(then_body), ends(else_body)) {
                    (true, false) => *env = else_env,
                    (false, true) => *env = then_env,
                    _ => {}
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
                    self.verify_expr(env, expr, *span)?;
                    self.check_ensures(stmt, 0, None)?;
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
                    self.verify_expr(env, expr, *span)?;
                    let target = format!("__pyr_ret_{idx}");
                    self.check_ensures(stmt, idx, Some(&target))?;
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
    ) -> Result<Ty, VerifyError> {
        match expr {
            Expr::Int(..) => Ok(Ty::I64),
            Expr::Float(_, _) => Ok(Ty::F64),
            Expr::Bool(_, _) => Ok(Ty::Bool),
            Expr::Var(name, sp) => {
                env.types.get(name).copied().ok_or_else(|| self.fail("UNBOUND_VAR", *sp, format!("undefined variable `{name}`"), None))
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
                Ok(Ty::I64)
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
                Ok(Ty::I64)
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
                Ok(Ty::I64)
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
                Ok(Ty::I64)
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
                for i in [i0, i1, i2] {
                    self.verify_expr(env, i, *span)?;
                }
                Ok(elem_read_ty(ety))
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
                self.verify_expr(env, row, *span)?;
                self.verify_expr(env, col, *span)?;
                Ok(elem_read_ty(ety))
            }
            Expr::Index { buf, index, span } => {
                let buf_ty = env.types.get(buf).copied().ok_or_else(|| {
                    self.fail("UNBOUND_BUF", *span, format!("unknown buffer `{buf}`"), None)
                })?;
                let ety = buf_ty.elem_ty().ok_or_else(|| {
                    self.fail("NOT_INDEXABLE", *span, format!("`{buf}` is not a Slice"), None)
                })?;
                self.verify_expr(env, index, *span)?;
                Ok(elem_read_ty(ety))
            }
            Expr::UnaryOp { op, expr, span } => {
                let ty = self.verify_expr(env, expr, *span)?;
                Ok(match op {
                    UnaryOp::Neg if ty.is_int() => Ty::I64,
                    UnaryOp::Neg => math_ty(ty),
                    UnaryOp::Not => Ty::Bool,
                })
            }
            Expr::BinOp { op, lhs, rhs, span } => {
                let lt = self.verify_expr(env, lhs, *span)?;
                let rt = self.verify_expr(env, rhs, *span)?;
                if matches!(
                    op,
                    BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne | BinOp::And | BinOp::Or
                ) {
                    return Ok(Ty::Bool);
                }
                if lt.is_float() || rt.is_float() {
                    let res_ty = crate::pyvir::float_binop_ty(lt, rt, lhs, rhs);
                    if *op == BinOp::Div && !self.types_only {
                        let sign = self.domain(|r| &r.divisors).or_else(|d| {
                            // The offending divisor may be another one of this statement, outside a bad `sqrt`.
                            self.check_sqrt(*span)?;
                            self.check_log(*span)?;
                            Err(self.fail("DIV_BY_ZERO", *span, format!("floating-point divisor `{d}` not proved strictly non-zero"), Some(format!("{d} = 0.0")))
                                .with_details(Some(vec![(d.clone(), "0.0".into())]), Some(format!("add `requires({d} > 0.0)`"))))
                        })?;
                        self.rules.push(format!("RULE DIV_NONZERO_F64 SIGN {sign}"));
                    }
                    return Ok(res_ty);
                }

                Ok(if lt == Ty::U64 || rt == Ty::U64 { Ty::U64 } else { Ty::I64 })
            }
            Expr::Call { name, args, span } => {
                let tys = args.iter().map(|a| self.verify_expr(env, a, *span)).collect::<Result<Vec<_>, _>>()?;
                match (name.as_str(), &tys[..]) {
                    ("exp" | "tanh" | "sin" | "cos", &[at]) => Ok(math_ty(at)),
                    ("sqrt", &[at]) => {
                        if !self.types_only {
                            self.check_sqrt(*span)?;
                        }
                        Ok(math_ty(at))
                    }
                    ("log", &[at]) => {
                        if !self.types_only {
                            let sign = self.check_log(*span)?;
                            self.rules.push(format!("RULE LOG_DOMAIN_F64 SIGN {sign}"));
                        }
                        Ok(math_ty(at))
                    }
                    ("abs", &[t]) => Ok(if t.is_float() { math_ty(t) } else { Ty::I64 }),
                    ("isfinite" | "isnan" | "isinf", &[t]) => {
                        if !t.is_float() {
                            return Err(self.fail("TYPE_ERROR", *span, format!("`{name}(...)` requires a floating-point argument, got `{t}`"), None));
                        }
                        Ok(Ty::Bool)
                    }
                    ("f32" | "u32_to_f32" | "fp8_e4m3_to_f32", [_]) => Ok(Ty::F32),
                    ("f64" | "float", [_]) => Ok(Ty::F64),
                    ("f16", [_]) => Ok(Ty::F16),
                    ("bf16", [_]) => Ok(Ty::BF16),
                    ("i64" | "int" | "u32" | "popcount" | "ctz", [_]) | ("ushr", [_, _]) => Ok(Ty::I64),
                    ("i32", [_]) => Ok(Ty::I32),
                    ("i16", [_]) => Ok(Ty::I16),
                    ("i8", [_]) => Ok(Ty::I8),
                    ("u64", [_]) => Ok(Ty::U64),
                    ("f32_to_u32", [_]) => Ok(Ty::U32),
                    ("u16", [_]) => Ok(Ty::U16),
                    ("u8", [_]) => Ok(Ty::U8),
                    ("bitrev", [_, _]) => match const_int_expr(&args[1]) {
                        Some(1..=16) => Ok(Ty::I64),
                        Some(nb) => Err(self.fail("SHIFT_OVERFLOW", *span, format!("bitrev nbits={nb} outside 1..=16"), Some(format!("nbits = {nb}")))),
                        None => Err(self.fail("BAD_SPEC", *span, "bitrev(x, nbits) requires compile-time integer nbits in 1..=16", None)),
                    },
                    ("min" | "max", &[lt, rt]) => Ok(if lt.is_float() || rt.is_float() { crate::pyvir::float_binop_ty(lt, rt, &args[0], &args[1]) } else { Ty::I64 }),
                    _ => Err(self.fail(
                        "UNKNOWN_CALL",
                        *span,
                        format!("unsupported builtin call `{name}`"),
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

    fn check_ensured_buf_finite(
        &mut self,
        stmt: &Stmt,
        buf: &str,
        span: Span,
    ) -> Result<(), VerifyError> {
        let needs_finite = self.func.ensures.iter().flat_map(|(e, _)| conjuncts(e)).any(|ens| {
            matches!(
                ens,
                Expr::Call { name, args, .. }
                    if name == "finite"
                        && args.len() == 1
                        && matches!(&args[0], Expr::Var(v, _) if v == buf)
            )
        });
        if !needs_finite || self.types_only {
            return Ok(());
        }
        if let Some(why) = self.non_finite(stmt, 0) {
            return Err(self
                .fail(
                    "FP_NON_FINITE",
                    span,
                    format!("write to `{buf}` not proved finite for `ensures(finite({buf}))`: {why}"),
                    Some(format!("{buf}[...] = NaN or Inf")),
                )
                .with_details(Some(vec![(buf.to_string(), "NaN/Inf".into())]), Some(FP_FINITE_HINT.into())));
        }
        self.push_fp_finite_rule();
        Ok(())
    }

    /// Why value `idx` written or returned by `stmt` is not proved finite (`None` if it is).
    fn non_finite(&self, stmt: &Stmt, idx: usize) -> Option<String> {
        let report = self.fp_ranges.get(&(stmt as *const Stmt))?;
        report.non_finite.iter().find(|(i, _)| *i == idx).map(|(_, why)| why.clone())
    }

    /// The sign witness for the operands that `pick` selects in the current statement, or the operand without one.
    fn domain(&self, pick: impl Fn(&StmtReport) -> &Domain) -> Domain {
        self.fp_ranges.get(&self.current).map(pick).cloned().unwrap_or_else(|| Err("?".into()))
    }

    fn check_sqrt(&self, span: Span) -> Result<&'static str, VerifyError> {
        self.domain(|r| &r.sqrt_args).map_err(|a| {
            self.fail("SQRT_DOMAIN", span, format!("argument `{a}` to `sqrt(...)` not proved non-negative"), Some(format!("{a} = -1.0")))
                .with_details(Some(vec![(a.clone(), "-1.0".into())]), Some(format!("add `requires({a} > 0.0)` or `requires({a} >= 0.0)`")))
        })
    }

    fn check_log(&self, span: Span) -> Result<&'static str, VerifyError> {
        self.domain(|r| &r.log_args).map_err(|a| {
            self.fail("LOG_DOMAIN", span, format!("argument `{a}` to `log(...)` not proved strictly positive (> 0.0)"), Some(format!("{a} = 0.0 (log(0) -> -inf)")))
                .with_details(Some(vec![(a.clone(), "0.0".into())]), Some(format!("add `requires({a} > 0.0)`")))
        })
    }

    fn push_fp_finite_rule(&mut self) {
        let is_source = |e: &Expr| matches!(e, Expr::Call { name, .. } if name == "finite" || name == "all_in");
        let n = self.func.requires.iter().filter(|(e, _)| is_source(e)).count();
        self.rules.push(format!("RULE FP_FINITE SOURCES {n}"));
    }

    fn check_ensures(
        &mut self,
        stmt: &Stmt,
        value: usize,
        target_var: Option<&str>,
    ) -> Result<(), VerifyError> {
        if self.types_only {
            return Ok(());
        }
        let matches_target = |v: &str| match target_var {
            None => v == "result" || v == "ret",
            Some(t) => v == t,
        };
        let non_finite = self.non_finite(stmt, value);
        let posts = self.fp_ranges.get(&(stmt as *const Stmt)).map(|r| r.posts.clone()).unwrap_or_default();
        let clauses = self.func.ensures.iter().flat_map(|(e, sp)| conjuncts(e).into_iter().map(move |c| (c, sp)));
        for (clause, (ens, esp)) in clauses.enumerate() {
            if let Expr::Call { name, args, .. } = ens {
                if name == "finite"
                    && args.len() == 1
                    && matches!(&args[0], Expr::Var(v, _) if matches_target(v))
                {
                    if let Some(why) = &non_finite {
                        return Err(self
                            .fail(
                                "FP_NON_FINITE",
                                *esp,
                                format!("return expression not proved finite for `ensures({})`: {why}", ens.format_canonical()),
                                Some("return = NaN or Inf".into()),
                            )
                            .with_details(
                                Some(vec![("result".into(), "NaN/Inf".into())]),
                                Some(FP_FINITE_HINT.into()),
                            ));
                    }
                    self.push_fp_finite_rule();
                    continue;
                }
            }
            if let Some(post) = posts.iter().find(|p| p.clause == clause && p.value == value) {
                match &post.witness {
                    Ok(w) => self.rules.push(format!("RULE {} {w}", post.rule)),
                    Err(why) => {
                        let hint = if post.rule == "POST_INT" { POST_INT_HINT } else { POST_F64_HINT };
                        return Err(self
                            .fail("POSTCONDITION", *esp, format!("`ensures({})` is not proved: {why}", ens.format_canonical()), None)
                            .with_details(None, Some(hint.into())));
                    }
                }
            }
        }
        Ok(())
    }
}

/// Result type of `exp`, `sqrt` and the like.
fn math_ty(arg: Ty) -> Ty {
    if matches!(arg, Ty::F32 | Ty::F16 | Ty::BF16) { Ty::F32 } else { Ty::F64 }
}

/// The parts of `a and b and ...`, left to right, as in `nytro_checker::fp_range`.
fn conjuncts(e: &Expr) -> Vec<&Expr> {
    match e {
        Expr::BinOp { op: BinOp::And, lhs, rhs, .. } => [conjuncts(lhs), conjuncts(rhs)].concat(),
        _ => vec![e],
    }
}

fn elem_read_ty(ety: ElemTy) -> Ty {
    match ety {
        ElemTy::F64 => Ty::F64,
        ElemTy::F32 => Ty::F32,
        ElemTy::F16 => Ty::F16,
        ElemTy::BF16 => Ty::BF16,
        ElemTy::Bool => Ty::Bool,
        ElemTy::I8 => Ty::I8,
        ElemTy::U8 => Ty::U8,
        ElemTy::I16 => Ty::I16,
        ElemTy::U16 => Ty::U16,
        ElemTy::I32 => Ty::I32,
        ElemTy::U32 => Ty::U32,
        ElemTy::I64 => Ty::I64,
        ElemTy::U64 => Ty::U64,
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
) -> Option<(&'a str, &'a Stmt)> {
    let last = body.last()?;
    let Stmt::AugAssign {
        name: acc,
        op: BinOp::Add,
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
    Some((acc.as_str(), last))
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

/// Runs Z3 on `vc`.
/// - If `unsat`, returns `Z3Outcome::Unsat` immediately.
/// - If `sat`, queries `(get-value (...))` for its terms in the SAME Z3 session
///   and extracts exact concrete `(symbol, integer_value)` counterexample assignments!
fn run_z3_check_and_model(vc: &Vc) -> Z3Outcome {
    let Some(z3) = find_z3_bin() else {
        return Z3Outcome::Unknown;
    };
    let mut query = vc.script();
    let eval_labels: Vec<String> = vc.terms.iter().map(|(label, _)| label.clone()).collect();
    if !vc.terms.is_empty() {
        let _ = writeln!(&mut query, "(get-value ({}))", vc.terms.iter().map(|t| t.1.as_str()).collect::<Vec<_>>().join(" "));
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
