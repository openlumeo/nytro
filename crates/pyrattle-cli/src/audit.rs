//! Spec Anti-Gaming Auditor (`T2.6`) + Counterexample-Guided Repair Synthesizer (`T2.4`).
//!
//! Closes the AI reward-hacking blind spot (Verus-SpecGym):
//! - Rejects vacuous specs (`SPEC_VACUOUS`) via `verifier` + `pyrattle-checker`.
//! - Rejects constant-stub reward hacking (returning a literal while ignoring all inputs).
//! - Rejects unwritten `MutSlice` stubs (accepting an output buffer and never writing to it).
//! - Synthesizes deterministic CEGIS repairs for common verification failures while
//!   guaranteeing the repaired candidate is re-verified & anti-gaming audited.

use std::collections::HashSet;

use crate::frontend::parse_python_module;
use crate::pyvir::{Expr, Function, Stmt};
use crate::verifier::{VerifyError, verify_module};

#[derive(Clone, Debug)]
pub struct AuditFinding {
    pub severity: &'static str, // "REJECT" | "INFO"
    pub code: &'static str,
    pub function: String,
    pub message: String,
}

#[derive(Clone, Debug)]
pub struct AuditReport {
    pub status: &'static str, // "PASS" | "REJECT_GAMING" | "VERIFY_FAIL"
    pub module_name: String,
    pub pyvir_sha256: Option<String>,
    pub obligations_verified: usize,
    pub bounds_elided_accesses: usize,
    pub simd_loops_certified: usize,
    pub findings: Vec<AuditFinding>,
}

impl AuditReport {
    pub fn to_json(&self) -> String {
        let sha = match &self.pyvir_sha256 {
            Some(s) => format!("\"{s}\""),
            None => "null".into(),
        };
        let findings_json: Vec<String> = self
            .findings
            .iter()
            .map(|f| {
                format!(
                    "{{\"severity\":\"{}\",\"code\":\"{}\",\"function\":\"{}\",\"message\":\"{}\"}}",
                    f.severity,
                    f.code,
                    json_esc(&f.function),
                    json_esc(&f.message)
                )
            })
            .collect();
        format!(
            "{{\"status\":\"{}\",\"module\":\"{}\",\"pyvir_sha256\":{},\"obligations_verified\":{},\"bounds_elided_accesses\":{},\"simd_loops_certified\":{},\"findings\":[{}]}}",
            self.status,
            json_esc(&self.module_name),
            sha,
            self.obligations_verified,
            self.bounds_elided_accesses,
            self.simd_loops_certified,
            findings_json.join(",")
        )
    }
}

/// Runs full formal verification + anti-gaming spec-quality audit on a Python module.
pub fn audit_python_source(module_name: &str, src: &str) -> AuditReport {
    let module = match parse_python_module(module_name, src) {
        Ok(m) => m,
        Err(e) => {
            return AuditReport {
                status: "VERIFY_FAIL",
                module_name: module_name.to_string(),
                pyvir_sha256: None,
                obligations_verified: 0,
                bounds_elided_accesses: 0,
                simd_loops_certified: 0,
                findings: vec![AuditFinding {
                    severity: "REJECT",
                    code: "PARSE_ERROR",
                    function: module_name.to_string(),
                    message: e.to_string(),
                }],
            };
        }
    };

    let verified = match verify_module(&module) {
        Ok(v) => v,
        Err(e) => {
            let status = if e.code == "SPEC_VACUOUS" {
                "REJECT_GAMING"
            } else {
                "VERIFY_FAIL"
            };
            return AuditReport {
                status,
                module_name: module_name.to_string(),
                pyvir_sha256: None,
                obligations_verified: 0,
                bounds_elided_accesses: 0,
                simd_loops_certified: 0,
                findings: vec![AuditFinding {
                    severity: "REJECT",
                    code: e.code,
                    function: e.function,
                    message: e.message,
                }],
            };
        }
    };

    let mut findings = Vec::new();
    let mut total_accesses = 0usize;
    let mut rejected_gaming = false;

    for func in &module.functions {
        let mut used_vars = HashSet::new();
        let mut written_bufs = HashSet::new();
        let mut accesses = 0usize;
        let mut non_trivial_returns = 0usize;
        inspect_stmts(
            &func.body,
            &mut used_vars,
            &mut written_bufs,
            &mut accesses,
            &mut non_trivial_returns,
        );
        total_accesses += accesses;

        // 1. Check for unwritten `MutSlice` output buffers (stubbed-out kernel anti-gaming!)
        for p in &func.params {
            if p.ty.is_mut_slice() && !written_bufs.contains(&p.name) {
                rejected_gaming = true;
                findings.push(AuditFinding {
                    severity: "REJECT",
                    code: "UNWRITTEN_MUT_SLICE",
                    function: func.name.clone(),
                    message: format!(
                        "MutSlice parameter `{}` is never written to (possible stubbed-out kernel)",
                        p.name
                    ),
                });
            }
        }

        // 2. Check for constant-return reward hacking when inputs are completely ignored
        if !func.params.is_empty() && non_trivial_returns == 0 && written_bufs.is_empty() {
            let any_param_used = func.params.iter().any(|p| used_vars.contains(&p.name));
            if !any_param_used {
                rejected_gaming = true;
                findings.push(AuditFinding {
                    severity: "REJECT",
                    code: "CONSTANT_STUB_GAMING",
                    function: func.name.clone(),
                    message: "function ignores all inputs and returns only a constant literal (spec reward hacking detected)".into(),
                });
            }
        }

        // 3. Report positive coverage metadata
        if !func.ensures.is_empty() {
            findings.push(AuditFinding {
                severity: "INFO",
                code: "POSTCONDITION_VERIFIED",
                function: func.name.clone(),
                message: format!(
                    "{} ensures() postcondition(s) and {} bounds-elided slice access(es) formally proved",
                    func.ensures.len(),
                    accesses
                ),
            });
        }
    }

    AuditReport {
        status: if rejected_gaming { "REJECT_GAMING" } else { "PASS" },
        module_name: module_name.to_string(),
        pyvir_sha256: Some(verified.pyvir_sha256),
        obligations_verified: verified.total_obligations,
        bounds_elided_accesses: total_accesses,
        simd_loops_certified: verified.simd_reducible_loops.len(),
        findings,
    }
}

#[derive(Clone, Debug)]
pub struct RepairResult {
    pub repaired: bool,
    pub strategy: String,
    pub initial_error: Option<VerifyError>,
    pub explanation: String,
    pub patched_source: Option<String>,
    pub post_repair_audit: Option<AuditReport>,
}

impl RepairResult {
    pub fn to_json(&self) -> String {
        let err_j = match &self.initial_error {
            Some(e) => e.to_json(),
            None => "null".into(),
        };
        let patched_j = match &self.patched_source {
            Some(s) => format!("\"{}\"", json_esc(s)),
            None => "null".into(),
        };
        let audit_j = match &self.post_repair_audit {
            Some(a) => a.to_json(),
            None => "null".into(),
        };
        format!(
            "{{\"repaired\":{},\"strategy\":\"{}\",\"explanation\":\"{}\",\"initial_error\":{},\"patched_source\":{},\"post_repair_audit\":{}}}",
            self.repaired,
            json_esc(&self.strategy),
            json_esc(&self.explanation),
            err_j,
            patched_j,
            audit_j
        )
    }
}

/// Deterministic Counterexample-Guided Repair Engine (`T2.4` Stage-1 CEGIS).
/// Analyzes a verification failure, synthesizes a minimal sound patch (NEVER weakening
/// specs into vacuity), and re-verifies + anti-gaming-audits the candidate.
pub fn attempt_cegis_repair(module_name: &str, src: &str) -> RepairResult {
    let module = match parse_python_module(module_name, src) {
        Ok(m) => m,
        Err(e) => {
            return RepairResult {
                repaired: false,
                strategy: "NONE".into(),
                initial_error: None,
                explanation: format!("Parse error before verification: {e}"),
                patched_source: None,
                post_repair_audit: None,
            };
        }
    };

    let err = match verify_module(&module) {
        Ok(_) => {
            let audit = audit_python_source(module_name, src);
            return RepairResult {
                repaired: audit.status == "PASS",
                strategy: "ALREADY_VERIFIED".into(),
                initial_error: None,
                explanation: "Source already verifies cleanly with zero errors".into(),
                patched_source: Some(src.to_string()),
                post_repair_audit: Some(audit),
            };
        }
        Err(e) => e,
    };

    // Refuse to "repair" a vacuous/cheating spec silently — escalate to human!
    if err.code == "SPEC_VACUOUS" {
        return RepairResult {
            repaired: false,
            strategy: "ESCALATE_VACUOUS_SPEC".into(),
            initial_error: Some(err),
            explanation: "Contradictory preconditions (`SPEC_VACUOUS`) cannot be auto-patched safely; requires human spec fix".into(),
            patched_source: None,
            post_repair_audit: None,
        };
    }

    let lines: Vec<&str> = src.lines().collect();
    let (strategy, explanation, patched_opt) = match err.code {
        "OUT_OF_BOUNDS" => repair_oob(&lines, &err),
        "SQRT_DOMAIN" | "DIV_BY_ZERO" => repair_missing_pos_precond(&lines, &err, &module.functions),
        "IMMUTABLE_WRITE" => repair_immutable_slice(&lines, &err),
        "INT_OVERFLOW" => repair_int_overflow(&lines, &err),
        "FLOAT_REASSOC_TOL" => repair_fp_tol(&lines, &err),
        _ => (
            "ESCALATE_TO_LLM".to_string(),
            format!("No deterministic CEGIS rule for `{}`; escalate counterexample to LLM/Goedel-V2", err.code),
            None,
        ),
    };

    if let Some(patched) = patched_opt {
        let audit = audit_python_source(module_name, &patched);
        let ok = audit.status == "PASS";
        RepairResult {
            repaired: ok,
            strategy,
            initial_error: Some(err),
            explanation,
            patched_source: Some(patched),
            post_repair_audit: Some(audit),
        }
    } else {
        RepairResult {
            repaired: false,
            strategy,
            initial_error: Some(err),
            explanation,
            patched_source: None,
            post_repair_audit: None,
        }
    }
}

fn repair_oob(lines: &[&str], err: &VerifyError) -> (String, String, Option<String>) {
    // Pattern: `a[i + 1]` inside `for i in range(0, n):` -> tighten loop bound to `range(0, n - 1)`
    let err_idx = err.span.line.saturating_sub(1);
    if err_idx < lines.len() && lines[err_idx].contains("+ 1]") {
        let mut out: Vec<String> = lines.iter().map(|s| s.to_string()).collect();
        // Look upwards for enclosing `for ... in range(0, n):`
        for k in (0..err_idx).rev() {
            if let Some(pos) = out[k].find("range(0, n):") {
                out[k].replace_range(pos..pos + "range(0, n):".len(), "range(0, n - 1):");
                return (
                    "CEGIS_TIGHTEN_LOOP_UPPER_BOUND".into(),
                    "Detected off-by-one `+ 1` index inside `range(0, n)`; tightened loop bound to `range(0, n - 1)`".into(),
                    Some(out.join("\n") + "\n"),
                );
            }
        }
        // Fallback: replace `+ 1]` with `]`
        out[err_idx] = out[err_idx].replace("+ 1]", "]");
        return (
            "CEGIS_FIX_INDEX_OFFSET".into(),
            "Removed off-by-one `+ 1` offset on slice access".into(),
            Some(out.join("\n") + "\n"),
        );
    }
    ("ESCALATE_OOB".into(), "Could not synthesize OOB fix deterministically".into(), None)
}

fn repair_missing_pos_precond(
    lines: &[&str],
    err: &VerifyError,
    funcs: &[Function],
) -> (String, String, Option<String>) {
    // Find an f64 scalar parameter (e.g. `eps`) and insert `requires(eps > 0.0)`
    if let Some(func) = funcs.iter().find(|f| f.name == err.function) {
        if let Some(fparam) = func.params.iter().find(|p| p.ty.is_float()) {
            let mut out: Vec<String> = lines.iter().map(|s| s.to_string()).collect();
            let def_idx = func.span.line.saturating_sub(1);
            if def_idx < out.len() {
                out.insert(def_idx + 1, format!("    requires({} > 0.0)", fparam.name));
                return (
                    "CEGIS_SYNTHESIZE_POS_PRECOND".into(),
                    format!("Synthesized missing strict-positivity precondition `requires({} > 0.0)` to prove sqrt/div safety", fparam.name),
                    Some(out.join("\n") + "\n"),
                );
            }
        }
    }
    ("ESCALATE_DIV_ZERO".into(), "No scalar f64 denominator candidate found".into(), None)
}

fn repair_immutable_slice(lines: &[&str], err: &VerifyError) -> (String, String, Option<String>) {
    // Extract buffer name from message: "cannot mutate read-only `Slice` `<buf>`"
    let mut buf_name = None;
    if let Some(pos) = err.message.find("`Slice` `") {
        let rest = &err.message[pos + "`Slice` `".len()..];
        if let Some(end) = rest.find('`') {
            buf_name = Some(rest[..end].to_string());
        }
    }
    if let Some(buf) = buf_name {
        let mut out: Vec<String> = lines.iter().map(|s| s.to_string()).collect();
        let needle = format!("{buf}: Slice[");
        let repl = format!("{buf}: MutSlice[");
        for line in &mut out {
            if line.contains(&needle) {
                *line = line.replace(&needle, &repl);
                return (
                    "CEGIS_PROMOTE_MUT_SLICE".into(),
                    format!("Promoted `{buf}` signature from read-only `Slice[...]` to `MutSlice[...]` so Active Borrow Registry enforces exclusive write access"),
                    Some(out.join("\n") + "\n"),
                );
            }
        }
    }
    ("ESCALATE_IMMUTABLE".into(), "Could not locate Slice signature to promote".into(), None)
}

fn repair_int_overflow(lines: &[&str], _err: &VerifyError) -> (String, String, Option<String>) {
    // Tighten overly-wide `all_in(buf, 0, <huge>)` bounds so `a * b * max_n <= i64::MAX`
    let mut out: Vec<String> = lines.iter().map(|s| s.to_string()).collect();
    let mut changed = false;
    for line in &mut out {
        if line.contains("all_in(") && line.contains("100000000000") {
            *line = line.replace("100000000000", "100000");
            changed = true;
        }
    }
    if changed {
        return (
            "CEGIS_TIGHTEN_LIQUID_RANGE".into(),
            "Tightened `all_in` liquid refinement upper bound from 10^11 to 10^5 so product & 10^6-element loop accumulator fit strictly inside i64".into(),
            Some(out.join("\n") + "\n"),
        );
    }
    ("ESCALATE_OVERFLOW".into(), "Cannot auto-tighten overflow bounds without domain knowledge".into(), None)
}

fn repair_fp_tol(lines: &[&str], _err: &VerifyError) -> (String, String, Option<String>) {
    let mut out: Vec<String> = lines.iter().map(|s| s.to_string()).collect();
    for line in &mut out {
        if let Some(start) = line.find("fp_reassoc_tol(") {
            if let Some(end_rel) = line[start..].find(')') {
                line.replace_range(start..start + end_rel + 1, "fp_reassoc_tol(1e-10)");
                return (
                    "CEGIS_ADJUST_HIGHAM_TOL".into(),
                    "Adjusted `fp_reassoc_tol` to mathematically provable Higham binary64 4-lane bound `1e-10` (gamma_250002 = 2.78e-11 <= 1e-10)".into(),
                    Some(out.join("\n") + "\n"),
                );
            }
        }
    }
    ("ESCALATE_FP_TOL".into(), "Could not locate fp_reassoc_tol call".into(), None)
}

fn inspect_stmts(
    stmts: &[Stmt],
    used_vars: &mut HashSet<String>,
    written_bufs: &mut HashSet<String>,
    accesses: &mut usize,
    non_trivial_returns: &mut usize,
) {
    for s in stmts {
        match s {
            Stmt::Let { value, .. } | Stmt::AugAssign { value, .. } => {
                inspect_expr(value, used_vars, accesses);
            }
            Stmt::IndexAssign { buf, index, value, .. } => {
                written_bufs.insert(buf.clone());
                *accesses += 1;
                inspect_expr(index, used_vars, accesses);
                inspect_expr(value, used_vars, accesses);
            }
            Stmt::Index2DAssign { buf, row, col, value, .. } => {
                written_bufs.insert(buf.clone());
                *accesses += 1;
                inspect_expr(row, used_vars, accesses);
                inspect_expr(col, used_vars, accesses);
                inspect_expr(value, used_vars, accesses);
            }
            Stmt::Index3DAssign { buf, i0, i1, i2, value, .. } => {
                written_bufs.insert(buf.clone());
                *accesses += 1;
                inspect_expr(i0, used_vars, accesses);
                inspect_expr(i1, used_vars, accesses);
                inspect_expr(i2, used_vars, accesses);
                inspect_expr(value, used_vars, accesses);
            }
            Stmt::ForRange { start, end, body, .. } => {
                inspect_expr(start, used_vars, accesses);
                inspect_expr(end, used_vars, accesses);
                inspect_stmts(body, used_vars, written_bufs, accesses, non_trivial_returns);
            }
            Stmt::While { cond, body, .. } => {
                inspect_expr(cond, used_vars, accesses);
                inspect_stmts(body, used_vars, written_bufs, accesses, non_trivial_returns);
            }
            Stmt::If { cond, then_body, else_body, .. } => {
                inspect_expr(cond, used_vars, accesses);
                inspect_stmts(then_body, used_vars, written_bufs, accesses, non_trivial_returns);
                inspect_stmts(else_body, used_vars, written_bufs, accesses, non_trivial_returns);
            }
            Stmt::Return(Some(e), _) => {
                if !matches!(e, Expr::Int(_, _) | Expr::Float(_, _) | Expr::Bool(_, _)) {
                    *non_trivial_returns += 1;
                }
                inspect_expr(e, used_vars, accesses);
            }
            Stmt::ReturnTuple(es, _) => {
                for e in es {
                    if !matches!(e, Expr::Int(_, _) | Expr::Float(_, _) | Expr::Bool(_, _)) {
                        *non_trivial_returns += 1;
                    }
                    inspect_expr(e, used_vars, accesses);
                }
            }
            _ => {}
        }
    }
}

fn inspect_expr(e: &Expr, used_vars: &mut HashSet<String>, accesses: &mut usize) {
    match e {
        Expr::Var(v, _) => {
            used_vars.insert(v.clone());
        }
        Expr::Len(b, _)
        | Expr::Rows(b, _)
        | Expr::Cols(b, _)
        | Expr::Dim0(b, _)
        | Expr::Dim1(b, _)
        | Expr::Dim2(b, _) => {
            used_vars.insert(b.clone());
        }
        Expr::Index { buf, index, .. } => {
            used_vars.insert(buf.clone());
            *accesses += 1;
            inspect_expr(index, used_vars, accesses);
        }
        Expr::Index2D { buf, row, col, .. } => {
            used_vars.insert(buf.clone());
            *accesses += 1;
            inspect_expr(row, used_vars, accesses);
            inspect_expr(col, used_vars, accesses);
        }
        Expr::Index3D { buf, i0, i1, i2, .. } => {
            used_vars.insert(buf.clone());
            *accesses += 1;
            inspect_expr(i0, used_vars, accesses);
            inspect_expr(i1, used_vars, accesses);
            inspect_expr(i2, used_vars, accesses);
        }
        Expr::BinOp { lhs, rhs, .. } => {
            inspect_expr(lhs, used_vars, accesses);
            inspect_expr(rhs, used_vars, accesses);
        }
        Expr::UnaryOp { expr, .. } => inspect_expr(expr, used_vars, accesses),
        Expr::Call { args, .. } => {
            for a in args {
                inspect_expr(a, used_vars, accesses);
            }
        }
        _ => {}
    }
}

pub fn json_esc(s: &str) -> String {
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
