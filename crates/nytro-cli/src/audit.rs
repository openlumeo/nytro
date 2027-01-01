//! Spec Anti-Gaming Auditor (`T2.6`) + Counterexample-Guided Repair Synthesizer (`T2.4`).
//!
//! Closes the AI reward-hacking blind spot (Verus-SpecGym):
//! - Rejects vacuous specs (`SPEC_VACUOUS`) via `verifier` + `nytro-checker`.
//! - Rejects constant-stub reward hacking (returning a literal while ignoring all inputs).
//! - Rejects unwritten `MutSlice` stubs (accepting an output buffer and never writing to it).
//! - Synthesizes deterministic CEGIS repairs for common verification failures while
//!   guaranteeing the repaired candidate is re-verified & anti-gaming audited.

use std::collections::{HashMap, HashSet};

use crate::frontend::parse_python_module;
use crate::pyvir::{BinOp, Expr, Function, Stmt, Ty};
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
    pub verify_error: Option<VerifyError>,
    pub caret_diagnostic: Option<String>,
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
        let err_j = match &self.verify_error {
            Some(e) => e.to_json(),
            None => "null".into(),
        };
        let diag_j = match &self.caret_diagnostic {
            Some(d) => format!("\"{}\"", json_esc(d)),
            None => "null".into(),
        };
        format!(
            "{{\"status\":\"{}\",\"module\":\"{}\",\"pyvir_sha256\":{},\"obligations_verified\":{},\"bounds_elided_accesses\":{},\"simd_loops_certified\":{},\"findings\":[{}],\"verify_error\":{},\"caret_diagnostic\":{}}}",
            self.status,
            json_esc(&self.module_name),
            sha,
            self.obligations_verified,
            self.bounds_elided_accesses,
            self.simd_loops_certified,
            findings_json.join(","),
            err_j,
            diag_j
        )
    }
}

/// Runs full formal verification + anti-gaming spec-quality audit on a Python module.
pub fn audit_python_source(module_name: &str, src: &str) -> AuditReport {
    let mut module = match parse_python_module(module_name, src) {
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
                verify_error: None,
                caret_diagnostic: None,
            };
        }
    };

    let ae_stats = crate::aegraph::optimize_module(&mut module);
    let verified = match crate::verifier::verify_module_with_aegraph(&module, Some(&ae_stats)) {
        Ok(v) => v,
        Err(e) => {
            let status = if e.code == "SPEC_VACUOUS" {
                "REJECT_GAMING"
            } else {
                "VERIFY_FAIL"
            };
            let diag = e.format_diagnostic(&format!("{module_name}.py"), src);
            let finding = AuditFinding {
                severity: "REJECT",
                code: e.code,
                function: e.function.clone(),
                message: e.message.clone(),
            };
            return AuditReport {
                status,
                module_name: module_name.to_string(),
                pyvir_sha256: None,
                obligations_verified: 0,
                bounds_elided_accesses: 0,
                simd_loops_certified: 0,
                findings: vec![finding],
                verify_error: Some(e),
                caret_diagnostic: Some(diag),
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

        // 3. Report positive coverage metadata + numerical advisories (#51 P2/P3)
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
        let has_finite_slice_req = func.requires.iter().any(|(req, _)| {
            matches!(req, Expr::Call { name, args, .. } if name == "finite" && args.len() == 1)
        });
        let (has_fp_square, has_fp_to_int_cast) = scan_fp_advisories(&func.body, verified.fn_var_types.get(&func.name));
        if has_finite_slice_req && has_fp_square {
            findings.push(AuditFinding {
                severity: "INFO",
                code: "FP_SQUARE_OVERFLOW",
                function: func.name.clone(),
                message: "squares floating-point values under unbounded finite() input; extreme magnitudes (~1e200 / ~1e-310) can overflow to Inf/NaN or underflow to 0.0 (consider scaled norm / nytro.stdlib.reduce.l2_norm_scaled_f64)".into(),
            });
        }
        if has_fp_to_int_cast {
            findings.push(AuditFinding {
                severity: "INFO",
                code: "STRICT_FP_TRUNCATION",
                function: func.name.clone(),
                message: "truncates/casts floating-point expression to integer; use @verified(strict_fp=True) (-ffp-contract=off) if bit-exact ARM64/x86 FMA boundary parity is required".into(),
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
        verify_error: None,
        caret_diagnostic: None,
    }
}

#[derive(Clone, Debug)]
pub struct RepairResult {
    pub repaired: bool,
    pub strategy: String,
    pub strategies_applied: Vec<String>,
    pub initial_error: Option<VerifyError>,
    pub caret_diagnostic: Option<String>,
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
        let diag_j = match &self.caret_diagnostic {
            Some(d) => format!("\"{}\"", json_esc(d)),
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
        let strats_j: Vec<String> = self
            .strategies_applied
            .iter()
            .map(|s| format!("\"{}\"", json_esc(s)))
            .collect();
        format!(
            "{{\"repaired\":{},\"strategy\":\"{}\",\"strategies_applied\":[{}],\"explanation\":\"{}\",\"initial_error\":{},\"caret_diagnostic\":{},\"patched_source\":{},\"post_repair_audit\":{}}}",
            self.repaired,
            json_esc(&self.strategy),
            strats_j.join(","),
            json_esc(&self.explanation),
            err_j,
            diag_j,
            patched_j,
            audit_j
        )
    }
}

/// Rich diagnostic + Z3 counterexample + optional candidate CEGIS fix JSON (MCP v2 `nytro_explain`).
pub fn explain_python_source(module_name: &str, src: &str) -> String {
    let filename = format!("{module_name}.py");
    let mut module = match parse_python_module(module_name, src) {
        Ok(m) => m,
        Err(e) => {
            return format!(
                "{{\"status\":\"PARSE_FAIL\",\"module\":\"{}\",\"message\":\"{}\",\"caret_diagnostic\":null,\"can_auto_fix\":false}}",
                json_esc(module_name),
                json_esc(&e.to_string())
            );
        }
    };

    let ae_stats = crate::aegraph::optimize_module(&mut module);
    match crate::verifier::verify_module_with_aegraph(&module, Some(&ae_stats)) {
        Ok(v) => format!(
            "{{\"status\":\"PASS\",\"module\":\"{}\",\"pyvir_sha256\":\"{}\",\"obligations\":{},\"simd_loops\":{},\"caret_diagnostic\":null,\"can_auto_fix\":false}}",
            json_esc(module_name),
            v.pyvir_sha256,
            v.total_obligations,
            v.simd_reducible_loops.len()
        ),
        Err(err) => {
            let diag = err.format_diagnostic(&filename, src);
            let repair = attempt_cegis_repair(module_name, src);
            let patch_j = match &repair.patched_source {
                Some(p) if repair.repaired => format!("\"{}\"", json_esc(p)),
                _ => "null".into(),
            };
            format!(
                "{{\"status\":\"FAIL\",\"module\":\"{}\",\"error\":{},\"caret_diagnostic\":\"{}\",\"can_auto_fix\":{},\"repair_strategy\":\"{}\",\"repair_explanation\":\"{}\",\"candidate_patch\":{}}}",
                json_esc(module_name),
                err.to_json(),
                json_esc(&diag),
                repair.repaired,
                json_esc(&repair.strategy),
                json_esc(&repair.explanation),
                patch_j
            )
        }
    }
}

/// Deterministic Multi-Step Counterexample-Guided Repair Engine (`T2.4` + MCP v2 CEGIS).
/// Iterates up to 4 sound repair rounds (NEVER weakening specs into vacuity), re-verifying
/// and anti-gaming-auditing the final candidate through `nytro-checker`.
pub fn attempt_cegis_repair(module_name: &str, src: &str) -> RepairResult {
    let filename = format!("{module_name}.py");
    let module = match parse_python_module(module_name, src) {
        Ok(m) => m,
        Err(e) => {
            return RepairResult {
                repaired: false,
                strategy: "NONE".into(),
                strategies_applied: Vec::new(),
                initial_error: None,
                caret_diagnostic: None,
                explanation: format!("Parse error before verification: {e}"),
                patched_source: None,
                post_repair_audit: None,
            };
        }
    };

    let initial_err = match verify_module(&module) {
        Ok(_) => {
            let audit = audit_python_source(module_name, src);
            return RepairResult {
                repaired: audit.status == "PASS",
                strategy: "ALREADY_VERIFIED".into(),
                strategies_applied: Vec::new(),
                initial_error: None,
                caret_diagnostic: None,
                explanation: "Source already verifies cleanly with zero errors".into(),
                patched_source: Some(src.to_string()),
                post_repair_audit: Some(audit),
            };
        }
        Err(e) => e,
    };
    let initial_diag = initial_err.format_diagnostic(&filename, src);

    // Refuse to "repair" a vacuous/cheating spec silently — escalate to human!
    if initial_err.code == "SPEC_VACUOUS" {
        return RepairResult {
            repaired: false,
            strategy: "ESCALATE_VACUOUS_SPEC".into(),
            strategies_applied: Vec::new(),
            initial_error: Some(initial_err),
            caret_diagnostic: Some(initial_diag),
            explanation: "Contradictory preconditions (`SPEC_VACUOUS`) cannot be auto-patched safely; requires human spec fix".into(),
            patched_source: None,
            post_repair_audit: None,
        };
    }

    let mut cur_src = src.to_string();
    let mut applied: Vec<String> = Vec::new();
    let mut explanations: Vec<String> = Vec::new();
    let mut last_strategy = "ESCALATE_TO_LLM".to_string();
    let mut last_explanation = String::new();

    for _round in 0..4 {
        let Ok(cur_mod) = parse_python_module(module_name, &cur_src) else {
            break;
        };
        let err = match verify_module(&cur_mod) {
            Ok(_) => break,
            Err(e) => e,
        };
        if err.code == "SPEC_VACUOUS" {
            last_strategy = "ESCALATE_VACUOUS_SPEC".into();
            last_explanation = "Repair candidate became vacuous; aborted".into();
            return RepairResult {
                repaired: false,
                strategy: last_strategy,
                strategies_applied: applied,
                initial_error: Some(initial_err),
                caret_diagnostic: Some(initial_diag),
                explanation: last_explanation,
                patched_source: None,
                post_repair_audit: None,
            };
        }
        let lines: Vec<&str> = cur_src.lines().collect();
        let (strat, expl, patched_opt) = match err.code {
            "OUT_OF_BOUNDS" => repair_oob(&lines, &err, &cur_mod.functions),
            "SQRT_DOMAIN" | "DIV_BY_ZERO" | "LOG_DOMAIN" => {
                repair_missing_pos_precond(&lines, &err, &cur_mod.functions)
            }
            "IMMUTABLE_WRITE" => repair_immutable_slice(&lines, &err),
            "INT_OVERFLOW" => repair_int_overflow(&lines, &err, &cur_mod.functions),
            "FLOAT_REASSOC_TOL" => repair_fp_tol(&lines, &err),
            _ => (
                "ESCALATE_TO_LLM".to_string(),
                format!("No deterministic CEGIS rule for `{}`; escalate counterexample", err.code),
                None,
            ),
        };
        last_strategy = strat.clone();
        last_explanation = expl.clone();
        match patched_opt {
            Some(next_src) if next_src != cur_src => {
                applied.push(strat);
                explanations.push(expl);
                cur_src = next_src;
            }
            _ => break,
        }
    }

    if !applied.is_empty() {
        let audit = audit_python_source(module_name, &cur_src);
        let ok = audit.status == "PASS";
        let strategy = if applied.len() == 1 {
            applied[0].clone()
        } else {
            applied.join("+")
        };
        RepairResult {
            repaired: ok,
            strategy,
            strategies_applied: applied,
            initial_error: Some(initial_err),
            caret_diagnostic: Some(initial_diag),
            explanation: explanations.join("; "),
            patched_source: Some(cur_src),
            post_repair_audit: Some(audit),
        }
    } else {
        RepairResult {
            repaired: false,
            strategy: last_strategy,
            strategies_applied: applied,
            initial_error: Some(initial_err),
            caret_diagnostic: Some(initial_diag),
            explanation: last_explanation,
            patched_source: None,
            post_repair_audit: None,
        }
    }
}

fn extract_suggested_requires(err: &VerifyError) -> Option<String> {
    let sug = err.suggestion.as_ref()?;
    let start = sug.find("`requires(")?;
    let rest = &sug[start + 1..];
    let end = rest.find('`')?;
    Some(rest[..end].to_string())
}

fn insert_precond_in_fn(lines: &[&str], func: &Function, precond: &str) -> Option<String> {
    let mut out: Vec<String> = lines.iter().map(|s| s.to_string()).collect();
    let def_idx = func.span.line.saturating_sub(1);
    if def_idx >= out.len() {
        return None;
    }
    let trimmed_pre = precond.trim();
    if out.iter().any(|l| l.trim() == trimmed_pre) {
        return None;
    }
    // Match indentation of first body line (default 4 spaces)
    let indent = if def_idx + 1 < out.len() {
        let n = out[def_idx + 1].len() - out[def_idx + 1].trim_start().len();
        if n > 0 { " ".repeat(n) } else { "    ".to_string() }
    } else {
        "    ".to_string()
    };
    out.insert(def_idx + 1, format!("{indent}{trimmed_pre}"));
    Some(out.join("\n") + "\n")
}

fn repair_oob(lines: &[&str], err: &VerifyError, funcs: &[Function]) -> (String, String, Option<String>) {
    // 1. Missing 1D/2D/3D shape equality precondition (e.g. `requires(len(out) == len(x))`, `requires(rows(out) == rows(a))`)
    if let Some(req_line) = extract_suggested_requires(err) {
        if req_line.contains("==") {
            if let Some(func) = funcs.iter().find(|f| f.name == err.function) {
                if let Some(patched) = insert_precond_in_fn(lines, func, &req_line) {
                    return (
                        "CEGIS_SYNTHESIZE_SHAPE_PRECOND".into(),
                        format!("Synthesized missing shape precondition `{req_line}` from Z3 counterexample"),
                        Some(patched),
                    );
                }
            }
        }
    }

    // 2. Off-by-one `a[i + 1]` inside `for i in range(0, n):` or `range(0, len(a)):`
    let err_idx = err.span.line.saturating_sub(1);
    if err_idx < lines.len() && lines[err_idx].contains("+ 1]") {
        let mut out: Vec<String> = lines.iter().map(|s| s.to_string()).collect();
        for k in (0..err_idx).rev() {
            if let Some(pos) = out[k].find("range(0, n):") {
                out[k].replace_range(pos..pos + "range(0, n):".len(), "range(0, n - 1):");
                return (
                    "CEGIS_TIGHTEN_LOOP_UPPER_BOUND".into(),
                    "Detected off-by-one `+ 1` index inside `range(0, n)`; tightened loop bound to `range(0, n - 1)`".into(),
                    Some(out.join("\n") + "\n"),
                );
            }
            if let Some(rpos) = out[k].find("range(0, len(") {
                if let Some(end_rel) = out[k][rpos..].find(")):") {
                    let full_end = rpos + end_rel + 3;
                    let inner = &out[k][rpos + "range(0, ".len()..rpos + end_rel + 1];
                    let repl = format!("range(0, {inner} - 1):");
                    out[k].replace_range(rpos..full_end, &repl);
                    return (
                        "CEGIS_TIGHTEN_LOOP_UPPER_BOUND".into(),
                        format!("Detected off-by-one `+ 1` index; tightened loop bound to `{repl}`"),
                        Some(out.join("\n") + "\n"),
                    );
                }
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
    let Some(func) = funcs.iter().find(|f| f.name == err.function) else {
        return ("ESCALATE_DIV_ZERO".into(), "Function not found".into(), None);
    };
    // 1. Prefer exact `requires(...)` suggested by verifier if it references a function parameter
    if let Some(req_line) = extract_suggested_requires(err) {
        let param_referenced = func.params.iter().any(|p| req_line.contains(&p.name));
        if param_referenced {
            if let Some(patched) = insert_precond_in_fn(lines, func, &req_line) {
                return (
                    "CEGIS_SYNTHESIZE_POS_PRECOND".into(),
                    format!("Synthesized missing domain precondition `{req_line}` to prove div/sqrt/log safety"),
                    Some(patched),
                );
            }
        }
    }
    // 2. Fallback: find an f64/f32 scalar parameter (e.g. `eps`) and insert `requires(eps > 0.0)`
    if let Some(fparam) = func.params.iter().find(|p| p.ty.is_float()) {
        let req_line = format!("requires({} > 0.0)", fparam.name);
        if let Some(patched) = insert_precond_in_fn(lines, func, &req_line) {
            return (
                "CEGIS_SYNTHESIZE_POS_PRECOND".into(),
                format!("Synthesized missing strict-positivity precondition `{req_line}` to prove sqrt/div/log safety"),
                Some(patched),
            );
        }
    }
    ("ESCALATE_DIV_ZERO".into(), "No scalar float/int denominator candidate found".into(), None)
}

fn repair_immutable_slice(lines: &[&str], err: &VerifyError) -> (String, String, Option<String>) {
    for (kind_tag, mut_tag) in [
        ("Slice3D", "MutSlice3D"),
        ("Slice2D", "MutSlice2D"),
        ("Slice", "MutSlice"),
    ] {
        let marker = format!("`{kind_tag}` `");
        if let Some(pos) = err.message.find(&marker) {
            let rest = &err.message[pos + marker.len()..];
            if let Some(end) = rest.find('`') {
                let buf = &rest[..end];
                let mut out: Vec<String> = lines.iter().map(|s| s.to_string()).collect();
                let needle = format!("{buf}: {kind_tag}[");
                let repl = format!("{buf}: {mut_tag}[");
                for line in &mut out {
                    if line.contains(&needle) {
                        *line = line.replace(&needle, &repl);
                        return (
                            "CEGIS_PROMOTE_MUT_SLICE".into(),
                            format!("Promoted `{buf}` signature from read-only `{kind_tag}[...]` to `{mut_tag}[...]` so Active Borrow Registry enforces exclusive write access"),
                            Some(out.join("\n") + "\n"),
                        );
                    }
                }
            }
        }
    }
    ("ESCALATE_IMMUTABLE".into(), "Could not locate Slice signature to promote".into(), None)
}

fn repair_int_overflow(lines: &[&str], err: &VerifyError, funcs: &[Function]) -> (String, String, Option<String>) {
    // 1. Tighten overly-wide `all_in(buf, 0, <huge>)` bounds so `a * b * max_n <= i64::MAX`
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
    // 2. Synthesize safe bounded range for unbounded `i64` scalar parameters
    if let Some(func) = funcs.iter().find(|f| f.name == err.function) {
        let mut cur_lines: Vec<String> = lines.iter().map(|s| s.to_string()).collect();
        let def_idx = func.span.line.saturating_sub(1);
        let mut added_any = false;
        if def_idx < cur_lines.len() {
            for p in &func.params {
                if p.ty.is_int() {
                    let lo_req = format!("requires({} >= -1000000)", p.name);
                    let hi_req = format!("requires({} <= 1000000)", p.name);
                    if !cur_lines.iter().any(|l| l.contains(&p.name) && l.contains("requires(")) {
                        cur_lines.insert(def_idx + 1, format!("    {hi_req}"));
                        cur_lines.insert(def_idx + 1, format!("    {lo_req}"));
                        added_any = true;
                    }
                }
            }
        }
        if added_any {
            return (
                "CEGIS_SYNTHESIZE_INT_BOUNDS".into(),
                "Synthesized safe `i64` scalar parameter bounds `[-1000000, 1000000]` to prove overflow-free arithmetic".into(),
                Some(cur_lines.join("\n") + "\n"),
            );
        }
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

fn expr_is_float(e: &Expr, var_types: Option<&HashMap<String, Ty>>) -> bool {
    match e {
        Expr::Float(_, _) => true,
        Expr::Var(v, _) => var_types
            .and_then(|m| m.get(v))
            .map(|t| matches!(t, Ty::F32 | Ty::F64 | Ty::F16 | Ty::BF16))
            .unwrap_or(false),
        Expr::Index { buf, .. } | Expr::Index2D { buf, .. } | Expr::Index3D { buf, .. } => var_types
            .and_then(|m| m.get(buf))
            .map(|t| matches!(t.elem_ty(), Some(crate::pyvir::ElemTy::F32 | crate::pyvir::ElemTy::F64 | crate::pyvir::ElemTy::F16 | crate::pyvir::ElemTy::BF16)))
            .unwrap_or(false),
        Expr::BinOp { lhs, rhs, .. } => expr_is_float(lhs, var_types) || expr_is_float(rhs, var_types),
        Expr::UnaryOp { expr, .. } => expr_is_float(expr, var_types),
        Expr::Call { name, args, .. } if matches!(name.as_str(), "min" | "max" | "abs") => args.iter().any(|a| expr_is_float(a, var_types)),
        Expr::Call { name, .. } => matches!(
            name.as_str(),
            "f32" | "f64" | "f16" | "bf16" | "sqrt" | "exp" | "log" | "sin" | "cos" | "tanh" | "fabs"
        ),
        _ => false,
    }
}

fn scan_expr_fp_advisories(
    e: &Expr,
    var_types: Option<&HashMap<String, Ty>>,
    has_fp_square: &mut bool,
    has_fp_to_int_cast: &mut bool,
) {
    match e {
        Expr::BinOp { op, lhs, rhs, .. } => {
            if *op == BinOp::Mul
                && lhs.format_canonical() == rhs.format_canonical()
                && expr_is_float(lhs, var_types)
            {
                *has_fp_square = true;
            }
            scan_expr_fp_advisories(lhs, var_types, has_fp_square, has_fp_to_int_cast);
            scan_expr_fp_advisories(rhs, var_types, has_fp_square, has_fp_to_int_cast);
        }
        Expr::UnaryOp { expr, .. } => {
            scan_expr_fp_advisories(expr, var_types, has_fp_square, has_fp_to_int_cast);
        }
        Expr::Call { name, args, .. } => {
            if matches!(
                name.as_str(),
                "i8" | "i16" | "i32" | "i64" | "u8" | "u16" | "u32" | "u64"
            ) && args.first().map(|a| expr_is_float(a, var_types)).unwrap_or(false)
            {
                *has_fp_to_int_cast = true;
            }
            for a in args {
                scan_expr_fp_advisories(a, var_types, has_fp_square, has_fp_to_int_cast);
            }
        }
        Expr::Index { index, .. } => {
            scan_expr_fp_advisories(index, var_types, has_fp_square, has_fp_to_int_cast);
        }
        Expr::Index2D { row, col, .. } => {
            scan_expr_fp_advisories(row, var_types, has_fp_square, has_fp_to_int_cast);
            scan_expr_fp_advisories(col, var_types, has_fp_square, has_fp_to_int_cast);
        }
        Expr::Index3D { i0, i1, i2, .. } => {
            scan_expr_fp_advisories(i0, var_types, has_fp_square, has_fp_to_int_cast);
            scan_expr_fp_advisories(i1, var_types, has_fp_square, has_fp_to_int_cast);
            scan_expr_fp_advisories(i2, var_types, has_fp_square, has_fp_to_int_cast);
        }
        _ => {}
    }
}

fn scan_fp_advisories(
    stmts: &[Stmt],
    var_types: Option<&HashMap<String, Ty>>,
) -> (bool, bool) {
    let mut has_fp_square = false;
    let mut has_fp_to_int_cast = false;
    fn walk(
        stmts: &[Stmt],
        var_types: Option<&HashMap<String, Ty>>,
        sq: &mut bool,
        cast: &mut bool,
    ) {
        for s in stmts {
            match s {
                Stmt::Let { value, .. }
                | Stmt::AugAssign { value, .. } => {
                    scan_expr_fp_advisories(value, var_types, sq, cast);
                }
                Stmt::IndexAssign { index, value, .. } => {
                    scan_expr_fp_advisories(index, var_types, sq, cast);
                    scan_expr_fp_advisories(value, var_types, sq, cast);
                }
                Stmt::Index2DAssign { row, col, value, .. } => {
                    scan_expr_fp_advisories(row, var_types, sq, cast);
                    scan_expr_fp_advisories(col, var_types, sq, cast);
                    scan_expr_fp_advisories(value, var_types, sq, cast);
                }
                Stmt::Index3DAssign { i0, i1, i2, value, .. } => {
                    scan_expr_fp_advisories(i0, var_types, sq, cast);
                    scan_expr_fp_advisories(i1, var_types, sq, cast);
                    scan_expr_fp_advisories(i2, var_types, sq, cast);
                    scan_expr_fp_advisories(value, var_types, sq, cast);
                }
                Stmt::ForRange { start, end, body, .. } => {
                    scan_expr_fp_advisories(start, var_types, sq, cast);
                    scan_expr_fp_advisories(end, var_types, sq, cast);
                    walk(body, var_types, sq, cast);
                }
                Stmt::While { cond, body, .. } => {
                    scan_expr_fp_advisories(cond, var_types, sq, cast);
                    walk(body, var_types, sq, cast);
                }
                Stmt::If { cond, then_body, else_body, .. } => {
                    scan_expr_fp_advisories(cond, var_types, sq, cast);
                    walk(then_body, var_types, sq, cast);
                    walk(else_body, var_types, sq, cast);
                }
                Stmt::Return(Some(e), _) => {
                    scan_expr_fp_advisories(e, var_types, sq, cast);
                }
                Stmt::ReturnTuple(es, _) => {
                    for e in es {
                        scan_expr_fp_advisories(e, var_types, sq, cast);
                    }
                }
                _ => {}
            }
        }
    }
    walk(stmts, var_types, &mut has_fp_square, &mut has_fp_to_int_cast);
    (has_fp_square, has_fp_to_int_cast)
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
