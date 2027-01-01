//! `nytro-checker`: Independent Foundational Proof-Certificate Checker TCB.
//!
//! ## Threat Model & Security Bounds
//! - **Untrusted inputs:** `.pyrcert` certificates, `.pyvir` IR text, and external `.smt2` files
//!   are treated as adversarial untrusted input (never trusted from the compiler or cache).
//! - **Fail-closed allowlist:** Any unknown directive, unknown `RULE` kind, unsupported certificate
//!   format version, or size/obligation cap breach is immediately rejected — never skipped.
//! - **Resource bounds:** `MAX_CERT_BYTES = 16 MiB`, `MAX_PYVIR_BYTES = 16 MiB`, `MAX_OBLIGATIONS = 200_000`.
//! - **Format compatibility window:** Checker v2 accepts `NYTRO_CERT v1` and `NYTRO_CERT v2`.
//!
//! Zero dependencies on the Nytro parser, compiler, or code generator.
//! Independently verifies BOTH rule arithmetic AND semantic witness binding against canonical `.pyvir`:
//! - Cryptographic FIPS 180-4 SHA-256 binding against canonical frozen `PyVIR` IR
//! - Lockstep foundational semantic witness binding (`pyvir_audit`): closes BOTH the
//!   omitted-obligation hole (`OBLIGATION_OMITTED`) AND the fabricated-witness / rule-swapping
//!   hole (`WITNESS_FABRICATED` / `WITNESS_MISMATCH` / `EXTRA_UNBOUND_RULE`)
//! - `NON_VACUOUS`: concrete witness satisfies every integer precondition (`requires`) in `.pyvir`
//! - `BOUNDS_REL` / `BOUNDS_INT` / `BOUNDS_2D`: independently entailed by `PyVIR` difference logic
//! - `OVERFLOW_INT` / `OVERFLOW_LOOP`: exact `i128` interval/loop arithmetic entailed by `PyVIR`
//! - `DIV_NONZERO_INT` / `DIV_NONZERO_F64`: divisor strictly separated from zero, entailed by `PyVIR`
//! - `POST_INT` / `POST_F64`: return value entails exact `ensures` clause in `PyVIR`
//! - `FLOAT_REASSOC_HIGHAM`: Higham IEEE-754 binary64 tree-reduction bound entailed by `PyVIR`
//! - `GPU_RACE_FREE`: injective per-thread GPU write safety verified directly on `PyVIR`
//! - `AEGRAPH_REWRITE`: exact-identity rewrite rule table check

pub mod ffi;
pub mod ptx_audit;
pub mod pyvir_audit;
pub mod sha256;

use std::collections::{HashMap, HashSet};
use std::fmt;

use pyvir_audit::{CertFnRecord, CertRule};

/// Constant-time comparison for cryptographic material (SHA-256 hex digests, signatures, etc.)
/// Prevents timing attacks by XORing all bytes without early exit, regardless of mismatch position.
#[inline]
pub fn constant_time_compare(expected: &str, actual: &str) -> bool {
    let expected_bytes = expected.as_bytes();
    let actual_bytes = actual.as_bytes();

    // Length mismatch is revealed but constant-time within same-length comparisons
    if expected_bytes.len() != actual_bytes.len() {
        return false;
    }

    // XOR each byte and accumulate result without early exit
    let mut result = 0u8;
    for (e, a) in expected_bytes.iter().zip(actual_bytes.iter()) {
        result |= e ^ a;
    }

    result == 0
}

pub const MAX_CERT_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_PYVIR_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_OBLIGATIONS: usize = 200_000;
pub const SUPPORTED_CERT_VERSIONS: &[&str] = &["v1", "v2"];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckReport {
    pub format_version: String,
    pub module_name: String,
    pub pyvir_sha256: String,
    pub functions_checked: usize,
    pub obligations_checked: usize,
    pub pyvir_binding_verified: bool,
    pub completeness_audited: bool,
    pub semantic_witnesses_bound: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckError {
    pub line: usize,
    pub message: String,
}

impl fmt::Display for CheckError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "pyrcert line {}: {}", self.line, self.message)
    }
}

/// An immutable PyVIR input. The bundle and certificate must independently
/// match the digest of these same bytes. Nothing is cached across inputs.
pub struct PyvirInput<'a> {
    text: &'a str,
    digest: std::cell::OnceCell<String>,
}

impl<'a> PyvirInput<'a> {
    pub fn new(text: &'a str) -> Self {
        Self { text, digest: std::cell::OnceCell::new() }
    }

    pub fn sha256(&self) -> &str {
        self.digest.get_or_init(|| sha256::sha256_hex(self.text.as_bytes()))
    }

    /// Verify the certificate and bind its witnesses to this input.
    pub fn verify_certificate(&self, cert_text: &str) -> Result<CheckReport, CheckError> {
        verify_inner(cert_text, Some(self))
    }
}

/// Independently verifies a `.pyrcert` certificate text.
/// If `expected_pyvir_text` is provided, checks ALL THREE:
/// 1. `SHA256(pyvir) == PYVIR_SHA256`,
/// 2. 100% independent obligation completeness against canonical `.pyvir` (`OBLIGATION_OMITTED`), AND
/// 3. Lockstep foundational semantic witness binding (`WITNESS_FABRICATED` / `WITNESS_MISMATCH`).
pub fn verify_certificate(
    cert_text: &str,
    expected_pyvir_text: Option<&str>,
) -> Result<CheckReport, CheckError> {
    verify_inner(cert_text, expected_pyvir_text.map(PyvirInput::new).as_ref())
}

fn verify_inner(
    cert_text: &str,
    input: Option<&PyvirInput<'_>>,
) -> Result<CheckReport, CheckError> {
    if cert_text.len() > MAX_CERT_BYTES {
        return Err(err(1, format!("certificate exceeds MAX_CERT_BYTES ({MAX_CERT_BYTES})")));
    }
    if let Some(pv) = input {
        if pv.text.len() > MAX_PYVIR_BYTES {
            return Err(err(1, format!("PyVIR exceeds MAX_PYVIR_BYTES ({MAX_PYVIR_BYTES})")));
        }
    }
    let mut saw_header = false;
    let mut format_version = String::new();
    let mut module_name = String::new();
    let mut pyvir_sha256 = String::new();
    let mut functions_checked = 0usize;
    let mut obligations_checked = 0usize;
    let mut expected_fn_obligations: Option<usize> = None;
    let mut cur_fn_obligations = 0usize;
    let mut saw_non_vacuous_in_fn = false;
    let mut cur_fn_name: Option<String> = None;
    let mut cur_fn_record = CertFnRecord::default();
    let mut cert_funcs: HashMap<String, CertFnRecord> = HashMap::new();

    let mut tokens = Vec::new();
    for (idx, raw_line) in cert_text.lines().enumerate() {
        let line_no = idx + 1;
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        tokens.clear();
        tokens.extend(line.split_whitespace());
        match tokens[0] {
            "NYTRO_CERT" => {
                let ver = req_tok(&tokens, 1, line_no)?;
                if !SUPPORTED_CERT_VERSIONS.contains(&ver) {
                    return Err(err(
                        line_no,
                        format!(
                            "unsupported certificate version `{ver}` (supported: {})",
                            SUPPORTED_CERT_VERSIONS.join(", ")
                        ),
                    ));
                }
                format_version = ver.to_string();
                saw_header = true;
            }
            "MODULE" => {
                module_name = req_tok(&tokens, 1, line_no)?.to_string();
            }
            "PYVIR_SHA256" => {
                let h = req_tok(&tokens, 1, line_no)?;
                if h.len() != 64 || !h.bytes().all(|b| b.is_ascii_hexdigit()) {
                    return Err(err(line_no, "invalid 64-hex SHA-256 digest"));
                }
                pyvir_sha256 = h.to_string();
            }
            "FUNC" => {
                if expected_fn_obligations.is_some() {
                    return Err(err(line_no, "nested FUNC block without closing END_FUNC"));
                }
                let fn_name = req_tok(&tokens, 1, line_no)?;
                if cert_funcs.contains_key(fn_name) {
                    return Err(err(line_no, format!("duplicate FUNC block `{fn_name}`")));
                }
                if tokens.get(2) != Some(&"OBLIGATIONS") {
                    return Err(err(line_no, "expected OBLIGATIONS keyword in FUNC header"));
                }
                let n: usize = parse_u(req_tok(&tokens, 3, line_no)?, line_no)?;
                expected_fn_obligations = Some(n);
                cur_fn_name = Some(fn_name.to_string());
                cur_fn_record = CertFnRecord::default();
                cur_fn_obligations = 0;
                saw_non_vacuous_in_fn = false;
                functions_checked += 1;
            }
            "RULE" => {
                if expected_fn_obligations.is_none() {
                    return Err(err(line_no, "RULE appeared outside FUNC block"));
                }
                if obligations_checked >= MAX_OBLIGATIONS {
                    return Err(err(
                        line_no,
                        format!("certificate exceeds MAX_OBLIGATIONS ({MAX_OBLIGATIONS})"),
                    ));
                }
                let rule_kind = req_tok(&tokens, 1, line_no)?;
                let parsed = match rule_kind {
                    "NON_VACUOUS" => {
                        let r = check_non_vacuous(&tokens[2..], line_no)?;
                        saw_non_vacuous_in_fn = true;
                        r
                    }
                    "BOUNDS_REL" => check_bounds_rel(&tokens[2..], line_no)?,
                    "BOUNDS_INT" => check_bounds_int(&tokens[2..], line_no)?,
                    "OVERFLOW_INT" => check_overflow_int(&tokens[2..], line_no)?,
                    "OVERFLOW_LOOP" => check_overflow_loop(&tokens[2..], line_no)?,
                    "DIV_NONZERO_INT" => check_div_nonzero_int(&tokens[2..], line_no)?,
                    "DIV_NONZERO_F64" => check_div_nonzero_f64(&tokens[2..], line_no)?,
                    "POST_INT" => check_post_int(&tokens[2..], line_no)?,
                    "POST_INT_REL" => check_post_int_rel(&tokens[2..], line_no)?,
                    "POST_F64" => check_post_f64(&tokens[2..], line_no)?,
                    "FLOAT_REASSOC_HIGHAM" => check_float_reassoc_higham(&tokens[2..], line_no)?,
                    "AEGRAPH_REWRITE" => check_aegraph_rewrite(&tokens[2..], line_no)?,
                    "BOUNDS_2D" => check_bounds_2d(&tokens[2..], line_no)?,
                    "BOUNDS_3D" => check_bounds_3d(&tokens[2..], line_no)?,
                    "LOG_DOMAIN_F64" => check_log_domain_f64(&tokens[2..], line_no)?,
                    "DIV_BOUND" => check_div_bound(&tokens[2..], line_no)?,
                    "GPU_RACE_FREE" => check_gpu_race_free(&tokens[2..], line_no)?,
                    "PAR_RACE_FREE" => check_par_race_free(&tokens[2..], line_no)?,
                    "WHILE_TERM" => check_while_term(&tokens[2..], line_no)?,
                    "BOUNDS_SMT" => check_bounds_smt(&tokens[2..], line_no)?,
                    "FP_FINITE" => check_fp_finite(&tokens[2..], line_no)?,
                    "BATCH_INVARIANT" => check_batch_invariant(&tokens[2..], line_no)?,
                    "CONSTANT_TIME" => check_constant_time(&tokens[2..], line_no)?,
                    other => {
                        return Err(err(line_no, format!("unknown proof rule `{other}`")));
                    }
                };
                cur_fn_record.rules.push(parsed);
                cur_fn_obligations += 1;
                obligations_checked += 1;
            }
            "END_FUNC" => {
                let exp = expected_fn_obligations
                    .ok_or_else(|| err(line_no, "END_FUNC without matching FUNC"))?;
                if cur_fn_obligations != exp {
                    return Err(err(
                        line_no,
                        format!("function declared {exp} obligations, checked {cur_fn_obligations}"),
                    ));
                }
                if !saw_non_vacuous_in_fn {
                    return Err(err(line_no, "function missing mandatory NON_VACUOUS witness"));
                }
                if let Some(name) = cur_fn_name.take() {
                    cert_funcs.insert(name, std::mem::take(&mut cur_fn_record));
                }
                expected_fn_obligations = None;
            }
            other => {
                return Err(err(line_no, format!("unexpected directive `{other}`")));
            }
        }
    }

    if !saw_header || module_name.is_empty() || pyvir_sha256.is_empty() {
        return Err(err(1, "incomplete certificate header"));
    }
    if expected_fn_obligations.is_some() {
        return Err(err(1, "unterminated FUNC block (missing END_FUNC)"));
    }
    if functions_checked == 0 {
        return Err(err(1, "certificate contains zero verified functions"));
    }

    let mut pyvir_binding_verified = false;
    let mut completeness_audited = false;
    let mut semantic_witnesses_bound = false;
    if let Some(pyvir) = input {
        let actual = pyvir.sha256();
        // Use constant-time comparison to prevent timing attacks on cryptographic digest
        if !constant_time_compare(&pyvir_sha256, actual) {
            return Err(err(
                1,
                format!("PyVIR SHA-256 mismatch! cert={pyvir_sha256}, actual={actual}"),
            ));
        }
        pyvir_binding_verified = true;
        pyvir_audit::audit_completeness_and_witnesses(pyvir.text, &cert_funcs)?;
        completeness_audited = true;
        semantic_witnesses_bound = true;
    }

    Ok(CheckReport {
        format_version,
        module_name,
        pyvir_sha256,
        functions_checked,
        obligations_checked,
        pyvir_binding_verified,
        completeness_audited,
        semantic_witnesses_bound,
    })
}

/// RULE NON_VACUOUS WITNESS k1=v1,k2=v2 CHECKS lhs<=rhs;...
fn check_non_vacuous(args: &[&str], line: usize) -> Result<CertRule, CheckError> {
    if args.first() != Some(&"WITNESS") {
        return Err(err(line, "NON_VACUOUS missing WITNESS"));
    }
    let witness_str = req_tok(args, 1, line)?;
    let mut env: HashMap<&str, i128> = HashMap::new();
    let mut owned_env: HashMap<String, i128> = HashMap::new();
    if witness_str != "EMPTY" {
        for pair in witness_str.split(',') {
            let (k, v) = pair
                .split_once('=')
                .ok_or_else(|| err(line, format!("bad witness binding `{pair}`")))?;
            let iv = parse_i128(v, line)?;
            env.insert(k, iv);
            owned_env.insert(k.to_string(), iv);
        }
    }
    if args.get(2) != Some(&"CHECKS") {
        return Err(err(line, "NON_VACUOUS missing CHECKS"));
    }
    let checks_str = req_tok(args, 3, line)?;
    let mut checked = HashSet::new();
    if checks_str != "NONE" {
        for cond in checks_str.split(';') {
            if cond.is_empty() {
                continue;
            }
            if !eval_atomic_pred(cond, &env, line)? {
                return Err(err(
                    line,
                    format!("NON_VACUOUS witness violates precondition `{cond}`"),
                ));
            }
            checked.insert(cond.to_string());
        }
    }
    Ok(CertRule::NonVacuous {
        witness: owned_env,
        checks: checked,
        line,
    })
}

fn eval_atomic_pred(cond: &str, env: &HashMap<&str, i128>, line: usize) -> Result<bool, CheckError> {
    for (op, cmp) in [
        ("<=", (|a: i128, b: i128| a <= b) as fn(i128, i128) -> bool),
        (">=", |a, b| a >= b),
        ("==", |a, b| a == b),
        ("!=", |a, b| a != b),
        ("<", |a, b| a < b),
        (">", |a, b| a > b),
    ] {
        if let Some((lhs, rhs)) = cond.split_once(op) {
            let lv = eval_atom(lhs, env, line)?;
            let rv = eval_atom(rhs, env, line)?;
            return Ok(cmp(lv, rv));
        }
    }
    Err(err(line, format!("invalid precondition atom `{cond}`")))
}

fn eval_atom(tok: &str, env: &HashMap<&str, i128>, line: usize) -> Result<i128, CheckError> {
    if let Some((a, b)) = tok.split_once('+') {
        let av = eval_atom(a, env, line)?;
        let bv = eval_atom(b, env, line)?;
        return av
            .checked_add(bv)
            .ok_or_else(|| err(line, format!("overflow evaluating `{tok}`")));
    }
    if let Some((a, b)) = tok.split_once('*') {
        let av = eval_atom(a, env, line)?;
        let bv = eval_atom(b, env, line)?;
        return av
            .checked_mul(bv)
            .ok_or_else(|| err(line, format!("overflow evaluating `{tok}`")));
    }
    if let Ok(v) = tok.parse::<i128>() {
        return Ok(v);
    }
    env.get(tok)
        .copied()
        .ok_or_else(|| err(line, format!("unbound witness variable `{tok}`")))
}

/// RULE BOUNDS_REL <buf> IDX_LO <i128> OFF <i128> UPPER_SLACK <i128>
fn check_bounds_rel(args: &[&str], line: usize) -> Result<CertRule, CheckError> {
    let buf = req_tok(args, 0, line)?;
    if req_tok(args, 1, line)? != "IDX_LO"
        || req_tok(args, 3, line)? != "OFF"
        || req_tok(args, 5, line)? != "UPPER_SLACK"
    {
        return Err(err(line, "malformed BOUNDS_REL witness"));
    }
    let idx_lo = parse_i128(req_tok(args, 2, line)?, line)?;
    let off = parse_i128(req_tok(args, 4, line)?, line)?;
    let upper_slack = parse_i128(req_tok(args, 6, line)?, line)?;
    if idx_lo.checked_add(off).map(|v| v >= 0).unwrap_or(false) && upper_slack >= 1 {
        Ok(CertRule::BoundsRel {
            buf: buf.to_string(),
            idx_lo,
            off,
            upper_slack,
            line,
        })
    } else {
        Err(err(
            line,
            format!("BOUNDS_REL failed: idx_lo={idx_lo}, off={off}, slack={upper_slack}"),
        ))
    }
}

/// RULE BOUNDS_INT <buf> LO <i128> HI <i128> LEN_MIN <i128>
fn check_bounds_int(args: &[&str], line: usize) -> Result<CertRule, CheckError> {
    let buf = req_tok(args, 0, line)?;
    if req_tok(args, 1, line)? != "LO"
        || req_tok(args, 3, line)? != "HI"
        || req_tok(args, 5, line)? != "LEN_MIN"
    {
        return Err(err(line, "malformed BOUNDS_INT witness"));
    }
    let lo = parse_i128(req_tok(args, 2, line)?, line)?;
    let hi = parse_i128(req_tok(args, 4, line)?, line)?;
    let len_min = parse_i128(req_tok(args, 6, line)?, line)?;
    if lo >= 0 && lo <= hi && hi < len_min {
        Ok(CertRule::BoundsInt {
            buf: buf.to_string(),
            lo,
            hi,
            len_min,
            line,
        })
    } else {
        Err(err(
            line,
            format!("BOUNDS_INT failed: [{lo}, {hi}] not strictly within [0, {len_min})"),
        ))
    }
}

/// RULE OVERFLOW_INT <op:add|sub|mul> A <lo> <hi> B <lo> <hi> TARGET <lo> <hi>
fn check_overflow_int(args: &[&str], line: usize) -> Result<CertRule, CheckError> {
    let op = req_tok(args, 0, line)?;
    if req_tok(args, 1, line)? != "A"
        || req_tok(args, 4, line)? != "B"
        || req_tok(args, 7, line)? != "TARGET"
    {
        return Err(err(line, "malformed OVERFLOW_INT witness"));
    }
    let a_lo = parse_i128(req_tok(args, 2, line)?, line)?;
    let a_hi = parse_i128(req_tok(args, 3, line)?, line)?;
    let b_lo = parse_i128(req_tok(args, 5, line)?, line)?;
    let b_hi = parse_i128(req_tok(args, 6, line)?, line)?;
    let t_lo = parse_i128(req_tok(args, 8, line)?, line)?;
    let t_hi = parse_i128(req_tok(args, 9, line)?, line)?;
    if a_lo > a_hi || b_lo > b_hi || t_lo > t_hi {
        return Err(err(line, "inverted interval in OVERFLOW_INT"));
    }

    let (res_lo, res_hi) = match op {
        "add" => (
            a_lo.checked_add(b_lo).ok_or_else(|| err(line, "i128 add underflow"))?,
            a_hi.checked_add(b_hi).ok_or_else(|| err(line, "i128 add overflow"))?,
        ),
        "sub" => (
            a_lo.checked_sub(b_hi).ok_or_else(|| err(line, "i128 sub underflow"))?,
            a_hi.checked_sub(b_lo).ok_or_else(|| err(line, "i128 sub overflow"))?,
        ),
        "mul" => {
            let p1 = a_lo.checked_mul(b_lo).ok_or_else(|| err(line, "i128 mul overflow"))?;
            let p2 = a_lo.checked_mul(b_hi).ok_or_else(|| err(line, "i128 mul overflow"))?;
            let p3 = a_hi.checked_mul(b_lo).ok_or_else(|| err(line, "i128 mul overflow"))?;
            let p4 = a_hi.checked_mul(b_hi).ok_or_else(|| err(line, "i128 mul overflow"))?;
            (p1.min(p2).min(p3).min(p4), p1.max(p2).max(p3).max(p4))
        }
        other => return Err(err(line, format!("unknown OVERFLOW_INT op `{other}`"))),
    };

    if res_lo >= t_lo && res_hi <= t_hi {
        Ok(CertRule::OverflowInt {
            op: op.to_string(),
            a_lo,
            a_hi,
            b_lo,
            b_hi,
            t_lo,
            t_hi,
            line,
        })
    } else {
        Err(err(
            line,
            format!("OVERFLOW_INT failed: result [{res_lo}, {res_hi}] exceeds target [{t_lo}, {t_hi}]"),
        ))
    }
}

/// RULE OVERFLOW_LOOP INIT <lo> <hi> STEP <lo> <hi> MAX_ITERS <i128> TARGET <lo> <hi>
fn check_overflow_loop(args: &[&str], line: usize) -> Result<CertRule, CheckError> {
    if req_tok(args, 0, line)? != "INIT"
        || req_tok(args, 3, line)? != "STEP"
        || req_tok(args, 6, line)? != "MAX_ITERS"
        || req_tok(args, 8, line)? != "TARGET"
    {
        return Err(err(line, "malformed OVERFLOW_LOOP witness"));
    }
    let init_lo = parse_i128(req_tok(args, 1, line)?, line)?;
    let init_hi = parse_i128(req_tok(args, 2, line)?, line)?;
    let step_lo = parse_i128(req_tok(args, 4, line)?, line)?;
    let step_hi = parse_i128(req_tok(args, 5, line)?, line)?;
    let max_iters = parse_i128(req_tok(args, 7, line)?, line)?;
    let t_lo = parse_i128(req_tok(args, 9, line)?, line)?;
    let t_hi = parse_i128(req_tok(args, 10, line)?, line)?;
    if init_lo > init_hi || step_lo > step_hi || max_iters < 0 {
        return Err(err(line, "invalid OVERFLOW_LOOP bounds"));
    }
    let min_delta = if step_lo < 0 {
        step_lo.checked_mul(max_iters).ok_or_else(|| err(line, "i128 loop underflow"))?
    } else {
        0
    };
    let max_delta = if step_hi > 0 {
        step_hi.checked_mul(max_iters).ok_or_else(|| err(line, "i128 loop overflow"))?
    } else {
        0
    };
    let final_lo = init_lo.checked_add(min_delta).ok_or_else(|| err(line, "i128 underflow"))?;
    let final_hi = init_hi.checked_add(max_delta).ok_or_else(|| err(line, "i128 overflow"))?;
    if final_lo >= t_lo && final_hi <= t_hi {
        Ok(CertRule::OverflowLoop {
            init_lo,
            init_hi,
            step_lo,
            step_hi,
            max_iters,
            t_lo,
            t_hi,
            line,
        })
    } else {
        Err(err(
            line,
            format!("OVERFLOW_LOOP failed: [{final_lo}, {final_hi}] exceeds [{t_lo}, {t_hi}]"),
        ))
    }
}

/// RULE DIV_NONZERO_INT LO <i128> HI <i128>
fn check_div_nonzero_int(args: &[&str], line: usize) -> Result<CertRule, CheckError> {
    if req_tok(args, 0, line)? != "LO" || req_tok(args, 2, line)? != "HI" {
        return Err(err(line, "malformed DIV_NONZERO_INT witness"));
    }
    let lo = parse_i128(req_tok(args, 1, line)?, line)?;
    let hi = parse_i128(req_tok(args, 3, line)?, line)?;
    if lo <= hi && (lo > 0 || hi < 0) {
        Ok(CertRule::DivNonzeroInt { lo, hi, line })
    } else {
        Err(err(line, format!("DIV_NONZERO_INT failed: [{lo}, {hi}] contains zero")))
    }
}

/// RULE DIV_NONZERO_F64 SIGN <STRICT_POS|STRICT_NEG>
fn check_div_nonzero_f64(args: &[&str], line: usize) -> Result<CertRule, CheckError> {
    if req_tok(args, 0, line)? != "SIGN" {
        return Err(err(line, "malformed DIV_NONZERO_F64 witness"));
    }
    match req_tok(args, 1, line)? {
        s @ ("STRICT_POS" | "STRICT_NEG") => Ok(CertRule::DivNonzeroF64 {
            sign: s.to_string(),
            line,
        }),
        other => Err(err(line, format!("DIV_NONZERO_F64 not strictly nonzero: `{other}`"))),
    }
}

/// RULE POST_INT OP <ge|gt|le|lt> BOUND <i128> RET <lo> <hi>
fn check_post_int(args: &[&str], line: usize) -> Result<CertRule, CheckError> {
    if req_tok(args, 0, line)? != "OP"
        || req_tok(args, 2, line)? != "BOUND"
        || req_tok(args, 4, line)? != "RET"
    {
        return Err(err(line, "malformed POST_INT witness"));
    }
    let op = req_tok(args, 1, line)?;
    let bound = parse_i128(req_tok(args, 3, line)?, line)?;
    let ret_lo = parse_i128(req_tok(args, 5, line)?, line)?;
    let ret_hi = parse_i128(req_tok(args, 6, line)?, line)?;
    let ok = match op {
        "ge" => ret_lo >= bound,
        "gt" => ret_lo > bound,
        "le" => ret_hi <= bound,
        "lt" => ret_hi < bound,
        _ => false,
    };
    if ok && ret_lo <= ret_hi {
        Ok(CertRule::PostInt {
            op: op.to_string(),
            bound,
            ret_lo,
            ret_hi,
            line,
        })
    } else {
        Err(err(
            line,
            format!("POST_INT failed: [{ret_lo}, {ret_hi}] does not entail {op} {bound}"),
        ))
    }
}

/// RULE POST_INT_REL OP <ge|gt|le|lt|eq>
fn check_post_int_rel(args: &[&str], line: usize) -> Result<CertRule, CheckError> {
    if req_tok(args, 0, line)? != "OP" {
        return Err(err(line, "malformed POST_INT_REL witness"));
    }
    let op = req_tok(args, 1, line)?;
    if matches!(op, "ge" | "gt" | "le" | "lt" | "eq") {
        Ok(CertRule::PostIntRel {
            op: op.to_string(),
            line,
        })
    } else {
        Err(err(line, format!("POST_INT_REL failed: unsupported op `{op}`")))
    }
}

/// RULE POST_F64 PROP <NON_NEG|STRICT_POS> SIGN <NON_NEG|STRICT_POS>
fn check_post_f64(args: &[&str], line: usize) -> Result<CertRule, CheckError> {
    if req_tok(args, 0, line)? != "PROP" || req_tok(args, 2, line)? != "SIGN" {
        return Err(err(line, "malformed POST_F64 witness"));
    }
    let prop = req_tok(args, 1, line)?;
    let sign = req_tok(args, 3, line)?;
    let ok = match (prop, sign) {
        ("NON_NEG", "NON_NEG" | "STRICT_POS") => true,
        ("STRICT_POS", "STRICT_POS") => true,
        _ => false,
    };
    if ok {
        Ok(CertRule::PostF64 {
            prop: prop.to_string(),
            sign: sign.to_string(),
            line,
        })
    } else {
        Err(err(line, format!("POST_F64 failed: sign {sign} does not entail {prop}")))
    }
}

/// RULE FP_FINITE SOURCES <usize>
fn check_fp_finite(args: &[&str], line: usize) -> Result<CertRule, CheckError> {
    if req_tok(args, 0, line)? != "SOURCES" {
        return Err(err(line, "malformed FP_FINITE witness (expected SOURCES <n>)"));
    }
    let sources: usize = parse_u(req_tok(args, 1, line)?, line)?;
    Ok(CertRule::FpFinite { sources, line })
}

/// RULE BATCH_INVARIANT OUT <buf> ROWS_INDEP <0|1>
fn check_batch_invariant(args: &[&str], line: usize) -> Result<CertRule, CheckError> {
    if req_tok(args, 0, line)? != "OUT" || req_tok(args, 2, line)? != "ROWS_INDEP" {
        return Err(err(
            line,
            "malformed BATCH_INVARIANT witness (expected OUT <buf> ROWS_INDEP <1>)",
        ));
    }
    let out = req_tok(args, 1, line)?.to_string();
    let indep: usize = parse_u(req_tok(args, 3, line)?, line)?;
    if indep != 1 {
        return Err(err(
            line,
            format!("BATCH_INVARIANT failed: ROWS_INDEP must be 1 for `{out}`"),
        ));
    }
    Ok(CertRule::BatchInvariant { out, line })
}

/// RULE CONSTANT_TIME SECRETS <n> BRANCH_FREE 1 INDEX_FREE 1 DIV_FREE 1
fn check_constant_time(args: &[&str], line: usize) -> Result<CertRule, CheckError> {
    if req_tok(args, 0, line)? != "SECRETS"
        || req_tok(args, 2, line)? != "BRANCH_FREE"
        || req_tok(args, 4, line)? != "INDEX_FREE"
        || req_tok(args, 6, line)? != "DIV_FREE"
    {
        return Err(err(
            line,
            "malformed CONSTANT_TIME witness (expected SECRETS <n> BRANCH_FREE 1 INDEX_FREE 1 DIV_FREE 1)",
        ));
    }
    let secrets: usize = parse_u(req_tok(args, 1, line)?, line)?;
    let bf: usize = parse_u(req_tok(args, 3, line)?, line)?;
    let idxf: usize = parse_u(req_tok(args, 5, line)?, line)?;
    let divf: usize = parse_u(req_tok(args, 7, line)?, line)?;
    if secrets == 0 || bf != 1 || idxf != 1 || divf != 1 {
        return Err(err(
            line,
            "CONSTANT_TIME failed: SECRETS must be >= 1 and BRANCH_FREE/INDEX_FREE/DIV_FREE must all be 1",
        ));
    }
    Ok(CertRule::ConstantTime { secrets, line })
}

/// RULE FLOAT_REASSOC_HIGHAM MAX_N <u64> LANES <u64> TOL <f64>
fn check_float_reassoc_higham(args: &[&str], line: usize) -> Result<CertRule, CheckError> {
    if req_tok(args, 0, line)? != "MAX_N"
        || req_tok(args, 2, line)? != "LANES"
        || req_tok(args, 4, line)? != "TOL"
    {
        return Err(err(line, "malformed FLOAT_REASSOC_HIGHAM witness"));
    }
    let max_n: u64 = req_tok(args, 1, line)?
        .parse()
        .map_err(|_| err(line, "invalid MAX_N in FLOAT_REASSOC_HIGHAM"))?;
    let lanes: u64 = req_tok(args, 3, line)?
        .parse()
        .map_err(|_| err(line, "invalid LANES in FLOAT_REASSOC_HIGHAM"))?;
    let tol: f64 = req_tok(args, 5, line)?
        .parse()
        .map_err(|_| err(line, "invalid TOL in FLOAT_REASSOC_HIGHAM"))?;
    if lanes < 2 || !tol.is_finite() || tol <= 0.0 {
        return Err(err(line, "invalid LANES or TOL in FLOAT_REASSOC_HIGHAM"));
    }
    let tree_depth = (64 - (lanes - 1).leading_zeros()) as u64;
    let k = max_n.div_ceil(lanes).saturating_add(tree_depth);
    let u = f64::from_bits(0x3CA0_0000_0000_0000); // exact 2^-53
    let ku = (k as f64) * u;
    if ku >= 0.5 {
        return Err(err(line, format!("FLOAT_REASSOC_HIGHAM: k*u={ku:.3e} >= 0.5")));
    }
    let gamma = ku / (1.0 - ku);
    if gamma <= tol {
        Ok(CertRule::FloatReassocHigham { max_n, lanes, tol, line })
    } else {
        Err(err(
            line,
            format!(
                "FLOAT_REASSOC_HIGHAM failed: Higham gamma_{k} = {gamma:.3e} exceeds claimed tol {tol:.3e}"
            ),
        ))
    }
}

/// RULE AEGRAPH_REWRITE KIND <rule> COUNT <usize>
fn check_aegraph_rewrite(args: &[&str], line: usize) -> Result<CertRule, CheckError> {
    if req_tok(args, 0, line)? != "KIND" || req_tok(args, 2, line)? != "COUNT" {
        return Err(err(line, "malformed AEGRAPH_REWRITE witness"));
    }
    let kind = req_tok(args, 1, line)?;
    let count = parse_u(req_tok(args, 3, line)?, line)?;
    if count == 0 {
        return Err(err(line, "AEGRAPH_REWRITE count must be >= 1"));
    }
    match kind {
        "INT_ADD_ZERO"
        | "INT_SUB_ZERO"
        | "INT_MUL_ONE"
        | "INT_CONST_FOLD"
        | "FP_POW2_DIV_TO_MUL"
        | "FP_MUL_TWO_TO_ADD"
        | "CSE_HASHCONS" => Ok(CertRule::AegraphRewrite {
            kind: kind.to_string(),
            count,
            line,
        }),
        other => Err(err(
            line,
            format!("unverified AEgraph rewrite rule `{other}` rejected by TCB"),
        )),
    }
}

/// RULE BOUNDS_2D <buf> ROW_LO <i128> ROW_SLACK <i128> COL_LO <i128> COL_SLACK <i128> STRIDE_MIN <i128>
fn check_bounds_2d(args: &[&str], line: usize) -> Result<CertRule, CheckError> {
    let buf = req_tok(args, 0, line)?;
    if req_tok(args, 1, line)? != "ROW_LO"
        || req_tok(args, 3, line)? != "ROW_SLACK"
        || req_tok(args, 5, line)? != "COL_LO"
        || req_tok(args, 7, line)? != "COL_SLACK"
        || req_tok(args, 9, line)? != "STRIDE_MIN"
    {
        return Err(err(line, "malformed BOUNDS_2D witness"));
    }
    let row_lo = parse_i128(req_tok(args, 2, line)?, line)?;
    let row_slack = parse_i128(req_tok(args, 4, line)?, line)?;
    let col_lo = parse_i128(req_tok(args, 6, line)?, line)?;
    let col_slack = parse_i128(req_tok(args, 8, line)?, line)?;
    let stride_min = parse_i128(req_tok(args, 10, line)?, line)?;
    if row_lo >= 0 && row_slack >= 1 && col_lo >= 0 && col_slack >= 1 && stride_min >= 1 {
        Ok(CertRule::Bounds2D {
            buf: buf.to_string(),
            row_lo,
            row_slack,
            col_lo,
            col_slack,
            stride_min,
            line,
        })
    } else {
        Err(err(
            line,
            format!(
                "BOUNDS_2D failed: row_lo={row_lo} row_slack={row_slack} col_lo={col_lo} col_slack={col_slack} stride_min={stride_min}"
            ),
        ))
    }
}

/// RULE GPU_RACE_FREE <buf> INJECTIVE_MAP <1>
fn check_gpu_race_free(args: &[&str], line: usize) -> Result<CertRule, CheckError> {
    let buf = req_tok(args, 0, line)?;
    if req_tok(args, 1, line)? != "INJECTIVE_MAP" {
        return Err(err(line, "malformed GPU_RACE_FREE witness"));
    }
    let inj = parse_u(req_tok(args, 2, line)?, line)?;
    if inj == 1 {
        Ok(CertRule::GpuRaceFree {
            buf: buf.to_string(),
            line,
        })
    } else {
        Err(err(line, "GPU_RACE_FREE requires INJECTIVE_MAP == 1"))
    }
}

/// RULE BOUNDS_3D <buf> D0_LO <i128> D0_SLACK <i128> D1_LO <i128> D1_SLACK <i128> D2_LO <i128> D2_SLACK <i128>
fn check_bounds_3d(args: &[&str], line: usize) -> Result<CertRule, CheckError> {
    let buf = req_tok(args, 0, line)?;
    if req_tok(args, 1, line)? != "D0_LO"
        || req_tok(args, 3, line)? != "D0_SLACK"
        || req_tok(args, 5, line)? != "D1_LO"
        || req_tok(args, 7, line)? != "D1_SLACK"
        || req_tok(args, 9, line)? != "D2_LO"
        || req_tok(args, 11, line)? != "D2_SLACK"
    {
        return Err(err(line, "malformed BOUNDS_3D witness"));
    }
    let d0_lo = parse_i128(req_tok(args, 2, line)?, line)?;
    let d0_slack = parse_i128(req_tok(args, 4, line)?, line)?;
    let d1_lo = parse_i128(req_tok(args, 6, line)?, line)?;
    let d1_slack = parse_i128(req_tok(args, 8, line)?, line)?;
    let d2_lo = parse_i128(req_tok(args, 10, line)?, line)?;
    let d2_slack = parse_i128(req_tok(args, 12, line)?, line)?;
    if d0_lo >= 0 && d0_slack >= 1 && d1_lo >= 0 && d1_slack >= 1 && d2_lo >= 0 && d2_slack >= 1 {
        Ok(CertRule::Bounds3D {
            buf: buf.to_string(),
            d0_lo,
            d0_slack,
            d1_lo,
            d1_slack,
            d2_lo,
            d2_slack,
            line,
        })
    } else {
        Err(err(line, "BOUNDS_3D failed: negative index or insufficient slack"))
    }
}

/// RULE LOG_DOMAIN_F64 SIGN <STRICT_POS>
fn check_log_domain_f64(args: &[&str], line: usize) -> Result<CertRule, CheckError> {
    if req_tok(args, 0, line)? != "SIGN" {
        return Err(err(line, "malformed LOG_DOMAIN_F64 witness"));
    }
    let sign = req_tok(args, 1, line)?;
    if sign == "STRICT_POS" {
        Ok(CertRule::LogDomainF64 {
            sign: sign.to_string(),
            line,
        })
    } else {
        Err(err(line, format!("LOG_DOMAIN_F64 requires STRICT_POS, got `{sign}`")))
    }
}

/// RULE DIV_BOUND <dst> NUM_LO <i128> DEN_LO <i128> NUM_CAP <var> QUOT_CAP <var>
fn check_div_bound(args: &[&str], line: usize) -> Result<CertRule, CheckError> {
    let dst = req_tok(args, 0, line)?;
    if req_tok(args, 1, line)? != "NUM_LO"
        || req_tok(args, 3, line)? != "DEN_LO"
        || req_tok(args, 5, line)? != "NUM_CAP"
        || req_tok(args, 7, line)? != "QUOT_CAP"
    {
        return Err(err(line, "malformed DIV_BOUND witness"));
    }
    let num_lo = parse_i128(req_tok(args, 2, line)?, line)?;
    let den_lo = parse_i128(req_tok(args, 4, line)?, line)?;
    let num_cap = req_tok(args, 6, line)?;
    let quot_cap = req_tok(args, 8, line)?;
    if num_lo >= 0 && den_lo >= 1 {
        Ok(CertRule::DivBound {
            dst: dst.to_string(),
            num_lo,
            den_lo,
            num_cap: num_cap.to_string(),
            quot_cap: quot_cap.to_string(),
            line,
        })
    } else {
        Err(err(
            line,
            format!("DIV_BOUND failed: requires num_lo>=0 and den_lo>=1, got ({num_lo}, {den_lo})"),
        ))
    }
}

/// RULE PAR_RACE_FREE <buf> AXIS <1d|row|col|d0|d1|d2> VAR <var>
fn check_par_race_free(args: &[&str], line: usize) -> Result<CertRule, CheckError> {
    let buf = req_tok(args, 0, line)?;
    if req_tok(args, 1, line)? != "AXIS" || req_tok(args, 3, line)? != "VAR" {
        return Err(err(line, "malformed PAR_RACE_FREE witness"));
    }
    let axis = req_tok(args, 2, line)?;
    if !matches!(axis, "1d" | "row" | "col" | "d0" | "d1" | "d2") {
        return Err(err(line, format!("invalid PAR_RACE_FREE axis `{axis}`")));
    }
    let var = req_tok(args, 4, line)?;
    Ok(CertRule::ParRaceFree {
        buf: buf.to_string(),
        axis: axis.to_string(),
        var: var.to_string(),
        line,
    })
}

/// RULE WHILE_TERM <measure> ENTRY_LO <i128> DELTA_MAX <i128>
fn check_while_term(args: &[&str], line: usize) -> Result<CertRule, CheckError> {
    let measure = req_tok(args, 0, line)?;
    if req_tok(args, 1, line)? != "ENTRY_LO" || req_tok(args, 3, line)? != "DELTA_MAX" {
        return Err(err(line, "malformed WHILE_TERM witness"));
    }
    let entry_lo = parse_i128(req_tok(args, 2, line)?, line)?;
    let delta_max = parse_i128(req_tok(args, 4, line)?, line)?;
    if entry_lo >= 0 && delta_max <= -1 {
        Ok(CertRule::WhileTerm {
            measure: measure.to_string(),
            entry_lo,
            delta_max,
            line,
        })
    } else {
        Err(err(
            line,
            format!(
                "WHILE_TERM failed: requires entry_lo>=0 and delta_max<=-1, got ({entry_lo}, {delta_max})"
            ),
        ))
    }
}

/// RULE BOUNDS_SMT <buf> VC_SHA256 <64-hex>
fn check_bounds_smt(args: &[&str], line: usize) -> Result<CertRule, CheckError> {
    let buf = req_tok(args, 0, line)?;
    if req_tok(args, 1, line)? != "VC_SHA256" {
        return Err(err(line, "malformed BOUNDS_SMT witness (expected VC_SHA256)"));
    }
    let vc_sha = req_tok(args, 2, line)?;
    if vc_sha.len() != 64 || !vc_sha.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(err(line, "BOUNDS_SMT requires valid 64-hex VC_SHA256"));
    }
    Ok(CertRule::BoundsSmt {
        buf: buf.to_string(),
        vc_sha256: vc_sha.to_string(),
        line,
    })
}

fn req_tok<'a>(tokens: &'a [&'a str], idx: usize, line: usize) -> Result<&'a str, CheckError> {
    tokens
        .get(idx)
        .copied()
        .ok_or_else(|| err(line, format!("missing token at position {idx}")))
}

fn parse_i128(s: &str, line: usize) -> Result<i128, CheckError> {
    s.parse::<i128>()
        .map_err(|_| err(line, format!("invalid integer `{s}`")))
}

fn parse_u(s: &str, line: usize) -> Result<usize, CheckError> {
    s.parse::<usize>()
        .map_err(|_| err(line, format!("invalid unsigned integer `{s}`")))
}

fn err(line: usize, message: impl Into<String>) -> CheckError {
    CheckError {
        line,
        message: message.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundle_digest_reuse_still_checks_certificate_and_witnesses() {
        let text = "pyvir v1 module test
fn id(n: i64) -> i64 {
  requires (n >= 1);
  return n;
}
";
        let input = PyvirInput::new(text);
        let digest = input.sha256();
        let cert = format!(
            "NYTRO_CERT v1\nMODULE test\nPYVIR_SHA256 {digest}\n\
             FUNC id OBLIGATIONS 1\nRULE NON_VACUOUS WITNESS n=1 CHECKS n>=1\nEND_FUNC\n"
        );
        let report = input.verify_certificate(&cert).unwrap();
        assert_eq!(report, verify_certificate(&cert, Some(text)).unwrap());
        assert!(report.semantic_witnesses_bound);

        let wrong = cert.replace(digest, &"0".repeat(64));
        let error = input.verify_certificate(&wrong).unwrap_err();
        assert!(error.message.contains("PyVIR SHA-256 mismatch"));
        let forged = cert.replace("n=1 CHECKS n>=1", "n=0 CHECKS n>=0");
        assert!(verify_certificate(&forged, None).is_ok());
        assert!(input.verify_certificate(&forged).is_err());
        assert!(PyvirInput::new("other bytes").verify_certificate(&cert).is_err());
    }

    #[test]
    fn accepts_valid_certificate_and_rejects_forged_overflow_or_vacuity() {
        let pyvir = "\
pyvir v1 module test
fn add_safe(a: Slice[i64], n: i64) -> i64 {
  requires (n >= 1);
  requires (n <= 1000);
  requires (len(a) == n);
  requires all_in(a, 0, 1000000);
  let v: i64 = (a[0] * n);
  return v;
}
";
        let digest = sha256::sha256_hex(pyvir.as_bytes());
        let valid = format!(
            "NYTRO_CERT v1\n\
             MODULE test\n\
             PYVIR_SHA256 {digest}\n\
             FUNC add_safe OBLIGATIONS 3\n\
             RULE NON_VACUOUS WITNESS len_a=1,n=1 CHECKS n>=1;n<=1000;len_a==n\n\
             RULE BOUNDS_INT a LO 0 HI 0 LEN_MIN 1\n\
             RULE OVERFLOW_INT mul A 0 1000000 B 1 1000 TARGET -9223372036854775808 9223372036854775807\n\
             END_FUNC\n"
        );
        let rep = verify_certificate(&valid, Some(pyvir)).unwrap();
        assert_eq!(rep.obligations_checked, 3);
        assert!(rep.pyvir_binding_verified);
        assert!(rep.completeness_audited);
        assert!(rep.semantic_witnesses_bound);

        // Forged overflow (10^10 * 10^10 overflows i64!) -> MUST BE REJECTED
        let forged_ovf = format!(
            "NYTRO_CERT v1\n\
             MODULE test\n\
             PYVIR_SHA256 {digest}\n\
             FUNC bad OBLIGATIONS 2\n\
             RULE NON_VACUOUS WITNESS n=1 CHECKS n>=0\n\
             RULE OVERFLOW_INT mul A 0 10000000000 B 0 10000000000 TARGET -9223372036854775808 9223372036854775807\n\
             END_FUNC\n"
        );
        assert!(verify_certificate(&forged_ovf, None).is_err());

        // Tampered PyVIR hash -> MUST BE REJECTED
        assert!(verify_certificate(&valid, Some("tampered pyvir")).is_err());

        // Higham 4-lane SIMD reduction check: valid tol=1e-10 passes, forged tol=1e-15 rejected!
        let valid_fp = format!(
            "NYTRO_CERT v1\nMODULE test\nPYVIR_SHA256 {digest}\n\
             FUNC rms OBLIGATIONS 2\n\
             RULE NON_VACUOUS WITNESS len_x=1 CHECKS len_x>=1;len_x<=1000000\n\
             RULE FLOAT_REASSOC_HIGHAM MAX_N 1000000 LANES 4 TOL 1e-10\n\
             END_FUNC\n"
        );
        assert!(verify_certificate(&valid_fp, None).is_ok());

        let forged_fp = format!(
            "NYTRO_CERT v1\nMODULE test\nPYVIR_SHA256 {digest}\n\
             FUNC rms OBLIGATIONS 2\n\
             RULE NON_VACUOUS WITNESS len_x=1 CHECKS len_x>=1;len_x<=1000000\n\
             RULE FLOAT_REASSOC_HIGHAM MAX_N 1000000 LANES 4 TOL 1e-15\n\
             END_FUNC\n"
        );
        assert!(verify_certificate(&forged_fp, None).is_err());
    }

    #[test]
    fn rejects_omitted_bounds_overflow_precond_and_gpu_obligations() {
        let pyvir = "\
pyvir v1 module audit_test
fn kernel(x: Slice[i64], out: MutSlice[i64]) -> i64 {
  requires (len(x) >= 1);
  requires (len(x) <= 1000);
  requires (len(out) == len(x));
  requires all_in(x, 0, 1000);
  requires gpu_grid(len(x));
  ensures (result >= 1);
  let n: i64 = len(x);
  for i in range(0, n) {
    out[i] = (x[i] + 1);
  }
  return n;
}
";
        let digest = sha256::sha256_hex(pyvir.as_bytes());
        let complete = format!(
            "NYTRO_CERT v1\nMODULE audit_test\nPYVIR_SHA256 {digest}\n\
             FUNC kernel OBLIGATIONS 6\n\
             RULE NON_VACUOUS WITNESS len_out=1,len_x=1 CHECKS len_x>=1;len_x<=1000;len_out==len_x\n\
             RULE BOUNDS_REL out IDX_LO 0 OFF 0 UPPER_SLACK 1\n\
             RULE BOUNDS_REL x IDX_LO 0 OFF 0 UPPER_SLACK 1\n\
             RULE OVERFLOW_INT add A 0 1000 B 1 1 TARGET -9223372036854775808 9223372036854775807\n\
             RULE GPU_RACE_FREE out INJECTIVE_MAP 1\n\
             RULE POST_INT OP ge BOUND 1 RET 1 1000\n\
             END_FUNC\n"
        );
        assert!(verify_certificate(&complete, Some(pyvir)).is_ok());

        // 1. Omitted BOUNDS_REL on `x`
        let omit_bounds = format!(
            "NYTRO_CERT v1\nMODULE audit_test\nPYVIR_SHA256 {digest}\n\
             FUNC kernel OBLIGATIONS 5\n\
             RULE NON_VACUOUS WITNESS len_out=1,len_x=1 CHECKS len_x>=1;len_x<=1000;len_out==len_x\n\
             RULE BOUNDS_REL out IDX_LO 0 OFF 0 UPPER_SLACK 1\n\
             RULE OVERFLOW_INT add A 0 1000 B 1 1 TARGET -9223372036854775808 9223372036854775807\n\
             RULE GPU_RACE_FREE out INJECTIVE_MAP 1\n\
             RULE POST_INT OP ge BOUND 1 RET 1 1000\n\
             END_FUNC\n"
        );
        let e1 = verify_certificate(&omit_bounds, Some(pyvir)).unwrap_err();
        assert!(e1.message.contains("OBLIGATION_OMITTED"), "unexpected: {e1}");

        // 2. Omitted OVERFLOW_INT
        let omit_ovf = format!(
            "NYTRO_CERT v1\nMODULE audit_test\nPYVIR_SHA256 {digest}\n\
             FUNC kernel OBLIGATIONS 5\n\
             RULE NON_VACUOUS WITNESS len_out=1,len_x=1 CHECKS len_x>=1;len_x<=1000;len_out==len_x\n\
             RULE BOUNDS_REL out IDX_LO 0 OFF 0 UPPER_SLACK 1\n\
             RULE BOUNDS_REL x IDX_LO 0 OFF 0 UPPER_SLACK 1\n\
             RULE GPU_RACE_FREE out INJECTIVE_MAP 1\n\
             RULE POST_INT OP ge BOUND 1 RET 1 1000\n\
             END_FUNC\n"
        );
        let e2 = verify_certificate(&omit_ovf, Some(pyvir)).unwrap_err();
        assert!(e2.message.contains("OBLIGATION_OMITTED"), "unexpected: {e2}");

        // 3. Dropped precondition from NON_VACUOUS CHECKS
        let drop_pre = format!(
            "NYTRO_CERT v1\nMODULE audit_test\nPYVIR_SHA256 {digest}\n\
             FUNC kernel OBLIGATIONS 6\n\
             RULE NON_VACUOUS WITNESS len_out=1,len_x=1 CHECKS len_x>=1;len_out==len_x\n\
             RULE BOUNDS_REL out IDX_LO 0 OFF 0 UPPER_SLACK 1\n\
             RULE BOUNDS_REL x IDX_LO 0 OFF 0 UPPER_SLACK 1\n\
             RULE OVERFLOW_INT add A 0 1000 B 1 1 TARGET -9223372036854775808 9223372036854775807\n\
             RULE GPU_RACE_FREE out INJECTIVE_MAP 1\n\
             RULE POST_INT OP ge BOUND 1 RET 1 1000\n\
             END_FUNC\n"
        );
        let e3 = verify_certificate(&drop_pre, Some(pyvir)).unwrap_err();
        assert!(e3.message.contains("OBLIGATION_OMITTED"), "unexpected: {e3}");

        // 4. Omitted GPU_RACE_FREE
        let omit_gpu = format!(
            "NYTRO_CERT v1\nMODULE audit_test\nPYVIR_SHA256 {digest}\n\
             FUNC kernel OBLIGATIONS 5\n\
             RULE NON_VACUOUS WITNESS len_out=1,len_x=1 CHECKS len_x>=1;len_x<=1000;len_out==len_x\n\
             RULE BOUNDS_REL out IDX_LO 0 OFF 0 UPPER_SLACK 1\n\
             RULE BOUNDS_REL x IDX_LO 0 OFF 0 UPPER_SLACK 1\n\
             RULE OVERFLOW_INT add A 0 1000 B 1 1 TARGET -9223372036854775808 9223372036854775807\n\
             RULE POST_INT OP ge BOUND 1 RET 1 1000\n\
             END_FUNC\n"
        );
        let e4 = verify_certificate(&omit_gpu, Some(pyvir)).unwrap_err();
        assert!(e4.message.contains("OBLIGATION_OMITTED"), "unexpected: {e4}");

        // 5. Omitted POST_INT
        let omit_post = format!(
            "NYTRO_CERT v1\nMODULE audit_test\nPYVIR_SHA256 {digest}\n\
             FUNC kernel OBLIGATIONS 5\n\
             RULE NON_VACUOUS WITNESS len_out=1,len_x=1 CHECKS len_x>=1;len_x<=1000;len_out==len_x\n\
             RULE BOUNDS_REL out IDX_LO 0 OFF 0 UPPER_SLACK 1\n\
             RULE BOUNDS_REL x IDX_LO 0 OFF 0 UPPER_SLACK 1\n\
             RULE OVERFLOW_INT add A 0 1000 B 1 1 TARGET -9223372036854775808 9223372036854775807\n\
             RULE GPU_RACE_FREE out INJECTIVE_MAP 1\n\
             END_FUNC\n"
        );
        let e5 = verify_certificate(&omit_post, Some(pyvir)).unwrap_err();
        assert!(e5.message.contains("OBLIGATION_OMITTED"), "unexpected: {e5}");

        // 6. Write to read-only Slice in PyVIR -> IMMUTABLE_WRITE_IN_PYVIR
        let ro_pyvir = "\
pyvir v1 module ro_test
fn bad_write(x: Slice[f64]) -> i64 {
  requires (len(x) >= 1);
  x[0] = 1.00000000000000000e0;
  return 0;
}
";
        let ro_dig = sha256::sha256_hex(ro_pyvir.as_bytes());
        let ro_cert = format!(
            "NYTRO_CERT v1\nMODULE ro_test\nPYVIR_SHA256 {ro_dig}\n\
             FUNC bad_write OBLIGATIONS 2\n\
             RULE NON_VACUOUS WITNESS len_x=1 CHECKS len_x>=1\n\
             RULE BOUNDS_INT x LO 0 HI 0 LEN_MIN 1\n\
             END_FUNC\n"
        );
        let e6 = verify_certificate(&ro_cert, Some(ro_pyvir)).unwrap_err();
        assert!(e6.message.contains("IMMUTABLE_WRITE_IN_PYVIR"), "unexpected: {e6}");
    }

    #[test]
    fn rejects_fabricated_witnesses_and_swapped_rules() {
        // Attack 1: OOB read `x[999]` disguised with fabricated `BOUNDS_INT x LO 0 HI 0 LEN_MIN 1`!
        let oob_pyvir = "\
pyvir v1 module fab_oob
fn bad(x: Slice[f64]) -> f64 {
  requires (len(x) >= 1);
  return x[999];
}
";
        let d1 = sha256::sha256_hex(oob_pyvir.as_bytes());
        let c1 = format!(
            "NYTRO_CERT v1\nMODULE fab_oob\nPYVIR_SHA256 {d1}\n\
             FUNC bad OBLIGATIONS 2\n\
             RULE NON_VACUOUS WITNESS len_x=1 CHECKS len_x>=1\n\
             RULE BOUNDS_INT x LO 0 HI 0 LEN_MIN 1\n\
             END_FUNC\n"
        );
        let err1 = verify_certificate(&c1, Some(oob_pyvir)).unwrap_err();
        assert!(err1.message.contains("WITNESS_FABRICATED"), "unexpected: {err1}");

        // Attack 2: Off-by-one `x[(i + 1)]` disguised with fabricated `BOUNDS_REL x IDX_LO 0 OFF 0 UPPER_SLACK 1`!
        let rel_pyvir = "\
pyvir v1 module fab_rel
fn bad_rel(x: Slice[f64]) -> f64 {
  requires (len(x) >= 1);
  let n: i64 = len(x);
  let s: f64 = 0.00000000000000000e0;
  for i in range(0, n) {
    s += x[(i + 1)];
  }
  return s;
}
";
        let d2 = sha256::sha256_hex(rel_pyvir.as_bytes());
        let c2 = format!(
            "NYTRO_CERT v1\nMODULE fab_rel\nPYVIR_SHA256 {d2}\n\
             FUNC bad_rel OBLIGATIONS 3\n\
             RULE NON_VACUOUS WITNESS len_x=1 CHECKS len_x>=1\n\
             RULE OVERFLOW_INT add A 0 999999999 B 1 1 TARGET -9223372036854775808 9223372036854775807\n\
             RULE BOUNDS_REL x IDX_LO 0 OFF 0 UPPER_SLACK 1\n\
             END_FUNC\n"
        );
        let err2 = verify_certificate(&c2, Some(rel_pyvir)).unwrap_err();
        assert!(err2.message.contains("WITNESS_FABRICATED"), "unexpected: {err2}");

        // Attack 3: Unbounded `a[0] * b[0]` disguised with fabricated `OVERFLOW_INT mul A 0 10 B 0 10`!
        let ovf_pyvir = "\
pyvir v1 module fab_ovf
fn bad_mul(a: Slice[i64], b: Slice[i64]) -> i64 {
  requires (len(a) >= 1);
  requires (len(b) == len(a));
  return (a[0] * b[0]);
}
";
        let d3 = sha256::sha256_hex(ovf_pyvir.as_bytes());
        let c3 = format!(
            "NYTRO_CERT v1\nMODULE fab_ovf\nPYVIR_SHA256 {d3}\n\
             FUNC bad_mul OBLIGATIONS 4\n\
             RULE NON_VACUOUS WITNESS len_a=1,len_b=1 CHECKS len_a>=1;len_b==len_a\n\
             RULE BOUNDS_INT a LO 0 HI 0 LEN_MIN 1\n\
             RULE BOUNDS_INT b LO 0 HI 0 LEN_MIN 1\n\
             RULE OVERFLOW_INT mul A 0 10 B 0 10 TARGET -9223372036854775808 9223372036854775807\n\
             END_FUNC\n"
        );
        let err3 = verify_certificate(&c3, Some(ovf_pyvir)).unwrap_err();
        assert!(err3.message.contains("WITNESS_FABRICATED"), "unexpected: {err3}");

        // Attack 4: GPU write race `out[0] = x[tid]` disguised with fabricated `GPU_RACE_FREE out INJECTIVE_MAP 1`!
        let gpu_pyvir = "\
pyvir v1 module fab_gpu
fn bad_gpu(x: Slice[f64], out: MutSlice[f64]) -> i64 {
  requires (len(x) >= 1);
  requires (len(out) == len(x));
  requires gpu_grid(len(x));
  let n: i64 = len(x);
  for tid in range(0, n) {
    out[0] = x[tid];
  }
  return n;
}
";
        let d4 = sha256::sha256_hex(gpu_pyvir.as_bytes());
        let c4 = format!(
            "NYTRO_CERT v1\nMODULE fab_gpu\nPYVIR_SHA256 {d4}\n\
             FUNC bad_gpu OBLIGATIONS 4\n\
             RULE NON_VACUOUS WITNESS len_out=1,len_x=1 CHECKS len_x>=1;len_out==len_x\n\
             RULE BOUNDS_INT out LO 0 HI 0 LEN_MIN 1\n\
             RULE BOUNDS_REL x IDX_LO 0 OFF 0 UPPER_SLACK 1\n\
             RULE GPU_RACE_FREE out INJECTIVE_MAP 1\n\
             END_FUNC\n"
        );
        let err4 = verify_certificate(&c4, Some(gpu_pyvir)).unwrap_err();
        assert!(err4.message.contains("WITNESS_FABRICATED"), "unexpected: {err4}");

        // Attack 5: Higham tolerance forgery (PyVIR demands 1e-15, cert lies TOL 1e-10 & MAX_N 10)!
        let fp_pyvir = "\
pyvir v1 module fab_fp
fn bad_fp(x: Slice[f64]) -> f64 {
  requires (len(x) >= 1);
  requires (len(x) <= 1000000);
  requires fp_reassoc_tol(1.00000000000000008e-15);
  let n: i64 = len(x);
  let s: f64 = 0.00000000000000000e0;
  for i in range(0, n) {
    let v: f64 = x[i];
    s += (v * v);
  }
  return s;
}
";
        let d5 = sha256::sha256_hex(fp_pyvir.as_bytes());
        let c5 = format!(
            "NYTRO_CERT v1\nMODULE fab_fp\nPYVIR_SHA256 {d5}\n\
             FUNC bad_fp OBLIGATIONS 3\n\
             RULE NON_VACUOUS WITNESS len_x=1 CHECKS len_x>=1;len_x<=1000000\n\
             RULE BOUNDS_REL x IDX_LO 0 OFF 0 UPPER_SLACK 1\n\
             RULE FLOAT_REASSOC_HIGHAM MAX_N 10 LANES 4 TOL 1e-10\n\
             END_FUNC\n"
        );
        let err5 = verify_certificate(&c5, Some(fp_pyvir)).unwrap_err();
        assert!(err5.message.contains("WITNESS_FABRICATED"), "unexpected: {err5}");

        // Attack 6: Fabricated POST_INT (`ensures (result >= 100); return 0;` lied as `BOUND 0`)!
        let post_pyvir = "\
pyvir v1 module fab_post
fn bad_post(n: i64) -> i64 {
  requires (n >= 0);
  ensures (result >= 100);
  return 0;
}
";
        let d6 = sha256::sha256_hex(post_pyvir.as_bytes());
        let c6 = format!(
            "NYTRO_CERT v1\nMODULE fab_post\nPYVIR_SHA256 {d6}\n\
             FUNC bad_post OBLIGATIONS 2\n\
             RULE NON_VACUOUS WITNESS n=0 CHECKS n>=0\n\
             RULE POST_INT OP ge BOUND 0 RET 0 0\n\
             END_FUNC\n"
        );
        let err6 = verify_certificate(&c6, Some(post_pyvir)).unwrap_err();
        assert!(err6.message.contains("WITNESS_FABRICATED"), "unexpected: {err6}");

        // Attack 7: Rule swapping (`BOUNDS_REL b` placed where `a[0]` is accessed and vice versa)!
        let swap_pyvir = "\
pyvir v1 module swap_test
fn two_reads(a: Slice[f64], b: Slice[f64]) -> f64 {
  requires (len(a) >= 1);
  requires (len(b) >= 1);
  return (a[0] + b[0]);
}
";
        let d7 = sha256::sha256_hex(swap_pyvir.as_bytes());
        let c7 = format!(
            "NYTRO_CERT v1\nMODULE swap_test\nPYVIR_SHA256 {d7}\n\
             FUNC two_reads OBLIGATIONS 3\n\
             RULE NON_VACUOUS WITNESS len_a=1,len_b=1 CHECKS len_a>=1;len_b>=1\n\
             RULE BOUNDS_INT b LO 0 HI 0 LEN_MIN 1\n\
             RULE BOUNDS_INT a LO 0 HI 0 LEN_MIN 1\n\
             END_FUNC\n"
        );
        let err7 = verify_certificate(&c7, Some(swap_pyvir)).unwrap_err();
        assert!(err7.message.contains("WITNESS_MISMATCH"), "unexpected: {err7}");
    }

    #[test]
    fn rejects_forged_and_omitted_par_race_free() {
        // 1. Valid race-free `prange` passes foundational witness binding
        let ok_pyvir = "\
pyvir v1 module par_ok
fn par_scale(x: Slice[f64], out: MutSlice[f64]) -> i64 {
  requires (len(x) >= 1);
  requires (len(out) == len(x));
  for i in prange(0, len(x)) {
    out[i] = (x[i] * 2.00000000000000000e0);
  }
  return len(x);
}
";
        let d_ok = sha256::sha256_hex(ok_pyvir.as_bytes());
        let c_ok = format!(
            "NYTRO_CERT v1\nMODULE par_ok\nPYVIR_SHA256 {d_ok}\n\
             FUNC par_scale OBLIGATIONS 4\n\
             RULE NON_VACUOUS WITNESS len_x=1,len_out=1 CHECKS len_x>=1;len_out==len_x\n\
             RULE BOUNDS_REL out IDX_LO 0 OFF 0 UPPER_SLACK 1\n\
             RULE BOUNDS_REL x IDX_LO 0 OFF 0 UPPER_SLACK 1\n\
             RULE PAR_RACE_FREE out AXIS 1d VAR i\n\
             END_FUNC\n"
        );
        let rep = verify_certificate(&c_ok, Some(ok_pyvir)).expect("valid PAR_RACE_FREE cert must pass");
        assert!(rep.semantic_witnesses_bound);

        // 2. Omitted PAR_RACE_FREE rejected (`OBLIGATION_OMITTED`)
        let c_omit = format!(
            "NYTRO_CERT v1\nMODULE par_ok\nPYVIR_SHA256 {d_ok}\n\
             FUNC par_scale OBLIGATIONS 3\n\
             RULE NON_VACUOUS WITNESS len_x=1,len_out=1 CHECKS len_x>=1;len_out==len_x\n\
             RULE BOUNDS_REL out IDX_LO 0 OFF 0 UPPER_SLACK 1\n\
             RULE BOUNDS_REL x IDX_LO 0 OFF 0 UPPER_SLACK 1\n\
             END_FUNC\n"
        );
        let err_omit = verify_certificate(&c_omit, Some(ok_pyvir)).unwrap_err();
        assert!(err_omit.message.contains("OBLIGATION_OMITTED"), "unexpected: {err_omit}");

        // 3. Fabricated PAR_RACE_FREE on racy write `out[0] = x[i]` rejected (`WITNESS_FABRICATED`)
        let race_pyvir = "\
pyvir v1 module par_race
fn racy_write(x: Slice[f64], out: MutSlice[f64]) -> i64 {
  requires (len(x) >= 1);
  requires (len(out) == len(x));
  for i in prange(0, len(x)) {
    out[0] = x[i];
  }
  return len(x);
}
";
        let d_race = sha256::sha256_hex(race_pyvir.as_bytes());
        let c_race = format!(
            "NYTRO_CERT v1\nMODULE par_race\nPYVIR_SHA256 {d_race}\n\
             FUNC racy_write OBLIGATIONS 4\n\
             RULE NON_VACUOUS WITNESS len_x=1,len_out=1 CHECKS len_x>=1;len_out==len_x\n\
             RULE BOUNDS_INT out LO 0 HI 0 LEN_MIN 1\n\
             RULE BOUNDS_REL x IDX_LO 0 OFF 0 UPPER_SLACK 1\n\
             RULE PAR_RACE_FREE out AXIS 1d VAR i\n\
             END_FUNC\n"
        );
        let err_race = verify_certificate(&c_race, Some(race_pyvir)).unwrap_err();
        assert!(err_race.message.contains("WITNESS_FABRICATED"), "unexpected: {err_race}");

        // 4. Thread-private `LocalArray` declared INSIDE `prange` is race-free; outer `LocalArray` race is still rejected!
        let priv_la_pyvir = "\
pyvir v1 module par_priv_la
fn par_priv(x: Slice[i64], out: MutSlice[i64]) -> i64 {
  requires (len(x) >= 1);
  requires (len(out) == len(x));
  for i in prange(0, len(x)) {
    local_array tmp: i64[4];
    tmp[0] = x[i];
    out[i] = tmp[0];
  }
  return len(x);
}
";
        let d_priv = sha256::sha256_hex(priv_la_pyvir.as_bytes());
        let c_priv = format!(
            "NYTRO_CERT v1\nMODULE par_priv_la\nPYVIR_SHA256 {d_priv}\n\
             FUNC par_priv OBLIGATIONS 6\n\
             RULE NON_VACUOUS WITNESS len_x=1,len_out=1 CHECKS len_x>=1;len_out==len_x\n\
             RULE BOUNDS_INT tmp LO 0 HI 0 LEN_MIN 4\n\
             RULE BOUNDS_REL x IDX_LO 0 OFF 0 UPPER_SLACK 1\n\
             RULE BOUNDS_REL out IDX_LO 0 OFF 0 UPPER_SLACK 1\n\
             RULE BOUNDS_INT tmp LO 0 HI 0 LEN_MIN 4\n\
             RULE PAR_RACE_FREE out AXIS 1d VAR i\n\
             END_FUNC\n"
        );
        let rep_priv = verify_certificate(&c_priv, Some(priv_la_pyvir))
            .expect("thread-private LocalArray inside prange must pass");
        assert!(rep_priv.semantic_witnesses_bound);

        let outer_la_race_pyvir = "\
pyvir v1 module par_outer_la
fn par_outer(x: Slice[i64], out: MutSlice[i64]) -> i64 {
  requires (len(x) >= 1);
  requires (len(out) == len(x));
  local_array tmp: i64[4];
  for i in prange(0, len(x)) {
    tmp[0] = x[i];
    out[i] = tmp[0];
  }
  return len(x);
}
";
        let d_outer = sha256::sha256_hex(outer_la_race_pyvir.as_bytes());
        let c_outer = format!(
            "NYTRO_CERT v1\nMODULE par_outer_la\nPYVIR_SHA256 {d_outer}\n\
             FUNC par_outer OBLIGATIONS 6\n\
             RULE NON_VACUOUS WITNESS len_x=1,len_out=1 CHECKS len_x>=1;len_out==len_x\n\
             RULE BOUNDS_INT tmp LO 0 HI 0 LEN_MIN 4\n\
             RULE BOUNDS_REL x IDX_LO 0 OFF 0 UPPER_SLACK 1\n\
             RULE BOUNDS_REL out IDX_LO 0 OFF 0 UPPER_SLACK 1\n\
             RULE BOUNDS_INT tmp LO 0 HI 0 LEN_MIN 4\n\
             RULE PAR_RACE_FREE out AXIS 1d VAR i\n\
             END_FUNC\n"
        );
        let err_outer = verify_certificate(&c_outer, Some(outer_la_race_pyvir)).unwrap_err();
        assert!(err_outer.message.contains("WITNESS_FABRICATED"), "unexpected: {err_outer}");
    }

    #[test]
    fn rejects_forged_and_omitted_bounds_3d_and_log_domain() {
        // 1. Valid 3D + log + prange kernel passes foundational witness binding
        let ok_pyvir = "\
pyvir v1 module t3d_ok
fn log_exp_3d(x: Slice3D[f32], out: MutSlice3D[f32]) -> i64 {
  requires (dim0(x) >= 1);
  requires (dim1(x) >= 1);
  requires (dim2(x) >= 1);
  requires (dim0(out) == dim0(x));
  requires (dim1(out) == dim1(x));
  requires (dim2(out) == dim2(x));
  for h in prange(0, dim0(x)) {
    for i in range(0, dim1(x)) {
      for d in range(0, dim2(x)) {
        out[h, i, d] = log(exp(x[h, i, d]));
      }
    }
  }
  return dim0(x);
}
";
        let d_ok = sha256::sha256_hex(ok_pyvir.as_bytes());
        let c_ok = format!(
            "NYTRO_CERT v1\nMODULE t3d_ok\nPYVIR_SHA256 {d_ok}\n\
             FUNC log_exp_3d OBLIGATIONS 5\n\
             RULE NON_VACUOUS WITNESS dim0_x=1,dim1_x=1,dim2_x=1,dim0_out=1,dim1_out=1,dim2_out=1 CHECKS dim0_x>=1;dim1_x>=1;dim2_x>=1;dim0_out==dim0_x;dim1_out==dim1_x;dim2_out==dim2_x\n\
             RULE BOUNDS_3D out D0_LO 0 D0_SLACK 1 D1_LO 0 D1_SLACK 1 D2_LO 0 D2_SLACK 1\n\
             RULE BOUNDS_3D x D0_LO 0 D0_SLACK 1 D1_LO 0 D1_SLACK 1 D2_LO 0 D2_SLACK 1\n\
             RULE LOG_DOMAIN_F64 SIGN STRICT_POS\n\
             RULE PAR_RACE_FREE out AXIS d0 VAR h\n\
             END_FUNC\n"
        );
        let rep = verify_certificate(&c_ok, Some(ok_pyvir)).expect("valid 3D+log cert must pass");
        assert!(rep.semantic_witnesses_bound);

        // 2. Omitted LOG_DOMAIN_F64 rejected (`OBLIGATION_OMITTED` / `WITNESS_MISMATCH`)
        let c_omit_log = format!(
            "NYTRO_CERT v1\nMODULE t3d_ok\nPYVIR_SHA256 {d_ok}\n\
             FUNC log_exp_3d OBLIGATIONS 4\n\
             RULE NON_VACUOUS WITNESS dim0_x=1,dim1_x=1,dim2_x=1,dim0_out=1,dim1_out=1,dim2_out=1 CHECKS dim0_x>=1;dim1_x>=1;dim2_x>=1;dim0_out==dim0_x;dim1_out==dim1_x;dim2_out==dim2_x\n\
             RULE BOUNDS_3D out D0_LO 0 D0_SLACK 1 D1_LO 0 D1_SLACK 1 D2_LO 0 D2_SLACK 1\n\
             RULE BOUNDS_3D x D0_LO 0 D0_SLACK 1 D1_LO 0 D1_SLACK 1 D2_LO 0 D2_SLACK 1\n\
             RULE PAR_RACE_FREE out AXIS d0 VAR h\n\
             END_FUNC\n"
        );
        let err_omit_log = verify_certificate(&c_omit_log, Some(ok_pyvir)).unwrap_err();
        assert!(
            err_omit_log.message.contains("WITNESS_MISMATCH") || err_omit_log.message.contains("OBLIGATION_OMITTED"),
            "unexpected: {err_omit_log}"
        );

        // 3. Fabricated LOG_DOMAIN_F64 on arbitrary float `log(x[h, i, d])` rejected (`WITNESS_FABRICATED`)
        let bad_log_pyvir = "\
pyvir v1 module bad_log
fn bad(x: f64) -> f64 {
  requires (x >= 0.00000000000000000e0);
  return log(x);
}
";
        let d_bad = sha256::sha256_hex(bad_log_pyvir.as_bytes());
        let c_bad = format!(
            "NYTRO_CERT v1\nMODULE bad_log\nPYVIR_SHA256 {d_bad}\n\
             FUNC bad OBLIGATIONS 2\n\
             RULE NON_VACUOUS WITNESS EMPTY CHECKS NONE\n\
             RULE LOG_DOMAIN_F64 SIGN STRICT_POS\n\
             END_FUNC\n"
        );
        let err_bad = verify_certificate(&c_bad, Some(bad_log_pyvir)).unwrap_err();
        assert!(err_bad.message.contains("WITNESS_FABRICATED"), "unexpected: {err_bad}");
    }

    #[test]
    fn rejects_forged_and_omitted_div_bound_and_vacuous_gqa() {
        // 1. Valid GQA head-group division `kv_h = h // kv_groups` with `dim0(q) == dim0(k) * kv_groups`
        let ok_pyvir = "\
pyvir v1 module gqa_ok
fn gqa_read(q: Slice3D[f32], k: Slice3D[f32], kv_groups: i64) -> f32 {
  requires (dim0(q) >= 1);
  requires (dim1(q) >= 1);
  requires (dim2(q) >= 1);
  requires (dim0(k) >= 1);
  requires (dim1(k) == dim1(q));
  requires (dim2(k) == dim2(q));
  requires (kv_groups >= 1);
  requires (dim0(q) == (dim0(k) * kv_groups));
  let s: f32 = f32(0.00000000000000000e0);
  for h in range(0, dim0(q)) {
    let kv_h: i64 = (h // kv_groups);
    s = (s + (q[h, 0, 0] * k[kv_h, 0, 0]));
  }
  return s;
}
";
        let d_ok = sha256::sha256_hex(ok_pyvir.as_bytes());
        let c_ok = format!(
            "NYTRO_CERT v1\nMODULE gqa_ok\nPYVIR_SHA256 {d_ok}\n\
             FUNC gqa_read OBLIGATIONS 5\n\
             RULE NON_VACUOUS WITNESS dim0_k=1,dim0_q=1,dim1_k=1,dim1_q=1,dim2_k=1,dim2_q=1,kv_groups=1 CHECKS dim0_q>=1;dim1_q>=1;dim2_q>=1;dim0_k>=1;dim1_k==dim1_q;dim2_k==dim2_q;kv_groups>=1;dim0_q==dim0_k*kv_groups\n\
             RULE DIV_NONZERO_INT LO 1 HI 1000000000\n\
             RULE DIV_BOUND kv_h NUM_LO 0 DEN_LO 1 NUM_CAP dim0_q QUOT_CAP dim0_k\n\
             RULE BOUNDS_3D q D0_LO 0 D0_SLACK 1 D1_LO 0 D1_SLACK 1 D2_LO 0 D2_SLACK 1\n\
             RULE BOUNDS_3D k D0_LO 0 D0_SLACK 1 D1_LO 0 D1_SLACK 1 D2_LO 0 D2_SLACK 1\n\
             END_FUNC\n"
        );
        let rep = verify_certificate(&c_ok, Some(ok_pyvir)).expect("valid GQA DIV_BOUND cert must pass");
        assert!(rep.semantic_witnesses_bound);

        // 2. Omitted DIV_BOUND rejected (`OBLIGATION_OMITTED`)
        let c_omit = format!(
            "NYTRO_CERT v1\nMODULE gqa_ok\nPYVIR_SHA256 {d_ok}\n\
             FUNC gqa_read OBLIGATIONS 4\n\
             RULE NON_VACUOUS WITNESS dim0_k=1,dim0_q=1,dim1_k=1,dim1_q=1,dim2_k=1,dim2_q=1,kv_groups=1 CHECKS dim0_q>=1;dim1_q>=1;dim2_q>=1;dim0_k>=1;dim1_k==dim1_q;dim2_k==dim2_q;kv_groups>=1;dim0_q==dim0_k*kv_groups\n\
             RULE DIV_NONZERO_INT LO 1 HI 1000000000\n\
             RULE BOUNDS_3D q D0_LO 0 D0_SLACK 1 D1_LO 0 D1_SLACK 1 D2_LO 0 D2_SLACK 1\n\
             RULE BOUNDS_3D k D0_LO 0 D0_SLACK 1 D1_LO 0 D1_SLACK 1 D2_LO 0 D2_SLACK 1\n\
             END_FUNC\n"
        );
        let err_omit = verify_certificate(&c_omit, Some(ok_pyvir)).unwrap_err();
        assert!(err_omit.message.contains("OBLIGATION_OMITTED"), "unexpected: {err_omit}");

        // 3. Fabricated DIV_BOUND without `dim0(q) == dim0(k) * kv_groups` rejected!
        let bad_pyvir = ok_pyvir.replace("  requires (dim0(q) == (dim0(k) * kv_groups));\n", "");
        let d_bad = sha256::sha256_hex(bad_pyvir.as_bytes());
        let c_fab = format!(
            "NYTRO_CERT v1\nMODULE gqa_ok\nPYVIR_SHA256 {d_bad}\n\
             FUNC gqa_read OBLIGATIONS 5\n\
             RULE NON_VACUOUS WITNESS dim0_k=1,dim0_q=1,dim1_k=1,dim1_q=1,dim2_k=1,dim2_q=1,kv_groups=1 CHECKS dim0_q>=1;dim1_q>=1;dim2_q>=1;dim0_k>=1;dim1_k==dim1_q;dim2_k==dim2_q;kv_groups>=1\n\
             RULE DIV_NONZERO_INT LO 1 HI 9223372036854775807\n\
             RULE DIV_BOUND kv_h NUM_LO 0 DEN_LO 1 NUM_CAP dim0_q QUOT_CAP dim0_k\n\
             RULE BOUNDS_3D q D0_LO 0 D0_SLACK 1 D1_LO 0 D1_SLACK 1 D2_LO 0 D2_SLACK 1\n\
             RULE BOUNDS_3D k D0_LO 0 D0_SLACK 1 D1_LO 0 D1_SLACK 1 D2_LO 0 D2_SLACK 1\n\
             END_FUNC\n"
        );
        let err_fab = verify_certificate(&c_fab, Some(&bad_pyvir)).unwrap_err();
        assert!(
            err_fab.message.contains("WITNESS_FABRICATED") || err_fab.message.contains("OBLIGATION_OMITTED"),
            "unexpected: {err_fab}"
        );
    }

    #[test]
    fn rejects_forged_and_omitted_while_term() {
        let ok_pyvir = "\
pyvir v1 module while_ok
fn count_down(n: i64) -> i64 {
  requires (n >= 0);
  requires (n <= 10000);
  let i: i64 = n;
  while (i > 0) {
    invariant (i >= 0);
    invariant (i <= n);
    decreases i;
    i = (i - 1);
  }
  return i;
}
";
        let d_ok = sha256::sha256_hex(ok_pyvir.as_bytes());
        let c_ok = format!(
            "NYTRO_CERT v1\nMODULE while_ok\nPYVIR_SHA256 {d_ok}\n\
             FUNC count_down OBLIGATIONS 3\n\
             RULE NON_VACUOUS WITNESS n=0 CHECKS n>=0;n<=10000\n\
             RULE OVERFLOW_INT sub A 1 10000 B 1 1 TARGET -9223372036854775808 9223372036854775807\n\
             RULE WHILE_TERM i ENTRY_LO 1 DELTA_MAX -1\n\
             END_FUNC\n"
        );
        let rep = verify_certificate(&c_ok, Some(ok_pyvir)).expect("valid WHILE_TERM cert must pass");
        assert!(rep.semantic_witnesses_bound);

        // 1. Forged DELTA_MAX 0 rejected by rule arithmetic
        let c_zero = c_ok.replace("DELTA_MAX -1", "DELTA_MAX 0");
        assert!(verify_certificate(&c_zero, Some(ok_pyvir)).is_err());

        // 2. Forged ENTRY_LO -1 rejected by rule arithmetic
        let c_neg = c_ok.replace("ENTRY_LO 1", "ENTRY_LO -1");
        assert!(verify_certificate(&c_neg, Some(ok_pyvir)).is_err());

        // 3. Omitted WHILE_TERM rejected by lockstep PyVIR audit
        let c_omit = format!(
            "NYTRO_CERT v1\nMODULE while_ok\nPYVIR_SHA256 {d_ok}\n\
             FUNC count_down OBLIGATIONS 2\n\
             RULE NON_VACUOUS WITNESS n=0 CHECKS n>=0;n<=10000\n\
             RULE OVERFLOW_INT sub A 1 10000 B 1 1 TARGET -9223372036854775808 9223372036854775807\n\
             END_FUNC\n"
        );
        let err_omit = verify_certificate(&c_omit, Some(ok_pyvir)).unwrap_err();
        assert!(err_omit.message.contains("OBLIGATION_OMITTED"), "unexpected: {err_omit}");

        // 4. Fabricated WHILE_TERM on an infinite loop (`i = (i + 0)`) rejected!
        let inf_pyvir = ok_pyvir.replace("i = (i - 1);", "i = (i + 0);");
        let d_inf = sha256::sha256_hex(inf_pyvir.as_bytes());
        let c_inf = format!(
            "NYTRO_CERT v1\nMODULE while_ok\nPYVIR_SHA256 {d_inf}\n\
             FUNC count_down OBLIGATIONS 3\n\
             RULE NON_VACUOUS WITNESS n=0 CHECKS n>=0;n<=10000\n\
             RULE OVERFLOW_INT add A 1 10000 B 0 0 TARGET -9223372036854775808 9223372036854775807\n\
             RULE WHILE_TERM i ENTRY_LO 1 DELTA_MAX -1\n\
             END_FUNC\n"
        );
        let err_inf = verify_certificate(&c_inf, Some(&inf_pyvir)).unwrap_err();
        assert!(err_inf.message.contains("WITNESS_FABRICATED"), "unexpected: {err_inf}");
    }

    #[test]
    fn rejects_forged_and_accepts_valid_bounds_smt() {
        // Forged BOUNDS_SMT with invalid hex length rejected at parse time
        let bad_hex = "NYTRO_CERT v1\nMODULE m\nPYVIR_SHA256 0000000000000000000000000000000000000000000000000000000000000000\n\
                       FUNC f OBLIGATIONS 2\n\
                       RULE NON_VACUOUS WITNESS EMPTY CHECKS NONE\n\
                       RULE BOUNDS_SMT buf VC_SHA256 not_a_sha\n\
                       END_FUNC\n";
        assert!(verify_certificate(bad_hex, None).is_err());

        // Forged BOUNDS_SMT on an actually OOB access (`buf[(head + i) % (cap + 1)]`) MUST be rejected!
        let oob_pyvir = "\
pyvir v1 module smt_oob
fn bad_ring(buf: Slice[i64], head: i64, cap: i64) -> i64 {
  requires (cap >= 1);
  requires (cap <= 1024);
  requires (len(buf) == cap);
  requires (head >= 0);
  requires (head <= 10000);
  let idx: i64 = (head % (cap + 1));
  return buf[idx];
}
";
        let d_oob = sha256::sha256_hex(oob_pyvir.as_bytes());
        let c_oob = format!(
            "NYTRO_CERT v1\nMODULE smt_oob\nPYVIR_SHA256 {d_oob}\n\
             FUNC bad_ring OBLIGATIONS 4\n\
             RULE NON_VACUOUS WITNESS cap=1,head=0,len_buf=1 CHECKS cap>=1;cap<=1024;len_buf==cap;head>=0;head<=10000\n\
             RULE OVERFLOW_INT add A 1 1024 B 1 1 TARGET -9223372036854775808 9223372036854775807\n\
             RULE DIV_NONZERO_INT LO 2 HI 1025\n\
             RULE BOUNDS_SMT buf VC_SHA256 0000000000000000000000000000000000000000000000000000000000000000\n\
             END_FUNC\n"
        );
        let err_oob = verify_certificate(&c_oob, Some(oob_pyvir)).unwrap_err();
        assert!(err_oob.message.contains("WITNESS_FABRICATED"), "unexpected: {err_oob}");
    }

    #[test]
    fn rejects_unproved_and_accepts_valid_symbolic_post_int() {
        // 1. Positive: `ensures (result <= len(x))` with `return len(x)` MUST pass.
        let ok_pyvir = "\
pyvir v1 module sym_post_ok
fn ok_len(x: Slice[i64]) -> i64 {
  ensures (result <= len(x));
  return len(x);
}
";
        let d_ok = sha256::sha256_hex(ok_pyvir.as_bytes());
        let c_ok = format!(
            "NYTRO_CERT v1\nMODULE sym_post_ok\nPYVIR_SHA256 {d_ok}\n\
             FUNC ok_len OBLIGATIONS 2\n\
             RULE NON_VACUOUS WITNESS len_x=0 CHECKS NONE\n\
             RULE POST_INT_REL OP le\n\
             END_FUNC\n"
        );
        verify_certificate(&c_ok, Some(ok_pyvir)).expect("valid symbolic ensures must verify");

        // 2. Negative (#78 reproducer): `ensures (result <= len(x))` with `return len(x) + 5` MUST fail closed!
        let bad_pyvir = "\
pyvir v1 module sym_post_bad
fn bad_len(x: Slice[i64]) -> i64 {
  requires (len(x) <= 1000000);
  ensures (result <= len(x));
  return (len(x) + 5);
}
";
        let d_bad = sha256::sha256_hex(bad_pyvir.as_bytes());
        let c_bad = format!(
            "NYTRO_CERT v1\nMODULE sym_post_bad\nPYVIR_SHA256 {d_bad}\n\
             FUNC bad_len OBLIGATIONS 3\n\
             RULE NON_VACUOUS WITNESS len_x=0 CHECKS len_x<=1000000\n\
             RULE OVERFLOW_INT add A 0 1000000 B 5 5 TARGET -9223372036854775808 9223372036854775807\n\
             RULE POST_INT_REL OP le\n\
             END_FUNC\n"
        );
        let err_bad = verify_certificate(&c_bad, Some(bad_pyvir)).unwrap_err();
        assert!(err_bad.message.contains("WITNESS_FABRICATED"), "unexpected: {err_bad}");

        // 3. Negative (omitted witness): omitting POST_INT_REL MUST fail closed!
        let c_omit = format!(
            "NYTRO_CERT v1\nMODULE sym_post_ok\nPYVIR_SHA256 {d_ok}\n\
             FUNC ok_len OBLIGATIONS 1\n\
             RULE NON_VACUOUS WITNESS len_x=0 CHECKS NONE\n\
             END_FUNC\n"
        );
        let err_omit = verify_certificate(&c_omit, Some(ok_pyvir)).unwrap_err();
        assert!(err_omit.message.contains("OBLIGATION_OMITTED"), "unexpected: {err_omit}");
    }
}
