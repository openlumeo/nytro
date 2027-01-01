//! Float postconditions (`ensures(result >= 0.0)` and the like) from Python source to checked certificate.

use nytro_checker::{sha256::sha256_hex, verify_certificate};
use nytro_cli::frontend::parse_python_module;
use nytro_cli::verifier::{VerifiedArtifacts, VerifyError, verify_module};

fn verify(src: &str) -> Result<VerifiedArtifacts, VerifyError> {
    verify_module(&parse_python_module("m", src).unwrap())
}

fn code(src: &str) -> &'static str {
    verify(src).expect_err(src).code
}

const SQUARE: &str = "@verified\ndef k(x: Slice[f64]) -> f64:\n    requires(len(x) >= 1)\n    requires(finite(x))\n    ensures(result >= 0.0)\n    return x[0] * x[0]\n";

/// Issue #76: NaN passed sign proofs.
#[test]
fn nan_input_needs_a_precondition() {
    let a = verify(SQUARE).unwrap();
    assert!(a.pyrcert_text.contains("RULE POST_F64 OP ge BOUND 0.00000000000000000e0 RET 0.00000000000000000e0 inf"), "{}", a.pyrcert_text);
    let e = verify(&SQUARE.replace("    requires(finite(x))\n", "")).expect_err("NaN * NaN >= 0.0 is false");
    assert_eq!(e.code, "POSTCONDITION");
    assert!(e.message.contains("or NaN") && e.suggestion.unwrap().contains("finite(x)"));
}

/// Issue #76: the sign from before the loop was trusted after it.
#[test]
fn loops_invalidate_stale_signs() {
    let src = |pre: &str, step: &str, op: &str| format!("@verified\ndef k(x: Slice[f64]) -> f64:\n    requires(len(x) >= 1)\n{pre}    ensures(result {op} 0.0)\n    s: f64 = 1.0\n    for i in range(0, len(x)):\n        {step}\n    return s\n");
    for op in [">", ">="] {
        assert_eq!(code(&src("", "s = -1.0", op)), "POSTCONDITION");
        assert_eq!(code(&src("", "s += x[i] * x[i]", op)), "POSTCONDITION");
        verify(&src("    requires(finite(x))\n", "s += x[i] * x[i]", op)).unwrap_or_else(|e| panic!("{}", e.message));
    }
    let w = "@verified\ndef k(n: i64) -> f64:\n    requires(n >= 0)\n    requires(n <= 100)\n    ensures(result > 0.0)\n    s: f64 = 1.0\n    i: i64 = 0\n    while i < n:\n        invariant(i >= 0)\n        invariant(i <= n)\n        decreases(n - i)\n        s = -1.0\n        i = i + 1\n    return s\n";
    assert_eq!(code(w), "POSTCONDITION");
    verify(&w.replace("s = -1.0", "s = 2.0")).unwrap_or_else(|e| panic!("{}", e.message));
}

#[test]
fn every_clause_form_is_proved_or_rejected() {
    let src = |ret: &str, ens: &str, body: &str| format!("@verified\ndef k(x: f64, y: f64) -> {ret}:\n    requires(finite(x))\n    requires(finite(y))\n    requires(x >= 1.0)\n    requires(x <= 2.0)\n    ensures({ens})\n    return {body}\n");
    for ens in ["result >= 1.0", "1.0 <= result", "result >= 1.0 and result <= 2.0", "result != 0.0"] {
        verify(&src("f64", ens, "x")).unwrap_or_else(|e| panic!("{ens}: {}", e.message));
    }
    for ens in ["result > 1.0", "2.0 > result", "result >= 1.0 and result < 2.0", "result == y", "result > 0.0 or result < 0.0"] {
        assert_eq!(code(&src("f64", ens, "x")), "POSTCONDITION", "{ens}");
    }
    let tuple = "Tuple[f64, f64]";
    verify(&src(tuple, "result[0] >= 1.0", "x, y")).unwrap_or_else(|e| panic!("{}", e.message));
    assert_eq!(code(&src(tuple, "result[1] >= 1.0", "x, y")), "POSTCONDITION");
    // The declared return type rounds: the smallest f64 becomes 0.0f.
    let tiny = "@verified\ndef k(x: f64) -> f32:\n    requires(x > 0.0)\n    requires(x <= 1.0)\n    ensures(result > 0.0)\n    return x\n";
    assert_eq!(code(tiny), "POSTCONDITION");
}

#[test]
fn domains_are_checked_inside_indices_and_after_underflow() {
    let src = |e: &str| format!("@verified\ndef k(x: f64, y: f64) -> f64:\n    requires(finite(x))\n    requires(finite(y))\n    requires(x > 0.0)\n    requires(y > 0.0)\n    return {e}\n");
    assert_eq!(code(&src("1.0 / exp(-x)")), "DIV_BY_ZERO");
    assert_eq!(code(&src("1.0 / (x * y)")), "DIV_BY_ZERO");
    assert_eq!(code(&src("log(x * y)")), "LOG_DOMAIN");
    assert_eq!(code(&src("sqrt(x - y)")), "SQRT_DOMAIN");
    for e in ["1.0 / (1.0 + exp(-x))", "log(max(x * y, 1e-300))", "sqrt(x * y)"] {
        verify(&src(e)).unwrap_or_else(|err| panic!("{e}: {}", err.message));
    }
    let idx = "@verified\ndef k(x: Slice[f64], b: f64) -> f64:\n    requires(len(x) == 1)\n    return x[i64(min(max(1.0 / b, 0.0), 0.0)) * 0]\n";
    assert_eq!(code(idx), "DIV_BY_ZERO");
}

/// The checker repeats the analysis, so edited certificates and edited kernels both fail.
#[test]
fn checker_rejects_forged_postconditions() {
    let good = verify(SQUARE).unwrap();
    verify_certificate(&good.pyrcert_text, Some(&good.pyvir_text)).unwrap();
    let evil = good.pyvir_text.replace("  requires finite(x);\n", "");
    assert_ne!(evil, good.pyvir_text);
    let cert = good.pyrcert_text.replace(&good.pyvir_sha256, &sha256_hex(evil.as_bytes()));
    let e = verify_certificate(&cert, Some(&evil)).expect_err("NaN input").to_string();
    assert!(e.contains("is not proved") && e.contains("or NaN"), "{e}");
    for (from, to, part) in [("RET 0.0", "RET 1.0", "range analysis gives"), ("RET 0.0", "RET -1.0", "does not entail"), ("OP ge", "OP gt", "does not entail")] {
        let forged = good.pyrcert_text.replace(from, to);
        assert_ne!(forged, good.pyrcert_text);
        let e = verify_certificate(&forged, Some(&good.pyvir_text)).expect_err(to).to_string();
        assert!(e.contains(part), "{to}: {e}");
    }
    let omitted: String = good.pyrcert_text.lines().filter(|l| !l.contains("POST_F64")).map(|l| format!("{l}\n")).collect();
    verify_certificate(&omitted, Some(&good.pyvir_text)).expect_err("rule left out");
}
