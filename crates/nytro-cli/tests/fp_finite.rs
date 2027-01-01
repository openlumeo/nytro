//! `ensures(finite(...))` from Python source to checked certificate.

use nytro_checker::{sha256::sha256_hex, verify_certificate};
use nytro_cli::frontend::parse_python_module;
use nytro_cli::verifier::{VerifiedArtifacts, VerifyError, verify_module};
use nytro_cli::vm::{VmVal, eval_function};

fn kernel(pre: &str, expr: &str) -> String {
    format!(
        "@verified\ndef k(x: Slice[f32], y: Slice[f32], out: MutSlice[f32]) -> i64:\n    requires(len(x) >= 1)\n    requires(len(y) == len(x))\n    requires(len(out) == len(x))\n{}    ensures(finite(out))\n    for i in range(0, len(x)):\n        out[i] = {expr}\n    return len(x)\n",
        pre.lines().map(|l| format!("    {}\n", l.trim())).collect::<String>()
    )
}

fn verify(src: &str) -> Result<VerifiedArtifacts, VerifyError> {
    verify_module(&parse_python_module("m", src).unwrap())
}

const FINITE: &str = "requires(finite(x))\nrequires(finite(y))";
const BOUNDED: &str = "requires(all_in(x, -1e12, 1e12))\nrequires(all_in(y, -1e12, 1e12))";

#[test]
fn unbounded_arithmetic_is_rejected_with_the_cause() {
    for (expr, part) in [
        ("x[i] * x[i]", "`(x[i] * x[i])` can overflow or be NaN in F32"),
        ("x[i] + y[i]", "`(x[i] + y[i])` can overflow or be NaN in F32"),
        ("f32(f64(x[i]) * f64(x[i]))", "can overflow or be NaN in F32"),
        ("exp(x[i])", "`exp(x[i])` can overflow"),
    ] {
        let e = verify(&kernel(FINITE, expr)).expect_err(expr);
        assert_eq!(e.code, "FP_NON_FINITE", "{expr}");
        assert!(e.message.contains(part), "{expr}: {}", e.message);
        assert!(e.suggestion.unwrap().contains("all_in"), "{expr}");
    }
}

#[test]
fn bounded_clamped_widened_and_guarded_values_are_accepted() {
    for (pre, expr) in [
        (BOUNDED, "x[i] * x[i] + y[i]"),
        (FINITE, "min(max(x[i] * x[i], f32(0.0)), f32(1e6))"),
        (FINITE, "f32(sqrt(f64(x[i]) * f64(x[i]) * 0.5))"),
        (FINITE, "exp(min(x[i], f32(80.0)))"),
    ] {
        let a = verify(&kernel(pre, expr)).unwrap_or_else(|e| panic!("{expr}: {}", e.message));
        assert!(a.pyrcert_text.contains("RULE FP_FINITE"));
    }
    let guarded = kernel(FINITE, "x[i]").replace("        out[i] = x[i]\n", "        s: f32 = x[i] * y[i]\n        if isfinite(s):\n            out[i] = s\n        else:\n            out[i] = f32(0.0)\n");
    verify(&guarded).unwrap_or_else(|e| panic!("{}", e.message));
}

#[test]
fn checker_rejects_a_forged_finite_certificate() {
    let good = verify(&kernel(BOUNDED, "x[i] * x[i]")).unwrap();
    verify_certificate(&good.pyrcert_text, Some(&good.pyvir_text)).unwrap();
    // The same certificate, moved to a kernel whose inputs reach 1e30.
    let evil = good.pyvir_text.replace("1.00000000000000000e12", "1.00000000000000002e30");
    assert_ne!(evil, good.pyvir_text);
    let cert = good.pyrcert_text.replace(&good.pyvir_sha256, &sha256_hex(evil.as_bytes()));
    let e = verify_certificate(&cert, Some(&evil)).expect_err("x * x overflows at 1e30");
    assert!(e.to_string().contains("can overflow"), "{e}");
}

#[test]
fn a_zero_guard_still_proves_division_when_nan_is_possible() {
    let src = "@verified\ndef k(a: Slice[f32]) -> f64:\n    requires(len(a) >= 1)\n    s: f64 = 0.0\n    for i in range(0, len(a)):\n        s += f64(a[i])\n    if s <= 0.0:\n        return 0.0\n    return 1.0 / s\n";
    assert!(verify(src).unwrap().pyrcert_text.contains("RULE DIV_NONZERO_F64 SIGN NONZERO"));
    let e = verify(&src.replace("s <= 0.0", "s < 0.0")).expect_err("s may be zero");
    assert_eq!(e.code, "DIV_BY_ZERO");
    // NaN passes the guard, so the sign is not proved.
    let e = verify(&src.replace("    s: f64 = 0.0\n", "    ensures(result >= 0.0)\n    s: f64 = 0.0\n").replace("1.0 / s", "s")).expect_err("NaN >= 0.0 is false");
    assert_eq!(e.code, "POSTCONDITION");
}

#[test]
fn float_all_in_is_checked_at_run_time() {
    let m = parse_python_module("m", &kernel(BOUNDED, "x[i] * x[i]")).unwrap();
    let run = |v: f32| eval_function(&m, "k", vec![VmVal::SliceF32(vec![1.0, v]), VmVal::SliceF32(vec![0.0; 2]), VmVal::SliceF32(vec![0.0; 2])]);
    assert!(run(1e12).is_ok());
    for v in [1.1e12, -1.1e12, f32::INFINITY, f32::NAN] {
        assert!(run(v).is_err(), "{v}");
    }
    let empty = BOUNDED.replace("-1e12, 1e12", "1.0, -1.0");
    assert_eq!(verify(&kernel(&empty, "x[i]")).expect_err("empty range").code, "SPEC_VACUOUS");
}
