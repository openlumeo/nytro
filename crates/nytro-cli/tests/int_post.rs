//! Integer postconditions (`ensures(result <= len(x))` and the like) from Python source to checked certificate.

use nytro_checker::{sha256::sha256_hex, verify_certificate};
use nytro_cli::frontend::parse_python_module;
use nytro_cli::verifier::{VerifiedArtifacts, VerifyError, verify_module};

fn verify(src: &str) -> Result<VerifiedArtifacts, VerifyError> {
    verify_module(&parse_python_module("m", src).unwrap())
}

/// A kernel over `x` and `n` with `ensures`, returning `ret`.
fn kernel(ret: &str, ensures: &str, body: &str) -> String {
    let body: String = body.lines().map(|l| format!("    {l}\n")).collect();
    format!("@verified\ndef k(x: Slice[i64], n: i64) -> {ret}:\n    requires(len(x) >= 1)\n    requires(len(x) <= 1000)\n    requires(n >= 0)\n    requires(n <= len(x))\n    ensures({ensures})\n{body}")
}

fn proves(ensures: &str, body: &str) -> VerifiedArtifacts {
    let src = kernel("i64", ensures, body);
    verify(&src).unwrap_or_else(|e| panic!("{src}\n{}", e.message))
}

fn refuses(ensures: &str, body: &str) -> VerifyError {
    let src = kernel("i64", ensures, body);
    let e = verify(&src).expect_err(&src);
    assert_eq!(e.code, "POSTCONDITION", "{src}\n{}", e.message);
    e
}

/// Issue #78: clauses against anything but a constant were ignored.
#[test]
fn symbolic_bounds_are_checked() {
    let e = refuses("result <= len(x)", "return len(x) + 5");
    assert!(e.message.contains("`result - len(x)` is in [5, 5]"), "{}", e.message);
    for ens in ["result <= len(x)", "len(x) >= result", "result == len(x)", "result > len(x) - 1", "0 <= result and result <= len(x)", "result >= n", "2 * result >= n + len(x)"] {
        proves(ens, "return len(x)");
    }
    for ens in ["result < len(x)", "len(x) > result", "result == n", "result != len(x)", "0 <= result and result <= n", "3 >= result"] {
        refuses(ens, "return len(x)");
    }
}

#[test]
fn counted_and_clamped_results() {
    let count = "c: i64 = 0\nfor i in range(0, len(x)):\n    if x[i] > 0:\n        c += 1\nreturn c";
    proves("result >= 0 and result <= len(x)", count);
    refuses("result >= 1", count);
    refuses("result < len(x)", count);
    proves("result <= n", "return min(max(x[0], 0), n)");
    refuses("result <= n", "return max(min(x[0], n), 1)");
    // Guards of this form hold in the JSON formatters.
    let guard = "pos: i64 = 0\nfor i in range(0, n):\n    if pos + 3 > len(x):\n        return -1\n    pos += 3\nreturn pos";
    proves("result >= -1 and result <= len(x)", guard);
    refuses("result >= 0", guard);
}

/// A fact from before a loop does not hold after the loop changed the variable.
#[test]
fn loops_invalidate_stale_relations() {
    refuses("result <= n", "m: i64 = n\nfor i in range(0, len(x)):\n    m = m + 1\nreturn m");
    refuses("result <= 1", "i: i64 = 0\nfor j in range(0, n):\n    i = i + 1\nreturn i");
    let w = |step: &str| format!("m: i64 = n\ni: i64 = 0\nwhile i < n:\n    invariant(i >= 0)\n    invariant(i <= n)\n    decreases(n - i)\n    {step}\n    i = i + 1\nreturn m");
    refuses("result <= n", &w("m = len(x)"));
    proves("result <= n", &w("m = i"));
    proves("result <= n", "m: i64 = 0\nfor i in range(0, n):\n    if x[i] > 3:\n        m = i\n        break\nreturn m");
    refuses("result >= 5", "m: i64 = 7\nfor i in range(0, n):\n    if x[i] > 3:\n        m = 2\n        break\nreturn m");
}

#[test]
fn tuples_dimensions_and_parameters() {
    let src = |ens: &str, ret: &str| kernel("Tuple[i64, i64]", ens, &format!("return {ret}"));
    for ens in ["result[0] <= result[1]", "result[1] == len(x)", "result[0] == n and result[1] >= 1"] {
        verify(&src(ens, "n, len(x)")).unwrap_or_else(|e| panic!("{ens}: {}", e.message));
        assert_eq!(verify(&src(ens, "len(x) + 1, n")).expect_err(ens).code, "POSTCONDITION");
    }
    let rows = |ens: &str| format!("@verified\ndef k(out: MutSlice2D[i64]) -> i64:\n    requires(rows(out) >= 1)\n    requires(rows(out) <= 100)\n    requires(cols(out) >= 1)\n    requires(cols(out) <= 100)\n    ensures({ens})\n    r: i64 = rows(out)\n    for i in range(0, r):\n        out[i, 0] = i\n    return r\n");
    verify(&rows("result == rows(out)")).unwrap_or_else(|e| panic!("{}", e.message));
    assert_eq!(verify(&rows("result == cols(out)")).expect_err("cols").code, "POSTCONDITION");
    // A parameter in a clause is the value that the caller passed, also after an assignment to it.
    refuses("result == n", "for n in range(0, 3):\n    if x[0] > n:\n        return n\nreturn 0");
}

/// A clause that is not proved is an error, whatever its form.
#[test]
fn nothing_is_skipped() {
    for ens in ["result == 1 or result == 2", "n == 7", "result == x[0]", "result * n >= 0", "result <= max(n, 3)", "finite(x)", "batch_invariant(x) and result == 1", "True"] {
        let src = kernel("i64", ens, "return 1");
        verify(&src).expect_err(ens);
    }
    refuses("result == 1", "if n > 3:\n    return 1");
    refuses("result >= 1", "if n > 3:\n    ensures(result == 77)\nreturn 1");
    let void = "@verified\ndef k(out: MutSlice[i64], n: i64) -> None:\n    requires(len(out) >= 1)\n    ensures(n == 12345)\n    out[0] = n\n";
    assert_eq!(verify(void).expect_err("void").code, "POSTCONDITION");
}

/// The checker repeats the analysis, so edited certificates and edited kernels both fail.
#[test]
fn checker_rejects_forged_postconditions() {
    let good = proves("result <= len(x)", "return n");
    let rule = "RULE POST_INT OP le BOUND 0 RET -1000 0 OF result-len(x)";
    assert!(good.pyrcert_text.contains(rule), "{}", good.pyrcert_text);
    verify_certificate(&good.pyrcert_text, Some(&good.pyvir_text)).unwrap();
    for (from, to) in [("RET -1000 0", "RET -1000 -1"), ("OP le", "OP eq"), (" OF result-len(x)", ""), ("result-len(x)", "result-n"), ("BOUND 0", "BOUND 9")] {
        let forged = good.pyrcert_text.replace(rule, &rule.replace(from, to));
        assert_ne!(forged, good.pyrcert_text);
        verify_certificate(&forged, Some(&good.pyvir_text)).expect_err(to);
    }
    let omitted: String = good.pyrcert_text.lines().filter(|l| !l.contains("POST_INT")).map(|l| format!("{l}\n")).collect();
    verify_certificate(&omitted, Some(&good.pyvir_text)).expect_err("rule left out");
    // The same certificate for a kernel that returns something else.
    let evil = good.pyvir_text.replace("return n;", "return (n + 5);");
    assert_ne!(evil, good.pyvir_text);
    let cert = good.pyrcert_text.replace(&good.pyvir_sha256, &sha256_hex(evil.as_bytes()));
    verify_certificate(&cert, Some(&evil)).expect_err("n + 5");
}
