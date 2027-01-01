//! Index bounds and integer overflow (issue #81) from Python source to checked certificate.

use nytro_checker::{sha256::sha256_hex, verify_certificate};
use nytro_cli::frontend::parse_python_module;
use nytro_cli::verifier::{VerifiedArtifacts, VerifyError, verify_module};

/// A kernel over a slice, a writable slice, a matrix and `n`.
fn kernel(requires: &[&str], body: &str) -> String {
    let specs: String = requires.iter().map(|r| format!("    requires({r})\n")).collect();
    let body: String = body.lines().map(|l| format!("    {l}\n")).collect();
    format!("@verified\ndef k(x: Slice[i64], y: MutSlice[i64], m: Slice2D[i64], n: i64) -> i64:\n{specs}{body}")
}

fn verify(src: &str) -> Result<VerifiedArtifacts, VerifyError> {
    verify_module(&parse_python_module("m", src).unwrap())
}

/// Proved by the compiler and accepted by the checker.
fn proves(requires: &[&str], body: &str) -> VerifiedArtifacts {
    let src = kernel(requires, body);
    let art = verify(&src).unwrap_or_else(|e| panic!("{src}\n{}", e.message));
    verify_certificate(&art.pyrcert_text, Some(&art.pyvir_text)).unwrap_or_else(|e| panic!("{src}\n{e}"));
    art
}

fn refuses(code: &str, requires: &[&str], body: &str) -> VerifyError {
    let src = kernel(requires, body);
    let e = verify(&src).expect_err(&src);
    assert_eq!(e.code, code, "{src}\n{}", e.message);
    e
}

/// The kernel from the issue: it read past the end of a short buffer.
#[test]
fn an_index_moved_by_a_loop_is_not_in_bounds() {
    let walk = "i: i64 = 0\ns: i64 = 0\nfor j in range(0, n):\n    s = x[i]\n    i = i + 1\nreturn s";
    refuses("OUT_OF_BOUNDS", &["len(x) >= 1", "n >= 0", "n <= 1000"], walk);
    proves(&["len(x) >= n", "n >= 0"], walk);
    // The index moves in an inner loop, in one branch, or before a `continue`.
    for moved in ["for j in range(0, 2):\n        for l in range(0, 2):\n            i += 1", "for j in range(0, 2):\n        if n > j:\n            i = i + 3", "for j in range(0, 9):\n        if n > j:\n            i += 1\n            continue"] {
        refuses("OUT_OF_BOUNDS", &["len(x) >= 1"], &format!("i: i64 = 0\ns: i64 = 0\n{}\n    s = x[i]\nreturn s", moved.replace("\n    ", "\n")));
    }
    let scan = |step: &str| format!("i: i64 = 0\nwhile i < len(x):\n    decreases(len(x) - i)\n    if x[i] == 0:\n        break\n    i += {step}\nreturn i");
    proves(&["len(x) >= 1"], &scan("1"));
    refuses("OUT_OF_BOUNDS", &["len(x) >= 1"], &scan("1").replace("return i", "return x[i]"));
}

#[test]
fn lengths_are_not_assumed_to_be_small() {
    for body in ["return len(x) * len(x) * 8", "s: i64 = 0\nfor i in range(0, len(x)):\n    s += 1000000\nreturn s"] {
        refuses("INT_OVERFLOW", &[], body);
        proves(&["len(x) <= 1000000000"], body);
    }
    let sum = "s: i64 = 0\nfor i in range(0, len(x)):\n    s += x[i]\nreturn s";
    refuses("INT_OVERFLOW", &["all_in(x, 0, 1000000)"], sum);
    refuses("INT_OVERFLOW", &["len(x) <= 1000"], sum);
    proves(&["all_in(x, 0, 1000000)", "len(x) <= 1000000000"], sum);
}

#[test]
fn a_write_ends_what_all_in_says() {
    let spec = ["len(x) >= 8", "len(y) >= 1", "all_in(y, 0, 7)"];
    proves(&spec, "return x[y[0]]");
    proves(&spec, "y[0] = 5\nreturn x[y[0]]");
    refuses("OUT_OF_BOUNDS", &spec, "y[0] = n\nreturn x[y[0]]");
    let twice = |v: &str| format!("s: i64 = 0\nfor i in range(0, 2):\n    s = x[y[0]]\n    y[0] = {v}\nreturn s");
    refuses("OUT_OF_BOUNDS", &spec, &twice("n"));
    refuses("OUT_OF_BOUNDS", &spec, &twice("y[0] + 1"));
    proves(&spec, &twice("min(max(n, 0), 7)"));
}

#[test]
fn a_leading_negative_constant_passes_the_self_check() {
    proves(&["len(x) >= 1", "n >= 1", "n <= len(x)"], "return x[-1 + n]");
    proves(&["n >= 0", "n <= 9"], "k2: i64 = -3 + n\nreturn -1 * k2 - -2");
    refuses("OUT_OF_BOUNDS", &["len(x) >= 1", "n >= 0", "n <= len(x)"], "return x[-1 + n]");
}

#[test]
fn strides_tiles_and_matrices() {
    proves(&["len(x) >= 1"], "s: i64 = 0\nfor i in range(0, len(x), 4):\n    for j in range(i, min(i + 4, len(x))):\n        s = x[j]\nreturn s");
    refuses("OUT_OF_BOUNDS", &["len(x) >= 1"], "s: i64 = 0\nfor i in range(0, len(x), 4):\n    for j in range(i, i + 4):\n        s = x[j]\nreturn s");
    proves(&["rows(m) >= 1", "cols(m) >= 1", "len(x) == rows(m) * cols(m)"], "s: i64 = 0\nfor i in range(0, rows(m)):\n    for j in range(0, cols(m)):\n        s = m[i, j] ^ x[i * cols(m) + j]\nreturn s");
    refuses("OUT_OF_BOUNDS", &["rows(m) >= 1", "cols(m) >= 1"], "s: i64 = 0\nfor i in range(0, rows(m)):\n    for j in range(0, cols(m)):\n        s = m[j, i]\nreturn s");
}

/// A name with two types has one C variable, and a hidden array keeps its own length.
#[test]
fn a_name_has_one_meaning() {
    refuses("NAME_REUSED", &[], "v: i64 = n\nr: i64 = v\nv: f32 = f32(0.0)\nreturn r");
    refuses("NAME_REUSED", &[], "a: LocalArray[i64, 8] = local_array(i64, 8)\nif n > 2:\n    a: LocalArray[i64, 16] = local_array(i64, 16)\n    a[15] = 9\nreturn a[7]");
    refuses("NAME_REUSED", &["len(x) >= 1"], "if n > 2:\n    x: LocalArray[i64, 16] = local_array(i64, 16)\n    x[15] = 9\nreturn x[0]");
    proves(&[], "for i in range(0, 2):\n    a: LocalArray[i64, 8] = local_array(i64, 8)\n    a[i] = n\nfor i in range(0, 2):\n    a: LocalArray[i64, 8] = local_array(i64, 8)\n    a[i] = n\nreturn n");
}

/// What a loop does to its own variable, and the value that an outer variable has after it.
#[test]
fn loop_variables_in_float_postconditions() {
    let float = |body: &str| format!("@verified\ndef k(n: i64) -> f64:\n    requires(n >= 0)\n    requires(n <= 100)\n    ensures(result >= 0.0 and result <= 9.0)\n{body}");
    verify(&float("    r: f64 = 0.0\n    for i in range(0, 10):\n        r = f64(i)\n    return r\n")).unwrap();
    for body in ["    for n in range(0, 4):\n        pass\n    return f64(n)\n", "    r: f64 = 0.0\n    for i in range(0, 10):\n        r = f64(i)\n        i = -100\n        if n == 1:\n            break\n    return r\n"] {
        assert_eq!(verify(&float(body)).expect_err(body).code, "POSTCONDITION", "{body}");
    }
}

/// The checker repeats the analysis, so edited certificates and edited kernels both fail.
#[test]
fn checker_rejects_forged_bounds() {
    let good = proves(&["len(x) >= n", "n >= 1", "n <= 50"], "s: i64 = 0\nfor i in range(0, n):\n    s = x[i] // n\nreturn s");
    let rules: Vec<&str> = good.pyrcert_text.lines().filter(|l| l.contains("RULE BOUNDS") || l.contains("RULE DIV_NONZERO")).collect();
    assert_eq!(rules.len(), 2, "{}", good.pyrcert_text);
    for rule in &rules {
        verify_certificate(&good.pyrcert_text.replacen(&format!("{rule}\n"), "", 1), Some(&good.pyvir_text)).expect_err(rule);
        let last = rule.rsplit(' ').next().unwrap();
        let forged = format!("{}{}", &rule[..rule.len() - last.len()], last.parse::<i64>().unwrap() + 1);
        verify_certificate(&good.pyrcert_text.replacen(rule, &forged, 1), Some(&good.pyvir_text)).expect_err(&forged);
    }
    for (from, to) in [("x[i]", "x[(i + 1)]"), ("range(0, n)", "range(0, (n + 1))"), ("requires (len(x) >= n)", "requires (len(x) >= 1)")] {
        let evil = good.pyvir_text.replace(from, to);
        assert_ne!(evil, good.pyvir_text, "{from}\n{}", good.pyvir_text);
        let cert = good.pyrcert_text.replace(&good.pyvir_sha256, &sha256_hex(evil.as_bytes()));
        verify_certificate(&cert, Some(&evil)).expect_err(to);
    }
}
