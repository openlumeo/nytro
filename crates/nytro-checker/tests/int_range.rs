//! The integer analysis on hand-written PyVIR: what it must prove, and what it must not.

use nytro_checker::fp_range::analyze_pyvir;

/// The witness of each integer clause at each reachable `return`, or why there is none.
fn posts(params: &str, ret: &str, specs: &str, body: &str) -> Result<Vec<String>, String> {
    let specs: String = specs.split(';').filter(|s| !s.trim().is_empty()).map(|s| format!("  {};\n", s.trim())).collect();
    let text = format!("pyvir v1 module m\nfn k({params}) -> {ret} {{\n{specs}{body}\n}}\n");
    let report = analyze_pyvir(&text).unwrap_or_else(|e| panic!("{e}\n{text}")).remove("k").unwrap();
    if let Some((_, why)) = report.unchecked.first() {
        return Err(why.clone());
    }
    report.stmts.iter().flat_map(|r| &r.posts).map(|p| p.witness.clone()).collect()
}

const N: &str = "requires (n >= 0); requires (n <= 100)";

fn proves(specs: &str, body: &str) -> Vec<String> {
    posts("x: Slice[i64], n: i64", "i64", &format!("{N}; {specs}"), body).unwrap_or_else(|e| panic!("{specs}\n{body}\n{e}"))
}

fn refuses(specs: &str, body: &str) -> String {
    posts("x: Slice[i64], n: i64", "i64", &format!("{N}; {specs}"), body).expect_err(&format!("{specs}\n{body}"))
}

#[test]
fn clauses_are_linear_relations() {
    assert_eq!(proves("ensures (result <= len(x))", "  return len(x);"), ["OP le BOUND 0 RET 0 0 OF result-len(x)"]);
    assert_eq!(proves("ensures (result >= 0)", "  return n;"), ["OP ge BOUND 0 RET 0 100"]);
    for e in ["(len(x) >= result)", "(result == len(x))", "((result + 1) > len(x))", "((2 * result) == (len(x) + len(x)))", "((result <= len(x)) and (result >= 0))"] {
        proves(&format!("ensures {e}"), "  return len(x);");
    }
    for e in ["(result < len(x))", "(result != len(x))", "(len(x) > result)", "(result <= n)", "((result <= len(x)) and (result <= 5))"] {
        refuses(&format!("ensures {e}"), "  return len(x);");
    }
    for e in ["((result == 1) or (result == 2))", "(n == 7)", "(result == x[0])", "((result * n) >= 0)", "true"] {
        refuses(&format!("ensures {e}"), "  return 1;");
    }
}

#[test]
fn loops_forget_what_they_change() {
    let count = |end: &str| format!("  let s: i64 = 0;\n  for i in range(0, {end}) {{\n    s += 1;\n  }}\n  return s;");
    proves("ensures (result <= n)", &count("n"));
    refuses("ensures (result <= 1)", &count("n"));
    // No iteration at all is possible.
    refuses("ensures (result >= 1)", &count("n"));
    let out = refuses("ensures (result <= 5)", "  let s: i64 = 0;\n  while (s < n) {\n    if (s == 50) {\n      break;\n    }\n    s = (s + 1);\n  }\n  return s;");
    assert!(out.contains("[0, "), "{out}");
    // `n` in a clause is the value that the caller passed.
    refuses("ensures (result <= n)", "  n = (n + 1);\n  return n;");
    proves("ensures (result == (n + 1))", "  n = (n + 1);\n  return n;");
}

#[test]
fn a_break_state_reaches_the_code_after_the_loop() {
    let body = "  let s: i64 = 7;\n  for i in range(0, n) {\n    if (x[i] > 3) {\n      s = 2;\n      break;\n    }\n  }\n  return s;";
    refuses("ensures (result >= 5)", body);
    proves("ensures (result >= 2)", body);
}

#[test]
fn values_that_may_wrap_are_unknown() {
    refuses("ensures (result >= 0)", "  return (len(x) + len(x));");
    refuses("ensures (result >= 0)", "  return ushr(x[0], 0);");
    proves("ensures (result >= 0)", "  return ushr(x[0], 1);");
    // No default limit on lengths: the wrapper does not check one.
    refuses("ensures (result <= 1000000000)", "  return len(x);");
    posts("a: i64", "i32", "requires (a >= 0); ensures (result >= 0)", "  return i32(a);").expect_err("the cast wraps");
}

#[test]
fn every_exit_returns_a_value() {
    let why = refuses("ensures (result >= 7)", "  if (n > 3) {\n    return 7;\n  }");
    assert!(why.contains("without returning a value"), "{why}");
    proves("ensures (result >= 7)", "  if (n > 3) {\n    return 7;\n  } else {\n    return 8;\n  }");
}

#[test]
fn nested_ensures_is_an_error() {
    let text = "pyvir v1 module m\nfn k(n: i64) -> i64 {\n  if (n > 3) {\n    ensures (result == 77);\n  }\n  return n;\n}\n";
    assert!(analyze_pyvir(text).is_err());
}
