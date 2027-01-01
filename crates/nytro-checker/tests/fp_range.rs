//! The float range analysis on hand-written PyVIR: what it must accept, and what it must not.

use nytro_checker::fp_range::analyze_pyvir;

/// Reasons why the writes and returns of `body` are not finite, in source order.
fn reasons(params: &str, requires: &[&str], body: &str) -> Vec<String> {
    let reqs: String = requires.iter().map(|r| format!("  requires {r};\n")).collect();
    let text = format!("pyvir v1 module m\nfn k({params}) -> f32 {{\n{reqs}  ensures finite(result);\n{body}\n}}\n");
    let reports = analyze_pyvir(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    reports["k"].iter().flat_map(|r| r.non_finite.iter().map(|(_, why)| why.clone())).collect()
}

fn accepts(params: &str, requires: &[&str], body: &str) {
    let why = reasons(params, requires, body);
    assert!(why.is_empty(), "should be proved finite:\n{body}\n{why:?}");
}

fn rejects(params: &str, requires: &[&str], body: &str, expected: &str) {
    let why = reasons(params, requires, body);
    assert!(why.iter().any(|w| w.contains(expected)), "expected `{expected}` for:\n{body}\ngot {why:?}");
}

const X: &str = "x: f32";
const XY: &str = "x: f32, y: f32";

#[test]
fn finite_inputs_alone_do_not_bound_arithmetic() {
    for op in ["(x * x)", "(x + x)", "(x / 1.00000000000000000e-3)"] {
        rejects(X, &["finite(x)"], &format!("  return {op};"), "can overflow");
    }
    rejects(XY, &["finite(x)", "finite(y)"], "  return (x + y);", "can overflow");
    rejects(XY, &["finite(x)", "finite(y)"], "  return (x - y);", "can overflow");
    rejects(X, &["finite(x)"], "  return exp(x);", "can overflow");
    accepts(X, &["finite(x)"], "  return x;");
    accepts(X, &["finite(x)"], "  return (x * 5.00000000000000000e-1);");
}

#[test]
fn bounds_must_cover_the_result() {
    let bound = |b: &str| [format!("(x <= {b})"), format!("(x >= -{b})")];
    let check = |b: &str| reasons(X, &bound(b).each_ref().map(|s| s.as_str()), "  return (x * x);").is_empty();
    assert!(check("1.00000000000000000e18"));
    assert!(!check("1.00000000000000000e20"));
}

#[test]
fn clamps_and_guards_count_but_keep_nan() {
    accepts(X, &["finite(x)"], "  return min(max((x * x), 0.00000000000000000e0), 1.00000000000000000e30);");
    // `x * x - x * x` may be Inf - Inf = NaN, which no clamp removes.
    rejects(XY, &["finite(x)", "finite(y)"], "  let d: f32 = ((x * x) - (y * y));\n  return min(max(d, 0.00000000000000000e0), 1.00000000000000000e0);", "NaN");
    accepts(X, &["finite(x)"], "  let s: f32 = (x * x);\n  if isfinite(s) {\n    return s;\n  }\n  return 0.00000000000000000e0;");
    rejects(X, &["finite(x)"], "  let s: f32 = (x * x);\n  if isfinite(s) {\n    return 0.00000000000000000e0;\n  }\n  return s;", "`s`");
}

#[test]
fn widening_helps_until_the_value_is_narrowed() {
    accepts(X, &["finite(x)"], "  return f32(sqrt(((f64(x) * f64(x)) * 5.00000000000000000e-1)));");
    rejects(X, &["finite(x)"], "  return f32((f64(x) * f64(x)));", "can overflow");
}

#[test]
fn divisors_need_a_lower_bound() {
    rejects(XY, &["finite(x)", "finite(y)", "(y > 0.00000000000000000e0)"], "  return (x / y);", "can overflow");
    let small = ["(x <= 1.00000000000000000e3)", "(x >= -1.00000000000000000e3)", "finite(y)", "(y >= 9.99999999999999955e-7)"];
    accepts(XY, &small, "  return (x / y);");
}

const BUF: &str = "x: Slice[f32]";
const BOUNDED: [&str; 3] = ["(len(x) >= 1)", "(len(x) <= 1000)", "all_in(x, -1.00000000000000000e12, 1.00000000000000000e12)"];

#[test]
fn loops_bound_sums_by_trip_count() {
    let sum = "  let s: f32 = 0.00000000000000000e0;\n  for i in range(0, len(x)) {\n    s += x[i];\n  }\n  return s;";
    accepts(BUF, &BOUNDED, sum);
    rejects(BUF, &["(len(x) >= 1)", "finite(x)"], sum, "added up in a loop");
    let product = "  let s: f32 = 1.00000000000000000e0;\n  for i in range(0, len(x)) {\n    s = (s * 2.00000000000000000e0);\n  }\n  return s;";
    rejects(BUF, &BOUNDED, product, "`s`");
}

#[test]
fn values_from_an_earlier_iteration_are_not_forgotten() {
    // The old rule kept the facts from before the loop, so these were proved.
    let stale = "  let s: f32 = 0.00000000000000000e0;\n  for i in range(0, len(x)) {\n    s = x[i];\n  }\n  return s;";
    rejects(BUF, &["(len(x) >= 1)"], stale, "`x[i]` has no finite bound");
    let carried = "  let m: f32 = 0.00000000000000000e0;\n  let r: f32 = 0.00000000000000000e0;\n  for i in range(0, len(x)) {\n    r = exp(m);\n    m = x[i];\n  }\n  return r;";
    rejects(BUF, &["(len(x) >= 1)", "finite(x)"], carried, "exp(m)");
}

#[test]
fn max_gives_a_sign_only_to_the_same_value() {
    let soft = |s: &str| format!("  let s: f32 = {s};\n  let m: f32 = max(s, y);\n  return exp((s - m));");
    let b = ["(x <= 1.00000000000000000e10)", "(x >= -1.00000000000000000e10)", "(y <= 1.00000000000000000e10)", "(y >= -1.00000000000000000e10)"];
    accepts(XY, &b, &soft("x"));
    // A fused multiply-subtract can make `x * y - m` slightly positive, by far more than 80 here.
    rejects(XY, &b, &soft("(x * y)"), "can overflow");
}

#[test]
fn preconditions_without_a_runtime_check_are_ignored() {
    // The wrapper checks `all_in` on buffers only.
    rejects(X, &["finite(x)", "all_in(x, 0.00000000000000000e0, 1.00000000000000000e0)"], "  return (x * x);", "can overflow");
}

#[test]
fn divisor_may_be_nan_but_not_zero() {
    let text = "pyvir v1 module m\nfn k(x: f32, d: f32) -> f32 {\n  requires finite(x);\n  if (d <= 0.00000000000000000e0) {\n    return 0.00000000000000000e0;\n  }\n  return (x / d);\n}\n";
    let r = &analyze_pyvir(text).unwrap()["k"];
    assert!(r[0].cond_may_be_nan && r[2].divisors_nonzero);
    let r = &analyze_pyvir(&text.replace("(d <= ", "(d < ")).unwrap()["k"];
    assert!(!r[2].divisors_nonzero);
}
