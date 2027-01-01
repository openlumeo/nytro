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
    refuses("ensures (result >= 0)", "  return (x[0] + 1);");
    refuses("ensures (result >= 0)", "  return ushr(x[0], 0);");
    proves("ensures (result >= 0)", "  return ushr(x[0], 1);");
    // The only limit on lengths is the one that the wrapper checks, 2^48.
    refuses("ensures (result <= 1000000000)", "  return len(x);");
    proves("ensures (result <= 281474976710656)", "  return len(x);");
    proves("ensures (result >= 0)", "  return (len(x) + len(x));");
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

/// The integer rules of each statement that can run, or the code of the first one that fails.
fn rules(params: &str, specs: &str, body: &str) -> Result<Vec<String>, &'static str> {
    let specs: String = specs.split(';').filter(|s| !s.trim().is_empty()).map(|s| format!("  {};\n", s.trim())).collect();
    let text = format!("pyvir v1 module m\nfn k({params}) -> i64 {{\n{specs}{body}\n}}\n");
    let report = analyze_pyvir(&text).unwrap_or_else(|e| panic!("{e}\n{text}")).remove("k").unwrap();
    assert!(!report.vacuous, "{text}");
    report.stmts.iter().filter(|r| r.ints.reachable).flat_map(|r| &r.ints.checks).map(|c| c.rule.clone().map_err(|f| f.code)).collect()
}

const X: &str = "x: Slice[i64], y: MutSlice[i64], n: i64";

fn holds(specs: &str, body: &str) -> Vec<String> {
    rules(X, specs, body).unwrap_or_else(|e| panic!("{e}: {specs}\n{body}"))
}

#[test]
fn an_index_that_a_loop_changes_has_no_stale_bound() {
    let walk = |guard: &str| format!("  let i: i64 = 0;\n  let s: i64 = 0;\n  for j in range(0, n) {{\n{guard}    s = x[i];\n    i = (i + 1);\n  }}\n  return s;");
    let one = "requires (len(x) >= 1); requires (n >= 0); requires (n <= 100)";
    assert_eq!(rules(X, one, &walk("")), Err("OUT_OF_BOUNDS"));
    holds(one, &walk("    if (i >= len(x)) {\n      break;\n    }\n"));
    holds("requires (len(x) >= n); requires (n >= 0)", &walk(""));
    // The same with `while`, where the bound must survive every iteration.
    let down = |step: &str| format!("  let i: i64 = (len(x) - 1);\n  while (i > 0) {{\n    decreases (i);\n    {step}\n  }}\n  return x[i];");
    holds("requires (len(x) >= 1)", &down("i = (i - 1);"));
    assert_eq!(rules(X, "requires (len(x) >= 1)", &down("i = (i - 2);")), Err("OUT_OF_BOUNDS"));
}

#[test]
fn lengths_have_no_limit_but_the_one_the_wrapper_checks() {
    let cubed = "  return ((len(x) * len(x)) * 8);";
    assert_eq!(rules(X, "", cubed), Err("INT_OVERFLOW"));
    assert_eq!(rules(X, "requires (len(x) <= 1000000000)", cubed).map(|r| r.len()), Ok(2));
    // 2^48 elements are 2^51 bytes.
    let bytes = holds("", "  return (len(x) * 8);");
    assert!(bytes[0].contains("A 0 281474976710656 B 8 8"), "{bytes:?}");
}

#[test]
fn a_write_ends_what_all_in_says() {
    let all = "requires (len(x) >= 1); requires (len(y) >= 1); requires all_in(y, 0, 7); requires (len(x) >= 8)";
    holds(all, "  return x[y[0]];");
    holds(all, "  y[0] = 3;\n  return x[y[0]];");
    assert_eq!(rules(X, all, "  y[0] = n;\n  return x[y[0]];"), Err("OUT_OF_BOUNDS"));
    // The write comes after the read, but the next iteration reads again.
    let twice = |v: &str| format!("  let s: i64 = 0;\n  for i in range(0, 2) {{\n    s = x[y[0]];\n    y[0] = {v};\n  }}\n  return s;");
    assert_eq!(rules(X, all, &twice("n")), Err("OUT_OF_BOUNDS"));
    holds(all, &twice("min(max(n, 0), 7)"));
}

#[test]
fn divisors_shifts_and_products() {
    assert_eq!(rules(X, "", "  return (7 // n);"), Err("DIV_BY_ZERO"));
    assert_eq!(rules(X, "requires (n >= 1)", "  for i in range(0, 3) {\n    n = (n - 1);\n  }\n  return (7 // n);"), Err("DIV_BY_ZERO"));
    // `%` keeps the sign of the left side.
    assert_eq!(rules(X, "requires (len(x) >= 1)", "  return x[(n % len(x))];"), Err("OUT_OF_BOUNDS"));
    holds("requires (len(x) >= 1); requires (n >= 0)", "  return x[(n % len(x))];");
    let grid = |w: &str| format!("  let s: i64 = 0;\n  for i in range(0, 20) {{\n    for j in range(0, n) {{\n      s = x[((i * {w}) + j)];\n    }}\n  }}\n  return s;");
    holds("requires (n >= 1); requires (n <= 50); requires (len(x) == (20 * n))", &grid("n"));
    assert_eq!(rules(X, "requires (n >= 1); requires (n <= 50); requires (len(x) == (20 * n))", &grid("(n + 1)")), Err("OUT_OF_BOUNDS"));
}

/// C gives a name one type in a function, and a hidden array keeps its own length.
#[test]
fn a_name_has_one_meaning() {
    let reused = |body: &str| {
        let text = format!("pyvir v1 module m\nfn k({X}) -> i64 {{\n{body}\n}}\n");
        analyze_pyvir(&text).unwrap_or_else(|e| panic!("{e}\n{text}")).remove("k").unwrap().reused
    };
    assert_eq!(reused("  let a: i64 = 1;\n  let a: i64 = 2;\n  return a;"), None);
    for body in ["  let a: i64 = 1;\n  let a: i32 = 2;\n  return n;", "  let n: f32 = 1.0;\n  return 0;", "  a = 1;\n  return a;"] {
        assert!(reused(body).is_some(), "{body}");
    }
    let array = |n: usize| format!("local_array t: i64[{n}];");
    assert!(reused(&format!("  {}\n  if (n > 2) {{\n    {}\n  }}\n  return t[0];", array(8), array(16))).is_some());
    assert_eq!(reused(&format!("  if (n > 2) {{\n    {}\n  }} else {{\n    {}\n  }}\n  return 0;", array(8), array(16))), None);
}

/// The rule for `ty(value)`, or the code of the first failure.
fn cast(ty: &str, specs: &str, value: &str) -> Result<String, &'static str> {
    rules("f: f64, g: f32, h: f32, v: Slice[f32], n: i64", specs, &format!("  let c: i64 = i64({ty}({value}));\n  return c;")).map(|r| r.concat())
}

#[test]
fn casts_stop_at_the_exact_limits_of_the_type() {
    // The last float that fits and the first one that does not, at both ends.
    for (ty, least, below, most, above) in [
        ("i8", "-128.99999999999997", "-129.0", "127.99999999999999", "128.0"),
        ("u8", "-0.9999999999999999", "-1.0", "255.99999999999997", "256.0"),
        ("i16", "-32768.99999999999", "-32769.0", "32767.999999999996", "32768.0"),
        ("u16", "-0.9999999999999999", "-1.0", "65535.99999999999", "65536.0"),
        ("i32", "-2147483648.9999995", "-2147483649.0", "2147483647.9999998", "2147483648.0"),
        ("u32", "-0.9999999999999999", "-1.0", "4294967295.9999995", "4294967296.0"),
        ("i64", "-9223372036854775808.0", "-9223372036854777856.0", "9223372036854774784.0", "9223372036854775808.0"),
        ("u64", "-0.9999999999999999", "-1.0", "18446744073709549568.0", "18446744073709551616.0"),
    ] {
        let of = |x: &str| x.strip_prefix('-').map_or(x.to_string(), |x| format!("-{x}"));
        let hi = most.split('.').next().unwrap();
        assert_eq!(cast(ty, "", &of(most)), Ok(format!("CAST_FLOAT_INT {ty} LO {hi} HI {hi}")), "{ty}");
        let lo = least.split('.').next().unwrap().replace("-0", "0");
        assert_eq!(cast(ty, "", &of(least)), Ok(format!("CAST_FLOAT_INT {ty} LO {lo} HI {lo}")), "{ty}");
        for x in [below, above] {
            assert_eq!(cast(ty, "", &of(x)), Err("CAST_OUT_OF_RANGE"), "{ty}({x})");
        }
        assert_eq!(cast(ty, &format!("requires (f >= {least}); requires (f <= {most})"), "f"), Ok(format!("CAST_FLOAT_INT {ty} LO {lo} HI {hi}")));
        assert_eq!(cast(ty, &format!("requires (f > {below}); requires (f < {above})"), "f").is_ok(), true, "{ty}");
        assert_eq!(cast(ty, &format!("requires (f >= {least}); requires (f <= {above})"), "f"), Err("CAST_OUT_OF_RANGE"));
    }
}

#[test]
fn f32_limits_are_rounded_to_f32() {
    // 2147483647.0 is 2^31 in `f32`, so this clamp does not help, but the next smaller number does.
    for (ty, bad, good, most) in [("i32", "2147483647.0", "2147483520.0", "2147483520"), ("u32", "4294967295.0", "4294967040.0", "4294967040"), ("i64", "9223372036854774784.0", "9223371487098961920.0", "9223371487098961920")] {
        assert_eq!(cast(ty, &format!("requires (g >= 0.0); requires (g <= {bad})"), "g"), Err("CAST_OUT_OF_RANGE"), "{ty}");
        assert_eq!(cast(ty, "requires finite(g)", &format!("min(max(g, 0.0), {bad})")), Err("CAST_OUT_OF_RANGE"), "{ty}");
        assert_eq!(cast(ty, "requires finite(g)", &format!("min(max(g, 0.0), {good})")), Ok(format!("CAST_FLOAT_INT {ty} LO 0 HI {most}")));
    }
}

#[test]
fn nan_and_infinity_have_no_integer() {
    for (specs, value) in [("", "f"), ("", "g"), ("", "v[0]"), ("", "min(max(f, 0.0), 9.0)"), ("requires finite(f)", "f"), ("requires (f >= 0.0)", "f"), ("requires finite(f); requires finite(g)", "(f / g)"), ("", "sqrt(4.0) * f"), ("", "f64(n)")] {
        let value = value.replace("sqrt(4.0) * f", "(sqrt(4.0) * f)");
        assert_eq!(cast("i64", &format!("requires (len(v) >= 1); {specs}"), &value), Err("CAST_OUT_OF_RANGE"), "{specs} {value}");
    }
    let guarded = |cond: &str| format!("  let c: i64 = 0;\n  if {cond} {{\n    c = i64(f);\n  }}\n  return c;");
    let all = |body: &str| rules("f: f64", "", body);
    assert!(all(&guarded("((f >= 0.0) and (f < 9.0))")).is_ok());
    assert!(all(&guarded("((f >= 0.0) or (f < 9.0))")).is_err());
    // A NaN passes two negated tests.
    let clamp = |first: &str| format!("  let p: f64 = f;\n  if {first} {{\n    p = 0.0;\n  }}\n  if (p > 9.0) {{\n    p = 9.0;\n  }}\n  return i64(p);");
    assert!(all(&clamp("(not (p >= 0.0))")).is_ok());
    assert_eq!(all(&clamp("(p < 0.0)")), Err("CAST_OUT_OF_RANGE"));
}

#[test]
fn the_range_of_a_cast_bounds_an_index() {
    let read = |specs: &str, index: &str| rules("f: f64, x: Slice[i64]", specs, &format!("  return x[{index}];"));
    let sized = "requires (len(x) >= 10); requires (f >= 0.0)";
    assert_eq!(read(&format!("{sized}; requires (f < 10.0)"), "i64(f)"), Ok(vec!["CAST_FLOAT_INT i64 LO 0 HI 9".into(), "BOUNDS_INT x LO 0 HI 9 LEN_MIN 10".into()]));
    assert_eq!(read(&format!("{sized}; requires (f <= 10.0)"), "i64(f)"), Err("OUT_OF_BOUNDS"));
    assert!(read("requires (len(x) >= 10); requires (f > -1.0); requires (f < 9.5)", "i64((f + 0.5))").is_ok());
    // What a loop changes, and a cast in the loop condition.
    let body = |step: &str| format!("  let p: f64 = f;\n  let s: i64 = 0;\n  for i in range(0, 5) {{\n    s = x[i64(p)];\n    p = {step};\n  }}\n  return s;");
    let run = |step: &str| rules("f: f64, x: Slice[i64]", &format!("{sized}; requires (f < 2.0)"), &body(step));
    assert!(run("min((p + 1.0), 9.9)").is_ok());
    assert!(run("min((p + 1.0), 10.5)").is_err());
    let count = "  let p: f64 = 0.0;\n  while (i64(p) < 5) {\n    p = (p + f);\n  }\n  return 1;";
    assert_eq!(rules("f: f64", "requires finite(f)", count), Err("CAST_OUT_OF_RANGE"));
    // The wrapper compares `n` with `f`, not with its integral part.
    assert_eq!(rules("f: f64, n: f64, x: Slice[i64]", "requires (len(x) >= 6); requires (f >= 0.0); requires (f <= 5.9); requires (n >= 0.0); requires (n <= i64(f))", "  return x[i64((n + 0.5))];"), Err("OUT_OF_BOUNDS"));
}

#[test]
fn large_integers_keep_their_rounding() {
    // 2^53 + 1 becomes 2^53 as a float, and 2^24 + 1 becomes 2^24 in `f32`.
    for (specs, value, most) in [
        ("requires (n >= 0); requires (n < 9007199254740993)", "f64(n)", "9007199254740992"),
        ("requires (n >= 0); requires (f <= 1.0); requires (n <= 9223372036854774784)", "f64(n)", "9223372036854774784"),
    ] {
        assert_eq!(cast("i64", specs, value), Ok(format!("CAST_FLOAT_INT i64 LO 0 HI {most}")), "{specs}");
    }
    let seen = rules("g: f32, n: i64", "requires (g >= 0.0); requires (g <= 16777216.0)", "  let c: i64 = 0;\n  if ((n >= 0) and (n <= g)) {\n    c = i64(f64(n));\n  }\n  return c;").unwrap().concat();
    let most: i64 = seen.split(' ').next_back().unwrap().parse().unwrap();
    assert!(most >= 16777217, "{seen}");
}

#[test]
fn only_a_cast_turns_a_float_into_an_integer() {
    let params = "f: f64, n: i64, y: MutSlice[i32]";
    for body in ["  let c: i64 = f;\n  return c;", "  return f;", "  y[0] = f;\n  return 1;", "  let c: i64 = 0;\n  c += f;\n  return c;", "  for i in range(0, f) {\n    n = 1;\n  }\n  return 1;", "  return (n // f);", "  return (7 % f);", "  return (1 << f);", "  return (n & f);", "  return ushr(f, 1);", "  return popcount(f);", "  return min(n, f);"] {
        assert_eq!(rules(params, "requires (len(y) >= 1); requires (f >= 1.0); requires (f <= 2.0); requires (n == 1)", body), Err("TYPE_MISMATCH"), "{body}");
    }
    // `f32_to_u32` reads the bits, so any value will do.
    assert!(rules("g: f32", "", "  return f32_to_u32(g);").is_ok());
}
