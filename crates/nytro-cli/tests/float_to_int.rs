//! Casts from floats to integers (issue #83) from Python source to checked certificate and C code.

use nytro_checker::{sha256::sha256_hex, verify_certificate};
use nytro_cli::codegen_c_kernels::emit_c_kernels_module;
use nytro_cli::codegen_metal::emit_metal_bundle;
use nytro_cli::frontend::parse_python_module;
use nytro_cli::verifier::{VerifiedArtifacts, VerifyError, verify_module};

fn kernel(requires: &[&str], body: &str) -> String {
    let specs: String = requires.iter().map(|r| format!("    requires({r})\n")).collect();
    let body: String = body.lines().map(|l| format!("    {l}\n")).collect();
    format!("@verified\ndef k(f: f64, g: f32, x: Slice[f32], y: MutSlice[u8]) -> i64:\n{specs}{body}")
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

#[test]
fn undefined_casts_are_rejected() {
    for cast in ["i64(1e308 * 10.0)", "i64(1e308 * 10.0 - 1e308 * 10.0)", "i32(1e20)", "u8(-1.0)", "u8(256.0)", "i64(9223372036854775808.0)", "u64(18446744073709551616.0)", "i64(f)", "i32(g)", "u32(f)", "int(f)", "u8(min(max(f, 0.0), 255.0))"] {
        refuses("CAST_OUT_OF_RANGE", &[], &format!("return i64({cast})"));
    }
    let store = |v: &str| format!("for i in range(0, len(x)):\n    y[i] = u8({v})\nreturn 0");
    refuses("CAST_OUT_OF_RANGE", &["len(y) == len(x)", "finite(x)"], &store("x[i]"));
    refuses("CAST_OUT_OF_RANGE", &["len(y) == len(x)"], &store("min(max(x[i], 0.0), 255.0)"));
    proves(&["len(y) == len(x)", "finite(x)"], &store("min(max(x[i], 0.0), 255.0)"));
    proves(&["len(y) == len(x)", "all_in(x, 0.0, 255.0)"], &store("x[i]"));
}

/// A statement that the float analysis does not record would count as one that never runs.
#[test]
fn casts_are_checked_in_every_position() {
    let params = "f: f64, x: Slice[i64], y: MutSlice[i64], m: MutSlice2D[i64], c: MutSlice3D[i64]";
    let sizes: String = ["len(x)", "len(y)", "rows(m)", "cols(m)", "dim0(c)", "dim1(c)", "dim2(c)"].iter().map(|d| format!("    requires({d} == 8)\n")).collect();
    let run = |ret: &str, body: &str, guard: &str| {
        let body: String = body.replace("CAST", "min(max(i64(f), 0), 7)").lines().map(|l| format!("    {l}\n")).collect();
        verify(&format!("@verified\ndef k({params}) -> {ret}:\n{sizes}{guard}{body}"))
    };
    let (branch, count) = ("if x[0] > 1:\n    return 1\n", "a: i64 = 0\nwhile a < 5:\n");
    for body in [
        "a: i64 = CAST\nreturn a", "a: f64 = f64(CAST) * 2.0\nreturn 0", "a: i64 = 0\na += CAST\nreturn a", "y[0] += CAST\nreturn 0", "return CAST", "return min(CAST, 3)",
        &format!("{}\nreturn 0", branch.replace("return 1", "return CAST")), "if CAST > 3:\n    return 1\nreturn 0", &format!("{branch}elif CAST > 3:\n    return 2\nreturn 0"),
        "if x[0] > 1 and CAST > 3:\n    return 1\nreturn 0", "if not (CAST > 3):\n    return 1\nreturn 0",
        "a: i64 = 0\nwhile a < CAST:\n    decreases(8 - a)\n    a += 1\nreturn a", 
        "for i in range(0, CAST):\n    y[i] = 1\nreturn 0", "for i in range(CAST, 8):\n    y[i] = 1\nreturn 0", "for i in prange(0, CAST):\n    y[i] = 1\nreturn 0",
        "for i in range(0, 4):\n    y[i] = CAST\nreturn 0", "for i in range(0, 4):\n    if x[i] > 2:\n        break\n    y[i] = CAST\nreturn 0",
        "return x[CAST]", "return m[CAST, 0]", "return m[0, CAST]", "return c[0, CAST, 0]", "return x[min(max(x[CAST], 0), 7)]",
        "y[CAST] = 1\nreturn 0", "m[CAST, 0] = 1\nreturn 0", "m[0, CAST] = 1\nreturn 0", "m[0, 0] = CAST\nreturn 0", "c[0, 0, CAST] = 1\nreturn 0", "c[0, 0, 0] = CAST\nreturn 0",
    ] {
        let e = run("i64", body, "").expect_err(body);
        assert_eq!(e.code, "CAST_OUT_OF_RANGE", "{body}\n{}", e.message);
        run("i64", body, "    requires(f >= 0.0)\n    requires(f <= 9.0)\n    requires(all_in(y, 0, 9))\n").unwrap_or_else(|e| panic!("{body}\n{}", e.message));
    }
    assert_eq!(run("Tuple[i64, i64]", "return 1, CAST", "").unwrap_err().code, "CAST_OUT_OF_RANGE");
    // These are also read in states that the float analysis does not record, so a cast in them is never proved.
    for spec in ["    decreases(CAST + 8 - a)\n", "    invariant(a <= CAST + 5)\n    decreases(8 - a)\n"] {
        for guard in ["", "    requires(f >= 0.0)\n    requires(f <= 9.0)\n"] {
            let e = run("i64", &format!("{count}{spec}    a += 1\nreturn a"), guard).unwrap_err();
            assert_eq!(e.code, "CAST_OUT_OF_RANGE", "{spec}");
        }
    }
}

#[test]
fn limits_and_truncation_are_exact() {
    for (cast, result) in [("i64(-9223372036854775808.0)", "-9223372036854775807 - 1"), ("i64(9223372036854774784.0)", "9223372036854774784"), ("i64(u8(255.9))", "255"), ("i64(u8(-0.9))", "0"), ("i64(i8(-128.9))", "-128"), ("i64(i32(2147483647.5))", "2147483647"), ("i64(-1.9)", "-1")] {
        proves(&[], &format!("ensures(result == {result})\nreturn {cast}"));
    }
}

#[test]
fn the_message_says_what_to_do() {
    let hint = |requires: &[&str], body: &str| {
        let e = refuses("CAST_OUT_OF_RANGE", requires, body);
        (e.counterexample.unwrap_or_default(), e.suggestion.unwrap_or_default())
    };
    let (range, fix) = hint(&["f >= 0.0", "f <= 300.0"], "return i64(u8(f))");
    assert!(range.contains("`f` is in [0.000e0, 3.000e2]; u8 holds [0, 255]"), "{range}");
    assert!(fix.contains("min(max(f, 0.0), 255.0)") && !fix.contains("NaN"), "{fix}");
    let (_, fix) = hint(&[], "return i64(i32(g))");
    assert!(fix.contains("min(max(g, -2147483648.0), 2147483520.0)") && fix.contains("isnan"), "{fix}");
}

#[test]
fn checker_rejects_missing_and_forged_casts() {
    let art = proves(&["f >= 0.0", "f <= 9.5"], "return i64(f)");
    let rule = "RULE CAST_FLOAT_INT i64 LO 0 HI 9";
    assert!(art.pyrcert_text.contains(rule), "{}", art.pyrcert_text);
    let check = |cert: String, pyvir: &str| verify_certificate(&cert, Some(pyvir)).unwrap_err().to_string();
    for (forged, code) in [("RULE CAST_FLOAT_INT i64 LO 0 HI 8", "WITNESS_FABRICATED"), ("RULE CAST_FLOAT_INT u8 LO 0 HI 9", "WITNESS_FABRICATED"), ("RULE CAST_FLOAT_INT u8 LO 0 HI 256", "does not hold"), ("RULE CAST_FLOAT_INT i64 LO 9 HI 0", "does not hold"), ("RULE CAST_FLOAT_INT f32 LO 0 HI 9", "does not hold")] {
        let out = check(art.pyrcert_text.replace(rule, forged), &art.pyvir_text);
        assert!(out.contains(code), "{forged}: {out}");
    }
    let line = art.pyrcert_text.lines().find(|l| l.contains(rule)).unwrap();
    let missing = check(art.pyrcert_text.replace(&format!("{line}\n"), ""), &art.pyvir_text);
    assert!(missing.contains("OBLIGATION") || missing.contains("obligation"), "{missing}");
    // A certificate for a wider precondition, with a matching hash.
    let wider = art.pyvir_text.replace("9.5", "1e300");
    assert_ne!(wider, art.pyvir_text);
    let out = check(art.pyrcert_text.replace(&sha256_hex(art.pyvir_text.as_bytes()), &sha256_hex(wider.as_bytes())), &wider);
    assert!(out.contains("is not proved"), "{out}");
}

/// Half floats are bits on some targets, so a cast must convert their value.
#[test]
fn half_floats_are_converted_by_value() {
    for (ty, to_f32) in [("f16", "pyr_f16_to_f32"), ("bf16", "pyr_bf16_to_f32")] {
        for cast in ["i64", "i32", "i16", "i8", "u64", "u32", "u16", "u8"] {
            let src = format!("@verified\ndef k(x: {ty}) -> i64:\n    if not isfinite(x) or x < {ty}(0.0) or x > {ty}(100.0):\n        return 0\n    return i64({cast}(x))");
            let m = parse_python_module("m", &src).unwrap();
            let art = verify_module(&m).unwrap_or_else(|e| panic!("{src}\n{}", e.message));
            let c = emit_c_kernels_module(&m, &art.fn_var_types, &Default::default());
            assert!(c.contains(&format!("{to_f32}(x)")), "{c}");
        }
    }
}

/// Metal has no `double`. In `float`, 2147483647.0 is 2^31, which does not fit.
#[test]
fn metal_does_not_cast_an_f64() {
    let gpu = |limit: &str| {
        let src = format!("@verified\ndef k(x: Slice[f32], y: MutSlice[i32]) -> i64:\n    requires(len(y) == len(x))\n    requires(finite(x))\n    for i in prange(0, len(x)):\n        y[i] = i32(min(max({limit}), 0.0), 2147483520.0))\n    return len(x)");
        let m = parse_python_module("m", &src).unwrap();
        let art = verify_module(&m).unwrap_or_else(|e| panic!("{src}\n{}", e.message));
        emit_metal_bundle(&m, &art.fn_var_types, "").gpu_kernel_names
    };
    assert_eq!(gpu("f32(x[i]"), ["k"]);
    assert!(gpu("f64(x[i]").is_empty());
}

/// Every backend converts `e` of `q += e` to the type of `q` first, where it can become infinite or round up.
#[test]
fn augmented_assignment_converts_the_value_first() {
    let src = |requires: &str, ret: &str| format!("@verified\ndef k(g: f32, e: f64) -> i64:\n{requires}    q: f32 = g * f32(10.0)\n    q += e\n    {ret}");
    let limit = "if q < f32(0.0):\n        q = f32(0.0)\n    if q > f32(7.0):\n        q = f32(7.0)\n    return i64(q)";
    // `-inf + inf` is NaN, although `-inf + 1e300` is not.
    let e = verify(&src("    requires(g <= 0.0)\n    requires(e >= 0.0)\n    requires(e <= 1e300)\n", limit)).unwrap_err();
    assert_eq!(e.code, "CAST_OUT_OF_RANGE", "{}", e.message);
    verify(&src("    requires(g <= 0.0)\n    requires(e >= 0.0)\n    requires(e <= 1e30)\n", limit)).unwrap();
    // 4294967295.0 becomes 2^32 in `f32`. The sum with -128 is rounded back up to 2^32.
    let e = verify(&src("    requires(g >= -12.8)\n    requires(g <= -12.75)\n    requires(e >= 1000.0)\n    requires(e <= 4294967295.0)\n", "return i64(u32(q))")).unwrap_err();
    assert_eq!(e.code, "CAST_OUT_OF_RANGE", "{}", e.message);
}

/// `p += x` and `-p` must not use the stored bits of half floats.
#[test]
fn half_floats_are_computed_in_f32() {
    for ty in ["f16", "bf16"] {
        let src = format!("@verified\ndef k(x: {ty}, d: f64) -> f32:\n    p: {ty} = x\n    p += x\n    p *= d\n    return f32(-p)");
        let m = parse_python_module("m", &src).unwrap();
        let art = verify_module(&m).unwrap_or_else(|e| panic!("{src}\n{}", e.message));
        let c = emit_c_kernels_module(&m, &art.fn_var_types, &Default::default());
        for part in [format!("p = pyr_f32_to_{ty}((pyr_{ty}_to_f32(p) + pyr_{ty}_to_f32(x)));"), format!("p = pyr_f32_to_{ty}((pyr_{ty}_to_f32(p) * ((float)(d))));"), format!("pyr_{ty}_to_f32(pyr_f32_to_{ty}((-pyr_{ty}_to_f32(p))))")] {
            assert!(c.contains(&part), "{part}\n{}", c.lines().filter(|l| l.contains("p = ") || l.contains("p +=")).collect::<Vec<_>>().join("\n"));
        }
    }
}
