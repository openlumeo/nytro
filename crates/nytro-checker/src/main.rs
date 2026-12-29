//! Standalone CLI binary `nytro-check` — independent TCB proof-certificate,
//! PyVIR obligation-completeness, PEP 740 bundle, and optional external prover (`cvc5`/`z3`/`lean`) verifier.
//!
//! Usage:
//!   nytro-check <module.pyrcert> [--pyvir <module.pyvir>] [--smt <file.smt2>] [--smt-solver <bin>] [--lean <file.lean>] [--lean-bin <bin>] [--require-external]
//!   nytro-check --bundle <module.nytro-bundle.json> [--smt <file.smt2>] [--smt-solver <bin>] [--lean <file.lean>] [--lean-bin <bin>] [--require-external]

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{self, Command};
use std::time::Instant;

use nytro_checker::constant_time_compare;
use nytro_checker::sha256::sha256_hex;
use nytro_checker::{verify_certificate, PyvirInput};

struct ExternalOpts {
    smt_path: Option<String>,
    smt_solver: Option<String>,
    lean_path: Option<String>,
    lean_bin: Option<String>,
    tv_path: Option<String>,
    c_src_path: Option<String>,
    require_external: bool,
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        eprintln!(
            "Usage:\n  nytro-check <module.pyrcert> [--pyvir <module.pyvir>] [--smt <file.smt2>] [--smt-solver <bin>] [--lean <file.lean>] [--lean-bin <bin>] [--require-external]\n  nytro-check --bundle <module.nytro-bundle.json> [--smt <file.smt2>] [--smt-solver <bin>] [--lean <file.lean>] [--lean-bin <bin>] [--require-external]"
        );
        process::exit(1);
    }

    let mut bundle_path: Option<String> = None;
    let mut cert_path: Option<String> = None;
    let mut pyvir_path: Option<String> = None;
    let mut ext = ExternalOpts {
        smt_path: None,
        smt_solver: None,
        lean_path: None,
        lean_bin: None,
        tv_path: None,
        c_src_path: None,
        require_external: false,
    };

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--bundle" => {
                i += 1;
                bundle_path = args.get(i).cloned();
            }
            "--pyvir" => {
                i += 1;
                pyvir_path = args.get(i).cloned();
            }
            "--smt" => {
                i += 1;
                ext.smt_path = args.get(i).cloned();
            }
            "--smt-solver" => {
                i += 1;
                ext.smt_solver = args.get(i).cloned();
            }
            "--lean" => {
                i += 1;
                ext.lean_path = args.get(i).cloned();
            }
            "--lean-bin" => {
                i += 1;
                ext.lean_bin = args.get(i).cloned();
            }
            "--tv" => {
                i += 1;
                ext.tv_path = args.get(i).cloned();
            }
            "--c-src" => {
                i += 1;
                ext.c_src_path = args.get(i).cloned();
            }
            "--require-external" => {
                ext.require_external = true;
            }
            other if !other.starts_with("--") && cert_path.is_none() => {
                cert_path = Some(other.to_string());
            }
            other => {
                eprintln!("FAIL: unrecognized argument `{other}`");
                process::exit(2);
            }
        }
        i += 1;
    }

    if let Some(bp) = bundle_path {
        verify_bundle_cli(Path::new(&bp));
        run_external_provers(&ext, None);
        return;
    }

    let Some(cert_p) = cert_path else {
        eprintln!("FAIL: expected <module.pyrcert> or --bundle <module.nytro-bundle.json>");
        process::exit(2);
    };

    let cert_text = fs::read_to_string(&cert_p).unwrap_or_else(|e| {
        eprintln!("FAIL: cannot read certificate `{cert_p}`: {e}");
        process::exit(2);
    });
    let pyvir_text = pyvir_path.as_deref().map(|p| {
        fs::read_to_string(p).unwrap_or_else(|e| {
            eprintln!("FAIL: cannot read PyVIR `{p}`: {e}");
            process::exit(2);
        })
    });

    let t0 = Instant::now();
    let verified_pyvir_sha = match verify_certificate(&cert_text, pyvir_text.as_deref()) {
        Ok(rep) => {
            let us = t0.elapsed().as_micros();
            println!(
                "VERIFIED OK: module=`{}` funcs={} obligations={} sha256={}..{} pyvir_bound={} completeness_audited={} witnesses_bound={} ({us} us)",
                rep.module_name,
                rep.functions_checked,
                rep.obligations_checked,
                &rep.pyvir_sha256[..12],
                &rep.pyvir_sha256[52..],
                rep.pyvir_binding_verified,
                rep.completeness_audited,
                rep.semantic_witnesses_bound,
            );
            rep.pyvir_sha256
        }
        Err(e) => {
            eprintln!("VERIFICATION REJECTED: {e}");
            process::exit(1);
        }
    };

    run_external_provers(&ext, Some(&verified_pyvir_sha));
}

fn run_external_provers(ext: &ExternalOpts, expected_pyvir_sha: Option<&str>) {
    if let Some(smt_path) = &ext.smt_path {
        run_external_smt(smt_path, ext.smt_solver.as_deref(), ext.require_external);
    }
    if let Some(lean_path) = &ext.lean_path {
        run_external_lean(lean_path, ext.lean_bin.as_deref(), ext.require_external);
    }
    if let Some(tv_path) = &ext.tv_path {
        verify_tv_attestation(
            Path::new(tv_path),
            ext.c_src_path.as_deref(),
            expected_pyvir_sha,
            ext.smt_solver.as_deref(),
            ext.require_external,
        );
    }
}

fn verify_tv_attestation(
    tv_path: &Path,
    c_src_path: Option<&str>,
    expected_pyvir_sha: Option<&str>,
    smt_solver: Option<&str>,
    require_external: bool,
) {
    let t0 = Instant::now();
    let txt = fs::read_to_string(tv_path).unwrap_or_else(|e| {
        eprintln!("TV REJECTED: cannot read `{}`: {e}", tv_path.display());
        process::exit(1);
    });
    let dir = tv_path.parent().unwrap_or_else(|| Path::new("."));

    let get_str = |key: &str| -> String {
        let needle = format!("\"{key}\": \"");
        let start = txt.find(&needle).unwrap_or_else(|| {
            eprintln!("TV REJECTED: missing field `{key}` in `{}`", tv_path.display());
            process::exit(1);
        }) + needle.len();
        let end = txt[start..].find('"').unwrap_or_else(|| {
            eprintln!("TV REJECTED: unterminated field `{key}`");
            process::exit(1);
        });
        txt[start..start + end].to_string()
    };

    let schema = get_str("schema");
    if schema != "nytro.tv.v1" {
        eprintln!("TV REJECTED: unsupported schema `{schema}`");
        process::exit(1);
    }
    let status = get_str("status");
    if status != "VERIFIED_UNSAT" {
        eprintln!("TV REJECTED: status is `{status}`, expected `VERIFIED_UNSAT`");
        process::exit(1);
    }
    let tv_pyvir_sha = get_str("pyvir_sha256");
    if let Some(exp_sha) = expected_pyvir_sha {
        if tv_pyvir_sha != exp_sha {
            eprintln!(
                "TV REJECTED: TV_PYVIR_MISMATCH! cert pyvir_sha256={exp_sha}, tv pyvir_sha256={tv_pyvir_sha}"
            );
            process::exit(1);
        }
    }
    let tv_c11_sha = get_str("c11_sha256");
    let Some(c_p) = c_src_path else {
        eprintln!("TV REJECTED: `--tv` requires `--c-src <module_abi3.c>` to cryptographically bind lowered C11");
        process::exit(1);
    };
    let c_bytes = fs::read(c_p).unwrap_or_else(|e| {
        eprintln!("TV REJECTED: cannot read C11 source `{c_p}`: {e}");
        process::exit(1);
    });
    let act_c11_sha = sha256_hex(&c_bytes);
    if act_c11_sha != tv_c11_sha {
        eprintln!(
            "TV REJECTED: TV_C11_TAMPERED on `{c_p}`! expected={tv_c11_sha}, actual={act_c11_sha}"
        );
        process::exit(1);
    }
    let smt_file = get_str("tv_smt2_filename");
    let smt_sha_exp = get_str("tv_smt2_sha256");
    let smt_full = dir.join(&smt_file);
    let smt_bytes = fs::read(&smt_full).unwrap_or_else(|e| {
        eprintln!("TV REJECTED: missing `{}`: {e}", smt_full.display());
        process::exit(1);
    });
    let smt_sha_act = sha256_hex(&smt_bytes);
    if smt_sha_act != smt_sha_exp {
        eprintln!(
            "TV REJECTED: TV_SMT2_TAMPERED on `{}`! expected={smt_sha_exp}, actual={smt_sha_act}",
            smt_full.display()
        );
        process::exit(1);
    }

    // Independently re-run Z3 inside the TCB on every TV equivalence VC!
    let smt_full_str = smt_full.to_string_lossy().to_string();
    run_external_smt(&smt_full_str, smt_solver, require_external);

    let us = t0.elapsed().as_micros();
    println!(
        "TV VERIFIED OK: pyvir_sha256={}..{} c11_sha256={}..{} smt2_bound=true ({us} us)",
        &tv_pyvir_sha[..12],
        &tv_pyvir_sha[52..],
        &act_c11_sha[..12],
        &act_c11_sha[52..],
    );
}

fn find_executable(candidates: &[&str]) -> Option<PathBuf> {
    for &cand in candidates {
        let p = Path::new(cand);
        if (cand.contains('/') || cand.contains('\\')) && p.is_file() {
            return Some(p.to_path_buf());
        }
        if let Some(path_var) = env::var_os("PATH") {
            for dir in env::split_paths(&path_var) {
                let full = dir.join(cand);
                if full.is_file() {
                    return Some(full);
                }
            }
        }
    }
    None
}

fn run_external_smt(smt_path: &str, solver_override: Option<&str>, require_external: bool) {
    let smt_text = fs::read_to_string(smt_path).unwrap_or_else(|e| {
        eprintln!("EXTERNAL_SMT REJECTED: cannot read `{smt_path}`: {e}");
        process::exit(1);
    });
    let expected_checks = smt_text.matches("(check-sat)").count();

    let solver = match solver_override {
        Some(s) => find_executable(&[s]),
        None => find_executable(&["cvc5", "z3"]),
    };

    let Some(bin) = solver else {
        let msg = match solver_override {
            Some(s) => format!("requested SMT solver `{s}` not found"),
            None => "neither `cvc5` nor `z3` found in PATH".to_string(),
        };
        if require_external {
            eprintln!("EXTERNAL_SMT REJECTED: {msg} (--require-external set)");
            process::exit(1);
        }
        println!("EXTERNAL_SMT SKIPPED: {msg} (pass --require-external to fail closed)");
        return;
    };

    let solver_name = bin
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("smt");

    let t0 = Instant::now();
    let mut cmd = Command::new(&bin);
    if solver_name.contains("cvc5") {
        cmd.arg("--lang").arg("smt2").arg(smt_path);
    } else if solver_name.contains("z3") {
        cmd.arg("tactic.default_tactic=smt").arg(smt_path);
    } else {
        cmd.arg(smt_path);
    }
    let out = cmd.output().unwrap_or_else(|e| {
        eprintln!("EXTERNAL_SMT REJECTED: failed to spawn `{}`: {e}", bin.display());
        process::exit(1);
    });
    let ms = t0.elapsed().as_millis();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);

    if !out.status.success() {
        eprintln!(
            "EXTERNAL_SMT REJECTED: `{solver_name}` exited with {}\nstdout: {}\nstderr: {}",
            out.status,
            stdout.trim(),
            stderr.trim()
        );
        process::exit(1);
    }

    let mut unsat_count = 0usize;
    for raw in stdout.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with(';') {
            continue;
        }
        if line == "unsat" {
            unsat_count += 1;
        } else {
            eprintln!(
                "EXTERNAL_SMT REJECTED: `{solver_name}` returned non-unsat verdict `{line}` on `{smt_path}`"
            );
            process::exit(1);
        }
    }

    if expected_checks > 0 && unsat_count != expected_checks {
        eprintln!(
            "EXTERNAL_SMT REJECTED: `{smt_path}` contains {expected_checks} (check-sat) query(s) but `{solver_name}` returned {unsat_count} unsat verdict(s)"
        );
        process::exit(1);
    }

    println!(
        "EXTERNAL_SMT OK: solver=`{solver_name}` unsat_vcs={unsat_count}/{expected_checks} ({ms} ms)"
    );
}

fn run_external_lean(lean_path: &str, lean_override: Option<&str>, require_external: bool) {
    if !Path::new(lean_path).is_file() {
        eprintln!("EXTERNAL_LEAN REJECTED: file `{lean_path}` not found");
        process::exit(1);
    }

    let prover = match lean_override {
        Some(s) => find_executable(&[s]),
        None => find_executable(&["lean"]),
    };

    let Some(bin) = prover else {
        let msg = match lean_override {
            Some(s) => format!("requested Lean prover `{s}` not found"),
            None => "`lean` not found in PATH".to_string(),
        };
        if require_external {
            eprintln!("EXTERNAL_LEAN REJECTED: {msg} (--require-external set)");
            process::exit(1);
        }
        println!("EXTERNAL_LEAN SKIPPED: {msg} (pass --require-external to fail closed)");
        return;
    };

    let prover_name = bin
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("lean");

    let t0 = Instant::now();
    let out = Command::new(&bin).arg(lean_path).output().unwrap_or_else(|e| {
        eprintln!("EXTERNAL_LEAN REJECTED: failed to spawn `{}`: {e}", bin.display());
        process::exit(1);
    });
    let ms = t0.elapsed().as_millis();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);

    if !out.status.success() {
        eprintln!(
            "EXTERNAL_LEAN REJECTED: `{prover_name}` failed on `{lean_path}` ({})\nstdout: {}\nstderr: {}",
            out.status,
            stdout.trim(),
            stderr.trim()
        );
        process::exit(1);
    }

    println!("EXTERNAL_LEAN OK: prover=`{prover_name}` file=`{lean_path}` ({ms} ms)");
}

fn verify_bundle_cli(bundle_path: &Path) {
    let t0 = Instant::now();
    let txt = fs::read_to_string(bundle_path).unwrap_or_else(|e| {
        eprintln!("BUNDLE REJECTED: cannot read `{}`: {e}", bundle_path.display());
        process::exit(1);
    });
    let dir = bundle_path.parent().unwrap_or_else(|| Path::new("."));

    let get_field = |key: &str| -> &str {
        let needle = format!("\"{key}\": \"");
        let start = txt.find(&needle).unwrap_or_else(|| {
            eprintln!("BUNDLE REJECTED: missing field `{key}`");
            process::exit(1);
        }) + needle.len();
        let end = txt[start..].find('"').unwrap_or_else(|| {
            eprintln!("BUNDLE REJECTED: unterminated field `{key}`");
            process::exit(1);
        });
        &txt[start..start + end]
    };

    let schema = get_field("schema");
    if schema != "nytro.pep740.bundle.v1" {
        eprintln!("BUNDLE REJECTED: unsupported schema `{schema}`");
        process::exit(1);
    }
    let so_file = get_field("so_filename");
    let so_sha_exp = get_field("so_sha256");
    let pyvir_file = get_field("pyvir_filename");
    let pyvir_sha_exp = get_field("pyvir_sha256");
    let cert_file = get_field("pyrcert_filename");
    let cert_sha_exp = get_field("pyrcert_sha256");

    let so_bytes = fs::read(dir.join(so_file)).unwrap_or_else(|e| {
        eprintln!("BUNDLE REJECTED: missing `{so_file}`: {e}");
        process::exit(1);
    });
    let so_sha_act = sha256_hex(&so_bytes);
    if !constant_time_compare(so_sha_exp, &so_sha_act) {
        eprintln!(
            "BUNDLE REJECTED: BINARY TAMPERING DETECTED on `{so_file}`! expected={so_sha_exp}, actual={so_sha_act}"
        );
        process::exit(1);
    }

    let cert_text = fs::read_to_string(dir.join(cert_file)).unwrap_or_else(|e| {
        eprintln!("BUNDLE REJECTED: missing `{cert_file}`: {e}");
        process::exit(1);
    });
    if !constant_time_compare(cert_sha_exp, &sha256_hex(cert_text.as_bytes())) {
        eprintln!("BUNDLE REJECTED: certificate digest mismatch on `{cert_file}`");
        process::exit(1);
    }

    let pyvir_text = fs::read_to_string(dir.join(pyvir_file)).unwrap_or_else(|e| {
        eprintln!("BUNDLE REJECTED: missing `{pyvir_file}`: {e}");
        process::exit(1);
    });
    let pyvir = PyvirInput::new(&pyvir_text);
    if !constant_time_compare(pyvir_sha_exp, pyvir.sha256()) {
        eprintln!("BUNDLE REJECTED: PyVIR digest mismatch on `{pyvir_file}`");
        process::exit(1);
    }

    match pyvir.verify_certificate(&cert_text) {
        Ok(rep) => {
            let us = t0.elapsed().as_micros();
            println!(
                "BUNDLE VERIFIED OK: module=`{}` funcs={} obligations={} completeness_audited={} witnesses_bound={} so_sha256={}..{} pyvir_sha256={}..{} ({us} us)",
                rep.module_name,
                rep.functions_checked,
                rep.obligations_checked,
                rep.completeness_audited,
                rep.semantic_witnesses_bound,
                &so_sha_act[..12],
                &so_sha_act[52..],
                &rep.pyvir_sha256[..12],
                &rep.pyvir_sha256[52..],
            );
        }
        Err(e) => {
            eprintln!("BUNDLE REJECTED: proof certificate check failed: {e}");
            process::exit(1);
        }
    }
}
