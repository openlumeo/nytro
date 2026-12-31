//! `nytro` CLI — Compile, verify, fuzz-oracle, bundle, and build proof-carrying CPython `abi3` extensions.
//!
//! Usage:
//!   nytro verify      <file.py> [--out-dir <dir>]
//!   nytro build       <file.py> --out-dir <dir> [--runtime-lib <path>] [--python-include <dir>]
//!   nytro fuzz-oracle <file.py> --fn <name> [--cases <N>]
//!   nytro bundle      <build_dir>/<module_name>
//!   nytro ptx-audit   <file.ptx>

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process;
use std::time::Instant;

use nytro_checker::sha256::sha256_hex;
use nytro_checker::verify_certificate;
use nytro_cli::{
    CodegenBackend, compile_native_library_with_options, compile_python_file_with_options,
    detect_python_include, detect_runtime_lib, frontend, vm,
};

/// Runs the checker's zero-`.local` audit on external PTX. There is deliberately no opt-out flag.
fn run_ptx_audit(path: &str) {
    let audit = fs::read_to_string(path)
        .map_err(|e| format!("cannot read `{path}`: {e}"))
        .and_then(|ptx| nytro_checker::ptx_audit::require_zero_local_stack(&ptx, &[]));
    match audit {
        Ok(a) if !a.entries.is_empty() => {
            println!("[nytro] ptx-audit OK entries={} zero_local_stack_proved=true", a.entries.len());
        }
        Ok(_) => {
            eprintln!("[nytro] ptx-audit FAILED: no `.entry` found");
            process::exit(1);
        }
        Err(e) => {
            eprintln!("[nytro] ptx-audit FAILED: {e}");
            process::exit(1);
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if !args.is_empty() && args[0] == "lsp" {
        process::exit(nytro_cli::lsp::run_lsp_stdio());
    }
    if args.len() < 2 || args[0] == "-h" || args[0] == "--help" {
        eprintln!(
            "Usage:\n  nytro verify <file.py> [--out-dir <dir>]\n  nytro build <file.py> --out-dir <dir> [--backend c|rust|metal|cuda|rocm] [--strict-fp] [--emit-c-lib] [--emit-rust-crate] [--hard-realtime] [--emit-header-only] [--runtime-lib <path>] [--python-include <dir>]\n  nytro fuzz-oracle <file.py> --fn <name> [--cases <N>]\n  nytro bundle <build_dir>/<module>\n  nytro ptx-audit <file.ptx>\n  nytro lsp"
        );
        process::exit(1);
    }

    let cmd = args[0].as_str();
    if cmd == "fuzz-oracle" {
        run_fuzz_oracle(&args[1..]);
        return;
    }
    if cmd == "bundle" {
        run_bundle(&args[1]);
        return;
    }
    if cmd == "ptx-audit" {
        run_ptx_audit(&args[1]);
        return;
    }
    if cmd == "gpu-build" {
        run_gpu_build(&args[1..]);
        return;
    }

    let verify_only = match cmd {
        "verify" => true,
        "build" => false,
        other => {
            eprintln!("Unknown subcommand `{other}` (expected verify|build|fuzz-oracle|bundle|ptx-audit)");
            process::exit(2);
        }
    };

    let input_py = PathBuf::from(&args[1]);
    let mut out_dir = PathBuf::from("build");
    let mut runtime_lib: Option<PathBuf> = None;
    let mut python_include: Option<PathBuf> = None;
    let mut backend = CodegenBackend::default_from_env();
    let mut strict_fp = env::var("NYTRO_STRICT_FP")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let mut emit_c_lib = false;
    let mut emit_rust_crate = false;
    let mut hard_realtime = env::var("NYTRO_HARD_REALTIME")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let mut emit_header_only = false;

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--out-dir" => {
                i += 1;
                out_dir = PathBuf::from(&args[i]);
            }
            "--runtime-lib" => {
                i += 1;
                runtime_lib = Some(PathBuf::from(&args[i]));
            }
            "--python-include" => {
                i += 1;
                python_include = Some(PathBuf::from(&args[i]));
            }
            "--backend" => {
                i += 1;
                backend = CodegenBackend::from_name(&args[i]).unwrap_or_else(|e| {
                    eprintln!("{e}");
                    process::exit(2);
                });
            }
            "--strict-fp" => {
                strict_fp = true;
            }
            "--emit-c-lib" => {
                emit_c_lib = true;
            }
            "--emit-rust-crate" => {
                emit_rust_crate = true;
            }
            "--hard-realtime" => {
                hard_realtime = true;
            }
            "--emit-header-only" => {
                emit_header_only = true;
            }
            other => {
                eprintln!("Unknown flag `{other}`");
                process::exit(2);
            }
        }
        i += 1;
    }

    let t0 = Instant::now();
    if !verify_only && (emit_c_lib || emit_rust_crate || emit_header_only) {
        match compile_native_library_with_options(
            &input_py,
            &out_dir,
            strict_fp,
            emit_rust_crate,
            backend,
            hard_realtime,
            emit_header_only,
        ) {
            Ok(rep) => {
                let ms = t0.elapsed().as_millis();
                println!(
                    "BUILT NATIVE LIB `{}` [zero-python {}/c++20{} | {}]: {} obligations proved & self-checked (strict_fp={}, hard_realtime={}) | sha256={}..{} ({ms} ms)\n  header:   {}\n  static:   {} (sha256={}..{})\n  shared:   {} (sha256={}..{})\n  cmake:    {}\n  manifest: {}\n  pyrcert:  {}\n  pyvir:    {}",
                    rep.module_name,
                    rep.backend.as_str(),
                    if rep.rust_crate_dir.is_some() { "+rust" } else { "" },
                    rep.toolchain,
                    rep.obligations_verified,
                    rep.strict_fp,
                    rep.hard_realtime,
                    &rep.pyvir_sha256[..12],
                    &rep.pyvir_sha256[52..],
                    rep.header_path.display(),
                    rep.static_lib_path.display(),
                    &rep.static_lib_sha256[..12],
                    &rep.static_lib_sha256[52..],
                    rep.shared_lib_path.display(),
                    &rep.shared_lib_sha256[..12],
                    &rep.shared_lib_sha256[52..],
                    rep.cmake_path.display(),
                    rep.manifest_path.display(),
                    rep.cert_path.display(),
                    rep.pyvir_path.display(),
                );
                if let Some(inl) = &rep.inline_header_path {
                    println!("  inline:   {}", inl.display());
                }
                if let Some(gpu_art) = &rep.gpu_artifact_path {
                    println!(
                        "  gpu:      {} ({} kernels: [{}])",
                        gpu_art.display(),
                        rep.gpu_kernels.len(),
                        rep.gpu_kernels.join(", ")
                    );
                }
                if let Some(rs_dir) = &rep.rust_crate_dir {
                    println!("  rust:     {}", rs_dir.display());
                }
                return;
            }
            Err(e) => {
                eprintln!("NYTRO REJECTED `{}`:\n{e}", input_py.display());
                process::exit(1);
            }
        }
    }
    let rt_path = if !verify_only && backend == CodegenBackend::Rust {
        runtime_lib.unwrap_or_else(detect_runtime_lib)
    } else {
        runtime_lib.unwrap_or_default()
    };
    let py_inc = if verify_only {
        PathBuf::new()
    } else {
        python_include.unwrap_or_else(detect_python_include)
    };
    match compile_python_file_with_options(
        &input_py,
        &out_dir,
        &rt_path,
        &py_inc,
        verify_only,
        backend,
        strict_fp,
    ) {
        Ok(rep) => {
            let ms = t0.elapsed().as_millis();
            if verify_only {
                println!(
                    "VERIFIED `{}`: {} obligations proved & self-checked (cas_hit={}, simd_loops={}) | sha256={}..{} ({ms} ms)\n  pyvir:   {}\n  pyrcert: {}\n  smt2:    {}",
                    rep.module_name,
                    rep.obligations_verified,
                    rep.cas_hit,
                    rep.simd_loops_certified,
                    &rep.pyvir_sha256[..12],
                    &rep.pyvir_sha256[52..],
                    rep.pyvir_path.display(),
                    rep.cert_path.display(),
                    rep.smt2_path.display(),
                );
            } else {
                println!(
                    "BUILT `{}` [{}]: {} obligations proved & self-checked (simd_loops={}) | sha256={}..{} ({ms} ms)\n  so:      {}\n  pyrcert: {}\n  pyvir:   {}\n  smt2:    {}",
                    rep.module_name,
                    rep.backend.as_str(),
                    rep.obligations_verified,
                    rep.simd_loops_certified,
                    &rep.pyvir_sha256[..12],
                    &rep.pyvir_sha256[52..],
                    rep.so_path.display(),
                    rep.cert_path.display(),
                    rep.pyvir_path.display(),
                    rep.smt2_path.display(),
                );
            }
        }
        Err(e) => {
            eprintln!("NYTRO REJECTED `{}`:\n{e}", input_py.display());
            process::exit(1);
        }
    }
}

fn run_fuzz_oracle(args: &[String]) {
    let input_py = Path::new(&args[0]);
    let mut fn_name = String::new();
    let mut cases = 40usize;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--fn" => {
                i += 1;
                fn_name = args[i].clone();
            }
            "--cases" => {
                i += 1;
                cases = args[i].parse().expect("valid --cases");
            }
            other => {
                eprintln!("Unknown flag `{other}`");
                process::exit(2);
            }
        }
        i += 1;
    }
    let src = fs::read_to_string(input_py).unwrap_or_else(|e| {
        eprintln!("failed to read `{}`: {e}", input_py.display());
        process::exit(2);
    });
    let mod_name = input_py.file_stem().and_then(|s| s.to_str()).unwrap_or("mod");
    let module = frontend::parse_python_module(mod_name, &src).unwrap_or_else(|e| {
        eprintln!("parse error: {e}");
        process::exit(1);
    });
    let func = module
        .functions
        .iter()
        .find(|f| f.name == fn_name)
        .unwrap_or_else(|| {
            eprintln!("function `{fn_name}` not found in `{}`", input_py.display());
            process::exit(1);
        });
    let vectors = vm::generate_oracle_fuzz_vectors(&module, func, cases).unwrap_or_else(|e| {
        eprintln!("VM oracle error: {e}");
        process::exit(1);
    });
    for v in vectors {
        println!("{}", v.to_json());
    }
}

/// Packages `.abi3.so` + `.pyrcert` + `.pyvir` + `.smt2` into a PEP 740 / OCI-ORAS
/// cryptographic proof-carrying attestation bundle (`.nytro-bundle.json`).
fn run_bundle(prefix: &str) {
    let base = PathBuf::from(prefix);
    let dir = base.parent().unwrap_or_else(|| Path::new("."));
    let module_name = base
        .file_name()
        .and_then(|s| s.to_str())
        .expect("valid module prefix");

    let ext_suffix = nytro_cli::python_ext_suffix();
    let so_file = if dir.join(format!("{module_name}.{ext_suffix}")).is_file() {
        format!("{module_name}.{ext_suffix}")
    } else {
        format!("{module_name}.abi3.so")
    };
    let cert_file = format!("{module_name}.pyrcert");
    let pyvir_file = format!("{module_name}.pyvir");
    let smt2_file = format!("{module_name}.smt2");

    let so_bytes = fs::read(dir.join(&so_file)).expect("read .abi3.so");
    let cert_text = fs::read_to_string(dir.join(&cert_file)).expect("read .pyrcert");
    let pyvir_text = fs::read_to_string(dir.join(&pyvir_file)).expect("read .pyvir");
    let smt2_text = fs::read_to_string(dir.join(&smt2_file)).unwrap_or_default();

    let rep = verify_certificate(&cert_text, Some(&pyvir_text)).unwrap_or_else(|e| {
        eprintln!("BUNDLE REFUSED: nytro-checker rejected cert: {e}");
        process::exit(1);
    });

    let so_sha = sha256_hex(&so_bytes);
    let cert_sha = sha256_hex(cert_text.as_bytes());
    let smt2_sha = sha256_hex(smt2_text.as_bytes());

    let bundle_json = format!(
        "{{\n\
         \x20 \"schema\": \"nytro.pep740.bundle.v1\",\n\
         \x20 \"module\": \"{module_name}\",\n\
         \x20 \"obligations_verified\": {},\n\
         \x20 \"so_filename\": \"{so_file}\",\n\
         \x20 \"so_sha256\": \"{so_sha}\",\n\
         \x20 \"so_bytes\": {},\n\
         \x20 \"pyvir_filename\": \"{pyvir_file}\",\n\
         \x20 \"pyvir_sha256\": \"{}\",\n\
         \x20 \"pyrcert_filename\": \"{cert_file}\",\n\
         \x20 \"pyrcert_sha256\": \"{cert_sha}\",\n\
         \x20 \"smt2_filename\": \"{smt2_file}\",\n\
         \x20 \"smt2_sha256\": \"{smt2_sha}\"\n\
         }}\n",
        rep.obligations_checked,
        so_bytes.len(),
        rep.pyvir_sha256
    );
    let out_path = dir.join(format!("{module_name}.nytro-bundle.json"));
    fs::write(&out_path, &bundle_json).expect("write bundle json");
    println!(
        "BUNDLED PEP-740 ATTESTATION `{}`: obligations={} so_sha256={}..{} pyvir_sha256={}..{}",
        out_path.display(),
        rep.obligations_checked,
        &so_sha[..12],
        &so_sha[52..],
        &rep.pyvir_sha256[..12],
        &rep.pyvir_sha256[52..],
    );
}

/// Track 3 Verified Multi-Target GPU Compiler (`nytro gpu-build <file.py> --out-dir <dir>`):
/// Verifies `GPU_RACE_FREE` + emits Apple Metal (`.metal`), NVIDIA Hopper PTX (`.ptx`),
/// Unified Lean 4 proof (`.lean`), `.pyrcert`, `.pyvir`, `.smt2`, and compiles the macOS
/// `Metal.framework` Objective-C host launcher!
fn run_gpu_build(args: &[String]) {
    let input_py = PathBuf::from(&args[0]);
    let mut out_dir = PathBuf::from("build/gpu");
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--out-dir" {
            i += 1;
            out_dir = PathBuf::from(&args[i]);
        }
        i += 1;
    }

    let t0 = Instant::now();
    let src = fs::read_to_string(&input_py).unwrap_or_else(|e| {
        eprintln!("failed to read `{}`: {e}", input_py.display());
        process::exit(2);
    });
    let mod_name = input_py
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("gpu_mod")
        .replace('-', "_");

    let mut module = frontend::parse_python_module(&mod_name, &src).unwrap_or_else(|e| {
        eprintln!("PARSE ERROR: {e}");
        process::exit(1);
    });
    let ae_stats = nytro_cli::aegraph::optimize_module(&mut module);
    let verified = nytro_cli::verifier::verify_module_with_aegraph(&module, Some(&ae_stats))
        .unwrap_or_else(|e| {
            eprintln!("NYTRO GPU VERIFICATION REJECTED `{}`:\n{e}\n{}", input_py.display(), e.to_json());
            process::exit(1);
        });

    let gpu = nytro_cli::codegen_gpu::emit_gpu_targets(
        &module,
        &verified.fn_var_types,
        &verified.pyvir_sha256,
    );
    if gpu.gpu_kernel_count == 0 {
        eprintln!("No `requires(gpu_grid(...))` GPU kernels found in `{}`", input_py.display());
        process::exit(1);
    }

    let lean = nytro_cli::codegen_lean4::emit_lean4_theorems(
        &module,
        &verified.pyvir_sha256,
        &verified.pyrcert_text,
    );

    fs::create_dir_all(&out_dir).expect("create gpu out dir");
    let msl_path = out_dir.join(format!("{mod_name}.metal"));
    let ptx_path = out_dir.join(format!("{mod_name}.ptx"));
    let lean_path = out_dir.join(format!("{mod_name}.lean"));
    let cert_path = out_dir.join(format!("{mod_name}.pyrcert"));
    let pyvir_path = out_dir.join(format!("{mod_name}.pyvir"));
    let objc_path = out_dir.join(format!("{mod_name}_metal_host.m"));
    let host_bin = out_dir.join(format!("{mod_name}_metal_host"));

    fs::write(&msl_path, &gpu.metal_msl).expect("write .metal");
    fs::write(&ptx_path, &gpu.nvidia_ptx).expect("write .ptx");
    fs::write(&lean_path, &lean).expect("write .lean");
    fs::write(&cert_path, &verified.pyrcert_text).expect("write .pyrcert");
    fs::write(&pyvir_path, &verified.pyvir_text).expect("write .pyvir");
    fs::write(&objc_path, &gpu.metal_host_objc).expect("write _metal_host.m");

    if cfg!(target_os = "macos") {
        let cc = std::process::Command::new("clang")
            .args(["-fobjc-arc", "-O2", "-framework", "Metal", "-framework", "Foundation"])
            .arg(&objc_path)
            .arg("-o")
            .arg(&host_bin)
            .output()
            .expect("invoke clang for Metal host");
        if !cc.status.success() {
            eprintln!("Metal host compile failed:\n{}", String::from_utf8_lossy(&cc.stderr));
            process::exit(1);
        }
    }

    let ms = t0.elapsed().as_millis();
    let host_disp = if cfg!(target_os = "macos") {
        host_bin.display().to_string()
    } else {
        "(macOS Metal.framework host skipped on non-macOS)".to_string()
    };
    println!(
        "GPU-BUILT `{mod_name}`: {} race-free kernel(s), {} obligations proved & TCB-checked ({ms} ms)\n  metal:   {}\n  ptx:     {}\n  lean4:   {}\n  pyrcert: {}\n  host:    {}",
        gpu.gpu_kernel_count,
        verified.total_obligations,
        msl_path.display(),
        ptx_path.display(),
        lean_path.display(),
        cert_path.display(),
        host_disp,
    );
}
