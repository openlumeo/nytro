pub mod aegraph;
pub mod audit;
pub mod cas;
pub mod codegen_c_abi3;
pub mod codegen_c_kernels;
pub mod codegen_c_native;
pub mod codegen_cuda;
pub mod codegen_gpu;
pub mod codegen_lean4;
pub mod codegen_metal;
pub mod codegen_rocm;
pub mod codegen_rust;
pub mod frontend;
pub mod gpu_passes;
pub mod inline;
pub mod lsp;
pub mod narrow_simd;
pub mod ptx_entry;
pub mod pyvir;
pub mod verifier;
pub mod vm;

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CodegenBackend {
    /// Direct verified C11/LLVM backend fused with embedded Active Borrow Registry (zero `rustc` needed!).
    C11,
    /// Bounds-elided Rust/LLVM staticlib backend (`rustc --crate-type=staticlib` + `libnytro_runtime.a`).
    Rust,
    /// Live Apple Silicon Metal GPU backend (`Metal.framework` zero-copy unified memory + verified C11 CPU fallback).
    Metal,
    /// Dynamic `libcuda` NVIDIA PTX GPU backend (`dlopen("libcuda.so.1")` + verified C11 CPU fallback).
    Cuda,
    /// Dynamic `libamdhip64.so` + `libhiprtc.so` AMD ROCm/HIP GPU backend (CDNA MFMA + wave64 + verified C11 CPU fallback).
    Rocm,
}

impl CodegenBackend {
    pub fn as_str(&self) -> &'static str {
        match self {
            CodegenBackend::C11 => "c11",
            CodegenBackend::Rust => "rust",
            CodegenBackend::Metal => "metal",
            CodegenBackend::Cuda => "cuda",
            CodegenBackend::Rocm => "rocm",
        }
    }

    pub fn from_name(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "c" | "c11" | "auto" => Ok(CodegenBackend::C11),
            "rust" | "rs" => Ok(CodegenBackend::Rust),
            "metal" | "gpu" | "mps" => Ok(CodegenBackend::Metal),
            "cuda" | "ptx" | "nvidia" => Ok(CodegenBackend::Cuda),
            "rocm" | "hip" | "amd" => Ok(CodegenBackend::Rocm),
            other => Err(format!("unknown backend `{other}` (expected `c`, `rust`, `metal`, `cuda`, or `rocm`)")),
        }
    }

    pub fn default_from_env() -> Self {
        if let Ok(v) = env::var("NYTRO_BACKEND") {
            if let Ok(b) = Self::from_name(&v) {
                return b;
            }
        }
        CodegenBackend::C11
    }
}

/// Platform-native CPython extension suffix (`pyd` on Windows, `abi3.so` on macOS/Linux).
pub fn python_ext_suffix() -> &'static str {
    if cfg!(target_os = "windows") {
        "pyd"
    } else {
        "abi3.so"
    }
}

/// Code of errors from the C, Rust, Metal, CUDA or ROCm toolchain. They say nothing about the proof.
pub const TOOLCHAIN_ERROR: &str = "TOOLCHAIN_ERROR";

/// Ends `message` with the same one-line JSON record as a failed proof, but with code `TOOLCHAIN_ERROR`.
fn toolchain_error(message: String) -> String {
    let message = message.trim_end();
    let hint = if message.contains("Python.h") || message.contains("pyconfig.h") {
        "install the Python development headers or set NYTRO_PYTHON_INCLUDE to the folder with Python.h"
    } else if message.starts_with("failed to invoke") {
        "install it and put it on PATH; CC and AR name another C compiler or archiver"
    } else {
        "the proof passed; see the compiler output"
    };
    format!(
        "{message}\n{{\"status\":\"FAIL\",\"code\":\"{TOOLCHAIN_ERROR}\",\"message\":\"{}\",\"suggestion\":\"{hint}\"}}",
        audit::json_esc(message)
    )
}

/// The JSON record of a toolchain failure, if `error` is one.
pub fn toolchain_record(error: &str) -> Option<&str> {
    let last = error.lines().next_back()?;
    last.starts_with(&format!("{{\"status\":\"FAIL\",\"code\":\"{TOOLCHAIN_ERROR}\"")).then_some(last)
}

/// Locates the `Python.h` include directory across macOS, Linux, Windows, venvs, Homebrew, and Conda.
pub fn detect_python_include() -> PathBuf {
    if let Ok(p) = env::var("NYTRO_PYTHON_INCLUDE") {
        let pb = PathBuf::from(p);
        if pb.join("Python.h").exists() {
            return pb;
        }
    }
    let mut py_candidates: Vec<String> = Vec::new();
    for var in ["NYTRO_PYTHON", "PYTHON"] {
        if let Ok(p) = env::var(var) {
            if !p.trim().is_empty() {
                py_candidates.push(p);
            }
        }
    }
    py_candidates.extend(["python3".to_string(), "python3.11".to_string(), "python".to_string()]);
    for py in &py_candidates {
        if let Ok(out) = Command::new(py)
            .args(["-c", "import sysconfig; print(sysconfig.get_path('include') or '')"])
            .output()
        {
            if out.status.success() {
                let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if !s.is_empty() {
                    let pb = PathBuf::from(&s);
                    if pb.join("Python.h").exists() {
                        return pb;
                    }
                }
            }
        }
    }
    for c in [
        "/opt/homebrew/opt/python@3.11/Frameworks/Python.framework/Versions/3.11/include/python3.11",
        "/Library/Developer/CommandLineTools/Library/Frameworks/Python3.framework/Versions/3.9/Headers",
        "/usr/include/python3.12",
        "/usr/include/python3.11",
        "/usr/include/python3.10",
        "/usr/include/python3.9",
    ] {
        let p = PathBuf::from(c);
        if p.join("Python.h").exists() {
            return p;
        }
    }
    PathBuf::from("/usr/include/python3")
}

fn is_msvc_compiler(cc_bin: &str) -> bool {
    let trimmed = cc_bin.trim().trim_matches('"').trim_matches('\'');
    let file_name = trimmed.rsplit(['/', '\\']).next().unwrap_or(trimmed);
    let stem = file_name
        .strip_suffix(".exe")
        .or_else(|| file_name.strip_suffix(".EXE"))
        .unwrap_or(file_name);
    stem.eq_ignore_ascii_case("cl")
}

fn is_clang18_x86_64(cc_bin: &str) -> bool {
    if !cfg!(target_arch = "x86_64") {
        return false;
    }
    if !cc_bin.to_ascii_lowercase().contains("clang") {
        return false;
    }
    let Ok(out) = Command::new(cc_bin).arg("--version").output() else {
        return false;
    };
    let s = String::from_utf8_lossy(&out.stdout);
    !s.contains("Apple clang") && s.contains("clang version 18.")
}

fn detect_c_compiler() -> String {
    if let Ok(custom_cc) = env::var("CC") {
        let trimmed = custom_cc.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    if cfg!(target_os = "windows") {
        "cl.exe".to_string()
    } else if Path::new("/usr/bin/clang").is_file() {
        "clang".to_string()
    } else {
        "cc".to_string()
    }
}

fn msvc_supports_avx2() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        false
    }
}

fn detect_python_libs_dir(python_include: &Path) -> Option<PathBuf> {
    if let Some(libs) = python_include.parent().map(|p| p.join("libs")) {
        if libs.is_dir() {
            return Some(libs);
        }
    }
    let mut candidates: Vec<String> = Vec::new();
    for var in ["NYTRO_PYTHON", "PYTHON"] {
        if let Ok(p) = env::var(var) {
            if !p.trim().is_empty() {
                candidates.push(p);
            }
        }
    }
    candidates.push("python3".to_string());
    candidates.push("python".to_string());
    for py in &candidates {
        if let Ok(out) = Command::new(py)
            .args([
                "-c",
                "import os, sys; print(os.path.join(sys.base_prefix, 'libs'))",
            ])
            .output()
        {
            if out.status.success() {
                let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if !s.is_empty() {
                    let pb = PathBuf::from(&s);
                    if pb.is_dir() {
                        return Some(pb);
                    }
                }
            }
        }
    }
    None
}

fn replace_file_atomic(src: &Path, dst: &Path) -> Result<(), String> {
    #[cfg(windows)]
    {
        if dst.exists() {
            let _ = fs::remove_file(dst);
        }
    }
    fs::rename(src, dst).map_err(|e| e.to_string())
}

fn invoke_msvc_shared_build(
    cc_bin: &str,
    python_include: &Path,
    src_path: &Path,
    extra_libs: &[&Path],
    out_path: &Path,
    strict_fp: bool,
    portable_mode: bool,
    backend_label: &str,
) -> Result<(), String> {
    let obj_path = src_path.with_extension("obj");
    let exp_path = out_path.with_extension("exp");
    let lib_path = out_path.with_extension("lib");
    let pdb_path = out_path.with_extension("pdb");

    let mut cmd = Command::new(cc_bin);
    cmd.args(["/nologo", "/std:c11", "/O2", "/MD", "/LD"]);
    if strict_fp {
        cmd.args(["/fp:precise", "/fp:contract-", "/DNYTRO_STRICT_FP"]);
    } else if !portable_mode && msvc_supports_avx2() {
        cmd.arg("/arch:AVX2");
    }
    cmd.arg(format!("/I{}", python_include.display()))
        .arg(src_path);
    for lib in extra_libs {
        cmd.arg(lib);
    }
    cmd.arg(format!("/Fo:{}", obj_path.display()));
    // Always pass `/link /OUT:<exact_path>` so MSVC does not append `.dll` to `.abi3.so.tmp.<pid>`.
    cmd.args(["/link", &format!("/OUT:{}", out_path.display())]);
    if let Some(libs_dir) = detect_python_libs_dir(python_include) {
        cmd.arg(format!("/LIBPATH:{}", libs_dir.display()));
    }
    let out = cmd
        .output()
        .map_err(|e| toolchain_error(format!("failed to invoke {cc_bin}: {e}")));

    let _ = fs::remove_file(&obj_path);
    let _ = fs::remove_file(&exp_path);
    let _ = fs::remove_file(&lib_path);
    let _ = fs::remove_file(&pdb_path);

    let out = out?;
    if !out.status.success() {
        let _ = fs::remove_file(out_path);
        return Err(toolchain_error(format!(
            "{cc_bin} {backend_label} build failed:\n{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        )));
    }
    Ok(())
}

/// Locates `libnytro_runtime.a` via env var, sibling of the running executable (bundled wheel `_bin/`),
/// or workspace `target/release/`.
pub fn detect_runtime_lib() -> PathBuf {
    if let Ok(p) = env::var("NYTRO_RUNTIME_LIB") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return pb;
        }
    }
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            let sib = dir.join("libnytro_runtime.a");
            if sib.is_file() {
                return sib;
            }
        }
    }
    PathBuf::from("target/release/libnytro_runtime.a")
}

#[derive(Clone, Debug)]
pub struct BuildReport {
    pub module_name: String,
    pub backend: CodegenBackend,
    pub pyvir_sha256: String,
    pub obligations_verified: usize,
    pub cas_hit: bool,
    pub simd_loops_certified: usize,
    pub pyvir_path: PathBuf,
    pub cert_path: PathBuf,
    pub smt2_path: PathBuf,
    pub so_path: PathBuf,
}

/// Full end-to-end Nytro pipeline using the default backend (`NYTRO_BACKEND` or `c11`).
pub fn compile_python_file(
    input_py: &Path,
    out_dir: &Path,
    runtime_staticlib: &Path,
    python_include: &Path,
    verify_only: bool,
) -> Result<BuildReport, String> {
    compile_python_file_with_backend(
        input_py,
        out_dir,
        runtime_staticlib,
        python_include,
        verify_only,
        CodegenBackend::default_from_env(),
    )
}

/// Full end-to-end Nytro pipeline with explicit backend (`CodegenBackend::C11` or `CodegenBackend::Rust`):
/// Python `@verified` source -> `PyVIR` -> Tier-0 Flux Verifier + independent `nytro-checker`
/// -> `.pyvir` + `.pyrcert` + `.smt2` -> Verified C11 or Rust/LLVM CPython `abi3` `.abi3.so`
pub fn compile_python_file_with_backend(
    input_py: &Path,
    out_dir: &Path,
    runtime_staticlib: &Path,
    python_include: &Path,
    verify_only: bool,
    backend: CodegenBackend,
) -> Result<BuildReport, String> {
    let strict_fp = env::var("NYTRO_STRICT_FP")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    compile_python_file_with_options(
        input_py,
        out_dir,
        runtime_staticlib,
        python_include,
        verify_only,
        backend,
        strict_fp,
    )
}

/// Full end-to-end Nytro pipeline with explicit backend and optional `--strict-fp`
/// bit-exact cross-architecture replay mode (`-ffp-contract=off`, zero `FLOAT_REASSOC_HIGHAM`).
pub fn compile_python_file_with_options(
    input_py: &Path,
    out_dir: &Path,
    runtime_staticlib: &Path,
    python_include: &Path,
    verify_only: bool,
    backend: CodegenBackend,
    strict_fp: bool,
) -> Result<BuildReport, String> {
    let src = fs::read_to_string(input_py)
        .map_err(|e| format!("failed to read `{}`: {e}", input_py.display()))?;
    let module_name = input_py
        .file_stem()
        .and_then(|s| s.to_str())
        .ok_or_else(|| "invalid input filename".to_string())?
        .replace('-', "_");

    let mut module = frontend::parse_python_module(&module_name, &src).map_err(|e| e.to_string())?;
    let ae_stats = aegraph::optimize_module(&mut module);
    let pyvir_text = module.to_canonical_pyvir();
    let pyvir_sha256 = nytro_checker::sha256::sha256_hex(pyvir_text.as_bytes());
    let cas_dir = out_dir.join(".nytro-cas");
    let cc_bin = detect_c_compiler();
    let portable_mode = env::var("NYTRO_PORTABLE")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let toolchain_base = if is_msvc_compiler(&cc_bin) {
        "msvc"
    } else {
        cc_bin.as_str()
    };
    let toolchain_fp = cas::toolchain_fingerprint(toolchain_base);
    let ext_suffix = python_ext_suffix();
    let bin_cache_key = if !verify_only && matches!(backend, CodegenBackend::C11 | CodegenBackend::Rust)
    {
        Some(cas::binary_cache_key(&cas::BinaryCasKey {
            nytro_version: env!("CARGO_PKG_VERSION"),
            pyvir_sha256: &pyvir_sha256,
            backend: backend.as_str(),
            artifact_kind: "abi3",
            target_os: std::env::consts::OS,
            target_arch: std::env::consts::ARCH,
            toolchain: &toolchain_fp,
            python_abi: &ext_suffix,
            flags: "",
            strict_fp,
            portable: portable_mode,
            hard_realtime: false,
        }))
    } else {
        None
    };

    let pyvir_path = out_dir.join(format!("{module_name}.pyvir"));
    let cert_path = out_dir.join(format!("{module_name}.pyrcert"));
    let smt2_path = out_dir.join(format!("{module_name}.smt2"));
    let so_path = out_dir.join(format!("{module_name}.{ext_suffix}"));
    let so_tmp = out_dir.join(format!(
        "{module_name}.{ext_suffix}.tmp.{}.{}",
        std::process::id(),
        cas::current_tid()
    ));

    // Check zero-TCB content-addressed binary cache (replays proof cert & checks SHA-256)
    if let Some(ref key) = bin_cache_key {
        if let Some(hit) = cas::lookup_verified_binary(&cas_dir, key, &pyvir_text) {
            if strict_fp && hit.cert_text.contains("RULE FLOAT_REASSOC_HIGHAM") {
                return Err(
                    "STRICT_FP_VIOLATION: `--strict-fp` prohibits non-associative `RULE FLOAT_REASSOC_HIGHAM` reductions (use deterministic sequential accumulation for bit-exact ARM64 <-> x86_64 replay)."
                        .to_string(),
                );
            }
            fs::create_dir_all(out_dir)
                .map_err(|e| format!("failed to create `{}`: {e}", out_dir.display()))?;
            cas::write_file_atomic(&pyvir_path, pyvir_text.as_bytes())
                .map_err(|e| e.to_string())?;
            cas::write_file_atomic(&cert_path, hit.cert_text.as_bytes())
                .map_err(|e| e.to_string())?;
            cas::write_file_atomic(&smt2_path, hit.smt2_text.as_bytes())
                .map_err(|e| e.to_string())?;
            let lean_path = out_dir.join(format!("{module_name}.lean"));
            let lean_text =
                codegen_lean4::emit_lean4_theorems(&module, &pyvir_sha256, &hit.cert_text);
            cas::write_file_atomic(&lean_path, lean_text.as_bytes()).map_err(|e| e.to_string())?;
            cas::write_file_atomic(&so_path, &hit.binary_bytes).map_err(|e| e.to_string())?;
            return Ok(BuildReport {
                module_name,
                backend,
                pyvir_sha256,
                obligations_verified: hit.report.obligations_checked,
                cas_hit: true,
                simd_loops_certified: 0,
                pyvir_path,
                cert_path,
                smt2_path,
                so_path,
            });
        }
    }

    // Check zero-TCB content-addressed proof certificate cache (replays through `nytro-checker`)
    let cas_hit_opt = if verify_only {
        cas::lookup_verified(&cas_dir, &pyvir_sha256, &pyvir_text)
    } else {
        None
    };

    let (pyrcert_text, smt2_text, total_obligations, cas_hit, verified_opt) =
        if let Some(hit) = cas_hit_opt {
            (
                hit.cert_text,
                hit.smt2_text,
                hit.report.obligations_checked,
                true,
                None,
            )
        } else {
            let verified = verifier::verify_module_with_aegraph(&module, Some(&ae_stats))
                .map_err(|e| {
                    format!(
                        "{}\n{}",
                        e.format_diagnostic(&input_py.display().to_string(), &src),
                        e.to_json()
                    )
                })?;
            let _ = cas::store_artifacts(
                &cas_dir,
                &verified.pyvir_sha256,
                &verified.pyrcert_text,
                &verified.smt2_text,
            );
            (
                verified.pyrcert_text.clone(),
                verified.smt2_text.clone(),
                verified.total_obligations,
                false,
                Some(verified),
            )
        };

    if strict_fp && pyrcert_text.contains("RULE FLOAT_REASSOC_HIGHAM") {
        return Err(
            "STRICT_FP_VIOLATION: `--strict-fp` prohibits non-associative `RULE FLOAT_REASSOC_HIGHAM` reductions (use deterministic sequential accumulation for bit-exact ARM64 <-> x86_64 replay)."
                .to_string(),
        );
    }

    fs::create_dir_all(out_dir)
        .map_err(|e| format!("failed to create `{}`: {e}", out_dir.display()))?;

    cas::write_file_atomic(&pyvir_path, pyvir_text.as_bytes()).map_err(|e| e.to_string())?;
    cas::write_file_atomic(&cert_path, pyrcert_text.as_bytes()).map_err(|e| e.to_string())?;
    cas::write_file_atomic(&smt2_path, smt2_text.as_bytes()).map_err(|e| e.to_string())?;
    let lean_path = out_dir.join(format!("{module_name}.lean"));
    let lean_text = codegen_lean4::emit_lean4_theorems(&module, &pyvir_sha256, &pyrcert_text);
    cas::write_file_atomic(&lean_path, lean_text.as_bytes()).map_err(|e| e.to_string())?;

    let simd_loops_certified = verified_opt
        .as_ref()
        .map(|v| v.simd_reducible_loops.len())
        .unwrap_or(0);

    if verify_only {
        return Ok(BuildReport {
            module_name,
            backend,
            pyvir_sha256,
            obligations_verified: total_obligations,
            cas_hit,
            simd_loops_certified,
            pyvir_path,
            cert_path,
            smt2_path,
            so_path,
        });
    }

    let verified = verified_opt.expect("full verify ran for build");
    let cert_fname = format!("{module_name}.pyrcert");
    let c_path = out_dir.join(format!("{module_name}_abi3.c"));

    let empty_simd_loops = std::collections::HashSet::new();
    let effective_simd_loops = if strict_fp {
        &empty_simd_loops
    } else {
        &verified.simd_reducible_loops
    };

    match backend {
        CodegenBackend::C11 => {
            // Single-TU zero-rustc build: verified C11 kernels + embedded C11 Borrow Registry + abi3 shim!
            let c_kernels = codegen_c_kernels::emit_c_kernels_module(
                &module,
                &verified.fn_var_types,
                effective_simd_loops,
            );
            let c_src = codegen_c_abi3::emit_c_abi3_shim_with_backend(
                &module,
                &verified.pyvir_sha256,
                &cert_fname,
                Some(&c_kernels),
            );
            cas::write_file_atomic(&c_path, c_src.as_bytes()).map_err(|e| e.to_string())?;

            if is_msvc_compiler(&cc_bin) {
                invoke_msvc_shared_build(
                    &cc_bin,
                    python_include,
                    &c_path,
                    &[],
                    &so_tmp,
                    strict_fp,
                    portable_mode,
                    "C11",
                )?;
            } else {
                let mut cc_cmd = Command::new(&cc_bin);
                cc_cmd.args(["-std=gnu11", "-O3", "-fPIC", "-shared"]);
                if strict_fp {
                    cc_cmd.args(["-ffp-contract=off", "-fno-fast-math", "-DNYTRO_STRICT_FP"]);
                }
                if !portable_mode {
                    if cfg!(target_arch = "aarch64") {
                        cc_cmd.arg("-mcpu=native");
                    } else if cfg!(target_arch = "x86_64") {
                        cc_cmd.arg("-march=native");
                    }
                }
                // Work around upstream LLVM 18.1.x x86_64 SLP vectorizer miscompilation of
                // 4-wide signed 64-bit bounds clamps (`(k < 0) || (k >= n)`) under AVX2/SSE4.2.
                if is_clang18_x86_64(&cc_bin) {
                    cc_cmd.arg("-fno-slp-vectorize");
                }
                if cfg!(target_os = "macos") {
                    let export_sym = format!("-Wl,-exported_symbol,_PyInit_{module_name}");
                    cc_cmd.args([
                        "-undefined",
                        "dynamic_lookup",
                        "-Wl,-dead_strip",
                        &export_sym,
                    ]);
                } else {
                    cc_cmd.args(["-Wl,--gc-sections"]);
                }
                cc_cmd.arg("-I").arg(python_include).arg(&c_path).arg("-lm");
                if !cfg!(target_os = "macos") {
                    cc_cmd.args(["-lpthread", "-ldl"]);
                }
                let cc_out = cc_cmd
                    .arg("-o")
                    .arg(&so_tmp)
                    .output()
                    .map_err(|e| toolchain_error(format!("failed to invoke {cc_bin}: {e}")))?;
                if !cc_out.status.success() {
                    let _ = fs::remove_file(&so_tmp);
                    return Err(toolchain_error(format!(
                        "{cc_bin} C11 build failed:\n{}",
                        String::from_utf8_lossy(&cc_out.stderr)
                    )));
                }
            }
            replace_file_atomic(&so_tmp, &so_path)?;
        }
        CodegenBackend::Rust => {
            // Bounds-elided Rust staticlib + CPython abi3 C shim + nytro-runtime Borrow Registry
            let rust_src = codegen_rust::emit_rust_module(
                &module,
                &verified.fn_var_types,
                effective_simd_loops,
            );
            let c_src = codegen_c_abi3::emit_c_abi3_shim_with_backend(
                &module,
                &verified.pyvir_sha256,
                &cert_fname,
                None,
            );

            let rs_path = out_dir.join(format!("{module_name}_kernels.rs"));
            let lib_path = out_dir.join(format!("lib{module_name}_kernels.a"));
            cas::write_file_atomic(&rs_path, rust_src.as_bytes()).map_err(|e| e.to_string())?;
            cas::write_file_atomic(&c_path, c_src.as_bytes()).map_err(|e| e.to_string())?;

            let mut rustc_cmd = Command::new("rustc");
            rustc_cmd.args([
                "--edition",
                "2024",
                "--crate-type=staticlib",
                "-C",
                "opt-level=3",
                "-C",
                "relocation-model=pic",
                "-C",
                "panic=abort",
            ]);
            if !portable_mode {
                rustc_cmd.args(["-C", "target-cpu=native"]);
                // Work around upstream LLVM 20.1 VPScalarPHIRecipe SIGSEGV on x86_64 AVX-512 CPUs.
                if cfg!(target_arch = "x86_64") {
                    rustc_cmd.args(["-C", "target-feature=-avx512f"]);
                }
            }
            let rustc_out = rustc_cmd
                .arg("-o")
                .arg(&lib_path)
                .arg(&rs_path)
                .output()
                .map_err(|e| toolchain_error(format!("failed to invoke rustc: {e}")))?;
            if !rustc_out.status.success() {
                return Err(toolchain_error(format!(
                    "rustc codegen failed:\n{}",
                    String::from_utf8_lossy(&rustc_out.stderr)
                )));
            }

            if is_msvc_compiler(&cc_bin) {
                invoke_msvc_shared_build(
                    &cc_bin,
                    python_include,
                    &c_path,
                    &[lib_path.as_path(), runtime_staticlib],
                    &so_tmp,
                    strict_fp,
                    portable_mode,
                    "Rust link",
                )?;
            } else {
                let mut cc_cmd = Command::new(&cc_bin);
                cc_cmd.args(["-O3", "-fPIC", "-shared"]);
                if cfg!(target_os = "macos") {
                    let export_sym = format!("-Wl,-exported_symbol,_PyInit_{module_name}");
                    cc_cmd.args([
                        "-undefined",
                        "dynamic_lookup",
                        "-Wl,-dead_strip",
                        &export_sym,
                    ]);
                } else {
                    cc_cmd.args(["-Wl,--gc-sections", "-Wl,--allow-multiple-definition"]);
                }
                cc_cmd
                    .arg("-I")
                    .arg(python_include)
                    .arg(&c_path)
                    .arg(&lib_path)
                    .arg(runtime_staticlib)
                    .arg("-lm");
                if !cfg!(target_os = "macos") {
                    cc_cmd.args(["-lpthread", "-ldl"]);
                }
                let cc_out = cc_cmd
                    .arg("-o")
                    .arg(&so_tmp)
                    .output()
                    .map_err(|e| toolchain_error(format!("failed to invoke {cc_bin}: {e}")))?;
                if !cc_out.status.success() {
                    let _ = fs::remove_file(&so_tmp);
                    return Err(toolchain_error(format!(
                        "{cc_bin} link failed:\n{}",
                        String::from_utf8_lossy(&cc_out.stderr)
                    )));
                }
            }
            replace_file_atomic(&so_tmp, &so_path)?;
        }
        CodegenBackend::Metal => {
            // Live Apple Silicon Metal GPU runtime + verified C11 CPU fallback + embedded Borrow Registry!
            let c_kernels = codegen_c_kernels::emit_c_kernels_module_with_prefix(
                &module,
                &verified.fn_var_types,
                &verified.simd_reducible_loops,
                "nytro_cpu_fn_",
            );
            let metal_bundle = codegen_metal::emit_metal_bundle(
                &module,
                &verified.fn_var_types,
                &verified.pyvir_sha256,
            );
            let msl_path = out_dir.join(format!("{module_name}.metal"));
            cas::write_file_atomic(&msl_path, metal_bundle.metal_msl.as_bytes())
                .map_err(|e| e.to_string())?;

            let shim_src = codegen_c_abi3::emit_c_abi3_shim_full(
                &module,
                &verified.pyvir_sha256,
                &cert_fname,
                Some(&c_kernels),
                Some(&metal_bundle.objc_runtime_and_dispatch),
            );
            let src_path = if cfg!(target_os = "macos") {
                out_dir.join(format!("{module_name}_abi3.m"))
            } else {
                c_path.clone()
            };
            cas::write_file_atomic(&src_path, shim_src.as_bytes()).map_err(|e| e.to_string())?;

            if is_msvc_compiler(&cc_bin) {
                invoke_msvc_shared_build(
                    &cc_bin,
                    python_include,
                    &src_path,
                    &[],
                    &so_tmp,
                    strict_fp,
                    portable_mode,
                    "Metal",
                )?;
            } else {
                let mut cc_cmd = Command::new(&cc_bin);
                if cfg!(target_os = "macos") {
                    cc_cmd.args(["-x", "objective-c", "-fobjc-arc"]);
                }
                cc_cmd.args(["-std=gnu11", "-O3", "-fPIC", "-shared"]);
                if strict_fp {
                    cc_cmd.args(["-ffp-contract=off", "-fno-fast-math", "-DNYTRO_STRICT_FP"]);
                }
                if !portable_mode {
                    if cfg!(target_arch = "aarch64") {
                        cc_cmd.arg("-mcpu=native");
                    } else if cfg!(target_arch = "x86_64") {
                        cc_cmd.arg("-march=native");
                    }
                }
                // Work around upstream LLVM 18.1.x x86_64 SLP vectorizer miscompilation of
                // 4-wide signed 64-bit bounds clamps (`(k < 0) || (k >= n)`) under AVX2/SSE4.2.
                if is_clang18_x86_64(&cc_bin) {
                    cc_cmd.arg("-fno-slp-vectorize");
                }
                if cfg!(target_os = "macos") {
                    let export_sym = format!("-Wl,-exported_symbol,_PyInit_{module_name}");
                    cc_cmd.args([
                        "-undefined",
                        "dynamic_lookup",
                        "-Wl,-dead_strip",
                        &export_sym,
                        "-framework",
                        "Metal",
                        "-framework",
                        "Foundation",
                    ]);
                } else {
                    cc_cmd.args(["-Wl,--gc-sections"]);
                }
                cc_cmd.arg("-I").arg(python_include).arg(&src_path).arg("-lm");
                if !cfg!(target_os = "macos") {
                    cc_cmd.args(["-lpthread", "-ldl"]);
                }
                let cc_out = cc_cmd
                    .arg("-o")
                    .arg(&so_tmp)
                    .output()
                    .map_err(|e| toolchain_error(format!("failed to invoke {cc_bin}: {e}")))?;
                if !cc_out.status.success() {
                    let _ = fs::remove_file(&so_tmp);
                    return Err(toolchain_error(format!(
                        "{cc_bin} Metal build failed:\n{}",
                        String::from_utf8_lossy(&cc_out.stderr)
                    )));
                }
            }
            replace_file_atomic(&so_tmp, &so_path)?;
        }
        CodegenBackend::Cuda => {
            // Dynamic `libcuda` PTX GPU runtime + verified C11 CPU fallback + embedded Borrow Registry!
            let c_kernels = codegen_c_kernels::emit_c_kernels_module_with_prefix(
                &module,
                &verified.fn_var_types,
                &verified.simd_reducible_loops,
                "nytro_cpu_fn_",
            );
            let cuda_bundle = codegen_cuda::emit_cuda_bundle_tuned(
                &module,
                &verified.fn_var_types,
                &verified.pyvir_sha256,
                &ptx_entry::CudaTuning::from_env()?,
            )?;
            let ptx_path = out_dir.join(format!("{module_name}.ptx"));
            cas::write_file_atomic(&ptx_path, cuda_bundle.ptx_src.as_bytes())
                .map_err(|e| e.to_string())?;
            if let Some(ref sm90a_ptx) = cuda_bundle.hopper_ptx_src {
                let sm90a_path = out_dir.join(format!("{module_name}.sm90a.ptx"));
                cas::write_file_atomic(&sm90a_path, sm90a_ptx.as_bytes())
                    .map_err(|e| e.to_string())?;
            }
            if let Some(ref sm89_ptx) = cuda_bundle.ada_ptx_src {
                let sm89_path = out_dir.join(format!("{module_name}.sm89.ptx"));
                cas::write_file_atomic(&sm89_path, sm89_ptx.as_bytes())
                    .map_err(|e| e.to_string())?;
            }

            let shim_src = codegen_c_abi3::emit_c_abi3_shim_with_cuda(
                &module,
                &verified.pyvir_sha256,
                &cert_fname,
                &c_kernels,
                &cuda_bundle.c_runtime_and_dispatch,
            );
            cas::write_file_atomic(&c_path, shim_src.as_bytes()).map_err(|e| e.to_string())?;

            if is_msvc_compiler(&cc_bin) {
                invoke_msvc_shared_build(
                    &cc_bin,
                    python_include,
                    &c_path,
                    &[],
                    &so_tmp,
                    strict_fp,
                    portable_mode,
                    "CUDA",
                )?;
            } else {
                let mut cc_cmd = Command::new(&cc_bin);
                cc_cmd.args(["-std=gnu11", "-O3", "-fPIC", "-shared"]);
                if strict_fp {
                    cc_cmd.args(["-ffp-contract=off", "-fno-fast-math", "-DNYTRO_STRICT_FP"]);
                }
                if !portable_mode {
                    if cfg!(target_arch = "aarch64") {
                        cc_cmd.arg("-mcpu=native");
                    } else if cfg!(target_arch = "x86_64") {
                        cc_cmd.arg("-march=native");
                    }
                }
                // Work around upstream LLVM 18.1.x x86_64 SLP vectorizer miscompilation of
                // 4-wide signed 64-bit bounds clamps (`(k < 0) || (k >= n)`) under AVX2/SSE4.2.
                if is_clang18_x86_64(&cc_bin) {
                    cc_cmd.arg("-fno-slp-vectorize");
                }
                if cfg!(target_os = "macos") {
                    let export_sym = format!("-Wl,-exported_symbol,_PyInit_{module_name}");
                    cc_cmd.args([
                        "-undefined",
                        "dynamic_lookup",
                        "-Wl,-dead_strip",
                        &export_sym,
                    ]);
                } else {
                    cc_cmd.args(["-Wl,--gc-sections"]);
                }
                cc_cmd.arg("-I").arg(python_include).arg(&c_path).arg("-lm");
                if !cfg!(target_os = "macos") {
                    cc_cmd.args(["-lpthread", "-ldl"]);
                }
                let cc_out = cc_cmd
                    .arg("-o")
                    .arg(&so_tmp)
                    .output()
                    .map_err(|e| toolchain_error(format!("failed to invoke {cc_bin}: {e}")))?;
                if !cc_out.status.success() {
                    let _ = fs::remove_file(&so_tmp);
                    return Err(toolchain_error(format!(
                        "{cc_bin} CUDA build failed:\n{}",
                        String::from_utf8_lossy(&cc_out.stderr)
                    )));
                }
            }
            replace_file_atomic(&so_tmp, &so_path)?;
        }
        CodegenBackend::Rocm => {
            // Dynamic `libamdhip64.so` + `libhiprtc.so` AMD ROCm/HIP runtime + verified C11 CPU fallback!
            let c_kernels = codegen_c_kernels::emit_c_kernels_module_with_prefix(
                &module,
                &verified.fn_var_types,
                &verified.simd_reducible_loops,
                "nytro_cpu_fn_",
            );
            let rocm_bundle = codegen_rocm::emit_rocm_bundle(
                &module,
                &verified.fn_var_types,
                &verified.pyvir_sha256,
            );
            let hip_path = out_dir.join(format!("{module_name}.hip"));
            cas::write_file_atomic(&hip_path, rocm_bundle.hip_src.as_bytes())
                .map_err(|e| e.to_string())?;

            let shim_src = codegen_c_abi3::emit_c_abi3_shim_with_rocm(
                &module,
                &verified.pyvir_sha256,
                &cert_fname,
                &c_kernels,
                &rocm_bundle.c_runtime_and_dispatch,
            );
            cas::write_file_atomic(&c_path, shim_src.as_bytes()).map_err(|e| e.to_string())?;

            if is_msvc_compiler(&cc_bin) {
                invoke_msvc_shared_build(
                    &cc_bin,
                    python_include,
                    &c_path,
                    &[],
                    &so_tmp,
                    strict_fp,
                    portable_mode,
                    "ROCm",
                )?;
            } else {
                let mut cc_cmd = Command::new(&cc_bin);
                cc_cmd.args(["-std=gnu11", "-O3", "-fPIC", "-shared"]);
                if strict_fp {
                    cc_cmd.args(["-ffp-contract=off", "-fno-fast-math", "-DNYTRO_STRICT_FP"]);
                }
                if !portable_mode {
                    if cfg!(target_arch = "aarch64") {
                        cc_cmd.arg("-mcpu=native");
                    } else if cfg!(target_arch = "x86_64") {
                        cc_cmd.arg("-march=native");
                    }
                }
                if is_clang18_x86_64(&cc_bin) {
                    cc_cmd.arg("-fno-slp-vectorize");
                }
                if cfg!(target_os = "macos") {
                    let export_sym = format!("-Wl,-exported_symbol,_PyInit_{module_name}");
                    cc_cmd.args([
                        "-undefined",
                        "dynamic_lookup",
                        "-Wl,-dead_strip",
                        &export_sym,
                    ]);
                } else {
                    cc_cmd.args(["-Wl,--gc-sections"]);
                }
                cc_cmd.arg("-I").arg(python_include).arg(&c_path).arg("-lm");
                if !cfg!(target_os = "macos") {
                    cc_cmd.args(["-lpthread", "-ldl"]);
                }
                let cc_out = cc_cmd
                    .arg("-o")
                    .arg(&so_tmp)
                    .output()
                    .map_err(|e| toolchain_error(format!("failed to invoke {cc_bin}: {e}")))?;
                if !cc_out.status.success() {
                    let _ = fs::remove_file(&so_tmp);
                    return Err(toolchain_error(format!(
                        "{cc_bin} ROCm build failed:\n{}",
                        String::from_utf8_lossy(&cc_out.stderr)
                    )));
                }
            }
            replace_file_atomic(&so_tmp, &so_path)?;
        }
    }

    if let Some(ref key) = bin_cache_key {
        if let Ok(so_bytes) = fs::read(&so_path) {
            let _ = cas::store_verified_binary(
                &cas_dir,
                key,
                &so_bytes,
                &pyrcert_text,
                &smt2_text,
            );
        }
    }

    Ok(BuildReport {
        module_name,
        backend,
        pyvir_sha256,
        obligations_verified: total_obligations,
        cas_hit,
        simd_loops_certified,
        pyvir_path,
        cert_path,
        smt2_path,
        so_path,
    })
}

#[derive(Clone, Debug)]
pub struct NativeBuildReport {
    pub module_name: String,
    pub backend: CodegenBackend,
    pub toolchain: String,
    pub pyvir_sha256: String,
    pub obligations_verified: usize,
    pub simd_loops_certified: usize,
    pub strict_fp: bool,
    pub hard_realtime: bool,
    pub pyvir_path: PathBuf,
    pub cert_path: PathBuf,
    pub smt2_path: PathBuf,
    pub header_path: PathBuf,
    pub inline_header_path: Option<PathBuf>,
    pub c_source_path: PathBuf,
    pub static_lib_path: PathBuf,
    pub shared_lib_path: PathBuf,
    pub import_lib_path: Option<PathBuf>,
    pub cmake_path: PathBuf,
    pub pkgconfig_path: PathBuf,
    pub manifest_path: PathBuf,
    pub rust_crate_dir: Option<PathBuf>,
    pub gpu_artifact_path: Option<PathBuf>,
    pub gpu_kernels: Vec<String>,
    pub static_lib_sha256: String,
    pub shared_lib_sha256: String,
}

/// Zero-Python Native Library Pipeline (`P0`):
/// Python `@verified` source -> frozen `PyVIR` -> 22-rule Verifier + `nytro-checker`
/// -> standalone C11/C++20 header (`<mod>.h`), static library (`lib<mod>.a` / `<mod>_static.lib`),
/// shared library (`lib<mod>.dylib`/`.so` / `<mod>.dll`), `CMakeLists.txt`, `<mod>.pc`,
/// cryptographic manifest, and optional safe zero-dependency Rust crate (`<mod>_rs/`).
///
/// Requires ZERO `Python.h` and ZERO `libpython` linkage.
pub fn compile_native_library(
    input_py: &Path,
    out_dir: &Path,
    strict_fp: bool,
    emit_rust_crate: bool,
) -> Result<NativeBuildReport, String> {
    compile_native_library_with_backend(
        input_py,
        out_dir,
        strict_fp,
        emit_rust_crate,
        CodegenBackend::C11,
    )
}

pub fn compile_native_library_with_backend(
    input_py: &Path,
    out_dir: &Path,
    strict_fp: bool,
    emit_rust_crate: bool,
    backend: CodegenBackend,
) -> Result<NativeBuildReport, String> {
    compile_native_library_with_options(
        input_py,
        out_dir,
        strict_fp,
        emit_rust_crate,
        backend,
        false,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn compile_native_library_with_options(
    input_py: &Path,
    out_dir: &Path,
    strict_fp: bool,
    emit_rust_crate: bool,
    backend: CodegenBackend,
    hard_realtime: bool,
    emit_header_only: bool,
) -> Result<NativeBuildReport, String> {
    let gpu_backend = match backend {
        CodegenBackend::Cuda => codegen_c_native::NativeGpuBackend::Cuda,
        CodegenBackend::Metal => codegen_c_native::NativeGpuBackend::Metal,
        CodegenBackend::C11 | CodegenBackend::Rust | CodegenBackend::Rocm => {
            codegen_c_native::NativeGpuBackend::Cpu
        }
    };
    let effective_backend = match gpu_backend {
        codegen_c_native::NativeGpuBackend::Cuda => CodegenBackend::Cuda,
        codegen_c_native::NativeGpuBackend::Metal => CodegenBackend::Metal,
        codegen_c_native::NativeGpuBackend::Cpu => CodegenBackend::C11,
    };

    let src = fs::read_to_string(input_py)
        .map_err(|e| format!("failed to read `{}`: {e}", input_py.display()))?;
    let module_name = input_py
        .file_stem()
        .and_then(|s| s.to_str())
        .ok_or_else(|| "invalid input filename".to_string())?
        .replace('-', "_");

    let mut module = frontend::parse_python_module(&module_name, &src).map_err(|e| e.to_string())?;
    let ae_stats = aegraph::optimize_module(&mut module);
    let verified = verifier::verify_module_with_aegraph(&module, Some(&ae_stats)).map_err(|e| {
        format!(
            "{}\n{}",
            e.format_diagnostic(&input_py.display().to_string(), &src),
            e.to_json()
        )
    })?;

    // Independent TCB audit before emitting a single byte of C, PTX, MSL, or Rust (`No Proof, No Binary`)
    let _checked = nytro_checker::verify_certificate(&verified.pyrcert_text, Some(&verified.pyvir_text))
        .map_err(|e| format!("TCB REFUSED NATIVE EXPORT: nytro-checker rejected proof: {e}"))?;

    if strict_fp && verified.pyrcert_text.contains("RULE FLOAT_REASSOC_HIGHAM") {
        return Err(
            "STRICT_FP_VIOLATION: `--strict-fp` prohibits non-associative `RULE FLOAT_REASSOC_HIGHAM` reductions (use deterministic sequential accumulation for bit-exact ARM64 <-> x86_64 replay)."
                .to_string(),
        );
    }

    fs::create_dir_all(out_dir)
        .map_err(|e| format!("failed to create `{}`: {e}", out_dir.display()))?;

    let pyvir_path = out_dir.join(format!("{module_name}.pyvir"));
    let cert_path = out_dir.join(format!("{module_name}.pyrcert"));
    let smt2_path = out_dir.join(format!("{module_name}.smt2"));
    let lean_path = out_dir.join(format!("{module_name}.lean"));
    cas::write_file_atomic(&pyvir_path, verified.pyvir_text.as_bytes())
        .map_err(|e| e.to_string())?;
    cas::write_file_atomic(&cert_path, verified.pyrcert_text.as_bytes())
        .map_err(|e| e.to_string())?;
    cas::write_file_atomic(&smt2_path, verified.smt2_text.as_bytes())
        .map_err(|e| e.to_string())?;
    let lean_text =
        codegen_lean4::emit_lean4_theorems(&module, &verified.pyvir_sha256, &verified.pyrcert_text);
    cas::write_file_atomic(&lean_path, lean_text.as_bytes()).map_err(|e| e.to_string())?;

    let empty_simd_loops = std::collections::HashSet::new();
    let effective_simd_loops = if strict_fp {
        &empty_simd_loops
    } else {
        &verified.simd_reducible_loops
    };

    let (c_kernels, gpu_runtime, gpu_artifact_path, gpu_kernels) = match gpu_backend {
        codegen_c_native::NativeGpuBackend::Cpu => (
            codegen_c_kernels::emit_c_kernels_module(
                &module,
                &verified.fn_var_types,
                effective_simd_loops,
            ),
            None,
            None,
            Vec::new(),
        ),
        codegen_c_native::NativeGpuBackend::Cuda => {
            let ck = codegen_c_kernels::emit_c_kernels_module_with_prefix(
                &module,
                &verified.fn_var_types,
                effective_simd_loops,
                "nytro_cpu_fn_",
            );
            let bundle = codegen_cuda::emit_cuda_bundle_tuned(
                &module,
                &verified.fn_var_types,
                &verified.pyvir_sha256,
                &ptx_entry::CudaTuning::from_env()?,
            )?;
            let ptx_path = out_dir.join(format!("{module_name}.ptx"));
            fs::write(&ptx_path, &bundle.ptx_src).map_err(|e| e.to_string())?;
            (
                ck,
                Some(bundle.c_runtime_and_dispatch),
                Some(ptx_path),
                bundle.gpu_kernel_names,
            )
        }
        codegen_c_native::NativeGpuBackend::Metal => {
            let ck = codegen_c_kernels::emit_c_kernels_module_with_prefix(
                &module,
                &verified.fn_var_types,
                effective_simd_loops,
                "nytro_cpu_fn_",
            );
            let bundle = codegen_metal::emit_metal_bundle(
                &module,
                &verified.fn_var_types,
                &verified.pyvir_sha256,
            );
            let msl_path = out_dir.join(format!("{module_name}.metal"));
            fs::write(&msl_path, &bundle.metal_msl).map_err(|e| e.to_string())?;
            (
                ck,
                Some(bundle.objc_runtime_and_dispatch),
                Some(msl_path),
                bundle.gpu_kernel_names,
            )
        }
    };

    let header_src = codegen_c_native::emit_native_c_header_with_gpu(
        &module,
        &verified.pyvir_sha256,
        strict_fp,
        gpu_backend,
    );
    let cert_sha256 = nytro_checker::sha256::sha256_hex(verified.pyrcert_text.as_bytes());
    let c_src = codegen_c_native::emit_native_c_source_with_options(
        &module,
        &verified.pyvir_sha256,
        &cert_sha256,
        strict_fp,
        &c_kernels,
        gpu_backend,
        gpu_runtime.as_deref(),
        hard_realtime,
    );
    let inline_header_path = if emit_header_only {
        let inl_src = codegen_c_native::emit_native_inline_header(
            &module,
            &verified.pyvir_sha256,
            &cert_sha256,
            strict_fp,
            &c_kernels,
        );
        let inl_path = out_dir.join(format!("{module_name}_inline.hpp"));
        fs::write(&inl_path, &inl_src).map_err(|e| e.to_string())?;
        Some(inl_path)
    } else {
        None
    };
    let cmake_src = codegen_c_native::emit_cmake_lists_with_gpu(&module, gpu_backend);
    let pc_src = codegen_c_native::emit_pkg_config_with_gpu(
        &module,
        &verified.pyvir_sha256,
        gpu_backend,
    );

    let header_path = out_dir.join(format!("{module_name}.h"));
    let src_ext = if cfg!(target_os = "macos")
        && gpu_backend == codegen_c_native::NativeGpuBackend::Metal
    {
        "m"
    } else {
        "c"
    };
    let c_source_path = out_dir.join(format!("{module_name}_native.{src_ext}"));
    let cmake_path = out_dir.join("CMakeLists.txt");
    let pkgconfig_path = out_dir.join(format!("nytro-{module_name}.pc"));
    let manifest_path = out_dir.join(format!("{module_name}.native-manifest.json"));

    cas::write_file_atomic(&header_path, header_src.as_bytes()).map_err(|e| e.to_string())?;
    cas::write_file_atomic(&c_source_path, c_src.as_bytes()).map_err(|e| e.to_string())?;
    cas::write_file_atomic(&cmake_path, cmake_src.as_bytes()).map_err(|e| e.to_string())?;
    cas::write_file_atomic(&pkgconfig_path, pc_src.as_bytes()).map_err(|e| e.to_string())?;

    let portable_mode = env::var("NYTRO_PORTABLE")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);

    let cas_dir = out_dir.join(".nytro-cas");
    let native_toolchain_key = if cfg!(target_os = "windows") {
        "msvc".to_string()
    } else if let Ok(custom_cc) = env::var("CC") {
        if !custom_cc.trim().is_empty() {
            custom_cc
        } else if Path::new("/usr/bin/clang").is_file() {
            "clang".to_string()
        } else {
            "cc".to_string()
        }
    } else if Path::new("/usr/bin/clang").is_file() {
        "clang".to_string()
    } else {
        "cc".to_string()
    };
    let native_toolchain_fp = cas::toolchain_fingerprint(&native_toolchain_key);
    let bin_cache_key = if gpu_backend == codegen_c_native::NativeGpuBackend::Cpu {
        Some(cas::binary_cache_key(&cas::BinaryCasKey {
            nytro_version: env!("CARGO_PKG_VERSION"),
            pyvir_sha256: &verified.pyvir_sha256,
            backend: effective_backend.as_str(),
            artifact_kind: "native_shared",
            target_os: std::env::consts::OS,
            target_arch: std::env::consts::ARCH,
            toolchain: &native_toolchain_fp,
            python_abi: "none",
            flags: "",
            strict_fp,
            portable: portable_mode,
            hard_realtime,
        }))
    } else {
        None
    };

    let (static_lib_path, shared_lib_path, import_lib_path, toolchain): (
        PathBuf,
        PathBuf,
        Option<PathBuf>,
        String,
    ) = if cfg!(target_os = "windows") {
        // Native Windows MSVC (`cl.exe` + `lib.exe` + `link.exe`) producing `<mod>_static.lib`, `<mod>.dll`, and `<mod>.lib`
        let static_lib = out_dir.join(format!("{module_name}_static.lib"));
        let shared_dll = out_dir.join(format!("{module_name}.dll"));
        let import_lib = out_dir.join(format!("{module_name}.lib"));

        let cached_win = bin_cache_key.as_deref().and_then(|key| {
            let shared_hit =
                cas::lookup_verified_binary(&cas_dir, key, &verified.pyvir_text)?;
            let static_hit = cas::lookup_verified_binary(
                &cas_dir,
                &format!("{key}_static"),
                &verified.pyvir_text,
            )?;
            let implib_hit = cas::lookup_verified_binary(
                &cas_dir,
                &format!("{key}_implib"),
                &verified.pyvir_text,
            )?;
            Some((shared_hit, static_hit, implib_hit))
        });

        if let Some((shared_hit, static_hit, implib_hit)) = cached_win {
            let tmp_pid = std::process::id();
            let shared_tmp = out_dir.join(format!("{module_name}.dll.tmp.{tmp_pid}"));
            let static_tmp = out_dir.join(format!("{module_name}_static.lib.tmp.{tmp_pid}"));
            let implib_tmp = out_dir.join(format!("{module_name}.lib.tmp.{tmp_pid}"));
            fs::write(&shared_tmp, &shared_hit.binary_bytes).map_err(|e| e.to_string())?;
            fs::write(&static_tmp, &static_hit.binary_bytes).map_err(|e| e.to_string())?;
            fs::write(&implib_tmp, &implib_hit.binary_bytes).map_err(|e| e.to_string())?;
            replace_file_atomic(&shared_tmp, &shared_dll)?;
            replace_file_atomic(&static_tmp, &static_lib)?;
            replace_file_atomic(&implib_tmp, &import_lib)?;
            (static_lib, shared_dll, Some(import_lib), "msvc".to_string())
        } else {
            let static_obj = out_dir.join(format!("{module_name}_static.obj"));
            let dll_obj = out_dir.join(format!("{module_name}_dll.obj"));
            let cl_bin = env::var("CC").unwrap_or_else(|_| "cl.exe".to_string());

            let mut st_cmd = Command::new(&cl_bin);
            st_cmd.args(["/nologo", "/std:c11", "/O2", "/MD", "/c"]);
            if strict_fp {
                st_cmd.args(["/fp:precise", "/fp:contract-", "/DNYTRO_STRICT_FP"]);
            } else if !portable_mode && msvc_supports_avx2() {
                st_cmd.arg("/arch:AVX2");
            }
            let st_out = st_cmd
                .arg(format!("/I{}", out_dir.display()))
                .arg(format!("/Fo{}", static_obj.display()))
                .arg(&c_source_path)
                .output()
                .map_err(|e| toolchain_error(format!("failed to invoke {cl_bin}: {e}")))?;
            if !st_out.status.success() {
                return Err(toolchain_error(format!(
                    "{cl_bin} MSVC static object build failed:\n{}\n{}",
                    String::from_utf8_lossy(&st_out.stdout),
                    String::from_utf8_lossy(&st_out.stderr)
                )));
            }

            let _ = fs::remove_file(&static_lib);
            let lib_out = Command::new("lib.exe")
                .arg("/NOLOGO")
                .arg(format!("/OUT:{}", static_lib.display()))
                .arg(&static_obj)
                .output()
                .map_err(|e| toolchain_error(format!("failed to invoke lib.exe: {e}")))?;
            if !lib_out.status.success() {
                return Err(toolchain_error(format!(
                    "lib.exe static archive failed:\n{}\n{}",
                    String::from_utf8_lossy(&lib_out.stdout),
                    String::from_utf8_lossy(&lib_out.stderr)
                )));
            }

            let mut dll_cmd = Command::new(&cl_bin);
            dll_cmd.args(["/nologo", "/std:c11", "/O2", "/MD", "/DNYTRO_BUILD_DLL", "/c"]);
            if strict_fp {
                dll_cmd.args(["/fp:precise", "/fp:contract-", "/DNYTRO_STRICT_FP"]);
            } else if !portable_mode && msvc_supports_avx2() {
                dll_cmd.arg("/arch:AVX2");
            }
            let dll_out = dll_cmd
                .arg(format!("/I{}", out_dir.display()))
                .arg(format!("/Fo{}", dll_obj.display()))
                .arg(&c_source_path)
                .output()
                .map_err(|e| toolchain_error(format!("failed to invoke {cl_bin} for DLL object: {e}")))?;
            if !dll_out.status.success() {
                return Err(toolchain_error(format!(
                    "{cl_bin} MSVC DLL object build failed:\n{}\n{}",
                    String::from_utf8_lossy(&dll_out.stdout),
                    String::from_utf8_lossy(&dll_out.stderr)
                )));
            }

            let link_out = Command::new("link.exe")
                .args(["/NOLOGO", "/DLL"])
                .arg(format!("/IMPLIB:{}", import_lib.display()))
                .arg(format!("/OUT:{}", shared_dll.display()))
                .arg(&dll_obj)
                .output()
                .map_err(|e| toolchain_error(format!("failed to invoke link.exe: {e}")))?;
            if !link_out.status.success() {
                return Err(toolchain_error(format!(
                    "link.exe DLL build failed:\n{}\n{}",
                    String::from_utf8_lossy(&link_out.stdout),
                    String::from_utf8_lossy(&link_out.stderr)
                )));
            }
            let _ = fs::remove_file(&static_obj);
            let _ = fs::remove_file(&dll_obj);

            if let Some(ref key) = bin_cache_key {
                if let (Ok(shared_bytes), Ok(static_bytes), Ok(implib_bytes)) = (
                    fs::read(&shared_dll),
                    fs::read(&static_lib),
                    fs::read(&import_lib),
                ) {
                    let _ = cas::store_verified_binary(
                        &cas_dir,
                        key,
                        &shared_bytes,
                        &verified.pyrcert_text,
                        &verified.smt2_text,
                    );
                    let _ = cas::store_verified_binary(
                        &cas_dir,
                        &format!("{key}_static"),
                        &static_bytes,
                        &verified.pyrcert_text,
                        &verified.smt2_text,
                    );
                    let _ = cas::store_verified_binary(
                        &cas_dir,
                        &format!("{key}_implib"),
                        &implib_bytes,
                        &verified.pyrcert_text,
                        &verified.smt2_text,
                    );
                }
            }
            (static_lib, shared_dll, Some(import_lib), "msvc".to_string())
        }
    } else {
        let obj_path = out_dir.join(format!("{module_name}_native.o"));
        let static_lib = out_dir.join(format!("lib{module_name}.a"));
        let shared_ext = if cfg!(target_os = "macos") {
            "dylib"
        } else {
            "so"
        };
        let shared_lib = out_dir.join(format!("lib{module_name}.{shared_ext}"));
        let cc_bin = native_toolchain_key.clone();

        let cached_unix = bin_cache_key.as_deref().and_then(|key| {
            let shared_hit =
                cas::lookup_verified_binary(&cas_dir, key, &verified.pyvir_text)?;
            let static_hit = cas::lookup_verified_binary(
                &cas_dir,
                &format!("{key}_static"),
                &verified.pyvir_text,
            )?;
            Some((shared_hit, static_hit))
        });

        if let Some((shared_hit, static_hit)) = cached_unix {
            let tmp_pid = std::process::id();
            let shared_tmp = out_dir.join(format!("lib{module_name}.{shared_ext}.tmp.{tmp_pid}"));
            let static_tmp = out_dir.join(format!("lib{module_name}.a.tmp.{tmp_pid}"));
            fs::write(&shared_tmp, &shared_hit.binary_bytes).map_err(|e| e.to_string())?;
            fs::write(&static_tmp, &static_hit.binary_bytes).map_err(|e| e.to_string())?;
            replace_file_atomic(&shared_tmp, &shared_lib)?;
            replace_file_atomic(&static_tmp, &static_lib)?;
            (static_lib, shared_lib, None, cc_bin)
        } else {
            // 1. Compile zero-Python object file `<mod>_native.o`
            let mut obj_cmd = Command::new(&cc_bin);
            if cfg!(target_os = "macos")
                && gpu_backend == codegen_c_native::NativeGpuBackend::Metal
            {
                obj_cmd.args(["-x", "objective-c", "-fobjc-arc"]);
            }
            obj_cmd.args(["-std=gnu11", "-O3", "-fPIC", "-c"]);
            if strict_fp {
                obj_cmd.args(["-ffp-contract=off", "-fno-fast-math", "-DNYTRO_STRICT_FP"]);
            }
            if !portable_mode {
                if cfg!(target_arch = "aarch64") {
                    obj_cmd.arg("-mcpu=native");
                } else if cfg!(target_arch = "x86_64") {
                    obj_cmd.arg("-march=native");
                }
            }
            if is_clang18_x86_64(&cc_bin) {
                obj_cmd.arg("-fno-slp-vectorize");
            }
            let obj_out = obj_cmd
                .arg("-I")
                .arg(out_dir)
                .arg(&c_source_path)
                .arg("-o")
                .arg(&obj_path)
                .output()
                .map_err(|e| toolchain_error(format!("failed to invoke {cc_bin}: {e}")))?;
            if !obj_out.status.success() {
                return Err(toolchain_error(format!(
                    "{cc_bin} native C11 object build failed:\n{}",
                    String::from_utf8_lossy(&obj_out.stderr)
                )));
            }

            // 2. Archive static library `lib<mod>.a`
            let _ = fs::remove_file(&static_lib);
            let ar_bin = env::var("AR").unwrap_or_else(|_| "ar".to_string());
            let ar_out = Command::new(&ar_bin)
                .arg("rcs")
                .arg(&static_lib)
                .arg(&obj_path)
                .output()
                .map_err(|e| toolchain_error(format!("failed to invoke {ar_bin}: {e}")))?;
            if !ar_out.status.success() {
                return Err(toolchain_error(format!(
                    "{ar_bin} static archive failed:\n{}",
                    String::from_utf8_lossy(&ar_out.stderr)
                )));
            }

            // 3. Link standalone shared library `lib<mod>.{dylib|so}` (ZERO libpython linkage!)
            let mut sh_cmd = Command::new(&cc_bin);
            sh_cmd.args(["-O3", "-fPIC", "-shared"]).arg(&obj_path).arg("-lm");
            if cfg!(target_os = "macos") {
                let install_name = format!("@rpath/lib{module_name}.dylib");
                sh_cmd.args(["-install_name", &install_name]);
                if gpu_backend == codegen_c_native::NativeGpuBackend::Metal {
                    sh_cmd.args(["-framework", "Metal", "-framework", "Foundation"]);
                }
            } else {
                sh_cmd.arg("-lpthread");
                if gpu_backend == codegen_c_native::NativeGpuBackend::Cuda {
                    sh_cmd.arg("-ldl");
                }
            }
            let sh_out = sh_cmd
                .arg("-o")
                .arg(&shared_lib)
                .output()
                .map_err(|e| toolchain_error(format!("failed to invoke {cc_bin} for shared lib: {e}")))?;
            if !sh_out.status.success() {
                return Err(toolchain_error(format!(
                    "{cc_bin} native shared lib build failed:\n{}",
                    String::from_utf8_lossy(&sh_out.stderr)
                )));
            }
            let _ = fs::remove_file(&obj_path);

            if let Some(ref key) = bin_cache_key {
                if let (Ok(shared_bytes), Ok(static_bytes)) = (
                    fs::read(&shared_lib),
                    fs::read(&static_lib),
                ) {
                    let _ = cas::store_verified_binary(
                        &cas_dir,
                        key,
                        &shared_bytes,
                        &verified.pyrcert_text,
                        &verified.smt2_text,
                    );
                    let _ = cas::store_verified_binary(
                        &cas_dir,
                        &format!("{key}_static"),
                        &static_bytes,
                        &verified.pyrcert_text,
                        &verified.smt2_text,
                    );
                }
            }
            (static_lib, shared_lib, None, cc_bin)
        }
    };

    // 4. Optional self-contained safe zero-dependency Rust crate wrapping static lib
    let rust_crate_dir = if emit_rust_crate {
        let crate_dir = out_dir.join(format!("{module_name}_rs"));
        let src_dir = crate_dir.join("src");
        let native_dir = crate_dir.join("native");
        fs::create_dir_all(&src_dir).map_err(|e| e.to_string())?;
        fs::create_dir_all(&native_dir).map_err(|e| e.to_string())?;
        let bundled_static = if cfg!(target_os = "windows") {
            native_dir.join(format!("{module_name}.lib"))
        } else {
            native_dir.join(format!("lib{module_name}.a"))
        };
        fs::copy(&static_lib_path, &bundled_static).map_err(|e| e.to_string())?;
        let rs_files = codegen_c_native::emit_rust_crate_with_gpu(
            &module,
            &verified.pyvir_sha256,
            gpu_backend,
        );
        fs::write(crate_dir.join("Cargo.toml"), &rs_files.cargo_toml)
            .map_err(|e| e.to_string())?;
        fs::write(crate_dir.join("build.rs"), &rs_files.build_rs).map_err(|e| e.to_string())?;
        fs::write(src_dir.join("lib.rs"), &rs_files.lib_rs).map_err(|e| e.to_string())?;
        Some(crate_dir)
    } else {
        None
    };

    // 5. Cryptographic provenance manifest binding PyVIR, header, static & shared libs (+ GPU shader/PTX)
    let static_lib_sha256 = nytro_checker::sha256::sha256_hex(
        &fs::read(&static_lib_path).map_err(|e| e.to_string())?,
    );
    let shared_lib_sha256 = nytro_checker::sha256::sha256_hex(
        &fs::read(&shared_lib_path).map_err(|e| e.to_string())?,
    );
    let header_sha256 = nytro_checker::sha256::sha256_hex(header_src.as_bytes());
    let cert_sha256 = nytro_checker::sha256::sha256_hex(verified.pyrcert_text.as_bytes());
    let fn_names_json: Vec<String> = module
        .functions
        .iter()
        .map(|f| format!("\"{}\"", f.name))
        .collect();
    let struct_names_json: Vec<String> = module
        .structs
        .iter()
        .map(|s| format!("\"{}\"", s.name))
        .collect();
    let gpu_kernels_json: Vec<String> = gpu_kernels
        .iter()
        .map(|k| format!("\"{k}\""))
        .collect();
    let rust_crate_json = match &rust_crate_dir {
        Some(p) => format!("\"{}\"", p.file_name().and_then(|s| s.to_str()).unwrap_or("")),
        None => "null".to_string(),
    };
    let gpu_artifact_json = match &gpu_artifact_path {
        Some(p) => format!("\"{}\"", p.file_name().and_then(|s| s.to_str()).unwrap_or("")),
        None => "null".to_string(),
    };
    let import_lib_json = match &import_lib_path {
        Some(p) => format!("\"{}\"", p.file_name().and_then(|s| s.to_str()).unwrap_or("")),
        None => "null".to_string(),
    };
    let inline_header_json = match &inline_header_path {
        Some(p) => format!("\"{}\"", p.file_name().and_then(|s| s.to_str()).unwrap_or("")),
        None => "null".to_string(),
    };
    let static_lib_name = static_lib_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    let shared_lib_name = shared_lib_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    let manifest_json = format!(
        "{{\n\
         \x20 \"schema\": \"nytro.native_lib.v1\",\n\
         \x20 \"version\": \"4.5.0\",\n\
         \x20 \"module\": \"{module_name}\",\n\
         \x20 \"backend\": \"{}\",\n\
         \x20 \"toolchain\": \"{toolchain}\",\n\
         \x20 \"python_dependency\": false,\n\
         \x20 \"strict_fp\": {strict_fp},\n\
         \x20 \"hard_realtime\": {hard_realtime},\n\
         \x20 \"obligations_verified\": {},\n\
         \x20 \"functions\": [{}],\n\
         \x20 \"structs\": [{}],\n\
         \x20 \"gpu_kernels\": [{}],\n\
         \x20 \"gpu_artifact\": {gpu_artifact_json},\n\
         \x20 \"pyvir_sha256\": \"{}\",\n\
         \x20 \"pyrcert_sha256\": \"{cert_sha256}\",\n\
         \x20 \"header\": \"{module_name}.h\",\n\
         \x20 \"header_sha256\": \"{header_sha256}\",\n\
         \x20 \"inline_header\": {inline_header_json},\n\
         \x20 \"static_lib\": \"{static_lib_name}\",\n\
         \x20 \"static_lib_sha256\": \"{static_lib_sha256}\",\n\
         \x20 \"shared_lib\": \"{shared_lib_name}\",\n\
         \x20 \"shared_lib_sha256\": \"{shared_lib_sha256}\",\n\
         \x20 \"import_lib\": {import_lib_json},\n\
         \x20 \"cmake\": \"CMakeLists.txt\",\n\
         \x20 \"pkgconfig\": \"nytro-{module_name}.pc\",\n\
         \x20 \"rust_crate\": {rust_crate_json}\n\
         }}\n",
        gpu_backend.as_str(),
        verified.total_obligations,
        fn_names_json.join(", "),
        struct_names_json.join(", "),
        gpu_kernels_json.join(", "),
        verified.pyvir_sha256
    );
    fs::write(&manifest_path, &manifest_json).map_err(|e| e.to_string())?;

    Ok(NativeBuildReport {
        module_name,
        backend: effective_backend,
        toolchain,
        pyvir_sha256: verified.pyvir_sha256,
        obligations_verified: verified.total_obligations,
        simd_loops_certified: effective_simd_loops.len(),
        strict_fp,
        hard_realtime,
        pyvir_path,
        cert_path,
        smt2_path,
        header_path,
        inline_header_path,
        c_source_path,
        static_lib_path,
        shared_lib_path,
        import_lib_path,
        cmake_path,
        pkgconfig_path,
        manifest_path,
        rust_crate_dir,
        gpu_artifact_path,
        gpu_kernels,
        static_lib_sha256,
        shared_lib_sha256,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn msvc_compiler_detection_handles_paths_and_quotes() {
        assert!(is_msvc_compiler("cl"));
        assert!(is_msvc_compiler("cl.exe"));
        assert!(is_msvc_compiler("CL.EXE"));
        assert!(is_msvc_compiler("\"C:\\Program Files\\MSVC\\bin\\Hostx64\\x64\\cl.exe\""));
        assert!(!is_msvc_compiler("clang"));
        assert!(!is_msvc_compiler("/usr/bin/clang"));
        assert!(!is_msvc_compiler("gcc"));
        assert!(!is_msvc_compiler("cc"));
    }

    #[test]
    fn const_stride_mul_ge_accepts_packed_indices() {
        let py = r#"
from nytro import verified, Slice, MutSlice, u8, i64, requires

@verified
def packed_stride(data: Slice[u8], out: MutSlice[u8], n: i64) -> i64:
    requires(n >= 1 and n <= 1000000)
    requires(len(data) >= n * 12)
    requires(len(out) >= n * 2)
    for i in range(0, n):
        out[i * 2] = data[12 * i + 0]
        out[i * 2 + 1] = data[12 * i + 11]
    return n
"#;
        let mut module = frontend::parse_python_module("packed_stride_test", py).expect("parse");
        let ae_stats = aegraph::optimize_module(&mut module);
        let pyvir_text = module.to_canonical_pyvir();
        eprintln!("PYVIR:\n{pyvir_text}");
        let verified = verifier::verify_module_with_aegraph(&module, Some(&ae_stats))
            .expect("verifier must accept const-stride mul_ge");
        let report = nytro_checker::verify_certificate(
            &verified.pyrcert_text,
            Some(&pyvir_text),
        );
        if let Err(e) = &report {
            eprintln!("PYVIR:\n{pyvir_text}\nCERT:\n{}", verified.pyrcert_text);
            panic!("checker failed: {e:?}");
        }
        let r = report.unwrap();
        assert!(r.semantic_witnesses_bound);
    }

    #[test]
    fn verifier_and_tcb_accept_mul_ge_int_float_div_and_f32_literals() {
        let py = r#"
from nytro import verified, Slice, MutSlice, f32, f64, i64, requires

@verified
def mul_ge_and_int_div_f32(
    x: Slice[f32], out: MutSlice[f32], rows: i64, cols: i64
) -> f32:
    requires(rows >= 1 and rows <= 128)
    requires(cols >= 1 and cols <= 128)
    requires(len(x) >= rows * cols)
    requires(len(out) == len(x))
    acc: f32 = f32(0.0)
    for r in range(rows):
        for c in range(cols):
            idx: i64 = r * cols + c
            v: f32 = max(x[idx], 0.0) + 1.0
            out[idx] = v
            acc = acc + v
    total: i64 = rows * cols
    return acc / total
"#;
        let module = frontend::parse_python_module("msvc_verifier_regression", py).expect("parse");
        let ae_stats = aegraph::optimize_module(&mut module.clone());
        let mut module = module;
        let _ = aegraph::optimize_module(&mut module);
        let verified = verifier::verify_module_with_aegraph(&module, Some(&ae_stats))
            .expect("verifier must accept mul_ge + int float div + f32 literals");
        let pyvir_text = module.to_canonical_pyvir();
        let report = nytro_checker::verify_certificate(
            &verified.pyrcert_text,
            Some(&pyvir_text),
        )
        .expect("384 KiB nytro-checker TCB must independently accept mul_ge + int float div + f32 literals");
        assert!(
            report.pyvir_binding_verified
                && report.completeness_audited
                && report.semantic_witnesses_bound
        );

        // Confirm C11 codegen actually emits single-precision `pyr_max_f32` (not `pyr_max_f64`)!
        let c_src = codegen_c_kernels::emit_c_kernels_module(
            &module,
            &verified.fn_var_types,
            &verified.simd_reducible_loops,
        );
        let fn_body = c_src
            .split("static float nytro_fn_mul_ge_and_int_div_f32")
            .nth(1)
            .expect("generated kernel function");
        assert!(
            fn_body.contains("pyr_max_f32") && fn_body.contains("((float)(1.0))"),
            "expected f32 max + float literal lowering in C11 kernel body:\n{fn_body}"
        );
        assert!(
            !fn_body.contains("pyr_max_f64") && !fn_body.contains("(double)"),
            "unexpected f64 promotion in C11 kernel body:\n{fn_body}"
        );
    }

    #[test]
    fn huge_f64_literal_with_f32_promotes_to_f64_soundly() {
        let py = r#"
from nytro import verified, f32, f64, requires, finite

@verified
def huge_lit_promotes(x: f32) -> f64:
    requires(finite(x))
    return x + 1e100
"#;
        let mut module = frontend::parse_python_module("huge_lit_mod", py).expect("parse");
        let ae_stats = aegraph::optimize_module(&mut module);
        let verified = verifier::verify_module_with_aegraph(&module, Some(&ae_stats))
            .expect("huge f64 literal must promote to f64 instead of overflowing f32");
        let pyvir_text = module.to_canonical_pyvir();
        nytro_checker::verify_certificate(&verified.pyrcert_text, Some(&pyvir_text))
            .expect("nytro-checker must accept f64 promotion for 1e100");
    }

    #[test]
    fn rejects_unproven_zero_int_divisor_and_tampered_mul_ge_witness() {
        // 1. Float division by `n >= 0` (could be 0!) MUST be rejected cold
        let bad_div = r#"
from nytro import verified, f32, i64, requires, finite

@verified
def bad_int_div(x: f32, n: i64) -> f32:
    requires(finite(x) and n >= 0 and n <= 100)
    return x / n
"#;
        let mut bad_mod = frontend::parse_python_module("bad_div_mod", bad_div).expect("parse");
        let ae_bad = aegraph::optimize_module(&mut bad_mod);
        assert!(
            verifier::verify_module_with_aegraph(&bad_mod, Some(&ae_bad)).is_err(),
            "divisor with n >= 0 must be rejected by DIV_NONZERO_F64"
        );

        // 2. Tampering a `mul_ge` witness in `.pyrcert` so `len_x < rows * cols` MUST be rejected by TCB
        let good_mul_ge = r#"
from nytro import verified, Slice, f32, i64, requires

@verified
def good_mul_ge(x: Slice[f32], rows: i64, cols: i64) -> f32:
    requires(rows >= 2 and rows <= 64)
    requires(cols >= 2 and cols <= 64)
    requires(len(x) >= rows * cols)
    return x[0]
"#;
        let mut gm = frontend::parse_python_module("good_mul_ge_mod", good_mul_ge).expect("parse");
        let ae_gm = aegraph::optimize_module(&mut gm);
        let verified = verifier::verify_module_with_aegraph(&gm, Some(&ae_gm)).expect("verify");
        let pyvir_text = gm.to_canonical_pyvir();
        assert!(nytro_checker::verify_certificate(&verified.pyrcert_text, Some(&pyvir_text)).is_ok());

        let tampered = verified.pyrcert_text.replace("len_x=4", "len_x=3");
        assert_ne!(tampered, verified.pyrcert_text, "expected len_x=4 in NON_VACUOUS witness");
        assert!(
            nytro_checker::verify_certificate(&tampered, Some(&pyvir_text)).is_err(),
            "384 KiB nytro-checker TCB must reject tampered mul_ge witness len_x=3 < 2*2"
        );
    }

    #[test]
    fn track_b_soundness_holes_and_fast_dlpack_abi3_seam() {
        let py = r#"
from nytro import verified, Slice, MutSlice, f16, bf16, u8, i8, i16, u16, u32, u64, i64, requires, finite, all_in, prange

@verified
def check_f16_bf16_and_all_in(
    a: Slice[f16],
    b: Slice[bf16],
    idx_u8: Slice[u8],
    idx_i8: Slice[i8],
    idx_u16: Slice[u16],
    idx_u64: Slice[u64],
    out: MutSlice[i16],
) -> i64:
    requires(len(a) >= 1 and len(b) == len(a) and len(out) == len(a))
    requires(len(idx_u8) == len(a) and len(idx_i8) == len(a))
    requires(len(idx_u16) == len(a) and len(idx_u64) == len(a))
    requires(finite(a))
    requires(finite(b))
    requires(all_in(idx_u8, 0, 10))
    requires(all_in(idx_i8, 0, 10))
    requires(all_in(idx_u16, 0, 100))
    requires(all_in(idx_u64, 0, 1000))
    for i in prange(0, len(a)):
        out[i] = i16(idx_u8[i] + idx_i8[i])
    return len(a)
"#;
        let mut m = frontend::parse_python_module("soundness_mod", py).expect("parse");
        let ae = aegraph::optimize_module(&mut m);
        let v = verifier::verify_module_with_aegraph(&m, Some(&ae)).expect("verify");
        let pyvir = m.to_canonical_pyvir();
        nytro_checker::verify_certificate(&v.pyrcert_text, Some(&pyvir))
            .expect("nytro-checker must audit new dtypes");

        let c_kernels = codegen_c_kernels::emit_c_kernels_module(&m, &v.fn_var_types, &v.simd_reducible_loops);
        let abi3 = codegen_c_abi3::emit_c_abi3_shim_with_backend(&m, &v.pyvir_sha256, "test.pyrcert", Some(&c_kernels));
        // Soundness Hole #1: runtime finite checks for f16 & bf16
        assert!(abi3.contains("pyr_any_nonfinite_f16(h_0.ptr, h_0.len)"), "missing f16 finite check");
        assert!(abi3.contains("pyr_any_nonfinite_bf16(h_1.ptr, h_1.len)"), "missing bf16 finite check");
        // Soundness Hole #2: runtime all_in checks for u8, i8, u16, u64
        assert!(abi3.contains("const uint8_t *_p = (const uint8_t *)h_2.ptr"), "missing u8 all_in check");
        assert!(abi3.contains("const int8_t *_p = (const int8_t *)h_3.ptr"), "missing i8 all_in check");
        assert!(abi3.contains("const uint16_t *_p = (const uint16_t *)h_4.ptr"), "missing u16 all_in check");
        assert!(abi3.contains("const uint64_t *_p = (const uint64_t *)h_5.ptr"), "missing u64 all_in check");
        // Fast-path PyObject_CheckBuffer before PyObject_GetBuffer
        assert!(abi3.contains("PyObject_CheckBuffer(obj)"), "missing PyObject_CheckBuffer fast path");
        // Conditional prange GIL release (must NOT be unconditional `if (1)`)
        assert!(!abi3.contains("if (1) {\n        PyThreadState *_save"), "prange GIL release must be conditional on total_bytes >= 65536");
        assert!(abi3.contains("if (total_bytes >= 65536)"), "missing conditional GIL release");
    }

    #[test]
    fn track_b_disjunctive_or_clamp_and_new_builtins() {
        let py = r#"
from nytro import verified, Slice, MutSlice, f32, u32, i64, requires, isfinite, isnan, isinf, f32_to_u32, u32_to_f32

@verified
def clamp_and_mask(
    logits: Slice[f32],
    bins: Slice[i64],
    mask: MutSlice[bool],
    bits_out: MutSlice[u32],
    rt_out: MutSlice[f32],
) -> i64:
    requires(len(logits) >= 1)
    requires(len(bins) == len(logits))
    requires(len(mask) == len(logits))
    requires(len(bits_out) == len(logits))
    requires(len(rt_out) == len(logits))
    n: i64 = len(logits)
    cnt: i64 = 0
    for i in range(0, n):
        b: i64 = bins[i]
        if b < 0 or b >= n:
            b = n - 1
        v: f32 = logits[b]
        ok: bool = isfinite(v) and (not isnan(v)) and (not isinf(v))
        mask[i] = ok
        u: u32 = f32_to_u32(v)
        bits_out[i] = u
        rt_out[i] = u32_to_f32(u)
        if ok:
            cnt = cnt + 1
    return cnt
"#;
        let mut m = frontend::parse_python_module("clamp_mask_mod", py).expect("parse");
        let ae = aegraph::optimize_module(&mut m);
        let v = verifier::verify_module_with_aegraph(&m, Some(&ae))
            .expect("verifier must accept disjunctive `or` clamp + isfinite/isnan/isinf + bitcast + Slice[bool]");
        let pyvir = m.to_canonical_pyvir();
        let rep = nytro_checker::verify_certificate(&v.pyrcert_text, Some(&pyvir))
            .expect("nytro-checker TCB must independently accept disjunctive `or` clamp + builtins");
        assert!(rep.semantic_witnesses_bound);

        let rs = codegen_rust::emit_rust_module(&m, &v.fn_var_types, &v.simd_reducible_loops);
        assert!(rs.contains(".is_finite()") && rs.contains(".to_bits()") && rs.contains("f32::from_bits"));
    }

    #[test]
    fn track_b_cuda_live_device_pointer_and_stream_interop_seam() {
        let py = r#"
from nytro import verified, Slice2D, MutSlice2D, Slice, f32, i64, rows, cols, requires, prange, sqrt

@verified
def rmsnorm_cuda_probe(x: Slice2D[f32], w: Slice[f32], out: MutSlice2D[f32], eps: f32) -> i64:
    requires(rows(x) >= 1 and cols(x) >= 1)
    requires(len(w) == cols(x) and rows(out) == rows(x) and cols(out) == cols(x))
    requires(eps > 0.0)
    r: i64 = rows(x)
    c: i64 = cols(x)
    for i in prange(0, r):
        s: f32 = f32(0.0)
        for j in range(0, c):
            v: f32 = x[i, j]
            s = s + v * v
        inv: f32 = f32(1.0) / sqrt(s / f32(c) + eps)
        for j in range(0, c):
            out[i, j] = x[i, j] * inv * w[j]
    return r
"#;
        let mut m = frontend::parse_python_module("cuda_interop_mod", py).expect("parse");
        let ae = aegraph::optimize_module(&mut m);
        let v = verifier::verify_module_with_aegraph(&m, Some(&ae)).expect("verify");
        let c_kernels = codegen_c_kernels::emit_c_kernels_module_with_prefix(
            &m,
            &v.fn_var_types,
            &v.simd_reducible_loops,
            "nytro_cpu_fn_",
        );
        let cuda_bundle = codegen_cuda::emit_cuda_bundle(&m, &v.fn_var_types, &v.pyvir_sha256);
        let abi3 = codegen_c_abi3::emit_c_abi3_shim_with_cuda(
            &m,
            &v.pyvir_sha256,
            "cuda_interop_mod.pyrcert",
            &c_kernels,
            &cuda_bundle.c_runtime_and_dispatch,
        );
        assert!(abi3.contains("#define PYR_ACCEPT_CUDA_DLPACK 1"));
        assert!(abi3.contains("if (dev_type == 2) return 1;"));
        assert!(abi3.contains("__nytro_set_cuda_stream__"));
        assert!(abi3.contains("pyr_cuda_set_active_stream"));
        assert!(abi3.contains("pyr_cuda_active_stream(), _cu_args"));
        assert!(abi3.contains("pyr_cuda_live_dev_register"));
        assert!(abi3.contains("if (g_cuda_live_dev_all_device)"));
        assert!(abi3.contains("if (pyr_cuda_is_live_dev_ptr(hptr))"));
    }
}
