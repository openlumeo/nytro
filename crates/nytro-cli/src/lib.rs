pub mod aegraph;
pub mod audit;
pub mod cas;
pub mod codegen_c_abi3;
pub mod codegen_c_kernels;
pub mod codegen_cuda;
pub mod codegen_gpu;
pub mod codegen_lean4;
pub mod codegen_metal;
pub mod codegen_rust;
pub mod frontend;
pub mod inline;
pub mod lsp;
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
}

impl CodegenBackend {
    pub fn as_str(&self) -> &'static str {
        match self {
            CodegenBackend::C11 => "c11",
            CodegenBackend::Rust => "rust",
            CodegenBackend::Metal => "metal",
            CodegenBackend::Cuda => "cuda",
        }
    }

    pub fn from_name(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "c" | "c11" | "auto" => Ok(CodegenBackend::C11),
            "rust" | "rs" => Ok(CodegenBackend::Rust),
            "metal" | "gpu" | "mps" => Ok(CodegenBackend::Metal),
            "cuda" | "ptx" | "nvidia" => Ok(CodegenBackend::Cuda),
            other => Err(format!("unknown backend `{other}` (expected `c`, `rust`, `metal`, or `cuda`)")),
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

/// Locates the `Python.h` include directory across macOS, Linux, venvs, Homebrew, and Conda.
pub fn detect_python_include() -> PathBuf {
    if let Ok(p) = env::var("NYTRO_PYTHON_INCLUDE") {
        let pb = PathBuf::from(p);
        if pb.join("Python.h").exists() {
            return pb;
        }
    }
    for py in ["python3", "python3.11", "python"] {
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

    let pyvir_path = out_dir.join(format!("{module_name}.pyvir"));
    let cert_path = out_dir.join(format!("{module_name}.pyrcert"));
    let smt2_path = out_dir.join(format!("{module_name}.smt2"));
    let so_path = out_dir.join(format!("{module_name}.abi3.so"));
    let so_tmp = out_dir.join(format!("{module_name}.abi3.so.tmp.{}", std::process::id()));

    fs::write(&pyvir_path, &pyvir_text).map_err(|e| e.to_string())?;
    fs::write(&cert_path, &pyrcert_text).map_err(|e| e.to_string())?;
    fs::write(&smt2_path, &smt2_text).map_err(|e| e.to_string())?;
    let lean_path = out_dir.join(format!("{module_name}.lean"));
    let lean_text = codegen_lean4::emit_lean4_theorems(&module, &pyvir_sha256, &pyrcert_text);
    fs::write(&lean_path, &lean_text).map_err(|e| e.to_string())?;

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

    let cc_bin = if let Ok(custom_cc) = env::var("CC") {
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

    let portable_mode = env::var("NYTRO_PORTABLE")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);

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
            fs::write(&c_path, &c_src).map_err(|e| e.to_string())?;

            let mut cc_cmd = Command::new(&cc_bin);
            cc_cmd.args(["-std=gnu11", "-O3", "-fPIC", "-shared"]);
            if strict_fp {
                cc_cmd.args(["-ffp-contract=off", "-fno-fast-math"]);
            }
            if !portable_mode {
                if cfg!(target_arch = "aarch64") {
                    cc_cmd.arg("-mcpu=native");
                } else if cfg!(target_arch = "x86_64") {
                    cc_cmd.arg("-march=native");
                }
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
                cc_cmd.args(["-lpthread"]);
            }
            let cc_out = cc_cmd
                .arg("-o")
                .arg(&so_tmp)
                .output()
                .map_err(|e| format!("failed to invoke {cc_bin}: {e}"))?;
            if !cc_out.status.success() {
                let _ = fs::remove_file(&so_tmp);
                return Err(format!(
                    "{cc_bin} C11 build failed:\n{}",
                    String::from_utf8_lossy(&cc_out.stderr)
                ));
            }
            fs::rename(&so_tmp, &so_path).map_err(|e| e.to_string())?;
        }
        CodegenBackend::Rust => {
            // Bounds-elided Rust staticlib + CPython abi3 C shim + nytro-runtime Borrow Registry
            let rust_src = codegen_rust::emit_rust_module(
                &module,
                &verified.fn_var_types,
                &verified.simd_reducible_loops,
            );
            let c_src = codegen_c_abi3::emit_c_abi3_shim_with_backend(
                &module,
                &verified.pyvir_sha256,
                &cert_fname,
                None,
            );

            let rs_path = out_dir.join(format!("{module_name}_kernels.rs"));
            let lib_path = out_dir.join(format!("lib{module_name}_kernels.a"));
            fs::write(&rs_path, &rust_src).map_err(|e| e.to_string())?;
            fs::write(&c_path, &c_src).map_err(|e| e.to_string())?;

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
                .map_err(|e| format!("failed to invoke rustc: {e}"))?;
            if !rustc_out.status.success() {
                return Err(format!(
                    "rustc codegen failed:\n{}",
                    String::from_utf8_lossy(&rustc_out.stderr)
                ));
            }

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
                .map_err(|e| format!("failed to invoke {cc_bin}: {e}"))?;
            if !cc_out.status.success() {
                let _ = fs::remove_file(&so_tmp);
                return Err(format!(
                    "{cc_bin} link failed:\n{}",
                    String::from_utf8_lossy(&cc_out.stderr)
                ));
            }
            fs::rename(&so_tmp, &so_path).map_err(|e| e.to_string())?;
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
            fs::write(&msl_path, &metal_bundle.metal_msl).map_err(|e| e.to_string())?;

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
            fs::write(&src_path, &shim_src).map_err(|e| e.to_string())?;

            let mut cc_cmd = Command::new(&cc_bin);
            if cfg!(target_os = "macos") {
                cc_cmd.args(["-x", "objective-c", "-fobjc-arc"]);
            }
            cc_cmd.args(["-std=gnu11", "-O3", "-fPIC", "-shared"]);
            if strict_fp {
                cc_cmd.args(["-ffp-contract=off", "-fno-fast-math"]);
            }
            if !portable_mode {
                if cfg!(target_arch = "aarch64") {
                    cc_cmd.arg("-mcpu=native");
                } else if cfg!(target_arch = "x86_64") {
                    cc_cmd.arg("-march=native");
                }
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
                cc_cmd.args(["-lpthread"]);
            }
            let cc_out = cc_cmd
                .arg("-o")
                .arg(&so_tmp)
                .output()
                .map_err(|e| format!("failed to invoke {cc_bin}: {e}"))?;
            if !cc_out.status.success() {
                let _ = fs::remove_file(&so_tmp);
                return Err(format!(
                    "{cc_bin} Metal build failed:\n{}",
                    String::from_utf8_lossy(&cc_out.stderr)
                ));
            }
            fs::rename(&so_tmp, &so_path).map_err(|e| e.to_string())?;
        }
        CodegenBackend::Cuda => {
            // Dynamic `libcuda` PTX GPU runtime + verified C11 CPU fallback + embedded Borrow Registry!
            let c_kernels = codegen_c_kernels::emit_c_kernels_module_with_prefix(
                &module,
                &verified.fn_var_types,
                &verified.simd_reducible_loops,
                "nytro_cpu_fn_",
            );
            let cuda_bundle = codegen_cuda::emit_cuda_bundle(
                &module,
                &verified.fn_var_types,
                &verified.pyvir_sha256,
            );
            let ptx_path = out_dir.join(format!("{module_name}.ptx"));
            fs::write(&ptx_path, &cuda_bundle.ptx_src).map_err(|e| e.to_string())?;

            let shim_src = codegen_c_abi3::emit_c_abi3_shim_with_cuda(
                &module,
                &verified.pyvir_sha256,
                &cert_fname,
                &c_kernels,
                &cuda_bundle.c_runtime_and_dispatch,
            );
            fs::write(&c_path, &shim_src).map_err(|e| e.to_string())?;

            let mut cc_cmd = Command::new(&cc_bin);
            cc_cmd.args(["-std=gnu11", "-O3", "-fPIC", "-shared"]);
            if strict_fp {
                cc_cmd.args(["-ffp-contract=off", "-fno-fast-math"]);
            }
            if !portable_mode {
                if cfg!(target_arch = "aarch64") {
                    cc_cmd.arg("-mcpu=native");
                } else if cfg!(target_arch = "x86_64") {
                    cc_cmd.arg("-march=native");
                }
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
                .map_err(|e| format!("failed to invoke {cc_bin}: {e}"))?;
            if !cc_out.status.success() {
                let _ = fs::remove_file(&so_tmp);
                return Err(format!(
                    "{cc_bin} CUDA build failed:\n{}",
                    String::from_utf8_lossy(&cc_out.stderr)
                ));
            }
            fs::rename(&so_tmp, &so_path).map_err(|e| e.to_string())?;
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
