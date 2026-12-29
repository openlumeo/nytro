use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=csrc/nytro_runtime.c");
    println!("cargo:rerun-if-env-changed=CC");

    #[cfg(unix)]
    build_shared_runtime_unix();
}

#[cfg(unix)]
fn build_shared_runtime_unix() {
    let target = env::var("TARGET").unwrap_or_default();
    let host = env::var("HOST").unwrap_or_default();
    if !target.is_empty() && !host.is_empty() && target != host {
        return;
    }

    let manifest_dir = match env::var("CARGO_MANIFEST_DIR") {
        Ok(d) => PathBuf::from(d),
        Err(_) => return,
    };
    let csrc = manifest_dir.join("csrc").join("nytro_runtime.c");
    if !csrc.is_file() {
        return;
    }

    let out_dir = match env::var("OUT_DIR") {
        Ok(d) => PathBuf::from(d),
        Err(_) => return,
    };
    // Find the `<target>/<profile>` directory by locating the `build` ancestor and taking its parent.
    // Works across both classic (`.../build/pkg-<hash>/out`) and newer (`.../build/pkg/<hash>/out`) Cargo layouts.
    let Some(profile_dir) = out_dir
        .ancestors()
        .find(|p| p.file_name().and_then(|n| n.to_str()) == Some("build"))
        .and_then(|b| b.parent())
    else {
        return;
    };
    if !profile_dir.is_dir() {
        return;
    }

    let is_macos = cfg!(target_os = "macos");
    let lib_name = if is_macos {
        "libnytro_runtime.dylib"
    } else {
        "libnytro_runtime.so"
    };
    let dst_path = profile_dir.join(lib_name);
    let tmp_path = profile_dir.join(format!("{lib_name}.tmp.{}", std::process::id()));

    let cc = env::var("CC")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| {
            if Path::new("/usr/bin/clang").is_file() {
                "clang".to_string()
            } else {
                "cc".to_string()
            }
        });

    let mut cmd = Command::new(&cc);
    cmd.args([
        "-std=gnu11",
        "-O3",
        "-fPIC",
        "-shared",
        "-DNYTRO_BUILD_SHARED_RUNTIME",
    ]);
    if is_macos {
        cmd.args(["-install_name", "@rpath/libnytro_runtime.dylib"]);
    }
    cmd.arg(&csrc);
    if !is_macos {
        cmd.args(["-lpthread", "-ldl"]);
    }
    cmd.arg("-o").arg(&tmp_path);

    match cmd.output() {
        Ok(out) if out.status.success() => {
            if let Err(e) = fs::rename(&tmp_path, &dst_path) {
                let _ = fs::remove_file(&tmp_path);
                println!("cargo:warning=failed to install {}: {e}", dst_path.display());
            }
        }
        Ok(out) => {
            let _ = fs::remove_file(&tmp_path);
            println!(
                "cargo:warning=failed to build shared {lib_name} with {cc}: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            );
        }
        Err(e) => {
            let _ = fs::remove_file(&tmp_path);
            println!("cargo:warning=could not invoke {cc} for shared {lib_name}: {e}");
        }
    }
}
