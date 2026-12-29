//! Zero-Dependency C-ABI FFI Entrypoint for In-Process Certificate Verification (`libnytro_checker`).
//!
//! Exposes `nytro_check_verify_cert_c` so Python (`ctypes`) and C/C++ callers can replay
//! `.pyrcert` + `.pyvir` certificates through the independent foundational checker in `< 0.2 ms`
//! (eliminating the ~9.8 ms `subprocess.run([nytro-check, ...])` fork+exec overhead) without
//! adding any external crates or compiler dependencies to the TCB.

use std::ffi::{CStr, c_char};
use std::fs;
use std::panic::{self, AssertUnwindSafe};
use std::path::Path;
use std::time::Instant;

use crate::{MAX_CERT_BYTES, MAX_PYVIR_BYTES, verify_certificate};

/// Writes a UTF-8 message into a caller-provided C buffer, truncating safely and always
/// NUL-terminating when `buf` is non-null and `cap > 0`.
unsafe fn write_c_msg(buf: *mut c_char, cap: usize, msg: &str) {
    if buf.is_null() || cap == 0 {
        return;
    }
    let max_bytes = cap - 1;
    let src = msg.as_bytes();
    let n = src.len().min(max_bytes);
    for (i, &b) in src[..n].iter().enumerate() {
        let sanitized = if b == 0 { b' ' } else { b };
        unsafe {
            *buf.add(i) = sanitized as c_char;
        }
    }
    unsafe {
        *buf.add(n) = 0;
    }
}

unsafe fn read_opt_c_str(ptr: *const c_char, field: &str) -> Result<Option<String>, String> {
    if ptr.is_null() {
        return Ok(None);
    }
    let cstr = unsafe { CStr::from_ptr(ptr) };
    let s = cstr
        .to_str()
        .map_err(|_| format!("invalid UTF-8 in `{field}`"))?;
    if s.is_empty() {
        Ok(None)
    } else {
        Ok(Some(s.to_string()))
    }
}

fn read_bounded_text(path: &str, max_bytes: usize, label: &str) -> Result<String, String> {
    let meta = fs::metadata(path).map_err(|e| format!("cannot stat {label} `{path}`: {e}"))?;
    if meta.len() > max_bytes as u64 {
        return Err(format!(
            "{label} `{path}` exceeds size limit ({} > {max_bytes} bytes)",
            meta.len()
        ));
    }
    fs::read_to_string(path).map_err(|e| format!("cannot read {label} `{path}`: {e}"))
}

fn verify_cert_impl(
    cert_path: Option<String>,
    pyvir_path: Option<String>,
    smt2_path: Option<String>,
) -> Result<String, (i32, String)> {
    let cert_p = cert_path.ok_or_else(|| (2, "FAIL: cert_path is null or empty".to_string()))?;

    let cert_text = read_bounded_text(&cert_p, MAX_CERT_BYTES, "certificate")
        .map_err(|m| (2, format!("FAIL: {m}")))?;

    let pyvir_text = match pyvir_path {
        Some(ref pv_p) => Some(
            read_bounded_text(pv_p, MAX_PYVIR_BYTES, "PyVIR")
                .map_err(|m| (2, format!("FAIL: {m}")))?,
        ),
        None => None,
    };

    if let Some(ref smt_p) = smt2_path {
        if !Path::new(smt_p).is_file() {
            return Err((2, format!("FAIL: smt2 file `{smt_p}` not found")));
        }
    }

    let t0 = Instant::now();
    match verify_certificate(&cert_text, pyvir_text.as_deref()) {
        Ok(rep) => {
            let us = t0.elapsed().as_micros();
            let sha_prefix = rep.pyvir_sha256.get(..12).unwrap_or(&rep.pyvir_sha256);
            let sha_suffix = rep.pyvir_sha256.get(52..).unwrap_or("");
            Ok(format!(
                "VERIFIED OK: module=`{}` funcs={} obligations={} sha256={}..{} pyvir_bound={} completeness_audited={} witnesses_bound={} ({us} us)",
                rep.module_name,
                rep.functions_checked,
                rep.obligations_checked,
                sha_prefix,
                sha_suffix,
                rep.pyvir_binding_verified,
                rep.completeness_audited,
                rep.semantic_witnesses_bound,
            ))
        }
        Err(e) => Err((1, format!("VERIFICATION REJECTED: {e}"))),
    }
}

/// C-ABI entrypoint verifying a `.pyrcert` proof certificate (and optional `.pyvir` / `.smt2` paths).
///
/// # Return value
/// - `0`: `VERIFIED OK` (formatted summary written into `err_buf` if non-null).
/// - `1`: Proof certificate rejected (tampered, incomplete, unbound witness, or rule violation).
/// - `2`: Invalid argument or file I/O failure.
/// - `-1`: Internal panic trapped cleanly at the FFI boundary.
///
/// # Safety
/// - `cert_path`, `pyvir_path`, and `smt2_path` must be either null or valid NUL-terminated C strings.
/// - If `err_buf` is non-null, it must point to a writable buffer of at least `err_cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nytro_check_verify_cert_c(
    cert_path: *const c_char,
    pyvir_path: *const c_char,
    smt2_path: *const c_char,
    err_buf: *mut c_char,
    err_cap: usize,
) -> i32 {
    if !err_buf.is_null() && err_cap > 0 {
        unsafe {
            *err_buf = 0;
        }
    }

    let res = panic::catch_unwind(AssertUnwindSafe(|| {
        let cert_s = match unsafe { read_opt_c_str(cert_path, "cert_path") } {
            Ok(v) => v,
            Err(m) => return Err((2, format!("FAIL: {m}"))),
        };
        let pyvir_s = match unsafe { read_opt_c_str(pyvir_path, "pyvir_path") } {
            Ok(v) => v,
            Err(m) => return Err((2, format!("FAIL: {m}"))),
        };
        let smt2_s = match unsafe { read_opt_c_str(smt2_path, "smt2_path") } {
            Ok(v) => v,
            Err(m) => return Err((2, format!("FAIL: {m}"))),
        };
        verify_cert_impl(cert_s, pyvir_s, smt2_s)
    }));

    match res {
        Ok(Ok(summary)) => {
            unsafe { write_c_msg(err_buf, err_cap, &summary) };
            0
        }
        Ok(Err((code, msg))) => {
            unsafe { write_c_msg(err_buf, err_cap, &msg) };
            code
        }
        Err(_) => {
            unsafe { write_c_msg(err_buf, err_cap, "FAIL: internal panic inside nytro-checker") };
            -1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sha256::sha256_hex;
    use std::ffi::CString;
    use std::ptr;

    #[test]
    fn ffi_verifies_valid_and_rejects_tampered_cert() {
        let dir = std::env::temp_dir().join(format!("nytro_checker_ffi_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let pyvir = "pyvir v1 module demo\nfn f(n: i64) -> i64 {\n}\n";
        let sha = sha256_hex(pyvir.as_bytes());
        let cert = format!(
            "NYTRO_CERT v1\nMODULE demo\nPYVIR_SHA256 {sha}\n\
             FUNC f OBLIGATIONS 1\n\
             RULE NON_VACUOUS WITNESS n=0 CHECKS NONE\n\
             END_FUNC\n"
        );
        let pyvir_p = dir.join("demo.pyvir");
        let cert_p = dir.join("demo.pyrcert");
        let smt2_p = dir.join("demo.smt2");
        fs::write(&pyvir_p, pyvir).unwrap();
        fs::write(&cert_p, &cert).unwrap();
        fs::write(&smt2_p, "(set-logic QF_LIA)\n").unwrap();

        let c_cert = CString::new(cert_p.to_str().unwrap()).unwrap();
        let c_pyvir = CString::new(pyvir_p.to_str().unwrap()).unwrap();
        let c_smt2 = CString::new(smt2_p.to_str().unwrap()).unwrap();
        let mut buf = [0 as c_char; 1024];

        let rc = unsafe {
            nytro_check_verify_cert_c(
                c_cert.as_ptr(),
                c_pyvir.as_ptr(),
                c_smt2.as_ptr(),
                buf.as_mut_ptr(),
                buf.len(),
            )
        };
        assert_eq!(rc, 0);
        let out = unsafe { CStr::from_ptr(buf.as_ptr()) }.to_str().unwrap();
        assert!(out.contains("VERIFIED OK"), "unexpected output: {out}");
        assert!(out.contains("completeness_audited=true"), "unexpected output: {out}");
        assert!(out.contains("witnesses_bound=true"), "unexpected output: {out}");

        // Tamper with cert -> must fail closed with non-zero rc and diagnostic message
        let tampered = cert.replace("WITNESS n=0", "WITNESS n=999999999999999999999999999999999999999");
        fs::write(&cert_p, tampered).unwrap();
        let rc_bad = unsafe {
            nytro_check_verify_cert_c(
                c_cert.as_ptr(),
                c_pyvir.as_ptr(),
                ptr::null(),
                buf.as_mut_ptr(),
                buf.len(),
            )
        };
        assert_ne!(rc_bad, 0);
        let err_out = unsafe { CStr::from_ptr(buf.as_ptr()) }.to_str().unwrap();
        assert!(err_out.contains("VERIFICATION REJECTED"), "unexpected err: {err_out}");

        // Null cert_path + small buffer truncation safety
        let mut tiny = [0 as c_char; 16];
        let rc_null = unsafe {
            nytro_check_verify_cert_c(
                ptr::null(),
                ptr::null(),
                ptr::null(),
                tiny.as_mut_ptr(),
                tiny.len(),
            )
        };
        assert_eq!(rc_null, 2);
        let tiny_msg = unsafe { CStr::from_ptr(tiny.as_ptr()) }.to_str().unwrap();
        assert_eq!(tiny_msg.len(), 15);
        assert!(tiny_msg.starts_with("FAIL:"));

        let _ = fs::remove_dir_all(&dir);
    }
}
