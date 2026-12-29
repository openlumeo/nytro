//! Zero-TCB Content-Addressed Proof-Certificate Cache (`T2.3`).
//!
//! Honors the AnTT soundness lesson (21/31 cache bugs came from mutable verdict caches):
//! - Stores ONLY `.pyrcert` proof certificates + `.smt2` artifacts keyed by `SHA256(PyVIR)`.
//! - NEVER caches bare pass/fail booleans.
//! - On every lookup, replays the cached certificate through the independent
//!   `nytro-checker` TCB (`~30 us`). Any tampered or corrupted cache entry is rejected!

use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use nytro_checker::sha256::sha256_hex;
use nytro_checker::{CheckReport, verify_certificate};

static TMP_SEQ: AtomicUsize = AtomicUsize::new(0);
static NEXT_TID: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static THREAD_NUM: u64 = NEXT_TID.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub fn current_tid() -> u64 {
    THREAD_NUM.with(|t| *t)
}

#[derive(Clone, Debug)]
pub struct CasHit {
    pub cert_text: String,
    pub smt2_text: String,
    pub report: CheckReport,
}

#[derive(Clone, Debug)]
pub struct BinaryCasKey<'a> {
    pub nytro_version: &'a str,
    pub pyvir_sha256: &'a str,
    pub backend: &'a str,
    pub artifact_kind: &'a str,
    pub target_os: &'a str,
    pub target_arch: &'a str,
    pub toolchain: &'a str,
    pub python_abi: &'a str,
    pub flags: &'a str,
    pub strict_fp: bool,
    pub portable: bool,
    pub hard_realtime: bool,
}

#[derive(Clone, Debug)]
pub struct BinaryCasHit {
    pub binary_bytes: Vec<u8>,
    pub binary_sha256: String,
    pub cert_text: String,
    pub smt2_text: String,
    pub report: CheckReport,
}

/// Computes a deterministic SHA-256 cache key for a compiled binary artifact.
pub fn binary_cache_key(key: &BinaryCasKey<'_>) -> String {
    let mut preimage = Vec::new();
    for field in [
        "nytro.binary_cas.v2",
        key.nytro_version,
        key.pyvir_sha256,
        key.backend,
        key.artifact_kind,
        key.target_os,
        key.target_arch,
        key.toolchain,
        key.python_abi,
        key.flags,
        if key.strict_fp { "1" } else { "0" },
        if key.portable { "1" } else { "0" },
        if key.hard_realtime { "1" } else { "0" },
    ] {
        preimage.extend_from_slice(field.as_bytes());
        preimage.push(0u8);
    }
    sha256_hex(&preimage)
}

/// Atomically writes `bytes` to `dst` via a per-process/per-thread temp file
/// (`{name}.tmp.<pid>.<tid>.<seq>`) followed by `fs::rename`.
pub fn write_file_atomic(dst: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let file_name = dst
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("artifact");
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tid = current_tid();
    let tmp = dst.with_file_name(format!(
        "{file_name}.tmp.{}.{tid}.{seq}",
        std::process::id()
    ));
    if let Err(err) = fs::write(&tmp, bytes) {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    #[cfg(windows)]
    {
        if dst.exists() {
            let _ = fs::remove_file(dst);
        }
    }
    if let Err(err) = fs::rename(&tmp, dst) {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    Ok(())
}

/// Attempts a zero-TCB binary cache lookup:
/// - Reads `<cache_dir>/<cache_key>.bin`, `<cache_key>.sha256`, `<cache_key>.pyrcert`, and `<cache_key>.smt2`.
/// - Independently replays `<cache_key>.pyrcert` against `pyvir_text` using `nytro-checker`.
/// - Verifies `SHA256(binary_bytes) == expected_sha.trim()` from `<cache_key>.sha256`.
/// Returns `None` on any missing file, digest mismatch, or failed proof replay.
pub fn lookup_verified_binary(
    cache_dir: &Path,
    cache_key: &str,
    pyvir_text: &str,
) -> Option<BinaryCasHit> {
    let bin_path = cache_dir.join(format!("{cache_key}.bin"));
    let sha_path = cache_dir.join(format!("{cache_key}.sha256"));
    let cert_path = cache_dir.join(format!("{cache_key}.pyrcert"));
    let smt2_path = cache_dir.join(format!("{cache_key}.smt2"));

    let binary_bytes = fs::read(&bin_path).ok()?;
    let expected_sha = fs::read_to_string(&sha_path).ok()?;
    let cert_text = fs::read_to_string(&cert_path).ok()?;
    let smt2_text = fs::read_to_string(&smt2_path).unwrap_or_default();

    // ZERO CACHE TCB: independently replay proof certificate & verify binary SHA-256!
    let report = verify_certificate(&cert_text, Some(pyvir_text)).ok()?;
    let actual_sha = sha256_hex(&binary_bytes);
    if actual_sha != expected_sha.trim() {
        return None;
    }

    Some(BinaryCasHit {
        binary_bytes,
        binary_sha256: actual_sha,
        cert_text,
        smt2_text,
        report,
    })
}

/// Atomically stores a compiled binary together with its SHA-256 digest and proof certificate.
pub fn store_verified_binary(
    cache_dir: &Path,
    cache_key: &str,
    binary_bytes: &[u8],
    cert_text: &str,
    smt2_text: &str,
) -> std::io::Result<String> {
    fs::create_dir_all(cache_dir)?;
    let binary_sha256 = sha256_hex(binary_bytes);
    write_file_atomic(&cache_dir.join(format!("{cache_key}.bin")), binary_bytes)?;
    write_file_atomic(
        &cache_dir.join(format!("{cache_key}.pyrcert")),
        cert_text.as_bytes(),
    )?;
    write_file_atomic(
        &cache_dir.join(format!("{cache_key}.smt2")),
        smt2_text.as_bytes(),
    )?;
    write_file_atomic(
        &cache_dir.join(format!("{cache_key}.sha256")),
        binary_sha256.as_bytes(),
    )?;
    Ok(binary_sha256)
}

/// Attempts a zero-TCB cache lookup: reads `<cache_dir>/<sha256>.pyrcert` and
/// independently replays it against `pyvir_text` using `nytro-checker`.
pub fn lookup_verified(cache_dir: &Path, pyvir_sha256: &str, pyvir_text: &str) -> Option<CasHit> {
    let cert_path = cache_dir.join(format!("{pyvir_sha256}.pyrcert"));
    let smt2_path = cache_dir.join(format!("{pyvir_sha256}.smt2"));
    let cert_text = fs::read_to_string(&cert_path).ok()?;
    let smt2_text = fs::read_to_string(&smt2_path).unwrap_or_default();

    // ZERO CACHE TCB: independently replay & check SHA-256 binding!
    let report = verify_certificate(&cert_text, Some(pyvir_text)).ok()?;
    Some(CasHit {
        cert_text,
        smt2_text,
        report,
    })
}

/// Atomically stores a newly verified `.pyrcert` + `.smt2` bundle in the content-addressed store.
pub fn store_artifacts(
    cache_dir: &Path,
    pyvir_sha256: &str,
    cert_text: &str,
    smt2_text: &str,
) -> std::io::Result<()> {
    fs::create_dir_all(cache_dir)?;
    write_file_atomic(
        &cache_dir.join(format!("{pyvir_sha256}.pyrcert")),
        cert_text.as_bytes(),
    )?;
    write_file_atomic(
        &cache_dir.join(format!("{pyvir_sha256}.smt2")),
        smt2_text.as_bytes(),
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use nytro_checker::sha256::sha256_hex;

    #[test]
    fn rejects_tampered_cache_entry_with_zero_cache_tcb() {
        let dir = std::env::temp_dir().join("nytro_cas_test");
        let _ = fs::remove_dir_all(&dir);
        let pyvir = "pyvir v1 module demo\nfn f(n: i64) -> i64 {\n}\n";
        let sha = sha256_hex(pyvir.as_bytes());
        let cert = format!(
            "NYTRO_CERT v1\nMODULE demo\nPYVIR_SHA256 {sha}\n\
             FUNC f OBLIGATIONS 1\n\
             RULE NON_VACUOUS WITNESS n=0 CHECKS NONE\n\
             END_FUNC\n"
        );
        store_artifacts(&dir, &sha, &cert, "(set-logic QF_LIA)\n").unwrap();
        assert!(lookup_verified(&dir, &sha, pyvir).is_some());

        // Adversary tampers with cached cert (forging an overflow rule!)
        let forged = format!(
            "NYTRO_CERT v1\nMODULE demo\nPYVIR_SHA256 {sha}\n\
             FUNC f OBLIGATIONS 2\n\
             RULE NON_VACUOUS WITNESS n=0 CHECKS NONE\n\
             RULE OVERFLOW_INT mul A 0 10000000000 B 0 10000000000 TARGET -9223372036854775808 9223372036854775807\n\
             END_FUNC\n"
        );
        fs::write(dir.join(format!("{sha}.pyrcert")), forged).unwrap();
        // Zero-TCB replay MUST reject the tampered cache entry!
        assert!(lookup_verified(&dir, &sha, pyvir).is_none());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_one_bit_flipped_cached_binary() {
        let dir = std::env::temp_dir().join("nytro_cas_bin_test");
        let _ = fs::remove_dir_all(&dir);
        let pyvir = "pyvir v1 module demo\nfn f(n: i64) -> i64 {\n}\n";
        let sha = sha256_hex(pyvir.as_bytes());
        let cert = format!(
            "NYTRO_CERT v1\nMODULE demo\nPYVIR_SHA256 {sha}\n\
             FUNC f OBLIGATIONS 1\n\
             RULE NON_VACUOUS WITNESS n=0 CHECKS NONE\n\
             END_FUNC\n"
        );
        let key = BinaryCasKey {
            nytro_version: env!("CARGO_PKG_VERSION"),
            pyvir_sha256: &sha,
            backend: "c11",
            artifact_kind: "abi3",
            target_os: std::env::consts::OS,
            target_arch: std::env::consts::ARCH,
            toolchain: "clang",
            python_abi: "abi3.so",
            flags: "",
            strict_fp: false,
            portable: false,
            hard_realtime: false,
        };
        let bin_key = binary_cache_key(&key);
        let binary_bytes = b"\x7fELF\x02\x01\x01\x00nytro_verified_binary_payload".to_vec();
        let stored_sha = store_verified_binary(
            &dir,
            &bin_key,
            &binary_bytes,
            &cert,
            "(set-logic QF_LIA)\n",
        )
        .unwrap();
        assert_eq!(stored_sha, sha256_hex(&binary_bytes));

        let hit = lookup_verified_binary(&dir, &bin_key, pyvir)
            .expect("valid cached binary should verify and hit");
        assert_eq!(hit.binary_bytes, binary_bytes);
        assert_eq!(hit.binary_sha256, stored_sha);

        // Flip exactly 1 bit in the cached binary.
        let mut flipped = binary_bytes.clone();
        flipped[0] ^= 0x01;
        fs::write(dir.join(format!("{bin_key}.bin")), &flipped).unwrap();

        // Zero-TCB SHA-256 verification MUST reject the 1-bit-flipped binary!
        assert!(lookup_verified_binary(&dir, &bin_key, pyvir).is_none());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn concurrent_atomic_writes_never_observe_torn_reads() {
        let dir = std::env::temp_dir().join(format!("nytro_atomic_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let target = dir.join("shared.pyrcert");
        let payload_a = "A".repeat(16384);
        let payload_b = "B".repeat(16384);
        write_file_atomic(&target, payload_a.as_bytes()).unwrap();

        let pa_ref = payload_a.as_str();
        let pb_ref = payload_b.as_str();
        std::thread::scope(|s| {
            for t in 0..8 {
                let p = target.clone();
                let body = if t % 2 == 0 { pa_ref } else { pb_ref };
                s.spawn(move || {
                    for _ in 0..32 {
                        write_file_atomic(&p, body.as_bytes()).unwrap();
                        let read_back = fs::read_to_string(&p).unwrap();
                        assert!(
                            read_back == pa_ref || read_back == pb_ref,
                            "observed torn write of length {}",
                            read_back.len()
                        );
                    }
                });
            }
        });
        let _ = fs::remove_dir_all(&dir);
    }
}
