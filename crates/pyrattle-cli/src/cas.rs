//! Zero-TCB Content-Addressed Proof-Certificate Cache (`T2.3`).
//!
//! Honors the AnTT soundness lesson (21/31 cache bugs came from mutable verdict caches):
//! - Stores ONLY `.pyrcert` proof certificates + `.smt2` artifacts keyed by `SHA256(PyVIR)`.
//! - NEVER caches bare pass/fail booleans.
//! - On every lookup, replays the cached certificate through the independent
//!   `pyrattle-checker` TCB (`~30 us`). Any tampered or corrupted cache entry is rejected!

use std::fs;
use std::path::Path;

use pyrattle_checker::{CheckReport, verify_certificate};

#[derive(Clone, Debug)]
pub struct CasHit {
    pub cert_text: String,
    pub smt2_text: String,
    pub report: CheckReport,
}

/// Attempts a zero-TCB cache lookup: reads `<cache_dir>/<sha256>.pyrcert` and
/// independently replays it against `pyvir_text` using `pyrattle-checker`.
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

/// Stores a newly verified `.pyrcert` + `.smt2` bundle in the content-addressed store.
pub fn store_artifacts(
    cache_dir: &Path,
    pyvir_sha256: &str,
    cert_text: &str,
    smt2_text: &str,
) -> std::io::Result<()> {
    fs::create_dir_all(cache_dir)?;
    fs::write(cache_dir.join(format!("{pyvir_sha256}.pyrcert")), cert_text)?;
    fs::write(cache_dir.join(format!("{pyvir_sha256}.smt2")), smt2_text)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyrattle_checker::sha256::sha256_hex;

    #[test]
    fn rejects_tampered_cache_entry_with_zero_cache_tcb() {
        let dir = std::env::temp_dir().join("pyrattle_cas_test");
        let _ = fs::remove_dir_all(&dir);
        let pyvir = "pyvir v1 module demo\nfn f(n: i64) -> i64 {\n}\n";
        let sha = sha256_hex(pyvir.as_bytes());
        let cert = format!(
            "PYRATTLE_CERT v1\nMODULE demo\nPYVIR_SHA256 {sha}\n\
             FUNC f OBLIGATIONS 1\n\
             RULE NON_VACUOUS WITNESS n=0 CHECKS NONE\n\
             END_FUNC\n"
        );
        store_artifacts(&dir, &sha, &cert, "(set-logic QF_LIA)\n").unwrap();
        assert!(lookup_verified(&dir, &sha, pyvir).is_some());

        // Adversary tampers with cached cert (forging an overflow rule!)
        let forged = format!(
            "PYRATTLE_CERT v1\nMODULE demo\nPYVIR_SHA256 {sha}\n\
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
}
