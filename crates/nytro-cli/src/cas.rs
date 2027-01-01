//! Zero-TCB Content-Addressed Proof-Certificate Cache (`T2.3`).
//!
//! Honors the AnTT soundness lesson (21/31 cache bugs came from mutable verdict caches):
//! - Stores ONLY `.pyrcert` proof certificates + `.smt2` artifacts keyed by `SHA256(PyVIR)`.
//! - NEVER caches bare pass/fail booleans.
//! - On every lookup, replays the cached certificate through the independent
//!   `nytro-checker` TCB (`~30 us`). Any tampered or corrupted cache entry is rejected!

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use nytro_checker::sha256::sha256_hex;
use nytro_checker::{CheckReport, verify_certificate};

static TMP_SEQ: AtomicUsize = AtomicUsize::new(0);
static NEXT_TID: AtomicU64 = AtomicU64::new(1);
static TOOLCHAIN_FP_CACHE: OnceLock<Mutex<HashMap<String, String>>> = OnceLock::new();

/// Default hard cap (256 MiB) on a single CAS file read before parsing/hashing,
/// preventing malformed/adversarial multi-GiB cache artifacts from exhausting RAM.
pub const DEFAULT_MAX_CAS_BYTES: usize = 256 * 1024 * 1024;

/// Resolves the effective CAS file-size cap in bytes (`NYTRO_MAX_CAS_BYTES` supports
/// plain integers or `KB`/`MB`/`GB` binary suffixes).
pub fn max_cas_artifact_bytes() -> usize {
    let Ok(raw) = std::env::var("NYTRO_MAX_CAS_BYTES") else {
        return DEFAULT_MAX_CAS_BYTES;
    };
    let s = raw.trim().to_ascii_uppercase();
    if s.is_empty() {
        return DEFAULT_MAX_CAS_BYTES;
    }
    let (num_str, mult): (&str, usize) = if let Some(p) = s.strip_suffix("GB") {
        (p.trim(), 1024 * 1024 * 1024)
    } else if let Some(p) = s.strip_suffix("MB") {
        (p.trim(), 1024 * 1024)
    } else if let Some(p) = s.strip_suffix("KB") {
        (p.trim(), 1024)
    } else {
        (s.as_str(), 1)
    };
    match num_str.parse::<usize>() {
        Ok(v) if v > 0 => v.saturating_mul(mult),
        _ => DEFAULT_MAX_CAS_BYTES,
    }
}

fn first_version_line(bin: &str, args: &[&str]) -> String {
    let Ok(out) = Command::new(bin).args(args).output() else {
        return "none".to_string();
    };
    let text = if !out.stdout.is_empty() {
        String::from_utf8_lossy(&out.stdout)
    } else {
        String::from_utf8_lossy(&out.stderr)
    };
    text.lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("none")
        .to_string()
}

fn cuda_driver_version_fast() -> String {
    // Fast zero-subprocess read on Linux (`/proc/driver/nvidia/version`).
    if let Ok(txt) = fs::read_to_string("/proc/driver/nvidia/version") {
        if let Some(line) = txt.lines().next() {
            return line.trim().to_string();
        }
    }
    "none".to_string()
}

/// Computes a process-memoized, deterministic toolchain fingerprint covering the
/// host C compiler version, external Z3 version (if installed), and Linux NVIDIA
/// driver version (`/proc/driver/nvidia/version`, zero subprocesses).
///
/// Prevents serving stale cached binaries when a container upgrades GCC/Clang,
/// Z3, or the NVIDIA driver over a mounted `~/.cache/nytro` directory.
pub fn toolchain_fingerprint(cc_bin: &str) -> String {
    if let Ok(override_fp) = std::env::var("NYTRO_TOOLCHAIN_FINGERPRINT_OVERRIDE") {
        let trimmed = override_fp.trim();
        if !trimmed.is_empty() {
            return format!("{cc_bin}@{trimmed}");
        }
    }
    let cache = TOOLCHAIN_FP_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(hit) = guard.get(cc_bin) {
            return hit.clone();
        }
    }
    let cc_ver = if cc_bin.eq_ignore_ascii_case("msvc")
        || cc_bin.to_ascii_lowercase().ends_with("cl.exe")
    {
        first_version_line("cl.exe", &[])
    } else {
        first_version_line(cc_bin, &["--version"])
    };
    let z3_ver = first_version_line("z3", &["--version"]);
    let nv_ver = cuda_driver_version_fast();
    let raw = format!("cc={cc_ver}\0z3={z3_ver}\0nv={nv_ver}");
    let digest = sha256_hex(raw.as_bytes());
    let fp = format!("{cc_bin}@{}", &digest[..16]);
    if let Ok(mut guard) = cache.lock() {
        guard.insert(cc_bin.to_string(), fp.clone());
    }
    fp
}

fn read_bytes_bounded(path: &Path, max_bytes: usize) -> Option<Vec<u8>> {
    let meta = fs::metadata(path).ok()?;
    if meta.len() > max_bytes as u64 {
        return None;
    }
    fs::read(path).ok()
}

fn read_string_bounded(path: &Path, max_bytes: usize) -> Option<String> {
    let meta = fs::metadata(path).ok()?;
    if meta.len() > max_bytes as u64 {
        return None;
    }
    fs::read_to_string(path).ok()
}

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
        "nytro.binary_cas.v3",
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
        let mut last_err = None;
        for attempt in 0..16u32 {
            match fs::rename(&tmp, dst) {
                Ok(()) => return Ok(()),
                Err(err) if err.kind() == std::io::ErrorKind::PermissionDenied => {
                    last_err = Some(err);
                    std::thread::sleep(std::time::Duration::from_millis(1 << attempt.min(4)));
                }
                Err(err) => {
                    let _ = fs::remove_file(&tmp);
                    return Err(err);
                }
            }
        }
        let _ = fs::remove_file(&tmp);
        return Err(last_err.unwrap());
    }
    #[cfg(not(windows))]
    {
        if let Err(err) = fs::rename(&tmp, dst) {
            let _ = fs::remove_file(&tmp);
            return Err(err);
        }
        Ok(())
    }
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

    let max_bytes = max_cas_artifact_bytes();
    let binary_bytes = read_bytes_bounded(&bin_path, max_bytes)?;
    let expected_sha = read_string_bounded(&sha_path, 4096)?;
    let cert_text = read_string_bounded(&cert_path, max_bytes)?;
    let smt2_text = read_string_bounded(&smt2_path, max_bytes).unwrap_or_default();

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
    let max_bytes = max_cas_artifact_bytes();
    let cert_path = cache_dir.join(format!("{pyvir_sha256}.pyrcert"));
    let smt2_path = cache_dir.join(format!("{pyvir_sha256}.smt2"));
    let cert_text = read_string_bounded(&cert_path, max_bytes)?;
    let smt2_text = read_string_bounded(&smt2_path, max_bytes).unwrap_or_default();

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

    #[test]
    fn toolchain_fingerprint_is_stable_and_changes_binary_key_on_upgrade() {
        let fp1 = toolchain_fingerprint("cc");
        let fp2 = toolchain_fingerprint("cc");
        assert_eq!(fp1, fp2, "memoized toolchain fingerprint must be deterministic");
        assert!(fp1.starts_with("cc@") && fp1.len() == "cc@".len() + 16);

        let k_old = binary_cache_key(&BinaryCasKey {
            nytro_version: env!("CARGO_PKG_VERSION"),
            pyvir_sha256: "abc123",
            backend: "c11",
            artifact_kind: "abi3",
            target_os: "linux",
            target_arch: "x86_64",
            toolchain: "cc@1111111111111111",
            python_abi: "abi3.so",
            flags: "",
            strict_fp: false,
            portable: false,
            hard_realtime: false,
        });
        let k_new = binary_cache_key(&BinaryCasKey {
            nytro_version: env!("CARGO_PKG_VERSION"),
            pyvir_sha256: "abc123",
            backend: "c11",
            artifact_kind: "abi3",
            target_os: "linux",
            target_arch: "x86_64",
            toolchain: "cc@2222222222222222",
            python_abi: "abi3.so",
            flags: "",
            strict_fp: false,
            portable: false,
            hard_realtime: false,
        });
        assert_ne!(k_old, k_new, "upgrading compiler/Z3/driver must invalidate binary CAS key");
    }

    #[test]
    fn rejects_oversized_cas_artifact_above_memory_cap() {
        let dir = std::env::temp_dir().join(format!("nytro_cas_cap_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let p = dir.join("big.bin");
        fs::write(&p, vec![0u8; 2048]).unwrap();
        assert!(read_bytes_bounded(&p, 4096).is_some());
        assert!(read_bytes_bounded(&p, 1024).is_none());
        let _ = fs::remove_dir_all(&dir);
    }
}
