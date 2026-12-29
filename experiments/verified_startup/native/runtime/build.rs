use nytro_checker::{PyvirInput, sha256::sha256_hex};
use std::{
    env, fs,
    path::{Path, PathBuf},
};

fn fail(message: &str) -> ! {
    panic!("verified-startup-runtime build rejected: {message}");
}

fn digest(bytes: &[u8]) -> String {
    sha256_hex(bytes)
}

fn file_hash_field<'a>(text: &'a str, marker: &str) -> Option<&'a str> {
    let start = text.find(marker)?;
    let rest = &text[start..];
    let end = rest.find('}')?;
    let block = &rest[..=end];
    let key = "\"sha256\": \"";
    let hash_start = block.find(key)? + key.len();
    let hash_end = block[hash_start..].find('"')? + hash_start;
    Some(&block[hash_start..hash_end])
}

fn hex64(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

fn compact_array_field(text: &str, marker: &str) -> Option<String> {
    let start = text.find(marker)? + marker.len();
    let rest = &text[start..];
    let open = rest.find('[')?;
    let close = rest[open + 1..].find(']')? + open + 1;
    Some(
        rest[open..=close]
            .chars()
            .filter(|c| !c.is_ascii_whitespace())
            .collect(),
    )
}

fn regular_file(path: &Path) -> bool {
    fs::symlink_metadata(path)
        .map(|m| m.file_type().is_file() && !m.file_type().is_symlink())
        .unwrap_or(false)
}

fn main() {
    if env::var("CARGO_CFG_TARGET_OS").unwrap_or_default() != "linux"
        || env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default() != "x86_64"
    {
        fail("pidfd and close_range experiment currently supports Linux x86_64 only");
    }
    let root = env::var_os("NYTRO_ABI_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| fail("NYTRO_ABI_DIR must point to the packaged native ABI artifacts"));
    if !root.is_absolute()
        || !root.is_dir()
        || fs::symlink_metadata(&root)
            .map(|m| m.file_type().is_symlink())
            .unwrap_or(true)
    {
        fail("NYTRO_ABI_DIR must be an absolute, non-symlink directory");
    }
    let expected_manifest_sha = env::var("NYTRO_ABI_MANIFEST_SHA256").unwrap_or_else(|_| {
        fail("NYTRO_ABI_MANIFEST_SHA256 must be supplied from a trusted package pin")
    });
    if !hex64(&expected_manifest_sha) {
        fail("NYTRO_ABI_MANIFEST_SHA256 must be lowercase SHA-256 hex");
    }
    println!("cargo:rerun-if-env-changed=NYTRO_ABI_DIR");
    println!("cargo:rerun-if-env-changed=NYTRO_ABI_MANIFEST_SHA256");

    let manifest_path = root.join("abi.json");
    let pyvir_path = root.join("receipt_scan.pyvir");
    let cert_path = root.join("receipt_scan.pyrcert");
    let archive_path = root.join("libreceipt_scan.a");
    for path in [&manifest_path, &pyvir_path, &cert_path, &archive_path] {
        if !regular_file(path) {
            fail("ABI inputs must be regular, non-symlink files");
        }
        println!("cargo:rerun-if-changed={}", path.display());
    }
    let manifest_bytes = fs::read(&manifest_path).unwrap_or_else(|_| fail("cannot read abi.json"));
    let pyvir_bytes = fs::read(&pyvir_path).unwrap_or_else(|_| fail("cannot read PyVIR"));
    let cert_bytes = fs::read(&cert_path).unwrap_or_else(|_| fail("cannot read certificate"));
    let archive_bytes =
        fs::read(&archive_path).unwrap_or_else(|_| fail("cannot read static archive"));
    if digest(&manifest_bytes) != expected_manifest_sha {
        fail("abi.json differs from the externally supplied trusted SHA-256");
    }
    let manifest =
        std::str::from_utf8(&manifest_bytes).unwrap_or_else(|_| fail("abi.json is not UTF-8"));
    if !manifest.contains("\"schema\": \"nytro.native_abi.v1\"")
        || !manifest.contains("\"module\": \"receipt_scan\"")
        || !manifest.contains("\"backend\": \"c11\"")
        || !manifest.contains("\"python_dependency\": false")
        || !manifest.contains("\"obligations_verified\": 6")
        || compact_array_field(manifest, "\"functions_verified\":").as_deref()
            != Some("[\"literal\",\"supplementary\"]")
    {
        fail("abi.json has unexpected schema, module, backend, proof count, or function names");
    }
    let archive_sha = file_hash_field(manifest, "\"static_library\": {")
        .unwrap_or_else(|| fail("abi.json omits static-library digest"));
    let pyvir_sha = file_hash_field(manifest, "\"pyvir\": {")
        .unwrap_or_else(|| fail("abi.json omits PyVIR digest"));
    let cert_sha = file_hash_field(manifest, "\"certificate\": {")
        .unwrap_or_else(|| fail("abi.json omits certificate digest"));
    if digest(&archive_bytes) != archive_sha {
        fail("static archive SHA-256 does not match abi.json");
    }
    if digest(&pyvir_bytes) != pyvir_sha {
        fail("PyVIR SHA-256 does not match abi.json");
    }
    if digest(&cert_bytes) != cert_sha {
        fail("certificate SHA-256 does not match abi.json");
    }
    let pyvir = std::str::from_utf8(&pyvir_bytes).unwrap_or_else(|_| fail("PyVIR is not UTF-8"));
    let cert =
        std::str::from_utf8(&cert_bytes).unwrap_or_else(|_| fail("certificate is not UTF-8"));
    let report = PyvirInput::new(pyvir)
        .verify_certificate(cert)
        .unwrap_or_else(|e| fail(&format!("independent proof replay failed: {e}")));
    if report.module_name != "receipt_scan"
        || report.functions_checked != 2
        || report.obligations_checked != 6
        || !report.pyvir_binding_verified
        || !report.completeness_audited
        || !report.semantic_witnesses_bound
    {
        fail("independent checker report does not match descriptor");
    }

    let out = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo OUT_DIR"));
    fs::write(out.join("pins.rs"), format!(
        "pub const MANIFEST: &[u8] = include_bytes!({:?});\npub const PYVIR: &[u8] = include_bytes!({:?});\npub const CERT: &[u8] = include_bytes!({:?});\npub const STATIC_SHA: &str = \"{}\";\npub const PYVIR_SHA: &str = \"{}\";\npub const CERT_SHA: &str = \"{}\";\npub const MANIFEST_SHA: &str = \"{}\";\n",
        manifest_path, pyvir_path, cert_path, archive_sha, pyvir_sha, cert_sha, expected_manifest_sha
    )).unwrap_or_else(|_| fail("cannot write generated pins"));
    println!("cargo:rustc-link-search=native={}", root.display());
    println!("cargo:rustc-link-lib=static=receipt_scan");
    println!("cargo:rustc-link-arg=-Wl,-z,relro,-z,now,-z,noexecstack");
}
