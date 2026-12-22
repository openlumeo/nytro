//! `pyrattle-mcp`: Zero-dependency Model Context Protocol (MCP) JSON-RPC 2.0 server
//! over stdio for autonomous AI-agent verification, spec anti-gaming auditing,
//! CEGIS repair, independent certificate checking, and "No Proof, No Binary" builds.

use std::collections::HashMap;
use std::fs;
use std::io::{self, BufRead, Read, Write};
use std::path::{Component, Path, PathBuf};

use pyrattle_checker::{MAX_CERT_BYTES, MAX_PYVIR_BYTES, verify_certificate};
use pyrattle_cli::audit::{attempt_cegis_repair, audit_python_source, explain_python_source, json_esc};
use pyrattle_cli::{
    CodegenBackend, compile_python_file_with_backend, detect_python_include, detect_runtime_lib,
};

const MAX_RPC_LINE_BYTES: usize = 8 * 1024 * 1024;
const MAX_JSON_DEPTH: usize = 64;

fn main() {
    let stdin = io::stdin();
    let mut reader = stdin.lock();
    let mut stdout = io::stdout();

    loop {
        let mut buf: Vec<u8> = Vec::new();
        let mut limited = reader.by_ref().take((MAX_RPC_LINE_BYTES + 1) as u64);
        match limited.read_until(b'\n', &mut buf) {
            Ok(0) => break,
            Ok(n) if n > MAX_RPC_LINE_BYTES => {
                // Drain remaining bytes of oversized line until '\n' or EOF
                let mut discard = Vec::new();
                while !buf.ends_with(b"\n") {
                    discard.clear();
                    match reader.read_until(b'\n', &mut discard) {
                        Ok(0) | Err(_) => break,
                        Ok(_) => {
                            if discard.ends_with(b"\n") {
                                break;
                            }
                        }
                    }
                }
                let _ = writeln!(
                    stdout,
                    "{{\"jsonrpc\":\"2.0\",\"id\":null,\"error\":{{\"code\":-32600,\"message\":\"Request exceeds maximum line size ({MAX_RPC_LINE_BYTES} bytes)\"}}}}"
                );
                let _ = stdout.flush();
                continue;
            }
            Ok(_) => {}
            Err(_) => break,
        }
        let Ok(line) = String::from_utf8(buf) else {
            let _ = writeln!(
                stdout,
                "{{\"jsonrpc\":\"2.0\",\"id\":null,\"error\":{{\"code\":-32700,\"message\":\"Invalid UTF-8 in JSON-RPC request\"}}}}"
            );
            let _ = stdout.flush();
            continue;
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(reply) = handle_rpc(trimmed) {
            let _ = writeln!(stdout, "{reply}");
            let _ = stdout.flush();
        }
    }
}

fn handle_rpc(raw: &str) -> Option<String> {
    let obj = match parse_json_object(raw) {
        Ok(m) => m,
        Err(()) => {
            return Some(
                "{\"jsonrpc\":\"2.0\",\"id\":null,\"error\":{\"code\":-32700,\"message\":\"Parse error (malformed JSON or nesting depth exceeded)\"}}".into()
            );
        }
    };
    let method = obj.get("method").and_then(|v| v.as_str()).unwrap_or("");
    let id_json = obj.get("id").map(|v| v.to_raw_json());

    // Notifications (no `id`) receive no response per JSON-RPC 2.0
    if id_json.is_none() && method.starts_with("notifications/") {
        return None;
    }
    let id = id_json.unwrap_or_else(|| "null".into());

    match method {
        "initialize" => Some(format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":{{\"protocolVersion\":\"2024-11-05\",\"capabilities\":{{\"tools\":{{}}}},\"serverInfo\":{{\"name\":\"pyrattle-mcp\",\"version\":\"3.0.0\"}}}}}}"
        )),
        "tools/list" => Some(format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":{{\"tools\":[\
             {{\"name\":\"pyrattle_verify\",\"description\":\"Verify a @verified Python module via Tier-0 Flux + independent pyrattle-checker, returning structured JSON counterexamples on failure.\",\"inputSchema\":{{\"type\":\"object\",\"properties\":{{\"module_name\":{{\"type\":\"string\"}},\"source\":{{\"type\":\"string\"}}}},\"required\":[\"module_name\",\"source\"]}}}},\
             {{\"name\":\"pyrattle_audit_spec\",\"description\":\"Run anti-gaming spec audit (non-vacuity, constant-stub rejection, unwritten MutSlice detection, bounds/SIMD coverage).\",\"inputSchema\":{{\"type\":\"object\",\"properties\":{{\"module_name\":{{\"type\":\"string\"}},\"source\":{{\"type\":\"string\"}}}},\"required\":[\"module_name\",\"source\"]}}}},\
             {{\"name\":\"pyrattle_repair\",\"description\":\"Multi-step Counterexample-Guided (CEGIS) repair: diagnose failing @verified Python code with Z3 concrete models, synthesize a sound patch, and re-verify + audit.\",\"inputSchema\":{{\"type\":\"object\",\"properties\":{{\"module_name\":{{\"type\":\"string\"}},\"source\":{{\"type\":\"string\"}}}},\"required\":[\"module_name\",\"source\"]}}}},\
             {{\"name\":\"pyrattle_explain\",\"description\":\"Explain a @verified Python failure with Rust-style caret diagnostics, Z3 concrete counterexample models, 1-line fix-it suggestions, and an optional verified candidate patch.\",\"inputSchema\":{{\"type\":\"object\",\"properties\":{{\"module_name\":{{\"type\":\"string\"}},\"source\":{{\"type\":\"string\"}}}},\"required\":[\"module_name\",\"source\"]}}}},\
             {{\"name\":\"pyrattle_check_cert\",\"description\":\"Run the standalone zero-compiler-trust pyrattle-checker TCB on a .pyrcert + .pyvir pair.\",\"inputSchema\":{{\"type\":\"object\",\"properties\":{{\"cert_path\":{{\"type\":\"string\"}},\"pyvir_path\":{{\"type\":\"string\"}}}},\"required\":[\"cert_path\",\"pyvir_path\"]}}}},\
             {{\"name\":\"pyrattle_build\",\"description\":\"No-Proof-No-Binary builder: verify, anti-gaming audit, check cert, and compile a CPython abi3 .abi3.so native extension (default zero-rustc C11 backend, Apple Silicon Metal GPU backend, or optional rust backend).\",\"inputSchema\":{{\"type\":\"object\",\"properties\":{{\"module_name\":{{\"type\":\"string\"}},\"source\":{{\"type\":\"string\"}},\"out_dir\":{{\"type\":\"string\"}},\"backend\":{{\"type\":\"string\"}},\"runtime_lib\":{{\"type\":\"string\"}},\"python_include\":{{\"type\":\"string\"}}}},\"required\":[\"module_name\",\"source\",\"out_dir\"]}}}}\
             ]}}}}"
        )),
        "tools/call" => {
            let params = obj.get("params").and_then(|v| v.as_obj());
            let tool_name = params
                .and_then(|p| p.get("name"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let args = params
                .and_then(|p| p.get("arguments"))
                .and_then(|v| v.as_obj())
                .cloned()
                .unwrap_or_default();

            let (is_err, payload_json) = dispatch_tool(tool_name, &args);
            Some(format!(
                "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":{{\"content\":[{{\"type\":\"text\",\"text\":\"{}\"}}],\"isError\":{is_err}}}}}",
                json_esc(&payload_json)
            ))
        }
        other => Some(format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"error\":{{\"code\":-32601,\"message\":\"Method not found: {}\"}}}}",
            json_esc(other)
        )),
    }
}

fn is_valid_module_name(name: &str) -> bool {
    if name.is_empty() || name.len() > 64 {
        return false;
    }
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == '_') {
        return false;
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Validate that a path is safe and does not contain traversal attacks.
///
/// A path is considered safe if:
/// 1. It is non-empty
/// 2. It does not contain parent directory components (`..`)
///
/// Absolute paths are intentionally permitted — the trusted caller (the
/// `pyrattle` Python JIT layer, the CLI, and CI) passes absolute `out_dir` /
/// cert / pyvir paths by contract. See the inline note and SECURITY.md.
fn is_safe_path(path: &str) -> bool {
    if path.is_empty() || path.contains('\0') {
        return false;
    }
    let pb = PathBuf::from(path);
    if pb.components().any(|c| matches!(c, Component::ParentDir)) {
        return false;
    }
    // Reject symlinks directly on the target path (blocks relative symlink escapes such as `./link -> /etc/hosts`).
    if let Ok(meta) = fs::symlink_metadata(&pb) {
        if meta.file_type().is_symlink() {
            return false;
        }
    }
    // Also reject any intermediate symlink component under a relative path.
    if pb.is_relative() {
        let mut cur = PathBuf::new();
        for comp in pb.components() {
            cur.push(comp);
            if let Ok(meta) = fs::symlink_metadata(&cur) {
                if meta.file_type().is_symlink() {
                    return false;
                }
            }
        }
    }
    true
}

fn read_bounded_utf8(path: &str, max_bytes: usize) -> Result<String, String> {
    let p = Path::new(path);
    let meta = fs::symlink_metadata(p).map_err(|_| format!("cannot stat {path}"))?;
    if meta.file_type().is_symlink() {
        return Err(format!("symlink path denied: {path}"));
    }
    if !meta.is_file() {
        return Err(format!("not a regular file: {path}"));
    }
    if meta.len() > max_bytes as u64 {
        return Err(format!("file exceeds maximum size ({max_bytes} bytes): {path}"));
    }
    let mut f = fs::File::open(p).map_err(|_| format!("cannot open {path}"))?;
    let mut bytes = Vec::with_capacity(meta.len() as usize);
    std::io::Read::by_ref(&mut f)
        .take((max_bytes + 1) as u64)
        .read_to_end(&mut bytes)
        .map_err(|_| format!("cannot read {path}"))?;
    if bytes.len() > max_bytes {
        return Err(format!("file exceeds maximum size ({max_bytes} bytes): {path}"));
    }
    String::from_utf8(bytes).map_err(|_| format!("file is not valid UTF-8: {path}"))
}

fn dispatch_tool(name: &str, args: &HashMap<String, JsonVal>) -> (bool, String) {
    let get_s = |k: &str| args.get(k).and_then(|v| v.as_str()).unwrap_or("");
    match name {
        "pyrattle_verify" => {
            let mod_name = get_s("module_name");
            if !is_valid_module_name(mod_name) {
                return (
                    true,
                    format!(
                        "{{\"status\":\"INVALID_MODULE_NAME\",\"message\":\"invalid module_name `{}`: must match ^[A-Za-z_][A-Za-z0-9_]{{0,63}}$\"}}",
                        json_esc(mod_name)
                    ),
                );
            }
            let src = get_s("source");
            match pyrattle_cli::frontend::parse_python_module(mod_name, src) {
                Err(e) => (
                    true,
                    format!("{{\"status\":\"PARSE_FAIL\",\"message\":\"{}\"}}", json_esc(&e.to_string())),
                ),
                Ok(m) => match pyrattle_cli::verifier::verify_module(&m) {
                    Ok(v) => (
                        false,
                        format!(
                            "{{\"status\":\"PASS\",\"module\":\"{}\",\"pyvir_sha256\":\"{}\",\"obligations\":{},\"simd_loops\":{}}}",
                            json_esc(mod_name),
                            v.pyvir_sha256,
                            v.total_obligations,
                            v.simd_reducible_loops.len()
                        ),
                    ),
                    Err(e) => (true, e.to_json()),
                },
            }
        }
        "pyrattle_audit_spec" => {
            let mod_name = get_s("module_name");
            if !is_valid_module_name(mod_name) {
                return (
                    true,
                    format!(
                        "{{\"status\":\"INVALID_MODULE_NAME\",\"message\":\"invalid module_name `{}`: must match ^[A-Za-z_][A-Za-z0-9_]{{0,63}}$\"}}",
                        json_esc(mod_name)
                    ),
                );
            }
            let rep = audit_python_source(mod_name, get_s("source"));
            (rep.status != "PASS", rep.to_json())
        }
        "pyrattle_repair" => {
            let mod_name = get_s("module_name");
            if !is_valid_module_name(mod_name) {
                return (
                    true,
                    format!(
                        "{{\"status\":\"INVALID_MODULE_NAME\",\"message\":\"invalid module_name `{}`: must match ^[A-Za-z_][A-Za-z0-9_]{{0,63}}$\"}}",
                        json_esc(mod_name)
                    ),
                );
            }
            let rep = attempt_cegis_repair(mod_name, get_s("source"));
            (!rep.repaired, rep.to_json())
        }
        "pyrattle_explain" => {
            let mod_name = get_s("module_name");
            if !is_valid_module_name(mod_name) {
                return (
                    true,
                    format!(
                        "{{\"status\":\"INVALID_MODULE_NAME\",\"message\":\"invalid module_name `{}`: must match ^[A-Za-z_][A-Za-z0-9_]{{0,63}}$\"}}",
                        json_esc(mod_name)
                    ),
                );
            }
            let payload = explain_python_source(mod_name, get_s("source"));
            let is_err = !payload.starts_with("{\"status\":\"PASS\"");
            (is_err, payload)
        }
        "pyrattle_check_cert" => {
            let cert_p = get_s("cert_path");
            let pyvir_p = get_s("pyvir_path");

            // SECURITY: Validate cert_path to prevent path traversal
            if !is_safe_path(cert_p) {
                return (
                    true,
                    format!(
                        "{{\"status\":\"ERROR\",\"message\":\"invalid cert_path: path traversal or unsafe path denied\"}}",
                    ),
                );
            }

            // SECURITY: Validate pyvir_path to prevent path traversal
            if !is_safe_path(pyvir_p) {
                return (
                    true,
                    format!(
                        "{{\"status\":\"ERROR\",\"message\":\"invalid pyvir_path: path traversal or unsafe path denied\"}}",
                    ),
                );
            }

            let cert_t = match read_bounded_utf8(cert_p, MAX_CERT_BYTES) {
                Ok(s) => s,
                Err(msg) => {
                    return (
                        true,
                        format!("{{\"status\":\"ERROR\",\"message\":\"{}\"}}", json_esc(&msg)),
                    );
                }
            };
            let pyvir_t = match read_bounded_utf8(pyvir_p, MAX_PYVIR_BYTES) {
                Ok(s) => s,
                Err(msg) => {
                    return (
                        true,
                        format!("{{\"status\":\"ERROR\",\"message\":\"{}\"}}", json_esc(&msg)),
                    );
                }
            };
            match verify_certificate(&cert_t, Some(&pyvir_t)) {
                Ok(r) => (
                    false,
                    format!(
                        "{{\"status\":\"VERIFIED_OK\",\"module\":\"{}\",\"functions\":{},\"obligations\":{},\"pyvir_sha256\":\"{}\",\"pyvir_bound\":{},\"completeness_audited\":{},\"witnesses_bound\":{}}}",
                        json_esc(&r.module_name),
                        r.functions_checked,
                        r.obligations_checked,
                        r.pyvir_sha256,
                        r.pyvir_binding_verified,
                        r.completeness_audited,
                        r.semantic_witnesses_bound
                    ),
                ),
                Err(e) => (
                    true,
                    format!("{{\"status\":\"REJECTED\",\"message\":\"{}\"}}", json_esc(&e.to_string())),
                ),
            }
        }
        "pyrattle_build" => {
            let mod_name = get_s("module_name");
            if !is_valid_module_name(mod_name) {
                return (
                    true,
                    format!(
                        "{{\"status\":\"INVALID_MODULE_NAME\",\"message\":\"invalid module_name `{}`: must match ^[A-Za-z_][A-Za-z0-9_]{{0,63}}$\"}}",
                        json_esc(mod_name)
                    ),
                );
            }
            let src = get_s("source");
            let out_dir_str = get_s("out_dir");

            // SECURITY: Validate out_dir to prevent path traversal
            if !is_safe_path(out_dir_str) {
                return (
                    true,
                    format!(
                        "{{\"status\":\"ERROR\",\"message\":\"invalid out_dir: path traversal or unsafe path denied\"}}",
                    ),
                );
            }

            let out_dir = PathBuf::from(out_dir_str);
            let allow_custom_tc = std::env::var("PYRATTLE_MCP_ALLOW_CUSTOM_TOOLCHAIN")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false);
            let rt_str = get_s("runtime_lib");
            let runtime_lib = if rt_str.is_empty() {
                detect_runtime_lib()
            } else {
                if !allow_custom_tc || !is_safe_path(rt_str) || rt_str.starts_with('-') {
                    return (
                        true,
                        "{\"status\":\"SECURITY_DENIED\",\"message\":\"custom runtime_lib override denied by MCP policy (set PYRATTLE_MCP_ALLOW_CUSTOM_TOOLCHAIN=1 to opt in)\"}".into(),
                    );
                }
                PathBuf::from(rt_str)
            };
            let py_inc_str = get_s("python_include");
            let py_inc = if py_inc_str.is_empty() {
                detect_python_include()
            } else {
                if !allow_custom_tc || !is_safe_path(py_inc_str) || py_inc_str.starts_with('-') {
                    return (
                        true,
                        "{\"status\":\"SECURITY_DENIED\",\"message\":\"custom python_include override denied by MCP policy (set PYRATTLE_MCP_ALLOW_CUSTOM_TOOLCHAIN=1 to opt in)\"}".into(),
                    );
                }
                PathBuf::from(py_inc_str)
            };

            let backend_str = get_s("backend");
            let backend = if backend_str.is_empty() {
                CodegenBackend::default_from_env()
            } else {
                match CodegenBackend::from_name(backend_str) {
                    Ok(b) => b,
                    Err(e) => {
                        return (true, format!("{{\"status\":\"INVALID_BACKEND\",\"message\":\"{}\"}}", json_esc(&e)));
                    }
                }
            };

            // Gate 1: Enforce Anti-Gaming Audit BEFORE emitting any binary ("No Proof, No Binary")!
            let audit = audit_python_source(mod_name, src);
            if audit.status != "PASS" {
                return (true, audit.to_json());
            }

            let _ = fs::create_dir_all(&out_dir);
            let py_tmp = out_dir.join(format!("{mod_name}.py"));
            if let Err(e) = fs::write(&py_tmp, src) {
                return (true, format!("{{\"status\":\"IO_ERROR\",\"message\":\"{}\"}}", json_esc(&e.to_string())));
            }
            match compile_python_file_with_backend(&py_tmp, &out_dir, &runtime_lib, &py_inc, false, backend) {
                Ok(rep) => (
                    false,
                    format!(
                        "{{\"status\":\"BUILT\",\"module\":\"{}\",\"backend\":\"{}\",\"pyvir_sha256\":\"{}\",\"obligations\":{},\"simd_loops\":{},\"so_path\":\"{}\",\"cert_path\":\"{}\",\"pyvir_path\":\"{}\",\"smt2_path\":\"{}\"}}",
                        json_esc(&rep.module_name),
                        rep.backend.as_str(),
                        rep.pyvir_sha256,
                        rep.obligations_verified,
                        rep.simd_loops_certified,
                        json_esc(&rep.so_path.display().to_string()),
                        json_esc(&rep.cert_path.display().to_string()),
                        json_esc(&rep.pyvir_path.display().to_string()),
                        json_esc(&rep.smt2_path.display().to_string()),
                    ),
                ),
                Err(e) => (
                    true,
                    format!("{{\"status\":\"BUILD_FAIL\",\"message\":\"{}\"}}", json_esc(&e)),
                ),
            }
        }
        other => (
            true,
            format!("{{\"status\":\"UNKNOWN_TOOL\",\"message\":\"unknown tool {}\"}}", json_esc(other)),
        ),
    }
}

// --- Tiny zero-dependency JSON parser for MCP JSON-RPC 2.0 ---

#[derive(Clone, Debug)]
enum JsonVal {
    Null,
    Bool(bool),
    Num(String),
    Str(String),
    Arr,
    Obj(HashMap<String, JsonVal>),
}

impl JsonVal {
    fn as_str(&self) -> Option<&str> {
        match self {
            JsonVal::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_obj(&self) -> Option<&HashMap<String, JsonVal>> {
        match self {
            JsonVal::Obj(m) => Some(m),
            _ => None,
        }
    }

    fn to_raw_json(&self) -> String {
        match self {
            JsonVal::Null => "null".into(),
            JsonVal::Bool(b) => b.to_string(),
            JsonVal::Num(n) => n.clone(),
            JsonVal::Str(s) => format!("\"{}\"", json_esc(s)),
            JsonVal::Arr => "[]".into(),
            JsonVal::Obj(_) => "{}".into(),
        }
    }
}

fn parse_json_object(input: &str) -> Result<HashMap<String, JsonVal>, ()> {
    let mut p = JsonParser {
        b: input.as_bytes(),
        i: 0,
        depth: 0,
    };
    let val = p.parse_val()?;
    p.skip_ws();
    if p.i != p.b.len() {
        return Err(());
    }
    match val {
        JsonVal::Obj(m) => Ok(m),
        _ => Err(()),
    }
}

struct JsonParser<'a> {
    b: &'a [u8],
    i: usize,
    depth: usize,
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while self.i < self.b.len() && self.b[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }

    fn parse_val(&mut self) -> Result<JsonVal, ()> {
        if self.depth >= MAX_JSON_DEPTH {
            return Err(());
        }
        self.skip_ws();
        let &ch = self.b.get(self.i).ok_or(())?;
        match ch {
            b'{' => {
                self.depth += 1;
                let res = self.parse_obj();
                self.depth -= 1;
                res
            }
            b'[' => {
                self.depth += 1;
                let res = self.parse_arr();
                self.depth -= 1;
                res
            }
            b'"' => Ok(JsonVal::Str(self.parse_str()?)),
            b't' => {
                if self.b[self.i..].starts_with(b"true") {
                    self.i += 4;
                    Ok(JsonVal::Bool(true))
                } else {
                    Err(())
                }
            }
            b'f' => {
                if self.b[self.i..].starts_with(b"false") {
                    self.i += 5;
                    Ok(JsonVal::Bool(false))
                } else {
                    Err(())
                }
            }
            b'n' => {
                if self.b[self.i..].starts_with(b"null") {
                    self.i += 4;
                    Ok(JsonVal::Null)
                } else {
                    Err(())
                }
            }
            b'-' | b'0'..=b'9' => self.parse_num(),
            _ => Err(()),
        }
    }

    fn parse_num(&mut self) -> Result<JsonVal, ()> {
        let start = self.i;
        if self.b.get(self.i) == Some(&b'-') {
            self.i += 1;
        }
        match self.b.get(self.i) {
            Some(&b'0') => self.i += 1,
            Some(b'1'..=b'9') => {
                while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                    self.i += 1;
                }
            }
            _ => return Err(()),
        }
        if self.b.get(self.i) == Some(&b'.') {
            self.i += 1;
            let frac_start = self.i;
            while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                self.i += 1;
            }
            if self.i == frac_start {
                return Err(());
            }
        }
        if matches!(self.b.get(self.i), Some(b'e' | b'E')) {
            self.i += 1;
            if matches!(self.b.get(self.i), Some(b'+' | b'-')) {
                self.i += 1;
            }
            let exp_start = self.i;
            while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                self.i += 1;
            }
            if self.i == exp_start {
                return Err(());
            }
        }
        let s = std::str::from_utf8(&self.b[start..self.i]).map_err(|_| ())?;
        Ok(JsonVal::Num(s.to_string()))
    }

    fn parse_obj(&mut self) -> Result<JsonVal, ()> {
        self.i += 1; // '{'
        let mut map = HashMap::new();
        loop {
            self.skip_ws();
            if self.b.get(self.i) == Some(&b'}') {
                self.i += 1;
                return Ok(JsonVal::Obj(map));
            }
            let key = self.parse_str()?;
            self.skip_ws();
            if self.b.get(self.i) != Some(&b':') {
                return Err(());
            }
            self.i += 1;
            let val = self.parse_val()?;
            map.insert(key, val);
            self.skip_ws();
            match self.b.get(self.i) {
                Some(&b',') => self.i += 1,
                Some(&b'}') => {
                    self.i += 1;
                    return Ok(JsonVal::Obj(map));
                }
                _ => return Err(()),
            }
        }
    }

    fn parse_arr(&mut self) -> Result<JsonVal, ()> {
        self.i += 1; // '['
        loop {
            self.skip_ws();
            if self.b.get(self.i) == Some(&b']') {
                self.i += 1;
                return Ok(JsonVal::Arr);
            }
            let _ = self.parse_val()?;
            self.skip_ws();
            match self.b.get(self.i) {
                Some(&b',') => self.i += 1,
                Some(&b']') => {
                    self.i += 1;
                    return Ok(JsonVal::Arr);
                }
                _ => return Err(()),
            }
        }
    }

    fn parse_str(&mut self) -> Result<String, ()> {
        self.skip_ws();
        if self.b.get(self.i) != Some(&b'"') {
            return Err(());
        }
        self.i += 1;
        let mut raw_bytes: Vec<u8> = Vec::new();
        while self.i < self.b.len() {
            let ch = self.b[self.i];
            self.i += 1;
            if ch == b'"' {
                return String::from_utf8(raw_bytes).map_err(|_| ());
            }
            if ch == b'\\' {
                let esc = *self.b.get(self.i).ok_or(())?;
                self.i += 1;
                match esc {
                    b'"' => raw_bytes.push(b'"'),
                    b'\\' => raw_bytes.push(b'\\'),
                    b'/' => raw_bytes.push(b'/'),
                    b'b' => raw_bytes.push(0x08),
                    b'f' => raw_bytes.push(0x0C),
                    b'n' => raw_bytes.push(b'\n'),
                    b'r' => raw_bytes.push(b'\r'),
                    b't' => raw_bytes.push(b'\t'),
                    b'u' => {
                        if self.i + 4 > self.b.len() {
                            return Err(());
                        }
                        let hex = std::str::from_utf8(&self.b[self.i..self.i + 4]).map_err(|_| ())?;
                        let code = u32::from_str_radix(hex, 16).map_err(|_| ())?;
                        self.i += 4;
                        let c = char::from_u32(code).ok_or(())?;
                        let mut enc = [0u8; 4];
                        raw_bytes.extend_from_slice(c.encode_utf8(&mut enc).as_bytes());
                    }
                    _ => return Err(()),
                }
            } else {
                raw_bytes.push(ch);
            }
        }
        Err(())
    }
}
