//! Built-in Zero-Dependency Language Server Protocol (`pyrattle lsp`) Server.
//!
//! Speaks standard LSP 3.17 (`Content-Length` framed JSON-RPC 2.0 over stdio) to bring
//! real-time formal verification directly into VS Code, Cursor, Neovim, Helix, and Emacs:
//!   - `textDocument/publishDiagnostics`: live Z3 `(get-model)` concrete counterexamples & fix-its
//!   - `textDocument/hover`: TCB-certified proof badges (`PyVIR` SHA-256, obligations, SIMD loops)
//!   - `textDocument/codeLens`: inline verification status above every `@verified` function
//!   - `textDocument/codeAction`: 1-click CEGIS Quick Fix (`WorkspaceEdit`) gated by `pyrattle-check`

use std::collections::HashMap;
use std::io::{self, BufRead, BufReader, Write};

use pyrattle_checker::verify_certificate;

use crate::audit::{attempt_cegis_repair, json_esc};
use crate::frontend::parse_python_module;
use crate::verifier::{VerifyError, verify_module};

const LSP_VERSION: &str = "2.10.0";

#[derive(Clone, Debug)]
struct FnRange {
    name: String,
    start_line_0: usize, // 0-based line of `def ...` (or `@verified` above it)
    end_line_0: usize,
}

#[derive(Clone, Debug)]
struct DocAnalysis {
    has_verified: bool,
    verified_ok: bool,
    tcb_bound: bool,
    pyvir_sha256: Option<String>,
    obligations: usize,
    simd_loops: usize,
    functions: Vec<FnRange>,
    parse_error: Option<(usize, String)>, // (1-based line, message)
    verify_error: Option<VerifyError>,
    quickfix_title: Option<String>,
    quickfix_source: Option<String>,
}

#[derive(Clone, Debug)]
struct DocState {
    text: String,
    analysis: DocAnalysis,
}

/// Main stdio loop for `pyrattle lsp`.
pub fn run_lsp_stdio() -> i32 {
    let stdin = io::stdin();
    let mut reader = BufReader::new(stdin.lock());
    let mut stdout = io::stdout();
    let mut docs: HashMap<String, DocState> = HashMap::new();
    let mut shutdown_requested = false;

    loop {
        let Some(body) = read_lsp_frame(&mut reader) else {
            break;
        };
        let Ok(msg) = parse_json_object(&body) else {
            continue;
        };
        let method = msg.get("method").and_then(|v| v.as_str()).unwrap_or("");
        let id_raw = msg.get("id").map(|v| v.to_raw_json());
        let params = msg.get("params").and_then(|v| v.as_obj());

        match method {
            "initialize" => {
                let id = id_raw.unwrap_or_else(|| "null".to_string());
                let resp = format!(
                    "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":{{\
                     \"capabilities\":{{\
                       \"textDocumentSync\":1,\
                       \"hoverProvider\":true,\
                       \"codeActionProvider\":{{\"codeActionKinds\":[\"quickfix\"]}},\
                       \"codeLensProvider\":{{\"resolveProvider\":false}}\
                     }},\
                     \"serverInfo\":{{\"name\":\"pyrattle-lsp\",\"version\":\"{LSP_VERSION}\"}}\
                     }}}}"
                );
                write_lsp_frame(&mut stdout, &resp);
            }
            "initialized" => {}
            "shutdown" => {
                shutdown_requested = true;
                let id = id_raw.unwrap_or_else(|| "null".to_string());
                let resp = format!("{{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":null}}");
                write_lsp_frame(&mut stdout, &resp);
            }
            "exit" => {
                return if shutdown_requested { 0 } else { 1 };
            }
            "textDocument/didOpen" => {
                if let Some(td) = params.and_then(|p| p.get("textDocument")).and_then(|v| v.as_obj()) {
                    if let (Some(uri), Some(text)) = (
                        td.get("uri").and_then(|v| v.as_str()),
                        td.get("text").and_then(|v| v.as_str()),
                    ) {
                        let analysis = analyze_document(uri, text);
                        let diag_notif = build_diagnostics_notification(uri, text, &analysis);
                        docs.insert(
                            uri.to_string(),
                            DocState {
                                text: text.to_string(),
                                analysis,
                            },
                        );
                        write_lsp_frame(&mut stdout, &diag_notif);
                    }
                }
            }
            "textDocument/didChange" => {
                if let Some(p) = params {
                    let uri = p
                        .get("textDocument")
                        .and_then(|v| v.as_obj())
                        .and_then(|td| td.get("uri"))
                        .and_then(|v| v.as_str());
                    let new_text = p
                        .get("contentChanges")
                        .and_then(|v| v.as_arr())
                        .and_then(|arr| arr.last())
                        .and_then(|c| c.as_obj())
                        .and_then(|c| c.get("text"))
                        .and_then(|v| v.as_str());
                    if let (Some(uri), Some(text)) = (uri, new_text) {
                        let analysis = analyze_document(uri, text);
                        let diag_notif = build_diagnostics_notification(uri, text, &analysis);
                        docs.insert(
                            uri.to_string(),
                            DocState {
                                text: text.to_string(),
                                analysis,
                            },
                        );
                        write_lsp_frame(&mut stdout, &diag_notif);
                    }
                }
            }
            "textDocument/didSave" => {
                if let Some(p) = params {
                    let uri = p
                        .get("textDocument")
                        .and_then(|v| v.as_obj())
                        .and_then(|td| td.get("uri"))
                        .and_then(|v| v.as_str());
                    if let Some(uri) = uri {
                        let text_opt = p
                            .get("text")
                            .and_then(|v| v.as_str())
                            .map(|s| s.to_string())
                            .or_else(|| docs.get(uri).map(|d| d.text.clone()));
                        if let Some(text) = text_opt {
                            let analysis = analyze_document(uri, &text);
                            let diag_notif = build_diagnostics_notification(uri, &text, &analysis);
                            docs.insert(uri.to_string(), DocState { text, analysis });
                            write_lsp_frame(&mut stdout, &diag_notif);
                        }
                    }
                }
            }
            "textDocument/didClose" => {
                if let Some(uri) = params
                    .and_then(|p| p.get("textDocument"))
                    .and_then(|v| v.as_obj())
                    .and_then(|td| td.get("uri"))
                    .and_then(|v| v.as_str())
                {
                    docs.remove(uri);
                    let clear = format!(
                        "{{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/publishDiagnostics\",\"params\":{{\"uri\":\"{}\",\"diagnostics\":[]}}}}",
                        json_esc(uri)
                    );
                    write_lsp_frame(&mut stdout, &clear);
                }
            }
            "textDocument/hover" => {
                let id = id_raw.unwrap_or_else(|| "null".to_string());
                let result = params
                    .and_then(|p| handle_hover(p, &docs))
                    .unwrap_or_else(|| "null".to_string());
                let resp = format!("{{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":{result}}}");
                write_lsp_frame(&mut stdout, &resp);
            }
            "textDocument/codeLens" => {
                let id = id_raw.unwrap_or_else(|| "null".to_string());
                let result = params
                    .and_then(|p| handle_code_lens(p, &docs))
                    .unwrap_or_else(|| "[]".to_string());
                let resp = format!("{{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":{result}}}");
                write_lsp_frame(&mut stdout, &resp);
            }
            "textDocument/codeAction" => {
                let id = id_raw.unwrap_or_else(|| "null".to_string());
                let result = params
                    .and_then(|p| handle_code_action(p, &docs))
                    .unwrap_or_else(|| "[]".to_string());
                let resp = format!("{{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":{result}}}");
                write_lsp_frame(&mut stdout, &resp);
            }
            _ => {
                if let Some(id) = id_raw {
                    let resp = format!(
                        "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"error\":{{\"code\":-32601,\"message\":\"Method not found: {}\"}}}}",
                        json_esc(method)
                    );
                    write_lsp_frame(&mut stdout, &resp);
                }
            }
        }
    }
    0
}

fn module_name_from_uri(uri: &str) -> String {
    let base = uri.rsplit('/').next().unwrap_or("module");
    let stem = base.strip_suffix(".py").unwrap_or(base);
    let mut clean: String = stem
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
        .collect();
    if clean.is_empty() || clean.as_bytes()[0].is_ascii_digit() {
        clean.insert(0, '_');
    }
    clean.truncate(64);
    clean
}

fn collect_verified_fn_ranges(src: &str) -> Vec<FnRange> {
    let lines: Vec<&str> = src.lines().collect();
    let mut ranges = Vec::new();
    let mut pending_verified_line: Option<usize> = None;

    for (idx, line) in lines.iter().enumerate() {
        let trimmed = line.trim();
        if trimmed.starts_with("@verified") {
            pending_verified_line = Some(idx);
            continue;
        }
        if let Some(dec_line) = pending_verified_line {
            if trimmed.starts_with("def ") {
                let rest = trimmed.trim_start_matches("def ").trim();
                let name = rest
                    .split('(')
                    .next()
                    .unwrap_or("fn")
                    .trim()
                    .to_string();
                let mut end = idx;
                for (j, next_l) in lines.iter().enumerate().skip(idx + 1) {
                    let t = next_l.trim();
                    if t.is_empty() {
                        continue;
                    }
                    if !next_l.starts_with(' ') && !next_l.starts_with('\t') {
                        break;
                    }
                    end = j;
                }
                ranges.push(FnRange {
                    name,
                    start_line_0: dec_line,
                    end_line_0: end,
                });
                pending_verified_line = None;
            } else if !trimmed.starts_with('@') && !trimmed.is_empty() && !trimmed.starts_with('#') {
                pending_verified_line = None;
            }
        }
    }
    ranges
}

fn analyze_document(uri: &str, src: &str) -> DocAnalysis {
    let functions = collect_verified_fn_ranges(src);
    if functions.is_empty() {
        return DocAnalysis {
            has_verified: false,
            verified_ok: true,
            tcb_bound: false,
            pyvir_sha256: None,
            obligations: 0,
            simd_loops: 0,
            functions,
            parse_error: None,
            verify_error: None,
            quickfix_title: None,
            quickfix_source: None,
        };
    }

    let mod_name = module_name_from_uri(uri);
    let module = match parse_python_module(&mod_name, src) {
        Ok(m) => m,
        Err(e) => {
            let msg = e.to_string();
            let line_1 = extract_line_number(&msg).unwrap_or(1);
            return DocAnalysis {
                has_verified: true,
                verified_ok: false,
                tcb_bound: false,
                pyvir_sha256: None,
                obligations: 0,
                simd_loops: 0,
                functions,
                parse_error: Some((line_1, msg)),
                verify_error: None,
                quickfix_title: None,
                quickfix_source: None,
            };
        }
    };

    match verify_module(&module) {
        Ok(v) => {
            let tcb_ok = verify_certificate(&v.pyrcert_text, Some(&v.pyvir_text)).is_ok();
            DocAnalysis {
                has_verified: true,
                verified_ok: tcb_ok,
                tcb_bound: tcb_ok,
                pyvir_sha256: Some(v.pyvir_sha256),
                obligations: v.total_obligations,
                simd_loops: v.simd_reducible_loops.len(),
                functions,
                parse_error: if tcb_ok {
                    None
                } else {
                    Some((1, "independent pyrattle-check TCB rejected certificate".into()))
                },
                verify_error: None,
                quickfix_title: None,
                quickfix_source: None,
            }
        }
        Err(err) => {
            // Pre-compute verified CEGIS repair candidate for 1-click Quick Fix!
            let repair = attempt_cegis_repair(&mod_name, src);
            let (qf_title, qf_src) = if repair.repaired {
                if let Some(patched) = repair.patched_source {
                    // Gate Quick Fix on independent `pyrattle-check`!
                    let tcb_certified = parse_python_module(&mod_name, &patched)
                        .ok()
                        .and_then(|pm| verify_module(&pm).ok())
                        .map(|pv| verify_certificate(&pv.pyrcert_text, Some(&pv.pyvir_text)).is_ok())
                        .unwrap_or(false);
                    if tcb_certified {
                        let title = format!(
                            "PyRattle Quick Fix: {} ({})",
                            repair.explanation, repair.strategy
                        );
                        (Some(title), Some(patched))
                    } else {
                        (None, None)
                    }
                } else {
                    (None, None)
                }
            } else {
                (None, None)
            };

            DocAnalysis {
                has_verified: true,
                verified_ok: false,
                tcb_bound: false,
                pyvir_sha256: None,
                obligations: 0,
                simd_loops: 0,
                functions,
                parse_error: None,
                verify_error: Some(err),
                quickfix_title: qf_title,
                quickfix_source: qf_src,
            }
        }
    }
}

fn extract_line_number(msg: &str) -> Option<usize> {
    if let Some(idx) = msg.find("line ") {
        let rest = &msg[idx + 5..];
        let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        if let Ok(n) = digits.parse::<usize>() {
            if n > 0 {
                return Some(n);
            }
        }
    }
    None
}

fn line_len_chars(src: &str, line_0: usize) -> usize {
    src.lines().nth(line_0).map(|l| l.chars().count()).unwrap_or(0)
}

fn build_diagnostics_notification(uri: &str, src: &str, analysis: &DocAnalysis) -> String {
    if !analysis.has_verified || analysis.verified_ok {
        return format!(
            "{{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/publishDiagnostics\",\"params\":{{\"uri\":\"{}\",\"diagnostics\":[]}}}}",
            json_esc(uri)
        );
    }

    let diag_json = if let Some(err) = &analysis.verify_error {
        let line_0 = err.span.line.saturating_sub(1);
        let col_0 = err.span.col.saturating_sub(1);
        let end_col = line_len_chars(src, line_0).max(col_0 + 1);
        let mut full_msg = err.message.clone();
        if let Some(model) = err.z3_model.as_ref().filter(|m| !m.is_empty()) {
            let pairs: Vec<String> = model
                .iter()
                .map(|(k, v)| format!("{k} = {v}"))
                .collect();
            full_msg.push_str(&format!("\n  counterexample (z3): {}", pairs.join(", ")));
        } else if let Some(ce) = &err.counterexample {
            full_msg.push_str(&format!("\n  counterexample: {ce}"));
        }
        if let Some(sug) = &err.suggestion {
            full_msg.push_str(&format!("\n  help: {sug}"));
        }
        format!(
            "{{\"range\":{{\"start\":{{\"line\":{line_0},\"character\":{col_0}}},\"end\":{{\"line\":{line_0},\"character\":{end_col}}}}},\
              \"severity\":1,\"code\":\"{}\",\"source\":\"pyrattle\",\"message\":\"{}\"}}",
            json_esc(err.code),
            json_esc(&full_msg)
        )
    } else if let Some((line_1, msg)) = &analysis.parse_error {
        let line_0 = line_1.saturating_sub(1);
        let end_col = line_len_chars(src, line_0).max(1);
        format!(
            "{{\"range\":{{\"start\":{{\"line\":{line_0},\"character\":0}},\"end\":{{\"line\":{line_0},\"character\":{end_col}}}}},\
              \"severity\":1,\"code\":\"PARSE_ERROR\",\"source\":\"pyrattle\",\"message\":\"{}\"}}",
            json_esc(msg)
        )
    } else {
        return format!(
            "{{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/publishDiagnostics\",\"params\":{{\"uri\":\"{}\",\"diagnostics\":[]}}}}",
            json_esc(uri)
        );
    };

    format!(
        "{{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/publishDiagnostics\",\"params\":{{\"uri\":\"{}\",\"diagnostics\":[{diag_json}]}}}}",
        json_esc(uri)
    )
}

fn handle_hover(params: &HashMap<String, JsonVal>, docs: &HashMap<String, DocState>) -> Option<String> {
    let uri = params
        .get("textDocument")
        .and_then(|v| v.as_obj())
        .and_then(|td| td.get("uri"))
        .and_then(|v| v.as_str())?;
    let line_0 = params
        .get("position")
        .and_then(|v| v.as_obj())
        .and_then(|pos| pos.get("line"))
        .and_then(|v| v.as_u64())? as usize;

    let doc = docs.get(uri)?;
    if !doc.analysis.has_verified {
        return None;
    }

    let hit_fn = doc
        .analysis
        .functions
        .iter()
        .find(|f| line_0 >= f.start_line_0 && line_0 <= f.end_line_0)?;

    let md = if doc.analysis.verified_ok {
        let sha = doc.analysis.pyvir_sha256.as_deref().unwrap_or("");
        let short_sha = if sha.len() >= 16 { &sha[..16] } else { sha };
        format!(
            "### ✓ PyRattle Verified — `{}`\n\n\
             - **Obligations proved:** `{}`\n\
             - **Independent TCB (`pyrattle-check`):** `witnesses_bound={}`\n\
             - **Frozen `PyVIR` SHA-256:** `{}...`\n\
             - **Certified SIMD loops:** `{}`",
            hit_fn.name,
            doc.analysis.obligations,
            doc.analysis.tcb_bound,
            short_sha,
            doc.analysis.simd_loops
        )
    } else if let Some(err) = &doc.analysis.verify_error {
        let mut s = format!(
            "### ✗ PyRattle Verification Failed — `{}`\n\n- **Code:** `{}`\n- **Message:** {}",
            err.function, err.code, err.message
        );
        if let Some(model) = err.z3_model.as_ref().filter(|m| !m.is_empty()) {
            let pairs: Vec<String> = model
                .iter()
                .map(|(k, v)| format!("{k} = {v}"))
                .collect();
            s.push_str(&format!("\n- **Z3 Concrete Counterexample:** `{}`", pairs.join(", ")));
        } else if let Some(ce) = &err.counterexample {
            s.push_str(&format!("\n- **Counterexample:** `{ce}`"));
        }
        if let Some(sug) = &err.suggestion {
            s.push_str(&format!("\n- **Suggested Fix:** {sug}"));
        }
        if doc.analysis.quickfix_source.is_some() {
            s.push_str("\n- **Quick Fix:** 1-click verified CEGIS patch available (`Code Action`)");
        }
        s
    } else if let Some((_, msg)) = &doc.analysis.parse_error {
        format!("### ✗ PyRattle Parse Error — `{}`\n\n{}", hit_fn.name, msg)
    } else {
        return None;
    };

    Some(format!(
        "{{\"contents\":{{\"kind\":\"markdown\",\"value\":\"{}\"}}}}",
        json_esc(&md)
    ))
}

fn handle_code_lens(params: &HashMap<String, JsonVal>, docs: &HashMap<String, DocState>) -> Option<String> {
    let uri = params
        .get("textDocument")
        .and_then(|v| v.as_obj())
        .and_then(|td| td.get("uri"))
        .and_then(|v| v.as_str())?;
    let doc = docs.get(uri)?;
    if !doc.analysis.has_verified {
        return Some("[]".to_string());
    }

    let mut lenses = Vec::new();
    for f in &doc.analysis.functions {
        let title = if doc.analysis.verified_ok {
            let sha = doc.analysis.pyvir_sha256.as_deref().unwrap_or("");
            let short_sha = if sha.len() >= 10 { &sha[..10] } else { sha };
            format!(
                "✓ PyRattle Verified · {} obligations · TCB bound ({short_sha}..)",
                doc.analysis.obligations
            )
        } else if let Some(err) = &doc.analysis.verify_error {
            if err.function == f.name {
                let qf = if doc.analysis.quickfix_source.is_some() {
                    " · Quick Fix available"
                } else {
                    ""
                };
                format!("✗ PyRattle [{}]{qf}", err.code)
            } else {
                format!("⋯ PyRattle pending fix in `{}`", err.function)
            }
        } else {
            "✗ PyRattle Parse Error".to_string()
        };

        lenses.push(format!(
            "{{\"range\":{{\"start\":{{\"line\":{},\"character\":0}},\"end\":{{\"line\":{},\"character\":0}}}},\
              \"command\":{{\"title\":\"{}\",\"command\":\"pyrattle.noop\"}}}}",
            f.start_line_0,
            f.start_line_0,
            json_esc(&title)
        ));
    }

    Some(format!("[{}]", lenses.join(",")))
}

fn handle_code_action(params: &HashMap<String, JsonVal>, docs: &HashMap<String, DocState>) -> Option<String> {
    let uri = params
        .get("textDocument")
        .and_then(|v| v.as_obj())
        .and_then(|td| td.get("uri"))
        .and_then(|v| v.as_str())?;
    let doc = docs.get(uri)?;
    let (Some(title), Some(patched)) = (&doc.analysis.quickfix_title, &doc.analysis.quickfix_source) else {
        return Some("[]".to_string());
    };

    let end_line = doc.text.lines().count();
    let action = format!(
        "{{\"title\":\"{}\",\
          \"kind\":\"quickfix\",\
          \"isPreferred\":true,\
          \"edit\":{{\"changes\":{{\"{}\":[{{\
            \"range\":{{\"start\":{{\"line\":0,\"character\":0}},\"end\":{{\"line\":{end_line},\"character\":0}}}},\
            \"newText\":\"{}\"\
          }}]}}}}}}",
        json_esc(title),
        json_esc(uri),
        json_esc(patched)
    );
    Some(format!("[{action}]"))
}

// ============================================================================
// Standard LSP `Content-Length` Framing
// ============================================================================

fn read_lsp_frame<R: BufRead>(reader: &mut R) -> Option<String> {
    let mut content_len: Option<usize> = None;
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).ok()?;
        if n == 0 {
            return None;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            if content_len.is_some() {
                break;
            }
            continue;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.trim().eq_ignore_ascii_case("Content-Length") {
                content_len = v.trim().parse::<usize>().ok();
            }
        }
    }
    let len = content_len?;
    // Safety cap: 16 MiB max single LSP message
    if len > 16 * 1024 * 1024 {
        return None;
    }
    let mut buf = vec![0u8; len];
    reader.read_exact(&mut buf).ok()?;
    String::from_utf8(buf).ok()
}

fn write_lsp_frame<W: Write>(writer: &mut W, body: &str) {
    let _ = write!(writer, "Content-Length: {}\r\n\r\n{}", body.len(), body);
    let _ = writer.flush();
}

// ============================================================================
// Minimal Zero-Dependency JSON Parser for LSP Requests
// ============================================================================

#[derive(Clone, Debug)]
enum JsonVal {
    Null,
    Bool(bool),
    Num(String),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(HashMap<String, JsonVal>),
}

impl JsonVal {
    fn as_str(&self) -> Option<&str> {
        match self {
            JsonVal::Str(s) => Some(s),
            _ => None,
        }
    }
    fn as_u64(&self) -> Option<u64> {
        match self {
            JsonVal::Num(s) => s.parse::<u64>().ok(),
            _ => None,
        }
    }
    fn as_arr(&self) -> Option<&[JsonVal]> {
        match self {
            JsonVal::Arr(a) => Some(a),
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
            JsonVal::Arr(a) => {
                let parts: Vec<String> = a.iter().map(|v| v.to_raw_json()).collect();
                format!("[{}]", parts.join(","))
            }
            JsonVal::Obj(m) => {
                let parts: Vec<String> = m
                    .iter()
                    .map(|(k, v)| format!("\"{}\":{}", json_esc(k), v.to_raw_json()))
                    .collect();
                format!("{{{}}}", parts.join(","))
            }
        }
    }
}

fn parse_json_object(s: &str) -> Result<HashMap<String, JsonVal>, String> {
    let mut p = JsonParser::new(s);
    match p.parse_val()? {
        JsonVal::Obj(m) => Ok(m),
        _ => Err("expected JSON object".into()),
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(s: &'a str) -> Self {
        Self { bytes: s.as_bytes(), pos: 0 }
    }
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }
    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }
    fn parse_val(&mut self) -> Result<JsonVal, String> {
        match self.peek() {
            Some(b'{') => self.parse_obj(),
            Some(b'[') => self.parse_arr(),
            Some(b'"') => Ok(JsonVal::Str(self.parse_str()?)),
            Some(b't') if self.bytes[self.pos..].starts_with(b"true") => {
                self.pos += 4;
                Ok(JsonVal::Bool(true))
            }
            Some(b'f') if self.bytes[self.pos..].starts_with(b"false") => {
                self.pos += 5;
                Ok(JsonVal::Bool(false))
            }
            Some(b'n') if self.bytes[self.pos..].starts_with(b"null") => {
                self.pos += 4;
                Ok(JsonVal::Null)
            }
            Some(c) if c == b'-' || c.is_ascii_digit() => self.parse_num(),
            _ => Err("unexpected JSON token".into()),
        }
    }
    fn parse_obj(&mut self) -> Result<JsonVal, String> {
        self.pos += 1;
        let mut map = HashMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Obj(map));
        }
        loop {
            self.skip_ws();
            let k = self.parse_str()?;
            if self.peek() != Some(b':') {
                return Err("expected ':'".into());
            }
            self.pos += 1;
            let v = self.parse_val()?;
            map.insert(k, v);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonVal::Obj(map));
                }
                _ => return Err("expected ',' or '}'".into()),
            }
        }
    }
    fn parse_arr(&mut self) -> Result<JsonVal, String> {
        self.pos += 1;
        let mut arr = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Arr(arr));
        }
        loop {
            arr.push(self.parse_val()?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonVal::Arr(arr));
                }
                _ => return Err("expected ',' or ']'".into()),
            }
        }
    }
    fn parse_str(&mut self) -> Result<String, String> {
        self.skip_ws();
        if self.bytes.get(self.pos) != Some(&b'"') {
            return Err("expected '\"'".into());
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == b'"' {
                return Ok(out);
            }
            if b == b'\\' {
                if self.pos >= self.bytes.len() {
                    return Err("unterminated escape".into());
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' if self.pos + 4 <= self.bytes.len() => {
                        let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                            .unwrap_or("0020");
                        self.pos += 4;
                        if let Ok(code) = u32::from_str_radix(hex, 16) {
                            if let Some(ch) = char::from_u32(code) {
                                out.push(ch);
                            }
                        }
                    }
                    other => out.push(other as char),
                }
            } else {
                // Handle multi-byte UTF-8 safely
                let start = self.pos - 1;
                if b < 0x80 {
                    out.push(b as char);
                } else {
                    let width = if b & 0xE0 == 0xC0 {
                        2
                    } else if b & 0xF0 == 0xE0 {
                        3
                    } else {
                        4
                    };
                    let end = (start + width).min(self.bytes.len());
                    if let Ok(s) = std::str::from_utf8(&self.bytes[start..end]) {
                        out.push_str(s);
                    }
                    self.pos = end;
                }
            }
        }
        Err("unterminated string".into())
    }
    fn parse_num(&mut self) -> Result<JsonVal, String> {
        let start = self.pos;
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E')
        {
            self.pos += 1;
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos]).unwrap_or("0");
        Ok(JsonVal::Num(s.to_string()))
    }
}
