//! `nytro-mcp`: Zero-dependency Model Context Protocol (MCP) JSON-RPC 2.0 server
//! over stdio for autonomous AI-agent verification, spec anti-gaming auditing,
//! CEGIS repair, Safe VM oracle fuzzing, independent certificate checking,
//! built-in Nytro guides/cookbooks (Resources), workflow Prompts, and
//! "No Proof, No Binary" native builds.

use std::collections::HashMap;
use std::env;
use std::fs;
use std::io::{self, BufRead, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::Command;

use nytro_checker::sha256::sha256_hex;
use nytro_checker::{MAX_CERT_BYTES, MAX_PYVIR_BYTES, verify_certificate};
use nytro_cli::audit::{attempt_cegis_repair, audit_python_source, explain_python_source, json_esc};
use nytro_cli::{
    CodegenBackend, compile_native_library_with_options, compile_python_file_with_options,
    detect_python_include, detect_runtime_lib,
};

const SERVER_NAME: &str = "nytro-mcp";
const SERVER_VERSION: &str = "3.1.0";
const MAX_RPC_LINE_BYTES: usize = 8 * 1024 * 1024;
const MAX_SOURCE_BYTES: usize = 2 * 1024 * 1024;
const MAX_BINARY_BYTES: usize = 64 * 1024 * 1024;
const MAX_JSON_DEPTH: usize = 64;
const MAX_FUZZ_CASES: usize = 2000;

const SERVER_INSTRUCTIONS: &str = "Nytro compiles @verified Python functions to native C11, Apple Metal, or NVIDIA PTX with mathematical proofs before execution (No Proof, No Binary). Workflow: (1) call nytro_doctor to inspect available backends and Z3; (2) read nytro://guide/quickstart or call nytro_list_stdlib before writing new kernels; (3) call nytro_verify or nytro_explain on your @verified Python code (via `source` or `file_path`); (4) if verification fails, inspect the exact Z3 counterexample or call nytro_repair; (5) call nytro_audit_spec to ensure non-vacuous specs; (6) call nytro_build to emit a verified .abi3.so + .pyrcert + .pyvir + .smt2 bundle, and verify artifacts with nytro_check_cert.";

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if let Some(first) = args.first().map(|s| s.as_str()) {
        match first {
            "--version" | "-V" => {
                println!("{SERVER_NAME} {SERVER_VERSION}");
                return;
            }
            "--help" | "-h" => {
                println!(
                    "{SERVER_NAME} {SERVER_VERSION} - Zero-dependency MCP stdio server for Nytro\n\
                     \n\
                     USAGE:\n\
                       nytro-mcp                Start JSON-RPC 2.0 MCP server on stdin/stdout\n\
                       nytro-mcp --version      Print server version and exit\n\
                       nytro-mcp --help         Print this help message and exit\n\
                     \n\
                     CONNECT FROM AI AGENTS:\n\
                       Claude Code:  claude mcp add nytro -- nytro-mcp\n\
                       Auto-config:  nytro mcp config --client cursor\n\
                       Live check:   nytro mcp status\n\
                     \n\
                     DOCS: https://nytro.openlumeo.com/docs"
                );
                return;
            }
            other => {
                eprintln!("{SERVER_NAME}: unknown argument `{other}` (run `nytro-mcp --help`)");
                std::process::exit(2);
            }
        }
    }

    let stdin = io::stdin();
    let mut reader = stdin.lock();
    let mut stdout = io::stdout();

    loop {
        let mut buf: Vec<u8> = Vec::new();
        let mut limited = reader.by_ref().take((MAX_RPC_LINE_BYTES + 1) as u64);
        match limited.read_until(b'\n', &mut buf) {
            Ok(0) => break,
            Ok(n) if n > MAX_RPC_LINE_BYTES => {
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

fn negotiate_protocol_version(requested: Option<&str>) -> &'static str {
    match requested {
        Some("2025-06-18") => "2025-06-18",
        Some("2025-03-26") => "2025-03-26",
        Some("2024-11-05") => "2024-11-05",
        _ => "2025-03-26",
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
        "initialize" => {
            let req_ver = obj
                .get("params")
                .and_then(|v| v.as_obj())
                .and_then(|p| p.get("protocolVersion"))
                .and_then(|v| v.as_str());
            let proto = negotiate_protocol_version(req_ver);
            Some(format!(
                "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":{{\"protocolVersion\":\"{proto}\",\"capabilities\":{{\"tools\":{{\"listChanged\":false}},\"resources\":{{\"subscribe\":false,\"listChanged\":false}},\"prompts\":{{\"listChanged\":false}}}},\"serverInfo\":{{\"name\":\"{SERVER_NAME}\",\"version\":\"{SERVER_VERSION}\"}},\"instructions\":\"{}\"}}}}",
                json_esc(SERVER_INSTRUCTIONS)
            ))
        }
        "ping" | "logging/setLevel" => Some(format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":{{}}}}"
        )),
        "tools/list" => Some(format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":{{\"tools\":{}}}}}",
            tools_list_json()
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
        "resources/list" => Some(format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":{{\"resources\":{}}}}}",
            resources_list_json()
        )),
        "resources/templates/list" => Some(format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":{{\"resourceTemplates\":[]}}}}"
        )),
        "resources/read" => {
            let uri = obj
                .get("params")
                .and_then(|v| v.as_obj())
                .and_then(|p| p.get("uri"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            match read_resource(uri) {
                Some((mime, text)) => Some(format!(
                    "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":{{\"contents\":[{{\"uri\":\"{}\",\"mimeType\":\"{}\",\"text\":\"{}\"}}]}}}}\n",
                    json_esc(uri),
                    json_esc(mime),
                    json_esc(text)
                ).trim_end().to_string()),
                None => Some(format!(
                    "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"error\":{{\"code\":-32002,\"message\":\"Resource not found: {}\"}}}}",
                    json_esc(uri)
                )),
            }
        }
        "prompts/list" => Some(format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":{{\"prompts\":{}}}}}",
            prompts_list_json()
        )),
        "prompts/get" => {
            let params = obj.get("params").and_then(|v| v.as_obj());
            let name = params
                .and_then(|p| p.get("name"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let args = params
                .and_then(|p| p.get("arguments"))
                .and_then(|v| v.as_obj())
                .cloned()
                .unwrap_or_default();
            match get_prompt(name, &args) {
                Some((desc, prompt_text)) => Some(format!(
                    "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":{{\"description\":\"{}\",\"messages\":[{{\"role\":\"user\",\"content\":{{\"type\":\"text\",\"text\":\"{}\"}}}}]}}}}",
                    json_esc(desc),
                    json_esc(&prompt_text)
                )),
                None => Some(format!(
                    "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"error\":{{\"code\":-32602,\"message\":\"Unknown prompt: {}\"}}}}",
                    json_esc(name)
                )),
            }
        }
        other => Some(format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"error\":{{\"code\":-32601,\"message\":\"Method not found: {}\"}}}}",
            json_esc(other)
        )),
    }
}

fn tools_list_json() -> &'static str {
    "[\
     {\"name\":\"nytro_verify\",\"description\":\"Verify a @verified Python module via Tier-0 Flux + independent nytro-checker, returning structured JSON counterexamples on failure. Accepts either inline `source` or a local `file_path`.\",\"annotations\":{\"readOnlyHint\":true,\"idempotentHint\":true},\"inputSchema\":{\"type\":\"object\",\"properties\":{\"module_name\":{\"type\":\"string\",\"description\":\"Valid Python/C module identifier (optional if file_path is provided)\"},\"source\":{\"type\":\"string\",\"description\":\"Inline @verified Python source code\"},\"file_path\":{\"type\":\"string\",\"description\":\"Safe path to a local .py file containing @verified functions\"}}}},\
     {\"name\":\"nytro_audit_spec\",\"description\":\"Run anti-gaming spec audit (non-vacuity, constant-stub rejection, unwritten MutSlice detection, bounds/SIMD coverage). Accepts `source` or `file_path`.\",\"annotations\":{\"readOnlyHint\":true,\"idempotentHint\":true},\"inputSchema\":{\"type\":\"object\",\"properties\":{\"module_name\":{\"type\":\"string\"},\"source\":{\"type\":\"string\"},\"file_path\":{\"type\":\"string\"}}}},\
     {\"name\":\"nytro_repair\",\"description\":\"Multi-step Counterexample-Guided (CEGIS) repair: diagnose failing @verified Python code with Z3 concrete models, synthesize a sound patch, and re-verify + audit. Accepts `source` or `file_path`.\",\"annotations\":{\"readOnlyHint\":true,\"idempotentHint\":true},\"inputSchema\":{\"type\":\"object\",\"properties\":{\"module_name\":{\"type\":\"string\"},\"source\":{\"type\":\"string\"},\"file_path\":{\"type\":\"string\"}}}},\
     {\"name\":\"nytro_explain\",\"description\":\"Explain a @verified Python failure with Rust-style caret diagnostics, Z3 concrete counterexample models, 1-line fix-it suggestions, and an optional verified candidate patch. Accepts `source` or `file_path`.\",\"annotations\":{\"readOnlyHint\":true,\"idempotentHint\":true},\"inputSchema\":{\"type\":\"object\",\"properties\":{\"module_name\":{\"type\":\"string\"},\"source\":{\"type\":\"string\"},\"file_path\":{\"type\":\"string\"}}}},\
     {\"name\":\"nytro_check_cert\",\"description\":\"Run the standalone zero-compiler-trust nytro-checker TCB on a .pyrcert + .pyvir pair (and optional .abi3.so SHA-256 digest).\",\"annotations\":{\"readOnlyHint\":true,\"idempotentHint\":true},\"inputSchema\":{\"type\":\"object\",\"properties\":{\"cert_path\":{\"type\":\"string\"},\"pyvir_path\":{\"type\":\"string\"},\"so_path\":{\"type\":\"string\",\"description\":\"Optional compiled .abi3.so path to compute SHA-256 digest\"}},\"required\":[\"cert_path\",\"pyvir_path\"]}},\
     {\"name\":\"nytro_build\",\"description\":\"No-Proof-No-Binary builder: verify, anti-gaming audit, check cert, and compile either a CPython abi3 .abi3.so extension (C11, Apple Metal, NVIDIA CUDA PTX, or Rust) or a standalone zero-Python C11/C++20 static+shared library and optional safe Rust crate (`emit_c_lib` / `emit_rust_crate` / `hard_realtime` / `emit_header_only`). Accepts `source` or `file_path`.\",\"annotations\":{\"readOnlyHint\":false,\"idempotentHint\":true},\"inputSchema\":{\"type\":\"object\",\"properties\":{\"module_name\":{\"type\":\"string\"},\"source\":{\"type\":\"string\"},\"file_path\":{\"type\":\"string\"},\"out_dir\":{\"type\":\"string\"},\"backend\":{\"type\":\"string\",\"enum\":[\"c\",\"c11\",\"metal\",\"cuda\",\"rust\"]},\"strict_fp\":{\"type\":\"boolean\",\"description\":\"Enable bit-exact cross-arch FP replay (-ffp-contract=off, zero FP reassociation)\"},\"emit_c_lib\":{\"type\":\"boolean\",\"description\":\"Emit a standalone zero-Python C11/C++20 static+shared library, header, CMakeLists.txt, and manifest (no Python.h/libpython)\"},\"emit_rust_crate\":{\"type\":\"boolean\",\"description\":\"Emit a self-contained zero-dependency safe Rust crate wrapping the verified zero-Python static library\"},\"hard_realtime\":{\"type\":\"boolean\",\"description\":\"Enable zero-malloc, zero-realloc, zero-lazy-thread-spawn hard-realtime HFT mode (NYTRO_HARD_REALTIME)\"},\"emit_header_only\":{\"type\":\"boolean\",\"description\":\"Emit a self-contained single-header inline C11/C++20 hot-path header (<mod>_inline.hpp) with zero cross-TU call overhead\"},\"runtime_lib\":{\"type\":\"string\"},\"python_include\":{\"type\":\"string\"}},\"required\":[\"out_dir\"]}},\
     {\"name\":\"nytro_doctor\",\"description\":\"Inspect local environment: OS, CPU architecture, C compiler, Z3/CVC5 SMT solver, Python headers, Apple Metal / NVIDIA CUDA availability, and supported Nytro backends.\",\"annotations\":{\"readOnlyHint\":true,\"idempotentHint\":true},\"inputSchema\":{\"type\":\"object\",\"properties\":{}}},\
     {\"name\":\"nytro_fuzz_oracle\",\"description\":\"Run Nytro's zero-unsafe PyVIR Reference VM Oracle on random contract-satisfying inputs to check runtime behavior and generate differential test vectors.\",\"annotations\":{\"readOnlyHint\":true,\"idempotentHint\":true},\"inputSchema\":{\"type\":\"object\",\"properties\":{\"module_name\":{\"type\":\"string\"},\"source\":{\"type\":\"string\"},\"file_path\":{\"type\":\"string\"},\"fn_name\":{\"type\":\"string\",\"description\":\"Name of the @verified function to fuzz\"},\"cases\":{\"type\":\"integer\",\"description\":\"Number of oracle vectors to generate (1..2000, default 25)\"}},\"required\":[\"fn_name\"]}},\
     {\"name\":\"nytro_list_stdlib\",\"description\":\"List Nytro's built-in pre-verified drop-in modules and kernels (Quant/FinTech, Risk, Ledger, ML/PyTorch, Security/Codecs, Arrow/Polars UDFs) so agents can reuse proved primitives directly.\",\"annotations\":{\"readOnlyHint\":true,\"idempotentHint\":true},\"inputSchema\":{\"type\":\"object\",\"properties\":{\"category\":{\"type\":\"string\",\"enum\":[\"all\",\"finance\",\"risk\",\"ledger\",\"ml\",\"security\",\"data\"]}}}}\
     ]"
}

// --- Built-in MCP Resources (Zero-Hallucination Nytro Guides & Cookbooks) ---

fn resources_list_json() -> &'static str {
    "[\
     {\"uri\":\"nytro://guide/quickstart\",\"name\":\"Nytro @verified Quickstart & Syntax\",\"description\":\"Core @verified Python types, contracts (requires/ensures/decreases), loops, and workflow.\",\"mimeType\":\"text/markdown\"},\
     {\"uri\":\"nytro://guide/rules\",\"name\":\"Nytro 22 Formal Safety Rules & Diagnostics\",\"description\":\"All 22 proof obligations, common rejection codes, and how to discharge each rule.\",\"mimeType\":\"text/markdown\"},\
     {\"uri\":\"nytro://cookbook/quant\",\"name\":\"Quant & FinTech Cookbook\",\"description\":\"Verified fixed-point VWAP, Black-Scholes FP_FINITE, order-book matching, --strict-fp replay, and SR 11-7 audit-report.\",\"mimeType\":\"text/markdown\"},\
     {\"uri\":\"nytro://cookbook/ml\",\"name\":\"ML, PyTorch & GPU (Metal/CUDA) Cookbook\",\"description\":\"Verified SwiGLU, FlashAttention-2, zero-SDK NVIDIA PTX, Apple Metal, and nytro.torch_nn / patch_huggingface.\",\"mimeType\":\"text/markdown\"},\
     {\"uri\":\"nytro://cookbook/security\",\"name\":\"Backend & Security Cookbook\",\"description\":\"Bounds-proved LZ4, RFC 1951 DEFLATE, UTF-8 validation, RULE CONSTANT_TIME crypto, and pre-dlopen tamper checks.\",\"mimeType\":\"text/markdown\"},\
     {\"uri\":\"nytro://cookbook/data\",\"name\":\"Data & Analytics (Arrow/Polars/DuckDB) Cookbook\",\"description\":\"Zero-copy @verified_udf over Apache Arrow C Data Interface with null bitmaps and non-zero slice offsets.\",\"mimeType\":\"text/markdown\"}\
     ]"
}

fn read_resource(uri: &str) -> Option<(&'static str, &'static str)> {
    match uri {
        "nytro://guide/quickstart" => Some((
            "text/markdown",
            r#"# Nytro @verified Quickstart & Syntax

## Supported Types
- Scalars: `i64`, `i32`, `i8`, `u8`, `f64`, `f32`, `bool`
- 1D Slices: `Slice[T]` (read-only), `MutSlice[T]` (mutable, non-aliasing via Active Borrow Registry)
- 2D/3D Tensors: `Slice2D[T]`, `MutSlice2D[T]`, `Slice3D[T]`, `MutSlice3D[T]`

## Contracts
- `requires(cond)`: entry precondition (checked at CPython boundary + assumed in proof)
- `ensures(cond)`: postcondition on `result`
- `all_in(slice, lo, hi)`: proves every element lies in `[lo, hi]` for overflow/domain closure
- `finite(x)` / `finite(slice)`: proves IEEE-754 non-NaN, non-Inf (RULE FP_FINITE)
- `decreases(expr)`: strict termination variant for `while` loops (RULE WHILE_TERM)
- `prange(0, n)`: multi-core parallel loop with static race-freedom proof (RULE PAR_RACE_FREE)

## Minimal Verified Example
```python
@verified
def fixed_vwap(prices: Slice[i64], qtys: Slice[i64]) -> i64:
    requires(len(prices) >= 1)
    requires(len(prices) <= 1000000)
    requires(len(qtys) == len(prices))
    requires(all_in(prices, 0, 1000000))
    requires(all_in(qtys, 0, 100000))
    ensures(result >= 0)
    n: i64 = len(prices)
    num: i64 = 0
    den: i64 = 0
    for i in range(0, n):
        num += prices[i] * qtys[i]
        den += qtys[i]
    if den > 0:
        return num // den
    return 0
```

## Recommended MCP Loop
1. `nytro_doctor` -> check compiler, Z3, Metal/CUDA.
2. `nytro_verify` / `nytro_explain` -> check code and read exact Z3 counterexamples.
3. `nytro_repair` -> auto-synthesize sound fix if verification fails.
4. `nytro_audit_spec` -> confirm non-vacuous, non-stub spec.
5. `nytro_build` -> emit `.abi3.so` + `.pyrcert` + `.pyvir` + `.smt2`.
6. `nytro_check_cert` -> independently audit proof with standalone TCB.
"#,
        )),
        "nytro://guide/rules" => Some((
            "text/markdown",
            "# Nytro 22 Formal Safety Rules & Common Diagnostics\n\
             \n\
             ## Core Memory & Arithmetic Rules\n\
             - `BOUNDS` / `BOUNDS_2D` / `BOUNDS_3D`: every slice index proved in `[0, len)` -> zero runtime bounds checks.\n\
             - `OVERFLOW_INT` / `OVERFLOW_LOOP`: 128-bit exact range analysis proves zero silent `i64` wrap.\n\
             - `DIV_NONZERO_INT` / `DIV_NONZERO_F64`: divisor strictly non-zero.\n\
             - `SHIFT_RANGE`: bitwise shifts strictly in `[0, 63]`.\n\
             - `SQRT_DOMAIN` / `LOG_DOMAIN_F64`: `sqrt(x)` requires `x >= 0.0`, `log(x)` requires `x > 0.0`.\n\
             - `FP_FINITE`: `finite(x)` and bounded `exp(clamp(x, -80.0, 80.0))` prove zero NaN/Inf.\n\
             - `WHILE_TERM`: `decreases(expr)` proves strictly decreasing non-negative variant -> no infinite loops.\n\
             - `PAR_RACE_FREE`: `prange` writes are pairwise disjoint across threads.\n\
             - `CONSTANT_TIME`: secret-tagged inputs never drive branches or memory indices.\n\
             - `IMMUTABLE_WRITE`: writing to `Slice[T]` rejected; use `MutSlice[T]`.\n\
             \n\
             ## Anti-Gaming Audit Findings\n\
             - `SPEC_VACUOUS`: contradictory `requires(...)` -> fix preconditions.\n\
             - `CONSTANT_STUB_GAMING`: function ignores slice inputs and returns a constant.\n\
             - `UNWRITTEN_MUT_SLICE`: `MutSlice` parameter is never written.\n",
        )),
        "nytro://cookbook/quant" => Some((
            "text/markdown",
            "# Quant & FinTech Cookbook\n\
             \n\
             ## Built-in Verified Quant Modules (Ready to Import)\n\
             - `nytro.stdlib.finance`: `vwap`, `rolling_vwap`, `sharpe_ratio`, `sortino_ratio`, `weighted_mid_price`, `ewma_volatility`, `max_drawdown`, `black_scholes_price_greeks`, `implied_volatility_bisect`, `price_option_chain_f64`, `mc_var_cvar_f64`, `order_book_imbalance`, `match_order_book`\n\
             - `nytro.stdlib.risk`: pre-trade risk firewall (`check_pretrade_risk`, fat-finger collar, max notional, position & daily-loss kill switch)\n\
             - `nytro.stdlib.exchange_wire`: zero-copy NASDAQ ITCH 5.0 (`decode_itch5_add_order`), CME MDP 3.0 SBE (`decode_cme_sbe_md_entry`), FIX 4.4 (`scan_fix_order_fast`), and stateful wire-to-book (`on_itch5_packet_tick`)\n\
             - `nytro.stdlib.ledger`: penny-exact `i64` basis-point fees, `mul_div_floor`, `pro_rata_allocate` (conservation of money proved)\n\
             \n\
             ## Zero-Python HFT C++20 / Rust / GPU Export (`nytro_build`)\n\
             - Pass `emit_c_lib: true, hard_realtime: true, emit_header_only: true, strict_fp: true` (and optional `emit_rust_crate: true`) to emit zero-Python, zero-malloc, zero-lock C11/C++20/Rust libraries + standalone `<mod>_inline.hpp`.\n\
             - Use `@verified_struct` (or `@dataclass`) to emit layout-identical `#[repr(C)]` C11/C++20/Rust structs and transactional `<fn>_inplace(state, ...)` tick-by-tick mutators.\n\
             - Pass `backend: \"cuda\"` or `backend: \"metal\"` with `emit_c_lib: true` for zero-Python GPU pricing/risk (`CUdeviceptr` zero-copy + `GpuBatchGuard`).\n\
             - Run `nytro bench-rt --ticks 10000000 --pin-core 0` for hardware-counter (`rdtscp` / `cntvct_el0`) tail-latency proof sheets.\n\
             \n\
             ## Bit-Exact Cross-Arch Replay & Compliance\n\
             - Pass `strict_fp: true` in `nytro_build` (or `NYTRO_STRICT_FP=1`) for bit-exact Apple ARM64 <-> Linux x86_64 replay.\n\
             - Use `nytro.attest_bounds(arr, lo, hi)` on read-only NumPy arrays to skip repeated `all_in` scans in backtests.\n\
             - Generate SR 11-7 compliance dossiers with `nytro audit-report <build_prefix> --smt --format md`.\n",
        )),
        "nytro://cookbook/ml" => Some((
            "text/markdown",
            "# ML, PyTorch & GPU (Metal / CUDA PTX) Cookbook\n\
             \n\
             ## Backends in `nytro_build`\n\
             - `backend: \"c\"` (default): zero-rustc C11 + NEON/AVX2 SIMD + `prange` multi-core pool.\n\
             - `backend: \"metal\"`: native Apple Silicon Metal GPU kernels (unified memory, zero-copy).\n\
             - `backend: \"cuda\"`: zero-SDK NVIDIA PTX 8.0 via dynamic `libcuda.so.1` (no nvcc/CUDA Toolkit needed).\n\
             \n\
             ## PyTorch & LLM Drop-ins\n\
             - `nytro.torch_nn`: verified `VerifiedRMSNorm`, `VerifiedSwiGLU`, `VerifiedRoPE` custom ops with autograd.\n\
             - `nytro.patch_huggingface(model)`: 1-line drop-in replacement for Llama/Qwen/Mistral norm & MLP layers.\n\
             - `nytro-serve model.gguf --backend metal|cuda`: OpenAI-compatible verified LLM serving with continuous batching.\n",
        )),
        "nytro://cookbook/security" => Some((
            "text/markdown",
            "# Backend & Security Cookbook\n\
             \n\
             ## Untrusted Byte Parsing & Crypto\n\
             - Zero heap allocations inside verified kernels: `Slice[u8]` / `MutSlice[u8]` with `BOUNDS` + `WHILE_TERM`.\n\
             - Built-in verified codecs: LZ4 block decompression, RFC 1951 Dynamic-Huffman DEFLATE/zlib/gzip, RFC 3629 UTF-8 validation, JSON tokenizer, Protobuf varint.\n\
             - Constant-time crypto: annotate secret parameters with `@constant_time` / `Secret` to enforce `RULE CONSTANT_TIME` (no secret-dependent branches or table lookups).\n\
             \n\
             ## Supply-Chain Tamper Proofing\n\
             - Standalone 384 KiB `nytro-check` verifies `.pyrcert` <-> `.pyvir` in ~130 us with zero compiler trust.\n\
             - Nytro verifies SHA-256 of `.abi3.so` before `dlopen` and rejects any 1-bit modification.\n",
        )),
        "nytro://cookbook/data" => Some((
            "text/markdown",
            "# Data & Analytics (Arrow / Polars / DuckDB) Cookbook\n\
             \n\
             ## Zero-Copy `@verified_udf`\n\
             - Speaks the native Apache Arrow C Data Interface (`__arrow_c_array__`).\n\
             - Preserves Arrow null bitmaps and non-zero slice offsets with zero buffer copies.\n\
             - Works directly with PyArrow arrays, Polars 2.x Series/Expressions, and DuckDB Python UDFs.\n\
             - Enforces No-Proof-No-UDF: unverified or tampered UDFs are refused before registration.\n",
        )),
        _ => None,
    }
}

// --- Built-in MCP Prompts (1-Click Agent Workflows) ---

fn prompts_list_json() -> &'static str {
    "[\
     {\"name\":\"verify_and_optimize\",\"description\":\"Convert a slow Python function or file to @verified Nytro, verify with Z3, repair any counterexamples, and build a native .abi3.so.\",\"arguments\":[{\"name\":\"target\",\"description\":\"File path or function description to verify and optimize\",\"required\":true}]},\
     {\"name\":\"quant_kernel\",\"description\":\"Design and prove an overflow-free, NaN-free Quant/FinTech kernel with --strict-fp cross-arch determinism.\",\"arguments\":[{\"name\":\"task\",\"description\":\"Quant or FinTech calculation (e.g. rolling VWAP, Black-Scholes Greeks, pre-trade risk check)\",\"required\":true}]},\
     {\"name\":\"security_parser\",\"description\":\"Write a bounds-proved, termination-proved zero-alloc byte parser or constant-time crypto primitive.\",\"arguments\":[{\"name\":\"format\",\"description\":\"Protocol, codec, or cryptographic primitive to implement\",\"required\":true}]},\
     {\"name\":\"audit_proof_bundle\",\"description\":\"Audit an existing Nytro build bundle (.pyrcert, .pyvir, .abi3.so) using standalone nytro_check_cert and summarize all proved safety properties.\",\"arguments\":[{\"name\":\"bundle_dir\",\"description\":\"Directory containing the Nytro artifacts\",\"required\":true}]}\
     ]"
}

fn get_prompt(name: &str, args: &HashMap<String, JsonVal>) -> Option<(&'static str, String)> {
    let arg = |k: &str, default: &'static str| -> String {
        args.get(k)
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .unwrap_or(default)
            .to_string()
    };
    match name {
        "verify_and_optimize" => {
            let target = arg("target", "the target Python function");
            Some((
                "Convert Python code into a formally verified, native-speed Nytro @verified kernel",
                format!(
                    "Convert `{target}` into a Nytro `@verified` kernel:\n\
                     1. Call `nytro_doctor` to check local backends and Z3 availability.\n\
                     2. Read `nytro://guide/quickstart` if you need contract syntax.\n\
                     3. Write the `@verified` version with tight `requires(...)`, `ensures(...)`, and `decreases(...)` (if using `while`).\n\
                     4. Call `nytro_verify` (or `nytro_explain` / `nytro_repair` on failure) until status is `PASS`.\n\
                     5. Call `nytro_audit_spec` to verify zero spec-gaming findings.\n\
                     6. Call `nytro_build` and `nytro_check_cert`, then report the proved obligations and benchmark speedup vs pure Python."
                ),
            ))
        }
        "quant_kernel" => {
            let task = arg("task", "a fixed-point or FP64 financial kernel");
            Some((
                "Build a formally verified Quant/FinTech kernel with overflow, NaN, and bit-exact replay proofs",
                format!(
                    "Implement `{task}` using Nytro:\n\
                     1. Call `nytro_list_stdlib` with `category: \"finance\"` first to see if a pre-verified kernel already exists.\n\
                     2. Read `nytro://cookbook/quant`.\n\
                     3. Implement the `@verified` kernel with `all_in(...)` for fixed-point i64 overflow proofs or `finite(...)` + bounded `exp`/`sqrt`/`log` for FP64 `RULE FP_FINITE`.\n\
                     4. Verify with `nytro_verify`, audit with `nytro_audit_spec`, fuzz with `nytro_fuzz_oracle`, and build with `nytro_build` (`strict_fp: true`).\n\
                     5. Verify the resulting bundle with `nytro_check_cert`."
                ),
            ))
        }
        "security_parser" => {
            let fmt = arg("format", "an untrusted byte parser");
            Some((
                "Build a bounds-proved, termination-proved, zero-allocation parser or constant-time primitive",
                format!(
                    "Implement `{fmt}` as a verified Nytro kernel:\n\
                     1. Read `nytro://cookbook/security` and `nytro://guide/rules`.\n\
                     2. Use `Slice[u8]` / `MutSlice[u8]`, explicit `decreases(...)` on every `while` loop, and `RULE CONSTANT_TIME` if handling secrets.\n\
                     3. Run `nytro_verify`, `nytro_audit_spec`, and `nytro_fuzz_oracle`.\n\
                     4. Build with `nytro_build` and verify with `nytro_check_cert` (passing `so_path` to record the binary SHA-256)."
                ),
            ))
        }
        "audit_proof_bundle" => {
            let dir = arg("bundle_dir", "./build");
            Some((
                "Independently audit a compiled Nytro proof bundle",
                format!(
                    "Audit the Nytro artifacts in `{dir}`:\n\
                     1. Locate the `.pyrcert`, `.pyvir`, and `.abi3.so` files.\n\
                     2. Call `nytro_check_cert` with `cert_path`, `pyvir_path`, and `so_path`.\n\
                     3. Report the `pyvir_sha256`, `so_sha256`, functions checked, obligations verified, and whether `pyvir_bound`, `completeness_audited`, and `witnesses_bound` are all true."
                ),
            ))
        }
        _ => None,
    }
}

// --- Security & Input Helpers ---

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
/// 1. It is non-empty and contains no NUL bytes
/// 2. It does not contain parent directory components (`..`)
/// 3. Neither the target nor any relative intermediate component is a symlink
///
/// Absolute paths are intentionally permitted — trusted callers (the Nytro Python
/// JIT layer, CLI, CI, and IDE agents) pass absolute workspace/temp paths by contract.
fn is_safe_path(path: &str) -> bool {
    if path.is_empty() || path.contains('\0') {
        return false;
    }
    let pb = PathBuf::from(path);
    if pb.components().any(|c| matches!(c, Component::ParentDir)) {
        return false;
    }
    if let Ok(meta) = fs::symlink_metadata(&pb) {
        if meta.file_type().is_symlink() {
            return false;
        }
    }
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

fn read_bounded_bytes(path: &str, max_bytes: usize) -> Result<Vec<u8>, String> {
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
    Ok(bytes)
}

fn read_bounded_utf8(path: &str, max_bytes: usize) -> Result<String, String> {
    let bytes = read_bounded_bytes(path, max_bytes)?;
    String::from_utf8(bytes).map_err(|_| format!("file is not valid UTF-8: {path}"))
}

/// Resolve `(module_name, source)` from either inline `source` or a safe local `file_path`.
/// If `module_name` is omitted and `file_path` is provided, derives a valid identifier from the file stem.
fn resolve_module_and_source(args: &HashMap<String, JsonVal>) -> Result<(String, String), String> {
    let mod_arg = args.get("module_name").and_then(|v| v.as_str()).unwrap_or("");
    let src_arg = args.get("source").and_then(|v| v.as_str());
    let file_arg = args.get("file_path").and_then(|v| v.as_str()).unwrap_or("");

    let (mod_name, source) = if !file_arg.is_empty() {
        if !is_safe_path(file_arg) {
            return Err(
                "{\"status\":\"ERROR\",\"message\":\"invalid file_path: path traversal or unsafe path denied\"}".into()
            );
        }
        let src = read_bounded_utf8(file_arg, MAX_SOURCE_BYTES).map_err(|msg| {
            format!("{{\"status\":\"ERROR\",\"message\":\"{}\"}}", json_esc(&msg))
        })?;
        let derived = if !mod_arg.is_empty() {
            mod_arg.to_string()
        } else {
            Path::new(file_arg)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_string()
        };
        (derived, src)
    } else if let Some(src) = src_arg {
        (mod_arg.to_string(), src.to_string())
    } else {
        return Err(
            "{\"status\":\"ERROR\",\"message\":\"either `source` or `file_path` must be provided\"}".into()
        );
    };

    if !is_valid_module_name(&mod_name) {
        return Err(format!(
            "{{\"status\":\"INVALID_MODULE_NAME\",\"message\":\"invalid module_name `{}`: must match ^[A-Za-z_][A-Za-z0-9_]{{0,63}}$\"}}",
            json_esc(&mod_name)
        ));
    }
    Ok((mod_name, source))
}

fn probe_cmd_version(bin: &str, flag: &str) -> Option<String> {
    let out = Command::new(bin).arg(flag).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text
        .lines()
        .next()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            let err = String::from_utf8_lossy(&out.stderr);
            err.lines().next().map(str::trim).filter(|s| !s.is_empty()).map(|_| "")
        });
    match line {
        Some(s) if !s.is_empty() => Some(s.to_string()),
        _ => {
            let err = String::from_utf8_lossy(&out.stderr);
            err.lines().next().map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
        }
    }
}

fn run_doctor_json() -> String {
    let cc = ["clang", "cc", "gcc"]
        .iter()
        .find_map(|b| probe_cmd_version(b, "--version").map(|v| (*b, v)));
    let z3 = probe_cmd_version("z3", "--version");
    let cvc5 = probe_cmd_version("cvc5", "--version");
    let python = ["python3", "python"]
        .iter()
        .find_map(|b| probe_cmd_version(b, "--version").map(|v| (*b, v)));
    let nvidia_smi = Command::new("nvidia-smi")
        .args(["--query-gpu=name,driver_version", "--format=csv,noheader"])
        .output()
        .ok()
        .and_then(|out| {
            if out.status.success() {
                let s = String::from_utf8_lossy(&out.stdout)
                    .lines()
                    .next()
                    .unwrap_or("")
                    .trim()
                    .to_string();
                if !s.is_empty() { Some(s) } else { None }
            } else {
                None
            }
        });
    let metal_available = cfg!(all(target_os = "macos", target_arch = "aarch64"));
    let cuda_available = nvidia_smi.is_some();
    let py_inc = detect_python_include();
    let py_inc_ok = py_inc.join("Python.h").is_file();
    let rt_lib = detect_runtime_lib();
    let rt_lib_ok = rt_lib.is_file();

    let mut backends = vec!["\"c11\""];
    if metal_available {
        backends.push("\"metal\"");
    }
    if cuda_available {
        backends.push("\"cuda\"");
    }
    if probe_cmd_version("rustc", "--version").is_some() {
        backends.push("\"rust\"");
    }

    let cc_json = match cc {
        Some((bin, ver)) => format!("{{\"found\":true,\"bin\":\"{}\",\"version\":\"{}\"}}", json_esc(bin), json_esc(&ver)),
        None => "{\"found\":false}".into(),
    };
    let z3_json = match z3 {
        Some(ver) => format!("{{\"found\":true,\"version\":\"{}\"}}", json_esc(&ver)),
        None => "{\"found\":false}".into(),
    };
    let cvc5_json = match cvc5 {
        Some(ver) => format!("{{\"found\":true,\"version\":\"{}\"}}", json_esc(&ver)),
        None => "{\"found\":false}".into(),
    };
    let py_json = match python {
        Some((bin, ver)) => format!("{{\"found\":true,\"bin\":\"{}\",\"version\":\"{}\",\"python_include\":\"{}\",\"python_h_found\":{}}}", json_esc(bin), json_esc(&ver), json_esc(&py_inc.display().to_string()), py_inc_ok),
        None => format!("{{\"found\":false,\"python_include\":\"{}\",\"python_h_found\":{}}}", json_esc(&py_inc.display().to_string()), py_inc_ok),
    };
    let gpu_json = format!(
        "{{\"metal_available\":{},\"cuda_available\":{},\"nvidia_gpu\":\"{}\"}}",
        metal_available,
        cuda_available,
        json_esc(nvidia_smi.as_deref().unwrap_or(""))
    );

    format!(
        "{{\"status\":\"OK\",\"server\":\"{SERVER_NAME}\",\"version\":\"{SERVER_VERSION}\",\"os\":\"{}\",\"arch\":\"{}\",\"c_compiler\":{cc_json},\"z3\":{z3_json},\"cvc5\":{cvc5_json},\"python\":{py_json},\"runtime_lib\":{{\"path\":\"{}\",\"found\":{rt_lib_ok}}},\"gpu\":{gpu_json},\"available_backends\":[{}]}}",
        env::consts::OS,
        env::consts::ARCH,
        json_esc(&rt_lib.display().to_string()),
        backends.join(",")
    )
}

fn stdlib_catalog_json(category: &str) -> String {
    let all = [
        ("finance", "nytro.stdlib.finance", "[\"vwap\",\"rolling_vwap\",\"sharpe_ratio\",\"sortino_ratio\",\"weighted_mid_price\",\"ewma_volatility\",\"max_drawdown\",\"black_scholes_price_greeks\",\"implied_volatility_bisect\",\"price_option_chain_f64\",\"mc_var_cvar_f64\",\"order_book_imbalance\",\"match_order_book\"]", "OVERFLOW_LOOP, WHILE_TERM, FP_FINITE, SQRT_DOMAIN, LOG_DOMAIN_F64, PAR_RACE_FREE"),
        ("risk", "nytro.stdlib.risk", "[\"check_pretrade_risk\",\"check_notional_limit\",\"check_price_collar\"]", "OVERFLOW_INT, ensures(ALLOW => within limits)"),
        ("ledger", "nytro.stdlib.ledger", "[\"apply_bps_fee\",\"mul_div_floor\",\"pro_rata_allocate\",\"margin_requirement\"]", "OVERFLOW_INT, DIV_NONZERO_INT, conservation-of-money"),
        ("ml", "nytro.torch_nn", "[\"VerifiedRMSNorm\",\"VerifiedSwiGLU\",\"VerifiedRoPE\",\"patch_huggingface\"]", "BOUNDS, FP_FINITE, SQRT_DOMAIN, PyTorch CustomOp + Autograd"),
        ("security", "nytro.stdlib.codecs", "[\"lz4_decompress\",\"deflate_decompress\",\"utf8_validate\",\"ct_memcmp\"]", "BOUNDS, WHILE_TERM, zero heap allocations, RULE CONSTANT_TIME"),
        ("data", "nytro.arrow_udf", "[\"verified_udf\"]", "Zero-copy Apache Arrow C Data Interface, null bitmaps, No-Proof-No-UDF"),
    ];
    let cat = if category.is_empty() { "all" } else { category };
    let mut items = Vec::new();
    for (c, module, funcs, rules) in all {
        if cat == "all" || cat == c {
            items.push(format!(
                "{{\"category\":\"{c}\",\"module\":\"{module}\",\"functions\":{funcs},\"proved_rules\":\"{rules}\"}}"
            ));
        }
    }
    format!(
        "{{\"status\":\"OK\",\"category\":\"{}\",\"modules\":[{}]}}",
        json_esc(cat),
        items.join(",")
    )
}

fn dispatch_tool(name: &str, args: &HashMap<String, JsonVal>) -> (bool, String) {
    let get_s = |k: &str| args.get(k).and_then(|v| v.as_str()).unwrap_or("");
    match name {
        "nytro_verify" => {
            let (mod_name, src) = match resolve_module_and_source(args) {
                Ok(v) => v,
                Err(err_json) => return (true, err_json),
            };
            match nytro_cli::frontend::parse_python_module(&mod_name, &src) {
                Err(e) => (
                    true,
                    format!("{{\"status\":\"PARSE_FAIL\",\"message\":\"{}\"}}", json_esc(&e.to_string())),
                ),
                Ok(m) => match nytro_cli::verifier::verify_module(&m) {
                    Ok(v) => (
                        false,
                        format!(
                            "{{\"status\":\"PASS\",\"module\":\"{}\",\"pyvir_sha256\":\"{}\",\"obligations\":{},\"simd_loops\":{}}}",
                            json_esc(&mod_name),
                            v.pyvir_sha256,
                            v.total_obligations,
                            v.simd_reducible_loops.len()
                        ),
                    ),
                    Err(e) => (true, e.to_json()),
                },
            }
        }
        "nytro_audit_spec" => {
            let (mod_name, src) = match resolve_module_and_source(args) {
                Ok(v) => v,
                Err(err_json) => return (true, err_json),
            };
            let rep = audit_python_source(&mod_name, &src);
            (rep.status != "PASS", rep.to_json())
        }
        "nytro_repair" => {
            let (mod_name, src) = match resolve_module_and_source(args) {
                Ok(v) => v,
                Err(err_json) => return (true, err_json),
            };
            let rep = attempt_cegis_repair(&mod_name, &src);
            (!rep.repaired, rep.to_json())
        }
        "nytro_explain" => {
            let (mod_name, src) = match resolve_module_and_source(args) {
                Ok(v) => v,
                Err(err_json) => return (true, err_json),
            };
            let payload = explain_python_source(&mod_name, &src);
            let is_err = !payload.starts_with("{\"status\":\"PASS\"");
            (is_err, payload)
        }
        "nytro_check_cert" => {
            let cert_p = get_s("cert_path");
            let pyvir_p = get_s("pyvir_path");
            let so_p = get_s("so_path");

            if !is_safe_path(cert_p) {
                return (
                    true,
                    "{\"status\":\"ERROR\",\"message\":\"invalid cert_path: path traversal or unsafe path denied\"}".into(),
                );
            }
            if !is_safe_path(pyvir_p) {
                return (
                    true,
                    "{\"status\":\"ERROR\",\"message\":\"invalid pyvir_path: path traversal or unsafe path denied\"}".into(),
                );
            }
            let so_sha_json = if !so_p.is_empty() {
                if !is_safe_path(so_p) {
                    return (
                        true,
                        "{\"status\":\"ERROR\",\"message\":\"invalid so_path: path traversal or unsafe path denied\"}".into(),
                    );
                }
                match read_bounded_bytes(so_p, MAX_BINARY_BYTES) {
                    Ok(bytes) => format!(",\"so_sha256\":\"{}\",\"so_bytes\":{}", sha256_hex(&bytes), bytes.len()),
                    Err(msg) => {
                        return (
                            true,
                            format!("{{\"status\":\"ERROR\",\"message\":\"{}\"}}", json_esc(&msg)),
                        );
                    }
                }
            } else {
                String::new()
            };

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
                        "{{\"status\":\"VERIFIED_OK\",\"module\":\"{}\",\"functions\":{},\"obligations\":{},\"pyvir_sha256\":\"{}\",\"pyvir_bound\":{},\"completeness_audited\":{},\"witnesses_bound\":{}{so_sha_json}}}",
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
        "nytro_build" => {
            let (mod_name, src) = match resolve_module_and_source(args) {
                Ok(v) => v,
                Err(err_json) => return (true, err_json),
            };
            let out_dir_str = get_s("out_dir");

            if !is_safe_path(out_dir_str) {
                return (
                    true,
                    "{\"status\":\"ERROR\",\"message\":\"invalid out_dir: path traversal or unsafe path denied\"}".into(),
                );
            }

            let out_dir = PathBuf::from(out_dir_str);
            let allow_custom_tc = env::var("NYTRO_MCP_ALLOW_CUSTOM_TOOLCHAIN")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false);
            let rt_str = get_s("runtime_lib");
            let runtime_lib = if rt_str.is_empty() {
                detect_runtime_lib()
            } else {
                if !allow_custom_tc || !is_safe_path(rt_str) || rt_str.starts_with('-') {
                    return (
                        true,
                        "{\"status\":\"SECURITY_DENIED\",\"message\":\"custom runtime_lib override denied by MCP policy (set NYTRO_MCP_ALLOW_CUSTOM_TOOLCHAIN=1 to opt in)\"}".into(),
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
                        "{\"status\":\"SECURITY_DENIED\",\"message\":\"custom python_include override denied by MCP policy (set NYTRO_MCP_ALLOW_CUSTOM_TOOLCHAIN=1 to opt in)\"}".into(),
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
            let strict_fp = args
                .get("strict_fp")
                .and_then(|v| v.as_bool())
                .unwrap_or_else(|| {
                    env::var("NYTRO_STRICT_FP")
                        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                        .unwrap_or(false)
                });
            let emit_c_lib = args
                .get("emit_c_lib")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let emit_rust_crate = args
                .get("emit_rust_crate")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let hard_realtime = args
                .get("hard_realtime")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let emit_header_only = args
                .get("emit_header_only")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);

            // Gate 1: Enforce Anti-Gaming Audit BEFORE emitting any binary ("No Proof, No Binary")!
            let audit = audit_python_source(&mod_name, &src);
            if audit.status != "PASS" {
                return (true, audit.to_json());
            }

            let _ = fs::create_dir_all(&out_dir);
            let py_tmp = out_dir.join(format!("{mod_name}.py"));
            if let Ok(meta) = fs::symlink_metadata(&py_tmp) {
                if meta.file_type().is_symlink() {
                    return (
                        true,
                        "{\"status\":\"SECURITY_DENIED\",\"message\":\"refusing to overwrite symlink inside out_dir\"}".into(),
                    );
                }
            }
            if let Err(e) = fs::write(&py_tmp, &src) {
                return (true, format!("{{\"status\":\"IO_ERROR\",\"message\":\"{}\"}}", json_esc(&e.to_string())));
            }
            if emit_c_lib || emit_rust_crate || emit_header_only {
                return match compile_native_library_with_options(
                    &py_tmp,
                    &out_dir,
                    strict_fp,
                    emit_rust_crate,
                    backend,
                    hard_realtime,
                    emit_header_only,
                ) {
                    Ok(rep) => {
                        let rs_json = match &rep.rust_crate_dir {
                            Some(p) => format!("\"{}\"", json_esc(&p.display().to_string())),
                            None => "null".to_string(),
                        };
                        let gpu_art_json = match &rep.gpu_artifact_path {
                            Some(p) => format!("\"{}\"", json_esc(&p.display().to_string())),
                            None => "null".to_string(),
                        };
                        let inl_json = match &rep.inline_header_path {
                            Some(p) => format!("\"{}\"", json_esc(&p.display().to_string())),
                            None => "null".to_string(),
                        };
                        let gpu_k_json: Vec<String> = rep
                            .gpu_kernels
                            .iter()
                            .map(|k| format!("\"{}\"", json_esc(k)))
                            .collect();
                        (
                            false,
                            format!(
                                "{{\"status\":\"BUILT_NATIVE\",\"module\":\"{}\",\"backend\":\"{}\",\"toolchain\":\"{}\",\"python_dependency\":false,\"strict_fp\":{},\"hard_realtime\":{},\"obligations_verified\":{},\"pyvir_sha256\":\"{}\",\"gpu_artifact_path\":{gpu_art_json},\"gpu_kernels\":[{}],\"header_path\":\"{}\",\"inline_header_path\":{inl_json},\"c_source_path\":\"{}\",\"static_lib_path\":\"{}\",\"static_lib_sha256\":\"{}\",\"shared_lib_path\":\"{}\",\"shared_lib_sha256\":\"{}\",\"cmake_path\":\"{}\",\"pkgconfig_path\":\"{}\",\"manifest_path\":\"{}\",\"rust_crate_dir\":{rs_json},\"cert_path\":\"{}\",\"pyvir_path\":\"{}\",\"smt2_path\":\"{}\"}}",
                                json_esc(&rep.module_name),
                                rep.backend.as_str(),
                                json_esc(&rep.toolchain),
                                rep.strict_fp,
                                rep.hard_realtime,
                                rep.obligations_verified,
                                rep.pyvir_sha256,
                                gpu_k_json.join(","),
                                json_esc(&rep.header_path.display().to_string()),
                                json_esc(&rep.c_source_path.display().to_string()),
                                json_esc(&rep.static_lib_path.display().to_string()),
                                rep.static_lib_sha256,
                                json_esc(&rep.shared_lib_path.display().to_string()),
                                rep.shared_lib_sha256,
                                json_esc(&rep.cmake_path.display().to_string()),
                                json_esc(&rep.pkgconfig_path.display().to_string()),
                                json_esc(&rep.manifest_path.display().to_string()),
                                json_esc(&rep.cert_path.display().to_string()),
                                json_esc(&rep.pyvir_path.display().to_string()),
                                json_esc(&rep.smt2_path.display().to_string()),
                            ),
                        )
                    }
                    Err(e) => (
                        true,
                        format!("{{\"status\":\"REJECTED\",\"message\":\"{}\"}}", json_esc(&e)),
                    ),
                };
            }
            match compile_python_file_with_options(
                &py_tmp,
                &out_dir,
                &runtime_lib,
                &py_inc,
                false,
                backend,
                strict_fp,
            ) {
                Ok(rep) => (
                    false,
                    format!(
                        "{{\"status\":\"BUILT\",\"module\":\"{}\",\"backend\":\"{}\",\"strict_fp\":{},\"pyvir_sha256\":\"{}\",\"obligations\":{},\"simd_loops\":{},\"so_path\":\"{}\",\"cert_path\":\"{}\",\"pyvir_path\":\"{}\",\"smt2_path\":\"{}\"}}",
                        json_esc(&rep.module_name),
                        rep.backend.as_str(),
                        strict_fp,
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
        "nytro_doctor" => (false, run_doctor_json()),
        "nytro_fuzz_oracle" => {
            let (mod_name, src) = match resolve_module_and_source(args) {
                Ok(v) => v,
                Err(err_json) => return (true, err_json),
            };
            let fn_name = get_s("fn_name");
            if fn_name.is_empty() {
                return (
                    true,
                    "{\"status\":\"ERROR\",\"message\":\"fn_name is required\"}".into(),
                );
            }
            let cases = args
                .get("cases")
                .and_then(|v| v.as_u64())
                .map(|c| (c as usize).clamp(1, MAX_FUZZ_CASES))
                .unwrap_or(25);
            let module = match nytro_cli::frontend::parse_python_module(&mod_name, &src) {
                Ok(m) => m,
                Err(e) => {
                    return (
                        true,
                        format!("{{\"status\":\"PARSE_FAIL\",\"message\":\"{}\"}}", json_esc(&e.to_string())),
                    );
                }
            };
            let Some(func) = module.functions.iter().find(|f| f.name == fn_name) else {
                return (
                    true,
                    format!(
                        "{{\"status\":\"ERROR\",\"message\":\"function `{}` not found in module `{}`\"}}",
                        json_esc(fn_name),
                        json_esc(&mod_name)
                    ),
                );
            };
            match nytro_cli::vm::generate_oracle_fuzz_vectors(&module, func, cases) {
                Ok(vectors) => {
                    let sample: Vec<String> = vectors.iter().take(5).map(|v| v.to_json()).collect();
                    (
                        false,
                        format!(
                            "{{\"status\":\"PASS\",\"module\":\"{}\",\"function\":\"{}\",\"cases_executed\":{},\"sample_vectors\":[{}]}}",
                            json_esc(&mod_name),
                            json_esc(fn_name),
                            vectors.len(),
                            sample.join(",")
                        ),
                    )
                }
                Err(e) => (
                    true,
                    format!("{{\"status\":\"ORACLE_FAIL\",\"message\":\"{}\"}}", json_esc(&e)),
                ),
            }
        }
        "nytro_list_stdlib" => (false, stdlib_catalog_json(get_s("category"))),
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

    fn as_bool(&self) -> Option<bool> {
        match self {
            JsonVal::Bool(b) => Some(*b),
            _ => None,
        }
    }

    fn as_u64(&self) -> Option<u64> {
        match self {
            JsonVal::Num(n) => n.parse::<u64>().ok(),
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

    fn parse_hex4(&mut self) -> Result<u32, ()> {
        if self.i + 4 > self.b.len() {
            return Err(());
        }
        let hex = std::str::from_utf8(&self.b[self.i..self.i + 4]).map_err(|_| ())?;
        let code = u32::from_str_radix(hex, 16).map_err(|_| ())?;
        self.i += 4;
        Ok(code)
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
                        let code = self.parse_hex4()?;
                        let scalar = if (0xD800..=0xDBFF).contains(&code) {
                            // High surrogate: must be followed by \uXXXX low surrogate
                            if self.i + 2 > self.b.len()
                                || self.b[self.i] != b'\\'
                                || self.b[self.i + 1] != b'u'
                            {
                                return Err(());
                            }
                            self.i += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(());
                            }
                            0x10000 + (((code - 0xD800) << 10) | (low - 0xDC00))
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return Err(());
                        } else {
                            code
                        };
                        let c = char::from_u32(scalar).ok_or(())?;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_utf16_surrogate_pairs_and_ping() {
        let obj = parse_json_object(r#"{"s":"hello \uD83D\uDE80 world"}"#).expect("valid surrogate JSON");
        assert_eq!(obj.get("s").and_then(|v| v.as_str()), Some("hello 🚀 world"));

        let ping = handle_rpc(r#"{"jsonrpc":"2.0","id":7,"method":"ping"}"#).expect("ping reply");
        assert!(ping.contains("\"id\":7") && ping.contains("\"result\":{}"));
    }

    #[test]
    fn negotiates_protocol_and_serves_resources_and_prompts() {
        let init = handle_rpc(
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26"}}"#,
        )
        .expect("init reply");
        assert!(init.contains("\"protocolVersion\":\"2025-03-26\""));
        assert!(init.contains("\"resources\"") && init.contains("\"prompts\""));

        let res = handle_rpc(
            r#"{"jsonrpc":"2.0","id":2,"method":"resources/read","params":{"uri":"nytro://guide/quickstart"}}"#,
        )
        .expect("resource read");
        assert!(res.contains("@verified") && res.contains("requires("));

        let pr = handle_rpc(
            r#"{"jsonrpc":"2.0","id":3,"method":"prompts/get","params":{"name":"quant_kernel","arguments":{"task":"rolling VWAP"}}}"#,
        )
        .expect("prompt get");
        assert!(pr.contains("rolling VWAP") && pr.contains("strict_fp"));
    }
}
