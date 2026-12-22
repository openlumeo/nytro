#!/usr/bin/env python3
"""Live Security Gate `sec2`: `pyrattle-mcp` Path Traversal, Symlink, Toolchain Injection & Parser Hardening.

Runs the real compiled `target/release/pyrattle-mcp` binary (zero hardcoded user paths,
zero swallowed errors) and asserts non-empty JSON-RPC 2.0 responses rejecting:
  1. Parent directory traversal (`..`) in `cert_path`, `pyvir_path`, `out_dir`
  2. Symlink escape attempts (`./evil_link -> /etc/hosts`)
  3. Compiler `-I` / linker injection via `python_include` / `runtime_lib` overrides
  4. Deep JSON nesting (`5000` brackets -> clean `-32700` parse error, no SIGABRT crash)
  5. Malformed numeric JSON-RPC `id` (`1--2` -> clean `-32700` parse error)
  6. Accepts syntactically safe relative paths inside cwd (reaches cert/audit stage cleanly)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MCP_BIN = ROOT / "target" / "release" / ("pyrattle-mcp.exe" if os.name == "nt" else "pyrattle-mcp")


def send_raw_rpc(raw_line: str, cwd: Path | None = None) -> tuple[int, dict]:
    assert MCP_BIN.is_file(), f"Missing compiled MCP binary: {MCP_BIN} (run cargo build --release)"
    proc = subprocess.run(
        [str(MCP_BIN)],
        input=raw_line + "\n",
        text=True,
        capture_output=True,
        cwd=str(cwd or ROOT),
        timeout=15,
    )
    assert proc.returncode == 0, f"pyrattle-mcp exited rc={proc.returncode}, stderr={proc.stderr!r}"
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
    assert lines, f"pyrattle-mcp produced no JSON-RPC response; stdout={proc.stdout!r}, stderr={proc.stderr!r}"
    return proc.returncode, json.loads(lines[0])


def call_tool(tool_name: str, arguments: dict, cwd: Path | None = None) -> tuple[bool, str]:
    req = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": tool_name, "arguments": arguments},
    }
    _, resp = send_raw_rpc(json.dumps(req), cwd=cwd)
    assert "result" in resp, f"Expected JSON-RPC result, got {resp}"
    res = resp["result"]
    content = res.get("content", [])
    assert isinstance(content, list) and len(content) >= 1, f"Empty MCP content: {resp}"
    text = content[0].get("text", "")
    assert text, f"Empty MCP text payload: {resp}"
    return bool(res.get("isError", False)), text


def main() -> int:
    print("=== PyRattle sec2: Live `pyrattle-mcp` Hardening & Path Traversal Gate ===")

    # 1. Parent traversal (`..`) blocked on all 3 path parameters
    for tool, args in (
        ("pyrattle_check_cert", {"cert_path": "../../../../etc/passwd", "pyvir_path": "ok.pyvir"}),
        ("pyrattle_check_cert", {"cert_path": "ok.pyrcert", "pyvir_path": "../../etc/passwd"}),
        ("pyrattle_build", {"module_name": "evil_mod", "source": "def f(): pass", "out_dir": "../../../tmp/escape"}),
    ):
        is_err, txt = call_tool(tool, args)
        assert is_err and ("unsafe path" in txt.lower() or "traversal" in txt.lower()), (
            f"Traversal not rejected for {tool} {args}: is_err={is_err}, txt={txt}"
        )
    print("  [PASS] Parent directory (`..`) traversal blocked on cert_path, pyvir_path, out_dir")

    # 2. Symlink escape blocked
    with tempfile.TemporaryDirectory(prefix="pyrattle_mcp_sec2_") as td:
        td_path = Path(td)
        target = td_path / "secret.txt"
        target.write_text("SECRET_CONTENT", encoding="utf-8")
        link = td_path / "evil_link.pyrcert"
        os.symlink(str(target), str(link))
        good_vir = td_path / "good.pyvir"
        good_vir.write_text("pyvir v1 module m\n", encoding="utf-8")

        is_err, txt = call_tool(
            "pyrattle_check_cert",
            {"cert_path": "evil_link.pyrcert", "pyvir_path": "good.pyvir"},
            cwd=td_path,
        )
        assert is_err and ("unsafe path" in txt.lower() or "symlink" in txt.lower()), (
            f"Symlink escape not rejected: is_err={is_err}, txt={txt}"
        )
        assert "SECRET_CONTENT" not in txt
    print("  [PASS] Relative symlink escape blocked")

    # 3. Compiler `-I` / `runtime_lib` toolchain injection blocked by default
    with tempfile.TemporaryDirectory(prefix="pyrattle_mcp_tc_") as td:
        is_err, txt = call_tool(
            "pyrattle_build",
            {
                "module_name": "ok_mod",
                "source": "def f(x: i64) -> i64:\n    return x\n",
                "out_dir": td,
                "python_include": "/tmp/attacker_inc",
            },
        )
        assert is_err and "SECURITY_DENIED" in txt, f"python_include override not blocked: {txt}"
        is_err2, txt2 = call_tool(
            "pyrattle_build",
            {
                "module_name": "ok_mod",
                "source": "def f(x: i64) -> i64:\n    return x\n",
                "out_dir": td,
                "runtime_lib": "/tmp/attacker.a",
            },
        )
        assert is_err2 and "SECURITY_DENIED" in txt2, f"runtime_lib override not blocked: {txt2}"
    print("  [PASS] Custom python_include & runtime_lib toolchain injection blocked (SECURITY_DENIED)")

    # 4. Deep JSON nesting & malformed numeric id handled cleanly without crashing
    deep_payload = '{"jsonrpc":"2.0","id":1,"method":"initialize","params":' + ("[" * 5000) + ("]" * 5000) + "}"
    _, resp_deep = send_raw_rpc(deep_payload)
    assert resp_deep.get("error", {}).get("code") == -32700, f"Unexpected deep JSON response: {resp_deep}"

    bad_id_payload = '{"jsonrpc":"2.0","id":1--2,"method":"initialize"}'
    _, resp_id = send_raw_rpc(bad_id_payload)
    assert resp_id.get("error", {}).get("code") == -32700, f"Unexpected malformed id response: {resp_id}"
    print("  [PASS] Deep JSON nesting (5000 levels) & malformed numeric id safely rejected (-32700)")

    # 5. Safe relative path accepted by path validator (reaches cert parser cleanly)
    with tempfile.TemporaryDirectory(prefix="pyrattle_mcp_rel_") as td:
        td_path = Path(td)
        (td_path / "a.pyrcert").write_text("not a cert\n", encoding="utf-8")
        (td_path / "a.pyvir").write_text("pyvir v1 module a\n", encoding="utf-8")
        is_err, txt = call_tool(
            "pyrattle_check_cert",
            {"cert_path": "a.pyrcert", "pyvir_path": "a.pyvir"},
            cwd=td_path,
        )
        assert is_err and "unsafe path" not in txt.lower() and "REJECTED" in txt, (
            f"Safe relative path wrongly rejected by path check: {txt}"
        )
    print("  [PASS] Safe relative path passed path check and reached pyrattle-check TCB")
    print("\nALL sec2 MCP HARDENING & PATH TRAVERSAL TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
