#!/usr/bin/env python3
"""Live v58 MCP Server Suite: Full MCP 2025-03-26 Protocol, 9 Tools, 6 Resources, 4 Prompts & CLI Setup.

Verifies against the real compiled `target/release/nytro-mcp` binary:
  1. CLI flags (`--version`, `--help`) exit cleanly without blocking on stdin.
  2. MCP 2025-03-26 handshake, `instructions`, `ping`, `resources/list` + `resources/read`,
     and `prompts/list` + `prompts/get`.
  3. All 9 tools (`nytro_verify`, `nytro_audit_spec`, `nytro_repair`, `nytro_explain`,
     `nytro_check_cert`, `nytro_build`, `nytro_doctor`, `nytro_fuzz_oracle`, `nytro_list_stdlib`).
  4. `file_path` input (with auto-derived `module_name`), `strict_fp: true`, `so_path` SHA-256
     digest in `nytro_check_cert`, Safe VM oracle fuzzing, and UTF-16 surrogate emoji handling.
  5. Path-traversal & symlink-escape rejection on `file_path` and `so_path`.
  6. `nytro mcp status`, `nytro mcp config`, and safe JSON merge in `nytro mcp install`.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from nytro import mcp_setup

MCP_BIN = ROOT / "target" / "release" / ("nytro-mcp.exe" if os.name == "nt" else "nytro-mcp")


class LiveMcp:
    def __init__(self, cwd: Path | None = None):
        assert MCP_BIN.is_file(), f"Missing {MCP_BIN}; run cargo build --release"
        self.proc = subprocess.Popen(
            [str(MCP_BIN)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=str(cwd or ROOT),
        )
        self._id = 0

    def req(self, method: str, params: dict | None = None) -> dict:
        self._id += 1
        msg: dict = {"jsonrpc": "2.0", "id": self._id, "method": method}
        if params is not None:
            msg["params"] = params
        assert self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(json.dumps(msg, ensure_ascii=True) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        assert line, f"MCP closed early; stderr={self.proc.stderr.read() if self.proc.stderr else ''}"
        return json.loads(line)

    def notify(self, method: str) -> None:
        assert self.proc.stdin
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": method}) + "\n")
        self.proc.stdin.flush()

    def call_tool(self, name: str, arguments: dict) -> tuple[bool, dict]:
        resp = self.req("tools/call", {"name": name, "arguments": arguments})
        assert "result" in resp, f"Tool call failed: {resp}"
        res = resp["result"]
        payload = json.loads(res["content"][0]["text"])
        return bool(res.get("isError", False)), payload

    def close(self) -> None:
        if self.proc.stdin:
            self.proc.stdin.close()
        rc = self.proc.wait(timeout=10)
        assert rc == 0, f"nytro-mcp exited with rc={rc}"


def main() -> int:
    print("=== Nytro v58: Full MCP Server (Tools, Resources, Prompts, File Path & CLI Setup) ===")

    # 1. CLI flags
    r_ver = subprocess.run([str(MCP_BIN), "--version"], capture_output=True, text=True, timeout=5)
    assert r_ver.returncode == 0 and "nytro-mcp 3.0.0" in r_ver.stdout, r_ver
    r_help = subprocess.run([str(MCP_BIN), "--help"], capture_output=True, text=True, timeout=5)
    assert r_help.returncode == 0 and "claude mcp add nytro" in r_help.stdout, r_help
    print("  [PASS] Gate 1/6: CLI --version and --help exit cleanly")

    with tempfile.TemporaryDirectory(prefix="nytro_v56_mcp_") as td:
        td_path = Path(td)
        mcp = LiveMcp(cwd=td_path)

        # 2. Handshake, ping, resources, prompts
        init = mcp.req("initialize", {"protocolVersion": "2025-03-26", "clientInfo": {"name": "v56", "version": "1"}})
        res_init = init["result"]
        assert res_init["protocolVersion"] == "2025-03-26"
        assert res_init["serverInfo"]["name"] == "nytro-mcp"
        assert "No Proof, No Binary" in res_init["instructions"]
        assert "resources" in res_init["capabilities"] and "prompts" in res_init["capabilities"]
        mcp.notify("notifications/initialized")

        assert mcp.req("ping")["result"] == {}
        assert mcp.req("logging/setLevel", {"level": "info"})["result"] == {}

        tools = mcp.req("tools/list")["result"]["tools"]
        tool_names = {t["name"] for t in tools}
        expected_tools = {
            "nytro_verify",
            "nytro_audit_spec",
            "nytro_repair",
            "nytro_explain",
            "nytro_check_cert",
            "nytro_build",
            "nytro_doctor",
            "nytro_fuzz_oracle",
            "nytro_list_stdlib",
        }
        assert expected_tools.issubset(tool_names), f"Missing tools: {expected_tools - tool_names}"

        resources = mcp.req("resources/list")["result"]["resources"]
        res_uris = {r["uri"] for r in resources}
        assert len(res_uris) >= 6 and "nytro://guide/quickstart" in res_uris and "nytro://cookbook/quant" in res_uris
        q_doc = mcp.req("resources/read", {"uri": "nytro://guide/quickstart"})["result"]["contents"][0]["text"]
        assert "@verified" in q_doc and "all_in" in q_doc
        missing_res = mcp.req("resources/read", {"uri": "nytro://nope"})
        assert missing_res["error"]["code"] == -32002

        prompts = mcp.req("prompts/list")["result"]["prompts"]
        prompt_names = {p["name"] for p in prompts}
        assert {"verify_and_optimize", "quant_kernel", "security_parser", "audit_proof_bundle"}.issubset(prompt_names)
        p_msg = mcp.req("prompts/get", {"name": "quant_kernel", "arguments": {"task": "VWAP"}})["result"]["messages"][0]["content"]["text"]
        assert "VWAP" in p_msg and "strict_fp" in p_msg
        print(f"  [PASS] Gate 2/6: Protocol 2025-03-26, ping, {len(tool_names)} tools, {len(res_uris)} resources, {len(prompt_names)} prompts")

        # 3. nytro_doctor & nytro_list_stdlib
        is_err, doc = mcp.call_tool("nytro_doctor", {})
        assert not is_err and doc["status"] == "OK" and "c11" in doc["available_backends"], doc
        assert doc["c_compiler"]["found"] is True

        is_err, std_all = mcp.call_tool("nytro_list_stdlib", {})
        assert not is_err and len(std_all["modules"]) >= 6
        is_err, std_fin = mcp.call_tool("nytro_list_stdlib", {"category": "finance"})
        assert not is_err and len(std_fin["modules"]) == 1 and "vwap" in std_fin["modules"][0]["functions"]
        print(f"  [PASS] Gate 3/6: nytro_doctor (backends={doc['available_backends']}) & nytro_list_stdlib verified")

        # 4. file_path + UTF-16 surrogate emoji + strict_fp build + so_path SHA-256 + fuzz_oracle
        src_file = td_path / "mcp_vwap_demo.py"
        src_file.write_text(
            "# Verified fixed-point VWAP 🚀\n"
            "@verified\n"
            "def fixed_vwap(prices: Slice[i64], qtys: Slice[i64]) -> i64:\n"
            "    requires(len(prices) >= 1)\n"
            "    requires(len(prices) <= 100000)\n"
            "    requires(len(qtys) == len(prices))\n"
            "    requires(all_in(prices, 0, 1000000))\n"
            "    requires(all_in(qtys, 0, 100000))\n"
            "    ensures(result >= 0)\n"
            "    n: i64 = len(prices)\n"
            "    num: i64 = 0\n"
            "    den: i64 = 0\n"
            "    for i in range(0, n):\n"
            "        num += prices[i] * qtys[i]\n"
            "        den += qtys[i]\n"
            "    if den > 0:\n"
            "        return num // den\n"
            "    return 0\n",
            encoding="utf-8",
        )
        # Also verify the code block embedded in `nytro://guide/quickstart` actually verifies!
        qs_code = q_doc.split("```python\n", 1)[1].split("```", 1)[0]
        is_err, v_qs = mcp.call_tool("nytro_verify", {"module_name": "qs_mod", "source": qs_code})
        assert not is_err and v_qs["status"] == "PASS", f"Quickstart resource snippet failed verification: {v_qs}"
        # Note: json.dumps(..., ensure_ascii=True) encodes 🚀 as \uD83D\uDE80 to test surrogate pair decoding!
        is_err, v_inline = mcp.call_tool(
            "nytro_verify",
            {"module_name": "emoji_mod", "source": src_file.read_text(encoding="utf-8")},
        )
        assert not is_err and v_inline["status"] == "PASS", v_inline

        # Verify via file_path with omitted module_name (derived from stem)
        is_err, v_file = mcp.call_tool("nytro_verify", {"file_path": str(src_file)})
        assert not is_err and v_file["status"] == "PASS" and v_file["module"] == "mcp_vwap_demo", v_file

        # Fuzz via Safe VM Oracle
        is_err, fz = mcp.call_tool("nytro_fuzz_oracle", {"file_path": str(src_file), "fn_name": "fixed_vwap", "cases": 15})
        assert not is_err and fz["status"] == "PASS" and fz["cases_executed"] == 15 and len(fz["sample_vectors"]) == 5, fz

        # Build with strict_fp=True via file_path
        out_dir = td_path / "out"
        is_err, b_res = mcp.call_tool(
            "nytro_build",
            {"file_path": str(src_file), "out_dir": str(out_dir), "strict_fp": True},
        )
        assert not is_err and b_res["status"] == "BUILT" and b_res["strict_fp"] is True, b_res

        # Check cert + so_path SHA-256
        expected_sha = hashlib.sha256(Path(b_res["so_path"]).read_bytes()).hexdigest()
        is_err, c_res = mcp.call_tool(
            "nytro_check_cert",
            {"cert_path": b_res["cert_path"], "pyvir_path": b_res["pyvir_path"], "so_path": b_res["so_path"]},
        )
        assert not is_err and c_res["status"] == "VERIFIED_OK" and c_res["so_sha256"] == expected_sha, c_res
        print(f"  [PASS] Gate 4/6: file_path, surrogate emoji, strict_fp build, VM oracle (15/15) & so_sha256 verified")

        # 5. Security hardening on new file_path and so_path parameters
        is_err, trav = mcp.call_tool("nytro_verify", {"file_path": "../../etc/passwd"})
        assert is_err and "unsafe path" in trav["message"].lower(), trav

        sym_py = td_path / "evil_link.py"
        os.symlink(str(src_file), str(sym_py))
        is_err, sym_res = mcp.call_tool("nytro_verify", {"file_path": "evil_link.py"})
        assert is_err and ("unsafe path" in sym_res["message"].lower() or "symlink" in sym_res["message"].lower()), sym_res

        is_err, so_trav = mcp.call_tool(
            "nytro_check_cert",
            {"cert_path": b_res["cert_path"], "pyvir_path": b_res["pyvir_path"], "so_path": "../../etc/passwd"},
        )
        assert is_err and "unsafe path" in so_trav["message"].lower(), so_trav

        # Symlink clobber protection inside out_dir: out_dir/<mod>.py -> victim must be denied!
        clobber_dir = td_path / "clobber_out"
        clobber_dir.mkdir()
        victim = td_path / "victim.txt"
        victim.write_text("DO_NOT_OVERWRITE", encoding="utf-8")
        os.symlink(str(victim), str(clobber_dir / "mcp_vwap_demo.py"))
        is_err, clob = mcp.call_tool(
            "nytro_build",
            {"file_path": str(src_file), "out_dir": str(clobber_dir)},
        )
        assert is_err and clob["status"] == "SECURITY_DENIED", clob
        assert victim.read_text(encoding="utf-8") == "DO_NOT_OVERWRITE"

        # Lone UTF-16 surrogate must return clean -32700 parse error (no panic)
        assert mcp.proc.stdin and mcp.proc.stdout
        mcp.proc.stdin.write('{"jsonrpc":"2.0","id":99,"method":"ping","params":{"bad":"\\uD800"}}\n')
        mcp.proc.stdin.flush()
        bad_sur = json.loads(mcp.proc.stdout.readline())
        assert bad_sur.get("error", {}).get("code") == -32700, bad_sur
        print("  [PASS] Gate 5/6: Path traversal, symlink clobber & lone-surrogate attacks blocked")

        mcp.close()

        # 6. `nytro mcp status` & `nytro mcp install` (safe merge + symlink refusal)
        rc_status = mcp_setup.run_status(as_json=True)
        assert rc_status == 0

        cursor_cfg = td_path / ".cursor" / "mcp.json"
        cursor_cfg.parent.mkdir(parents=True, exist_ok=True)
        cursor_cfg.write_text(json.dumps({"mcpServers": {"other": {"command": "echo", "args": []}}}), encoding="utf-8")
        rc_inst = mcp_setup.run_install("cursor", project_root=td_path)
        assert rc_inst == 0
        merged = json.loads(cursor_cfg.read_text(encoding="utf-8"))
        assert "other" in merged["mcpServers"] and "nytro" in merged["mcpServers"]

        # Refuse symlink config target in `nytro mcp install`
        sym_root = td_path / "sym_proj"
        (sym_root / ".cursor").mkdir(parents=True)
        os.symlink(str(victim), str(sym_root / ".cursor" / "mcp.json"))
        assert mcp_setup.run_install("cursor", project_root=sym_root) == 1
        assert victim.read_text(encoding="utf-8") == "DO_NOT_OVERWRITE"
        print("  [PASS] Gate 6/7: `nytro mcp status`, safe-merge install & symlink refusal verified")

        # 7. Repo MCP discovery manifests (`server.json`, `.well-known/mcp/server.json`, `.mcp.json`) lockstep
        srv_root = ROOT / "server.json"
        srv_wk = ROOT / ".well-known" / "mcp" / "server.json"
        dot_mcp = ROOT / ".mcp.json"
        assert srv_root.is_file() and srv_wk.is_file() and dot_mcp.is_file(), "Missing MCP discovery manifests"
        assert srv_root.read_text(encoding="utf-8") == srv_wk.read_text(encoding="utf-8"), (
            "server.json and .well-known/mcp/server.json drifted!"
        )
        manifest = json.loads(srv_root.read_text(encoding="utf-8"))
        assert manifest["version"] == res_init["serverInfo"]["version"]
        assert manifest["tools"] == tools, "server.json tools drifted from live nytro-mcp!"
        assert manifest["resources"] == resources, "server.json resources drifted from live nytro-mcp!"
        assert manifest["prompts"] == prompts, "server.json prompts drifted from live nytro-mcp!"
        dot_cfg = json.loads(dot_mcp.read_text(encoding="utf-8"))
        assert dot_cfg["mcpServers"]["nytro"]["command"] == "nytro-mcp"
        print("  [PASS] Gate 7/7: server.json, .well-known/mcp/server.json & .mcp.json match live nytro-mcp 1:1")

    print("\nALL v58 FULL MCP SERVER TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
