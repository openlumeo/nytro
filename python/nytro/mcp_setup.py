"""Zero-dependency `nytro mcp` CLI helper for configuring, testing & running `nytro-mcp`.

Subcommands:
  nytro mcp serve                         Start the stdio JSON-RPC 2.0 MCP server (`nytro-mcp`)
  nytro mcp status [--json]               Run live initialize + ping + tools/resources/prompts check
  nytro mcp config [--client <name>]      Print exact MCP setup command / JSON snippet
  nytro mcp install --client <name>       Safely write/merge Nytro MCP config for a client
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from nytro import _bin_path

CLIENTS = ("claude-code", "cursor", "gemini", "codex", "vscode", "claude-desktop", "json")


def _resolve_mcp_command() -> str:
    """Prefer `nytro-mcp` on PATH when installed via pip; fall back to bundled binary path."""
    on_path = shutil.which("nytro-mcp")
    if on_path:
        return "nytro-mcp"
    return _bin_path("nytro-mcp")


def _client_config_path(client: str, *, project_root: Path | None = None) -> Path | None:
    home = Path.home()
    root = project_root or Path.cwd()
    if client == "cursor":
        return root / ".cursor" / "mcp.json"
    if client == "vscode":
        return root / ".vscode" / "mcp.json"
    if client == "gemini":
        return home / ".gemini" / "settings.json"
    if client == "claude-desktop":
        if sys.platform == "darwin":
            return home / "Library" / "Application Support" / "Claude" / "claude_desktop_config.json"
        if os.name == "nt":
            appdata = os.environ.get("APPDATA", str(home / "AppData" / "Roaming"))
            return Path(appdata) / "Claude" / "claude_desktop_config.json"
        return home / ".config" / "Claude" / "claude_desktop_config.json"
    return None


def _build_config_snippet(client: str, cmd: str) -> dict[str, Any]:
    if client == "vscode":
        return {"servers": {"nytro": {"type": "stdio", "command": cmd, "args": []}}}
    return {"mcpServers": {"nytro": {"command": cmd, "args": []}}}


def run_status(*, as_json: bool = False) -> int:
    mcp_bin = _bin_path("nytro-mcp")
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "ping"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 4, "method": "resources/list"},
        {"jsonrpc": "2.0", "id": 5, "method": "prompts/list"},
    ]
    payload = "\n".join(json.dumps(r) for r in requests) + "\n"
    proc = subprocess.run(
        [mcp_bin],
        input=payload,
        text=True,
        capture_output=True,
        timeout=15,
    )
    if proc.returncode != 0:
        err = {"ok": False, "binary": mcp_bin, "returncode": proc.returncode, "stderr": proc.stderr.strip()}
        if as_json:
            print(json.dumps(err, indent=2))
        else:
            print(f"[FAIL] nytro-mcp exited with rc={proc.returncode}: {proc.stderr.strip()}", file=sys.stderr)
        return 1

    replies: dict[int, dict[str, Any]] = {}
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        msg = json.loads(line)
        if "id" in msg and isinstance(msg["id"], int):
            replies[msg["id"]] = msg

    init_res = replies.get(1, {}).get("result", {})
    ping_ok = replies.get(2, {}).get("result") == {}
    tools = [t["name"] for t in replies.get(3, {}).get("result", {}).get("tools", [])]
    resources = [r["uri"] for r in replies.get(4, {}).get("result", {}).get("resources", [])]
    prompts = [p["name"] for p in replies.get(5, {}).get("result", {}).get("prompts", [])]

    report = {
        "ok": bool(init_res.get("serverInfo") and ping_ok and tools),
        "binary": mcp_bin,
        "server": init_res.get("serverInfo", {}),
        "protocolVersion": init_res.get("protocolVersion"),
        "ping": ping_ok,
        "tools": tools,
        "resources": resources,
        "prompts": prompts,
    }
    if as_json:
        print(json.dumps(report, indent=2))
    else:
        srv = report["server"]
        print(f"nytro-mcp v{srv.get('version', '?')} ({mcp_bin})")
        print(f"  Protocol:  {report['protocolVersion']}  |  Ping: {'OK' if ping_ok else 'FAIL'}")
        print(f"  Tools ({len(tools)}):     {', '.join(tools)}")
        print(f"  Resources ({len(resources)}): {', '.join(resources)}")
        print(f"  Prompts ({len(prompts)}):   {', '.join(prompts)}")
    return 0 if report["ok"] else 1


def run_config(client: str) -> int:
    cmd = _resolve_mcp_command()
    if client == "claude-code":
        print(f"claude mcp add nytro -- {cmd}")
        return 0
    if client == "codex":
        print(f"codex mcp add nytro -- {cmd}")
        return 0
    snippet = _build_config_snippet(client, cmd)
    path = _client_config_path(client)
    if path is not None:
        print(f"# Add to {path}")
    print(json.dumps(snippet, indent=2))
    return 0


def run_install(client: str, *, dry_run: bool = False, project_root: Path | None = None) -> int:
    cmd = _resolve_mcp_command()
    if client in ("claude-code", "codex"):
        cli_bin = "claude" if client == "claude-code" else "codex"
        args = [cli_bin, "mcp", "add", "nytro", "--", cmd]
        if dry_run:
            print(" ".join(args))
            return 0
        if not shutil.which(cli_bin):
            print(
                f"`{cli_bin}` CLI not found on PATH. Run this once `{cli_bin}` is installed:\n  {' '.join(args)}",
                file=sys.stderr,
            )
            return 1
        res = subprocess.run(args)
        return res.returncode

    cfg_path = _client_config_path(client, project_root=project_root)
    if cfg_path is None:
        print(f"Client `{client}` does not have a fixed config file path; use `nytro mcp config --client json`.", file=sys.stderr)
        return 2

    if cfg_path.is_symlink():
        print(f"Refusing to modify symlink config path: {cfg_path}", file=sys.stderr)
        return 1

    existing: dict[str, Any] = {}
    if cfg_path.is_file():
        try:
            existing = json.loads(cfg_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            print(f"Refusing to overwrite invalid JSON in {cfg_path}: {exc}", file=sys.stderr)
            return 1
        if not isinstance(existing, dict):
            print(f"Refusing to overwrite non-object JSON in {cfg_path}", file=sys.stderr)
            return 1

    snippet = _build_config_snippet(client, cmd)
    top_key = "servers" if client == "vscode" else "mcpServers"
    section = existing.get(top_key)
    if not isinstance(section, dict):
        section = {}
    section["nytro"] = snippet[top_key]["nytro"]
    existing[top_key] = section
    rendered = json.dumps(existing, indent=2) + "\n"

    if dry_run:
        print(f"# Target: {cfg_path}")
        print(rendered, end="")
        return 0

    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".nytro_mcp_", suffix=".tmp", dir=str(cfg_path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(rendered)
        os.replace(tmp_name, cfg_path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    print(f"Installed Nytro MCP server into {cfg_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="nytro mcp",
        description="Run, test, or configure the Nytro MCP server (`nytro-mcp`) for AI coding agents.",
    )
    sub = parser.add_subparsers(dest="subcmd")

    sub.add_parser("serve", help="Start the stdio JSON-RPC 2.0 MCP server (`nytro-mcp`).")

    p_status = sub.add_parser("status", help="Run a live JSON-RPC health check against `nytro-mcp`.")
    p_status.add_argument("--json", action="store_true", help="Print machine-readable JSON status.")

    p_cfg = sub.add_parser("config", help="Print the MCP setup command or JSON config for a client.")
    p_cfg.add_argument("--client", choices=CLIENTS, default="claude-code", help="Target AI client.")

    p_inst = sub.add_parser("install", help="Install Nytro MCP config into an AI client.")
    p_inst.add_argument("--client", choices=CLIENTS, required=True, help="Target AI client.")
    p_inst.add_argument("--dry-run", action="store_true", help="Print changes without writing files.")

    ns = parser.parse_args(argv)
    if ns.subcmd in (None, "status"):
        return run_status(as_json=getattr(ns, "json", False))
    if ns.subcmd == "serve":
        bin_file = _bin_path("nytro-mcp")
        os.execv(bin_file, [bin_file])
    if ns.subcmd == "config":
        return run_config(ns.client)
    if ns.subcmd == "install":
        return run_install(ns.client, dry_run=ns.dry_run)
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
