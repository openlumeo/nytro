#!/usr/bin/env python3
"""PyRattle v33 (Priority #2 — IDE DX): Built-in `pyrattle lsp` Language Server Suite.

Verifies the zero-dependency LSP 3.17 stdio server (`pyrattle lsp`) end-to-end:
  Gate 1: `initialize` / `initialized` handshake & advertised capabilities.
  Gate 2: Non-`@verified` Python file publishes zero false diagnostics (`[]`).
  Gate 3: Buggy `@verified` kernels publish exact LSP diagnostics with live Z3 concrete
          counterexamples, failing CodeLens, and Markdown Hover cards.
  Gate 4: `textDocument/codeAction` returns a preferred 1-click `quickfix` `WorkspaceEdit`
          (TCB-certified by `pyrattle-check`); applying it via `didChange` clears diagnostics
          to `[]` and updates CodeLens & Hover to `✓ PyRattle Verified` (`witnesses_bound=true`).
  Gate 5: `didClose` clears diagnostics, `shutdown`/`exit` returns exit code 0, and
          `editors/vscode/package.json` manifest is valid.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parent.parent


class LspClient:
    def __init__(self, cli_bin: Path) -> None:
        self.proc = subprocess.Popen(
            [str(cli_bin), "lsp"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self._next_id = 1

    def send(self, payload: Dict[str, Any]) -> None:
        raw = json.dumps(payload).encode("utf-8")
        header = f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii")
        assert self.proc.stdin is not None
        self.proc.stdin.write(header + raw)
        self.proc.stdin.flush()

    def recv(self) -> Dict[str, Any]:
        assert self.proc.stdout is not None
        content_len: Optional[int] = None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                stderr_txt = self.proc.stderr.read().decode("utf-8", errors="replace") if self.proc.stderr else ""
                raise RuntimeError(f"LSP server closed stdout unexpectedly. stderr={stderr_txt}")
            s = line.decode("ascii", errors="replace").strip()
            if not s:
                if content_len is not None:
                    break
                continue
            if s.lower().startswith("content-length:"):
                content_len = int(s.split(":", 1)[1].strip())
        body = self.proc.stdout.read(content_len)
        return json.loads(body.decode("utf-8"))

    def request(self, method: str, params: Dict[str, Any]) -> Dict[str, Any]:
        rid = self._next_id
        self._next_id += 1
        self.send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
        while True:
            msg = self.recv()
            if msg.get("id") == rid:
                return msg

    def notify(self, method: str, params: Dict[str, Any]) -> None:
        self.send({"jsonrpc": "2.0", "method": method, "params": params})

    def close(self) -> int:
        res = self.request("shutdown", {})
        assert res["result"] is None
        self.notify("exit", {})
        return self.proc.wait(timeout=5)


def main() -> None:
    print("=== PyRattle v33 (Priority #2 / IDE DX): Built-in `pyrattle lsp` Server ===")
    cli = ROOT / "target" / "release" / "pyrattle"
    assert cli.is_file(), f"Missing {cli}; run `cargo build --release`"

    lsp = LspClient(cli)

    # Gate 1: LSP 3.17 Handshake
    print("[Gate 1/5] LSP 3.17 `initialize` / `initialized` handshake...")
    init = lsp.request("initialize", {"processId": None, "rootUri": None, "capabilities": {}})
    caps = init["result"]["capabilities"]
    info = init["result"]["serverInfo"]
    assert info["name"] == "pyrattle-lsp", info
    assert caps["textDocumentSync"] == 1
    assert caps["hoverProvider"] is True
    assert caps["codeActionProvider"]["codeActionKinds"] == ["quickfix"]
    assert "codeLensProvider" in caps
    lsp.notify("initialized", {})
    print(f"  PASS: `pyrattle-lsp` v{info['version']} initialized (hover, codeLens, quickfix)")

    # Gate 2: Non-@verified regular Python file produces zero noise
    print("[Gate 2/5] Regular Python file (no `@verified`) produces empty diagnostics...")
    plain_uri = "file:///tmp/plain_script.py"
    lsp.notify(
        "textDocument/didOpen",
        {
            "textDocument": {
                "uri": plain_uri,
                "languageId": "python",
                "version": 1,
                "text": "def hello(x):\n    return x + 1\n",
            }
        },
    )
    diag_plain = lsp.recv()
    assert diag_plain["method"] == "textDocument/publishDiagnostics"
    assert diag_plain["params"]["uri"] == plain_uri
    assert diag_plain["params"]["diagnostics"] == []
    print("  PASS: Non-`@verified` Python file published `diagnostics: []`")

    # Gate 3: Buggy @verified kernel -> live Z3 concrete counterexample + CodeLens + Hover
    print("[Gate 3/5] Buggy `@verified` kernel -> Z3 counterexample diagnostic, CodeLens & Hover...")
    buggy_uri = "file:///tmp/buggy_ml_kernel.py"
    buggy_src = (
        "from pyrattle import Slice, MutSlice, f64, sqrt, requires, verified\n\n"
        "@verified\n"
        "def scale_norm(x: Slice[f64], out: Slice[f64], eps: f64) -> None:\n"
        "    requires(len(x) >= 1)\n"
        "    n: i64 = len(x)\n"
        "    s: f64 = 0.0\n"
        "    for i in range(0, n):\n"
        "        s += x[i] * x[i]\n"
        "    inv: f64 = 1.0 / sqrt(s / f64(n) + eps)\n"
        "    for i in range(0, n):\n"
        "        out[i] = x[i] * inv\n"
    )
    lsp.notify(
        "textDocument/didOpen",
        {
            "textDocument": {
                "uri": buggy_uri,
                "languageId": "python",
                "version": 1,
                "text": buggy_src,
            }
        },
    )
    diag_bug = lsp.recv()
    assert diag_bug["method"] == "textDocument/publishDiagnostics"
    diags = diag_bug["params"]["diagnostics"]
    assert len(diags) == 1, diags
    d0 = diags[0]
    assert d0["severity"] == 1 and d0["source"] == "pyrattle"
    assert d0["code"] in ("SQRT_DOMAIN", "IMMUTABLE_WRITE", "OUT_OF_BOUNDS"), d0

    # Also test an OOB file that triggers a concrete Z3 `(get-model)` counterexample
    oob_uri = "file:///tmp/oob_demo.py"
    oob_src = (
        "from pyrattle import Slice, MutSlice, f64, requires, verified\n\n"
        "@verified\n"
        "def copy_oob(a: Slice[f64], out: MutSlice[f64]) -> None:\n"
        "    requires(len(a) >= 1)\n"
        "    for i in range(0, len(a)):\n"
        "        out[i] = a[i]\n"
    )
    lsp.notify(
        "textDocument/didOpen",
        {
            "textDocument": {
                "uri": oob_uri,
                "languageId": "python",
                "version": 1,
                "text": oob_src,
            }
        },
    )
    diag_oob = lsp.recv()
    oob_d = diag_oob["params"]["diagnostics"][0]
    assert oob_d["code"] == "OUT_OF_BOUNDS", oob_d
    assert "counterexample (z3):" in oob_d["message"], oob_d["message"]
    assert "help:" in oob_d["message"], oob_d["message"]

    lenses_fail = lsp.request("textDocument/codeLens", {"textDocument": {"uri": buggy_uri}})["result"]
    assert len(lenses_fail) == 1
    assert "✗ PyRattle" in lenses_fail[0]["command"]["title"]
    assert "Quick Fix available" in lenses_fail[0]["command"]["title"]

    hover_fail = lsp.request(
        "textDocument/hover",
        {"textDocument": {"uri": oob_uri}, "position": {"line": 4, "character": 8}},
    )["result"]
    assert hover_fail is not None
    assert "Z3 Concrete Counterexample" in hover_fail["contents"]["value"]
    print(f"  PASS: OOB Z3 diagnostic ({oob_d['code']}) + failing CodeLens & Hover verified")

    # Gate 4: 1-Click Quick Fix `WorkspaceEdit` -> apply via `didChange` -> 0 errors + TCB bound
    print("[Gate 4/5] 1-click `textDocument/codeAction` Quick Fix (`WorkspaceEdit`) & live re-verify...")
    actions = lsp.request(
        "textDocument/codeAction",
        {
            "textDocument": {"uri": buggy_uri},
            "range": {"start": {"line": 0, "character": 0}, "end": {"line": 12, "character": 0}},
            "context": {"diagnostics": diags},
        },
    )["result"]
    assert len(actions) == 1, actions
    act = actions[0]
    assert act["kind"] == "quickfix" and act["isPreferred"] is True
    edits = act["edit"]["changes"][buggy_uri]
    patched_text = edits[0]["newText"]
    assert "MutSlice[f64]" in patched_text
    assert "requires(len(out) == len(x))" in patched_text
    assert "requires(eps > 0.0)" in patched_text

    # Apply WorkspaceEdit in editor (`didChange`)
    lsp.notify(
        "textDocument/didChange",
        {
            "textDocument": {"uri": buggy_uri, "version": 2},
            "contentChanges": [{"text": patched_text}],
        },
    )
    diag_fixed = lsp.recv()
    assert diag_fixed["method"] == "textDocument/publishDiagnostics"
    assert diag_fixed["params"]["diagnostics"] == [], diag_fixed

    lenses_ok = lsp.request("textDocument/codeLens", {"textDocument": {"uri": buggy_uri}})["result"]
    assert len(lenses_ok) == 1
    assert "✓ PyRattle Verified" in lenses_ok[0]["command"]["title"]
    assert "TCB bound" in lenses_ok[0]["command"]["title"]

    hover_ok = lsp.request(
        "textDocument/hover",
        {"textDocument": {"uri": buggy_uri}, "position": {"line": 4, "character": 8}},
    )["result"]
    assert "✓ PyRattle Verified" in hover_ok["contents"]["value"]
    assert "witnesses_bound=true" in hover_ok["contents"]["value"]
    assert "SHA-256" in hover_ok["contents"]["value"]
    print(f"  PASS: 3-bug kernel fixed in 1 click -> `{lenses_ok[0]['command']['title']}`")

    # Gate 5: didClose, clean shutdown/exit, and VS Code extension manifest validation
    print("[Gate 5/5] `didClose`, clean `shutdown`/`exit`, & VS Code extension manifest audit...")
    lsp.notify("textDocument/didClose", {"textDocument": {"uri": oob_uri}})
    diag_close = lsp.recv()
    assert diag_close["params"]["uri"] == oob_uri
    assert diag_close["params"]["diagnostics"] == []
    rc = lsp.close()
    assert rc == 0, f"Expected exit code 0, got {rc}"

    pkg_json = json.loads((ROOT / "editors" / "vscode" / "package.json").read_text(encoding="utf-8"))
    assert pkg_json["name"] == "pyrattle-vscode"
    assert (ROOT / "editors" / "vscode" / "extension.js").is_file()
    print("  PASS: `didClose` cleared diagnostics, `pyrattle lsp` exited 0, VS Code manifest valid")
    print("\nALL v33 BUILT-IN `pyrattle lsp` & VS CODE EXTENSION GATES PASSED!")


if __name__ == "__main__":
    main()
