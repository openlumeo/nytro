# IDE (`pyrattle lsp`), AI Agents (MCP v2) & GitHub CI Guide

## 1. Real-Time Editor Verification (`pyrattle lsp`)

PyRattle ships a built-in zero-dependency **LSP 3.17** server directly inside the `pyrattle` binary:

- **Live Diagnostics:** Red squiggles with **Z3 `(get-model)` concrete counterexamples** (e.g., `i = 1, len(a) = 2`) and fix-it hints as you type.
- **Inline CodeLens & Hover:** Shows `✓ PyRattle Verified · N obligations · TCB bound (<sha>)` above every `@verified` function.
- **1-Click Quick Fix (`Code Action`):** Applies TCB-certified CEGIS `WorkspaceEdit` repairs.

### VS Code / Cursor
Install the packaged `.vsix` from GitHub Releases (`code --install-extension pyrattle-vscode-3.0.0.vsix`) or build locally with `python3 scripts/build_vsix.py`.

### Neovim
```lua
vim.lsp.config("pyrattle", {
  cmd = { "pyrattle", "lsp" },
  filetypes = { "python" },
  root_markers = { "pyproject.toml", ".git" },
})
vim.lsp.enable("pyrattle")
```

## 2. Self-Healing CLI (`pyrattle fix`) & AI Agent Loop (`pyrattle-mcp`)

```bash
# Preview unified diff without modifying files (safe default):
pyrattle fix broken_kernel.py

# Apply TCB-verified repair atomically (explicit opt-in):
pyrattle fix broken_kernel.py --apply
```

For AI coding agents (Claude Code, Antigravity, Cursor), connect `pyrattle-mcp` over stdio JSON-RPC 2.0:
- `pyrattle_explain` — Caret diagnostic + live Z3 model + candidate verified patch
- `pyrattle_repair` — Multi-step CEGIS repair (proposes unified diff without writing files by default)
- `pyrattle_verify` / `pyrattle_audit_spec` / `pyrattle_check_cert` / `pyrattle_build`

## 3. GitHub Actions PR Proof Gate (`pyrattle diff-proofs`)

Add `.github/workflows/pyrattle.yml` to block PRs if any `@verified` kernel regresses or fails Z3:

```yaml
- uses: pyrattle/pyrattle@v3.0.0
  with:
    paths: "examples/ml_kernels.py examples/finance_engine.py"
    require-smt: "true"
```
