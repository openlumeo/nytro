# Nytro Editor Integration (`nytro lsp`)

Nytro ships a built-in, zero-dependency Language Server Protocol (LSP 3.17) server directly inside the `nytro` binary:

```bash
nytro lsp
```

### Features
- **Live Verification Diagnostics:** Red squiggles on `@verified` kernels with exact **Z3 `(get-model)` concrete counterexamples** (e.g., `i = 1, len(a) = 2`) and 1-line fix-it hints as you type.
- **Inline CodeLens Proof Badges:** Shows `✓ Nytro Verified · N obligations · TCB bound (<sha>)` directly above every `@verified` function.
- **TCB-Certified Hover Cards:** Hover any `@verified` function to inspect obligation count, `witnesses_bound=true`, `PyVIR` SHA-256, and SIMD loop count.
- **1-Click Quick Fix (`Code Action`):** Applies multi-step CEGIS repairs gated by independent `nytro-check`.

### VS Code / Cursor
```bash
cd editors/vscode && npm install
# Launch Extension Development Host (F5) or package with `npx vsce package`
```

### Neovim (`nvim-lspconfig`)
```lua
vim.lsp.config("nytro", {
  cmd = { "nytro", "lsp" },
  filetypes = { "python" },
  root_markers = { "pyproject.toml", ".git" },
})
vim.lsp.enable("nytro")
```
