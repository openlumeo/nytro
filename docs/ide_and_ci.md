# IDE (`pyrattle lsp`), AI Agents (MCP v2) & GitHub CI Guide

**Who this guide is for:** Platform/DevEx teams, AI coding-agent users (Claude Code, Cursor, Antigravity, LangChain), and CI/CD owners enforcing mathematical safety on every pull request.

**What PyRattle solves for you:**
- AI coding agents routinely write subtle off-by-one OOB reads, integer wraps, or NaN bugs in fast native code that pass toy unit tests.
- PyRattle turns verification into a **sub-second closed loop**: exact **Z3 `(get-model)` concrete counterexamples**, **safe-by-default CEGIS self-healing (`pyrattle fix` / `pyrattle_repair`)**, **real-time LSP squiggles + 1-click Quick Fix**, **"No-Proof-No-Tool"** LangChain integration, and **PR-blocking GitHub Actions**.

---

## Comparison: AI Agents & CI Tooling

| Workflow | Standard Coding Agent | Static Linter (`ruff` / `mypy`) | **PyRattle `v3.0.0` (`lsp` / `mcp` / `fix` / `diff-proofs`)** |
|---|---|---|---|
| **Diagnosing Native Math / Systems Bugs** | Runtime crash or silent corruption | Syntax/types only (misses OOB, overflow, NaN, races) | **Concrete Z3 `(get-model)` counterexample in `< 20 ms`** (e.g., `len(a)=2, i=1 -> OOB`) |
| **Auto-Repair (`pyrattle fix` / `pyrattle_repair`)** | Trial-and-error; risks weakening assertions | None | **CEGIS loop + `SpecFreeze`** (never weakens specs into vacuity; dry-run diff by default) |
| **PR Regression Gate (`pyrattle diff-proofs`)** | Unit tests only | Style checks only | **Blocks PR if any obligation fails Z3 or `--strict-fp` regresses** (`30/30` modules, `1,397/1,397` VCs `unsat`) |
| **Agent Tool Execution (`langchain-pyrattle`)** | Runs arbitrary unverified Python/C | None | **"No-Proof-No-Tool"** — refuses to bind any tool whose `.pyrcert` fails `pyrattle-check` |
| **Audit Trail & Tamper Detection** | None | None | **JSONL Proof Event Stream + `pyrattle audit-report --smt --strict-fp`** |

---

## 1. Real-Time Editor Verification (`pyrattle lsp`)

PyRattle ships a built-in zero-dependency **LSP 3.17** server directly inside the `pyrattle` binary:

- **Live Diagnostics:** Red squiggles with **Z3 `(get-model)` concrete counterexamples** and exact fix-it hints as you type.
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

---

## 2. Self-Healing CLI (`pyrattle fix`) & AI Agent MCP v2 (`pyrattle-mcp`)

```bash
# Preview unified diff without modifying files (safe default):
pyrattle fix broken_kernel.py

# Apply TCB-verified repair atomically (explicit opt-in):
pyrattle fix broken_kernel.py --apply
```

For AI coding agents (Claude Code, Antigravity, Cursor), connect `pyrattle-mcp` over stdio JSON-RPC 2.0:
- `pyrattle_explain` — Caret diagnostic + live Z3 concrete counterexample + candidate verified patch
- `pyrattle_repair` — Multi-step CEGIS repair (proposes unified diff without writing files by default; guards with `SpecFreeze` + `RepairBudget` + `ApprovalGate`)
- `pyrattle_verify` / `pyrattle_audit_spec` / `pyrattle_check_cert` / `pyrattle_build`

For LangChain agents, install the satellite package `pip install langchain-pyrattle` to expose `@verified` kernels as LangChain tools with auto-generated contract schemas and **No-Proof-No-Tool** enforcement.

---

## 3. GitHub Actions PR Proof & Compliance Gate

Add `.github/workflows/pyrattle.yml` to block pull requests if any `@verified` kernel regresses, fails live Z3, or breaks `--strict-fp`:

```yaml
- uses: pyrattle/pyrattle@v3.0.0
  with:
    paths: "examples/ml_kernels.py examples/verified_quant_suite.py"
    require-smt: "true"
```

And generate a release-attached compliance dossier directly in CI:

```bash
pyrattle build examples/verified_quant_suite.py --out-dir build --strict-fp
pyrattle audit-report build/verified_quant_suite --smt --strict-fp --format md --out audit_dossier.md
```
