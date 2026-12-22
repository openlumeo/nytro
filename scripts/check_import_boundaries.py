#!/usr/bin/env python3
"""PyRattle Strict AST Import & Package Boundary Linter (`scripts/check_import_boundaries.py`).

Inspired by NeuralSplice's `tools/boundaries.py` and LangChain's `lint_imports.sh`:
Parses every Python file across `python/pyrattle/` and `packages/` via Python's `ast` module
(rejecting dynamic `importlib.import_module` / `__import__` smuggling of banned modules!) and
checks Rust TCB isolation in `crates/pyrattle-checker/`:

  1. TCB Isolation: `crates/pyrattle-checker/` MUST have zero external crates and zero
     references to `pyrattle_cli` / `pyrattle-cli`.
  2. Zero-Bloat Core Entrypoint: `python/pyrattle/__init__.py` MUST NOT eagerly import heavy
     optional dependencies (`torch`, `pyarrow`, `polars`, `duckdb`, `transformers`, `vllm`,
     `langchain`, `langchain_core`) at module top level.
  3. Dependency-Free LLM & Serve Layer: `python/pyrattle/llm/**` and `python/pyrattle/serve.py`
     MUST NOT import `torch`, `pyarrow`, `transformers`, `vllm`, or `langchain`.
  4. Satellite Lane Isolation: `packages/pyrattle-vllm/` and `packages/langchain-pyrattle/`
     MUST NOT import sibling satellite packages or private `pyrattle._*` internals.
  5. Security Invariant (No Unsafe Deserialization): Zero `pickle`, `marshal`, or `shelve`
     imports anywhere in `python/pyrattle/` or `packages/`.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from typing import Iterable, List, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_UNSAFE_SERDE = {"pickle", "_pickle", "cPickle", "marshal", "shelve"}
HEAVY_OPTIONAL_ECOSYSTEM = {
    "torch",
    "pyarrow",
    "polars",
    "duckdb",
    "transformers",
    "vllm",
    "langchain",
    "langchain_core",
    "langsmith",
}


def _is_type_checking_guard(test: ast.expr) -> bool:
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return True
    if isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING":
        return True
    return False


def _collect_imports(py_file: Path, *, top_level_only: bool = False) -> List[Tuple[int, str]]:
    """Return `(lineno, module_name)` for all static & dynamic imports in `py_file`."""
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    found: List[Tuple[int, str]] = []

    def _record_call(node: ast.Call) -> None:
        fn_name = ""
        if isinstance(node.func, ast.Name):
            fn_name = node.func.id
        elif isinstance(node.func, ast.Attribute):
            fn_name = node.func.attr
        if fn_name in ("__import__", "import_module"):
            if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                found.append((node.lineno, node.args[0].value))
            for kw in node.keywords:
                if kw.arg == "name" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                    found.append((node.lineno, kw.value.value))

    def _visit_all(nodes: Iterable[ast.AST]) -> None:
        for node in nodes:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    found.append((node.lineno, alias.name))
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    found.append((node.lineno, node.module))
            elif isinstance(node, ast.Call):
                _record_call(node)

    def _visit_top_level_stmts(stmts: Iterable[ast.stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(stmt, ast.If):
                _visit_all(ast.walk(stmt.test))
                if not _is_type_checking_guard(stmt.test):
                    _visit_top_level_stmts(stmt.body)
                _visit_top_level_stmts(stmt.orelse)
            elif isinstance(stmt, ast.Try):
                _visit_top_level_stmts(stmt.body)
                for h in stmt.handlers:
                    _visit_top_level_stmts(h.body)
                _visit_top_level_stmts(stmt.orelse)
                _visit_top_level_stmts(stmt.finalbody)
            elif isinstance(stmt, (ast.With, ast.AsyncWith, ast.For, ast.AsyncFor, ast.While)):
                _visit_top_level_stmts(stmt.body)
                if hasattr(stmt, "orelse"):
                    _visit_top_level_stmts(stmt.orelse)
            else:
                _visit_all(ast.walk(stmt))

    if top_level_only:
        _visit_top_level_stmts(tree.body)
    else:
        _visit_all(ast.walk(tree))
    return found


def _root_pkg(mod: str) -> str:
    return mod.split(".", 1)[0]


def check_boundaries() -> List[str]:
    violations: List[str] = []

    # Rule 1: Rust TCB Isolation (`crates/pyrattle-checker`)
    checker_dir = ROOT / "crates" / "pyrattle-checker"
    cargo_toml = (checker_dir / "Cargo.toml").read_text(encoding="utf-8")
    in_deps = False
    for raw in cargo_toml.splitlines():
        s = raw.strip()
        if s.startswith("["):
            in_deps = s == "[dependencies]" or s == "[build-dependencies]" or (
                s.startswith("[target.") and s.endswith(".dependencies]")
            )
            continue
        if in_deps and s and not s.startswith("#"):
            violations.append(f"TCB violation: `crates/pyrattle-checker/Cargo.toml` has external dep `{s}`")
    for rs_file in sorted((checker_dir / "src").glob("*.rs")):
        txt = rs_file.read_text(encoding="utf-8")
        if "pyrattle_cli" in txt or "pyrattle-cli" in txt:
            violations.append(f"TCB violation: `{rs_file.relative_to(ROOT)}` references `pyrattle-cli`")

    # Rule 2: Zero-bloat top-level `python/pyrattle/__init__.py`
    init_py = ROOT / "python" / "pyrattle" / "__init__.py"
    for ln, mod in _collect_imports(init_py, top_level_only=True):
        if _root_pkg(mod) in HEAVY_OPTIONAL_ECOSYSTEM:
            violations.append(f"Core entrypoint bloat: `python/pyrattle/__init__.py:{ln}` eagerly imports `{mod}`")

    # Rule 3: Core `llm/**` and `serve.py` stay dependency-free of heavy ML/data frameworks
    llm_files = list((ROOT / "python" / "pyrattle" / "llm").rglob("*.py")) + [ROOT / "python" / "pyrattle" / "serve.py"]
    for pf in sorted(llm_files):
        for ln, mod in _collect_imports(pf, top_level_only=False):
            if _root_pkg(mod) in HEAVY_OPTIONAL_ECOSYSTEM:
                violations.append(f"Layer violation: `{pf.relative_to(ROOT)}:{ln}` imports `{mod}`")

    # Rule 4: Satellite lane isolation (`packages/*`)
    pkg_dir = ROOT / "packages"
    if pkg_dir.is_dir():
        lanes = {
            "pyrattle-vllm": {"langchain_pyrattle", "langchain", "langchain_core"},
            "langchain-pyrattle": {"pyrattle_vllm", "vllm"},
        }
        for lane_name, banned_roots in lanes.items():
            lane_path = pkg_dir / lane_name
            if not lane_path.is_dir():
                continue
            for pf in sorted(lane_path.rglob("*.py")):
                for ln, mod in _collect_imports(pf, top_level_only=False):
                    if _root_pkg(mod) in banned_roots:
                        violations.append(
                            f"Cross-satellite violation: `{pf.relative_to(ROOT)}:{ln}` imports `{mod}`"
                        )
                    if mod.startswith("pyrattle._"):
                        violations.append(
                            f"Private API violation: `{pf.relative_to(ROOT)}:{ln}` imports private `{mod}`"
                        )

    # Rule 5: Zero `pickle` / `marshal` / `shelve` anywhere in `python/pyrattle/` or `packages/`
    all_py: List[Path] = list((ROOT / "python" / "pyrattle").rglob("*.py"))
    if pkg_dir.is_dir():
        all_py.extend(pkg_dir.rglob("*.py"))
    checked_files = 0
    for pf in sorted(all_py):
        checked_files += 1
        for ln, mod in _collect_imports(pf, top_level_only=False):
            if _root_pkg(mod) in FORBIDDEN_UNSAFE_SERDE:
                violations.append(f"Unsafe serde violation: `{pf.relative_to(ROOT)}:{ln}` imports `{mod}`")

    if not violations:
        print(
            f"BOUNDARIES OK: {checked_files} Python files + Rust TCB crate passed strict 5-rule AST isolation "
            f"(0 heavy core leaks, 0 cross-satellite leaks, 0 pickle/marshal imports)"
        )
    return violations


def main() -> int:
    violations = check_boundaries()
    if violations:
        print("BOUNDARY CHECK FAILED:")
        for v in violations:
            print(f"  - {v}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
