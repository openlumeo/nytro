"""Zero-dependency typed Python codebase graph & Nytro hotspot auditor (`nytro audit`).

Builds a deterministic, local AST-only dependency & cross-runtime boundary graph:
  - Nodes: Python files, functions, methods, classes (tagged with `@verified` status).
  - Edges: `defines`, `imports`, `calls` with exact `via_file` + `via_lines`.
  - God-node fan-in ranking (excluding builtin/stdlib/mock noise) so shared utilities
    used across many models rank above leaf scripts.
  - Cross-runtime boundary & hotspot detectors mapped dynamically against
    `nytro.stdlib.catalog()` with explicit numerical contract warnings.

Zero TCB impact: purely static AST analysis, never mutates user source files.
"""

from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

_SKIP_DIRS = frozenset({
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "node_modules",
    "target",
    "build",
    "dist",
    ".eggs",
    ".tox",
})

_BUILTIN_NOISE = frozenset({
    "str", "int", "float", "bool", "bytes", "list", "dict", "set", "tuple", "object",
    "len", "range", "enumerate", "zip", "min", "max", "sum", "abs", "round", "sorted",
    "print", "isinstance", "issubclass", "getattr", "setattr", "hasattr", "type", "super",
    "ValueError", "TypeError", "RuntimeError", "KeyError", "IndexError", "NotImplementedError",
    "Path", "Any", "Optional", "List", "Dict", "Set", "Tuple", "Union", "Callable",
    "MagicMock", "Mock", "AsyncMock", "patch",
})


@dataclass(frozen=True)
class GraphNode:
    node_id: str
    kind: str  # "file" | "function" | "class"
    label: str
    source_file: str
    lineno: int
    end_lineno: int
    is_verified: bool = False


@dataclass(frozen=True)
class GraphEdge:
    source: str
    target: str
    relation: str  # "defines" | "imports" | "calls"
    via_file: str
    via_lines: Tuple[int, ...] = ()
    confidence: str = "confirmed"  # "confirmed" | "possible" (for call resolution)


@dataclass(frozen=True)
class HotspotFinding:
    category: str
    severity: str  # "high" | "medium" | "low"
    file: str
    line: int
    symbol: str
    score: float
    fan_in: int
    detail: str
    nytro_recommendation: str
    contract_warning: str = ""
    file_fan_in: int = 0


@dataclass
class RepoGraph:
    root: str
    nodes: Dict[str, GraphNode] = field(default_factory=dict)
    edges: List[GraphEdge] = field(default_factory=list)
    out_adj: Dict[str, List[GraphEdge]] = field(default_factory=lambda: defaultdict(list))
    in_adj: Dict[str, List[GraphEdge]] = field(default_factory=lambda: defaultdict(list))
    file_to_module: Dict[str, str] = field(default_factory=dict)
    module_to_file: Dict[str, str] = field(default_factory=dict)
    symbol_by_bare_name: Dict[str, List[str]] = field(default_factory=lambda: defaultdict(list))
    parse_errors: List[str] = field(default_factory=list)

    def add_node(self, node: GraphNode) -> None:
        self.nodes[node.node_id] = node
        if node.kind != "file":
            bare = node.label.split(".")[-1]
            if bare not in _BUILTIN_NOISE:
                self.symbol_by_bare_name[bare].append(node.node_id)

    def add_edge(self, edge: GraphEdge) -> None:
        self.edges.append(edge)
        self.out_adj[edge.source].append(edge)
        self.in_adj[edge.target].append(edge)

    def fan_in(self, node_id: str) -> int:
        return len({e.source for e in self.in_adj.get(node_id, ()) if e.relation in ("imports", "calls")})

    def god_nodes(self, top_k: int = 10) -> List[Dict[str, Any]]:
        ranked: List[Tuple[int, GraphNode]] = []
        for nid, node in self.nodes.items():
            if node.label in _BUILTIN_NOISE:
                continue
            fi = self.fan_in(nid)
            if fi > 0:
                ranked.append((fi, node))
        ranked.sort(key=lambda pair: (-pair[0], pair[1].source_file, pair[1].lineno))
        return [
            {
                "node_id": n.node_id,
                "kind": n.kind,
                "label": n.label,
                "file": n.source_file,
                "line": n.lineno,
                "fan_in": fi,
                "is_verified": n.is_verified,
            }
            for fi, n in ranked[:top_k]
        ]


def _iter_python_files(root: Path, max_files: int = 10000) -> List[Path]:
    files: List[Path] = []
    if root.is_file():
        return [root] if root.suffix == ".py" else []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS and not d.startswith("."))
        for fname in sorted(filenames):
            if fname.endswith(".py"):
                files.append(Path(dirpath) / fname)
                if len(files) >= max_files:
                    return files
    return files


def _rel_posix(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _path_to_module(rel_posix: str) -> str:
    mod = rel_posix[:-3] if rel_posix.endswith(".py") else rel_posix
    if mod.endswith("/__init__"):
        mod = mod[: -len("/__init__")]
    return mod.replace("/", ".")


def _decorator_names(node: ast.AST) -> Set[str]:
    names: Set[str] = set()
    for dec in getattr(node, "decorator_list", ()):
        target = dec.func if isinstance(dec, ast.Call) else dec
        if isinstance(target, ast.Name):
            names.add(target.id)
        elif isinstance(target, ast.Attribute):
            names.add(target.attr)
    return names


def _call_name(call: ast.Call) -> str:
    fn = call.func
    if isinstance(fn, ast.Name):
        return fn.id
    if isinstance(fn, ast.Attribute):
        parts = [fn.attr]
        cur = fn.value
        for _ in range(3):
            if isinstance(cur, ast.Attribute):
                parts.append(cur.attr)
                cur = cur.value
            elif isinstance(cur, ast.Name):
                parts.append(cur.id)
                break
            else:
                break
        return ".".join(reversed(parts))
    return ""


def _resolve_import_module(
    rel_file: str,
    module_name: Optional[str],
    level: int,
    module_to_file: Dict[str, str],
) -> Optional[str]:
    if level > 0:
        parts = _path_to_module(rel_file).split(".")
        if rel_file.endswith("/__init__.py") or rel_file == "__init__.py":
            base_parts = parts[: max(0, len(parts) - (level - 1))]
        else:
            base_parts = parts[: max(0, len(parts) - level)]
        cand = ".".join(base_parts + ([module_name] if module_name else []))
        if cand in module_to_file:
            return module_to_file[cand]
        return None
    if not module_name:
        return None
    if module_name in module_to_file:
        return module_to_file[module_name]
    # Suffix fallback for `src/` or `python/` layout roots
    suffix = "." + module_name
    for mod, fpath in module_to_file.items():
        if mod.endswith(suffix):
            return fpath
    return None


_FUNCTION_NODES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
_SCOPE_NODES = _FUNCTION_NODES + (ast.ClassDef,)


def _functions(rel: str, tree: ast.Module) -> Iterator[Tuple[str, Optional[str], ast.AST]]:
    """Yield `(node_id, class_id, node)` for each top-level function and each method of a top-level class."""
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield f"sym:{rel}::{stmt.name}", None, stmt
        elif isinstance(stmt, ast.ClassDef):
            cls = f"sym:{rel}::{stmt.name}"
            for sub in stmt.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    yield f"{cls}.{sub.name}", cls, sub


def _own_nodes(root: ast.AST) -> Iterator[ast.AST]:
    """Nodes that run in the scope of `root`, and the definitions in it, but not what those contain."""
    stack = list(ast.iter_child_nodes(root))
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, _SCOPE_NODES):
            stack.extend(ast.iter_child_nodes(node))


def _dotted(expr: ast.AST) -> str:
    """`a.b.c` for a plain chain of names, else an empty string."""
    parts: List[str] = []
    while isinstance(expr, ast.Attribute):
        parts.append(expr.attr)
        expr = expr.value
    if not isinstance(expr, ast.Name):
        return ""
    return ".".join([expr.id, *reversed(parts)])


# What the names of one scope can mean: node ids, or `inst:` and a class id for an instance. A name can
# have several meanings (`try: from a import f` / `except ImportError: from b import f`). An empty set is
# an import that does not resolve to this repository.
_Scope = Dict[str, Set[str]]


class _CallResolver:
    """Finds the repository functions and classes that a call can reach.

    Names follow the scoping rules of Python. A method is a target only if the class of the receiver is
    known: `self`, `cls`, a class, an instance made or annotated in scope, or such a `self` attribute.
    """

    def __init__(self, graph: RepoGraph, trees: Dict[str, ast.Module]) -> None:
        self.graph = graph
        self.import_cache: Dict[str, Optional[str]] = {}
        self.modules: Dict[str, _Scope] = {}
        self.members: Dict[str, _Scope] = {}
        self.attrs: Dict[str, _Scope] = {}
        self.bases: Dict[str, Set[str]] = {}
        for rel, tree in trees.items():
            self.modules[rel] = self._definitions(rel, tree, f"sym:{rel}::")
        for rel, tree in trees.items():
            scopes = (self.modules[rel],)
            self._add_instances(tree, scopes, None)
            for stmt in tree.body:
                if isinstance(stmt, ast.ClassDef):
                    cls = f"sym:{rel}::{stmt.name}"
                    self.members[cls] = self._definitions(rel, stmt, f"{cls}.")
                    self.bases[cls] = {c for b in stmt.bases for c in self._classes(b, scopes) if c != cls}
                    self.attrs[cls] = defaultdict(set)
                    for node in _own_nodes(stmt):
                        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                            self.attrs[cls][node.target.id] |= self._annotated(node.annotation, scopes)
        for rel, tree in trees.items():
            for owner, cls, fn in _functions(rel, tree):
                if cls is None:
                    continue
                scopes = self._enter(rel, owner, cls, fn, (self.modules[rel],))
                for node in _own_nodes(fn):
                    for target, types in self._assigned(node, scopes, cls):
                        if isinstance(target, ast.Attribute) and _dotted(target.value) == "self":
                            self.attrs[cls][target.attr] |= types

    def calls(
        self, rel: str, owner: str, cls: Optional[str], fn: ast.AST
    ) -> Iterator[Tuple[ast.Call, List[str]]]:
        scopes = self._enter(rel, owner, cls, fn, (self.modules[rel],))
        # `visible` is what functions defined at this point can see: not the names of a class body.
        stack = [(child, scopes, scopes, cls) for child in ast.iter_child_nodes(fn)]
        while stack:
            node, scopes, visible, cls = stack.pop()
            if isinstance(node, ast.Call):
                yield node, sorted(self._targets(node.func, scopes, cls))
            elif isinstance(node, _FUNCTION_NODES):
                scopes = visible = self._enter(rel, owner, cls, node, visible)
            elif isinstance(node, ast.ClassDef):
                cls = None
                scopes = visible + (self._definitions(rel, node, ""),)
            stack.extend((child, scopes, visible, cls) for child in ast.iter_child_nodes(node))

    def _enter(
        self, rel: str, owner: str, cls: Optional[str], fn: ast.AST, outer: Tuple[_Scope, ...]
    ) -> Tuple[_Scope, ...]:
        scope = self._definitions(rel, fn, "")
        for name, ids in scope.items():
            if "" in ids:
                # A function defined in this function: its calls already belong to the owner.
                scope[name] = (ids - {""}) | {owner}
        scopes = outer + (scope,)
        self._add_instances(fn, scopes, cls)
        return scopes

    def _definitions(self, rel: str, root: ast.AST, prefix: str) -> _Scope:
        """Imports and definitions in one scope. Definitions get the id `prefix + name`, or "" without a prefix."""
        scope: _Scope = defaultdict(set)
        for node in _own_nodes(root):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    scope[alias.asname or alias.name] |= self._module(rel, alias.name, 0)
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    ids = scope[alias.asname or alias.name]
                    found = False
                    for file_id in self._module(rel, node.module, node.level):
                        sym = f"sym:{file_id[5:]}::{alias.name}"
                        if sym in self.graph.nodes:
                            ids.add(sym)
                            found = True
                    if not found:
                        ids |= self._module(rel, f"{node.module}.{alias.name}" if node.module else alias.name, node.level)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                sym = f"{prefix}{node.name}" if prefix else ""
                scope[node.name] |= {sym} if not sym or sym in self.graph.nodes else set()
        return dict(scope)

    def _module(self, rel: str, name: Optional[str], level: int) -> Set[str]:
        if level > 0 or not name:
            found = _resolve_import_module(rel, name, level, self.graph.module_to_file)
        else:
            if name not in self.import_cache:
                self.import_cache[name] = _resolve_import_module(rel, name, 0, self.graph.module_to_file)
            found = self.import_cache[name]
        return {f"file:{found}"} if found else set()

    def _add_instances(self, root: ast.AST, scopes: Tuple[_Scope, ...], cls: Optional[str]) -> None:
        """Add the variables of one scope whose class is known from an annotation or a constructor call."""
        typed: List[Tuple[str, Set[str]]] = []
        args = getattr(root, "args", None)
        if isinstance(args, ast.arguments):
            for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs]:
                if arg.annotation is not None:
                    typed.append((arg.arg, self._annotated(arg.annotation, scopes)))
        for node in _own_nodes(root):
            for target, types in self._assigned(node, scopes, cls, calls_only=True):
                if isinstance(target, ast.Name):
                    typed.append((target.id, types))
        for name, types in typed:
            if types:
                scopes[-1][name] = scopes[-1].get(name, set()) | types

    def _assigned(
        self, node: ast.AST, scopes: Tuple[_Scope, ...], cls: Optional[str], calls_only: bool = False
    ) -> Iterator[Tuple[ast.AST, Set[str]]]:
        """`(target, instances)` for each assignment in `node` that gives its target a known class."""
        pairs: List[Tuple[ast.AST, Optional[ast.AST]]] = []
        if isinstance(node, ast.Assign):
            pairs = [(target, node.value) for target in node.targets]
        elif isinstance(node, ast.AnnAssign):
            yield node.target, self._annotated(node.annotation, scopes)
            pairs = [(node.target, node.value)]
        elif isinstance(node, ast.NamedExpr):
            pairs = [(node.target, node.value)]
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            pairs = [(item.optional_vars, item.context_expr) for item in node.items if item.optional_vars]
        for target, value in pairs:
            # While a scope is being built, a name in it may not have its class yet. `self` always has.
            if isinstance(value, ast.Call) or (
                isinstance(value, ast.Name) and (not calls_only or value.id in ("self", "cls"))
            ):
                yield target, {f"inst:{c}" for c in self._receiver(value, scopes, cls)}

    def _annotated(self, annotation: ast.AST, scopes: Tuple[_Scope, ...]) -> Set[str]:
        """Instances of every class named in an annotation such as `Optional["Paths"]`."""
        out: Set[str] = set()
        for node in ast.walk(annotation):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                try:
                    out |= self._annotated(ast.parse(node.value, mode="eval").body, scopes)
                except (SyntaxError, ValueError):
                    pass
            elif isinstance(node, (ast.Name, ast.Attribute)):
                out |= {f"inst:{c}" for c in self._classes(node, scopes)}
        return out

    def _lookup(self, name: str, scopes: Tuple[_Scope, ...]) -> Optional[Set[str]]:
        return next((scope[name] for scope in reversed(scopes) if name in scope), None)

    def _symbols(self, expr: ast.AST, scopes: Tuple[_Scope, ...]) -> Set[str]:
        """Top-level functions and classes that `name` or `module.name` can mean."""
        bare = expr.id if isinstance(expr, ast.Name) else expr.attr if isinstance(expr, ast.Attribute) else ""
        if not bare or bare in _BUILTIN_NOISE:
            return set()
        if isinstance(expr, ast.Name):
            ids = self._lookup(bare, scopes)
            if ids:
                return {i for i in ids if i.startswith("sym:")}
        else:
            files = self._lookup(_dotted(expr.value), scopes) or ()
            found = {f"sym:{i[5:]}::{bare}" for i in files if i.startswith("file:")} & self.graph.nodes.keys()
            if found:
                return found
        # Not found by its path (a star import, a re-export, a module loaded at run time): accept a unique name.
        unique = self.graph.symbol_by_bare_name.get(bare, ())
        return {i for i in unique if "." not in self.graph.nodes[i].label} if len(unique) == 1 else set()

    def _classes(self, expr: ast.AST, scopes: Tuple[_Scope, ...]) -> Set[str]:
        return {i for i in self._symbols(expr, scopes) if self.graph.nodes[i].kind == "class"}

    def _receiver(self, expr: ast.AST, scopes: Tuple[_Scope, ...], cls: Optional[str]) -> Set[str]:
        """Classes that `expr` can be, or be an instance of."""
        if isinstance(expr, ast.Call):
            if cls and isinstance(expr.func, ast.Name) and expr.func.id == "super":
                return self.bases[cls]
            return self._classes(expr.func, scopes)
        if isinstance(expr, ast.Name):
            if cls and expr.id in ("self", "cls"):
                return {cls}
            ids = self._lookup(expr.id, scopes) or set()
            return {i[5:] for i in ids if i.startswith("inst:")} or self._classes(expr, scopes)
        if isinstance(expr, ast.Attribute):
            if cls and _dotted(expr.value) in ("self", "cls"):
                return {i[5:] for i in self._member(self.attrs, cls, expr.attr) if i.startswith("inst:")}
            return self._classes(expr, scopes)
        return set()

    def _member(self, table: Dict[str, _Scope], cls: str, name: str) -> Set[str]:
        """What `name` means in the class or in the first of its bases that has it."""
        todo, seen = [cls], {cls}
        for current in todo:
            ids = table.get(current, {}).get(name)
            if ids:
                return ids
            new = sorted(self.bases.get(current, set()) - seen)
            seen.update(new)
            todo.extend(new)
        return set()

    def _targets(self, func: ast.AST, scopes: Tuple[_Scope, ...], cls: Optional[str]) -> Set[str]:
        if isinstance(func, ast.Attribute):
            bare = func.attr
            if bare in _BUILTIN_NOISE:
                return set()
            classes = self._receiver(func.value, scopes, cls)
            methods = {i for c in classes for i in self._member(self.members, c, bare) if i.startswith("sym:")}
            if methods:
                return methods
            if cls and _dotted(func.value) in ("self", "cls"):
                # The method can come from a class that uses this one as a mixin.
                unique = self.graph.symbol_by_bare_name.get(bare, ())
                return set(unique) if len(unique) == 1 else set()
            if classes:
                return set()
        return self._symbols(func, scopes)


def build_repo_graph(root_path: str | Path, *, max_files: int = 10000) -> Tuple[RepoGraph, Dict[str, ast.Module]]:
    root = Path(root_path).resolve()
    base_root = root.parent if root.is_file() else root
    graph = RepoGraph(root=str(base_root))
    parsed_asts: Dict[str, ast.Module] = {}

    py_files = _iter_python_files(root, max_files=max_files)
    # Pass 1: register file & definition nodes
    for fpath in py_files:
        rel = _rel_posix(fpath, base_root)
        mod_name = _path_to_module(rel)
        graph.file_to_module[rel] = mod_name
        graph.module_to_file[mod_name] = rel
        file_nid = f"file:{rel}"
        try:
            text = fpath.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(text, filename=rel)
        except SyntaxError as exc:
            graph.parse_errors.append(f"{rel}:{exc.lineno}: {exc.msg}")
            continue
        parsed_asts[rel] = tree
        end_line = max((getattr(n, "end_lineno", 1) or 1 for n in ast.walk(tree)), default=1)
        graph.add_node(GraphNode(file_nid, "file", Path(rel).stem, rel, 1, end_line, False))

        for stmt in tree.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                decs = _decorator_names(stmt)
                fn_nid = f"sym:{rel}::{stmt.name}"
                graph.add_node(
                    GraphNode(
                        fn_nid,
                        "function",
                        stmt.name,
                        rel,
                        stmt.lineno,
                        getattr(stmt, "end_lineno", stmt.lineno) or stmt.lineno,
                        is_verified="verified" in decs,
                    )
                )
                graph.add_edge(GraphEdge(file_nid, fn_nid, "defines", rel, (stmt.lineno,)))
            elif isinstance(stmt, ast.ClassDef):
                cls_nid = f"sym:{rel}::{stmt.name}"
                graph.add_node(
                    GraphNode(
                        cls_nid,
                        "class",
                        stmt.name,
                        rel,
                        stmt.lineno,
                        getattr(stmt, "end_lineno", stmt.lineno) or stmt.lineno,
                        is_verified=False,
                    )
                )
                graph.add_edge(GraphEdge(file_nid, cls_nid, "defines", rel, (stmt.lineno,)))
                for sub in stmt.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        decs = _decorator_names(sub)
                        m_nid = f"sym:{rel}::{stmt.name}.{sub.name}"
                        graph.add_node(
                            GraphNode(
                                m_nid,
                                "function",
                                f"{stmt.name}.{sub.name}",
                                rel,
                                sub.lineno,
                                getattr(sub, "end_lineno", sub.lineno) or sub.lineno,
                                is_verified="verified" in decs,
                            )
                        )
                        graph.add_edge(GraphEdge(cls_nid, m_nid, "defines", rel, (sub.lineno,)))

    # Pass 2: resolve imports
    for rel, tree in parsed_asts.items():
        import_edges: Dict[str, List[int]] = defaultdict(list)

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    tgt_file = _resolve_import_module(rel, alias.name, 0, graph.module_to_file)
                    if tgt_file and tgt_file != rel:
                        import_edges[f"file:{tgt_file}"].append(node.lineno)
            elif isinstance(node, ast.ImportFrom):
                tgt_file = _resolve_import_module(rel, node.module, node.level, graph.module_to_file)
                if tgt_file and tgt_file != rel:
                    import_edges[f"file:{tgt_file}"].append(node.lineno)
                elif node.module:
                    for alias in node.names:
                        sub_file = _resolve_import_module(
                            rel, f"{node.module}.{alias.name}", node.level, graph.module_to_file
                        )
                        if sub_file and sub_file != rel:
                            import_edges[f"file:{sub_file}"].append(node.lineno)

        for tgt_nid, lines in import_edges.items():
            graph.add_edge(GraphEdge(f"file:{rel}", tgt_nid, "imports", rel, tuple(sorted(set(lines)))))

    # Pass 3: resolve intra-repo calls from each top-level function & method
    resolver = _CallResolver(graph, parsed_asts)
    for rel, tree in parsed_asts.items():
        for owner, cls, fn_node in _functions(rel, tree):
            call_sites: Dict[str, List[int]] = defaultdict(list)
            call_confirmed: Dict[str, bool] = defaultdict(bool)
            for call, targets in resolver.calls(rel, owner, cls, fn_node):
                is_confirmed = len(targets) == 1
                for tgt_nid in targets:
                    if tgt_nid != owner:
                        call_sites[tgt_nid].append(call.lineno)
                        if is_confirmed:
                            call_confirmed[tgt_nid] = True
            for tgt_nid, lines in call_sites.items():
                conf = "confirmed" if call_confirmed[tgt_nid] else "possible"
                graph.add_edge(GraphEdge(owner, tgt_nid, "calls", rel, tuple(sorted(set(lines))), confidence=conf))

    return graph, parsed_asts


def _available_stdlib_apis() -> Set[str]:
    try:
        from nytro import stdlib as nstd

        apis: Set[str] = set()
        for cat, items in nstd.catalog().items():
            for name in items:
                apis.add(f"{cat}.{name}")
        return apis
    except Exception:
        return set()


_GPU_IMPORT = re.compile(r"torch|cuda|gpu|cupy|jax|tensor|triton|mlx", re.IGNORECASE)


def _imported_names(tree: ast.Module) -> Iterator[str]:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            yield from (f"{node.module or ''}.{alias.name}" for alias in node.names)


def _detect_file_hotspots(
    rel: str,
    tree: ast.Module,
    graph: RepoGraph,
    stdlib_apis: Set[str],
) -> List[HotspotFinding]:
    findings: List[HotspotFinding] = []
    file_fan_in = graph.fan_in(f"file:{rel}")
    # pandas and NumPy have `tolist` too, so it only counts in files that import a GPU or tensor library.
    has_gpu_import = any(_GPU_IMPORT.search(name) for name in _imported_names(tree))

    def _rec(base: str, fallback: str) -> str:
        return f"nytro.stdlib.{base}" if base in stdlib_apis else fallback

    def _scan_func(sym_label: str, fn_node: ast.AST, fn_nid: str) -> None:
        decs = _decorator_names(fn_node)
        if "verified" in decs:
            return
        # Importers of the file say nothing about this symbol, so they do not weigh on its score.
        fan_in = graph.fan_in(fn_nid)
        fn_start = len(findings)
        mult = 1.0 + math.log2(1.0 + fan_in)

        # 1. Numba @njit / @jit replacement
        if decs & {"njit", "jit"}:
            findings.append(
                HotspotFinding(
                    category="NUMBA_JIT",
                    severity="high",
                    file=rel,
                    line=getattr(fn_node, "lineno", 1),
                    symbol=sym_label,
                    score=round(10.0 * mult, 2),
                    fan_in=fan_in,
                    file_fan_in=file_fan_in,
                    detail="Numba JIT decorator incurs multi-second LLVM cold start and llvmlite dependency.",
                    nytro_recommendation=_rec(
                        "serving.ngram_lookup",
                        "@nytro.verified(backend='c') AOT kernel (zero LLVM JIT)",
                    ),
                    contract_warning="Match integer width, tie-breaking, and bounds contracts bit-for-bit.",
                )
            )

        # Collect call names & loop-nested calls
        all_calls: List[Tuple[str, int]] = []
        loop_syncs: List[Tuple[str, int]] = []
        nested_loops: List[int] = []

        def _walk_body(node: ast.AST, loop_depth: int) -> None:
            if isinstance(node, _SCOPE_NODES):
                # A loop around a definition does not run its body.
                loop_depth = 0
            if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
                next_depth = loop_depth + 1
                if next_depth >= 2:
                    nested_loops.append(node.lineno)
                for child in ast.iter_child_nodes(node):
                    _walk_body(child, next_depth)
                return
            if isinstance(node, ast.Call):
                cname = _call_name(node)
                all_calls.append((cname, node.lineno))
                bare = cname.split(".")[-1] if cname else ""
                if loop_depth >= 1 and (bare in ("item", "cpu", "synchronize") or (bare == "tolist" and has_gpu_import)):
                    loop_syncs.append((cname, node.lineno))
            for child in ast.iter_child_nodes(node):
                _walk_body(child, loop_depth)

        _walk_body(fn_node, 0)
        call_set = {c for c, _ in all_calls}
        bare_set = {c.split(".")[-1] for c, _ in all_calls if c}

        # 2. Hidden GPU-to-CPU sync inside loop
        if loop_syncs:
            cname, lineno = loop_syncs[0]
            findings.append(
                HotspotFinding(
                    category="GPU_SYNC_BUBBLE",
                    severity="high",
                    file=rel,
                    line=lineno,
                    symbol=sym_label,
                    score=round(9.0 * mult, 2),
                    fan_in=fan_in,
                    file_fan_in=file_fan_in,
                    detail=f"Loop calls `{cname}()` ({len(loop_syncs)} site(s)), risking forced CUDA stream sync stalls.",
                    nytro_recommendation="Keep reduction/check device-resident via nytro.stdlib.reduce(..., return_tensors=True) or hoist sync outside loop.",
                    contract_warning="Confirm tensor is on CUDA before replacing; avoid adding D2H copies on CPU paths.",
                )
            )

        # 3. Unfused Post-VAE BCTHW->BTHWC u8 export
        if "permute" in bare_set and ("uint8" in ast.dump(fn_node) or "round" in bare_set or "round_" in bare_set) and (
            "clamp" in bare_set or "clamp_" in bare_set
        ):
            findings.append(
                HotspotFinding(
                    category="POST_VAE_VIDEO_EXPORT",
                    severity="high",
                    file=rel,
                    line=getattr(fn_node, "lineno", 1),
                    symbol=sym_label,
                    score=round(9.5 * mult, 2),
                    fan_in=fan_in,
                    file_fan_in=file_fan_in,
                    detail="Multi-pass clamp/scale/round/permute/uint8 chain allocates multi-GB temporary tensors.",
                    nytro_recommendation=_rec(
                        "gpu_ops.video_bcthw_to_bthwc_u8",
                        "nytro.stdlib.vision.video_f32_to_gbr_u8 / gpu_ops.video_bcthw_to_bthwc_u8",
                    ),
                    contract_warning="Verify input range ([-1,1] vs [0,1]) and round-to-nearest-even (rint) parity.",
                )
            )

        # 4. Unfused Snake / SnakeBeta vocoder activation
        if "sin" in bare_set and ("pow" in bare_set or "reciprocal" in bare_set):
            findings.append(
                HotspotFinding(
                    category="UNFUSED_VOCODER_SNAKE",
                    severity="high",
                    file=rel,
                    line=getattr(fn_node, "lineno", 1),
                    symbol=sym_label,
                    score=round(8.5 * mult, 2),
                    fan_in=fan_in,
                    file_fan_in=file_fan_in,
                    detail="Unfused eager Snake/SnakeBeta activation (`sin(a*x)^2 / (a+eps)`) launches 5-7 kernels per call.",
                    nytro_recommendation=_rec(
                        "gpu_ops.snake1d",
                        "@nytro.verified(backend='cuda') fused 128-bit Snake1d PTX kernel",
                    ),
                    contract_warning="Check alpha/beta parameter shape ([C] vs [1,C,1]) and eps constant.",
                )
            )

        # 5. Audio DSP / SciPy / audioop host ops
        if any("resample_poly" in c or "audioop" in c or "ulaw" in c.lower() or "alaw" in c.lower() for c in call_set):
            findings.append(
                HotspotFinding(
                    category="AUDIO_DSP_HOST",
                    severity="high",
                    file=rel,
                    line=getattr(fn_node, "lineno", 1),
                    symbol=sym_label,
                    score=round(8.0 * mult, 2),
                    fan_in=fan_in,
                    file_fan_in=file_fan_in,
                    detail="Host audio DSP relies on scipy.signal or deprecated Python audioop fallback.",
                    nytro_recommendation=_rec(
                        "audio.polyphase_resample_f32",
                        "nytro.stdlib.audio.{polyphase_resample_f32,g711_ulaw_encode,g711_alaw_encode}",
                    ),
                    contract_warning="Match exact PCM16 rounding mode (int32_shift / rint / trunc) and streaming state.",
                )
            )

        # 6. Multi-stage PIL / NumPy vision ingress
        if ("resize" in bare_set or "alpha_composite" in bare_set) and (
            "asarray" in bare_set or "array" in bare_set or "from_numpy" in bare_set
        ):
            findings.append(
                HotspotFinding(
                    category="VISION_HOST_CHAIN",
                    severity="medium",
                    file=rel,
                    line=getattr(fn_node, "lineno", 1),
                    symbol=sym_label,
                    score=round(6.5 * mult, 2),
                    fan_in=fan_in,
                    file_fan_in=file_fan_in,
                    detail="Unfused PIL -> NumPy -> Tensor chain allocates multiple full-frame host buffers under GIL.",
                    nytro_recommendation=_rec(
                        "vision.bicubic_resize_u8",
                        "nytro.stdlib.vision.{bicubic_resize_u8,rgba_composite_bilinear_patchify_norm_u8}",
                    ),
                    contract_warning="Never substitute alpha-dropping rgba_to_rgb_u8 for alpha-over-white compositing; use ml.rgba_composite_rgb_u8.",
                )
            )

        # 7. Nested pure-Python numeric loop
        if nested_loops and len(findings) == fn_start:
            findings.append(
                HotspotFinding(
                    category="PYTHON_NESTED_LOOP",
                    severity="medium",
                    file=rel,
                    line=nested_loops[0],
                    symbol=sym_label,
                    score=round(4.5 * mult, 2),
                    fan_in=fan_in,
                    file_fan_in=file_fan_in,
                    detail=f"Nested Python loop ({len(nested_loops)} inner loop(s)) executes under GIL.",
                    nytro_recommendation="Candidate for @nytro.verified(backend='c') AOT kernel with Z3 bounds proof.",
                    contract_warning="Ensure loop bounds and dtypes fit Slice[f32|f64|i32|i64|u8] with explicit requires().",
                )
            )

    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _scan_func(stmt.name, stmt, f"sym:{rel}::{stmt.name}")
        elif isinstance(stmt, ast.ClassDef):
            for sub in stmt.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    _scan_func(f"{stmt.name}.{sub.name}", sub, f"sym:{rel}::{stmt.name}.{sub.name}")

    return findings


def audit_repository(root_path: str | Path, *, top_k: int = 20, max_files: int = 10000) -> Dict[str, Any]:
    graph, parsed_asts = build_repo_graph(root_path, max_files=max_files)
    stdlib_apis = _available_stdlib_apis()
    all_findings: List[HotspotFinding] = []
    for rel, tree in parsed_asts.items():
        all_findings.extend(_detect_file_hotspots(rel, tree, graph, stdlib_apis))

    all_findings.sort(key=lambda f: (-f.score, f.file, f.line))
    verified_nodes = [n for n in graph.nodes.values() if n.is_verified]
    return {
        "schema": "nytro.audit.v1",
        "root": graph.root,
        "summary": {
            "python_files": len(parsed_asts),
            "nodes": len(graph.nodes),
            "edges": len(graph.edges),
            "verified_kernels": len(verified_nodes),
            "hotspots_found": len(all_findings),
            "parse_errors": len(graph.parse_errors),
        },
        "god_nodes": graph.god_nodes(top_k=min(10, top_k)),
        "hotspots": [asdict(f) for f in all_findings[:top_k]],
        "parse_errors": graph.parse_errors[:20],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="nytro audit",
        description="Build a deterministic local AST dependency graph and rank Nytro optimization hotspots.",
    )
    ap.add_argument("path", nargs="?", default=".", help="Repository or file path to audit (default: .)")
    ap.add_argument("--top", type=int, default=20, help="Maximum hotspots to display (default: 20)")
    ap.add_argument("--max-files", type=int, default=10000, help="Maximum Python files to scan")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON report")
    ns = ap.parse_args(argv)

    target = Path(ns.path)
    if not target.exists():
        print(f"nytro audit: path does not exist: {ns.path}", file=sys.stderr)
        return 2

    report = audit_repository(target, top_k=max(1, ns.top), max_files=max(1, ns.max_files))
    if ns.json:
        print(json.dumps(report, indent=2))
        return 0

    s = report["summary"]
    print(
        f"Nytro Repo Graph Audit: {report['root']}\n"
        f"  Files: {s['python_files']} | Nodes: {s['nodes']} | Edges: {s['edges']} | "
        f"@verified: {s['verified_kernels']} | Hotspots: {s['hotspots_found']}"
    )
    if report["god_nodes"]:
        print("\nTop Shared Choke Points (God Nodes):")
        for g in report["god_nodes"][:5]:
            tag = " [@verified]" if g["is_verified"] else ""
            print(f"  - {g['file']}:{g['line']}  {g['label']} (fan_in={g['fan_in']}){tag}")
    if report["hotspots"]:
        print("\nRanked Optimization Hotspots:")
        for idx, h in enumerate(report["hotspots"], 1):
            print(
                f"  {idx:2d}. [{h['severity'].upper():6s}] {h['category']} @ {h['file']}:{h['line']} "
                f"({h['symbol']}, score={h['score']}, fan_in={h['fan_in']}, file_fan_in={h['file_fan_in']})"
            )
            print(f"      Why:  {h['detail']}")
            print(f"      Swap: {h['nytro_recommendation']}")
            if h["contract_warning"]:
                print(f"      Gate: {h['contract_warning']}")
    else:
        print("\nNo high-confidence unfused hotspots detected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
