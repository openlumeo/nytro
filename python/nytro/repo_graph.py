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
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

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

    # Pass 2: resolve imports & intra-repo calls (lexically scoped)
    for rel, tree in parsed_asts.items():
        file_nid = f"file:{rel}"
        module_imported_symbols: Dict[str, str] = {}
        import_edges: Dict[str, List[int]] = defaultdict(list)

        def _collect_imports(nodes: List[ast.AST], scope_map: Dict[str, str], record_file_edges: bool) -> None:
            for node in nodes:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        tgt_file = _resolve_import_module(rel, alias.name, 0, graph.module_to_file)
                        if record_file_edges and tgt_file and tgt_file != rel:
                            import_edges[f"file:{tgt_file}"].append(node.lineno)
                elif isinstance(node, ast.ImportFrom):
                    tgt_file = _resolve_import_module(rel, node.module, node.level, graph.module_to_file)
                    if tgt_file and tgt_file != rel:
                        if record_file_edges:
                            import_edges[f"file:{tgt_file}"].append(node.lineno)
                        for alias in node.names:
                            local = alias.asname or alias.name
                            sym_nid = f"sym:{tgt_file}::{alias.name}"
                            if sym_nid in graph.nodes:
                                scope_map[local] = sym_nid
                    elif node.module and record_file_edges:
                        for alias in node.names:
                            sub_file = _resolve_import_module(
                                rel, f"{node.module}.{alias.name}", node.level, graph.module_to_file
                            )
                            if sub_file and sub_file != rel:
                                import_edges[f"file:{sub_file}"].append(node.lineno)
                elif isinstance(node, (ast.If, ast.Try, ast.With, ast.AsyncWith, ast.For, ast.AsyncFor, ast.While, ast.Match)):
                    for child in ast.iter_child_nodes(node):
                        if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                            _collect_imports([child], scope_map, record_file_edges)

        # Record all file-level import edges for conservative graph expansion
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

        _collect_imports(list(tree.body), module_imported_symbols, record_file_edges=False)

        for tgt_nid, lines in import_edges.items():
            graph.add_edge(GraphEdge(file_nid, tgt_nid, "imports", rel, tuple(sorted(set(lines)))))

        # Collect call edges from each top-level function & method using lexical scope
        def _record_calls(
            owner_nid: str,
            fn_node: ast.AST,
            parent_symbols: Dict[str, str],
            owner_cls: Optional[str] = None,
        ) -> None:
            local_symbols = dict(parent_symbols)
            if hasattr(fn_node, "body"):
                _collect_imports(list(fn_node.body), local_symbols, record_file_edges=False)
            call_sites: Dict[str, List[int]] = defaultdict(list)

            def _walk_calls(node: ast.AST) -> None:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node is not fn_node:
                    nested_symbols = dict(local_symbols)
                    _collect_imports(list(node.body), nested_symbols, record_file_edges=False)
                    for child in node.body:
                        _walk_calls_with_scope(child, nested_symbols)
                    return
                _walk_calls_with_scope(node, local_symbols)

            def _walk_calls_with_scope(node: ast.AST, scope_syms: Dict[str, str]) -> None:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node is not fn_node:
                    nested_syms = dict(scope_syms)
                    _collect_imports(list(node.body), nested_syms, record_file_edges=False)
                    for child in node.body:
                        _walk_calls_with_scope(child, nested_syms)
                    return
                if isinstance(node, ast.Call):
                    tgt_nid: Optional[str] = None
                    if isinstance(node.func, ast.Name):
                        bare = node.func.id
                        if bare and bare not in _BUILTIN_NOISE:
                            if bare in scope_syms:
                                tgt_nid = scope_syms[bare]
                            elif f"sym:{rel}::{bare}" in graph.nodes:
                                tgt_nid = f"sym:{rel}::{bare}"
                            else:
                                cands = graph.symbol_by_bare_name.get(bare, ())
                                if len(cands) == 1:
                                    tgt_nid = cands[0]
                    elif isinstance(node.func, ast.Attribute):
                        bare = node.func.attr
                        if bare and bare not in _BUILTIN_NOISE:
                            # Only attribute calls on self/cls resolve to enclosing class methods
                            if (
                                owner_cls
                                and isinstance(node.func.value, ast.Name)
                                and node.func.value.id in ("self", "cls")
                            ):
                                cand = f"sym:{rel}::{owner_cls}.{bare}"
                                if cand in graph.nodes:
                                    tgt_nid = cand
                            elif (
                                isinstance(node.func.value, ast.Name)
                                and node.func.value.id == owner_cls
                                and f"sym:{rel}::{owner_cls}.{bare}" in graph.nodes
                            ):
                                tgt_nid = f"sym:{rel}::{owner_cls}.{bare}"
                    if tgt_nid and tgt_nid != owner_nid:
                        call_sites[tgt_nid].append(node.lineno)
                for child in ast.iter_child_nodes(node):
                    _walk_calls_with_scope(child, scope_syms)

            for child in ast.iter_child_nodes(fn_node):
                _walk_calls(child)
            for tgt_nid, lines in call_sites.items():
                graph.add_edge(GraphEdge(owner_nid, tgt_nid, "calls", rel, tuple(sorted(set(lines)))))

        for stmt in tree.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                _record_calls(f"sym:{rel}::{stmt.name}", stmt, module_imported_symbols)
            elif isinstance(stmt, ast.ClassDef):
                for sub in stmt.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        _record_calls(
                            f"sym:{rel}::{stmt.name}.{sub.name}",
                            sub,
                            module_imported_symbols,
                            owner_cls=stmt.name,
                        )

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


def _detect_file_hotspots(
    rel: str,
    tree: ast.Module,
    graph: RepoGraph,
    stdlib_apis: Set[str],
) -> List[HotspotFinding]:
    findings: List[HotspotFinding] = []
    file_fan_in = graph.fan_in(f"file:{rel}")
    # Check module-level GPU/tensor evidence to avoid flagging pandas `.tolist()` as CUDA sync
    _gpu_markers = ("torch", "cuda", "cupy", "jax", "triton", "mlx", "tensorflow")
    has_gpu_evidence = any(
        isinstance(n, (ast.Import, ast.ImportFrom))
        and any(
            m in ((getattr(n, "module", "") or "") + " " + " ".join(a.name for a in n.names)).lower()
            for m in _gpu_markers
        )
        for n in ast.walk(tree)
    )

    def _rec(base: str, fallback: str) -> str:
        return f"nytro.stdlib.{base}" if base in stdlib_apis else fallback

    def _scan_func(sym_label: str, fn_node: ast.AST, fn_nid: str) -> None:
        decs = _decorator_names(fn_node)
        if "verified" in decs:
            return
        findings_start = len(findings)
        fan_in = max(file_fan_in, graph.fan_in(fn_nid))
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
                    detail="Numba JIT decorator incurs multi-second LLVM cold start and llvmlite dependency.",
                    nytro_recommendation=_rec(
                        "serving.ngram_lookup",
                        "@nytro.verified(backend='c') AOT kernel (zero LLVM JIT)",
                    ),
                    contract_warning="Match integer width, tie-breaking, and bounds contracts bit-for-bit.",
                )
            )

        # Collect call names, loop-nested calls, and uint8 marker in one pass (no ast.dump)
        all_calls: List[Tuple[str, int]] = []
        loop_syncs: List[Tuple[str, int]] = []
        nested_loops: List[int] = []
        has_uint8 = False

        def _walk_body(node: ast.AST, loop_depth: int) -> None:
            nonlocal has_uint8
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)) and node is not fn_node:
                for child in ast.iter_child_nodes(node):
                    _walk_body(child, 0)
                return
            if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
                next_depth = loop_depth + 1
                if next_depth >= 2:
                    nested_loops.append(node.lineno)
                for child in ast.iter_child_nodes(node):
                    _walk_body(child, next_depth)
                return
            if isinstance(node, ast.Name) and "uint8" in node.id:
                has_uint8 = True
            elif isinstance(node, ast.Attribute) and "uint8" in node.attr:
                has_uint8 = True
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and "uint8" in node.value:
                has_uint8 = True
            if isinstance(node, ast.Call):
                cname = _call_name(node)
                all_calls.append((cname, node.lineno))
                bare = cname.split(".")[-1] if cname else ""
                if loop_depth >= 1 and bare in ("item", "cpu", "synchronize"):
                    loop_syncs.append((cname, node.lineno))
                elif loop_depth >= 1 and bare == "tolist" and has_gpu_evidence:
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
                    detail=f"Loop calls `{cname}()` ({len(loop_syncs)} site(s)), risking forced CUDA stream sync stalls.",
                    nytro_recommendation="Keep reduction/check device-resident via nytro.stdlib.reduce(..., return_tensors=True) or hoist sync outside loop.",
                    contract_warning="Confirm tensor is on CUDA before replacing; avoid adding D2H copies on CPU paths.",
                )
            )

        # 3. Unfused Post-VAE BCTHW->BTHWC u8 export
        if "permute" in bare_set and (has_uint8 or "round" in bare_set or "round_" in bare_set) and (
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
                    detail="Unfused PIL -> NumPy -> Tensor chain allocates multiple full-frame host buffers under GIL.",
                    nytro_recommendation=_rec(
                        "vision.bicubic_resize_u8",
                        "nytro.stdlib.vision.{bicubic_resize_u8,rgba_composite_bilinear_patchify_norm_u8}",
                    ),
                    contract_warning="Never substitute alpha-dropping rgba_to_rgb_u8 for alpha-over-white compositing; use ml.rgba_composite_rgb_u8.",
                )
            )

        # 7. Nested pure-Python numeric loop (per-function fallback suppression)
        if nested_loops and len(findings) == findings_start:
            findings.append(
                HotspotFinding(
                    category="PYTHON_NESTED_LOOP",
                    severity="medium",
                    file=rel,
                    line=nested_loops[0],
                    symbol=sym_label,
                    score=round(4.5 * mult, 2),
                    fan_in=fan_in,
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
                f"({h['symbol']}, score={h['score']}, fan_in={h['fan_in']})"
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
