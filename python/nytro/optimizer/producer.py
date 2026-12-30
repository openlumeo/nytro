from __future__ import annotations

import ast

from .audit import check_rewrite as _check_rewrite
from .scanner import transform as _transform

_HELPER = "_nytro_project"
_PROJECT_RESULT = "_nytro_project_result"
_PROJECT_KEYS = frozenset({"kind", "line", "filename", "helper", "miss_fallback"})
_TRACKED_NAMES = frozenset(
    {
        "rows",
        "first",
        "thread_id",
        "turn",
        "fallback",
        "index",
        "override",
        "counts",
        "model",
        "self",
        "enumerate",
        _HELPER,
        _PROJECT_RESULT,
    }
)
_INNER_ONLY_NAMES = frozenset({"index", "override", "counts"})
_DYNAMIC_CALLS = frozenset(
    {"locals", "globals", "vars", "exec", "eval", "compile", "__import__", "setattr", "delattr"}
)
_DYNAMIC_NAMES = frozenset({"locals", "globals", "exec", "eval", "compile", "__import__"})
_TRY_TYPES: tuple[type[ast.AST], ...] = (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)
_MATCH_TYPES: tuple[type[ast.AST], ...] = tuple(
    t for name in ("MatchAs", "MatchStar", "MatchMapping") if (t := getattr(ast, name, None)) is not None
)
_HAZARD_NODES: tuple[type[ast.AST], ...] = (
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.Lambda,
    ast.AsyncFor,
    ast.AsyncWith,
    ast.Await,
    ast.Global,
    ast.Nonlocal,
    ast.ExceptHandler,
    ast.Yield,
    ast.YieldFrom,
    *_TRY_TYPES,
)


def _dump(node: ast.AST) -> str:
    return ast.dump(node, include_attributes=False)


_INNER_LOOP_SRC = (
    "for index, (override, counts) in enumerate(turn.usage):\n"
    "    if index == 0 and turn.unverified_first and not first:\n"
    "        result.incomplete_thread_ids.add(thread_id)\n"
    "        continue\n"
    "    model = (turn.model or fallback) if override is None else override\n"
    "    rows.append((thread_id, model, counts))\n"
)
_OUTER_HEADER_SRC = "for (thread_id, _), turn in self._turns.items():\n    pass\n"
_SPAWN_LOOP_SRC = "for child, model in turn.spawned.items():\n    spawns[child] = turn, model\n"
_GUARD_TEST_SRC = (
    '(_nytro_project_result := _nytro_project("project", turn, (rows, thread_id, fallback, first))) is None'
)

_INNER_LOOP_DUMP = _dump(ast.parse(_INNER_LOOP_SRC).body[0])
_OUTER_HEADER = ast.parse(_OUTER_HEADER_SRC).body[0]
_OUTER_TARGET_DUMP = _dump(_OUTER_HEADER.target)  # type: ignore[attr-defined]
_OUTER_ITER_DUMP = _dump(_OUTER_HEADER.iter)  # type: ignore[attr-defined]
_ROWS_INIT_DUMP = _dump(ast.parse("rows = []").body[0])
_PF_ASSIGN_DUMP = _dump(ast.parse("parent, fallback = spawns.get(thread_id, (None, None))").body[0])
_FIRST_ASSIGN_DUMP = _dump(ast.parse("first = parent is not None and thread_id not in seen").body[0])
_SPAWN_LOOP_DUMP = _dump(ast.parse(_SPAWN_LOOP_SRC).body[0])
_GUARD_TEST_DUMP = _dump(ast.parse(_GUARD_TEST_SRC, mode="eval").body)


def _is_outer_loop(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.For)
        and not stmt.orelse
        and _dump(stmt.target) == _OUTER_TARGET_DUMP
        and _dump(stmt.iter) == _OUTER_ITER_DUMP
    )


def _is_inner_loop(stmt: ast.stmt) -> bool:
    return isinstance(stmt, ast.For) and _dump(stmt) == _INNER_LOOP_DUMP


def _is_guard_stmt(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.If)
        and len(stmt.body) == 1
        and len(stmt.orelse) == 1
        and _dump(stmt.test) == _GUARD_TEST_DUMP
        and _is_inner_loop(stmt.body[0])
        and isinstance(stmt.orelse[0], ast.Assign)
        and len(stmt.orelse[0].targets) == 1
        and isinstance(stmt.orelse[0].targets[0], ast.Name)
        and stmt.orelse[0].targets[0].id == "rows"
        and isinstance(stmt.orelse[0].value, ast.Name)
        and stmt.orelse[0].value.id == _PROJECT_RESULT
    )


def _make_guard(inner_loop: ast.For) -> ast.If:
    test = ast.parse(_GUARD_TEST_SRC, mode="eval").body
    rebound = ast.Assign(
        targets=[ast.Name(id="rows", ctx=ast.Store())],
        value=ast.Name(id=_PROJECT_RESULT, ctx=ast.Load()),
    )
    return ast.If(test=test, body=[inner_loop], orelse=[rebound])


def _param_names(args: ast.arguments) -> set[str]:
    names = {a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)}
    if args.vararg is not None:
        names.add(args.vararg.arg)
    if args.kwarg is not None:
        names.add(args.kwarg.arg)
    return names


def _has_helper_ref(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == _HELPER:
            return True
        if isinstance(node, ast.Attribute) and node.attr == _HELPER:
            return True
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == _HELPER:
            return True
        if isinstance(node, ast.arg) and node.arg == _HELPER:
            return True
        if isinstance(node, ast.alias):
            if node.asname == _HELPER or _HELPER in node.name.split("."):
                return True
        if isinstance(node, (ast.Global, ast.Nonlocal)) and _HELPER in node.names:
            return True
        if isinstance(node, ast.ExceptHandler) and node.name == _HELPER:
            return True
        if isinstance(node, ast.keyword) and node.arg == _HELPER:
            return True
        if _MATCH_TYPES and isinstance(node, _MATCH_TYPES):
            if getattr(node, "name", None) == _HELPER or getattr(node, "rest", None) == _HELPER:
                return True
    return False


def _has_project_result_ref(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == _PROJECT_RESULT:
            return True
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and node.name == _PROJECT_RESULT
        ):
            return True
        if isinstance(node, ast.arg) and node.arg == _PROJECT_RESULT:
            return True
        if isinstance(node, ast.alias) and (
            node.asname == _PROJECT_RESULT or _PROJECT_RESULT in node.name.split(".")
        ):
            return True
    return False


def _module_binds(tree: ast.Module, name: str) -> bool:
    """Find module-scope bindings without confusing function locals for globals."""

    def visit(node: ast.AST) -> bool:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return node.name == name
        if isinstance(node, ast.Lambda):
            return False
        if isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, (ast.Store, ast.Del)):
            return True
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == name:
            return True
        if isinstance(node, ast.alias) and (node.asname or node.name.split(".")[0]) == name:
            return True
        if isinstance(node, ast.ExceptHandler) and node.name == name:
            return True
        if _MATCH_TYPES and isinstance(node, _MATCH_TYPES):
            if getattr(node, "name", None) == name or getattr(node, "rest", None) == name:
                return True
        return any(visit(child) for child in ast.iter_child_nodes(node))

    return any(visit(stmt) for stmt in tree.body)


def _validate_supplier_method(
    fn: ast.FunctionDef,
    outer_for: ast.For,
    outer_idx: int,
    inner_loop: ast.For,
    inner_idx: int,
) -> bool:
    for dec in fn.decorator_list:
        if isinstance(dec, ast.Name) and dec.id in {"staticmethod", "classmethod"}:
            return False

    pos_args = fn.args.posonlyargs + fn.args.args
    if not pos_args or pos_args[0].arg != "self":
        return False
    if _param_names(fn.args) & (_TRACKED_NAMES - {"self"}):
        return False

    rows_stmt: ast.Assign | None = None
    for stmt in fn.body[:outer_idx]:
        if _dump(stmt) == _ROWS_INIT_DUMP:
            rows_stmt = stmt  # type: ignore[assignment]
            break
    if rows_stmt is None:
        return False

    if not fn.body:
        return False
    ret_stmt = fn.body[-1]
    if not (
        isinstance(ret_stmt, ast.Return)
        and isinstance(ret_stmt.value, ast.Name)
        and ret_stmt.value.id == "rows"
    ):
        return False

    pf_idx: int | None = None
    first_idx: int | None = None
    spawn_loops: list[ast.For] = []
    for idx, stmt in enumerate(outer_for.body[:inner_idx]):
        dumped = _dump(stmt)
        if pf_idx is None and dumped == _PF_ASSIGN_DUMP:
            pf_idx = idx
        elif first_idx is None and dumped == _FIRST_ASSIGN_DUMP:
            first_idx = idx
        elif dumped == _SPAWN_LOOP_DUMP:
            spawn_loops.append(stmt)  # type: ignore[arg-type]

    if pf_idx is None or first_idx is None or not (pf_idx < first_idx < inner_idx):
        return False

    for stmt in outer_for.body[pf_idx + 1 : first_idx]:
        for node in ast.walk(stmt):
            if (
                isinstance(node, ast.Name)
                and node.id == "parent"
                and isinstance(node.ctx, (ast.Store, ast.Del))
            ):
                return False

    pf_stmt = outer_for.body[pf_idx]
    first_stmt = outer_for.body[first_idx]
    rows_init_name = rows_stmt.targets[0]
    rows_append_name = inner_loop.body[-1].value.func.value  # type: ignore[attr-defined]
    rows_ret_name = ret_stmt.value
    allowed_rows_ids = {id(rows_init_name), id(rows_append_name), id(rows_ret_name)}

    allowed_stores = {
        "thread_id": id(outer_for.target.elts[0].elts[0]),  # type: ignore[attr-defined]
        "turn": id(outer_for.target.elts[1]),  # type: ignore[attr-defined]
        "fallback": id(pf_stmt.targets[0].elts[1]),  # type: ignore[attr-defined]
        "first": id(first_stmt.targets[0]),  # type: ignore[attr-defined]
    }

    inner_ids = {id(n) for n in ast.walk(inner_loop)}
    spawn_ids = {id(n) for sl in spawn_loops for n in ast.walk(sl)}

    for stmt in fn.body:
        for node in ast.walk(stmt):
            if isinstance(node, _HAZARD_NODES):
                return False
            if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                for sub in ast.walk(node):
                    if isinstance(sub, ast.NamedExpr):
                        return False
                for gen in node.generators:
                    for sub in ast.walk(gen.target):
                        if isinstance(sub, ast.Name) and sub.id in _TRACKED_NAMES:
                            return False
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in _DYNAMIC_CALLS
            ):
                return False
            if (
                isinstance(node, ast.Attribute)
                and node.attr == "enumerate"
                and isinstance(node.ctx, (ast.Store, ast.Del))
            ):
                return False
            if isinstance(node, ast.alias):
                bound = node.asname or node.name.split(".")[0]
                if bound in _TRACKED_NAMES:
                    return False
            if _MATCH_TYPES and isinstance(node, _MATCH_TYPES):
                if (
                    getattr(node, "name", None) in _TRACKED_NAMES
                    or getattr(node, "rest", None) in _TRACKED_NAMES
                ):
                    return False
            if isinstance(node, ast.Name):
                name = node.id
                if name in _DYNAMIC_NAMES or name == _HELPER:
                    return False
                if name == "rows":
                    if id(node) not in allowed_rows_ids:
                        return False
                elif name in _INNER_ONLY_NAMES:
                    if id(node) not in inner_ids:
                        return False
                elif name == "model":
                    if id(node) not in inner_ids and id(node) not in spawn_ids:
                        return False
                elif name in allowed_stores:
                    if isinstance(node.ctx, (ast.Store, ast.Del)) and id(node) != allowed_stores[name]:
                        return False
                elif name in {"self", "enumerate"}:
                    if isinstance(node.ctx, (ast.Store, ast.Del)):
                        return False

    return True


def _iter_direct_methods(tree: ast.Module):
    for cls in tree.body:
        if isinstance(cls, ast.ClassDef):
            for fn in cls.body:
                if isinstance(fn, ast.FunctionDef):
                    yield cls.name, fn


def _find_supplier_matches(tree: ast.Module) -> list[tuple[str, str, str, int]]:
    matches: list[tuple[str, str, str, int]] = []
    if _module_binds(tree, "enumerate") or _has_project_result_ref(tree):
        return matches
    for cls_name, fn in _iter_direct_methods(tree):
        for outer_idx, outer_stmt in enumerate(fn.body):
            if not _is_outer_loop(outer_stmt):
                continue
            outer_for = outer_stmt  # type: ignore[assignment]
            for inner_idx, inner_stmt in enumerate(outer_for.body):
                if _is_inner_loop(inner_stmt):
                    inner_loop = inner_stmt  # type: ignore[assignment]
                    if _validate_supplier_method(fn, outer_for, outer_idx, inner_loop, inner_idx):
                        matches.append((cls_name, fn.name, _dump(outer_for), inner_loop.lineno))
    return matches


def _is_project_entry(entry: object) -> bool:
    if not isinstance(entry, dict) or set(entry.keys()) != _PROJECT_KEYS:
        return False
    line = entry["line"]
    return (
        entry["kind"] == "project"
        and entry["helper"] == _HELPER
        and entry["miss_fallback"] is True
        and isinstance(entry["filename"], str)
        and isinstance(line, int)
        and not isinstance(line, bool)
        and line >= 1
    )


def transform(source: str, filename: str) -> tuple[str, list[dict]]:
    scanned, base_meta = _transform(source, filename)
    out_meta = list(base_meta)
    try:
        tree = ast.parse(scanned)
    except SyntaxError:
        return scanned, out_meta

    try:
        original_matches = _find_supplier_matches(ast.parse(source, filename=filename))
    except SyntaxError as exc:
        raise ValueError(f"optimizer projection source no longer parses: {exc}") from exc
    scanned_matches = _find_supplier_matches(tree)
    original_signatures = [(cls, fn, outer) for cls, fn, outer, _ in original_matches]
    scanned_signatures = [(cls, fn, outer) for cls, fn, outer, _ in scanned_matches]
    if original_signatures != scanned_signatures:
        raise ValueError(
            "optimizer projection candidates changed during base transform "
            f"(original={len(original_matches)}, transformed={len(scanned_matches)})"
        )
    if not original_matches:
        return scanned, out_meta

    changed = False
    project_index = 0
    for _, fn in _iter_direct_methods(tree):
        for outer_idx, outer_stmt in enumerate(fn.body):
            if not _is_outer_loop(outer_stmt):
                continue
            outer_for = outer_stmt  # type: ignore[assignment]
            for inner_idx, inner_stmt in enumerate(outer_for.body):
                if _is_inner_loop(inner_stmt):
                    inner_loop = inner_stmt  # type: ignore[assignment]
                    if _validate_supplier_method(fn, outer_for, outer_idx, inner_loop, inner_idx):
                        outer_for.body[inner_idx] = _make_guard(inner_loop)
                        original_line = original_matches[project_index][3]
                        out_meta.append(
                            {
                                "kind": "project",
                                "line": original_line,
                                "filename": filename,
                                "helper": _HELPER,
                                "miss_fallback": True,
                            }
                        )
                        project_index += 1
                        changed = True

    if project_index != len(original_matches):
        raise ValueError(
            "optimizer projection metadata count mismatch "
            f"(emitted={project_index}, original={len(original_matches)})"
        )

    if not changed:
        return scanned, out_meta

    ast.fix_missing_locations(tree)
    return ast.unparse(tree), out_meta


def check_rewrite(original: str, transformed: str, metadata: list[dict]):
    if not isinstance(metadata, list) or any(not isinstance(m, dict) for m in metadata):
        raise ValueError("optimizer projection audit failed")

    project_entries = [m for m in metadata if m.get("kind") == "project"]
    non_project_entries = [m for m in metadata if m.get("kind") != "project"]

    if not project_entries:
        try:
            trans_tree = ast.parse(transformed)
        except SyntaxError:
            return _check_rewrite(original, transformed, metadata)
        if _has_helper_ref(trans_tree):
            raise ValueError("optimizer projection audit failed")
        return _check_rewrite(original, transformed, metadata)

    if any(not _is_project_entry(entry) for entry in project_entries):
        raise ValueError("optimizer projection audit failed")
    for idx in range(len(project_entries) - 1):
        if project_entries[idx]["line"] >= project_entries[idx + 1]["line"]:
            raise ValueError("optimizer projection audit failed")

    try:
        orig_tree = ast.parse(original)
        trans_tree = ast.parse(transformed)
    except SyntaxError:
        raise ValueError("optimizer projection audit failed")

    stripped_guards: list[tuple[str, str, str]] = []
    for cls_name, fn in _iter_direct_methods(trans_tree):
        for outer_idx, outer_stmt in enumerate(fn.body):
            if not _is_outer_loop(outer_stmt):
                continue
            outer_for = outer_stmt  # type: ignore[assignment]
            for inner_idx, inner_stmt in enumerate(outer_for.body):
                if _is_guard_stmt(inner_stmt):
                    inner_loop = inner_stmt.body[0]  # type: ignore[assignment, attr-defined]
                    outer_for.body[inner_idx] = inner_loop
                    if not _validate_supplier_method(fn, outer_for, outer_idx, inner_loop, inner_idx):
                        raise ValueError("optimizer projection audit failed")
                    stripped_guards.append((cls_name, fn.name, _dump(outer_for)))

    if _has_helper_ref(trans_tree):
        raise ValueError("optimizer projection audit failed")
    if _has_project_result_ref(trans_tree):
        raise ValueError("optimizer projection audit failed: temporary result reference remains")
    if len(stripped_guards) != len(project_entries):
        raise ValueError("optimizer projection audit failed")

    orig_matches = _find_supplier_matches(orig_tree)
    if [(c, f, d) for c, f, d, _ in orig_matches] != stripped_guards:
        raise ValueError("optimizer projection audit failed: missing or extra source candidate")
    if len(orig_matches) != len(project_entries):
        raise ValueError(
            "optimizer projection audit failed: original candidate count "
            f"{len(orig_matches)} != metadata count {len(project_entries)}"
        )
    if any(entry["line"] != orig_matches[i][3] for i, entry in enumerate(project_entries)):
        raise ValueError("optimizer projection audit failed: metadata line does not match original source")

    if not non_project_entries:
        if _dump(trans_tree) != _dump(orig_tree):
            raise ValueError("optimizer projection audit failed: restored tree differs from original")

    stripped_source = ast.unparse(trans_tree)
    return _check_rewrite(original, stripped_source, non_project_entries)
