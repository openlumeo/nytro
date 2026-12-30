"""Conservative AST compiler for early text rejection guards.

Only matcher-approved, undecorated module functions are transformed. The
generated guard falls back to the original membership expression whenever any
runtime assumption is uncertain.
"""
from __future__ import annotations

import ast
import builtins as _builtins
import os
import sys
from types import SimpleNamespace as _SimpleNamespace

from ._text_guard_match import matches

_DEFAULT_MAX_SOURCE_BYTES = 16 * 1024 * 1024


def _max_source_bytes() -> int:
    raw = os.environ.get("NYTRO_MAX_TEXT_GUARD_BYTES")
    if not raw:
        return _DEFAULT_MAX_SOURCE_BYTES
    try:
        parsed = int(raw)
        return parsed if parsed > 0 else _DEFAULT_MAX_SOURCE_BYTES
    except ValueError:
        return _DEFAULT_MAX_SOURCE_BYTES


_globals = _builtins.globals
_ORIGINAL_ANY = _builtins.any
_ORIGINAL_ORD = _builtins.ord
_ORIGINAL_GETATTR = _builtins.getattr
_PYPY_UTF8CONTENT = None
if sys.implementation.name == "pypy":
    try:
        from __pypy__ import utf8content as _candidate_utf8content
    except (ImportError, AttributeError):
        _candidate_utf8content = None
    if _candidate_utf8content is not None:
        try:
            _utf8_probes = (
                ("a", 0x61),
                ("\uffff", 0xEF),
                ("\U00010000", 0xF0),
                ("\U0010ffff", 0xF4),
                ("\ud800", 0xED),
            )
            _probe_valid = True
            for _probe_text, _expected_first in _utf8_probes:
                _probe_content = _candidate_utf8content(_probe_text)
                if not _probe_content or _probe_content[0] != _expected_first:
                    _probe_valid = False
            if _probe_valid:
                _PYPY_UTF8CONTENT = _candidate_utf8content
        except Exception:
            _PYPY_UTF8CONTENT = None


def _first_above(text: object, threshold: int) -> bool:
    """Check the first scalar of an exact string without scanning its tail."""
    if type(text) is not str or not text or type(threshold) is not int:
        return False
    if threshold == 65535 and _PYPY_UTF8CONTENT is not None:
        try:
            content = _PYPY_UTF8CONTENT(text)
            return bool(content) and content[0] >= 0xF0
        except Exception:
            return False
    return _ORIGINAL_ORD(text[0]) > threshold


def _standard_builtins(caller_globals: object) -> bool:
    """Only bypass source expressions when their actual builtins are standard."""
    if type(caller_globals) is not dict:
        return False
    if "any" in caller_globals or "ord" in caller_globals or "getattr" in caller_globals:
        return False
    if "__builtins__" not in caller_globals:
        return False
    supplied = caller_globals.get("__builtins__")
    if supplied is _builtins:
        builtin_dict = _builtins.__dict__
    elif supplied is _builtins.__dict__:
        builtin_dict = supplied
    else:
        return False
    return (
        builtin_dict.get("any") is _ORIGINAL_ANY
        and builtin_dict.get("ord") is _ORIGINAL_ORD
        and builtin_dict.get("getattr") is _ORIGINAL_GETATTR
    )


def _class_defines_attribute(cls: type, name: str) -> bool:
    return any(name in vars(base) for base in cls.__mro__)


def _string_keys(attrs: dict) -> bool:
    for key in attrs:
        if type(key) is not str:
            return False
    return True


def _can_reject(
    text: object,
    left: object,
    right: object,
    namespace: object,
    namespace_name: object,
    first_missing_key: object,
    threshold: object,
    caller_globals: object,
) -> bool:
    """Return true only when the original path is provably destined to reject."""
    if not _standard_builtins(caller_globals):
        return False
    if type(threshold) is not int or not _first_above(text, threshold):
        return False

    if first_missing_key is None:
        return True
    if type(left) is not int or type(right) is not int or left == right:
        return False
    if type(first_missing_key) is not str:
        return False

    if namespace_name is not None:
        # A global can be rebound after compilation. Resolve it on every call;
        # an absent global falls through so the original NameError is retained.
        if (type(namespace_name) is not str or type(caller_globals) is not dict
                or namespace_name not in caller_globals):
            return False
        namespace = caller_globals.get(namespace_name)
    if type(namespace) is not _SimpleNamespace:
        return False
    try:
        attrs = vars(namespace)
    except (TypeError, ValueError):
        return False
    if type(attrs) is not dict:
        return False
    return _string_keys(attrs) and first_missing_key not in attrs


def _all_identifiers(tree: ast.AST) -> set[str]:
    identifiers: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            identifiers.add(node.id)
        elif isinstance(node, ast.arg):
            identifiers.add(node.arg)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            identifiers.add(node.name)
        elif isinstance(node, ast.alias):
            identifiers.add(node.asname or node.name.split(".", 1)[0])
        elif isinstance(node, ast.ExceptHandler) and node.name is not None:
            identifiers.add(node.name)
        elif hasattr(ast, "MatchAs") and isinstance(node, ast.MatchAs) and node.name is not None:
            identifiers.add(node.name)
        elif hasattr(ast, "MatchStar") and isinstance(node, ast.MatchStar) and node.name is not None:
            identifiers.add(node.name)
        elif (hasattr(ast, "MatchMapping") and isinstance(node, ast.MatchMapping)
              and node.rest is not None):
            identifiers.add(node.rest)
    return identifiers


def _fresh_alias(tree: ast.AST, base: str = "_nytro_text_guards",
                 reserved: set[str] | None = None) -> str:
    identifiers = _all_identifiers(tree)
    if reserved:
        identifiers.update(reserved)
    candidate = base
    suffix = 0
    while candidate in identifiers:
        suffix += 1
        candidate = f"{base}_{suffix}"
    return candidate


def _parameter_names(fn: ast.FunctionDef) -> set[str]:
    args = fn.args
    names = {arg.arg for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs)}
    if args.vararg is not None:
        names.add(args.vararg.arg)
    if args.kwarg is not None:
        names.add(args.kwarg.arg)
    return names


def _call_arg_name(name: str | None) -> ast.expr:
    return ast.Constant(None) if name is None else ast.Name(id=name, ctx=ast.Load())


def _parent_map(tree: ast.AST) -> dict[ast.AST, ast.AST]:
    return {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}


def _replace_node(parent: ast.AST, old: ast.AST, new: ast.AST) -> bool:
    for field, value in ast.iter_fields(parent):
        if value is old:
            setattr(parent, field, new)
            return True
        if isinstance(value, list):
            for index, child in enumerate(value):
                if child is old:
                    value[index] = new
                    return True
    return False


def _insert_import(tree: ast.Module, alias: str, globals_name: str) -> None:
    index = 0
    if (tree.body and isinstance(tree.body[0], ast.Expr)
            and isinstance(tree.body[0].value, ast.Constant)
            and type(tree.body[0].value.value) is str):
        index = 1
    while (index < len(tree.body) and isinstance(tree.body[index], ast.ImportFrom)
           and tree.body[index].module == "__future__"):
        index += 1
    tree.body.insert(index, ast.Import(names=[ast.alias(name="nytro.text_guards", asname=alias)]))
    globals_assignment = ast.Assign(
        targets=[ast.Name(id=globals_name, ctx=ast.Store())],
        value=ast.Call(
            func=ast.Attribute(value=ast.Name(id=alias, ctx=ast.Load()), attr="_globals", ctx=ast.Load()),
            args=[],
            keywords=[],
        ),
    )
    tree.body.insert(index + 1, globals_assignment)


def compile_guards(source: str, filename: str = "<nytro-text-guards>") -> object:
    """Compile source after conservatively wrapping approved membership tests."""
    if not isinstance(source, str):
        raise TypeError("source must be a str")
    if not isinstance(filename, str):
        raise TypeError("filename must be a str")
    max_bytes = _max_source_bytes()
    if len(source) > max_bytes or (len(source) * 4 > max_bytes and len(source.encode("utf-8")) > max_bytes):
        raise ValueError(f"source exceeds NYTRO_MAX_TEXT_GUARD_BYTES limit ({max_bytes} bytes)")
    tree = ast.parse(source, filename=filename, mode="exec")
    alias = _fresh_alias(tree)
    globals_name = _fresh_alias(tree, "_nytro_text_globals", {alias})
    parents = _parent_map(tree)
    changed = False

    for fn in tree.body:
        if not isinstance(fn, ast.FunctionDef) or fn.decorator_list:
            continue
        for (member, text_name, left_name, right_name, namespace_name,
             first_missing_key, second_attr, threshold) in matches(fn):
            parent = parents.get(member)
            if parent is None:
                continue
            parameter_names = _parameter_names(fn)
            if first_missing_key is not None:
                if (type(first_missing_key) is not str or type(second_attr) is not str
                        or _class_defines_attribute(_SimpleNamespace, first_missing_key)
                        or _class_defines_attribute(type(None), second_attr)):
                    continue
            namespace_arg: ast.expr
            namespace_global_name: str | None = namespace_name
            if namespace_name is not None and namespace_name in parameter_names:
                namespace_arg = ast.Name(id=namespace_name, ctx=ast.Load())
                namespace_global_name = None
            else:
                namespace_arg = ast.Constant(None)

            helper = ast.Call(
                func=ast.Attribute(
                    value=ast.Name(id=alias, ctx=ast.Load()),
                    attr="_can_reject",
                    ctx=ast.Load(),
                ),
                args=[
                    ast.Name(id=text_name, ctx=ast.Load()),
                    _call_arg_name(left_name),
                    _call_arg_name(right_name),
                    namespace_arg,
                    ast.Constant(namespace_global_name),
                    ast.Constant(first_missing_key),
                    ast.Constant(threshold),
                    ast.Name(id=globals_name, ctx=ast.Load()),
                ],
                keywords=[],
            )
            replacement = ast.BoolOp(op=ast.Or(), values=[helper, member])
            ast.copy_location(replacement, member)
            if _replace_node(parent, member, replacement):
                changed = True

    if changed:
        _insert_import(tree, alias, globals_name)
    ast.fix_missing_locations(tree)
    return compile(tree, filename, "exec", dont_inherit=True)


__all__ = ["compile_guards"]
