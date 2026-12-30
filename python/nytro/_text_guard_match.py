"""Small, conservative AST matcher used by the experimental text guard compiler."""
from __future__ import annotations

import ast


def _walk(node: ast.AST):
    return ast.walk(node)


def _none_return(node: ast.If) -> bool:
    return (not node.orelse and len(node.body) == 1 and isinstance(node.body[0], ast.Return)
            and isinstance(node.body[0].value, ast.Constant) and node.body[0].value.value is None)


def _membership(test: ast.expr) -> tuple[ast.Compare, str] | None:
    """Accept `marker in text`, or a top-level OR with that as last operand."""
    operands = test.values if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.Or) else [test]
    if not operands:
        return None
    node = operands[-1]
    if (isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.In)
            and len(node.comparators) == 1 and isinstance(node.left, ast.Constant)
            and type(node.left.value) is str and isinstance(node.comparators[0], ast.Name)):
        return node, node.comparators[0].id
    return None


def _any(test: ast.expr, text_name: str) -> int | None:
    if not (isinstance(test, ast.Call) and isinstance(test.func, ast.Name) and test.func.id == "any"
            and len(test.args) == 1 and not test.keywords):
        return None
    gen = test.args[0]
    if not (isinstance(gen, ast.GeneratorExp) and len(gen.generators) == 1):
        return None
    comp, elt = gen.generators[0], gen.elt
    if (comp.is_async or comp.ifs or not isinstance(comp.target, ast.Name)
            or not isinstance(comp.iter, ast.Name) or comp.iter.id != text_name
            or not isinstance(elt, ast.Compare) or len(elt.ops) != 1 or not isinstance(elt.ops[0], ast.Gt)
            or len(elt.comparators) != 1 or not isinstance(elt.comparators[0], ast.Constant)
            or type(elt.comparators[0].value) is not int
            or not isinstance(elt.left, ast.Call) or not isinstance(elt.left.func, ast.Name)
            or elt.left.func.id != "ord" or len(elt.left.args) != 1 or elt.left.keywords
            or not isinstance(elt.left.args[0], ast.Name) or elt.left.args[0].id != comp.target.id):
        return None
    return elt.comparators[0].value


def _getattr_chain(value: ast.expr) -> tuple[str, str, str] | None:
    """Return namespace, first attribute, second attribute for optional chain."""
    if not (isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "getattr"
            and len(value.args) == 3 and not value.keywords and isinstance(value.args[2], ast.Constant)
            and value.args[2].value is None and isinstance(value.args[1], ast.Constant)
            and type(value.args[1].value) is str):
        return None
    inner = value.args[0]
    if not (isinstance(inner, ast.Call) and isinstance(inner.func, ast.Name) and inner.func.id == "getattr"
            and len(inner.args) == 3 and not inner.keywords and isinstance(inner.args[2], ast.Constant)
            and inner.args[2].value is None and isinstance(inner.args[0], ast.Name)
            and isinstance(inner.args[1], ast.Constant) and type(inner.args[1].value) is str):
        return None
    first, second = inner.args[1].value, value.args[1].value
    if first.startswith("__") or first.endswith("__") or second.startswith("__") or second.endswith("__"):
        return None
    return inner.args[0].id, first, second


def _simple_local_test(test: ast.expr) -> tuple[str, str] | None:
    if (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.NotEq)
            and len(test.comparators) == 1 and isinstance(test.left, ast.Name)
            and isinstance(test.comparators[0], ast.Name) and test.left.id != test.comparators[0].id):
        return test.left.id, test.comparators[0].id
    return None


def _bound_names_before(fn: ast.FunctionDef | ast.AsyncFunctionDef, line: int) -> set[str]:
    bound = {a.arg for a in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs)}
    if fn.args.vararg:
        bound.add(fn.args.vararg.arg)
    if fn.args.kwarg:
        bound.add(fn.args.kwarg.arg)
    for stmt in fn.body:
        if stmt.lineno >= line:
            break
        # Only unconditional top-level assignments establish bindings here.
        # Tuple/list targets are fine: they have completed if control reaches
        # the later marker test, regardless of the RHS implementation.
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                bound.update(_simple_target_names(target) or ())
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            bound.update(_simple_target_names(stmt.target) or ())
        elif isinstance(stmt, ast.AugAssign):
            bound.update(_simple_target_names(stmt.target) or ())
    return bound


def _simple_target_names(target: ast.expr) -> set[str] | None:
    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, (ast.Tuple, ast.List)):
        found: set[str] = set()
        for item in target.elts:
            part = _simple_target_names(item)
            if part is None:
                return None
            found.update(part)
        return found
    if isinstance(target, ast.Starred):
        return _simple_target_names(target.value)
    return None


def _prior_bindings(fn: ast.FunctionDef | ast.AsyncFunctionDef, line: int) -> set[str]:
    """All local binding events before a line, including conditional/exceptional ones."""
    names: set[str] = set()
    for node in ast.walk(fn):
        if getattr(node, "lineno", line) >= line:
            continue
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            names.add(node.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update(item.asname or item.name.split(".")[0] for item in node.names)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            names.add(node.name)
        elif hasattr(ast, "MatchAs") and isinstance(node, ast.MatchAs) and node.name:
            names.add(node.name)
        elif hasattr(ast, "MatchStar") and isinstance(node, ast.MatchStar) and node.name:
            names.add(node.name)
        elif hasattr(ast, "MatchMapping") and isinstance(node, ast.MatchMapping) and node.rest:
            names.add(node.rest)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node is not fn:
            names.add(node.name)
    return names


def _captured_names(fn: ast.FunctionDef | ast.AsyncFunctionDef, names: set[str], skipped: set[int]) -> bool:
    """Reject captures except in bodies the exact missing-key guard skips."""
    lazy_scopes = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda,
                   ast.GeneratorExp, ast.ListComp, ast.SetComp, ast.DictComp)
    if hasattr(ast, "TypeAlias"):
        lazy_scopes += (ast.TypeAlias,)
    for node in ast.walk(fn):
        if id(node) in skipped:
            continue
        if node is fn or not isinstance(node, lazy_scopes):
            continue
        if any(id(child) not in skipped and isinstance(child, ast.Name) and child.id in names
               and isinstance(child.ctx, ast.Load) for child in ast.walk(node)):
            return True
    return False


def _bindings(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    """Function-scope names, including imports and exception/pattern bindings."""
    names = {a.arg for a in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs)}
    if fn.args.vararg:
        names.add(fn.args.vararg.arg)
    if fn.args.kwarg:
        names.add(fn.args.kwarg.arg)

    def visit(node: ast.AST, root: bool = False) -> None:
        if not root and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(node.name)
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            names.add(node.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for item in node.names:
                names.add(item.asname or item.name.split(".")[0])
        elif isinstance(node, ast.ExceptHandler) and node.name:
            names.add(node.name)
        elif hasattr(ast, "MatchAs") and isinstance(node, ast.MatchAs) and node.name:
            names.add(node.name)
        elif hasattr(ast, "MatchStar") and isinstance(node, ast.MatchStar) and node.name:
            names.add(node.name)
        elif hasattr(ast, "MatchMapping") and isinstance(node, ast.MatchMapping) and node.rest:
            names.add(node.rest)
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(fn, True)
    return names


def _function_scope_is_plain(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    # Do not reason through dynamic scope declarations or shadowed builtins.
    builtins = {"any", "ord", "getattr"}
    # Named expressions can bind those names from lambda/default/comprehension
    # scopes that `_bindings` intentionally does not merge into this function.
    if any(isinstance(n, ast.NamedExpr) for n in _walk(fn)):
        return False
    if _bindings(fn) & builtins:
        return False
    return not any(isinstance(n, (ast.Global, ast.Nonlocal)) for n in _walk(fn))


def _branch_shape(outer: ast.If, text_name: str):
    """Match the permitted linear body and return metadata, else None."""
    pair = _simple_local_test(outer.test)
    if pair is None or outer.orelse:
        return None
    statements = outer.body
    if len(statements) < 3:
        return None
    # First statement is the one optional getattr chain; the next is vals=None.
    op_assign, vals_assign = statements[0], statements[1]
    if not (isinstance(op_assign, ast.Assign) and len(op_assign.targets) == 1
            and isinstance(op_assign.targets[0], ast.Name)):
        return None
    chain = _getattr_chain(op_assign.value)
    if chain is None:
        return None
    op_name = op_assign.targets[0].id
    if not (isinstance(vals_assign, ast.Assign) and len(vals_assign.targets) == 1
            and isinstance(vals_assign.targets[0], ast.Name) and isinstance(vals_assign.value, ast.Constant)
            and vals_assign.value.value is None):
        return None
    vals_name = vals_assign.targets[0].id
    if len([op_name, vals_name, *pair]) != len({op_name, vals_name, *pair}):
        return None
    index = 2
    alias_name = None
    if index < len(statements) and isinstance(statements[index], ast.Assign):
        alias = statements[index]
        if (len(alias.targets) != 1 or not isinstance(alias.targets[0], ast.Name)
                or not isinstance(alias.value, ast.Name)):
            return None
        alias_name = alias.targets[0].id
        if alias_name in {op_name, vals_name, *pair}:
            return None
        index += 1
    if index >= len(statements) or not isinstance(statements[index], ast.If):
        return None
    op_if = statements[index]
    if not (isinstance(op_if.test, ast.Compare) and len(op_if.test.ops) == 1
            and isinstance(op_if.test.ops[0], ast.IsNot) and isinstance(op_if.test.left, ast.Name)
            and op_if.test.left.id == op_name and len(op_if.test.comparators) == 1
            and isinstance(op_if.test.comparators[0], ast.Constant) and op_if.test.comparators[0].value is None
            and not op_if.orelse):
        return None
    index += 1
    if index >= len(statements) or not isinstance(statements[index], ast.If):
        return None
    vals_if = statements[index]
    if not (isinstance(vals_if.test, ast.Name) and vals_if.test.id == vals_name and len(vals_if.orelse) == 1
            and isinstance(vals_if.orelse[0], ast.If) and _none_return(vals_if.orelse[0])):
        return None
    target = vals_if.orelse[0]
    threshold = _any(target.test, text_name)
    if threshold is None or index != len(statements) - 1:
        return None
    # Other than the explicitly skipped branch bodies, there are no statements
    # between these guards. The linear skeleton itself has no callbacks.
    return (*pair, chain[0], chain[1], chain[2], threshold, op_name, vals_name, alias_name)


def matches(fn: ast.FunctionDef | ast.AsyncFunctionDef):
    """Yield safe top-level membership/any pairs from a function AST.

    Each item is ``(member_compare, text_name, left_name, right_name,
    namespace_name, first_missing_key, second_attr, threshold)``. Unsupported
    scope or control flow is ignored without raising.
    """
    if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) or not _function_scope_is_plain(fn):
        return
    body = fn.body
    params = {a.arg for a in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs)}
    if fn.args.vararg:
        params.add(fn.args.vararg.arg)
    if fn.args.kwarg:
        params.add(fn.args.kwarg.arg)
    for i, first in enumerate(body[:-1]):
        if not isinstance(first, ast.If) or first.orelse or not _none_return(first):
            continue
        if any(getattr(prev, "end_lineno", prev.lineno) >= first.lineno for prev in body[:i]):
            # Line-based binding checks assume strictly earlier lines; decline
            # semicolon-joined statements on the same line as the guard.
            continue
        member_info = _membership(first.test)
        if member_info is None:
            continue
        member, text_name = member_info
        bound = _bound_names_before(fn, first.lineno) | params
        if text_name not in bound:
            # The membership itself would read it, but a generated guard also
            # reads it at this point; avoid relying on implicit globals.
            continue
        following = body[i + 1]
        if isinstance(following, ast.If) and not following.orelse:
            threshold = _any(following.test, text_name)
            if threshold is not None and _none_return(following):
                yield member, text_name, None, None, None, None, None, threshold
                continue
        if not isinstance(following, ast.If):
            continue
        shape = _branch_shape(following, text_name)
        if shape is None:
            continue
        left_name, right_name, namespace, first_key, second_attr, threshold, op_name, vals_name, alias_name = shape
        needed = {text_name, left_name, right_name}
        # A formal namespace parameter is valid. Any other function-scope
        # binding is local and cannot be interpreted as a module namespace.
        if namespace in (_bindings(fn) - params) or namespace in _prior_bindings(fn, first.lineno):
            continue
        if any(isinstance(n, ast.Name) and n.id == namespace
               and isinstance(n.ctx, (ast.Store, ast.Del)) for n in ast.walk(fn)):
            continue
        if alias_name:
            # Alias source must already be definitely bound; its target is local
            # to this linear body and distinct from all guard inputs.
            alias_stmt = following.body[2]
            needed.add(alias_stmt.value.id)  # type: ignore[union-attr]
            if alias_name in needed:
                continue
        if not needed <= (bound | params):
            continue
        if len({left_name, right_name}) != 2 or op_name in needed or vals_name in needed:
            continue
        branch_targets = {op_name, vals_name} | ({alias_name} if alias_name else set())
        if branch_targets & (bound | params | _prior_bindings(fn, first.lineno)):
            # Overwriting an existing local could run its destructor, which
            # the fast return would skip.
            continue
        if needed & _prior_bindings(fn, first.lineno):
            # Conditional del and exception targets can make a parameter/local
            # unbound even when a simple earlier assignment was seen.
            prior_nodes = [n for n in ast.walk(fn) if getattr(n, "lineno", first.lineno) < first.lineno]
            if any(isinstance(n, ast.Delete) and any(isinstance(x, ast.Name) and x.id in needed
                                                       for x in ast.walk(n)) for n in prior_nodes):
                continue
            if any(isinstance(n, ast.ExceptHandler) and n.name in needed and n.lineno < first.lineno
                   for n in prior_nodes):
                continue
        # Stores in the op/vals branches are unreachable after the missing-key
        # proof. Reject rebinding in all other reachable code paths.
        op_if, vals_if = following.body[-2:]
        skipped_ids = {id(n) for branch in (op_if.body, vals_if.body)
                       for statement in branch for n in ast.walk(statement)}
        if _captured_names(fn, branch_targets, skipped_ids):
            continue
        if any(isinstance(n, ast.Name) and n.id in needed and isinstance(n.ctx, (ast.Store, ast.Del))
               and n.lineno >= first.lineno and id(n) not in skipped_ids for n in ast.walk(fn)):
            continue
        yield member, text_name, left_name, right_name, namespace, first_key, second_attr, threshold


__all__ = ["matches"]
